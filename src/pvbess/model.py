"""Hourly dispatch of a PV plant with a co-located battery, as a Pyomo LP/MILP.

Decision per hour t (MW, 1 h steps):
    ch[t], dis[t]  battery charge / discharge
    soc[t]         state of charge (MWh)
    curt[t]        PV curtailed
    exp[t], imp[t] export to / import from the grid

    exp - imp = pv - curt + dis - ch          (power balance at the POI)
    soc[t]    = soc[t-1] + eta*ch - dis/eta   (storage dynamics)
    exp, imp <= export limit; imp = 0 unless grid charging is allowed
    soc[end] >= soc[start]                    (no free energy at year end)

Objective: max  sum price_plan[t]*(exp-imp) - c_deg*dis

The schedule is chosen with `price_plan` (actual prices = perfect foresight,
or a forecast) and always settled at the actual prices.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from .config import Battery, Grid


def _solver():
    for name in ("appsi_highs", "highs"):
        try:
            s = pyo.SolverFactory(name)
            if s.available(exception_flag=False):
                return s
        except Exception:  # noqa: BLE001
            continue
    raise RuntimeError("HiGHS introuvable : pip install highspy")


@dataclass
class DispatchResult:
    timeseries: pd.DataFrame
    kpis: dict


def optimize_dispatch(
    pv_mw: pd.Series,
    price_actual: pd.Series,
    battery: Battery,
    grid: Grid,
    price_plan: pd.Series | None = None,
) -> DispatchResult:
    plan = (price_actual if price_plan is None else price_plan).to_numpy(dtype=float)
    pv = pv_mw.to_numpy(dtype=float)
    n = len(pv)
    P, E, eta = battery.power_mw, battery.energy_mwh, battery.eta
    g = grid.export_limit_mw
    soc0 = 0.5 * (battery.soc_min + battery.soc_max) * E
    use_binary = grid.allow_grid_charging and P > 0

    m = pyo.ConcreteModel()
    m.T = pyo.RangeSet(0, n - 1)
    m.ch = pyo.Var(m.T, bounds=(0, P))
    m.dis = pyo.Var(m.T, bounds=(0, P))
    m.soc = pyo.Var(m.T, bounds=(battery.soc_min * E, battery.soc_max * E))
    m.curt = pyo.Var(m.T, bounds=lambda _m, t: (0, pv[t]))
    m.exp = pyo.Var(m.T, bounds=(0, g))
    m.imp = pyo.Var(m.T, bounds=(0, g if grid.allow_grid_charging else 0))

    m.balance = pyo.Constraint(
        m.T, rule=lambda m, t: m.exp[t] - m.imp[t] == pv[t] - m.curt[t] + m.dis[t] - m.ch[t]
    )
    m.storage = pyo.Constraint(
        m.T,
        rule=lambda m, t: m.soc[t]
        == (soc0 if t == 0 else m.soc[t - 1]) + eta * m.ch[t] - m.dis[t] / eta,
    )
    m.cyclic = pyo.Constraint(expr=m.soc[n - 1] >= soc0)
    if use_binary:  # forbid charging and discharging in the same hour
        m.u = pyo.Var(m.T, domain=pyo.Binary)
        m.only_ch = pyo.Constraint(m.T, rule=lambda m, t: m.ch[t] <= P * m.u[t])
        m.only_dis = pyo.Constraint(m.T, rule=lambda m, t: m.dis[t] <= P * (1 - m.u[t]))

    c_deg = battery.degradation_cost_eur_mwh
    m.obj = pyo.Objective(
        expr=sum(plan[t] * (m.exp[t] - m.imp[t]) - c_deg * m.dis[t] for t in m.T),
        sense=pyo.maximize,
    )
    _solver().solve(m)

    val = lambda var: np.array([pyo.value(var[t]) for t in m.T])  # noqa: E731
    ts = pd.DataFrame(
        {
            "pv_mw": pv,
            "price_eur_mwh": price_actual.to_numpy(dtype=float),
            "price_plan_eur_mwh": plan,
            "charge_mw": val(m.ch),
            "discharge_mw": val(m.dis),
            "soc_mwh": val(m.soc),
            "curtail_mw": val(m.curt),
            "export_mw": val(m.exp),
            "import_mw": val(m.imp),
        },
        index=pv_mw.index,
    )
    ts["net_mw"] = ts["export_mw"] - ts["import_mw"]
    ts["revenue_eur"] = ts["net_mw"] * ts["price_eur_mwh"]
    return DispatchResult(ts, summarize(ts, battery))


def summarize(ts: pd.DataFrame, battery: Battery) -> dict:
    discharged = ts["discharge_mw"].sum()
    deg = battery.degradation_cost_eur_mwh * discharged
    return {
        "revenue_eur": ts["revenue_eur"].sum(),
        "degradation_cost_eur": deg,
        "net_revenue_eur": ts["revenue_eur"].sum() - deg,
        "pv_energy_mwh": ts["pv_mw"].sum(),
        "exported_mwh": ts["export_mw"].sum(),
        "imported_mwh": ts["import_mw"].sum(),
        "curtailed_mwh": ts["curtail_mw"].sum(),
        "discharged_mwh": discharged,
        "equivalent_cycles": discharged / battery.energy_mwh if battery.energy_mwh else 0.0,
        "capture_price_eur_mwh": ts["revenue_eur"].sum() / max(ts["net_mw"].sum(), 1e-9),
        "negative_price_hours": int((ts["price_eur_mwh"] < 0).sum()),
        "zero_or_negative_hours": int((ts["price_eur_mwh"] <= 0).sum()),
    }

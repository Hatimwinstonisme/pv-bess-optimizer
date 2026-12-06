"""Glue: baseline vs PV+BESS, perfect foresight vs forecast, sizing sweep."""
from __future__ import annotations

from dataclasses import replace

import pandas as pd

from .config import Battery, Scenario
from .economics import appraise
from .model import optimize_dispatch

_baseline_cache: dict = {}


def pv_only(df: pd.DataFrame, sc: Scenario):
    key = (len(df), round(float(df["pv_mw"].sum()), 6), round(float(df["price_eur_mwh"].sum()), 6),
           sc.grid.export_limit_mw, sc.grid.allow_grid_charging)
    if key not in _baseline_cache:
        _baseline_cache[key] = optimize_dispatch(
            df["pv_mw"], df["price_eur_mwh"], replace(sc.battery, power_mw=0.0), sc.grid
        )
    return _baseline_cache[key]


def run_case(df: pd.DataFrame, sc: Scenario, price_plan: pd.Series | None = None) -> dict:
    base = pv_only(df, sc)
    res = optimize_dispatch(df["pv_mw"], df["price_eur_mwh"], sc.battery, sc.grid, price_plan)
    added = res.kpis["net_revenue_eur"] - base.kpis["net_revenue_eur"]
    econ = appraise(added, res.kpis["discharged_mwh"], sc.battery, sc.economics)
    return {
        "result": res,
        "baseline": base,
        "power_mw": sc.battery.power_mw,
        "duration_h": sc.battery.duration_h,
        "energy_mwh": sc.battery.energy_mwh,
        "pv_only_revenue_eur": base.kpis["net_revenue_eur"],
        "pv_bess_revenue_eur": res.kpis["net_revenue_eur"],
        "added_revenue_eur": added,
        "curtailed_avoided_mwh": base.kpis["curtailed_mwh"] - res.kpis["curtailed_mwh"],
        "equivalent_cycles": res.kpis["equivalent_cycles"],
        **econ,
    }


def sizing_sweep(
    df: pd.DataFrame,
    sc: Scenario,
    powers=(1.0, 2.5, 5.0, 7.5, 10.0),
    durations=(1.0, 2.0, 4.0),
    price_plan: pd.Series | None = None,
    progress=None,
) -> pd.DataFrame:
    rows = []
    combos = [(p, d) for p in powers for d in durations]
    for i, (p, d) in enumerate(combos):
        case = run_case(df, replace(sc, battery=replace(sc.battery, power_mw=p, duration_h=d)), price_plan)
        rows.append({k: v for k, v in case.items() if k not in ("result", "baseline")})
        if progress:
            progress((i + 1) / len(combos), f"{p:g} MW × {d:g} h")
    return pd.DataFrame(rows)


__all__ = ["Battery", "Scenario", "pv_only", "run_case", "sizing_sweep"]

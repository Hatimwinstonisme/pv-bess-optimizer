"""Battery investment appraisal: the battery is judged on the revenue it ADDS
to the PV plant (PV+BESS minus PV alone), against its own CAPEX and OPEX."""
from __future__ import annotations

import numpy as np

from .config import Battery, Economics


def battery_capex_eur(b: Battery, e: Economics) -> float:
    return b.energy_mwh * 1000 * e.capex_energy_eur_kwh + b.power_mw * 1000 * e.capex_power_eur_kw


def cash_flows(added_revenue_y1: float, discharged_mwh_y1: float, b: Battery, e: Economics):
    """Yearly cash flows (year 0 = CAPEX) and discharged energy per year."""
    capex = battery_capex_eur(b, e)
    years = np.arange(1, e.lifetime_years + 1)
    fade = (1 - e.capacity_fade_per_year) ** (years - 1)
    esc = (1 + e.price_escalation_per_year) ** (years - 1)
    revenue = added_revenue_y1 * fade * esc
    opex = capex * e.opex_pct_capex / 100 * np.ones_like(years, dtype=float)
    flows = np.concatenate([[-capex], revenue - opex])
    energy = discharged_mwh_y1 * fade
    return flows, energy, capex, opex


def npv(rate: float, flows: np.ndarray) -> float:
    return float(np.sum(flows / (1 + rate) ** np.arange(len(flows))))


def irr(flows: np.ndarray) -> float | None:
    """Bisection on NPV(rate)=0 between -99 % and 100 %; None if no sign change."""
    lo, hi = -0.99, 1.0
    f_lo, f_hi = npv(lo, flows), npv(hi, flows)
    if np.sign(f_lo) == np.sign(f_hi):
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        f_mid = npv(mid, flows)
        if np.sign(f_mid) == np.sign(f_lo):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return (lo + hi) / 2


def appraise(added_revenue_y1: float, discharged_mwh_y1: float, b: Battery, e: Economics) -> dict:
    if b.energy_mwh == 0:
        return {"capex_eur": 0.0, "breakeven_capex_eur": None, "breakeven_capex_eur_kwh": None,
                "npv_eur": 0.0, "irr": None, "payback_years": None, "lcos_eur_mwh": None}
    flows, energy, capex, opex = cash_flows(added_revenue_y1, discharged_mwh_y1, b, e)
    r = e.discount_rate
    disc = (1 + r) ** np.arange(1, e.lifetime_years + 1)
    lcos = (capex + np.sum(opex / disc)) / max(np.sum(energy / disc), 1e-9)
    cum = np.cumsum(flows)
    payback = next((i for i, c in enumerate(cum) if c >= 0 and i > 0), None)
    # NPV is linear in CAPEX (OPEX is a % of CAPEX): solve NPV = 0 for CAPEX
    pv_revenue = npv(r, np.concatenate([[0.0], flows[1:] + opex]))
    breakeven_capex = pv_revenue / (1 + e.opex_pct_capex / 100 * np.sum(1 / disc))
    return {
        "capex_eur": capex,
        "breakeven_capex_eur": float(breakeven_capex),
        "breakeven_capex_eur_kwh": float(breakeven_capex / (b.energy_mwh * 1000)),
        "npv_eur": npv(r, flows),
        "irr": irr(flows),
        "payback_years": payback,
        "lcos_eur_mwh": float(lcos),
    }

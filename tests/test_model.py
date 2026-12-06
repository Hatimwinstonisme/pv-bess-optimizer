import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pvbess.config import Battery, Economics, Grid  # noqa: E402
from pvbess.economics import appraise, irr, npv  # noqa: E402
from pvbess.model import optimize_dispatch  # noqa: E402


def _two_day_case():
    idx = pd.date_range("2023-04-01", periods=48, freq="h", tz="UTC")
    h = np.arange(48) % 24
    pv = pd.Series(np.where((h >= 8) & (h <= 17), 8.0, 0.0), index=idx)
    price = pd.Series(np.where((h >= 8) & (h <= 17), 0.0, 100.0), index=idx)
    return pv, price


def test_battery_shifts_free_midday_energy_to_evening():
    pv, price = _two_day_case()
    b = Battery(power_mw=2, duration_h=2)
    res = optimize_dispatch(pv, price, b, Grid(export_limit_mw=10))
    ts = res.timeseries
    assert res.kpis["revenue_eur"] > 0
    # charges only when price is 0, discharges only when price is 100
    assert ts.loc[ts["price_eur_mwh"] > 0, "charge_mw"].sum() == pytest.approx(0, abs=1e-6)
    assert ts.loc[ts["price_eur_mwh"] == 0, "discharge_mw"].sum() == pytest.approx(0, abs=1e-6)


def test_energy_conservation_and_soc_bounds():
    pv, price = _two_day_case()
    b = Battery(power_mw=3, duration_h=2, roundtrip_eff=0.9)
    ts = optimize_dispatch(pv, price, b, Grid(export_limit_mw=5)).timeseries
    balance = ts["pv_mw"] - ts["curtail_mw"] + ts["discharge_mw"] - ts["charge_mw"] - ts["net_mw"]
    assert balance.abs().max() < 1e-6
    assert ts["soc_mwh"].min() >= b.soc_min * b.energy_mwh - 1e-6
    assert ts["soc_mwh"].max() <= b.soc_max * b.energy_mwh + 1e-6
    assert ts["export_mw"].max() <= 5 + 1e-6


def test_no_grid_charging_means_no_import():
    pv, price = _two_day_case()
    ts = optimize_dispatch(pv, price, Battery(), Grid(allow_grid_charging=False)).timeseries
    assert ts["import_mw"].max() == pytest.approx(0, abs=1e-9)


def test_grid_charging_milp_runs():
    pv, price = _two_day_case()
    res = optimize_dispatch(pv * 0, price, Battery(power_mw=1, duration_h=1), Grid(allow_grid_charging=True))
    # no PV at all: the battery buys at 0 €/MWh and sells at 100 €/MWh
    assert res.kpis["imported_mwh"] > 0
    assert res.kpis["revenue_eur"] > 0
    ts = res.timeseries
    assert (np.minimum(ts["charge_mw"], ts["discharge_mw"]) < 1e-6).all()


def test_finance_helpers():
    flows = np.array([-100.0, 60.0, 60.0])
    r = irr(flows)
    assert npv(r, flows) == pytest.approx(0, abs=1e-6)
    out = appraise(50_000, 2_000, Battery(power_mw=1, duration_h=2), Economics())
    assert out["capex_eur"] == pytest.approx(2 * 1000 * 180 + 1000 * 80)
    assert out["lcos_eur_mwh"] > 0
    # at the break-even CAPEX the NPV must be ~0
    b = Battery(power_mw=1, duration_h=2)
    e0 = Economics()
    be = out["breakeven_capex_eur"]
    scale = be / out["capex_eur"]
    e1 = Economics(capex_energy_eur_kwh=e0.capex_energy_eur_kwh * scale,
                   capex_power_eur_kw=e0.capex_power_eur_kw * scale)
    assert appraise(50_000, 2_000, b, e1)["npv_eur"] == pytest.approx(0, abs=1.0)

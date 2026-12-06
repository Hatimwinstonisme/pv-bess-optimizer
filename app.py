"""Interactive explorer:  streamlit run app.py"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pvbess import Scenario  # noqa: E402
from pvbess.analysis import run_case  # noqa: E402
from pvbess.data import load_inputs  # noqa: E402
from pvbess.forecast import crossfit_forecast  # noqa: E402

st.set_page_config(page_title="PV + BESS Optimizer", page_icon="🔋", layout="wide")
GREEN, ORANGE, BLUE = "#1F622C", "#E08A1E", "#2B6CB0"


@st.cache_data(show_spinner="Chargement des données PVGIS / OMIE…")
def get_data(peak_mw: float, offline: bool):
    sc = Scenario()
    df, sources = load_inputs(sc.site, replace(sc.pv, peak_mw=peak_mw), offline=offline)
    return df, sources


@st.cache_data(show_spinner="Entraînement de la prévision XGBoost…")
def get_forecast(df):
    return crossfit_forecast(df)


st.title("🔋 Optimiseur PV + batterie")
st.markdown("**Arbitrage sur le marché day-ahead ibérique (données réelles 2023)** · "
            "[Code source](https://github.com/Hatimwinstonisme/pv-bess-optimizer)")
st.caption("Pyomo + HiGHS pour le dispatch horaire sur un an, XGBoost pour la prévision des prix. "
           "Données : PVGIS (production) et OMIE (prix spot Espagne).")

with st.sidebar:
    st.header("Hypothèses")
    peak = st.slider("PV (MWc)", 1.0, 50.0, 10.0, 1.0)
    grid_lim = st.slider("Limite d'injection réseau (MW)", 1.0, 50.0, 7.0, 0.5)
    p = st.slider("Puissance batterie (MW)", 0.0, 20.0, 5.0, 0.5)
    d = st.select_slider("Durée (h)", [1.0, 2.0, 3.0, 4.0, 6.0], 2.0)
    grid_ch = st.checkbox("Autoriser la charge depuis le réseau", False)
    st.subheader("Économie")
    capex_e = st.number_input("CAPEX énergie (€/kWh)", 50.0, 600.0, 180.0, 10.0)
    capex_p = st.number_input("CAPEX puissance (€/kW)", 0.0, 400.0, 80.0, 10.0)
    rate = st.slider("Taux d'actualisation", 0.02, 0.15, 0.07, 0.005)
    mode = st.radio("Prix utilisés pour planifier", ["Information parfaite", "Prévision XGBoost"])
    offline = st.checkbox("Mode hors ligne (données synthétiques)", False)

@st.cache_data(show_spinner="Optimisation sur 8 760 heures…", max_entries=64)
def compute(peak, grid_lim, p, d, grid_ch, capex_e, capex_p, rate, use_forecast, offline):
    df, _ = get_data(peak, offline)
    sc = Scenario()
    sc = replace(
        sc,
        pv=replace(sc.pv, peak_mw=peak),
        grid=replace(sc.grid, export_limit_mw=grid_lim, allow_grid_charging=grid_ch),
        battery=replace(sc.battery, power_mw=p, duration_h=d),
        economics=replace(sc.economics, capex_energy_eur_kwh=capex_e, capex_power_eur_kw=capex_p,
                          discount_rate=rate),
    )
    plan = get_forecast(df)[0] if use_forecast else None
    return run_case(df, sc, plan)


df, sources = get_data(peak, offline)
plan = None
if mode == "Prévision XGBoost":
    plan, fm = get_forecast(df)
    st.sidebar.caption(f"MAE prévision : {fm['mae_xgb']:.1f} €/MWh (naïf J-1 : {fm['mae_naive_d1']:.1f})")

case = compute(peak, grid_lim, p, d, grid_ch, capex_e, capex_p, rate, plan is not None, offline)

fmt = lambda x: f"{x:,.0f}".replace(",", " ")  # noqa: E731
c = st.columns(5)
c[0].metric("PV seul (€/an)", f"{case['pv_only_revenue_eur'] / 1e6:.2f} M")
c[1].metric("PV + BESS (€/an)", f"{case['pv_bess_revenue_eur'] / 1e6:.2f} M",
            f"{case['added_revenue_eur'] / 1e3:+.0f} k€")
c[2].metric("VAN batterie (€)", f"{case['npv_eur'] / 1e6:.2f} M")
c[3].metric("TRI", "n/a" if case["irr"] is None else f"{case['irr']:.1%}")
c[4].metric("Cycles / an", f"{case['equivalent_cycles']:.0f}")
st.caption(f"Sources : PV = {sources['pv']} · prix = {sources['price']} · "
           f"LCOS = {case['lcos_eur_mwh'] or 0:.0f} €/MWh · écrêtage évité = {fmt(case['curtailed_avoided_mwh'])} MWh · "
           f"CAPEX d'équilibre = {case['breakeven_capex_eur_kwh'] or 0:.0f} €/kWh tout compris")

ts = case["result"].timeseries.copy()
ts.index = ts.index.tz_convert("Europe/Madrid")
day = st.date_input("Semaine à afficher", value=ts.index[24 * 100].date(),
                    min_value=ts.index[0].date(), max_value=ts.index[-24 * 7].date())
w = ts.loc[str(day):].iloc[: 24 * 7]

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.05)
fig.add_trace(go.Scatter(x=w.index, y=w["pv_mw"], fill="tozeroy", name="PV", line=dict(color="#F4C542")), 1, 1)
fig.add_trace(go.Scatter(x=w.index, y=w["export_mw"], name="Injection", line=dict(color=GREEN, shape="hv")), 1, 1)
fig.add_trace(go.Bar(x=w.index, y=w["discharge_mw"], name="Décharge", marker_color=BLUE), 1, 1)
fig.add_trace(go.Bar(x=w.index, y=-w["charge_mw"], name="Charge", marker_color=ORANGE), 1, 1)
fig.add_trace(go.Scatter(x=w.index, y=w["price_eur_mwh"], name="Prix réel", line=dict(color="black", shape="hv")), 2, 1)
if plan is not None:
    fig.add_trace(go.Scatter(x=w.index, y=w["price_plan_eur_mwh"], name="Prix prévu",
                             line=dict(color=ORANGE, dash="dot", shape="hv")), 2, 1)
fig.update_yaxes(title_text="MW", row=1, col=1)
fig.update_yaxes(title_text="€/MWh", row=2, col=1)
fig.update_layout(height=560, barmode="relative", legend=dict(orientation="h", y=1.08), margin=dict(t=30))
st.plotly_chart(fig, width="stretch")

with st.expander("Données horaires"):
    st.dataframe(w.round(2))
    st.download_button("Télécharger le dispatch annuel (CSV)", case["result"].timeseries.to_csv(), "dispatch.csv")

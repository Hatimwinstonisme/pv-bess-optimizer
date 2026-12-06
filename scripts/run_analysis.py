"""Full study in one command:  python scripts/run_analysis.py [--offline]

Outputs go to results/: CSV tables, PNG figures and summary.md.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pvbess import Scenario  # noqa: E402
from pvbess.analysis import run_case, sizing_sweep  # noqa: E402
from pvbess.data import load_inputs  # noqa: E402
from pvbess.forecast import crossfit_forecast  # noqa: E402

OUT = ROOT / "results"
GREEN, ORANGE, BLUE, GREY = "#1F622C", "#E08A1E", "#2B6CB0", "#8A8A8A"


def fig_week(ts: pd.DataFrame, start: str, path: Path, title: str):
    w = ts.loc[start:].iloc[: 24 * 7].copy()
    w.index = w.index.tz_convert("Europe/Madrid")
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax[0].fill_between(w.index, w["pv_mw"], color="#F4C542", alpha=0.45, label="Production PV", step="mid")
    ax[0].step(w.index, w["export_mw"], where="mid", color=GREEN, lw=1.6, label="Injection réseau")
    ax[0].bar(w.index, w["discharge_mw"], width=0.04, color=BLUE, label="Décharge batterie")
    ax[0].bar(w.index, -w["charge_mw"], width=0.04, color=ORANGE, label="Charge batterie")
    ax[0].set_ylabel("MW")
    ax[0].legend(ncol=4, fontsize=8, loc="upper left")
    ax[0].set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax2 = ax[0].twinx()
    ax2.plot(w.index, w["soc_mwh"], color=GREY, lw=1, ls="--")
    ax2.set_ylabel("SOC (MWh)", color=GREY)
    ax[1].step(w.index, w["price_eur_mwh"], where="mid", color="black", lw=1.2)
    ax[1].axhline(0, color=GREY, lw=0.6)
    ax[1].set_ylabel("Prix (€/MWh)")
    for a in ax:
        a.spines[["top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_heatmap(sweep: pd.DataFrame, path: Path, value="npv_eur", scale=1e6, unit="M€",
                title="VAN de la batterie (M€) selon le dimensionnement", center=0.0, fmt="{:.1f}"):
    piv = sweep.pivot(index="duration_h", columns="power_mw", values=value) / scale
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    lim = np.nanmax(np.abs(piv.values - center))
    im = ax.imshow(piv.values, cmap="RdYlGn", vmin=center - lim, vmax=center + lim, aspect="auto", origin="lower")
    ax.set_xticks(range(len(piv.columns)), [f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(len(piv.index)), [f"{i:g} h" for i in piv.index])
    ax.set_xlabel("Puissance batterie (MW)")
    ax.set_ylabel("Durée")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, fmt.format(piv.values[i, j]), ha="center", va="center", fontsize=9)
    ax.set_title(title, loc="left", fontweight="bold")
    fig.colorbar(im, ax=ax, label=unit)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_monthly(pf: pd.DataFrame, fc: pd.DataFrame, base: pd.DataFrame, path: Path):
    def monthly(ts):
        return ts["revenue_eur"].groupby(ts.index.tz_convert("Europe/Madrid").month).sum()

    add_pf = (monthly(pf) - monthly(base)) / 1e3
    add_fc = (monthly(fc) - monthly(base)) / 1e3
    x = np.arange(1, 13)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(x - 0.2, add_pf.reindex(x), 0.4, color=GREEN, label="Information parfaite")
    ax.bar(x + 0.2, add_fc.reindex(x), 0.4, color=ORANGE, label="Prévision XGBoost")
    ax.set_xticks(x, ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_ylabel("Revenu ajouté (k€)")
    ax.set_title("Valeur ajoutée mensuelle de la batterie", loc="left", fontweight="bold")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_price_profile(df: pd.DataFrame, path: Path):
    local = df.index.tz_convert("Europe/Madrid")
    season = pd.Series(local.month, index=df.index).map(
        lambda m: "Printemps (mar-mai)" if m in (3, 4, 5) else "Été (juin-août)" if m in (6, 7, 8)
        else "Automne (sep-nov)" if m in (9, 10, 11) else "Hiver (déc-fév)")
    prof = df["price_eur_mwh"].groupby([season, local.hour]).mean().unstack(0)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for col, c in zip(prof.columns, [ORANGE, BLUE, GREEN, "#C0392B"]):
        ax.plot(prof.index, prof[col], lw=2, label=col, color=c)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlabel("Heure locale")
    ax.set_ylabel("Prix moyen (€/MWh)")
    ax.set_title("Courbe en « canard » : prix moyen par heure", loc="left", fontweight="bold")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="synthetic data, no download")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    sc = Scenario()
    t0 = time.time()

    df, sources = load_inputs(sc.site, sc.pv, offline=args.offline)
    print(f"Données : PV = {sources['pv']} | prix = {sources['price']} | {len(df)} h")
    df.to_csv(OUT / "inputs_hourly.csv")

    forecast, fmetrics = crossfit_forecast(df)
    print(f"Prévision : MAE XGBoost {fmetrics['mae_xgb']:.1f} €/MWh vs naïf J-1 {fmetrics['mae_naive_d1']:.1f}")

    pf = run_case(df, sc)
    fc = run_case(df, sc, price_plan=forecast)
    base_ts = pf["baseline"].timeseries
    pf["result"].timeseries.to_csv(OUT / "dispatch_perfect_foresight.csv")
    fc["result"].timeseries.to_csv(OUT / "dispatch_forecast.csv")

    sweep = sizing_sweep(df, sc, progress=lambda f, s: print(f"  balayage {f:4.0%}  {s}"))
    sweep.to_csv(OUT / "sizing_sweep.csv", index=False)
    best = sweep.loc[sweep["npv_eur"].idxmax()]

    # figures
    ts_pf = pf["result"].timeseries
    spring = ts_pf.loc[f"{sc.site.year}-04-01":f"{sc.site.year}-05-31"]
    week_start = (spring["price_eur_mwh"].resample("W-MON", label="left", closed="left")
                  .apply(lambda s: (s <= 5).sum()).idxmax())  # week with most near-zero hours
    fig_week(ts_pf, str(week_start.date()), OUT / "fig_semaine_dispatch.png",
             f"Printemps : la batterie stocke le solaire à ~0 €/MWh et le revend aux pointes "
             f"({sc.battery.power_mw:g} MW / {sc.battery.energy_mwh:g} MWh)")
    fig_heatmap(sweep, OUT / "fig_van_dimensionnement.png")
    capex_now = sc.economics.capex_energy_eur_kwh + sc.economics.capex_power_eur_kw / sc.battery.duration_h
    fig_heatmap(sweep, OUT / "fig_capex_equilibre.png", value="breakeven_capex_eur_kwh", scale=1,
                unit="€/kWh", center=capex_now, fmt="{:.0f}",
                title="CAPEX maximal pour une VAN ≥ 0 (€/kWh tout compris)")
    fig_monthly(ts_pf, fc["result"].timeseries, base_ts, OUT / "fig_valeur_mensuelle.png")
    fig_price_profile(df, OUT / "fig_profil_prix.png")

    capture_ratio = fc["added_revenue_eur"] / pf["added_revenue_eur"] if pf["added_revenue_eur"] else float("nan")
    fmt = lambda x: f"{x:,.0f}".replace(",", " ")  # noqa: E731
    irr_txt = lambda v: "n/a" if v is None else f"{v:.1%}"  # noqa: E731
    k = pf["result"].kpis
    summary = f"""# Résultats : PV {sc.pv.peak_mw:g} MWc + BESS, {sc.site.name}, {sc.site.year}

Sources : PV = {sources['pv']} ; prix = {sources['price']}

## Marché
- Prix moyen : {df['price_eur_mwh'].mean():.1f} €/MWh ; heures à prix ≤ 0 : {k['zero_or_negative_hours']}
- Prix capté par le PV seul : {pf['baseline'].kpis['capture_price_eur_mwh']:.1f} €/MWh

## Cas de base : batterie {sc.battery.power_mw:g} MW / {sc.battery.energy_mwh:g} MWh, limite réseau {sc.grid.export_limit_mw:g} MW
| | Information parfaite | Prévision XGBoost |
|---|---|---|
| Revenu PV seul (€/an) | {fmt(pf['pv_only_revenue_eur'])} | {fmt(fc['pv_only_revenue_eur'])} |
| Revenu PV + BESS (€/an) | {fmt(pf['pv_bess_revenue_eur'])} | {fmt(fc['pv_bess_revenue_eur'])} |
| Revenu ajouté par la batterie (€/an) | {fmt(pf['added_revenue_eur'])} | {fmt(fc['added_revenue_eur'])} |
| Cycles équivalents / an | {pf['equivalent_cycles']:.0f} | {fc['equivalent_cycles']:.0f} |
| Écrêtage évité (MWh) | {fmt(pf['curtailed_avoided_mwh'])} | {fmt(fc['curtailed_avoided_mwh'])} |
| CAPEX batterie (€) | {fmt(pf['capex_eur'])} | {fmt(fc['capex_eur'])} |
| VAN batterie (€) | {fmt(pf['npv_eur'])} | {fmt(fc['npv_eur'])} |
| TRI | {irr_txt(pf['irr'])} | {irr_txt(fc['irr'])} |
| LCOS (€/MWh) | {pf['lcos_eur_mwh']:.0f} | {fc['lcos_eur_mwh']:.0f} |
| CAPEX d'équilibre (VAN = 0), €/kWh tout compris | {pf['breakeven_capex_eur_kwh']:.0f} | {fc['breakeven_capex_eur_kwh']:.0f} |

CAPEX supposé : {pf['capex_eur'] / (sc.battery.energy_mwh * 1000):.0f} €/kWh tout compris.

La prévision capte **{capture_ratio:.0%}** de la valeur obtenue avec une information parfaite.
Prévision des prix : MAE {fmetrics['mae_xgb']:.1f} €/MWh (XGBoost) contre {fmetrics['mae_naive_d1']:.1f} €/MWh (naïf « même heure J-1 »).

## Dimensionnement (information parfaite)
Meilleure VAN : **{best['power_mw']:g} MW × {best['duration_h']:g} h** → VAN {fmt(best['npv_eur'])} €, TRI {irr_txt(best['irr'])}.

Temps de calcul : {time.time() - t0:.0f} s
"""
    (OUT / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()

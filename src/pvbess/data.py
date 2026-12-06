"""Input data: hourly PV production (PVGIS) and day-ahead prices (OMIE, Spain).

Downloads are cached under data/raw so each source is fetched once. If a source
cannot be reached, a clearly labelled synthetic series lets the pipeline run.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import PVPlant, Site

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
HEADERS = {"User-Agent": "pv-bess-optimizer (student research project)"}
PVGIS_URL = "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc"
OMIE_URL = "https://www.omie.es/es/file-download"


# --------------------------------------------------------------------------- PV
def fetch_pvgis_hourly(site: Site, pv: PVPlant, cache: bool = True) -> pd.Series:
    """Hourly AC output of the PV plant in MW, UTC index, from PVGIS."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    key = f"pvgis_{site.lat:.3f}_{site.lon:.3f}_{site.year}_{pv.tilt_deg:g}_{pv.azimuth_deg:g}_{pv.system_loss_pct:g}.json"
    path = DATA_DIR / key
    if cache and path.exists():
        payload = json.loads(path.read_text())
    else:
        params = {
            "lat": site.lat, "lon": site.lon,
            "startyear": site.year, "endyear": site.year,
            "pvcalculation": 1, "peakpower": 1.0,  # 1 kWp, scaled below
            "loss": pv.system_loss_pct, "angle": pv.tilt_deg, "aspect": pv.azimuth_deg,
            "outputformat": "json",
        }
        r = requests.get(PVGIS_URL, params=params, headers=HEADERS, timeout=60)
        r.raise_for_status()
        payload = r.json()
        path.write_text(json.dumps(payload))
    rows = payload["outputs"]["hourly"]
    idx = pd.to_datetime([row["time"] for row in rows], format="%Y%m%d:%H%M", utc=True).floor("h")
    w_per_kwp = np.array([row["P"] for row in rows], dtype=float)
    # P is in W for 1 kWp -> MW for the plant: W/kWp * (peak_mw*1000 kWp) / 1e6
    mw = w_per_kwp * pv.peak_mw * 1000 / 1e6
    return pd.Series(mw, index=idx, name="pv_mw")


# ----------------------------------------------------------------------- prices
def _parse_marginalpdbc(text: str) -> list[tuple]:
    out = []
    for line in text.splitlines():
        parts = line.strip().split(";")
        if len(parts) >= 6 and parts[0].isdigit() and len(parts[0]) == 4:
            y, m, d, period = (int(p) for p in parts[:4])
            es = float(parts[5].replace(",", "."))
            out.append((y, m, d, period, es))
    return out


def _omie_rows_to_series(rows: list[tuple]) -> pd.Series:
    """Hour period 1..24 (23/25 on DST days) in Madrid local time -> UTC index."""
    df = pd.DataFrame(rows, columns=["y", "m", "d", "period", "price"])
    df = df.drop_duplicates(["y", "m", "d", "period"], keep="last")
    midnight = pd.to_datetime(df[["y", "m", "d"]].rename(columns={"y": "year", "m": "month", "d": "day"}))
    midnight_utc = midnight.dt.tz_localize("Europe/Madrid").dt.tz_convert("UTC")
    ts = midnight_utc + pd.to_timedelta(df["period"] - 1, unit="h")
    s = pd.Series(df["price"].to_numpy(), index=pd.DatetimeIndex(ts), name="price_eur_mwh")
    return s.sort_index()


def fetch_omie_prices(year: int, cache: bool = True) -> pd.Series:
    """Spanish day-ahead marginal price (EUR/MWh), hourly, UTC index.

    OMIE publishes one small text file per day. They are fetched once, politely
    (one request every ~0.3 s, about 2 minutes for a year), then cached as one CSV.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv = DATA_DIR / f"omie_es_{year}.csv"
    if cache and csv.exists():
        s = pd.read_csv(csv, index_col=0).iloc[:, 0]
        s.index = pd.to_datetime(s.index, utc=True)
        return s.rename("price_eur_mwh")
    day_dir = DATA_DIR / f"omie_daily_{year}"  # per-day cache: an interrupted run resumes
    day_dir.mkdir(exist_ok=True)
    session = requests.Session()
    session.headers.update(HEADERS)
    rows: list[tuple] = []
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    for i, day in enumerate(days):
        f = day_dir / f"{day:%Y%m%d}.txt"
        if not f.exists():
            f.write_text(_download_omie_day(session, day), encoding="utf-8")
            time.sleep(0.3)
        day_rows = _parse_marginalpdbc(f.read_text(encoding="utf-8"))
        if not day_rows:
            f.unlink()
            raise ValueError(f"fichier OMIE vide ou inattendu pour le {day:%Y-%m-%d}")
        rows += day_rows
        if i % 60 == 0:
            print(f"  OMIE {day:%Y-%m-%d} ({i + 1}/{len(days)})", flush=True)
    s = _omie_rows_to_series(rows)
    s.to_csv(csv)
    return s


def _download_omie_day(session: requests.Session, day: pd.Timestamp, retries: int = 4) -> str:
    """Latest published version of one day's file, retrying with back-off."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            for version in (1, 2, 3):
                name = f"marginalpdbc_{day:%Y%m%d}.{version}"
                r = session.get(OMIE_URL, params={"parents": "marginalpdbc", "filename": name}, timeout=30)
                if r.status_code == 200 and r.text.startswith("MARGINALPDBC"):
                    return r.text
                if r.status_code not in (404,):
                    r.raise_for_status()
            raise FileNotFoundError(f"aucun fichier OMIE pour le {day:%Y-%m-%d}")
        except FileNotFoundError:
            raise
        except Exception as exc:  # noqa: BLE001  (network / 429 / 5xx)
            last_exc = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"OMIE inaccessible pour le {day:%Y-%m-%d}") from last_exc


# -------------------------------------------------------------------- fallback
def synthetic_prices(index: pd.DatetimeIndex, seed: int = 0) -> pd.Series:
    """A 'duck curve' price series for offline use. Not real market data."""
    rng = np.random.default_rng(seed)
    local = index.tz_convert("Europe/Madrid")
    h = local.hour.to_numpy()
    doy = local.dayofyear.to_numpy()
    solar_season = 0.5 + 0.5 * np.cos(2 * np.pi * (doy - 172) / 365)  # 1 in June
    midday_dip = np.exp(-((h - 13.5) ** 2) / 8)
    evening_peak = np.exp(-((h - 21) ** 2) / 4)
    base = 90 - 70 * midday_dip * (0.4 + 0.6 * solar_season) + 35 * evening_peak
    noise = rng.normal(0, 12, len(index))
    return pd.Series(np.round(base + noise, 2), index=index, name="price_eur_mwh")


def synthetic_pv(index: pd.DatetimeIndex, peak_mw: float, lat: float) -> pd.Series:
    """Clear-sky-ish PV shape with random cloudiness. Not real weather."""
    rng = np.random.default_rng(1)
    local = index.tz_convert("Europe/Madrid")
    h = local.hour.to_numpy() + 0.5
    doy = local.dayofyear.to_numpy()
    decl = 23.44 * np.sin(2 * np.pi * (284 + doy) / 365)
    hour_angle = 15 * (h - 13.5)
    phi, d, w = np.radians(lat), np.radians(decl), np.radians(hour_angle)
    cos_z = np.sin(phi) * np.sin(d) + np.cos(phi) * np.cos(d) * np.cos(w)
    daily_cloud = np.repeat(rng.uniform(0.35, 1.0, len(index) // 24 + 2), 24)[: len(index)]
    out = peak_mw * 0.85 * np.clip(cos_z, 0, None) * daily_cloud
    return pd.Series(out, index=index, name="pv_mw")


# ------------------------------------------------------------------------ main
def load_inputs(site: Site, pv: PVPlant, offline: bool = False) -> tuple[pd.DataFrame, dict]:
    """Aligned hourly frame [pv_mw, price_eur_mwh] and a dict saying where each came from.

    offline=True uses synthetic series. Otherwise a download failure is an error:
    results must never silently rest on made-up data.
    """
    idx = pd.date_range(f"{site.year}-01-01", f"{site.year}-12-31 23:00", freq="h", tz="UTC")
    snap = processed_path(site, pv)
    if not offline and snap.exists():  # bundled snapshot: instant start, no download
        d = pd.read_csv(snap, index_col=0)
        d.index = pd.to_datetime(d.index, utc=True)
        df = pd.DataFrame({"pv_mw": d["pv_mw_per_mwp"] * pv.peak_mw, "price_eur_mwh": d["price_eur_mwh"]})
        return df.reindex(idx), {"pv": "PVGIS 5.3 (JRC)", "price": "OMIE day-ahead Espagne"}
    if offline:
        pv_s = synthetic_pv(idx, pv.peak_mw, site.lat)
        price_s = synthetic_prices(idx)
        sources = {"pv": "synthétique (hors ligne)", "price": "synthétique (hors ligne)"}
    else:
        pv_s = fetch_pvgis_hourly(site, pv)
        price_s = fetch_omie_prices(site.year)
        sources = {"pv": "PVGIS 5.3 (JRC)", "price": "OMIE day-ahead Espagne"}
    df = pd.concat([pv_s.reindex(idx), price_s.reindex(idx)], axis=1)
    df["pv_mw"] = df["pv_mw"].fillna(0.0).clip(lower=0)
    df["price_eur_mwh"] = df["price_eur_mwh"].interpolate(limit_direction="both")
    if not offline:
        snap.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"pv_mw_per_mwp": (df["pv_mw"] / pv.peak_mw).round(5),
                      "price_eur_mwh": df["price_eur_mwh"]}).to_csv(snap)
    return df, sources


def processed_path(site: Site, pv: PVPlant) -> Path:
    """Hourly snapshot (PV per MWp + price) shipped with the repo for this site/year/orientation."""
    return (DATA_DIR.parent / "processed"
            / f"inputs_{site.year}_{site.lat:.2f}_{site.lon:.2f}_{pv.tilt_deg:g}_{pv.azimuth_deg:g}_{pv.system_loss_pct:g}.csv")

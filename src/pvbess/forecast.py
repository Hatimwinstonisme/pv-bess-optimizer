"""Day-ahead price forecast with XGBoost.

On the Iberian day-ahead market, bids for day D close at noon on D-1, when the
prices of D-1 are already public. Every feature below is therefore known at bid
time: calendar, prices lagged by >= 24 h, and the PV profile of D (standing in
for a solar production forecast, i.e. an optimistic weather forecast).

To get a full year of out-of-sample forecasts from one year of data, each
month is predicted by a model trained on the other eleven (blocked
cross-fitting). This leaks some seasonal knowledge, and that is stated in the README.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    local = df.index.tz_convert("Europe/Madrid")
    p = df["price_eur_mwh"]
    X = pd.DataFrame(index=df.index)
    X["hour"] = local.hour
    X["dow"] = local.dayofweek
    X["month"] = local.month
    X["is_weekend"] = (local.dayofweek >= 5).astype(int)
    X["pv_mw"] = df["pv_mw"]
    X["pv_daily_mwh"] = df["pv_mw"].groupby(local.date).transform("sum").to_numpy()
    for lag in (24, 48, 72, 168):
        X[f"price_lag_{lag}h"] = p.shift(lag)
    X["price_mean_d1"] = p.shift(24).rolling(24).mean()
    X["price_min_d1"] = p.shift(24).rolling(24).min()
    X["price_max_d1"] = p.shift(24).rolling(24).max()
    return X


def crossfit_forecast(df: pd.DataFrame, seed: int = 42) -> tuple[pd.Series, dict]:
    X = make_features(df)
    y = df["price_eur_mwh"]
    month = X["month"]
    pred = pd.Series(np.nan, index=df.index, name="price_forecast")
    for mth in sorted(month.unique()):
        train = (month != mth) & X.notna().all(axis=1)
        test = month == mth
        model = XGBRegressor(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=-1,
        )
        model.fit(X[train], y[train])
        pred[test] = model.predict(X[test])
    # naive baseline: same hour yesterday
    naive = y.shift(24).bfill()
    ok = pred.notna()
    err = y[ok] - pred[ok]
    metrics = {
        "mae_xgb": float(err.abs().mean()),
        "rmse_xgb": float(np.sqrt((err**2).mean())),
        "mae_naive_d1": float((y[ok] - naive[ok]).abs().mean()),
    }
    return pred.fillna(naive), metrics

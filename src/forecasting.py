"""
forecasting.py
================
ML-based freight-rate forecasting, one model per trade route.

Approach
--------
For every Route_ID in `5_Routes_Monthly_Freight_Report` we build a monthly
feature table combining:
    - lag features of the route's own freight rate (t-1, t-3, t-6, t-12)
    - rolling mean / rolling std of the freight rate (3m, 6m)
    - month-of-year (seasonality, sin/cos encoded)
    - LAG-1 (last-known-month) monthly-averaged exogenous market drivers from
      `Global_Freight.xlsx` (Baltic Dry Index, bunker fuel price, dry-bulk
      Capesize benchmark, fleet-active ratio) and crude-oil context from
      `SIH_Data_F.xlsx` (Brent, India crude basket).

A GradientBoostingRegressor is trained per route.

Leakage fix (see `EXOG_RAW_COLS` / `_lag1` columns)
-----------------------------------------------------
Earlier versions merged the *same-month* average of each exogenous driver onto
the target row. That is look-ahead leakage: at real forecast time, this
month's average bunker price / BDI is not yet known — only last month's is,
plus a trend-projection of what this month might be. Every exogenous feature
is now explicitly lagged by one month (`_lag1`) so training and production
forecasting use identically-timed information. See `build_route_feature_table`.

Honest accuracy (see `backtest_route`)
-----------------------------------------
Accuracy is no longer reported from a single 12-month, one-step-ahead holdout.
`backtest_route` runs a genuine walk-forward backtest: the model is trained
once on data strictly before a `test_months`-month window (default 36), then
for every possible origin inside that window it recursively forecasts 1..6
months ahead (exactly the production code path), and compares against a
persistence-naive baseline (`next month = last known month`) and a
seasonal-naive baseline (`this month = same month last year`). Run
`python -m src.forecasting` to see the full comparison table, including a
"skill score" that can be negative if the model does not beat naive.

Public API
----------
    train_all_route_models(data, models_dir)     -> trains + pickles 1 model/route,
                                                      also runs & stores the walk-forward backtest
    backtest_route(route_id, data, ...)           -> honest walk-forward accuracy vs naive baselines
    forecast_route(route_id, months_ahead, data, models_dir) -> DataFrame forecast
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

from src.data_loader import load_all

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

LAGS = [1, 3, 6, 12]
ROLLS = [3, 6]

EXOG_COLS = [
    "Baltic_Dry_Index_BDI",
    "Bunker_Fuel_Price_USD_MT",
    "Dry_Bulk_Capesize_Benchmark_USD_Day",
    "Fleet_Active_Ratio_Pct",
]
# Slower-moving crude-oil context, held flat (not trended) when forecasting forward
CRUDE_CONTEXT_COLS = ["Brent_Global_Benchmark_USD_bbl", "India_Basket_Price_USD_bbl"]
EXOG_RAW_COLS = EXOG_COLS + CRUDE_CONTEXT_COLS


MARKET_ERAS = [
    "China WTO Expansion",
    "2008 Super-Peak & GFC Crash",
    "Post-Crisis Overcapacity Slump",
    "COVID-19 Disruption Supercycle",
    "Red Sea Crisis & Geopolitical Shift",
]
ERA_FEATURE_COLS = [f"era_{i}" for i in range(len(MARKET_ERAS))]


def _monthly_global_drivers(global_daily_df: pd.DataFrame) -> pd.DataFrame:
    """Resample the genuine-daily Global_Freight sheet down to monthly averages,
    plus the dominant (mode) labelled Market_Era for that month — explicit
    regime information the model was previously blind to."""
    g = global_daily_df.copy()
    g["Month"] = g["Date"].dt.to_period("M").dt.to_timestamp()
    monthly = g.groupby("Month")[EXOG_COLS].mean().reset_index()
    era_monthly = g.groupby("Month")["Market_Era"].agg(lambda s: s.mode().iloc[0]).reset_index()
    return monthly.merge(era_monthly, on="Month", how="left")


def _monthly_crude_context(bunker_df: pd.DataFrame) -> pd.DataFrame:
    """Supplementary monthly-average crude-oil context from the original workbook."""
    b = bunker_df.copy()
    b["Month"] = b["Date"].dt.to_period("M").dt.to_timestamp()
    cols = ["Brent_Global_Benchmark_USD_bbl", "India_Basket_Price_USD_bbl"]
    monthly = b.groupby("Month")[cols].mean().reset_index()
    return monthly


def _linear_trend_forecast(series: pd.Series, months_ahead: int, lookback: int = 24) -> np.ndarray:
    """
    Fits a simple linear trend on the trailing `lookback` months of `series` and
    extrapolates it `months_ahead` steps forward. Used to project exogenous
    market drivers (BDI, bunker price, Capesize benchmark, fleet ratio) instead
    of naively holding them flat.
    """
    s = series.dropna().tail(lookback).reset_index(drop=True)
    if len(s) < 3:
        # not enough history to fit a trend -> flat hold as a safe fallback
        return np.full(months_ahead, series.dropna().iloc[-1] if series.dropna().size else np.nan)
    x = np.arange(len(s))
    coeffs = np.polyfit(x, s.values, 1)
    future_x = np.arange(len(s), len(s) + months_ahead)
    forecast = np.polyval(coeffs, future_x)
    return forecast


def build_route_feature_table(route_id: str, data: dict) -> pd.DataFrame:
    """Builds the full feature table (X + y) for one route, sorted by Month.

    IMPORTANT (leakage fix): all exogenous market-driver columns are lagged by
    one month (`_lag1`) before being used as features. Earlier versions merged
    the *same-month* monthly-average BDI/bunker/Capesize/fleet-ratio onto the
    target row — i.e. the model was trained and backtested on a piece of
    information (this month's average) that does not exist yet at the moment
    you'd actually want a forecast (only trend-projections of it do). Lagging
    everything by one month means training and real-world forecasting use
    identically-timed information: only what was already known at the end of
    the previous month.
    """
    routes = data["routes_freight"]
    r = routes[routes["Route_ID"] == route_id].sort_values("Month").reset_index(drop=True)
    if r.empty:
        raise ValueError(f"Unknown Route_ID: {route_id}")

    monthly_drivers = _monthly_global_drivers(data["global_daily_freight"])
    monthly_crude = _monthly_crude_context(data["bunker_fuel"])

    df = r.merge(monthly_drivers, on="Month", how="left").merge(monthly_crude, on="Month", how="left")
    df = df.sort_values("Month").reset_index(drop=True)

    for col in EXOG_RAW_COLS:
        df[f"{col}_lag1"] = df[col].shift(1)

    # Regime feature: last-known Market_Era, one-hot encoded, lagged by 1 month
    # (regimes persist for years, so holding it at its last-known value across
    # a 1-6 month forecast horizon is a safe, transparent assumption).
    df["Market_Era_lag1"] = df["Market_Era"].shift(1)
    for i, era in enumerate(MARKET_ERAS):
        df[f"era_{i}"] = (df["Market_Era_lag1"] == era).astype(int)

    target = "Freight_Rate_USD_Per_MT"
    for lag in LAGS:
        df[f"lag_{lag}"] = df[target].shift(lag)
    for w in ROLLS:
        df[f"roll_mean_{w}"] = df[target].shift(1).rolling(w).mean()
        df[f"roll_std_{w}"] = df[target].shift(1).rolling(w).std()

    # --- Momentum / volatility / cross-market signals ---
    # All built strictly from already-lagged (t-1 or earlier) values, so none of
    # this introduces new leakage on top of what's already lagged above.
    df["lag_2"] = df[target].shift(2)
    df["momentum_1_3"] = (df["lag_1"] / df["lag_3"] - 1).replace([np.inf, -np.inf], np.nan)
    df["momentum_3_6"] = (df["lag_3"] / df[target].shift(6) - 1).replace([np.inf, -np.inf], np.nan)
    df["pct_change_1"] = (df["lag_1"] / df["lag_2"] - 1).replace([np.inf, -np.inf], np.nan)
    df["roll_std_12"] = df[target].shift(1).rolling(12).std()
    # Volatility regime: is recent (12mo) volatility high relative to the route's
    # own longer-run (36mo) volatility? >1 = choppier-than-usual market.
    roll_std_36 = df[target].shift(1).rolling(36).std()
    df["vol_regime_ratio"] = (df["roll_std_12"] / roll_std_36).replace([np.inf, -np.inf], np.nan)

    for col in EXOG_COLS:
        lag_col = f"{col}_lag1"
        df[f"{col}_momentum_3"] = (df[lag_col] / df[lag_col].shift(3) - 1).replace([np.inf, -np.inf], np.nan)

    df["freight_vs_bdi"] = (df["lag_1"] / df["Baltic_Dry_Index_BDI_lag1"]).replace([np.inf, -np.inf], np.nan)
    df["freight_vs_capesize"] = (df["lag_1"] / df["Dry_Bulk_Capesize_Benchmark_USD_Day_lag1"] * 1000).replace([np.inf, -np.inf], np.nan)
    # Fleet-demand imbalance proxy: rising active-fleet ratio with flat/falling BDI
    # suggests supply growing faster than demand (softer market ahead), and vice versa.
    df["fleet_bdi_imbalance"] = (
        df["Fleet_Active_Ratio_Pct_momentum_3"] - df["Baltic_Dry_Index_BDI_momentum_3"]
    )

    df["month_num"] = df["Month"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * df["month_num"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month_num"] / 12)

    df["Distance_Nautical_Miles"] = df["Distance_Nautical_Miles"].astype(float)
    df["Bunker_Fuel_Burn_Per_Voyage_MT"] = df["Bunker_Fuel_Burn_Per_Voyage_MT"].astype(float)

    # Alternative target for experimentation: month-over-month CHANGE rather than
    # the level (see `target_mode="delta"` in backtest_route / _forecast_freight_recursive).
    df[DELTA_COL] = df[target] - df[target].shift(1)

    return df


FEATURE_COLS = (
    [f"lag_{l}" for l in LAGS]
    + [f"roll_mean_{w}" for w in ROLLS]
    + [f"roll_std_{w}" for w in ROLLS]
    + ["month_sin", "month_cos"]
    + [f"{c}_lag1" for c in EXOG_RAW_COLS]
    + ERA_FEATURE_COLS
    + ["Distance_Nautical_Miles", "Bunker_Fuel_Burn_Per_Voyage_MT"]
)
# Extended feature set used by the direct per-horizon architecture (src/direct_forecast.py):
# adds lag_2, momentum/pct-change, longer volatility, a volatility-regime ratio, and
# cross-market signals (freight-vs-BDI, freight-vs-Capesize, fleet-demand imbalance).
MOMENTUM_FEATURE_COLS = [
    "lag_2", "momentum_1_3", "momentum_3_6", "pct_change_1",
    "roll_std_12", "vol_regime_ratio",
    "Baltic_Dry_Index_BDI_momentum_3", "Bunker_Fuel_Price_USD_MT_momentum_3",
    "Dry_Bulk_Capesize_Benchmark_USD_Day_momentum_3", "Fleet_Active_Ratio_Pct_momentum_3",
    "freight_vs_bdi", "freight_vs_capesize", "fleet_bdi_imbalance",
]
FEATURE_COLS_EXTENDED = FEATURE_COLS + MOMENTUM_FEATURE_COLS
# "Pruned" variant: drop long-horizon lags (t-6, t-12) and the 6-month rolling
# window, keeping only short-term memory (t-1, t-3, 3-month rolling stats).
# Long lags on a highly autocorrelated series mostly add noise for a tree model
# to (over)fit to; tested as SHORT_LAGS/SHORT_ROLLS below.
SHORT_LAGS = [1, 3]
SHORT_ROLLS = [3]
FEATURE_COLS_PRUNED = (
    [f"lag_{l}" for l in SHORT_LAGS]
    + [f"roll_mean_{w}" for w in SHORT_ROLLS]
    + [f"roll_std_{w}" for w in SHORT_ROLLS]
    + ["month_sin", "month_cos"]
    + [f"{c}_lag1" for c in EXOG_RAW_COLS]
    + ERA_FEATURE_COLS
    + ["Distance_Nautical_Miles", "Bunker_Fuel_Burn_Per_Voyage_MT"]
)
TARGET_COL = "Freight_Rate_USD_Per_MT"
DELTA_COL = "target_delta"

# GBR hyperparameter presets
GBR_DEFAULT = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)
# "Conservative" variant: shallower/fewer/slower trees, higher min_samples_leaf
# (sklearn GBR's nearest equivalent to XGBoost's min_child_weight) and heavier
# row/column subsampling -- forces the model to fit only strong, repeated
# patterns rather than idiosyncratic noise in a ~250-row training set.
GBR_CONSERVATIVE = dict(n_estimators=80, max_depth=2, learning_rate=0.02,
                         min_samples_leaf=20, min_samples_split=40,
                         subsample=0.5, max_features=0.6, random_state=42)

# Explicit leakage guard: this column is Freight_Rate_USD_Per_MT * 75000 (a direct
# derivative of the forecasting target). It must never appear in any feature set.
for _fc in (FEATURE_COLS, FEATURE_COLS_PRUNED):
    assert "Total_Estimated_Voyage_Freight_USD_75kMT" not in _fc, "LEAKAGE: target-derived column in features"
    assert all(c not in _fc for c in EXOG_RAW_COLS), \
        "LEAKAGE: a same-month (non-lagged) exogenous driver made it into a feature set"


def train_route_model(route_id: str, data: dict, holdout_months: int = 12,
                       feature_cols=None, gbr_kwargs=None):
    """Fits the legacy recursive model on all data except the final `holdout_months`
    (chronological split — never shuffled). The held-out tail is NOT used for
    the headline accuracy claim (see `backtest_route` for that); it exists only
    so the returned model object matches what `backtest_route` evaluates.

    Defaults to `GBR_CONSERVATIVE`. This recursive path is retained for
    comparison and regression tests; production forecasts use direct_forecast."""
    feature_cols = feature_cols or FEATURE_COLS
    gbr_kwargs = gbr_kwargs or GBR_CONSERVATIVE
    df = build_route_feature_table(route_id, data).dropna(subset=feature_cols + [TARGET_COL])
    df = df.reset_index(drop=True)
    split = max(len(df) - holdout_months, int(len(df) * 0.8))
    train = df.iloc[:split]

    model = GradientBoostingRegressor(**gbr_kwargs)
    model.fit(train[feature_cols], train[TARGET_COL])
    return model, df, split


def _forecast_freight_recursive(model, df: pd.DataFrame, origin_idx: int, horizon: int,
                                 feature_cols=None, target_mode: str = "level") -> list:
    """
    Genuine walk-forward recursive forecast: predicts `horizon` months starting
    right after row `origin_idx`, using ONLY information available up to and
    including `origin_idx` (no peeking at later rows). This is exactly the
    logic `forecast_route` uses in production, factored out here so the
    backtest evaluates the real multi-step forecasting path, not a shortcut
    one-step-ahead approximation.

    `target_mode="delta"` makes the model predict the month-over-month CHANGE
    instead of the level; the level is reconstructed as `lag_1 + predicted_delta`.
    """
    feature_cols = feature_cols or FEATURE_COLS
    series = df[TARGET_COL].iloc[:origin_idx + 1].tolist()
    origin_month = df["Month"].iloc[origin_idx]

    last_known, trend_fc = {}, {}
    for col in EXOG_RAW_COLS:
        hist = df[col].iloc[:origin_idx + 1].dropna()
        last_known[col] = float(hist.iloc[-1]) if len(hist) else np.nan
        if col in EXOG_COLS and horizon > 1:
            trend_fc[col] = _linear_trend_forecast(hist, horizon - 1)

    # Regime (Market_Era) held flat at its last-known value across the horizon
    era_hist = df["Market_Era_lag1"].iloc[:origin_idx + 1].dropna()
    last_era = era_hist.iloc[-1] if len(era_hist) else None
    era_feat_values = {f"era_{i}": int(last_era == era) for i, era in enumerate(MARKET_ERAS)}

    preds = []
    for step in range(1, horizon + 1):
        feat = {}
        for lag in LAGS:
            feat[f"lag_{lag}"] = series[-lag] if len(series) >= lag else np.nan
        for w in ROLLS:
            window = series[-w:] if len(series) >= w else series
            feat[f"roll_mean_{w}"] = float(np.mean(window))
            feat[f"roll_std_{w}"] = float(np.std(window)) if len(window) > 1 else 0.0
        future_month = origin_month + pd.DateOffset(months=step)
        feat["month_sin"] = np.sin(2 * np.pi * future_month.month / 12)
        feat["month_cos"] = np.cos(2 * np.pi * future_month.month / 12)
        for col in EXOG_RAW_COLS:
            if col in EXOG_COLS:
                path = [last_known[col]] + (list(trend_fc[col]) if horizon > 1 else [])
            else:
                path = [last_known[col]] * horizon  # slow-moving context, held flat
            feat[f"{col}_lag1"] = path[step - 1]
        feat.update(era_feat_values)
        feat["Distance_Nautical_Miles"] = df["Distance_Nautical_Miles"].iloc[origin_idx]
        feat["Bunker_Fuel_Burn_Per_Voyage_MT"] = df["Bunker_Fuel_Burn_Per_Voyage_MT"].iloc[origin_idx]

        X = pd.DataFrame([feat])[feature_cols]
        raw_pred = float(model.predict(X)[0])
        pred = (feat["lag_1"] + raw_pred) if target_mode == "delta" else raw_pred
        preds.append(pred)
        series.append(pred)
    return preds


def backtest_route(route_id: str, data: dict, test_months: int = 48, max_horizon: int = 6,
                    selection_fraction: float = 0.5, retrain_each_origin: bool = True,
                    feature_cols=None, gbr_kwargs=None, target_mode: str = "level",
                    alpha_grid=None) -> dict:
    """
    Honest, walk-forward backtest — AND the source of the per-horizon BLEND
    WEIGHT between the ML model and naive persistence used in production
    (see `forecast_route`).

    `retrain_each_origin=True` (default) uses an EXPANDING WINDOW: the model is
    re-fit at every origin using all data up to that point, mirroring the fact
    that `train_models.py` is meant to be re-run as new months of data arrive.
    This matters a lot here: this route's freight rates move through distinct,
    labelled market regimes (see `data/Global_Freight.xlsx`'s "Market Cycles
    Summary" sheet). A model trained once and never refreshed is blind to a
    regime shift it hasn't seen; naive persistence isn't.

    `feature_cols` / `gbr_kwargs` / `target_mode` let this same function run
    every variant investigated to try to beat naive persistence:
      - feature_cols=FEATURE_COLS_PRUNED : drop long lags (t-6, t-12) and the
        6-month rolling window, keep only short-term memory.
      - gbr_kwargs=GBR_CONSERVATIVE : shallower/fewer trees, higher
        min_samples_leaf/split, heavier subsampling.
      - target_mode="delta" : predict the month-over-month change instead of
        the level.
    See `python -m src.forecasting --experiment` for the side-by-side results.

    For every origin month inside the test window, the model recursively
    forecasts 1..max_horizon months ahead, and is compared against a
    persistence-naive baseline (next month = last known month) and a
    seasonal-naive baseline (this month = same month last year).

    The `test_months` window is split chronologically into a SELECTION half
    (used only to grid-search, per forecast horizon, the BLEND WEIGHT alpha in
    `final_pred = alpha * model_pred + (1-alpha) * naive_pred` that minimizes
    MAPE — alpha=0 is pure naive, alpha=1 is pure model, anything between is a
    genuine blend, generalizing the earlier binary model-or-naive switch) and a
    VALIDATION half (used only to report how that chosen alpha performs —
    genuinely out-of-sample from both the model's training AND the alpha
    choice itself).
    """
    feature_cols = feature_cols or FEATURE_COLS
    gbr_kwargs = gbr_kwargs or GBR_CONSERVATIVE
    alpha_grid = alpha_grid if alpha_grid is not None else [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
    y_col = DELTA_COL if target_mode == "delta" else TARGET_COL

    df = build_route_feature_table(route_id, data).dropna(subset=feature_cols + [TARGET_COL, DELTA_COL]).reset_index(drop=True)
    n = len(df)
    split = n - test_months
    if split < max(LAGS) + 12:
        raise ValueError(f"Not enough history for a {test_months}-month holdout on {route_id}")

    def _fit(train_df):
        m = GradientBoostingRegressor(**gbr_kwargs)
        m.fit(train_df[feature_cols], train_df[y_col])
        return m

    static_model = None if retrain_each_origin else _fit(df.iloc[:split])

    rows = []
    for origin_idx in range(split - 1, n - 1):
        max_h = min(max_horizon, n - 1 - origin_idx)
        if max_h < 1:
            continue
        model = _fit(df.iloc[:origin_idx + 1]) if retrain_each_origin else static_model
        preds = _forecast_freight_recursive(model, df, origin_idx, max_h,
                                             feature_cols=feature_cols, target_mode=target_mode)
        for h in range(1, max_h + 1):
            target_idx = origin_idx + h
            seasonal_idx = target_idx - 12
            rows.append({
                "origin_idx": origin_idx,
                "horizon": h,
                "actual": df[TARGET_COL].iloc[target_idx],
                "model_pred": preds[h - 1],
                "naive_pred": df[TARGET_COL].iloc[origin_idx],  # persistence
                "seasonal_pred": df[TARGET_COL].iloc[seasonal_idx] if seasonal_idx >= 0 else np.nan,
            })
    res = pd.DataFrame(rows)

    def _mape(actual, pred):
        mask = pred.notna()
        return float(mean_absolute_percentage_error(actual[mask], pred[mask]) * 100) if mask.any() else None

    def _mae(actual, pred):
        mask = pred.notna()
        return float(mean_absolute_error(actual[mask], pred[mask])) if mask.any() else None

    # --- split into SELECTION (choose blend weight) vs VALIDATION (honestly report it) ---
    unique_origins = sorted(res["origin_idx"].unique())
    cut = int(len(unique_origins) * selection_fraction)
    selection_origins = set(unique_origins[:cut])
    validation_origins = set(unique_origins[cut:])
    sel = res[res["origin_idx"].isin(selection_origins)]
    val = res[res["origin_idx"].isin(validation_origins)].copy()

    strategy = {}  # per-horizon blend weight alpha in [0, 1]
    for h in sorted(sel["horizon"].unique()):
        s = sel[sel["horizon"] == h]
        best_alpha, best_mape = 0.0, _mape(s["actual"], s["naive_pred"])
        for a in alpha_grid:
            blended = a * s["model_pred"] + (1 - a) * s["naive_pred"]
            m = _mape(s["actual"], blended)
            if m is not None and (best_mape is None or m < best_mape):
                best_alpha, best_mape = a, m
        strategy[int(h)] = best_alpha

    def _blend_pred(row):
        a = strategy.get(int(row["horizon"]), 0.0)
        return a * row["model_pred"] + (1 - a) * row["naive_pred"]

    val["hybrid_pred"] = val.apply(_blend_pred, axis=1)

    validation = {
        "n_observations": int(len(val)),
        "hybrid_MAPE_pct": round(_mape(val["actual"], val["hybrid_pred"]), 2),
        "model_only_MAPE_pct": round(_mape(val["actual"], val["model_pred"]), 2),
        "naive_MAPE_pct": round(_mape(val["actual"], val["naive_pred"]), 2),
    }
    validation["hybrid_beats_naive"] = bool(validation["hybrid_MAPE_pct"] < validation["naive_MAPE_pct"])
    validation["hybrid_beats_model_only"] = bool(validation["hybrid_MAPE_pct"] < validation["model_only_MAPE_pct"])

    # --- full-window (non-validation-held-out) numbers, kept for transparency/comparison ---
    overall = {
        "n_observations": int(len(res)),
        "model_MAPE_pct": round(_mape(res["actual"], res["model_pred"]), 2),
        "naive_MAPE_pct": round(_mape(res["actual"], res["naive_pred"]), 2),
        "seasonal_naive_MAPE_pct": round(_mape(res["actual"], res["seasonal_pred"]), 2),
        "model_MAE_usd_per_mt": round(_mae(res["actual"], res["model_pred"]), 3),
        "naive_MAE_usd_per_mt": round(_mae(res["actual"], res["naive_pred"]), 3),
    }
    overall["skill_vs_naive_pct"] = round(
        (1 - overall["model_MAPE_pct"] / overall["naive_MAPE_pct"]) * 100, 1
    ) if overall["naive_MAPE_pct"] else None
    overall["beats_naive"] = bool(overall["model_MAPE_pct"] < overall["naive_MAPE_pct"])
    overall["strategy_by_horizon"] = strategy
    overall["validation"] = validation
    overall["beats_naive"] = validation["hybrid_beats_naive"]  # headline claim = the honest, validated one

    by_horizon = []
    for h in sorted(res["horizon"].unique()):
        sub = res[res["horizon"] == h]
        by_horizon.append({
            "horizon_months": int(h),
            "n": int(len(sub)),
            "model_MAPE_pct": round(_mape(sub["actual"], sub["model_pred"]), 2),
            "naive_MAPE_pct": round(_mape(sub["actual"], sub["naive_pred"]), 2),
            "strategy_chosen": strategy.get(int(h)),
        })

    return {"route_id": route_id, "overall": overall, "by_horizon": by_horizon,
            "strategy": strategy, "validation": validation, "raw": res}


def train_all_route_models(data: dict = None, models_dir: str = MODELS_DIR, verbose: bool = True,
                            backtest_months: int = 48, feature_cols=None, gbr_kwargs=None,
                            target_mode: str = "level"):
    """Trains the production model per route (fit on all-but-last-12-months) AND
    runs the honest walk-forward backtest (fit on all-but-last-`backtest_months`,
    with a further selection/validation split inside that window — see
    `backtest_route`) to produce trustworthy accuracy metrics AND the per-horizon
    model/naive BLEND WEIGHT used by `forecast_route`. The production model, the
    backtest summary, and the chosen blend weights are all saved."""
    if data is None:
        data = load_all()
    os.makedirs(models_dir, exist_ok=True)
    feature_cols = feature_cols or FEATURE_COLS
    gbr_kwargs = gbr_kwargs or GBR_CONSERVATIVE

    route_ids = data["routes_freight"]["Route_ID"].unique()
    all_metrics = {}
    for rid in route_ids:
        model, _, _ = train_route_model(rid, data, holdout_months=12,
                                         feature_cols=feature_cols, gbr_kwargs=gbr_kwargs)
        with open(os.path.join(models_dir, f"model_{rid}.pkl"), "wb") as f:
            pickle.dump(model, f)

        bt = backtest_route(rid, data, test_months=backtest_months,
                             feature_cols=feature_cols, gbr_kwargs=gbr_kwargs, target_mode=target_mode)
        all_metrics[rid] = bt["overall"]
        all_metrics[rid]["by_horizon"] = bt["by_horizon"]
        with open(os.path.join(models_dir, f"strategy_{rid}.pkl"), "wb") as f:
            pickle.dump(bt["strategy"], f)

        if verbose:
            v = bt["validation"]
            flag = "✅ hybrid beats naive" if v["hybrid_beats_naive"] else "❌ hybrid DOES NOT beat naive"
            alphas = {h: a for h, a in bt["strategy"].items()}
            print(f"[{rid}] VALIDATION (out-of-sample, {v['n_observations']} obs): "
                  f"hybrid MAPE={v['hybrid_MAPE_pct']}%  model-only MAPE={v['model_only_MAPE_pct']}%  "
                  f"naive MAPE={v['naive_MAPE_pct']}%  alpha-by-horizon={alphas}  {flag}")

    with open(os.path.join(models_dir, "metrics.pkl"), "wb") as f:
        pickle.dump(all_metrics, f)
    return all_metrics


def _load_model(route_id: str, models_dir: str = MODELS_DIR):
    path = os.path.join(models_dir, f"model_{route_id}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No trained model for {route_id}. Run `python train_models.py` first."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


def _load_strategy(route_id: str, models_dir: str = MODELS_DIR) -> dict:
    """Per-horizon {1..6: alpha in [0,1]} blend weight chosen by `backtest_route`,
    where `final = alpha*model + (1-alpha)*naive`. Falls back to pure ML model
    (alpha=1) if no strategy file exists yet (e.g. models trained before this
    feature was added)."""
    path = os.path.join(models_dir, f"strategy_{route_id}.pkl")
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as f:
        return pickle.load(f)


def forecast_route(route_id: str, months_ahead: int = 6, data: dict = None,
                    models_dir: str = MODELS_DIR) -> pd.DataFrame:
    """
    Production forecast: for each month in the horizon, blends the ML model's
    prediction with naive persistence using the per-horizon weight alpha that
    was empirically shown to minimize error in `backtest_route`'s out-of-sample
    validation slice (stored per-route in `models/strategy_{route_id}.pkl`):
    `final = alpha * model_pred + (1-alpha) * naive_pred`. alpha=0 is pure
    naive, alpha=1 is pure ML, and anything between is a genuine blend — this
    generalizes the earlier all-or-nothing switch to whatever mixture the data
    actually supports at each horizon.

    Every exogenous driver used by the ML path is lag-1 (last-known-month) or
    a trend-projection of it — never a same-month value — matching exactly
    what was backtested.
    """
    if data is None:
        data = load_all()
    model = _load_model(route_id, models_dir)
    strategy = _load_strategy(route_id, models_dir)
    df = build_route_feature_table(route_id, data)
    df_valid = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    origin_idx = len(df_valid) - 1
    last_month = df_valid["Month"].iloc[origin_idx]
    last_known_value = float(df_valid[TARGET_COL].iloc[origin_idx])

    model_preds = _forecast_freight_recursive(model, df_valid, origin_idx, months_ahead)

    forecasts = []
    for step in range(1, months_ahead + 1):
        alpha = strategy.get(step, 1.0)
        level = alpha * model_preds[step - 1] + (1 - alpha) * last_known_value
        method = "naive" if alpha == 0 else ("model" if alpha == 1 else f"blend (α={alpha})")
        forecasts.append({
            "Month": last_month + pd.DateOffset(months=step),
            "Forecast_Freight_Rate_USD_Per_MT": round(level, 2),
            "Method": method,
        })
    return pd.DataFrame(forecasts)


def run_experiment(data: dict = None, routes=None, test_months: int = 48):
    """
    Side-by-side comparison of every lever tried to beat naive persistence:
      baseline    : current production config (full features, default GBR, level target)
      pruned      : FEATURE_COLS_PRUNED (drop long lags / 6mo rolling window)
      conservative: GBR_CONSERVATIVE (heavier regularization)
      delta       : target_mode="delta" (predict month-over-month change)
      blend       : baseline features/params, but reports the ALREADY-BLENDED
                    hybrid result (this is what every other row could also do —
                    shown separately since it's "free" on top of any variant)
    Reports validation-set MAPE (genuinely out-of-sample) for each, per route.
    """
    if data is None:
        data = load_all()
    routes = routes or list(data["routes_freight"]["Route_ID"].unique())

    variants = {
        "baseline (level, full feats, default GBR)": dict(feature_cols=FEATURE_COLS, gbr_kwargs=GBR_DEFAULT, target_mode="level"),
        "pruned features": dict(feature_cols=FEATURE_COLS_PRUNED, gbr_kwargs=GBR_DEFAULT, target_mode="level"),
        "conservative GBR": dict(feature_cols=FEATURE_COLS, gbr_kwargs=GBR_CONSERVATIVE, target_mode="level"),
        "delta target": dict(feature_cols=FEATURE_COLS, gbr_kwargs=GBR_DEFAULT, target_mode="delta"),
    }

    print(f"{'route':10s} {'variant':38s} {'model-only MAPE':>16s} {'blended MAPE':>13s} {'naive MAPE':>11s}  beats naive?")
    print("-" * 100)
    summary = {}
    for rid in routes:
        summary[rid] = {}
        for name, kwargs in variants.items():
            bt = backtest_route(rid, data, test_months=test_months, **kwargs)
            v = bt["validation"]
            flag = "✅" if v["hybrid_beats_naive"] else "❌"
            print(f"{rid:10s} {name:38s} {v['model_only_MAPE_pct']:14.2f}%  {v['hybrid_MAPE_pct']:11.2f}%  "
                  f"{v['naive_MAPE_pct']:9.2f}%  {flag}")
            summary[rid][name] = v
        print("-" * 100)
    return summary


if __name__ == "__main__":
    import sys
    data = load_all()

    if "--experiment" in sys.argv:
        print("Running side-by-side comparison of all four improvement levers ", end="")
        print("(pruned features, conservative regularization, delta target, and the\n"
              "always-on continuous model/naive blend) against the naive baseline...\n")
        run_experiment(data)
        sys.exit(0)

    print("Training production models + running honest walk-forward backtest ", end="")
    print("(48-month window: 24mo blend-weight selection + 24mo held-out validation,\n"
          "vs. naive & seasonal-naive baselines)...\n")
    metrics = train_all_route_models(data)

    sample_route = data["routes_freight"]["Route_ID"].unique()[0]
    print(f"\nSample forecast for {sample_route}:")
    print(forecast_route(sample_route, months_ahead=6, data=data))

    print(f"\nAccuracy by forecast horizon for {sample_route} (full backtest window):")
    for row in metrics[sample_route]["by_horizon"]:
        print(f"  +{row['horizon_months']}mo  (n={row['n']:3d})  "
              f"model MAPE={row['model_MAPE_pct']:.1f}%  naive MAPE={row['naive_MAPE_pct']:.1f}%  "
              f"-> blend weight alpha={row['strategy_chosen']}")

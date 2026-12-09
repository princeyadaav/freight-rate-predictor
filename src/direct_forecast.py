"""
direct_forecast.py
=====================
Production forecasting implementation with direct per-horizon residual models.
It uses residual targets, leakage-safe features, and walk-forward validation;
its optional bake-off compares five algorithms:

  1. Residual forecasting: the model predicts (actual_{t+h} - naive_{t}), not
     the absolute level. ("Naive" here = the last known freight rate, exactly
     what `naive_pred` means throughout this project.)
  2. Dedicated per-horizon models: one model per horizon h in {1..6}, trained
     directly on features known at time t to predict h months ahead — no
     recursion, so no compounding of the model's own prediction errors into
     itself (a real weakness of the recursive architecture in forecasting.py).
  3. Stronger lag/momentum/volatility/cross-market features (see
     `forecasting.MOMENTUM_FEATURE_COLS`).
  4. A bake-off across five algorithms: GradientBoosting (sklearn),
     HistGradientBoosting (sklearn), XGBoost, LightGBM, CatBoost.
  5. Directional accuracy (did we get the sign of the move right?) reported
     alongside MAPE, since a route's practical value depends on knowing which
     way the market is headed as much as the exact number.

Everything here is judged against walk-forward, naive-benchmarked validation.
This is the production forecasting path used by the API; the recursive
implementation in `forecasting.py` remains for comparison and regression tests.

What this module deliberately does NOT attempt (see README data limitations):
live port congestion / waiting time, AIS vessel positioning, Indian coal
demand/imports, weather/cyclone disruption indices, live USD/INR, and
vessels-under-repair-or-order data all do not exist in either source
workbook. Adding them would mean fabricating numbers, which is worse than
not having the feature at all — so they're flagged as future data-integration
opportunities, not implemented.
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error

from src.data_loader import load_all
from src.forecasting import (
    build_route_feature_table, FEATURE_COLS_EXTENDED, TARGET_COL, LAGS,
)

warnings.filterwarnings("ignore", category=UserWarning)

MAX_HORIZON = 6


def _make_algo(name: str, **overrides):
    """Returns a fresh, heavily-regularized sklearn-API model instance for a
    ~150-300 row training set. Regularization strength mirrors GBR_CONSERVATIVE
    in forecasting.py, translated to each library's equivalent knobs."""
    if name == "gbr":
        params = dict(n_estimators=80, max_depth=2, learning_rate=0.02,
                      min_samples_leaf=20, min_samples_split=40, subsample=0.5,
                      max_features=0.6, random_state=42)
        params.update(overrides)
        return GradientBoostingRegressor(**params)
    if name == "hgb":
        params = dict(max_iter=80, max_depth=2, learning_rate=0.05,
                      min_samples_leaf=15, l2_regularization=1.0, random_state=42)
        params.update(overrides)
        return HistGradientBoostingRegressor(**params)
    if name == "xgb":
        import xgboost as xgb
        params = dict(n_estimators=80, max_depth=2, learning_rate=0.05,
                      min_child_weight=10, subsample=0.6, colsample_bytree=0.6,
                      reg_alpha=1.0, reg_lambda=2.0, random_state=42, verbosity=0)
        params.update(overrides)
        return xgb.XGBRegressor(**params)
    if name == "lgbm":
        import lightgbm as lgb
        params = dict(n_estimators=80, max_depth=2, learning_rate=0.05,
                      min_child_samples=15, subsample=0.6, colsample_bytree=0.6,
                      reg_alpha=1.0, reg_lambda=2.0, random_state=42, verbosity=-1,
                      min_split_gain=0.01)
        params.update(overrides)
        return lgb.LGBMRegressor(**params)
    if name == "catboost":
        from catboost import CatBoostRegressor
        params = dict(iterations=80, depth=2, learning_rate=0.05, l2_leaf_reg=5.0,
                      random_state=42, verbose=False)
        params.update(overrides)
        return CatBoostRegressor(**params)
    raise ValueError(f"Unknown algorithm: {name}")


ALGOS = ["gbr", "hgb", "xgb", "lgbm", "catboost"]

FEATURE_LABELS = {
    "lag_1": "Last month's rate", "lag_2": "Rate 2 months ago", "lag_3": "Rate 3 months ago",
    "lag_6": "Rate 6 months ago", "lag_12": "Rate 12 months ago (YoY)",
    "roll_mean_3": "3-month average rate", "roll_mean_6": "6-month average rate",
    "roll_std_3": "3-month volatility", "roll_std_6": "6-month volatility",
    "roll_std_12": "12-month volatility", "vol_regime_ratio": "Volatility regime (choppier than usual?)",
    "month_sin": "Seasonality", "month_cos": "Seasonality",
    "momentum_1_3": "Recent rate momentum (1mo vs 3mo ago)",
    "momentum_3_6": "Medium-term rate momentum (3mo vs 6mo ago)",
    "pct_change_1": "Last month's % change",
    "Baltic_Dry_Index_BDI_lag1": "Baltic Dry Index (BDI) level",
    "Baltic_Dry_Index_BDI_momentum_3": "BDI momentum (3mo)",
    "Bunker_Fuel_Price_USD_MT_lag1": "Bunker fuel price",
    "Bunker_Fuel_Price_USD_MT_momentum_3": "Bunker price momentum (3mo)",
    "Dry_Bulk_Capesize_Benchmark_USD_Day_lag1": "Capesize benchmark TCE",
    "Dry_Bulk_Capesize_Benchmark_USD_Day_momentum_3": "Capesize TCE momentum (3mo)",
    "Fleet_Active_Ratio_Pct_lag1": "Fleet active ratio (supply)",
    "Fleet_Active_Ratio_Pct_momentum_3": "Fleet supply momentum (3mo)",
    "Brent_Global_Benchmark_USD_bbl_lag1": "Brent crude price",
    "India_Basket_Price_USD_bbl_lag1": "India crude basket price",
    "freight_vs_bdi": "Freight rate vs. BDI (relative value)",
    "freight_vs_capesize": "Freight rate vs. Capesize TCE (relative value)",
    "fleet_bdi_imbalance": "Fleet-demand imbalance (supply vs. BDI momentum)",
    "Distance_Nautical_Miles": "Route distance", "Bunker_Fuel_Burn_Per_Voyage_MT": "Bunker burn per voyage",
    "era_0": "Market era: China WTO Expansion", "era_1": "Market era: 2008 GFC",
    "era_2": "Market era: Post-Crisis Slump", "era_3": "Market era: COVID Supercycle",
    "era_4": "Market era: Red Sea Crisis",
}


def explain_forecast(route_id: str, horizon: int, data: dict = None, models_dir: str = None,
                      feature_cols=None, top_n: int = 4) -> list:
    """
    Genuine per-prediction explainability using SHAP's TreeExplainer (exact for
    tree ensembles, not an approximation): returns the top `top_n` features
    that pushed this specific horizon's prediction up or down, in plain
    English, e.g. "Capesize TCE momentum (3mo): +8.2% — pushing the forecast
    UP by $2.10/MT".
    """
    import os
    import pickle
    import shap
    if data is None:
        data = load_all()
    feature_cols = feature_cols or FEATURE_COLS_EXTENDED
    models_dir = models_dir or os.path.join(os.path.dirname(__file__), "..", "models", "direct")

    model_path = os.path.join(models_dir, f"model_{route_id}_h{horizon}.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    df = build_direct_feature_table(route_id, data, feature_cols)
    df_valid = df.dropna(subset=feature_cols).reset_index(drop=True)
    origin_row = df_valid.iloc[[-1]]
    X = origin_row[feature_cols]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)[0]

    contributions = []
    for col, sv in zip(feature_cols, shap_values):
        if abs(sv) < 1e-6:
            continue
        raw_val = X[col].iloc[0]
        contributions.append({
            "feature": col,
            "label": FEATURE_LABELS.get(col, col),
            "value": round(float(raw_val), 4),
            "shap_contribution_usd_per_mt": round(float(sv), 3),
            "direction": "UP" if sv > 0 else "DOWN",
        })
    contributions.sort(key=lambda c: abs(c["shap_contribution_usd_per_mt"]), reverse=True)
    return contributions[:top_n]


def build_direct_feature_table(route_id: str, data: dict, feature_cols=None) -> pd.DataFrame:
    """Wraps `forecasting.build_route_feature_table` and adds, for every horizon
    h in 1..MAX_HORIZON: the actual future value, the naive (persistence)
    prediction, the residual target (actual - naive), and the true direction
    of the move (up/down/flat, with a small dead-zone to avoid labelling noise
    as a "move")."""
    feature_cols = feature_cols or FEATURE_COLS_EXTENDED
    df = build_route_feature_table(route_id, data)
    for h in range(1, MAX_HORIZON + 1):
        df[f"actual_h{h}"] = df[TARGET_COL].shift(-h)
        df[f"naive_h{h}"] = df[TARGET_COL]  # persistence: last known value
        df[f"residual_h{h}"] = df[f"actual_h{h}"] - df[f"naive_h{h}"]
        pct_move = (df[f"actual_h{h}"] - df[f"naive_h{h}"]) / df[f"naive_h{h}"]
        df[f"direction_h{h}"] = np.select(
            [pct_move > 0.01, pct_move < -0.01], ["up", "down"], default="flat"
        )
    return df


def _mape(actual, pred):
    mask = pred.notna() & actual.notna()
    return float(mean_absolute_percentage_error(actual[mask], pred[mask]) * 100) if mask.any() else None


def _directional_accuracy(true_dir, pred_dir):
    mask = true_dir.notna() & pred_dir.notna()
    if not mask.any():
        return None
    return float((true_dir[mask] == pred_dir[mask]).mean() * 100)


def _direction_from_pred(pred_level, naive_level, dead_zone=0.01):
    pct = (pred_level - naive_level) / naive_level
    return np.select([pct > dead_zone, pct < -dead_zone], ["up", "down"], default="flat")


def bake_off(route_id: str, data: dict, test_months: int = 48, feature_cols=None) -> pd.DataFrame:
    """
    Fast, single-split comparison (model trained once, not retrained per
    origin) across all 5 algorithms x all 6 horizons, to cheaply screen which
    algorithm(s) are worth the expense of a full walk-forward validation.
    Reports MAPE and directional accuracy vs. naive persistence.
    """
    feature_cols = feature_cols or FEATURE_COLS_EXTENDED
    df = build_direct_feature_table(route_id, data, feature_cols)

    rows = []
    for h in range(1, MAX_HORIZON + 1):
        needed = feature_cols + [f"residual_h{h}", f"actual_h{h}", f"naive_h{h}", f"direction_h{h}"]
        sub = df.dropna(subset=needed).reset_index(drop=True)
        n = len(sub)
        split = n - test_months
        if split < max(LAGS) + 12:
            continue
        train, test = sub.iloc[:split], sub.iloc[split:]

        naive_mape = _mape(test[f"actual_h{h}"], test[f"naive_h{h}"])
        naive_dir_acc = _directional_accuracy(test[f"direction_h{h}"], pd.Series(["flat"] * len(test), index=test.index))

        for algo in ALGOS:
            try:
                model = _make_algo(algo)
                model.fit(train[feature_cols], train[f"residual_h{h}"])
                resid_pred = model.predict(test[feature_cols])
                level_pred = test[f"naive_h{h}"].values + resid_pred
                mape = _mape(test[f"actual_h{h}"], pd.Series(level_pred, index=test.index))
                pred_dir = pd.Series(_direction_from_pred(level_pred, test[f"naive_h{h}"].values), index=test.index)
                dir_acc = _directional_accuracy(test[f"direction_h{h}"], pred_dir)
                rows.append({
                    "route_id": route_id, "horizon": h, "algo": algo,
                    "n_test": n - split, "model_MAPE_pct": round(mape, 2) if mape else None,
                    "naive_MAPE_pct": round(naive_mape, 2) if naive_mape else None,
                    "model_dir_acc_pct": round(dir_acc, 1) if dir_acc else None,
                    "naive_dir_acc_pct": round(naive_dir_acc, 1) if naive_dir_acc else None,
                    "beats_naive_mape": bool(mape is not None and naive_mape is not None and mape < naive_mape),
                })
            except Exception as e:
                rows.append({"route_id": route_id, "horizon": h, "algo": algo, "error": str(e)})
    return pd.DataFrame(rows)


def direct_backtest(route_id: str, data: dict, algo: str = "gbr", test_months: int = 48,
                     selection_fraction: float = 0.5, retrain_each_origin: bool = True,
                     feature_cols=None, alpha_grid=None) -> dict:
    """
    Walk-forward validated version of the direct per-horizon residual
    architecture — the direct-model analogue of `forecasting.backtest_route`.
    For every origin in the test window, each horizon's dedicated model is
    (optionally) retrained on an expanding window using only rows whose
    target date is already in the past relative to that origin, then predicts
    directly (no recursion). Blended with naive persistence per horizon using
    a weight alpha chosen on a SELECTION half and reported on a held-out
    VALIDATION half, exactly like `backtest_route`.
    """
    feature_cols = feature_cols or FEATURE_COLS_EXTENDED
    alpha_grid = alpha_grid if alpha_grid is not None else [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
    df = build_direct_feature_table(route_id, data, feature_cols)

    rows = []
    for h in range(1, MAX_HORIZON + 1):
        needed = feature_cols + [f"residual_h{h}", f"actual_h{h}", f"naive_h{h}"]
        sub = df.dropna(subset=needed).reset_index(drop=True)
        n = len(sub)
        split = n - test_months
        if split < max(LAGS) + 12:
            continue

        static_model = None
        if not retrain_each_origin:
            static_model = _make_algo(algo)
            train_stop = max(0, split - h + 1)
            static_model.fit(sub.iloc[:train_stop][feature_cols], sub.iloc[:train_stop][f"residual_h{h}"])

        for origin_idx in range(split, n):
            train_stop = max(0, origin_idx - h + 1)
            train = sub.iloc[:train_stop]
            if retrain_each_origin:
                model = _make_algo(algo)
                model.fit(train[feature_cols], train[f"residual_h{h}"])
            else:
                model = static_model
            row = sub.iloc[[origin_idx]]
            resid_pred = float(model.predict(row[feature_cols])[0])
            model_pred = float(row[f"naive_h{h}"].iloc[0]) + resid_pred
            rows.append({
                "origin_idx": origin_idx, "horizon": h,
                "actual": float(row[f"actual_h{h}"].iloc[0]),
                "model_pred": model_pred,
                "naive_pred": float(row[f"naive_h{h}"].iloc[0]),
            })
    res = pd.DataFrame(rows)
    if res.empty:
        raise ValueError(f"Not enough history for a {test_months}-month holdout on {route_id}")

    unique_origins = sorted(res["origin_idx"].unique())
    cut = int(len(unique_origins) * selection_fraction)
    selection_origins = set(unique_origins[:cut])
    validation_origins = set(unique_origins[cut:])
    sel = res[res["origin_idx"].isin(selection_origins)]
    val = res[res["origin_idx"].isin(validation_origins)].copy()

    strategy = {}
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
    validation["model_beats_naive"] = bool(validation["model_only_MAPE_pct"] < validation["naive_MAPE_pct"])

    by_horizon = []
    for h in sorted(val["horizon"].unique()):
        sub = val[val["horizon"] == h]
        by_horizon.append({
            "horizon": int(h), "n": int(len(sub)),
            "model_MAPE_pct": round(_mape(sub["actual"], sub["model_pred"]), 2),
            "naive_MAPE_pct": round(_mape(sub["actual"], sub["naive_pred"]), 2),
            "alpha_chosen": strategy.get(int(h)),
        })

    return {"route_id": route_id, "algo": algo, "strategy": strategy, "validation": validation,
            "by_horizon": by_horizon, "raw": res}


def train_all_direct_models(data: dict = None, models_dir: str = None, feature_cols=None,
                             algo: str = "gbr", validate: bool = True, test_months: int = 48):
    """
    Trains and saves one model per route per horizon (8 routes x 6 horizons = 48
    models) on ALL available history, for production use by `forecast_direct_route`.
    If `validate=True`, also runs `direct_backtest` per route (expanding-window,
    walk-forward, naive-benchmarked) and saves the honest validation metrics
    alongside the models — this is what backs the accuracy numbers shown in the
    dashboard for this architecture.
    """
    import os
    import pickle
    if data is None:
        data = load_all()
    feature_cols = feature_cols or FEATURE_COLS_EXTENDED
    models_dir = models_dir or os.path.join(os.path.dirname(__file__), "..", "models", "direct")
    os.makedirs(models_dir, exist_ok=True)

    route_ids = list(data["routes_freight"]["Route_ID"].unique())
    all_metrics = {}
    for rid in route_ids:
        df = build_direct_feature_table(rid, data, feature_cols)
        for h in range(1, MAX_HORIZON + 1):
            needed = feature_cols + [f"residual_h{h}"]
            sub = df.dropna(subset=needed)
            model = _make_algo(algo)
            model.fit(sub[feature_cols], sub[f"residual_h{h}"])
            with open(os.path.join(models_dir, f"model_{rid}_h{h}.pkl"), "wb") as f:
                pickle.dump(model, f)

        if validate:
            bt = direct_backtest(rid, data, algo=algo, test_months=test_months, feature_cols=feature_cols)
            all_metrics[rid] = bt["validation"]
            all_metrics[rid]["by_horizon"] = bt["by_horizon"]
            all_metrics[rid]["raw"] = bt["raw"]
            v = bt["validation"]
            flag = "✅ beats naive" if v["model_beats_naive"] else "❌ DOES NOT beat naive"
            print(f"[{rid}] direct model-only MAPE={v['model_only_MAPE_pct']}%  "
                  f"naive MAPE={v['naive_MAPE_pct']}%  ({v['n_observations']} obs)  {flag}")

    if validate:
        with open(os.path.join(models_dir, "metrics.pkl"), "wb") as f:
            pickle.dump(all_metrics, f)
    return all_metrics


def forecast_direct_route(route_id: str, months_ahead: int = 6, data: dict = None,
                           models_dir: str = None, feature_cols=None) -> pd.DataFrame:
    """
    Production forecast using the validated direct per-horizon residual
    architecture: for each month h in 1..months_ahead, loads that horizon's
    dedicated model, predicts the residual over naive persistence from
    features as of the most recent available month, and adds it back onto
    the last known rate. No recursion (each horizon is independent) and no
    blending: walk-forward validation compares the direct model with naive
    persistence. The measured result is summarized in the README.

    Also returns an empirical ~80% confidence interval and a probability of
    increase, both derived from this route's/horizon's historical out-of-sample
    forecast errors (from `direct_backtest`), so the caller gets more than a
    single point estimate.
    """
    import os
    import pickle
    if data is None:
        data = load_all()
    feature_cols = feature_cols or FEATURE_COLS_EXTENDED
    models_dir = models_dir or os.path.join(os.path.dirname(__file__), "..", "models", "direct")

    df = build_direct_feature_table(route_id, data, feature_cols)
    df_valid = df.dropna(subset=feature_cols).reset_index(drop=True)
    origin_row = df_valid.iloc[[-1]]
    last_month = origin_row["Month"].iloc[0]
    naive_level = float(origin_row[TARGET_COL].iloc[0])

    error_dist = _load_error_distribution(route_id, models_dir)

    forecasts = []
    for h in range(1, months_ahead + 1):
        model_path = os.path.join(models_dir, f"model_{route_id}_h{h}.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"No trained direct model for {route_id} horizon {h}. "
                                     f"Run `python train_models.py` first.")
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        resid_pred = float(model.predict(origin_row[feature_cols])[0])
        level_pred = naive_level + resid_pred

        errs = error_dist.get(h, [])
        if errs:
            lo, hi = np.percentile(errs, [10, 90])
            # Resample historical (actual - model_pred) errors around today's
            # predicted residual to estimate P(actual level > today's rate) —
            # i.e. P(rate increases), grounded in this route/horizon's own
            # historical error distribution rather than a hard 0/1 cutoff.
            simulated_levels = naive_level + resid_pred + np.array(errs)
            p_increase = float(np.mean(simulated_levels > naive_level))
        else:
            lo, hi, p_increase = resid_pred, resid_pred, 0.5

        forecasts.append({
            "Month": last_month + pd.DateOffset(months=h),
            "Forecast_Freight_Rate_USD_Per_MT": round(level_pred, 2),
            "CI_10pct_USD_Per_MT": round(level_pred + lo, 2),
            "CI_90pct_USD_Per_MT": round(level_pred + hi, 2),
            "Probability_Increase_vs_Today": round(p_increase, 2),
            "Method": "direct-residual-gbr",
        })
    return pd.DataFrame(forecasts)


def _load_error_distribution(route_id: str, models_dir: str, data: dict = None) -> dict:
    """Empirical per-horizon forecast-error distribution from the walk-forward
    backtest, used to build confidence intervals / probability-of-increase for
    `forecast_direct_route` without needing a separate quantile-regression model.
    Returns {horizon: [list of (actual - model_pred) residual errors]}."""
    import os
    import pickle
    path = os.path.join(models_dir, "metrics.pkl")
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as f:
        all_metrics = pickle.load(f)
    m = all_metrics.get(route_id)
    if not m or "raw" not in m or m["raw"] is None or len(m["raw"]) == 0:
        return {}
    raw = m["raw"]
    result = {}
    for h in raw["horizon"].unique():
        sub = raw[raw["horizon"] == h]
        result[int(h)] = (sub["actual"] - sub["model_pred"]).tolist()
    return result


def compute_business_outcome(route_id: str, data: dict, cargo_qty_mt: float = 75000,
                              test_months: int = 48, algo: str = "gbr", feature_cols=None) -> dict:
    """
    Translates forecast accuracy into the business metric that actually
    matters: if you'd followed a simple "buy now if forecast says rates rise,
    else wait" rule driven by this model's 1-month-ahead forecast, historically,
    how much would that have saved per MT vs. always chartering at today's spot
    rate, over the walk-forward test window? Also reports the naive-driven
    version of the same rule and a perfect-hindsight upper bound, so the
    model's contribution is judged in dollars, not just MAPE.
    """
    feature_cols = feature_cols or FEATURE_COLS_EXTENDED
    bt = direct_backtest(route_id, data, algo=algo, test_months=test_months,
                          feature_cols=feature_cols, selection_fraction=0.0)
    raw = bt["raw"]
    h1 = raw[raw["horizon"] == 1].copy()
    if h1.empty:
        return {"route_id": route_id, "error": "not enough data for a 1-month business-outcome test"}

    # Rule: BUY at today's spot if forecast for next month is >= today's spot,
    # OR if the predicted move is too small to act on confidently (a 1% dead
    # zone, matching the dead zone used for directional-accuracy labels
    # elsewhere in this module) — only WAIT when the model predicts a clear
    # decrease. This avoids the rule flip-flopping on noise-sized predicted moves.
    h1["today_rate"] = h1["naive_pred"]  # naive_pred at h=1 origin = today's known rate
    predicted_pct_move = (h1["model_pred"] - h1["today_rate"]) / h1["today_rate"]
    h1["model_says_buy_now"] = predicted_pct_move >= -0.01
    h1["naive_says_buy_now"] = True  # naive has no forecast signal, so it's always "buy now" (no timing information)

    def _cost_if(buy_now_mask):
        cost_now = h1["today_rate"] * cargo_qty_mt
        cost_wait = h1["actual"] * cargo_qty_mt
        return float(np.where(buy_now_mask, cost_now, cost_wait).mean())

    model_avg_cost = _cost_if(h1["model_says_buy_now"])
    always_spot_cost = _cost_if(pd.Series(True, index=h1.index))
    perfect_hindsight_cost = float(np.minimum(h1["today_rate"], h1["actual"]).mean() * cargo_qty_mt)

    return {
        "route_id": route_id,
        "n_months_simulated": int(len(h1)),
        "avg_cost_always_spot_now_usd": round(always_spot_cost, 2),
        "avg_cost_model_driven_timing_usd": round(model_avg_cost, 2),
        "avg_cost_perfect_hindsight_usd": round(perfect_hindsight_cost, 2),
        "savings_vs_always_spot_usd_per_voyage": round(always_spot_cost - model_avg_cost, 2),
        "savings_vs_always_spot_pct": round((always_spot_cost - model_avg_cost) / always_spot_cost * 100, 2),
        "pct_of_max_possible_savings_captured": round(
            (always_spot_cost - model_avg_cost) / max(always_spot_cost - perfect_hindsight_cost, 1e-9) * 100, 1
        ),
    }


if __name__ == "__main__":
    import sys
    data = load_all()

    if "--train" in sys.argv:
        print("Training direct per-horizon residual models (48 models: 8 routes x 6 horizons)\n"
              "and running walk-forward validation against naive persistence...\n")
        train_all_direct_models(data)
        sys.exit(0)

    if "--business" in sys.argv:
        print("Business-outcome backtest: BUY-now vs WAIT, driven by the 1-month forecast\n")
        for rid in data["routes_freight"]["Route_ID"].unique():
            out = compute_business_outcome(rid, data)
            print(out)
        sys.exit(0)

    print("Bake-off: 5 algorithms x 6 horizons, direct residual forecasting, on RT-AU-01\n")
    result = bake_off("RT-AU-01", data)
    print(result.to_string(index=False))
    print("\nWins by algorithm (MAPE beats naive):")
    print(result.groupby("algo")["beats_naive_mape"].sum())

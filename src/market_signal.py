"""
market_signal.py
==================
Market-entry timing signal generator: BUY (charter now) vs WAIT (delay fixing).

Logic (transparent, rule-based on top of the ML forecast -- deliberately not
a black box, since a charterer needs to be able to explain *why* to their
management):

    1. Take the ML forecast (src.direct_forecast.forecast_direct_route) for
       the next N months — the validated direct per-horizon residual
       architecture. Walk-forward performance against naive persistence is
       summarized in the README.
    2. Compare the *current* spot freight rate to:
         a. its own trailing 6-month moving average  -> "cheap vs recent history"
         b. the ML-forecast trend over the next N months -> "rates rising or falling"
    3. Combine into a signal:
         BUY  : current rate is at/below its 6m average AND forecast trend is flat/rising
                (i.e. don't wait, it's likely to get more expensive or stay put)
         WAIT : current rate is above its 6m average AND forecast trend is falling
                (i.e. rates look set to soften, better to wait)
         otherwise -> HOLD/NEUTRAL, shown with the reasoning so a human decides.
    4. Confidence is now grounded in the model's actual empirical probability
       of an increase (from `forecast_direct_route`'s error-distribution-based
       estimate) rather than a hand-tuned heuristic, blended with the
       magnitude of the trend/average gap.

    IMPORTANT CAVEAT (see the README limitations): forecast
    accuracy (MAPE) is validated on ~130-150 out-of-sample observations per
    route. The BUY/WAIT decision rule itself has only been checked against a
    much smaller sample of actual timing decisions (a handful of WAIT calls
    across the test window) and should be treated as a decision *aid*, not a
    proven trading strategy, until validated with more data.
"""

import os
import pickle
import numpy as np
import pandas as pd

from src.data_loader import load_all
from src.forecasting import build_route_feature_table
from src.direct_forecast import forecast_direct_route

DIRECT_MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "direct")


def _load_metrics(models_dir=DIRECT_MODELS_DIR):
    path = os.path.join(models_dir, "metrics.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return {}


def get_market_signal(route_id: str, months_ahead: int = 6, data: dict = None,
                       models_dir: str = DIRECT_MODELS_DIR) -> dict:
    if data is None:
        data = load_all()

    hist = build_route_feature_table(route_id, data)
    hist = hist.dropna(subset=["Freight_Rate_USD_Per_MT"]).sort_values("Month")
    current_rate = float(hist["Freight_Rate_USD_Per_MT"].iloc[-1])
    current_month = hist["Month"].iloc[-1]
    trailing_6m_avg = float(hist["Freight_Rate_USD_Per_MT"].tail(6).mean())
    trailing_12m_avg = float(hist["Freight_Rate_USD_Per_MT"].tail(12).mean())

    fc = forecast_direct_route(route_id, months_ahead=months_ahead, data=data, models_dir=models_dir)
    forecast_end_rate = float(fc["Forecast_Freight_Rate_USD_Per_MT"].iloc[-1])
    trend_pct = (forecast_end_rate - current_rate) / current_rate * 100 if current_rate else 0.0
    prob_increase_1mo = float(fc["Probability_Increase_vs_Today"].iloc[0])

    below_avg = current_rate <= trailing_6m_avg
    rising_or_flat = trend_pct >= -1.0   # within 1% treated as "flat"

    if below_avg and rising_or_flat:
        signal = "BUY"
        rationale = (
            f"Current spot rate (${current_rate:.2f}/MT) is at/below its trailing "
            f"6-month average (${trailing_6m_avg:.2f}/MT) and the {months_ahead}-month "
            f"forecast shows rates flat-to-rising ({trend_pct:+.1f}%). Fixing now avoids "
            f"paying more later if the forecast is realized; this timing signal is not a guarantee."
        )
    elif (not below_avg) and (not rising_or_flat):
        signal = "WAIT"
        rationale = (
            f"Current spot rate (${current_rate:.2f}/MT) is above its trailing "
            f"6-month average (${trailing_6m_avg:.2f}/MT) and the {months_ahead}-month "
            f"forecast shows rates softening ({trend_pct:+.1f}%). Delaying the fixture "
            f"could capture a lower rate if the forecast is realized; this timing signal is not a guarantee."
        )
    else:
        signal = "HOLD / MONITOR"
        rationale = (
            f"Mixed signal: current spot rate ${current_rate:.2f}/MT vs 6m-avg "
            f"${trailing_6m_avg:.2f}/MT, forecast trend {trend_pct:+.1f}% over "
            f"{months_ahead} months. Recommend monitoring before committing."
        )

    metrics = _load_metrics(models_dir).get(route_id, {})
    model_mape = metrics.get("model_only_MAPE_pct")
    # confidence: grounded in how far the empirical 1-month probability-of-increase
    # sits from a coin flip (50%), blended with the average-gap magnitude, and
    # penalized by the model's own out-of-sample MAPE.
    prob_conviction = abs(prob_increase_1mo - 0.5) * 2 * 40  # 0-40 pts
    avg_gap_pts = min(abs((current_rate - trailing_6m_avg) / trailing_6m_avg * 100), 20)  # 0-20 pts
    base_conf = 40 + prob_conviction * 0.5 + avg_gap_pts * 0.5
    if model_mape is not None:
        base_conf -= min(model_mape, 15)
    confidence = float(np.clip(base_conf, 30, 95))

    return {
        "route_id": route_id,
        "as_of_month": current_month.strftime("%Y-%m"),
        "current_rate_usd_per_mt": round(current_rate, 2),
        "trailing_6m_avg_usd_per_mt": round(trailing_6m_avg, 2),
        "trailing_12m_avg_usd_per_mt": round(trailing_12m_avg, 2),
        "forecast_horizon_months": months_ahead,
        "forecast_end_rate_usd_per_mt": round(forecast_end_rate, 2),
        "forecast_trend_pct": round(trend_pct, 2),
        "probability_increase_next_month": round(prob_increase_1mo, 2),
        "signal": signal,
        "confidence_pct": round(confidence, 1),
        "rationale": rationale,
        "model_backtest_mape_pct": round(model_mape, 2) if model_mape is not None else None,
        "forecast_path": fc.to_dict(orient="records"),
    }


def get_all_signals(months_ahead: int = 6, data: dict = None, models_dir: str = DIRECT_MODELS_DIR) -> pd.DataFrame:
    if data is None:
        data = load_all()
    route_ids = data["routes_freight"]["Route_ID"].unique()
    rows = []
    for rid in route_ids:
        sig = get_market_signal(rid, months_ahead, data, models_dir)
        sig.pop("forecast_path", None)
        rows.append(sig)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    data = load_all()
    df = get_all_signals(months_ahead=6, data=data)
    print(df.to_string(index=False))

"""
train_models.py
==================
Run this once (and re-run whenever data changes) to train the production
freight-forecasting models and run the honest walk-forward backtest that
backs the accuracy numbers shown in the dashboard.

THE SHIPPED ARCHITECTURE (see README's forecasting section): a dedicated
GradientBoosting model per route per
forecast horizon (1-6 months), each predicting the residual over naive
persistence rather than the absolute level, using an extended feature set
(lags, momentum, volatility, cross-market signals). Validated via expanding-
window walk-forward backtesting to beat naive persistence on all 8 routes.

An earlier, superseded architecture (one recursive model per route, blended
with naive) lives in `src/forecasting.py` and can still be explored via its
own `--experiment` flag, but is no longer what the dashboard uses.

Usage:
    python train_models.py                    # train + validate the shipped architecture
    python train_models.py --business          # business-outcome ($) backtest of BUY/WAIT timing
    python train_models.py --bakeoff           # compare 5 algorithms on one route (fast, no retraining)
    python train_models.py --legacy-experiment # compare the 4 levers tried on the superseded architecture
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import load_all

if __name__ == "__main__":
    data = load_all()

    if "--legacy-experiment" in sys.argv:
        from src.forecasting import run_experiment
        run_experiment(data)
        sys.exit(0)

    if "--bakeoff" in sys.argv:
        from src.direct_forecast import bake_off
        print("Bake-off: GradientBoosting / HistGradientBoosting / XGBoost / LightGBM / CatBoost,\n"
              "direct residual-per-horizon architecture, single-split (fast screen, RT-AU-01):\n")
        result = bake_off("RT-AU-01", data)
        print(result.to_string(index=False))
        sys.exit(0)

    if "--business" in sys.argv:
        from src.direct_forecast import compute_business_outcome
        print("Business-outcome backtest: does a BUY-now/WAIT rule driven by the 1-month\n"
              "forecast actually save money vs. always chartering at today's spot rate?\n")
        for rid in data["routes_freight"]["Route_ID"].unique():
            out = compute_business_outcome(rid, data)
            print(f"  {rid:10s}  savings vs always-spot: ${out['savings_vs_always_spot_usd_per_voyage']:>9,.0f} "
                  f"/voyage ({out['savings_vs_always_spot_pct']:+.2f}%)   "
                  f"[{out['pct_of_max_possible_savings_captured']:+.1f}% of max possible captured]")
        print("\nSee the README limitations for why this is a small,")
        print("noisy sample (a handful of WAIT calls) — read before quoting these numbers.")
        sys.exit(0)

    from src.direct_forecast import train_all_direct_models
    print("Loading workbook data from data/SIH_Data_F.xlsx and data/Global_Freight.xlsx ...")
    print("Training 48 models (8 routes x 6 horizons), each predicting the residual over\n"
          "naive persistence, and running the walk-forward backtest against naive...\n")
    metrics = train_all_direct_models(data)

    print("\nAll models trained and saved to ./models/direct/\n")
    print("=" * 100)
    print("HONEST ACCURACY SUMMARY — shipped model vs. naive, out-of-sample")
    print("=" * 100)
    beats, total = 0, 0
    for route_id, m in metrics.items():
        total += 1
        beats += int(m["model_beats_naive"])
        flag = "✅ beats naive" if m["model_beats_naive"] else "❌ DOES NOT beat naive"
        print(f"  {route_id:10s}  model MAPE={m['model_only_MAPE_pct']:5.2f}%   "
              f"naive MAPE={m['naive_MAPE_pct']:5.2f}%   ({flag})")
    print("-" * 100)
    print(f"Routes where the shipped model beats naive persistence: {beats}/{total}")
    print("Run `python train_models.py --business` for the $-savings translation of this,")
    print("or `python train_models.py --bakeoff` to see how 5 algorithms compare.")
    print("See README.md for the validation method and measured performance.")

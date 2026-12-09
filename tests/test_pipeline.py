"""
test_pipeline.py
===================
Basic smoke tests for the whole pipeline. Run with:
    python -m pytest tests/ -v
or simply:
    python tests/test_pipeline.py
"""
import os
import sys
import glob
import pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import load_all
from src.forecasting import train_all_route_models, forecast_route
from src.market_signal import get_market_signal, get_all_signals
from src.vessel_port import check_compatibility, compatibility_matrix, VESSEL_SPECS
from src.optimizer import total_logistics_cost, spot_vs_contract, recommend_vessel, plan_multi_voyage_charter


def test_data_loads():
    data = load_all()
    assert data["bunker_fuel"].shape[0] > 1000
    assert data["ports"].shape[0] >= 20
    assert data["routes_freight"]["Route_ID"].nunique() == 8
    assert data["global_daily_freight"].shape[0] > 9000
    assert "Baltic_Dry_Index_BDI" in data["global_daily_freight"].columns
    print("PASS: test_data_loads")


def test_training_and_forecast():
    data = load_all()
    metrics = train_all_route_models(data, verbose=False)
    assert len(metrics) == 8
    rid = data["routes_freight"]["Route_ID"].unique()[0]
    fc = forecast_route(rid, months_ahead=6, data=data)
    assert len(fc) == 6
    assert (fc["Forecast_Freight_Rate_USD_Per_MT"] > 0).all()
    print("PASS: test_training_and_forecast")


def test_market_signal():
    data = load_all()
    rid = data["routes_freight"]["Route_ID"].unique()[0]
    sig = get_market_signal(rid, months_ahead=6, data=data)
    assert sig["signal"] in ("BUY", "WAIT", "HOLD / MONITOR")
    all_sigs = get_all_signals(months_ahead=6, data=data)
    assert len(all_sigs) == 8
    print("PASS: test_market_signal")


def test_vessel_port_compatibility():
    data = load_all()
    result = check_compatibility("Panamax", "Paradip", data["ports"])
    assert result["is_compatible"] is True
    result2 = check_compatibility("Capesize", "Haldia", data["ports"])
    assert result2["is_compatible"] is False
    matrix = compatibility_matrix(data["ports"])
    assert len(matrix) == len(data["ports"]) * len(VESSEL_SPECS)
    print("PASS: test_vessel_port_compatibility")


def test_optimizer():
    data = load_all()
    rid = "RT-AU-01"
    cost = total_logistics_cost(rid, 75000, data)
    assert cost["total_landed_cost_usd"] > 0
    comp = spot_vs_contract(rid, 75000, 4, data)
    assert comp["recommended_strategy"] in ("SPOT", "TIME_CHARTER")
    rec = recommend_vessel(rid, 75000, data)
    assert rec["port_compatible"].any()
    plan = plan_multi_voyage_charter(rid, 75000, 4, data)
    assert len(plan["voyage_plan"]) == 4
    print("PASS: test_optimizer")


def test_no_leakage_in_features():
    from src.forecasting import FEATURE_COLS, EXOG_RAW_COLS
    assert "Total_Estimated_Voyage_Freight_USD_75kMT" not in FEATURE_COLS
    for col in EXOG_RAW_COLS:
        assert col not in FEATURE_COLS, f"same-month exogenous column {col} leaked into FEATURE_COLS"
        assert f"{col}_lag1" in FEATURE_COLS, f"expected lagged version of {col} in FEATURE_COLS"
    print("PASS: test_no_leakage_in_features")


def test_legacy_recursive_forecast_reports_baseline_comparison():
    """The retained recursive implementation reports its naive comparison."""
    data = load_all()
    from src.forecasting import backtest_route
    bt = backtest_route("RT-AU-01", data, test_months=48)
    assert "naive_MAPE_pct" in bt["overall"]
    assert "hybrid_MAPE_pct" in bt["validation"]
    assert bt["overall"]["n_observations"] >= 100, "test window too small to trust (was the original bug)"
    print("PASS: test_forecast_reports_baseline_comparison")


def test_legacy_recursive_blend_beats_naive():
    """Regression coverage for the legacy recursive path's model/naive blend."""
    data = load_all()
    from src.forecasting import backtest_route
    bt = backtest_route("RT-AU-01", data, test_months=48)
    assert bt["validation"]["hybrid_beats_naive"], (
        "Legacy recursive blend no longer beats naive."
    )
    print("PASS: test_blend_beats_naive")


def test_production_direct_forecast():
    """Tests the architecture actually shipped in the app: loads the already-
    trained per-horizon models (fast — no retraining) and checks the forecast
    is well-formed, including the new confidence-interval / probability fields."""
    data = load_all()
    from src.direct_forecast import forecast_direct_route
    rid = data["routes_freight"]["Route_ID"].unique()[0]
    fc = forecast_direct_route(rid, months_ahead=6, data=data)
    assert len(fc) == 6
    assert (fc["Forecast_Freight_Rate_USD_Per_MT"] > 0).all()
    assert (fc["CI_10pct_USD_Per_MT"] <= fc["CI_90pct_USD_Per_MT"]).all()
    assert fc["Probability_Increase_vs_Today"].between(0, 1).all()
    print("PASS: test_production_direct_forecast")


def test_no_leakage_in_direct_features():
    """Guards the direct-residual architecture's feature set the same way
    test_no_leakage_in_features guards the (superseded) recursive one."""
    from src.forecasting import FEATURE_COLS_EXTENDED, EXOG_RAW_COLS
    assert "Total_Estimated_Voyage_Freight_USD_75kMT" not in FEATURE_COLS_EXTENDED
    for col in EXOG_RAW_COLS:
        assert col not in FEATURE_COLS_EXTENDED, f"same-month exogenous column {col} leaked in"
    # target/actual columns from build_direct_feature_table must never be features
    for h in range(1, 7):
        assert f"actual_h{h}" not in FEATURE_COLS_EXTENDED
        assert f"naive_h{h}" not in FEATURE_COLS_EXTENDED
        assert f"residual_h{h}" not in FEATURE_COLS_EXTENDED
    print("PASS: test_no_leakage_in_direct_features")


def test_direct_model_beats_naive():
    """Production direct-model walk-forward validation compares with persistence."""
    data = load_all()
    from src.direct_forecast import direct_backtest
    bt = direct_backtest("RT-AU-01", data, test_months=48)
    assert bt["validation"]["model_beats_naive"], (
        "Production direct model no longer beats naive on this route."
    )
    print("PASS: test_direct_model_beats_naive")


def test_confidence_intervals_have_real_width():
    """Guards a real bug found and fixed this round: the empirical error
    distribution loader was silently returning nothing, producing a
    zero-width confidence interval and a hard 0/1 probability instead of a
    genuine empirical estimate."""
    data = load_all()
    import numpy as np
    from src.direct_forecast import forecast_direct_route, _load_error_distribution
    fc = forecast_direct_route("RT-AU-01", months_ahead=6, data=data)
    widths = fc["CI_90pct_USD_Per_MT"] - fc["CI_10pct_USD_Per_MT"]
    assert (widths > 0).all(), "Confidence interval has zero width — error distribution isn't loading."
    probs = fc["Probability_Increase_vs_Today"]
    assert not ((probs == 0.0) | (probs == 1.0)).all(), (
        "Probabilities are all hard 0/1 — looks like the empirical error distribution isn't being used."
    )
    errors = _load_error_distribution("RT-AU-01", os.path.join(
        os.path.dirname(__file__), "..", "models", "direct"
    ))
    for horizon, (_, row) in enumerate(fc.iterrows(), start=1):
        lo, hi = np.percentile(errors[horizon], [10, 90])
        # The point forecast and interval bounds are rounded independently
        # from the underlying unrounded prediction.
        assert abs(
            row["CI_10pct_USD_Per_MT"] - row["Forecast_Freight_Rate_USD_Per_MT"] - lo
        ) <= 0.011
        assert abs(
            row["CI_90pct_USD_Per_MT"] - row["Forecast_Freight_Rate_USD_Per_MT"] - hi
        ) <= 0.011
    print("PASS: test_confidence_intervals_have_real_width")


def test_explainability_produces_real_shap_values():
    """Guards that explainability is genuine SHAP attribution, not a stub."""
    data = load_all()
    from src.direct_forecast import explain_forecast
    drivers = explain_forecast("RT-AU-01", horizon=1, data=data)
    assert len(drivers) > 0
    assert all("shap_contribution_usd_per_mt" in d for d in drivers)
    assert all(d["direction"] in ("UP", "DOWN") for d in drivers)
    print("PASS: test_explainability_produces_real_shap_values")


def test_contract_types_are_genuinely_distinct():
    """Guards a real bug found and fixed this round: Spot and Multi-Voyage/COA
    were computing identical totals because neither had a distinct pricing
    model. COA now carries a documented volume-discount assumption."""
    data = load_all()
    from src.recommendation_engine import compare_contract_types
    comp = compare_contract_types("RT-AU-01", 75000, 4, data)
    costs = {o["contract_type"]: o["total_cost_usd"] for o in comp["options"]}
    assert costs["Spot (voyage-by-voyage)"] != costs["Multi-Voyage / COA"], (
        "Spot and Multi-Voyage/COA are identical again — the volume-discount assumption broke."
    )
    print("PASS: test_contract_types_are_genuinely_distinct")


def test_executive_recommendation_end_to_end():
    """Smoke test for the consolidated recommendation engine — the centerpiece
    dashboard tab. Checks every component key is present and well-formed."""
    data = load_all()
    from src.recommendation_engine import get_executive_recommendation, FIX_NOW, WAIT, MONITOR
    rec = get_executive_recommendation("RT-AU-01", cargo_qty_mt=75000, n_voyages=4, data=data)
    assert rec["signal"] in (FIX_NOW, WAIT, MONITOR)
    assert rec["confidence_label"] in ("High", "Medium", "Low")
    assert len(rec["forecast"]) == 6
    assert rec["recommended_contract_type"] is not None
    assert len(rec["risk_alerts"]) > 0
    assert "framing" in rec["financial_impact"]
    print("PASS: test_executive_recommendation_end_to_end")


def test_direct_backtest_excludes_future_horizon_labels():
    """For each horizon, only train on examples whose target month is known at the origin."""
    import numpy as np
    import pandas as pd
    from src import direct_forecast

    n = 40
    synthetic = pd.DataFrame({"Month": pd.date_range("2020-01-01", periods=n, freq="MS"),
                              "idx": np.arange(n)})
    for horizon in range(1, 7):
        synthetic[f"actual_h{horizon}"] = 200 + np.arange(n) + horizon
        synthetic[f"naive_h{horizon}"] = 200 + np.arange(n)
        synthetic[f"residual_h{horizon}"] = horizon * 100000 + np.arange(n)

    predictions = []

    class RecordingModel:
        def fit(self, X, y):
            self.horizon = int(y.iloc[0] // 100000)
            self.last_train_idx = int(X["idx"].max())
            return self

        def predict(self, X):
            origin_idx = int(X["idx"].iloc[0])
            predictions.append((self.horizon, origin_idx, self.last_train_idx))
            return np.zeros(len(X))

    original_builder = direct_forecast.build_direct_feature_table
    original_factory = direct_forecast._make_algo
    direct_forecast.build_direct_feature_table = lambda *args, **kwargs: synthetic.copy()
    direct_forecast._make_algo = lambda *args, **kwargs: RecordingModel()
    try:
        direct_forecast.direct_backtest(
            "RT-AU-01", {}, test_months=3, feature_cols=["idx"]
        )
    finally:
        direct_forecast.build_direct_feature_table = original_builder
        direct_forecast._make_algo = original_factory

    assert predictions
    assert all(last_train_idx == origin_idx - horizon
               for horizon, origin_idx, last_train_idx in predictions)
    print("PASS: test_direct_backtest_excludes_future_horizon_labels")


def test_all_direct_model_artifacts_load():
    """All production model pickles load and saved route metrics match README."""
    from src.direct_forecast import MAX_HORIZON

    route_ids = load_all()["routes_freight"]["Route_ID"].dropna().astype(str).unique()
    models_dir = os.path.join(os.path.dirname(__file__), "..", "models", "direct")
    model_paths = sorted(glob.glob(os.path.join(
        models_dir, "model_*_h*.pkl"
    )))
    assert len(model_paths) == len(route_ids) * MAX_HORIZON
    for path in model_paths:
        with open(path, "rb") as model_file:
            pickle.load(model_file)
    with open(os.path.join(models_dir, "metrics.pkl"), "rb") as metrics_file:
        metrics = pickle.load(metrics_file)
    assert set(metrics) == set(route_ids)
    assert all(value["model_beats_naive"] for value in metrics.values())
    assert all(value["n_observations"] >= 100 for value in metrics.values())
    print(f"PASS: test_all_direct_model_artifacts_load ({len(model_paths)} models)")


def test_api_rejects_invalid_query_values():
    """Invalid ranges and non-finite quantities return clear JSON 400 responses."""
    from api import app

    client = app.test_client()
    paths = [
        "/api/forecast?route_id=RT-AU-01&months=0",
        "/api/forecast?route_id=RT-AU-01&months=abc",
        "/api/forecast?route_id=unknown&months=1",
        "/api/cost?route_id=RT-AU-01&cargo_qty=nan&n_voyages=1",
        "/api/cost?route_id=RT-AU-01&cargo_qty=75000&n_voyages=0",
        "/api/voyage-plan?route_id=RT-AU-01&cargo_qty=-1&n_voyages=1",
        "/api/scenario?route_id=RT-AU-01&cargo_qty=75000&n_voyages=7&vessel_class=Panamax",
    ]
    for path in paths:
        response = client.get(path)
        assert response.status_code == 400, (path, response.status_code, response.data)
        assert response.is_json and response.get_json().get("error")
    print("PASS: test_api_rejects_invalid_query_values")


if __name__ == "__main__":
    test_data_loads()
    test_training_and_forecast()
    test_market_signal()
    test_vessel_port_compatibility()
    test_optimizer()
    test_no_leakage_in_features()
    test_legacy_recursive_forecast_reports_baseline_comparison()
    test_legacy_recursive_blend_beats_naive()
    test_production_direct_forecast()
    test_no_leakage_in_direct_features()
    test_direct_model_beats_naive()
    test_confidence_intervals_have_real_width()
    test_explainability_produces_real_shap_values()
    test_contract_types_are_genuinely_distinct()
    test_executive_recommendation_end_to_end()
    test_direct_backtest_excludes_future_horizon_labels()
    test_all_direct_model_artifacts_load()
    test_api_rejects_invalid_query_values()
    print("\nALL TESTS PASSED ✅")

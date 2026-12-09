"""
api.py
========
JSON API exposing the Python ML/forecasting pipeline in src/ to the React
frontend in frontend/.

Run with:
    python api.py
"""

import os
import sys
import math

sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

import shap  # noqa: F401  (imported eagerly so its JIT warm-up cost happens at server startup, not on the first request)

from src.data_loader import load_all
from src.direct_forecast import forecast_direct_route
from src.forecasting import build_route_feature_table
from src.market_signal import get_market_signal, get_all_signals
from src.vessel_port import VESSEL_SPECS, check_compatibility, compatibility_matrix
from src.optimizer import (
    total_logistics_cost, spot_vs_contract, recommend_vessel, plan_multi_voyage_charter
)
from src.recommendation_engine import get_executive_recommendation

app = Flask(__name__)
CORS(app)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models", "direct")
FRONTEND_DIST_DIR = os.path.join(os.path.dirname(__file__), "frontend", "dist")

_DATA = None


def get_data():
    global _DATA
    if _DATA is None:
        _DATA = load_all()
    return _DATA


def models_exist():
    if not os.path.isfile(os.path.join(MODELS_DIR, "metrics.pkl")):
        return False
    route_ids = get_data()["routes_freight"]["Route_ID"].dropna().astype(str).unique()
    return bool(len(route_ids)) and all(
        os.path.isfile(os.path.join(MODELS_DIR, f"model_{route_id}_h{horizon}.pkl"))
        for route_id in route_ids
        for horizon in range(1, 7)
    )


SIGNAL_MAP = {"BUY": "FIX NOW", "WAIT": "WAIT", "HOLD / MONITOR": "MONITOR"}


def _route_row(route_id, data):
    routes = data["routes_freight"]
    r = routes[routes["Route_ID"] == route_id]
    if r.empty:
        return None
    return r.sort_values("Month").iloc[-1]


def _split_route_name(route_name):
    parts = [p.strip() for p in route_name.split("->")]
    origin = parts[0] if len(parts) > 0 else route_name
    destination = parts[1] if len(parts) > 1 else ""
    return origin, destination


def _dest_port_name(route_name):
    _, destination = _split_route_name(route_name)
    return destination.split("(")[0].strip()


def _query_int(name, default, minimum, maximum):
    raw = request.args.get(name, default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer.")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return value


def _query_positive_float(name, default):
    raw = request.args.get(name, default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite number greater than zero.")
    return value


def _required_route(route_id, data):
    route_id = (route_id or "").strip()
    if not route_id:
        raise ValueError("route_id is required")
    known_routes = set(data["routes_freight"]["Route_ID"].astype(str).unique())
    if route_id not in known_routes:
        raise ValueError(f"Unknown route {route_id}.")
    return route_id


@app.errorhandler(ValueError)
def handle_value_error(e):
    return jsonify({"error": str(e)}), 400


@app.errorhandler(HTTPException)
def handle_http_error(e):
    return jsonify({"error": e.description}), e.code


@app.errorhandler(Exception)
def handle_unexpected_error(e):
    app.logger.exception("Unhandled error")
    return jsonify({"error": str(e)}), 500


@app.errorhandler(FileNotFoundError)
def handle_missing_model(e):
    return jsonify({"error": str(e)}), 503


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "models_trained": models_exist()})


@app.route("/api/meta")
def meta():
    data = get_data()
    routes_df = data["routes_freight"]
    ports_df = data["ports"]

    routes = []
    for route_id, group in routes_df.groupby("Route_ID", sort=False):
        latest = group.sort_values("Month").iloc[-1]
        origin, destination = _split_route_name(latest["Route_Name"])
        routes.append({
            "id": route_id,
            "route_name": latest["Route_Name"],
            "origin": origin,
            "destination": destination,
            "cargo": latest["Cargo_Commodity"],
            "standard_vessel_class": latest["Standard_Vessel_Class"],
            "distance_nm": float(latest["Distance_Nautical_Miles"]),
        })
    routes.sort(key=lambda r: r["id"])

    vessel_classes = [
        {
            "name": name,
            "dwt_min": spec["dwt_range"][0],
            "dwt_max": spec["dwt_range"][1],
            "loa_m": spec["loa_m"],
            "beam_m": spec["beam_m"],
            "laden_draft_m": spec["laden_draft_m"],
        }
        for name, spec in VESSEL_SPECS.items()
    ]

    ports = []
    for port_name in ports_df["Port_Name"]:
        compat = check_compatibility("Handysize", port_name, ports_df)
        ports.append({
            "name": compat["port_name"],
            "max_draft_m": float(ports_df.loc[ports_df["Port_Name"] == port_name, "Max_Draft_m"].iloc[0]),
            "max_loa_m": float(ports_df.loc[ports_df["Port_Name"] == port_name, "Max_LOA_m"].iloc[0]),
            "max_beam_m": float(ports_df.loc[ports_df["Port_Name"] == port_name, "Max_Beam_m"].iloc[0]),
            "berths": compat["port_berths"],
            "discharge_rate_tpd": compat["port_discharge_rate_tpd"],
            "congestion_score": compat["congestion_risk_score"],
            "congestion_level": compat["congestion_risk_level"],
        })

    companies = sorted(data["fleet_rates"]["Company_Name"].unique().tolist())

    return jsonify({
        "routes": routes,
        "vessel_classes": vessel_classes,
        "ports": ports,
        "companies": companies,
        "models_trained": models_exist(),
    })


@app.route("/api/forecast")
def forecast():
    data = get_data()
    route_id = _required_route(request.args.get("route_id"), data)
    months = _query_int("months", 6, 1, 6)

    hist = build_route_feature_table(route_id, data).dropna(subset=["Freight_Rate_USD_Per_MT"])
    hist = hist.sort_values("Month").tail(18)
    fc = forecast_direct_route(route_id, months_ahead=months, data=data, models_dir=MODELS_DIR)

    historical = [
        {"month": row["Month"].strftime("%Y-%m"), "rate": round(float(row["Freight_Rate_USD_Per_MT"]), 2)}
        for _, row in hist.iterrows()
    ]
    forecast_points = [
        {
            "month": row["Month"].strftime("%Y-%m"),
            "forecast": float(row["Forecast_Freight_Rate_USD_Per_MT"]),
            "low": float(row["CI_10pct_USD_Per_MT"]),
            "high": float(row["CI_90pct_USD_Per_MT"]),
        }
        for _, row in fc.iterrows()
    ]

    current_rate = historical[-1]["rate"] if historical else None
    prob_up = round(float(fc["Probability_Increase_vs_Today"].iloc[0]) * 100) if len(fc) else None

    return jsonify({
        "route_id": route_id,
        "current_rate": current_rate,
        "historical": historical,
        "forecast": forecast_points,
        "probability_increase_next_month_pct": prob_up,
        "trailing_6m_avg": round(float(hist["Freight_Rate_USD_Per_MT"].tail(6).mean()), 2) if len(hist) else None,
        "trailing_12m_avg": round(float(hist["Freight_Rate_USD_Per_MT"].tail(12).mean()), 2) if len(hist) else None,
    })


@app.route("/api/signal")
def signal():
    data = get_data()
    route_id = _required_route(request.args.get("route_id"), data)
    months = _query_int("months", 6, 1, 6)

    sig = get_market_signal(route_id, months_ahead=months, data=data, models_dir=MODELS_DIR)
    return jsonify({
        "route_id": route_id,
        "as_of_month": sig["as_of_month"],
        "signal": SIGNAL_MAP.get(sig["signal"], sig["signal"]),
        "rationale": sig["rationale"],
        "current_rate": sig["current_rate_usd_per_mt"],
        "trailing_6m_avg": sig["trailing_6m_avg_usd_per_mt"],
        "trailing_12m_avg": sig["trailing_12m_avg_usd_per_mt"],
        "forecast_end_rate": sig["forecast_end_rate_usd_per_mt"],
        "forecast_trend_pct": sig["forecast_trend_pct"],
        "probability_increase_next_month_pct": round(sig["probability_increase_next_month"] * 100),
    })


@app.route("/api/all-signals")
def all_signals():
    data = get_data()
    months = _query_int("months", 6, 1, 6)
    df = get_all_signals(months_ahead=months, data=data, models_dir=MODELS_DIR)
    routes_meta = {r["Route_ID"]: r for _, r in data["routes_freight"].drop_duplicates("Route_ID").iterrows()}

    rows = []
    for _, row in df.iterrows():
        route_id = row["route_id"]
        route_name = routes_meta[route_id]["Route_Name"]
        origin, destination = _split_route_name(route_name)
        rows.append({
            "route_id": route_id,
            "origin": origin,
            "destination": destination,
            "cargo": routes_meta[route_id]["Cargo_Commodity"],
            "signal": SIGNAL_MAP.get(row["signal"], row["signal"]),
            "rationale": row["rationale"],
            "forecast_trend_pct": row["forecast_trend_pct"],
            "current_rate": row["current_rate_usd_per_mt"],
            "forecast_end_rate": row["forecast_end_rate_usd_per_mt"],
        })
    return jsonify({"signals": rows})


@app.route("/api/vessel-port")
def vessel_port():
    data = get_data()
    vessel_class = request.args.get("vessel")
    port_name = request.args.get("port")
    if not vessel_class or not port_name:
        return jsonify({"error": "vessel and port are required"}), 400
    result = check_compatibility(vessel_class, port_name, data["ports"])
    return jsonify(result)


@app.route("/api/port-vessel-matrix")
def port_vessel_matrix():
    data = get_data()
    port_name = request.args.get("port")
    if not port_name:
        return jsonify({"error": "port is required"}), 400
    rows = []
    for vessel_class in VESSEL_SPECS:
        rows.append(check_compatibility(vessel_class, port_name, data["ports"]))
    return jsonify({"vessels": rows})


@app.route("/api/scenario")
def scenario():
    data = get_data()
    route_id = _required_route(request.args.get("route_id"), data)
    cargo_qty = _query_positive_float("cargo_qty", 75000)
    n_voyages = _query_int("n_voyages", 4, 1, 6)
    vessel_class = (request.args.get("vessel_class") or "").strip()
    months = _query_int("months", 6, 1, 6)
    if not vessel_class:
        raise ValueError("vessel_class is required")

    route_row = _route_row(route_id, data)
    if route_row is None:
        return jsonify({"error": f"Unknown route {route_id}"}), 400
    origin, destination = _split_route_name(route_row["Route_Name"])
    port_name = _dest_port_name(route_row["Route_Name"])

    sig = get_market_signal(route_id, months_ahead=months, data=data, models_dir=MODELS_DIR)
    compat = check_compatibility(vessel_class, port_name, data["ports"])
    comp = spot_vs_contract(route_id, cargo_qty, n_voyages, data)

    return jsonify({
        "route": {"id": route_id, "origin": origin, "destination": destination, "cargo": route_row["Cargo_Commodity"]},
        "signal": SIGNAL_MAP.get(sig["signal"], sig["signal"]),
        "rationale": sig["rationale"],
        "current_rate": sig["current_rate_usd_per_mt"],
        "forecast_end_rate": sig["forecast_end_rate_usd_per_mt"],
        "forecast_trend_pct": sig["forecast_trend_pct"],
        "vessel": {
            "vessel_class": vessel_class,
            "compatible": compat["is_compatible"],
            "violations": compat["violations"],
            "listed_as_compatible": compat["listed_as_compatible"],
            "port_name": compat["port_name"],
            "congestion_level": compat["congestion_risk_level"],
            "congestion_score": compat["congestion_risk_score"],
        },
        "cost": {
            "spot_total_usd": comp["spot_total_cost_usd"],
            "tc_total_usd": comp["time_charter_total_cost_usd"],
            "cheaper": comp["recommended_strategy"],
            "savings_usd": comp["estimated_savings_usd"],
        },
    })


@app.route("/api/cost")
def cost():
    data = get_data()
    route_id = _required_route(request.args.get("route_id"), data)
    cargo_qty = _query_positive_float("cargo_qty", 75000)
    n_voyages = _query_int("n_voyages", 4, 1, 6)
    company = request.args.get("company") or None

    comp = spot_vs_contract(route_id, cargo_qty, n_voyages, data, company_name=company)
    return jsonify(comp)


@app.route("/api/recommend-vessel")
def recommend_vessel_endpoint():
    data = get_data()
    route_id = _required_route(request.args.get("route_id"), data)
    cargo_qty = _query_positive_float("cargo_qty", 75000)
    df = recommend_vessel(route_id, cargo_qty, data)
    return jsonify({"vessels": df.to_dict(orient="records")})


@app.route("/api/voyage-plan")
def voyage_plan():
    data = get_data()
    route_id = _required_route(request.args.get("route_id"), data)
    cargo_qty = _query_positive_float("cargo_qty", 75000)
    n_voyages = _query_int("n_voyages", 4, 1, 6)
    plan = plan_multi_voyage_charter(route_id, cargo_qty, n_voyages, data)
    plan["overall_market_signal"] = SIGNAL_MAP.get(plan["overall_market_signal"], plan["overall_market_signal"])
    return jsonify(plan)


@app.route("/api/global-market")
def global_market():
    data = get_data()
    gdf = data["global_daily_freight"].copy()
    gdf = gdf.set_index("Date")
    monthly = gdf[[
        "Baltic_Dry_Index_BDI", "Dry_Bulk_Capesize_Benchmark_USD_Day", "Bunker_Fuel_Price_USD_MT"
    ]].resample("MS").mean().tail(24).reset_index()

    series = [
        {
            "month": row["Date"].strftime("%Y-%m"),
            "bdi": round(float(row["Baltic_Dry_Index_BDI"])),
            "capesize": round(float(row["Dry_Bulk_Capesize_Benchmark_USD_Day"])),
            "bunker": round(float(row["Bunker_Fuel_Price_USD_MT"]), 1),
        }
        for _, row in monthly.iterrows()
    ]

    market_cycles = data["market_cycles"].to_dict(orient="records")
    company_profiles = data["company_profiles"].to_dict(orient="records")

    return jsonify({"series": series, "market_cycles": market_cycles, "company_profiles": company_profiles})


@app.route("/api/executive-recommendation")
def executive_recommendation():
    data = get_data()
    route_id = _required_route(request.args.get("route_id"), data)
    cargo_qty = _query_positive_float("cargo_qty", 75000)
    n_voyages = _query_int("n_voyages", 4, 1, 6)
    months = _query_int("months", 6, 1, 6)

    rec = get_executive_recommendation(route_id, cargo_qty_mt=cargo_qty, n_voyages=n_voyages,
                                        data=data, months_ahead=months)
    return jsonify(rec)


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def frontend(path):
    if path.startswith("api/"):
        return jsonify({"error": "API endpoint not found."}), 404
    if not os.path.isfile(os.path.join(FRONTEND_DIST_DIR, "index.html")):
        return jsonify({"error": "Frontend build not found. Run `npm run build` in frontend/."}), 404
    if path and os.path.isfile(os.path.join(FRONTEND_DIST_DIR, path)):
        return send_from_directory(FRONTEND_DIST_DIR, path)
    return send_from_directory(FRONTEND_DIST_DIR, "index.html")


if __name__ == "__main__":
    if not models_exist():
        print("WARNING: no trained models found under models/direct/. "
              "Run `python train_models.py` first.")
    print("Loading workbook data...")
    get_data()
    print("Ready.")
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)

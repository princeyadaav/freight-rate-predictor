"""
optimizer.py
==============
Charter-decision optimization layer built on top of forecasting + market_signal.

Provides:
    1. total_logistics_cost()      - freight charge plus an estimated tariff
                                      amount for one voyage.
    2. spot_vs_contract()          - compares chartering on the spot market voyage-by-voyage
                                      vs locking a Time-Charter (period) rate from a company's
                                      realized fleet rate, over a given number of voyages.
    3. recommend_vessel()          - given a route + cargo qty, ranks all port-compatible
                                      vessel classes by total landed cost.
    4. plan_multi_voyage_charter() - given a route, cargo qty per voyage and number of
                                      voyages needed within a time window, spreads voyages
                                      across the forecast horizon to minimise total cost,
                                      respecting the BUY/WAIT signal per month.

All money figures are USD. Current comparisons exclude bunker fuel, port dues,
and other voyage expenses. The tariff estimate applies percentage and flat-per-MT
tariff entries to the freight charge; it is not a full customs assessment or a
verified total landed cost. Port dues are listed by GRT, but vessel GRT and
port-stay duration are not supplied as model inputs.
"""

import re
import numpy as np
import pandas as pd

from src.data_loader import load_all
from src.forecasting import build_route_feature_table
from src.direct_forecast import forecast_direct_route
from src.market_signal import get_market_signal
from src.vessel_port import VESSEL_SPECS, check_compatibility

INR_PER_USD = 87.0  # configurable FX assumption, override via function args if needed


def _parse_pct(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return 0.0
    m = re.search(r"([\d.]+)\s*%", str(x))
    return float(m.group(1)) / 100 if m else 0.0


def _parse_flat_rs_per_mt(x):
    if x is None:
        return 0.0
    m = re.search(r"Rs\.?\s*([\d,]+)\s*per\s*MT", str(x), re.IGNORECASE)
    return float(m.group(1).replace(",", "")) if m else 0.0


def get_commodity_tax_usd_per_mt(commodity: str, tariffs_df: pd.DataFrame, inr_per_usd=INR_PER_USD) -> dict:
    """Best-effort match of a route's cargo commodity to a tariff line item."""
    matches = tariffs_df[tariffs_df["Commodity_or_Charge"].str.contains(
        commodity.split("/")[0].split()[0], case=False, na=False)]
    if matches.empty:
        return {"pct_duty": 0.0, "flat_rs_per_mt": 0.0, "matched_row": None}
    row = matches.iloc[0]
    bcd = _parse_pct(row["Basic_Customs_Duty_BCD"])
    aidc = _parse_pct(row["AIDC_Cess"])
    igst = _parse_pct(row["IGST_Rate"])
    flat_rs = _parse_flat_rs_per_mt(row["GST_Compensation_Cess"])
    return {
        "pct_duty": bcd + aidc + igst,
        "flat_rs_per_mt": flat_rs,
        "flat_usd_per_mt": flat_rs / inr_per_usd,
        "matched_row": row["Commodity_or_Charge"],
    }


def total_logistics_cost(route_id: str, cargo_qty_mt: float, data: dict = None,
                          freight_rate_usd_per_mt: float = None, inr_per_usd=INR_PER_USD) -> dict:
    """
    Freight charge plus a tariff estimate for one voyage on `route_id`.
    If `freight_rate_usd_per_mt` is not given, uses the latest known spot rate.
    Bunker, port dues, and other voyage expenses are excluded; percentage
    tariffs are applied to the freight charge.
    """
    if data is None:
        data = load_all()
    routes = data["routes_freight"]
    r = routes[routes["Route_ID"] == route_id].sort_values("Month")
    if r.empty:
        raise ValueError(f"Unknown route {route_id}")
    latest = r.iloc[-1]

    rate = freight_rate_usd_per_mt if freight_rate_usd_per_mt is not None else float(latest["Freight_Rate_USD_Per_MT"])
    freight_cost = rate * cargo_qty_mt

    tax_info = get_commodity_tax_usd_per_mt(latest["Cargo_Commodity"], data["tariffs"], inr_per_usd)
    tax_cost = (
    tax_info.get("pct_duty", 0) * freight_cost
    + tax_info.get("flat_usd_per_mt", 0) * cargo_qty_mt
)

    total_cost = freight_cost + tax_cost

    return {
        "route_id": route_id,
        "route_name": latest["Route_Name"],
        "cargo_commodity": latest["Cargo_Commodity"],
        "cargo_qty_mt": cargo_qty_mt,
        "freight_rate_usd_per_mt": round(rate, 2),
        "freight_cost_usd": round(freight_cost, 2),
        "tax_matched_line": tax_info["matched_row"],
        "tax_cost_usd": round(tax_cost, 2),
        "total_landed_cost_usd": round(total_cost, 2),
        "total_landed_cost_usd_per_mt": round(total_cost / cargo_qty_mt, 3) if cargo_qty_mt else None,
    }


def spot_vs_contract(route_id: str, cargo_qty_mt: float, n_voyages: int, data: dict = None,
                      company_name: str = None, avg_transit_buffer_days: int = 5) -> dict:
    """
    Compares forecast spot freight charges with a Time-Charter (TC) day-rate
    estimate over the same voyages. Bunker, port dues, taxes, and other voyage
    expenses are excluded from this comparison.
    """
    if data is None:
        data = load_all()
    routes = data["routes_freight"]
    r = routes[routes["Route_ID"] == route_id].sort_values("Month")
    if r.empty:
        raise ValueError(f"Unknown route {route_id}")
    latest = r.iloc[-1]
    transit_days = float(latest["Avg_Transit_Days_13Knots"]) + avg_transit_buffer_days

    # --- Spot market path: use ML forecast, one voyage per month ---
    fc = forecast_direct_route(route_id, months_ahead=n_voyages, data=data)
    spot_costs = []
    for i in range(n_voyages):
        rate = float(fc["Forecast_Freight_Rate_USD_Per_MT"].iloc[i])
        spot_costs.append(rate * cargo_qty_mt)
    spot_total = float(np.sum(spot_costs))

    # --- Time-charter path: pick a company's latest realized TC rate (USD/day) ---
    fleet = data["fleet_rates"]
    if company_name:
        fleet_co = fleet[fleet["Company_Name"] == company_name]
        if fleet_co.empty:
            raise ValueError(f"Unknown company {company_name}")
    else:
        fleet_co = fleet[fleet["Month"] == fleet["Month"].max()]
    tc_rate_per_day = float(fleet_co.sort_values("Month")["Avg_Realized_Time_Charter_Rate_USD_Day"].iloc[-1])
    tc_days_total = transit_days * n_voyages
    tc_total = tc_rate_per_day * tc_days_total

    cheaper = "SPOT" if spot_total < tc_total else "TIME_CHARTER"
    savings = abs(spot_total - tc_total)

    return {
        "route_id": route_id,
        "n_voyages": n_voyages,
        "cargo_qty_per_voyage_mt": cargo_qty_mt,
        "spot_forecast_rates_usd_per_mt": [round(x, 2) for x in fc["Forecast_Freight_Rate_USD_Per_MT"].tolist()],
        "spot_total_cost_usd": round(spot_total, 2),
        "time_charter_rate_usd_per_day": round(tc_rate_per_day, 2),
        "time_charter_total_days": round(tc_days_total, 1),
        "time_charter_total_cost_usd": round(tc_total, 2),
        "recommended_strategy": cheaper,
        "estimated_savings_usd": round(savings, 2),
    }


def recommend_vessel(route_id: str, cargo_qty_mt: float, data: dict = None) -> pd.DataFrame:
    """Ranks vessel classes by compatibility and congestion score.

    The freight-plus-tariff estimate is the same across vessel classes because
    available data does not provide class-specific freight rates or GRT.
    """
    if data is None:
        data = load_all()
    routes = data["routes_freight"]
    r = routes[routes["Route_ID"] == route_id].sort_values("Month")
    if r.empty:
        raise ValueError(f"Unknown route {route_id}")
    latest = r.iloc[-1]
    dest_port_name = latest["Route_Name"].split("->")[-1].strip().split("(")[0].strip()

    ports = data["ports"]
    rows = []
    for vessel_class, spec in VESSEL_SPECS.items():
        try:
            compat = check_compatibility(vessel_class, dest_port_name, ports)
        except ValueError:
            continue
        cost = total_logistics_cost(route_id, cargo_qty_mt, data)
        rows.append({
            "vessel_class": vessel_class,
            "dwt_range": f"{spec['dwt_range'][0]:,}-{spec['dwt_range'][1]:,}",
            "port_compatible": compat["is_compatible"],
            "congestion_risk": compat["congestion_risk_level"],
            "congestion_score": compat["congestion_risk_score"],
            "violations": "; ".join(compat["violations"]) if compat["violations"] else "None",
            "est_total_landed_cost_usd": cost["total_landed_cost_usd"],
        })
    df = pd.DataFrame(rows)
    df = df.sort_values(["port_compatible", "congestion_score"], ascending=[False, True])
    return df.reset_index(drop=True)


def plan_multi_voyage_charter(route_id: str, cargo_qty_per_voyage_mt: float, n_voyages: int,
                               data: dict = None, coa_volume_discount_pct: float = 4.0) -> dict:
    """
    Produces a month-by-month plan of forecast freight charges, tagging each
    voyage with the market signal. Bunker, port dues, taxes, and other voyage
    expenses are excluded.

    `coa_volume_discount_pct` (default 4%): a Contract-of-Affreightment committing a
    shipper to multiple voyages upfront typically earns a modest rate discount vs.
    fixing each voyage individually on the spot market, since it reduces the
    shipowner's repositioning/idle risk. This is a documented, configurable
    ASSUMPTION (a commonly-cited real-world range, not derived from this project's
    data — neither workbook contains actual COA discount data) — set to 0 to disable
    and compare on pure forecasted spot rates instead.
    """
    if data is None:
        data = load_all()
    fc = forecast_direct_route(route_id, months_ahead=n_voyages, data=data)
    signal = get_market_signal(route_id, months_ahead=n_voyages, data=data)
    discount_mult = 1 - coa_volume_discount_pct / 100

    plan_rows = []
    cum_cost = 0.0
    cum_cost_undiscounted = 0.0
    for i, row in fc.iterrows():
        spot_rate = row["Forecast_Freight_Rate_USD_Per_MT"]
        coa_rate = spot_rate * discount_mult
        voyage_cost = coa_rate * cargo_qty_per_voyage_mt
        cum_cost += voyage_cost
        cum_cost_undiscounted += spot_rate * cargo_qty_per_voyage_mt
        plan_rows.append({
            "voyage_no": i + 1,
            "month": row["Month"].strftime("%Y-%m"),
            "forecast_spot_rate_usd_per_mt": round(spot_rate, 2),
            "coa_rate_usd_per_mt": round(coa_rate, 2),
            "cargo_qty_mt": cargo_qty_per_voyage_mt,
            "voyage_freight_cost_usd": round(voyage_cost, 2),
        })

    plan_df = pd.DataFrame(plan_rows)
    avg_rate = plan_df["coa_rate_usd_per_mt"].mean()
    plan_df["timing_cue"] = np.where(
        plan_df["coa_rate_usd_per_mt"] <= avg_rate, "FAVOURABLE MONTH", "COSTLIER MONTH"
    )
    best_voyage = plan_df.loc[plan_df["coa_rate_usd_per_mt"].idxmin()]

    return {
        "route_id": route_id,
        "n_voyages": n_voyages,
        "cargo_qty_per_voyage_mt": cargo_qty_per_voyage_mt,
        "coa_volume_discount_pct": coa_volume_discount_pct,
        "overall_market_signal": signal["signal"],
        "overall_signal_rationale": signal["rationale"],
        "total_plan_cost_usd": round(cum_cost, 2),
        "total_plan_cost_undiscounted_usd": round(cum_cost_undiscounted, 2),
        "volume_discount_savings_usd": round(cum_cost_undiscounted - cum_cost, 2),
        "cheapest_voyage_month": best_voyage["month"],
        "cheapest_voyage_rate_usd_per_mt": best_voyage["coa_rate_usd_per_mt"],
        "voyage_plan": plan_df.to_dict(orient="records"),
    }


if __name__ == "__main__":
    data = load_all()
    rid = "RT-AU-01"
    print("=== total_logistics_cost ===")
    print(total_logistics_cost(rid, 75000, data))
    print("\n=== spot_vs_contract ===")
    print(spot_vs_contract(rid, 75000, 4, data))
    print("\n=== recommend_vessel ===")
    print(recommend_vessel(rid, 75000, data).to_string(index=False))
    print("\n=== plan_multi_voyage_charter ===")
    plan = plan_multi_voyage_charter(rid, 75000, 4, data)
    for k, v in plan.items():
        if k != "voyage_plan":
            print(k, ":", v)
    print(pd.DataFrame(plan["voyage_plan"]))

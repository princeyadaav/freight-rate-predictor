"""
vessel_port.py
================
Vessel <-> Port compatibility validation + congestion-risk scoring.

Since the workbook does not carry a dedicated vessel-specification sheet,
this module ships an industry-standard reference table of typical dry-bulk
vessel-class dimensions (DWT, LOA, Beam, Laden draft). These are well-known,
publicly documented shipping-industry benchmark figures (BIMCO / Clarksons
class definitions), used here as the vessel side of the compatibility check
against the workbook's port constraint data (sheet 3).
"""

import pandas as pd
from src.data_loader import load_ports

# Typical dry-bulk vessel class specifications (industry-standard reference bands)
VESSEL_SPECS = {
    "Handysize":   {"dwt_range": (28000, 40000),  "loa_m": 190, "beam_m": 28, "laden_draft_m": 10.5},
    "Supramax":    {"dwt_range": (50000, 60000),  "loa_m": 200, "beam_m": 32.3, "laden_draft_m": 12.5},
    "Ultramax":    {"dwt_range": (60000, 65000),  "loa_m": 200, "beam_m": 32.3, "laden_draft_m": 13.0},
    "Panamax":     {"dwt_range": (65000, 80000),  "loa_m": 225, "beam_m": 32.3, "laden_draft_m": 14.0},
    "Kamsarmax":   {"dwt_range": (80000, 85000),  "loa_m": 229, "beam_m": 32.3, "laden_draft_m": 14.5},
    "Post-Panamax":{"dwt_range": (85000, 110000), "loa_m": 235, "beam_m": 38, "laden_draft_m": 15.5},
    "Capesize":    {"dwt_range": (150000, 180000),"loa_m": 292, "beam_m": 45, "laden_draft_m": 18.2},
    "Mini-Cape":   {"dwt_range": (100000, 115000),"loa_m": 250, "beam_m": 38.5, "laden_draft_m": 16.5},
    "VLOC":        {"dwt_range": (200000, 400000),"loa_m": 330, "beam_m": 55, "laden_draft_m": 23.0},
    "Newcastlemax":{"dwt_range": (180000, 210000),"loa_m": 300, "beam_m": 50, "laden_draft_m": 18.5},
}


def check_compatibility(vessel_class: str, port_name: str, ports_df: pd.DataFrame = None) -> dict:
    """
    Returns a dict describing whether `vessel_class` can safely call at `port_name`,
    which physical constraint (if any) is binding, and a 0-100 congestion-risk score.
    """
    if ports_df is None:
        ports_df = load_ports()
    if vessel_class not in VESSEL_SPECS:
        raise ValueError(f"Unknown vessel class '{vessel_class}'. Options: {list(VESSEL_SPECS)}")

    port_rows = ports_df[ports_df["Port_Name"].str.contains(port_name, case=False, na=False, regex=False)]
    if port_rows.empty:
        raise ValueError(f"Unknown port '{port_name}'.")
    port = port_rows.iloc[0]

    spec = VESSEL_SPECS[vessel_class]
    listed_ok = vessel_class in port["Compatible_Vessels_List"] or "All Vessel Types" in port["Compatible_Vessels_List"]

    violations = []
    if spec["laden_draft_m"] > port["Max_Draft_m"]:
        violations.append(
            f"Draft: vessel needs {spec['laden_draft_m']}m, port max is {port['Max_Draft_m']}m"
        )
    if spec["loa_m"] > port["Max_LOA_m"]:
        violations.append(
            f"LOA: vessel is {spec['loa_m']}m, port max is {port['Max_LOA_m']}m"
        )
    if spec["beam_m"] > port["Max_Beam_m"]:
        violations.append(
            f"Beam: vessel is {spec['beam_m']}m, port max is {port['Max_Beam_m']}m"
        )
    if port["Air_Draft_Limit_m"] and port["Air_Draft_Limit_m"] > 0:
        pass  # air draft limits mainly bind on bridges/cranes, not modelled per-vessel here

    is_compatible = (len(violations) == 0) and listed_ok

    # --- Congestion-risk score (0 = low risk, 100 = high risk) ---
    # Heuristic combining berth availability, discharge throughput, and tidal restriction.
    berths = max(port["Berths_Bulk"], 1)
    discharge_rate = port["Discharge_Rate_TPD"]
    tidal_range = port["Tidal_Range_m"]

    berth_pressure = max(0, (6 - berths)) / 6 * 40          # fewer berths -> higher risk (0-40 pts)
    throughput_pressure = max(0, (30000 - discharge_rate)) / 30000 * 35  # slower discharge -> higher risk (0-35 pts)
    tidal_pressure = min(tidal_range / 5, 1) * 25            # bigger tidal swing -> more tide-locked berthing windows (0-25 pts)
    congestion_score = round(berth_pressure + throughput_pressure + tidal_pressure, 1)

    if congestion_score < 30:
        risk_level = "LOW"
    elif congestion_score < 60:
        risk_level = "MODERATE"
    else:
        risk_level = "HIGH"

    return {
        "vessel_class": vessel_class,
        "port_name": port["Port_Name"],
        "is_compatible": bool(is_compatible),
        "listed_as_compatible": bool(listed_ok),
        "violations": violations,
        "congestion_risk_score": congestion_score,
        "congestion_risk_level": risk_level,
        "port_berths": int(berths),
        "port_discharge_rate_tpd": float(discharge_rate),
        "port_tidal_range_m": float(tidal_range),
    }


def compatibility_matrix(ports_df: pd.DataFrame = None) -> pd.DataFrame:
    """Full vessel-class x port compatibility matrix (useful for a dashboard heat-map)."""
    if ports_df is None:
        ports_df = load_ports()
    rows = []
    for port_name in ports_df["Port_Name"]:
        for vessel_class in VESSEL_SPECS:
            result = check_compatibility(vessel_class, port_name, ports_df)
            rows.append(result)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ports = load_ports()
    print(check_compatibility("Capesize", "Haldia", ports))
    print(check_compatibility("Panamax", "Paradip", ports))
    matrix = compatibility_matrix(ports)
    print(f"\nFull matrix shape: {matrix.shape}")
    print(matrix[matrix["is_compatible"]].groupby("port_name")["vessel_class"].apply(list))

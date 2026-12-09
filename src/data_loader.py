"""
data_loader.py
================
Loads and cleans all 6 sheets of SIH_Data_F.xlsx into tidy pandas DataFrames.

Sheets:
    1_Daily_Crude_Bunker_Fuel        -> daily crude oil / bunker fuel prices
    2_Freight_Company_Fixtures       -> yearly Baltic indices & fixture rates
    3_Ports_Master_Deep_Detail       -> port technical constraints
    4_Company_Fleet_Rates_Monthly    -> monthly fleet / charter rates by company
    5_Routes_Monthly_Freight_Report  -> monthly freight cost per route
    6_Tariffs_Taxes_Port_Dues        -> customs duty / tax reference table

All loader functions are resilient to the title row that sits above the
real header row in every sheet of the workbook.
"""

import os
import pandas as pd

DEFAULT_XLSX_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "SIH_Data_F.xlsx")
GLOBAL_FREIGHT_XLSX_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "Global_Freight.xlsx")


def _load_sheet(path, sheet_name, header_row=1):
    """Excel sheets have a merged title in row 0, real headers in row 1 (0-indexed)."""
    df = pd.read_excel(path, sheet_name=sheet_name, header=header_row)
    df = df.dropna(axis=1, how="all")
    return df


def load_bunker_fuel(path=DEFAULT_XLSX_PATH):
    df = _load_sheet(path, "1_Daily_Crude_Bunker_Fuel")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def load_freight_fixtures(path=DEFAULT_XLSX_PATH):
    df = _load_sheet(path, "2_Freight_Company_Fixtures")
    df["Year"] = df["Year"].astype(int)
    return df.sort_values("Year").reset_index(drop=True)


def load_ports(path=DEFAULT_XLSX_PATH):
    df = _load_sheet(path, "3_Ports_Master_Deep_Detail")
    # split the comma-separated compatibility / commodity lists into lists
    df["Compatible_Vessels_List"] = df["Compatible_Vessels"].apply(
        lambda x: [v.strip() for v in str(x).split(",")]
    )
    df["Primary_Commodities_List"] = df["Primary_Commodities"].apply(
        lambda x: [v.strip() for v in str(x).split(",")]
    )
    return df


def load_fleet_rates(path=DEFAULT_XLSX_PATH):
    df = _load_sheet(path, "4_Company_Fleet_Rates_Monthly")
    df["Month"] = pd.to_datetime(df["Month"], format="%Y-%m")
    return df.sort_values(["Company_Name", "Month"]).reset_index(drop=True)


def load_routes_freight(path=DEFAULT_XLSX_PATH):
    df = _load_sheet(path, "5_Routes_Monthly_Freight_Report")
    df["Month"] = pd.to_datetime(df["Month"], format="%Y-%m")
    return df.sort_values(["Route_ID", "Month"]).reset_index(drop=True)


def load_tariffs(path=DEFAULT_XLSX_PATH):
    df = _load_sheet(path, "6_Tariffs_Taxes_Port_Dues")
    return df


def load_global_daily_freight(path=GLOBAL_FREIGHT_XLSX_PATH):
    """
    Loads the 'Global_Freight.xlsx' supplementary dataset: genuine DAILY freight
    market data from 2000 through the present day, covering container, dry-bulk
    Capesize, and tanker VLCC benchmark rates, daily Baltic Dry Index, daily
    bunker fuel price, and fleet utilization. This supersedes the older, coarser
    (yearly BDI / spot-check daily crude) exogenous drivers used previously, and
    is the preferred source for forecasting features going forward.
    """
    df = pd.read_excel(path, sheet_name="Daily Freight Time-Series", header=0)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True)


def load_market_cycles(path=GLOBAL_FREIGHT_XLSX_PATH):
    return pd.read_excel(path, sheet_name="Market Cycles Summary", header=0)


def load_company_profiles(path=GLOBAL_FREIGHT_XLSX_PATH):
    return pd.read_excel(path, sheet_name="Company Profiles", header=0)


def load_all(path=DEFAULT_XLSX_PATH, global_freight_path=GLOBAL_FREIGHT_XLSX_PATH):
    """Convenience: returns a dict of all cleaned DataFrames from both workbooks."""
    return {
        "bunker_fuel": load_bunker_fuel(path),
        "freight_fixtures": load_freight_fixtures(path),
        "ports": load_ports(path),
        "fleet_rates": load_fleet_rates(path),
        "routes_freight": load_routes_freight(path),
        "tariffs": load_tariffs(path),
        "global_daily_freight": load_global_daily_freight(global_freight_path),
        "market_cycles": load_market_cycles(global_freight_path),
        "company_profiles": load_company_profiles(global_freight_path),
    }


if __name__ == "__main__":
    data = load_all()
    for name, df in data.items():
        print(f"\n=== {name} : shape={df.shape} ===")
        print(df.head(2).to_string())

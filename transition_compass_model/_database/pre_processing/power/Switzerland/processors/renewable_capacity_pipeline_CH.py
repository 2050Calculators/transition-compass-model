import os
import zipfile

import pandas as pd
import requests

from transition_compass_model.model.common.data_matrix_class import DataMatrix

# Sustainable wind potential by canton, GWh/yr. Source: BFE / Meteotest,
# "Windpotenzial Schweiz 2022", Schlussbericht 24.08.2022, Tabelle 2 (pp. 12-13).
# https://pubdb.bfe.admin.ch/de/publication/download/11422
WIND_POTENTIAL_GWH_BY_CANTON = {
    "AG": 1218,
    "AR": 168,
    "AI": 81,
    "BL": 597,
    "BS": 0,
    "BE": 7030,
    "FR": 1803,
    "GE": 437,
    "GL": 24,
    "GR": 1315,
    "JU": 1908,
    "LU": 1090,
    "NE": 1147,
    "NW": 11,
    "OW": 0,
    "SH": 464,
    "SZ": 437,
    "SO": 956,
    "SG": 1515,
    "TG": 1439,
    "TI": 104,
    "UR": 77,
    "VS": 632,
    "VD": 5929,
    "ZG": 189,
    "ZH": 883,
}
# Rows sum to 29,454; the report prints 29,456 (rounding of the rows).
assert sum(WIND_POTENTIAL_GWH_BY_CANTON.values()) == 29454


def extract_renewable_capacity_data(file_url, local_filename):
    if not os.path.exists(local_filename):
        response = requests.get(file_url, stream=True)
        # Check if the request was successful
        if response.status_code == 200:
            with open(local_filename, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            print(f"File downloaded successfully as {local_filename}")
        else:
            print(f"Error: {response.status_code}, {response.text}")
    else:
        print(
            f"File {local_filename} already exists. If you want to download again delete the file"
        )

    df = pd.read_excel(local_filename, sheet_name="Anhang B")
    # Set the new header
    df.columns = df.iloc[1]
    df = df.loc[[48, 231]].copy()
    df["Technologie"] = df["Technologie"].replace(
        {
            "Photovoltaikanl. (Netz+Insel)": "pow_capacity-Pmax_PV-roof[MW]",
            "Windenergieanlagen": "pow_capacity-Pmax_WindOn[MW]",
        }
    )
    # Keep "Technologie" column and Years columns
    cols_to_keep = []
    for col in df.columns:
        if isinstance(col, int) or col == "Technologie":
            cols_to_keep.append(col)
    df = df[cols_to_keep]

    df_melted = df.melt(id_vars=["Technologie"], var_name="Years", value_name="Value")
    df_pivoted = df_melted.pivot(
        index="Years", columns="Technologie", values="Value"
    ).reset_index()
    df_pivoted["Country"] = "Switzerland"

    dm = DataMatrix.create_from_df(df_pivoted, num_cat=1)

    return dm


def run():
    # https://www.bfe.admin.ch/bfe/en/home/supply/statistics-and-geodata/energy-statistics/sector-statistics.html
    # Excel file under Renewable Energy titled "Swiss Statistics of the Renewable energies" or
    # "Schweizerische Statistik der erneuerbaren Energien 2023 - Datentabellen"
    file_url = "https://www.bfe.admin.ch/bfe/en/home/versorgung/statistik-und-geodaten/energiestatistiken/teilstatistiken.exturl.html/aHR0cHM6Ly9wdWJkYi5iZmUuYWRtaW4uY2gvZGUvcHVibGljYX/Rpb24vZG93bmxvYWQvODc4Nw==.html"
    local_filename = "data/swiss_statistics_of_the_renewable_energies.xlsx"
    dm_capacity_PV_wind_ots = extract_renewable_capacity_data(file_url, local_filename)

    return dm_capacity_PV_wind_ots


def canton_capacity_from_register(years_ots, stable_from=2010):
    # BFE per-plant register: cumulative PV/wind MW by canton and start-of-operation year.
    # Used only for canton shares (decommissioned plants are missing, so totals run low).
    # https://data.geo.admin.ch/browser/index.html#/collections/ch.bfe.elektrizitaetsproduktionsanlagen
    file_url = "https://data.geo.admin.ch/ch.bfe.elektrizitaetsproduktionsanlagen/csv/2056/ch.bfe.elektrizitaetsproduktionsanlagen.zip"
    local_filename = "data/elektrizitaetsproduktionsanlagen.zip"
    if not os.path.exists(local_filename):
        response = requests.get(file_url, timeout=120)
        response.raise_for_status()
        with open(local_filename, "wb") as f:
            f.write(response.content)
    with zipfile.ZipFile(local_filename) as z:
        with z.open("ElectricityProductionPlant.csv") as f:
            df = pd.read_csv(f, encoding="utf-8-sig")

    df = df[df["SubCategory"].isin(["subcat_2", "subcat_3"])].copy()
    if df["Canton"].isna().any() or df["BeginningOfOperation"].isna().any():
        raise ValueError("BFE register: PV/wind plants without canton or start date")
    df["Years"] = pd.to_datetime(df["BeginningOfOperation"]).dt.year
    df["Technologie"] = df["SubCategory"].map(
        {
            "subcat_2": "pow_capacity-Pmax_PV-roof[MW]",
            "subcat_3": "pow_capacity-Pmax_WindOn[MW]",
        }
    )
    df = (
        df.groupby(["Canton", "Years", "Technologie"])["TotalPower"].sum() / 1000
    )  # kW -> MW
    years_all = range(
        min(df.index.get_level_values("Years").min(), years_ots[0]), years_ots[-1] + 1
    )
    df = (
        df.unstack(["Canton", "Technologie"], fill_value=0)
        .reindex(years_all, fill_value=0)
        .cumsum()
        .loc[years_ots]
    )
    # shortcut: few plants before stable_from and shut-down ones are missing, so earlier
    # years hold the stable_from share; upgrade if an older canton source turns up.
    df.loc[df.index < stable_from] = df.loc[stable_from].values
    df = df.stack("Canton", future_stack=True).reset_index()
    df_CH = df.drop(columns="Canton").groupby("Years").sum().reset_index()
    df_CH["Canton"] = "Switzerland"
    df = pd.concat([df, df_CH]).rename(columns={"Canton": "Country"})

    return DataMatrix.create_from_df(df, num_cat=1)

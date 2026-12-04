import os
import pickle

import numpy as np
import pandas as pd

from transition_compass_model._database.pre_processing.params import (
    country_list,
    years_fts,
    years_ots,
)
from transition_compass_model.model.common.data_matrix_class import DataMatrix

####################################
######        CDD, HDD       #######
####################################

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# Population-weighted degree-day table produced by hdd_cdd_meteoswiss_CH.py
# (MeteoSwiss TabsD 1 km grid, BFS STATPOP weights). One value per region, year,
# variable and base temperature Tb.
DD_FILE = os.path.join(CURRENT_DIR, "data/meteoswiss_tabsd/hdd_cdd_annual_CH.csv")

# variable in the csv -> (variable in the DataMatrix, unit)
DD_VARIABLES = {
    "HDD": ("clm_HDD", "daysK"),
    "N_below": ("clm_days-below", "days"),
    "CDD": ("clm_CDD", "daysK"),
    "N_above": ("clm_days-above", "days"),
}
DAY_COUNT_VARIABLES = ["clm_days-below", "clm_days-above"]

# Canton names in the csv that differ from the names in country_list
CANTON_NAME_IN_FILE = {
    "Basel Landschaft": "Basel-Landschaft",
    "Basel Stadt": "Basel-Stadt",
    "Geneva": "Genève",
    "Lucerne": "Luzern",
    "Zurich": "Zürich",
}


def load_degree_day_table(countries):
    """Degree-day table as a DataMatrix: Country x Years x Variables x Categories1,
    where Categories1 are the base temperatures Tb as strings ("-5" ... "30")."""
    df = pd.read_csv(DD_FILE)
    file_to_model = {v: k for k, v in CANTON_NAME_IN_FILE.items()}
    df["region"] = df["region"].replace(file_to_model)
    df["variable"] = df["variable"].map({k: v[0] for k, v in DD_VARIABLES.items()})
    missing = set(countries) - set(df["region"])
    if missing:
        raise ValueError(f"Regions missing in {DD_FILE}: {sorted(missing)}")

    years = sorted(int(y) for y in df["year"].unique())
    tbs = sorted(df["Tb"].unique())
    variables = [v[0] for v in DD_VARIABLES.values()]
    index = pd.MultiIndex.from_product([countries, years, variables, tbs])
    values = df.set_index(["region", "year", "variable", "Tb"])["value"].reindex(index)
    if values.isna().any():
        raise ValueError("Incomplete degree-day table")

    dm = DataMatrix(
        col_labels={
            "Country": list(countries),
            "Years": years,
            "Variables": variables,
            "Categories1": [f"{tb:g}" for tb in tbs],
        },
        units={v[0]: v[1] for v in DD_VARIABLES.values()},
    )
    dm.array = values.to_numpy().reshape(dm.array.shape)
    # Other sectors combine DataMatrices by position, so keep the alphabetical order
    # used by the other pickles (not the order of country_list)
    dm.sort("Country")
    return dm


def extrapolate_trend(dm, years_out):
    """Placeholder forecast until the CH2025 scenarios are processed: ordinary
    least-squares linear trend over all observed years, per country, variable and Tb,
    evaluated at years_out. Degree-days are clipped at 0, day counts to [0, 365]."""
    years_obs = np.array(dm.col_labels["Years"], dtype=float)
    y = np.moveaxis(dm.array, 1, 0)  # years first
    slope, intercept = np.polyfit(years_obs, y.reshape(len(years_obs), -1), 1)
    out = intercept + slope * np.array(years_out, dtype=float)[:, np.newaxis]
    out = np.moveaxis(out.reshape((len(years_out),) + y.shape[1:]), 0, 1)

    dm_out = DataMatrix(
        col_labels={**dm.col_labels, "Years": list(years_out)}, units=dm.units
    )
    dm_out.array = np.maximum(out, 0)
    idx = dm_out.idx
    for var in DAY_COUNT_VARIABLES:
        dm_out.array[:, :, idx[var], ...] = np.minimum(
            dm_out.array[:, :, idx[var], ...], 365
        )
    return dm_out


dm_dd = load_degree_day_table(country_list)
missing_ots = set(years_ots) - set(dm_dd.col_labels["Years"])
if missing_ots:
    raise ValueError(f"Degree-day table has no data for {sorted(missing_ots)}")

dm_dd_ots = dm_dd.filter({"Years": years_ots})
dm_dd_fts = extrapolate_trend(dm_dd, years_fts)

# One DataMatrix under the "temp" lever: HDD, CDD and day counts for every base
# temperature Tb. Buildings derives the metrics it needs (incl. AC uptake) from it.
DM_climate_new = {
    "ots": {"temp": dm_dd_ots},
    "fts": {"temp": {lev: dm_dd_fts.copy() for lev in range(1, 5)}},
}

file = os.path.join(CURRENT_DIR, "../../../data/datamatrix/climate.pickle")
with open(file, "wb") as handle:
    pickle.dump(DM_climate_new, handle, protocol=pickle.HIGHEST_PROTOCOL)

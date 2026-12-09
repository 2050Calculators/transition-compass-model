import os

import numpy as np

from transition_compass_model._database.pre_processing.api_routine_Eurostat import (
    get_data_api_eurostat,
)
from transition_compass_model._database.pre_processing.update_baseyear import (
    update_module,
)
from transition_compass_model.model.common.auxiliary_functions import (
    create_years_list,
    linear_forecast_BAU_w_noise,
    my_pickle_dump,
)
from transition_compass_model.model.common.data_matrix_class import DataMatrix

years_ots = create_years_list(start_year=1990, end_year=2023, step=1)
years_fts = create_years_list(start_year=2025, end_year=2050, step=5)

# Fetch EU27 aggregate HDD/CDD from Eurostat (nrg_chdd_a).
# EU27_2020 is the Eurostat code for the EU-27 aggregate; it maps to "EU27" via
# the internal dict_iso2 in get_data_api_eurostat.
filter_dict = {"geo\\TIME_PERIOD": ["EU27_2020"]}
mapping_dim = {"Country": "geo\\TIME_PERIOD", "Variables": "indic_nrg"}
dm_hdd_cdd = get_data_api_eurostat(
    "nrg_chdd_a", filter_dict, mapping_dim, unit="daysK", years=years_ots
)
dm_hdd_cdd.rename_col(["CDD", "HDD"], ["clm_CDD", "clm_HDD"], dim="Variables")

# Forecast FTS with a linear BAU projection (all 4 levels identical for climate)
dm_hdd_cdd_fts = linear_forecast_BAU_w_noise(
    dm_hdd_cdd, start_t=1990, years_ots=years_ots, years_fts=years_fts
)
dm_hdd_cdd_fts.array = np.maximum(0, dm_hdd_cdd_fts.array)
dm_hdd_cdd.append(dm_hdd_cdd_fts, dim="Years")

# Match the climate.pickle layout: Country x Years x Variables x Categories1, where
# Categories1 are the base temperatures Tb ("-5" ... "30", as in the CH table).
# Eurostat gives one value per year only (HDD 18/15, CDD 21/24), so it is copied to
# every Tb and day counts are 0: buildings then uses the Eurostat value as adjusted
# HDD/CDD, whatever Tb or indoor temperature it reads.
# shortcut: values only exact at Tb 15 (heating) / 24 (cooling) read by buildings;
# needs a daily EU temperature source if other thresholds are used.
tbs = [str(tb) for tb in range(-5, 31)]
variables = {
    "clm_HDD": ("daysK", dm_hdd_cdd[:, :, "clm_HDD"]),
    "clm_days-below": ("days", 0),
    "clm_CDD": ("daysK", dm_hdd_cdd[:, :, "clm_CDD"]),
    "clm_days-above": ("days", 0),
}
dm_dd = DataMatrix(
    col_labels={
        "Country": dm_hdd_cdd.col_labels["Country"],
        "Years": dm_hdd_cdd.col_labels["Years"],
        "Variables": list(variables),
        "Categories1": tbs,
    },
    units={var: unit for var, (unit, _) in variables.items()},
)
for var, (_, arr) in variables.items():
    dm_dd[:, :, var, :] = np.asarray(arr, dtype=float)[..., np.newaxis]
dm_hdd_cdd = dm_dd

# Split into OTS and FTS
dm_ots = dm_hdd_cdd.filter({"Years": years_ots})
dm_fts = dm_hdd_cdd.filter({"Years": years_fts})

# Build pickle structure matching climate.pickle layout
DM_climate_new = {"ots": {"temp": dm_ots}, "fts": {"temp": {}}}
for lev in range(1, 5):
    DM_climate_new["fts"]["temp"][lev] = dm_fts.copy()

# Move base year 2023 -> 2025 (2025 = level 1 forecast, 2024 interpolated), as the
# model pickle is on base year 2025.
DM_climate_new = update_module(DM_climate_new)

# Merge EU27 into climate.pickle (preserves existing CH/canton data)
current_file_directory = os.path.dirname(os.path.abspath(__file__))
pickle_file = os.path.join(
    current_file_directory, "../../../data/datamatrix/climate.pickle"
)
my_pickle_dump(DM_climate_new, pickle_file)

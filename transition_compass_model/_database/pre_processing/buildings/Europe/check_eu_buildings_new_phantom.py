"""
Standalone diagnostic for the EU27 buildings OTS phantom new construction.

Replicates the OTS floor area computation from bld_floor_area_workflow() without
running the full model, so intermediate per-class pre-clip residuals are accessible.

Run with:
    uv run python transition_compass_model/_database/pre_processing/buildings/Europe/check_eu_buildings_new_phantom.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../../.."))

import logging

from transition_compass_model.model.common.auxiliary_functions import (
    filter_country_and_load_data_from_pickles,
)
from transition_compass_model.model.common.config_loader import load_lever_config
from transition_compass_model.model.interactions import runner

# ---------------------------------------------------------------------------
# Load data the same way buildings_module.py does
# ---------------------------------------------------------------------------
country_list = ["EU27"]
years_ots = list(range(1990, 2026))  # global params: 1990–2025
years_fts = [2030, 2035, 2040, 2045, 2050]

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

lever_setting = load_lever_config()
years_setting = [1990, 2025, 2030, 2050, 5]

DM_input = filter_country_and_load_data_from_pickles(
    country_list=country_list, modules_list=["climate", "lifestyles", "buildings"]
)

# Replicate buildings_module.py DM assembly (lines 33-37)
DM_buildings = DM_input["buildings"]
lever = lever_setting.get("buildings", 1)
DM_ots_fts = {}
for key in DM_buildings["ots"]:
    DM_ots_fts[key] = DM_buildings["ots"][key]
for key in DM_buildings["fts"]:
    if key in DM_ots_fts:
        # merge fts level into existing ots DM — skip for this diagnostic
        pass
    else:
        DM_ots_fts[key] = DM_buildings["fts"][key]

DM_floor_area = DM_ots_fts["building-renovation-rate"]
DM_floor_area["bld_type"] = DM_buildings["fxa"]["bld_type"]
DM_floor_area["bld_age"] = DM_buildings["fxa"]["bld_age"]
DM_floor_area["floor-intensity"] = DM_ots_fts["floor-intensity"]

# ---------------------------------------------------------------------------
# Replicate the OTS section of bld_floor_area_workflow() step by step
# ---------------------------------------------------------------------------
# Need dm_lfs (population) — run lifestyles first
output, _ = runner(
    lever_setting, years_setting, DM_input, ["climate", "lifestyles"], logger
)
dm_lfs = output["lifestyles"]

# --- Floor demand ---
dm_floor_demand = DM_floor_area["floor-intensity"].filter(
    {"Variables": ["lfs_floor-intensity_space-cap", "bld_floor-intensity_nonres-cap"]},
    inplace=False,
)
dm_lfs_ots = dm_lfs.filter({"Years": years_ots}, inplace=False)
dm_floor_demand.append(dm_lfs_ots, dim="Variables")
dm_floor_demand.operation(
    "lfs_floor-intensity_space-cap",
    "+",
    "bld_floor-intensity_nonres-cap",
    out_col="bld_floor-intensity_total-cap",
    unit="m2/cap",
)
dm_floor_demand.operation(
    "lfs_population_total",
    "*",
    "bld_floor-intensity_total-cap",
    out_col="bld_floor-area_total",
    unit="m2",
)

dm_bld_ots = DM_floor_area["bld_type"].filter({"Years": years_ots})
idx_d = dm_floor_demand.idx
idx_b = dm_bld_ots.idx
arr = (
    dm_floor_demand.array[:, :, idx_d["bld_floor-area_total"], np.newaxis, np.newaxis]
    * dm_bld_ots.array[:, :, idx_b["bld_building-mix_stock"], :, :]
)
dm_bld_ots.add(arr, dim="Variables", col_label="bld_floor-area_stock", unit="m2")

# --- Waste ---
dm_demolition = DM_floor_area["bld_demolition-rate"].filter({"Years": years_ots})
dm_stock_cat = dm_bld_ots.filter({"Variables": ["bld_floor-area_stock"]})
dm_stock_tot = dm_stock_cat.group_all("Categories2", inplace=False)
dm_demolition.append(dm_stock_tot, dim="Variables")
dm_demolition.lag_variable("bld_demolition-rate", shift=1, subfix="_tm1")
dm_demolition.lag_variable("bld_floor-area_stock", shift=1, subfix="_tm1")
dm_demolition.operation(
    "bld_floor-area_stock_tm1",
    "*",
    "bld_demolition-rate_tm1",
    out_col="bld_floor-area_waste",
    unit="m2",
)
dm_dem_distr = DM_floor_area["bld_age"]
dm_dem_distr.rename_col("bld_age", "bld_to-demolish", "Variables")
mask_gt_50 = dm_dem_distr.array > 50
dm_dem_distr.array[mask_gt_50] = 1
dm_dem_distr.array[~mask_gt_50] = 0
dm_demolished = dm_dem_distr.filter({"Years": years_ots})
dm_demolished.append(dm_stock_cat, dim="Variables")
dm_demolished.operation(
    "bld_to-demolish",
    "*",
    "bld_floor-area_stock",
    out_col="bld_demolition-distribution",
    unit="m2",
)
dm_demolished.filter({"Variables": ["bld_demolition-distribution"]}, inplace=True)
dm_demolished.normalise(dim="Categories2")
idx_1 = dm_demolished.idx
idx_2 = dm_demolition.idx
arr = (
    dm_demolished.array[:, :, idx_1["bld_demolition-distribution"], ...]
    * dm_demolition.array[:, :, idx_2["bld_floor-area_waste"], :, np.newaxis]
)
dm_bld_ots.add(arr, dim="Variables", col_label="bld_floor-area_waste", unit="m2")

# --- Renovation ---
dm_rr_ots = DM_floor_area["bld_renovation-rate"].filter({"Years": years_ots})
dm_renov_redistr_ots = DM_floor_area["bld_renovation-redistribution"].filter(
    {"Years": years_ots}
)
idx = dm_bld_ots.idx
idx_r = dm_rr_ots.idx
idx_rd = dm_renov_redistr_ots.idx
dm_bld_ots.lag_variable("bld_floor-area_stock", shift=1, subfix="_tm1")
arr = np.nansum(
    dm_bld_ots.array[:, :, idx["bld_floor-area_stock_tm1"], :, :]
    * dm_rr_ots.array[:, :, idx_r["bld_renovation-rate"], :, np.newaxis],
    axis=-1,
    keepdims=True,
) * (
    dm_renov_redistr_ots.array[
        :, :, idx_rd["bld_renovation-redistribution-in"], np.newaxis, :
    ]
    - dm_renov_redistr_ots.array[
        :, :, idx_rd["bld_renovation-redistribution-out"], np.newaxis, :
    ]
)
dm_bld_ots.add(arr, dim="Variables", col_label="bld_floor-area_renovated", unit="m2")

# --- New (PRE-clip) ---
idx = dm_bld_ots.idx
arr_new_raw = (
    dm_bld_ots.array[:, :, idx["bld_floor-area_stock"], ...]
    - dm_bld_ots.array[:, :, idx["bld_floor-area_stock_tm1"], ...]
    + dm_bld_ots.array[:, :, idx["bld_floor-area_waste"], ...]
    - dm_bld_ots.array[:, :, idx["bld_floor-area_renovated"], ...]
)
arr_new_clipped = np.maximum(arr_new_raw, 0)
arr_new_clipped[:, 0, ...] = arr_new_clipped[:, 1, ...]

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
bld_types = dm_bld_ots.col_labels["Categories1"]
energy_classes = dm_bld_ots.col_labels["Categories2"]
all_years = dm_bld_ots.col_labels["Years"]
eu27_idx = dm_bld_ots.col_labels["Country"].index("EU27")

check_years = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]

print("=" * 70)
print("EU27 OTS New Floor Area (Mm²/yr): pre-clip vs post-clip, by energy class")
print("=" * 70)

for yr in check_years:
    if yr not in all_years:
        continue
    yi = all_years.index(yr)
    pre = arr_new_raw[eu27_idx, yi, ...]  # shape: (bld_type, energy_class)
    post = arr_new_clipped[eu27_idx, yi, ...]

    pre_by_class = pre.sum(axis=0) / 1e6  # sum over bld types → Mm²
    post_by_class = post.sum(axis=0) / 1e6
    phantom_by_class = post_by_class - pre_by_class  # = -min(pre,0)/1e6

    print(f"\n{yr}:")
    print(f"  {'Class':<6} {'pre-clip':>10} {'post-clip':>10} {'phantom':>10}")
    for ci, cls in enumerate(energy_classes):
        print(
            f"  {cls:<6} {pre_by_class[ci]:>10.1f} {post_by_class[ci]:>10.1f} {phantom_by_class[ci]:>10.1f}"
        )
    print(
        f"  {'TOTAL':<6} {pre_by_class.sum():>10.1f} {post_by_class.sum():>10.1f} {phantom_by_class.sum():>10.1f}"
    )

print("\n" + "=" * 70)
print("Annual totals (Mm²/yr) pre-clip and post-clip across all classes+types")
print("=" * 70)
print(f"{'Year':<8} {'pre-clip':>12} {'post-clip':>12} {'phantom':>12}")
for yr in check_years:
    if yr not in all_years:
        continue
    yi = all_years.index(yr)
    pre_tot = arr_new_raw[eu27_idx, yi, ...].sum() / 1e6
    post_tot = arr_new_clipped[eu27_idx, yi, ...].sum() / 1e6
    print(f"{yr:<8} {pre_tot:>12.1f} {post_tot:>12.1f} {post_tot - pre_tot:>12.1f}")

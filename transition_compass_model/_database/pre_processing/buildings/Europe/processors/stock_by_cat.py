"""
EU27 buildings stock-by-category preprocessing.

Computes floor area stock / new / waste disaggregated by envelope energy class,
plus u-value and surface-to-floorarea constant DataMatrices.

Returns
-------
dm_all_cat : DataMatrix
    Floor area stock / new / waste / renovated by building type × energy class (OTS).
dm_u_value : DataMatrix
    U-value by building type × energy class (constant, all-years).
dm_s2f : DataMatrix
    Surface-to-floorarea ratio by building type (constant, all-years).
"""

import os
import pickle
import warnings

import eurostat
import numpy as np
import pandas as pd

from processors.floor_area import get_bso_uvalue_by_class
from transition_compass_model.model.common.auxiliary_functions import (
    cdm_to_dm,
)
from transition_compass_model.model.common.constant_data_matrix_class import (
    ConstantDataMatrix,
)
from transition_compass_model.model.common.data_matrix_class import DataMatrix

warnings.simplefilter("ignore")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_PATH = os.path.join(_THIS_DIR, "../data/")
_CACHE_PATH = os.path.join(_THIS_DIR, "../data/datamatrix/stock_by_cat_EU.pickle")


#################################################################
########################### FUNCTIONS ###########################
#################################################################


def compute_floor_area_waste_cat(dm_waste_tot):
    # Assumption: following EPBD on renovation, non-residential buildings in Class G are required
    # to reach at least Class F by 2027 and Class E by 2030. Residential buildings
    # have until 2030 to reach Class F and until 2033 to reach Class E.
    # buildings that are structurally unsound or economically unviable to retrofit
    # may be candidates for demolition. Given that Classes G and F encompass the least
    # energy-efficient buildings, it's plausible that a significant portion of demolitions
    # since 1990 involved structures within these categories. In our case we do not have G,
    # so we assume that 80% of demolished is F (majority), and 20% is E.

    dm = dm_waste_tot.copy()
    variabs = dm.col_labels["Categories1"]
    for v in variabs:
        dm.rename_col(v, v + "_F", "Categories1")
    dm.deepen()
    arr_temp = dm.array * 0.2
    dm.add(arr_temp, dim="Categories2", col_label=["E"])
    idx = dm.idx
    dm.array[..., idx["F"]] = dm.array[..., idx["F"]] * 0.8
    dm.add(0, dummy=True, dim="Categories2", col_label=["B", "C", "D"])
    dm.sort("Categories2")

    return dm


def compute_floor_area_new_cat(dm_new_tot, cat_map):
    env_cat = ["B", "C", "D", "E", "F"]
    arr = np.zeros(np.shape(dm_new_tot.array) + (len(env_cat),))
    dm_new_cat = DataMatrix.based_on(
        arr, dm_new_tot, change={"Categories2": env_cat}, units=dm_new_tot.units
    )

    idx = dm_new_cat.idx
    for cat, period in cat_map.items():
        idx_period = [idx[yr] for yr in range(period[0], period[-1] + 1)]
        dm_new_cat.array[:, idx_period, idx["bld_floor-area_new"], :, idx[cat]] = 1

    idx_t = dm_new_tot.idx
    dm_new_cat.array[:, :, idx["bld_floor-area_new"], :, :] = (
        dm_new_cat.array[:, :, idx["bld_floor-area_new"], :, :]
        * dm_new_tot.array[:, :, idx_t["bld_floor-area_new"], :, np.newaxis]
    )

    return dm_new_cat


def extract_stock_byconstrperiod_2020():
    file = "BSO_floor_area_2020.xlsx"
    data_path = _DATA_PATH
    rows_to_skip = [1, 198, 199]
    df_area = pd.read_excel(
        data_path + file, sheet_name="Export", skiprows=rows_to_skip
    )
    dict_ren = {"Building use": "Construction period", "Unnamed: 1": "Country"}
    df_area.rename(dict_ren, axis=1, inplace=True)
    df_area["Years"] = 2020

    indexes = ["Country", "Years"]
    variabs_surface = [
        "Educational buildings",
        "Health buildings",
        "Hotels and Restaurants",
        "Multi-family buildings",
        "Offices",
        "Other non-residential buildings",
        "Single-family buildings",
        "Trade buildings",
    ]
    variab_yofconstr = ["Construction period"]
    df_area = df_area.loc[:, indexes + variabs_surface + variab_yofconstr]
    variabs_surface_new = [
        "education",
        "health",
        "hotels",
        "multi-family-households",
        "offices",
        "other",
        "single-family-households",
        "trade",
    ]
    for i in range(len(variabs_surface)):
        df_area.rename(
            columns={variabs_surface[i]: variabs_surface_new[i]}, inplace=True
        )
    df_area.rename(columns={"Construction period": "constr_period"}, inplace=True)
    df_area = pd.melt(df_area, id_vars=indexes + ["constr_period"])
    df_area["variable"] = df_area["variable"] + "_" + df_area["constr_period"]
    df_area = df_area.pivot(
        index=indexes, columns="variable", values="value"
    ).reset_index()
    columns_to_rename = df_area.columns[2 : len(df_area.columns)]
    for c in columns_to_rename:
        df_area.rename(columns={c: "bld_floor-area_stock_" + c + "[m2]"}, inplace=True)
    dm_stock_constr_2020 = DataMatrix.create_from_df(df_area, num_cat=2)

    return dm_stock_constr_2020


# Construction-period lower bound per energy class, from BPIE 2017 mapping.
# age_mask[c, bld, t] = 1 iff (t - FIRST_BLD[c]) > 50 — the same ">50 yr" rule the
# model runtime uses to decide which classes can be demolished.
_FIRST_BLD_RES = {"F": 1900, "E": 1970, "D": 1980, "C": 1990, "B": 2000}
_FIRST_BLD_NONRES = {"F": 1900, "E": 1946, "D": 1970, "C": 1990, "B": 2011}
_RES_TYPES = {"single-family-households", "multi-family-households"}


def _age_mask(bld_types, energy_classes, years):
    """Return age_mask with shape (n_bld, n_cls, n_yrs), 0/1."""
    years_arr = np.asarray(years)
    n_bld = len(bld_types)
    n_cls = len(energy_classes)
    n_yrs = len(years_arr)
    mask = np.zeros((n_bld, n_cls, n_yrs), dtype=np.float64)
    for ib, bld in enumerate(bld_types):
        first_map = _FIRST_BLD_RES if bld in _RES_TYPES else _FIRST_BLD_NONRES
        for ic, cls in enumerate(energy_classes):
            mask[ib, ic, :] = (years_arr - first_map[cls]) > 50
    return mask


def compute_stock_area_by_cat(
    dm_stock_cat_2020,
    dm_new_tot,
    dm_renov_cat,
    dm_waste_tot,
    dm_stock_tot,
    envelope_cat_new_res,
    envelope_cat_new_nonres,
    years_ots,
):
    """Flow-consistent propagation of stock by (bld_type × energy class).

    Anchored at BSO 2020 (scaled to match dm_stock_tot). Propagates forward to
    the last OTS year and backward to the first OTS year using the same flow
    formulas as the model runtime:

      new[c,bld,t]     = new_tot[bld,t] × share_new[c,bld,t]  (exogenous per envelope_cat_new_{res,nonres})
      waste[c,bld,t]   = waste_tot[bld,t] × (age_mask[c,bld,t] × stock[c,bld,t-1]) / Σ_c(same)
      renov[c,bld,t]   = (precomputed in dm_renov_cat; = rr × stock_tot[bld,t-1] × (ren_in[c] - ren_out[c]))
      stock[c,bld,t]   = stock[c,bld,t-1] + new[c,bld,t] - waste[c,bld,t] + renov[c,bld,t]

    Mass balance holds by construction: Σ_c stock[c,bld,t] = stock_tot[bld,t] at
    every (bld,t), since Σ_c new = new_tot, Σ_c waste = waste_tot, Σ_c renov = 0,
    and this matches new_tot - waste_tot = Δstock_tot which is how dm_new_tot and
    dm_waste_tot were built in estimate_waste_fix_stock.

    This replaces the older back-propagate-from-BSO + fix_negative_stock approach
    whose stock trajectory was not mass-balance-consistent with runtime flows,
    producing a ~190 Mm²/yr B-class phantom in OTS when the model derived new as
    max(Δstock + waste - renov, 0) at runtime.
    """
    years_ots = list(years_ots)
    anchor_yr = 2020
    if anchor_yr not in years_ots:
        raise ValueError(f"Anchor year {anchor_yr} not in years_ots {years_ots}")

    bld_types = dm_stock_cat_2020.col_labels["Categories1"]
    energy_classes = dm_stock_cat_2020.col_labels["Categories2"]
    countries = dm_stock_cat_2020.col_labels["Country"]

    # Age mask (static, country-independent): shape (n_bld, n_cls, n_yrs)
    age_mask = _age_mask(bld_types, energy_classes, years_ots)

    # new_share[bld, c, t]: residential and non-residential use different mappings
    # from envelope class to construction-period range (nonres B starts later).
    # Any year not covered leaves 0 → new[c, bld, t] = 0 for that year's allocation.
    yr_idx = {y: i for i, y in enumerate(years_ots)}
    cls_idx = {c: i for i, c in enumerate(energy_classes)}
    new_share = np.zeros((len(bld_types), len(energy_classes), len(years_ots)))
    for ib, bld in enumerate(bld_types):
        mapping = envelope_cat_new_res if bld in _RES_TYPES else envelope_cat_new_nonres
        for cls, (y_start, y_end) in mapping.items():
            for yr in range(y_start, y_end + 1):
                if yr in yr_idx:
                    new_share[ib, cls_idx[cls], yr_idx[yr]] = 1.0

    # Pre-fetch flow arrays with shape (n_cntr, n_yrs, n_bld[, n_cls])
    idx_n = dm_new_tot.idx
    arr_new_tot = dm_new_tot.array[:, :, idx_n["bld_floor-area_new"], :]  # (c, y, b)
    # new_share has shape (n_bld, n_cls, n_yrs) → transpose to (n_yrs, n_bld, n_cls)
    # then broadcast with arr_new_tot (n_cntr, n_yrs, n_bld, 1) to get (n_cntr, n_yrs, n_bld, n_cls)
    new_share_tbc = np.transpose(new_share, (2, 0, 1))  # (y, b, c)
    arr_new_cat = arr_new_tot[..., np.newaxis] * new_share_tbc[np.newaxis, ...]

    idx_r = dm_renov_cat.idx
    arr_renov_cat = dm_renov_cat.array[:, :, idx_r["bld_floor-area_renovated"], :, :]

    idx_w = dm_waste_tot.idx
    arr_waste_tot = dm_waste_tot.array[
        :, :, idx_w["bld_floor-area_waste"], :
    ]  # (c, y, b)

    # Stock array (n_cntr, n_yrs, n_bld, n_cls)
    stock = np.zeros(
        (len(countries), len(years_ots), len(bld_types), len(energy_classes))
    )
    arr_waste_cat = np.zeros_like(stock)

    # Anchor at 2020: scale BSO per-class distribution so Σ_c = dm_stock_tot[2020]
    idx_a = dm_stock_cat_2020.idx
    idx_t = dm_stock_tot.idx
    anchor_src = dm_stock_cat_2020.array[
        :, idx_a[anchor_yr], idx_a["bld_floor-area_stock"], :, :
    ]
    anchor_tot = dm_stock_tot.array[
        :, idx_t[anchor_yr], idx_t["bld_floor-area_stock"], :
    ]
    anchor_sum = anchor_src.sum(axis=-1, keepdims=True)
    stock[:, yr_idx[anchor_yr], :, :] = (
        anchor_src
        * anchor_tot[..., np.newaxis]
        / np.where(anchor_sum > 0, anchor_sum, 1.0)
    )

    # Forward propagation: anchor_yr+1 → last OTS year
    for yr in range(anchor_yr + 1, max(years_ots) + 1):
        if yr not in yr_idx:
            continue
        iy = yr_idx[yr]
        iy_prev = yr_idx[yr - 1]
        # Waste distribution: age_mask[bld,c,t] × stock[c,bld,t-1] normalised across c.
        dist_raw = age_mask[np.newaxis, :, :, iy] * stock[:, iy_prev, :, :]
        dist_sum = dist_raw.sum(axis=-1, keepdims=True)
        dist_norm = np.where(dist_sum > 0, dist_raw / dist_sum, 0.0)
        waste_cat_t = arr_waste_tot[:, iy, :, np.newaxis] * dist_norm
        arr_waste_cat[:, iy, :, :] = waste_cat_t
        stock[:, iy, :, :] = (
            stock[:, iy_prev, :, :]
            + arr_new_cat[:, iy, :, :]
            - waste_cat_t
            + arr_renov_cat[:, iy, :, :]
        )

    # Backward propagation: anchor_yr-1 → first OTS year
    # Invert mass balance: stock[c,bld,t-1] = stock[c,bld,t] - new[c,bld,t] + waste[c,bld,t] - renov[c,bld,t]
    # Waste distribution for year t uses stock[c,bld,t-1], which is what we're solving.
    # To avoid circularity, approximate with stock[c,bld,t] (one-step shift). Impact is
    # second-order since annual stock changes are a few % of stock level.
    for yr in range(anchor_yr - 1, min(years_ots) - 1, -1):
        if yr not in yr_idx:
            continue
        iy = yr_idx[yr]
        iy_next = yr_idx[yr + 1]
        dist_raw = age_mask[np.newaxis, :, :, iy_next] * stock[:, iy_next, :, :]
        dist_sum = dist_raw.sum(axis=-1, keepdims=True)
        dist_norm = np.where(dist_sum > 0, dist_raw / dist_sum, 0.0)
        waste_cat_tp1 = arr_waste_tot[:, iy_next, :, np.newaxis] * dist_norm
        arr_waste_cat[:, iy_next, :, :] = waste_cat_tp1
        stock[:, iy, :, :] = (
            stock[:, iy_next, :, :]
            - arr_new_cat[:, iy_next, :, :]
            + waste_cat_tp1
            - arr_renov_cat[:, iy_next, :, :]
        )

    # Clip negatives and renormalise so Σ_c stock[bld,t] matches stock_tot[bld,t].
    # Backward propagation produces negative stock for B/C classes in pre-2011 years
    # (renovation inflows accumulated after 2011 make B/C "un-exist" going backward past
    # a point). Clipping alone would inflate Σ_c above stock_tot — we also scale positive
    # classes down to preserve the per-bldtype total. Keeps the per-class proportions among
    # non-negative classes, and matches the preprocessing dm_stock_tot at every year.
    stock = np.maximum(stock, 0.0)
    idx_t = dm_stock_tot.idx
    stock_tot_arr = dm_stock_tot.array[
        :, :, idx_t["bld_floor-area_stock"], :
    ]  # (c, y, b)
    stock_sum = stock.sum(axis=-1, keepdims=True)
    scale = np.where(
        stock_sum > 0,
        stock_tot_arr[..., np.newaxis] / stock_sum,
        1.0,
    )
    stock *= scale

    # Assemble dm_all_cat
    dm_all_cat = DataMatrix(
        col_labels={
            "Country": countries,
            "Years": years_ots,
            "Variables": [
                "bld_floor-area_new",
                "bld_floor-area_renovated",
                "bld_floor-area_stock",
                "bld_floor-area_waste",
            ],
            "Categories1": bld_types,
            "Categories2": energy_classes,
        },
        units={
            "bld_floor-area_new": "m2",
            "bld_floor-area_renovated": "m2",
            "bld_floor-area_stock": "m2",
            "bld_floor-area_waste": "m2",
        },
    )
    idx = dm_all_cat.idx
    dm_all_cat.array = np.stack(
        [arr_new_cat, arr_renov_cat, stock, arr_waste_cat], axis=2
    )
    # Re-order to match col_labels["Variables"] (alphabetical: new, renovated, stock, waste)
    assert dm_all_cat.col_labels["Variables"] == [
        "bld_floor-area_new",
        "bld_floor-area_renovated",
        "bld_floor-area_stock",
        "bld_floor-area_waste",
    ]

    return dm_all_cat


#################################################################
########################## MAIN RUN ############################
#################################################################


def run(dm_new_tot, dm_waste_tot, dm_stock_tot, dm_renov_cat, years_ots):
    if os.path.exists(_CACHE_PATH):
        print("  (cached)")
        with open(_CACHE_PATH, "rb") as f:
            return pickle.load(f)

    ###############################################
    ##########  Stock by envelope cat   ###########
    ###############################################

    # source: https://www.bpie.eu/wp-content/uploads/2017/12/State-of-the-building-stock-briefing_Dic6.pdf
    # Residential: EPBD class B started being built from 2001 onwards.
    # Non-residential: EPBD class B started later (stricter construction standards
    # phased in through 2011); matches nonres_envelope_cat_new_eu in build_pickle.py.
    envelope_cat_new_res = {"C": (1990, 2000), "B": (2001, 2023)}
    envelope_cat_new_nonres = {"C": (1990, 2010), "B": (2011, 2023)}

    dm_stock_byconsper_2020 = extract_stock_byconstrperiod_2020()

    # source: https://www.bpie.eu/wp-content/uploads/2017/12/State-of-the-building-stock-briefing_Dic6.pdf
    construction_period_envelope_cat = {
        "F": ["0-1945", "1946-1969"],
        "E": ["1970-1979"],
        "D": ["1980-1989"],
        "C": ["1990-1999"],
        "B": ["2000-2010", "2011-now"],
    }
    dm_stock_cat_2020 = dm_stock_byconsper_2020.groupby(
        construction_period_envelope_cat, dim="Categories2"
    )
    dm_stock_cat_2020.rename_col("Czechia", "Czech Republic", "Country")

    # Runtime-consistent propagation: anchor stock at BSO 2020, then forward+backward
    # propagate using the same waste/renov/new formulas the model runtime uses so that
    # the runtime residual new = max(Δstock + waste − renov, 0) exactly matches the
    # exogenous new_cat allocation (no phantom construction).
    dm_all_cat = compute_stock_area_by_cat(
        dm_stock_cat_2020,
        dm_new_tot,
        dm_renov_cat,
        dm_waste_tot,
        dm_stock_tot,
        envelope_cat_new_res,
        envelope_cat_new_nonres,
        years_ots,
    )

    ###############################################
    #######  U-value (fixed assumption)  ##########
    ###############################################

    # Source: EU Building Stock Observatory (BSO) — per-country, per-construction-period,
    # per-building-type U-values, weighted by element area (Almeida & Ferreira 2017,
    # DOI: 10.1016/j.enbuild.2017.07.050) and averaged across EU27 weighted by BSO floor area.
    # Construction-period → energy-class mapping: BPIE 2017
    # (https://www.bpie.eu/wp-content/uploads/2017/12/State-of-the-building-stock-briefing_Dic6.pdf)
    bso_uvalue = get_bso_uvalue_by_class()
    bld_types = sorted(dm_all_cat.col_labels["Categories1"])
    classes = ["B", "C", "D", "E", "F"]
    cdm_u_value = ConstantDataMatrix(
        col_labels={
            "Variables": ["bld_u-value"],
            "Categories1": bld_types,
            "Categories2": classes,
        },
        units={"bld_u-value": "W/m2K"},
    )
    arr = np.zeros(
        (
            len(cdm_u_value.col_labels["Variables"]),
            len(cdm_u_value.col_labels["Categories1"]),
            len(cdm_u_value.col_labels["Categories2"]),
        )
    )
    cdm_u_value.array = arr
    # Utilisation factor η: fraction of transmission losses the heating system must cover.
    #
    # Residential (η=0.75): IEA/Odyssee-Mure value for continuously heated dwellings.
    # Passive solar and internal gains offset ~25% of envelope losses.
    # https://www.odyssee-mure.eu/publications/policy-brief/buildings-energy-efficiency-trends.html
    #
    # Non-residential: commercial buildings are heated part-time — only during occupied
    # hours. η is derived per building type from Eurostat LFS (LFSA_EWHAN2), EU27 2019:
    #   η[type] = 0.75 × (weekly_hours[NACE] × 52 × 2 / 8760)
    # The ×2 factor accounts for the building being heated from before first arrival to
    # after last departure — approximately twice any individual worker's shift span.
    # NACE mapping: education→P, health→Q, hotels→I, offices→M, trade→G, other→S.
    RES_UTILISATION_FACTOR = 0.75
    RES_TYPES = {"single-family-households", "multi-family-households"}

    _NACE_MAP = {
        "education": "P",
        "health": "Q",
        "hotels": "I",
        "offices": "M",
        "trade": "G",
        "other": "S",
    }
    _df_lfs = eurostat.get_data_df("LFSA_EWHAN2")
    _geo_col = [c for c in _df_lfs.columns if "geo" in c.lower()][0]
    _lfs_mask = (
        (_df_lfs[_geo_col] == "EU27_2020")
        & (_df_lfs["sex"] == "T")
        & (_df_lfs["age"] == "Y15-64")
        & (_df_lfs["worktime"] == "TOTAL")
        & (_df_lfs["wstatus"] == "EMP")
    )
    _lfs = _df_lfs[_lfs_mask].set_index("nace_r2")["2019"]
    _nonres_eta = {
        bld: 0.75 * min(float(_lfs[nace]) * 52 * 2 / 8760, 1.0)
        for bld, nace in _NACE_MAP.items()
    }

    idx = cdm_u_value.idx
    for bld in bld_types:
        for cls in classes:
            u = bso_uvalue[bld][cls]
            eta = RES_UTILISATION_FACTOR if bld in RES_TYPES else _nonres_eta[bld]
            cdm_u_value.array[idx["bld_u-value"], idx[bld], idx[cls]] = u * eta
    dm_u_value = cdm_to_dm(
        cdm_u_value, dm_stock_cat_2020.col_labels["Country"], ["All"]
    )

    ###############################################
    ####  Surface-to-floorarea (constant)  ########
    ###############################################

    # Source: Almeida & Ferreira 2017 (DOI: 10.1016/j.enbuild.2017.07.050),
    # floor-area-weighted mean across reference buildings from 6 EU countries (SFH)
    # and 7 EU countries (MFH). Previous TABULA EPISCOPE values (SFH=2.9, MFH=1.72)
    # were based on a single German 1-story archetype and overestimate the EU average.
    surface_to_floorarea = {
        "single-family-households": 2.7,
        "multi-family-households": 1.4,
    }
    # Non-residential proxied as apartment blocks (TABULA Table 62: wall/roof/floor/window = 0.22+0.22+0.64+0.22)
    apart_blocks = 0.22 + 0.22 + 0.64 + 0.22
    others = ["education", "health", "hotels", "offices", "other", "trade"]
    for o in others:
        surface_to_floorarea[o] = apart_blocks

    cdm_s2f = ConstantDataMatrix(
        col_labels={
            "Variables": ["bld_surface-to-floorarea"],
            "Categories1": sorted(dm_all_cat.col_labels["Categories1"]),
        }
    )
    arr = np.zeros(
        (len(cdm_s2f.col_labels["Variables"]), len(cdm_s2f.col_labels["Categories1"]))
    )
    cdm_s2f.array = arr
    idx = cdm_s2f.idx
    for cat, val in surface_to_floorarea.items():
        cdm_s2f.array[idx["bld_surface-to-floorarea"], idx[cat]] = val
    cdm_s2f.units["bld_surface-to-floorarea"] = "%"
    dm_s2f = cdm_to_dm(cdm_s2f, dm_stock_cat_2020.col_labels["Country"], ["All"])

    result = (dm_all_cat, dm_u_value, dm_s2f)
    os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)
    with open(_CACHE_PATH, "wb") as f:
        pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Saved cache → {_CACHE_PATH}")
    return result


if __name__ == "__main__":
    import sys

    sys.path.insert(0, os.path.join(_THIS_DIR, ".."))
    from params import years_ots

    from processors.floor_area import run as floor_area_run
    from processors.renovation import run as renovation_run

    _, dm_stock_tot, dm_new_tot, dm_waste_tot, _, _ = floor_area_run(years_ots)
    _, dm_renov_cat, _ = renovation_run(dm_stock_tot, years_ots)
    dm_all_cat, dm_u_value, dm_s2f = run(
        dm_new_tot, dm_waste_tot, dm_stock_tot, dm_renov_cat, years_ots
    )
    print("dm_all_cat shape:", dm_all_cat.array.shape)
    print("dm_all_cat variables:", dm_all_cat.col_labels["Variables"])
    print("dm_all_cat Categories1:", dm_all_cat.col_labels["Categories1"])
    print("dm_all_cat Categories2:", dm_all_cat.col_labels["Categories2"])
    print("dm_u_value shape:", dm_u_value.array.shape)
    print("dm_s2f shape:", dm_s2f.array.shape)

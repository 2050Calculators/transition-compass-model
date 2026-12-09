import os
import pickle
import re

import numpy as np

from transition_compass_model._database.pre_processing.api_routines_CH import (
    get_data_api_CH,
)
from transition_compass_model._database.pre_processing.params import (
    years_fts,
    years_ots,
)
from transition_compass_model.model.common.auxiliary_functions import (
    load_pop,
)

# NOGA 2-digit division → fxa/prod model sector.
# Sectors modelled by material balance (cement, steel, Al, Cu, glass, lime, chem) are
# NOT in fxa/prod; their energy demand comes from DM_production × intensity. Everything
# else in secondary industry that drives energy demand falls into one of these buckets.
NOGA_TO_SECTOR = {
    "fbt": [10, 11, 12],
    "textiles": [13, 14, 15],
    "wwp": [16, 17, 18],
    "mae": [28],
    "tra-equip": [29, 30],
    # ois = residual: mining (5-9), chem/pharma (19-21), rubber/plastics (22-23),
    # non-metallic minerals (23 already partly above), basic/fabricated metals (24-25),
    # electronics/electrical (26-27), other manufacturing/repair (31-33)
    # Note: NOGA 23 includes cement (Holcim Eclépens). Holcim employees inflate the
    # OIS FTE ratio slightly, but this does not cause double-counting: cement energy
    # demand is computed via the material balance, not via fxa/prod OIS.
    "ois": [5, 6, 7, 8, 9, 19, 20, 21, 22, 23, 24, 25, 26, 27, 31, 32, 33],
}

# Model material → NOGA codes for FTE-based net-import scaling.
# Formula: net_import_canton = clip(1 − (fte_ratio/pop_ratio) × (1 − net_import_CH), −1, 1)
# Categories absent from this map keep their CH value unchanged (safe fallback).
# Domestic-only materials (asphalt=0, nmm=0, ois-modelled=0) are excluded.
# Cement is excluded — uses plant-capacity override (see CEMENT_PRODUCTION_KT).
#
# Metals, glass, lime use 4-digit NOGA codes from px-x-0602010000_103 (Genre économique)
# to isolate primary production from downstream fabrication:
#   - steel=[241000]  isolates Sidérurgie (NACE 2410) from fabricated metal products (NACE 25x)
#   - aluminium=[244200]/copper=[244400]/met=[244100,244300,244500] = primary smelting only
#   - glass=[231xxx]  isolates glass (NACE 231) from ceramics/cement/lime (NACE 232-236)
#   - lime=[235200]   isolates lime (NACE 2352) from cement (NACE 2351) and ceramics
# Chem/paper/timber stay at 2-digit (NOGA 20/17/16 are already clean; no conflation issue).
MATERIAL_TO_NOGA = {
    # 4-digit codes — px-x-0602010000_103
    "glass": [231100, 231200, 231300, 231400, 231900],
    "lime": [235200],
    "steel": [241000],
    "aluminium": [244200],
    "copper": [244400],
    "met": [244100, 244300, 244500],
    # 2-digit codes — px-x-0602010000_101
    "chem": [20],
    "paper": [17],
    "timber": [16],
}

# 4-digit codes that require the finer STATENT table (px-x-0602010000_103)
_NOGA_4DIGIT = {c for v in MATERIAL_TO_NOGA.values() for c in v if c > 999}

# CEMENT — plant-capacity override for canton net-import.
# Most cantons have no cement production: net-import keeps the CH formula result.
# Cantons with cement plants override via the formula:
#   net_import = (pop_ratio × CH_consumption − plant_production) / (pop_ratio × CH_consumption)
#
# CH baseline (Cemsuisse Kennzahlen 2020, p.4+10):
#   CH cement production: deliveries 4,215 kt + exports 106 kt = 4,321 kt
#   CH cement consumption: deliveries 4,215 kt + imports 659 kt = 4,874 kt
#   → CH net-import = (659 − 106) / 4,874 ≈ +0.11 (net importer)
#   Source: https://www.cemsuisse.ch/app/uploads/2020/05/Cemsuisse_Kennzahlen_2020_RZ.pdf
#
# Vaud — Holcim Eclépens plant:
#   Production ≈ 700 kt/year — https://www.holcim.ch/fr/cimenterie-eclepens
#   ("ses 115 collaboratrices et collaborateurs contribuent à la production d'environ
#   700 000 tonnes annuelles de ciment")
#   VD consumption ≈ 0.089 × 4,874 ≈ 434 kt → net-import ≈ (434 − 700) / 434 ≈ −0.61
#
# WHY THIS OVERRIDE IS KEPT despite not reaching 700 kt at runtime:
#   The CDM derives cement demand from construction activities (floor area × kg/m², vehicles,
#   infrastructure). It captures ~28% of Cemsuisse consumption at both CH and VD level — this
#   is a structural CDM underestimation, not a VD-specific bug (VD CDM demand is proportional
#   to CH: ~8.7% of CH CDM demand ≈ population share 8.9%).
#   CH model: 2,945 kt total (CDM 1,217 kt + civil FXA 1,728 kt) vs Cemsuisse 4,321 kt (68%).
#   VD model: 347 kt total (CDM 193 kt + civil FXA 154 kt) vs Eclépens 700 kt.
#   Both production and energy track consistently at ~70% of reference — the shortfall is
#   uniform across CH and VD, not a miscalibration.
#   Without this override, the FTE formula (NOGA 23) would make VD a net importer (+0.27),
#   because Holcim workers are diluted across all non-metallic minerals nationally. That is
#   physically wrong. This override correctly makes VD a net exporter (−0.61).
_CH_CEMENT_CONSUMPTION_KT = 4_874.0  # kt/year — Cemsuisse Kennzahlen 2020
CEMENT_PRODUCTION_KT = {
    "Vaud": 700.0,  # Holcim Eclépens: https://www.holcim.ch/fr/cimenterie-eclepens
    # Other cantons: add here if cement plants are identified.
}

# STEEL — cantons with confirmed primary EAF steelmills (all others → net_import forced to 1.0).
# STATENT NOGA 241000 FTE is too noisy for small cantons (a handful of service-centre
# employees can flip net_import negative). Only confirmed primary producers are exempted:
#   Swiss Steel AG, Emmenbrücke → canton Lucerne (~529 FTE in NOGA 241000)
#   Stahl Gerlafingen AG, Gerlafingen → canton Solothurn (~494 FTE in NOGA 241000)
# Source: Worldsteel Statistical Yearbook 2020 — https://worldsteel.org/steel-topics/statistics/steel-statistical-yearbook/
# Note: the FTE formula handles LU and SO correctly (high NOGA 241000 concentration → net_import strongly negative).
# LU name-matching note: STATENT returns "Luzern" but canton_name="Lucerne"; the formula
# falls back to pop_ratio for LU (ratio≈1 → ni≈−0.81). Acceptable — LU is kept as a producer.
_CANTON_STEEL_PRODUCERS = {"Lucerne", "Solothurn"}

# NOGA 2-digit division → model product (for product-net-import scaling).
# Infrastructure products (rail, road, floor-area-*) are excluded — CH value is 0.
PRODUCT_TO_NOGA = {
    # Motor vehicles (C29)
    "2W_BEV": [29],
    "2W_ICE-gasoline": [29],
    "HDV_BEV": [29],
    "HDV_FCEV": [29],
    "HDV_ICE-diesel": [29],
    "HDV_ICE-gas": [29],
    "HDV_ICE-gasoline": [29],
    "HDV_PHEV-diesel": [29],
    "HDV_PHEV-gasoline": [29],
    "LDV_BEV": [29],
    "LDV_FCEV": [29],
    "LDV_ICE-diesel": [29],
    "LDV_ICE-gas": [29],
    "LDV_ICE-gasoline": [29],
    "LDV_PHEV-diesel": [29],
    "LDV_PHEV-gasoline": [29],
    "bus_ICE-diesel": [29],
    "bus_ICE-gas": [29],
    # Other transport equipment (C30): Stadler (Bussnang TG) + Pilatus (Stans NW) → VD FTE ≈ 0
    "planes_ICE": [30],
    "ships_ICE-diesel": [30],
    "trains_CEV": [30],
    "trains_ICE-diesel": [30],
    # Packaging: plastic (C22), glass (C23), aluminium (C24)
    "glass-pack": [23],
    "plastic-pack": [22],
    "aluminium-pack": [24],
    # Paper products (C17-C18)
    "paper-pack": [17],
    "paper-print": [18],
    "paper-san": [17],
    # Consumer electronics (C26): no VD manufacturer → FTE ≈ 0 → net-import ≈ 1
    "computer": [26],
    "phone": [26],
    "tv": [26],
    # Household appliances (C27): V-ZUG in Zug → VD FTE below pop-share
    "dishwasher": [27],
    "dryer": [27],
    "freezer": [27],
    "fridge": [27],
    "wmachine": [27],
}


def _extract_employees_4digit(cache_file):
    """Load canton-level FTE for 4-digit NOGA codes from px-x-0602010000_103.

    Only fetches the specific codes in _NOGA_4DIGIT, keeping the request small.
    """
    try:
        with open(cache_file, "rb") as handle:
            return pickle.load(handle)
    except OSError:
        pass
    table_id = "px-x-0602010000_103"
    structure, _ = get_data_api_CH(table_id, mode="example", language="fr")
    genres_needed = [
        g
        for g in structure["Genre économique"]
        if any(g.startswith(str(code)) for code in _NOGA_4DIGIT)
    ]
    filter_dict = {
        "Genre économique": genres_needed,
        "Unité d'observation": ["Equivalents plein temps"],
        "Année": structure["Année"],
        "Canton": structure["Canton"],
    }
    mapping = {
        "Country": "Canton",
        "Years": "Année",
        "Variables": "Unité d'observation",
        "Categories1": "Genre économique",
    }
    dm_employees = get_data_api_CH(
        table_id,
        mode="extract",
        mapping_dims=mapping,
        filter=filter_dict,
        units=["EPT"],
        language="fr",
    )
    dm_employees.rename_col("Equivalents plein temps", "ind_employees", dim="Variables")
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    with open(cache_file, "wb") as handle:
        pickle.dump(dm_employees, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return dm_employees


def _extract_employees_per_sector_canton(table_id, cache_file):
    try:
        with open(cache_file, "rb") as handle:
            dm_employees = pickle.load(handle)
    except OSError:
        structure, _ = get_data_api_CH(table_id, mode="example", language="fr")
        filter_dict = {
            "Division économique": structure["Division économique"],
            "Unité d'observation": ["Equivalents plein temps"],
            "Année": structure["Année"],
            "Canton": structure["Canton"],
        }
        mapping = {
            "Country": "Canton",
            "Years": "Année",
            "Variables": "Unité d'observation",
            "Categories1": "Division économique",
        }
        dm_employees = get_data_api_CH(
            table_id,
            mode="extract",
            mapping_dims=mapping,
            filter=filter_dict,
            units=["EPT"],
            language="fr",
        )
        dm_employees.rename_col(
            "Equivalents plein temps", "ind_employees", dim="Variables"
        )
        dm_employees.drop(col_label="Division économique - total", dim="Categories1")

        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with open(cache_file, "wb") as handle:
            pickle.dump(dm_employees, handle, protocol=pickle.HIGHEST_PROTOCOL)

    return dm_employees


# model canton names whose STATENT (French API) label does not contain them
STATENT_CANTON_LABEL = {
    "Basel Landschaft": "Basel-Landschaft",
    "Basel Stadt": "Basel-Stadt",
    "Geneva": "Genève",
    "Lucerne": "Luzern",
    "Zurich": "Zürich",
}


def _compute_fte_ratio(dm_employees, noga_list, canton_name, pop_share_fallback):
    """Return canton/CH FTE ratio for the given list of NOGA codes (2-digit or 4-digit).

    Searches for canton_name (mapped via STATENT_CANTON_LABEL) in STATENT API labels
    (returned in French). Falls back to pop_share_fallback if data is unavailable or
    no matching canton label is found.
    """

    def _div_num(label):
        nums = re.findall(r"\d+", label)
        return int(nums[0]) if nums else None

    divs = dm_employees.col_labels["Categories1"]
    div_nums = {d: _div_num(d) for d in divs}

    ch_labels = [c for c in dm_employees.col_labels["Country"] if "Suisse" in c]
    label = STATENT_CANTON_LABEL.get(canton_name, canton_name)
    canton_labels = [c for c in dm_employees.col_labels["Country"] if label in c]

    if not ch_labels or not canton_labels:
        return pop_share_fallback

    dm_ch = dm_employees.filter({"Country": ch_labels})
    dm_canton = dm_employees.filter({"Country": canton_labels})

    matching = [d for d, n in div_nums.items() if n in noga_list]
    if not matching:
        return pop_share_fallback

    ch_idx = [dm_ch.idx[d] for d in matching]
    canton_idx = [dm_canton.idx[d] for d in matching]

    canton_total = float(np.nansum(dm_canton.array[0, :, 0, canton_idx]))
    ch_total = float(np.nansum(dm_ch.array[0, :, 0, ch_idx]))
    return canton_total / ch_total if ch_total > 0 else pop_share_fallback


def _compute_canton_fte_ratios(dm_employees, canton_name, pop_share_fallback):
    """Return dict {model_sector: float} — time-averaged canton/CH FTE ratio."""
    return {
        sector: _compute_fte_ratio(
            dm_employees, noga_list, canton_name, pop_share_fallback
        )
        for sector, noga_list in NOGA_TO_SECTOR.items()
    }


def _apply_fte_net_import(
    dm, dim_name, noga_mapping, dm_employees, pop_ratio, canton_name, pop_share_fallback
):
    """Apply FTE-based net-import formula in-place.

    For each category in noga_mapping, replaces the CH value with:
        net_import_canton = clip(1 - (fte_ratio / pop_ratio) × (1 - net_import_CH), -1, 1)
    NaN values are preserved. Categories not in noga_mapping are left unchanged.
    """
    country = dm.col_labels["Country"][0]
    for cat, noga_list in noga_mapping.items():
        if cat not in dm.col_labels["Categories1"]:
            continue
        fte_ratio = _compute_fte_ratio(
            dm_employees, noga_list, canton_name, pop_share_fallback
        )
        ch_vals = np.array(dm[country, :, dim_name, cat])
        new_vals = 1.0 - (fte_ratio / pop_ratio) * (1.0 - ch_vals)
        new_vals = np.where(np.isnan(ch_vals), ch_vals, np.clip(new_vals, -1.0, 1.0))
        dm[country, :, dim_name, cat] = new_vals


def run(years_ots, years_fts, canton_name="Vaud"):
    current_file_directory = os.path.dirname(os.path.abspath(__file__))

    # Load CH industry pickle
    pickle_file = os.path.join(
        current_file_directory, "../../../../data/datamatrix/industry.pickle"
    )
    with open(pickle_file, "rb") as handle:
        DM_ch = pickle.load(handle)

    # ---- population ratio (used for wwp demand, civil materials, and as FTE fallback) ----
    dm_pop_ch = load_pop(["Switzerland"], years_list=years_ots)
    dm_pop_canton = load_pop([canton_name], years_list=years_ots)
    pop_ratio = float(
        np.nanmean(dm_pop_canton.array[0, :, 0] / dm_pop_ch.array[0, :, 0])
    )

    # ---- load STATENT FTE data ----
    # 2-digit table: used for product-net-import, fxa/prod (NOGA_TO_SECTOR), and
    # the 2-digit material mappings (chem=20, paper=17, timber=16)
    table_id = "px-x-0602010000_101"
    cache_file = os.path.join(
        current_file_directory, "../data/employees_per_sector_canton.pickle"
    )
    try:
        dm_employees = _extract_employees_per_sector_canton(table_id, cache_file)
    except Exception:
        # If API is unavailable: net-import keeps CH values; fxa/prod uses pop-share
        dm_employees = None

    # 4-digit table: used for precise material mappings (metals, glass, lime)
    cache_4d = os.path.join(
        current_file_directory, "../data/employees_4digit_materials.pickle"
    )
    try:
        dm_employees_4d = _extract_employees_4digit(cache_4d)
    except Exception:
        dm_employees_4d = None

    # ---- product-net-import: start from CH, apply FTE formula ----
    dm_netimp_goods = (
        DM_ch["ots"]["product-net-import"].filter({"Country": ["Switzerland"]}).copy()
    )
    dm_netimp_goods.rename_col("Switzerland", canton_name, dim="Country")

    if dm_employees is not None:
        _apply_fte_net_import(
            dm_netimp_goods,
            "product-net-import",
            PRODUCT_TO_NOGA,
            dm_employees,
            pop_ratio,
            canton_name,
            pop_ratio,
        )

    # ---- material-net-import: start from CH, apply FTE formula ----
    dm_netimp_materials = (
        DM_ch["ots"]["material-net-import"].filter({"Country": ["Switzerland"]}).copy()
    )
    dm_netimp_materials.rename_col("Switzerland", canton_name, dim="Country")

    # 2-digit materials (chem, paper, timber) use the standard 2-digit table
    _mat_noga_2d = {k: v for k, v in MATERIAL_TO_NOGA.items() if max(v) < 1000}
    if dm_employees is not None:
        _apply_fte_net_import(
            dm_netimp_materials,
            "material-net-import",
            _mat_noga_2d,
            dm_employees,
            pop_ratio,
            canton_name,
            pop_ratio,
        )

    # 4-digit materials (metals, glass, lime) use the finer 4-digit table
    _mat_noga_4d = {k: v for k, v in MATERIAL_TO_NOGA.items() if max(v) >= 1000}
    if dm_employees_4d is not None:
        _apply_fte_net_import(
            dm_netimp_materials,
            "material-net-import",
            _mat_noga_4d,
            dm_employees_4d,
            pop_ratio,
            canton_name,
            pop_ratio,
        )

    # ---- steel: force net_import = 1.0 for cantons without a primary steelmill ----
    if canton_name not in _CANTON_STEEL_PRODUCERS:
        dm_netimp_materials[canton_name, :, "material-net-import", "steel"] = 1.0

    # ---- cement: plant-capacity override (replaces FTE formula) ----
    canton_production_kt = CEMENT_PRODUCTION_KT.get(canton_name, 0.0)
    canton_cement_demand_kt = pop_ratio * _CH_CEMENT_CONSUMPTION_KT
    canton_cement_net_import = (
        canton_cement_demand_kt - canton_production_kt
    ) / canton_cement_demand_kt
    dm_netimp_materials[canton_name, :, "material-net-import", "cement"] = (
        canton_cement_net_import
    )

    # ---- fxa/prod: scale CH by canton/CH FTE ratio per model sector ----
    if dm_employees is not None:
        fte_ratios = _compute_canton_fte_ratios(dm_employees, canton_name, pop_ratio)
    else:
        fte_ratios = {s: pop_ratio for s in NOGA_TO_SECTOR}

    dm_prod_ch = DM_ch["fxa"]["prod"].filter({"Country": ["Switzerland"]}).copy()
    dm_prod_canton = dm_prod_ch.copy()
    dm_prod_canton.rename_col("Switzerland", canton_name, dim="Country")

    idx = dm_prod_canton.idx
    for sector, ratio in fte_ratios.items():
        if sector in idx:
            dm_prod_canton.array[
                idx[canton_name], :, idx["material-production"], idx[sector]
            ] *= ratio

    # civil infrastructure materials are not in NOGA_TO_SECTOR (no FTE signal);
    # scale by population ratio as proxy for construction activity
    for civil_mat in ["cement-civil", "nmm-civil", "met-civil"]:
        if civil_mat in idx:
            dm_prod_canton.array[
                idx[canton_name], :, idx["material-production"], idx[civil_mat]
            ] *= pop_ratio

    # ---- fxa/demand (wood demand): scale by canton/CH population ratio ----
    dm_wwp_demand_ch = (
        DM_ch["fxa"]["demand"].filter({"Country": ["Switzerland"]}).copy()
    )
    dm_wwp_demand_canton = dm_wwp_demand_ch.copy()
    dm_wwp_demand_canton.rename_col("Switzerland", canton_name, dim="Country")
    dm_wwp_demand_canton.array *= pop_ratio

    return dm_netimp_goods, dm_netimp_materials, dm_wwp_demand_canton, dm_prod_canton


if __name__ == "__main__":
    run(years_ots, years_fts)

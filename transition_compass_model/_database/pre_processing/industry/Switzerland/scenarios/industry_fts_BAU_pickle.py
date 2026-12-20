import os
import pickle

import numpy as np
import plotly.io as pio
from processors.industry_lever_technology_share import make_ch_technology_share_fts

from transition_compass_model._database.pre_processing.update_baseyear import (
    update_module,
)
from transition_compass_model.model.common.auxiliary_functions import (
    create_years_list,
    linear_fitting,
    my_pickle_dump,
    sort_pickle,
)

pio.renderers.default = "browser"


def make_fts(DM_industry, name, years_fts, based_on):
    """All 4 levels identical: freeze at based_on year (BAU)."""
    dm = DM_industry["ots"][name].copy()
    dm = linear_fitting(dm, years_fts, based_on=based_on)
    DM_industry["fts"][name] = {}
    for level in list(range(1, 4 + 1)):
        DM_industry["fts"][name][level] = dm.filter({"Years": years_fts})

    return


def make_fts_leveled(DM, name, years_fts, targets_l4, country="Switzerland"):
    """
    Level 1 = freeze at 2023 (BAU). Level 4 = linear ramp to targets_l4 at 2050.
    Levels 2/3 = default interpolation (1/3 and 2/3 of L1→L4 gap) — no binding
    Swiss federal policy sets per-category numerical targets for this lever.
    targets_l4: {cat1_label: value_at_2050}
    """
    dm_l1_full = DM["ots"][name].copy()
    dm_l1_full = linear_fitting(dm_l1_full, years_fts, based_on=[2023])
    dm_l1 = dm_l1_full.filter({"Years": years_fts})

    dm_l4_full = dm_l1_full.copy()
    _idx = dm_l4_full.idx
    for yr in years_fts[:-1]:
        dm_l4_full.array[_idx[country], _idx[yr], ...] = np.nan
    for cat, val in targets_l4.items():
        dm_l4_full.array[_idx[country], _idx[2050], :, _idx[cat]] = val
    dm_l4_full.fill_nans("Years")
    dm_l4 = dm_l4_full.filter({"Years": years_fts})

    dm_l2 = dm_l1.copy()
    dm_l2.array = dm_l1.array + (dm_l4.array - dm_l1.array) / 3
    dm_l3 = dm_l1.copy()
    dm_l3.array = dm_l1.array + (dm_l4.array - dm_l1.array) * 2 / 3

    DM["fts"][name] = {1: dm_l1, 2: dm_l2, 3: dm_l3, 4: dm_l4}


def make_fts_eol_waste_management_ch(DM_industry, years_fts, country="Switzerland"):
    """
    Level 1 = freeze at 2023.
    Level 4 = same technology targets as EU27 (universal technology limits).
    Level 2 = VerpV (Verpackungsverordnung, SR 814.600, adopted 24 June 2026,
              in force 1 January 2027) binding recycling targets for Layer 2:
                glass-pack ≥75%, aluminium-pack ≥75%, plastic-pack ≥55%.
              Default interpolation (1/3 of L1→L4 gap) for all other products —
              no binding Swiss numerical targets for vehicles, electronics, ships,
              or paper packaging.
    Level 3 = midpoint of L2/L4 for VerpV products; 2/3 of L1→L4 gap elsewhere.
    Source: https://www.admin.ch/de/newnsb/eE-NjVjEsGK1BJKzk1ITa
    """
    name = "eol-waste-management"
    layer1 = ["export", "littered", "waste-collected", "waste-uncollected"]
    layer2 = ["energy-recovery", "incineration", "landfill", "recycling", "reuse"]

    dm_l1_full = DM_industry["ots"][name].copy()
    dm_l1_full = linear_fitting(dm_l1_full, years_fts, based_on=[2023])
    dm_l1 = dm_l1_full.filter({"Years": years_fts})

    dm_l4_full = dm_l1_full.copy()
    idx = dm_l4_full.idx

    def _nan_cats(prod, cats, dms):
        for yr in years_fts[:-1]:
            for dm in dms:
                for c in cats:
                    if c in idx:
                        dm.array[idx[country], idx[yr], idx[prod], idx[c]] = np.nan

    def _set(dm, prod, cat, val):
        dm.array[idx[country], idx[2050], idx[prod], idx[cat]] = val

    # L4 targets: same as EU27 (technology limits are independent of country).
    _nan_cats("vehicles", layer1 + layer2, [dm_l4_full])
    _set(dm_l4_full, "vehicles", "export", 0.05)
    _set(dm_l4_full, "vehicles", "littered", 0.00)
    _set(dm_l4_full, "vehicles", "waste-collected", 0.95)
    _set(dm_l4_full, "vehicles", "waste-uncollected", 0.00)
    _set(dm_l4_full, "vehicles", "recycling", 0.90)
    _set(dm_l4_full, "vehicles", "reuse", 0.10)
    _set(dm_l4_full, "vehicles", "energy-recovery", 0.00)
    _set(dm_l4_full, "vehicles", "incineration", 0.00)
    _set(dm_l4_full, "vehicles", "landfill", 0.00)

    for p in ["domapp", "electronics"]:
        _nan_cats(p, layer1 + layer2, [dm_l4_full])
        _set(dm_l4_full, p, "export", 0.00)
        _set(dm_l4_full, p, "littered", 0.00)
        _set(dm_l4_full, p, "waste-collected", 0.98)
        _set(dm_l4_full, p, "waste-uncollected", 0.02)
        _set(dm_l4_full, p, "recycling", 0.92)
        _set(dm_l4_full, p, "reuse", 0.05)
        _set(dm_l4_full, p, "energy-recovery", 0.02)
        _set(dm_l4_full, p, "incineration", 0.00)
        _set(dm_l4_full, p, "landfill", 0.01)

    _nan_cats("aluminium-pack", layer2, [dm_l4_full])
    _set(dm_l4_full, "aluminium-pack", "recycling", 0.90)
    _set(dm_l4_full, "aluminium-pack", "energy-recovery", 0.05)
    _set(dm_l4_full, "aluminium-pack", "incineration", 0.00)
    _set(dm_l4_full, "aluminium-pack", "landfill", 0.05)
    _set(dm_l4_full, "aluminium-pack", "reuse", 0.00)

    _nan_cats("glass-pack", layer2, [dm_l4_full])
    _set(dm_l4_full, "glass-pack", "recycling", 0.95)
    _set(dm_l4_full, "glass-pack", "energy-recovery", 0.00)
    _set(dm_l4_full, "glass-pack", "incineration", 0.01)
    _set(dm_l4_full, "glass-pack", "landfill", 0.04)
    _set(dm_l4_full, "glass-pack", "reuse", 0.00)

    for p in ["paper-pack", "paper-print"]:
        _nan_cats(p, layer2, [dm_l4_full])
        _set(dm_l4_full, p, "recycling", 0.90)
        _set(dm_l4_full, p, "energy-recovery", 0.05)
        _set(dm_l4_full, p, "incineration", 0.00)
        _set(dm_l4_full, p, "landfill", 0.05)
        _set(dm_l4_full, p, "reuse", 0.00)

    _nan_cats("plastic-pack", layer2, [dm_l4_full])
    _set(dm_l4_full, "plastic-pack", "recycling", 0.65)
    _set(dm_l4_full, "plastic-pack", "energy-recovery", 0.25)
    _set(dm_l4_full, "plastic-pack", "incineration", 0.00)
    _set(dm_l4_full, "plastic-pack", "landfill", 0.10)
    _set(dm_l4_full, "plastic-pack", "reuse", 0.00)

    _nan_cats("ships", layer1 + layer2, [dm_l4_full])
    _set(dm_l4_full, "ships", "export", 0.05)
    _set(dm_l4_full, "ships", "littered", 0.00)
    _set(dm_l4_full, "ships", "waste-collected", 0.95)
    _set(dm_l4_full, "ships", "waste-uncollected", 0.00)
    _set(dm_l4_full, "ships", "recycling", 0.90)
    _set(dm_l4_full, "ships", "reuse", 0.08)
    _set(dm_l4_full, "ships", "energy-recovery", 0.01)
    _set(dm_l4_full, "ships", "incineration", 0.00)
    _set(dm_l4_full, "ships", "landfill", 0.01)

    for p in ["trains", "planes"]:
        _nan_cats(p, layer2, [dm_l4_full])
        _set(dm_l4_full, p, "recycling", 0.90)
        _set(dm_l4_full, p, "reuse", 0.08)
        _set(dm_l4_full, p, "energy-recovery", 0.01)
        _set(dm_l4_full, p, "incineration", 0.00)
        _set(dm_l4_full, p, "landfill", 0.01)

    dm_l4_full.fill_nans("Years")
    dm_l4 = dm_l4_full.filter({"Years": years_fts})

    # Default L2/L3: evenly interpolated (1/3 and 2/3 of L1→L4 gap).
    dm_l2 = dm_l1.copy()
    dm_l2.array = dm_l1.array + (dm_l4.array - dm_l1.array) / 3
    dm_l3 = dm_l1.copy()
    dm_l3.array = dm_l1.array + (dm_l4.array - dm_l1.array) * 2 / 3

    # Override L2 Layer 2 recycling for the 3 VerpV packaging products.
    # Landfill absorbs the difference. L3 recomputed as midpoint of adjusted L2 and L4.
    # Source: https://www.admin.ch/de/newnsb/eE-NjVjEsGK1BJKzk1ITa
    dm_l2_verpv_full = dm_l1_full.copy()
    for pack, l2_cats in [
        # glass-pack: recycling 0.75; energy-recovery 0 (glass incinerates poorly)
        (
            "glass-pack",
            {
                "recycling": 0.75,
                "energy-recovery": 0.00,
                "incineration": 0.01,
                "landfill": 0.24,
                "reuse": 0.00,
            },
        ),
        # aluminium-pack: recycling 0.75; small energy-recovery retained
        (
            "aluminium-pack",
            {
                "recycling": 0.75,
                "energy-recovery": 0.05,
                "incineration": 0.01,
                "landfill": 0.19,
                "reuse": 0.00,
            },
        ),
        # plastic-pack: recycling 0.55; significant energy-recovery as plastics burn well
        (
            "plastic-pack",
            {
                "recycling": 0.55,
                "energy-recovery": 0.30,
                "incineration": 0.01,
                "landfill": 0.14,
                "reuse": 0.00,
            },
        ),
    ]:
        for c, val in l2_cats.items():
            if c in idx:
                for yr in years_fts[:-1]:
                    dm_l2_verpv_full.array[idx[country], idx[yr], idx[pack], idx[c]] = (
                        np.nan
                    )
                dm_l2_verpv_full.array[idx[country], idx[2050], idx[pack], idx[c]] = val
    dm_l2_verpv_full.fill_nans("Years")
    dm_l2_verpv = dm_l2_verpv_full.filter({"Years": years_fts})

    for pack in ["glass-pack", "aluminium-pack", "plastic-pack"]:
        for c in layer2:
            if c in idx:
                dm_l2.array[:, :, idx[pack], idx[c]] = dm_l2_verpv.array[
                    :, :, idx[pack], idx[c]
                ]
                dm_l3.array[:, :, idx[pack], idx[c]] = (
                    dm_l2_verpv.array[:, :, idx[pack], idx[c]]
                    + dm_l4.array[:, :, idx[pack], idx[c]]
                ) / 2

    DM_industry["fts"][name] = {1: dm_l1, 2: dm_l2, 3: dm_l3, 4: dm_l4}


def run(DM_industry, DM_ammonia, country_list, years_ots, years_fts):
    # directory
    current_file_directory = os.path.dirname(os.path.abspath(__file__))

    DM_industry["fts"] = {}

    # product-net-import and material-net-import: flat across all levels (BAU).
    # Differentiating would require GTAP trade scenarios per product/material — not available.
    make_fts(DM_industry, "product-net-import", years_fts, based_on=[2023])
    make_fts(DM_industry, "material-net-import", years_fts, based_on=[2023])

    # paperpack: L4 = Material Economics (2018) −50% from 2018 baseline (deep circular economy).
    # No binding Swiss packaging demand-reduction law equivalent to EU PPWR → default
    # interpolation (L2 = L1+1/3*(L4−L1), L3 = L1+2/3*(L4−L1)).
    # Source: https://materialeconomics.com/publications/industrial-transformation-2050
    make_fts_leveled(
        DM_industry,
        "paperpack",
        years_fts,
        targets_l4={
            "aluminium-pack": 0.001850,  # 3.7 kg/cap × 0.50 / 1000
            "glass-pack": 0.001600,  # 3.2 kg/cap × 0.50 / 1000
            "paper-pack": 0.045200,  # 90.4 kg/cap × 0.50 / 1000
            "paper-print": 0.009700,  # 19.4 kg/cap × 0.50 / 1000
            "plastic-pack": 0.013450,  # 26.9 kg/cap × 0.50 / 1000
        },
    )

    # eol-waste-management: VerpV recycling targets for 3 packaging materials;
    # default interpolation for all other products.
    make_fts_eol_waste_management_ch(DM_industry, years_fts)

    # Load existing DM_industry (EU27 pickle) for tech-driven levers
    pickle_file = os.path.join(
        current_file_directory, "../../../../data/datamatrix/industry.pickle"
    )
    with open(pickle_file, "rb") as handle:
        DM_industry_current = pickle.load(handle)

    # Tech-driven levers: copy L1–L4 from EU27 (technology limits are independent
    # of country; default interpolation was used for EU27 L2 on all these levers).
    other_levers = [
        "material-switch",
        "material-efficiency",
        "technology-development",
        "cc",
        "technology-share",
        "energy-carrier-mix",
        "eol-material-recovery",
    ]
    for l in other_levers:
        DM_industry["fts"][l] = {}
        for level in list(range(1, 4 + 1)):
            if l == "technology-share":
                DM_industry["fts"][l][level] = make_ch_technology_share_fts(
                    DM_industry_current["fts"][l][level]
                )
            else:
                dm_temp = DM_industry_current["fts"][l][level].filter(
                    {"Country": ["EU27"]}
                )
                dm_temp.rename_col("EU27", "Switzerland", "Country")
                DM_industry["fts"][l][level] = dm_temp.copy()

    # Move base year 2023 -> 2025 (2025 = level 1 forecast, 2024 interpolated), as the
    # model pickle is on base year 2025 (EU27 levers copied above already are).
    # industry_ots/ammonia_ots caches stay on 2023.
    DM_industry = update_module(DM_industry)

    # save
    my_pickle_dump(DM_new=DM_industry, local_pickle_file=pickle_file)
    sort_pickle(pickle_file)

    # ammonia

    DM_ammonia["fts"] = {}

    # product net import
    make_fts(DM_ammonia, "product-net-import", years_fts, based_on=[2023])

    # material net import
    make_fts(DM_ammonia, "material-net-import", years_fts, based_on=[2023])

    # Load existing DM_ammonia
    pickle_file = os.path.join(
        current_file_directory, "../../../../data/datamatrix/ammonia.pickle"
    )
    with open(pickle_file, "rb") as handle:
        DM_ammonia_current = pickle.load(handle)

    # Tech-driven levers: copy L1–L4 from EU27
    other_levers = [
        "material-efficiency",
        "eol-material-recovery",
        "technology-development",
        "cc",
        "energy-carrier-mix",
    ]
    for l in other_levers:
        DM_ammonia["fts"][l] = {}
        for level in list(range(1, 4 + 1)):
            dm_temp = DM_ammonia_current["fts"][l][level].filter({"Country": ["EU27"]})
            dm_temp.rename_col("EU27", "Switzerland", "Country")
            DM_ammonia["fts"][l][level] = dm_temp.copy()

    # Move base year 2023 -> 2025, as for industry above.
    DM_ammonia = update_module(DM_ammonia)

    # save
    my_pickle_dump(DM_new=DM_ammonia, local_pickle_file=pickle_file)
    sort_pickle(pickle_file)

    return DM_industry, DM_ammonia


if __name__ == "__main__":
    # get country ots fts
    years_ots = create_years_list(1990, 2023, 1)
    years_fts = create_years_list(2025, 2050, 5)
    country_list = ["Switzerland"]

    # load pickle industry ots
    current_file_directory = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(
        current_file_directory, "../data/datamatrix/industry_ots.pickle"
    )
    if not os.path.exists(filepath):
        raise FileNotFoundError("You need to run ots_pickle_run() first")
    with open(filepath, "rb") as f:
        DM_industry = pickle.load(f)
    filepath = os.path.join(
        current_file_directory, "../data/datamatrix/ammonia_ots.pickle"
    )
    if not os.path.exists(filepath):
        raise FileNotFoundError("You need to run ots_pickle_run() first")
    with open(filepath, "rb") as f:
        DM_ammonia = pickle.load(f)

    run(DM_industry, DM_ammonia, country_list, years_ots, years_fts)

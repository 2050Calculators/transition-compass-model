"""
EU27 buildings FTS scenarios.

Parameters
----------
DM_buildings_ots : dict
    Output of processors.build_pickle.run_ots() with keys "ots", "fxa", "constant".
years_fts : list[int]

Returns
-------
DM_fts : dict
    {lever_name: {1..4: DataMatrix (FTS 2025-2050)}}
"""

import os
import pickle
import warnings

import numpy as np

from transition_compass_model.model.common.auxiliary_functions import linear_fitting

warnings.simplefilter("ignore")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CACHE_PATH = os.path.join(_THIS_DIR, "../data/datamatrix/buildings_fts_EU.pickle")


#################################################################
########################## MAIN RUN ############################
#################################################################


def run(DM_buildings_ots, years_fts):
    if os.path.exists(_CACHE_PATH):
        print("  (cached)")
        with open(_CACHE_PATH, "rb") as f:
            return pickle.load(f)

    ots = DM_buildings_ots["ots"]

    DM_fts = {
        "floor-intensity": {},
        "heatcool-behaviour": {},
        "building-renovation-rate": {
            "bld_building-mix": {},
            "bld_renovation-rate": {},
            "bld_renovation-redistribution": {},
            "bld_demolition-rate": {},
        },
        "services-floor-area": {},
        "heating-technology-fuel": {
            "bld_heating-technology": {},
            "bld_hot-water-technology": {},
        },
        "heating-efficiency": {},
    }

    ###############################################################
    # floor-intensity
    # L1 = BAU (OTS trend extrapolated linearly)
    # L4 = DLS: 30 m²/cap by 2050 for residential heated floor area.
    #   Countries already ≤ 30 m²/cap in 2023 keep BAU (L4 = L1).
    #   Source (30 m²/cap): Grubler et al. (2018) https://doi.org/10.1038/s41560-018-0172-6
    #                       Streeck et al. (2021) https://doi.org/10.1016/j.gloenvcha.2021.102287
    # L2 = default: L1 + 1/3 × (L4 − L1)
    # L3 = (L2 + L4) / 2
    # Only lfs_floor-intensity_space-cap varies; lfs_household-size and
    # bld_floor-intensity_nonres-cap are identical across all levels.
    ###############################################################
    _DLS_FLOOR_CAP = 30.0  # m²/cap
    _VAR_SPACE = "lfs_floor-intensity_space-cap"

    dm = ots["floor-intensity"].copy()
    # Use only 2022–2023 (post-COVID plateau slope ~0.26 m²/cap/yr) to avoid baking
    # in the 2013–2019 pre-COVID growth regime. The longer window gave slope ~0.34/yr
    # which produced a residential-new surge at 2024-2025 (230 → 258 → 293 Mm²/yr) in
    # the extended OTS demand-driven formula. The 2-year slope projects floor-intensity
    # from 42.0 m²/cap (2023) to ~49 m²/cap at 2050 — still above DLS target of 30,
    # consistent with the current post-COVID plateau.
    _recent_years = [2022, 2023]
    linear_fitting(dm, years_fts, based_on=_recent_years)
    dm_fts_l1 = dm.filter({"Years": years_fts})

    # 2023 OTS value per country (n_countries,)
    idx_ots = ots["floor-intensity"].idx
    val_2023 = ots["floor-intensity"].array[:, idx_ots[2023], idx_ots[_VAR_SPACE]]
    # DLS target: 30 for countries above 30, L1_2050 for countries already below
    idx_fts = dm_fts_l1.idx
    val_l4_2050 = np.where(
        val_2023 > _DLS_FLOOR_CAP,
        _DLS_FLOOR_CAP,
        dm_fts_l1.array[:, idx_fts[2050], idx_fts[_VAR_SPACE]],
    )
    # L4: linear path from L1_2025 to val_l4_2050
    val_l4_2025 = dm_fts_l1.array[:, idx_fts[2025], idx_fts[_VAR_SPACE]]
    dm_fts_l4 = dm_fts_l1.copy()
    for i_yr, yr in enumerate(years_fts):
        alpha = i_yr / (len(years_fts) - 1)
        dm_fts_l4.array[:, idx_fts[yr], idx_fts[_VAR_SPACE]] = (
            val_l4_2025 * (1 - alpha) + val_l4_2050 * alpha
        )

    # L2 = L1 + 1/3 × (L4 − L1) per year
    dm_fts_l2 = dm_fts_l1.copy()
    dm_fts_l2.array[:, :, idx_fts[_VAR_SPACE]] = dm_fts_l1.array[
        :, :, idx_fts[_VAR_SPACE]
    ] + (1 / 3) * (
        dm_fts_l4.array[:, :, idx_fts[_VAR_SPACE]]
        - dm_fts_l1.array[:, :, idx_fts[_VAR_SPACE]]
    )

    # L3 = (L2 + L4) / 2
    dm_fts_l3 = dm_fts_l1.copy()
    dm_fts_l3.array[:, :, idx_fts[_VAR_SPACE]] = (
        dm_fts_l2.array[:, :, idx_fts[_VAR_SPACE]]
        + dm_fts_l4.array[:, :, idx_fts[_VAR_SPACE]]
    ) / 2

    DM_fts["floor-intensity"] = {1: dm_fts_l1, 2: dm_fts_l2, 3: dm_fts_l3, 4: dm_fts_l4}

    ###############################################################
    # heatcool-behaviour — no differentiation across levels
    # The EU27 OTS sets bld_Tint-heating = 18°C, a modeling convention
    # matching the Eurostat HDD baseline (HDD = Σ(18 − T_outdoor) for
    # T_outdoor < 15°C). The HDD adjustment in the energy workflow is:
    #   HDD_adj = HDD_eurostat + N_15 × (Tint − 18)
    # so Tint = 18 → no extra correction; Tint > 18 → more demand.
    # The CH model differentiates this lever by reducing from observed
    # Swiss indoor temperatures (~20–21°C OTS) toward 19.5°C at L4.
    # For EU27 we lack per-country observed indoor temperature OTS data,
    # so there is no meaningful starting point above 18°C to reduce from.
    # Applying the CH reductions from 18°C gives sub-18°C targets whose
    # DLS minimum floors (19.5°C) would flip L4 above L1 — wrong direction.
    # Behavioral savings for EU27 are instead captured by bld_renovation-rate
    # (better insulation) and heating-technology-fuel (heat-pump switch).
    ###############################################################
    dm = ots["heatcool-behaviour"].copy()
    dm.add(np.nan, "Years", years_fts, dummy=True)
    dm.fill_nans("Years")
    dm_fts = dm.filter({"Years": years_fts})
    DM_fts["heatcool-behaviour"] = {lev: dm_fts for lev in range(1, 5)}

    ###############################################################
    # building-renovation-rate: bld_building-mix
    # No differentiation — structural mix of new construction has no policy lever.
    ###############################################################
    dm = ots["building-renovation-rate"]["bld_building-mix"].copy()
    dm.add(np.nan, "Years", years_fts, dummy=True)
    dm.fill_nans("Years")
    dm_fts = dm.filter({"Years": years_fts})
    DM_fts["building-renovation-rate"]["bld_building-mix"] = {
        lev: dm_fts for lev in range(1, 5)
    }

    ###############################################################
    # building-renovation-rate: bld_renovation-rate
    # L1 = BAU: flat at OTS (EEA 2012-2016 average rate)
    # L4 = 3%/yr by 2030, flat 2030-2050 (theoretical limit for rapid decarbonization)
    #   Source: BPIE (2011) https://bpie.eu/wp-content/uploads/2016/01/HR_EU_Building_fact_sheet_ENG_FINAL.pdf
    #           EC EPBD impact assessment (COM/2021/802) https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:52021PC0802
    # L2 = Renovation Wave (COM/2020/662): "at least double the annual energy renovation rate by 2030"
    #   https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:52020DC0662
    #   Target: 2×OTS_rate by 2030, then linear increase to 2.5×OTS by 2050; capped at L4.
    # L3 = (L2 + L4) / 2
    ###############################################################
    _REN_RATE_L4 = 0.03  # 3%/yr

    dm_rr_ots = ots["building-renovation-rate"]["bld_renovation-rate"]
    idx_rr_ots = dm_rr_ots.idx
    val_ots_rr = dm_rr_ots.array[
        :, idx_rr_ots[2023], ...
    ]  # (n_cntr, 1_var, n_bld_types)

    dm_rr_base = dm_rr_ots.copy()
    dm_rr_base.add(np.nan, "Years", years_fts, dummy=True)
    dm_rr_base.fill_nans("Years")
    dm_fts_rr_l1 = dm_rr_base.filter({"Years": years_fts})

    # L4: linear ramp from OTS to 3%/yr by 2030, then flat
    dm_fts_rr_l4 = dm_fts_rr_l1.copy()
    idx_rr_fts = dm_fts_rr_l4.idx
    for yr in years_fts:
        if yr <= 2030:
            alpha = (yr - years_fts[0]) / (2030 - years_fts[0])
            dm_fts_rr_l4.array[:, idx_rr_fts[yr], ...] = (
                val_ots_rr + (_REN_RATE_L4 - val_ots_rr) * alpha
            )
        else:
            dm_fts_rr_l4.array[:, idx_rr_fts[yr], ...] = _REN_RATE_L4

    # L2: 2×OTS by 2030, linearly to 2.5×OTS by 2050; capped at L4
    dm_fts_rr_l2 = dm_fts_rr_l1.copy()
    for yr in years_fts:
        if yr <= 2030:
            alpha = (yr - years_fts[0]) / (2030 - years_fts[0])
            l2_yr = val_ots_rr * (1 + alpha)
        else:
            alpha = (yr - 2030) / (years_fts[-1] - 2030)
            l2_yr = val_ots_rr * (2 + 0.5 * alpha)
        dm_fts_rr_l2.array[:, idx_rr_fts[yr], ...] = np.minimum(
            l2_yr, dm_fts_rr_l4.array[:, idx_rr_fts[yr], ...]
        )

    # L3 = (L2 + L4) / 2
    dm_fts_rr_l3 = dm_fts_rr_l1.copy()
    dm_fts_rr_l3.array = (dm_fts_rr_l2.array + dm_fts_rr_l4.array) / 2

    DM_fts["building-renovation-rate"]["bld_renovation-rate"] = {
        1: dm_fts_rr_l1,
        2: dm_fts_rr_l2,
        3: dm_fts_rr_l3,
        4: dm_fts_rr_l4,
    }

    ###############################################################
    # building-renovation-rate: bld_renovation-redistribution
    # No differentiation — OTS depth structure maintained; ambition captured by rate lever.
    ###############################################################
    dm = ots["building-renovation-rate"]["bld_renovation-redistribution"].copy()
    dm.add(np.nan, "Years", years_fts, dummy=True)
    dm.fill_nans("Years")
    dm_fts = dm.filter({"Years": years_fts})
    DM_fts["building-renovation-rate"]["bld_renovation-redistribution"] = {
        lev: dm_fts for lev in range(1, 5)
    }

    ###############################################################
    # building-renovation-rate: bld_demolition-rate (mean of 2012-2023)
    # No differentiation — no EU policy target on demolition rates.
    ###############################################################
    dm = ots["building-renovation-rate"]["bld_demolition-rate"].copy()
    idx = dm.idx
    years_mean = [yr for yr in range(2012, 2024) if yr in idx]
    idx_yrs = [idx[yr] for yr in years_mean]
    val_mean = np.mean(dm.array[:, idx_yrs, ...], axis=1)
    dm.add(np.nan, "Years", years_fts, dummy=True)
    for yr in years_fts:
        dm.array[:, idx[yr], ...] = val_mean
    dm_fts = dm.filter({"Years": years_fts})
    DM_fts["building-renovation-rate"]["bld_demolition-rate"] = {
        lev: dm_fts for lev in range(1, 5)
    }

    ###############################################################
    # services-floor-area
    # L1 = BAU: OTS linear trend (2012-2023)
    # L4 = freeze at 2023 level (DLS: no further growth in services floor area)
    #   Source: Grubler et al. (2018) https://doi.org/10.1038/s41560-018-0172-6
    #           Streeck et al. (2021) https://doi.org/10.1016/j.gloenvcha.2021.102287
    # L2 = L1 + 1/3 × (L4 − L1)
    # L3 = (L2 + L4) / 2
    ###############################################################
    dm = ots["services-floor-area"].copy()
    linear_fitting(dm, years_fts, based_on=list(range(2012, 2024)))
    dm_fts_l1 = dm.filter({"Years": years_fts})

    idx_sfa = dm_fts_l1.idx
    val_2023 = ots["services-floor-area"].array[
        :, ots["services-floor-area"].idx[2023], ...
    ]

    dm_fts_l4 = dm_fts_l1.copy()
    for yr in years_fts:
        dm_fts_l4.array[:, idx_sfa[yr], ...] = val_2023

    dm_fts_l2 = dm_fts_l1.copy()
    dm_fts_l2.array = dm_fts_l1.array + (1 / 3) * (dm_fts_l4.array - dm_fts_l1.array)

    dm_fts_l3 = dm_fts_l1.copy()
    dm_fts_l3.array = (dm_fts_l2.array + dm_fts_l4.array) / 2

    DM_fts["services-floor-area"] = {
        1: dm_fts_l1,
        2: dm_fts_l2,
        3: dm_fts_l3,
        4: dm_fts_l4,
    }

    ###############################################################
    # heating-technology-fuel: bld_heating-technology + bld_hot-water-technology
    # L1 = BAU: flat fill from 2023 OTS
    # L2 = EPBD 2024 (Dir 2024/1275/EU) Art. 15a: fossil (coal+gas+heating-oil) → 0
    #   by 2040; freed share redistributed proportionally to current non-fossil mix
    #   https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32024L1275
    # L4 = fossil → 0 by 2035 (faster); freed share all → heat-pump specifically
    #   Source: REPowerEU (COM/2022/230) 60M HP by 2030 as primary fossil replacement
    #   https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:52022DC0230
    # L3 = (L2+L4)/2 elementwise
    # Applied identically to both space-heating and hot-water sub-levers.
    ###############################################################
    _FOSSIL_TECHS = ["coal", "gas", "heating-oil"]
    _PHASEOUT_L4_YR = 2035
    _PHASEOUT_L2_YR = 2040

    def _make_tech_levels(dm_ots_sub, years_fts_inner):
        dm_base = dm_ots_sub.copy()
        dm_base.add(np.nan, "Years", years_fts_inner, dummy=True)
        dm_base.fill_nans("Years")
        dm_fts_l1 = dm_base.filter({"Years": years_fts_inner})

        idx = dm_fts_l1.idx
        techs = list(dm_fts_l1.col_labels.values())[-1]
        fossil_idx = np.array([idx[t] for t in _FOSSIL_TECHS])
        hp_idx = idx["heat-pump"]
        nonfossil_idx = np.array([idx[t] for t in techs if t not in _FOSSIL_TECHS])

        # 2025 starting values — shape (Country, [bld_type, eclass,] tech)
        val_2025 = dm_fts_l1.array[:, idx[2025], ...].copy()

        fossil_total_2025 = val_2025[..., fossil_idx].sum(axis=-1, keepdims=True)
        nonfossil_total_2025 = val_2025[..., nonfossil_idx].sum(axis=-1, keepdims=True)
        safe_denom = np.where(nonfossil_total_2025 > 0, nonfossil_total_2025, 1.0)
        nonfossil_prop_2025 = val_2025[..., nonfossil_idx] / safe_denom

        dm_fts_l4 = dm_fts_l1.copy()
        dm_fts_l2 = dm_fts_l1.copy()

        for yr in years_fts_inner:
            alpha_l4 = min(1.0, max(0.0, (yr - 2025) / (_PHASEOUT_L4_YR - 2025)))
            alpha_l2 = min(1.0, max(0.0, (yr - 2025) / (_PHASEOUT_L2_YR - 2025)))
            freed_l4 = fossil_total_2025 * alpha_l4
            freed_l2 = fossil_total_2025 * alpha_l2

            yr_l4 = val_2025.copy()
            yr_l4[..., fossil_idx] = val_2025[..., fossil_idx] * (1 - alpha_l4)
            yr_l4[..., hp_idx : hp_idx + 1] = (
                val_2025[..., hp_idx : hp_idx + 1] + freed_l4
            )
            dm_fts_l4.array[:, idx[yr], ...] = yr_l4

            yr_l2 = val_2025.copy()
            yr_l2[..., fossil_idx] = val_2025[..., fossil_idx] * (1 - alpha_l2)
            yr_l2[..., nonfossil_idx] = (
                val_2025[..., nonfossil_idx] + freed_l2 * nonfossil_prop_2025
            )
            # edge case: if a cell had zero non-fossil base, freed goes to heat-pump
            hp_fallback = np.where(nonfossil_total_2025 <= 0, freed_l2, 0.0)
            yr_l2[..., hp_idx : hp_idx + 1] += hp_fallback
            dm_fts_l2.array[:, idx[yr], ...] = yr_l2

        dm_fts_l3 = dm_fts_l1.copy()
        dm_fts_l3.array = (dm_fts_l2.array + dm_fts_l4.array) / 2
        return {1: dm_fts_l1, 2: dm_fts_l2, 3: dm_fts_l3, 4: dm_fts_l4}

    DM_fts["heating-technology-fuel"]["bld_heating-technology"] = _make_tech_levels(
        ots["heating-technology-fuel"]["bld_heating-technology"], years_fts
    )
    DM_fts["heating-technology-fuel"]["bld_hot-water-technology"] = _make_tech_levels(
        ots["heating-technology-fuel"]["bld_hot-water-technology"], years_fts
    )

    ###############################################################
    # heating-efficiency (OTS: Cat1=energy_class, Cat2=tech)
    # No differentiation across levels — all 4 identical (BAU linear trend).
    # Two independent reasons:
    # 1. No binding EU target for future efficiency trajectories 2025–2050.
    #    Ecodesign Reg 813/2013 sets minimum seasonal efficiency floors (ηs ≥ 86%
    #    for boilers, SCOP ≥ 2.5 for heat pumps) but these are already exceeded
    #    by the market and already baked into the OTS trend since 2015.
    #    The ongoing Ecodesign revision has not produced binding numeric targets.
    # 2. EU27 OTS comes from JRC-IDEES energy balances (modelled stock-average
    #    efficiency, not measured COP), so Swiss EP2050+ absolute COP targets
    #    (Abbildung 16, calibrated for Swiss climate) are not transferable.
    # Higher-ambition efficiency gains are captured indirectly by
    # bld_renovation-rate (lower temperature lift → higher effective COP) and
    # heating-technology-fuel (shift to newer, higher-COP heat-pump stock).
    ###############################################################
    dm = ots["heating-efficiency"].copy()
    dm.switch_categories_order()  # Cat1=tech, Cat2=energy_class
    dm_hp = dm.filter({"Categories1": ["heat-pump"]})
    dm.drop("Categories1", "heat-pump")
    linear_fitting(dm, years_fts, based_on=list(range(2015, 2023)))
    dm.array = np.minimum(dm.array, 0.98)
    linear_fitting(dm_hp, years_fts, based_on=list(range(2015, 2023)))
    dm.append(dm_hp, "Categories1")
    dm_fts = dm.filter({"Years": years_fts})
    dm_fts.switch_categories_order()  # back to Cat1=energy_class, Cat2=tech
    dm_fts.sort("Categories2")
    DM_fts["heating-efficiency"] = {lev: dm_fts.copy() for lev in range(1, 5)}

    ###############################################################
    # SAVE
    ###############################################################
    os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)
    with open(_CACHE_PATH, "wb") as f:
        pickle.dump(DM_fts, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Saved cache → {_CACHE_PATH}")
    return DM_fts


if __name__ == "__main__":
    import sys

    sys.path.insert(0, os.path.join(_THIS_DIR, ".."))
    import pickle as _pkl

    from params import years_fts

    _ots_path = os.path.join(_THIS_DIR, "../data/datamatrix/build_ots_EU.pickle")
    with open(_ots_path, "rb") as f:
        DM_buildings_ots = _pkl.load(f)
    DM_fts = run(DM_buildings_ots, years_fts)
    for k, v in DM_fts.items():
        if isinstance(v, dict) and 1 in v:
            print(f"  {k}: {list(v[1].col_labels.keys())}")
        elif isinstance(v, dict):
            for k2, v2 in v.items():
                if isinstance(v2, dict) and 1 in v2:
                    print(f"  {k}/{k2}: {list(v2[1].col_labels.keys())}")

# ======================  IMPORT PACKAGES & DATA  ========================================================

import numpy as np

from transition_compass_model._database.pre_processing.transport.Switzerland.scenarios.scenario_helpers import (
    line_from_baseyear,
)


def compute_prop_tech_EV_2023(dm_new_tech_share_ots):
    idx = dm_new_tech_share_ots.idx
    denominator_EV_PHEV = (
        dm_new_tech_share_ots.array[
            idx["Vaud"],
            idx[2023],
            idx["tra_passenger_technology-share_new"],
            idx["LDV"],
            idx["BEV"],
        ]
        + dm_new_tech_share_ots.array[
            idx["Vaud"],
            idx[2023],
            idx["tra_passenger_technology-share_new"],
            idx["LDV"],
            idx["PHEV-gasoline"],
        ]
        + dm_new_tech_share_ots.array[
            idx["Vaud"],
            idx[2023],
            idx["tra_passenger_technology-share_new"],
            idx["LDV"],
            idx["PHEV-diesel"],
        ]
    )

    prop_tech_EV_2023 = {}
    # on fait les calculs suivants pour garder les proportions entre les différentes motorisations
    for tech in ["BEV", "PHEV-diesel", "PHEV-gasoline"]:
        prop_tech_EV_2023[tech] = prop_BEV_EV_2023 = (
            dm_new_tech_share_ots.array[
                idx["Vaud"],
                idx[2023],
                idx["tra_passenger_technology-share_new"],
                idx["LDV"],
                idx[tech],
            ]
            / denominator_EV_PHEV
        )

    prop_gasoline_ICE_2023 = dm_new_tech_share_ots.array[
        idx["Vaud"],
        idx[2023],
        idx["tra_passenger_technology-share_new"],
        idx["LDV"],
        idx["ICE-gasoline"],
    ] / (
        dm_new_tech_share_ots.array[
            idx["Vaud"],
            idx[2023],
            idx["tra_passenger_technology-share_new"],
            idx["LDV"],
            idx["ICE-gasoline"],
        ]
        + dm_new_tech_share_ots.array[
            idx["Vaud"],
            idx[2023],
            idx["tra_passenger_technology-share_new"],
            idx["LDV"],
            idx["ICE-diesel"],
        ]
    )
    prop_diesel_ICE_2023 = 1 - prop_gasoline_ICE_2023
    return prop_tech_EV_2023, prop_diesel_ICE_2023, prop_gasoline_ICE_2023


def compute_tech_share_for_buses(dm_new_tech_share_3, dm_new_tech_share_ots):
    """Vaud new buses in 2050: 80% electric (BEV + CEV), 20% diesel.

    The 80% is split between BEV (battery) and CEV (trolleybus) with their ratio in
    the base year (last ots year). Other technologies go to 0 in 2050. Years in
    between are a straight line from the base year, so the shares still add up to 1.
    """
    dm_new_tech_share_3 = dm_new_tech_share_3.copy()
    idx = dm_new_tech_share_3.idx
    idx_ots = dm_new_tech_share_ots.idx
    base_year = dm_new_tech_share_ots.col_labels["Years"][-1]
    techs = dm_new_tech_share_3.col_labels["Categories2"]

    def base_value(t):
        return dm_new_tech_share_ots.array[
            idx_ots["Vaud"], idx_ots[base_year], :, idx_ots["bus"], idx_ots[t]
        ]

    bev = np.nan_to_num(base_value("BEV"))
    cev = np.nan_to_num(base_value("CEV"))
    elec = bev + cev
    share_bev = np.where(elec > 0, bev / np.where(elec > 0, elec, 1), 1.0)

    idx_techs = [idx[t] for t in techs]
    dm_new_tech_share_3.array[idx["Vaud"], :, :, idx["bus"], :] = np.nan
    target = {t: 0.0 for t in techs}
    for t in techs:
        # keep technologies that are NaN for buses (not used) at NaN
        if np.isnan(base_value(t)).all():
            target[t] = np.nan
    target["BEV"] = 0.8 * share_bev
    target["CEV"] = 0.8 * (1 - share_bev)
    target["ICE-diesel"] = 0.2
    for t, i in zip(techs, idx_techs, strict=True):
        dm_new_tech_share_3.array[idx["Vaud"], idx[2050], :, idx["bus"], i] = target[t]

    dm_new_tech_share_3 = line_from_baseyear(
        dm_new_tech_share_3, dm_new_tech_share_ots, countries=["Vaud"]
    )
    return dm_new_tech_share_3

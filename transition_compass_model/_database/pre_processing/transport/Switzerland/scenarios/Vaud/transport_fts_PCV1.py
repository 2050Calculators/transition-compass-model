# ======================  IMPORT PACKAGES & DATA  ========================================================
import os
import pickle

import numpy as np
import scenarios.helpers_PCV2 as wkf

from transition_compass_model._database.pre_processing.transport.Switzerland.scenarios.scenario_helpers import (
    line_from_baseyear,
)
from transition_compass_model.model.common.auxiliary_functions import (
    linear_fitting,
    my_pickle_dump,
    sort_pickle,
)

cat_dict = {
    "TIM": ["LDV", "2W"],
    "TP": ["rail", "metrotram", "bus"],
    "MA": ["walk", "bike"],
}


def run(DM_transport, country_list, years_ots, years_fts):
    # TODO : reorganize to only have PCV1 things here and keep and move other things either to PCV2 or DLS py file.

    DM_fts = {"fts": dict()}

    # ======================  MODAL_SHARE  ========================================================
    dm_modal_share_ots = DM_transport["ots"]["passenger_modal-share"].copy()

    # Scénario 2, 3 and 4 respectively: PCV1, PCV2,  DLS
    # Every line starts from the base-year value (last ots year) and goes straight to
    # the PCV targets: TP modes in 2030, bike in 2035, all modes in 2050.

    # Calcul coefficient 2050 selon OTS. On prend les parts modales de 2050,
    # mais on garde les proportions de 2023 entre les différents modes dans TP, MA et TIM
    # (Source: vision 2050)
    # 3.3% velo et 5% marche
    obj_PCV2_2050 = {"TIM": 0.53, "TP": 0.38, "MA": 0.09}

    dm_modal_share_2 = DM_transport["fts"]["passenger_modal-share"][2].copy()
    idx_fts = dm_modal_share_2.idx
    i_vd = idx_fts["Vaud"]
    i_var = idx_fts["tra_passenger_modal-share"]
    dm_modal_share_2.array[i_vd, ...] = np.nan

    # 2050: CITEC values, split within each group as in 2023
    for key, cat in cat_dict.items():
        dm_modal_ots_cat = dm_modal_share_ots.filter({"Categories1": cat})
        dm_modal_ots_cat.normalise(dim="Categories1", inplace=True, keep_original=False)
        idx_cat = dm_modal_ots_cat.idx
        for mode in cat:
            dm_modal_share_2.array[i_vd, idx_fts[2050], i_var, idx_fts[mode]] = (
                obj_PCV2_2050[key]
                * dm_modal_ots_cat.array[
                    idx_cat["Vaud"], idx_cat[2023], i_var, idx_cat[mode]
                ]
            )
    values_2050 = {"walk": 0.05, "bike": 0.04}
    for key, values in values_2050.items():
        dm_modal_share_2.array[i_vd, idx_fts[2050], i_var, idx_fts[key]] = values
    dm_modal_share_2 = line_from_baseyear(
        dm_modal_share_2, dm_modal_share_ots, countries=["Vaud"]
    )

    # Get respective share of public transport in 2023 to keep the same proportion in 2030
    share_TP = dm_modal_share_ots.filter({"Categories1": ["rail", "metrotram", "bus"]})
    share_TP.normalise(dim="Categories1", inplace=True, keep_original=False)
    idx_TP = share_TP.idx

    # Calculate the values for PCV2 in 2030 based on the 2023 proportions
    values_pcv2_2030 = {
        "rail": 0.3
        * share_TP.array[idx_TP["Vaud"], idx_TP[2023], :, idx_TP["rail"]][0],
        "metrotram": 0.3
        * share_TP.array[idx_TP["Vaud"], idx_TP[2023], :, idx_TP["metrotram"]][0],
        "bus": 0.3 * share_TP.array[idx_TP["Vaud"], idx_TP[2023], :, idx_TP["bus"]][0],
    }  # Source: PCV
    values_pcv2_2035 = {"bike": 0.04}

    # 2030: TP targets, the other modes scaled so that the shares sum to 1
    for key, values in values_pcv2_2030.items():
        dm_modal_share_2.array[i_vd, idx_fts[2030], i_var, idx_fts[key]] = values
    dm_modal_share_2.normalise_non_fixed_values(cat_dict["TP"], idx_fts[2030])

    # 2035-2045: straight line between 2030 and 2050
    dm_modal_share_2.array[i_vd, idx_fts[2035] : idx_fts[2050], i_var, :] = np.nan
    dm_modal_share_2 = line_from_baseyear(
        dm_modal_share_2, dm_modal_share_ots, countries=["Vaud"]
    )

    # 2035: bike target, the other modes scaled so that the shares sum to 1
    for key, values in values_pcv2_2035.items():
        dm_modal_share_2.array[i_vd, idx_fts[2035], i_var, idx_fts[key]] = values
    dm_modal_share_2.normalise_non_fixed_values(["bike"], idx_fts[2035])

    # 2040, 2045: straight line between 2035 and 2050
    dm_modal_share_2.array[i_vd, idx_fts[2040] : idx_fts[2050], i_var, :] = np.nan
    dm_modal_share_2 = line_from_baseyear(
        dm_modal_share_2, dm_modal_share_ots, countries=["Vaud"]
    )
    dm_modal_share_2.normalise(dim="Categories1", inplace=True)

    DM_fts["fts"]["passenger_modal-share"] = {
        1: DM_transport["fts"]["passenger_modal-share"][1],
        2: dm_modal_share_2,
        3: dm_modal_share_2,
        4: dm_modal_share_2,
    }

    # ======================  OCCUPANCY  ========================================================
    dm_occupancy_2 = DM_transport["fts"]["passenger_occupancy"][2]

    dm_occupancy_ots = DM_transport["ots"]["passenger_occupancy"]

    # Scénario PCV: 1.9 people per car in 2030, straight line from the base year and
    # flat after. The other modes stay at their base-year value.
    idx = dm_occupancy_2.idx
    dm_occupancy_2.array[idx["Vaud"], :, idx["tra_passenger_occupancy"], :] = np.nan
    dm_occupancy_2.array[
        idx["Vaud"], idx[2030], idx["tra_passenger_occupancy"], idx["LDV"]
    ] = 1.9
    dm_occupancy_2 = line_from_baseyear(
        dm_occupancy_2, dm_occupancy_ots, countries=["Vaud"]
    )

    DM_fts["fts"]["passenger_occupancy"] = {2: dm_occupancy_2}
    for i in [1, 3, 4]:
        DM_fts["fts"]["passenger_occupancy"][i] = DM_transport["fts"][
            "passenger_occupancy"
        ][i].copy()
    # ======================  NEW FUEL EFF  ========================================================

    dm_new_eff_2 = DM_transport["fts"]["passenger_veh-efficiency_new"][2].copy()

    dm_new_eff_ots = DM_transport["ots"]["passenger_veh-efficiency_new"].copy()

    # PCV: on prend les hypothèses d'amélioration ci dessous (source: canton de Vaud).
    reduction_2050_thermique = 1 - 0.39
    reduction_2050_electrique = 1 - 0.13
    reduction_2050_PHEV = (
        0.5 * reduction_2050_electrique + 0.5 * reduction_2050_thermique
    )
    reduction_map = {
        "BEV": reduction_2050_electrique,
        "ICE-diesel": reduction_2050_thermique,
        "ICE-gasoline": reduction_2050_thermique,
        "PHEV-diesel": reduction_2050_PHEV,
        "PHEV-gasoline": reduction_2050_PHEV,
    }

    idx = dm_new_eff_2.idx
    idx0 = dm_new_eff_ots.idx
    for cat, reduction_2050 in reduction_map.items():
        dm_new_eff_2.array[
            idx["Vaud"],
            idx[2050],
            idx["tra_passenger_veh-efficiency_new"],
            idx["LDV"],
            idx[cat],
        ] = (
            dm_new_eff_ots.array[
                idx0["Vaud"],
                idx0[2023],
                idx0["tra_passenger_veh-efficiency_new"],
                idx0["LDV"],
                idx0[cat],
            ]
            * reduction_2050
        )
        dm_new_eff_2.array[
            idx["Vaud"],
            : idx[2050],
            idx["tra_passenger_veh-efficiency_new"],
            idx["LDV"],
            idx[cat],
        ] = np.nan

    # Straight line from the base year to the 2050 target
    dm_new_eff_2 = line_from_baseyear(dm_new_eff_2, dm_new_eff_ots, countries=["Vaud"])

    DM_fts["fts"]["passenger_veh-efficiency_new"] = DM_transport["fts"][
        "passenger_veh-efficiency_new"
    ]
    DM_transport["fts"]["passenger_veh-efficiency_new"][2] = dm_new_eff_2

    # ======================  NEW SALES VEHICLES  ========================================================

    dm_new_tech_share_1 = DM_transport["fts"]["passenger_technology-share_new"][1]
    dm_new_tech_share_1 = wkf.compute_tech_share_for_buses(
        dm_new_tech_share_1, DM_transport["ots"]["passenger_technology-share_new"]
    )
    # dm_new

    DM_transport["fts"]["passenger_technology-share_new"][
        1
    ].array = dm_new_tech_share_1.array
    #

    dm_new_tech_share_2 = dm_new_tech_share_1.copy()
    dm_new_tech_share_4 = DM_transport["fts"]["passenger_technology-share_new"][
        4
    ].copy()
    dm_new_tech_share_ots = DM_transport["ots"]["passenger_technology-share_new"].copy()

    # PCV: ci dessous les valeurs fixées par le PCV pour 2035.
    prop_EV_PHEV_2035_PCV = 0.65
    prop_FCEV_2035_PCV = 0.00
    prop_ICE_2035_PCV = 0.35

    array_PCV_new_tech_share = dm_new_tech_share_2.array

    idx = dm_new_tech_share_2.idx
    dm_new_tech_share_2.array[
        idx["Vaud"], :, idx["tra_passenger_technology-share_new"], :
    ] = np.nan
    prop_tech_EV_2023, prop_diesel_ICE_2023, prop_gasoline_ICE_2023 = (
        wkf.compute_prop_tech_EV_2023(dm_new_tech_share_ots)
    )
    # On trouve les proportions de motorisation pour 2035.
    prop_BEV_2035_PCV = prop_EV_PHEV_2035_PCV * prop_tech_EV_2023["BEV"]
    prop_PHEV_diesel_2035_PCV = prop_EV_PHEV_2035_PCV * prop_tech_EV_2023["PHEV-diesel"]
    prop_PHEV_gasoline_2035_PCV = (
        prop_EV_PHEV_2035_PCV * prop_tech_EV_2023["PHEV-gasoline"]
    )
    prop_diesel_ICE_2035_PCV = prop_ICE_2035_PCV * prop_diesel_ICE_2023
    prop_gasoline_ICE_2035_PCV = prop_ICE_2035_PCV * prop_gasoline_ICE_2023

    values_2035_new_tech_share = {
        "BEV": prop_BEV_2035_PCV,
        "ICE-diesel": prop_diesel_ICE_2035_PCV,
        "ICE-gasoline": prop_gasoline_ICE_2035_PCV,
        "PHEV-diesel": prop_PHEV_diesel_2035_PCV,
        "PHEV-gasoline": prop_PHEV_gasoline_2035_PCV,
    }
    for key, values in values_2035_new_tech_share.items():
        dm_new_tech_share_2.array[
            idx["Vaud"],
            idx[2035],
            idx["tra_passenger_technology-share_new"],
            idx["LDV"],
            idx[key],
        ] = values

    dm_new_tech_share_trend_PCV = dm_new_tech_share_ots.copy()
    dm_new_tech_share_trend_PCV.append(dm_new_tech_share_2, dim="Years")
    linear_fitting(
        dm_new_tech_share_trend_PCV, dm_new_tech_share_trend_PCV.col_labels["Years"]
    )
    idx = dm_new_tech_share_trend_PCV.idx
    dm_new_tech_share_trend_PCV.array[
        idx["Vaud"], idx[2035] + 1 :, idx["tra_passenger_technology-share_new"], :
    ] = np.nan
    linear_fitting(
        dm_new_tech_share_trend_PCV,
        dm_new_tech_share_trend_PCV.col_labels["Years"],
        based_on=dm_new_tech_share_2.col_labels["Years"],
        min_tb=0,
    )

    # LDV technologies with a 2035 target: straight line from the base year to 2035,
    # same slope after 2035 (not below 0)
    base_year = dm_new_tech_share_ots.col_labels["Years"][-1]
    idx = dm_new_tech_share_trend_PCV.idx
    years_all = np.array(dm_new_tech_share_trend_PCV.col_labels["Years"], dtype=float)
    after_base = years_all > base_year
    for key, value_2035 in values_2035_new_tech_share.items():
        sl = (
            idx["Vaud"],
            slice(None),
            idx["tra_passenger_technology-share_new"],
            idx["LDV"],
            idx[key],
        )
        value_base = dm_new_tech_share_trend_PCV.array[sl][idx[base_year]]
        slope = (value_2035 - value_base) / (2035 - base_year)
        line = value_base + slope * (years_all - base_year)
        series = dm_new_tech_share_trend_PCV.array[sl]
        series[after_base] = np.maximum(line[after_base], 0)
        dm_new_tech_share_trend_PCV.array[sl] = series

    dm_new_tech_share_trend_PCV.normalise(dim="Categories2", inplace=True)
    dm_new_tech_share_2_PVC = dm_new_tech_share_trend_PCV.filter(
        {"Years": dm_new_tech_share_2.col_labels["Years"]}
    )
    # DM_fts["fts"]["passenger_technology-share_new"][2] = { 2: dm_new_tech_share_2_PVC}

    # Scénario DLS 4:
    values_2030_new_tech_share_4 = {
        "BEV": 1,
        "ICE-diesel": 0,
        "ICE-gasoline": 0,
        "PHEV-diesel": 0,
        "PHEV-gasoline": 0,
    }
    # From 2030 (first fts year): new cars all BEV, new buses all CEV
    idx = dm_new_tech_share_4.idx
    dm_new_tech_share_4.array[
        idx["Vaud"],
        :,
        idx["tra_passenger_technology-share_new"],
        [idx["LDV"], idx["bus"]],
        :,
    ] = np.nan
    for key, values in values_2030_new_tech_share_4.items():
        dm_new_tech_share_4.array[
            idx["Vaud"],
            idx[2030] :,
            idx["tra_passenger_technology-share_new"],
            [idx["LDV"]],
            idx[key],
        ] = values

    dm_new_tech_share_4.array[
        idx["Vaud"],
        idx[2030] :,
        idx["tra_passenger_technology-share_new"],
        [idx["bus"]],
        idx["CEV"],
    ] = 1
    dm_new_tech_share_trend_4 = dm_new_tech_share_ots.copy()

    dm_new_tech_share_trend_4.append(dm_new_tech_share_4, dim="Years")
    # linear_fitting(
    #     dm_new_tech_share_trend_4, dm_new_tech_share_trend_4.col_labels["Years"]
    # )

    # dm_new_tech_share_trend_4.array = np.maximum(dm_new_tech_share_trend_4.array, 0)
    dm_new_tech_share_trend_4.normalise("Categories2", inplace=True)
    dm_new_tech_share_trend_4_fts = dm_new_tech_share_trend_4.filter(
        {"Years": dm_new_tech_share_4.col_labels["Years"]}
    )
    DM_fts["fts"]["passenger_technology-share_new"] = {
        1: DM_transport["fts"]["passenger_technology-share_new"][1],
        2: DM_transport["fts"]["passenger_technology-share_new"][
            2
        ],  # Extropolation sur les années récentes donne une pente plus grande que ce que simon a calculé pour le PCV juste échange pour l'instant.
        3: DM_transport["fts"]["passenger_technology-share_new"][2],
        4: dm_new_tech_share_trend_4_fts,
    }

    # ======================  DEMANDE  ========================================================

    dm_pkm_ots = DM_transport["ots"]["pkm"]
    idx = dm_pkm_ots.idx
    base_year = dm_pkm_ots.col_labels["Years"][-1]
    demande_transport_2019 = dm_pkm_ots.array[idx["Vaud"], idx[2019], 0]
    demande_transport_base = dm_pkm_ots.array[idx["Vaud"], idx[base_year], 0]

    # Level 1, Vaud: back to the 2019 (pre-COVID) demand by 2030, flat after. If the
    # base-year demand is already higher than 2019, it is kept instead.
    # Other countries: flat at their base-year demand.
    dm_pkm_1 = DM_transport["fts"]["pkm"][1].copy()
    idx_fts = dm_pkm_1.idx
    dm_pkm_1.array[idx_fts["Vaud"], ...] = np.nan
    dm_pkm_1.array[idx_fts["Vaud"], idx_fts[2030], 0] = max(
        demande_transport_2019, demande_transport_base
    )
    dm_pkm_1 = line_from_baseyear(dm_pkm_1, dm_pkm_ots)

    # Level 2: flat at the base-year demand
    dm_pkm_2 = DM_transport["fts"]["pkm"][2].copy()
    dm_pkm_2.array[idx_fts["Vaud"], :, 0] = demande_transport_base

    # SCENARIO STAT VAUD
    dm_pkm_3 = DM_transport["fts"]["pkm"][3].copy()
    # Téléchargement de la population dans le futur
    current_file_directory = os.path.dirname(os.path.abspath(__file__))
    lfs_interface_data_file = os.path.join(
        current_file_directory,
        "../../../../../data/interface/lifestyles_to_transport.pickle",
    )
    with open(lfs_interface_data_file, "rb") as handle:
        DM_lfs = pickle.load(handle)
        dm_pop = DM_lfs["pop"]
    idx_pop = dm_pop.idx
    # Level 3: 10.4 bn pkm in 2050, straight line from the base year
    dm_pkm_3.array[idx_fts["Vaud"], :, 0] = np.nan
    dm_pkm_3.array[idx_fts["Vaud"], idx_fts[2050], 0] = (
        10.4 * 10**9 / dm_pop.array[idx_pop["Vaud"], idx_pop[2050], 0]
    )
    dm_pkm_3 = line_from_baseyear(dm_pkm_3, dm_pkm_ots, countries=["Vaud"])

    DM_fts["fts"]["pkm"] = {1: dm_pkm_1, 2: dm_pkm_2, 3: dm_pkm_3, 4: dm_pkm_3}

    # ======================  EXPORTS FINAUX   ===========================
    # Load existing DM_transport
    this_dir = os.path.dirname(os.path.abspath(__file__))
    pickle_file = os.path.join(
        this_dir, "../../../../../data/datamatrix/transport.pickle"
    )

    my_pickle_dump(DM_new=DM_fts, local_pickle_file=pickle_file)
    sort_pickle(pickle_file)

    DM_transport["fts"].update(DM_fts["fts"])

    return DM_transport


if __name__ == "__main__":
    this_dir = os.path.dirname(os.path.abspath(__file__))
    file = os.path.join(
        this_dir, "../../../../../data/datamatrix/transport_wo_aviation.pickle"
    )

    with open(file, "rb") as handle:
        DM_transport = pickle.load(handle)

    DM_transport = run(DM_transport)

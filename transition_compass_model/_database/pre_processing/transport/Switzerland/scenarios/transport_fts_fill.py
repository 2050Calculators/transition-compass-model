import os

import numpy as np

from transition_compass_model._database.pre_processing.transport.Switzerland.scenarios.scenario_helpers import (
    line_from_baseyear,
)
from transition_compass_model.model.common.auxiliary_functions import (
    midpoint,
    my_pickle_dump,
    sort_pickle,
)
from transition_compass_model.model.common.data_matrix_class import DataMatrix


def get_lev_data(
    DM_transport, lev_name="passenger_modal-share", lev_number=3
) -> tuple[DataMatrix, list, DataMatrix, list]:
    dm_ots = DM_transport["ots"][lev_name].copy()
    idx_ots = dm_ots.idx

    dm_fts_3 = DM_transport["fts"][lev_name][lev_number].copy()
    idx_fts = dm_fts_3.idx
    return dm_ots, idx_ots, dm_fts_3, idx_fts


def interpolate_between_2_levers(DM_transport, lever_name, lev_list=[2, 4]):
    dic_dm_freight_fts = {}
    for lev_number in lev_list:
        _, _, dic_dm_freight_fts[lev_number], _ = get_lev_data(
            DM_transport, lever_name, lev_number=lev_number
        )
    DM_transport["fts"][lever_name][2] = midpoint(
        dic_dm_freight_fts[lev_list[0]], dic_dm_freight_fts[lev_list[1]], 0.5
    )

    return DM_transport


def interpolate_between_1_4_filtered(
    DM_transport, lever_name, country_to_filters: list
):
    """When values is not defined for every countries we need to interpolate only on some countries.
    This function will take the values for lever 1 and 4 and interpolate for lever 2 and 3 only for the country_to_filter.
    The other countries will keep their original values.
    """
    dic_dm_freight_fts = {}
    for lev_number in [1, 4]:
        _, _, dic_dm_freight_fts[lev_number], _ = get_lev_data(
            DM_transport, lever_name, lev_number=lev_number
        )
        dic_dm_freight_fts[lev_number] = dic_dm_freight_fts[lev_number].filter(
            {"Country": country_to_filters}
        )

    dm_transport_lev_2 = midpoint(dic_dm_freight_fts[1], dic_dm_freight_fts[4], 0.25)

    dm_transport_lev_3 = midpoint(dic_dm_freight_fts[1], dic_dm_freight_fts[4], 0.75)
    # Index with the full matrix: the midpoint matrices hold only country_to_filter, so
    # their own index is always 0 and would point to the first country of the full matrix
    idx_transport_lev_2 = DM_transport["fts"][lever_name][2].idx
    idx_transport_lev_3 = DM_transport["fts"][lever_name][3].idx

    idx_countries = [idx_transport_lev_2[c] for c in country_to_filters]

    DM_transport["fts"][lever_name][2].array[idx_countries, ...] = (
        dm_transport_lev_2.array
    )
    DM_transport["fts"][lever_name][3].array[idx_countries, ...] = (
        dm_transport_lev_3.array
    )

    return DM_transport


def interpolate_between_1_4(DM_transport, lever_name):
    dic_dm_freight_fts = {}
    for lev_number in [1, 4]:
        _, _, dic_dm_freight_fts[lev_number], _ = get_lev_data(
            DM_transport, lever_name, lev_number=lev_number
        )
    DM_transport["fts"][lever_name][2] = midpoint(
        dic_dm_freight_fts[1], dic_dm_freight_fts[4], 0.25
    )
    DM_transport["fts"][lever_name][3] = midpoint(
        dic_dm_freight_fts[1], dic_dm_freight_fts[4], 0.75
    )

    return DM_transport


def comput_prop_in_cat(dm_ots, list_cat):
    share_road_TP = dm_ots.filter({"Categories1": list_cat})
    share_road_TP.normalise(dim="Categories1", inplace=True, keep_original=False)
    idx_road_TP = share_road_TP.idx
    return share_road_TP, idx_road_TP


def implement_modal_share_fts(DM_transport):
    #### MODAL SHARE ####
    dm_ots_modal, idx_ots_modal, dm_fts_3_modal, idx_fts = get_lev_data(
        DM_transport, lev_name="passenger_modal-share"
    )

    dm_fts_3_modal

    # Get the proportions of metrotram and bus in 2023 to keep the same proportion in 2050
    share_road_TP, idx_road_TP = comput_prop_in_cat(dm_ots_modal, ["metrotram", "bus"])
    # Same for TIM
    share_road_TIM, idx_road_TIM = comput_prop_in_cat(dm_ots_modal, ["LDV", "2W"])

    # Replace all value by nan for overwriting with interpolated values later
    # (straight line from the base year to 2050)
    dm_fts_3_modal.array[:, :-1, :, :] = np.nan

    # INput values for 2050
    values_2050 = {
        "rail": 0.32,
        "metrotram": (
            0.09
            * share_road_TP.array[:, idx_road_TP[2023], :, idx_road_TP["metrotram"]]
        ).flatten(),
        "bus": (
            0.09 * share_road_TP.array[:, idx_road_TP[2023], :, idx_road_TP["bus"]]
        ).flatten(),
        "walk": 0.11,
        "bike": 0.09,
    }

    TIM_ratio = 1 - sum(values_2050.values())

    values_2050["LDV"] = (
        TIM_ratio
        * share_road_TIM.array[
            :,
            idx_road_TIM[2023],
            idx_road_TIM["tra_passenger_modal-share"],
            idx_road_TIM["LDV"],
        ]
    )
    values_2050["2W"] = (
        TIM_ratio
        * share_road_TIM.array[
            :,
            idx_road_TIM[2023],
            idx_road_TIM["tra_passenger_modal-share"],
            idx_road_TIM["2W"],
        ]
    )

    for key, value in values_2050.items():
        dm_fts_3_modal.array[
            :,
            idx_fts[2050],
            idx_fts["tra_passenger_modal-share"],
            idx_fts[key],
        ] = value

    dm_fts_3_modal = line_from_baseyear(dm_fts_3_modal, dm_ots_modal)
    dm_fts_3_modal.normalise(dim="Categories1", inplace=True)
    DM_transport["fts"]["passenger_modal-share"][3] = dm_fts_3_modal

    # No lever 2  implemented for switzerland so we use midpoint
    dm_fts_switzerland_2 = midpoint(
        DM_transport["fts"]["passenger_modal-share"][1].filter(
            {"Country": ["Switzerland"]}
        ),
        dm_fts_3_modal.filter({"Country": ["Switzerland"]}),
        0.5,
    )
    # Index with the full matrix (the midpoint matrix holds only Switzerland)
    idx_fts_switzerland_2 = DM_transport["fts"]["passenger_modal-share"][2].idx
    DM_transport["fts"]["passenger_modal-share"][2].array[
        idx_fts_switzerland_2["Switzerland"], ...
    ] = dm_fts_switzerland_2.array

    return DM_transport


def tech_share_fts(DM_transport):
    dm_tech_ots, idx_ots_tech, dm_tech_fts, idx_fts_tech = get_lev_data(
        DM_transport, lev_name="passenger_technology-share_new"
    )

    # Objective of 0 diesel bus in 2050, straight line from the base year
    dm_tech_fts.array[:, :-1, :, idx_fts_tech["bus"], :] = np.nan
    dm_tech_fts.array[
        :,
        idx_fts_tech[2050],
        0,
        idx_fts_tech["bus"],
        [idx_fts_tech["CEV"], idx_fts_tech["ICE-diesel"]],
    ] = [1, 0]
    dm_tech_fts = line_from_baseyear(dm_tech_fts, dm_tech_ots)

    # Objectif initial de la comission européenne de 0 voiture diesel en 2035
    diesel_cat = ["ICE-diesel", "ICE-gasoline", "ICE-gas"]
    idx_diesel = []
    for i in diesel_cat:
        idx_diesel += [idx_fts_tech[i]]
    dm_tech_fts.array[:, :, :, idx_fts_tech["LDV"], idx_diesel] = np.nan
    dm_tech_fts.array[:, idx_fts_tech[2035] :, 0, idx_fts_tech["LDV"], idx_diesel] = 0
    dm_tech_fts = line_from_baseyear(dm_tech_fts, dm_tech_ots)
    dm_tech_fts.normalise(dim="Categories2", inplace=True)

    DM_transport["fts"]["passenger_technology-share_new"][3] = dm_tech_fts
    return DM_transport


def occupancy_fts(DM_transport):
    """Car occupancy for levels 2, 3, 4: level 1 in 2050 + 0.1, 0.2, 0.3 people per car,
    reached linearly from the base year. Other modes keep the level-1 values."""
    _, _, dm_occ_lev1, idx = get_lev_data(
        DM_transport, "passenger_occupancy", lev_number=1
    )
    # Copy: a plain slice would be a view, cleared below together with the array
    occ_2050_lev1 = dm_occ_lev1.array[:, idx[2050], 0, idx["LDV"]].copy()

    for lev, increase in zip([2, 3, 4], [0.1, 0.2, 0.3]):
        dm_occ = dm_occ_lev1.copy()
        dm_occ.array[:, :, :, idx["LDV"]] = np.nan
        dm_occ.array[:, idx[2050], 0, idx["LDV"]] = occ_2050_lev1 + increase
        dm_occ = line_from_baseyear(dm_occ, DM_transport["ots"]["passenger_occupancy"])
        DM_transport["fts"]["passenger_occupancy"][lev] = dm_occ
    return DM_transport


def efficiency_fts(DM_transport):
    # Take the average of lever 2 and 4 to get lever 3
    dic_dm_eff_fts = {}
    for lev_number in [1, 2, 4]:
        _, _, dic_dm_eff_fts[lev_number], _ = get_lev_data(
            DM_transport, "passenger_veh-efficiency_new", lev_number=lev_number
        )

    # Lever 2 is defined only for vaud but not for switzerland so 25 % of 1 and 4 is taken.
    idx_fts = DM_transport["fts"]["passenger_veh-efficiency_new"][2].idx
    DM_transport["fts"]["passenger_veh-efficiency_new"][2].array[
        idx_fts["Switzerland"], ...
    ] = midpoint(
        dic_dm_eff_fts[1].filter({"Country": ["Switzerland"]}),
        dic_dm_eff_fts[4].filter({"Country": ["Switzerland"]}),
        0.25,
    ).array

    DM_transport["fts"]["passenger_veh-efficiency_new"][3] = midpoint(
        dic_dm_eff_fts[2], dic_dm_eff_fts[4], 0.5
    )
    return DM_transport


def freight_demand_fts(DM_transport):
    dic_dm_freight_fts = {}
    for lev_number in [1, 4]:
        _, _, dic_dm_freight_fts[lev_number], _ = get_lev_data(
            DM_transport, "freight_tkm", lev_number=lev_number
        )
    DM_transport["fts"]["freight_tkm"][2] = midpoint(
        dic_dm_freight_fts[1], dic_dm_freight_fts[4], 0.25
    )
    DM_transport["fts"]["freight_tkm"][3] = midpoint(
        dic_dm_freight_fts[1], dic_dm_freight_fts[4], 0.75
    )

    return DM_transport


def freight_modal_share_fts(DM_transport):
    dic_dm_freight_fts = {}
    dic_idx_fts = {}
    dic_dm_freight_ots = {}
    dic_idx_ots = {}
    for lev_number in [1, 4]:
        dm_ots, idx_ots, dic_dm_freight_fts[lev_number], dic_idx_fts[lev_number] = (
            get_lev_data(DM_transport, "freight_modal-share", lev_number=lev_number)
        )
    dm_ots, idx_ots, dm_freight_fts, idx_fts = get_lev_data(
        DM_transport, "freight_modal-share", lev_number=1
    )

    # Applied to every canton (Switzerland keeps its values)
    cantons = [c for c in dm_freight_fts.col_labels["Country"] if c != "Switzerland"]
    dm_copy = dm_freight_fts.copy()
    for i, share in enumerate([0.6, 0.7]):
        i += 3
        dm_freight_fts = dm_copy.copy()
        for canton in cantons:
            # The objectif are for terrestial transport only
            share_without_aviation_2050 = (
                1
                - dm_copy.array[idx_fts[canton], idx_fts[2050], 0, idx_fts["aviation"]]
            )
            dm_freight_fts.array[idx_fts[canton], :-1, :, :] = np.nan
            dm_freight_fts.array[idx_fts[canton], idx_fts[2050], :, idx_fts["rail"]] = (
                share * share_without_aviation_2050
            )
            dm_freight_fts.normalise_non_fixed_values(
                ["rail"],
                idx_fts[2050],
                variable_name="tra_freight_modal-share",
                country_name=canton,
            )

        # Straight line from the base year to 2050
        dm_freight_fts = line_from_baseyear(dm_freight_fts, dm_ots, countries=cantons)
        dm_freight_fts.normalise(dim="Categories1", inplace=True)
        DM_transport["fts"]["freight_modal-share"][i] = dm_freight_fts.copy()

    return DM_transport


def run(DM_transport: dict, country_list: list, years_ots: list, years_fts: list):
    """Fill missing data with example from other countries, midpoint, or estimated values

    Args:
        DM_transport (dict)
        country_list (list)
        years_ots (list)
        years_fts (list)

    Returns:
        dict: DM_transport updated
    """

    ## Implement the modal share for Vaud
    DM_transport = implement_modal_share_fts(DM_transport)

    # TODO : do aviation
    #### TECHNOLOGY SHARE ####
    DM_transport = tech_share_fts(DM_transport)

    ### CAR OCCUPANCY ####
    DM_transport = occupancy_fts(DM_transport)

    #### VEHICLE EFFICIENCY ####
    DM_transport = efficiency_fts(DM_transport)

    ### Freight demand ###
    DM_transport = interpolate_between_1_4(DM_transport, "freight_tkm")

    ### Freight modal share ###
    DM_transport = freight_modal_share_fts(DM_transport)

    ### utilization rate ###
    DM_transport = interpolate_between_1_4(DM_transport, "passenger_utilization-rate")

    #### Passenger distance ###
    list_to_filter = country_list.copy()
    list_to_filter.remove("Vaud")
    DM_transport = interpolate_between_1_4_filtered(DM_transport, "pkm", list_to_filter)

    ##### Save pickle #########
    this_dir = os.path.dirname(os.path.abspath(__file__))
    pickle_file = os.path.join(this_dir, "../../../../data/datamatrix/transport.pickle")
    my_pickle_dump(DM_new=DM_transport, local_pickle_file=pickle_file)
    sort_pickle(pickle_file)

    #### Demande de transport de stat vaud #####

    return DM_transport

import os

import numpy as np

from transition_compass_model._database.pre_processing.transport.Switzerland.scenarios.scenario_helpers import (
    line_from_baseyear,
)
from transition_compass_model._database.pre_processing.transport.Switzerland.scenarios.Vaud.transport_fts_PCV1 import (
    cat_dict,
)
from transition_compass_model.model.common.auxiliary_functions import (
    my_pickle_dump,
)
from transition_compass_model.model.common.data_matrix_class import DataMatrix


def modal_share_DLS_fts(DM_transport, lev):
    """DLS scenario: 2050 modal share from the SWICE working paper on DLS mobility,
    straight line from the base year."""

    # Values extracted from the SWICE working paper on DLS mobility
    DLS_2050_val_dict = {
        "TIM": 587 / 3241,
        "TP": 1143 / 3241,
        "MA": (3241 - 587 - 1143) / 3241,
    }

    dm_modal_share_ots = DM_transport["ots"]["passenger_modal-share"]
    dm_modal_share_4 = DM_transport["fts"]["passenger_modal-share"][lev].copy()
    dm_modal_share_4.array[...] = np.nan
    idx = dm_modal_share_4.idx

    for key, cat in cat_dict.items():
        # 2050 share of each group, split between its modes as in 2023
        dm_modal_ots_cat = dm_modal_share_ots.filter({"Categories1": cat})
        dm_modal_ots_cat.normalise(dim="Categories1", inplace=True, keep_original=False)
        idx_cat = dm_modal_ots_cat.idx
        for mode in cat:
            dm_modal_share_4.array[:, idx[2050], :, idx[mode]] = (
                DLS_2050_val_dict[key]
                * dm_modal_ots_cat.array[:, idx_cat[2023], :, idx_cat[mode]]
            )

    dm_modal_share_4 = line_from_baseyear(dm_modal_share_4, dm_modal_share_ots)
    dm_modal_share_4.normalise(dim="Categories1", inplace=True)
    DM_transport["fts"]["passenger_modal-share"][lev] = dm_modal_share_4

    return DM_transport


def freight_tkm_dls(DM_transport):
    # Réduction de la dmeande de transport
    tkm_ots = DM_transport["ots"]["freight_tkm"].copy()
    dm_tkm_3 = DM_transport["fts"]["freight_tkm"][4].copy()
    idx_tkm = dm_tkm_3.idx
    idx_tkm_ots = tkm_ots.idx
    base_year = tkm_ots.col_labels["Years"][-1]
    # Applied to every canton (Switzerland keeps its level-4 values)
    cantons = [c for c in dm_tkm_3.col_labels["Country"] if c != "Switzerland"]
    for canton in cantons:
        dm_tkm_3.array[idx_tkm[canton], :-1, :] = np.nan
        # Réduction de 16% de la demande de bien et denrées (41% du transport de marchandise)
        tkm_base = tkm_ots.array[idx_tkm_ots[canton], idx_tkm_ots[base_year], :]
        dm_tkm_3.array[idx_tkm[canton], -1, :] = (
            tkm_base * 0.41 * (1 - 0.16) + tkm_base * 0.6
        )

    # Straight line from the base year to 2050
    dm_tkm_3 = line_from_baseyear(dm_tkm_3, tkm_ots, countries=cantons)
    DM_transport["fts"]["freight_tkm"][4] = dm_tkm_3
    return DM_transport


def vehicle_utilisation_DLS_fts(DM_transport):
    """Dummy increase of 10% utilization rate of all vehicles in 2050, straight line
    from the base year"""

    dm_utilization_fts = DM_transport["fts"]["passenger_utilization-rate"][4].copy()
    idx_util = dm_utilization_fts.idx

    dm_utilization_fts.array[:, idx_util[2050], ...] = (
        dm_utilization_fts.array[:, idx_util[2050], ...] * 1.10
    )
    dm_utilization_fts.array[:, : idx_util[2050], ...] = np.nan
    dm_utilization_fts = line_from_baseyear(
        dm_utilization_fts, DM_transport["ots"]["passenger_utilization-rate"]
    )
    DM_transport["fts"]["passenger_utilization-rate"][4] = dm_utilization_fts
    return DM_transport


def passenger_distance_dls(DM_transport):
    """DLS scenario: 3241 pkm per person per year in 2050 (SWICE working paper on DLS
    mobility), straight line from the base year."""
    dm_pkm_4 = DM_transport["fts"]["pkm"][4].copy()
    idx = dm_pkm_4.idx
    dm_pkm_4.array[...] = np.nan
    dm_pkm_4.array[:, idx[2050], 0] = 3241
    dm_pkm_4 = line_from_baseyear(dm_pkm_4, DM_transport["ots"]["pkm"])

    DM_transport["fts"]["pkm"][4] = dm_pkm_4
    return DM_transport


def run(DM_transport: DataMatrix, lev: int = 4) -> DataMatrix:
    #### Freight tkm ####
    DM_transport = freight_tkm_dls(DM_transport)

    #### Utilization rate ####
    DM_transport = vehicle_utilisation_DLS_fts(DM_transport)

    #### MODAL SHARE ####
    DM_transport = modal_share_DLS_fts(DM_transport, lev)

    #### PKM PASSENGER DISTANCE ####
    DM_transport = passenger_distance_dls(DM_transport)

    ##### FREIGHT TRANSPORT #########
    this_dir = os.path.dirname(os.path.abspath(__file__))
    pickle_file = os.path.join(this_dir, "../../../../data/datamatrix/transport.pickle")
    my_pickle_dump(DM_new=DM_transport, local_pickle_file=pickle_file)

    return DM_transport

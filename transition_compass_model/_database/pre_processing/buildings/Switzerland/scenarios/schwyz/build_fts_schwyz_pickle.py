import os
import pickle

import numpy as np

from transition_compass_model.model.common.auxiliary_functions import (
    my_pickle_dump,
    sort_pickle,
)


def dm_is_identic(list_dms):
    """Check if all elements in list_dms are equal."""
    return all(dm == list_dms[0] for dm in list_dms)


def update_heating_tech(DM_buildings, lev):
    """Implement the Schwyz climate plan targets for the heating technology mix.

    The climate plan aims to increase the share of renewable heating:
    - at least 51 % in 2030
    - 100 % in 2050

    The targets are applied as a maximum share of fossil heating, interpolated
    between 2030 and 2050. Where the BAU trajectory is already more ambitious
    than the target, it is left untouched. The fossil share that has to be
    replaced is redistributed proportionally to the renewable technologies,
    separately for each building type and envelope class.

    Args:
        DM_buildings (dict): Building data matrices.
        lev (int): Lever level to update.

    Returns:
        dict: The updated ``DM_buildings``.
    """

    dm = DM_buildings["fts"]["heating-technology-fuel"]["bld_heating-technology"][
        2
    ].copy()
    idx = dm.idx

    idx_fossils = [idx[i] for i in idx if i in ["heating-oil", "gas", "coal"]].copy()
    idx_renewables = [
        idx[i]
        for i in idx
        if i
        in [
            "district-heating",
            "electricity",
            "heat-pump",
            "other-tech",
            "solar",
            "wood",
        ]
    ].copy()
    idx_fossils.sort()
    idx_renewables.sort()

    # Maximum fossil share allowed by the climate plan.
    fossil_share_2030 = 1 - 0.51
    fossil_share_2050 = 0.0

    years = dm.col_labels["Years"]
    i_country = idx["Schwyz"]

    for year in years:
        # Linear path between the 2030 and 2050 targets. Before 2030 the 2030
        # target applies, after 2050 the 2050 target applies.
        if year == 2030:
            target_fossil_share = fossil_share_2030
        elif year == 2050:
            target_fossil_share = fossil_share_2050
        else:
            target_fossil_share = fossil_share_2030 + (
                fossil_share_2050 - fossil_share_2030
            ) * (year - 2030) / (2050 - 2030)

        arr_year = dm.array[i_country, idx[year]].copy()
        fossils = arr_year[..., idx_fossils]
        renewables = arr_year[..., idx_renewables]

        total = np.nansum(arr_year)
        prop_fossils = np.nansum(fossils) / total

        # The target is a minimum renewable share: keep the BAU trajectory if
        # it already does better than the climate plan.
        if prop_fossils <= target_fossil_share or prop_fossils == 0:
            continue

        scale = target_fossil_share / prop_fossils
        new_fossils = fossils * scale
        # Fossil share that is removed from each building type / envelope class.
        fossil_to_replace = np.nansum(fossils - new_fossils, axis=-1, keepdims=True)

        renewable_total = np.nansum(renewables, axis=-1, keepdims=True)
        # Add the replaced fossil share to the renewables proportionally to
        # their current mix. If a group has no renewable technology, spread it
        # evenly across all renewable technologies.
        renewable_share = np.divide(
            renewables,
            renewable_total,
            out=np.full_like(renewables, 1 / len(idx_renewables)),
            where=renewable_total != 0,
        )
        new_renewables = renewables + fossil_to_replace * renewable_share

        arr_year[..., idx_fossils] = new_fossils
        arr_year[..., idx_renewables] = new_renewables
        dm.array[i_country, idx[year]] = arr_year

    DM_buildings["fts"]["heating-technology-fuel"]["bld_heating-technology"][lev] = (
        dm.copy()
    )
    return DM_buildings


def update_hotwater_tech(DM_buildings, lev):
    """Implement the Schwyz climate plan targets for the hot-water technology mix.

    The same renewable-energy targets as for heating are applied:
    - at least 51 % in 2030
    - 100 % in 2050

    Args:
        DM_buildings (dict): Building datamatrices dictionnary.
        lev (int): Lever level to update.

    Returns:
        dict: The updated ``DM_buildings``.
    """

    dm = DM_buildings["fts"]["heating-technology-fuel"]["bld_hot-water-technology"][
        2
    ].copy()
    idx = dm.idx

    idx_fossils = [idx[i] for i in idx if i in ["heating-oil", "gas", "coal"]].copy()
    idx_renewables = [
        idx[i]
        for i in idx
        if i
        in [
            "district-heating",
            "electricity",
            "heat-pump",
            "other-tech",
            "solar",
            "wood",
        ]
    ].copy()
    idx_fossils.sort()
    idx_renewables.sort()

    # Maximum fossil share allowed by the climate plan.
    fossil_share_2030 = 1 - 0.51
    fossil_share_2050 = 0.0

    years = dm.col_labels["Years"]
    i_country = idx["Schwyz"]

    for year in years:
        # Linear path between the 2030 and 2050 targets.
        if year == 2030:
            target_fossil_share = fossil_share_2030
        elif year == 2050:
            target_fossil_share = fossil_share_2050
        else:
            target_fossil_share = fossil_share_2030 + (
                fossil_share_2050 - fossil_share_2030
            ) * (year - 2030) / (2050 - 2030)

        arr_year = dm.array[i_country, idx[year]].copy()
        fossils = arr_year[..., idx_fossils]
        renewables = arr_year[..., idx_renewables]

        total = np.nansum(arr_year)
        prop_fossils = np.nansum(fossils) / total

        # The target is a minimum renewable share: keep the BAU trajectory if
        # it already does better than the climate plan.
        if prop_fossils <= target_fossil_share or prop_fossils == 0:
            continue

        scale = target_fossil_share / prop_fossils
        new_fossils = fossils * scale
        fossil_to_replace = np.nansum(fossils - new_fossils, axis=-1, keepdims=True)

        renewable_total = np.nansum(renewables, axis=-1, keepdims=True)
        # Add the replaced fossil share to the renewables proportionally to
        # their current mix.
        renewable_share = np.divide(
            renewables,
            renewable_total,
            out=np.full_like(renewables, 1 / len(idx_renewables)),
            where=renewable_total != 0,
        )
        new_renewables = renewables + fossil_to_replace * renewable_share

        arr_year[..., idx_fossils] = new_fossils
        arr_year[..., idx_renewables] = new_renewables
        dm.array[i_country, idx[year]] = arr_year

    DM_buildings["fts"]["heating-technology-fuel"]["bld_hot-water-technology"][lev] = (
        dm.copy()
    )
    return DM_buildings


def run(DM_buildings, lev=2):
    """Interpoalte missing"""

    ###  Heating tech ####
    DM_buildings = update_heating_tech(DM_buildings, lev)
    ###  Hotwater tech ####
    DM_buildings = update_hotwater_tech(DM_buildings, lev)

    this_dir = os.path.dirname(os.path.abspath(__file__))
    file = os.path.join(this_dir, "../../../../../data/datamatrix/buildings.pickle")

    my_pickle_dump(DM_buildings, file)
    sort_pickle(file)

    return DM_buildings


if __name__ == "__main__":
    this_dir = os.path.dirname(os.path.abspath(__file__))

    file = os.path.join(this_dir, "../../../../../data/datamatrix/buildings.pickle")
    with open(file, "rb") as handle:
        DM_buildings = pickle.load(handle)

    run(DM_buildings, lev=4)

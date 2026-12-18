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


RENEWABLES = ["district-heating", "heat-pump", "solar", "wood"]
# Direct electric heating and electric water heaters are not renewable heat.
NON_RENEWABLES = ["coal", "gas", "heating-oil", "electricity", "other-tech"]
TARGET_YEAR = 2050


def update_tech_mix(DM_buildings, key, lev):
    """Implement the Schwyz climate plan heating goal on one technology-mix sub-lever.

    The plan targets a renewable share of heat (Energie- und Klimaplanung 2023+,
    Tabelle 3). The model sets a share of floor area (or of hot-water demand) per
    technology, not a share of energy, so only the 2050 goal is imposed: 100 %
    renewable technologies, where floor-area and energy shares coincide. The
    2026 and 2030 milestones are not imposed.

    In 2050 the non-renewable share of the level-2 mix is moved to the renewable
    technologies, proportionally to their 2050 mix within each group. Between the
    last historical year and 2050 the mix follows a straight line.

    Args:
        DM_buildings (dict): Building data matrices.
        key (str): ``bld_heating-technology`` or ``bld_hot-water-technology``.
        lev (int): Lever level to update.

    Returns:
        dict: The updated ``DM_buildings``.
    """
    dm = DM_buildings["fts"]["heating-technology-fuel"][key][2].copy()
    dm_ots = DM_buildings["ots"]["heating-technology-fuel"][key]
    idx = dm.idx
    i_ren = [idx[t] for t in RENEWABLES]
    i_non = [idx[t] for t in NON_RENEWABLES]
    i_country = idx["Schwyz"]

    # Technology is the last axis for both the heating (5-D) and hot-water (2-D) mix.
    end = dm.array[i_country, idx[TARGET_YEAR]].copy()
    renewables = end[..., i_ren]
    renewable_total = np.nansum(renewables, axis=-1, keepdims=True)
    renewable_share = np.divide(
        renewables,
        renewable_total,
        out=np.full_like(renewables, 1 / len(i_ren)),
        where=renewable_total != 0,
    )
    to_move = np.nansum(end[..., i_non], axis=-1, keepdims=True)
    end[..., i_ren] = renewables + to_move * renewable_share
    end[..., i_non] = 0

    y0 = max(dm_ots.col_labels["Years"])
    start = dm_ots.array[dm_ots.idx["Schwyz"], dm_ots.idx[y0]]
    for year in dm.col_labels["Years"]:
        f = (year - y0) / (TARGET_YEAR - y0)
        dm.array[i_country, idx[year]] = start + (end - start) * f

    mix = dm.array[i_country]
    # Groups with no data (all NaN) stay NaN; every other group must still sum to 1.
    sums = np.nansum(mix, axis=-1)[~np.all(np.isnan(mix), axis=-1)]
    assert np.allclose(sums, 1, atol=1e-6), key
    assert np.nansum(mix[idx[TARGET_YEAR]][..., i_non]) == 0, key

    DM_buildings["fts"]["heating-technology-fuel"][key][lev] = dm
    return DM_buildings


def run(DM_buildings, lev=2):
    """Interpoalte missing"""

    for key in ["bld_heating-technology", "bld_hot-water-technology"]:
        DM_buildings = update_tech_mix(DM_buildings, key, lev)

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

"""Move the base year of existing sector pickles without re-running their
preprocessing.

Historical years (ots) are extended up to the new base year and the forecast years
(fts) start after it. The new historical years are filled as follows:

- a year that existed in the old forecast (e.g. 2025) takes the forecast value of
  lever level 1 (all levels share the same starting point);
- a year in between (e.g. 2024) is linearly interpolated between the last old
  historical year and the next known year;
- with no later year to interpolate to, the last historical value is held;
- a new historical year that is still NaN where the previous year has a value takes
  the previous year's value. Some fxa inputs leave their forecast years empty and
  the model fills them at run time from the base-year value, so the new base year
  must not stay empty.

Fixed-assumption DataMatrices (fxa) are filled the same way on their own year axis.
This is a placeholder until each sector's preprocessing is updated with real data
for the new years.

Interface pickles (cross-sector data used when the producing sector does not run)
only need the missing years filled, as their years are not split into ots/fts.

Usage (from this folder, with the model venv):
    python update_baseyear.py lifestyles buildings transport energy
    python update_baseyear.py --interface industry_to_energy agriculture_to_energy
"""

import os
import pickle
import sys

import numpy as np

from transition_compass_model._database.pre_processing.params import (
    years_fts,
    years_ots,
)
from transition_compass_model.model.common.auxiliary_functions import (
    fill_years_to_baseyear,
    move_baseyear,
)
from transition_compass_model.model.common.data_matrix_class import DataMatrix

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data")
# Base year of the pickles before this update
OLD_BASEYEAR = 2023


def drop_years_not_in(dm, years_keep):
    keep = [y for y in dm.col_labels["Years"] if int(y) in years_keep]
    return dm.filter({"Years": keep})


def update_lever(dm_ots, fts_levels):
    """dm_ots: DataMatrix; fts_levels: {1..4: DataMatrix}."""
    dm_ots, _ = move_baseyear(dm_ots, fts_levels[1], years_ots[-1])
    fts_new = {lev: drop_years_not_in(dm, years_fts) for lev, dm in fts_levels.items()}
    return dm_ots, fts_new


def update_fxa(obj):
    if isinstance(obj, DataMatrix):
        years = obj.col_labels.get("Years")
        if years is None or not all(isinstance(y, (int, np.integer)) for y in years):
            return obj  # e.g. Years = ["All"]
        if len(years) == 1:
            return obj  # one-year snapshot (e.g. industry cost-matprod), not a series
        return fill_years_to_baseyear(obj, years_ots[-1], old_baseyear=OLD_BASEYEAR)
    if isinstance(obj, dict):
        return {k: update_fxa(v) for k, v in obj.items()}
    return obj


def update_module(DM):
    for lever, ots in DM["ots"].items():
        fts = DM["fts"][lever]
        if isinstance(ots, DataMatrix):
            DM["ots"][lever], DM["fts"][lever] = update_lever(ots, fts)
        else:  # grouped lever: {name: dm} and {name: {level: dm}}
            for name in ots:
                ots[name], fts[name] = update_lever(ots[name], fts[name])
    # calibration holds ots + fts years on one axis: fill the missing ones like fxa
    for key in ["fxa", "calibration"]:
        if key in DM:
            DM[key] = update_fxa(DM[key])
    return DM


if __name__ == "__main__":
    args = sys.argv[1:]
    interface = "--interface" in args
    for module in [a for a in args if a != "--interface"]:
        folder = "interface" if interface else "datamatrix"
        file = os.path.join(DATA_DIR, folder, f"{module}.pickle")
        with open(file, "rb") as handle:
            DM = pickle.load(handle)
        DM = update_fxa(DM) if interface else update_module(DM)
        with open(file, "wb") as handle:
            pickle.dump(DM, handle, protocol=pickle.HIGHEST_PROTOCOL)
        print(
            f"{module}: historical {years_ots[0]}-{years_ots[-1]}, forecast {years_fts}"
        )

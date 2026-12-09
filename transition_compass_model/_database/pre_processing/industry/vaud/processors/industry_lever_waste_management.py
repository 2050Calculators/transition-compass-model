import os
import pickle

from transition_compass_model._database.pre_processing.params import (
    years_ots,
)


def run(years_ots, canton_name="Vaud"):
    """Return EOL waste-management shares for a canton — same as CH (national regulations apply)."""
    current_file_directory = os.path.dirname(os.path.abspath(__file__))

    pickle_file = os.path.join(
        current_file_directory, "../../../../data/datamatrix/industry.pickle"
    )
    with open(pickle_file, "rb") as handle:
        DM_ch = pickle.load(handle)

    dm_waste = (
        DM_ch["ots"]["eol-waste-management"].filter({"Country": ["Switzerland"]}).copy()
    )
    dm_waste.rename_col("Switzerland", canton_name, dim="Country")

    return dm_waste


if __name__ == "__main__":
    run(years_ots)

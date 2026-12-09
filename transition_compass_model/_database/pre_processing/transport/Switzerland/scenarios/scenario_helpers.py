"""Helpers shared by the transport scenario (fts) scripts."""

import numpy as np

from transition_compass_model.model.common.data_matrix_class import DataMatrix


def line_from_baseyear(
    dm_fts: DataMatrix, dm_ots: DataMatrix, countries: list | None = None
) -> DataMatrix:
    """Fill the NaN years of a scenario with straight lines that start from the
    base-year value (last ots year).

    dm_fts holds the scenario targets (e.g. a 2030 milestone and the 2050 goal) and
    NaN in the years to fill. Each NaN year is interpolated linearly between the
    closest known years around it, the base year of dm_ots counting as the first
    known year. NaN years after the last target hold the last target value.

    Args:
        dm_fts: forecast DataMatrix (one lever level) with targets and NaNs
        dm_ots: historical DataMatrix with the same labels apart from Years
        countries: countries to fill (default: all). The others are not changed.

    Returns:
        A new DataMatrix with the years of dm_fts.
    """
    for dim in dm_fts.dim_labels:
        if dim != "Years" and dm_fts.col_labels[dim] != dm_ots.col_labels[dim]:
            raise ValueError(f"dm_fts and dm_ots have different {dim} labels")
    base_year = int(dm_ots.col_labels["Years"][-1])
    years_fts = [int(y) for y in dm_fts.col_labels["Years"]]
    if years_fts[0] <= base_year:
        raise ValueError(f"fts years {years_fts} must start after {base_year}")

    years = np.array([base_year] + years_fts, dtype=float)
    arr = np.concatenate(
        [
            dm_ots.array[:, dm_ots.idx[base_year] : dm_ots.idx[base_year] + 1, ...],
            dm_fts.array,
        ],
        axis=1,
    )
    # Move Years last and flatten the rest to interpolate each series in turn
    arr = np.moveaxis(arr, 1, -1)
    flat = arr.reshape(-1, len(years))
    for row in flat:
        known = ~np.isnan(row)
        if known.all() or not known.any():
            continue
        # np.interp holds the edge values after the last known year
        row[~known] = np.interp(years[~known], years[known], row[known])
    arr_filled = np.moveaxis(flat.reshape(arr.shape), -1, 1)[:, 1:, ...]

    dm_out = dm_fts.copy()
    if countries is None:
        dm_out.array = arr_filled
    else:
        for c in countries:
            i = dm_out.idx[c]
            dm_out.array[i, ...] = arr_filled[i, ...]
    return dm_out

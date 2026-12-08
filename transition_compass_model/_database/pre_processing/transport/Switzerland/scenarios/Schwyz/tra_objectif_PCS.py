import os

import numpy as np

from transition_compass_model.model.common.auxiliary_functions import (
    my_pickle_dump,
    sort_pickle,
)
from transition_compass_model.model.common.data_matrix_class import DataMatrix


def electric_transport_schwyz(DM_transport: DataMatrix, lev):
    # DM_transport["fts"][lever_name][2]
    dm_new_tech_share_2 = DM_transport["fts"]["passenger_technology-share_new"][
        2
    ].copy()

    idx = dm_new_tech_share_2.idx

    # Only BEV cars in 2050
    dm_new_tech_share_2.array[idx["Schwyz"], idx[2050], :, idx["LDV"], :] = 0
    dm_new_tech_share_2.array[idx["Schwyz"], idx[2050], :, idx["LDV"], idx["BEV"]] = 1

    # Update year 2030 to have electric cars representing 75 % of new cars selled
    dm_new_tech_share_2.array[idx["Schwyz"], idx[2030], :, idx["LDV"], idx["BEV"]] = (
        0.75
    )

    fixed_val = dm_new_tech_share_2.array[
        idx["Schwyz"], idx[2030], :, idx["LDV"], idx["BEV"]
    ].astype(float)

    cat_labels = dm_new_tech_share_2.col_labels["Categories2"]
    fixed_cats = ["BEV"]
    idx_fixed_cats = [idx[c] for c in fixed_cats]
    other_cats = [c for c in cat_labels if c not in fixed_cats]
    other_idxs = [idx[c] for c in other_cats]
    country_i = idx["Schwyz"]
    idx_year_interest = idx[2030]

    idx_cat_1 = idx["LDV"]

    fixed_val = dm_new_tech_share_2.array[
        country_i, idx_year_interest, :, idx_cat_1, idx_fixed_cats
    ].astype(float)

    # compute sum of other categories (ignore NaNs)
    others = dm_new_tech_share_2.array[
        country_i, idx_year_interest, :, idx_cat_1, other_idxs
    ].astype(float)
    sum_others = np.nansum(others)

    # create a factor to scale the other categories so that the sum of all categories is 1.0
    remaining = 1.0 - fixed_val.sum()
    scale = remaining / sum_others
    # Normalise only values that are non fixed and keep the fixed values constant
    dm_new_tech_share_2.array[
        country_i, idx_year_interest, :, idx_cat_1, other_idxs
    ] = others * scale

    # Update years between 2030  and 2050 with a linear regression
    idx_years_non_modified = [idx[2035], idx[2040], idx[2045]]
    dm_new_tech_share_2.array[country_i, idx_years_non_modified, :, idx_cat_1, :] = (
        np.nan
    )
    dm_new_tech_share_2.fill_nans("Years")

    DM_transport["fts"]["passenger_technology-share_new"][lev] = (
        dm_new_tech_share_2.copy()
    )
    return DM_transport


def run(DM_transport: dict, lev=2):
    """Implment Schwyz objectif from Ivo table.

    Args:
        DM_transport (dict)
    Returns:
        dict: DM_transport updated
    """

    ## Implement the modal share for Vaud
    DM_transport = electric_transport_schwyz(DM_transport, lev)

    ##### Save pickle #########
    this_dir = os.path.dirname(os.path.abspath(__file__))
    pickle_file = os.path.join(
        this_dir, "../../../../../data/datamatrix/transport.pickle"
    )
    my_pickle_dump(DM_new=DM_transport, local_pickle_file=pickle_file)
    sort_pickle(pickle_file)

    return DM_transport

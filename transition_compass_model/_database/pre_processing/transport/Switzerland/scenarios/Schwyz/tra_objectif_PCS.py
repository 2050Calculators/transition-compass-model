import os

import numpy as np

from transition_compass_model.model.common.auxiliary_functions import (
    my_pickle_dump,
    sort_pickle,
)
from transition_compass_model.model.common.data_matrix_class import DataMatrix

# Schwyz electric targets, one scenario lever per technology mix
SCHWYZ_LEV_BEV_PHEV = 2
SCHWYZ_LEV_BEV = 3

ELECTRIC_TECHS_BEV_PHEV = ("BEV", "PHEV-diesel", "PHEV-gasoline")
ELECTRIC_TECHS_BEV = ("BEV",)


def _set_electric_new_tech_share(
    DM_transport: DataMatrix, lev: int, electric_techs: tuple[str, ...]
) -> DataMatrix:
    """Force the Schwyz new-LDV technology share of a lever to get aligned to climate plan objectif.

    The objectives are of 75% of the new LDV sold in 2030 and 100 % in 2050. Their proportions are kept from the BAU trend, the other technologies are scaled down to
    fill the remaining share in 2030 and drop to 0 in 2050. The years in between are
    interpolated linearly.

    Args:
        DM_transport (DataMatrix): transport datamatrix with the fts levers
        lev (int): lever to overwrite
        electric_techs (tuple): technologies counted as electric, either only (BEV) or ("BEV", "PHEV-diesel", "PHEV-gasoline")
        share_electric_2030 (float): electric share of the new LDV in 2030

    Returns:
        DataMatrix: DM_transport updated
    """
    dm_new_tech_share = DM_transport["fts"]["passenger_technology-share_new"][
        lev
    ].copy()

    idx = dm_new_tech_share.idx
    country_i = idx["Schwyz"]
    idx_cat_1 = idx["LDV"]
    idx_year_2030 = idx[2030]
    idx_year_2050 = idx[2050]

    cat_labels = dm_new_tech_share.col_labels["Categories2"]
    idx_electric = [idx[tech] for tech in electric_techs]
    idx_other = [i for i, label in enumerate(cat_labels) if label not in electric_techs]

    # 2050: only the electric technologies are still sold, keeping their proportions
    # (normalised so that they represent 100 % of the new LDV)
    electric_2050 = dm_new_tech_share.array[
        country_i, idx_year_2050, :, idx_cat_1, idx_electric
    ].astype(float)

    total_2050 = electric_2050.sum()

    dm_new_tech_share.array[country_i, idx_year_2050, :, idx_cat_1, :] = 0
    dm_new_tech_share.array[country_i, idx_year_2050, :, idx_cat_1, idx_electric] = (
        electric_2050 / total_2050
    )

    # 2030: the electric technologies represent share_electric_2030 of the new LDV,
    # split as in the copied trend; the other technologies fill the remaining share
    electric_2030 = dm_new_tech_share.array[
        country_i, idx_year_2030, :, idx_cat_1, idx_electric
    ].astype(float)

    total_2030 = electric_2030.sum()
    if total_2030 <= 0:
        raise ValueError(
            f"No {'/'.join(electric_techs)} share to scale for Schwyz in 2030"
        )

    share_electric_2030 = 0.75
    dm_new_tech_share.array[country_i, idx_year_2030, :, idx_cat_1, idx_electric] = (
        share_electric_2030 * electric_2030 / total_2030
    )

    others = dm_new_tech_share.array[
        country_i, idx_year_2030, :, idx_cat_1, idx_other
    ].astype(float)
    sum_others = np.nansum(others)
    if sum_others > 0:
        # Scale only the non fixed values and keep the fixed ones constant
        dm_new_tech_share.array[country_i, idx_year_2030, :, idx_cat_1, idx_other] = (
            others * (1.0 - share_electric_2030) / sum_others
        )

    # Update years between 2030 and 2050 with a linear interpolation
    idx_years_non_modified = [idx[2035], idx[2040], idx[2045]]
    dm_new_tech_share.array[country_i, idx_years_non_modified, :, idx_cat_1, :] = np.nan
    dm_new_tech_share.fill_nans("Years")

    DM_transport["fts"]["passenger_technology-share_new"][lev] = (
        dm_new_tech_share.copy()
    )
    return DM_transport


def electric_transport_schwyz(DM_transport: DataMatrix, lev: int = SCHWYZ_LEV_BEV_PHEV):
    """Lever 2: electric new cars are BEV and PHEV, keeping their trend shares.

    BEV and PHEV represent 75 % of the new LDV in 2030 and 100 % in 2050.
    """
    return _set_electric_new_tech_share(
        DM_transport, lev, electric_techs=ELECTRIC_TECHS_BEV_PHEV
    )


def electric_transport_schwyz_bev_only(
    DM_transport: DataMatrix, lev: int = SCHWYZ_LEV_BEV
):
    """Lever 3: electric new cars are BEV only.

    BEV represents 75 % of the new LDV in 2030 and 100 % in 2050.
    """
    return _set_electric_new_tech_share(
        DM_transport, lev, electric_techs=ELECTRIC_TECHS_BEV
    )


def run(DM_transport: dict, lev):
    """Implement Schwyz objectif from Ivo table.
    Args:
        DM_transport (dict)
        lev (int): lever of the BEV + PHEV scenario
    Returns:
        dict: DM_transport updated
    """

    ## Implement the electric targets for Schwyz
    DM_transport = electric_transport_schwyz(DM_transport, lev)
    DM_transport = electric_transport_schwyz_bev_only(DM_transport, SCHWYZ_LEV_BEV)

    ##### Save pickle #########
    this_dir = os.path.dirname(os.path.abspath(__file__))
    pickle_file = os.path.join(
        this_dir, "../../../../../data/datamatrix/transport.pickle"
    )
    my_pickle_dump(DM_new=DM_transport, local_pickle_file=pickle_file)
    sort_pickle(pickle_file)

    return DM_transport

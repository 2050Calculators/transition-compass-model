import os

import numpy as np

from transition_compass_model.model.common.auxiliary_functions import (
    my_pickle_dump,
    sort_pickle,
)
from transition_compass_model.model.common.data_matrix_class import DataMatrix

# Schwyz electric targets, one scenario lever per technology mix and timing
SCHWYZ_LEV_BEV_PHEV_2050 = 2
SCHWYZ_LEV_BEV_PHEV_2035 = 3
SCHWYZ_LEV_BEV_2035 = 4

ELECTRIC_TECHS_BEV_PHEV = ("BEV", "PHEV-diesel", "PHEV-gasoline")
ELECTRIC_TECHS_BEV = ("BEV",)


def _set_electric_new_tech_share(
    DM_transport: DataMatrix,
    lev: int,
    electric_techs: tuple[str, ...],
    year_full_electric: int,
    base_lev: int = 1,
) -> DataMatrix:
    """Force the Schwyz new-LDV technology share of a lever to the climate plan objective.

    The electric technologies are 75 % of the new LDV sold in 2030 and 100 % from
    year_full_electric on. The years in between are interpolated linearly. The split
    within the electric technologies, and in 2030 between the other technologies, is
    copied from base_lev in the matching year and renormalised, so the levers stay
    comparable. The other technologies fill the remaining 25 % in 2030 and are 0 from
    year_full_electric on.

    Args:
        DM_transport (DataMatrix): transport datamatrix with the fts levers
        lev (int): lever to overwrite
        electric_techs (tuple): technologies counted as electric, either only (BEV) or ("BEV", "PHEV-diesel", "PHEV-gasoline")
        year_full_electric (int): first year with 100 % electric new LDV
        base_lev (int): lever the technology split is copied from (business as usual)

    Returns:
        DataMatrix: DM_transport updated
    """
    dm_new_tech_share = DM_transport["fts"]["passenger_technology-share_new"][
        lev
    ].copy()
    dm_base = DM_transport["fts"]["passenger_technology-share_new"][base_lev]

    idx = dm_new_tech_share.idx
    country_i = idx["Schwyz"]
    idx_cat_1 = idx["LDV"]
    idx_year_2030 = idx[2030]
    years = dm_new_tech_share.col_labels["Years"]

    cat_labels = dm_new_tech_share.col_labels["Categories2"]
    idx_electric = [idx[tech] for tech in electric_techs]
    idx_other = [i for i, label in enumerate(cat_labels) if label not in electric_techs]

    # From year_full_electric: only the electric technologies are still sold, in the
    # base split of that year (normalised so that they represent 100 % of the new LDV)
    for year in [y for y in years if y >= year_full_electric]:
        electric = np.nan_to_num(
            dm_base.array[country_i, idx[year], :, idx_cat_1, idx_electric].astype(
                float
            )
        )
        total = electric.sum()
        if total <= 0:
            raise ValueError(
                f"No {'/'.join(electric_techs)} share to scale for Schwyz in {year}"
            )
        dm_new_tech_share.array[country_i, idx[year], :, idx_cat_1, :] = 0
        dm_new_tech_share.array[country_i, idx[year], :, idx_cat_1, idx_electric] = (
            electric / total
        )

    # 2030: the electric technologies represent share_electric_2030 of the new LDV,
    # split as in the base trend; the other technologies fill the remaining share
    electric_2030 = np.nan_to_num(
        dm_base.array[country_i, idx_year_2030, :, idx_cat_1, idx_electric].astype(
            float
        )
    )

    total_2030 = electric_2030.sum()
    if total_2030 <= 0:
        raise ValueError(
            f"No {'/'.join(electric_techs)} share to scale for Schwyz in 2030"
        )

    share_electric_2030 = 0.75
    dm_new_tech_share.array[country_i, idx_year_2030, :, idx_cat_1, idx_electric] = (
        share_electric_2030 * electric_2030 / total_2030
    )

    others = np.nan_to_num(
        dm_base.array[country_i, idx_year_2030, :, idx_cat_1, idx_other].astype(float)
    )
    sum_others = others.sum()
    if sum_others > 0:
        dm_new_tech_share.array[country_i, idx_year_2030, :, idx_cat_1, idx_other] = (
            others * (1.0 - share_electric_2030) / sum_others
        )

    # Linear interpolation between 2030 and year_full_electric. Only when there are
    # years in between: fill_nans works on the whole lever, which may hold other nans
    idx_years_between = [idx[y] for y in years if 2030 < y < year_full_electric]
    if idx_years_between:
        dm_new_tech_share.array[country_i, idx_years_between, :, idx_cat_1, :] = np.nan
        dm_new_tech_share.fill_nans("Years")

    DM_transport["fts"]["passenger_technology-share_new"][lev] = (
        dm_new_tech_share.copy()
    )
    return DM_transport


def run(DM_transport: dict):
    """Implement Schwyz objectif from Ivo table.

    Run after the generic fts fill, so that only the Schwyz rows of levers 2-4 change:
    lever 2 is BEV + PHEV at 100 % in 2050, lever 3 BEV + PHEV at 100 % in 2035,
    lever 4 BEV only at 100 % in 2035. All are 75 % in 2030. In lever 4 aviation
    is reset to lever 1 (no aviation scenario for Schwyz).

    Args:
        DM_transport (dict)
    Returns:
        dict: DM_transport updated
    """

    ## Implement the electric targets for Schwyz
    DM_transport = _set_electric_new_tech_share(
        DM_transport, SCHWYZ_LEV_BEV_PHEV_2050, ELECTRIC_TECHS_BEV_PHEV, 2050
    )
    DM_transport = _set_electric_new_tech_share(
        DM_transport, SCHWYZ_LEV_BEV_PHEV_2035, ELECTRIC_TECHS_BEV_PHEV, 2035
    )
    DM_transport = _set_electric_new_tech_share(
        DM_transport, SCHWYZ_LEV_BEV_2035, ELECTRIC_TECHS_BEV, 2035
    )

    ## Lever 4: no aviation scenario for Schwyz, aviation kept as in lever 1
    dm_lev1 = DM_transport["fts"]["passenger_technology-share_new"][1]
    dm_lev4 = DM_transport["fts"]["passenger_technology-share_new"][SCHWYZ_LEV_BEV_2035]
    for dim in ("Years", "Categories2"):
        assert dm_lev1.col_labels[dim] == dm_lev4.col_labels[dim], dim
    i1, i4 = dm_lev1.idx, dm_lev4.idx
    dm_lev4.array[i4["Schwyz"], :, :, i4["aviation"], :] = dm_lev1.array[
        i1["Schwyz"], :, :, i1["aviation"], :
    ]

    ##### Save pickle #########
    this_dir = os.path.dirname(os.path.abspath(__file__))
    pickle_file = os.path.join(
        this_dir, "../../../../../data/datamatrix/transport.pickle"
    )
    my_pickle_dump(DM_new=DM_transport, local_pickle_file=pickle_file)
    sort_pickle(pickle_file)

    return DM_transport

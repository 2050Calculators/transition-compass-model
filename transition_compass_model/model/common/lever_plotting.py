"""Utilities for extracting and preparing lever data for plotting."""

import numpy as np


def get_lever_data_to_plot(lever_name, DM_input):
    """Extract lever data formatted for plotting.

    Given the lever_name and a DM_input containing the input used in the run,
    returns a DM with keys 1,2,3,4 and for each, a flat dm covering the whole time series.
    lever_name should be in chosen lever_position.json
    DM_input can be obtained by running:
    DM_input = filter_country_and_load_data_from_pickles(country_list, modules_list)

    Args:
        lever_name: Name of the lever to extract data for
        DM_input: Input data matrix from the model run

    Returns:
        Dictionary with keys 1-4, each containing a flattened datamatrix for the time series

    Note:
        !FIXME: multiply by 100 when %
        !FIXME: add switch-case when there are multiple sublever, return sublever if there is a single one
    """
    from ..common.auxiliary_functions import return_lever_data

    DM_lever = return_lever_data(lever_name, DM_input)
    DM_clean = dict()
    if DM_lever is None:
        print(f"lever_name {lever_name} not found in input DM")
    else:
        dm_ots = DM_lever["ots"]
        if not isinstance(dm_ots, dict):
            match lever_name:
                case "lever_heatcool-behaviour":
                    dm_ots = dm_ots.filter(
                        {
                            "Variables": ["bld_Tint-heating"],
                            "Categories1": ["single-family-households"],
                        }
                    )
                    # drop the single category so names match plotLabels (bld_Tint-heating_B...)
                    dm_ots.group_all("Categories1", inplace=True)
                    dm_ots = dm_ots.flattest()
                    for lev in range(4):
                        dm_fts = DM_lever["fts"][lev + 1].filter(
                            {
                                "Variables": ["bld_Tint-heating"],
                                "Categories1": ["single-family-households"],
                            }
                        )
                        dm_fts.group_all("Categories1", inplace=True)
                        dm_fts = dm_fts.flattest()
                        DM_clean[lev + 1] = dm_ots.copy()
                        DM_clean[lev + 1].append(dm_fts, dim="Years")
                case "lever_heating-efficiency":
                    dm_ots = dm_ots.filter({"Categories2": ["heat-pump"]})
                    dm_ots = dm_ots.flattest()
                    for lev in range(4):
                        dm_fts = DM_lever["fts"][lev + 1].filter(
                            {"Categories2": ["heat-pump"]}
                        )
                        dm_fts = dm_fts.flattest()
                        DM_clean[lev + 1] = dm_ots.copy()
                        DM_clean[lev + 1].append(dm_fts, dim="Years")
                case "lever_floor-intensity":
                    dm_ots = dm_ots.filter(
                        {"Variables": ["lfs_floor-intensity_space-cap"]}
                    )
                    for lev in range(4):
                        dm_fts = DM_lever["fts"][lev + 1].filter(
                            {"Variables": ["lfs_floor-intensity_space-cap"]}
                        )
                        DM_clean[lev + 1] = dm_ots.copy()
                        DM_clean[lev + 1].append(dm_fts, dim="Years")
                case "lever_passenger_modal-share":
                    dm_ots = dm_ots.flattest()
                    dm_ots.array = dm_ots.array * 100
                    for lev in range(4):
                        dm_fts = DM_lever["fts"][lev + 1].flattest()
                        dm_fts.array = dm_fts.array * 100
                        DM_clean[lev + 1] = dm_ots.copy()
                        DM_clean[lev + 1].append(dm_fts, dim="Years")
                case "lever_fuel-mix":
                    dm_ots.filter(
                        {
                            "Categories2": ["aviation", "road"],
                            "Categories1": ["biofuel"],
                        },
                        inplace=True,
                    )
                    # no historical biofuel aviation data (all NaN) -> treat as 0 %
                    dm_ots.array = np.nan_to_num(dm_ots.array)
                    dm_ots = dm_ots.flattest()
                    dm_ots.array = dm_ots.array * 100
                    for lev in range(4):
                        dm_fts = DM_lever["fts"][lev + 1]
                        dm_fts.filter(
                            {
                                "Categories2": ["aviation", "road"],
                                "Categories1": ["biofuel"],
                            },
                            inplace=True,
                        )
                        dm_fts = dm_fts.flattest()
                        dm_fts.array = dm_fts.array * 100
                        DM_clean[lev + 1] = dm_ots.copy()
                        DM_clean[lev + 1].append(dm_fts, dim="Years")
                case "lever_passenger_technology-share_new":
                    dm_ots_LDV = dm_ots.filter(
                        {
                            "Categories1": ["LDV"],
                            "Categories2": ["BEV", "PHEV-diesel", "PHEV-gasoline"],
                        }
                    )
                    dm_ots_aviation = dm_ots.filter(
                        {"Categories1": ["aviation"], "Categories2": ["BEV", "H2"]}
                    )
                    dm_ots_LDV = dm_ots_LDV.flattest()
                    dm_ots_aviation = dm_ots_aviation.flattest()
                    dm_ots_LDV.append(dm_ots_aviation, dim="Variables")
                    dm_ots = dm_ots_LDV
                    dm_ots.array = dm_ots.array * 100
                    for lev in range(4):
                        dm_fts = DM_lever["fts"][lev + 1]
                        dm_fts_LDV = dm_fts.filter(
                            {
                                "Categories1": ["LDV"],
                                "Categories2": ["BEV", "PHEV-diesel", "PHEV-gasoline"],
                            }
                        )
                        dm_fts_aviation = dm_fts.filter(
                            {"Categories1": ["aviation"], "Categories2": ["BEV", "H2"]}
                        )
                        dm_fts_LDV = dm_fts_LDV.flattest()
                        dm_fts_aviation = dm_fts_aviation.flattest()
                        dm_fts_LDV.append(dm_fts_aviation, dim="Variables")
                        dm_fts = dm_fts_LDV
                        dm_fts.array = dm_fts.array * 100
                        DM_clean[lev + 1] = dm_ots.copy()
                        DM_clean[lev + 1].append(dm_fts, dim="Years")
                case "lever_freight_technology-share_new":
                    # HDV zero-emission shares only (level 4 fts has extra all-zero HDV categories)
                    flt = {
                        "Categories1": ["HDVL", "HDVM", "HDVH"],
                        "Categories2": ["BEV", "FCEV"],
                    }
                    dm_ots = dm_ots.filter(flt).flattest()
                    dm_ots.array = dm_ots.array * 100
                    for lev in range(4):
                        dm_fts = DM_lever["fts"][lev + 1].filter(flt).flattest()
                        dm_fts.array = dm_fts.array * 100
                        DM_clean[lev + 1] = dm_ots.copy()
                        DM_clean[lev + 1].append(dm_fts, dim="Years")
                case "lever_passenger_veh-efficiency_new":
                    dm_ots.filter(
                        {
                            "Categories1": ["LDV"],
                            "Categories2": [
                                "BEV",
                                "FCEV",
                                "ICE-diesel",
                                "ICE-gas",
                                "ICE-gasoline",
                                "PHEV-diesel",
                                "PHEV-gasoline",
                            ],
                        },
                        inplace=True,
                    )
                    dm_ots = dm_ots.flattest()
                    dm_ots.array = dm_ots.array * 100
                    for lev in range(4):
                        dm_fts = DM_lever["fts"][lev + 1]
                        dm_fts.filter(
                            {
                                "Categories1": ["LDV"],
                                "Categories2": [
                                    "BEV",
                                    "FCEV",
                                    "ICE-diesel",
                                    "ICE-gas",
                                    "ICE-gasoline",
                                    "PHEV-diesel",
                                    "PHEV-gasoline",
                                ],
                            },
                            inplace=True,
                        )
                        dm_fts = dm_fts.flattest()
                        dm_fts.array = dm_fts.array * 100
                        DM_clean[lev + 1] = dm_ots.copy()
                        DM_clean[lev + 1].append(dm_fts, dim="Years")
                case "lever_pv-capacity" | "lever_onshore-wind-capacity":
                    # ots is national history only; fts canton rows are national-equivalent
                    # targets, so relabel ots to the fts country before appending
                    country = DM_lever["fts"][1].col_labels["Country"][0]
                    dm_ots = dm_ots.copy()
                    dm_ots.rename_col(
                        dm_ots.col_labels["Country"][0], country, "Country"
                    )
                    dm_ots = dm_ots.flattest()
                    for lev in range(4):
                        dm_fts = DM_lever["fts"][lev + 1].flattest()
                        DM_clean[lev + 1] = dm_ots.copy()
                        DM_clean[lev + 1].append(dm_fts, dim="Years")
                case _:
                    dm_ots = dm_ots.flattest()
                    for lev in range(4):
                        dm_fts = DM_lever["fts"][lev + 1].flattest()
                        DM_clean[lev + 1] = dm_ots.copy()
                        DM_clean[lev + 1].append(dm_fts, dim="Years")
        else:
            # If there is only one sublever - return it
            if len(dm_ots) == 1:
                match lever_name:
                    case "lever_ruminant-feed":
                        key = "ruminant-feed"
                        a, b = DM_lever["ots"][key], DM_lever["fts"][key]
                        # pickle nests this lever as a sublever, so return_lever_data swaps ots/fts
                        dm_ots_k, dm_fts_k = (b, a) if isinstance(a, dict) else (a, b)
                        dm_ots = dm_ots_k.flattest()
                        for lev in range(4):
                            DM_clean[lev + 1] = dm_ots.copy()
                            DM_clean[lev + 1].append(
                                dm_fts_k[lev + 1].flattest(), dim="Years"
                            )
                    case _:
                        key = next(iter(dm_ots))
                        dm_ots = dm_ots[key].flattest()
                        for lev in range(4):
                            dm_fts = DM_lever["fts"][key][lev + 1].flattest()
                            DM_clean[lev + 1] = dm_ots.copy()
                            DM_clean[lev + 1].append(dm_fts, dim="Years")
            else:
                match lever_name:
                    case "lever_heating-technology-fuel":
                        # Fossil share of the space-heating mix (hot-water sublever not shown)
                        key = "bld_heating-technology"

                        def fossil_share(dm):
                            dm = dm.filter(
                                {
                                    "Categories1": [
                                        "multi-family-households",
                                        "single-family-households",
                                    ],
                                    "Categories2": ["B", "F"],
                                    "Categories3": ["coal", "gas", "heating-oil"],
                                }
                            )
                            dm.group_all("Categories3", inplace=True)
                            dm.rename_col(
                                "bld_heating-mix", "bld_heating-mix-fossil", "Variables"
                            )
                            dm = dm.flattest()
                            dm.array = dm.array * 100
                            return dm

                        dm_ots = fossil_share(dm_ots[key])
                        for lev in range(4):
                            DM_clean[lev + 1] = dm_ots.copy()
                            DM_clean[lev + 1].append(
                                fossil_share(DM_lever["fts"][key][lev + 1]), dim="Years"
                            )
                    case "lever_building-renovation-rate":
                        key = "bld_renovation-rate"
                        dm_ots = dm_ots[key].flattest()
                        dm_ots.array = dm_ots.array * 100
                        for lev in range(4):
                            dm_fts = DM_lever["fts"][key][lev + 1].flattest()
                            dm_fts.array = dm_fts.array * 100
                            DM_clean[lev + 1] = dm_ots.copy()
                            DM_clean[lev + 1].append(dm_fts, dim="Years")
                    case _:
                        print(
                            f"The lever {lever_name} controls more than one variable and cannot be plotted"
                        )

    return DM_clean

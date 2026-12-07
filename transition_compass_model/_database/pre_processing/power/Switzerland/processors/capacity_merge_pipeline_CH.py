import numpy as np


def run(
    dm_capacity,
    dm_capacity_oilgas_ots,
    dm_capacity_waste_ots,
    dm_capacity_nuclear,
    dm_capacity_hydro_ots,
    dm_capacity_PV_wind_ots,
    years_ots,
    years_fts,
):
    # SECTION - Group Capacities
    dm_CH = dm_capacity_oilgas_ots.filter({"Country": ["Switzerland"]})
    dm_CH.append(
        dm_capacity_waste_ots.filter(
            {"Country": ["Switzerland"], "Variables": ["pow_capacity-Pmax"]}
        ),
        dim="Categories1",
    )
    dm_CH.append(
        dm_capacity_nuclear.filter({"Country": ["Switzerland"], "Years": years_ots}),
        dim="Categories1",
    )
    dm_CH.append(
        dm_capacity_hydro_ots.filter({"Country": ["Switzerland"], "Years": years_ots}),
        dim="Categories1",
    )
    dm_CH.append(
        dm_capacity_PV_wind_ots.filter(
            {"Country": ["Switzerland"], "Years": years_ots}
        ),
        dim="Categories1",
    )

    # SECTION - Split Gas into Gas-CC and Gas-GS based on Nexus-e
    # Gas is originally Symple Cycle
    dm_CH.rename_col("Gas", "GasSC", dim="Categories1")
    # But in recent years it becomes combined Cycle
    for yr in dm_CH.col_labels["Years"]:
        dm_CH["Switzerland", yr, "pow_capacity-Pmax", "GasSC"] = (
            dm_CH["Switzerland", yr, "pow_capacity-Pmax", "GasSC"]
            - dm_capacity["Switzerland", yr, "pow_capacity-Pmax", "GasCC"]
        )
    dm_tmp = dm_capacity.filter(
        {
            "Country": ["Switzerland"],
            "Years": years_ots,
            "Variables": ["pow_capacity-Pmax"],
            "Categories1": ["GasCC"],
        }
    )
    dm_CH.append(dm_tmp, dim="Categories1")

    # SECTION - Merge OTS capacity and FTS capacity in CH
    missing_ots_cat = list(
        set(dm_capacity.col_labels["Categories1"])
        - set(dm_CH.col_labels["Categories1"])
    )

    dm_CH.add(0, dummy=True, dim="Categories1", col_label=missing_ots_cat)
    dm_CH.sort("Categories1")
    dm_capacity.sort("Categories1")
    # Nexus-e only gives the trend: scale its fts so it starts from the real base year.
    # Existing-fleet techs only (PV/wind fts are potentials, nuclear follows reactors).
    baseyear = years_ots[-1]
    for cat in ["Dam", "RoR", "Pump-Open", "Waste"]:
        nexuse_base = dm_capacity["Switzerland", baseyear, "pow_capacity-Pmax", cat]
        if not nexuse_base > 0:
            raise ValueError(f"Nexus-e has no {baseyear} capacity for {cat}")
        factor = dm_CH["Switzerland", baseyear, "pow_capacity-Pmax", cat] / nexuse_base
        for yr in years_fts:
            dm_capacity["Switzerland", yr, "pow_capacity-Pmax", cat] *= factor
    for yr in dm_CH.col_labels["Years"]:
        dm_capacity["Switzerland", yr, "pow_capacity-Pmax", :] = dm_CH[
            "Switzerland", yr, "pow_capacity-Pmax", :
        ]
    # Avoid a discontinuity in the first forecast year (especially in PV)
    dm_capacity["Switzerland", years_fts[0], "pow_capacity-Pmax", :] = np.nan
    dm_capacity.fill_nans("Years")

    # SECTION - Add installed capacity to pickle
    dm_capacity.add(
        np.nan,
        dim="Variables",
        col_label="pow_existing-capacity",
        dummy=True,
        unit="MW",
    )
    for yr in years_ots:
        dm_capacity["Switzerland", yr, "pow_existing-capacity", :] = dm_capacity[
            "Switzerland", yr, "pow_capacity-Pmax", :
        ]
    dm_capacity.fill_nans("Years")
    for yr in years_fts:
        dm_capacity["Switzerland", yr, "pow_existing-capacity", :] = np.minimum(
            dm_capacity["Switzerland", yr, "pow_existing-capacity", :],
            dm_capacity["Switzerland", yr, "pow_capacity-Pmax", :],
        )

    return dm_capacity


def canton_shares(dm_src, name_to_code, years):
    # Real canton share of the Swiss Pmax per tech and year, keyed by Nexus-e canton code
    dm = dm_src.filter({"Years": years, "Variables": ["pow_capacity-Pmax"]})
    dm.drop(dim="Country", col_label="Switzerland")
    names = list(dm.col_labels["Country"])
    codes = [name_to_code.get(n, n) for n in names]
    unknown = [n for n, c in zip(names, codes) if len(c) != 2]
    if unknown:
        raise ValueError(f"No canton code for: {unknown}")
    dm.rename_col(names, codes, dim="Country")
    dm.normalise(dim="Country", inplace=True)
    dm.array = np.nan_to_num(dm.array)
    return dm


# Share categories that cover several dm_capacity categories (no CC/SC split by canton)
SHARE_CATEGORIES = {"Gas": ["GasCC", "GasSC"]}


def redistribute_by_canton(dm_capacity, dm_shares, baseyear):
    # SECTION - Redistribute Swiss capacity-Pmax and existing-capacity by Canton
    # Canton = real canton share x Swiss value. Years a share does not cover (fts) hold
    # its base-year share. Techs with no share (Nexus-e-only, 0 in ots) get 0.
    dm_capacity_CH = dm_capacity.filter({"Country": ["Switzerland"]})
    dm_capacity.drop(dim="Country", col_label="Switzerland")
    # Nexus-e has no rows for cantons without big plants (e.g. AI, NE): add them.
    all_cntrs = {c for dm_share in dm_shares for c in dm_share.col_labels["Country"]}
    missing = sorted(all_cntrs - set(dm_capacity.col_labels["Country"]))
    if missing:
        dm_capacity.add(0, dim="Country", col_label=missing, dummy=True)
        dm_capacity.sort("Country")
    dm_capacity.array[...] = 0
    cntrs = dm_capacity.col_labels["Country"]
    years = dm_capacity.col_labels["Years"]
    idx = dm_capacity.idx
    for dm_share in dm_shares:
        share_years = dm_share.col_labels["Years"]
        yr_pos = [share_years.index(y if y in share_years else baseyear) for y in years]
        for cat_share in dm_share.col_labels["Categories1"]:
            share = np.zeros((len(cntrs), len(years)))
            for i, cntr in enumerate(cntrs):
                if cntr in dm_share.col_labels["Country"]:
                    share[i] = dm_share[cntr, :, "pow_capacity-Pmax", cat_share][yr_pos]
            for cat in SHARE_CATEGORIES.get(cat_share, [cat_share]):
                for var in dm_capacity.col_labels["Variables"]:
                    v, c = idx[var], idx[cat]
                    dm_capacity.array[:, :, v, c] = (
                        share * dm_capacity_CH.array[0, :, v, c]
                    )
    dm_capacity.array = np.nan_to_num(dm_capacity.array)

    dm_capacity.append(dm_capacity_CH, dim="Country")

    return dm_capacity


def apply_potential_share(dm_capacity, category, potential_by_code, years_fts):
    # Canton fts Pmax = canton share of the national potential x Swiss Pmax.
    # compute_cantonal_capacity (model/energy/workflows.py) splits new capacity of this
    # category by that Pmax share. ots years and existing capacity stay real.
    total = sum(potential_by_code.values())
    for cntr in dm_capacity.col_labels["Country"]:
        if cntr == "Switzerland":
            continue
        share = potential_by_code[cntr] / total
        for yr in years_fts:
            dm_capacity[cntr, yr, "pow_capacity-Pmax", category] = (
                share * dm_capacity["Switzerland", yr, "pow_capacity-Pmax", category]
            )
    return dm_capacity

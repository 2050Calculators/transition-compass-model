"""Compare buildings-sector GHG emissions per capita across all cantons.

Runs climate -> lifestyles -> buildings for every canton (+ Switzerland) in one go
and writes two interactive plotly charts over START_YEAR to the base year:
  1. buildings emissions per capita [t CO2e/cap]
  2. the same, normalised to 1 in START_YEAR

--climate typical replaces the weather input to buildings (the degree-day table: HDD,
CDD and day counts at every base temperature) with one typical year -- the Swiss mean
over TYPICAL_PERIOD -- for every canton and every year, removing weather differences
across cantons and years. Air-conditioning uptake is derived from the same table inside
buildings, so it becomes typical too.

Set SCOPE = "residential" at the top of the file to plot households only (no services).
Set CLIMATE = "typical" at the top of the file to get the typical climate without
passing --climate (handy when running from an IDE); --climate still overrides it.

Usage (from the repo root):
    uv run python scripts/buildings_emissions_per_capita_cantons.py \
        [--climate actual|typical] [--out DIR]   (default DIR: scripts/output/)
"""

import argparse
import logging
import math
import os
import pickle

import pandas as pd
import plotly.graph_objects as go

from transition_compass_model.model.buildings_module import buildings
from transition_compass_model.model.climate_module import climate
from transition_compass_model.model.common.auxiliary_functions import (
    filter_country_and_load_data_from_pickles,
)
from transition_compass_model.model.common.config_loader import load_lever_config
from transition_compass_model.model.common.interface_class import Interface
from transition_compass_model.model.lifestyles_module import lifestyles

YEARS_SETTING = [1990, 2025, 2030, 2050, 5]  # same as interactions_localrun
START_YEAR = 2000  # first plotted year and base of the normalised chart
SECTORS = ["climate", "lifestyles", "buildings"]
# Default weather: "actual" = canton/year weather, "typical" = one Swiss typical year
# everywhere. The --climate command-line option overrides this.
CLIMATE = "typical"
# Which emissions to plot: "all" = residential + services, "residential" = households
# only (space heating + hot water; appliances/cooking are not in the buildings total).
SCOPE = "residential"
EMI_VARS = {
    "all": ["bld_emissions-CO2e"],
    "residential": [
        "bld_CO2-emissions_residential_heating",
        "bld_CO2-emissions_residential_hot-water",
    ],
}
POP_VAR = "lfs_population_total"
REFERENCE = "Switzerland"
TYPICAL_PERIOD = (1991, 2020)  # climate normal period
# Default folder for the HTML plots (git-ignored), next to this script.
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def available_countries():
    """All Country labels present in the buildings input pickle."""
    import transition_compass_model

    path = os.path.join(
        os.path.dirname(transition_compass_model.__file__),
        "_database/data/datamatrix/buildings.pickle",
    )
    with open(path, "rb") as f:
        data = pickle.load(f)

    def first_dm(x):
        if isinstance(x, dict):
            for v in x.values():
                dm = first_dm(v)
                if dm is not None:
                    return dm
            return None
        return x

    return list(first_dm(data).col_labels["Country"])


def to_long(out, var):
    """Return a Country x Years table of `var` from a DataMatrix or DataFrame output."""
    if isinstance(out, pd.DataFrame):
        col = next(c for c in out.columns if c.split("[")[0] == var)
        df = out[["Country", "Years", col]].rename(columns={col: "value"})
    else:  # DataMatrix
        dm = (
            out.filter({"Variables": [var]})
            if var in out.col_labels["Variables"]
            else None
        )
        if dm is None:
            raise KeyError(f"{var} not in {out.col_labels['Variables']}")
        df = dm.write_df()
        col = next(c for c in df.columns if c.split("[")[0] == var)
        df = df[["Country", "Years", col]].rename(columns={col: "value"})
    df["Years"] = df["Years"].astype(int)
    return df.pivot(index="Years", columns="Country", values="value")


def apply_typical_climate(DM_clm, logger):
    """Overwrite the degree-day table with the Swiss mean over TYPICAL_PERIOD (in place)."""
    dm_dd = DM_clm["degree-days"]  # Country x Years x Variables x Tb
    years = [
        y
        for y in dm_dd.col_labels["Years"]
        if TYPICAL_PERIOD[0] <= y <= TYPICAL_PERIOD[1]
    ]
    idx = dm_dd.idx
    i_years = [idx[y] for y in years]
    typical = dm_dd.array[idx[REFERENCE], i_years].mean(axis=0)  # Variables x Tb
    dm_dd.array[:, :] = typical
    for var in dm_dd.col_labels["Variables"]:
        for tb in ("15", "24"):
            if tb in idx:
                logger.info(
                    f"Typical climate: {var} @ {tb} C = "
                    f"{typical[idx[var], idx[tb]]:.1f} {dm_dd.units[var]}"
                )


def run_model(countries, climate_mode, logger):
    """Same order as interactions.runner, with an optional climate override."""
    lever_setting = {k: math.floor(v) for k, v in load_lever_config().items()}
    DM_input = filter_country_and_load_data_from_pickles(
        country_list=countries, modules_list=SECTORS
    )
    interface = Interface()
    TPE = {}
    TPE["climate"] = climate(
        lever_setting, YEARS_SETTING, DM_input["climate"], interface
    )
    if climate_mode == "typical":
        apply_typical_climate(interface.get_link("climate", "buildings"), logger)
    TPE["lifestyles"] = lifestyles(
        lever_setting, YEARS_SETTING, DM_input["lifestyles"], interface
    )
    TPE["buildings"], _ = buildings(
        lever_setting, YEARS_SETTING, DM_input["buildings"], interface
    )
    return TPE


def line_figure(table, title, yaxis_title, ref_line=None):
    fig = go.Figure()
    cantons = sorted(c for c in table.columns if c != REFERENCE)
    for c in cantons:
        fig.add_trace(
            go.Scatter(
                x=table.index,
                y=table[c],
                mode="lines",
                name=c,
                line={"width": 1.5},
                hovertemplate=f"{c}<br>%{{x}}: %{{y:.3f}}<extra></extra>",
            )
        )
    if REFERENCE in table.columns:
        fig.add_trace(
            go.Scatter(
                x=table.index,
                y=table[REFERENCE],
                mode="lines",
                name=REFERENCE,
                line={"width": 4, "color": "black"},
                hovertemplate=f"{REFERENCE}<br>%{{x}}: %{{y:.3f}}<extra></extra>",
            )
        )
    if ref_line is not None:
        fig.add_hline(y=ref_line, line_dash="dot", line_color="grey")
    fig.update_layout(
        title=title,
        xaxis_title="Year",
        yaxis_title=yaxis_title,
        template="plotly_white",
        hovermode="closest",
        height=700,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", default=OUT_DIR, help="output directory for the HTML plots"
    )
    parser.add_argument(
        "--climate",
        choices=["actual", "typical"],
        default=CLIMATE,
        help="actual: canton/year weather; typical: one Swiss typical year everywhere",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger = logging.getLogger(__name__)

    countries = available_countries()
    logger.info(f"Running {SECTORS} for {len(countries)} regions")
    TPE = run_model(countries, args.climate, logger)

    hist = range(START_YEAR, YEARS_SETTING[1] + 1)
    emi_mt = sum(to_long(TPE["buildings"], v) for v in EMI_VARS[SCOPE]).loc[hist]
    pop = to_long(TPE["lifestyles"], POP_VAR).loc[hist]

    per_cap = emi_mt * 1e6 / pop  # t CO2e per inhabitant
    index_base = per_cap / per_cap.loc[START_YEAR]

    os.makedirs(args.out, exist_ok=True)
    tag = "" if args.climate == "actual" else "_typical-climate"
    if SCOPE == "residential":
        tag = "_residential" + tag
    label = "Residential buildings" if SCOPE == "residential" else "Buildings"
    note = (
        ""
        if args.climate == "actual"
        else f" -- typical climate (CH mean {TYPICAL_PERIOD[0]}-{TYPICAL_PERIOD[1]})"
    )
    f1 = os.path.join(args.out, f"buildings_emissions_per_capita{tag}.html")
    f2 = os.path.join(
        args.out, f"buildings_emissions_per_capita_index{START_YEAR}{tag}.html"
    )
    line_figure(
        per_cap,
        f"{label} GHG emissions per capita (historical){note}",
        "t CO2e / capita",
    ).write_html(f1)
    line_figure(
        index_base,
        f"{label} GHG emissions per capita, {START_YEAR} = 1{note}",
        f"index ({START_YEAR} = 1)",
        ref_line=1,
    ).write_html(f2)

    y0, y1 = START_YEAR, YEARS_SETTING[1]
    summary = pd.DataFrame(
        {
            f"{y0} [t/cap]": per_cap.loc[y0],
            f"{y1} [t/cap]": per_cap.loc[y1],
            "change [%]": (index_base.loc[y1] - 1) * 100,
        }
    ).sort_values(f"{y1} [t/cap]", ascending=False)
    print(summary.round(2).to_string())
    print(f"\nPlots written to:\n  {os.path.abspath(f1)}\n  {os.path.abspath(f2)}")


if __name__ == "__main__":
    main()

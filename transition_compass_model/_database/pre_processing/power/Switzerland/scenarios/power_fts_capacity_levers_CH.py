import io
import os
import zipfile

import numpy as np
import pandas as pd

from transition_compass_model.model.common.data_matrix_class import DataMatrix
from transition_compass_model.model.energy.workflows import PMAX_SHARE_CATEGORIES

# EP2050+ Technischer Bericht data tables (same zip the transport preprocessing reads).
EP2050_TABLES_ZIP = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "../../../transport/Switzerland/data/EP2050_tables.zip",
)
EP2050_KAP8_FILE = "EP2050+_TechnsicherBericht_DatenAbbildungen_Kap 8_2022-04-12.xlsx"
# Abb. 178: Stromerzeugung neuer erneuerbarer Energien - Szenario ZERO Basis, Strategievariante
# «ausgeglichene Jahresbilanz 2050», in TWh
EP2050_RENEWABLES_SHEET = "Abb. 178"

# dm_capacity Category1 -> row label in Abb. 178
EP2050_RENEWABLE_LABELS = {
    "WindOn": "Windenergie",
    "PV-roof": "Photovoltaik",
}

# Number of last ots years over which the local capacity factor is averaged (smooths out
# good/bad wind and sun years).
CAPACITY_FACTOR_N_YEARS = 5

# lever name -> dm_capacity Category1
lever_categories = {
    "nuclear-capacity": "Nuclear",
    "onshore-wind-capacity": "WindOn",
    "pv-capacity": "PV-roof",
}

lever_var = "pow_capacity-lever-max"

# Cantonal 2050 electricity production targets (GWh/yr) by technology (dm_capacity
# Categories1), turned into per-canton capacity lever rows (MW) by
# add_canton_lever_rows. Only 2050 is used: the energy model solves the end year only.
# Schwyz PV: 86 GWh (2026), 153 GWh (2030), 591 GWh (2050); reference 2021 = 49.5 GWh.
# Source: Kanton Schwyz, Umweltdepartement, Amt fuer Umwelt und Energie (AfU),
# "Energie- und Klimaplanung 2023+", table on pp. 26-27.
# Schwyz wind: 65 GWh (2050), same source.
CANTON_PRODUCTION_TARGETS_GWH = {"PV-roof": {"Schwyz": 591}, "WindOn": {"Schwyz": 65}}

# Plateau targets are rounded to the nearest whole GW *before* flooring the curve with
# them, so the whole floored portion of the curve lands on a value the pyomo model's
# number_of_units constraint ([Eq. 1.7] in ses_pyomo.py) can actually represent: F_Mult must
# be an exact integer multiple of ref_size["NUCLEAR"], which is 1 GW in ses_main.json - a
# coarse unit for two non-uniform real plants (1.010 + 1.233 GW). Rounding only the last
# (endyr) point instead would leave a false dip/jump right at 2050, since years before it
# never touch the pyomo model and would otherwise keep the exact, un-rounded real-world MW
# figure. !FIXME: keep this in sync with ref_size["NUCLEAR"] in ses_main.json if that ever
# changes.
NUCLEAR_REF_SIZE_MW = 1000


def round_to_ref_size(value_mw, ref_size_mw):
    if ref_size_mw <= 0:
        return value_mw
    return round(value_mw / ref_size_mw) * ref_size_mw


def _lever_dm(country, year, category, value_mw):
    dm_lever = DataMatrix(
        col_labels={
            "Country": [country],
            "Years": [year],
            "Variables": [lever_var],
            "Categories1": [category],
        },
        units={lever_var: "MW"},
    )
    dm_lever.array[:] = value_mw
    return dm_lever


def _lever_dm_series(country, years, category, values_mw):
    dm_lever = DataMatrix(
        col_labels={
            "Country": [country],
            "Years": list(years),
            "Variables": [lever_var],
            "Categories1": [category],
        },
        units={lever_var: "MW"},
    )
    dm_lever.array = np.array(values_mw, dtype=float).reshape(1, len(years), 1, 1)
    return dm_lever


def extract_EP2050_production_TWh(label, year):
    # Read one technology's electricity production (TWh) for one year from EP2050+ Abb. 178
    # (ZERO Basis). The sheet layout is a figure export, so rows are located by label
    # rather than by fixed position.
    with zipfile.ZipFile(EP2050_TABLES_ZIP) as zip_ref:
        xlsx_bytes = zip_ref.read(EP2050_KAP8_FILE)
    df = pd.read_excel(
        io.BytesIO(xlsx_bytes), sheet_name=EP2050_RENEWABLES_SHEET, header=None
    )

    header_row = next(
        row for _, row in df.iterrows() if year in row.values and 2000 in row.values
    )
    year_col = header_row[header_row == year].index[0]
    label_col = df.apply(lambda col: (col == label).any())
    if label_col.sum() != 1:
        raise ValueError(
            f"'{label}' not found exactly once in {EP2050_RENEWABLES_SHEET}"
        )
    value_row = df[df[label_col.idxmax()] == label].iloc[0]
    return float(value_row[year_col])


def local_capacity_factor(dm_capacity, dm_production, category, years_ots):
    # Swiss observed capacity factor = production / (mid-year installed capacity * 8760 h),
    # averaged over the last ots years. Mid-year capacity (mean of the end of the previous
    # and the current year) matters for fast-growing PV (~35%/yr): dividing by year-end
    # capacity biases the factor low. Production and capacity are both BFE "Netz+Insel"
    # totals, so PV self-consumption is included in both.
    cf = []
    for year in years_ots[-CAPACITY_FACTOR_N_YEARS:]:
        cap_mid_mw = 0.5 * (
            dm_capacity["Switzerland", year - 1, "pow_existing-capacity", category]
            + dm_capacity["Switzerland", year, "pow_existing-capacity", category]
        )
        prod_mwh = dm_production["Switzerland", year, "pow_production", category] * 1e6
        cf.append(prod_mwh / (cap_mid_mw * 8760))
    return float(np.mean(cf))


def run(dm_capacity, dm_production, reactor_list, years_ots, years_fts):
    # ots/fts structure matching the rest of the codebase (e.g. transport_preprocessing_CH.py):
    # DM["ots"][lever] = real historical value, DM["fts"][lever][level] = one DataMatrix per
    # lever level (1-4). Unlike other sectors, the pyomo energy model only ever produces a
    # single endyr snapshot, so each fts-level DataMatrix holds Years=[endyr] only, not a full
    # 2025-2050 series.
    endyr = years_fts[-1]

    DM_ots = dict()
    DM_fts = dict()
    for lever_name, category in lever_categories.items():
        dm_ots_lever = dm_capacity.filter(
            {
                "Country": ["Switzerland"],
                "Years": years_ots,
                "Variables": ["pow_existing-capacity"],
                "Categories1": [category],
            }
        )
        dm_ots_lever.rename_col("pow_existing-capacity", lever_var, dim="Variables")
        DM_ots[lever_name] = dm_ots_lever

    # Nuclear: never a straight-line fit between 2025 and 2050, always a step function, for
    # every lever level. Beznau1/2 retire on their real, known end-of-life dates (already in
    # Nexus-e's own Pmax forecast). Gosgen and Liebstadt have no announced closure date (Swiss
    # law does not impose a fixed operating-license limit on existing reactors), so their fate
    # is a genuine scenario choice, encoded as 4 distinct real-world states rather than a
    # smooth ramp:
    # 1 = Nexus-e's own forecast as-is (full phase-out, reaching 0 by 2045 - BAU)
    # 2 = Gosgen also retires, Liebstadt keeps running (floored at Liebstadt's Pmax)
    # 3 = both Gosgen and Liebstadt keep running, no new build (floored at their combined Pmax)
    # 4 = same as 3, plus ~2 GW of new nuclear active right at endyr (a step at the very last
    #     year, not a ramp - loosely based on an ETH study)
    # !FIXME: confirm the assumed Gosgen/Liebstadt retirement narrative for levels 1/2 (there is
    # no real announced date to anchor them to), and whether the level-4 new-build figure is
    # additive on top of the existing fleet (assumed here) or a replacement total.
    nuclear_liebstadt_mw = round_to_ref_size(
        reactor_list["Liebstadt"]["Pmax"], NUCLEAR_REF_SIZE_MW
    )
    nuclear_both_raw_mw = (
        reactor_list["Gosgen"]["Pmax"] + reactor_list["Liebstadt"]["Pmax"]
    )
    nuclear_both_mw = round_to_ref_size(nuclear_both_raw_mw, NUCLEAR_REF_SIZE_MW)
    nuclear_new_build_mw = 2000
    nuclear_both_new_mw = round_to_ref_size(
        nuclear_both_raw_mw + nuclear_new_build_mw, NUCLEAR_REF_SIZE_MW
    )

    dm_nuclear_raw = dm_capacity.filter(
        {
            "Country": ["Switzerland"],
            "Years": years_fts,
            "Variables": ["pow_capacity-Pmax"],
            "Categories1": ["Nuclear"],
        }
    )
    nuclear_raw_curve = dm_nuclear_raw.array.reshape(len(years_fts))

    nuclear_level_curves = {
        1: nuclear_raw_curve,
        2: np.maximum(nuclear_raw_curve, nuclear_liebstadt_mw),
        3: np.maximum(nuclear_raw_curve, nuclear_both_mw),
    }
    # Level 4: same floor as level 3 through 2045, then a step up to the (rounded) new-build
    # total right at endyr - a step, not a ramp.
    nuclear_level_curves[4] = nuclear_level_curves[3].copy()
    nuclear_level_curves[4][-1] = nuclear_both_new_mw

    DM_fts["nuclear-capacity"] = {
        level: _lever_dm_series("Switzerland", years_fts, "Nuclear", curve)
        for level, curve in nuclear_level_curves.items()
    }

    # Wind/PV: level 1 = today's installed capacity (no further deployment), level 4 =
    # EP2050+ ZERO Basis deployment, levels 2/3 linearly interpolated. The energy model
    # deploys exactly the chosen level (f_min = f_max, see apply_power_capacity_levers in
    # model/energy/workflows.py). Only endyr matters here (no decommissioning story to
    # preserve), so a single-point fts DataMatrix is enough.
    # EP2050+ publishes wind/PV as production (Abb. 178, TWh), not capacity, so level 4 is
    # that production divided by the local capacity factor. Nexus-e's Pmax (11.9 GW wind,
    # 47 GW PV) is far above EP2050+ and is no longer used for the levers.
    # Note: the model's own capacity factors (c_p_t in ses_main.json: WIND ~0.23, PV ~0.11)
    # are slightly higher than the local ones (~0.20, ~0.10), so the solved production at
    # level 4 ends up a bit above EP2050+'s figures.
    for lever_name in ["onshore-wind-capacity", "pv-capacity"]:
        category = lever_categories[lever_name]
        level1_value = dm_capacity[
            "Switzerland", endyr, "pow_existing-capacity", category
        ]
        ep2050_twh = extract_EP2050_production_TWh(
            EP2050_RENEWABLE_LABELS[category], endyr
        )
        cf = local_capacity_factor(dm_capacity, dm_production, category, years_ots)
        level4_value = ep2050_twh * 1e6 / (cf * 8760)
        print(
            f"  {lever_name}: EP2050+ {ep2050_twh:.3f} TWh, local CF {cf:.3f} "
            f"-> level 4 = {level4_value:.0f} MW"
        )
        DM_fts[lever_name] = {
            level: _lever_dm(
                "Switzerland",
                endyr,
                category,
                level1_value + (level - 1) / 3 * (level4_value - level1_value),
            )
            for level in [1, 2, 3, 4]
        }

    add_canton_lever_rows(DM_fts, dm_capacity, dm_production, years_ots, endyr)

    return DM_ots, DM_fts


def add_canton_lever_rows(DM_fts, dm_capacity, dm_production, years_ots, endyr):
    # Each canton gets its own row in the wind/PV levers, holding a national-equivalent
    # capacity (MW): the national value that compute_cantonal_capacity (energy
    # workflows.py) splits back into the canton's target, using the canton's fixed
    # base-year share. Cantons without a target copy the national levels.
    baseyear = years_ots[-1]
    cantons = [c for c in dm_capacity.col_labels["Country"] if c != "Switzerland"]
    for lever_name in ["onshore-wind-capacity", "pv-capacity"]:
        category = lever_categories[lever_name]
        national = {
            lev: DM_fts[lever_name][lev][0, endyr, lever_var, category]
            for lev in range(1, 5)
        }
        targets = CANTON_PRODUCTION_TARGETS_GWH.get(category, {})
        ch_base = dm_capacity[
            "Switzerland", baseyear, "pow_existing-capacity", category
        ]
        for canton in cantons:
            levels = dict(national)
            if canton in targets:
                cf = local_capacity_factor(
                    dm_capacity, dm_production, category, years_ots
                )
                canton_mw = targets[canton] * 1e3 / (cf * 8760)  # GWh -> MW
                canton_base = dm_capacity[
                    canton, baseyear, "pow_existing-capacity", category
                ]
                if category in PMAX_SHARE_CATEGORIES:
                    # Same share compute_cantonal_capacity uses for this tech.
                    share = (
                        dm_capacity[canton, endyr, "pow_capacity-Pmax", category]
                        / dm_capacity[
                            "Switzerland", endyr, "pow_capacity-Pmax", category
                        ]
                    )
                else:
                    share = canton_base / ch_base
                national_eq = ch_base + (canton_mw - canton_base) / share
                # Your rule: the target replaces the closest of levels 2-4.
                level = min([2, 3, 4], key=lambda lev: abs(national[lev] - national_eq))
                levels[level] = national_eq
                if any(levels[lev] > levels[lev + 1] for lev in range(1, 4)):
                    raise ValueError(
                        f"{canton} {lever_name} levels not rising: {levels}"
                    )
                print(
                    f"  {canton} {category}: production target {targets[canton]} GWh/yr -> "
                    f"{canton_mw:.0f} MW in canton -> {national_eq:.0f} MW national "
                    f"equivalent, level {level}"
                )
            for lev in range(1, 5):
                DM_fts[lever_name][lev].add(
                    float(levels[lev]), dim="Country", col_label=canton, dummy=True
                )
                if canton not in targets:
                    assert (
                        DM_fts[lever_name][lev][canton, endyr, lever_var, category]
                        == national[lev]
                    )

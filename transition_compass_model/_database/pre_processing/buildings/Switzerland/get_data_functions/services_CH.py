import os
import pickle

import numpy as np
import pandas as pd

from transition_compass_model._database.pre_processing.api_routines_CH import (
    get_data_api_CH,
)
from transition_compass_model.model.common.auxiliary_functions import (
    dm_add_missing_variables,
    rename_cantons,
)
from transition_compass_model.model.common.data_matrix_class import DataMatrix

# Infras, TEP, Prognos, 2021. Analyse des schweizerischen Energieverbrauchs 2000–2020 - Auswertung nach Verwendungszwecken.
# Table 26 - Endenergieverbrauch im Dienstleistungssektor nach Verwendungszwecken Entwicklung von 2000 bis 2020, in PJ, inkl. Landwirtschaft
# Final energy consumption in the service sector by purpose Development from 2000 to 2020, in PJ, incl. agriculture
# https://www.bfe.admin.ch/bfe/de/home/versorgung/statistik-und-geodaten/energiestatistiken/energieverbrauch-nach-verwendungszweck.exturl.html/aHR0cHM6Ly9wdWJkYi5iZmUuYWRtaW4uY2gvZGUvcHVibGljYX/Rpb24vZG93bmxvYWQvMTA2OTM%3D.html&ved=2ahUKEwiC4OjJvpGOAxWexgIHHdyFGVMQFnoECB0QAQ&usg=AOvVaw1a9deGMbwSdNvV0aVLEBPj
PROGNOS_SERVICES_EUD_PJ = {
    "space-heating": {
        2000: 82.1,
        2014: 67.1,
        2015: 73.2,
        2016: 77.3,
        2017: 75.0,
        2018: 67.0,
        2019: 69.7,
        2020: 65.9,
    },
    "hot-water": {
        2000: 12.7,
        2014: 12.1,
        2015: 12.1,
        2016: 12.0,
        2017: 12.0,
        2018: 12.0,
        2019: 11.9,
        2020: 11.9,
    },
    "process-heat": {
        2000: 2.3,
        2014: 2.5,
        2015: 2.5,
        2016: 2.5,
        2017: 2.5,
        2018: 2.6,
        2019: 2.7,
        2020: 2.2,
    },
    "lighting": {
        2000: 16.8,
        2014: 17.0,
        2015: 17.0,
        2016: 17.0,
        2017: 17.0,
        2018: 16.9,
        2019: 16.8,
        2020: 15.9,
    },
    "HVAC and building tech": {
        2000: 11.2,
        2014: 13.8,
        2015: 15.0,
        2016: 15.1,
        2017: 15.5,
        2018: 15.5,
        2019: 15.8,
        2020: 15.0,
    },
    "ICT and entertainment media": {
        2000: 6.1,
        2014: 6.9,
        2015: 6.9,
        2016: 6.9,
        2017: 6.9,
        2018: 7.0,
        2019: 7.0,
        2020: 6.8,
    },
    "Drives and processes": {
        2000: 14.4,
        2014: 16.1,
        2015: 16.0,
        2016: 16.0,
        2017: 15.9,
        2018: 16.1,
        2019: 16.2,
        2020: 15.7,
    },
    "Other": {
        2000: 4.0,
        2014: 4.3,
        2015: 4.4,
        2016: 4.4,
        2017: 4.3,
        2018: 4.4,
        2019: 4.3,
        2020: 4.1,
    },
    "Total": {
        2000: 149.7,
        2014: 139.7,
        2015: 147.2,
        2016: 151.2,
        2017: 149.2,
        2018: 141.5,
        2019: 144.4,
        2020: 137.5,
    },
}

# EP2050+ services workbook (BFE publication 10441, extracted into data/EP2050_sectors/)
EP2050_SERVICES_WORKBOOK = (
    "../data/EP2050_sectors/EP2050+_Szenarienergebnisse_Details_Nachfragesektoren/"
    "EP2050+_Detailergebnisse 2020-2060_Dienstleistung_alle Szenarien_2022-10-20.xlsx"
)

# EP2050+ heating-system labels (Dienstleistung, Tabelle 02-02) -> heating-mix group
EP2050_SERVICES_MIX_GROUPS = {
    "Heizöl": "heating-oil",
    "Gas*": "gas",
    "Holz": "wood",
    "Strom": "electricity",
    "Wärmepumpen": "heat-pump",
    "Fernwärme/Nahwärme": "district-heating",
    "sonstige/keine Heizung": "other",
}

# Model heating technology -> heating-mix group
MODEL_TECH_TO_MIX_GROUP = {
    "heating-oil": "heating-oil",
    "gas": "gas",
    "wood": "wood",
    "electricity": "electricity",
    "heat-pump": "heat-pump",
    "district-heating": "district-heating",
    "coal": "other",
    "solar": "other",
    "other-tech": "other",
}


def extract_services_heating_mix_EP2050(workbook):
    """EP2050+ heating mix of services buildings built before 2010 (ZERO Basis).

    Dienstleistung, sheet "02 Beheizungsstruktur", Tabelle 02-02: share of heating
    systems ("Anteile Anlagen"), 2000-2060. Returns a DataFrame Years x heating-mix
    group (see EP2050_SERVICES_MIX_GROUPS); tiny negative values in the source are set
    to 0 and each year sums to 1.
    """
    df = pd.read_excel(workbook, sheet_name="02 Beheizungsstruktur", header=None)
    col1 = df.iloc[:, 1].astype(str).str.strip()
    start = col1.index[col1.str.startswith("Tabelle 02-02")][0]
    head = next(i for i in df.index[df.index > start] if 2000 in df.loc[i].values)
    year_cols = {
        int(v): c
        for c, v in df.loc[head].items()
        if isinstance(v, (int, float)) and not pd.isna(v)
    }
    out = {}
    for label, group in EP2050_SERVICES_MIX_GROUPS.items():
        row = col1.index[(col1 == label) & (col1.index > head)][0]
        out[group] = [float(df.loc[row, c]) for c in year_cols.values()]
    mix = pd.DataFrame(out, index=list(year_cols)).clip(lower=0)
    return mix.div(mix.sum(axis=1), axis=0)


def _extract_type_class_shares_from_cadastre(this_dir):
    """Return P(type | class) shares from RegBL cadastre, shape (n_types, n_classes)."""
    # For now use REGBL data which contains lots of missing values. #FIXME
    cadastre_path = os.path.join(
        this_dir, "../data/Regbl/Switzerland/gebaeude_batiment_edificio.csv"
    )
    df = pd.read_csv(cadastre_path, sep="\t")

    # Documentation is available here https://www.housing-stat.ch/catalog/fr/4.3/final
    type_map = {
        1220: "offices",
        1230: "trade",
        1261: "education",
        1263: "education",
        1264: "health",
        1211: "hotels",
        1212: "hotels",
        1231: "hotels",
    }

    df = df[df["GKLAS"] > 1200].copy()
    df = df[df["GEBF"].notna() & (df["GEBF"] > 0)]
    df["model_type"] = df["GKLAS"].map(type_map)
    df["model_type"].fillna("other", inplace=True)

    def _year_to_class(yr):
        if pd.isna(yr):
            return None
        yr = int(yr)
        # Same construction periods as multi-family houses
        if yr <= 1980:
            return "F"
        elif yr <= 1990:
            return "E"
        elif yr <= 2000:
            return "D"
        elif yr <= 2010:
            return "C"
        else:
            return "B"

    df["energy_class"] = df["GBAUJ"].apply(_year_to_class)
    df = df[df["energy_class"].notna()]

    area_by_type_class = (
        df.groupby(["model_type", "energy_class"])["GEBF"]
        .sum()
        .unstack("energy_class")
        .fillna(0)
    )
    # Normalize columns so shares sum to 1 per class
    shares = area_by_type_class.div(area_by_type_class.sum(axis=0), axis=1)
    return shares  # DataFrame indexed by model_type, columns = energy class


def extract_services_floor_area_EP2050(this_dir, years_ots):
    """Extract national non-residential floor area by building type and energy class."""
    file_path = os.path.join(
        this_dir,
        "../data/EP2050_sectors/EP2050+_Szenarienergebnisse_Details_Nachfragesektoren/"
        "EP2050+_Detailergebnisse 2020-2060_Dienstleistung_alle Szenarien_2022-10-20.xlsx",
    )
    df = pd.read_excel(file_path, sheet_name="04 EBF-Baualter", header=None)

    # Locate year columns (header row containing 2000)
    year_row_idx = df.apply(lambda row: 2000 in row.values, axis=1).idxmax()
    year_cols = {
        int(v): i
        for i, v in enumerate(df.iloc[year_row_idx])
        if isinstance(v, (int, float)) and not pd.isna(v) and 2000 <= int(v) <= 2060
    }
    years_ep2050 = sorted(year_cols.keys())

    # Floor area (Tsd. m²) per EP2050 construction period (labels in column 1)
    periods = ["vor 1946", "1947-1975", "1976-1990", "1991-2019", "ab 2020"]
    period_area = {}  # period → np.array over years_ep2050, in m²
    for period in periods:
        row_mask = df.iloc[:, 1].astype(str).str.strip() == period
        row_idx = df.index[row_mask][0]
        values = np.array(
            [df.iloc[row_idx, year_cols[yr]] for yr in years_ep2050], dtype=float
        )
        period_area[period] = values * 1000  # Tsd. m² → m²

    class_area = _ep2050_periods_to_mfh_classes(period_area, years_ep2050)
    energy_classes = ["B", "C", "D", "E", "F"]

    # Get P(type | class) shares from the RegBL building register
    type_shares = _extract_type_class_shares_from_cadastre(this_dir)
    bld_types = sorted(
        type_shares.index.tolist()
    )  # ['education','health','hotels','offices','other','trade']

    dm_ch = DataMatrix(
        col_labels={
            "Country": ["Switzerland"],
            "Years": years_ep2050,
            "Variables": ["bld_floor-area_services"],
            "Categories1": bld_types,
            "Categories2": energy_classes,
        },
        units={"bld_floor-area_services": "m2"},
    )

    for i, yr in enumerate(years_ep2050):
        for cls in energy_classes:
            total_cls = class_area[cls][i]
            for bld_type in bld_types:
                share = (
                    type_shares.loc[bld_type, cls]
                    if cls in type_shares.columns
                    else 0.0
                )
                dm_ch["Switzerland", yr, "bld_floor-area_services", bld_type, cls] = (
                    total_cls * share
                )

    missing_years = [yr for yr in years_ots if yr < years_ep2050[0]]
    if missing_years:
        _backcast_services_floor_area_WP(this_dir, dm_ch, missing_years)

    assert (dm_ch.array >= 0).all(), "Negative services floor area"
    return dm_ch.filter({"Years": years_ots})


def _ep2050_periods_to_mfh_classes(period_area, years):
    """Map EP2050 construction periods to envelope classes with the MFH periods.

    MFH classes: F before 1981, E 1981-1990, D 1991-2000, C 2001-2010, B from 2011.
    - The 1976-1990 band is split evenly per year: 5/15 to F, 10/15 to E.
    - The 1991-2019 band is split by the year the floor area was added, assuming
      no demolition of these recent buildings up to 2019: D is the stock of 2000,
      C what was added 2001-2010, B what was added 2011-2019. After 2019 the band
      declines; the decline goes to D and C (the older buildings), B stays constant.
    """
    years = list(years)
    p76 = period_area["1976-1990"]
    p91 = period_area["1991-2019"]
    i_2000, i_2010, i_2019 = years.index(2000), years.index(2010), years.index(2019)
    assert np.all(np.diff(p91[: i_2019 + 1]) >= 0), "1991-2019 band decreases"

    d, c, b = np.zeros(len(years)), np.zeros(len(years)), np.zeros(len(years))
    for i, yr in enumerate(years):
        d[i] = p91[min(i, i_2000)]
        c[i] = p91[min(i, i_2010)] - p91[i_2000] if yr > 2000 else 0
        b[i] = p91[min(i, i_2019)] - p91[i_2010] if yr > 2010 else 0
        if yr > 2019:
            scale = (p91[i] - b[i]) / (p91[i_2019] - b[i])
            assert scale >= 0, "1991-2019 band falls below its 2011-2019 part"
            d[i], c[i] = d[i] * scale, c[i] * scale

    return {
        "F": period_area["vor 1946"] + period_area["1947-1975"] + p76 * 5 / 15,
        "E": p76 * 10 / 15,
        "D": d,
        "C": c,
        "B": b + period_area["ab 2020"],
    }


def _backcast_services_floor_area_WP(this_dir, dm_ch, missing_years):
    """Fill the years before EP2050 (1990-1999) from the Wüest & Partner EBF stock.

    W&P for BFE (2004) gives the yearly services floor-area stock for 1990-2003.
    Agricultural buildings are removed to match EP2050.
    - Total follows the W&P growth, scaled to the EP2050 total of the first year (2000).
    - Class D (built 1991-2000) is 0 in 1990 and reaches its EP2050 value in 2000,
      following the timing of the W&P floor-area additions since 1990.
    - Classes C and B (built from 2001) are 0.
    - Classes E and F share the rest, with their split of the first EP2050 year.
    - The split by building type within each class is the one of the first EP2050 year.
    """
    file_path = os.path.join(this_dir, "../data/WP_EBF_services_1990_2003_BFE2004.csv")
    df_wp = pd.read_csv(file_path, comment="#", index_col="year")
    wp_srv = df_wp["DLG"] - df_wp["landw"]  # thousand m2, services without agriculture

    yr_ref = dm_ch.col_labels["Years"][0]  # first EP2050 year
    yr_0 = 1990  # last year before class D buildings exist
    assert all(yr in wp_srv.index for yr in missing_years + [yr_ref, yr_0])

    classes = dm_ch.col_labels["Categories2"]
    i_D = classes.index("D")
    i_old = [classes.index(c) for c in ["E", "F"]]

    arr_ref = dm_ch.array[0, dm_ch.idx[yr_ref], 0, :, :]  # type x class
    class_ref = arr_ref.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        type_share = np.nan_to_num(arr_ref / class_ref)
    old_share = class_ref[i_old] / class_ref[i_old].sum()

    dm_add_missing_variables(dm_ch, {"Years": missing_years})
    for yr in missing_years:
        total = class_ref.sum() * wp_srv[yr] / wp_srv[yr_ref]
        added = (wp_srv[yr] - wp_srv[yr_0]) / (wp_srv[yr_ref] - wp_srv[yr_0])
        class_yr = np.zeros(len(classes))
        class_yr[i_D] = class_ref[i_D] * max(added, 0)
        class_yr[i_old] = (total - class_yr[i_D]) * old_share
        dm_ch.array[0, dm_ch.idx[yr], 0, :, :] = type_share * class_yr

    return


def extract_services_renovation_rate_EP2050(
    file_path, years_ots, nonres_types, country_list
):
    """Extract non-residential energy renovation rate from EP2050 Dienstleistung Excel.

    Source: sheet '01 Sanierung', Table 01-03 (ZERO) and 01-06 (WWB).
    Uses the 'Gesamt' row — total stock weighted across all construction periods.
    Unit: fraction per year (not %).

    Returns a dict with keys 'ots' and 'fts', each a DataMatrix:
      - 'ots': annual rate 1990-2023, same value broadcast to all nonres_types
      - 'fts': dict with keys 'wwb' and 'zero', each covering years_fts (2025-2050)
    """
    df = pd.read_excel(file_path, sheet_name="01 Sanierung", header=None)

    # Locate year columns from the ZERO table header (row 31 / 65 are identical)
    year_row_idx = 31
    year_cols = {
        int(v): i
        for i, v in enumerate(df.iloc[year_row_idx])
        if isinstance(v, (int, float)) and not pd.isna(v) and 2000 <= int(v) <= 2060
    }

    # Row indices for 'Gesamt' in each scenario
    ZERO_GESAMT_ROW = 35
    WWB_GESAMT_ROW = 69

    def _build_dm(row_idx, years):
        dm = DataMatrix(
            col_labels={
                "Country": country_list,
                "Years": years,
                "Variables": ["bld_renovation-rate"],
                "Categories1": nonres_types,
            },
            units={"bld_renovation-rate": "%"},
        )
        for yr in years:
            if yr in year_cols:
                rate = df.iloc[row_idx, year_cols[yr]]
                dm.array[:, dm.idx[yr], dm.idx["bld_renovation-rate"], :] = rate
        return dm

    # OTS: use ZERO row (OTS values are identical across scenarios)
    ots_years_in_ep2050 = [yr for yr in years_ots if yr in year_cols]
    dm_ots = _build_dm(ZERO_GESAMT_ROW, years_ots)
    # Fill 1990-1999 (not in EP2050) by holding the 2000 value constant backward
    val_2000 = df.iloc[ZERO_GESAMT_ROW, year_cols[2000]]
    for yr in years_ots:
        if yr < 2000:
            dm_ots.array[:, dm_ots.idx[yr], dm_ots.idx["bld_renovation-rate"], :] = (
                val_2000
            )

    # FTS: extract both scenarios over 2025-2050
    fts_ep2050_years = [yr for yr in range(2025, 2051, 5) if yr in year_cols]
    dm_wwb = _build_dm(WWB_GESAMT_ROW, fts_ep2050_years)
    dm_zero = _build_dm(ZERO_GESAMT_ROW, fts_ep2050_years)

    return {"ots": dm_ots, "fts": {"wwb": dm_wwb, "zero": dm_zero}}


def extract_national_energy_demand(table_id, file, rebuild=False):
    if os.path.exists(file) and not rebuild:
        with open(file, "rb") as handle:
            dm_energy = pickle.load(handle)
    else:
        structure, title = get_data_api_CH(table_id, mode="example", language="fr")

        # Remove freight transport energy demand
        exclude_list = ["49", "50", "51", "52", "53"]
        keep_sectors = [
            s
            for s in structure["Économie et ménages"]
            if not any(n in s for n in exclude_list)
        ]
        # Remove household energy demand and passenger transport
        keep_sectors = [s for s in keep_sectors if "énages" not in s]
        # Drop too detailed split
        keep_sectors = [s for s in keep_sectors if "---- " not in s]

        # The table has a single unit. Its label changed from "Térajoules" to
        # "Terajoules", so read it from the structure instead of hard-coding it.
        unit = structure["Unité de mesure"][0]
        if unit.lower().replace("é", "e") != "terajoules":
            raise ValueError(f"{table_id}: expected unit Terajoules, got '{unit}'")

        filter = {
            "Économie et ménages": keep_sectors,
            "Unité de mesure": [unit],
            "Année": structure["Année"],
            "Agent énergétique": structure["Agent énergétique"],
        }

        mapping = {
            "Country": "Unité de mesure",
            "Years": "Année",
            "Variables": "Économie et ménages",
            "Categories1": "Agent énergétique",
        }

        dm_energy = get_data_api_CH(
            table_id,
            mode="extract",
            mapping_dims=mapping,
            filter=filter,
            units=["TJ"] * len(keep_sectors),
            language="fr",
        )

        # dm_heating.rename_col('--- Chauffage des ménages', 'bld_heating-demand', dim='Variables')
        dm_energy.rename_col(unit, "Switzerland", dim="Country")

        # We drop the fuels fro transport
        dict_rename = {
            "heating-oil": ["1.1.2. Huile de chauffage extra-légère"],
            "coal": ["1.2. Charbon"],
            "gas": ["1.3. Gaz naturel"],
            "district-heating": ["6. Chaleur à distance"],
            "nuclear-fuel": ["4. Combustibles nucléaires"],
            "waste": ["2. Déchets (hors biomasse)"],
            "biomass": ["3.1. Déchets (biomasse)"],
            "wood": ["3.2. Bois et charbon de bois"],
            "biogas": ["3.3. Biogaz et biocarburants"],
            "renewables": [
                "3.4. Géothermie, chaleur ambiante et énergie solaire thermique"
            ],
            "electricity": ["5. Electricité"],
        }

        dm_energy = dm_energy.groupby(dict_rename, dim="Categories1", inplace=False)

        for var in dm_energy.col_labels["Variables"]:
            dm_energy.rename_col(var, "bld_energy-by-sector_" + var, dim="Variables")

        dm_energy.deepen(based_on="Variables")
        dm_energy.switch_categories_order()

        dm_energy.change_unit(
            "bld_energy-by-sector", 3600, old_unit="TJ", new_unit="TWh", operator="/"
        )

        current_file_directory = os.path.dirname(os.path.abspath(__file__))
        f = os.path.join(current_file_directory, file)
        with open(f, "wb") as handle:
            pickle.dump(dm_energy, handle, protocol=pickle.HIGHEST_PROTOCOL)
    dm_energy.rename_col_regex("-", "", dim="Categories1")
    dm_energy.drop("Categories1", " 35 Production et distribution d'énergie")
    # Remove demand of waste for waste management sector because it is computed in EnergyScope
    # Biomass is also from waste
    dm_energy[
        :, :, :, " 3639 Production et distribution d'eau; gestion des déchets", "waste"
    ] = 0
    dm_energy[
        :,
        :,
        :,
        " 3639 Production et distribution d'eau; gestion des déchets",
        "biomass",
    ] = 0
    return dm_energy


def extract_employees_per_sector_canton(table_id, file, rebuild=False):
    if os.path.exists(file) and not rebuild:
        with open(file, "rb") as handle:
            dm_employees = pickle.load(handle)
    else:
        structure, title = get_data_api_CH(table_id, mode="example", language="fr")

        filter = {
            "Division économique": structure["Division économique"],
            "Unité d'observation": ["Equivalents plein temps"],
            "Année": structure["Année"],
            "Canton": structure["Canton"],
        }

        mapping = {
            "Country": "Canton",
            "Years": "Année",
            "Variables": "Unité d'observation",
            "Categories1": "Division économique",
        }

        dm_employees = get_data_api_CH(
            table_id,
            mode="extract",
            mapping_dims=mapping,
            filter=filter,
            units=["EPT"],
            language="fr",
        )

        # dm_heating.rename_col('--- Chauffage des ménages', 'bld_heating-demand', dim='Variables')
        dm_employees.rename_col(
            "Equivalents plein temps", "ind_employees", dim="Variables"
        )
        dm_employees.drop(col_label="Division économique - total", dim="Categories1")

        current_file_directory = os.path.dirname(os.path.abspath(__file__))
        f = os.path.join(current_file_directory, file)
        with open(f, "wb") as handle:
            pickle.dump(dm_employees, handle, protocol=pickle.HIGHEST_PROTOCOL)
    ### Celan canton name
    rename_cantons(dm_employees)
    return dm_employees


def load_services_energy_demand_eud(dict_services, years_ots):
    dict_services.pop("Total")
    dm = DataMatrix(
        col_labels={
            "Country": ["Switzerland"],
            "Years": years_ots,
            "Variables": ["enr_services-energy-eud"],
            "Categories1": list(dict_services.keys()),
        },
        units={"enr_services-energy-eud": "PJ"},
    )
    for key, years_values in dict_services.items():
        for year, value in years_values.items():
            dm[:, year, :, key] = value

    dm.fill_nans("Years")
    dm.groupby(
        {
            "elec": [
                "ICT and entertainment media",
                "HVAC and building tech",
                "Drives and processes",
            ]
        },
        inplace=True,
        dim="Categories1",
    )
    dm.drop(dim="Categories1", col_label=["Other", "process-heat"])

    dm.change_unit("enr_services-energy-eud", 3.6, "PJ", "TWh", operator="/")
    return dm

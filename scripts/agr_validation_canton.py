import math
import re

import pandas as pd
from plots import compare_series_plot, compare_series_statistics
from Vaud.plots import plot_gas_stacked_comparaison

from transition_compass_model.model.agriculture_module import agriculture
from transition_compass_model.model.buildings_module import buildings
from transition_compass_model.model.climate_module import climate
from transition_compass_model.model.common.auxiliary_functions import (
    filter_country_and_load_data_from_pickles,
)
from transition_compass_model.model.common.config_loader import load_lever_config
from transition_compass_model.model.common.interface_class import Interface
from transition_compass_model.model.lifestyles_module import lifestyles
from transition_compass_model.model.transport_module import transport

COLOR_MODEL = "#2a78d6"
COLOR_OFFICIAL = "#eb6834"
YEARS_SETTING = [1990, 2025, 2030, 2050, 5]


def run_model(country):
    """Run climate -> lifestyles -> transport -> buildings -> agriculture for desired canton.

    Returns (tpe, tech):
      tpe   the TPE as a DataFrame, Years x "variable[unit]", historical years only.
    """
    lever_setting = {k: math.floor(v) for k, v in load_lever_config().items()}
    sectors = ["climate", "lifestyles", "transport", "buildings", "agriculture"]
    DM_input = filter_country_and_load_data_from_pickles(
        country_list=[country], modules_list=sectors
    )

    interface = Interface()
    climate(lever_setting, YEARS_SETTING, DM_input["climate"], interface)
    lifestyles(lever_setting, YEARS_SETTING, DM_input["lifestyles"], interface)
    transport(lever_setting, YEARS_SETTING, DM_input["transport"], interface)
    buildings(lever_setting, YEARS_SETTING, DM_input["buildings"], interface)
    dm_tpe, _ = agriculture(
        lever_setting, YEARS_SETTING, DM_input["agriculture"], interface
    )

    df = dm_tpe.filter({"Country": [country]}).write_df()
    df = df.drop(columns="Country").set_index("Years")
    df.index = df.index.astype(int)
    return df


def model_emissions(tpe):
    """Model emissions [Mt CO2e]: by FOEN mode (Years x mode), by kind
    (Years x passenger/freight) and the outbound-only passenger aviation."""

    df_emissions_per_product = tpe.filter(regex=("agr_emissions-CO2e-product_.*"))
    df_emissions_per_gaz = tpe.filter(regex=("agr_emissions-CO2e-gaz_.*"))

    return df_emissions_per_product, df_emissions_per_gaz


def read_schwyz_agr_values():
    df_total = pd.read_excel("data/Schwyz/Eco_speed_sectors.xlsx")
    # get transport data
    df_bld_tot = df_total[(df_total["Bereiche"] == "Landwirtschaft")]

    df_bld_tot.iloc[:, 1:] = df_bld_tot.iloc[:, 1:] * 10**-6
    df_tot = df_bld_tot.sum(axis=0)

    return df_tot.iloc[1:,].rename("total")


def schwyz_run():
    country = "Schwyz"
    tpe = run_model(country)
    # --- Emissions of model ----------------------------------------------------
    YEARS_SCHWYZ_BILAN = [y for y in range(2010, 2026)]
    df_emissions_per_product, df_emissions_per_gaz = model_emissions(tpe)
    df_emissions_per_product = df_emissions_per_product.loc[YEARS_SCHWYZ_BILAN, :]
    df_emissions_per_product["total"] = df_emissions_per_product.sum(axis=1)

    # Read ecospeed data for canton of Schwyz
    serie_schwyz = read_schwyz_agr_values().astype(float)
    serie_schwyz.index = serie_schwyz.index.astype(int)

    # Plot the differences
    df_emissions_per_product.sort_index(inplace=True)
    compare_series_plot(
        x=serie_schwyz.index,
        series1=serie_schwyz,
        series2=df_emissions_per_product["total"],
        name1="Schwyz",
        name2="Transition Compass",
        title="CO2 emissions of the agriculture sector",
    )

    compare_series_statistics(df_emissions_per_product["total"], serie_schwyz)
    print("end schwyz")


def read_vaud_agr_values():
    """Read the agriculture emissions of the Vaud carbon balance [tCO2eq]."""
    path = "data/Vaud/bilan_carbone_territoire_2023_public2(8).xlsx"
    raw = pd.read_excel(path, sheet_name="Agriculture - Emissions", header=None)
    raw = raw.iloc[:, :8]
    raw.columns = [
        "Year_block",
        "Année",
        "Sous-secteur",
        "Catégorie",
        "CO2",
        "CH4",
        "N2O",
        "GES",
    ]
    raw["Year_block"] = raw["Year_block"].ffill()

    category_rows = raw[
        raw["Catégorie"].notna() & (raw["Catégorie"].astype(str) != "Catégorie")
    ].copy()
    category_rows["Catégorie"] = (
        category_rows["Catégorie"]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace("chauffages des serres", "chauffages de serres", regex=False)
    )
    category_rows["Years"] = category_rows["Year_block"].astype(int)

    total_rows = raw[raw["Année"].astype(str).str.strip().str.upper() == "TOTAL"].copy()
    total_rows["Catégorie"] = "total"
    total_rows["Years"] = total_rows["Year_block"].astype(int)

    df = pd.concat([category_rows, total_rows], ignore_index=True)
    value_cols = ["CO2", "CH4", "N2O", "GES"]
    df[value_cols] = df[value_cols].apply(pd.to_numeric, errors="coerce")
    df = df[df["Years"].isin([2015, 2019, 2023])]
    return df[["Catégorie", "Years", "CO2", "CH4", "N2O", "GES"]]


def model_vaud_agr_emissions(tpe):
    """Model agriculture emissions split into the Vaud carbon balance categories [tCO2eq]."""

    def sum_columns(pattern, unit_factor, gwp=1):
        columns = [
            col for col in tpe.columns if re.match(pattern, col) and "_raw_" not in col
        ]
        if not columns:
            raise ValueError(f"No agriculture emission column matches {pattern}")
        return tpe[columns].sum(axis=1) * unit_factor * gwp

    to_mt = 1e-6
    gwp_ch4 = 28
    gwp_n2o = 265

    enteric = sum_columns(r"^agr_liv_CH4-emission_.*_enteric\[t\]$", to_mt, gwp_ch4)
    effluents = (
        sum_columns(r"^agr_liv_CH4-emission_.*_treated\[t\]$", to_mt, gwp_ch4)
        + sum_columns(r"^agr_liv_N2O-emission_.*_treated\[t\]$", to_mt, gwp_n2o)
        + sum_columns(r"^agr_liv_N2O-emission_.*_applied\[t\]$", to_mt, gwp_n2o)
        + sum_columns(r"^agr_liv_N2O-emission_.*_pasture\[t\]$", to_mt, gwp_n2o)
    )
    fertilizers = (
        sum_columns(r"^agr_crop_emission_N2O-emission_fertilizer\[Mt\]$", 1, gwp_n2o)
        + sum_columns(r"^agr_emissions-N2O_crop_.*\[Mt\]$", 1, gwp_n2o)
        + sum_columns(r"^agr_emissions-CH4_crop_.*\[Mt\]$", 1, gwp_ch4)
        + sum_columns(r"^agr_input-use_emissions-CO2_(liming|urea)\[Mt\]$", 1)
    )
    energy = sum_columns(r"^agr_input-use_emissions-CO2_fuel\[Mt\]$", 1)

    df = pd.DataFrame(
        {
            "fermentation entérique": enteric,
            "gestion des effluents, fumiers et engrais": effluents,
            "fertilisants minéraux et pratiques agricoles": fertilizers,
            "énergie": energy,
            "total": tpe["agr_emissions-CO2e[Mt]"],
        },
        index=tpe.index,
    )
    return df * 10**6


def model_vaud_agr_gas_emissions(tpe):
    """Model agriculture emissions per Vaud category and gas [tCO2eq]."""

    def sum_columns(pattern, unit_factor, gwp=1):
        columns = [
            col for col in tpe.columns if re.match(pattern, col) and "_raw_" not in col
        ]
        if not columns:
            raise ValueError(f"No agriculture emission column matches {pattern}")
        return tpe[columns].sum(axis=1) * unit_factor * gwp

    to_mt = 1e-6
    gwp_ch4 = 28
    gwp_n2o = 265
    zero = pd.Series(0.0, index=tpe.index)

    enteric_ch4 = sum_columns(
        r"^agr_liv_CH4-emission_.*_enteric\[t\]$", to_mt, gwp_ch4
    )  # Only CH4 emissions
    effluents_ch4 = sum_columns(
        r"^agr_liv_CH4-emission_.*_treated\[t\]$", to_mt, gwp_ch4
    )
    effluents_n2o = (
        sum_columns(r"^agr_liv_N2O-emission_.*_applied\[t\]$", to_mt, gwp_n2o)
        + sum_columns(r"^agr_liv_N2O-emission_.*_pasture\[t\]$", to_mt, gwp_n2o)
        + sum_columns(r"^agr_liv_N2O-emission_.*_treated\[t\]$", to_mt, gwp_n2o)
    )

    fertilizers_co2 = sum_columns(
        r"^agr_input-use_emissions-CO2_(liming|urea)\[Mt\]$", 1
    )
    fertilizers_ch4 = sum_columns(r"^agr_emissions-CH4_crop_.*\[Mt\]$", 1, gwp_ch4)
    fertilizers_n2o = sum_columns(
        r"^agr_crop_emission_N2O-emission_fertilizer\[Mt\]$", 1, gwp_n2o
    ) + sum_columns(r"^agr_emissions-N2O_crop_.*\[Mt\]$", 1, gwp_n2o)
    energy_co2 = sum_columns(r"^agr_input-use_emissions-CO2_fuel\[Mt\]$", 1)

    frames = {
        "fermentation entérique": pd.DataFrame(
            {"CO2": zero, "CH4": enteric_ch4, "N2O": zero}, index=tpe.index
        ),
        "gestion des effluents, fumiers et engrais": pd.DataFrame(
            {"CO2": zero, "CH4": effluents_ch4, "N2O": effluents_n2o},
            index=tpe.index,
        ),
        "fertilisants minéraux et pratiques agricoles": pd.DataFrame(
            {
                "CO2": fertilizers_co2,
                "CH4": fertilizers_ch4,
                "N2O": fertilizers_n2o,
            },
            index=tpe.index,
        ),
        "énergie": pd.DataFrame(
            {"CO2": energy_co2, "CH4": zero, "N2O": zero}, index=tpe.index
        ),
        "total": pd.DataFrame(
            {
                "CO2": tpe["agr_emissions-CO2e-gas_CO2[Mt]"],
                "CH4": tpe["agr_emissions-CO2e-gas_CH4[Mt]"],
                "N2O": tpe["agr_emissions-CO2e-gas_N2O[Mt]"],
            },
            index=tpe.index,
        ),
    }
    for frame in frames.values():
        frame["Total"] = frame[["CO2", "CH4", "N2O"]].sum(axis=1)
    return {category: frame * 10**6 for category, frame in frames.items()}


def check_gas_totals_match_comparaison(
    emissions_model, emissions_model_by_category, vaud_df, categories=None
):
    """Check that stacked gas totals match the category totals plotted in plot_comparaison."""
    if categories is None:
        categories = list(emissions_model_by_category.keys())

    failed_categories = []
    for category in categories:
        gas_df = emissions_model_by_category.get(category)
        if gas_df is not None and category in emissions_model.columns:
            gas_total = gas_df[["CO2", "CH4", "N2O"]].sum(axis=1).reset_index(drop=True)
            reference = (
                emissions_model[category]
                .reset_index(drop=True)
                .reindex(gas_total.index)
            )
            if not (abs(gas_total - reference) < 1e-6).all():
                print(f"Transition Compass gas total mismatch for: {category}")
                print(gas_total, reference)
                failed_categories.append(category)

        vaud_cat = vaud_df[vaud_df["Catégorie"].str.lower() == category.lower()]
        if not vaud_cat.empty:
            vaud_gas_total = vaud_cat[["CO2", "CH4", "N2O"]].sum(axis=1)
            if not (abs(vaud_gas_total - vaud_cat["GES"]) < 1e-6).all():
                print(f"Bilan Carbone gas total mismatch for: {category}")
                failed_categories.append(category)

    return failed_categories


def vaud_run():
    country = "Vaud"
    VAUD_YEARS = [2015, 2019, 2023]
    tpe = run_model(country)
    emissions_model = model_vaud_agr_emissions(tpe).loc[VAUD_YEARS]

    # We have only one category for transport emissions and and heating of serre
    emissions_vaud = read_vaud_agr_values()
    energy_categories = ["véhicules agricoles", "chauffages de serres"]
    energy_vaud = (
        emissions_vaud[emissions_vaud["Catégorie"].isin(energy_categories)]
        .groupby(["Years"], as_index=False)[["CO2", "CH4", "N2O", "GES"]]
        .sum()
    )
    energy_vaud["Catégorie"] = "énergie"
    emissions_vaud = pd.concat(
        [
            emissions_vaud[~emissions_vaud["Catégorie"].isin(energy_categories)],
            energy_vaud,
        ],
        ignore_index=True,
    )

    # Comparison per gas (CO2, CH4, N2O)
    gas_columns = {
        "CO2": "agr_emissions-CO2e-gas_CO2[Mt]",
        "CH4": "agr_emissions-CO2e-gas_CH4[Mt]",
        "N2O": "agr_emissions-CO2e-gas_N2O[Mt]",
    }
    emissions_model_gas = (
        pd.DataFrame(
            {gas: tpe[column] for gas, column in gas_columns.items()},
            index=tpe.index,
        ).loc[VAUD_YEARS]
        * 10**6
    )

    emissions_vaud_categories = emissions_vaud[emissions_vaud["Catégorie"] != "total"]
    emissions_vaud_gas = (
        emissions_vaud_categories.groupby(["Years"], as_index=False)[
            ["CO2", "CH4", "N2O"]
        ]
        .sum()
        .melt(
            id_vars="Years",
            value_vars=["CO2", "CH4", "N2O"],
            var_name="Catégorie",
            value_name="GES",
        )
    )
    emissions_vaud_gas["Catégorie"] = emissions_vaud_gas["Catégorie"].str.lower()

    # Comparison per category and per gas + total
    emissions_model_by_category = {
        category: frame.loc[VAUD_YEARS]
        for category, frame in model_vaud_agr_gas_emissions(tpe).items()
    }
    vaud_total = emissions_vaud_categories.groupby(["Years"], as_index=False)[
        ["CO2", "CH4", "N2O", "GES"]
    ].sum()
    vaud_total["Catégorie"] = "total"
    emissions_vaud_by_category = pd.concat(
        [emissions_vaud_categories, vaud_total], ignore_index=True
    )
    categories = [
        "fermentation entérique",
        "gestion des effluents, fumiers et engrais",
        "fertilisants minéraux et pratiques agricoles",
        "énergie",
        "total",
    ]
    check_gas_totals_match_comparaison(
        emissions_model,
        emissions_model_by_category,
        emissions_vaud_by_category,
        categories=categories,
    )
    plot_gas_stacked_comparaison(
        emissions_model_by_category,
        emissions_vaud_by_category,
        categories=categories,
        legend_label="Émissions de GES [tCO2eq]",
    )

    # assert emissions_model_gas["total"].equals(emissions_model["total"])
    print("end vaud")


if __name__ == "__main__":
    # fribourg_run()
    # schwyz_run()
    vaud_run()

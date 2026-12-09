import math

import pandas as pd
from plots import compare_series_plot, compare_series_statistics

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


if __name__ == "__main__":
    # fribourg_run()
    schwyz_run()
    # vaud_run()

import os

import numpy as np

import transition_compass_model._database.pre_processing.buildings.Switzerland.get_data_functions.lighting_CH as lt

# from src.api.routes import country_list
from transition_compass_model.model.common.auxiliary_functions import (
    linear_fitting,
    load_pop,
    save_url_to_file,
)


def run(country_list, years_ots):
    this_dir = os.path.dirname(os.path.abspath(__file__))
    # Source page: https://www.bfe.admin.ch/bfe/fr/home/versorgung/statistik-und-geodaten/energiestatistiken/energieverbrauch-nach-verwendungszweck.html
    file_url = "https://pubdb.bfe.admin.ch/de/publication/download/11935"
    local_filename = os.path.join(this_dir, "../data/EP2050_Households_CH.xlsx")
    save_url_to_file(file_url, local_filename)
    file_pickle = os.path.join(this_dir, "../data/EP2050_lighting_households_CH.pickle")
    dm_lighting_CH_consumption = lt.extract_EP2050_lighting_energy_consumption(
        file_raw=local_filename, file_pickle=file_pickle
    )
    # EP2050 covers 2000-2023: back-fill from the early trend, forward-fill from the
    # recent one (the 2000-2003 rise extrapolated to 2024 gave ~3x the 2023 value).
    last_yr = max(dm_lighting_CH_consumption.col_labels["Years"])
    linear_fitting(
        dm_lighting_CH_consumption,
        [y for y in years_ots if y < 2000],
        based_on=list(range(2000, 2004)),
    )
    linear_fitting(
        dm_lighting_CH_consumption,
        years_ots,
        based_on=list(range(last_yr - 4, last_yr + 1)),
    )

    dm_pop = load_pop(country_list, years_ots)
    if "Switzerland" in dm_pop.col_labels["Country"]:
        dm_pop.drop("Country", "Switzerland")

    dm_pop_CH = load_pop(["Switzerland"], years_list=years_ots)
    dm_pop.array = dm_pop.array / dm_pop_CH.array
    dm_shares = dm_pop.copy()
    dm_shares.sort("Country")

    arr = (
        dm_shares[:, :, :] * dm_lighting_CH_consumption["Switzerland", np.newaxis, :, :]
    )
    dm_lighting_CH_consumption.add(
        arr, dim="Country", col_label=dm_shares.col_labels["Country"]
    )

    dm_lighting_CH_consumption.sort("Country")

    return dm_lighting_CH_consumption


if __name__ == "__main__":
    from transition_compass_model._database.pre_processing.params import (
        years_ots,
    )

    cantons_en = [
        "Aargau",
        "Appenzell Ausserrhoden",
        "Appenzell Innerrhoden",
        "Basel Landschaft",
        "Basel Stadt",
        "Bern",
        "Fribourg",
        "Geneva",
        "Glarus",
        "Graubünden",
        "Jura",
        "Lucerne",
        "Neuchâtel",
        "Nidwalden",
        "Obwalden",
        "Schaffhausen",
        "Schwyz",
        "Solothurn",
        "St. Gallen",
        "Thurgau",
        "Ticino",
        "Uri",
        "Valais",
        "Vaud",
        "Zug",
        "Zurich",
    ]
    country_list = cantons_en + ["Switzerland"]
    dm_lighting = run(country_list, years_ots)

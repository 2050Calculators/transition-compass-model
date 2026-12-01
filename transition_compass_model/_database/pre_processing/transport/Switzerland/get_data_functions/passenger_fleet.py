import os
import pickle

import numpy as np
import pandas as pd
import requests

from transition_compass_model._database.pre_processing.api_routines_CH import (
    get_data_api_CH,
)
from transition_compass_model._database.pre_processing.api_routines_swiss_stats import (
    get_data_api_swiss_stats,
)
from transition_compass_model._database.pre_processing.constants import (
    CANTONS_LABEL_VARIANTS,
    CANTONS_RENAME_TARGET,
)
from transition_compass_model._database.pre_processing.params import (
    country_list,
    years_ots,
)
from transition_compass_model._database.pre_processing.transport.Switzerland.get_data_functions import (
    utils as utils,
)
from transition_compass_model.model.common.auxiliary_functions import (
    add_missing_ots_years,
    linear_fitting,
)
from transition_compass_model.model.common.data_matrix_class import DataMatrix


#### New fleet Switzerland + Vaud: 2005 - now
def get_new_fleet_by_tech_raw(
    agency,
    dataflow,
    file,
    vehicle_types=("Passenger cars", "Passenger vehicles", "Motorcycles"),
):
    # New fleet data are heavy, download them only once
    try:
        with open(file, "rb") as handle:
            dm_new_fleet = pickle.load(handle)
    except OSError:
        structure, title = get_data_api_swiss_stats(agency, dataflow, mode="example")
        fuel_types = [f for f in structure["UV_RV_FUEL"] if f != "Total"]

        filtering = {
            "FREQ": ["Annual"],
            "UV_RV_OWNER_TYPE": ["Total"],
            "UV_RV_REGISTRATION_TYPE": ["First registrations of new vehicles"],
            # "Passenger vehicles" (SDMX code 200) = minibuses + coaches and buses.
            # It is counted as "LDV", and the coaches and buses ("Coach, bus",
            # "Articulated bus", fetched separately) are then subtracted from it:
            # they belong to the bus fleet (see extract_passenger_new_fleet_by_tech).
            "UV_RV_VEHICLE_GROUP_AND_TYPE": list(vehicle_types),
            "UV_RV_FUEL": fuel_types,
            "UV_HGDE_KT": utils.swiss_stats_canton_filter(),  # "Total" = all of Switzerland
        }

        mapping_dim = {
            "Country": "UV_HGDE_KT",
            "Years": "TIME_PERIOD",
            "Variables": "UV_RV_REGISTRATION_TYPE",
            "Categories1": "UV_RV_VEHICLE_GROUP_AND_TYPE",
            "Categories2": "UV_RV_FUEL",
        }

        # Extract new fleet (already annual, unlike the old STAT-TAB source which was
        # monthly-only and had to be summed across all 12 months to get yearly totals)
        dm_new_fleet = get_data_api_swiss_stats(
            agency,
            dataflow,
            mode="extract",
            filter=filtering,
            mapping_dims=mapping_dim,
            units=["number"],
        )
        if dm_new_fleet is None:
            raise ValueError(f"API returned None for {agency},{dataflow}")
        utils.rename_swiss_stats_cantons(dm_new_fleet)
        dm_new_fleet.sort("Years")

        current_file_directory = os.path.dirname(os.path.abspath(__file__))
        f = os.path.join(current_file_directory, file)
        with open(f, "wb") as handle:
            pickle.dump(dm_new_fleet, handle, protocol=pickle.HIGHEST_PROTOCOL)

    return dm_new_fleet


### Passenger new fleet Switzerland + Vaud: 2005 - new
BUS_VEHICLE_TYPES = ("Coach, bus", "Articulated bus")


def subtract_buses_from_passenger_vehicles(dm_new_fleet, dm_new_bus):
    """Remove new coaches and buses from "Passenger vehicles" (in place).

    "Passenger vehicles" (SDMX code 200) = minibuses + coaches and buses. Coaches and
    buses belong to the bus fleet, so only minibuses are left in it (counted as LDV).

    Args:
        dm_new_fleet (DataMatrix): raw new registrations, with "Passenger vehicles"
            in Categories1 and the raw fuel labels in Categories2.
        dm_new_bus (DataMatrix): raw new registrations of BUS_VEHICLE_TYPES, same
            dimensions.
    """
    dm_bus = dm_new_bus.copy()
    dm_bus.groupby(
        {"Passenger vehicles": list(BUS_VEHICLE_TYPES)},
        dim="Categories1",
        inplace=True,
    )
    dm_bus.filter(
        {
            "Country": dm_new_fleet.col_labels["Country"],
            "Years": dm_new_fleet.col_labels["Years"],
        },
        inplace=True,
    )
    # The API only returns fuels with data: add the missing ones as 0
    missing = [
        f
        for f in dm_new_fleet.col_labels["Categories2"]
        if f not in dm_bus.col_labels["Categories2"]
    ]
    if missing:
        dm_bus.add(0.0, dim="Categories2", col_label=missing, dummy=True)
    for col in ["Country", "Years", "Categories2"]:
        dm_bus.sort(col)
        dm_new_fleet.sort(col)
    if dm_bus.col_labels["Categories2"] != dm_new_fleet.col_labels["Categories2"]:
        raise ValueError("Bus and passenger new fleet fuels do not match")
    arr_bus = np.nan_to_num(dm_bus[:, :, :, "Passenger vehicles", :])
    arr_pv = np.nan_to_num(dm_new_fleet[:, :, :, "Passenger vehicles", :])
    dm_new_fleet[:, :, :, "Passenger vehicles", :] = np.maximum(arr_pv - arr_bus, 0)
    return dm_new_fleet


def extract_passenger_new_fleet_by_tech(dm_new_fleet):
    # Sum all months
    dm_new_fleet.groupby(
        {"tra_passenger_new-vehicles": ".*"}, dim="Variables", regex=True, inplace=True
    )

    # The raw data is already fetched filtered to just these vehicle-type categories
    # (see get_new_fleet_by_tech_raw), so just rename them to the transport module's labels
    dm_pass_new_fleet = dm_new_fleet.copy()
    # "Passenger vehicles" is counted as LDV once its coaches and buses are removed
    # (see subtract_buses_from_passenger_vehicles): what is left is minibuses.
    dm_pass_new_fleet.groupby(
        {
            "LDV": ["Passenger cars", "Passenger vehicles"],
            "2W": ["Motorcycles"],
        },  # "Light motor vehicle", "Heavy motor vehicle"
        dim="Categories1",
        regex=False,
        inplace=True,
    )

    # Filter new technologies
    # (this is needed to later allocate the vehicle fleet "Other" category to the new technologies)
    new_technologies = [
        "Fuel cell electric vehicle (FCEV)",
        "Diesel: hybrid electric vehicle (HEV)",
        "Petrol: hybrid electric vehicle (HEV)",
        "Plug-in hybrid electric vehicle (PHEV): petrol",
        "Plug-in hybrid electric vehicle (PHEV): diesel",
        "Gas (mono- and bi-fuel)",
    ]
    dm_new_tech = dm_pass_new_fleet.filter({"Categories2": new_technologies})

    # Map fuel technology to transport module category
    dict_tech = {
        "FCEV": ["Fuel cell electric vehicle (FCEV)"],
        "BEV": ["Battery electric vehicle (BEV)"],
        "ICE-diesel": ["Diesel: conventional", "Diesel: hybrid electric vehicle (HEV)"],
        "ICE-gasoline": [
            "Petrol: conventional",
            "Petrol: hybrid electric vehicle (HEV)",
        ],
        "PHEV-diesel": ["Plug-in hybrid electric vehicle (PHEV): diesel"],
        "PHEV-gasoline": ["Plug-in hybrid electric vehicle (PHEV): petrol"],
        "ICE-gas": ["Gas (mono- and bi-fuel)"],
    }
    dm_pass_new_fleet.groupby(dict_tech, dim="Categories2", regex=False, inplace=True)
    # Note: unlike the old STAT-TAB source, the new source has no data rows at all for
    # "No motor" fuel under passenger cars/motorcycles, so there's nothing to drop here.
    # Check that other categories are only a small contribution

    # If Other is more than 1% you should account for it

    dm_pass_new_fleet = utils.drop_if_smaller_than_0_01(
        dm_pass_new_fleet, cat_to_drop="Categories2", col_to_drop="Other"
    )

    dm_pass_new_fleet.sort("Country")
    return dm_pass_new_fleet, dm_new_tech


### New fleet Switzerland: 1990 - now
# New registration of road model vehicles
# download csv file FSO number gr-e-11.03.02.02.01a
# https://www.bfs.admin.ch/asset/en/30305446
def get_new_fleet(file, first_year):
    df = pd.read_csv(file)
    for col in df.columns:
        df.rename(columns={col: col + "[number]"}, inplace=True)
    df.rename(columns={"X.1[number]": "Years"}, inplace=True)
    df["Country"] = "Switzerland"
    dm_new_fleet_CH = DataMatrix.create_from_df(df, num_cat=0)
    dm_pass_new_fleet_CH = dm_new_fleet_CH.groupby(
        {
            "tra_passenger_new-vehicles_LDV": "passenger.*",
            "tra_passenger_new-vehicles_2W": "motorcycles",
        },
        dim="Variables",
        regex=True,
        inplace=False,
    )
    dm_pass_new_fleet_CH.deepen()

    # Keep only years before 2005
    old_yrs_series = [
        yr for yr in dm_pass_new_fleet_CH.col_labels["Years"] if yr < first_year
    ]
    dm_pass_new_fleet_CH.filter({"Years": old_yrs_series}, inplace=True)

    return dm_pass_new_fleet_CH


def get_passenger_stock_fleet_by_tech_raw(agency: str, dataflow: str, file: str):
    """Get data of the swiss stat api database : stock of road vehicles by vehicle group and type.
    Comment on data:
    - From the reference year 2018 onwards, the stock of road vehicles includes all civilian vehicles registered in Switzerland as of 30 September,
    including those with a holder's address abroad (around 0.2% of all vehicles in 2018).
    Up to and including 2017, only vehicles with a  holder's address in Switzerland are reported.
    Due to an revision of the vehicle register (IVZ), the comparability of data from 2022 onwards with that
    of previous years is subject to some minor limitations: A total of around 34,000 vehicles with export licence plates that
    are no longer in Switzerland were removed from the vehicle stock statistics in 2022.
    The vehicle types are defined in the Ordinance on the Technical Requirements for Road Vehicles (RVTRO).
    All 2005–2024 data were revised when the 2025 results were published on 4.2.2026.
    - From the reference year 2018 (introduction of IVZ vehicle register) onwards, the canton has been determined according to the information on the number plate.
    In the years up to and including 2017 the canton was determined based on the holder's address.
    Comparability of cantonal data from 2018 onwards with previous years is therefore limited.
    Args:
        agency (str): Agency of the swiss stats database
        dataflow (str): dataflow of the swiss stats database
        file (str): File path for local data

    Raises:
        ValueError: Error when call to the database fails

    Returns:
        DataMatrix: data from the api formatted as a datamatrix:
            - Categories1 : vehicle type (LDV, 2W)
            - Categories2 : fuel type (ICE-Diesel, ICE-Petrol...)
    """
    try:
        with open(file, "rb") as handle:
            dm_fleet = pickle.load(handle)
    except OSError:
        structure, title = get_data_api_swiss_stats(agency, dataflow, mode="example")

        passenger_cat = [
            "Passenger vehicles",
            "Motorcycles",
            "Passenger cars",
        ]
        # We want all ages categories except total whic is just the sum of the categories
        fuel_list = [
            fuel
            for fuel in structure["UV_RV_FUEL"]
            if fuel not in ["Total", "No motor"]
        ]
        car_age_list = ["Total"]

        filtering = {
            "UV_HGDE_KT": utils.swiss_stats_canton_filter(),
            "TIME_PERIOD": structure["TIME_PERIOD"],
            "UV_RV_VEHICLE_AGE": car_age_list,
            "UV_RV_VEHICLE_GROUP_AND_TYPE": passenger_cat,
            "UV_RV_FUEL": fuel_list,
            "UV_RV_OWNER_TYPE": ["Total"],
        }
        mapping_dim = {
            "Country": "UV_HGDE_KT",
            "Years": "TIME_PERIOD",
            "Variables": "UV_RV_VEHICLE_AGE",
            "Categories1": "UV_RV_VEHICLE_GROUP_AND_TYPE",
            "Categories2": "UV_RV_FUEL",
        }

        # Extract new fleet (already annual, unlike the old STAT-TAB source which was
        # monthly-only and had to be summed across all 12 months to get yearly totals)
        dm_fleet = get_data_api_swiss_stats(
            agency,
            dataflow,
            mode="extract",
            filter=filtering,
            mapping_dims=mapping_dim,
            units=["number"] * len(car_age_list),
        )
        if dm_fleet is None:
            raise ValueError(f"API returned None for {agency},{dataflow}")

        utils.rename_swiss_stats_cantons(dm_fleet)
        dm_fleet.sort("Years")

        current_file_directory = os.path.dirname(os.path.abspath(__file__))
        f = os.path.join(current_file_directory, file)
        with open(f, "wb") as handle:
            pickle.dump(dm_fleet, handle, protocol=pickle.HIGHEST_PROTOCOL)

    # Group all vehicles independently of immatriculation data
    dm_fleet.rename_col(
        "Total_Variables", "tra_passenger_vehicle-fleet", dim="Variables"
    )
    # Group passenger vehicles as LDV and motorcycles as 2W
    dm_fleet.groupby(
        {"LDV": ".*Passenger.*", "2W": ".*Motorcycles"},
        dim="Categories1",
        regex=True,
        inplace=True,
    )
    # Map fuel technology to transport module category. Other category cannot be removed as it is above 1%
    # Map fuel technology to transport module category
    dict_tech = {
        "FCEV": ["Fuel cell electric vehicle (FCEV)"],
        "BEV": ["Battery electric vehicle (BEV)"],
        "ICE-diesel": ["Diesel: conventional", "Diesel: hybrid electric vehicle (HEV)"],
        "ICE-gasoline": [
            "Petrol: conventional",
            "Petrol: hybrid electric vehicle (HEV)",
        ],
        "PHEV-diesel": ["Plug-in hybrid electric vehicle (PHEV): diesel"],
        "PHEV-gasoline": ["Plug-in hybrid electric vehicle (PHEV): petrol"],
        "ICE-gas": ["Gas (mono- and bi-fuel)"],
    }
    dm_fleet.groupby(dict_tech, dim="Categories2", regex=False, inplace=True)

    dm_fleet = utils.drop_if_smaller_than_0_01(dm_fleet)

    dm_fleet.sort("Country")
    dm_fleet.sort("Categories2")

    return dm_fleet


def get_passenger_stock_fleet_by_tech_raw_local_archive(table_id, file):
    # New fleet data are heavy, download them only once
    try:
        with open(file, "rb") as handle:
            dm_fleet = pickle.load(handle)
    except OSError:
        translation_fuels = {
            "Benzin": "Petrol",
            "Diesel": "Diesel",
            "Elektrisch": "Electricity",
            "Anderer": "Other",
            "Ohne Motor": "Without motor",
        }
        translation_date = {
            "Vor 1960": "Before 1960",
            "Unbekannt": "Unknown",
        }
        # BFS short canton labels (e.g. "Bern / Berne", "Basel-Stadt", "Zürich") to the
        # country_list names, using the same label sets as rename_cantons()
        short_to_name = dict(
            zip(CANTONS_LABEL_VARIANTS["short"], CANTONS_RENAME_TARGET, strict=True)
        )
        df_cantons = pd.read_csv(f"data/{table_id}.csv", sep=";", header=1)["Jahr"]
        translation_country = {"Schweiz": "Switzerland"}
        for label in df_cantons.dropna().unique():
            short = label.split(" /")[0].replace("-", " ")
            if short in short_to_name:
                translation_country[label] = short_to_name[short]
        translation_vehicle_type = {
            "> Personenwagen": "> Passenger cars",
            "> Sachentransportfahrzeuge": "> Goods transport vehicles",
            "> Landwirtschaftsfahrzeuge": "> Agricultural vehicles",
            "> Anhänger": "> Trailers",
            "> Motorräder": "> Motorcycles",
            "> Personentransportfahrzeuge": "> Passenger transport vehicles",
            "> Industriefahrzeuge": "> Industrial vehicles",
        }

        df = pd.read_csv(f"data/{table_id}.csv", sep=";", header=1)
        # Clean dataframe from the csv file
        df.replace(translation_fuels, inplace=True)
        df.replace(translation_date, inplace=True)
        df.replace(translation_country, inplace=True)
        df.replace(translation_vehicle_type, inplace=True)

        df.rename(
            columns={
                "Jahr": "Country",
                "Unnamed: 1": "Categories1",
                "Unnamed: 2": "Variables",
                "Unnamed: 3": "Categories2",
            },
            inplace=True,
        )
        df.ffill(inplace=True)
        main_cat = list(set([cat for cat in df["Categories1"] if ">" in cat]))
        passenger_cat = [
            cat for cat in main_cat if "Passenger" in cat or "Motorcycles" in cat
        ]

        df = df[df["Categories1"].isin(passenger_cat)]
        df = df[df["Country"].isin(country_list)]
        df_T = pd.melt(
            df,
            id_vars=["Variables", "Country", "Categories1", "Categories2"],
            var_name="Years",
            value_name="values",
        )
        df_T["Variables"] = (
            df_T["Variables"]
            + "_"
            + df_T["Categories1"]
            + "_"
            + df_T["Categories2"]
            + ["[number]"]
        )
        df_T.drop(columns=["Categories1", "Categories2"], inplace=True)
        df_pivot = df_T.pivot_table(
            index=["Country", "Years"],
            columns=["Variables"],
            values="values",
            aggfunc="sum",
        )

        df_pivot.reset_index(inplace=True)

        # Create datamatrix
        dm_fleet = DataMatrix.create_from_df(df_pivot, num_cat=2)
        with open(file, "wb") as handle:
            pickle.dump(dm_fleet, handle, protocol=pickle.HIGHEST_PROTOCOL)

    # Group all vehicles independently of immatriculation data
    dm_fleet.groupby(
        {"tra_passenger_vehicle-fleet": ".*"}, dim="Variables", regex=True, inplace=True
    )
    # Group passenger vehicles as LDV and motorcycles as 2W
    dm_fleet.groupby(
        {"LDV": ".*Passenger.*", "2W": ".*Motorcycles"},
        dim="Categories1",
        regex=True,
        inplace=True,
    )
    # Map fuel technology to transport module category. Other category cannot be removed as it is above 1%
    dict_tech = {
        "BEV": ["Electricity"],
        "ICE-diesel": ["Diesel"],
        "ICE-gasoline": ["Petrol"],
    }
    dm_fleet.groupby(dict_tech, dim="Categories2", regex=False, inplace=True)
    dm_fleet.drop(dim="Categories2", col_label="Without motor")
    return dm_fleet


def get_passenger_stock_fleet_by_tech_raw_ofs_api(table_id, file):
    # New fleet data are heavy, download them only once
    try:
        with open(file, "rb") as handle:
            dm_fleet = pickle.load(handle)
    except OSError:
        df = pd.read_csv("data/px-x-1103020100_101.csv", sep=";")
        structure, title = get_data_api_CH(table_id, mode="example")
        # Keep only passenger car main categories
        main_cat = [cat for cat in structure["Vehicle group / type"] if ">" in cat]
        passenger_cat = [
            cat for cat in main_cat if "Passenger" in cat or "Motorcycles" in cat
        ]

        filtering = {
            "Year": structure["Year"],
            "Year of first registration": structure["Year of first registration"],
            "Vehicle group / type": passenger_cat,
            "Canton": ["Switzerland", "Vaud"],
            "Fuel": structure["Fuel"],
        }

        mapping_dim = {
            "Country": "Canton",
            "Years": "Year",
            "Variables": "Year of first registration",
            "Categories1": "Vehicle group / type",
            "Categories2": "Fuel",
        }

        # Extract new fleet
        dm_fleet = get_data_api_CH(
            table_id,
            mode="extract",
            filter=filtering,
            mapping_dims=mapping_dim,
            units=["number"] * len(structure["Year of first registration"]),
        )

        current_file_directory = os.path.dirname(os.path.abspath(__file__))
        f = os.path.join(current_file_directory, file)
        with open(f, "wb") as handle:
            pickle.dump(dm_fleet, handle, protocol=pickle.HIGHEST_PROTOCOL)
    # Group all vehicles independently of immatriculation data
    dm_fleet.groupby(
        {"tra_passenger_vehicle-fleet": ".*"}, dim="Variables", regex=True, inplace=True
    )
    # Group passenger vehicles as LDV and motorcycles as 2W
    dm_fleet.groupby(
        {"LDV": ".*Passenger.*", "2W": ".*Motorcycles"},
        dim="Categories1",
        regex=True,
        inplace=True,
    )
    # Map fuel technology to transport module category. Other category cannot be removed as it is above 1%
    dict_tech = {
        "BEV": ["Electricity"],
        "ICE-diesel": ["Diesel"],
        "ICE-gasoline": ["Petrol"],
    }
    dm_fleet.groupby(dict_tech, dim="Categories2", regex=False, inplace=True)
    dm_fleet.drop(dim="Categories2", col_label="Without motor")
    dm_fleet.sort("Country")

    return dm_fleet


def get_excel_file_sheets(file_url, local_filename):
    if not os.path.exists(local_filename):
        response = requests.get(file_url, stream=True)
        # Check if the request was successful
        if response.status_code == 200:
            with open(local_filename, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            print(f"File downloaded successfully as {local_filename}")
        else:
            print(f"Error: {response.status_code}, {response.text}")
    else:
        print(
            f"File {local_filename} already exists. If you want to download again delete the file"
        )
    # The excel file contains multiple sheets
    # load index sheet
    df_index = pd.read_excel(local_filename)
    df_index.drop(columns=["Unnamed: 0", "Unnamed: 3", "Unnamed: 5"], inplace=True)
    df_index.dropna(how="any", inplace=True)
    # Change colummns header
    df_index.rename(
        columns={"Unnamed: 1": "Sheet", "Unnamed: 2": "Theme"}, inplace=True
    )
    df_index = df_index[1:]  # take the data less the header row
    sheet_fleet = list(
        df_index.loc[
            df_index["Theme"].str.strip() == "Moyens de transport: véhicules"
        ].Sheet
    )[0]
    sheet_passenger = list(
        df_index.loc[
            df_index["Theme"].isin(["Personnes transportées", "Voyageurs transportés"])
        ].Sheet
    )[0]
    sheet_pkm = list(
        df_index.loc[
            df_index["Theme"].isin(["Personnes-kilomètres", "Voyageurs-kilomètres"])
        ].Sheet
    )[0]
    sheet_vkm = list(
        df_index.loc[
            df_index["Theme"]
            == "Utilisation du système: prestations kilométriques, ponctualité et indices des prix"
        ].Sheet
    )[0]

    df_fleet = pd.read_excel(local_filename, sheet_name=sheet_fleet.replace(".", "_"))
    df_nb_passenger = pd.read_excel(
        local_filename, sheet_name=sheet_passenger.replace(".", "_")
    )
    df_pkm = pd.read_excel(local_filename, sheet_name=sheet_pkm.replace(".", "_"))
    df_vkm = pd.read_excel(local_filename, sheet_name=sheet_vkm.replace(".", "_"))

    DF_dict = {
        "Passenger fleet": df_fleet,
        "Passenger transported": df_nb_passenger,
        "Passenger pkm": df_pkm,
        "Passenger vkm": df_vkm,
    }

    return DF_dict


def get_fleet_bus(file, agency="CH1.MFZ_IVS", dataflow="DF_MFZ_2"):
    """Extract data from the dataset Stock of passenger transport vehicles by technical characteristics
    Returns:
        dm_bus_fleet: dm with the bus type  as variable and the fuel as Categories 1
    """
    # New fleet data are heavy, download them only once
    try:
        with open(file, "rb") as handle:
            dm_fleet_bus = pickle.load(handle)
    except OSError:
        structure, title = get_data_api_swiss_stats(agency, dataflow, mode="example")

        cantons_list = country_list
        d = {
            "Switzerland": "Total",
            "Basel Landschaft": "Basel-Landschaft",
            "Basel Stadt": "Basel-Stadt",
        }

        cantons_list = [d.get(v, v) for v in country_list]

        vehicle_type_list = ["Coach, bus", "Articulated bus"]
        fuel_list = [fuel for fuel in structure["UV_RV_FUEL"] if fuel != "Total"]
        filtering = {
            "FREQ": "Annual",
            "UV_RV_VEHICLE_TYPE": vehicle_type_list,
            "UV_RV_SEATS": ["Total"],
            "UV_RV_STANDING_PLACES": ["Total"],
            "UV_RV_BODY_SHAPE": ["Total"],
            "UV_RV_FUEL": fuel_list,
            "UV_HGDE_KT": cantons_list,  # "Total" = all of Switzerland
        }

        mapping_dim = {
            "Country": "UV_HGDE_KT",
            "Years": "TIME_PERIOD",
            "Variables": "UV_RV_VEHICLE_TYPE",
            "Categories1": "UV_RV_FUEL",
        }

        # Extract new fleet (already annual, unlike the old STAT-TAB source which was
        # monthly-only and had to be summed across all 12 months to get yearly totals)
        dm_fleet_bus = get_data_api_swiss_stats(
            agency,
            dataflow,
            mode="extract",
            filter=filtering,
            mapping_dims=mapping_dim,
            units=["number"] * len(vehicle_type_list),
        )
        if dm_fleet_bus is None:
            raise ValueError(f"API returned None for {agency},{dataflow}")
        dm_fleet_bus.rename_col("Total_Country", "Switzerland", dim="Country")
        dm_fleet_bus.sort("Years")

        current_file_directory = os.path.dirname(os.path.abspath(__file__))
        f = os.path.join(current_file_directory, file)
        with open(f, "wb") as handle:
            pickle.dump(dm_fleet_bus, handle, protocol=pickle.HIGHEST_PROTOCOL)

    # Number of registered buses and coaches (all owners), by canton and technology.
    # The register has no trolleybuses: they are added from the FSO public transport
    # statistics (see build_bus_fleet_from_register in passenger_fleet_pipeline).
    dm_fleet_bus = dm_fleet_bus.groupby(
        {"tra_passenger_vehicle-fleet": dm_fleet_bus.col_labels["Variables"]},
        dim="Variables",
        inplace=False,
    ).copy()
    utils.rename_swiss_stats_cantons(dm_fleet_bus)
    # "Other" (7-34 vehicles in Switzerland) is counted as diesel
    dict_tech = {
        "FCEV": ["Fuel cell electric vehicle (FCEV)"],
        "BEV": ["Battery electric vehicle (BEV)"],
        "ICE-diesel": [
            "Diesel: conventional",
            "Diesel: hybrid electric vehicle (HEV)",
            "Other",
        ],
        "ICE-gasoline": [
            "Petrol: conventional",
            "Petrol: hybrid electric vehicle (HEV)",
        ],
        "PHEV-gasoline": ["Plug-in hybrid electric vehicle (PHEV): petrol"],
        "ICE-gas": ["Gas (mono- and bi-fuel)"],
    }
    dm_fleet_bus.groupby(dict_tech, dim="Categories1", regex=False, inplace=True)
    dm_fleet_bus.array = np.nan_to_num(dm_fleet_bus.array)

    years_in = [y for y in years_ots if y in dm_fleet_bus.col_labels["Years"]]
    dm_fleet_bus.filter({"Years": years_in, "Country": country_list}, inplace=True)
    dm_fleet_bus.sort("Country")
    dm_fleet_bus.sort("Categories1")
    return dm_fleet_bus


def extract_public_passenger_fleet(df, years_ots):
    # Change headers
    new_header = df.iloc[2]
    new_header.values[0] = "Variables"
    df.columns = new_header
    df = df[3:].copy()
    # Remove nans and empty columns/rows
    df.drop(columns=np.nan, inplace=True)
    df.set_index("Variables", inplace=True)
    df.dropna(axis=0, how="all", inplace=True)
    df.dropna(axis=1, how="all", inplace=True)
    # Filter rows that contain at least one number (integer or float)
    df = df[df.apply(lambda row: row.map(pd.api.types.is_number), axis=1).any(axis=1)]
    df = df.loc[
        :, df.apply(lambda col: col.map(pd.api.types.is_number)).any(axis=0)
    ].copy()
    # Extract only the data we are interested in:
    # Electrique and Diesel here below refers to the engine type of rails
    vehicles_vars = [
        "Voitures personnes (voitures de commande isolées, automotrices et éléments de rames automotrices inclus)",
        "Voitures personness (voitures de commande isolées, automotrices et éléments de rames automotrices inclus)",
        "Trolleybus",
        "Tram",
        "Autobus",
    ]
    df_pass_public_veh = df.loc[vehicles_vars].copy()

    df_pass_public_veh = df_pass_public_veh.apply(
        lambda col: pd.to_numeric(col, errors="coerce")
    )
    # df_pass_public_veh = df_pass_public_veh.applymap(lambda x: pd.to_numeric(x, errors='coerce'))
    df_pass_public_veh.reset_index(inplace=True)
    df_pass_public_veh["Variables"] = df_pass_public_veh["Variables"].str[:10]
    df_pass_public_veh = df_pass_public_veh.groupby(["Variables"]).sum()
    df_pass_public_veh.reset_index(inplace=True)

    # Pivot the dataframe
    df_pass_public_veh["Country"] = "Switzerland"
    df_T = pd.melt(
        df_pass_public_veh,
        id_vars=["Variables", "Country"],
        var_name="Years",
        value_name="values",
    )
    df_pivot = df_T.pivot_table(
        index=["Country", "Years"],
        columns=["Variables"],
        values="values",
        aggfunc="sum",
    )
    df_pivot = df_pivot.add_suffix("[number]")
    df_pivot = df_pivot.add_prefix("tra_passenger_vehicle-fleet_")
    df_pivot.reset_index(inplace=True)

    dm_fleet = DataMatrix.create_from_df(df_pivot, num_cat=1)
    map_cat = {
        "bus_CEV": ["Trolleybus"],
        "bus_ICE-diesel": ["Autobus"],
        "metrotram_mt": ["Tram"],
        "rail_CEV": ["Voitures p"],
    }
    dm_fleet.groupby(map_cat, dim="Categories1", inplace=True)
    mask = dm_fleet.array == 0
    dm_fleet.array[mask] = np.nan
    add_missing_ots_years(
        dm_fleet,
        startyear=dm_fleet.col_labels["Years"][0],
        baseyear=dm_fleet.col_labels["Years"][-1],
    )
    dm_fleet.fill_nans(dim_to_interp="Years")
    # Extrapolate based on 2010 values onwards
    years_init = [y for y in dm_fleet.col_labels["Years"] if y >= 2010]
    dm_tmp = dm_fleet.filter({"Years": years_init})
    years_extract = [y for y in years_ots if y >= 2010]
    linear_fitting(dm_tmp, years_extract)
    # Join historical values with extrapolated ones
    dm_fleet.drop(dim="Years", col_label=years_init)
    dm_fleet.append(dm_tmp, dim="Years")

    # We have extracted the total number of wagon (as 'rail')
    # and then the number of motorised wagon by electric and diesel (as 'rail_CEV', 'rail_ICE-diesel')
    # we want to distribute the number of wagon by diesel and electric
    dm_fleet.deepen()

    return dm_fleet


def extract_public_passenger_pkm(df, years_ots):
    # Change headers
    new_header = df.iloc[2]
    new_header.values[0] = "Variables"
    df.columns = new_header
    df = df[3:].copy()
    # Remove nans and empty columns/rows
    df.drop(columns=np.nan, inplace=True)
    df.set_index("Variables", inplace=True)
    df.dropna(axis=0, how="all", inplace=True)
    df.dropna(axis=1, how="all", inplace=True)
    # Filter rows that contain at least one number (integer or float)
    df = df[df.apply(lambda row: row.map(pd.api.types.is_number), axis=1).any(axis=1)]
    df = df.loc[
        :, df.apply(lambda col: col.map(pd.api.types.is_number)).any(axis=0)
    ].copy()
    # Vars to keep
    vars_to_keep = [
        "Chemins de fer",
        "Chemins de fer à crémaillère",
        "Tram",
        "Trolleybus",
        "Autobus",
    ]
    df_pkm = df.loc[vars_to_keep]
    # Convert ... to numerics
    df_pkm = df_pkm.apply(lambda col: pd.to_numeric(col, errors="coerce"))
    # df_pkm = df_pkm.applymap(lambda x: pd.to_numeric(x, errors='coerce'))
    df_pkm.reset_index(inplace=True)

    # Pivot the dataframe
    df_pkm["Country"] = "Switzerland"
    df_T = pd.melt(
        df_pkm, id_vars=["Variables", "Country"], var_name="Years", value_name="values"
    )
    df_pivot = df_T.pivot_table(
        index=["Country", "Years"],
        columns=["Variables"],
        values="values",
        aggfunc="sum",
    )
    df_pivot = df_pivot.add_suffix("[Mpkm]")
    df_pivot = df_pivot.add_prefix("tra_passenger_transport-demand_")
    df_pivot.reset_index(inplace=True)

    # Create datamatrix
    dm = DataMatrix.create_from_df(df_pivot, num_cat=1)
    # Convert 0 to np.nan
    cat_map = {
        "bus": ["Autobus", "Trolleybus"],
        "metrotram": ["Tram"],
        "rail": ["Chemins de fer", "Chemins de fer à crémaillère"],
    }
    dm.groupby(cat_map, dim="Categories1", inplace=True)
    mask = dm.array == 0
    dm.array[mask] = np.nan

    # Extrapolate based on 2020 values onwards
    years_init = [y for y in dm.col_labels["Years"] if y >= 2020]
    dm_tmp = dm.filter({"Years": years_init})
    years_extract = [y for y in years_ots if y >= 2020]
    linear_fitting(dm_tmp, years_extract)
    # Join historical values with extrapolated ones
    dm.drop(dim="Years", col_label=years_init)
    dm.append(dm_tmp, dim="Years")
    # Back-extrapolate (use data until 2019 - Covid-19)
    years_tmp = [y for y in dm.col_labels["Years"] if y <= 2019]
    dm_tmp = dm.filter({"Years": years_tmp})
    years_extract = [y for y in years_ots if y <= 2019]
    linear_fitting(dm_tmp, years_extract)
    dm.drop(dim="Years", col_label=years_tmp)
    dm.append(dm_tmp, dim="Years")
    dm.sort("Years")
    dm.change_unit(
        "tra_passenger_transport-demand", 1e6, old_unit="Mpkm", new_unit="pkm"
    )

    return dm


def extract_public_passenger_vkm(df, years_ots, split_bus=False):
    """FSO public transport vkm (table T5). With split_bus, "Autobus" and
    "Trolleybus" are kept apart (as "autobus" and "trolleybus") instead of being
    grouped as "bus"."""
    # Change headers
    new_header = df.iloc[2]
    new_header.values[0] = "Variables"
    df.columns = new_header
    df = df[3:].copy()
    # Remove nans and empty columns/rows
    df.drop(columns=np.nan, inplace=True)
    df.set_index("Variables", inplace=True)
    df.dropna(axis=0, how="all", inplace=True)
    df.dropna(axis=1, how="all", inplace=True)
    # Filter rows that contain at least one number (integer or float)
    df = df[df.apply(lambda row: row.map(pd.api.types.is_number), axis=1).any(axis=1)]
    df = df.loc[
        :, df.apply(lambda col: col.map(pd.api.types.is_number)).any(axis=0)
    ].copy()
    # Vars to keep
    vars_to_keep = [
        "Chemins de fer",
        "Chemins de fer à crémaillère",
        "Tram",
        "Trolleybus",
        "Autobus",
    ]
    df_vkm = df.loc[vars_to_keep].copy()
    # Convert ... to numerics
    df_vkm = df_vkm.apply(lambda col: pd.to_numeric(col, errors="coerce"))
    # df_vkm = df_vkm.applymap(lambda x: pd.to_numeric(x, errors='coerce'))
    df_vkm.reset_index(inplace=True)

    # Pivot the dataframe
    df_vkm["Country"] = "Switzerland"
    df_T = pd.melt(
        df_vkm, id_vars=["Variables", "Country"], var_name="Years", value_name="values"
    )
    df_pivot = df_T.pivot_table(
        index=["Country", "Years"],
        columns=["Variables"],
        values="values",
        aggfunc="sum",
    )
    df_pivot = df_pivot.add_suffix("[1000vkm]")
    df_pivot = df_pivot.add_prefix("tra_passenger_transport-demand-vkm_")
    df_pivot.reset_index(inplace=True)

    # Create datamatrix
    dm = DataMatrix.create_from_df(df_pivot, num_cat=1)

    # Convert 0 to np.nan
    cat_map = {
        "bus": ["Autobus", "Trolleybus"],
        "metrotram": ["Tram"],
        "rail": ["Chemins de fer", "Chemins de fer à crémaillère"],
    }
    if split_bus:
        del cat_map["bus"]
        cat_map["autobus"] = ["Autobus"]
        cat_map["trolleybus"] = ["Trolleybus"]
    dm.groupby(cat_map, dim="Categories1", inplace=True)
    mask = dm.array == 0
    dm.array[mask] = np.nan

    # Extrapolate based on 2010 values onwards
    years_init = [y for y in dm.col_labels["Years"] if y >= 2015 and y != 2020]
    dm_tmp = dm.filter({"Years": years_init})
    years_extract = [y for y in years_ots if y >= 2015]
    linear_fitting(dm_tmp, years_extract)
    dm_tmp.drop(dim="Years", col_label=2020)
    # Join historical values with extrapolated ones
    dm.drop(dim="Years", col_label=years_init)
    dm.append(dm_tmp, dim="Years")
    dm.sort("Years")
    linear_fitting(dm, years_ots)
    dm.change_unit(
        "tra_passenger_transport-demand-vkm", 1000, old_unit="1000vkm", new_unit="vkm"
    )

    return dm

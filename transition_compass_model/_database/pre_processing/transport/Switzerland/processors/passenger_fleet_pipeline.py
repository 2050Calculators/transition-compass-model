################################
#####   VEHICLE FLEET  #########
################################

import os

import numpy as np

from transition_compass_model._database.pre_processing.params import (
    country_list,
)
from transition_compass_model._database.pre_processing.transport.Switzerland.get_data_functions import (
    passenger_fleet as get_data,
)
from transition_compass_model._database.pre_processing.transport.Switzerland.processors.transport_demand_pipeline import (
    run as demand_pkm_vkm_run,
)
from transition_compass_model.model.common.auxiliary_functions import (
    load_pop,
)


def downscale_public_fleet_canton(dm_public_fleet, dm_pkm):
    dm_public_fleet.sort("Categories1")
    dm_public_pkm = dm_pkm.filter(
        {"Categories1": dm_public_fleet.col_labels["Categories1"]}
    )
    idx_public_pkm = dm_public_pkm.idx
    cantons_list = [i for i in country_list if i != "Switzerland"]
    # cantons_idx =
    for canton in cantons_list:
        arr_ratio_pkm = (
            dm_public_pkm.array[idx_public_pkm[canton], :, :, :]
            / dm_public_pkm.array[idx_public_pkm["Switzerland"], :, :, :]
        )
        idx = dm_public_fleet.idx
        arr_canton = (
            dm_public_fleet.array[idx["Switzerland"], :, :, :, :]
            * arr_ratio_pkm[..., np.newaxis]
        )
        dm_public_fleet.add(arr_canton, dim="Country", col_label=canton)
    return dm_public_fleet


def compute_passenger_new_fleet(
    agency_new_veh,
    dataflow_new_veh,
    file_new_veh_ots1,
    file_new_veh_ots2,
    file_new_bus,
):
    """
    Compute the new passenger fleet by technology for Switzerland and Vaud.

    Args:
        agency_new_veh (str): The Swiss Stats SDMX agency ID for the new vehicle registrations dataflow.
        dataflow_new_veh (str): The Swiss Stats SDMX dataflow ID for the new vehicle registrations data.
        file_new_veh_ots1 (str): The path to the file containing new vehicle data for the first period.
        file_new_veh_ots2 (str): The path to the file containing new vehicle data for the second period.
        file_new_bus (str): The path to the cache of new coaches and buses (2005 - now),
            subtracted from "Passenger vehicles" (LDV).

    Returns:
        DataMatrix: dm_new_fleet_tech The computed passenger fleet by technology for Switzerland and Vaud.
        DataMatrix: dm_new_tech is the number of new vehicles for new technologies (used to allocate "Other" category in dm_pass_fleet
    """

    ### Add new fleet Vaud 1990 - 2004
    def compute_new_fleet_canton(dm_CH, dm_tech):
        # Extract the cantonal % of the swiss new vehicles in 2005 and uses it to determine Vaud fleet in 1990-2004
        dm_tmp = dm_tech.group_all(dim="Categories2", inplace=False)
        idx = dm_tmp.idx
        cantons_list = [i for i in country_list if i != "Switzerland"]
        dm = dm_CH.copy()
        for canton in cantons_list:
            arr_shares = (
                dm_tmp.array[idx[canton], 0, :, :]
                / dm_tmp.array[idx["Switzerland"], 0, :, :]
            )
            idx_ch = dm_CH.idx
            arr_VD = (
                dm_CH.array[idx_ch["Switzerland"], :, :, :]
                * arr_shares[np.newaxis, :, :]
            )

            dm.add(arr_VD, dim="Country", col_label=canton)
        dm.sort("Country")
        return dm

    ### New Passenger fleet for Switzerland and Vaud from 1990-2023
    def compute_new_fleet_tech_all_ots(
        dm_new_fleet_tech_ots1, dm_pass_new_fleet_ots2, first_year
    ):
        # Applied 2005 share by technology to 1990-2005 period
        dm_new_fleet_tech_ots1.normalise(
            dim="Categories2", inplace=True, keep_original=True
        )
        dm_new_fleet_tech_ots1.sort("Country")

        if (
            dm_new_fleet_tech_ots1.col_labels["Categories1"]
            != dm_pass_new_fleet_ots2.col_labels["Categories1"]
        ):
            raise ValueError("Make sure categories match")
        if (
            dm_new_fleet_tech_ots1.col_labels["Country"]
            != dm_pass_new_fleet_ots2.col_labels["Country"]
        ):
            raise ValueError("Make sure Country match")
        # Multiply historical data on new fleet by 2005 technology share to obtain fleet by technology
        arr = (
            dm_pass_new_fleet_ots2[:, :, "tra_passenger_new-vehicles", :, np.newaxis]
            * dm_new_fleet_tech_ots1[
                :, first_year, np.newaxis, "tra_passenger_new-vehicles_share", :, :
            ]
        )
        arr = arr[:, :, np.newaxis, :, :]

        dm_new_fleet_tech_ots1.drop(
            dim="Variables", col_label="tra_passenger_new-vehicles_share"
        )
        dm_new_fleet_tech = dm_new_fleet_tech_ots1.copy()
        dm_new_fleet_tech.add(
            arr, dim="Years", col_label=dm_pass_new_fleet_ots2.col_labels["Years"]
        )
        dm_new_fleet_tech.sort("Years")

        return dm_new_fleet_tech

    # New fleet Switzerland + Vaud: 2005 - now (by technology)
    dm_new_fleet_tech_ots1 = get_data.get_new_fleet_by_tech_raw(
        agency_new_veh, dataflow_new_veh, file_new_veh_ots1
    )
    dm_new_fleet_tech_ots1.filter({"Country": country_list}, inplace=True)
    # Coaches and buses are in the bus fleet: remove them from "Passenger vehicles".
    # Before 2005 there is no split; new buses are about 0.2% of new LDV, so this is
    # left as is.
    dm_new_bus = get_data.get_new_fleet_by_tech_raw(
        agency_new_veh,
        dataflow_new_veh,
        file_new_bus,
        vehicle_types=get_data.BUS_VEHICLE_TYPES,
    )
    get_data.subtract_buses_from_passenger_vehicles(dm_new_fleet_tech_ots1, dm_new_bus)
    # Passenger new fleet Switzerland + Vaud: 2005 - new (by technology)
    dm_pass_new_fleet_tech_ots1, dm_new_tech = (
        get_data.extract_passenger_new_fleet_by_tech(dm_new_fleet_tech_ots1)
    )
    first_year = dm_pass_new_fleet_tech_ots1.col_labels["Years"][0]
    # New fleet Switzerland 1990 - 2004
    dm_pass_new_fleet_CH_ots2 = get_data.get_new_fleet(file_new_veh_ots2, first_year)
    # Add new fleet Vaud 1990 - 2004
    dm_pass_new_fleet_ots2 = compute_new_fleet_canton(
        dm_pass_new_fleet_CH_ots2, dm_pass_new_fleet_tech_ots1
    )
    # Compute technology shares 1990 - 2004
    dm_new_fleet_tech = compute_new_fleet_tech_all_ots(
        dm_pass_new_fleet_tech_ots1, dm_pass_new_fleet_ots2, first_year
    )
    return dm_new_fleet_tech, dm_new_tech


def allocate_other_to_new_technologies(dm_fleet, dm_new_tech):
    dm_fleet_other = dm_fleet.filter({"Categories2": ["Other"]})
    # dm_fleet_other.group_all('Categories2')
    dm_fleet_other.filter({"Years": dm_new_tech.col_labels["Years"]}, inplace=True)
    dm_fleet.drop(dim="Categories2", col_label="Other")

    # Assuming none of the vehicles from 2005 has gone to waste (simplification),
    # the fleet at year Y will be the sum of new_fleet for years <= Y
    # The results are then normalised and the shares are used to allocate other
    dm_new_tech_cumul = dm_new_tech.copy()
    dm_new_tech_cumul.array = np.cumsum(dm_new_tech.array, axis=1)
    dm_new_tech_cumul.normalise(dim="Categories2", inplace=True, keep_original=False)
    # The normalisation returns nan if all values are 0. Then replace with 0
    np.nan_to_num(dm_new_tech_cumul.array, nan=0.0, copy=False)
    # The fleet archive can end before the new-vehicle data (e.g. 2024 vs 2025):
    # keep the common years only
    years_common = [
        y
        for y in dm_new_tech_cumul.col_labels["Years"]
        if y in dm_fleet_other.col_labels["Years"]
    ]
    dm_new_tech_cumul.filter({"Years": years_common}, inplace=True)
    dm_fleet_other.filter({"Years": years_common}, inplace=True)

    # Allocate
    idx = dm_fleet_other.idx
    arr = (
        dm_fleet_other.array[:, :, :, :, idx["Other"], np.newaxis]
        * dm_new_tech_cumul.array
    )
    dm_fleet_other.add(
        arr, dim="Categories2", col_label=dm_new_tech_cumul.col_labels["Categories2"]
    )
    dm_fleet_other.drop(dim="Categories2", col_label="Other")

    # Map fuel technology to transport module category
    # ['Petrol: hybrid electric vehicle (HEV)', 'Diesel: hybrid electric vehicle (HEV)', 'Fuel cell electric vehicle (FCEV)', 'Gas (mono- and bi-fuel)', 'Plug-in hybrid electric vehicle (PHEV): diesel', 'Plug-in hybrid electric vehicle (PHEV): petrol']
    dict_tech = {
        "FCEV": ["Fuel cell electric vehicle (FCEV)"],
        "ICE-diesel": ["Diesel: hybrid electric vehicle (HEV)"],
        "ICE-gasoline": ["Petrol: hybrid electric vehicle (HEV)"],
        "PHEV-diesel": ["Plug-in hybrid electric vehicle (PHEV): diesel"],
        "PHEV-gasoline": ["Plug-in hybrid electric vehicle (PHEV): petrol"],
        "ICE-gas": ["Gas (mono- and bi-fuel)"],
    }
    dm_fleet_other.groupby(dict_tech, dim="Categories2", regex=False, inplace=True)

    dm_fleet_new = dm_fleet.filter(
        {"Years": dm_fleet_other.col_labels["Years"]}, inplace=False
    )
    dm_fleet.drop(dim="Years", col_label=dm_fleet_other.col_labels["Years"])

    idx_f = dm_fleet.idx
    idx_o = dm_fleet_other.idx
    # Diesel
    dm_fleet_new.array[:, :, :, :, idx_f["ICE-diesel"]] = (
        dm_fleet_new.array[:, :, :, :, idx_f["ICE-diesel"]]
        + dm_fleet_other.array[:, :, :, :, idx_o["ICE-diesel"]]
    )
    # Petrol
    dm_fleet_new.array[:, :, :, :, idx_f["ICE-gasoline"]] = (
        dm_fleet_new.array[:, :, :, :, idx_f["ICE-gasoline"]]
        + dm_fleet_other.array[:, :, :, :, idx_o["ICE-gasoline"]]
    )
    dm_fleet_other.drop(dim="Categories2", col_label=["ICE-gasoline", "ICE-diesel"])

    dm_fleet_new.append(dm_fleet_other, dim="Categories2")

    dm_fleet.add(
        0.0,
        dummy=True,
        dim="Categories2",
        col_label=dm_fleet_other.col_labels["Categories2"],
    )
    dm_fleet.append(dm_fleet_new.copy(), dim="Years")
    dm_fleet.sort("Categories2")

    return dm_fleet


def get_public_transport_data(file_url, local_filename, years_ots):
    DF_dict = get_data.get_excel_file_sheets(file_url, local_filename)
    dm_public_fleet = get_data.extract_public_passenger_fleet(
        DF_dict["Passenger fleet"], years_ots
    )
    dm_public_demand_pkm = get_data.extract_public_passenger_pkm(
        DF_dict["Passenger pkm"], years_ots
    )
    dm_public_demand_vkm = get_data.extract_public_passenger_vkm(
        DF_dict["Passenger vkm"], years_ots, split_bus=True
    )

    DM_public = {
        "public_fleet": dm_public_fleet,
        "public_demand-pkm": dm_public_demand_pkm,
        "public_demand-vkm": dm_public_demand_vkm,
    }

    return DM_public


def build_bus_fleet_from_register(dm_public_fleet, dm_bus_register):
    """Bus fleet = every registered bus and coach (FSO vehicle register) + trolleybuses.

    "Bus" is any shared bus or coach, whoever owns it, so the fleet covers the same
    vehicles as the bus pkm / vkm (FSO, coaches included).
      - From 2005: register counts ("Coach, bus" + "Articulated bus", DF_MFZ_2) by
        canton and technology.
      - Before 2005: FSO public transport buses ("Autobus", table T4) times the 2005
        ratio register / Autobus, split with the 2005 canton and technology shares.
      - Trolleybus (CEV): FSO public transport (T4), not in the register. Kept as is.

    Args:
        dm_public_fleet (DataMatrix): public fleet (bus, metrotram, rail) by canton,
            with bus "ICE-diesel" = FSO "Autobus" and bus "CEV" = trolleybus.
        dm_bus_register (DataMatrix): registered buses by canton and technology
            (get_data.get_fleet_bus), 2005 - now.
    Returns:
        DataMatrix: dm_public_fleet with the bus technologies replaced.
    """
    dm_reg = dm_bus_register.copy()
    techs = dm_reg.col_labels["Categories1"]
    for tech in techs:
        if tech not in dm_public_fleet.col_labels["Categories2"]:
            dm_public_fleet.add(np.nan, dim="Categories2", col_label=tech, dummy=True)
    dm_public_fleet.sort("Country")
    dm_reg.sort("Country")
    if dm_reg.col_labels["Country"] != dm_public_fleet.col_labels["Country"]:
        raise ValueError("Bus register and public fleet countries do not match")

    years = dm_public_fleet.col_labels["Years"]
    years_reg = dm_reg.col_labels["Years"]
    first_year = years_reg[0]
    years_before = [y for y in years if y < first_year]

    # Register counts: Country x Years x Tech
    arr_reg = dm_reg.array[:, :, 0, :]
    # 2005 canton x technology shares of the Swiss register total
    arr_2005 = arr_reg[:, 0, :]
    tot_ch_2005 = arr_2005[dm_reg.idx["Switzerland"]].sum()
    arr_share_2005 = arr_2005 / tot_ch_2005
    # Swiss buses before 2005: FSO Autobus x (register / Autobus) in 2005
    autobus_ch = dm_public_fleet[
        "Switzerland", :, "tra_passenger_vehicle-fleet", "bus", "ICE-diesel"
    ]
    ratio = tot_ch_2005 / autobus_ch[years.index(first_year)]
    i_before = [years.index(y) for y in years_before]
    arr_before = (
        autobus_ch[i_before][np.newaxis, :, np.newaxis]
        * ratio
        * arr_share_2005[:, np.newaxis, :]
    )

    idx = dm_public_fleet.idx
    i_reg = [idx[y] for y in years_reg]
    for t, tech in enumerate(techs):
        dm_public_fleet.array[:, i_before, 0, idx["bus"], idx[tech]] = arr_before[
            :, :, t
        ]
        dm_public_fleet.array[:, i_reg, 0, idx["bus"], idx[tech]] = arr_reg[:, :, t]
    return dm_public_fleet


def subtract_buses_from_LDV_stock(dm_pass_fleet, dm_public_fleet):
    """Remove the registered buses and coaches from the LDV stock (in place).

    FSO "Passenger vehicles" (counted as LDV) = minibuses + coaches and buses. The
    coaches and buses are in the bus fleet (build_bus_fleet_from_register), so only
    minibuses stay in LDV. All technologies except trolleybus (CEV) are removed.
    """
    dm_bus = dm_public_fleet.filter(
        {
            "Categories1": ["bus"],
            "Country": dm_pass_fleet.col_labels["Country"],
            "Years": dm_pass_fleet.col_labels["Years"],
        }
    )
    for col in ["Country", "Years"]:
        dm_pass_fleet.sort(col)
        dm_bus.sort(col)
    if dm_bus.col_labels["Years"] != dm_pass_fleet.col_labels["Years"]:
        raise ValueError("Bus fleet and LDV fleet years do not match")
    for tech in dm_bus.col_labels["Categories2"]:
        if tech == "CEV" or tech not in dm_pass_fleet.col_labels["Categories2"]:
            continue
        arr_bus = np.nan_to_num(
            dm_bus[:, :, "tra_passenger_vehicle-fleet", "bus", tech]
        )
        arr_ldv = dm_pass_fleet[:, :, "tra_passenger_vehicle-fleet", "LDV", tech]
        dm_pass_fleet[:, :, "tra_passenger_vehicle-fleet", "LDV", tech] = np.maximum(
            arr_ldv - arr_bus, 0
        )
    return dm_pass_fleet


def run(dm_pkm, years_ots):
    """
    Run the passenger fleet pipeline.

    Args:
        dm_pkm (DataMatrix): DataMatrix of passenger demand in pkm, used to downscale public fleet to Vaud
        years_ots (list): List of years for which to compute the fleet data

    Returns:
        dm_private_fleet (DataMatrix): DataMatrix of private passenger fleet data
        dm_public_fleet (DataMatrix): DataMatrix of public passenger fleet data
        dm_public_vkm_bus (DataMatrix): FSO public transport vkm of Autobus and
            Trolleybus (Switzerland)
    """
    this_dir = os.path.dirname(os.path.abspath(__file__))

    # SECTION New vehicle fleet and technology share LDV, 2W ots
    ##### NEW passenger fleet by technology LDV, 2W
    # Migrated from STAT-TAB (px-x-1103020200_120, no longer available for cantons other
    # than Vaud) to the Swiss Stats SDMX API: "New registrations of road vehicles by
    # vehicle group and type" (agency CH1.MFZ_IVS, dataflow DF_IVS_0_GENERAL)
    agency_new_veh = "CH1.MFZ_IVS"
    dataflow_new_veh = "DF_IVS_0_GENERAL"
    # file is created if it doesn't exist
    file_new_veh_ots1 = os.path.join(
        this_dir, "../data/tra_new_fleet_swiss_stats.pickle"
    )
    # download this from https://www.bfs.admin.ch/asset/en/30305446, download csv file FSO number gr-e-11.03.02.02.01a
    file_new_veh_ots2 = os.path.join(
        this_dir, "../data/tra_new-vehicles_CH_1990-2023.csv"
    )

    # dm_new_tech is the number of new vehicles for new technologies (used to allocate "Other" category in dm_pass_fleet
    file_new_bus = os.path.join(
        this_dir, "../data/tra_new_fleet_bus_swiss_stats.pickle"
    )
    dm_pass_new_fleet, dm_new_tech = compute_passenger_new_fleet(
        agency_new_veh,
        dataflow_new_veh,
        file_new_veh_ots1,
        file_new_veh_ots2,
        file_new_bus,
    )
    dm_pass_new_fleet.filter({"Years": years_ots}, inplace=True)
    dm_new_tech.filter({"Years": years_ots}, inplace=True)

    # SECTION Vehicle fleet and technology share LDV, 2W ots
    #### Passenger fleet by technology (stock) LDV, 2W 1990 -2024
    # https://www.bfs.admin.ch/asset/fr/px-x-1103020100_101
    table_id_tot_veh = "px-x-1103020100_101"
    file_tot_veh = os.path.join(this_dir, "../data/tra_tot_fleet.pickle")
    dm_pass_fleet_raw_old = (
        get_data.get_passenger_stock_fleet_by_tech_raw_local_archive(
            table_id_tot_veh, file_tot_veh
        )
    )

    #### Passenger fleet by technology (stock) LDV, 2W 2005-2025
    # https://stats.swiss/vis?lc=fr&df[ds]=disseminate&df[id]=DF_MFZ_0_GENERAL&df[ag]=CH1.MFZ_IVS&dq=_T._T.100%2B200%2B300%2B400%2B500%2B600%2B700%2B_T%2B000._T._T.A&lom=LASTNPERIODS&lo=6&to[TIME_PERIOD]=false
    file_tot_veh = os.path.join(this_dir, "../data/tra_tot_fleet_swiss_stat.pickle")
    agency = "CH1.MFZ_IVS"
    dataflow = "DF_MFZ_0_GENERAL"
    dm_pass_fleet_raw = get_data.get_passenger_stock_fleet_by_tech_raw(
        agency, dataflow, file_tot_veh
    )

    dm_pass_fleet_raw.filter(
        {"Years": years_ots, "Country": country_list}, inplace=True
    )
    dm_pass_fleet_raw.sort("Years")

    dm_pass_fleet = dm_pass_fleet_raw.copy()

    dm_pass_fleet_raw_old.filter(
        {"Years": years_ots, "Country": country_list}, inplace=True
    )
    dm_pass_fleet_raw_old.sort("Years")

    # FIXME : add values before 2005  and check the allocation of others with Paola
    # Allocate "Other" category to new technologies
    dm_pass_fleet_old = allocate_other_to_new_technologies(
        dm_pass_fleet_raw_old, dm_new_tech
    )
    # Remove years after 2005
    dm_pass_fleet_old.drop(
        dim="Years",
        col_label=[
            y
            for y in dm_pass_fleet_raw.col_labels["Years"]
            if y in dm_pass_fleet_old.col_labels["Years"]
        ],
    )

    # append 2005 data
    # FIXME : for cantons other than vaud one must find a solution for data before 2005 that is not available anymore on the api.
    dm_pass_fleet_old.append(dm_pass_fleet.copy(), dim="Years")
    dm_pass_fleet = dm_pass_fleet_old.copy()

    # SECTION Vehicle fleet bus, rail, metrotram ots
    #### Passenger fleet by technology (stock) bus, rail, metrotram - Switzerland only
    # Note that this data are better for ots than

    file_url = "https://dam-api.bfs.admin.ch/hub/api/dam/assets/36947583/master"
    # numéro OFS : su-f-11-TP-ZR
    # https://www.bfs.admin.ch/asset/fr/36947583
    # Transports publics (trafic marchandises rail inclus) - séries chronologiques
    # détaillées - 1990, 1995, 2000-2025
    local_filename = os.path.join(this_dir, "../data/tra_public_transport.xlsx")
    DM_public = get_public_transport_data(file_url, local_filename, years_ots)
    dm_public_fleet = DM_public["public_fleet"].copy()
    dm_public_fleet.filter({"Years": years_ots}, inplace=True)
    dm_public_fleet.sort("Country")
    #### Passenger fleet by technology (stock) bus, rail, metrotram - Downscale to Vaud
    dm_public_fleet = downscale_public_fleet_canton(dm_public_fleet, dm_pkm)
    dm_public_fleet.sort("Country")

    # Bus fleet = all registered buses and coaches + trolleybuses
    file_bus = os.path.join(this_dir, "../data/tra_fleet_transport_vehicles.pickle")
    dm_bus_register = get_data.get_fleet_bus(
        file_bus, agency="CH1.MFZ_IVS", dataflow="DF_MFZ_2"
    )
    dm_public_fleet = build_bus_fleet_from_register(dm_public_fleet, dm_bus_register)
    # ... which are then removed from LDV ("Passenger vehicles")
    dm_pass_fleet = subtract_buses_from_LDV_stock(dm_pass_fleet, dm_public_fleet)

    # BFS "Voitures voyageurs" counts individual carriages/EMU elements; model material-
    # decomposition constants are calibrated against JRC EU representative train configs.
    # Divide by the EU/CH util-rate ratio so all downstream computations (renewal-rate,
    # waste, utilisation-rate) are in EU-equivalent config units.
    # Rail:      EU util_rate 165 917 / CH util_rate 26 726 ≈ 6.2 carriages/config
    #   https://doi.org/10.2760/26685 (JRC IDEES 2015, transport annex)
    # Metrotram: EU util_rate 113 046 / CH util_rate 47 826 ≈ 2.4 cars/config
    #   https://www.bfs.admin.ch/asset/fr/36202624 (BFS OFS su-f-11-TP-ZR)
    _idx_pub = dm_public_fleet.idx
    dm_public_fleet.array[:, :, :, _idx_pub["rail"], :] /= 6.2
    dm_public_fleet.array[:, :, :, _idx_pub["metrotram"], :] /= 2.4

    dm_private_fleet = dm_pass_fleet
    dm_private_fleet.append(dm_pass_new_fleet, dim="Variables")

    # FSO public transport vkm of "Autobus" and "Trolleybus" (T5), used with the T1
    # energy for the bus efficiency
    dm_public_vkm_bus = DM_public["public_demand-vkm"].filter(
        {"Categories1": ["autobus", "trolleybus"]}
    )
    dm_public_vkm_bus.filter({"Years": years_ots}, inplace=True)

    return dm_private_fleet, dm_public_fleet, dm_public_vkm_bus


if __name__ == "__main__":
    country_list = ["Switzerland", "Vaud"]
    from transition_compass_model._database.pre_processing.params import (
        years_ots,
    )

    dm_pop_ots = load_pop(country_list, years_list=years_ots)

    dm_pkm_cap, dm_pkm, dm_vkm = demand_pkm_vkm_run(dm_pop_ots, years_ots)

    run(dm_pkm, years_ots)

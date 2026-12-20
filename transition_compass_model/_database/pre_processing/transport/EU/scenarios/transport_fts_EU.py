import os
import pickle
import warnings

import numpy as np
import pandas as pd

from transition_compass_model.model.common.auxiliary_functions import linear_fitting

warnings.simplefilter("ignore")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CACHE_PATH = os.path.join(_THIS_DIR, "../data/datamatrix/transport_fts_EU.pickle")
_LIFESTYLES_PATH = os.path.join(
    _THIS_DIR, "../../../lifestyles/Europe/data/lifestyles_allcountries.pickle"
)


def _make_fts(
    dm,
    variable,
    year_start,
    year_end,
    years_fts,
    country="EU27",
    dim="Categories1",
    min_t0=0,
    min_tb=0,
):
    """Project one variable/category to FTS years via linear fit on [year_start, year_end]."""
    dm = dm.copy()
    idx = dm.idx
    based_on_yars = list(range(year_start, year_end + 1, 1))
    dm_temp = linear_fitting(
        dm.filter({"Country": [country], dim: [variable]}),
        years_ots=years_fts,
        min_t0=min_t0,
        min_tb=min_tb,
        based_on=based_on_yars,
    )
    idx_temp = dm_temp.idx
    if dim == "Variables":
        dm.array[idx[country], :, idx[variable], ...] = dm_temp.array[
            idx_temp[country], :, idx_temp[variable], ...
        ]
    if dim == "Categories1":
        dm.array[idx[country], :, :, idx[variable]] = dm_temp.array[
            idx_temp[country], :, :, idx_temp[variable]
        ]
    if dim == "Categories2":
        dm.array[idx[country], :, :, :, idx[variable]] = dm_temp.array[
            idx_temp[country], :, :, :, idx_temp[variable]
        ]
    if dim == "Categories3":
        dm.array[idx[country], :, :, :, :, idx[variable]] = dm_temp.array[
            idx_temp[country], :, :, :, :, idx_temp[variable]
        ]
    return dm


def run(
    dm_occ_ots,
    dm_vkm_ots,
    dm_pkm_avi_terr_ots,
    dm_uti_ots,
    dm_new_ots,
    dm_eneff_new_ots,
    DM_pkm,
    dm_freight_uti,
    DM_tkm_freight,
    DM_tkmtot_freight,
    dm_new_freight_ots,
    dm_eneff_freight_ots,
    dm_fuelmix_ots,
    years_ots,
    years_fts,
):
    """
    Compute FTS scenarios (levels 1-4) for all EU27 levers.

    Covers: occupancy, utilization-rate, technology-share_new, veh-efficiency_new,
    pkm, freight_utilization-rate, freight_modal-share, freight_tkm,
    freight_technology-share_new, freight_vehicle-efficiency_new, fuel-mix.

    Parameters
    ----------
    dm_occ_ots : DataMatrix
        OTS occupancy from passenger_occupancy.run().
    dm_vkm_ots : DataMatrix
        OTS vehicle-km from passenger_occupancy.run() (Variable='tra_passenger_vkm',
        Cat1=modes, unit=vkm).
    dm_pkm_avi_terr_ots : DataMatrix
        OTS territorial aviation pkm from passenger_occupancy.run()
        (Variable='tra_passenger_pkm', Cat1=['aviation'], unit=pkm).
    dm_uti_ots : DataMatrix
        OTS utilization rate from passenger_utilization_rate.run().
    dm_new_ots : DataMatrix
        OTS passenger tech share new from passenger_tech_share_new.run().
    DM_pkm : dict
        Full pkm dict from passenger_modal_share.run() (OTS + FTS level-1 ground pkm).
    dm_freight_uti : DataMatrix
        OTS freight utilization rate from freight_utilization_rate.run().
    DM_tkm_freight, DM_tkmtot_freight : dict
        OTS freight tkm dicts from freight_modal_share.run().
    dm_new_freight_ots : DataMatrix
        OTS freight tech share new from freight_tech_share_new.run().
        Variable='tra_freight_technology-share_new', Cat1=modes, Cat2=techs.
    dm_eneff_freight_ots : DataMatrix
        OTS freight vehicle efficiency new from freight_veh_efficiency_new.run().
        Variable='tra_freight_vehicle-efficiency_new', Cat1=modes, Cat2=techs.
    dm_fuelmix_ots : DataMatrix
        OTS fuel mix from fuel_mix.run().
        Variable='tra_fuel-mix', Cat1=[biofuel, efuel], Cat2=[IWW, aviation, marine, rail, road].
    years_ots, years_fts : list

    Returns
    -------
    DM_fts : dict
        Keys: passenger_occupancy, passenger_utilization-rate,
              passenger_technology-share_new, passenger_veh-efficiency_new, pkm,
              freight_utilization-rate, freight_modal-share, freight_tkm,
              freight_technology-share_new, freight_vehicle-efficiency_new, fuel-mix.
        Each key maps to {1..4: DataMatrix}.
    """
    if os.path.exists(_CACHE_PATH):
        print("  (cached)")
        with open(_CACHE_PATH, "rb") as f:
            return pickle.load(f)

    baseyear_start = 2000
    baseyear_end = 2019

    DM_fts = {
        "passenger_occupancy": dict(),
        "passenger_utilization-rate": dict(),
        "passenger_technology-share_new": dict(),
        "passenger_veh-efficiency_new": dict(),
        "pkm": dict(),
        "freight_utilization-rate": dict(),
        "freight_modal-share": dict(),
        "freight_tkm": dict(),
        "freight_technology-share_new": dict(),
        "freight_vehicle-efficiency_new": dict(),
        "fuel-mix": dict(),
    }

    ##############################
    ##### OCCUPANCY FTS      #####
    ##############################

    # Project vkm to FTS (BAU trend, same approach as old EU lever script)
    dm_vkm = dm_vkm_ots.copy()
    dm_vkm.add(np.nan, col_label=years_fts, dummy=True, dim="Years")
    idx_vkm = dm_vkm.idx
    for y in years_fts:
        dm_vkm.array[idx_vkm["EU27"], idx_vkm[y], :, idx_vkm["2W"]] = dm_vkm.array[
            idx_vkm["EU27"], idx_vkm[2023], :, idx_vkm["2W"]
        ]
    for mode in ["LDV", "bus", "metrotram", "rail", "aviation"]:
        dm_vkm = _make_fts(
            dm_vkm, mode, baseyear_start, baseyear_end, years_fts, dim="Categories1"
        )

    # Project territorial aviation pkm to FTS
    dm_pkm_avi_terr = dm_pkm_avi_terr_ots.copy()
    dm_pkm_avi_terr.add(np.nan, col_label=years_fts, dummy=True, dim="Years")
    dm_pkm_avi_terr = _make_fts(
        dm_pkm_avi_terr,
        "aviation",
        baseyear_start,
        baseyear_end,
        years_fts,
        dim="Categories1",
    )

    # Combine ground pkm (OTS + level-1 FTS) with territorial aviation pkm
    dm_pkm = DM_pkm["ots"]["passenger_pkm"].copy()
    dm_pkm.append(DM_pkm["fts"]["passenger_pkm"][1], "Years")
    dm_pkm.sort("Years")
    dm_pkm.append(dm_pkm_avi_terr, "Categories1")
    dm_pkm.sort("Categories1")

    # Compute occupancy OTS+FTS = pkm / vkm
    dm_occ = dm_pkm.copy()
    dm_occ.array = dm_occ.array / dm_vkm.array
    dm_occ.rename_col("tra_passenger_pkm", "tra_passenger_occupancy", "Variables")
    dm_occ.units["tra_passenger_occupancy"] = "pkm/vkm"

    # Normalize aviation per country (same fix as processor OTS)
    idx_norm = dm_occ.idx
    for c in dm_occ.col_labels["Country"]:
        avi = dm_occ.array[
            idx_norm[c], :, idx_norm["tra_passenger_occupancy"], idx_norm["aviation"]
        ]
        max_val = np.nanmax(avi)
        if max_val > 1.0:
            dm_occ.array[
                idx_norm[c],
                :,
                idx_norm["tra_passenger_occupancy"],
                idx_norm["aviation"],
            ] /= max_val

    # Level 1: BAU continuation
    dm_occ_fts_level1 = dm_occ.filter({"Years": years_fts})

    # Level 4: occupancy targets by mode
    # LDV=1.65, 2W=1.10: DLS B2DS scenario WEU (IEA Beyond 2 Degrees), ICCT Roadmap source
    # https://github.com/socialecologyboku/DLSmaterialStocks/blob/main/input/mobility/vehicle_occupancy_rates_R11.xlsx
    # bus=27.2: page 56-57 https://www.itf-oecd.org/sites/default/files/docs/itf-transport-outlook-2023-launch.pdf
    # metrotram/rail: ITF 2023 does not publish per-mode targets; bus improvement rate used as proxy
    # aviation=0.90: Destination 2050 net-zero roadmap cap https://www.destination2050.eu/wp-content/uploads/2021/02/Destination2050_Report.pdf
    dm_occ_level4 = dm_occ.copy()
    idx = dm_occ_level4.idx
    for y in range(2030, 2055, 5):
        dm_occ_level4.array[idx["EU27"], idx[y], :, :] = np.nan
    dm_occ_level4.array[idx["EU27"], idx[2050], :, idx["LDV"]] = 1.65
    dm_occ_level4.array[idx["EU27"], idx[2050], :, idx["2W"]] = 1.10
    dm_occ_level4.array[idx["EU27"], idx[2050], :, idx["bus"]] = 27.2
    bus_2023 = dm_occ_level4.array[idx["EU27"], idx[2023], :, idx["bus"]]
    bus_2050 = dm_occ_level4.array[idx["EU27"], idx[2050], :, idx["bus"]]
    rate_bus = (bus_2050 - bus_2023) / bus_2023
    dm_occ_level4.array[idx["EU27"], idx[2050], :, idx["metrotram"]] = (
        dm_occ_level4.array[idx["EU27"], idx[2023], :, idx["metrotram"]]
        * (1 + rate_bus)
    )
    dm_occ_level4.array[idx["EU27"], idx[2050], :, idx["rail"]] = dm_occ_level4.array[
        idx["EU27"], idx[2023], :, idx["rail"]
    ] * (1 + rate_bus)
    dm_occ_level4.array[idx["EU27"], idx[2050], :, idx["aviation"]] = 0.90
    dm_occ_level4 = linear_fitting(dm_occ_level4, years_fts)
    dm_occ_fts_level4 = dm_occ_level4.filter({"Years": years_fts})

    # Interpolate levels 2 and 3 between level 1 and 4 at 2050
    variabs_occ = dm_occ_fts_level1.col_labels["Categories1"]
    df_temp = pd.DataFrame(
        {
            "level": np.tile(range(1, 4 + 1), len(variabs_occ)),
            "variable": np.repeat(variabs_occ, 4),
        }
    )
    df_temp["value"] = np.nan
    df_temp = df_temp.pivot(
        index=["level"], columns=["variable"], values="value"
    ).reset_index()
    for v in variabs_occ:
        idx = dm_occ_fts_level1.idx
        level1 = dm_occ_fts_level1.array[idx["EU27"], idx[2050], :, idx[v]][0]
        idx = dm_occ_fts_level4.idx
        level4 = dm_occ_fts_level4.array[idx["EU27"], idx[2050], :, idx[v]][0]
        arr = np.array([level1, np.nan, np.nan, level4])
        df_temp[v] = pd.Series(arr).interpolate().to_numpy()

    dm_occ_level2 = dm_occ.copy()
    idx = dm_occ_level2.idx
    for y in range(2030, 2055, 5):
        dm_occ_level2.array[idx["EU27"], idx[y], :, :] = np.nan
    for v in variabs_occ:
        dm_occ_level2.array[idx["EU27"], idx[2050], :, idx[v]] = df_temp.loc[
            df_temp["level"] == 2, v
        ]
    dm_occ_level2 = linear_fitting(dm_occ_level2, years_fts)
    dm_occ_fts_level2 = dm_occ_level2.filter({"Years": years_fts})

    dm_occ_level3 = dm_occ.copy()
    idx = dm_occ_level3.idx
    for y in range(2030, 2055, 5):
        dm_occ_level3.array[idx["EU27"], idx[y], :, :] = np.nan
    for v in variabs_occ:
        dm_occ_level3.array[idx["EU27"], idx[2050], :, idx[v]] = df_temp.loc[
            df_temp["level"] == 3, v
        ]
    dm_occ_level3 = linear_fitting(dm_occ_level3, years_fts)
    dm_occ_fts_level3 = dm_occ_level3.filter({"Years": years_fts})

    DM_fts["passenger_occupancy"][1] = dm_occ_fts_level1
    DM_fts["passenger_occupancy"][2] = dm_occ_fts_level2
    DM_fts["passenger_occupancy"][3] = dm_occ_fts_level3
    DM_fts["passenger_occupancy"][4] = dm_occ_fts_level4

    #####################################
    ##### UTILIZATION RATE FTS      #####
    #####################################

    # BAU continuation (2W flat at 2023 — declining uti_rate trend causes fleet explosion).
    # No published target found for any mode — all 4 levels identical (same as CH model).
    dm_uti_bau = dm_uti_ots.copy()
    dm_uti_bau.add(np.nan, col_label=years_fts, dummy=True, dim="Years")
    dm_uti_bau = linear_fitting(dm_uti_bau, years_fts)
    idx_uti = dm_uti_bau.idx
    for y in years_fts:
        dm_uti_bau.array[idx_uti["EU27"], idx_uti[y], :, idx_uti["2W"]] = (
            dm_uti_bau.array[idx_uti["EU27"], idx_uti[2023], :, idx_uti["2W"]]
        )
    dm_uti_fts_level1 = dm_uti_bau.filter({"Years": years_fts})

    for i in range(1, 5):
        DM_fts["passenger_utilization-rate"][i] = dm_uti_fts_level1

    #####################################
    ##### TECH SHARE NEW FTS        #####
    #####################################

    # Level 1: BAU continuation — project OTS tech shares to FTS via linear trend
    dm_new_bau = dm_new_ots.copy()
    dm_new_bau.add(np.nan, col_label=years_fts, dummy=True, dim="Years")
    dm_new_bau = linear_fitting(dm_new_bau, years_fts)
    dm_new_fts_level1 = dm_new_bau.filter({"Years": years_fts}).flatten()

    # Level 2: Regulation (EU) 2023/851 (Green Deal) — 100% ZEV LDV and bus by 2035
    # https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32023R0851
    # LDV: 90% BEV + 10% FCEV by 2035; bus: 100% BEV by 2035
    # 2W: BAU (Reg 2023/851 covers M1/N1 only, not L-category motorcycles)
    # Rail/metro: 100% CEV/mt by 2035 (European Green Deal electrification ambition)
    dm_new_level2 = dm_new_ots.copy()
    dm_new_level2.add(np.nan, col_label=years_fts, dummy=True, dim="Years")
    dm_new_level2 = dm_new_level2.flatten()
    idx = dm_new_level2.idx
    for y in list(range(2030, 2055, 5)):
        dm_new_level2.array[idx["EU27"], idx[y], :, :] = np.nan
    for y in range(2035, 2055, 5):
        dm_new_level2.array[idx["EU27"], idx[y], :, idx["LDV_ICE-gasoline"]] = 0
        dm_new_level2.array[idx["EU27"], idx[y], :, idx["LDV_ICE-gas"]] = 0
        dm_new_level2.array[idx["EU27"], idx[y], :, idx["LDV_ICE-diesel"]] = 0
        dm_new_level2.array[idx["EU27"], idx[y], :, idx["LDV_PHEV-gasoline"]] = 0
        dm_new_level2.array[idx["EU27"], idx[y], :, idx["LDV_PHEV-diesel"]] = 0
        dm_new_level2.array[idx["EU27"], idx[y], :, idx["LDV_FCEV"]] = 0.1
        dm_new_level2.array[idx["EU27"], idx[y], :, idx["LDV_BEV"]] = 0.9
        dm_new_level2.array[idx["EU27"], idx[y], :, idx["2W_ICE-gasoline"]] = 1
        dm_new_level2.array[idx["EU27"], idx[y], :, idx["bus_ICE-gasoline"]] = 0
        dm_new_level2.array[idx["EU27"], idx[y], :, idx["bus_ICE-gas"]] = 0
        dm_new_level2.array[idx["EU27"], idx[y], :, idx["bus_ICE-diesel"]] = 0
        dm_new_level2.array[idx["EU27"], idx[y], :, idx["bus_BEV"]] = 1
        dm_new_level2.array[idx["EU27"], idx[y], :, idx["metrotram_mt"]] = 1
        dm_new_level2.array[idx["EU27"], idx[y], :, idx["rail_ICE-diesel"]] = 0
        dm_new_level2.array[idx["EU27"], idx[y], :, idx["rail_CEV"]] = 1
    dm_new_level2.array[idx["EU27"], idx[2050], :, idx["aviation_kerosene"]] = (
        0.87  # TODO: SAF should be in here (it should be around 70%, while remaining 27% should be kerosene), to be checked with paola
    )
    dm_new_level2.array[idx["EU27"], idx[2050], :, idx["aviation_H2"]] = 0.10
    dm_new_level2.array[idx["EU27"], idx[2050], :, idx["aviation_BEV"]] = 0.03
    dm_new_level2 = linear_fitting(dm_new_level2, years_fts)
    dm_new_fts_level2 = dm_new_level2.filter({"Years": years_fts})

    # Level 4: 100% BEV for LDV and bus from 2030 — theoretical limit, phase-out 5yr earlier
    # than Reg 2023/851; follows CH DLS approach (transport_fts_PCV1.py L4)
    dm_new_level4 = dm_new_ots.copy()
    dm_new_level4.add(np.nan, col_label=years_fts, dummy=True, dim="Years")
    dm_new_level4 = dm_new_level4.flatten()
    idx = dm_new_level4.idx
    for y in list(range(2030, 2055, 5)):
        dm_new_level4.array[idx["EU27"], idx[y], :, :] = np.nan
    for y in range(2030, 2055, 5):
        dm_new_level4.array[idx["EU27"], idx[y], :, idx["LDV_ICE-gasoline"]] = 0
        dm_new_level4.array[idx["EU27"], idx[y], :, idx["LDV_ICE-gas"]] = 0
        dm_new_level4.array[idx["EU27"], idx[y], :, idx["LDV_ICE-diesel"]] = 0
        dm_new_level4.array[idx["EU27"], idx[y], :, idx["LDV_PHEV-gasoline"]] = 0
        dm_new_level4.array[idx["EU27"], idx[y], :, idx["LDV_PHEV-diesel"]] = 0
        dm_new_level4.array[idx["EU27"], idx[y], :, idx["LDV_FCEV"]] = 0
        dm_new_level4.array[idx["EU27"], idx[y], :, idx["LDV_BEV"]] = 1
        dm_new_level4.array[idx["EU27"], idx[y], :, idx["2W_ICE-gasoline"]] = 1
        dm_new_level4.array[idx["EU27"], idx[y], :, idx["bus_ICE-gasoline"]] = 0
        dm_new_level4.array[idx["EU27"], idx[y], :, idx["bus_ICE-gas"]] = 0
        dm_new_level4.array[idx["EU27"], idx[y], :, idx["bus_ICE-diesel"]] = 0
        dm_new_level4.array[idx["EU27"], idx[y], :, idx["bus_BEV"]] = 1
        dm_new_level4.array[idx["EU27"], idx[y], :, idx["metrotram_mt"]] = 1
        dm_new_level4.array[idx["EU27"], idx[y], :, idx["rail_ICE-diesel"]] = 0
        dm_new_level4.array[idx["EU27"], idx[y], :, idx["rail_CEV"]] = 1
    dm_new_level4.array[idx["EU27"], idx[2050], :, idx["aviation_kerosene"]] = (
        0.87  # TODO: SAF should be in here (it should be around 70%, while remaining 27% should be kerosene), to be checked with paola
    )
    dm_new_level4.array[idx["EU27"], idx[2050], :, idx["aviation_H2"]] = 0.10
    dm_new_level4.array[idx["EU27"], idx[2050], :, idx["aviation_BEV"]] = 0.03
    dm_new_level4 = linear_fitting(dm_new_level4, years_fts)
    dm_new_fts_level4 = dm_new_level4.filter({"Years": years_fts})

    # Level 3: midpoint between L2 and L4 at 2050
    dm_new_level3 = dm_new_ots.flatten()
    dm_new_level3.add(np.nan, col_label=years_fts, dummy=True, dim="Years")
    idx = dm_new_level3.idx
    idx2 = dm_new_fts_level2.idx
    idx4 = dm_new_fts_level4.idx
    for y in range(2030, 2055, 5):
        dm_new_level3.array[idx["EU27"], idx[y], :, :] = np.nan
    dm_new_level3.array[idx["EU27"], idx[2050], :, :] = (
        dm_new_fts_level2.array[idx2["EU27"], idx2[2050], :, :]
        + dm_new_fts_level4.array[idx4["EU27"], idx4[2050], :, :]
    ) / 2
    dm_new_level3 = linear_fitting(dm_new_level3, years_fts)
    dm_new_fts_level3 = dm_new_level3.filter({"Years": years_fts})

    # deepen all FTS levels
    dm_new_fts_level1.deepen()
    dm_new_fts_level2.deepen()
    dm_new_fts_level3.deepen()
    dm_new_fts_level4.deepen()

    DM_fts["passenger_technology-share_new"][1] = dm_new_fts_level1
    DM_fts["passenger_technology-share_new"][2] = dm_new_fts_level2
    DM_fts["passenger_technology-share_new"][3] = dm_new_fts_level3
    DM_fts["passenger_technology-share_new"][4] = dm_new_fts_level4

    #############################################
    ##### PASSENGER VEH EFFICIENCY NEW FTS  #####
    #############################################

    # OTS dm is deepened (Cat1=mode, Cat2=tech, unit=MJ/km); flatten to mode_tech combos.
    dm_eneff_flat_ots = dm_eneff_new_ots.flatten()
    idx_ots = dm_eneff_flat_ots.idx
    dm_eneff_new = dm_eneff_flat_ots.copy()
    dm_eneff_new.add(np.nan, col_label=years_fts, dummy=True, dim="Years")

    # Level 1: BAU — recent trend 2015-2023 for all mode/tech combos.
    # Using 2015-2023 rather than 2000-2019 to avoid overfit from the rapid early-period
    # improvement driven by pre-WLTP test cycles; recent rate is more representative of
    # marginal gains going forward.
    eneff_bau_start = 2015
    eneff_bau_end = 2023
    for combo in [
        "2W_ICE-gasoline",
        "LDV_BEV",
        "LDV_ICE-diesel",
        "LDV_ICE-gas",
        "LDV_ICE-gasoline",
        "LDV_PHEV-diesel",
        "LDV_PHEV-gasoline",
        "bus_BEV",
        "bus_ICE-diesel",
        "bus_ICE-gas",
        "bus_ICE-gasoline",
        "metrotram_mt",
        "rail_CEV",
        "rail_ICE-diesel",
    ]:
        dm_eneff_new = _make_fts(
            dm_eneff_new,
            combo,
            eneff_bau_start,
            eneff_bau_end,
            years_fts,
            dim="Categories1",
            min_t0=0.1,
            min_tb=0.1,
        )
    dm_eneff_new = _make_fts(
        dm_eneff_new,
        "aviation_kerosene",
        eneff_bau_start,
        eneff_bau_end,
        years_fts,
        dim="Categories1",
        min_t0=0,
        min_tb=0,
    )
    dm_eneff_new_fts_level1_flat = dm_eneff_new.filter({"Years": years_fts})

    # Level 4: DLS B2DS scenario (Martin Simon, socialecologyboku) — LDV only.
    # Thermal: (1-0.39)×(2/3) ≈ ×0.407 of 2023 OTS value by 2050 (tech efficiency + vehicle downsizing)
    # BEV: (1-0.13)×(2/3) ≈ ×0.580 of 2023 OTS value by 2050
    # PHEV: average of thermal and BEV reduction rates
    # https://github.com/socialecologyboku/DLSmaterialStocks
    # Bus thermal: Reg (EU) 2019/1242 (amended) is the most ambitious published target — L4 = L2
    # 2W, rail, metro, aviation: no published EU target → L4 = L1 (BAU)
    dm_eneff_level4 = dm_eneff_new.copy()
    idx = dm_eneff_level4.idx
    ldv_reduction_l4 = {
        "LDV_ICE-gasoline": (1 - 0.39) * (2 / 3),
        "LDV_ICE-diesel": (1 - 0.39) * (2 / 3),
        "LDV_ICE-gas": (1 - 0.39) * (2 / 3),
        "LDV_PHEV-gasoline": ((1 - 0.39) + (1 - 0.13)) / 2 * (2 / 3),
        "LDV_PHEV-diesel": ((1 - 0.39) + (1 - 0.13)) / 2 * (2 / 3),
        "LDV_BEV": (1 - 0.13) * (2 / 3),
    }
    for combo, factor in ldv_reduction_l4.items():
        val_2023 = dm_eneff_flat_ots.array[
            idx_ots["EU27"], idx_ots[2023], :, idx_ots[combo]
        ].copy()
        val_2050 = val_2023 * factor
        for y in years_fts:
            t = (y - 2023) / (2050 - 2023)
            dm_eneff_level4.array[idx["EU27"], idx[y], :, idx[combo]] = val_2023 + t * (
                val_2050 - val_2023
            )
    dm_eneff_new_fts_level4_flat = dm_eneff_level4.filter({"Years": years_fts})

    # Level 2: binding EU regulations.
    # LDV thermal: Reg (EU) 2019/631 + 2023/851 → -55% CO2/km by 2030 vs 2021 fleet average;
    # hold from 2030 (ZEV mandate 2035 makes new ICE a diminishing share after that point)
    # https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32023R0851
    # LDV BEV: default interpolation between L1 and L4 at 2050 (no binding EU MJ/km target for EVs)
    # Bus thermal: Reg (EU) 2019/1242 (amended) → -45% CO2/vkm by 2030 vs 2019 baseline; hold from 2030
    # https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32019R1242
    # Bus BEV, 2W, rail, metro, aviation: BAU (no binding EU MJ/km target → L2 = L1)
    dm_eneff_level2 = dm_eneff_new.copy()
    idx = dm_eneff_level2.idx
    idx1_flat = dm_eneff_new_fts_level1_flat.idx
    idx4_flat = dm_eneff_new_fts_level4_flat.idx

    for combo in [
        "LDV_ICE-gasoline",
        "LDV_ICE-diesel",
        "LDV_ICE-gas",
        "LDV_PHEV-gasoline",
        "LDV_PHEV-diesel",
    ]:
        val_2023 = dm_eneff_flat_ots.array[
            idx_ots["EU27"], idx_ots[2023], :, idx_ots[combo]
        ].copy()
        val_2030 = dm_eneff_flat_ots.array[
            idx_ots["EU27"], idx_ots[2021], :, idx_ots[combo]
        ] * (1 - 0.55)
        for y in years_fts:
            if y <= 2030:
                t = (y - 2023) / (2030 - 2023)
                dm_eneff_level2.array[idx["EU27"], idx[y], :, idx[combo]] = (
                    val_2023 + t * (val_2030 - val_2023)
                )
            else:
                dm_eneff_level2.array[idx["EU27"], idx[y], :, idx[combo]] = val_2030

    val_l1_bev_2050 = dm_eneff_new_fts_level1_flat.array[
        idx1_flat["EU27"], idx1_flat[2050], :, idx1_flat["LDV_BEV"]
    ].copy()
    val_l4_bev_2050 = dm_eneff_new_fts_level4_flat.array[
        idx4_flat["EU27"], idx4_flat[2050], :, idx4_flat["LDV_BEV"]
    ].copy()
    val_l2_bev_2050 = val_l1_bev_2050 + (val_l4_bev_2050 - val_l1_bev_2050) / 3
    val_2023_bev = dm_eneff_flat_ots.array[
        idx_ots["EU27"], idx_ots[2023], :, idx_ots["LDV_BEV"]
    ].copy()
    for y in years_fts:
        t = (y - 2023) / (2050 - 2023)
        dm_eneff_level2.array[idx["EU27"], idx[y], :, idx["LDV_BEV"]] = (
            val_2023_bev + t * (val_l2_bev_2050 - val_2023_bev)
        )

    for combo in ["bus_ICE-diesel", "bus_ICE-gas", "bus_ICE-gasoline"]:
        val_2023 = dm_eneff_flat_ots.array[
            idx_ots["EU27"], idx_ots[2023], :, idx_ots[combo]
        ].copy()
        val_2030 = dm_eneff_flat_ots.array[
            idx_ots["EU27"], idx_ots[2019], :, idx_ots[combo]
        ] * (1 - 0.45)
        for y in years_fts:
            if y <= 2030:
                t = (y - 2023) / (2030 - 2023)
                dm_eneff_level2.array[idx["EU27"], idx[y], :, idx[combo]] = (
                    val_2023 + t * (val_2030 - val_2023)
                )
            else:
                dm_eneff_level2.array[idx["EU27"], idx[y], :, idx[combo]] = val_2030

    dm_eneff_new_fts_level2_flat = dm_eneff_level2.filter({"Years": years_fts})
    idx2_flat = dm_eneff_new_fts_level2_flat.idx

    # Synchronise bus thermal in L4 to match L2 (regulation is the ceiling for bus)
    for combo in ["bus_ICE-diesel", "bus_ICE-gas", "bus_ICE-gasoline"]:
        dm_eneff_new_fts_level4_flat.array[
            idx4_flat["EU27"], :, :, idx4_flat[combo]
        ] = dm_eneff_new_fts_level2_flat.array[
            idx2_flat["EU27"], :, :, idx2_flat[combo]
        ]

    # Level 3: midpoint of L2 and L4 at each year.
    # LDV: (L2+L4)/2; bus: L4=L2 so L3=L2; others: L4=L1=L2 so L3=L1.
    dm_eneff_new_fts_level3_flat = dm_eneff_new_fts_level2_flat.copy()
    idx3_flat = dm_eneff_new_fts_level3_flat.idx
    dm_eneff_new_fts_level3_flat.array[idx3_flat["EU27"], :, :, :] = (
        dm_eneff_new_fts_level2_flat.array[idx2_flat["EU27"], :, :, :]
        + dm_eneff_new_fts_level4_flat.array[idx4_flat["EU27"], :, :, :]
    ) / 2

    for level, dm_flat in enumerate(
        [
            dm_eneff_new_fts_level1_flat,
            dm_eneff_new_fts_level2_flat,
            dm_eneff_new_fts_level3_flat,
            dm_eneff_new_fts_level4_flat,
        ],
        start=1,
    ):
        dm = dm_flat.copy()
        dm.deepen()
        dm.add(np.nan, col_label="FCEV", dummy=True, dim="Categories2")
        dm.sort("Categories2")
        dm.add(np.nan, "Categories2", "H2", "MJ/km", True)
        dm.sort("Categories2")
        DM_fts["passenger_veh-efficiency_new"][level] = dm

    ###########################
    ##### PKM (pkm/cap) FTS ###
    ###########################

    # Faithful port of transport_lever_pkm.py.
    with open(_LIFESTYLES_PATH, "rb") as f:
        DM_lfs = pickle.load(f)

    dm_pkmtot = DM_pkm["ots"]["passenger_pkm"].copy()
    dm_pkmtot.append(DM_pkm["fts"]["passenger_pkm"][1], "Years")
    dm_pkmtot.sort("Years")
    dm_pkmtot.group_all("Categories1")
    dm_pkmtot = dm_pkmtot.filter({"Country": ["EU27"]})

    dm_pop = DM_lfs["ots"]["pop"]["lfs_population_"].copy()
    dm_pop.append(DM_lfs["fts"]["pop"]["lfs_population_"][1], "Years")
    dm_pop = dm_pop.filter({"Country": ["EU27"]})
    dm_pop.sort("Years")
    dm_pkmtot.sort("Years")
    dm_pkmtot.array = dm_pkmtot.array / dm_pop.array
    dm_pkmtot.units["tra_passenger_pkm"] = "pkm/cap"
    dm_pkmtot.rename_col("tra_passenger_pkm", "tra_pkm-cap", "Variables")

    # Level 1: BAU continuation (already in the combined OTS+FTS[1] series)
    dm_pkmtot_fts_level1 = dm_pkmtot.filter({"Years": years_fts})

    # Level 4: -14% vs 2023 by 2050 https://doi.org/10.1787/5f8c2f74-en
    dm_pkmtot_level4 = dm_pkmtot.copy()
    idx = dm_pkmtot_level4.idx
    for y in range(2030, 2055, 5):
        dm_pkmtot_level4.array[idx["EU27"], idx[y], :] = np.nan
    dm_pkmtot_level4.array[idx["EU27"], idx[2050], :] = dm_pkmtot_level4.array[
        idx["EU27"], idx[2023], :
    ] * (1 - 0.14)
    dm_pkmtot_level4 = linear_fitting(dm_pkmtot_level4, years_fts)
    dm_pkmtot_fts_level4 = dm_pkmtot_level4.filter({"Years": years_fts})

    # Interpolate levels 2 and 3
    variabs_pkm = dm_pkmtot_fts_level1.col_labels["Variables"]
    df_temp = pd.DataFrame(
        {
            "level": np.tile(range(1, 4 + 1), len(variabs_pkm)),
            "variable": np.repeat(variabs_pkm, 4),
        }
    )
    df_temp["value"] = np.nan
    df_temp = df_temp.pivot(
        index=["level"], columns=["variable"], values="value"
    ).reset_index()
    for v in variabs_pkm:
        idx = dm_pkmtot_fts_level1.idx
        level1 = dm_pkmtot_fts_level1.array[idx["EU27"], idx[2050], idx[v]]
        idx = dm_pkmtot_fts_level4.idx
        level4 = dm_pkmtot_fts_level4.array[idx["EU27"], idx[2050], idx[v]]
        arr = np.array([level1, np.nan, np.nan, level4])
        df_temp[v] = pd.Series(arr).interpolate().to_numpy()

    dm_pkmtot_level2 = dm_pkmtot.copy()
    idx = dm_pkmtot_level2.idx
    for y in range(2030, 2055, 5):
        dm_pkmtot_level2.array[idx["EU27"], idx[y], :] = np.nan
    for v in variabs_pkm:
        dm_pkmtot_level2.array[idx["EU27"], idx[2050], idx[v]] = df_temp.loc[
            df_temp["level"] == 2, v
        ]
    dm_pkmtot_level2 = linear_fitting(dm_pkmtot_level2, years_fts)
    dm_pkmtot_fts_level2 = dm_pkmtot_level2.filter({"Years": years_fts})

    dm_pkmtot_level3 = dm_pkmtot.copy()
    idx = dm_pkmtot_level3.idx
    for y in range(2030, 2055, 5):
        dm_pkmtot_level3.array[idx["EU27"], idx[y], :] = np.nan
    for v in variabs_pkm:
        dm_pkmtot_level3.array[idx["EU27"], idx[2050], idx[v]] = df_temp.loc[
            df_temp["level"] == 3, v
        ]
    dm_pkmtot_level3 = linear_fitting(dm_pkmtot_level3, years_fts)
    dm_pkmtot_fts_level3 = dm_pkmtot_level3.filter({"Years": years_fts})

    DM_fts["pkm"][1] = dm_pkmtot_fts_level1
    DM_fts["pkm"][2] = dm_pkmtot_fts_level2
    DM_fts["pkm"][3] = dm_pkmtot_fts_level3
    DM_fts["pkm"][4] = dm_pkmtot_fts_level4

    ##########################################
    ##### FREIGHT UTILIZATION RATE FTS   #####
    ##########################################

    # Faithful port of transport_lever_freight_utilization-rate.py.
    # Old script extended dm_hdv (flat, Variables=modes) via make_fts with dim="Variables".
    # Here dm_freight_uti has both variables deepened into Cat1=modes; use dim="Categories1".
    # Trend window 2000-2023 (same as old script's baseyear_end = baseyear = 2023).
    dm_freight_uti_bau = dm_freight_uti.copy()
    dm_freight_uti_bau.add(np.nan, col_label=years_fts, dummy=True, dim="Years")
    for mode in ["HDVH", "HDVL", "HDVM"]:
        dm_freight_uti_bau = _make_fts(
            dm_freight_uti_bau, mode, baseyear_start, 2023, years_fts, dim="Categories1"
        )
    dm_freight_uti_fts = dm_freight_uti_bau.filter({"Years": years_fts})

    for i in range(1, 5):
        DM_fts["freight_utilization-rate"][i] = dm_freight_uti_fts

    ################################################
    ##### FREIGHT MODAL SHARE + TOTAL TKM FTS  #####
    ################################################

    # Extend OTS tkm per mode into FTS using 2000-2019 trend (BAU basis for all levels).
    dm_tkm_f = DM_tkm_freight["ots"]["freight_tkm"].copy()
    dm_tkm_f.add(np.nan, col_label=years_fts, dummy=True, dim="Years")
    for mode in ["HDVH", "HDVL", "HDVM", "IWW", "aviation", "marine", "rail"]:
        dm_tkm_f = _make_fts(
            dm_tkm_f, mode, baseyear_start, baseyear_end, years_fts, dim="Categories1"
        )

    # Normalize BAU tkm per mode to modal-share fractions
    dm_modal_f = dm_tkm_f.normalise("Categories1", inplace=False, keep_original=False)
    dm_modal_f.rename_col(
        "tra_freight_tkm_share", "tra_freight_modal-share", "Variables"
    )

    # Level 1: BAU modal share continuation
    dm_modal_fts_level1 = dm_modal_f.filter({"Years": years_fts})

    # Level 4: EU Sustainable Mobility Strategy 2021 aspirational target — 50% road tkm
    # shifted to rail (80%) and IWW (20%) by 2050.
    # COM(2021) 575 https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A52021DC0575
    idx_ms = dm_modal_f.idx
    road_share_2023 = sum(
        dm_modal_f.array[idx_ms["EU27"], idx_ms[2023], :, idx_ms[m]]
        for m in ["HDVH", "HDVL", "HDVM"]
    )
    dm_modal_level4 = dm_modal_f.copy()
    idx_ms4 = dm_modal_level4.idx
    for y in range(2030, 2055, 5):
        dm_modal_level4.array[idx_ms4["EU27"], idx_ms4[y], :, :] = np.nan
    for m in ["HDVH", "HDVL", "HDVM"]:
        dm_modal_level4.array[idx_ms4["EU27"], idx_ms4[2050], :, idx_ms4[m]] = (
            dm_modal_f.array[idx_ms["EU27"], idx_ms[2023], :, idx_ms[m]].copy() * 0.5
        )
    dm_modal_level4.array[idx_ms4["EU27"], idx_ms4[2050], :, idx_ms4["rail"]] = (
        dm_modal_f.array[idx_ms["EU27"], idx_ms[2023], :, idx_ms["rail"]].copy()
        + road_share_2023 * 0.5 * 0.8
    )
    dm_modal_level4.array[idx_ms4["EU27"], idx_ms4[2050], :, idx_ms4["IWW"]] = (
        dm_modal_f.array[idx_ms["EU27"], idx_ms[2023], :, idx_ms["IWW"]].copy()
        + road_share_2023 * 0.5 * 0.2
    )
    for m in ["marine", "aviation"]:
        dm_modal_level4.array[idx_ms4["EU27"], idx_ms4[2050], :, idx_ms4[m]] = (
            dm_modal_f.array[idx_ms["EU27"], idx_ms[2023], :, idx_ms[m]].copy()
        )
    dm_modal_level4 = linear_fitting(dm_modal_level4, years_fts)
    dm_modal_fts_level4 = dm_modal_level4.filter({"Years": years_fts})

    # Level 2: default interpolation between L1 and L4 (no binding EU freight modal-share
    # policy; COM 2021/575 is aspirational, not legally binding)
    dm_modal_level2 = dm_modal_f.copy()
    idx_ms2 = dm_modal_level2.idx
    idx_ms1f = dm_modal_fts_level1.idx
    idx_ms4f = dm_modal_fts_level4.idx
    for y in range(2030, 2055, 5):
        dm_modal_level2.array[idx_ms2["EU27"], idx_ms2[y], :, :] = np.nan
    for m in ["HDVH", "HDVL", "HDVM", "IWW", "aviation", "marine", "rail"]:
        l1 = dm_modal_fts_level1.array[idx_ms1f["EU27"], idx_ms1f[2050], :, idx_ms1f[m]]
        l4 = dm_modal_fts_level4.array[idx_ms4f["EU27"], idx_ms4f[2050], :, idx_ms4f[m]]
        dm_modal_level2.array[idx_ms2["EU27"], idx_ms2[2050], :, idx_ms2[m]] = (
            l1 + (l4 - l1) / 3
        )
    dm_modal_level2 = linear_fitting(dm_modal_level2, years_fts)
    dm_modal_fts_level2 = dm_modal_level2.filter({"Years": years_fts})

    # Level 3: midpoint of L2 and L4
    dm_modal_fts_level3 = dm_modal_fts_level2.copy()
    idx_ms3 = dm_modal_fts_level3.idx
    idx_ms2f = dm_modal_fts_level2.idx
    idx_ms4f = dm_modal_fts_level4.idx
    dm_modal_fts_level3.array[idx_ms3["EU27"], :, :, :] = (
        dm_modal_fts_level2.array[idx_ms2f["EU27"], :, :, :]
        + dm_modal_fts_level4.array[idx_ms4f["EU27"], :, :, :]
    ) / 2

    DM_fts["freight_modal-share"][1] = dm_modal_fts_level1
    DM_fts["freight_modal-share"][2] = dm_modal_fts_level2
    DM_fts["freight_modal-share"][3] = dm_modal_fts_level3
    DM_fts["freight_modal-share"][4] = dm_modal_fts_level4

    # Total tkm (bn-tkm): BAU all 4 levels (no binding demand reduction target).
    dm_tkmtot_f = DM_tkmtot_freight["ots"]["freight_tkm"].copy()
    dm_tkmtot_f.add(np.nan, col_label=years_fts, dummy=True, dim="Years")
    dm_tkmtot_f = _make_fts(
        dm_tkmtot_f,
        "tra_freight_tkm-total-demand",
        baseyear_start,
        baseyear_end,
        years_fts,
        dim="Variables",
    )
    dm_tkm_fts = dm_tkmtot_f.filter({"Years": years_fts})

    for i in range(1, 5):
        DM_fts["freight_tkm"][i] = dm_tkm_fts

    ######################################################
    ##### FREIGHT TECHNOLOGY SHARE NEW FTS          #####
    ######################################################

    # Level 1: BAU continuation + rail clamped to 2023 OTS (noisy trend).
    dm_new_f = dm_new_freight_ots.copy()
    dm_new_f.add(np.nan, col_label=years_fts, dummy=True, dim="Years")
    dm_new_f = linear_fitting(dm_new_f, years_fts, min_t0=0, min_tb=0)
    dm_new_fts_level1 = dm_new_f.filter({"Years": years_fts})
    for y in years_fts:
        dm_new_fts_level1[
            "EU27", y, "tra_freight_technology-share_new", "rail", "CEV"
        ] = dm_new_freight_ots[
            "EU27", 2023, "tra_freight_technology-share_new", "rail", "CEV"
        ]
        dm_new_fts_level1[
            "EU27", y, "tra_freight_technology-share_new", "rail", "ICE-diesel"
        ] = dm_new_freight_ots[
            "EU27", 2023, "tra_freight_technology-share_new", "rail", "ICE-diesel"
        ]

    # Level 2: Reg (EU) 2019/1242 (amended) — HDV ZEV milestones for road freight.
    # 45% ZEV by 2030, 65% by 2035, 90% by 2040, 100% by 2050.
    # https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32019R1242
    # Non-road modes (rail, IWW, marine, aviation) = L1 (no binding ZEV targets).
    dm_new_fts_level2 = dm_new_fts_level1.copy()
    bev_l2_milestones = {
        2025: None,
        2030: 0.45,
        2035: 0.65,
        2040: 0.90,
        2045: 0.95,
        2050: 1.00,
    }
    for m in ["HDVH", "HDVL", "HDVM"]:
        bev_2023 = dm_new_freight_ots[
            "EU27", 2023, "tra_freight_technology-share_new", m, "BEV"
        ]
        if np.isnan(bev_2023):
            bev_2023 = 0.0
        bev_l2_milestones[2025] = bev_2023 + (0.45 - bev_2023) * (2025 - 2023) / (
            2030 - 2023
        )
        for y in years_fts:
            bev_y = bev_l2_milestones[y]
            dm_new_fts_level2[
                "EU27", y, "tra_freight_technology-share_new", m, "BEV"
            ] = bev_y
            dm_new_fts_level2[
                "EU27", y, "tra_freight_technology-share_new", m, "ICE-diesel"
            ] = max(0.0, 1.0 - bev_y)
            for tech in ["ICE-gas", "ICE-gasoline", "ICE", "FCEV", "H2", "CEV"]:
                dm_new_fts_level2[
                    "EU27", y, "tra_freight_technology-share_new", m, tech
                ] = 0.0

    # Level 4: 100% BEV for road HDV by 2035 (theoretical maximum electrification rate
    # consistent with vehicle turnover — DLS B2DS pace; non-road = L1).
    dm_new_fts_level4 = dm_new_fts_level1.copy()
    bev_l4_milestones = {
        2025: None,
        2030: None,
        2035: 1.00,
        2040: 1.00,
        2045: 1.00,
        2050: 1.00,
    }
    for m in ["HDVH", "HDVL", "HDVM"]:
        bev_2023 = dm_new_freight_ots[
            "EU27", 2023, "tra_freight_technology-share_new", m, "BEV"
        ]
        if np.isnan(bev_2023):
            bev_2023 = 0.0
        bev_l4_milestones[2025] = bev_2023 + (1.0 - bev_2023) * (2025 - 2023) / (
            2035 - 2023
        )
        bev_l4_milestones[2030] = bev_2023 + (1.0 - bev_2023) * (2030 - 2023) / (
            2035 - 2023
        )
        for y in years_fts:
            bev_y = bev_l4_milestones[y]
            dm_new_fts_level4[
                "EU27", y, "tra_freight_technology-share_new", m, "BEV"
            ] = bev_y
            dm_new_fts_level4[
                "EU27", y, "tra_freight_technology-share_new", m, "ICE-diesel"
            ] = max(0.0, 1.0 - bev_y)
            for tech in ["ICE-gas", "ICE-gasoline", "ICE", "FCEV", "H2", "CEV"]:
                dm_new_fts_level4[
                    "EU27", y, "tra_freight_technology-share_new", m, tech
                ] = 0.0

    # Level 3: midpoint of L2 and L4
    dm_new_fts_level3 = dm_new_fts_level2.copy()
    idx_ts3 = dm_new_fts_level3.idx
    idx_ts2 = dm_new_fts_level2.idx
    idx_ts4 = dm_new_fts_level4.idx
    dm_new_fts_level3.array[idx_ts3["EU27"], :, :, :, :] = (
        dm_new_fts_level2.array[idx_ts2["EU27"], :, :, :, :]
        + dm_new_fts_level4.array[idx_ts4["EU27"], :, :, :, :]
    ) / 2

    DM_fts["freight_technology-share_new"][1] = dm_new_fts_level1
    DM_fts["freight_technology-share_new"][2] = dm_new_fts_level2
    DM_fts["freight_technology-share_new"][3] = dm_new_fts_level3
    DM_fts["freight_technology-share_new"][4] = dm_new_fts_level4

    ######################################################
    ##### FREIGHT VEHICLE EFFICIENCY NEW FTS        #####
    ######################################################

    # Level 1: BAU continuation — 2000-2019 trend (pre-COVID, consistent with other freight
    # levers). Using all years (default) overshoots by including the steep 1990s decline;
    # 2000-2019 is more representative of the recent regulatory-driven improvement pace.
    dm_eneff_f = dm_eneff_freight_ots.copy()
    dm_eneff_f.add(np.nan, col_label=years_fts, dummy=True, dim="Years")
    dm_eneff_f = linear_fitting(
        dm_eneff_f,
        years_fts,
        min_t0=0.1,
        min_tb=0.1,
        based_on=list(range(2000, 2020)),
    )
    dm_eneff_fts_level1 = dm_eneff_f.filter({"Years": years_fts})

    # Level 4: DLS B2DS tech-efficiency gains for road HDV (no vehicle size reduction
    # factor — trucks cannot be downsized like cars).
    # ICE thermal: ×0.61 from 2023 OTS by 2050 (−39% consistent with DLS B2DS WEU road).
    # BEV: ×0.87 from 2023 OTS by 2050 (−13%).
    # Non-road modes and other techs: L1 (no published EU target).
    dm_eneff_level4 = dm_eneff_f.copy()
    idx_ef4 = dm_eneff_level4.idx
    idx_ef_ots = dm_eneff_freight_ots.idx
    road_eff_l4_factors = {
        "ICE-diesel": 0.61,
        "ICE-gas": 0.61,
        "ICE-gasoline": 0.61,
        "BEV": 0.87,
    }
    for m in ["HDVH", "HDVL", "HDVM"]:
        for tech, factor in road_eff_l4_factors.items():
            val_2023 = dm_eneff_freight_ots.array[
                idx_ef_ots["EU27"],
                idx_ef_ots[2023],
                idx_ef_ots["tra_freight_vehicle-efficiency_new"],
                idx_ef_ots[m],
                idx_ef_ots[tech],
            ]
            if np.isnan(val_2023) or val_2023 <= 0:
                continue
            val_2050 = val_2023 * factor
            for y in years_fts:
                t = (y - 2023) / (2050 - 2023)
                dm_eneff_level4.array[
                    idx_ef4["EU27"],
                    idx_ef4[y],
                    idx_ef4["tra_freight_vehicle-efficiency_new"],
                    idx_ef4[m],
                    idx_ef4[tech],
                ] = val_2023 + t * (val_2050 - val_2023)
    dm_eneff_fts_level4 = dm_eneff_level4.filter({"Years": years_fts})

    # Level 2: default interpolation L1 + (L4−L1)/3 for road HDV per tech.
    # Reg 2019/1242 drives ZEV adoption (lever freight_technology-share_new), not MJ/vkm.
    # Non-road: L1 (no binding per-vehicle energy target).
    dm_eneff_level2 = dm_eneff_f.copy()
    idx_ef2 = dm_eneff_level2.idx
    idx_ef1f = dm_eneff_fts_level1.idx
    idx_ef4f_l2 = dm_eneff_fts_level4.idx
    for m in ["HDVH", "HDVL", "HDVM"]:
        for tech in road_eff_l4_factors:
            l1_val = dm_eneff_fts_level1.array[
                idx_ef1f["EU27"],
                idx_ef1f[2050],
                idx_ef1f["tra_freight_vehicle-efficiency_new"],
                idx_ef1f[m],
                idx_ef1f[tech],
            ]
            l4_val = dm_eneff_fts_level4.array[
                idx_ef4f_l2["EU27"],
                idx_ef4f_l2[2050],
                idx_ef4f_l2["tra_freight_vehicle-efficiency_new"],
                idx_ef4f_l2[m],
                idx_ef4f_l2[tech],
            ]
            if np.isnan(l1_val) or np.isnan(l4_val):
                continue
            val_2023 = dm_eneff_freight_ots.array[
                idx_ef_ots["EU27"],
                idx_ef_ots[2023],
                idx_ef_ots["tra_freight_vehicle-efficiency_new"],
                idx_ef_ots[m],
                idx_ef_ots[tech],
            ]
            val_2050 = l1_val + (l4_val - l1_val) / 3
            for y in years_fts:
                t = (y - 2023) / (2050 - 2023)
                dm_eneff_level2.array[
                    idx_ef2["EU27"],
                    idx_ef2[y],
                    idx_ef2["tra_freight_vehicle-efficiency_new"],
                    idx_ef2[m],
                    idx_ef2[tech],
                ] = val_2023 + t * (val_2050 - val_2023)
    dm_eneff_fts_level2 = dm_eneff_level2.filter({"Years": years_fts})

    # Level 3: midpoint of L2 and L4
    dm_eneff_fts_level3 = dm_eneff_fts_level2.copy()
    idx_ef3 = dm_eneff_fts_level3.idx
    idx_ef2f = dm_eneff_fts_level2.idx
    idx_ef4f = dm_eneff_fts_level4.idx
    dm_eneff_fts_level3.array[idx_ef3["EU27"], :, :, :, :] = (
        dm_eneff_fts_level2.array[idx_ef2f["EU27"], :, :, :, :]
        + dm_eneff_fts_level4.array[idx_ef4f["EU27"], :, :, :, :]
    ) / 2

    DM_fts["freight_vehicle-efficiency_new"][1] = dm_eneff_fts_level1
    DM_fts["freight_vehicle-efficiency_new"][2] = dm_eneff_fts_level2
    DM_fts["freight_vehicle-efficiency_new"][3] = dm_eneff_fts_level3
    DM_fts["freight_vehicle-efficiency_new"][4] = dm_eneff_fts_level4

    ##################################
    ##### FUEL-MIX FTS          #####
    ##################################

    # Build BAU continuation (IWW/marine from 2021-2022 trend; rest from 2000-2019).
    dm_fuelmix = dm_fuelmix_ots.copy()
    dm_fuelmix.add(np.nan, col_label=years_fts, dummy=True, dim="Years")
    dm_fuelmix = _make_fts(dm_fuelmix, "IWW", 2021, 2022, years_fts, dim="Categories2")
    dm_fuelmix = _make_fts(
        dm_fuelmix,
        "aviation",
        baseyear_start,
        baseyear_end,
        years_fts,
        dim="Categories2",
    )
    dm_fuelmix = _make_fts(
        dm_fuelmix, "marine", 2021, 2022, years_fts, dim="Categories2"
    )
    dm_fuelmix = _make_fts(
        dm_fuelmix, "rail", baseyear_start, baseyear_end, years_fts, dim="Categories2"
    )
    dm_fuelmix = _make_fts(
        dm_fuelmix, "road", baseyear_start, baseyear_end, years_fts, dim="Categories2"
    )

    # Level 1: BAU
    dm_fuelmix_fts_level1 = dm_fuelmix.filter({"Years": years_fts})

    # Level 2: binding EU regulations by mode
    # Road/rail/IWW: RED III (Reg 2023/2413) — 14% renewable energy in transport by 2030
    # https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32023R2413
    # Aviation: ReFuelEU Aviation (Reg 2023/2405) — SAF blending mandates
    # https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32023R2405
    # Marine: FuelEU Maritime (Reg 2023/1805) — GHG intensity milestones
    # https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32023R1805
    dm_fuelmix_level2 = dm_fuelmix.copy()
    idx_fm2 = dm_fuelmix_level2.idx

    # RED III milestones for road/rail/IWW: biofuel fraction at 5-yr marks (hold from 2030)
    # 14% renewable by 2030 → ~0.14 biofuel (efuel ~0, negligible by 2030)
    red3_biofuel = {
        2025: 0.07,
        2030: 0.14,
        2035: 0.14,
        2040: 0.14,
        2045: 0.14,
        2050: 0.14,
    }
    for mode in ["road", "rail", "IWW"]:
        for y in years_fts:
            dm_fuelmix_level2.array[
                idx_fm2["EU27"],
                idx_fm2[y],
                idx_fm2["tra_fuel-mix"],
                idx_fm2["biofuel"],
                idx_fm2[mode],
            ] = red3_biofuel[y]
            dm_fuelmix_level2.array[
                idx_fm2["EU27"],
                idx_fm2[y],
                idx_fm2["tra_fuel-mix"],
                idx_fm2["efuel"],
                idx_fm2[mode],
            ] = 0.0

    # ReFuelEU Aviation: SAF mandate (biofuel + efuel total); split 80% biofuel / 20% efuel
    # Mandate: 2025=2%, 2030=6%, 2035=20%, 2040=34%, 2045=42%, 2050=70%
    refueleu_total = {
        2025: 0.02,
        2030: 0.06,
        2035: 0.20,
        2040: 0.34,
        2045: 0.42,
        2050: 0.70,
    }
    for y in years_fts:
        total = refueleu_total[y]
        dm_fuelmix_level2.array[
            idx_fm2["EU27"],
            idx_fm2[y],
            idx_fm2["tra_fuel-mix"],
            idx_fm2["biofuel"],
            idx_fm2["aviation"],
        ] = total * 0.80
        dm_fuelmix_level2.array[
            idx_fm2["EU27"],
            idx_fm2[y],
            idx_fm2["tra_fuel-mix"],
            idx_fm2["efuel"],
            idx_fm2["aviation"],
        ] = total * 0.20

    # FuelEU Maritime: GHG intensity milestones translated to alt-fuel fraction;
    # −6% by 2025, −14.5% by 2030, −31% by 2035, −62% by 2040, −80% by 2050;
    # split 70% biofuel / 30% efuel
    fueleu_maritime = {
        2025: 0.06,
        2030: 0.145,
        2035: 0.31,
        2040: 0.62,
        2045: 0.71,
        2050: 0.80,
    }
    for y in years_fts:
        total = fueleu_maritime[y]
        dm_fuelmix_level2.array[
            idx_fm2["EU27"],
            idx_fm2[y],
            idx_fm2["tra_fuel-mix"],
            idx_fm2["biofuel"],
            idx_fm2["marine"],
        ] = total * 0.70
        dm_fuelmix_level2.array[
            idx_fm2["EU27"],
            idx_fm2[y],
            idx_fm2["tra_fuel-mix"],
            idx_fm2["efuel"],
            idx_fm2["marine"],
        ] = total * 0.30

    dm_fuelmix_fts_level2 = dm_fuelmix_level2.filter({"Years": years_fts})

    # Level 4: 100% alternative fuels by 2050 (theoretical limit).
    # Aviation: 65% biofuel + 35% efuel (Destination 2050 / IPCC SR1.5 fully-decarbonised).
    # Other modes: 70% biofuel + 30% efuel.
    dm_fuelmix_level4 = dm_fuelmix.copy()
    idx_fm4 = dm_fuelmix_level4.idx
    idx_fm1 = dm_fuelmix_fts_level1.idx
    for mode in ["road", "rail", "IWW", "marine"]:
        for y in years_fts:
            l1_bio = dm_fuelmix_fts_level1.array[
                idx_fm1["EU27"],
                idx_fm1[y],
                idx_fm1["tra_fuel-mix"],
                idx_fm1["biofuel"],
                idx_fm1[mode],
            ]
            l1_efuel = dm_fuelmix_fts_level1.array[
                idx_fm1["EU27"],
                idx_fm1[y],
                idx_fm1["tra_fuel-mix"],
                idx_fm1["efuel"],
                idx_fm1[mode],
            ]
            t = (y - 2025) / (2050 - 2025) if y > 2025 else 0.0
            dm_fuelmix_level4.array[
                idx_fm4["EU27"],
                idx_fm4[y],
                idx_fm4["tra_fuel-mix"],
                idx_fm4["biofuel"],
                idx_fm4[mode],
            ] = l1_bio + t * (0.70 - l1_bio)
            dm_fuelmix_level4.array[
                idx_fm4["EU27"],
                idx_fm4[y],
                idx_fm4["tra_fuel-mix"],
                idx_fm4["efuel"],
                idx_fm4[mode],
            ] = l1_efuel + t * (0.30 - l1_efuel)
    for y in years_fts:
        l1_bio_avi = dm_fuelmix_fts_level1.array[
            idx_fm1["EU27"],
            idx_fm1[y],
            idx_fm1["tra_fuel-mix"],
            idx_fm1["biofuel"],
            idx_fm1["aviation"],
        ]
        l1_efuel_avi = dm_fuelmix_fts_level1.array[
            idx_fm1["EU27"],
            idx_fm1[y],
            idx_fm1["tra_fuel-mix"],
            idx_fm1["efuel"],
            idx_fm1["aviation"],
        ]
        t = (y - 2025) / (2050 - 2025) if y > 2025 else 0.0
        dm_fuelmix_level4.array[
            idx_fm4["EU27"],
            idx_fm4[y],
            idx_fm4["tra_fuel-mix"],
            idx_fm4["biofuel"],
            idx_fm4["aviation"],
        ] = l1_bio_avi + t * (0.65 - l1_bio_avi)
        dm_fuelmix_level4.array[
            idx_fm4["EU27"],
            idx_fm4[y],
            idx_fm4["tra_fuel-mix"],
            idx_fm4["efuel"],
            idx_fm4["aviation"],
        ] = l1_efuel_avi + t * (0.35 - l1_efuel_avi)
    dm_fuelmix_fts_level4 = dm_fuelmix_level4.filter({"Years": years_fts})

    # Level 3: midpoint of L2 and L4
    dm_fuelmix_fts_level3 = dm_fuelmix_fts_level2.copy()
    idx_fm3 = dm_fuelmix_fts_level3.idx
    idx_fm2f = dm_fuelmix_fts_level2.idx
    idx_fm4f = dm_fuelmix_fts_level4.idx
    dm_fuelmix_fts_level3.array[idx_fm3["EU27"], :, :, :, :] = (
        dm_fuelmix_fts_level2.array[idx_fm2f["EU27"], :, :, :, :]
        + dm_fuelmix_fts_level4.array[idx_fm4f["EU27"], :, :, :, :]
    ) / 2

    DM_fts["fuel-mix"][1] = dm_fuelmix_fts_level1
    DM_fts["fuel-mix"][2] = dm_fuelmix_fts_level2
    DM_fts["fuel-mix"][3] = dm_fuelmix_fts_level3
    DM_fts["fuel-mix"][4] = dm_fuelmix_fts_level4

    ################
    ##### SAVE #####
    ################

    os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)
    with open(_CACHE_PATH, "wb") as f:
        pickle.dump(DM_fts, f)
    return DM_fts


if __name__ == "__main__":
    from transition_compass_model._database.pre_processing.transport.EU.params import (
        years_fts,
        years_ots,
    )
    from transition_compass_model._database.pre_processing.transport.EU.processors.freight_modal_share import (
        run as freight_modal_run,
    )
    from transition_compass_model._database.pre_processing.transport.EU.processors.freight_tech_share_new import (
        run as freight_tech_share_run,
    )
    from transition_compass_model._database.pre_processing.transport.EU.processors.freight_utilization_rate import (
        run as freight_uti_run,
    )
    from transition_compass_model._database.pre_processing.transport.EU.processors.freight_veh_efficiency_new import (
        run as freight_eneff_run,
    )
    from transition_compass_model._database.pre_processing.transport.EU.processors.fuel_mix import (
        run as fuel_mix_run,
    )
    from transition_compass_model._database.pre_processing.transport.EU.processors.fxa_passenger_tech import (
        run as tech_run,
    )
    from transition_compass_model._database.pre_processing.transport.EU.processors.passenger_modal_share import (
        run as modal_run,
    )
    from transition_compass_model._database.pre_processing.transport.EU.processors.passenger_occupancy import (
        run as occ_run,
    )
    from transition_compass_model._database.pre_processing.transport.EU.processors.passenger_tech_share_new import (
        run as tech_share_run,
    )
    from transition_compass_model._database.pre_processing.transport.EU.processors.passenger_utilization_rate import (
        run as uti_run,
    )
    from transition_compass_model._database.pre_processing.transport.EU.processors.passenger_veh_efficiency_new import (
        run as eneff_run,
    )

    _, dm_fleet, dm_new_raw, _ = tech_run(years_ots, years_fts)
    _, DM_pkm = modal_run(years_ots, years_fts)
    dm_occ_ots, dm_vkm_ots, dm_pkm_avi_terr_ots = occ_run(DM_pkm, years_ots)
    dm_uti_ots = uti_run(dm_fleet, dm_vkm_ots, years_ots)
    dm_new_ots = tech_share_run(dm_new_raw, years_ots)
    dm_eneff_new_ots = eneff_run(years_ots)
    _, DM_tkm_freight, DM_tkmtot_freight = freight_modal_run(years_ots, years_fts)
    dm_freight_uti = freight_uti_run(years_ots, years_fts, DM_tkm_freight)
    dm_new_freight_ots = freight_tech_share_run(years_ots, years_fts)
    dm_eneff_freight_ots = freight_eneff_run(years_ots, years_fts)
    dm_fuelmix_ots = fuel_mix_run(years_ots, years_fts)
    run(
        dm_occ_ots,
        dm_vkm_ots,
        dm_pkm_avi_terr_ots,
        dm_uti_ots,
        dm_new_ots,
        dm_eneff_new_ots,
        DM_pkm,
        dm_freight_uti,
        DM_tkm_freight,
        DM_tkmtot_freight,
        dm_new_freight_ots,
        dm_eneff_freight_ots,
        dm_fuelmix_ots,
        years_ots,
        years_fts,
    )

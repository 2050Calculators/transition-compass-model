"""
Swiss freight FTS: all-scenarios freight FTS generation.

Level 1 (BAU)   : flat continuation / linear OTS trend.
Level 4 (ambitious): EP2050 ZERO-B where clean data is available.
Levels 2-3      : linear interpolation (midpoints) between 1 and 4.

EP2050 ZERO-B used for road modes (HDVH, HDVL, HDVM) only:
  freight_technology-share_new – sheet 05 Neuzulassungen Strasse
  freight_utilization-rate     – VKM (sheet 03) / fleet (sheet 02)

All other keys and non-road modes use level 1 for all 4 levels.
# TODO levels 2-4:
#   freight_tkm              – Swiss ARE demand scenario projections
#   freight_modal-share      – modal shift to rail (BAV/NEAT targets)
#   freight_vehicle-efficiency_new – per-tech efficiency improvements (EP2050 ZERO-B)
#   non-road modes (rail, IWW, marine, aviation) in freight_technology-share_new

Sources
-------
EP2050 Verkehrssektor:
  # https://www.bfe.admin.ch/bfe/en/home/policy/energy-perspectives-2050-plus.html
  # file: EP2050+_Detailergebnisse 2020-2060_Verkehrssektor_alle Szenarien_2022-04-12.xlsx
"""

import numpy as np
import openpyxl
import pandas as pd
from processors.freight_efficiency_tech_share import (
    _EP2050_PATH,
    _HDVH_HDVM_EFF_RATIO,
    _HDVH_SEG,
    _HDVL_SEG,
    _HDVM_SEG,
    _ROAD_EFF_RATIOS,
    _read_ep2050_energy,
    _read_ep2050_fleet_frac,
    _read_ep2050_vkm,
    compute_efficiency,
    compute_hdvm_hdvh_efficiency,
)

from transition_compass_model._database.pre_processing.transport.Switzerland.get_data_functions import (
    freight_data as fd,
)
from transition_compass_model.model.common.auxiliary_functions import (
    create_years_list,
    linear_fit_ratio,
    linear_fitting,
)

_ROAD_MODES = ["HDVH", "HDVL", "HDVM"]


# ---------------------------------------------------------------------------
# EP2050 ZERO-B helpers
# ---------------------------------------------------------------------------
def _find_zerob_rows(ws):
    """Return (header_row, data_rows) for the ZERO-B sub-table in a sheet.

    Each EP2050 sheet stores three scenario sub-tables (ZERO-Basis, ZERO-A,
    ZERO-B) with an identical 5-row preamble: scenario label, blank, 'zurück',
    table title, description, then the column header.
    """
    all_rows = list(ws.iter_rows(min_row=1, max_row=500, values_only=True))
    start = None
    for i, r in enumerate(all_rows):
        if r[0] is not None and str(r[0]) == "ZERO-B":
            start = i + 5  # header is always 5 rows after the scenario label
            break
    if start is None:
        raise ValueError("ZERO-B not found in sheet")
    header = all_rows[start]
    data_rows = []
    for r in all_rows[start + 1 :]:
        if r[0] is not None and isinstance(r[0], str) and r[0].startswith("ZERO"):
            break
        data_rows.append(r)
    return header, data_rows


def _zerob_tech_shares_road(years_fts):
    """Read ZERO-B new-vehicle tech shares for HDVH, HDVL, HDVM.

    Returns {mode: {tech: np.ndarray(len(years_fts))}}.
    """
    wb = openpyxl.load_workbook(_EP2050_PATH, read_only=True, data_only=True)
    header, data_rows = _find_zerob_rows(wb["05 Neuzulassungen Strasse"])
    years_ep = [int(v) for v in header[4:] if isinstance(v, (int, float))]
    n_ep = len(years_ep)

    hgv_hdvh = {t: np.zeros(n_ep) for t in sorted(set(_HDVH_SEG.values()))}
    hgv_hdvm = {t: np.zeros(n_ep) for t in sorted(set(_HDVM_SEG.values()))}
    lcv_hdvl = {t: np.zeros(n_ep) for t in sorted(set(_HDVL_SEG.values()))}

    for r in data_rows:
        cat, seg = r[1], r[2]
        if not cat or not seg or seg == "Total":
            continue
        vals = np.array(
            [v if isinstance(v, (int, float)) else 0.0 for v in r[4 : 4 + n_ep]]
        )
        if cat == "HGV" and seg in _HDVH_SEG:
            hgv_hdvh[_HDVH_SEG[seg]] += vals
        elif cat == "HGV" and seg in _HDVM_SEG:
            hgv_hdvm[_HDVM_SEG[seg]] += vals
        elif cat == "LCV" and seg in _HDVL_SEG:
            lcv_hdvl[_HDVL_SEG[seg]] += vals

    def _normalize(tech_dict):
        total = sum(tech_dict.values())
        if np.all(total == 0):
            return {t: np.zeros(n_ep) for t in tech_dict}
        return {t: np.where(total > 0, v / total, 0.0) for t, v in tech_dict.items()}

    def _align(norm_dict):
        result = {}
        for tech, arr in norm_dict.items():
            raw = pd.Series(dict(zip(years_ep, arr)))
            aligned = raw.reindex(years_fts, fill_value=np.nan).astype(float)
            result[tech] = aligned.interpolate(method="index").ffill().bfill().values
        # Renormalise after reindexing to ensure exact sum-to-1
        totals = sum(result.values())
        return {t: np.where(totals > 0, v / totals, 0.0) for t, v in result.items()}

    return {
        "HDVH": _align(_normalize(hgv_hdvh)),
        "HDVM": _align(_normalize(hgv_hdvm)),
        "HDVL": _align(_normalize(lcv_hdvl)),
    }


def _zerob_utilization_road(years_fts):
    """Read ZERO-B utilisation rate (vkm/veh/yr) for HDVH, HDVL, HDVM.

    Returns {mode: np.ndarray(len(years_fts))}.
    """
    wb = openpyxl.load_workbook(_EP2050_PATH, read_only=True, data_only=True)

    # VKM (sheet 03)
    header_v, rows_v = _find_zerob_rows(wb["03 Fahrleistung"])
    years_ep = [int(v) for v in header_v[4:] if isinstance(v, (int, float))]
    n = len(years_ep)
    lcv = np.zeros(n)
    hgv = np.zeros(n)
    in_lcv = in_hgv = done_lcv = done_hgv = False
    for r in rows_v:
        if r[1] == "LCV" and not done_lcv:
            lcv += np.array(
                [v if isinstance(v, (int, float)) else 0.0 for v in r[4 : 4 + n]]
            )
            in_lcv = True
        elif in_lcv and r[1] != "LCV":
            done_lcv = True
        if r[1] == "HGV" and not done_hgv:
            hgv += np.array(
                [v if isinstance(v, (int, float)) else 0.0 for v in r[4 : 4 + n]]
            )
            in_hgv = True
        elif in_hgv and r[1] != "HGV":
            done_hgv = True
        if done_lcv and done_hgv:
            break

    # Fleet (sheet 02)
    header_f, rows_f = _find_zerob_rows(wb["02 Flottenbestand"])
    hdvh_f = np.zeros(n)
    hdvm_f = np.zeros(n)
    hdvl_f = np.zeros(n)
    for r in rows_f:
        if r[1] is None:
            continue
        vals = np.array(
            [v if isinstance(v, (int, float)) else 0.0 for v in r[4 : 4 + n]]
        )
        if r[1] in _HDVH_SEG:
            hdvh_f += vals
        elif r[1] in _HDVM_SEG:
            hdvm_f += vals
        elif r[1] in _HDVL_SEG:
            hdvl_f += vals

    total_hgv = hdvh_f + hdvm_f
    frac = np.where(total_hgv > 0, hdvh_f / total_hgv, 0.25)
    hdvh_vkm = hgv * frac
    hdvm_vkm = hgv * (1 - frac)

    def _align(mkm, fleet):
        ur = np.where(fleet > 0, mkm * 1e6 / fleet, np.nan)
        raw = pd.Series(dict(zip(years_ep, ur)))
        return (
            raw.reindex(years_fts, fill_value=np.nan)
            .astype(float)
            .interpolate(method="index")
            .ffill()
            .bfill()
            .values
        )

    return {
        "HDVH": _align(hdvh_vkm, hdvh_f),
        "HDVM": _align(hdvm_vkm, hdvm_f),
        "HDVL": _align(lcv, hdvl_f),
    }


def _zerob_efficiency_road(dm_eff_fts, years_fts, scenario="ZERO-B"):
    """Fill dm_eff_fts with EP2050 road efficiency (energy / vkm) of `scenario`,
    by mode/tech, aligned to years_fts. Returns dm_eff_fts.
    """
    ep_energy = _read_ep2050_energy(scenario=scenario)
    ep_vkm = _read_ep2050_vkm(scenario=scenario)
    frac_hdvh = _read_ep2050_fleet_frac(years_fts)

    # efficiency(MJ/km) = energy(PJ) × 1000 / VKM(Mkm)
    def get_energy_fts(mode, tech):
        return ep_energy.loc[
            (ep_energy["Fahrzeugart"] == mode) & (ep_energy["Treibstoff"] == tech),
            years_fts,
        ].values

    def get_vkm_fts(mode, tech):
        return ep_vkm.loc[
            (ep_vkm["VehCat"] == mode) & (ep_vkm["Technology"] == tech),
            years_fts,
        ].values

    hgv_diesel_energy = get_energy_fts("HGV", "ICE-diesel")
    lcv_diesel_energy = get_energy_fts("LCV", "ICE-diesel")

    hgv_vkm = get_vkm_fts("HGV", "ICE-diesel")
    lcv_vkm = get_vkm_fts("LCV", "ICE-diesel")

    hgv_avg_eff = np.where(hgv_vkm > 0, hgv_diesel_energy * 1000.0 / hgv_vkm, np.nan)
    R = _HDVH_HDVM_EFF_RATIO
    denom = frac_hdvh["ICE-diesel"] * R + (1 - frac_hdvh["ICE-diesel"])
    hdvm_eff = np.where(denom > 0, hgv_avg_eff / denom, np.nan)
    hdvh_eff = R * hdvm_eff
    hdvl_eff = np.where(lcv_vkm > 0, lcv_diesel_energy * 1000.0 / lcv_vkm, np.nan)
    road_base_eff = {"HDVH": hdvh_eff, "HDVM": hdvm_eff, "HDVL": hdvl_eff}

    ch = "Switzerland"
    idx_e = dm_eff_fts.idx
    # --- Road modes: efficiency ---
    for mode in _ROAD_MODES:
        base_eff = road_base_eff[mode]
        for tech, ratio in _ROAD_EFF_RATIOS.items():
            if tech not in idx_e:
                continue
            if (tech in ep_energy["Treibstoff"].values) and (
                tech in ep_vkm["Technology"].values
            ):
                if mode == "HDVL":
                    dm_eff_fts.array[idx_e[ch], :, 0, idx_e[mode], idx_e[tech]] = (
                        compute_efficiency(
                            get_vkm_fts("LCV", tech), get_energy_fts("LCV", tech)
                        )
                    )
                elif mode == "HDVH":
                    # Compute HDVH and HDVM in one row
                    hdvm, hdvh = compute_hdvm_hdvh_efficiency(
                        get_vkm_fts("HGV", tech),
                        get_energy_fts("HGV", tech),
                        frac_hdvh[tech],
                    )
                    dm_eff_fts.array[idx_e[ch], :, 0, idx_e["HDVH"], idx_e[tech]] = hdvh
                    dm_eff_fts.array[idx_e[ch], :, 0, idx_e["HDVM"], idx_e[tech]] = hdvm

            else:
                dm_eff_fts.array[idx_e[ch], :, 0, idx_e[mode], idx_e[tech]] = (
                    base_eff * ratio
                )

    for country in dm_eff_fts.col_labels["Country"]:
        if country != ch:
            dm_eff_fts.array[idx_e[country], ...] = dm_eff_fts.array[idx_e[ch], ...]
    return dm_eff_fts


def _anchor_ep2050_efficiency(dm_eff_ots, dm_eff_lev1, years_ots, scenario):
    """Road efficiency following an EP2050 scenario trajectory relative to the base
    year, applied to the calibrated base-year efficiency (historical road efficiency
    is rescaled to FOEN CO2, so raw EP2050 levels would jump at the first future year).

    eff(t) = eff_ots(base) * eff_EP(t) / eff_EP(base). Non-road modes keep dm_eff_lev1.
    """
    base_year = years_ots[-1]
    years_fts = dm_eff_lev1.col_labels["Years"]
    dm_zb = dm_eff_ots.filter({"Years": [base_year]})
    dm_zb.append(dm_eff_lev1.copy(), dim="Years")
    dm_zb = _zerob_efficiency_road(dm_zb, [base_year] + years_fts, scenario=scenario)

    dm_lev4 = dm_eff_lev1.copy()
    idx = dm_lev4.idx
    idx_zb = dm_zb.idx
    for mode in _ROAD_MODES:
        zb = dm_zb.array[:, :, 0, idx_zb[mode], :]
        base = zb[:, [0], :]
        with np.errstate(divide="ignore", invalid="ignore"):
            traj = np.where(base > 0, zb[:, 1:, :] / base, 1.0)
        traj = np.nan_to_num(traj, nan=1.0)
        eff_base = dm_eff_ots.array[:, [dm_eff_ots.idx[base_year]], 0, idx[mode], :]
        dm_lev4.array[:, :, 0, idx[mode], :] = eff_base * traj
    return dm_lev4


def _anchor_ep2050_rail_efficiency(
    dm_eff, dm_eff_ots, dm_tkm_ots, dm_ms_ots, dm_tkm_fts, dm_ms_fts, years_ots
):
    """Rail efficiency [MJ/tkm] following EP2050+ freight rail energy (Abb. 112,
    ZERO Basis) per Swiss rail tkm, relative to the base year. Same definition as the
    OTS (EP2050 energy / rail tkm), so the level-1 rail energy follows EP2050.

    eff(t) = eff_ots(base) * [E_EP(t) / E_EP(base)] / [tkm(t) / tkm(base)],
    with tkm the level-1 Swiss rail tkm projection. Edits dm_eff in place.
    """
    ch = "Switzerland"
    base_year = years_ots[-1]
    years_fts = dm_eff.col_labels["Years"]

    def rail_tkm(dm_tkm, dm_ms, y):
        return (
            dm_tkm[ch, y, "tra_freight_tkm-total-demand"]
            * dm_ms[ch, y, "tra_freight_modal-share", "rail"]
        )

    tkm_base = rail_tkm(dm_tkm_ots, dm_ms_ots, base_year)
    tkm_traj = np.array([rail_tkm(dm_tkm_fts, dm_ms_fts, y) for y in years_fts])
    tkm_traj = tkm_traj / tkm_base

    energy = fd.fill_years(
        fd.read_ep2050_rail_freight_energy(), [base_year] + years_fts
    )
    energy_traj = energy[1:] / energy[0]
    traj = energy_traj / tkm_traj

    idx = dm_eff.idx
    var = "tra_freight_vehicle-efficiency_new"
    for country in dm_eff.col_labels["Country"]:
        eff_base = dm_eff_ots.array[
            dm_eff_ots.idx[country], dm_eff_ots.idx[base_year], 0, idx["rail"], :
        ]
        dm_eff.array[idx[country], :, idx[var], idx["rail"], :] = (
            eff_base[np.newaxis, :] * traj[:, np.newaxis]
        )
    return dm_eff


# ---------------------------------------------------------------------------
# Midpoint helper
# ---------------------------------------------------------------------------
def _midpoint(dm1, dm4, frac):
    """Linear interpolation: dm1 + frac * (dm4 - dm1)."""
    dm_out = dm1.copy()
    dm_out.array = dm1.array + frac * (dm4.array - dm1.array)
    return dm_out


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def build_freight_fts(DM_transport, country_list, years_ots, years_fts):
    """Build freight FTS DataMatrices for all 4 lever levels.

    Parameters
    ----------
    DM_transport : dict
        Transport DM dict containing freight OTS keys.
    country_list : list of str
    years_ots : list of int
    years_fts : list of int

    Returns
    -------
    dict
        Freight FTS keyed by variable name, each value a {lev: DataMatrix} dict.
    """
    ch = "Switzerland"
    DM_fts = {"fts": {}}
    base_year = years_ots[-1]

    # ------------------------------------------------------------------
    # freight_tkm : linear OTS trend
    # level 4 in DLS and 2,3 midpoints
    # ------------------------------------------------------------------
    dm_tkm = DM_transport["ots"]["freight_tkm"].copy()
    linear_fitting(dm_tkm, years_fts, based_on=create_years_list(2010, base_year, 1))
    dm_tkm_fts = dm_tkm.filter({"Years": years_fts})
    DM_fts["fts"]["freight_tkm"] = {lev: dm_tkm_fts.copy() for lev in range(1, 5)}

    # ------------------------------------------------------------------
    # freight_modal-share : linear extrapolation
    # For train lever 2 is PCV, 3 and 4 are random values
    # ------------------------------------------------------------------
    dm_ms = DM_transport["ots"]["freight_modal-share"].copy()
    dm_ms = linear_fit_ratio(dm_ms, years_fts, years_range=[2010, base_year])
    dm_ms_fts = dm_ms.filter({"Years": years_fts})
    DM_fts["fts"]["freight_modal-share"] = {
        lev: dm_ms_fts.copy() for lev in range(1, 5)
    }

    # ------------------------------------------------------------------
    # freight_vehicle-efficiency_new
    # Level 1  : road follows EP2050 WWB (business as usual), rail follows EP2050
    #            energy per tkm, other non-road linear OTS trend
    # Level 4  : road follows EP2050 ZERO-B, rail as level 1
    # Road trajectories are relative to the calibrated base year (see
    # _anchor_ep2050_efficiency). Levels 2-3: midpoints.
    # ------------------------------------------------------------------
    dm_eff_ots_raw = DM_transport["ots"]["freight_vehicle-efficiency_new"]
    dm_eff_ots = dm_eff_ots_raw.copy()
    linear_fitting(
        dm_eff_ots, years_fts, based_on=create_years_list(2010, base_year, 1)
    )
    dm_eff_trend = dm_eff_ots.filter({"Years": years_fts})
    dm_eff_lev1 = _anchor_ep2050_efficiency(
        dm_eff_ots_raw, dm_eff_trend, years_ots, scenario="WWB"
    )
    dm_eff_lev4 = _anchor_ep2050_efficiency(
        dm_eff_ots_raw, dm_eff_trend, years_ots, scenario="ZERO-B"
    )
    # Rail: EP2050 energy per tkm (a linear OTS trend turns negative before 2050).
    # Abb. 112 is ZERO Basis only, so levels 1 and 4 are the same.
    for dm_eff in (dm_eff_lev1, dm_eff_lev4):
        _anchor_ep2050_rail_efficiency(
            dm_eff,
            dm_eff_ots_raw,
            DM_transport["ots"]["freight_tkm"],
            DM_transport["ots"]["freight_modal-share"],
            dm_tkm_fts,
            dm_ms_fts,
            years_ots,
        )

    dm_eff_lev2 = _midpoint(dm_eff_lev1, dm_eff_lev4, 1 / 3)
    dm_eff_lev3 = _midpoint(dm_eff_lev1, dm_eff_lev4, 2 / 3)
    DM_fts["fts"]["freight_vehicle-efficiency_new"] = {
        1: dm_eff_lev1,
        2: dm_eff_lev2,
        3: dm_eff_lev3,
        4: dm_eff_lev4,
    }

    # ------------------------------------------------------------------
    # freight_technology-share_new
    # Level 1  : flat continuation of the base-year OTS value
    # Level 4  : EP2050 ZERO-B (road modes); non-road = level 1
    # Levels 2-3: midpoints
    # TODO non-road modes (rail, IWW, marine, aviation) levels 2-4
    # ------------------------------------------------------------------
    dm_ts_ots = DM_transport["ots"]["freight_technology-share_new"]

    # Level 1 (flat)
    dm_ts_lev1 = dm_ts_ots.copy()
    dm_ts_lev1.add(np.nan, dim="Years", col_label=years_fts, dummy=True)
    dm_ts_lev1.fill_nans("Years")
    dm_ts_lev1 = dm_ts_lev1.filter({"Years": years_fts})

    # Level 4: override road modes with EP2050 ZERO-B
    zerob_shares = _zerob_tech_shares_road(years_fts)
    dm_ts_lev4 = dm_ts_lev1.copy()
    idx = dm_ts_lev4.idx
    for mode in _ROAD_MODES:
        # Zero out this mode first, then fill with ZERO-B values
        dm_ts_lev4.array[idx[ch], :, 0, idx[mode], :] = 0.0
        for tech, vals in zerob_shares[mode].items():
            if tech in idx:
                dm_ts_lev4.array[idx[ch], :, 0, idx[mode], idx[tech]] = vals
        for country in dm_ts_lev4.col_labels["Country"]:
            if country != ch:
                dm_ts_lev4.array[idx[country], :, 0, idx[mode], :] = dm_ts_lev4.array[
                    idx[ch], :, 0, idx[mode], :
                ]

    dm_ts_lev2 = _midpoint(dm_ts_lev1, dm_ts_lev4, 1 / 3)
    dm_ts_lev3 = _midpoint(dm_ts_lev1, dm_ts_lev4, 2 / 3)
    DM_fts["fts"]["freight_technology-share_new"] = {
        1: dm_ts_lev1,
        2: dm_ts_lev2,
        3: dm_ts_lev3,
        4: dm_ts_lev4,
    }

    # ------------------------------------------------------------------
    # freight_utilization-rate
    # Level 1  : flat continuation of the base-year OTS value (load-factor + utilisation-rate)
    # Level 4  : EP2050 ZERO-B utilisation-rate for road; load-factor = level 1
    # Levels 2-3: midpoints
    # TODO load-factor levels 2-4 (no EP2050 scenario data available)
    # ------------------------------------------------------------------
    dm_ur_ots = DM_transport["ots"]["freight_utilization-rate"]

    # Level 1 (flat)
    dm_ur_lev1 = dm_ur_ots.copy()
    dm_ur_lev1.add(np.nan, dim="Years", col_label=years_fts, dummy=True)
    dm_ur_lev1.fill_nans("Years")
    dm_ur_lev1 = dm_ur_lev1.filter({"Years": years_fts})

    # Level 4: override utilisation-rate with ZERO-B; load-factor unchanged
    # ZERO-B trajectory relative to the base year, applied to the calibrated base-year
    # utilisation rate (EP2050 levels differ from the BFS-based historical values)
    base_year = years_ots[-1]
    zerob_ur = _zerob_utilization_road([base_year] + years_fts)
    dm_ur_lev4 = dm_ur_lev1.copy()
    idx = dm_ur_lev4.idx
    var_ur = "tra_freight_utilisation-rate"
    for mode in _ROAD_MODES:
        traj = zerob_ur[mode][1:] / zerob_ur[mode][0]
        for country in dm_ur_lev4.col_labels["Country"]:
            ur_base = dm_ur_ots[country, base_year, var_ur, mode]
            dm_ur_lev4.array[idx[country], :, idx[var_ur], idx[mode]] = ur_base * traj

    dm_ur_lev2 = _midpoint(dm_ur_lev1, dm_ur_lev4, 1 / 3)
    dm_ur_lev3 = _midpoint(dm_ur_lev1, dm_ur_lev4, 2 / 3)
    DM_fts["fts"]["freight_utilization-rate"] = {
        1: dm_ur_lev1,
        2: dm_ur_lev2,
        3: dm_ur_lev3,
        4: dm_ur_lev4,
    }

    return DM_fts["fts"]

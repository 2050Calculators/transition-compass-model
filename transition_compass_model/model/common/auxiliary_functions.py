import base64
import json
import math
import os
import pickle
import re
import warnings
from os import listdir
from os.path import isfile, join

import deepl
import numpy as np
import pandas as pd
import requests
from scipy.interpolate import CubicSpline, interp1d
from scipy.stats import linregress

from transition_compass_model.model.common.data_matrix_class import DataMatrix
from transition_compass_model.model.common.io_database import (
    database_to_dm,
    dm_to_database,
    read_database,
    update_database_from_db,
)


def add_missing_ots_years(dm, startyear, baseyear):
    # Add all years as np.nan
    years_ots = list(range(startyear, baseyear + 1))
    years_missing = list(set(years_ots) - set(dm.col_labels["Years"]))
    if len(years_missing) > 0:
        dm.add(np.nan, dim="Years", col_label=years_missing, dummy=True)
        dm.sort("Years")

    # Fill nans
    dm.fill_nans(dim_to_interp="Years")

    return


def add_all_missing_fts_years(dm, baseyear, lastyear):
    # Given a DataMatrix in the style of EUcalc with years every 5 for fts, it returns a DataMatrix with all years
    # whose values are set to nan
    # Add missing years from 2016 to 2050
    missing_years = list(range(baseyear + 1, lastyear + 1))
    for y in dm.col_labels["Years"]:
        if y in missing_years:
            missing_years.remove(y)

    cols = {
        "Country": dm.col_labels["Country"],
        "Years": missing_years,
        "Variables": dm.col_labels["Variables"],
    }
    dm_fts_missing = DataMatrix(col_labels=cols)
    cols = dm_fts_missing.col_labels
    dm_fts_missing.array = np.nan * np.ones(
        shape=(len(cols["Country"]), len(cols["Years"]), len(cols["Variables"]))
    )
    dm.append(dm_fts_missing, dim="Years")
    dm.sort(dim="Years")

    return dm


def interpolate_nans(arr, x_values):
    nan_indices = np.isnan(arr)
    # Create an interpolation function with cubic spline
    arr[nan_indices] = np.interp(
        x_values[nan_indices], x_values[~nan_indices], arr[~nan_indices]
    )
    return arr


def interpolate_nan_cubic(arr, x_values):
    # Create an interpolation function using cubic spline
    interp_func = interp1d(
        x_values[~np.isnan(arr)],
        arr[~np.isnan(arr)],
        kind="cubic",
        fill_value="extrapolate",
    )
    # Interpolate the NaN values
    arr_interp = np.where(np.isnan(arr), interp_func(x_values), arr)
    return arr_interp


def interpolate_nan_smooth(arr, x_values):
    not_nan_indices = ~np.isnan(arr)

    if np.any(not_nan_indices):
        # Cubic spline interpolation for non-NaN values
        spline = CubicSpline(
            x_values[not_nan_indices], arr[not_nan_indices], bc_type="clamped"
        )

        # Apply the spline function to the x_values
        arr_interp_spline = spline(x_values)

        # Clip the interpolated values to the range of the non-NaN values
        arr_interp = np.clip(
            arr_interp_spline, min(arr[not_nan_indices]), max(arr[not_nan_indices])
        )
    else:
        # If there are no non-NaN values, return the original array
        arr_interp = arr

    return arr_interp


def adjust_trend(dm, baseyear, expected_trend):
    # Takes a DataMatrix containing ots and fts, the baseyear and the expected_trend
    # if the actual trend is not following the expected trend it sets the 2050 value to the same at the 2015 value
    # (actually it sets it to the mean value of the last few years)
    if expected_trend is None:
        return dm
    # perform a mean over the last years
    last_ots_years = slice(
        dm.idx[baseyear - 5], dm.idx[baseyear + 1]
    )  # last_ots_years = range(dm.idx[baseyear-5], dm.idx[baseyear+1])
    last_ots_values = np.mean(dm.array[:, last_ots_years, ...], axis=1)
    increasing_loc = dm.array[:, -1, ...] > last_ots_values
    noise = dm.array[:, 0 : dm.idx[baseyear], ...].std(axis=1)
    if expected_trend == "decreasing":
        dm.array[:, -1, ...] = np.where(
            increasing_loc, last_ots_values - noise, dm.array[:, -1, ...]
        )
    if expected_trend == "increasing":
        dm.array[:, -1, ...] = np.where(
            ~increasing_loc, last_ots_values + noise, dm.array[:, -1, ...]
        )
    return dm


# ---------------------------------------------------------------------------
# Midpoint helper
# ---------------------------------------------------------------------------
def midpoint(dm1, dm4, frac):
    """Linear interpolation: dm1 + frac * (dm4 - dm1)."""
    dm_out = dm1.copy()
    dm_out.array = dm1.array + frac * (dm4.array - dm1.array)
    return dm_out


def flatten_curve_edges(dm, baseyear, length):
    idx = dm.idx
    for j in range(length):
        dm.array[:, idx[baseyear] + j, ...] = dm.array[:, idx[baseyear], ...]
        dm.array[:, -1 - j, ...] = dm.array[:, -1, ...]
    return dm


def remove_2015_from_fts_db(filename, lever):
    # Remove year 2015 in fts
    # Read db
    df_db = read_database(filename, lever, db_format=True)
    # Read fts
    df_db_fts = df_db.loc[df_db["level"] != 0]
    df_db_fts = df_db_fts.loc[df_db_fts["timescale"] != 2015]
    # Read ots
    df_db_ots = df_db.loc[df_db["level"] == 0]
    df_db = pd.concat([df_db_ots, df_db_fts], axis=0)
    df_db.sort_values(by=["geoscale", "timescale"], axis=0, inplace=True)

    # Extract full path to file
    current_file_directory = os.path.dirname(os.path.abspath(__file__))
    folderpath = os.path.join(current_file_directory, "../../_database/data/csv/")
    file = folderpath + filename + ".csv"
    # Write to file
    df_db.to_csv(file, sep=";", index=False)
    return


def merge_ots_fts(df_ots, df_fts, levername):
    df_ots.drop(columns=[levername], inplace=True)
    df_fts.drop(columns=[levername], inplace=True)
    rename_ots = {}
    for col in df_ots.columns:
        rename_ots[col] = col.replace("ots_", "")
    df_ots.rename(columns=rename_ots, inplace=True)
    rename_fts = {}
    for col in df_fts.columns:
        rename_fts[col] = col.replace("fts_", "")
    df_fts.rename(columns=rename_fts, inplace=True)
    df = pd.concat([df_ots, df_fts], axis=0)
    df.sort_values(by=["Country", "Years"], axis=0, inplace=True)
    return df


def compute_stock(dm, rr_regex, tot_regex, waste_col, new_col, out_type=int):
    # Function to compute stock MFA. It determines the waste and the new input
    # based on the total and the renewal_rate.
    # rr_regex: is a regex pattern to find the renewal rate data in dm 'Variables'
    # tot_regex: is a regex pattern to find the tot stock in dm 'Variables'
    # waste_col and new_col are the column names of the output Variables that will be added to dm
    rr_pattern = re.compile(rr_regex)
    tot_pattern = re.compile(tot_regex)
    for col in dm.col_labels["Variables"]:
        if re.match(rr_pattern, col):
            rr_col = col
        elif re.match(tot_pattern, col):
            tot_col = col
    # waste(ti + n) = [ (n-1)/n * tot(ti+n) + 1/n *tot(ti) ] x [ (n-1)/n * RR(ti+n) + 1/n *RR(ti) ]
    # create tot(ti) and RR(ti)
    dm.lag_variable(tot_pattern, 1, "_tmn")
    dm.lag_variable(rr_pattern, 1, "_tmn")
    # compute n as delta(years)
    years = np.array(dm.col_labels["Years"])
    n = np.diff(years)
    n = np.concatenate(
        (np.array([n[0]]), n)
    )  # add value for first year to have the same size
    idx = dm.index_all()
    # Compute tot and rr at time t-1
    dm.array = np.moveaxis(dm.array, 1, -1)  # moves years dim at the end
    tot_tm1 = (
        (n - 1) / n * dm.array[:, idx[tot_col], ...]
        + 1 / n * dm.array[:, idx[tot_col + "_tmn"], ...]
    ).astype(out_type)
    rr_tm1 = (n - 1) / n * dm.array[:, idx[rr_col], ...] + 1 / n * dm.array[
        :, idx[rr_col + "_tmn"], ...
    ]
    dm.array = np.moveaxis(dm.array, -1, 1)  # moves years back in position
    tot_tm1 = np.moveaxis(tot_tm1, -1, 1)
    rr_tm1 = np.moveaxis(rr_tm1, -1, 1)
    # waste = renewal_rate(t-1) x tot(t-1)
    waste_tmp = (rr_tm1 * tot_tm1).astype(out_type)
    # tot(t) = tot(t-1) + new(t) - waste(t) -> new(t) = tot(t) - tot(t-1) + waste(t)
    new_tmp = (waste_tmp + dm.array[:, :, idx[tot_col], ...] - tot_tm1).astype(out_type)
    # Fix fist year in series by taking next year value
    new_tmp[:, 0, :] = new_tmp[:, 1, :]
    # Deal with negative values
    # Check for negative values in new_cols
    tot = dm.array[:, :, dm.idx[tot_col], :]
    new_tmp[new_tmp < 0] = 0
    waste_tmp[new_tmp < 0] = (tot_tm1[new_tmp < 0] - tot[new_tmp < 0]).astype(out_type)
    # Add waste and new to datamatrix
    unit = dm.units[tot_col]
    dm.add(waste_tmp, dim="Variables", col_label=waste_col, unit=unit)
    dm.add(new_tmp, dim="Variables", col_label=new_col, unit=unit)
    # Remove the lagged columns
    dm.drop(dim="Variables", col_label=".*_tmn")
    return


def filter_geoscale(geo_pattern):
    current_file_directory = os.path.dirname(os.path.abspath(__file__))
    mypath = os.path.join(current_file_directory, "../../_database/data/datamatrix")
    files = [f for f in listdir(mypath) if isfile(join(mypath, f))]

    for file in files:
        if ".pickle" in file:
            with open(join(mypath, file), "rb") as handle:
                DM_module = pickle.load(handle)
            DM_module_geo = {"fts": {}, "ots": {}}
            for key in DM_module.keys():
                if key in ["fxa", "calibration"]:
                    DM_module_geo[key] = {}
                    if isinstance(DM_module[key], dict):
                        for var_name in DM_module[key].keys():
                            dm = DM_module[key][var_name]
                            dm_geo = dm.filter_w_regex({"Country": geo_pattern})
                            DM_module_geo[key][var_name] = dm_geo
                    else:
                        DM_module_geo[key] = DM_module[key].filter_w_regex(
                            {"Country": geo_pattern}
                        )
                elif key == "fts":
                    for lever_name in DM_module[key].keys():
                        DM_module_geo[key][lever_name] = {}
                        # If you have lever_value,
                        if 1 in DM_module[key][lever_name]:
                            for level_val in DM_module[key][lever_name].keys():
                                dm = DM_module[key][lever_name][level_val]
                                dm_geo = dm.filter_w_regex({"Country": geo_pattern})
                                DM_module_geo[key][lever_name][level_val] = dm_geo
                        else:
                            for group in DM_module[key][lever_name].keys():
                                DM_module_geo[key][lever_name][group] = {}
                                for level_val in DM_module[key][lever_name][
                                    group
                                ].keys():
                                    dm = DM_module[key][lever_name][group][level_val]
                                    dm_geo = dm.filter_w_regex({"Country": geo_pattern})
                                    DM_module_geo[key][lever_name][group][level_val] = (
                                        dm_geo
                                    )
                elif key == "ots":
                    for lever_name in DM_module[key].keys():
                        # if there are groups
                        if isinstance(DM_module[key][lever_name], dict):
                            DM_module_geo[key][lever_name] = {}
                            for group in DM_module[key][lever_name].keys():
                                dm = DM_module[key][lever_name][group]
                                dm_geo = dm.filter_w_regex({"Country": geo_pattern})
                                DM_module_geo[key][lever_name][group] = dm_geo
                        # otherwise if you only have one dataframe
                        else:
                            dm = DM_module[key][lever_name]
                            dm_geo = dm.filter_w_regex({"Country": geo_pattern})
                            DM_module_geo[key][lever_name] = dm_geo
                elif key == "constant":
                    DM_module_geo[key] = DM_module[key]
                else:
                    raise ValueError(
                        f"pickle can only contain fxa, ots, fts, constant and calibration "
                        f"as dictionary key, error in file {file}, for key {key}"
                    )

            current_file_directory = os.path.dirname(os.path.abspath(__file__))
            path_geo = os.path.join(
                current_file_directory, "../../_database/data/datamatrix/geoscale/"
            )
            f_geo = join(path_geo, file)
            with open(f_geo, "wb") as handle:
                pickle.dump(DM_module_geo, handle, protocol=pickle.HIGHEST_PROTOCOL)

    return


def check_ots_fts_match(DM, lever_setting):
    DM_ots_fts = {}
    for lever in DM["ots"].keys():
        level_value = lever_setting["lever_" + lever]
        # If there are groups
        if isinstance(DM["ots"][lever], dict):
            DM_ots_fts[lever] = {}
            for group in DM["ots"][lever].keys():
                dm = DM["ots"][lever][group]
                dm_fts = DM["fts"][lever][group][level_value]
                if "Categories1" in dm.dim_labels:
                    missing_cat_ots = list(
                        set(dm_fts.col_labels["Categories1"])
                        - set(dm.col_labels["Categories1"])
                    )
                    if len(missing_cat_ots) > 0:
                        dm_fts.drop(dim="Categories1", col_label=missing_cat_ots)
                        print(f"dm_ots in {lever},{group} missing {missing_cat_ots}")
                    missing_cat_fts = list(
                        set(dm.col_labels["Categories1"])
                        - set(dm_fts.col_labels["Categories1"])
                    )
                    if len(missing_cat_fts) > 0:
                        dm.drop(dim="Categories1", col_label=missing_cat_fts)
                        print(f"dm_fts in {lever},{group} missing {missing_cat_fts}")
                dm.append(dm_fts, dim="Years")
                DM_ots_fts[lever][group] = dm
        else:
            dm = DM["ots"][lever]
            dm_fts = DM["fts"][lever][level_value]
            missing_cat_ots = list(
                set(dm_fts.col_labels["Categories1"])
                - set(dm.col_labels["Categories1"])
            )
            if "Categories1" in dm.dim_labels:
                if len(missing_cat_ots) > 0:
                    dm_fts.drop(dim="Categories1", col_label=missing_cat_ots)
                    print(f"dm_ots in {lever} missing {missing_cat_ots}")
                missing_cat_fts = list(
                    set(dm.col_labels["Categories1"])
                    - set(dm_fts.col_labels["Categories1"])
                )
                if len(missing_cat_fts) > 0:
                    dm.drop(dim="Categories1", col_label=missing_cat_fts)
                    print(f"dm_fts in {lever} missing {missing_cat_fts}")
            dm.append(dm_fts, dim="Years")
            DM_ots_fts[lever] = dm

    return DM_ots_fts


def read_level_data(DM, lever_setting):
    # Reads the pickle database for ots and fts for the right lever_setting and returns a dictionary of datamatrix
    DM_ots_fts = {}
    for lever in DM["ots"].keys():
        level_value = lever_setting["lever_" + lever]
        # If there are groups
        if isinstance(DM["ots"][lever], dict):
            DM_ots_fts[lever] = {}
            for group in DM["ots"][lever].keys():
                dm = DM["ots"][lever][group]
                dm_fts = DM["fts"][lever][group][level_value]
                dm.append(dm_fts, dim="Years")
                DM_ots_fts[lever][group] = dm
        else:
            dm = DM["ots"][lever]
            dm_fts = DM["fts"][lever][level_value]
            dm.append(dm_fts, dim="Years")
            DM_ots_fts[lever] = dm

    return DM_ots_fts


#  Update Constant file (overwrite existing & append new data)
def update_interaction_constant_from_file(file_new):
    db_new = read_database(file_new, lever="", db_format=True)
    file_out = "interactions_constants"
    update_database_from_db(file_out, db_new)
    return


def cdm_to_dm(cdm, countries_list, years_list):
    arr_temp = cdm.array[np.newaxis, np.newaxis, ...]
    arr_temp = np.repeat(arr_temp, len(countries_list), axis=0)
    arr_temp = np.repeat(arr_temp, len(years_list), axis=1)
    cy_cols = {
        "Country": countries_list.copy(),
        "Years": years_list.copy(),
    }
    new_cols = {**cy_cols, **cdm.col_labels}
    dm = DataMatrix(col_labels=new_cols, units=cdm.units)
    dm.array = arr_temp
    return dm


def simulate_input(from_sector, to_sector, num_cat=0):
    current_file_directory = os.path.dirname(os.path.abspath(__file__))

    # get file
    xls_directory = os.path.join(current_file_directory, "../../_database/data/xls")
    files = np.array(os.listdir(xls_directory))
    file = files[
        [
            bool(re.search(from_sector + "-to-" + to_sector + ".xlsx", str(i)))
            for i in files
        ]
    ].tolist()[0]
    xls_file_directory = xls_directory + "/" + file
    df = pd.read_excel(xls_file_directory)

    # get dm
    dm = DataMatrix.create_from_df(df, num_cat=num_cat)
    return dm


def material_decomposition(dm, cdm):
    num_dim = len(dm.dim_labels)
    # raise error
    if num_dim <= 3 or num_dim > 5:
        raise ValueError("This function works only for dm with categories (max 2)")

    # unit
    unit = cdm.units.copy()
    key_old = list(unit)[0]
    unit["material-decomposition"] = unit.pop(key_old)
    value_old = list(unit.values())[0]
    unit["material-decomposition"] = value_old.split("/")[0]

    # get col names
    if num_dim == 4:
        # # raise error
        # if dm.col_labels["Categories1"] != cdm.col_labels["Categories1"]:
        #     raise ValueError("Put product in the same category for both dm and cdm")

        arr = dm.array[..., np.newaxis] * cdm.array[np.newaxis, np.newaxis, :, :, :]
        dm_out = DataMatrix.based_on(
            arr,
            format=dm,
            units=unit,
            change={
                "Variables": ["material-decomposition"],
                "Categories2": cdm.col_labels["Categories2"],
            },
        )

    if num_dim == 5:
        # # raise error
        # if dm.col_labels["Categories2"] != cdm.col_labels["Categories2"]:
        #     raise ValueError("Put product in the same category for both dm and cdm")

        arr = (
            dm.array[..., np.newaxis]
            * cdm.array[np.newaxis, np.newaxis, :, :, np.newaxis, :]
        )
        dm_out = DataMatrix.based_on(
            arr,
            format=dm,
            units=unit,
            change={
                "Variables": ["material-decomposition"],
                "Categories3": cdm.col_labels["Categories2"],
            },
        )

    return dm_out


def difference_with_data(
    dm_model, dm_data, year_start, year_end, years_show, category_operation="Variables"
):
    # if dm_model and dm_data do not have the same dimension return an error
    if len(dm_model.dim_labels) != len(dm_data.dim_labels):
        raise ValueError("dm_model and dm_data must have the same dimensions")
    # if dms have more than one variable return an error
    if len(dm_model.col_labels["Variables"]) > 1:
        raise ValueError("You can only calibrate one variable at the time")
    # if dm_model and dm_data do not have the same unit return an error
    variab_model = dm_model.col_labels[category_operation][0]
    variab_data = dm_data.col_labels[category_operation][0]
    if dm_model.units[variab_model] != dm_data.units[variab_data]:
        raise ValueError("dm_model and dm_data must have the same unit")

    years = list(range(year_start, year_end + 1))
    dm_model_sub = dm_model.filter({"Years": years})
    dm_data_sub = dm_data.filter({"Years": years})

    dm_model_sub.rename_col(variab_model, "model", category_operation)
    dm_data_sub.rename_col(variab_data, "data", category_operation)
    dm_model_sub.append(dm_data_sub, category_operation)
    dm_model_sub.array[dm_model_sub.array == 0] = (
        np.nan
    )  # this is as groupbys done outside function can give zero when aggregating nans
    dm_model_sub.operation("model", "-", "data", category_operation, "delta", "")
    dm_model_sub.operation(
        "delta",
        "/",
        "data",
        category_operation,
        "rate",
        "percentage",
    )
    dm_model_sub.array = dm_model_sub.array * 100
    dm_model_sub.array = np.round(dm_model_sub.array, 0)
    dm_model_sub = dm_model_sub.filter({category_operation: ["rate"]})

    df_output = pd.melt(
        dm_model_sub.filter({"Years": years_show}).write_df(), ["Country", "Years"]
    )

    return df_output


def difference_with_data_graph(dm_model, dm_data, title):
    dm_model.filter({"Years": dm_data.col_labels["Years"]}, inplace=True)
    dm_model.rename_col(dm_model.col_labels["Variables"][0], "model", "Variables")
    dm_data.rename_col(dm_data.col_labels["Variables"][0], "data", "Variables")
    dm_graph = dm_model.copy()
    dm_graph.append(dm_data, "Variables")
    if len(dm_graph.dim_labels) == 4:
        dm_graph.datamatrix_plot(title=title)
    if len(dm_graph.dim_labels) == 5:
        dm_graph.flatten().datamatrix_plot(title=title)
    if len(dm_graph.dim_labels) == 6:
        dm_graph.flatten().flatten().datamatrix_plot(title=title)


def calibration_rates(
    dm,
    dm_cal,
    years_setting,
    calibration_start_year=1990,
    calibration_end_year=2023,
    fts_median_years=None,
):
    # dm is the datamatrix with data to be calibrated
    # dm_cal is the datamatrix with the reference data
    # the function returns a datamatrix with the calibration rates
    # all datamartix should have the same shape
    # fts_median_years: if None, the years after calibration_end_year hold the
    # rate of calibration_end_year. If n, they hold the median rate of the last
    # n calibration years (non-finite rates ignored), so that one year (often
    # an extrapolated one, or one with a large stock change) does not set the
    # rate up to 2050.

    if np.all(np.isnan(dm_cal.array)):
        dm_cal_sub = dm_cal.copy()
        dm_cal_sub.array[...] = 1

    else:
        # if dm and dm_cal do not have the same dimension return an error
        if len(dm.dim_labels) != len(dm_cal.dim_labels):
            raise ValueError("dm and dm_cal must have the same dimensions")
        if len(dm.col_labels["Variables"]) > 1:
            raise ValueError("You can only calibrate one variable at the time")

        # subset based on years of calibration
        years_sub = np.array(
            range(calibration_start_year, calibration_end_year + 1, 1)
        ).tolist()
        dm_sub = dm.filter({"Years": years_sub})
        dm_cal_sub = dm_cal.filter({"Years": years_sub})

        # if dm_sub and dm_cal_sub have same variable name, rename dm_cal_sub
        variabs = dm_sub.col_labels["Variables"]
        variabs_cal = dm_cal_sub.col_labels["Variables"]
        if variabs == variabs_cal:
            for i in range(0, len(variabs)):
                dm_cal_sub.rename_col(variabs_cal[i], "cal_" + variabs[i], "Variables")

        # get calibration rates = (calib - variable)/variable
        dm_cal_sub.append(dm_sub, "Variables")
        var_raw = dm_sub.col_labels["Variables"][0]
        var_cal = dm_cal_sub.col_labels["Variables"][0]
        # delta = calibration - raw
        dm_cal_sub.operation(var_cal, "-", var_raw, out_col="delta", unit="")
        dm_cal_sub.operation("delta", "/", var_raw, out_col="cal_rate", unit="%")
        dm_cal_sub.array = dm_cal_sub.array + 1
        # dm_cal_sub.datamatrix_plot()
        dm_cal_sub.filter({"Variables": ["cal_rate"]}, inplace=True)
        # df_check = dm_cal_sub.write_df()
        # dm_cal_sub.datamatrix_plot()

        # adjust missing years in dm_cal_sub

        # get new years post calibration_end_year
        years = dm_cal_sub.col_labels["Years"]
        years_fts = list(
            range(
                years_setting[2], years_setting[3] + years_setting[4], years_setting[4]
            )
        )
        if years_setting[1] in years:
            years_new_post = years_fts
        else:
            years_new_post_temp = list(
                range(years[len(years) - 1] + 1, years_setting[1] + 1)
            )
            years_new_post = years_new_post_temp + years_fts

        # get index of dm_cal_sub
        idx = dm_cal_sub.idx

        # for missing years pre calibration_start_year, add them with value of first available year
        years_new_pre = list(range(years_setting[0], calibration_start_year))
        for y in years_new_pre:
            dm_cal_sub.add(
                dm_cal_sub[:, calibration_start_year, ...], dim="Years", col_label=[y]
            )
        dm_cal_sub.sort("Years")

        # for missing years post calibration_end_year, add them with value of
        # last available year, or the median of the last fts_median_years years
        if fts_median_years is None:
            rate_post = dm_cal_sub.array[:, idx[calibration_end_year], ...]
        else:
            last_years = range(
                calibration_end_year - fts_median_years + 1, calibration_end_year + 1
            )
            arr = dm_cal_sub.array[:, [idx[y] for y in last_years], ...]
            arr = np.where(np.isfinite(arr), arr, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN
                rate_post = np.nanmedian(arr, axis=1)
            rate_post = np.where(np.isfinite(rate_post), rate_post, 1.0)
        for i in years_new_post:
            dm_cal_sub.add(
                rate_post,
                dim="Years",
                col_label=[i],
            )
        dm_cal_sub.sort("Years")

    # return
    return dm_cal_sub


def cost(dm_activity, dm_cost, cost_type, baseyear=2015, unit_cost=True):
    # error if there are more activities
    if len(dm_activity.col_labels["Variables"]) > 1:
        raise ValueError("This function works only for one activity at the time")

    # error if there are more than 1 category
    if len(dm_activity.dim_labels) > 4:
        raise ValueError("This function works only for a datamatrix with 1 category")
    # note: this option is here for choosing non-zero values in the linear option, to be lifted later on in case

    # Check that they have the same categories
    for dim in dm_cost.dim_labels:
        if "Categories" in dim:
            assert dm_activity.col_labels[dim] == dm_cost.col_labels[dim]

    # filter for selected cost_type
    dm_cost = dm_cost.filter_w_regex(
        {"Variables": ".*" + cost_type + ".*|.*evolution-method.*"}
    )
    dm_cost.rename_col_regex(cost_type + "-", "", dim="Variables")
    dm_cost.rename_col("baseyear", "unit-cost-baseyear", "Variables")

    # get some constants
    activity_last_cat = dm_activity.dim_labels[-1]
    activity_name = dm_activity.col_labels["Variables"][0]
    activity_unit = dm_activity.units[activity_name]
    cost_unit_denominator = re.split("/", dm_cost.units["unit-cost-baseyear"])[1]
    years = dm_activity.col_labels["Years"]
    years_na = np.array(years)[[i < baseyear for i in years]].tolist()

    # error if unit is not the same
    if cost_unit_denominator != activity_unit:
        raise ValueError(
            f"The unit of the activity is {activity_unit} while the denominator of the unit of costs is {cost_unit_denominator}. Make the unit of the activity as {cost_unit_denominator}."
        )

    ######################
    ##### UNIT COSTS #####
    ######################

    # get countries
    countries = dm_activity.col_labels["Country"]

    ##### LEARNING RATE METHODOLOGY #####

    # keep only variables that have evolution-method == 2 or 3
    idx = dm_cost.idx
    keep_LR = (
        (dm_cost.array[0, :, idx["evolution-method"], ...] == 2)
        | (dm_cost.array[0, :, idx["evolution-method"], ...] == 3)
    )[0].tolist()

    if any(keep_LR):
        # set damatrixes
        keep = np.array(dm_activity.col_labels[activity_last_cat])[keep_LR].tolist()
        dm_activity_LR = dm_activity.filter({activity_last_cat: keep})
        dm_cost_LR = dm_cost.filter({activity_last_cat: keep})
        idx_a_LR = dm_activity_LR.idx
        idx_c_LR = dm_cost_LR.idx

        # make activity cumulative
        dm_activity_LR.array[:, :, idx_a_LR[activity_name], ...] = np.cumsum(
            dm_activity_LR.array[:, :, idx_a_LR[activity_name], ...], axis=1
        )

        # learning = cumulated activity ^ b_factor
        arr_temp = (
            dm_activity_LR.array[:, :, idx_a_LR[activity_name], ...]
            ** dm_cost_LR.array[:, :, idx_c_LR["b-factor"], ...]
        )
        dm_activity_LR.add(
            arr_temp, dim="Variables", col_label="learning", unit=activity_unit
        )

        # a_factor = unit_cost_baseyear / (cumulated activity in baseyear)^b
        years_keep = np.array(years)[
            [i >= baseyear for i in years]
        ].tolist()  # get years from baseyear onwards

        def keep_first_nonzero(country, variable):
            # function to select the first non-zero number per country, for each variable in activity (it gives back 1 value)
            # note that doing this one country at the time, one variable at the time is compulsory
            dm_temp = dm_activity_LR.filter(
                {"Country": [country], "Years": years_keep}
            )  # subset only from baseyear onwards
            idx_temp = dm_temp.idx
            arr_temp = dm_temp.array[:, :, idx_temp[activity_name], idx_temp[variable]]
            index = arr_temp != 0
            if index.any():
                return arr_temp[arr_temp != 0][0]
            else:
                return 0

        arr_temp = np.array(
            [[keep_first_nonzero(c, v) for c in countries] for v in keep]
        )
        arr_temp = np.moveaxis(arr_temp, 1, 0)
        arr_temp1 = dm_cost_LR.array[:, :, idx_c_LR["unit-cost-baseyear"], ...] / (
            arr_temp[:, np.newaxis, ...]
            ** dm_cost_LR.array[:, :, idx_c_LR["b-factor"], ...]
        )
        dm_cost_LR.add(
            arr_temp1,
            dim="Variables",
            col_label="a-factor",
            unit="num/" + activity_unit,
        )
        idx_c_LR = dm_cost_LR.idx

        # unit cost = a_factor * learning
        arr_temp = (
            dm_cost_LR.array[:, :, idx_c_LR["a-factor"], ...]
            * dm_activity_LR.array[:, :, idx_a_LR["learning"], ...]
        )
        dm_activity_LR.add(
            arr_temp,
            dim="Variables",
            col_label="unit-cost",
            unit="EUR/" + activity_unit,
        )
        dm_activity_LR.filter({"Variables": ["unit-cost"]}, inplace=True)
        dm_cost_LR = dm_activity_LR
        del idx_c_LR, idx_a_LR, arr_temp

    ##### LINEAR EVOLUTION METHODOLOGY #####

    # keep only variables that have evolution-method == 1
    idx = dm_cost.idx
    keep_LE = (dm_cost.array[0, :, idx["evolution-method"], ...] == 1)[0].tolist()

    if any(keep_LE):
        # set damatrixes
        keep = np.array(dm_activity.col_labels[activity_last_cat])[keep_LE].tolist()
        dm_activity_LE = dm_activity.filter({activity_last_cat: keep})
        dm_cost_LE = dm_cost.filter({activity_last_cat: keep})
        # idx_a_LE = dm_activity_LE.idx
        idx_c_LE = dm_cost_LE.idx

        # unit_cost = d_factor * (years - baseyear) + unit_cost_baseyear
        years_diff = np.array(dm_activity.col_labels["Years"]) - baseyear
        dm_activity_LE.array = np.moveaxis(
            dm_activity_LE.array, 1, -1
        )  # move years to end (to match dimension of years_diff in operation below)
        dm_cost_LE.array = np.moveaxis(
            dm_cost_LE.array, 1, -1
        )  # move years to end (to match dimension of years_diff in operation below)
        arr_temp = (
            dm_cost_LE.array[:, idx_c_LE["d-factor"], ...] * years_diff
            + dm_cost_LE.array[:, idx_c_LE["unit-cost-baseyear"], ...]
        )
        arr_temp = np.moveaxis(arr_temp, -1, 1)  # move years back to second position
        dm_activity_LE.array = np.moveaxis(
            dm_activity_LE.array, -1, 1
        )  # move years back to second position
        dm_activity_LE.add(
            arr_temp,
            dim="Variables",
            col_label="unit-cost",
            unit="EUR/" + activity_unit,
        )
        dm_activity_LE.filter({"Variables": ["unit-cost"]}, inplace=True)
        idx_temp = dm_activity.idx
        dm_activity_LE.array[:, [idx_temp[y] for y in years_na], ...] = (
            np.nan
        )  # FIXME: this is done to reflect knime, see later what to do
        dm_cost_LE = dm_activity_LE

        del arr_temp, idx_c_LE

    ##### PUT TOGETHER #####

    countries = dm_activity.col_labels["Country"]
    dm_cost = dm_activity.filter({"Variables": [activity_name]})
    if any(keep_LE) and any(keep_LR):
        dm_cost_LR.append(dm_cost_LE, activity_last_cat)
        dm_cost_LR.sort(activity_last_cat)
        dm_cost.append(dm_cost_LR, dim="Variables")
    if not any(keep_LR):
        dm_cost.append(dm_cost_LE, dim="Variables")
    if not any(keep_LE):
        dm_cost.append(dm_cost_LR, dim="Variables")

    #################
    ##### COSTS #####
    #################

    # cost = unit cost by country * activity / 1000000
    idx = dm_cost.idx
    arr_temp = (
        dm_cost.array[:, :, idx["unit-cost"], ...]
        * dm_cost.array[:, :, idx[activity_name], ...]
        / 1000000
    )
    dm_cost.add(arr_temp, dim="Variables", col_label=cost_type, unit="MEUR")

    # substitute inf with nan
    dm_cost.array[dm_cost.array == np.inf] = np.nan

    # return
    return dm_cost


def material_switch(
    dm,
    dm_ots_fts,
    cdm_const,
    material_in,
    material_out,
    product,
    switch_percentage_prefix,
    switch_ratio_prefix,
    dict_for_output=None,
):
    # this function does a material switch between materials
    # dm contains the data on the products' material decomposition (obtained with the function material_decomposition())
    # dm_ots_fts contains the lever data with the material switch percentages
    # cdm_const contains the constants for the switch ratios
    # material_in is the material that will be switched from
    # material_out is the material that will be switched to
    # product is the product for which we are doing the material switch
    # switch_percentage_prefix is the prefix for the product in the dm_ots_fts
    # switch_ratio_prefix is the prefix for the material switch ratio in cdm_const
    # dict_for_output is an optional dictionary where the function saves variables that will be used for material switch impact in emissions in industry
    # note that this function overwrites directly into the dm.

    if len(dm.dim_labels) == 3 | len(dm.dim_labels) == 6:
        raise ValueError(
            "At the moment this function works only for dms with products in Category1 and materials in Category2"
        )

    # get constants
    material_in_to_out = [material_in + "-to-" + i for i in material_out]
    product_category = dm.dim_labels[-2]
    material_category = dm.dim_labels[-1]

    # if one of the materials out is not in data, create it
    idx_matindata = [i in dm.col_labels[material_category] for i in material_out]
    if not all(idx_matindata):
        dm.add(
            np.nan,
            dim=material_category,
            col_label=np.array(material_out)[[not i for i in idx_matindata]].tolist(),
            dummy=True,
        )
        dm.sort(material_category)

    # get material in and material out
    dm_temp = dm.filter({product_category: [product]})
    dm_temp = dm_temp.filter({material_category: [material_in] + material_out})

    # get switch percentages
    dm_temp2 = dm_ots_fts.filter(
        {product_category: [switch_percentage_prefix + i for i in material_in_to_out]}
    )

    # get switch ratios
    dm_temp3 = cdm_const.filter(
        {"Variables": [switch_ratio_prefix + i for i in material_in_to_out]}
    )

    # get materials out
    idx = dm.idx
    idx_temp = dm_temp.idx
    idx_temp2 = dm_temp2.idx
    idx_temp3 = dm_temp3.idx
    for i in range(len(material_out)):
        # get material in-to-out
        arr_temp = (
            dm_temp.array[:, :, :, :, idx_temp[material_in]]
            * dm_temp2.array[
                :,
                :,
                :,
                idx_temp2[switch_percentage_prefix + material_in_to_out[i]],
                np.newaxis,
            ]
        )
        dm_temp.add(arr_temp, dim=material_category, col_label=material_in_to_out[i])
        dm_temp.add(
            arr_temp * -1,
            dim=material_category,
            col_label=material_in_to_out[i] + "_minus",
        )

        # get material in-to-out-times-switch-ratio
        arr_temp = (
            dm_temp.array[:, :, :, :, idx_temp[material_in_to_out[i]]]
            * dm_temp3.array[idx_temp3[switch_ratio_prefix + material_in_to_out[i]]]
        )
        dm_temp.add(
            arr_temp,
            dim=material_category,
            col_label=material_in_to_out[i] + "_times_ratio",
        )

        # get material out
        if idx_matindata[i]:
            dm_temp4 = dm_temp.filter(
                {
                    material_category: [
                        material_out[i],
                        material_in_to_out[i] + "_times_ratio",
                    ]
                }
            )
            dm.array[:, :, :, idx[product], idx[material_out[i]]] = np.nansum(
                dm_temp4.array[:, :, 0, :, :], axis=-1
            )
        else:
            dm_temp4 = dm_temp.filter(
                {material_category: [material_in_to_out[i] + "_times_ratio"]}
            )
            dm.array[:, :, :, idx[product], idx[material_out[i]]] = dm_temp4.array[
                :, :, 0, 0, :
            ]

    # get material in and write
    dm_temp4 = dm_temp.filter(
        {material_category: [material_in] + [i + "_minus" for i in material_in_to_out]}
    )
    dm.array[:, :, :, idx[product], idx[material_in]] = np.nansum(
        dm_temp4.array[:, :, 0, :, :], axis=-1
    )

    # get material in-to-out and write
    if dict_for_output is not None:
        dict_for_output[product + "_" + material_in_to_out[0]] = dm_temp.filter(
            {material_category: material_in_to_out}
        )

    return


def energy_switch(
    dm_energy_demand,
    dm_energy_carrier_mix,
    carrier_in,
    carrier_out,
    dm_energy_carrier_mix_prefix,
):
    # this function does the energy switch
    # dm_energy_demand is the dm with technologies (cat1) and energy carriers (cat2)
    # dm_energy_carrier_mix is the dm with technologies (cat1) and % for the switches (cat2)
    # carrier_in is the carrier that gets switched
    # carrier_out is the carrier that is switched to
    # dm_energy_carrier_mix_prefix is the prefix for the energy switch in dm_energy_carrier_mix

    # get categories
    carriers_category = dm_energy_demand.dim_labels[-1]

    # get carriers
    carrier_all = dm_energy_demand.col_labels[carriers_category]
    carrier_in_exclude = np.array(carrier_all)[
        [i not in carrier_in for i in carrier_all]
    ].tolist()

    # for all material-technologies, get energy demand for all carriers but carrier out and excluded ones
    dm_temp1 = dm_energy_demand.filter_w_regex(
        {carriers_category: "^((?!" + "|".join(carrier_in_exclude) + ").)*$"}
    )

    # get percentages of energy switched to carrier out for each of material-technology
    dm_temp2 = dm_energy_carrier_mix.filter_w_regex(
        {carriers_category: ".*" + dm_energy_carrier_mix_prefix}
    )

    # for all material-technologies, get additional demand for carrier out for each energy carrier
    names = dm_temp1.col_labels[carriers_category]
    for i in names:
        dm_temp1.rename_col(i, i + "_total", carriers_category)
    dm_temp1.deepen()
    dm_temp1.add(
        dm_temp1.array,
        dim=dm_temp1.dim_labels[-1],
        col_label=dm_energy_carrier_mix_prefix,
    )
    idx_temp1 = dm_temp1.idx
    dm_temp1.array[..., idx_temp1[dm_energy_carrier_mix_prefix]] = (
        dm_temp1.array[..., idx_temp1[dm_energy_carrier_mix_prefix]] * dm_temp2.array
    )

    # get total carrier out switched
    dm_temp3 = dm_temp1.group_all(dim=carriers_category, inplace=False)
    dm_temp3.drop(carriers_category, "total")

    # sum this additional demand for carrier out due to switch to carrier-out demand
    dm_temp3.append(
        dm_energy_demand.filter({carriers_category: [carrier_out]}), carriers_category
    )
    idx = dm_energy_demand.idx
    dm_energy_demand.array[:, :, :, :, idx[carrier_out]] = np.nansum(
        dm_temp3.array, axis=-1
    )

    # for each energy carrier, subtract additional demand for carrier out due to switch
    dm_temp1.array[..., idx_temp1[dm_energy_carrier_mix_prefix]] = (
        dm_temp1.array[..., idx_temp1[dm_energy_carrier_mix_prefix]] * -1
    )  # this is to do minus with np.nansum
    dm_temp1.add(
        np.nansum(dm_temp1.array, axis=-1, keepdims=True),
        dim=dm_temp1.dim_labels[-1],
        col_label="final",
    )
    dm_temp1.drop(dm_temp1.dim_labels[-1], ["total", dm_energy_carrier_mix_prefix])
    dm_temp1 = dm_temp1.flatten()
    dm_temp1.rename_col_regex(str1="_final", str2="", dim=carriers_category)
    drops = dm_temp1.col_labels[carriers_category]
    dm_energy_demand.drop(carriers_category, drops)
    dm_energy_demand.append(dm_temp1, carriers_category)
    dm_energy_demand.sort(carriers_category)


def linear_fitting(
    dm, years_ots, max_t0=None, max_tb=None, min_t0=None, min_tb=None, based_on=None
):
    # max/min_t0/tb are the max min value that the linear fitting can extrapolate to at t=t0 (1990) and t=tb (baseyear)
    # Define a function to apply linear regression and extrapolate
    # based_on can be a list of years on which you want to base the extrapolation
    def extrapolate_to_year(arr, years, target_year):
        mask = ~np.isnan(arr) & np.isfinite(arr)

        filtered_arr = arr[mask]
        filtered_years = np.array(years)[mask]

        # If it's all nan
        if filtered_arr.size < 2:
            extrapolated_value = np.nan * target_year
            return extrapolated_value

        slope, intercept, _, _, _ = linregress(filtered_years, filtered_arr)
        extrapolated_value = intercept + slope * target_year

        return extrapolated_value

    years_tot = set(dm.col_labels["Years"]) | set(years_ots)
    years_missing = list(set(years_tot) - set(dm.col_labels["Years"]))
    dm.add(np.nan, dim="Years", col_label=years_missing, dummy=True)
    dm.sort("Years")

    if based_on is not None:
        dm_orig = dm.copy()
        idx = dm.idx
        # Set dm to nan everywhere except in based on
        idx_nan = [idx[y] for y in years_tot if y not in based_on]
        dm.array[:, idx_nan, ...] = np.nan

    start_year = int(dm.col_labels["Years"][0])
    end_year = int(dm.col_labels["Years"][-1])
    # Check if start_year has value different than nan, else extrapolate

    # extrapolated array values at year = start_year
    for year_target in [start_year, end_year]:
        # Apply the function along the last axis (years axis)
        array_reshaped = np.moveaxis(dm.array, 1, -1)
        extrapolated_year = np.apply_along_axis(
            extrapolate_to_year,
            axis=-1,
            arr=array_reshaped,
            years=dm.col_labels["Years"],
            target_year=year_target,
        )

        # If start_year is not in dm, set dm value at start_year to extrapolated value
        if year_target == start_year:
            if min_t0 is not None:
                extrapolated_year = np.maximum(extrapolated_year, min_t0)
            if max_t0 is not None:
                extrapolated_year = np.minimum(extrapolated_year, max_t0)
        if year_target == end_year:
            if min_tb is not None:
                extrapolated_year = np.maximum(extrapolated_year, min_tb)
            if max_tb is not None:
                extrapolated_year = np.minimum(extrapolated_year, max_tb)
        # Where dm is nan replace with extrapolated value
        idx = dm.idx
        dm.array = np.moveaxis(dm.array, 1, 0)
        mask_nan = np.isnan(dm.array[idx[year_target], ...])
        dm.array[idx[year_target], mask_nan] = extrapolated_year[mask_nan]
        dm.array = np.moveaxis(dm.array, 0, 1)

    # Fill nan
    dm.fill_nans(dim_to_interp="Years")

    if based_on is not None:
        mask_orig = ~np.isnan(dm_orig.array)
        dm.array[mask_orig] = dm_orig.array[mask_orig]

    return dm


def linear_fit_ratio(
    dm, years_fts, years_range=[2015, 2023], category_to_normalise="Categories1"
):
    """Linear_fitting but constrained above 0 and normalised to 1 in the first year of the range"""

    linear_fitting(
        dm, years_fts, based_on=list(range(years_range[0], years_range[1] + 1))
    )
    constrained_array = dm.array
    constrained_array[constrained_array < 0] = 0
    dm.array = constrained_array
    dm.fill_nans("Years")
    dm.normalise(category_to_normalise)
    return dm


def fill_years_to_baseyear(dm, new_baseyear, dm_next=None, old_baseyear=None):
    """Return a copy of dm with every missing year up to new_baseyear added.

    A new year takes the value of dm_next if dm_next has that year. Otherwise it
    is interpolated linearly between the closest known years before and after it
    (from dm and dm_next), or holds the last known value if there is no later year.
    Finally, NaNs are replaced by the previous year's value, so the new base year is
    never empty where the old one had data: in the added years, or, if old_baseyear
    is given, in every year after old_baseyear up to new_baseyear (some fxa leave
    their old forecast years empty, to be filled at run time from the base year).
    """
    years_have = [int(y) for y in dm.col_labels["Years"]]
    years_next = (
        [] if dm_next is None else [int(y) for y in dm_next.col_labels["Years"]]
    )
    years_add = [
        y for y in range(years_have[0], new_baseyear + 1) if y not in years_have
    ]

    def value_at(y):
        if y in years_have:
            return dm.array[:, years_have.index(y), ...]
        if y in years_next:
            return dm_next.array[:, years_next.index(y), ...]
        return None

    def to_fill(y):
        if old_baseyear is None:
            return y in years_add
        return old_baseyear < y <= new_baseyear

    years_new = sorted(set(years_have) | set(years_add))
    arrays = []
    for y in years_new:
        arr = value_at(y)
        if arr is None:
            prev = max(t for t in years_have if t < y)
            later = [t for t in years_have + years_next if t > y]
            if later:
                nxt = min(later)
                w = (y - prev) / (nxt - prev)
                arr = value_at(prev) * (1 - w) + value_at(nxt) * w
            else:
                arr = value_at(prev)
        arr = np.array(arr, dtype=float)
        if arrays and to_fill(y):
            arr = np.where(np.isnan(arr), arrays[-1], arr)
        arrays.append(arr)

    dm_out = DataMatrix(
        col_labels={**dm.col_labels, "Years": years_new}, units=dm.units
    )
    dm_out.array = np.stack(arrays, axis=1)
    return dm_out


def move_baseyear(dm_ots, dm_fts, new_baseyear):
    """Move the base year of an ots/fts pair, e.g. from 2023 to 2025, when the
    historical data is not available for the new years.

    The forecast values up to new_baseyear become "historical" values: dm_ots gets
    every year up to new_baseyear (taken from dm_fts where it has the year, the
    years in between interpolated linearly, see fill_years_to_baseyear), and
    dm_fts keeps only the years after new_baseyear.

    Args:
        dm_ots: historical DataMatrix, ending before new_baseyear
        dm_fts: forecast DataMatrix (one lever level) with the same structure
        new_baseyear (int)

    Returns:
        (dm_ots_new, dm_fts_new): new DataMatrices, the inputs are not modified
    """
    dm_ots_new = fill_years_to_baseyear(dm_ots, new_baseyear, dm_next=dm_fts)
    years_fts = [y for y in dm_fts.col_labels["Years"] if int(y) > new_baseyear]
    dm_fts_new = dm_fts.filter({"Years": years_fts})
    return dm_ots_new, dm_fts_new


def linear_fitting_ots_db(df_db, years_ots, countries="all"):
    df_db["timescale"] = df_db["timescale"].astype(int)
    levers = list(set(df_db["lever"]))

    if len(levers) > 1:
        raise ValueError(
            "There is more than one lever in the file, use only one lever per file"
        )
    lever_name = levers[0]
    module = list(set(df_db["module"]))
    if len(module) > 1:
        raise ValueError(
            "There is more than one module in the file, use only one module per file"
        )
    module_name = module[0]
    # Use 0 categories by default
    num_cat = 0
    # Last ots year is the baseyear
    baseyear = int(years_ots[-1])
    # Extract database as dm dictionary one country at the time
    i = 0
    if countries == "all":
        countries = set(df_db["geoscale"])
    if isinstance(countries, str):
        countries = [countries]
    for country in countries:
        df_db_country = df_db.loc[df_db["geoscale"] == country].copy()
        dict_ots_country, dict_fts = database_to_dm(
            df_db_country, lever_name, num_cat, baseyear, years_ots, level="all"
        )
        # Keep only ots years as dm
        dm_country = dict_ots_country[lever_name]
        # Do linear fitting
        linear_fitting(dm_country, years_ots)
        if i == 0:
            dm = dm_country
        else:
            dm.append(dm_country, dim="Country")
        i = i + 1
    # From dm to database format
    df_db_ots = dm_to_database(dm, lever=lever_name, module=module_name, level=0)
    # merge the linear fitted version in the new
    df_merged = update_database_from_db(db_old=df_db, db_new=df_db_ots)

    return df_merged


def mean_fts_level(dm_ots_lever, years_mean, years_fts, max_value=None, min_value=None):
    # Build an fts-years DataMatrix that holds the mean of years_mean (non-finite
    # values ignored), optionally capped at max_value and floored at min_value.
    # Used instead of a linear trend where the trend runs away (noisy ots, data
    # vintage breaks such as FBSH/FBS in 2010).
    dm_mean = dm_ots_lever.filter({"Years": years_mean}, inplace=False)
    years_axis = dm_mean.dim_labels.index("Years")
    array = np.where(np.isfinite(dm_mean.array), dm_mean.array, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN
        array = np.nanmean(array, axis=years_axis, keepdims=True)
    if max_value is not None:
        array = np.minimum(array, max_value)
    if min_value is not None:
        array = np.maximum(array, min_value)
    array = np.repeat(array, len(years_fts), axis=years_axis)
    dm_first = dm_ots_lever.filter({"Years": [years_mean[0]]}, inplace=False)
    return DataMatrix.based_on(array, dm_first, change={"Years": years_fts})


def linear_forecast_BAU(
    dm_ots, start_t, years_ots, years_fts, min_tb=None, max_tb=None
):
    # Business as usual linear forecast for fts years based on ots dm
    # Return a datamatrix for years_fts
    # Linear extrapolation performed on data from start_t onwards
    years_ots_keep = [y for y in years_ots if y > start_t]
    years_to_keep = years_ots_keep + years_fts
    dm_fts_BAU = dm_ots.filter({"Years": years_ots_keep}, inplace=False)
    linear_fitting(dm_fts_BAU, years_to_keep, min_tb=min_tb, max_tb=max_tb)
    dm_fts_BAU.filter({"Years": years_fts}, inplace=True)
    return dm_fts_BAU


def linear_forecast_BAU_w_noise(dm_ots, start_t, years_ots, years_fts):
    # Linear trend + noise
    if "Categories1" in dm_ots.dim_labels:
        raise ValueError(
            "The datamatrix contains a Categories1 dimension. This should be removed. Use flatten()"
        )

    years_ots_keep = [y for y in years_ots if y > start_t]
    dm_ots_keep = dm_ots.filter({"Years": years_ots_keep}, inplace=False)

    idx = dm_ots_keep.idx
    years = np.array(years_ots_keep)
    future_years = np.array(years_fts)
    n_countries = len(dm_ots_keep.col_labels["Country"])
    n_vars = len(dm_ots_keep.col_labels["Variables"])

    # Initialise dm_fts_noise with nan
    array_nan = np.nan * np.ones((n_countries, len(future_years), n_vars))
    dm_fts_noise = DataMatrix.based_on(
        array_nan,
        format=dm_ots_keep,
        change={"Years": years_fts},
        units=dm_ots_keep.units,
    )

    for var in dm_ots_keep.col_labels["Variables"]:
        values = dm_ots_keep.array[:, :, idx[var]]
        # Step 1: Fit a linear model for each country
        # Use polyfit for each country (axis=1 means fitting over the years)
        coefficients = np.polyfit(years, values.T, 1)  # Transpose to fit over axis 1
        slopes = coefficients[0]  # Slopes for each country
        intercepts = coefficients[1]  # Intercepts for each country

        # Step 2: Estimate noise (residuals) and standard deviation of noise
        predicted_values = slopes[:, np.newaxis] * years + intercepts[:, np.newaxis]
        residuals = values - predicted_values
        noise_std = np.std(residuals, axis=1)  # Std of residuals for each country

        # Step 3: Forecast future values
        future_trend = slopes[:, np.newaxis] * future_years + intercepts[:, np.newaxis]
        simulated_noise = np.random.normal(
            0, noise_std[:, np.newaxis], size=(n_countries, len(future_years))
        )
        future_values_with_noise = future_trend + simulated_noise
        dm_fts_noise.array[:, :, idx[var]] = future_values_with_noise

    return dm_fts_noise


def moving_average(arr, window_size, axis):
    # Apply moving average along the specified axis
    smoothed_data = np.apply_along_axis(
        lambda x: np.convolve(x, np.ones(window_size) / window_size, mode="valid"),
        axis=axis,
        arr=arr,
    )
    return smoothed_data


def create_years_list(start_year, end_year, step, astype=int):
    num_yrs = int((end_year - start_year) / step + 1)
    years_list = list(
        np.linspace(start=start_year, stop=end_year, num=num_yrs)
        .astype(int)
        .astype(astype)
    )
    return years_list


def eurostat_iso2_dict():
    # Eurostat iso2: country name
    dict_iso2 = {
        "AT": "Austria",
        "BE": "Belgium",
        "BG": "Bulgaria",
        "HR": "Croatia",
        "CY": "Cyprus",
        "CZ": "Czech Republic",
        "DK": "Denmark",
        "EE": "Estonia",
        "FI": "Finland",
        "FR": "France",
        "DE": "Germany",
        "EL": "Greece",
        "HU": "Hungary",
        "IE": "Ireland",
        "IT": "Italy",
        "LV": "Latvia",
        "LT": "Lithuania",
        "LU": "Luxembourg",
        "MT": "Malta",
        "NL": "Netherlands",
        "PL": "Poland",
        "PT": "Portugal",
        "RO": "Romania",
        "SK": "Slovakia",
        "SI": "Slovenia",
        "ES": "Spain",
        "SE": "Sweden",
        "CH": "Switzerland",
        "UK": "United Kingdom",
        "EU27_2020": "EU27",
    }
    return dict_iso2


def jrc_iso2_dict():
    # Eurostat iso2: country name
    dict_iso2 = {
        "AT": "Austria",
        "BE": "Belgium",
        "BG": "Bulgaria",
        "HR": "Croatia",
        "CY": "Cyprus",
        "CZ": "Czech Republic",
        "DK": "Denmark",
        "EE": "Estonia",
        "FI": "Finland",
        "FR": "France",
        "DE": "Germany",
        "EL": "Greece",
        "HU": "Hungary",
        "IE": "Ireland",
        "IT": "Italy",
        "LV": "Latvia",
        "LT": "Lithuania",
        "LU": "Luxembourg",
        "MT": "Malta",
        "NL": "Netherlands",
        "PL": "Poland",
        "PT": "Portugal",
        "RO": "Romania",
        "SK": "Slovakia",
        "SI": "Slovenia",
        "ES": "Spain",
        "SE": "Sweden",
        "EU27": "EU27",
    }
    return dict_iso2


def my_pickle_dump(
    DM_new,
    local_pickle_file,
    refactoring_change=False,
    backup_folder_path="transition_compass_model/_database/data/backup/",
):
    # if there is no pickle, just save DM_new
    if not os.path.exists(local_pickle_file):
        with open(local_pickle_file, "wb") as handle:
            pickle.dump(DM_new, handle, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        # Update local_pickle_file with DataMatrix
        def update_data(dm_old, dm_new):
            if "Country" in dm_old.dim_labels:
                matching_countries = set(dm_new.col_labels["Country"]).intersection(
                    set(dm_old.col_labels["Country"])
                )
                dm_old.drop(col_label=list(matching_countries), dim="Country")
                # Add dm_new
                dm_old.append(dm_new, dim="Country")
                dm_old.sort("Country")
            else:
                dm_old = dm_new.copy()
            return dm_old.copy()

        def update_DM(DM_old, DM_new):
            for key in DM_new.keys():
                if key in DM_old.keys():
                    if isinstance(DM_new[key], dict):
                        update_DM(DM_old[key], DM_new[key])
                    else:
                        DM_old[key] = update_data(DM_old[key], DM_new[key])
                else:
                    print("Warning: key " + key + " not in old DM, adding it")
                    DM_old[key] = DM_new[key]
            return

        if not refactoring_change:
            # Load existing DM in pickle
            with open(local_pickle_file, "rb") as handle:
                DM = pickle.load(handle)
            if isinstance(DM_new, dict):
                update_DM(DM, DM_new)
            else:  # if it is actually a dm
                DM = update_data(DM, DM_new)

            with open(local_pickle_file, "wb") as handle:
                pickle.dump(DM, handle, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            # Load existing DM in pickle
            with open(local_pickle_file, "rb") as handle:
                DM = pickle.load(handle)
            # save the old file in backup folder
            backup_file_path = os.path.join(
                backup_folder_path, local_pickle_file.split("/")[-1]
            )
            # save the new file in place of the old file
            with open(local_pickle_file, "wb") as handle:
                pickle.dump(DM_new, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return


def write_interface_pickles(interface, from_sector):
    # Called at the end of each sector, before downstream sectors mutate the links
    folder = os.path.join(os.path.dirname(__file__), "../../_database/data/interface")
    for (frm, to), DM in interface.link.items():
        if frm == from_sector:
            f = os.path.join(folder, f"{frm}_to_{to}.pickle")
            try:  # keep the regions not in this run
                my_pickle_dump(DM, f)
            except Exception as e:  # stale year axis, LFS pointer, ...
                print(f"Overwriting {os.path.basename(f)}, cannot merge: {e!s:.100}")
                with open(f, "wb") as handle:
                    pickle.dump(DM, handle, protocol=pickle.HIGHEST_PROTOCOL)


def check_country_in_dm(DM, country_list, file=None):
    for key in DM:
        if key != "constant":
            if isinstance(DM[key], dict):
                check_country_in_dm(DM[key], country_list, file)
            else:
                for country in country_list:
                    if country not in DM[key].col_labels["Country"]:
                        raise ValueError(
                            f"Country {country} not in module {file}, label {key}"
                        )
    return


def countries_in_pickles(country_list, file=None):
    def check_country_in_pickle(file):
        if ".pickle" in file:
            with open(join(mypath, file), "rb") as handle:
                DM_module = pickle.load(handle)
            check_country_in_dm(DM_module, country_list, file)

    current_file_directory = os.path.dirname(os.path.abspath(__file__))
    mypath = os.path.join(current_file_directory, "../../_database/data/datamatrix")
    files = [f for f in listdir(mypath) if isfile(join(mypath, f))]

    if file is None:
        for file in files:
            check_country_in_pickle(file)
    else:
        check_country_in_pickle(file)

    return


def sort_pickle(file_path):
    def sort_DM(DM):
        for key in DM.keys():
            if isinstance(DM[key], dict):
                sort_DM(DM[key])
            else:
                dm = DM[key]
                for dim in dm.dim_labels:
                    dm.sort(dim)
                DM[key] = dm
        return

    with open(file_path, "rb") as handle:
        DM = pickle.load(handle)

    sort_DM(DM)

    with open(file_path, "wb") as handle:
        pickle.dump(DM, handle, protocol=pickle.HIGHEST_PROTOCOL)

    return


def filter_DM(DM, dict_selection):
    # dict_selection can be for example : {'Years': years_ots} or {'Country': ['Switzerland']}
    for key in DM.keys():
        if isinstance(DM[key], dict):
            filter_DM(DM[key], dict_selection)
        else:
            dm = DM[key]
            for dim in dict_selection.keys():
                if dim in dm.dim_labels:
                    # Skip DMs that don't contain any of the requested values
                    # (e.g. CH-only FXA data when filtering to EU27)
                    if not any(v in dm.col_labels[dim] for v in dict_selection[dim]):
                        continue
                    dm.filter(dict_selection, inplace=True)
                    DM[key] = dm
    return


def add_dummy_country_to_DM(DM, new_country, ref_country):
    # Make sure the reference country is in the DM
    check_country_in_dm(DM, [ref_country])

    for key in DM.keys():
        if key != "constant":
            if isinstance(DM[key], dict):
                add_dummy_country_to_DM(DM[key], new_country, ref_country)
            else:
                dm = DM[key]
                if new_country not in dm.col_labels["Country"]:
                    dm_ref_country = dm.filter({"Country": [ref_country]})
                    dm_ref_country.rename_col(ref_country, new_country, "Country")
                    dm.append(dm_ref_country, dim="Country")
                    dm.sort("Country")

    return


def load_module_input_from_pickle(module):
    current_file_directory = os.path.dirname(os.path.abspath(__file__))
    pickle_path = "/../../_database/data/datamatrix/"
    f = os.path.join(current_file_directory + pickle_path, module + ".pickle")
    with open(f, "rb") as handle:
        DM_module = pickle.load(handle)

    return DM_module


def filter_country_and_load_data_from_pickles(country_list, modules_list):
    # Loads DM from pickles that correspond to the modules in modules_list
    # It keeps only the required countries from country_list
    if isinstance(modules_list, str):
        modules_list = [modules_list]

    DM_input = dict()
    for module in modules_list:
        DM_input[module] = load_module_input_from_pickle(module)
        # Only filter by country if the module has country data
        try:
            filter_DM(DM_input[module], {"Country": country_list})
        except ValueError:
            # If filtering returns empty datamatrix, module doesn't have country dimension
            # or doesn't have data for the specified countries - skip filtering
            pass

    return DM_input


def return_lever_data(lever_name, DM_input, DM_out=None):
    lever_name = lever_name.replace("lever_", "")
    if DM_out is None:
        DM_out = dict()

    if "ots" in DM_out and "fts" in DM_out:
        return DM_out

    for key in DM_input.keys():
        if key == lever_name:
            if isinstance(DM_input[key], dict) and 1 in DM_input[key].keys():
                DM_out["fts"] = DM_input[key]
            elif "ots" not in DM_out:
                DM_out["ots"] = DM_input[key]
            else:
                DM_out["fts"] = DM_input[key]
        # If you still have a dictionary to explore and it is not an fts
        elif isinstance(DM_input[key], dict) and key != "fxa":
            DM_out = return_lever_data(lever_name, DM_input[key], DM_out)
        if "ots" in DM_out and "fts" in DM_out:
            break

    return DM_out


def load_pop(country_list, years_list, lev=1):
    this_dir = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(
        this_dir, "../../_database/data/datamatrix/lifestyles.pickle"
    )
    # population
    with open(filepath, "rb") as handle:
        DM_lfs = pickle.load(handle)
    dm_pop = DM_lfs["ots"]["pop"]["lfs_population_"].copy()
    dm_pop.append(DM_lfs["fts"]["pop"]["lfs_population_"][lev], "Years")
    dm_pop = dm_pop.filter({"Country": country_list})
    dm_pop.sort("Years")
    dm_pop.filter({"Years": years_list}, inplace=True)

    return dm_pop


def dm_add_missing_variables(dm, dict_all, fill_nans=False):
    # dict_all is like {'Years': all_years, 'Country': all_countries}
    for dim, full_list in dict_all.items():
        missing_list = list(set(full_list) - set(dm.col_labels[dim]))
        if len(missing_list) > 0:
            dm.add(np.nan, dim=dim, col_label=missing_list, dummy=True)
        dm.sort(dim)
        if fill_nans:
            dm.fill_nans(dim)

    return


def _resolve_bfe_exturl(url):
    """Turn an old BFE wrapper link into the direct pubdb download link.

    BFE pages used to link files as
    https://www.bfe.admin.ch/.../<page>.exturl.html/<base64>.html, where the base64
    part (with a "/" inserted in it) encodes the real
    https://pubdb.bfe.admin.ch/.../publication/download/<id> address. These wrapper
    links now return 404, the direct pubdb links still work. Other URLs are returned
    unchanged.
    """
    if "exturl.html/" not in url:
        return url
    encoded = url.split("exturl.html/", 1)[1]
    encoded = encoded.split("&", 1)[0].removesuffix(".html")
    encoded = encoded.replace("%3D", "=").replace("%3d", "=").replace("/", "")
    encoded += "=" * (-len(encoded) % 4)
    return base64.b64decode(encoded).decode()


def save_url_to_file(file_url, local_filename):
    """Download file_url to local_filename, unless local_filename already exists.

    Raises RuntimeError if the download fails (bad status, or an HTML error page
    instead of a file), so the problem shows up here and not later when the file is
    read. The file is written to "<local_filename>.part" first and renamed when
    complete, so an interrupted download is never mistaken for a finished one.
    """
    if os.path.exists(local_filename):
        print(
            f"File {local_filename} already exists. If you want to download again delete the file"
        )
        return

    url = _resolve_bfe_exturl(file_url)
    response = requests.get(url, stream=True, timeout=120)
    content_type = response.headers.get("Content-Type", "")
    if response.status_code != 200 or content_type.startswith("text/html"):
        raise RuntimeError(
            f"Could not download {url} (HTTP {response.status_code}, "
            f"Content-Type {content_type!r}) to {local_filename}. "
            "The link may have moved: find the new one on the source website."
        )

    os.makedirs(os.path.dirname(os.path.abspath(local_filename)), exist_ok=True)
    tmp_filename = local_filename + ".part"
    try:
        with open(tmp_filename, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        os.replace(tmp_filename, local_filename)
    finally:
        if os.path.exists(tmp_filename):
            os.remove(tmp_filename)
    print(f"File downloaded successfully as {local_filename}")


def translate_text(text):
    # Initialize the Deepl Translator
    deepl_api_key = "9ecffb3f-5386-4254-a099-8bfc47167661:fx"
    translator = deepl.Translator(deepl_api_key)
    if isinstance(text, str):
        translation = translator.translate_text(text, target_lang="EN-GB")
        out = translation.text
    else:
        out = text
    return out


def df_excel_to_dm(
    df, names_dict, var_name, unit, num_cat, keep_first=False, country="Switzerland"
):
    # df from excel to dm
    # Remove nans and empty columns/rows
    if np.nan in df.columns:
        df.drop(columns=np.nan, inplace=True)
    # Change headers
    df.rename(columns={df.columns[0]: "Variables"}, inplace=True)
    df.set_index("Variables", inplace=True)
    df.dropna(axis=0, how="all", inplace=True)
    df.dropna(axis=1, how="all", inplace=True)
    # Filter rows that contain at least one number (integer or float)
    df = df[df.apply(lambda row: row.map(pd.api.types.is_number), axis=1).any(axis=1)]
    df_clean = df.loc[
        :, df.apply(lambda col: col.map(pd.api.types.is_number)).any(axis=0)
    ].copy()
    # Extract only the data we are interested in:
    df_filter = df_clean.loc[names_dict.keys()].copy()
    df_filter = df_filter.apply(lambda col: pd.to_numeric(col, errors="coerce"))
    # df_filter = df_filter.applymap(lambda x: pd.to_numeric(x, errors='coerce'))
    df_filter.reset_index(inplace=True)
    # Keep only first 10 characters
    df_filter["Variables"] = df_filter["Variables"].replace(names_dict)
    if keep_first:
        df_filter = df_filter.drop_duplicates(subset=["Variables"], keep="first")
    df_filter = df_filter.groupby(["Variables"]).sum()
    df_filter.reset_index(inplace=True)

    # Pivot the dataframe
    df_filter["Country"] = country
    df_T = pd.melt(
        df_filter,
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
    df_pivot = df_pivot.add_suffix("[" + unit + "]")
    df_pivot = df_pivot.add_prefix(var_name + "_")
    df_pivot.reset_index(inplace=True)

    # Drop non numeric values in Years col
    df_pivot["Years"] = pd.to_numeric(df_pivot["Years"], errors="coerce")
    df_pivot = df_pivot.dropna(subset=["Years"])

    dm = DataMatrix.create_from_df(df_pivot, num_cat=num_cat)
    return dm


def extrapolate_missing_years_based_on_per_capita(dm, dm_pop, years_ots, var_name):
    assert dm_pop.col_labels["Country"] == dm.col_labels["Country"]
    dm_add_missing_variables(dm, {"Years": years_ots}, fill_nans=False)
    a = dm[:, :, var_name, ...]
    # Reshape pop array
    b = dm_pop[:, :, "lfs_population_total"]
    ndim_diff = a.ndim - b.ndim
    if ndim_diff > 0:
        b = b.reshape(b.shape + (1,) * ndim_diff)
    arr = a / b
    dm.add(arr, dim="Variables", col_label=var_name + "_cap", unit="unit/cap")
    linear_fitting(dm, years_ots)
    dm[:, :, var_name, :] = dm[:, :, var_name + "_cap", ...] * b
    dm.drop(dim="Variables", col_label=var_name + "_cap")

    return dm


def rename_cantons(dm):
    """Rename BFS canton labels in dm's Country dimension to English names (in place).

    The label sets are defined in _database/pre_processing/constants.py.
    """
    # Imported here so the runtime model does not depend on pre_processing at import
    from transition_compass_model._database.pre_processing.constants import (
        CANTONS_LABEL_VARIANTS,
        CANTONS_RENAME_TARGET,
    )

    dm.sort("Country")
    dm.rename_col_regex(" /.*", "", dim="Country")
    dm.rename_col_regex("-", " ", dim="Country")
    # Detect which label set is used from the first canton (Aargau)
    variant = "short"
    for key in ("canton_fr", "canton_de"):
        if CANTONS_LABEL_VARIANTS[key][0] in dm.col_labels["Country"]:
            variant = key
    dm.rename_col(CANTONS_LABEL_VARIANTS[variant], CANTONS_RENAME_TARGET, dim="Country")

    return


def init_years_lever():
    # function that can be used when running the module as standalone to initialise years and levers
    years_setting = [1990, 2025, 2030, 2050, 5]
    current_file_directory = os.path.dirname(os.path.abspath(__file__))
    f = open(os.path.join(current_file_directory, "../../config/lever_position.json"))
    lever_setting = json.load(f)[0]
    return years_setting, lever_setting


def compute_diff(dm_og, new_col, old_col):
    dm = dm_og.copy()
    dm.array = np.nan_to_num(dm.array)
    dm.operation(new_col, "-", old_col, out_col="diff_out_col")
    dm.operation("diff_out_col", "/", old_col, out_col="diff_out_perc")
    dm.array = np.nan_to_num(dm.array)
    dm2 = dm.filter({"Variables": ["diff_out_perc"]})
    arr = dm2.array

    print((arr > 0.01).any())
    if (arr > 0.01).any():
        max_val = np.nanmax(arr)
        max_pos = np.unravel_index(np.nanargmax(arr), arr.shape)
        print("Max value:", max_val)
        for dim, pos in zip(dm2.dim_labels, max_pos):
            print(f"{dim}: {dm2.col_labels[dim][pos]}")
    dm.flattest().datamatrix_plot()
    return dm


def compare_dm(dm_new: DataMatrix, dm_old: DataMatrix):
    """Compare 2 datamatrix with identical columns to get the differences between there values.
    Created for comparing data from the old api with the new one

    Args:
        dm_new (DataMatrix): dm from new api
        dm_old (DataMatrix): dm from old api

    Returns:
        DataMatrix: the two dm merged with new variables corresponding to absolute diff and the relative one
    """

    new_variable = dm_new.col_labels["Variables"][0]
    old_variable = dm_old.col_labels["Variables"][0]
    if new_variable == old_variable:
        dm_old.rename_col(old_variable, old_variable + "_old", "Variables")
        old_variable = old_variable + "_old"
    # Efficiency for BEV

    dm_new.append(dm_old, dim="Variables")
    return compute_diff(dm_new, new_variable, old_variable)


def get_common_values_between_2_list(list_a: list, list_b: list):
    return list(set(list_a) & set(list_b))


def check_filtering_size(filtering, max_size_allowed=5000):
    """check that the number of combinations is not too big to download at once for the api"""
    len_filtering = [len(filtering[dim]) for dim in filtering.keys()]
    len_filtering = math.prod(len_filtering)
    assert len_filtering <= max_size_allowed, (
        f"Too many combinations to download at once: {len_filtering}. Please reduce the filtering."
    )

import json
import os

import pandas as pd

from transition_compass_model._database.pre_processing.constants import CANTONS_NAME
from transition_compass_model.model.common.auxiliary_functions import (
    save_url_to_file,
)

API_URL_TEMPLATE = "https://www.codepostal.ch/api/v1/cantons/{canton}.json"
SPECIAL_API_URL = "https://www.codepostal.ch/api/v1/special-postal-codes.json"
DATA_DIR = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data", "Postal_codes"
    )
)
ENERGYSOURCECATALOGUE = pd.read_csv(
    "../data/District_heating/EnergySourceCatalogue.csv"
)


def download_canton_postal_codes(canton: str = "ZH") -> dict:
    """Download the raw codepostal.ch answer for a canton, once.

    Args:
        canton (str): Canton acronym, e.g. "ZH" or "VD". Defaults to "ZH".

    Returns:
        dict: the parsed JSON answer, with the postal codes in "postalCodes".
    """

    file_path = os.path.join(DATA_DIR, f"codepostal_{canton}.json")

    save_url_to_file(API_URL_TEMPLATE.format(canton=canton), file_path)
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    df = pd.DataFrame(data["postalCodes"])
    if "cantonCode" in df and not df["cantonCode"].eq(canton).all():
        raise RuntimeError(
            f"The API answer in {file_path} contains postal codes outside of {canton}. "
            "Delete the file and download it again."
        )
    return data


def get_npa_list(canton: str = "ZH") -> list[str]:
    """List of the NPA (postal codes) of a canton, sorted and without duplicates.

    Args:
        canton (str): Canton acronym, e.g. "ZH". Defaults to "ZH".

    Returns:
        list[str]: postal codes as 4-digit strings, e.g. ["8001", "8002", ...].
    """

    df = pd.DataFrame(download_canton_postal_codes(canton)["postalCodes"])
    df["code"] = df["code"].astype(str)
    df.sort_values("code").reset_index(drop=True)

    return sorted(set(df["code"]))


def get_all_cantons_npa():
    dic_canton = {}
    file_path = "../data/postal-codes.json"
    try:
        # Use the json with the list of npa per cantons if it exist, otherwise create it
        with open(file_path, "r", encoding="utf-8") as file:
            dic_canton = json.load(file)
    except FileNotFoundError:
        list_cantons = list(CANTONS_NAME["accronym_to_name"].keys())
        list_cantons.remove("CH")
        for canton in list_cantons:
            dic_canton[canton] = get_npa_list(canton)
        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(dic_canton, file, indent=4)
    return dic_canton


def add_special_postal_codes():
    """Add the special postal codes (PO box, company, internal) to the canton mapping.

    get_npa_list only lists the codes of the cantons endpoint, which misses the PO box
    codes used by some district heating networks (e.g. 4002 Basel, 1211 Geneve, 9001
    St.Gallen). This downloads https://www.codepostal.ch/api/v1/special-postal-codes.json
    once and adds its codes to ../data/postal-codes.json, so that the ZIP to canton
    mapping of the district heating data can find them.

    Returns:
        dict: the updated canton acronym -> list of postal codes mapping.
    """

    file_path = "../data/postal-codes.json"

    dic_canton = get_all_cantons_npa()

    special_file_path = os.path.join(DATA_DIR, "special-postal-codes.json")
    save_url_to_file(SPECIAL_API_URL, special_file_path)
    with open(special_file_path, "r", encoding="utf-8") as file:
        special_data = json.load(file)

    for item in special_data["items"]:
        canton = item["cantonCode"]
        # The answer also contains postal codes abroad (DE, FL, IT), keep the cantons only
        if canton not in dic_canton:
            continue
        code = str(item["code"])
        if code not in dic_canton[canton]:
            dic_canton[canton].append(code)

    for canton, zip_codes in dic_canton.items():
        dic_canton[canton] = sorted(zip_codes)

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(dic_canton, file, indent=4)

    return dic_canton


def get_heating_ressource_name(i):
    return ENERGYSOURCECATALOGUE.loc[
        ENERGYSOURCECATALOGUE["Catalogue_id"] == i, "EnergySource__en"
    ].item()


def extract_district_heating_mix():
    """Read heating district data dowloaded from https://opendata.swiss/en/dataset/thermische-netze-nahwarme-fernwarme-fernkalte  as a csv and extract the district heating mix."""
    df = pd.read_csv("../data/District_heating/ch.bfe.thermische-netze.csv")

    dic_canton = get_all_cantons_npa()
    zip_to_canton = {
        zip_code: canton
        for canton, zip_codes in dic_canton.items()
        for zip_code in zip_codes
    }

    df = df[
        ~df["Power"].isna()
    ]  # remove data when there is no power (17 % data missing)

    # typos individually corrected
    zip_typos = {
        "5754": "5724",  # Dürrenäsch (AG) is 5724
        "2874": "2364",  # St-Brais (JU) is 2364
        "8043": "8055",  # Zürich Wiedikon (operator address Schweighofstrasse 193) is 8055
        "3092": "3052",  # Zollikofen (BE) is 3052
        "60003": "6003",  # Luzern (LU) is 6003
        "6220": "8342",  # Wernetshausen (ZH) is 8342
    }
    df["Zip"] = df["Zip"].astype(str).replace(zip_typos)

    # Map each ZIP code to its canton
    df["Canton"] = df["Zip"].astype(str).map(zip_to_canton)

    # Remove the networks whose canton could not be found (foreign or post-box-only ZIP codes)
    df = df.dropna(subset=["Canton", "EnergySource1"])

    # Total power of the district heating networks of each canton, per heating category
    power_per_category = df.pivot_table(
        index="Canton",
        columns="EnergySource1",
        values="Power",
        aggfunc="sum",
        fill_value=0.0,
    )
    power_per_category.columns = power_per_category.columns.astype(int)

    # GEt the proportion of category  of heating (between 1 and 18) for each canton, weighted by the power of the heating district
    mix = power_per_category.div(power_per_category.sum(axis=1), axis=0)

    mix.rename(columns=lambda i: get_heating_ressource_name(i), inplace=True)

    return mix.sort_index()


if __name__ == "__main__":
    add_special_postal_codes()
    print(extract_district_heating_mix().round(4).to_string())

################################
####    EMISSION FACTORS   #####
################################
import numpy as np

from transition_compass_model.model.common.constant_data_matrix_class import (
    ConstantDataMatrix,
)


def create_emissions_factors_cdm(emis, mapping_cat):
    col_labels = dict()
    col_labels["Variables"] = ["cp_tra_emission-factor"]
    col_labels["Categories1"] = ["CH4", "CO2", "N2O"]
    col_labels["Categories2"] = list(mapping_cat.keys())
    arr = np.ones(
        (
            len(col_labels["Variables"]),
            len(col_labels["Categories1"]),
            len(col_labels["Categories2"]),
        )
    )
    for g, ghg in enumerate(col_labels["Categories1"]):
        for f, fuel in enumerate(col_labels["Categories2"]):
            simple_fuel_name = mapping_cat[fuel]
            arr[0, g, f] = emis[ghg][simple_fuel_name]
    cdm_emissions = ConstantDataMatrix(
        col_labels, units={"cp_tra_emission-factor": "g/MJ"}
    )  # kg/TJ -> Mt/TWh
    # (Mt/TWh -> 10^6 tonnes / 10^9 kWh -> 10^9 kg / 10^9 kWh -> kg / kWh -> kg / (3.6e-6 TJ) -> 1/(3.6e-6) kg/TJ)
    # Turn kg/TJ to kg/(1e6 x MJ) = 1e3 g / 1e6 MJ -> kg/TJ = 1e-3 g/MJ
    cdm_emissions.array = arr * 1e-3
    return cdm_emissions


def run():
    # SECTION Emission factors - constants
    # region Literature on emissions factors
    # CO2 for diesel, gasoline, gas and marinefueloil: Swiss GHG inventory values from
    # FOEN (BAFU), Faktenblatt "CO2-Emissionsfaktoren des Treibhausgasinventars der
    # Schweiz", January 2026
    # https://www.bafu.admin.ch/dam/de/sd-web/NlGIhzJ8OW0t/CO2_Emissionsfaktoren_THG_Inventar.pdf
    #   Table 1: Benzin 73.8, Diesel 73.3, Schweröl 77.0 t CO2/TJ (used from 2013 on)
    #   Table 2: Erdgas 55.9 t CO2/TJ (2025 value; it varies 55.9-56.5 since 2013)
    # The FOEN sheet gives CO2 only. CH4 and N2O, and all aviation factors (kerosene,
    # SAF, H2), still come from IPCC 2006 as below.
    # Source cited in EUCalc doc
    # CO2 emissions from table 3.2.1 "Road transport default CO2 emission factors and uncertainty ranges"
    # CH4 and N2O emissions from table 3.2.2 "Road transport N2O and CH4 default emission factors and uncertainty ranges"
    # [IPCC] International Panel on Climate Change (2006). IPCC Guidelines for National Greenhouse Gas Inventories
    # - Volume 2: Energy - Mobile Combustion
    # For marinefueloil we consider the emission of the residual fuel oil (aka heavy fuel oil) in table 3.5.2 (CO2) 3.5.3 (CH4, N2O)
    # For kerosene (aviation) we use Table 3.6.4 (CO2) and 3.6.5 (CH4, N2O)
    # https://www.ipcc-nggip.iges.or.jp/public/2006gl/pdf/2_Volume2/V2_3_Ch3_Mobile_Combustion.pdf
    # Similar values can be found in the National Inventory Document of Switzerland 2024 (Table 3-13).
    # SAF and H2 (aviation only): the CO2 released by burning SAF was taken from the air,
    # so its net CO2 is ~0 (same convention as road biofuels). The values below are not
    # combustion CO2 but the non-CO2 effect of burning fuel at cruise altitude (contrails,
    # contrail cirrus, NOx, water vapour), expressed as CO2-equivalent and stored in the
    # CO2 row:
    #   SAF = 2/3 of kerosene CO2, close to the GWP100 non-CO2/CO2 ratio of ~0.7 for
    #         aviation (Lee et al. 2021), slightly lower because SAF emits less soot.
    #   H2  = 1/4 of SAF: no soot and lower NOx, residual contrail effect.
    # Fossil kerosene carries its combustion CO2 only (no non-CO2 term), so the benefit
    # of SAF and H2 over kerosene is understated. Do not apply SAF/H2 factors outside
    # aviation (e.g. road FCEV has no direct emissions).
    # endregion
    # Emission factors in kg/TJ
    emis = {
        "CO2": {
            "diesel": 73300,  # FOEN 2026, Diesel
            "gas": 55900,  # FOEN 2026, Erdgas (2025)
            "gasoline": 73800,  # FOEN 2026, Benzin
            "kerosene": 73.3 * 1000,
            "marinefueloil": 77000,  # FOEN 2026, Schweröl
            "SAF": 73.3 * (2 / 3) * 1000,
            # FIXME: H2 direct combustion CO2 = 0 (H2 + O2 → H2O, no CO2 produced).
            # Current value (kerosene × 2/3 × 0.25 = 12.2 g/MJ) has no sourced basis —
            # it approximates blue H2 upstream emissions but is not derived from literature.
            # Decision needed: direct combustion (→ 0) or lifecycle (→ sourced value per H2 pathway).
            # Note: in workflows.py both FCEV and H2-ICE are grouped into "hydrogen" fuel before
            # this factor is applied, so the fix must cover both vehicle types.
            "H2": 73.3 * (2 / 3) * 0.25 * 1000,
        },
        "CH4": {
            "diesel": 3.9,
            "gas": 92,
            "gasoline": 3.9,
            "kerosene": 0.5,
            "marinefueloil": 7,
            "SAF": 0,
            "H2": 0,
        },
        "N2O": {
            "diesel": 3.9,
            "gas": 3,
            "gasoline": 3.9,
            "kerosene": 2,
            "marinefueloil": 2,
            "SAF": 0,
            "H2": 0,
        },
    }
    mapping_cat = {
        "ICE-diesel": "diesel",
        "PHEV-diesel": "diesel",
        "ICE-gasoline": "gasoline",
        "PHEV-gasoline": "gasoline",
        "ICE-gas": "gas",
        "kerosene": "kerosene",
        "marinefueloil": "marinefueloil",
        "SAF": "SAF",
        "H2": "H2",
    }

    cdm_emissions_factors = create_emissions_factors_cdm(emis, mapping_cat)

    return cdm_emissions_factors


if __name__ == "__main__":
    run()

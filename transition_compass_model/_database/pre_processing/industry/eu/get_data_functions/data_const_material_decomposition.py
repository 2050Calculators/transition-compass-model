import os

import numpy as np
import pandas as pd


def get_material_decomposition_data():
    # Scope: NACE C manufacturing only.
    # Mining (NACE B) and construction (NACE F) are out of scope — the model tracks
    # manufactured materials (steel, cement, aluminium, etc.) not raw extraction or
    # civil works. Consequently:
    #   - Quarried aggregates (sand, gravel, crushed stone — NACE B08) are excluded
    #     from the CDM "other" bucket even when they appear in product bill-of-materials
    #     (e.g. concrete mix). Their quarrying energy is negligible relative to the
    #     manufacturing energy of co-products and does not belong in NACE C intensity.
    #   - PRODCOM codes B07/B08 are mapped to NaN in PRODCOM2024_PRODCOM2023_Table.csv.
    #   - JRC IDEES OIS energy includes FC_IND_MQ_E (mining, 44 TWh) and FC_IND_CON_E
    #     (construction, 119 TWh) on top of NACE C manufacturing. Subtracting them is
    #     physically correct but cannot be done without also restructuring the ceramics
    #     fold denominator in data_fxa_energy_demand.py to include CDM bricks (~26 Mt/yr
    #     from new buildings, NACE C23.3), which is a runtime quantity not available at
    #     preprocessing time. The current setup — B+F in numerator, asphalt kept in the
    #     PRODCOM OIS denominator (188.5 Mt) — gives model OIS energy 316 TWh ≈ 303 TWh
    #     target (Eurostat NSP 128 + JRC NMM ceramics 175) because the inflated denominator
    #     compensates for the large CDM brick production at runtime.
    # get data
    _here = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(
        _here, "../data/Literature/literature_review_material_composition.xlsx"
    )
    df = pd.read_excel(filepath)

    # name first 2 columns
    df.rename(
        columns={"Unnamed: 0": "material", "Unnamed: 1": "material-sub"}, inplace=True
    )

    # melt
    indexes = ["material", "material-sub"]
    df = pd.melt(df, id_vars=indexes, var_name="variable")

    # save materials lists
    material_sub_alu = ["cast-aluminium", "wrought-aluminium"]
    material_sub_steel = [
        "cast-iron",
        "iron",
        "steel",
        "galvanized-steel",
        "stainless-steel",
    ]
    material_sub_pla = [
        "plastics-ABS",
        "plastics-PP",
        "plastics-PA",
        "plastics-PBT",
        "plastics-PE",
        "plastics-PMMA",
        "plastics-POM",
        "plastics-EPMD",
        "plastics-EPS",
        "plastics-PS",
        "plastics-PU",
        "plastics-PUR",
        "plastics-PET",
        "plastics-PVC",
        "plastics-carbon-fiber-reinforced",
        "plastics-glass-fiber-reinforced",
        "plastics-mixture",
        "plastics-other",
    ]
    material_current = [
        "aluminium",
        "ammonia",
        "brick",
        "ceramic",
        "cobalt",
        "concrete-and-inert",
        "lead",
        "lithium",
        "magnesium",
        "manganese",
        "nickel",
        "plastics-total",
        "platinum",
        "copper",
        "glass",
        "lime",
        "paper",
        "iron_&_steel",
        "wood",
        "zinc",
        "HDPE",
        "latex",
        "paint",
        "resin",
        "rubber",
        "fibreglass-composites",
        "fluids-and-lubricants",
        "refrigerant-R-134a",
        "bitumen",
    ]
    material_current_correct_name = [
        "aluminium",
        "ammonia",
        "ois-modelled",
        "ois-modelled",
        "met",
        "cement",
        "met",
        "met",
        "met",
        "met",
        "met",
        "chem",
        "met",
        "copper",
        "glass",
        "lime",
        "paper",
        "steel",
        "timber",
        "met",
        "chem",
        "chem",
        "chem",
        "chem",
        "chem",
        "chem",
        "chem",
        "chem",
        "asphalt",
    ]

    def aggregate_materials(
        df, variable, material_current, material_current_correct_name
    ):
        # get df for one variable
        df_temp = df.loc[df["variable"] == variable, :]

        # drop na in value
        df_temp = df_temp.dropna(subset=["value"])

        # rename missing material with sub material and drop sub material
        df_temp.loc[df_temp["material"].isnull(), "material"] = df_temp.loc[
            df_temp["material"].isnull(), "material-sub"
        ]
        df_temp = df_temp.loc[:, ["material", "variable", "value"]]

        # aggregate sub materials if any
        df_temp.loc[df_temp["material"].isin(material_sub_pla), "material"] = (
            "plastics-total"
        )
        df_temp.loc[df_temp["material"].isin(material_sub_alu), "material"] = (
            "aluminium"
        )
        df_temp.loc[df_temp["material"].isin(material_sub_steel), "material"] = (
            "iron_&_steel"
        )
        df_temp = df_temp.groupby(["material", "variable"], as_index=False)[
            "value"
        ].agg(sum)

        # get df with materials of current model and change their names
        df_temp1 = df_temp.loc[df_temp["material"].isin(material_current), :]
        for i in range(0, len(material_current)):
            df_temp1.loc[df_temp1["material"] == material_current[i], "material"] = (
                material_current_correct_name[i]
            )
        df_temp1 = df_temp1.groupby(["material", "variable"], as_index=False)[
            "value"
        ].agg(sum)

        # get other materials, sum them and concat with others
        df_temp2 = df_temp.loc[~df_temp["material"].isin(material_current), :]
        df_temp2 = df_temp2.groupby(["variable"], as_index=False)["value"].agg(sum)
        df_temp2["material"] = "other"
        df_temp = pd.concat([df_temp1, df_temp2])

        # return
        return df_temp

    variabs = df["variable"].unique()
    DF = {}
    for v in variabs:
        DF[v] = aggregate_materials(
            df,
            v,
            material_current=material_current,
            material_current_correct_name=material_current_correct_name,
        )
    df_agg = pd.concat(DF.values(), ignore_index=True)

    # check
    df_check = df_agg.groupby(["variable"], as_index=False)["value"].agg(sum)

    # fix cement
    # concrete-and-inert is 12% cement + 88% quarried aggregate (sand, gravel, crushed stone).
    # Cement fraction → "cement" (tracked with energy/emissions intensity).
    # Aggregate fraction → "nmm" (Non-metallic minerals — no production tech, mass/EOL tracking only).
    # Split coefficients: EC JRC "Best Available Techniques for the Manufacture of Large Volume
    # Inorganic Chemicals" (2007); typical structural concrete mix ~350 kg/m³ cement,
    # ~1850 kg/m³ aggregate, ~175 kg/m³ water → cement share ≈ 350/(350+1850) ≈ 0.12.
    df_temp = df_agg.copy()
    df_agg.loc[df_agg["material"] == "cement", "value"] = (
        df_temp.loc[df_temp["material"] == "cement", "value"] * 0.12
    )
    df_nmm_from_concrete = df_temp.loc[df_temp["material"] == "cement", :].copy()
    df_nmm_from_concrete["material"] = "nmm"
    df_nmm_from_concrete["value"] = df_nmm_from_concrete["value"] * 0.88
    df_agg = pd.concat([df_agg, df_nmm_from_concrete], ignore_index=True)

    # fix cement and asphalt for domapp: domestic appliances do not contain cement or asphalt, move to other
    domapp_vars = [
        "larger-appliances_fridge[kg/unit]",
        "larger-appliances_dishwasher[kg/unit]",
        "larger-appliances_washing-machine[kg/num]",
        "larger-appliances_freezer[kg/num]",
        "larger-appliances_dryer[kg/unit]",
    ]
    for v in domapp_vars:
        for mat in ["cement", "asphalt"]:
            mat_val = df_agg.loc[
                (df_agg["variable"] == v) & (df_agg["material"] == mat), "value"
            ]
            if not mat_val.empty:
                df_agg.loc[
                    (df_agg["variable"] == v) & (df_agg["material"] == "other"), "value"
                ] += mat_val.values[0]
                df_agg.loc[
                    (df_agg["variable"] == v) & (df_agg["material"] == mat), "value"
                ] = 0

    # fix lime
    # move some mass from other to lime
    df_agg.loc[df_agg["variable"] == "floor-area-new-residential[kg/m2]", :]
    df_agg.loc[
        (df_agg["variable"] == "floor-area-new-residential[kg/m2]")
        & (df_agg["material"] == "lime"),
        "value",
    ] = 10
    df_agg.loc[
        (df_agg["variable"] == "floor-area-new-residential[kg/m2]")
        & (df_agg["material"] == "other"),
        "value",
    ] = (
        df_agg.loc[
            (df_agg["variable"] == "floor-area-new-residential[kg/m2]")
            & (df_agg["material"] == "other"),
            "value",
        ]
        - 10
    )
    df_agg.loc[df_agg["variable"] == "floor-area-new-non-residential[kg/m2]", :]
    df_agg.loc[
        (df_agg["variable"] == "floor-area-new-non-residential[kg/m2]")
        & (df_agg["material"] == "lime"),
        "value",
    ] = 10
    df_agg.loc[
        (df_agg["variable"] == "floor-area-new-non-residential[kg/m2]")
        & (df_agg["material"] == "other"),
        "value",
    ] = (
        df_agg.loc[
            (df_agg["variable"] == "floor-area-new-non-residential[kg/m2]")
            & (df_agg["material"] == "other"),
            "value",
        ]
        - 10
    )

    # fix aluminium in buildings: missing from literature review (all entries are 0).
    # Aluminium: window frames, curtain walls, cladding, gutters, electrical cable.
    #
    # New construction intensities — EAA 2022 "Collection of Aluminium from Buildings in Europe",
    # Table 2 (building stock survey of EU residential and non-residential floor area):
    #   https://european-aluminium.eu/wp-content/uploads/2022/10/collection-of-aluminium-from-buildings-in-europe.pdf
    # Residential new: 8 kg/m² (window frames/glazing ~4, cladding/gutters ~2, electrical ~2).
    # Non-residential new: 20 kg/m² (higher curtain wall and structural sections share).
    # Added as extra mass — not taken from "other" — because the literature review totals
    # (1345 kg/m² res, 1326 kg/m² non-res) genuinely excluded aluminium components.
    #
    # Renovation intensities — derived from new construction baseline.
    # Renovation replaces the "skin" and "services" S-layers (windows, doors, cladding, HVAC
    # conduit) but NOT structural sections. Structural sections carry ~80-85% of a building's
    # aluminium content per m² of floor area; skin/service elements carry the remaining 15-20%.
    # EAA 2022 (ibid.) reports average EU building stock Al intensity of ~15-25 kg/m²;
    # skin/service share from element-level breakdown → 12-20% of total.
    # Residential: 12.5% × 8 kg/m² = 1.0 kg/m² = 0.001 t/m².
    # Non-residential: 20% × 20 kg/m² = 4.0 kg/m² = 0.004 t/m².
    for _var, _val in [
        ("floor-area-new-residential[kg/m2]", 8.0),  # kg; converted to t later
        ("floor-area-new-non-residential[kg/m2]", 20.0),  # kg; converted to t later
        ("floor-area-reno-residential[t/m2]", 0.001),  # 1.0 kg/m²; derived above
        ("floor-area-reno-non-residential[t/m2]", 0.004),  # 4.0 kg/m²; derived above
    ]:
        _mask = (df_agg["variable"] == _var) & (df_agg["material"] == "aluminium")
        if _mask.any():
            df_agg.loc[_mask, "value"] = _val
        else:
            df_agg = df_agg._append(
                {"variable": _var, "material": "aluminium", "value": _val},
                ignore_index=True,
            )

    # fix copper in buildings: missing from literature review (all entries are 0).
    # Copper is used in electrical wiring, plumbing pipes, HVAC systems and building
    # envelope components (gutters, downpipes, cladding).
    # Source: Bader et al. (2011) "Copper flows in buildings, infrastructure and mobiles:
    # a dynamic model and its application to Switzerland", Clean Technol. Environ. Policy
    # 13(1), 87-101. https://link.springer.com/article/10.1007/s10098-010-0278-4
    #
    # Derivation of EU per-m² values (two steps):
    #
    # Step 1 — Swiss new-construction intensity from Bader Table 1 (year 2000):
    #   - Swiss buildings copper stock: 79 kg/cap (InnerBuild 46 + OuterBuild 32 kg/cap)
    #   - Swiss buildings annual inflow: 2.5 kg/(cap·year)
    #   - Average building lifetime τ = 40 years (Bader Table 4)
    #   → Steady-state replacement flow ≈ 79/40 = 2.0 kg/(cap·year). The remaining
    #     ~0.5 kg/(cap·year) drives net stock growth (new construction).
    #   - Swiss residential floor area ~42 m²/cap; new construction ~1% stock/year
    #     → ~0.42 m²/(cap·year) new floor area.
    #   - Assuming ~50% of annual inflow attributable to new construction:
    #     1.25 kg/(cap·year) / 0.42 m²/(cap·year) ≈ 3 kg/m² Swiss new residential.
    #   - Non-residential uses ~2× more copper per m² (3-phase power distribution,
    #     denser HVAC, server rooms, telecom wiring) → 6 kg/m² Swiss new non-residential.
    #
    # Step 2 — Scale Swiss → EU27:
    #   Switzerland has significantly higher copper intensity than the EU average.
    #   From Bader Table 2 / Soulier et al. (2018, doi:10.1016/j.resconrec.2017.10.013):
    #   Swiss total copper stock ~222 kg/cap vs EU28 ~132 kg/cap in 2000 (ratio ~1.68).
    #   For buildings specifically: Swiss 79 kg/cap vs Stockholm 49 kg/cap (Sörme 2003,
    #   cited in Bader Table 2); EU average ~47 kg/cap → ratio CH/EU ≈ 1.68.
    #   Eastern European countries build with less copper (plastic plumbing, lower HVAC
    #   standards, lower building codes), pulling the EU average to ~60% of Swiss.
    #   → EU new residential: 3 × 0.6 = 1.8 → 1.5 kg/m² (rounded conservatively).
    #   → EU new non-residential: 6 × 0.6 = 3.6 → 3.5 kg/m².
    #   → Renovation: ~30% of new (partial rewiring/replumbing only):
    #     residential 0.5 kg/m² = 0.0005 t/m²; non-residential 1 kg/m² = 0.001 t/m².
    for _var, _val in [
        ("floor-area-new-residential[kg/m2]", 1.5),
        ("floor-area-new-non-residential[kg/m2]", 3.5),
        ("floor-area-reno-residential[t/m2]", 0.0005),
        ("floor-area-reno-non-residential[t/m2]", 0.001),
    ]:
        _mask = (df_agg["variable"] == _var) & (df_agg["material"] == "copper")
        if _mask.any():
            df_agg.loc[_mask, "value"] = _val
        else:
            df_agg = df_agg._append(
                {"variable": _var, "material": "copper", "value": _val},
                ignore_index=True,
            )

    # add glass renovation to buildings: window replacement is the most common EU energy
    # renovation activity. New-construction coefficients are kept from the literature review
    # (Heeren & Fishman stock-intensity DB gives 2.2/2.0 kg/m² but underrepresents curtain-wall
    # glazing in modern commercial buildings; the literature review values are retained until a
    # better new-construction source is identified).
    # Heeren & Fishman material intensity database (914 buildings, 136 EU entries with GFA):
    #   https://github.com/nheeren/material_intensity_db
    # EU glass stock medians: residential 2.2 kg/m², non-residential 2.0 kg/m².
    # Renovation intensity ≈ stock intensity (windows fully replaced in a renovation event).
    # Residential: 2.0 kg/m² = 0.002 t/m²;  Non-residential: 2.0 kg/m² = 0.002 t/m²
    for _var, _val in [
        ("floor-area-reno-residential[t/m2]", 0.002),
        ("floor-area-reno-non-residential[t/m2]", 0.002),
    ]:
        _mask = (df_agg["variable"] == _var) & (df_agg["material"] == "glass")
        if _mask.any():
            df_agg.loc[_mask, "value"] = _val
        else:
            df_agg = df_agg._append(
                {"variable": _var, "material": "glass", "value": _val},
                ignore_index=True,
            )

    # add ceramics renovation to nmm: bathroom/kitchen tile replacement is a common
    # non-energy renovation activity. Heeren & Fishman material intensity database:
    #   https://github.com/nheeren/material_intensity_db
    # EU ceramics stock medians (n=49 residential, n=18 non-residential, gross floor area):
    #   Residential: 1.7 kg/m²;  Non-residential: 2.0 kg/m²
    # Renovation intensity ≈ stock (tiles fully replaced in bathroom/kitchen renovation).
    # Residential: 1.5 kg/m² = 0.0015 t/m²;  Non-residential: 2.0 kg/m² = 0.002 t/m²
    # Ceramics map to nmm (Eurostat NACE C23 non-metallic minerals sector).
    for _var, _val in [
        ("floor-area-reno-residential[t/m2]", 0.0015),
        ("floor-area-reno-non-residential[t/m2]", 0.002),
    ]:
        _mask = (df_agg["variable"] == _var) & (df_agg["material"] == "nmm")
        if _mask.any():
            df_agg.loc[_mask, "value"] = _val
        else:
            df_agg = df_agg._append(
                {"variable": _var, "material": "nmm", "value": _val},
                ignore_index=True,
            )

    # fix HDVM_FCV: 671 kg carbon (H2 pressure vessel fibre) was entered as plain "carbon"
    # instead of "plastics-carbon-fiber-reinforced". In HDVH_FCV the equivalent mass is
    # correctly classified as CFRP (994 kg → chem). Reclassify to chem here.
    _v = "HDVM_FCV-Class-6-PnD-truck[kg/unit]"
    _mask_carbon = (df_agg["variable"] == _v) & (df_agg["material"] == "carbon")
    _mask_chem = (df_agg["variable"] == _v) & (df_agg["material"] == "chem")
    if _mask_carbon.any() and _mask_chem.any():
        df_agg.loc[_mask_chem, "value"] += df_agg.loc[_mask_carbon, "value"].values[0]
        df_agg.loc[_mask_carbon, "value"] = 0

    # map to products we have in the calc (by taking the mean across products)
    dict_map = {
        "LDV_ICE-gasoline[kg/num]": ["LDV_ICE-gasoline[kg/unit]"],
        "LDV_ICE-diesel[kg/num]": ["LDV_ICE-diesel[kg/unit]"],
        "LDV_PHEV-gasoline[kg/num]": ["LDV_HEV[kg/unit]"],
        "LDV_BEV[kg/num]": ["LDV_BEV[kg/unit]"],
        "LDV_FCEV[kg/num]": ["LDV_FCEV[kg/unit]"],
        "HDV_ICE-diesel[kg/num]": [
            "HDVH_ICE-Class-8-day-cab-truck[kg/unit]",
            "HDVH_ICE-Class-8-sleeper-cab-truck[kg/unit]",
            "HDVM_ICE-Class-6-PnD-truck[kg/unit]",
        ],
        "HDV_PHEV-diesel[kg/num]": [
            "HDVH_HEV-Class-8-day-cab-truck[kg/unit]",
            "HDVH_HEV-Class-8-sleeper-cab-truck[kg/unit]",
            "HDVM_HEV-Class-6-PnD-truck[kg/unit]",
        ],
        "HDV_BEV[kg/num]": [
            "HDVH_BEV-Class-8-day-cab-truck[kg/unit]",
            "HDVH_BEV-Class-8-sleeper-cab-truck[kg/unit]",
            "HDVM_EV-Class-6-PnD-truck[kg/unit]",
        ],
        "HDV_FCEV[kg/num]": [
            "HDVH_FCEV-Class-8-day-cab-truck[kg/unit]",
            "HDVH_FCV-Class-8-sleeper-cab-truck[kg/unit]",
            "HDVM_FCV-Class-6-PnD-truck[kg/unit]",
        ],
        "computer[kg/num]": ["electronics_PC[kg/unit]"],
        "dryer[kg/num]": ["larger-appliances_dryer[kg/unit]"],
        "tv[kg/num]": ["electronics_TV[kg/unit]"],
        "phone[kg/num]": ["electronics_phones[kg/unit]"],
        "fridge[kg/num]": ["larger-appliances_fridge[kg/unit]"],
        "dishwasher[kg/num]": ["larger-appliances_dishwasher[kg/unit]"],
        "wmachine[kg/num]": ["larger-appliances_washing-machine[kg/num]"],
        "freezer[kg/num]": ["larger-appliances_freezer[kg/num]"],
        "floor-area-new-residential[kg/m2]": ["floor-area-new-residential[kg/m2]"],
        "floor-area-new-non-residential[kg/m2]": [
            "floor-area-new-non-residential[kg/m2]"
        ],
        "floor-area-reno-residential[t/m2]": ["floor-area-reno-residential[t/m2]"],
        "floor-area-reno-non-residential[t/m2]": [],
        "new-dhg-pipe[t/km]": ["District heating pipes [t/km]"],
        "ships_ICE[t/num]": ["Ships [t/num]"],
        # "Trains [t/num]" in the literature review is a full freight consist (63.2 wagons).
        # industry_const_material_decomposition.py overrides this with a weighted average
        # of passenger and freight EU-configs based on CH OTS new-vehicle counts.
        "trains_CEV[t/num]": ["Trains [t/num]"],
        "planes_ICE[t/num]": ["Planes [t/num]"],
        "road[t/km]": ["Road [t/km]"],
        "rail[t/km]": ["Rail [t/km]"],
        "trolley-cables[t/km]": ["Trolley-cables [t/km]"],
        "fertilizer[t/t]": ["Fertilizer [t/t]"],
        "plastic-pack[t/t]": ["Plastic packaging [t/t]"],
        "paper-pack[t/t]": ["Paper packaging [t/t]"],
        "aluminium-pack[t/t]": ["Aluminium packaging [t/t]"],
        "glass-pack[t/t]": ["Glass packaging [t/t]"],
        "paper-print[t/t]": ["Paper printing and graphic [t/t]"],
        "paper-san[t/t]": ["Paper sanitary and household [t/t]"],
        "battery-lion-HDV_BEV[kg/num]": ["Battery Li-Ion-HDVL_EV[kg/unit]"],
        "battery-lion-HDV_PHEV[kg/num]": ["Battery Li-Ion-HDVL_PHEV[kg/unit]"],
        "battery-lion-LDV_BEV[kg/num]": ["Battery Li-Ion-LDV_EV[kg/unit]"],
        "battery-lion-LDV_PHEV[kg/num]": ["Battery Li-Ion-LDV_PHEV[kg/unit]"],
    }

    for key in dict_map.keys():
        df_agg.loc[df_agg["variable"].isin(dict_map[key]), "variable"] = key
    df_agg = df_agg.groupby(["variable", "material"], as_index=False)["value"].agg(
        np.mean
    )

    # # check
    # df_check = df_agg.groupby(["variable"], as_index=False)['value'].agg(sum)

    # fix units
    df_agg.loc[df_agg["variable"] == "floor-area-new-residential[kg/m2]", "value"] = (
        df_agg.loc[df_agg["variable"] == "floor-area-new-residential[kg/m2]", "value"]
        / 1000
    )
    df_agg.loc[
        df_agg["variable"] == "floor-area-new-non-residential[kg/m2]", "value"
    ] = (
        df_agg.loc[
            df_agg["variable"] == "floor-area-new-non-residential[kg/m2]", "value"
        ]
        / 1000
    )
    df_agg.loc[
        df_agg["variable"] == "floor-area-new-residential[kg/m2]", "variable"
    ] = "floor-area-new-residential[t/m2]"
    df_agg.loc[
        df_agg["variable"] == "floor-area-new-non-residential[kg/m2]", "variable"
    ] = "floor-area-new-non-residential[t/m2]"
    import re

    variabs = df_agg["variable"].unique()
    ls_temp = list(np.array(variabs)[[bool(re.search("kg", i)) for i in variabs]])
    ls_temp1 = [i.replace("kg", "t") for i in ls_temp]
    for i in range(0, len(ls_temp)):
        df_agg.loc[df_agg["variable"] == ls_temp[i], "value"] = (
            df_agg.loc[df_agg["variable"] == ls_temp[i], "value"] / 1000
        )
        df_agg.loc[df_agg["variable"] == ls_temp[i], "variable"] = ls_temp1[i]
    # df_agg["variable"].unique()

    # # check
    # df_check = df_agg.groupby(["variable"], as_index=False)['value'].agg(sum)

    # # fix units
    # import re
    # variables = np.array(df["variable"].unique())
    # variables = variables[[bool(re.search("kg/",v)) for v in variables]]
    # for v in variables:
    #     df_agg.loc[df["variable"] == v,"value"] = df_agg.loc[df["variable"] == v,"value"]/1000
    #     df_agg.loc[df["variable"] == v,"variable"] = v.replace("kg","t")

    return df_agg

import os
import pickle

import numpy as np
import plotly.io as pio

from transition_compass_model._database.pre_processing.update_baseyear import (
    update_module,
)
from transition_compass_model.model.common.auxiliary_functions import (
    create_years_list,
    linear_fitting,
    my_pickle_dump,
    sort_pickle,
)

pio.renderers.default = "browser"


def make_fts(DM, name, years_fts, based_on):
    """All 4 levels identical: freeze at based_on year (BAU)."""
    dm = DM["ots"][name].copy()
    dm = linear_fitting(dm, years_fts, based_on=based_on)
    DM["fts"][name] = {}
    for level in list(range(1, 4 + 1)):
        DM["fts"][name][level] = dm.filter({"Years": years_fts})
    return


def make_fts_leveled(DM, name, years_fts, targets_l4, targets_l2=None, country="EU27"):
    """
    Level 1 = freeze at 2023 (BAU).
    Level 4 = linear ramp from 2023 value to targets_l4 at 2050.

    If targets_l2 given (new framework: L2=actual policy, L4=DLS/tech limits):
        Level 2 = linear ramp to targets_l2 at 2050.
        Level 3 = midpoint of L2 and L4 at each FTS year.
    Else (old framework: levels evenly spaced):
        Levels 2/3 = 1/3 and 2/3 of the gap from L1 to L4.

    targets_l4/targets_l2: {cat1_label: value_at_2050}
    DM shape expected: (Country, Years, Variables, Categories1)
    """
    # Level 1: freeze at 2023
    dm_l1_full = DM["ots"][name].copy()
    dm_l1_full = linear_fitting(dm_l1_full, years_fts, based_on=[2023])
    dm_l1 = dm_l1_full.filter({"Years": years_fts})

    def _make_ramp(targets):
        dm_full = dm_l1_full.copy()
        _idx = dm_full.idx
        for yr in years_fts[:-1]:  # NaN 2025-2045 so fill_nans re-interpolates
            dm_full.array[_idx[country], _idx[yr], ...] = np.nan
        for cat, val in targets.items():
            dm_full.array[_idx[country], _idx[2050], :, _idx[cat]] = val
        dm_full.fill_nans("Years")
        return dm_full.filter({"Years": years_fts})

    dm_l4 = _make_ramp(targets_l4)

    if targets_l2 is not None:
        dm_l2 = _make_ramp(targets_l2)
        dm_l3 = dm_l2.copy()
        dm_l3.array = (dm_l2.array + dm_l4.array) / 2
    else:
        dm_l2 = dm_l1.copy()
        dm_l2.array = dm_l1.array + (dm_l4.array - dm_l1.array) / 3
        dm_l3 = dm_l1.copy()
        dm_l3.array = dm_l1.array + (dm_l4.array - dm_l1.array) * 2 / 3

    DM["fts"][name] = {1: dm_l1, 2: dm_l2, 3: dm_l3, 4: dm_l4}


def make_fts_eol_material_recovery(DM_industry, years_fts, country="EU27"):
    """
    Level 1 = freeze at 2023.
    Level 4 = linear ramp to ambitious recovery targets at 2050.
    Levels 2/3 = evenly interpolated (1/3 and 2/3 of L1→L4 gap).

    Vehicles L4 basis: Merkisz-Guranowska (2018) and Mao et al. (2022) literature review
    — Al=100%, chem=90%, Cu=100%, other=90%, steel=100% (see OTS preprocessing).
    All other products derived by material-wise analogy from vehicles OTS→L4
    improvements, with adjustments for product-specific material form.

    DM shape: (Country, Years, Variables=["waste-material-recovery"],
               Categories1=product_type, Categories2=material)
    """
    name = "eol-material-recovery"

    # Level 1: freeze at 2023
    dm_l1_full = DM_industry["ots"][name].copy()
    dm_l1_full = linear_fitting(dm_l1_full, years_fts, based_on=[2023])
    dm_l1 = dm_l1_full.filter({"Years": years_fts})

    # Level 4: set 2050 recovery targets per product × material
    dm_l4_full = dm_l1_full.copy()
    idx = dm_l4_full.idx
    for yr in years_fts[:-1]:
        dm_l4_full.array[idx[country], idx[yr], ...] = np.nan

    def _set(prod, mat, val):
        dm_l4_full.array[idx[country], idx[2050], :, idx[prod], idx[mat]] = val

    # vehicles: literature review (Merkisz-Guranowska 2018, Mao et al. 2022) — OTS 0.917/0.733/0.80/0.863/0.930
    _set("vehicles", "aluminium", 1.00)
    _set("vehicles", "chem", 0.90)
    _set("vehicles", "copper", 1.00)
    _set("vehicles", "other", 0.90)
    _set("vehicles", "steel", 1.00)

    # trains, planes, ships: same metals logic as vehicles; chem OTS=0.14 is structural
    # composites (CFRP/GRP), not soft plastics — ceiling ~0.25 even at L4; other OTS=0.06
    # similarly dominated by composites → 0.15; glass and steel same improvement as vehicles
    for p in ["trains", "planes", "ships"]:
        _set(p, "aluminium", 1.00)  # same as vehicles aluminium
        _set(p, "chem", 0.25)  # structural composites: much harder than car plastics
        _set(p, "glass", 1.00)  # glass OTS already 1.0 for these products
        _set(p, "other", 0.15)  # dominated by composites like chem
        _set(p, "steel", 1.00)  # same as vehicles steel

    # dishwasher, dryer, wmachine: metals already higher OTS than vehicles; chem OTS=0.511
    # is simpler polymer mix (PP housings, ABS) than car plastics → more recoverable → 0.80;
    # other OTS=0.44 similar argument → 0.75
    for p in ["dishwasher", "dryer", "wmachine"]:
        _set(p, "aluminium", 1.00)  # OTS=0.91, same ceiling as vehicles
        _set(
            p, "chem", 0.80
        )  # simpler plastics than vehicles → higher than vehicles 0.90? No,
        # but OTS gap is larger so we cap at 0.80 (less automotive-grade sorting infrastructure)
        _set(p, "copper", 1.00)  # OTS=0.95, same ceiling as vehicles
        _set(p, "other", 0.75)  # OTS=0.44, larger gap but simpler mix than vehicles
        _set(p, "steel", 1.00)  # OTS=0.94, same ceiling as vehicles

    # fridge, freezer: chem OTS=0.423 is foamed PU insulation (blowing agents trapped in foam)
    # — harder to recover than car plastics; cap at 0.70; metals same ceiling as vehicles
    for p in ["fridge", "freezer"]:
        _set(p, "aluminium", 1.00)  # OTS=0.90, same ceiling as vehicles
        _set(
            p, "chem", 0.70
        )  # PU foam harder than car plastics; lower cap than dishwasher
        _set(p, "copper", 1.00)  # OTS=0.90, same ceiling as vehicles

    # electronics: PCB-mixed materials harder to separate than vehicle components;
    # Al OTS=0.68 (lower than vehicles 0.917) → more room to improve but harder → 0.90;
    # Cu OTS=0.57 (PCB copper, hydromet routes improve it) → 0.85;
    # other OTS=0.38 (complex mix: rare earths, minor metals, plastics) → 0.65;
    # steel OTS=0.96 already near ceiling → 1.0
    _set("electronics", "aluminium", 0.90)
    _set("electronics", "copper", 0.85)
    _set("electronics", "other", 0.65)
    _set("electronics", "steel", 1.00)

    # battery-lion: EU Battery Regulation 2023/1542 mandates 90% Co/Cu/Ni recovery by 2031
    # and 70% Li; OTS already 0.917–0.941 → 1.0 is a modest further step consistent with
    # vehicles metals logic (same pyrometallurgy/hydrometallurgy routes)
    _set("battery-lion", "aluminium", 1.00)
    _set("battery-lion", "other", 1.00)  # includes Li/Co/Ni — EU Battery Reg. mandates
    _set("battery-lion", "steel", 1.00)

    # floor-area (buildings CDW): bulk demolition, not precision disassembly; steel OTS=0.75
    # (rebar in concrete, harder to separate than vehicle steel) → 0.90; aluminium OTS=0.85
    # (window frames, structural sections, similar purity to vehicles) → 0.95; glass OTS=0.90
    # (window glass, similar purity to glass-pack) → 0.98; cement OTS=0.85 (mostly downcycled
    # to aggregate, technically close to ceiling) → 0.95; chem OTS=0.69 (insulation plastics,
    # harder than car plastics) → 0.80; timber OTS=1.0 keep; other OTS=0.75 → 0.90
    _set("floor-area", "aluminium", 0.95)
    _set("floor-area", "cement", 0.95)
    _set("floor-area", "chem", 0.80)
    _set("floor-area", "glass", 0.98)
    _set("floor-area", "other", 0.90)
    _set("floor-area", "steel", 0.90)
    _set("floor-area", "timber", 1.00)

    # aluminium-pack: pure alloy sheet, simpler than vehicle Al (no coatings/composites)
    # → easier to recover; OTS=0.56 (EU avg) → 0.95 at L4 (best-practice deposit systems)
    _set("aluminium-pack", "aluminium", 0.95)

    # glass-pack: closed-loop cullet recycling technically feasible; OTS=0.93 → 1.0
    _set("glass-pack", "glass", 1.00)

    # paper-pack, paper-print: fiber contamination limits 100% recovery; OTS=0.825 → 0.90
    _set("paper-pack", "paper", 0.90)
    _set("paper-print", "paper", 0.90)
    # paper-san: sanitary paper (tissues/toilet paper) is not recyclable; keep at OTS across
    # all levels (no L4 target set here → dm_l4_full retains L1 value from fill_nans)

    # plastic-pack: simpler polymer mix (PP/PET/HDPE) than car plastics → more recoverable
    # than vehicles chem; Material Economics (2018) Industrial Transformation 2050 cites ~64%
    # as technical limit for mixed plastic packaging; OTS=0.555 → 0.70
    # Source: https://materialeconomics.com/publications/industrial-transformation-2050
    _set("plastic-pack", "chem", 0.70)

    # rail: steel OTS=0.75 (same as floor-area steel, rebar-like form) → 0.90;
    # timber OTS=1.0 keep
    _set("rail", "steel", 0.90)
    _set("rail", "timber", 1.00)

    # road: bulk infrastructure similar to floor-area; asphalt OTS=0.85 → 0.98 (hot-mix
    # recycling already common, near-full loop technically achievable)
    _set("road", "aluminium", 0.95)  # guardrails/signs, similar to floor-area Al
    _set("road", "asphalt", 0.98)  # hot-mix recycling, highest reuse potential
    _set("road", "cement", 0.95)  # same as floor-area cement
    _set("road", "chem", 0.80)  # road markings/geomembranes, same as floor-area chem
    _set("road", "other", 0.90)  # same as floor-area other
    _set("road", "steel", 0.90)  # reinforcement bars, same as floor-area steel

    # trolley-cables: pure copper wire, easier than vehicle copper (no alloy mix);
    # OTS=0.70 → 1.0 (all decommissioned cable copper fully recoverable at L4)
    _set("trolley-cables", "copper", 1.00)

    dm_l4_full.fill_nans("Years")
    dm_l4 = dm_l4_full.filter({"Years": years_fts})

    # Levels 2 and 3: evenly spaced between 1 and 4 (no binding EU policy sets specific
    # material recovery rates beyond vehicles ELV targets already embedded in OTS)
    dm_l2 = dm_l1.copy()
    dm_l2.array = dm_l1.array + (dm_l4.array - dm_l1.array) / 3
    dm_l3 = dm_l1.copy()
    dm_l3.array = dm_l1.array + (dm_l4.array - dm_l1.array) * 2 / 3

    DM_industry["fts"][name] = {1: dm_l1, 2: dm_l2, 3: dm_l3, 4: dm_l4}


def make_fts_eol_waste_management(DM_industry, years_fts, country="EU27"):
    """
    Level 1 = freeze at 2023.
    Level 4 = ambitious targets; Level 2 = binding EU policy where applicable.
    Level 3 = midpoint of L2 and L4 for products with an explicit L2 policy target;
              for products with no L2 policy (trains/planes/ships): L2=L1+1/3*(L4-L1).
    Frozen products (all 4 levels identical): floor-area, road, rail, trolley-cables,
    paper-san.

    Policy basis:
      vehicles     : EU ELV Directive 2000/53/EC — reuse+recycling ≥85%, recovery ≥95%
      domapp+elec  : EU WEEE Directive 2012/19/EU — 85% collection by weight
      packaging    : EU PPWR Reg 2025/40 — per-material recycling targets by 2030:
                     glass 70%, paper 85%, aluminium 50%, plastic 55%
      ships        : EU Ship Recycling Regulation 1257/2013 — approved-facility scrapping

    DM structure: Variables=product_types, Categories1=waste_categories
      Layer 1 (product fate, sums to 1): export, littered, waste-collected,
                                         waste-uncollected
      Layer 2 (collected fate, sums to 1): energy-recovery, incineration, landfill,
                                            recycling, reuse
    """
    name = "eol-waste-management"
    layer1 = ["export", "littered", "waste-collected", "waste-uncollected"]
    layer2 = ["energy-recovery", "incineration", "landfill", "recycling", "reuse"]

    # Level 1: freeze at 2023
    dm_l1_full = DM_industry["ots"][name].copy()
    dm_l1_full = linear_fitting(dm_l1_full, years_fts, based_on=[2023])
    dm_l1 = dm_l1_full.filter({"Years": years_fts})

    dm_l4_full = dm_l1_full.copy()
    dm_l2_full = dm_l1_full.copy()
    idx = dm_l4_full.idx

    def _nan_cats(prod, cats, dms):
        """NaN out intermediate years for given product and categories in each dm."""
        for yr in years_fts[:-1]:
            for dm in dms:
                for c in cats:
                    if c in idx:
                        dm.array[idx[country], idx[yr], idx[prod], idx[c]] = np.nan

    def _set(dm, prod, cat, val):
        dm.array[idx[country], idx[2050], idx[prod], idx[cat]] = val

    # --- vehicles ---
    # ELV Directive (2000/53/EC) + proposed ELV Regulation (expected 2026).
    # L2 (current law): improved collection (uncollected 0.36→0.15), recycling target 85%.
    # L4 (transformational): full collection, 90% recycling + 10% reuse, no landfill.
    # Source: https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32000L0053
    _nan_cats("vehicles", layer1 + layer2, [dm_l4_full, dm_l2_full])
    # L4 layer 1 — sums to 1.0
    _set(dm_l4_full, "vehicles", "export", 0.05)
    _set(dm_l4_full, "vehicles", "littered", 0.00)
    _set(dm_l4_full, "vehicles", "waste-collected", 0.95)
    _set(dm_l4_full, "vehicles", "waste-uncollected", 0.00)
    # L4 layer 2 — sums to 1.0
    _set(dm_l4_full, "vehicles", "recycling", 0.90)
    _set(dm_l4_full, "vehicles", "reuse", 0.10)
    _set(dm_l4_full, "vehicles", "energy-recovery", 0.00)
    _set(dm_l4_full, "vehicles", "incineration", 0.00)
    _set(dm_l4_full, "vehicles", "landfill", 0.00)
    # L2 layer 1 — sums to 1.0
    _set(dm_l2_full, "vehicles", "export", 0.05)
    _set(dm_l2_full, "vehicles", "littered", 0.00)
    _set(dm_l2_full, "vehicles", "waste-collected", 0.80)
    _set(dm_l2_full, "vehicles", "waste-uncollected", 0.15)
    # L2 layer 2 — sums to 1.0
    _set(dm_l2_full, "vehicles", "recycling", 0.85)
    _set(dm_l2_full, "vehicles", "reuse", 0.10)
    _set(dm_l2_full, "vehicles", "energy-recovery", 0.03)
    _set(dm_l2_full, "vehicles", "incineration", 0.00)
    _set(dm_l2_full, "vehicles", "landfill", 0.02)

    # --- domapp + electronics ---
    # WEEE Directive (2012/19/EU): 85% separate collection by weight; recycling improvement.
    # L2: collection 0.80→0.85, recycling improvement within collected.
    # L4: near-full collection 0.98, maximised recycling.
    # Source: https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32012L0019
    for p in ["domapp", "electronics"]:
        _nan_cats(p, layer1 + layer2, [dm_l4_full, dm_l2_full])
        # L4 layer 1 — sums to 1.0
        _set(dm_l4_full, p, "export", 0.00)
        _set(dm_l4_full, p, "littered", 0.00)
        _set(dm_l4_full, p, "waste-collected", 0.98)
        _set(dm_l4_full, p, "waste-uncollected", 0.02)
        # L4 layer 2 — sums to 1.0
        _set(dm_l4_full, p, "recycling", 0.92)
        _set(dm_l4_full, p, "reuse", 0.05)
        _set(dm_l4_full, p, "energy-recovery", 0.02)
        _set(dm_l4_full, p, "incineration", 0.00)
        _set(dm_l4_full, p, "landfill", 0.01)
        # L2 layer 1 — sums to 1.0
        _set(dm_l2_full, p, "export", 0.00)
        _set(dm_l2_full, p, "littered", 0.00)
        _set(dm_l2_full, p, "waste-collected", 0.85)
        _set(dm_l2_full, p, "waste-uncollected", 0.15)
        # L2 layer 2 — sums to 1.0
        _set(dm_l2_full, p, "recycling", 0.90)
        _set(dm_l2_full, p, "reuse", 0.03)
        _set(dm_l2_full, p, "energy-recovery", 0.04)
        _set(dm_l2_full, p, "incineration", 0.00)
        _set(dm_l2_full, p, "landfill", 0.03)

    # --- packaging ---
    # PPWR (Reg 2025/40) recycling targets by 2030, extrapolated to 2050 for L2.
    # Layer 1 (collection fate) kept at OTS — collection rates already high and PPWR does
    # not set numerical collection-rate targets beyond what PPWD already mandated.
    # Only Layer 2 (fate within collected) is differentiated.
    # Source: https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32025R0040

    # aluminium-pack: PPWR ≥50% recycled by 2030; L2 recycling↑ from 0.40, L4 near closed-loop
    _nan_cats("aluminium-pack", layer2, [dm_l4_full, dm_l2_full])
    # L4 layer 2 — sums to 1.0
    _set(dm_l4_full, "aluminium-pack", "recycling", 0.90)
    _set(dm_l4_full, "aluminium-pack", "energy-recovery", 0.05)
    _set(dm_l4_full, "aluminium-pack", "incineration", 0.00)
    _set(dm_l4_full, "aluminium-pack", "landfill", 0.05)
    _set(dm_l4_full, "aluminium-pack", "reuse", 0.00)
    # L2 layer 2 — sums to 1.0; collected×0.60 ≈ 0.94×0.60=0.56 ≥ PPWR 50% target
    _set(dm_l2_full, "aluminium-pack", "recycling", 0.60)
    _set(dm_l2_full, "aluminium-pack", "energy-recovery", 0.08)
    _set(dm_l2_full, "aluminium-pack", "incineration", 0.01)
    _set(dm_l2_full, "aluminium-pack", "landfill", 0.31)
    _set(dm_l2_full, "aluminium-pack", "reuse", 0.00)

    # glass-pack: PPWR ≥70% recycled; L2 recycling↑ from 0.69; L4 closed-loop cullet
    _nan_cats("glass-pack", layer2, [dm_l4_full, dm_l2_full])
    # L4 layer 2 — sums to 1.0
    _set(dm_l4_full, "glass-pack", "recycling", 0.95)
    _set(dm_l4_full, "glass-pack", "energy-recovery", 0.00)
    _set(dm_l4_full, "glass-pack", "incineration", 0.01)
    _set(dm_l4_full, "glass-pack", "landfill", 0.04)
    _set(dm_l4_full, "glass-pack", "reuse", 0.00)
    # L2 layer 2 — sums to 1.0; collected×0.80 ≈ 0.96×0.80=0.77 ≥ PPWR 70% target
    _set(dm_l2_full, "glass-pack", "recycling", 0.80)
    _set(dm_l2_full, "glass-pack", "energy-recovery", 0.00)
    _set(dm_l2_full, "glass-pack", "incineration", 0.01)
    _set(dm_l2_full, "glass-pack", "landfill", 0.19)
    _set(dm_l2_full, "glass-pack", "reuse", 0.00)

    # paper-pack + paper-print: PPWR ≥85% recycled; L4 high recycling, small energy recovery
    for p in ["paper-pack", "paper-print"]:
        _nan_cats(p, layer2, [dm_l4_full, dm_l2_full])
        # L4 layer 2 — sums to 1.0
        _set(dm_l4_full, p, "recycling", 0.90)
        _set(dm_l4_full, p, "energy-recovery", 0.05)
        _set(dm_l4_full, p, "incineration", 0.00)
        _set(dm_l4_full, p, "landfill", 0.05)
        _set(dm_l4_full, p, "reuse", 0.00)
        # L2 layer 2 — sums to 1.0; collected×0.80 ≈ 0.86×0.80=0.69 approaching PPWR 85%
        _set(dm_l2_full, p, "recycling", 0.80)
        _set(dm_l2_full, p, "energy-recovery", 0.08)
        _set(dm_l2_full, p, "incineration", 0.01)
        _set(dm_l2_full, p, "landfill", 0.11)
        _set(dm_l2_full, p, "reuse", 0.00)

    # plastic-pack: PPWR ≥55% recycled; plastics harder → significant energy-recovery retained
    _nan_cats("plastic-pack", layer2, [dm_l4_full, dm_l2_full])
    # L4 layer 2 — sums to 1.0
    _set(dm_l4_full, "plastic-pack", "recycling", 0.65)
    _set(dm_l4_full, "plastic-pack", "energy-recovery", 0.25)
    _set(dm_l4_full, "plastic-pack", "incineration", 0.00)
    _set(dm_l4_full, "plastic-pack", "landfill", 0.10)
    _set(dm_l4_full, "plastic-pack", "reuse", 0.00)
    # L2 layer 2 — sums to 1.0; collected×0.50 ≈ 0.94×0.50=0.47 approaching PPWR 55%
    _set(dm_l2_full, "plastic-pack", "recycling", 0.50)
    _set(dm_l2_full, "plastic-pack", "energy-recovery", 0.30)
    _set(dm_l2_full, "plastic-pack", "incineration", 0.01)
    _set(dm_l2_full, "plastic-pack", "landfill", 0.19)
    _set(dm_l2_full, "plastic-pack", "reuse", 0.00)

    # --- ships ---
    # EU Ship Recycling Regulation 1257/2013: EU-flagged ships must be recycled at approved
    # facilities (reducing exports to Alang/Aliağa-type yards). OTS export=0.70 (most ships
    # currently scrapped outside EU). L2: exports halved as SRR takes effect. L4: minimal export.
    # Source: https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32013R1257
    _nan_cats("ships", layer1 + layer2, [dm_l4_full, dm_l2_full])
    # L4 layer 1 — sums to 1.0
    _set(dm_l4_full, "ships", "export", 0.05)
    _set(dm_l4_full, "ships", "littered", 0.00)
    _set(dm_l4_full, "ships", "waste-collected", 0.95)
    _set(dm_l4_full, "ships", "waste-uncollected", 0.00)
    # L4 layer 2 — sums to 1.0
    _set(dm_l4_full, "ships", "recycling", 0.90)
    _set(dm_l4_full, "ships", "reuse", 0.08)
    _set(dm_l4_full, "ships", "energy-recovery", 0.01)
    _set(dm_l4_full, "ships", "incineration", 0.00)
    _set(dm_l4_full, "ships", "landfill", 0.01)
    # L2 layer 1 — sums to 1.0; SRR reduces export from 0.70 to ~0.35
    _set(dm_l2_full, "ships", "export", 0.35)
    _set(dm_l2_full, "ships", "littered", 0.00)
    _set(dm_l2_full, "ships", "waste-collected", 0.65)
    _set(dm_l2_full, "ships", "waste-uncollected", 0.00)
    # L2 layer 2 — sums to 1.0
    _set(dm_l2_full, "ships", "recycling", 0.80)
    _set(dm_l2_full, "ships", "reuse", 0.08)
    _set(dm_l2_full, "ships", "energy-recovery", 0.05)
    _set(dm_l2_full, "ships", "incineration", 0.00)
    _set(dm_l2_full, "ships", "landfill", 0.07)

    # --- trains + planes ---
    # No specific binding EU policy. Layer 1 already well-managed (collected≥0.936/1.0).
    # L4 only: improve recycling within collected (OTS recycling=0.76 → 0.90).
    # L2/L3: default interpolation from L1 to L4 (1/3 and 2/3 of gap).
    for p in ["trains", "planes"]:
        _nan_cats(p, layer2, [dm_l4_full])
        _set(dm_l4_full, p, "recycling", 0.90)
        _set(dm_l4_full, p, "reuse", 0.08)
        _set(dm_l4_full, p, "energy-recovery", 0.01)
        _set(dm_l4_full, p, "incineration", 0.00)
        _set(dm_l4_full, p, "landfill", 0.01)
        # L2 for trains/planes: not set → stays at L1 value (default interpolation applied below)

    # --- frozen products ---
    # floor-area, road, rail, trolley-cables, paper-san: OTS already reflects good practice
    # (recycling 0.75–1.0); no specific L4 target beyond OTS; all 4 levels identical.
    # dm_l4_full and dm_l2_full retain L1 values for these products (no NaN, no override).

    dm_l4_full.fill_nans("Years")
    dm_l2_full.fill_nans("Years")
    dm_l4 = dm_l4_full.filter({"Years": years_fts})
    dm_l2_explicit = dm_l2_full.filter({"Years": years_fts})

    # For products with explicit L2 policy targets, L2 = dm_l2_explicit and L3 = midpoint.
    # For trains/planes (no L2 policy), dm_l2_full stayed at L1 → apply default interpolation
    # over their layer2 categories so L2 = L1 + 1/3*(L4-L1), not L1.
    dm_l2 = dm_l2_explicit.copy()
    dm_l3 = dm_l2_explicit.copy()
    for p in ["trains", "planes"]:
        for c in layer2:
            if c in idx:
                l1 = dm_l1.array[:, :, idx[p], idx[c]]
                l4 = dm_l4.array[:, :, idx[p], idx[c]]
                dm_l2.array[:, :, idx[p], idx[c]] = l1 + (l4 - l1) / 3
                dm_l3.array[:, :, idx[p], idx[c]] = l1 + (l4 - l1) * 2 / 3

    # For all other products (including policy-differentiated ones), L3 = midpoint(L2, L4)
    dm_l3_base = dm_l2_explicit.copy()
    dm_l3_base.array = (dm_l2_explicit.array + dm_l4.array) / 2
    # Apply L3 base everywhere, then override trains/planes with the default-interp L3
    dm_l3 = dm_l3_base.copy()
    for p in ["trains", "planes"]:
        for c in layer2:
            if c in idx:
                l1 = dm_l1.array[:, :, idx[p], idx[c]]
                l4 = dm_l4.array[:, :, idx[p], idx[c]]
                dm_l3.array[:, :, idx[p], idx[c]] = l1 + (l4 - l1) * 2 / 3

    DM_industry["fts"][name] = {1: dm_l1, 2: dm_l2, 3: dm_l3, 4: dm_l4}


def make_fts_energy_carrier_mix(DM, targets_l4, years_fts, country="EU27"):
    """
    Level 1 = freeze at 2023 (all zeros — no fuel switching in BAU).
    Level 4 = EUCalc D3.1 Table 8 targets at 2050.
    Levels 2/3 = default interpolation (L4/3 and 2L4/3) — no binding EU policy
    sets per-process fuel switching percentages.

    targets_l4: {process_label: {switch_type_label: fraction_at_2050}}
    DM shape: (Country, Years, Variables=["energy-switch"],
               Categories1=process, Categories2=switch_type)
    Source: https://www.european-calculator.eu/wp-content/uploads/2020/04/D3.1-Raw-materials-module-and-manufacturing.pdf
    """
    name = "energy-carrier-mix"

    dm_l1_full = DM["ots"][name].copy()
    dm_l1_full = linear_fitting(dm_l1_full, years_fts, based_on=[2023])
    dm_l1 = dm_l1_full.filter({"Years": years_fts})

    dm_l4_full = dm_l1_full.copy()
    idx = dm_l4_full.idx
    for yr in years_fts[:-1]:
        dm_l4_full.array[idx[country], idx[yr], ...] = np.nan
    for proc, switches in targets_l4.items():
        for switch_type, val in switches.items():
            dm_l4_full.array[
                idx[country], idx[2050], :, idx[proc], idx[switch_type]
            ] = val
    dm_l4_full.fill_nans("Years")
    dm_l4 = dm_l4_full.filter({"Years": years_fts})

    dm_l2 = dm_l1.copy()
    dm_l2.array = dm_l1.array + (dm_l4.array - dm_l1.array) / 3
    dm_l3 = dm_l1.copy()
    dm_l3.array = dm_l1.array + (dm_l4.array - dm_l1.array) * 2 / 3

    DM["fts"][name] = {1: dm_l1, 2: dm_l2, 3: dm_l3, 4: dm_l4}


def make_fts_product_net_import(DM_industry, years_fts):
    dm_ots = DM_industry["ots"]["product-net-import"]
    products = dm_ots.col_labels["Categories1"]

    baseyear_start = 1990
    baseyear_end = 2023

    # custom fitting windows for specific products (rest use baseyear_start to baseyear_end)
    custom_windows = {
        "glass-pack": (2012, baseyear_end),
        "paper-pack": (2009, baseyear_end),
        "tv": (2012, baseyear_end),
        "dryer": (2000, 2007),
        "wmachine": (2000, 2007),
    }

    # constructed all-zero products: keep at zero
    zero_products = {
        "HDV_FCEV",
        "HDV_ICE-gas",
        "LDV_FCEV",
        "LDV_ICE-gas",
        "bus_ICE-gas",
        "new-dhg-pipe",
        "rail",
        "road",
        "trolley-cables",
        "floor-area-new-non-residential",
        "floor-area-new-residential",
        "floor-area-reno-non-residential",
        "floor-area-reno-residential",
    }

    fts_dms = []
    for p in products:
        dm_p = dm_ots.filter({"Categories1": [p]}).copy()
        if p in zero_products:
            dm_p = linear_fitting(dm_p, years_fts, based_on=[baseyear_end])
            dm_fts_p = dm_p.filter({"Years": years_fts})
            dm_fts_p.array[:] = 0
        else:
            y_start, y_end = custom_windows.get(p, (baseyear_start, baseyear_end))
            dm_p = linear_fitting(
                dm_p, years_fts, based_on=list(range(y_start, y_end + 1))
            )
            dm_fts_p = dm_p.filter({"Years": years_fts})
            dm_fts_p.array[dm_fts_p.array > 1] = 1
        fts_dms.append(dm_fts_p)

    dm_fts = fts_dms[0].copy()
    for d in fts_dms[1:]:
        dm_fts.append(d, "Categories1")
    dm_fts.sort("Categories1")

    DM_industry["fts"]["product-net-import"] = {}
    for level in range(1, 5):
        DM_industry["fts"]["product-net-import"][level] = dm_fts.copy()

    return


def run(DM_industry, DM_ammonia, country_list, years_ots, years_fts):
    # directory
    current_file_directory = os.path.dirname(os.path.abspath(__file__))

    DM_industry["fts"] = {}
    DM_ammonia["fts"] = {}

    # levers with no ambition differentiation: BAU = freeze at 2023, all 4 levels identical
    # material-net-import: left identical across all levels — differentiating would require
    # running a CGE trade model (e.g. GTAP) to generate L2–L4 net import projections per
    # material. EUCalc D3.1 §5.3.7 used GTAP baseline ±20% but we lack those projections.
    # TODO: run GTAP scenarios to derive L2–L4 material net import trajectories.
    for lever in [
        "material-net-import",
    ]:
        make_fts(DM_industry, lever, years_fts, based_on=[2023])

    # energy-carrier-mix L4: EUCalc D3.1 Table 8 (De Vita et al. 2018 PRIMES, max ambition)
    # by 2050. No binding EU policy sets per-process fuel switching percentages →
    # default interpolation (L2 = L4/3, L3 = 2L4/3).
    # Processes not in EUCalc Table 8 (chem-sec, copper-sec, asphalt-*, glass-sec,
    # timber-sec, ois-sec, cement-sec) use same values as their primary equivalents.
    # Lime solid-to-gas is non-monotonic in EUCalc (L3=35% → L4=0%); simplified to 0
    # since biomass dominates at L4.
    # Source: https://www.european-calculator.eu/wp-content/uploads/2020/04/D3.1-Raw-materials-module-and-manufacturing.pdf
    make_fts_energy_carrier_mix(
        DM_industry,
        {
            "steel-BF-BOF": {
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.10,
            },
            "steel-scrap-EAF": {"solid-to-gas": 0.05, "liquid-to-gas": 0.05},
            "steel-hisarna": {"solid-to-gas": 0.05, "liquid-to-gas": 0.05},
            "steel-hydrog-DRI": {
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-hydrogen": 0.70,
            },
            "cement-dry-kiln": {"to-biomass": 1.00},
            "cement-wet-kiln": {"to-biomass": 1.00},
            "cement-geopolym": {"to-biomass": 1.00},
            "cement-sec-post-consumer": {"to-biomass": 1.00},
            "chem-chem-tech": {
                "to-electricity": 0.50,
                "solid-to-gas": 1.00,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.30,
            },
            "chem-sec": {
                "to-electricity": 0.50,
                "solid-to-gas": 1.00,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.30,
            },
            "aluminium-prim": {
                "to-electricity": 0.50,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.10,
            },
            "aluminium-sec": {
                "to-electricity": 0.50,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.10,
            },
            "glass-glass": {
                "to-electricity": 0.20,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 1.00,
                "to-biomass": 0.07,
            },
            "glass-sec": {
                "to-electricity": 0.20,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 1.00,
                "to-biomass": 0.07,
            },
            "lime-lime": {"to-biomass": 0.80},
            "tra-equip-tech": {
                "to-electricity": 0.50,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.60,
            },
            "fbt-tech": {
                "to-electricity": 0.50,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.60,
            },
            "textiles-tech": {
                "to-electricity": 0.50,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.60,
            },
            "mae-tech": {
                "to-electricity": 0.50,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.60,
            },
            "timber-tech": {
                "to-electricity": 0.50,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.60,
            },
            "timber-sec": {
                "to-electricity": 0.50,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.60,
            },
            "wwp-tech": {
                "to-electricity": 0.50,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.60,
            },
            "ois-tech": {
                "to-electricity": 0.50,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.60,
            },
            "ois-sec": {
                "to-electricity": 0.50,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.60,
            },
            "asphalt-tech": {
                "to-electricity": 0.50,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.60,
            },
            "asphalt-sec": {
                "to-electricity": 0.50,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.60,
            },
            "paper-tech": {
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 1.00,
            },
            "paper-sec": {
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 1.00,
            },
            "copper-tech": {
                "to-electricity": 0.50,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.60,
            },
            "copper-sec": {
                "to-electricity": 0.50,
                "solid-to-gas": 0.05,
                "liquid-to-gas": 0.05,
                "to-biomass": 0.60,
            },
        },
        years_fts,
    )

    # technology-development L4: EUCalc D3.1 Table 12 (De Vita et al. 2018 PRIMES model,
    # maximum value of 'Ultimate' scenario) by 2050. No binding EU policy sets per-process
    # energy efficiency improvement rates → default interpolation (L2 = L4/3, L3 = 2L4/3).
    # Novel technologies (HIsarna, H2-DRI, geopolymer, cement-sec) get 0% — assumed already
    # at efficiency frontier when deployed. Secondary routes without an explicit EUCalc row
    # are proxied to the corresponding primary route.
    # Source: https://www.european-calculator.eu/wp-content/uploads/2020/04/D3.1-Raw-materials-module-and-manufacturing.pdf
    make_fts_leveled(
        DM_industry,
        "technology-development",
        years_fts,
        {
            "steel-BF-BOF": 0.24,
            "steel-scrap-EAF": 0.21,
            "steel-hisarna": 0.00,
            "steel-hydrog-DRI": 0.00,
            "cement-dry-kiln": 0.13,
            "cement-wet-kiln": 0.13,
            "cement-geopolym": 0.00,
            "cement-sec-post-consumer": 0.00,
            "chem-chem-tech": 0.30,
            "chem-sec": 0.30,
            "aluminium-prim": 0.24,
            "aluminium-sec": 0.24,
            "glass-glass": 0.15,
            "glass-sec": 0.15,
            "lime-lime": 0.16,
            "tra-equip-tech": 0.18,
            "fbt-tech": 0.35,
            "textiles-tech": 0.18,
            "mae-tech": 0.15,
            "timber-tech": 0.10,
            "timber-sec": 0.10,
            "wwp-tech": 0.10,
            "ois-tech": 0.18,
            "ois-sec": 0.18,
            "asphalt-tech": 0.18,
            "asphalt-sec": 0.18,
            "paper-tech": 0.22,
            "paper-sec": 0.22,
            "copper-tech": 0.20,
            "copper-sec": 0.20,
        },
    )

    # cc L4: EUCalc D3.1 Table 13 (De Vita et al. 2018 PRIMES, 'Ultimate' scenario)
    # by 2050. No binding EU policy sets per-process CCS deployment rates → default
    # interpolation (L2 = L4/3, L3 = 2L4/3). Processes without viable CCS (aluminium,
    # glass, tra-equip, fbt, textiles, mae, timber, wwp, ois, asphalt, copper) set to 0.
    # cement-sec-post-consumer proxied to cement-dry-kiln (similar kiln process).
    # Source: https://www.european-calculator.eu/wp-content/uploads/2020/04/D3.1-Raw-materials-module-and-manufacturing.pdf
    make_fts_leveled(
        DM_industry,
        "cc",
        years_fts,
        {
            "steel-BF-BOF": 0.40,
            "steel-scrap-EAF": 0.20,
            "steel-hisarna": 0.50,
            "steel-hydrog-DRI": 0.00,
            "cement-dry-kiln": 0.65,
            "cement-wet-kiln": 0.65,
            "cement-geopolym": 0.40,
            "cement-sec-post-consumer": 0.65,
            "chem-chem-tech": 0.45,
            "chem-sec": 0.45,
            "aluminium-prim": 0.00,
            "aluminium-sec": 0.00,
            "glass-glass": 0.00,
            "glass-sec": 0.00,
            "lime-lime": 0.70,
            "tra-equip-tech": 0.00,
            "fbt-tech": 0.00,
            "textiles-tech": 0.00,
            "mae-tech": 0.00,
            "timber-tech": 0.00,
            "timber-sec": 0.00,
            "wwp-tech": 0.00,
            "ois-tech": 0.00,
            "ois-sec": 0.00,
            "asphalt-tech": 0.00,
            "asphalt-sec": 0.00,
            "paper-tech": 0.20,
            "paper-sec": 0.20,
            "copper-tech": 0.00,
            "copper-sec": 0.00,
        },
    )

    # paperpack levels (all targets relative to 2018 EU27 per-capita baseline):
    # L2 = Regulation (EU) 2025/40 (PPWR): -5%/2030, -10%/2035, -15%/2040; extrapolated -25% by
    #      2050. paper-print: same rate (digitalization proxy; not covered by PPWR).
    #      paper-san: flat all levels (structural hygienic demand, no policy driver).
    #      Source: https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32025R0040
    # L4 = Material Economics (2018) Industrial Transformation 2050: deep circular economy
    #      with refill/reuse systems → -50% from 2018 (technological/DLS limit).
    #      Source: https://materialeconomics.com/publications/industrial-transformation-2050
    # L3 = midpoint of L2 and L4 at each FTS year.
    make_fts_leveled(
        DM_industry,
        "paperpack",
        years_fts,
        targets_l4={
            "aluminium-pack": 0.001850,  # 3.7 kg/cap × 0.50 / 1000
            "glass-pack": 0.001600,  # 3.2 kg/cap × 0.50 / 1000
            "paper-pack": 0.045200,  # 90.4 kg/cap × 0.50 / 1000
            "paper-print": 0.009700,  # 19.4 kg/cap × 0.50 / 1000
            "plastic-pack": 0.013450,  # 26.9 kg/cap × 0.50 / 1000
        },
        targets_l2={
            "aluminium-pack": 0.002775,  # 3.7 kg/cap × 0.75 / 1000
            "glass-pack": 0.002400,  # 3.2 kg/cap × 0.75 / 1000
            "paper-pack": 0.067800,  # 90.4 kg/cap × 0.75 / 1000
            "paper-print": 0.014550,  # 19.4 kg/cap × 0.75 / 1000
            "plastic-pack": 0.020175,  # 26.9 kg/cap × 0.75 / 1000
        },
    )

    # levers with differentiated ambition levels (level 1 = BAU, level 4 = EUCalc targets,
    # levels 2/3 = linearly interpolated)
    make_fts_leveled(
        DM_industry,
        "material-efficiency",
        years_fts,
        {
            "steel": 0.33,
            "cement": 0.20,
            # "ammonia": 0.10,
            "chem": 0.30,
            "paper": 0.10,
            "aluminium": 0.14,
            "glass": 0.12,
            "lime": 0.14,
            "copper": 0.14,
        },
    )
    # material-switch L4: EUCalc D3.1 Table 4 — transformational breakthrough (URL no longer
    # active: https://www.european-calculator.eu/wp-content/uploads/2020/04/D3.1-Raw-materials-module-and-manufacturing.pdf).
    # L2/L3 interpolated as 1/3 and 2/3 of L4 (no binding EU policy mandates specific
    # substitution rates). cars-steel-to-aluminium 0.50: Modaresi et al. (2014), Environ. Sci.
    # Technol. 48, 10776–10784 — 35-40% by 2030 in most ambitious scenario, extrapolated to
    # 50% by 2050. trucks-steel-to-aluminium 0.45: lower than cars due to load-bearing
    # constraints (Ducker Worldwide 2017). cars/trucks-steel-to-chem 0.20/0.15: carbon fibre
    # reinforced plastics, capped by cost and non-recyclability. build-steel-to-timber 0.20 and
    # build-cement-to-timber 0.60: EU CTI 2050 Roadmap Tool (2018),
    # https://europeanclimate.org/wp-content/uploads/2018/09/EU-2050-CTI-Industry-sector.pdf.
    # reno-chem-to-paper 0.10 and reno-chem-to-natfibers 0.20: expert consultation (EUCalc D3.4).
    make_fts_leveled(
        DM_industry,
        "material-switch",
        years_fts,
        {
            "cars-steel-to-aluminium": 0.50,
            "trucks-steel-to-aluminium": 0.45,
            "cars-steel-to-chem": 0.20,
            "trucks-steel-to-chem": 0.15,
            "build-steel-to-timber": 0.20,
            "build-cement-to-timber": 0.60,
            "reno-chem-to-paper": 0.10,
            "reno-chem-to-natfibers": 0.20,
        },
    )
    # technology-share L4: EUCalc D3.1 Table 7 — transformational breakthrough.
    # EUCalc L4 total steel: BF-BOF=10%, EAF=70%, HIsarna=10%, H2-DRI=10%.
    # EAF total = primary scrap-EAF + post-consumer secondary (added in workflows.py).
    # Assuming ~40% secondary at L4, primary scrap-EAF ≈ 30% of total → L4 primary mix:
    # BF-BOF=10%, scrap-EAF=30%, hisarna=10%, H2-DRI=10% → after normalization: ~17/50/17/17%.
    # Cement: wet-kilns phased out, 20% geopolymer. L2/L3 = 1/3 and 2/3 of L1→L4 gap.
    # Source: https://www.european-calculator.eu/wp-content/uploads/2020/04/D3.1-Raw-materials-module-and-manufacturing.pdf
    make_fts_leveled(
        DM_industry,
        "technology-share",
        years_fts,
        {
            "steel-BF-BOF": 0.10,
            "steel-hisarna": 0.10,
            "steel-hydrog-DRI": 0.10,
            "steel-scrap-EAF": 0.30,
            "cement-dry-kiln": 0.80,
            "cement-wet-kiln": 0.00,
            "cement-geopolym": 0.20,
        },
    )
    make_fts_eol_material_recovery(DM_industry, years_fts)
    make_fts_eol_waste_management(DM_industry, years_fts)

    # normalize technology-share within each technology group (steel and cement sum to 1)
    steel_techs = [
        "steel-BF-BOF",
        "steel-hisarna",
        "steel-hydrog-DRI",
        "steel-scrap-EAF",
    ]
    cement_techs = ["cement-dry-kiln", "cement-geopolym", "cement-wet-kiln"]
    for level in range(1, 5):
        dm = DM_industry["fts"]["technology-share"][level]
        idx = dm.idx
        for group in [steel_techs, cement_techs]:
            s = sum(dm.array[:, :, :, idx[t]] for t in group)
            for t in group:
                dm.array[:, :, :, idx[t]] = np.where(
                    s > 0, dm.array[:, :, :, idx[t]] / s, 0
                )

    # product-net-import: per-product trend fitting with custom windows; identical across all
    # levels — differentiating would require GTAP trade scenarios per product. EUCalc D3.1
    # §5.3.7 used GTAP baseline ±20% applied uniformly, but we lack those projections and
    # no public scenario database provides product-level net import trajectories to 2050.
    # TODO: run GTAP scenarios to derive L2–L4 product net import trajectories.
    make_fts_product_net_import(DM_industry, years_fts)

    # ammonia levers: BAU freeze for unreviewed levers (all 4 levels identical)
    for lever in [
        "product-net-import",
        "material-net-import",
        "eol-material-recovery",
    ]:
        make_fts(DM_ammonia, lever, years_fts, based_on=[2023])

    # ammonia energy-carrier-mix L4: EUCalc Table 8 — small fuel cleaning (solid/liquid→gas 5%).
    # H2 decarbonization handled via technology-share lever, not energy-carrier-mix.
    make_fts_energy_carrier_mix(
        DM_ammonia,
        {"ammonia-tech": {"solid-to-gas": 0.05, "liquid-to-gas": 0.05}},
        years_fts,
    )

    # ammonia technology-development L4: EUCalc D3.1 Table 12 — 20% by 2050.
    # Same default interpolation as industry (no binding policy).
    # Source: https://www.european-calculator.eu/wp-content/uploads/2020/04/D3.1-Raw-materials-module-and-manufacturing.pdf
    make_fts_leveled(
        DM_ammonia, "technology-development", years_fts, {"ammonia-tech": 0.20}
    )

    # ammonia cc L4: EUCalc D3.1 Table 13 — 45% by 2050 (Haber-Bosch process gas CCS).
    # Same default interpolation (no binding policy).
    # Source: https://www.european-calculator.eu/wp-content/uploads/2020/04/D3.1-Raw-materials-module-and-manufacturing.pdf
    make_fts_leveled(DM_ammonia, "cc", years_fts, {"ammonia-tech": 0.45})

    # ammonia material-efficiency L4: EUCalc D3.1 Table 5 — 10% reduction in nitrogen
    # fertilizer intensity. L2/L3 interpolated as 1/3 and 2/3 of L1→L4 gap (no binding
    # EU policy mandates specific fertilizer efficiency targets).
    # Source (URL no longer active): https://www.european-calculator.eu/wp-content/uploads/2020/04/D3.1-Raw-materials-module-and-manufacturing.pdf
    make_fts_leveled(
        DM_ammonia,
        "material-efficiency",
        years_fts,
        {"ammonia": 0.10},
    )

    # Move base year 2023 -> 2025 (2025 = level 1 forecast, 2024 interpolated), as the
    # model pickle is on base year 2025. industry_ots/ammonia_ots caches stay on 2023.
    DM_industry = update_module(DM_industry)
    DM_ammonia = update_module(DM_ammonia)

    # save industry
    pickle_file = os.path.join(
        current_file_directory, "../../../../data/datamatrix/industry.pickle"
    )
    my_pickle_dump(
        DM_new=DM_industry, local_pickle_file=pickle_file, refactoring_change=True
    )
    sort_pickle(pickle_file)

    # save ammonia
    pickle_file = os.path.join(
        current_file_directory, "../../../../data/datamatrix/ammonia.pickle"
    )
    my_pickle_dump(DM_new=DM_ammonia, local_pickle_file=pickle_file)
    sort_pickle(pickle_file)

    return DM_industry, DM_ammonia


if __name__ == "__main__":
    # get years
    years_ots = create_years_list(1990, 2023, 1)
    years_fts = create_years_list(2025, 2050, 5)
    country_list = ["EU27"]

    # load current pickles
    current_file_directory = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(
        current_file_directory, "../../../../data/datamatrix/industry.pickle"
    )
    with open(filepath, "rb") as f:
        DM_industry_current = pickle.load(f)
    current_file_directory = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(
        current_file_directory, "../../../../data/datamatrix/ammonia.pickle"
    )
    with open(filepath, "rb") as f:
        DM_amm_current = pickle.load(f)

    # load industry ots pickle
    current_file_directory = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(
        current_file_directory, "../data/datamatrix/industry_ots.pickle"
    )
    if not os.path.exists(filepath):
        raise FileNotFoundError("You need to run ots_pickle_run() first")
    with open(filepath, "rb") as f:
        DM_industry = pickle.load(f)

    # load ammonia ots pickle
    filepath = os.path.join(
        current_file_directory, "../data/datamatrix/ammonia_ots.pickle"
    )
    if not os.path.exists(filepath):
        raise FileNotFoundError("You need to run ots_pickle_run() first")
    with open(filepath, "rb") as f:
        DM_ammonia = pickle.load(f)

    run(DM_industry, DM_ammonia, country_list, years_ots, years_fts)

"""Build report_data.json for the Schwyz climate-plan report.

Format: ../schwyz-report/data_format.md (sibling of this repo).
Run:    uv run python scripts/Schwyz/report_data.py [output.json]
"""

import json
import logging
import sys
from datetime import date
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from transition_compass_model.model.common.auxiliary_functions import (
    filter_country_and_load_data_from_pickles,
)
from transition_compass_model.model.common.config_loader import load_lever_config
from transition_compass_model.model.interactions import runner

REGION = "Schwyz"
YEARS_SETTING = [1990, 2025, 2030, 2050, 5]  # same as the app backend
SECTORS = ["climate", "lifestyles", "transport", "buildings", "agriculture", "energy"]
BASE_YEAR = 2021  # base year of the canton's energy targets

GOALS = {
    "pv": {"lever_pv-capacity": 4},
    "wind": {"lever_onshore-wind-capacity": 4},
    "cars": {"lever_passenger_technology-share_new": 3},
    "heating": {"lever_heating-technology-fuel": 4},
}
CANTON_TARGETS = {
    "pv": {2026: 86, 2030: 153, 2050: 591},  # GWh/yr production
    "wind": {2050: 65},  # GWh/yr production
    "cars": {2025: 40, 2030: 75},  # % alternative drives in new registrations
    "cars_fleet": {2050: 100},  # % alternative drives in the registered fleet
    "heating": {2026: 42, 2030: 51, 2050: 100},  # % renewable heat in buildings
}
ALT_TECHS = ["BEV", "PHEV-diesel", "PHEV-gasoline", "FCEV"]

# Final-energy carriers (model column suffix -> report carrier). Ambient heat is left
# out, as in the Swiss energy statistics; heat-pump electricity counts as electricity.
TRA_CARRIERS = {
    "electricity": "electricity",
    "diesel": "oil",
    "gasoline": "oil",
    "kerosene": "oil",
    "marine-fuel-oil": "oil",
    "gas": "gas",
    "biofuels": "biomass",
    "efuels": "other",
    "hydrogen": "other",
}
BLD_CARRIERS = {
    "electricity": "electricity",
    "heat-pump": "electricity",
    "heating-oil": "oil",
    "gas": "gas",
    "wood": "biomass",
    "district-heating": "district_heating",
    "solar": "solar_thermal",
    "coal": "other",
    "other-tech": "other",
}
AGR_CARRIERS = {
    "electricity": "electricity",
    "diesel": "oil",
    "oil-other": "oil",
    "gas": "gas",
    "bioenergy": "biomass",
    "coal": "other",
    "other": "other",
}
RENEWABLE_HEAT = ["heat-pump", "wood", "solar", "district-heating"]
POWER_TECHS = {"PV-roof": "pv", "WindOn": "wind", "Hydro": "hydro", "Waste": "waste"}


def run(levers: dict, DM: dict) -> pd.DataFrame:
    """One model run -> one wide frame indexed by year (single country)."""
    out, _ = runner(levers, YEARS_SETTING, DM, SECTORS, logging.getLogger(__name__))
    frames = [out[s].write_df().set_index("Years").drop(columns="Country") for s in out]
    return pd.concat(frames, axis=1)


def series(s: pd.Series, scale: float = 1.0) -> dict:
    s = s * scale
    return {
        "years": [int(y) for y in s.index],
        "values": [None if pd.isna(v) else round(float(v), 3) for v in s],
    }


def by_carrier(df: pd.DataFrame) -> pd.DataFrame:
    """Final energy (TWh) by report carrier, summed over transport, buildings, agriculture."""
    parts = []
    for prefix, mapping in [
        ("tra_energy-demand-by-fuel_", TRA_CARRIERS),
        ("bld_energy-demand_", BLD_CARRIERS),
        ("agr_energy-demand-carrier_", AGR_CARRIERS),
    ]:
        for suffix, carrier in mapping.items():
            parts.append(df[f"{prefix}{suffix}[TWh]"].rename(carrier))
    return pd.concat(parts, axis=1).T.groupby(level=0).sum().T


def renewable_heat_share(df: pd.DataFrame) -> pd.Series:
    """% renewable in final energy for space heating + hot water (ambient heat excluded)."""
    cols = [
        c
        for c in df.columns
        if (c.startswith("bld_energy-demand_heating_") and "ambient" not in c)
        or c.startswith("bld_hot-water_energy-demand_")
    ]
    ren = [c for c in cols if any(c.endswith(f"_{t}[TWh]") for t in RENEWABLE_HEAT)]
    return 100 * df[ren].sum(axis=1) / df[cols].sum(axis=1)


def fleet_alt_share(df: pd.DataFrame) -> pd.Series:
    cols = [c for c in df.columns if c.startswith("tra_passenger_vehicle-fleet_LDV_")]
    alt = [c for c in cols if c.split("_LDV_")[1].split("[")[0] in ALT_TECHS]
    return 100 * df[alt].sum(axis=1) / df[cols].sum(axis=1)


def run_block(levers: dict, df: pd.DataFrame) -> dict:
    kt, gwh = 1000, 1000  # Mt -> kt, TWh -> GWh
    emissions = {
        "transport": df["tra_emissions-CO2e_passenger-land[Mt]"]
        + df["tra_emissions-CO2e_freight[Mt]"],
        "buildings": df["bld_emissions-CO2e[Mt]"],
        "agriculture": df["agr_emissions-CO2e[Mt]"],
    }
    carriers = by_carrier(df)
    elec = {
        "buildings": df["bld_energy-demand_electricity[TWh]"]
        + df["bld_energy-demand_heat-pump[TWh]"],
        "transport": df["tra_energy-demand-by-fuel_electricity[TWh]"],
        "agriculture": df["agr_energy-demand-carrier_electricity[TWh]"],
        "industry": df["ind_energy-consumption[TWh]"],  # data, not modelled
    }
    return {
        "levers": levers,
        "emissions_by_sector": {k: series(v, kt) for k, v in emissions.items()},
        "emissions_total": series(sum(emissions.values()), kt),
        "emissions_passenger_aviation_not_in_total": series(
            df["tra_passenger-emissions-local_aviation[Mt]"], kt
        ),
        "final_energy_by_carrier": {c: series(carriers[c], gwh) for c in carriers},
        "final_energy_total": series(carriers.sum(axis=1), gwh),
        "electricity_demand_by_sector": {k: series(v, gwh) for k, v in elec.items()},
        "electricity_demand": series(sum(elec.values()), gwh),
        "electricity_production_by_tech": {
            name: series(df[f"pow_production-cantonal_{tech}[TWh]"], gwh)
            for tech, name in POWER_TECHS.items()
        },
        "car_fleet_alternative_share": series(fleet_alt_share(df)),
        "renewable_heat_share": series(renewable_heat_share(df)),
        "population": series(df["lfs_population_total[inhabitants]"]),
    }


def pace(
    s: pd.Series, last: int, target_year: int, target: float, window: int = 5
) -> dict:
    """Average change per year over the last `window` historical years vs the change needed."""
    return {
        "pace_hist_per_year": round(float((s[last] - s[last - window]) / window), 3),
        "pace_needed_per_year": round(
            float((target - s[last]) / (target_year - last)), 3
        ),
    }


def new_car_alt_share(DM: dict, level: int, last: int) -> tuple[pd.Series, pd.Series]:
    """% alternative drives in new LDV sales: history (ots) and the lever's future (fts)."""
    tra = DM["transport"]

    def share(dm) -> pd.Series:
        df = dm.write_df().set_index("Years")
        alt = [f"tra_passenger_technology-share_new_LDV_{t}[%]" for t in ALT_TECHS]
        return 100 * df[alt].sum(axis=1)

    hist = share(tra["ots"]["passenger_technology-share_new"])
    fut = share(tra["fts"]["passenger_technology-share_new"][level])
    return hist[hist.index <= last], pd.concat([hist[[last]], fut])


def main(out_path: Path) -> None:
    DM = filter_country_and_load_data_from_pickles(
        country_list=[REGION], modules_list=SECTORS
    )
    last = max(
        int(y)
        for y in DM["transport"]["ots"]["passenger_technology-share_new"].col_labels[
            "Years"
        ]
    )
    base = {k: 1 for k in load_lever_config()}
    plan = base | {k: v for g in GOALS.values() for k, v in g.items()}
    run_levers = {"all_lever_1": base, "plan_combined": plan}
    run_levers |= {f"goal_{g}": base | lv for g, lv in GOALS.items()}
    dfs = {name: run(lv, DM) for name, lv in run_levers.items()}

    def split(s_hist: pd.Series, s_goal: pd.Series, scale: float = 1.0) -> dict:
        return {
            "history": series(s_hist[s_hist.index <= last], scale),
            "target": series(s_goal[s_goal.index >= last], scale),
        }

    goals = {}
    for g, tech in [("pv", "PV-roof"), ("wind", "WindOn")]:
        col = f"pow_production-cantonal_{tech}[TWh]"
        # pathway with all four goals: PV output depends on the demand the other goals add
        h, t = dfs["all_lever_1"][col] * 1000, dfs["plan_combined"][col] * 1000
        goals[g] = {
            "lever": next(iter(GOALS[g])),
            "level": GOALS[g][next(iter(GOALS[g]))],
            "curve_unit": "GWh",
            **split(h, t),
            "canton_target": CANTON_TARGETS[g],
            "model_2050": round(float(t[2050]), 1),
            **pace(h, last, 2050, CANTON_TARGETS[g][2050]),
        }
    hist, fut = new_car_alt_share(
        DM, GOALS["cars"]["lever_passenger_technology-share_new"], last
    )
    goals["cars"] = {
        "lever": "lever_passenger_technology-share_new",
        "level": 3,
        "curve_unit": "% of new cars",
        "history": series(hist),
        "target": series(fut),
        "canton_target": CANTON_TARGETS["cars"],
        "canton_target_fleet": CANTON_TARGETS["cars_fleet"],
        "fleet_share_2050_model": round(
            float(fleet_alt_share(dfs["goal_cars"])[2050]), 1
        ),
        # 3 years: the 2020-21 jump would flatter a 5-year window
        **pace(hist, last, 2030, CANTON_TARGETS["cars"][2030], window=3),
    }
    h = renewable_heat_share(dfs["all_lever_1"])
    t = renewable_heat_share(dfs["goal_heating"])
    goals["heating"] = {
        "lever": "lever_heating-technology-fuel",
        "level": 4,
        "curve_unit": "% renewable heat",
        **split(h, t),
        "canton_target": CANTON_TARGETS["heating"],
        "model_2050": round(float(t[2050]), 1),
        **pace(h, last, 2050, CANTON_TARGETS["heating"][2050]),
    }

    p, b = dfs["plan_combined"], dfs["all_lever_1"]

    def target_block(
        model: pd.Series, canton_base, targets: dict, pct: bool = True
    ) -> dict:
        blk = {
            "canton_base": canton_base,
            "model_base": round(float(model[BASE_YEAR]), 1),
        }
        blk["targets_pct" if pct else "targets"] = targets
        blk["plan_model"] = {y: round(float(model[y]), 1) for y in (2030, 2050)}
        if pct:
            blk["plan_change_pct"] = {
                y: round(float(100 * (model[y] / model[BASE_YEAR] - 1)), 1)
                for y in (2030, 2050)
            }
        return blk

    energy_targets = {
        "base_year": BASE_YEAR,
        "final_energy": target_block(
            by_carrier(p).sum(axis=1) * 1000, 3507, {2026: -6, 2030: -11, 2050: -30}
        ),
        "electricity": target_block(
            sum(
                p[c]
                for c in [
                    "bld_energy-demand_electricity[TWh]",
                    "bld_energy-demand_heat-pump[TWh]",
                    "tra_energy-demand-by-fuel_electricity[TWh]",
                    "agr_energy-demand-carrier_electricity[TWh]",
                    "ind_energy-consumption[TWh]",
                ]
            )
            * 1000,
            920,
            {2026: 0, 2030: 0.5, 2050: 10},
        ),
        "renewable_heat": target_block(
            renewable_heat_share(p), 29.7, CANTON_TARGETS["heating"], pct=False
        ),
    }

    # National comparison: same all-lever-1 run for Switzerland, per inhabitant
    DM_ch = filter_country_and_load_data_from_pickles(
        country_list=["Switzerland"], modules_list=SECTORS
    )
    national = {}
    for name, df in [(REGION, dfs["all_lever_1"]), ("Switzerland", run(base, DM_ch))]:
        pop = df["lfs_population_total[inhabitants]"]

        def per_cap(s, pop=pop):
            return series(s / pop, 1e6)  # Mt -> t per inhabitant

        national[name] = {
            "emissions_per_capita_by_sector": {
                "transport": per_cap(
                    df["tra_emissions-CO2e_passenger-land[Mt]"]
                    + df["tra_emissions-CO2e_freight[Mt]"]
                ),
                "buildings": per_cap(df["bld_emissions-CO2e[Mt]"]),
                "agriculture": per_cap(df["agr_emissions-CO2e[Mt]"]),
            },
            "car_fleet_alternative_share": series(fleet_alt_share(df)),
            "renewable_heat_share": series(renewable_heat_share(df)),
        }

    data = {
        "meta": {
            "region": REGION,
            "model_version": version("transition-compass-model"),
            "generated": date.today().isoformat(),
            "hist_last_year": last,
            "sectors_covered": ["buildings", "transport", "agriculture"],
            "sectors_not_covered": ["industry", "forestry", "passenger aviation"],
            "units": {
                "emissions": "kt CO2-eq",
                "energy": "GWh",
                "share": "%",
                "per_capita": "t CO2-eq/inhabitant",
            },
            "notes": [
                "Final energy excludes industry (only its electricity use is known, from "
                "data) and passenger aviation; ambient heat is excluded.",
                "Electricity demand includes industry electricity (data, not modelled).",
                "Renewable heat = heat-pump electricity, wood, solar thermal and district "
                "heating in final energy for space heating and hot water.",
                "Passenger aviation emissions are reported separately, not in the total.",
            ],
        },
        "runs": {name: run_block(run_levers[name], df) for name, df in dfs.items()},
        "goals": goals,
        "energy_targets": energy_targets,
        "national": national,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=1, default=str))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[3] / "schwyz-report" / "report_data.json"
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else default)

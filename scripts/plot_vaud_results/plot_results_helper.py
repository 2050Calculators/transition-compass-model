"""Helpers and direct in-memory data pipeline for the Vaud result notebooks.

Scenario lever settings are read from the Speed-to-Zero frontend
(``examplePathways.ts``) and the current Transition Compass model modules are
run directly for Vaud. No intermediate CSV/Excel files are written or read.
"""

from __future__ import annotations

import re
import warnings
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = SCRIPTS_DIR / "output"

# Typical layout: <workspace>/transition-compass-model/scripts/plot_vaud_results
WORKSPACE_ROOT = SCRIPT_DIR.parents[2]
FRONTEND_PATHWAYS = (
    WORKSPACE_ROOT
    / "speed-to-zero"
    / "frontend"
    / "src"
    / "utils"
    / "examplePathways.ts"
)
FRONTEND_LEVERS = (
    WORKSPACE_ROOT / "speed-to-zero" / "frontend" / "src" / "config" / "levers.ts"
)

COUNTRY = "Vaud"
YEARS_SETTING = [1990, 2025, 2030, 2050, 5]

SCENARIO_TITLES = {
    "BAU": "Past trends",
    "PCV": "Vaud PCV",
    "PCV+": "Vaud PCV+",
    "DLS": "Vaud DLS",
    "Technosolutionism": "Vaud Technosolutionism",
}

_RESULT_CACHE: dict[tuple[str, str, int | None], pd.DataFrame] = {}


def output_path(name: str | Path) -> Path:
    """Return a figure path under ``scripts/output/`` and create its directory."""
    relative = str(name).lstrip("/\\")
    path = OUTPUT_DIR / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def clear_cache() -> None:
    """Clear cached model outputs (useful after changing frontend scenarios)."""
    _RESULT_CACHE.clear()
    _load_frontend_pathways.cache_clear()


@lru_cache(maxsize=1)
def _load_frontend_pathways(
    pathways_path: str = str(FRONTEND_PATHWAYS),
    levers_path: str = str(FRONTEND_LEVERS),
) -> dict[str, dict[str, float]]:
    """Parse the frontend ``ExamplePathways`` definitions."""
    pathways_file = Path(pathways_path)
    levers_file = Path(levers_path)
    if not pathways_file.is_file():
        raise FileNotFoundError(f"Frontend scenario file not found: {pathways_file}")
    if not levers_file.is_file():
        raise FileNotFoundError(f"Frontend levers file not found: {levers_file}")

    levers_text = levers_file.read_text(encoding="utf-8")
    lever_codes = re.findall(r"code:\s*['\"]([^'\"]+)['\"]", levers_text)

    text = pathways_file.read_text(encoding="utf-8")
    titles = list(re.finditer(r"title:\s*['\"]([^'\"]+)['\"]", text))
    scenarios: dict[str, dict[str, float]] = {}
    for index, match in enumerate(titles):
        title = match.group(1)
        end = titles[index + 1].start() if index + 1 < len(titles) else len(text)
        block = text[match.end() : end]
        values_match = re.search(r"values:\s*\{", block)
        if values_match is None:
            continue

        start = values_match.end()
        depth = 1
        cursor = start
        while cursor < len(block) and depth:
            char = block[cursor]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
            cursor += 1
        body = block[start : cursor - 1]

        if "Object.fromEntries" in body:
            values: dict[str, float] = {code: 1 for code in lever_codes}
        else:
            values = {}

        pattern = re.compile(
            r"(?:['\"]([^'\"]+)['\"]|([A-Za-z_][\w-]*))\s*:\s*(-?(?:\d+(?:\.\d*)?|\.\d+))"
        )
        for value_match in pattern.finditer(body):
            key = value_match.group(1) or value_match.group(2)
            raw = value_match.group(3)
            values[key] = float(raw) if "." in raw else int(raw)
        scenarios[title] = values

    return scenarios


def _scenario_values(scenario: str) -> dict[str, float]:
    pathways = _load_frontend_pathways()
    title = SCENARIO_TITLES.get(scenario, scenario)
    if title not in pathways:
        available = ", ".join(sorted(pathways))
        raise KeyError(
            f"Unknown scenario {scenario!r}. Available scenarios: {available}"
        )
    return pathways[title]


def build_lever_config(scenario: str, pkm: int | float | None = None) -> dict:
    """Build a complete lever configuration for a scenario.

    The frontend values are merged over the current default lever config so
    newly added levers are always present. ``pkm`` optionally overrides
    ``lever_pkm`` (legacy ``pop_1/2/3`` transport sensitivity variants).
    """
    from transition_compass_model.model.common.config_loader import load_lever_config

    lever = dict(load_lever_config())
    values = _scenario_values(scenario)
    unknown = sorted(key for key in values if key not in lever)
    if unknown:
        warnings.warn(
            f"Ignoring lever(s) not present in current model config: {', '.join(unknown)}",
            stacklevel=2,
        )
    for key, value in values.items():
        if key in lever:
            lever[key] = value
    if pkm is not None:
        lever["lever_pkm"] = pkm
    return lever


def _run_module(
    module: str, scenario: str, pkm: int | float | None = None
) -> pd.DataFrame:
    """Run a model module for Vaud and return its TPE dataframe."""
    cache_key = (module, scenario, pkm)
    if cache_key in _RESULT_CACHE:
        return _RESULT_CACHE[cache_key]

    from transition_compass_model.model.buildings_module import buildings
    from transition_compass_model.model.common.auxiliary_functions import (
        filter_country_and_load_data_from_pickles,
    )
    from transition_compass_model.model.common.interface_class import Interface
    from transition_compass_model.model.transport_module import transport

    lever = build_lever_config(scenario, pkm=pkm)
    dm_input = filter_country_and_load_data_from_pickles(
        country_list=[COUNTRY], modules_list=module
    )

    if module == "transport":
        dm_tpe, _ = transport(
            lever,
            YEARS_SETTING,
            dm_input["transport"],
            interface=Interface(),
        )
    elif module == "buildings":
        dm_tpe, _ = buildings(
            lever,
            YEARS_SETTING,
            dm_input["buildings"],
            interface=Interface(),
        )
    else:
        raise ValueError(f"Unknown module: {module}")

    df = dm_tpe.write_df()
    _RESULT_CACHE[cache_key] = df
    return df


def get_transport_energy(scenario: str, pkm: int | float | None = None) -> pd.DataFrame:
    """Passenger transport energy demand by fuel [TWh]."""
    df = _run_module("transport", scenario, pkm)
    prefix, suffix = "tra_passenger_energy-demand-by-fuel_", "[TWh]"
    columns = [c for c in df.columns if c.startswith(prefix) and c.endswith(suffix)]
    if not columns:
        raise KeyError("No passenger energy-by-fuel variables found in model output")

    result = pd.DataFrame({"Years": df["Years"].astype(int)})
    for column in columns:
        label = column[len(prefix) : -len(suffix)]
        result[label] = df[column].to_numpy()
    result["total"] = result.iloc[:, 1:].sum(axis=1)
    return result


def get_transport_passenger_emissions(
    scenario: str, pkm: int | float | None = None
) -> pd.DataFrame:
    """Passenger transport direct (scope 1) emissions by mode [Mt CO2eq]."""
    df = _run_module("transport", scenario, pkm)
    mode_columns = {
        "2W": ["tra_emissions-CO2e_passenger_2W[Mt]"],
        "LDV": ["tra_emissions-CO2e_passenger_LDV[Mt]"],
        "bus": ["tra_emissions-CO2e_passenger_bus[Mt]"],
        "rail": [
            "tra_emissions-CO2e_passenger_metrotram[Mt]",
            "tra_emissions-CO2e_passenger_rail[Mt]",
        ],
    }
    result = pd.DataFrame({"Years": df["Years"].astype(int)})
    for label, source_columns in mode_columns.items():
        missing = [c for c in source_columns if c not in df.columns]
        if missing:
            raise KeyError(f"Missing passenger emission variable(s): {missing}")
        result[label] = df[source_columns].sum(axis=1).to_numpy()
    result["total"] = result.iloc[:, 1:].sum(axis=1)
    return result


def get_transport_scope2_emissions(
    scenario: str, pkm: int | float | None = None
) -> pd.DataFrame:
    """Legacy scope-2 series.

    The current transport model is scope-1-only and no longer attributes
    electricity generation emissions back to transport (they are handled by the
    energy module). The previous pipeline's ``tra_emis_scope2*`` files were
    copies of the passenger scope-1 data, so keep that legacy behaviour rather
    than inventing an emission factor.
    """
    return get_transport_passenger_emissions(scenario, pkm=pkm)


def get_transport_freight_emissions(
    scenario: str, pkm: int | float | None = None
) -> pd.DataFrame:
    """Freight transport emissions by mode [Mt CO2]."""
    df = _run_module("transport", scenario, pkm)
    prefix, suffix = "tra_freight_emissions_", "_CO2[Mt]"
    columns = [c for c in df.columns if c.startswith(prefix) and c.endswith(suffix)]
    if not columns:
        raise KeyError("No freight emission variables found in model output")

    result = pd.DataFrame({"Years": df["Years"].astype(int)})
    for column in columns:
        label = column[len(prefix) : -len(suffix)]
        result[label] = df[column].to_numpy()
    result["total"] = result.iloc[:, 1:].sum(axis=1)
    return result


def get_building_energy(scenario: str) -> pd.DataFrame:
    """Buildings energy consumption by fuel [TWh]."""
    df = _run_module("buildings", scenario)
    prefix, suffix = "energy_consumption_", "[TWh]"
    columns = [c for c in df.columns if c.startswith(prefix) and c.endswith(suffix)]
    if not columns:
        raise KeyError("No building energy consumption variables found in model output")

    result = pd.DataFrame({"Years": df["Years"].astype(int)})
    for column in columns:
        label = column[len(prefix) : -len(suffix)]
        result[label] = df[column].to_numpy()
    result["total"] = result.iloc[:, 1:].sum(axis=1)
    return result


def get_building_emissions(scenario: str) -> pd.DataFrame:
    """Buildings scope-1 emissions by fuel [Mt CO2eq]."""
    df = _run_module("buildings", scenario)
    pattern = re.compile(r"^bld_CO2-emissions_([^_]+)\[Mt\]$")
    columns = [c for c in df.columns if pattern.match(c)]
    if not columns:
        raise KeyError("No building emission variables found in model output")

    result = pd.DataFrame({"Years": df["Years"].astype(int)})
    for column in columns:
        label = pattern.match(column).group(1)
        result[label] = df[column].to_numpy()
    result["total"] = result.iloc[:, 1:].sum(axis=1)
    return result


def read_emisisons(
    path: str | None = None,
    *,
    kind: str | None = None,
    scenario: str | None = None,
    pkm: int | float | None = None,
) -> pd.DataFrame:
    """Read result data directly from the model.

    New code should call the explicit ``get_*`` functions above. For
    convenience, the legacy filename-style calls used in the notebooks
    (e.g. ``"../excels/tra_energy_PCV_pop_1.csv"``) are also resolved without
    touching the filesystem.
    """
    if kind is not None:
        if scenario is None:
            raise ValueError("scenario is required when kind is provided")
        dispatch = {
            "tra_energy": get_transport_energy,
            "tra_emis": get_transport_passenger_emissions,
            "tra_emis_scope2": get_transport_scope2_emissions,
            "tra_march_emis": get_transport_freight_emissions,
            "bld_energy": get_building_energy,
            "bld_emis": get_building_emissions,
        }
        try:
            getter = dispatch[kind]
        except KeyError as exc:
            raise ValueError(f"Unknown dataset kind: {kind!r}") from exc
        if kind in {"bld_energy", "bld_emis"}:
            return getter(scenario)
        return getter(scenario, pkm=pkm)

    if path is None:
        raise ValueError("Provide either path=... or kind=..., scenario=...")

    filename = Path(path).name
    patterns = [
        (r"^tra_energy_(?P<scenario>.+?)_pop_(?P<pkm>\d+)\.csv$", "tra_energy"),
        (r"^tra_energy_(?P<scenario>.+?)\.csv$", "tra_energy"),
        (
            r"^tra_emis_scope2(?P<scenario>.+?)_pop_(?P<pkm>\d+)\.csv$",
            "tra_emis_scope2",
        ),
        (r"^tra_emis_scope2_(?P<scenario>.+?)\.csv$", "tra_emis_scope2"),
        (r"^tra_emis_(?P<scenario>.+?)_pop_(?P<pkm>\d+)\.csv$", "tra_emis"),
        (r"^tra_emis_(?P<scenario>.+?)\.csv$", "tra_emis"),
        (r"^tra_march_emis_(?P<scenario>.+?)\.csv$", "tra_march_emis"),
        (r"^bld_energy_(?P<scenario>.+?)\.csv$", "bld_energy"),
        (r"^bld_emis_(?P<scenario>.+?)\.csv$", "bld_emis"),
    ]
    for pattern, dataset_kind in patterns:
        match = re.match(pattern, filename)
        if match:
            groups = match.groupdict()
            variant = int(groups["pkm"]) if groups.get("pkm") else None
            return read_emisisons(
                kind=dataset_kind,
                scenario=groups["scenario"],
                pkm=variant,
            )
    raise ValueError(f"Could not map legacy result filename to model data: {path}")


def compute_cumsum_bis(PCV_interp, BAU_interp, year_start=2023):
    PCV_interp.loc[PCV_interp["Years"] == year_start, "cumsum"] = 0
    BAU_interp.loc[BAU_interp["Years"] == year_start, "cumsum"] = 0
    PCV_interp.loc[PCV_interp["Years"] > year_start, "cumsum"] = PCV_interp.loc[
        PCV_interp["Years"] > year_start, "total"
    ].cumsum()
    BAU_interp.loc[BAU_interp["Years"] > year_start, "cumsum"] = BAU_interp.loc[
        BAU_interp["Years"] > year_start, "total"
    ].cumsum()
    return PCV_interp, BAU_interp


def create_objectif_df(BAU):
    objectif = pd.DataFrame()
    objectif["Years"] = [2023, 2030, 2040, 2050]
    objectif["total"] = [
        BAU.loc[BAU["Years"] == 2023, "total"].item(),
        BAU.loc[BAU["Years"] == 1990, "total"].item() * (1 - 0.25),
        BAU.loc[BAU["Years"] == 1990, "total"].item() * (1 - 0.577),
        0,
    ]
    return objectif


def plot_projection(
    PCV,
    PCV_stat,
    PCV_martin,
    BAU,
    BAU_stat,
    BAU_martin,
    DLS,
    objectifs=None,
    ylabel="Émissions territoriales (tCO₂eq)",
    col_to_plot="total",
    name_to_save="",
):
    # Envelopes
    pcv_models = pd.concat(
        [PCV[col_to_plot], PCV_stat[col_to_plot], PCV_martin[col_to_plot]], axis=1
    )

    bau_models = pd.concat(
        [BAU[col_to_plot], BAU_stat[col_to_plot], BAU_martin[col_to_plot]], axis=1
    )

    pcv_min = pcv_models.min(axis=1)
    pcv_max = pcv_models.max(axis=1)

    bau_min = bau_models.min(axis=1)
    bau_max = bau_models.max(axis=1)

    plt.figure(figsize=(10, 6))
    # BAU
    plt.fill_between(BAU["Years"], bau_min, bau_max, alpha=0.2, color="tab:blue")

    plt.plot(BAU["Years"], BAU[col_to_plot], lw=2.5, color="tab:blue", label="BAU")

    plt.plot(
        BAU_stat["Years"],
        BAU_stat[col_to_plot],
        "--",
        lw=1.5,
        color="tab:blue",
        alpha=0.6,
        label="_nolegend_",
    )

    plt.plot(
        BAU_martin["Years"],
        BAU_martin[col_to_plot],
        ":",
        lw=2,
        color="tab:blue",
        alpha=0.6,
        label="_nolegend_",
    )

    # PCV
    plt.fill_between(PCV["Years"], pcv_min, pcv_max, alpha=0.2, color="tab:orange")

    plt.plot(PCV["Years"], PCV[col_to_plot], lw=2.5, color="tab:orange", label="PCV")

    plt.plot(
        PCV_stat["Years"],
        PCV_stat[col_to_plot],
        "--",
        lw=1.5,
        color="tab:orange",
        alpha=0.6,
        label="_nolegend_",
    )

    plt.plot(
        PCV_martin["Years"],
        PCV_martin[col_to_plot],
        ":",
        lw=2,
        color="tab:orange",
        alpha=0.6,
        label="_nolegend_",
    )

    # DLS
    plt.plot(DLS["Years"], DLS[col_to_plot], color="tab:green", lw=2.5, label="DLS")
    plt.plot(
        DLS.loc[DLS["Years"] <= 2023, "Years"],
        DLS.loc[DLS["Years"] <= 2023, col_to_plot],
        color="tab:grey",
        lw=2.5,
        label="Historique",
    )
    if objectifs:
        objectif_df = create_objectif_df(BAU)
        # Objectifs
        plt.plot(
            objectif_df["Years"],
            objectif_df[col_to_plot],
            "k--",
            lw=2,
            label="Objectifs",
        )

    plt.legend(fontsize=14)
    plt.xlabel("Années", fontsize=18)
    plt.ylabel(ylabel, fontsize=18)
    plt.ylim(0)
    plt.legend(fontsize=12, ncol=2)
    plt.tick_params(axis="both", labelsize=14)
    plt.grid(True)

    plt.savefig(output_path(name_to_save))
    plt.show()


def create_objectif_df_buildings(BAU):
    objectif = pd.DataFrame()
    objectif["Years"] = [2023, 2030, 2040, 2050]
    objectif["total"] = [
        BAU.loc[BAU["Years"] == 2023, "total"].item(),
        BAU.loc[BAU["Years"] == 1990, "total"].item() * (1 - 0.65),
        BAU.loc[BAU["Years"] == 1990, "total"].item() * (1 - 0.82),
        0,
    ]
    return objectif


def create_objectif_df_transport(BAU):
    objectifs = pd.DataFrame()
    objectifs["Years"] = [2023, 2030, 2040, 2050]
    objectifs["total"] = [
        BAU.loc[BAU["Years"] == 2023, "total"].item(),
        BAU.loc[BAU["Years"] == 1990, "total"].item() * (1 - 0.25),
        BAU.loc[BAU["Years"] == 1990, "total"].item() * (1 - 0.57),
        0,
    ]
    return objectifs


def compute_perc_diff(BAU, year_ref):
    diff_perc = (
        (
            BAU.loc[BAU["Years"] == year_ref, "total"].item()
            - BAU.loc[BAU["Years"] == 1990, "total"].item()
        )
        / BAU.loc[BAU["Years"] == 1990, "total"].item()
        * 100
    )
    print(diff_perc)


def plot_scenar_normal(dict_df, objectifs, y_label, col_to_plot="total", plot_name=""):
    colors = {
        "PCV": "tab:orange",
        "PCV+": "tab:red",
        "BAU": "tab:blue",
        "DLS": "tab:green",
    }

    plt.figure(figsize=(10, 6))

    # Boucle sur tous les scénarios
    for scenario, df in dict_df.items():
        plt.plot(
            df["Years"],
            df[col_to_plot],
            label=scenario,
            color=colors.get(scenario, None),
        )

    # Objectifs
    if isinstance(objectifs, pd.DataFrame):
        plt.plot(
            objectifs["Years"],
            objectifs[col_to_plot],
            "k--",
            lw=2,
            label="Objectifs",
        )

    # Historique (prise depuis BAU)
    if "BAU" in dict_df:
        df_hist = dict_df["BAU"]
        plt.plot(
            df_hist.loc[df_hist["Years"] <= 2023, "Years"],
            df_hist.loc[df_hist["Years"] <= 2023, col_to_plot],
            color="tab:grey",
            lw=2.5,
            label="Historique",
        )

    plt.xlabel("Années", fontsize=20)
    plt.ylabel(y_label, fontsize=20)
    plt.ylim(0)
    plt.legend(fontsize=18)
    plt.tick_params(axis="both", labelsize=16)
    plt.grid(True)

    plt.savefig(output_path(plot_name))
    plt.show()

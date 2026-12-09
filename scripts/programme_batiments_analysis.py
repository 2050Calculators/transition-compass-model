"""Descriptive analysis of the Programme Bâtiments payments, for one focus canton.

Source: the yearly Excel reports of the Programme Bâtiments (2017-2025), downloaded from
https://www.leprogrammebatiments.ch/fr/meta/publications-et-photos/rapports-et-statistiques/
and stored in
_database/pre_processing/buildings/Switzerland/data/programme_batiment/<year>.xlsx

Only PAYMENTS (versements) are used. A project shows up first as a commitment
(engagement) and later as a payment, so using both would count it twice.
Each file holds the payments made in that calendar year.

The data are read into DataMatrix objects (all cantons + Switzerland, 2017-2025) and
plotted to one HTML report per entry of REPORTS (focus canton, language): every canton
as a thin grey line, the focus canton highlighted, Switzerland as a thick dark line,
plus a ranking of the 2021-2025 average. Currently Fribourg in French and Schwyz in
German; display texts are in programme_batiments_texts.toml.

This is a descriptive analysis: nothing here feeds the model.

Run from the repository root:
    uv run python scripts/programme_batiments_analysis.py
"""

import os
import re
import sys
import tomllib
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from transition_compass_model._database.pre_processing.constants import CANTONS_NAME
from transition_compass_model._database.pre_processing.params import country_list
from transition_compass_model.model.common.data_matrix_class import DataMatrix

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
BLD_CH_DIR = os.path.join(
    REPO,
    "transition_compass_model/_database/pre_processing/buildings/Switzerland",
)
PB_DIR = os.path.join(BLD_CH_DIR, "data/programme_batiment")
STOCK_FILE = os.path.join(
    BLD_CH_DIR, "data/bld_nb-buildings_2010_2025_swiss_stat.pickle"
)
OUT_DIR = os.path.join(HERE, "output/programme_batiments")

# renovation_CH imports "get_data_functions.utils", so its parent folder must be on the path
sys.path.insert(0, BLD_CH_DIR)
import transition_compass_model._database.pre_processing.buildings.Switzerland.get_data_functions.renovation_CH as renov  # noqa: E402

YEARS = list(range(2017, 2026))
RANK_YEARS = list(range(2021, 2026))  # period averaged in the ranking bar charts
CH = "Switzerland"
CANTONS = country_list  # 26 cantons + Switzerland
NAME_TO_ACR = {c: CANTONS_NAME["name_to_accronym"][c] for c in CANTONS}
ACR_TO_NAME = {a: c for c, a in NAME_TO_ACR.items()}

BLD_TYPES = ["sfh", "mfh", "nonres"]
WHOLE_BLD = ["cecb-class-gain", "heat-demand-gain", "minergie", "cecb-complete"]
HEAT_PUMPS = ["hp-air-water", "hp-ground"]
CODE_TO_MEASURE = {
    "M-01": "insulation",
    "M-02": "wood-log",
    "M-03": "wood-auto",
    "M-04": "wood-auto",
    "M-05": "hp-air-water",
    "M-06": "hp-ground",
    "M-07": "dh-connection",
    "M-08": "solar-thermal",
    "M-09": "ventilation",
    "M-10": "cecb-class-gain",
    "M-11": "heat-demand-gain",
    "M-12": "minergie",
    "M-13": "cecb-complete",
    "M-14": "bonus",
    "M-15": "bonus",
    "M-16": "new-construction",
    "M-17": "new-construction",
}
# Row labels of the per-canton summary table (sheet 1) -> measure area
DOMAINS = {
    "dont isolation thermique": "insulation",
    "dont installations techniques": "heating-systems",
    "dont rénovation du système": "whole-building",
    "dont nouvelle construction": "new-construction",
    "dont approvisionnement en chaleur": "dh-networks",
    "dont mesures indirectes": "indirect",  # codespell:ignore
}

# Reports to write: (focus canton, language). Display texts per language live in
# programme_batiments_texts.toml; the DataMatrices keep the English labels.
REPORTS = [("Fribourg", "fr"), ("Schwyz", "de")]
TEXTS_FILE = os.path.join(HERE, "programme_batiments_texts.toml")


class Texts:
    """Display texts of one language, with the focus canton filled in."""

    def __init__(self, lang: str, focus: str):
        with open(TEXTS_FILE, "rb") as f:
            texts = tomllib.load(f)[lang]
        self.lang = lang
        self.focus = focus
        self._t = texts
        self.bld = texts["bld"]
        self.measures = texts["measures"]
        self.elements = texts["elements"]
        self.domains = texts["domains"]
        self._cantons = texts["cantons"]

    def canton(self, name: str) -> str:
        return self._cantons.get(name, name)

    def __getitem__(self, key: str) -> str:
        return self._t[key].format(
            focus=self.canton(self.focus),
            ch=self.canton(CH),
            y0=YEARS[0],
            y1=YEARS[-1],
            r0=RANK_YEARS[0],
            r1=RANK_YEARS[-1],
        )

    def number(self, x: float) -> str:
        """Integer with the thousands separator of the language."""
        return f"{x:,.0f}".replace(",", self._t["separators"][1])


# Colours: reference categorical palette (dataviz skill), fixed order, never cycled
SERIES = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
COLOR_FOCUS = SERIES[0]
COLOR_CH = "#191919"
COLOR_OTHER = "#c4c4c4"
TEXT_SECONDARY = "#666666"


# -----------------------------------------------------------------------------
# Reading the Excel files
# -----------------------------------------------------------------------------
def _read_sheet(year: int, sheet: str) -> pd.DataFrame:
    path = os.path.join(PB_DIR, f"{year}.xlsx")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # openpyxl print-area warning
        return pd.read_excel(path, sheet_name=sheet, header=None)


def _detail_sheet_name(year: int) -> str:
    # 2017-2020: one analysis sheet; 2021+: analysis split into summary and details
    return "2. Analyse (versements)" if year <= 2020 else "2.2 Détails (versements)"


def _block_info(block: str) -> tuple[str | None, str, str]:
    """Map a block label (e.g. 'NOMBRE D'IMMEUBLES COLLECTIFS') to
    (quantity, building type, insulated element)."""
    bld = "all"
    if "MAISONS INDIVIDUELLES" in block:
        bld = "sfh"
    elif "IMMEUBLES COLLECTIFS" in block:
        bld = "mfh"
    elif "NON HABITAT" in block:
        bld = "nonres"
    element = "all"
    if block.startswith("VERSEMENTS"):
        quantity = "chf"
    elif block.startswith("NOMBRE D") and bld != "all":
        quantity = "count"
    elif block.startswith("M2"):
        quantity = "m2-element"
        element = (
            "roof" if "TOITURE" in block else "facade" if "FAÇADE" in block else "other"
        )
    elif block.startswith("SURFACES DE RÉFÉRENCE"):
        quantity = "m2-sre"
    elif block.startswith("DONNÉE QUANTITATIVE"):
        quantity = "kw"
    else:
        quantity = None  # e.g. indirect measures, district-heating MWh: not used
    return quantity, bld, element


BLOCK_PREFIXES = ("VERSEMENTS", "NOMBRE", "M2", "SURFACES", "DONNÉE", "QUANTITÉS")


def read_detail_sheet(year: int) -> pd.DataFrame:
    """Read the detailed payments sheet of one year into a long table.

    Both layouts (2017-2020 and 2021+) are made of blocks: a block label such as
    'NOMBRE DE MAISONS INDIVIDUELLES', a header row with 'N°', 'Unité' and the canton
    acronyms, then one row per measure. Rows are found by their labels.

    Measures of the old programme (2010-2016 commitments paid after 2017) are kept only
    for insulation, where they have the same meaning as M-01. The other old measures
    are not comparable (different units) and are small after 2017.

    Returns columns: year, quantity, bld, element, measure, gain, canton, value.
    """
    df = _read_sheet(year, _detail_sheet_name(year))
    records = []
    header = None
    block = ""
    for _, row in df.iterrows():
        row = row.tolist()
        first = row[0] if isinstance(row[0], str) else ""
        if first.startswith("Tableau"):
            header, block = None, ""
            continue
        if "N°" in row and "CH" in row:
            header = row
            continue
        if first.startswith(BLOCK_PREFIXES):
            block = first
        if header is None or not block:
            continue
        code = row[header.index("N°")]
        unit = row[header.index("Unité")]
        if not isinstance(code, str) or not isinstance(unit, str):
            continue
        quantity, bld, element = _block_info(block)
        if quantity is None:
            continue
        if "Mesure" in header:
            label = str(row[header.index("Mesure")])
        else:  # 2021+ insulation table: no 'Mesure' column, the domain names it
            label = str(row[header.index("Domaine de mesures")])  # codespell:ignore
        if code in CODE_TO_MEASURE:
            measure = CODE_TO_MEASURE[code]
        elif code == "-" and label.startswith(("Isolation", "Fenêtres")):
            measure = "insulation"  # old programme, paid after 2017
        else:
            continue
        if quantity == "kw" and not unit.startswith("kW"):
            continue  # log heating and ventilation report counts, not kW
        gain = re.search(r"\+\s*(\d)\s*catégorie", label)
        gain = int(gain.group(1)) if gain else 0
        for acr in [a for a in header if a in ACR_TO_NAME]:
            value = pd.to_numeric(row[header.index(acr)], errors="coerce")
            records.append(
                (year, quantity, bld, element, measure, gain, ACR_TO_NAME[acr], value)
            )
    out = pd.DataFrame(
        records,
        columns=[
            "year",
            "quantity",
            "bld",
            "element",
            "measure",
            "gain",
            "canton",
            "value",
        ],
    )
    out["value"] = out["value"].fillna(0.0)
    missing = set(CANTONS) - set(out["canton"])
    if missing:
        raise ValueError(f"{year}: cantons not found in detail sheet: {missing}")
    return out


def read_summary_sheet(year: int) -> pd.DataFrame:
    """Read the per-canton summary of sheet '1. Versements': total CHF paid in the year,
    the share of each measure area and the number of inhabitants.

    Returns columns: year, canton, variable, value (CHF, or persons for inhabitants).
    """
    df = _read_sheet(year, "1. Versements")
    header = None
    records = []
    for _, row in df.iterrows():
        row = row.tolist()
        # labels sit in the first or the second column depending on the year
        first = next((x for x in row[:2] if isinstance(x, str)), "")
        if "CH" in row and "ZH" in row and header is None:
            header = row
            continue
        if header is None:
            continue
        if first == f"Versements {year}":
            variable = "total"
        elif first.startswith("dont"):
            variable = next(
                (v for k, v in DOMAINS.items() if first.lower().startswith(k)), None
            )
        elif first.startswith("Nombre d'habitants"):
            variable = "inhabitants"
        else:
            continue
        if variable is None:
            continue
        for acr in [a for a in header if a in ACR_TO_NAME]:
            value = float(pd.to_numeric(row[header.index(acr)], errors="coerce"))
            records.append((year, ACR_TO_NAME[acr], variable, value))
        if variable == "inhabitants":
            break  # end of the per-canton table
    out = pd.DataFrame(records, columns=["year", "canton", "variable", "value"])
    wide = out.pivot(index="canton", columns="variable", values="value")
    # shares -> CHF; inhabitants are given in thousands
    for domain in DOMAINS.values():
        wide[domain] = wide[domain] * wide["total"]
    wide["inhabitants"] = wide["inhabitants"] * 1000
    long = wide.reset_index().melt(id_vars="canton", var_name="variable")
    long["year"] = year
    return long


# -----------------------------------------------------------------------------
# DataMatrices
# -----------------------------------------------------------------------------
def _to_dm(df: pd.DataFrame, var: str, unit: str, cat_cols: list[str]) -> DataMatrix:
    """Long table (canton, year, cat_cols..., value) -> DataMatrix, missing = 0."""
    df = df.groupby(["canton", "year", *cat_cols], as_index=False)["value"].sum()
    col_labels = {"Country": CANTONS, "Years": YEARS, "Variables": [var]}
    for i, c in enumerate(cat_cols):
        col_labels[f"Categories{i + 1}"] = sorted(df[c].astype(str).unique())
    dm = DataMatrix(col_labels=col_labels, units={var: unit})
    dm.array[...] = 0.0
    idx = dm.idx
    for rec in df.itertuples(index=False):
        rec = rec._asdict()
        pos = (idx[rec["canton"]], idx[rec["year"]], idx[var])
        pos += tuple(idx[str(rec[c])] for c in cat_cols)
        dm.array[pos] = rec["value"]
    return dm


def build_datamatrices() -> dict[str, DataMatrix]:
    detail = pd.concat([read_detail_sheet(y) for y in YEARS], ignore_index=True)
    summary = pd.concat([read_summary_sheet(y) for y in YEARS], ignore_index=True)

    def q(name):
        return detail[detail["quantity"] == name]

    dms = {
        # number of buildings and CHF, by measure x building type
        "count": _to_dm(q("count"), "pb_nb-bld", "number", ["measure", "bld"]),
        "chf": _to_dm(q("chf"), "pb_payments", "CHF", ["measure", "bld"]),
        # insulated element area, by element
        "area": _to_dm(q("m2-element"), "pb_insulated-area", "m2", ["element"]),
        # heated floor area (SRE) of whole-building renovations
        "sre": _to_dm(q("m2-sre"), "pb_sre", "m2", ["measure"]),
        # installed heating power
        "kw": _to_dm(q("kw"), "pb_heating-power", "kW", ["measure"]),
        # buildings with a class gain (M-10, M-11), by gain (+2 ... +6)
        "gain": _to_dm(
            q("count")[q("count")["gain"] > 0].assign(
                gain=lambda d: "+" + d["gain"].astype(str)
            ),
            "pb_nb-bld-class-gain",
            "number",
            ["gain"],
        ),
        # totals per measure area (sheet 1)
        "domain": _to_dm(
            summary[summary["variable"].isin(DOMAINS.values())].rename(
                columns={"variable": "domain"}
            ),
            "pb_payments-domain",
            "CHF",
            ["domain"],
        ),
        "pop": _to_dm(
            summary[summary["variable"] == "inhabitants"],
            "lfs_population",
            "inhabitants",
            [],
        ),
        "total": _to_dm(
            summary[summary["variable"] == "total"], "pb_payments-total", "CHF", []
        ),
    }

    # Building stock (single-family / apartment buildings), Swiss Stats, cached pickle
    dm_stock = renov.extract_number_of_buildings_v2(STOCK_FILE)
    dm_stock.filter({"Years": YEARS, "Country": CANTONS}, inplace=True)
    dm_stock.rename_col(
        ["single-family-households", "multi-family-households"],
        ["sfh", "mfh"],
        dim="Categories1",
    )
    dms["stock"] = dm_stock
    return dms


# -----------------------------------------------------------------------------
# Indicators: DataMatrix -> DataFrame (index = years, columns = cantons)
# -----------------------------------------------------------------------------
def _frame(arr: np.ndarray, dm: DataMatrix) -> pd.DataFrame:
    """(Country, Years) array -> DataFrame with years as index, cantons as columns.
    Labels come from the DataMatrix: its country order is not always country_list
    (e.g. the building stock is sorted alphabetically)."""
    df = pd.DataFrame(
        arr.T, index=dm.col_labels["Years"], columns=dm.col_labels["Country"]
    )
    return df.loc[YEARS, CANTONS]


def _sum(dm: DataMatrix, cats1=None, cats2=None) -> pd.DataFrame:
    """Sum a DataMatrix over the selected categories -> years x cantons."""
    arr = dm.array[:, :, 0, ...]
    if arr.ndim >= 3:
        sel1 = [dm.idx[c] for c in (cats1 or dm.col_labels["Categories1"])]
        arr = arr[:, :, sel1, ...].sum(axis=2)
    if arr.ndim == 3:
        sel2 = [dm.idx[c] for c in (cats2 or dm.col_labels["Categories2"])]
        arr = arr[:, :, sel2].sum(axis=2)
    return _frame(arr, dm)


def _ratio(num: pd.DataFrame, den: pd.DataFrame, factor: float = 1.0) -> pd.DataFrame:
    return (num / den.where(den > 0)) * factor


def _measures(dm: DataMatrix, wanted: list[str]) -> list[str]:
    return [m for m in wanted if m in dm.col_labels["Categories1"]]


def compute_indicators(dms: dict[str, DataMatrix]) -> dict:
    count, chf, stock = dms["count"], dms["chf"], dms["stock"]
    renovated = ["insulation", *WHOLE_BLD]
    stock_res = _sum(stock, ["sfh", "mfh"])
    ind = {}

    # 1. Renovation rate (insulation + whole-building, bonuses excluded), % of stock
    for bld in ["sfh", "mfh"]:
        ind[f"renovation-rate_{bld}"] = _ratio(
            _sum(count, _measures(count, renovated), [bld]),
            _sum(stock, [bld]),
            100,
        )

    # 2. Insulated area: façade share of all insulated element area
    area = dms["area"]
    ind["facade-share"] = _ratio(_sum(area, ["facade"]), _sum(area), 100)

    # 4. Heating systems, single-family + apartment buildings, % of residential stock
    heating = {
        "heat-pumps": HEAT_PUMPS,
        "wood": ["wood-log", "wood-auto"],
        "dh-connection": ["dh-connection"],
        "solar-thermal": ["solar-thermal"],
    }
    for key, measures in heating.items():
        ind[f"heating_{key}"] = _ratio(
            _sum(count, _measures(count, measures), ["sfh", "mfh"]), stock_res, 100
        )

    # 5. Money: CHF per inhabitant
    ind["chf-per-inhabitant"] = _ratio(_sum(dms["total"]), _sum(dms["pop"]))

    # 6. Money per unit
    for key, measures in {
        "insulation": ["insulation"],
        "heat-pumps": HEAT_PUMPS,
        "whole-building": WHOLE_BLD,
    }.items():
        ms = _measures(count, measures)
        ind[f"chf-per-bld_{key}"] = _ratio(_sum(chf, ms), _sum(count, ms))
    ind["chf-per-m2_insulation"] = _ratio(_sum(chf, ["insulation"]), _sum(area))
    kw = dms["kw"]
    ind["chf-per-kw_heat-pumps"] = _ratio(
        _sum(chf, HEAT_PUMPS), _sum(kw, _measures(kw, HEAT_PUMPS))
    )
    return ind


# -----------------------------------------------------------------------------
# Plots
# -----------------------------------------------------------------------------
LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Inter, Helvetica, Arial, sans-serif", size=13, color="#191919"),
    hoverlabel=dict(font_size=12),
    margin=dict(l=70, r=30, t=80, b=50),
)


def _layout(t: Texts, **kwargs) -> dict:
    return dict(**LAYOUT, separators=t["separators"], **kwargs)


def _style_axes(fig):
    fig.update_xaxes(showgrid=False, linecolor="#d0d0d0", ticks="outside", dtick=1)
    fig.update_yaxes(gridcolor="#ececec", zerolinecolor="#d0d0d0", rangemode="tozero")


def fig_cantons(
    t: Texts, df: pd.DataFrame, title: str, ytitle: str, fmt: str = ".2f"
) -> go.Figure:
    """All cantons as lines (focus canton and Switzerland highlighted), plus a ranking
    of the RANK_YEARS average."""
    focus = t.focus
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.62, 0.38],
        horizontal_spacing=0.12,
        subplot_titles=("", t["average"]),
    )
    others = [c for c in df.columns if c not in (focus, CH)]
    for i, canton in enumerate(others):
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[canton],
                name=t["others"],
                legendgroup="others",
                showlegend=i == 0,
                mode="lines",
                line=dict(color=COLOR_OTHER, width=1.2),
                customdata=[t.canton(canton)] * len(df),
                hovertemplate=f"%{{customdata}}<br>%{{x}}: %{{y:{fmt}}}<extra></extra>",
            ),
            row=1,
            col=1,
        )
    for canton, color in [(CH, COLOR_CH), (focus, COLOR_FOCUS)]:
        name = t.canton(canton)
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[canton],
                name=name,
                mode="lines+markers",
                line=dict(color=color, width=3),
                marker=dict(size=8, line=dict(color="white", width=2)),
                hovertemplate=f"{name}<br>%{{x}}: %{{y:{fmt}}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    avg = df.loc[RANK_YEARS].mean(skipna=True).dropna().sort_values()
    colors = [
        COLOR_FOCUS if c == focus else COLOR_CH if c == CH else COLOR_OTHER
        for c in avg.index
    ]
    fig.add_trace(
        go.Bar(
            x=avg.values,
            y=[NAME_TO_ACR[c] for c in avg.index],
            orientation="h",
            marker=dict(color=colors, line=dict(color="white", width=1)),
            customdata=[t.canton(c) for c in avg.index],
            hovertemplate=f"%{{customdata}}: %{{x:{fmt}}}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.update_layout(
        **_layout(
            t,
            title=dict(text=title),
            height=620,
            legend=dict(orientation="h", y=1.08, x=0, xanchor="left"),
        )
    )
    _style_axes(fig)
    fig.update_yaxes(title_text=ytitle, row=1, col=1)
    fig.update_xaxes(title_text=ytitle, dtick=None, row=1, col=2)
    fig.update_yaxes(tickfont=dict(size=10), gridcolor="rgba(0,0,0,0)", row=1, col=2)
    return fig


def fig_stacked(
    t: Texts,
    series: dict[str, pd.Series],
    title: str,
    ytitle: str,
    fmt: str = ",.0f",
) -> go.Figure:
    """Stacked bars per year for the focus canton (one bar segment per series).
    Series that are zero in every year are left out; the colour stays tied to the
    series position, so a series keeps its colour whatever else is shown."""
    fig = go.Figure()
    for i, (label, s) in enumerate(series.items()):
        if not s.abs().sum():
            continue
        fig.add_trace(
            go.Bar(
                x=s.index,
                y=s.values,
                name=label,
                marker=dict(color=SERIES[i], line=dict(color="white", width=2)),
                hovertemplate=f"{label}<br>%{{x}}: %{{y:{fmt}}}<extra></extra>",
            )
        )
    fig.update_layout(
        **_layout(
            t,
            barmode="stack",
            title=dict(text=title),
            height=480,
            yaxis_title=ytitle,
            legend=dict(
                orientation="h", y=-0.15, x=0, xanchor="left", traceorder="normal"
            ),
        )
    )
    _style_axes(fig)
    return fig


def fig_class_gain(t: Texts, dm_gain: DataMatrix) -> go.Figure:
    """Share of buildings by class gain (M-10 + M-11), 2017-2025 total, focus vs CH."""
    gains = dm_gain.col_labels["Categories1"]
    fig = go.Figure()
    for canton in [t.focus, CH]:
        tot = dm_gain.array[dm_gain.idx[canton], :, 0, :].sum(axis=0)
        n = tot.sum()
        name = t.canton(canton)
        fig.add_trace(
            go.Bar(
                x=[f"{g} {t['classes_word']}" for g in gains],
                y=tot / n * 100 if n else tot,
                name=f"{name} (n = {t.number(n)} {t['buildings_word']})",
                marker=dict(
                    color=COLOR_FOCUS if canton == t.focus else COLOR_CH,
                    line=dict(color="white", width=2),
                ),
                customdata=tot,
                hovertemplate=(
                    f"{name}<br>%{{x}}: %{{y:.1f}} %"
                    f"<br>%{{customdata:,.0f}} {t['buildings_word']}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        **_layout(
            t,
            barmode="group",
            title=dict(text=t["f_gain"]),
            height=460,
            yaxis_title=t["ax_gain"],
            legend=dict(orientation="h", y=1.1, x=0, xanchor="left"),
        )
    )
    _style_axes(fig)
    fig.update_xaxes(dtick=None)
    return fig


def build_figures(
    dms: dict[str, DataMatrix], ind: dict, t: Texts
) -> list[tuple[str, str, list]]:
    """Return report sections: (heading, explanation, [figures])."""
    count, chf, area, kw = dms["count"], dms["chf"], dms["area"], dms["kw"]

    def focus(dm, cats1, cats2=None) -> pd.Series:
        return _sum(dm, cats1, cats2)[t.focus]

    sections = []

    # 1. Renovation rate
    sections.append(
        (
            t["s1_head"],
            t["s1_text"],
            [
                fig_cantons(
                    t, ind["renovation-rate_sfh"], t["f_rate_sfh"], t["ax_pct_bld"]
                ),
                fig_cantons(
                    t, ind["renovation-rate_mfh"], t["f_rate_mfh"], t["ax_pct_bld"]
                ),
                fig_stacked(
                    t,
                    {t.bld[b]: focus(count, ["insulation"], [b]) for b in BLD_TYPES},
                    t["f_ins_count"],
                    t["ax_bld"],
                ),
            ],
        )
    )

    # 2. Insulation depth
    sections.append(
        (
            t["s2_head"],
            t["s2_text"],
            [
                fig_stacked(
                    t,
                    {
                        t.elements[e]: focus(area, [e])
                        for e in ["roof", "facade", "other"]
                    },
                    t["f_area"],
                    t["ax_m2_element"],
                ),
                fig_cantons(
                    t, ind["facade-share"], t["f_facade"], t["ax_pct_area"], ".1f"
                ),
            ],
        )
    )

    # 3. Whole-building renovations
    sections.append(
        (
            t["s3_head"],
            t["s3_text"],
            [
                fig_stacked(
                    t,
                    {
                        t.measures[m]: focus(count, [m])
                        for m in _measures(count, WHOLE_BLD)
                    },
                    t["f_whole"],
                    t["ax_bld"],
                ),
                fig_class_gain(t, dms["gain"]),
            ],
        )
    )

    # 4. Heating systems
    heat_measures = _measures(
        count,
        [
            "hp-air-water",
            "hp-ground",
            "wood-auto",
            "wood-log",
            "dh-connection",
            "solar-thermal",
        ],
    )
    sections.append(
        (
            t["s4_head"],
            t["s4_text"],
            [
                fig_cantons(t, ind["heating_heat-pumps"], t["f_hp"], t["ax_pct_bld"]),
                fig_cantons(
                    t, ind["heating_wood"], t["f_wood"], t["ax_pct_bld"], ".3f"
                ),
                fig_cantons(
                    t, ind["heating_dh-connection"], t["f_dh"], t["ax_pct_bld"], ".3f"
                ),
                fig_cantons(
                    t,
                    ind["heating_solar-thermal"],
                    t["f_solar"],
                    t["ax_pct_bld"],
                    ".3f",
                ),
                fig_stacked(
                    t,
                    {t.measures[m]: focus(count, [m]) for m in heat_measures},
                    t["f_heat_count"],
                    t["ax_bld"],
                ),
                fig_stacked(
                    t,
                    {
                        t.measures[m]: focus(kw, [m])
                        for m in _measures(kw, heat_measures)
                    },
                    t["f_heat_kw"],
                    "kW",
                ),
            ],
        )
    )

    # 5. Money, totals
    sections.append(
        (
            t["s5_head"],
            t["s5_text"],
            [
                fig_cantons(
                    t, ind["chf-per-inhabitant"], t["f_chf_inh"], t["ax_chf_inh"], ".1f"
                ),
                fig_stacked(
                    t,
                    {
                        t.domains[d]: focus(dms["domain"], [d]) / 1e6
                        for d in DOMAINS.values()
                    },
                    t["f_chf_domain"],
                    t["ax_mchf"],
                    ",.2f",
                ),
                fig_stacked(
                    t,
                    {t.bld[b]: focus(chf, None, [b]) / 1e6 for b in BLD_TYPES},
                    t["f_chf_bld"],
                    t["ax_mchf"],
                    ",.2f",
                ),
            ],
        )
    )

    # 6. Money per unit
    sections.append(
        (
            t["s6_head"],
            t["s6_text"],
            [
                fig_cantons(
                    t,
                    ind["chf-per-bld_insulation"],
                    t["f_unit_ins_bld"],
                    t["ax_chf_bld"],
                    ",.0f",
                ),
                fig_cantons(
                    t,
                    ind["chf-per-m2_insulation"],
                    t["f_unit_ins_m2"],
                    t["ax_chf_m2"],
                    ".1f",
                ),
                fig_cantons(
                    t,
                    ind["chf-per-bld_heat-pumps"],
                    t["f_unit_hp_bld"],
                    t["ax_chf_bld"],
                    ",.0f",
                ),
                fig_cantons(
                    t,
                    ind["chf-per-kw_heat-pumps"],
                    t["f_unit_hp_kw"],
                    t["ax_chf_kw"],
                    ",.0f",
                ),
                fig_cantons(
                    t,
                    ind["chf-per-bld_whole-building"],
                    t["f_unit_whole_bld"],
                    t["ax_chf_bld"],
                    ",.0f",
                ),
            ],
        )
    )
    return sections


def write_report(sections, t: Texts, path: str):
    parts = [
        f"<!doctype html><html lang='{t.lang}'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>{t['html_title']}</title>",
        "<style>body{font-family:Inter,Helvetica,Arial,sans-serif;max-width:1200px;"
        "margin:2rem auto;padding:0 1rem;color:#191919}"
        "h1{font-size:1.6rem}h2{font-size:1.25rem;margin-top:3rem}"
        f"p{{color:{TEXT_SECONDARY};max-width:75ch;line-height:1.5}}</style>",
        "</head><body>",
        f"<h1>{t['h1']}</h1>",
        f"<p>{t['intro']}</p>",
    ]
    first = True
    for heading, text, figs in sections:
        parts.append(f"<h2>{heading}</h2><p>{text}</p>")
        for fig in figs:
            parts.append(
                fig.to_html(full_html=False, include_plotlyjs="cdn" if first else False)
            )
            first = False
    parts.append("</body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


# -----------------------------------------------------------------------------
# Checks
# -----------------------------------------------------------------------------
def run_checks(dms: dict[str, DataMatrix]):
    """Consistency checks; print warnings instead of failing (descriptive script)."""
    cantons = [c for c in CANTONS if c != CH]
    for key in ["count", "chf"]:
        dm = dms[key]
        ch = dm.array[dm.idx[CH]]
        sum_cantons = dm.array[[dm.idx[c] for c in cantons]].sum(axis=0)
        gap = np.nanmax(np.abs(ch - sum_cantons))
        if gap > 1:
            print(
                f"WARNING {key}: CH column differs from the sum of cantons by {gap:,.0f}"
            )

    # Detail sheet vs summary sheet: CHF of the building-level measures should not
    # exceed the canton total
    detail = _sum(dms["chf"])
    total = _sum(dms["total"])
    over = (detail - total)[(detail - total) > 1]
    if over.notna().any().any():
        print("WARNING detail CHF above summary total for:")
        print(over.stack())


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    dms = build_datamatrices()
    run_checks(dms)
    ind = compute_indicators(dms)
    for focus, lang in REPORTS:
        t = Texts(lang, focus)
        path = os.path.join(OUT_DIR, f"programme_batiments_{focus}_{lang}.html")
        write_report(build_figures(dms, ind, t), t, path)
        print(f"Report written to {path}")
    return dms, ind


if __name__ == "__main__":
    dms, ind = main()

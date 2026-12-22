from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

bilan = None
bilan_carbone_tot = None
sum_per_year = None
groups = None

dic_off_to_model = {
    "bois": "wood",
    "chauffage à distance": "district-heating",
    "electricité ": "electricity",
    "gaz": "gas",
    "mazout": "heating-oil",
    "solaire thermique": "solar",
    "total": "total",
}


def _load_official_data():
    """Lazily load the official comparison Excel files when needed."""
    global bilan, bilan_carbone_tot, sum_per_year, groups
    if bilan is not None:
        return

    excel_dir = Path(__file__).resolve().parent.parent / "excels"
    bilan_path = excel_dir / "emission_comparaison.xlsx"
    transport_path = excel_dir / "bilan_carbone_territoire_2023_public2(8).xlsx"
    if not bilan_path.is_file() or not transport_path.is_file():
        raise FileNotFoundError(
            "Official comparison Excel files are not available under "
            f"{excel_dir}. They are only required by plot_comparaison, not by "
            "the direct model-data pipeline."
        )

    bilan = pd.read_excel(bilan_path, sheet_name="emission_bilan_carbone")
    bilan["Catégorie"] = bilan["Catégorie"].str.lower()
    bilan = bilan.loc[bilan["Years"] != 1990, :]
    sum_per_year = bilan.groupby(["Years"])[
        [
            "Activité [MWh]",
            "Emissions Territoriales [tCo2eq] GES",
            "Emissions Extra-Territoriales  [tCo2eq] GES",
            "Emissions Totales  [tCo2eq] GES",
        ]
    ].sum()
    sum_per_year["Catégorie"] = "total"
    sum_per_year["Country"] = "Vaud"
    sum_per_year.reset_index(inplace=True)

    bilan = pd.concat([bilan, sum_per_year], ignore_index=True)

    groups = bilan.loc[bilan["Years"] != 1990, :].groupby(["Catégorie"])

    bilan_carbone_tot = pd.read_excel(
        transport_path, sheet_name="Transports - Emissions", header=8
    ).iloc[:, 1:-3]
    bilan_carbone_tot = bilan_carbone_tot[
        bilan_carbone_tot["Année"].isin([2015, 2019, 2023])
    ]
    bilan_carbone_tot = bilan_carbone_tot[
        bilan_carbone_tot["Catégorie"].isin(
            [
                "Mobilité active",
                "Moto/scooter",
                "Voiture",
                "Train",
                "Bus ",
                "Tram/métro",
            ]
        )
    ]
    bilan_carbone_tot = bilan_carbone_tot.drop("Sous-secteur", axis=1)
    bilan_carbone_tot.reset_index(inplace=True, drop=True)
    bilan_carbone_tot.rename(columns={"Année": "Years"}, inplace=True)
    bilan_carbone_tot["Catégorie"] = bilan_carbone_tot["Catégorie"].str.lower()
    bilan_carbone_tot["CO2"].astype(float)

    sum_per_year = bilan_carbone_tot.groupby(["Years"])[["Activité", "CO2"]].sum()
    sum_per_year["Catégorie"] = "total"
    sum_per_year.reset_index(inplace=True)

    bilan_carbone_tot = pd.concat([bilan_carbone_tot, sum_per_year], ignore_index=True)


def plot_comparaison(
    model,
    col_to_plot_vaud="Activité [MWh]",
    legend_label="Énergie consommée (MWh)",
    groups=None,
    dic_off_to_model=dic_off_to_model,
):
    _load_official_data()
    groups_data = groups if groups is not None else globals()["groups"]
    sum_per_year_data = globals()["sum_per_year"]
    # get the intersections of the columns of the model and the values in the dic_off_to_model
    if len(dic_off_to_model.values()) == 1:
        nb_rows = 1
    else:
        nb_rows = round(
            len(set(model.columns[2:]) & set(dic_off_to_model.values())) / 2
        )

    # --- Figure setup ---
    fig, axes = plt.subplots(nb_rows, 2, sharex=True, sharey=True, figsize=(10, 7.25))

    fig_ratio, ax_ratio = plt.subplots(figsize=(10, 5))

    axes = axes.flatten()

    bar_width = 0.1
    model = model[model["Years"].isin([2015, 2019, 2023])].reset_index(drop=True)

    # optional: consistent colors
    colors = plt.cm.tab10.colors
    # --- Main loop ---
    groups_list = list(groups_data)
    # Ensure 'total' (case-insensitive) is plotted last
    groups_sorted = [g for g in groups_list if str(g[0]).lower() != "('total',)"] + [
        g for g in groups_list if str(g[0]).lower() == "('total',)"
    ]
    n_groups = len(groups_sorted)

    i = 0

    for _, (name, group) in enumerate(groups_data):
        name = name[0].lower()
        ax = axes[i]
        if dic_off_to_model[name] not in model.columns:
            continue

        # Sort once
        group_sorted = (
            group[["Years", col_to_plot_vaud]]
            .sort_values("Years")
            .reset_index(drop=True)
        )

        years = group_sorted["Years"]
        vaud_values = group_sorted[col_to_plot_vaud]
        model_values = model[dic_off_to_model[name]]

        # -------------------------
        # Main comparison plot
        # -------------------------
        ax.plot(
            years,
            vaud_values,
            marker="o",
            linestyle="--",
            label="Bilan Carbone",
            color=colors[0],
        )

        ax.plot(
            years,
            model_values,
            marker="o",
            linestyle="-",
            label="Speed2zero",
            color=colors[1],
        )

        ax.set_title(name.capitalize(), fontsize=20)
        ax.set_xlabel(ax.get_xlabel(), fontsize=22)
        ax.set_ylabel(ax.get_ylabel(), fontsize=22)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=16)

        # -------------------------
        # Ratio calculation
        # -------------------------
        ratio = (model_values - vaud_values) / vaud_values * 100

        # -------------------------
        # Ratio bar plot
        # -------------------------
        offset = (i - n_groups / 2) * bar_width

        ax_ratio.bar(
            years + offset, ratio, width=bar_width, label=name.capitalize(), alpha=0.8
        )
        ax.tick_params(labelsize=16)
        ax_ratio.tick_params(labelsize=16)
        i += 1
        if name == "total":
            print("Total ratio:", ratio)

    fig.supylabel(legend_label, fontsize=20)
    for ax in fig.axes:
        ax.yaxis.get_offset_text().set_fontsize(14)

    # --- Ratio figure styling ---
    ax_ratio.axhline(0, color="black", linewidth=1)

    # ax_ratio.set_title("Différence entre Speed2zero et le bilan carbone en %",fontsize =20)
    ax_ratio.set_xlabel("Année", fontsize=16)
    ax_ratio.set_ylabel("Différence (%)", fontsize=16)

    ax_ratio.grid(axis="y", alpha=0.3)

    # Put legend outside (much cleaner)
    ax_ratio.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=18)
    for ax in axes:
        ax.tick_params(axis="both", labelsize=16)

    # --- Layout cleanup ---
    fig.tight_layout()
    fig_ratio.tight_layout()

    plt.show()
    return sum_per_year_data


def filter_years(df):
    return df[df["Years"].isin([2015, 2019, 2023])]


def rename_cols(bld_emissions, beg_to_remove="bld_CO2-emissions_", end_to_remove="[t]"):
    bld_emissions.columns = bld_emissions.columns.str.replace(beg_to_remove, "")
    bld_emissions.columns = bld_emissions.columns.str.replace(end_to_remove, "")
    bld_emissions["total"] = bld_emissions.iloc[:, 2:].sum(axis=1)
    return bld_emissions


def rename_cols_bis(bld_emissions):
    bld_emissions.columns = bld_emissions.columns.str.split("_").str[-1]
    print("unité", bld_emissions.columns.str.split("[").str[1])
    bld_emissions.columns = bld_emissions.columns.str.split("[").str[0]
    return bld_emissions


def interpolate_totals(df, year_col="Years", value_col="total", start=2023, end=2050):
    """return a copy of `df` with the column `value_col` annually interpolated

    - If `value_col` doesn't exist, it is computed like the sum of the numeric columns
      from the 3rd column(comportement similaire à `rename_cols`).
    - Les années manquantes entre `start` et `end` sont ajoutées et la valeur est
      interpolée linéairement.

    Ex: df_interp = interpolate_totals(dfBAU)
    """
    df = df.copy()

    # calculer la colonne total si nécessaire
    if value_col not in df.columns:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        # si Years est numérique, le retirer
        if year_col in numeric_cols:
            numeric_cols = [c for c in numeric_cols if c != year_col]
        if len(numeric_cols) == 0:
            raise ValueError("Aucune colonne numérique trouvée pour calculer le total")
        df[value_col] = df[numeric_cols].sum(axis=1)

    # s'assurer que Years est entier
    df[year_col] = df[year_col].astype(int)

    # indexer par année et reindexer sur la plage annuelle
    df_indexed = df.set_index(year_col)
    full_years = list(range(int(start), int(end) + 1))

    # ne garder que la colonne d'intérêt + autres colonnes que l'on veut propager
    # on interpole seulement les colonnes numériques
    numeric = df_indexed.select_dtypes(include=[np.number]).columns.tolist()
    df_num = df_indexed.reindex(full_years)

    # interpolation linéaire
    df_num = df_num.interpolate(method="linear", limit_direction="both")

    # pour les colonnes non numériques, propager la dernière valeur connue
    df_obj = df_indexed.select_dtypes(exclude=[np.number]).reindex(full_years)
    df_obj = df_obj.ffill().bfill()

    # concat
    df_interp = pd.concat([df_num, df_obj], axis=1)
    df_interp = df_interp.reset_index().rename(columns={"index": year_col})

    return df_interp


def read_transport_df(
    path="../excels/transport_demand_wo_adj_factor.csv",
    beg_to_remove="tra_passenger_transport-demand_",
    end_to_remove="[pkm]",
):
    model_transport_demand = pd.read_csv(path).iloc[:, 1:]
    rename_cols_bis(model_transport_demand)
    model_transport_demand = model_transport_demand[
        model_transport_demand["Country"] == "Vaud"
    ]
    model_transport_demand = filter_years(model_transport_demand)
    model_transport_demand.rename(columns=dic_transport, inplace=True)
    model_transport_demand.reset_index(inplace=True, drop=True)
    model_transport_demand["mobilite active"] = (
        model_transport_demand["bike"] + model_transport_demand["walk"]
    )
    # model_transport
    return model_transport_demand


def compute_modal_share(df):
    # Total km per year
    df["km_total_year"] = df.groupby("Years")["Activité"].transform("sum")

    # Modal share
    df["modal_share"] = df["Activité"] / df["km_total_year"]

    return df


dic_modal = {
    "moto/scooter": "moto/scooter",
    "voiture": "voiture",
    "bus ": "bus ",
    "mobilité active": "mobilite active",
    "train": "rail",
    "tram/métro": "metrotram",
}

dic_transport = {"2W": "moto/scooter", "LDV": "voiture", "bus": "bus "}
dummy_dic = {
    "moto/scooter": "moto/scooter",
    "voiture": "voiture",
    "bus ": "bus ",
    "total": "total",
}

dic_transport_2 = {
    "moto/scooter": "moto/scooter",
    "voiture": "voiture",
    "bus ": "bus ",
    "mobilité active": "mobilite active",
    "train": "rail",
    "tram/métro": "metrotram",
    "total": "total",
}
trad = {
    "bike": "vélo",
    "walk": "marche",
    "rail": "train",
    "2W": "deux-roues",
    "metrotram": "métro/tram",
    "LDV": "voitures",
    "bus": "bus",
}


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


def change_unit(df, factor=10**6, old_unit="Mt", new_unit="t"):
    df.iloc[:, 2:] = df.iloc[:, 2:] * factor
    df.columns = df.columns.str.replace(old_unit, new_unit)
    return df

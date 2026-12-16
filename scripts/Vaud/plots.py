import math

import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLOR_MODEL = "#2a78d6"
COLOR_OFFICIAL = "#eb6834"


def _ordered_categories(categories):
    """Sort categories alphabetically, keeping 'total' last."""
    return sorted(
        categories,
        key=lambda name: (str(name).lower() == "total", str(name).lower()),
    )


def plot_comparaison(model, col_to_plot_vaud, legend_label, groups, dic_off_to_model):
    # Get the intersections of the model columns and dic_off_to_model values
    n_cols = 3
    if len(dic_off_to_model.values()) == 1:
        nb_rows = 1
    else:
        n_categories = len(set(model.columns) & set(dic_off_to_model.values()))
        # Determine subplot layout
        nb_rows = math.ceil(n_categories / n_cols)

    colors = {
        "Model": COLOR_MODEL,
        "Fribourg": COLOR_OFFICIAL,
    }

    # Filter years

    model.reset_index(inplace=True)
    model.rename(columns={"index": "Years"}, inplace=True)
    model = model[model["Years"].isin([2015, 2019, 2023])].reset_index(drop=True)

    # Sort groups: total should be plotted last
    groups_list = list(groups)

    groups_sorted = sorted(
        groups_list,
        key=lambda g: (
            str(g[0][0]).lower() == "total",
            str(g[0][0]).lower(),
        ),
    )

    n_groups = len(groups_sorted)

    # Colors
    colors = {"Bilan Carbone": COLOR_OFFICIAL, "Transition Compass": COLOR_MODEL}

    # -------------------------
    # Main comparison figure
    # -------------------------

    fig = make_subplots(
        rows=nb_rows,
        cols=n_cols,
        shared_xaxes=True,
        shared_yaxes=True,
        subplot_titles=[
            str(g[0][0]).capitalize()
            for g in groups_sorted
            if dic_off_to_model.get(g[0][0].lower()) in model.columns
        ],
    )

    # -------------------------
    # Ratio figure
    # -------------------------

    fig_ratio = go.Figure()

    bar_width = 0.1

    i = 0

    for name, group in groups_sorted:
        name = name[0].lower()

        if dic_off_to_model[name] not in model.columns:
            continue

        # Determine subplot position
        row = i // n_cols + 1
        col = i % n_cols + 1

        # Sort data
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

        fig.add_trace(
            go.Scatter(
                x=years,
                y=vaud_values,
                mode="lines+markers",
                name="Bilan Carbone",
                legendgroup="Bilan Carbone",
                showlegend=(i == 0),
                line=dict(color=colors["Bilan Carbone"], dash="dash"),
                marker=dict(size=8),
                hovertemplate=("Année: %{x}<br>Bilan Carbone: %{y:.2f}<extra></extra>"),
            ),
            row=row,
            col=col,
        )

        fig.add_trace(
            go.Scatter(
                x=years,
                y=model_values,
                mode="lines+markers",
                name="Transition Compass",
                legendgroup="Transition Compass",
                showlegend=(i == 0),
                line=dict(color=colors["Transition Compass"], dash="solid"),
                marker=dict(size=8),
                hovertemplate=(
                    "Année: %{x}<br>Transition Compass: %{y:.2f}<extra></extra>"
                ),
            ),
            row=row,
            col=col,
        )

        # -------------------------
        # Ratio calculation
        # -------------------------

        ratio = (model_values - vaud_values) / vaud_values * 100

        # -------------------------
        # Ratio bar plot
        # -------------------------

        offset = (i - (n_groups - 1) / 2) * bar_width

        fig_ratio.add_trace(
            go.Bar(
                x=years + offset,
                y=ratio,
                name=name.capitalize(),
                width=bar_width,
                opacity=0.8,
                hovertemplate=(
                    "Année: %{x}<br>"
                    + name.capitalize()
                    + ": %{y:.2f}%"
                    + "<extra></extra>"
                ),
            )
        )

        if name == "total":
            print("Total ratio:", ratio)

        i += 1

    # -------------------------
    # Main figure styling
    # -------------------------

    fig.update_layout(
        height=360 * nb_rows,
        width=1100,
        template="plotly_white",
        title=dict(
            text="Comparaison entre Transition Compass et le bilan carbone pour le canton de Vaud",
            x=0.5,
            xanchor="center",
            y=0.98,
            yanchor="top",
            yref="container",
        ),
        font=dict(size=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.1,
            xanchor="center",
            x=0.5,
        ),
        margin=dict(t=130, b=70),
    )

    fig.update_xaxes(title_text="", showgrid=True, gridcolor="lightgrey")

    fig.update_yaxes(title_text="", showgrid=True, gridcolor="lightgrey")

    for col in range(1, n_cols):
        fig.update_yaxes(
            title_text="Année",
            row=nb_rows,
            col=col,
        )

    for row in range(1, nb_rows + 1):
        fig.update_yaxes(
            title_text=legend_label,
            row=row,
            col=1,
        )

    # -------------------------
    # Ratio figure styling
    # -------------------------

    fig_ratio.add_hline(y=0, line_color="black", line_width=1)

    fig_ratio.update_layout(
        template="plotly_white",
        width=1300,
        height=550,
        title=f"Pourcentage de différence d'{legend_label} entre le canton de Vaud et transition Compass ",
        xaxis_title="Année",
        yaxis_title=f"Différence d'{legend_label} (%)",
        font=dict(size=16),
        barmode="overlay",
        legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
        margin=dict(r=200),
    )

    fig_ratio.update_xaxes(showgrid=True)
    fig_ratio.update_yaxes(showgrid=True, gridcolor="lightgrey")

    # -------------------------
    # Display figures
    # -------------------------

    fig.show()
    fig_ratio.show()

    return fig


def from_unit_to_other_unit_and_total(df, conv_factor=10**6):
    df["total"] = df.sum(axis=1)
    return df * conv_factor


def plot_gas_comparaison(
    model_gas_by_category,
    vaud_df,
    categories=None,
    legend_label="Émissions de GES [tCO2eq]",
    years=(2015, 2019, 2023),
):
    """Plot model vs Vaud emissions per category, with one line per gas + their sum."""
    if categories is None:
        categories = list(model_gas_by_category.keys())

    colors = {
        "Bilan Carbone": COLOR_OFFICIAL,
        "Transition Compass": COLOR_MODEL,
    }
    line_styles = {
        "CO2": "solid",
        "CH4": "dash",
        "N2O": "dot",
        "Total": "dashdot",
    }
    vaud_columns = {
        "CO2": "CO2",
        "CH4": "CH4",
        "N2O": "N2O",
        "Total": "GES",
    }

    figures = []
    for category in categories:
        model = model_gas_by_category[category]
        model = model.loc[[year for year in model.index if year in years]]

        vaud_cat = vaud_df[
            (vaud_df["Catégorie"].str.lower() == category.lower())
            & (vaud_df["Years"].isin(years))
        ].sort_values("Years")

        fig = go.Figure()
        for gas in ["CO2", "CH4", "N2O", "Total"]:
            line_width = 3 if gas == "Total" else 2
            fig.add_trace(
                go.Scatter(
                    x=vaud_cat["Years"],
                    y=vaud_cat[vaud_columns[gas]],
                    mode="lines+markers",
                    name=f"Bilan Carbone - {gas}",
                    legendgroup=gas,
                    line=dict(
                        color=colors["Bilan Carbone"],
                        dash=line_styles[gas],
                        width=line_width,
                    ),
                    marker=dict(size=8),
                    hovertemplate=(
                        f"Année: %{{x}}<br>Bilan Carbone {gas}: "
                        "%{y:.2f}<extra></extra>"
                    ),
                )
            )
            if gas in model.columns:
                fig.add_trace(
                    go.Scatter(
                        x=model.index,
                        y=model[gas],
                        mode="lines+markers",
                        name=f"Transition Compass - {gas}",
                        legendgroup=gas,
                        line=dict(
                            color=colors["Transition Compass"],
                            dash=line_styles[gas],
                            width=line_width,
                        ),
                        marker=dict(size=8),
                        hovertemplate=(
                            f"Année: %{{x}}<br>Transition Compass {gas}: "
                            "%{y:.2f}<extra></extra>"
                        ),
                    )
                )

        fig.update_layout(
            height=600,
            width=1300,
            template="plotly_white",
            title=dict(
                text=(
                    "Comparaison entre Transition Compass et le bilan carbone "
                    f"pour le canton de Vaud - {category.capitalize()}"
                ),
                x=0.5,
                xanchor="center",
            ),
            xaxis_title="Année",
            yaxis_title=legend_label,
            font=dict(size=16),
            legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
            margin=dict(r=280, t=80),
        )
        fig.update_xaxes(showgrid=True, gridcolor="lightgrey")
        fig.update_yaxes(showgrid=True, gridcolor="lightgrey")
        fig.show()
        figures.append(fig)

    return figures


def plot_gas_stacked_comparaison(
    model_gas_by_category,
    vaud_df,
    categories=None,
    legend_label="Émissions de GES [tCO2eq]",
    years=(2015, 2019, 2023),
):
    """Stacked bars per category: one bar per source, stacked by gas."""
    if categories is None:
        categories = list(model_gas_by_category.keys())
    categories = _ordered_categories(categories)

    model_shades = {
        "CO2": "#9ec5f0",
        "CH4": COLOR_MODEL,
        "N2O": "#1b4f8a",
    }
    vaud_shades = {
        "CO2": "#f5b79e",
        "CH4": COLOR_OFFICIAL,
        "N2O": "#a8431c",
    }
    gases = ["CO2", "CH4", "N2O"]

    n_cols = 3
    nb_rows = max(1, math.ceil(len(categories) / n_cols))

    fig = make_subplots(
        rows=nb_rows,
        cols=n_cols,
        shared_xaxes=True,
        shared_yaxes=True,
        subplot_titles=[category.capitalize() for category in categories],
    )

    bar_width = 0.35
    bar_offset = 0.19

    for i, category in enumerate(categories):
        row = i // n_cols + 1
        col = i % n_cols + 1

        model = model_gas_by_category[category]
        model = model.loc[[year for year in model.index if year in years]]

        vaud_cat = vaud_df[
            (vaud_df["Catégorie"].str.lower() == category.lower())
            & (vaud_df["Years"].isin(years))
        ].sort_values("Years")

        model_x = model.index - bar_offset
        vaud_x = vaud_cat["Years"] + bar_offset

        for gas in gases:
            fig.add_trace(
                go.Bar(
                    x=model_x,
                    y=model[gas],
                    customdata=model.index,
                    width=bar_width,
                    name=f"Transition Compass - {gas}",
                    legendgroup="Transition Compass",
                    showlegend=(i == 0),
                    marker=dict(
                        color=model_shades[gas],
                        line=dict(color="white", width=1),
                    ),
                    hovertemplate=(
                        f"Année: %{{customdata}}<br>Transition Compass {gas}: "
                        "%{y:.2f}<extra></extra>"
                    ),
                ),
                row=row,
                col=col,
            )
            fig.add_trace(
                go.Bar(
                    x=vaud_x,
                    y=vaud_cat[gas],
                    customdata=vaud_cat["Years"],
                    width=bar_width,
                    name=f"Bilan Carbone - {gas}",
                    legendgroup="Bilan Carbone",
                    showlegend=(i == 0),
                    marker=dict(
                        color=vaud_shades[gas],
                        line=dict(color="white", width=1),
                    ),
                    hovertemplate=(
                        f"Année: %{{customdata}}<br>Bilan Carbone {gas}: "
                        "%{y:.2f}<extra></extra>"
                    ),
                ),
                row=row,
                col=col,
            )

        years_axis = sorted(set(model.index) | set(vaud_cat["Years"]))
        fig.update_xaxes(
            tickvals=years_axis,
            ticktext=[str(year) for year in years_axis],
            showgrid=True,
            gridcolor="lightgrey",
            row=row,
            col=col,
        )
        fig.update_yaxes(showgrid=True, gridcolor="lightgrey", row=row, col=col)

    fig.update_layout(
        height=420 * nb_rows,
        width=1400,
        template="plotly_white",
        barmode="stack",
        title=dict(
            text=(
                "Comparaison entre Transition Compass et le bilan carbone "
                "pour le canton de Vaud"
            ),
            x=0.5,
            xanchor="center",
            y=0.98,
            yanchor="top",
            yref="container",
        ),
        font=dict(size=16),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.12,
            xanchor="center",
            x=0.5,
        ),
        margin=dict(t=130, b=140),
    )

    for row in range(1, nb_rows + 1):
        fig.update_yaxes(title_text=legend_label, row=row, col=1)

    fig.show()

    return fig

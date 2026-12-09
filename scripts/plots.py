import pandas as pd
import plotly.express as px

COLOR_MODEL = "#2a78d6"
COLOR_OFFICIAL = "#eb6834"


def compare_series_plot(
    x,
    series1,
    series2,
    name1="Series 1",
    name2="Series 2",
    title="Comparison of two series",
):
    colors = {name1: COLOR_MODEL, name2: COLOR_OFFICIAL}

    df = pd.DataFrame(
        {
            "X": list(x) * 2,
            "Value": list(series1) + list(series2),
            "Series": [name1] * len(series1) + [name2] * len(series2),
        }
    )

    fig = px.line(
        df,
        x="X",
        y="Value",
        color="Series",
        color_discrete_map=colors,
        title=title,
        markers=True,
        template="plotly_white",
    )

    fig.update_layout(
        xaxis_title="Years",
        yaxis_title="Emissions [Mt CO2eq]",
        hovermode="x unified",
        legend_title="",
    )

    fig.show()

    return fig


def compare_series_statistics(serie1, serie2):
    # Calculate the difference
    diff = serie1 - serie2

    # Calculate mean and maximum
    mean_diff = diff.mean(skipna=True)
    max_diff = diff.max()

    print("Mean difference:", mean_diff)
    print("Maximum difference:", max_diff)
    # Calculate proportional difference in %
    diff_pct = ((serie1 - serie2) / serie2) * 100

    # Calculate mean and maximum
    mean_diff_pct = diff_pct.mean()
    max_diff_pct = diff_pct.max()

    print("Mean proportional difference:", mean_diff_pct, "%")
    print("Maximum proportional difference:", max_diff_pct, "%")

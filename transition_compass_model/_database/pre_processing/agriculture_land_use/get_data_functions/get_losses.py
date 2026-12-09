import faostat
import pandas as pd


def get_losses(path_losses, list_countries):
    # FOOD BALANCE SHEETS (FBS) - For everything  -------------------------------------------------
    try:
        df_losses = pd.read_csv(path_losses)
    except OSError:
        # List of elements
        list_elements = ["Losses", "Production Quantity"]

        list_items = [
            "Cereals - Excluding Beer + (Total)",
            "Fruits - Excluding Wine + (Total)",
            "Oilcrops + (Total)",
            "Pulses + (Total)",
            "Rice (Milled Equivalent)",
            "Starchy Roots + (Total)",
            "Sugar Crops + (Total)",
            "Vegetables + (Total)",
        ]

        # 1990 - 2013
        code = "FBSH"
        my_countries = [faostat.get_par(code, "area")[c] for c in list_countries]
        my_elements = [faostat.get_par(code, "elements")[e] for e in list_elements]
        my_items = [faostat.get_par(code, "item")[i] for i in list_items]
        list_years = [
            "1990",
            "1991",
            "1992",
            "1993",
            "1994",
            "1995",
            "1996",
            "1997",
            "1998",
            "1999",
            "2000",
            "2001",
            "2002",
            "2003",
            "2004",
            "2005",
            "2006",
            "2007",
            "2008",
            "2009",
        ]
        my_years = [faostat.get_par(code, "year")[y] for y in list_years]

        my_pars = {
            "area": my_countries,
            "element": my_elements,
            "item": my_items,
            "year": my_years,
        }
        df_losses_1990_2013 = faostat.get_data_df(code, pars=my_pars, strval=False)

        # 2010 - 2022
        # Different list because different in item nomination such as rice
        list_items = [
            "Cereals - Excluding Beer + (Total)",
            "Fruits - Excluding Wine + (Total)",
            "Oilcrops + (Total)",
            "Pulses + (Total)",
            "Rice and products",
            "Starchy Roots + (Total)",
            "Sugar Crops + (Total)",
            "Vegetables + (Total)",
        ]
        code = "FBS"
        my_countries = [faostat.get_par(code, "area")[c] for c in list_countries]
        my_elements = [faostat.get_par(code, "elements")[e] for e in list_elements]
        my_items = [faostat.get_par(code, "item")[i] for i in list_items]
        list_years = [
            "2010",
            "2011",
            "2012",
            "2013",
            "2014",
            "2015",
            "2016",
            "2017",
            "2018",
            "2019",
            "2020",
            "2021",
            "2022",
            "2023",
            "2024",
        ]
        my_years = [faostat.get_par(code, "year")[y] for y in list_years]

        my_pars = {
            "area": my_countries,
            "element": my_elements,
            "item": my_items,
            "year": my_years,
        }
        df_losses_2010_2021 = faostat.get_data_df(code, pars=my_pars, strval=False)

        # Renanming rice to have same name with other df
        df_losses_1990_2013["Item"] = df_losses_1990_2013["Item"].replace(
            "Rice (Milled Equivalent)", "Rice and products"
        )

        # Concatenating
        df_losses = pd.concat([df_losses_1990_2013, df_losses_2010_2021])
        df_losses.to_csv(path_losses, index=False)
    return df_losses

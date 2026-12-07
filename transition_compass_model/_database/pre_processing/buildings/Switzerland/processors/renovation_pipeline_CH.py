import os

import transition_compass_model._database.pre_processing.buildings.Switzerland.get_data_functions.renovation_CH as renov
from transition_compass_model._database.pre_processing.buildings.Switzerland.get_data_functions.construction_period_param import (
    load_construction_period_param,
)


def run(
    dm_stock_tot,
    dm_stock_cat,
    dm_new_cat,
    dm_waste_cat,
    years_ots,
    dm_new_raw=None,
    rebuild=False,
):
    # SECTION Floor area Renovated ots
    # Number of buildings
    # Bâtiments selon les niveaux géographiques institutionnels, la catégorie de bâtiment et l'époque de construction
    this_dir = os.path.dirname(os.path.abspath(__file__))
    agency = "CH1.GWS"
    dataflow = "DF_GWS_REG1"
    file = os.path.join(
        this_dir, "../data/bld_nb-buildings_2010_2025_swiss_stat.pickle"
    )
    dm_bld = renov.extract_number_of_buildings_v2(
        file, agency, dataflow, rebuild=rebuild
    )

    # https://www.leprogrammebatiments.ch/fr/meta/publications-et-photos/rapports-et-statistiques/
    # Programme Bâtiments
    dm_renovation = renov.extract_nb_renovated_bld(dm_bld)

    # Compute renovation-rate
    dm_renovation = renov.compute_renovation_rate(dm_renovation, years_ots)

    # SECTION Renovation by envelope cat ots
    # Last period runs from 2011 to the base year (last ots year)
    p_last = (2011, years_ots[-1])

    # We assume that the building undergoing renovation are 80% in category F,G and 20% in category E.
    ren_map_out = {
        (1990, 2000): {"F": -0.8, "E": -0.2, "D": 0, "C": 0, "B": 0},
        (2001, 2010): {"F": -0.8, "E": -0.2, "D": 0, "C": 0, "B": 0},
        p_last: {"F": -0.8, "E": -0.2, "D": 0, "C": 0, "B": 0},
    }
    # According to the Programme Batiments the assenissment is
    # Amélioration de +1 classes CECB 57%
    # Amélioration de +2 classes CECB 15%
    # Amélioration de +3 classes CECB 15%
    # Amélioration de +4 classes CECB 13%
    ren_1_class = 0.57
    ren_2_class = 0.15
    ren_3_class = 0.15
    ren_4_class = 0.13
    # By assigning the rates above to the two categories we obtain the 2011 to base-year split
    # This split is not valid before 2011 because there were no A,B categories yet. At the same time, there was no Programme Bâtiments.
    # I do an educated guess and obtain the following
    ren_map_in = {
        (1990, 2000): {"F": 0, "E": 0.85, "D": 0.15, "C": 0, "B": 0},
        (2001, 2010): {"F": 0, "E": 0.69, "D": 0.16, "C": 0.15, "B": 0},
        p_last: {},
    }  # 46, 24, 15,14

    ren_map_in[p_last]["E"] = round(0.8 * ren_1_class, 2)
    ren_map_in[p_last]["D"] = round(0.8 * ren_2_class + 0.2 * ren_1_class, 2)
    ren_map_in[p_last]["C"] = round(0.8 * ren_3_class + 0.2 * ren_2_class, 2)
    # category B also contains category A so buildings renovated 3 times from E go to B
    # and buildings renovated 4 times from E also go to B (but A in reality)
    ren_map_in[p_last]["B"] = round(
        0.8 * ren_4_class + 0.2 * ren_3_class + 0.2 * ren_4_class, 2
    )
    # {"F": 0, "E": 0.46, "D": 0.23, "C": 0.15, "B": 0.16},
    dm_renov_distr = renov.extract_renovation_redistribuition(
        ren_map_in, ren_map_out, years_ots
    )

    # Harmonise floor-area stock, new and demolition rate
    # dm_cat = compute_bld_demolition_rate(dm_energy_cat, envelope_cat_new)

    # SECTION Floor-area Renovated by envelope cat
    # r_ct (t) = Ren-disr_ct(t) ren-rate(t) s(t-1)
    dm_renov_cat = renov.compute_floor_area_renovated(
        dm_stock_tot, dm_renovation, dm_renov_distr
    )

    # SECTION New floor area by envelope cat from FSO new dwellings
    # Keeps the 2023 split and makes each class empty before its building period
    if dm_new_raw is not None:
        dm_new_cat = renov.compute_floor_area_new_cat_from_flows(
            dm_new_raw, dm_new_cat, dm_stock_cat, dm_renov_cat
        )

    # SECTION Stock by envelope cat
    # s_{c,t}(t-1) &= s_{c,t}(t) - n_{c,t}(t) - r_{c,t}(t) + w_{c,t}(t)
    dm_all = renov.compute_stock_area_by_cat(
        dm_stock_cat, dm_new_cat, dm_renov_cat, dm_waste_cat, dm_stock_tot
    )

    DM_renov = {
        "floor-area-cat": dm_all,
        "renovation-rate": dm_renovation,
        "renovation-redistribution": dm_renov_distr,
    }

    return DM_renov


if __name__ == "__main__":
    from floor_area_pipeline_CH import run as floor_area_run

    from transition_compass_model._database.pre_processing.params import (
        years_ots,
    )

    country_list = ["Switzerland", "Vaud"]

    global_vars = load_construction_period_param()

    # Run floor area pipeline
    print("Running floor area pipeline")
    DM = floor_area_run(
        global_vars=global_vars, years_ots=years_ots, country_list=country_list
    )
    dm_stock_tot = DM["stock tot"]
    dm_stock_cat = DM["stock cat"]
    dm_new_cat = DM["new cat"]
    dm_waste_cat = DM["waste cat"]

    # Run renovation pipeline
    print("Running renovation pipeline")
    DM_renov = run(
        dm_stock_tot,
        dm_stock_cat,
        dm_new_cat,
        dm_waste_cat,
        years_ots,
        dm_new_raw=DM["new raw"],
    )

from get_data_functions.construction_period_param import load_construction_period_param
from processors.appliances_pipeline_CH import run as appliances_run
from processors.build_ots_pickle import run as ots_pickle_run
from processors.buildings_interfaces_CH import run as load_interface_run
from processors.floor_area_pipeline_CH import run as floor_area_run
from processors.heating_technology_pipeline_CH import run as heating_tech_run
from processors.hot_water_pipeline_CH import run as hotwater_run
from processors.lighting_pipeline_CH import run as lighting_run
from processors.others_pipeline_CH import run as other_run
from processors.renovation_pipeline_CH import run as renovation_run
from processors.services_pipeline_CH import run as services_run
from scenarios.build_fts_BAU_pickle import run as fts_bau_pickle_run
from scenarios.build_fts_DLS import run as fts_Vaud_DLS_run
from scenarios.build_fts_fill import run as fts_fill_run
from scenarios.build_fts_floor_area_pickle import run as fts_floor_area_run
from scenarios.build_fts_heating_efficiency_pickle import run as fts_efficiency_run
from scenarios.build_fts_technical_limit_pickle import run as fts_techno_run
from scenarios.build_fts_Tint_heating_pickle import run as fts_Tint_heating_run
from scenarios.buildings_fts_EP2050_pickle import run as fts_Vaud_EP2050_run
from scenarios.schwyz.build_fts_schwyz_pickle import run as fts_schwyz_run

from transition_compass_model._database.pre_processing.buildings.Switzerland.scenarios.vaud.build_fts_PCV_LVLEne_pickle import (
    run as fts_PCV_run,
)
from transition_compass_model._database.pre_processing.params import (
    country_list,
    years_fts,
    years_ots,
)

# Set to True to download again the API data with recent years (e.g. new base year).
# Old datasets (1990/2000 census, 1995-2012, EP2050+) are always read from the cache.
REBUILD = False

global_var = load_construction_period_param()


print("Running load interface")
DM_pop = load_interface_run(country_list)
dm_pop = DM_pop["pop"]
dm_pop_ots = DM_pop["pop"].filter({"Years": years_ots})

print("Running floor area pipeline")
DM_floor = floor_area_run(global_var, country_list, years_ots, rebuild=REBUILD)
# Extract floor area output
dm_stock_tot = DM_floor["stock tot"]
dm_stock_cat = DM_floor["stock cat"]
dm_new_cat = DM_floor["new cat"]
dm_waste_cat = DM_floor["waste cat"]

print("Running renovation pipeline")
DM_renov = renovation_run(
    dm_stock_tot,
    dm_stock_cat,
    dm_new_cat,
    dm_waste_cat,
    years_ots,
    dm_new_raw=DM_floor["new raw"],
    rebuild=REBUILD,
)
# Extract renovation output
dm_all = DM_renov["floor-area-cat"]

print("Running heating technology pipeline")
DM_heating = heating_tech_run(
    global_var, dm_all, country_list, years_ots, rebuild=REBUILD
)

print("Running other pipeline")
DM_other = other_run(country_list, years_ots, years_fts)

print("Running appliances pipeline")
DM_appliances = appliances_run(dm_pop.copy(), country_list, years_ots, years_fts)

print("Running hot water pipeline")
DM_hotwater = hotwater_run(country_list, years_ots, rebuild=REBUILD)

print("Running lighting pipeline")
dm_light = lighting_run(country_list, years_ots)

print("Running services / non-residential pipeline")
DM_services = services_run(country_list, years_ots, rebuild=REBUILD)

DM_all = {
    "floor_renov": DM_renov,
    "space-heat": DM_heating,
    "misc": DM_other,
    "appliances": DM_appliances,
    "hot-water": DM_hotwater,
    "lighting": dm_light,
    "services": DM_services,
}

print("Compile pickle ots")
DM_buildings = ots_pickle_run(dm_pop_ots, DM_all, years_ots, years_fts)

print("Compile pickle fts - all BAU")
DM_buildings = fts_bau_pickle_run(DM_buildings, country_list, years_fts)

print("Add scenarios for internal temperature setting")
DM_buildings = fts_Tint_heating_run(DM_buildings, years_ots, years_fts)

print("Add scenarios for floor area/cap")
DM_buildings = fts_floor_area_run(DM_buildings, years_ots, years_fts)

print("Compile Scenario PCV (level 2) and PCV+ (level 3) - Vaud")
DM_buildings = fts_PCV_run(
    DM_buildings, dm_stock_cat, dm_pop_ots, global_var, country_list, lev=2
)

print("Compile Scenario EP2050 - Vaud - level 3")
DM_buildings = fts_Vaud_EP2050_run(DM_buildings, lev=3)

print("Compile Scenario DLS - Vaud - level 4")
DM_buildings = fts_Vaud_DLS_run(DM_buildings, lev=4)

print("Compile Scenario technosolution  - Vaud - level 4")
DM_buildings = fts_techno_run(DM_buildings, lev=4)

DM_buildings = fts_schwyz_run(DM_buildings, lev=4)


print("Compile Scenario interpolation  - all scenarios")
DM_buildings = fts_fill_run(DM_buildings)

print("Add scenarios for heating efficiency (heat-pumps)")
fts_efficiency_run(DM_buildings, years_fts)

print("Hello")

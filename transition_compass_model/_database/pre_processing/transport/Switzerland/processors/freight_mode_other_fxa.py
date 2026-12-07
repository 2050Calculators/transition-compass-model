"""
Swiss freight FXA: freight_mode_other (non-road modes: IWW, aviation, marine, rail).

Variables
---------
tra_freight_tkm-by-veh : tkm/vehicle-year
    Vehicle productivity = modal_tkm / fleet_size. Computed from Swiss modal tkm
    (from freight_tkm_modal_share) divided by fixed Swiss fleet size constants.
    Varies over OTS years with actual tkm; held flat at the base-year value for FTS.

tra_freight_renewal-rate : %
    Fleet renewal fraction per year. Fixed constants (flat across all years)
    derived from Swiss transport analysis used as reference in EU model.

Marine is landlocked (tkm = 0). tkm-by-veh is set to a positive placeholder so
that fleet = tkm / tkm-by-veh = 0 without division by zero.

Fleet size constants (vehicles) — Swiss-specific
-------------------------------------------------
Rail    7 000 wagons  — SBB Cargo + other rail operators (SBB Annual Report).
  https://company.sbb.ch/en/the-company/reports-and-key-figures/annual-report.html
IWW         4 barges  — Swiss-registered Rhine barges (Häfen Beider Basel annual report).
  https://www.hbbb.ch/en/
Aviation   12 aircraft — Full-freighter cargo aircraft at Swiss airports (ZRH, GVA, BSL).
  https://www.bazl.admin.ch/bazl/en/home/specialists/statistics-and-reports.html
Marine      1 ship    — Placeholder (Switzerland landlocked)

Renewal rate constants
----------------------
1 / renewal_rate gives approximate fleet operational life in years.
Rail 0.029 (≈ 35 yr) — UIC 2024 Report on Combined Transport in Europe, p. 44.
  https://uic.org/IMG/pdf/uic_uirr_report_2024-2.pdf
IWW 0.020 (≈ 50 yr) — CCNR 2024 Annual Report on Inland Navigation in Europe, Ch. 6.
  https://inland-navigation-market.org/wp-content/uploads/2024/10/CCNR_annual_report_EN_2024_WEB.pdf
Aviation 0.033 (≈ 30 yr) — IATA, "The older cargo fleet hampers emissions reductions" (2022).
  https://www.iata.org/en/iata-repository/publications/economic-reports/the-older-cargo-fleet-hampers-emissions-reductions/
Marine >1 placeholder — never used in model (marine tkm = 0 for Switzerland).

tkm-by-veh is identical across countries (vehicle productivity is not canton-
specific). For Vaud, IWW tkm = 0 so the model computes fleet = 0/tkm-by-veh = 0.
"""

from transition_compass_model.model.common.data_matrix_class import DataMatrix

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_FREIGHT_RAIL_WAGONS = 7_000  # SBB Cargo + other rail operators (SBB Annual Report)
# https://company.sbb.ch/en/the-company/reports-and-key-figures/annual-report.html
_WAGONS_PER_CONFIG = 63.2  # EU tkm-by-veh 104 206 628 / CH tkm-by-veh 1 648 600
# https://doi.org/10.2760/26685 (JRC IDEES 2015, transport annex)

_FLEET_SIZE = {
    "rail": _FREIGHT_RAIL_WAGONS / _WAGONS_PER_CONFIG,
    "IWW": 4,
    "aviation": 12,
    "marine": 1,  # placeholder, Switzerland landlocked
}

_RENEWAL_RATE = {
    "IWW": 0.020,
    "aviation": 0.033,
    "marine": 1.040,  # >1 placeholder: marine tkm = 0 for Switzerland
    "rail": 0.029,
}

_MODES_OTHER = ["IWW", "aviation", "marine", "rail"]


def run(
    DM_freight_ots: dict, years_ots: list, years_fts: list, country_list: list
) -> DataMatrix:
    """Build freight_mode_other FXA DataMatrix.

    Parameters
    ----------
    DM_freight_ots : dict
        Output of freight_tkm_modal_share.run(), containing 'freight_tkm'
        and 'freight_modal-share' DataMatrices.
    years_ots : list of int
    years_fts : list of int
    country_list : list of str

    Returns
    -------
    DataMatrix with Variables=['tra_freight_renewal-rate', 'tra_freight_tkm-by-veh'],
    Categories1=_MODES_OTHER, covering OTS + FTS years.
    """
    years_all = years_ots + years_fts

    dm_tkm = DM_freight_ots["freight_tkm"]
    dm_modal = DM_freight_ots["freight_modal-share"]

    all_countries = ["Switzerland"] + [c for c in country_list if c != "Switzerland"]

    dm_fxa = DataMatrix(
        col_labels={
            "Country": all_countries,
            "Years": years_all,
            "Variables": ["tra_freight_renewal-rate", "tra_freight_tkm-by-veh"],
            "Categories1": _MODES_OTHER,
        },
        units={"tra_freight_renewal-rate": "%", "tra_freight_tkm-by-veh": "tkm"},
    )

    # --- Renewal rate: flat constant for all years and countries ----------
    for country in all_countries:
        for mode in _MODES_OTHER:
            dm_fxa[country, :, "tra_freight_renewal-rate", mode] = _RENEWAL_RATE[mode]

    # --- tkm-by-veh: compute from Switzerland OTS, copy to others --------
    # (vehicle productivity is not canton-specific)
    ch = "Switzerland"
    for j, yr in enumerate(years_ots):
        total_bn_tkm = dm_tkm[ch, yr, "tra_freight_tkm-total-demand"]
        for mode in _MODES_OTHER:
            share = dm_modal[ch, yr, "tra_freight_modal-share", mode]
            modal_tkm = total_bn_tkm * share * 1e9  # bn-tkm → tkm
            dm_fxa[ch, yr, "tra_freight_tkm-by-veh", mode] = (
                modal_tkm / _FLEET_SIZE[mode]
            )

    # FTS years: hold the base-year value flat
    last_ots = years_ots[-1]
    for mode in _MODES_OTHER:
        val = dm_fxa[ch, last_ots, "tra_freight_tkm-by-veh", mode]
        for yr in years_fts:
            dm_fxa[ch, yr, "tra_freight_tkm-by-veh", mode] = val

    # Copy Switzerland tkm-by-veh to all other countries
    for country in all_countries:
        if country != ch:
            dm_fxa[country, :, "tra_freight_tkm-by-veh", :] = dm_fxa[
                ch, :, "tra_freight_tkm-by-veh", :
            ]

    return dm_fxa


if __name__ == "__main__":
    from transition_compass_model._database.pre_processing.params import (
        country_list,
        years_fts,
        years_ots,
    )
    from transition_compass_model._database.pre_processing.transport.Switzerland.processors.freight_tkm_modal_share import (
        run as freight_tkm_run,
    )

    DM_freight_ots = freight_tkm_run(years_ots, country_list)
    dm_freight_mode_other = run(DM_freight_ots, years_ots, years_fts, country_list)

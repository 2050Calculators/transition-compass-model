# District heating in Switzerland — data sources and mix calibration plan

Working document for the `district-heating` module (lever `bld_heat-district-technology-fuel`).
Status: scoping / thinking, no code modified.

---

## 1. Usable data sources

https://map.geo.admin.ch/#/map?lang=fr&center=2540018.46,1152219.09&z=6.672&topic=energie&layers=ch.bfe.fernwaerme-nachfrage_industrie,f;ch.bafu.klima-co2_ausstoss_gebaeude;ch.bfs.gebaeude_wohnungs_register_waermequelle_heizung@features=882354;ch.bfe.thermische-netze&bgLayer=ch.swisstopo.pixelkarte-grau&featureInfo=default&catalogNodes=energie,2419,15075,3206

### 1.1 Micro source — network structure

| Document | Usefulness |
|---|---|
| [opendata.swiss – Thermische Netze (Nahwärme, Fernwärme, Fernkälte)](https://opendata.swiss/de/dataset/thermische-netze-nahwarme-fernwarme-fernkalte) | Gives network by network the capacity, energy, operator, postal code and 1–2 sources: this is the starting structure (file already present in the repo). |
| [Geodata model documentation, ID 9935](https://pubdb.bfe.admin.ch/de/publication/download/9935) | Formally defines that `EnergySource` is a bag of 1–2 carriers **without shares or order**: written proof of our identification problem. |
| [Methodenbeschrieb « Liste Thermische Netze », ID 9936](https://pubdb.bfe.admin.ch/de/publication/download/9936) | Describes the collection process (self-reporting by operators): tells us the reliability limits of the list. |
| [Liste « Thermische Netze » – Auswertungsbericht 2021, ID 10878](https://pubdb.bfe.admin.ch/de/publication/download/10878) | Compares the three surveys (Liste TN, ASCAD/VFS, BFE) and states that fossil is at **22.8 %** on the VFS side versus **7 %** on the Liste TN side, because gas/heating oil is used for peaking: direct validation of our treatment of `EnergySource2`. |
| [Versorgungsgebiete thermischer Netze, ID 11472](https://pubdb.bfe.admin.ch/de/publication/download/11472) | Polygons of the supply areas: links each RegBL building (EGID) to the network that heats it, thus enabling a network-by-network mix to be applied. |
| [opendata.swiss – Thermische Netze: Wärme- und Kälteangebot](https://opendata.swiss/de/dataset/thermische-netze-warme-und-kalteangebot) | Locates WIP, wastewater treatment plants, tunnels and waste heat sources with their potentials: useful for forward-looking scenarios, not for historical data. |

### 1.2 «Level» target — aggregate mix

| Document | Usefulness |
|---|---|
| [Swiss overall energy statistics 2025, ID 12682](https://pubdb.bfe.admin.ch/de/publication/download/12682) (2024: ID 12218) | Official source that breaks down district heat production by energy carrier, but its Steckbrief states that it covers only the ~56 largest plants. |
| [Steckbrief Schweizerische Gesamtenergiestatistik, ID 12138](https://pubdb.bfe.admin.ch/de/publication/download/12138) | Explains the methodology (Fernwärme production by energy carrier, annual survey): essential to understand what the target actually measures. |
| [Renewable energy statistics, ID 12782](https://pubdb.bfe.admin.ch/de/publication/download/12782) | Details wood, heat pumps, solar and the renewable share of DH (44.7 % in 2025): used to split the «renewable» line of the target. |
| [ASCAD/TNS – Annual report 2025 (production mix)](https://www.thermische-netze.ch/fileadmin/user_upload/Dokumente/Publikationen/Downloads/Jahresbericht_2025.pdf) | **Best mix target**: members' self-reporting with 11,160 GWh and an explicit mix (WIP 37.7 %, wood 28.8 %, gas 16.9 %, renewable 10.8 %, nuclear 3.9 %, heating oil 2.3 %), distinguishing main and secondary energy. |
| [ASCAD – Annual report 2021 (FR)](https://www.reseaux-thermiques.ch/fileadmin/user_upload/Dokumente/Publikationen/Downloads/Rapport_annuel_2021_f.pdf) | French version of the same exercise with the 2020 mix (37 % WIP, 24 % gas, 21 % wood…): provides the historical mix series to calibrate the OTS years. |
| [BFE « Thermische Netze » programme](https://www.bfe.admin.ch/de/thermische-netze) | Entry point for the documents and the map of thermal networks. |

### 1.3 CO2 constraint

| Document | Usefulness |
|---|---|
| [BAFU – CO₂ statistics (FR)](https://www.bafu.admin.ch/statistique-co2) and [XLSX tables](https://bafu.admin.ch/dam/de/sd-web/xpQ2hbp54E87/CO2-Statistik-2026-07_DE.xlsx) | CO2 emissions from fuels by year and by sector: second block of equations, in addition to the energy table. |
| [Faktenblatt CO2 emissions factors (January 2026)](https://www.bafu.admin.ch/dam/de/sd-web/NlGIhzJ8OW0t/Faktenblatt_CO2-Emissionsfaktoren_01-2026_DE.pdf) | Gives EF by fuel and the **fossil share of waste in WIP (50.3 % in 2023, fossil EF 46.4 t CO2/TJ)**: settles the 50/50 convention. |
| [Faktenblatt EF for cantonal accounting (2018)](https://www.bafu.admin.ch/dam/de/sd-web/HnIzzj6OfDUU/EF_CO2_Berichterstattung_Kantone.pdf) | Provides an **average EF of Swiss DH in 2015: 161 g CO2/kWh (44.7 t CO2/TJ)** and specifies that DH/electricity are attributed to the energy sector, not to buildings: direct test of our `heat-district` and scope. |
| [VBSA – WIP key figures 2025 (Rytec, BFE/BAFU/VBSA mandate)](https://vbsa.ch/de/artikel/kennzahlen-kva-2025) | Annual figures per incineration plant (heat delivered, efficiency): links WIP heat of large DH networks to a documented source. |
| [BAFU – Agreement with WIPs](https://www.bafu.admin.ch/de/vereinbarung-mit-kehrichtverbrennungsanlagen) | Explains that the 29 WIPs are outside the ETS until 2030 and their CO2 weight: important to know before writing «DH emissions = fossil emissions». |

### 1.4 Per installation — large DH networks

| Document | Usefulness |
|---|---|
| [SwissPRTR – 2007-2024 data (XLSX)](https://bafu.admin.ch/dam/de/sd-web/CXgeZKcf8ez8/swissprtr-daten-2007-2024.xlsx) and [page](https://www.bafu.admin.ch/de/schadstoffregister-swissprtr) | Gives CO2 releases **per installation and per year**: building block for the `E_fossil = CO2 / EF` method on the largest networks without relying on their annual reports. |
| [BAFU – Emissions trading system (EHS/ETS)](https://www.bafu.admin.ch/de/ehs-anlagen) | Scope and rules of installations covered: indicates which plants have published emissions and which ones (WIPs) do not. |

### 1.5 Vaud scale (the model's geoscale)

| Document | Usefulness |
|---|---|
| [GHG methodology sheet – building heat, Canton of Vaud](https://www.vd.ch/fileadmin/user_upload/themes/environnement/climat/Bilan_carbone_2025/Methodo_Territoire/MET_chaleur_des_batiments_final.pdf) | Confirms the existence of a **Vaud «DH mix»** (DGE-DIREN survey, 2017) used for GHG accounting, with explicit assumptions (waste = 0, HP COP 3.5): cantonal target. |
| [Statistique Vaud – Heat sales by DH, T08.03.05 (since 1986)](http://vd.ch/fileadmin/user_upload/organisation/dfin/statvd/Dom_08/Tableaux/T08.03.05.xlsx) | Canton-wide DH heat sales series: the volume to be broken down by the Vaud mix. |
| [Statistique Vaud – Final consumption by energy carrier, T08.03.01](http://vd.ch/fileadmin/user_upload/organisation/dfin/statvd/Dom_08/Tableaux/T08.03.01.xlsx) | Vaud final consumption by carrier (including DH) since 1996: cantonal consistency check. |
| [Vaud – Energy statistics (indicator sheets)](https://www.vd.ch/environnement/energie/chiffres-cles-et-statistiques-energie-vaud) | Downloadable indicator sheets (including [ambient heat production](https://www.vd.ch/fileadmin/user_upload/themes/environnement/energie/fichiers_pdf/IND_08.02.05.62_Production_Chaleur-ambiante_Thermique.pdf), giving the share of water-to-water HPs in DH) to re-derive the renewable items. |
| [Vaud Energy Transition 2050 (StatVD)](http://www.vd.ch/fileadmin/user_upload/organisation/dfin/statvd/Publications/Prospective/09_Prospectif_energie_Etude.pdf) | 2050 forward-looking trajectories by carrier, including DH (668 → 1,460–1,779 GWh): **FTS** values for the lever. |

### 1.6 Link with the building register

| Document | Usefulness |
|---|---|
| [housing-stat – Merkmalkatalog 4.3 (final)](https://www.housing-stat.ch/catalog/fr/4.3/final) | Gives per building the generator (`GWAERZH*`) and the source (`GENH*`, including 7580/7581/7582 = DH): the key linking building → heating type, but without a mix. |

---

## 2. Three findings that shape the plan

1. **The BFE/FSO DH statistic is not a good mix target.** It covers only ~56 plants (>20 GWh), ~76 % of heat produced. The Steckbrief and the 2021 report say so explicitly. The main target should be the **ASCAD/TNS statistics** (self-reported mix, main + secondary energy), cross-checked with the SGS for the total volume.
2. **The 22.8 % vs 7 % fossil gap is documented** (2021 report): keeping only `EnergySource1` underestimates fossil by a factor of ~3.
3. **The Canton of Vaud already has a «DH mix» survey** (DIREN), used in its GHG balance, with explicit assumptions (waste = 0, HP COP 3.5): that is the cantonal constraint.

---

## 3. Mix calibration plan

### 3.1 Role of the three sources

| Source | What it provides | Role |
|---|---|---|
| BFE thermische Netze (micro) | network, capacity, energy, 1–2 sources, canton | structure + weights |
| ASCAD/TNS mix + SGS (macro) | TWh/% of DH per energy carrier | level (main equation) |
| CO2 stat + emission factors | fossil emissions | second block of equations (different linear form) |

The last two are not redundant: energy constrains the **mass** per carrier, CO2 the same mass **weighted by the EFs**. Two different linear forms on the same unknowns ⇒ better conditioning and an independent consistency test.

### 3.2 Notations and parameters

| Symbol | Definition | Unit | Value / source |
|---|---|---|---|
| $i$ | network index | — | 1,671 networks (1,381 with capacity) |
| $P_i$ | installed capacity of the network | MW | BFE thermische Netze |
| $E_i$ | energy delivered by the network | MWh/a | BFE thermische Netze (42 % of rows, 79 % of capacity) |
| $h_i = E_i / P_i$ | full-load hours | h/a | median 1,792 h |
| $S_i = \{s_{1i}, s_{2i}\}$ | 1 or 2 declared carriers | code 1–20 | BFE thermische Netze |
| $w_i$ | calibration weight of the network | TWh/a | $E_i$ if available, otherwise $P_i \cdot \hat h$ |
| $\phi$ | mapping table catalogue → model categories | — | §3.4 |
| $g(i)$ | pair family of the network | — | $(\phi(s_{1i}), \phi(s_{2i}))$ |
| $\theta_g$ | energy share of $s_2$ in family $g$ | % (0–1) | **unknown**, bounded $[0, 0.5]$ |
| $\kappa_i$ | intra-family shape factor | — | 1 by default (optional) |
| $b_m$ | delivered heat target by model category | TWh/a | TNS/VFS (mix) × SGS (volume), year $t$ |
| $q_m$ | co-products (waste, cogeneration) | TWh/a | power / industry interfaces |
| $x^0$ | contribution of single-source networks | TWh/a | computed (§3.6) |
| $A$ | gain matrix of the unknowns | TWh/a | computed (§3.6) |
| $W$ | weight matrix of the fit | 1/TWh² | $\mathrm{diag}(1/\sigma_m^2)$ |
| $c_m$ | emission factor of carrier $m$ | t CO2/TWh | BAFU fact sheet (1 g/kWh = 1,000 t/TWh) |
| $e$ | DH CO2 emission target | t CO2/a | CO2 stat / TNS |
| $\eta_m$ | efficiency of carrier $m$ | — | `bld_heat-district-efficiency` |

### 3.3 Step 0 — fix the conventions

To be settled before any calculation:

- **Base year**: 2015 (the model's OTS year). Check availability of the targets for 2015.
- **Scope**: delivered heat vs produced heat (losses ~11.6 % according to ASCAD); the mix and the volume must be on the same scope.
- **Waste**: 50/50 convention (fossil share 50.3 % in 2023, fossil EF 46.4 t CO2/TJ) vs waste incineration counted as non-fossil. Direct impact on CO2.
- **Heat pumps**: heat delivered by a HP is partly ambient (renewable) and partly electricity; decide whether electricity is already counted on the power module side.
- **Biogas and nuclear heat**: no dedicated category in the lever (7 categories). Decide: drop, aggregate, or add.

### 3.4 Step 1 — catalogue → model mapping, then reduction of unknowns

Mapping of the 18 catalogue codes to the 7 lever categories (`gas-ff-natural`, `liquid-ff-heatingoil`, `solid-ff-coal`, `solid-bio`, `heat-ambient`, `heat-geothermal`, `heat-solar`) and the co-products:

| Catalogue code | Model category | Remark |
|---|---|---|
| 1 heating oil, 2 gas, (coal absent from CSV) | `liquid-ff-heatingoil`, `gas-ff-natural`, `solid-ff-coal` | direct |
| 4 wood logs, 5 wood chips, 6 pellets | `solid-bio` (merged) | pellets+chips pair not identifiable |
| 7 biogas | — | no category: to be decided |
| 10 lake/river + HP, 13 air + HP, 15 wastewater + HP | `heat-ambient` | |
| 11 groundwater + HP, 12 geothermal + HP | `heat-geothermal` (convention to be fixed) | |
| 20 solar thermal | `heat-solar` | |
| 3 gas CHP, 8 biogas CHP | co-product via `power` interface | outside the lever |
| 14 industrial waste heat, 16 waste incineration | co-product via `industry` interface (common variable) | waste incineration and industry indistinguishable |
| 17 nuclear, 18 tunnel | nothing / heat-ambient | ~1 % of capacity |

Reduction of unknowns: one share $\theta_g$ per **pair family** (not per network) to go from 506 unknowns to ~8. Observed families (506 two-source networks):

| Family (dominant pairs) | No. of networks |
|---|---|
| wood + heating oil | 180 |
| wood + gas | 90 |
| gas + heating oil | 16 |
| biogas CHP + wood | 13 |
| gas + gas CHP | 13 |
| lake/river + HP + gas | 12 |
| heating oil + gas CHP | 11 |
| groundwater + HP + gas | 11 |
| pellets + wood | 9 |
| solar + wood | 9 |
| industrial waste heat + gas | 8 |
| heating oil + wastewater + HP | 7 |

Useful empirical facts: 1,165 single-source networks / 506 two-source; 79 % of two-source networks have a fossil source2; 359 networks are «non-fossil source1 + fossil source2» versus 6 in the opposite order; two-source networks carry 62 % of capacity and run 1,692 h versus 1,844 h (1,680 vs 2,000 h at equal capacity), reflecting backup peaking that adds MW without MWh.

Assumptions to document:
- **A0**: a single-source network draws 100 % of its energy from its only source ($\theta = 0$).
- **A1**: the export order $s_1, s_2$ is meaningful (base vs peak) — empirically true (359 vs 6).

### 3.5 Step 2 — weight in TWh, not in MW

- Target in TWh/a ⇒ weights in TWh/a: $w_i = E_i \cdot 10^{-6}$ for the 677 networks with a valid energy value (after removing the aberrant entry `Wärmeverbund Alupak`, 23 TWh).
- For networks without `Energy` (21 % of capacity), extrapolate: $w_i = P_i \cdot \hat h \cdot 10^{-6}$ with $\hat h$ the median or depending on the size class. Reconstructed total ≈ 8.5 TWh (consistent with the 2021 report: «Liste TN 2021: 8.5 TWh»).
- Do not weight by $P_i$ without conversion: the target is a flow, not a capacity; the two mixes differ by up to ~1.5 pp on rare carriers (nuclear ×2, gas CHP 3.7 vs 2.2 %), and power weighting mechanically inflates the share of the secondary source.

### 3.6 Step 3 — the equations

Let $m \in M$ be a model carrier category. The share attributed to carrier $m$ in network $i$ is:

$$x_{i,m} = (1-\theta_{g(i)})\,\mathbf{1}[\phi(s_{1i})=m] + \theta_{g(i)}\,\mathbf{1}[\phi(s_{2i})=m]$$

**Equation 1 — energy balance per carrier**:

$$b_m - q_m = \sum_i w_i\, x_{i,m}$$

Separating single-source and two-source networks:

$$b_m - q_m = x^0_m + \sum_{g} \theta_g\, A_{m,g}$$

with

$$x^0_m = \sum_{i \in I_1} w_i\,\mathbf{1}[\phi(s_{1i})=m]$$

$$A_{m,g} = \sum_{\substack{i \in I_2 \\ g(i)=g}} w_i\,\Big(\mathbf{1}[\phi(s_{2i})=m] - \mathbf{1}[\phi(s_{1i})=m]\Big)$$

In matrix form:

$$A\,\theta = r, \qquad r = b - q - x^0$$

$A$ has the structure of a gain matrix: increasing $\theta_g$ transfers energy from the main source to the secondary source within family $g$ (positive entries on $s_2$, negative on $s_1$).

**Equation 2 — CO2 constraint**:

$$e = \sum_m c_m\,\big(x^0_m + (A\theta)_m + q^{\text{fossil}}_m\big)$$

that is

$$\underbrace{(c^\top A)}_{1 \times |G|}\,\theta = e - c^\top (x^0 + q^{\text{fossil}})$$

$c_m$ is the carrier's emission factor (t CO2/TWh). Only gas, heating oil, coal and the fossil half of waste ($c_{\text{fossil}}$ derived from 46.4 t CO2/TJ × 50.3 %) contribute.

**Internal check**: the implicit emission factor of the reconstructed DH,

$$\mathrm{EF}_{DH} = \frac{e}{\sum_m \big(x^0_m + (A\theta)_m + q_m\big)}$$

must come back to ≈ 44.7 t CO2/TJ (161 g CO2/kWh) for 2015 (BAFU fact sheet). This is a free consistency test.

### 3.7 Step 4 — bounded least squares and diagnostics

Unknown $\theta \in [0, 0.5]^{|G|}$. Solution:

$$\hat\theta = \arg\min_{\theta \in [0, 0.5]^{|G|}} \big(r - A\theta\big)^\top W \big(r - A\theta\big)$$

with $W = \mathrm{diag}(1/\sigma_m^2)$ (variance of the targets); add the CO2 row by stacking $c^\top A$ into $A$ and the corresponding right-hand side into $r$.

Unconstrained solution: $\hat\theta = (A^\top W A)^{-1} A^\top W r$; covariance $\mathrm{Cov}(\hat\theta) = \sigma^2 (A^\top W A)^{-1}$.

Diagnostics to produce before interpreting:
- rank and conditioning of $A^\top W A$ (merging families are not identifiable);
- leverage of each $\theta_g$, share of active bounds;
- residual per carrier: a systematic residual on gas often signals a **mapping/scope** error, not a wrong $\theta$;
- if a bound is hit (0 or 0.5), the model is misspecified for that family.

### 3.8 Step 5 — out-of-sample validation

- Fit on the **energy** block (base year 2015), test on the 2015 **CO2** block: residuals should be of the same order as the uncertainty.
- Repeat on 2016–2019 if the annual tables exist: if $\hat\theta$ drifts, $\theta$ becomes a time series (OTS) rather than a scalar.
- Publish a range: lower bound $\theta = 0$ (source2 ignored) and «physical» upper bound (e.g. 0.5), in addition to the calibrated estimate.

### 3.9 Step 6 — the documented head first

The fit must be done in two stages:

1. Identify the largest networks (top 10 = 31 % of CH capacity, top 20 = 40 %, top 50 = 53 %; Vaud: 70 networks, 332.6 MW, the Lausanne Tridel DH network alone = 137 MW) and retrieve their documented mix (annual reports, SwissPRTR/ETS via the $E_{\text{fossil}} = \text{CO2}/\text{EF}$ method, cantonal balances).
2. **Subtract** their contribution from $b$ and $q$ (they become part of $x^0$), then calibrate $\theta$ on the remainder (the tail). Otherwise the tail absorbs the errors of the head.

Output: $\theta$ applies to the tail only; the head has an explicit mix with provenance (name, operator, year, shares, URL, page).

### 3.10 Step 7 — conversion to the lever unit

Point to check in `district_heating_module.py`: the lever `bld_heat-district-technology-fuel` is multiplied by `bld_heat-district-efficiency` and then normalised; it is therefore in **final energy / demand shares**, not in delivered heat (and the code already contains a `FIXME` about a double application of efficiency).

If the calibrated mix $b_m$ is in delivered heat, convert it before writing it into the lever:

$$\tilde b_m = \frac{b_m / \eta_m}{\sum_{m'} b_{m'}/\eta_{m'}}$$

with $\eta_m$ the carrier efficiency (COP > 1 for HPs, ~0.9 for boilers, 1 for waste heat/waste incineration). Without this conversion, the «ambient» share is overestimated by a factor COP.

### 3.11 Output and governance

- Parameter table: one row per family/year with $\hat\theta$, interval, source and update date.
- Curated «head» table with provenance per network-year.
- Coverage indicator: % of capacity documented vs derived from the prior.
- OTS values of the lever for 1990–2015; the FTS remains a scenario choice (the Vaud 2050 trajectories can serve as a starting point).

### 3.12 What remains irreducible

$\theta$ is an **average share per network type**, not a physical truth per network. The distribution tail is a statistical construction, the head is documented. Hence: publish the result with its coverage and a range rather than a point.

---

## 4. Decisions to be settled before coding

1. Biogas and nuclear heat: drop, aggregate or add a category?
2. Groundwater + HP / geothermal + HP: `heat-geothermal` or `heat-ambient`?
3. Delivered heat → final energy convention (and exact unit expected by the lever).
4. Waste convention (50/50 or not) consistent between the energy equation and the CO2 equation.
5. Base year and availability of the 2015 targets (TNS/SGS/CO2).

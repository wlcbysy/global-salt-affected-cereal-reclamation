# Root-zone pedology, hydrology, and farm economics govern amendment allocation in global salt-affected cereal soils

**Shu-Yang Yu** (College of Agronomy, Hebei Agricultural University; ORCID: `0009-0007-9482-1174`) and **Xiaobing Yu** (Ulanqab Open University).

Code, processed 5-arcminute root-zone layers, and harmonized field data accompanying a Research Article prepared for *CATENA*. The Global-v5 framework couples a thickness-averaged 0–40 cm Harmonized World Soil Database (HWSD v2.0) root-zone reconstruction (15.78 Mha physical; 5.72 Mha irrigated) cross-checked against the FAO Global Map of Salt-Affected Soils (GSASmap v1.0.0) with a dual-metric correlated and hierarchical effects three-level restricted maximum likelihood (CHE-3-level REML) meta-analysis of 214 clean open-field studies (75 three-cereal studies, 573 treatment–control pairs), 0.5-degree linear programming, Grain–NPV Pareto frontiers, 500 correlated Monte Carlo draws, a 64-regime sensitivity lattice, Gridded Livestock of the World (GLW4) manure routing in India and Pakistan, 10 strictly ex-ante farm-budget benchmarks, Shapley hydrological bottleneck attribution, an 84-cell credit-guarantee matrix, and IPCC multi-gas greenhouse-gas accounting.

Under base 2020 prices and backfilled livestock manure supply, profitable irrigated reclamation (E0) spans 2.39 Mha (Monte Carlo median 2.26 Mha; 90% CI 1.69–2.90 Mha), generating 18.76 Mt of 6-year grain and US$2.84 billion in farmer net present value (1.98 Mha and US$1.17 billion under strict observed-variance calibration). Holding feasibility caps identical isolates 28.5% pure pathway switching between grain and profit maximization (+6.1% NPV, −5.9% grain), while a fixed-crop Pareto compromise retains 97.1% of grain and 88.1% of attainable NPV gains. Calcium pathways hold 54.7–96.3% of viable area across 64 sensitivity regimes (98.0–100% within verified GSASmap sodic strata), shifting from *gypsum–manure* toward solo gypsum under fuel-tight Indian manure haulage. Ex-ante farm budgets reproduce 16/21 profitability signs (5/5 strictly independent out-of-core units) and 4/6 yearly participatory B:C crossings. Irrigation water scarcity explains 91.5% of the 1.80 Mha irrigated hydrological gap; parcel-targeted subsurface drainage (social BCR 2.21) and rationed credit guarantees outperform blanket subsidies, while industrial byproduct FGD gypsum feebates curb net paddy emissions.

---

## Repository contents

Every script in `02_Code/` uses strictly repository-relative paths (`ROOT = Path(__file__).resolve().parents[2]`) with zero machine-specific paths. Optional overrides (`SUPPLEMENTAL_SOURCE_CSV`, `NATURAL_EARTH_DIR`) are supported via environment variables or command-line flags.

| Path | Contents |
| --- | --- |
| `02_Code/` | All 15 portable Python scripts covering root-zone pedology, FAO GSASmap cross-checks, FAO GLW4 manure transport, supplemental pair curation, CHE-3-level REML meta-analysis, co-application residual audits, ex-ante economic validation, 0.5-degree LP + 500-draw Monte Carlo optimization, public-finance/GHG policies, and publication figures |
| `04_Tables/` | All 44 locked Global-v5 analytical CSV tables (+ 2 supporting macro CSVs): parameter ledgers, CHE-REML estimates, ex-ante & B:C threshold validation, 64-regime ranking stability, Pareto frontiers, co-application factorial/residual audits, GLW4 transport LPs, GSASmap cross-checks, Shapley hydrology, 84-cell guarantee matrices, and Monte Carlo summaries |
| `01_Data/04_Spatial_Data/Processed/` | Processed 5-arcminute root-zone soil raster (`HWSD2_Rootzone40_v5_5arcmin.tif`, 12 bands), metadata JSON (`HWSD2_Rootzone40_v5_Metadata.json`), and aggregated three-cereal physical area raster (`SPAM2020_3Cereal_Area_5arcmin.tif`) |
| `01_Data/04_Spatial_Data/Raw/FAO_GSASmap/` | FAO GSASmap v1.0.0 Topsoil (`GSAS0305km.tif`, 0–30 cm) and Subsoil (`GSAS1005km.tif`, 30–100 cm) GeoTIFFs, legend CSV/SLD, WCS XML metadata, and SHA-256 verification note |
| `01_Data/03_Analysis_Input/` | Curated 0.5-degree base table (`Global_v5/Global_v5_HWSD2_Rootzone40_05deg_Base.csv`), E0 allocations (`Global_v5/Global_v5_E0_Primary_Allocations.csv`), supplemental source & curated CSVs (`Global_v5/Supplemental_*.csv`), `Global_2020/Scenario_Inputs.json`, and `Fulltext_Economic_Records_Clean.csv` |
| `01_Data/04_Spatial_Data/Raw/{Natural_Earth,WorldClim_2_1}/` & `01_Data/05_Material_Supply_and_Costs/Raw/` | Compact public Natural Earth (1:50M & 1:110M), WorldClim 2.1 (10-arcminute `bio_1` / `bio_12`), OWID, and FAOSTAT macro inputs required to run optimization and figure generation offline |
| `03_Figures/Global_v5/ga_assets/` | Botanical cutaway assets used to compile the Graphical Abstract (`03_Figures/Global_v5/` receives regenerated main and supplemental figures) |
| `00_Project/03_QA/` | Citation, live DOI resolution, and acronym verification audit log (`Citation_DOI_and_Acronym_Audit_v5.md`) |
| `requirements.txt` & `LICENSE` | Pinned Python 3.14.8 package versions and dual MIT (code) / CC BY 4.0 (data) open licenses |

Multi-gigabyte external raw archives (`FAO_HWSD2` 1.8 GB, raw `SPAM2020` 1.1 GB, `FAO_GLW4_2020` ~80 MB) are linked via permanent DOIs in `Manuscript Table 5` (see Level 2 below); all pre-computed spatial inputs are bundled here so Level 1 workflows execute completely offline.

---

## Environment

The reference run used CPython 3.14.8. Package versions are pinned in `requirements.txt`. Run commands from the repository root:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export MPLBACKEND=Agg
```

---

## Level 1 — Offline end-to-end verification (zero external downloads)

Using the bundled harmonized tables and processed spatial layers in `01_Data/` and `04_Tables/`, the core curation, factorial/residual audits, ex-ante validation, global optimization, public-finance/GHG sweeps, and figure scripts run directly offline:

```sh
# 1. Supplemental open-field pair curation (22 bundled source studies + 2 direct factorial tables)
python3 02_Code/03_Meta_Analysis/curate_supplemental_field_pairs_v5.py

# 2. Co-application equal-dose factorial, feedstock subgroup & multi-year residual audit
python3 02_Code/03_Meta_Analysis/audit_coapp_multiyear_residuals_v5.py

# 3. Ex-ante non-circular empirical farm-budget validation & B:C crossing benchmark
python3 02_Code/04_Economic_Model/rebuild_econ_validation_v5.py

# 4. Global-v5 0.5-deg LP optimization, matched-set controls, Pareto frontiers, 64-regime grid, Shapley hydrology & 500-draw MC
python3 02_Code/04_Economic_Model/global_v5_bioeconomic_model.py

# 5. IPCC 2019 paddy CH4-N2O accounting, permanence carbon sweeps & symmetric public finance
python3 02_Code/04_Economic_Model/run_policy_v5.py

# 6. Main Figures 1-6, Supplemental Figures S1-S5 & Graphical Abstract
python3 02_Code/06_Figures_Tables/plot_main_figs_v5.py
python3 02_Code/06_Figures_Tables/plot_si_and_ga_v5.py
```

---

## Level 2 — Optional full upstream reconstruction from raw public archives

Regenerating the processed 5-arcminute root-zone GeoTIFFs, raw HWSD v2.0 × SPAM 2020 × FAO GSASmap cross-checks, GLW4 manure hauling LPs, or 2020 producer price backfill from scratch requires the external public archives cited in Table 5 (`FAO HWSD v2.0` DOI: `10.4060/cc3823en`; `IFPRI SPAM 2020` DOI: `10.7910/DVN/SWPENT`; `FAO GLW4 2020`):

```sh
python3 02_Code/03_Public_Data/download_public_data.py
python3 02_Code/03_Public_Data/supplement_missing_2020_grain_prices.py
python3 02_Code/03_Public_Data/build_hwsd2_saline_sodic_typology_v5.py
python3 02_Code/03_Public_Data/crosscheck_fao_gsasmap_v5.py
python3 02_Code/03_Public_Data/analyze_glw4_manure_transport_v5.py
python3 02_Code/03_Meta_Analysis/build_fulltext_analysis_tables.py
python3 02_Code/03_Meta_Analysis/extract_fig1_paired_soil_gps_regime.py
python3 02_Code/03_Meta_Analysis/run_multilevel_meta_v5.py
```

#!/usr/bin/env python3
"""Global v5 Manually Audited Empirical Economic Validation Dataset (Block 3).

Completely eliminates all contamination defects found in v4 empirical validation:
  1. Eliminates substring bugs ('char' matching 'recharge structure'; 'manure' matching 'green manure').
  2. Eliminates whole-PDF `materials_pdf` fallback completely.
  3. Properly annualizes multi-year cumulative budgets (dividing 2-yr cumulative by 2 in
     10.1038/s41598-023-37823-5 and 3-yr cumulative by 3 in 10.1002/ird.377), deduplicates
     10.1002/ird.377, pairs within each experimental site/season, and fixes country tag for
     10.3390/app13031436 (Pakistan, PKR/USD).
  4. Explicitly distinguishes grain-only farm-gate accounting vs pyrolysis co-product / carbon-credit
     accounting boundaries for Biochar (Wang et al. 2025 vs 10.3389/fpls.2025.1503943).
  5. Logs EVERY legacy v4 study and candidate study with explicit INCLUDE/EXCLUDE disposition in
     `04_Tables/Global_v5_Empirical_Econ_Audit_Log.csv`.

Outputs:
  - 04_Tables/Global_v5_Empirical_Econ_Validation_Pairs.csv
  - 04_Tables/Global_v5_Empirical_BC_Ratios.csv
  - 04_Tables/Global_v5_Empirical_Econ_Audit_Log.csv
  - 04_Tables/Global_v5_Independent_Farm_Budgets_Extended.csv
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ECON_CSV = ROOT / "01_Data/03_Analysis_Input/Fulltext_Economic_Records_Clean.csv"
TABLES = ROOT / "04_Tables"

# Verified FAOSTAT Exchange_rate (LCU per 1 USD) & FAOSTAT Macro_Key_Indicators US GDP implicit price deflators (all standardized uniformly to real 2020 USD)
FX_2020 = {"USD": 1.0, "CNY": 6.9008, "INR": 74.10, "PKR": 161.84, "EGP": 15.82}
FX_EGY_2017 = 17.782534       # Post-float 2016/2017 Egyptian wheat season (FAOSTAT 2017)
FX_IND_2017_19 = 67.977125    # FAOSTAT 2017-2019 avg INR/USD
FX_CHN_2020_23 = 6.792725     # FAOSTAT 2020-2023 avg CNY/USD
FX_PAK_2005_06 = (59.514475 + 60.271335) / 2.0  # 59.892905 PKR/USD (FAOSTAT Exchange_rate)
FX_PAK_2008_09 = (70.408033 + 81.712892) / 2.0  # 76.060463 PKR/USD (FAOSTAT Exchange_rate)
# US GDP implicit price deflator ratios from FAOSTAT Macro_Key_Indicators (Nominal US$ / 2015 constant US$; 2020 = 1.082840):
US_GDP_DEF_2001_TO_2020 = 1.417131
US_GDP_DEF_2001_04_TO_2020 = 1.082840 / ((0.764107 + 0.775981 + 0.791301 + 0.812580) / 4.0)  # 1.377672
US_GDP_DEF_2005_06_TO_2020 = 1.082840 / 0.850983  # 1.272458
US_GDP_DEF_2008_09_TO_2020 = 1.082840 / ((14769862 / 16331050 + 14478067 / 15910280) / 2.0)  # 1.208294
US_GDP_DEF_2015_TO_2020 = 1.082840
US_GDP_DEF_2016_TO_2020 = 1.072646
US_GDP_DEF_2017_TO_2020 = 1.053775
US_GDP_DEF_2017_19_TO_2020 = 1.032202
US_GDP_DEF_2017_20_TO_2020 = 1.023959
US_GDP_DEF_2018_20_TO_2020 = 1.014391
US_GDP_DEF_2020_23_TO_2020 = 0.924413


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    ec = pd.read_csv(ECON_CSV, low_memory=False)
    ec["raw_value"] = pd.to_numeric(ec["raw_value"], errors="coerce")

    # =========================================================================
    # PART 1: 100% MANUALLY AUDITED, SITE-PAIRED, PROPERLY ANNUALIZED DELTA NR
    # (Every single record verified directly against fulltext.sqlite3 or primary PDF!)
    # =========================================================================
    pairs = []

    def add_pair(
        doi, country, crop, pathway, tr, ck, nr_t, nr_c, divisor, boundary, note,
        obs_horizon_yr=1.0, n_applications=1, crop_seasons_per_yr=1,
        price_currency="USD", price_year="2020",
        includes_byproduct_straw=False, includes_subsidy=False,
        validation_use="cashflow_delta_nr_primary",
    ):
        dnr = (nr_t - nr_c) / divisor
        pairs.append({
            "doi": doi,
            "country": country,
            "crop": crop,
            "pathway": pathway,
            "treatment_group": tr,
            "control_group": ck,
            "nr_T_raw_usd_ha": round(nr_t, 2),
            "nr_C_raw_usd_ha": round(nr_c, 2),
            "annualization_years": divisor,
            "obs_horizon_yr": float(obs_horizon_yr),
            "n_applications": int(n_applications),
            "crop_seasons_per_yr": int(crop_seasons_per_yr),
            "price_currency": price_currency,
            "price_year": str(price_year),
            "includes_byproduct_straw": bool(includes_byproduct_straw),
            "includes_subsidy": bool(includes_subsidy),
            "validation_use": validation_use,
            "delta_nr_usd_ha_yr": round(dnr, 1),
            "accounting_boundary": boundary,
            "profitable_empirical": dnr > 0,
            "audit_note": note,
        })

    # 1. 10.47587/sa.2021.2405 (Egypt, Wheat, 2016/2017, L.E./ha -> 2017 FX 17.7825 * US_GDP_DEF_2017_TO_2020 -> 2020 USD)
    # Verified rows: Gypsum 0 = 6038.9, Gypsum 9.52 t/ha = 6651.4; FYM 0 = 4681.5, FYM 35.7 m3/ha = 7838.5
    egp_to_usd20 = US_GDP_DEF_2017_TO_2020 / FX_EGY_2017
    add_pair("10.47587/sa.2021.2405", "Egypt", "Wheat", "gypsum",
             "Gypsum 9.52 t/ha", "Gypsum 0 t/ha", 6651.4 * egp_to_usd20, 6038.9 * egp_to_usd20,
             1.0, "grain_only_farmgate", "Annual 2016/2017 wheat net return (2017 FX * US GDP deflator -> 2020 USD)",
             obs_horizon_yr=1.0, n_applications=1, crop_seasons_per_yr=1,
             price_currency="EGP", price_year="2016-2017")
    add_pair("10.47587/sa.2021.2405", "Egypt", "Wheat", "manure",
             "FYM 35.7 m3/ha", "FYM 0 m3/ha", 7838.5 * egp_to_usd20, 4681.5 * egp_to_usd20,
             1.0, "grain_only_farmgate", "Annual 2016/2017 wheat net return (2017 FX * US GDP deflator -> 2020 USD)",
             obs_horizon_yr=1.0, n_applications=1, crop_seasons_per_yr=1,
             price_currency="EGP", price_year="2016-2017")

    # 2. 10.1007/s10333-006-0043-9 (Pakistan, Rice, 2001, US$/ha * US_GDP_DEF_2001_TO_2020 -> 2020 USD)
    # T1-T3 (SAG) & T6 (sulfuric acid) excluded as non-core water/acid treatments!
    add_pair("10.1007/s10333-006-0043-9", "Pakistan", "Rice", "gypsum",
             "T5 (soil-applied gypsum)", "T0 (control)", 364.0 * US_GDP_DEF_2001_TO_2020, 261.0 * US_GDP_DEF_2001_TO_2020,
             1.0, "grain_only_farmgate", "Single rice season 2001 Faisalabad (deflated by US GDP 2001->2020); SAG/H2SO4 excluded",
             obs_horizon_yr=1.0, n_applications=1, crop_seasons_per_yr=1,
             price_currency="USD", price_year="2001")
    add_pair("10.1007/s10333-006-0043-9", "Pakistan", "Rice", "manure",
             "T4 (FYM 15 t/ha)", "T0 (control)", 469.0 * US_GDP_DEF_2001_TO_2020, 261.0 * US_GDP_DEF_2001_TO_2020,
             1.0, "grain_only_farmgate", "Single rice season 2001 Faisalabad (deflated by US GDP 2001->2020)",
             obs_horizon_yr=1.0, n_applications=1, crop_seasons_per_yr=1,
             price_currency="USD", price_year="2001")

    # 3. 10.3390/agronomy13041128 (India, Rice-Wheat system, pooled 2017-19, INR x10^3/ha -> 2017-19 FX * US GDP deflator -> 2020 USD)
    # N0 (unamended) = 130.60 kINR/ha, N1 (Gypsum 7.5 t/ha) = 146.13 kINR/ha (annual Rice-Wheat system)
    inr_to_usd20 = US_GDP_DEF_2017_19_TO_2020 / FX_IND_2017_19
    add_pair("10.3390/agronomy13041128", "India", "Rice-Wheat", "gypsum",
             "N1 (gypsum 7.5 t/ha)", "N0 (unamended)", 146.13 * 1000 * inr_to_usd20, 130.60 * 1000 * inr_to_usd20,
             1.0, "grain_only_farmgate", "Annual pooled 2017-19 rice-wheat net return (2017-19 FX * US GDP deflator -> 2020 USD); N2 pressmud & RSC water excluded",
             obs_horizon_yr=3.0, n_applications=1, crop_seasons_per_yr=2,
             price_currency="INR", price_year="2017-2019")

    # 4. 10.1038/s41598-023-37823-5 (India, Rice-Wheat, 2-year cumulative Year 1+2 US$/ha -> /2 * US_GDP_DEF_2018_20_TO_2020)
    # T1 Control Yr1+2 = +10; T2 Gypsum 50% GR = -100; T3 un-enriched MSW compost 10 t/ha = +480;
    # T4 enriched MSW compost = +460; T5 Gypsum 25% GR + MSW compost = +900; T6 Gypsum 25% GR + enriched MSW = +990
    d_41598 = US_GDP_DEF_2018_20_TO_2020
    add_pair("10.1038/s41598-023-37823-5", "India", "Rice-Wheat", "gypsum",
             "T2: gypsum @ 50% GR", "T1: control", -100.0 * d_41598, 10.0 * d_41598,
             2.0, "grain_only_farmgate", "2-yr cumulative / 2 * US GDP deflator 2018-20->2020 (Year 1 capital outlay still paying back)",
             obs_horizon_yr=2.0, n_applications=1, crop_seasons_per_yr=2,
             price_currency="USD", price_year="2018-2020")
    add_pair("10.1038/s41598-023-37823-5", "India", "Rice-Wheat", "compost",
             "T3: un-enriched MSW compost @ 10 t/ha", "T1: control", 480.0 * d_41598, 10.0 * d_41598,
             2.0, "grain_only_farmgate", "2-yr cumulative / 2 * US GDP deflator 2018-20->2020",
             obs_horizon_yr=2.0, n_applications=1, crop_seasons_per_yr=2,
             price_currency="USD", price_year="2018-2020")
    add_pair("10.1038/s41598-023-37823-5", "India", "Rice-Wheat", "compost",
             "T4: enriched MSW compost @ 10 t/ha", "T1: control", 460.0 * d_41598, 10.0 * d_41598,
             2.0, "grain_only_farmgate", "2-yr cumulative / 2 * US GDP deflator 2018-20->2020",
             obs_horizon_yr=2.0, n_applications=1, crop_seasons_per_yr=2,
             price_currency="USD", price_year="2018-2020")
    add_pair("10.1038/s41598-023-37823-5", "India", "Rice-Wheat", "gypsum_manure",
             "T5: gypsum 25% GR + MSW compost 10 t/ha", "T1: control", 900.0 * d_41598, 10.0 * d_41598,
             2.0, "grain_only_farmgate", "2-yr cumulative / 2 * US GDP deflator 2018-20->2020; co-application",
             obs_horizon_yr=2.0, n_applications=1, crop_seasons_per_yr=2,
             price_currency="USD", price_year="2018-2020")
    add_pair("10.1038/s41598-023-37823-5", "India", "Rice-Wheat", "gypsum_manure",
             "T6: gypsum 25% GR + enriched MSW compost 10 t/ha", "T1: control", 990.0 * d_41598, 10.0 * d_41598,
             2.0, "grain_only_farmgate", "2-yr cumulative / 2 * US GDP deflator 2018-20->2020; co-application",
             obs_horizon_yr=2.0, n_applications=1, crop_seasons_per_yr=2,
             price_currency="USD", price_year="2018-2020")

    # 5. 10.3390/app13031436 (Pakistan — fixed from India!, Wheat & Maize, 3-yr single-app trial per-crop annual US$/ha * US_GDP_DEF_2017_20_TO_2020)
    sub_app = ec[(ec["doi"] == "10.3390/app13031436") & (ec["metric_category"] == "Net_Return_Profit") & (ec["raw_unit"] == "USD ha-1")].copy()
    for (crop_a, per_a), grp in sub_app.groupby(["crop", "period"]):
        ck_rows = grp[grp["group"] == "Control"]
        if ck_rows.empty:
            continue
        ck_v = float(ck_rows["raw_value"].iloc[0]) * US_GDP_DEF_2017_20_TO_2020
        for _, r in grp[grp["group"] != "Control"].iterrows():
            g = str(r["group"]).strip()
            if g == "G100":
                pw = "gypsum"
            elif g in ("FYM + G50", "PM + G50"):
                pw = "gypsum_manure"
            else:
                continue  # GM + G50 is green manure + gypsum
            add_pair("10.3390/app13031436", "Pakistan", str(crop_a), pw,
                     f"{g} ({per_a})", f"Control ({per_a})", float(r["raw_value"]) * US_GDP_DEF_2017_20_TO_2020, ck_v,
                     1.0, "grain_plus_straw_farmgate", "Per-crop annual USD/ha across 3-yr trial (* US GDP deflator 2017-20->2020); includes grain+biomass sale",
                     obs_horizon_yr=3.0, n_applications=1, crop_seasons_per_yr=1,
                     price_currency="USD", price_year="2017-2020",
                     includes_byproduct_straw=True)

    # 6. 10.1002/ird.377 (Pakistan, Rice-Wheat rotation, 4 field sites, 3-year cumulative 2001-2004 US$/ha -> /3 * US_GDP_DEF_2001_04_TO_2020)
    ird_sites = [
        ("Site 1", 694.0, 1464.0, 991.0, 958.0),
        ("Site 2", 2058.0, 2391.0, 2048.0, 2065.0),
        ("Site 3", 1686.0, 1778.0, 1558.0, 1441.0),
        ("Site 4", 1479.0, 1878.0, 1532.0, 1488.0),
    ]
    d_377 = US_GDP_DEF_2001_04_TO_2020
    for sname, ck_v, g50, fm, g25fm in ird_sites:
        add_pair("10.1002/ird.377", "Pakistan", "Rice-Wheat", "gypsum",
                 f"G50 ({sname})", f"Control ({sname})", g50 * d_377, ck_v * d_377,
                 3.0, "grain_plus_straw_farmgate", "Deduplicated 3-yr cumulative / 3 * US GDP deflator 2001-04->2020; paired within site",
                 obs_horizon_yr=3.0, n_applications=1, crop_seasons_per_yr=2,
                 price_currency="USD", price_year="2001-2004", includes_byproduct_straw=True)
        add_pair("10.1002/ird.377", "Pakistan", "Rice-Wheat", "manure",
                 f"FM 25 t/ha ({sname})", f"Control ({sname})", fm * d_377, ck_v * d_377,
                 3.0, "grain_plus_straw_farmgate", "Deduplicated 3-yr cumulative / 3 * US GDP deflator 2001-04->2020 (3 annual FM apps); paired within site",
                 obs_horizon_yr=3.0, n_applications=3, crop_seasons_per_yr=2,
                 price_currency="USD", price_year="2001-2004", includes_byproduct_straw=True)
        add_pair("10.1002/ird.377", "Pakistan", "Rice-Wheat", "gypsum_manure",
                 f"G25 + FM ({sname})", f"Control ({sname})", g25fm * d_377, ck_v * d_377,
                 3.0, "grain_plus_straw_farmgate", "Deduplicated 3-yr cumulative / 3 * US GDP deflator 2001-04->2020 (G25 once + 3 annual FM); paired within site",
                 obs_horizon_yr=3.0, n_applications=3, crop_seasons_per_yr=2,
                 price_currency="USD", price_year="2001-2004", includes_byproduct_straw=True)

    # 7. 10.3389/fpls.2025.1503943 (China, Maize, Hetao 2015 & 2016, US$/ha * year-specific US GDP deflator -> 2020 USD)
    d_15, d_16 = US_GDP_DEF_2015_TO_2020, US_GDP_DEF_2016_TO_2020
    add_pair("10.3389/fpls.2025.1503943", "China", "Maize", "straw",
             "BJ (corn straw 10 t/ha, 2015)", "CK (2015)", 2800.0 * d_15, 3050.0 * d_15,
             1.0, "grain_only_farmgate", "Verified BJ = corn straw 10 t/ha annually (2015 Yr1 * US GDP deflator 2015->2020)",
             obs_horizon_yr=2.0, n_applications=2, crop_seasons_per_yr=1,
             price_currency="USD", price_year="2015-2016")
    add_pair("10.3389/fpls.2025.1503943", "China", "Maize", "straw",
             "BJ (corn straw 10 t/ha, 2016)", "CK (2016)", 3350.0 * d_16, 3100.0 * d_16,
             1.0, "grain_only_farmgate", "Verified BJ = corn straw 10 t/ha annually (2016 Yr2 * US GDP deflator 2016->2020)",
             obs_horizon_yr=2.0, n_applications=2, crop_seasons_per_yr=1,
             price_currency="USD", price_year="2015-2016")
    add_pair("10.3389/fpls.2025.1503943", "China", "Maize", "biochar_coproduct",
             "B15 (biochar 15 t/ha + pyrolysis co-products, 2015)", "CK (2015)", 3500.0 * d_15, 3050.0 * d_15,
             1.0, "includes_pyrolysis_coproducts", "Income credits wood vinegar, tar & syngas revenue (2015->2020 US GDP deflator)",
             obs_horizon_yr=2.0, n_applications=1, crop_seasons_per_yr=1,
             price_currency="USD", price_year="2015-2016")
    add_pair("10.3389/fpls.2025.1503943", "China", "Maize", "biochar_coproduct",
             "B30 (biochar 30 t/ha + pyrolysis co-products, 2015)", "CK (2015)", 3600.0 * d_15, 3050.0 * d_15,
             1.0, "includes_pyrolysis_coproducts", "Income credits wood vinegar, tar & syngas revenue (2015->2020 US GDP deflator)",
             obs_horizon_yr=2.0, n_applications=1, crop_seasons_per_yr=1,
             price_currency="USD", price_year="2015-2016")
    add_pair("10.3389/fpls.2025.1503943", "China", "Maize", "biochar_coproduct",
             "B15 (biochar 15 t/ha + pyrolysis co-products, 2016)", "CK (2016)", 3820.0 * d_16, 3100.0 * d_16,
             1.0, "includes_pyrolysis_coproducts", "Income credits wood vinegar, tar & syngas revenue (2016->2020 US GDP deflator)",
             obs_horizon_yr=2.0, n_applications=1, crop_seasons_per_yr=1,
             price_currency="USD", price_year="2015-2016")
    add_pair("10.3389/fpls.2025.1503943", "China", "Maize", "biochar_coproduct",
             "B30 (biochar 30 t/ha + pyrolysis co-products, 2016)", "CK (2016)", 3950.0 * d_16, 3100.0 * d_16,
             1.0, "includes_pyrolysis_coproducts", "Income credits wood vinegar, tar & syngas revenue (2016->2020 US GDP deflator)",
             obs_horizon_yr=2.0, n_applications=1, crop_seasons_per_yr=1,
             price_currency="USD", price_year="2015-2016")

    # 8. 10.15376/biores.20.3.5553-5560 (Wang et al. 2025, China, Wheat straw biochar, 5-yr budget CNY/ha/yr -> 2020-23 FX * US GDP deflator -> 2020 USD)
    cny_to_usd20 = US_GDP_DEF_2020_23_TO_2020 / FX_CHN_2020_23
    add_pair("10.15376/biores.20.3.5553-5560", "China", "Wheat", "biochar",
             "Batch straw biochar (1.8 t/ha/yr, yield-only)", "Unamended baseline (0)", -748.0 * cny_to_usd20, 0.0,
             1.0, "grain_only_farmgate", "County-scale Shanxi 5-yr budget (5 batch apps), full straw cost, grain yield only (2020-23 FX * US GDP deflator -> 2020 USD)",
             obs_horizon_yr=5.0, n_applications=5, crop_seasons_per_yr=1,
             price_currency="CNY", price_year="2020-2024")
    add_pair("10.15376/biores.20.3.5553-5560", "China", "Wheat", "biochar",
             "One-time large-dose biochar (9.0 t/ha, 5-yr avg, yield-only)", "Unamended baseline (0)", -63.0 * cny_to_usd20, 0.0,
             1.0, "grain_only_farmgate", "County-scale Shanxi 5-yr budget (single 9 t/ha app), full straw cost, grain yield only (2020-23 FX * US GDP deflator -> 2020 USD)",
             obs_horizon_yr=5.0, n_applications=1, crop_seasons_per_yr=1,
             price_currency="CNY", price_year="2020-2024")
    add_pair("10.15376/biores.20.3.5553-5560", "China", "Wheat", "biochar_carbon_credit",
             "Batch straw biochar (with C sequestration credit)", "Unamended baseline (0)", -41.0 * cny_to_usd20, 0.0,
             1.0, "includes_carbon_credits", "Includes carbon sequestration + GHG reduction payment (2020-23 FX * US GDP deflator -> 2020 USD)",
             obs_horizon_yr=5.0, n_applications=5, crop_seasons_per_yr=1,
             price_currency="CNY", price_year="2020-2024")
    add_pair("10.15376/biores.20.3.5553-5560", "China", "Wheat", "biochar_carbon_credit",
             "One-time large-dose biochar (with C sequestration credit)", "Unamended baseline (0)", 269.0 * cny_to_usd20, 0.0,
             1.0, "includes_carbon_credits", "Includes carbon sequestration + GHG reduction payment (2020-23 FX * US GDP deflator -> 2020 USD)",
             obs_horizon_yr=5.0, n_applications=1, crop_seasons_per_yr=1,
             price_currency="CNY", price_year="2020-2024")

    # 9. Qamar, Ghafoor, Murtaza et al. (2011) Pak. J. Bot. 43(6):2711-2715 (Qaim Bharwana, Jhang, Pakistan 2005-06)
    # Strictly independent of 224-study yield meta-analysis! Verified verbatim from Table 7 (PKR/ha over 1 yr Rice+Wheat):
    #   TW (Control): income 5609 + 9174 = 14783; var cost 0 -> net = 14783
    #   FYM-20: var cost 4940; inc 31920; net = 26980 -> Delta NR = +12197 PKR/ha (BCR 6.46)
    #   Gypsum-100: var cost 6867; inc 28892; net = 22025 -> Delta NR = +7242 PKR/ha (BCR 4.20)
    #   FYM+Gyp (10 t/ha FYM + 50% GR): var cost 6177+2470=8647; inc 42884; net = 34237 -> Delta NR = +19454 PKR/ha (BCR 4.96)
    pkr_to_usd20 = US_GDP_DEF_2005_06_TO_2020 / FX_PAK_2005_06
    add_pair("Qamar_2011_PakJBot_43_2711", "Pakistan", "Rice-Wheat", "gypsum",
             "Gypsum-100 (100% SGR)", "TW (tube well control)", 22025.0 * pkr_to_usd20, 14783.0 * pkr_to_usd20,
             1.0, "grain_only_farmgate", "Strictly independent Jhang 2005-06 Rice-Wheat Table 7 (PKR -> 2005-06 FX * US GDP deflator to 2020 USD)",
             obs_horizon_yr=1.0, n_applications=1, crop_seasons_per_yr=2,
             price_currency="PKR", price_year="2005-2006", includes_byproduct_straw=False)
    add_pair("Qamar_2011_PakJBot_43_2711", "Pakistan", "Rice-Wheat", "manure",
             "FYM-20 (20 Mg/ha)", "TW (tube well control)", 26980.0 * pkr_to_usd20, 14783.0 * pkr_to_usd20,
             1.0, "grain_only_farmgate", "Strictly independent Jhang 2005-06 Rice-Wheat Table 7 (PKR -> 2020 USD)",
             obs_horizon_yr=1.0, n_applications=1, crop_seasons_per_yr=2,
             price_currency="PKR", price_year="2005-2006", includes_byproduct_straw=False)
    add_pair("Qamar_2011_PakJBot_43_2711", "Pakistan", "Rice-Wheat", "gypsum_manure",
             "FYM-10 + Gypsum-50GR", "TW (tube well control)", 34237.0 * pkr_to_usd20, 14783.0 * pkr_to_usd20,
             1.0, "grain_only_farmgate", "Strictly independent Jhang 2005-06 Rice-Wheat Table 7 (PKR -> 2020 USD)",
             obs_horizon_yr=1.0, n_applications=1, crop_seasons_per_yr=2,
             price_currency="PKR", price_year="2005-2006", includes_byproduct_straw=False)

    # 10. Ghafoor, Murtaza, Maann, Qadir & Ahmad (2011) Irrig. Drain. 60:418-426 (DOI: 10.1002/ird.577)
    # Strictly independent of 224-study yield meta-analysis! 3-yr Rice-Wheat (3 rice + 3 wheat, 2001-2004)
    # on tile-drained saline-sodic soils in FDPA Faisalabad, Pakistan (irrigated with brackish tubewell water).
    # Table VII cumulative 3-yr net income (nominal 2001-2004 US$/ha, incl. straw):
    #   Site 1: Control = $813 (exp $131, gross $944); GWR = $1,657 (exp $463, gross $2,120) -> +$281.3/ha/yr nom (+$387.6/ha/yr 2020 USD; grain-only +$354.6)
    #   Site 2: Control = $1,711 (exp $237, gross $1,948); GWR = $2,175 (exp $479, gross $2,654) -> +$154.7/ha/yr nom (+$213.1/ha/yr 2020 USD; grain-only +$240.5)
    # (SGME and G+SGME use Sesbania green manure, NOT livestock manure -> segregated in Extended ledger only)
    ird577_sites = [
        ("Site 1", 813.0, 1657.0, "FDPA Site 1 tile-drained sandy clay loam; grain-only sens +$354.6/ha/yr"),
        ("Site 2", 1711.0, 2175.0, "FDPA Site 2 tile-drained sandy clay loam; grain-only sens +$240.5/ha/yr"),
    ]
    for sname, ck_577, gwr_577, snote in ird577_sites:
        add_pair("10.1002/ird.577", "Pakistan", "Rice-Wheat", "gypsum",
                 f"GWR 100% water-GR before each crop ({sname})", f"Control brackish water ({sname})",
                 gwr_577 * US_GDP_DEF_2001_04_TO_2020, ck_577 * US_GDP_DEF_2001_04_TO_2020,
                 3.0, "grain_plus_straw_farmgate",
                 f"Strictly independent Ghafoor et al. (2011) Table VII 3-yr Rice-Wheat / 3 * US_GDP_DEF_2001_04_TO_2020; {snote}",
                 obs_horizon_yr=3.0, n_applications=6, crop_seasons_per_yr=2,
                 price_currency="USD", price_year="2001-2004", includes_byproduct_straw=True)

    df_vp = pd.DataFrame(pairs)
    df_vp.to_csv(TABLES / "Global_v5_Empirical_Econ_Validation_Pairs.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # PART 2: VERIFIED DIMENSIONLESS B:C RATIOS (EXCLUDING & SEGREGATING AUGER HOLES)
    # =========================================================================
    bc_rows = []
    sub_bc_app = ec[(ec["doi"] == "10.3390/app13031436") & (ec["metric_category"] == "BC_Ratio_ROI") & ec["raw_value"].between(0.2, 10.0)]
    for _, r in sub_bc_app.iterrows():
        g = str(r["group"]).strip()
        pw = "gypsum" if g == "G100" else ("gypsum_manure" if g in ("FYM + G50", "PM + G50") else ("control" if g == "Control" else None))
        if pw:
            bc_rows.append({
                "doi": r["doi"], "country": "Pakistan", "crop": r["crop"], "pathway": pw,
                "group": g, "obs_year": None, "bc_ratio": float(r["raw_value"]),
                "validation_use": "bc_threshold_only",
            })
    bc_rows.append({
        "doi": "10.56093/ijas.v89i6.90829", "country": "India", "crop": "Rice-Wheat",
        "pathway": "gypsum_pressmud_ref", "group": "IP (Gypsum 25% GR + Pressmud)",
        "obs_year": None, "bc_ratio": 4.00, "validation_use": "bc_threshold_only",
    })
    # Stage-1 NEW: Qamar et al. (2011) Pak. J. Bot. Table 7 incremental BCR (Rice+Wheat 2005-06)
    for pw, grp_lbl, bcr_v in [
        ("manure", "FYM-20", 6.46),
        ("gypsum", "Gypsum-100", 4.20),
        ("gypsum_manure", "FYM + Gyp", 4.96),
    ]:
        bc_rows.append({
            "doi": "Qamar_2011_PakJBot_43_2711", "country": "Pakistan", "crop": "Rice-Wheat",
            "pathway": pw, "group": grp_lbl, "obs_year": 1, "bc_ratio": bcr_v,
            "validation_use": "cashflow_delta_nr_primary",
        })
    # Stage-1 NEW: ICAR-CSSRI Annual Report (2023) Table 11 (India Haryana/UP/Punjab FGDG participatory trials, 2021-2023)
    cssri_t11 = [
        ("Rice-Wheat", "control", "No amendment", [0.54, 0.53, 0.47]),
        ("Rice-Wheat", "gypsum", "Gypsum @ 50% GR", [0.73, 1.12, 1.70]),
        ("Rice-Wheat", "gypsum_fgdg", "FGDG @ 50% GR", [0.92, 1.12, 1.70]),
        ("Rice-Berseem", "control", "No amendment", [0.59, 0.56, 0.48]),
        ("Rice-Berseem", "gypsum", "Gypsum @ 50% GR", [0.78, 1.25, 1.90]),
        ("Rice-Berseem", "gypsum_fgdg", "FGDG @ 50% GR", [1.00, 1.25, 1.90]),
    ]
    for cr_s, pw_s, grp_s, vals in cssri_t11:
        for yr_i, v_bc in enumerate(vals, start=1):
            bc_rows.append({
                "doi": "ICAR_CSSRI_AR_2023_Table11", "country": "India", "crop": cr_s,
                "pathway": pw_s, "group": grp_s, "obs_year": yr_i, "bc_ratio": v_bc,
                "validation_use": "bc_threshold_only",
            })
    # Stage-1 NEW: Murtaza et al. (2011) Pak. J. Agri. Sci. 48(4):269-276 Table 7 (Auger holes + 25% SGR baseline)
    murtaza_t7 = [
        ("Site 1", "T1: TW (base 25% SGR)", 2.35, 62597, 13184, 32270, 43510),
        ("Site 1", "T2: TW-CW (base 25% SGR)", 2.72, 74124, 13095, 32028, 55190),
        ("Site 1", "T3: TW-CW + Auger 30 m-2", 3.38, 99267, 13637, 33370, 79533),
        ("Site 1", "T4: TW-CW + Auger 60 m-2", 3.22, 93203, 13694, 33220, 73676),
        ("Site 2", "T1: TW (base 25% SGR)", 2.16, 64339, 11400, 35090, 40648),
        ("Site 2", "T2: TW-CW (base 25% SGR)", 2.54, 74148, 12423, 34058, 52512),
        ("Site 2", "T3: TW-CW + Auger 30 m-2", 2.95, 90377, 13652, 35260, 68768),
        ("Site 2", "T4: TW-CW + Auger 60 m-2", 2.74, 79887, 13914, 34230, 59571),
        ("Site 3", "T1: TW (base 25% SGR)", 2.50, 73538, 12233, 34370, 51400),
        ("Site 3", "T2: TW-CW (base 25% SGR)", 2.84, 84590, 12791, 34230, 63150),
        ("Site 3", "T3: TW-CW + Auger 30 m-2", 3.47, 101159, 14823, 33440, 82542),
        ("Site 3", "T4: TW-CW + Auger 60 m-2", 3.24, 95523, 14388, 33886, 76024),
    ]
    for st_s, grp_s, bcr_v, *_ in murtaza_t7:
        bc_rows.append({
            "doi": "Murtaza_2011_PakJAS_48_269", "country": "Pakistan", "crop": "Wheat",
            "pathway": "vertical_drainage_auger_gypsum25", "group": f"{grp_s} ({st_s})",
            "obs_year": 1, "bc_ratio": bcr_v, "validation_use": "vertical_drainage_auger_benchmark",
        })

    df_bc = pd.DataFrame(bc_rows)
    df_bc.to_csv(TABLES / "Global_v5_Empirical_BC_Ratios.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # PART 2b: EXTENDED INDEPENDENT FARM BUDGET LEDGER (ALL SOURCES CONSOLIDATED)
    # =========================================================================
    ext_rows = []
    for _, r in df_vp.iterrows():
        ext_rows.append({
            "source_id": r["doi"], "country": r["country"], "crop_or_rotation": r["crop"],
            "pathway": r["pathway"], "treatment_group": r["treatment_group"], "control_group": r["control_group"],
            "obs_horizon_yr": r["obs_horizon_yr"], "n_applications": r["n_applications"],
            "crop_seasons_per_yr": r["crop_seasons_per_yr"],
            "price_currency": r["price_currency"], "price_year": r["price_year"],
            "includes_byproduct_straw": r["includes_byproduct_straw"], "includes_subsidy": r["includes_subsidy"],
            "accounting_boundary": r["accounting_boundary"], "validation_use": r["validation_use"],
            "delta_nr_2020_usd_ha_yr": r["delta_nr_usd_ha_yr"], "bc_ratio": np.nan,
            "note": r["audit_note"],
        })
    for cr_s, pw_s, grp_s, vals in cssri_t11:
        for yr_i, v_bc in enumerate(vals, start=1):
            ext_rows.append({
                "source_id": "ICAR_CSSRI_AR_2023_Table11", "country": "India", "crop_or_rotation": cr_s,
                "pathway": pw_s, "treatment_group": grp_s, "control_group": "Farmer practice / unamended",
                "obs_horizon_yr": float(yr_i), "n_applications": 1, "crop_seasons_per_yr": 2,
                "price_currency": "INR", "price_year": "2021-2023",
                "includes_byproduct_straw": False, "includes_subsidy": False,
                "accounting_boundary": "whole_system_bc_12pct_capital", "validation_use": "bc_threshold_only",
                "delta_nr_2020_usd_ha_yr": np.nan, "bc_ratio": v_bc,
                "note": "Participatory FGDG/gypsum trials across Haryana/UP/Punjab (payback ~2.7 yr; cumulative Year 1-3 B:C)",
            })
    pkr08_to_usd20 = US_GDP_DEF_2008_09_TO_2020 / FX_PAK_2008_09
    for st_s, grp_s, bcr_v, gr_inc, st_inc, exp_pkr, net_pkr in murtaza_t7:
        ext_rows.append({
            "source_id": "Murtaza_2011_PakJAS_48_269", "country": "Pakistan", "crop_or_rotation": "Wheat",
            "pathway": "vertical_drainage_auger_gypsum25", "treatment_group": f"{grp_s} ({st_s})",
            "control_group": f"T1 TW + 25% SGR basal ({st_s})",
            "obs_horizon_yr": 1.0, "n_applications": 1, "crop_seasons_per_yr": 1,
            "price_currency": "PKR", "price_year": "2008-2009",
            "includes_byproduct_straw": True, "includes_subsidy": False,
            "accounting_boundary": "grain_plus_straw_with_basal_gypsum25", "validation_use": "vertical_drainage_auger_benchmark",
            "delta_nr_2020_usd_ha_yr": round(net_pkr * pkr08_to_usd20, 1), "bc_ratio": bcr_v,
            "note": f"Segregated from solo gypsum: all 4 arms T1-T4 received 25% SGR; Table 7 gross={gr_inc}+{st_inc} PKR, cost={exp_pkr} PKR",
        })
    # Segregated Ghafoor et al. (2011, 10.1002/ird.577) Sesbania green manure arms (NOT livestock manure)
    for st_577, ck_577, sgm_577, gsgm_577 in [
        ("Site 1", 813.0, 981.0, 1701.0),
        ("Site 2", 1711.0, 1663.0, 2153.0),
    ]:
        for grp_lbl, tr_v in [("SGME (Sesbania green manure)", sgm_577), ("GWR + SGME (Gypsum + Sesbania)", gsgm_577)]:
            ext_rows.append({
                "source_id": "10.1002/ird.577", "country": "Pakistan", "crop_or_rotation": "Rice-Wheat",
                "pathway": "green_manure_or_gypsum_green_manure", "treatment_group": f"{grp_lbl} ({st_577})",
                "control_group": f"Control brackish water ({st_577})",
                "obs_horizon_yr": 3.0, "n_applications": 3, "crop_seasons_per_yr": 2,
                "price_currency": "USD", "price_year": "2001-2004",
                "includes_byproduct_straw": True, "includes_subsidy": False,
                "accounting_boundary": "grain_plus_straw_green_manure",
                "validation_use": "green_manure_excluded_from_livestock",
                "delta_nr_2020_usd_ha_yr": round((tr_v - ck_577) / 3.0 * US_GDP_DEF_2001_04_TO_2020, 1),
                "bc_ratio": np.nan,
                "note": "Segregated from livestock manure: uses annual Sesbania aculeata green manure rather than purchased livestock FYM",
            })

    # Segregated Program-Scale Engineering Benchmark: World Bank UP Sodic Lands Reclamation III Project (P112033, ICR00004665)
    wb_rows = [
        {
            "project_id": "P112033",
            "report_id": "ICR00004665",
            "country": "India (Uttar Pradesh)",
            "scope_component": "Land_Reclamation_OnFarm_Dev",
            "reclaimed_sodic_ha": 142677,
            "class_c_ha": 85287,
            "class_b_ha": 43122,
            "class_bplus_ha": 14268,
            "ravine_reclaimed_ha": 23943,
            "groundwater_irrigated_ha": 68649,
            "main_drains_rehab_km": 3235,
            "utilized_at_closing_pct": 88.0,
            "actual_component_cost_musd": 183.60,
            "actual_drainage_cost_musd": 23.05,
            "total_actual_cost_musd": 246.23,
            "total_cost_2009_inr_billion": 12.7,
            "onfarm_cost_per_sodic_ha_usd": round(183.60e6 / 142677.0, 1),
            "onfarm_cost_per_total_reclaimed_ha_usd": round(183.60e6 / (142677.0 + 23943.0), 1),
            "paddy_wop_t_ha": 1.36,
            "paddy_wip_t_ha": 3.36,
            "wheat_wop_t_ha": 0.80,
            "wheat_wip_t_ha": 3.38,
            "cropping_intensity_wop_pct": 46.0,
            "cropping_intensity_wip_pct": 185.0,
            "crop_income_wop_2009_inr_ha": 7113,
            "crop_income_wip_2009_inr_ha": 12380,
            "icrr_err_land_reclam_pct": 18.7,
            "icrr_enpv_land_reclam_2009_inr_b": 3.12,
            "icrr_err_drainage_pct": 11.1,
            "icrr_enpv_drainage_2009_inr_b": -0.23,
            "icrr_err_overall_pct": 19.7,
            "icrr_enpv_overall_2009_inr_b": 4.00,
            "appraisal_err_overall_pct": 25.1,
            "appraisal_enpv_overall_2009_inr_b": 9.50,
            "discount_rate_pct": 12.0,
            "eval_horizon_yr": 29,
            "price_base_year": "2009 INR / actual US$M (2009-2018)",
            "separation_rationale": "Bundled public engineering package (gypsum + tubewells + field/main drains + leveling + FPO/livestock support); strictly separated from single-amendment farm-trial deltas",
        }
    ]
    pd.DataFrame(wb_rows).to_csv(TABLES / "Global_v5_Program_Scale_Benchmark_WB_UP3.csv", index=False, encoding="utf-8-sig")
    ext_rows.append({
        "source_id": "WorldBank_UPSLRP3_P112033_ICR00004665",
        "country": "India",
        "crop_or_rotation": "Rice-Wheat (+ oilseeds/pulses/veg)",
        "pathway": "program_scale_integrated_gypsum_tubewell_drainage",
        "treatment_group": "UPSLRP-III 142,677 ha sodic + 68,649 ha GW + 3,235 km drains",
        "control_group": "Without-project Class C/B/B+ baseline",
        "obs_horizon_yr": 29.0,
        "n_applications": 1,
        "crop_seasons_per_yr": 2,
        "price_currency": "INR/USD",
        "price_year": "2009",
        "includes_byproduct_straw": False,
        "includes_subsidy": True,
        "accounting_boundary": "program_scale_economic_cost_benefit_12pct",
        "validation_use": "program_scale_integrated_benchmark",
        "delta_nr_2020_usd_ha_yr": np.nan,
        "bc_ratio": np.nan,
        "note": "Bundled project benchmark: Comp A US$183.60M ($1,286.8/sodic ha), Total US$246.23M; CI 46%->185%; paddy 1.36->3.36, wheat 0.80->3.38 t/ha; ICRR ERR 19.7% (land reclam 18.7%, main drains 11.1%), ENPV Rs 4.0B at 12%",
    })
    pd.DataFrame(ext_rows).to_csv(TABLES / "Global_v5_Independent_Farm_Budgets_Extended.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # PART 3: TRANSPARENT AUDIT DISPOSITION LOG (EVERY LEGACY v4 + RESCUED + NEW STUDY)
    # =========================================================================
    audit_log = [
        ("10.47587/sa.2021.2405", "Egypt", "INCLUDE", "gypsum; manure", "Verified gypsum (9.52 vs 0 t/ha) and FYM (35.7 vs 0 m3/ha) wheat net returns; tillage arms excluded."),
        ("10.1007/s10333-006-0043-9", "Pakistan", "INCLUDE", "gypsum; manure", "Verified T5 soil-applied gypsum and T4 FYM 15 t/ha vs T0; excluded T1-T3 SAG water & T6 H2SO4."),
        ("10.3390/agronomy13041128", "India", "INCLUDE", "gypsum", "Verified N1 gypsum 7.5 t/ha vs N0 on rice-wheat; excluded RSC water levels & fodder sorghum crop-rotation rows."),
        ("10.1038/s41598-023-37823-5", "India", "INCLUDE", "gypsum; compost; gypsum_manure", "Verified T2/T3/T4/T5/T6 vs T1; fixed cumulative 2-yr net returns by dividing Year 1+2 by 2."),
        ("10.3390/app13031436", "Pakistan", "INCLUDE", "gypsum; gypsum_manure", "Verified G100, FYM+G50, PM+G50 vs Control across 3 wheat & maize crops; corrected country from India to Pakistan."),
        ("10.1002/ird.377", "Pakistan", "INCLUDE", "gypsum; manure; gypsum_manure", "Deduplicated 2x duplicate entries, paired strictly within 4 field sites, and divided 3-yr cumulative net income by 3 yr."),
        ("10.3389/fpls.2025.1503943", "China", "INCLUDE_SPLIT", "straw; biochar_coproduct", "Fixed BJ -> corn straw 10 t/ha (grain-only); flagged B15/B30 biochar as pyrolysis co-product boundary (credits wood vinegar/tar/gas)."),
        ("10.15376/biores.20.3.5553-5560", "China", "INCLUDE_NEW", "biochar; biochar_carbon_credit", "Rescued county-scale Shanxi wheat straw biochar budget (-$108 to -$9/ha/yr yield-only; -$6 to +$39/ha/yr with C credits)."),
        ("Qamar_2011_PakJBot_43_2711", "Pakistan", "INCLUDE_STAGE1_NEW", "gypsum; manure; gypsum_manure", "Strictly independent Jhang 2005-06 Rice-Wheat Table 7 budget (TW control vs FYM-20, Gypsum-100, FYM+Gyp; variable-cost incremental net benefit)."),
        ("10.1002/ird.577", "Pakistan", "INCLUDE_STAGE2_NEW", "gypsum (GWR); segregated SGME/G+SGME", "Strictly independent Ghafoor et al. (2011) 3-yr tile-drained FDPA Rice-Wheat Table VII budget (2 sites; GWR gypsum deflated by US GDP 2001-04->2020; Sesbania SGME segregated from livestock manure)."),
        ("WorldBank_UPSLRP3_P112033", "India", "PROGRAM_SCALE_BENCHMARK", "integrated_gypsum_irrigation_drainage", "World Bank UP Sodic Lands Reclamation III ICR (P112033, ICR00004665): 142,677 ha sodic + 68,649 ha GW + 3,235 km drains; Comp A US$183.60M, ICRR ERR 19.7%; segregated from farm-trial deltas."),
        ("ICAR_CSSRI_AR_2023_Table11", "India", "INCLUDE_STAGE1_BC_ONLY", "gypsum; gypsum_fgdg", "Strictly independent participatory FGDG/gypsum Year 1-3 B:C threshold benchmark (0.73->1.12->1.70 in Rice-Wheat; ~2.7 yr payback)."),
        ("Murtaza_2011_PakJAS_48_269", "Pakistan", "INCLUDE_SEGREGATED", "vertical_drainage_auger_gypsum25", "Strictly independent 3-site Toba Tek Singh wheat budget; segregated because all 4 arms received basal 25% SGR (compares auger vertical drainage)."),
        ("10.56093/ijas.v90i1.98683", "India", "EXCLUDE", "drainage_structure", "Substring bug in v4: 'char' matched 'With reCHARge structure' (groundwater recharge well, NOT biochar)."),
        ("10.11686/cyxb2025121", "China", "EXCLUDE", "integrated_package", "Six-aspect integrated management package (water+tillage+mulch+biochar+fertilizer), not solo biochar."),
        ("10.3390/su142315646", "China", "EXCLUDE", "salinity_gradient", "Industrial hemp salinity gradient (S1-S3 vs non-saline C); no straw amendment."),
        ("10.33545/2618060x.2024.v7.i9se.1490", "India", "EXCLUDE", "cultivar_trial", "Salt-tolerant wheat variety KRL 210 vs Lok 1; no straw amendment."),
        ("10.59797/ija.v60i1.4418", "India", "EXCLUDE", "micronutrient_foliar", "ZnSO4 foliar spray & seed soaking trial; no straw amendment."),
        ("10.20546/ijcmas.2020.902.075", "India", "EXCLUDE", "mineral_N_cultivar", "Barley N-rate + variety trial; no straw amendment."),
        ("10.22271/chemi.2020.v8.i1j.8346", "India", "EXCLUDE", "mineral_N_sources", "Mineral N sources (urea, ammonium sulfate, calcium nitrate); v4 matched green manure via pdf fallback."),
        ("10.1002/agj2.20584", "China", "EXCLUDE", "mineral_N_sources", "Ammonium sulfate vs urea N-rate optimization; no manure amendment."),
        ("10.3844/ojbsci.2022.58.67", "Central Asia", "EXCLUDE", "microbial_bioprep", "Commercial microbial biopreparation vs existing technology; not solid compost."),
        ("10.63040/25827510.2022.04.001", "India", "EXCLUDE", "land_type_comparison", "Compared salt-affected land vs normal land + fish-pond modification; not a gypsum amendment trial."),
        ("10.1016/j.scitotenv.2022.155843", "India", "EXCLUDE", "integrated_package", "KRL 210 N-rate / GMPs agronomic package; not solo gypsum."),
        ("10.33545/26180723.2024.v7.i6sa.693", "India", "EXCLUDE", "cultivar_trial", "Salt-tolerant rice variety GNV-1109 vs BPT-5204; no soil amendment."),
        ("10.51886/1999-740x_2025_2_35", "Central Asia", "EXCLUDE", "mineral_NPK", "Mineral NPK cotton forecast; no soil amendment."),
        ("10.1007/978-94-007-5684-7", "Central Asia", "EXCLUDE", "ambiguous_book_chapter", "Edited book chapter mixing tomato drip/ascorbic acid/unmatched T6 vs T9 without verifiable solo amendment control."),
    ]
    df_log = pd.DataFrame(audit_log, columns=["doi", "country", "disposition", "verified_category", "audit_rationale"])
    df_log.to_csv(TABLES / "Global_v5_Empirical_Econ_Audit_Log.csv", index=False, encoding="utf-8-sig")

    print("=== BLOCK 3: v5 MANUALLY AUDITED EMPIRICAL ECONOMIC VALIDATION (BY PATHWAY) ===")
    st_sum = df_vp.groupby(["pathway", "accounting_boundary", "doi"], as_index=False)["delta_nr_usd_ha_yr"].median()
    pw_sum = st_sum.groupby(["pathway", "accounting_boundary"], as_index=False).agg(
        k_studies=("doi", "nunique"),
        study_median_usd_ha_yr=("delta_nr_usd_ha_yr", "median"),
        min_study=("delta_nr_usd_ha_yr", "min"),
        max_study=("delta_nr_usd_ha_yr", "max"),
    )
    pair_cnt = df_vp.groupby(["pathway", "accounting_boundary"]).size().reset_index(name="n_pairs")
    pw_sum = pw_sum.merge(pair_cnt, on=["pathway", "accounting_boundary"])
    print(pw_sum.to_string(index=False))
    print(f"\nTotal verified empirical economic studies: {df_vp['doi'].nunique()} ({len(df_vp)} clean annualized pairs); audit log: {len(df_log)} studies.")


if __name__ == "__main__":
    main()

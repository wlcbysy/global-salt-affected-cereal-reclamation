#!/usr/bin/env python3
"""Multi-Year Residual, Application Schedule, Material Purity, and Dry-Matter Audit
across all 13 verified 3-cereal Gypsum + Manure/Compost co-application studies.

Outputs:
  - 04_Tables/Global_v5_CoApp_MultiYear_Residual_Audit.csv
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "04_Tables"

STUDY_SPECS = {
    "10.5281/zenodo.7006078": {
        "site_country": "Gudha CSSRI Farm, Haryana, India",
        "obs_years": 3,
        "obs_seasons": 6,
        "year_resolution": "annual_season_resolved",
        "application_regime": "single_year0_residual",
        "app_date_timing": "Once 10 d before Jul 21, 1989 rice transplanting",
        "n_apps_gypsum": 1,
        "n_apps_organic": 1,
        "gypsum_source_purity": "Agricultural gypsum; 25% GR = 6.25 t/ha, 50% GR = 12.5 t/ha (purity NR)",
        "organic_source_class": "livestock_manure",
        "organic_rate_and_dm": "20 Mg/ha FYM (moisture NR; 0.85% N, 0.35% P, 0.78% K)",
        "yr4_6_status": "Beyond 3-yr observation; Years 4-6 model trajectory [0.90,0.88,0.86] is scenario-assumed",
    },
    "10.1002/ird.377": {
        "site_country": "Faisalabad FDPA (Sites 1-3), Pakistan",
        "obs_years": 3,
        "obs_seasons": 6,
        "year_resolution": "annual_season_resolved",
        "application_regime": "annual_organic_reapplied",
        "app_date_timing": "Jun-Jul 2001 (G25 once; G50 split Yr1 Jul+Nov; FM 25 Mg/ha before each Jul rice 2001, 2002, 2003)",
        "n_apps_gypsum": 2,
        "n_apps_organic": 3,
        "gypsum_source_purity": "70% pure 30-mesh agricultural gypsum; G50 split 25%+25%, G25 once",
        "organic_source_class": "livestock_manure",
        "organic_rate_and_dm": "25 Mg/ha/yr farm manure (as available with farmers; total 75 Mg/ha over 3 yr)",
        "yr4_6_status": "Beyond 3-yr observation; authors note saline-sodic irrigation causes re-sodification needing gypsum re-application",
    },
    "10.12692/ijb/11.2.1-10": {
        "site_country": "SSRI Pindi Bhattian, Punjab, Pakistan",
        "obs_years": 3,
        "obs_seasons": 6,
        "year_resolution": "annual_season_resolved",
        "application_regime": "single_year0_residual",
        "app_date_timing": "Once at start before leaching & 1st rice (3-yr rice-wheat rotation)",
        "n_apps_gypsum": 1,
        "n_apps_organic": 1,
        "gypsum_source_purity": "100% GR = 2.48 t/acre (~6.13 t/ha); 50% GR; 25% GR (~1.53 t/ha) (purity NR)",
        "organic_source_class": "livestock_manure",
        "organic_rate_and_dm": "Poultry manure 5 or 10 t/ha once (pressmud 5/10 t/ha separate arms)",
        "yr4_6_status": "Beyond 3-yr observation; Years 4-6 model persistence scenario-assumed",
    },
    "10.3390/app13031436": {
        "site_country": "Jhang District, Punjab, Pakistan (2017-2020)",
        "obs_years": 3,
        "obs_seasons": 6,
        "year_resolution": "annual_season_resolved",
        "application_regime": "single_year0_residual",
        "app_date_timing": "Once before 45-day fallow & 2017 Rabi wheat sowing",
        "n_apps_gypsum": 1,
        "n_apps_organic": 1,
        "gypsum_source_purity": "100% GR (~10 t/ha) vs 50% SGR = 5 t/ha (purity NR)",
        "organic_source_class": "livestock_manure",
        "organic_rate_and_dm": "12 t/ha oven-dry FYM or poultry manure (explicitly oven-dry weight basis)",
        "yr4_6_status": "Beyond 3-yr observation; Years 4-6 model persistence scenario-assumed",
    },
    "10.1038/s41598-023-37823-5": {
        "site_country": "ICAR-CSSRI Lucknow, UP, India (2018-2021)",
        "obs_years": 3,
        "obs_seasons": 6,
        "year_resolution": "pooled_multi_year",
        "application_regime": "single_year0_residual",
        "app_date_timing": "June 2018 before 10-d ponding leaching & Jul 2018 rice (reported as 3-yr mean)",
        "n_apps_gypsum": 1,
        "n_apps_organic": 1,
        "gypsum_source_purity": "Mineral gypsum 18.3% Ca, 16.1% S (~86.4% pure); 50% GR=5 t/ha vs 25% GR=2.5 t/ha",
        "organic_source_class": "msw_compost",
        "organic_rate_and_dm": "10 t/ha MSW compost (9.23% moisture) or microbially enriched MSWC (11.12% moisture)",
        "yr4_6_status": "Pooled 3-yr mean only (Fig. 4 gives Yr1 & Yr1+2 economic returns); no Yr4-6 data",
    },
    "10.17582/journal.pjar/2020/33.4.720.728": {
        "site_country": "SSRI Pindi Bhattian, Pakistan (2015-2018)",
        "obs_years": 3,
        "obs_seasons": 6,
        "year_resolution": "pooled_multi_year",
        "application_regime": "single_year0_residual",
        "app_date_timing": "30 d before Kharif 2015 rice transplanting (pooled 3-season mean)",
        "n_apps_gypsum": 1,
        "n_apps_organic": 1,
        "gypsum_source_purity": "100% GR = 10.18 t/ha; 50% GR = 5.09 t/ha (purity NR)",
        "organic_source_class": "plant_agroindustrial_compost",
        "organic_rate_and_dm": "5, 10, or 15 t/ha water-hyacinth compost (moisture NR; 32.0% OC, 1.72% N)",
        "yr4_6_status": "Pooled 3-season mean only; no Yr4-6 data",
    },
    "10.1002/agj2.20249": {
        "site_country": "Kenli County YRD, Shandong, China (2016-2018)",
        "obs_years": 2,
        "obs_seasons": 4,
        "year_resolution": "annual_season_resolved",
        "application_regime": "single_year0_residual",
        "app_date_timing": "Once before Oct 7, 2016 winter wheat sowing (residual Yr2)",
        "n_apps_gypsum": 1,
        "n_apps_organic": 1,
        "gypsum_source_purity": "FGDG (<0.1 mm, Dongying power plant) 15 Mg/ha (purity NR)",
        "organic_source_class": "livestock_manure",
        "organic_rate_and_dm": "30 Mg/ha decomposed cow manure (moisture NR; 30.7 g/kg SOC, 2.3 g/kg TN)",
        "yr4_6_status": "2-yr observed only (Wheat-Maize x 2 yr); no Yr3-6 data",
    },
    "10.11674/zwyf.2024201": {
        "site_country": "Tumed Right Banner, Hetao, China (2022-2023)",
        "obs_years": 2,
        "obs_seasons": 2,
        "year_resolution": "annual_season_resolved",
        "application_regime": "single_year0_residual",
        "app_date_timing": "Once in March 2022 (Year 1 only, rotary tilled 0-20 cm)",
        "n_apps_gypsum": 1,
        "n_apps_organic": 1,
        "gypsum_source_purity": "FGDG (Ningxia Dawukou, 10.0% moisture); 15 t/ha T1 vs 7.5 t/ha T5",
        "organic_source_class": "manure_compost",
        "organic_rate_and_dm": "Cow dung organic fertilizer (28.36% moisture): 7.5 t/ha T3 (5.37 t DM) vs 3.75 t/ha T5 (2.69 t DM)",
        "yr4_6_status": "2-yr observed only (Maize 2022 & 2023); no Yr3-6 data",
    },
    "10.3389/fenvs.2024.1434147": {
        "site_country": "Jiaxian County, Yulin, Shaanxi, China (2022-2023)",
        "obs_years": 2,
        "obs_seasons": 2,
        "year_resolution": "annual_season_resolved",
        "application_regime": "unspecified_2yr",
        "app_date_timing": "2022 and 2023 maize experiment (baseline annual rate NR for re-application)",
        "n_apps_gypsum": 1,
        "n_apps_organic": 1,
        "gypsum_source_purity": "FGDG 2.5 t/ha (purity NR)",
        "organic_source_class": "manure_compost",
        "organic_rate_and_dm": "Commercial organic fertilizer 1.5 t/ha (moisture NR)",
        "yr4_6_status": "2-yr observed only; no Yr3-6 data",
    },
    "10.1002/jpln.70113": {
        "site_country": "Ethiopia (2024-2025)",
        "obs_years": 2,
        "obs_seasons": 2,
        "year_resolution": "pooled_multi_year",
        "application_regime": "pooled_2yr",
        "app_date_timing": "2024-2025 pooled Maize & Sorghum",
        "n_apps_gypsum": 1,
        "n_apps_organic": 1,
        "gypsum_source_purity": "Gypsum 5 or 10 t/ha in co-app (purity NR)",
        "organic_source_class": "plant_agroindustrial_compost",
        "organic_rate_and_dm": "Filter cake compost 5 or 10 t/ha (moisture NR)",
        "yr4_6_status": "Pooled 2-yr mean only; no Yr3-6 data",
    },
    "10.1080/00380768.2012.762634": {
        "site_country": "Swabi, Khyber Pakhtunkhwa, Pakistan (2005-2006)",
        "obs_years": 2,
        "obs_seasons": 1,
        "year_resolution": "pooled_single_season_table",
        "application_regime": "single_year0_residual",
        "app_date_timing": "2005-2006 wheat trial (Table 3 reports pooled wheat mean across seed priming)",
        "n_apps_gypsum": 1,
        "n_apps_organic": 1,
        "gypsum_source_purity": "100% GR = 16 t/ha (purity NR)",
        "organic_source_class": "livestock_manure",
        "organic_rate_and_dm": "Dairy farmyard manure 20 t/ha (moisture NR; 6.5 g/kg N, 3.8 g/kg P, 4.7 g/kg K)",
        "yr4_6_status": "Single pooled season only; no multi-year residual trajectory",
    },
    "10.20546/ijcmas.2018.709.070": {
        "site_country": "Kumarganj, Faizabad, UP, India (2011-2012)",
        "obs_years": 1,
        "obs_seasons": 1,
        "year_resolution": "single_season",
        "application_regime": "single_year0_only",
        "app_date_timing": "21-d gypsum leaching + organic 1 mo before Dec 28, 2011 wheat sowing",
        "n_apps_gypsum": 1,
        "n_apps_organic": 1,
        "gypsum_source_purity": "75% GR and 100% GR (purity & t/ha NR)",
        "organic_source_class": "livestock_manure",
        "organic_rate_and_dm": "FYM 10 t/ha (moisture NR)",
        "yr4_6_status": "1-yr single wheat season only; no residual follow-up",
    },
    "10.1071/ea00114": {
        "site_country": "Tamil Nadu, India (1998-1999)",
        "obs_years": 1,
        "obs_seasons": 1,
        "year_resolution": "single_season",
        "application_regime": "single_year0_only",
        "app_date_timing": "1998-1999 single rice season",
        "n_apps_gypsum": 1,
        "n_apps_organic": 1,
        "gypsum_source_purity": "Gypsum 50% GR = 2.4 t/ha (purity NR)",
        "organic_source_class": "livestock_manure",
        "organic_rate_and_dm": "FYM 12.5 t/ha (moisture NR)",
        "yr4_6_status": "1-yr single rice season only; no residual follow-up",
    },
}


def map_year_idx(doi: str, period: str, yr_det: str) -> str:
    p = str(period).lower()
    if doi == "10.5281/zenodo.7006078":
        if "1989" in p:
            return "Year_1"
        if "1990" in p:
            return "Year_2"
        if "1991" in p:
            return "Year_3"
    if doi == "10.1002/ird.377":
        if "2001" in p:
            return "Year_1"
        if "2002" in p:
            return "Year_2"
        if "2003" in p:
            return "Year_3"
    if doi in ("10.12692/ijb/11.2.1-10", "10.3390/app13031436"):
        if "1st" in p or "crop-1" in p:
            return "Year_1"
        if "2nd" in p or "crop-2" in p:
            return "Year_2"
        if "3rd" in p or "crop-3" in p:
            return "Year_3"
    if doi == "10.1002/agj2.20249":
        return "Year_1" if "2016" in p else "Year_2"
    if doi in ("10.11674/zwyf.2024201", "10.3389/fenvs.2024.1434147"):
        return "Year_1" if "2022" in p else "Year_2"
    if "pool" in p or "average" in p or "2018" in p:
        return "Pooled_MultiYear"
    return "Year_1"


def main() -> None:
    df = pd.read_csv(TABLES / "Global_v5_Clean_Arm_Pairs.csv", low_memory=False)
    c3 = df[df["crop"].isin(["Wheat", "Rice", "Maize"])].copy()
    pws = ["Gypsum/Ca", "Manure", "Compost/OrgFert", "Gypsum+Manure/Compost"]

    rows = []
    for doi, spec in STUDY_SPECS.items():
        sub = c3[(c3["doi"] == doi) & (c3["v5_pathway"].isin(pws))].copy()
        sub["year_index"] = [map_year_idx(doi, p, y) for p, y in zip(sub["period"], sub["years_detected"])]
        for (crop, yr_idx, pw), grp in sub.groupby(["crop", "year_index", "v5_pathway"], sort=False):
            ln_m = float(grp["lnRR"].mean())
            rows.append({
                "doi": doi,
                "site_country": spec["site_country"],
                "obs_years": spec["obs_years"],
                "obs_seasons": spec["obs_seasons"],
                "year_resolution": spec["year_resolution"],
                "application_regime": spec["application_regime"],
                "app_date_timing": spec["app_date_timing"],
                "n_apps_gypsum": spec["n_apps_gypsum"],
                "n_apps_organic": spec["n_apps_organic"],
                "gypsum_source_purity": spec["gypsum_source_purity"],
                "organic_source_class": spec["organic_source_class"],
                "organic_rate_and_dm": spec["organic_rate_and_dm"],
                "crop": crop,
                "year_index": yr_idx,
                "pathway": pw,
                "n_arm_pairs": int(len(grp)),
                "mean_T_t_ha": round(float(grp["mean_T"].mean()), 3),
                "mean_C_t_ha": round(float(grp["mean_C"].mean()), 3),
                "abs_gain_t_ha": round(float(grp["abs_diff_t_ha"].mean()), 3),
                "mean_lnRR": round(ln_m, 4),
                "pct_change": round((math.exp(ln_m) - 1.0) * 100.0, 1),
                "yr4_6_evidence_status": spec["yr4_6_status"],
            })

    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "Global_v5_CoApp_MultiYear_Residual_Audit.csv", index=False, encoding="utf-8-sig")

    # Print Year 1->3 trajectory summary for multi-year resolved studies
    print(f"Exported Global_v5_CoApp_MultiYear_Residual_Audit.csv ({len(out)} rows across {out['doi'].nunique()} studies)")
    my = out[out["year_resolution"] == "annual_season_resolved"]
    piv = my.pivot_table(index=["doi", "application_regime", "crop", "pathway"], columns="year_index", values="pct_change", aggfunc="mean")
    print("\n=== Season-Resolved Trajectory (% Yield Gain over Control, Yr 1 -> Yr 3) ===")
    print(piv.round(1).to_string())


if __name__ == "__main__":
    main()

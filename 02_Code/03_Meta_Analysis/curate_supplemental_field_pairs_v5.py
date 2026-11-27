#!/usr/bin/env python3
"""Curate audited supplemental open-field salt-affected 3-cereal pairs (and paired Soil EC)
from the verified cross-project master synthesis (`Global_Salt_Reclamation_Master.csv`)
with strict arm-level canonical purity, exact SE->SD conversion (SD = SE * sqrt(n)),
and zero overlap with existing Global-v5 studies.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_V5 = ROOT / "01_Data/03_Analysis_Input/Global_v5"
EXISTING_ARM = ROOT / "04_Tables/Global_v5_Clean_Arm_Pairs.csv"
DEFAULT_SOURCE_CSV = OUT_V5 / "Supplemental_Source_Records_22Studies_v5.csv"

# Strictly audited 22 sibling-DB non-overlapping open-field salt-affected cereal studies (DOI-verified, zero confounders)
# Plus 2 direct-PDF-verified factorial tables below (Zhang 2020 ISCM vs ICM; Wang 2026 F1 vs F2 under identical saline irrigation)
# Tuple format: (doi_clean, crop_or_None, allowed_rules, soil_typology_override, ec_ctrl_min_or_None)
# Rule format: (treatment_class, organic_substr_or_None, inorganic_substr_or_None, v5_pathway, year_or_material_exclude_substr_or_seq, crop_row_override_or_None, loc_substr_or_None)
CURATED_SPECS = [
    ("10.3390/agronomy12102294", "Maize", [
        ("Organic_Straw_Residue", "maize", None, "Straw/Mulch", None, None, None),
        ("Organic_Manure_Compost", "cow dung", None, "Manure", None, None, None),
    ], "Sodic", None),
    ("10.1080/00380768.2012.762634", "Wheat", [
        ("Inorganic_Gypsum_Ca", None, "gypsum", "Gypsum/Ca", None, None, None),
        ("Organic_Manure_Compost", "farmyard", None, "Manure", None, None, None),
        ("Combined_Inorg_Org", "farmyard", "gypsum", "Gypsum+Manure/Compost", None, None, None),
    ], "Saline-Sodic", None),
    ("10.1071/ea00114", "Rice", [
        ("Inorganic_Gypsum_Ca", None, "gypsum", "Gypsum/Ca", "ferrogypsum", None, None),
        ("Combined_Inorg_Org", "farmyard", "gypsum", "Gypsum+Manure/Compost", "ferrogypsum", None, None),
    ], "Sodic", None),
    ("10.3390/plants9101346", "Wheat", [
        ("Organic_Biochar", "biochar", None, "Biochar", None, None, None),
    ], "Saline-Sodic", None),
    ("10.3390/plants14010085", "Wheat", [
        ("Organic_Biochar", "biochar", None, "Biochar", None, None, None),
    ], "Saline-Sodic", None),
    ("10.1111/jac.12598", "Wheat", [
        ("Inorganic_Gypsum_Ca", None, "caso4", "Gypsum/Ca", None, None, None),
    ], "Saline-Sodic", None),
    ("10.1007/s10343-026-01359-1", "Wheat", [
        ("Organic_Manure_Compost", "compost", None, "Compost/OrgFert", None, None, None),
        ("Organic_Biochar", "biochar", None, "Biochar", None, None, None),
    ], "Saline", None),
    ("10.1016/j.eti.2021.102070", "Rice", [
        ("Organic_Straw_Residue", "rice straw", None, "Straw/Mulch", None, None, None),
        ("Organic_Biochar", "biochar", None, "Biochar", None, None, None),
    ], "Saline-Sodic", None),
    ("10.1016/j.jece.2026.123624", "Rice", [
        ("Organic_Biochar", "biochar", None, "Biochar", None, None, None),
    ], "Saline-Sodic", None),
    ("10.1007/s42729-026-03231-7", "Maize", [
        ("Organic_Straw_Residue", "wheat straw", None, "Straw/Mulch", None, None, None),
    ], "Saline", None),
    ("10.1002/ldr.4370", "Maize", [
        ("Organic_Straw_Residue", "maize straw", None, "Straw/Mulch", None, None, None),
    ], "Saline-Sodic", None),
    ("10.1016/0167-1987(92)90023-5", "Wheat", [
        ("Organic_Straw_Residue", "wheat stubble", None, "Straw/Mulch", None, None, None),
        ("Inorganic_Gypsum_Ca", None, "gypsum", "Gypsum/Ca", None, None, None),
    ], "Sodic", None),
    ("10.22438/jeb/41/6/si-256", "Wheat", [
        ("Organic_Manure_Compost", "fym", None, "Manure", None, None, None),
    ], "Saline-Sodic", None),
    ("10.1111/j.1747-0765.2008.00330.x", "Rice", [
        ("Organic_Straw_Residue", "rice straw", None, "Straw/Mulch", None, None, None),
        ("Organic_Manure_Compost", "cow manure", None, "Manure", None, None, None),
    ], "Saline", None),
    # --- Round-2 targeted sparse-cell supplementation (5 sibling-DB + 2 direct-PDF factorial tables) ---
    # 19. Yash P. Singh et al. (2019), India, Sodic (pH 9.3, ESP 52.0); T1 = 100% RDN NPK control
    ("10.1080/00103624.2019.1671446", None, [
        ("Combined_Inorg_Org", "vermicompost", "npk", "Compost/OrgFert", None, "Rice", "rice"),
        ("Combined_Inorg_Org", "municipal solid waste compost", "npk", "Compost/OrgFert", None, "Rice", "rice"),
        ("Combined_Inorg_Org", "vermicompost", "npk", "Compost/OrgFert", None, "Wheat", "wheat"),
        ("Combined_Inorg_Org", "municipal solid waste compost", "npk", "Compost/OrgFert", None, "Wheat", "wheat"),
    ], "Sodic", None),
    # 20. Núñez-Ramírez et al. (2022), Mexico, Saline (pH 8.7, ECe 5.08 dS/m); wheat straw vs SI0
    ("10.28940/terra.v40i0.1010", "Wheat", [
        ("Organic_Straw_Residue", "wheat straw", None, "Straw/Mulch", None, None, None),
    ], "Saline", None),
    # 21. O.P. Choudhary et al. (2011), India, 15-yr Sodic water irrigation (SW control, identical 150 N)
    ("10.1016/j.fcr.2011.01.004", None, [
        ("Organic_Straw_Residue", "wheat straw", None, "Straw/Mulch", None, "Rice", "rice"),
        ("Organic_Manure_Compost", "farmyard manure", None, "Manure", None, "Rice", "rice"),
        ("Inorganic_Gypsum_Ca", None, "gypsum", "Gypsum/Ca", None, "Rice", "rice"),
        ("Organic_Straw_Residue", "wheat straw", None, "Straw/Mulch", None, "Wheat", "wheat"),
        ("Organic_Manure_Compost", "farmyard manure", None, "Manure", None, "Wheat", "wheat"),
        ("Inorganic_Gypsum_Ca", None, "gypsum", "Gypsum/Ca", None, "Wheat", "wheat"),
    ], "Sodic", 1.0),
    # 22. Mahmoud A. Aiad et al. (2021), Egypt, Saline-Sodic (pH 8.27, EC 6.13, ESP 17.05); pure compost vs CK
    ("10.3390/agronomy11122495", None, [
        ("Organic_Manure_Compost", "compost", None, "Compost/OrgFert", None, "Wheat", "wheat"),
        ("Organic_Manure_Compost", "compost", None, "Compost/OrgFert", None, "Maize", "maize"),
    ], "Saline-Sodic", None),
    # 23. Mohamed A. Abd El-Aziz et al. (2025), Egypt, Saline-Sodic (pH 8.25, EC_1:2.5 9.86, ESP 37.98); pure compost vs T1 (exact SDs + paired EC)
    ("10.3390/agronomy15030510", None, [
        ("Organic_Manure_Compost", "compost", None, "Compost/OrgFert", None, "Maize", "maize"),
        ("Organic_Manure_Compost", "compost", None, "Compost/OrgFert", None, "Wheat", "wheat"),
    ], "Saline-Sodic", None),
    # --- Round-3 audit-verified open-field sparse-cell & split-coapp supplementation ---
    # 24. Ethiopia (2024-2025), Saline-Sodic (pH 8.3, EC 6.8 dS/m); strictly Table 3 Maize G0C0 factorial block
    ("10.1002/jpln.70113", "Maize", [
        ("Combined_Inorg_Org", "filter cake compost", "gypsum", "Gypsum+Manure/Compost", None, None, "table 3"),
        ("Organic_Manure_Compost", "filter cake compost", None, "Compost/OrgFert", None, None, "table 3"),
    ], "Saline-Sodic", None),
    # 25. USA (2013), Saline-Sodic (pH 7.67, ECe 4.14 dS/m); strictly Table 4 2013 Maize BS_CK CaSO4·2H2O (excludes 2014 soybean / 2015 sorghum)
    ("10.2134/agronj2018.04.0296", "Maize", [
        ("Inorganic_Gypsum_Ca", None, "caso4", "Gypsum/Ca", ("2014", "2015"), None, "table 4"),
    ], "Saline-Sodic", None),
    # 26. Egypt (2017-2018), Saline-Sodic (ECe 7.6 dS/m); Table 2 Rice straw + gypsum (ESP requirement) vs D_Control
    ("10.1007/s12517-019-4653-0", "Rice", [
        ("Organic_Straw_Residue", "rice straw", "gypsum", "Gypsum+Straw", None, None, "table 2"),
    ], "Saline-Sodic", None),
]

# Direct PDF-verified zero-confounder factorial table pairs (identical cultivar/density/NPK/salinity between T and C)
DIRECT_PDF_SPECS = [
    # 27. Jishi Zhang et al. (2020), Agron. J. 112:3076-3088, Yellow River Delta coastal saline (pH 8.09, EC_1:5=717 uS/cm, n=4)
    #     Table 2: ISCM vs ICM holds variety, seeding density, and optimal NPK 100% identical; ONLY difference = FGDG (15 Mg/ha) + cow manure (30 Mg/ha)
    {
        "doi": "10.1002/agj2.20249",
        "first_author": "Jishi Zhang",
        "pub_year": 2020,
        "country": "China",
        "soil_typology": "Saline",
        "ec_extract_basis": "EC_1_5",
        "n_replicates": 4.0,
        "duration_years": 2,
        "condition": "irrigated_upland | pH=8.09 | EC_1:5=0.717 dS/m (ISCM vs ICM exact iso-NPK/density)",
        "rows": [
            ("Wheat", "Gypsum+Manure/Compost", "FGDG 15 + Cow manure 30 Mg/ha (ISCM)", "ICM (same NPK & density)", "2016-2017", "Table 2", 8.11, 7.21),
            ("Wheat", "Gypsum+Manure/Compost", "FGDG 15 + Cow manure 30 Mg/ha (ISCM)", "ICM (same NPK & density)", "2017-2018", "Table 2", 7.83, 7.44),
            ("Maize", "Gypsum+Manure/Compost", "FGDG 15 + Cow manure 30 Mg/ha (ISCM)", "ICM (same NPK & density)", "2016-2017", "Table 2", 10.40, 9.43),
            ("Maize", "Gypsum+Manure/Compost", "FGDG 15 + Cow manure 30 Mg/ha (ISCM)", "ICM (same NPK & density)", "2017-2018", "Table 2", 8.07, 7.38),
        ],
    },
    # 25. Jintao Wang et al. (2026), Agric. Water Manage. 335:110794, North China Plain saline irrigation (pH 8.48, 2018-2021, n=3)
    #     Table 8: Iso-nitrogenous Cow Manure (F1, 6.618 t/ha) vs Chemical Fertilizer (F2) paired within identical saline irrigation regimes (S2=3 g/L, S3=5 g/L; freshwater S1 excluded)
    {
        "doi": "10.1016/j.agwat.2026.110794",
        "first_author": "Jintao Wang",
        "pub_year": 2026,
        "country": "China",
        "soil_typology": "Saline",
        "ec_extract_basis": "EC_1_5",
        "n_replicates": 3.0,
        "duration_years": 3,
        "condition": "brackish_irrigated (3-5 g/L) | pH=8.48 | iso-N Cow manure (F1) vs Chemical (F2)",
        "rows": [
            ("Wheat", "Manure", "F1W1S2 (Cow manure, 80mm 3 g/L)", "F2W1S2 (Chem NPK, 80mm 3 g/L)", "2018-2021", "Table 8", 5.68, 4.44),
            ("Wheat", "Manure", "F1W1S3 (Cow manure, 80mm 5 g/L)", "F2W1S3 (Chem NPK, 80mm 5 g/L)", "2018-2021", "Table 8", 5.87, 4.80),
            ("Wheat", "Manure", "F1W2S2 (Cow manure, 160mm 3 g/L)", "F2W2S2 (Chem NPK, 160mm 3 g/L)", "2018-2021", "Table 8", 5.62, 4.65),
            ("Wheat", "Manure", "F1W2S3 (Cow manure, 160mm 5 g/L)", "F2W2S3 (Chem NPK, 160mm 5 g/L)", "2018-2021", "Table 8", 5.85, 4.85),
            ("Maize", "Manure", "F1W1S2 (Cow manure, 80mm 3 g/L)", "F2W1S2 (Chem NPK, 80mm 3 g/L)", "2018-2021", "Table 8", 11.21, 9.47),
            ("Maize", "Manure", "F1W1S3 (Cow manure, 80mm 5 g/L)", "F2W1S3 (Chem NPK, 80mm 5 g/L)", "2018-2021", "Table 8", 9.52, 9.50),
            ("Maize", "Manure", "F1W2S2 (Cow manure, 160mm 3 g/L)", "F2W2S2 (Chem NPK, 160mm 3 g/L)", "2018-2021", "Table 8", 10.25, 8.66),
            ("Maize", "Manure", "F1W2S3 (Cow manure, 160mm 5 g/L)", "F2W2S3 (Chem NPK, 160mm 5 g/L)", "2018-2021", "Table 8", 8.84, 7.73),
        ],
    },
]


def to_t_ha(val: float, unit: str) -> float:
    u = str(unit or "").strip().lower().replace(" ", "")
    if u in ("t/ha", "t/hm2", "mg/ha", "mghm-2", "ton/ha", "t·ha-1", "tha-1", "mg·ha-1", "t/hm^2", "mg/hm2", "mgha-1"):
        return float(val)
    if u in ("kg/ha", "kg/hm2", "kgha-1", "kghm-2"):
        return float(val) / 1000.0
    if u in ("q/ha", "dt/ha"):
        return float(val) / 10.0
    if u in ("10^4kg/ha", "104kg/ha"):
        return float(val) * 10.0
    if u in ("x10^3kg/ha", "10^3kg/ha"):
        return float(val)
    raise ValueError(f"Unsupported unit: {unit}")


def map_ec_basis(ratio_str: str) -> str:
    s = str(ratio_str or "").lower()
    if "1:5" in s:
        return "EC_1_5"
    if "1:2" in s:
        return "EC_1_2"
    if "ece" in s or "saturated" in s:
        return "ECe"
    return "Unspecified"


def main():
    parser = argparse.ArgumentParser(description="Curate audited supplemental open-field 3-cereal pairs for Global-v5.")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(os.environ["SUPPLEMENTAL_SOURCE_CSV"]) if os.environ.get("SUPPLEMENTAL_SOURCE_CSV") else DEFAULT_SOURCE_CSV,
        help="Path to curated supplemental source CSV (defaults to repository-bundled 22-study source table).",
    )
    args = parser.parse_args()
    sib = pd.read_csv(args.source, low_memory=False)
    sib["doi_clean"] = sib["doi"].fillna("").astype(str).str.lower().str.replace("https://doi.org/", "", regex=False).str.strip()

    existing = pd.read_csv(EXISTING_ARM)
    base_existing = existing[existing["pair_tier"] != "supplemental_audited_v5"]
    existing_dois = set(base_existing["doi"].dropna().astype(str).str.lower().str.replace("https://doi.org/", "", regex=False).str.strip())

    yield_rows = []
    paired_rows = []

    for doi_c, crop_nm_default, rules, soil_typ, ec_ctrl_min in CURATED_SPECS:
        assert doi_c not in existing_dois, f"Duplicate DOI detected: {doi_c}"
        sub = sib[sib["doi_clean"] == doi_c].copy()
        assert not sub.empty, f"DOI not found in sibling master: {doi_c}"
        sha = "supp_" + hashlib.sha256(doi_c.encode("utf-8")).hexdigest()[:40]

        gy = sub[(sub["metric_name"] == "grain_yield") & (sub["mean_control"] > 0) & (sub["mean_treatment"] > 0)].copy()
        ec = sub[(sub["metric_name"] == "EC") & (sub["mean_control"] > 0) & (sub["mean_treatment"] > 0)].copy()
        if ec_ctrl_min is not None and not ec.empty:
            ec = ec[ec["mean_control"] >= ec_ctrl_min].copy()
        # Strict equal-N purity for Yash P. Singh (2019): T1 control received 100% RDN (150 kg N/ha);
        # exclude reduced-N T6 (75% RDN = 112.5 kg N/ha + vermicompost) while keeping equal-N T7/T5 (150 kg N/ha).
        if doi_c == "10.1080/00103624.2019.1671446" and "n_fertilizer_kg_ha" in sub.columns:
            gy = gy[pd.to_numeric(gy["n_fertilizer_kg_ha"], errors="coerce").fillna(150.0) >= 149.0].copy()
            if not ec.empty:
                ec = ec[pd.to_numeric(ec["n_fertilizer_kg_ha"], errors="coerce").fillna(150.0) >= 149.0].copy()

        # Match grain_yield rows strictly against allowed canonical rules
        matched_gy = []
        for _, r in gy.iterrows():
            tc = str(r["treatment_class"] or "")
            om = str(r["organic_material"] or "").lower()
            im = str(r["inorganic_material"] or "").lower()
            yr = str(r["year_or_season"] or "").lower()
            loc_l = (str(r["source_locator"] or "") + " " + yr).lower()
            pw_hit = None
            crop_nm = crop_nm_default
            for r_tc, r_om, r_im, r_pw, r_excl, r_crop, r_loc in rules:
                if tc != r_tc:
                    continue
                if r_om is not None and r_om not in om:
                    continue
                if r_im is not None and r_im not in im:
                    continue
                if r_excl is not None:
                    excl_seq = (r_excl,) if isinstance(r_excl, str) else tuple(r_excl)
                    if any(ex in yr or ex in im or ex in om for ex in excl_seq):
                        continue
                if r_loc is not None and r_loc not in loc_l:
                    continue
                pw_hit = r_pw
                if r_crop is not None:
                    crop_nm = r_crop
                break
            if pw_hit is None or crop_nm is None:
                continue

            mT = to_t_ha(float(r["mean_treatment"]), str(r["unit"]))
            mC = to_t_ha(float(r["mean_control"]), str(r["unit"]))
            if mT <= 0 or mC <= 0:
                continue
            lnrr = math.log(mT / mC)
            pct_chg = (mT / mC - 1.0) * 100.0
            abs_diff = mT - mC

            n_rep = float(r["n_replicates"]) if pd.notna(r["n_replicates"]) and float(r["n_replicates"]) >= 2 else np.nan
            err_type = str(r["error_type"] or "").strip().upper()
            eT = float(r["error_treatment"]) if pd.notna(r["error_treatment"]) and float(r["error_treatment"]) > 0 else np.nan
            eC = float(r["error_control"]) if pd.notna(r["error_control"]) and float(r["error_control"]) > 0 else np.nan

            sdT = sdC = np.nan
            var_lnrr = np.nan
            vw_elig = False
            if err_type in ("SD", "SE") and pd.notna(eT) and pd.notna(eC) and pd.notna(n_rep):
                eT_t = to_t_ha(eT, str(r["unit"]))
                eC_t = to_t_ha(eC, str(r["unit"]))
                if err_type == "SE":
                    sdT = eT_t * math.sqrt(n_rep)
                    sdC = eC_t * math.sqrt(n_rep)
                else:
                    sdT = eT_t
                    sdC = eC_t
                var_lnrr = (sdT ** 2) / (n_rep * (mT ** 2)) + (sdC ** 2) / (n_rep * (mC ** 2))
                vw_elig = True

            dur_v = float(r["duration_years"]) if pd.notna(r["duration_years"]) and float(r["duration_years"]) > 0 else 1.0
            yr_cnt = max(1, int(round(dur_v)))
            loc_str = str(r["source_locator"] or "")
            is_fig = "fig" in loc_str.lower()
            ec_basis = map_ec_basis(str(r["ec_extraction_ratio"] or ""))
            ctrl_id = f"{r['control_arm_id']}__{r['year_or_season']}"
            t_label = " + ".join([x for x in [str(r["inorganic_material"] or "").strip(), str(r["organic_material"] or "").strip()] if x and x.lower() != "nan"])

            row_dict = {
                "pair_tier": "supplemental_audited_v5",
                "sha": sha,
                "doi": doi_c,
                "in_legacy_109_db": False,
                "pdf_basename": f"{r['first_author']}_{int(r['pub_year'])}_{doi_c.replace('/', '_')}",
                "country": str(r["country"]),
                "route": "Supplemental_Audited_v5",
                "crop": crop_nm,
                "outcome_class": "marketable_or_grain_yield",
                "outcome_raw": f"grain_yield ({r['unit']})",
                "period": str(r["year_or_season"] or "pooled"),
                "years_detected": str(r["year_or_season"] or ""),
                "trial": loc_str,
                "condition": f"{r['water_regime']} | pH={r['initial_ph']} | EC={r['initial_ec_val']}",
                "treatment_group": t_label or pw_hit,
                "control_group": str(r["control_arm_id"] or "CK"),
                "materials_treatment": pw_hit,
                "unit_mode": "standardized_t_ha",
                "mean_T": round(mT, 4),
                "mean_C": round(mC, 4),
                "abs_diff_t_ha": round(abs_diff, 4),
                "pct_change": round(pct_chg, 3),
                "lnRR": round(lnrr, 5),
                "sd_T": round(sdT, 5) if pd.notna(sdT) else np.nan,
                "sd_C": round(sdC, 5) if pd.notna(sdC) else np.nan,
                "sd_T_source": err_type if vw_elig else "",
                "sd_C_source": err_type if vw_elig else "",
                "n_T": n_rep,
                "n_C": n_rep,
                "n_backfilled_from_design": False,
                "var_lnRR": round(var_lnrr, 6) if pd.notna(var_lnrr) else np.nan,
                "variance_weighted_eligible": vw_elig,
                "n_weighted_eligible": True,
                "non_saline_flagged": False,
                "source_kind_T": "figure" if is_fig else "table",
                "source_kind_C": "figure" if is_fig else "table",
                "any_figure_digitized": is_fig,
                "has_paired_soil_in_pdf": not ec.empty,
                "has_dose_in_pdf": True,
                "has_numeric_econ_in_pdf": False,
                "shared_control_id": ctrl_id,
                "treatment_record_id": f"{sha}_{len(matched_gy)}",
                "page_T": loc_str,
                "page_C": loc_str,
                "title": f"{r['first_author']} ({int(r['pub_year'])}) {crop_nm} {pw_hit} [{doi_c}]",
                "v5_pathway": pw_hit,
                "v5_decoded_arm": t_label or pw_hit,
                "soil_typology": soil_typ,
                "distinct_years_count": yr_cnt,
                "application_regime": "multi_year" if yr_cnt >= 2 else "single_season",
                "soil_broad": "Sodic/Saline-Sodic" if soil_typ in ("Sodic", "Saline-Sodic") else soil_typ,
                "ec_extract_basis": ec_basis,
                "_tc_raw": tc,
                "_ctrl_raw": str(r["control_arm_id"] or ""),
                "_yr_raw": str(r["year_or_season"] or ""),
                "_org_raw": om,
                "_inorg_raw": im,
            }
            yield_rows.append(row_dict)
            matched_gy.append(row_dict)

        # Pair exact matching EC rows (same treatment_class & same canonical arm, matched by control_arm_id / year)
        if not ec.empty and matched_gy:
            # Filter ec to canonical allowed rules too
            ec_filt = []
            for _, er in ec.iterrows():
                tc = str(er["treatment_class"] or "")
                om = str(er["organic_material"] or "").lower()
                im = str(er["inorganic_material"] or "").lower()
                yr = str(er["year_or_season"] or "").lower()
                loc_l = (str(er["source_locator"] or "") + " " + yr).lower()
                pw_hit = None
                for r_tc, r_om, r_im, r_pw, r_excl, _, r_loc in rules:
                    if tc != r_tc:
                        continue
                    if r_om is not None and r_om not in om:
                        continue
                    if r_im is not None and r_im not in im:
                        continue
                    if r_excl is not None:
                        excl_seq = (r_excl,) if isinstance(r_excl, str) else tuple(r_excl)
                        if any(ex in yr or ex in im or ex in om for ex in excl_seq):
                            continue
                    if r_loc is not None and r_loc.startswith("table") and r_loc not in loc_l:
                        continue
                    pw_hit = r_pw
                    break
                if pw_hit is None:
                    continue
                ec_filt.append((pw_hit, er))

            for g_row in matched_gy:
                pw_g = g_row["v5_pathway"]
                # Match same pathway + control_arm_id if available, else same pathway mean
                cands = [er for pw_e, er in ec_filt if pw_e == pw_g and str(er["control_arm_id"] or "") == g_row["_ctrl_raw"]]
                if not cands:
                    cands = [er for pw_e, er in ec_filt if pw_e == pw_g]
                if not cands:
                    continue
                ec_T_m = float(np.mean([float(er["mean_treatment"]) for er in cands]))
                ec_C_m = float(np.mean([float(er["mean_control"]) for er in cands]))
                if ec_T_m > 0 and ec_C_m > 0:
                    ec_basis = g_row["ec_extract_basis"]
                    mult = 7.5 if ec_basis == "EC_1_5" else (2.2 if ec_basis == "EC_1_2" else 1.0)
                    paired_rows.append({
                        "sha": sha,
                        "country": g_row["country"],
                        "crop": g_row["crop"],
                        "dominant_material": pw_g,
                        "treatment_group": g_row["treatment_group"],
                        "control_group": g_row["control_group"],
                        "period": g_row["period"],
                        "yield_lnRR": g_row["lnRR"],
                        "yield_pct_change": g_row["pct_change"],
                        "ec_T": round(ec_T_m, 4),
                        "ec_C": round(ec_C_m, 4),
                        "ec_pct_change": round((ec_T_m / ec_C_m - 1.0) * 100.0, 2),
                        "ec_match_mode": "exact_arm_supplemental",
                        "esp_pct_change": np.nan,
                        "ph_diff": np.nan,
                        "ec_extract_basis": ec_basis,
                        "v5_pathway": pw_g,
                        "ec_C_equiv_dSm": round(ec_C_m * mult, 4),
                        "ec_T_equiv_dSm": round(ec_T_m * mult, 4),
                    })

    # Ingest direct PDF-verified zero-confounder factorial table pairs (Zhang 2020 ISCM vs ICM; Wang 2026 F1 vs F2 saline)
    for spec in DIRECT_PDF_SPECS:
        doi_c = spec["doi"].lower().strip()
        assert doi_c not in existing_dois, f"Duplicate DOI detected: {doi_c}"
        sha = "supp_" + hashlib.sha256(doi_c.encode("utf-8")).hexdigest()[:40]
        soil_typ = spec["soil_typology"]
        yr_cnt = int(spec["duration_years"])
        n_rep = float(spec["n_replicates"])
        for idx_r, (crop_nm, pw_hit, t_lbl, c_lbl, per_s, loc_s, mT, mC) in enumerate(spec["rows"]):
            lnrr = math.log(mT / mC)
            pct_chg = (mT / mC - 1.0) * 100.0
            abs_diff = mT - mC
            yield_rows.append({
                "pair_tier": "supplemental_audited_v5",
                "sha": sha,
                "doi": doi_c,
                "in_legacy_109_db": False,
                "pdf_basename": f"{spec['first_author']}_{spec['pub_year']}_{doi_c.replace('/', '_')}",
                "country": spec["country"],
                "route": "Supplemental_Audited_v5_PDF",
                "crop": crop_nm,
                "outcome_class": "marketable_or_grain_yield",
                "outcome_raw": "grain_yield (t/ha)",
                "period": per_s,
                "years_detected": per_s,
                "trial": loc_s,
                "condition": spec["condition"],
                "treatment_group": t_lbl,
                "control_group": c_lbl,
                "materials_treatment": pw_hit,
                "unit_mode": "standardized_t_ha",
                "mean_T": round(mT, 4),
                "mean_C": round(mC, 4),
                "abs_diff_t_ha": round(abs_diff, 4),
                "pct_change": round(pct_chg, 3),
                "lnRR": round(lnrr, 5),
                "sd_T": np.nan,
                "sd_C": np.nan,
                "sd_T_source": "",
                "sd_C_source": "",
                "n_T": n_rep,
                "n_C": n_rep,
                "n_backfilled_from_design": False,
                "var_lnRR": np.nan,
                "variance_weighted_eligible": False,
                "n_weighted_eligible": True,
                "non_saline_flagged": False,
                "source_kind_T": "table",
                "source_kind_C": "table",
                "any_figure_digitized": False,
                "has_paired_soil_in_pdf": False,
                "has_dose_in_pdf": True,
                "has_numeric_econ_in_pdf": False,
                "shared_control_id": f"{c_lbl}__{per_s}",
                "treatment_record_id": f"{sha}_{idx_r}",
                "page_T": loc_s,
                "page_C": loc_s,
                "title": f"{spec['first_author']} ({spec['pub_year']}) {crop_nm} {pw_hit} [{doi_c}]",
                "v5_pathway": pw_hit,
                "v5_decoded_arm": t_lbl,
                "soil_typology": soil_typ,
                "distinct_years_count": yr_cnt,
                "application_regime": "multi_year" if yr_cnt >= 2 else "single_season",
                "soil_broad": "Sodic/Saline-Sodic" if soil_typ in ("Sodic", "Saline-Sodic") else soil_typ,
                "ec_extract_basis": spec["ec_extract_basis"],
                "_tc_raw": "",
                "_ctrl_raw": c_lbl,
                "_yr_raw": per_s,
                "_org_raw": "",
                "_inorg_raw": "",
            })

    df_y = pd.DataFrame(yield_rows).drop(columns=["_tc_raw", "_ctrl_raw", "_yr_raw", "_org_raw", "_inorg_raw"])
    df_p = pd.DataFrame(paired_rows)

    OUT_V5.mkdir(parents=True, exist_ok=True)
    df_y.to_csv(OUT_V5 / "Supplemental_Verified_Field_Pairs_v5.csv", index=False, encoding="utf-8-sig")
    df_p.to_csv(OUT_V5 / "Supplemental_Paired_Soil_Yield_v5.csv", index=False, encoding="utf-8-sig")

    print(f"Curated {df_y['sha'].nunique()} supplemental studies ({len(df_y)} yield pairs; {df_p['sha'].nunique()} paired-EC studies, {len(df_p)} EC-yield pairs)")
    print("\nBreakdown by Crop x Pathway:")
    print(df_y.groupby(["crop", "v5_pathway"]).agg(k=("sha", "nunique"), n=("lnRR", "size"), mean_pct=("lnRR", lambda s: round((math.exp(s.mean()) - 1) * 100, 1))))
    print("\nPaired-EC supplemental studies:")
    ec_sum = df_p.groupby("sha").agg(
        country=("country", "first"), crop=("crop", "first"), pw=("v5_pathway", "first"),
        n=("ec_T", "size"), y_ln=("yield_lnRR", "mean"), ec_ln=("ec_T", lambda s: 0.0)
    )
    for sha_k, g in df_p.groupby("sha"):
        ec_ln = float(np.mean(np.log(g["ec_T"] / g["ec_C"])))
        y_ln = float(g["yield_lnRR"].mean())
        print(f"  {g['country'].iloc[0]:10s} | {g['crop'].iloc[0]:5s} | {g['v5_pathway'].iloc[0]:15s} | n={len(g):2d} | ec_ln={ec_ln:+.2f} | y_ln={y_ln:+.2f}")


if __name__ == "__main__":
    main()

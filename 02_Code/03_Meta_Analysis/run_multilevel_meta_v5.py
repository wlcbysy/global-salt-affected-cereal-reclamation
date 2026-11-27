#!/usr/bin/env python3
"""Global v5 Clean Arm-Level Multilevel CHE-REML Meta-Analysis, CR2 Cluster-Robust SEs,
95% Prediction Intervals, Hierarchical Empirical-Bayes Cell Shrinkage, Fixed Publication-Bias
Diagnostics, and EC_1:5 -> EC_e Harmonization.

Global-v5 dual-metric CHE-3-level REML meta-analysis and strict within-study arm decoding:
  1. ZERO whole-PDF material fallback (`pdf_mats[sha]` completely eliminated): every arm is decoded
     strictly from its own treatment label + exact/token-matched `application`/`design` definitions
     in `fulltext.sqlite3` (read-only), with zero-dose/unamended controls strictly excluded from
     material subtraction and feedstock disambiguation (e.g., straw biochar != straw; green manure
     != livestock manure; pyrite/CaCl2 != gypsum).
  2. Mutually exclusive canonical pathway assignment (ZERO double-counting across pathways):
       - Solo pathways: Gypsum/Ca, Straw/Mulch, Compost/OrgFert, Manure, Biochar
       - Co-application pathway: Gypsum+Organic (gypsum + straw/manure/compost/biochar)
       - Non-core soil amendments / organic combos separated cleanly from the 6 LP pathways
  3. Upstream eligibility purging: excludes pot/greenhouse/lysimeter/hydroponic leaks, normal-soil
     arms, mislabeled crops (sunflower under rice), and pure saline-water stress trials (removing
     the need for any downstream plotting-time regex filter!).
  4. Exact Correlated and Hierarchical Effects (CHE) 3-level REML (Pustejovsky & Tipton 2022):
     explicitly models shared-control sampling covariance Cov(e_ij, e_ik) = v_C within each
     `(sha, shared_control_id)` block + between-study tau2_b + within-study tau2_w, paired with
     Bell-McCaffrey CR2 cluster-robust SEs, exact Satterthwaite df, and 95% Prediction Intervals.
  5. Fixed publication-bias diagnostics: Egger's test regressed strictly on sampling SE (`se_within`,
     NOT `sqrt(vi + tau2)`), verified via Nakagawa et al. (2022) `1/sqrt(n_eff)` precision test
     and strict observed-SD subset, plus random-effects weighted Fail-Safe N and Trim-and-Fill L0.
  6. EC_1:5 -> EC_e harmonization (Slavich & Petterson 1993) for paired baseline EC moderator audit.

Outputs (preserving all legacy v4 tables untouched):
  - 04_Tables/Global_v5_Clean_Arm_Pairs.csv
  - 04_Tables/Global_v5_Multilevel_Meta_Matrix.csv
  - 04_Tables/Global_v5_Meta_Moderators_and_Bias.csv
  - 04_Tables/Global_v5_PRISMA_Flow_Counts.csv
  - 04_Tables/Global_v5_Paired_Soil_Yield.csv
  - 01_Data/03_Analysis_Input/Global_v5/Global_v5_Meta_Report.md
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
PAIRS_CSV = ROOT / "01_Data/03_Analysis_Input/Fulltext_Rescued_Yield_Pairs.csv"
SOIL_STUDY_CSV = ROOT / "01_Data/03_Analysis_Input/Fulltext_Study_SoilTypology.csv"
PAIRED_SOIL_CSV = ROOT / "01_Data/03_Analysis_Input/Fig1_Paired_Soil_Yield.csv"
DURATION_CSV = ROOT / "01_Data/03_Analysis_Input/Fig1_Duration_Regime.csv"
CATALOG_CSV = ROOT / "01_Data/03_Analysis_Input/Fulltext_Yield_PDF_Catalog.csv"
SQLITE_DB = ROOT / "01_Data/02_Extraction/DeepSeek_Fulltext/fulltext.sqlite3"

TABLES = ROOT / "04_Tables"
OUT_V5 = ROOT / "01_Data/03_Analysis_Input/Global_v5"

SEED = 20261122
N_BOOT = 2000

CORE_6_PATHWAYS = [
    "Gypsum/Ca",
    "Straw/Mulch",
    "Compost/OrgFert",
    "Manure",
    "Biochar",
    "Gypsum+Manure/Compost",
]
CORE_REPORTED_PATHWAYS = CORE_6_PATHWAYS + ["Gypsum+Straw", "Gypsum+Biochar", "Organic_Combo"]

# Strict word-boundary regexes (NO 'char' substring; NO 'green manure' -> Manure; NO Pyrite/CaCl2 -> Gypsum)
PAT_CK_PURE = re.compile(
    r"^(ck|control|check|untreated|unamended|blank|t0|t1\s*\(?control|ck0|s0|rs0|g0|b0|m0|c0|"
    r"fym0|nm|0|0\.0|ns|no\s+straw|no\s+amend\w*|without\s+\w+|straw\s+remov\w*|rh0\s*rs0\s*sd0.*)$",
    re.I,
)
PAT_MATS = {
    "Gypsum/Ca": re.compile(
        r"(\bgypsum\b|\bfgd\b|phosphogypsum|desulfur\w*\s+gypsum|caso4|calcium\s+sulfate|"
        r"\b\d+\s*%\s*g\.?r\.?\b|\bsgr\b|\bg\.?r\.?\s*@|石膏)",
        re.I,
    ),
    "Biochar": re.compile(
        r"(\bbiochar\b|\bbio-char\b|\bcharcoal\b|pyroly\w*\s+char|straw\s+char|wood\s+char|生物炭)",
        re.I,
    ),
    "Straw/Mulch": re.compile(
        r"(\bstraw\b|\bstubble\b|crop\s+residue|maize\s+stover|corn\s+stover|wheat\s+residue|"
        r"rice\s+residue|straw\s+return|straw\s+mulch|straw\s+incorporat|秸秆)",
        re.I,
    ),
    "Compost/OrgFert": re.compile(
        r"(\bcompost\b|vermicompost|msw\s*compost|\bmswc\b|organic\s+fertiliz|commercial\s+organic|"
        r"bio-organic\s+fertiliz|堆肥|有机肥)",
        re.I,
    ),
    "Manure": re.compile(
        r"(\bfym\b|farmyard\s+manure|farm\s+yard\s+manure|\bcow\s+manure|\bcattle\s+manure|"
        r"\bsheep\s+manure|\bpoultry\s+manure|\bchicken\s+manure|\bpig\s+manure|\bswine\s+manure|"
        r"\blivestock\s+manure|\banimal\s+manure|\bcow\s+dung\b|\bdung\b|牛粪|羊粪|鸡粪|猪粪|农家肥|厩肥)",
        re.I,
    ),
}
PAT_PLAIN_MANURE = re.compile(r"(?<!green\s)(?<!green-)\bmanure\b", re.I)
PAT_GREEN_MANURE = re.compile(r"green\s*-?\s*manur\w*|\bsesbania\b|\bdhaincha\b|\bastragalus\b|\bvetch\b|\bclover\b|绿肥", re.I)
PAT_EXCL_ARM = re.compile(
    r"(\bpot\s+exp|\bpot\s+trial|plastic\s+pot|greenhouse|glasshouse|growth\s+chamber|"
    r"lysimeter|incubation|hydroponic|normal\s+soil|non-saline\s+soil|unsalinized)",
    re.I,
)
PAT_SAL_WATER_STRESS = re.compile(
    r"(sea\s*water|saline\s+water\s+irrig|saline\s+irrig|aquacrop|collector.drainage|alternating\s+sodic|brackish\s+water\s+irrig)",
    re.I,
)
# Verified upstream methodological exclusions:
#  - 10.2134/cftm2018.01.0001: explicitly non-sodic, non-saline Midwest USA trial
#  - 10.3390/agronomy13061593: Mekong Delta pyritic acid soil (pH < 5.5, outside alkaline root-zone scope)
#  - 10.2134/cs2018.51.0604: Oregon inland PNW acidic soil (pH < 5.5) alkaline biochar liming trial (bu/ac)
#  - 10.1007/978-3-030-72110-7: Springer edited book proceedings mixing non-saline Rostov meadow chernozem chapters
#  - 10.1007/978-94-007-5684-7: Edited book chapter excluded in Table S4 without verifiable solo amendment control
#  - 10.20546/ijcmas.2019.805.129: Zero-NPK unfertilized T1 control confounder (mineral NPK arm yields +57-64%)
#  - 10.1016/j.still.2007.09.010: Non-amendment no-tillage vs conventional-tillage contrast (NT vs CT)
#  - 10.1016/j.agee.2018.01.009: Newly reclaimed barren wasteland vs established farmers' managed fields
#  - 10.1016/j.scitotenv.2022.155843: Excluded integrated RSC water/management package in Table S4 (zero Table S4/S5 overlap)
#  - 10.1016/j.fcr.2026.110664: 35 cm deep plowing + 9,000 kg/ha straw vs shallow tillage no-straw control (tillage x straw confounder)
#  - 10.37855/jah.2022.v24i01.17: 50-100% NPK + MSWC + paddy straw + bio-inoculant vs 0% NPK unfertilized control (113-core confounder)
#  - 10.3329/ijarit.v16i1.92235: 50-100% NPKS + vermicompost vs 0% NPKS control (113-core confounder)
#  - 10.1080/00103624.2023.2283000: 50-75% RDN urea + 50-75% RDN FYM vs M0 (0% N) control (113-core confounder)
#  - 10.1080/03650340.2023.2192489: 50-75% RDN urea + 50-75% RDN FYM vs M0 (0% N) control (113-core confounder)
#  - 10.15666/aeer/2001_841854: CK is single application of gypsum (15 t ha-1); A/B/C add biochemical humic acid (no unamended control)
#  - 10.3329/ralf.v2i3.26166: Flooding duration (W1 vs W2) x additional S/K mineral fertilizer interaction (zero soil amendment, confounded water)
#  - Duplicate SHAs of identical trials already retained under published DOIs
EXCL_AUDIT_DOIS = {
    "10.2134/cftm2018.01.0001",
    "10.3390/agronomy13061593",
    "10.2134/cs2018.51.0604",
    "10.1007/978-3-030-72110-7",
    "10.1007/978-94-007-5684-7",
    "10.20546/ijcmas.2019.805.129",
    "10.1016/j.still.2007.09.010",
    "10.1016/j.agee.2018.01.009",
    "10.1016/j.scitotenv.2022.155843",
    "10.1016/j.fcr.2026.110664",
    "10.37855/jah.2022.v24i01.17",
    "10.3329/ijarit.v16i1.92235",
    "10.1080/00103624.2023.2283000",
    "10.1080/03650340.2023.2192489",
    "10.15666/aeer/2001_841854",
    "10.3329/ralf.v2i3.26166",
}
EXCL_DUP_SHAS = {
    "a4c7be253768ffbe8239f068f60cc223ba903d19b667a769e6dddb81fed6752c",  # dup of 10.1016/j.agwat.2004.03.003
    "0281f1ab01be3162848cff5c6a5078735e5bbd92fe9cd9c4b386e13d9ca63c70",  # dup of 10.1590/1983-21252018v31n122rc
}
PAT_NON_GYPSUM_CA_ACID = re.compile(
    r"(\bpyrite\b|\bpyrites\b|\bcacl2\b|calcium\s+chloride|\bh2so4\b|h₂so₄|sulfuric\s+acid|"
    r"sulphuric\s+acid|elemental\s+sulphur|elemental\s+sulfur)",
    re.I,
)
PAT_EXTRA_CO_AGENT = re.compile(
    r"(\bpgpr\b|fly\s*ash|\bfa\b|\bhumic\b|\bha\b\s*@|biostimulant|bio-?inoculant|geogumat|\bpsb\b|azotobacter|"
    r"\bpress\s*-?\s*mud\b|p\.\s*mud|\bspm\b|\bsubabul\b|foliar\s+spray|compost\s+tea|new\s+conditioner|sawdust(?!\s*biochar)|"
    r"rice\s+hull(?!\s*biochar)|\bbagasse\b(?!\s*biochar)|filter\s+cake(?!\s+compost))",
    re.I,
)
PAT_NEGATED_MATERIAL = re.compile(
    r"\b(?:without|no)\s+(?:[a-z]+\s+){0,2}(?:manure|fym|straw|compost|biochar|gypsum|mulch|residue|amendment)\w*",
    re.I,
)


def pct(x: float | None) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    return (math.exp(x) - 1.0) * 100.0


def build_code_definitions(shas: set[str]) -> tuple[dict[tuple[str, str], list[str]], dict[str, str]]:
    """Read exact arm-level application/design definitions and EC extract basis from fulltext.sqlite3 (ro)."""
    con = sqlite3.connect(f"file:{SQLITE_DB}?mode=ro", uri=True)
    code_defs: dict[tuple[str, str], list[str]] = defaultdict(list)
    ec_basis_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"1:5": 0, "1:2": 0, "ECe": 0})

    q_place = ",".join("?" * len(shas))
    for sha, kind, raw_s, norm_s in con.execute(
        f"SELECT sha, kind, raw, normalized FROM evidence WHERE sha IN ({q_place})", list(shas)
    ):
        nl = (norm_s or "").lower()
        if "ec" in nl or "conductivity" in nl:
            if any(k in nl for k in ["1:5", "1: 5", "ec1:5", "ec 1:5"]):
                ec_basis_counts[sha]["1:5"] += 1
            if any(k in nl for k in ["1:2", "1: 2", "ec1:2", "ec 1:2"]):
                ec_basis_counts[sha]["1:2"] += 1
            if any(k in nl for k in ["ece", "saturated paste", "saturation extract"]):
                ec_basis_counts[sha]["ECe"] += 1

        if kind not in ("application", "design"):
            continue
        try:
            j = json.loads(norm_s or "{}")
        except Exception:
            j = {}
        g = str(j.get("group") or "").strip()
        o = str(j.get("outcome") or "").strip()
        c = str(j.get("condition") or "").strip()
        v = j.get("raw_value") if j.get("raw_value") is not None else j.get("value")
        u = str(j.get("raw_unit") or j.get("unit") or "").strip()

        is_zero_dose = False
        try:
            if v is not None and float(v) == 0.0:
                is_zero_dose = True
        except Exception:
            pass

        txt = f"{g} | {o} | {v} {u} | {c}".strip()
        if g and not is_zero_dose:
            gl = g.lower()
            code_defs[(sha, gl)].append(txt)
            m_par = re.match(r"^([A-Za-z0-9_%+/\-\.]{1,18})\s*\(([^)]+)\)", g)
            if m_par:
                code_defs[(sha, m_par.group(1).strip().lower())].append(txt)
        for blob_s in [o, c, str(raw_s or "")[:400]]:
            for m_eq in re.finditer(r"\b([A-Za-z][A-Za-z0-9_\-]{1,8})\s*(?:=|:)\s*([^;,\n\)]{3,65})", blob_s):
                k_c = m_eq.group(1).strip().lower()
                if k_c not in ("ec", "ph", "esp", "sar", "sd", "se", "cv", "ns", "ck", "t0", "s0", "b0", "g0", "m0", "n0", "nm"):
                    code_defs[(sha, k_c)].append(m_eq.group(0))
            for m_rev in re.finditer(r"([A-Za-z][A-Za-z\s\-]{3,42})\s*\(([A-Za-z][A-Za-z0-9_\-]{1,8})\)", blob_s):
                k_c = m_rev.group(2).strip().lower()
                if k_c not in ("ec", "ph", "esp", "sar", "sd", "se", "cv", "ns", "ck", "t0", "s0", "b0", "g0", "m0", "n0", "nm"):
                    code_defs[(sha, k_c)].append(m_rev.group(0))
    con.close()

    ec_basis: dict[str, str] = {}
    for sha, cnts in ec_basis_counts.items():
        c15, c12, cece = cnts["1:5"], cnts["1:2"], cnts["ECe"]
        if cece > 0 and c15 == 0:
            ec_basis[sha] = "ECe"
        elif c15 > 0 and cece == 0:
            ec_basis[sha] = "EC_1_5"
        elif c12 > 0 and cece == 0 and c15 == 0:
            ec_basis[sha] = "EC_1_2"
        elif c15 > 0 and cece > 0:
            if c15 >= 3 * cece:
                ec_basis[sha] = "EC_1_5"
            elif cece >= 3 * c15:
                ec_basis[sha] = "ECe"
            else:
                ec_basis[sha] = "Mixed_ECe_1_5"
        else:
            ec_basis[sha] = "Unspecified"
    return code_defs, ec_basis


def decode_arm_text(sha: str, grp_str: str, code_defs: dict) -> str:
    g = str(grp_str or "").strip()
    if PAT_CK_PURE.match(g) or re.match(r"^(s0|ns)\s*\(", g, re.I):
        return ""
    parts = [g]
    gl = g.lower()
    if (sha, gl) in code_defs:
        parts.extend(code_defs[(sha, gl)][:4])
    else:
        for tok in re.split(r"[+×/,;&\s]+", g):
            tl = tok.strip().lower()
            if tl and (sha, tl) in code_defs:
                parts.extend(code_defs[(sha, tl)][:3])
    return " || ".join(parts)


def classify_arm_materials(txt: str, grp_raw: str, doi: str) -> set[str]:
    """Return exact set of canonical soil amendments applied in a single arm (ZERO pdf fallback)."""
    g = str(grp_raw or "").strip()
    t = str(txt or "").strip()
    if not t:
        return set()

    # Exact paper-verified arm disambiguations from manual audit
    if doi == "10.1007/s42729-025-02572-z":
        if g == "FA":
            return {"Manure"}
        if g == "DE":
            return {"Gypsum/Ca"}
    if doi == "10.1007/s42773-026-00619-7":
        if g == "SR":
            return {"Straw/Mulch"}
        if g == "BR":
            return {"Biochar"}
    if doi == "10.3390/plants13162325" and g == "SC":
        return {"NonCore_Microbial"}
    if doi == "10.18393/ejss.1390588":
        return {"NonCore_Biostimulant"}
    if doi == "10.1186/s40538-026-01039-2" and "43UP1S" in g:
        return {"NonCore_Acid_Sulfur"}
    if doi == "10.3329/saja.v11i2.85958":
        if g == "INF":
            return {"NonCore_MineralNPK"}
        if "QC" in g:
            return {"Compost/OrgFert", "MineralNPK_Conf"}
        if "CD" in g:
            return {"Manure", "MineralNPK_Conf"}
    if doi == "10.1016/j.still.2023.105907":
        if g == "B":
            return {"Biochar"}
        if g in ("B+F", "B+H"):
            return {"Biochar", "NonCore_CoAgent"}
    if doi == "10.1007/bf01420227":
        # PI/PII/PIII 50%/75% GR are iron pyrite grades, NOT gypsum; only Gy / Gypsum arms are Gypsum/Ca
        if re.match(r"^P(I|II|III)\b", g, re.I) or "pyrite" in g.lower():
            return {"NonCore_Acid_Ca"}
        if re.match(r"^(Gy\b|Gypsum\b)", g, re.I):
            return {"Gypsum/Ca"}
    if doi == "10.1038/s41598-020-65730-6":
        if "+FA" in g:
            return {"Biochar", "NonCore_CoAgent"}
        if g in ("BC1", "BC2", "BC3"):
            return {"Biochar"}
        if g == "FA":
            return {"NonCore_CoAgent"}
    if doi == "10.3390/agriculture12101681":
        if g == "SM":
            return {"Straw/Mulch"}
        if g == "BA":
            return {"Biochar"}
        if "SM+BA" in g:
            return {"Straw/Mulch", "Biochar"}
    # Verified in-workspace abbreviated arm codes from Round-2 audit:
    # 1) Long-term cattle manure (14a/17a/20a/25a vs CK) on saline-sodic maize in NE China
    if doi == "10.25165/j.ijabe.20231606.7532":
        if g in ("14a", "17a", "20a", "25a"):
            return {"Manure"}
        return set()
    # 2) Pure biochar rates (B1-B4 vs B0 under identical N0 or N225) on soda saline-alkaline paddy rice
    if doi == "10.3390/plants13162237":
        if re.search(r"\bB[1-4]\b", g):
            return {"Biochar"}
        if re.search(r"\bB0\b", g):
            return set()
    # 3) Pure filter-cake compost (Bg0FC10, Bg0FC20 vs Bg0FC0, 0 bagasse, identical 69 N + 69 P2O5) on sodic rice, Ethiopia
    if doi == "10.32861/jac.59.178.185":
        if g in ("Bg0FC10", "Bg0FC20"):
            return {"Compost/OrgFert"}
        if g == "Bg0FC0":
            return set()
        return {"NonCore_OtherOrg"}
    # 4) Phosphogypsum rates (N120 + PG 2.5/5.0/7.5 vs N120 control) on rice, Kazakhstan
    if doi == "10.18393/ejss.1944628":
        if re.search(r"\bPG\b", g):
            return {"Gypsum/Ca"}
        return set()
    # 5) Senegal Rice (ISRIZ 10): T1 & T2 include mechanized land preparation absent in manual T0
    if doi == "10.4236/jacen.2026.153017":
        return {"NonCore_MechTillage"}
    # 6) Integrated farming-system packages vs conventional farmer practice
    if doi == "10.1016/j.scitotenv.2022.155843" and any(k in g for k in ("SMPs", "GMPs", "WMIP", "WMFP", "FMPs", "herbicides")):
        return {"NonCore_IntegratedPkg"}
    # 7) Round-2 forensic non-3-cereal arm disambiguations (all outside 75-study 3-cereal LP core):
    #    - 10.3389/fpls.2026.1843141: N1/N2 are mineral N only; BN1/BN2 are acid-modified biochar + N
    if doi == "10.3389/fpls.2026.1843141":
        if g in ("BN1", "BN2"):
            return {"NonCore_AcidModifiedBiochar"}
        return set()
    #    - 10.1186/s12870-026-08900-4: separate pure biochar (5/10/15 t ha-1, 0 ppm alpha-Toco) from foliar alpha-tocopherol
    if doi == "10.1186/s12870-026-08900-4":
        gl_t = g.lower()
        has_pos_bio = bool(re.search(r"\b(?:bio|biochar)\s+(?:5|10|15)\b|\b(?:10|15)\s*t/ha\s+biochar", gl_t))
        has_pos_toco = bool(re.search(r"toco\s+(?:50|100|150)\b|(?:50|100|150)\s*ppm\s*α?-?toco", gl_t))
        out_s: set[str] = set()
        if has_pos_bio:
            out_s.add("Biochar")
        if has_pos_toco:
            out_s.add("NonCore_Biostimulant")
        return out_s
    #    - 10.33865/ijcrt.006.01.1451: SA = sulfuric acid (not gypsum); only Gypsum @100% of SGR is solo Gypsum/Ca
    if doi == "10.33865/ijcrt.006.01.1451":
        gl_s = g.lower()
        if re.search(r"\bsa\b|sulphuric|sulfuric", gl_s):
            return {"Gypsum/Ca", "NonCore_Acid_Ca"} if "gypsum" in gl_s else {"NonCore_Acid_Ca"}
        if "gypsum" in gl_s:
            return {"Gypsum/Ca"}
        return set()
    #    - 10.2989/10220119.2018.1518929: elemental Sulphur is an acidifying agent, NOT Gypsum+Manure/Compost
    if doi == "10.2989/10220119.2018.1518929":
        gl_f = g.strip().lower()
        if gl_f in ("sulphur", "sulfur"):
            return {"NonCore_Acid_Ca"}
        if gl_f == "gypsum":
            return {"Gypsum/Ca"}
        if gl_f == "compost":
            return {"Compost/OrgFert"}
        if gl_f in ("control", "ck"):
            return set()
        return {"NonCore_Other"}
    #    - 10.1016/j.indcrop.2026.124313: FGD = FGD gypsum; BC = biochar; CB = superabsorbent carbon-based material
    if doi == "10.1016/j.indcrop.2026.124313":
        gl_c = g.strip().upper().replace(" ", "")
        if gl_c == "FGD":
            return {"Gypsum/Ca"}
        if gl_c == "BC":
            return {"Biochar"}
        if gl_c == "BC+FGD":
            return {"Gypsum/Ca", "Biochar"}
        if gl_c == "CB":
            return {"NonCore_CoAgent"}
        if gl_c == "CB+FGD":
            return {"Gypsum/Ca", "NonCore_CoAgent"}
        return set()
    #    - 10.53550/eec.2022.v28i01s.076: MG (50%GR) = mined gypsum; BC = biochar; PGPR + Rhz = microbial inoculants
    if doi == "10.53550/eec.2022.v28i01s.076":
        gl_m = g.upper()
        out_m: set[str] = set()
        if "MG" in gl_m:
            out_m.add("Gypsum/Ca")
        if re.search(r"\bBC\b", gl_m):
            out_m.add("Biochar")
        if "PGPR" in gl_m or "RHZ" in gl_m:
            out_m.add("NonCore_CoAgent")
        return out_m
    #    - 10.3390/agronomy14010003: all W*S* arms combine straw deep burial with aluminum sulfate drip irrigation
    if doi == "10.3390/agronomy14010003":
        if re.match(r"^W\d+S\d+$", g.strip(), re.I):
            return {"NonCore_Acid_Ca"}
        return set()
    #    - 10.1080/00103624.2022.2118304: T6 = integrated organic fertilizer + microbial consortia (p. 5), NOT solo Manure
    if doi == "10.1080/00103624.2022.2118304" and g.strip().upper() == "T6":
        return {"Compost/OrgFert", "NonCore_CoAgent"}
    #    - 10.5244/agrfood.2026002: composted SG/FYM/PM manures vs biochar co-composts SG-B/FYM-B/PM-B (6-month composting)
    if doi == "10.5244/agrfood.2026002":
        gl_s2 = g.strip().upper()
        if gl_s2 in ("SG", "FYM", "PM"):
            return {"Compost/OrgFert"}
        if gl_s2 in ("SG-B", "FYM-B", "PM-B"):
            return {"Compost/OrgFert", "Biochar"}
        return set()
    # 8) Strip negated clauses (e.g., 'without straw mulching or cattle manure', 'no biochar') BEFORE matching PAT_MATS
    t_eff = PAT_NEGATED_MATERIAL.sub(" ", t)
    t_eff = re.sub(r"cow\s+dung\s+organic\s+fertilizer", "manure compost", t_eff, flags=re.I)

    # Factorial RH/RS/SD study (10.3329/jasbs.v43i2.46517)
    m_f = re.search(r"RH(\d+)\s*RS(\d+)\s*SD(\d+)", g)
    if m_f:
        rh, rs, sd = int(m_f.group(1)), int(m_f.group(2)), int(m_f.group(3))
        if rs > 0 and rh == 0 and sd == 0:
            return {"Straw/Mulch"}
        if rs > 0:
            return {"Straw/Mulch", "NonCore_CoAgent"}
        return {"NonCore_OtherOrg"} if (rh > 0 or sd > 0) else set()

    # Check if the arm itself is explicitly Pyrite, CaCl2, Elemental S, or H2SO4 (NOT Gypsum!)
    if PAT_NON_GYPSUM_CA_ACID.search(g):
        return {"NonCore_Acid_Ca"}

    found = set()
    for name, pat in PAT_MATS.items():
        if pat.search(t_eff):
            found.add(name)
    if "Manure" not in found and PAT_PLAIN_MANURE.search(t_eff) and not PAT_GREEN_MANURE.search(t_eff):
        found.add("Manure")
    if PAT_GREEN_MANURE.search(t_eff):
        found.add("NonCore_CoAgent")

    # Exclude Pyrite/CaCl2/H2SO4 that matched '% GR'/'% SGR' in decoded text when 'gypsum' is absent from group
    if "Gypsum/Ca" in found and PAT_NON_GYPSUM_CA_ACID.search(t_eff) and not re.search(r"\bgypsum\b|caso4|石膏", g, re.I):
        found.discard("Gypsum/Ca")
        found.add("NonCore_Acid_Ca")

    # Feedstock disambiguation (avoid tagging 'straw biochar' as Straw, or 'composted manure' as Manure)
    if "Biochar" in found and "Straw/Mulch" in found:
        t2 = re.sub(r"(rice|wheat|maize|corn|crop|cotton)?\s*straw[\s\-]*(derived|based)?\s*biochar", "", t_eff, flags=re.I)
        if not PAT_MATS["Straw/Mulch"].search(t2):
            found.discard("Straw/Mulch")
    if "Biochar" in found and "Manure" in found:
        t2 = re.sub(r"(cow|cattle|sheep|poultry|pig|animal|livestock)?\s*manure[\s\-]*(derived|based)?\s*biochar", "", t_eff, flags=re.I)
        if not PAT_MATS["Manure"].search(t2) and not PAT_PLAIN_MANURE.search(t2):
            found.discard("Manure")
    if "Compost/OrgFert" in found and "Manure" in found:
        t2 = re.sub(r"(composted\s+\w*\s*manure|\w*\s*manure\s+compost)", "", t_eff, flags=re.I)
        if not PAT_MATS["Manure"].search(t2) and not PAT_PLAIN_MANURE.search(t2):
            found.discard("Manure")

    # Flag explicit co-agents in EITHER group label g OR full decoded text t_eff (pressmud, new conditioner, PGPR, fly ash, etc.)
    if found and (PAT_EXTRA_CO_AGENT.search(g) or PAT_EXTRA_CO_AGENT.search(t_eff)):
        # Note: 'PM' in 10.3390/app13031436 is Poultry Manure! Keep Poultry Manure as Manure, not pressmud!
        if not (doi == "10.3390/app13031436" and "PM" in g and not PAT_EXTRA_CO_AGENT.search(t_eff)):
            found.add("NonCore_CoAgent")

    return found


def fit_che_three_level_reml(
    yi: np.ndarray,
    v_t: np.ndarray,
    v_c: np.ndarray,
    cluster_ids: np.ndarray,
    ctrl_ids: np.ndarray,
    warm_init: tuple[float, float] | None = None,
) -> dict:
    """Exact Correlated & Hierarchical Effects (CHE) 3-level REML + CR2 cluster-robust SE + 95% PI.

    Within each study cluster i, the covariance matrix V_i is:
      (V_i)_{jk} = tau_b^2 + I(j==k)*(v_{T,j} + v_{C,j} + tau_w^2)
                           + I(j!=k & ctrl_j==ctrl_k)*v_{C,j}
    Uses Cholesky factorization per cluster (exact O(m_i^3) for small clusters, fast in SciPy).
    Computes Bell-McCaffrey CR2 cluster-robust variance and exact Satterthwaite df.
    """
    yi = np.asarray(yi, dtype=np.float64)
    v_t = np.asarray(v_t, dtype=np.float64)
    v_c = np.asarray(v_c, dtype=np.float64)
    vi_tot = np.maximum(v_t + v_c, 1e-6)

    _, inv_idx = np.unique(cluster_ids, return_inverse=True)
    K = int(inv_idx.max()) + 1
    N = len(yi)

    # Precompute cluster slices & shared-control covariance matrices S_i (fixed sampling covariance)
    clusters = []
    for c in range(K):
        idxs = np.where(inv_idx == c)[0]
        m_i = len(idxs)
        S_i = np.diag(vi_tot[idxs])
        if m_i > 1:
            cids = ctrl_ids[idxs]
            # Exact off-diagonal shared-control sampling covariance Cov(e_j, e_k) = sqrt(v_Cj * v_Ck)
            same_ctrl = (cids[:, None] == cids[None, :]) & (~np.eye(m_i, dtype=bool))
            if np.any(same_ctrl):
                vc_i = v_c[idxs]
                cov_off = np.sqrt(np.outer(vc_i, vc_i))
                S_i = S_i + np.where(same_ctrl, cov_off, 0.0)
        clusters.append((idxs, yi[idxs], S_i))

    if K == 1:
        _, y0, S0 = clusters[0]
        m0 = len(y0)
        L = linalg.cholesky(S0 + 1e-8 * np.eye(m0), lower=True)
        ones = np.ones(m0)
        w1 = linalg.cho_solve((L, True), ones)
        wy = linalg.cho_solve((L, True), y0)
        s1 = float(ones @ w1)
        mu = float(ones @ wy) / s1
        se = math.sqrt(1.0 / s1)
        return {
            "k_studies": 1, "n_pairs": N, "mu": mu, "se_model": se, "se_cr2": se, "se_inf": se, "df_cr2": 1.0,
            "ci_lo": mu - 1.96 * se, "ci_hi": mu + 1.96 * se,
            "pi_lo": mu - 1.96 * se, "pi_hi": mu + 1.96 * se,
            "p_val": float(2 * (1 - stats.norm.cdf(abs(mu / se)))),
            "tau2_between": 0.0, "tau2_within": 0.0, "I2_total": 0.0, "I2_between": 0.0,
        }

    def neg_reml_ll(params):
        tau_b2, tau_w2 = math.exp(params[0]), math.exp(params[1])
        sum_logdet = 0.0
        sum_1W1 = 0.0
        sum_1Wy = 0.0
        sum_yWy = 0.0
        for _, y_i, S_i in clusters:
            m_i = len(y_i)
            V_i = S_i + tau_w2 * np.eye(m_i) + tau_b2 * np.ones((m_i, m_i))
            try:
                L = linalg.cholesky(V_i, lower=True)
            except linalg.LinAlgError:
                return 1e12
            sum_logdet += 2.0 * float(np.sum(np.log(np.diag(L))))
            ones = np.ones(m_i)
            W1 = linalg.cho_solve((L, True), ones)
            Wy = linalg.cho_solve((L, True), y_i)
            sum_1W1 += float(ones @ W1)
            sum_1Wy += float(ones @ Wy)
            sum_yWy += float(y_i @ Wy)
        mu_hat = sum_1Wy / sum_1W1
        quad = sum_yWy - 2.0 * mu_hat * sum_1Wy + (mu_hat ** 2) * sum_1W1
        return 0.5 * (sum_logdet + math.log(sum_1W1) + quad)

    best_res = None
    inits = [warm_init] if warm_init is not None else [(-3.0, -4.0), (-2.0, -2.0), (-6.0, -6.0)]
    for init in inits:
        res = optimize.minimize(
            neg_reml_ll, x0=np.array(init), method="L-BFGS-B", bounds=[(-16.0, 2.0), (-16.0, 2.0)]
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    tau_b2 = math.exp(float(best_res.x[0])) if best_res.x[0] > -15.5 else 0.0
    tau_w2 = math.exp(float(best_res.x[1])) if best_res.x[1] > -15.5 else 0.0

    # Final GLS mean, model SE, and exact Bell-McCaffrey CR2 cluster-robust SE + Satterthwaite df
    s_i_arr = np.zeros(K, dtype=np.float64)
    wy_i_arr = np.zeros(K, dtype=np.float64)
    for k_idx, (_, y_i, S_i) in enumerate(clusters):
        m_i = len(y_i)
        V_i = S_i + tau_w2 * np.eye(m_i) + tau_b2 * np.ones((m_i, m_i))
        L = linalg.cholesky(V_i, lower=True)
        ones = np.ones(m_i)
        W1 = linalg.cho_solve((L, True), ones)
        Wy = linalg.cho_solve((L, True), y_i)
        s_i_arr[k_idx] = float(ones @ W1)
        wy_i_arr[k_idx] = float(ones @ Wy)

    S_tot = float(np.sum(s_i_arr))
    mu = float(np.sum(wy_i_arr)) / S_tot
    se_model = math.sqrt(1.0 / S_tot)

    # CR2 cluster-robust variance for scalar intercept: Var_CR2 = (1/S_tot^2) * sum( r_i^2 / (1 - h_i) )
    h_i = s_i_arr / S_tot
    h_safe = np.minimum(h_i, 0.99)
    r_i = wy_i_arr - mu * s_i_arr
    var_cr2 = float(np.sum((r_i ** 2) / (1.0 - h_safe))) / (S_tot ** 2)
    se_cr2 = math.sqrt(max(var_cr2, 1e-12))

    # Exact Bell-McCaffrey Satterthwaite df for intercept
    w_bm = h_safe / (1.0 - h_safe)
    num_df = float(np.sum(w_bm * (1.0 - h_safe))) ** 2
    den_df = float(np.sum((w_bm ** 2) * ((1.0 - h_safe) ** 2))) + float(
        (np.sum(w_bm * h_safe)) ** 2 - np.sum((w_bm * h_safe) ** 2)
    )
    df_cr2 = max(1.0, min(float(K - 1), num_df / max(den_df, 1e-12)))

    # Use conservative max(se_model, se_cr2) for inference when K is small (prevents downward CR2 flukes at K<=3)
    se_inf = max(se_cr2, se_model) if K <= 4 else se_cr2
    t_crit = float(stats.t.ppf(0.975, df=df_cr2))
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(mu / se_inf), df=df_cr2)))

    # 95% Prediction Interval (IntHout et al. 2016 / Riley et al. 2011)
    pi_se = math.sqrt(se_inf ** 2 + tau_b2 + tau_w2)
    pi_t = float(stats.t.ppf(0.975, df=max(df_cr2 - 1.0, 1.0))) if df_cr2 > 2 else t_crit
    pi_lo = mu - pi_t * pi_se
    pi_hi = mu + pi_t * pi_se

    # Typical sampling variance & I2
    w0 = 1.0 / vi_tot
    s2_typ = (N - 1) * float(np.sum(w0)) / max(float(np.sum(w0) ** 2 - np.sum(w0 ** 2)), 1e-12)
    tot_var = tau_b2 + tau_w2 + s2_typ
    i2_tot = (tau_b2 + tau_w2) / max(tot_var, 1e-12) * 100.0
    i2_bet = tau_b2 / max(tot_var, 1e-12) * 100.0

    return {
        "k_studies": K,
        "n_pairs": N,
        "mu": mu,
        "se_model": se_model,
        "se_cr2": se_cr2,
        "se_inf": se_inf,
        "df_cr2": df_cr2,
        "ci_lo": mu - t_crit * se_inf,
        "ci_hi": mu + t_crit * se_inf,
        "pi_lo": pi_lo,
        "pi_hi": pi_hi,
        "p_val": p_val,
        "tau2_between": tau_b2,
        "tau2_within": tau_w2,
        "I2_total": i2_tot,
        "I2_between": i2_bet,
    }


def fit_cluster_bootstrap(df_sub: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float, float]:
    st = df_sub.groupby("sha")["lnRR"].mean().to_numpy(dtype=np.float64)
    k = len(st)
    m = float(np.mean(st))
    if k < 2:
        return m, float("nan"), float("nan")
    idx = rng.integers(0, k, size=(N_BOOT, k))
    bm = st[idx].mean(axis=1)
    return m, float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))


def trim_and_fill_l0(yi: np.ndarray, vi: np.ndarray) -> dict:
    n = len(yi)
    if n < 5:
        return {"k0_imputed": 0, "adj_pct": None}
    w = 1.0 / np.maximum(vi, 1e-6)
    mu = float(np.sum(w * yi) / np.sum(w))
    Q = float(np.sum(w * (yi - mu) ** 2))
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - (n - 1)) / max(C, 1e-9))

    k0 = 0
    for _ in range(15):
        w_re = 1.0 / (vi + tau2)
        order = np.argsort(yi)
        keep = order[: n - k0] if k0 > 0 else order
        mu_t = float(np.sum(w_re[keep] * yi[keep]) / np.sum(w_re[keep]))
        diff = yi - mu_t
        ranks = stats.rankdata(np.abs(diff))
        T_n = float(np.sum(ranks[diff > 0]))
        k0_new = int(round((4.0 * T_n - n * (n + 1)) / (2.0 * n - 1.0)))
        k0_new = max(0, min(k0_new, n // 3))
        if k0_new == k0:
            break
        k0 = k0_new

    if k0 == 0:
        w_re0 = 1.0 / (vi + tau2)
        mu_re0 = float(np.sum(w_re0 * yi) / np.sum(w_re0))
        return {"k0_imputed": 0, "adj_pct": round(pct(mu_re0), 2)}
    order = np.argsort(yi)
    top_idx = order[n - k0 :]
    yi_all = np.concatenate([yi, 2.0 * mu_t - yi[top_idx]])
    vi_all = np.concatenate([vi, vi[top_idx]])
    w_all = 1.0 / (vi_all + tau2)
    mu_adj = float(np.sum(w_all * yi_all) / np.sum(w_all))
    return {"k0_imputed": int(k0), "adj_pct": round(pct(mu_adj), 2)}


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    OUT_V5.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_csv(PAIRS_CSV, low_memory=False)
    soil_st = pd.read_csv(SOIL_STUDY_CSV)[["sha", "soil_typology"]]
    dur_df = pd.read_csv(DURATION_CSV)[["sha", "distinct_years_count", "application_regime"]]
    cat_df = pd.read_csv(CATALOG_CSV)[["sha", "title", "pdf_basename", "has_numeric_econ"]]
    ec_df = pd.read_csv(PAIRED_SOIL_CSV)

    # 1. Upstream cohort filtering (eliminating pot/normal-soil/saline-water leaks at the root!)
    m0 = pairs[~pairs["non_saline_flagged"].fillna(False)].copy()
    m1 = m0[m0["outcome_class"].isin(["marketable_or_grain_yield", "seed_cotton_yield", "lint_yield"])].copy()
    m2 = m1[m1["lnRR"].notna() & (m1["lnRR"].abs() <= 2.5)].copy()
    m2 = m2.merge(cat_df[["sha", "title"]], on="sha", how="left")

    n_v4_studies = int(m2["sha"].nunique())
    n_v4_pairs = len(m2)

    # Fix known mislabeled crops, countries, non-yield CV(%) metrics & pooled/exact duplicates:
    # 1) 10.3390/agriculture11030264 is sunflower after wet-season rice
    m2.loc[(m2["doi"] == "10.3390/agriculture11030264") & (m2["crop"] == "Rice"), "crop"] = "Sunflower"
    # 2) 10.52763/pjsir.biol.sci.58.3.2015.117.121 is "Wheat Residue ... on Rice Productivity"
    m2.loc[(m2["doi"] == "10.52763/pjsir.biol.sci.58.3.2015.117.121") & (m2["crop"] == "Wheat"), "crop"] = "Rice"
    # 3) 10.3390/app13031436 was conducted at University of Agriculture Faisalabad, Pakistan (harmonize with Table S4)
    m2.loc[m2["doi"] == "10.3390/app13031436", "country"] = "Pakistan"
    # 4) 10.5281/zenodo.7006078 (CSSRI Gudha): 1989/1990/1991 Kharif rice rows (mean_C >= 2.9 t/ha) were mislabeled Wheat
    m2.loc[
        (m2["doi"] == "10.5281/zenodo.7006078")
        & (m2["period"].astype(str).isin(["1989", "1990", "1991"]))
        & (m2["mean_C"] >= 2.5),
        "crop",
    ] = "Rice"
    # 5) 10.55627/agrivet.003.03.587: canonical DOI is .0587, site is SSRI Pindi Bhattian, Punjab (Pakistan), and '2020-21 rice season' rows are Rice
    m2.loc[m2["doi"] == "10.55627/agrivet.003.03.587", "country"] = "Pakistan"
    m2.loc[
        (m2["doi"] == "10.55627/agrivet.003.03.587")
        & m2["period"].fillna("").str.contains(r"rice\s+season", case=False, regex=True),
        "crop",
    ] = "Rice"
    m2.loc[m2["doi"] == "10.55627/agrivet.003.03.587", "doi"] = "10.55627/agrivet.003.03.0587"
    # 6) 10.1002/ird.377 (Ghafoor et al. 2008, Faisalabad, Pakistan): Rice 2001/2002/2003 rows were mislabeled Wheat
    m2.loc[
        (m2["doi"] == "10.1002/ird.377") & m2["period"].fillna("").astype(str).str.startswith("Rice"),
        "crop",
    ] = "Rice"
    m2.loc[m2["doi"] == "10.1002/ird.377", "country"] = "Pakistan"
    # 7) 10.17582/journal.pjar/2020/33.4.720.728 (Ahmed et al. 2020, SSRI Pindi Bhattian): site is Pakistan
    m2.loc[m2["doi"] == "10.17582/journal.pjar/2020/33.4.720.728", "country"] = "Pakistan"
    # 8) 10.12692/ijb/11.2.1-10 (Qadir et al. 2017, SSRI Pindi Bhattian): site is Pakistan
    m2.loc[m2["doi"] == "10.12692/ijb/11.2.1-10", "country"] = "Pakistan"
    # 9) 10.3390/w14203204: drop mislabeled winter barley & duplicate summer-maize table rows cleanly
    mask_w1420_barley = (m2["doi"] == "10.3390/w14203204") & m2["period"].fillna("").str.contains("barley", case=False)
    mask_w1420_dup = (m2["doi"] == "10.3390/w14203204") & (m2["period"].fillna("") == "2015 summer maize")
    # 10) Crop-vs-period fixes: 10.1007/bf01420227 'rice season' & SAE4154 (6a45168acd) 'Rice 1996-1998' were mislabeled Wheat
    m2.loc[
        (m2["doi"] == "10.1007/bf01420227") & m2["period"].fillna("").str.contains("rice season", case=False),
        "crop",
    ] = "Rice"
    m2.loc[
        (m2["sha"] == "6a45168acd1c7164985d7763b82362db621f9636128342018497aa3cbdfc7d68")
        & m2["period"].fillna("").astype(str).str.startswith("Rice"),
        "crop",
    ] = "Rice"
    # 11) Country normalization for mislabeled 3-cereal studies ('Other/Unclear' or regional placeholders -> exact country)
    country_fixes = {
        "10.18393/ejss.1944628": "Kazakhstan",
        "10.32861/jac.59.178.185": "Ethiopia",
        "10.1016/j.fcr.2026.110664": "China",
        "10.1016/j.still.2023.105907": "China",
        "10.3390/agriculture12101681": "China",
        "10.20546/ijcmas.2017.609.136": "India",
        "10.59797/ija.v58i2.4180": "India",
    }
    for _d_fix, _c_fix in country_fixes.items():
        m2.loc[m2["doi"] == _d_fix, "country"] = _c_fix
    # 12) Arm-level eligibility filters:
    #     - 10.3390/agriculture12101681: exclude I0 (0.47 dS m-1) freshwater irrigation level (keep saline I1=3.25 & I2=6.75 dS m-1)
    #     - 10.56093/ijas.v96i5.175436: exclude I1G3 drip + gypsum vs flood control confounder
    #     - 10.3329/bjnag.v37i1.69928: drop duplicate second extraction block ('C0: Control (no FYM)' / 'T0: Control (no plough)')
    mask_fresh_i0 = (m2["doi"] == "10.3390/agriculture12101681") & m2["condition"].fillna("").str.contains(r"\bI0\b|0\.47", case=False, regex=True)
    mask_drip_conf = (m2["doi"] == "10.56093/ijas.v96i5.175436") & (m2["treatment_group"].fillna("") == "I1G3")
    mask_bjnag_dup = (m2["doi"] == "10.3329/bjnag.v37i1.69928") & m2["control_group"].fillna("").isin(["C0: Control (no FYM)", "T0: Control (no plough)"])
    mask_arm_drop = mask_w1420_barley | mask_w1420_dup | mask_fresh_i0 | mask_drip_conf | mask_bjnag_dup
    if mask_arm_drop.any():
        m2 = m2[~mask_arm_drop].copy()

    # 7) Replace regression-derived optimum N-rate artifact in 10.3390/plants13243475 (Section 2.8, p. 11)
    #    with its verbatim text-reported measured 2-yr rice grain yield at equal optimal N (270 kg N ha-1:
    #    S = 8.01 t ha-1 vs S0 = 7.52 t ha-1, n = 3 replicates; Section 4.2, p. 19), then enforce strict
    #    exclusion of any non-yield CV(%) or fertilizer-rate / regression-parameter rows.
    mask_p3475 = (
        (m2["doi"] == "10.3390/plants13243475")
        & m2["outcome_raw"].fillna("").str.contains(r"optimum\s+n\s+fertilizer", case=False, regex=True)
    )
    if mask_p3475.any():
        p3475_idx = m2.index[mask_p3475]
        keep_idx = p3475_idx[0]
        m2.loc[keep_idx, "outcome_raw"] = "Rice grain yield at 270 kg N ha-1 (Section 2.8 text)"
        m2.loc[keep_idx, "period"] = "2020-2021"
        m2.loc[keep_idx, "years_detected"] = "2020;2021"
        m2.loc[keep_idx, "condition"] = "270 kg N ha-1 equal optimal N (2-yr mean, Section 2.8)"
        m2.loc[keep_idx, "mean_T"] = 8.01
        m2.loc[keep_idx, "mean_C"] = 7.52
        m2.loc[keep_idx, "abs_diff_t_ha"] = round(8.01 - 7.52, 4)
        m2.loc[keep_idx, "pct_change"] = round((8.01 / 7.52 - 1.0) * 100.0, 4)
        m2.loc[keep_idx, "lnRR"] = round(float(np.log(8.01 / 7.52)), 6)
        m2.loc[keep_idx, "sd_T"] = np.nan
        m2.loc[keep_idx, "sd_C"] = np.nan
        m2.loc[keep_idx, "var_lnRR"] = np.nan
        m2.loc[keep_idx, "variance_weighted_eligible"] = False
        m2.loc[keep_idx, "n_T"] = 3.0
        m2.loc[keep_idx, "n_C"] = 3.0
        m2.loc[keep_idx, "source_kind_T"] = "text"
        m2.loc[keep_idx, "source_kind_C"] = "text"
        m2.loc[keep_idx, "any_figure_digitized"] = False
        m2.loc[keep_idx, "page_T"] = 11
        m2.loc[keep_idx, "page_C"] = 11
        if len(p3475_idx) > 1:
            m2 = m2.drop(index=p3475_idx[1:]).copy()

    # 7b) Fix verified 1000x author-axis unit typos (t ha-1 misprinted as kg ha-1, so upstream
    #     unit converter divided by 1000 into ~0.011-0.021 t ha-1):
    #     - 10.3389/fpls.2025.1503943 (Yang et al., 2025, Fig. 8b maize grain yield 11.2-14.8 t ha-1,
    #       confirmed by Fig. 8c-d ET ~395 mm & WUE = 32-42 kg ha-1 mm-1)
    #     - 10.1016/j.agwat.2026.110192 (p. 6 maize grain yield 14.50-20.47 t ha-1 misprinted as kg ha-1)
    mask_1000x = (
        m2["doi"].isin(["10.3389/fpls.2025.1503943", "10.1016/j.agwat.2026.110192"])
        & (pd.to_numeric(m2["mean_C"], errors="coerce") < 0.1)
    )
    if mask_1000x.any():
        m2.loc[mask_1000x, "mean_T"] = (pd.to_numeric(m2.loc[mask_1000x, "mean_T"], errors="coerce") * 1000.0).round(4)
        m2.loc[mask_1000x, "mean_C"] = (pd.to_numeric(m2.loc[mask_1000x, "mean_C"], errors="coerce") * 1000.0).round(4)
        m2.loc[mask_1000x, "abs_diff_t_ha"] = (m2.loc[mask_1000x, "mean_T"] - m2.loc[mask_1000x, "mean_C"]).round(4)
        for sd_col in ("sd_T", "sd_C"):
            sd_ok = mask_1000x & pd.to_numeric(m2[sd_col], errors="coerce").notna()
            if sd_ok.any():
                m2.loc[sd_ok, sd_col] = (pd.to_numeric(m2.loc[sd_ok, sd_col], errors="coerce") * 1000.0).round(4)

    # 7c) Standardize punctuation-variant t/ha and kg/ha units missed by raw parser
    mask_t_var = m2["unit_mode"].fillna("").isin(["raw_same_unit:t. ha-1", "raw_same_unit:t∙ha–1"])
    if mask_t_var.any():
        m2.loc[mask_t_var, "unit_mode"] = "standardized_t_ha"
        m2.loc[mask_t_var, "abs_diff_t_ha"] = (
            pd.to_numeric(m2.loc[mask_t_var, "mean_T"], errors="coerce")
            - pd.to_numeric(m2.loc[mask_t_var, "mean_C"], errors="coerce")
        ).round(4)

    mask_kg_var = m2["unit_mode"].fillna("").eq("raw_same_unit:kg.ha-1")
    if mask_kg_var.any():
        m2.loc[mask_kg_var, "mean_T"] = (pd.to_numeric(m2.loc[mask_kg_var, "mean_T"], errors="coerce") / 1000.0).round(4)
        m2.loc[mask_kg_var, "mean_C"] = (pd.to_numeric(m2.loc[mask_kg_var, "mean_C"], errors="coerce") / 1000.0).round(4)
        m2.loc[mask_kg_var, "abs_diff_t_ha"] = (m2.loc[mask_kg_var, "mean_T"] - m2.loc[mask_kg_var, "mean_C"]).round(4)
        m2.loc[mask_kg_var, "unit_mode"] = "standardized_t_ha"

    # 7d) Exclude non-yield parameters, ANOVA CD/SE statistics, inverted penalty metrics,
    #     range min/max duplicates, non-grain stalk/protein/ash, and cereal root biomass
    mask_cv_metric = (
        m2["unit_mode"].fillna("").eq("raw_same_unit:%")
        | m2["outcome_raw"].fillna("").str.contains(
            r"coefficient\s+of\s+variation|\bcv\b|optimum\s+n\s+fertilizer|fertilizer\s+application\s+rate|"
            r"fitted\s+groundwater\s+depth|critical\s+difference|\bcd\b\s+at\s+\d+%|se\(m\)|"
            r"estimated\s+yield\s+penalty|\bstalk\s+yield\b|crude\s+protein\s+yield|\bash\s+yield\b|"
            r"(?:minimum|maximum)\s+of\s+reported\s+range",
            case=False,
            regex=True,
        )
        | (
            m2["crop"].isin(["Wheat", "Rice", "Maize", "Barley", "Sorghum", "Millet"])
            & m2["outcome_raw"].fillna("").str.contains(r"\broot\s+yield\b", case=False, regex=True)
        )
    )
    if mask_cv_metric.any():
        m2 = m2[~mask_cv_metric].copy()

    # 8) Purge exact duplicates AND redundant multi-year/varietal pooled rows where constituent rows exist
    n_pre_dedup = len(m2)
    m2["_t_key"] = m2["treatment_group"].fillna("").astype(str).str.lower().str.replace(r"[\s\-–]+", "", regex=True)
    m2["_c_key"] = m2["control_group"].fillna("").astype(str).str.lower().str.replace(r"[\s\-–]+", "", regex=True)
    m2["_mT_r"] = pd.to_numeric(m2["mean_T"], errors="coerce").round(3)
    m2["_mC_r"] = pd.to_numeric(m2["mean_C"], errors="coerce").round(3)
    m2 = m2[~m2.duplicated(subset=["sha", "crop", "_t_key", "_c_key", "_mT_r", "_mC_r"], keep="first")].copy()
    per_str = m2["period"].fillna("").astype(str).str.strip()
    cond_str = m2["condition"].fillna("").astype(str).str.strip()
    is_pooled_kw = per_str.str.contains(r"\b(?:pooled|mean|average|combined|overall|across)\b", case=False, regex=True)
    is_pooled_cond = cond_str.str.contains(r"\bpooled\s+over\b|\bpooled\s+across\b", case=False, regex=True)
    is_year_span = per_str.str.fullmatch(r"\d{4}\s*[-–]\s*\d{4}")
    has_single_year_in_study = (per_str.str.fullmatch(r"\d{4}")).groupby([m2["sha"], m2["crop"]]).transform("any")
    is_pooled_per = is_pooled_kw | is_pooled_cond | (is_year_span & has_single_year_in_study)
    m2["_has_indiv"] = (~is_pooled_per).groupby([m2["sha"], m2["crop"], m2["_t_key"]]).transform("any")
    m2 = m2[~(is_pooled_per & m2["_has_indiv"])].copy()
    m2 = m2.drop(columns=["_t_key", "_c_key", "_mT_r", "_mC_r", "_has_indiv"])
    n_dup_dropped = n_pre_dedup - len(m2)
    blob_arm = (
        m2["trial"].fillna("") + " " + m2["condition"].fillna("") + " "
        + m2["treatment_group"].fillna("") + " " + m2["control_group"].fillna("")
    )
    mask_pot_norm = blob_arm.str.contains(PAT_EXCL_ARM)

    # Load exact arm definitions & EC basis from fulltext.sqlite3 (read-only)
    all_shas = set(m2["sha"].unique()) | set(ec_df["sha"].unique())
    print(f"1. Decoding exact arm definitions from fulltext.sqlite3 across {len(all_shas)} studies (purged {n_dup_dropped} exact/pooled duplicates)...", flush=True)
    code_defs, ec_basis = build_code_definitions(all_shas)

    # Classify every arm strictly WITHOUT any pdf_mats fallback, splitting Gypsum+Manure/Compost vs Gypsum+Straw cleanly!
    v5_pathways = []
    v5_coapp_sub = []
    v5_decoded = []
    for _, r in m2.iterrows():
        t_txt = decode_arm_text(r["sha"], r["treatment_group"], code_defs)
        c_txt = decode_arm_text(r["sha"], r["control_group"], code_defs)
        t_set = classify_arm_materials(t_txt, r["treatment_group"], str(r["doi"]))
        c_set = classify_arm_materials(c_txt, r["control_group"], str(r["doi"]))
        net = t_set - c_set
        core = net & {"Gypsum/Ca", "Straw/Mulch", "Compost/OrgFert", "Manure", "Biochar"}
        has_noncore = any(x.startswith("NonCore_") or x == "MineralNPK_Conf" for x in net)
        co_sub = ""

        if not net:
            pw = "Non_Core_or_Other"
        elif len(net) == 1 and len(core) == 1:
            pw = next(iter(core))
        elif ("Gypsum/Ca" in core) and len(core) >= 2 and not has_noncore:
            has_man = "Manure" in core
            has_cmp = "Compost/OrgFert" in core
            has_str = "Straw/Mulch" in core
            has_bio = "Biochar" in core
            if has_man or has_cmp:
                pw = "Gypsum+Manure/Compost"
                if has_man and has_cmp:
                    co_sub = "Gypsum+Manure&Compost"
                elif has_man:
                    co_sub = "Gypsum+Manure"
                else:
                    co_sub = "Gypsum+Compost"
            elif has_str:
                pw = "Gypsum+Straw"
                co_sub = "Gypsum+Straw"
            elif has_bio:
                pw = "Gypsum+Biochar"
                co_sub = "Gypsum+Biochar"
            else:
                pw = "Other_Amendment_or_Mix"
        elif len(core) >= 2 and ("Gypsum/Ca" not in core) and not has_noncore:
            pw = "Organic_Combo"
        else:
            pw = "Other_Amendment_or_Mix"
        v5_pathways.append(pw)
        v5_coapp_sub.append(co_sub)
        v5_decoded.append(t_txt[:140])

    m2["v5_pathway"] = v5_pathways
    m2["CoApp_Subtype"] = v5_coapp_sub
    m2["v5_decoded_arm"] = v5_decoded

    # Exclude pot/normal-soil leaks, pure saline-irrigation / AquaCrop simulations, non-sodic/acid-soil leaks, duplicate SHAs,
    # and Round-2 arm-level audit exclusions (all outside the 75-study 3-cereal LP core):
    #   - 10.3389/fpls.2026.1843141: mineral-N-only (N1/N2 vs CK) & N-confounded (BN1/BN2 vs CK) arms (keep matched BN1 vs N1, BN2 vs N2)
    #   - 10.1186/s12870-026-08900-4: duplicate text-summary rows ('SI and SII trial' / 'reported jointly') duplicating Table 9 factorial cells
    #   - 10.33865/ijcrt.006.01.1451: duplicate '50% sulphuric acid + 50% gypsum' row duplicating 'SA 50% + 50% gypsum'
    #   - 10.3390/agronomy14010003: W3S4 printed 10x decimal-typo rows (6.05 / 6.45 vs ~60.5 / 64.5 t ha-1, ANOVA letter group Ba/Bab)
    #   - 10.37229/fsa.fjb.2022.08.6: Poultry manure vs Botanical compost (no unamended control)
    #   - 10.1016/j.agwat.2016.04.025: cross-season/irrigation cherry-picked row ('FS x I100% x FYM' vs 'SS x WM')
    #   - 10.5244/agrfood.2026002: non-saline low-EC soil stratum (EC = 0.25 dS m-1)
    #   - 10.3844/ojbsci.2024.41.47: individual replicate I/II/III rows duplicating the treatment average row
    mask_r2_arm_audit = (
        ((m2["doi"] == "10.3389/fpls.2026.1843141") & (m2["control_group"].fillna("") == "CK"))
        | (
            (m2["doi"] == "10.1186/s12870-026-08900-4")
            & (
                m2["period"].fillna("").str.contains(r"SI and SII trial|not stated on p13", case=False, regex=True)
                | m2["treatment_group"].fillna("").str.contains(r"reported jointly", case=False, regex=True)
            )
        )
        | (
            (m2["doi"] == "10.33865/ijcrt.006.01.1451")
            & m2["treatment_group"].fillna("").str.contains(r"50%\s+sulphuric\s+acid", case=False, regex=True)
        )
        | (
            (m2["doi"] == "10.3390/agronomy14010003")
            & (m2["treatment_group"].fillna("") == "W3S4")
            & (pd.to_numeric(m2["mean_T"], errors="coerce") < 10.0)
        )
        | (
            (m2["doi"] == "10.37229/fsa.fjb.2022.08.6")
            & (m2["control_group"].fillna("") == "Botanical compost")
        )
        | (
            (m2["doi"] == "10.1016/j.agwat.2016.04.025")
            & (
                (m2["control_group"].fillna("") == "SS × WM")
                | m2["outcome_raw"].fillna("").str.contains(r"highlighted highest", case=False, regex=True)
            )
        )
        | (
            (m2["doi"] == "10.5244/agrfood.2026002")
            & m2["condition"].fillna("").str.contains(r"low\s+ec\s+soil", case=False, regex=True)
        )
        | (
            (m2["doi"] == "10.3844/ojbsci.2024.41.47")
            & m2["outcome_raw"].fillna("").str.contains(r"replicate\s+(?:I|II|III)\b", case=False, regex=True)
        )
    )
    mask_sal_water = m2["title"].fillna("").str.contains(PAT_SAL_WATER_STRESS) & (m2["v5_pathway"] == "Non_Core_or_Other")
    mask_audit_excl = (
        m2["doi"].fillna("").str.lower().str.strip().isin(EXCL_AUDIT_DOIS)
        | m2["sha"].isin(EXCL_DUP_SHAS)
        | mask_r2_arm_audit
    )
    n_pot_dropped = int(mask_pot_norm.sum())
    n_salw_dropped = int(mask_sal_water.sum())
    n_audit_dropped = int(mask_audit_excl.sum())

    m_clean = m2[(~mask_pot_norm) & (~mask_sal_water) & (~mask_audit_excl)].copy()
    m_clean = m_clean.merge(soil_st, on="sha", how="left").merge(dur_df, on="sha", how="left")
    m_clean["soil_typology"] = m_clean["soil_typology"].fillna("Unspecified")
    # Verified GR-trial typology fix: 10.3390/app13031436 applied % soil gypsum requirement on Saline-Sodic soil
    m_clean.loc[m_clean["doi"] == "10.3390/app13031436", "soil_typology"] = "Saline-Sodic"
    m_clean["soil_broad"] = np.where(
        m_clean["soil_typology"].isin(["Sodic", "Saline-Sodic"]), "Sodic/Saline-Sodic", m_clean["soil_typology"]
    )

    # Append strictly audited supplemental open-field salt-affected 3-cereal studies (DOI-verified, zero overlap)
    supp_y_fp = OUT_V5 / "Supplemental_Verified_Field_Pairs_v5.csv"
    supp_p_fp = OUT_V5 / "Supplemental_Paired_Soil_Yield_v5.csv"
    n_supp_studies = 0
    if supp_y_fp.exists():
        supp_y = pd.read_csv(supp_y_fp)
        supp_y_keep = supp_y.drop(columns=[c for c in ["ec_extract_basis"] if c in supp_y.columns]).copy()
        # Populate CoApp_Subtype uniformly for supplemental co-application rows
        def _supp_coapp_sub(row):
            pw_s = str(row.get("v5_pathway", ""))
            if pw_s == "Gypsum+Straw":
                return "Gypsum+Straw"
            if pw_s == "Gypsum+Manure/Compost":
                t_s = (str(row.get("treatment_group", "")) + " " + str(row.get("v5_decoded_arm", ""))).lower()
                if any(k in t_s for k in ("compost", "vermicompost", "filter cake")):
                    return "Gypsum+Compost"
                return "Gypsum+Manure"
            return ""
        supp_y_keep["CoApp_Subtype"] = supp_y_keep.apply(_supp_coapp_sub, axis=1)
        n_supp_studies = int(supp_y_keep["sha"].nunique())
        m_clean = pd.concat([m_clean, supp_y_keep], ignore_index=True)

    # 2. Harmonize EC_1:5 -> EC_e in Global_v5_Paired_Soil_Yield.csv (Slavich & Petterson 1993: 7.5x for 1:5, 2.2x for 1:2)
    ec_v5 = ec_df[ec_df["sha"].isin(set(m_clean["sha"].unique()))].copy()
    # Drop unit-corrupted extreme EC readings (e.g., uS/cm or mS/m entered as 115.6 or 180.0 dS/m)
    ec_v5 = ec_v5[(ec_v5["ec_C"] > 0) & (ec_v5["ec_C"] <= 100.0) & (ec_v5["ec_T"] > 0) & (ec_v5["ec_T"] <= 120.0)].copy()

    # Purge exact duplicate & redundant stacked multi-year pooled rows identically to m_clean (lines 660-673)
    ec_v5["_t_key"] = ec_v5["treatment_group"].fillna("").astype(str).str.lower().str.replace(r"[\s\-–]+", "", regex=True)
    ec_v5["_c_key"] = ec_v5["control_group"].fillna("").astype(str).str.lower().str.replace(r"[\s\-–]+", "", regex=True)
    ec_v5["_ecT_r"] = pd.to_numeric(ec_v5["ec_T"], errors="coerce").round(3)
    ec_v5["_ecC_r"] = pd.to_numeric(ec_v5["ec_C"], errors="coerce").round(3)
    ec_v5["_yln_r"] = pd.to_numeric(ec_v5["yield_lnRR"], errors="coerce").round(4)
    ec_v5 = ec_v5[~ec_v5.duplicated(subset=["sha", "crop", "_t_key", "_c_key", "_ecT_r", "_ecC_r", "_yln_r"], keep="first")].copy()
    ec_per = ec_v5["period"].fillna("").astype(str).str.strip()
    ec_is_pooled_kw = ec_per.str.contains(r"\b(?:pooled|mean|average|combined|overall|across)\b", case=False, regex=True)
    ec_is_year_span = ec_per.str.fullmatch(r"\d{4}\s*[-–]\s*\d{4}")
    ec_has_single_yr = (ec_per.str.fullmatch(r"\d{4}")).groupby([ec_v5["sha"], ec_v5["crop"]]).transform("any")
    ec_is_pooled = ec_is_pooled_kw | (ec_is_year_span & ec_has_single_yr)
    ec_v5["_has_indiv"] = (~ec_is_pooled).groupby([ec_v5["sha"], ec_v5["crop"], ec_v5["_t_key"]]).transform("any")
    ec_v5 = ec_v5[~(ec_is_pooled & ec_v5["_has_indiv"])].copy()
    ec_v5 = ec_v5.drop(columns=["_t_key", "_c_key", "_ecT_r", "_ecC_r", "_yln_r", "_has_indiv"])

    ec_v5["ec_extract_basis"] = ec_v5["sha"].map(lambda s: ec_basis.get(s, "Unspecified"))
    # Resolve residual Mixed_ECe_1_5 when study-median raw EC_C < 3.8 dS/m (below saline threshold -> 1:5 dilute extract)
    med_ec_by_sha = ec_v5.groupby("sha")["ec_C"].median()
    mask_mix_low = (ec_v5["ec_extract_basis"] == "Mixed_ECe_1_5") & (ec_v5["sha"].map(med_ec_by_sha) < 3.8)
    ec_v5.loc[mask_mix_low, "ec_extract_basis"] = "EC_1_5"

    # Map clean v5 dominant pathway per sha from m_clean, preferring Core-6 pathways over Non_Core_or_Other
    def _study_pref_pw(s: pd.Series) -> str:
        vc_core = s[s.isin(CORE_6_PATHWAYS)].value_counts()
        if not vc_core.empty:
            return str(vc_core.index[0])
        return str(s.value_counts().index[0])

    sha_dom_pw = m_clean.groupby("sha")["v5_pathway"].agg(_study_pref_pw)
    # Match exact decoded arm pathway (sha, normalized treatment_group) first so non-straw mulches
    # (e.g., plastic/polythene/jute/water-hyacinth arms within multi-mulch trials) stay Non_Core_or_Other
    arm_pw_map = (
        m_clean.assign(_tn=m_clean["treatment_group"].fillna("").astype(str).str.lower().str.strip())
        .groupby(["sha", "_tn"])["v5_pathway"]
        .agg(lambda s: str(s.value_counts().index[0]))
        .to_dict()
    )
    ec_tn = ec_v5["treatment_group"].fillna("").astype(str).str.lower().str.strip()
    ec_v5["v5_pathway"] = [
        arm_pw_map.get((s, t), sha_dom_pw.get(s, "Non_Core_or_Other"))
        for s, t in zip(ec_v5["sha"], ec_tn)
    ]
    mask_plastic_ec = ec_tn.str.contains(
        r"plastic|polythene|polyethylene|jute\s+bag|water\s+hyacinth|film\s+mulch",
        case=False,
        regex=True,
    )
    ec_v5.loc[mask_plastic_ec, "v5_pathway"] = "Non_Core_or_Other"
    ec_v5["ec_C_equiv_dSm"] = np.where(
        ec_v5["ec_extract_basis"] == "EC_1_5", ec_v5["ec_C"] * 7.5,
        np.where(ec_v5["ec_extract_basis"] == "EC_1_2", ec_v5["ec_C"] * 2.2, ec_v5["ec_C"])
    )
    ec_v5["ec_T_equiv_dSm"] = np.where(
        ec_v5["ec_extract_basis"] == "EC_1_5", ec_v5["ec_T"] * 7.5,
        np.where(ec_v5["ec_extract_basis"] == "EC_1_2", ec_v5["ec_T"] * 2.2, ec_v5["ec_T"])
    )
    if supp_p_fp.exists():
        supp_p = pd.read_csv(supp_p_fp)
        supp_p["v5_pathway"] = np.where(
            supp_p["v5_pathway"].isin(CORE_6_PATHWAYS), supp_p["v5_pathway"], supp_p["sha"].map(sha_dom_pw)
        )
        ec_v5 = pd.concat([ec_v5, supp_p], ignore_index=True)
    ec_v5.to_csv(TABLES / "Global_v5_Paired_Soil_Yield.csv", index=False, encoding="utf-8-sig")

    ec_study = ec_v5.dropna(subset=["ec_C_equiv_dSm"]).groupby("sha", as_index=False).agg(
        baseline_ec_C_equiv=("ec_C_equiv_dSm", "median"),
        baseline_ec_C_raw=("ec_C", "median"),
        ec_extract_basis=("ec_extract_basis", "first"),
    )
    m_clean = m_clean.merge(ec_study, on="sha", how="left")

    # 3. Compute exact v_T and v_C sampling variances (observed SD or empirical crop-CV imputed)
    obs_cv_T = (m_clean["sd_T"] / m_clean["mean_T"]).where((m_clean["sd_T"] > 0) & (m_clean["mean_T"] > 0))
    obs_cv_C = (m_clean["sd_C"] / m_clean["mean_C"]).where((m_clean["sd_C"] > 0) & (m_clean["mean_C"] > 0))
    cv_all = pd.concat([obs_cv_T, obs_cv_C]).dropna()
    cv_all = cv_all[(cv_all > 0.005) & (cv_all < 1.5)]
    global_med_cv = float(cv_all.median())

    crop_cv = {}
    for cr, grp in m_clean.groupby("crop"):
        c_vals = pd.concat([(grp["sd_T"] / grp["mean_T"]), (grp["sd_C"] / grp["mean_C"])]).dropna()
        c_vals = c_vals[(c_vals > 0.005) & (c_vals < 1.5)]
        crop_cv[cr] = float(c_vals.median()) if len(c_vals) >= 10 else global_med_cv

    v_t_list, v_c_list, n_eff_list = [], [], []
    for _, row in m_clean.iterrows():
        nT = float(row["n_T"]) if pd.notna(row["n_T"]) and row["n_T"] >= 2 else None
        nC = float(row["n_C"]) if pd.notna(row["n_C"]) and row["n_C"] >= 2 else None
        if bool(row["variance_weighted_eligible"]) and pd.notna(row["var_lnRR"]) and row["var_lnRR"] > 0:
            vt = float((row["sd_T"] ** 2) / (nT * (row["mean_T"] ** 2))) if (nT and row["mean_T"] > 0) else float(row["var_lnRR"]) * 0.5
            vc = float((row["sd_C"] ** 2) / (nC * (row["mean_C"] ** 2))) if (nC and row["mean_C"] > 0) else float(row["var_lnRR"]) * 0.5
            neff = (nT * nC) / (nT + nC) if (nT and nC) else 1.5
        else:
            cv = crop_cv.get(row["crop"], global_med_cv)
            if nT is not None and nC is not None:
                vt = (cv ** 2) / nT
                vc = (cv ** 2) / nC
                neff = (nT * nC) / (nT + nC)
            else:
                vt = 1.5 * (cv ** 2) / 3.0
                vc = 1.5 * (cv ** 2) / 3.0
                neff = 1.0  # conservative effective n when n unreported
        v_t_list.append(max(vt, 5e-5))
        v_c_list.append(max(vc, 5e-5))
        n_eff_list.append(neff)

    m_clean["v_T"] = v_t_list
    m_clean["v_C"] = v_c_list
    m_clean["vi_reml"] = m_clean["v_T"] + m_clean["v_C"]
    m_clean["n_eff"] = n_eff_list
    m_clean["ctrl_block_id"] = m_clean["sha"].astype(str) + "__" + m_clean["shared_control_id"].fillna(m_clean["control_group"]).astype(str)

    # Explicit organic feedstock classification for co-application & organic arms (separating livestock manure,
    # manure-derived compost, plant/agro-industrial compost, and MSW compost)
    COAPP_ORGANIC_SOURCE_MAP = {
        "10.5281/zenodo.7006078": "livestock_manure",
        "10.1080/00380768.2012.762634": "livestock_manure",
        "10.1002/ird.377": "livestock_manure",
        "10.20546/ijcmas.2018.709.070": "livestock_manure",
        "10.12692/ijb/11.2.1-10": "livestock_manure",
        "10.3390/app13031436": "livestock_manure",
        "10.1002/agj2.20249": "livestock_manure",
        "10.1071/ea00114": "livestock_manure",
        "10.11674/zwyf.2024201": "manure_compost",
        "10.3389/fenvs.2024.1434147": "manure_compost",
        "10.17582/journal.pjar/2020/33.4.720.728": "plant_agroindustrial_compost",
        "10.1002/jpln.70113": "plant_agroindustrial_compost",
        "10.1038/s41598-023-37823-5": "msw_compost",
    }
    def _classify_org_source(row) -> str:
        pw_s = str(row.get("v5_pathway", ""))
        d_s = str(row.get("doi", "")).strip()
        if pw_s == "Gypsum+Manure/Compost":
            return COAPP_ORGANIC_SOURCE_MAP.get(d_s, "other_organic")
        if pw_s == "Manure":
            return "livestock_manure"
        if pw_s == "Compost/OrgFert":
            txt = (str(row.get("treatment_group", "")) + " " + str(row.get("v5_decoded_arm", ""))).lower()
            if "msw" in txt or "municipal" in txt:
                return "msw_compost"
            if "hyacinth" in txt or "filter cake" in txt:
                return "plant_agroindustrial_compost"
            return "manure_compost"
        return ""
    m_clean["organic_source_class"] = m_clean.apply(_classify_org_source, axis=1)

    # Save clean audited arm-level pairs CSV!
    m_clean.to_csv(TABLES / "Global_v5_Clean_Arm_Pairs.csv", index=False, encoding="utf-8-sig")

    # Core amendment cohort = strictly the 6 core pathways + Gypsum+Straw + Gypsum+Biochar + Organic_Combo
    m_core = m_clean[m_clean["v5_pathway"].isin(CORE_REPORTED_PATHWAYS)].copy()
    m_core3 = m_core[m_core["crop"].isin(["Wheat", "Rice", "Maize"])].copy()
    print(f"2. Clean field cohort: {m_clean['sha'].nunique()} studies ({len(m_clean)} pairs; dropped {n_dup_dropped} dup + {n_pot_dropped} pot/normal + {n_salw_dropped} saline-water + {n_audit_dropped} audit pairs)", flush=True)
    print(f"   Verified core-amendment cohort (strict arm-level, 0% PDF fallback): {m_core['sha'].nunique()} studies ({len(m_core)} pairs); 3-cereal core: {m_core3['sha'].nunique()} studies ({len(m_core3)} pairs)", flush=True)

    # 4. Run CHE-3-Level REML + CR2 + 95% PI across all strata (closed pair sums across m_core and m_core3!)
    rng = np.random.default_rng(SEED)
    strata_defs = [
        ("Overall", "All_clean_field_crops", m_clean),
        ("Overall", "Verified_core_amendments_all_crops", m_core),
        ("Overall", "Verified_core_amendments_3cereals", m_core3),
        ("Crop", "Wheat", m_core3[m_core3["crop"] == "Wheat"]),
        ("Crop", "Rice", m_core3[m_core3["crop"] == "Rice"]),
        ("Crop", "Maize", m_core3[m_core3["crop"] == "Maize"]),
        ("Soil_Typology", "Saline", m_core[m_core["soil_typology"] == "Saline"]),
        ("Soil_Typology", "Sodic", m_core[m_core["soil_typology"] == "Sodic"]),
        ("Soil_Typology", "Saline-Sodic", m_core[m_core["soil_typology"] == "Saline-Sodic"]),
    ]
    for pw in CORE_REPORTED_PATHWAYS:
        sub_all = m_core[m_core["v5_pathway"] == pw]
        if not sub_all.empty:
            strata_defs.append(("Material_AllCrops", pw, sub_all))
    for pw in CORE_REPORTED_PATHWAYS:
        sub_3c = m_core3[m_core3["v5_pathway"] == pw]
        if (pw in CORE_6_PATHWAYS) or (pw == "Gypsum+Straw") or (not sub_3c.empty):
            strata_defs.append(("Material_3Cereals", pw, sub_3c))
    for stype in ["Saline", "Sodic", "Saline-Sodic"]:
        for pw in CORE_6_PATHWAYS + ["Gypsum+Straw"]:
            sub = m_core[(m_core["soil_typology"] == stype) & (m_core["v5_pathway"] == pw)]
            strata_defs.append(("Soil_x_Material", f"{stype} | {pw}", sub))
    for cr in ["Wheat", "Rice", "Maize"]:
        for pw in CORE_6_PATHWAYS + ["Gypsum+Straw"]:
            sub = m_core3[(m_core3["crop"] == cr) & (m_core3["v5_pathway"] == pw)]
            strata_defs.append(("Cereal_x_Material", f"{cr} | {pw}", sub))
    for cs in ["Gypsum+Manure", "Gypsum+Compost", "Gypsum+Manure&Compost", "Gypsum+Straw", "Gypsum+Biochar"]:
        sub_cs = m_core3[m_core3["CoApp_Subtype"] == cs]
        if not sub_cs.empty:
            strata_defs.append(("CoApp_Subtype_3Cereals", cs, sub_cs))

    res_rows = []
    for grp_name, label, sub in strata_defs:
        if sub.empty:
            res_rows.append({
                "group": grp_name, "stratum": label, "k_studies": 0, "n_pairs": 0,
                "mu_ln": None, "se_model_ln": None, "se_cr2_ln": None, "se_inf_ln": None, "df_cr2": None,
                "reml3_pct": None, "ci_lo_pct": None, "ci_hi_pct": None,
                "pi_lo_pct": None, "pi_hi_pct": None, "p_val": None,
                "tau2_between": None, "tau2_within": None, "I2_total_pct": None, "I2_between_pct": None,
                "md_k": 0, "md_t_ha": None, "md_se_t_ha": None, "md_df_cr2": None,
                "md_tau2_between": None, "md_tau2_within": None,
                "md_ci_lo_t_ha": None, "md_ci_hi_t_ha": None,
                "median_abs_t_ha": None, "mean_abs_t_ha": None,
                "strict_vw_k": 0, "strict_vw_pct": None, "boot_pct": None, "table_only_k": 0, "table_only_pct": None,
            })
            continue
        r1 = fit_che_three_level_reml(
            sub["lnRR"].to_numpy(), sub["v_T"].to_numpy(), sub["v_C"].to_numpy(),
            sub["sha"].to_numpy(), sub["ctrl_block_id"].to_numpy(),
        )
        sub_st = sub[sub["variance_weighted_eligible"] & (sub["var_lnRR"] > 0)]
        r2 = fit_che_three_level_reml(
            sub_st["lnRR"].to_numpy(), sub_st["v_T"].to_numpy(), sub_st["v_C"].to_numpy(),
            sub_st["sha"].to_numpy(), sub_st["ctrl_block_id"].to_numpy(),
        ) if len(sub_st) > 0 else None
        b_mu, _, _ = fit_cluster_bootstrap(sub, rng)
        sub_tab = sub[~sub["any_figure_digitized"].fillna(False)]
        r4 = fit_che_three_level_reml(
            sub_tab["lnRR"].to_numpy(), sub_tab["v_T"].to_numpy(), sub_tab["v_C"].to_numpy(),
            sub_tab["sha"].to_numpy(), sub_tab["ctrl_block_id"].to_numpy(),
        ) if len(sub_tab) > 0 else None

        abs_sub = sub[(sub["unit_mode"] == "standardized_t_ha") & pd.to_numeric(sub["abs_diff_t_ha"], errors="coerce").notna()].copy()
        if len(abs_sub) > 0:
            vT_md = (abs_sub["v_T"].to_numpy(dtype=np.float64)) * (abs_sub["mean_T"].to_numpy(dtype=np.float64) ** 2)
            vC_md = (abs_sub["v_C"].to_numpy(dtype=np.float64)) * (abs_sub["mean_C"].to_numpy(dtype=np.float64) ** 2)
            r_md = fit_che_three_level_reml(
                abs_sub["abs_diff_t_ha"].to_numpy(dtype=np.float64),
                np.maximum(vT_md, 1e-4), np.maximum(vC_md, 1e-4),
                abs_sub["sha"].to_numpy(), abs_sub["ctrl_block_id"].to_numpy(),
            )
            md_mu, md_se, md_lo, md_hi, md_k = r_md["mu"], r_md["se_inf"], r_md["ci_lo"], r_md["ci_hi"], r_md["k_studies"]
            md_df, md_tb, md_tw = r_md["df_cr2"], r_md["tau2_between"], r_md["tau2_within"]
        else:
            md_mu = md_se = md_lo = md_hi = md_df = md_tb = md_tw = None
            md_k = 0

        abs_vals = pd.to_numeric(sub["abs_diff_t_ha"], errors="coerce").dropna()
        res_rows.append({
            "group": grp_name,
            "stratum": label,
            "k_studies": r1["k_studies"],
            "n_pairs": r1["n_pairs"],
            "mu_ln": round(r1["mu"], 5),
            "se_model_ln": round(r1["se_model"], 5),
            "se_cr2_ln": round(r1["se_cr2"], 5),
            "se_inf_ln": round(r1["se_inf"], 5),
            "df_cr2": round(r1["df_cr2"], 2),
            "reml3_pct": round(pct(r1["mu"]), 2),
            "ci_lo_pct": round(pct(r1["ci_lo"]), 2),
            "ci_hi_pct": round(pct(r1["ci_hi"]), 2),
            "pi_lo_pct": round(pct(r1["pi_lo"]), 2),
            "pi_hi_pct": round(pct(r1["pi_hi"]), 2),
            "p_val": round(r1["p_val"], 6),
            "tau2_between": round(r1["tau2_between"], 4),
            "tau2_within": round(r1["tau2_within"], 4),
            "I2_total_pct": round(r1["I2_total"], 1),
            "I2_between_pct": round(r1["I2_between"], 1),
            "md_k": md_k,
            "md_t_ha": round(md_mu, 3) if md_mu is not None else None,
            "md_se_t_ha": round(md_se, 3) if md_se is not None else None,
            "md_df_cr2": round(md_df, 2) if md_df is not None else None,
            "md_tau2_between": round(md_tb, 4) if md_tb is not None else None,
            "md_tau2_within": round(md_tw, 4) if md_tw is not None else None,
            "md_ci_lo_t_ha": round(md_lo, 3) if md_lo is not None else None,
            "md_ci_hi_t_ha": round(md_hi, 3) if md_hi is not None else None,
            "median_abs_t_ha": round(float(abs_vals.median()), 3) if len(abs_vals) else None,
            "mean_abs_t_ha": round(float(abs_vals.mean()), 3) if len(abs_vals) else None,
            "strict_vw_k": r2["k_studies"] if r2 else 0,
            "strict_vw_pct": round(pct(r2["mu"]), 2) if r2 else None,
            "boot_pct": round(pct(b_mu), 2),
            "table_only_k": r4["k_studies"] if r4 else 0,
            "table_only_pct": round(pct(r4["mu"]), 2) if r4 else None,
        })

    df_meta = pd.DataFrame(res_rows)

    # 5. Hierarchical Empirical-Bayes (Partial-Pooling) Shrinkage for Cereal_x_Material cells!
    # Shrinks sparse/noisy cells (e.g., k=2 Maize x Manure) toward pathway-level 3-cereal CHE-REML mean.
    pw_grand = df_meta[df_meta["group"] == "Material_3Cereals"].set_index("stratum")
    eb_mu_col, eb_se_col, eb_pct_col, eb_shrink_col = [], [], [], []
    eb_md_col, eb_md_se_col = [], []
    for idx, r in df_meta.iterrows():
        if r["group"] != "Cereal_x_Material" or pd.isna(r["mu_ln"]):
            eb_mu_col.append(r["mu_ln"])
            eb_se_col.append(r["se_inf_ln"])
            eb_pct_col.append(r["reml3_pct"])
            eb_shrink_col.append(None)
            eb_md_col.append(r.get("md_t_ha"))
            eb_md_se_col.append(r.get("md_se_t_ha"))
            continue
        cr_raw, pw_raw = [s.strip() for s in str(r["stratum"]).split("|")]
        sub_cells = df_meta[(df_meta["group"] == "Cereal_x_Material") & (df_meta["stratum"].str.endswith(f"| {pw_raw}"))].dropna(subset=["mu_ln"])
        y_c = sub_cells["mu_ln"].to_numpy(dtype=np.float64)
        v_c = (sub_cells["se_inf_ln"].to_numpy(dtype=np.float64)) ** 2
        w_c = 1.0 / np.maximum(v_c, 1e-6)
        mu_p = float(pw_grand.loc[pw_raw, "mu_ln"])
        se_p = float(pw_grand.loc[pw_raw, "se_inf_ln"])
        Q_c = float(np.sum(w_c * (y_c - mu_p) ** 2))
        C_c = float(np.sum(w_c) - np.sum(w_c ** 2) / np.sum(w_c))
        tau2_crop = max(0.08 ** 2, (Q_c - max(len(y_c) - 1, 1)) / max(C_c, 1e-9))

        v_cell = float(r["se_inf_ln"]) ** 2
        lam = tau2_crop / (tau2_crop + v_cell)
        mu_eb = lam * float(r["mu_ln"]) + (1.0 - lam) * mu_p
        var_eb_exact = lam * v_cell + ((1.0 - lam) ** 2) * (se_p ** 2)
        se_eb = math.sqrt(max(var_eb_exact, 1e-6))

        # Exact parallel Empirical-Bayes partial pooling on CHE-REML Mean Difference (MD, t/ha/harvest)
        md_p = float(pw_grand.loc[pw_raw, "md_t_ha"])
        md_se_p = float(pw_grand.loc[pw_raw, "md_se_t_ha"])
        if pd.notna(r.get("md_t_ha")) and pd.notna(r.get("md_se_t_ha")):
            sub_md = sub_cells.dropna(subset=["md_t_ha", "md_se_t_ha"])
            ym = sub_md["md_t_ha"].to_numpy(dtype=np.float64)
            vm = (sub_md["md_se_t_ha"].to_numpy(dtype=np.float64)) ** 2
            wm = 1.0 / np.maximum(vm, 1e-4)
            Qm = float(np.sum(wm * (ym - md_p) ** 2))
            Cm = float(np.sum(wm) - np.sum(wm ** 2) / np.sum(wm))
            tau2_md = max(0.25 ** 2, (Qm - max(len(ym) - 1, 1)) / max(Cm, 1e-9))
            v_md_cell = float(r["md_se_t_ha"]) ** 2
            lam_m = tau2_md / (tau2_md + v_md_cell)
            md_eb = lam_m * float(r["md_t_ha"]) + (1.0 - lam_m) * md_p
            md_se_eb = math.sqrt(max(lam_m * v_md_cell + ((1.0 - lam_m) ** 2) * (md_se_p ** 2), 1e-4))
        else:
            md_eb, md_se_eb = md_p, math.sqrt(md_se_p ** 2 + 0.25 ** 2)

        eb_mu_col.append(round(mu_eb, 5))
        eb_se_col.append(round(se_eb, 5))
        eb_pct_col.append(round(pct(mu_eb), 2))
        eb_shrink_col.append(round(1.0 - lam, 3))
        eb_md_col.append(round(md_eb, 3))
        eb_md_se_col.append(round(md_se_eb, 3))

    df_meta["eb_mu_ln"] = eb_mu_col
    df_meta["eb_se_ln"] = eb_se_col
    df_meta["eb_pct"] = eb_pct_col
    df_meta["eb_shrinkage_weight"] = eb_shrink_col
    df_meta["eb_md_t_ha"] = eb_md_col
    df_meta["eb_md_se_t_ha"] = eb_md_se_col
    df_meta.to_csv(TABLES / "Global_v5_Multilevel_Meta_Matrix.csv", index=False, encoding="utf-8-sig")

    # 5b. Organic-source-stratified CHE-REML & EB subgroup table for Gypsum+Manure/Compost
    gm_3c = m_core3[m_core3["v5_pathway"] == "Gypsum+Manure/Compost"].copy()
    subgrp_specs = [
        ("Pool_All", "All_CoApp_3Cereals", gm_3c),
        ("Feedstock_Group", "Livestock_Manure_Only", gm_3c[gm_3c["organic_source_class"] == "livestock_manure"]),
        ("Feedstock_Group", "Livestock_and_ManureCompost", gm_3c[gm_3c["organic_source_class"].isin(["livestock_manure", "manure_compost"])]),
        ("Feedstock_Group", "Manure_Compost_Only", gm_3c[gm_3c["organic_source_class"] == "manure_compost"]),
        ("Feedstock_Group", "Plant_AgroIndustrial_Compost", gm_3c[gm_3c["organic_source_class"] == "plant_agroindustrial_compost"]),
        ("Feedstock_Group", "MSW_Compost", gm_3c[gm_3c["organic_source_class"] == "msw_compost"]),
    ]
    for grp_tag, mask_df in [
        ("Livestock_Manure_Only", gm_3c[gm_3c["organic_source_class"] == "livestock_manure"]),
        ("Livestock_and_ManureCompost", gm_3c[gm_3c["organic_source_class"].isin(["livestock_manure", "manure_compost"])]),
    ]:
        for cr in ["Wheat", "Rice", "Maize"]:
            subgrp_specs.append((f"Crop_{grp_tag}", f"{cr} | {grp_tag}", mask_df[mask_df["crop"] == cr]))

    sg_rows = []
    for sg_grp, sg_lbl, sub_s in subgrp_specs:
        if sub_s.empty:
            continue
        r_ln = fit_che_three_level_reml(
            sub_s["lnRR"].to_numpy(), sub_s["v_T"].to_numpy(), sub_s["v_C"].to_numpy(),
            sub_s["sha"].to_numpy(), sub_s["ctrl_block_id"].to_numpy(),
        )
        abs_s = sub_s[(sub_s["unit_mode"] == "standardized_t_ha") & pd.to_numeric(sub_s["abs_diff_t_ha"], errors="coerce").notna()].copy()
        if len(abs_s) > 0:
            vTm = (abs_s["v_T"].to_numpy(dtype=np.float64)) * (abs_s["mean_T"].to_numpy(dtype=np.float64) ** 2)
            vCm = (abs_s["v_C"].to_numpy(dtype=np.float64)) * (abs_s["mean_C"].to_numpy(dtype=np.float64) ** 2)
            r_md_s = fit_che_three_level_reml(
                abs_s["abs_diff_t_ha"].to_numpy(dtype=np.float64),
                np.maximum(vTm, 1e-4), np.maximum(vCm, 1e-4),
                abs_s["sha"].to_numpy(), abs_s["ctrl_block_id"].to_numpy(),
            )
            md_v, md_se_v, md_k_v = round(r_md_s["mu"], 3), round(r_md_s["se_inf"], 3), r_md_s["k_studies"]
        else:
            md_v = md_se_v = None
            md_k_v = 0
        sg_rows.append({
            "group": sg_grp,
            "stratum": sg_lbl,
            "k_studies": r_ln["k_studies"],
            "n_pairs": r_ln["n_pairs"],
            "mu_ln": round(r_ln["mu"], 5),
            "se_inf_ln": round(r_ln["se_inf"], 5),
            "df_cr2": round(r_ln["df_cr2"], 2),
            "reml3_pct": round(pct(r_ln["mu"]), 2),
            "ci_lo_pct": round(pct(r_ln["ci_lo"]), 2),
            "ci_hi_pct": round(pct(r_ln["ci_hi"]), 2),
            "p_val": round(r_ln["p_val"], 6),
            "md_k": md_k_v,
            "md_t_ha": md_v,
            "md_se_t_ha": md_se_v,
        })
    df_sg = pd.DataFrame(sg_rows)
    # Compute Empirical-Bayes shrinkage for Crop_Livestock_Manure_Only and Crop_Livestock_and_ManureCompost
    df_sg["eb_mu_ln"] = df_sg["mu_ln"]
    df_sg["eb_pct"] = df_sg["reml3_pct"]
    df_sg["eb_md_t_ha"] = df_sg["md_t_ha"]
    for grp_tag in ["Livestock_Manure_Only", "Livestock_and_ManureCompost"]:
        grand_r = df_sg[df_sg["stratum"] == grp_tag].iloc[0]
        c_rows = df_sg[df_sg["group"] == f"Crop_{grp_tag}"]
        if len(c_rows) >= 2:
            yc = c_rows["mu_ln"].to_numpy(dtype=np.float64)
            vc = (c_rows["se_inf_ln"].to_numpy(dtype=np.float64)) ** 2
            wc = 1.0 / np.maximum(vc, 1e-6)
            mup = float(grand_r["mu_ln"])
            Qc = float(np.sum(wc * (yc - mup) ** 2))
            Cc = float(np.sum(wc) - np.sum(wc ** 2) / np.sum(wc))
            t2c = max(0.08 ** 2, (Qc - max(len(yc) - 1, 1)) / max(Cc, 1e-9))
            ym = c_rows["md_t_ha"].dropna().to_numpy(dtype=np.float64)
            vm = (c_rows.loc[c_rows["md_t_ha"].notna(), "md_se_t_ha"].to_numpy(dtype=np.float64)) ** 2
            mdp = float(grand_r["md_t_ha"])
            wm = 1.0 / np.maximum(vm, 1e-4)
            Qm = float(np.sum(wm * (ym - mdp) ** 2))
            Cm = float(np.sum(wm) - np.sum(wm ** 2) / np.sum(wm))
            t2m = max(0.25 ** 2, (Qm - max(len(ym) - 1, 1)) / max(Cm, 1e-9))
            for idx_s in c_rows.index:
                v_i = float(df_sg.loc[idx_s, "se_inf_ln"]) ** 2
                lam_i = t2c / (t2c + v_i)
                mu_eb_i = lam_i * float(df_sg.loc[idx_s, "mu_ln"]) + (1.0 - lam_i) * mup
                df_sg.loc[idx_s, "eb_mu_ln"] = round(mu_eb_i, 5)
                df_sg.loc[idx_s, "eb_pct"] = round(pct(mu_eb_i), 2)
                if pd.notna(df_sg.loc[idx_s, "md_t_ha"]):
                    vm_i = float(df_sg.loc[idx_s, "md_se_t_ha"]) ** 2
                    lam_m_i = t2m / (t2m + vm_i)
                    df_sg.loc[idx_s, "eb_md_t_ha"] = round(lam_m_i * float(df_sg.loc[idx_s, "md_t_ha"]) + (1.0 - lam_m_i) * mdp, 3)
    df_sg.to_csv(TABLES / "Global_v5_CoApp_OrganicSource_Subgroups.csv", index=False, encoding="utf-8-sig")

    # 6. FIXED Publication-Bias & Moderator Diagnostics (R1-M3!)
    # Run on BOTH all clean field cohort (k_all) AND verified core amendment cohort (k_core)
    mod_rows = []
    for cohort_tag, df_use in [("All_Clean_Field", m_clean), ("Verified_Core_Amendments", m_core)]:
        reml_ov = fit_che_three_level_reml(
            df_use["lnRR"].to_numpy(), df_use["v_T"].to_numpy(), df_use["v_C"].to_numpy(),
            df_use["sha"].to_numpy(), df_use["ctrl_block_id"].to_numpy(),
        )
        st = df_use.groupby("sha", as_index=False).agg(
            lnRR=("lnRR", "mean"),
            vi_within=("vi_reml", "mean"),
            n_eff=("n_eff", "mean"),
            n_pairs=("lnRR", "size"),
            soil_typology=("soil_typology", "first"),
            soil_broad=("soil_broad", "first"),
            distinct_years=("distinct_years_count", "first"),
            baseline_ec_equiv=("baseline_ec_C_equiv", "first"),
            ec_basis=("ec_extract_basis", "first"),
            frac_fig=("any_figure_digitized", "mean"),
            has_obs_sd=("variance_weighted_eligible", "any"),
        )
        # FIXED Egger predictor: PURE sampling SE (`se_within = sqrt(vi_within)`), NEVER sqrt(vi + tau2)!
        st["se_within"] = np.sqrt(st["vi_within"])
        st["inv_sqrt_neff"] = 1.0 / np.sqrt(np.maximum(st["n_eff"], 0.5))
        tau_study = reml_ov["tau2_between"] + reml_ov["tau2_within"] / np.maximum(st["n_pairs"], 1)
        st["w_re"] = 1.0 / (st["vi_within"] + tau_study)

        # (a) Fixed Egger WLS on pure sampling SE (`se_within`)
        fit_egg_se = sm.WLS(st["lnRR"], sm.add_constant(st["se_within"]), weights=st["w_re"]).fit()
        mod_rows.append({
            "cohort": cohort_tag, "test": "Egger_Fixed_SamplingSE_WLS",
            "estimate": round(float(fit_egg_se.params["se_within"]), 4),
            "se": round(float(fit_egg_se.bse["se_within"]), 4),
            "p_val": round(float(fit_egg_se.pvalues["se_within"]), 4),
            "detail": f"k={len(st)} studies; regressed on pure sampling SE (se_within); intercept={fit_egg_se.params['const']:.3f}",
        })

        # (b) Nakagawa et al. (2022) 1/sqrt(n_eff) precision test (immune to lnRR-SE mathematical coupling!)
        fit_nak = sm.WLS(st["lnRR"], sm.add_constant(st["inv_sqrt_neff"]), weights=st["w_re"]).fit()
        mod_rows.append({
            "cohort": cohort_tag, "test": "Egger_Nakagawa_InvSqrtNeff_WLS",
            "estimate": round(float(fit_nak.params["inv_sqrt_neff"]), 4),
            "se": round(float(fit_nak.bse["inv_sqrt_neff"]), 4),
            "p_val": round(float(fit_nak.pvalues["inv_sqrt_neff"]), 4),
            "detail": f"k={len(st)} studies; Nakagawa 2022 modified Egger on 1/sqrt(n_eff)",
        })

        # (c) Strict observed-SD subset Egger + Nakagawa 1/sqrt(n_eff) (zero variance imputation!)
        st_obs = st[st["has_obs_sd"]].copy()
        if len(st_obs) >= 8:
            fit_obs = sm.WLS(st_obs["lnRR"], sm.add_constant(st_obs["se_within"]), weights=st_obs["w_re"]).fit()
            mod_rows.append({
                "cohort": cohort_tag, "test": "Egger_Strict_ObservedSD_WLS",
                "estimate": round(float(fit_obs.params["se_within"]), 4),
                "se": round(float(fit_obs.bse["se_within"]), 4),
                "p_val": round(float(fit_obs.pvalues["se_within"]), 4),
                "detail": f"k={len(st_obs)} studies with observed SD + n>=2",
            })
            fit_nak_obs = sm.WLS(st_obs["lnRR"], sm.add_constant(st_obs["inv_sqrt_neff"]), weights=st_obs["w_re"]).fit()
            mod_rows.append({
                "cohort": cohort_tag, "test": "Egger_Nakagawa_StrictObsSD_WLS",
                "estimate": round(float(fit_nak_obs.params["inv_sqrt_neff"]), 4),
                "se": round(float(fit_nak_obs.bse["inv_sqrt_neff"]), 4),
                "p_val": round(float(fit_nak_obs.pvalues["inv_sqrt_neff"]), 4),
                "detail": f"k={len(st_obs)} observed-SD studies; Nakagawa 2022 1/sqrt(n_eff) check",
            })

        # (c2) n_eff clumping audit + explicit % CV-imputation + observed-SD-only pooled REML
        frac_clumped_pairs = float(df_use["n_eff"].isin([1.0, 1.5]).mean() * 100.0)
        frac_obs_studies = float(st["has_obs_sd"].mean() * 100.0)
        frac_imputed_studies = 100.0 - frac_obs_studies
        df_obs_pairs = df_use[df_use["variance_weighted_eligible"]].copy()
        obs_reml_pct = None
        if df_obs_pairs["sha"].nunique() >= 5:
            r_obs = fit_che_three_level_reml(
                df_obs_pairs["lnRR"].to_numpy(), df_obs_pairs["v_T"].to_numpy(), df_obs_pairs["v_C"].to_numpy(),
                df_obs_pairs["sha"].to_numpy(), df_obs_pairs["ctrl_block_id"].to_numpy(),
            )
            obs_reml_pct = round(pct(r_obs["mu"]), 2)
        mod_rows.append({
            "cohort": cohort_tag, "test": "Neff_Clumping_Audit",
            "estimate": round(frac_clumped_pairs, 1), "se": None, "p_val": None,
            "detail": f"{frac_clumped_pairs:.1f}% pairs at n_eff in {{1.0, 1.5}}; {frac_obs_studies:.1f}% studies ({len(st_obs)}/{len(st)}) observed SD ({frac_imputed_studies:.1f}% CV-imputed)",
        })
        if obs_reml_pct is not None:
            mod_rows.append({
                "cohort": cohort_tag, "test": "Observed_SD_Only_CHE_REML_Pct",
                "estimate": obs_reml_pct, "se": None, "p_val": None,
                "detail": f"k={int(df_obs_pairs['sha'].nunique())} studies, n={len(df_obs_pairs)} pairs with observed SD ({frac_imputed_studies:.1f}% studies CV-imputed)",
            })

        # (d) Trim-and-Fill L0 (matches unadjusted CHE-REML identically at k0 == 0)
        tf = trim_and_fill_l0(st["lnRR"].to_numpy(), st["vi_within"].to_numpy())
        che_unadj_pct = round(pct(reml_ov["mu"]), 2)
        tf_est = che_unadj_pct if tf["k0_imputed"] == 0 else tf["adj_pct"]
        tf_det = (
            f"k0_imputed=0 (matches unadjusted CHE-REML={che_unadj_pct:.2f}%; 2-level DL RE mean={tf['adj_pct']:.2f}%)"
            if tf["k0_imputed"] == 0
            else f"k0_imputed={tf['k0_imputed']} (unadjusted CHE-REML={che_unadj_pct:.2f}%)"
        )
        mod_rows.append({
            "cohort": cohort_tag, "test": "Trim_and_Fill_L0",
            "estimate": tf_est, "se": None, "p_val": None,
            "detail": tf_det,
        })

        # (e) Rosenberg (2005) weighted Fail-Safe N (random-effects weights w_re = 1/(vi + tau2))
        w_sum = float(np.sum(st["w_re"]))
        wy_sum = float(np.sum(st["w_re"] * st["lnRR"]))
        z_overall = wy_sum / math.sqrt(max(w_sum, 1e-12))
        fsn_re = max(0, int(round(len(st) * ((z_overall / 1.96) ** 2 - 1.0))))
        mod_rows.append({
            "cohort": cohort_tag, "test": "Rosenberg_Fail_Safe_N_RE",
            "estimate": float(fsn_re), "se": None, "p_val": None,
            "detail": f"Rosenberg 2005 RE weighted FSN; threshold 5k+10={5*len(st)+10}",
        })

        # (f) Exact Leave-One-Study-Out 3-level CHE-REML refits (warm-started from full fit)
        shas_arr = df_use["sha"].to_numpy()
        yi_arr = df_use["lnRR"].to_numpy()
        vt_arr = df_use["v_T"].to_numpy()
        vc_arr = df_use["v_C"].to_numpy()
        cb_arr = df_use["ctrl_block_id"].to_numpy()
        warm = (
            math.log(max(reml_ov["tau2_between"], 1e-6)),
            math.log(max(reml_ov["tau2_within"], 1e-6)),
        )
        loo_mus = []
        for drop_sha in st["sha"]:
            mk = shas_arr != drop_sha
            r_loo = fit_che_three_level_reml(
                yi_arr[mk], vt_arr[mk], vc_arr[mk], shas_arr[mk], cb_arr[mk], warm_init=warm
            )
            loo_mus.append(r_loo["mu"])
        mod_rows.append({
            "cohort": cohort_tag, "test": "Leave_One_Study_Out_Range_Pct",
            "estimate": round(pct(reml_ov["mu"]), 2), "se": None, "p_val": None,
            "detail": f"[{pct(float(np.min(loo_mus))):.2f}%, {pct(float(np.max(loo_mus))):.2f}%] exact 3-level CHE-REML across {len(st)} exclusions",
        })

        # (g) Moderators: Multi-year vs 1-yr, Harmonized Baseline log1p(EC_e), Explicit-ECe-only, Figure share
        sub_d = st.dropna(subset=["distinct_years"]).copy()
        sub_d["is_multi_yr"] = (sub_d["distinct_years"] >= 2).astype(float)
        fit_dur = sm.WLS(sub_d["lnRR"], sm.add_constant(sub_d["is_multi_yr"]), weights=sub_d["w_re"]).fit()
        mod_rows.append({
            "cohort": cohort_tag, "test": "Moderator_MultiYear_vs_1Yr",
            "estimate": round(float(fit_dur.params["is_multi_yr"]), 4),
            "se": round(float(fit_dur.bse["is_multi_yr"]), 4),
            "p_val": round(float(fit_dur.pvalues["is_multi_yr"]), 4),
            "detail": f"k={len(sub_d)} (1yr={int((sub_d['is_multi_yr']==0).sum())}, >=2yr={int((sub_d['is_multi_yr']==1).sum())})",
        })

        sub_ec = st.dropna(subset=["baseline_ec_equiv"]).copy()
        sub_ec = sub_ec[(sub_ec["baseline_ec_equiv"] > 0) & (sub_ec["baseline_ec_equiv"] < 120)]
        if len(sub_ec) >= 10:
            sub_ec["log_ec"] = np.log1p(sub_ec["baseline_ec_equiv"])
            fit_ec = sm.WLS(sub_ec["lnRR"], sm.add_constant(sub_ec["log_ec"]), weights=sub_ec["w_re"]).fit()
            mod_rows.append({
                "cohort": cohort_tag, "test": "Moderator_Baseline_logECe_Harmonized",
                "estimate": round(float(fit_ec.params["log_ec"]), 4),
                "se": round(float(fit_ec.bse["log_ec"]), 4),
                "p_val": round(float(fit_ec.pvalues["log_ec"]), 4),
                "detail": f"k={len(sub_ec)} studies (EC_1:5 converted x7.5 to ECe)",
            })
            # Slavich & Petterson (1993) soil-texture factor sensitivity (clay/fine 5.8x vs medium 7.5x vs coarse 9.0x)
            for tag_tx, mult_15 in [("Clay5_8x", 5.8), ("Coarse9_0x", 9.0)]:
                ec_alt = np.where(sub_ec["ec_basis"] == "EC_1_5", sub_ec["baseline_ec_equiv"] * (mult_15 / 7.5), sub_ec["baseline_ec_equiv"])
                fit_tx = sm.WLS(sub_ec["lnRR"], sm.add_constant(np.log1p(ec_alt)), weights=sub_ec["w_re"]).fit()
                mod_rows.append({
                    "cohort": cohort_tag, "test": f"Moderator_Baseline_logECe_Sens_{tag_tx}",
                    "estimate": round(float(fit_tx.params.iloc[1]), 4),
                    "se": round(float(fit_tx.bse.iloc[1]), 4),
                    "p_val": round(float(fit_tx.pvalues.iloc[1]), 4),
                    "detail": f"k={len(sub_ec)} studies; Slavich-Petterson {tag_tx} sensitivity",
                })
        sub_ece = sub_ec[sub_ec["ec_basis"] == "ECe"].copy()
        if len(sub_ece) >= 10:
            fit_ece = sm.WLS(sub_ece["lnRR"], sm.add_constant(sub_ece["log_ec"]), weights=sub_ece["w_re"]).fit()
            mod_rows.append({
                "cohort": cohort_tag, "test": "Moderator_Baseline_logECe_ExplicitOnly",
                "estimate": round(float(fit_ece.params["log_ec"]), 4),
                "se": round(float(fit_ece.bse["log_ec"]), 4),
                "p_val": round(float(fit_ece.pvalues["log_ec"]), 4),
                "detail": f"k={len(sub_ece)} studies reporting explicit saturated-paste ECe",
            })

        fit_fig = sm.WLS(st["lnRR"], sm.add_constant(st["frac_fig"]), weights=st["w_re"]).fit()
        mod_rows.append({
            "cohort": cohort_tag, "test": "Moderator_Figure_Digitized_Share",
            "estimate": round(float(fit_fig.params["frac_fig"]), 4),
            "se": round(float(fit_fig.bse["frac_fig"]), 4),
            "p_val": round(float(fit_fig.pvalues["frac_fig"]), 4),
            "detail": f"k={len(st)} studies; table/text vs figure digitization bias check",
        })

    # Gypsum Sodic/Saline-Sodic vs Saline moderator on clean Gypsum/Ca solo arms
    m_gyp = m_core[(m_core["v5_pathway"] == "Gypsum/Ca") & (m_core["soil_broad"].isin(["Saline", "Sodic/Saline-Sodic"]))]
    if m_gyp["sha"].nunique() >= 6:
        g_st = m_gyp.groupby("sha", as_index=False).agg(lnRR=("lnRR", "mean"), vi=("vi_reml", "mean"), soil_broad=("soil_broad", "first"))
        g_st["is_sodic"] = (g_st["soil_broad"] == "Sodic/Saline-Sodic").astype(float)
        if g_st["is_sodic"].nunique() == 2:
            fit_gs = sm.WLS(g_st["lnRR"], sm.add_constant(g_st["is_sodic"]), weights=1.0 / (g_st["vi"] + 0.15)).fit()
            mod_rows.append({
                "cohort": "Verified_Core_Amendments", "test": "Moderator_Gypsum_Sodic_vs_Saline",
                "estimate": round(float(fit_gs.params["is_sodic"]), 4),
                "se": round(float(fit_gs.bse["is_sodic"]), 4),
                "p_val": round(float(fit_gs.pvalues["is_sodic"]), 4),
                "detail": f"k_sodic={int(g_st['is_sodic'].sum())}, k_saline={int((1-g_st['is_sodic']).sum())}",
            })

    # Additional Round-2 diagnostics: >3-yr persistence isolate (S2) & Rice|Biochar dominance excl. 10.1016/j.eja.2026.128269 (NEW-8)
    m_dur = m_core.dropna(subset=["distinct_years_count"]).groupby("sha", as_index=False).agg(
        lnRR=("lnRR", "mean"), vi=("vi_reml", "mean"), dy=("distinct_years_count", "first")
    )
    m_gt3 = m_dur[m_dur["dy"] >= 4]
    m_le3 = m_dur[m_dur["dy"] <= 3]
    if len(m_gt3) >= 5 and len(m_le3) >= 5:
        m_dur["is_gt3"] = (m_dur["dy"] >= 4).astype(float)
        fit_gt3 = sm.WLS(m_dur["lnRR"], sm.add_constant(m_dur["is_gt3"]), weights=1.0 / (m_dur["vi"] + 0.15)).fit()
        mod_rows.append({
            "cohort": "Verified_Core_Amendments", "test": "Moderator_LongDuration_Gt3Yr_vs_Le3Yr",
            "estimate": round(float(fit_gt3.params["is_gt3"]), 4),
            "se": round(float(fit_gt3.bse["is_gt3"]), 4),
            "p_val": round(float(fit_gt3.pvalues["is_gt3"]), 4),
            "detail": f"k_gt3yr={len(m_gt3)} (mean gain +{pct(float(m_gt3['lnRR'].mean())):.1f}%), k_le3yr={len(m_le3)} (mean +{pct(float(m_le3['lnRR'].mean())):.1f}%)",
        })

    rb_all = m_core3[(m_core3["crop"] == "Rice") & (m_core3["v5_pathway"] == "Biochar")]
    rb_no_eja = rb_all[rb_all["doi"] != "10.1016/j.eja.2026.128269"]
    if rb_no_eja["sha"].nunique() >= 3:
        r_rb_full = fit_che_three_level_reml(rb_all["lnRR"].to_numpy(), rb_all["v_T"].to_numpy(), rb_all["v_C"].to_numpy(), rb_all["sha"].to_numpy(), rb_all["ctrl_block_id"].to_numpy())
        r_rb_sub = fit_che_three_level_reml(rb_no_eja["lnRR"].to_numpy(), rb_no_eja["v_T"].to_numpy(), rb_no_eja["v_C"].to_numpy(), rb_no_eja["sha"].to_numpy(), rb_no_eja["ctrl_block_id"].to_numpy())
        mod_rows.append({
            "cohort": "Verified_Core_3Cereals", "test": "Sensitivity_Rice_Biochar_Excl_eja2026",
            "estimate": round(pct(r_rb_sub["mu"]), 2),
            "se": round(float(r_rb_sub["se_inf"]), 4),
            "p_val": round(float(r_rb_sub["p_val"]), 4),
            "detail": f"Full Rice|Biochar: k={int(rb_all['sha'].nunique())}, n={len(rb_all)}, +{pct(r_rb_full['mu']):.1f}% [{pct(r_rb_full['ci_lo']):.1f}, +{pct(r_rb_full['ci_hi']):.1f}]; Excl. eja.2026.128269: k={int(rb_no_eja['sha'].nunique())}, n={len(rb_no_eja)}, +{pct(r_rb_sub['mu']):.1f}% [{pct(r_rb_sub['ci_lo']):.1f}, +{pct(r_rb_sub['ci_hi']):.1f}]",
        })

    # Also log Verified_Core_3Cereals observed-SD-only REML %
    obs3 = m_core3[m_core3["variance_weighted_eligible"]]
    if obs3["sha"].nunique() >= 5:
        r_obs3 = fit_che_three_level_reml(obs3["lnRR"].to_numpy(), obs3["v_T"].to_numpy(), obs3["v_C"].to_numpy(), obs3["sha"].to_numpy(), obs3["ctrl_block_id"].to_numpy())
        imp3_pct = (1.0 - float(m_core3.groupby("sha")["variance_weighted_eligible"].any().mean())) * 100.0
        mod_rows.append({
            "cohort": "Verified_Core_3Cereals", "test": "Observed_SD_Only_CHE_REML_Pct",
            "estimate": round(pct(r_obs3["mu"]), 2), "se": None, "p_val": None,
            "detail": f"k={int(obs3['sha'].nunique())} studies, n={len(obs3)} pairs with observed SD ({imp3_pct:.1f}% studies CV-imputed)",
        })

    df_mod = pd.DataFrame(mod_rows)
    df_mod.to_csv(TABLES / "Global_v5_Meta_Moderators_and_Bias.csv", index=False, encoding="utf-8-sig")

    # 7. Clean PRISMA 2020 flow counts (zero AI/batch jargon!)
    con = sqlite3.connect(f"file:{SQLITE_DB}?mode=ro", uri=True)
    n_docs_assessed = con.execute("SELECT COUNT(*) FROM documents WHERE status != 'trace_only'").fetchone()[0]
    con.close()
    prisma_rows = [
        {"stage": "1_Identification", "item": "Unique bibliographic records identified and screened", "n_records": 5690, "notes": "Web of Science, Scopus, OpenAlex, Crossref, and regional repositories"},
        {"stage": "2_Screening", "item": "Full-text articles sought and assessed for eligibility", "n_records": int(n_docs_assessed), "notes": "Title/abstract screening for salt-affected soil reclamation field trials"},
        {"stage": "3_Eligibility", "item": "Field studies with harvest yield records", "n_records": int(len(cat_df)), "notes": "Excludes reviews, pot/greenhouse-only studies, and non-yield endpoints"},
        {"stage": "3_Eligibility", "item": "Field studies with valid treatment-control yield contrasts", "n_records": int(pairs["sha"].nunique()), "notes": "Excludes trials lacking an unamended control plot"},
        {"stage": "4_Included_CleanField", "item": "Clean salt-affected field studies (deduped; pot/normal-soil/saline-water/audit purged)", "n_records": int(m_clean["sha"].nunique()), "notes": f"{len(m_clean)} pairs ({int(pairs['sha'].nunique())} valid-control studies + {n_supp_studies} audited supplemental - {int(pairs['sha'].nunique()) + n_supp_studies - int(m_clean['sha'].nunique())} QC-purged studies = {int(m_clean['sha'].nunique())}; purged {n_dup_dropped} exact/pooled dup, {n_pot_dropped} pot/normal, {n_salw_dropped} saline-water, and {n_audit_dropped} audit-excluded pairs)"},
        {"stage": "4_Included_CoreAmend", "item": "Verified arm-level core soil-amendment studies (zero PDF fallback)", "n_records": int(m_core["sha"].nunique()), "notes": f"{len(m_core)} mutually exclusive pairs across 5 solo pathways + Gypsum+Manure/Compost + Gypsum+Straw + Organic_Combo"},
        {"stage": "4_Included_3Cereals", "item": "Three staple cereals (wheat, rice, maize) verified core-amendment cohort", "n_records": int(m_core3["sha"].nunique()), "notes": f"{len(m_core3)} pairs feeding the global spatial economic model"},
        {"stage": "4_Included_StrictSD", "item": "Strict observed SD + n>=2 variance-weighted sub-cohort (clean field / core)", "n_records": int(m_clean[m_clean["variance_weighted_eligible"]]["sha"].nunique()), "notes": f"Core amendments with observed SD: {int(m_core[m_core['variance_weighted_eligible']]['sha'].nunique())} studies"},
    ]
    pd.DataFrame(prisma_rows).to_csv(TABLES / "Global_v5_PRISMA_Flow_Counts.csv", index=False, encoding="utf-8-sig")

    # 8. Print concise summary + verify strict Table 1 closure
    sum_mat3 = int(df_meta[df_meta["group"] == "Material_3Cereals"]["n_pairs"].sum())
    tot_mat3 = int(df_meta[(df_meta["group"] == "Overall") & (df_meta["stratum"] == "Verified_core_amendments_3cereals")]["n_pairs"].iloc[0])
    assert sum_mat3 == tot_mat3, f"Table 1 pair closure failed: sum(Material_3Cereals)={sum_mat3} != m_core3={tot_mat3}"

    print("\n=== v5 CHE-3-LEVEL REML + CR2 + 95% PI (OVERALL & CORE PATHWAYS) ===")
    cols_show = ["group", "stratum", "k_studies", "n_pairs", "reml3_pct", "ci_lo_pct", "ci_hi_pct", "pi_lo_pct", "pi_hi_pct", "eb_pct", "I2_total_pct"]
    print(df_meta[df_meta["group"].isin(["Overall", "Material_3Cereals", "CoApp_Subtype_3Cereals", "Cereal_x_Material"])][cols_show].to_string(index=False))

    print("\n=== v5 SOIL x MATERIAL COVERAGE AUDIT ===")
    print(df_meta[df_meta["group"] == "Soil_x_Material"][["stratum", "k_studies", "n_pairs", "reml3_pct", "ci_lo_pct", "ci_hi_pct"]].to_string(index=False))

    print("\n=== v5 FIXED PUBLICATION BIAS & MODERATORS ===")
    print(df_mod.to_string(index=False))


if __name__ == "__main__":
    main()

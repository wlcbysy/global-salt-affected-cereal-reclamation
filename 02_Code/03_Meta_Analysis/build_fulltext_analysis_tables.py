#!/usr/bin/env python3
"""Read-only rescue, standardization, and audit pipeline for DeepSeek fulltext.sqlite3.

Does NOT modify fulltext.sqlite3. Produces clean, auditable analysis tables under
01_Data/03_Analysis_Input/ for:
  1. Field-primary / mixed-field yield treatment-control pairs (existing + rescued)
  2. Per-PDF catalog of all 483 field-yield PDFs
  3. Structured numeric economic records & per-PDF catalog (164 PDFs, 93 yield+econ)
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "01_Data/02_Extraction/DeepSeek_Fulltext/fulltext.sqlite3"
LEGACY_COMP_CSV = ROOT / "01_Data/03_Analysis_Input/Current_Descriptive_Comparisons.csv"
OUT_DIR = ROOT / "01_Data/03_Analysis_Input"

# ---------- Classification Helpers ----------

def classify_crop(text: str) -> str:
    t = str(text or "").lower()
    if any(k in t for k in ["wheat", "triticum", "小麦"]): return "Wheat"
    if any(k in t for k in ["rice", "paddy", "oryza", "水稻", "稻"]): return "Rice"
    if any(k in t for k in ["maize", "corn", "zea mays", "玉米"]): return "Maize"
    if any(k in t for k in ["cotton", "gossypium", "棉"]): return "Cotton"
    if any(k in t for k in ["sunflower", "helianthus", "向日葵", "葵"]): return "Sunflower"
    if any(k in t for k in ["barley", "hordeum", "大麦"]): return "Barley"
    if any(k in t for k in ["sorghum", "高粱"]): return "Sorghum"
    if any(k in t for k in ["soybean", "glycine", "大豆"]): return "Soybean"
    if any(k in t for k in ["tomato", "melon", "potato", "onion", "pepper", "vegetable", "番茄", "瓜", "菜"]): return "Veg/Fruit"
    if any(k in t for k in ["alfalfa", "forage", "fodder", "berseem", "grass", "苜蓿", "饲草"]): return "Forage"
    if any(k in t for k in ["sugarcane", "sugar beet", "sugarbeet", "甘蔗", "甜菜"]): return "Sugar crop"
    if any(k in t for k in ["mustard", "canola", "rapeseed", "oilseed", "油菜", "芥"]): return "Oilseed"
    if any(k in t for k in ["millet", "pearl millet", "谷子"]): return "Millet"
    return "Other/Unspecified"


def classify_materials(text: str) -> set[str]:
    t = str(text or "").lower()
    mats: set[str] = set()
    if any(k in t for k in ["biochar", "charcoal", "生物炭", "炭"]): mats.add("Biochar")
    if any(k in t for k in ["gypsum", "phosphogypsum", "fgd", "desulfurization", "石膏"]): mats.add("Gypsum/Ca")
    if any(k in t for k in ["manure", "fym", "farmyard", "dung", "slurry", "poultry", "cow", "cattle", "pig", "sheep", "粪", "农家肥"]): mats.add("Manure")
    if any(k in t for k in ["compost", "vermicompost", "pressmud", "organic fertilizer", "organic amendment", "堆肥", "有机肥"]): mats.add("Compost/OrgFert")
    if any(k in t for k in ["straw", "residue", "stover", "husk", "mulch", "秸秆", "还田", "覆盖"]): mats.add("Straw/Mulch")
    if any(k in t for k in ["drainage", "leaching", "drip", "irrigation", "subsurface", "淋洗", "排水", "滴灌", "灌溉"]): mats.add("Water/Drainage")
    if any(k in t for k in ["microb", "bacteria", "pgpr", "fung", "mycorrhiz", "biofertilizer", "菌", "微生物"]): mats.add("Microbial/Biofert")
    if any(k in t for k in ["humic", "fulvic", "acid", "sulfur", "sulphur", "腐殖酸", "硫磺", "酸化"]): mats.add("Acid/Humic/S")
    if any(k in t for k in ["tillage", "subsoiling", "deep", "ridge", "耕", "深松", "起垄"]): mats.add("Tillage")
    if any(k in t for k in ["green manure", "sesbania", "cover crop", "rotation", "intercrop", "绿肥", "轮作"]): mats.add("GreenManure/Rot")
    return mats


COUNTRY_PATS = [
    ("China", r"\bchina\b|\bchinese\b|xinjiang|hebei|shandong|jilin|heilongjiang|inner mongolia|ningxia|gansu|jiangsu|yellow river|songnen|hetao|daan|da'an|中国|新疆|吉林|大安|河套|松嫩|宁夏|山东|江苏|黄河"),
    ("India", r"\bindia\b|\bindian\b|haryana|punjab|karnal|uttar pradesh|gujarat|tamil nadu|maharashtra|rajasthan|cssri|indo-gangetic|\binr\b|\brs\.?\b"),
    ("Pakistan", r"\bpakistan\b|faisalabad|lahore|sindh|punjab.*pakistan|indus|\bpkr\b"),
    ("Egypt", r"\begypt\b|\begyptian\b|nile delta|kafr el-sheikh|fayoum|sinai|\begp\b"),
    ("USA", r"\busa\b|united states|california|san joaquin|texas|colorado|utah|north dakota|kansas|montana"),
    ("Iran", r"\biran\b|\biranian\b|khuzestan|isfahan|shiraz|tehran|yazd"),
    ("Central Asia", r"uzbekistan|kazakhstan|turkmenistan|kyrgyzstan|tajikistan|aral|khorezm|\bkzt\b"),
    ("Australia", r"\baustralia\b|queensland|victoria|western australia|new south wales"),
    ("MENA/Other", r"tunisia|morocco|algeria|syria|iraq|jordan|saudi|oman|sudan|turkey|türkiye|israel"),
    ("Bangladesh", r"\bbangladesh\b|khulna|satkhira|barisal|\bbdt\b"),
    ("Europe", r"\bspain\b|\bitaly\b|\bgreece\b|\bhungary\b|\bpoland\b|\bportugal\b|\bfrance\b|\bgermany\b|\bnetherlands\b|\buk\b"),
    ("South America", r"\bbrazil\b|\bargentina\b|\bchile\b|\bperu\b|\bcolombia\b"),
    ("Sub-Saharan Africa", r"\bethiopia\b|\bkenya\b|\btanzania\b|\bsouth africa\b|\bnigeria\b|\bsenegal\b|\bghana\b"),
]


def detect_country(text: str) -> str:
    t = str(text or "").lower()
    for cname, pat in COUNTRY_PATS:
        if re.search(pat, t):
            return cname
    return "Other/Unclear"


# ---------- Unit & Number Normalization ----------

def parse_float(v) -> float | None:
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(float(v)) else None
    s = str(v).strip().replace(",", "")
    try:
        x = float(s)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def parse_int_n(v) -> int | None:
    x = parse_float(v)
    if x is None or x <= 0:
        return None
    if abs(x - round(x)) < 1e-6:
        return int(round(x))
    return None


def yield_unit_to_t_ha_factor(raw_unit: str) -> tuple[float | None, str]:
    """Return (multiplier_to_t_ha, unit_status). Never converts pot/plant/plot units."""
    if not raw_unit:
        return None, "missing_unit"
    u = raw_unit.strip().lower()
    u = u.replace("⁻¹", "-1").replace("⁻²", "-2").replace("²", "2").replace("^-1", "-1").replace("^-2", "-2").replace("^2", "2").replace("·", " ").replace("−", "-")
    u = re.sub(r"\s+", " ", u)

    # Exclude relative/index/non-area units explicitly
    if any(bad in u for bad in ["%", "percent", "pot", "plant", "hill", "ear", "panicle", "spike", "tree", "plot", "column", "lysimeter", "bucket", "row", "m-3", "/m3", "mm", "usd", "inr", "cny", "egp", "rs", "ratio", "index", "kg-1", "/kg", "g-1", "/g"]):
        return None, "non_area_or_relative_unit"

    # t/ha, Mg/ha, t hm-2, ton/ha
    if re.search(r"\b(t|mg|mt|ton|tons|tonne|tonnes)\s*(/|per|\s)\s*(ha|hm2|hm-2|hectare)", u) or u in {"t ha-1", "mg ha-1", "t hm-2", "mg hm-2", "t/ha", "mg/ha", "t/hm2", "ton/ha", "tons/ha", "tonnes/ha", "mt/ha"}:
        return 1.0, "exact_t_ha"
    # kg/ha, kg hm-2
    if re.search(r"\bkg\s*(/|per|\s)\s*(ha|hm2|hm-2|hectare)", u) or u in {"kg ha-1", "kg hm-2", "kg/ha", "kg/hm2"}:
        return 0.001, "converted_kg_ha"
    # q/ha, qt/ha, dt/ha, quintal/ha
    if re.search(r"\b(q|qt|dt|quintal|quintals)\s*(/|per|\s)\s*(ha|hm2|hm-2|hectare)", u) or u in {"q ha-1", "qt ha-1", "q/ha", "qt/ha", "dt/ha", "dt ha-1"}:
        return 0.1, "converted_q_ha"
    # g/m2
    if re.search(r"\bg\s*(/|per|\s)\s*(m2|m-2)", u) or u in {"g m-2", "g/m2"}:
        return 0.01, "converted_g_m2"
    # kg/m2 -> 10 t/ha
    if re.search(r"\bkg\s*(/|per|\s)\s*(m2|m-2)", u) or u in {"kg m-2", "kg/m2"}:
        return 10.0, "converted_kg_m2"
    # kg/mu -> 0.015 t/ha; t/mu -> 15 t/ha
    if re.search(r"\bkg\s*(/|per|\s)\s*(mu|亩)", u) or "kg/亩" in u or "kg 亩-1" in u:
        return 0.015, "converted_kg_mu"
    if re.search(r"\b(t|ton)\s*(/|per|\s)\s*(mu|亩)", u) or "t/亩" in u:
        return 15.0, "converted_t_mu"
    # ton/feddan (1 feddan = 0.42 ha)
    if re.search(r"\b(t|mg|ton|tons|tonne)\s*(/|per|\s)\s*(fed|fad|feddan)", u):
        return 1.0 / 0.42, "converted_t_feddan"
    if re.search(r"\bkg\s*(/|per|\s)\s*(fed|fad|feddan)", u):
        return 0.001 / 0.42, "converted_kg_feddan"
    # lb/acre
    if re.search(r"\b(lb|lbs|pound|pounds)\s*(/|per|\s)\s*(ac|acre)", u):
        return 0.00112085, "converted_lb_ac"
    # t/acre
    if re.search(r"\b(t|ton|tons|mg)\s*(/|per|\s)\s*(ac|acre)", u):
        return 1.0 / 0.404686, "converted_t_ac"
    # kg/acre
    if re.search(r"\bkg\s*(/|per|\s)\s*(ac|acre)", u):
        return 0.001 / 0.404686, "converted_kg_ac"
    # g/ha
    if re.search(r"\bg\s*(/|per|\s)\s*ha", u):
        return 1e-6, "converted_g_ha"

    return None, "unrecognized_unit"


def norm_key(s: str) -> str:
    t = str(s or "").strip().lower()
    t = re.sub(r"\s+", " ", t)
    return t


def norm_label_loose(s: str) -> str:
    """Loose normalization for matching control labels to group names."""
    t = str(s or "").strip().lower()
    t = re.sub(r"\([^)]*\)", "", t)  # strip parenthetical descriptions
    t = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", t)
    return t


YIELD_EXCLUDE_RE = re.compile(
    r"\b(1000[-\s]?grain|100[-\s]?grain|thousand[-\s]?grain|grain\s+weight|seed\s+weight|kernel\s+weight|grains?\s+per|number\s+of\s+grains?|grain\s+number|grain\s+protein|grain\s+n\b|grain\s+p\b|grain\s+k\b|grain\s+na\b|grain\s+zn|grain\s+fe|grain\s+content|grain\s+concentration|grain\s+uptake|grain\s+moisture|grain\s+quality|grain\s+length|grain\s+width|harvest\s+index|water\s+productivity|water\s+use\s+efficiency|irrigation\s+water\s+productivity|partial\s+factor|agronomic\s+efficiency|yield\s+loss|yield\s+reduction|yield\s+increase|yield\s+change|yield\s+ratio|relative\s+yield|yield\s+stability|yield\s+index)\b|千粒重|百粒重|穗粒数|蛋白|含量|浓度|收获指数|水分利用效率|水分生产率|增产率|减产率",
    re.I,
)


def is_true_yield_outcome(out: str) -> bool:
    t = str(out or "").strip()
    tl = t.lower()
    if not any(k in tl for k in ["yield", "产量"]):
        # Only accept bare "grain" if it clearly means grain production, not grain quality/component
        if not any(k in tl for k in ["grain production", "grain output", "paddy production"]):
            return False
    if YIELD_EXCLUDE_RE.search(t):
        return False
    return True


def norm_outcome_yield(out: str) -> str:
    t = norm_key(out)
    if YIELD_EXCLUDE_RE.search(t):
        return "derived_or_relative_yield"
    if any(k in t for k in ["straw", "stover", "shoot", "biomass", "dry matter", "biological", "fodder", "forage", "秸秆", "生物量"]):
        if "grain" not in t and "seed" not in t and "lint" not in t and "fruit" not in t and "籽粒" not in t:
            return "biomass_or_straw_yield"
    if any(k in t for k in ["lint", "皮棉"]):
        return "lint_yield"
    if any(k in t for k in ["seed cotton", "籽棉"]):
        return "seed_cotton_yield"
    if any(k in t for k in ["relative", "index", "percentage", "%", "change", "increase", "decrease", "loss", "ratio", "equivalent", "water productivity", "efficiency", "wue"]):
        return "derived_or_relative_yield"
    if any(k in t for k in ["grain", "paddy", "kernel", "seed", "tuber", "fruit", "pod", "root", "cane", "marketable", "economic", "籽粒", "产量", "yield"]):
        return "marketable_or_grain_yield"
    return "other_yield"


CK_EXACT_RE = re.compile(
    r"^(ck|ck0|ck1|control|ctrl|untreated|check|t0|b0|g0|m0|a0|s0|n0|c0|blank|bare|no amendment|no biochar|no gypsum|no manure|no compost|no straw|without amendment|zero|0\s*t/?ha|对照|空白|不施|常规对照)$",
    re.I,
)
CK_CONTAINS_RE = re.compile(
    r"\b(ck|ck0|control|ctrl|untreated|check|t0|no amendment|no biochar|no gypsum|no manure|no compost|without amendment|unamended)\b|对照|不施改良",
    re.I,
)
NON_SALINE_RE = re.compile(r"\bnon[-\s]?saline\b|\bnonsaline\b|\bunsalinized\b|非盐碱|非盐土", re.I)


def is_ck_label(group: str) -> int:
    """Return 2 for exact CK match, 1 for contains-CK match, 0 otherwise."""
    g = str(group or "").strip()
    if not g:
        return 0
    if CK_EXACT_RE.match(g):
        return 2
    # Check prefix before parenthesis or colon (e.g. "CK (no biochar)" or "Control: untreated")
    head = re.split(r"[:(\[]", g)[0].strip()
    if CK_EXACT_RE.match(head):
        return 2
    if CK_CONTAINS_RE.search(g):
        return 1
    return 0


def compute_sd(raw_err, err_type: str, mean_raw: float | None, n_obs: int | None, n_design: int | None, factor: float | None) -> tuple[float | None, str]:
    """Compute SD in standardized unit (or raw unit if factor is None) ONLY when statistically valid."""
    err = parse_float(raw_err)
    if err is None or err < 0:
        return None, "no_valid_error"
    et = str(err_type or "").strip().upper()
    mult = factor if factor is not None else 1.0
    if et == "SD":
        return err * mult, "direct_SD"
    if et == "SE":
        n_use = n_obs if (n_obs is not None and n_obs >= 2) else (n_design if (n_design is not None and n_design >= 2) else None)
        if n_use is not None:
            src = "SE_sqrt_n_obs" if (n_obs is not None and n_obs >= 2) else "SE_sqrt_n_design"
            return err * math.sqrt(n_use) * mult, src
        return None, "SE_missing_n"
    if et == "CV" and mean_raw is not None and mean_raw > 0:
        return abs(mean_raw) * (err / 100.0) * mult, "CV_pct_to_SD"
    return None, f"unconverted_{et or 'EMPTY'}"


def classify_econ_metric(outcome: str) -> str:
    o = str(outcome or "").lower()
    if any(k in o for k in ["payback", "npv", "net present", "irr", "回本", "净现值"]): return "NPV_Payback_IRR"
    if any(k in o for k in ["b:c", "b/c", "benefit-cost", "benefit cost", "cbr", "roi", "产投比", "效益成本比"]): return "BC_Ratio_ROI"
    if any(k in o for k in ["net", "profit", "margin", "净收益", "净利润", "纯收入"]): return "Net_Return_Profit"
    if any(k in o for k in ["gross", "revenue", "income", "output value", "总收入", "产值"]): return "Gross_Revenue"
    if any(k in o for k in ["price", "rate", "tariff", "quote", "单价", "价格", "报价"]): return "Unit_Price"
    if any(k in o for k in ["cost", "expense", "expenditure", "input", "investment", "fee", "成本", "费用", "投入"]): return "Cost_Expenditure"
    if any(k in o for k in ["saving", "saved", "reduction", "节约", "节省"]): return "Cost_or_Input_Saving"
    return "Other_Economic"


def detect_currency(unit: str, details: str = "") -> str:
    u = str(unit or "").lower()
    ud = u + " " + str(details or "").lower()
    if re.search(r"\busd\b|us\$|\$", u): return "USD"
    if re.search(r"\bcny\b|\brmb\b|\byuan\b|元", u): return "CNY"
    if re.search(r"\binr\b|\bpkr\b|\brs\.?|\brupee", u): return "INR/PKR"
    if re.search(r"\begp\b|\bl\.?e\.?\b|egyptian pound", u): return "EGP"
    if re.search(r"\beur\b|€", u): return "EUR"
    if re.search(r"\bbdt\b|\btaka\b", u): return "BDT"
    if re.search(r"\bkzt\b|\btenge\b", u): return "KZT"
    if re.search(r"\baud\b|a\$", u): return "AUD"
    if re.search(r"\birr\b|\brial\b|\btoman\b", u): return "IRR"
    if "%" in u or "ratio" in u: return "Ratio/Pct"
    # Fallback to details only for explicit currency codes
    if re.search(r"\busd\b|us\$", ud): return "USD"
    if re.search(r"\bcny\b|\brmb\b|人民币", ud): return "CNY"
    if re.search(r"\binr\b|\bpkr\b|\brupee", ud): return "INR/PKR"
    if re.search(r"\begp\b|egyptian pound", ud): return "EGP"
    return "Other/Unspecified"


# ---------- Main Pipeline ----------

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load legacy curated DOIs for overlap tagging
    legacy_dois: set[str] = set()
    if LEGACY_COMP_CSV.exists():
        with LEGACY_COMP_CSV.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                doi = (row.get("doi") or row.get("DOI") or "").strip().lower()
                if doi:
                    legacy_dois.add(doi)

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    cur = conn.cursor()

    # 1. Document metadata
    doc_info: dict[str, dict] = {}
    for sha, path, pages, status in cur.execute("SELECT sha, path, pages, status FROM documents"):
        doc_info[sha] = {
            "path": path or "",
            "basename": os.path.basename(path) if path else sha,
            "pages": pages or 0,
            "status": status or "",
            "title": "",
            "doi": "",
        }
    for sha, title, doi in cur.execute("SELECT sha, title, doi FROM page_map"):
        if sha in doc_info:
            if not doc_info[sha]["title"] and title:
                doc_info[sha]["title"] = title.strip()
            if not doc_info[sha]["doi"] and doi:
                doc_info[sha]["doi"] = doi.strip().lower()

    # 2. Load existing pairs
    existing_pairs_raw = cur.execute("SELECT treatment_id, control_id, sha, match_scope FROM pairs").fetchall()

    # 3. Single pass over evidence
    obs_by_id: dict[str, dict] = {}
    yield_obs_by_sha: dict[str, list[dict]] = defaultdict(list)
    soil_pdfs: set[str] = set()
    dose_pdfs: set[str] = set()
    design_n_by_sha: dict[str, set[int]] = defaultdict(set)
    pdf_text_blob: dict[str, list[str]] = defaultdict(list)
    pdf_crops: dict[str, Counter] = defaultdict(Counter)
    pdf_mats: dict[str, set[str]] = defaultdict(set)
    econ_records: list[dict] = []
    econ_pdfs: set[str] = set()

    exact_sig_seen: set[tuple] = set()
    dup_obs_skipped = 0

    for rec_id, sha, page, kind, norm_str in cur.execute(
        "SELECT record_id, sha, page, kind, normalized FROM evidence"
    ):
        if not norm_str:
            continue
        d = json.loads(norm_str)
        route = d.get("route") or ""

        # Collect text for country & material classification
        if len(pdf_text_blob[sha]) < 45:
            snippet = " ".join(str(d.get(k) or "")[:120] for k in ("trial", "group", "control", "condition", "details", "crop", "outcome", "raw_unit") if d.get(k))
            if snippet:
                pdf_text_blob[sha].append(snippet)

        mat_txt = " ".join(str(d.get(k) or "") for k in ("group", "control", "condition", "details", "source_excerpt", "outcome"))
        if kind in ("application", "design", "observation", "economic"):
            pdf_mats[sha].update(classify_materials(mat_txt))

        if kind == "application":
            dose_pdfs.add(sha)

        if kind == "design":
            dn = parse_int_n(d.get("n") or d.get("replicates"))
            if dn is not None and 2 <= dn <= 20:
                design_n_by_sha[sha].add(dn)

        if kind == "economic":
            val = parse_float(d.get("raw_value"))
            if val is not None:
                econ_pdfs.add(sha)
                crop_e = classify_crop(str(d.get("crop") or "") + " " + str(d.get("outcome") or "") + " " + doc_info.get(sha, {}).get("title", ""))
                econ_records.append({
                    "record_id": rec_id,
                    "sha": sha,
                    "doi": doc_info.get(sha, {}).get("doi", ""),
                    "pdf_basename": doc_info.get(sha, {}).get("basename", ""),
                    "title": doc_info.get(sha, {}).get("title", "")[:180],
                    "route": route,
                    "intended_use": d.get("intended_use") or "",
                    "page": page,
                    "source_kind": d.get("source_kind") or "",
                    "crop": crop_e,
                    "group": str(d.get("group") or "")[:120],
                    "control": str(d.get("control") or "")[:80],
                    "period": str(d.get("period") or "")[:60],
                    "metric_category": classify_econ_metric(d.get("outcome") or ""),
                    "outcome": str(d.get("outcome") or "")[:160],
                    "raw_value": val,
                    "raw_unit": str(d.get("raw_unit") or "")[:40],
                    "currency": detect_currency(d.get("raw_unit") or "", d.get("details") or ""),
                    "details": str(d.get("details") or "")[:200],
                })

        if kind == "observation":
            out_raw = str(d.get("outcome") or "")
            out_low = out_raw.lower()
            if any(k in out_low for k in ["ec", "esp", "sar", "ph", "salin", "sodium", "salt", "电导", "盐"]):
                soil_pdfs.add(sha)

            if d.get("crop"):
                cc = classify_crop(d.get("crop"))
                if cc != "Other/Unspecified":
                    pdf_crops[sha][cc] += 1

            is_yield = is_true_yield_outcome(out_raw)
            if not is_yield:
                continue

            val = parse_float(d.get("raw_value"))
            if val is None:
                continue

            # Deduplicate exact signature within same PDF/page
            sig = (
                sha,
                page,
                norm_key(d.get("group")),
                norm_key(d.get("period")),
                norm_key(out_raw),
                norm_key(d.get("raw_unit")),
                round(val, 6),
            )
            if sig in exact_sig_seen:
                dup_obs_skipped += 1
                continue
            exact_sig_seen.add(sig)

            crop_y = classify_crop(str(d.get("crop") or "") + " " + out_raw + " " + doc_info.get(sha, {}).get("title", ""))
            if crop_y != "Other/Unspecified":
                pdf_crops[sha][crop_y] += 1

            cond_txt = " ".join(str(d.get(k) or "") for k in ("trial", "condition", "group", "details", "source_excerpt"))
            non_saline_arm = bool(NON_SALINE_RE.search(cond_txt))
            unit_factor, unit_status = yield_unit_to_t_ha_factor(d.get("raw_unit") or "")
            val_std = val * unit_factor if unit_factor is not None else None

            rec = {
                "record_id": rec_id,
                "sha": sha,
                "page": page,
                "route": route,
                "intended_use": d.get("intended_use") or "",
                "trial": str(d.get("trial") or ""),
                "condition": str(d.get("condition") or ""),
                "group": str(d.get("group") or ""),
                "control": str(d.get("control") or ""),
                "crop": crop_y,
                "crop_raw": str(d.get("crop") or ""),
                "period": str(d.get("period") or ""),
                "outcome": out_raw,
                "outcome_class": norm_outcome_yield(out_raw),
                "raw_value": val,
                "raw_unit": str(d.get("raw_unit") or ""),
                "unit_factor": unit_factor,
                "unit_status": unit_status,
                "value_t_ha": val_std,
                "raw_error": parse_float(d.get("raw_error")),
                "error_type": str(d.get("error_type") or ""),
                "n_obs": parse_int_n(d.get("n")),
                "source_kind": str(d.get("source_kind") or ""),
                "non_saline_arm": non_saline_arm,
            }
            obs_by_id[rec_id] = rec
            if route in ("field_primary", "mixed_field"):
                yield_obs_by_sha[sha].append(rec)

    conn.close()

    # Finalize country & material tags per PDF
    pdf_country: dict[str, str] = {}
    for sha, info in doc_info.items():
        blob = (info["title"] or "") + " " + " ".join(pdf_text_blob.get(sha, []))
        pdf_country[sha] = detect_country(blob)
        pdf_mats[sha].update(classify_materials(info["title"] or ""))

    # Resolve unambiguous design-level n (only when all design rows with n agree on 1 integer)
    unique_design_n: dict[str, int | None] = {
        sha: (next(iter(ns)) if len(ns) == 1 else None)
        for sha, ns in design_n_by_sha.items()
    }

    # ---------- Build Rescued Yield Pairs (3 Tiers) ----------
    pair_rows: list[dict] = []
    seen_pair_keys: set[tuple] = set()
    reverse_dups_removed = 0
    tier_counts = Counter()
    tier_pdfs: dict[str, set[str]] = defaultdict(set)

    def make_pair_row(t_rec: dict, c_rec: dict, tier: str) -> dict | None:
        nonlocal reverse_dups_removed
        sha = t_rec["sha"]
        if t_rec["record_id"] == c_rec["record_id"]:
            return None
        # Canonical check to prevent reverse duplicates (A vs B AND B vs A)
        unordered_key = tuple(sorted([t_rec["record_id"], c_rec["record_id"]]))
        if unordered_key in seen_pair_keys:
            reverse_dups_removed += 1
            return None
        seen_pair_keys.add(unordered_key)

        # Check unit compatibility
        same_std_unit = (t_rec["value_t_ha"] is not None and c_rec["value_t_ha"] is not None)
        same_raw_unit = (norm_key(t_rec["raw_unit"]) == norm_key(c_rec["raw_unit"]) and norm_key(t_rec["raw_unit"]) != "")
        if not same_std_unit and not same_raw_unit:
            return None

        mt = t_rec["value_t_ha"] if same_std_unit else t_rec["raw_value"]
        mc = c_rec["value_t_ha"] if same_std_unit else c_rec["raw_value"]
        unit_mode = "standardized_t_ha" if same_std_unit else f"raw_same_unit:{t_rec['raw_unit']}"

        lnrr = math.log(mt / mc) if (mt is not None and mc is not None and mt > 0 and mc > 0) else None
        pct_change = ((mt - mc) / mc * 100.0) if (mt is not None and mc is not None and mc > 0) else None
        abs_diff_t_ha = (t_rec["value_t_ha"] - c_rec["value_t_ha"]) if same_std_unit else None

        dn = unique_design_n.get(sha)
        sd_t, sd_t_src = compute_sd(t_rec["raw_error"], t_rec["error_type"], t_rec["raw_value"], t_rec["n_obs"], dn, t_rec["unit_factor"] if same_std_unit else 1.0)
        sd_c, sd_c_src = compute_sd(c_rec["raw_error"], c_rec["error_type"], c_rec["raw_value"], c_rec["n_obs"], dn, c_rec["unit_factor"] if same_std_unit else 1.0)
        nt = t_rec["n_obs"] or dn
        nc = c_rec["n_obs"] or dn

        var_lnrr = None
        if lnrr is not None and sd_t is not None and sd_c is not None and sd_t >= 0 and sd_c >= 0 and nt and nc and nt >= 2 and nc >= 2:
            if sd_t > 0 or sd_c > 0:
                var_lnrr = (sd_t ** 2) / (nt * (mt ** 2)) + (sd_c ** 2) / (nc * (mc ** 2))

        t_mats = classify_materials(t_rec["group"] + " " + t_rec["condition"] + " " + t_rec["trial"])
        if not t_mats:
            t_mats = pdf_mats[sha]
        info = doc_info.get(sha, {})
        doi = info.get("doi", "")

        # Extract distinct years from period
        yrs = sorted(set(re.findall(r"(?:19|20)\d{2}", t_rec["period"] + " " + c_rec["period"])))

        tier_counts[tier] += 1
        tier_pdfs[tier].add(sha)

        return {
            "pair_tier": tier,
            "sha": sha,
            "doi": doi,
            "in_legacy_109_db": doi in legacy_dois if doi else False,
            "pdf_basename": info.get("basename", ""),
            "country": pdf_country.get(sha, "Other/Unclear"),
            "route": t_rec["route"],
            "crop": t_rec["crop"],
            "outcome_class": t_rec["outcome_class"],
            "outcome_raw": t_rec["outcome"][:100],
            "period": t_rec["period"][:60],
            "years_detected": ";".join(yrs),
            "trial": t_rec["trial"][:80],
            "condition": t_rec["condition"][:80],
            "treatment_group": t_rec["group"][:100],
            "control_group": c_rec["group"][:100],
            "materials_treatment": ";".join(sorted(t_mats)),
            "unit_mode": unit_mode,
            "mean_T": round(mt, 6) if mt is not None else "",
            "mean_C": round(mc, 6) if mc is not None else "",
            "abs_diff_t_ha": round(abs_diff_t_ha, 6) if abs_diff_t_ha is not None else "",
            "pct_change": round(pct_change, 4) if pct_change is not None else "",
            "lnRR": round(lnrr, 6) if lnrr is not None else "",
            "sd_T": round(sd_t, 6) if sd_t is not None else "",
            "sd_C": round(sd_c, 6) if sd_c is not None else "",
            "sd_T_source": sd_t_src,
            "sd_C_source": sd_c_src,
            "n_T": nt if nt is not None else "",
            "n_C": nc if nc is not None else "",
            "n_backfilled_from_design": (t_rec["n_obs"] is None and nt is not None) or (c_rec["n_obs"] is None and nc is not None),
            "var_lnRR": round(var_lnrr, 8) if var_lnrr is not None else "",
            "variance_weighted_eligible": (var_lnrr is not None and not t_rec["non_saline_arm"] and not c_rec["non_saline_arm"] and t_rec["outcome_class"] != "derived_or_relative_yield"),
            "n_weighted_eligible": (lnrr is not None and not t_rec["non_saline_arm"] and not c_rec["non_saline_arm"] and t_rec["outcome_class"] != "derived_or_relative_yield"),
            "non_saline_flagged": t_rec["non_saline_arm"] or c_rec["non_saline_arm"],
            "source_kind_T": t_rec["source_kind"],
            "source_kind_C": c_rec["source_kind"],
            "any_figure_digitized": ("figure" in t_rec["source_kind"]) or ("figure" in c_rec["source_kind"]),
            "has_paired_soil_in_pdf": sha in soil_pdfs,
            "has_dose_in_pdf": sha in dose_pdfs,
            "has_numeric_econ_in_pdf": sha in econ_pdfs,
            "shared_control_id": c_rec["record_id"],
            "treatment_record_id": t_rec["record_id"],
            "page_T": t_rec["page"],
            "page_C": c_rec["page"],
        }

    # Tier 1: Existing explicit pairs (yield + field_primary/mixed_field)
    # Sort so pairs where control actually looks like CK come first (eliminating reverse duplicates cleanly!)
    t1_candidates = []
    for tid, cid, sha, scope in existing_pairs_raw:
        t_rec = obs_by_id.get(tid)
        c_rec = obs_by_id.get(cid)
        if not t_rec or not c_rec:
            continue
        if t_rec["route"] not in ("field_primary", "mixed_field"):
            continue
        # Score direction: prefer control_group being CK and treatment_group not being CK
        dir_score = is_ck_label(c_rec["group"]) * 10 - is_ck_label(t_rec["group"]) * 10
        if t_rec["control"] and norm_label_loose(t_rec["control"]) == norm_label_loose(c_rec["group"]):
            dir_score += 5
        t1_candidates.append((dir_score, t_rec, c_rec))

    t1_candidates.sort(key=lambda x: -x[0])
    for _, t_rec, c_rec in t1_candidates:
        row = make_pair_row(t_rec, c_rec, "tier1_existing_pair")
        if row:
            pair_rows.append(row)

    # Index PDFs already paired in Tier 1, AND also allow rescuing additional unpaired obs within any PDF
    # Tier 2: Rescued via normalized control tag matching
    for sha, obs_list in yield_obs_by_sha.items():
        # Group by (crop, outcome_class, period_norm)
        buckets: dict[tuple, list[dict]] = defaultdict(list)
        for o in obs_list:
            if o["outcome_class"] == "derived_or_relative_yield":
                continue
            bkey = (o["crop"], o["outcome_class"], norm_key(o["period"]))
            buckets[bkey].append(o)

        for bkey, recs in buckets.items():
            if len(recs) < 2:
                continue
            # Build lookup by loose group name
            by_loose = defaultdict(list)
            for r in recs:
                lg = norm_label_loose(r["group"])
                if lg:
                    by_loose[lg].append(r)

            # Tier 2 matching: treatment has explicit control tag
            matched_in_bucket = False
            for t_rec in recs:
                if not t_rec["control"]:
                    continue
                lc = norm_label_loose(t_rec["control"])
                if not lc:
                    continue
                # Find control candidate in same bucket: exact loose match OR prefix/substring match
                c_cands = list(by_loose.get(lc, []))
                if not c_cands:
                    for lg, g_recs in by_loose.items():
                        if (len(lc) >= 2 and lg.startswith(lc)) or (len(lg) >= 2 and lc.startswith(lg)):
                            c_cands.extend(g_recs)
                # Prefer same condition & trial
                c_cands = [c for c in c_cands if c["record_id"] != t_rec["record_id"]]
                if not c_cands:
                    continue
                # Filter by same condition if multiple candidates
                same_cond = [c for c in c_cands if norm_key(c["condition"]) == norm_key(t_rec["condition"])]
                if len(same_cond) == 1:
                    c_pick = same_cond[0]
                elif len(c_cands) == 1:
                    c_pick = c_cands[0]
                else:
                    # Also match trial if needed
                    same_tc = [c for c in same_cond if norm_key(c["trial"]) == norm_key(t_rec["trial"])]
                    if len(same_tc) == 1:
                        c_pick = same_tc[0]
                    else:
                        continue
                row = make_pair_row(t_rec, c_pick, "tier2_rescued_control_tag")
                if row:
                    pair_rows.append(row)
                    matched_in_bucket = True

            # Tier 3 matching: no control tag matched, look for unique explicit CK arm within (crop, outcome_class, period, condition, trial)
            sub_buckets: dict[tuple, list[dict]] = defaultdict(list)
            for r in recs:
                skey = (norm_key(r["trial"]), norm_key(r["condition"]))
                sub_buckets[skey].append(r)
            for skey, srecs in sub_buckets.items():
                if len(srecs) < 2:
                    continue
                ck_exact = [r for r in srecs if is_ck_label(r["group"]) == 2]
                ck_broad = [r for r in srecs if is_ck_label(r["group"]) >= 1]
                c_pick = None
                if len(ck_exact) == 1:
                    c_pick = ck_exact[0]
                elif len(ck_exact) == 0 and len(ck_broad) == 1:
                    c_pick = ck_broad[0]
                if not c_pick:
                    continue
                for t_rec in srecs:
                    if t_rec["record_id"] == c_pick["record_id"]:
                        continue
                    if is_ck_label(t_rec["group"]) == 2:
                        continue
                    row = make_pair_row(t_rec, c_pick, "tier3_rescued_explicit_ck")
                    if row:
                        pair_rows.append(row)

    # ---------- Write Rescued Yield Pairs CSV ----------
    pairs_csv = OUT_DIR / "Fulltext_Rescued_Yield_Pairs.csv"
    if pair_rows:
        with pairs_csv.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
            w.writeheader()
            w.writerows(pair_rows)

    # ---------- Build Per-PDF Yield Catalog (all 483 field-yield PDFs) ----------
    pair_by_sha = defaultdict(list)
    for r in pair_rows:
        pair_by_sha[r["sha"]].append(r)

    yield_catalog = []
    for sha, obs_list in sorted(yield_obs_by_sha.items()):
        info = doc_info.get(sha, {})
        prs = pair_by_sha.get(sha, [])
        tiers_here = sorted(set(p["pair_tier"] for p in prs))
        yrs = set()
        for o in obs_list:
            yrs.update(re.findall(r"(?:19|20)\d{2}", o["period"]))
        crops_top = [c for c, _ in pdf_crops[sha].most_common(3) if c != "Other/Unspecified"]
        if not crops_top:
            crops_top = ["Other/Unspecified"]
        saline_prs = [p for p in prs if not p["non_saline_flagged"]]
        vw_prs = [p for p in prs if p["variance_weighted_eligible"]]
        nw_prs = [p for p in prs if p["n_weighted_eligible"]]
        yield_catalog.append({
            "sha": sha,
            "doi": info.get("doi", ""),
            "in_legacy_109_db": (info.get("doi", "") in legacy_dois) if info.get("doi") else False,
            "pdf_basename": info.get("basename", ""),
            "title": info.get("title", "")[:180],
            "country": pdf_country.get(sha, "Other/Unclear"),
            "crops": ";".join(crops_top),
            "materials": ";".join(sorted(pdf_mats[sha])),
            "n_yield_obs": len(obs_list),
            "n_pairs_total": len(prs),
            "n_pairs_saline_clean": len(saline_prs),
            "n_pairs_n_weighted_eligible": len(nw_prs),
            "n_pairs_variance_weighted_eligible": len(vw_prs),
            "pair_tiers": ";".join(tiers_here) if tiers_here else "unpaired",
            "distinct_years_count": len(yrs),
            "years_list": ";".join(sorted(yrs)),
            "has_paired_soil": sha in soil_pdfs,
            "has_dose_info": sha in dose_pdfs,
            "has_numeric_econ": sha in econ_pdfs,
            "any_non_saline_flag": any(o["non_saline_arm"] for o in obs_list),
            "design_n_unique": unique_design_n.get(sha) or "",
        })

    yield_cat_csv = OUT_DIR / "Fulltext_Yield_PDF_Catalog.csv"
    with yield_cat_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(yield_catalog[0].keys()))
        w.writeheader()
        w.writerows(yield_catalog)

    # ---------- Write Clean Economic Records & Per-PDF Catalog (164 PDFs) ----------
    fp_yield_set = set(yield_obs_by_sha.keys())
    econ_by_sha = defaultdict(list)
    for er in econ_records:
        er["country"] = pdf_country.get(er["sha"], "Other/Unclear")
        er["materials_pdf"] = ";".join(sorted(pdf_mats[er["sha"]]))
        er["in_483_field_yield_pool"] = er["sha"] in fp_yield_set
        er["has_rescued_yield_pairs"] = len(pair_by_sha.get(er["sha"], [])) > 0
        econ_by_sha[er["sha"]].append(er)

    econ_rec_csv = OUT_DIR / "Fulltext_Economic_Records_Clean.csv"
    if econ_records:
        with econ_rec_csv.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(econ_records[0].keys()))
            w.writeheader()
            w.writerows(econ_records)

    econ_catalog = []
    for sha, recs in sorted(econ_by_sha.items(), key=lambda x: (-int(x[0] in fp_yield_set), -len(x[1]))):
        info = doc_info.get(sha, {})
        crops_e = sorted(set(r["crop"] for r in recs if r["crop"] != "Other/Unspecified"))
        if not crops_e:
            crops_e = [c for c, _ in pdf_crops[sha].most_common(2) if c != "Other/Unspecified"] or ["Other/Unspecified"]
        cats_e = sorted(set(r["metric_category"] for r in recs))
        currs_e = sorted(set(r["currency"] for r in recs if r["currency"] != "Other/Unspecified"))
        econ_catalog.append({
            "sha": sha,
            "doi": info.get("doi", ""),
            "in_legacy_109_db": (info.get("doi", "") in legacy_dois) if info.get("doi") else False,
            "pdf_basename": info.get("basename", ""),
            "title": info.get("title", "")[:180],
            "country": pdf_country.get(sha, "Other/Unclear"),
            "routes": ";".join(sorted(set(r["route"] for r in recs if r["route"]))),
            "crops": ";".join(crops_e),
            "materials": ";".join(sorted(pdf_mats[sha])),
            "n_econ_records": len(recs),
            "metric_categories": ";".join(cats_e),
            "currencies": ";".join(currs_e),
            "in_483_field_yield_pool": sha in fp_yield_set,
            "n_rescued_yield_pairs": len(pair_by_sha.get(sha, [])),
            "has_paired_soil": sha in soil_pdfs,
            "gold_standard_yield_plus_econ": (sha in fp_yield_set and len(pair_by_sha.get(sha, [])) > 0),
        })

    econ_cat_csv = OUT_DIR / "Fulltext_Economic_PDF_Catalog.csv"
    with econ_cat_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(econ_catalog[0].keys()))
        w.writeheader()
        w.writerows(econ_catalog)

    # ---------- Summary Stats & Report ----------
    total_paired_pdfs = sum(1 for r in yield_catalog if r["n_pairs_total"] > 0)
    saline_clean_pdfs = sum(1 for r in yield_catalog if r["n_pairs_n_weighted_eligible"] > 0)
    vw_pdfs = sum(1 for r in yield_catalog if r["n_pairs_variance_weighted_eligible"] > 0)
    gold_econ_pdfs = sum(1 for r in econ_catalog if r["gold_standard_yield_plus_econ"])
    overlap_legacy = sum(1 for r in yield_catalog if r["in_legacy_109_db"])

    # Cereal summary on clean saline n-weighted pairs
    cereal_stats = {}
    for crop in ["Wheat", "Rice", "Maize", "Cotton"]:
        c_rows = [r for r in pair_rows if r["crop"] == crop and r["n_weighted_eligible"]]
        c_vw = [r for r in c_rows if r["variance_weighted_eligible"]]
        cereal_stats[crop] = {
            "pairs": len(c_rows),
            "pdfs": len(set(r["sha"] for r in c_rows)),
            "vw_pairs": len(c_vw),
            "vw_pdfs": len(set(r["sha"] for r in c_vw)),
            "soil_pdfs": len(set(r["sha"] for r in c_rows if r["has_paired_soil_in_pdf"])),
            "econ_pdfs": len(set(r["sha"] for r in c_rows if r["has_numeric_econ_in_pdf"])),
        }

    summary = {
        "total_field_yield_pdfs": len(yield_catalog),
        "exact_duplicate_obs_skipped": dup_obs_skipped,
        "reverse_duplicate_pairs_removed": reverse_dups_removed,
        "total_yield_pairs": len(pair_rows),
        "tier_pair_counts": dict(tier_counts),
        "tier_pdf_counts": {k: len(v) for k, v in tier_pdfs.items()},
        "unique_paired_yield_pdfs": total_paired_pdfs,
        "saline_clean_n_weighted_pdfs": saline_clean_pdfs,
        "saline_clean_n_weighted_pairs": sum(1 for r in pair_rows if r["n_weighted_eligible"]),
        "saline_clean_var_weighted_pdfs": vw_pdfs,
        "saline_clean_var_weighted_pairs": sum(1 for r in pair_rows if r["variance_weighted_eligible"]),
        "overlap_with_legacy_109_db_pdfs": overlap_legacy,
        "total_numeric_econ_pdfs": len(econ_catalog),
        "total_numeric_econ_records": len(econ_records),
        "gold_standard_paired_yield_plus_econ_pdfs": gold_econ_pdfs,
        "cereal_stats": cereal_stats,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # Write Markdown summary report
    md_lines = [
        "# 全文提取库（1,201 份 PDF）只读清洗、配对挽救与经济台账汇总",
        "",
        "生成时间：2026-11-21。本流程严格以**只读模式**读取 `01_Data/02_Extraction/DeepSeek_Fulltext/fulltext.sqlite3`，未改动原始数据库；所有挽救层级、单位换算、非盐土标记与误差推导方式均保留逐行溯源字段。",
        "",
        "## 1. 配对挽救与质控清洗结果",
        "",
        "| 指标 | 数值 | 说明 |",
        "|---|---:|---|",
        f"| 大田/混合大田产量 PDF 总数 | {summary['total_field_yield_pdfs']} | `route in (field_primary, mixed_field)` |",
        f"| 去重跳过同签名重复观测 | {summary['exact_duplicate_obs_skipped']} | 同 PDF/页/组/时期/指标/单位/数值精确去重 |",
        f"| 剔除互反重复配对 | {summary['reverse_duplicate_pairs_removed']} | 保留指向 CK/基线的单向配对 |",
        f"| **配对后总产量对比行数** | **{summary['total_yield_pairs']}** | Tier1 原配对 {tier_counts['tier1_existing_pair']} + Tier2 标签规范挽救 {tier_counts['tier2_rescued_control_tag']} + Tier3 CK 规则挽救 {tier_counts['tier3_rescued_explicit_ck']} |",
        f"| **成功配对的唯一大田产量 PDF** | **{summary['unique_paired_yield_pdfs']}** | 较原始纯产量 `pairs`（{len(tier_pdfs['tier1_existing_pair'])} 份）净增 **+{summary['unique_paired_yield_pdfs'] - len(tier_pdfs['tier1_existing_pair'])} 份（+{round(100*(summary['unique_paired_yield_pdfs'] - len(tier_pdfs['tier1_existing_pair']))/max(len(tier_pdfs['tier1_existing_pair']),1),1)}%）** |",
        f"| 清洗非盐土/衍生比值后可用 `lnRR` PDF（n 加权/无加权 Meta） | **{summary['saline_clean_n_weighted_pdfs']}**（{summary['saline_clean_n_weighted_pairs']} 对） | 剔除非盐土臂及比值型指标 |",
        f"| 具备有效 `SD + n≥2` 可做方差倒数加权 Meta PDF | **{summary['saline_clean_var_weighted_pdfs']}**（{summary['saline_clean_var_weighted_pairs']} 对） | 含 `SD`、`SE×√n`（含 `design` 唯一 `n` 回填）、显式 `CV%`；不转化 LSD/字母 |",
        f"| 与旧 109 篇精细库按 DOI 重叠的产量 PDF | {summary['overlap_with_legacy_109_db_pdfs']} | 已标记 `in_legacy_109_db`，防止合并重复计数 |",
        "",
        "## 2. 四大核心作物可用配对弹药（已剔除非盐土臂与比值型指标）",
        "",
        "| 作物 | 可用配对 PDF 数 | 可用 `lnRR` 对数 | 方差加权就绪 PDF（对数） | 伴随成对土壤 PDF | 伴随定量经济 PDF |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for crop in ["Wheat", "Rice", "Maize", "Cotton"]:
        cs = cereal_stats[crop]
        md_lines.append(
            f"| {crop} | **{cs['pdfs']}** | {cs['pairs']} | {cs['vw_pdfs']} ({cs['vw_pairs']}) | {cs['soil_pdfs']} | {cs['econ_pdfs']} |"
        )

    md_lines += [
        "",
        "## 3. 定量经济台账（164 份 PDF / 6,393+ 条数值记录）",
        "",
        f"- 覆盖唯一 PDF：**{summary['total_numeric_econ_pdfs']} 份**，清洗后定量经济记录 **{summary['total_numeric_econ_records']} 条**。",
        f"- 其中与已配对大田产量直接重叠的**“产量 + 经济账本双全”黄金验证集**：**{summary['gold_standard_paired_yield_plus_econ_pdfs']} 份 PDF**。",
        "",
        "## 4. 产出文件清单",
        "",
        "- [Fulltext_Rescued_Yield_Pairs.csv](Fulltext_Rescued_Yield_Pairs.csv) — 清洗与三层挽救后的大田产量处理—对照配对主表",
        "- [Fulltext_Yield_PDF_Catalog.csv](Fulltext_Yield_PDF_Catalog.csv) — 全部 483 份大田产量 PDF 的逐篇台账",
        "- [Fulltext_Economic_Records_Clean.csv](Fulltext_Economic_Records_Clean.csv) — 全部定量经济记录清洗表（含指标归类与币种）",
        "- [Fulltext_Economic_PDF_Catalog.csv](Fulltext_Economic_PDF_Catalog.csv) — 164 份定量经济 PDF 逐篇目录（优先排序双全黄金文献）",
    ]
    (OUT_DIR / "Fulltext_Rescue_and_Audit_Summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

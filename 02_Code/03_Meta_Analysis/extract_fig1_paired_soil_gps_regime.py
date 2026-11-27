#!/usr/bin/env python3
"""Extract exact GPS coordinates, paired same-arm Soil EC/ESP/pH vs Yield contrasts,
and application regimes (single vs repeated) from fulltext.sqlite3 (read-only) for Figure 1.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "01_Data/02_Extraction/DeepSeek_Fulltext/fulltext.sqlite3"
YIELD_PAIRS_CSV = ROOT / "01_Data/03_Analysis_Input/Fulltext_Rescued_Yield_Pairs.csv"
YIELD_CAT_CSV = ROOT / "01_Data/03_Analysis_Input/Fulltext_Yield_PDF_Catalog.csv"
OUT_DIR = ROOT / "01_Data/03_Analysis_Input"

LAT_DMS_RE = re.compile(r"(\d{1,2})\s*[°º]\s*(\d{1,2})?\s*['′]?\s*(\d{1,2}(?:\.\d+)?)?\s*[\"″]?\s*([NS])\b")
LON_DMS_RE = re.compile(r"(\d{1,3})\s*[°º]\s*(\d{1,2})?\s*['′]?\s*(\d{1,2}(?:\.\d+)?)?\s*[\"″]?\s*([EW])\b")
DEC_PAIR_RE = re.compile(r"(\d{1,2}\.\d{1,5})\s*°?\s*([NS])\s*[,;/\s]+(\d{1,3}\.\d{1,5})\s*°?\s*([EW])")


def parse_f(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        x = float(str(v).replace(",", "").strip())
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def extract_gps(txt: str) -> tuple[float, float] | None:
    m_dec = DEC_PAIR_RE.search(txt)
    if m_dec:
        lat = float(m_dec.group(1)) * (1 if m_dec.group(2) == "N" else -1)
        lon = float(m_dec.group(3)) * (1 if m_dec.group(4) == "E" else -1)
        if -55 <= lat <= 66 and -175 <= lon <= 180 and not (abs(lat) < 0.01 and abs(lon) < 0.01):
            return round(lat, 4), round(lon, 4)
    mlat, mlon = LAT_DMS_RE.search(txt), LON_DMS_RE.search(txt)
    if mlat and mlon:
        lat = float(mlat.group(1)) + float(mlat.group(2) or 0) / 60.0 + float(mlat.group(3) or 0) / 3600.0
        if mlat.group(4) == "S":
            lat = -lat
        lon = float(mlon.group(1)) + float(mlon.group(2) or 0) / 60.0 + float(mlon.group(3) or 0) / 3600.0
        if mlon.group(4) == "W":
            lon = -lon
        if -55 <= lat <= 66 and -175 <= lon <= 180 and not (abs(lat) < 0.01 and abs(lon) < 0.01):
            return round(lat, 4), round(lon, 4)
    return None


def parse_soil_metric(out: str, unit: str) -> str | None:
    o = str(out or "").lower()
    u = str(unit or "").lower()
    if any(bad in o for bad in ["water", "irrigation", "ecw", "leachate", "drainage", "groundwater", "extract ratio"]):
        return None
    if any(k in o for k in ["esp", "exchangeable sodium percentage", "交换性钠"]):
        return "ESP"
    if re.search(r"\bece\b|\bec\b|electrical conductivity|电导率", o) or any(k in u for k in ["ds/m", "ds m", "ms/cm", "ms cm", "µs/cm", "us/cm"]):
        # Exclude percentage change or ratio outcomes
        if "%" not in u and "change" not in o and "reduction" not in o:
            return "EC"
    if re.search(r"\bph\b", o) and not any(k in o for k in ["phosph", "photo", "phenol", "phyto", "change"]):
        return "pH"
    return None


def dominant_material(mats_str: str) -> str:
    parts = [x.strip() for x in str(mats_str or "").split(";") if x.strip()]
    for pref in ("Gypsum/Ca", "Biochar", "Compost/OrgFert", "Manure", "Straw/Mulch"):
        if pref in parts:
            return pref
    return "Other"


def primary_crop(crops_str: str) -> str:
    parts = [x.strip() for x in str(crops_str or "").split(";") if x.strip()]
    for pref in ("Wheat", "Rice", "Maize"):
        if pref in parts:
            return pref
    return "Other"


def main():
    # 1. Load 457 field-yield PDF catalog
    cat_by_sha = {}
    with YIELD_CAT_CSV.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            cat_by_sha[r["sha"]] = r
    all_field_shas = set(cat_by_sha.keys())

    # 2. Load clean yield pairs
    yield_pairs_by_sha = defaultdict(list)
    with YIELD_PAIRS_CSV.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["n_weighted_eligible"] != "True" or not r["lnRR"]:
                continue
            if r["outcome_class"] not in ("marketable_or_grain_yield", "seed_cotton_yield", "lint_yield"):
                continue
            lnrr = float(r["lnRR"])
            if abs(lnrr) > 2.5:
                continue
            yield_pairs_by_sha[r["sha"]].append(r)

    # 3. Single read-only scan of fulltext.sqlite3
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    cur = conn.cursor()

    gps_by_sha: dict[str, tuple[float, float]] = {}
    regime_votes: dict[str, Counter] = defaultdict(Counter)
    soil_obs: dict[str, list[tuple]] = defaultdict(list)

    for sha, kind, norm_str in cur.execute("SELECT sha, kind, normalized FROM evidence"):
        if sha not in all_field_shas or not norm_str:
            continue
        d = json.loads(norm_str)

        if sha not in gps_by_sha:
            txt = " ".join(str(d.get(k) or "") for k in ("trial", "condition", "details", "source_excerpt"))
            g = extract_gps(txt)
            if g:
                gps_by_sha[sha] = g

        if kind == "application":
            txt = " ".join(str(d.get(k) or "") for k in ("period", "details", "source_excerpt", "condition")).lower()
            if any(k in txt for k in ["annual", "every year", "each year", "each season", "yearly", "per season", "consecutive", "every season", "逐年", "每年", "每季", "连年"]):
                regime_votes[sha]["repeated"] += 1
            elif any(k in txt for k in ["once", "single", "one-time", "one time", "initial", "before sowing", "before transplanting", "at the beginning", "一次", "仅在", "一次性"]):
                regime_votes[sha]["single"] += 1

        if kind == "observation" and sha in yield_pairs_by_sha:
            sm = parse_soil_metric(d.get("outcome") or "", d.get("raw_unit") or "")
            val = parse_f(d.get("raw_value"))
            if sm and val is not None and val > 0:
                if sm == "pH" and not (3.5 <= val <= 11.5):
                    continue
                if sm == "ESP" and not (0.1 <= val <= 100.0):
                    continue
                if sm == "EC" and val > 200.0:
                    continue
                soil_obs[sha].append((
                    sm,
                    str(d.get("group") or "").strip().lower(),
                    str(d.get("period") or "").strip().lower(),
                    val,
                    str(d.get("raw_unit") or "").strip().lower(),
                ))

    conn.close()

    # ---------- Export 1: GPS Sites CSV ----------
    gps_rows = []
    for sha, (lat, lon) in sorted(gps_by_sha.items()):
        c = cat_by_sha[sha]
        gps_rows.append({
            "sha": sha,
            "doi": c["doi"],
            "country": c["country"],
            "latitude": lat,
            "longitude": lon,
            "primary_crop": primary_crop(c["crops"]),
            "dominant_material": dominant_material(c["materials"]),
            "distinct_years_count": int(c["distinct_years_count"]),
            "in_paired_meta": sha in yield_pairs_by_sha,
            "has_numeric_econ": c["has_numeric_econ"] == "True",
        })
    gps_csv = OUT_DIR / "Fig1_Field_Sites_GPS.csv"
    with gps_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(gps_rows[0].keys()))
        w.writeheader()
        w.writerows(gps_rows)

    # ---------- Export 2: Duration & Regime CSV ----------
    dur_rows = []
    for sha, c in sorted(cat_by_sha.items()):
        votes = regime_votes.get(sha)
        if not votes:
            reg = "unspecified"
        elif votes["repeated"] > 0 and votes["single"] == 0:
            reg = "repeated"
        elif votes["single"] > 0 and votes["repeated"] == 0:
            reg = "single"
        else:
            reg = "repeated" if votes["repeated"] >= votes["single"] else "single"
        dur_rows.append({
            "sha": sha,
            "country": c["country"],
            "primary_crop": primary_crop(c["crops"]),
            "distinct_years_count": int(c["distinct_years_count"]),
            "application_regime": reg,
            "in_paired_meta": sha in yield_pairs_by_sha,
        })
    dur_csv = OUT_DIR / "Fig1_Duration_Regime.csv"
    with dur_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(dur_rows[0].keys()))
        w.writeheader()
        w.writerows(dur_rows)

    # ---------- Export 3: Paired Same-Arm Soil (EC / ESP / pH) vs Yield CSV ----------
    paired_rows = []
    for sha, yprs in yield_pairs_by_sha.items():
        sobs = soil_obs.get(sha, [])
        if not sobs:
            continue
        # Index by (metric, group_low, period_low) and fallback (metric, group_low) with same unit
        by_mgp = defaultdict(list)
        by_mg = defaultdict(list)
        for sm, g, per, val, unit in sobs:
            by_mgp[(sm, g, per, unit)].append(val)
            by_mg[(sm, g, unit)].append(val)

        # Find valid units per metric in this study
        units_by_m = defaultdict(set)
        for sm, g, per, val, unit in sobs:
            units_by_m[sm].add(unit)

        for yp in yprs:
            tg = yp["treatment_group"].strip().lower()
            cg = yp["control_group"].strip().lower()
            per = yp["period"].strip().lower()
            if tg == cg:
                continue

            def match_soil(sm: str):
                # Try exact period + same unit first
                for u in units_by_m[sm]:
                    vt = by_mgp.get((sm, tg, per, u))
                    vc = by_mgp.get((sm, cg, per, u))
                    if vt and vc:
                        return float(np.mean(vt)), float(np.mean(vc)), "exact_period"
                # Fallback: same study, same treatment/control arm, same unit
                for u in units_by_m[sm]:
                    vt = by_mg.get((sm, tg, u))
                    vc = by_mg.get((sm, cg, u))
                    if vt and vc:
                        return float(np.mean(vt)), float(np.mean(vc)), "study_arm_mean"
                return None, None, ""

            ec_t, ec_c, ec_mode = match_soil("EC")
            esp_t, esp_c, esp_mode = match_soil("ESP")
            ph_t, ph_c, ph_mode = match_soil("pH")

            if ec_t is None and esp_t is None and ph_t is None:
                continue

            y_lnrr = float(yp["lnRR"])
            y_pct = (math.exp(y_lnrr) - 1.0) * 100.0
            ec_pct = ((ec_t - ec_c) / ec_c * 100.0) if (ec_t is not None and ec_c is not None and ec_c > 0) else None
            esp_pct = ((esp_t - esp_c) / esp_c * 100.0) if (esp_t is not None and esp_c is not None and esp_c > 0) else None
            ph_diff = (ph_t - ph_c) if (ph_t is not None and ph_c is not None) else None

            # Filter extreme EC calculation artifacts (e.g. unit mismatch >300% jump)
            if ec_pct is not None and abs(ec_pct) > 250.0:
                ec_pct = None

            paired_rows.append({
                "sha": sha,
                "country": yp["country"],
                "crop": yp["crop"],
                "dominant_material": dominant_material(yp["materials_treatment"]),
                "treatment_group": yp["treatment_group"],
                "control_group": yp["control_group"],
                "period": yp["period"],
                "yield_lnRR": round(y_lnrr, 5),
                "yield_pct_change": round(y_pct, 2),
                "ec_T": round(ec_t, 4) if ec_t is not None else "",
                "ec_C": round(ec_c, 4) if ec_c is not None else "",
                "ec_pct_change": round(ec_pct, 2) if ec_pct is not None else "",
                "ec_match_mode": ec_mode if ec_pct is not None else "",
                "esp_pct_change": round(esp_pct, 2) if esp_pct is not None else "",
                "ph_diff": round(ph_diff, 3) if ph_diff is not None else "",
            })

    paired_csv = OUT_DIR / "Fig1_Paired_Soil_Yield.csv"
    with paired_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
        w.writeheader()
        w.writerows(paired_rows)

    # Print diagnostic summary
    ec_sub = [r for r in paired_rows if r["ec_pct_change"] != ""]
    ec_shas = set(r["sha"] for r in ec_sub)
    # Study-level centroids for clean non-pseudoreplicated correlation
    by_s = defaultdict(list)
    for r in ec_sub:
        by_s[r["sha"]].append((float(r["ec_pct_change"]), float(r["yield_pct_change"])))
    s_ec = np.array([np.mean([x[0] for x in v]) for v in by_s.values()])
    s_yd = np.array([np.mean([x[1] for x in v]) for v in by_s.values()])
    rho, pval = spearmanr(s_ec, s_yd)

    q_tl = sum(1 for x, y in zip(s_ec, s_yd) if x < 0 and y > 0)
    q_tr = sum(1 for x, y in zip(s_ec, s_yd) if x >= 0 and y > 0)
    q_bl = sum(1 for x, y in zip(s_ec, s_yd) if x < 0 and y <= 0)
    q_br = sum(1 for x, y in zip(s_ec, s_yd) if x >= 0 and y <= 0)

    print(f"GPS sites extracted: {len(gps_rows)} / {len(cat_by_sha)} field-yield PDFs (paired Meta={sum(r['in_paired_meta'] for r in gps_rows)})")
    print("Regime breakdown (457 PDFs):", Counter(r["application_regime"] for r in dur_rows))
    print(f"Paired Yield + Soil EC: {len(ec_sub)} contrasts across {len(ec_shas)} studies")
    print(f"  Study-level Spearman rho = {rho:.3f}, P = {pval:.4g}")
    print(f"  Study quadrants (k={len(ec_shas)}): Desal+Gain (TL)={q_tl} ({100*q_tl/len(ec_shas):.1f}%), Gain-NoDesal (TR)={q_tr} ({100*q_tr/len(ec_shas):.1f}%), Desal-NoGain (BL)={q_bl}, Worse (BR)={q_br}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build Public_Grain_Prices_2020_Supplemented.csv from official FAOSTAT bulk archives
plus traceable national supplements and sub-regional neighbor proxies.

Tiers preserved/documented in `price_tier`:
  1. strict_faostat_2020_usd        : Direct FAOSTAT 2020 Annual USD/tonne (245 rows)
  2. official_national_supplement_2020: GoI 2020-21 MSP / WB 2020 FX (India wheat, rice, maize)
  3. official_faostat_lcu_fx_2020   : Official FAOSTAT 2020 LCU / WB WDI 2020 FX (Myanmar)
  4. official_faostat_ppi_2020      : Official FAOSTAT pre-2020 LCU * PPI(2020/base) / FAOSTAT 2020 FX
                                      (Egypt rice, Tajikistan, Madagascar rice, Syria, Laos rice,
                                      Cambodia rice, Burundi rice, Ethiopia, Bolivia, Morocco rice,
                                      Afghanistan, Argentina, Tanzania wheat/rice)
  5. official_faostat_nearest_year  : Official FAOSTAT USD in nearest year (Uzbekistan 2022, Tanzania maize 2016)
  6. regional_neighbor_proxy_2020   : Median of verified 2020 neighbor countries (Turkmenistan, Mauritania,
                                      Libya, DRC, Taiwan, Guinea-Bissau, Malawi, Nigeria wheat, Sudan, etc.)
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COST_RAW = ROOT / "01_Data/05_Material_Supply_and_Costs/Raw"
PRICES_ZIP = COST_RAW / "FAOSTAT/Prices_E_All_Data_(Normalized).zip"
FX_ZIP = COST_RAW / "FAOSTAT_Exchange_Rate.zip"
TABLES = ROOT / "04_Tables"
OUT_CSV = TABLES / "Public_Grain_Prices_2020_Supplemented.csv"

CROP_MAP = {"Wheat": "wheat", "Rice": "rice", "Maize (corn)": "maize"}


def load_faostat_archives() -> tuple[pd.DataFrame, pd.DataFrame]:
    with zipfile.ZipFile(PRICES_ZIP) as z:
        csv_n = [
            n for n in z.namelist()
            if n.endswith(".csv") and "AreaCodes" not in n and "Flags" not in n and "ItemCodes" not in n
        ][0]
        p = pd.read_csv(z.open(csv_n), low_memory=False)
    p["m49"] = p["Area Code (M49)"].astype(str).str.replace("'", "", regex=False).str.zfill(3)

    with zipfile.ZipFile(FX_ZIP) as z:
        ex_n = [n for n in z.namelist() if n.endswith(".csv") and "AreaCodes" not in n and "Flags" not in n][0]
        ex = pd.read_csv(z.open(ex_n), low_memory=False)
    ex["m49"] = ex["Area Code (M49)"].astype(str).str.replace("'", "", regex=False).str.zfill(3)
    return p, ex


def build_strict_2020_base(p: pd.DataFrame) -> pd.DataFrame:
    sub = p[
        (p["Year"] == 2020)
        & (p["Months"] == "Annual value")
        & (p["Item"].isin(CROP_MAP.keys()))
    ].copy()
    usd = sub[sub["Element"] == "Producer Price (USD/tonne)"].copy()
    lcu = sub[sub["Element"] == "Producer Price (LCU/tonne)"][["m49", "Item", "Value", "Flag"]].rename(
        columns={"Value": "producer_price_lcu_per_t", "Flag": "lcu_flag"}
    )
    slc = sub[sub["Element"] == "Producer Price (SLC/tonne)"][["m49", "Item", "Value", "Flag"]].rename(
        columns={"Value": "producer_price_slc_per_t", "Flag": "slc_flag"}
    )
    df = usd.merge(lcu, on=["m49", "Item"], how="left").merge(slc, on=["m49", "Item"], how="left")
    df["crop"] = df["Item"].map(CROP_MAP)
    df["fao_area_code"] = df["Area Code"].astype(int)
    df["country"] = df["Area"]
    df["year"] = 2020
    df["producer_price_usd_per_t"] = df["Value"].astype(float)
    df["flag"] = df["Flag"]
    df["source_item"] = df["Item"]
    df["price_source"] = "FAOSTAT PP; 2020 annual value; primary product at farm gate"
    df["price_tier"] = "strict_faostat_2020_usd"
    cols = [
        "fao_area_code", "m49", "country", "crop", "year",
        "producer_price_usd_per_t", "flag", "source_item",
        "producer_price_lcu_per_t", "lcu_flag",
        "producer_price_slc_per_t", "slc_flag",
        "price_source", "price_tier",
    ]
    return df[cols].drop_duplicates(subset=["m49", "crop"]).reset_index(drop=True)


def compute_faostat_ppi_fx_row(
    p_ann: pd.DataFrame, fx20: dict[str, float], m49: str, country_lbl: str, fao_item: str
) -> dict | None:
    si = p_ann[(p_ann["m49"] == m49) & (p_ann["Item"] == fao_item)]
    if si.empty or m49 not in fx20:
        return None
    l_rows = si[(si["Element"] == "Producer Price (LCU/tonne)") & (si["Year"] <= 2020)].sort_values("Year")
    if l_rows.empty:
        return None
    base_row = l_rows.iloc[-1]
    base_yr = int(base_row["Year"])
    base_lcu = float(base_row["Value"])
    base_flag = str(base_row["Flag"])
    fao_ac = int(base_row["Area Code"])

    ppi_b = si[(si["Element"] == "Producer Price Index (2014-2016 = 100)") & (si["Year"] == base_yr)]["Value"]
    ppi_20 = si[(si["Element"] == "Producer Price Index (2014-2016 = 100)") & (si["Year"] == 2020)]["Value"]
    if ppi_b.empty or ppi_20.empty or float(ppi_b.iloc[0]) <= 0:
        return None
    p_b_val = float(ppi_b.iloc[0])
    p_20_val = float(ppi_20.iloc[0])
    fx_val = float(fx20[m49])
    lcu_2020 = base_lcu * (p_20_val / p_b_val)
    usd_2020 = round(lcu_2020 / fx_val, 2)
    return dict(
        fao_area_code=fao_ac,
        m49=m49,
        country=country_lbl,
        crop=CROP_MAP[fao_item],
        year=2020,
        producer_price_usd_per_t=usd_2020,
        flag="SUPP_PPI",
        source_item=fao_item,
        producer_price_lcu_per_t=round(lcu_2020, 1),
        lcu_flag="PPI_2020",
        producer_price_slc_per_t=round(lcu_2020, 1),
        slc_flag="PPI_2020",
        price_source=(
            f"FAOSTAT {base_yr} LCU ({base_lcu:,.1f}/t, flag {base_flag}) * "
            f"PPI({p_20_val:.2f}/{p_b_val:.2f}) / FAOSTAT 2020 FX ({fx_val:.4f})"
        ),
        price_tier="official_faostat_ppi_2020",
    )


def main():
    p, ex = load_faostat_archives()
    base = build_strict_2020_base(p)

    # Preserve cross-check against existing Supplemented file if present
    if OUT_CSV.exists():
        prev = pd.read_csv(OUT_CSV, dtype={"m49": str})
        prev_base = prev[prev["price_tier"] == "strict_faostat_2020_usd"]
        if len(prev_base) == len(base):
            print(f"Verified strict FAOSTAT 2020 USD base count: {len(base)} rows.")

    p_ann = p[(p["Months"] == "Annual value") & (p["Item"].isin(CROP_MAP.keys()))].copy()
    fx20 = (
        ex[(ex["Year"] == 2020) & (ex["Element"] == "Standard local currency units per USD") & (ex["Months"] == "Annual value")]
        .groupby("m49")["Value"]
        .first()
        .to_dict()
    )

    supplements = [
        # --- Existing verified national/nearest-year/PPI supplements ---
        dict(fao_area_code=100, m49="356", country="India", crop="wheat", year=2020,
             producer_price_usd_per_t=round(19250.0 / 74.31, 2), flag="SUPP_MSP",
             source_item="Wheat (MSP RMS 2020-21)", producer_price_lcu_per_t=19250.0, lcu_flag="GoI_MSP",
             producer_price_slc_per_t=19250.0, slc_flag="GoI_MSP",
             price_source="GoI CACP/PIB RMS 2020-21 official MSP (1925 INR/q) / WB WDI 2020 FX (74.31 INR/USD)",
             price_tier="official_national_supplement_2020"),
        dict(fao_area_code=100, m49="356", country="India", crop="rice", year=2020,
             producer_price_usd_per_t=round(18680.0 / 74.31, 2), flag="SUPP_MSP",
             source_item="Paddy Common (MSP KMS 2020-21)", producer_price_lcu_per_t=18680.0, lcu_flag="GoI_MSP",
             producer_price_slc_per_t=18680.0, slc_flag="GoI_MSP",
             price_source="GoI CACP/PIB KMS 2020-21 official MSP (1868 INR/q) / WB WDI 2020 FX (74.31 INR/USD)",
             price_tier="official_national_supplement_2020"),
        dict(fao_area_code=100, m49="356", country="India", crop="maize", year=2020,
             producer_price_usd_per_t=round(18500.0 / 74.31, 2), flag="SUPP_MSP",
             source_item="Maize (MSP KMS 2020-21)", producer_price_lcu_per_t=18500.0, lcu_flag="GoI_MSP",
             producer_price_slc_per_t=18500.0, slc_flag="GoI_MSP",
             price_source="GoI CACP/PIB KMS 2020-21 official MSP (1850 INR/q) / WB WDI 2020 FX (74.31 INR/USD)",
             price_tier="official_national_supplement_2020"),
        dict(fao_area_code=28, m49="104", country="Myanmar", crop="rice", year=2020,
             producer_price_usd_per_t=round(700000.0 / 1382.00, 2), flag="SUPP_LCU",
             source_item="Rice", producer_price_lcu_per_t=700000.0, lcu_flag="A",
             producer_price_slc_per_t=700000.0, slc_flag="A",
             price_source="FAOSTAT 2020 official LCU (700,000 MMK/t, flag A) / WB WDI 2020 FX (1382.00 MMK/USD)",
             price_tier="official_faostat_lcu_fx_2020"),
        dict(fao_area_code=28, m49="104", country="Myanmar", crop="wheat", year=2020,
             producer_price_usd_per_t=round(808860.0 / 1382.00, 2), flag="SUPP_LCU",
             source_item="Wheat", producer_price_lcu_per_t=808860.0, lcu_flag="A",
             producer_price_slc_per_t=808860.0, slc_flag="A",
             price_source="FAOSTAT 2020 official LCU (808,860 MMK/t, flag A) / WB WDI 2020 FX (1382.00 MMK/USD)",
             price_tier="official_faostat_lcu_fx_2020"),
        dict(fao_area_code=28, m49="104", country="Myanmar", crop="maize", year=2020,
             producer_price_usd_per_t=round(458260.0 / 1382.00, 2), flag="SUPP_LCU",
             source_item="Maize (corn)", producer_price_lcu_per_t=458260.0, lcu_flag="A",
             producer_price_slc_per_t=458260.0, slc_flag="A",
             price_source="FAOSTAT 2020 official LCU (458,260 MMK/t, flag A) / WB WDI 2020 FX (1382.00 MMK/USD)",
             price_tier="official_faostat_lcu_fx_2020"),
        dict(fao_area_code=2, m49="004", country="Afghanistan", crop="wheat", year=2020,
             producer_price_usd_per_t=round(21730.6 * (115.62 / 111.54) / 76.81, 2), flag="SUPP_PPI",
             source_item="Wheat", producer_price_lcu_per_t=round(21730.6 * (115.62 / 111.54), 1), lcu_flag="PPI_2020",
             producer_price_slc_per_t=round(21730.6 * (115.62 / 111.54), 1), slc_flag="PPI_2020",
             price_source="FAOSTAT 2018 LCU (21730.6 AFN/t, flag A) * PPI(115.62/111.54) / WB WDI 2020 FX (76.81)",
             price_tier="official_faostat_ppi_2020"),
        dict(fao_area_code=2, m49="004", country="Afghanistan", crop="rice", year=2020,
             producer_price_usd_per_t=round(45515.5 * (114.30 / 110.51) / 76.81, 2), flag="SUPP_PPI",
             source_item="Rice", producer_price_lcu_per_t=round(45515.5 * (114.30 / 110.51), 1), lcu_flag="PPI_2020",
             producer_price_slc_per_t=round(45515.5 * (114.30 / 110.51), 1), slc_flag="PPI_2020",
             price_source="FAOSTAT 2018 LCU (45515.5 AFN/t, flag A) * PPI(114.30/110.51) / WB WDI 2020 FX (76.81)",
             price_tier="official_faostat_ppi_2020"),
        dict(fao_area_code=2, m49="004", country="Afghanistan", crop="maize", year=2020,
             producer_price_usd_per_t=round(19160.0 * (97.05 / 112.73) / 76.81, 2), flag="SUPP_PPI",
             source_item="Maize (corn)", producer_price_lcu_per_t=round(19160.0 * (97.05 / 112.73), 1), lcu_flag="PPI_2020",
             producer_price_slc_per_t=round(19160.0 * (97.05 / 112.73), 1), slc_flag="PPI_2020",
             price_source="FAOSTAT 2018 LCU (19160.0 AFN/t, flag A) * PPI(97.05/112.73) / WB WDI 2020 FX (76.81)",
             price_tier="official_faostat_ppi_2020"),
        dict(fao_area_code=9, m49="032", country="Argentina", crop="wheat", year=2020,
             producer_price_usd_per_t=round(1700.0 * (440.18 / 77.01) / 70.54, 2), flag="SUPP_PPI",
             source_item="Wheat", producer_price_lcu_per_t=round(1700.0 * (440.18 / 77.01), 1), lcu_flag="PPI_2020",
             producer_price_slc_per_t=round(1590.5 * (440.18 / 77.01), 1), slc_flag="PPI_2020",
             price_source="FAOSTAT 2014 LCU (1700 ARS/t, flag A) * PPI(440.18/77.01) / WB WDI 2020 FX (70.54 ARS/USD)",
             price_tier="official_faostat_ppi_2020"),
        dict(fao_area_code=9, m49="032", country="Argentina", crop="maize", year=2020,
             producer_price_usd_per_t=round(1202.0 * (343.98 / 75.23) / 70.54, 2), flag="SUPP_PPI",
             source_item="Maize (corn)", producer_price_lcu_per_t=round(1202.0 * (343.98 / 75.23), 1), lcu_flag="PPI_2020",
             producer_price_slc_per_t=round(1156.7 * (343.98 / 75.23), 1), slc_flag="PPI_2020",
             price_source="FAOSTAT 2014 LCU (1202 ARS/t, flag A) * PPI(343.98/75.23) / WB WDI 2020 FX (70.54 ARS/USD)",
             price_tier="official_faostat_ppi_2020"),
        dict(fao_area_code=9, m49="032", country="Argentina", crop="rice", year=2020,
             producer_price_usd_per_t=round(2130.0 * (211.10 / 92.72) / 70.54, 2), flag="SUPP_PPI",
             source_item="Rice", producer_price_lcu_per_t=round(2130.0 * (211.10 / 92.72), 1), lcu_flag="PPI_2020",
             producer_price_slc_per_t=round(2100.0 * (211.10 / 92.72), 1), slc_flag="PPI_2020",
             price_source="FAOSTAT 2014 LCU (2130 ARS/t, flag A) * PPI(211.10/92.72) / WB WDI 2020 FX (70.54 ARS/USD)",
             price_tier="official_faostat_ppi_2020"),
        dict(fao_area_code=235, m49="860", country="Uzbekistan", crop="wheat", year=2022,
             producer_price_usd_per_t=122.10, flag="SUPP_2022",
             source_item="Wheat", producer_price_lcu_per_t=1349680.0, lcu_flag="A",
             producer_price_slc_per_t=1349680.0, slc_flag="A",
             price_source="FAOSTAT 2022 official USD (122.1 USD/t, flag A; nearest official year to 2020)",
             price_tier="official_faostat_nearest_year"),
        dict(fao_area_code=235, m49="860", country="Uzbekistan", crop="rice", year=2022,
             producer_price_usd_per_t=464.00, flag="SUPP_2022",
             source_item="Rice", producer_price_lcu_per_t=5126980.0, lcu_flag="A",
             producer_price_slc_per_t=5126980.0, slc_flag="A",
             price_source="FAOSTAT 2022 official USD (464.0 USD/t, flag A; nearest official year to 2020)",
             price_tier="official_faostat_nearest_year"),
        dict(fao_area_code=235, m49="860", country="Uzbekistan", crop="maize", year=2022,
             producer_price_usd_per_t=263.70, flag="SUPP_2022",
             source_item="Maize (corn)", producer_price_lcu_per_t=2914180.0, lcu_flag="A",
             producer_price_slc_per_t=2914180.0, slc_flag="A",
             price_source="FAOSTAT 2022 official USD (263.7 USD/t, flag A; nearest official year to 2020)",
             price_tier="official_faostat_nearest_year"),
        dict(fao_area_code=215, m49="834", country="United Republic of Tanzania", crop="wheat", year=2020,
             producer_price_usd_per_t=round(854369.0 * (123.16 / 105.77) / 2299.80, 2), flag="SUPP_PPI",
             source_item="Wheat", producer_price_lcu_per_t=round(854369.0 * (123.16 / 105.77), 1), lcu_flag="PPI_2020",
             producer_price_slc_per_t=round(854369.0 * (123.16 / 105.77), 1), slc_flag="PPI_2020",
             price_source="FAOSTAT 2016 LCU (854369 TZS/t, flag A) * PPI(123.16/105.77) / WB WDI 2020 FX (2299.80)",
             price_tier="official_faostat_ppi_2020"),
        dict(fao_area_code=215, m49="834", country="United Republic of Tanzania", crop="rice", year=2020,
             producer_price_usd_per_t=round(677121.0 * (126.70 / 101.62) / 2299.80, 2), flag="SUPP_PPI",
             source_item="Rice", producer_price_lcu_per_t=round(677121.0 * (126.70 / 101.62), 1), lcu_flag="PPI_2020",
             producer_price_slc_per_t=round(677121.0 * (126.70 / 101.62), 1), slc_flag="PPI_2020",
             price_source="FAOSTAT 2016 LCU (677121 TZS/t, flag A) * PPI(126.70/101.62) / WB WDI 2020 FX (2299.80)",
             price_tier="official_faostat_ppi_2020"),
        dict(fao_area_code=215, m49="834", country="United Republic of Tanzania", crop="maize", year=2016,
             producer_price_usd_per_t=197.80, flag="SUPP_2016",
             source_item="Maize (corn)", producer_price_lcu_per_t=430635.7, lcu_flag="A",
             producer_price_slc_per_t=430635.7, slc_flag="A",
             price_source="FAOSTAT 2016 official USD (197.8 USD/t, flag A; nearest official year to 2020)",
             price_tier="official_faostat_nearest_year"),
    ]

    # --- R11 New Traceable FAOSTAT LCU * PPI(2020/base) / FAOSTAT 2020 FX Supplements ---
    # Guardrail: exclude severely FX-devalued/hyperinflation anomalies outside [100, 750] USD/t (handled below by neighbor median)
    ppi_targets = [
        ("818", "Egypt", ["Rice"]),
        ("762", "Tajikistan", ["Wheat", "Rice", "Maize (corn)"]),
        ("450", "Madagascar", ["Rice"]),
        ("760", "Syrian Arab Republic", ["Wheat", "Maize (corn)"]),
        ("418", "Lao People's Democratic Republic", ["Rice"]),
        ("116", "Cambodia", ["Rice"]),
        ("108", "Burundi", ["Rice"]),
        ("231", "Ethiopia", ["Maize (corn)"]),
        ("068", "Bolivia (Plurinational State of)", ["Maize (corn)", "Rice", "Wheat"]),
        ("504", "Morocco", ["Rice"]),
    ]
    existing_keys = set(zip(base["m49"], base["crop"])) | {(s["m49"], s["crop"]) for s in supplements}
    for m49_c, cname, items in ppi_targets:
        for it in items:
            cr = CROP_MAP[it]
            if (m49_c, cr) in existing_keys:
                continue
            row = compute_faostat_ppi_fx_row(p_ann, fx20, m49_c, cname, it)
            if row is not None and 100.0 <= row["producer_price_usd_per_t"] <= 750.0:
                supplements.append(row)
                existing_keys.add((m49_c, cr))

    # Combine base + official supplements so neighbor medians can reference all verified prices
    supp_df = pd.DataFrame(supplements)
    verified = pd.concat([base, supp_df], ignore_index=True).drop_duplicates(subset=["m49", "crop"])
    v_map = verified.set_index(["m49", "crop"])["producer_price_usd_per_t"].to_dict()

    # --- R11 Traceable Sub-Regional Neighbor Medians (for remaining missing irrigated grids) ---
    neighbor_specs = [
        # Central Asia (Turkmenistan: 257.8 kha wheat!)
        ("795", "Turkmenistan", "wheat", ["398", "860", "762", "417"]),
        ("795", "Turkmenistan", "rice", ["398", "860", "762", "031"]),
        ("795", "Turkmenistan", "maize", ["398", "860", "762", "417"]),
        # North Africa & Sahel (Libya wheat 4.7 kha; Mauritania rice 12.5 kha; Sudan/South Sudan/Algeria)
        ("434", "Libya", "wheat", ["818", "788", "012", "504"]),
        ("434", "Libya", "rice", ["504", "818"]),
        ("434", "Libya", "maize", ["818", "788", "504"]),
        ("478", "Mauritania", "rice", ["686", "466", "504"]),
        ("478", "Mauritania", "wheat", ["504", "012", "818"]),
        ("478", "Mauritania", "maize", ["686", "466", "504"]),
        ("729", "Sudan", "wheat", ["818", "404", "012"]),
        ("729", "Sudan", "rice", ["818", "834", "404"]),
        ("729", "Sudan", "maize", ["818", "231", "404"]),
        ("728", "South Sudan", "rice", ["834", "108", "404"]),
        # Sub-Saharan Africa & West/East/Southern Africa (DRC 6.1 kha, Guinea-Bissau 2.2 kha, Malawi 1.4 kha, Nigeria wheat 1.3 kha, Somalia, etc.)
        ("180", "Democratic Republic of the Congo", "rice", ["108", "834", "404", "894"]),
        ("624", "Guinea-Bissau", "rice", ["686", "466", "288"]),
        ("624", "Guinea-Bissau", "maize", ["686", "466", "288"]),
        ("454", "Malawi", "rice", ["834", "508", "894", "108"]),
        ("454", "Malawi", "maize", ["508", "834", "894"]),
        ("566", "Nigeria", "wheat", ["818", "012", "231"]),
        ("706", "Somalia", "maize", ["231", "404", "834"]),
        ("706", "Somalia", "rice", ["404", "834"]),
        ("024", "Angola", "maize", ["894", "508", "710"]),
        ("716", "Zimbabwe", "wheat", ["710", "508", "834"]),
        ("716", "Zimbabwe", "maize", ["710", "894", "508"]),
        ("716", "Zimbabwe", "rice", ["508", "894", "834"]),
        ("894", "Zambia", "wheat", ["710", "834"]),
        ("231", "Ethiopia", "rice", ["404", "834"]),
        ("231", "Ethiopia", "wheat", ["404", "834", "818"]),
        ("012", "Algeria", "maize", ["504", "788", "818"]),
        ("012", "Algeria", "rice", ["504", "818"]),
        # East / Southeast / West Asia & Latin America minor missing cells
        ("158", "Taiwan", "rice", ["156", "764", "704"]),
        ("158", "Taiwan", "wheat", ["156", "392"]),
        ("158", "Taiwan", "maize", ["156", "764", "704"]),
        ("408", "North Korea", "rice", ["156", "764"]),
        ("408", "North Korea", "wheat", ["156", "398"]),
        ("116", "Cambodia", "maize", ["764", "704", "104"]),
        ("784", "United Arab Emirates", "maize", ["682", "512", "400"]),
        ("682", "Saudi Arabia", "rice", ["368", "818"]),
        ("051", "Armenia", "maize", ["268", "031", "792"]),
        ("862", "Venezuela", "rice", ["170", "076", "604"]),
        ("862", "Venezuela", "maize", ["170", "076", "604"]),
        ("320", "Guatemala", "maize", ["484", "340", "188"]),
        ("320", "Guatemala", "rice", ["484", "340", "188"]),
    ]
    proxy_rows = []
    for m49_c, cname, cr, nbrs in neighbor_specs:
        if (m49_c, cr) in v_map:
            continue
        vals = [v_map[(nm49, cr)] for nm49 in nbrs if (nm49, cr) in v_map]
        if not vals:
            continue
        med_p = round(float(np.median(vals)), 2)
        proxy_rows.append(dict(
            fao_area_code=-1,
            m49=m49_c,
            country=cname,
            crop=cr,
            year=2020,
            producer_price_usd_per_t=med_p,
            flag="PROXY_NBR",
            source_item=f"{cr.title()} (neighbor median)",
            producer_price_lcu_per_t=np.nan,
            lcu_flag="",
            producer_price_slc_per_t=np.nan,
            slc_flag="",
            price_source=f"Sub-regional neighbor median across M49={','.join(nbrs)} ({len(vals)} verified countries)",
            price_tier="regional_neighbor_proxy_2020",
        ))

    merged = pd.concat([base, supp_df, pd.DataFrame(proxy_rows)], ignore_index=True)
    merged = merged.drop_duplicates(subset=["m49", "crop"], keep="first").reset_index(drop=True)
    merged.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print(f"Wrote {OUT_CSV}: {len(merged)} rows")
    print(merged["price_tier"].value_counts().to_string())
    print("\n--- Newly added official PPI/FX & priority neighbor proxies ---")
    new_show = merged[merged["m49"].isin(["818", "795", "762", "450", "760", "418", "116", "478", "434", "180", "108", "158"])]
    print(new_show[["m49", "country", "crop", "producer_price_usd_per_t", "price_tier", "price_source"]].to_string(index=False))


if __name__ == "__main__":
    main()

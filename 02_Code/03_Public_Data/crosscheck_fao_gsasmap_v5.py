#!/usr/bin/env python3
"""Depth- and Threshold-Harmonized FAO GSASmap v1.0.0 vs HWSD v2.0 Cross-Check (Global v5).

Tests how sensitive soil typology composition and calcium-pathway rankings are to an
independent global salt-affected soil map (FAO GSASmap v1.0.0 Topsoil 0-30 cm and
Subsoil 30-100 cm, harmonized on exact common-coverage pixels via area-fractional
reprojection without nearest-neighbor distortion).

Harmonized comparisons on exact GSASmap common-coverage mask (`f_valid = 1 - f_nodata`):
  1. HWSD2_0_40cm_Primary_CommonCov   : Global-v5 primary D1-D2 (0-40 cm, pH>=7.0, excl *ti/HS*)
  2. HWSD2_0_20cm_USDA_Num_CommonCov  : HWSD2 D1 (0-20 cm) strictly numeric ECe>=4, ESP>=15, pH>=7.0
  3. HWSD2_0_40cm_USDA_Num_CommonCov  : HWSD2 D1-D2 (0-40 cm) strictly numeric ECe>=4, ESP>=15, pH>=7.0
  4. GSAS_Topsoil_0_30cm_USDA         : FAO GSASmap 0-30 cm harmonized USDA thresholds (codes 3-6 / 9-11 / 7)
  5. GSAS_Topsoil_0_30cm_Inclusive    : FAO GSASmap 0-30 cm full inclusive classes (codes 2-6 / 8-11 / 7)
  6. GSAS_Profile_0_100cm_USDA        : FAO GSASmap 0-100 cm (0-30 + 30-100 cm union, codes 3-6 / 9-11 / 7)
  7. HWSD2_0_100cm_Clean_CommonCov    : HWSD2 D1-D5 (0-100 cm clean MAX, pH>=7.0) on 0-100 cm common cov.
  Plus explicit audit of GSASmap Missing / No-Data zone (`HWSD2_0_40cm_GSAS_MissingZone`).

Outputs:
  - 04_Tables/Global_v5_GSASmap_CrossCheck_Summary.csv
  - 04_Tables/Global_v5_GSASmap_WithinSoil_Pathways.csv
  - 04_Tables/Global_v5_GSASmap_Country_Coverage.csv
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_Code/03_Public_Data"))
sys.path.insert(0, str(ROOT / "02_Code/04_Economic_Model"))

import build_hwsd2_saline_sodic_typology_v5 as h5
import global_v5_bioeconomic_model as v5

RAW = ROOT / "01_Data/04_Spatial_Data/Raw"
PROC = ROOT / "01_Data/04_Spatial_Data/Processed"
TABLES = ROOT / "04_Tables"

GSAS_DIR = RAW / "FAO_GSASmap"
GSAS_TOP = GSAS_DIR / "GSAS0305km.tif"
GSAS_SUB = GSAS_DIR / "GSAS1005km.tif"


def query_hwsd2_numeric_usda(layers: list[str], ph_cut: float = 7.0) -> np.ndarray:
    """Query strictly numeric USDA ECe>=4 & ESP>=15 classification (no WRB/phase inflation)."""
    lay_sql = ",".join(f"'{l}'" for l in layers)
    con = sqlite3.connect(f"file:{h5.HWSD_SQLITE}?mode=ro", uri=True)
    q = f"""
        SELECT HWSD2_SMU_ID, SEQUENCE, MAX(SHARE) AS share,
               AVG(CASE WHEN ELEC_COND >= 0 THEN ELEC_COND END) AS mean_ec,
               AVG(CASE WHEN ESP >= 0 THEN ESP END) AS mean_esp,
               AVG(CASE WHEN PH_WATER >= 0 THEN PH_WATER END) AS mean_ph,
               MAX(WRB4) AS wrb4
        FROM HWSD2_LAYERS
        WHERE LAYER IN ({lay_sql})
        GROUP BY HWSD2_SMU_ID, SEQUENCE
    """
    df = pd.read_sql_query(q, con)
    con.close()

    df["share"] = df["share"].fillna(0.0).clip(lower=0.0)
    tot = df.groupby("HWSD2_SMU_ID")["share"].transform("sum")
    df["w"] = np.where(tot > 0, df["share"] / tot, 0.0)
    wrb = df["wrb4"].fillna("").astype(str)
    is_excl = wrb.str.startswith("HS") | wrb.str.endswith("ti")
    ph_ok = df["mean_ph"].fillna(-1.0) >= ph_cut
    is_sal = (df["mean_ec"].fillna(-1.0) >= 4.0) & (~is_excl)
    is_sod = (df["mean_esp"].fillna(-1.0) >= 15.0) & ph_ok & (~is_excl)

    df["f_saline"] = np.where(is_sal & (~is_sod), df["w"], 0.0)
    df["f_sodic"] = np.where((~is_sal) & is_sod, df["w"], 0.0)
    df["f_saline_sodic"] = np.where(is_sal & is_sod, df["w"], 0.0)
    return h5.df_to_lut(df, ["f_saline", "f_sodic", "f_saline_sodic"])


def reproject_mask_to_5arcmin(
    src_arr: np.ndarray, src_tr, src_crs, dst_shape: tuple[int, int], dst_tr, dst_crs
) -> np.ndarray:
    """Exact area-fractional aggregation of binary class indicator from 0.0415-deg to 5-arcmin."""
    dst = np.zeros(dst_shape, dtype=np.float32)
    reproject(
        source=src_arr.astype(np.float32),
        destination=dst,
        src_transform=src_tr,
        src_crs=src_crs,
        dst_transform=dst_tr,
        dst_crs=dst_crs,
        resampling=Resampling.average,
    )
    return np.clip(dst.astype(np.float64), 0.0, 1.0)


def combine_gsas_profile(top_arr: np.ndarray, sub_arr: np.ndarray, usda_strict: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine 0-30 cm topsoil and aligned 30-100 cm subsoil on native 0.0415-deg grid."""
    sal_codes = [3, 4, 5, 6] if usda_strict else [2, 3, 4, 5, 6]
    sod_codes = [9, 10, 11] if usda_strict else [8, 9, 10, 11]

    t_val = (top_arr != 15) & (top_arr != 0)
    s_val = (sub_arr != 15) & (sub_arr != 0)
    p_val = t_val | s_val

    t_sal = np.isin(top_arr, sal_codes)
    s_sal = np.isin(sub_arr, sal_codes)
    t_sod = np.isin(top_arr, sod_codes)
    s_sod = np.isin(sub_arr, sod_codes)
    t_ss = (top_arr == 7)
    s_ss = (sub_arr == 7)

    any_sal = t_sal | s_sal
    any_sod = t_sod | s_sod
    any_ss = t_ss | s_ss | (any_sal & any_sod)

    p_ss = any_ss & p_val
    p_sal = any_sal & (~p_ss) & (~any_sod) & p_val
    p_sod = any_sod & (~p_ss) & (~any_sal) & p_val
    return p_sal, p_sod, p_ss, p_val


def build_variant_05deg_base(
    f_sal: np.ndarray,
    f_sod: np.ndarray,
    f_ss: np.ndarray,
    cov_mask: np.ndarray,
    crop_tensors: dict,
    flat_grid: np.ndarray,
    flat_cid: np.ndarray,
    country_meta: dict,
    hwsd_cond: dict,
    prices: pd.DataFrame,
    ct_idx: pd.DataFrame,
    gr_global_med: float,
) -> pd.DataFrame:
    """Build Global-v5 0.5-deg LP base table for a given soil classification + coverage weight."""
    w_sal = (f_sal * cov_mask).ravel()
    w_sod = (f_sod * cov_mask).ravel()
    w_ss = (f_ss * cov_mask).ravel()

    typ_weights = {"saline": w_sal, "sodic": w_sod, "saline_sodic": w_ss}
    rows = []
    for _, crop_name in h5.CROPS:
        for _, sys_name in h5.SYS:
            area_a, area_h, prod_p = crop_tensors[(crop_name, sys_name)]
            for stype, w_vec in typ_weights.items():
                a_sub = area_a * w_vec
                mask = a_sub > 1e-6
                if not np.any(mask):
                    continue
                a_m = a_sub[mask]
                is_sod_type = stype != "saline"
                # Inherit HWSD2 pixel physical properties (drainage/calcareous/gypsic/GR)
                gr_px = np.where(
                    hwsd_cond["gr"][mask] > 0.01,
                    hwsd_cond["gr"][mask],
                    np.where(hwsd_cond["gyp"][mask] >= 0.999, 0.0, gr_global_med),
                )
                df_tmp = pd.DataFrame({
                    "grid_id": flat_grid[mask],
                    "country_id": flat_cid[mask],
                    "background_physical_ha": a_m,
                    "background_harvested_ha": area_h[mask] * w_vec[mask],
                    "background_production_t": prod_p[mask] * w_vec[mask],
                    "native_gypsic_ha": a_m * (hwsd_cond["gyp"][mask] if is_sod_type else 0.0),
                    "calcareous_ha": a_m * hwsd_cond["calc"][mask],
                    "poor_drain_ha": a_m * hwsd_cond["pd"][mask],
                    "gr_pure_t_sum": a_m * (gr_px if is_sod_type else 0.0),
                })
                agg = df_tmp.groupby(["grid_id", "country_id"], as_index=False).sum()
                agg["crop"] = crop_name
                agg["system"] = sys_name
                agg["soil_type"] = stype
                rows.append(agg)

    base = pd.concat(rows, ignore_index=True)
    base["longitude"] = -180.0 + ((base["grid_id"] % 720) + 0.5) * 0.5
    base["latitude"] = 90.0 - ((base["grid_id"] // 720) + 0.5) * 0.5
    base["country"] = base["country_id"].map(lambda k: country_meta[k][0])
    base["m49"] = base["country_id"].map(lambda k: country_meta[k][1])
    base["background_yield_t_ha"] = np.where(
        base["background_harvested_ha"] > 1e-6,
        base["background_production_t"] / base["background_harvested_ha"],
        0.0,
    )
    base["background_production_t_per_physical_ha"] = np.minimum(
        base["background_production_t"] / base["background_physical_ha"],
        base["background_yield_t_ha"] * 2.0,
    )
    a_safe = np.maximum(base["background_physical_ha"], 1e-9)
    base["native_gypsic_frac"] = np.clip(base["native_gypsic_ha"] / a_safe, 0.0, 1.0)
    base["calcareous_frac"] = np.clip(base["calcareous_ha"] / a_safe, 0.0, 1.0)
    base["poor_drain_frac"] = np.clip(base["poor_drain_ha"] / a_safe, 0.0, 1.0)
    base["stoich_gr_pure_t_ha"] = np.round(base["gr_pure_t_sum"] / a_safe, 3)
    base = base.drop(columns=["gr_pure_t_sum"])

    base = base.merge(
        prices[["m49", "crop", "producer_price_usd_per_t", "price_tier"]],
        on=["m49", "crop"],
        how="left",
        validate="many_to_one",
    )
    base = base.merge(
        ct_idx[[
            "m49", "ISO_A3_EH", "labor_logistics_mult", "tradable_mat_mult", "feedstock_opp_mult",
            "water_stress_pct", "water_avail_national", "gypsum_6yr_cap_Mt", "is_high_fodder_region",
        ]],
        on="m49",
        how="left",
        validate="many_to_one",
    )
    for col, val in [
        ("labor_logistics_mult", 1.0), ("tradable_mat_mult", 1.0), ("feedstock_opp_mult", 1.0),
        ("water_stress_pct", 50.0), ("water_avail_national", 0.64),
        ("gypsum_6yr_cap_Mt", v5.DEFAULT_GYPSUM_6YR_CAP_MT), ("is_high_fodder_region", False),
    ]:
        base[col] = base[col].fillna(val)
    base = base.reset_index(drop=True)
    base["base_row_id"] = np.arange(len(base), dtype=np.int32)
    base = v5.attach_climate_and_hydrology(base)
    return base


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    print("1. Loading GSASmap v1.0.0 Topsoil (0-30 cm) & Subsoil (30-100 cm)...", flush=True)
    with rasterio.open(GSAS_TOP) as gtop:
        top_arr = gtop.read(1)
        top_tr, top_crs, top_shape = gtop.transform, gtop.crs, (gtop.height, gtop.width)

    sub_aligned = np.full(top_shape, 15, dtype=np.uint8)
    with rasterio.open(GSAS_SUB) as gsub:
        reproject(
            source=rasterio.band(gsub, 1),
            destination=sub_aligned,
            src_transform=gsub.transform,
            src_crs=gsub.crs,
            dst_transform=top_tr,
            dst_crs=top_crs,
            resampling=Resampling.nearest,
            src_nodata=15,
            dst_nodata=15,
        )

    with rasterio.open(PROC / "HWSD2_Rootzone40_v5_5arcmin.tif") as hsrc:
        h5_shape = (hsrc.height, hsrc.width)
        h5_tr, h5_crs = hsrc.transform, hsrc.crs
        h_sal, h_sod, h_ss, h_tot, h_sgy2, h_calc2, h_spd, h_wgr = [
            hsrc.read(i).astype(np.float64) for i in range(1, 9)
        ]

    # Exact fractional aggregation of GSASmap classes to 5-arcmin MapSPAM grid
    print("2. Aggregating GSASmap fractional classes onto 5-arcmin grid...", flush=True)
    top_valid_src = (top_arr != 15) & (top_arr != 0)
    f_top_valid = reproject_mask_to_5arcmin(top_valid_src, top_tr, top_crs, h5_shape, h5_tr, h5_crs)
    f_top_miss = np.clip(1.0 - f_top_valid, 0.0, 1.0)

    # Topsoil USDA-harmonized (ECe>=4 -> 3..6; ESP>=15 -> 9..11; Saline-Sodic -> 7)
    gs_top_usda_sal = reproject_mask_to_5arcmin(np.isin(top_arr, [3, 4, 5, 6]), top_tr, top_crs, h5_shape, h5_tr, h5_crs)
    gs_top_usda_sod = reproject_mask_to_5arcmin(np.isin(top_arr, [9, 10, 11]), top_tr, top_crs, h5_shape, h5_tr, h5_crs)
    gs_top_usda_ss = reproject_mask_to_5arcmin(top_arr == 7, top_tr, top_crs, h5_shape, h5_tr, h5_crs)

    # Topsoil full inclusive (ECe>=2 -> 2..6; ESP>=6 -> 8..11; Saline-Sodic -> 7)
    gs_top_incl_sal = reproject_mask_to_5arcmin(np.isin(top_arr, [2, 3, 4, 5, 6]), top_tr, top_crs, h5_shape, h5_tr, h5_crs)
    gs_top_incl_sod = reproject_mask_to_5arcmin(np.isin(top_arr, [8, 9, 10, 11]), top_tr, top_crs, h5_shape, h5_tr, h5_crs)
    gs_top_incl_ss = gs_top_usda_ss

    # Profile 0-100 cm USDA-harmonized
    p_sal_s, p_sod_s, p_ss_s, p_val_s = combine_gsas_profile(top_arr, sub_aligned, usda_strict=True)
    f_prof_valid = reproject_mask_to_5arcmin(p_val_s, top_tr, top_crs, h5_shape, h5_tr, h5_crs)
    gs_prof_usda_sal = reproject_mask_to_5arcmin(p_sal_s, top_tr, top_crs, h5_shape, h5_tr, h5_crs)
    gs_prof_usda_sod = reproject_mask_to_5arcmin(p_sod_s, top_tr, top_crs, h5_shape, h5_tr, h5_crs)
    gs_prof_usda_ss = reproject_mask_to_5arcmin(p_ss_s, top_tr, top_crs, h5_shape, h5_tr, h5_crs)

    # Normalize within f_valid so f_sal + f_sod + f_ss + f_none == 1 inside valid domain
    def _norm_on_valid(fs: np.ndarray, fd: np.ndarray, fss: np.ndarray, fv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v_safe = np.maximum(fv, 1e-9)
        s = np.where(fv > 1e-6, fs / v_safe, 0.0)
        d = np.where(fv > 1e-6, fd / v_safe, 0.0)
        ss = np.where(fv > 1e-6, fss / v_safe, 0.0)
        tot = s + d + ss
        sc = np.where(tot > 1.0, 1.0 / np.maximum(tot, 1e-9), 1.0)
        return s * sc, d * sc, ss * sc

    gs_top_usda_sal, gs_top_usda_sod, gs_top_usda_ss = _norm_on_valid(gs_top_usda_sal, gs_top_usda_sod, gs_top_usda_ss, f_top_valid)
    gs_top_incl_sal, gs_top_incl_sod, gs_top_incl_ss = _norm_on_valid(gs_top_incl_sal, gs_top_incl_sod, gs_top_incl_ss, f_top_valid)
    gs_prof_usda_sal, gs_prof_usda_sod, gs_prof_usda_ss = _norm_on_valid(gs_prof_usda_sal, gs_prof_usda_sod, gs_prof_usda_ss, f_prof_valid)

    # Query HWSD2 strict numeric USDA (D1 0-20 cm & D1-D2 0-40 cm) and D1-D5 clean 0-100 cm
    print("3. Querying HWSD2 depth/threshold variants (D1, D1-D2 numeric USDA, D1-D5 clean)...", flush=True)
    lut_d1_num = query_hwsd2_numeric_usda(["D1"], ph_cut=7.0)
    lut_d12_num = query_hwsd2_numeric_usda(["D1", "D2"], ph_cut=7.0)
    lut_d15_clean = h5.df_to_lut(
        h5.query_smu_components(["D1", "D2", "D3", "D4", "D5"], ph_cut=7.0, excl_acid_org=True, strict_phase11=True, agg_mode="max"),
        ["f_saline", "f_sodic", "f_saline_sodic"],
    )
    arr_d1_num, arr_d12_num, arr_d15_clean = h5.aggregate_luts_single_pass([lut_d1_num, lut_d12_num, lut_d15_clean])

    # Load MapSPAM 2020 3-cereal tensors & country grid
    print("4. Loading MapSPAM 2020 tensors & model inputs...", flush=True)
    crop_tensors = {}
    irr_tot_mapspam = np.zeros(h5_shape, dtype=np.float64)
    for crop_code, crop_name in h5.CROPS:
        for sys_code, sys_name in h5.SYS:
            with rasterio.open(RAW / f"SPAM2020/spam2020_V2r2_global_A_{crop_code}_{sys_code}.tif") as ds:
                aa = ds.read(1, masked=True).filled(0).astype(np.float64).ravel()
            with rasterio.open(RAW / f"SPAM2020/spam2020_V2r2_global_H_{crop_code}_{sys_code}.tif") as ds:
                ah = ds.read(1, masked=True).filled(0).astype(np.float64).ravel()
            with rasterio.open(RAW / f"SPAM2020/spam2020_V2r2_global_P_{crop_code}_{sys_code}.tif") as ds:
                pp = ds.read(1, masked=True).filled(0).astype(np.float64).ravel()
            crop_tensors[(crop_name, sys_name)] = (aa, ah, pp)
            if sys_name == "irrigated":
                irr_tot_mapspam += aa.reshape(h5_shape)

    world = gpd.read_file(RAW / "Natural_Earth/ne_110m_admin_0_countries.shp")
    cgrid = rasterize(
        [(geom, i + 1) for i, geom in enumerate(world.geometry)],
        out_shape=h5_shape,
        transform=h5_tr,
        fill=0,
        dtype="uint16",
    )
    cgrid = h5.snap_coastal_countries(cgrid, max_dist_px=6.0)
    country_meta = {0: ("Unassigned", "000")}
    for i, row in world.iterrows():
        code = str(row.ISO_N3_EH)
        country_meta[i + 1] = (row.ADMIN, code.zfill(3) if code.isdigit() else "000")

    r05 = (np.arange(h5_shape[0]) // 6)[:, None]
    c05 = (np.arange(h5_shape[1]) // 6)[None, :]
    flat_grid = (r05 * 720 + c05).astype(np.int32).ravel()
    flat_cid = cgrid.ravel().astype(np.int32)

    flat_tot = h_tot.ravel()
    flat_sod_all = (h_sod + h_ss).ravel()
    hwsd_cond = {
        "pd": np.where(flat_tot > 1e-9, np.clip(h_spd.ravel() / np.maximum(flat_tot, 1e-9), 0.0, 1.0), 0.0),
        "calc": np.where(flat_tot > 1e-9, np.clip(h_calc2.ravel() / np.maximum(flat_tot, 1e-9), 0.0, 1.0), 0.0),
        "gyp": np.where(flat_sod_all > 1e-9, np.clip(h_sgy2.ravel() / np.maximum(flat_sod_all, 1e-9), 0.0, 1.0), 0.0),
        "gr": np.where(flat_sod_all > 1e-9, h_wgr.ravel() / np.maximum(flat_sod_all, 1e-9), 0.0),
    }
    # Global weighted median pure GR on HWSD2 irrigated sodic pixels
    gr_pos_m = (irr_tot_mapspam.ravel() * flat_sod_all > 1e-6) & (hwsd_cond["gr"] > 0.01)
    gr_global_med = float(v5.weighted_median(hwsd_cond["gr"][gr_pos_m], (irr_tot_mapspam.ravel() * flat_sod_all)[gr_pos_m]))

    prices = pd.read_csv(TABLES / "Public_Grain_Prices_2020_Supplemented.csv", dtype={"m49": str})
    ct_idx = v5.build_country_cost_water_table()
    v1_cfg = json.loads(v5.V1_SCENARIO_JSON.read_text())
    p_base = dict(next(c for c in v1_cfg["cases"] if c["id"] == "base"))
    p_base.update({
        "tier": "base",
        "discount_rate": v1_cfg["discount_rate"],
        "quote_markup": v1_cfg["quote_markup"],
        "extra_harvest_cost_usd_t": v1_cfg["extra_harvest_cost_usd_t"],
        "field_transfer_factor": 0.85,
        "gypsum_purity": 0.85,
        "gypsum_dissolve_m3_per_t": 400.0,
        "water_pump_usd_m3": 0.015,
        "straw_starter_n_kg_ha": 35.0,
        "n_price_usd_kg": 0.75,
    })
    cb = next(c["crop_collectable"] for c in v1_cfg["cases"] if c["id"] == "base")
    cdf = next(c["crop_dry_fraction"] for c in v1_cfg["cases"] if c["id"] == "base")
    mb = next(c["manure_collectable"] for c in v1_cfg["cases"] if c["id"] == "base")
    resource = pd.read_csv(TABLES / "Global_Country_Resource_Pools_2020.csv", dtype={"m49": str})
    meta = v5.load_v5_meta_responses()
    meta_ls = v5.load_coapp_subgroup_meta(meta, "Crop_Livestock_Manure_Only")

    # Country-level coverage diagnostics (top 20 HWSD2 irrigated salt-affected countries)
    print("5. Building country coverage table...", flush=True)
    sub_valid_5 = reproject_mask_to_5arcmin((sub_aligned != 15) & (sub_aligned != 0), top_tr, top_crs, h5_shape, h5_tr, h5_crs)
    gs_sub_usda_sod_tot = reproject_mask_to_5arcmin(np.isin(sub_aligned, [7, 9, 10, 11]), top_tr, top_crs, h5_shape, h5_tr, h5_crs)
    gs_sub_usda_sal = reproject_mask_to_5arcmin(np.isin(sub_aligned, [3, 4, 5, 6]), top_tr, top_crs, h5_shape, h5_tr, h5_crs)

    cov_rows = []
    for i, row in world.iterrows():
        m = cgrid == (i + 1)
        a_i = irr_tot_mapspam[m]
        h_salt = float((a_i * h_tot[m]).sum()) / 1e6
        if h_salt < 0.01 and float(a_i.sum()) < 1e5:
            continue
        tot_irr_mha = float(a_i.sum()) / 1e6
        if tot_irr_mha <= 1e-4:
            continue
        fv_top = f_top_valid[m]
        fv_prof = f_prof_valid[m]
        h_salt_com = float((a_i * fv_top * h_tot[m]).sum()) / 1e6
        h_sod_com = float((a_i * fv_top * (h_sod[m] + h_ss[m])).sum()) / 1e6
        g_top_sal = float((a_i * fv_top * gs_top_usda_sal[m]).sum()) / 1e6
        g_top_sod = float((a_i * fv_top * (gs_top_usda_sod[m] + gs_top_usda_ss[m])).sum()) / 1e6
        g_prof_sod = float((a_i * fv_prof * (gs_prof_usda_sod[m] + gs_prof_usda_ss[m])).sum()) / 1e6
        cov_rows.append({
            "country": row.ADMIN,
            "m49": str(row.ISO_N3_EH).zfill(3) if str(row.ISO_N3_EH).isdigit() else "000",
            "irrig_3cereal_Mha": round(tot_irr_mha, 4),
            "gsas_topsoil_valid_pct": round(float((a_i * fv_top).sum()) / max(float(a_i.sum()), 1.0) * 100.0, 2),
            "gsas_profile_valid_pct": round(float((a_i * fv_prof).sum()) / max(float(a_i.sum()), 1.0) * 100.0, 2),
            "hwsd2_irrig_salt_all_Mha": round(h_salt, 4),
            "hwsd2_irrig_salt_commoncov_Mha": round(h_salt_com, 4),
            "hwsd2_irrig_salt_missingzone_Mha": round(h_salt - h_salt_com, 4),
            "hwsd2_sodic_ss_commoncov_Mha": round(h_sod_com, 4),
            "gsas_top_usda_saline_Mha": round(g_top_sal, 4),
            "gsas_top_usda_sodic_ss_Mha": round(g_top_sod, 4),
            "gsas_prof_usda_sodic_ss_Mha": round(g_prof_sod, 4),
            "gsas_sub_usda_sodic_ss_Mha": round(float((a_i * gs_sub_usda_sod_tot[m]).sum()) / 1e6, 4),
        })
    df_cov = pd.DataFrame(cov_rows).sort_values("hwsd2_irrig_salt_all_Mha", ascending=False)
    df_cov.to_csv(TABLES / "Global_v5_GSASmap_Country_Coverage.csv", index=False, encoding="utf-8-sig")

    # Harmonized LP runs
    print("6. Running harmonized Global-v5 LP across soil-map variants (strictly separated common-cov)...", flush=True)
    variants = [
        ("HWSD2_0_40cm_Primary_CommonCov",  "HWSD2 0-40 cm primary (D1-D2, pH>=7.0, GSAS Topsoil common cov.)", h_sal, h_sod, h_ss, f_top_valid, "GSAS_Topsoil_Valid"),
        ("HWSD2_0_20cm_USDA_Num_CommonCov", "HWSD2 0-20 cm strict numeric (ECe>=4, ESP>=15, pH>=7.0, common cov.)", arr_d1_num[0], arr_d1_num[1], arr_d1_num[2], f_top_valid, "GSAS_Topsoil_Valid"),
        ("HWSD2_0_40cm_USDA_Num_CommonCov", "HWSD2 0-40 cm strict numeric (ECe>=4, ESP>=15, pH>=7.0, common cov.)", arr_d12_num[0], arr_d12_num[1], arr_d12_num[2], f_top_valid, "GSAS_Topsoil_Valid"),
        ("GSAS_Topsoil_0_30cm_USDA",        "FAO GSASmap 0-30 cm harmonized USDA (codes 3-6 / 9-11 / 7)", gs_top_usda_sal, gs_top_usda_sod, gs_top_usda_ss, f_top_valid, "GSAS_Topsoil_Valid"),
        ("GSAS_Topsoil_0_30cm_Inclusive",   "FAO GSASmap 0-30 cm inclusive (codes 2-6 / 8-11 / 7)", gs_top_incl_sal, gs_top_incl_sod, gs_top_incl_ss, f_top_valid, "GSAS_Topsoil_Valid"),
        ("GSAS_Profile_0_100cm_USDA",       "FAO GSASmap 0-100 cm profile union USDA (codes 3-6 / 9-11 / 7)", gs_prof_usda_sal, gs_prof_usda_sod, gs_prof_usda_ss, f_prof_valid, "GSAS_Profile_Valid"),
        ("HWSD2_0_100cm_Clean_CommonCov",   "HWSD2 0-100 cm clean MAX (D1-D5, pH>=7.0, GSAS Profile common cov.)", arr_d15_clean[0], arr_d15_clean[1], arr_d15_clean[2], f_prof_valid, "GSAS_Profile_Valid"),
        ("HWSD2_0_40cm_GSAS_MissingZone",   "Excluded GSASmap Topsoil No-Data zone (China/Iran/Egypt etc. under HWSD2)", h_sal, h_sod, h_ss, f_top_miss, "GSAS_Topsoil_Missing"),
    ]

    summary_rows = []
    within_rows = []
    for vid, vdesc, fs, fd, fss, cmask, domain_lbl in variants:
        b_v = build_variant_05deg_base(
            fs, fd, fss, cmask, crop_tensors, flat_grid, flat_cid, country_meta,
            hwsd_cond, prices, ct_idx, gr_global_med,
        )
        b_irr = b_v[b_v["system"] == "irrigated"].copy()
        sal_mha = float(b_irr.loc[b_irr["soil_type"] == "saline", "background_physical_ha"].sum()) / 1e6
        sod_mha = float(b_irr.loc[b_irr["soil_type"] == "sodic", "background_physical_ha"].sum()) / 1e6
        ss_mha = float(b_irr.loc[b_irr["soil_type"] == "saline_sodic", "background_physical_ha"].sum()) / 1e6
        tot_mha = sal_mha + sod_mha + ss_mha

        cand_sust = v5.build_pathway_table_v5(b_irr, meta, p_base, v5.ALL_MATS, spatial_cost=True, persistence_mode="sustained_6yr")
        cand_eq = v5.build_pathway_table_v5(b_irr, meta, p_base, v5.ALL_MATS, spatial_cost=True, persistence_mode="equal_persistence")
        cand_ls = v5.build_pathway_table_v5(b_irr, meta_ls, p_base, v5.ALL_MATS, spatial_cost=True, persistence_mode="sustained_6yr")

        for reg_id, cand_df in [
            ("E0_Sustained_6yr", cand_sust),
            ("E0_Equal_Persistence", cand_eq),
            ("E0_Livestock_Manure_Only", cand_ls),
        ]:
            s_lp, al_lp, _ = v5.solve_lp_v5(
                f"{vid}_{reg_id}", reg_id, cand_df, b_irr, resource, "spatial_base",
                cb, cdf, mb, "farmer_profit", False, True, True, True,
            )
            a_tot = max(float(s_lp["allocated_crop_area_Mha"]), 1e-9)
            a_gyp = float(s_lp.get("area_gypsum_Mha", 0.0))
            a_gm = float(s_lp.get("area_gypsum_manure_Mha", 0.0))
            a_man = float(s_lp.get("area_manure_Mha", 0.0))
            a_str = float(s_lp.get("area_straw_Mha", 0.0))
            a_bio = float(s_lp.get("area_biochar_Mha", 0.0))
            a_ca = a_gyp + a_gm
            pw_areas = {"gypsum": a_gyp, "gypsum_manure": a_gm, "manure": a_man, "straw": a_str, "biochar": a_bio}
            rk1 = max(pw_areas, key=pw_areas.get)
            summary_rows.append({
                "soil_map_variant": vid,
                "coverage_domain": domain_lbl,
                "description": vdesc,
                "model_regime": reg_id,
                "irrig_saline_Mha": round(sal_mha, 4),
                "irrig_sodic_Mha": round(sod_mha, 4),
                "irrig_saline_sodic_Mha": round(ss_mha, 4),
                "irrig_total_salt_Mha": round(tot_mha, 4),
                "irrig_sodic_plus_ss_share_pct": round((sod_mha + ss_mha) / max(tot_mha, 1e-9) * 100.0, 1),
                "allocated_area_Mha": round(float(s_lp["allocated_crop_area_Mha"]), 4),
                "incremental_grain_6yr_Mt": round(float(s_lp.get("incremental_grain_6yr_Mt", 0.0)), 4),
                "farmer_npv_BUSD": round(float(s_lp.get("farmer_npv_BUSD", 0.0)), 4),
                "area_gypsum_Mha": round(a_gyp, 4),
                "area_gypsum_manure_Mha": round(a_gm, 4),
                "area_ca_pathways_Mha": round(a_ca, 4),
                "ca_share_of_allocated_pct": round(a_ca / a_tot * 100.0, 1),
                "gypsum_share_of_allocated_pct": round(a_gyp / a_tot * 100.0, 1),
                "gm_share_of_allocated_pct": round(a_gm / a_tot * 100.0, 1),
                "area_manure_Mha": round(a_man, 4),
                "area_straw_Mha": round(a_str, 4),
                "area_biochar_Mha": round(a_bio, 4),
                "rank1_pathway": rk1,
            })

            if reg_id == "E0_Sustained_6yr" and not al_lp.empty:
                for st in ["saline", "sodic", "saline_sodic"]:
                    sub_st = al_lp[al_lp["soil_type"] == st]
                    st_tot = float(sub_st["allocated_area_ha"].sum()) / 1e6
                    by_m = (sub_st.groupby("material")["allocated_area_ha"].sum() / 1e6).to_dict()
                    ca_st = by_m.get("gypsum", 0.0) + by_m.get("gypsum_manure", 0.0)
                    within_rows.append({
                        "soil_map_variant": vid,
                        "coverage_domain": domain_lbl,
                        "soil_type": st,
                        "allocated_area_Mha": round(st_tot, 4),
                        "gypsum_Mha": round(by_m.get("gypsum", 0.0), 4),
                        "gypsum_manure_Mha": round(by_m.get("gypsum_manure", 0.0), 4),
                        "manure_Mha": round(by_m.get("manure", 0.0), 4),
                        "straw_Mha": round(by_m.get("straw", 0.0), 4),
                        "biochar_Mha": round(by_m.get("biochar", 0.0), 4),
                        "ca_share_within_soil_pct": round(ca_st / max(st_tot, 1e-9) * 100.0, 1) if st_tot > 0 else 0.0,
                        "rank1_within_soil": max(by_m, key=by_m.get) if by_m else "none",
                    })
        print(f"   Done: {vid} | tot={tot_mha:.3f} Mha (sal={sal_mha:.3f}, sod={sod_mha:.3f}, ss={ss_mha:.3f})", flush=True)

    df_sum = pd.DataFrame(summary_rows)
    df_win = pd.DataFrame(within_rows)
    df_sum.to_csv(TABLES / "Global_v5_GSASmap_CrossCheck_Summary.csv", index=False, encoding="utf-8-sig")
    df_win.to_csv(TABLES / "Global_v5_GSASmap_WithinSoil_Pathways.csv", index=False, encoding="utf-8-sig")

    print("\n=== GSASMAP CROSS-CHECK SUMMARY (E0_Sustained_6yr) ===")
    e0_sub = df_sum[df_sum["model_regime"] == "E0_Sustained_6yr"]
    print(e0_sub[["soil_map_variant", "irrig_saline_Mha", "irrig_sodic_Mha", "irrig_saline_sodic_Mha", "allocated_area_Mha", "ca_share_of_allocated_pct", "rank1_pathway"]].to_string(index=False))


if __name__ == "__main__":
    main()

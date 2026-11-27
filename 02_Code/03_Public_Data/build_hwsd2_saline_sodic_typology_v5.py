#!/usr/bin/env python3
"""Global v5 Pedological Rebuild: Root-Zone (0-40 cm, D1-D2) Saline / Sodic / Saline-Sodic
Typology & Component-Level Stoichiometric Gypsum Requirement from FAO HWSD v2.0.

Global-v5 root-zone topsoil pedological reconstruction and stoichiometric gypsum requirement:
  1. Excludes pyritic acid sulfate soils (WRB4 ending in 'ti': GLti, HSti, FLti) and organic
     Histosols (WRB4 starting with 'HS') from all salt-affected/sodic classes, eliminating
     hazardous sodicity & drainage misclassifications in the Mekong Delta, Indonesia, and
     tropical peatlands.
  2. Enforces alkaline/neutral pH screen (PH_WATER >= 7.0 primary; >= 7.5 sensitivity) for
     sodic and saline-sodic classification, preventing acidic leached soils from receiving
     sodic gypsum recommendations.
  3. Anchors the primary reclamation footprint to the active cereal topsoil root zone
     (HWSD2 layers D1-D2, 0-40 cm) where 70-85% of cereal root density resides and surface-
     applied amendments interact, eliminating false-positive deep-subsoil (D4-D5, 60-100 cm)
     Cambisols, Calcisols, and European Fluvisols. Also archives D1 (0-20 cm, shallow rice),
     D1-D2 (pH >= 7.5), D1-D3 (0-60 cm), and D1-D5 (0-100 cm clean) sensitivity audits.
  4. Lowers native gypsic exclusion threshold from 5% to 2% wt (~58 t/ha endogenous gypsum in
     0-20 cm plow layer) and tracks native calcareousness (TCARBON_EQ >= 2% wt).
  5. Computes exact component-level stoichiometric Gypsum Requirement (GR, USDA Handbook 60 /
     Schoonover formula for 0-20 cm plow layer to target ESP = 10%) from HWSD2 CEC_SOIL, BULK,
     and ESP prior to spatial aggregation, preventing aggregation bias.
  6. Tracks exact salt-conditional poor drainage (`f_salt_poor_drain`) directly at component
     level rather than assuming independence across SMU components.

Outputs (strictly preserving all legacy v1-v4 files untouched):
  - 01_Data/04_Spatial_Data/Processed/HWSD2_Rootzone40_v5_5arcmin.tif (12 bands float32)
  - 01_Data/04_Spatial_Data/Processed/HWSD2_Rootzone40_v5_Metadata.json
  - 01_Data/03_Analysis_Input/Global_v5/Global_v5_HWSD2_Rootzone40_05deg_Base.csv
  - 04_Tables/Global_v5_HWSD2_SalineSodic_Country_2020.csv
  - 04_Tables/Global_v5_HWSD2_Depth_pH_Audit.csv
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "01_Data/04_Spatial_Data/Raw"
PROC = ROOT / "01_Data/04_Spatial_Data/Processed"
TABLES = ROOT / "04_Tables"
OUT_V5 = ROOT / "01_Data/03_Analysis_Input/Global_v5"

HWSD_BIL = RAW / "FAO_HWSD2/HWSD2.bil"
HWSD_SQLITE = RAW / "FAO_HWSD2/HWSD2.sqlite"
FAO_EXS_TIF = RAW / "FAO_HWSD_EXS/GLOSIS.EXS.tif"

OUT_TIF = PROC / "HWSD2_Rootzone40_v5_5arcmin.tif"
OUT_META = PROC / "HWSD2_Rootzone40_v5_Metadata.json"
OUT_BASE_CSV = OUT_V5 / "Global_v5_HWSD2_Rootzone40_05deg_Base.csv"
OUT_COUNTRY_CSV = TABLES / "Global_v5_HWSD2_SalineSodic_Country_2020.csv"
OUT_AUDIT_CSV = TABLES / "Global_v5_HWSD2_Depth_pH_Audit.csv"

CROPS = [("RICE", "rice"), ("WHEA", "wheat"), ("MAIZ", "maize")]
SYS = [("I", "irrigated"), ("R", "rainfed")]
SOIL_TYPES = ["saline", "sodic", "saline_sodic"]

BAND_NAMES = [
    "f_saline",
    "f_sodic",
    "f_saline_sodic",
    "f_total_salt",
    "f_sodic_gypsic2",
    "f_salt_calcareous2",
    "f_salt_poor_drain",
    "w_sodic_gr_pure_t_ha",
    "w_sodic_esp",
    "w_sodic_cec",
    "w_salt_ph",
    "w_salt_ec",
]


def sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def snap_coastal_countries(cgrid: np.ndarray, max_dist_px: float = 6.0) -> np.ndarray:
    """Snap unassigned coastal rasterization pixels (m49='000') to nearest country within <=0.5 deg."""
    zero_mask = cgrid == 0
    if not np.any(zero_mask) or np.all(zero_mask):
        return cgrid
    dist, (iy, ix) = ndimage.distance_transform_edt(zero_mask, return_indices=True)
    snap = zero_mask & (dist <= max_dist_px)
    out = cgrid.copy()
    out[snap] = cgrid[iy[snap], ix[snap]]
    return out


def query_smu_components(
    layers: list[str],
    ph_cut: float = 7.0,
    excl_acid_org: bool = True,
    strict_phase11: bool = True,
    agg_mode: str = "mean",
) -> pd.DataFrame:
    """Query HWSD2.sqlite across specified depth layers and classify each SMU component.

    agg_mode='mean' applies equal-thickness 50/50 AVG across D1 (0-20 cm) & D2 (20-40 cm)
    matching Section 5.1; agg_mode='max' retains horizon maximum envelopes for sensitivity audit.
    Stoichiometric GR (0-20 cm plow layer) uses D1 properties when available (falling back to mean).
    """
    lay_sql = ",".join(f"'{l}'" for l in layers)
    con = sqlite3.connect(f"file:{HWSD_SQLITE}?mode=ro", uri=True)
    q = f"""
        SELECT HWSD2_SMU_ID, SEQUENCE, MAX(SHARE) AS share,
               MAX(CASE WHEN ELEC_COND >= 0 THEN ELEC_COND END) AS max_ec,
               AVG(CASE WHEN ELEC_COND >= 0 THEN ELEC_COND END) AS mean_ec,
               MAX(CASE WHEN ESP >= 0 THEN ESP END) AS max_esp,
               AVG(CASE WHEN ESP >= 0 THEN ESP END) AS mean_esp,
               AVG(CASE WHEN PH_WATER >= 0 THEN PH_WATER END) AS mean_ph,
               MAX(CASE WHEN PH_WATER >= 0 THEN PH_WATER END) AS max_ph,
               AVG(CASE WHEN CEC_SOIL >= 0 THEN CEC_SOIL END) AS mean_cec,
               AVG(CASE WHEN BULK >= 0 THEN BULK END) AS mean_bulk,
               MAX(CASE WHEN LAYER = 'D1' AND CEC_SOIL >= 0 THEN CEC_SOIL END) AS d1_cec,
               MAX(CASE WHEN LAYER = 'D1' AND BULK >= 0 THEN BULK END) AS d1_bulk,
               MAX(CASE WHEN LAYER = 'D1' AND ESP >= 0 THEN ESP END) AS d1_esp,
               MAX(CASE WHEN LAYER = 'D1' AND GYPSUM >= 0 THEN GYPSUM END) AS d1_gyp,
               MAX(CASE WHEN GYPSUM >= 0 THEN GYPSUM END) AS max_gyp,
               AVG(CASE WHEN GYPSUM >= 0 THEN GYPSUM END) AS mean_gyp,
               MAX(CASE WHEN TCARBON_EQ >= 0 THEN TCARBON_EQ END) AS max_caco3,
               AVG(CASE WHEN TCARBON_EQ >= 0 THEN TCARBON_EQ END) AS mean_caco3,
               MAX(CASE WHEN PHASE1 IN (10, 19) OR PHASE2 IN (10, 19) THEN 1 ELSE 0 END) AS sal_ph,
               MAX(CASE WHEN PHASE1 = 11 OR PHASE2 = 11 THEN 1 ELSE 0 END) AS sod_ph,
               MAX(WRB4) AS wrb4,
               MAX(DRAINAGE) AS drain
        FROM HWSD2_LAYERS
        WHERE LAYER IN ({lay_sql})
        GROUP BY HWSD2_SMU_ID, SEQUENCE
    """
    df = pd.read_sql_query(q, con)
    con.close()

    df["share"] = df["share"].fillna(0.0).clip(lower=0.0)
    tot_share = df.groupby("HWSD2_SMU_ID")["share"].transform("sum")
    df["w"] = np.where(tot_share > 0, df["share"] / tot_share, 0.0)

    wrb = df["wrb4"].fillna("").astype(str)
    if excl_acid_org:
        is_excl = wrb.str.startswith("HS") | wrb.str.endswith("ti")
    else:
        is_excl = pd.Series(False, index=df.index)

    if agg_mode == "mean":
        ec_use = df["mean_ec"]
        esp_use = df["mean_esp"]
        ph_use = df["mean_ph"]
        gyp_use = df["mean_gyp"]
        caco3_use = df["mean_caco3"]
    elif agg_mode == "max":
        ec_use = df["max_ec"]
        esp_use = df["max_esp"]
        ph_use = df["max_ph"]
        gyp_use = df["max_gyp"]
        caco3_use = df["max_caco3"]
    else:
        raise ValueError(agg_mode)

    ph_ok = (ph_use.fillna(-1.0) >= ph_cut) if ph_cut > 0 else pd.Series(True, index=df.index)

    is_sal = (
        (ec_use.fillna(-1.0) >= 4.0)
        | (df["sal_ph"] == 1)
        | wrb.str.startswith("SC")
        | (wrb == "SGgl")
    ) & (~is_excl)

    if strict_phase11:
        is_sod_raw = (
            (esp_use.fillna(-1.0) >= 15.0)
            | wrb.str.startswith("SN")
            | (wrb == "SCso")
            | ((df["sod_ph"] == 1) & (ph_use.fillna(-1.0) >= 7.5))
        )
    else:
        is_sod_raw = (
            (esp_use.fillna(-1.0) >= 15.0)
            | (df["sod_ph"] == 1)
            | wrb.str.startswith("SN")
            | (wrb == "SCso")
        )
    is_sod = is_sod_raw & ph_ok & (~is_excl)

    is_gyp2 = (gyp_use.fillna(-1.0) >= 2.0) | wrb.str.startswith("GY") | wrb.str.endswith("gy") | (wrb == "RGgp")
    is_calc2 = caco3_use.fillna(-1.0) >= 2.0
    is_poor_drain = df["drain"].isin(["P", "VP", "I"])

    df["f_saline"] = np.where(is_sal & (~is_sod), df["w"], 0.0)
    df["f_sodic"] = np.where((~is_sal) & is_sod, df["w"], 0.0)
    df["f_saline_sodic"] = np.where(is_sal & is_sod, df["w"], 0.0)
    df["f_total_salt"] = df["f_saline"] + df["f_sodic"] + df["f_saline_sodic"]
    f_sod_any = df["f_sodic"] + df["f_saline_sodic"]

    df["f_sodic_gypsic2"] = np.where(is_sod & is_gyp2, df["w"], 0.0)
    df["f_salt_calcareous2"] = np.where((is_sal | is_sod) & is_calc2, df["w"], 0.0)
    df["f_salt_poor_drain"] = np.where((is_sal | is_sod) & is_poor_drain, df["w"], 0.0)

    # Track deltaic SCgl/SGgl share for Myanmar/Bangladesh/Malaysia artifact documentation
    df["f_delta_scgl_sggl"] = np.where(is_sod & wrb.isin(["SCgl", "SGgl"]), df["w"], 0.0)

    # Exact component-level stoichiometric 100% pure Gypsum Requirement (t/ha) for 0-20 cm plow layer (D1)
    # Formula (USDA Handbook 60): GR_pure = 0.086085 * d(m) * bulk(g/cm3) * CEC(cmol_c/kg) * max(ESP - ESP_target, 0)
    cec = df["d1_cec"].fillna(df["mean_cec"]).fillna(16.0).clip(lower=4.0, upper=50.0)
    bulk = df["d1_bulk"].fillna(df["mean_bulk"]).fillna(1.45).clip(lower=1.0, upper=1.85)
    esp_src = df["d1_esp"].fillna(esp_use)
    esp_eff = np.maximum(esp_src.fillna(15.0), 15.0)  # floor at 15% for phase/WRB-flagged sodic soils
    gr_pure = 0.086085 * 0.20 * bulk * cec * np.maximum(esp_eff - 10.0, 5.0)
    # Zero out exogenous GR on naturally gypsic components (>=2% wt = >=58 t/ha endogenous gypsum)
    gr_pure_net = np.where(is_gyp2, 0.0, gr_pure)

    ph_val = ph_use.fillna(8.0).clip(lower=4.0, upper=10.5)
    ec_val = ec_use.fillna(4.0).clip(lower=0.0, upper=60.0)

    df["w_sodic_gr_pure_t_ha"] = f_sod_any * gr_pure_net
    df["w_sodic_esp"] = f_sod_any * esp_eff
    df["w_sodic_cec"] = f_sod_any * cec
    df["w_salt_ph"] = df["f_total_salt"] * ph_val
    df["w_salt_ec"] = df["f_total_salt"] * ec_val
    return df


def df_to_lut(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    agg = df.groupby("HWSD2_SMU_ID")[cols].sum()
    lut = np.zeros((65536, len(cols)), dtype=np.float32)
    idx = agg.index.to_numpy(dtype=np.int32)
    v = (idx >= 0) & (idx < 65536)
    vals = agg.to_numpy(dtype=np.float32)[v]
    # Clip fraction columns to [0, 1]; keep weighted physical attributes non-negative
    for j, c in enumerate(cols):
        if c.startswith("f_"):
            vals[:, j] = np.clip(vals[:, j], 0.0, 1.0)
        else:
            vals[:, j] = np.maximum(vals[:, j], 0.0)
    lut[idx[v]] = vals
    return lut


def aggregate_luts_single_pass(luts: list[np.ndarray]) -> list[np.ndarray]:
    """Single-pass exact 10x10 block-average from 30-arcsec HWSD2.bil to 5-arcmin MapSPAM grid."""
    H5, W5 = 2160, 4320
    # Concatenate all LUTs along channel dimension to read HWSD2.bil ONCE with minimal overhead
    widths = [lut.shape[1] for lut in luts]
    B_tot = sum(widths)
    lut_all = np.concatenate(luts, axis=1).astype(np.float32)
    out_all = np.zeros((B_tot, H5, W5), dtype=np.float32)

    with rasterio.open(HWSD_BIL) as ds:
        assert ds.shape == (21600, 43200), f"Unexpected HWSD2 shape: {ds.shape}"
        step = 100  # 100 rows of 30s = 10 rows of 5m
        for r0 in range(0, 21600, step):
            block = ds.read(1, window=Window(0, r0, 43200, step))
            vals = lut_all[block]  # (100, 43200, B_tot)
            mean_block = vals.reshape(step // 10, 10, W5, 10, B_tot).mean(axis=(1, 3))
            out_all[:, r0 // 10 : (r0 + step) // 10, :] = np.transpose(mean_block, (2, 0, 1))

    outs = []
    pos = 0
    for w in widths:
        outs.append(out_all[pos : pos + w])
        pos += w
    return outs


def build_05deg_base(arr: np.ndarray, tr, world: gpd.GeoDataFrame) -> pd.DataFrame:
    """Aggregate 5-arcmin v5 HWSD2 layers x MapSPAM 2020 3-cereals onto 0.5-deg model grid."""
    shape = (2160, 4320)
    f_sal, f_sod, f_ss, f_tot, f_sgy2, f_calc2, f_spd, w_gr, w_esp, w_cec, w_ph, w_ec = [
        arr[i].astype(np.float64) for i in range(len(BAND_NAMES))
    ]
    assert np.allclose(f_sal + f_sod + f_ss, f_tot, atol=1e-4), "Typology sum mismatch"

    cgrid = rasterize(
        [(geom, i + 1) for i, geom in enumerate(world.geometry)],
        out_shape=shape,
        transform=tr,
        fill=0,
        dtype="uint16",
    )
    cgrid = snap_coastal_countries(cgrid, max_dist_px=6.0)
    country_meta = {0: ("Unassigned", "000")}
    for i, row in world.iterrows():
        code = str(row.ISO_N3_EH)
        m49 = code.zfill(3) if code.isdigit() else "000"
        country_meta[i + 1] = (row.ADMIN, m49)

    r05 = (np.arange(shape[0]) // 6)[:, None]
    c05 = (np.arange(shape[1]) // 6)[None, :]
    flat_grid = (r05 * 720 + c05).astype(np.int32).ravel()
    flat_cid = cgrid.ravel().astype(np.int32)

    flat_tot = f_tot.ravel()
    flat_sod_all = (f_sod + f_ss).ravel()

    # Conditional properties within salt-affected or sodic/saline-sodic sub-pixels
    cond_pd = np.where(flat_tot > 1e-9, np.clip(f_spd.ravel() / np.maximum(flat_tot, 1e-9), 0.0, 1.0), 0.0)
    cond_calc = np.where(flat_tot > 1e-9, np.clip(f_calc2.ravel() / np.maximum(flat_tot, 1e-9), 0.0, 1.0), 0.0)
    cond_ph = np.where(flat_tot > 1e-9, w_ph.ravel() / np.maximum(flat_tot, 1e-9), 8.0)
    cond_ec = np.where(flat_tot > 1e-9, w_ec.ravel() / np.maximum(flat_tot, 1e-9), 4.0)

    cond_gyp = np.where(flat_sod_all > 1e-9, np.clip(f_sgy2.ravel() / np.maximum(flat_sod_all, 1e-9), 0.0, 1.0), 0.0)
    cond_gr = np.where(flat_sod_all > 1e-9, w_gr.ravel() / np.maximum(flat_sod_all, 1e-9), 0.0)
    cond_esp = np.where(flat_sod_all > 1e-9, w_esp.ravel() / np.maximum(flat_sod_all, 1e-9), 0.0)
    cond_cec = np.where(flat_sod_all > 1e-9, w_cec.ravel() / np.maximum(flat_sod_all, 1e-9), 0.0)

    typ_weights = {
        "saline": f_sal.ravel(),
        "sodic": f_sod.ravel(),
        "saline_sodic": f_ss.ravel(),
    }

    rows = []
    for crop_code, crop_name in CROPS:
        for sys_code, sys_name in SYS:
            with rasterio.open(RAW / f"SPAM2020/spam2020_V2r2_global_A_{crop_code}_{sys_code}.tif") as ds:
                area_a = ds.read(1, masked=True).filled(0).astype(np.float64).ravel()
            with rasterio.open(RAW / f"SPAM2020/spam2020_V2r2_global_H_{crop_code}_{sys_code}.tif") as ds:
                area_h = ds.read(1, masked=True).filled(0).astype(np.float64).ravel()
            with rasterio.open(RAW / f"SPAM2020/spam2020_V2r2_global_P_{crop_code}_{sys_code}.tif") as ds:
                prod_p = ds.read(1, masked=True).filled(0).astype(np.float64).ravel()

            for stype, w_vec in typ_weights.items():
                a_sub = area_a * w_vec
                mask = a_sub > 1e-6
                if not np.any(mask):
                    continue
                a_m = a_sub[mask]
                is_sod_type = stype != "saline"

                df_tmp = pd.DataFrame({
                    "grid_id": flat_grid[mask],
                    "country_id": flat_cid[mask],
                    "background_physical_ha": a_m,
                    "background_harvested_ha": area_h[mask] * w_vec[mask],
                    "background_production_t": prod_p[mask] * w_vec[mask],
                    "native_gypsic_ha": a_m * (cond_gyp[mask] if is_sod_type else 0.0),
                    "calcareous_ha": a_m * cond_calc[mask],
                    "poor_drain_ha": a_m * cond_pd[mask],
                    "gr_pure_t_sum": a_m * (cond_gr[mask] if is_sod_type else 0.0),
                    "esp_ha_sum": a_m * (cond_esp[mask] if is_sod_type else 0.0),
                    "cec_ha_sum": a_m * (cond_cec[mask] if is_sod_type else 0.0),
                    "ph_ha_sum": a_m * cond_ph[mask],
                    "ec_ha_sum": a_m * cond_ec[mask],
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
    base["soil_esp_pct"] = np.round(base["esp_ha_sum"] / a_safe, 2)
    base["soil_cec_cmolc_kg"] = np.round(base["cec_ha_sum"] / a_safe, 2)
    base["soil_ph"] = np.round(base["ph_ha_sum"] / a_safe, 2)
    base["soil_ec_ds_m"] = np.round(base["ec_ha_sum"] / a_safe, 2)

    base = base.drop(columns=["gr_pure_t_sum", "esp_ha_sum", "cec_ha_sum", "ph_ha_sum", "ec_ha_sum"])

    prices = pd.read_csv(TABLES / "Public_Grain_Prices_2020_Supplemented.csv", dtype={"m49": str})
    base = base.merge(
        prices[["m49", "crop", "producer_price_usd_per_t", "price_tier"]],
        on=["m49", "crop"],
        how="left",
        validate="many_to_one",
    )
    base = base.reset_index(drop=True)
    base["base_row_id"] = np.arange(len(base), dtype=np.int32)
    return base


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    OUT_V5.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    print("1. Querying HWSD v2.0 SQLite for primary 50/50 AVG D1-D2 (0-40 cm) + MAX & depth/pH sensitivity variants...", flush=True)
    df_prim = query_smu_components(["D1", "D2"], ph_cut=7.0, excl_acid_org=True, strict_phase11=True, agg_mode="mean")
    lut_prim = df_to_lut(df_prim, BAND_NAMES)
    lut_scgl = df_to_lut(df_prim, ["f_delta_scgl_sggl"])

    # 6 lightweight sensitivity LUTs (incl. D1-D2 MAX horizon envelope vs primary 50/50 AVG!)
    sens_specs = [
        ("D1_0_20cm_pH70_clean", ["D1"], 7.0, True, True, "mean"),
        ("D1D2_0_40cm_MAX_pH70_clean", ["D1", "D2"], 7.0, True, True, "max"),
        ("D1D2_0_40cm_pH75_clean", ["D1", "D2"], 7.5, True, True, "mean"),
        ("D1D3_0_60cm_pH70_clean", ["D1", "D2", "D3"], 7.0, True, True, "mean"),
        ("D1D5_0_100cm_MAX_pH70_clean", ["D1", "D2", "D3", "D4", "D5"], 7.0, True, True, "max"),
        ("v4_legacy_D1D5_unscreened", ["D1", "D2", "D3", "D4", "D5"], 0.0, False, False, "max"),
    ]
    sens_cols = ["f_saline", "f_sodic", "f_saline_sodic", "f_total_salt"]
    sens_luts = [df_to_lut(query_smu_components(*sp[1:]), sens_cols) for sp in sens_specs]

    print("2. Single-pass 1 km -> 5-arcmin aggregation over HWSD2.bil...", flush=True)
    all_arrs = aggregate_luts_single_pass([lut_prim, lut_scgl] + sens_luts)
    arr_prim = all_arrs[0]
    arr_scgl = all_arrs[1][0]
    arr_sens = all_arrs[2:]

    with rasterio.open(RAW / "SPAM2020/spam2020_V2r2_global_A_WHEA_I.tif") as ref:
        profile = ref.profile.copy()
        tr = ref.transform

    profile.update(driver="GTiff", dtype="float32", count=len(BAND_NAMES), nodata=None, compress="deflate", tiled=True)
    with rasterio.open(OUT_TIF, "w", **profile) as dst:
        dst.write(arr_prim)
        for i, name in enumerate(BAND_NAMES, start=1):
            dst.set_band_description(i, name)
    print(f"   Saved {OUT_TIF.relative_to(ROOT)} ({OUT_TIF.stat().st_size / 1e6:.2f} MB)", flush=True)

    print("3. Computing global & country depth/pH audit table + v5 country table...", flush=True)
    H5, W5 = 2160, 4320
    crop_tot, crop_irr = {}, {}
    tot_all = np.zeros((H5, W5), dtype=np.float64)
    irr_all = np.zeros((H5, W5), dtype=np.float64)
    for code, cname in CROPS:
        with rasterio.open(RAW / f"SPAM2020/spam2020_V2r2_global_A_{code}_I.tif") as ds:
            ai = ds.read(1, masked=True).filled(0).astype(np.float64)
        with rasterio.open(RAW / f"SPAM2020/spam2020_V2r2_global_A_{code}_R.tif") as ds:
            ar = ds.read(1, masked=True).filled(0).astype(np.float64)
        crop_tot[cname] = ai + ar
        crop_irr[cname] = ai
        tot_all += ai + ar
        irr_all += ai

    world = gpd.read_file(RAW / "Natural_Earth/ne_110m_admin_0_countries.shp")
    cgrid = rasterize(
        [(geom, i + 1) for i, geom in enumerate(world.geometry)],
        out_shape=(H5, W5),
        transform=tr,
        fill=0,
        dtype="uint16",
    )
    cgrid = snap_coastal_countries(cgrid, max_dist_px=6.0)

    # Audit table across primary + 5 sensitivity specs
    audit_rows = []
    key_cts = ["China", "India", "Pakistan", "Australia", "Argentina", "Kazakhstan", "Russia", "Iran", "United States of America", "Egypt", "Vietnam", "Indonesia", "France", "Germany", "United Kingdom", "Bangladesh"]
    ct_mask_map = {row.ADMIN: (cgrid == i + 1) for i, row in world.iterrows() if row.ADMIN in key_cts}

    all_variants = [("PRIMARY_D1D2_0_40cm_AVG_pH70_clean", arr_prim[:4])] + [(sp[0], a) for sp, a in zip(sens_specs, arr_sens)]
    for vname, a4 in all_variants:
        s, d, ss, t = [float((tot_all * a4[j]).sum()) / 1e6 for j in range(4)]
        si, di, ssi, ti = [float((irr_all * a4[j]).sum()) / 1e6 for j in range(4)]
        sr, dr, ssr, tr_rice = [float((crop_tot["rice"] * a4[j]).sum()) / 1e6 for j in range(4)]
        row_a = {
            "variant": vname,
            "total_3cereal_Mha": round(t, 3),
            "saline_Mha": round(s, 3),
            "sodic_Mha": round(d, 3),
            "saline_sodic_Mha": round(ss, 3),
            "irrigated_total_Mha": round(ti, 3),
            "irrigated_saline_Mha": round(si, 3),
            "irrigated_sodic_Mha": round(di, 3),
            "irrigated_saline_sodic_Mha": round(ssi, 3),
            "rice_total_Mha": round(tr_rice, 3),
        }
        for kc in ["China", "India", "Pakistan", "Australia", "Vietnam", "Indonesia", "France", "Germany", "United Kingdom"]:
            m = ct_mask_map.get(kc)
            if m is not None:
                short = kc.replace("United Kingdom", "UK").replace(" ", "_")
                row_a[f"{short}_tot_Mha"] = round(float((tot_all[m] * a4[3][m]).sum()) / 1e6, 3)
                row_a[f"{short}_sod_Mha"] = round(float((tot_all[m] * a4[1][m]).sum()) / 1e6, 3)
        audit_rows.append(row_a)

    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(OUT_AUDIT_CSV, index=False, encoding="utf-8-sig")

    # Country summary table for primary v5 D1-D2
    f_sal, f_sod, f_ss, f_tot, f_sgy2, f_calc2, f_spd, w_gr = [arr_prim[i].astype(np.float64) for i in range(8)]
    with rasterio.open(FAO_EXS_TIF) as ds:
        exs_24 = np.isin(ds.read(1), [2, 3, 4]).astype(np.float64)

    c_rows = []
    for i, row in world.iterrows():
        m = cgrid == (i + 1)
        if not np.any(m):
            continue
        a = tot_all[m]
        ai = irr_all[m]
        if a.sum() < 1.0:
            continue
        code = str(row.ISO_N3_EH)
        m49 = code.zfill(3) if code.isdigit() else "000"
        tot_ha = float((a * f_tot[m]).sum())
        sal_ha = float((a * f_sal[m]).sum())
        sod_ha = float((a * f_sod[m]).sum())
        ss_ha = float((a * f_ss[m]).sum())
        irr_tot = float((ai * f_tot[m]).sum())
        sgy_ha = float((a * f_sgy2[m]).sum())
        calc_ha = float((a * f_calc2[m]).sum())
        pd_ha = float((a * f_spd[m]).sum())
        sod_elig = sod_ha + ss_ha
        mean_gr = float((a * w_gr[m]).sum() / max(sod_elig, 1e-6)) if sod_elig > 1.0 else 0.0
        c_rows.append({
            "m49": m49,
            "country": row.ADMIN,
            "total_3cereal_phys_ha": round(float(a.sum()), 1),
            "hwsd2_v5_total_salt_ha": round(tot_ha, 1),
            "hwsd2_v5_salt_share_pct": round(tot_ha / float(a.sum()) * 100.0, 2),
            "hwsd2_v5_saline_ha": round(sal_ha, 1),
            "hwsd2_v5_sodic_ha": round(sod_ha, 1),
            "hwsd2_v5_saline_sodic_ha": round(ss_ha, 1),
            "hwsd2_v5_irrig_total_salt_ha": round(irr_tot, 1),
            "hwsd2_v5_native_gypsic2_sodic_ha": round(sgy_ha, 1),
            "hwsd2_v5_calcareous2_salt_ha": round(calc_ha, 1),
            "hwsd2_v5_poor_drain_salt_ha": round(pd_ha, 1),
            "hwsd2_v5_mean_stoich_gr_pure_t_ha": round(mean_gr, 2),
            "fao_exs24_ha": round(float((a * exs_24[m]).sum()), 1),
            "wheat_salt_ha": round(float((crop_tot["wheat"][m] * f_tot[m]).sum()), 1),
            "rice_salt_ha": round(float((crop_tot["rice"][m] * f_tot[m]).sum()), 1),
            "maize_salt_ha": round(float((crop_tot["maize"][m] * f_tot[m]).sum()), 1),
        })
    df_ct = pd.DataFrame(c_rows).sort_values("hwsd2_v5_total_salt_ha", ascending=False)
    df_ct.to_csv(OUT_COUNTRY_CSV, index=False, encoding="utf-8-sig")

    print("4. Building Global v5 0.5-deg model base table...", flush=True)
    base = build_05deg_base(arr_prim, tr, world)
    base.to_csv(OUT_BASE_CSV, index=False, encoding="utf-8-sig")

    # Compute physical non-overlapping cropland units summary (for exact denominator closure!)
    phys_unit = base.groupby(["grid_id", "country_id", "system", "soil_type"], as_index=False)["background_physical_ha"].max()
    phys_all_mha = phys_unit["background_physical_ha"].sum() / 1e6
    phys_irr_mha = phys_unit[phys_unit["system"] == "irrigated"]["background_physical_ha"].sum() / 1e6

    meta = {
        "source_raster": str(HWSD_BIL.relative_to(ROOT)),
        "source_sqlite": str(HWSD_SQLITE.relative_to(ROOT)),
        "source_sqlite_sha256_prefix": sha256_prefix(HWSD_SQLITE),
        "output_raster": str(OUT_TIF.relative_to(ROOT)),
        "output_raster_sha256_prefix": sha256_prefix(OUT_TIF),
        "bands": BAND_NAMES,
        "diagnostic_standard": (
            "USDA Handbook 60 + FAO WRB4 Topsoil Root-Zone (0-40 cm, 50/50 AVG of D1 & D2), "
            "excluding pyritic acid sulfate soils (*ti) and Histosols (HS*), "
            "requiring PH_WATER >= 7.0 for sodic/saline-sodic, native gypsum >= 2% wt, "
            "native CaCO3 >= 2% wt, and D1 (0-20 cm) component-level stoichiometric GR (ESP -> 10%)."
        ),
        "global_3cereal_crop_area_Mha": {
            "total": round(float(base["background_physical_ha"].sum()) / 1e6, 4),
            "irrigated": round(float(base[base["system"] == "irrigated"]["background_physical_ha"].sum()) / 1e6, 4),
            "rainfed": round(float(base[base["system"] == "rainfed"]["background_physical_ha"].sum()) / 1e6, 4),
        },
        "global_non_overlapping_physical_Mha": {
            "total": round(float(phys_all_mha), 4),
            "irrigated": round(float(phys_irr_mha), 4),
        },
        "base_rows": int(len(base)),
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== DEPTH & pH AUDIT SUMMARY ===")
    print(df_audit[["variant", "total_3cereal_Mha", "saline_Mha", "sodic_Mha", "saline_sodic_Mha", "irrigated_total_Mha", "China_tot_Mha", "India_tot_Mha", "Vietnam_tot_Mha", "France_tot_Mha"]].to_string(index=False))
    print(f"\nSaved 0.5-deg base ({len(base):,} rows): {OUT_BASE_CSV.relative_to(ROOT)}")
    print(f"Total 3-cereal crop-area sum = {meta['global_3cereal_crop_area_Mha']['total']:.2f} Mha (Irrigated = {meta['global_3cereal_crop_area_Mha']['irrigated']:.2f} Mha)")
    print(f"Non-overlapping physical cropland = {phys_all_mha:.2f} Mha (Irrigated = {phys_irr_mha:.2f} Mha)")
    sod_irr = base[(base["system"] == "irrigated") & (base["soil_type"] != "saline")]
    print(f"Irrigated sodic/saline-sodic: native gypsic (>=2%) = {sod_irr['native_gypsic_ha'].sum()/1e6:.3f} Mha | calcareous (>=2%) = {sod_irr['calcareous_ha'].sum()/1e6:.3f} Mha | poor drain = {base[base['system']=='irrigated']['poor_drain_ha'].sum()/1e6:.3f} Mha")
    print(f"Irrigated sodic/saline-sodic area-weighted pure GR = {np.average(sod_irr['stoich_gr_pure_t_ha'], weights=sod_irr['background_physical_ha']):.2f} t/ha (p10={np.percentile(sod_irr['stoich_gr_pure_t_ha'],10):.1f}, med={np.median(sod_irr['stoich_gr_pure_t_ha']):.1f}, p90={np.percentile(sod_irr['stoich_gr_pure_t_ha'],90):.1f})")
    irr_b = base[base["system"] == "irrigated"]
    m49_000_ha = irr_b.loc[irr_b["m49"] == "000", "background_physical_ha"].sum()
    miss_p_ha = irr_b.loc[irr_b["producer_price_usd_per_t"].isna(), "background_physical_ha"].sum()
    print(f"Irrigated post-snap m49='000' = {m49_000_ha:.1f} ha | remaining missing-price irrigated = {miss_p_ha:.1f} ha")
    for ct_sc in ["Myanmar", "Bangladesh", "Malaysia"]:
        m_c = None
        for i, row in world.iterrows():
            if row.ADMIN == ct_sc:
                m_c = cgrid == (i + 1)
                break
        if m_c is not None:
            sc_ha = float((crop_tot["rice"][m_c] * arr_scgl[m_c]).sum())
            rc_ha = float((crop_tot["rice"][m_c] * f_tot[m_c]).sum())
            print(f"Delta SCgl/SGgl audit [{ct_sc}]: rice salt-affected={rc_ha:,.1f} ha | SCgl/SGgl={sc_ha:,.1f} ha ({sc_ha/max(rc_ha,1)*100:.1f}%)")


if __name__ == "__main__":
    main()

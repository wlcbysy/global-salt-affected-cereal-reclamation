#!/usr/bin/env python3
"""Mass-Preserving FAO GLW4 2020 Spatial Manure Disaggregation, Single-Use HiGHS Transport LP,
and Regional Breakeven Haul Distance (D*) Analysis for India & Pakistan (Sprint A / Block 6).

Features:
  1. Loads FAO GLW4 2020 (5-arcmin areal density heads/km2) GeoTIFFs (`BFL`, `CTL`, `PGS`,
     `CHK`, `GTS`, `SHP`, `GLEAM3-ALL-LU`) and integrates exact spherical pixel areas onto the
     model's 0.5-deg grid (exact 6 x 6 pixel blocks) strictly within India (`m49=356`) and
     Pakistan (`m49=586`) boundaries.
  2. Preserves exact national OMD DM totals (< 1e-6 relative error vs
     `Global_Country_Resource_Pools_2020.csv`):
       - Base_AllSpecies_5pct (Primary): Full 2020 OMD + 2019 cattle/chicken backfill
         (642.40 Mt DM/yr India, 225.88 Mt DM/yr Pakistan; 5% collectable = 32.12 Mt
         IND, 11.29–11.30 Mt PAK; Cattle->CTL, Chickens+Ducks->CHK, Buffaloes->BFL,
         Pigs->PGS, Horses->GLEAM3-ALL-LU).
       - Tight_AllSpecies_25pct: Halved 2.5% collectability reflecting rural dung-cake
         fuel competition (16.06 Mt IND, 5.65 Mt PAK).
       - AllSpecies_AllLU_Proxy: Same backfilled all-species total distributed by
         GLEAM3-ALL-LU.
       - OMD2020_SpeciesMatched_Partial: Unbackfilled OMD 2020 extract omitting cattle
         and chickens (204.13 Mt DM/yr IND, 75.92 Mt DM/yr PAK; 5% = 10.21 / 3.80 Mt).
  3. Solves a single-use bipartite HiGHS minimum-distance transport LP within each country
     (sum_j f_ij <= collectable_frac * S_i; sum_i f_ij + slack_j = D_j) using road
     tortuosity factor 1.30 x haversine_km(i,j), guaranteeing each tonne of manure is
     allocated at most once.
  4. Derives exact grid- and region-level breakeven haul distances D*_j (km) where delivered
     gypsum+manure NPV falls below solo gypsum NPV, across persistence (sustained vs equal),
     manure farmgate price, and freight rate sensitivities.

Outputs:
  - 04_Tables/Global_v5_GLW4_Manure_Transport_IND_PAK.csv
  - 04_Tables/Global_v5_GLW4_Grid_Breakeven_IND_PAK.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "04_Economic_Model"))
import global_v5_bioeconomic_model as v5

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "01_Data/04_Spatial_Data/Raw"
GLW4_DIR = RAW / "FAO_GLW4_2020"
COST_RAW = ROOT / "01_Data/05_Material_Supply_and_Costs/Raw"
TABLES = ROOT / "04_Tables"

ROAD_TORTUOSITY = 1.30  # Ballou et al. / FAO transport circuity factor


def classify_subregion(country: str, lon: float, lat: float) -> str:
    """Assign transparent agro-ecological subregion within India & Pakistan."""
    if country == "India":
        if lat >= 25.5 and lon <= 81.5 and lon >= 73.5:
            return "IND_IGP_NW (Punjab-Haryana-W.UP)"
        if lat >= 23.5 and lon > 81.5:
            return "IND_IGP_East_Bengal (E.UP-Bihar-WB)"
        if lat >= 20.0 and lon < 73.5 or (lat >= 23.5 and lat < 25.5 and lon < 77.0):
            return "IND_West_Arid (Rajasthan-Gujarat)"
        return "IND_Deccan_Coastal_South"
    if country == "Pakistan":
        if lat >= 28.5 and lon >= 69.5:
            return "PAK_Punjab_UpperIndus"
        if lat < 28.5 and lon >= 66.5:
            return "PAK_Sindh_LowerIndus"
        return "PAK_West_Baloch_KP"
    return country


def build_glw4_05deg_supply() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate 5-arcmin GLW4 rasters * exact spherical pixel area (km2) onto 0.5-deg
    land cells strictly partitioned by IND/PAK boundaries and scaled to exact OMD mass."""
    omd = pd.read_csv(COST_RAW / "OMD/Manure.csv", low_memory=False)
    res = pd.read_csv(TABLES / "Global_Country_Resource_Pools_2020.csv", dtype={"m49": str})
    world = gpd.read_file(RAW / "Natural_Earth/ne_110m_admin_0_countries.shp")

    ref_tif = GLW4_DIR / "GLW4-2020.D-DA.BFL.tif"
    with rasterio.open(ref_tif) as ds:
        H, W = ds.height, ds.width
        transform = ds.transform
        dlat = 1.0 / 12.0
        dlon = np.radians(1.0 / 12.0)
        R = 6371.0072
        rows = np.arange(H)
        lat_top = np.radians(90.0 - rows * dlat)
        lat_bot = np.radians(90.0 - (rows + 1) * dlat)
        area_row = ((R ** 2) * dlon * (np.sin(lat_top) - np.sin(lat_bot)))[:, None]

        # Build country masks strictly from Natural Earth IND & PAK
        ind_mask = rasterio.features.geometry_mask(
            world.loc[world["ISO_A3_EH"] == "IND", "geometry"],
            out_shape=(H, W), transform=transform, invert=True,
        )
        pak_mask = rasterio.features.geometry_mask(
            world.loc[world["ISO_A3_EH"] == "PAK", "geometry"],
            out_shape=(H, W), transform=transform, invert=True,
        )

    # Ensure no pixel overlap between IND and PAK masks
    pak_mask = pak_mask & (~ind_mask)

    species_files = {
        "BFL": "GLW4-2020.D-DA.BFL.tif",
        "CTL": "GLW4-2020.D-DA.CTL.tif",
        "PGS": "GLW4-2020.D-DA.PGS.tif",
        "CHK": "GLW4-2020.D-DA.CHK.tif",
        "ALL_LU": "GLW4-2020.D-DA.GLEAM3-ALL-LU.tif",
    }
    rasters_head = {}
    for code, fname in species_files.items():
        with rasterio.open(GLW4_DIR / fname) as ds:
            arr = ds.read(1).astype(np.float64)
            arr = np.where((arr > 0.0) & np.isfinite(arr), arr, 0.0)
            rasters_head[code] = arr * area_row  # heads per 5-arcmin pixel

    # Aggregate 6x6 5-arcmin pixels -> 0.5-deg blocks (360 x 720) strictly per country
    gy_coords = 89.75 - 0.5 * np.arange(360)
    gx_coords = -179.75 + 0.5 * np.arange(720)

    def _agg_country(ct_name: str, m49_code: str, mask_2d: np.ndarray) -> pd.DataFrame:
        # Reshape (360, 6, 720, 6) and sum inside country mask
        m_blk = mask_2d.reshape(360, 6, 720, 6).any(axis=(1, 3))
        ys, xs = np.where(m_blk)
        df_c = pd.DataFrame({
            "country": ct_name,
            "m49": m49_code,
            "gy": ys,
            "gx": xs,
            "grid_id": ys * 720 + xs,
            "latitude": gy_coords[ys],
            "longitude": gx_coords[xs],
        })
        for code, h_arr in rasters_head.items():
            masked = np.where(mask_2d, h_arr, 0.0)
            s_blk = masked.reshape(360, 6, 720, 6).sum(axis=(1, 3))
            df_c[f"raw_{code}"] = s_blk[ys, xs]

        # Exact OMD 2020 & 2019 targets for mass-preserving scaling
        o20 = omd[(omd["Area"] == ct_name) & (omd["Year"] == 2020)].set_index("Item")["Estimated manure production (tonnes DM/Year)"]
        o19 = omd[(omd["Area"] == ct_name) & (omd["Year"] == 2019)].set_index("Item")["Estimated manure production (tonnes DM/Year)"]
        target_2020 = float(res.loc[res["m49"] == m49_code, "manure_t_DM_year"].iloc[0])

        def _alloc(item_val: float, raw_col: str) -> np.ndarray:
            v = df_c[raw_col].to_numpy(dtype=np.float64)
            s = float(v.sum())
            if s <= 0.0 or not np.isfinite(item_val) or item_val <= 0.0:
                return np.zeros(len(df_c), dtype=np.float64)
            return v * (item_val / s)

        # Primary: OMD 2020 + 2019 cattle/chicken backfill (matches Global_Country_Resource_Pools_2020.csv < 1e-6)
        cattle_19 = float(o19.get("Cattle, dairy", 0.0)) + float(o19.get("Cattle, non-dairy", 0.0))
        poultry_19 = float(o19.get("Chickens, broilers", 0.0)) + float(o19.get("Chickens, layers", 0.0)) + float(o20.get("Ducks", 0.0))
        dm_allsp = (
            _alloc(float(o20.get("Buffaloes", 0.0)), "raw_BFL")
            + _alloc(cattle_19, "raw_CTL")
            + _alloc(poultry_19, "raw_CHK")
            + _alloc(float(o20.get("Pigs", 0.0)), "raw_PGS")
            + _alloc(float(o20.get("Horses", 0.0)), "raw_ALL_LU")
        )
        rel_err_all = abs(float(dm_allsp.sum()) - target_2020) / target_2020
        assert rel_err_all < 1e-6, f"{ct_name} all-species backfilled mass error {rel_err_all}"

        # Proxy sensitivity: same backfilled national total distributed uniformly across ALL_LU
        dm_allsp_alllu = _alloc(target_2020, "raw_ALL_LU")
        assert abs(float(dm_allsp_alllu.sum()) - target_2020) / target_2020 < 1e-6

        # Completeness diagnostic: partial OMD 2020 only (missing Cattle -> CTL & Chickens -> CHK)
        dm_20_partial = (
            _alloc(float(o20.get("Buffaloes", 0.0)), "raw_BFL")
            + _alloc(float(o20.get("Pigs", 0.0)), "raw_PGS")
            + _alloc(float(o20.get("Ducks", 0.0)), "raw_CHK")
            + _alloc(float(o20.get("Horses", 0.0)), "raw_ALL_LU")
        )
        target_20_part = float(o20.sum())

        df_c["manure_dm_allsp_t_yr"] = dm_allsp
        df_c["manure_dm_allsp_alllu_t_yr"] = dm_allsp_alllu
        df_c["manure_dm_2020_partial_t_yr"] = dm_20_partial
        df_c["target_allsp_t_yr"] = target_2020
        df_c["target_partial_t_yr"] = target_20_part
        return df_c

    sup_df = pd.concat([
        _agg_country("India", "356", ind_mask),
        _agg_country("Pakistan", "586", pak_mask),
    ], ignore_index=True)
    return sup_df, res


def haversine_km_matrix(lat_s: np.ndarray, lon_s: np.ndarray, lat_d: np.ndarray, lon_d: np.ndarray) -> np.ndarray:
    """Vectorized great-circle distance (km) matrix of shape (n_supply, n_demand)."""
    R = 6371.0072
    la1 = np.radians(lat_s)[:, None]
    lo1 = np.radians(lon_s)[:, None]
    la2 = np.radians(lat_d)[None, :]
    lo2 = np.radians(lon_d)[None, :]
    dla = la2 - la1
    dlo = lo2 - lo1
    a = np.sin(dla * 0.5) ** 2 + np.cos(la1) * np.cos(la2) * (np.sin(dlo * 0.5) ** 2)
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def solve_single_use_transport(
    lat_s: np.ndarray,
    lon_s: np.ndarray,
    sup_t: np.ndarray,
    lat_d: np.ndarray,
    lon_d: np.ndarray,
    dem_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Solve exact single-use min-distance transport LP with slack for national shortfalls.
    Returns (mean_delivered_dist_km, unmet_dem_t, max_supply_overuse_t, lp_tot_dem_t).
    """
    n_s = len(sup_t)
    n_d = len(dem_t)
    if n_s == 0 or n_d == 0 or float(dem_t.sum()) <= 0.0:
        return np.zeros(n_d), np.zeros(n_d), 0.0, 0.0

    dist_road = ROAD_TORTUOSITY * haversine_km_matrix(lat_s, lon_s, lat_d, lon_d)
    # Variables: [f_0..n_s*n_d-1 (flows i->j), u_0..n_d-1 (unmet slack for each demand j)]
    n_f = n_s * n_d
    M_PENALTY = 1.0e6  # guarantees allocation of every feasible domestic tonne before slack
    c = np.concatenate([dist_road.ravel(), np.full(n_d, M_PENALTY, dtype=np.float64)])

    # Inequality constraints: row sums of flows <= sup_t (single-use constraint!)
    r_ub = np.repeat(np.arange(n_s, dtype=np.int64), n_d)
    c_ub = np.arange(n_f, dtype=np.int64)
    A_ub = coo_matrix((np.ones(n_f), (r_ub, c_ub)), shape=(n_s, n_f + n_d)).tocsr()
    b_ub = sup_t

    # Equality constraints: col sums of flows + u_j == dem_t[j]
    r_eq_f = np.tile(np.arange(n_d, dtype=np.int64), n_s)
    c_eq_f = np.arange(n_f, dtype=np.int64)
    r_eq_u = np.arange(n_d, dtype=np.int64)
    c_eq_u = n_f + np.arange(n_d, dtype=np.int64)
    A_eq = coo_matrix(
        (np.ones(n_f + n_d), (np.concatenate([r_eq_f, r_eq_u]), np.concatenate([c_eq_f, c_eq_u]))),
        shape=(n_d, n_f + n_d),
    ).tocsr()
    b_eq = dem_t

    sol = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    assert sol.success, f"Transport LP failed: {sol.message}"

    x = np.maximum(sol.x, 0.0)
    f_mat = x[:n_f].reshape(n_s, n_d)
    u_vec = x[n_f:]

    sup_used = f_mat.sum(axis=1)
    max_overuse = float(np.max(np.maximum(0.0, sup_used - sup_t)))
    assert max_overuse < 1e-3, f"Manure double-counted: overuse={max_overuse} t"

    delivered = f_mat.sum(axis=0)
    mean_d = np.where(delivered > 1e-6, (f_mat * dist_road).sum(axis=0) / np.maximum(delivered, 1e-6), np.nan)
    return mean_d, u_vec, max_overuse, float(dem_t.sum())


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    v1_cfg = json.loads(v5.V1_SCENARIO_JSON.read_text())
    cases = {c["id"]: c for c in v1_cfg["cases"]}
    p_base = dict(cases["base"])
    p_base["tier"] = "base"
    p_base["discount_rate"] = v1_cfg["discount_rate"]
    p_base["quote_markup"] = v1_cfg["quote_markup"]
    p_base["extra_harvest_cost_usd_t"] = v1_cfg["extra_harvest_cost_usd_t"]
    p_base["field_transfer_factor"] = 0.85
    p_base["gypsum_purity"] = 0.85
    p_base["gypsum_dissolve_m3_per_t"] = 400.0
    p_base["water_pump_usd_m3"] = 0.015
    p_base["straw_starter_n_kg_ha"] = 35.0
    p_base["n_price_usd_kg"] = 0.75

    print("1. Disaggregating FAO GLW4 2020 livestock rasters mass-preservingly onto IND/PAK 0.5-deg grids...", flush=True)
    sup_df, res_df = build_glw4_05deg_supply()
    for ct in ["India", "Pakistan"]:
        sc = sup_df[sup_df["country"] == ct]
        print(
            f"   {ct:8s} ({len(sc):4d} land cells): "
            f"AllSpecies_bf={sc['manure_dm_allsp_t_yr'].sum()/1e6:6.2f} Mt (target={sc['target_allsp_t_yr'].iloc[0]/1e6:6.2f} Mt) | "
            f"AllSp_allLU={sc['manure_dm_allsp_alllu_t_yr'].sum()/1e6:6.2f} Mt | "
            f"OMD2020_partial={sc['manure_dm_2020_partial_t_yr'].sum()/1e6:6.2f} Mt",
            flush=True,
        )

    print("2. Computing exact Global v5 per-grid breakeven haul distances (D*) & manure demands...", flush=True)
    ct_idx = pd.read_csv(TABLES / "Global_v5_Country_Cost_Water_Index.csv", dtype={"m49": str})
    base = pd.read_csv(v5.V5_BASE_CSV, dtype={"m49": str})
    base = base[base["m49"].isin(["356", "586"])].copy()
    base = base.merge(
        ct_idx[[
            "m49", "ISO_A3_EH", "labor_logistics_mult", "tradable_mat_mult", "feedstock_opp_mult",
            "water_stress_pct", "water_avail_national", "gypsum_6yr_cap_Mt", "is_high_fodder_region",
        ]],
        on="m49", how="left", validate="many_to_one",
    )
    base = v5.attach_climate_and_hydrology(base)
    meta = v5.load_v5_meta_responses()

    # Build candidate tables at distance_km=0 and persistence=sustained vs equal, plus 2x manure farmgate price
    p_d0 = dict(p_base)
    p_d0["distance_km"] = 0.0
    p_d0_m2x = dict(p_d0)
    p_d0_m2x["manure_raw"] = p_base["manure_raw"] * 2.0

    cand_sust = v5.build_pathway_table_v5(base, meta, p_d0, ["gypsum", "gypsum_manure"], spatial_cost=True, persistence_mode="sustained_6yr")
    cand_eq = v5.build_pathway_table_v5(base, meta, p_d0, ["gypsum", "gypsum_manure"], spatial_cost=True, persistence_mode="equal_persistence")
    cand_m2x = v5.build_pathway_table_v5(base, meta, p_d0_m2x, ["gypsum", "gypsum_manure"], spatial_cost=True, persistence_mode="sustained_6yr")

    # Compute exact PV coefficient for 1 km of manure transport ($/ha/km) matching build_pathway_table_v5
    df_disc = 1.0 / (1.0 + p_base["discount_rate"]) ** np.arange(7)
    pv_man_in = float(df_disc[0] + df_disc[2] + df_disc[4])  # 2.729727
    d_m_co = 10.0  # t composted FYM/ha per app
    du_dd_base = (p_base["manure_product_DM_fraction"] / p_base["compost_yield"] * p_base["raw_freight"] + p_base["product_freight"])
    man_dm_ha_yr0 = d_m_co * p_base["manure_product_DM_fraction"] / p_base["compost_yield"]  # 11.94 t DM/ha at app yr

    def _grid_breakeven(c_df: pd.DataFrame) -> pd.DataFrame:
        irr = c_df[
            (c_df["system"] == "irrigated")
            & (c_df["soil_type"].isin(["sodic", "saline_sodic"]))
            & (c_df["native_gypsic_frac"] < 0.999)
            & c_df["producer_price_usd_per_t"].notna()
        ].copy()
        irr["usable_ha"] = irr["background_physical_ha"] * np.clip(irr["irrig_w_cap_spatial"], 0.05, 0.95) * np.clip(1.0 - irr["native_gypsic_frac"], 0.0, 1.0)
        piv = irr.pivot_table(index=["grid_id", "country", "m49", "longitude", "latitude", "soil_type", "crop"], columns="material", values="farmer_npv_usd_ha", aggfunc="first").reset_index()
        ha_df = irr.groupby(["grid_id", "country", "m49", "soil_type", "crop"], as_index=False)["usable_ha"].first()
        piv = piv.merge(ha_df, on=["grid_id", "country", "m49", "soil_type", "crop"])
        mlab_map = base.groupby("m49")["labor_logistics_mult"].first().to_dict()
        piv["mlab"] = piv["m49"].map(mlab_map).fillna(1.0)
        piv["c_haul_scaled_usd_ha_km"] = du_dd_base * piv["mlab"] * (1.0 + p_base["quote_markup"]) * d_m_co * pv_man_in
        # True single-leg commercial diesel truck freight ($0.12/t/km unattenuated x 1.10 markup = $3.603/ha/km)
        piv["c_haul_diesel_usd_ha_km"] = 0.12 * (1.0 + p_base["quote_markup"]) * d_m_co * pv_man_in
        # Unattenuated two-leg depot+field freight upper bound ($0.3791/t/km x 1.10 markup = $11.383/ha/km)
        piv["c_haul_twoleg_unatt_usd_ha_km"] = du_dd_base * (1.0 + p_base["quote_markup"]) * d_m_co * pv_man_in
        piv["npv_diff_d0"] = piv["gypsum_manure"] - piv["gypsum"]
        piv["d_star_scaled_km"] = np.maximum(0.0, piv["npv_diff_d0"] / piv["c_haul_scaled_usd_ha_km"])
        piv["d_star_diesel_km"] = np.maximum(0.0, piv["npv_diff_d0"] / piv["c_haul_diesel_usd_ha_km"])
        piv["d_star_twoleg_unatt_km"] = np.maximum(0.0, piv["npv_diff_d0"] / piv["c_haul_twoleg_unatt_usd_ha_km"])
        # Non-overlapping usable land cap at grid level for LP demand scaling (avoids summing rice+wheat > physical cell cap)
        grid_phys_cap = irr.groupby(["grid_id", "country", "m49", "longitude", "latitude", "soil_type"], as_index=False)["usable_ha"].max()
        grid_phys_cap = grid_phys_cap.groupby(["grid_id", "country", "m49", "longitude", "latitude"], as_index=False)["usable_ha"].sum().rename(columns={"usable_ha": "grid_usable_ha"})

        def _wavg(sub_g: pd.DataFrame, col: str) -> float:
            return float(np.average(sub_g[col], weights=np.maximum(sub_g["usable_ha"], 1e-6)))

        g_rows = []
        for (gid, ct_n, m49_v, lon_v, lat_v), grp in piv.groupby(["grid_id", "country", "m49", "longitude", "latitude"]):
            # Best profitable crop/soil opportunity share where any viable hectare exists
            pos_grp = grp[(grp["gypsum"] > 0) | (grp["gypsum_manure"] > 0)]
            g_use = pos_grp if not pos_grp.empty else grp
            gm_pref_d0_pct = float(g_use.loc[g_use["npv_diff_d0"] > 0, "usable_ha"].sum() / max(g_use["usable_ha"].sum(), 1e-6) * 100.0)
            g_rows.append({
                "grid_id": int(gid), "country": ct_n, "m49": m49_v,
                "longitude": lon_v, "latitude": lat_v,
                "subregion": classify_subregion(ct_n, lon_v, lat_v),
                "npv_gyp_usd_ha": round(_wavg(g_use, "gypsum"), 1),
                "npv_gm_d0_usd_ha": round(_wavg(g_use, "gypsum_manure"), 1),
                "npv_diff_d0_usd_ha": round(_wavg(g_use, "npv_diff_d0"), 1),
                "gm_wins_at_d0_pct": round(gm_pref_d0_pct, 1),
                "d_star_scaled_km": round(_wavg(g_use, "d_star_scaled_km"), 1),
                "d_star_diesel_km": round(_wavg(g_use, "d_star_diesel_km"), 1),
                "d_star_twoleg_unatt_km": round(_wavg(g_use, "d_star_twoleg_unatt_km"), 1),
                "c_haul_scaled_usd_ha_km": round(_wavg(g_use, "c_haul_scaled_usd_ha_km"), 3),
                "c_haul_diesel_usd_ha_km": round(_wavg(g_use, "c_haul_diesel_usd_ha_km"), 3),
                "c_haul_twoleg_unatt_usd_ha_km": round(_wavg(g_use, "c_haul_twoleg_unatt_usd_ha_km"), 3),
            })
        out_g = pd.DataFrame(g_rows).merge(grid_phys_cap, on=["grid_id", "country", "m49", "longitude", "latitude"])
        return out_g

    g_sust = _grid_breakeven(cand_sust)
    g_eq = _grid_breakeven(cand_eq)[["grid_id", "country", "d_star_scaled_km", "d_star_diesel_km", "d_star_twoleg_unatt_km", "gm_wins_at_d0_pct"]].rename(
        columns={
            "d_star_scaled_km": "d_star_equal_pers_scaled_km",
            "d_star_diesel_km": "d_star_equal_pers_diesel_km",
            "d_star_twoleg_unatt_km": "d_star_equal_pers_twoleg_unatt_km",
            "gm_wins_at_d0_pct": "gm_wins_equal_pers_d0_pct",
        }
    )
    g_m2x = _grid_breakeven(cand_m2x)[["grid_id", "country", "d_star_scaled_km", "d_star_diesel_km", "d_star_twoleg_unatt_km"]].rename(
        columns={
            "d_star_scaled_km": "d_star_manure2x_scaled_km",
            "d_star_diesel_km": "d_star_manure2x_diesel_km",
            "d_star_twoleg_unatt_km": "d_star_manure2x_twoleg_unatt_km",
        }
    )
    grid_df = g_sust.merge(g_eq, on=["grid_id", "country"]).merge(g_m2x, on=["grid_id", "country"])
    grid_df["demand_yr0_t_dm"] = grid_df["grid_usable_ha"] * man_dm_ha_yr0

    # Attach local cell supply to demand grid table for reference
    sup_join = sup_df[["grid_id", "country", "manure_dm_allsp_t_yr", "manure_dm_allsp_alllu_t_yr", "manure_dm_2020_partial_t_yr"]]
    grid_df = grid_df.merge(sup_join, on=["grid_id", "country"], how="left")
    for col in ["manure_dm_allsp_t_yr", "manure_dm_allsp_alllu_t_yr", "manure_dm_2020_partial_t_yr"]:
        grid_df[col] = grid_df[col].fillna(0.0)

    print("3. Solving country single-use HiGHS manure transport LPs across GLW4 pools & collectable shares...", flush=True)
    reg_rows = []
    lp_configs = [
        ("Base_AllSpecies_5pct",        "manure_dm_allsp_t_yr",       0.050, "Primary OMD 2020 + 2019 cattle/chicken backfill, 5.0% collectable"),
        ("Tight_AllSpecies_25pct",      "manure_dm_allsp_t_yr",       0.025, "Tight fuel/dung-cake competition, all-species pool, 2.5% collectable"),
        ("High_AllSpecies_10pct",       "manure_dm_allsp_t_yr",       0.100, "High collectability all-species pool, 10.0% collectable"),
        ("Proxy_AllSpecies_AllLU_5pct", "manure_dm_allsp_alllu_t_yr", 0.050, "Spatial sensitivity: all-species pool distributed by GLEAM3-ALL-LU (5%)"),
        ("Sens_OMD2020_NoCattleChk_5pct","manure_dm_2020_partial_t_yr",0.050,"Diagnostic: OMD 2020 partial only (missing cattle & chickens, 5%)"),
    ]

    for sc_id, sup_col, c_frac, desc in lp_configs:
        for ct_n in ["India", "Pakistan"]:
            s_ct = sup_df[(sup_df["country"] == ct_n) & (sup_df[sup_col] > 0)].copy().reset_index(drop=True)
            d_ct = grid_df[grid_df["country"] == ct_n].copy().reset_index(drop=True)
            sup_avail = s_ct[sup_col].to_numpy(dtype=np.float64) * c_frac
            dem_req = d_ct["demand_yr0_t_dm"].to_numpy(dtype=np.float64)

            mean_d, unmet_u, max_over, tot_dem = solve_single_use_transport(
                s_ct["latitude"].to_numpy(), s_ct["longitude"].to_numpy(), sup_avail,
                d_ct["latitude"].to_numpy(), d_ct["longitude"].to_numpy(), dem_req,
            )
            if sc_id == "Base_AllSpecies_5pct":
                grid_df.loc[grid_df["country"] == ct_n, "delivered_haul_base5_km"] = np.round(mean_d, 1)
                grid_df.loc[grid_df["country"] == ct_n, "unmet_dm_base5_t"] = np.round(unmet_u, 1)
                grid_df.loc[grid_df["country"] == ct_n, "delivered_frac_base5"] = np.round(np.clip(1.0 - unmet_u / np.maximum(dem_req, 1e-6), 0.0, 1.0), 4)
            elif sc_id == "Tight_AllSpecies_25pct":
                grid_df.loc[grid_df["country"] == ct_n, "delivered_haul_tight25_km"] = np.round(mean_d, 1)
            elif sc_id == "High_AllSpecies_10pct":
                grid_df.loc[grid_df["country"] == ct_n, "delivered_haul_high10_km"] = np.round(mean_d, 1)

            d_ct["d_bar_km"] = mean_d
            d_ct["unmet_t"] = unmet_u
            d_ct["deliv_frac"] = np.clip(1.0 - unmet_u / np.maximum(dem_req, 1e-6), 0.0, 1.0)
            d_ct["sup_local_t"] = d_ct[sup_col] * c_frac

            # Summarize whole country AND subregions
            scopes = [(f"{ct_n}_ALL", d_ct)] + [(sr, sub_r) for sr, sub_r in d_ct.groupby("subregion")]
            for scope_lbl, sg in scopes:
                w = sg["grid_usable_ha"].to_numpy(dtype=np.float64)
                dbar = sg["d_bar_km"].to_numpy(dtype=np.float64)
                df_sh = sg["deliv_frac"].to_numpy(dtype=np.float64)
                w_deliv = w * df_sh
                deliv_m = np.isfinite(dbar) & (w_deliv > 1e-6)
                unmet_ha = float((sg["unmet_t"] / np.maximum(man_dm_ha_yr0, 1e-6)).sum())

                # True area share where solo gypsum outperforms G+M = unmet share + delivered share with d_bar > D*
                def _beats_pct(dstar_col: str) -> float:
                    ds_v = sg[dstar_col].to_numpy(dtype=np.float64)
                    gm_wins_ha = np.where(deliv_m & (dbar <= ds_v), w_deliv, 0.0).sum()
                    return round(float((1.0 - gm_wins_ha / max(w.sum(), 1.0)) * 100.0), 1)

                reg_rows.append({
                    "scenario_id": sc_id,
                    "description": desc,
                    "country": ct_n,
                    "scope": scope_lbl,
                    "n_demand_grids": int(len(sg)),
                    "eligible_usable_Mha": round(float(w.sum()) / 1e6, 4),
                    "collectable_supply_scope_Mt_DM_yr": round(float(sup_avail.sum() / 1e6 if scope_lbl.endswith("_ALL") else sg["sup_local_t"].sum() / 1e6), 3),
                    "demand_yr0_Mt_DM": round(float(sg["demand_yr0_t_dm"].sum()) / 1e6, 3),
                    "unmet_demand_Mha": round(unmet_ha / 1e6, 4),
                    "delivered_share_pct": round(float(w_deliv.sum() / max(w.sum(), 1.0) * 100.0), 1),
                    "delivered_haul_wt_med_km": round(v5.weighted_median(np.where(deliv_m, dbar, np.nan), np.where(deliv_m, w_deliv, 0.0)), 1),
                    "delivered_haul_wt_p90_km": round(v5.weighted_quantile(np.where(deliv_m, dbar, np.nan), np.where(deliv_m, w_deliv, 0.0), 0.90), 1),
                    "d_star_sustained_scaled_med_km": round(v5.weighted_median(sg["d_star_scaled_km"].to_numpy(), w), 1),
                    "d_star_sustained_diesel_med_km": round(v5.weighted_median(sg["d_star_diesel_km"].to_numpy(), w), 1),
                    "d_star_sustained_twoleg_unatt_med_km": round(v5.weighted_median(sg["d_star_twoleg_unatt_km"].to_numpy(), w), 1),
                    "d_star_equal_pers_diesel_med_km": round(v5.weighted_median(sg["d_star_equal_pers_diesel_km"].to_numpy(), w), 1),
                    "d_star_manure2x_diesel_med_km": round(v5.weighted_median(sg["d_star_manure2x_diesel_km"].to_numpy(), w), 1),
                    "solo_gypsum_wins_at_gate_area_pct": round(float(np.sum(w[sg["d_star_scaled_km"].to_numpy() <= 0.0]) / max(w.sum(), 1.0) * 100.0), 1),
                    "gypsum_beats_gm_sust_scaled_area_pct": _beats_pct("d_star_scaled_km"),
                    "gypsum_beats_gm_sust_diesel_area_pct": _beats_pct("d_star_diesel_km"),
                    "gypsum_beats_gm_sust_twoleg_unatt_area_pct": _beats_pct("d_star_twoleg_unatt_km"),
                    "gypsum_beats_gm_equal_diesel_area_pct": _beats_pct("d_star_equal_pers_diesel_km"),
                    "gypsum_beats_gm_manure2x_diesel_area_pct": _beats_pct("d_star_manure2x_diesel_km"),
                    "max_supply_overuse_t": round(max_over, 6),
                })

    df_reg = pd.DataFrame(reg_rows)
    df_reg.to_csv(TABLES / "Global_v5_GLW4_Manure_Transport_IND_PAK.csv", index=False, encoding="utf-8-sig")
    grid_df.to_csv(TABLES / "Global_v5_GLW4_Grid_Breakeven_IND_PAK.csv", index=False, encoding="utf-8-sig")

    print("\n=== GLW4 MANURE TRANSPORT & BREAKEVEN SUMMARY (IND & PAK) ===")
    c_only = df_reg[df_reg["scope"].str.endswith("_ALL")]
    print(c_only[["scenario_id", "country", "eligible_usable_Mha", "collectable_supply_scope_Mt_DM_yr", "demand_yr0_Mt_DM", "delivered_haul_wt_med_km", "d_star_sustained_diesel_med_km", "d_star_sustained_twoleg_unatt_med_km", "d_star_equal_pers_diesel_med_km", "gypsum_beats_gm_sust_diesel_area_pct", "gypsum_beats_gm_sust_twoleg_unatt_area_pct", "gypsum_beats_gm_equal_diesel_area_pct"]].to_string(index=False))
    print("\n=== REGIONAL BREAKDOWN AT BASE 5% COLLECTABLE (All-Species OMD2020+2019) ===")
    b_sub = df_reg[(df_reg["scenario_id"] == "Base_AllSpecies_5pct") & (~df_reg["scope"].str.endswith("_ALL"))]
    print(b_sub[["country", "scope", "eligible_usable_Mha", "delivered_haul_wt_med_km", "d_star_sustained_diesel_med_km", "solo_gypsum_wins_at_gate_area_pct", "gypsum_beats_gm_sust_diesel_area_pct", "gypsum_beats_gm_equal_diesel_area_pct", "gypsum_beats_gm_manure2x_diesel_area_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()

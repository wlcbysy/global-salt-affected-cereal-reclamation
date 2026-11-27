#!/usr/bin/env python3
"""Global 0.5-degree Spatial Bio-Economic Allocation Model (Global-v5).

Integrated bio-economic linear programming, Pareto frontiers, Shapley hydrology, and paired Monte Carlo module (Global-v5):
  1. Pedologically clean HWSD v2.0 root-zone (0-40 cm, D1-D2, pH>=7.0, excl. acid sulfate/Histosols)
     spatial base with component-level stoichiometric Gypsum Requirement (GR, 0-20 cm -> ESP 10%)
     and native gypsic (>=2% wt) exclusion enforced directly in the primary scenario.
  2. Clean arm-level CHE-3-level REML + Hierarchical Empirical-Bayes (EB) crop x pathway responses
     (ZERO whole-PDF fallback, ZERO double-counting), adding a verified 6th co-application pathway
     `gypsum_straw` (50% GR gypsum + yield-capped straw + starter N) alongside solo pathways.
  3. Complete parameter transparency (`Global_v5_Parameter_Ledger.csv`):
       - Eliminates undisclosed Year 4-6 biochar zeroing and Year 5-6 gypsum zeroing; adopts
         empirically grounded 6-year sustained persistence [1.0, 0.95, 0.90, 0.85, 0.80, 0.75]
         matching meta-regression duration invariance (P=0.51) and 7-yr soda-paddy biochar trials,
         plus explicit rapid-decay sensitivity.
       - Eliminates hidden binding `abs_cap` (replaced by transparent biophysical crop yield ceilings).
       - Explicitly parameterizes and tests field-transfer efficacy (0.85 primary; 1.00 & 0.70 sens.)
         and salt-depressed baseline yield factor (0.85 primary; 1.00 sens.).
  4. Agronomic & supply-chain realism:
       - Stoichiometric commercial gypsum dosing (5-25 t/ha solo; 3-12.5 t/ha at 50% GR co-applied)
         + Year-0 dissolution leaching water cost (~400 m3/t gypsum) + USGS/FGD national gypsum caps.
       - Yield-capped on-site straw dosing (2.5-6.0 t/ha/yr) + 35 kg N/ha/yr starter N immobilization
         cost + explicit South Asian / MENA high fodder opportunity-price sensitivity ($55/t).
  5. Exact fixed-crop separation (`A1_v5_fixed_crop` vs `E0_v5_fixed_crop`) isolating pure amendment-
     choice switching from crop-mix reallocation.
  6. Order-independent Shapley-value decomposition of irrigated water scarcity vs poor soil drainage
     bottlenecks, enhanced with WorldClim de Martonne aridity intra-country spatial downscaling
     (preserving national FAO AQUASTAT means while capturing Xinjiang vs Jiangsu & Rajasthan vs Bengal).
  7. Upgraded 500-draw Correlated Monte Carlo propagating: (i) national grain price shocks (+/-15%
     correlated global + idiosyncratic), (ii) exact Student-t(df_cr2) correlated material responses
     from CHE-REML/EB (zero /1.96 inflation), (iii) cost multipliers, (iv) persistence slope,
     (v) discount rate & markup, (vi) water/drainage & biomass supply caps, plus between-site tau2.

Outputs (preserving all legacy v1-v4 outputs strictly untouched):
  - 04_Tables/Global_v5_Parameter_Ledger.csv
  - 04_Tables/Global_v5_Country_Cost_Water_Index.csv
  - 04_Tables/Global_v5_Scenario_Summary.csv
  - 04_Tables/Global_v5_Country_Results.csv
  - 04_Tables/Global_v5_Shapley_Bottlenecks.csv
  - 04_Tables/Global_v5_MonteCarlo_Draws.csv
  - 04_Tables/Global_v5_Grid_Probability.csv
  - 01_Data/03_Analysis_Input/Global_v5/Global_v5_E0_Primary_Allocations.csv
  - 01_Data/03_Analysis_Input/Global_v5/Global_v5_Bioeconomic_Report.md
"""
from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "01_Data/04_Spatial_Data/Raw"
COST_RAW = ROOT / "01_Data/05_Material_Supply_and_Costs/Raw"
TABLES = ROOT / "04_Tables"
OUT_V5 = ROOT / "01_Data/03_Analysis_Input/Global_v5"
V5_BASE_CSV = OUT_V5 / "Global_v5_HWSD2_Rootzone40_05deg_Base.csv"
V1_SCENARIO_JSON = ROOT / "01_Data/03_Analysis_Input/Global_2020/Scenario_Inputs.json"

SOIL_TYPES = ["saline", "sodic", "saline_sodic"]
ALL_MATS = ["gypsum", "gypsum_manure", "manure", "compost", "biochar", "straw"]
MAT_META_MAP = {
    "gypsum": "Gypsum/Ca",
    "gypsum_manure": "Gypsum+Manure/Compost",
    "manure": "Manure",
    "compost": "Compost/OrgFert",
    "biochar": "Biochar",
    "straw": "Straw/Mulch",
}
ALL_META_MAP = {**MAT_META_MAP, "gypsum_straw": "Gypsum+Straw"}

# Biophysical irrigated single-harvest attainable yield ceilings (95th pct MapSPAM, t/ha/harvest)
Y_CEILING_PER_HARVEST = {"wheat": 8.5, "rice": 10.0, "maize": 12.0}


def weighted_quantile(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Midpoint-interpolated probability-weighted quantile."""
    vals = np.asarray(vals, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    m = np.isfinite(vals) & np.isfinite(weights) & (weights > 0)
    if not np.any(m):
        return float("nan")
    vals, weights = vals[m], weights[m]
    order = np.argsort(vals)
    v, w = vals[order], weights[order]
    cw = np.cumsum(w)
    mid_q = (cw - 0.5 * w) / cw[-1]
    return float(np.interp(q, mid_q, v))


def weighted_median(vals: np.ndarray, weights: np.ndarray) -> float:
    """Midpoint-interpolated probability-weighted median."""
    return weighted_quantile(vals, weights, 0.5)

# National 6-year agricultural gypsum supply caps (Mt commercial gypsum over 6 years)
# Anchored to USGS Mineral Commodity Summaries 2020 mined gypsum + coal-FGD/phosphogypsum byproduct
# (~30% divertible to agricultural reclamation over 6 yr; default 6.0 Mt for unindexed countries)
GYPSUM_6YR_CAP_MT_BY_ISO3 = {
    "CHN": 220.0,  # ~130 Mt/yr mined + ~80 Mt/yr FGD gypsum
    "USA": 90.0,   # ~22 Mt/yr mined + ~35 Mt/yr FGD gypsum
    "IRN": 40.0,   # ~16 Mt/yr mined gypsum (world #2 mined)
    "IND": 36.0,   # ~3.5 Mt/yr mined + ~15 Mt/yr FGD/phosphogypsum
    "TUR": 25.0,
    "ESP": 22.0,
    "THA": 20.0,
    "RUS": 18.0,
    "MEX": 15.0,
    "AUS": 12.0,
    "PAK": 12.0,   # Salt Range / D.G. Khan gypsum (~2.4 Mt/yr mined + expandable quarries)
    "SAU": 10.0,
    "BRA": 10.0,
    "EGY": 6.0,    # ~0.9-1.5 Mt/yr mined + phosphogypsum
    "ARG": 5.0,
    "KAZ": 5.0,
    "UZB": 4.0,
    "IRQ": 4.0,
    "SYR": 3.0,
}
DEFAULT_GYPSUM_6YR_CAP_MT = 6.0

# South Asia & MENA M49 codes for high fodder opportunity price sensitivity
HIGH_FODDER_ISO3 = {"IND", "PAK", "BGD", "EGY", "IRN", "IRQ", "SYR", "SDN", "NPL", "AFG"}

N_MC = 500
SEED = 20261122


def build_country_cost_water_table() -> pd.DataFrame:
    """Build auditable country cost multipliers (China=1.0) & FAO AQUASTAT water stress."""
    with zipfile.ZipFile(COST_RAW / "FAOSTAT_Macro_Key_Indicators.zip") as z:
        csv_name = [n for n in z.namelist() if n.endswith(".csv") and "AreaCodes" not in n and "Flags" not in n][0]
        df_m = pd.read_csv(z.open(csv_name), usecols=["Area Code (M49)", "Item", "Element", "Year", "Value"], low_memory=False)
    gdp = df_m[(df_m["Item"] == "Gross Domestic Product") & (df_m["Element"] == "Value US$ per capita") & (df_m["Year"].between(2018, 2021))].copy()
    gdp["m49"] = gdp["Area Code (M49)"].astype(str).str.replace("'", "", regex=False).str.zfill(3)
    gdp20 = gdp.sort_values("Year").groupby("m49", as_index=False).last()[["m49", "Value"]].rename(columns={"Value": "gdp_nom_pc_2020"})

    ppp = pd.read_csv(COST_RAW / "OWID_GDP_per_capita_PPP.csv")
    vcol = [c for c in ppp.columns if c not in ["Entity", "Code", "Year"]][0]
    ppp20 = ppp[ppp["Year"].between(2018, 2021)].sort_values("Year").groupby("Code", as_index=False).last()[["Code", vcol]].rename(columns={vcol: "gdp_ppp_pc_2020"})

    ws = pd.read_csv(COST_RAW / "OWID_FAO_Water_Stress.csv")
    wcol = [c for c in ws.columns if c not in ["Entity", "Code", "Year"]][0]
    ws20 = ws[ws["Year"].between(2015, 2022)].sort_values("Year").groupby("Code", as_index=False).last()[["Code", wcol]].rename(columns={wcol: "water_stress_pct"})

    world = gpd.read_file(RAW / "Natural_Earth/ne_110m_admin_0_countries.shp")
    ct = world[["ADMIN", "ISO_A3_EH", "ISO_N3_EH", "CONTINENT"]].copy()
    ct["m49"] = ct["ISO_N3_EH"].astype(str).str.zfill(3)
    ct = ct[ct["m49"].str.isdigit() & (ct["m49"] != "000")].drop_duplicates(subset=["m49"])

    ct = ct.merge(gdp20, on="m49", how="left")
    ct = ct.merge(ppp20, left_on="ISO_A3_EH", right_on="Code", how="left")
    ct = ct.merge(ws20, left_on="ISO_A3_EH", right_on="Code", how="left", suffixes=("", "_ws"))

    ct["pli_raw"] = ct["gdp_nom_pc_2020"] / ct["gdp_ppp_pc_2020"]
    ct["pli_raw"] = ct["pli_raw"].fillna(ct.groupby("CONTINENT")["pli_raw"].transform("median")).fillna(ct["pli_raw"].median())
    ct["gdp_nom_pc_2020"] = ct["gdp_nom_pc_2020"].fillna(ct.groupby("CONTINENT")["gdp_nom_pc_2020"].transform("median")).fillna(ct["gdp_nom_pc_2020"].median())
    ct["water_stress_pct"] = ct["water_stress_pct"].fillna(ct.groupby("CONTINENT")["water_stress_pct"].transform("median")).fillna(30.0)

    chn_nom = float(ct.loc[ct["ISO_A3_EH"] == "CHN", "gdp_nom_pc_2020"].iloc[0])
    chn_pli = float(ct.loc[ct["ISO_A3_EH"] == "CHN", "pli_raw"].iloc[0])

    ct["labor_logistics_mult"] = np.clip((ct["gdp_nom_pc_2020"] / chn_nom) ** 0.50 * (ct["pli_raw"] / chn_pli) ** 0.20, 0.35, 3.20)
    ct["tradable_mat_mult"] = np.clip(0.45 + 0.55 * (ct["pli_raw"] / chn_pli), 0.55, 2.20)
    ct["feedstock_opp_mult"] = 0.50 * ct["labor_logistics_mult"] + 0.50 * ct["tradable_mat_mult"]

    ws_norm = np.clip(ct["water_stress_pct"] / 100.0, 0.0, 1.25)
    ct["water_avail_national"] = np.clip(0.88 - 0.48 * ws_norm, 0.28, 0.88)
    ct["gypsum_6yr_cap_Mt"] = ct["ISO_A3_EH"].map(lambda c: GYPSUM_6YR_CAP_MT_BY_ISO3.get(str(c), DEFAULT_GYPSUM_6YR_CAP_MT))
    ct["is_high_fodder_region"] = ct["ISO_A3_EH"].isin(HIGH_FODDER_ISO3)

    out_cols = [
        "m49", "ADMIN", "ISO_A3_EH", "CONTINENT", "gdp_nom_pc_2020", "gdp_ppp_pc_2020", "pli_raw",
        "labor_logistics_mult", "tradable_mat_mult", "feedstock_opp_mult", "water_stress_pct",
        "water_avail_national", "gypsum_6yr_cap_Mt", "is_high_fodder_region",
    ]
    out = ct[out_cols].rename(columns={"ADMIN": "country_ne"})
    out.to_csv(TABLES / "Global_v5_Country_Cost_Water_Index.csv", index=False, encoding="utf-8-sig")
    return out


def attach_climate_and_hydrology(base: pd.DataFrame) -> pd.DataFrame:
    """Sample WorldClim v2.1 MAP & MAT and apply mean-preserving intra-country aridity downscaling."""
    coords = list(zip(base["longitude"].to_numpy(), base["latitude"].to_numpy()))
    with rasterio.open(RAW / "WorldClim_2_1/wc2.1_10m_bio_12.tif") as ds:
        map_vals = np.array([v[0] for v in ds.sample(coords)], dtype=np.float64)
        map_vals = np.where((map_vals < 0) | (map_vals > 20000), np.nan, map_vals)
    with rasterio.open(RAW / "WorldClim_2_1/wc2.1_10m_bio_1.tif") as ds:
        mat_vals = np.array([v[0] for v in ds.sample(coords)], dtype=np.float64)
        mat_vals = np.where((mat_vals < -80) | (mat_vals > 60), np.nan, mat_vals)

    b = base.copy()
    b["map_mm"] = np.nan_to_num(map_vals, nan=450.0)
    b["mat_c"] = np.nan_to_num(mat_vals, nan=15.0)

    # de Martonne Aridity Index I_ar = MAP / (MAT + 10); log-scaled intra-country spatial modulation
    # Mean-preserving within each country so national mean matches FAO AQUASTAT while arid basins
    # (e.g., Xinjiang, Rajasthan, Sindh) face stricter water caps than humid coastal basins!
    b["aridity_idx"] = b["map_mm"] / np.maximum(b["mat_c"] + 10.0, 5.0)
    log_ar = np.log1p(np.clip(b["aridity_idx"], 0.0, 100.0))
    ct_mean_log_ar = b.groupby("m49")["aridity_idx"].transform(lambda s: np.log1p(np.clip(s, 0.0, 100.0)).mean())
    # Modulate national water availability by +/- 18% based on intra-country aridity anomaly
    ar_mod = np.clip(1.0 + 0.12 * (log_ar - ct_mean_log_ar), 0.78, 1.22)
    b["water_avail_factor"] = np.clip(b["water_avail_national"] * ar_mod, 0.22, 0.92)

    # Component-conditional soil drainage feasibility from HWSD v2.0 `poor_drain_frac`
    b["drain_avail_factor"] = np.clip(1.0 - 0.60 * b["poor_drain_frac"].fillna(0.0), 0.40, 1.00)
    b["irrig_w_cap_spatial"] = np.clip(b["water_avail_factor"] * b["drain_avail_factor"], 0.15, 0.92)
    b["rainfed_w_cap_spatial"] = np.where(
        b["map_mm"] >= 550.0,
        np.clip((b["map_mm"] - 550.0) / 650.0, 0.0, 0.50) * b["drain_avail_factor"],
        0.0,
    )
    return b


def compute_wd_constraint_fractions(
    df_irr: pd.DataFrame, w_scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Partition E_WD expanded irrigated capacity (1 - w*d) into disjoint drainage-only,
    water-only, and joint water+drainage constraint fractions matching solve_lp_v5."""
    irr_sp = np.clip(df_irr["irrig_w_cap_spatial"].to_numpy(dtype=np.float64) * w_scale, 0.05, 0.95)
    w_av = np.clip(df_irr["water_avail_factor"].to_numpy(dtype=np.float64) * w_scale, 0.05, 0.95)
    d_av = np.clip(df_irr["drain_avail_factor"].to_numpy(dtype=np.float64), 0.20, 1.00)
    avail_exp = np.maximum(0.0, 1.0 - irr_sp)
    frac_d = np.maximum(0.0, w_av - irr_sp)
    frac_w = np.maximum(0.0, d_av - irr_sp)
    sum_single = frac_d + frac_w
    scale_down = np.where(sum_single > avail_exp, avail_exp / np.maximum(sum_single, 1e-12), 1.0)
    frac_d = frac_d * scale_down
    frac_w = frac_w * scale_down
    frac_wd = np.maximum(0.0, avail_exp - frac_d - frac_w)
    return frac_d, frac_w, frac_wd, avail_exp


def apply_wd_apportioned_om(
    cand_exp_zero_om: pd.DataFrame,
    df_exp: pd.DataFrame,
    r_disc: float,
    cost_jitter: float = 1.0,
    w_scale: float = 1.0,
) -> pd.DataFrame:
    """Charge $50 on drainage-only, $60 on water-only, and $110/ha/yr on jointly constrained fractions."""
    frac_d, frac_w, frac_wd, avail_exp = compute_wd_constraint_fractions(df_exp, w_scale=w_scale)
    eff_om = np.where(
        avail_exp > 1e-9,
        (50.0 * frac_d + 60.0 * frac_w + 110.0 * frac_wd) / np.maximum(avail_exp, 1e-9),
        0.0,
    )
    mlab_exp = df_exp["labor_logistics_mult"].to_numpy(dtype=np.float64) * cost_jitter
    yr_w1 = float(np.sum(1.0 / ((1.0 + r_disc) ** np.arange(1, 7))))
    pv_map = dict(zip(df_exp["base_row_id"].to_numpy(), eff_om * yr_w1 * mlab_exp))
    dw = cand_exp_zero_om["base_row_id"].map(pv_map).fillna(0.0).to_numpy(dtype=np.float64)
    c = cand_exp_zero_om.copy()
    c["total_farmer_cost_pv_usd_ha"] = c["total_farmer_cost_pv_usd_ha"] + dw
    c["farmer_npv_usd_ha"] = c["farmer_npv_usd_ha"] - dw
    c["whole_chain_npv_usd_ha"] = c["whole_chain_npv_usd_ha"] - dw
    return c


def load_v5_meta_responses() -> dict[tuple[str, str], dict]:
    """Load clean arm-level CHE-3-level REML + Empirical-Bayes responses from Global_v5_Multilevel_Meta_Matrix.csv."""
    df = pd.read_csv(TABLES / "Global_v5_Multilevel_Meta_Matrix.csv")
    pw_grand = df[df["group"] == "Material_3Cereals"].set_index("stratum")
    sub = df[df["group"] == "Cereal_x_Material"]

    out = {}
    for _, r in sub.iterrows():
        cr_raw, mat_raw = [s.strip() for s in str(r["stratum"]).split("|")]
        crop = cr_raw.lower()
        mat_key = next((k for k, v in ALL_META_MAP.items() if v == mat_raw), None)
        if not mat_key:
            continue
        k_st = int(r["k_studies"])
        # Use Empirical-Bayes partial-pooled mu & SE (stabilizes sparse cells while honoring crop differences)
        if pd.notna(r["eb_mu_ln"]) and k_st >= 1:
            mu_eb = float(r["eb_mu_ln"])
            se_eb = float(r["eb_se_ln"])
            df_t = max(float(r["df_cr2"]) if pd.notna(r["df_cr2"]) else 2.0, 2.0)
            tau_b2 = float(r["tau2_between"]) if pd.notna(r["tau2_between"]) else float(pw_grand.loc[mat_raw, "tau2_between"])
        else:
            # Zero-study cell fallback to pathway grand mean with wider uncertainty
            mu_eb = float(pw_grand.loc[mat_raw, "mu_ln"])
            se_eb = math.sqrt(float(pw_grand.loc[mat_raw, "se_inf_ln"]) ** 2 + 0.08 ** 2)
            df_t = max(float(pw_grand.loc[mat_raw, "df_cr2"]), 3.0)
            tau_b2 = float(pw_grand.loc[mat_raw, "tau2_between"])

        md_df_g = float(pw_grand.loc[mat_raw, "md_df_cr2"]) if pd.notna(pw_grand.loc[mat_raw].get("md_df_cr2")) else 3.0
        md_tb_g = float(pw_grand.loc[mat_raw, "md_tau2_between"]) if pd.notna(pw_grand.loc[mat_raw].get("md_tau2_between")) else 0.25
        md_df_t = max(float(r["md_df_cr2"]) if pd.notna(r.get("md_df_cr2")) else md_df_g, 2.0)
        md_tb = float(r["md_tau2_between"]) if pd.notna(r.get("md_tau2_between")) else md_tb_g

        out[(crop, mat_key)] = {
            "k_studies": k_st,
            "raw_mu_ln": float(r["mu_ln"]) if pd.notna(r["mu_ln"]) else mu_eb,
            "mu_ln": mu_eb,
            "se_ln": se_eb,
            "md_t_ha": float(r["eb_md_t_ha"]) if pd.notna(r.get("eb_md_t_ha")) else float(pw_grand.loc[mat_raw, "md_t_ha"]),
            "md_se_t_ha": float(r["eb_md_se_t_ha"]) if pd.notna(r.get("eb_md_se_t_ha")) else float(pw_grand.loc[mat_raw, "md_se_t_ha"]),
            "raw_md_t_ha": float(r["md_t_ha"]) if pd.notna(r.get("md_t_ha")) else float(pw_grand.loc[mat_raw, "md_t_ha"]),
            "df_t": df_t,
            "tau2_between": tau_b2,
            "md_df_t": md_df_t,
            "md_tau2_between": md_tb,
            "pooled_rel": max(0.0, math.exp(mu_eb) - 1.0),
            "raw_rel": max(0.0, math.exp(float(r["mu_ln"])) - 1.0) if pd.notna(r["mu_ln"]) else max(0.0, math.exp(mu_eb) - 1.0),
        }
    return out


def build_pathway_table_v5(
    base: pd.DataFrame,
    meta: dict,
    params: dict,
    allowed_materials: list[str],
    spatial_cost: bool = True,
    extra_water_annual_chn: float = 0.0,
    persistence_mode: str = "sustained_6yr",
    fodder_price_sa: float | None = None,
    water_shadow_extra_m3: float = 0.0,
    effluent_annual_chn: float = 0.0,
    horizon_years: int = 6,
    price_override_vec: np.ndarray | None = None,
    use_raw_meta: bool = False,
    unbounded_lnrr: bool = False,
    mc_draw: dict | None = None,
) -> pd.DataFrame:
    """Vectorized 6-year (or custom-horizon) NPV with stoichiometric GR, manure/straw caps, and sustained persistence."""
    r = mc_draw["discount_rate"] if mc_draw else params["discount_rate"]
    markup = mc_draw["quote_markup"] if mc_draw else params["quote_markup"]
    field_transfer = mc_draw["field_transfer"] if mc_draw else params["field_transfer_factor"]
    salt_base_mult = params["baseline_multiplier"]
    cost_jitter = mc_draw["cost_jitter"] if mc_draw else 1.0
    decay_slope = mc_draw["decay_slope"] if mc_draw else 1.0
    price_mult_vec = mc_draw["price_mult_vec"] if (mc_draw and "price_mult_vec" in mc_draw) else np.ones(len(base), dtype=np.float64)

    df_disc = 1.0 / (1.0 + r) ** np.arange(7)
    df_yield_disc = df_disc[1:].copy()
    if horizon_years < 6:
        df_yield_disc[horizon_years:] = 0.0
    yr_recur_0 = float(df_disc[:horizon_years].sum())
    yr_water_1 = float(df_disc[1 : horizon_years + 1].sum())

    if spatial_cost:
        m_lab = base["labor_logistics_mult"].to_numpy(dtype=np.float64) * cost_jitter
        m_trd = base["tradable_mat_mult"].to_numpy(dtype=np.float64) * cost_jitter
        m_fdk = base["feedstock_opp_mult"].to_numpy(dtype=np.float64) * cost_jitter
    else:
        m_lab = np.full(len(base), cost_jitter, dtype=np.float64)
        m_trd = np.full(len(base), cost_jitter, dtype=np.float64)
        m_fdk = np.full(len(base), cost_jitter, dtype=np.float64)

    # Optional South Asia / MENA livestock fodder opportunity price sensitivity ($55 or $75/t unattenuated!)
    if fodder_price_sa is not None:
        raw_straw_cost = np.where(base["is_high_fodder_region"].to_numpy(), fodder_price_sa, params["raw_price"] * m_fdk)
    else:
        raw_straw_cost = params["raw_price"] * m_fdk

    crop_raw = raw_straw_cost + (params["collection"] + params["distance_km"] * params["raw_freight"]) * m_lab
    man_raw = params["manure_raw"] * m_fdk + (params["manure_collection"] + params["distance_km"] * params["raw_freight"]) * m_lab
    prod_tr = (params["distance_km"] * params["product_freight"]) * m_lab

    # Transparent persistence profiles (zero hidden Year 4-6 zeroing!)
    def d_weights(mat: str) -> np.ndarray:
        if persistence_mode == "sustained_6yr":
            w_map = {
                "gypsum":        np.array([1.00, 0.95, 0.90, 0.85, 0.80, 0.75]),
                "gypsum_manure": np.array([1.00, 0.96, 0.92, 0.90, 0.88, 0.86]),
                "gypsum_straw":  np.array([1.00, 0.96, 0.92, 0.90, 0.88, 0.86]),
                "biochar":       np.array([1.00, 0.95, 0.90, 0.85, 0.80, 0.75]),
                "manure":        np.array([1.00, 0.75, 1.00, 0.75, 1.00, 0.75]),
                "compost":       np.array([1.00, 0.75, 1.00, 0.75, 1.00, 0.75]),
                "straw":         np.array([1.00, 1.00, 1.00, 1.00, 1.00, 1.00]),
            }
        elif persistence_mode == "equal_persistence":
            # Parity test: Gypsum+Manure uses the exact same decay schedule as solo Gypsum
            w_map = {
                "gypsum":        np.array([1.00, 0.95, 0.90, 0.85, 0.80, 0.75]),
                "gypsum_manure": np.array([1.00, 0.95, 0.90, 0.85, 0.80, 0.75]),
                "gypsum_straw":  np.array([1.00, 0.95, 0.90, 0.85, 0.80, 0.75]),
                "biochar":       np.array([1.00, 0.95, 0.90, 0.85, 0.80, 0.75]),
                "manure":        np.array([1.00, 0.75, 1.00, 0.75, 1.00, 0.75]),
                "compost":       np.array([1.00, 0.75, 1.00, 0.75, 1.00, 0.75]),
                "straw":         np.array([1.00, 1.00, 1.00, 1.00, 1.00, 1.00]),
            }
        elif persistence_mode == "rapid_decay":
            w_map = {
                "gypsum":        np.array([1.00, 0.85, 0.70, 0.55, 0.40, 0.25]),
                "gypsum_manure": np.array([1.00, 0.90, 0.80, 0.72, 0.65, 0.60]),
                "gypsum_straw":  np.array([1.00, 0.90, 0.80, 0.72, 0.65, 0.60]),
                "biochar":       np.array([1.00, 0.85, 0.70, 0.55, 0.40, 0.25]),
                "manure":        np.array([1.00, 0.65, 1.00, 0.65, 1.00, 0.65]),
                "compost":       np.array([1.00, 0.70, 1.00, 0.70, 1.00, 0.70]),
                "straw":         np.array([1.00, 1.00, 1.00, 1.00, 1.00, 1.00]),
            }
        elif persistence_mode == "rapid_decay_equal":
            w_map = {
                "gypsum":        np.array([1.00, 0.85, 0.70, 0.55, 0.40, 0.25]),
                "gypsum_manure": np.array([1.00, 0.85, 0.70, 0.55, 0.40, 0.25]),
                "gypsum_straw":  np.array([1.00, 0.85, 0.70, 0.55, 0.40, 0.25]),
                "biochar":       np.array([1.00, 0.85, 0.70, 0.55, 0.40, 0.25]),
                "manure":        np.array([1.00, 0.65, 1.00, 0.65, 1.00, 0.65]),
                "compost":       np.array([1.00, 0.70, 1.00, 0.70, 1.00, 0.70]),
                "straw":         np.array([1.00, 1.00, 1.00, 1.00, 1.00, 1.00]),
            }
        elif persistence_mode == "legacy_v4_cliff":
            w_map = {
                "gypsum":        np.array([1.00, 0.90, 0.80, 0.70, 0.00, 0.00]),
                "gypsum_manure": np.array([1.00, 0.92, 0.85, 0.80, 0.75, 0.70]),
                "gypsum_straw":  np.array([1.00, 0.92, 0.85, 0.80, 0.75, 0.70]),
                "biochar":       np.array([1.00, 0.85, 0.70, 0.00, 0.00, 0.00]),
                "manure":        np.array([1.00, 0.65, 1.00, 0.65, 1.00, 0.65]),
                "compost":       np.array([1.00, 0.70, 1.00, 0.70, 1.00, 0.70]),
                "straw":         np.array([1.00, 1.00, 1.00, 1.00, 1.00, 1.00]),
            }
        else:
            raise ValueError(persistence_mode)
        w = w_map[mat].copy()
        if decay_slope != 1.0 and mat in ("gypsum", "biochar", "gypsum_manure", "gypsum_straw"):
            # Smoothly tilt years 2..6 around baseline
            w[1:] = np.clip(1.0 - (1.0 - w[1:]) * decay_slope, 0.20, 1.00)
        return w

    # Unit delivered resource costs ($/t product)
    u_gypsum = params["gypsum_cost"] * (0.65 * m_trd + 0.35 * m_lab)
    u_manure = params["manure_product_DM_fraction"] * (
        man_raw / params["compost_yield"] + (params["compost_processing"] * 0.5 + params["compost_equipment"] * 0.5) * m_trd
    ) + prod_tr
    u_compost = (0.20 * crop_raw + 0.80 * man_raw) / params["compost_yield"] + (params["compost_processing"] + params["compost_equipment"]) * m_trd + prod_tr
    u_biochar = crop_raw / params["char_yield"] + (params["char_processing"] + params["char_equipment"]) * m_trd + prod_tr
    u_straw = raw_straw_cost + (params["collection"] * 0.8 + params["distance_km"] * 0.25 * params["raw_freight"]) * m_lab

    # Annual starter N cost for straw C:N immobilization: 35 kg N/ha/yr * $0.75/kg N * m_trd
    starter_n_annual = params["straw_starter_n_kg_ha"] * params["n_price_usd_kg"] * m_trd
    # Gypsum Year-0 dissolution leaching water cost (~400 m3/t) + basin-scarcity shadow price (unattenuated by labor wage, amplified in water-scarce basins)
    w_avail_vec = np.clip(base["water_avail_factor"].to_numpy(dtype=np.float64), 0.30, 1.0)
    shadow_m3_vec = (water_shadow_extra_m3 / w_avail_vec) if water_shadow_extra_m3 > 0 else 0.0
    gyp_dissolve_cost_per_t = params["gypsum_dissolve_m3_per_t"] * (
        params["water_pump_usd_m3"] * m_lab + shadow_m3_vec
    )

    # Vectorized grid-specific stoichiometric commercial gypsum dose (85% purity, clamped [5, 25] t/ha)
    gr_pure = base["stoich_gr_pure_t_ha"].to_numpy(dtype=np.float64)
    dose_gyp_solo_all = np.clip(gr_pure / params["gypsum_purity"], 5.0, 25.0)
    dose_gyp_co_all = np.clip(0.50 * gr_pure / params["gypsum_purity"], 3.0, 12.5)

    parts = []
    for crop in ["wheat", "rice", "maize"]:
        c_mask = (base["crop"] == crop).to_numpy()
        if not np.any(c_mask):
            continue
        z_crop = base.loc[c_mask]
        m_lab_c = m_lab[c_mask]
        sn_c = starter_n_annual[c_mask]
        gd_c = gyp_dissolve_cost_per_t[c_mask]

        y_phys_raw = z_crop["background_production_t_per_physical_ha"].to_numpy(dtype=np.float64)
        y_harv_raw = np.maximum(z_crop["background_yield_t_ha"].to_numpy(dtype=np.float64), 0.1)
        crop_intensity = np.clip(y_phys_raw / y_harv_raw, 1.0, 2.0)
        y_base = y_phys_raw * salt_base_mult
        # Biophysical attainable ceiling (transparent replacement for hidden abs_cap!)
        y_ceil = Y_CEILING_PER_HARVEST[crop] * crop_intensity
        max_dy_bio = np.maximum(0.25, y_ceil - y_base)

        # Yield-capped annual straw dose (t/ha/yr): cereal straw-to-grain ~1.15, bounded [2.5, 6.0] t/ha/yr
        dose_straw_c = np.clip(1.15 * y_base, 2.5, 6.0)
        dose_gyp_solo_c = dose_gyp_solo_all[c_mask]
        dose_gyp_co_c = dose_gyp_co_all[c_mask]

        base_p = price_override_vec[c_mask] if price_override_vec is not None else z_crop["producer_price_usd_per_t"].to_numpy(dtype=np.float64)
        p_grain = base_p * price_mult_vec[c_mask]
        net_price = p_grain - params["extra_harvest_cost_usd_t"] * m_lab_c

        for mat in allowed_materials:
            mr = meta[(crop, mat)]
            if mc_draw is not None:
                rel_raw = mc_draw["rel_map"][(crop, mat)]
                md_raw = mc_draw["md_map"][(crop, mat)]
            else:
                rel_raw = mr["raw_rel"] if use_raw_meta else mr["pooled_rel"]
                md_raw = mr["raw_md_t_ha"] if use_raw_meta else mr["md_t_ha"]
            rel_eff = rel_raw * field_transfer
            md_eff = md_raw * field_transfer
            w_vec = d_weights(mat)
            gains = rel_eff * w_vec

            # Dual-Metric CHE-REML Yield Response (prevents base-rate lnRR extrapolation on high-yield grids!):
            #   Per physical ha = min(y_base * rel_eff, md_eff * crop_intensity, max_dy_bio) * w_vec
            #   (with unbounded_lnrr=True retained as an explicit upper-bound sensitivity!)
            dy_rel_yr = y_base[:, None] * gains[None, :]
            if unbounded_lnrr:
                dy_yr = np.minimum(dy_rel_yr, max_dy_bio[:, None])
                ceil_bound_frac = float(np.mean(dy_rel_yr[:, :horizon_years] > max_dy_bio[:, None]))
            else:
                md_phys_yr = (md_eff * crop_intensity)[:, None] * w_vec[None, :]
                dy_yr = np.minimum(np.minimum(dy_rel_yr, md_phys_yr), max_dy_bio[:, None])
                ceil_bound_frac = float(np.mean(dy_rel_yr[:, :horizon_years] > md_phys_yr[:, :horizon_years]))
            dy_disc = np.sum(dy_yr * df_yield_disc[None, :], axis=1)
            dy_6yr = dy_yr[:, :horizon_years].sum(axis=1)

            # Pathway-specific dose vectors, resource costs, supplier margin, and Year-0 cash outlay
            n_c = len(z_crop)
            c_dm_yrs = np.zeros((n_c, 6), dtype=np.float64)
            m_dm_yrs = np.zeros((n_c, 6), dtype=np.float64)
            gyp_6yr_vec = np.zeros(n_c, dtype=np.float64)
            man_6yr_vec = np.zeros(n_c, dtype=np.float64)

            if mat == "gypsum":
                u_c = u_gypsum[c_mask]
                q_c = u_c * (1.0 + markup)
                dose_y0 = dose_gyp_solo_c
                gyp_6yr_vec = dose_y0
                mat_pv_farmer = q_c * dose_y0 * df_disc[0]
                mat_pv_res = u_c * dose_y0 * df_disc[0]
                field_pv = (params["initial_field"] * m_lab_c + gd_c * dose_y0) * df_disc[0]
                water_pv = (params["water_drainage_annual"] * 1.3 + extra_water_annual_chn + effluent_annual_chn) * yr_water_1 * m_lab_c
                yr0_out = -(q_c * dose_y0 + params["initial_field"] * m_lab_c + gd_c * dose_y0)
                dose_rep = dose_y0
            elif mat == "gypsum_manure":
                # Co-application: Year-0 50% GR gypsum + biennial FYM 10 t/ha in Years 0, 2, 4 (zero starter N)
                ug_c = u_gypsum[c_mask]
                qg_c = ug_c * (1.0 + markup)
                um_c = u_manure[c_mask]
                qm_c = um_c * (1.0 + markup)
                gyp_6yr_vec = dose_gyp_co_c
                in_yrs = [yr for yr in [0, 2, 4] if yr < horizon_years]
                d_m_co = 10.0
                for yr in in_yrs:
                    m_dm_yrs[:, yr] = d_m_co * params["manure_product_DM_fraction"] / params["compost_yield"]
                man_6yr_vec = np.full(n_c, d_m_co * len(in_yrs))
                pv_in = sum(df_disc[yr] for yr in in_yrs)
                mat_pv_farmer = qg_c * dose_gyp_co_c * df_disc[0] + qm_c * d_m_co * pv_in
                mat_pv_res = ug_c * dose_gyp_co_c * df_disc[0] + um_c * d_m_co * pv_in
                field_pv = (
                    (params["initial_field"] * m_lab_c + gd_c * dose_gyp_co_c) * df_disc[0]
                    + (params["initial_field"] * 0.65 * m_lab_c) * pv_in
                )
                water_pv = (params["water_drainage_annual"] * 1.15 + extra_water_annual_chn + effluent_annual_chn) * yr_water_1 * m_lab_c
                yr0_out = -(qg_c * dose_gyp_co_c + qm_c * d_m_co + params["initial_field"] * 1.65 * m_lab_c + gd_c * dose_gyp_co_c)
                u_c = ug_c
                q_c = qg_c
                dose_rep = dose_gyp_co_c
            elif mat == "gypsum_straw":
                # Co-application sensitivity: Year-0 50% GR gypsum + annual yield-capped straw + starter N
                ug_c = u_gypsum[c_mask]
                qg_c = ug_c * (1.0 + markup)
                us_c = u_straw[c_mask]
                qs_c = us_c * (1.0 + markup)
                gyp_6yr_vec = dose_gyp_co_c
                for yr in range(horizon_years):
                    c_dm_yrs[:, yr] = dose_straw_c * params["crop_dry_fraction"]
                mat_pv_farmer = qg_c * dose_gyp_co_c * df_disc[0] + qs_c * dose_straw_c * yr_recur_0
                mat_pv_res = ug_c * dose_gyp_co_c * df_disc[0] + us_c * dose_straw_c * yr_recur_0
                field_pv = (
                    (params["initial_field"] * m_lab_c + gd_c * dose_gyp_co_c) * df_disc[0]
                    + (params["compost_field_annual"] * m_lab_c + sn_c) * yr_recur_0
                )
                water_pv = (params["water_drainage_annual"] * 1.15 + extra_water_annual_chn + effluent_annual_chn) * yr_water_1 * m_lab_c
                yr0_out = -(qg_c * dose_gyp_co_c + qs_c * dose_straw_c + (params["initial_field"] + params["compost_field_annual"]) * m_lab_c + gd_c * dose_gyp_co_c + sn_c)
                u_c = ug_c  # store gypsum unit cost; full cost captured in mat_pv
                q_c = qg_c
                dose_rep = dose_gyp_co_c
            elif mat == "straw":
                u_c = u_straw[c_mask]
                q_c = u_c * (1.0 + markup)
                for yr in range(horizon_years):
                    c_dm_yrs[:, yr] = dose_straw_c * params["crop_dry_fraction"]
                mat_pv_farmer = q_c * dose_straw_c * yr_recur_0
                mat_pv_res = u_c * dose_straw_c * yr_recur_0
                field_pv = (params["compost_field_annual"] * m_lab_c + sn_c) * yr_recur_0
                water_pv = (params["water_drainage_annual"] * 0.8 + extra_water_annual_chn) * yr_water_1 * m_lab_c
                yr0_out = -(q_c * dose_straw_c + params["compost_field_annual"] * m_lab_c + sn_c)
                dose_rep = dose_straw_c
            elif mat == "manure":
                u_c = u_manure[c_mask]
                q_c = u_c * (1.0 + markup)
                in_yrs = [yr for yr in [0, 2, 4] if yr < horizon_years]
                d_m = 15.0
                for yr in in_yrs:
                    m_dm_yrs[:, yr] = d_m * params["manure_product_DM_fraction"] / params["compost_yield"]
                man_6yr_vec = np.full(n_c, d_m * len(in_yrs))
                pv_in = sum(df_disc[yr] for yr in in_yrs)
                mat_pv_farmer = q_c * d_m * pv_in
                mat_pv_res = u_c * d_m * pv_in
                field_pv = params["initial_field"] * 0.85 * pv_in * m_lab_c
                water_pv = (params["water_drainage_annual"] * 1.0 + extra_water_annual_chn) * yr_water_1 * m_lab_c
                yr0_out = -(q_c * d_m + params["initial_field"] * 0.85 * m_lab_c)
                dose_rep = np.full(n_c, d_m)
            elif mat == "compost":
                u_c = u_compost[c_mask]
                q_c = u_c * (1.0 + markup)
                in_yrs = [yr for yr in [0, 2, 4] if yr < horizon_years]
                d_c = 10.0
                for yr in in_yrs:
                    c_dm_yrs[:, yr] = d_c * 0.20 / params["compost_yield"]
                    m_dm_yrs[:, yr] = d_c * 0.80 / params["compost_yield"]
                pv_in = sum(df_disc[yr] for yr in in_yrs)
                mat_pv_farmer = q_c * d_c * pv_in
                mat_pv_res = u_c * d_c * pv_in
                field_pv = params["initial_field"] * 0.75 * pv_in * m_lab_c
                water_pv = (params["water_drainage_annual"] * 1.0 + extra_water_annual_chn) * yr_water_1 * m_lab_c
                yr0_out = -(q_c * d_c + params["initial_field"] * 0.75 * m_lab_c)
                dose_rep = np.full(n_c, d_c)
            elif mat == "biochar":
                u_c = u_biochar[c_mask]
                q_c = u_c * (1.0 + markup)
                d_b = 10.0
                c_dm_yrs[:, 0] = d_b / params["char_yield"]
                mat_pv_farmer = q_c * d_b * df_disc[0]
                mat_pv_res = u_c * d_b * df_disc[0]
                field_pv = params["initial_field"] * df_disc[0] * m_lab_c
                water_pv = (params["water_drainage_annual"] * 1.0 + extra_water_annual_chn) * yr_water_1 * m_lab_c
                yr0_out = -(q_c * d_b + params["initial_field"] * m_lab_c)
                dose_rep = np.full(n_c, d_b)
            else:
                raise ValueError(mat)

            tot_cost_pv_farmer = mat_pv_farmer + field_pv + water_pv
            tot_cost_pv_res = mat_pv_res + field_pv + water_pv
            farmer_npv = net_price * dy_disc - tot_cost_pv_farmer
            supplier_npv = mat_pv_farmer - mat_pv_res
            whole_chain_npv = net_price * dy_disc - tot_cost_pv_res

            z = z_crop[[
                "base_row_id", "grid_id", "country_id", "longitude", "latitude", "country", "m49",
                "crop", "system", "soil_type", "background_physical_ha", "producer_price_usd_per_t",
                "price_tier", "native_gypsic_frac", "calcareous_frac", "poor_drain_frac",
                "stoich_gr_pure_t_ha", "irrig_w_cap_spatial", "rainfed_w_cap_spatial",
                "water_avail_factor", "drain_avail_factor", "gypsum_6yr_cap_Mt",
            ]].copy()
            if price_override_vec is not None:
                z["producer_price_usd_per_t"] = base_p
            z["crop_intensity"] = crop_intensity
            z["material"] = mat
            z["dose_t_ha"] = dose_rep
            z["straw_dose_annual_t_ha"] = dose_straw_c if mat in ("straw", "gypsum_straw") else 0.0
            z["manure_dose_6yr_t_ha"] = man_6yr_vec
            z["gypsum_6yr_t_ha"] = gyp_6yr_vec
            z["delivered_quote_usd_t"] = q_c
            z["unit_resource_cost_usd_t"] = u_c
            z["total_farmer_cost_pv_usd_ha"] = tot_cost_pv_farmer
            z["year0_cash_outlay_usd_ha"] = yr0_out
            z["incremental_grain_6yr_t_ha"] = dy_6yr
            z["farmer_npv_usd_ha"] = farmer_npv
            z["supplier_npv_usd_ha"] = supplier_npv
            z["whole_chain_npv_usd_ha"] = whole_chain_npv
            z["ceil_bound_frac"] = ceil_bound_frac
            for yr in range(6):
                z[f"cereal_DM_y{yr}"] = c_dm_yrs[:, yr]
                z[f"manure_DM_y{yr}"] = m_dm_yrs[:, yr]
            parts.append(z)

    return pd.concat(parts, ignore_index=True)


def solve_lp_v5(
    scen_id: str,
    scen_label: str,
    df_cand: pd.DataFrame,
    base_scope: pd.DataFrame,
    resource: pd.DataFrame,
    w_cap_mode: str,
    crop_collectable: float,
    crop_dry_frac: float,
    manure_collectable: float,
    objective: str = "farmer_profit",
    relax_supply: bool = False,
    enforce_gypsum_sodic_only: bool = True,
    exclude_native_gypsic: bool = True,
    exclude_biochar_pure_sodic: bool = True,
    fixed_crop_shares: bool = False,
    w_scale: float = 1.0,
    require_profitable: bool | None = None,
    gypsum_cap_scale: float = 1.0,
    min_grain_6yr_t: float | None = None,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Solve spatially explicit 0.5-deg HiGHS LP with national biomass + gypsum caps."""
    allow_rain = w_cap_mode in ("drain_water_rainfed",)
    allow_exp = w_cap_mode in ("drain_only", "water_only", "irrig_full_hydro", "drain_water_rainfed")
    allowed_sys = ["irrigated"] + (["irrigated_expanded"] if allow_exp else []) + (["rainfed"] if allow_rain else [])

    d = df_cand[
        df_cand["system"].isin(allowed_sys)
        & df_cand["producer_price_usd_per_t"].notna()
        & (df_cand["m49"] != "000")
    ].copy()
    if enforce_gypsum_sodic_only:
        d = d[~((d["material"].isin(["gypsum", "gypsum_manure", "gypsum_straw"])) & (d["soil_type"] == "saline"))].copy()
    if exclude_biochar_pure_sodic:
        d = d[~((d["material"] == "biochar") & (d["soil_type"] == "sodic"))].copy()

    d = d.merge(resource[["m49", "cereal_residue_reported_t_year", "manure_t_DM_year"]], on="m49", how="left", validate="many_to_one")
    if not relax_supply:
        uses_c = d["cereal_DM_y0"].to_numpy() > 0
        uses_m = d["manure_DM_y0"].to_numpy() > 0
        ok = ((~uses_c) | d["cereal_residue_reported_t_year"].notna()) & ((~uses_m) | d["manure_t_DM_year"].notna())
        d = d[ok].copy()

    if objective == "farmer_profit":
        obj_col = "farmer_npv_usd_ha"
        req_prof = True if require_profitable is None else require_profitable
        if req_prof:
            d = d[(d["farmer_npv_usd_ha"] > 0) & (d["supplier_npv_usd_ha"] >= 0)].copy()
    elif objective == "whole_chain_profit":
        obj_col = "whole_chain_npv_usd_ha"
        d = d[d["whole_chain_npv_usd_ha"] > 0].copy()
    elif objective == "grain_reference":
        obj_col = "incremental_grain_6yr_t_ha"
        d = d[d["incremental_grain_6yr_t_ha"] > 0].copy()
        if require_profitable:
            d = d[(d["farmer_npv_usd_ha"] > 0) & (d["supplier_npv_usd_ha"] >= 0)].copy()
    else:
        raise ValueError(objective)

    d = d.reset_index(drop=True)
    if d.empty:
        return {"scenario_id": scen_id, "scenario_label": scen_label, "allocated_crop_area_Mha": 0.0}, pd.DataFrame(), pd.DataFrame()

    def compute_w_cap(df_in: pd.DataFrame) -> np.ndarray:
        sys_a = df_in["system"].to_numpy()
        irr_sp = np.clip(df_in["irrig_w_cap_spatial"].to_numpy(dtype=np.float64) * w_scale, 0.05, 0.95)
        w_av = np.clip(df_in["water_avail_factor"].to_numpy(dtype=np.float64) * w_scale, 0.05, 0.95)
        d_av = np.clip(df_in["drain_avail_factor"].to_numpy(dtype=np.float64), 0.20, 1.00)
        rf_sp = np.clip(df_in["rainfed_w_cap_spatial"].to_numpy(dtype=np.float64) * w_scale, 0.0, 0.65)

        if w_cap_mode == "uniform_050":
            return np.where(sys_a == "irrigated", 0.50, 0.0)
        if w_cap_mode == "spatial_base":
            return np.where(sys_a == "irrigated", irr_sp, 0.0)
        if w_cap_mode == "drain_only":
            # Shapley state {D}: unlocks drainage on irrigated land -> total = water_avail * 1.0
            return np.where(sys_a == "irrigated", irr_sp, np.maximum(0.0, w_av - irr_sp))
        if w_cap_mode == "water_only":
            # Shapley state {W}: unlocks water scarcity on irrigated land -> total = 1.0 * drain_avail
            return np.where(sys_a == "irrigated", irr_sp, np.maximum(0.0, d_av - irr_sp))
        if w_cap_mode == "irrig_full_hydro":
            # Shapley state {W, D}: unlocks both water & drainage on irrigated land -> total = 1.0
            return np.where(sys_a == "irrigated", irr_sp, np.maximum(0.0, 1.0 - irr_sp))
        if w_cap_mode == "drain_water_rainfed":
            # Full irrigated hydro + rainfed supplemental irrigation expansion (separate from irrigated Shapley!)
            rf_exp = np.maximum(rf_sp, 0.35 * w_av)
            return np.where(sys_a == "irrigated", irr_sp, np.where(sys_a == "irrigated_expanded", np.maximum(0.0, 1.0 - irr_sp), rf_exp))
        raise ValueError(w_cap_mode)

    b_sys = base_scope[base_scope["system"].isin(allowed_sys)].copy()
    b_sys["usable_ha"] = b_sys["background_physical_ha"].to_numpy() * compute_w_cap(b_sys)
    land_cap_ser = b_sys.groupby(["grid_id", "country_id", "system", "soil_type"])["usable_ha"].max()

    d["area_cap_ha"] = d["background_physical_ha"].to_numpy() * compute_w_cap(d)
    if fixed_crop_shares:
        # Lock each crop's maximum area to its exact proportional share of non-overlapping physical unit cap
        # Eliminates crop switching completely to isolate PURE amendment-choice switching!
        unit_sum_crop = b_sys.groupby(["grid_id", "country_id", "system", "soil_type"])["usable_ha"].transform("sum")
        unit_max_cap = b_sys.groupby(["grid_id", "country_id", "system", "soil_type"])["usable_ha"].transform("max")
        b_sys["fixed_crop_cap_ha"] = np.where(unit_sum_crop > 0, b_sys["usable_ha"] * (unit_max_cap / unit_sum_crop), 0.0)
        fc_map = b_sys.set_index("base_row_id")["fixed_crop_cap_ha"]
        d["area_cap_ha"] = d["base_row_id"].map(fc_map).fillna(0.0).to_numpy(dtype=np.float64)

    var_ub = d["area_cap_ha"].to_numpy().copy()
    if exclude_native_gypsic:
        is_g = d["material"].isin(["gypsum", "gypsum_manure", "gypsum_straw"]).to_numpy()
        var_ub = np.where(is_g, var_ub * np.clip(1.0 - d["native_gypsic_frac"].to_numpy(), 0.0, 1.0), var_ub)

    n = len(d)
    ix = np.arange(n)
    land_keys = list(dict.fromkeys(zip(d["grid_id"], d["country_id"], d["system"], d["soil_type"])))
    li = {k: i for i, k in enumerate(land_keys)}
    crop_keys = list(d["base_row_id"].unique())
    ci = {k: i for i, k in enumerate(crop_keys)}
    countries = sorted(d["m49"].unique())
    ct = {k: i for i, k in enumerate(countries)}

    ng, nr, nt = len(li), len(ci), len(ct)
    offset = ng + nr
    rows_idx = [
        np.array([li[k] for k in zip(d["grid_id"], d["country_id"], d["system"], d["soil_type"])]),
        ng + np.array([ci[k] for k in d["base_row_id"]]),
    ]
    vals_list = [np.ones(n), np.ones(n)]
    caps_list = [
        np.array([land_cap_ser[k] for k in land_keys], dtype=np.float64),
        d.groupby("base_row_id")["area_cap_ha"].first().reindex(crop_keys).to_numpy(dtype=np.float64),
    ]

    ctvec = np.array([ct[k] for k in d["m49"]])
    lookup = resource.set_index("m49").reindex(countries)
    cb = np.nan_to_num(lookup["cereal_residue_reported_t_year"].to_numpy(dtype=np.float64) * crop_collectable * crop_dry_frac, nan=0.0)
    mb = np.nan_to_num(lookup["manure_t_DM_year"].to_numpy(dtype=np.float64) * manure_collectable, nan=0.0)
    gb_map = d.groupby("m49")["gypsum_6yr_cap_Mt"].first().reindex(countries).fillna(DEFAULT_GYPSUM_6YR_CAP_MT).to_numpy(dtype=np.float64) * 1e6 * gypsum_cap_scale

    if not relax_supply:
        for yr in range(6):
            rows_idx.extend([offset + yr * 2 * nt + ctvec, offset + (yr * 2 + 1) * nt + ctvec])
            vals_list.extend([d[f"cereal_DM_y{yr}"].to_numpy(dtype=np.float64), d[f"manure_DM_y{yr}"].to_numpy(dtype=np.float64)])
            caps_list.extend([cb, mb])
        # National 6-year commercial gypsum supply cap (USGS mined + FGD agricultural share)
        rows_idx.append(offset + 12 * nt + ctvec)
        vals_list.append(d["gypsum_6yr_t_ha"].to_numpy(dtype=np.float64))
        caps_list.append(gb_map)
        n_constraints = offset + 13 * nt
    else:
        n_constraints = offset

    if min_grain_6yr_t is not None:
        rows_idx.append(np.full(n, n_constraints, dtype=np.int64))
        vals_list.append(-d["incremental_grain_6yr_t_ha"].to_numpy(dtype=np.float64))
        caps_list.append(np.array([-float(min_grain_6yr_t)], dtype=np.float64))
        n_constraints += 1

    A = coo_matrix((np.concatenate(vals_list), (np.concatenate(rows_idx), np.tile(ix, len(rows_idx)))), shape=(n_constraints, n)).tocsr()
    caps = np.concatenate(caps_list)
    bounds = np.column_stack([np.zeros(n), var_ub])

    obj_vals = d[obj_col].to_numpy(dtype=np.float64)
    scale = max(1.0, float(np.max(np.abs(obj_vals))))
    sol = linprog(-obj_vals / scale, A_ub=A, b_ub=caps, bounds=bounds, method="highs")
    assert sol.success, f"LP failed for {scen_id}: {sol.message}"

    x = np.maximum(sol.x, 0.0)
    excess = float(np.max((A @ x - caps) / np.maximum(caps, 1.0)))
    assert excess < 1e-5, f"Constraint violation {excess} in {scen_id}"

    sel = x > 1e-6
    alloc = d.loc[sel, [
        "base_row_id", "grid_id", "country_id", "longitude", "latitude", "country", "m49",
        "crop", "crop_intensity", "system", "soil_type", "material", "dose_t_ha",
        "straw_dose_annual_t_ha", "manure_dose_6yr_t_ha",
        "gypsum_6yr_t_ha", "delivered_quote_usd_t", "total_farmer_cost_pv_usd_ha",
        "farmer_npv_usd_ha", "supplier_npv_usd_ha", "whole_chain_npv_usd_ha",
        "incremental_grain_6yr_t_ha", "year0_cash_outlay_usd_ha",
    ]].copy()
    alloc["scenario_id"] = scen_id
    alloc["allocated_area_ha"] = x[sel]
    alloc["farmer_npv_usd"] = alloc["farmer_npv_usd_ha"] * alloc["allocated_area_ha"]
    alloc["supplier_npv_usd"] = alloc["supplier_npv_usd_ha"] * alloc["allocated_area_ha"]
    alloc["whole_chain_npv_usd"] = alloc["whole_chain_npv_usd_ha"] * alloc["allocated_area_ha"]
    alloc["incremental_grain_6yr_t"] = alloc["incremental_grain_6yr_t_ha"] * alloc["allocated_area_ha"]
    alloc["year0_cash_outlay_usd"] = alloc["year0_cash_outlay_usd_ha"] * alloc["allocated_area_ha"]
    alloc["gypsum_used_6yr_t"] = alloc["gypsum_6yr_t_ha"] * alloc["allocated_area_ha"]
    alloc["manure_dm_y0_t"] = d.loc[sel, "manure_DM_y0"].to_numpy(dtype=np.float64) * alloc["allocated_area_ha"].to_numpy()
    alloc["straw_dm_y0_t"] = d.loc[sel, "cereal_DM_y0"].to_numpy(dtype=np.float64) * alloc["allocated_area_ha"].to_numpy()
    man_dm_6yr = float(sum((d.loc[sel, f"manure_DM_y{yr}"].to_numpy(dtype=np.float64) * alloc["allocated_area_ha"].to_numpy()).sum() for yr in range(6))) / 1e6
    straw_dm_6yr = float(sum((d.loc[sel, f"cereal_DM_y{yr}"].to_numpy(dtype=np.float64) * alloc["allocated_area_ha"].to_numpy()).sum() for yr in range(6))) / 1e6

    ct_agg = alloc.groupby(["m49", "country"], as_index=False).agg(
        allocated_area_ha=("allocated_area_ha", "sum"),
        incremental_grain_6yr_t=("incremental_grain_6yr_t", "sum"),
        farmer_npv_usd=("farmer_npv_usd", "sum"),
        supplier_npv_usd=("supplier_npv_usd", "sum"),
        whole_chain_npv_usd=("whole_chain_npv_usd", "sum"),
        gypsum_used_6yr_t=("gypsum_used_6yr_t", "sum"),
    )
    ct_agg["scenario_id"] = scen_id

    # Check if gypsum, manure, or straw caps bound in any country
    gyp_binding_cts = man_binding_cts = straw_binding_cts = 0
    if not relax_supply and not alloc.empty:
        g_used = alloc.groupby("m49")["gypsum_used_6yr_t"].sum()
        g_cap_s = d.groupby("m49")["gypsum_6yr_cap_Mt"].first() * 1e6 * gypsum_cap_scale
        for c_m49, used_v in g_used.items():
            if used_v >= 0.99 * float(g_cap_s.get(c_m49, DEFAULT_GYPSUM_6YR_CAP_MT * 1e6 * gypsum_cap_scale)):
                gyp_binding_cts += 1
        m_cap_s = lookup["manure_t_DM_year"] * manure_collectable
        c_cap_s = lookup["cereal_residue_reported_t_year"] * crop_collectable * crop_dry_frac
        m_used_ct = alloc.groupby("m49")["manure_dm_y0_t"].sum()
        s_used_ct = alloc.groupby("m49")["straw_dm_y0_t"].sum()
        for c_m49, used_v in m_used_ct.items():
            cap_v = float(m_cap_s.get(c_m49, np.nan))
            if used_v > 0 and np.isfinite(cap_v) and cap_v > 0 and used_v >= 0.99 * cap_v:
                man_binding_cts += 1
        for c_m49, used_v in s_used_ct.items():
            cap_v = float(c_cap_s.get(c_m49, np.nan))
            if used_v > 0 and np.isfinite(cap_v) and cap_v > 0 and used_v >= 0.99 * cap_v:
                straw_binding_cts += 1

    mat_list_rep = ALL_MATS + (["gypsum_straw"] if "gypsum_straw" not in ALL_MATS else [])
    mat_areas = {f"area_{m}_Mha": round(float(alloc.loc[alloc["material"] == m, "allocated_area_ha"].sum()) / 1e6, 4) for m in mat_list_rep}
    soil_areas = {f"soil_{s}_Mha": round(float(alloc.loc[alloc["soil_type"] == s, "allocated_area_ha"].sum()) / 1e6, 4) for s in SOIL_TYPES}
    summary = {
        "scenario_id": scen_id,
        "scenario_label": scen_label,
        "objective": objective,
        "usable_land_cap_Mha": round(float(land_cap_ser.sum()) / 1e6, 4),
        "allocated_crop_area_Mha": round(float(alloc["allocated_area_ha"].sum()) / 1e6, 4),
        "incremental_grain_6yr_Mt": round(float(alloc["incremental_grain_6yr_t"].sum()) / 1e6, 4),
        "farmer_npv_BUSD": round(float(alloc["farmer_npv_usd"].sum()) / 1e9, 4),
        "supplier_npv_BUSD": round(float(alloc["supplier_npv_usd"].sum()) / 1e9, 4),
        "whole_chain_npv_BUSD": round(float(alloc["whole_chain_npv_usd"].sum()) / 1e9, 4),
        "year0_cash_outlay_BUSD": round(float(alloc["year0_cash_outlay_usd"].sum()) / 1e9, 4),
        "mean_farmer_npv_usd_ha": round(float(alloc["farmer_npv_usd"].sum() / max(alloc["allocated_area_ha"].sum(), 1.0)), 1),
        "gypsum_used_6yr_Mt": round(float(alloc["gypsum_used_6yr_t"].sum()) / 1e6, 3),
        "manure_used_6yr_Mt_DM": round(man_dm_6yr, 3),
        "straw_used_6yr_Mt_DM": round(straw_dm_6yr, 3),
        "gypsum_cap_binding_countries": gyp_binding_cts,
        "manure_cap_binding_countries": man_binding_cts,
        "straw_cap_binding_countries": straw_binding_cts,
        **mat_areas,
        **soil_areas,
    }
    return summary, alloc, ct_agg


def calc_allocation_shift(al_ref: pd.DataFrame, al_trg: pd.DataFrame, by_crop: bool) -> dict:
    """Decompose allocation changes between two LP solutions into retained, switched, and exited area."""
    keys = ["grid_id", "country_id", "system", "soil_type"] + (["crop"] if by_crop else [])
    if al_ref.empty:
        return {
            "a1_Mha": 0.0, "e0_Mha": 0.0, "retained_same_Mha": 0.0,
            "switched_Mha": 0.0, "exited_Mha": 0.0,
            "total_inversion_pct": 0.0, "pure_switch_pct": 0.0, "exit_pct": 0.0,
        }
    a1_p = al_ref.groupby(keys + ["material"])["allocated_area_ha"].sum().unstack(fill_value=0.0)
    if al_trg.empty:
        e0_p = pd.DataFrame(0.0, index=a1_p.index, columns=ALL_MATS)
    else:
        e0_p = al_trg.groupby(keys + ["material"])["allocated_area_ha"].sum().unstack(fill_value=0.0)
    idx_u = a1_p.index.union(e0_p.index)
    a1_p = a1_p.reindex(idx_u, fill_value=0.0)
    e0_p = e0_p.reindex(idx_u, fill_value=0.0)
    for m in ALL_MATS:
        if m not in a1_p.columns:
            a1_p[m] = 0.0
        if m not in e0_p.columns:
            e0_p[m] = 0.0
    a1_tot = float(a1_p[ALL_MATS].sum().sum()) / 1e6
    e0_tot = float(e0_p[ALL_MATS].sum().sum()) / 1e6
    ret_same = sum(float(np.minimum(a1_p[m], e0_p[m]).sum()) for m in ALL_MATS) / 1e6
    a1_u = a1_p[ALL_MATS].sum(axis=1)
    e0_u = e0_p[ALL_MATS].sum(axis=1)
    exited = float(np.maximum(a1_u - e0_u, 0.0).sum()) / 1e6
    switched = max(0.0, (a1_tot - ret_same) - exited)
    return {
        "a1_Mha": round(a1_tot, 4),
        "e0_Mha": round(e0_tot, 4),
        "retained_same_Mha": round(ret_same, 4),
        "switched_Mha": round(switched, 4),
        "exited_Mha": round(exited, 4),
        "total_inversion_pct": round((a1_tot - ret_same) / max(a1_tot, 1e-9) * 100.0, 2),
        "pure_switch_pct": round(switched / max(a1_tot, 1e-9) * 100.0, 2),
        "exit_pct": round(exited / max(a1_tot, 1e-9) * 100.0, 2),
    }


def scale_meta_responses(
    meta_in: dict,
    scale_all: float = 1.0,
    gm_scale_ln: float = 1.0,
    gm_scale_md: float = 1.0,
    gm_eq_gyp: bool = False,
) -> dict:
    """Create conservative / alternative meta-analysis response dictionaries for ranking-stability audits."""
    m = {k: dict(v) for k, v in meta_in.items()}
    for (cr, mat), d in m.items():
        if gm_eq_gyp and mat == "gypsum_manure":
            g = meta_in[(cr, "gypsum")]
            d["mu_ln"] = g["mu_ln"] * scale_all
            d["pooled_rel"] = max(0.0, math.exp(d["mu_ln"]) - 1.0)
            d["md_t_ha"] = g["md_t_ha"] * scale_all
        else:
            s_ln = scale_all * (gm_scale_ln if mat == "gypsum_manure" else 1.0)
            s_md = scale_all * (gm_scale_md if mat == "gypsum_manure" else 1.0)
            d["mu_ln"] = d["mu_ln"] * s_ln
            d["pooled_rel"] = max(0.0, math.exp(d["mu_ln"]) - 1.0)
            d["md_t_ha"] = d["md_t_ha"] * s_md
    return m


def run_hydrology_constraint_sensitivity(
    base: pd.DataFrame, meta: dict, p_base: dict, resource: pd.DataFrame, cb: float, cdf: float, mb: float
) -> pd.DataFrame:
    """Test Shapley water-vs-drainage decomposition stability across alternative constraint-strength mappings."""
    hydro_specs = [
        ("Base_cap",                   "Base (w=0.88-0.48*ws [0.28,0.88]; d=1-0.60*pd)",     0.88, 0.48, 0.28, 0.88, 0.60, 0.40, 1.0),
        ("Mild_water",                 "Milder water cap (w=0.95-0.24*ws [0.55,0.95])",       0.95, 0.24, 0.55, 0.95, 0.60, 0.40, 1.0),
        ("Strict_water",               "Stricter water cap (w=0.80-0.56*ws [0.15,0.80])",     0.80, 0.56, 0.15, 0.80, 0.60, 0.40, 1.0),
        ("Strict_drain",               "Stricter drainage penalty (d=1-0.90*pd [0.10,1.00])", 0.88, 0.48, 0.28, 0.88, 0.90, 0.10, 1.0),
        ("Mild_water_Strict_drain",    "Milder water + stricter drainage (d=1-0.90*pd)",      0.95, 0.24, 0.55, 0.95, 0.90, 0.10, 1.0),
        ("Mild_water_2x_DrainExposure","Milder water + 2x poor-drainage exposure (d=0.80)",   0.95, 0.24, 0.55, 0.95, 0.80, 0.20, 2.0),
    ]
    rows = []
    for spec_id, desc, w_int, w_slp, w_lo, w_hi, d_coef, d_lo, d_mult in hydro_specs:
        b = base.copy()
        ws_norm = np.clip(b["water_stress_pct"] / 100.0, 0.0, 1.25)
        w_nat = np.clip(w_int - w_slp * ws_norm, w_lo, w_hi)
        log_ar = np.log1p(np.clip(b["aridity_idx"], 0.0, 100.0))
        ct_mean = b.groupby("m49")["aridity_idx"].transform(lambda s: np.log1p(np.clip(s, 0.0, 100.0)).mean())
        ar_mod = np.clip(1.0 + 0.12 * (log_ar - ct_mean), 0.78, 1.22)
        b["water_avail_factor"] = np.clip(w_nat * ar_mod, max(0.10, w_lo - 0.06), min(0.98, w_hi + 0.04))
        eff_pd = np.clip(b["poor_drain_frac"].fillna(0.0) * d_mult, 0.0, 1.0)
        b["drain_avail_factor"] = np.clip(1.0 - d_coef * eff_pd, d_lo, 1.00)
        b["irrig_w_cap_spatial"] = np.clip(b["water_avail_factor"] * b["drain_avail_factor"], 0.10, 0.98)

        c_base = build_pathway_table_v5(b, meta, p_base, ALL_MATS, spatial_cost=True)
        b_irr = b[b["system"] == "irrigated"].copy()
        b_exp = b_irr.copy()
        b_exp["system"] = "irrigated_expanded"
        b_exp["base_row_id"] = b_exp["base_row_id"] + 1_000_000
        b_ie = pd.concat([b_irr, b_exp], ignore_index=True)

        c_d = pd.concat([c_base[c_base["system"] == "irrigated"], build_pathway_table_v5(b_exp, meta, p_base, ALL_MATS, spatial_cost=True, extra_water_annual_chn=50.0)], ignore_index=True)
        c_w = pd.concat([c_base[c_base["system"] == "irrigated"], build_pathway_table_v5(b_exp, meta, p_base, ALL_MATS, spatial_cost=True, extra_water_annual_chn=60.0)], ignore_index=True)
        c_wd_exp0 = build_pathway_table_v5(b_exp, meta, p_base, ALL_MATS, spatial_cost=True, extra_water_annual_chn=0.0)
        c_wd = pd.concat([c_base[c_base["system"] == "irrigated"], apply_wd_apportioned_om(c_wd_exp0, b_exp, p_base["discount_rate"])], ignore_index=True)

        s0, _, _ = solve_lp_v5(f"H0_{spec_id}", spec_id, c_base, b, resource, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True)
        sD, _, _ = solve_lp_v5(f"HD_{spec_id}", spec_id, c_d, b_ie, resource, "drain_only", cb, cdf, mb, "farmer_profit", False, True, True, True)
        sW, _, _ = solve_lp_v5(f"HW_{spec_id}", spec_id, c_w, b_ie, resource, "water_only", cb, cdf, mb, "farmer_profit", False, True, True, True)
        sWD, _, _ = solve_lp_v5(f"HWD_{spec_id}", spec_id, c_wd, b_ie, resource, "irrig_full_hydro", cb, cdf, mb, "farmer_profit", False, True, True, True)

        a0, aD, aW, aWD = s0["allocated_crop_area_Mha"], sD["allocated_crop_area_Mha"], sW["allocated_crop_area_Mha"], sWD["allocated_crop_area_Mha"]
        phi_D_a = 0.5 * (aD - a0) + 0.5 * (aWD - aW)
        phi_W_a = 0.5 * (aW - a0) + 0.5 * (aWD - aD)
        gap_a = aWD - a0

        g0, gD, gW, gWD = s0["incremental_grain_6yr_Mt"], sD["incremental_grain_6yr_Mt"], sW["incremental_grain_6yr_Mt"], sWD["incremental_grain_6yr_Mt"]
        phi_W_g = 0.5 * (gW - g0) + 0.5 * (gWD - gD)
        gap_g = gWD - g0

        n0, nD, nW, nWD = s0["farmer_npv_BUSD"], sD["farmer_npv_BUSD"], sW["farmer_npv_BUSD"], sWD["farmer_npv_BUSD"]
        phi_W_n = 0.5 * (nW - n0) + 0.5 * (nWD - nD)
        gap_n = nWD - n0

        rows.append({
            "spec_id": spec_id,
            "description": desc,
            "E0_area_Mha": round(a0, 4),
            "E_WD_area_Mha": round(aWD, 4),
            "irrig_hydro_gap_Mha": round(gap_a, 4),
            "shapley_water_Mha": round(phi_W_a, 4),
            "shapley_drainage_Mha": round(phi_D_a, 4),
            "shapley_water_area_pct": round(phi_W_a / max(gap_a, 1e-9) * 100.0, 1),
            "shapley_drainage_area_pct": round(phi_D_a / max(gap_a, 1e-9) * 100.0, 1),
            "shapley_water_grain_pct": round(phi_W_g / max(gap_g, 1e-9) * 100.0, 1),
            "shapley_water_npv_pct": round(phi_W_n / max(gap_n, 1e-9) * 100.0, 1),
            "E0_farmer_npv_BUSD": round(n0, 4),
            "E_WD_farmer_npv_BUSD": round(nWD, 4),
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(TABLES / "Global_v5_Hydrology_Constraint_Sensitivity.csv", index=False, encoding="utf-8-sig")
    return df_out


def get_meta_calibration_stats() -> dict:
    """Read live 3-cereal CHE-REML, observed-SD, and G+M calibration constants directly from Meta Matrix."""
    mm = pd.read_csv(TABLES / "Global_v5_Multilevel_Meta_Matrix.csv")
    r3 = mm[(mm["group"] == "Overall") & (mm["stratum"] == "Verified_core_amendments_3cereals")].iloc[0]
    rgm = mm[(mm["group"] == "Material_3Cereals") & (mm["stratum"] == "Gypsum+Manure/Compost")].iloc[0]
    mu_3c = float(r3["mu_ln"])
    reml3_3c = float(r3["reml3_pct"])
    obs_sd_pct = float(r3["strict_vw_pct"])
    obs_sd_mu = math.log(1.0 + obs_sd_pct / 100.0)
    gm_pct = float(rgm["reml3_pct"])
    gm_mu = float(rgm["mu_ln"])
    gm_lo_pct = float(rgm["ci_lo_pct"])
    gm_md = float(rgm["md_t_ha"])
    gm_md_lo = float(rgm["md_ci_lo_t_ha"])
    return {
        "reml3_3c": reml3_3c,
        "obs_sd_pct": obs_sd_pct,
        "obs_sd_scale": obs_sd_mu / mu_3c,
        "gm_pct": gm_pct,
        "gm_lo_pct": gm_lo_pct,
        "gm_lo_ln_scale": math.log(1.0 + gm_lo_pct / 100.0) / gm_mu,
        "gm_lo_md_scale": gm_md_lo / gm_md,
    }


def run_pathway_ranking_stability(
    base: pd.DataFrame, meta: dict, p_base: dict, resource: pd.DataFrame, cb: float, cdf: float, mb: float
) -> pd.DataFrame:
    """Audit core pathway ranking stability across Effect Size x Persistence x Material Supply regimes."""
    mcal = get_meta_calibration_stats()
    meta_obs_sd = scale_meta_responses(meta, scale_all=mcal["obs_sd_scale"])
    meta_gm_lo = scale_meta_responses(meta, gm_scale_ln=mcal["gm_lo_ln_scale"], gm_scale_md=mcal["gm_lo_md_scale"])
    meta_gm_eq = scale_meta_responses(meta, gm_eq_gyp=True)

    effect_specs = [
        ("Base_CHE_EB",          f"Base CHE-EB (+{mcal['reml3_3c']:.1f}% 3-cereal; +{mcal['gm_pct']:.1f}% G+M)", meta),
        ("ObsSD_Calibrated",     f"Observed-SD calibrated (+{mcal['obs_sd_pct']:.1f}% 3-cereal)",  meta_obs_sd),
        ("GM_CR2_Lower95",       f"G+M at 95% CR2 CI lower bound (+{mcal['gm_lo_pct']:.1f}%)",    meta_gm_lo),
        ("GM_Parity_With_Gypsum","G+M yield set equal to solo Gypsum",        meta_gm_eq),
    ]
    pers_specs = [
        ("sustained_6yr",     "Sustained 6-yr (G+M 0.86, Gyp 0.75 Yr6)"),
        ("equal_persistence", "Equal 6-yr persistence (G+M = Gyp = 0.75 Yr6)"),
        ("rapid_decay",       "Rapid decay (G+M 0.60, Gyp 0.25 Yr6)"),
        ("rapid_decay_equal", "Rapid equal decay (G+M = Gyp = 0.25 Yr6)"),
    ]
    supply_specs = [
        ("Base_supply",     1.0, 1.0, False),
        ("Tight_manure_50", 0.5, 1.0, False),
        ("Expanded_man_2x", 2.0, 1.0, False),
        ("Tight_gypsum_25", 1.0, 0.25, False),
    ]

    rows = []
    for eff_id, eff_lbl, m_use in effect_specs:
        for pers_id, pers_lbl in pers_specs:
            c_tmp = build_pathway_table_v5(base, m_use, p_base, ALL_MATS, spatial_cost=True, persistence_mode=pers_id)
            for sup_id, mb_mult, gyp_sc, rel_s in supply_specs:
                s, _, _ = solve_lp_v5(
                    f"RS_{eff_id}_{pers_id}_{sup_id}", eff_lbl, c_tmp, base, resource,
                    "spatial_base", cb, cdf, mb * mb_mult, "farmer_profit",
                    rel_s, True, True, True, False, gypsum_cap_scale=gyp_sc,
                )
                areas = {m: float(s[f"area_{m}_Mha"]) for m in ALL_MATS}
                ranked = sorted(areas.items(), key=lambda kv: kv[1], reverse=True)
                tot_a = float(s["allocated_crop_area_Mha"])
                ca_share = (areas["gypsum_manure"] + areas["gypsum"]) / max(tot_a, 1e-9) * 100.0
                rows.append({
                    "effect_regime": eff_id,
                    "effect_label": eff_lbl,
                    "persistence_regime": pers_id,
                    "persistence_label": pers_lbl,
                    "supply_regime": sup_id,
                    "allocated_area_Mha": round(tot_a, 4),
                    "grain_6yr_Mt": round(float(s["incremental_grain_6yr_Mt"]), 4),
                    "farmer_npv_BUSD": round(float(s["farmer_npv_BUSD"]), 4),
                    "rank1_pathway": ranked[0][0],
                    "rank1_Mha": round(ranked[0][1], 4),
                    "rank2_pathway": ranked[1][0],
                    "rank2_Mha": round(ranked[1][1], 4),
                    "gypsum_manure_Mha": round(areas["gypsum_manure"], 4),
                    "gypsum_Mha": round(areas["gypsum"], 4),
                    "manure_Mha": round(areas["manure"], 4),
                    "straw_Mha": round(areas["straw"], 4),
                    "compost_Mha": round(areas["compost"], 4),
                    "biochar_Mha": round(areas["biochar"], 4),
                    "ca_pathways_share_pct": round(ca_share, 1),
                    "gypsum_cap_binding_countries": int(s["gypsum_cap_binding_countries"]),
                    "manure_cap_binding_countries": int(s["manure_cap_binding_countries"]),
                })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(TABLES / "Global_v5_Pathway_Ranking_Stability.csv", index=False, encoding="utf-8-sig")
    return df_out


def run_correlated_monte_carlo(
    base_irr: pd.DataFrame, meta: dict, params_base: dict, resource: pd.DataFrame, cb: float, cdf: float, mb: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """500-draw Correlated Monte Carlo propagating joint yield/price/cost/hydrology/supply uncertainty
    across E0, matched-feasible-set objective switching (A1_fixed_matched -> E0_fixed), Shapley water
    bottleneck shares, and symmetric public-finance policy BCR rankings (preserving exact E0 RNG sequence)."""
    rng = np.random.default_rng(SEED)
    draws = []

    unit_keys = base_irr.groupby(["grid_id", "country_id", "longitude", "latitude", "country", "soil_type"], as_index=False)["background_physical_ha"].max()
    unit_idx_map = {(int(r.grid_id), int(r.country_id), str(r.soil_type)): i for i, r in unit_keys.iterrows()}
    prof_hits = np.zeros(len(unit_keys), dtype=np.int32)
    uncond_prof_hits = np.zeros(len(unit_keys), dtype=np.int32)
    npv_sum = np.zeros(len(unit_keys), dtype=np.float64)

    m49_arr = base_irr["m49"].to_numpy()
    unique_m49 = sorted(base_irr["m49"].unique())
    m49_to_i = {c: i for i, c in enumerate(unique_m49)}
    m49_idx = np.array([m49_to_i[c] for c in m49_arr])

    # Prebuild expanded-system base and regional infrastructure CAPEX lookup for paired MC hydrology/policy checks
    b_exp_tpl = base_irr.copy()
    b_exp_tpl["system"] = "irrigated_expanded"
    b_exp_tpl["base_row_id"] = b_exp_tpl["base_row_id"] + 1_000_000
    base_ie_mc = pd.concat([base_irr, b_exp_tpl], ignore_index=True)
    m_lab_base_map = base_irr.set_index("base_row_id")["labor_logistics_mult"].to_dict()
    ct_infra_map = (
        0.65 * base_irr.groupby("m49")["labor_logistics_mult"].first()
        + 0.35 * base_irr.groupby("m49")["tradable_mat_mult"].first()
    ).to_dict()
    wt_infra_fb = float(np.average(
        0.65 * base_irr["labor_logistics_mult"] + 0.35 * base_irr["tradable_mat_mult"],
        weights=base_irr["background_physical_ha"],
    ))

    def _crf(rate: float, n_yr: int) -> float:
        return rate * ((1.0 + rate) ** n_yr) / (((1.0 + rate) ** n_yr) - 1.0)

    # Cholesky of 3x3 cross-crop correlation (rho=0.50) and 6x6 cross-pathway correlation (rho=0.40)
    R_crop = np.array([[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]])
    L_crop = np.linalg.cholesky(R_crop)
    n_pw = len(ALL_MATS)
    R_pw = np.full((n_pw, n_pw), 0.40, dtype=np.float64)
    np.fill_diagonal(R_pw, 1.0)
    L_pw = np.linalg.cholesky(R_pw)
    crops_ord = ["wheat", "rice", "maize"]

    for i in range(N_MC):
        # 1. Jointly correlated Student-t responses across pathways (rho=0.40) and crops (rho=0.50),
        #    with shared pathway t_scale for lnRR and independent pathway t_scale_md for MD + md_tau2_between
        rel_map, md_map = {}, {}
        z_corr_mat = L_pw @ rng.standard_normal((n_pw, 3)) @ L_crop.T
        z_md_mat = L_pw @ rng.standard_normal((n_pw, 3)) @ L_crop.T
        for p_idx, mat in enumerate(ALL_MATS):
            df_t_pw = max(min(meta[(cr, mat)]["df_t"] for cr in crops_ord), 2.5)
            md_df_t_pw = max(min(meta[(cr, mat)]["md_df_t"] for cr in crops_ord), 2.5)
            t_scale = math.sqrt(df_t_pw / float(rng.chisquare(df_t_pw)))
            t_scale_md = math.sqrt(md_df_t_pw / float(rng.chisquare(md_df_t_pw)))
            for j, cr in enumerate(crops_ord):
                mr = meta[(cr, mat)]
                se_eff = math.sqrt(mr["se_ln"] ** 2 + (0.25 * mr["tau2_between"]) / max(mr["k_studies"], 2))
                ln_s = mr["mu_ln"] + z_corr_mat[p_idx, j] * t_scale * se_eff
                rel_map[(cr, mat)] = max(0.0, math.exp(np.clip(ln_s, -0.35, 1.25)) - 1.0)
                # Correlated MD draw (0.80 shared shock + 0.60 orthogonal noise) with independent t_scale_md & md_tau2
                z_md = 0.80 * z_corr_mat[p_idx, j] + 0.60 * z_md_mat[p_idx, j]
                md_se_eff = math.sqrt(mr["md_se_t_ha"] ** 2 + (0.25 * mr["md_tau2_between"]) / max(mr["k_studies"], 2))
                md_s = mr["md_t_ha"] + z_md * t_scale_md * md_se_eff
                md_map[(cr, mat)] = max(0.10, min(3.50, md_s))

        # 2. Correlated national grain price shocks (global shock SD=0.11 + national shock SD=0.10 => total ~+/-15% SD!)
        g_shock = rng.normal(0.0, 0.11)
        ct_shocks = np.exp(np.clip(g_shock + rng.normal(0.0, 0.10, size=len(unique_m49)), -0.45, 0.45))
        price_mult_vec = ct_shocks[m49_idx]

        # 3. Macro/technical/hydrological parameters (exact original RNG draw order preserved!)
        mc = {
            "rel_map": rel_map,
            "md_map": md_map,
            "price_mult_vec": price_mult_vec,
            "discount_rate": float(rng.uniform(0.03, 0.08)),
            "quote_markup": float(rng.uniform(0.05, 0.20)),
            "field_transfer": float(rng.triangular(0.65, 0.85, 1.00)),
            "cost_jitter": float(np.exp(np.clip(rng.normal(0.0, 0.15), -0.40, 0.40))),
            "decay_slope": float(rng.uniform(0.60, 1.50)),
        }
        w_scale = float(rng.uniform(0.80, 1.20))
        cand = build_pathway_table_v5(base_irr, meta, params_base, ALL_MATS, spatial_cost=True, mc_draw=mc)
        # Track unconditional pre-cap unit profitability (respecting sodic/gypsic/biochar biological exclusions)
        elig_mask = (
            cand["producer_price_usd_per_t"].notna()
            & (cand["m49"] != "000")
            & ~((cand["material"].isin(["gypsum", "gypsum_manure", "gypsum_straw"])) & (cand["soil_type"] == "saline"))
            & ~((cand["material"].isin(["gypsum", "gypsum_manure", "gypsum_straw"])) & (cand["native_gypsic_frac"] >= 0.999))
            & ~((cand["material"] == "biochar") & (cand["soil_type"] == "sodic"))
        )
        unc_max = cand.loc[elig_mask].groupby(["grid_id", "country_id", "soil_type"])["farmer_npv_usd_ha"].max()
        for k_u, mx_v in unc_max.items():
            idx = unit_idx_map.get((int(k_u[0]), int(k_u[1]), str(k_u[2])))
            if idx is not None and mx_v > 0:
                uncond_prof_hits[idx] += 1

        cb_i = cb * float(rng.uniform(0.7, 1.3))
        mb_i = mb * float(rng.uniform(0.7, 1.3))
        s, al, ct_e0 = solve_lp_v5(
            f"MC_{i}", "MC", cand, base_irr, resource, "spatial_base",
            cb_i, cdf, mb_i, "farmer_profit", False, True, True, True, False, w_scale=w_scale,
        )

        # 4. Paired MC Propagation of Matched-Feasible-Set Objective Switching (fixed crop)
        s_e0f, al_e0f, _ = solve_lp_v5(
            f"MC_E0F_{i}", "MC", cand, base_irr, resource, "spatial_base",
            cb_i, cdf, mb_i, "farmer_profit", False, True, True, True, True, w_scale=w_scale,
        )
        s_a1m, al_a1m, _ = solve_lp_v5(
            f"MC_A1M_{i}", "MC", cand, base_irr, resource, "spatial_base",
            cb_i, cdf, mb_i, "grain_reference", False, True, True, True, True, w_scale=w_scale, require_profitable=True,
        )
        s_a1s, al_a1s, _ = solve_lp_v5(
            f"MC_A1S_{i}", "MC", cand, base_irr, resource, "spatial_base",
            cb_i, cdf, mb_i, "grain_reference", False, True, True, True, True, w_scale=w_scale, require_profitable=False,
        )
        sh_match = calc_allocation_shift(al_a1m, al_e0f, by_crop=True)
        sh_sup = calc_allocation_shift(al_a1s, al_e0f, by_crop=True)
        npv_lift_match = (s_e0f["farmer_npv_BUSD"] / max(s_a1m["farmer_npv_BUSD"], 1e-6) - 1.0) * 100.0 if s_a1m["farmer_npv_BUSD"] > 1e-6 else np.nan
        grain_chg_match = (s_e0f["incremental_grain_6yr_Mt"] / max(s_a1m["incremental_grain_6yr_Mt"], 1e-6) - 1.0) * 100.0 if s_a1m["incremental_grain_6yr_Mt"] > 1e-6 else np.nan

        # 5. Paired MC Propagation of Shapley Hydrology & Symmetric Public-Finance Policy BCR Rankings
        r_i = mc["discount_rate"]
        yr_w1_i = float(np.sum(1.0 / ((1.0 + r_i) ** np.arange(1, 7))))
        amort_6yr_i = _crf(r_i, 25) * yr_w1_i
        loan15_mult_i = _crf(0.15, 3) / _crf(r_i, 3)
        mlab_c_i = cand["base_row_id"].map(m_lab_base_map).fillna(1.0).to_numpy(dtype=np.float64) * mc["cost_jitter"]

        def _make_exp(extra_w: float) -> pd.DataFrame:
            ce = cand.copy()
            ce["system"] = "irrigated_expanded"
            ce["base_row_id"] = ce["base_row_id"] + 1_000_000
            dw = extra_w * yr_w1_i * mlab_c_i
            ce["total_farmer_cost_pv_usd_ha"] = ce["total_farmer_cost_pv_usd_ha"] + dw
            ce["farmer_npv_usd_ha"] = ce["farmer_npv_usd_ha"] - dw
            ce["whole_chain_npv_usd_ha"] = ce["whole_chain_npv_usd_ha"] - dw
            return pd.concat([cand, ce], ignore_index=True)

        def _make_exp_wd() -> pd.DataFrame:
            ce0 = cand.copy()
            ce0["system"] = "irrigated_expanded"
            ce0["base_row_id"] = ce0["base_row_id"] + 1_000_000
            ce_wd = apply_wd_apportioned_om(ce0, b_exp_tpl, r_i, cost_jitter=mc["cost_jitter"], w_scale=w_scale)
            return pd.concat([cand, ce_wd], ignore_index=True)

        s_d, _, ct_d = solve_lp_v5(f"MC_D_{i}", "MC", _make_exp(50.0), base_ie_mc, resource, "drain_only", cb_i, cdf, mb_i, "farmer_profit", False, True, True, True, False, w_scale=w_scale)
        s_w, _, ct_w = solve_lp_v5(f"MC_W_{i}", "MC", _make_exp(60.0), base_ie_mc, resource, "water_only", cb_i, cdf, mb_i, "farmer_profit", False, True, True, True, False, w_scale=w_scale)
        s_wd, _, ct_wd = solve_lp_v5(f"MC_WD_{i}", "MC", _make_exp_wd(), base_ie_mc, resource, "irrig_full_hydro", cb_i, cdf, mb_i, "farmer_profit", False, True, True, True, False, w_scale=w_scale)

        a0, aD, aW, aWD = s["allocated_crop_area_Mha"], s_d["allocated_crop_area_Mha"], s_w["allocated_crop_area_Mha"], s_wd["allocated_crop_area_Mha"]
        gap_a = max(aWD - a0, 1e-6)
        phi_W = 0.5 * (aW - a0) + 0.5 * (aWD - aD)
        phi_D = 0.5 * (aD - a0) + 0.5 * (aWD - aW)
        shap_w_pct = phi_W / gap_a * 100.0
        shap_d_pct = phi_D / gap_a * 100.0

        def _infra_bcr(s_trg: dict, ct_trg: pd.DataFrame, nom_capex: float) -> float:
            da = s_trg["allocated_crop_area_Mha"] - a0
            dwc = s_trg["whole_chain_npv_BUSD"] - s["whole_chain_npv_BUSD"]
            if da <= 1e-4:
                return np.nan
            a_ref_s = ct_e0.set_index("m49")["allocated_area_ha"] if not ct_e0.empty else pd.Series(dtype=float)
            a_trg_s = ct_trg.set_index("m49")["allocated_area_ha"] if not ct_trg.empty else pd.Series(dtype=float)
            d_s = a_trg_s.sub(a_ref_s, fill_value=0.0).clip(lower=0.0)
            if d_s.sum() > 1e-6:
                im = float(np.average([ct_infra_map.get(k, wt_infra_fb) for k in d_s.index], weights=d_s.to_numpy()))
            else:
                im = wt_infra_fb
            cap_reg = nom_capex * im * mc["cost_jitter"]
            cost_6yr_B = (cap_reg * da * 1e6 / 1e9) * amort_6yr_i
            return dwc / max(cost_6yr_B * 1.15, 1e-9)

        fd_mc, fw_mc, fwd_mc, _ = compute_wd_constraint_fractions(base_irr, w_scale=w_scale)
        ha_irr = base_irr["background_physical_ha"].to_numpy(dtype=np.float64)
        Wd_mc = float(np.sum(ha_irr * fd_mc))
        Ww_mc = float(np.sum(ha_irr * fw_mc))
        Wwd_mc = float(np.sum(ha_irr * fwd_mc))
        nom_capex_wd_mc = (1500.0 * Wd_mc + 3500.0 * Ww_mc + 4000.0 * Wwd_mc) / max(Wd_mc + Ww_mc + Wwd_mc, 1e-9)

        bcr_drain = _infra_bcr(s_d, ct_d, 1500.0)
        bcr_water = _infra_bcr(s_w, ct_w, 3500.0)
        bcr_joint = _infra_bcr(s_wd, ct_wd, nom_capex_wd_mc)
        bcr_joint_leak20 = bcr_joint / 1.20 if np.isfinite(bcr_joint) else np.nan

        # Targeted credit guarantee (<= $500/ha uniform binding rationing) & Blanket Year-0 20% subsidy (vs r_loan=15%)
        c_cap500 = cand[-cand["year0_cash_outlay_usd_ha"] <= 500.0]
        s_c500, _, _ = solve_lp_v5(f"MC_C500_{i}", "MC", c_cap500, base_irr, resource, "spatial_base", cb_i, cdf, mb_i, "farmer_profit", False, True, True, True, False, w_scale=w_scale)
        if not al.empty:
            unlk_m = -al["year0_cash_outlay_usd_ha"] > 500.0
            gvol_B = float((-al.loc[unlk_m, "year0_cash_outlay_usd_ha"] * al.loc[unlk_m, "allocated_area_ha"]).sum()) / 1e9
            fisc_g_B = gvol_B * 0.10 * 1.20
            dwc_g = s["whole_chain_npv_BUSD"] - s_c500["whole_chain_npv_BUSD"]
            bcr_guar500 = dwc_g / max(fisc_g_B * 1.15, 1e-9) if fisc_g_B > 1e-6 else np.nan
        else:
            bcr_guar500 = np.nan

        c_r15 = cand.copy()
        c_r15["farmer_npv_usd_ha"] = c_r15["farmer_npv_usd_ha"] - (-c_r15["year0_cash_outlay_usd_ha"]) * (loan15_mult_i - 1.0)
        s_r15, _, _ = solve_lp_v5(f"MC_R15_{i}", "MC", c_r15, base_irr, resource, "spatial_base", cb_i, cdf, mb_i, "farmer_profit", False, True, True, True, False, w_scale=w_scale)
        c_sub20 = c_r15.copy()
        c_sub20["farmer_npv_usd_ha"] = c_sub20["farmer_npv_usd_ha"] + (-c_sub20["year0_cash_outlay_usd_ha"]) * 0.20 * loan15_mult_i
        s_sub20, al_sub20, _ = solve_lp_v5(f"MC_S20_{i}", "MC", c_sub20, base_irr, resource, "spatial_base", cb_i, cdf, mb_i, "farmer_profit", False, True, True, True, False, w_scale=w_scale)
        if not al_sub20.empty:
            fisc_sub_B = float((-al_sub20["year0_cash_outlay_usd_ha"] * 0.20 * al_sub20["allocated_area_ha"]).sum()) / 1e9
            dwc_sub = s_sub20["whole_chain_npv_BUSD"] - s_r15["whole_chain_npv_BUSD"]
            bcr_sub20 = dwc_sub / max(fisc_sub_B * 1.15, 1e-9) if fisc_sub_B > 1e-6 else np.nan
        else:
            bcr_sub20 = np.nan

        draws.append({
            "draw": i,
            "area_Mha": s.get("allocated_crop_area_Mha", 0.0),
            "grain_6yr_Mt": s.get("incremental_grain_6yr_Mt", 0.0),
            "farmer_npv_BUSD": s.get("farmer_npv_BUSD", 0.0),
            "whole_chain_npv_BUSD": s.get("whole_chain_npv_BUSD", 0.0),
            "year0_cash_BUSD": s.get("year0_cash_outlay_BUSD", 0.0),
            **{f"{m}_Mha": s.get(f"area_{m}_Mha", 0.0) for m in ALL_MATS},
            "pure_obj_switch_pct": sh_match["pure_switch_pct"],
            "pure_obj_exit_pct": sh_match["exit_pct"],
            "pure_obj_total_pct": sh_match["total_inversion_pct"],
            "pure_obj_npv_lift_pct": round(float(npv_lift_match), 2) if np.isfinite(npv_lift_match) else np.nan,
            "pure_obj_grain_delta_pct": round(float(grain_chg_match), 2) if np.isfinite(grain_chg_match) else np.nan,
            "supcap_switch_pct": sh_sup["pure_switch_pct"],
            "supcap_exit_pct": sh_sup["exit_pct"],
            "shapley_water_share_pct": round(float(shap_w_pct), 2),
            "shapley_drain_share_pct": round(float(shap_d_pct), 2),
            "bcr_drain_mcf115": round(float(bcr_drain), 3) if np.isfinite(bcr_drain) else np.nan,
            "bcr_water_mcf115": round(float(bcr_water), 3) if np.isfinite(bcr_water) else np.nan,
            "bcr_joint_mcf115": round(float(bcr_joint), 3) if np.isfinite(bcr_joint) else np.nan,
            "bcr_joint_leak20_mcf115": round(float(bcr_joint_leak20), 3) if np.isfinite(bcr_joint_leak20) else np.nan,
            "bcr_guar500_mcf115": round(float(bcr_guar500), 3) if np.isfinite(bcr_guar500) else np.nan,
            "bcr_sub20_mcf115": round(float(bcr_sub20), 3) if np.isfinite(bcr_sub20) else np.nan,
        })
        if not al.empty:
            grp = al.groupby(["grid_id", "country_id", "soil_type"])["farmer_npv_usd"].sum()
            for k_u, v_npv in grp.items():
                idx = unit_idx_map.get((int(k_u[0]), int(k_u[1]), str(k_u[2])))
                if idx is not None and v_npv > 0:
                    prof_hits[idx] += 1
                    npv_sum[idx] += float(v_npv)
        if (i + 1) % 50 == 0:
            print(f"   Paired MC progress: {i + 1}/{N_MC} draws complete...", flush=True)

    df_draws = pd.DataFrame(draws)
    unit_keys["mc_prob_lp_selected"] = np.round(prof_hits / N_MC, 4)
    unit_keys["mc_prob_uncond_profitable"] = np.round(uncond_prof_hits / N_MC, 4)
    unit_keys["mc_prob_profitable"] = unit_keys["mc_prob_lp_selected"]
    unit_keys["mc_mean_npv_usd"] = np.round(npv_sum / N_MC, 1)

    # Summarize paired MC stability across objective switching, Shapley hydrology, pathway & policy rankings
    stab_rows = []
    metric_specs = [
        ("pure_obj_switch_pct",      "Matched-set pure objective material switching (%)"),
        ("pure_obj_exit_pct",        "Matched-set pure objective cap-induced exit (%)"),
        ("pure_obj_npv_lift_pct",    "Matched-set pure objective NPV gain (%)"),
        ("pure_obj_grain_delta_pct", "Matched-set pure objective grain change (%)"),
        ("supcap_switch_pct",        "Supply-capped grain->profit material switching (%)"),
        ("supcap_exit_pct",          "Supply-capped grain->profit unprofitable exit (%)"),
        ("shapley_water_share_pct",  "Shapley irrigated water-scarcity area share (%)"),
        ("bcr_guar500_mcf115",       "Targeted guarantee BCR (<= $500/ha, 100% rationed)"),
        ("bcr_drain_mcf115",         "Targeted subsurface drainage BCR (MCF=1.15)"),
        ("bcr_water_mcf115",         "Targeted water conveyance BCR (MCF=1.15)"),
        ("bcr_joint_mcf115",         "Targeted joint hydrology BCR (MCF=1.15)"),
        ("bcr_joint_leak20_mcf115",  "Joint hydrology BCR under 20% cost overrun/leakage"),
        ("bcr_sub20_mcf115",         "Blanket Year-0 20% subsidy BCR (vs r_loan=15%)"),
    ]
    for col, lbl in metric_specs:
        v = df_draws[col].dropna()
        stab_rows.append({
            "metric": col,
            "description": lbl,
            "n_valid_draws": int(len(v)),
            "median": round(float(v.median()), 2),
            "p05": round(float(v.quantile(0.05)), 2),
            "p95": round(float(v.quantile(0.95)), 2),
            "prob_gt_1": round(float((v > 1.0).mean() * 100.0), 1) if "bcr_" in col else None,
        })

    # Add rank-preservation & dominance probabilities
    ca_top1 = ((df_draws["gypsum_manure_Mha"] + df_draws["gypsum_Mha"]) / np.maximum(df_draws["area_Mha"], 1e-6) >= 0.50).mean() * 100.0
    gm_top1 = (df_draws["gypsum_manure_Mha"] > df_draws[["gypsum_Mha", "manure_Mha", "compost_Mha", "biochar_Mha", "straw_Mha"]].max(axis=1)).mean() * 100.0
    gyp_top1 = (df_draws["gypsum_Mha"] > df_draws[["gypsum_manure_Mha", "manure_Mha", "compost_Mha", "biochar_Mha", "straw_Mha"]].max(axis=1)).mean() * 100.0
    ca_leads = ((df_draws[["gypsum_manure_Mha", "gypsum_Mha"]].max(axis=1)) > df_draws[["manure_Mha", "compost_Mha", "biochar_Mha", "straw_Mha"]].max(axis=1)).mean() * 100.0
    v_pol = df_draws.dropna(subset=["bcr_guar500_mcf115", "bcr_drain_mcf115", "bcr_water_mcf115", "bcr_joint_mcf115", "bcr_sub20_mcf115"])
    for r_id, r_desc, prob_val in [
        ("prob_ca_pathways_rank1",         "Calcium pathway (Gypsum+Manure or Gypsum) ranks #1 (%)", ca_leads),
        ("prob_ca_pathways_gt50pct_area",  "Gypsum+Manure + Gypsum exceed 50% of viable area (%)",   ca_top1),
        ("prob_gm_rank1",                  "Gypsum+Manure ranks #1 individually (%)",                gm_top1),
        ("prob_gypsum_rank1",              "Solo Gypsum ranks #1 individually (%)",                  gyp_top1),
        ("prob_guar_gt_drain",             "Targeted guarantee BCR > Targeted drainage BCR (%)",     float((v_pol["bcr_guar500_mcf115"] > v_pol["bcr_drain_mcf115"]).mean() * 100.0)),
        ("prob_drain_gt_water",            "Targeted drainage BCR > Targeted conveyance BCR (%)",    float((v_pol["bcr_drain_mcf115"] > v_pol["bcr_water_mcf115"]).mean() * 100.0)),
        ("prob_drain_gt_joint",            "Targeted drainage BCR > Joint hydrology BCR (%)",        float((v_pol["bcr_drain_mcf115"] > v_pol["bcr_joint_mcf115"]).mean() * 100.0)),
        ("prob_water_gt_joint",            "Targeted conveyance BCR > Joint hydrology BCR (%)",      float((v_pol["bcr_water_mcf115"] > v_pol["bcr_joint_mcf115"]).mean() * 100.0)),
        ("prob_joint_gt_sub20",            "Joint hydrology BCR > Blanket 20% subsidy BCR (%)",      float((v_pol["bcr_joint_mcf115"] > v_pol["bcr_sub20_mcf115"]).mean() * 100.0)),
        ("prob_full_policy_rank_preserved","Full hierarchy Guar > Drain > {Joint,Water} > Sub (%)",  float(((v_pol["bcr_guar500_mcf115"] > v_pol["bcr_drain_mcf115"]) & (v_pol["bcr_drain_mcf115"] > np.maximum(v_pol["bcr_joint_mcf115"], v_pol["bcr_water_mcf115"])) & (np.minimum(v_pol["bcr_joint_mcf115"], v_pol["bcr_water_mcf115"]) > v_pol["bcr_sub20_mcf115"])).mean() * 100.0)),
        ("prob_joint_leak20_lt_1",         "Joint hydrology BCR < 1.0 under 20% cost leakage (%)",   float((v_pol["bcr_joint_leak20_mcf115"] < 1.0).mean() * 100.0)),
    ]:
        stab_rows.append({
            "metric": r_id, "description": r_desc, "n_valid_draws": int(len(v_pol)),
            "median": round(float(prob_val), 1), "p05": None, "p95": None, "prob_gt_1": None,
        })
    df_stab = pd.DataFrame(stab_rows)
    return df_draws, unit_keys, df_stab


def load_coapp_subgroup_meta(meta_in: dict, group_prefix: str) -> dict:
    """Replace gypsum_manure crop x material response with feedstock-specific subgroup CHE-REML/EB."""
    sub_df = pd.read_csv(TABLES / "Global_v5_CoApp_OrganicSource_Subgroups.csv")
    sub = sub_df[sub_df["group"] == group_prefix]
    if sub.empty:
        raise ValueError(f"Missing subgroup {group_prefix} in Global_v5_CoApp_OrganicSource_Subgroups.csv")
    m = {k: dict(v) for k, v in meta_in.items()}
    for _, r in sub.iterrows():
        cr = str(r["stratum"]).split("|")[0].strip().lower()
        key = (cr, "gypsum_manure")
        if key in m:
            mu_eb = float(r["eb_mu_ln"])
            md_eb = float(r["eb_md_t_ha"])
            m[key]["raw_mu_ln"] = float(r["mu_ln"])
            m[key]["mu_ln"] = mu_eb
            m[key]["se_ln"] = float(r["se_inf_ln"])
            m[key]["df_t"] = max(float(r["df_cr2"]), 2.0)
            m[key]["pooled_rel"] = max(0.0, math.exp(mu_eb) - 1.0)
            m[key]["raw_rel"] = max(0.0, math.exp(float(r["mu_ln"])) - 1.0)
            m[key]["md_t_ha"] = md_eb
            m[key]["raw_md_t_ha"] = float(r["md_t_ha"])
    return m


def run_grain_npv_pareto_frontier(
    base: pd.DataFrame,
    cand_base: pd.DataFrame,
    resource: pd.DataFrame,
    cb: float,
    cdf: float,
    mb: float,
    alloc_a1_fixed: pd.DataFrame,
    s_e0_fixed: dict,
    s_a1_fixed: dict,
    alloc_a1_free: pd.DataFrame,
    s_e0_free: dict,
    s_a1_free: dict,
) -> pd.DataFrame:
    """Compute exact 21-point Grain-vs-Farmer-NPV Pareto frontiers on matched feasible sets
    (same land, water, national material caps, and NPV > 0 profitability screening)."""
    rows = []
    configs = [
        ("FixedCrop_Matched", True,  alloc_a1_fixed, s_e0_fixed, s_a1_fixed),
        ("FreeCrop_Matched",  False, alloc_a1_free,  s_e0_free,  s_a1_free),
    ]
    for cfg_name, fix_crop, al_a1, s_e0, s_a1 in configs:
        g_lo = float(s_e0["incremental_grain_6yr_Mt"])
        g_hi = float(s_a1["incremental_grain_6yr_Mt"])
        npv_e0 = float(s_e0["farmer_npv_BUSD"])
        npv_a1 = float(s_a1["farmer_npv_BUSD"])
        for step_idx in range(21):
            lam = step_idx / 20.0
            g_target_mt = g_lo + lam * (g_hi - g_lo)
            min_g_t = max(0.0, g_target_mt * 1e6 - (1e3 if step_idx == 20 else 0.0))
            s_p, al_p, _ = solve_lp_v5(
                f"PF_{cfg_name}_{step_idx}", cfg_name, cand_base, base, resource,
                "spatial_base", cb, cdf, mb, "farmer_profit",
                False, True, True, True, fix_crop, require_profitable=True,
                min_grain_6yr_t=min_g_t,
            )
            sh = calc_allocation_shift(al_a1, al_p, by_crop=True)
            npv_p = float(s_p["farmer_npv_BUSD"])
            g_p = float(s_p["incremental_grain_6yr_Mt"])
            npv_gain_captured_pct = (
                (npv_p - npv_e0 * 0.0 - npv_a1) / max(npv_e0 - npv_a1, 1e-9) * 100.0
            )
            rows.append({
                "frontier_type": cfg_name,
                "fixed_crop_shares": fix_crop,
                "lambda_grain_weight": round(lam, 2),
                "min_grain_target_Mt": round(g_target_mt, 4),
                "allocated_area_Mha": s_p["allocated_crop_area_Mha"],
                "incremental_grain_6yr_Mt": g_p,
                "grain_share_of_A1_pct": round(g_p / max(g_hi, 1e-9) * 100.0, 2),
                "grain_loss_vs_A1_Mt": round(g_hi - g_p, 4),
                "farmer_npv_BUSD": npv_p,
                "npv_gain_vs_A1_BUSD": round(npv_p - npv_a1, 4),
                "npv_gain_captured_pct": round(npv_gain_captured_pct, 1),
                "npv_loss_vs_E0_BUSD": round(npv_e0 - npv_p, 4),
                "pure_switch_vs_A1_pct": sh["pure_switch_pct"],
                "switched_area_Mha": sh["switched_Mha"],
                "area_gypsum_Mha": s_p["area_gypsum_Mha"],
                "area_gypsum_manure_Mha": s_p["area_gypsum_manure_Mha"],
                "area_straw_Mha": s_p["area_straw_Mha"],
                "area_manure_Mha": s_p["area_manure_Mha"],
            })
    df_pf = pd.DataFrame(rows)
    df_pf.to_csv(TABLES / "Global_v5_Grain_NPV_Pareto_Frontier.csv", index=False, encoding="utf-8-sig")
    return df_pf


def run_coapp_breakeven_persistence(
    base: pd.DataFrame, meta: dict, p_base: dict, resource: pd.DataFrame, cb: float, cdf: float, mb: float
) -> pd.DataFrame:
    """Quantify exactly how many extra years or how much Yr-6 retention Gypsum+Manure needs
    relative to solo Gypsum to outperform solo Gypsum (at unit level and national LP scale)."""
    # Build helper evaluating custom 6-yr weight vector on gypsum_manure against fixed solo gypsum [1.0..0.75]
    rows = []
    # Part 1: Extra years of co-app advantage beyond Year 3 (before which 13 field studies end)
    # Solo gypsum base = [1.00, 0.95, 0.90, 0.85, 0.80, 0.75].
    # Equal-through-Year-K scenarios match gypsum through Yr K (0=never diverges/equal, 1=Yr4 only, 2=Yr4-5, 3=Yr4-6 base)
    w_solo = np.array([1.00, 0.95, 0.90, 0.85, 0.80, 0.75])
    w_gm_base = np.array([1.00, 0.96, 0.92, 0.90, 0.88, 0.86])

    def _eval_gm_profile(label: str, desc: str, w_gm_custom: np.ndarray, horizon_yr: int = 6, reapp_manure_yrs: tuple[int, ...] = (0, 2, 4)) -> dict:
        c = build_pathway_table_v5(base, meta, p_base, ALL_MATS, spatial_cost=True, persistence_mode="equal_persistence", horizon_years=horizon_yr)
        # Recompute gypsum_manure yield gain using w_gm_custom, and optionally custom manure reapplication years
        mask_gm = c["material"] == "gypsum_manure"
        # Simple clean factor ratio per grid for yield response (since md/ceil bound is linear per year weight ratio)
        # Build exact table by calling a lightweight override via temporary copy on base for precision:
        c_gm_rows = []
        r = p_base["discount_rate"]
        markup = p_base["quote_markup"]
        df_disc = 1.0 / (1.0 + r) ** np.arange(7)
        df_yield_disc = df_disc[1:].copy()
        if horizon_yr < 6:
            df_yield_disc[horizon_yr:] = 0.0
        yr_water_1 = float(df_disc[1 : horizon_yr + 1].sum())

        m_lab = base["labor_logistics_mult"].to_numpy(dtype=np.float64)
        m_trd = base["tradable_mat_mult"].to_numpy(dtype=np.float64)
        m_fdk = base["feedstock_opp_mult"].to_numpy(dtype=np.float64)
        man_raw = p_base["manure_raw"] * m_fdk + (p_base["manure_collection"] + p_base["distance_km"] * p_base["raw_freight"]) * m_lab
        prod_tr = (p_base["distance_km"] * p_base["product_freight"]) * m_lab
        u_gyp = p_base["gypsum_cost"] * (0.65 * m_trd + 0.35 * m_lab)
        u_man = p_base["manure_product_DM_fraction"] * (
            man_raw / p_base["compost_yield"] + (p_base["compost_processing"] * 0.5 + p_base["compost_equipment"] * 0.5) * m_trd
        ) + prod_tr
        gd_all = p_base["gypsum_dissolve_m3_per_t"] * p_base["water_pump_usd_m3"] * m_lab
        gr_pure = base["stoich_gr_pure_t_ha"].to_numpy(dtype=np.float64)
        dose_co = np.clip(0.50 * gr_pure / p_base["gypsum_purity"], 3.0, 12.5)

        for cr in ["wheat", "rice", "maize"]:
            cm = (base["crop"] == cr).to_numpy()
            if not np.any(cm):
                continue
            zc = base.loc[cm]
            mr = meta[(cr, "gypsum_manure")]
            rel_eff = mr["pooled_rel"] * p_base["field_transfer_factor"]
            md_eff = mr["md_t_ha"] * p_base["field_transfer_factor"]
            y_phys = zc["background_production_t_per_physical_ha"].to_numpy(dtype=np.float64)
            y_harv = np.maximum(zc["background_yield_t_ha"].to_numpy(dtype=np.float64), 0.1)
            ci = np.clip(y_phys / y_harv, 1.0, 2.0)
            y_base = y_phys * p_base["baseline_multiplier"]
            max_dy_bio = np.maximum(0.25, Y_CEILING_PER_HARVEST[cr] * ci - y_base)
            dy_yr = np.minimum(
                np.minimum(y_base[:, None] * (rel_eff * w_gm_custom)[None, :], (md_eff * ci)[:, None] * w_gm_custom[None, :]),
                max_dy_bio[:, None],
            )
            dy_disc = np.sum(dy_yr * df_yield_disc[None, :], axis=1)
            dy_tot = dy_yr[:, :horizon_yr].sum(axis=1)
            net_p = zc["producer_price_usd_per_t"].to_numpy(dtype=np.float64) - p_base["extra_harvest_cost_usd_t"] * m_lab[cm]

            in_yrs = [yr for yr in reapp_manure_yrs if yr < horizon_yr]
            pv_in = sum(df_disc[yr] for yr in in_yrs)
            d_m_co = 10.0
            qg, qm = u_gyp[cm] * (1.0 + markup), u_man[cm] * (1.0 + markup)
            mat_pv_f = qg * dose_co[cm] * df_disc[0] + qm * d_m_co * pv_in
            mat_pv_r = u_gyp[cm] * dose_co[cm] * df_disc[0] + u_man[cm] * d_m_co * pv_in
            field_pv = (p_base["initial_field"] * m_lab[cm] + gd_all[cm] * dose_co[cm]) * df_disc[0] + (p_base["initial_field"] * 0.65 * m_lab[cm]) * pv_in
            water_pv = p_base["water_drainage_annual"] * 1.15 * yr_water_1 * m_lab[cm]
            tot_f = mat_pv_f + field_pv + water_pv
            tot_r = mat_pv_r + field_pv + water_pv

            sub_c = c[(c["material"] == "gypsum_manure") & (c["crop"] == cr)].copy()
            sub_c["total_farmer_cost_pv_usd_ha"] = tot_f
            sub_c["incremental_grain_6yr_t_ha"] = dy_tot
            sub_c["farmer_npv_usd_ha"] = net_p * dy_disc - tot_f
            sub_c["supplier_npv_usd_ha"] = mat_pv_f - mat_pv_r
            sub_c["whole_chain_npv_usd_ha"] = net_p * dy_disc - tot_r
            sub_c["manure_dose_6yr_t_ha"] = d_m_co * len(in_yrs)
            for yr in range(6):
                sub_c[f"manure_DM_y{yr}"] = (d_m_co * p_base["manure_product_DM_fraction"] / p_base["compost_yield"]) if yr in in_yrs else 0.0
            c_gm_rows.append(sub_c)

        c_new = pd.concat([c[~mask_gm]] + c_gm_rows, ignore_index=True)
        # Dual-eligible irrigated sodic/saline-sodic cell NPV comparison
        irr_elig = c_new[
            (c_new["system"] == "irrigated")
            & (c_new["soil_type"].isin(["sodic", "saline_sodic"]))
            & (c_new["native_gypsic_frac"] < 0.999)
            & c_new["producer_price_usd_per_t"].notna()
        ]
        piv_npv = irr_elig.pivot_table(index="base_row_id", columns="material", values="farmer_npv_usd_ha", aggfunc="first")
        ha_map = base.set_index("base_row_id")["background_physical_ha"].to_dict()
        both = piv_npv.dropna(subset=["gypsum", "gypsum_manure"])
        w_ha = both.index.map(ha_map).to_numpy(dtype=np.float64)
        gm_wins_unit_pct = float(np.sum(w_ha[both["gypsum_manure"] > both["gypsum"]]) / max(w_ha.sum(), 1.0) * 100.0)
        med_diff = weighted_median((both["gypsum_manure"] - both["gypsum"]).to_numpy(dtype=np.float64), w_ha)

        s_lp, _, _ = solve_lp_v5(f"BP_{label}", desc, c_new, base, resource, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True)
        areas = {m: float(s_lp[f"area_{m}_Mha"]) for m in ALL_MATS}
        rk = sorted(areas.items(), key=lambda kv: kv[1], reverse=True)
        return {
            "regime_id": label,
            "description": desc,
            "horizon_yr": horizon_yr,
            "gm_yr6_weight": round(float(w_gm_custom[min(horizon_yr - 1, 5)]), 2),
            "manure_n_applications": len([yr for yr in reapp_manure_yrs if yr < horizon_yr]),
            "unit_gm_beats_gypsum_area_pct": round(gm_wins_unit_pct, 1),
            "unit_median_npv_diff_gm_minus_gyp_usd_ha": round(med_diff, 1),
            "lp_rank1_pathway": rk[0][0],
            "lp_gypsum_Mha": round(areas["gypsum"], 4),
            "lp_gypsum_manure_Mha": round(areas["gypsum_manure"], 4),
            "lp_farmer_npv_BUSD": s_lp["farmer_npv_BUSD"],
            "lp_grain_6yr_Mt": s_lp["incremental_grain_6yr_Mt"],
        }

    # 1. Observed 3-yr window (no Yr4-6 extrapolation) vs Equal Yr6 vs Yr6 retention sweep
    rows.append(_eval_gm_profile("Horizon_3yr_ObservedOnly", "3-yr observed window (w=[1.00,0.96,0.92], 2 manure apps)", w_gm_base, horizon_yr=3))
    rows.append(_eval_gm_profile("Horizon_3yr_EqualDecay", "3-yr observed window (equal G+M=Gyp decay [1.00,0.95,0.90], 2 manure apps)", w_solo, horizon_yr=3))
    rows.append(_eval_gm_profile("Horizon_3yr_SingleManureApp", "3-yr window with SINGLE Yr-0 manure app (no Yr-2 reapplication cost)", w_solo, horizon_yr=3, reapp_manure_yrs=(0,)))
    for yr6_w in [0.60, 0.70, 0.75, 0.80, 0.83, 0.86, 0.90]:
        w_sweep = np.round(np.linspace(1.0, yr6_w, 6), 4)
        if abs(yr6_w - 0.86) < 1e-6:
            w_sweep = w_gm_base.copy()
        rows.append(_eval_gm_profile(f"Yr6_w_{int(round(yr6_w*100))}", f"6-yr linear decay to Yr-6 retention {yr6_w:.2f} (vs solo Gyp 0.75)", w_sweep, horizon_yr=6))
    # 2. Extra years of residual advantage beyond Year 3 (k = 0, 1, 2, 3 yr diverging above solo gypsum)
    for k_ext in [0, 1, 2, 3]:
        w_ext = w_solo.copy()
        if k_ext >= 1:
            w_ext[3 : 3 + k_ext] = w_gm_base[3 : 3 + k_ext]
        rows.append(_eval_gm_profile(f"ExtraAdv_{k_ext}yr_postYr3", f"G+M matches Gyp Yr1-3 then holds +{k_ext} yr residual advantage in Yr4-{3+k_ext}", w_ext, horizon_yr=6))
    # 3. Single Year-0 manure app over 6 yr (mirrors 10/13 single-application trials under sustained vs equal persistence)
    rows.append(_eval_gm_profile("SingleManureApp_6yr_BasePers", "6-yr horizon with SINGLE Yr-0 FYM (no Yr2/Yr4 cost) & base persistence", w_gm_base, horizon_yr=6, reapp_manure_yrs=(0,)))
    rows.append(_eval_gm_profile("SingleManureApp_6yr_EqualPers", "6-yr horizon with SINGLE Yr-0 FYM (no Yr2/Yr4 cost) & equal persistence", w_solo, horizon_yr=6, reapp_manure_yrs=(0,)))

    df_bp = pd.DataFrame(rows)
    df_bp.to_csv(TABLES / "Global_v5_CoApp_Breakeven_Persistence.csv", index=False, encoding="utf-8-sig")
    return df_bp


def export_parameter_ledger(params_base: dict) -> None:
    """Export 100% transparent ledger of EVERY model parameter & Monte Carlo distribution (zero hidden knobs)."""
    rows = [
        ("Economic", "discount_rate", params_base["discount_rate"], "yr^-1", "Uniform(0.03, 0.08)", "Social/institutional real discount rate; decoupled from smallholder loan rate in policy module"),
        ("Economic", "quote_markup", params_base["quote_markup"], "fraction", "Uniform(0.05, 0.20)", "Supplier delivered margin over unit resource cost"),
        ("Economic", "extra_harvest_cost_usd_t", params_base["extra_harvest_cost_usd_t"], "USD/t (China=1.0)", "Scaled by labor_logistics_mult", "Marginal harvesting, threshing & handling cost per extra t grain"),
        ("Economic", "national_grain_price_shock", 1.00, "multiplier", "LogNormal(global SD=0.11 + country SD=0.10)", "Correlated world + domestic cereal producer price volatility (~+/-15% SD)"),
        ("Economic", "fodder_price_sa", 20.0, "USD/t raw straw (sens: $55, $75 unattenuated)", "South Asia/MENA sensitivity", "Unattenuated South Asia & MENA livestock fodder opportunity price sensitivity"),
        ("Economic", "tenant_horizon_years", 6, "years (sens: 2 yr)", "Sensitivity scenario", "Short 2-yr tenure security truncation vs 6-yr reclamation horizon"),
        ("Economic", "price_feedback_elasticity", -0.35, "elasticity", "Sens: endogenous + flat -10%", "National staple grain supply-price demand elasticity sensitivity"),
        ("Economic", "cost_jitter", 1.00, "multiplier", "LogNormal(0, 0.15)", "Joint supply-chain cost uncertainty across labor, tradables & feedstocks"),
        ("Agronomic", "baseline_multiplier", params_base["baseline_multiplier"], "fraction", "Fixed (1.00 sensitivity tested)", "Salt-depressed plot baseline yield relative to 5-arcmin MapSPAM grid average"),
        ("Agronomic", "field_transfer_factor", params_base["field_transfer_factor"], "fraction", "Triangular(0.65, 0.85, 1.00)", "On-farm realization factor vs controlled research-plot meta-analysis gains (1.00 & 0.70 tested)"),
        ("Agronomic", "dual_metric_yield_bound", "min(y_base*r_cm, MD_cm*I_c)", "t/ha/yr", "Joint Student-t(df_cr2), rho_crop=0.50, rho_pw=0.40", f"Dual-metric CHE-REML (lnRR + MD) with independent MD Student-t + tau2_MD; observed-SD calibrated sensitivity (+{get_meta_calibration_stats()['obs_sd_pct']:.1f}% vs +{get_meta_calibration_stats()['reml3_3c']:.1f}%) and G+M shrinkage tested"),
        ("Agronomic", "exclude_biochar_pure_sodic", True, "boolean", "Enforced (False sens. tested)", "Excludes unacidified alkaline biochar from k=0 pure sodic soils across LP, MC, and carbon sweeps"),
        ("Persistence", "gypsum_biochar_6yr_profile", "[1.00,0.95,0.90,0.85,0.80,0.75]", "yr 1..6 weight", "decay_slope Uniform(0.60, 1.50)", "Sustained 6-yr persistence (rapid_decay, equal_persistence & legacy_cliff sensitivities tested)"),
        ("Persistence", "gypsum_manure_6yr_profile", "[1.00,0.96,0.92,0.90,0.88,0.86]", "yr 1..6 weight", "decay_slope Uniform(0.60, 1.50)", "Combined 50% GR gypsum + biennial manure persistence (equal-persistence parity with solo gypsum also tested)"),
        ("Persistence", "manure_compost_6yr_profile", "[1.00,0.75,1.00,0.75,1.00,0.75]", "yr 1..6 weight", "Fixed biennial schedule", "Biennial reapplication in Years 0, 2, 4"),
        ("Dosing", "gypsum_stoichiometric_solo", "clip(GR_pure/0.85, 5, 25)", "t/ha (Year 0)", "HWSD2 0-20 cm D1 component GR", "USDA Handbook 60 stoichiometric GR (0-20 cm -> ESP 10%), 85% purity, 0 on native gypsic >=2% wt"),
        ("Dosing", "gypsum_dissolution_water", "400 m3/t @ $0.015/m3 (+0.035 shadow sens)", "USD/t gypsum", "Scaled by labor_logistics_mult", "Year-0 irrigation water pumping cost to dissolve CaSO4.2H2O (+$0.035/m3 shadow water & $35/ha/yr effluent tested)"),
        ("Dosing", "gypsum_manure_coapp_dose", "50% GR (3-12.5 t/ha) + 10 t FYM Yr0,2,4", "t/ha", "HWSD2 GR + national manure cap", "Matches verified Gypsum+Manure/Compost trials (zero starter N; gypsum_straw sensitivity also modeled)"),
        ("Dosing", "straw_annual_dose", "clip(1.15*y_base, 2.5, 6.0)", "t/ha/yr", "Grid yield-capped", "On-site cereal straw return capped by local crop residue production (+35 kg N/ha/yr starter N)"),
        ("Dosing", "biochar_compost_manure_doses", "10 (Yr0) / 10 (Yr0,2,4) / 15 (Yr0,2,4)", "t/ha", "Fixed", "Standard field reclamation application schedules"),
        ("Supply", "crop_collectable_manure_collectable", "0.10 / 0.05", "fraction", "Uniform(0.7x, 1.3x); sens 2.5%-10% manure", "National collectable cereal residue (85% DM) and all-species livestock manure pools (OMD 2020 + 2019 cattle/chicken backfill)"),
        ("Supply", "gypsum_6yr_national_cap", "USGS mined + FGD (~30% agri)", "Mt / 6 yr", "Fixed national cap (sens: 25% cap)", "Explicit national industrial/mined gypsum supply cap enforced in HiGHS LP"),
        ("Supply", "glw4_2020_manure_transport", "5-arcmin BFL/CTL/PGS/CHK/ALL_LU rasters", "t DM km^-2 yr^-1", "Model-scaled vs Diesel $0.12/t/km vs Two-leg $0.417/t/km; 2.5%-10%", "Mass-conserving single-use transport LP disaggregating backfilled national collectable manure caps across India & Pakistan"),
        ("Hydrology", "water_avail_factor", "AQUASTAT SDG 6.4.2 x WorldClim aridity", "fraction [0.22,0.92]", "w_scale Uniform(0.80, 1.20); 6 alt. cap strengths", "Mean-preserving intra-country aridity downscaling of FAO AQUASTAT water stress; Shapley water share across 6 constraint strengths"),
        ("Hydrology", "drain_avail_factor", "1 - 0.60 * poor_drain_frac", "fraction [0.40,1.00]", "HWSD2 salt-conditional (sens: d=0.90 & 2x exposure)", "Natural soil drainage feasibility from HWSD v2.0 salt-affected components"),
        ("Hydrology", "gsasmap_v1_harmonized", "Topsoil 0-30 cm (codes 2-11) & Profile 0-100 cm", "class code [1-15]", "USDA vs Inclusive vs MissingZone (code 15)", "Depth- and threshold-harmonized cross-check against FAO GSASmap v1.0.0 across exact common coverage & 3.81 Mha No-Data mask"),
        ("Hydrology", "delta_scgl_sggl_native_gyp", "Excl. native gypsic >=2% wt (19.7% irr. sodic/saline-sodic)", "fraction", "Delta sensitivity scenario", "Checks E0 invariance when zeroing deltaic WRB SCgl/SGgl gypsum flags in Myanmar/Bangladesh/Malaysia"),
        ("Policy_GHG", "amendment_marginal_boundary", "Strict (Amended - Unamended) per water regime; org-N subst=0.50", "t CO2e/ha", "Standalone CF->AWD water transition", "Both CH4 and N2O isolate amendment effects; excludes basal-N AWD shift (computed separately) and applies 0.50 organic-N synthetic-N substitution + MCF=1.15"),
        ("Policy_GHG", "rice_ch4_base_cf", "EFc=1.19 kg/ha/d x 115 d (3.695 t CO2e/ha/season)", "t CO2e/ha/season", "GWP100 CH4=27.0, N2O=273", "IPCC 2019 Refinement Vol. 4 Ch. 5 Eq. 5.1-5.3 continuously flooded rice paddy baseline scaled by crop_intensity"),
        ("Policy_GHG", "paddy_sfw_cfoa", "SFw=1.00 (CF) / 0.55 (AWD); ROA_prod=(7.5, 5.0, 5.0) t/ha/yr; 71.64% DM->0.50 eq * CFOA_comp=0.17", "dimensionless / t ha-1 yr-1", "CF vs AWD/aerobic timing", "IPCC 2019 Table 5.12 & 5.14: manure=7.5, compost=5.0, co-applied FYM=5.0 t product/ha/yr; 71.64%-DM FYM aligned to 50%-DM compost equiv (x1.4328 * CFOA 0.17); straw dry-wt x 0.85"),
        ("Policy_GHG", "gypsum_ch4_suppression_6yr", "[0.55, 0.40, 0.25, 0.15, 0.05, 0.00] (6-yr mean 23.3% solo / 17.5% co-app)", "fraction Yr 1..6", "Yr-decay sulfate profile", "Time-decaying SO42- methanogenesis suppression on flooded rice (Denier van der Gon & Neue 1994; Qian et al. 2023)"),
        ("Policy_GHG", "biochar_durable_cdr_factor", "2.0 t CO2e/t physical (20.0 t/ha at 10 t/ha); 1.8 t CO2e/t net-MRV payout (18.0 t/ha)", "t CO2e/t", "Sens: 1.5, 2.5 t CO2e/t; Panel A usable_ha + native_gypsic", "Year-0 centennial biochar net CDR inclusive of pyrolysis/haulage LCA (Woolf et al. 2021 / IPCC 2019 Ref) vs 6-yr discounted (0.846x) SOC/CH4/N2O; 10% kiln-gate MRV haircut yields 18.0 t CO2e/ha farmer payout basis"),
        ("Policy_GHG", "soc_permanence_mrv_haircut", "SOC perm=0.25 (30% MRV); Vol. CH4+=0.50*(1-0.30); Feebate=full 5-GHG gross+MRV", "fraction / t CO2e/t", "Voluntary (no N2O/LCA debit) vs Feebate (+CH4MRV)", "Voluntary scheme pays 0.25x SOC & 0.50x CH4+ (no N2O/LCA debits); mandatory feebate prices all 5 GHG terms with public spend gross of MRV"),
        ("Public_Finance", "mcf_and_25yr_capex_amort", "MCF=1.15; r_eval=5%, 25-yr CRF*PV6=0.36013", "multiplier / fraction", "CAPEX $1500/3500/4000 nominal E-WD + 20% overrun + spatial LP", "Fiscal-leverage BCR = dNPV/(MCF*outlay); KH-BCR = dGross/(dPrivRes + real_pub_cost); constraint-apportioned E_WD ($1500/$3500/$4000 nominal -> $3,358/ha) appraised across adopted vs command areas"),
        ("Public_Finance", "credit_npl_admin_leakage", "NPL=8% + admin=2% (0.10); +20% voucher leakage (16.7% gross); spread cap min(r_from, 0.08)", "fraction / rate", "r_loan 3%-20% + credit caps + f_rationed 10%-100%", "Decoupled working-capital subvention & conditional guarantee parameters; 84-cell applicability matrix maps rationed-share rank-reversal and unity break-even thresholds"),
    ]
    pd.DataFrame(rows, columns=["domain", "parameter", "base_value", "unit", "mc_distribution", "justification"]).to_csv(
        TABLES / "Global_v5_Parameter_Ledger.csv", index=False, encoding="utf-8-sig"
    )


def main():
    OUT_V5.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    v1_cfg = json.loads(V1_SCENARIO_JSON.read_text())
    cases = {c["id"]: c for c in v1_cfg["cases"]}
    resource = pd.read_csv(TABLES / "Global_Country_Resource_Pools_2020.csv", dtype={"m49": str})
    meta = load_v5_meta_responses()

    print("1. Loading Global v5 pedological base (0-40 cm D1-D2) + country cost/water/aridity...", flush=True)
    ct_idx = build_country_cost_water_table()
    base = pd.read_csv(V5_BASE_CSV, dtype={"m49": str})
    base = base.merge(
        ct_idx[[
            "m49", "ISO_A3_EH", "labor_logistics_mult", "tradable_mat_mult", "feedstock_opp_mult",
            "water_stress_pct", "water_avail_national", "gypsum_6yr_cap_Mt", "is_high_fodder_region",
        ]],
        on="m49", how="left", validate="many_to_one",
    )
    for col, val in [
        ("labor_logistics_mult", 1.0), ("tradable_mat_mult", 1.0), ("feedstock_opp_mult", 1.0),
        ("water_stress_pct", 50.0), ("water_avail_national", 0.64),
        ("gypsum_6yr_cap_Mt", DEFAULT_GYPSUM_6YR_CAP_MT), ("is_high_fodder_region", False),
    ]:
        base[col] = base[col].fillna(val)
    base = attach_climate_and_hydrology(base)

    def mk_params(tier_id: str, **overrides) -> dict:
        c = dict(cases[tier_id])
        c["tier"] = tier_id
        c["discount_rate"] = v1_cfg["discount_rate"]
        c["quote_markup"] = v1_cfg["quote_markup"]
        c["extra_harvest_cost_usd_t"] = v1_cfg["extra_harvest_cost_usd_t"]
        c["field_transfer_factor"] = 0.85 if tier_id == "base" else (0.70 if tier_id == "conservative" else 1.00)
        c["gypsum_purity"] = 0.85
        c["gypsum_dissolve_m3_per_t"] = 400.0
        c["water_pump_usd_m3"] = 0.015
        c["straw_starter_n_kg_ha"] = 35.0
        c["n_price_usd_kg"] = 0.75
        c.update(overrides)
        return c

    p_base = mk_params("base")
    export_parameter_ledger(p_base)

    # Candidate tables for primary + diagnostic sensitivities
    cand_base = build_pathway_table_v5(base, meta, p_base, ALL_MATS, spatial_cost=True, persistence_mode="sustained_6yr")
    print(f"   Biophysical yield ceiling binding rate across candidate rows: {cand_base['ceil_bound_frac'].mean()*100:.2f}% (vs 68.9% legacy hidden abs_cap!)", flush=True)

    cand_unif = build_pathway_table_v5(base, meta, p_base, ALL_MATS, spatial_cost=False)
    cand_no_atten = build_pathway_table_v5(base, meta, mk_params("base", field_transfer_factor=1.00, baseline_multiplier=1.00), ALL_MATS, spatial_cost=True)
    cand_atten70 = build_pathway_table_v5(base, meta, mk_params("base", field_transfer_factor=0.70), ALL_MATS, spatial_cost=True)
    cand_rapid = build_pathway_table_v5(base, meta, p_base, ALL_MATS, spatial_cost=True, persistence_mode="rapid_decay")
    cand_equal_pers = build_pathway_table_v5(base, meta, p_base, ALL_MATS, spatial_cost=True, persistence_mode="equal_persistence")
    cand_cliff = build_pathway_table_v5(base, meta, p_base, ALL_MATS, spatial_cost=True, persistence_mode="legacy_v4_cliff")
    mcal_main = get_meta_calibration_stats()
    meta_obs_sd = scale_meta_responses(meta, scale_all=mcal_main["obs_sd_scale"])
    cand_obs_sd = build_pathway_table_v5(base, meta_obs_sd, p_base, ALL_MATS, spatial_cost=True, persistence_mode="sustained_6yr")
    cand_fodder_55 = build_pathway_table_v5(base, meta, p_base, ALL_MATS, spatial_cost=True, fodder_price_sa=55.0)
    cand_fodder_75 = build_pathway_table_v5(base, meta, p_base, ALL_MATS, spatial_cost=True, fodder_price_sa=75.0)
    cand_raw_meta = build_pathway_table_v5(base, meta, p_base, ALL_MATS, spatial_cost=True, use_raw_meta=True)
    cand_unb_lnrr = build_pathway_table_v5(base, meta, p_base, ALL_MATS, spatial_cost=True, unbounded_lnrr=True)
    cand_incl_gs = build_pathway_table_v5(base, meta, p_base, ALL_MATS + ["gypsum_straw"], spatial_cost=True)
    cand_gs_only = build_pathway_table_v5(base, meta, p_base, ["gypsum", "gypsum_straw", "manure", "compost", "biochar", "straw"], spatial_cost=True)
    meta_gm_livestock = load_coapp_subgroup_meta(meta, "Crop_Livestock_Manure_Only")
    meta_gm_lv_mc = load_coapp_subgroup_meta(meta, "Crop_Livestock_and_ManureCompost")
    cand_gm_livestock = build_pathway_table_v5(base, meta_gm_livestock, p_base, ALL_MATS, spatial_cost=True, persistence_mode="sustained_6yr")
    cand_gm_lv_mc = build_pathway_table_v5(base, meta_gm_lv_mc, p_base, ALL_MATS, spatial_cost=True, persistence_mode="sustained_6yr")

    # Price normalization ($450/t rice cap), water shadow + effluent externality, 2-yr tenant, and strict FAOSTAT
    p_norm_paddy = np.where(
        base["crop"] == "rice",
        np.minimum(base["producer_price_usd_per_t"].to_numpy(dtype=np.float64), 450.0),
        base["producer_price_usd_per_t"].to_numpy(dtype=np.float64),
    )
    cand_norm_paddy = build_pathway_table_v5(base, meta, p_base, ALL_MATS, spatial_cost=True, price_override_vec=p_norm_paddy)
    cand_shadow_eff = build_pathway_table_v5(base, meta, p_base, ALL_MATS, spatial_cost=True, water_shadow_extra_m3=0.035, effluent_annual_chn=35.0)
    cand_tenant_2yr = build_pathway_table_v5(base, meta, p_base, ALL_MATS, spatial_cost=True, horizon_years=2)
    base_strict_fao = base[base["price_tier"] == "strict_faostat_2020_usd"].copy().reset_index(drop=True)
    cand_strict_fao = build_pathway_table_v5(base_strict_fao, meta, p_base, ALL_MATS, spatial_cost=True)
    cand_p_drop10 = build_pathway_table_v5(
        base, meta, p_base, ALL_MATS, spatial_cost=True,
        price_override_vec=0.90 * base["producer_price_usd_per_t"].to_numpy(dtype=np.float64),
    )

    p_log = mk_params("base")
    for k in ["distance_km", "char_processing", "char_equipment", "compost_processing", "compost_equipment"]:
        p_log[k] *= 0.65
    p_log["gypsum_cost"] *= 0.75
    cand_log = build_pathway_table_v5(base, meta, p_log, ALL_MATS, spatial_cost=True)

    # Hydrological counterfactual bases (Shapley states on irrigated + separate rainfed expansion)
    b_irr = base[base["system"] == "irrigated"].copy()
    b_exp = b_irr.copy()
    b_exp["system"] = "irrigated_expanded"
    b_exp["base_row_id"] = b_exp["base_row_id"] + 1_000_000
    b_rain = base[base["system"] == "rainfed"].copy()

    base_irr_exp = pd.concat([b_irr, b_exp], ignore_index=True)
    base_full_rf = pd.concat([b_irr, b_exp, b_rain], ignore_index=True)

    cand_drain = pd.concat([
        cand_base[cand_base["system"] == "irrigated"].copy(),
        build_pathway_table_v5(b_exp, meta, p_base, ALL_MATS, spatial_cost=True, extra_water_annual_chn=50.0),
    ], ignore_index=True)
    cand_water = pd.concat([
        cand_base[cand_base["system"] == "irrigated"].copy(),
        build_pathway_table_v5(b_exp, meta, p_base, ALL_MATS, spatial_cost=True, extra_water_annual_chn=60.0),
    ], ignore_index=True)
    cand_wd = pd.concat([
        cand_base[cand_base["system"] == "irrigated"].copy(),
        apply_wd_apportioned_om(
            build_pathway_table_v5(b_exp, meta, p_base, ALL_MATS, spatial_cost=True, extra_water_annual_chn=0.0),
            b_exp, p_base["discount_rate"],
        ),
    ], ignore_index=True)
    cand_full_rf = pd.concat([
        cand_base[cand_base["system"] == "irrigated"].copy(),
        apply_wd_apportioned_om(
            build_pathway_table_v5(b_exp, meta, p_base, ALL_MATS, spatial_cost=True, extra_water_annual_chn=0.0),
            b_exp, p_base["discount_rate"],
        ),
        build_pathway_table_v5(b_rain, meta, p_base, ALL_MATS, spatial_cost=True, extra_water_annual_chn=60.0),
    ], ignore_index=True)

    # Spatialized CAPEX-internalized drainage/water LP sensitivities (amortized 25-yr CAPEX * MCF=1.15 on unlocked area)
    infra_mult_map = (
        0.65 * ct_idx.set_index("m49")["labor_logistics_mult"]
        + 0.35 * ct_idx.set_index("m49")["tradable_mat_mult"]
    ).to_dict()
    amort_6yr_share = (0.05 * (1.05 ** 25) / ((1.05 ** 25) - 1.0)) * sum(1.0 / (1.05 ** t) for t in range(1, 7))

    def apply_spatial_capex(cand_in: pd.DataFrame, nom_capex_usd_ha: float) -> pd.DataFrame:
        c = cand_in.copy()
        exp_m = (c["system"] == "irrigated_expanded").to_numpy()
        mult_v = c["m49"].map(infra_mult_map).fillna(1.0).to_numpy(dtype=np.float64)
        capex_pv = nom_capex_usd_ha * mult_v * amort_6yr_share * 1.15
        c.loc[exp_m, "farmer_npv_usd_ha"] = c.loc[exp_m, "farmer_npv_usd_ha"] - capex_pv[exp_m]
        c.loc[exp_m, "whole_chain_npv_usd_ha"] = c.loc[exp_m, "whole_chain_npv_usd_ha"] - capex_pv[exp_m]
        return c

    cand_drain_capex = apply_spatial_capex(cand_drain, 1500.0)
    cand_water_capex = apply_spatial_capex(cand_water, 3500.0)

    # Deltaic SCgl/SGgl gypsum exclusion invariance test (Myanmar/Bangladesh/Malaysia native_gypsic -> 0)
    base_no_delta_gyp = base.copy()
    m_delta_ct = base_no_delta_gyp["country"].isin(["Myanmar", "Bangladesh", "Malaysia"])
    base_no_delta_gyp.loc[m_delta_ct, ["native_gypsic_frac", "native_gypsic_ha"]] = 0.0
    cand_no_delta_gyp = build_pathway_table_v5(base_no_delta_gyp, meta, p_base, ALL_MATS, spatial_cost=True)

    cb, mb, cdf = cases["base"]["crop_collectable"], cases["base"]["manure_collectable"], cases["base"]["crop_dry_fraction"]
    org_only = ["manure", "compost", "biochar", "straw"]

    # Solve E0_v5_primary first so we can compute country-level endogenous price feedback (dQ / (Q_nat * 0.35))
    s_e0, _, ct_e0 = solve_lp_v5("E0_tmp", "E0", cand_base, base, resource, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False)
    q_nat_map = (resource.set_index("m49")["cereal_residue_reported_t_year"].fillna(1e8) / 1.15).to_dict()
    dq_yr_map = (ct_e0.set_index("m49")["incremental_grain_6yr_t"] / 6.0).to_dict()
    p_fb_mult = np.array([
        max(0.80, min(1.00, 1.0 - (float(dq_yr_map.get(m_code, 0.0)) / max(float(q_nat_map.get(m_code, 1e8)), 1e5)) / 0.35))
        for m_code in base["m49"].to_numpy()
    ], dtype=np.float64)
    cand_price_fb_el = build_pathway_table_v5(
        base, meta, p_base, ALL_MATS, spatial_cost=True,
        price_override_vec=base["producer_price_usd_per_t"].to_numpy(dtype=np.float64) * p_fb_mult,
    )

    # args: (id, label, cand, base_scope, w_mode, cb, cdf, mb, obj, relax_sup, gyp_sod, excl_gypsic, excl_bio_sod, fixed_crop, req_prof)
    runs = [
        ("A1_v5_agronomic_ref", "Agronomic potential upper bound (max 6-yr grain, supply relaxed)", cand_base, base, "spatial_base", cb, cdf, mb, "grain_reference", True, True, True, True, False, False),
        ("A1_v5_supply_capped", "Agronomic grain max (identical supply caps, incl. unprofitable)", cand_base, base, "spatial_base", cb, cdf, mb, "grain_reference", False, True, True, True, False, False),
        ("A1_v5_matched", "Matched-feasible-set grain max (identical water/land/supply/NPV>0 to E0)", cand_base, base, "spatial_base", cb, cdf, mb, "grain_reference", False, True, True, True, False, True),
        ("A1_v5_fixed_crop", "Agronomic potential upper bound (fixed MapSPAM crop shares, supply relaxed)", cand_base, base, "spatial_base", cb, cdf, mb, "grain_reference", True, True, True, True, True, False),
        ("A1_v5_fixed_crop_supply_capped", "Fixed-crop grain max (identical supply caps, incl. unprofitable)", cand_base, base, "spatial_base", cb, cdf, mb, "grain_reference", False, True, True, True, True, False),
        ("A1_v5_fixed_crop_matched", "Matched-feasible-set fixed-crop grain max (identical water/land/supply/NPV>0 to E0-fixed)", cand_base, base, "spatial_base", cb, cdf, mb, "grain_reference", False, True, True, True, True, True),
        ("E0_v5_primary", "Primary Global-v5 optimum (0-40cm + CHE-EB + Gypsum+Manure + SodicBioExcl)", cand_base, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_fixed_crop", "Fixed-crop optimum (isolates pure amendment switching from crop switching)", cand_base, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, True, True),
        ("E0_v5_no_coapp", "Counterfactual: 5 solo pathways only (no Gypsum+Manure/Compost)", cand_base[cand_base["material"] != "gypsum_manure"], base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_gm_livestock_only", "Sensitivity: G+M effect restricted to verified Livestock Manure trials (excl. MSW/plant compost)", cand_gm_livestock, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_gm_livestock_mancomp", "Sensitivity: G+M effect restricted to Livestock Manure + Manure Compost trials (excl. MSW/plant)", cand_gm_lv_mc, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_incl_gypsum_straw", "Sensitivity: Enable Gypsum+Straw co-application alongside primary 6 pathways", cand_incl_gs, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_gypsum_straw_only", "Sensitivity: Replace Gypsum+Manure with empirical Gypsum+Straw (k=3, n.s.)", cand_gs_only, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_untyped_soil", "Counterfactual: Untyped soil (gypsum allowed on pure Saline & Gypsisols)", cand_base, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, False, False, True, False, True),
        ("E0_v5_delta_scgl_no_native_gyp", "Sensitivity: Clear deltaic SCgl/SGgl native_gypsic flag in Myanmar/Bangladesh/Malaysia", cand_no_delta_gyp, base_no_delta_gyp, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_uniform_cost", "Counterfactual: Global uniform cost (China=1.0 everywhere)", cand_unif, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_incl_bio_sodic", "Counterfactual: Allow unacidified Biochar on pure Sodic (k=0 cell)", cand_base, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, False, False, True),
        ("E0_v5_no_attenuation", "Sensitivity: Zero field/baseline attenuation (1.00x / 1.00x)", cand_no_atten, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_atten_070", "Sensitivity: Stricter field transfer attenuation (0.70x)", cand_atten70, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_obs_sd_scaled", "Sensitivity: Effect sizes calibrated to strict observed-SD 3-cereal subset (+22.5%)", cand_obs_sd, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_equal_persistence", "Sensitivity: Equal 6-yr persistence for Gypsum+Manure and solo Gypsum", cand_equal_pers, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_tight_manure_50", "Sensitivity: Halved collectable livestock manure supply (2.5% DM pool)", cand_base, base, "spatial_base", cb, cdf, mb * 0.5, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_rapid_decay", "Sensitivity: Rapid gradual decay (Yr6=0.25 for gypsum/biochar)", cand_rapid, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_legacy_cliff", "Diagnostic: Legacy v4 Year 4-6 biochar & Year 5-6 gypsum cliff", cand_cliff, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_fodder_55", "Sensitivity: High South Asia/MENA unattenuated straw fodder price ($55/t)", cand_fodder_55, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_fodder_75", "Sensitivity: Severe South Asia/MENA unattenuated straw fodder price ($75/t)", cand_fodder_75, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_norm_paddy_450", "Sensitivity: Normalize paddy rice price cap at $450/t", cand_norm_paddy, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_water_shadow_effluent", "Sensitivity: Basin-scarcity water shadow (+0.035 $/m3 / w_avail) + $35/ha/yr effluent fee", cand_shadow_eff, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_tenant_2yr", "Sensitivity: Insecure smallholder tenure (2-yr payoff horizon vs Yr0 outlay)", cand_tenant_2yr, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_strict_faostat_only", "Sensitivity: Strictly direct FAOSTAT 2020 USD producer prices only", cand_strict_fao, base_strict_fao, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_price_feedback_el", "Sensitivity: Endogenous national cereal supply-price feedback (e=-0.35)", cand_price_fb_el, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_price_drop_10pct", "Sensitivity: Uniform -10% global cereal grain price downturn", cand_p_drop10, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_raw_meta", "Sensitivity: Raw unshrunk CHE-REML cell means (vs Empirical-Bayes)", cand_raw_meta, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E0_v5_unbounded_lnRR", "Sensitivity: Pure multiplicative lnRR (no CHE-REML MD cap)", cand_unb_lnrr, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E_S_v5_supply_relaxed", "Counterfactual E_S: Material supply caps relaxed", cand_base, base, "spatial_base", cb, cdf, mb, "farmer_profit", True, True, True, True, False, True),
        ("E_D_v5_drain_only", "Shapley {D}: Irrigated drainage unlocked (+$50*m/ha/yr O&M, excl. public CAPEX)", cand_drain, base_irr_exp, "drain_only", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E_D_v5_spatial_capex", "Spatial CAPEX sensitivity {D}: Internalizes 25-yr drainage CAPEX ($1,500*m*CRF*PV6*1.15) in LP", cand_drain_capex, base_irr_exp, "drain_only", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E_W_v5_water_only", "Shapley {W}: Irrigated water scarcity unlocked (+$60*m/ha/yr O&M)", cand_water, base_irr_exp, "water_only", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E_W_v5_spatial_capex", "Spatial CAPEX sensitivity {W}: Internalizes 25-yr water CAPEX ($3,500*m*CRF*PV6*1.15) in LP", cand_water_capex, base_irr_exp, "water_only", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E_WD_v5_irrig_full", "Shapley {W,D}: Both irrigated water & drainage unlocked (constraint-apportioned $50/$60/$110*m/ha/yr O&M, excl. rainfed)", cand_wd, base_irr_exp, "irrig_full_hydro", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E_WDR_v5_incl_rainfed", "Extended: Irrigated hydro + rainfed supplemental irrigation conversion", cand_full_rf, base_full_rf, "drain_water_rainfed", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E_L_v5_logistics_35pct", "Counterfactual E_L: Logistics & processing cost -35%", cand_log, base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
        ("E_chain_v5_wholechain", "Alternative objective: Whole-Chain NPV maximization", cand_base, base, "spatial_base", cb, cdf, mb, "whole_chain_profit", False, True, True, True, False, True),
        ("E0_v5_organic_only", "Organic-biomass pathways only (no gypsum or co-application)", cand_base[cand_base["material"].isin(org_only)], base, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True, False, True),
    ]

    print(f"2. Solving {len(runs)} Global-v5 HiGHS LP scenarios...", flush=True)
    summaries, allocs, ct_tables = [], {}, []
    for args in runs:
        s, al, ct_df = solve_lp_v5(
            args[0], args[1], args[2], args[3], resource, *args[4:14], require_profitable=args[14],
        )
        summaries.append(s)
        allocs[args[0]] = al
        if not ct_df.empty:
            ct_tables.append(ct_df)
        print(
            f"   {args[0]:<30} | A={s['allocated_crop_area_Mha']:5.2f} Mha | G={s['incremental_grain_6yr_Mt']:5.2f} Mt | "
            f"NPV=${s['farmer_npv_BUSD']:5.2f}B | Gyp={s['area_gypsum_Mha']:.2f} G+M={s['area_gypsum_manure_Mha']:.2f} G+S={s['area_gypsum_straw_Mha']:.2f} "
            f"Man={s['area_manure_Mha']:.2f} Com={s['area_compost_Mha']:.2f} Str={s['area_straw_Mha']:.2f} Bio={s['area_biochar_Mha']:.2f} | "
            f"bind(G={s['gypsum_cap_binding_countries']},M={s['manure_cap_binding_countries']},S={s['straw_cap_binding_countries']})",
            flush=True,
        )

    pd.DataFrame(summaries).to_csv(TABLES / "Global_v5_Scenario_Summary.csv", index=False, encoding="utf-8-sig")
    pd.concat(ct_tables, ignore_index=True).to_csv(TABLES / "Global_v5_Country_Results.csv", index=False, encoding="utf-8-sig")
    allocs["E0_v5_primary"].to_csv(OUT_V5 / "Global_v5_E0_Primary_Allocations.csv", index=False, encoding="utf-8-sig")

    # 3. Exact Order-Independent Shapley-Value Decomposition of Irrigated Water vs Drainage Bottlenecks
    s_map = {r["scenario_id"]: r for r in summaries}
    shapley_rows = []
    for metric, label in [
        ("allocated_crop_area_Mha", "Allocated_Area_Mha"),
        ("incremental_grain_6yr_Mt", "Grain_6yr_Mt"),
        ("farmer_npv_BUSD", "Farmer_NPV_BUSD"),
    ]:
        v0 = float(s_map["E0_v5_primary"][metric])
        vD = float(s_map["E_D_v5_drain_only"][metric])
        vW = float(s_map["E_W_v5_water_only"][metric])
        vWD = float(s_map["E_WD_v5_irrig_full"][metric])
        vWDR = float(s_map["E_WDR_v5_incl_rainfed"][metric])
        phi_D = 0.5 * (vD - v0) + 0.5 * (vWD - vW)
        phi_W = 0.5 * (vW - v0) + 0.5 * (vWD - vD)
        tot_irr_gap = vWD - v0
        rf_extra = vWDR - vWD
        shapley_rows.append({
            "metric": label,
            "E0_baseline": round(v0, 4),
            "E_D_drain_only": round(vD, 4),
            "E_W_water_only": round(vW, 4),
            "E_WD_irrig_full": round(vWD, 4),
            "irrig_hydro_gap_total": round(tot_irr_gap, 4),
            "shapley_drainage": round(phi_D, 4),
            "shapley_water_scarcity": round(phi_W, 4),
            "shapley_drainage_share_pct": round(phi_D / max(tot_irr_gap, 1e-9) * 100.0, 1),
            "shapley_water_share_pct": round(phi_W / max(tot_irr_gap, 1e-9) * 100.0, 1),
            "rainfed_conversion_extra": round(rf_extra, 4),
        })
    df_shap = pd.DataFrame(shapley_rows)
    df_shap.to_csv(TABLES / "Global_v5_Shapley_Bottlenecks.csv", index=False, encoding="utf-8-sig")

    # 4. Exact Matched-Feasible-Set vs Unconstrained Choice-Inversion Decomposition (Item 1 Audit!)
    inv_specs = [
        ("FixedCrop_Matched_PureObjective",      "A1_v5_fixed_crop_matched",       "E0_v5_fixed_crop",               True,  "IDENTICAL feasible set (same water, land, fixed crops, supply caps & NPV>0 admission); pure objective switch"),
        ("FixedCrop_SameSupply_InclExit",        "A1_v5_fixed_crop_supply_capped", "E0_v5_fixed_crop",               True,  "Identical water, land, fixed crops & supply caps; objective switch induces unprofitable exit + material switch"),
        ("FixedCrop_UnconstrainedPotential_Gap", "A1_v5_fixed_crop",               "E0_v5_fixed_crop",               True,  "Agronomic potential upper bound (supply relaxed, incl. unprofitable) vs E0-fixed (combined gap)"),
        ("FixedCrop_Step1_SupplyCapsOnly",       "A1_v5_fixed_crop",               "A1_v5_fixed_crop_supply_capped", True,  "Isolates material supply caps alone under fixed-crop grain maximization"),
        ("FixedCrop_Step2_ProfitAdmissionOnly",  "A1_v5_fixed_crop_supply_capped", "A1_v5_fixed_crop_matched",       True,  "Isolates NPV>0 admission screening alone under fixed-crop supply-capped grain maximization"),
        ("FreeCrop_Matched_PureObjective",       "A1_v5_matched",                  "E0_v5_primary",                  False, "IDENTICAL feasible set (same water, land, supply caps & NPV>0 admission); pure objective switch (unit x material)"),
        ("FreeCrop_Matched_PureObjective_Crop",  "A1_v5_matched",                  "E0_v5_primary",                  True,  "IDENTICAL feasible set (unit x crop x material); pure objective switch incl. crop reallocation"),
        ("FreeCrop_SameSupply_InclExit",         "A1_v5_supply_capped",            "E0_v5_primary",                  False, "Identical water, land & supply caps; objective switch induces unprofitable exit + pathway switch"),
        ("FreeCrop_UnconstrainedPotential_Gap",  "A1_v5_agronomic_ref",            "E0_v5_primary",                  False, "Agronomic potential upper bound (supply relaxed) vs E0 primary (combined gap)"),
    ]
    inv_rows = []
    for cid, ref_id, trg_id, by_cr, note in inv_specs:
        sh = calc_allocation_shift(allocs[ref_id], allocs[trg_id], by_crop=by_cr)
        sr, st = s_map[ref_id], s_map[trg_id]
        g_ref, g_trg = float(sr["incremental_grain_6yr_Mt"]), float(st["incremental_grain_6yr_Mt"])
        n_ref, n_trg = float(sr["farmer_npv_BUSD"]), float(st["farmer_npv_BUSD"])
        y0_ref, y0_trg = abs(float(sr["year0_cash_outlay_BUSD"])), abs(float(st["year0_cash_outlay_BUSD"]))
        inv_rows.append({
            "contrast_id": cid,
            "ref_scenario": ref_id,
            "trg_scenario": trg_id,
            "by_crop": by_cr,
            **sh,
            "grain_ref_Mt": round(g_ref, 4),
            "grain_trg_Mt": round(g_trg, 4),
            "grain_delta_pct": round((g_trg / max(g_ref, 1e-9) - 1.0) * 100.0, 2),
            "npv_ref_BUSD": round(n_ref, 4),
            "npv_trg_BUSD": round(n_trg, 4),
            "npv_delta_pct": round((n_trg / max(n_ref, 1e-9) - 1.0) * 100.0, 2),
            "yr0_cash_ref_BUSD": round(-y0_ref, 4),
            "yr0_cash_trg_BUSD": round(-y0_trg, 4),
            "yr0_cash_change_pct": round((y0_trg / max(y0_ref, 1e-9) - 1.0) * 100.0, 2),
            "feasible_set_note": note,
        })
    df_inv = pd.DataFrame(inv_rows)
    df_inv.to_csv(TABLES / "Global_v5_Objective_Inversion_Audit.csv", index=False, encoding="utf-8-sig")

    print("\n=== ORDER-INDEPENDENT SHAPLEY BOTTLENECK DECOMPOSITION ===")
    print(df_shap.to_string(index=False))
    print("\n=== MATCHED-FEASIBLE-SET vs UNCONSTRAINED CHOICE-INVERSION AUDIT ===")
    print(df_inv[["contrast_id", "a1_Mha", "e0_Mha", "switched_Mha", "exited_Mha", "pure_switch_pct", "exit_pct", "total_inversion_pct", "grain_delta_pct", "npv_delta_pct"]].to_string(index=False))

    # 4b. Grain-vs-Farmer-NPV Pareto Frontier & Co-App Breakeven Persistence Audit
    print("\n2b. Computing Grain-vs-Farmer-NPV Pareto frontiers & Co-app breakeven persistence...", flush=True)
    df_pf = run_grain_npv_pareto_frontier(
        base, cand_base, resource, cb, cdf, mb,
        allocs["A1_v5_fixed_crop_matched"], s_map["E0_v5_fixed_crop"], s_map["A1_v5_fixed_crop_matched"],
        allocs["A1_v5_matched"], s_map["E0_v5_primary"], s_map["A1_v5_matched"],
    )
    print(df_pf[df_pf["lambda_grain_weight"].isin([0.0, 0.25, 0.50, 0.75, 0.85, 0.90, 0.95, 1.0])][["frontier_type", "lambda_grain_weight", "incremental_grain_6yr_Mt", "grain_share_of_A1_pct", "farmer_npv_BUSD", "npv_gain_captured_pct", "pure_switch_vs_A1_pct"]].to_string(index=False))

    df_bp = run_coapp_breakeven_persistence(base, meta, p_base, resource, cb, cdf, mb)
    print("\n=== CO-APP BREAKEVEN PERSISTENCE & HORIZON AUDIT ===")
    print(df_bp[["regime_id", "horizon_yr", "gm_yr6_weight", "manure_n_applications", "unit_gm_beats_gypsum_area_pct", "unit_median_npv_diff_gm_minus_gyp_usd_ha", "lp_rank1_pathway", "lp_gypsum_Mha", "lp_gypsum_manure_Mha"]].to_string(index=False))

    # 5. Alternative Hydrological Constraint-Strength Shapley Sensitivity (Item 3 Audit)
    print("\n3. Running alternative hydrological constraint-strength sensitivity (6 water/drainage cap mappings)...", flush=True)
    df_hydro_sens = run_hydrology_constraint_sensitivity(base, meta, p_base, resource, cb, cdf, mb)
    print(df_hydro_sens[["spec_id", "E0_area_Mha", "irrig_hydro_gap_Mha", "shapley_water_area_pct", "shapley_drainage_area_pct", "shapley_water_grain_pct", "shapley_water_npv_pct"]].to_string(index=False))

    # 6. Pathway Ranking Stability Matrix across Effect Size x Persistence x Material Supply (Item 4 Audit)
    print("\n4. Running core pathway ranking stability audit (Effect Size x Persistence x Supply)...", flush=True)
    df_rank_stab = run_pathway_ranking_stability(base, meta, p_base, resource, cb, cdf, mb)
    print(df_rank_stab[["effect_regime", "persistence_regime", "supply_regime", "allocated_area_Mha", "farmer_npv_BUSD", "rank1_pathway", "rank1_Mha", "rank2_pathway", "ca_pathways_share_pct"]].to_string(index=False))

    # 7. Run upgraded 500-draw Paired Correlated Monte Carlo (E0 + Matched Switching + Shapley + Policy BCR Rankings)
    print(f"\n5. Running {N_MC}-draw Paired Correlated Monte Carlo (E0 + matched switching + Shapley + policy rankings)...", flush=True)
    base_irr_only = base[base["system"] == "irrigated"].copy().reset_index(drop=True)
    mc_draws, grid_prob, mc_stab = run_correlated_monte_carlo(base_irr_only, meta, p_base, resource, cb, cdf, mb)
    mc_draws.to_csv(TABLES / "Global_v5_MonteCarlo_Draws.csv", index=False, encoding="utf-8-sig")
    grid_prob.to_csv(TABLES / "Global_v5_Grid_Probability.csv", index=False, encoding="utf-8-sig")
    mc_stab.to_csv(TABLES / "Global_v5_MC_Stability_Summary.csv", index=False, encoding="utf-8-sig")

    print("\n=== Global v5 Correlated Monte Carlo (Median [P5, P95]) ===")
    for col in ["area_Mha", "grain_6yr_Mt", "farmer_npv_BUSD", "whole_chain_npv_BUSD", "gypsum_Mha", "gypsum_manure_Mha", "straw_Mha", "compost_Mha", "manure_Mha", "biochar_Mha"]:
        v = mc_draws[col]
        print(f"  {col:<22}: {v.median():6.2f} [{v.quantile(0.05):6.2f}, {v.quantile(0.95):6.2f}]")
    print(f"  Biochar == 0 Mha in {(mc_draws['biochar_Mha']==0).mean()*100:.1f}% of correlated MC draws.")
    print("\n=== Paired 500-Draw MC Stability (Objective Switching, Shapley & Policy Rankings) ===")
    print(mc_stab.to_string(index=False))


if __name__ == "__main__":
    main()

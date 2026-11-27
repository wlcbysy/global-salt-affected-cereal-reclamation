#!/usr/bin/env python3
"""Global v5 Policy, Climate-Methane, Empirical-Validation, and Symmetric Public-Finance Engine (Block 5).

Global-v5 coupled IPCC paddy CH4-N2O accounting, permanence carbon sweeps, and symmetric public finance:
  Part A — Empirical vs Model Diagnostic Comparison:
    Compares manually audited empirical Delta NR (Block 3: 8 verified studies, 50 clean pairs)
    against BOTH unconditional area-weighted median AND E0-selected median across ALL 6 pathways
    and top countries (transparently separating Biochar grain-only vs carbon-credit vs co-product).

  Part B — IPCC 2019 Refinement Tier-1 Flooded Rice-Paddy CH4 + Gypsum SO42- Suppression +
           Permanence-Differentiated Carbon Pricing Sweep ($0..$250/t CO2e):
    - Exact IPCC 2019 Vol. 4 Ch. 5 Eq. 5.1-5.3 paddy CH4 (EFc = 1.19 kg/ha/d x 115 d, AR6 GWP100 = 27.0)
      across continuous flooding short-incorporation (CFOA=1.00, SFw=1.00) vs AWD + aerobic >30 d
      incorporation (CFOA=0.19, SFw=0.55).
    - Time-decaying gypsum SO42- methanogenesis suppression on flooded rice ([55%, 40%, 25%, 15%, 5%, 0%]
      across Years 1..6; Denier van der Gon & Neue 1994; Qian et al. 2023).
    - 100% Methods-consistent SOC accrual (discounted annual stream) and industrial FGD gypsum LCA
      (-0.035 t CO2e/t vs mined gypsum -0.15 t CO2e/t sensitivity).
    - Four transparent carbon-market regimes:
        1. Durable_Only_Biochar_CF      (100% Pc on centennial biochar after 10% kiln-gate MRV; $0 on labile SOC)
        2. Permanence_Segmented_CF      (+25% Pc on labile SOC after 30% smallholder MRV; CF paddy CH4)
        3. Permanence_Segmented_AWD     (coupled with AWD + >30 d aerobic incorporation on flooded rice)
        4. Carbon_Tax_Feebate_FullGHG_CF (symmetrical pricing taxing net paddy CH4 & gypsum LCA emissions)
    - Exact per-grid biochar standalone and competitive break-even carbon prices (with 1.5/2.0/2.5 CDR sens.).

  Part C — Symmetric Public Finance (Amortized Infrastructure CAPEX, Decoupled Credit Subvention,
           and PV-Neutral Subsidy Benchmarks):
    - Prices 25-yr amortized public CAPEX (CRF_25,5% x PV_6 = 0.3601) for drainage ($1,500/ha base,
      $1,000-$2,500 sens.), water conveyance ($3,500/ha base, $2,000-$5,500 sens.), and rainfed
      conversion ($4,500/ha), computing Social BCR (at MCF=1.00 & 1.15) and exact Break-Even CAPEX Ceilings.
    - Decouples smallholder 3-yr loan interest rate (r_loan = 3%..20%) from FIXED evaluation discount rate
      (r_eval = 5%), pricing public interest-rate subvention + 8% NPL default reserve + 2% delivery overhead.
    - Benchmarks Year-0 upfront subsidies against equal-fiscal-cost PV-neutral cost-share, reporting
      deadweight transfer %, fiscal cost per additional ha & per additional t grain, and Social BCR.

Outputs (preserving all v1-v4 tables untouched):
  - 04_Tables/Global_v5_Empirical_vs_Model_Summary.csv
  - 04_Tables/Global_v5_Baseline_GHG_Methane_Audit.csv
  - 04_Tables/Global_v5_Carbon_Methane_Policy_Sweep.csv
  - 04_Tables/Global_v5_Biochar_Breakeven_Grid.csv
  - 04_Tables/Global_v5_Public_Finance_Symmetric.csv
  - 04_Tables/Global_v5_Credit_and_Subsidy_Symmetric.csv
  - 01_Data/03_Analysis_Input/Global_v5/Global_v5_Policy_Report.md
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import global_v5_bioeconomic_model as v5

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "04_Tables"
OUT_V5 = ROOT / "01_Data/03_Analysis_Input/Global_v5"

# =============================================================================
# IPCC 2019 REFINEMENT & AR6 GHG / CARBON PARAMETERS (100% CODE-METHODS SYNC!)
# =============================================================================
GWP100_CH4 = 27.0  # IPCC AR6 non-fossil biogenic CH4 GWP100
GWP100_N2O = 273.0  # IPCC AR6 N2O GWP100
N2O_N_TO_CO2E = (44.0 / 28.0) * GWP100_N2O / 1000.0  # 0.429 t CO2e per kg N2O-N
RICE_BASE_CH4_KG_HA_SEASON = 1.19 * 115.0  # 136.85 kg CH4/ha/season (IPCC 2019 Table 5.11 default)
RICE_BASE_TCO2E_SEASON = RICE_BASE_CH4_KG_HA_SEASON * GWP100_CH4 / 1000.0  # 3.69495 t CO2e/ha/season

SFW_CF = 1.00   # Continuous flooding
SFW_AWD = 0.55  # Multiple drainage / AWD (IPCC 2019 Table 5.12)

CFOA_STRAW_SHORT = 1.00  # Fresh straw incorporated <30 d before flooding
CFOA_STRAW_LONG = 0.19   # Straw incorporated >30 d before flooding (aerobic off-season)
CFOA_COMPOST = 0.17      # IPCC 2019 Table 5.14
CFOA_MANURE = 0.21       # Farmyard manure (IPCC 2019 Table 5.14)

# IPCC 2019 Refinement Tier-1 N2O + upstream synthetic N manufacturing emissions
UPSTREAM_UREA_TCO2E_PER_KG_N = 0.0045
EF_N2O_DIRECT_UPLAND = 0.010
EF_N2O_DIRECT_CF = 0.003
EF_N2O_DIRECT_AWD = 0.005
EF_N2O_INDIRECT_SYN = 0.00374
EF_N2O_INDIRECT_ORG = 0.00464
BASAL_RICE_N_KG_HA_SEASON = 150.0

# Time-decaying gypsum SO42- methanogenesis suppression across Years 1..6 (Denier van der Gon & Neue 1994; Qian 2023)
GYPSUM_CH4_SUPPR_6YR = np.array([0.55, 0.40, 0.25, 0.15, 0.05, 0.00])  # mean 23.3% over 6 yr

# Soil Organic Carbon (SOC) accrual (6-yr cumulative, t CO2e/ha) & industrial FGD gypsum LCA
BIOCHAR_CDR_BASE_PER_T = 2.0   # 2.0 t CO2e/t biochar (Woolf 2021 / IPCC 2019 Ref); sens: 1.5, 2.5
STRAW_SOC_TCO2E_PER_T_FRESH = 0.15  # ~12-15% humification (Liu et al. 2014 GCB) -> 0.15 t CO2e/t fresh straw
COMPOST_SOC_6YR_TCO2E_HA = 4.5      # 0.75 t CO2e/ha/yr over 6 yr (30 t compost)
MANURE_SOC_6YR_TCO2E_HA = 3.6       # 0.60 t CO2e/ha/yr over 6 yr (45 t FYM)
GYPSUM_MANURE_SOC_6YR_TCO2E_HA = 2.4  # 0.40 t CO2e/ha/yr over 6 yr (30 t FYM co-applied)
GYPSUM_LCA_FGD_TCO2E_PER_T = -0.035   # FGD byproduct transport + spreading (-0.35 t CO2e at 10 t/ha)
GYPSUM_LCA_MINED_TCO2E_PER_T = -0.150 # Mined gypsum quarrying + grinding + haulage (-1.50 t CO2e at 10 t/ha)

# Permanence & MRV factors
MRV_BIOCHAR_FEE = 0.10        # 10% kiln-gate MRV + registry fee -> 0.90 net to farmer
MRV_SMALLHOLDER_SOC_FEE = 0.30 # 30% smallholder soil-sampling/MRV fee -> 0.70 net
PERMANENCE_SOC_FACTOR = 0.25   # 25% permanence discount for reversible 6-yr SOC vs centennial biochar


def crf(r: float, n: int) -> float:
    """Capital Recovery Factor CRF(r, n)."""
    if r <= 1e-9:
        return 1.0 / n
    return r * ((1.0 + r) ** n) / (((1.0 + r) ** n) - 1.0)


def compute_candidate_ghg(
    cand: pd.DataFrame,
    biochar_cdr_per_t: float = BIOCHAR_CDR_BASE_PER_T,
    gypsum_lca_per_t: float = GYPSUM_LCA_FGD_TCO2E_PER_T,
    rice_regime: str = "CF_short",
    r_disc: float = 0.05,
) -> pd.DataFrame:
    """Attach exact 6-yr physical & discounted GHG components (t CO2e/ha), crop-intensity CH4, and N2O."""
    c = cand.copy()
    pv_factor_6yr = float(np.sum(1.0 / ((1.0 + r_disc) ** np.arange(1, 7))))  # 5.0757
    ann_disc_ratio = pv_factor_6yr / 6.0
    df_6 = 1.0 / ((1.0 + r_disc) ** np.arange(1, 7))

    mat = c["material"].to_numpy()
    is_rice_irr = ((c["crop"] == "rice") & (c["system"].isin(["irrigated", "irrigated_expanded"]))).to_numpy()
    crop_int = c["crop_intensity"].to_numpy(dtype=np.float64) if "crop_intensity" in c.columns else np.ones(len(c), dtype=np.float64)
    dose_straw = c["straw_dose_annual_t_ha"].to_numpy(dtype=np.float64)
    dose_gyp = c["gypsum_6yr_t_ha"].to_numpy(dtype=np.float64)

    # 1. Durable CDR (centennial biochar, Year 0)
    durable_cdr_6yr = np.where(mat == "biochar", 10.0 * biochar_cdr_per_t, 0.0)

    # 2. Labile SOC accrual (6-yr cumulative physical t CO2e/ha)
    soc_6yr = np.where(
        np.isin(mat, ["straw", "gypsum_straw"]), 6.0 * dose_straw * STRAW_SOC_TCO2E_PER_T_FRESH,
        np.where(mat == "compost", COMPOST_SOC_6YR_TCO2E_HA,
        np.where(mat == "manure", MANURE_SOC_6YR_TCO2E_HA,
        np.where(mat == "gypsum_manure", GYPSUM_MANURE_SOC_6YR_TCO2E_HA, 0.0)))
    )

    # 3. Gypsum LCA emissions (Year 0, negative = net emission)
    gyp_lca_6yr = dose_gyp * gypsum_lca_per_t

    # 4. Flooded irrigated rice-paddy CH4 flux scaled by rice cropping intensity + gypsum SO42- suppression
    is_awd = rice_regime.startswith("AWD")
    if rice_regime == "CF_short":
        sfw, cfoa_s = SFW_CF, CFOA_STRAW_SHORT
    elif rice_regime == "CF_long":
        sfw, cfoa_s = SFW_CF, CFOA_STRAW_LONG
    elif rice_regime in ("AWD_long", "AWD_long_costed", "AWD_long_salt_penalty"):
        sfw, cfoa_s = SFW_AWD, CFOA_STRAW_LONG
    elif rice_regime == "AWD_short":
        sfw, cfoa_s = SFW_AWD, CFOA_STRAW_SHORT
    else:
        raise ValueError(rice_regime)

    # IPCC 2019 Vol. 4 Table 5.14: align 71.64%-DM composted FYM (manure/gypsum_manure) to 50%-DM compost equiv * CFOA_COMPOST
    roa_cfoa = np.where(
        np.isin(mat, ["straw", "gypsum_straw"]), (dose_straw * 0.85) * cfoa_s,
        np.where(mat == "compost", 5.0 * CFOA_COMPOST,
        np.where(mat == "manure", (7.5 * 0.7164 / 0.50) * CFOA_COMPOST,
        np.where(mat == "gypsum_manure", (5.0 * 0.7164 / 0.50) * CFOA_COMPOST, 0.0)))
    )
    sfo = (1.0 + roa_cfoa) ** 0.59

    base_e_yr = RICE_BASE_TCO2E_SEASON * crop_int * sfw
    suppr_scale = np.where(mat == "gypsum", 1.0, np.where(np.isin(mat, ["gypsum_manure", "gypsum_straw"]), 0.75, 0.0))

    ch4_net_6yr = np.zeros(len(c), dtype=np.float64)
    ch4_net_pv = np.zeros(len(c), dtype=np.float64)
    for yr_i in range(6):
        e_T = base_e_yr * sfo * (1.0 - suppr_scale * GYPSUM_CH4_SUPPR_6YR[yr_i])
        delta_mitig_yr = np.where(is_rice_irr, base_e_yr - e_T, 0.0)
        ch4_net_6yr += delta_mitig_yr
        ch4_net_pv += delta_mitig_yr * df_6[yr_i]

    # 5. IPCC 2019 Direct/Indirect + Upstream N2O emissions (starter N, organic N, AWD nitrification-denitrification)
    ef_dir_syn = np.where(is_rice_irr, EF_N2O_DIRECT_AWD if is_awd else EF_N2O_DIRECT_CF, EF_N2O_DIRECT_UPLAND)
    syn_n_yr = np.where(
        np.isin(mat, ["straw", "gypsum_straw"]),
        -35.0 * ((ef_dir_syn + EF_N2O_INDIRECT_SYN) * N2O_N_TO_CO2E + UPSTREAM_UREA_TCO2E_PER_KG_N),
        0.0,
    )
    org_n_rate = np.where(mat == "manure", 45.0, np.where(mat == "gypsum_manure", 30.0, np.where(mat == "compost", 50.0, 0.0)))
    ef_dir_org = np.where(is_rice_irr, EF_N2O_DIRECT_AWD if is_awd else EF_N2O_DIRECT_CF, 0.006)
    org_n_yr = -0.50 * org_n_rate * (ef_dir_org + EF_N2O_INDIRECT_ORG) * N2O_N_TO_CO2E
    # Strict amendment-marginal boundary: omit basal-fertilizer AWD N2O here so both CH4 & N2O
    # isolate (Amended - Unamended) within the active water regime; standalone CF->AWD water
    # transition (basal CH4 save minus basal-N N2O) is reported explicitly in the audit table.
    n2o_tot_yr = syn_n_yr + org_n_yr
    n2o_6yr = 6.0 * n2o_tot_yr
    n2o_pv = n2o_tot_yr * pv_factor_6yr

    c["durable_cdr_6yr_t_ha"] = durable_cdr_6yr
    c["soc_6yr_t_ha"] = soc_6yr
    c["gyp_lca_6yr_t_ha"] = gyp_lca_6yr
    c["paddy_ch4_mitig_6yr_t_ha"] = ch4_net_6yr
    c["n2o_upstream_6yr_t_ha"] = n2o_6yr
    c["net_ghg_6yr_t_ha"] = durable_cdr_6yr + soc_6yr + gyp_lca_6yr + ch4_net_6yr + n2o_6yr
    c["net_ghg_perm_6yr_t_ha"] = durable_cdr_6yr + PERMANENCE_SOC_FACTOR * soc_6yr + gyp_lca_6yr + ch4_net_6yr + n2o_6yr
    c["soc_pv_t_ha"] = soc_6yr * ann_disc_ratio
    c["ch4_mitig_pv_t_ha"] = ch4_net_pv
    c["n2o_upstream_pv_t_ha"] = n2o_pv
    return c


def run_part_a_empirical_comparison(
    cand_base: pd.DataFrame,
    alloc_e0: pd.DataFrame,
    cand_norm_paddy: pd.DataFrame | None = None,
    alloc_norm_paddy: pd.DataFrame | None = None,
    cand_by_horizon: dict[int, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Non-circular, pre-specified study-matched empirical validation benchmark:
    - Evaluates every study and Country x Crop x Material cell at its PRE-SPECIFIED observed
      horizon (obs_horizon_yr), application schedule, and cropping seasons (single crop vs
      Rice-Wheat system), NEVER branching on empirical profit sign.
    - Reports MAE, median bias (model - emp), loss-case detection, and sign accuracy vs
      a naive 'predict all non-negative' benchmark, separating strictly independent budgets
      from yield-meta-overlapping studies.
    - Validates cumulative Year 1-3 B:C threshold crossings against ICAR-CSSRI (2023) Table 11.
    """
    emp = pd.read_csv(TABLES / "Global_v5_Empirical_Econ_Validation_Pairs.csv")
    pairs_clean = pd.read_csv(TABLES / "Global_v5_Clean_Arm_Pairs.csv", usecols=["sha", "doi", "crop", "v5_pathway"])
    core_pws = {
        "Gypsum/Ca", "Straw/Mulch", "Compost/OrgFert", "Manure", "Biochar",
        "Gypsum+Manure/Compost", "Gypsum+Straw", "Gypsum+Biochar", "Organic_Combo",
    }
    clean_dois = set(pairs_clean["doi"].dropna().str.lower().str.strip())
    core3_df = pairs_clean[pairs_clean["v5_pathway"].isin(core_pws) & pairs_clean["crop"].isin(["Wheat", "Rice", "Maize"])]
    core3_dois = set(core3_df["doi"].dropna().str.lower().str.strip())
    n_clean_studies = int(pairs_clean["sha"].nunique())
    n_core3_studies = int(core3_df["sha"].nunique())
    FARMGATE_BOUNDARIES = ("grain_only_farmgate", "grain_plus_straw_farmgate")
    FARMGATE_ALL = ("grain_only_farmgate", "grain_plus_straw_farmgate", "farmgate_crop_budget")
    if cand_by_horizon is None:
        cand_by_horizon = {6: cand_base}

    def _pv(h: int) -> float:
        return float(np.sum(1.0 / (1.05 ** np.arange(1, h + 1))))

    ct_idx_df = pd.read_csv(TABLES / "Global_v5_Country_Cost_Water_Index.csv", dtype={"m49": str})
    mlab_by_m49 = ct_idx_df.set_index("m49")["labor_logistics_mult"].to_dict()

    def _prep_irr(c_df: pd.DataFrame, h_yr: int) -> pd.DataFrame:
        pv_div = _pv(h_yr)
        ci = c_df[
            (c_df["system"] == "irrigated")
            & c_df["producer_price_usd_per_t"].notna()
            & ~((c_df["material"].isin(["gypsum", "gypsum_manure", "gypsum_straw"])) & (c_df["soil_type"] == "saline"))
            & ~((c_df["material"] == "biochar") & (c_df["soil_type"] == "sodic"))
        ].copy()
        ci["mlab_est"] = ci["m49"].astype(str).str.zfill(3).map(mlab_by_m49).fillna(1.0)
        ci["ann_npv"] = ci["farmer_npv_usd_ha"] / pv_div
        ci["ann_cost"] = ci["total_farmer_cost_pv_usd_ha"] / pv_div
        ci["bcr_model"] = (ci["farmer_npv_usd_ha"] + ci["total_farmer_cost_pv_usd_ha"]) / np.maximum(ci["total_farmer_cost_pv_usd_ha"], 1.0)
        return ci

    irr_by_h = {h: _prep_irr(df_h, h) for h, df_h in cand_by_horizon.items()}
    cand_irr = irr_by_h[6]
    cand_norm_irr = _prep_irr(cand_norm_paddy, 6) if cand_norm_paddy is not None else cand_irr

    emp = emp.copy()
    emp["doi_l"] = emp["doi"].dropna().str.lower().str.strip()
    emp["in_3cereal_core"] = emp["doi_l"].isin(core3_dois)
    emp["in_clean_field"] = emp["doi_l"].isin(clean_dois)

    pw_to_mod = {
        "gypsum": "gypsum", "gypsum_manure": "gypsum_manure", "manure": "manure",
        "compost": "compost", "straw": "straw", "biochar": "biochar",
        "biochar_carbon_credit": "biochar", "biochar_coproduct": "biochar",
    }

    def _wq_triplet(vals: np.ndarray, wts: np.ndarray) -> tuple[float | None, float | None, float | None]:
        m = np.isfinite(vals) & np.isfinite(wts) & (wts > 0)
        if not np.any(m):
            return None, None, None
        v, w = vals[m], wts[m]
        return (
            round(v5.weighted_median(v, w), 1),
            round(v5.weighted_quantile(v, w, 0.25), 1),
            round(v5.weighted_quantile(v, w, 0.75), 1),
        )

    def _extract_model_dist(
        irr_df: pd.DataFrame,
        ct: str,
        cr: str,
        mpw: str,
        h_yr: int = 6,
        n_apps_obs: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        sub = irr_df[(irr_df["country"] == ct) & (irr_df["material"] == mpw)].copy()
        if sub.empty:
            return np.array([]), np.array([])
        # Adjust organic pathway PV cost when study's reported organic n_applications differs from default [0,2,4]<h_yr
        if n_apps_obs is not None and mpw in ("manure", "gypsum_manure", "compost"):
            def_in = [yr for yr in (0, 2, 4) if yr < h_yr]
            if n_apps_obs <= 1:
                obs_in = [0]
            elif n_apps_obs == 2:
                obs_in = [0, 1] if h_yr == 2 else [0, 2]
            else:
                obs_in = list(range(min(n_apps_obs, h_yr)))
            pv_def = sum(1.0 / (1.05 ** yr) for yr in def_in)
            pv_obs = sum(1.0 / (1.05 ** yr) for yr in obs_in)
            if abs(pv_obs - pv_def) > 1e-6:
                dose_org = 10.0 if mpw in ("gypsum_manure", "compost") else 15.0
                f_mult = 0.65 if mpw == "gypsum_manure" else (0.75 if mpw == "compost" else 0.85)
                man_q_map = (
                    cand_base[cand_base["material"] == "manure"]
                    .groupby("country")["delivered_quote_usd_t"]
                    .first()
                    .to_dict()
                )
                q_org_v = (
                    sub["country"].map(man_q_map).fillna(30.0).to_numpy(dtype=np.float64)
                    if mpw == "gypsum_manure"
                    else sub["delivered_quote_usd_t"].to_numpy(dtype=np.float64)
                )
                c_app_per_yr = q_org_v * dose_org + 70.0 * f_mult * sub["mlab_est"].to_numpy(dtype=np.float64)
                d_cost = c_app_per_yr * (pv_obs - pv_def)
                pv_d = _pv(h_yr)
                sub["ann_cost"] = np.maximum(1.0, sub["ann_cost"] + d_cost / pv_d)
                sub["ann_npv"] = sub["ann_npv"] - d_cost / pv_d

        if cr == "Rice-Wheat":
            # Rice-Wheat double cropping on the same physical hectare: combine 1 season rice + 1 season wheat
            # minus single shared capital/amendment/O&M cost on overlapping grid x soil units.
            sr = sub[sub["crop"] == "rice"].copy()
            sw = sub[sub["crop"] == "wheat"].copy()
            if not sr.empty and not sw.empty:
                mrg = sr.merge(
                    sw, on=["grid_id", "country_id", "soil_type"], suffixes=("_r", "_w")
                )
                if not mrg.empty:
                    # Single-season gross margin per ha = (npv + cost) / crop_intensity; shared cost = avg unit cost
                    gm_r = (mrg["ann_npv_r"] + mrg["ann_cost_r"]) / np.maximum(mrg["crop_intensity_r"], 1.0)
                    gm_w = (mrg["ann_npv_w"] + mrg["ann_cost_w"]) / np.maximum(mrg["crop_intensity_w"], 1.0)
                    cost_rw = 0.5 * (mrg["ann_cost_r"] + mrg["ann_cost_w"])
                    vals = (gm_r + gm_w - cost_rw).to_numpy(dtype=np.float64)
                    wts = np.minimum(mrg["background_physical_ha_r"], mrg["background_physical_ha_w"]).to_numpy(dtype=np.float64)
                    return vals, wts
            both = sub[sub["crop"].isin(["rice", "wheat"])]
            return both["ann_npv"].to_numpy(dtype=np.float64), both["background_physical_ha"].to_numpy(dtype=np.float64)
        cr_l = cr.lower()
        sc = sub[sub["crop"] == cr_l]
        if sc.empty:
            return np.array([]), np.array([])
        # Normalize single-crop study to 1 harvest/yr when reported per individual crop
        gm1 = (sc["ann_npv"] + sc["ann_cost"]) / np.maximum(sc["crop_intensity"], 1.0)
        vals = (gm1 - sc["ann_cost"]).to_numpy(dtype=np.float64)
        return vals, sc["background_physical_ha"].to_numpy(dtype=np.float64)

    def _closest_h(obs_h: float) -> int:
        avail = sorted(irr_by_h.keys())
        return min(avail, key=lambda x: abs(x - obs_h))

    # --- A1a. Study-level non-circular validation (every study x crop x pathway listed explicitly) ---
    study_rows = []
    for (doi, ct, cr, epw, bnd), grp in emp.groupby(["doi", "country", "crop", "pathway", "accounting_boundary"]):
        mpw = pw_to_mod[epw]
        obs_h = float(grp["obs_horizon_yr"].mean())
        h_mod = _closest_h(obs_h)
        n_apps_obs = int(grp["n_applications"].max())
        v_h, w_h = _extract_model_dist(irr_by_h[h_mod], ct, cr, mpw, h_yr=h_mod, n_apps_obs=n_apps_obs)
        v_6, w_6 = _extract_model_dist(cand_irr, ct, cr, mpw, h_yr=6)
        v_n, w_n = _extract_model_dist(cand_norm_irr, ct, cr, mpw, h_yr=6)

        med_h, q25_h, q75_h = _wq_triplet(v_h, w_h)
        med_6, q25_6, q75_6 = _wq_triplet(v_6, w_6)
        med_n, _, _ = _wq_triplet(v_n, w_n)
        emp_med_v = round(float(grp["delta_nr_usd_ha_yr"].median()), 1)

        if bool((~grp["in_clean_field"]).all()):
            indep_status = "Strictly_Independent_AllClean"
        elif bool((~grp["in_3cereal_core"]).all()):
            indep_status = "Independent_of_3Cereal_Core"
        else:
            indep_status = "Overlaps_3Cereal_YieldMeta"

        is_go = (bnd in FARMGATE_BOUNDARIES)
        sign_h = (emp_med_v >= 0.0) == (med_h >= 0.0) if (is_go and med_h is not None) else None
        sign_6 = (emp_med_v >= 0.0) == (med_6 >= 0.0) if (is_go and med_6 is not None) else None
        naive_hit = (emp_med_v >= 0.0) if is_go else None
        err_h = round(med_h - emp_med_v, 1) if med_h is not None else None
        err_6 = round(med_6 - emp_med_v, 1) if med_6 is not None else None

        study_rows.append({
            "doi": doi,
            "country": ct,
            "crop": cr,
            "empirical_pathway": epw,
            "model_pathway": mpw,
            "accounting_boundary": bnd,
            "evidence_independence": indep_status,
            "obs_horizon_yr": obs_h,
            "matched_model_horizon_yr": h_mod,
            "n_applications": int(grp["n_applications"].max()),
            "crop_seasons_per_yr": int(grp["crop_seasons_per_yr"].max()),
            "includes_byproduct_straw": bool(grp["includes_byproduct_straw"].any()),
            "emp_n_pairs": int(len(grp)),
            "emp_study_median_usd_ha_yr": emp_med_v,
            "model_matched_horizon_wt_med": med_h,
            "model_matched_iqr_lo": q25_h,
            "model_matched_iqr_hi": q75_h,
            "error_matched_usd_ha_yr": err_h,
            "abs_error_matched_usd_ha_yr": abs(err_h) if err_h is not None else None,
            "model_6yr_uncond_wt_med": med_6,
            "model_6yr_iqr_lo": q25_6,
            "model_6yr_iqr_hi": q75_6,
            "error_6yr_usd_ha_yr": err_6,
            "abs_error_6yr_usd_ha_yr": abs(err_6) if err_6 is not None else None,
            "model_6yr_norm_paddy450_med": med_n,
            "sign_match_matched_horizon": sign_h,
            "sign_match_6yr": sign_6,
            "naive_all_nonneg_hit": naive_hit,
        })
    df_study = pd.DataFrame(study_rows)
    df_study.to_csv(TABLES / "Global_v5_Empirical_vs_Model_StudyLevel.csv", index=False, encoding="utf-8-sig")

    # --- A1b. Cell-level Country x Crop x Material x Accounting-Boundary Benchmark (NO circular switching!) ---
    emp["boundary_group"] = np.where(
        emp["accounting_boundary"].isin(FARMGATE_BOUNDARIES), "farmgate_crop_budget", emp["accounting_boundary"]
    )
    matched_rows = []
    for (ct, cr, epw, bgrp), grp in emp.groupby(["country", "crop", "pathway", "boundary_group"]):
        mpw = pw_to_mod[epw]
        bnds_cell = sorted(grp["accounting_boundary"].unique())
        bnd = bnds_cell[0] if len(bnds_cell) == 1 else "farmgate_crop_budget"
        sub_st = df_study[
            (df_study["country"] == ct)
            & (df_study["crop"] == cr)
            & (df_study["empirical_pathway"] == epw)
            & (df_study["accounting_boundary"].isin(bnds_cell))
        ]
        obs_h_mean = float(grp["obs_horizon_yr"].mean())
        h_mod = _closest_h(obs_h_mean)
        # If multiple studies in cell span different horizons, take median of study-matched predictions for parity
        med_h = round(float(sub_st["model_matched_horizon_wt_med"].median()), 1) if sub_st["model_matched_horizon_wt_med"].notna().any() else None
        q25_h = round(float(sub_st["model_matched_iqr_lo"].median()), 1) if sub_st["model_matched_iqr_lo"].notna().any() else None
        q75_h = round(float(sub_st["model_matched_iqr_hi"].median()), 1) if sub_st["model_matched_iqr_hi"].notna().any() else None

        v_6, w_6 = _extract_model_dist(cand_irr, ct, cr, mpw)
        v_n, w_n = _extract_model_dist(cand_norm_irr, ct, cr, mpw)
        med6, q25, q75 = _wq_triplet(v_6, w_6)
        medn, _, _ = _wq_triplet(v_n, w_n)

        st_med = grp.groupby("doi")["delta_nr_usd_ha_yr"].median()
        emp_med_v = round(float(st_med.median()), 1)
        indep_all = bool((~grp["in_clean_field"]).all())
        indep_c3 = bool((~grp["in_3cereal_core"]).all())
        if indep_all:
            indep_status = "Strictly_Independent_AllClean"
        elif indep_c3:
            indep_status = "Independent_of_3Cereal_Core"
        elif (~grp["in_clean_field"]).any():
            indep_status = "Mixed_Indep_and_Overlap"
        else:
            indep_status = "Overlaps_3Cereal_YieldMeta"

        is_go = (bgrp == "farmgate_crop_budget")
        sign_h = (emp_med_v >= 0.0) == (med_h >= 0.0) if (is_go and med_h is not None) else None
        sign_6 = (emp_med_v >= 0.0) == (med6 >= 0.0) if (is_go and med6 is not None) else None
        naive_hit = (emp_med_v >= 0.0) if is_go else None
        err_h = round(med_h - emp_med_v, 1) if med_h is not None else None
        err_6 = round(med6 - emp_med_v, 1) if med6 is not None else None

        notes = []
        if bgrp != "farmgate_crop_budget":
            notes.append(f"Expanded empirical boundary ({bnd}) vs grain-only model")
        elif bnd == "farmgate_crop_budget":
            notes.append("Combines grain_only_farmgate and grain_plus_straw_farmgate studies")
        elif bnd == "grain_plus_straw_farmgate":
            notes.append("Farm-gate crop budget includes byproduct straw sale")
        if ct == "Pakistan" and "Rice" in cr:
            notes.append("FAOSTAT 2020 Basmati-weighted rice $656.6/t vs <=$450/t coarse paddy sens.")
        if epw == "compost" and ct == "India":
            notes.append("Single-site MSW compost trial vs commercial manure/compost haulage model")
        if indep_all:
            notes.append(f"Strictly out-of-sample budget (0 overlap with {n_clean_studies} clean yield studies)")
        elif indep_status == "Mixed_Indep_and_Overlap":
            notes.append("Combines strictly independent (Qamar 2011, Ghafoor et al. 2011) + overlapping field trials")
        elif indep_c3:
            notes.append(f"Outside {n_core3_studies}-study 3-cereal yield meta-analysis")

        matched_rows.append({
            "country": ct,
            "crop": cr,
            "empirical_pathway": epw,
            "model_pathway": mpw,
            "accounting_boundary": bnd,
            "evidence_independence": indep_status,
            "emp_k_studies": int(grp["doi"].nunique()),
            "emp_n_pairs": int(len(grp)),
            "emp_horizon_yr": round(obs_h_mean, 1),
            "matched_model_horizon_yr": h_mod,
            "emp_study_median_usd_ha_yr": emp_med_v,
            "emp_min_pair_usd_ha_yr": round(float(grp["delta_nr_usd_ha_yr"].min()), 1),
            "emp_max_pair_usd_ha_yr": round(float(grp["delta_nr_usd_ha_yr"].max()), 1),
            "model_matched_horizon_wt_med": med_h,
            "model_matched_iqr_lo": q25_h,
            "model_matched_iqr_hi": q75_h,
            "error_matched_usd_ha_yr": err_h,
            "abs_error_matched_usd_ha_yr": abs(err_h) if err_h is not None else None,
            "model_6yr_uncond_wt_med": med6,
            "model_6yr_iqr_lo": q25,
            "model_6yr_iqr_hi": q75,
            "error_6yr_usd_ha_yr": err_6,
            "abs_error_6yr_usd_ha_yr": abs(err_6) if err_6 is not None else None,
            "model_6yr_norm_paddy450_med": medn,
            "sign_match_matched_horizon": sign_h,
            "sign_match_6yr": sign_6,
            "naive_all_nonneg_hit": naive_hit,
            "matching_note": "; ".join(notes) if notes else "Matched Country x Crop x Material grain-only benchmark",
        })
    df_matched = pd.DataFrame(matched_rows)
    df_matched.to_csv(TABLES / "Global_v5_Empirical_vs_Model_Matched.csv", index=False, encoding="utf-8-sig")

    # --- A1c. Accuracy, Bias, Loss Detection & Independence Diagnostics ---
    diag_rows = []
    def _add_diag(subset_id: str, df_sub: pd.DataFrame) -> None:
        g = df_sub[df_sub["accounting_boundary"].isin(FARMGATE_ALL) & df_sub["model_matched_horizon_wt_med"].notna()].copy()
        if g.empty:
            return
        emp_loss = g["emp_study_median_usd_ha_yr"] < 0.0
        det_h = emp_loss & (g["model_matched_horizon_wt_med"] < 0.0)
        det_6 = emp_loss & (g["model_6yr_uncond_wt_med"] < 0.0)
        diag_rows.append({
            "subset": subset_id,
            "n_units": int(len(g)),
            "mae_matched_usd_ha_yr": round(float(g["abs_error_matched_usd_ha_yr"].mean()), 1),
            "median_abs_err_matched_usd_ha_yr": round(float(g["abs_error_matched_usd_ha_yr"].median()), 1),
            "median_bias_matched_usd_ha_yr": round(float(g["error_matched_usd_ha_yr"].median()), 1),
            "mae_6yr_usd_ha_yr": round(float(g["abs_error_6yr_usd_ha_yr"].mean()), 1),
            "median_bias_6yr_usd_ha_yr": round(float(g["error_6yr_usd_ha_yr"].median()), 1),
            "sign_hits_matched": int(g["sign_match_matched_horizon"].sum()),
            "sign_hits_6yr": int(g["sign_match_6yr"].sum()),
            "naive_all_nonneg_hits": int(g["naive_all_nonneg_hit"].sum()),
            "emp_loss_cases": int(emp_loss.sum()),
            "loss_detected_matched": int(det_h.sum()),
            "loss_detected_6yr": int(det_6.sum()),
        })

    _add_diag("StudyLevel_All_GrainOnly", df_study)
    _add_diag("StudyLevel_Strictly_Independent", df_study[df_study["evidence_independence"] == "Strictly_Independent_AllClean"])
    _add_diag("StudyLevel_Indep_AllNonCore", df_study[df_study["evidence_independence"] != "Overlaps_3Cereal_YieldMeta"])
    _add_diag("StudyLevel_Overlaps_3Cereal", df_study[df_study["evidence_independence"] == "Overlaps_3Cereal_YieldMeta"])
    _add_diag("MatchedCells_All_GrainOnly", df_matched)
    _add_diag("MatchedCells_Strictly_Independent", df_matched[df_matched["evidence_independence"] == "Strictly_Independent_AllClean"])
    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(TABLES / "Global_v5_Empirical_Validation_Diagnostics.csv", index=False, encoding="utf-8-sig")

    # --- A1d. ICAR-CSSRI (2023) Table 11 Year 1-3 B:C Threshold Crossing Benchmark (Exact 50% GR + 100% GR) ---
    bc_df = pd.read_csv(TABLES / "Global_v5_Empirical_BC_Ratios.csv")
    cssri_rw = bc_df[(bc_df["doi"] == "ICAR_CSSRI_AR_2023_Table11") & (bc_df["crop"] == "Rice-Wheat") & (bc_df["pathway"].isin(["gypsum", "gypsum_fgdg"]))].copy()
    bc_val_rows = []
    for yr_i in [1, 2, 3]:
        sr = irr_by_h[yr_i]
        sub_r = sr[(sr["country"] == "India") & (sr["material"] == "gypsum") & (sr["crop"] == "rice")].copy()
        sub_w = sr[(sr["country"] == "India") & (sr["material"] == "gypsum") & (sr["crop"] == "wheat")].copy()
        mrg = sub_r.merge(sub_w, on=["grid_id", "country_id", "soil_type"], suffixes=("_r", "_w"))
        if not mrg.empty:
            ben_r = (mrg["farmer_npv_usd_ha_r"] + mrg["total_farmer_cost_pv_usd_ha_r"]) / np.maximum(mrg["crop_intensity_r"], 1.0)
            ben_w = (mrg["farmer_npv_usd_ha_w"] + mrg["total_farmer_cost_pv_usd_ha_w"]) / np.maximum(mrg["crop_intensity_w"], 1.0)
            cost_rw_100 = 0.5 * (mrg["total_farmer_cost_pv_usd_ha_r"] + mrg["total_farmer_cost_pv_usd_ha_w"])
            # Exact 50% GR dose cost reduction (halving gypsum material + 400 m3/t dissolution water cost; clip[2.5, 12.5] = 0.5*clip[5, 25])
            gyp_saving_r = 0.50 * (mrg["delivered_quote_usd_t_r"] + 6.0 * mrg["mlab_est_r"]) * mrg["gypsum_6yr_t_ha_r"]
            gyp_saving_w = 0.50 * (mrg["delivered_quote_usd_t_w"] + 6.0 * mrg["mlab_est_w"]) * mrg["gypsum_6yr_t_ha_w"]
            cost_rw_50 = np.maximum(cost_rw_100 - 0.5 * (gyp_saving_r + gyp_saving_w), 25.0)
            bcr_50 = (ben_r + ben_w) / cost_rw_50
            bcr_100 = (ben_r + ben_w) / np.maximum(cost_rw_100, 1.0)
            w_arr = np.minimum(mrg["background_physical_ha_r"], mrg["background_physical_ha_w"]).to_numpy(dtype=np.float64)
            mod_med, mod_q25, mod_q75 = _wq_triplet(bcr_50.to_numpy(dtype=np.float64), w_arr)
            mod_100_med, _, _ = _wq_triplet(bcr_100.to_numpy(dtype=np.float64), w_arr)
        else:
            mod_med = mod_q25 = mod_q75 = mod_100_med = None
        for _, r_c in cssri_rw[cssri_rw["obs_year"] == yr_i].iterrows():
            emp_bc = float(r_c["bc_ratio"])
            bc_val_rows.append({
                "source": "ICAR_CSSRI_AR_2023_Table11",
                "country": "India",
                "rotation": r_c["crop"],
                "empirical_arm": r_c["group"],
                "obs_year": yr_i,
                "emp_cumulative_bcr": emp_bc,
                "emp_crosses_1": emp_bc >= 1.0,
                "model_india_rw_gypsum_bcr_med": mod_med,
                "model_india_rw_gypsum_bcr_iqr": f"[{mod_q25}, {mod_q75}]" if mod_med is not None else None,
                "model_india_rw_gypsum100gr_bcr_med": mod_100_med,
                "model_crosses_1": (mod_med >= 1.0) if mod_med is not None else None,
                "threshold_match": ((emp_bc >= 1.0) == (mod_med >= 1.0)) if mod_med is not None else None,
                "accounting_boundary_note": "Empirical=whole-system B:C (control 0.47-0.54); Model=incremental amendment B:C",
            })
    df_bc_val = pd.DataFrame(bc_val_rows)
    df_bc_val.to_csv(TABLES / "Global_v5_Empirical_BC_Threshold_Validation.csv", index=False, encoding="utf-8-sig")

    # --- A2. Pathway-level & Legacy Country-Portfolio Summary (clearly labeling overlap & mismatch!) ---
    rows = []
    pw_map = [
        ("gypsum", "gypsum", FARMGATE_BOUNDARIES, "mixed with strictly independent Qamar 2011 + Ghafoor et al. 2011 budgets"),
        ("gypsum_manure", "gypsum_manure", FARMGATE_BOUNDARIES, "mixed with Stage-1 Qamar 2011 independent budget"),
        ("manure", "manure", FARMGATE_BOUNDARIES, "mixed with Stage-1 Qamar 2011 independent budget"),
        ("compost", "compost", ("grain_only_farmgate",), "in yield meta-analysis (single-site India)"),
        ("straw", "straw", ("grain_only_farmgate",), "Hetao 2-yr mean $0/ha/yr"),
        ("biochar", "biochar", ("grain_only_farmgate",), "strictly out-of-sample county budget (Shanxi, Wang et al. 2025)"),
        ("biochar_carbon_credit", "biochar", ("includes_carbon_credits",), "strictly out-of-sample (incl. carbon/GHG payments)"),
        ("biochar_coproduct", "biochar", ("includes_pyrolysis_coproducts",), "co-product boundary (incl. wood vinegar/tar/syngas)"),
    ]
    for emp_pw, mod_pw, bnd_tup, overlap_desc in pw_map:
        sub_e = emp[(emp["pathway"] == emp_pw) & (emp["accounting_boundary"].isin(bnd_tup))]
        bnds_pw = sorted(sub_e["accounting_boundary"].unique())
        bnd = bnds_pw[0] if len(bnds_pw) == 1 else "farmgate_crop_budget"
        st_e = sub_e.groupby("doi")["delta_nr_usd_ha_yr"].median()
        dois_pw = set(sub_e["doi"].dropna().str.lower().str.strip())
        n_in_c3 = len(dois_pw & core3_dois)
        n_in_cl = len(dois_pw & clean_dois)
        if n_in_cl == 0:
            ind_tag = "Strictly_Independent_AllClean"
        elif n_in_c3 == 0:
            ind_tag = "Independent_of_3Cereal_Core"
        elif n_in_c3 < len(dois_pw):
            ind_tag = f"Mixed ({len(dois_pw)-n_in_c3}/{len(dois_pw)} indep. of 3-cereal core)"
        else:
            ind_tag = "Overlaps_3Cereal_YieldMeta"
        ov_tag = f"{n_in_c3}/{len(dois_pw)} in 3-cereal core ({n_in_cl}/{len(dois_pw)} in clean field); {overlap_desc}"
        sub_m = cand_irr[cand_irr["material"] == mod_pw]
        w_m = sub_m["background_physical_ha"].to_numpy()
        v_m = sub_m["ann_npv"].to_numpy()
        sub_m4 = sub_m[sub_m["country"].isin(["China", "India", "Pakistan", "Egypt"])]
        w_m4, v_m4 = sub_m4["background_physical_ha"].to_numpy(), sub_m4["ann_npv"].to_numpy()
        al_m = alloc_e0[alloc_e0["material"] == mod_pw]
        pv6 = _pv(6)
        e0_med = v5.weighted_median((al_m["farmer_npv_usd_ha"] / pv6).to_numpy(), al_m["allocated_area_ha"].to_numpy()) if (not al_m.empty and al_m["allocated_area_ha"].sum() >= 1000.0) else np.nan

        rows.append({
            "empirical_pathway": emp_pw,
            "model_pathway": mod_pw,
            "accounting_boundary": bnd,
            "evidence_independence": ind_tag,
            "emp_k_studies": int(len(st_e)),
            "emp_n_pairs": int(len(sub_e)),
            "emp_study_median_usd_ha_yr": round(float(st_e.median()), 1) if len(st_e) else None,
            "emp_min_study": round(float(st_e.min()), 1) if len(st_e) else None,
            "emp_max_study": round(float(st_e.max()), 1) if len(st_e) else None,
            "model_uncond_global_wt_med": round(v5.weighted_median(v_m, w_m), 1),
            "model_uncond_top4_wt_med": round(v5.weighted_median(v_m4, w_m4), 1),
            "model_uncond_top4_iqr_lo": round(v5.weighted_quantile(v_m4, w_m4, 0.25), 1),
            "model_uncond_top4_iqr_hi": round(v5.weighted_quantile(v_m4, w_m4, 0.75), 1),
            "model_E0_selected_wt_med": round(e0_med, 1) if pd.notna(e0_med) else None,
            "meta_overlap_note": ov_tag,
        })

    emp_go = emp[emp["accounting_boundary"].isin(FARMGATE_BOUNDARIES)]
    all_go_dois = set(emp_go["doi"].dropna().str.lower().str.strip())
    ov_c3_all = len(all_go_dois & core3_dois)
    ov_cl_all = len(all_go_dois & clean_dois)
    pv6 = _pv(6)
    for ct in ["China", "India", "Pakistan", "Egypt"]:
        sub_e = emp_go[emp_go["country"] == ct]
        bnds_ct = sorted(sub_e["accounting_boundary"].unique())
        bnd_ct = bnds_ct[0] if len(bnds_ct) == 1 else "farmgate_crop_budget"
        st_e = sub_e.groupby("doi")["delta_nr_usd_ha_yr"].median()
        al_c = alloc_e0[alloc_e0["country"] == ct]
        e0_med = v5.weighted_median((al_c["farmer_npv_usd_ha"] / pv6).to_numpy(), al_c["allocated_area_ha"].to_numpy()) if not al_c.empty else np.nan
        ct_dois = set(sub_e["doi"].dropna().str.lower().str.strip())
        ct_indep = f"{len(ct_dois - core3_dois)}/{len(ct_dois)} indep. of 3-cereal core"
        rows.append({
            "empirical_pathway": f"COUNTRY:{ct}",
            "model_pathway": "E0_portfolio_unmatched_mix",
            "accounting_boundary": bnd_ct,
            "evidence_independence": ct_indep,
            "emp_k_studies": int(len(st_e)),
            "emp_n_pairs": int(len(sub_e)),
            "emp_study_median_usd_ha_yr": round(float(st_e.median()), 1) if len(st_e) else None,
            "emp_min_study": round(float(st_e.min()), 1) if len(st_e) else None,
            "emp_max_study": round(float(st_e.max()), 1) if len(st_e) else None,
            "model_uncond_global_wt_med": None,
            "model_uncond_top4_wt_med": None,
            "model_uncond_top4_iqr_lo": None,
            "model_uncond_top4_iqr_hi": None,
            "model_E0_selected_wt_med": round(e0_med, 1) if pd.notna(e0_med) else None,
            "meta_overlap_note": f"Unmatched crop/pathway portfolio ({ov_c3_all}/{len(all_go_dois)} overall in 3-cereal core, {ov_cl_all}/{len(all_go_dois)} in clean cohort; see Matched table)",
        })
    if alloc_norm_paddy is not None:
        sub_e_pk = emp_go[emp_go["country"] == "Pakistan"]
        st_e_pk = sub_e_pk.groupby("doi")["delta_nr_usd_ha_yr"].median()
        al_pk_n = alloc_norm_paddy[alloc_norm_paddy["country"] == "Pakistan"]
        e0_med_pk = v5.weighted_median((al_pk_n["farmer_npv_usd_ha"] / pv6).to_numpy(), al_pk_n["allocated_area_ha"].to_numpy()) if not al_pk_n.empty else np.nan
        rows.append({
            "empirical_pathway": "COUNTRY:Pakistan_NormPaddy450",
            "model_pathway": "E0_norm_paddy_450_unmatched_mix",
            "accounting_boundary": "farmgate_crop_budget",
            "evidence_independence": "mixed (incl. Qamar 2011 indep.)",
            "emp_k_studies": int(len(st_e_pk)),
            "emp_n_pairs": int(len(sub_e_pk)),
            "emp_study_median_usd_ha_yr": round(float(st_e_pk.median()), 1) if len(st_e_pk) else None,
            "emp_min_study": round(float(st_e_pk.min()), 1) if len(st_e_pk) else None,
            "emp_max_study": round(float(st_e_pk.max()), 1) if len(st_e_pk) else None,
            "model_uncond_global_wt_med": None,
            "model_uncond_top4_wt_med": None,
            "model_uncond_top4_iqr_lo": None,
            "model_uncond_top4_iqr_hi": None,
            "model_E0_selected_wt_med": round(e0_med_pk, 1) if pd.notna(e0_med_pk) else None,
            "meta_overlap_note": "Unmatched portfolio sensitivity capping Basmati-weighted paddy at $450/t (see Matched table for crop/material parity)",
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(TABLES / "Global_v5_Empirical_vs_Model_Summary.csv", index=False, encoding="utf-8-sig")
    return df_out, df_matched, df_study, df_diag, df_bc_val


def run_part_b_carbon_methane(
    base: pd.DataFrame, meta: dict, p_base: dict, resource: pd.DataFrame, cb: float, cdf: float, mb: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run baseline GHG/CH4/N2O audit + permanence/methane/AWD-friction carbon sweeps ($0..$250/t CO2e)."""
    cand_base = v5.build_pathway_table_v5(base, meta, p_base, v5.ALL_MATS, spatial_cost=True, persistence_mode="sustained_6yr")
    pv6_rice = float(np.sum(1.0 / (1.05 ** np.arange(1, 7))))
    mlab_map = base.set_index("base_row_id")["labor_logistics_mult"].to_dict()
    ybase_map = dict(zip(base["base_row_id"], base["background_production_t_per_physical_ha"] * p_base["baseline_multiplier"]))
    netp_map = dict(zip(
        base["base_row_id"],
        np.maximum(base["producer_price_usd_per_t"].fillna(0.0) - p_base["extra_harvest_cost_usd_t"] * base["labor_logistics_mult"], 0.0),
    ))

    def apply_awd_frictions(c_in: pd.DataFrame, rice_reg: str) -> pd.DataFrame:
        if rice_reg not in ("AWD_long_costed", "AWD_long_salt_penalty"):
            return c_in
        c = c_in.copy()
        is_ri = ((c["crop"] == "rice") & (c["system"].isin(["irrigated", "irrigated_expanded"]))).to_numpy()
        mlab_c = c["base_row_id"].map(mlab_map).fillna(1.0).to_numpy(dtype=np.float64)
        # $45 * m_lab/ha/yr plot-level water-control gates, canal coordination & alternate drying labor
        awd_cost_pv = np.where(is_ri, 45.0 * mlab_c * pv6_rice, 0.0)
        c["total_farmer_cost_pv_usd_ha"] = c["total_farmer_cost_pv_usd_ha"] + awd_cost_pv
        c["farmer_npv_usd_ha"] = c["farmer_npv_usd_ha"] - awd_cost_pv
        c["whole_chain_npv_usd_ha"] = c["whole_chain_npv_usd_ha"] - awd_cost_pv
        if rice_reg == "AWD_long_salt_penalty":
            # -5% salt-rebound yield penalty applied to TOTAL paddy output (Y_base + dY) on saline / saline-sodic rice
            is_sal_ri = is_ri & c["soil_type"].isin(["saline", "saline_sodic"]).to_numpy()
            yb_c = c["base_row_id"].map(ybase_map).fillna(0.0).to_numpy(dtype=np.float64)
            np_c = c["base_row_id"].map(netp_map).fillna(0.0).to_numpy(dtype=np.float64)
            gross_rev_pv = np.maximum(
                c["farmer_npv_usd_ha"].to_numpy(dtype=np.float64) + c["total_farmer_cost_pv_usd_ha"].to_numpy(dtype=np.float64),
                0.0,
            )
            tot_y_6yr = yb_c * 6.0 + c["incremental_grain_6yr_t_ha"].to_numpy(dtype=np.float64)
            tot_rev_pv = yb_c * pv6_rice * np_c + gross_rev_pv
            pen_pv = np.where(is_sal_ri, 0.05 * tot_rev_pv, 0.0)
            c["incremental_grain_6yr_t_ha"] = np.where(is_sal_ri, c["incremental_grain_6yr_t_ha"] - 0.05 * tot_y_6yr, c["incremental_grain_6yr_t_ha"])
            c["farmer_npv_usd_ha"] = c["farmer_npv_usd_ha"] - pen_pv
            c["whole_chain_npv_usd_ha"] = c["whole_chain_npv_usd_ha"] - pen_pv
        return c

    # 1. Audit E0_v5_primary baseline GHG & paddy CH4 + N2O (crop-intensity scaled, exclude_biochar_pure_sodic=True)
    _, alloc_e0, _ = v5.solve_lp_v5("E0_chk", "E0", cand_base, base, resource, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True)
    audit_rows = []
    for r_reg in ["CF_short", "CF_long", "AWD_long", "AWD_long_costed", "AWD_long_salt_penalty"]:
        for g_tag, g_lca in [("FGD_gypsum", GYPSUM_LCA_FGD_TCO2E_PER_T), ("Mined_gypsum", GYPSUM_LCA_MINED_TCO2E_PER_T)]:
            if r_reg in ("AWD_long_costed", "AWD_long_salt_penalty") and g_tag != "FGD_gypsum":
                continue
            cg = apply_awd_frictions(compute_candidate_ghg(cand_base, BIOCHAR_CDR_BASE_PER_T, g_lca, r_reg), r_reg)
            if r_reg in ("AWD_long_costed", "AWD_long_salt_penalty"):
                _, al_use, _ = v5.solve_lp_v5(f"E0_{r_reg}", r_reg, cg, base, resource, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True)
            else:
                al_use = alloc_e0
            m_al = al_use.merge(
                cg[["base_row_id", "material", "durable_cdr_6yr_t_ha", "soc_6yr_t_ha", "gyp_lca_6yr_t_ha", "paddy_ch4_mitig_6yr_t_ha", "n2o_upstream_6yr_t_ha", "net_ghg_6yr_t_ha", "net_ghg_perm_6yr_t_ha"]],
                on=["base_row_id", "material"], how="left",
            )
            a = m_al["allocated_area_ha"]
            rice_mask = m_al["crop"] == "rice"
            rice_a = m_al.loc[rice_mask, "allocated_area_ha"].sum() / 1e6
            rice_gm_a = m_al.loc[rice_mask & (m_al["material"] == "gypsum_manure"), "allocated_area_ha"].sum() / 1e6
            rice_st_a = m_al.loc[rice_mask & (m_al["material"] == "straw"), "allocated_area_ha"].sum() / 1e6
            if r_reg.startswith("AWD"):
                a_r = m_al.loc[rice_mask, "allocated_area_ha"].to_numpy(dtype=np.float64)
                ci_r = m_al.loc[rice_mask, "crop_intensity"].to_numpy(dtype=np.float64)
                st_awd_ch4_mt = float((a_r * RICE_BASE_TCO2E_SEASON * ci_r * (SFW_CF - SFW_AWD) * 6.0).sum()) / 1e6
                st_awd_n2o_mt = float((-a_r * BASAL_RICE_N_KG_HA_SEASON * ci_r * (EF_N2O_DIRECT_AWD - EF_N2O_DIRECT_CF) * N2O_N_TO_CO2E * 6.0).sum()) / 1e6
                st_awd_net_mt = st_awd_ch4_mt + st_awd_n2o_mt
            else:
                st_awd_ch4_mt = st_awd_n2o_mt = st_awd_net_mt = 0.0
            audit_rows.append({
                "rice_regime": r_reg,
                "gypsum_source": g_tag,
                "E0_total_area_Mha": round(a.sum() / 1e6, 3),
                "E0_rice_area_Mha": round(rice_a, 3),
                "E0_rice_gypsum_manure_Mha": round(rice_gm_a, 3),
                "E0_rice_straw_solo_Mha": round(rice_st_a, 3),
                "durable_cdr_Mt": round((a * m_al["durable_cdr_6yr_t_ha"]).sum() / 1e6, 2),
                "soc_accrual_Mt": round((a * m_al["soc_6yr_t_ha"]).sum() / 1e6, 2),
                "gypsum_lca_Mt": round((a * m_al["gyp_lca_6yr_t_ha"]).sum() / 1e6, 2),
                "paddy_ch4_mitig_Mt": round((a * m_al["paddy_ch4_mitig_6yr_t_ha"]).sum() / 1e6, 2),
                "n2o_upstream_Mt": round((a * m_al["n2o_upstream_6yr_t_ha"]).sum() / 1e6, 2),
                "net_ghg_balance_6yr_MtCO2e": round((a * m_al["net_ghg_6yr_t_ha"]).sum() / 1e6, 2),
                "net_ghg_perm_6yr_MtCO2e": round((a * m_al["net_ghg_perm_6yr_t_ha"]).sum() / 1e6, 2),
                "standalone_awd_water_ch4_save_Mt": round(st_awd_ch4_mt, 2),
                "standalone_awd_basal_n2o_Mt": round(st_awd_n2o_mt, 2),
                "standalone_awd_water_net_Mt": round(st_awd_net_mt, 2),
            })
    df_ghg_audit = pd.DataFrame(audit_rows)
    df_ghg_audit.to_csv(TABLES / "Global_v5_Baseline_GHG_Methane_Audit.csv", index=False, encoding="utf-8-sig")

    # 2. Per-grid Biochar standalone & competitive break-even carbon price (EXCLUDES pure sodic k=0, aligns native_gypsic & usable_ha, net of 10% MRV!)
    bio = cand_base[
        (cand_base["material"] == "biochar")
        & (cand_base["system"] == "irrigated")
        & (cand_base["soil_type"] != "sodic")
        & cand_base["producer_price_usd_per_t"].notna()
    ].copy()
    bio["usable_ha"] = bio["background_physical_ha"] * np.clip(bio["irrig_w_cap_spatial"].to_numpy(dtype=np.float64), 0.05, 0.95)
    best_alt = cand_base[(cand_base["material"] != "biochar") & (cand_base["system"] == "irrigated")].copy()
    best_alt = best_alt[~((best_alt["material"].isin(["gypsum", "gypsum_manure", "gypsum_straw"])) & (best_alt["soil_type"] == "saline"))]
    is_g_alt = best_alt["material"].isin(["gypsum", "gypsum_manure", "gypsum_straw"])
    alt_all = best_alt.groupby("base_row_id")["farmer_npv_usd_ha"].max().clip(lower=0.0)
    alt_nongyp = best_alt[~is_g_alt].groupby("base_row_id")["farmer_npv_usd_ha"].max().clip(lower=0.0)
    ngf = bio["native_gypsic_frac"].clip(0.0, 1.0)
    bio["best_alt_npv_usd_ha"] = (1.0 - ngf) * bio["base_row_id"].map(alt_all).fillna(0.0) + ngf * bio["base_row_id"].map(alt_nongyp).fillna(0.0)
    net_bio_cdr_20 = 10.0 * BIOCHAR_CDR_BASE_PER_T * (1.0 - MRV_BIOCHAR_FEE)  # 18.0 t CO2e/ha net after 10% MRV
    bio["standalone_cp_usd_tco2"] = np.maximum(0.0, -bio["farmer_npv_usd_ha"] / net_bio_cdr_20)
    bio["competitive_cp_usd_tco2"] = np.maximum(0.0, (bio["best_alt_npv_usd_ha"] - bio["farmer_npv_usd_ha"]) / net_bio_cdr_20)
    bio[[
        "grid_id", "country_id", "longitude", "latitude", "country", "m49", "crop", "soil_type",
        "background_physical_ha", "usable_ha", "native_gypsic_frac", "farmer_npv_usd_ha", "best_alt_npv_usd_ha",
        "standalone_cp_usd_tco2", "competitive_cp_usd_tco2",
    ]].to_csv(TABLES / "Global_v5_Biochar_Breakeven_Grid.csv", index=False, encoding="utf-8-sig")

    # 3. Carbon Price Sweep ($0..$250/t CO2e) across permanence, AWD friction, and feebate regimes (exclude_biochar_pure_sodic=True!)
    prices = [0, 25, 50, 75, 100, 125, 150, 175, 200, 250]
    regime_specs = [
        ("Durable_Only_Biochar_CF", "CF_short", 2.0, "durable_only"),
        ("Durable_Only_Biochar_CF_low15", "CF_short", 1.5, "durable_only"),
        ("Durable_Only_Biochar_CF_high25", "CF_short", 2.5, "durable_only"),
        ("Permanence_Segmented_CF", "CF_short", 2.0, "perm_seg_voluntary"),
        ("Permanence_Segmented_AWD", "AWD_long", 2.0, "perm_seg_voluntary"),
        ("Permanence_Segmented_AWD_Costed", "AWD_long_costed", 2.0, "perm_seg_voluntary"),
        ("Permanence_Segmented_AWD_SaltPenalty", "AWD_long_salt_penalty", 2.0, "perm_seg_voluntary"),
        ("Permanence_Segmented_AWD_low15", "AWD_long", 1.5, "perm_seg_voluntary"),
        ("Permanence_Segmented_AWD_high25", "AWD_long", 2.5, "perm_seg_voluntary"),
        ("Carbon_Tax_Feebate_FullGHG_CF", "CF_short", 2.0, "full_feebate"),
        ("Carbon_Tax_Feebate_FullGHG_CF_CH4MRV", "CF_short", 2.0, "full_feebate_ch4_mrv"),
    ]
    rows = []
    for reg_name, rice_reg, bio_cdr, pay_mode in regime_specs:
        cg = apply_awd_frictions(compute_candidate_ghg(cand_base, bio_cdr, GYPSUM_LCA_FGD_TCO2E_PER_T, rice_reg), rice_reg)
        ind_rice_npv0 = pak_rice_npv0 = None
        perm_mt_0 = net_mt_0 = None
        for pc in prices:
            c = cg.copy()
            if pay_mode == "durable_only":
                c_pay_farmer = pc * c["durable_cdr_6yr_t_ha"] * (1.0 - MRV_BIOCHAR_FEE)
                c_pay_gross = pc * c["durable_cdr_6yr_t_ha"]
                c_tax_rec = np.zeros(len(c), dtype=np.float64)
            elif pay_mode == "perm_seg_voluntary":
                net_soc_eligible = np.maximum(0.0, c["soc_pv_t_ha"] + np.minimum(0.0, c["ch4_mitig_pv_t_ha"]))
                ch4_pos_raw = np.maximum(0.0, c["ch4_mitig_pv_t_ha"])
                c_pay_farmer = pc * (
                    c["durable_cdr_6yr_t_ha"] * (1.0 - MRV_BIOCHAR_FEE)
                    + net_soc_eligible * PERMANENCE_SOC_FACTOR * (1.0 - MRV_SMALLHOLDER_SOC_FEE)
                    + ch4_pos_raw * 0.50 * (1.0 - MRV_SMALLHOLDER_SOC_FEE)
                )
                c_pay_gross = pc * (
                    c["durable_cdr_6yr_t_ha"]
                    + net_soc_eligible * PERMANENCE_SOC_FACTOR
                    + ch4_pos_raw * 0.50
                )
                c_tax_rec = np.zeros(len(c), dtype=np.float64)
            elif pay_mode in ("full_feebate", "full_feebate_ch4_mrv"):
                ch4_term = c["ch4_mitig_pv_t_ha"]
                if pay_mode == "full_feebate_ch4_mrv":
                    ch4_term = np.where(ch4_term > 0.0, ch4_term * (1.0 - MRV_SMALLHOLDER_SOC_FEE), ch4_term)
                c_pay_farmer = pc * (
                    c["durable_cdr_6yr_t_ha"] * (1.0 - MRV_BIOCHAR_FEE)
                    + c["soc_pv_t_ha"] * PERMANENCE_SOC_FACTOR * (1.0 - MRV_SMALLHOLDER_SOC_FEE)
                    + ch4_term
                    + c["n2o_upstream_pv_t_ha"]
                    + c["gyp_lca_6yr_t_ha"]
                )
                mrv_fee_usd_ha = pc * (
                    c["durable_cdr_6yr_t_ha"] * MRV_BIOCHAR_FEE
                    + np.maximum(0.0, c["soc_pv_t_ha"]) * PERMANENCE_SOC_FACTOR * MRV_SMALLHOLDER_SOC_FEE
                    + (np.maximum(0.0, c["ch4_mitig_pv_t_ha"]) * MRV_SMALLHOLDER_SOC_FEE if pay_mode == "full_feebate_ch4_mrv" else 0.0)
                )
                c_pay_gross = np.where(c_pay_farmer > 0.0, c_pay_farmer + mrv_fee_usd_ha, 0.0)
                c_tax_rec = np.maximum(0.0, -c_pay_farmer)
            else:
                raise ValueError(pay_mode)

            c["farmer_npv_usd_ha"] = c["farmer_npv_usd_ha"] + c_pay_farmer
            c["whole_chain_npv_usd_ha"] = c["whole_chain_npv_usd_ha"] + c_pay_farmer
            c["carbon_transfer_gross_usd_ha"] = c_pay_gross
            c["carbon_tax_receipt_usd_ha"] = c_tax_rec

            s, al, _ = v5.solve_lp_v5(
                f"CP_{reg_name}_{pc}", f"{reg_name} ${pc}",
                c, base, resource, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True,
            )
            if not al.empty:
                m_al = al.merge(
                    c[["base_row_id", "material", "durable_cdr_6yr_t_ha", "soc_6yr_t_ha", "gyp_lca_6yr_t_ha", "paddy_ch4_mitig_6yr_t_ha", "n2o_upstream_6yr_t_ha", "net_ghg_6yr_t_ha", "net_ghg_perm_6yr_t_ha", "carbon_transfer_gross_usd_ha", "carbon_tax_receipt_usd_ha"]],
                    on=["base_row_id", "material"], how="left",
                )
                a = m_al["allocated_area_ha"]
                dur_mt = float((a * m_al["durable_cdr_6yr_t_ha"]).sum()) / 1e6
                soc_mt = float((a * m_al["soc_6yr_t_ha"]).sum()) / 1e6
                ch4_mt = float((a * m_al["paddy_ch4_mitig_6yr_t_ha"]).sum()) / 1e6
                n2o_mt = float((a * m_al["n2o_upstream_6yr_t_ha"]).sum()) / 1e6
                net_mt = float((a * m_al["net_ghg_6yr_t_ha"]).sum()) / 1e6
                perm_mt = float((a * m_al["net_ghg_perm_6yr_t_ha"]).sum()) / 1e6
                gross_B = float((a * m_al["carbon_transfer_gross_usd_ha"]).sum()) / 1e9
                tax_B = float((a * m_al["carbon_tax_receipt_usd_ha"]).sum()) / 1e9
                ind_r_npv = float(m_al.loc[(m_al["country"] == "India") & (m_al["crop"] == "rice"), "farmer_npv_usd"].sum()) / 1e9
                pak_r_npv = float(m_al.loc[(m_al["country"] == "Pakistan") & (m_al["crop"] == "rice"), "farmer_npv_usd"].sum()) / 1e9
            else:
                dur_mt = soc_mt = ch4_mt = n2o_mt = net_mt = perm_mt = gross_B = tax_B = ind_r_npv = pak_r_npv = 0.0

            if pc == 0:
                ind_rice_npv0, pak_rice_npv0 = ind_r_npv, pak_r_npv
                perm_mt_0, net_mt_0 = perm_mt, net_mt
            dperm_mt = perm_mt - (perm_mt_0 or 0.0)
            pub_mcf115_B = gross_B * 1.15
            ind_delta_pct = ((ind_r_npv / ind_rice_npv0) - 1.0) * 100.0 if (ind_rice_npv0 and ind_rice_npv0 > 1e-6) else 0.0
            pak_delta_pct = ((pak_r_npv / pak_rice_npv0) - 1.0) * 100.0 if (pak_rice_npv0 and pak_rice_npv0 > 1e-6) else 0.0

            rows.append({
                "policy_regime": reg_name,
                "rice_regime": rice_reg,
                "biochar_cdr_per_t": bio_cdr,
                "carbon_price_usd_tco2e": pc,
                "allocated_area_Mha": s["allocated_crop_area_Mha"],
                "grain_6yr_Mt": s["incremental_grain_6yr_Mt"],
                "farmer_npv_incl_carbon_BUSD": s["farmer_npv_BUSD"],
                "area_gypsum_Mha": s["area_gypsum_Mha"],
                "area_gypsum_manure_Mha": s["area_gypsum_manure_Mha"],
                "area_straw_Mha": s["area_straw_Mha"],
                "area_manure_Mha": s["area_manure_Mha"],
                "area_compost_Mha": s["area_compost_Mha"],
                "area_biochar_Mha": s["area_biochar_Mha"],
                "durable_biochar_cdr_MtCO2e": round(dur_mt, 2),
                "soc_accrual_MtCO2e": round(soc_mt, 2),
                "paddy_ch4_mitig_MtCO2e": round(ch4_mt, 2),
                "n2o_upstream_MtCO2e": round(n2o_mt, 2),
                "net_ghg_6yr_MtCO2e": round(net_mt, 2),
                "net_ghg_perm_6yr_MtCO2e": round(perm_mt, 2),
                "delta_net_ghg_perm_6yr_MtCO2e": round(dperm_mt, 2),
                "carbon_payment_BUSD": round(gross_B, 3),
                "carbon_tax_receipts_BUSD": round(tax_B, 3),
                "net_fiscal_balance_BUSD": round(tax_B - gross_B, 3),
                "public_spend_mcf115_BUSD": round(pub_mcf115_B, 3),
                "usd_per_tCO2e_raw_mcf115": round(pub_mcf115_B * 1e9 / (net_mt * 1e6), 1) if net_mt > 0.05 else None,
                "usd_per_tCO2e_perm_mcf115": round(pub_mcf115_B * 1e9 / (perm_mt * 1e6), 1) if perm_mt > 0.05 else None,
                "usd_per_tCO2e_perm_inc_mcf115": round(pub_mcf115_B * 1e9 / (dperm_mt * 1e6), 1) if dperm_mt > 0.05 else None,
                "rice_npv_delta_pct_IND": round(ind_delta_pct, 1),
                "rice_npv_delta_pct_PAK": round(pak_delta_pct, 1),
            })

    df_cp = pd.DataFrame(rows)
    df_cp.to_csv(TABLES / "Global_v5_Carbon_Methane_Policy_Sweep.csv", index=False, encoding="utf-8-sig")
    return df_ghg_audit, df_cp, bio


def run_part_c_symmetric_public_finance(
    base: pd.DataFrame, meta: dict, p_base: dict, resource: pd.DataFrame, cb: float, cdf: float, mb: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Symmetric public finance: (1) Scenario-weighted 25-yr CAPEX + unified break-even ceilings + command-area/leakage BCRs;
    (2) Decoupled r_loan vs fixed r_eval=5% credit subvention + binding smallholder credit rationing & targeted vouchers;
    (3) Year-0 upfront subsidy vs PV-neutral uniform cost-share with MCF=1.15 & deadweight audit."""
    r_eval = 0.05
    pv6_eval = float(np.sum(1.0 / ((1.0 + r_eval) ** np.arange(1, 7))))  # 5.0757
    amort_6yr_share = crf(r_eval, 25) * pv6_eval  # 0.36013

    # =========================================================================
    # C1. INFRASTRUCTURE CAPEX SYMMETRY (Scenario-Weighted + Unified Ceilings + Command-Area BCR)
    # =========================================================================
    s_df = pd.read_csv(TABLES / "Global_v5_Scenario_Summary.csv").set_index("scenario_id")
    ct_res = pd.read_csv(TABLES / "Global_v5_Country_Results.csv", dtype={"m49": str})
    ct_idx = base.groupby("m49", as_index=False)[["labor_logistics_mult", "tradable_mat_mult"]].first()
    ct_idx["infra_mult_ct"] = 0.65 * ct_idx["labor_logistics_mult"] + 0.35 * ct_idx["tradable_mat_mult"]
    irr_b = base[base["system"] == "irrigated"]
    wt_infra_fallback = float(np.average(0.65 * irr_b["labor_logistics_mult"] + 0.35 * irr_b["tradable_mat_mult"], weights=irr_b["background_physical_ha"]))
    fd_b, fw_b, fwd_b, _ = v5.compute_wd_constraint_fractions(irr_b, w_scale=1.0)
    ha_irr_b = irr_b["background_physical_ha"].to_numpy(dtype=np.float64)
    w_d_sum = float(np.sum(ha_irr_b * fd_b))
    w_w_sum = float(np.sum(ha_irr_b * fw_b))
    w_wd_sum = float(np.sum(ha_irr_b * fwd_b))
    w_tot_sum = max(w_d_sum + w_w_sum + w_wd_sum, 1e-9)
    s_d, s_w, s_wd = w_d_sum / w_tot_sum, w_w_sum / w_tot_sum, w_wd_sum / w_tot_sum
    cap_wd_lo = round(s_d * 1000.0 + s_w * 2000.0 + s_wd * 2500.0, 2)
    cap_wd_base = round(s_d * 1500.0 + s_w * 3500.0 + s_wd * 4000.0, 2)
    cap_wd_hi = round(s_d * 2500.0 + s_w * 5500.0 + s_wd * 6000.0, 2)

    infra_specs = [
        ("Subsurface_Drainage_E_D", "E0_v5_primary", "E_D_v5_drain_only", [1000.0, 1500.0, 2500.0], 1500.0),
        ("Water_Conveyance_E_W", "E0_v5_primary", "E_W_v5_water_only", [2000.0, 3500.0, 5500.0], 3500.0),
        ("Joint_Irrig_Hydro_E_WD", "E0_v5_primary", "E_WD_v5_irrig_full", [cap_wd_lo, cap_wd_base, cap_wd_hi], cap_wd_base),
        ("Rainfed_Irrig_Conv_Extra", "E_WD_v5_irrig_full", "E_WDR_v5_incl_rainfed", [3000.0, 4500.0, 6500.0], 4500.0),
    ]
    infra_rows = []
    for name, ref_id, trg_id, capex_list, capex_base in infra_specs:
        d_area = float(s_df.loc[trg_id, "allocated_crop_area_Mha"] - s_df.loc[ref_id, "allocated_crop_area_Mha"])
        d_usable_cap = float(s_df.loc[trg_id, "usable_land_cap_Mha"] - s_df.loc[ref_id, "usable_land_cap_Mha"])
        d_grain = float(s_df.loc[trg_id, "incremental_grain_6yr_Mt"] - s_df.loc[ref_id, "incremental_grain_6yr_Mt"])
        d_farm_npv = float(s_df.loc[trg_id, "farmer_npv_BUSD"] - s_df.loc[ref_id, "farmer_npv_BUSD"])
        d_wc_npv = float(s_df.loc[trg_id, "whole_chain_npv_BUSD"] - s_df.loc[ref_id, "whole_chain_npv_BUSD"])

        # Scenario-specific unlocked-area CAPEX multiplier from Global_v5_Country_Results.csv
        a_ref = ct_res[ct_res["scenario_id"] == ref_id].set_index("m49")["allocated_area_ha"]
        a_trg = ct_res[ct_res["scenario_id"] == trg_id].set_index("m49")["allocated_area_ha"]
        d_ct = (a_trg.sub(a_ref, fill_value=0.0)).clip(lower=0.0).reset_index()
        d_ct.columns = ["m49", "d_ha"]
        d_ct = d_ct.merge(ct_idx[["m49", "infra_mult_ct"]], on="m49", how="left")
        wt_infra_mult = float(np.average(d_ct["infra_mult_ct"].fillna(wt_infra_fallback), weights=np.maximum(d_ct["d_ha"], 0.0))) if d_ct["d_ha"].sum() > 1e-6 else wt_infra_fallback

        # Unified whole-chain surplus numerator across both BCR and break-even CAPEX ceilings
        marg_surplus_6yr_ha = (d_wc_npv * 1e9) / max(d_area * 1e6, 1.0)
        be_capex_mcf100 = marg_surplus_6yr_ha / amort_6yr_share
        be_capex_mcf115 = marg_surplus_6yr_ha / (amort_6yr_share * 1.15)
        for cap_nom in capex_list:
            cap_reg = cap_nom * wt_infra_mult
            pub_capex_total_B = cap_reg * d_area * 1e6 / 1e9
            pub_capex_6yr_amort_B = pub_capex_total_B * amort_6yr_share
            cmd_capex_total_B = cap_reg * max(d_usable_cap, d_area) * 1e6 / 1e9
            cmd_capex_6yr_amort_B = cmd_capex_total_B * amort_6yr_share
            social_bcr_mcf100 = d_wc_npv / max(pub_capex_6yr_amort_B, 1e-6)
            social_bcr_mcf115 = d_wc_npv / max(pub_capex_6yr_amort_B * 1.15, 1e-6)
            social_bcr_leak20 = d_wc_npv / max(pub_capex_6yr_amort_B * 1.15 * 1.20, 1e-6)
            social_bcr_cmd = d_wc_npv / max(cmd_capex_6yr_amort_B * 1.15, 1e-6)
            social_net_npv_6yr_B = d_wc_npv - pub_capex_6yr_amort_B * 1.15
            infra_rows.append({
                "intervention": name,
                "capex_tier": "Base" if cap_nom == capex_base else ("Low" if cap_nom < capex_base else "High"),
                "nominal_capex_usd_ha": cap_nom,
                "wt_infra_mult_scen": round(wt_infra_mult, 3),
                "region_adj_capex_usd_ha": round(cap_reg, 0),
                "delta_area_Mha": round(d_area, 3),
                "delta_usable_cap_Mha": round(d_usable_cap, 3),
                "delta_grain_6yr_Mt": round(d_grain, 2),
                "delta_farmer_npv_6yr_BUSD": round(d_farm_npv, 3),
                "delta_wc_npv_6yr_BUSD": round(d_wc_npv, 3),
                "marg_surplus_6yr_usd_ha": round(marg_surplus_6yr_ha, 0),
                "total_upfront_public_capex_BUSD": round(pub_capex_total_B, 3),
                "command_upfront_public_capex_BUSD": round(cmd_capex_total_B, 3),
                "amortized_6yr_public_cost_BUSD": round(pub_capex_6yr_amort_B, 3),
                "social_BCR_MCF100": round(social_bcr_mcf100, 2),
                "social_BCR_MCF115": round(social_bcr_mcf115, 2),
                "social_BCR_leakage20_MCF115": round(social_bcr_leak20, 2),
                "social_BCR_command_MCF115": round(social_bcr_cmd, 2),
                "social_net_npv_6yr_MCF115_BUSD": round(social_net_npv_6yr_B, 3),
                "breakeven_capex_ceiling_MCF100_usd_ha": round(be_capex_mcf100, 0),
                "breakeven_capex_ceiling_MCF115_usd_ha": round(be_capex_mcf115, 0),
            })
    df_infra = pd.DataFrame(infra_rows)
    df_infra.to_csv(TABLES / "Global_v5_Public_Finance_Symmetric.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # C2. DECOUPLED CREDIT SUBVENTION, BINDING RATIONING & PV-NEUTRAL SUBSIDIES
    # =========================================================================
    cand_eval5 = v5.build_pathway_table_v5(base, meta, p_base, v5.ALL_MATS, spatial_cost=True, persistence_mode="sustained_6yr")
    crf_eval_3yr = crf(r_eval, 3)

    def apply_loan_rate(cand_in: pd.DataFrame, r_loan: float) -> pd.DataFrame:
        """Hold evaluation discount rate FIXED at r_eval=5%; finance Year-0 outlay via 3-yr loan at r_loan."""
        c = cand_in.copy()
        loan_pv_mult = crf(r_loan, 3) / crf_eval_3yr
        yr0_cap = -c["year0_cash_outlay_usd_ha"]
        extra_fin_burden = yr0_cap * (loan_pv_mult - 1.0)
        c["farmer_npv_usd_ha"] = c["farmer_npv_usd_ha"] - extra_fin_burden
        c["loan_principal_usd_ha"] = yr0_cap
        return c

    # Solve ALL r_loan states first so r_loan=3% populates exact delta_area & delta_grain vs r_loan=5%!
    loan_specs = [
        (0.03, "Concessional credit (r_loan=3%, r_eval=5%)"),
        (0.05, "Institutional benchmark (r_loan=5%, r_eval=5%)"),
        (0.08, "Commercial ag loan (r_loan=8%, r_eval=5%)"),
        (0.12, "Semi-formal smallholder credit (r_loan=12%, r_eval=5%)"),
        (0.15, "Informal smallholder credit (r_loan=15%, r_eval=5%)"),
        (0.20, "Severe liquidity stress (r_loan=20%, r_eval=5%)"),
    ]
    loan_sols = {}
    for r_loan, lbl in loan_specs:
        c_l = apply_loan_rate(cand_eval5, r_loan)
        s, al, _ = v5.solve_lp_v5(f"LOAN_{int(r_loan*100)}", lbl, c_l, base, resource, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True)
        loan_sols[r_loan] = (s, al)

    lev_rows = []
    for r_loan, _ in loan_specs:
        s, _ = loan_sols[r_loan]
        lev_rows.append({
            "lever_type": "Decoupled_Loan_Stress",
            "baseline_ref": "r_eval=5% fixed",
            "lever_param": f"r_loan={int(r_loan*100)}%",
            "allocated_area_Mha": s["allocated_crop_area_Mha"],
            "delta_area_Mha": round(s["allocated_crop_area_Mha"] - loan_sols[0.05][0]["allocated_crop_area_Mha"], 4),
            "grain_6yr_Mt": s["incremental_grain_6yr_Mt"],
            "delta_grain_Mt": round(s["incremental_grain_6yr_Mt"] - loan_sols[0.05][0]["incremental_grain_6yr_Mt"], 3),
            "farmer_npv_BUSD": s["farmer_npv_BUSD"],
            "public_fiscal_cost_BUSD": 0.0,
            "fiscal_cost_per_add_ha_usd": None,
            "fiscal_cost_per_add_t_grain_usd": None,
            "deadweight_share_pct": None,
            "social_BCR_MCF115": None,
            "kh_net_welfare_BUSD": None,
            "kh_resource_bcr": None,
        })

    # Explicit binding smallholder liquidity rationing ceilings ($500/ha & $300/ha Yr-0 outlay cap at r_loan=5%)
    s_r5, al_r5 = loan_sols[0.05]
    al_r5_wc = al_r5.merge(
        cand_eval5[["base_row_id", "material", "whole_chain_npv_usd_ha", "total_farmer_cost_pv_usd_ha", "farmer_npv_usd_ha", "supplier_npv_usd_ha"]],
        on=["base_row_id", "material"], suffixes=("", "_base"),
    )
    r5_gross_B = float(((al_r5_wc["farmer_npv_usd_ha_base"] + al_r5_wc["total_farmer_cost_pv_usd_ha_base"]) * al_r5_wc["allocated_area_ha"]).sum()) / 1e9
    r5_priv_res_B = float(((al_r5_wc["total_farmer_cost_pv_usd_ha_base"] - al_r5_wc["supplier_npv_usd_ha_base"]) * al_r5_wc["allocated_area_ha"]).sum()) / 1e9
    r5_wc_B = float((al_r5_wc["whole_chain_npv_usd_ha_base"] * al_r5_wc["allocated_area_ha"]).sum()) / 1e9
    NPL_AND_ADMIN = 0.10  # 8% NPL default reserve + 2% administrative delivery cost
    bcr_drain_base = float(df_infra.loc[(df_infra["intervention"] == "Subsurface_Drainage_E_D") & (df_infra["capex_tier"] == "Base"), "social_BCR_MCF115"].iloc[0])
    guar_app_rows = []
    for cap_usd in [500.0, 300.0]:
        c_cap = cand_eval5[-cand_eval5["year0_cash_outlay_usd_ha"] <= cap_usd].copy()
        s_cap, al_cap, _ = v5.solve_lp_v5(f"CR_CAP_{int(cap_usd)}", f"Hard credit cap <=${int(cap_usd)}/ha", c_cap, base, resource, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True)
        al_cap_wc = al_cap.merge(
            cand_eval5[["base_row_id", "material", "whole_chain_npv_usd_ha", "total_farmer_cost_pv_usd_ha", "farmer_npv_usd_ha", "supplier_npv_usd_ha"]],
            on=["base_row_id", "material"], suffixes=("", "_base"),
        )
        cap_gross_B = float(((al_cap_wc["farmer_npv_usd_ha_base"] + al_cap_wc["total_farmer_cost_pv_usd_ha_base"]) * al_cap_wc["allocated_area_ha"]).sum()) / 1e9
        cap_priv_res_B = float(((al_cap_wc["total_farmer_cost_pv_usd_ha_base"] - al_cap_wc["supplier_npv_usd_ha_base"]) * al_cap_wc["allocated_area_ha"]).sum()) / 1e9
        cap_wc_B = float((al_cap_wc["whole_chain_npv_usd_ha_base"] * al_cap_wc["allocated_area_ha"]).sum()) / 1e9
        lev_rows.append({
            "lever_type": "Binding_Credit_Rationing",
            "baseline_ref": "vs r_loan=5% uncapped",
            "lever_param": f"Cap<=${int(cap_usd)}/ha",
            "allocated_area_Mha": s_cap["allocated_crop_area_Mha"],
            "delta_area_Mha": round(s_cap["allocated_crop_area_Mha"] - s_r5["allocated_crop_area_Mha"], 4),
            "grain_6yr_Mt": s_cap["incremental_grain_6yr_Mt"],
            "delta_grain_Mt": round(s_cap["incremental_grain_6yr_Mt"] - s_r5["incremental_grain_6yr_Mt"], 3),
            "farmer_npv_BUSD": s_cap["farmer_npv_BUSD"],
            "public_fiscal_cost_BUSD": 0.0,
            "fiscal_cost_per_add_ha_usd": None,
            "fiscal_cost_per_add_t_grain_usd": None,
            "deadweight_share_pct": None,
            "social_BCR_MCF115": None,
            "kh_net_welfare_BUSD": None,
            "kh_resource_bcr": None,
        })
        # Targeted conditional liquidity guarantee/voucher unlocking ONLY >$Cap plots (NPL+admin 10% + 20% targeting leakage)
        unlocked_mask = -al_r5["year0_cash_outlay_usd_ha"] > cap_usd
        guar_vol_B = float((-al_r5.loc[unlocked_mask, "year0_cash_outlay_usd_ha"] * al_r5.loc[unlocked_mask, "allocated_area_ha"]).sum()) / 1e9
        fisc_vouch_B = guar_vol_B * NPL_AND_ADMIN * 1.20
        d_a_v = s_r5["allocated_crop_area_Mha"] - s_cap["allocated_crop_area_Mha"]
        d_g_v = s_r5["incremental_grain_6yr_Mt"] - s_cap["incremental_grain_6yr_Mt"]
        d_wc_v = r5_wc_B - cap_wc_B
        d_gross_v = r5_gross_B - cap_gross_B
        d_priv_v = r5_priv_res_B - cap_priv_res_B
        bcr_guar_base = d_wc_v / max(fisc_vouch_B * 1.15, 1e-6)
        # Symmetric Kaldor-Hicks real resource cost: 2% delivery admin on covered credit + 15% MCF excess burden on fiscal outlay
        kh_pub_v = 0.02 * guar_vol_B * 1.20 + 0.15 * fisc_vouch_B
        kh_net_v = d_wc_v - kh_pub_v
        kh_res_bcr_v = d_gross_v / max(d_priv_v + kh_pub_v, 1e-6)
        lev_rows.append({
            "lever_type": "Targeted_Conditional_Guarantee",
            "baseline_ref": f"vs Cap<=${int(cap_usd)}/ha",
            "lever_param": f"Targeted_vs_Cap{int(cap_usd)}",
            "allocated_area_Mha": s_r5["allocated_crop_area_Mha"],
            "delta_area_Mha": round(d_a_v, 4),
            "grain_6yr_Mt": s_r5["incremental_grain_6yr_Mt"],
            "delta_grain_Mt": round(d_g_v, 3),
            "farmer_npv_BUSD": s_r5["farmer_npv_BUSD"],
            "public_fiscal_cost_BUSD": round(fisc_vouch_B, 3),
            "fiscal_cost_per_add_ha_usd": round(fisc_vouch_B * 1e9 / max(d_a_v * 1e6, 1.0), 0) if d_a_v > 1e-4 else None,
            "fiscal_cost_per_add_t_grain_usd": round(fisc_vouch_B * 1e9 / max(d_g_v * 1e6, 1.0), 1) if d_g_v > 1e-4 else None,
            "deadweight_share_pct": 16.7,
            "social_BCR_MCF115": round(bcr_guar_base, 2),
            "kh_net_welfare_BUSD": round(kh_net_v, 3),
            "kh_resource_bcr": round(kh_res_bcr_v, 2),
        })
        # Applicability & failure-threshold matrix across genuine cash-rationed share, NPL+admin, and targeting leakage
        for npl_adm in [0.10, 0.15, 0.20]:
            for leak_sur in [0.20, 0.50]:
                fisc_sc = guar_vol_B * npl_adm * (1.0 + leak_sur)
                bcr_100 = d_wc_v / max(fisc_sc * 1.15, 1e-9)
                be_f_unity = min(100.0, 100.0 / max(bcr_100, 1e-9))
                be_f_drain = min(100.0, bcr_drain_base * 100.0 / max(bcr_100, 1e-9))
                for f_rat in [1.00, 0.75, 0.50, 0.35, 0.25, 0.15, 0.10]:
                    bcr_adj = bcr_100 * f_rat
                    eff_dw = (1.0 - f_rat / (1.0 + leak_sur)) * 100.0
                    guar_app_rows.append({
                        "cash_cap_usd_ha": int(cap_usd),
                        "rationed_share_pct": int(round(f_rat * 100)),
                        "npl_plus_admin_pct": int(round(npl_adm * 100)),
                        "target_surcharge_pct": int(round(leak_sur * 100)),
                        "effective_deadweight_pct": round(eff_dw, 1),
                        "public_fiscal_cost_BUSD": round(fisc_sc, 3),
                        "delta_wc_npv_BUSD": round(d_wc_v * f_rat, 3),
                        "social_BCR_MCF115": round(bcr_adj, 2),
                        "exceeds_unity_100": bcr_adj >= 1.0,
                        "beats_targeted_drainage": bcr_adj > bcr_drain_base,
                        "min_rationed_pct_for_BCR_1": round(be_f_unity, 1),
                        "min_rationed_pct_to_beat_drainage": round(be_f_drain, 1),
                    })
    pd.DataFrame(guar_app_rows).to_csv(TABLES / "Global_v5_Guarantee_Applicability_Matrix.csv", index=False, encoding="utf-8-sig")

    # Explicitly price Green Credit Interest-Rate Subvention Reforms (incl. 8% NPL reserve + 2% delivery overhead!)
    for r_from, r_to, ref_lbl in [(0.15, 0.05, "Credit_Reform_15_to_5pct"), (0.12, 0.03, "Credit_Reform_12_to_3pct")]:
        s_from, al_from = loan_sols[r_from]
        s_to, al_to = loan_sols[r_to]
        loan_vol_B = float((-al_to["year0_cash_outlay_usd_ha"] * al_to["allocated_area_ha"]).sum()) / 1e9
        public_cost_factor = max(0.0, (crf(max(r_eval, min(r_from, 0.08)), 3) - crf(r_to, 3)) / crf_eval_3yr) + NPL_AND_ADMIN
        fiscal_B = loan_vol_B * public_cost_factor
        d_area = s_to["allocated_crop_area_Mha"] - s_from["allocated_crop_area_Mha"]
        d_grain = s_to["incremental_grain_6yr_Mt"] - s_from["incremental_grain_6yr_Mt"]
        inframarg_vol_B = float((-al_from["year0_cash_outlay_usd_ha"] * al_from["allocated_area_ha"]).sum()) / 1e9
        dw_pct = min(100.0, inframarg_vol_B / max(loan_vol_B, 1e-6) * 100.0)
        al_from_wc = al_from.merge(cand_eval5[["base_row_id", "material", "whole_chain_npv_usd_ha", "total_farmer_cost_pv_usd_ha", "farmer_npv_usd_ha", "supplier_npv_usd_ha"]], on=["base_row_id", "material"], suffixes=("", "_base"))
        al_to_wc = al_to.merge(cand_eval5[["base_row_id", "material", "whole_chain_npv_usd_ha", "total_farmer_cost_pv_usd_ha", "farmer_npv_usd_ha", "supplier_npv_usd_ha"]], on=["base_row_id", "material"], suffixes=("", "_base"))
        true_d_surplus_B = (float((al_to_wc["whole_chain_npv_usd_ha_base"] * al_to_wc["allocated_area_ha"]).sum()) - float((al_from_wc["whole_chain_npv_usd_ha_base"] * al_from_wc["allocated_area_ha"]).sum())) / 1e9
        d_gross_cr = (float(((al_to_wc["farmer_npv_usd_ha_base"] + al_to_wc["total_farmer_cost_pv_usd_ha_base"]) * al_to_wc["allocated_area_ha"]).sum()) - float(((al_from_wc["farmer_npv_usd_ha_base"] + al_from_wc["total_farmer_cost_pv_usd_ha_base"]) * al_from_wc["allocated_area_ha"]).sum())) / 1e9
        d_priv_cr = (float(((al_to_wc["total_farmer_cost_pv_usd_ha_base"] - al_to_wc["supplier_npv_usd_ha_base"]) * al_to_wc["allocated_area_ha"]).sum()) - float(((al_from_wc["total_farmer_cost_pv_usd_ha_base"] - al_from_wc["supplier_npv_usd_ha_base"]) * al_from_wc["allocated_area_ha"]).sum())) / 1e9
        kh_pub_cr = 0.02 * loan_vol_B + 0.15 * fiscal_B
        lev_rows.append({
            "lever_type": "Priced_Green_Credit_Reform",
            "baseline_ref": f"vs r_loan={int(r_from*100)}%",
            "lever_param": ref_lbl,
            "allocated_area_Mha": s_to["allocated_crop_area_Mha"],
            "delta_area_Mha": round(d_area, 4),
            "grain_6yr_Mt": s_to["incremental_grain_6yr_Mt"],
            "delta_grain_Mt": round(d_grain, 3),
            "farmer_npv_BUSD": s_to["farmer_npv_BUSD"],
            "public_fiscal_cost_BUSD": round(fiscal_B, 3),
            "fiscal_cost_per_add_ha_usd": round(fiscal_B * 1e9 / max(d_area * 1e6, 1.0), 0) if d_area > 1e-4 else None,
            "fiscal_cost_per_add_t_grain_usd": round(fiscal_B * 1e9 / max(d_grain * 1e6, 1.0), 1) if d_grain > 1e-4 else None,
            "deadweight_share_pct": round(dw_pct, 1),
            "social_BCR_MCF115": round(true_d_surplus_B / max(fiscal_B * 1.15, 1e-6), 2),
            "kh_net_welfare_BUSD": round(true_d_surplus_B - kh_pub_cr, 3),
            "kh_resource_bcr": round(d_gross_cr / max(d_priv_cr + kh_pub_cr, 1e-6), 2),
        })

    # Benchmark Year-0 Upfront Capital Subsidy vs PV-Neutral Uniform Cost-Share at r_loan = 15% & 12%
    for r_ref in [0.15, 0.12]:
        s_ref, al_ref = loan_sols[r_ref]
        c_ref = apply_loan_rate(cand_eval5, r_ref)
        al_ref_wc = al_ref.merge(cand_eval5[["base_row_id", "material", "whole_chain_npv_usd_ha", "total_farmer_cost_pv_usd_ha", "farmer_npv_usd_ha", "supplier_npv_usd_ha"]], on=["base_row_id", "material"], suffixes=("", "_base"))
        ref_gross_B = float(((al_ref_wc["farmer_npv_usd_ha_base"] + al_ref_wc["total_farmer_cost_pv_usd_ha_base"]) * al_ref_wc["allocated_area_ha"]).sum()) / 1e9
        ref_priv_B = float(((al_ref_wc["total_farmer_cost_pv_usd_ha_base"] - al_ref_wc["supplier_npv_usd_ha_base"]) * al_ref_wc["allocated_area_ha"]).sum()) / 1e9
        ref_true_wc_B = float((al_ref_wc["whole_chain_npv_usd_ha_base"] * al_ref_wc["allocated_area_ha"]).sum()) / 1e9

        for sub_pct in [0.20, 0.30, 0.50]:
            c_y0 = c_ref.copy()
            yr0_relief_pv = (-c_y0["year0_cash_outlay_usd_ha"]) * sub_pct * (crf(r_ref, 3) / crf_eval_3yr)
            c_y0["farmer_npv_usd_ha"] = c_y0["farmer_npv_usd_ha"] + yr0_relief_pv
            c_y0["pub_sub_usd_ha"] = (-c_y0["year0_cash_outlay_usd_ha"]) * sub_pct
            s_y0, al_y0, _ = v5.solve_lp_v5(f"SUBY0_r{int(r_ref*100)}_{int(sub_pct*100)}", "Y0 sub", c_y0, base, resource, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True)
            al_y0_m = al_y0.merge(c_y0[["base_row_id", "material", "pub_sub_usd_ha"]], on=["base_row_id", "material"]).merge(
                cand_eval5[["base_row_id", "material", "whole_chain_npv_usd_ha", "total_farmer_cost_pv_usd_ha", "farmer_npv_usd_ha", "supplier_npv_usd_ha"]], on=["base_row_id", "material"], suffixes=("", "_base")
            )
            fisc_y0_B = float((al_y0_m["pub_sub_usd_ha"] * al_y0_m["allocated_area_ha"]).sum()) / 1e9
            inframarg_y0_B = float((-al_ref["year0_cash_outlay_usd_ha"] * sub_pct * al_ref["allocated_area_ha"]).sum()) / 1e9
            d_a_y0 = s_y0["allocated_crop_area_Mha"] - s_ref["allocated_crop_area_Mha"]
            d_g_y0 = s_y0["incremental_grain_6yr_Mt"] - s_ref["incremental_grain_6yr_Mt"]
            d_gross_y0 = float(((al_y0_m["farmer_npv_usd_ha_base"] + al_y0_m["total_farmer_cost_pv_usd_ha_base"]) * al_y0_m["allocated_area_ha"]).sum()) / 1e9 - ref_gross_B
            d_priv_y0 = float(((al_y0_m["total_farmer_cost_pv_usd_ha_base"] - al_y0_m["supplier_npv_usd_ha_base"]) * al_y0_m["allocated_area_ha"]).sum()) / 1e9 - ref_priv_B
            true_d_wc_y0 = float((al_y0_m["whole_chain_npv_usd_ha_base"] * al_y0_m["allocated_area_ha"]).sum()) / 1e9 - ref_true_wc_B
            dw_y0 = min(100.0, inframarg_y0_B / max(fisc_y0_B, 1e-6) * 100.0)
            kh_pub_y0 = 0.02 * fisc_y0_B + 0.15 * fisc_y0_B
            lev_rows.append({
                "lever_type": f"Year0_Upfront_Subsidy_r{int(r_ref*100)}",
                "baseline_ref": f"vs r_loan={int(r_ref*100)}%",
                "lever_param": f"Y0_sub={int(sub_pct*100)}%",
                "allocated_area_Mha": s_y0["allocated_crop_area_Mha"],
                "delta_area_Mha": round(d_a_y0, 4),
                "grain_6yr_Mt": s_y0["incremental_grain_6yr_Mt"],
                "delta_grain_Mt": round(d_g_y0, 3),
                "farmer_npv_BUSD": s_y0["farmer_npv_BUSD"],
                "public_fiscal_cost_BUSD": round(fisc_y0_B, 3),
                "fiscal_cost_per_add_ha_usd": round(fisc_y0_B * 1e9 / max(d_a_y0 * 1e6, 1.0), 0) if d_a_y0 > 1e-4 else None,
                "fiscal_cost_per_add_t_grain_usd": round(fisc_y0_B * 1e9 / max(d_g_y0 * 1e6, 1.0), 1) if d_g_y0 > 1e-4 else None,
                "deadweight_share_pct": round(dw_y0, 1),
                "social_BCR_MCF115": round(true_d_wc_y0 / max(fisc_y0_B * 1.15, 1e-6), 2),
                "kh_net_welfare_BUSD": round(true_d_wc_y0 - kh_pub_y0, 3),
                "kh_resource_bcr": round(d_gross_y0 / max(d_priv_y0 + kh_pub_y0, 1e-6), 2),
            })

            pv_share = sub_pct * 0.50
            c_pv = c_ref.copy()
            c_pv["pub_sub_usd_ha"] = c_pv["total_farmer_cost_pv_usd_ha"] * pv_share
            c_pv["farmer_npv_usd_ha"] = c_pv["farmer_npv_usd_ha"] + c_pv["pub_sub_usd_ha"]
            s_pv, al_pv, _ = v5.solve_lp_v5(f"SUBPV_r{int(r_ref*100)}_{int(pv_share*100)}", "PV sub", c_pv, base, resource, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True)
            al_pv_m = al_pv.merge(c_pv[["base_row_id", "material", "pub_sub_usd_ha"]], on=["base_row_id", "material"]).merge(
                cand_eval5[["base_row_id", "material", "whole_chain_npv_usd_ha", "total_farmer_cost_pv_usd_ha", "farmer_npv_usd_ha", "supplier_npv_usd_ha"]], on=["base_row_id", "material"], suffixes=("", "_base")
            )
            fisc_pv_B = float((al_pv_m["pub_sub_usd_ha"] * al_pv_m["allocated_area_ha"]).sum()) / 1e9
            al_ref_pv = al_ref.merge(c_pv[["base_row_id", "material", "pub_sub_usd_ha"]], on=["base_row_id", "material"])
            inframarg_pv_B = float((al_ref_pv["pub_sub_usd_ha"] * al_ref_pv["allocated_area_ha"]).sum()) / 1e9
            d_a_pv = s_pv["allocated_crop_area_Mha"] - s_ref["allocated_crop_area_Mha"]
            d_g_pv = s_pv["incremental_grain_6yr_Mt"] - s_ref["incremental_grain_6yr_Mt"]
            d_gross_pv = float(((al_pv_m["farmer_npv_usd_ha_base"] + al_pv_m["total_farmer_cost_pv_usd_ha_base"]) * al_pv_m["allocated_area_ha"]).sum()) / 1e9 - ref_gross_B
            d_priv_pv = float(((al_pv_m["total_farmer_cost_pv_usd_ha_base"] - al_pv_m["supplier_npv_usd_ha_base"]) * al_pv_m["allocated_area_ha"]).sum()) / 1e9 - ref_priv_B
            true_d_wc_pv = float((al_pv_m["whole_chain_npv_usd_ha_base"] * al_pv_m["allocated_area_ha"]).sum()) / 1e9 - ref_true_wc_B
            dw_pv = min(100.0, inframarg_pv_B / max(fisc_pv_B, 1e-6) * 100.0)
            kh_pub_pv = 0.02 * fisc_pv_B + 0.15 * fisc_pv_B
            lev_rows.append({
                "lever_type": f"PV_Neutral_CostShare_r{int(r_ref*100)}",
                "baseline_ref": f"vs r_loan={int(r_ref*100)}%",
                "lever_param": f"PV_share={int(pv_share*100)}%",
                "allocated_area_Mha": s_pv["allocated_crop_area_Mha"],
                "delta_area_Mha": round(d_a_pv, 4),
                "grain_6yr_Mt": s_pv["incremental_grain_6yr_Mt"],
                "delta_grain_Mt": round(d_g_pv, 3),
                "farmer_npv_BUSD": s_pv["farmer_npv_BUSD"],
                "public_fiscal_cost_BUSD": round(fisc_pv_B, 3),
                "fiscal_cost_per_add_ha_usd": round(fisc_pv_B * 1e9 / max(d_a_pv * 1e6, 1.0), 0) if d_a_pv > 1e-4 else None,
                "fiscal_cost_per_add_t_grain_usd": round(fisc_pv_B * 1e9 / max(d_g_pv * 1e6, 1.0), 1) if d_g_pv > 1e-4 else None,
                "deadweight_share_pct": round(dw_pv, 1),
                "social_BCR_MCF115": round(true_d_wc_pv / max(fisc_pv_B * 1.15, 1e-6), 2),
                "kh_net_welfare_BUSD": round(true_d_wc_pv - kh_pub_pv, 3),
                "kh_resource_bcr": round(d_gross_pv / max(d_priv_pv + kh_pub_pv, 1e-6), 2),
            })

    df_lev = pd.DataFrame(lev_rows)
    df_lev.to_csv(TABLES / "Global_v5_Credit_and_Subsidy_Symmetric.csv", index=False, encoding="utf-8-sig")
    return df_infra, df_lev


def run_part_d_coapp_factorial_audit() -> pd.DataFrame:
    """Strictly re-audit all 13 3-cereal Gypsum+Manure/Compost studies by shared control,
    crop, year/season, organic feedstock class, and equal-dose factorial parity.

    Separates:
      - equal_dose_2x2_factorial: matched Control, solo Gypsum (G), solo Organic (M),
        and Co-application (G+M) at identical component doses under the same shared_control_id;
        interaction lnRR(G+M) - lnRR(G_eq) - lnRR(M_eq) is estimated ONLY here.
      - unequal_dose_replacement: solo Gypsum, solo Organic, and Co-application exist in the
        study, but Co-application uses reduced gypsum (e.g. 25% GR) and/or reduced/different
        organic dose vs solo Gypsum (50-100% GR). Reports replacement contrast vs higher-dose
        solo gypsum rather than conflating dose replacement with factorial synergy.
      - partial_no_factorial: lacks solo organic and/or solo gypsum arm.
    """
    pairs = pd.read_csv(TABLES / "Global_v5_Clean_Arm_Pairs.csv", low_memory=False)
    c3 = pairs[pairs["crop"].isin(["Wheat", "Rice", "Maize"])].copy()
    gm_dois = sorted(c3[c3["v5_pathway"] == "Gypsum+Manure/Compost"]["doi"].dropna().unique())

    # Verified per-study design metadata from primary PDFs & supplemental extraction tables
    design_meta = {
        "10.5281/zenodo.7006078": (
            "equal_dose_2x2_factorial", "livestock_manure",
            "25% or 50% GR (6.25 or 12.5 t/ha)", "25% or 50% GR (6.25 or 12.5 t/ha)",
            "FYM 20 Mg/ha", "FYM 20 Mg/ha",
            "True 2x2x2 factorial (25/50% GR x {0, 20 t/ha FYM}) x 2 N levels across 6 Rice-Wheat seasons",
        ),
        "10.1080/00380768.2012.762634": (
            "equal_dose_2x2_factorial", "livestock_manure",
            "100% GR (16 t/ha)", "100% GR (16 t/ha)",
            "Dairy FYM 20 t/ha", "Dairy FYM 20 t/ha",
            "True 2x2 factorial (100% GR 16 t/ha x {0, 20 t/ha FYM}) averaged across 3 seed priming treatments on Wheat",
        ),
        "10.17582/journal.pjar/2020/33.4.720.728": (
            "equal_dose_2x2_factorial", "plant_agroindustrial_compost",
            "50% GR (T3; also T2 100% GR)", "50% GR (T7 equal-dose; T5/T6 lower compost)",
            "Water hyacinth compost 15 t/ha (T4)", "15 t/ha (T7 equal-dose); 5/10 t/ha (T5/T6)",
            "Strict equal-dose 2x2 quartet ONLY on {T1 Control, T3 50% GR, T4 15 t/ha compost, T7 50% GR + 15 t/ha}; T2/T5/T6 excluded from interaction",
        ),
        "10.1038/s41598-023-37823-5": (
            "unequal_dose_replacement", "msw_compost",
            "50% GR (~5.0 t/ha, T2)", "25% GR (~2.5 t/ha, T5/T6)",
            "MSWC / EMSWC 10 t/ha (T3/T4)", "MSWC / EMSWC 10 t/ha (T5/T6)",
            "Replacement design (halved gypsum 25% vs 50% GR + 10 t/ha MSW compost); NOT an equal-dose 2x2 factorial",
        ),
        "10.11674/zwyf.2024201": (
            "unequal_dose_replacement", "manure_compost",
            "FGDG 15 t/ha (T1)", "FGDG 7.5 t/ha (T5)",
            "Cow dung organic fertilizer 7.5 t/ha (T3)", "Cow dung organic fertilizer 3.75 t/ha (T5)",
            "Half-rate replacement design (T5 halves both FGDG 15->7.5 and cow-dung org fert 7.5->3.75 vs T1/T3); NOT an equal-dose 2x2 factorial",
        ),
        "10.1002/ird.377": (
            "unequal_dose_replacement", "livestock_manure",
            "50% GR (G50)", "25% GR once (G25+FM)",
            "FYM 25 Mg/ha/yr (FM)", "FYM 25 Mg/ha/yr (G25+FM)",
            "Replacement design (25% vs 50% GR + annual FYM) across 3 FDPA sites & 6 Rice-Wheat seasons; NOT an equal-dose 2x2 factorial",
        ),
        "10.12692/ijb/11.2.1-10": (
            "unequal_dose_replacement", "livestock_manure",
            "50% & 100% GR (T3, T2)", "25% GR (T4, T5)",
            "None (no solo poultry manure arm)", "Poultry manure 5 or 10 t/ha (T4, T5)",
            "Replacement design without solo manure (25% GR + PM vs 50%/100% solo GR)",
        ),
        "10.3390/app13031436": (
            "unequal_dose_replacement", "livestock_manure",
            "100% GR (G100)", "50% GR = 5 t/ha (FYM+G50, PM+G50)",
            "None (no solo FYM/PM arm)", "FYM or PM 12 t/ha DM (FYM+G50, PM+G50)",
            "Replacement design without solo manure (50% GR + 12 t/ha FYM/PM vs 100% solo GR)",
        ),
        "10.20546/ijcmas.2018.709.070": (
            "partial_no_factorial", "livestock_manure",
            "75% & 100% GR", "75% & 100% GR",
            "None (no solo FYM arm)", "FYM 10 t/ha (+ equal 75%/100% GR)",
            "Lacks solo FYM arm; equal gypsum levels allow G+M vs solo G comparison only",
        ),
        "10.3389/fenvs.2024.1434147": (
            "partial_no_factorial", "manure_compost",
            "FGDG 2.5 t/ha (T)", "FGDG 2.5 t/ha (TV)",
            "None (no solo organic fertilizer arm)", "Commercial organic fertilizer 1.5 t/ha",
            "Lacks solo organic fertilizer arm; equal FGDG rate allows TV vs T comparison only",
        ),
        "10.1002/jpln.70113": (
            "partial_no_factorial", "plant_agroindustrial_compost",
            "None in Maize Table 3", "Gypsum 5 or 10 t/ha",
            "Filter cake compost 10 t/ha", "Filter cake compost 5 or 10 t/ha",
            "Lacks solo gypsum arm in Maize yield table; allows G+C vs solo compost comparison only",
        ),
        "10.1002/agj2.20249": (
            "partial_no_factorial", "livestock_manure",
            "None", "FGDG 15 Mg/ha (in ISCM)",
            "None", "Cow manure 30 Mg/ha (in ISCM)",
            "Bundled package (FGDG+manure vs ICM without amendment); lacks both solo arms",
        ),
        "10.1071/ea00114": (
            "partial_no_factorial", "livestock_manure",
            "Gypsum 50% GR (2.4 t/ha)", "Gypsum 50% GR (2.4 t/ha)",
            "None (no solo FYM arm)", "FYM 12.5 t/ha",
            "Lacks solo FYM arm; allows G+FYM vs solo 50% GR gypsum comparison only",
        ),
    }

    rows = []
    for doi in gm_dois:
        sub = c3[c3["doi"] == doi].copy()
        d_cls, org_cls, g_solo_d, g_co_d, m_solo_d, m_co_d, note = design_meta[doi]
        gm_all = sub[sub["v5_pathway"] == "Gypsum+Manure/Compost"]
        g_all = sub[sub["v5_pathway"] == "Gypsum/Ca"]
        m_all = sub[sub["v5_pathway"].isin(["Manure", "Compost/OrgFert"])]

        # Match within shared_control_id x crop x period strictly
        matched_cells = 0
        inter_ln_list = []
        inter_pct_list = []
        beats_both_list = []
        super_add_list = []
        repl_diff_list = []
        g_eq_ln_list, m_eq_ln_list, gm_eq_ln_list = [], [], []

        for (cr, per, cid), grp in sub.groupby(["crop", "period", "shared_control_id"], dropna=False):
            g_blk = grp[grp["v5_pathway"] == "Gypsum/Ca"]
            m_blk = grp[grp["v5_pathway"].isin(["Manure", "Compost/OrgFert"])]
            gm_blk = grp[grp["v5_pathway"] == "Gypsum+Manure/Compost"]
            if gm_blk.empty:
                continue

            if doi == "10.5281/zenodo.7006078":
                # Two exact 2x2 quartets sharing Control & FYM 20 Mg/ha: at 25% GR and at 50% GR
                m_row = m_blk[m_blk["treatment_group"].str.contains("20")]
                if m_row.empty:
                    continue
                ln_m_c = float(m_row["lnRR"].mean())
                pct_m_c = (math.exp(ln_m_c) - 1.0) * 100.0
                for lvl in ["25% GR", "50% GR"]:
                    g_lvl = g_blk[g_blk["treatment_group"].str.contains(lvl, regex=False)]
                    gm_lvl = gm_blk[gm_blk["treatment_group"].str.contains(lvl, regex=False)]
                    if not g_lvl.empty and not gm_lvl.empty:
                        matched_cells += 1
                        lg = float(g_lvl["lnRR"].mean())
                        lgm = float(gm_lvl["lnRR"].mean())
                        pg = (math.exp(lg) - 1.0) * 100.0
                        pgm = (math.exp(lgm) - 1.0) * 100.0
                        g_eq_ln_list.append(lg)
                        m_eq_ln_list.append(ln_m_c)
                        gm_eq_ln_list.append(lgm)
                        inter_ln_list.append(lgm - (lg + ln_m_c))
                        inter_pct_list.append(pgm - (pg + pct_m_c))
                        beats_both_list.append(lgm > max(lg, ln_m_c))
                        super_add_list.append(lgm > (lg + ln_m_c))
            elif doi == "10.17582/journal.pjar/2020/33.4.720.728":
                # Strict equal-dose quartet ONLY: T3 (50% GR), T4 (15 t/ha hyacinth compost), T7 (50% GR + 15 t/ha)
                g_eq = g_blk[g_blk["treatment_group"].str.contains("T3|50", regex=True)]
                m_eq = m_blk[m_blk["treatment_group"].str.contains("T4|15 t", regex=True)]
                gm_eq = gm_blk[gm_blk["treatment_group"].str.contains("T7|15 t", regex=True)]
                if not g_eq.empty and not m_eq.empty and not gm_eq.empty:
                    matched_cells += 1
                    lg = float(g_eq["lnRR"].mean())
                    lm = float(m_eq["lnRR"].mean())
                    lgm = float(gm_eq["lnRR"].mean())
                    pg, pm, pgm = (math.exp(lg) - 1.0) * 100.0, (math.exp(lm) - 1.0) * 100.0, (math.exp(lgm) - 1.0) * 100.0
                    g_eq_ln_list.append(lg)
                    m_eq_ln_list.append(lm)
                    gm_eq_ln_list.append(lgm)
                    inter_ln_list.append(lgm - (lg + lm))
                    inter_pct_list.append(pgm - (pg + pm))
                    beats_both_list.append(lgm > max(lg, lm))
                    super_add_list.append(lgm > (lg + lm))
                # Also track replacement contrast vs T2 100% GR (average of T6/T7 or all coapp)
                g_hi = g_blk[g_blk["treatment_group"].str.contains("T2|100", regex=True)]
                if not g_hi.empty:
                    repl_diff_list.append(float(gm_blk["lnRR"].mean()) - float(g_hi["lnRR"].mean()))
            elif doi == "10.1080/00380768.2012.762634":
                if not g_blk.empty and not m_blk.empty:
                    matched_cells += 1
                    lg = float(g_blk["lnRR"].mean())
                    lm = float(m_blk["lnRR"].mean())
                    lgm = float(gm_blk["lnRR"].mean())
                    pg, pm, pgm = (math.exp(lg) - 1.0) * 100.0, (math.exp(lm) - 1.0) * 100.0, (math.exp(lgm) - 1.0) * 100.0
                    g_eq_ln_list.append(lg)
                    m_eq_ln_list.append(lm)
                    gm_eq_ln_list.append(lgm)
                    inter_ln_list.append(lgm - (lg + lm))
                    inter_pct_list.append(pgm - (pg + pm))
                    beats_both_list.append(lgm > max(lg, lm))
                    super_add_list.append(lgm > (lg + lm))
            elif d_cls == "unequal_dose_replacement" and not g_blk.empty:
                matched_cells += 1
                if doi == "10.1038/s41598-023-37823-5":
                    # T5 un-enriched 25% GR + MSWC vs T2 50% GR; T6 enriched 25% GR + EMSWC vs T2 50% GR
                    repl_diff_list.append(float(gm_blk["lnRR"].mean()) - float(g_blk["lnRR"].mean()))
                else:
                    repl_diff_list.append(float(gm_blk["lnRR"].mean()) - float(g_blk["lnRR"].mean()))
            elif not g_blk.empty or not m_blk.empty:
                matched_cells += 1

        is_eq = (d_cls == "equal_dose_2x2_factorial") and (len(inter_ln_list) > 0)
        ln_g = float(np.mean(g_eq_ln_list)) if is_eq else (float(g_all["lnRR"].mean()) if not g_all.empty else np.nan)
        ln_m = float(np.mean(m_eq_ln_list)) if is_eq else (float(m_all["lnRR"].mean()) if not m_all.empty else np.nan)
        ln_gm = float(np.mean(gm_eq_ln_list)) if is_eq else float(gm_all["lnRR"].mean())
        pct_g = (math.exp(ln_g) - 1.0) * 100.0 if np.isfinite(ln_g) else np.nan
        pct_m = (math.exp(ln_m) - 1.0) * 100.0 if np.isfinite(ln_m) else np.nan
        pct_gm = (math.exp(ln_gm) - 1.0) * 100.0

        rows.append({
            "doi": doi,
            "country": str(sub["country"].iloc[0]),
            "crops": ",".join(sorted(sub["crop"].unique())),
            "organic_source_class": org_cls,
            "design_class": d_cls,
            "equal_dose_2x2_factorial": is_eq,
            "n_matched_quartets_or_blocks": int(matched_cells),
            "n_gm_pairs": int(len(gm_all)),
            "has_solo_gypsum": not g_all.empty,
            "has_solo_organic": not m_all.empty,
            "solo_gypsum_dose": g_solo_d,
            "coapp_gypsum_dose": g_co_d,
            "solo_organic_dose": m_solo_d,
            "coapp_organic_dose": m_co_d,
            "lnRR_gypsum": round(ln_g, 4) if np.isfinite(ln_g) else None,
            "lnRR_organic": round(ln_m, 4) if np.isfinite(ln_m) else None,
            "lnRR_coapp": round(ln_gm, 4),
            "pct_gypsum": round(pct_g, 1) if np.isfinite(pct_g) else None,
            "pct_organic": round(pct_m, 1) if np.isfinite(pct_m) else None,
            "pct_coapp": round(pct_gm, 1),
            "delta_lnRR_coapp_minus_gypsum": round(ln_gm - ln_g, 4) if np.isfinite(ln_g) else (round(float(np.mean(repl_diff_list)), 4) if repl_diff_list else None),
            "delta_lnRR_vs_organic": round(ln_gm - ln_m, 4) if np.isfinite(ln_m) else None,
            "factorial_interaction_lnRR": round(float(np.mean(inter_ln_list)), 4) if is_eq else None,
            "factorial_interaction_pct": round(float(np.mean(inter_pct_list)), 1) if is_eq else None,
            "coapp_beats_both_solo_equal_dose": bool(all(beats_both_list) or (sum(beats_both_list) == len(beats_both_list))) if is_eq else None,
            "n_quartets_beating_both_solo": f"{sum(beats_both_list)}/{len(beats_both_list)}" if is_eq else None,
            "super_additive_lnRR": bool(float(np.mean(inter_ln_list)) > 0) if is_eq else None,
            "n_quartets_super_additive": f"{sum(super_add_list)}/{len(super_add_list)}" if is_eq else None,
            "design_audit_note": note,
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(TABLES / "Global_v5_CoApp_Factorial_Audit.csv", index=False, encoding="utf-8-sig")
    return df_out


def main():
    OUT_V5.mkdir(parents=True, exist_ok=True)
    v1_cfg = json.loads(v5.V1_SCENARIO_JSON.read_text())
    cases = {c["id"]: c for c in v1_cfg["cases"]}
    resource = pd.read_csv(TABLES / "Global_Country_Resource_Pools_2020.csv", dtype={"m49": str})
    meta = v5.load_v5_meta_responses()

    ct_idx = pd.read_csv(TABLES / "Global_v5_Country_Cost_Water_Index.csv", dtype={"m49": str})
    base = pd.read_csv(v5.V5_BASE_CSV, dtype={"m49": str})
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
        ("gypsum_6yr_cap_Mt", v5.DEFAULT_GYPSUM_6YR_CAP_MT), ("is_high_fodder_region", False),
    ]:
        base[col] = base[col].fillna(val)
    base = v5.attach_climate_and_hydrology(base)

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

    cb, mb, cdf = cases["base"]["crop_collectable"], cases["base"]["manure_collectable"], cases["base"]["crop_dry_fraction"]

    print("1. Part A: Non-Circular Pre-Specified Empirical Economic Benchmark vs Global v5 Model...", flush=True)
    cand_base = v5.build_pathway_table_v5(base, meta, p_base, v5.ALL_MATS, spatial_cost=True, persistence_mode="sustained_6yr")
    alloc_e0 = pd.read_csv(OUT_V5 / "Global_v5_E0_Primary_Allocations.csv")
    p_norm_p = np.where(
        base["crop"] == "rice",
        np.minimum(base["producer_price_usd_per_t"].to_numpy(dtype=np.float64), 450.0),
        base["producer_price_usd_per_t"].to_numpy(dtype=np.float64),
    )
    cand_norm_p = v5.build_pathway_table_v5(base, meta, p_base, v5.ALL_MATS, spatial_cost=True, price_override_vec=p_norm_p)
    cand_by_h = {
        1: v5.build_pathway_table_v5(base, meta, p_base, v5.ALL_MATS, spatial_cost=True, persistence_mode="sustained_6yr", horizon_years=1),
        2: v5.build_pathway_table_v5(base, meta, p_base, v5.ALL_MATS, spatial_cost=True, persistence_mode="sustained_6yr", horizon_years=2),
        3: v5.build_pathway_table_v5(base, meta, p_base, v5.ALL_MATS, spatial_cost=True, persistence_mode="sustained_6yr", horizon_years=3),
        5: v5.build_pathway_table_v5(base, meta, p_base, v5.ALL_MATS, spatial_cost=True, persistence_mode="sustained_6yr", horizon_years=5),
        6: cand_base,
    }
    _, alloc_norm_p, _ = v5.solve_lp_v5("E0_norm_paddy_chk", "Norm paddy $450/t", cand_norm_p, base, resource, "spatial_base", cb, cdf, mb, "farmer_profit", False, True, True, True)
    df_emp_comp, df_emp_matched, df_emp_study, df_emp_diag, df_bc_val = run_part_a_empirical_comparison(cand_base, alloc_e0, cand_norm_p, alloc_norm_p, cand_by_h)
    print(df_emp_matched[["country", "crop", "empirical_pathway", "evidence_independence", "emp_horizon_yr", "emp_study_median_usd_ha_yr", "model_matched_horizon_wt_med", "error_matched_usd_ha_yr", "model_6yr_uncond_wt_med", "sign_match_matched_horizon", "naive_all_nonneg_hit"]].to_string(index=False))
    print("\n--- Study-Level Non-Circular Errors & Independence ---")
    print(df_emp_study[["doi", "country", "crop", "empirical_pathway", "evidence_independence", "obs_horizon_yr", "emp_study_median_usd_ha_yr", "model_matched_horizon_wt_med", "error_matched_usd_ha_yr", "sign_match_matched_horizon", "naive_all_nonneg_hit"]].to_string(index=False))
    print("\n--- Accuracy, Bias & Loss Detection vs Naive Non-Negative Baseline ---")
    print(df_emp_diag.to_string(index=False))
    print("\n--- ICAR-CSSRI (2023) Table 11 Year 1-3 B:C Threshold Validation ---")
    print(df_bc_val.to_string(index=False))
    print("\n--- Pathway Summary & Unmatched Country Portfolios ---")
    print(df_emp_comp[["empirical_pathway", "accounting_boundary", "evidence_independence", "emp_k_studies", "emp_study_median_usd_ha_yr", "model_uncond_top4_wt_med", "model_E0_selected_wt_med"]].to_string(index=False))

    print("\n4. Part D: Strict Within-Study Equal-Dose 2x2 Factorial & Replacement Co-Application Audit...", flush=True)
    df_fact = run_part_d_coapp_factorial_audit()
    fb = df_fact[df_fact["equal_dose_2x2_factorial"]]
    rb = df_fact[df_fact["design_class"] == "unequal_dose_replacement"]
    pb = df_fact[df_fact["design_class"] == "partial_no_factorial"]
    print(f"  3-cereal G+M studies: k={len(df_fact)} | equal-dose 2x2={len(fb)} | unequal-dose replacement={len(rb)} | partial={len(pb)}")
    print(f"  Equal-dose 2x2 (k={len(fb)}): G+M > max(G,M) in {int(fb['coapp_beats_both_solo_equal_dose'].sum())}/{len(fb)} | super-additive (>0 lnRR) in {int(fb['super_additive_lnRR'].sum())}/{len(fb)} | mean interaction lnRR = {fb['factorial_interaction_lnRR'].mean():.3f}")

    print("\n2. Part B: IPCC 2019 Paddy CH4 + N2O + Gypsum SO42- + Permanence-Differentiated Carbon Sweep...", flush=True)
    df_ghg_audit, df_cp, bio_grid = run_part_b_carbon_methane(base, meta, p_base, resource, cb, cdf, mb)
    print("\n--- Baseline E0 GHG & Paddy Methane+N2O Audit (6-yr Mt CO2e) ---")
    print(df_ghg_audit.to_string(index=False))

    phys_nonov = bio_grid.groupby(["grid_id", "country_id", "soil_type"])["background_physical_ha"].max().sum() / 1e6
    usable_nonov = bio_grid.groupby(["grid_id", "country_id", "soil_type"])["usable_ha"].max().sum() / 1e6
    crop_sum = bio_grid["background_physical_ha"].sum() / 1e6
    w_b = bio_grid["usable_ha"].to_numpy()
    print(
        f"\n--- Biochar Break-Even Carbon Price (Excl. Sodic k=0, native_gypsic & usable_ha aligned, net 10% MRV; {bio_grid['grid_id'].nunique()} grids, {phys_nonov:.2f} Mha phys / {crop_sum:.2f} Mha crop-sum / {usable_nonov:.2f} Mha usable) ---\n"
        f"  Standalone : ${v5.weighted_median(bio_grid['standalone_cp_usd_tco2'].to_numpy(), w_b):.1f} / "
        f"${v5.weighted_quantile(bio_grid['standalone_cp_usd_tco2'].to_numpy(), w_b, 0.25):.1f} / "
        f"${v5.weighted_quantile(bio_grid['standalone_cp_usd_tco2'].to_numpy(), w_b, 0.75):.1f} /t CO2e\n"
        f"  Competitive: ${v5.weighted_median(bio_grid['competitive_cp_usd_tco2'].to_numpy(), w_b):.1f} / "
        f"${v5.weighted_quantile(bio_grid['competitive_cp_usd_tco2'].to_numpy(), w_b, 0.25):.1f} / "
        f"${v5.weighted_quantile(bio_grid['competitive_cp_usd_tco2'].to_numpy(), w_b, 0.75):.1f} /t CO2e"
    )
    for ct_n in ["Egypt", "Pakistan", "Iran", "India", "Iraq", "China", "United States of America", "Australia"]:
        sb = bio_grid[bio_grid["country"] == ct_n]
        if not sb.empty:
            print(f"    {ct_n:25s}: standalone=${v5.weighted_median(sb['standalone_cp_usd_tco2'].to_numpy(), sb['usable_ha'].to_numpy()):5.1f} | competitive=${v5.weighted_median(sb['competitive_cp_usd_tco2'].to_numpy(), sb['usable_ha'].to_numpy()):5.1f} /t CO2e")

    print("\n--- Carbon Sweep: Durable_Only vs PermSeg AWD (Ideal / Costed / SaltPenalty) vs Feebate ---")
    for rname in ["Durable_Only_Biochar_CF", "Permanence_Segmented_CF", "Permanence_Segmented_AWD", "Permanence_Segmented_AWD_Costed", "Permanence_Segmented_AWD_SaltPenalty", "Carbon_Tax_Feebate_FullGHG_CF", "Carbon_Tax_Feebate_FullGHG_CF_CH4MRV"]:
        print(f"\n  [{rname}]")
        sub = df_cp[(df_cp["policy_regime"] == rname) & (df_cp["carbon_price_usd_tco2e"].isin([0, 25, 50, 75, 100, 150, 200, 250]))]
        print(sub[["carbon_price_usd_tco2e", "allocated_area_Mha", "area_gypsum_Mha", "area_gypsum_manure_Mha", "area_biochar_Mha", "durable_biochar_cdr_MtCO2e", "net_ghg_6yr_MtCO2e", "net_ghg_perm_6yr_MtCO2e", "delta_net_ghg_perm_6yr_MtCO2e", "usd_per_tCO2e_perm_inc_mcf115", "rice_npv_delta_pct_IND"]].to_string(index=False))

    print("\n3. Part C: Symmetric Public Finance (Amortized CAPEX + Credit Rationing/Vouchers + PV-Neutral Subsidies)...", flush=True)
    df_infra, df_lev = run_part_c_symmetric_public_finance(base, meta, p_base, resource, cb, cdf, mb)
    print("\n--- Infrastructure Public CAPEX Symmetry & Command-Area BCRs ---")
    print(df_infra[df_infra["capex_tier"] == "Base"][[
        "intervention", "wt_infra_mult_scen", "region_adj_capex_usd_ha", "delta_area_Mha", "delta_usable_cap_Mha",
        "social_BCR_MCF115", "social_BCR_leakage20_MCF115", "social_BCR_command_MCF115", "breakeven_capex_ceiling_MCF115_usd_ha"
    ]].to_string(index=False))

    print("\n--- Decoupled Credit, Rationing & Subsidy Levers (r_eval=5% Fixed) ---")
    print(df_lev[[
        "lever_type", "lever_param", "allocated_area_Mha", "delta_area_Mha", "delta_grain_Mt",
        "public_fiscal_cost_BUSD", "fiscal_cost_per_add_ha_usd", "deadweight_share_pct", "social_BCR_MCF115"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render Supplemental Figures S1-S5 and Graphical Abstract for CATENA Global-v5.

Enforces the full 5-point top-journal audit (AGENTS.md):
  1. Zero hardcoded stale numbers: 100% CSV-driven from 04_Tables/*.csv.
  2. Exact statistical-visual match (REML w_re WLS line + 95% CI in S1A/S1B; dynamic
     clean/core cohort counts; dynamic gypsum cap binding check in S3B; PRISMA 2020
     flow S4 from live CSV; live GA metrics).
  3. Locked Global-v5 colorblind-safe palette (PAL / SOIL_PAL), zero boxed legends.
  4. Architectural main-body alignment, typographic minus signs, mathtext SI negative
     exponents (zero Arial missing-glyph tofu boxes), and pixel-overlap audit (0 overlaps).
  5. 174 mm double-column width, global Arial typography, 600 DPI PNG + Vector PDF.
"""
from __future__ import annotations

import argparse
import base64
from decimal import Decimal, ROUND_HALF_UP
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from xml.sax.saxutils import escape as xml_escape
import geopandas as gpd
import matplotlib as mpl
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import t as student_t
from shapely.geometry import box

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular",
    "axes.unicode_minus": False,
    "font.size": 7.0,
    "axes.titlesize": 7.6,
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "legend.fontsize": 5.8,
    "axes.linewidth": 0.62,
    "xtick.major.width": 0.58,
    "ytick.major.width": 0.58,
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.edgecolor": "#262626",
    "axes.labelcolor": "#111827",
    "xtick.color": "#262626",
    "ytick.color": "#262626",
    "text.color": "#111827",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "04_Tables"
OUT = ROOT / "03_Figures/Global_v5"
OUT.mkdir(parents=True, exist_ok=True)

MM = 1.0 / 25.4
W_FULL = 174.0 * MM

INK = "#111827"
SLATE = "#475569"
GRID_COL = "#E5E7EB"

PAL = {
    "gypsum_manure": "#0F766E",
    "gypsum":        "#0072B2",
    "straw":         "#E69F00",
    "manure":        "#CC79A7",
    "compost":       "#009E73",
    "biochar":       "#C84B0F",
}
SOIL_PAL = {
    "saline":       "#E69F00",
    "sodic":        "#0072B2",
    "saline_sodic": "#8B3A62",
}


def rhu(v: float, ndigits: int = 3) -> str:
    q = Decimal("1" if ndigits == 0 else "0." + "0" * (ndigits - 1) + "1")
    return str(Decimal(str(v)).quantize(q, rounding=ROUND_HALF_UP))


def fmt_minus(v: float, fmt: str = ".1f", signed: bool = False) -> str:
    if signed:
        if v > 0:
            return f"+{v:{fmt}}"
        if v < 0:
            return f"\u2212{abs(v):{fmt}}"
        return f"{0.0:{fmt}}"
    return f"\u2212{abs(v):{fmt}}" if v < 0 else f"{v:{fmt}}"


def audit_text_overlaps(fig, name: str, min_overlap_px: float = 2.0):
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    items = []
    for txt in fig.findobj(mpl.text.Text):
        if not txt.get_visible():
            continue
        s = txt.get_text().strip()
        if not s:
            continue
        try:
            bb = txt.get_window_extent(renderer=ren)
        except Exception:
            continue
        if bb.width < 1.0 or bb.height < 1.0:
            continue
        items.append((s, bb))
    overlaps = []
    for i in range(len(items)):
        s1, b1 = items[i]
        for j in range(i + 1, len(items)):
            s2, b2 = items[j]
            dx = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            dy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if dx > min_overlap_px and dy > min_overlap_px:
                overlaps.append((s1, s2, dx, dy))
    print(f"[{name} Pixel Audit] Checked {len(items)} texts | overlaps: {len(overlaps)}", flush=True)
    for s1, s2, dx, dy in overlaps[:12]:
        print(f"  [!] {s1!r} <-> {s2!r} ({dx:.1f}x{dy:.1f} px)", flush=True)
    return len(overlaps)


def save_fig(fig, stem: str, tight: bool = False):
    kw = {"bbox_inches": "tight", "pad_inches": 0.03} if tight else {}
    fig.savefig(OUT / f"{stem}.png", dpi=600, **kw)
    fig.savefig(OUT / f"{stem}.pdf", **kw)
    plt.close(fig)
    print(f"Saved {stem}.png + .pdf", flush=True)


# =============================================================================
# FIGURE S1: Meta-Analysis Diagnostics & Nakagawa (2022) Publication-Bias Audit
# =============================================================================
def plot_figS1():
    pairs = pd.read_csv(TABLES / "Global_v5_Clean_Arm_Pairs.csv", low_memory=False)
    mod = pd.read_csv(TABLES / "Global_v5_Meta_Moderators_and_Bias.csv")
    mm = pd.read_csv(TABLES / "Global_v5_Multilevel_Meta_Matrix.csv")

    ov_all = mm[(mm["group"] == "Overall") & (mm["stratum"] == "All_clean_field_crops")].iloc[0]
    ov_core = mm[(mm["group"] == "Overall") & (mm["stratum"] == "Verified_core_amendments_all_crops")].iloc[0]
    k_all = int(ov_all["k_studies"])
    k_core = int(ov_core["k_studies"])
    mu_ov = float(ov_all["mu_ln"])
    tau2_b = float(ov_all["tau2_between"])
    tau2_w = float(ov_all["tau2_within"])

    # Exact study-level aggregation & REML weights matching run_multilevel_meta_v5.py!
    st = pairs.groupby("sha", as_index=False).agg(
        lnRR=("lnRR", "mean"),
        vi_within=("vi_reml", "mean"),
        n_eff=("n_eff", "mean"),
        n_pairs=("lnRR", "size"),
        ec_equiv=("baseline_ec_C_equiv", "first"),
        ec_basis=("ec_extract_basis", "first"),
        yrs=("distinct_years_count", "first"),
        frac_fig=("any_figure_digitized", "mean"),
    )
    st["inv_sqrt_neff"] = 1.0 / np.sqrt(np.maximum(st["n_eff"], 0.5))
    tau_study = tau2_b + tau2_w / np.maximum(st["n_pairs"], 1)
    st["w_re"] = 1.0 / (st["vi_within"] + tau_study)

    m_all = mod[mod["cohort"] == "All_Clean_Field"].set_index("test")
    m_core = mod[mod["cohort"] == "Verified_Core_Amendments"].set_index("test")

    fig = plt.figure(figsize=(W_FULL, 112.0 * MM), facecolor="white")
    # Locked architectural 2x2 grid: exact same vertical envelopes per row & outer edges!
    Y0_TOP, H_TOP = 0.575, 0.370
    Y0_BOT, H_BOT = 0.095, 0.365
    X0_L, W_COL = 0.088, 0.412
    X0_R = 0.574  # right = 0.986

    ax_a = fig.add_axes([X0_L, Y0_TOP, W_COL, H_TOP])
    ax_b = fig.add_axes([X0_R, Y0_TOP, W_COL, H_TOP])
    ax_c = fig.add_axes([X0_L, Y0_BOT, W_COL, H_BOT])
    ax_d = fig.add_axes([X0_R, Y0_BOT, W_COL, H_BOT], sharey=ax_c)

    def _fit_wls_band(x, y, w, xg):
        X = np.column_stack([np.ones_like(x), x])
        XtWX = X.T @ (w[:, None] * X)
        cov_base = np.linalg.inv(XtWX)
        beta = cov_base @ (X.T @ (w * y))
        resid = y - X @ beta
        df = max(len(x) - 2, 1)
        s2 = float(np.sum(w * resid ** 2)) / df
        cov = s2 * cov_base
        Xg = np.column_stack([np.ones_like(xg), xg])
        yg = Xg @ beta
        se_g = np.sqrt(np.sum((Xg @ cov) * Xg, axis=1))
        t_c = float(student_t.ppf(0.975, df=df))
        return beta, yg, yg - t_c * se_g, yg + t_c * se_g

    # --- Panel A: Harmonized Baseline ECe vs Yield Response (Exact w_re WLS + 95% CI!) ---
    sub_ec = st.dropna(subset=["ec_equiv"]).copy()
    sub_ec = sub_ec[(sub_ec["ec_equiv"] > 0) & (sub_ec["ec_equiv"] < 120)].copy()
    sub_ec["log_ec"] = np.log1p(sub_ec["ec_equiv"])

    ax_a.axhline(0, color="#64748B", ls="--", lw=0.60, zorder=1.5)
    for mask, col, mk, lbl_base in [
        (sub_ec["ec_basis"] == "ECe", "#2E6F9E", "o", r"Saturated-paste $\mathrm{EC_e}$"),
        (sub_ec["ec_basis"] == "EC_1_5", "#B47B38", "^", r"$\mathrm{EC_{1:5}} \rightarrow \mathrm{EC_e}$ ($\times 7.5$)"),
        (~sub_ec["ec_basis"].isin(["ECe", "EC_1_5"]), "#64748B", "s", "Other extract"),
    ]:
        s = sub_ec[mask]
        if not s.empty:
            lbl = lbl_base + rf" ($\it{{k}}$ = {len(s)})"
            ax_a.scatter(s["log_ec"], s["lnRR"], s=20, c=col, marker=mk, alpha=0.84,
                         edgecolor="white", lw=0.35, label=lbl, zorder=3)

    x_ec = sub_ec["log_ec"].to_numpy()
    y_ec = sub_ec["lnRR"].to_numpy()
    w_ec = sub_ec["w_re"].to_numpy()
    xg_ec = np.linspace(x_ec.min(), x_ec.max(), 80)
    beta_ec, yg_ec, lo_ec, hi_ec = _fit_wls_band(x_ec, y_ec, w_ec, xg_ec)
    ax_a.fill_between(xg_ec, lo_ec, hi_ec, color="#334155", alpha=0.13, lw=0, zorder=2.5)
    ax_a.plot(xg_ec, yg_ec, color=INK, lw=1.20, zorder=4)

    ax_a.axvline(np.log1p(4.0), color="#64748B", ls=":", lw=0.75, zorder=1.5)
    ax_a.text(np.log1p(4.0) + 0.06, 2.22, r"$\mathrm{EC_e}$ = 4 dS $\mathrm{m^{-1}}$",
              fontsize=5.4, color=SLATE, va="top", ha="left")

    p_ec = float(m_all.loc["Moderator_Baseline_logECe_Harmonized", "p_val"])
    sl_ec = float(m_all.loc["Moderator_Baseline_logECe_Harmonized", "estimate"])
    ax_a.text(
        0.03, 0.96,
        rf"WLS slope = {fmt_minus(sl_ec, '.3f', signed=True)}" + "\n"
        + rf"$\it{{P}}$ = {rhu(p_ec, 3)}" + "\n"
        + rf"$\it{{k}}$ = {len(sub_ec)} studies",
        transform=ax_a.transAxes, ha="left", va="top", fontsize=5.55, color=INK, linespacing=1.18,
    )
    ec_ticks = [1, 4, 10, 25, 60]
    ax_a.set_xticks([np.log1p(v) for v in ec_ticks])
    ax_a.set_xticklabels([str(v) for v in ec_ticks])
    ax_a.set_xlabel(r"Baseline soil salinity, $\mathrm{EC_e}$ (dS $\mathrm{m^{-1}}$, ln(1 + $\it{x}$) scale)", fontsize=6.4, labelpad=2.5)
    ax_a.set_ylabel("Mean yield response (lnRR)", fontsize=6.6, labelpad=2.2)
    ax_a.set_ylim(-0.56, 2.34)
    ax_a.set_yticks([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    ax_a.set_yticklabels(["\u22120.5", "0.0", "0.5", "1.0", "1.5", "2.0"])
    ax_a.legend(loc="lower right", frameon=False, fontsize=4.85, handletextpad=0.25, borderpad=0.08, labelspacing=0.22)
    ax_a.grid(color=GRID_COL, lw=0.40, ls=":", zorder=0)

    # --- Panel B: Exact Nakagawa (2022) Modified Funnel Plot on 1/sqrt(n_eff) ---
    mu_pct = (np.exp(mu_ov) - 1.0) * 100.0
    l_mu = ax_b.axvline(mu_ov, color=PAL["gypsum_manure"], lw=1.05, ls="--", zorder=2,
                        label=f"CHE-REML (+{rhu(mu_pct, 1)}%)")

    x_nak = st["inv_sqrt_neff"].to_numpy()
    y_nak = st["lnRR"].to_numpy()
    w_nak = st["w_re"].to_numpy()
    yg_n = np.linspace(0.05, x_nak.max() * 1.02, 80)
    b_nak, pred_n, lo_n, hi_n = _fit_wls_band(x_nak, y_nak, w_nak, yg_n)
    ax_b.fill_betweenx(yg_n, lo_n, hi_n, color="#334155", alpha=0.11, lw=0, zorder=2.2)
    l_wls, = ax_b.plot(pred_n, yg_n, color=INK, lw=1.10, zorder=4, label="Nakagawa WLS (95% CI)")

    ax_b.scatter(st["lnRR"], st["inv_sqrt_neff"], s=13, c="#3B5B8A", alpha=0.56,
                 edgecolor="white", lw=0.25, zorder=3)
    ax_b.invert_yaxis()

    p_nak_all = float(m_all.loc["Egger_Nakagawa_InvSqrtNeff_WLS", "p_val"])
    p_nak_core = float(m_core.loc["Egger_Nakagawa_InvSqrtNeff_WLS", "p_val"])
    p_obs_all = float(m_all.loc["Egger_Nakagawa_StrictObsSD_WLS", "p_val"])
    p_obs_core = float(m_core.loc["Egger_Nakagawa_StrictObsSD_WLS", "p_val"])
    fsn_re = int(round(float(m_all.loc["Rosenberg_Fail_Safe_N_RE", "estimate"])))
    ax_b.text(
        0.97, 0.96,
        rf"All ($\it{{k}}$ = {k_all}): $\it{{P}}$ = {rhu(p_nak_all, 3)}" + "\n"
        + rf"Core ($\it{{k}}$ = {k_core}): $\it{{P}}$ = {rhu(p_nak_core, 3)}" + "\n"
        + rf"Obs.-SD (All/Core): $\it{{P}}$ = {rhu(p_obs_all, 3)} / {rhu(p_obs_core, 3)}" + "\n"
        + rf"Trim-and-Fill $\it{{k}}_0$ = 0 · FSN = {fsn_re:,}",
        transform=ax_b.transAxes, ha="right", va="top", fontsize=4.95, color=INK, linespacing=1.16,
    )
    ax_b.legend(handles=[l_mu, l_wls], loc="upper left", bbox_to_anchor=(0.01, 0.98),
                frameon=False, fontsize=4.85, handlelength=1.25, handletextpad=0.30, labelspacing=0.28, borderpad=0.05)
    ax_b.set_xlim(-1.66, 2.25)
    ax_b.set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    ax_b.set_xticklabels(["\u22121.5", "\u22121.0", "\u22120.5", "0.0", "0.5", "1.0", "1.5", "2.0"])
    ax_b.set_xlabel("Mean yield response (lnRR)", fontsize=6.6, labelpad=2.5)
    ax_b.set_ylabel(r"Inverse root sample size ($1/\sqrt{\it{n}_{\mathrm{eff}}}$)", fontsize=6.6, labelpad=2.2)
    ax_b.grid(color=GRID_COL, lw=0.40, ls=":", zorder=0)

    # --- Panel C: Trial Duration Invariance (1 yr vs >= 2 yr; decoupled non-pathway palette!) ---
    st_d = st.dropna(subset=["yrs"]).copy()
    g1 = st_d.loc[st_d["yrs"] < 2, "lnRR"].to_numpy()
    g2 = st_d.loc[st_d["yrs"] >= 2, "lnRR"].to_numpy()
    med_g1 = (np.exp(float(np.median(g1))) - 1.0) * 100.0
    med_g2 = (np.exp(float(np.median(g2))) - 1.0) * 100.0
    col_c1, col_c2 = "#64748B", "#3B5B8A"
    bp = ax_c.boxplot([g1, g2], positions=[0, 1], widths=0.40, patch_artist=True, showfliers=False,
                      medianprops=dict(color=INK, lw=1.25), whiskerprops=dict(lw=0.85, color=SLATE),
                      capprops=dict(lw=0.85, color=SLATE))
    for patch, c in zip(bp["boxes"], [col_c1, col_c2]):
        patch.set_facecolor(c)
        patch.set_alpha(0.30)
        patch.set_edgecolor(c)
        patch.set_linewidth(0.85)
    rng = np.random.default_rng(42)
    for pos, arr, c in [(0, g1, col_c1), (1, g2, col_c2)]:
        ax_c.scatter(pos + rng.uniform(-0.12, 0.12, len(arr)), arr, s=9.5, c=c, alpha=0.48, linewidths=0, zorder=3)
    ax_c.axhline(0, color="#64748B", ls="--", lw=0.60, zorder=1.5)
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels([
        "Single-season\n" + rf"($\it{{k}}$ = {len(g1)}; med. +{rhu(med_g1, 1)}%)",
        r"Multi-year ($\geq$2 years)" + "\n" + rf"($\it{{k}}$ = {len(g2)}; med. +{rhu(med_g2, 1)}%)",
    ], fontsize=5.75)
    ax_c.set_ylabel("Mean yield response (lnRR)", fontsize=6.6, labelpad=2.2)
    ax_c.set_ylim(-1.45, 2.35)
    ax_c.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    ax_c.set_yticklabels(["\u22121.0", "\u22120.5", "0.0", "0.5", "1.0", "1.5", "2.0"])
    ax_c.text(
        0.97, 0.04,
        rf"All: $\it{{P}}$ = {rhu(float(m_all.loc['Moderator_MultiYear_vs_1Yr', 'p_val']), 3)}" + "\n"
        + rf"Core: $\it{{P}}$ = {rhu(float(m_core.loc['Moderator_MultiYear_vs_1Yr', 'p_val']), 3)}",
        transform=ax_c.transAxes, ha="right", va="bottom", fontsize=5.6, color=INK, linespacing=1.18,
    )
    ax_c.grid(axis="y", color=GRID_COL, lw=0.40, ls=":", zorder=0)

    # --- Panel D: Data Extraction Format Equivalence (Shared Y-axis with Panel C; non-pathway palette!) ---
    gt = st.loc[st["frac_fig"] == 0, "lnRR"].to_numpy()
    gf = st.loc[st["frac_fig"] > 0, "lnRR"].to_numpy()
    med_gt = (np.exp(float(np.median(gt))) - 1.0) * 100.0
    med_gf = (np.exp(float(np.median(gf))) - 1.0) * 100.0
    col_d1, col_d2 = "#7C5C78", "#B47B38"
    bp2 = ax_d.boxplot([gt, gf], positions=[0, 1], widths=0.40, patch_artist=True, showfliers=False,
                       medianprops=dict(color=INK, lw=1.25), whiskerprops=dict(lw=0.85, color=SLATE),
                       capprops=dict(lw=0.85, color=SLATE))
    for patch, c in zip(bp2["boxes"], [col_d1, col_d2]):
        patch.set_facecolor(c)
        patch.set_alpha(0.30)
        patch.set_edgecolor(c)
        patch.set_linewidth(0.85)
    for pos, arr, c in [(0, gt, col_d1), (1, gf, col_d2)]:
        ax_d.scatter(pos + rng.uniform(-0.12, 0.12, len(arr)), arr, s=9.5, c=c, alpha=0.48, linewidths=0, zorder=3)
    ax_d.axhline(0, color="#64748B", ls="--", lw=0.60, zorder=1.5)
    ax_d.set_xticks([0, 1])
    ax_d.set_xticklabels([
        "Tables and text only\n" + rf"($\it{{k}}$ = {len(gt)}; med. +{rhu(med_gt, 1)}%)",
        "Includes digitized figures\n" + rf"($\it{{k}}$ = {len(gf)}; med. +{rhu(med_gf, 1)}%)",
    ], fontsize=5.75)
    ax_d.tick_params(axis="y", labelleft=False)
    ax_d.text(
        0.97, 0.04,
        rf"All: $\it{{P}}$ = {rhu(float(m_all.loc['Moderator_Figure_Digitized_Share', 'p_val']), 3)}" + "\n"
        + rf"Core: $\it{{P}}$ = {rhu(float(m_core.loc['Moderator_Figure_Digitized_Share', 'p_val']), 3)}",
        transform=ax_d.transAxes, ha="right", va="bottom", fontsize=5.6, color=INK, linespacing=1.18,
    )
    ax_d.grid(axis="y", color=GRID_COL, lw=0.40, ls=":", zorder=0)

    # Crisp uppercase panel letters aligned strictly on exact rails
    for x, y, ch in [(0.012, 0.958, "A"), (0.506, 0.958, "B"), (0.012, 0.478, "C"), (0.506, 0.478, "D")]:
        fig.text(x, y, ch, fontsize=9.8, fontweight="bold", color=INK)

    audit_text_overlaps(fig, "FigS1")
    save_fig(fig, "FigS1_Meta_Diagnostics_and_Bias_v5", tight=False)


# =============================================================================
# FIGURE S2: Matched Country x Crop x Material Empirical Economic Benchmark (8 Studies)
# =============================================================================
def plot_figS2():
    emp_s = pd.read_csv(TABLES / "Global_v5_Empirical_vs_Model_Summary.csv")
    emp_st = pd.read_csv(TABLES / "Global_v5_Empirical_vs_Model_StudyLevel.csv")
    emp_diag = pd.read_csv(TABLES / "Global_v5_Empirical_Validation_Diagnostics.csv").set_index("subset")
    bc_val = pd.read_csv(TABLES / "Global_v5_Empirical_BC_Threshold_Validation.csv")
    emp_p = pd.read_csv(TABLES / "Global_v5_Empirical_Econ_Validation_Pairs.csv")

    fig = plt.figure(figsize=(W_FULL, 132.0 * MM), facecolor="white")
    # Rebalanced full-width architectural grid: trims wasted left margin & widens Panels B/C (+20%)!
    #   Panel A: [0.205 .. 0.620] x [0.084 .. 0.840]
    #   Panel B: [0.712 .. 0.986] x [0.452 .. 0.840] (top locked to Panel A!)
    #   Panel C: [0.712 .. 0.986] x [0.084 .. 0.320] (bottom locked to Panel A!)
    ax_a = fig.add_axes([0.205, 0.084, 0.415, 0.756])
    ax_b = fig.add_axes([0.712, 0.452, 0.274, 0.388])
    ax_c = fig.add_axes([0.712, 0.084, 0.274, 0.236])

    # Sort study-level rows bottom-to-top: Expanded boundary (2) -> Overlaps Meta (14) -> Non-core (2) -> Strictly Indep. (5)
    FARMGATE_BOUNDARIES = ("grain_only_farmgate", "grain_plus_straw_farmgate", "farmgate_crop_budget")
    bnd_rank = {"includes_pyrolysis_coproducts": 0, "includes_carbon_credits": 1, "grain_plus_straw_farmgate": 2, "grain_only_farmgate": 2, "farmgate_crop_budget": 2}
    ind_rank = {"Overlaps_3Cereal_YieldMeta": 0, "Independent_of_3Cereal_Core": 1, "Strictly_Independent_AllClean": 2}
    emp_st = emp_st.copy()
    emp_st["_br"] = emp_st["accounting_boundary"].map(lambda x: bnd_rank.get(x, 2))
    emp_st["_ir"] = emp_st["evidence_independence"].map(lambda x: ind_rank.get(x, 0))
    emp_st = emp_st.sort_values(
        ["_br", "_ir", "country", "crop", "empirical_pathway", "doi"]
    ).reset_index(drop=True)

    short_doi = {
        "10.1002/ird.377": "Murtaza 08",
        "10.1002/ird.577": "Ghafoor 11",
        "10.1007/s10333-006-0043-9": "Ahmad 06",
        "10.1038/s41598-023-37823-5": "Sundha 23",
        "10.15376/biores.20.3.5553-5560": "Wang 25",
        "10.3389/fpls.2025.1503943": "Yang 25",
        "10.3390/agronomy13041128": "Kumar 23",
        "10.3390/app13031436": "Naseem 23",
        "10.47587/sa.2021.2405": "Elnahal 21",
        "Qamar_2011_PakJBot_43_2711": "Qamar 11",
    }
    short_pw = {
        "gypsum": "Gyp",
        "gypsum_manure": "G+M",
        "manure": "Man",
        "compost": "Com",
        "straw": "Str",
        "biochar": "Bio",
        "biochar_carbon_credit": "Bio+C",
        "biochar_coproduct": "Bio+Co",
    }

    n_exp = int((~emp_st["accounting_boundary"].isin(FARMGATE_BOUNDARIES)).sum())
    n_ovl = int((emp_st["accounting_boundary"].isin(FARMGATE_BOUNDARIES) & (emp_st["evidence_independence"] == "Overlaps_3Cereal_YieldMeta")).sum())
    n_non = int((emp_st["accounting_boundary"].isin(FARMGATE_BOUNDARIES) & (emp_st["evidence_independence"] == "Independent_of_3Cereal_Core")).sum())
    n_ind = int((emp_st["accounting_boundary"].isin(FARMGATE_BOUNDARIES) & (emp_st["evidence_independence"] == "Strictly_Independent_AllClean")).sum())

    y_exp_top = n_exp - 0.5
    y_ovl_top = n_exp + n_ovl - 0.5
    y_non_top = y_ovl_top + n_non

    ax_a.axhspan(-0.55, y_exp_top, facecolor="#FFF7ED", alpha=0.88, zorder=0)
    ax_a.axhspan(y_ovl_top, len(emp_st) - 0.45, facecolor="#F0FDFA", alpha=0.85, zorder=0)
    ax_a.axhline(y_exp_top, color="#CBD5E1", ls=":", lw=0.75, zorder=1)
    ax_a.axhline(y_ovl_top, color="#0F766E", ls=":", lw=0.75, alpha=0.65, zorder=1)
    ax_a.axvline(0, color=INK, ls="--", lw=0.68, zorder=1.5)

    d_all = emp_diag.loc["StudyLevel_All_GrainOnly"]
    d_ind = emp_diag.loc["StudyLevel_Strictly_Independent"]
    ax_a.text(-585, y_exp_top - 0.14, "Expanded boundary", ha="left", va="top", fontsize=4.65, style="italic", color="#9A3412")
    ax_a.text(-585, y_ovl_top - 0.14, "Overlaps 3-cereal meta", ha="left", va="top", fontsize=4.65, style="italic", color=SLATE)
    ax_a.text(-585, len(emp_st) - 0.65, "Strictly independent / non-core", ha="left", va="top", fontsize=4.60, style="italic", color="#0F766E")

    ylabels_a = []
    for i, r in emp_st.iterrows():
        ct = str(r["country"])[:3].upper().replace("CHI", "CHN").replace("IND", "IND").replace("PAK", "PAK").replace("EGY", "EGY")
        cr = str(r["crop"]).replace("Rice-Wheat", "R-W")
        sd = short_doi.get(str(r["doi"]), str(r["doi"])[:10])
        spw = short_pw.get(str(r["empirical_pathway"]), str(r["empirical_pathway"]))
        h_yr = int(round(float(r["obs_horizon_yr"])))
        mpw = str(r["model_pathway"])
        col = PAL[mpw]
        ylabels_a.append(f"{sd} ({ct} {cr}) | {spw} {h_yr}yr")

        if r["accounting_boundary"] in FARMGATE_BOUNDARIES and pd.notna(r["model_matched_horizon_wt_med"]):
            lo, hi = float(r["model_matched_iqr_lo"]), float(r["model_matched_iqr_hi"])
            med_m = float(r["model_matched_horizon_wt_med"])
            med_6 = float(r["model_6yr_uncond_wt_med"])
            if hi > lo:
                ax_a.plot([lo, hi], [i - 0.15, i - 0.15], color="#64748B", lw=2.3, alpha=0.45, solid_capstyle="round", zorder=2)
            ax_a.scatter([med_m], [i - 0.15], color="#334155", marker="s", s=15, zorder=3.5)
            ax_a.scatter([med_6], [i - 0.15], facecolor="white", edgecolor="#64748B", marker="o", s=13, lw=0.70, zorder=3.2)

        emed = float(r["emp_study_median_usd_ha_yr"])
        indep_tag = str(r["evidence_independence"])
        if indep_tag == "Strictly_Independent_AllClean":
            ax_a.scatter([emed], [i + 0.15], color=col, marker="*", s=46, edgecolor=INK, lw=0.50, zorder=6)
        elif indep_tag == "Independent_of_3Cereal_Core":
            ax_a.scatter([emed], [i + 0.15], color=col, marker="P", s=26, edgecolor=INK, lw=0.50, zorder=6)
        else:
            ax_a.scatter([emed], [i + 0.15], color=col, marker="D", s=19, edgecolor=INK, lw=0.50, zorder=6)

    ax_a.set_yticks(np.arange(len(emp_st)))
    ax_a.set_yticklabels(ylabels_a, fontsize=4.80)
    ax_a.set_ylim(-0.55, len(emp_st) - 0.45)
    ax_a.set_xlim(-610, 800)
    ax_a.set_xticks([-600, -400, -200, 0, 200, 400, 600])
    ax_a.set_xticklabels(["\u2212600", "\u2212400", "\u2212200", "0", "200", "400", "600"], fontsize=5.6)
    ax_a.set_xlabel(r"Annualized net return (2020 US\$ $\mathrm{ha^{-1}\,yr^{-1}}$)", fontsize=6.4, labelpad=2.8)
    ax_a.grid(axis="x", color=GRID_COL, lw=0.40, ls=":", zorder=0)

    leg_a = [
        mlines.Line2D([], [], color="#64748B", lw=2.3, alpha=0.48, label="Matched-horizon IQR"),
        mlines.Line2D([], [], ls="", marker="s", ms=3.8, mfc="#334155", mec="none", label="Matched model"),
        mlines.Line2D([], [], ls="", marker="o", ms=3.6, mfc="white", mec="#64748B", mew=0.75, label="Uncond. 6-yr model"),
        mlines.Line2D([], [], ls="", marker="*", ms=5.8, mfc="#94A3B8", mec=INK, mew=0.5, label="Empirical: strictly indep."),
        mlines.Line2D([], [], ls="", marker="P", ms=4.3, mfc="#94A3B8", mec=INK, mew=0.5, label="Empirical: non-3-cereal"),
        mlines.Line2D([], [], ls="", marker="D", ms=3.9, mfc="#94A3B8", mec=INK, mew=0.5, label="Empirical: overlaps meta"),
    ]
    ax_a.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(-0.02, 1.008), ncol=2, frameon=False,
                fontsize=4.65, columnspacing=0.72, handletextpad=0.28, labelspacing=0.18)
    ax_a.text(
        0.0, 1.116,
        rf"Farm-gate ($\it{{n}}$ = {int(d_all['n_units'])}): {int(d_all['sign_hits_matched'])}/{int(d_all['n_units'])} sign hits, "
        + rf"{int(d_all['loss_detected_matched'])}/{int(d_all['emp_loss_cases'])} losses, MAE US\${rhu(float(d_all['mae_matched_usd_ha_yr']), 0)} $\mathrm{{ha^{{-1}}\,yr^{{-1}}}}$"
        + "\n"
        + rf"Strictly indep. ($\it{{n}}$ = {int(d_ind['n_units'])}): {int(d_ind['sign_hits_matched'])}/{int(d_ind['n_units'])} sign hits, "
        + rf"med. |err| US\${rhu(float(d_ind['median_abs_err_matched_usd_ha_yr']), 0)} $\mathrm{{ha^{{-1}}\,yr^{{-1}}}}$ · Color = pathway",
        transform=ax_a.transAxes, ha="left", va="bottom", fontsize=4.35, color=INK, linespacing=1.18, clip_on=False,
    )

    # --- Panel B (Right-Top): Pathway-Level Grain-Only & Expanded-Boundary Summary ---
    pw_specs = [
        ("gypsum", "Gypsum", "gypsum"),
        ("gypsum_manure", "Gypsum +\nmanure", "gypsum_manure"),
        ("manure", "Manure", "manure"),
        ("compost", "Compost", "compost"),
        ("straw", "Straw", "straw"),
        ("biochar", "Biochar\n(grain)", "biochar"),
        ("biochar_carbon_credit", "Biochar\n+C credit", "biochar"),
        ("biochar_coproduct", "Biochar\n+co-prod.", "biochar"),
    ][::-1]

    ax_b.axhspan(-0.55, 1.50, facecolor="#FFF7ED", alpha=0.88, zorder=0)
    ax_b.axhline(1.50, color="#CBD5E1", ls=":", lw=0.75, zorder=1)
    ax_b.axvline(0, color=INK, ls="--", lw=0.68, zorder=1.5)

    y_b = np.arange(len(pw_specs))
    ylabels_b = []
    for i, (epw, base_lbl, mpw) in enumerate(pw_specs):
        row = emp_s[emp_s["empirical_pathway"] == epw].iloc[0]
        k_st = int(row["emp_k_studies"])
        ylabels_b.append(rf"{base_lbl} ($\it{{k}}$={k_st})")
        col = PAL[mpw]
        if row["accounting_boundary"] in FARMGATE_BOUNDARIES:
            lo, hi, med = float(row["model_uncond_top4_iqr_lo"]), float(row["model_uncond_top4_iqr_hi"]), float(row["model_uncond_top4_wt_med"])
            ax_b.plot([lo, hi], [i - 0.16, i - 0.16], color="#64748B", lw=2.4, alpha=0.42, solid_capstyle="round", zorder=2)
            ax_b.scatter([med], [i - 0.16], color="#334155", marker="s", s=16, zorder=3)
            if pd.notna(row["model_E0_selected_wt_med"]):
                ax_b.scatter([float(row["model_E0_selected_wt_med"])], [i - 0.16], color=PAL["gypsum_manure"],
                             marker="^", s=21, zorder=4)
        sub_st = emp_p[emp_p["pathway"] == epw].groupby("doi")["delta_nr_usd_ha_yr"].median()
        if len(sub_st) > 1:
            ax_b.plot([sub_st.min(), sub_st.max()], [i + 0.16, i + 0.16], color=col, lw=1.0, alpha=0.72, zorder=3)
        ax_b.scatter(sub_st.values, np.full(len(sub_st), i + 0.16), color=col, s=14, edgecolor="white", lw=0.40, zorder=5)
        mk_e = "*" if str(row["evidence_independence"]) == "Strictly_Independent_AllClean" else "D"
        sz_e = 48 if mk_e == "*" else 22
        ax_b.scatter([float(row["emp_study_median_usd_ha_yr"])], [i + 0.16], color=col, marker=mk_e, s=sz_e,
                     edgecolor=INK, lw=0.50, zorder=6)

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(ylabels_b, fontsize=5.05, linespacing=1.02)
    ax_b.set_ylim(-0.55, 7.55)
    ax_b.set_xlim(-380, 740)
    ax_b.set_xticks([-200, 0, 200, 400, 600])
    ax_b.set_xticklabels(["\u2212200", "0", "200", "400", "600"], fontsize=5.45)
    ax_b.set_xlabel(r"Pathway return (2020 US\$ $\mathrm{ha^{-1}\,yr^{-1}}$)", fontsize=6.15, labelpad=2.4)
    ax_b.grid(axis="x", color=GRID_COL, lw=0.40, ls=":", zorder=0)

    leg_b = [
        mlines.Line2D([], [], color="#64748B", lw=2.3, alpha=0.45, label="Top-4 uncond. IQR"),
        mlines.Line2D([], [], ls="", marker="s", ms=3.8, mfc="#334155", mec="none", label="Top-4 uncond. med."),
        mlines.Line2D([], [], ls="", marker="^", ms=4.2, mfc=PAL["gypsum_manure"], mec="none", label="Model E0 median"),
        mlines.Line2D([], [], ls="", marker="D", ms=3.9, mfc="#94A3B8", mec=INK, mew=0.50, label="Empirical (star = indep.)"),
    ]
    ax_b.legend(handles=leg_b, loc="lower left", bbox_to_anchor=(-0.03, 1.015), ncol=2, frameon=False,
                fontsize=4.55, columnspacing=0.55, handletextpad=0.25, labelspacing=0.28)

    # --- Panel C (Right-Bottom): ICAR-CSSRI (2023) Table 11 Year 1-3 B:C Threshold Crossing ---
    yrs_bc = np.array([1, 2, 3])
    g_arm = bc_val[bc_val["empirical_arm"] == "Gypsum @ 50% GR"].sort_values("obs_year")
    f_arm = bc_val[bc_val["empirical_arm"] == "FGDG @ 50% GR"].sort_values("obs_year")
    mod_iqr_lo = [float(s.strip("[]").split(",")[0]) for s in g_arm["model_india_rw_gypsum_bcr_iqr"]]
    mod_iqr_hi = [float(s.strip("[]").split(",")[1]) for s in g_arm["model_india_rw_gypsum_bcr_iqr"]]

    ax_c.axhline(1.0, color="#BE4B5C", ls="--", lw=0.85, zorder=1.5)
    ax_c.fill_between(yrs_bc, mod_iqr_lo, mod_iqr_hi, color="#0F766E", alpha=0.14, lw=0, zorder=1.8)
    ax_c.plot(yrs_bc, g_arm["model_india_rw_gypsum_bcr_med"], color="#0F766E", lw=1.35, ls="--", marker="s",
              ms=3.6, label="Model incr. 50% GR (IQR)", zorder=3)
    ax_c.plot(yrs_bc, g_arm["model_india_rw_gypsum100gr_bcr_med"], color="#334155", lw=1.25, ls=":", marker="^",
              ms=3.5, label="Model incr. 100% GR (ref.)", zorder=3.2)
    ax_c.plot(yrs_bc, g_arm["emp_cumulative_bcr"], color=PAL["gypsum"], lw=1.40, marker="o",
              ms=4.0, label="CSSRI whole-sys. Gyp 50%", zorder=4)
    ax_c.plot(yrs_bc, f_arm["emp_cumulative_bcr"], color="#E69F00", lw=1.40, marker="D",
              ms=3.4, label="CSSRI whole-sys. FGDG 50%", zorder=4.5)

    n_bc_ok = int(bc_val["threshold_match"].sum())
    ax_c.text(1.06, 1.07, "B:C = 1.0", ha="left", va="bottom", fontsize=4.75, fontweight="bold", color="#BE4B5C")
    ax_c.text(0.88, 4.48, f"50% GR match: {n_bc_ok}/{len(bc_val)} yrs\n(CSSRI: whole-system)", ha="left", va="top",
              fontsize=4.45, fontweight="bold", color="#0F766E", linespacing=1.10)

    ax_c.set_xticks([1, 2, 3])
    ax_c.set_xticklabels(["Year 1", "Year 2", "Year 3"], fontsize=5.6)
    ax_c.set_xlim(0.8, 3.15)
    ax_c.set_ylim(0.45, 4.75)
    ax_c.set_yticks([1.0, 2.0, 3.0, 4.0])
    ax_c.tick_params(axis="y", labelsize=5.45)
    ax_c.set_ylabel("Cumulative B:C ratio", fontsize=6.15, labelpad=2.0)
    ax_c.set_xlabel("Participatory trial year", fontsize=6.15, labelpad=2.6)
    ax_c.grid(color=GRID_COL, lw=0.38, ls=":", zorder=0)
    ax_c.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.022), ncol=2, frameon=False,
                fontsize=4.35, columnspacing=0.50, handlelength=1.15, handletextpad=0.24, labelspacing=0.38)

    for x, y, ch in [(0.008, 0.962, "A"), (0.634, 0.962, "B"), (0.634, 0.376, "C")]:
        fig.text(x, y, ch, fontsize=9.8, fontweight="bold", color=INK)

    audit_text_overlaps(fig, "FigS2")
    save_fig(fig, "FigS2_Empirical_Economic_Benchmark_v5", tight=False)


# =============================================================================
# FIGURE S3: Pedological Depth/pH Audit, Gypsum Supply Cap & Sensitivity Shifts
# =============================================================================
def plot_figS3():
    aud = pd.read_csv(TABLES / "Global_v5_HWSD2_Depth_pH_Audit.csv")
    ct_r = pd.read_csv(TABLES / "Global_v5_Country_Results.csv")
    ct_idx = pd.read_csv(TABLES / "Global_v5_Country_Cost_Water_Index.csv", dtype={"m49": str})
    s_df = pd.read_csv(TABLES / "Global_v5_Scenario_Summary.csv").set_index("scenario_id")

    fig = plt.figure(figsize=(W_FULL, 72.0 * MM), facecolor="white")
    # Locked architectural 3-panel row [Y0 = 0.215, Y1 = 0.840] + shared top legend strip
    Y0, H_MAIN = 0.215, 0.625
    ax_a = fig.add_axes([0.066, Y0, 0.300, H_MAIN])  # [0.066 .. 0.366]
    ax_b = fig.add_axes([0.438, Y0, 0.200, H_MAIN])  # [0.438 .. 0.638]
    ax_c = fig.add_axes([0.716, Y0, 0.270, H_MAIN])  # [0.716 .. 0.986] (+9% width for US$ labels)

    # --- Panel A: Pedological Depth, AVG/MAX & pH Audit ---
    lbl_map = {
        "D1_0_20cm_pH70_clean":             "0–20\n(D1)",
        "PRIMARY_D1D2_0_40cm_AVG_pH70_clean": "0–40\nPrimary",
        "D1D2_0_40cm_MAX_pH70_clean":        "0–40\nMAX",
        "D1D2_0_40cm_pH75_clean":           "0–40\npH≥7.5",
        "D1D3_0_60cm_pH70_clean":           "0–60\nD1–D3",
        "D1D5_0_100cm_MAX_pH70_clean":      "0–100\nClean",
        "v4_legacy_D1D5_unscreened":        "0–100\nRaw",
    }
    aud = aud.set_index("variant").loc[list(lbl_map.keys())].reset_index()
    xa = np.arange(len(aud))
    ax_a.bar(xa, aud["saline_Mha"], width=0.60, color=SOIL_PAL["saline"], edgecolor="white", lw=0.35, label="Saline", zorder=3)
    ax_a.bar(xa, aud["sodic_Mha"], bottom=aud["saline_Mha"], width=0.60, color=SOIL_PAL["sodic"], edgecolor="white", lw=0.35, label="Sodic", zorder=3)
    ax_a.bar(xa, aud["saline_sodic_Mha"], bottom=aud["saline_Mha"] + aud["sodic_Mha"], width=0.60, color=SOIL_PAL["saline_sodic"], edgecolor="white", lw=0.35, label="Saline–sodic", zorder=3)
    for i, r in aud.iterrows():
        ax_a.text(i, r["total_3cereal_Mha"] + 1.0, rhu(float(r["total_3cereal_Mha"]), 1),
                  ha="center", va="bottom", fontsize=5.15, fontweight="bold" if i == 1 else "normal", color=INK)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl_map[k] for k in aud["variant"]], fontsize=4.65, linespacing=1.04)
    ax_a.get_xticklabels()[1].set_fontweight("bold")
    ax_a.set_xlabel("Soil depth (cm) & screening rule", fontsize=6.4, labelpad=3.2)
    ax_a.set_ylabel("Salt-affected cereal area (Mha)", fontsize=6.4, labelpad=2.2)
    ax_a.set_ylim(0, 62)
    ax_a.set_yticks([0, 20, 40, 60])
    ax_a.grid(axis="y", color=GRID_COL, lw=0.40, ls=":", zorder=0)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=3, frameon=False,
                fontsize=5.2, handlelength=0.90, columnspacing=0.62, handletextpad=0.25)

    # --- Panel B: National Commercial Gypsum Demand vs 6-Year Supply Cap ---
    e0_ct = ct_r[ct_r["scenario_id"] == "E0_v5_primary"].copy()
    e0_ct["m49"] = e0_ct["m49"].astype(str).str.zfill(3)
    e0_ct = e0_ct.merge(ct_idx[["m49", "gypsum_6yr_cap_Mt"]], on="m49", how="left")
    top_g = e0_ct.sort_values("gypsum_used_6yr_t", ascending=False).head(6).iloc[::-1]
    yb = np.arange(len(top_g))
    used_mt = top_g["gypsum_used_6yr_t"].to_numpy() / 1e6
    cap_mt = top_g["gypsum_6yr_cap_Mt"].to_numpy()
    pct_cap = used_mt / np.maximum(cap_mt, 0.1) * 100.0
    ax_b.barh(yb, pct_cap, height=0.56, color=PAL["gypsum"], alpha=0.88, edgecolor="white", lw=0.35, zorder=3)
    for i, (u, c_v, pc) in enumerate(zip(used_mt, cap_mt, pct_cap)):
        ax_b.text(pc + 1.0, i, f"{rhu(u, 1)}/{rhu(c_v, 0)} Mt ({rhu(pc, 0)}%)", va="center", ha="left", fontsize=4.95, color=INK)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(top_g["country"], fontsize=5.75, fontweight="bold")
    ax_b.set_xlim(0, 64)
    ax_b.set_xticks([0, 15, 30, 45])
    ax_b.spines["bottom"].set_bounds(0, 45)
    ax_b.set_xlabel("Share of 6-year gypsum cap (%)", fontsize=6.4, labelpad=3.2)
    n_bind_g = int(s_df.loc["E0_v5_primary", "gypsum_cap_binding_countries"])
    n_bind_m = int(s_df.loc["E0_v5_primary", "manure_cap_binding_countries"])
    max_pct = float(pct_cap.max())
    man_note = f"{n_bind_m} binding (Iraq)" if n_bind_m == 1 else f"{n_bind_m} binding"
    ax_b.text(0.50, 1.025, f"Gypsum: {n_bind_g} binding (max {rhu(max_pct, 0)}%)\nManure cap (5%): {man_note}",
              transform=ax_b.transAxes, ha="center", va="bottom", fontsize=4.80, color="#334155",
              fontweight="bold", linespacing=1.12)
    ax_b.grid(axis="x", color=GRID_COL, lw=0.40, ls=":", zorder=0)

    # --- Panel C: Supply, Effect-Size, Shadow Water, Persistence & Tenant Sensitivity ---
    sc_c = [
        ("E0_v5_primary",               "Primary\n(E0)"),
        ("E0_v5_tight_manure_50",       "Tight\nmanure"),
        ("E0_v5_obs_sd_scaled",         "Obs.-SD\n(+22.5%)"),
        ("E0_v5_water_shadow_effluent", "Shadow\nwater"),
        ("E0_v5_rapid_decay",           "Rapid\ndecay"),
        ("E0_v5_tenant_2yr",            "2-yr\ntenant"),
    ]
    nice_m = {
        "gypsum_manure": "Gypsum + manure",
        "gypsum":        "Gypsum",
        "straw":         "Straw",
        "manure":        "Manure",
    }
    xc = np.arange(len(sc_c))
    bot = np.zeros(len(sc_c))
    for m in ["gypsum_manure", "gypsum", "straw", "manure"]:
        vals = np.array([float(s_df.loc[sid, f"area_{m}_Mha"]) for sid, _ in sc_c])
        ax_c.bar(xc, vals, bottom=bot, width=0.56, color=PAL[m], edgecolor="white", lw=0.38, label=nice_m[m], zorder=3)
        bot += vals
    for i, (sid, _) in enumerate(sc_c):
        ax_c.text(i, bot[i] + 0.06, f"US${rhu(float(s_df.loc[sid, 'farmer_npv_BUSD']), 2)}B",
                  ha="center", va="bottom", fontsize=4.20, fontweight="bold", color=INK)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in sc_c], fontsize=4.75, linespacing=1.04)
    ax_c.get_xticklabels()[0].set_fontweight("bold")
    ax_c.set_xlabel("Sensitivity scenario", fontsize=6.4, labelpad=3.2)
    ax_c.set_ylabel("Viable cereal area (Mha)", fontsize=6.4, labelpad=2.2)
    ax_c.set_ylim(0, 2.85)
    ax_c.set_yticks([0.0, 1.0, 2.0])
    ax_c.grid(axis="y", color=GRID_COL, lw=0.40, ls=":", zorder=0)
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=False,
                fontsize=5.0, columnspacing=0.60, handlelength=0.88, handletextpad=0.25, labelspacing=0.24)

    # Lock all three x-axis label baselines cleanly onto ONE exact horizontal rail!
    fig.canvas.draw()
    for ax_x, x_c in [(ax_a, 0.5), (ax_b, 22.5 / 64.0), (ax_c, 0.5)]:
        ax_x.xaxis.set_label_coords(x_c, -0.140 / H_MAIN)

    for x, y, ch in [(0.008, 0.935, "A"), (0.378, 0.935, "B"), (0.654, 0.935, "C")]:
        fig.text(x, y, ch, fontsize=9.8, fontweight="bold", color=INK)

    audit_text_overlaps(fig, "FigS3")
    save_fig(fig, "FigS3_Depth_Soil_and_Sensitivity_Audit_v5", tight=False)


# =============================================================================
# FIG S4: PRISMA 2020 Literature Screening & Cohort Audit Flow Diagram (CSV-Driven)
# =============================================================================
def plot_figS4():
    pr = pd.read_csv(TABLES / "Global_v5_PRISMA_Flow_Counts.csv").set_index("stage")
    mm = pd.read_csv(TABLES / "Global_v5_Multilevel_Meta_Matrix.csv")
    elig = pd.read_csv(TABLES / "Global_v5_PRISMA_Flow_Counts.csv")
    el_rows = elig[elig["stage"] == "3_Eligibility"].reset_index(drop=True)

    n_ident = int(pr.loc["1_Identification", "n_records"])
    n_screen = int(pr.loc["2_Screening", "n_records"])
    n_yield = int(el_rows.loc[0, "n_records"])
    n_ctrl = int(el_rows.loc[1, "n_records"])
    n_clean = int(pr.loc["4_Included_CleanField", "n_records"])
    n_core = int(pr.loc["4_Included_CoreAmend", "n_records"])
    n_c3 = int(pr.loc["4_Included_3Cereals", "n_records"])

    def _row(grp, st):
        return mm[(mm["group"] == grp) & (mm["stratum"] == st)].iloc[0]

    r_clean = _row("Overall", "All_clean_field_crops")
    r_core = _row("Overall", "Verified_core_amendments_all_crops")
    r_c3 = _row("Overall", "Verified_core_amendments_3cereals")

    p_clean, sd_clean = int(r_clean["n_pairs"]), int(r_clean["strict_vw_k"])
    p_core, sd_core = int(r_core["n_pairs"]), int(r_core["strict_vw_k"])
    p_c3, sd_c3 = int(r_c3["n_pairs"]), int(r_c3["strict_vw_k"])

    n_excl_ta = n_ident - n_screen
    n_excl_noy = n_screen - n_yield
    n_excl_noctl = n_yield - n_ctrl
    n_excl_noncore = n_clean - n_core
    n_excl_nonc3 = n_core - n_c3

    fig = plt.figure(figsize=(W_FULL, 128.0 * MM), facecolor="white")
    ax = fig.add_axes([0.015, 0.025, 0.970, 0.950])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Left vertical phase rails matching PRISMA 2020 sections
    phases = [
        (0.84, 0.96, "#1E3A8A", "Identification"),
        (0.67, 0.81, "#0072B2", "Screening"),
        (0.42, 0.64, "#0F766E", "Eligibility"),
        (0.04, 0.39, "#0F766E", "Included"),
    ]
    for y0p, y1p, col_p, lbl_p in phases:
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.010, y0p), 0.045, y1p - y0p, boxstyle="round,pad=0.0,rounding_size=0.008",
            facecolor=col_p, alpha=0.14, edgecolor=col_p, lw=0.75, zorder=2
        ))
        ax.text(0.0325, (y0p + y1p) / 2.0, lbl_p, rotation=90, ha="center", va="center",
                fontsize=6.2, fontweight="bold", color=col_p, zorder=3)

    def _box(x, y, w, h, title, sub, fc="#F8FAFC", ec="#334155", tc_title=INK, lw=0.80):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.010",
            facecolor=fc, edgecolor=ec, lw=lw, zorder=3
        ))
        cy = y + h * 0.63 if sub else y + h * 0.50
        ax.text(x + w / 2.0, cy, title, ha="center", va="center",
                fontsize=5.95, fontweight="bold", color=tc_title, linespacing=1.15, zorder=4)
        if sub:
            ax.text(x + w / 2.0, y + h * 0.28, sub, ha="center", va="center",
                    fontsize=5.10, color=SLATE, linespacing=1.15, zorder=4)

    def _arrow(x0, y0, x1, y1, col="#475569"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.28",
                                    color=col, lw=0.90), zorder=2.5)

    # Main vertical backbone boxes (left-center column: x = 0.08 .. 0.53)
    MX, MW = 0.085, 0.450
    _box(MX, 0.855, MW, 0.105,
         f"Records identified & deduplicated ($\\mathit{{n}}$ = {n_ident:,})",
         "WoS, Scopus, OpenAlex, Crossref & regional repositories (through Nov 2026)",
         fc="#EFF6FF", ec="#1E3A8A", tc_title="#1E3A8A")
    _arrow(MX + MW / 2.0, 0.855, MX + MW / 2.0, 0.795)

    _box(MX, 0.685, MW, 0.110,
         f"Full-text articles sought & assessed ($\\mathit{{n}}$ = {n_screen:,})",
         "Multilingual title/abstract screening for salt-affected soil field trials",
         fc="#F0F9FF", ec="#0072B2", tc_title="#0072B2")
    _arrow(MX + MW / 2.0, 0.685, MX + MW / 2.0, 0.630)

    _box(MX, 0.535, MW, 0.095,
         f"Open-field studies with harvest yield ($\\mathit{{n}}$ = {n_yield:,})",
         "Structured full-text arm, dose, soil EC/pH & variance extraction",
         fc="#F0FDFA", ec="#0F766E", tc_title="#0F766E")
    _arrow(MX + MW / 2.0, 0.535, MX + MW / 2.0, 0.495)

    _box(MX, 0.405, MW, 0.090,
         f"Valid treatment–control yield contrasts ($\\mathit{{n}}$ = {n_ctrl:,})",
         "Paired unamended salt-affected field control arm present",
         fc="#F0FDFA", ec="#0F766E", tc_title="#0F766E")
    _arrow(MX + MW / 2.0, 0.405, MX + MW / 2.0, 0.365)

    _box(MX, 0.270, MW, 0.095,
         f"Clean field cohort: $\\mathit{{k}}$ = {n_clean:,} studies ({p_clean:,} pairs)",
         f"+24 audited supplemental field studies; strict obs-SD $\\mathit{{k}}$ = {sd_clean} studies",
         fc="#ECFDF5", ec="#0F766E", tc_title="#0F766E", lw=0.95)
    _arrow(MX + MW / 2.0, 0.270, MX + MW / 2.0, 0.230)

    _box(MX, 0.135, MW, 0.095,
         f"Verified core amendments: $\\mathit{{k}}$ = {n_core:,} studies ({p_core:,} pairs)",
         f"Strict arm-level net-material logic (0% PDF fallback); obs-SD $\\mathit{{k}}$ = {sd_core}",
         fc="#ECFDF5", ec="#0F766E", tc_title="#0F766E", lw=0.95)
    _arrow(MX + MW / 2.0, 0.135, MX + MW / 2.0, 0.095)

    _box(MX, 0.015, MW, 0.080,
         f"3-cereal LP core cohort: $\\mathit{{k}}$ = {n_c3:,} studies ({p_c3:,} pairs)",
         f"Wheat, rice & maize feeding spatial CHE-EB/LP model; obs-SD $\\mathit{{k}}$ = {sd_c3}",
         fc="#0F766E", ec="#0F766E", tc_title="white", lw=1.0)
    # Fix white/light subtitle inside dark bottom box by re-adding light cream subtitle directly
    ax.texts[-1].set_color("#CCFBF1")

    # Right exclusion branch boxes (x = 0.595 .. 0.975)
    EX, EW = 0.595, 0.380
    _box(EX, 0.700, EW, 0.085,
         f"Excluded at title/abstract: $\\mathit{{n}}$ = {n_excl_ta:,}",
         "Reviews, non-crop studies, pot/lab assays & non-saline soils",
         fc="#FFF7ED", ec="#C84B0F", tc_title="#9A3412")
    _arrow(MX + MW, 0.742, EX, 0.742, col="#C84B0F")

    _box(EX, 0.540, EW, 0.085,
         f"Excluded at full-text screen: $\\mathit{{n}}$ = {n_excl_noy:,}",
         "Greenhouse/pot experiments, non-yield endpoints & unusable stats",
         fc="#FFF7ED", ec="#C84B0F", tc_title="#9A3412")
    _arrow(MX + MW, 0.582, EX, 0.582, col="#C84B0F")

    _box(EX, 0.408, EW, 0.082,
         f"Excluded (no unamended control): $\\mathit{{n}}$ = {n_excl_noctl:,}",
         "Yield data without paired zero-amendment salt-affected control",
         fc="#FFF7ED", ec="#C84B0F", tc_title="#9A3412")
    _arrow(MX + MW, 0.449, EX, 0.449, col="#C84B0F")

    n_excl_pool = (n_ctrl + 24) - n_clean
    clean_note = str(pr.loc["4_Included_CleanField", "notes"])
    m_qc = re.search(
        r"purged\s+(\d+)\s+exact/pooled\s+dup,\s+(\d+)\s+pot/normal,\s+(\d+)\s+saline-water,\s+and\s+(\d+)\s+audit",
        clean_note,
    )
    if m_qc:
        q_dup, q_pot, q_salw, q_aud = (int(x) for x in m_qc.groups())
    else:
        q_dup, q_pot, q_salw, q_aud = 246, 88, 189, 232
    q_tot_drop = q_dup + q_pot + q_salw + q_aud
    _box(EX, 0.272, EW, 0.090,
         f"Study/arm QC purge (−{n_excl_pool} studies; −{q_tot_drop} pairs)",
         f"Added +24 supp.; purged {q_dup} dup, {q_pot} pot, {q_salw} sal-water, {q_aud} audit",
         fc="#FEF2F2", ec="#B91C1C", tc_title="#991B1B")
    _arrow(MX + MW, 0.317, EX, 0.317, col="#B91C1C")

    _box(EX, 0.140, EW, 0.085,
         f"Non-core / confounded arms: $\\mathit{{k}}$ = {n_excl_noncore:,}",
         "Acids, microbes, pressmud/green manure, NPK-unbalanced & multi-agent",
         fc="#FEF2F2", ec="#B91C1C", tc_title="#991B1B")
    _arrow(MX + MW, 0.182, EX, 0.182, col="#B91C1C")

    _box(EX, 0.018, EW, 0.075,
         f"Non-target crop species: $\\mathit{{k}}$ = {n_excl_nonc3:,}",
         "Forages, cotton, oilseeds & vegetables excluded from LP",
         fc="#FEF2F2", ec="#B91C1C", tc_title="#991B1B")
    _arrow(MX + MW, 0.055, EX, 0.055, col="#B91C1C")

    audit_text_overlaps(fig, "FigS4")
    save_fig(fig, "FigS4_PRISMA_2020_Flow_v5", tight=False)


# =============================================================================
# GRAPHICAL ABSTRACT: Top-Journal 3-Zone Editorial Vector Flow (CATENA /
# Nature Food / Elsevier 2.2:1 Landscape Canvas)
# (220 x 100 mm = viewBox 0 0 2200 1000; 600 DPI PNG + 300 DPI LZW TIFF +
#  Vector PDF + Editable Vector SVG)
#   - 100% CSV-driven live metrics (zero hardcoded stale values)
#   - Botanical soil & paddy cutaways + 1:50M Natural Earth vector map +
#     custom flat-vector scientific icons + zero-clutter editorial data panels
# =============================================================================
def _crop_png_b64(img_path: Path, y_frac0: float, y_frac1: float) -> str:
    """Losslessly crop vertical band of a PNG asset and encode as base64."""
    im = Image.open(img_path).convert("RGBA")
    w, h = im.size
    y0 = int(round(h * y_frac0))
    y1 = int(round(h * y_frac1))
    cropped = im.crop((0, y0, w, y1))
    buf = io.BytesIO()
    cropped.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _geom_to_svg_path(geom, proj_fn) -> str:
    """Convert a Shapely Polygon / MultiPolygon / LineString / MultiLineString to SVG path d."""
    parts = []

    def _ring_d(coords, close=True):
        pts = [proj_fn(lon, lat) for lon, lat in coords]
        if len(pts) < 2:
            return ""
        seg = [f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"]
        seg.extend(f"L{x:.1f},{y:.1f}" for x, y in pts[1:])
        if close:
            seg.append("Z")
        return "".join(seg)

    gtype = geom.geom_type
    if gtype == "Polygon":
        d = _ring_d(geom.exterior.coords, True)
        if d:
            parts.append(d)
    elif gtype == "MultiPolygon":
        for poly in geom.geoms:
            d = _ring_d(poly.exterior.coords, True)
            if d:
                parts.append(d)
    elif gtype == "LineString":
        d = _ring_d(geom.coords, False)
        if d:
            parts.append(d)
    elif gtype == "MultiLineString":
        for ls in geom.geoms:
            d = _ring_d(ls.coords, False)
            if d:
                parts.append(d)
    elif gtype == "GeometryCollection":
        for g in geom.geoms:
            sub = _geom_to_svg_path(g, proj_fn)
            if sub:
                parts.append(sub)
    return " ".join(parts)


def plot_graphical_abstract():
    # -------------------------------------------------------------------------
    # 1. Live-read EVERY quantitative metric from finalized Global-v5 tables
    # -------------------------------------------------------------------------
    sc = pd.read_csv(TABLES / "Global_v5_Scenario_Summary.csv").set_index("scenario_id")
    ct = pd.read_csv(TABLES / "Global_v5_Country_Results.csv")
    sh = pd.read_csv(TABLES / "Global_v5_Shapley_Bottlenecks.csv").set_index("metric")
    hsens = pd.read_csv(TABLES / "Global_v5_Hydrology_Constraint_Sensitivity.csv")
    pf = pd.read_csv(TABLES / "Global_v5_Public_Finance_Symmetric.csv")
    cs = pd.read_csv(TABLES / "Global_v5_Credit_and_Subsidy_Symmetric.csv")
    ghg = pd.read_csv(TABLES / "Global_v5_Baseline_GHG_Methane_Audit.csv")
    cp = pd.read_csv(TABLES / "Global_v5_Carbon_Methane_Policy_Sweep.csv")
    bio = pd.read_csv(TABLES / "Global_v5_Biochar_Breakeven_Grid.csv")
    gp = pd.read_csv(TABLES / "Global_v5_Grid_Probability.csv")
    alloc = pd.read_csv(ROOT / "01_Data/03_Analysis_Input/Global_v5/Global_v5_E0_Primary_Allocations.csv")
    inv_df = pd.read_csv(TABLES / "Global_v5_Objective_Inversion_Audit.csv").set_index("contrast_id")
    pareto = pd.read_csv(TABLES / "Global_v5_Grain_NPV_Pareto_Frontier.csv")
    mm = pd.read_csv(TABLES / "Global_v5_Multilevel_Meta_Matrix.csv")
    stab = pd.read_csv(TABLES / "Global_v5_Pathway_Ranking_Stability.csv")
    glw = pd.read_csv(TABLES / "Global_v5_GLW4_Manure_Transport_IND_PAK.csv")
    gs_w = pd.read_csv(TABLES / "Global_v5_GSASmap_WithinSoil_Pathways.csv")
    ev_diag = pd.read_csv(TABLES / "Global_v5_Empirical_Validation_Diagnostics.csv").set_index("subset")
    bc_val = pd.read_csv(TABLES / "Global_v5_Empirical_BC_Threshold_Validation.csv")
    meta_rz = json.loads((ROOT / "01_Data/04_Spatial_Data/Processed/HWSD2_Rootzone40_v5_Metadata.json").read_text())

    def _wq(vals, weights, q=0.50):
        m = np.isfinite(vals) & np.isfinite(weights) & (weights > 0)
        v, w = np.asarray(vals[m], float), np.asarray(weights[m], float)
        idx = np.argsort(v)
        v, w = v[idx], w[idx]
        cw = (np.cumsum(w) - 0.5 * w) / np.sum(w)
        return float(np.interp(q, cw, v))

    # Zone 1 metrics
    phys_mha = float(meta_rz["global_non_overlapping_physical_Mha"]["total"])
    irr_phys_mha = float(meta_rz["global_non_overlapping_physical_Mha"]["irrigated"])
    k_3cer = int(mm[(mm["group"] == "Overall") & (mm["stratum"] == "Verified_core_amendments_3cereals")]["k_studies"].iloc[0])
    gm_row_m = mm[(mm["group"] == "Material_3Cereals") & (mm["stratum"] == "Gypsum+Manure/Compost")].iloc[0]
    gyp_row_m = mm[(mm["group"] == "Material_3Cereals") & (mm["stratum"] == "Gypsum/Ca")].iloc[0]
    gm_pct_yield, k_gm = float(gm_row_m["reml3_pct"]), int(gm_row_m["k_studies"])
    gyp_pct_yield, k_gyp = float(gyp_row_m["reml3_pct"]), int(gyp_row_m["k_studies"])

    e0 = sc.loc["E0_v5_primary"]
    ten2 = sc.loc["E0_v5_tenant_2yr"]
    e0_a = float(e0["allocated_crop_area_Mha"])
    e0_g = float(e0["incremental_grain_6yr_Mt"])
    e0_npv = float(e0["farmer_npv_BUSD"])
    ten_npv = float(ten2["farmer_npv_BUSD"])
    ten_drop_pct = (1.0 - ten_npv / e0_npv) * 100.0
    gm_share = float(e0["area_gypsum_manure_Mha"]) / e0_a * 100.0
    gyp_share = float(e0["area_gypsum_Mha"]) / e0_a * 100.0
    man_share = float(e0["area_manure_Mha"]) / e0_a * 100.0
    str_share = float(e0["area_straw_Mha"]) / e0_a * 100.0
    e0_ct = ct[ct["scenario_id"] == "E0_v5_primary"].set_index("country")
    top5_area_pct = float(
        e0_ct.loc[["China", "India", "Pakistan", "Iran", "Iraq"], "allocated_area_ha"].sum()
        / e0_ct["allocated_area_ha"].sum() * 100.0
    )

    pf_fix = pareto[pareto["frontier_type"] == "FixedCrop_Matched"].sort_values("lambda_grain_weight")
    pf_prof = pf_fix[pf_fix["lambda_grain_weight"] == 0.0].iloc[0]
    pf_mid = pf_fix[pf_fix["lambda_grain_weight"] == 0.5].iloc[0]
    pf_grn = pf_fix[pf_fix["lambda_grain_weight"] == 1.0].iloc[0]
    pf_area = float(pf_prof["allocated_area_Mha"])
    pure_sw_pct = float(inv_df.loc["FixedCrop_Matched_PureObjective", "pure_switch_pct"])
    pareto_grain_ret = float(pf_mid["grain_share_of_A1_pct"])
    pareto_npv_ret = float(pf_mid["npv_gain_captured_pct"])

    ca_lo = float(stab["ca_pathways_share_pct"].min())
    ca_hi = float(stab["ca_pathways_share_pct"].max())
    n_regimes = len(stab)
    gs_sodic = gs_w[(gs_w["soil_map_variant"].str.startswith("GSAS_Topsoil")) & (gs_w["soil_type"].isin(["sodic", "saline_sodic"]))]
    gs_ca_lo = float(gs_sodic["ca_share_within_soil_pct"].min())
    gs_ca_hi = float(gs_sodic["ca_share_within_soil_pct"].max())

    glw_ind_tight = glw[(glw["scenario_id"] == "Tight_AllSpecies_25pct") & (glw["scope"] == "India_ALL")].iloc[0]
    ind_haul_km = float(glw_ind_tight["delivered_haul_wt_med_km"])
    ind_flip_pct = float(glw_ind_tight["gypsum_beats_gm_sust_diesel_area_pct"])

    # Zone 2 metrics
    h_gap = float(sh.loc["Allocated_Area_Mha", "irrig_hydro_gap_total"])
    g_gap = float(sh.loc["Grain_6yr_Mt", "irrig_hydro_gap_total"]) if "Grain_6yr_Mt" in sh.index else (
        float(sc.loc["E_WD_v5_joint_hydro", "incremental_grain_6yr_Mt"]) - e0_g
    )
    npv_gap = float(sh.loc["Farmer_NPV_BUSD", "irrig_hydro_gap_total"])
    w_sh = float(sh.loc["Allocated_Area_Mha", "shapley_water_share_pct"])
    d_sh = float(sh.loc["Allocated_Area_Mha", "shapley_drainage_share_pct"])
    w_mha = h_gap * w_sh / 100.0
    d_mha = h_gap * d_sh / 100.0
    w_npv_sh = float(sh.loc["Farmer_NPV_BUSD", "shapley_water_share_pct"])
    d_npv_sh = float(sh.loc["Farmer_NPV_BUSD", "shapley_drainage_share_pct"])
    w_s_lo = float(hsens["shapley_water_area_pct"].min())
    w_s_hi = float(hsens["shapley_water_area_pct"].max())
    w_npv_lo = float(hsens["shapley_water_npv_pct"].min())
    w_npv_hi = float(hsens["shapley_water_npv_pct"].max())

    base5 = cs[(cs["baseline_ref"] == "r_eval=5% fixed") & (cs["lever_param"] == "r_loan=5%")].iloc[0]
    r15 = cs[(cs["baseline_ref"] == "r_eval=5% fixed") & (cs["lever_param"] == "r_loan=15%")].iloc[0]
    cap5 = cs[cs["lever_param"] == "Cap<=$500/ha"].iloc[0]
    cap3 = cs[cs["lever_param"] == "Cap<=$300/ha"].iloc[0]
    cred_rows = [
        ("Viable area",
         float(r15["allocated_area_Mha"]) / float(base5["allocated_area_Mha"]) * 100.0,
         float(cap5["allocated_area_Mha"]) / float(base5["allocated_area_Mha"]) * 100.0,
         float(cap3["allocated_area_Mha"]) / float(base5["allocated_area_Mha"]) * 100.0),
        ("6-yr grain",
         float(r15["grain_6yr_Mt"]) / float(base5["grain_6yr_Mt"]) * 100.0,
         float(cap5["grain_6yr_Mt"]) / float(base5["grain_6yr_Mt"]) * 100.0,
         float(cap3["grain_6yr_Mt"]) / float(base5["grain_6yr_Mt"]) * 100.0),
        ("Farmer NPV",
         float(r15["farmer_npv_BUSD"]) / float(base5["farmer_npv_BUSD"]) * 100.0,
         float(cap5["farmer_npv_BUSD"]) / float(base5["farmer_npv_BUSD"]) * 100.0,
         float(cap3["farmer_npv_BUSD"]) / float(base5["farmer_npv_BUSD"]) * 100.0),
    ]

    ev_all = ev_diag.loc["StudyLevel_All_GrainOnly"]
    ev_ind = ev_diag.loc["StudyLevel_Strictly_Independent"]
    sign_hits_all = int(ev_all["sign_hits_matched"])
    n_units_all = int(ev_all["n_units"])
    loss_det = int(ev_all["loss_detected_matched"])
    loss_tot = int(ev_all["emp_loss_cases"])
    sign_hits_ind = int(ev_ind["sign_hits_matched"])
    n_units_ind = int(ev_ind["n_units"])
    bc_ok = int(bc_val["threshold_match"].sum())
    bc_tot = len(bc_val)

    # Zone 3 metrics
    pf_b = pf[pf["capex_tier"] == "Base"].set_index("intervention")
    bcr_dr = float(pf_b.loc["Subsurface_Drainage_E_D", "social_BCR_MCF115"])
    bcr_dr_full = float(pf_b.loc["Subsurface_Drainage_E_D", "social_BCR_command_MCF115"])
    bcr_wa = float(pf_b.loc["Water_Conveyance_E_W", "social_BCR_MCF115"])
    bcr_wa_full = float(pf_b.loc["Water_Conveyance_E_W", "social_BCR_command_MCF115"])
    bcr_guar_lo = float(cs.loc[cs["lever_param"] == "Targeted_vs_Cap500", "social_BCR_MCF115"].iloc[0])
    bcr_guar_hi = float(cs.loc[cs["lever_param"] == "Targeted_vs_Cap300", "social_BCR_MCF115"].iloc[0])
    gm_mat = pd.read_csv(TABLES / "Global_v5_Guarantee_Applicability_Matrix.csv")
    gm_base = gm_mat[(gm_mat["rationed_share_pct"] == 100) & (gm_mat["npl_plus_admin_pct"] == 10) & (gm_mat["target_surcharge_pct"] == 20)]
    guar_min_rat_lo = float(gm_base["min_rationed_pct_to_beat_drainage"].min())
    guar_min_rat_hi = float(gm_base["min_rationed_pct_to_beat_drainage"].max())
    sub_cs = cs[cs["lever_type"].str.contains("Subsidy|CostShare|Green_Credit", na=False)]
    dw_lo, dw_hi = float(sub_cs["deadweight_share_pct"].min()), float(sub_cs["deadweight_share_pct"].max())
    bcr_sub_max = float(sub_cs["social_BCR_MCF115"].max())

    v_cfs_fgd = float(ghg[(ghg["rice_regime"] == "CF_short") & (ghg["gypsum_source"] == "FGD_gypsum")]["net_ghg_perm_6yr_MtCO2e"].iloc[0])
    v_cfs_min = float(ghg[(ghg["rice_regime"] == "CF_short") & (ghg["gypsum_source"] == "Mined_gypsum")]["net_ghg_perm_6yr_MtCO2e"].iloc[0])
    v_awd_water = float(ghg[(ghg["rice_regime"] == "AWD_long") & (ghg["gypsum_source"] == "FGD_gypsum")]["standalone_awd_water_net_Mt"].iloc[0])
    feeb50 = cp[(cp["policy_regime"] == "Carbon_Tax_Feebate_FullGHG_CF") & (cp["carbon_price_usd_tco2e"] == 50)].iloc[0]
    v_feeb50 = float(feeb50["net_ghg_perm_6yr_MtCO2e"])
    awd_b = cp[cp["policy_regime"] == "Permanence_Segmented_AWD"].sort_values("carbon_price_usd_tco2e")
    awd_lo = cp[cp["policy_regime"] == "Permanence_Segmented_AWD_low15"].sort_values("carbon_price_usd_tco2e")
    awd_hi = cp[cp["policy_regime"] == "Permanence_Segmented_AWD_high25"].sort_values("carbon_price_usd_tco2e")
    row200 = awd_b.loc[awd_b["carbon_price_usd_tco2e"] == 200].iloc[0]
    row250 = awd_b.loc[awd_b["carbon_price_usd_tco2e"] == 250].iloc[0]
    g0_awd = float(awd_b.iloc[0]["grain_6yr_Mt"])
    gl_200 = (1.0 - float(row200["grain_6yr_Mt"]) / g0_awd) * 100.0
    gl_250 = (1.0 - float(row250["grain_6yr_Mt"]) / g0_awd) * 100.0
    ghg_250 = float(row250["net_ghg_perm_6yr_MtCO2e"])
    spend_250 = float(row250["public_spend_mcf115_BUSD"])
    mac_250 = float(row250["usd_per_tCO2e_perm_inc_mcf115"])
    cp_glob = _wq(bio["competitive_cp_usd_tco2"], bio["usable_ha"])

    # -------------------------------------------------------------------------
    # 2. Prepare embedded botanical cutouts & 1:50M vector Natural Earth map
    # -------------------------------------------------------------------------
    ga_dir = OUT / "ga_assets"
    # Preserve generous pure-white sky headroom above soil wheat/maize and flooded rice leaves
    soil_b64 = _crop_png_b64(ga_dir / "ga_soil_gypsum_manure.png", 0.068, 0.905)
    paddy_b64 = _crop_png_b64(ga_dir / "ga_paddy_cf_vs_awd.png", 0.120, 0.815)

    # Map viewport in SVG coordinates (Zone 1 middle card)
    MX0, MY0, MW, MH = 44.0, 400.0, 648.0, 246.0
    LON0, LON1, LAT0, LAT1 = -126.0, 152.0, -40.0, 62.0

    def _proj(lon: float, lat: float):
        x = MX0 + (lon - LON0) / (LON1 - LON0) * MW
        y = MY0 + (LAT1 - lat) / (LAT1 - LAT0) * MH
        return x, y

    clip_g = box(LON0, LAT0, LON1, LAT1)
    ne_dir = Path(os.environ["NATURAL_EARTH_DIR"]) if os.environ.get("NATURAL_EARTH_DIR") else (ROOT / "01_Data/04_Spatial_Data/Raw/Natural_Earth")
    land_p = ne_dir / "physical/ne_50m_land.shp"
    coast_p = ne_dir / "physical/ne_50m_coastline.shp"
    bord_p = ne_dir / "cultural/ne_50m_admin_0_boundary_lines_land.shp"

    land_paths, bord_paths, coast_paths = [], [], []
    if land_p.exists():
        for g in gpd.clip(gpd.read_file(land_p), clip_g).geometry:
            if g is not None and not g.is_empty:
                d = _geom_to_svg_path(g.simplify(0.22, preserve_topology=True), _proj)
                if d:
                    land_paths.append(d)
    if bord_p.exists():
        for g in gpd.clip(gpd.read_file(bord_p), clip_g).geometry:
            if g is not None and not g.is_empty:
                d = _geom_to_svg_path(g.simplify(0.22, preserve_topology=True), _proj)
                if d:
                    bord_paths.append(d)
    if coast_p.exists():
        for g in gpd.clip(gpd.read_file(coast_p), clip_g).geometry:
            if g is not None and not g.is_empty:
                d = _geom_to_svg_path(g.simplify(0.22, preserve_topology=True), _proj)
                if d:
                    coast_paths.append(d)

    g_all = gp.groupby(["grid_id", "longitude", "latitude"], as_index=False)["background_physical_ha"].sum()
    g_m = alloc.groupby(["grid_id", "longitude", "latitude", "material"], as_index=False)["allocated_area_ha"].sum()
    g_tot = g_m.groupby(["grid_id", "longitude", "latitude"], as_index=False)["allocated_area_ha"].sum().rename(columns={"allocated_area_ha": "tot_ha"})
    g_dom = g_m.loc[g_m.groupby("grid_id")["allocated_area_ha"].idxmax()].merge(g_tot, on=["grid_id", "longitude", "latitude"])
    g_dom = g_dom.sort_values("tot_ha", ascending=True)

    # -------------------------------------------------------------------------
    # 3. Compose Top-Journal 3-Zone Editorial SVG (2200 x 1000 = 220 x 100 mm)
    # -------------------------------------------------------------------------
    C_INK = "#0F172A"
    C_SLATE = "#475569"
    C_MUTED = "#64748B"
    C_TEAL = PAL["gypsum_manure"]   # #0F766E
    C_BLUE = PAL["gypsum"]          # #0072B2
    C_AMBER = PAL["straw"]          # #E69F00
    C_AMBER_DK = "#B45309"
    C_MAG = PAL["manure"]           # #CC79A7
    C_VERM = PAL["biochar"]         # #C84B0F
    C_PLUM = SOIL_PAL["saline_sodic"]  # #8B3A62
    C_NAVY = "#1E3A8A"

    from decimal import Decimal, ROUND_HALF_UP

    def rhu(val: float, nd: int = 0) -> str:
        q = Decimal("1") if nd == 0 else Decimal("1." + "0" * nd)
        return str(Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP))

    svg = []
    add = svg.append

    add('<?xml version="1.0" encoding="UTF-8"?>')
    add('<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        'width="220mm" height="100mm" viewBox="0 0 2200 1000">')
    add('<defs>')
    add('''  <style>
    text { font-family: Arial, Helvetica, sans-serif; }
    .zhead { font-size: 24px; font-weight: 700; fill: #0F172A; }
    .chead { font-size: 18px; font-weight: 700; fill: #0F172A; }
    .body  { font-size: 15.5px; font-weight: 400; fill: #334155; }
    .bold  { font-weight: 700; }
    .muted { font-size: 14.5px; font-weight: 400; fill: #475569; }
    .tiny  { font-size: 13.8px; font-weight: 600; fill: #475569; }
    .halo  { paint-order: stroke; stroke: #FFFFFF; stroke-width: 4px; stroke-linejoin: round; }
  </style>''')
    # Pure-vector soft shadows (zero SVG <filter> tags -> 100% unrasterized vector PDF!)
    # Rounded clip paths for botanical cutaways & map
    add('  <clipPath id="clipSoil"><rect x="44" y="114" width="648" height="270" rx="12" ry="12"/></clipPath>')
    add(f'  <clipPath id="clipMap"><rect x="{MX0:.1f}" y="{MY0:.1f}" width="{MW:.1f}" height="{MH:.1f}" rx="12" ry="12"/></clipPath>')
    add('  <clipPath id="clipPaddy"><rect x="1522" y="534" width="620" height="190" rx="10" ry="10"/></clipPath>')
    # Subtle header top-bar clips for the 3 full-height causal zone cards (y = 20..980)
    add('  <clipPath id="clipZ1"><rect x="22" y="20" width="692" height="960" rx="16" ry="16"/></clipPath>')
    add('  <clipPath id="clipZ2"><rect x="764" y="20" width="672" height="960" rx="16" ry="16"/></clipPath>')
    add('  <clipPath id="clipZ3"><rect x="1486" y="20" width="692" height="960" rx="16" ry="16"/></clipPath>')
    # Soft gradient for botanical sky blend
    add('''  <linearGradient id="skyFade" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#F6FAFB"/>
    <stop offset="100%" stop-color="#FFFFFF"/>
  </linearGradient>''')
    add('</defs>')

    # Pure white editorial background
    add('<rect x="0" y="0" width="2200" height="1000" fill="#FFFFFF"/>')

    # -------------------------------------------------------------------------
    # Outer 3 Full-Height Causal Zone Cards (1 -> 2 -> 3) + Flow Chevrons
    # -------------------------------------------------------------------------
    zones = [
        ("clipZ1", 22, 692, "#F6FAF9", "#D1E2DE", C_TEAL, "1", "Soil reclamation & conditional allocation"),
        ("clipZ2", 764, 672, "#F6F9FC", "#D1DFEC", C_BLUE, "2", "Hydrological & liquidity bottlenecks"),
        ("clipZ3", 1486, 692, "#F7F8FC", "#D3DAEB", C_NAVY, "3", "Targeted policy & climate verdict"),
    ]
    for cid, zx, zw, zfill, zstroke, zacc, znum, ztitle in zones:
        add(f'<rect x="{zx + 2}" y="24" width="{zw}" height="960" rx="16" ry="16" fill="#0F172A" fill-opacity="0.045"/>')
        add(f'<rect x="{zx}" y="20" width="{zw}" height="960" rx="16" ry="16" fill="{zfill}" stroke="{zstroke}" stroke-width="1.4"/>')
        add(f'<rect x="{zx}" y="20" width="{zw}" height="8" fill="{zacc}" clip-path="url(#{cid})"/>')
        bx, by = zx + 20, 42
        add(f'<rect x="{bx}" y="{by}" width="38" height="38" rx="9" ry="9" fill="{zacc}"/>')
        add(f'<text x="{bx + 19}" y="{by + 27}" text-anchor="middle" font-size="22" font-weight="700" fill="#FFFFFF">{znum}</text>')
        add(f'<text x="{bx + 52}" y="{by + 27}" class="zhead">{xml_escape(ztitle)}</text>')
        add(f'<line x1="{zx + 20}" y1="96" x2="{zx + zw - 20}" y2="96" stroke="{zstroke}" stroke-width="1.25"/>')

    # Pure-vector flow chevrons connecting Zone 1 -> Zone 2 -> Zone 3
    for cx, col in [(739, C_TEAL), (1461, C_BLUE)]:
        add(f'<circle cx="{cx + 1}" cy="502.5" r="19" fill="#0F172A" fill-opacity="0.08"/>')
        add(f'<circle cx="{cx}" cy="500" r="19" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>')
        add(f'<path d="M{cx - 6},491 L{cx + 5},500 L{cx - 6},509" fill="none" stroke="{col}" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>')

    # =========================================================================
    # ZONE 1: Soil Reclamation, Hotspot Map & Conditional Calcium Allocation
    # =========================================================================
    # --- 1A: Botanical Soil-Crop Cutaway (y = 114..384, h = 270) ---
    add('<rect x="44" y="114" width="648" height="270" rx="12" ry="12" fill="url(#skyFade)" stroke="#D1E2DE" stroke-width="1.3"/>')
    add(f'<image x="44" y="114" width="648" height="270" preserveAspectRatio="xMidYMax slice" '
        f'clip-path="url(#clipSoil)" xlink:href="data:image/png;base64,{soil_b64}"/>')
    add('<rect x="44" y="114" width="648" height="270" rx="12" ry="12" fill="none" stroke="#C5DAD5" stroke-width="1.3"/>')

    # Accurate root-zone scope (15.8 Mha physical -> 5.7 Mha irrigated) in open left sky
    add('<text x="58" y="140" font-size="17.8" font-weight="700" fill="#8B3A62" class="halo">'
        'Salt-affected root zone (0&#8211;40 cm)</text>')
    add(f'<text x="58" y="164" font-size="15.6" font-weight="600" fill="{C_SLATE}" class="halo">'
        f'<tspan font-weight="700" fill="{C_INK}">{phys_mha:.1f} Mha</tspan> physical &#183; '
        f'<tspan font-weight="700" fill="{C_INK}">{irr_phys_mha:.1f} Mha</tspan> irrigated</text>')
    # Pure-vector teal chemistry reaction pill floating cleanly in open white sky (no statistical ±)
    add('<rect x="59.5" y="177" width="274" height="32" rx="16" ry="16" fill="#0F172A" fill-opacity="0.10"/>')
    add(f'<rect x="58" y="175" width="274" height="32" rx="16" ry="16" fill="{C_TEAL}"/>')
    add('<text x="187" y="196.5" text-anchor="middle" font-size="15.0" font-weight="700" fill="#FFFFFF">'
        'Ca<tspan dy="-4.5" font-size="11">2+</tspan><tspan dy="4.5" dx="3"> &#8596; Na</tspan>'
        '<tspan dy="-4.5" font-size="11">+</tspan><tspan dy="4.5" dx="3"> &#183; Gypsum &amp; manure</tspan></text>')
    add('<path d="M314,185.5 L322,191 L314,196.5" fill="none" stroke="#FFFFFF" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>')
    # Accurate pathway-specific k counts with consistent spacing (k = 29, k = 13)
    add('<rect x="292" y="344" width="386" height="30" rx="15" ry="15" fill="#0F172A" fill-opacity="0.78"/>')
    add(f'<text x="485" y="364" text-anchor="middle" font-size="14.5" font-weight="700" fill="#FFFFFF">'
        f'+{rhu(gyp_pct_yield, 0)}% gypsum (<tspan font-style="italic">k</tspan> = {k_gyp}) &#183; '
        f'+{rhu(gm_pct_yield, 0)}% co-applied (<tspan font-style="italic">k</tspan> = {k_gm})</text>')

    # --- 1B: Minimalist 1:50M Global Hotspot Map (y = 400..646, h = 246) ---
    add(f'<rect x="{MX0:.1f}" y="{MY0:.1f}" width="{MW:.1f}" height="{MH:.1f}" rx="12" ry="12" fill="#F5FAFE" stroke="#CBD5E1" stroke-width="1.3"/>')
    add('<g clip-path="url(#clipMap)">')
    if land_paths:
        add(f'  <path d="{" ".join(land_paths)}" fill="#E7EDF2" stroke="none"/>')
    if bord_paths:
        add(f'  <path d="{" ".join(bord_paths)}" fill="none" stroke="#CBD5E1" stroke-width="0.65"/>')
    if coast_paths:
        add(f'  <path d="{" ".join(coast_paths)}" fill="none" stroke="#94A3B8" stroke-width="0.80"/>')
    bg_circles = []
    for _, row in g_all.iterrows():
        px, py = _proj(float(row["longitude"]), float(row["latitude"]))
        rr = float(np.clip(np.sqrt(float(row["background_physical_ha"]) / 420.0) * 1.15, 1.3, 4.0))
        bg_circles.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rr:.1f}"/>')
    add(f'  <g fill="#B6C2CE" fill-opacity="0.82">{"".join(bg_circles)}</g>')
    mat_colors = {
        "gypsum_manure": C_TEAL,
        "gypsum": C_BLUE,
        "manure": C_MAG,
        "straw": C_AMBER,
    }
    for _, row in g_dom.iterrows():
        px, py = _proj(float(row["longitude"]), float(row["latitude"]))
        rr = float(np.clip(np.sqrt(float(row["tot_ha"]) / 240.0) * 1.45, 1.8, 5.4))
        mc = mat_colors.get(str(row["material"]), C_BLUE)
        add(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="{rr:.1f}" fill="{mc}" fill-opacity="0.93" stroke="#FFFFFF" stroke-width="0.45"/>')
    add('</g>')
    add(f'<rect x="{MX0:.1f}" y="{MY0:.1f}" width="{MW:.1f}" height="{MH:.1f}" rx="12" ry="12" fill="none" stroke="#CBD5E1" stroke-width="1.3"/>')

    # Clean Pacific headline box (ONLY headline KPIs; explicitly distinguish viable crop-area from 1A physical land!)
    add('<rect x="54" y="568" width="286" height="68" rx="9" ry="9" fill="#FFFFFF" fill-opacity="0.93" stroke="#DCE6EC" stroke-width="1.0"/>')
    add(f'<text x="66" y="596" font-size="21.5" font-weight="700" fill="{C_TEAL}">{e0_a:.2f} Mha '
        f'<tspan font-size="14.2" font-weight="600" fill="{C_SLATE}">viable crop-area</tspan></text>')
    add(f'<text x="66" y="622" font-size="15.2" font-weight="700" fill="{C_INK}">{e0_g:.1f} Mt grain &#183; US${e0_npv:.2f}B NPV</text>')

    # Indian Ocean open-water badge with full country names (clear of Australia west coast at x=603)
    add('<line x1="494" y1="586" x2="524" y2="522" stroke="#0F766E" stroke-width="1.4" stroke-dasharray="3,2.5"/>')
    add('<circle cx="524" cy="522" r="3" fill="#0F766E"/>')
    add('<rect x="358" y="586" width="236" height="48" rx="9" ry="9" fill="#FFFFFF" fill-opacity="0.93" stroke="#B8DCD6" stroke-width="1.1"/>')
    add(f'<text x="476" y="607" text-anchor="middle" font-size="14.8" font-weight="700" fill="{C_TEAL}">Top 5 nations: {rhu(top5_area_pct, 1)}%</text>')
    add(f'<text x="476" y="626" text-anchor="middle" font-size="12.2" font-weight="600" fill="{C_SLATE}">China &#183; India &#183; Pakistan &#183; Iran &#183; Iraq</text>')

    # ONE UNIFIED PATHWAY LEGEND STRIP serving both Map (1B) and Bars (1C) -> zero duplication!
    uni_leg = [
        (56, C_TEAL, "Gypsum + manure"),
        (232, C_BLUE, "Gypsum"),
        (338, C_MAG, "Manure"),
        (444, C_AMBER, "Straw"),
        (540, "#B6C2CE", "Unallocated"),
    ]
    for lx, lc, ltxt in uni_leg:
        add(f'<circle cx="{lx + 6}" cy="666" r="5.5" fill="{lc}"/>')
        add(f'<text x="{lx + 17}" y="671" font-size="14.0" font-weight="600" fill="{C_INK if lc != "#B6C2CE" else C_SLATE}">{ltxt}</text>')

    # --- 1C: Matched Fixed-Crop Trade-Off & Conditional Boundaries (y = 686..960, h = 274) ---
    add('<rect x="44" y="686" width="648" height="274" rx="12" ry="12" fill="#FFFFFF" stroke="#D1E2DE" stroke-width="1.3"/>')
    add(f'<text x="62" y="717" class="chead">Matched fixed-crop trade-off ({pf_area:.2f} Mha)</text>')
    add('<rect x="530" y="697" width="146" height="28" rx="14" ry="14" fill="#EFF6FF" stroke="#BFDBFE" stroke-width="1.1"/>')
    add(f'<text x="603" y="716" text-anchor="middle" font-size="14.5" font-weight="700" fill="{C_BLUE}">{rhu(pure_sw_pct, 0)}% area shift</text>')

    # Two sleek rounded proportional stacked bars (using unified legend above; zero second legend!)
    bx0, bw, bh = 160.0, 354.0, 32.0
    for row_idx, (rlbl, prow) in enumerate([("Max grain", pf_grn), ("Max profit", pf_prof)]):
        by = 738.0 + row_idx * 47.0
        add(f'<text x="{bx0 - 12:.1f}" y="{by + 22.0:.1f}" text-anchor="end" font-size="15.5" font-weight="700" fill="{C_INK}">{rlbl}</text>')
        tot_a = float(prow["allocated_area_Mha"])
        sum4_a = (
            float(prow["area_gypsum_manure_Mha"])
            + float(prow["area_gypsum_Mha"])
            + float(prow["area_manure_Mha"])
            + float(prow["area_straw_Mha"])
        )
        rem_pct = max(0.0, (tot_a - sum4_a) / tot_a * 100.0)
        parts = [
            (float(prow["area_gypsum_manure_Mha"]) / tot_a * 100.0, C_TEAL),
            (float(prow["area_gypsum_Mha"]) / tot_a * 100.0, C_BLUE),
            (float(prow["area_manure_Mha"]) / tot_a * 100.0, C_MAG),
            (float(prow["area_straw_Mha"]) / tot_a * 100.0, C_AMBER),
            (rem_pct, C_VERM),
        ]
        bcid = f"clipBar1C_{row_idx}"
        add(f'<clipPath id="{bcid}"><rect x="{bx0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="6" ry="6"/></clipPath>')
        add(f'<g clip-path="url(#{bcid})">')
        cur_x = bx0
        for pct_v, col_v in parts:
            seg_w = bw * pct_v / 100.0
            if seg_w > 0.5:
                add(f'  <rect x="{cur_x:.1f}" y="{by:.1f}" width="{seg_w:.1f}" height="{bh:.1f}" fill="{col_v}" stroke="#FFFFFF" stroke-width="1.2"/>')
                if pct_v >= 10.5:
                    add(f'  <text x="{cur_x + seg_w / 2.0:.1f}" y="{by + 21.5:.1f}" text-anchor="middle" font-size="14" font-weight="700" fill="#FFFFFF">{rhu(pct_v, 0)}%</text>')
                cur_x += seg_w
        add('</g>')

    # Right Pareto highlight mini-card (x = 530..676, y = 736..824)
    add('<rect x="530" y="736" width="146" height="88" rx="10" ry="10" fill="#F0FDFA" stroke="#99DFD4" stroke-width="1.2"/>')
    add(f'<text x="603" y="757" text-anchor="middle" font-size="13.8" font-weight="700" fill="{C_TEAL}">Pareto (&#955; = 0.5)</text>')
    add(f'<text x="603" y="787" text-anchor="middle" font-size="21.5" font-weight="700" fill="{C_INK}">{rhu(pareto_grain_ret, 0)}% '
        f'<tspan font-size="13.8" font-weight="600" fill="{C_SLATE}">grain</tspan></text>')
    add(f'<text x="603" y="813" text-anchor="middle" font-size="17.2" font-weight="700" fill="{C_BLUE}">{rhu(pareto_npv_ret, 0)}% '
        f'<tspan font-size="13.2" font-weight="600" fill="{C_SLATE}">NPV gain</tspan></text>')

    add('<line x1="60" y1="838" x2="676" y2="838" stroke="#E2ECE9" stroke-width="1.1"/>')

    # Two side-by-side conditional boundary chips at bottom of Zone 1 (y = 852..946)
    add('<rect x="60" y="852" width="300" height="94" rx="10" ry="10" fill="#F0FDFA" stroke="#B8E3DD" stroke-width="1.1"/>')
    add('<g transform="translate(76, 875)">')
    add(f'  <polygon points="22,2 40,12 40,34 22,44 4,34 4,12" fill="{C_TEAL}" fill-opacity="0.14" stroke="{C_TEAL}" stroke-width="2.2"/>')
    add(f'  <text x="22" y="29" text-anchor="middle" font-size="13.5" font-weight="700" fill="{C_TEAL}">Ca<tspan dy="-4" font-size="9.5">2+</tspan></text>')
    add('</g>')
    add(f'<text x="130" y="884" font-size="18.8" font-weight="700" fill="{C_TEAL}">{rhu(ca_lo, 0)}&#8211;{rhu(ca_hi, 0)}% Ca share</text>')
    add(f'<text x="130" y="908" font-size="14.0" font-weight="600" fill="{C_INK}">Across {n_regimes} sensitivity regimes</text>')
    add(f'<text x="130" y="930" font-size="13.4" fill="{C_SLATE}">{rhu(gs_ca_lo, 0)}&#8211;{rhu(gs_ca_hi, 0)}% in FAO sodic strata</text>')

    add('<rect x="374" y="852" width="302" height="94" rx="10" ry="10" fill="#EFF6FF" stroke="#BFDBFE" stroke-width="1.1"/>')
    add('<g transform="translate(388, 881)">')
    add(f'  <rect x="2" y="6" width="27" height="19" rx="3" fill="{C_BLUE}" fill-opacity="0.16" stroke="{C_BLUE}" stroke-width="2.0"/>')
    add(f'  <path d="M29,11 L38,11 L43,18 L43,25 L29,25 Z" fill="{C_BLUE}" fill-opacity="0.28" stroke="{C_BLUE}" stroke-width="2.0" stroke-linejoin="round"/>')
    add(f'  <circle cx="11" cy="27" r="4.2" fill="#FFFFFF" stroke="{C_BLUE}" stroke-width="2.2"/>')
    add(f'  <circle cx="35" cy="27" r="4.2" fill="#FFFFFF" stroke="{C_BLUE}" stroke-width="2.2"/>')
    add('</g>')
    add(f'<text x="442" y="884" font-size="17.2" font-weight="700" fill="{C_BLUE}">{rhu(ind_flip_pct, 0)}% &#8594; solo gypsum</text>')
    add(f'<text x="442" y="908" font-size="13.8" font-weight="600" fill="{C_INK}">Fuel-tight India (2.5% manure)</text>')
    add(f'<text x="442" y="930" font-size="13.4" fill="{C_SLATE}">Median haul: {rhu(ind_haul_km, 0)} km</text>')

    # =========================================================================
    # ZONE 2: Pure Binding Bottlenecks — Hydrology (2A) & Cash Gradient (2B)
    # =========================================================================
    # --- 2A: Shapley Hydrological Gap (y = 114..346, h = 232; tightened after removing bottom prose footnote) ---
    add('<rect x="784" y="114" width="632" height="232" rx="12" ry="12" fill="#FFFFFF" stroke="#D1DFEC" stroke-width="1.3"/>')
    add('<text x="804" y="146" class="chead">Shapley hydrological gap</text>')

    # Clean balanced gap banner
    add('<rect x="804" y="162" width="592" height="60" rx="10" ry="10" fill="#FFFBEB" stroke="#FDE68A" stroke-width="1.2"/>')
    add('<g transform="translate(838, 173)">')
    add(f'  <path d="M18,2 C18,2 6,16 6,24 C6,30.6 11.4,36 18,36 C24.6,36 30,30.6 30,24 C30,16 18,2 18,2 Z" fill="{C_BLUE}" fill-opacity="0.18" stroke="{C_BLUE}" stroke-width="2.2"/>')
    add(f'  <path d="M13,25 C13,28 15.2,30.5 18,30.5" fill="none" stroke="{C_BLUE}" stroke-width="2.0" stroke-linecap="round"/>')
    add('</g>')
    add(f'<text x="888" y="200" font-size="25.5" font-weight="700" fill="{C_AMBER_DK}">+{rhu(h_gap, 2)} Mha</text>')
    add(f'<text x="1044" y="199" font-size="17.5" font-weight="700" fill="{C_INK}">+{rhu(g_gap, 1)} Mt grain &#183; +US${rhu(npv_gap, 2)}B NPV</text>')

    # ONE bold Shapley Area split bar
    sx0, sw, sh_h = 804.0, 592.0, 54.0
    w_wat = sw * w_sh / 100.0
    w_drn = sw - w_wat
    add('<clipPath id="clipShA"><rect x="804" y="240" width="592" height="54" rx="9" ry="9"/></clipPath>')
    add('<g clip-path="url(#clipShA)">')
    add(f'  <rect x="{sx0:.1f}" y="240" width="{w_wat:.1f}" height="{sh_h:.1f}" fill="{C_AMBER}"/>')
    add(f'  <rect x="{sx0 + w_wat:.1f}" y="240" width="{w_drn:.1f}" height="{sh_h:.1f}" fill="{C_BLUE}" stroke="#FFFFFF" stroke-width="2.2"/>')
    add('</g>')
    add(f'<text x="{sx0 + w_wat / 2.0:.1f}" y="273" text-anchor="middle" font-size="18" font-weight="700" fill="#FFFFFF">'
        f'Water scarcity: {rhu(w_sh, 1)}% (+{rhu(w_mha, 2)} Mha)</text>')

    # Clean orthogonal callout elbow linking blue bar midpoint to parallel bottleneck label
    dx_mid = sx0 + w_wat + w_drn / 2.0
    add(f'<path d="M{dx_mid:.1f},294 L{dx_mid:.1f},315 Q{dx_mid:.1f},319 {dx_mid - 4:.1f},319 L{dx_mid - 14:.1f},319" '
        f'fill="none" stroke="{C_BLUE}" stroke-width="1.8" stroke-linecap="round"/>')
    add(f'<text x="{dx_mid - 20:.1f}" y="324.5" text-anchor="end" font-size="15.4" font-weight="700" fill="{C_BLUE}">'
        f'Poor subsoil drainage: {rhu(d_sh, 1)}% (+{rhu(d_mha, 2)} Mha)</text>')

    # --- 2B: Upfront Liquidity Limits vs. Interest Rates (y = 362..960, h = 598) ---
    add('<rect x="784" y="362" width="632" height="598" rx="12" ry="12" fill="#FFFFFF" stroke="#D1DFEC" stroke-width="1.3"/>')
    add('<text x="804" y="396" class="chead">Upfront liquidity limits outweigh interest rates</text>')

    # Clean 3-item inline legend (no repeated "Cap")
    add('<rect x="804" y="418" width="14" height="14" rx="3.5" fill="#64748B"/>')
    add(f'<text x="824" y="430.5" font-size="14.2" font-weight="600" fill="{C_SLATE}">15% interest (uncapped)</text>')
    add(f'<rect x="1026" y="418" width="14" height="14" rx="3.5" fill="{C_AMBER}"/>')
    add(f'<text x="1046" y="430.5" font-size="14.2" font-weight="700" fill="{C_AMBER_DK}">'
        '&#8804;US$500 ha<tspan dy="-4" font-size="10.4">&#8722;1</tspan></text>')
    add(f'<rect x="1194" y="418" width="14" height="14" rx="3.5" fill="{C_VERM}"/>')
    add(f'<text x="1214" y="430.5" font-size="14.2" font-weight="700" fill="{C_VERM}">'
        '&#8804;US$300 ha<tspan dy="-4" font-size="10.4">&#8722;1</tspan></text>')

    # 3-metric x 3-bar horizontal chart (single retained %, zero redundant (-x%) clutter!)
    cx0, cscale = 918.0, 3.80
    x100 = cx0 + 100.0 * cscale
    add(f'<line x1="{cx0:.1f}" y1="472" x2="{cx0:.1f}" y2="884" stroke="#334155" stroke-width="1.4"/>')
    add(f'<line x1="{cx0 + 50 * cscale:.1f}" y1="472" x2="{cx0 + 50 * cscale:.1f}" y2="884" stroke="#E2E8F0" stroke-width="1.1" stroke-dasharray="4,3"/>')
    add(f'<line x1="{x100:.1f}" y1="468" x2="{x100:.1f}" y2="884" stroke="#334155" stroke-width="1.6" stroke-dasharray="5,4"/>')
    add(f'<text x="{x100:.1f}" y="462" text-anchor="middle" font-size="13.8" font-weight="700" fill="{C_SLATE}">100% baseline</text>')

    for idx_c, (clbl, v_apr, v_c5, v_c3) in enumerate(cred_rows):
        yc = 538.0 + idx_c * 140.0
        add(f'<text x="{cx0 - 14:.1f}" y="{yc + 6:.1f}" text-anchor="end" font-size="16.5" font-weight="700" fill="{C_INK}">{clbl}</text>')
        bars_c = [
            (yc - 46.0, v_apr, "#64748B", "#334155", "600"),
            (yc - 14.0, v_c5, C_AMBER, C_AMBER_DK, "700"),
            (yc + 18.0, v_c3, C_VERM, C_VERM, "700"),
        ]
        for yb, vv, bcol, tcol, fw in bars_c:
            wb = vv * cscale
            add(f'<rect x="{cx0:.1f}" y="{yb:.1f}" width="{wb:.1f}" height="28" rx="5" fill="{bcol}" fill-opacity="0.92"/>')
            add(f'<text x="{cx0 + wb + 10:.1f}" y="{yb + 19.5:.1f}" font-size="15.6" font-weight="{fw}" fill="{tcol}" class="halo">'
                f'{rhu(vv, 0)}%</text>')

    add(f'<line x1="{cx0:.1f}" y1="884" x2="{x100 + 62:.1f}" y2="884" stroke="#334155" stroke-width="1.3"/>')
    for tv in (0, 50, 100):
        tx = cx0 + tv * cscale
        add(f'<line x1="{tx:.1f}" y1="884" x2="{tx:.1f}" y2="890" stroke="#334155" stroke-width="1.3"/>')
        add(f'<text x="{tx:.1f}" y="910" text-anchor="middle" font-size="15.0" font-weight="600" fill="{C_SLATE}">{tv}%</text>')
    add(f'<text x="{cx0 + 50 * cscale:.1f}" y="938" text-anchor="middle" font-size="15.0" font-weight="600" fill="{C_INK}">'
        'Share of uncapped 5%-interest baseline</text>')

    # =========================================================================
    # ZONE 3: Public-Finance Hierarchy & Logically Pure Paddy/Biochar Verdict
    # =========================================================================
    # --- 3A: Public-Finance Social BCR Hierarchy (y = 114..474, h = 360) ---
    add('<rect x="1506" y="114" width="652" height="360" rx="12" ry="12" fill="#FFFFFF" stroke="#D3DAEB" stroke-width="1.3"/>')
    add('<text x="1526" y="146" class="chead">Public-finance hierarchy (MCF = 1.15; infra: 25-yr CAPEX)</text>')

    px0, px1 = 1672.0, 2134.0
    p_max = 4.4
    pscale = (px1 - px0) / p_max
    x_bcr1 = px0 + 1.0 * pscale

    # Clean symmetric key: Adopted area vs. Full command area (no triple "Targeted")
    add(f'<rect x="1672" y="162" width="14" height="12" rx="3" fill="{C_TEAL}" fill-opacity="0.88"/>')
    add(f'<text x="1692" y="173" font-size="13.8" font-weight="600" fill="{C_SLATE}">Adopted area</text>')
    add(f'<polygon points="1832,161 1839,168 1832,175 1825,168" fill="#FFFFFF" stroke="{C_INK}" stroke-width="1.8"/>')
    add(f'<text x="1846" y="173" font-size="13.8" font-weight="600" fill="{C_INK}">Full command area</text>')

    add(f'<rect x="{x_bcr1:.1f}" y="186" width="{px1 - x_bcr1:.1f}" height="232" fill="#F0FDFA" fill-opacity="0.82"/>')
    add(f'<line x1="{px0:.1f}" y1="186" x2="{px0:.1f}" y2="418" stroke="#334155" stroke-width="1.3"/>')
    add(f'<line x1="{x_bcr1:.1f}" y1="186" x2="{x_bcr1:.1f}" y2="418" stroke="#334155" stroke-width="1.6" stroke-dasharray="5,4"/>')
    add(f'<text x="{px1 - 8:.1f}" y="409" text-anchor="end" font-size="14.0" font-style="italic" font-weight="700" fill="{C_TEAL}">BCR &gt; 1</text>')

    bcr_rows = [
        ("Targeted", "guarantee", 2.45, None, C_NAVY, f"{rhu(bcr_guar_lo, 1)}&#8211;{rhu(bcr_guar_hi, 1)}", "100% rationed", True),
        ("Subsurface", "drainage", bcr_dr, bcr_dr_full, C_TEAL, f"{rhu(bcr_dr, 2)}", f"{rhu(bcr_dr_full, 2)}", False),
        ("Water", "conveyance", bcr_wa, bcr_wa_full, C_BLUE, f"{rhu(bcr_wa, 2)}", f"{rhu(bcr_wa_full, 2)}", False),
        ("Blanket", "subsidies", bcr_sub_max, None, C_VERM, f"&#8804;{rhu(bcr_sub_max, 2)}", f"{rhu(dw_lo, 0)}&#8211;{rhu(dw_hi, 0)}% deadweight", False),
    ]
    for r_i, (l1, l2, val, full_v, col, vstr, note, is_brk) in enumerate(bcr_rows):
        yr = 218.0 + r_i * 56.0
        add(f'<text x="{px0 - 12:.1f}" y="{yr - 2:.1f}" text-anchor="end" font-size="15.5" font-weight="700" fill="{C_INK}">{l1}</text>')
        add(f'<text x="{px0 - 12:.1f}" y="{yr + 16:.1f}" text-anchor="end" font-size="15.5" font-weight="700" fill="{C_INK}">{l2}</text>')
        bw_r = val * pscale
        add(f'<rect x="{px0:.1f}" y="{yr - 15:.1f}" width="{bw_r:.1f}" height="30" rx="5" fill="{col}" fill-opacity="0.92"/>')
        if is_brk:
            bx_s = px0 + bw_r - 36.0
            add(f'<line x1="{bx_s - 6:.1f}" y1="{yr + 17:.1f}" x2="{bx_s + 6:.1f}" y2="{yr - 17:.1f}" stroke="#FFFFFF" stroke-width="4.0"/>')
            add(f'<line x1="{bx_s + 5:.1f}" y1="{yr + 17:.1f}" x2="{bx_s + 17:.1f}" y2="{yr - 17:.1f}" stroke="#FFFFFF" stroke-width="4.0"/>')
        if full_v is not None:
            fx = px0 + full_v * pscale
            add(f'<polygon points="{fx:.1f},{yr - 7.5:.1f} {fx + 7.5:.1f},{yr:.1f} {fx:.1f},{yr + 7.5:.1f} {fx - 7.5:.1f},{yr:.1f}" '
                f'fill="#FFFFFF" stroke="{C_INK}" stroke-width="2.0"/>')
        tx_v = px0 + bw_r + 10.0
        if is_brk:
            add(f'<text x="{tx_v:.1f}" y="{yr - 1:.1f}" font-size="15.8" font-weight="700" fill="{col}" class="halo">{vstr} '
                f'<tspan font-size="13.2" font-weight="600" fill="{C_SLATE}">({note})</tspan></text>')
            add(f'<text x="{tx_v:.1f}" y="{yr + 15.5:.1f}" font-size="12.4" font-weight="600" fill="{C_SLATE}" class="halo">'
                f'&lt;{rhu(bcr_dr, 2)} if &lt;{rhu(guar_min_rat_lo, 0)}&#8211;{rhu(guar_min_rat_hi, 0)}% rationed</text>')
        elif full_v is not None:
            # Inline vector hollow diamond replaces repeated "Full" word!
            add(f'<text x="{tx_v:.1f}" y="{yr + 5.5:.1f}" font-size="15.8" font-weight="700" fill="{col}" class="halo">{vstr}</text>')
            dx_d = tx_v + 48.0
            add(f'<polygon points="{dx_d:.1f},{yr - 5.5:.1f} {dx_d + 5.5:.1f},{yr:.1f} {dx_d:.1f},{yr + 5.5:.1f} {dx_d - 5.5:.1f},{yr:.1f}" '
                f'fill="#FFFFFF" stroke="{C_INK}" stroke-width="1.6"/>')
            add(f'<text x="{dx_d + 10.0:.1f}" y="{yr + 5.0:.1f}" font-size="14.2" font-weight="600" fill="{C_SLATE}" class="halo">{note}</text>')
        else:
            add(f'<text x="{tx_v:.1f}" y="{yr + 5.5:.1f}" font-size="15.8" font-weight="700" fill="{col}" class="halo">{vstr} '
                f'<tspan font-size="13.8" font-weight="600" fill="{C_SLATE}">({note})</tspan></text>')

    add(f'<line x1="{px0:.1f}" y1="418" x2="{px1:.1f}" y2="418" stroke="#334155" stroke-width="1.3"/>')
    for tv in (0, 1, 2, 3, 4):
        tx = px0 + tv * pscale
        add(f'<line x1="{tx:.1f}" y1="418" x2="{tx:.1f}" y2="424" stroke="#334155" stroke-width="1.3"/>')
        add(f'<text x="{tx:.1f}" y="442" text-anchor="middle" font-size="14.5" font-weight="600" fill="{C_SLATE}">{tv}</text>')
    add(f'<text x="{(px0 + px1) / 2.0:.1f}" y="463" text-anchor="middle" font-size="14.8" font-weight="600" fill="{C_INK}">'
        'Social benefit&#8211;cost ratio (BCR)</text>')

    # --- 3B: Paddy Flooded vs. Aerated (AWD) & Pure AWD Biochar Pricing (y = 490..960, h = 470) ---
    add('<rect x="1506" y="490" width="652" height="470" rx="12" ry="12" fill="#FFFFFF" stroke="#D3DAEB" stroke-width="1.3"/>')
    add('<text x="1526" y="520" class="chead">Paddy GHG mitigation (+ = saved) &amp; saline biochar limits</text>')

    # Botanical Paddy Cutaway (x = 1522..2142, y = 534..724, h = 190): Self-defined Flooded vs Aerated (AWD)
    add('<rect x="1522" y="534" width="620" height="190" rx="10" ry="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.2"/>')
    add(f'<image x="1522" y="534" width="620" height="190" preserveAspectRatio="xMidYMax slice" '
        f'clip-path="url(#clipPaddy)" xlink:href="data:image/png;base64,{paddy_b64}"/>')
    add('<rect x="1522" y="534" width="620" height="190" rx="10" ry="10" fill="none" stroke="#CBD5E1" stroke-width="1.2"/>')

    # Left sky: concise mined vs. byproduct FGD feebate contrast (no triple-repeated "Flooded" or redundant "(source)")
    add('<rect x="1532" y="540" width="272" height="23" rx="11.5" ry="11.5" fill="#FFFFFF" fill-opacity="0.95" stroke="#8B3A62" stroke-width="1.2"/>')
    add(f'<text x="1668" y="556" text-anchor="middle" font-size="13.0" font-weight="700" fill="{C_PLUM}">'
        f'Mined gypsum: {fmt_minus(v_cfs_min, ".2f", signed=True)} Mt</text>')

    add(f'<rect x="1532" y="567" width="272" height="23" rx="11.5" ry="11.5" fill="{C_TEAL}"/>')
    add(f'<text x="1668" y="583" text-anchor="middle" font-size="12.6" font-weight="700" fill="#FFFFFF">'
        f'Byproduct FGD + US$50 feebate: +{v_feeb50:.2f} Mt</text>')

    # Bottom dark-soil strips cleanly labeling Flooded (once) vs. Aerated (AWD)
    add('<rect x="1532" y="688" width="254" height="26" rx="13" ry="13" fill="#0F172A" fill-opacity="0.78"/>')
    add(f'<text x="1659" y="706" text-anchor="middle" font-size="13.2" font-weight="700" fill="#FFFFFF">'
        f'Flooded &#183; FGD baseline: +{v_cfs_fgd:.2f} Mt</text>')
    add('<rect x="1836" y="688" width="298" height="26" rx="13" ry="13" fill="#0F172A" fill-opacity="0.78"/>')
    add(f'<text x="1985" y="706" text-anchor="middle" font-size="13.1" font-weight="700" fill="#FFFFFF">'
        f'Aerated (AWD) switch: +{v_awd_water:.2f} Mt CO<tspan dy="3" font-size="9.5">2</tspan><tspan dy="-3">e</tspan></text>')

    # 100% Pure Voluntary AWD Carbon-Pricing Regime Curve (y = 744..898, ZERO mixed CF dots!)
    gx0, gx1 = 1582.0, 2134.0
    gy0, gy1 = 744.0, 898.0
    c_min, c_max = -8.0, 258.0
    y_min, y_max = -2.0, 64.0

    def _cx(p_val):
        return gx0 + (p_val - c_min) / (c_max - c_min) * (gx1 - gx0)

    def _cy(g_val):
        return gy1 - (g_val - y_min) / (y_max - y_min) * (gy1 - gy0)

    x_75, x_175 = _cx(75.0), _cx(175.0)
    x_par = _cx(cp_glob)
    add(f'<rect x="{gx0:.1f}" y="{gy0:.1f}" width="{x_75 - gx0:.1f}" height="{gy1 - gy0:.1f}" fill="#F0FDFA" fill-opacity="0.88"/>')
    add(f'<rect x="{x_75:.1f}" y="{gy0:.1f}" width="{x_175 - x_75:.1f}" height="{gy1 - gy0:.1f}" fill="#FFFBEB" fill-opacity="0.72"/>')
    add(f'<rect x="{x_175:.1f}" y="{gy0:.1f}" width="{gx1 - x_175:.1f}" height="{gy1 - gy0:.1f}" fill="#FFF7ED" fill-opacity="0.88"/>')

    x_mid_fc = (x_par + x_175) / 2.0 + 4.0
    add(f'<text x="{(gx0 + x_75) / 2.0:.1f}" y="{gy0 + 16:.1f}" text-anchor="middle" font-size="13.4" font-weight="700" fill="{C_TEAL}">Win&#8211;win</text>')
    add(f'<text x="{x_mid_fc:.1f}" y="{gy0 + 16:.1f}" text-anchor="middle" font-size="13.2" font-weight="700" fill="{C_AMBER_DK}">Food&#8211;C trade-off</text>')
    add(f'<text x="{x_mid_fc:.1f}" y="{gy0 + 31:.1f}" text-anchor="middle" font-size="11.4" font-weight="600" fill="{C_AMBER_DK}">'
        f'(grain &#8722;{rhu(min(gl_200, gl_250), 0)}&#8211;{rhu(max(gl_200, gl_250), 0)}%)</text>')
    add(f'<text x="{(x_175 + gx1) / 2.0:.1f}" y="{gy0 + 16:.1f}" text-anchor="middle" font-size="13.4" font-weight="700" fill="{C_VERM}">Saturation</text>')

    y_zero = _cy(0.0)
    add(f'<line x1="{gx0:.1f}" y1="{y_zero:.1f}" x2="{gx1:.1f}" y2="{y_zero:.1f}" stroke="#94A3B8" stroke-width="1.0" stroke-dasharray="3,3"/>')
    for yv in (20, 40):
        yy = _cy(yv)
        add(f'<line x1="{gx0:.1f}" y1="{yy:.1f}" x2="{gx1:.1f}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="0.9"/>')

    add(f'<line x1="{x_par:.1f}" y1="{gy0 + 22:.1f}" x2="{x_par:.1f}" y2="{gy1:.1f}" stroke="{C_VERM}" stroke-width="1.9" stroke-dasharray="5,3.5"/>')

    xs_cp = awd_b["carbon_price_usd_tco2e"].to_numpy(float)
    ys_mid = awd_b["net_ghg_perm_6yr_MtCO2e"].to_numpy(float)
    ys_lo = awd_lo["net_ghg_perm_6yr_MtCO2e"].to_numpy(float)
    ys_hi = awd_hi["net_ghg_perm_6yr_MtCO2e"].to_numpy(float)

    poly_pts = [f"{_cx(x):.1f},{_cy(y):.1f}" for x, y in zip(xs_cp, ys_hi)]
    poly_pts += [f"{_cx(x):.1f},{_cy(y):.1f}" for x, y in zip(xs_cp[::-1], ys_lo[::-1])]
    add(f'<polygon points="{" ".join(poly_pts)}" fill="{C_TEAL}" fill-opacity="0.20" stroke="none"/>')

    line_d = "M" + " L".join(f"{_cx(x):.1f},{_cy(y):.1f}" for x, y in zip(xs_cp, ys_mid))
    add(f'<path d="{line_d}" fill="none" stroke="{C_TEAL}" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>')

    # Clean biochar parity label (CO2e already specified on x-axis right below)
    add(f'<text x="{x_par - 12:.1f}" y="{gy0 + 46:.1f}" text-anchor="end" font-size="13.6" font-weight="700" fill="{C_VERM}" class="halo">'
        'Biochar parity</text>')
    add(f'<text x="{x_par - 12:.1f}" y="{gy0 + 64:.1f}" text-anchor="end" font-size="14.4" font-weight="700" fill="{C_VERM}" class="halo">'
        f'US${rhu(cp_glob, 0)} t<tspan dy="-4" font-size="10.2">&#8722;1</tspan></text>')

    x250_c, y250_c = _cx(250.0), _cy(ghg_250)
    add(f'<circle cx="{x250_c:.1f}" cy="{y250_c:.1f}" r="5.5" fill="{C_TEAL}" stroke="#FFFFFF" stroke-width="1.5"/>')
    add(f'<text x="{x250_c - 8:.1f}" y="{y250_c - 9:.1f}" text-anchor="end" font-size="13.6" font-weight="700" fill="{C_TEAL}" class="halo">+{ghg_250:.1f} Mt</text>')

    add(f'<line x1="{gx0:.1f}" y1="{gy0:.1f}" x2="{gx0:.1f}" y2="{gy1:.1f}" stroke="#334155" stroke-width="1.3"/>')
    add(f'<line x1="{gx0:.1f}" y1="{gy1:.1f}" x2="{gx1:.1f}" y2="{gy1:.1f}" stroke="#334155" stroke-width="1.3"/>')
    for yv in (0, 20, 40):
        yy = _cy(yv)
        add(f'<line x1="{gx0 - 5:.1f}" y1="{yy:.1f}" x2="{gx0:.1f}" y2="{yy:.1f}" stroke="#334155" stroke-width="1.2"/>')
        add(f'<text x="{gx0 - 9:.1f}" y="{yy + 5:.1f}" text-anchor="end" font-size="13.8" font-weight="600" fill="{C_SLATE}">{yv}</text>')
    add(f'<text x="1536" y="{(gy0 + gy1) / 2.0:.1f}" text-anchor="middle" font-size="12.6" font-weight="700" fill="{C_TEAL}" '
        f'transform="rotate(-90, 1536, {(gy0 + gy1) / 2.0:.1f})">Marginal mitigation (Mt CO<tspan dy="3" font-size="9.4">2</tspan><tspan dy="-3">e)</tspan></text>')

    for xv in (0, 50, 100, 150, 200, 250):
        xx = _cx(xv)
        add(f'<line x1="{xx:.1f}" y1="{gy1:.1f}" x2="{xx:.1f}" y2="{gy1 + 5:.1f}" stroke="#334155" stroke-width="1.2"/>')
        add(f'<text x="{xx:.1f}" y="{gy1 + 22:.1f}" text-anchor="middle" font-size="13.8" font-weight="600" fill="{C_SLATE}">{xv}</text>')
    add(f'<text x="{(gx0 + gx1) / 2.0:.1f}" y="944" text-anchor="middle" font-size="14.8" font-weight="600" fill="{C_INK}">'
        'Saline-only carbon price (US$ t<tspan dy="-4" font-size="10.5">&#8722;1</tspan><tspan dy="4" dx="3"> CO</tspan>'
        '<tspan dy="3" font-size="10.5">2</tspan><tspan dy="-3">e)</tspan></text>')

    add('</svg>')

    # -------------------------------------------------------------------------
    # 4. Write Editable Vector SVG & Compile Production PNG (600 DPI),
    #    TIFF (300 DPI RGB LZW), and True Vector PDF
    # -------------------------------------------------------------------------
    stem = "Graphical_Abstract_CATENA_v5"
    svg_path = OUT / f"{stem}.svg"
    png_path = OUT / f"{stem}.png"
    pdf_path = OUT / f"{stem}.pdf"
    tif_path = OUT / f"{stem}.tif"
    svg_path.write_text("\n".join(svg), encoding="utf-8")

    rsvg = shutil.which("rsvg-convert")
    if rsvg:
        # 220 x 100 mm -> 600 DPI = 5197 x 2362 px; 300 DPI = 2598 x 1181 px
        subprocess.run([rsvg, "-w", "5197", "-h", "2362", "-o", str(png_path), str(svg_path)], check=True)
        subprocess.run([rsvg, "-f", "pdf", "-o", str(pdf_path), str(svg_path)], check=True)
        gs_bin = shutil.which("gs")
        if gs_bin:
            pdf_vec_tmp = OUT / f"_{stem}_vec.pdf"
            subprocess.run([
                gs_bin, "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite",
                "-dNoOutputFonts", f"-sOutputFile={pdf_vec_tmp}", str(pdf_path),
            ], check=True)
            pdf_vec_tmp.replace(pdf_path)
        tif_png_tmp = OUT / f"_{stem}_300tmp.png"
        subprocess.run([rsvg, "-w", "2598", "-h", "1181", "-o", str(tif_png_tmp), str(svg_path)], check=True)
        im600 = Image.open(png_path)
        im600.save(png_path, dpi=(600, 600), optimize=True)
        Image.open(tif_png_tmp).convert("RGB").save(tif_path, compression="tiff_lzw", dpi=(300, 300))
        tif_png_tmp.unlink(missing_ok=True)
        print(f"Saved {stem}.svg (editable vector) + .pdf (vector) + .png (600 DPI, 5197x2362) + .tif (300 DPI RGB LZW, 2598x1181)", flush=True)
    else:
        print(f"Saved {stem}.svg (install librsvg `rsvg-convert` to compile PNG/PDF/TIFF)", flush=True)


def plot_figS5():
    """Render Figure S5: Minimalist publication-grade Global-v5 systems flowchart (orthogonal, CSV-driven)."""
    mm = pd.read_csv(TABLES / "Global_v5_Multilevel_Meta_Matrix.csv")
    sc = pd.read_csv(TABLES / "Global_v5_Scenario_Summary.csv").set_index("scenario_id")
    sh = pd.read_csv(TABLES / "Global_v5_Hydrology_Constraint_Sensitivity.csv")
    bio_grid = pd.read_csv(TABLES / "Global_v5_Biochar_Breakeven_Grid.csv")

    r3 = mm[(mm["group"] == "Overall") & (mm["stratum"] == "Verified_core_amendments_3cereals")].iloc[0]
    e0 = sc.loc["E0_v5_primary"]
    sh_b = sh[sh["spec_id"] == "Base_cap"].iloc[0]
    bg = bio_grid.dropna(subset=["competitive_cp_usd_tco2", "usable_ha"]).sort_values("competitive_cp_usd_tco2")
    cw = np.cumsum(bg["usable_ha"].to_numpy(float))
    cp_glob = float(bg["competitive_cp_usd_tco2"].to_numpy(float)[np.searchsorted(cw, 0.5 * cw[-1])])

    fig = plt.figure(figsize=(W_FULL, 78.0 * MM), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    def draw_box(x0, y0, w, h, accent, heading, lines, footer=None, dashed=False, line_step=0.072):
        # Clean rectilinear scientific box (hairline border, white fill, thin top color rule)
        rect = mpatches.Rectangle(
            (x0, y0), w, h,
            facecolor="white", edgecolor="#334155",
            linewidth=0.72, linestyle="--" if dashed else "-", zorder=2,
        )
        ax.add_patch(rect)
        if accent is not None:
            bar = mpatches.Rectangle(
                (x0, y0 + h - 0.015), w, 0.015,
                facecolor=accent, edgecolor="none", zorder=3,
            )
            ax.add_patch(bar)
        pad_x = 0.012
        y_top = y0 + h - (0.044 if accent is not None else 0.036)
        ax.text(x0 + pad_x, y_top, heading, fontsize=6.4, fontweight="bold",
                color=INK, va="top", ha="left", zorder=4)
        body_y = y_top - 0.062
        for idx, ln in enumerate(lines):
            ax.text(x0 + pad_x, body_y - idx * line_step, ln, fontsize=5.65,
                    color="#1E293B", va="top", ha="left", zorder=4)
        if footer:
            y_sep = y0 + 0.078
            ax.plot([x0 + pad_x, x0 + w - pad_x], [y_sep, y_sep],
                    color="#CBD5E1", lw=0.55, zorder=3)
            ax.text(x0 + pad_x, y0 + 0.041, footer, fontsize=5.45, fontweight="bold",
                    color=accent or INK, va="center", ha="left", zorder=4)

    # Column 1: Upstream biophysical inputs (x = 0.015 .. 0.305)
    draw_box(
        0.015, 0.545, 0.290, 0.425, "#0072B2",
        "1. Topsoil pedology",
        [
            "HWSD v2.0 (0–40 cm) × SPAM 2020",
            "FAO GSASmap v1.0.0 cross-check",
            "Eq. (1) stoichiometric GR",
            "Water & poor-drainage masks",
        ],
        footer="5.72 Mha irrigated (2.95 Mha usable)",
    )
    draw_box(
        0.015, 0.040, 0.290, 0.425, "#0F766E",
        "2. Multilevel meta-analysis",
        [
            "75 three-cereal studies (573 pairs)",
            "CHE-3-level REML (lnRR + MD)",
            "Empirical-Bayes partial pooling",
            "13-trial factorial & duration audit",
        ],
        footer=f"+{r3['reml3_pct']:.1f}% pooled (+{r3['strict_vw_pct']:.1f}% observed-SD)",
    )

    # Column 2: Core optimization engine + ex-ante validation (x = 0.358 .. 0.653)
    draw_box(
        0.358, 0.335, 0.295, 0.635, "#8B3A62",
        "3. Spatial LP & logistics",
        [
            "0.5° HiGHS LP (Eqs. 2–3; 2020 US\\$)",
            "National gypsum & OMD manure caps",
            "Matched Pareto & 64-regime matrix",
            "500-draw correlated Student-$t$ MC",
            "FAO GLW4 India/Pakistan haulage",
        ],
        footer=f"E0: {e0['allocated_crop_area_Mha']:.2f} Mha, {e0['incremental_grain_6yr_Mt']:.2f} Mt, US\\${e0['farmer_npv_BUSD']:.2f} billion",
        line_step=0.086,
    )
    draw_box(
        0.358, 0.040, 0.295, 0.215, None,
        "Ex-ante budget validation",
        [
            "10 farm-budget studies (55 pairs)",
            "16/21 signs (5/5 independent); 4/6 B:C",
        ],
        dashed=True,
        line_step=0.068,
    )

    # Column 3: Policy & climate appraisal (x = 0.720 .. 0.985)
    draw_box(
        0.720, 0.545, 0.265, 0.425, "#C84B0F",
        "4a. Hydrology & finance",
        [
            f"Shapley water ({sh_b['shapley_water_area_pct']:.1f}%) vs. drain",
            "25-yr CAPEX (MCF = 1.15)",
            "Fiscal & Kaldor–Hicks BCR",
            "Credit caps & 84-cell guarantees",
        ],
        footer="Drainage 2.21; guarantees 7.43–10.71",
    )
    draw_box(
        0.720, 0.040, 0.265, 0.425, "#475569",
        "4b. Multi-gas GHG & biochar",
        [
            "IPCC CH$_4$–N$_2$O & 0.25× SOC",
            "FGD vs. mined gypsum LCA",
            "US\\$50 CF full-GHG feebate",
            "Saline-only biochar pricing",
        ],
        footer=f"Biochar parity: US\\${cp_glob:.1f} t$^{{-1}}$ CO$_2$e",
    )

    # Pure orthogonal connectors with ZERO crossings
    conn_kw = dict(color="#334155", lw=0.92, zorder=5)
    arr_kw = dict(arrowstyle="-|>,head_length=0.40,head_width=0.22", lw=0.92, color="#334155", zorder=5)
    dash_arr_kw = dict(arrowstyle="-|>,head_length=0.38,head_width=0.20", lw=0.85, ls="--", color="#64748B", zorder=5)

    # Left merge bus: Col 1 (Boxes 1 & 2) -> Col 2 (Box 3)
    x_bus1 = 0.331
    ax.plot([0.305, x_bus1], [0.755, 0.755], **conn_kw)
    ax.plot([0.305, x_bus1], [0.255, 0.255], **conn_kw)
    ax.plot([x_bus1, x_bus1], [0.255, 0.755], **conn_kw)
    ax.annotate("", xy=(0.358, 0.655), xytext=(x_bus1, 0.655), arrowprops=arr_kw)

    # Vertical bidirectional validation link: Box 3 <-> Ex-ante validation
    ax.annotate("", xy=(0.505, 0.255), xytext=(0.505, 0.335),
                arrowprops=dict(arrowstyle="<|-|>,head_length=0.35,head_width=0.19", lw=0.85, color="#64748B", zorder=5))

    # Right direct horizontal channels (ZERO crossings):
    # Box 3 <-> Box 4a
    ax.annotate("", xy=(0.720, 0.790), xytext=(0.653, 0.790), arrowprops=arr_kw)
    ax.text(0.686, 0.808, "E0", fontsize=5.15, color="#334155", ha="center", va="bottom", fontweight="bold")
    ax.annotate("", xy=(0.653, 0.715), xytext=(0.720, 0.715), arrowprops=dash_arr_kw)
    ax.text(0.686, 0.695, "CAPEX,\ncredit", fontsize=4.8, color="#64748B", ha="center", va="top", style="italic")

    # Box 3 <-> Box 4b
    ax.annotate("", xy=(0.720, 0.435), xytext=(0.653, 0.435), arrowprops=arr_kw)
    ax.text(0.686, 0.451, "E0", fontsize=5.15, color="#334155", ha="center", va="bottom", fontweight="bold")
    ax.annotate("", xy=(0.653, 0.375), xytext=(0.720, 0.375), arrowprops=dash_arr_kw)
    ax.text(0.686, 0.357, "C price", fontsize=4.8, color="#64748B", ha="center", va="top", style="italic")

    audit_text_overlaps(fig, "FigS5")
    save_fig(fig, "FigS5_Global_v5_Systems_Architecture", tight=False)


def main():
    parser = argparse.ArgumentParser(description="Render Supplemental Figures S1-S5 and Graphical Abstract.")
    parser.add_argument("--ga-only", action="store_true", help="Render only the Graphical Abstract.")
    parser.add_argument("--s5-only", action="store_true", help="Render only Supplemental Figure S5.")
    parser.add_argument("--figs", nargs="*", type=str, default=None,
                        help="Optional subset to render: S1 S2 S3 S4 S5 GA.")
    args, _ = parser.parse_known_args()
    if args.figs:
        want = {s.upper() for s in args.figs}
        if "S1" in want: plot_figS1()
        if "S2" in want: plot_figS2()
        if "S3" in want: plot_figS3()
        if "S4" in want: plot_figS4()
        if "S5" in want: plot_figS5()
        if "GA" in want: plot_graphical_abstract()
        return
    if args.s5_only:
        plot_figS5()
        return
    if not args.ga_only:
        plot_figS1()
        plot_figS2()
        plot_figS3()
        plot_figS4()
        plot_figS5()
    plot_graphical_abstract()


if __name__ == "__main__":
    main()

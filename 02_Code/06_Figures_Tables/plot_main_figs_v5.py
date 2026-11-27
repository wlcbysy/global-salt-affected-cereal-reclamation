#!/usr/bin/env python3
"""Render Main Figures 1-6 for CATENA Global_v5 (174 mm double-column, Arial, 600 DPI PNG + Vector PDF).

Saves all production figures to 03_Figures/Global_v5/.
Enforces all 6-dimension visual standards:
  - Global Arial typography, pdf.fonttype = 42, zero subplot titles, minimal non-redundant legends
  - Locked colorblind-safe 6-pathway palette
  - Exact mathematical closure across all bars, panels, and denominators
  - Flush geographic aspect ratios (no floating whitespace) & separate x-axis panels (zero dual-scale confusion)
"""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import os
from pathlib import Path
import warnings
import geopandas as gpd
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerBase
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
from scipy.stats import gaussian_kde, spearmanr, t as student_t, theilslopes
import shapely
from shapely.geometry import LineString, Polygon, box

warnings.filterwarnings("ignore")

# Global publication typography (CATENA / Nature-grade vector styling)
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular",
    "axes.unicode_minus": False,
    "font.size": 6.8,
    "axes.titlesize": 7.8,
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "legend.fontsize": 5.8,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.60,
    "ytick.major.width": 0.60,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.edgecolor": "#262626",
    "axes.labelcolor": "#111827",
    "xtick.color": "#262626",
    "ytick.color": "#262626",
    "text.color": "#111827",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "01_Data/04_Spatial_Data/Raw"
PROC = ROOT / "01_Data/04_Spatial_Data/Processed"
TABLES = ROOT / "04_Tables"
V5_DIR = ROOT / "01_Data/03_Analysis_Input/Global_v5"
NE_DIR = Path(os.environ["NATURAL_EARTH_DIR"]) if os.environ.get("NATURAL_EARTH_DIR") else (RAW / "Natural_Earth")
OUT = ROOT / "03_Figures/Global_v5"
OUT.mkdir(parents=True, exist_ok=True)

MM = 1.0 / 25.4
W_FULL = 174.0 * MM  # 6.85 in full double-column width

# Locked Global_v5 Colorblind-Safe Palette
PAL = {
    "gypsum_manure": "#0F766E",  # Deep Teal (co-application winner)
    "gypsum":        "#0072B2",  # Ocean Blue
    "straw":         "#E69F00",  # Warm Amber
    "manure":        "#CC79A7",  # Muted Magenta
    "compost":       "#009E73",  # Emerald
    "biochar":       "#C84B0F",  # Burnt Vermilion
}
PAL_LABEL = {
    "Gypsum+Manure/Compost": "#0F766E",
    "Gypsum/Ca":             "#0072B2",
    "Straw/Mulch":           "#E69F00",
    "Manure":                "#CC79A7",
    "Compost/OrgFert":       "#009E73",
    "Biochar":               "#C84B0F",
}
NICE_NAME = {
    "gypsum_manure": "Gypsum + manure",
    "gypsum":        "Gypsum",
    "straw":         "Straw",
    "manure":        "Manure",
    "compost":       "Compost",
    "biochar":       "Biochar",
}
SOIL_PAL = {
    "saline":       "#E69F00",
    "sodic":        "#0072B2",
    "saline_sodic": "#8B3A62",
}


def load_world():
    w = gpd.read_file(RAW / "Natural_Earth/ne_110m_admin_0_countries.shp")
    return w[w["CONTINENT"] != "Antarctica"].copy()


def style_map_ax(ax, world):
    world.plot(ax=ax, facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.25, zorder=1)
    ax.set_xlim(-135, 160)
    ax.set_ylim(-48, 66)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#CBD5E1")
        sp.set_linewidth(0.5)
    ax.set_facecolor("#FAFCFF")


INK = "#111827"
SLATE = "#4B5563"
MUTED = "#6B7280"
GRID_COL = "#E5E7EB"
BAND_COL = "#F4F7F6"


class MultiDotHandler(HandlerBase):
    """Draw 3 mini pathway-colored dots side-by-side for multi-pathway legend keys."""
    def __init__(self, colors=("#0F766E", "#0072B2", "#E69F00")):
        super().__init__()
        self.colors = colors

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        xs = np.linspace(xdescent + width * 0.16, xdescent + width * 0.84, len(self.colors))
        cy = ydescent + height * 0.5
        r = height * 0.34
        return [
            mpatches.Circle((cx, cy), radius=r, facecolor=col, edgecolor="white", linewidth=0.38, transform=trans)
            for cx, col in zip(xs, self.colors)
        ]


class LineBandHandler(HandlerBase):
    """Draw a regression line centered inside a translucent 95% CI ribbon."""
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        cy = ydescent + height * 0.5
        band = mpatches.Rectangle(
            (xdescent, cy - height * 0.34), width, height * 0.68,
            facecolor="#334155", alpha=0.18, edgecolor="none", transform=trans
        )
        line = mlines.Line2D([xdescent, xdescent + width], [cy, cy], color=INK, lw=1.15, transform=trans)
        return [band, line]


class CappedPIHandler(HandlerBase):
    """Draw a crisp dashed 95% PI whisker with vertical end caps (|--|)."""
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        cy = ydescent + height * 0.5
        cap = height * 0.34
        l_h = mlines.Line2D([xdescent, xdescent + width], [cy, cy], color="#52606D", lw=0.80, ls="--", transform=trans)
        c_l = mlines.Line2D([xdescent, xdescent], [cy - cap, cy + cap], color="#52606D", lw=0.80, transform=trans)
        c_r = mlines.Line2D([xdescent + width, xdescent + width], [cy - cap, cy + cap], color="#52606D", lw=0.80, transform=trans)
        return [l_h, c_l, c_r]


class TriSoilBarHandler(HandlerBase):
    """Draw a 3-color stacked soil swatch (Saline-sodic + Sodic + Saline) matching latitudinal bars."""
    def __init__(self, alpha: float = 0.55):
        super().__init__()
        self.alpha = alpha

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        segs = [
            (0.00, 0.48, SOIL_PAL["saline_sodic"]),
            (0.48, 0.36, SOIL_PAL["sodic"]),
            (0.84, 0.16, SOIL_PAL["saline"]),
        ]
        arts = []
        for f0, fw, col in segs:
            arts.append(mpatches.Rectangle(
                (xdescent + width * f0, ydescent + height * 0.14), width * fw, height * 0.72,
                facecolor=col, alpha=self.alpha, edgecolor="none", transform=trans
            ))
        return arts


class BarWhiskerHandler(HandlerBase):
    """Draw a slate bar swatch overlaid with a centered vertical Low-High range whisker."""
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        cx = xdescent + width * 0.5
        rect = mpatches.Rectangle(
            (xdescent + width * 0.10, ydescent + height * 0.10), width * 0.80, height * 0.78,
            facecolor="#64748B", alpha=0.86, edgecolor="none", transform=trans
        )
        stem = mlines.Line2D([cx, cx], [ydescent + height * 0.04, ydescent + height * 0.96], color=INK, lw=0.95, transform=trans)
        c_lo = mlines.Line2D([cx - width * 0.22, cx + width * 0.22], [ydescent + height * 0.04, ydescent + height * 0.04], color=INK, lw=0.85, transform=trans)
        c_hi = mlines.Line2D([cx - width * 0.22, cx + width * 0.22], [ydescent + height * 0.96, ydescent + height * 0.96], color=INK, lw=0.85, transform=trans)
        return [rect, stem, c_lo, c_hi]


def fmt_half_up(val: float, decimals: int = 2) -> str:
    q = Decimal("10") ** (-decimals)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def load_ne50m_layers():
    """Load cached 1:50M Natural Earth physical & cultural layers (fallback 1:110M)."""
    layers = {}
    specs = {
        "land": ("physical", "land"),
        "ocean": ("physical", "ocean"),
        "coastline": ("physical", "coastline"),
        "lakes": ("physical", "lakes"),
        "borders": ("cultural", "admin_0_boundary_lines_land"),
    }
    for key, (cat, name) in specs.items():
        loaded = None
        for res in ("50m", "110m"):
            fp = NE_DIR / cat / f"ne_{res}_{name}.shp"
            if fp.exists():
                loaded = gpd.read_file(fp)
                break
        layers[key] = loaded
    if layers["lakes"] is not None and "scalerank" in layers["lakes"].columns:
        layers["lakes"] = layers["lakes"][layers["lakes"]["scalerank"] <= 2].copy()
    return layers


def build_5arcmin_soil_rgba(lon_min=-134.0, lon_max=158.0, lat_min=-48.0, lat_max=64.0):
    """Build exact 5-arcminute (~9 km) RGBA raster of HWSD2 root-zone x SPAM2020 3-cereal cropland."""
    r0 = int(round((90.0 - lat_max) * 12))
    r1 = int(round((90.0 - lat_min) * 12))
    c0 = int(round((lon_min + 180.0) * 12))
    c1 = int(round((lon_max + 180.0) * 12))
    win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)

    with rasterio.open(PROC / "HWSD2_Rootzone40_v5_5arcmin.tif") as h:
        f_sal = np.nan_to_num(h.read(1, window=win), nan=0.0)
        f_sod = np.nan_to_num(h.read(2, window=win), nan=0.0)
        f_ss  = np.nan_to_num(h.read(3, window=win), nan=0.0)

    tot_cereal = np.zeros_like(f_sal, dtype=np.float64)
    spam_tags = ("WHEA_I", "WHEA_R", "RICE_I", "RICE_R", "MAIZ_I", "MAIZ_R")
    raw_spam_ok = all((RAW / f"SPAM2020/spam2020_V2r2_global_A_{tag}.tif").exists() for tag in spam_tags)
    if raw_spam_ok:
        for tag in spam_tags:
            with rasterio.open(RAW / f"SPAM2020/spam2020_V2r2_global_A_{tag}.tif") as s:
                arr = s.read(1, window=win).astype(np.float64)
                arr[(arr < 0) | ~np.isfinite(arr)] = 0.0
                tot_cereal += arr
    else:
        with rasterio.open(PROC / "SPAM2020_3Cereal_Area_5arcmin.tif") as s:
            arr = s.read(1, window=win).astype(np.float64)
            arr[(arr < 0) | ~np.isfinite(arr)] = 0.0
            tot_cereal = arr

    sal_ha = tot_cereal * f_sal
    sod_ha = tot_cereal * f_sod
    ss_ha  = tot_cereal * f_ss
    tot_ha = sal_ha + sod_ha + ss_ha

    mask = tot_ha >= 1.5
    dom = np.argmax(np.stack([ss_ha, sod_ha, sal_ha], axis=0), axis=0)
    norm_d = np.clip((np.log10(np.maximum(tot_ha, 1.5)) - np.log10(1.5)) / (np.log10(1500.0) - np.log10(1.5)), 0.0, 1.0)

    rgba = np.zeros((tot_ha.shape[0], tot_ha.shape[1], 4), dtype=np.float32)
    rgb_map = [
        mcolors.to_rgb(SOIL_PAL["saline_sodic"]),
        mcolors.to_rgb(SOIL_PAL["sodic"]),
        mcolors.to_rgb(SOIL_PAL["saline"]),
    ]
    for code, rgb in enumerate(rgb_map):
        sel = mask & (dom == code)
        if not np.any(sel):
            continue
        s_val = norm_d[sel]
        boost = 1.0 - 0.14 * (s_val ** 1.4)
        rgba[sel, 0] = rgb[0] * boost
        rgba[sel, 1] = rgb[1] * boost
        rgba[sel, 2] = rgb[2] * boost
        rgba[sel, 3] = 0.54 + 0.45 * (s_val ** 0.58)

    extent = [c0 / 12.0 - 180.0, c1 / 12.0 - 180.0, 90.0 - r1 / 12.0, 90.0 - r0 / 12.0]
    return rgba, extent


def build_5arcmin_soil_eqearth(lon_min=-140.0, lon_max=160.0, lat_min=-48.0, lat_max=64.0, dst_w=2800):
    """Build exact 5-arcminute (~9 km) Equal Earth RGBA raster of HWSD2 root-zone x SPAM2020 3-cereal cropland."""
    r0 = int(round((90.0 - lat_max) * 12))
    r1 = int(round((90.0 - lat_min) * 12))
    c0 = int(round((lon_min + 180.0) * 12))
    c1 = int(round((lon_max + 180.0) * 12))
    win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)

    with rasterio.open(PROC / "HWSD2_Rootzone40_v5_5arcmin.tif") as h:
        f_sal = np.nan_to_num(h.read(1, window=win), nan=0.0)
        f_sod = np.nan_to_num(h.read(2, window=win), nan=0.0)
        f_ss  = np.nan_to_num(h.read(3, window=win), nan=0.0)

    tot_cereal = np.zeros_like(f_sal, dtype=np.float64)
    spam_tags = ("WHEA_I", "WHEA_R", "RICE_I", "RICE_R", "MAIZ_I", "MAIZ_R")
    raw_spam_ok = all((RAW / f"SPAM2020/spam2020_V2r2_global_A_{tag}.tif").exists() for tag in spam_tags)
    if raw_spam_ok:
        for tag in spam_tags:
            with rasterio.open(RAW / f"SPAM2020/spam2020_V2r2_global_A_{tag}.tif") as s:
                arr = s.read(1, window=win).astype(np.float64)
                arr[(arr < 0) | ~np.isfinite(arr)] = 0.0
                tot_cereal += arr
    else:
        with rasterio.open(PROC / "SPAM2020_3Cereal_Area_5arcmin.tif") as s:
            arr = s.read(1, window=win).astype(np.float64)
            arr[(arr < 0) | ~np.isfinite(arr)] = 0.0
            tot_cereal = arr

    sal_ha = (tot_cereal * f_sal).astype(np.float32)
    sod_ha = (tot_cereal * f_sod).astype(np.float32)
    ss_ha  = (tot_cereal * f_ss).astype(np.float32)

    crs_eq = CRS.from_proj4("+proj=eqearth +lon_0=10 +datum=WGS84 +units=m +no_defs")
    tf = Transformer.from_crs("EPSG:4326", crs_eq, always_xy=True)
    x_min, _ = tf.transform(lon_min, 0.0)
    x_max, _ = tf.transform(lon_max, 0.0)
    _, y_min = tf.transform(10.0, lat_min)
    _, y_max = tf.transform(10.0, lat_max)
    eq_aspect = (x_max - x_min) / (y_max - y_min)
    dst_h = int(round(dst_w / eq_aspect))

    src_lon0, src_lon1 = c0 / 12.0 - 180.0, c1 / 12.0 - 180.0
    src_lat0, src_lat1 = 90.0 - r1 / 12.0, 90.0 - r0 / 12.0
    src_tf = from_bounds(src_lon0, src_lat0, src_lon1, src_lat1, c1 - c0, r1 - r0)
    dst_tf = from_bounds(x_min, y_min, x_max, y_max, dst_w, dst_h)

    sal_eq = np.zeros((dst_h, dst_w), dtype=np.float32)
    sod_eq = np.zeros((dst_h, dst_w), dtype=np.float32)
    ss_eq  = np.zeros((dst_h, dst_w), dtype=np.float32)
    for src_band, dst_band in [(sal_ha, sal_eq), (sod_ha, sod_eq), (ss_ha, ss_eq)]:
        reproject(
            source=src_band,
            destination=dst_band,
            src_transform=src_tf,
            src_crs="EPSG:4326",
            dst_transform=dst_tf,
            dst_crs=crs_eq,
            resampling=Resampling.bilinear,
            src_nodata=None,
            dst_nodata=0.0,
        )

    tot_ha = sal_eq + sod_eq + ss_eq
    mask = tot_ha >= 1.5
    dom = np.argmax(np.stack([ss_eq, sod_eq, sal_eq], axis=0), axis=0)
    norm_d = np.clip((np.log10(np.maximum(tot_ha, 1.5)) - np.log10(1.5)) / (np.log10(1500.0) - np.log10(1.5)), 0.0, 1.0)

    rgba = np.zeros((dst_h, dst_w, 4), dtype=np.float32)
    rgb_map = [
        mcolors.to_rgb(SOIL_PAL["saline_sodic"]),
        mcolors.to_rgb(SOIL_PAL["sodic"]),
        mcolors.to_rgb(SOIL_PAL["saline"]),
    ]
    for code, rgb in enumerate(rgb_map):
        sel = mask & (dom == code)
        if not np.any(sel):
            continue
        s_val = norm_d[sel]
        boost = 1.0 - 0.14 * (s_val ** 1.4)
        rgba[sel, 0] = rgb[0] * boost
        rgba[sel, 1] = rgb[1] * boost
        rgba[sel, 2] = rgb[2] * boost
        rgba[sel, 3] = 0.58 + 0.41 * (s_val ** 0.55)

    extent = [x_min, x_max, y_min, y_max]
    return rgba, extent, crs_eq


def audit_text_overlaps(fig: plt.Figure, label: str = "Figure") -> list[str]:
    """Pixel-space text-collision check across all visible text artists."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for t in fig.findobj(plt.Text):
        if not t.get_visible():
            continue
        if t.axes is not None and not t.axes.axison:
            continue
        s = t.get_text().strip()
        if not s:
            continue
        bb = t.get_window_extent(renderer)
        if bb.width <= 0.5 or bb.height <= 0.5 or (bb.x0 < 3 and bb.y0 < 3):
            continue
        boxes.append((s, bb))
    overlaps = []
    for i in range(len(boxes)):
        s1, b1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            s2, b2 = boxes[j]
            ix0, iy0 = max(b1.x0 - 0.5, b2.x0 - 0.5), max(b1.y0 - 0.5, b2.y0 - 0.5)
            ix1, iy1 = min(b1.x1 + 0.5, b2.x1 + 0.5), min(b1.y1 + 0.5, b2.y1 + 0.5)
            if ix1 > ix0 and iy1 > iy0:
                overlaps.append(f"'{s1}' <-> '{s2}' ({ix1 - ix0:.1f}x{iy1 - iy0:.1f} px)")
    print(f"[{label} Pixel Audit] Checked {len(boxes)} texts | overlaps: {len(overlaps)}", flush=True)
    for o in overlaps:
        print("  [!]", o, flush=True)
    return overlaps


def save_fig(fig, stem: str, tight: bool = True):
    if tight:
        fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.04, facecolor="white")
        fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04, facecolor="white")
    else:
        fig.savefig(OUT / f"{stem}.png", dpi=600, facecolor="white")
        fig.savefig(OUT / f"{stem}.pdf", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png + .pdf", flush=True)


def _draw_eqearth_base(
    ax, ne, world=None,
    lon_min=-140.0, lon_max=160.0, lat_min=-48.0, lat_max=64.0,
    tick_fs=5.8, lon_label_pad=0.026, lat_label_pad=0.013,
):
    """Draw curved Equal Earth (+lon_0=10) 1:50M basemap with external rim coordinate labels."""
    crs_eq = CRS.from_proj4("+proj=eqearth +lon_0=10 +datum=WGS84 +units=m +no_defs")
    tf_eq = Transformer.from_crs("EPSG:4326", crs_eq, always_xy=True)
    x_min, _ = tf_eq.transform(lon_min, 0.0)
    x_max, _ = tf_eq.transform(lon_max, 0.0)
    _, y_min = tf_eq.transform(10.0, lat_min)
    _, y_max = tf_eq.transform(10.0, lat_max)
    dx_map = x_max - x_min
    dy_map = y_max - y_min

    clip_geom = box(lon_min, lat_min, lon_max, lat_max)
    lats_edge = np.linspace(lat_min, lat_max, 200)
    lons_top = np.linspace(lon_max, lon_min, 120)
    lons_bot = np.linspace(lon_min, lon_max, 120)
    ring_lons = np.concatenate([lons_bot, np.full_like(lats_edge, lon_max), lons_top, np.full_like(lats_edge, lon_min)])
    ring_lats = np.concatenate([np.full_like(lons_bot, lat_min), lats_edge, np.full_like(lons_top, lat_max), lats_edge[::-1]])
    rx, ry = tf_eq.transform(ring_lons, ring_lats)
    globe_coords = np.column_stack([rx, ry])
    globe_poly = Polygon(globe_coords)

    ax.set_facecolor("white")
    globe_bg = mpatches.Polygon(globe_coords, closed=True, facecolor="#FFFFFF", edgecolor="none", zorder=0.5)
    ax.add_patch(globe_bg)

    for glon in (-120, -60, 0, 60, 120):
        glats = np.linspace(lat_min, lat_max, 120)
        gx, gy = tf_eq.transform(np.full_like(glats, float(glon)), glats)
        ax.plot(gx, gy, color="#E2E8F0", lw=0.38, ls=":", zorder=0.8)
    for glat in (-30, 30, 60):
        glons = np.linspace(lon_min, lon_max, 120)
        gx, gy = tf_eq.transform(glons, np.full_like(glons, float(glat)))
        ax.plot(gx, gy, color="#E2E8F0", lw=0.38, ls=":", zorder=0.8)

    def _clip_proj(gdf):
        sub = gpd.clip(gdf, clip_geom)
        if sub.empty:
            return sub
        sub = sub.copy()
        sub["geometry"] = shapely.segmentize(sub.geometry, 1.0)
        sub = sub.to_crs(crs_eq)
        return gpd.clip(sub, globe_poly)

    if ne["land"] is not None:
        _clip_proj(ne["land"]).plot(ax=ax, facecolor="#ECEFF2", edgecolor="none", zorder=1.0)
    elif world is not None:
        _clip_proj(world).plot(ax=ax, facecolor="#ECEFF2", edgecolor="none", zorder=1.0)
    if ne["lakes"] is not None:
        _clip_proj(ne["lakes"]).plot(ax=ax, facecolor="#FFFFFF", edgecolor="#9AA5B1", linewidth=0.22, zorder=2.2)
    if ne["borders"] is not None:
        _clip_proj(ne["borders"]).plot(ax=ax, color="#C7D0D9", linewidth=0.25, zorder=2.5)
    if ne["coastline"] is not None:
        _clip_proj(ne["coastline"]).plot(ax=ax, color="#73808E", linewidth=0.35, zorder=2.8)

    eq_lons = np.linspace(lon_min, lon_max, 120)
    eq_x, eq_y = tf_eq.transform(eq_lons, np.zeros_like(eq_lons))
    ax.plot(eq_x, eq_y, color="#94A3B8", ls="--", lw=0.50, zorder=3.0)

    globe_rim = mpatches.Polygon(globe_coords, closed=True, facecolor="none", edgecolor="#64748B", linewidth=0.62, zorder=4.8)
    ax.add_patch(globe_rim)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("auto")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)

    for lat_tk, lat_lbl in [(-30, "30°S"), (0, "0°"), (30, "30°N"), (60, "60°N")]:
        tx_r, ty_r = tf_eq.transform(lon_min, float(lat_tk))
        ax.plot([tx_r - 0.008 * dx_map, tx_r], [ty_r, ty_r], color="#334155", lw=0.55, clip_on=False, zorder=5)
        ax.text(tx_r - lat_label_pad * dx_map, ty_r, lat_lbl, fontsize=tick_fs, color="#262626",
                ha="right", va="center", clip_on=False, zorder=5)
    for lon_tk, lon_lbl in [(-120, "120°W"), (-60, "60°W"), (0, "0°"), (60, "60°E"), (120, "120°E")]:
        tx_b, ty_b = tf_eq.transform(float(lon_tk), lat_min)
        ax.plot([tx_b, tx_b], [ty_b - 0.018 * dy_map, ty_b], color="#334155", lw=0.55, clip_on=False, zorder=5)
        ax.text(tx_b, ty_b - lon_label_pad * dy_map, lon_lbl, fontsize=tick_fs, color="#262626",
                ha="center", va="top", clip_on=False, zorder=5)

    return tf_eq, x_min, x_max, y_min, y_max, globe_bg


def _draw_rect_map_base(
    ax, ne, world=None,
    lon_min=-135.0, lon_max=180.0, lat_min=-48.0, lat_max=64.0,
    tick_fs=5.5, lon_ticks=(-120, -60, 0, 60, 120),
):
    """Draw rectangular WGS84 (Plate Carree) 1:50M basemap with external coordinate ticks."""
    clip_geom = box(lon_min, lat_min, lon_max, lat_max)
    ax.set_facecolor("#FFFFFF")

    for glon in lon_ticks:
        ax.plot([glon, glon], [lat_min, lat_max], color="#E2E8F0", lw=0.38, ls=":", zorder=0.8)
    for glat in (-30, 30, 60):
        ax.plot([lon_min, lon_max], [glat, glat], color="#E2E8F0", lw=0.38, ls=":", zorder=0.8)

    if ne["land"] is not None:
        gpd.clip(ne["land"], clip_geom).plot(ax=ax, facecolor="#ECEFF2", edgecolor="none", zorder=1.0)
    elif world is not None:
        gpd.clip(world, clip_geom).plot(ax=ax, facecolor="#ECEFF2", edgecolor="none", zorder=1.0)
    if ne["lakes"] is not None:
        gpd.clip(ne["lakes"], clip_geom).plot(ax=ax, facecolor="#FFFFFF", edgecolor="#9AA5B1", linewidth=0.22, zorder=2.2)
    if ne["borders"] is not None:
        gpd.clip(ne["borders"], clip_geom).plot(ax=ax, color="#C7D0D9", linewidth=0.25, zorder=2.5)
    if ne["coastline"] is not None:
        gpd.clip(ne["coastline"], clip_geom).plot(ax=ax, color="#73808E", linewidth=0.35, zorder=2.8)

    ax.axhline(0.0, color="#94A3B8", ls="--", lw=0.50, zorder=3.0)
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_aspect("auto")

    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#64748B")
        ax.spines[sp].set_linewidth(0.65)
        ax.spines[sp].set_zorder(7)

    ax.set_yticks([-30, 0, 30, 60])
    ax.set_yticklabels(["30°S", "0°", "30°N", "60°N"], fontsize=tick_fs, color="#262626")
    ax.set_xticks(list(lon_ticks))
    lbl_map = lambda v: ("0°" if v == 0 else (f"{abs(v)}°W" if v < 0 else f"{v}°E"))
    ax.set_xticklabels([lbl_map(v) for v in lon_ticks], fontsize=tick_fs, color="#262626")
    ax.tick_params(axis="both", length=2.2, width=0.55, pad=2.0, color="#334155")


# =============================================================================
# FIGURE 1: Global Topsoil Root-Zone Pedology & Dual-Metric CHE-REML Meta-Analysis
# =============================================================================
def plot_fig1(world=None):
    ne = load_ne50m_layers()
    base = pd.read_csv(V5_DIR / "Global_v5_HWSD2_Rootzone40_05deg_Base.csv")
    cty = pd.read_csv(TABLES / "Global_v5_HWSD2_SalineSodic_Country_2020.csv")
    meta = pd.read_csv(TABLES / "Global_v5_Multilevel_Meta_Matrix.csv")
    arm = pd.read_csv(TABLES / "Global_v5_Clean_Arm_Pairs.csv")
    paired = pd.read_csv(TABLES / "Global_v5_Paired_Soil_Yield.csv")

    LON_MIN, LON_MAX = -135.0, 180.0
    LAT_MIN, LAT_MAX = -48.0, 64.0
    rgba, img_extent = build_5arcmin_soil_rgba(LON_MIN, LON_MAX, LAT_MIN, LAT_MAX)

    H_FIG = 140.0 * MM
    fig = plt.figure(figsize=(W_FULL, H_FIG), facecolor="white")

    # =========================================================================
    # ARCHITECTURAL SUBPLOT GRID (Rectangular 1:50M Map Matching Fig 4 + Tight Gutters)
    #   Left panel tags: x = 0.008 (A, B)
    #   Right outer edge: x = 0.988 (BOTH ax_lat right edge AND ax_dy right edge!)
    #   Top row MAIN BODY envelope: [MAP_Y0 = 0.562, MAP_Y1 = 0.960] IDENTICAL across ax_a & ax_lat
    #   Bottom row MAIN BODY envelope: [Y0_BOT = 0.082, Y1_BOT = 0.436] IDENTICAL
    #     across ax_b, ax_c, ax_d, and ax_dy!
    # =========================================================================
    MAP_X0, MAP_W = 0.048, 0.782
    LAT_X0, LAT_W = 0.842, 0.988 - 0.842
    MAP_Y0, MAP_H = 0.562, 0.398
    ax_a = fig.add_axes([MAP_X0, MAP_Y0, MAP_W, MAP_H])
    ax_lat = fig.add_axes([LAT_X0, MAP_Y0, LAT_W, MAP_H])

    Y0_BOT, H_BOT = 0.082, 0.354  # Exact main-body envelope [0.082, 0.436] across B, C, D, ax_dy!
    ax_b = fig.add_axes([0.132, Y0_BOT, 0.296, H_BOT])
    ax_c = fig.add_axes([0.452, Y0_BOT, 0.224, H_BOT])

    DX0, DW = 0.730, 0.217
    KDE_H, KDE_W, KDE_GAP_X, KDE_GAP_Y = 0.032, 0.037, 0.004, 0.004
    ax_d  = fig.add_axes([DX0, Y0_BOT, DW, H_BOT])
    ax_dx = fig.add_axes([DX0, Y0_BOT + H_BOT + KDE_GAP_Y, DW, KDE_H])
    ax_dy = fig.add_axes([DX0 + DW + KDE_GAP_X, Y0_BOT, KDE_W, H_BOT])  # right = 0.988!

    # --- Panel A: Rectangular 1:50M Global 5-Arcmin Root-Zone Pedology Map ---
    _draw_rect_map_base(ax_a, ne, world, LON_MIN, LON_MAX, LAT_MIN, LAT_MAX, tick_fs=5.65)
    clip_geom = box(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX)

    ax_a.imshow(rgba, extent=img_extent, origin="upper", interpolation="nearest", aspect="auto", zorder=1.8)
    if ne["ocean"] is not None:
        gpd.clip(ne["ocean"], clip_geom).plot(ax=ax_a, facecolor="#FFFFFF", edgecolor="none", zorder=1.95)
    # Lock exact rectangular aspect & bounds AFTER geopandas.plot() (which resets aspect='equal'!)
    ax_a.set_xlim(LON_MIN, LON_MAX)
    ax_a.set_ylim(LAT_MIN, LAT_MAX)
    ax_a.set_aspect("auto")
    # Crisp cartographic graticules over masked ocean matching Fig 4A/4B
    for glon in (-120, -60, 0, 60, 120):
        ax_a.plot([glon, glon], [LAT_MIN, LAT_MAX], color="#E2E8F0", lw=0.36, ls=":", zorder=2.05)
    for glat in (-30, 30, 60):
        ax_a.plot([LON_MIN, LON_MAX], [glat, glat], color="#E2E8F0", lw=0.36, ls=":", zorder=2.05)

    halo_w = [pe.withStroke(linewidth=2.0, foreground="white")]

    # Frameless legend strictly inside South Pacific open white space (100% live-computed totals!)
    s_fig1 = pd.read_csv(TABLES / "Global_v5_Scenario_Summary.csv").set_index("scenario_id")
    phys_unit = base.groupby(["grid_id", "country_id", "system", "soil_type"], as_index=False)["background_physical_ha"].max()
    tot_phys_mha = phys_unit["background_physical_ha"].sum() / 1e6
    irr_phys_mha = phys_unit.loc[phys_unit["system"] == "irrigated", "background_physical_ha"].sum() / 1e6
    usable_mha = float(s_fig1.loc["E0_v5_primary", "usable_land_cap_Mha"])
    tot_crop_mha = base["background_physical_ha"].sum() / 1e6
    irr_crop_mha = base.loc[base["system"] == "irrigated", "background_physical_ha"].sum() / 1e6
    sal_mha = base.loc[base["soil_type"] == "saline", "background_physical_ha"].sum() / 1e6
    sod_mha = base.loc[base["soil_type"] == "sodic", "background_physical_ha"].sum() / 1e6
    ss_mha = base.loc[base["soil_type"] == "saline_sodic", "background_physical_ha"].sum() / 1e6

    irr_all_b = base[base["system"] == "irrigated"]
    irr_ss_b = irr_all_b[irr_all_b["soil_type"].isin(["sodic", "saline_sodic"])]
    calc_pct = irr_ss_b["calcareous_ha"].sum() / irr_ss_b["background_physical_ha"].sum() * 100.0
    natgyp_pct = irr_ss_b["native_gypsic_ha"].sum() / irr_ss_b["background_physical_ha"].sum() * 100.0
    pdrain_pct = irr_all_b["poor_drain_ha"].sum() / irr_all_b["background_physical_ha"].sum() * 100.0
    gr_med_v = float(irr_ss_b["stoich_gr_pure_t_ha"].median())

    ax_a.add_patch(mpatches.Rectangle(
        (0.008, 0.022), 0.174, 0.436, transform=ax_a.transAxes,
        facecolor="white", alpha=0.88, edgecolor="none", zorder=5.2,
    ))
    lx0 = 0.013
    ax_a.text(lx0, 0.448, "Root zone (0–40 cm, pH ≥ 7.0)", transform=ax_a.transAxes,
              fontsize=5.35, fontweight="bold", color=INK, va="top", path_effects=halo_w, zorder=6)
    ax_a.text(lx0, 0.394, f"{tot_crop_mha:.1f} Mha crop-area ({tot_phys_mha:.1f} phys.)", transform=ax_a.transAxes,
              fontsize=4.95, color=SLATE, va="top", path_effects=halo_w, zorder=6)

    leg_items = [
        ("Sodic",         SOIL_PAL["sodic"],        f"{sod_mha:.1f} ({sod_mha / tot_crop_mha * 100:.1f}%)"),
        ("Saline–sodic",  SOIL_PAL["saline_sodic"], f"{ss_mha:.1f} ({ss_mha / tot_crop_mha * 100:.1f}%)"),
        ("Saline",        SOIL_PAL["saline"],       f"{sal_mha:.1f} Mha ({sal_mha / tot_crop_mha * 100:.1f}%)"),
    ]
    for k_i, (nm, col, desc) in enumerate(leg_items):
        yy = 0.328 - k_i * 0.048
        ax_a.add_patch(mpatches.Rectangle(
            (lx0, yy - 0.014), 0.012, 0.028, transform=ax_a.transAxes,
            facecolor=col, edgecolor="none", zorder=6
        ))
        ax_a.text(lx0 + 0.018, yy, f"{nm}: {desc}", transform=ax_a.transAxes,
                  fontsize=5.05, color=INK, va="center", path_effects=halo_w, zorder=6)

    ax_a.text(lx0, 0.184, "5' pixel density (ha):", transform=ax_a.transAxes,
              fontsize=4.90, color=SLATE, va="center", path_effects=halo_w, zorder=6)
    ramp_x0, ramp_y0, ramp_w, ramp_h = lx0, 0.140, 0.120, 0.022
    n_seg = 40
    rgb_neu = np.array(mcolors.to_rgb("#334155"))
    bg_rgb = np.array(mcolors.to_rgb("#ECEFF2"))
    for si in range(n_seg):
        frac = si / (n_seg - 1)
        alpha_s = 0.28 + 0.68 * (frac ** 0.65)
        col_s = rgb_neu * alpha_s + bg_rgb * (1.0 - alpha_s)
        ax_a.add_patch(mpatches.Rectangle(
            (ramp_x0 + ramp_w * si / n_seg, ramp_y0), ramp_w / n_seg + 0.0006, ramp_h,
            transform=ax_a.transAxes, facecolor=col_s, edgecolor="none", zorder=6
        ))
    ax_a.add_patch(mpatches.Rectangle(
        (ramp_x0, ramp_y0), ramp_w, ramp_h, transform=ax_a.transAxes,
        facecolor="none", edgecolor="#64748B", linewidth=0.45, zorder=6.5
    ))
    ax_a.text(ramp_x0, ramp_y0 - 0.009, "1.5", transform=ax_a.transAxes, fontsize=4.80, color=SLATE, ha="left", va="top", path_effects=halo_w, zorder=6)
    ax_a.text(ramp_x0 + ramp_w * 0.5, ramp_y0 - 0.009, "50", transform=ax_a.transAxes, fontsize=4.80, color=SLATE, ha="center", va="top", path_effects=halo_w, zorder=6)
    ax_a.text(ramp_x0 + ramp_w, ramp_y0 - 0.009, "≥1,500", transform=ax_a.transAxes, fontsize=4.80, color=SLATE, ha="right", va="top", path_effects=halo_w, zorder=6)

    # Compact irrigated sodic/SS chemistry bridge strictly west of Chile coastline
    ax_a.text(
        lx0, 0.088,
        f"Irrig.: {calc_pct:.0f}% calc. · {natgyp_pct:.0f}% nat. gyp.\n"
        + f"GR {gr_med_v:.1f} t " + r"$\mathrm{ha^{-1}}$" + f" (med.) · {pdrain_pct:.0f}% poor drain.",
        transform=ax_a.transAxes, fontsize=4.45, color=SLATE, va="top", ha="left",
        linespacing=1.16, path_effects=halo_w, zorder=6,
    )

    # Frameless Top-8 Leading Nations Stacked Bar Inset with Irrigated Tick in open Indian Ocean
    ax_a.add_patch(mpatches.Rectangle(
        (0.588, 0.018), 0.200, 0.440, transform=ax_a.transAxes,
        facecolor="white", alpha=0.88, edgecolor="none", zorder=5.2,
    ))
    ax_in = ax_a.inset_axes([0.666, 0.112, 0.116, 0.326], zorder=6)
    ax_in.set_facecolor("none")
    top8 = cty.sort_values("hwsd2_v5_total_salt_ha", ascending=False).head(8).iloc[::-1].copy()
    short_cty = {"United States of America": "USA"}
    y_in = np.arange(len(top8))
    left_in = np.zeros(len(top8))
    for col_name, scol in [
        ("hwsd2_v5_saline_sodic_ha", SOIL_PAL["saline_sodic"]),
        ("hwsd2_v5_sodic_ha",        SOIL_PAL["sodic"]),
        ("hwsd2_v5_saline_ha",       SOIL_PAL["saline"]),
    ]:
        vals = top8[col_name].to_numpy() / 1e6
        ax_in.barh(y_in, vals, left=left_in, height=0.64, color=scol, edgecolor="white", linewidth=0.30, zorder=3)
        left_in += vals

    # Overlay crisp irrigated-area tick on every Top-8 country bar (keep left spine clean when irr ~ 0!)
    irr_in = top8["hwsd2_v5_irrig_total_salt_ha"].to_numpy() / 1e6
    for idx_t, (tot_v, irr_v_c) in enumerate(zip(left_in, irr_in)):
        if irr_v_c >= 0.15:
            ax_in.plot([irr_v_c, irr_v_c], [idx_t - 0.34, idx_t + 0.34], color="white", lw=2.10, zorder=4.2)
            ax_in.plot([irr_v_c, irr_v_c], [idx_t - 0.34, idx_t + 0.34], color="#0F766E", lw=1.15, zorder=4.8)
        else:
            ax_in.plot([max(irr_v_c, 0.05), max(irr_v_c, 0.05)], [idx_t - 0.32, idx_t + 0.32],
                       color="#0F766E", lw=1.15, zorder=4.8)

    halo_in = [pe.withStroke(linewidth=2.0, foreground="white")]
    for idx_t, tot_v in enumerate(left_in):
        ax_in.text(tot_v + 0.10, idx_t, f"{tot_v:.2f}", va="center", ha="left",
                   fontsize=5.00, color=INK, path_effects=halo_in, zorder=5)

    # Tiny inline key for the teal irrigated tick in open lower-right corner of ax_in
    ax_in.plot([2.55, 2.55], [0.05, 0.72], color="#0F766E", lw=1.20, zorder=5)
    ax_in.text(2.74, 0.38, "Irrig.", va="center", ha="left", fontsize=4.75, fontweight="bold",
               color="#0F766E", path_effects=halo_in, zorder=5)

    ax_in.set_yticks(y_in)
    ax_in.set_yticklabels([short_cty.get(c, c) for c in top8["country"]], fontsize=5.15, color=INK)
    for lbl in ax_in.get_yticklabels():
        lbl.set_path_effects(halo_in)
    ax_in.set_xlim(0, 4.55)
    ax_in.set_xticks([0, 2, 4])
    ax_in.set_xticklabels(["0", "2", "4"], fontsize=4.95)
    ax_in.set_xlabel("Top 8 countries (Mha)", fontsize=5.15, labelpad=1.4, color=SLATE)
    ax_in.xaxis.label.set_path_effects(halo_in)
    ax_in.tick_params(axis="y", length=0, pad=1.8)
    ax_in.tick_params(axis="x", length=1.8, width=0.45, pad=1.0)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.spines["left"].set_linewidth(0.45)
    ax_in.spines["bottom"].set_linewidth(0.45)
    ax_in.spines["left"].set_color("#64748B")
    ax_in.spines["bottom"].set_color("#64748B")
    ax_in.spines["left"].set_zorder(4.4)
    ax_in.grid(axis="x", color="#E2E8F0", lw=0.35, ls=":", zorder=0)

    # --- Panel A (Right Attached): Linear-Latitude 5-Degree Zonal Profile (Aligned 1:1 with Rectangular Map) ---
    base["lat_bin"] = np.floor(base["latitude"] / 5.0) * 5.0 + 2.5
    lp = base.groupby(["lat_bin", "soil_type"])["background_physical_ha"].sum().unstack(fill_value=0.0) / 1e6
    lsys = base.groupby(["lat_bin", "system"])["background_physical_ha"].sum().unstack(fill_value=0.0) / 1e6
    all_bins = np.arange(-47.5, 62.5, 5.0)
    lp = lp.reindex(all_bins, fill_value=0.0)
    lsys = lsys.reindex(all_bins, fill_value=0.0)

    for glat in (-30, 30, 60):
        ax_lat.axhline(glat, color="#E5E7EB", lw=0.40, ls=":", zorder=0.5)
    ax_lat.axhline(0.0, color="#94A3B8", ls="--", lw=0.55, zorder=1.0)

    # Soft band highlighting 20-45N irrigated belt (live-computed share)
    irr_20_45_pct = (
        base.loc[(base["system"] == "irrigated") & (base["latitude"] >= 20.0) & (base["latitude"] <= 45.0), "background_physical_ha"].sum()
        / base.loc[base["system"] == "irrigated", "background_physical_ha"].sum()
        * 100.0
    )
    ax_lat.axhspan(20.0, 45.0, facecolor="#0F766E", alpha=0.075, edgecolor="none", zorder=0.2)

    left_l = np.zeros(len(all_bins))
    for stype in ("saline_sodic", "sodic", "saline"):
        v_s = lp[stype].to_numpy()
        ax_lat.barh(all_bins, v_s, left=left_l, height=4.25, color=SOIL_PAL[stype],
                    alpha=0.80, edgecolor="white", linewidth=0.35, zorder=2)
        left_l += v_s

    irr_v = lsys["irrigated"].to_numpy()
    ax_lat.plot(irr_v, all_bins, color="#0F766E", lw=1.35, zorder=4)
    nz_i = irr_v >= 0.08
    ax_lat.scatter(irr_v[nz_i], all_bins[nz_i], s=11.5, facecolor="white", edgecolor="#0F766E", linewidth=0.95, zorder=5)

    # Crisp 20-45N annotation tucked cleanly into open space below 20N
    ax_lat.text(3.26, 9.5, f"20°–45°N\n{irr_20_45_pct:.1f}% irr.", ha="right", va="center",
                fontsize=5.00, fontweight="bold", color="#0F766E", linespacing=1.10, zorder=5.5)
    ax_lat.annotate(
        "", xy=(2.78, 22.0), xytext=(2.78, 15.2),
        arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.12", color="#0F766E", lw=0.65),
        zorder=5.5
    )

    ax_lat.set_ylim(LAT_MIN, LAT_MAX)
    ax_lat.set_yticks([-30, 0, 30, 60])
    ax_lat.set_yticklabels([])
    ax_lat.set_xlim(0, 3.35)
    ax_lat.set_xticks([0, 1, 2, 3])
    ax_lat.set_xticklabels(["0", "1", "2", "3"], fontsize=5.8)
    ax_lat.set_xlabel("Area (Mha / 5° lat)", fontsize=6.4, labelpad=2.4)
    ax_lat.tick_params(axis="y", labelleft=False, length=2.2, width=0.55)
    ax_lat.spines["top"].set_visible(False)
    ax_lat.spines["right"].set_visible(False)
    ax_lat.spines["left"].set_linewidth(0.60)
    ax_lat.spines["bottom"].set_linewidth(0.60)
    ax_lat.grid(axis="x", color="#E5E7EB", lw=0.40, ls=":", zorder=0)

    h_tot = mpatches.Patch(label="Total")
    h_irr = mlines.Line2D([0], [0], color="#0F766E", lw=1.25, marker="o", ms=3.2, mfc="white", mec="#0F766E", mew=0.9, label=f"Irrig. ({irr_crop_mha:.1f} Mha)")
    ax_lat.legend(
        handles=[h_tot, h_irr], handler_map={h_tot: TriSoilBarHandler(alpha=0.80)},
        loc="center right", bbox_to_anchor=(0.99, 0.37),
        frameon=False, fontsize=5.00, handlelength=1.10, handletextpad=0.26, labelspacing=0.30
    )
    ax_lat.text(
        3.26, -18.5,
        f"{irr_phys_mha:.2f} Mha phys.\n→ {usable_mha:.2f} usable",
        ha="right", va="center", fontsize=4.90, color="#0F766E", style="italic", linespacing=1.14, zorder=5.5,
    )

    # --- Panel B: orchaRd-Style Dual-Metric CHE-3-Level REML Forest Plot (Decoupled Spine) ---
    m3 = meta[meta["group"] == "Material_3Cereals"].copy()
    order_pw = ["Gypsum+Manure/Compost", "Gypsum/Ca", "Manure", "Biochar", "Compost/OrgFert", "Straw/Mulch"]
    m3 = m3[m3["stratum"].isin(order_pw)].copy()
    m3["ord"] = m3["stratum"].map({k: i for i, k in enumerate(order_pw)})
    m3 = m3.sort_values("ord", ascending=False).reset_index(drop=True)

    c3 = arm[arm["crop"].isin(["Wheat", "Rice", "Maize"])].copy()
    st_c3 = c3.groupby(["v5_pathway", "sha"], as_index=False).agg(ln=("lnRR", "mean"), n_p=("lnRR", "size"))

    y_pos = np.arange(len(m3))
    DATA_XMIN_B, DATA_XMAX_B = -0.58, 1.66
    XMAX_B = 2.40
    YMIN_BC, YMAX_BC = -0.58, 5.54

    for idx_r in [1, 3, 5]:
        ax_b.axhspan(idx_r - 0.5, min(idx_r + 0.5, YMAX_BC), facecolor="#F5F7F7", edgecolor="none", zorder=0)
    # Continuous subtle horizontal mechanistic group divider: Ca-based (top 2) vs Organic-only (bottom 4)
    ax_b.axhline(3.5, color="#CBD5E1", ls="-", lw=0.65, zorder=0.8)

    # Clean non-zero vertical dotted gridlines (avoid colliding with x=0 dashed line!)
    pct_ticks = [-40, 0, 50, 150, 400]
    ln_ticks = [np.log(1.0 + p / 100.0) for p in pct_ticks]
    for p_tk, x_tk in zip(pct_ticks, ln_ticks):
        if p_tk != 0:
            ax_b.axvline(x_tk, color=GRID_COL, lw=0.42, ls=":", zorder=0.5)

    ax_b.axvline(0.0, color="#1E293B", ls="--", lw=0.80, zorder=1.2)
    pooled_row = meta.loc[meta["stratum"] == "Verified_core_amendments_3cereals"].iloc[0]
    pooled_ln = float(pooled_row["mu_ln"])
    pooled_pct = float(pooled_row["reml3_pct"])
    pooled_ci_lo = np.log(1.0 + float(pooled_row["ci_lo_pct"]) / 100.0)
    pooled_ci_hi = np.log(1.0 + float(pooled_row["ci_hi_pct"]) / 100.0)
    ax_b.axvspan(pooled_ci_lo, pooled_ci_hi, facecolor="#94A3B8", alpha=0.11, edgecolor="none", zorder=0.8)
    ax_b.axvline(pooled_ln, color="#64748B", ls=":", lw=0.82, zorder=1.1)
    ax_b.text(pooled_ln + 0.045, -0.52, f"Pooled +{pooled_pct:.1f}%", fontsize=4.90,
              color="#64748B", va="bottom", ha="left", style="italic", path_effects=halo_w, zorder=4.8)

    for i, r in m3.iterrows():
        pw = r["stratum"]
        col = PAL_LABEL[pw]

        sub_s = st_c3[st_c3["v5_pathway"] == pw].sort_values("ln").reset_index(drop=True)
        if not sub_s.empty:
            ln_vals = sub_s["ln"].to_numpy()
            max_jit = 0.14 if pw == "Straw/Mulch" else 0.19
            if len(ln_vals) >= 4 and np.std(ln_vals) > 1e-6:
                kde_b = gaussian_kde(ln_vals, bw_method=0.35)(ln_vals)
                dens_scale = kde_b / max(kde_b.max(), 1e-9)
            else:
                dens_scale = np.ones(len(ln_vals))
            signs = np.array([1.0 if idx_j % 2 == 0 else -1.0 for idx_j in range(len(ln_vals))])
            phase = np.array([0.45 + 0.55 * ((idx_j // 2) % 3) / 2.0 for idx_j in range(len(ln_vals))])
            jit = signs * max_jit * dens_scale * phase
            sz_b = np.clip(9.0 + 3.2 * np.sqrt(sub_s["n_p"].to_numpy()), 10.0, 26.0)
            ax_b.scatter(
                ln_vals, np.full(len(sub_s), float(i)) + jit,
                s=sz_b, c=col, alpha=0.28, edgecolors="white", linewidths=0.25, zorder=2.2
            )

        mu_ln = float(r["mu_ln"])
        ci_lo = np.log(1.0 + float(r["ci_lo_pct"]) / 100.0)
        ci_hi = np.log(1.0 + float(r["ci_hi_pct"]) / 100.0)
        pi_lo = np.log(1.0 + float(r["pi_lo_pct"]) / 100.0)
        pi_hi = np.log(1.0 + float(r["pi_hi_pct"]) / 100.0)

        ax_b.plot([pi_lo, pi_hi], [i, i], color="#475569", ls="--", lw=0.76, alpha=0.80, zorder=3.0)
        ax_b.plot([pi_lo, pi_lo], [i - 0.11, i + 0.11], color="#475569", lw=0.76, alpha=0.80, zorder=3.0)
        ax_b.plot([pi_hi, pi_hi], [i - 0.11, i + 0.11], color="#475569", lw=0.76, alpha=0.80, zorder=3.0)

        ax_b.plot([ci_lo, ci_hi], [i, i], color=col, lw=2.85, solid_capstyle="round", zorder=3.6)
        ax_b.scatter([mu_ln], [i], color=col, s=38.0, edgecolors="white", linewidths=0.88, zorder=4.5)

        stars = sig_stars(float(r["p_val"]))
        pct_s = fmt_half_up(float(r["reml3_pct"]), 1)
        md_s = fmt_half_up(float(r["md_t_ha"]), 2)
        ax_b.text(XMAX_B - 0.02, i + 0.14, f"+{pct_s}%{stars}",
                  ha="right", va="center", fontsize=5.80, fontweight="bold", color=INK, zorder=5)
        ax_b.text(XMAX_B - 0.02, i - 0.17, f"+{md_s} t",
                  ha="right", va="center", fontsize=5.15, color=SLATE, zorder=5)

    nice_pw = {
        "Gypsum+Manure/Compost": "Gypsum + manure\nor compost",
        "Gypsum/Ca":             "Gypsum",
        "Manure":                "Manure",
        "Biochar":               "Biochar",
        "Compost/OrgFert":       "Compost",
        "Straw/Mulch":           "Straw",
    }
    ylabels_b = [
        f"{nice_pw[r['stratum']]}\n" + rf"($\it{{k}}$ = {int(r['k_studies'])}, $\it{{n}}$ = {int(r['n_pairs'])})"
        for _, r in m3.iterrows()
    ]
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(ylabels_b, fontsize=5.75, linespacing=1.04, color=INK)
    ax_b.set_xlim(DATA_XMIN_B, XMAX_B)
    ax_b.set_xticks(ln_ticks)
    ax_b.set_xticklabels([f"−{abs(p)}%" if p < 0 else (f"+{p}%" if p > 0 else "0%") for p in pct_ticks], fontsize=5.95)
    ax_b.spines["bottom"].set_bounds(DATA_XMIN_B, DATA_XMAX_B)
    ax_b.set_ylim(YMIN_BC, YMAX_BC)
    ax_b.set_xlabel("Yield change (%, log scale)", fontsize=6.8, labelpad=3.2)

    h_st = mlines.Line2D([], [], ls="", marker="o", ms=3.5, mfc="#64748B", alpha=0.40, mec="white", mew=0.3)
    h_ci = mlines.Line2D([], [], color="#1E293B", lw=2.3)
    h_pi = mpatches.Patch()
    ax_b.legend(
        handles=[h_st, h_ci, h_pi],
        labels=["Studies", "95% CI", "95% PI"],
        handler_map={h_pi: CappedPIHandler()},
        loc="lower left", bbox_to_anchor=(-0.01, 1.020), ncol=3,
        frameon=False, fontsize=5.35, handlelength=1.10, columnspacing=0.68, handletextpad=0.38, borderpad=0.0
    )
    ax_b.text(XMAX_B - 0.02, 1.024, r"REML (% | t $\mathbf{ha^{-1}}$)",
              transform=ax_b.get_xaxis_transform(), ha="right", va="bottom",
              fontsize=5.25, fontweight="bold", color=SLATE, clip_on=False)

    # --- Panel C: Grouped 3-Crop Empirical-Bayes Dot-and-95% CI Plot (aligned 1:1 with Panel B rows) ---
    cm = meta[meta["group"] == "Cereal_x_Material"].copy()
    # Dedicated colorblind-safe crop palette fully decoupled from the 6 pathway hues!
    crop_specs = [
        ("Wheat", +0.24, "#B45309", "o", 24.0),  # Harvest Ochre
        ("Rice",   0.00, "#5B21B6", "^", 27.0),  # Deep Indigo-Violet (zero collision w/ #0F766E!)
        ("Maize", -0.24, "#1E293B", "s", 21.0),  # Deep Charcoal Slate
    ]

    for idx_r in [1, 3, 5]:
        ax_c.axhspan(idx_r - 0.5, min(idx_r + 0.5, YMAX_BC), facecolor="#F5F7F7", edgecolor="none", zorder=0)
    for y_sep in (0.5, 1.5, 2.5, 4.5):
        ax_c.axhline(y_sep, color="#E5E9EC", lw=0.40, zorder=0.5)
    ax_c.axhline(3.5, color="#CBD5E1", lw=0.65, zorder=0.8)  # Matches Panel B Ca-based vs Organic divider

    pct_ticks_c = [0, 25, 50, 100, 150]
    ln_ticks_c = [np.log(1.0 + p / 100.0) for p in pct_ticks_c]
    for p_tk, x_tk in zip(pct_ticks_c, ln_ticks_c):
        if p_tk != 0:
            ax_c.axvline(x_tk, color=GRID_COL, lw=0.42, ls=":", zorder=0.5)
    ax_c.axvline(0.0, color="#1E293B", ls="--", lw=0.78, zorder=1.2)

    trans_c = ax_c.get_yaxis_transform()
    for i, pw in enumerate(order_pw):
        y_center = 5 - i
        ax_c.add_patch(mpatches.Rectangle(
            (-0.048, y_center - 0.46), 0.024, 0.92,
            transform=trans_c, facecolor=PAL_LABEL[pw], edgecolor="none", clip_on=False, zorder=3
        ))
        for cr, dy_c, ccol, cmk, csz in crop_specs:
            row = cm[cm["stratum"] == f"{cr} | {pw}"]
            mu_eb = float(row["eb_mu_ln"].iloc[0])
            se_eb = float(row["eb_se_ln"].iloc[0])
            k_c = int(row["k_studies"].iloc[0])
            lo_eb = mu_eb - 1.96 * se_eb
            hi_eb = mu_eb + 1.96 * se_eb
            yc = y_center + dy_c
            is_sparse = k_c < 5

            if is_sparse:
                ax_c.plot([lo_eb, hi_eb], [yc, yc], color=ccol, lw=1.15,
                          ls=(0, (2.2, 1.4)), alpha=0.90, zorder=3.2)
                ax_c.scatter([mu_eb], [yc], marker=cmk, s=csz, facecolor="white",
                             edgecolor=ccol, linewidths=1.05, zorder=4.3)
                ax_c.text(hi_eb + 0.024, yc, rf"$\it{{k}}$ = {k_c}", ha="left", va="center",
                          fontsize=4.95, color=ccol, fontweight="bold", zorder=4.5)
            else:
                ax_c.plot([lo_eb, hi_eb], [yc, yc], color=ccol, lw=1.35,
                          solid_capstyle="round", alpha=0.90, zorder=3.2)
                ax_c.scatter([mu_eb], [yc], marker=cmk, s=csz, facecolor=ccol,
                             edgecolor="white", linewidths=0.55, zorder=4.2)

    # Explicit upstream evidence-gap anchor for Global-v5 sodic biochar exclusion
    ax_c.text(
        0.52, 2.0, r"Sodic $\it{k}$ = 0" + "\n(excl. in model)",
        ha="left", va="center", fontsize=4.90, fontweight="bold", color=PAL["biochar"],
        linespacing=1.12, zorder=4.8,
    )

    ax_c.set_xlim(-0.04, 0.96)
    ax_c.set_ylim(YMIN_BC, YMAX_BC)
    ax_c.set_xticks(ln_ticks_c)
    ax_c.set_xticklabels([f"{p:+}%" if p != 0 else "0%" for p in pct_ticks_c], fontsize=5.85)
    ax_c.set_yticks([])
    ax_c.set_xlabel("Empirical-Bayes (%, log scale)", fontsize=6.8, labelpad=3.2)
    for sp in ("top", "right", "left"):
        ax_c.spines[sp].set_visible(False)

    # Frameless 3-crop legend cleanly centered in upper accessory strip
    h_c_leg = [
        mlines.Line2D([], [], marker=cmk, ls="none", ms=3.9 if cr != "Maize" else 3.5,
                      mfc=ccol, mec="white", mew=0.45, label=cr)
        for cr, _, ccol, cmk, _ in crop_specs
    ]
    ax_c.legend(
        handles=h_c_leg, loc="lower center", bbox_to_anchor=(0.50, 1.020), ncol=3,
        frameon=False, fontsize=5.35, handlelength=0.95, columnspacing=0.95,
        handletextpad=0.25, borderpad=0.0
    )

    # --- Panel D: Paired Soil Desalinization vs Yield Coupling (Robust Theil-Sen + Bootstrap 95% CI) ---
    ec_c = paired[(paired["ec_T"] > 0) & (paired["ec_C"] > 0)].copy()
    ec_c["ec_lnRR"] = np.log(ec_c["ec_T"] / ec_c["ec_C"])

    def _dominant_core_pw(s):
        vc = s[s.isin(order_pw)].value_counts()
        if not vc.empty:
            top_n = vc.iloc[0]
            tied = [p for p in order_pw if p in vc.index and vc[p] == top_n]
            return tied[0]
        return str(s.iloc[0])

    st = ec_c.groupby("sha", as_index=False).agg(
        ec_m=("ec_lnRR", "mean"), y_m=("yield_lnRR", "mean"),
        pw=("v5_pathway", _dominant_core_pw), n_p=("ec_lnRR", "size")
    )
    rho, pval = spearmanr(st["ec_m"], st["y_m"])
    q_win_pct = ((st["ec_m"] < 0) & (st["y_m"] > 0)).mean() * 100.0
    q_win_n = int(((st["ec_m"] < 0) & (st["y_m"] > 0)).sum())

    XMIN_D, XMAX_D = -2.68, 1.22
    YMIN_D, YMAX_D = -0.68, 2.55

    ax_d.add_patch(mpatches.Rectangle((XMIN_D, 0.0), -XMIN_D, YMAX_D, facecolor="#E6F7F2", alpha=0.58, edgecolor="none", zorder=0))
    ax_d.axvline(0, color="#64748B", ls="--", lw=0.65, zorder=1)
    ax_d.axhline(0, color="#64748B", ls="--", lw=0.65, zorder=1)
    ax_d.grid(color=GRID_COL, lw=0.40, ls=":", zorder=0)

    ax_d.scatter(ec_c["ec_lnRR"], ec_c["yield_lnRR"], s=4.8, color="#94A3B8", alpha=0.22, linewidths=0, zorder=2)

    # Non-parametric Theil-Sen median slope + 2,000-draw bootstrap 95% CI (unclipped!)
    x_st = st["ec_m"].to_numpy()
    y_st = st["y_m"].to_numpy()
    ts_res = theilslopes(y_st, x_st)
    xg = np.linspace(x_st.min(), x_st.max(), 140)
    yg = ts_res.intercept + ts_res.slope * xg
    rng_ts = np.random.default_rng(2026)
    boot_y = np.empty((2000, len(xg)))
    for b_i in range(2000):
        idx_b = rng_ts.integers(0, len(x_st), size=len(x_st))
        try:
            r_b = theilslopes(y_st[idx_b], x_st[idx_b])
            boot_y[b_i] = r_b.intercept + r_b.slope * xg
        except Exception:
            boot_y[b_i] = yg
    ci_lo_d, ci_hi_d = np.nanpercentile(boot_y, [2.5, 97.5], axis=0)
    ax_d.fill_between(xg, ci_lo_d, ci_hi_d, color="#334155", alpha=0.13, linewidth=0, zorder=2.5)
    ax_d.plot(xg, yg, color=INK, lw=1.22, zorder=3.5)

    sub_oth = st[~st["pw"].isin(order_pw)]
    sz_oth = np.clip(12.0 + 2.6 * np.sqrt(sub_oth["n_p"].to_numpy()), 13.0, 26.0)
    ax_d.scatter(sub_oth["ec_m"], sub_oth["y_m"], s=sz_oth, c="#64748B", edgecolor="white", lw=0.42, alpha=0.84, zorder=3.8)
    for pw_k in order_pw:
        sub = st[st["pw"] == pw_k]
        if not sub.empty:
            sz_c = np.clip(16.0 + 3.0 * np.sqrt(sub["n_p"].to_numpy()), 18.0, 32.0)
            ax_d.scatter(sub["ec_m"], sub["y_m"], s=sz_c, c=PAL_LABEL[pw_k], edgecolor="white", lw=0.52, zorder=4.5)

    halo_d = [pe.withStroke(linewidth=1.8, foreground="#EFFAF6")]
    ax_d.text(0.036, 0.965, f"{q_win_pct:.1f}% ({q_win_n}/{len(st)})\nEC ↓ & yield ↑",
              transform=ax_d.transAxes, va="top", ha="left", fontsize=5.25, fontweight="bold",
              color="#0F766E", linespacing=1.12, path_effects=halo_d, zorder=5)

    p_txt = "< 0.001" if pval < 0.001 else f"= {pval:.3f}"
    ax_d.text(0.972, 0.965,
              rf"$\it{{\rho}}$ = −{abs(rho):.2f}" + "\n" + rf"$\it{{P}}$ {p_txt}" + "\n" + rf"$\it{{k}}$ = {len(st)}, $\it{{n}}$ = {len(ec_c)}",
              transform=ax_d.transAxes, va="top", ha="right", fontsize=5.10, fontweight="bold",
              color=INK, linespacing=1.18,
              bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86),
              zorder=6)

    h_core = mpatches.Patch()
    h_oth  = mlines.Line2D([], [], marker="o", ls="none", ms=3.6, mfc="#64748B", mec="white", mew=0.4)
    h_pair = mlines.Line2D([], [], marker="o", ls="none", ms=2.3, mfc="#94A3B8", mec="none", alpha=0.45)
    h_fit  = mpatches.Patch()
    leg_d = ax_d.legend(
        handles=[h_core, h_oth, h_pair, h_fit],
        labels=["Core (B)", "Other", "Pairs", "Theil–Sen CI"],
        handler_map={h_core: MultiDotHandler(), h_fit: LineBandHandler()},
        loc="lower left", bbox_to_anchor=(0.015, 0.042), ncol=2,
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.88,
        fontsize=4.95, columnspacing=0.52, handlelength=1.08, handletextpad=0.24, labelspacing=0.22, borderpad=0.16
    )
    leg_d.set_zorder(6)

    ax_d.set_xlim(XMIN_D, XMAX_D)
    ax_d.set_ylim(YMIN_D, YMAX_D)
    ax_d.set_xticks([-2, -1, 0, 1])
    ax_d.set_xticklabels(["−2", "−1", "0", "1"])
    ax_d.set_yticks([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax_d.set_yticklabels(["−0.5", "0.0", "0.5", "1.0", "1.5", "2.0", "2.5"])
    ax_d.tick_params(axis="y", pad=1.8)
    ax_d.set_xlabel("Soil EC (lnRR)", fontsize=6.8, labelpad=3.2)
    ax_d.set_ylabel("Yield (lnRR)", fontsize=6.8, labelpad=1.5)
    for sp in ("top", "right"):
        ax_d.spines[sp].set_visible(True)
        ax_d.spines[sp].set_color("#CBD5E1")
        ax_d.spines[sp].set_linewidth(0.48)

    # Attached Top & Right Marginal KDEs with dashed median lines + explicit median values
    xk = np.linspace(XMIN_D, XMAX_D, 240)
    kde_x = gaussian_kde(x_st, bw_method=0.45)(xk)
    x_med = float(np.median(x_st))
    x_med_pct = (np.exp(x_med) - 1.0) * 100.0
    ax_dx.fill_between(xk[xk <= 0], 0, kde_x[xk <= 0], color="#0F766E", alpha=0.26, lw=0)
    ax_dx.fill_between(xk[xk >= 0], 0, kde_x[xk >= 0], color="#94A3B8", alpha=0.25, lw=0)
    ax_dx.plot(xk, kde_x, color="#0F766E", lw=0.85)
    ax_dx.axvline(0, color="#64748B", ls="--", lw=0.55)
    ax_dx.axvline(x_med, color="#0F766E", ls="--", lw=0.75)
    ax_dx.axhline(0, color="#94A3B8", lw=0.50)
    ax_dx.text(x_med - 0.52, kde_x.max() * 0.88, f"Med. −{abs(x_med_pct):.0f}%",
               ha="right", va="top", fontsize=4.65, style="italic", color="#0F766E")
    ax_dx.set_xlim(XMIN_D, XMAX_D)
    ax_dx.set_ylim(0, kde_x.max() * 1.15)
    ax_dx.set_xticks([])
    ax_dx.set_yticks([])
    for sp in ax_dx.spines.values():
        sp.set_visible(False)

    yk = np.linspace(YMIN_D, YMAX_D, 240)
    kde_y = gaussian_kde(y_st, bw_method=0.45)(yk)
    y_med = float(np.median(y_st))
    y_med_pct = (np.exp(y_med) - 1.0) * 100.0
    ax_dy.fill_betweenx(yk[yk >= 0], 0, kde_y[yk >= 0], color="#0F766E", alpha=0.26, lw=0)
    ax_dy.fill_betweenx(yk[yk <= 0], 0, kde_y[yk <= 0], color="#94A3B8", alpha=0.25, lw=0)
    ax_dy.plot(kde_y, yk, color="#0F766E", lw=0.85)
    ax_dy.axhline(0, color="#64748B", ls="--", lw=0.55)
    ax_dy.axhline(y_med, color="#0F766E", ls="--", lw=0.75)
    ax_dy.axvline(0, color="#94A3B8", lw=0.50)
    ax_dy.text(kde_y.max() * 0.16, 1.38, f"Med.\n+{y_med_pct:.0f}%",
               ha="left", va="bottom", fontsize=4.55, style="italic", color="#0F766E", linespacing=1.08)
    ax_dy.set_ylim(YMIN_D, YMAX_D)
    ax_dy.set_xlim(0, kde_y.max() * 1.04)
    ax_dy.set_xticks([])
    ax_dy.set_yticks([])
    for sp in ax_dy.spines.values():
        sp.set_visible(False)

    # Lock ALL THREE bottom-row x-axis labels to ONE exact figure-coordinate baseline (Y0_BOT - 0.052)!
    # Center Panel B's x-label cleanly under its data span [DATA_XMIN_B, DATA_XMAX_B]!
    fig.canvas.draw()
    b_label_x = (0.5 * (DATA_XMIN_B + DATA_XMAX_B) - DATA_XMIN_B) / (XMAX_B - DATA_XMIN_B)
    ax_b.xaxis.set_label_coords(b_label_x, -0.052 / H_BOT)
    ax_c.xaxis.set_label_coords(0.5, -0.052 / H_BOT)
    ax_d.xaxis.set_label_coords(0.5, -0.052 / H_BOT)

    # Bold uppercase panel letters aligned on exact horizontal/vertical axes!
    for x, y, ch in [(0.008, 0.972, "A"), (0.008, 0.484, "B"), (0.436, 0.484, "C"), (0.684, 0.484, "D")]:
        fig.text(x, y, ch, fontsize=10.0, fontweight="bold", color=INK)

    audit_text_overlaps(fig, "Fig1")
    save_fig(fig, "Fig1_Global_Pedology_and_Meta_v5", tight=False)


# =============================================================================
# FIGURE 2: Co-Application Synergy, Fixed-Crop Choice Inversion, Diverging Sensitivity & Correlated MC
# =============================================================================
def plot_fig2():
    s_df = pd.read_csv(TABLES / "Global_v5_Scenario_Summary.csv").set_index("scenario_id")
    mc = pd.read_csv(TABLES / "Global_v5_MonteCarlo_Draws.csv")
    mcs_df = pd.read_csv(TABLES / "Global_v5_MC_Stability_Summary.csv").set_index("metric")
    inv_df = pd.read_csv(TABLES / "Global_v5_Objective_Inversion_Audit.csv").set_index("contrast_id")
    r64 = pd.read_csv(TABLES / "Global_v5_Pathway_Ranking_Stability.csv")
    gp_f2 = pd.read_csv(TABLES / "Global_v5_Grid_Probability.csv")

    class IQRWhiskerHandler(HandlerBase):
        """Draw thin 90% CI whisker overlaid by centered thick IQR bar."""
        def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
            cy = ydescent + height * 0.5
            x0, x1 = xdescent + width * 0.04, xdescent + width * 0.96
            xi0, xi1 = xdescent + width * 0.27, xdescent + width * 0.73
            l_ci = mlines.Line2D([x0, x1], [cy, cy], color="#52606D", lw=0.85, transform=trans)
            l_iqr = mlines.Line2D([xi0, xi1], [cy, cy], color="#475569", lw=2.45, solid_capstyle="round", transform=trans)
            return [l_ci, l_iqr]

    fig = plt.figure(figsize=(W_FULL, 128.0 * MM), facecolor="white")

    # =========================================================================
    # ARCHITECTURAL SUBPLOT GRID (Locked outer edges, tight gutters & 64-regime phase lattice)
    #   Left outer edge:  x = 0.058 (ax_a & ax_c1)
    #   Right outer edge: x = 0.988 (ax_b2 & ax_d)
    #   Internal column alignment: ax_a right = ax_c2 right = 0.404!
    #   Row 1 main bodies [Y0_TOP = 0.576, Y1_TOP = 0.908] (H_TOP = 0.332): ax_a, ax_b1 (NPV), ax_b2 (64-regime lattice)
    #   Row 2 main bodies [Y0_BOT = 0.082, Y1_BOT = 0.394] (H_BOT = 0.312): ax_c1, ax_c2, ax_c3, ax_d
    # =========================================================================
    Y0_TOP, H_TOP = 0.576, 0.332
    Y0_BOT, H_BOT = 0.082, 0.312

    ax_a  = fig.add_axes([0.058, Y0_TOP, 0.346, H_TOP])  # right = 0.404
    ax_b1 = fig.add_axes([0.556, Y0_TOP, 0.188, H_TOP])  # right = 0.744
    ax_b2 = fig.add_axes([0.818, Y0_TOP, 0.170, H_TOP])  # right = 0.988

    ax_c1 = fig.add_axes([0.058, Y0_BOT, 0.167, H_BOT])
    ax_c2 = fig.add_axes([0.237, Y0_BOT, 0.167, H_BOT])  # right = 0.404 (matches ax_a!)
    ax_c3 = fig.add_axes([0.416, Y0_BOT, 0.167, H_BOT])  # gutters = 0.012, right = 0.583
    ax_d  = fig.add_axes([0.706, Y0_BOT, 0.282, H_BOT])  # right = 0.988 (matches ax_b2!)

    # --- Panel A: Pathway Allocation, Usable-Cap Funnel Bridge, Matched-Set Switching & Co-App Advantage ---
    scens_a = [
        ("A1_v5_fixed_crop",         "Grain\npotential"),
        ("A1_v5_fixed_crop_matched", "Grain max\n(matched)"),
        ("E0_v5_fixed_crop",         "Profit max\n(fixed)"),
        ("E0_v5_primary",            "Profit max\n(E0)"),
        ("E0_v5_no_coapp",           "Solo\nonly"),
        ("E0_v5_organic_only",       "Organic\nonly"),
    ]
    mats_ord = ["gypsum_manure", "gypsum", "manure", "biochar", "compost", "straw"]
    x_a = np.arange(len(scens_a))
    usable_cap_mha = float(s_df.loc["E0_v5_primary", "usable_land_cap_Mha"])
    irr_phys_mha_f2 = float(gp_f2["background_physical_ha"].sum() / 1e6)

    # Start dotted usable-cap line cleanly at right edge of Grain potential bar so it never cuts through US$1.48B
    ax_a.plot([0.30, 5.45], [usable_cap_mha, usable_cap_mha], color="#64748B", lw=0.72, ls=":", zorder=1.6)
    ax_a.axvline(2.5, ymin=0.0, ymax=0.83, color="#CBD5E1", lw=0.60, ls="--", zorder=1)
    bottom = np.zeros(len(scens_a))
    for m in mats_ord:
        vals = np.array([float(s_df.loc[sid, f"area_{m}_Mha"]) for sid, _ in scens_a])
        ax_a.bar(x_a, vals, width=0.58, bottom=bottom, color=PAL[m], edgecolor="white",
                 linewidth=0.45, label=NICE_NAME[m], zorder=3)
        bottom += vals

    for idx, (sid, _) in enumerate(scens_a):
        tot_a = bottom[idx]
        g_mt = float(s_df.loc[sid, "incremental_grain_6yr_Mt"])
        npv_b = float(s_df.loc[sid, "farmer_npv_BUSD"])
        is_e0 = (sid == "E0_v5_primary")
        ax_a.text(idx, tot_a + 0.05, f"US${fmt_half_up(npv_b, 2)}B", ha="center", va="bottom",
                  fontsize=4.65, fontweight="bold", color="#0F766E" if is_e0 else INK, zorder=5)
        ax_a.text(idx, tot_a + 0.24, f"{fmt_half_up(g_mt, 1)} Mt", ha="center", va="bottom",
                  fontsize=4.45, color=SLATE, zorder=5)

    m_row = inv_df.loc["FixedCrop_Matched_PureObjective"]
    sw_match_pct = float(m_row["pure_switch_pct"])
    gyp_sav_pct = (1.0 - float(s_df.loc["E0_v5_primary", "gypsum_used_6yr_Mt"]) /
                   float(s_df.loc["E0_v5_no_coapp", "gypsum_used_6yr_Mt"])) * 100.0

    y_br1 = 3.06
    ax_a.plot([1.0, 1.0, 2.0, 2.0], [y_br1 - 0.08, y_br1, y_br1, y_br1 - 0.08],
              color="#475569", lw=0.65, zorder=4)
    ax_a.text(1.5, y_br1 + 0.04, f"{fmt_half_up(sw_match_pct, 1)}% switch",
              ha="center", va="bottom", fontsize=4.65, fontweight="bold", color="#334155")

    y_br2 = 3.06
    ax_a.plot([3.0, 3.0, 4.0, 4.0], [y_br2 - 0.08, y_br2, y_br2, y_br2 - 0.08],
              color="#0F766E", lw=0.70, zorder=4)
    ax_a.text(3.5, y_br2 + 0.04, f"−{fmt_half_up(gyp_sav_pct, 0)}% gypsum",
              ha="center", va="bottom", fontsize=4.65, fontweight="bold", color="#0F766E")

    # Clean usable-cap label centered strictly above Organic-only & below 2.95 dotted line (zero gridline/text collision!)
    ax_a.text(
        5.00, usable_cap_mha - 0.08,
        f"Usable cap\n{usable_cap_mha:.2f} Mha",
        ha="center", va="top", fontsize=4.65, color=SLATE, style="italic", linespacing=1.10, zorder=5,
    )

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([lbl for _, lbl in scens_a], fontsize=4.95, linespacing=1.05, color=INK)
    for t_i, t_lbl in enumerate(ax_a.get_xticklabels()):
        if scens_a[t_i][0] == "E0_v5_primary":
            t_lbl.set_fontweight("bold")
            t_lbl.set_color("#0F766E")
    ax_a.set_xlabel("Reclamation scenario", fontsize=6.4, labelpad=3.0)
    ax_a.set_ylabel("Allocated irrigated area (Mha)", fontsize=6.7, labelpad=2.5)
    ax_a.set_ylim(0, 3.58)
    ax_a.set_yticks([0, 1, 2, 3])
    ax_a.grid(axis="y", color=GRID_COL, lw=0.42, ls=":", zorder=0)

    ax_a.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.020), ncol=3, frameon=False,
        fontsize=5.15, columnspacing=0.75, handlelength=1.00, handletextpad=0.28,
        labelspacing=0.26, borderpad=0.0
    )

    # --- Panel B (Left): E0-Anchored Diverging NPV Tornado (Dedicated Non-Pathway Diverging Hues) ---
    sens_labels = {
        "E0_v5_no_attenuation":        "Zero attenuation (1.0×)",
        "E_L_v5_logistics_35pct":      "Logistics −35%, gypsum −25%",
        "E0_v5_raw_meta":              "Unshrunk REML effects",
        "E0_v5_primary":               "Primary optimum (E0)",
        "E0_v5_norm_paddy_450":        r"Paddy cap ($\leq$ US\$450 t$\mathrm{^{-1}}$)",
        "E0_v5_gm_livestock_only":     "Livestock manure G+M only",
        "E0_v5_water_shadow_effluent": "Shadow water + effluent",
        "E0_v5_uniform_cost":          "Uniform China cost",
        "E0_v5_rapid_decay":           "Rapid decay (Year 6 = 0.25)",
        "E0_v5_obs_sd_scaled":         "Observed-SD subset (+22.5%)",
        "E0_v5_organic_only":          "Organic pathways only",
        "E0_v5_tenant_2yr":            "2-year tenant horizon",
    }
    sens_ids = sorted(sens_labels.keys(), key=lambda sid: float(s_df.loc[sid, "farmer_npv_BUSD"]))
    sens_list = [(sid, sens_labels[sid]) for sid in sens_ids]

    y_b = np.arange(len(sens_list))
    e0_npv = float(s_df.loc["E0_v5_primary", "farmer_npv_BUSD"])
    e0_area = float(s_df.loc["E0_v5_primary", "allocated_crop_area_Mha"])

    for i, (sid, _) in enumerate(sens_list):
        if sid == "E0_v5_primary":
            ax_b1.axhspan(i - 0.48, i + 0.48, facecolor="#E6F4F1", edgecolor="none", zorder=0.5)
        elif i % 2 == 1:
            ax_b1.axhspan(i - 0.48, i + 0.48, facecolor=BAND_COL, edgecolor="none", zorder=0)

    # Dedicated diverging palette fully decoupled from Gypsum (#0072B2) and Straw (#E69F00)!
    COL_UP = "#334155"  # Deep Slate (Above E0)
    COL_DN = "#BE4B5C"  # Muted Rose-Crimson (Below E0)
    COL_E0 = "#0F766E"

    for i, (sid, lbl) in enumerate(sens_list):
        npv_v = float(s_df.loc[sid, "farmer_npv_BUSD"])
        if sid == "E0_v5_primary":
            ax_b1.scatter([e0_npv], [i], marker="D", s=24, color=COL_E0, edgecolor="white", lw=0.6, zorder=5)
            ax_b1.text(e0_npv + 0.14, i, f"US${fmt_half_up(e0_npv, 2)}B", va="center", ha="left",
                       fontsize=4.85, fontweight="bold", color=COL_E0, zorder=5)
            continue

        d_npv = npv_v - e0_npv
        c1 = COL_UP if d_npv >= 0 else COL_DN
        ax_b1.barh(i, d_npv, left=e0_npv, height=0.58, color=c1, alpha=0.84, edgecolor="none", zorder=3)
        if d_npv >= 0:
            ax_b1.text(npv_v + 0.10, i, f"US${fmt_half_up(npv_v, 2)}B", va="center", ha="left", fontsize=4.65, color=INK, zorder=5)
        else:
            x_t1 = min(npv_v - 0.10, e0_npv - 0.12)
            ax_b1.text(x_t1, i, f"US${fmt_half_up(npv_v, 2)}B", va="center", ha="right", fontsize=4.65, color=INK, zorder=5)

    ax_b1.axvline(e0_npv, color=COL_E0, lw=0.95, zorder=4)
    ax_b1.set_yticks(y_b)
    ax_b1.set_yticklabels([lbl for _, lbl in sens_list], fontsize=5.15, color=INK)
    for tick_lbl, (sid, _) in zip(ax_b1.get_yticklabels(), sens_list):
        if sid == "E0_v5_primary":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(COL_E0)

    ax_b1.set_ylim(-0.48, len(sens_list) - 0.52)
    B1_XMIN, B1_XMAX = -0.92, 5.28
    ax_b1.set_xlim(B1_XMIN, B1_XMAX)
    ax_b1.set_xticks([0, 1, 2, 3, 4])
    ax_b1.set_xticklabels(["0", "1", "2", "3", "4"], fontsize=5.75)
    ax_b1.spines["bottom"].set_bounds(0.0, 4.0)
    ax_b1.set_xlabel("6-year farmer NPV (US$ billion)", fontsize=6.4, labelpad=3.0)
    ax_b1.grid(axis="x", color=GRID_COL, lw=0.40, ls=":", zorder=0)

    ax_b1.text(e0_npv - 0.14, 1.022, "← Below E0", transform=ax_b1.get_xaxis_transform(),
               ha="right", va="bottom", fontsize=4.95, fontweight="bold", color=COL_DN, clip_on=False)
    ax_b1.text(e0_npv + 0.14, 1.022, "Above →", transform=ax_b1.get_xaxis_transform(),
               ha="left", va="bottom", fontsize=4.95, fontweight="bold", color=COL_UP, clip_on=False)

    # --- Panel B (Right): 64-Regime Factorial Leadership & Ca-Share Phase Lattice (4 Effect x 4 Pers. x 4 Supply) ---
    eff_order = [
        ("GM_Parity_With_Gypsum", "G+M =\nGypsum"),
        ("GM_CR2_Lower95",        "G+M CR2\nlow (+42%)"),
        ("ObsSD_Calibrated",      "Obs.-SD\n(+22.5%)"),
        ("Base_CHE_EB",           "Base EB\n(+35.5%)"),
    ]
    pers_order = [
        ("sustained_6yr",     "Sust.\n(0.86)"),
        ("equal_persistence", "Equal\n(0.75)"),
        ("rapid_decay",       "Rapid\n(0.60)"),
        ("rapid_decay_equal", "Rapid =\n(0.25)"),
    ]
    # 2x2 supply sub-tile offsets inside each 1x1 cell (col_sub, row_sub)
    sup_quads = [
        ("Base_supply",     0.0, 0.5),
        ("Expanded_man_2x", 0.5, 0.5),
        ("Tight_manure_50", 0.0, 0.0),
        ("Tight_gypsum_25", 0.5, 0.0),
    ]
    halo_dark = [pe.withStroke(linewidth=1.5, foreground="#0F172A")]
    n_gyp_win = int((r64["rank1_pathway"] == "gypsum").sum())
    n_gm_win = int((r64["rank1_pathway"] == "gypsum_manure").sum())

    for r_i, (eff_k, _) in enumerate(eff_order):
        for c_i, (pers_k, _) in enumerate(pers_order):
            sub_cell = r64[(r64["effect_regime"] == eff_k) & (r64["persistence_regime"] == pers_k)]
            for sup_k, dx_s, dy_s in sup_quads:
                row_s = sub_cell[sub_cell["supply_regime"] == sup_k].iloc[0]
                pw_w = str(row_s["rank1_pathway"])
                col_t = PAL["gypsum_manure"] if pw_w == "gypsum_manure" else PAL["gypsum"]
                ax_b2.add_patch(mpatches.Rectangle(
                    (c_i + dx_s, r_i + dy_s), 0.5, 0.5,
                    facecolor=col_t, alpha=0.88, edgecolor="white", linewidth=0.45, zorder=2
                ))
            # Crisp macro-cell divider frame
            ax_b2.add_patch(mpatches.Rectangle(
                (c_i, r_i), 1.0, 1.0,
                facecolor="none", edgecolor="white", linewidth=1.35, zorder=3.5
            ))
            # Highlight EXACT E0 sub-tile (Base_CHE_EB x sustained_6yr x Base_supply, top-left quadrant!)
            if eff_k == "Base_CHE_EB" and pers_k == "sustained_6yr":
                ax_b2.add_patch(mpatches.Rectangle(
                    (c_i + 0.03, r_i + 0.52), 0.45, 0.45,
                    facecolor="none", edgecolor="#FDE047", linewidth=1.35, zorder=4.4
                ))
            med_ca = float(sub_cell["ca_pathways_share_pct"].median())
            ax_b2.text(
                c_i + 0.5, r_i + 0.5, f"{fmt_half_up(med_ca, 0)}%",
                ha="center", va="center", fontsize=5.10, fontweight="bold", color="white",
                path_effects=halo_dark, zorder=5,
            )

    ax_b2.set_xlim(0.0, 4.0)
    ax_b2.set_ylim(0.0, 4.0)
    ax_b2.set_xticks([0.5, 1.5, 2.5, 3.5])
    ax_b2.set_xticklabels([lbl for _, lbl in pers_order], fontsize=4.80, linespacing=1.04, color=INK)
    ax_b2.set_yticks([0.5, 1.5, 2.5, 3.5])
    ax_b2.set_yticklabels([lbl for _, lbl in eff_order], fontsize=4.75, linespacing=1.04, color=INK)
    ax_b2.tick_params(axis="both", length=0, pad=2.0)
    for sp in ("top", "right", "left", "bottom"):
        ax_b2.spines[sp].set_visible(True)
        ax_b2.spines[sp].set_color("#94A3B8")
        ax_b2.spines[sp].set_linewidth(0.50)
    ax_b2.set_xlabel("Year-6 persistence (Ca %)", fontsize=6.1, labelpad=2.8)

    hb2_g = mpatches.Patch(facecolor=PAL["gypsum"], alpha=0.88, edgecolor="none", label=f"Gyp ({n_gyp_win}/64)")
    hb2_m = mpatches.Patch(facecolor=PAL["gypsum_manure"], alpha=0.88, edgecolor="none", label=f"G+M ({n_gm_win}/64)")
    hb2_e = mpatches.Patch(facecolor=PAL["gypsum_manure"], alpha=0.88, edgecolor="#EAB308", lw=1.2, label="E0")
    ax_b2.legend(
        handles=[hb2_g, hb2_m, hb2_e], loc="lower center", bbox_to_anchor=(0.48, 1.014),
        ncol=3, frameon=False, fontsize=4.45, handlelength=0.78, columnspacing=0.45,
        handletextpad=0.20, borderpad=0.0,
    )
    ax_b2.text(
        0.50, 1.095, "2×2 caps: Base, 2×M (top) · ½M, ¼G (bot)",
        transform=ax_b2.transAxes, ha="center", va="bottom",
        fontsize=4.20, color=SLATE, style="italic", clip_on=False,
    )

    # --- Panel C: 500-Draw Correlated Monte Carlo Aggregate Distributions (True Half-Eye KDE) ---
    mc_specs = [
        (ax_c1, "area_Mha",        "Viable area (Mha)",          "#0F766E", e0_area,
         lambda v: f"{fmt_half_up(v, 2)} Mha", 1.15, 3.25, [1.5, 2.0, 2.5, 3.0]),
        (ax_c2, "grain_6yr_Mt",    "6-year grain (Mt)",          "#0072B2", float(s_df.loc["E0_v5_primary", "incremental_grain_6yr_Mt"]),
         lambda v: f"{fmt_half_up(v, 2)} Mt",  6.0, 41.5, [10, 20, 30, 40]),
        (ax_c3, "farmer_npv_BUSD", "6-year NPV (US$ billion)",   "#C84B0F", e0_npv,
         lambda v: f"US${fmt_half_up(v, 2)}B", 0.0,  8.6, [0, 2, 4, 6, 8]),
    ]
    for ax_m, col, xl, color, pt_val, fmt_med, xmin_m, xmax_m, xticks_m in mc_specs:
        v = mc[col].to_numpy()
        p5, p25, p50, p75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
        kde_fn = gaussian_kde(v, bw_method=0.34)
        xg = np.linspace(xmin_m, xmax_m, 260)
        kde_v = kde_fn(xg)

        ax_m.hist(v, bins=22, color=color, alpha=0.13, edgecolor="white", linewidth=0.30, density=True, zorder=1.8)
        ax_m.fill_between(xg, 0.0, kde_v, where=(xg >= p5) & (xg <= p95),
                          color=color, alpha=0.24, lw=0, interpolate=True, zorder=2.5)
        ax_m.fill_between(xg, 0.0, kde_v, where=(xg <= p5),
                          color=color, alpha=0.07, lw=0, interpolate=True, zorder=2.2)
        ax_m.fill_between(xg, 0.0, kde_v, where=(xg >= p95),
                          color=color, alpha=0.07, lw=0, interpolate=True, zorder=2.2)
        ax_m.plot(xg, kde_v, color=color, lw=1.15, zorder=3.5)

        h_med_k = float(kde_fn(p50)[0])
        h_e0_k = float(kde_fn(pt_val)[0])
        ax_m.plot([p50, p50], [0.0, h_med_k], color=color, lw=1.35, zorder=4.0)
        ax_m.plot([pt_val, pt_val], [0.0, h_e0_k], color=INK, ls="--", lw=0.95, zorder=4.5)

        ymax = max(ax_m.get_ylim()[1], float(kde_v.max()) * 1.08)
        y_bar = -ymax * 0.088
        ax_m.axhline(0, color="#94A3B8", lw=0.45, zorder=1.5)
        ax_m.plot([p5, p95], [y_bar, y_bar], color=color, lw=0.85, zorder=5)
        ax_m.plot([p25, p75], [y_bar, y_bar], color=color, lw=2.45, solid_capstyle="round", zorder=5.2)
        ax_m.scatter([p50], [y_bar], s=22, facecolor=color, edgecolor="white", lw=0.60, zorder=5.5)
        ax_m.scatter([pt_val], [y_bar], marker="D", s=12.5, facecolor="white", edgecolor=INK, lw=0.72, zorder=6)

        ax_m.set_xlim(xmin_m, xmax_m)
        ax_m.set_ylim(-ymax * 0.175, ymax * 1.06)
        ax_m.set_xticks(xticks_m)
        ax_m.tick_params(axis="x", labelsize=5.85)
        ax_m.set_xlabel(xl, fontsize=6.6, labelpad=3.2)
        ax_m.set_yticks([])
        ax_m.spines["left"].set_visible(False)
        ax_m.grid(axis="x", color=GRID_COL, lw=0.38, ls=":", zorder=0)

        ci_txt = f"[{fmt_half_up(p5, 2)}–{fmt_half_up(p95, 2)}]"
        ax_m.text(0.5, 1.080, fmt_med(p50), transform=ax_m.transAxes,
                  ha="center", va="bottom", fontsize=5.60, fontweight="bold", color=color, clip_on=False)
        ax_m.text(0.5, 1.012, ci_txt, transform=ax_m.transAxes,
                  ha="center", va="bottom", fontsize=4.90, color=SLATE, clip_on=False)

    ax_c1.set_ylabel("Probability density\n(500 Monte Carlo draws)", fontsize=6.6, labelpad=3.0)
    ax_c1.spines["left"].set_visible(True)

    # Unified bottom-row legend order matching Panel D: Median | IQR / 90% CI | E0
    h_med = mlines.Line2D([], [], color="#334155", lw=1.35, label="Median")
    h_ci9 = mpatches.Patch()
    h_e0  = mlines.Line2D([], [], color=INK, ls="--", lw=0.95, marker="D", ms=3.0, mfc="white", mec=INK, mew=0.65, label="E0")
    ax_c2.legend(
        handles=[h_med, h_ci9, h_e0], labels=["Median", "IQR / 90% CI", "E0"],
        handler_map={h_ci9: IQRWhiskerHandler()},
        loc="lower center", bbox_to_anchor=(0.50, 1.158),
        ncol=3, frameon=False, fontsize=5.30, handlelength=1.25, columnspacing=0.95,
        handletextpad=0.30, borderpad=0.0
    )

    # --- Panel D: 6-Pathway Allocation Uncertainty Across 500 MC Draws (Reflected Non-Negative Raincloud) ---
    pw_d_specs = [
        ("gypsum_manure", "gypsum_manure_Mha", "area_gypsum_manure_Mha"),
        ("gypsum",        "gypsum_Mha",        "area_gypsum_Mha"),
        ("manure",        "manure_Mha",        "area_manure_Mha"),
        ("straw",         "straw_Mha",         "area_straw_Mha"),
        ("compost",       "compost_Mha",       "area_compost_Mha"),
        ("biochar",       "biochar_Mha",       "area_biochar_Mha"),
    ][::-1]

    gs_rank1_pct = float((mc["gypsum_manure_Mha"] > mc[["gypsum_Mha", "manure_Mha", "compost_Mha", "biochar_Mha", "straw_Mha"]].max(axis=1)).mean() * 100.0)
    gyp_rank1_pct = float((mc["gypsum_Mha"] > mc[["gypsum_manure_Mha", "manure_Mha", "compost_Mha", "biochar_Mha", "straw_Mha"]].max(axis=1)).mean() * 100.0)
    ca_rank1_pct = float(mcs_df.loc["prob_ca_pathways_rank1", "median"])
    ca_gt50_pct = float(mcs_df.loc["prob_ca_pathways_gt50pct_area", "median"])
    rng_d = np.random.default_rng(2026)
    DATA_XMAX_D = 2.50
    XMIN_D, XMAX_D = -0.12, 3.54

    # Subtle mechanistic group divider matching Fig 1B/C: Ca-based (top 2) vs Organic-only (bottom 4)
    ax_d.axhline(3.5, color="#CBD5E1", lw=0.65, zorder=0.8)
    for x_tk_d in (0.5, 1.0, 1.5, 2.0, 2.5):
        ax_d.axvline(x_tk_d, color=GRID_COL, lw=0.38, ls=":", zorder=0.4)

    for i, (mkey, mc_col, e0_col) in enumerate(pw_d_specs):
        col = PAL[mkey]
        v = mc[mc_col].to_numpy()
        p5, p25, p50, p75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
        e0_v = float(s_df.loc["E0_v5_primary", e0_col])
        lt01_pct = float((v < 0.01).mean() * 100.0)

        if i % 2 == 1:
            ax_d.axhspan(i - 0.48, i + 0.48, facecolor=BAND_COL, edgecolor="none", zorder=0)

        sub_idx = rng_d.choice(len(v), size=min(180, len(v)), replace=False)
        jit = rng_d.uniform(-0.26, -0.09, size=len(sub_idx))
        ax_d.scatter(v[sub_idx], np.full(len(sub_idx), float(i)) + jit,
                     s=3.2, color=col, alpha=0.17, edgecolors="none", zorder=2)

        # Boundary-reflected non-negative KDE on [0, inf)
        if np.std(v) > 0.025 and p95 > 0.04:
            xg = np.linspace(0.0, min(2.52, max(p95 * 1.12, 0.20)), 140)
            try:
                v_ref = np.concatenate([v, -v])
                kd = 2.0 * gaussian_kde(v_ref, bw_method=0.35)(xg)
                kd_norm = kd / max(kd.max(), 1e-9) * 0.34
                ax_d.fill_between(xg, i + 0.04, i + 0.04 + kd_norm, color=col, alpha=0.22, lw=0, zorder=2.5)
                ax_d.plot(xg, i + 0.04 + kd_norm, color=col, lw=0.75, alpha=0.80, zorder=2.8)
            except Exception:
                pass

        ax_d.plot([p5, p95], [i, i], color="#52606D", lw=0.80, zorder=3.5)
        ax_d.plot([p25, p75], [i, i], color=col, lw=2.55, solid_capstyle="round", zorder=4.0)
        ax_d.scatter([p50], [i], s=22, facecolor=col, edgecolor="white", lw=0.65, zorder=4.6)
        ax_d.scatter([e0_v], [i], marker="D", s=13.5, facecolor="white", edgecolor=INK, lw=0.75, zorder=5.0)

        # Exact 1-decimal closure: 51.4% + 40.2% = 91.6%!
        if mkey == "gypsum_manure":
            lbl_r = f"#1 in {fmt_half_up(gs_rank1_pct, 1)}%"
            col_r, fw_r = "#0F766E", "bold"
        elif mkey == "gypsum":
            lbl_r = f"#1 in {fmt_half_up(gyp_rank1_pct, 1)}%"
            col_r, fw_r = PAL["gypsum"], "bold"
        elif mkey == "biochar":
            lbl_r = f"{fmt_half_up(lt01_pct, 0)}% < 0.01"
            col_r, fw_r = PAL["biochar"], "bold"
        elif mkey == "compost":
            lbl_r = f"{fmt_half_up(lt01_pct, 0)}% < 0.01"
            col_r, fw_r = SLATE, "normal"
        else:
            lbl_r = f"Med {fmt_half_up(p50, 2)}"
            col_r, fw_r = SLATE, "normal"
        ax_d.text(XMAX_D - 0.02, i, lbl_r, ha="right", va="center", fontsize=5.10, fontweight=fw_r, color=col_r, zorder=5.5)

    ax_d.text(2.46, 0.72, f"Ca pathways #1: {fmt_half_up(ca_rank1_pct, 1)}%",
              ha="right", va="bottom", fontsize=4.95, fontweight="bold", color="#0F766E", zorder=5.5)
    ax_d.text(2.46, 0.56, f">50% of area: {fmt_half_up(ca_gt50_pct, 1)}%",
              ha="right", va="top", fontsize=4.85, color=SLATE, zorder=5.5)

    ax_d.axvline(0.0, color="#94A3B8", lw=0.55, zorder=1)
    ax_d.set_yticks(np.arange(len(pw_d_specs)))
    ax_d.set_yticklabels([NICE_NAME[m] for m, _, _ in pw_d_specs], fontsize=5.9, color=INK)
    ax_d.set_ylim(-0.48, len(pw_d_specs) - 0.52)
    ax_d.set_xlim(XMIN_D, XMAX_D)
    ax_d.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax_d.set_xticklabels(["0", "0.5", "1.0", "1.5", "2.0", "2.5"], fontsize=5.85)
    ax_d.spines["bottom"].set_bounds(0.0, DATA_XMAX_D)
    ax_d.set_xlabel("Allocated area (Mha)", fontsize=6.6, labelpad=3.2)

    hd_med = mlines.Line2D([], [], ls="", marker="o", ms=3.8, mfc="#475569", mec="white", mew=0.5, label="Median")
    hd_iqr = mpatches.Patch()
    hd_e0  = mlines.Line2D([], [], ls="", marker="D", ms=3.2, mfc="white", mec=INK, mew=0.75, label="E0")
    ax_d.legend(
        handles=[hd_med, hd_iqr, hd_e0], labels=["Median", "IQR / 90% CI", "E0"],
        handler_map={hd_iqr: IQRWhiskerHandler()},
        loc="lower left", bbox_to_anchor=(-0.02, 1.158),
        ncol=3, frameon=False, fontsize=5.15, handlelength=1.05, columnspacing=0.70,
        handletextpad=0.25, borderpad=0.0
    )
    ax_d.text(XMAX_D - 0.02, 1.018, "Rank / Mha", transform=ax_d.get_xaxis_transform(),
              ha="right", va="bottom", fontsize=4.95, fontweight="bold", color=SLATE, clip_on=False)

    # Lock Row-1 & Row-2 x-axis labels cleanly under data spans on exact shared baselines!
    fig.canvas.draw()
    ax_a.xaxis.set_label_coords(0.5, -0.064 / H_TOP)
    b1_lx = (2.0 - B1_XMIN) / (B1_XMAX - B1_XMIN)
    ax_b1.xaxis.set_label_coords(b1_lx, -0.064 / H_TOP)
    ax_b2.xaxis.set_label_coords(0.5, -0.064 / H_TOP)
    for ax_r2 in (ax_c1, ax_c2, ax_c3):
        ax_r2.xaxis.set_label_coords(0.5, -0.052 / H_BOT)
    d_lx = (1.25 - XMIN_D) / (XMAX_D - XMIN_D)
    ax_d.xaxis.set_label_coords(d_lx, -0.052 / H_BOT)
    # Lock left outer y-axis labels (Panel A & Panel C) to exact same outer left edge (x ~ 0.017, zero clipping!)
    ax_a.yaxis.set_label_coords(-0.028 / 0.346, 0.5)
    ax_c1.yaxis.set_label_coords(-0.011 / 0.167, 0.5)

    # Bold uppercase panel tags aligned on exact horizontal/vertical axes!
    for x, y, ch in [(0.006, 0.968, "A"), (0.418, 0.968, "B"), (0.006, 0.462, "C"), (0.604, 0.462, "D")]:
        fig.text(x, y, ch, fontsize=10.0, fontweight="bold", color=INK)

    audit_text_overlaps(fig, "Fig2")
    save_fig(fig, "Fig2_CoApplication_and_Choice_Inversion_v5", tight=False)


# =============================================================================
# FIGURE 3: Grain-NPV Pareto, Persistence Threshold, Manure Haul D*, GSASmap Audit
# =============================================================================
def draw_grain_opportunity_cost(ax, frontier):
    """Show both frontiers relative to their own profit optima and the fixed-crop area shifts."""
    cases = [
        ("FixedCrop_Matched", "Fixed crop shares", 0.50, "s", INK, (0, (3, 1.8)), (0.31, 66)),
        ("FreeCrop_Matched", "Flexible crop mix", 0.70, "o", SLATE, "-", (0.74, 114)),
    ]
    handles = []
    for case, label, floor, marker, color, style, label_at in cases:
        rows = frontier.loc[frontier["frontier_type"] == case].set_index("lambda_grain_weight").sort_index()
        grain = rows["incremental_grain_6yr_Mt"] - rows.loc[0.0, "incremental_grain_6yr_Mt"]
        loss = 1000 * rows["npv_loss_vs_E0_BUSD"]
        ax.plot(grain, loss, lw=1.22, ls=style, color=color, zorder=3)
        ax.plot(grain.loc[floor], loss.loc[floor], marker, ms=4.2, mfc="white", mec=color, mew=1.0, zorder=4)
        ax.annotate(f"US${fmt_half_up(loss.iloc[-1], 1)}M", (grain.iloc[-1], loss.iloc[-1]),
                    xytext=(-3.5 if case == "FreeCrop_Matched" else 3.0, 2.0 if case == "FreeCrop_Matched" else 0.0),
                    textcoords="offset points",
                    ha="right" if case == "FreeCrop_Matched" else "left",
                    va="bottom" if case == "FreeCrop_Matched" else "center",
                    fontsize=4.85, color=color, zorder=4)
        # Use Unicode λ so US$ never collides with matplotlib mathtext $ delimiters!
        ax.annotate(f"λ = {floor:.2f}: US${fmt_half_up(loss.loc[floor], 1)}M",
                    (grain.loc[floor], loss.loc[floor]),
                    xytext=label_at, ha="center", va="bottom", fontsize=5.00, fontweight="bold", color=color,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.55, shrinkA=1.1, shrinkB=3.2), zorder=4)
        handles.append(mlines.Line2D([], [], lw=1.15, ls=style, color=color, marker=marker,
                                     mfc="white", ms=3.5, mew=0.85, label=label))

    ax.set(xlim=(-0.005, 1.32), ylim=(-4, 330), yticks=[0, 100, 200, 300])
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2], ["0", "0.2", "0.4", "0.6", "0.8", "1.0", "1.2"])
    ax.tick_params(length=2.2, width=0.5, labelsize=5.55, pad=2.0)
    ax.set_xlabel("6-year grain gain vs. profit optimum (Mt)", fontsize=6.4, labelpad=2.6)
    ax.set_ylabel("Farmer NPV forgone (US$ million)", fontsize=6.4, labelpad=2.5)
    ax.grid(axis="y", color=GRID_COL, lw=0.40, ls=":", zorder=0)
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.015, 1.020), ncol=2,
              frameon=False, borderaxespad=0, columnspacing=1.05, handlelength=1.8,
              handletextpad=0.40, fontsize=5.15)

    fixed = frontier.loc[frontier["frontier_type"] == "FixedCrop_Matched"].set_index("lambda_grain_weight")
    materials = ["gypsum_manure", "gypsum", "manure", "straw"]
    changes = {}
    for material in materials:
        areas = fixed[f"area_{material}_Mha"]
        changes[material] = (Decimal(str(areas.loc[0.50])) - Decimal(str(areas.loc[0.0]))) * 1000
    extent = max(abs(change) for change in changes.values())
    inset = ax.inset_axes([0.038, 0.505, 0.575, 0.405], zorder=5)
    inset.set_facecolor("white")
    inset.patch.set_alpha(0.94)
    for sp in inset.spines.values():
        sp.set_visible(False)
    inset.set(xlim=(0, 1.14), ylim=(-0.48, 3.92), xticks=[], yticks=[])
    inset.text(0, 3.76, r"Pathway shift at $\it{\lambda}$ = 0.50 (10³ ha)", va="center",
               fontsize=5.05, fontweight="bold", color=INK)
    zero = 0.665
    inset.plot([zero, zero], [-0.32, 3.30], lw=0.45, color="#9BA4AA")
    for i, (material, change) in enumerate(changes.items()):
        y = (3 - i) * 0.91
        width = 0.255 * float(change / extent) if extent else 0.0
        inset.barh(y, width, left=zero, color=PAL[material], height=0.32, linewidth=0)
        inset.text(0, y, NICE_NAME[material], va="center", fontsize=5.00, color=INK)
        sign = "+" if change > 0 else "−" if change < 0 else ""
        inset.text(1.12, y, sign + fmt_half_up(abs(change), 0), va="center",
                   ha="right", fontsize=5.00, color=INK)


def plot_fig3():
    pf = pd.read_csv(TABLES / "Global_v5_Grain_NPV_Pareto_Frontier.csv")
    bp = pd.read_csv(TABLES / "Global_v5_CoApp_Breakeven_Persistence.csv").set_index("regime_id")
    fac = pd.read_csv(TABLES / "Global_v5_CoApp_Factorial_Audit.csv")
    glw = pd.read_csv(TABLES / "Global_v5_GLW4_Manure_Transport_IND_PAK.csv")
    gs_sum = pd.read_csv(TABLES / "Global_v5_GSASmap_CrossCheck_Summary.csv")
    gs_win = pd.read_csv(TABLES / "Global_v5_GSASmap_WithinSoil_Pathways.csv")
    gs_cty = pd.read_csv(TABLES / "Global_v5_GSASmap_Country_Coverage.csv")

    fig = plt.figure(figsize=(W_FULL, 126.0 * MM), dpi=600, facecolor="white")
    # =========================================================================
    # TIGHT ARCHITECTURAL 2x2 COLUMN-LOCKED GRID (Minimal Gutters & Full Width)
    #   Col 1 (A & C): exact same [0.096 .. 0.478] (W = 0.382)
    #   Col 2 (B & D): exact same left spine 0.570; outer right edge 0.988
    #   Row 1 [0.588 .. 0.922] (H = 0.334); Row 2 [0.078 .. 0.436] (H = 0.358)
    # =========================================================================
    Y0_TOP, H_TOP = 0.588, 0.334
    Y0_BOT, H_BOT = 0.078, 0.358
    ax_a  = fig.add_axes([0.096, Y0_TOP, 0.382, H_TOP])  # [0.096 .. 0.478]
    ax_b  = fig.add_axes([0.570, Y0_TOP, 0.372, H_TOP])  # [0.570 .. 0.942] (+ twinx -> 0.988)
    ax_c  = fig.add_axes([0.096, Y0_BOT, 0.382, H_BOT])  # [0.096 .. 0.478]
    ax_d1 = fig.add_axes([0.570, Y0_BOT, 0.168, H_BOT])  # [0.570 .. 0.738]
    ax_d2 = fig.add_axes([0.760, Y0_BOT, 0.228, H_BOT])  # [0.760 .. 0.988] (clean 0.022 gutter)

    draw_grain_opportunity_cost(ax_a, pf)

    # Non-pathway rose-crimson accent for secondary metrics (decoupled from Biochar #C84B0F!)
    COL_ACCENT = "#BE4B5C"

    # --- Panel B: Co-Application Multi-Year Persistence Break-Even + 13-Study Factorial Audit ---
    bp_keys = [
        ("Horizon_3yr_ObservedOnly",      "3-yr\nobs."),
        ("Yr6_w_60",                      "0.60"),
        ("Yr6_w_70",                      "0.70"),
        ("Yr6_w_75",                      "0.75\n(eq)"),
        ("Yr6_w_80",                      "0.80"),
        ("Yr6_w_83",                      "0.83"),
        ("Yr6_w_86",                      "0.86\n(base)"),
        ("Yr6_w_90",                      "0.90"),
        ("SingleManureApp_6yr_EqualPers", "1× Yr0\nFYM"),
    ]
    xb = np.arange(len(bp_keys))
    w_bar = 0.36
    v_gyp = [float(bp.loc[k, "lp_gypsum_Mha"]) for k, _ in bp_keys]
    v_gm = [float(bp.loc[k, "lp_gypsum_manure_Mha"]) for k, _ in bp_keys]
    v_unit = [float(bp.loc[k, "unit_gm_beats_gypsum_area_pct"]) for k, _ in bp_keys]

    ax_b.bar(xb - w_bar / 2.0, v_gyp, width=w_bar, color=PAL["gypsum"], edgecolor="white", lw=0.35, label="Solo gypsum", zorder=3)
    ax_b.bar(xb + w_bar / 2.0, v_gm, width=w_bar, color=PAL["gypsum_manure"], edgecolor="white", lw=0.35, label="Gypsum + manure", zorder=3)
    ax_b.axvline(0.5, color="#CBD5E1", ls=":", lw=0.75, zorder=2)
    ax_b.axvline(3.5, color="#94A3B8", ls="--", lw=0.80, zorder=2)
    ax_b.axvline(7.5, color="#CBD5E1", ls=":", lw=0.75, zorder=2)

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in bp_keys], fontsize=4.80, linespacing=1.02)
    ax_b.set_ylim(0, 2.38)
    ax_b.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_b.tick_params(axis="y", labelsize=5.55)
    ax_b.set_ylabel("Optimal irrigated area (Mha)", fontsize=6.4, labelpad=2.2)
    ax_b.set_xlabel("Year-6 retention weight & FYM schedule", fontsize=6.4, labelpad=2.6)
    ax_b.grid(axis="y", color=GRID_COL, lw=0.40, ls=":", zorder=0)

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["left"].set_visible(False)
    ax_b2.spines["right"].set_visible(True)
    ax_b2.spines["right"].set_color(COL_ACCENT)
    ax_b2.spines["right"].set_linewidth(0.65)
    ax_b2.plot([0.7, 7.3], [50.0, 50.0], color=COL_ACCENT, ls=":", lw=0.65, alpha=0.55, zorder=2)
    ax_b2.plot(xb[1:8], v_unit[1:8], color=COL_ACCENT, lw=1.28, marker="o", ms=3.7,
               mfc="white", mec=COL_ACCENT, mew=1.0, label="Unit share G+M > gyp.", zorder=6)
    ax_b2.scatter([xb[0], xb[8]], [v_unit[0], v_unit[8]], color=COL_ACCENT, s=14.5,
                  facecolor="white", edgecolor=COL_ACCENT, lw=1.0, zorder=6)
    ax_b2.set_ylim(0, 112)
    ax_b2.set_yticks([0, 25, 50, 75, 100])
    ax_b2.tick_params(axis="y", colors=COL_ACCENT, labelsize=5.4, length=2.0, width=0.55)
    ax_b2.set_ylabel("Unit share G+M > gypsum (%)", fontsize=5.9, color=COL_ACCENT, labelpad=2.5)

    # Compact live-mined 13-study factorial audit strip in neutral monochrome slate (zero pathway color collision!)
    n_eq22 = int((fac["design_class"] == "equal_dose_2x2_factorial").sum())
    n_repl = int((fac["design_class"] == "unequal_dose_replacement").sum())
    n_part = int((fac["design_class"] == "partial_no_factorial").sum())
    n_tot_fac = len(fac)
    eq_sub = fac[fac["equal_dose_2x2_factorial"] == True]
    int_lo = float(eq_sub["factorial_interaction_lnRR"].min())
    int_hi = float(eq_sub["factorial_interaction_lnRR"].max())
    n_sup = int((eq_sub["factorial_interaction_lnRR"] > 0).sum())

    ax_b_ins = ax_b.inset_axes([0.022, 0.650, 0.442, 0.326], zorder=7)
    ax_b_ins.set_facecolor("white")
    ax_b_ins.patch.set_alpha(0.93)
    for sp in ax_b_ins.spines.values():
        sp.set_visible(False)
    ax_b_ins.set(xlim=(0, n_tot_fac), ylim=(-1.12, 1.44), xticks=[], yticks=[])
    ax_b_ins.text(0.0, 1.32, f"Audit ({n_tot_fac} trials; 0/{n_tot_fac} obs. Yr 4–6)",
                  ha="left", va="top", fontsize=4.55, fontweight="bold", color=INK)
    segs_f = [
        (0.0, n_eq22, "#1E293B", f"{n_eq22} 2×2", "white"),
        (n_eq22, n_repl, "#64748B", f"{n_repl} ½-GR", "white"),
        (n_eq22 + n_repl, n_part, "#CBD5E1", f"{n_part} inc.", INK),
    ]
    for x0_f, w_f, c_f, lbl_f, tc_f in segs_f:
        ax_b_ins.barh(0.32, w_f, left=x0_f, height=0.58, color=c_f, edgecolor="white", lw=0.45, alpha=0.95)
        ax_b_ins.text(x0_f + w_f * 0.5, 0.32, lbl_f, ha="center", va="center",
                      fontsize=4.20, fontweight="bold", color=tc_f)
    ax_b_ins.text(
        0.0, -0.18,
        f"Equal-dose 2×2: {n_sup}/{n_eq22} super-add.\n"
        + f"(int. lnRR \u2212{abs(int_lo):.2f} to \u2212{abs(int_hi):.2f})",
        ha="left", va="top", fontsize=4.25, color=SLATE, linespacing=1.14,
    )

    ax_b.text(3.65, 2.30, "LP #1: Yr-6 ≥ 0.80\nUnit >50% (ΔNPV > US$0): ≥ 0.83",
              ha="left", va="top", fontsize=4.65, fontweight="bold", color=PAL["gypsum_manure"], linespacing=1.12, zorder=7)

    h_b, l_b = ax_b.get_legend_handles_labels()
    h_b2, l_b2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(handles=h_b + h_b2, labels=l_b + l_b2, loc="lower left", bbox_to_anchor=(-0.02, 1.020),
                ncol=3, frameon=False, fontsize=4.80, columnspacing=0.62, handlelength=1.00, handletextpad=0.25,
                borderaxespad=0)

    # --- Panel C: India & Pakistan FAO GLW4 2020 Haul (Base 5% vs Tight 2.5%) & D* Flip Zone ---
    glw_b = glw[glw["scenario_id"] == "Base_AllSpecies_5pct"].set_index("scope")
    glw_t = glw[glw["scenario_id"] == "Tight_AllSpecies_25pct"].set_index("scope")
    sub_order = [
        ("PAK_West_Baloch_KP",                "PAK: West / KP"),
        ("PAK_Sindh_LowerIndus",              "PAK: Sindh"),
        ("PAK_Punjab_UpperIndus",             "PAK: Punjab"),
        ("IND_West_Arid (Rajasthan-Gujarat)", "IND: West Arid"),
        ("IND_Deccan_Coastal_South",          "IND: Deccan/S."),
        ("IND_IGP_East_Bengal (E.UP-Bihar-WB)", "IND: East IGP"),
        ("IND_IGP_NW (Punjab-Haryana-W.UP)",  "IND: NW IGP"),
    ]
    yc = np.arange(len(sub_order))
    for i, (sc_id, _) in enumerate(sub_order):
        if i % 2 == 1:
            ax_c.axhspan(i - 0.48, i + 0.48, facecolor="#F8FAFC", edgecolor="none", zorder=0)
        rb = glw_b.loc[sc_id]
        rt = glw_t.loc[sc_id]
        d_base = float(rb["delivered_haul_wt_med_km"])
        d_tight = float(rt["delivered_haul_wt_med_km"])
        d_dies = float(rb["d_star_sustained_diesel_med_km"])
        d_two = float(rb["d_star_sustained_twoleg_unatt_med_km"])
        w_base = float(rb["gypsum_beats_gm_sust_diesel_area_pct"])
        w_tight = float(rt["gypsum_beats_gm_sust_diesel_area_pct"])

        # Freight-sensitive flip zone band [two-leg D*, diesel D*]
        ax_c.barh(i, max(d_dies - d_two, 0.0), left=d_two, height=0.34,
                  facecolor=PAL["gypsum_manure"], alpha=0.14, edgecolor="none", zorder=1.5)
        ax_c.scatter([d_two], [i], color=PAL["gypsum_manure"], marker="|", s=38, lw=1.35, zorder=4)
        ax_c.scatter([d_dies], [i], facecolor="white", edgecolor=PAL["gypsum_manure"], marker="D", s=22, lw=0.95, zorder=4)

        if d_tight > d_base + 0.5:
            ax_c.plot([d_base, d_tight], [i, i], color=COL_ACCENT, lw=1.32, alpha=0.82, zorder=3)
        ax_c.scatter([d_base], [i], color=INK, marker="o", s=22, zorder=4.5)
        ax_c.scatter([d_tight], [i], color=COL_ACCENT, marker="^", s=23, zorder=4.8)

        ax_c.text(366.0, i, f"{fmt_half_up(w_base, 0)}% → {fmt_half_up(w_tight, 0)}%",
                  ha="right", va="center", fontsize=4.90,
                  fontweight="bold" if w_tight >= 50 else "normal",
                  color=PAL["gypsum"] if w_tight >= 50 else PAL["gypsum_manure"])

    ax_c.axhline(2.5, color="#CBD5E1", ls=":", lw=0.75, zorder=1)
    ax_c.text(1.00, 1.022, "Diesel flip (5%→2.5%)", transform=ax_c.transAxes,
              ha="right", va="bottom", fontsize=4.70, fontweight="bold", color=SLATE, clip_on=False)

    # Compact India national freight x collectability flip inset strictly east of Pakistan D* markers (x > 130 km)
    ind_b = glw_b.loc["India_ALL"]
    ind_t = glw_t.loc["India_ALL"]
    ind_bars = [
        ("2.5% 2-leg",  float(ind_t["gypsum_beats_gm_sust_twoleg_unatt_area_pct"])),
        ("2.5% diesel", float(ind_t["gypsum_beats_gm_sust_diesel_area_pct"])),
        ("5% 2-leg",    float(ind_b["gypsum_beats_gm_sust_twoleg_unatt_area_pct"])),
        ("5% diesel",   float(ind_b["gypsum_beats_gm_sust_diesel_area_pct"])),
    ]
    ax_c_ins = ax_c.inset_axes([0.462, 0.046, 0.292, 0.340], zorder=6)
    ax_c_ins.set_facecolor("white")
    ax_c_ins.patch.set_alpha(0.93)
    for sp in ("top", "right"):
        ax_c_ins.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_c_ins.spines[sp].set_color("#94A3B8")
        ax_c_ins.spines[sp].set_linewidth(0.45)
    y_ci = np.arange(len(ind_bars))
    for k_i, (lbl_i, v_i) in enumerate(ind_bars):
        col_i = PAL["gypsum"] if v_i >= 50.0 else PAL["gypsum_manure"]
        ax_c_ins.barh(k_i, v_i, height=0.58, color=col_i, alpha=0.86, edgecolor="white", lw=0.30, zorder=3)
        ax_c_ins.text(v_i + 3.0, k_i, f"{fmt_half_up(v_i, 0)}%", va="center", ha="left",
                      fontsize=4.45, fontweight="bold" if v_i >= 50 else "normal", color=col_i)
    ax_c_ins.axvline(50.0, color="#94A3B8", ls=":", lw=0.50, zorder=1)
    ax_c_ins.set_yticks(y_ci)
    ax_c_ins.set_yticklabels([b[0] for b in ind_bars], fontsize=4.40, color=INK)
    ax_c_ins.tick_params(axis="y", length=0, pad=1.8)
    ax_c_ins.set_xlim(0, 122)
    ax_c_ins.set_xticks([0, 50, 100])
    ax_c_ins.set_xticklabels(["0", "50", "100"], fontsize=4.25, color=SLATE)
    ax_c_ins.tick_params(axis="x", length=1.5, width=0.42, pad=0.9)
    ax_c_ins.text(0.0, 1.06, "India gypsum win (%)", transform=ax_c_ins.transAxes,
                  ha="left", va="bottom", fontsize=4.55, fontweight="bold", color=INK)

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([s[1] for s in sub_order], fontsize=5.00)
    ax_c.set_ylim(-0.48, len(sub_order) - 0.52)
    ax_c.set_xlim(-10, 370)
    ax_c.set_xticks([0, 50, 100, 150, 200, 250])
    ax_c.tick_params(axis="x", labelsize=5.55)
    ax_c.spines["bottom"].set_bounds(0, 280)
    ax_c.set_xlabel("Manure haul distance (km)", fontsize=6.4, labelpad=2.6)
    ax_c.grid(axis="x", color=GRID_COL, lw=0.40, ls=":", zorder=0)
    leg_c = [
        mlines.Line2D([], [], ls="", marker="o", ms=3.8, mfc=INK, mec="none", label="Haul (5% base)"),
        mlines.Line2D([], [], ls="", marker="^", ms=3.9, mfc=COL_ACCENT, mec="none", label="Haul (2.5% tight)"),
        mlines.Line2D([], [], ls="", marker="|", ms=5.5, mfc=PAL["gypsum_manure"], mec=PAL["gypsum_manure"], mew=1.25, label=r"Two-leg $\it{D^*}$"),
        mlines.Line2D([], [], ls="", marker="D", ms=3.8, mfc="white", mec=PAL["gypsum_manure"], mew=0.95, label=r"Diesel $\it{D^*}$"),
    ]
    ax_c.legend(handles=leg_c, loc="lower left", bbox_to_anchor=(-0.03, 1.018), ncol=2, frameon=False,
                fontsize=4.70, columnspacing=0.62, handlelength=0.95, handletextpad=0.24, labelspacing=0.24,
                borderaxespad=0)

    # --- Panel D: Depth- & Threshold-Harmonized FAO GSASmap v1.0.0 vs HWSD v2.0 (7 variants) ---
    gs_e0 = gs_sum[gs_sum["model_regime"] == "E0_Sustained_6yr"].set_index("soil_map_variant")
    chn_mz = float(gs_cty.loc[gs_cty["country"] == "China", "hwsd2_irrig_salt_missingzone_Mha"].iloc[0])
    irn_mz = float(gs_cty.loc[gs_cty["country"] == "Iran", "hwsd2_irrig_salt_missingzone_Mha"].iloc[0])
    egy_mz = float(gs_cty.loc[gs_cty["country"] == "Egypt", "hwsd2_irrig_salt_missingzone_Mha"].iloc[0])
    d_order = [
        ("HWSD2_0_40cm_GSAS_MissingZone",   f"GSAS No-Data\n(CHN {chn_mz:.1f}, IRN {irn_mz:.1f},\nEGY {egy_mz:.1f} Mha)"),
        ("GSAS_Profile_0_100cm_USDA",       "GSAS 0–100 cm\n(USDA)"),
        ("HWSD2_0_100cm_Clean_CommonCov",   "HWSD2 0–100 cm\n(clean)"),
        ("GSAS_Topsoil_0_30cm_Inclusive",   "GSAS 0–30 cm\n(inclusive)"),
        ("GSAS_Topsoil_0_30cm_USDA",        "GSAS 0–30 cm\n(USDA)"),
        ("HWSD2_0_20cm_USDA_Num_CommonCov", "HWSD2 0–20 cm\n(USDA)"),
        ("HWSD2_0_40cm_Primary_CommonCov",  "HWSD2 0–40 cm\n(primary)"),
    ]
    yd = np.arange(len(d_order))
    COL_CA_ALL = "#475569"  # Neutral deep slate for combined Ca share (zero collision w/ Sodic blue #0072B2!)
    for i, (vid, lbl) in enumerate(d_order):
        if i % 2 == 1:
            ax_d1.axhspan(i - 0.48, i + 0.48, facecolor="#F8FAFC", edgecolor="none", zorder=0)
            ax_d2.axhspan(i - 0.48, i + 0.48, facecolor="#F8FAFC", edgecolor="none", zorder=0)
        r = gs_e0.loc[vid]
        tot_s = max(float(r["irrig_total_salt_Mha"]), 1e-6)
        p_sal = float(r["irrig_saline_Mha"]) / tot_s * 100.0
        p_sod = float(r["irrig_sodic_Mha"]) / tot_s * 100.0
        p_ss = float(r["irrig_saline_sodic_Mha"]) / tot_s * 100.0
        ax_d1.barh(i, p_sod, left=0.0, height=0.58, color=SOIL_PAL["sodic"], edgecolor="white", lw=0.35,
                   label="Sodic" if i == 0 else None, zorder=3)
        ax_d1.barh(i, p_ss, left=p_sod, height=0.58, color=SOIL_PAL["saline_sodic"], edgecolor="white", lw=0.35,
                   label="Saline–sodic" if i == 0 else None, zorder=3)
        ax_d1.barh(i, p_sal, left=p_sod + p_ss, height=0.58, color=SOIL_PAL["saline"], edgecolor="white", lw=0.35,
                   label="Saline" if i == 0 else None, zorder=3)

        ca_all = float(r["ca_share_of_allocated_pct"])
        sub_ss = gs_win[(gs_win["soil_map_variant"] == vid) & (gs_win["soil_type"].isin(["sodic", "saline_sodic"]))]
        ca_win_wt = float((sub_ss["gypsum_Mha"].sum() + sub_ss["gypsum_manure_Mha"].sum())
                          / max(sub_ss["allocated_area_Mha"].sum(), 1e-9) * 100.0)
        ax_d2.barh(i, ca_all, height=0.52, color=COL_CA_ALL, alpha=0.84, edgecolor="white", lw=0.35,
                   label="Overall Ca %" if i == 0 else None, zorder=3)
        ax_d2.plot([min(ca_all, ca_win_wt), max(ca_all, ca_win_wt)], [i, i],
                   color=SLATE, lw=0.95, alpha=0.65, zorder=4)
        ax_d2.scatter([ca_win_wt], [i], color=INK, marker="D", s=21, edgecolor="white", lw=0.55,
                      label="Within sodic/SS" if i == 0 else None, zorder=5)
        ax_d2.text(112.0, i, f"{fmt_half_up(ca_all, 0)}% / {fmt_half_up(ca_win_wt, 0)}%",
                   ha="left", va="center", fontsize=4.80, color=INK)

    for div_y in (0.5, 2.5):
        ax_d1.axhline(div_y, color="#CBD5E1", ls=":", lw=0.75, zorder=1)
        ax_d2.axhline(div_y, color="#CBD5E1", ls=":", lw=0.75, zorder=1)

    ax_d1.set_yticks(yd)
    ax_d1.set_yticklabels([lbl for _, lbl in d_order], fontsize=4.45, linespacing=1.02)
    ax_d1.set_ylim(-0.52, len(d_order) - 0.50)
    ax_d1.set_xlim(0, 100)
    ax_d1.set_xticks([0, 50, 100])
    ax_d1.tick_params(axis="x", labelsize=5.55)
    ax_d1.set_xlabel("Salt typology (%)", fontsize=6.2, labelpad=2.6)
    ax_d1.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.018), ncol=2, frameon=False,
                 fontsize=4.65, columnspacing=0.45, handlelength=0.80, handletextpad=0.22, labelspacing=0.24,
                 borderaxespad=0)

    ax_d2.set_yticks(yd)
    ax_d2.set_yticklabels([])
    ax_d2.set_ylim(-0.52, len(d_order) - 0.50)
    ax_d2.set_xlim(0, 188)
    ax_d2.set_xticks([0, 50, 100])
    ax_d2.tick_params(axis="x", labelsize=5.55)
    ax_d2.spines["bottom"].set_bounds(0, 100)
    ax_d2.set_xlabel("Ca share (%)", fontsize=6.2, labelpad=2.6)
    ax_d2.grid(axis="x", color=GRID_COL, lw=0.40, ls=":", zorder=0)
    ax_d2.legend(loc="lower left", bbox_to_anchor=(0.00, 1.018), ncol=1, frameon=False,
                 fontsize=4.65, handlelength=0.85, handletextpad=0.24, labelspacing=0.24,
                 borderaxespad=0)
    ax_d2.text(112.0 / 188.0, 1.022, "All / Sodic+SS", transform=ax_d2.transAxes,
               ha="left", va="bottom", fontsize=4.65, fontweight="bold", color=SLATE, clip_on=False)

    # Lock Row-1 and Row-2 x-axis label baselines cleanly!
    fig.canvas.draw()
    ax_a.xaxis.set_label_coords(0.5, -0.064 / H_TOP)
    ax_b.xaxis.set_label_coords(0.5, -0.064 / H_TOP)
    ax_c.xaxis.set_label_coords((140.0 - (-10.0)) / (370.0 - (-10.0)), -0.052 / H_BOT)
    ax_d1.xaxis.set_label_coords(0.5, -0.052 / H_BOT)
    ax_d2.xaxis.set_label_coords(50.0 / 188.0, -0.052 / H_BOT)

    for x, y, ch in [(0.008, 0.968, "A"), (0.492, 0.968, "B"), (0.008, 0.496, "C"), (0.492, 0.496, "D")]:
        fig.text(x, y, ch, fontsize=10.0, fontweight="bold", color=INK)

    audit_text_overlaps(fig, "Fig3")
    save_fig(fig, "Fig3_Tradeoffs_Persistence_Transport_GSASmap_v5", tight=False)


# =============================================================================
# FIGURE 5: Scenario-Conditional Shapley Hydrology & Symmetric Public-Finance Hierarchy
# =============================================================================
def plot_fig5():
    shap = pd.read_csv(TABLES / "Global_v5_Shapley_Bottlenecks.csv").set_index("metric")
    hsens = pd.read_csv(TABLES / "Global_v5_Hydrology_Constraint_Sensitivity.csv")
    infra = pd.read_csv(TABLES / "Global_v5_Public_Finance_Symmetric.csv")
    lev = pd.read_csv(TABLES / "Global_v5_Credit_and_Subsidy_Symmetric.csv")
    gapp = pd.read_csv(TABLES / "Global_v5_Guarantee_Applicability_Matrix.csv")
    scen5 = pd.read_csv(TABLES / "Global_v5_Scenario_Summary.csv").set_index("scenario_id")

    fig = plt.figure(figsize=(W_FULL, 136.0 * MM), facecolor="white")

    # =========================================================================
    # ARCHITECTURAL SUBPLOT GRID (Locked outer edges, Col-2 left spine & 0 overlaps!)
    #   Left outer edge:  x = 0.068 (ax_a, ax_c1, ax_c2) — y-labels locked at x ~ 0.024
    #   Col 2 left spine: x = 0.560 (BOTH ax_b AND ax_d1!)
    #   Right outer edge: x = 0.986 (BOTH ax_b AND ax_d2!)
    #   Row 1 main bodies [Y0_TOP = 0.642, Y1_TOP = 0.920] (H_TOP = 0.278): ax_a, ax_b
    #   Row 2 left column (Panel C two tiers, top locked to Y1_BOT = 0.530):
    #     ax_c1 [0.068..0.426] x [0.340..0.530] (H = 0.190): Credit rate vs Year-0 cash cap
    #     ax_c2 [0.068..0.426] x [0.076..0.268] (H = 0.192): 84-cell Guarantee Applicability Phase Map
    #   Row 2 right column (Panel D full height [0.076..0.530], H = 0.454):
    #     ax_d1 [0.560..0.810]: Symmetric Social BCR + Kaldor-Hicks Resource BCR
    #     ax_d2 [0.824..0.986]: Deadweight leakage & unadopted command share (%)
    # =========================================================================
    Y0_TOP, H_TOP = 0.642, 0.278
    Y0_BOT, H_BOT = 0.076, 0.454

    ax_a  = fig.add_axes([0.068, Y0_TOP, 0.402, H_TOP])  # right = 0.470
    ax_b  = fig.add_axes([0.560, Y0_TOP, 0.426, H_TOP])  # right = 0.986 (left = 0.560 matches ax_d1!)

    ax_c1 = fig.add_axes([0.068, 0.340, 0.348, 0.190])   # right = 0.416, top = 0.530 (matches Panel D!)
    ax_c2 = fig.add_axes([0.068, Y0_BOT, 0.348, 0.192])  # right = 0.416, top = 0.268 (clean 0.072 tier gap!)
    ax_d1 = fig.add_axes([0.560, Y0_BOT, 0.250, H_BOT])  # right = 0.810 (left = 0.560 matches ax_b!)
    ax_d2 = fig.add_axes([0.824, Y0_BOT, 0.162, H_BOT])  # right = 0.986 (matches ax_b!)

    # --- Panel A: Order-Independent Shapley Hydrological Waterfall + 6-Mapping Range + Spatial CAPEX-in-LP ---
    r_a = shap.loc["Allocated_Area_Mha"]
    e0 = float(r_a["E0_baseline"])
    d_sh = float(r_a["shapley_drainage"])
    w_sh = float(r_a["shapley_water_scarcity"])
    d_pct = float(r_a["shapley_drainage_share_pct"])
    w_pct = float(r_a["shapley_water_share_pct"])
    ewd = float(r_a["E_WD_irrig_full"])
    rf = float(r_a["rainfed_conversion_extra"])
    ewdr = ewd + rf
    ew_sp = float(scen5.loc["E_W_v5_spatial_capex", "allocated_crop_area_Mha"])
    irr_phys_cap = float(scen5.loc["E_WD_v5_irrig_full", "usable_land_cap_Mha"])

    xs = np.arange(5)
    vals = [e0, d_sh, w_sh, ewd, rf]
    bots = [0.0, e0, e0 + d_sh, 0.0, ewd]
    cols = ["#0F766E", "#0072B2", "#E69F00", "#1E3A8A", "#94A3B8"]
    lbls = ["E0\nbase", "Poor\ndrainage", "Water\nscarcity", "Irrig. full\n" + r"($\mathrm{E_{WD}}$)", "+Rainfed\nconv."]

    for i in range(5):
        ax_a.bar(xs[i], vals[i], bottom=bots[i], width=0.54, color=cols[i], edgecolor="white", lw=0.50, zorder=3)
    ax_a.plot([0.27, 0.73], [e0, e0], color="#64748B", ls=":", lw=0.65, zorder=2)
    ax_a.plot([1.27, 1.73], [e0 + d_sh, e0 + d_sh], color="#64748B", ls=":", lw=0.65, zorder=2)
    ax_a.plot([2.27, 2.73], [ewd, ewd], color="#64748B", ls=":", lw=0.65, zorder=2)
    ax_a.plot([3.27, 3.73], [ewd, ewd], color="#64748B", ls=":", lw=0.65, zorder=2)

    # 6-mapping hydrology sensitivity whiskers on E0 (1.83-3.36) and E_WD (4.13-4.31) + Spatial CAPEX-in-LP diamond
    e0_lo, e0_hi = float(hsens["E0_area_Mha"].min()), float(hsens["E0_area_Mha"].max())
    ewd_lo, ewd_hi = float(hsens["E_WD_area_Mha"].min()), float(hsens["E_WD_area_Mha"].max())
    ax_a.plot([0, 0], [e0_lo, e0_hi], color=INK, lw=0.95, zorder=4.5)
    ax_a.plot([-0.08, 0.08], [e0_lo, e0_lo], color=INK, lw=0.85, zorder=4.5)
    ax_a.plot([-0.08, 0.08], [e0_hi, e0_hi], color=INK, lw=0.85, zorder=4.5)
    ax_a.plot([3, 3], [ewd_lo, ewd_hi], color=INK, lw=0.95, zorder=4.5)
    ax_a.plot([2.92, 3.08], [ewd_lo, ewd_lo], color=INK, lw=0.85, zorder=4.5)
    ax_a.plot([2.92, 3.08], [ewd_hi, ewd_hi], color=INK, lw=0.85, zorder=4.5)

    # Endogenous CAPEX-in-LP water conveyance marker (3.27 Mha vs unconstrained 4.01 E_W)
    ew_only = float(scen5.loc["E_W_v5_water_only", "allocated_crop_area_Mha"])
    ax_a.scatter([3.0], [ew_sp], marker="D", s=20, facecolor="#FDE047", edgecolor=INK, lw=0.75, zorder=5.5)
    ax_a.annotate(
        f"Water CAPEX-in-LP\n({ew_sp:.2f} vs {ew_only:.2f} Mha)",
        xy=(3.08, ew_sp), xytext=(4.02, 2.38),
        ha="center", va="center", fontsize=4.00, fontweight="bold", color=INK, linespacing=1.08,
        arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.12", color=INK, lw=0.60, shrinkA=1.0, shrinkB=2.0),
        zorder=6,
    )

    # Place E0 base value cleanly inside the bar and its 6-cap range above the whisker (zero visual ambiguity!)
    ax_a.text(0, 0.96, f"{e0:.2f}", ha="center", va="center", fontsize=5.20, fontweight="bold", color="white", zorder=5)
    ax_a.text(0, e0_hi + 0.10, f"[{e0_lo:.2f}–{e0_hi:.2f}]", ha="center", va="bottom", fontsize=4.15, color=SLATE, zorder=5)

    ann = [
        (1, e0 + d_sh + 0.10, f"+{d_sh:.2f}\n({d_pct:.1f}%)", "#0072B2"),
        (2, ewd + 0.10, f"+{w_sh:.2f}\n({w_pct:.1f}%)", "#B45309"),
        (3, ewd_hi + 0.10, f"{ewd:.2f}", "#1E3A8A"),
        (4, ewdr + 0.10, f"+{rf:.2f}\n({ewdr:.2f})", SLATE),
    ]
    for x, y, t, tc in ann:
        ax_a.text(x, y, t, ha="center", va="bottom", fontsize=5.10, fontweight="bold", color=tc, linespacing=1.04)

    y_br = 5.20
    w_sens_lo = float(hsens["shapley_water_area_pct"].min())
    w_sens_hi = float(hsens["shapley_water_area_pct"].max())
    w_area = float(shap.loc["Allocated_Area_Mha", "shapley_water_share_pct"])
    w_grain = float(shap.loc["Grain_6yr_Mt", "shapley_water_share_pct"])
    w_npv = float(shap.loc["Farmer_NPV_BUSD", "shapley_water_share_pct"])
    ax_a.plot([1.0, 1.0, 2.0, 2.0], [y_br - 0.12, y_br, y_br, y_br - 0.12], color="#475569", lw=0.60, zorder=4)
    ax_a.text(
        1.68, y_br + 0.08,
        f"Shapley (+{d_sh + w_sh:.2f} Mha) · 6 caps: {w_sens_lo:.0f}–{w_sens_hi:.0f}% water\n"
        f"Water share: {w_area:.1f}% area · {w_grain:.1f}% grain · {w_npv:.1f}% NPV",
        ha="center", va="bottom", fontsize=4.55, fontweight="bold", color="#334155", linespacing=1.12,
    )

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(lbls, fontsize=5.45, linespacing=1.05, color=INK)
    ax_a.set_ylabel("Viable cereal area (Mha)", fontsize=6.7, labelpad=2.5)
    ax_a.set_ylim(0, 6.45)
    ax_a.set_yticks([0, 1, 2, 3, 4, 5, 6])
    ax_a.grid(axis="y", color=GRID_COL, lw=0.40, ls=":", zorder=0)

    h_wa = mpatches.Patch(facecolor="#E69F00", edgecolor="none", label="Water scarcity")
    h_dr = mpatches.Patch(facecolor="#0072B2", edgecolor="none", label="Poor drainage")
    h_6m = mlines.Line2D([], [], color=INK, lw=0.95, marker="_", ms=4.0, label="6-cap range")
    h_sp = mlines.Line2D([], [], ls="", marker="D", ms=3.4, mfc="#FDE047", mec=INK, mew=0.70, label="CAPEX-in-LP")
    ax_a.legend(
        handles=[h_wa, h_dr, h_6m, h_sp], loc="lower left", bbox_to_anchor=(-0.02, 1.020),
        ncol=4, frameon=False, fontsize=4.45, handlelength=0.85, columnspacing=0.55,
        handletextpad=0.22, borderpad=0.0,
    )

    # --- Panel B: Engineering CAPEX (Low-Base-High) vs Adopted & Command-Area Ceilings (Zero Redundancy w/ 5D!) ---
    iv_order = [
        ("Subsurface_Drainage_E_D",  "Subsurface\ndrainage"),
        ("Water_Conveyance_E_W",     "Water\nconveyance"),
        ("Joint_Irrig_Hydro_E_WD",   "Drainage +\nconveyance"),
        ("Rainfed_Irrig_Conv_Extra", "Rainfed-to-\nirrigated"),
    ]
    x_b = np.arange(len(iv_order))
    w_bar = 0.34

    for i, (iv_k, _) in enumerate(iv_order):
        sub_i = infra[infra["intervention"] == iv_k].set_index("capex_tier")
        c_lo   = float(sub_i.loc["Low",  "region_adj_capex_usd_ha"]) / 1000.0
        c_base = float(sub_i.loc["Base", "region_adj_capex_usd_ha"]) / 1000.0
        c_hi   = float(sub_i.loc["High", "region_adj_capex_usd_ha"]) / 1000.0
        ceil_v = float(sub_i.loc["Base", "breakeven_capex_ceiling_MCF115_usd_ha"]) / 1000.0
        adopt_f = float(sub_i.loc["Base", "delta_area_Mha"]) / max(float(sub_i.loc["Base", "delta_usable_cap_Mha"]), 1e-6)
        ceil_cmd = ceil_v * adopt_f
        bcr_lo = float(sub_i.loc["High", "social_BCR_MCF115"])
        bcr_b  = float(sub_i.loc["Base", "social_BCR_MCF115"])
        bcr_hi = float(sub_i.loc["Low",  "social_BCR_MCF115"])

        ax_b.bar(i - w_bar / 2, c_base, width=w_bar, color="#64748B", alpha=0.86, edgecolor="white", lw=0.45, zorder=3)
        ax_b.plot([i - w_bar / 2, i - w_bar / 2], [c_lo, c_hi], color=INK, lw=1.05, zorder=4.5)
        ax_b.plot([i - w_bar / 2 - 0.065, i - w_bar / 2 + 0.065], [c_lo, c_lo], color=INK, lw=0.95, zorder=4.5)
        ax_b.plot([i - w_bar / 2 - 0.065, i - w_bar / 2 + 0.065], [c_hi, c_hi], color=INK, lw=0.95, zorder=4.5)

        is_prof = bcr_b >= 1.0
        c_ceil = "#0F766E" if is_prof else "#C84B0F"
        ax_b.bar(i + w_bar / 2, ceil_v, width=w_bar, color=c_ceil, alpha=0.88, edgecolor="white", lw=0.45, zorder=3)
        ax_b.scatter([i + w_bar / 2], [ceil_cmd], marker="D", s=18, facecolor="white", edgecolor=INK, lw=0.85, zorder=5.2)

        top_y = max(c_hi, ceil_v)
        # Uniform US$ notation (single $ avoids matplotlib mathtext clash) + ROUND_HALF_UP matching Table 3!
        lbl_b = (
            f"US${fmt_half_up(c_base, 2)}k vs {fmt_half_up(ceil_v, 2)}k\n"
            f"BCR [{fmt_half_up(bcr_lo, 2)}–{fmt_half_up(bcr_hi, 2)}]"
        )
        ax_b.text(i, top_y + 0.14, lbl_b,
                  ha="center", va="bottom", fontsize=4.35, fontweight="bold", color=c_ceil, linespacing=1.06)

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([lbl for _, lbl in iv_order], fontsize=5.45, linespacing=1.05, color=INK)
    ax_b.set_ylabel(r"CAPEX & ceiling (thousand US\$ $\mathrm{ha^{-1}}$)", fontsize=6.55, labelpad=2.5)
    ax_b.set_ylim(0, 5.75)
    ax_b.set_yticks([0, 1, 2, 3, 4, 5])
    ax_b.grid(axis="y", color=GRID_COL, lw=0.40, ls=":", zorder=0)

    hb_cap = mpatches.Patch(label="Base CAPEX (Low–High)")
    hb_ok  = mpatches.Patch(facecolor="#0F766E", alpha=0.88, label="Adopted ceiling (BCR ≥ 1)")
    hb_no  = mpatches.Patch(facecolor="#C84B0F", alpha=0.88, label="Adopted ceiling (BCR < 1)")
    hb_cmd = mlines.Line2D([], [], ls="", marker="D", ms=3.2, mfc="white", mec=INK, mew=0.8, label="Command-area ceiling")
    ax_b.legend(
        handles=[hb_cap, hb_ok, hb_no, hb_cmd], handler_map={hb_cap: BarWhiskerHandler()},
        loc="lower left", bbox_to_anchor=(-0.03, 1.020),
        ncol=2, frameon=False, fontsize=4.70, handlelength=1.00, columnspacing=0.70,
        handletextpad=0.26, labelspacing=0.26, borderpad=0.0,
    )

    # --- Panel C (Upper): Credit-Rate Stress vs. Binding Cash Rationing ---
    e0_row = lev[lev["lever_param"] == "r_loan=5%"].iloc[0]
    reg_specs = [
        ("r_loan=15%",    "15% APR\nuncapped"),
        ("r_loan=20%",    "20% APR\nuncapped"),
        ("Cap<=$500/ha",  r"≤US\$500" + "\n" + r"$\mathrm{ha^{-1}}$ cap"),
        ("Cap<=$300/ha",  r"≤US\$300" + "\n" + r"$\mathrm{ha^{-1}}$ cap"),
    ]
    c_metrics = [
        ("allocated_area_Mha", "Area",       "#0072B2"),
        ("grain_6yr_Mt",       "6-yr grain", "#E69F00"),
        ("farmer_npv_BUSD",    "Farmer NPV", "#C84B0F"),
    ]
    xc = np.arange(len(reg_specs))
    w_c = 0.24

    ax_c1.axvspan(1.5, 3.55, facecolor="#FEF2F2", alpha=0.45, edgecolor="none", zorder=0.4)
    ax_c1.axvline(1.5, color="#CBD5E1", ls="--", lw=0.70, zorder=1.5)
    ax_c1.axhline(0.0, color=INK, lw=0.65, zorder=2.5)

    for mi, (m_col, m_lbl, m_col_hex) in enumerate(c_metrics):
        base_m = float(e0_row[m_col])
        offs = (mi - 1) * w_c
        pcts = []
        for param_k, _ in reg_specs:
            val_m = float(lev.loc[lev["lever_param"] == param_k, m_col].iloc[0])
            pcts.append((val_m / base_m - 1.0) * 100.0)
        ax_c1.bar(xc + offs, pcts, width=w_c * 0.90, color=m_col_hex, alpha=0.88,
                  edgecolor="white", lw=0.35, label=m_lbl, zorder=3)
        for xi, pv in enumerate(pcts):
            ax_c1.text(
                xi + offs, pv - 2.0, f"−{fmt_half_up(abs(pv), 0)}",
                ha="center", va="top", fontsize=4.05, fontweight="bold",
                color="#B45309" if m_col_hex == "#E69F00" else m_col_hex,
                zorder=5,
            )

    a_r15 = float(lev.loc[lev["lever_param"] == "r_loan=15%", "allocated_area_Mha"].iloc[0])
    core_pct = a_r15 / float(e0_row["allocated_area_Mha"]) * 100.0
    ax_c1.text(
        0.50, -54.0,
        r"Fixed $\it{r}_{\mathrm{eval}}$ = 5%" + f"\n15% APR keeps {fmt_half_up(core_pct, 1)}%",
        ha="center", va="center", fontsize=4.20, fontweight="bold", color="#334155", linespacing=1.14,
    )

    ax_c1.set_xlim(-0.52, 3.52)
    ax_c1.set_xticks(xc)
    ax_c1.set_xticklabels([lbl for _, lbl in reg_specs], fontsize=4.65, linespacing=1.04, color=INK)
    ax_c1.set_ylim(-86, 2)
    ax_c1.set_yticks([0, -40, -80])
    ax_c1.set_yticklabels(["0", "−40", "−80"], fontsize=5.35, color=INK)
    ax_c1.set_ylabel("Change vs. E0 (%)", fontsize=6.05, labelpad=2.2)
    ax_c1.grid(axis="y", color=GRID_COL, lw=0.38, ls=":", zorder=0)
    ax_c1.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.032),
        ncol=3, frameon=False, fontsize=4.70, handlelength=0.90,
        columnspacing=0.65, handletextpad=0.25, borderpad=0.0,
    )

    # --- Panel C (Lower): 84-Cell Guarantee Applicability Phase Map (Rationed Share x NPL+Admin) ---
    ib = infra[infra["capex_tier"] == "Base"].set_index("intervention")
    drain_bcr = float(ib.loc["Subsurface_Drainage_E_D", "social_BCR_MCF115"])

    g20 = gapp[gapp["target_surcharge_pct"] == 20].copy()
    for cap_v, col_g, ls_g, lbl_g in [
        (300, "#0F766E", "--", r"≤US\$300 cap (10–20% NPL)"),
        (500, "#0072B2", "-",  r"≤US\$500 cap (10–20% NPL)"),
    ]:
        sub_c = g20[g20["cash_cap_usd_ha"] == cap_v]
        p10 = sub_c[sub_c["npl_plus_admin_pct"] == 10].sort_values("rationed_share_pct")
        p20 = sub_c[sub_c["npl_plus_admin_pct"] == 20].sort_values("rationed_share_pct")
        xr = p10["rationed_share_pct"].to_numpy()
        y10 = p10["social_BCR_MCF115"].to_numpy()
        y20 = p20["social_BCR_MCF115"].to_numpy()
        ax_c2.fill_between(xr, y20, y10, color=col_g, alpha=0.14, lw=0, zorder=2)
        ax_c2.plot(xr, y10, color=col_g, ls=ls_g, lw=1.35, label=lbl_g, zorder=4)
        ax_c2.plot(xr, y20, color=col_g, ls=ls_g, lw=0.75, alpha=0.65, zorder=3)

    # Exact failure & rank-flip thresholds (10% NPL+admin, 20% surcharge)
    g500_10 = g20[(g20["cash_cap_usd_ha"] == 500) & (g20["npl_plus_admin_pct"] == 10)].iloc[0]
    g300_10 = g20[(g20["cash_cap_usd_ha"] == 300) & (g20["npl_plus_admin_pct"] == 10)].iloc[0]
    r500_dr = float(g500_10["min_rationed_pct_to_beat_drainage"])
    r500_b1 = float(g500_10["min_rationed_pct_for_BCR_1"])
    r300_dr = float(g300_10["min_rationed_pct_to_beat_drainage"])

    ax_c2.axhline(1.0, color=INK, ls="--", lw=0.68, zorder=2.5)
    ax_c2.axhline(drain_bcr, color="#0F766E", ls=":", lw=0.78, zorder=2.5)
    ax_c2.scatter([r500_dr, r500_b1], [drain_bcr, 1.0], s=14, color="#0072B2", edgecolor="white", lw=0.45, zorder=5.5)
    ax_c2.scatter([r300_dr], [drain_bcr], s=14, color="#0F766E", edgecolor="white", lw=0.45, zorder=5.5)

    halo_c2 = [pe.withStroke(linewidth=1.8, foreground="white")]
    ax_c2.text(98.5, drain_bcr - 0.16, f"Drainage ({drain_bcr:.2f})", ha="right", va="top",
               fontsize=4.00, fontweight="bold", color="#0F766E", path_effects=halo_c2, zorder=6)
    ax_c2.text(98.5, 0.20, "BCR = 1.0", ha="right", va="bottom",
               fontsize=4.00, color=SLATE, path_effects=halo_c2, zorder=6)
    # Place annotation strictly in pure open white space above the <=US$300 dashed curve (zero line crossings!)
    ax_c2.annotate(
        f"≤US$500 flips <{r500_dr:.1f}%\n(BCR < 1 below {r500_b1:.1f}%)",
        xy=(r500_dr, drain_bcr + 0.15), xytext=(33.5, 6.25),
        ha="center", va="center", fontsize=3.95, fontweight="bold", color="#0072B2", linespacing=1.08,
        arrowprops=dict(arrowstyle="-|>,head_length=0.20,head_width=0.10", color="#0072B2", lw=0.55, shrinkA=1.0, shrinkB=2.0),
        path_effects=halo_c2, zorder=6,
    )

    ax_c2.set_xlim(8, 102)
    ax_c2.set_xticks([10, 25, 50, 75, 100])
    ax_c2.set_xticklabels(["10", "25", "50", "75", "100"], fontsize=5.35)
    ax_c2.set_ylim(0, 11.4)
    ax_c2.set_yticks([0, 3, 6, 9])
    ax_c2.set_yticklabels(["0", "3", "6", "9"], fontsize=5.35)
    ax_c2.set_xlabel("Genuine cash-rationing share (%)", fontsize=6.1, labelpad=2.8)
    ax_c2.set_ylabel("Guarantee BCR", fontsize=6.05, labelpad=2.2)
    ax_c2.grid(color=GRID_COL, lw=0.35, ls=":", zorder=0)
    ax_c2.legend(
        loc="upper left", bbox_to_anchor=(0.01, 1.02),
        ncol=1, frameon=False, fontsize=4.05, handlelength=1.15, handletextpad=0.25, labelspacing=0.18,
    )

    # --- Panel D: Split Symmetric Social BCR + Kaldor-Hicks Resource BCR + Deadweight / Unadopted Share ---
    tg500 = lev[lev["lever_param"] == "Targeted_vs_Cap500"].iloc[0]
    g50_bcr = float(gapp[(gapp["cash_cap_usd_ha"] == 500) & (gapp["rationed_share_pct"] == 50) & (gapp["npl_plus_admin_pct"] == 10) & (gapp["target_surcharge_pct"] == 20)]["social_BCR_MCF115"].iloc[0])

    def _lev_row(ltype, lparam):
        if ltype is None:
            return lev[lev["lever_param"] == lparam].iloc[0]
        return lev[(lev["lever_type"] == ltype) & (lev["lever_param"] == lparam)].iloc[0]

    r_cr15 = _lev_row(None, "Credit_Reform_15_to_5pct")
    r_pv10 = _lev_row("PV_Neutral_CostShare_r15", "PV_share=10%")
    r_y20  = _lev_row("Year0_Upfront_Subsidy_r15", "Y0_sub=20%")
    r_y50  = _lev_row("Year0_Upfront_Subsidy_r15", "Y0_sub=50%")

    pol_rows = [
        ("Targeted loan guarantee*\n(≤US$500, 100% rationed)",
         float(tg500["social_BCR_MCF115"]), None, None, float(tg500["kh_resource_bcr"]),
         float(tg500["deadweight_share_pct"]), None, "guar"),
        ("Subsurface drainage",
         float(ib.loc["Subsurface_Drainage_E_D", "social_BCR_MCF115"]),
         float(ib.loc["Subsurface_Drainage_E_D", "social_BCR_leakage20_MCF115"]),
         float(ib.loc["Subsurface_Drainage_E_D", "social_BCR_command_MCF115"]), None, 0.0,
         (1.0 - float(ib.loc["Subsurface_Drainage_E_D", "delta_area_Mha"]) / float(ib.loc["Subsurface_Drainage_E_D", "delta_usable_cap_Mha"])) * 100.0, "infra"),
        ("Water conveyance",
         float(ib.loc["Water_Conveyance_E_W", "social_BCR_MCF115"]),
         float(ib.loc["Water_Conveyance_E_W", "social_BCR_leakage20_MCF115"]),
         float(ib.loc["Water_Conveyance_E_W", "social_BCR_command_MCF115"]), None, 0.0,
         (1.0 - float(ib.loc["Water_Conveyance_E_W", "delta_area_Mha"]) / float(ib.loc["Water_Conveyance_E_W", "delta_usable_cap_Mha"])) * 100.0, "infra"),
        ("Drainage + conveyance",
         float(ib.loc["Joint_Irrig_Hydro_E_WD", "social_BCR_MCF115"]),
         float(ib.loc["Joint_Irrig_Hydro_E_WD", "social_BCR_leakage20_MCF115"]),
         float(ib.loc["Joint_Irrig_Hydro_E_WD", "social_BCR_command_MCF115"]), None, 0.0,
         (1.0 - float(ib.loc["Joint_Irrig_Hydro_E_WD", "delta_area_Mha"]) / float(ib.loc["Joint_Irrig_Hydro_E_WD", "delta_usable_cap_Mha"])) * 100.0, "infra"),
        ("Rainfed-to-irrigated",
         float(ib.loc["Rainfed_Irrig_Conv_Extra", "social_BCR_MCF115"]),
         float(ib.loc["Rainfed_Irrig_Conv_Extra", "social_BCR_leakage20_MCF115"]),
         float(ib.loc["Rainfed_Irrig_Conv_Extra", "social_BCR_command_MCF115"]), None, 0.0,
         (1.0 - float(ib.loc["Rainfed_Irrig_Conv_Extra", "delta_area_Mha"]) / float(ib.loc["Rainfed_Irrig_Conv_Extra", "delta_usable_cap_Mha"])) * 100.0, "infra"),
        ("Loan-rate cut (15%→5%)",
         float(r_cr15["social_BCR_MCF115"]), None, None, float(r_cr15["kh_resource_bcr"]),
         float(r_cr15["deadweight_share_pct"]), None, "blanket"),
        ("6-yr cost share (10%)",
         float(r_pv10["social_BCR_MCF115"]), None, None, float(r_pv10["kh_resource_bcr"]),
         float(r_pv10["deadweight_share_pct"]), None, "blanket"),
        ("Year-0 subsidy (20%)",
         float(r_y20["social_BCR_MCF115"]), None, None, float(r_y20["kh_resource_bcr"]),
         float(r_y20["deadweight_share_pct"]), None, "blanket"),
        ("Year-0 subsidy (50%)",
         float(r_y50["social_BCR_MCF115"]), None, None, float(r_y50["kh_resource_bcr"]),
         float(r_y50["deadweight_share_pct"]), None, "blanket"),
    ][::-1]

    y_d = np.arange(len(pol_rows))
    for i in range(len(pol_rows)):
        if i % 2 == 1:
            ax_d1.axhspan(i - 0.48, i + 0.48, facecolor=BAND_COL, edgecolor="none", zorder=0)
            ax_d2.axhspan(i - 0.48, i + 0.48, facecolor=BAND_COL, edgecolor="none", zorder=0)

    for y_div in (3.5, 7.5):
        ax_d1.axhline(y_div, color="#CBD5E1", lw=0.65, ls="-", zorder=2)
        ax_d2.axhline(y_div, color="#CBD5E1", lw=0.65, ls="-", zorder=2)

    ax_d1.axvline(1.0, color=INK, ls="--", lw=0.75, zorder=2.5)
    COL_KH = "#8B3A62"  # Plum for symmetric Kaldor-Hicks resource BCR

    for i, (lbl, bcr_v, leak_v, cmd_v, kh_v, dw_v, un_v, grp) in enumerate(pol_rows):
        if grp == "guar":
            bar_w = 2.34
            ax_d1.barh(i, bar_w, height=0.54, color="#0072B2", alpha=0.90, edgecolor="white", lw=0.45, zorder=3)
            for xb in (1.98, 2.05):
                ax_d1.plot([xb - 0.04, xb + 0.04], [i - 0.26, i + 0.26], color="white", lw=1.25, zorder=4)
            ax_d1.text(bar_w + 0.05, i + 0.14, f"{bcr_v:.2f} (50%: {g50_bcr:.2f})", va="center", ha="left",
                       fontsize=4.25, fontweight="bold", color="#0072B2", zorder=5)
            if kh_v is not None:
                ax_d1.text(bar_w + 0.05, i - 0.18, f"KH {kh_v:.2f}", va="center", ha="left",
                           fontsize=4.10, fontweight="bold", color=COL_KH, zorder=5)
            ax_d2.barh(i, dw_v, height=0.54, color="#E69F00", alpha=0.85, edgecolor="none", zorder=3)
            ax_d2.text(dw_v + 3.0, i, f"{dw_v:.1f}%*", va="center", ha="left",
                       fontsize=4.85, fontweight="bold", color="#B45309", zorder=5)
            continue

        col_b = "#0F766E" if bcr_v >= 1.0 else "#C84B0F"
        ax_d1.barh(i, bcr_v, height=0.54, color=col_b, alpha=0.86, edgecolor="none", zorder=3)
        if leak_v is not None:
            ax_d1.scatter([leak_v], [i], marker="v", s=16, facecolor="#E69F00" if leak_v >= 1.0 else "#C84B0F",
                          edgecolor=INK, lw=0.55, zorder=5.2)
        if cmd_v is not None:
            ax_d1.scatter([cmd_v], [i], marker="D", s=16, facecolor="white", edgecolor=INK, lw=0.80, zorder=5)
        if kh_v is not None:
            ax_d1.scatter([kh_v], [i], marker="s", s=16, facecolor="white", edgecolor=COL_KH, lw=0.95, zorder=5.4)

        if grp == "blanket" and kh_v is not None:
            bcr_s = f"{bcr_v:.2f} (KH {kh_v:.2f})"
            # Start strictly right of the x=1.0 dashed line so the line never slices through text!
            ax_d1.text(1.08, i, bcr_s, va="center", ha="left",
                       fontsize=4.15, color=INK,
                       path_effects=[pe.withStroke(linewidth=1.8, foreground="white")], zorder=6)
        else:
            x_lbl = max(bcr_v, 0.0) + 0.055
            bcr_s = f"{bcr_v:.2f} / {leak_v:.2f} / {cmd_v:.2f}" if (leak_v is not None and cmd_v is not None) else f"{bcr_v:.2f}"
            ax_d1.text(x_lbl, i, bcr_s, va="center", ha="left",
                       fontsize=4.20, fontweight="bold" if bcr_v >= 1.0 else "normal",
                       color="#C84B0F" if (leak_v is not None and bcr_v >= 1.0 and leak_v < 1.0) else (col_b if bcr_v >= 1.0 else INK),
                       path_effects=[pe.withStroke(linewidth=1.8, foreground="white")], zorder=6)

        if dw_v > 0:
            ax_d2.barh(i, dw_v, height=0.54, color="#C84B0F", alpha=0.80, edgecolor="none", zorder=3)
            ax_d2.text(dw_v + 3.0, i, f"{dw_v:.1f}%", va="center", ha="left",
                       fontsize=4.85, fontweight="bold", color="#C84B0F", zorder=5)
        else:
            ax_d2.barh(i, un_v, height=0.54, facecolor="#DCE4EE", alpha=1.0, edgecolor="#475569", lw=0.60, hatch="////", zorder=3)
            ax_d2.text(un_v + 3.0, i, f"{un_v:.0f}%", va="center", ha="left",
                       fontsize=4.80, fontweight="bold", color="#334155", zorder=5)

    ax_d1.set_yticks(y_d)
    ax_d1.set_yticklabels([p[0] for p in pol_rows], fontsize=5.00, color=INK)
    ax_d1.set_ylim(-0.48, len(pol_rows) - 0.52)
    ax_d1.set_xlim(0.0, 3.68)
    ax_d1.set_xticks([0, 1, 2])
    ax_d1.set_xticklabels(["0", "1", "2"], fontsize=5.75)
    ax_d1.set_xlabel("Social & KH BCR (MCF = 1.15)", fontsize=6.2, labelpad=2.8)
    ax_d1.grid(axis="x", color=GRID_COL, lw=0.38, ls=":", zorder=0)
    ax_d1.text(3.60, 0.55, "Blanket transfers\n(vs. 15% APR)",
               ha="right", va="center", fontsize=4.10, color=SLATE, style="italic", linespacing=1.12, zorder=5)

    ax_d2.set_yticks(y_d)
    ax_d2.set_yticklabels([])
    ax_d2.set_ylim(-0.48, len(pol_rows) - 0.52)
    ax_d2.set_xlim(0, 128)
    ax_d2.set_xticks([0, 50, 100])
    ax_d2.set_xticklabels(["0", "50", "100"], fontsize=5.75)
    ax_d2.set_xlabel("Leakage / unadopted (%)", fontsize=6.2, labelpad=2.8)
    ax_d2.grid(axis="x", color=GRID_COL, lw=0.38, ls=":", zorder=0)
    ax_d2.text(125.0, 5.50, "Command\nunadopted",
               ha="right", va="center", fontsize=4.10, color="#475569", style="italic", linespacing=1.12, zorder=5)

    hd_bar = mpatches.Patch(facecolor="#0F766E", alpha=0.86, label="Targeted")
    hd_lk  = mlines.Line2D([], [], ls="", marker="v", ms=3.4, mfc="#E69F00", mec=INK, mew=0.55, label="20% overrun")
    hd_cmd = mlines.Line2D([], [], ls="", marker="D", ms=3.1, mfc="white", mec=INK, mew=0.75, label="Full-area")
    hd_kh  = mlines.Line2D([], [], ls="", marker="s", ms=3.3, mfc="white", mec=COL_KH, mew=0.90, label="KH-BCR")
    # Column-major ncol=2: [bar, cmd] in Col 1 and [overrun, kh] in Col 2 -> reads left-to-right matching triple values!
    ax_d1.legend(
        handles=[hd_bar, hd_cmd, hd_lk, hd_kh], loc="lower left", bbox_to_anchor=(-0.03, 1.014),
        ncol=2, frameon=False, fontsize=4.35, handlelength=0.90, columnspacing=0.65,
        handletextpad=0.22, labelspacing=0.36, borderpad=0.0,
    )

    hd2_tl = mpatches.Patch(facecolor="#E69F00", alpha=0.85, edgecolor="none", label="Target leak*")
    hd2_un = mpatches.Patch(facecolor="#DCE4EE", edgecolor="#475569", lw=0.60, hatch="////", label="Unadopted area")
    hd2_dw = mpatches.Patch(facecolor="#C84B0F", alpha=0.80, edgecolor="none", label="Deadweight")
    ax_d2.legend(
        handles=[hd2_tl, hd2_un, hd2_dw], loc="lower left", bbox_to_anchor=(-0.06, 1.014),
        ncol=2, frameon=False, fontsize=4.20, handlelength=0.85, columnspacing=0.48,
        handletextpad=0.20, labelspacing=0.36, borderpad=0.0,
    )

    # Lock Row-2 bottom x-axis labels AND all 3 left y-axis labels (A, C1, C2) to ONE exact line!
    fig.canvas.draw()
    ax_c2.xaxis.set_label_coords(0.5, -0.050 / ax_c2.get_position().height)
    ax_d1.xaxis.set_label_coords(0.5, -0.050 / H_BOT)
    ax_d2.xaxis.set_label_coords(0.5, -0.050 / H_BOT)
    ax_a.yaxis.set_label_coords(-0.044 / ax_a.get_position().width, 0.5)
    ax_c1.yaxis.set_label_coords(-0.044 / ax_c1.get_position().width, 0.5)
    ax_c2.yaxis.set_label_coords(-0.044 / ax_c2.get_position().width, 0.5)

    # Bold uppercase panel tags aligned on exact horizontal/vertical axes!
    for x, y, ch in [(0.008, 0.968, "A"), (0.494, 0.968, "B"), (0.008, 0.572, "C"), (0.440, 0.572, "D")]:
        fig.text(x, y, ch, fontsize=9.8, fontweight="bold", color=INK)

    audit_text_overlaps(fig, "Fig5")
    save_fig(fig, "Fig5_Shapley_Hydrology_and_Public_Finance_v5", tight=False)


# =============================================================================
# FIGURE 4: Global Optimal Pathway Geography, Correlated MC Confidence & Top Countries
# =============================================================================
def plot_fig4(world=None):
    ne = load_ne50m_layers()
    alloc = pd.read_csv(V5_DIR / "Global_v5_E0_Primary_Allocations.csv")
    gp = pd.read_csv(TABLES / "Global_v5_Grid_Probability.csv")

    LON_MIN, LON_MAX = -135.0, 180.0
    LAT_MIN, LAT_MAX = -48.0, 64.0

    H_FIG = 132.0 * MM
    fig = plt.figure(figsize=(W_FULL, H_FIG), facecolor="white")

    # =========================================================================
    # ARCHITECTURAL SUBPLOT GRID (Paired Maps + External 5-Degree Zonal Profiles)
    #   Map A & Map B share [MAP_X0..MAP_X0+MAP_W]; Zonal panels share [LAT_X0..LAT_X0+LAT_W]
    #   Row A shares Y0_A..Y0_A+H_MAP; Row B shares Y0_B..Y0_B+H_MAP
    # =========================================================================
    MAP_X0, MAP_W = 0.048, 0.800
    LAT_X0, LAT_W = 0.860, 0.128
    H_MAP = 0.400
    Y0_A = 0.556
    Y0_B = 0.068

    ax_a = fig.add_axes([MAP_X0, Y0_A, MAP_W, H_MAP])
    ax_a_lat = fig.add_axes([LAT_X0, Y0_A, LAT_W, H_MAP])
    ax_b = fig.add_axes([MAP_X0, Y0_B, MAP_W, H_MAP])
    ax_b_lat = fig.add_axes([LAT_X0, Y0_B, LAT_W, H_MAP])

    # Shared bubble area scale across Panel A and Panel B for direct cross-map comparability
    def _sz_grid(ha):
        return np.clip((np.asarray(ha, dtype=float) / 260.0) ** 0.78 * 1.22, 1.0, 26.0)

    # --- Panel A: Rectangular 1:50M Global Dominant Optimal Pathway Map (E0_v5_primary) ---
    _draw_rect_map_base(ax_a, ne, world, LON_MIN, LON_MAX, LAT_MIN, LAT_MAX, tick_fs=5.55)

    g_m = alloc.groupby(["grid_id", "longitude", "latitude", "material"], as_index=False)["allocated_area_ha"].sum()
    g_tot = g_m.groupby(["grid_id", "longitude", "latitude"], as_index=False)["allocated_area_ha"].sum().rename(columns={"allocated_area_ha": "tot_ha"})
    g_dom = g_m.loc[g_m.groupby("grid_id")["allocated_area_ha"].idxmax()].merge(g_tot, on=["grid_id", "longitude", "latitude"])

    active_mats = ["gypsum_manure", "gypsum", "manure", "straw"]

    # Single unified ascending-area pass so major G+M centers stay visible over small points
    g_plot = g_dom.sort_values("tot_ha", ascending=True)
    ax_a.scatter(
        g_plot["longitude"], g_plot["latitude"], s=_sz_grid(g_plot["tot_ha"]),
        c=[PAL[m] for m in g_plot["material"]],
        alpha=0.88, linewidths=0.16, edgecolor="white", zorder=4.2,
    )

    halo_w = [pe.withStroke(linewidth=2.0, foreground="white")]

    # South Pacific Legend cleanly tucked in rectangular bottom-left ocean bay
    tot_a_mha = alloc["allocated_area_ha"].sum() / 1e6
    tot_g_mt = alloc["incremental_grain_6yr_t"].sum() / 1e6
    tot_npv_b = alloc["farmer_npv_usd"].sum() / 1e9
    lx0 = 0.014
    ax_a.text(lx0, 0.404, f"Optimal (E0 = {fmt_half_up(tot_a_mha, 2)} Mha)", transform=ax_a.transAxes,
              fontsize=5.0, fontweight="bold", color=INK, va="top", path_effects=halo_w, zorder=6)
    ax_a.text(lx0, 0.348, f"{fmt_half_up(tot_g_mt, 1)} Mt grain · US${fmt_half_up(tot_npv_b, 2)}B · Mha", transform=ax_a.transAxes,
              fontsize=4.50, color=SLATE, va="top", path_effects=halo_w, zorder=6)

    for ki, mat in enumerate(active_mats):
        am = alloc.loc[alloc["material"] == mat, "allocated_area_ha"].sum() / 1e6
        sh = am / tot_a_mha * 100.0
        yy = 0.278 - ki * 0.050
        ax_a.scatter([lx0 + 0.006], [yy], s=15, c=PAL[mat], edgecolor="white", lw=0.35, transform=ax_a.transAxes, zorder=6)
        ax_a.text(lx0 + 0.015, yy, f"{NICE_NAME[mat]}: {fmt_half_up(am, 2)} ({fmt_half_up(sh, 1)}%)",
                  transform=ax_a.transAxes, fontsize=4.55, color=INK, va="center", path_effects=halo_w, zorder=6)

    ax_a.text(lx0, 0.058, "Grid (10³ ha):", transform=ax_a.transAxes, fontsize=4.45, color=SLATE, va="center", path_effects=halo_w, zorder=6)
    for xi_s, ha_ref, lbl_s in [(lx0 + 0.078, 500, "0.5"), (lx0 + 0.113, 4000, "4"), (lx0 + 0.141, 15000, "15")]:
        ax_a.scatter([xi_s], [0.058], s=_sz_grid(ha_ref), facecolor="#64748B", alpha=0.68, edgecolor="white", lw=0.35,
                     transform=ax_a.transAxes, zorder=6)
        ax_a.text(xi_s + 0.008, 0.058, lbl_s, transform=ax_a.transAxes, fontsize=4.45, color=SLATE, va="center", ha="left", path_effects=halo_w, zorder=6)

    # Embedded South Atlantic Cereal x Pathway Breakdown Inset (pure open ocean: 34°W-8°E, 45°S-14°S)
    ax_a.add_patch(mpatches.Rectangle(
        (0.288, 0.020), 0.204, 0.314, transform=ax_a.transAxes,
        facecolor="white", alpha=0.88, edgecolor="none", zorder=5.2,
    ))
    ax_crop = ax_a.inset_axes([0.336, 0.112, 0.148, 0.214], zorder=6)
    ax_crop.set_facecolor("none")
    crop_ord = ["rice", "maize", "wheat"]
    cr_m = alloc.groupby(["crop", "material"])["allocated_area_ha"].sum().unstack(fill_value=0.0) / 1e6
    cr_npv = alloc.groupby("crop")["farmer_npv_usd"].sum() / 1e9
    yc_in = np.arange(len(crop_ord))
    lc_in = np.zeros(len(crop_ord))
    for mat in active_mats:
        if mat not in cr_m.columns:
            continue
        vals = np.array([float(cr_m.loc[c, mat]) if c in cr_m.index else 0.0 for c in crop_ord])
        ax_crop.barh(yc_in, vals, left=lc_in, height=0.58, color=PAL[mat], edgecolor="white", lw=0.25, zorder=3)
        lc_in += vals

    halo_in = [pe.withStroke(linewidth=2.0, foreground="white")]
    for idx_c, ck in enumerate(crop_ord):
        npv_c = float(cr_npv.loc[ck])
        ax_crop.text(lc_in[idx_c] + 0.04, idx_c, f"{fmt_half_up(lc_in[idx_c], 2)} (US${fmt_half_up(npv_c, 2)}B)",
                     va="center", ha="left", fontsize=4.15, fontweight="bold" if ck == "rice" else "normal",
                     color=INK, path_effects=halo_in)

    ax_crop.set_yticks(yc_in)
    ax_crop.set_yticklabels([c.capitalize() for c in crop_ord], fontsize=4.45, fontweight="bold", color=INK)
    ax_crop.set_xlim(0, 2.50)
    ax_crop.set_xticks([0, 0.5, 1.0])
    ax_crop.set_xticklabels(["0", "0.5", "1.0"], fontsize=4.25)
    ax_crop.set_xlabel("Cereal area (Mha)", fontsize=4.40, labelpad=1.0, color=SLATE)
    ax_crop.tick_params(axis="y", length=0, pad=1.8)
    ax_crop.tick_params(axis="x", length=1.5, width=0.45, pad=0.8)
    ax_crop.spines["top"].set_visible(False)
    ax_crop.spines["right"].set_visible(False)
    ax_crop.spines["bottom"].set_bounds(0.0, 1.0)
    ax_crop.spines["left"].set_linewidth(0.45)
    ax_crop.spines["bottom"].set_linewidth(0.45)
    ax_crop.spines["left"].set_color("#64748B")
    ax_crop.spines["bottom"].set_color("#64748B")
    ax_crop.grid(axis="x", color="#E2E8F0", lw=0.35, ls=":", zorder=0)
    ax_crop.xaxis.set_label_coords(0.5 / 2.50, -0.056 / 0.214)

    # Embedded Southern Indian Ocean Top-8 E0 Nations Inset (strictly west of Western Australia < 0.782!)
    ax_a.add_patch(mpatches.Rectangle(
        (0.564, 0.020), 0.216, 0.436, transform=ax_a.transAxes,
        facecolor="white", alpha=0.90, edgecolor="none", zorder=5.2,
    ))
    ax_top8 = ax_a.inset_axes([0.618, 0.112, 0.156, 0.298], zorder=6)
    ax_top8.set_facecolor("none")

    ct_m = alloc.groupby(["country", "material"])["allocated_area_ha"].sum().unstack(fill_value=0.0) / 1e6
    ct_tot = alloc.groupby("country").agg(
        area=("allocated_area_ha", "sum"),
        npv=("farmer_npv_usd", "sum"),
        grain=("incremental_grain_6yr_t", "sum"),
    )
    top8 = ct_tot.sort_values("npv", ascending=False).head(8).iloc[::-1]
    top5_a_pct = ct_tot.sort_values("npv", ascending=False).head(5)["area"].sum() / ct_tot["area"].sum() * 100.0
    top5_n_pct = ct_tot.sort_values("npv", ascending=False).head(5)["npv"].sum() / ct_tot["npv"].sum() * 100.0

    y_c = np.arange(len(top8))
    for i in range(len(top8)):
        if i % 2 == 1:
            ax_top8.axhspan(i - 0.48, i + 0.48, facecolor=BAND_COL, edgecolor="none", zorder=0)

    left = np.zeros(len(top8))
    for mat in active_mats:
        if mat not in ct_m.columns:
            continue
        vals = np.array([float(ct_m.loc[c, mat]) if c in ct_m.index else 0.0 for c in top8.index])
        ax_top8.barh(y_c, vals, left=left, height=0.62, color=PAL[mat], edgecolor="white", lw=0.35, zorder=3)
        left += vals

    ax_top8.axhline(2.5, color="#CBD5E1", ls=":", lw=0.70, zorder=1)
    X_NPV_COL = 1.48
    X_HA_COL  = 2.34
    for i, (cname, r) in enumerate(top8.iterrows()):
        npv_b = float(r["npv"]) / 1e9
        npv_ha = float(r["npv"]) / max(float(r["area"]), 1.0)
        is_t3 = i >= 5
        ax_top8.text(X_NPV_COL, i, fmt_half_up(npv_b, 2), va="center", ha="right",
                     fontsize=4.15, fontweight="bold" if is_t3 else "normal", color=INK, zorder=5)
        ax_top8.text(X_HA_COL, i, f"{int(Decimal(str(npv_ha)).quantize(Decimal('1'), rounding=ROUND_HALF_UP)):,}",
                     va="center", ha="right",
                     fontsize=4.10, color=INK if is_t3 else SLATE,
                     fontweight="bold" if is_t3 else "normal", zorder=5)

    ax_top8.text(-0.62, len(top8) - 0.14, "Top 8 (E0)", ha="left", va="bottom",
                 fontsize=4.05, fontweight="bold", color=INK, clip_on=False)
    ax_top8.text(X_NPV_COL, len(top8) - 0.14, "NPV (US$B)", ha="right", va="bottom",
                 fontsize=3.85, fontweight="bold", color=INK, clip_on=False)
    ax_top8.text(X_HA_COL, len(top8) - 0.14, r"US\$ ha$^{\mathbf{-1}}$", ha="right", va="bottom",
                 fontsize=3.85, fontweight="bold", color=SLATE, clip_on=False)
    ax_top8.text(1.06, 1.08, f"Top 5 nations:\n{fmt_half_up(top5_a_pct, 1)}% area\n{fmt_half_up(top5_n_pct, 1)}% NPV",
                 ha="right", va="center", fontsize=3.95, fontweight="bold", color="#334155", linespacing=1.12)

    ax_top8.set_yticks(y_c)
    ax_top8.set_yticklabels([c.replace("United States of America", "USA") for c in top8.index], fontsize=4.40, color=INK)
    for idx_y, tlbl in enumerate(ax_top8.get_yticklabels()):
        if idx_y >= 5:
            tlbl.set_fontweight("bold")
    ax_top8.set_ylim(-0.48, len(top8) - 0.52)
    ax_top8.set_xlim(0, 2.38)
    ax_top8.set_xticks([0, 0.5, 1.0])
    ax_top8.set_xticklabels(["0", "0.5", "1.0"], fontsize=4.25)
    ax_top8.spines["top"].set_visible(False)
    ax_top8.spines["right"].set_visible(False)
    ax_top8.spines["left"].set_linewidth(0.45)
    ax_top8.spines["bottom"].set_linewidth(0.45)
    ax_top8.spines["bottom"].set_bounds(0.0, 1.0)
    ax_top8.tick_params(axis="y", length=1.8, width=0.45, pad=1.8)
    ax_top8.tick_params(axis="x", length=1.5, width=0.45, pad=0.8)
    ax_top8.set_xlabel("Viable area (Mha)", fontsize=4.45, labelpad=1.2, color=INK)
    ax_top8.grid(axis="x", color=GRID_COL, lw=0.35, ls=":", zorder=0)
    fig.canvas.draw()
    ax_top8.xaxis.set_label_coords(0.5 / 2.38, -0.056 / 0.298)

    # External Right-Hand 5-Degree Zonal E0 Area Profile (aligned cleanly with Map A latitude)
    ax_a_lat.set_facecolor("white")
    alloc["lat_bin"] = np.floor(alloc["latitude"] / 5.0) * 5.0 + 2.5
    lp4 = alloc.groupby(["lat_bin", "material"])["allocated_area_ha"].sum().unstack(fill_value=0.0) / 1e6
    all_bins4 = np.arange(-47.5, 62.5, 5.0)
    lp4 = lp4.reindex(all_bins4, fill_value=0.0)

    ax_a_lat.axhspan(20.0, 45.0, facecolor="#0F766E", alpha=0.09, zorder=0.5)
    for glat in (-30, 30, 60):
        ax_a_lat.axhline(glat, color="#E2E8F0", lw=0.38, ls=":", zorder=0.6)
    ax_a_lat.axhline(0.0, color="#94A3B8", ls="--", lw=0.50, zorder=1.0)

    left_l4 = np.zeros(len(all_bins4))
    for mat in active_mats:
        if mat not in lp4.columns:
            continue
        v_m = lp4[mat].to_numpy()
        ax_a_lat.barh(all_bins4, v_m, left=left_l4, height=4.15, color=PAL[mat], alpha=0.90,
                      edgecolor="white", lw=0.20, zorder=2.2)
        left_l4 += v_m

    ax_a_lat.set_ylim(LAT_MIN, LAT_MAX)
    ax_a_lat.set_yticks([])
    ax_a_lat.set_xlim(0.0, 0.84)
    ax_a_lat.set_xticks([0.0, 0.4, 0.8])
    ax_a_lat.set_xticklabels(["0", "0.4", "0.8"], fontsize=4.80, color=INK)
    ax_a_lat.tick_params(axis="x", length=1.8, width=0.45, pad=1.2, color="#64748B")
    ax_a_lat.set_xlabel("E0 area (Mha / 5° lat)", fontsize=4.85, labelpad=1.6, color=INK)
    ax_a_lat.spines["top"].set_visible(False)
    ax_a_lat.spines["right"].set_visible(False)
    ax_a_lat.spines["left"].set_color("#64748B")
    ax_a_lat.spines["bottom"].set_color("#64748B")
    ax_a_lat.spines["left"].set_linewidth(0.60)
    ax_a_lat.spines["bottom"].set_linewidth(0.60)
    ax_a_lat.grid(axis="x", color="#E2E8F0", lw=0.38, ls=":", zorder=0.5)

    belt_pct = float(alloc[(alloc["latitude"] >= 20) & (alloc["latitude"] <= 45)]["allocated_area_ha"].sum() / alloc["allocated_area_ha"].sum() * 100.0)
    ax_a_lat.plot([0.69, 0.72, 0.72, 0.69], [20.0, 20.0, 45.0, 45.0], color="#0F766E", lw=0.75, zorder=5)
    ax_a_lat.annotate(
        f"20°–45°N:\n{fmt_half_up(belt_pct, 1)}% of E0",
        xy=(0.72, 20.0), xytext=(0.81, 16.5),
        ha="right", va="top", fontsize=4.50, fontweight="bold", color="#0F766E", linespacing=1.12,
        arrowprops=dict(arrowstyle="-", lw=0.60, color="#0F766E", shrinkA=1.0, shrinkB=0.5),
        path_effects=halo_w, zorder=6,
    )

    # --- Panel B: Rectangular 1:50M Global MC Profitability Confidence Map P(NPV > 0) ---
    _draw_rect_map_base(ax_b, ne, world, LON_MIN, LON_MAX, LAT_MIN, LAT_MAX, tick_fs=5.55)

    pcol_b = "mc_prob_uncond_profitable" if "mc_prob_uncond_profitable" in gp.columns else "mc_prob_profitable"
    base_irr = pd.read_csv(
        ROOT / "01_Data/03_Analysis_Input/Global_v5/Global_v5_HWSD2_Rootzone40_05deg_Base.csv",
        usecols=["grid_id", "country_id", "system", "soil_type", "m49", "producer_price_usd_per_t"],
        dtype={"m49": str},
    )
    base_irr = base_irr[base_irr["system"] == "irrigated"].copy()
    base_irr["is_priced"] = base_irr["producer_price_usd_per_t"].notna() & (base_irr["m49"] != "000")
    unit_priced = base_irr.groupby(["grid_id", "country_id", "soil_type"], as_index=False)["is_priced"].any().rename(columns={"is_priced": "unit_priced"})
    gp_w = gp.merge(unit_priced, on=["grid_id", "country_id", "soil_type"], how="left")
    gp_w["unit_priced"] = gp_w["unit_priced"].fillna(True)
    gp_pr = gp_w[gp_w["unit_priced"]].copy()
    gp_un = gp_w[~gp_w["unit_priced"]].copy()

    gp_pr["_pw"] = gp_pr[pcol_b] * gp_pr["background_physical_ha"]
    g_p = gp_pr.groupby(["grid_id", "longitude", "latitude"], as_index=False).agg(
        pw_sum=("_pw", "sum"), ha=("background_physical_ha", "sum")
    )
    g_p["prob"] = g_p["pw_sum"] / np.maximum(g_p["ha"], 1e-6)
    g_p = g_p.sort_values("ha", ascending=True)

    g_un = gp_un.groupby(["grid_id", "longitude", "latitude"], as_index=False)["background_physical_ha"].sum().rename(columns={"background_physical_ha": "ha"})

    cmap_bimod = mcolors.LinearSegmentedColormap.from_list(
        "oe_bimodal_prob", ["#C84B0F", "#E69F00", "#F3E8C8", "#5BB3A6", "#0F766E"]
    )
    sc = ax_b.scatter(
        g_p["longitude"], g_p["latitude"],
        s=_sz_grid(g_p["ha"]),
        c=g_p["prob"] * 100.0, cmap=cmap_bimod, vmin=0, vmax=100,
        alpha=0.90, linewidths=0.14, edgecolor="white", zorder=4,
    )
    if not g_un.empty:
        ax_b.scatter(
            g_un["longitude"], g_un["latitude"],
            s=1.8, facecolor="#9CA3AF", edgecolor="#6B7280", linewidths=0.20, alpha=0.85, zorder=4.5
        )

    tot_gp_ha = gp_w["background_physical_ha"].sum()
    p_hi_ha = gp_pr.loc[gp_pr[pcol_b] >= 0.90, "background_physical_ha"].sum() / 1e6
    p_md_ha = gp_pr.loc[(gp_pr[pcol_b] >= 0.10) & (gp_pr[pcol_b] < 0.90), "background_physical_ha"].sum() / 1e6
    p_lo_ha = gp_pr.loc[gp_pr[pcol_b] < 0.10, "background_physical_ha"].sum() / 1e6
    p_hi_pct = p_hi_ha / (tot_gp_ha / 1e6) * 100.0
    p_md_pct = p_md_ha / (tot_gp_ha / 1e6) * 100.0
    p_lo_pct = p_lo_ha / (tot_gp_ha / 1e6) * 100.0

    lx_b = 0.014
    ax_b.text(lx_b, 0.422, "Profitability confidence", transform=ax_b.transAxes,
              fontsize=4.95, fontweight="bold", color=INK, va="top", path_effects=halo_w, zorder=6)
    ax_b.text(lx_b, 0.368, rf"$\it{{P}}$(NPV > 0) · {fmt_half_up(tot_gp_ha/1e6, 2)} Mha physical", transform=ax_b.transAxes,
              fontsize=4.45, color=SLATE, va="top", path_effects=halo_w, zorder=6)
    for bi, (sw_col, col_b, fw_b, txt_b) in enumerate([
        ("#0F766E", "#0F766E", "bold",   f"≥90%: {fmt_half_up(p_hi_ha, 2)} Mha ({fmt_half_up(p_hi_pct, 1)}%)"),
        ("#D99B26", "#9A6B11", "normal", f"10–90%: {fmt_half_up(p_md_ha, 2)} Mha ({fmt_half_up(p_md_pct, 1)}%)"),
        ("#C84B0F", "#C84B0F", "bold",   f"<10%: {fmt_half_up(p_lo_ha, 2)} Mha ({fmt_half_up(p_lo_pct, 1)}%)"),
    ]):
        yb_l = 0.304 - bi * 0.047
        ax_b.scatter([lx_b + 0.006], [yb_l], s=13, c=sw_col, edgecolor="white", lw=0.35, transform=ax_b.transAxes, zorder=6)
        ax_b.text(lx_b + 0.015, yb_l, txt_b, transform=ax_b.transAxes, fontsize=4.50, fontweight=fw_b,
                  color=col_b, va="center", path_effects=halo_w, zorder=6)

    cax_b = ax_b.inset_axes([lx_b, 0.130, 0.126, 0.034])
    cb_b = fig.colorbar(sc, cax=cax_b, orientation="horizontal")
    cb_b.set_ticks([0, 50, 100])
    cb_b.ax.set_xticklabels(["0%", "50%", "100%"])
    cb_b.ax.tick_params(labelsize=4.45, length=1.6, width=0.45, pad=1.0)
    cb_b.outline.set_linewidth(0.42)
    cb_b.outline.set_edgecolor("#64748B")
    cax_b.axvline(10.0, color="white", lw=0.75, alpha=0.90, zorder=5)
    cax_b.axvline(90.0, color="white", lw=0.75, alpha=0.90, zorder=5)

    # Matching unified bubble size scale in Panel B
    ax_b.text(lx_b, 0.046, "Grid (10³ ha):", transform=ax_b.transAxes, fontsize=4.45, color=SLATE, va="center", path_effects=halo_w, zorder=6)
    for xi_s, ha_ref, lbl_s in [(lx_b + 0.078, 500, "0.5"), (lx_b + 0.113, 4000, "4"), (lx_b + 0.141, 15000, "15")]:
        ax_b.scatter([xi_s], [0.046], s=_sz_grid(ha_ref), facecolor="#64748B", alpha=0.68, edgecolor="white", lw=0.35,
                     transform=ax_b.transAxes, zorder=6)
        ax_b.text(xi_s + 0.008, 0.046, lbl_s, transform=ax_b.transAxes, fontsize=4.45, color=SLATE, va="center", ha="left", path_effects=halo_w, zorder=6)

    # --- Physical / Profitable (P>=90%) / Usable -> E0 Attrition Inset Inside Map B's Southern Indian Ocean ---
    cr4 = pd.read_csv(TABLES / "Global_v5_Country_Results.csv")
    a1_cty = cr4[cr4["scenario_id"] == "A1_v5_fixed_crop"].set_index("country")["allocated_area_ha"] / 1e6
    e0_cty = cr4[cr4["scenario_id"] == "E0_v5_primary"].set_index("country")["allocated_area_ha"] / 1e6
    gp_cty = gp_w.groupby("country").agg(
        phys=("background_physical_ha", lambda s: s.sum() / 1e6),
        p90=("background_physical_ha", lambda s: s[gp_w.loc[s.index, pcol_b] >= 0.90].sum() / 1e6),
    )
    fn_df = gp_cty.join(a1_cty.rename("usable"), how="left").join(e0_cty.rename("e0"), how="left").fillna(0.0)
    fn_list = [
        ("United States of America", "USA*"),
        ("Mexico",                   "Mexico*"),
        ("Egypt",                    "Egypt"),
        ("Iraq",                     "Iraq"),
        ("Iran",                     "Iran"),
        ("Pakistan",                 "Pakistan"),
        ("India",                    "India"),
        ("China",                    "China"),
    ]

    # Strictly west of Western Australia (< 0.780)!
    ax_b.add_patch(mpatches.Rectangle(
        (0.548, 0.020), 0.232, 0.440, transform=ax_b.transAxes,
        facecolor="white", alpha=0.92, edgecolor="none", zorder=5.2,
    ))
    ax_fn = ax_b.inset_axes([0.608, 0.106, 0.164, 0.256], zorder=6)
    ax_fn.set_facecolor("none")

    y_fn = np.arange(len(fn_list))
    for i, (ck_raw, ck_lbl) in enumerate(fn_list):
        if i % 2 == 1:
            ax_fn.axhspan(i - 0.48, i + 0.48, facecolor=BAND_COL, edgecolor="none", zorder=0)
        rf_row = fn_df.loc[ck_raw]
        v_ph = float(rf_row["phys"])
        v_p9 = float(rf_row["p90"])
        v_us = float(rf_row["usable"])
        v_e0 = float(rf_row["e0"])
        ax_fn.barh(i, v_ph, height=0.68, color="#CBD5E1", edgecolor="none", zorder=2)
        ax_fn.barh(i, v_p9, height=0.46, color="#5BB3A6", edgecolor="none", zorder=3)
        ax_fn.barh(i, v_e0, height=0.28, color="#1E3A8A", edgecolor="none", zorder=4)
        ax_fn.plot([v_us, v_us], [i - 0.34, i + 0.34], color=INK, lw=1.05, zorder=5)
        ax_fn.text(1.66, i, f"{fmt_half_up(v_ph, 2)}→{fmt_half_up(v_e0, 2)}", va="center", ha="left",
                   fontsize=4.05, fontweight="bold" if i >= 5 else "normal",
                   color="#C84B0F" if v_e0 < 0.005 else INK, zorder=5)

    ax_fn.axhline(1.5, color="#CBD5E1", ls=":", lw=0.65, zorder=1)
    # Mathematically exact orthogonal-filter summary (· for parallel filters, → for final E0 intersection!)
    ax_fn.text(-0.84, len(fn_list) - 0.14,
               f"Global: {fmt_half_up(tot_gp_ha/1e6, 2)} · {fmt_half_up(p_hi_ha, 2)} (≥90%) · {fmt_half_up(float(a1_cty.sum()), 2)} usable → {fmt_half_up(tot_a_mha, 2)} E0",
               ha="left", va="bottom", fontsize=3.70, fontweight="bold", color=INK, clip_on=False)
    h_fn_p = mpatches.Patch(facecolor="#CBD5E1", label="Physical")
    h_fn_9 = mpatches.Patch(facecolor="#5BB3A6", label="≥90%")
    h_fn_u = mlines.Line2D([], [], ls="", marker="|", ms=5.0, mfc=INK, mec=INK, mew=1.1, label="Usable")
    h_fn_e = mpatches.Patch(facecolor="#1E3A8A", label="E0")
    ax_fn.legend(
        handles=[h_fn_p, h_fn_9, h_fn_u, h_fn_e],
        loc="lower left", bbox_to_anchor=(-0.34, 1.15), ncol=4, frameon=False,
        fontsize=3.95, handlelength=0.72, columnspacing=0.62, handletextpad=0.20, borderpad=0.0,
    )
    ax_fn.text(0.32, 0.50, "*cost-limited", ha="left", va="center", fontsize=4.00, style="italic", color="#C84B0F")

    ax_fn.set_yticks(y_fn)
    ax_fn.set_yticklabels([lbl for _, lbl in fn_list], fontsize=4.35, color=INK)
    for idx_y, tlbl in enumerate(ax_fn.get_yticklabels()):
        if idx_y >= 5:
            tlbl.set_fontweight("bold")
        elif idx_y <= 1:
            tlbl.set_color("#C84B0F")
    ax_fn.set_ylim(-0.48, len(fn_list) - 0.52)
    ax_fn.set_xlim(0, 2.60)
    ax_fn.set_xticks([0, 0.8, 1.6])
    ax_fn.set_xticklabels(["0", "0.8", "1.6"], fontsize=4.25)
    ax_fn.spines["top"].set_visible(False)
    ax_fn.spines["right"].set_visible(False)
    ax_fn.spines["left"].set_linewidth(0.45)
    ax_fn.spines["bottom"].set_linewidth(0.45)
    ax_fn.spines["bottom"].set_bounds(0.0, 1.6)
    ax_fn.tick_params(axis="y", length=1.6, width=0.45, pad=1.6)
    ax_fn.tick_params(axis="x", length=1.4, width=0.45, pad=0.8)
    ax_fn.set_xlabel("Physical → E0 area (Mha)", fontsize=4.35, labelpad=1.2, color=INK)
    ax_fn.grid(axis="x", color=GRID_COL, lw=0.35, ls=":", zorder=0)
    fig.canvas.draw()
    ax_fn.xaxis.set_label_coords(0.8 / 2.60, -0.056 / 0.256)

    # --- External Right-Hand 5-Degree Zonal Physical-Area Profile by Confidence Tier ---
    ax_b_lat.set_facecolor("white")
    gp_pr["lat_bin"] = np.floor(gp_pr["latitude"] / 5.0) * 5.0 + 2.5
    gp_pr["tier"] = np.where(gp_pr[pcol_b] >= 0.90, "hi", np.where(gp_pr[pcol_b] >= 0.10, "mid", "lo"))
    lp_b = gp_pr.groupby(["lat_bin", "tier"])["background_physical_ha"].sum().unstack(fill_value=0.0) / 1e6
    lp_b = lp_b.reindex(all_bins4, fill_value=0.0)

    ax_b_lat.axhspan(20.0, 45.0, facecolor="#0F766E", alpha=0.09, zorder=0.5)
    for glat in (-30, 30, 60):
        ax_b_lat.axhline(glat, color="#E2E8F0", lw=0.38, ls=":", zorder=0.6)
    ax_b_lat.axhline(0.0, color="#94A3B8", ls="--", lw=0.50, zorder=1.0)

    tier_cols = [("hi", "#0F766E"), ("mid", "#D99B26"), ("lo", "#C84B0F")]
    left_lb = np.zeros(len(all_bins4))
    for tk, tc in tier_cols:
        if tk not in lp_b.columns:
            continue
        v_t = lp_b[tk].to_numpy()
        ax_b_lat.barh(all_bins4, v_t, left=left_lb, height=4.15, color=tc, alpha=0.90,
                      edgecolor="white", lw=0.20, zorder=2.2)
        left_lb += v_t

    ax_b_lat.set_ylim(LAT_MIN, LAT_MAX)
    ax_b_lat.set_yticks([])
    ax_b_lat.set_xlim(0.0, 1.92)
    ax_b_lat.set_xticks([0.0, 0.8, 1.6])
    ax_b_lat.set_xticklabels(["0", "0.8", "1.6"], fontsize=4.80, color=INK)
    ax_b_lat.tick_params(axis="x", length=1.8, width=0.45, pad=1.2, color="#64748B")
    ax_b_lat.set_xlabel("Physical (Mha / 5° lat)", fontsize=4.85, labelpad=1.6, color=INK)
    ax_b_lat.spines["top"].set_visible(False)
    ax_b_lat.spines["right"].set_visible(False)
    ax_b_lat.spines["left"].set_color("#64748B")
    ax_b_lat.spines["bottom"].set_color("#64748B")
    ax_b_lat.spines["left"].set_linewidth(0.60)
    ax_b_lat.spines["bottom"].set_linewidth(0.60)
    ax_b_lat.grid(axis="x", color="#E2E8F0", lw=0.38, ls=":", zorder=0.5)

    belt_b_hi = float(
        gp_pr[(gp_pr["latitude"] >= 20) & (gp_pr["latitude"] <= 45) & (gp_pr[pcol_b] >= 0.90)]["background_physical_ha"].sum()
        / gp_pr[gp_pr[pcol_b] >= 0.90]["background_physical_ha"].sum() * 100.0
    )
    ax_b_lat.plot([1.62, 1.68, 1.68, 1.62], [20.0, 20.0, 45.0, 45.0], color="#0F766E", lw=0.75, zorder=5)
    ax_b_lat.annotate(
        f"20°–45°N:\n{fmt_half_up(belt_b_hi, 1)}% of ≥90%",
        xy=(1.68, 20.0), xytext=(1.86, 16.5),
        ha="right", va="top", fontsize=4.50, fontweight="bold", color="#0F766E", linespacing=1.12,
        arrowprops=dict(arrowstyle="-", lw=0.60, color="#0F766E", shrinkA=1.0, shrinkB=0.5),
        path_effects=halo_w, zorder=6,
    )

    # Bold uppercase panel tags (cleanly above 60°N top border)
    for x, y, ch in [(0.008, 0.966, "A"), (0.008, 0.478, "B")]:
        fig.text(x, y, ch, fontsize=10.0, fontweight="bold", color=INK)

    audit_text_overlaps(fig, "Fig4")
    save_fig(fig, "Fig4_Spatial_Geography_and_MC_Confidence_v5", tight=False)


# =============================================================================
# FIGURE 6: Global Biochar Break-Even Map & Carbon-Food-Methane Trilemma
# =============================================================================
def plot_fig6(world=None):
    ne = load_ne50m_layers()
    bio = pd.read_csv(TABLES / "Global_v5_Biochar_Breakeven_Grid.csv")
    cp = pd.read_csv(TABLES / "Global_v5_Carbon_Methane_Policy_Sweep.csv")
    ghg = pd.read_csv(TABLES / "Global_v5_Baseline_GHG_Methane_Audit.csv")

    INK = "#111827"
    SLATE = "#475569"
    GRID_COL = "#E5E7EB"

    def _wq(vals, weights, qs=(0.25, 0.50, 0.75)):
        m = np.isfinite(vals) & np.isfinite(weights) & (weights > 0)
        v, w = np.asarray(vals[m], float), np.asarray(weights[m], float)
        idx = np.argsort(v)
        v, w = v[idx], w[idx]
        cw = np.cumsum(w) - 0.5 * w
        cw /= np.sum(w)
        return np.interp(qs, cw, v)

    # Dynamic hydrologically-usable-area-weighted global & national break-even quantiles
    glob_comp_p25, glob_comp_med, glob_comp_p75 = _wq(bio["competitive_cp_usd_tco2"], bio["usable_ha"])
    _, glob_stand_med, _ = _wq(bio["standalone_cp_usd_tco2"], bio["usable_ha"])

    H_FIG = 128.0 * MM
    fig = plt.figure(figsize=(W_FULL, H_FIG), facecolor="white")

    # =========================================================================
    # ARCHITECTURAL SUBPLOT GRID (True Map Aspect + Exact Row-1 & Row-2 Lock!)
    #   Left outer edge:  x = 0.064 (ax_a, ax_b1, ax_b2)
    #   Right outer edge: x = 0.986 (ax_a_tier, ax_c2)
    #   Row 1 [Y0_TOP = 0.634, Y1_TOP = 0.945] (exact native aspect H_TOP = 0.3107!):
    #     ax_a      [0.064 .. 0.664] 1:50M Biochar Break-Even Map (zero aspect shrink!)
    #     ax_a_tier [0.768 .. 0.986] Flush National Standalone vs Competitive Strip
    #   Row 2 [Y0_BOT = 0.088, Y1_BOT = 0.482] (H_BOT = 0.394):
    #     ax_b1     [0.064 .. 0.462] x [0.290 .. 0.482] Three-Regime Net Mitigation (AWD) + Grain
    #     ax_b2     [0.064 .. 0.462] x [0.088 .. 0.280] Multi-Line Pathway Crossover + Public Spend
    #     ax_c1/c2  [0.618 .. 0.986] x [0.088 .. 0.482] 6-Year GHG Balance Decomposition
    #   Shared Upper Legend Strip above Row 2 -> zero overlaps & zero boxed legends!
    # =========================================================================
    LON_A0, LON_A1, LAT_A0, LAT_A1 = -132.0, 162.0, -48.0, 64.0
    map_aspect = (LON_A1 - LON_A0) / (LAT_A1 - LAT_A0)
    MAP_X0, MAP_W = 0.064, 0.600
    H_TOP = (MAP_W * W_FULL) / (map_aspect * H_FIG)
    Y0_TOP = 0.634

    Y0_BOT, H_BOT = 0.088, 0.394
    GAP_B = 0.010
    H_B_SUB = (H_BOT - GAP_B) / 2.0

    ax_a = fig.add_axes([MAP_X0, Y0_TOP, MAP_W, H_TOP])      # right = 0.664, top = 0.945
    ax_a_tier = fig.add_axes([0.760, Y0_TOP, 0.226, H_TOP])  # right = 0.986, EXACT same [Y0_TOP, Y1_TOP]!

    ax_b1 = fig.add_axes([0.064, Y0_BOT + H_B_SUB + GAP_B, 0.398, H_B_SUB])  # [0.290 .. 0.482]
    ax_b2 = fig.add_axes([0.064, Y0_BOT, 0.398, H_B_SUB], sharex=ax_b1)      # [0.088 .. 0.280]
    ax_c1 = fig.add_axes([0.606, Y0_BOT, 0.220, H_BOT])     # right = 0.826 (Unpriced E0 baselines zoomed!)
    ax_c2 = fig.add_axes([0.848, Y0_BOT, 0.138, H_BOT])     # right = 0.986 (Carbon policies full scale!)

    # --- Panel A (Left): 1:50M Global Biochar Competitive Break-Even Carbon Price Map ---
    clip_g = box(LON_A0, LAT_A0, LON_A1, LAT_A1)
    ax_a.set_facecolor("white")
    if ne["land"] is not None:
        gpd.clip(ne["land"], clip_g).plot(ax=ax_a, facecolor="#EBEEF1", edgecolor="none", zorder=1)
    elif world is not None:
        gpd.clip(world, clip_g).plot(ax=ax_a, facecolor="#EBEEF1", edgecolor="none", zorder=1)
    if ne["lakes"] is not None:
        gpd.clip(ne["lakes"], clip_g).plot(ax=ax_a, facecolor="white", edgecolor="#9AA5B1", linewidth=0.22, zorder=2.2)
    if ne["borders"] is not None:
        gpd.clip(ne["borders"], clip_g).plot(ax=ax_a, color="#B8C2CC", linewidth=0.26, zorder=2.5)
    if ne["coastline"] is not None:
        gpd.clip(ne["coastline"], clip_g).plot(ax=ax_a, color="#7B8794", linewidth=0.35, zorder=2.8)
    ax_a.axhline(0, color="#B0BAC4", ls="--", lw=0.50, zorder=3.0)
    ax_a.set_xlim(LON_A0, LON_A1)
    ax_a.set_ylim(LAT_A0, LAT_A1)
    ax_a.set_aspect("auto")
    ax_a.set_xticks([-120, -60, 0, 60, 120])
    ax_a.set_xticklabels(["120°W", "60°W", "0°", "60°E", "120°E"])
    ax_a.set_yticks([-30, 0, 30, 60])
    ax_a.set_yticklabels(["30°S", "0°", "30°N", "60°N"])
    for sp in ("top", "right", "left", "bottom"):
        ax_a.spines[sp].set_visible(True)
        ax_a.spines[sp].set_color("#334155")
        ax_a.spines[sp].set_linewidth(0.58)
    ax_a.tick_params(axis="both", labelsize=5.8, length=2.1, width=0.52, pad=1.8)

    # Usable-area-weighted grid-level competitive break-even price across all 2,566 eligible grids
    bio_w = bio.copy()
    bio_w["_cw"] = bio_w["competitive_cp_usd_tco2"] * bio_w["usable_ha"]
    g_b = bio_w.groupby(["grid_id", "longitude", "latitude"], as_index=False).agg(
        cw_sum=("_cw", "sum"), ha=("usable_ha", "sum")
    )
    g_b["cp"] = g_b["cw_sum"] / np.maximum(g_b["ha"], 1e-6)
    g_b = g_b.sort_values("ha", ascending=False)

    # High-contrast colorblind-safe diverging ramp (warm terracotta-amber -> sand -> steel-navy, zero gray washout!)
    cmap_cp = mcolors.LinearSegmentedColormap.from_list(
        "oe_cp_v5", ["#8C2D04", "#C84B0F", "#E69F00", "#E9D8A6", "#5FA8D3", "#2B6CB0", "#1E3A8A"]
    )
    norm_cp = mcolors.Normalize(vmin=60, vmax=260)
    sc = ax_a.scatter(
        g_b["longitude"], g_b["latitude"],
        s=np.clip(np.sqrt(g_b["ha"] / 180.0) * 1.95, 1.3, 9.2),
        c=np.clip(g_b["cp"], 60, 260), cmap=cmap_cp, norm=norm_cp,
        alpha=0.90, linewidths=0.14, edgecolor="white", zorder=4,
    )

    # Frameless South Pacific colorbar strictly west of Peru/South America (lon < -84 deg W!)
    cax = ax_a.inset_axes([0.013, 0.072, 0.142, 0.038])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([60, 110, 160, 210, 260])
    cb.set_ticklabels(["60", "110", "160", "210", "260"])
    cb.ax.tick_params(labelsize=4.45, length=1.6, width=0.45, pad=1.0)
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor("#475569")
    cb.ax.axvline(glob_comp_med, color="#0F172A", lw=0.95, ls="--", zorder=6)
    glob_med_s = fmt_half_up(glob_comp_med, 0)
    glob_p25_s = fmt_half_up(glob_comp_p25, 0)
    glob_p75_s = fmt_half_up(glob_comp_p75, 0)
    glob_stand_s = fmt_half_up(glob_stand_med, 0)
    ax_a.text(0.013, 0.124,
              "Durable break-even\n"
              + r"(US\$ $\mathrm{t^{-1}\,CO_2e}$)" + "\n"
              + r"Excl. sodic ($\it{k}$ = 0)" + "\n"
              + f"Med. US${glob_med_s} ({glob_p25_s}–{glob_p75_s})",
              transform=ax_a.transAxes, ha="left", va="bottom", fontsize=4.15, fontweight="bold",
              color=INK, linespacing=1.15, path_effects=[pe.withStroke(linewidth=1.8, foreground="white")], zorder=6)

    # --- Panel A (Right Companion): Top-7 Major Saline/SS Nations + Disclosed High-Wage Ref. Tier ---
    major_countries = [
        ("Egypt",    "Egypt"),
        ("Pakistan", "Pakistan"),
        ("Iraq",     "Iraq"),
        ("Iran",     "Iran"),
        ("India",    "India"),
        ("Mexico",   "Mexico"),
        ("China",    "China"),
    ]
    ref_countries = [
        ("United States of America", "USA"),
        ("Australia",                "Australia"),
    ]

    def _build_tier(clist):
        out_r = []
        for raw_c, disp_c in clist:
            sub_c = bio[bio["country"] == raw_c]
            cp25, cmed, cp75 = _wq(sub_c["competitive_cp_usd_tco2"], sub_c["usable_ha"])
            _, smed, _ = _wq(sub_c["standalone_cp_usd_tco2"], sub_c["usable_ha"])
            u_ha = float(sub_c["usable_ha"].sum())
            if u_ha >= 1e4:
                a_str = f"{u_ha / 1e6:.2f} Mha"
            elif u_ha >= 1e3:
                a_str = f"{u_ha / 1e3:.0f} × 10³ ha"
            else:
                a_str = f"{u_ha:.0f} ha"
            out_r.append((f"{disp_c} ({a_str})", smed, cp25, cmed, cp75, u_ha < 1e4))
        out_r.sort(key=lambda r: r[3], reverse=True)
        return out_r

    rows_ref = _build_tier(ref_countries)
    rows_maj = _build_tier(major_countries)
    rows_t = rows_ref + rows_maj  # bottom 2 = High-wage ref., top 7 = Major saline/SS nations

    y_t = np.arange(len(rows_t))
    ax_a_tier.axvline(glob_stand_med, color="#94A3B8", ls=":", lw=0.75, zorder=1)
    ax_a_tier.axvline(glob_comp_med, color="#0F172A", ls="--", lw=0.85, zorder=1)
    ax_a_tier.axhline(1.5, color="#CBD5E1", ls=":", lw=0.75, zorder=1.2)
    ax_a_tier.axhspan(-0.55, 1.5, facecolor="#F8FAFC", edgecolor="none", zorder=0.2)
    ax_a_tier.grid(axis="x", color=GRID_COL, lw=0.38, ls=":", zorder=0)

    halo_w = [pe.withStroke(linewidth=2.4, foreground="white")]
    for yi, (cname, smed, cp25, cmed, cp75, is_ref) in enumerate(rows_t):
        col_c = cmap_cp(norm_cp(np.clip(cmed, 60, 260)))
        if abs(cmed - smed) > 3.0:
            ax_a_tier.plot([smed, cmed], [yi, yi], color="#94A3B8", lw=1.05, zorder=2.5)
            ax_a_tier.scatter([smed], [yi], s=16, facecolor="white", edgecolor="#475569", lw=0.72, zorder=4.0)
            ax_a_tier.scatter([cmed], [yi], s=24, facecolor=col_c, edgecolor="white", lw=0.45, zorder=5.0)
        else:
            # Coincident standalone == competitive (no profitable alt.): draw visible outer ring + filled center
            ax_a_tier.scatter([smed], [yi], s=36, facecolor="white", edgecolor="#475569", lw=0.75, zorder=4.0)
            ax_a_tier.scatter([cmed], [yi], s=15, facecolor=col_c, edgecolor="none", zorder=5.0)
        ax_a_tier.plot([cp25, cp75], [yi, yi], color=col_c, lw=2.2, alpha=0.45, solid_capstyle="round", zorder=3.0)
        x_lbl = max(cp75, cmed) + 12.0
        if cmed < glob_comp_med and x_lbl < glob_comp_med + 8.0:
            x_lbl = glob_comp_med + 9.0
        ax_a_tier.text(x_lbl, yi, f"US${fmt_half_up(cmed, 0)}", va="center", ha="left",
                       fontsize=4.95 if not is_ref else 4.75, fontweight="bold" if not is_ref else "normal",
                       color=SLATE if is_ref else INK, path_effects=halo_w, zorder=6)

    ax_a_tier.text(10.0, 1.34, "High-wage ref. (<0.01 Mha;\nno profitable alt.)",
                   ha="left", va="top", fontsize=3.85, style="italic", color=SLATE, linespacing=1.08,
                   bbox=dict(boxstyle="square,pad=0.08", facecolor="#F8FAFC", edgecolor="none", alpha=0.92), zorder=5)

    ax_a_tier.set_yticks(y_t)
    ax_a_tier.set_yticklabels([r[0] for r in rows_t], fontsize=4.85, color=INK)
    for idx_yt, tlbl in enumerate(ax_a_tier.get_yticklabels()):
        if idx_yt < 2:
            tlbl.set_color(SLATE)
            tlbl.set_style("italic")
    ax_a_tier.tick_params(axis="y", length=0, pad=2.0)
    ax_a_tier.set_ylim(-0.55, len(rows_t) - 0.35)
    ax_a_tier.set_xlim(0, 478)
    ax_a_tier.set_xticks([0, 100, 200, 300, 400])
    ax_a_tier.set_xticklabels(["0", "100", "200", "300", "400"], fontsize=5.45)
    ax_a_tier.set_xlabel(r"Break-even (US\$ $\mathrm{t^{-1}\,CO_2e}$)", fontsize=6.0, labelpad=2.2)
    ax_a_tier.spines["left"].set_linewidth(0.55)
    ax_a_tier.spines["bottom"].set_linewidth(0.55)
    ax_a_tier.tick_params(axis="x", length=2.0, width=0.52, pad=1.8)

    leg_t = [
        mlines.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#475569",
                      markeredgewidth=0.75, markersize=3.8, label=f"Standalone (US${glob_stand_s})"),
        mlines.Line2D([0], [0], marker="o", color="none", markerfacecolor="#C84B0F",
                      markeredgecolor="white", markeredgewidth=0.45, markersize=4.4, label=f"Competitive (US${glob_med_s})"),
        mlines.Line2D([0], [0], color="#64748B", lw=2.0, alpha=0.45, label="National IQR"),
    ]
    ax_a_tier.legend(handles=leg_t, loc="upper right", bbox_to_anchor=(1.01, 0.99),
                     frameon=False, fontsize=4.65, handlelength=1.05, handletextpad=0.30, labelspacing=0.36)

    # --- Panel B: Revision A Pure-White Three-Regime Trilemma + Multi-Line Crossover & Public Spend ($0-$250/t CO2e) ---
    awd_b = cp[cp["policy_regime"] == "Permanence_Segmented_AWD"].sort_values("carbon_price_usd_tco2e")
    awd_lo = cp[cp["policy_regime"] == "Permanence_Segmented_AWD_low15"].sort_values("carbon_price_usd_tco2e")
    awd_hi = cp[cp["policy_regime"] == "Permanence_Segmented_AWD_high25"].sort_values("carbon_price_usd_tco2e")
    x_p = awd_b["carbon_price_usd_tco2e"].to_numpy()

    ax_b2r = ax_b2.twinx()
    ax_b2.set_zorder(ax_b2r.get_zorder() + 1)
    ax_b2.patch.set_visible(False)
    ax_b2r.set_facecolor("white")
    ax_b1.set_facecolor("white")

    for ax_bg in (ax_b1, ax_b2r):
        ax_bg.axvspan(75, 175, facecolor="#F1F5F9", alpha=0.70, edgecolor="none", zorder=0.1)
        ax_bg.axvline(75, color="#CBD5E1", ls=":", lw=0.75, zorder=1.0)
        ax_bg.axvline(175, color="#CBD5E1", ls=":", lw=0.75, zorder=1.0)

    for ax_sub in (ax_b1, ax_b2):
        ax_sub.axvline(glob_comp_med, color="#64748B", ls="--", lw=0.80, zorder=1.8)

    # Upper tier (ax_b1): Net mitigation (AWD) in charcoal + slate CDR uncertainty band vs 6-year grain gain (navy, right)
    ax_b1.axhline(0, color="#94A3B8", ls=":", lw=0.65, zorder=1.0)
    f_band = ax_b1.fill_between(x_p, awd_lo["net_ghg_perm_6yr_MtCO2e"], awd_hi["net_ghg_perm_6yr_MtCO2e"],
                                color="#64748B", alpha=0.17, zorder=2.0,
                                label=r"CDR 1.5–2.5 t $\mathrm{CO_2e\,t^{-1}}$")
    l1, = ax_b1.plot(x_p, awd_b["net_ghg_perm_6yr_MtCO2e"], color=INK, lw=1.65,
                     marker="o", ms=2.8, markeredgecolor="white", markeredgewidth=0.35, zorder=4.0,
                     label="Permanence-wt. net (AWD)")
    ax_b1.set_ylabel(r"Net mitigation (Mt $\mathrm{CO_2e}$)", fontsize=6.05, color=INK, labelpad=2.5)
    ax_b1.set_ylim(-5.0, 67.0)
    ax_b1.set_yticks([0, 20, 40, 60])
    ax_b1.set_yticklabels(["0", "20", "40", "60"], fontsize=5.8)
    ax_b1.tick_params(axis="x", labelbottom=False, length=0)
    ax_b1.tick_params(axis="y", colors=INK, labelsize=5.8, length=2.0, width=0.52)
    ax_b1.spines["left"].set_color(INK)
    ax_b1.grid(axis="y", color=GRID_COL, lw=0.38, ls=":", zorder=0.5)

    ax_b1r = ax_b1.twinx()
    ax_b1r.spines["top"].set_visible(False)
    ax_b1r.spines["left"].set_visible(False)
    ax_b1r.spines["right"].set_visible(True)
    ax_b1r.spines["right"].set_color("#1E3A8A")
    ax_b1r.spines["right"].set_linewidth(0.62)
    l3, = ax_b1r.plot(x_p, awd_b["grain_6yr_Mt"], color="#1E3A8A", lw=1.45, marker="^", ms=3.0,
                      markeredgecolor="white", markeredgewidth=0.30, zorder=5.0,
                      label="6-year grain (right)")
    ax_b1r.set_ylabel("6-year grain\ngain (Mt)", fontsize=5.8, color="#1E3A8A", labelpad=2.5, linespacing=1.05)
    ax_b1r.set_yticks([16, 18, 20])
    ax_b1r.tick_params(axis="y", colors="#1E3A8A", labelsize=5.8, length=2.0, width=0.52)
    ax_b1r.set_ylim(15.2, 20.5)

    g0 = float(awd_b.iloc[0]["grain_6yr_Mt"])
    g200 = float(awd_b.loc[awd_b["carbon_price_usd_tco2e"] == 200, "grain_6yr_Mt"].iloc[0])
    g250 = float(awd_b.iloc[-1]["grain_6yr_Mt"])
    pct_200 = (g200 - g0) / g0 * 100.0
    pct_250 = (g250 - g0) / g0 * 100.0
    ax_b1r.text(252, 15.42, rf"−{abs(pct_200):.1f}% at US\$200 (−{abs(pct_250):.1f}% at US\$250)",
                ha="right", va="bottom", fontsize=4.60, fontweight="bold", color="#1E3A8A",
                path_effects=[pe.withStroke(linewidth=2.0, foreground="white")], zorder=6.0)

    # Overlay Mandatory CF Full-GHG Feebate (US$50) directly on Panel B upper tier!
    r_fb50_b = cp[(cp["policy_regime"] == "Carbon_Tax_Feebate_FullGHG_CF") & (cp["carbon_price_usd_tco2e"] == 50)].iloc[0]
    fb_mit = float(r_fb50_b["net_ghg_perm_6yr_MtCO2e"])
    fb_inc_cost = float(r_fb50_b["usd_per_tCO2e_perm_inc_mcf115"])
    fb_ind_npv = float(r_fb50_b["rice_npv_delta_pct_IND"])
    l_fb = ax_b1.scatter([50.0], [fb_mit], marker="*", s=54, color=SOIL_PAL["saline_sodic"],
                         edgecolor="white", lw=0.45, zorder=6.0, label="Feebate US$50 (CF)")
    ax_b1.annotate(
        rf"Feebate US\$50: +{fb_mit:.1f} Mt" + "\n" + rf"(US\${fb_inc_cost:.0f} $\mathbf{{t^{{-1}}}}$ · IND rice +{fb_ind_npv:.0f}%)",
        xy=(50.0, fb_mit + 1.5), xytext=(39.0, 32.5),
        ha="center", va="center", fontsize=3.85, fontweight="bold", color=SOIL_PAL["saline_sodic"], linespacing=1.10,
        arrowprops=dict(arrowstyle="-|>,head_length=0.20,head_width=0.10", color=SOIL_PAL["saline_sodic"], lw=0.55, shrinkA=1.0, shrinkB=2.5),
        path_effects=[pe.withStroke(linewidth=1.8, foreground="white")], zorder=6.2,
    )

    awd_water_net = float(ghg.loc[
        (ghg["rice_regime"] == "AWD_long") & (ghg["gypsum_source"] == "FGD_gypsum"),
        "standalone_awd_water_net_Mt",
    ].iloc[0])
    ax_b1.text(35.0, 64.8, "Win–win", ha="center", va="top",
               fontsize=4.55, fontweight="bold", color="#334155")
    ax_b1.text(125.0, 64.8, "Carbon–food trade-off", ha="center", va="top",
               fontsize=4.55, fontweight="bold", color="#334155")
    ax_b1.text(214.0, 64.8, "Saturation", ha="center", va="top",
               fontsize=4.55, fontweight="bold", color="#334155")
    ax_b1.text(214.0, 18.5, f"Excl. +{fmt_half_up(awd_water_net, 1)} Mt " + r"$\mathrm{CO_2e}$" + "\n(standalone CF → AWD)",
               ha="center", va="center", fontsize=3.80, color=SLATE, linespacing=1.08,
               path_effects=[pe.withStroke(linewidth=1.8, foreground="white")], zorder=6.0)

    # Shared frameless upper legend strip directly above ax_b1 (ZERO boxed legend inside data!)
    fig.legend(
        handles=[l1, f_band, l3, l_fb],
        loc="lower left", bbox_to_anchor=(0.060, 0.486),
        ncol=2, frameon=False, fontsize=4.60,
        columnspacing=1.05, handlelength=1.20, handletextpad=0.28, labelspacing=0.34,
    )

    # Lower tier (ax_b2 + ax_b2r): Multi-line pathway crossover + pale-grey background Public spend bars
    spend_b = awd_b["public_spend_mcf115_BUSD"].to_numpy()
    inc_cost_250 = float(awd_b["usd_per_tCO2e_perm_inc_mcf115"].iloc[-1])
    spend_250 = float(spend_b[-1])

    ax_b2r.bar(x_p, spend_b, width=11.5, facecolor="#CBD5E1", alpha=0.58,
               edgecolor="#94A3B8", linewidth=0.42, zorder=1.2)
    ax_b2r.spines["top"].set_visible(False)
    ax_b2r.spines["left"].set_visible(False)
    ax_b2r.spines["bottom"].set_visible(False)
    ax_b2r.spines["right"].set_visible(True)
    ax_b2r.spines["right"].set_color("#64748B")
    ax_b2r.spines["right"].set_linewidth(0.60)
    ax_b2r.set_ylim(0.0, 17.5)
    ax_b2r.set_yticks([0, 5, 10, 15])
    ax_b2r.tick_params(axis="y", colors="#64748B", labelsize=5.8, length=2.0, width=0.52)
    ax_b2r.set_ylabel("Public spend (US\\$B)\n[MCF = 1.15]", fontsize=5.55, color="#64748B", labelpad=2.5, linespacing=1.05)

    y_bio = awd_b["area_biochar_Mha"].to_numpy()
    y_gm  = awd_b["area_gypsum_manure_Mha"].to_numpy()
    y_gyp = awd_b["area_gypsum_Mha"].to_numpy()
    y_org = (awd_b["area_manure_Mha"] + awd_b["area_straw_Mha"]).to_numpy()

    ax_b2.plot(x_p, y_bio, color=PAL["biochar"], lw=1.75, marker="o", ms=2.8,
               mec="white", mew=0.35, zorder=5.2)
    ax_b2.plot(x_p, y_gm, color=PAL["gypsum_manure"], lw=1.55, marker="s", ms=2.6,
               mec="white", mew=0.35, zorder=5.0)
    ax_b2.plot(x_p, y_gyp, color=PAL["gypsum"], lw=1.45, marker="D", ms=2.5,
               mec="white", mew=0.35, zorder=4.8)
    ax_b2.plot(x_p, y_org, color="#9D5C82", lw=1.05, marker="o", ms=2.0,
               mec="white", mew=0.30, alpha=0.90, zorder=4.4)

    halo_b2 = [pe.withStroke(linewidth=1.9, foreground="white")]
    ax_b2.text(glob_comp_med + 4.5, 2.44, f"Durable break-even\nUS${glob_med_s} (Panel A)",
               ha="left", va="top", fontsize=4.20, fontweight="bold", color="#334155",
               linespacing=1.10, path_effects=halo_b2, zorder=6.0)
    ax_b2.text(212, 2.19, f"Biochar ({float(y_bio[-1]):.2f} Mha)", ha="center", va="bottom",
               fontsize=4.65, fontweight="bold", color=PAL["biochar"], path_effects=halo_b2, zorder=6.0)
    ax_b2.text(3.0, 1.36, "Gypsum + manure", ha="left", va="bottom",
               fontsize=4.45, fontweight="bold", color=PAL["gypsum_manure"], path_effects=halo_b2, zorder=6.0)
    ax_b2.text(3.0, 0.94, "Gypsum", ha="left", va="bottom",
               fontsize=4.40, fontweight="bold", color=PAL["gypsum"], path_effects=halo_b2, zorder=6.0)
    ax_b2.text(3.0, 0.34, "Manure / straw", ha="left", va="bottom",
               fontsize=4.15, color="#7E4268", path_effects=halo_b2, zorder=6.0)
    ax_b2.text(242, 1.04, rf"US\${spend_250:.1f}B" + "\n" + rf"(US\${inc_cost_250:.0f} $\mathbf{{t^{{-1}}\,CO_2e}}$ inc.)",
               ha="right", va="center", fontsize=4.10, fontweight="bold", color="#475569",
               linespacing=1.10, path_effects=halo_b2, zorder=6.0)

    ax_b2.set_xlim(-6, 260)
    ax_b2.set_ylim(0.0, 2.55)
    ax_b2.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_b2.set_yticklabels(["0", "0.5", "1.0", "1.5", "2.0"], fontsize=5.8)
    ax_b2.set_xticks([0, 50, 100, 150, 200, 250])
    ax_b2.set_xlabel(r"Carbon price (US\$ $\mathrm{t^{-1}\,CO_2e}$)", fontsize=6.5, labelpad=2.8)
    ax_b2.set_ylabel("Viable area (Mha)", fontsize=6.15, color=INK, labelpad=2.5)
    ax_b2.tick_params(axis="both", labelsize=5.8, length=2.0, width=0.52)
    ax_b2.grid(axis="y", color=GRID_COL, lw=0.38, ls=":", zorder=0.5)

    hd_sp = mpatches.Patch(facecolor="#CBD5E1", alpha=0.68, edgecolor="#94A3B8", lw=0.45, label="Public spend (right)")
    ax_b2.legend(handles=[hd_sp], loc="upper left", bbox_to_anchor=(0.01, 0.99),
                 frameon=False, fontsize=4.35, handlelength=0.95, handletextpad=0.30, borderpad=0.0)

    # --- Panel C: Dual-Scale 8-Bar Net GHG Decomposition (Zoomed E0 Baselines + Full-Scale Carbon Policies) ---
    def _get_cp_row(reg, pc):
        return cp[(cp["policy_regime"] == reg) & (cp["carbon_price_usd_tco2e"] == pc)].iloc[0]

    g_cf_s  = ghg[(ghg["rice_regime"] == "CF_short") & (ghg["gypsum_source"] == "FGD_gypsum")].iloc[0]
    g_cf_m  = ghg[(ghg["rice_regime"] == "CF_short") & (ghg["gypsum_source"] == "Mined_gypsum")].iloc[0]
    g_cf_l  = ghg[(ghg["rice_regime"] == "CF_long")  & (ghg["gypsum_source"] == "FGD_gypsum")].iloc[0]
    g_awd_f = ghg[(ghg["rice_regime"] == "AWD_long") & (ghg["gypsum_source"] == "FGD_gypsum")].iloc[0]
    g_awd_m = ghg[(ghg["rice_regime"] == "AWD_long") & (ghg["gypsum_source"] == "Mined_gypsum")].iloc[0]
    r_fb50 = _get_cp_row("Carbon_Tax_Feebate_FullGHG_CF", 50)
    r_awd100 = _get_cp_row("Permanence_Segmented_AWD", 100)
    r_awd150 = _get_cp_row("Permanence_Segmented_AWD", 150)

    def _ghg_tuple(lbl, row):
        return (
            lbl, float(row["durable_cdr_Mt"]), float(row["soc_accrual_Mt"]),
            float(row["paddy_ch4_mitig_Mt"]), float(row["n2o_upstream_Mt"]), float(row["gypsum_lca_Mt"]),
            float(row["net_ghg_balance_6yr_MtCO2e"]), float(row["net_ghg_perm_6yr_MtCO2e"]),
        )

    def _cp_tuple(lbl, row):
        dur = float(row["durable_biochar_cdr_MtCO2e"])
        soc = float(row["soc_accrual_MtCO2e"])
        ch4 = float(row["paddy_ch4_mitig_MtCO2e"])
        n2o = float(row["n2o_upstream_MtCO2e"])
        net_raw = float(row["net_ghg_6yr_MtCO2e"])
        net_perm = float(row["net_ghg_perm_6yr_MtCO2e"])
        lca = net_raw - (dur + soc + ch4 + n2o)
        return (lbl, dur, soc, ch4, n2o, lca, net_raw, net_perm)

    bars_c1 = [
        _ghg_tuple("CF short\n(FGD)",   g_cf_s),
        _ghg_tuple("CF short\n(Mined)", g_cf_m),
        _ghg_tuple("CF long\n(FGD)",    g_cf_l),
        _ghg_tuple("AWD\n(FGD)",        g_awd_f),
        _ghg_tuple("AWD\n(Mined)",      g_awd_m),
    ]
    bars_c2 = [
        _cp_tuple("Feebate\nUS$50", r_fb50),
        _cp_tuple("AWD\nUS$100",    r_awd100),
        _cp_tuple("AWD\nUS$150",    r_awd150),
    ]

    C_DUR = PAL["biochar"]           # #C84B0F Burnt Vermilion
    C_SOC = PAL["compost"]           # #009E73 Emerald (0.25x permanent fraction)
    C_SOC_REV = "#A7E3CE"            # Pale Emerald w/ white hatch (0.75x reversible fraction)
    C_CH4 = SOIL_PAL["saline_sodic"] # #8B3A62 Plum
    C_N2O = PAL["straw"]             # #E69F00 Warm Amber
    C_LCA = "#64748B"                # Neutral Slate

    def _draw_ghg_stack(ax_sub, bar_list, ndec, pad_pos, pad_neg, bar_w=0.58):
        ax_sub.axhline(0, color=INK, lw=0.72, zorder=2.5)
        for i, (lbl, dur, soc, ch4, n2o, lca, net_raw, net_perm) in enumerate(bar_list):
            soc_perm = 0.25 * soc
            soc_rev = 0.75 * soc
            pos_b, neg_b = 0.0, 0.0
            for val, col in [(dur, C_DUR), (soc_perm, C_SOC), (ch4, C_CH4), (n2o, C_N2O), (lca, C_LCA)]:
                if val >= 0:
                    ax_sub.bar(i, val, bottom=pos_b, width=bar_w, color=col, edgecolor="white", lw=0.38, zorder=3)
                    pos_b += val
                else:
                    ax_sub.bar(i, val, bottom=neg_b, width=bar_w, color=col, edgecolor="white", lw=0.38, zorder=3)
                    neg_b += val
            if soc_rev > 0:
                ax_sub.bar(i, soc_rev, bottom=pos_b, width=bar_w, color=C_SOC_REV, hatch="////",
                           edgecolor="white", lw=0.38, zorder=3)
                pos_b += soc_rev
            ax_sub.scatter([i], [net_raw], facecolor="white", edgecolor=INK, marker="s", s=14, lw=0.72, zorder=5)
            ax_sub.scatter([i], [net_perm], color=INK, marker="D", s=19, edgecolor="white", lw=0.45, zorder=5.4)
            y_t = pos_b + pad_pos if net_perm >= 0 else neg_b - pad_neg
            va_t = "bottom" if net_perm >= 0 else "top"
            s_abs = fmt_half_up(abs(net_perm), ndec)
            txt_n = f"+{s_abs}" if net_perm >= 0 else f"\u2212{s_abs}"
            ax_sub.text(i, y_t, txt_n, ha="center", va=va_t, fontsize=4.45 if ndec == 2 else 4.70,
                        fontweight="bold", color="#C84B0F" if net_perm < 0 else INK)

    # Left zoomed sub-axis: Unpriced E0 baselines (-4.2 to +7.6 Mt CO2e)
    _draw_ghg_stack(ax_c1, bars_c1, ndec=2, pad_pos=0.22, pad_neg=0.22, bar_w=0.58)
    ax_c1.text(2.0, 7.30, "Unpriced E0 (US$0; zoomed)", ha="center", va="top",
               fontsize=4.45, color=SLATE, fontweight="bold")
    ax_c1.set_xticks(np.arange(len(bars_c1)))
    ax_c1.set_xticklabels([b[0] for b in bars_c1], fontsize=4.55, linespacing=1.02)
    ax_c1.set_xlim(-0.55, len(bars_c1) - 0.45)
    ax_c1.set_ylim(-4.2, 7.6)
    ax_c1.set_yticks([-4, -2, 0, 2, 4, 6])
    ax_c1.set_yticklabels(["\u22124", "\u22122", "0", "2", "4", "6"], fontsize=5.5)
    ax_c1.set_ylabel(r"Net GHG mitigation (Mt $\mathrm{CO_2e}$; + = sink)", fontsize=5.95, labelpad=2.2)
    ax_c1.tick_params(axis="both", length=2.0, width=0.52)
    ax_c1.grid(axis="y", color=GRID_COL, lw=0.38, ls=":", zorder=0)

    # Right full-scale sub-axis: Priced carbon policies (-5.0 to +48.5 Mt CO2e)
    _draw_ghg_stack(ax_c2, bars_c2, ndec=1, pad_pos=1.25, pad_neg=1.25, bar_w=0.56)
    ax_c2.axvline(0.5, color="#CBD5E1", ls="--", lw=0.65, zorder=1.5)
    ax_c2.text(1.0, 47.2, "Carbon policies", ha="center", va="top",
               fontsize=4.45, color=SLATE, fontweight="bold")
    ax_c2.set_xticks(np.arange(len(bars_c2)))
    ax_c2.set_xticklabels([b[0] for b in bars_c2], fontsize=4.55, linespacing=1.02)
    ax_c2.set_xlim(-0.55, len(bars_c2) - 0.45)
    ax_c2.set_ylim(-5.0, 48.5)
    ax_c2.set_yticks([0, 10, 20, 30, 40])
    ax_c2.set_yticklabels(["0", "10", "20", "30", "40"], fontsize=5.35)
    ax_c2.tick_params(axis="both", length=1.8, width=0.50, pad=1.6)
    ax_c2.grid(axis="y", color=GRID_COL, lw=0.38, ls=":", zorder=0)

    leg_c = [
        mpatches.Patch(facecolor=C_DUR, edgecolor="white", lw=0.35, label="Biochar CDR"),
        mpatches.Patch(facecolor=C_SOC, edgecolor="white", lw=0.35, label="SOC (0.25× perm.)"),
        mpatches.Patch(facecolor=C_SOC_REV, hatch="////", edgecolor="white", lw=0.35, label="SOC (0.75× rev.)"),
        mpatches.Patch(facecolor=C_CH4, edgecolor="white", lw=0.35, label=r"Paddy $\mathrm{CH_4}$"),
        mpatches.Patch(facecolor=C_N2O, edgecolor="white", lw=0.35, label=r"$\mathrm{N_2O}$ / N LCA"),
        mpatches.Patch(facecolor=C_LCA, edgecolor="white", lw=0.35, label="Gypsum LCA"),
        mlines.Line2D([0], [0], marker="D", color="none", markerfacecolor=INK, markeredgecolor="white",
                      markeredgewidth=0.45, markersize=3.6, label="Perm.-wt. net"),
        mlines.Line2D([0], [0], marker="s", color="none", markerfacecolor="white", markeredgecolor=INK,
                      markeredgewidth=0.70, markersize=3.4, label="Raw net"),
    ]
    fig.legend(
        handles=leg_c,
        loc="lower left", bbox_to_anchor=(0.574, 0.486),
        ncol=4, frameon=False, fontsize=4.22,
        columnspacing=0.56, handlelength=0.80, handletextpad=0.20, labelspacing=0.38,
    )

    # Shared x-axis label centered cleanly under Panel C (ax_c1 + ax_c2) on EXACT same baseline as ax_b2!
    fig.text(0.796, Y0_BOT - 0.056, "Water–carbon policy regime", ha="center", va="top", fontsize=6.5, color=INK)

    # Lock Row-2 x-axis labels & Panel B left/right y-axis labels cleanly!
    fig.canvas.draw()
    ax_b1.yaxis.set_label_coords(-0.104, 0.5)
    ax_b2.yaxis.set_label_coords(-0.104, 0.5)
    ax_b1r.yaxis.set_label_coords(1.124, 0.5)
    ax_b2r.yaxis.set_label_coords(1.124, 0.5)
    ax_b2.xaxis.set_label_coords(0.5, -0.056 / ax_b2.get_position().height)

    # Bold uppercase panel tags
    for x, y, ch in [(0.010, 0.960, "A"), (0.010, 0.538, "B"), (0.556, 0.538, "C")]:
        fig.text(x, y, ch, fontsize=9.8, fontweight="bold", color=INK)

    audit_text_overlaps(fig, "Fig6")
    save_fig(fig, "Fig6_Carbon_Methane_Trilemma_and_Policy_v5", tight=False)


def main():
    parser = argparse.ArgumentParser(description="Render Global-v5 Main Figures 1-6.")
    parser.add_argument("--figs", nargs="*", type=int, default=[1, 2, 3, 4, 5, 6],
                        help="Figure numbers to render (default: 1 2 3 4 5 6).")
    args = parser.parse_args()
    figs = set(args.figs)
    world = load_world() if (1 in figs or 4 in figs or 6 in figs) else None
    if 1 in figs:
        plot_fig1(world)
    if 2 in figs:
        plot_fig2()
    if 3 in figs:
        plot_fig3()
    if 4 in figs:
        plot_fig4(world)
    if 5 in figs:
        plot_fig5()
    if 6 in figs:
        plot_fig6(world)


if __name__ == "__main__":
    main()

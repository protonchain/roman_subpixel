#!/usr/bin/env python3
"""
Roman WFI Subpixel Dither Tiger Team — Analysis & PRD Candidate Generator
Generates review figures (phase space + actual positions + SURs)
and candidate PRD dither tables.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
from itertools import permutations, combinations

OUT_DIR = Path("subpixel_review_outputs")
OUT_DIR.mkdir(exist_ok=True)

# -------------------------------------------------------------------------
# 1. TONY SOHN'S 18-DETECTOR F146 SIAF PIXEL SCALES (arcsec / pixel)
#    Measured at the center reference point of each WFI detector
# -------------------------------------------------------------------------
DET_DATA = [
    ("WFI01", 0.11024297, 0.10814447, 0.10918778),
    ("WFI02", 0.10943038, 0.10578277, 0.10758952),
    ("WFI03", 0.10851386, 0.10315828, 0.10580002),
    ("WFI04", 0.10980824, 0.10832038, 0.10905438),
    ("WFI05", 0.10904123, 0.10607257, 0.10753370),
    ("WFI06", 0.10817068, 0.10356678, 0.10582474),
    ("WFI07", 0.10895013, 0.10874624, 0.10883332),
    ("WFI08", 0.10828932, 0.10679792, 0.10751226),
    ("WFI09", 0.10751961, 0.10452754, 0.10596851),
    ("WFI10", 0.11023835, 0.10814360, 0.10918499),
    ("WFI11", 0.10942548, 0.10579270, 0.10759207),
    ("WFI12", 0.10850607, 0.10317358, 0.10580368),
    ("WFI13", 0.10978544, 0.10832729, 0.10904636),
    ("WFI14", 0.10903307, 0.10608842, 0.10753748),
    ("WFI15", 0.10815125, 0.10358514, 0.10582358),
    ("WFI16", 0.10892485, 0.10877672, 0.10883582),
    ("WFI17", 0.10827544, 0.10680934, 0.10751081),
    ("WFI18", 0.10748332, 0.10458703, 0.10597954),
]
df_det = pd.DataFrame(DET_DATA, columns=["det", "x_scale", "y_scale", "global_scale"])

MEAN_SX = df_det["x_scale"].mean()       # 0.108877 "/pix
MEAN_SY = df_det["y_scale"].mean()       # 0.106133 "/pix
MEAN_SG = df_det["global_scale"].mean()  # 0.107479 "/pix

# -------------------------------------------------------------------------
# 2. LEGACY PRD TABLE (WfiImagingSubpixel.txt, arcsec)
# -------------------------------------------------------------------------
LEGACY_ARCSEC = {
    2: [(0.0000, 0.0000), (0.0275, 0.0825)],
    3: [(0.0000, 0.0000), (0.0367, 0.0733), (0.0550, 0.0367)],
    4: [(0.0000, 0.0000), (-0.0825, -0.0275), (-0.0275, 0.0550), (0.0550, 0.0825)],
    5: [(0.0000, 0.0000), (0.0440, 0.0880), (0.0770, 0.0440),
        (0.0330, -0.0440), (-0.0440, -0.0880)],
    6: [(0.0000, 0.0000), (0.0187, 0.0902), (0.0902, 0.0187),
        (0.0363, -0.0638), (-0.0550, -0.0814), (-0.0363, 0.0091)],
    7: [(0.0000, 0.0000), (0.0616, 0.0693), (0.1012, -0.0154), (0.0385, -0.0858),
        (-0.0308, -0.0616), (-0.0770, 0.0077), (-0.0385, 0.0858)],
    8: [(0.0000, 0.0000), (0.0132, -0.0682), (-0.0682, -0.0946), (-0.0682, -0.0132),
        (-0.0946, 0.0682), (0.0000, 0.0814), (0.0814, 0.0814), (0.0814, 0.0000)],
    9: [(0.0000, 0.0000), (-0.0539, 0.0726), (0.0187, 0.0902), (0.0902, 0.0902),
        (0.0902, 0.0187), (0.0726, -0.0539), (0.0000, -0.0726),
        (-0.0902, -0.0902), (-0.0726, 0.0000)],
}

# -------------------------------------------------------------------------
# 3. TARGET FRACTIONAL PHASES & SIGN-MATCHED SUR INTEGER OFFSETS
# -------------------------------------------------------------------------
TARGET_PHASES_SYMM = {
    2: [(0.0, 0.0), (0.5, 0.5)],
    3: [(0.0, 0.0), (1/3, 2/3), (2/3, 1/3)],
    4: [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)],  # Symmetric 2x2
    5: [(0.0, 0.0), (0.2, 0.4), (0.4, 0.8), (0.6, 0.2), (0.8, 0.6)],
    6: [(0.0, 0.0), (3/6, 1/6), (5/6, 2/6), (1/6, 3/6), (4/6, 4/6), (2/6, 5/6)],
    7: [(k/7, (2*k % 7)/7) for k in range(7)],
    8: [(k/8, (3*k % 8)/8) for k in range(8)],
    9: [(i/3, j/3) for j in range(3) for i in range(3)],   # Symmetric 3x3
}

STAGGERED_ALTS = {
    "SUB4_staggered_2D": [(0.0, 0.0), (0.50, 0.134), (0.134, 0.50), (0.634, 0.634)],
    "SUB4_staggered_1D": [(0.0, 0.0), (0.25, 0.50), (0.50, 0.75), (0.75, 0.25)],
    "SUB9_staggered":    [(k/9, (4*k % 9)/9) for k in range(9)],
}

# Sign-matched +-1 pixel integer steps for SUR2-SUR9:
# Each exposure lands in a unique physical pixel inside a 3x3 footprint AND
# pushes outward from (0,0) with >= 1.21 px clearance (no sign cancellation).
SUR_INT_OFFSETS = {
    2: [(0, 0), (1, 1)],
    3: [(0, 0), (1, -1), (-1, 1)],
    4: [(0, 0), (1, 0), (0, 1), (1, 1)],
    5: [(0, 0), (0, 1), (1, 0), (-1, 0), (0, -1)],
    6: [(0, 0), (1, 0), (0, 1), (1, 1), (-1, -1), (0, -1)],
    7: [(0, 0), (0, 1), (1, -1), (1, 0), (-1, 0), (-1, 1), (0, -1)],
    8: [(0, 0), (0, 1), (1, -1), (1, 0), (1, 1), (-1, 0), (-1, 1), (0, -1)],
    9: [(0, 0), (1, 0), (-1, 0), (0, 1), (1, 1), (-1, 1), (0, -1), (1, -1), (-1, -1)],
}

# -------------------------------------------------------------------------
# 4. CORE HELPER FUNCTIONS
# -------------------------------------------------------------------------
def center_phases(phases):
    """Map [0, 1) fractional phases to (-0.5, +0.5] to minimize throw & scale drift."""
    arr = np.asarray(phases, dtype=float)
    return np.where(arr > 0.5, arr - 1.0, arr)

def phases_to_arcsec(pix_offsets, sx=MEAN_SX, sy=MEAN_SY):
    arr = np.asarray(pix_offsets, dtype=float)
    return np.column_stack([arr[:, 0] * sx, arr[:, 1] * sy])

def torus_dist(p1, p2):
    """Euclidean distance on the [0, 1)^2 unit torus."""
    dx = np.abs(p1[..., 0] - p2[..., 0])
    dy = np.abs(p1[..., 1] - p2[..., 1])
    dx = np.minimum(dx, 1.0 - dx)
    dy = np.minimum(dy, 1.0 - dy)
    return np.hypot(dx, dy)

def covering_radius(phases, grid_n=100):
    """Max distance from any point in [0, 1)^2 to nearest dither phase (smaller = better)."""
    pts = np.asarray(phases, dtype=float) % 1.0
    g = np.linspace(0, 1, grid_n, endpoint=False)
    gx, gy = np.meshgrid(g, g)
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    d = torus_dist(grid[:, None, :], pts[None, :, :])
    return float(d.min(axis=1).max())

def min_pair_dist(phases):
    pts = np.asarray(phases, dtype=float) % 1.0
    n = len(pts)
    d = torus_dist(pts[:, None, :], pts[None, :, :])
    d[np.eye(n, dtype=bool)] = np.inf
    return float(d.min())

def evaluate_across_detectors(arcsec_offsets, target_phases):
    """Return achieved [0,1)^2 phases (18, N, 2) and torus phase errors (18, N)."""
    arc = np.asarray(arcsec_offsets, dtype=float)
    tgt = np.asarray(target_phases, dtype=float) % 1.0
    sx = df_det["x_scale"].to_numpy()[:, None]
    sy = df_det["y_scale"].to_numpy()[:, None]
    px = (arc[None, :, 0] / sx) % 1.0
    py = (arc[None, :, 1] / sy) % 1.0
    achieved = np.stack([px, py], axis=-1)
    errs = torus_dist(achieved, tgt[None, :, :])
    return achieved, errs

def apply_2x4_layout(fig):
    """Consistent spacing for 2x4 equal-aspect grids so row-2 titles never clip row-1 x-axes."""
    fig.subplots_adjust(top=0.89, bottom=0.08, left=0.06, right=0.985, hspace=0.28, wspace=0.09)

def shortest_path_order(pts):
    """Return index order starting at 0 that minimizes total slew distance
    (breaking exact ties in favor of a clockwise spiral around the origin)."""
    p = np.asarray(pts, dtype=float)
    n = len(p)
    if n <= 2:
        return list(range(n))

    diff = p[:, None, :] - p[None, :, :]
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
    cross = p[:, None, 0] * p[None, :, 1] - p[:, None, 1] * p[None, :, 0]

    best_key = None
    best_order = None
    for perm in permutations(range(1, n)):
        order = (0,) + perm
        path_len = sum(dist[order[i], order[i + 1]] for i in range(n - 1))
        winding = sum(cross[order[i], order[i + 1]] for i in range(n - 1))  # <0 is clockwise
        key = (round(path_len, 9), winding)
        if best_key is None or key < best_key:
            best_key = key
            best_order = order
    return list(best_order)

def build_ordered_sur(n):
    """Return (sur_pix, sur_arc, sur_tgt, raw_len, opt_len) ordered for shortest slew."""
    tgt = np.asarray(TARGET_PHASES_SYMM[n], dtype=float)
    sur_pix = center_phases(tgt) + np.asarray(SUR_INT_OFFSETS[n], dtype=float)
    sur_arc = phases_to_arcsec(sur_pix)

    raw_len = float(np.sum(np.hypot(*np.diff(sur_arc, axis=0).T)))
    order = shortest_path_order(sur_arc)
    sur_pix, sur_arc, sur_tgt = sur_pix[order], sur_arc[order], tgt[order]
    opt_len = float(np.sum(np.hypot(*np.diff(sur_arc, axis=0).T)))
    return sur_pix, sur_arc, sur_tgt, raw_len, opt_len

ORDERED_SUR = {n: build_ordered_sur(n) for n in range(2, 10)}

# -------------------------------------------------------------------------
# 5. PRINT SUMMARY TABLE TO CONSOLE
# -------------------------------------------------------------------------
print("18-Detector F146 Pixel Scale Stats (arcsec/pix):")
print(f"  X: mean={MEAN_SX:.6f}, min={df_det['x_scale'].min():.6f}, max={df_det['x_scale'].max():.6f}")
print(f"  Y: mean={MEAN_SY:.6f}, min={df_det['y_scale'].min():.6f}, max={df_det['y_scale'].max():.6f}")
print(f"  G: mean={MEAN_SG:.6f}\n")

print(
    f"{'Pattern':<8} | {'Legacy CovRad':>13} | {'New CovRad':>10} | "
    f"{'New MaxErr (18 Det)':>19} | {'SUR MaxErr (18 Det)':>19} | "
    f"{'SUR MinClear':>12} | {'SUR Slew (Raw -> Opt)':>21}"
)
print("-" * 121)
for n in range(2, 10):
    tgt = TARGET_PHASES_SYMM[n]
    leg_ach, _ = evaluate_across_detectors(LEGACY_ARCSEC[n], tgt)
    leg_cov = np.mean([covering_radius(leg_ach[i]) for i in range(18)])

    sub_pix = center_phases(tgt)
    sub_arc = phases_to_arcsec(sub_pix)
    sub_ach, sub_err = evaluate_across_detectors(sub_arc, tgt)
    sub_cov = np.mean([covering_radius(sub_ach[i]) for i in range(18)])

    sur_pix, sur_arc, sur_tgt, raw_len, opt_len = ORDERED_SUR[n]
    _, sur_err = evaluate_across_detectors(sur_arc, sur_tgt)
    min_clear = float(np.min(np.hypot(sur_pix[1:, 0], sur_pix[1:, 1])))
    slew_str = f'{raw_len:.3f}" -> {opt_len:.3f}"'

    print(
        f"SUB{n:<5} | {leg_cov:>13.4f} | {sub_cov:>10.4f} | "
        f"{sub_err.max():>16.4f} px | {sur_err.max():>16.4f} px | "
        f"{min_clear:>9.2f} px | {slew_str:>21}"
    )

# -------------------------------------------------------------------------
# 6. FIGURE 1: SCALE ERROR BUDGET ACROSS ALL 18 DETECTORS
# -------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.9), sharey=True)
x_idx = np.arange(18)
det_labels = df_det["det"].tolist()

for ax, col, label, aniso_ref in [
    (axes[0], "x_scale", "X-axis Scale Error (%)", MEAN_SX),
    (axes[1], "y_scale", "Y-axis Scale Error (%)", MEAN_SY),
]:
    s = df_det[col].to_numpy()
    err_011 = (0.1100 / s - 1.0) * 100
    err_iso = (MEAN_SG / s - 1.0) * 100
    err_ani = (aniso_ref / s - 1.0) * 100

    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.plot(x_idx, err_011, "o-", label='Pre-flight 0.1100"', color="#d62728")
    ax.plot(x_idx, err_iso, "s--", label=f'Isotropic mean ({MEAN_SG:.4f}")', color="#ff7f0e")
    ax.plot(x_idx, err_ani, "^-", label=f'Anisotropic mean ({aniso_ref:.4f}")', color="#1f77b4", lw=2)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(det_labels, rotation=60, fontsize=8)
    ax.set_ylim(-3.2, 8.2)
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

axes[0].set_ylabel("Commanded / Actual Pixel Throw Error (%)")
fig.suptitle("Roman WFI Scale Error Budget Across 18 Detectors (Tony's F146 SIAF Scales)",
             fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT_DIR / "fig1_scale_budget.png", dpi=180)
plt.close(fig)

# -------------------------------------------------------------------------
# 7. FIGURE 2: LEGACY NIRCAM vs NEW PURE SUB PHASES (MOD 1, 18 DETECTORS)
# -------------------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(15.2, 8.4), sharex=True, sharey=True)
for idx, n in enumerate(range(2, 10)):
    ax = axes.flat[idx]
    tgt = np.asarray(TARGET_PHASES_SYMM[n])
    leg_ach, _ = evaluate_across_detectors(LEGACY_ARCSEC[n], tgt)
    sub_arc = phases_to_arcsec(center_phases(tgt))
    sub_ach, _ = evaluate_across_detectors(sub_arc, tgt)

    ax.scatter(leg_ach[:, :, 0].ravel(), leg_ach[:, :, 1].ravel(),
               s=18, alpha=0.35, color="#d62728", marker="x", label="Legacy (18 Det)")
    ax.scatter(sub_ach[:, :, 0].ravel(), sub_ach[:, :, 1].ravel(),
               s=22, alpha=0.55, color="#1f77b4", marker="o", label="New SUB (18 Det)")
    ax.scatter(tgt[:, 0], tgt[:, 1], s=70, facecolors="none", edgecolors="k", lw=1.4, label="Target")

    leg_cov = np.mean([covering_radius(leg_ach[i]) for i in range(18)])
    sub_cov = np.mean([covering_radius(sub_ach[i]) for i in range(18)])
    ax.set_title(f"SUB{n}  (CovRad: {leg_cov:.3f} → {sub_cov:.3f})",
                 fontsize=10, fontweight="bold", pad=7)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    if idx == 0:
        ax.legend(fontsize=7.5, loc="upper right")

for ax in axes[1, :]:
    ax.set_xlabel("Subpixel X Phase (mod 1)", fontsize=9.5)
for ax in axes[:, 0]:
    ax.set_ylabel("Subpixel Y Phase (mod 1)", fontsize=9.5)

fig.suptitle("Unit-Cell Subpixel Phase Coverage Across All 18 Detectors: Legacy NIRCam vs. Proposed Pure SUB",
             fontsize=13, fontweight="bold", y=0.965)
apply_2x4_layout(fig)
fig.savefig(OUT_DIR / "fig2_legacy_vs_new_phases.png", dpi=180)
plt.close(fig)

# -------------------------------------------------------------------------
# 8. FIGURE 3: STAGGERED vs SYMMETRIC COMPARISON (N=4 and N=9)
# -------------------------------------------------------------------------
comparisons = [
    ("SUB4: Symmetric 2×2", TARGET_PHASES_SYMM[4]),
    ("SUB4: Staggered (2D Opt)", STAGGERED_ALTS["SUB4_staggered_2D"]),
    ("SUB4: Staggered (1D Uniform)", STAGGERED_ALTS["SUB4_staggered_1D"]),
    ("SUB9: Symmetric 3×3", TARGET_PHASES_SYMM[9]),
    ("SUB9: Staggered (Latin HC)", STAGGERED_ALTS["SUB9_staggered"]),
]
fig, axes = plt.subplots(1, 5, figsize=(16, 3.8))
for ax, (title, pts) in zip(axes, comparisons):
    p = np.asarray(pts) % 1.0
    cov = covering_radius(p)
    md = min_pair_dist(p)
    ux = len(np.unique(np.round(p[:, 0], 4)))
    uy = len(np.unique(np.round(p[:, 1], 4)))

    ax.scatter(p[:, 0], p[:, 1], s=75, color="#1f77b4", zorder=3)
    ax.scatter(p[:, 0], np.full(len(p), -0.04), s=25, color="#d62728", marker="^", clip_on=False)
    ax.scatter(np.full(len(p), -0.04), p[:, 1], s=25, color="#2ca02c", marker=">", clip_on=False)
    for k, (px, py) in enumerate(p, 1):
        ax.text(px + 0.025, py + 0.025, str(k), fontsize=8)
    ax.set_title(f"{title}\nCovRad={cov:.3f}, MinD={md:.3f}\nUnique X/Y: {ux}/{uy}", fontsize=9)
    ax.set_xlim(-0.08, 1.05)
    ax.set_ylim(-0.08, 1.05)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)

fig.suptitle("Design Trade: Symmetric vs. Staggered Subpixel Lattices (Red/Green = 1D X/Y Projections)",
             fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT_DIR / "fig3_staggered_vs_symmetric.png", dpi=180)
plt.close(fig)

# -------------------------------------------------------------------------
# 9. FIGURE 4: INTEGER STEP DEGRADATION CURVE (SUB vs SUR)
# -------------------------------------------------------------------------
k_steps = np.arange(0, 6)
max_errs_aniso, rms_errs_aniso = [], []
max_errs_011, rms_errs_011 = [], []

base_sub4 = center_phases(TARGET_PHASES_SYMM[4])
base_int4 = np.asarray(SUR_INT_OFFSETS[4], dtype=float)

for k in k_steps:
    pix = base_sub4 + k * base_int4
    _, e_ani = evaluate_across_detectors(phases_to_arcsec(pix, MEAN_SX, MEAN_SY), TARGET_PHASES_SYMM[4])
    _, e_011 = evaluate_across_detectors(phases_to_arcsec(pix, 0.1100, 0.1100), TARGET_PHASES_SYMM[4])
    max_errs_aniso.append(e_ani.max())
    rms_errs_aniso.append(np.sqrt(np.mean(e_ani**2)))
    max_errs_011.append(e_011.max())
    rms_errs_011.append(np.sqrt(np.mean(e_011**2)))

fig, ax = plt.subplots(figsize=(8.2, 4.8))
ax.plot(k_steps, max_errs_011, "o--", color="#d62728", label='Worst WFI error (0.1100" isotropic)')
ax.plot(k_steps, max_errs_aniso, "o-", color="#1f77b4", lw=2, label='Worst WFI error (0.1089"/0.1061" anisotropic)')
ax.plot(k_steps, rms_errs_aniso, "s-", color="#2ca02c", lw=2, label='18-WFI RMS error (anisotropic)')
ax.axhline(0.05, color="gray", ls=":", label="0.05 px reference line")
ax.axhline(0.10, color="gray", ls="--", label="0.10 px reference line")
ax.set_xticks(k_steps)
ax.set_xlabel("Integer Pixel Step Magnitude k (pixels; k=0 is pure SUB, k=1 is SUR)", fontsize=10)
ax.set_ylabel("Subpixel Phase Error Across 18 WFIs (pixels)", fontsize=10)
ax.set_title("Phase Drift Across FoV vs. Integer Pixel Throw Size (Example: SUB4 / SUR4)",
             fontsize=11, fontweight="bold")
ax.grid(alpha=0.3)
ax.legend(fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig4_integer_throw_tradeoff.png", dpi=180)
plt.close(fig)

# -------------------------------------------------------------------------
# 10. FIGURE 5: ACTUAL COMMANDED POSITIONS BEFORE vs AFTER (ARCSEC)
# -------------------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(15.2, 8.4), sharex=True, sharey=True)
half_x, half_y = 0.5 * MEAN_SX, 0.5 * MEAN_SY

for idx, n in enumerate(range(2, 10)):
    ax = axes.flat[idx]
    leg = np.asarray(LEGACY_ARCSEC[n])
    new = phases_to_arcsec(center_phases(TARGET_PHASES_SYMM[n]))

    ax.add_patch(Rectangle((-half_x, -half_y), 2 * half_x, 2 * half_y,
                           facecolor="#eeeeee", edgecolor="#888888", ls="--", lw=1.0, zorder=0,
                           label="±0.5 px box" if idx == 0 else None))
    ax.axhline(0, color="#cccccc", lw=0.8, zorder=1)
    ax.axvline(0, color="#cccccc", lw=0.8, zorder=1)

    ax.plot(leg[:, 0], leg[:, 1], "--", color="#d62728", alpha=0.45, lw=1.1, zorder=2)
    ax.scatter(leg[:, 0], leg[:, 1], s=42, color="#d62728", marker="x", lw=1.6, zorder=3,
               label="Legacy NIRCam" if idx == 0 else None)
    for k, (x, y) in enumerate(leg, 1):
        if k > 1:
            ax.text(x + 0.004, y - 0.009, str(k), color="#b22222", fontsize=7.5, alpha=0.85)

    ax.plot(new[:, 0], new[:, 1], "-", color="#1f77b4", alpha=0.55, lw=1.3, zorder=4)
    ax.scatter(new[:, 0], new[:, 1], s=45, color="#1f77b4", marker="o", zorder=5,
               label="New Pure SUB" if idx == 0 else None)
    for k, (x, y) in enumerate(new, 1):
        ax.text(x + 0.004, y + 0.004, str(k), color="#0d47a1", fontsize=8, fontweight="bold")

    max_leg = np.max(np.hypot(leg[:, 0], leg[:, 1]))
    max_new = np.max(np.hypot(new[:, 0], new[:, 1]))
    ax.set_title(f"SUB{n}  (Max throw: {max_leg:.3f}\" → {max_new:.3f}\")",
                 fontsize=9.8, fontweight="bold", pad=7)
    ax.set_xlim(-0.125, 0.125)
    ax.set_ylim(-0.125, 0.125)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    if idx == 0:
        ax.legend(fontsize=7.5, loc="lower left")

for ax in axes[1, :]:
    ax.set_xlabel("Commanded ΔX (arcsec)", fontsize=9.5)
for ax in axes[:, 0]:
    ax.set_ylabel("Commanded ΔY (arcsec)", fontsize=9.5)

fig.suptitle("Actual Commanded Dither Positions (Arcsec): Legacy NIRCam vs. Proposed Pure SUB",
             fontsize=13, fontweight="bold", y=0.965)
apply_2x4_layout(fig)
fig.savefig(OUT_DIR / "fig5_actual_positions_before_after.png", dpi=180)
plt.close(fig)

# -------------------------------------------------------------------------
# 11. FIGURE 6: ACTUAL COMMANDED SUR POSITIONS ON 3x3 PIXEL GRID
# -------------------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(15.2, 8.4), sharex=True, sharey=True)

for idx, n in enumerate(range(2, 10)):
    ax = axes.flat[idx]
    sur_pix, sur_arc, _, _, opt_len = ORDERED_SUR[n]

    ax.add_patch(Rectangle((-0.5 * MEAN_SX, -0.5 * MEAN_SY), MEAN_SX, MEAN_SY,
                           facecolor="#ececec", edgecolor="none", zorder=0))
    for b in [-1.5, -0.5, 0.5, 1.5]:
        ax.axvline(b * MEAN_SX, color="#999999", ls="--", lw=0.8, zorder=1)
        ax.axhline(b * MEAN_SY, color="#999999", ls="--", lw=0.8, zorder=1)

    ax.plot(sur_arc[:, 0], sur_arc[:, 1], "-", color="#2ca02c", alpha=0.55, lw=1.3, zorder=2)
    ax.scatter(sur_arc[:, 0], sur_arc[:, 1], s=50, color="#2ca02c", edgecolors="#145214",
               lw=0.8, zorder=3, label="SUR (±1 px + subpix)" if idx == 0 else None)
    ax.scatter([0], [0], s=65, color="#111111", marker="*", zorder=4,
               label="Exp 1 origin (0, 0)" if idx == 0 else None)

    for k, (x, y) in enumerate(sur_arc, 1):
        ax.text(x + 0.007, y + 0.007, str(k), color="#0b3d0b", fontsize=8.5, fontweight="bold")

    max_throw = np.max(np.hypot(sur_arc[:, 0], sur_arc[:, 1]))
    ax.set_title(f'SUR{n}  (MaxR: {max_throw:.3f}", Path: {opt_len:.2f}")',
                 fontsize=9.8, fontweight="bold", pad=7)
    ax.set_xlim(-0.22, 0.22)
    ax.set_ylim(-0.22, 0.22)
    ax.set_aspect("equal")
    if idx == 0:
        ax.legend(fontsize=7.5, loc="lower left")

for ax in axes[1, :]:
    ax.set_xlabel("Commanded ΔX (arcsec)", fontsize=9.5)
for ax in axes[:, 0]:
    ax.set_ylabel("Commanded ΔY (arcsec)", fontsize=9.5)

fig.suptitle("Proposed SUR Actual Positions (Arcsec) Over 3×3 Pixel Grid (Dashed Lines = Pixel Cell Borders)",
             fontsize=13, fontweight="bold", y=0.965)
apply_2x4_layout(fig)
fig.savefig(OUT_DIR / "fig6_sur_actual_positions.png", dpi=180)
plt.close(fig)

# -------------------------------------------------------------------------
# 12. FIGURE 7: SUR SUBPIXEL PHASES ACROSS ALL 18 DETECTORS (MOD 1)
# -------------------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(15.2, 8.4), sharex=True, sharey=True)
for idx, n in enumerate(range(2, 10)):
    ax = axes.flat[idx]
    _, sur_arc, tgt, _, _ = ORDERED_SUR[n]
    sur_ach, sur_err = evaluate_across_detectors(sur_arc, tgt)

    ax.scatter(sur_ach[:, :, 0].ravel(), sur_ach[:, :, 1].ravel(),
               s=22, alpha=0.55, color="#2ca02c", marker="o", label="SUR (18 Det)")
    ax.scatter(tgt[:, 0], tgt[:, 1], s=75, facecolors="none", edgecolors="k", lw=1.4, label="Target")

    sur_cov = np.mean([covering_radius(sur_ach[i]) for i in range(18)])
    ax.set_title(f"SUR{n}  (CovRad={sur_cov:.3f}, MaxErr={sur_err.max():.3f} px)",
                 fontsize=9.5, fontweight="bold", pad=7)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    if idx == 0:
        ax.legend(fontsize=7.5, loc="upper right")

for ax in axes[1, :]:
    ax.set_xlabel("Subpixel X Phase (mod 1)", fontsize=9.5)
for ax in axes[:, 0]:
    ax.set_ylabel("Subpixel Y Phase (mod 1)", fontsize=9.5)

fig.suptitle("SUR Unit-Cell Subpixel Phase Coverage Across All 18 Detectors (With ±1 Pixel Integer Steps)",
             fontsize=13, fontweight="bold", y=0.965)
apply_2x4_layout(fig)
fig.savefig(OUT_DIR / "fig7_sur_phases_18det.png", dpi=180)
plt.close(fig)

# -------------------------------------------------------------------------
# 13. EXPORT PRD-FORMATTED CANDIDATE TABLES
# -------------------------------------------------------------------------
def write_prd_table(filepath, patterns_dict):
    lines = []
    for name, arcsec_pts in patterns_dict.items():
        lines.append(name)
        for i, (dx, dy) in enumerate(arcsec_pts, 1):
            lines.append(f"{i}\t{dx:.4f}\t{dy:.4f}")
        lines.append("")
    filepath.write_text("\n".join(lines))

sub_only = {}
sub_and_sur = {}
for n in range(2, 10):
    sub_pix = center_phases(TARGET_PHASES_SYMM[n])
    sub_arc = phases_to_arcsec(sub_pix)
    sub_only[f"SUB{n}"] = sub_arc
    sub_and_sur[f"SUB{n}"] = sub_arc

for n in range(2, 10):
    _, sur_arc, _, _, _ = ORDERED_SUR[n]
    sub_and_sur[f"SUR{n}"] = sur_arc

write_prd_table(OUT_DIR / "WfiImagingSubpixel_CANDIDATE_SUB.txt", sub_only)
write_prd_table(OUT_DIR / "WfiImagingSubpixel_CANDIDATE_SUB_SUR.txt", sub_and_sur)

print(f"\nSaved 7 figures and 2 candidate PRD tables to: {OUT_DIR.resolve()}")

# -------------------------------------------------------------------------
# 14. JAY ANDERSON / TONY SOHN M1 & M2 QUALITY METRICS (18 DETECTORS)
# -------------------------------------------------------------------------
def compute_m1(x_pix, y_pix, ordered_pairs=False):
    """Wrap-around pairwise distance sum on [0,1)^2.
    ordered_pairs=False matches Tony's script (i < j); True matches ACS ISR 2023-04 (2x)."""
    pts = list(zip(x_pix, y_pix))
    if len(pts) < 2:
        return 0.0
    total = 0.0
    for (x1, y1), (x2, y2) in combinations(pts, 2):
        dx = (x2 - x1) - np.round(x2 - x1)
        dy = (y2 - y1) - np.round(y2 - y1)
        total += np.hypot(dx, dy)
    return float(2.0 * total if ordered_pairs else total)

def compute_m2(x_pix, y_pix, grid_res=200, linear=False):
    """Wrap-around nearest-dither integral over [0,1)^2.
    linear=False matches Tony's script (mean d^2); linear=True matches ISR 2023-04 numbers (0.191/0.382)."""
    grid_1d = (np.arange(grid_res) + 0.5) / grid_res
    gx, gy = np.meshgrid(grid_1d, grid_1d)
    dx = gx[..., None] - np.asarray(x_pix)[None, None, :]
    dy = gy[..., None] - np.asarray(y_pix)[None, None, :]
    dx_wrap = dx - np.round(dx)
    dy_wrap = dy - np.round(dy)
    min_d2 = np.min(dx_wrap**2 + dy_wrap**2, axis=-1)
    return float(np.mean(np.sqrt(min_d2)) if linear else np.mean(min_d2))

def eval_m1_m2_18det(arcsec_offsets):
    """Compute 18-detector mean (and worst-case) M1 and M2 using Tony's F146 SIAF scales."""
    arc = np.asarray(arcsec_offsets, dtype=float)
    sx = df_det["x_scale"].to_numpy()
    sy = df_det["y_scale"].to_numpy()
    m1_t, m2_t, m2_j = [], [], []
    for i in range(18):
        xp = arc[:, 0] / sx[i]
        yp = arc[:, 1] / sy[i]
        m1_t.append(compute_m1(xp, yp, ordered_pairs=False))
        m2_t.append(compute_m2(xp, yp, linear=False))
        m2_j.append(compute_m2(xp, yp, linear=True))
    return {
        "M1_tony": float(np.mean(m1_t)),
        "M1_jay":  float(2.0 * np.mean(m1_t)),
        "M2_tony": float(np.mean(m2_t)),
        "M2_jay":  float(np.mean(m2_j)),
        "M2_tony_worst": float(np.max(m2_t)),
        "M2_jay_worst":  float(np.max(m2_j)),
    }

print("\n18-Detector Mean M1 (higher=better) & M2 (lower=better): Legacy vs. Proposed SUB")
print("  [Tony's script: M1=unordered sum, M2=mean(d^2) | Jay ISR 2023-04: M1=2x ordered sum, M2=mean(d)]")
print(
    f"{'Pattern':<8} | {'Leg M1(T)':>9} -> {'New M1(T)':>9} | "
    f"{'Leg M2(T)':>9} -> {'New M2(T)':>9} | "
    f"{'Leg M2(J)':>9} -> {'New M2(J)':>9}"
)
print("-" * 86)

sub_metrics = {}
for n in range(2, 10):
    leg_m = eval_m1_m2_18det(LEGACY_ARCSEC[n])
    new_arc = phases_to_arcsec(center_phases(TARGET_PHASES_SYMM[n]))
    new_m = eval_m1_m2_18det(new_arc)
    sub_metrics[n] = new_m
    print(
        f"SUB{n:<5} | {leg_m['M1_tony']:>9.4f} -> {new_m['M1_tony']:>9.4f} | "
        f"{leg_m['M2_tony']:>9.5f} -> {new_m['M2_tony']:>9.5f} | "
        f"{leg_m['M2_jay']:>9.4f} -> {new_m['M2_jay']:>9.4f}"
    )

print("\nStaggered Alternative Check (18-Detector Mean):")
for name, pts in STAGGERED_ALTS.items():
    m = eval_m1_m2_18det(phases_to_arcsec(center_phases(pts)))
    print(
        f"  {name:<18} | M1(Tony)={m['M1_tony']:.4f} (Jay={m['M1_jay']:.4f}) | "
        f"M2(Tony)={m['M2_tony']:.5f} | M2(Jay)={m['M2_jay']:.4f}"
    )

# -------------------------------------------------------------------------
# 15. FIGURE 8: PERIODIC ALPHA-LAYER VIEW (LIKE JAY ANDERSON FIG. 16)
# -------------------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(15.2, 8.4), sharex=True, sharey=True)

for idx, n in enumerate(range(2, 10)):
    ax = axes.flat[idx]
    tgt = np.asarray(TARGET_PHASES_SYMM[n]) % 1.0
    sub_arc = phases_to_arcsec(center_phases(tgt))
    sub_ach, _ = evaluate_across_detectors(sub_arc, tgt)

    # Shift (0, 0) to center of unit cell (optional: comment out next 2 lines to keep Exp 1 at (0,0))
    # Here we keep native [0, 1) coordinates so it matches Figures 2 & 7 directly.
    x_all = sub_ach[:, :, 0].ravel()
    y_all = sub_ach[:, :, 1].ravel()

    # Draw 8 neighboring pixels at low alpha (periodic copies)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            if ox == 0 and oy == 0:
                continue
            ax.scatter(x_all + ox, y_all + oy, s=18, alpha=0.14, color="#5c7d99",
                       edgecolors="none", zorder=1,
                       label="Adjacent pixels (18 Det)" if (idx == 0 and ox == 1 and oy == 1) else None)
            ax.scatter(tgt[:, 0] + ox, tgt[:, 1] + oy, s=55, facecolors="none",
                       edgecolors="#666666", lw=0.9, alpha=0.35, zorder=2)

    # Fiducial [0, 1) x [0, 1) pixel boundary
    ax.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, facecolor="none",
                           edgecolor="#333333", ls="--", lw=1.2, zorder=3))

    # Central pixel at full visibility
    ax.scatter(x_all, y_all, s=22, alpha=0.65, color="#1f77b4", zorder=4,
               label="Fiducial pixel (18 Det)" if idx == 0 else None)
    ax.scatter(tgt[:, 0], tgt[:, 1], s=70, facecolors="none", edgecolors="k",
               lw=1.4, zorder=5, label="Target" if idx == 0 else None)

    m = sub_metrics[n]
    ax.set_title(f"SUB{n}  (M1={m['M1_tony']:.2f}, M2={m['M2_tony']:.4f})",
                 fontsize=9.8, fontweight="bold", pad=7)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xticks([-0.5, 0.0, 0.5, 1.0, 1.5])
    ax.set_yticks([-0.5, 0.0, 0.5, 1.0, 1.5])
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    if idx == 0:
        ax.legend(fontsize=7.2, loc="upper right")

for ax in axes[1, :]:
    ax.set_xlabel("Subpixel X Phase (pixels)", fontsize=9.5)
for ax in axes[:, 0]:
    ax.set_ylabel("Subpixel Y Phase (pixels)", fontsize=9.5)

fig.suptitle("Proposed Pure SUB Periodic Phase Lattice Across All 18 Detectors (Central Pixel + Faded Adjacent Pixels)",
             fontsize=13, fontweight="bold", y=0.965)
apply_2x4_layout(fig)
fig.savefig(OUT_DIR / "fig8_sub_alpha_tiled.png", dpi=180)
plt.close(fig)
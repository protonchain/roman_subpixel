#!/usr/bin/env python3
"""
Roman WFI Subpixel Dither Tiger Team — Analysis & PRD Candidate Generator
Generates Friday review figures and candidate PRD dither tables.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

OUT_DIR = Path("subpixel_review_outputs")
OUT_DIR.mkdir(exist_ok=True)

# -------------------------------------------------------------------------
# 1. TONY SOHN'S 18-SCA DERIVATIVE-BASED PIXEL SCALES (arcsec / pixel)
# -------------------------------------------------------------------------
SCA_DATA = [
    ("WFI01", 0.1102, 0.1081, 0.1092),
    ("WFI02", 0.1094, 0.1058, 0.1076),
    ("WFI03", 0.1085, 0.1032, 0.1058),
    ("WFI04", 0.1098, 0.1083, 0.1091),
    ("WFI05", 0.1090, 0.1061, 0.1075),
    ("WFI06", 0.1082, 0.1036, 0.1058),
    ("WFI07", 0.1090, 0.1087, 0.1088),
    ("WFI08", 0.1083, 0.1068, 0.1075),
    ("WFI09", 0.1075, 0.1045, 0.1060),
    ("WFI10", 0.1102, 0.1081, 0.1092),
    ("WFI11", 0.1094, 0.1058, 0.1076),
    ("WFI12", 0.1085, 0.1032, 0.1058),
    ("WFI13", 0.1098, 0.1083, 0.1090),
    ("WFI14", 0.1090, 0.1061, 0.1075),
    ("WFI15", 0.1082, 0.1036, 0.1058),
    ("WFI16", 0.1089, 0.1088, 0.1088),
    ("WFI17", 0.1083, 0.1068, 0.1075),
    ("WFI18", 0.1075, 0.1046, 0.1060),
]
df_sca = pd.DataFrame(SCA_DATA, columns=["sca", "x_scale", "y_scale", "global_scale"])

MEAN_SX = df_sca["x_scale"].mean()       # 0.108872 "/pix
MEAN_SY = df_sca["y_scale"].mean()       # 0.106133 "/pix
MEAN_SG = df_sca["global_scale"].mean()  # 0.107472 "/pix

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
# 3. TARGET FRACTIONAL PHASES (swap in verbatim JWST-STScI-001738 Table 6
#    values here if any ordering/sign differs)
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

# Staggered alternatives for N=4 and N=9 (no shared X or Y subpixel phase)
STAGGERED_ALTS = {
    # Optimal 2D staggered 4-pt (min 2D dist 0.518 vs 0.500 for 2x2 box; distinct X & Y)
    "SUB4_staggered_2D": [(0.0, 0.0), (0.50, 0.134), (0.134, 0.50), (0.634, 0.634)],
    # Uniform 1D Latin-hypercube 4-pt (exact 0.25 spacing in X and Y)
    "SUB4_staggered_1D": [(0.0, 0.0), (0.25, 0.50), (0.50, 0.75), (0.75, 0.25)],
    # Staggered 9-pt Latin-hypercube (distinct X and Y on 1/9 grid)
    "SUB9_staggered":    [(k/9, (4*k % 9)/9) for k in range(9)],
}

# Compact +-1 pixel integer steps for SUR2-SUR9 (every pointing hits a unique
# physical pixel inside a 3x3 pixel footprint; SUR4 matches Stefano's sketch)
SUR_INT_OFFSETS = {
    2: [(0, 0), (1, 1)],
    3: [(0, 0), (1, -1), (-1, 1)],
    4: [(0, 0), (1, 0), (0, 1), (1, 1)],
    5: [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)],
    6: [(0, 0), (1, 0), (0, 1), (1, 1), (-1, 0), (0, -1)],
    7: [(0, 0), (1, 0), (0, 1), (1, 1), (-1, 0), (0, -1), (-1, -1)],
    8: [(0, 0), (1, 0), (0, 1), (1, 1), (-1, 0), (0, -1), (-1, -1), (1, -1)],
    9: [(0, 0), (1, 0), (0, 1), (1, 1), (-1, 0), (0, -1), (-1, -1), (1, -1), (-1, 1)],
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
    grid = np.column_stack([gx.ravel(), gy.ravel()])  # (M, 2)
    d = torus_dist(grid[:, None, :], pts[None, :, :])  # (M, N)
    return float(d.min(axis=1).max())

def min_pair_dist(phases):
    pts = np.asarray(phases, dtype=float) % 1.0
    n = len(pts)
    d = torus_dist(pts[:, None, :], pts[None, :, :])
    d[np.eye(n, dtype=bool)] = np.inf
    return float(d.min())

def evaluate_across_scas(arcsec_offsets, target_phases):
    """Return achieved [0,1)^2 phases (18, N, 2) and torus phase errors (18, N)."""
    arc = np.asarray(arcsec_offsets, dtype=float)
    tgt = np.asarray(target_phases, dtype=float) % 1.0
    sx = df_sca["x_scale"].to_numpy()[:, None]
    sy = df_sca["y_scale"].to_numpy()[:, None]
    px = (arc[None, :, 0] / sx) % 1.0
    py = (arc[None, :, 1] / sy) % 1.0
    achieved = np.stack([px, py], axis=-1)
    errs = torus_dist(achieved, tgt[None, :, :])
    return achieved, errs

# -------------------------------------------------------------------------
# 5. PRINT SUMMARY TABLE TO CONSOLE
# -------------------------------------------------------------------------
print(f"18-SCA Pixel Scale Stats (arcsec/pix):")
print(f"  X: mean={MEAN_SX:.4f}, min={df_sca['x_scale'].min():.4f}, max={df_sca['x_scale'].max():.4f}")
print(f"  Y: mean={MEAN_SY:.4f}, min={df_sca['y_scale'].min():.4f}, max={df_sca['y_scale'].max():.4f}")
print(f"  G: mean={MEAN_SG:.4f}\n")

print(f"{'Pattern':<8} | {'Legacy CovRad':>13} | {'New CovRad':>10} | {'New MaxErr (18 SCA)':>19} | {'SUR MaxErr (18 SCA)':>19}")
print("-" * 82)
for n in range(2, 10):
    tgt = TARGET_PHASES_SYMM[n]
    leg_ach, _ = evaluate_across_scas(LEGACY_ARCSEC[n], tgt)
    leg_cov = np.mean([covering_radius(leg_ach[i]) for i in range(18)])

    sub_pix = center_phases(tgt)
    sub_arc = phases_to_arcsec(sub_pix)
    sub_ach, sub_err = evaluate_across_scas(sub_arc, tgt)
    sub_cov = np.mean([covering_radius(sub_ach[i]) for i in range(18)])

    sur_pix = sub_pix + np.asarray(SUR_INT_OFFSETS[n], dtype=float)
    sur_arc = phases_to_arcsec(sur_pix)
    _, sur_err = evaluate_across_scas(sur_arc, tgt)

    print(f"SUB{n:<5} | {leg_cov:>13.4f} | {sub_cov:>10.4f} | {sub_err.max():>16.4f} px | {sur_err.max():>16.4f} px")

# -------------------------------------------------------------------------
# 6. FIGURE 1: SCALE ERROR BUDGET ACROSS ALL 18 SCAs
# -------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
x_idx = np.arange(18)
sca_labels = df_sca["sca"].tolist()

for ax, col, label, aniso_ref in [
    (axes[0], "x_scale", "X-axis Scale Error (%)", MEAN_SX),
    (axes[1], "y_scale", "Y-axis Scale Error (%)", MEAN_SY),
]:
    s = df_sca[col].to_numpy()
    err_011 = (0.1100 / s - 1.0) * 100
    err_iso = (MEAN_SG / s - 1.0) * 100
    err_ani = (aniso_ref / s - 1.0) * 100

    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.plot(x_idx, err_011, "o-", label='Pre-flight 0.1100"', color="#d62728")
    ax.plot(x_idx, err_iso, "s--", label=f'Isotropic mean ({MEAN_SG:.4f}")', color="#ff7f0e")
    ax.plot(x_idx, err_ani, "^-", label=f'Anisotropic mean ({aniso_ref:.4f}")', color="#1f77b4", lw=2)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(sca_labels, rotation=60, fontsize=8)
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

axes[0].set_ylabel("Commanded / Actual Pixel Throw Error (%)")
fig.suptitle("Roman WFI Scale Error Budget Across 18 SCAs (Tony's SIAF Scales)", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT_DIR / "fig1_scale_budget.png", dpi=180)
plt.close(fig)

# -------------------------------------------------------------------------
# 7. FIGURE 2: LEGACY NIRCAM vs NEW PURE SUB (SUB2-SUB9, ALL 18 SCAs)
# -------------------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
for idx, n in enumerate(range(2, 10)):
    ax = axes.flat[idx]
    tgt = np.asarray(TARGET_PHASES_SYMM[n])
    leg_ach, _ = evaluate_across_scas(LEGACY_ARCSEC[n], tgt)
    sub_arc = phases_to_arcsec(center_phases(tgt))
    sub_ach, sub_err = evaluate_across_scas(sub_arc, tgt)

    # Plot all 18 SCAs
    ax.scatter(leg_ach[:, :, 0].ravel(), leg_ach[:, :, 1].ravel(),
               s=18, alpha=0.35, color="#d62728", marker="x", label="Legacy (18 SCAs)")
    ax.scatter(sub_ach[:, :, 0].ravel(), sub_ach[:, :, 1].ravel(),
               s=22, alpha=0.55, color="#1f77b4", marker="o", label="New SUB (18 SCAs)")
    ax.scatter(tgt[:, 0], tgt[:, 1], s=70, facecolors="none", edgecolors="k", lw=1.4, label="Target")

    leg_cov = np.mean([covering_radius(leg_ach[i]) for i in range(18)])
    sub_cov = np.mean([covering_radius(sub_ach[i]) for i in range(18)])
    ax.set_title(f"SUB{n}  (CovRad: {leg_cov:.3f} → {sub_cov:.3f})", fontsize=10, fontweight="bold")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    if idx == 0:
        ax.legend(fontsize=7.5, loc="upper right")

fig.suptitle("Unit-Cell Subpixel Phase Coverage Across All 18 SCAs: Legacy NIRCam vs. Proposed Pure SUB",
             fontsize=13, fontweight="bold")
fig.tight_layout()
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
    # 1D marginal ticks on bottom and left axes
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
k_steps = np.arange(0, 6)  # integer pixel skip magnitude k = 0..5
max_errs_aniso, rms_errs_aniso = [], []
max_errs_011, rms_errs_011 = [], []

# Evaluate SUB4 + k*(integer offsets) across all 18 SCAs
base_sub4 = center_phases(TARGET_PHASES_SYMM[4])
base_int4 = np.asarray(SUR_INT_OFFSETS[4], dtype=float)

for k in k_steps:
    pix = base_sub4 + k * base_int4
    _, e_ani = evaluate_across_scas(phases_to_arcsec(pix, MEAN_SX, MEAN_SY), TARGET_PHASES_SYMM[4])
    _, e_011 = evaluate_across_scas(phases_to_arcsec(pix, 0.1100, 0.1100), TARGET_PHASES_SYMM[4])
    max_errs_aniso.append(e_ani.max())
    rms_errs_aniso.append(np.sqrt(np.mean(e_ani**2)))
    max_errs_011.append(e_011.max())
    rms_errs_011.append(np.sqrt(np.mean(e_011**2)))

fig, ax = plt.subplots(figsize=(8.2, 4.8))
ax.plot(k_steps, max_errs_011, "o--", color="#d62728", label='Worst SCA error (0.1100" isotropic)')
ax.plot(k_steps, max_errs_aniso, "o-", color="#1f77b4", lw=2, label='Worst SCA error (0.1089"/0.1061" anisotropic)')
ax.plot(k_steps, rms_errs_aniso, "s-", color="#2ca02c", lw=2, label='18-SCA RMS error (anisotropic)')
ax.axhline(0.05, color="gray", ls=":", label="0.05 px reference line")
ax.axhline(0.10, color="gray", ls="--", label="0.10 px reference line")
ax.set_xticks(k_steps)
ax.set_xlabel("Integer Pixel Step Magnitude k (pixels; k=0 is pure SUB, k=1 is SUR)", fontsize=10)
ax.set_ylabel("Subpixel Phase Error Across 18 SCAs (pixels)", fontsize=10)
ax.set_title("Phase Drift Across FoV vs. Integer Pixel Throw Size (Example: SUB4 / SUR4)", fontsize=11, fontweight="bold")
ax.grid(alpha=0.3)
ax.legend(fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig4_integer_throw_tradeoff.png", dpi=180)
plt.close(fig)

# -------------------------------------------------------------------------
# 10. EXPORT PRD-FORMATTED CANDIDATE TABLES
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
    sur_pix = center_phases(TARGET_PHASES_SYMM[n]) + np.asarray(SUR_INT_OFFSETS[n], dtype=float)
    sub_and_sur[f"SUR{n}"] = phases_to_arcsec(sur_pix)

write_prd_table(OUT_DIR / "WfiImagingSubpixel_CANDIDATE_SUB.txt", sub_only)
write_prd_table(OUT_DIR / "WfiImagingSubpixel_CANDIDATE_SUB_SUR.txt", sub_and_sur)

print(f"\nSaved 4 figures and 2 candidate PRD tables to: {OUT_DIR.resolve()}")

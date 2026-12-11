"""
Publication-Grade Manuscript Figure Generator (`plotting/make_figures.py`)

Generates colorblind-safe (Okabe-Ito + perceptually uniform colormaps) vector PDF
and 300-dpi PNG figures from checkpointed `.npz` data in `data/`:
  - `fig1_baseline_and_audit.{pdf,png}`       (Baseline + paired-IC numerical audit)
  - `fig2_1d_asymmetry_slices.{pdf,png}`      (1D slices + empirical spectral crossover inset)
  - `fig3_attractor_pareto.{pdf,png}`         (Attractor partition, Pareto plane & phase snapshots)
  - `fig4_2d_phase_diagram.{pdf,png}`         (15x15 2D phase diagram with explicit grid markers)
  - `fig5_robustness_and_mechanism.{pdf,png}` (N=167, r=3, & 2x spectrum-matched asymmetric control)
  - `fig6_degree_preserving_and_fss.{pdf,png}`(DP vs WS, matched-sd pinning atlas, N=41..503 FSS)
  - `fig7_heterogeneous_freq.{pdf,png}`       (Strict zero-defect unison & defect-count unpinning)
  - `fig8_microscopic_pinning_theory.{pdf,png}`(4-panel mechanistic proof: potential, loc-norm, P(pin|lam), full Jacobian)
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.special import erf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"

# Colorblind-safe Okabe-Ito palette
COLORS = {
    "p1_only": "#0072B2",     # Blue
    "p2_only": "#D55E00",     # Vermilion
    "p1_eq_p2": "#009E73",    # Bluish green
    "sync": "#0072B2",        # Blue
    "twisted": "#E69F00",     # Amber/Orange
    "two_cluster": "#CC79A7", # Reddish purple
    "other": "#7F7F7F",       # Neutral gray
    "black": "#222222",
}

MODE_STYLES = {
    0: ("p1_only", r"$p_1$ only ($p_2=0$)", COLORS["p1_only"], "o", "-"),
    1: ("p2_only", r"$p_2$ only ($p_1=0$)", COLORS["p2_only"], "s", "--"),
    2: ("p1_eq_p2", r"$p_1 = p_2 = p$", COLORS["p1_eq_p2"], "^", "-."),
}


def configure_mpl_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.labelsize": 10.2,
        "axes.titlesize": 10.2,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.linewidth": 0.85,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.4,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    png_path = FIGURES_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"[Plot] Saved {pdf_path.name} and {png_path.name}")


# =============================================================================
# Figure 1: Baseline Reproduction & Paired-IC Numerical Audit
# =============================================================================
def plot_fig1_baseline_and_audit() -> None:
    p_audit = DATA_DIR / "exp0_numerical_audit.npz"
    p_paired = DATA_DIR / "exp7_paired_audit.npz"
    p_base = DATA_DIR / "exp0_sciadv_baseline.npz"
    if not (p_base.exists() and (p_audit.exists() or p_paired.exists())):
        print("[Plot] Skipping Fig 1 (baseline/audit data not yet present).")
        return

    base = dict(np.load(p_base, allow_pickle=False))
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.65))

    # Panel (a): Conserved budget s1 = 1 - s_delta, s2 = s_delta
    ax = axes[0]
    m0 = base["completed"] & (base["protocol"] == 0)
    sd = base["control_param"][m0]
    order = np.argsort(sd)
    sd = sd[order]
    ls0 = base["lin_stab"][m0][order]
    sb0 = base["basin_sync"][m0][order]
    tw0 = base["basin_twisted"][m0][order]
    ot0 = (base["basin_two_cluster"][m0] + base["basin_other"][m0])[order]

    ax2 = ax.twinx()
    l1 = ax.plot(sd, sb0, "o-", color=COLORS["sync"], label=r"Sync $S_B$ ($q=0$)")
    l2 = ax.plot(sd, tw0, "s--", color=COLORS["twisted"], alpha=0.88, label=r"Twisted ($q\neq 0$)")
    l2b = ax.plot(sd, ot0, "d:", color=COLORS["two_cluster"], alpha=0.88, label=r"Cluster / Other")
    l3 = ax2.plot(sd, ls0 * 1e2, "^-.", color=COLORS["p2_only"], label=r"$-\lambda_2 \times 10^2$")

    N = 83
    alpha = 2.0 * math.pi / N
    mu1 = 2.0 * (1.0 - math.cos(alpha)) + 2.0 * (1.0 - math.cos(2.0 * alpha))
    mu2 = 4.0 * (1.0 - math.cos(alpha)) + 2.0 * (1.0 - math.cos(2.0 * alpha))
    sd_fine = np.linspace(0.0, 1.0, 200)
    ls_exact = ((1.0 - sd_fine) * (mu1 / 4.0) + sd_fine * (mu2 / 3.0)) * 1e2
    l4 = ax2.plot(sd_fine, ls_exact, ":", color=COLORS["black"], lw=1.2, label=r"Exact Fourier $-\lambda_2$")

    ax.set_xlabel(r"Triadic ratio $\sigma_\Delta$ ($\sigma_1 = 1-\sigma_\Delta,\;\sigma_2 = \sigma_\Delta$)")
    ax.set_ylabel(r"Basin fraction $S_B$", color=COLORS["sync"])
    ax2.set_ylabel(r"Linear stability $-\lambda_2 \times 10^2$", color=COLORS["p2_only"])
    ax.set_ylim(-0.03, 1.18)
    lines = l1 + l2 + l2b + l3 + l4
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper left", ncol=2, fontsize=6.9, frameon=True, framealpha=0.92)
    ax.set_title(r"(a) Conserved Budget: Deeper vs. Smaller", loc="left", fontweight="bold")

    # Panel (b): Additive higher-order coupling s1 = 1.0, s2 in [0, 2.5]
    ax = axes[1]
    m1 = base["completed"] & (base["protocol"] == 1)
    s2_val = base["control_param"][m1]
    ord1 = np.argsort(s2_val)
    s2_val = s2_val[ord1]
    ls1 = base["lin_stab"][m1][ord1]
    sb1 = base["basin_sync"][m1][ord1]
    tw1 = base["basin_twisted"][m1][ord1]
    ot1 = (base["basin_two_cluster"][m1] + base["basin_other"][m1])[ord1]

    ax2b = ax.twinx()
    b1 = ax.plot(s2_val, sb1, "o-", color=COLORS["sync"], label=r"Sync $S_B$")
    b2 = ax.plot(s2_val, tw1, "s--", color=COLORS["twisted"], label=r"Twisted")
    b3 = ax.plot(s2_val, ot1, "d:", color=COLORS["two_cluster"], label=r"Cluster / Other")
    b4 = ax2b.plot(s2_val, ls1 * 1e2, "^-.", color=COLORS["p2_only"], label=r"$-\lambda_2 \times 10^2$")
    ax.set_xlabel(r"Triadic strength $\sigma_2$ (fixed $\sigma_1 = 1.0$)")
    ax.set_ylabel(r"Basin fraction")
    ax2b.set_ylabel(r"$-\lambda_2 \times 10^2$", color=COLORS["p2_only"])
    ax.set_ylim(-0.03, 1.18)
    blines = b1 + b2 + b3 + b4
    ax.legend(blines, [ln.get_label() for ln in blines], loc="upper left", ncol=2, fontsize=7.1, frameon=True, framealpha=0.92)
    ax.set_title(r"(b) Additive Coupling (Sci. Adv. 2024)", loc="left", fontweight="bold")

    # Panel (c): Strict paired-IC convergence & FP32 vs FP64 audit
    ax = axes[2]
    if p_paired.exists():
        pa = dict(np.load(p_paired, allow_pickle=False))
        raw_labels = [str(x) for x in pa["labels"]]
        short_labels = [
            lbl.replace("Ring_", "R: ")
            .replace("SW_", "SW: ")
            .replace("_FP32", " (32b)")
            .replace("_FP64", " (64b)")
            .replace("_", ", ")
            for lbl in raw_labels
        ]
        sync_vals = pa["basin_sync"].astype(float)
        r1_vals = pa["mean_R1"].astype(float)
        flips = pa["paired_flip_frac"].astype(float)
    else:
        audit = dict(np.load(p_audit, allow_pickle=False))
        audit_meta = json.loads(str(audit["metadata_json"].item()))
        done_idx = np.where(audit["completed"])[0]
        short_labels = [
            audit_meta["labels"][i]
            .replace("ring_", "R: ")
            .replace("sw_", "SW: ")
            .replace("_fp32", " (32b)")
            .replace("_fp64", " (64b)")
            .replace("_", ", ")
            for i in done_idx
        ]
        sync_vals = audit["basin_sync"][done_idx].astype(float)
        r1_vals = audit["mean_R1"][done_idx].astype(float)
        flips = None

    y_pos = np.arange(len(short_labels))
    ax.barh(y_pos - 0.17, sync_vals, height=0.34, color=COLORS["sync"], alpha=0.88, label=r"$S_B^{\mathrm{sync}}$")
    ax.barh(y_pos + 0.17, r1_vals, height=0.34, color=COLORS["p1_eq_p2"], alpha=0.85, label=r"$\langle R_1 \rangle$")
    if flips is not None:
        for yi, (sv, rv, fl) in enumerate(zip(sync_vals, r1_vals, flips)):
            x_txt = max(sv, rv) + 0.015
            ax.text(x_txt, yi, f"flip {fl * 100:.2f}%", va="center", fontsize=6.7, color=COLORS["black"])
        ax.set_xlim(0.0, 1.18)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_labels, fontsize=7.3)
    ax.invert_yaxis()
    ax.set_xlabel("Observable (paired initial conditions)")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)
    ax.set_title(r"(c) Paired-IC $\Delta t / T_{\max}$ & FP32–FP64 Audit", loc="left", fontweight="bold")

    fig.tight_layout()
    _save_fig(fig, "fig1_baseline_and_audit")


# =============================================================================
# Figure 2: 1D Rewiring Slices & Empirical Spectral Crossover Inset
# =============================================================================
def plot_fig2_1d_asymmetry_slices() -> None:
    p_file = DATA_DIR / "exp1_1d_slices.npz"
    p_micro = DATA_DIR / "exp7_pinning_microscopics.npz"
    if not p_file.exists():
        print("[Plot] Skipping Fig 2 (exp1 data not yet present).")
        return

    data = dict(np.load(p_file, allow_pickle=False))
    meta = json.loads(str(data["metadata_json"].item()))
    sigma_deltas = sorted(set(np.round(data["sigma_delta"][data["completed"]], 4)))
    if not sigma_deltas:
        return

    n_cols = len(sigma_deltas)
    fig, axes = plt.subplots(2, n_cols, figsize=(3.28 * n_cols, 5.85), sharex=False)
    if n_cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    n_real = max(1, int(meta.get("n_realizations", 1)))
    panel_letters_top = "abcd"
    panel_letters_bot = "efgh"

    for col, sd in enumerate(sigma_deltas):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        mask_sd = data["completed"] & np.isclose(data["sigma_delta"], sd, atol=1e-4)

        for mode_id, (_, label, color, marker, ls) in MODE_STYLES.items():
            m = mask_sd & (data["mode_id"] == mode_id)
            if not np.any(m):
                continue
            p = data["p"][m]
            order = np.argsort(p)
            p = p[order]

            lam_m = data["lin_stab_mean"][m][order]
            lam_sem = data["lin_stab_std"][m][order] / math.sqrt(n_real)
            sb_m = data["basin_sync_mean"][m][order]
            sb_sem = data["basin_sync_std"][m][order] / math.sqrt(n_real)

            ax_top.plot(p, lam_m, linestyle=ls, marker=marker, color=color, label=label, markevery=1)
            ax_top.fill_between(p, lam_m - lam_sem, lam_m + lam_sem, color=color, alpha=0.18, linewidth=0)

            ax_bot.plot(p, sb_m, linestyle=ls, marker=marker, color=color, label=label, markevery=1)
            ax_bot.fill_between(p, np.clip(sb_m - sb_sem, 0.0, 1.0), np.clip(sb_m + sb_sem, 0.0, 1.0), color=color, alpha=0.18, linewidth=0)

        ax_top.set_title(
            rf"({panel_letters_top[col]}) $\sigma_\Delta = {sd:.2f}$ ($\sigma_1={1-sd:.2f},\sigma_2={sd:.2f}$)",
            loc="left",
            fontweight="bold",
            fontsize=9.3,
        )
        ax_bot.set_title(
            rf"({panel_letters_bot[col]}) Basin Stability ($\sigma_\Delta = {sd:.2f}$)",
            loc="left",
            fontweight="bold",
            fontsize=9.3,
        )
        ax_top.set_xlim(-0.02, 1.02)
        ax_bot.set_xlim(-0.02, 1.02)
        ax_top.set_xticklabels([])
        ax_bot.set_xlabel(r"Rewiring probability $p$")
        ax_bot.set_ylim(-0.03, 1.04)
        ax_top.grid(True, alpha=0.22, linestyle=":")
        ax_bot.grid(True, alpha=0.22, linestyle=":")

        if col == 0:
            ax_top.set_ylabel(r"Linear stability $-\lambda_2$")
            ax_bot.set_ylabel(r"Sync basin stability $S_B$")
            ax_top.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.5)
            ax_bot.legend(loc="best", frameon=True, framealpha=0.92, fontsize=7.5)

        # Inset in Panel (b) showing empirical spectral crossover sigma_delta^x(p) vs 1/3 and 3/7
        if col == 1 and p_micro.exists():
            mc = dict(np.load(p_micro, allow_pickle=False))
            if "p_cross_grid" in mc:
                ax_top.set_ylim(-0.01, 0.64)
                ax_in = ax_top.inset_axes([0.17, 0.49, 0.58, 0.45])
                px = mc["p_cross_grid"]
                ax_in.plot(px, mc["ws_cross_sd"], "o-", color=COLORS["p1_only"], ms=2.9, lw=1.1, label="WS")
                ax_in.plot(px, mc["dp_cross_sd"], "D--", color=COLORS["p1_eq_p2"], ms=2.7, lw=1.1, label="DP")
                ax_in.axhline(3.0 / 7.0, color=COLORS["black"], ls=":", lw=0.95, label=r"$3/7$")
                ax_in.axhline(1.0 / 3.0, color="#D55E00", ls="-.", lw=0.9, alpha=0.85, label=r"$1/3$")
                ax_in.set_ylim(0.18, 0.78)
                ax_in.set_xlim(0.0, 1.04)
                ax_in.set_xlabel(r"$p$", fontsize=6.6, labelpad=0.5)
                ax_in.set_ylabel(r"$\sigma_\Delta^\times$", fontsize=6.8, labelpad=1.5)
                ax_in.tick_params(labelsize=6.1)
                ax_in.legend(loc="upper right", fontsize=5.5, ncol=2, frameon=True, borderpad=0.2, handlelength=1.2)
                ax_in.set_facecolor("#FAFAFA")

    fig.tight_layout()
    _save_fig(fig, "fig2_1d_asymmetry_slices")


# =============================================================================
# Figure 3: Attractor Partition, Pareto Loops & Steady-State Phase Profiles
# =============================================================================
def plot_fig3_attractor_pareto() -> None:
    p_file = DATA_DIR / "exp1_1d_slices.npz"
    p_micro = DATA_DIR / "exp7_pinning_microscopics.npz"
    if not p_file.exists():
        print("[Plot] Skipping Fig 3 (exp1 data not yet present).")
        return

    data = dict(np.load(p_file, allow_pickle=False))
    avail_sd = sorted(set(np.round(data["sigma_delta"][data["completed"]], 4)))
    if not avail_sd:
        return

    target_sd = 0.40 if any(abs(x - 0.40) < 1e-3 for x in avail_sd) else avail_sd[len(avail_sd) // 2]
    has_snaps = p_micro.exists()

    if has_snaps:
        fig, axes_grid = plt.subplots(2, 4, figsize=(13.6, 5.85), gridspec_kw={"height_ratios": [1.18, 0.92]})
        axes = axes_grid[0]
        snap_axes = axes_grid[1]
    else:
        fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.4))
        snap_axes = None

    titles = [
        rf"(a) $p_1$ Only ($p_2=0$, $\sigma_\Delta={target_sd:.2f}$)",
        rf"(b) $p_2$ Only ($p_1=0$, $\sigma_\Delta={target_sd:.2f}$)",
        rf"(c) Coupled $p_1=p_2$ ($\sigma_\Delta={target_sd:.2f}$)",
        r"(d) Stability–Basin Trade-Off Plane",
    ]

    mask_sd = data["completed"] & np.isclose(data["sigma_delta"], target_sd, atol=1e-4)
    for mode_id in (0, 1, 2):
        ax = axes[mode_id]
        m = mask_sd & (data["mode_id"] == mode_id)
        if not np.any(m):
            continue
        p = data["p"][m]
        order = np.argsort(p)
        p = p[order]
        s_sync = data["basin_sync_mean"][m][order]
        s_twist = data["basin_twisted_mean"][m][order]
        s_2cl = data["basin_two_cluster_mean"][m][order]
        s_oth = data["basin_other_mean"][m][order]

        ax.stackplot(
            p,
            s_sync,
            s_twist,
            s_2cl,
            s_oth,
            labels=["Full Sync ($q=0$)", "Twisted ($q\\neq 0$)", "Two-Cluster", "Other / Multicluster"],
            colors=[COLORS["sync"], COLORS["twisted"], COLORS["two_cluster"], COLORS["other"]],
            alpha=0.86,
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel(r"Rewiring probability $p$")
        if mode_id == 0:
            ax.set_ylabel("Attractor basin partition")
            ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)
        ax.set_title(titles[mode_id], loc="left", fontweight="bold", fontsize=9.2)

    ax_p = axes[3]
    for mode_id, (_, label, color, marker, ls) in MODE_STYLES.items():
        m = mask_sd & (data["mode_id"] == mode_id)
        if not np.any(m):
            continue
        p = data["p"][m]
        order = np.argsort(p)
        lam = data["lin_stab_mean"][m][order]
        sb = data["basin_sync_mean"][m][order]
        ax_p.plot(lam, sb, linestyle=ls, marker=marker, color=color, label=label)
        if len(lam) >= 4:
            mid = len(lam) // 2
            ax_p.annotate(
                "",
                xy=(lam[mid], sb[mid]),
                xytext=(lam[mid - 1], sb[mid - 1]),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.4),
            )

    ax_p.set_xlabel(r"Local linear stability $-\lambda_2$")
    ax_p.set_ylabel(r"Global sync basin $S_B$")
    ax_p.set_ylim(-0.03, 1.04)
    ax_p.grid(True, alpha=0.25, linestyle=":")
    ax_p.legend(loc="best", frameon=True, framealpha=0.9, fontsize=7.5)
    ax_p.set_title(titles[3], loc="left", fontweight="bold", fontsize=9.2)

    # Bottom row: 4 representative steady-state phase profiles theta_j / pi vs ring index j
    if snap_axes is not None:
        mc = dict(np.load(p_micro, allow_pickle=False))
        snap_specs = [
            ("snap_sync", r"(e) Full Sync ($q=0,\;R_1=1.00$)", COLORS["sync"]),
            ("snap_twisted", r"(f) Twisted Wave ($q\neq 0,\;R_q=1.00$)", COLORS["twisted"]),
            ("snap_2cl", r"(g) $\pi$-Pinned Two-Cluster ($R_2>0.99$)", COLORS["two_cluster"]),
            ("snap_multi", r"(h) Multicluster Fixed Point ($p_2=0.30$)", COLORS["other"]),
        ]
        for s_idx, (s_key, s_title, s_col) in enumerate(snap_specs):
            ax_s = snap_axes[s_idx]
            th_vec = np.asarray(mc[s_key], dtype=float)
            j_idx = np.arange(len(th_vec))
            # Center relative to circular mean of majority for visual clarity (except twisted wave)
            if s_key != "snap_twisted":
                psi0 = math.atan2(float(np.mean(np.sin(th_vec))), float(np.mean(np.cos(th_vec))))
                y_pi = np.arctan2(np.sin(th_vec - psi0), np.cos(th_vec - psi0)) / math.pi
            else:
                y_pi = np.arctan2(np.sin(th_vec), np.cos(th_vec)) / math.pi

            if s_key == "snap_2cl":
                pinned_m = np.abs(y_pi) > 0.5
                ax_s.scatter(j_idx[~pinned_m], y_pi[~pinned_m], s=13, color=COLORS["sync"], alpha=0.85, label="Bulk $0$")
                ax_s.scatter(j_idx[pinned_m], y_pi[pinned_m], s=24, marker="D", color=COLORS["two_cluster"], zorder=4, label=r"$\pi$-pinned")
                ax_s.legend(loc="center right", fontsize=6.8, frameon=True)
            else:
                ax_s.scatter(j_idx, y_pi, s=14, color=s_col, alpha=0.9)

            ax_s.axhline(0.0, color=COLORS["black"], ls=":", lw=0.7, alpha=0.45)
            ax_s.set_ylim(-1.12, 1.12)
            ax_s.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
            ax_s.set_yticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$+\pi/2$", r"$+\pi$"])
            ax_s.set_xlim(-1, len(th_vec))
            ax_s.set_xlabel(r"Oscillator ring index $j$")
            if s_idx == 0:
                ax_s.set_ylabel(r"Steady phase $\theta_j^*$")
            ax_s.grid(True, alpha=0.22, linestyle=":")
            ax_s.set_title(s_title, loc="left", fontweight="bold", fontsize=9.0)

    fig.tight_layout()
    _save_fig(fig, "fig3_attractor_pareto")


# =============================================================================
# Figure 4: High-Res 15x15 2D Phase Diagram with Explicit Sampling Grid
# =============================================================================
def plot_fig4_2d_phase_diagram() -> None:
    p_hr = DATA_DIR / "exp5_2d_highres.npz"
    p_file = DATA_DIR / "exp2_2d_phase.npz"
    if p_hr.exists():
        d_hr = dict(np.load(p_hr, allow_pickle=False))
        if np.all(d_hr["completed"]):
            p_file = p_hr
    if not p_file.exists():
        print("[Plot] Skipping Fig 4 (exp2 data not yet present).")
        return

    data = dict(np.load(p_file, allow_pickle=False))
    meta = json.loads(str(data["metadata_json"].item()))
    axis = np.array(meta["axis"], dtype=np.float64)
    n_ax = len(axis)
    sd = float(meta.get("sigma_delta", 0.50))

    if not np.any(data["completed"]):
        return

    Z_lam = np.full((n_ax, n_ax), np.nan)
    Z_sync = np.full((n_ax, n_ax), np.nan)
    Z_twist = np.full((n_ax, n_ax), np.nan)
    Z_2cl = np.full((n_ax, n_ax), np.nan)
    Z_oth = np.full((n_ax, n_ax), np.nan)

    for idx in np.where(data["completed"])[0]:
        i1 = int(data["i_p1"][idx])
        i2 = int(data["i_p2"][idx])
        Z_lam[i2, i1] = data["lin_stab_mean"][idx]
        Z_sync[i2, i1] = data["basin_sync_mean"][idx]
        Z_twist[i2, i1] = data["basin_twisted_mean"][idx]
        Z_2cl[i2, i1] = data["basin_two_cluster_mean"][idx]
        Z_oth[i2, i1] = data["basin_other_mean"][idx]

    P1, P2 = np.meshgrid(axis, axis)
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.9), sharex=True, sharey=True)

    panels = [
        (
            axes[0, 0],
            Z_lam,
            "viridis",
            rf"(a) Linear Stability $-\lambda_2(p_1, p_2)$ ($\sigma_\Delta={sd:.2f}$)",
            r"$-\lambda_2$",
            [0.08, 0.16, 0.24, 0.32],
        ),
        (
            axes[0, 1],
            Z_sync,
            "cividis",
            r"(b) Global Sync Basin $S_B^{\mathrm{sync}}(p_1, p_2)$",
            r"$S_B^{\mathrm{sync}}$",
            [0.15, 0.30, 0.45, 0.58],
        ),
        (
            axes[1, 0],
            Z_2cl,
            "magma",
            r"(c) Two-Cluster Basin $S_B^{\mathrm{2\text{-}clust}}(p_1, p_2)$",
            r"$S_B^{\mathrm{2\text{-}clust}}$",
            [0.15, 0.35, 0.55],
        ),
        (
            axes[1, 1],
            Z_oth,
            "plasma",
            r"(d) Multicluster / Disordered Basin $S_B^{\mathrm{other}}(p_1, p_2)$",
            r"$S_B^{\mathrm{other}}$",
            [0.25, 0.50, 0.75, 0.90],
        ),
    ]

    for ax, Z, cmap, title, cbar_lbl, c_levels in panels:
        shading_mode = "gouraud" if np.all(np.isfinite(Z)) else "auto"
        pcm = ax.pcolormesh(P1, P2, Z, shading=shading_mode, cmap=cmap)
        # Overlay actual 15x15 non-uniform evaluation grid points
        ax.scatter(
            P1.ravel(),
            P2.ravel(),
            s=5.5,
            facecolors="white",
            edgecolors="#111111",
            linewidths=0.28,
            alpha=0.46,
            zorder=4,
        )
        if np.all(np.isfinite(Z)):
            zmin, zmax = float(np.nanmin(Z)), float(np.nanmax(Z))
            valid_lvls = [lv for lv in c_levels if zmin + 0.02 < lv < zmax - 0.02]
            if valid_lvls:
                cs = ax.contour(P1, P2, Z, levels=valid_lvls, colors="white", linewidths=0.82, alpha=0.85, zorder=5)
                ax.clabel(cs, inline=True, fontsize=7.4, fmt="%.2f")
        ax.plot([0, 1], [0, 1], "--", color="white", lw=0.9, alpha=0.65, zorder=5)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        cb = fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(cbar_lbl)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9.4)

    if np.all(np.isfinite(Z_twist)) and float(np.nanmax(Z_twist)) > 0.18:
        cs_tw = axes[0, 1].contour(
            P1, P2, Z_twist, levels=[0.15], colors=[COLORS["twisted"]], linestyles=":", linewidths=1.5, zorder=6
        )
        axes[0, 1].clabel(cs_tw, inline=True, fontsize=7.2, fmt={0.15: "Twist=0.15"})

    for ax in axes[1, :]:
        ax.set_xlabel(r"Pairwise rewiring probability $p_1$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Triadic rewiring probability $p_2$")

    fig.tight_layout()
    _save_fig(fig, "fig4_2d_phase_diagram")


# =============================================================================
# Figure 5: Structural Robustness & Spectrum-Matched Asymmetric Control
# =============================================================================
def plot_fig5_robustness_and_mechanism() -> None:
    p_file = DATA_DIR / "exp3_robustness.npz"
    p_match = DATA_DIR / "exp7_matched_asym.npz"
    if not p_file.exists():
        print("[Plot] Skipping Fig 5 (exp3 data not yet present).")
        return

    data = dict(np.load(p_file, allow_pickle=False))
    if not np.any(data["completed"]):
        return

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.5), sharex=True)

    def _plot_variant(ax, vid: int, field: str, ls_override=None, alpha=1.0, prefix="", scale=1.0):
        for mode_id, (_, mlabel, color, marker, ls) in MODE_STYLES.items():
            m = data["completed"] & (data["variant_id"] == vid) & (data["mode_id"] == mode_id)
            if not np.any(m):
                continue
            p = data["p"][m]
            order = np.argsort(p)
            y = data[field][m][order] * scale
            ax.plot(
                p[order],
                y,
                linestyle=ls_override if ls_override else ls,
                marker=marker,
                color=color,
                alpha=alpha,
                label=f"{prefix}{mlabel}",
            )

    # Panel (a): Finite-size check S_B (N=83 solid vs N=167 open/dotted)
    ax = axes[0, 0]
    _plot_variant(ax, 0, "basin_sync_mean", prefix="N=83: ")
    for mode_id, (_, mlabel, color, marker, _) in MODE_STYLES.items():
        m = data["completed"] & (data["variant_id"] == 1) & (data["mode_id"] == mode_id)
        if not np.any(m):
            continue
        p = data["p"][m]
        order = np.argsort(p)
        ax.plot(
            p[order],
            data["basin_sync_mean"][m][order],
            linestyle=":",
            marker=marker,
            markerfacecolor="none",
            color=color,
            label=f"N=167: {mlabel}",
        )
    ax.set_ylabel(r"Sync basin $S_B$")
    ax.set_ylim(-0.03, 1.04)
    ax.grid(True, alpha=0.22, linestyle=":")
    ax.legend(loc="best", fontsize=7.0, ncol=2, frameon=True)
    ax.set_title(r"(a) Finite-Size Check ($N=83$ vs. $N=167$)", loc="left", fontweight="bold")

    # Panel (b): Interaction range r=3 vs r=2
    ax = axes[0, 1]
    _plot_variant(ax, 2, "basin_sync_mean", prefix="r=3: ")
    for mode_id, (_, _, color, _, _) in MODE_STYLES.items():
        m = data["completed"] & (data["variant_id"] == 0) & (data["mode_id"] == mode_id)
        if np.any(m):
            p = data["p"][m]
            order = np.argsort(p)
            ax.plot(p[order], data["basin_sync_mean"][m][order], linestyle=":", color=color, alpha=0.45)
    ax.set_ylabel(r"Sync basin $S_B$ (solid $r=3$, dotted $r=2$)")
    ax.set_ylim(-0.03, 1.04)
    ax.grid(True, alpha=0.22, linestyle=":")
    ax.legend(loc="best", fontsize=7.5, frameon=True)
    ax.set_title(r"(b) Denser Hypergraphs ($r=3,\;k_1=6,k_2=9$)", loc="left", fontweight="bold")

    # Load 2x spectrum-matched asymmetric data if available
    ma_data = dict(np.load(p_match, allow_pickle=False)) if p_match.exists() else None

    for panel_idx, (ax_cur, field, ylabel, ylim, ptitle) in enumerate([
        (
            axes[1, 0],
            "lin_stab_mean",
            r"Linear stability $-\lambda_2$",
            (-0.01, 0.44),
            r"(c) Linear Spectrum: Exact Match under $2\times$ Asym",
        ),
        (
            axes[1, 1],
            "basin_sync_mean",
            r"Sync basin $S_B$",
            (-0.03, 1.05),
            r"(d) Harmonic Control: Identical $J$, Opposite $S_B$",
        ),
    ]):
        for mode_id, (_, _, color, marker, _) in MODE_STYLES.items():
            # 1. Canonical symmetric (solid, filled marker)
            m_sym = data["completed"] & (data["variant_id"] == 0) & (data["mode_id"] == mode_id)
            if np.any(m_sym):
                p = data["p"][m_sym]
                ord_p = np.argsort(p)
                ax_cur.plot(p[ord_p], data[field][m_sym][ord_p], linestyle="-", marker=marker, color=color, lw=1.65)

            # 2. Spectrum-matched 2x asymmetric (dashed, open marker)
            if ma_data is not None and np.any(ma_data["completed"]):
                m_ma = ma_data["completed"] & (ma_data["mode_id"] == mode_id)
                if np.any(m_ma):
                    pm = ma_data["p"][m_ma]
                    ord_m = np.argsort(pm)
                    ax_cur.plot(
                        pm[ord_m],
                        ma_data[field][m_ma][ord_m],
                        linestyle="--",
                        marker=marker,
                        markerfacecolor="white",
                        markeredgewidth=1.15,
                        color=color,
                        lw=1.45,
                    )

            # 3. Unscaled 1x asymmetric (dotted, light alpha)
            m_as1 = data["completed"] & (data["variant_id"] == 3) & (data["mode_id"] == mode_id)
            if np.any(m_as1):
                pa1 = data["p"][m_as1]
                ord_a1 = np.argsort(pa1)
                ax_cur.plot(
                    pa1[ord_a1],
                    data[field][m_as1][ord_a1],
                    linestyle=":",
                    marker=marker,
                    markerfacecolor="none",
                    color=color,
                    alpha=0.58,
                    lw=1.2,
                )

        ax_cur.set_xlabel(r"Rewiring probability $p$")
        ax_cur.set_ylabel(ylabel)
        ax_cur.set_ylim(*ylim)
        ax_cur.grid(True, alpha=0.22, linestyle=":")
        ax_cur.set_title(ptitle, loc="left", fontweight="bold", fontsize=9.4)

        # Compact 6-entry structured legend (3 colors + 3 coupling styles)
        leg_handles = [
            Line2D([0], [0], color=COLORS["p1_only"], marker="o", lw=1.5, label=r"$p_1$ only"),
            Line2D([0], [0], color=COLORS["p2_only"], marker="s", lw=1.5, label=r"$p_2$ only"),
            Line2D([0], [0], color=COLORS["p1_eq_p2"], marker="^", lw=1.5, label=r"$p_1=p_2$"),
            Line2D([0], [0], color=COLORS["black"], ls="-", lw=1.6, label=r"Sym $\sin(\theta_j+\theta_l-2\theta_i)$"),
            Line2D([0], [0], color=COLORS["black"], ls="--", marker="o", mfc="white", lw=1.4, label=r"Matched $2\sin(2\theta_j-\theta_l-\theta_i)$"),
            Line2D([0], [0], color=COLORS["black"], ls=":", alpha=0.65, lw=1.2, label=r"Unscaled $\sin(2\theta_j-\theta_l-\theta_i)$"),
        ]
        loc_str = "upper left" if panel_idx == 0 else "center right"
        ax_cur.legend(handles=leg_handles, loc=loc_str, fontsize=6.7, ncol=2 if panel_idx == 0 else 1, frameon=True, framealpha=0.92)

    fig.tight_layout()
    _save_fig(fig, "fig5_robustness_and_mechanism")


# =============================================================================
# Figure 6: Degree-Preserving Rewiring, Matched Atlas & Scaling up to N=503
# =============================================================================
def plot_fig6_degree_preserving_and_fss() -> None:
    p_dp = DATA_DIR / "exp4_degree_preserving.npz"
    p_at = DATA_DIR / "exp5_cpu_spectral_atlas.npz"
    p_fs = DATA_DIR / "exp5_fss_scaling.npz"
    p_fs_lg = DATA_DIR / "exp7_large_fss.npz"
    if not (p_dp.exists() or p_at.exists() or p_fs.exists()):
        print("[Plot] Skipping Fig 6 (exp4/exp5 data not yet present).")
        return

    fig, axes = plt.subplots(2, 2, figsize=(10.7, 7.8))

    if p_dp.exists():
        dp = dict(np.load(p_dp, allow_pickle=False))
        dp_meta = json.loads(str(dp["metadata_json"].item()))
        n_real = max(1, int(dp_meta.get("n_realizations", 16)))

        for col, (sd, panel_tag) in enumerate([(0.25, "(a)"), (0.40, "(b)")]):
            ax = axes[0, col]
            msd = dp["completed"] & np.isclose(dp["sigma_delta"], sd, atol=1e-4)
            for mode_id, (_, mlabel, color, marker, _) in MODE_STYLES.items():
                m_dp = msd & (dp["rewire_id"] == 1) & (dp["mode_id"] == mode_id)
                if np.any(m_dp):
                    p = dp["p"][m_dp]
                    ord_p = np.argsort(p)
                    y = dp["basin_sync_mean"][m_dp][ord_p]
                    sem = dp["basin_sync_std"][m_dp][ord_p] / math.sqrt(n_real)
                    ax.plot(p[ord_p], y, linestyle="-", marker=marker, color=color, label=f"DP: {mlabel}")
                    ax.fill_between(p[ord_p], np.clip(y - sem, 0, 1), np.clip(y + sem, 0, 1), color=color, alpha=0.15, lw=0)

                m_ws = msd & (dp["rewire_id"] == 0) & (dp["mode_id"] == mode_id)
                if np.any(m_ws):
                    p = dp["p"][m_ws]
                    ord_p = np.argsort(p)
                    y = dp["basin_sync_mean"][m_ws][ord_p]
                    ax.plot(
                        p[ord_p],
                        y,
                        linestyle=":",
                        marker=marker,
                        markerfacecolor="none",
                        color=color,
                        alpha=0.85,
                        label=f"WS: {mlabel}",
                    )

            ax.set_xlabel(r"Rewiring parameter $p$")
            ax.set_ylabel(r"Sync basin stability $S_B$")
            ax.set_ylim(-0.03, 1.06)
            ax.grid(True, alpha=0.22, linestyle=":")
            ax.legend(loc="best", fontsize=6.8, ncol=2, frameon=True, framealpha=0.9)
            ax.set_title(
                rf"{panel_tag} Degree-Preserving vs. WS ($\sigma_\Delta={sd:.2f}$)",
                loc="left",
                fontweight="bold",
            )

    # Panel (c): 31x31 Pinning Density & Spectral Contours AT MATCHED sigma_delta = 0.25
    ax_c = axes[1, 0]
    if p_at.exists():
        at = dict(np.load(p_at, allow_pickle=False))
        at_meta = json.loads(str(at["metadata_json"].item()))
        axis = np.array(at_meta["axis"], dtype=np.float64)
        n_ax = len(axis)
        Z_pin = np.full((n_ax, n_ax), np.nan)
        Z_lam = np.full((n_ax, n_ax), np.nan)
        for idx in np.where(at["completed"])[0]:
            i1 = int(at["i_p1"][idx])
            i2 = int(at["i_p2"][idx])
            Z_pin[i2, i1] = at["ws_pin_frac_025"][idx] * 100.0
            Z_lam[i2, i1] = at["ws_lam2_025"][idx]
        P1, P2 = np.meshgrid(axis, axis)
        sh = "gouraud" if np.all(np.isfinite(Z_pin)) else "auto"
        pcm = ax_c.pcolormesh(P1, P2, Z_pin, shading=sh, cmap="magma")
        if np.all(np.isfinite(Z_lam)):
            cs = ax_c.contour(
                P1, P2, Z_lam, levels=[0.06, 0.14, 0.22], colors="white", linewidths=0.85, alpha=0.90
            )
            ax_c.clabel(cs, inline=True, fontsize=7.0, fmt=r"$-\lambda_2^{\mathrm{WS}}=%.2f$")
        ax_c.plot([0, 1], [0, 1], "--", color="white", lw=0.85, alpha=0.6)
        ax_c.set_xlim(0.0, 1.0)
        ax_c.set_ylim(0.0, 1.0)
        cb = fig.colorbar(pcm, ax=ax_c, fraction=0.046, pad=0.04)
        cb.set_label(r"WS $\pi$-pinnable nodes $\langle f_{\mathrm{pin}}\rangle$ (%)")
        ax_c.set_xlabel(r"Pairwise rewiring probability $p_1$")
        ax_c.set_ylabel(r"Triadic rewiring probability $p_2$")
        ax_c.set_title(r"(c) Pinning Density & Spectrum ($\sigma_\Delta=0.25$)", loc="left", fontweight="bold")

    # Panel (d): Finite-Size Scaling extended up to N = 503 with empirical fits
    ax_d = axes[1, 1]
    if p_fs.exists():
        fs = dict(np.load(p_fs, allow_pickle=False))
        fs_meta = json.loads(str(fs["metadata_json"].item()))
        n_real_fs = max(1, int(fs_meta.get("n_realizations", 16)))
        fs_lg = dict(np.load(p_fs_lg, allow_pickle=False)) if p_fs_lg.exists() else None

        reg_styles = {
            3: (r"DP $p_1=0.60, p_2=0$", "#009E73", "D", "-"),
            1: (r"WS $p_1=0.15, p_2=0$ (peak)", "#0072B2", "o", "-"),
            0: (r"Ring $p_1=p_2=0$", "#E69F00", "s", "--"),
            4: (r"WS $p_1=0, p_2=0.15$", "#D55E00", "^", "-."),
            2: (r"WS $p_1=0.60, p_2=0$ (starved)", "#CC79A7", "v", ":"),
        }
        m_sd = fs["completed"] & np.isclose(fs["sigma_delta"], 0.25, atol=1e-4)
        max_n_seen = 251

        for reg_id, (lbl, col_c, mk, lstyle) in reg_styles.items():
            mr = m_sd & (fs["regime_id"] == reg_id)
            if not np.any(mr):
                continue
            n_list = list(fs["N_val"][mr].astype(int))
            y_list = list(fs["basin_sync_mean"][mr].astype(float))
            sem_list = list((fs["basin_sync_std"][mr] / math.sqrt(n_real_fs)).astype(float))

            if fs_lg is not None and np.any(fs_lg["completed"]):
                mlg = fs_lg["completed"] & (fs_lg["regime_id"] == reg_id)
                for idx_l in np.where(mlg)[0]:
                    n_list.append(int(fs_lg["N_val"][idx_l]))
                    y_list.append(float(fs_lg["basin_sync_mean"][idx_l]))
                    sem_list.append(float(fs_lg["basin_sync_std"][idx_l]) / math.sqrt(12.0))

            ord_n = np.argsort(n_list)
            n_arr = np.array(n_list)[ord_n]
            y_arr = np.array(y_list)[ord_n]
            sem_arr = np.array(sem_list)[ord_n]
            max_n_seen = max(max_n_seen, int(np.max(n_arr)))

            ax_d.plot(n_arr, y_arr, linestyle=lstyle, marker=mk, color=col_c, label=lbl)
            ax_d.fill_between(n_arr, np.clip(y_arr - sem_arr, 0, 1), np.clip(y_arr + sem_arr, 0, 1), color=col_c, alpha=0.16, lw=0)

            # Overlay quantitative exponential fit on starved WS (reg_id == 2)
            if reg_id == 2 and len(n_arr) >= 5:
                try:
                    popt, _ = curve_fit(lambda x, a, b: a * np.exp(-b * x), n_arr, y_arr, p0=[1.1, 0.01], maxfev=5000)
                    nf = np.linspace(41.0, float(np.max(n_arr)), 150)
                    ax_d.plot(nf, popt[0] * np.exp(-popt[1] * nf), "-", color=col_c, lw=0.9, alpha=0.55)
                except Exception:
                    pass

        ax_d.set_xlabel(r"System size $N$ ($\sigma_\Delta = 0.25$)")
        ax_d.set_ylabel(r"Sync basin stability $S_B(N)$")
        ax_d.set_ylim(-0.03, 1.05)
        xticks = [41, 83, 167, 251, 379, 503] if max_n_seen > 300 else [41, 83, 127, 167, 251]
        ax_d.set_xticks(xticks)
        ax_d.grid(True, alpha=0.22, linestyle=":")
        ax_d.legend(loc="center right", fontsize=7.0, frameon=True, framealpha=0.92)
        ax_d.set_title(rf"(d) Finite-Size Scaling ($N=41\to {max_n_seen}$)", loc="left", fontweight="bold")

    fig.tight_layout()
    _save_fig(fig, "fig6_degree_preserving_and_fss")


# =============================================================================
# Figure 7: Quenched Frequency Disorder, Strict Zero-Defect Unison & Defect Count
# =============================================================================
def plot_fig7_heterogeneous_freq() -> None:
    p_hf = DATA_DIR / "exp6_heterogeneous_freq.npz"
    p_uni = DATA_DIR / "exp7_unison_het_freq.npz"
    if not p_hf.exists():
        print("[Plot] Skipping Fig 7 (exp6 data not yet present).")
        return

    hf = dict(np.load(p_hf, allow_pickle=False))
    if not np.any(hf["completed"]):
        return
    hf_meta = json.loads(str(hf["metadata_json"].item()))
    n_real = max(1, int(hf_meta.get("n_realizations", 16)))
    uni = dict(np.load(p_uni, allow_pickle=False)) if (p_uni.exists() and np.any(np.load(p_uni)["completed"])) else None

    reg_styles = {
        3: (r"DP $p_1=0.60, p_2=0$", "#009E73", "D", "-"),
        1: (r"WS $p_1=0.20, p_2=0$ (peak)", "#0072B2", "o", "-"),
        2: (r"WS $p_1=0.60, p_2=0$ (starved)", "#CC79A7", "v", ":"),
        4: (r"WS $p_1=0, p_2=0.20$", "#D55E00", "^", "-."),
        0: (r"Ring $p_1=p_2=0$", "#E69F00", "s", "--"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.3))

    src = uni if uni is not None else hf
    y_field = "strict_unison_mean" if uni is not None else "basin_locked_sync_mean"
    s_field = "strict_unison_std" if uni is not None else "basin_locked_sync_std"
    y_lbl = r"Zero-defect unison basin $S_B^{\mathrm{unison}}$" if uni is not None else r"Phase-locked sync basin $S_B^{\mathrm{locked}}$"

    for col, (sd, ptag) in enumerate([(0.25, "(a)"), (0.40, "(b)")]):
        ax = axes[0, col]
        msd = src["completed"] & np.isclose(src["sigma_delta"], sd, atol=1e-4)
        for reg_id, (lbl, col_c, mk, lstyle) in reg_styles.items():
            mr = msd & (src["regime_id"] == reg_id)
            if not np.any(mr):
                continue
            g = src["gamma"][mr]
            ord_g = np.argsort(g)
            g = g[ord_g]
            y = src[y_field][mr][ord_g]
            sem = src[s_field][mr][ord_g] / math.sqrt(n_real)
            ax.plot(g, y, linestyle=lstyle, marker=mk, color=col_c, label=lbl)
            ax.fill_between(g, np.clip(y - sem, 0, 1), np.clip(y + sem, 0, 1), color=col_c, alpha=0.15, lw=0)

        ax.set_xlabel(r"Natural frequency spread $\gamma$ [$\omega_i \sim \mathcal{N}(0,\gamma^2)$]")
        ax.set_ylabel(y_lbl)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(True, alpha=0.22, linestyle=":")
        if col == 0:
            ax.legend(loc="center left", fontsize=7.0, frameon=True, framealpha=0.92)
        else:
            ax.axvline(0.0533, color=COLORS["black"], linestyle=":", lw=1.2, alpha=0.75)
            ax.text(0.056, 0.98, r"$|\omega_{\mathrm{esc}}^{(\pi)}|\approx 0.053$", va="top", fontsize=7.5, color=COLORS["black"])
        ax.set_title(
            rf"{ptag} Strict Zero-Defect Unison ($\sigma_\Delta={sd:.2f}$)",
            loc="left",
            fontweight="bold",
        )

    # Panel (c): Empirical antiphase defect count <n_pi>(gamma) vs Gaussian saddle-node unpinning theory
    ax_c = axes[1, 0]
    if uni is not None:
        msd40 = uni["completed"] & np.isclose(uni["sigma_delta"], 0.40, atol=1e-4)
        for reg_id in (3, 2):
            lbl, col_c, mk, lstyle = reg_styles[reg_id]
            mr = msd40 & (uni["regime_id"] == reg_id)
            if not np.any(mr):
                continue
            g = uni["gamma"][mr]
            ord_g = np.argsort(g)
            g = g[ord_g]
            npi = uni["mean_n_pi_locked"][mr][ord_g]
            valid = np.isfinite(npi)
            ax_c.plot(g[valid], npi[valid], linestyle=lstyle, marker=mk, color=col_c, label=lbl)

            if reg_id == 3 and np.any(valid):
                n0 = float(npi[valid][0])
                gf = np.linspace(1e-4, 0.20, 200)
                n_th = n0 * erf(0.0533 / (math.sqrt(2.0) * gf))
                ax_c.plot(
                    gf,
                    n_th,
                    "--",
                    color=COLORS["black"],
                    lw=1.35,
                    label=r"Gaussian theory $n_0\,\mathrm{erf}\!\left(\frac{|\omega_{\mathrm{esc}}^{(\pi)}|}{\sqrt{2}\gamma}\right)$",
                )
        ax_c.axvline(0.0533, color=COLORS["black"], linestyle=":", lw=1.1, alpha=0.7)
        ax_c.set_xlabel(r"Natural frequency spread $\gamma$ ($\sigma_\Delta=0.40$)")
        ax_c.set_ylabel(r"Mean antiphase defects $\langle n_\pi \rangle$")
        ax_c.grid(True, alpha=0.22, linestyle=":")
        ax_c.legend(loc="upper right", fontsize=6.9, frameon=True, framealpha=0.92)
        ax_c.set_title(r"(c) $\pi$-Defect Annihilation vs. Gaussian Theory", loc="left", fontweight="bold")

    # Panel (d): Mean order parameter <R_1>(gamma) vs pseudoinverse linear-response theory at sd=0.25
    ax_d = axes[1, 1]
    msd25 = hf["completed"] & np.isclose(hf["sigma_delta"], 0.25, atol=1e-4)
    for reg_id, (lbl, col_c, mk, lstyle) in reg_styles.items():
        mr = msd25 & (hf["regime_id"] == reg_id)
        if not np.any(mr):
            continue
        g = hf["gamma"][mr]
        ord_g = np.argsort(g)
        g = g[ord_g]
        r1 = hf["mean_R1"][mr][ord_g]
        ax_d.plot(g, r1, linestyle=lstyle, marker=mk, color=col_c, label=lbl)
        if reg_id == 3 and len(g) > 1:
            inv_sq = float(np.nanmean(hf["inv_lam_sq_sum_mean"][mr]))
            g_fine = np.linspace(0.0, float(np.max(g)), 100)
            r1_lin = np.clip(1.0 - 0.5 * (g_fine ** 2) * inv_sq, 0.0, 1.0)
            ax_d.plot(g_fine, r1_lin, ":", color=COLORS["black"], lw=1.35, label=r"Linear theory $1-\frac{\gamma^2}{2N}\mathrm{Tr}(J^{+2})$")

    ax_d.set_xlabel(r"Natural frequency spread $\gamma$ ($\sigma_\Delta=0.25$)")
    ax_d.set_ylabel(r"Ensemble order parameter $\langle R_1 \rangle$")
    ax_d.set_ylim(-0.03, 1.05)
    ax_d.grid(True, alpha=0.22, linestyle=":")
    ax_d.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.92)
    ax_d.set_title(r"(d) Coherence $\langle R_1\rangle$ & Pseudoinverse Dispersion", loc="left", fontweight="bold")

    fig.tight_layout()
    _save_fig(fig, "fig7_heterogeneous_freq")


# =============================================================================
# Figure 8 (NEW): Microscopic Pi-Pinning Theory, Local-Degree Control & Full Spectrum
# =============================================================================
def plot_fig8_microscopic_pinning_theory() -> None:
    p_loc = DATA_DIR / "exp7_local_deg_norm.npz"
    p_mic = DATA_DIR / "exp7_pinning_microscopics.npz"
    p_dp = DATA_DIR / "exp4_degree_preserving.npz"
    if not (p_loc.exists() and p_mic.exists()):
        print("[Plot] Skipping Fig 8 (exp7 microscopic/locnorm controls not yet present).")
        return

    loc = dict(np.load(p_loc, allow_pickle=False))
    mic = dict(np.load(p_mic, allow_pickle=False))
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.6))

    # -------------------------------------------------------------------------
    # Panel (a): Single-node effective potential U(theta) & local escape barrier
    # -------------------------------------------------------------------------
    ax_a = axes[0, 0]
    th = np.linspace(-math.pi, math.pi, 500)

    # U_i(theta) = -c1*k1*(cos(theta)-1) - 0.5*c2*k2*(cos(2*theta)-1)
    def pot(theta_arr, sd_val, k1_i, k2_i):
        g1 = (1.0 - sd_val) * (k1_i / 4.0)
        g2 = sd_val * (k2_i / 3.0)
        return -g1 * (np.cos(theta_arr) - 1.0) - 0.5 * g2 * (np.cos(2.0 * theta_arr) - 1.0)

    u_dp25 = pot(th, 0.25, 4.0, 3.0)
    u_st25 = pot(th, 0.25, 1.0, 3.0)
    u_dp40 = pot(th, 0.40, 4.0, 3.0)

    ax_a.plot(th / math.pi, u_dp25, "-", color="#009E73", lw=1.7, label=r"Regular $(4,3)$, $\sigma_\Delta=0.25$ (no $\pi$-well)")
    ax_a.plot(th / math.pi, u_dp40, "--", color="#0072B2", lw=1.7, label=r"Regular $(4,3)$, $\sigma_\Delta=0.40$ (shallow $\pi$-well)")
    ax_a.plot(th / math.pi, u_st25, "-.", color="#CC79A7", lw=1.75, label=r"Starved $(1,3)$, $\sigma_\Delta=0.25$ (deep $\pi$-trap)")

    # Mark unstable saddles theta_s = +- (pi - arccos(0.75)) for regular sd=0.40
    phi_s = math.acos(0.60 / 0.80)  # 0.7227 rad
    th_s = math.pi - phi_s
    u_sad = float(pot(np.array([th_s]), 0.40, 4.0, 3.0)[0])
    u_pi40 = float(pot(np.array([math.pi]), 0.40, 4.0, 3.0)[0])
    ax_a.plot([th_s / math.pi, -th_s / math.pi], [u_sad, u_sad], "o", color="#D55E00", ms=4.8, zorder=5, label=r"Adjacent saddles $\pm(\pi-\phi_s)$")
    ax_a.plot([1.0, -1.0], [u_pi40, u_pi40], "s", color="#0072B2", ms=4.5, zorder=5)

    # Inset showing local restoring torque tau(phi) on phi = theta - pi in [0, pi] for (4,3), sd=0.40
    ax_in = ax_a.inset_axes([0.25, 0.21, 0.50, 0.34])
    phi = np.linspace(0.0, math.pi, 300)
    tau_pi = 0.40 * np.sin(2.0 * phi) - 0.60 * np.sin(phi)
    ax_in.plot(phi, tau_pi, "-", color="#0072B2", lw=1.25)
    ax_in.axhline(0.0, color=COLORS["black"], ls=":", lw=0.7)
    ax_in.axvline(phi_s, color="#D55E00", ls="--", lw=0.95)
    ax_in.axvspan(0.0, phi_s, color="#0072B2", alpha=0.12)
    ax_in.set_xlim(0.0, math.pi)
    ax_in.set_ylim(-0.92, 0.16)
    ax_in.set_xticks([0.0, phi_s, math.pi])
    ax_in.set_xticklabels([r"$0$", r"$\phi_s$", r"$\pi$"], fontsize=6.5)
    ax_in.tick_params(axis="y", labelsize=6.2)
    ax_in.text(0.08, 0.065, r"$|\omega_{\mathrm{esc}}^{(\pi)}|=0.053$", fontsize=6.0, color=COLORS["black"])
    ax_in.set_facecolor("#FAFAFA")

    ax_a.set_xlim(-1.0, 1.0)
    ax_a.set_ylim(-0.08, 2.22)
    ax_a.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_a.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$+\pi/2$", r"$+\pi$"])
    ax_a.set_xlabel(r"Oscillator phase $\theta_i$ (frozen bulk $\theta_j = 0$)")
    ax_a.set_ylabel(r"Effective potential $U_i(\theta_i) - U_i(0)$")
    ax_a.grid(True, alpha=0.22, linestyle=":")
    ax_a.legend(loc="upper center", fontsize=6.8, frameon=True, framealpha=0.92)
    ax_a.set_title(r"(a) Single-Node Potential & Saddle-Node Domain", loc="left", fontweight="bold")

    # -------------------------------------------------------------------------
    # Panel (b): Direct Local-Degree Normalization Control on Identical WS Graphs
    # -------------------------------------------------------------------------
    ax_b = axes[0, 1]
    done_l = loc["completed"]
    pl = loc["p"][done_l]
    ord_l = np.argsort(pl)
    pl = pl[ord_l]
    ws_s = loc["ws_sync_mean"][done_l][ord_l]
    ln_s = loc["locnorm_sync_mean"][done_l][ord_l]
    ln_sem = loc["locnorm_sync_std"][done_l][ord_l] / math.sqrt(16.0)
    zdeg_bound = 1.0 - loc["zero_deg1_prob"][done_l][ord_l]

    if p_dp.exists():
        dp = dict(np.load(p_dp, allow_pickle=False))
        mdp = dp["completed"] & np.isclose(dp["sigma_delta"], 0.25, atol=1e-4) & (dp["rewire_id"] == 1) & (dp["mode_id"] == 0)
        p_d = dp["p"][mdp]
        od = np.argsort(p_d)
        ax_b.plot(p_d[od], dp["basin_sync_mean"][mdp][od], "D-", color="#009E73", label=r"DP ($k_i^{(1)}\equiv 4$, regular)")

    ax_b.plot(pl, ln_s, "o-", color="#0072B2", label=r"Local-degree norm on WS ($\sigma_1/\max(k_i^{(1)},1)$)")
    ax_b.fill_between(pl, np.clip(ln_s - ln_sem, 0, 1), np.clip(ln_s + ln_sem, 0, 1), color="#0072B2", alpha=0.16, lw=0)
    ax_b.plot(pl, zdeg_bound, "--", color=COLORS["black"], lw=1.25, label=r"Non-isolated ceiling $1 - P(\exists i: k_i^{(1)}=0)$")
    ax_b.plot(pl, ws_s, "v:", color="#CC79A7", label=r"Standard WS ($\sigma_1/\langle k^{(1)}\rangle$, identical graphs)")

    ax_b.set_xlabel(r"Pairwise WS rewiring probability $p_1$ ($p_2=0,\;\sigma_\Delta=0.25$)")
    ax_b.set_ylabel(r"Sync basin stability $S_B$")
    ax_b.set_ylim(-0.03, 1.06)
    ax_b.grid(True, alpha=0.22, linestyle=":")
    ax_b.legend(loc="lower left", fontsize=6.9, frameon=True, framealpha=0.92)
    ax_b.set_title(r"(b) Fixed-Topology Local-Degree Normalization", loc="left", fontweight="bold")

    # -------------------------------------------------------------------------
    # Panel (c): Node-Level Conditional Pinning Probability vs lambda_i^(pi)
    # -------------------------------------------------------------------------
    ax_c = axes[1, 0]
    lam_pi = mic["node_lam_pi"]
    emp_p = mic["node_emp_pin_prob"]

    # Bin by distinct discrete values or narrow bins of lambda_i^(pi)
    uniq_l = np.unique(np.round(lam_pi, 4))
    bin_x, bin_mean, bin_sem = [], [], []
    for lv in uniq_l:
        m_lv = np.isclose(lam_pi, lv, atol=2e-4)
        if np.sum(m_lv) >= 3:
            vals = emp_p[m_lv]
            bin_x.append(float(lv))
            bin_mean.append(float(np.mean(vals)))
            bin_sem.append(float(np.std(vals) / math.sqrt(len(vals))))
    bin_x = np.array(bin_x)
    bin_mean = np.array(bin_mean)
    bin_sem = np.array(bin_sem)

    ax_c.scatter(lam_pi, emp_p, s=9, color="#7F7F7F", alpha=0.22, rasterized=True, label="Individual nodes ($32\\times 83$)")
    ax_c.errorbar(bin_x, bin_mean, yerr=bin_sem, fmt="o-", color="#CC79A7", lw=1.6, ms=4.5, capsize=2.5, zorder=4, label="Conditional mean")
    ax_c.axvline(0.0, color=COLORS["black"], ls="--", lw=1.2)
    ax_c.axvspan(float(np.min(lam_pi)) - 0.05, 0.0, color="#CC79A7", alpha=0.10, label=r"Predicted trap $\lambda_i^{(\pi)} < 0$")

    # Inset conditional summary bars: P(ever pinned >1% | lam<0 vs lam>0) and mean P(pin | lam<0 vs lam>0)
    p_neg = float(np.mean(emp_p[lam_pi < 0.0]))
    p_pos = float(np.mean(emp_p[lam_pi > 0.0]))
    ax_inc = ax_c.inset_axes([0.50, 0.42, 0.46, 0.44])
    bars = ax_inc.bar([0, 1], [p_neg, p_pos], width=0.56, color=["#CC79A7", "#0072B2"], edgecolor=COLORS["black"], lw=0.7)
    ax_inc.set_xticks([0, 1])
    ax_inc.set_xticklabels([r"$\lambda_i^{(\pi)}<0$", r"$\lambda_i^{(\pi)}>0$"], fontsize=7.0)
    ax_inc.set_ylabel(r"$\langle P(\mathrm{pin})\rangle$", fontsize=7.0)
    ax_inc.set_ylim(0.0, max(p_neg * 1.32, 0.05))
    ax_inc.tick_params(axis="y", labelsize=6.5)
    for bx, bv in zip(bars, [p_neg, p_pos]):
        ax_inc.text(bx.get_x() + bx.get_width() / 2.0, bv + 0.004, f"{bv:.3f}", ha="center", va="bottom", fontsize=6.6)
    ax_inc.set_facecolor("#FAFAFA")

    ax_c.set_xlabel(r"Single-node frozen-bulk pinning slope $\lambda_i^{(\pi)}$")
    ax_c.set_ylabel(r"Empirical node $\pi$-pinning probability")
    ax_c.set_ylim(-0.02, max(float(np.max(emp_p)) * 1.12, 0.35))
    ax_c.grid(True, alpha=0.22, linestyle=":")
    ax_c.legend(loc="upper left", fontsize=6.9, frameon=True, framealpha=0.92)
    ax_c.set_title(r"(c) Node-by-Node Verification of $\pi$-Pinning", loc="left", fontweight="bold")

    # -------------------------------------------------------------------------
    # Panel (d): Exact N x N Binary-Cluster Jacobian Transverse Eigenvalue
    # -------------------------------------------------------------------------
    ax_d = axes[1, 1]
    full_eig = mic["node_full_eig"]
    conv_eigs = mic["converged_2cl_max_eigs"]

    sign_agree = float(np.mean((lam_pi < 0.0) == (full_eig < 0.0))) * 100.0
    ax_d.scatter(lam_pi, full_eig, s=11, color="#0072B2", alpha=0.35, rasterized=True, label=f"1-soliton nodes (sign match {sign_agree:.1f}%)")
    lim_lo = min(float(np.min(lam_pi)), float(np.min(full_eig))) - 0.04
    lim_hi = max(float(np.max(lam_pi)), float(np.max(full_eig))) + 0.04
    ax_d.plot([lim_lo, lim_hi], [lim_lo, lim_hi], ":", color=COLORS["black"], lw=1.2, label=r"Diagonal $\lambda_{\max}^\perp = \lambda_i^{(\pi)}$")
    ax_d.axhline(0.0, color="#D55E00", ls="--", lw=1.0, alpha=0.8)
    ax_d.axvline(0.0, color="#D55E00", ls="--", lw=1.0, alpha=0.8)
    ax_d.set_xlim(lim_lo, lim_hi)
    ax_d.set_ylim(lim_lo, lim_hi)

    # Inset histogram of full N x N max transverse Re(lambda) on empirical converged 2-cluster attractors
    if len(conv_eigs) > 0:
        ax_ind = ax_d.inset_axes([0.10, 0.54, 0.45, 0.38])
        ax_ind.hist(conv_eigs, bins=16, color="#009E73", alpha=0.85, edgecolor=COLORS["black"], lw=0.5)
        ax_ind.axvline(0.0, color="#D55E00", ls="--", lw=1.0)
        frac_neg = float(np.mean(conv_eigs < 0.0)) * 100.0
        ax_ind.set_title(f"Converged 2-Clust ({frac_neg:.0f}% < 0)", fontsize=6.4, fontweight="bold")
        ax_ind.set_xlabel(r"Full $\lambda_{\max}^\perp(\mathbf{s})$", fontsize=6.4, labelpad=1)
        ax_ind.tick_params(labelsize=6.0)
        ax_ind.set_facecolor("#FAFAFA")

    ax_d.set_xlabel(r"Frozen-bulk diagonal slope $\lambda_i^{(\pi)} = J_{ii}(\mathbf{e}_i)$")
    ax_d.set_ylabel(r"Exact $N\times N$ transverse $\lambda_{\max}^\perp(\mathbf{e}_i)$")
    ax_d.grid(True, alpha=0.22, linestyle=":")
    ax_d.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.92)
    ax_d.set_title(r"(d) Exact $N\times N$ Two-Cluster Transverse Spectrum", loc="left", fontweight="bold")

    fig.tight_layout()
    _save_fig(fig, "fig8_microscopic_pinning_theory")


def main() -> None:
    configure_mpl_style()
    plot_fig1_baseline_and_audit()
    plot_fig2_1d_asymmetry_slices()
    plot_fig3_attractor_pareto()
    plot_fig4_2d_phase_diagram()
    plot_fig5_robustness_and_mechanism()
    plot_fig6_degree_preserving_and_fss()
    plot_fig7_heterogeneous_freq()
    plot_fig8_microscopic_pinning_theory()


if __name__ == "__main__":
    main()

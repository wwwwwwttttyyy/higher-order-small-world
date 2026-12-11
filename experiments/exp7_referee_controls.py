"""
Step 7 (PRE Referee Revision Suite): Targeted Causal, Spectral & Statistical Controls
(`experiments/exp7_referee_controls.py`)

Addresses every quantitative experimental request from the simulated PRE referee report:
  1. `exp7_paired_audit.{npz,csv}`:
       Strict paired-initial-condition audit (identical float64-cast initial tensor theta0
       and identical graph) isolating pure dt, T_max, and FP32-vs-FP64 numerical error.
  2. `exp7_matched_asym.{npz,csv}`:
       Spectrum-matched asymmetric triadic coupling `2 * sin(2*theta_j - theta_l - theta_i)`
       having the EXACT SAME N x N synchronization Jacobian J as symmetric coupling.
  3. `exp7_local_deg_norm.{npz,csv}`:
       Local-degree-normalized Kuramoto dynamics `(sigma1 / max(k_i^(1),1))` and
       `(sigma2 / max(k_i^(2),1))` evaluated on the EXACT SAME WS rewired graphs to
       isolate degree starvation without altering path lengths, clustering, or overlap.
  4. `exp7_pinning_microscopics.npz`:
       - Node-by-node conditional empirical pinning probabilities P(pinned | lambda_i^(pi) < 0)
         vs P(pinned | lambda_i^(pi) > 0) across converged trajectories.
       - Full N x N binary-cluster Jacobian transverse stability lambda_max^perp(s) vs
         diagonal single-node approximation lambda_i^(pi).
       - Representative final phase snapshots (Sync, Twisted, Two-Cluster, Multicluster).
       - Dense spectral crossover locus sigma_delta^x(p) across p in [0.05, 1.0].
  5. `exp7_unison_het_freq.{npz,csv}`:
       Strict hemisphere unison criterion (`max_i |wrap(theta_i - Psi)| < pi/2` AND
       frequency-locked) plus mean antiphase defect count <n_pi>(gamma) across gamma.
  6. `exp7_large_fss.{npz,csv}`:
       Large-N finite-size scaling extension at prime sizes N in {379, 503} (sigma_delta=0.25)
       for DP p1=0.60, WS p1=0.60, and WS p1=0.15.

All sweeps implement atomic checkpointing and clean Ctrl+C daytime interruption.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import core_physics as cp  # noqa: E402
from experiments._common import (  # noqa: E402
    AtomicGridCheckpoint,
    DATA_DIR,
    GracefulInterruptHandler,
    compute_pinning_diagnostics,
    derive_point_seeds,
    ensure_dirs,
    evaluate_ensemble_point,
    rewire_hypergraph_degree_preserving,
    run_multi_graph_basin_gpu,
)


def full_two_cluster_jacobian(
    N: int,
    edges: list,
    triangles: list,
    s_binary: np.ndarray,
    sigma1: float,
    sigma2: float,
    k1_mean: float,
    k2_mean: float,
) -> Tuple[float, np.ndarray]:
    """
    Computes the exact N x N Jacobian matrix J(theta*) around ANY binary configuration
    theta*_i = s_i * pi (s_i in {0, 1}, spin_i = (-1)^s_i in {+1, -1}):
      - Pairwise {u, v}: cos((s_v - s_u)*pi) = spin_u * spin_v
      - Symmetric triadic {u, v, w} on row u: cos((s_v + s_w - 2*s_u)*pi) = spin_v * spin_w
        giving J[u,u] -= 2*c2*(spin_v*spin_w), J[u,v] += c2*(spin_v*spin_w), J[u,w] += c2*(spin_v*spin_w).
    Returns (max_transverse_real_eigval, all_real_parts_sorted).
    """
    spin = np.where(np.asarray(s_binary, dtype=int) % 2 == 0, 1.0, -1.0)
    J = np.zeros((N, N), dtype=np.float64)

    if edges and sigma1 != 0.0 and k1_mean > 0.0:
        c1 = sigma1 / k1_mean
        for u, v in edges:
            val = c1 * spin[u] * spin[v]
            J[u, u] -= val
            J[v, v] -= val
            J[u, v] += val
            J[v, u] += val

    if triangles and sigma2 != 0.0 and k2_mean > 0.0:
        c2 = sigma2 / k2_mean
        for u, v, w in triangles:
            svw = c2 * spin[v] * spin[w]
            J[u, u] -= 2.0 * svw
            J[u, v] += svw
            J[u, w] += svw

            suw = c2 * spin[u] * spin[w]
            J[v, v] -= 2.0 * suw
            J[v, u] += suw
            J[v, w] += suw

            suv = c2 * spin[u] * spin[v]
            J[w, w] -= 2.0 * suv
            J[w, u] += suv
            J[w, v] += suv

    eigvals = np.linalg.eigvals(J)
    re_parts = np.real(eigvals)
    # Remove the single Goldstone zero mode (J @ ones == 0 -> eigenvalue closest to 0)
    zero_idx = int(np.argmin(np.abs(eigvals)))
    trans_re = np.delete(re_parts, zero_idx)
    return float(np.max(trans_re)), np.sort(re_parts)


@torch.no_grad()
def _integrate_custom_rhs(
    theta_init: torch.Tensor,
    N: int,
    M: int,
    n_trials: int,
    rhs_fn,
    dt: float,
    T_max: float,
) -> torch.Tensor:
    theta = theta_init.clone()
    n_steps = int(round(T_max / dt))
    for step in range(1, n_steps + 1):
        k1 = rhs_fn(theta)
        k2 = rhs_fn(theta + 0.5 * dt * k1)
        k3 = rhs_fn(theta + 0.5 * dt * k2)
        k4 = rhs_fn(theta + dt * k3)
        theta = theta + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if step % 50 == 0:
            theta = torch.remainder(theta + math.pi, 2.0 * math.pi) - math.pi
    return theta


def _classify_final_theta(theta: torch.Tensor, rhs_fn, M: int, N: int, n_trials: int):
    max_vel = rhs_fn(theta).view(M, N, n_trials).abs().max(dim=1).values
    is_fixed = max_vel < 1e-2
    th_3d = theta.view(M, N, n_trials)
    R1 = torch.sqrt(torch.cos(th_3d).mean(dim=1) ** 2 + torch.sin(th_3d).mean(dim=1) ** 2)
    R2 = torch.sqrt(torch.cos(2.0 * th_3d).mean(dim=1) ** 2 + torch.sin(2.0 * th_3d).mean(dim=1) ** 2)
    dphi = th_3d.roll(-1, dims=1) - th_3d
    dphi = torch.atan2(torch.sin(dphi), torch.cos(dphi))
    q = torch.round(dphi.sum(dim=1) / (2.0 * math.pi)).to(torch.int64)
    idx = torch.arange(N, device=theta.device, dtype=theta.dtype).view(1, N, 1)
    psi = th_3d - (2.0 * math.pi / N) * idx * q.to(theta.dtype).unsqueeze(1)
    Rq = torch.sqrt(torch.cos(psi).mean(dim=1) ** 2 + torch.sin(psi).mean(dim=1) ** 2)

    is_sync = R1 > 0.999
    is_twisted = (~is_sync) & (q != 0) & (Rq > 0.95) & is_fixed
    is_twocluster = (~is_sync) & (~is_twisted) & (R2 > 0.95)
    is_other = ~(is_sync | is_twisted | is_twocluster)
    return is_sync, is_twisted, is_twocluster, is_other, R1, R2, is_fixed


# =============================================================================
# 1. Paired-Initial-Condition Numerical Audit
# =============================================================================
@torch.no_grad()
def run_part1_paired_audit(device: str = "cuda", force_restart: bool = False) -> bool:
    out_npz = DATA_DIR / "exp7_paired_audit.npz"
    if out_npz.exists() and not force_restart:
        print("[Exp7-1] Paired audit already exists; skipping.")
        return True

    print("=== [Exp7-1] Strict Paired-Initial-Condition Numerical Audit ===", flush=True)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    N, r, B = 83, 2, 4096
    s1, s2 = 0.60, 0.40
    base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N, r)
    rng = np.random.default_rng(202600 + 17)
    sw_e, sw_t = cp.rewire_hypergraph(N, base_e, base_t, 0.15, 0.15, rng)

    # Generate ONE master initial tensor in FP32 and cast to FP64 so theta(0) is BIT-IDENTICAL!
    gen = torch.Generator(device=dev)
    gen.manual_seed(77777)
    theta0_f32 = (torch.rand((N, B), generator=gen, device=dev, dtype=torch.float32) * 2.0 - 1.0) * math.pi
    theta0_f64 = theta0_f32.to(torch.float64)

    configs = [
        ("Ring_dt0.05_T600_FP32", base_e, base_t, 0.05, 600.0, False),
        ("Ring_dt0.01_T600_FP32", base_e, base_t, 0.01, 600.0, False),
        ("Ring_dt0.05_T1200_FP32", base_e, base_t, 0.05, 1200.0, False),
        ("Ring_dt0.025_T600_FP64", base_e, base_t, 0.025, 600.0, True),
        ("SW_dt0.05_T600_FP32", sw_e, sw_t, 0.05, 600.0, False),
        ("SW_dt0.01_T600_FP32", sw_e, sw_t, 0.01, 600.0, False),
        ("SW_dt0.05_T1200_FP32", sw_e, sw_t, 0.05, 1200.0, False),
        ("SW_dt0.025_T600_FP64", sw_e, sw_t, 0.025, 600.0, True),
    ]

    rows = []
    ref_masks = {}
    for label, edges, triangles, dt, tmax, use_f64 in configs:
        dtype = torch.float64 if use_f64 else torch.float32
        th0 = theta0_f64 if use_f64 else theta0_f32
        e_arr = torch.tensor(edges, dtype=torch.long, device=dev)
        t_arr = torch.tensor(triangles, dtype=torch.long, device=dev)
        e_u, e_v = e_arr[:, 0], e_arr[:, 1]
        t_u, t_v, t_w = t_arr[:, 0], t_arr[:, 1], t_arr[:, 2]
        c1 = s1 / k1_m
        c2 = s2 / k2_m

        def rhs(th):
            dth = torch.zeros_like(th)
            diff = torch.sin(th[e_v] - th[e_u]) * c1
            dth.index_add_(0, e_u, diff)
            dth.index_add_(0, e_v, -diff)
            tu, tv, tw = th[t_u], th[t_v], th[t_w]
            dth.index_add_(0, t_u, torch.sin(tv + tw - 2.0 * tu) * c2)
            dth.index_add_(0, t_v, torch.sin(tu + tw - 2.0 * tv) * c2)
            dth.index_add_(0, t_w, torch.sin(tu + tv - 2.0 * tw) * c2)
            return dth

        th_fin = _integrate_custom_rhs(th0, N, 1, B, rhs, dt, tmax)
        is_sync, _, is_2cl, _, R1, _, _ = _classify_final_theta(th_fin, rhs, 1, N, B)
        sync_mask = is_sync[0].cpu().numpy()
        prefix = "Ring" if label.startswith("Ring") else "SW"
        if prefix not in ref_masks:
            ref_masks[prefix] = sync_mask
        disagree_frac = float(np.mean(sync_mask != ref_masks[prefix]))
        sb = float(np.mean(sync_mask))
        r1m = float(R1[0].mean().item())
        print(
            f"  {label:<24} | Sync={sb:.5f} | <R1>={r1m:.5f} | PairedFlipFrac={disagree_frac:.5f}",
            flush=True,
        )
        rows.append((label, dt, tmax, "FP64" if use_f64 else "FP32", sb, r1m, disagree_frac))

    np.savez_compressed(
        out_npz,
        labels=np.array([r[0] for r in rows]),
        dt=np.array([r[1] for r in rows]),
        T_max=np.array([r[2] for r in rows]),
        prec=np.array([r[3] for r in rows]),
        basin_sync=np.array([r[4] for r in rows]),
        mean_R1=np.array([r[5] for r in rows]),
        paired_flip_frac=np.array([r[6] for r in rows]),
    )
    with open(DATA_DIR / "exp7_paired_audit.csv", "w", encoding="utf-8") as f:
        f.write("label,dt,T_max,precision,basin_sync,mean_R1,paired_flip_frac\n")
        for r_item in rows:
            f.write(f"{r_item[0]},{r_item[1]},{r_item[2]},{r_item[3]},{r_item[4]:.6f},{r_item[5]:.6f},{r_item[6]:.6f}\n")
    return True


# =============================================================================
# 2. Spectrum-Matched Asymmetric Coupling (2x sin(2*theta_j - theta_l - theta_i))
# =============================================================================
def run_part2_matched_asymmetric(device: str = "cuda", force_restart: bool = False) -> bool:
    N, r = 83, 2
    sd = 0.40
    s1, s2_sym = 1.0 - sd, sd
    # Factor 2x on asymmetric coupling matches the ENTIRE N x N Jacobian of symmetric coupling!
    s2_asym_matched = 2.0 * sd
    n_real, n_trials = 16, 1024
    p_grid = [0.00, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00]
    base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N, r)

    grid = []
    for mode_id in (0, 1, 2):
        for p in p_grid:
            p1 = p if mode_id in (0, 2) else 0.0
            p2 = p if mode_id in (1, 2) else 0.0
            grid.append((mode_id, float(p), float(p1), float(p2)))
    n_pts = len(grid)

    ckpt = AtomicGridCheckpoint(
        stem="exp7_matched_asym",
        n_points=n_pts,
        metadata={"N": N, "r": r, "n_points": n_pts, "sigma1": s1, "sigma2_asym": s2_asym_matched},
        field_shapes={
            "mode_id": (n_pts,),
            "p": (n_pts,),
            "lin_stab_mean": (n_pts,),
            "basin_sync_mean": (n_pts,),
            "basin_sync_std": (n_pts,),
            "basin_two_cluster_mean": (n_pts,),
        },
        field_dtypes={"mode_id": np.int32},
        csv_columns=["idx", "mode_id", "p", "lin_stab_mean", "basin_sync_mean", "basin_sync_std", "basin_two_cluster_mean"],
        data_dir=DATA_DIR,
        force_restart=force_restart,
    )
    print(f"=== [Exp7-2] Spectrum-Matched 2x Asymmetric Coupling ({ckpt.n_completed}/{n_pts} done) ===", flush=True)
    with GracefulInterruptHandler() as handler:
        for idx, (mode_id, p, p1, p2) in enumerate(grid):
            if ckpt.is_done(idx):
                continue
            stats = evaluate_ensemble_point(
                N=N,
                base_edges=base_e,
                base_triangles=base_t,
                k1_mean=k1_m,
                k2_mean=k2_m,
                sigma1=s1,
                sigma2=s2_asym_matched,
                p1=p1,
                p2=p2,
                n_realizations=n_real,
                n_trials=n_trials,
                dt=0.05,
                T_max=600.0,
                master_seed=202630,  # matched seed family with Exp3
                exp_tag=300,
                point_idx=idx,
                device=device,
                dtype=torch.float32,
                coupling_mode="asymmetric",
                rewire_mode="ws",
            )
            ckpt.record_and_save(
                idx,
                {
                    "mode_id": mode_id,
                    "p": p,
                    "lin_stab_mean": stats["lin_stab_mean"],
                    "basin_sync_mean": stats["basin_sync_mean"],
                    "basin_sync_std": stats["basin_sync_std"],
                    "basin_two_cluster_mean": stats["basin_two_cluster_mean"],
                },
                csv_row_fn=lambda i, a: {
                    "idx": i,
                    "mode_id": int(a["mode_id"][i]),
                    "p": f"{a['p'][i]:.3f}",
                    "lin_stab_mean": f"{a['lin_stab_mean'][i]:.6f}",
                    "basin_sync_mean": f"{a['basin_sync_mean'][i]:.5f}",
                    "basin_sync_std": f"{a['basin_sync_std'][i]:.5f}",
                    "basin_two_cluster_mean": f"{a['basin_two_cluster_mean'][i]:.5f}",
                },
            )
            print(
                f"  [{idx + 1:2d}/{n_pts}] mode={mode_id} p={p:.2f} | -lam2={stats['lin_stab_mean']:.5f} | "
                f"Sync={stats['basin_sync_mean']:.4f}",
                flush=True,
            )
            if handler.interrupted:
                return False
    return True


# =============================================================================
# 3. Local-Degree-Normalized Kuramoto Control on Identical WS Graphs
# =============================================================================
@torch.no_grad()
def run_part3_local_degree_norm(device: str = "cuda", force_restart: bool = False) -> bool:
    N, r = 83, 2
    sd = 0.25
    s1, s2 = 1.0 - sd, sd
    n_real, n_trials = 16, 1024
    p_grid = [0.00, 0.02, 0.05, 0.10, 0.16, 0.25, 0.38, 0.55, 0.75, 1.00]
    base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N, r)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    n_pts = len(p_grid)
    ckpt = AtomicGridCheckpoint(
        stem="exp7_local_deg_norm",
        n_points=n_pts,
        metadata={"N": N, "r": r, "n_points": n_pts, "sigma_delta": sd},
        field_shapes={
            "p": (n_pts,),
            "ws_sync_mean": (n_pts,),
            "ws_2cl_mean": (n_pts,),
            "locnorm_sync_mean": (n_pts,),
            "locnorm_sync_std": (n_pts,),
            "locnorm_2cl_mean": (n_pts,),
            "zero_deg1_prob": (n_pts,),
        },
        csv_columns=[
            "idx", "p", "ws_sync_mean", "ws_2cl_mean",
            "locnorm_sync_mean", "locnorm_sync_std", "locnorm_2cl_mean", "zero_deg1_prob",
        ],
        data_dir=DATA_DIR,
        force_restart=force_restart,
    )

    print(f"=== [Exp7-3] Local-Degree Normalization on Identical WS Graphs ({ckpt.n_completed}/{n_pts} done) ===", flush=True)
    with GracefulInterruptHandler() as handler:
        for idx, p1 in enumerate(p_grid):
            if ckpt.is_done(idx):
                continue
            seeds = derive_point_seeds(202640, 400, idx, n_real)  # exact same seeds as Exp4 WS p1_only!
            graphs = []
            dir_e_tgt, dir_e_nbr, dir_e_wt = [], [], []
            dir_t_tgt, dir_t_p1, dir_t_p2, dir_t_wt = [], [], [], []
            theta_blocks = []
            zero_d1_flags = []

            for m, (graph_rng, torch_seed) in enumerate(seeds):
                if p1 == 0.0:
                    ew, tw = base_e, base_t
                else:
                    ew, tw = cp.rewire_hypergraph(N, base_e, base_t, p1, 0.0, graph_rng)
                graphs.append((ew, tw, torch_seed))

                deg1 = np.zeros(N, dtype=np.float64)
                for u, v in ew:
                    deg1[u] += 1.0
                    deg1[v] += 1.0
                deg2 = np.zeros(N, dtype=np.float64)
                for u, v, w in tw:
                    deg2[u] += 1.0
                    deg2[v] += 1.0
                    deg2[w] += 1.0
                zero_d1_flags.append(1 if np.any(deg1 == 0) else 0)

                gen = torch.Generator(device=dev)
                gen.manual_seed(int(torch_seed))
                theta_blocks.append(
                    (torch.rand((N, n_trials), generator=gen, device=dev, dtype=torch.float32) * 2.0 - 1.0) * math.pi
                )
                off = m * N
                for u, v in ew:
                    dir_e_tgt.extend((off + u, off + v))
                    dir_e_nbr.extend((off + v, off + u))
                    dir_e_wt.extend((s1 / max(deg1[u], 1.0), s1 / max(deg1[v], 1.0)))
                for u, v, w in tw:
                    ou, ov, ow = off + u, off + v, off + w
                    dir_t_tgt.extend((ou, ov, ow))
                    dir_t_p1.extend((ov, ou, ou))
                    dir_t_p2.extend((ow, ow, ov))
                    dir_t_wt.extend((s2 / max(deg2[u], 1.0), s2 / max(deg2[v], 1.0), s2 / max(deg2[w], 1.0)))

            # Standard mean-degree normalized WS result on these exact graphs
            ws_res = run_multi_graph_basin_gpu(
                N=N, graphs=graphs, sigma1=s1, sigma2=s2, k1_mean=k1_m, k2_mean=k2_m,
                n_trials=n_trials, dt=0.05, T_max=600.0, device=device
            )

            # Local-degree normalized integration on the EXACT SAME graphs & initial conditions!
            theta0 = torch.cat(theta_blocks, dim=0)
            e_tgt = torch.tensor(dir_e_tgt, dtype=torch.long, device=dev)
            e_nbr = torch.tensor(dir_e_nbr, dtype=torch.long, device=dev)
            e_wt = torch.tensor(dir_e_wt, dtype=torch.float32, device=dev).unsqueeze(1)
            t_tgt = torch.tensor(dir_t_tgt, dtype=torch.long, device=dev)
            t_p1 = torch.tensor(dir_t_p1, dtype=torch.long, device=dev)
            t_p2 = torch.tensor(dir_t_p2, dtype=torch.long, device=dev)
            t_wt = torch.tensor(dir_t_wt, dtype=torch.float32, device=dev).unsqueeze(1)

            def rhs_loc(th):
                dth = torch.zeros_like(th)
                dth.index_add_(0, e_tgt, torch.sin(th[e_nbr] - th[e_tgt]) * e_wt)
                dth.index_add_(0, t_tgt, torch.sin(th[t_p1] + th[t_p2] - 2.0 * th[t_tgt]) * t_wt)
                return dth

            th_fin = _integrate_custom_rhs(theta0, N, n_real, n_trials, rhs_loc, 0.05, 600.0)
            is_sync, _, is_2cl, _, _, _, _ = _classify_final_theta(th_fin, rhs_loc, n_real, N, n_trials)
            loc_sync = is_sync.float().mean(dim=1).cpu().numpy()
            loc_2cl = is_2cl.float().mean(dim=1).cpu().numpy()

            ckpt.record_and_save(
                idx,
                {
                    "p": p1,
                    "ws_sync_mean": float(np.mean([r["basin_sync"] for r in ws_res])),
                    "ws_2cl_mean": float(np.mean([r["basin_two_cluster"] for r in ws_res])),
                    "locnorm_sync_mean": float(np.mean(loc_sync)),
                    "locnorm_sync_std": float(np.std(loc_sync, ddof=1)),
                    "locnorm_2cl_mean": float(np.mean(loc_2cl)),
                    "zero_deg1_prob": float(np.mean(zero_d1_flags)),
                },
                csv_row_fn=lambda i, a: {
                    "idx": i,
                    "p": f"{a['p'][i]:.3f}",
                    "ws_sync_mean": f"{a['ws_sync_mean'][i]:.5f}",
                    "ws_2cl_mean": f"{a['ws_2cl_mean'][i]:.5f}",
                    "locnorm_sync_mean": f"{a['locnorm_sync_mean'][i]:.5f}",
                    "locnorm_sync_std": f"{a['locnorm_sync_std'][i]:.5f}",
                    "locnorm_2cl_mean": f"{a['locnorm_2cl_mean'][i]:.5f}",
                    "zero_deg1_prob": f"{a['zero_deg1_prob'][i]:.4f}",
                },
            )
            print(
                f"  [{idx + 1:2d}/{n_pts}] p1={p1:.2f} | WS_Sync={ckpt.arrays['ws_sync_mean'][idx]:.4f} "
                f"-> LocNorm_Sync={float(np.mean(loc_sync)):.4f} (ZeroDegProb={np.mean(zero_d1_flags):.2f})",
                flush=True,
            )
            if handler.interrupted:
                return False
    return True


# =============================================================================
# 4. Microscopic Conditional Pinning, Full 2-Cluster Jacobian, Snapshots & Crossover
# =============================================================================
@torch.no_grad()
def run_part4_microscopics_and_crossover(device: str = "cuda", force_restart: bool = False) -> bool:
    out_npz = DATA_DIR / "exp7_pinning_microscopics.npz"
    if out_npz.exists() and not force_restart:
        print("[Exp7-4] Microscopics & crossover already exist; skipping.")
        return True

    print("=== [Exp7-4] Conditional Node Pinning, Full 2-Cluster Spectrum & Crossover ===", flush=True)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    N, r = 83, 2
    base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N, r)

    # A. Conditional node-level pinning across M=32 WS hypergraphs at sd=0.25, p1=0.60, p2=0.0
    sd = 0.25
    s1, s2 = 1.0 - sd, sd
    M, B = 32, 1024
    seeds = derive_point_seeds(202674, 704, 0, M)

    node_lam_pi = []
    node_full_eig = []
    node_emp_pin_prob = []
    converged_2cl_max_eigs = []

    snap_sync = None
    snap_twisted = None
    snap_2cl = None
    snap_multi = None

    for m, (graph_rng, torch_seed) in enumerate(seeds):
        ew, tw = cp.rewire_hypergraph(N, base_e, base_t, 0.60, 0.0, graph_rng)
        deg1 = np.zeros(N, dtype=np.float64)
        for u, v in ew:
            deg1[u] += 1.0
            deg1[v] += 1.0
        deg2 = np.zeros(N, dtype=np.float64)
        for u, v, w in tw:
            deg2[u] += 1.0
            deg2[v] += 1.0
            deg2[w] += 1.0

        lam_pi_vec = (s1 / k1_m) * deg1 - 2.0 * (s2 / k2_m) * deg2

        # Exact full-system single-node soliton transverse eigenvalue for every node i
        full_eigs_m = np.zeros(N, dtype=np.float64)
        for i in range(N):
            s_vec = np.zeros(N, dtype=int)
            s_vec[i] = 1
            lmax_i, _ = full_two_cluster_jacobian(N, ew, tw, s_vec, s1, s2, k1_m, k2_m)
            full_eigs_m[i] = lmax_i

        # Integrate B trajectories on this graph to measure empirical per-node pinning frequency!
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(torch_seed))
        th0 = (torch.rand((N, B), generator=gen, device=dev, dtype=torch.float32) * 2.0 - 1.0) * math.pi
        e_arr = torch.tensor(ew, dtype=torch.long, device=dev)
        t_arr = torch.tensor(tw, dtype=torch.long, device=dev)
        e_u, e_v = e_arr[:, 0], e_arr[:, 1]
        t_u, t_v, t_w = t_arr[:, 0], t_arr[:, 1], t_arr[:, 2]
        c1, c2 = s1 / k1_m, s2 / k2_m

        def rhs(th):
            dth = torch.zeros_like(th)
            diff = torch.sin(th[e_v] - th[e_u]) * c1
            dth.index_add_(0, e_u, diff)
            dth.index_add_(0, e_v, -diff)
            tu, tv, tw = th[t_u], th[t_v], th[t_w]
            dth.index_add_(0, t_u, torch.sin(tv + tw - 2.0 * tu) * c2)
            dth.index_add_(0, t_v, torch.sin(tu + tw - 2.0 * tv) * c2)
            dth.index_add_(0, t_w, torch.sin(tu + tv - 2.0 * tw) * c2)
            return dth

        th_fin = _integrate_custom_rhs(th0, N, 1, B, rhs, 0.05, 600.0)
        th_np = th_fin.cpu().numpy()  # (N, B)
        # Circular mean phase Psi per trajectory
        psi_mean = np.arctan2(np.mean(np.sin(th_np), axis=0), np.mean(np.cos(th_np), axis=0))
        rel_phase = np.arctan2(np.sin(th_np - psi_mean[None, :]), np.cos(th_np - psi_mean[None, :]))
        is_antiphase = np.abs(rel_phase) > (0.5 * math.pi)  # (N, B)

        node_lam_pi.extend(lam_pi_vec.tolist())
        node_full_eig.extend(full_eigs_m.tolist())
        node_emp_pin_prob.extend(np.mean(is_antiphase, axis=1).tolist())

        # Also check full N x N Jacobian stability of up to 10 converged 2-cluster states per graph
        R1_b = np.sqrt(np.mean(np.cos(th_np), axis=0) ** 2 + np.mean(np.sin(th_np), axis=0) ** 2)
        R2_b = np.sqrt(np.mean(np.cos(2.0 * th_np), axis=0) ** 2 + np.mean(np.sin(2.0 * th_np), axis=0) ** 2)
        twocl_indices = np.where((R1_b < 0.999) & (R2_b > 0.98))[0]
        if snap_2cl is None and len(twocl_indices) > 0:
            snap_2cl = rel_phase[:, twocl_indices[0]].copy()
        if snap_sync is None:
            sync_indices = np.where(R1_b > 0.9999)[0]
            if len(sync_indices) > 0:
                snap_sync = rel_phase[:, sync_indices[0]].copy()
        for b_idx in twocl_indices[:8]:
            s_emp = is_antiphase[:, b_idx].astype(int)
            lmax_emp, _ = full_two_cluster_jacobian(N, ew, tw, s_emp, s1, s2, k1_m, k2_m)
            converged_2cl_max_eigs.append(lmax_emp)

    # Also capture clean Twisted snapshot (p1=p2=0, sd=0.40) and Multicluster snapshot (p1=0, p2=0.30, sd=0.40)
    for tag_snap, p1_s, p2_s in [("twist", 0.0, 0.0), ("multi", 0.0, 0.30)]:
        rng_s = np.random.default_rng(9876)
        es, ts = cp.rewire_hypergraph(N, base_e, base_t, p1_s, p2_s, rng_s)
        e_arr = torch.tensor(es, dtype=torch.long, device=dev)
        t_arr = torch.tensor(ts, dtype=torch.long, device=dev)
        e_u, e_v = e_arr[:, 0], e_arr[:, 1]
        t_u, t_v, t_w = t_arr[:, 0], t_arr[:, 1], t_arr[:, 2]
        c1, c2 = 0.60 / k1_m, 0.40 / k2_m

        def rhs_s(th):
            dth = torch.zeros_like(th)
            diff = torch.sin(th[e_v] - th[e_u]) * c1
            dth.index_add_(0, e_u, diff)
            dth.index_add_(0, e_v, -diff)
            tu, tv, tw = th[t_u], th[t_v], th[t_w]
            dth.index_add_(0, t_u, torch.sin(tv + tw - 2.0 * tu) * c2)
            dth.index_add_(0, t_v, torch.sin(tu + tw - 2.0 * tv) * c2)
            dth.index_add_(0, t_w, torch.sin(tu + tv - 2.0 * tw) * c2)
            return dth

        gen = torch.Generator(device=dev)
        gen.manual_seed(24680)
        th0 = (torch.rand((N, 256), generator=gen, device=dev, dtype=torch.float32) * 2.0 - 1.0) * math.pi
        th_f = _integrate_custom_rhs(th0, N, 1, 256, rhs_s, 0.05, 600.0)
        is_sy, is_tw, is_2c, is_ot, _, _, is_fx = _classify_final_theta(th_f, rhs_s, 1, N, 256)
        th_np = th_f.cpu().numpy()
        if tag_snap == "twist":
            idxs = np.where(is_tw[0].cpu().numpy())[0]
            snap_twisted = th_np[:, idxs[0]].copy() if len(idxs) > 0 else th_np[:, 0].copy()
        else:
            idxs = np.where((is_ot[0] & is_fx[0]).cpu().numpy())[0]
            snap_multi = th_np[:, idxs[0]].copy() if len(idxs) > 0 else th_np[:, 0].copy()

    node_lam_pi_arr = np.array(node_lam_pi)
    node_full_eig_arr = np.array(node_full_eig)
    node_emp_arr = np.array(node_emp_pin_prob)

    p_given_neg = float(np.mean(node_emp_arr[node_lam_pi_arr < 0.0]))
    p_given_pos = float(np.mean(node_emp_arr[node_lam_pi_arr > 0.0]))
    p_ever_neg = float(np.mean(node_emp_arr[node_lam_pi_arr < 0.0] > 0.01))
    p_ever_pos = float(np.mean(node_emp_arr[node_lam_pi_arr > 0.0] > 0.01))
    print(
        f"  [Microscopics] Mean empirical pin freq: P(pin | lam_pi<0) = {p_given_neg:.4f} (ever>1%: {p_ever_neg:.4f}) "
        f"vs P(pin | lam_pi>0) = {p_given_pos:.5f} (ever>1%: {p_ever_pos:.4f})",
        flush=True,
    )
    print(
        f"  [Full Jacobian] Converged 2-cluster states with max_Re_eig < 0: "
        f"{np.mean(np.array(converged_2cl_max_eigs) < 0.0) * 100:.1f}%",
        flush=True,
    )

    # B. Dense spectral crossover locus sigma_delta^x(p) across p in [0.05..1.00] (64 realizations per p!)
    p_cross_grid = [0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00]
    sd_fine = np.linspace(0.28, 0.52, 49)
    ws_cross_sd = []
    dp_cross_sd = []
    for p_val in p_cross_grid:
        for rmode, tgt_list in [("ws", ws_cross_sd), ("dp", dp_cross_sd)]:
            diff_curve = np.zeros_like(sd_fine)
            rng_c = np.random.default_rng(55500 + int(p_val * 1000))
            for _ in range(64):
                if rmode == "ws":
                    e1, t1 = cp.rewire_hypergraph(N, base_e, base_t, p_val, 0.0, rng_c)
                    e2, t2 = cp.rewire_hypergraph(N, base_e, base_t, 0.0, p_val, rng_c)
                else:
                    e1, t1 = rewire_hypergraph_degree_preserving(N, base_e, base_t, p_val, 0.0, rng_c)
                    e2, t2 = rewire_hypergraph_degree_preserving(N, base_e, base_t, 0.0, p_val, rng_c)
                for k_idx, sdv in enumerate(sd_fine):
                    ls1, _ = cp.compute_linear_stability(N, e1, t1, 1.0 - sdv, sdv, k1_m, k2_m)
                    ls2, _ = cp.compute_linear_stability(N, e2, t2, 1.0 - sdv, sdv, k1_m, k2_m)
                    diff_curve[k_idx] += (ls2 - ls1) / 64.0
            cross_idx = int(np.argmin(np.abs(diff_curve)))
            tgt_list.append(float(sd_fine[cross_idx]))
    print(f"  [Spectral Crossover] WS sigma_delta^x(p): {[round(x, 3) for x in ws_cross_sd]}", flush=True)
    print(f"  [Spectral Crossover] DP sigma_delta^x(p): {[round(x, 3) for x in dp_cross_sd]}", flush=True)

    np.savez_compressed(
        out_npz,
        node_lam_pi=node_lam_pi_arr,
        node_full_eig=node_full_eig_arr,
        node_emp_pin_prob=node_emp_arr,
        converged_2cl_max_eigs=np.array(converged_2cl_max_eigs),
        snap_sync=snap_sync,
        snap_twisted=snap_twisted,
        snap_2cl=snap_2cl,
        snap_multi=snap_multi,
        p_cross_grid=np.array(p_cross_grid),
        ws_cross_sd=np.array(ws_cross_sd),
        dp_cross_sd=np.array(dp_cross_sd),
    )
    return True


# =============================================================================
# 5. Strict Zero-Pi-Defect Hemisphere Unison & Defect Count under Freq Disorder
# =============================================================================
@torch.no_grad()
def run_part5_strict_unison_freq(device: str = "cuda", force_restart: bool = False) -> bool:
    from experiments.exp6_heterogeneous_freq import GAMMA_GRID, REGIMES

    N, r = 83, 2
    n_real, n_trials = 16, 1024
    base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N, r)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    grid = []
    for sd in [0.25, 0.40]:
        for reg_id, reg_name, p1, p2, rmode in REGIMES:
            for gamma in GAMMA_GRID:
                grid.append((float(sd), reg_id, reg_name, float(p1), float(p2), rmode, float(gamma)))
    n_pts = len(grid)

    ckpt = AtomicGridCheckpoint(
        stem="exp7_unison_het_freq",
        n_points=n_pts,
        metadata={"N": N, "r": r, "n_points": n_pts},
        field_shapes={
            "sigma_delta": (n_pts,),
            "regime_id": (n_pts,),
            "gamma": (n_pts,),
            "strict_unison_mean": (n_pts,),
            "strict_unison_std": (n_pts,),
            "mean_n_pi_locked": (n_pts,),
            "mean_R1": (n_pts,),
        },
        field_dtypes={"regime_id": np.int32},
        csv_columns=["idx", "sigma_delta", "regime_id", "gamma", "strict_unison_mean", "strict_unison_std", "mean_n_pi_locked", "mean_R1"],
        data_dir=DATA_DIR,
        force_restart=force_restart,
    )
    print(f"=== [Exp7-5] Strict Zero-Defect Hemisphere Unison vs Frequency Spread ({ckpt.n_completed}/{n_pts} done) ===", flush=True)
    with GracefulInterruptHandler() as handler:
        for idx, (sd, reg_id, reg_name, p1, p2, rmode, gamma) in enumerate(grid):
            if ckpt.is_done(idx):
                continue
            s1, s2 = 1.0 - sd, sd
            seeds = derive_point_seeds(202660, 600, idx, n_real)
            rewire_fn = cp.rewire_hypergraph if rmode == "ws" else rewire_hypergraph_degree_preserving

            theta_blocks, omega_blocks = [], []
            dir_e_tgt, dir_e_nbr, dir_t_tgt, dir_t_p1, dir_t_p2 = [], [], [], [], []
            for m, (graph_rng, torch_seed) in enumerate(seeds):
                ew, tw = (base_e, base_t) if (p1 == 0.0 and p2 == 0.0) else rewire_fn(N, base_e, base_t, p1, p2, graph_rng)
                om = graph_rng.normal(0.0, gamma, size=N) if gamma > 0.0 else np.zeros(N)
                if gamma > 0.0:
                    om -= np.mean(om)
                gen = torch.Generator(device=dev)
                gen.manual_seed(int(torch_seed))
                theta_blocks.append((torch.rand((N, n_trials), generator=gen, device=dev, dtype=torch.float32) * 2.0 - 1.0) * math.pi)
                omega_blocks.append(torch.tensor(om, dtype=torch.float32, device=dev).unsqueeze(1))
                off = m * N
                for u, v in ew:
                    dir_e_tgt.extend((off + u, off + v))
                    dir_e_nbr.extend((off + v, off + u))
                for u, v, w in tw:
                    ou, ov, ow = off + u, off + v, off + w
                    dir_t_tgt.extend((ou, ov, ow))
                    dir_t_p1.extend((ov, ou, ou))
                    dir_t_p2.extend((ow, ow, ov))

            theta0 = torch.cat(theta_blocks, dim=0)
            omega_vec = torch.cat(omega_blocks, dim=0)
            e_tgt = torch.tensor(dir_e_tgt, dtype=torch.long, device=dev)
            e_nbr = torch.tensor(dir_e_nbr, dtype=torch.long, device=dev)
            t_tgt = torch.tensor(dir_t_tgt, dtype=torch.long, device=dev)
            t_p1 = torch.tensor(dir_t_p1, dtype=torch.long, device=dev)
            t_p2 = torch.tensor(dir_t_p2, dtype=torch.long, device=dev)
            c1, c2 = s1 / k1_m, s2 / k2_m

            def rhs(th):
                dth = omega_vec.expand_as(th).clone()
                dth.index_add_(0, e_tgt, torch.sin(th[e_nbr] - th[e_tgt]) * c1)
                dth.index_add_(0, t_tgt, torch.sin(th[t_p1] + th[t_p2] - 2.0 * th[t_tgt]) * c2)
                return dth

            th_fin = _integrate_custom_rhs(theta0, N, n_real, n_trials, rhs, 0.05, 600.0)
            vel_3d = rhs(th_fin).view(n_real, N, n_trials)
            is_locked = (vel_3d - vel_3d.mean(dim=1, keepdim=True)).abs().max(dim=1).values < 1e-2

            th_3d = th_fin.view(n_real, N, n_trials)
            psi = torch.atan2(torch.sin(th_3d).mean(dim=1, keepdim=True), torch.cos(th_3d).mean(dim=1, keepdim=True))
            rel = torch.atan2(torch.sin(th_3d - psi), torch.cos(th_3d - psi))
            n_pi = (rel.abs() > (0.5 * math.pi)).sum(dim=1)  # (n_real, n_trials)
            R1 = torch.sqrt(torch.cos(th_3d).mean(dim=1) ** 2 + torch.sin(th_3d).mean(dim=1) ** 2)

            # Winding number q == 0 AND zero antiphase defects (max |theta_i - psi| <= pi/2 -> automatically q == 0!)
            strict_unison = is_locked & (n_pi == 0) & (R1 > 0.90)
            u_per_m = strict_unison.float().mean(dim=1).cpu().numpy()
            locked_mask = is_locked.cpu().numpy()
            n_pi_np = n_pi.float().cpu().numpy()
            mean_npi = float(np.mean(n_pi_np[locked_mask])) if np.any(locked_mask) else float("nan")

            ckpt.record_and_save(
                idx,
                {
                    "sigma_delta": sd,
                    "regime_id": reg_id,
                    "gamma": gamma,
                    "strict_unison_mean": float(np.mean(u_per_m)),
                    "strict_unison_std": float(np.std(u_per_m, ddof=1)),
                    "mean_n_pi_locked": mean_npi,
                    "mean_R1": float(R1.mean().item()),
                },
                csv_row_fn=lambda i, a: {
                    "idx": i,
                    "sigma_delta": f"{a['sigma_delta'][i]:.2f}",
                    "regime_id": int(a["regime_id"][i]),
                    "gamma": f"{a['gamma'][i]:.3f}",
                    "strict_unison_mean": f"{a['strict_unison_mean'][i]:.5f}",
                    "strict_unison_std": f"{a['strict_unison_std'][i]:.5f}",
                    "mean_n_pi_locked": f"{a['mean_n_pi_locked'][i]:.3f}",
                    "mean_R1": f"{a['mean_R1'][i]:.5f}",
                },
            )
            if reg_id in (2, 3) and sd == 0.40:
                print(
                    f"  [{idx + 1:2d}/{n_pts}] sd={sd:.2f} {reg_name:<11} g={gamma:.3f} | "
                    f"StrictUnison(n_pi=0)={np.mean(u_per_m):.4f} | <n_pi>={mean_npi:.2f}",
                    flush=True,
                )
            if handler.interrupted:
                return False
    return True


# =============================================================================
# 6. Large-N Finite-Size Scaling Extension (N = 379, 503 at sigma_delta = 0.25)
# =============================================================================
def run_part6_large_fss(device: str = "cuda", force_restart: bool = False) -> bool:
    sd = 0.25
    sizes = [379, 503]
    regimes = [
        (1, "ws_p1_0.15", 0.15, 0.00, "ws"),
        (2, "ws_p1_0.60", 0.60, 0.00, "ws"),
        (3, "dp_p1_0.60", 0.60, 0.00, "degree_preserving"),
    ]
    grid = [(reg_id, rname, N_val, p1, p2, rmode) for reg_id, rname, p1, p2, rmode in regimes for N_val in sizes]
    n_pts = len(grid)

    ckpt = AtomicGridCheckpoint(
        stem="exp7_large_fss",
        n_points=n_pts,
        metadata={"N": 503, "r": 2, "n_points": n_pts, "sigma_delta": sd},
        field_shapes={
            "regime_id": (n_pts,),
            "N_val": (n_pts,),
            "lin_stab_mean": (n_pts,),
            "basin_sync_mean": (n_pts,),
            "basin_sync_std": (n_pts,),
            "basin_two_cluster_mean": (n_pts,),
        },
        field_dtypes={"regime_id": np.int32, "N_val": np.int32},
        csv_columns=["idx", "regime_id", "N_val", "lin_stab_mean", "basin_sync_mean", "basin_sync_std", "basin_two_cluster_mean"],
        data_dir=DATA_DIR,
        force_restart=force_restart,
    )
    print(f"=== [Exp7-6] Large-N Prime Sizes N in {sizes} ({ckpt.n_completed}/{n_pts} done) ===", flush=True)
    with GracefulInterruptHandler() as handler:
        for idx, (reg_id, rname, N_val, p1, p2, rmode) in enumerate(grid):
            if ckpt.is_done(idx):
                continue
            t0 = time.time()
            base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N_val, 2)
            stats = evaluate_ensemble_point(
                N=N_val,
                base_edges=base_e,
                base_triangles=base_t,
                k1_mean=k1_m,
                k2_mean=k2_m,
                sigma1=1.0 - sd,
                sigma2=sd,
                p1=p1,
                p2=p2,
                n_realizations=12,
                n_trials=512,
                dt=0.05,
                T_max=900.0,
                master_seed=202676,
                exp_tag=706,
                point_idx=idx,
                device=device,
                dtype=torch.float32,
                coupling_mode="symmetric",
                rewire_mode=rmode,
            )
            elapsed = time.time() - t0
            ckpt.record_and_save(
                idx,
                {
                    "regime_id": reg_id,
                    "N_val": N_val,
                    "lin_stab_mean": stats["lin_stab_mean"],
                    "basin_sync_mean": stats["basin_sync_mean"],
                    "basin_sync_std": stats["basin_sync_std"],
                    "basin_two_cluster_mean": stats["basin_two_cluster_mean"],
                },
                csv_row_fn=lambda i, a: {
                    "idx": i,
                    "regime_id": int(a["regime_id"][i]),
                    "N_val": int(a["N_val"][i]),
                    "lin_stab_mean": f"{a['lin_stab_mean'][i]:.6f}",
                    "basin_sync_mean": f"{a['basin_sync_mean'][i]:.5f}",
                    "basin_sync_std": f"{a['basin_sync_std'][i]:.5f}",
                    "basin_two_cluster_mean": f"{a['basin_two_cluster_mean'][i]:.5f}",
                },
            )
            print(
                f"  [{idx + 1}/{n_pts}] {rname:<12} N={N_val} | -lam2={stats['lin_stab_mean']:.5f} | "
                f"Sync={stats['basin_sync_mean']:.4f} | 2Cl={stats['basin_two_cluster_mean']:.4f} | {elapsed:.1f}s",
                flush=True,
            )
            if handler.interrupted:
                return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 7: PRE Referee Revision Controls")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--force-restart", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    for fn in (
        run_part1_paired_audit,
        run_part2_matched_asymmetric,
        run_part3_local_degree_norm,
        run_part4_microscopics_and_crossover,
        run_part5_strict_unison_freq,
        run_part6_large_fss,
    ):
        if not fn(device=args.device, force_restart=args.force_restart):
            sys.exit(130)
    print("[Exp7] All PRE referee revision controls completed successfully.")


if __name__ == "__main__":
    main()

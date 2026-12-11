"""
Step 6 (PRE Heterogeneous-Frequency Robustness): Quenched Natural Frequency Disorder
(`experiments/exp6_heterogeneous_freq.py`)

Tests whether the asymmetric small-world synchronization island and degree-preserving
advantage survive under non-identical oscillator natural frequencies:
  dtheta_i/dt = omega_i
              + (sigma1 / k1_mean) sum_j A^(1)_ij sin(theta_j - theta_i)
              + (sigma2 / (2! * k2_mean)) sum_{j,l} A^(2)_ijl sin(theta_j + theta_l - 2*theta_i)
with zero-sum centered Gaussian frequencies omega_i ~ N(0, gamma^2), sum_i omega_i == 0.

Evaluates phase-locked coherent synchronization basin:
  is_phase_locked = (max_i |dtheta_i - mean_j(dtheta_j)| < 1e-2)
  is_coherent_sync = is_phase_locked & (R1 > 0.92)
across gamma in [0.00, 0.01, 0.02, 0.04, 0.06, 0.09, 0.12, 0.16, 0.20] and 5 canonical
topologies at sigma_delta in {0.25, 0.40}.
Implements atomic per-grid-point checkpointing (`data/exp6_heterogeneous_freq.{npz,csv}`).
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
    derive_point_seeds,
    ensure_dirs,
    rewire_hypergraph_degree_preserving,
)

GAMMA_GRID = [0.00, 0.01, 0.02, 0.04, 0.06, 0.09, 0.12, 0.16, 0.20]

# (regime_id, name, p1, p2, rewire_mode)
REGIMES = [
    (0, "ring_p0", 0.00, 0.00, "ws"),
    (1, "ws_p1_0.20", 0.20, 0.00, "ws"),
    (2, "ws_p1_0.60", 0.60, 0.00, "ws"),
    (3, "dp_p1_0.60", 0.60, 0.00, "degree_preserving"),
    (4, "ws_p2_0.20", 0.00, 0.20, "ws"),
]


@torch.no_grad()
def run_heterogeneous_multi_graph_gpu(
    N: int,
    graphs_and_omegas: Sequence[Tuple[list, list, np.ndarray, int]],
    sigma1: float,
    sigma2: float,
    k1_mean: float,
    k2_mean: float,
    n_trials: int = 1024,
    dt: float = 0.05,
    T_max: float = 600.0,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> List[Dict[str, float]]:
    """
    Integrates M independent (hypergraph, quenched_omega) realizations across `n_trials`
    random initial conditions in a coalesced `(M * N, n_trials)` tensor on GPU.
    """
    M = len(graphs_and_omegas)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    theta_blocks = []
    omega_blocks = []
    dir_e_tgt, dir_e_nbr = [], []
    dir_t_tgt, dir_t_p1, dir_t_p2 = [], [], []

    for m, (edges, triangles, omega_np, seed_m) in enumerate(graphs_and_omegas):
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed_m))
        th_m = (torch.rand((N, n_trials), generator=gen, device=dev, dtype=dtype) * 2.0 - 1.0) * math.pi
        theta_blocks.append(th_m)
        omega_blocks.append(torch.tensor(omega_np, dtype=dtype, device=dev).unsqueeze(1))

        offset = m * N
        for u, v in edges:
            ou, ov = offset + u, offset + v
            dir_e_tgt.extend((ou, ov))
            dir_e_nbr.extend((ov, ou))
        for u, v, w in triangles:
            ou, ov, ow = offset + u, offset + v, offset + w
            dir_t_tgt.extend((ou, ov, ow))
            dir_t_p1.extend((ov, ou, ou))
            dir_t_p2.extend((ow, ow, ov))

    theta = torch.cat(theta_blocks, dim=0)   # (M * N, n_trials)
    omega_vec = torch.cat(omega_blocks, dim=0)  # (M * N, 1) broadcast across trials

    has_e1 = len(dir_e_tgt) > 0 and sigma1 != 0.0 and k1_mean > 0.0
    has_e2 = len(dir_t_tgt) > 0 and sigma2 != 0.0 and k2_mean > 0.0

    if has_e1:
        e_tgt = torch.tensor(dir_e_tgt, dtype=torch.long, device=dev)
        e_nbr = torch.tensor(dir_e_nbr, dtype=torch.long, device=dev)
        c1 = float(sigma1 / k1_mean)
    if has_e2:
        t_tgt = torch.tensor(dir_t_tgt, dtype=torch.long, device=dev)
        t_p1 = torch.tensor(dir_t_p1, dtype=torch.long, device=dev)
        t_p2 = torch.tensor(dir_t_p2, dtype=torch.long, device=dev)
        c2 = float(sigma2 / k2_mean)

    def rhs(th: torch.Tensor) -> torch.Tensor:
        dth = omega_vec.expand_as(th).clone()
        if has_e1:
            dth.index_add_(0, e_tgt, torch.sin(th[e_nbr] - th[e_tgt]) * c1)
        if has_e2:
            dth.index_add_(0, t_tgt, torch.sin(th[t_p1] + th[t_p2] - 2.0 * th[t_tgt]) * c2)
        return dth

    n_steps = int(round(T_max / dt))
    for step in range(1, n_steps + 1):
        k1 = rhs(theta)
        k2 = rhs(theta + 0.5 * dt * k1)
        k3 = rhs(theta + 0.5 * dt * k2)
        k4 = rhs(theta + dt * k3)
        theta = theta + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if step % 50 == 0:
            theta = torch.remainder(theta + math.pi, 2.0 * math.pi) - math.pi

    vel_3d = rhs(theta).view(M, N, n_trials)
    mean_freq = vel_3d.mean(dim=1, keepdim=True)
    freq_spread = (vel_3d - mean_freq).abs().max(dim=1).values
    is_locked = freq_spread < 1e-2

    th_3d = theta.view(M, N, n_trials)
    R1 = torch.sqrt(torch.cos(th_3d).mean(dim=1) ** 2 + torch.sin(th_3d).mean(dim=1) ** 2)
    R2 = torch.sqrt(torch.cos(2.0 * th_3d).mean(dim=1) ** 2 + torch.sin(2.0 * th_3d).mean(dim=1) ** 2)

    is_coh_sync = is_locked & (R1 > 0.92)
    is_twocl = is_locked & (~is_coh_sync) & (R2 > 0.90)

    out = []
    for m in range(M):
        out.append({
            "basin_locked_sync": float(is_coh_sync[m].float().mean().item()),
            "basin_locked_any": float(is_locked[m].float().mean().item()),
            "basin_two_cluster": float(is_twocl[m].float().mean().item()),
            "mean_R1": float(R1[m].mean().item()),
            "mean_R2": float(R2[m].mean().item()),
        })
    return out


def run_exp6(
    N: int = 83,
    r: int = 2,
    n_realizations: int = 16,
    n_trials: int = 1024,
    dt: float = 0.05,
    T_max: float = 600.0,
    master_seed: int = 202660,
    device: str = "cuda",
    force_restart: bool = False,
) -> bool:
    base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N, r)
    sigma_deltas = [0.25, 0.40]

    grid = []
    for sd in sigma_deltas:
        for reg_id, reg_name, p1, p2, rmode in REGIMES:
            for gamma in GAMMA_GRID:
                grid.append((float(sd), reg_id, reg_name, float(p1), float(p2), rmode, float(gamma)))
    n_pts = len(grid)

    csv_cols = [
        "idx", "sigma_delta", "regime", "rewire_mode", "p1", "p2", "gamma",
        "lin_stab_mean", "kramers_inv_lam2_sq",
        "basin_locked_sync_mean", "basin_locked_sync_std",
        "basin_locked_any_mean", "basin_two_cluster_mean",
        "mean_R1", "mean_R2", "wall_sec",
    ]
    ckpt = AtomicGridCheckpoint(
        stem="exp6_heterogeneous_freq",
        n_points=n_pts,
        metadata={
            "experiment": "exp6_heterogeneous_freq",
            "N": N,
            "r": r,
            "n_points": n_pts,
            "n_realizations": n_realizations,
            "n_trials": n_trials,
            "gamma_grid": GAMMA_GRID,
            "regimes": [r[1] for r in REGIMES],
        },
        field_shapes={
            "sigma_delta": (n_pts,),
            "regime_id": (n_pts,),
            "p1": (n_pts,),
            "p2": (n_pts,),
            "gamma": (n_pts,),
            "lin_stab_mean": (n_pts,),
            "inv_lam_sq_sum_mean": (n_pts,),
            "basin_locked_sync_mean": (n_pts,),
            "basin_locked_sync_std": (n_pts,),
            "basin_locked_any_mean": (n_pts,),
            "basin_two_cluster_mean": (n_pts,),
            "mean_R1": (n_pts,),
            "mean_R2": (n_pts,),
            "wall_sec": (n_pts,),
        },
        field_dtypes={"regime_id": np.int32},
        csv_columns=csv_cols,
        data_dir=DATA_DIR,
        force_restart=force_restart,
    )

    reg_lookup = {r[0]: (r[1], r[4]) for r in REGIMES}

    def make_csv_row(i: int, arrs: dict) -> dict:
        rname, rmode = reg_lookup[int(arrs["regime_id"][i])]
        return {
            "idx": i,
            "sigma_delta": f"{arrs['sigma_delta'][i]:.2f}",
            "regime": rname,
            "rewire_mode": rmode,
            "p1": f"{arrs['p1'][i]:.2f}",
            "p2": f"{arrs['p2'][i]:.2f}",
            "gamma": f"{arrs['gamma'][i]:.3f}",
            "lin_stab_mean": f"{arrs['lin_stab_mean'][i]:.6f}",
            "kramers_inv_lam2_sq": f"{arrs['inv_lam_sq_sum_mean'][i]:.3f}",
            "basin_locked_sync_mean": f"{arrs['basin_locked_sync_mean'][i]:.5f}",
            "basin_locked_sync_std": f"{arrs['basin_locked_sync_std'][i]:.5f}",
            "basin_locked_any_mean": f"{arrs['basin_locked_any_mean'][i]:.5f}",
            "basin_two_cluster_mean": f"{arrs['basin_two_cluster_mean'][i]:.5f}",
            "mean_R1": f"{arrs['mean_R1'][i]:.5f}",
            "mean_R2": f"{arrs['mean_R2'][i]:.5f}",
            "wall_sec": f"{arrs['wall_sec'][i]:.2f}",
        }

    print(
        f"=== [Exp6] Heterogeneous Natural Frequencies Disorder (M={n_realizations}, B={n_trials}) "
        f"({ckpt.n_completed}/{n_pts} done) ===",
        flush=True,
    )
    with GracefulInterruptHandler() as handler:
        for idx, (sd, reg_id, reg_name, p1, p2, rmode, gamma) in enumerate(grid):
            if ckpt.is_done(idx):
                continue
            t0 = time.time()
            s1, s2 = 1.0 - sd, sd
            seeds = derive_point_seeds(master_seed, 600, idx, n_realizations)
            rewire_fn = cp.rewire_hypergraph if rmode == "ws" else rewire_hypergraph_degree_preserving

            lin_stabs = []
            inv_sq_sums = []
            batch = []
            for graph_rng, torch_seed in seeds:
                if p1 == 0.0 and p2 == 0.0:
                    ew, tw = base_e, base_t
                else:
                    ew, tw = rewire_fn(N, base_e, base_t, p1, p2, graph_rng)
                ls, eigvals = cp.compute_linear_stability(N, ew, tw, s1, s2, k1_m, k2_m)
                lin_stabs.append(ls)
                # Tr((J^+)^2) = sum_{k=0}^{N-2} 1 / eigvals[k]^2
                inv_sq_sums.append(float(np.sum(1.0 / np.maximum(-eigvals[:-1], 1e-12) ** 2) / N))

                if gamma > 0.0:
                    om = graph_rng.normal(0.0, gamma, size=N)
                    om -= np.mean(om)
                else:
                    om = np.zeros(N, dtype=np.float64)
                batch.append((ew, tw, om, torch_seed))

            res_list = run_heterogeneous_multi_graph_gpu(
                N=N,
                graphs_and_omegas=batch,
                sigma1=s1,
                sigma2=s2,
                k1_mean=k1_m,
                k2_mean=k2_m,
                n_trials=n_trials,
                dt=dt,
                T_max=T_max,
                device=device,
                dtype=torch.float32,
            )
            elapsed = time.time() - t0
            sync_arr = [r["basin_locked_sync"] for r in res_list]
            ddof = 1 if n_realizations > 1 else 0
            ckpt.record_and_save(
                idx,
                {
                    "sigma_delta": sd,
                    "regime_id": reg_id,
                    "p1": p1,
                    "p2": p2,
                    "gamma": gamma,
                    "lin_stab_mean": float(np.mean(lin_stabs)),
                    "inv_lam_sq_sum_mean": float(np.mean(inv_sq_sums)),
                    "basin_locked_sync_mean": float(np.mean(sync_arr)),
                    "basin_locked_sync_std": float(np.std(sync_arr, ddof=ddof)),
                    "basin_locked_any_mean": float(np.mean([r["basin_locked_any"] for r in res_list])),
                    "basin_two_cluster_mean": float(np.mean([r["basin_two_cluster"] for r in res_list])),
                    "mean_R1": float(np.mean([r["mean_R1"] for r in res_list])),
                    "mean_R2": float(np.mean([r["mean_R2"] for r in res_list])),
                    "wall_sec": elapsed,
                },
                csv_row_fn=make_csv_row,
            )
            print(
                f"  [{idx + 1:2d}/{n_pts}] sd={sd:.2f} {reg_name:<11} gamma={gamma:.3f} | "
                f"-lam2={np.mean(lin_stabs):.5f} | LockSync={np.mean(sync_arr):.4f} | "
                f"R1={np.mean([r['mean_R1'] for r in res_list]):.4f} | {elapsed:.2f}s",
                flush=True,
            )
            if handler.interrupted:
                print(f"[Exp6] Paused cleanly at {ckpt.n_completed}/{n_pts}.")
                return False
    print("[Exp6] Completed heterogeneous frequency sweep successfully.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 6: Heterogeneous natural frequencies check")
    parser.add_argument("--n-realizations", type=int, default=16)
    parser.add_argument("--n-trials", type=int, default=1024)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--t-max", type=float, default=600.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--force-restart", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    ok = run_exp6(
        n_realizations=args.n_realizations,
        n_trials=args.n_trials,
        dt=args.dt,
        T_max=args.t_max,
        device=args.device,
        force_restart=args.force_restart,
    )
    if not ok:
        sys.exit(130)


if __name__ == "__main__":
    main()

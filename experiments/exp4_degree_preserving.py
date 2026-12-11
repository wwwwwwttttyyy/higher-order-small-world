"""
Step 4 (PRE Upgrade): Degree-Preserving vs. Watts-Strogatz Rewiring Control
(`experiments/exp4_degree_preserving.py`)

Isolates topological degree-starvation pi-pinning from intrinsic higher-order phase
frustration by comparing head-to-head:
  - `rewire_id = 0` (`ws`): Watts-Strogatz endpoint rewiring (mean degrees conserved,
    local node degrees heterogeneous -> degree-starved nodes nucleate pi-clusters at high p1)
  - `rewire_id = 1` (`degree_preserving`): Maslov-Sneppen 1-simplex & 2-simplex swaps
    (every node strictly preserves k_i^(1) == 2r and k_i^(2) == 3*C(r,2))

Sweeps sigma_delta in {0.25, 0.40} across `p1_only`, `p2_only`, and `p1_eq_p2` with
heavy ensemble statistics (default M=24 realizations x B=2048 trials = 49,152 trajectories/pt).
Implements atomic per-grid-point checkpointing (`data/exp4_degree_preserving.{npz,csv}`).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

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
    ensure_dirs,
    evaluate_ensemble_point,
)

MODE_NAMES = {0: "p1_only", 1: "p2_only", 2: "p1_eq_p2"}
REWIRE_NAMES = {0: "ws", 1: "degree_preserving"}

DEFAULT_P_GRID = [
    0.00, 0.02, 0.05, 0.10, 0.16,
    0.25, 0.38, 0.55, 0.75, 1.00,
]
DEFAULT_SIGMA_DELTAS = [0.25, 0.40]


def run_exp4(
    N: int = 83,
    r: int = 2,
    n_realizations: int = 16,
    n_trials: int = 1024,
    dt: float = 0.05,
    T_max: float = 600.0,
    master_seed: int = 202640,
    device: str = "cuda",
    force_restart: bool = False,
) -> bool:
    base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N, r)

    grid = []
    for sd in DEFAULT_SIGMA_DELTAS:
        for rew_id in (0, 1):
            for mode_id in (0, 1, 2):
                for p in DEFAULT_P_GRID:
                    p1 = p if mode_id in (0, 2) else 0.0
                    p2 = p if mode_id in (1, 2) else 0.0
                    grid.append((float(sd), int(rew_id), int(mode_id), float(p), float(p1), float(p2)))

    n_pts = len(grid)
    csv_cols = [
        "idx", "sigma_delta", "rewire_type", "mode", "p", "p1", "p2",
        "rewired_e1_frac", "rewired_e2_frac",
        "lin_stab_mean", "lin_stab_std",
        "basin_sync_mean", "basin_sync_std",
        "basin_twisted_mean", "basin_twisted_std",
        "basin_two_cluster_mean", "basin_two_cluster_std",
        "basin_other_mean", "basin_other_std",
        "pinned_node_frac", "prob_any_pinned",
        "mean_R1", "mean_R2", "fixed_point_frac", "wall_sec",
    ]

    ckpt = AtomicGridCheckpoint(
        stem="exp4_degree_preserving",
        n_points=n_pts,
        metadata={
            "experiment": "exp4_degree_preserving",
            "N": N,
            "r": r,
            "n_points": n_pts,
            "n_realizations": n_realizations,
            "n_trials": n_trials,
            "dt": dt,
            "T_max": T_max,
            "p_grid": DEFAULT_P_GRID,
            "sigma_deltas": DEFAULT_SIGMA_DELTAS,
        },
        field_shapes={
            "sigma_delta": (n_pts,),
            "rewire_id": (n_pts,),
            "mode_id": (n_pts,),
            "p": (n_pts,),
            "p1": (n_pts,),
            "p2": (n_pts,),
            "rewired_e1_frac": (n_pts,),
            "rewired_e2_frac": (n_pts,),
            "lin_stab_mean": (n_pts,),
            "lin_stab_std": (n_pts,),
            "lambda_max_mean": (n_pts,),
            "basin_sync_mean": (n_pts,),
            "basin_sync_std": (n_pts,),
            "basin_twisted_mean": (n_pts,),
            "basin_twisted_std": (n_pts,),
            "basin_two_cluster_mean": (n_pts,),
            "basin_two_cluster_std": (n_pts,),
            "basin_other_mean": (n_pts,),
            "basin_other_std": (n_pts,),
            "pinned_node_frac": (n_pts,),
            "prob_any_pinned": (n_pts,),
            "mean_R1": (n_pts,),
            "mean_R2": (n_pts,),
            "mean_sync_time": (n_pts,),
            "fixed_point_frac": (n_pts,),
            "wall_sec": (n_pts,),
        },
        field_dtypes={"rewire_id": np.int32, "mode_id": np.int32},
        csv_columns=csv_cols,
        data_dir=DATA_DIR,
        force_restart=force_restart,
    )

    def make_csv_row(i: int, arrs: dict) -> dict:
        return {
            "idx": i,
            "sigma_delta": f"{arrs['sigma_delta'][i]:.3f}",
            "rewire_type": REWIRE_NAMES[int(arrs["rewire_id"][i])],
            "mode": MODE_NAMES[int(arrs["mode_id"][i])],
            "p": f"{arrs['p'][i]:.4f}",
            "p1": f"{arrs['p1'][i]:.4f}",
            "p2": f"{arrs['p2'][i]:.4f}",
            "rewired_e1_frac": f"{arrs['rewired_e1_frac'][i]:.4f}",
            "rewired_e2_frac": f"{arrs['rewired_e2_frac'][i]:.4f}",
            "lin_stab_mean": f"{arrs['lin_stab_mean'][i]:.6f}",
            "lin_stab_std": f"{arrs['lin_stab_std'][i]:.6f}",
            "basin_sync_mean": f"{arrs['basin_sync_mean'][i]:.5f}",
            "basin_sync_std": f"{arrs['basin_sync_std'][i]:.5f}",
            "basin_twisted_mean": f"{arrs['basin_twisted_mean'][i]:.5f}",
            "basin_twisted_std": f"{arrs['basin_twisted_std'][i]:.5f}",
            "basin_two_cluster_mean": f"{arrs['basin_two_cluster_mean'][i]:.5f}",
            "basin_two_cluster_std": f"{arrs['basin_two_cluster_std'][i]:.5f}",
            "basin_other_mean": f"{arrs['basin_other_mean'][i]:.5f}",
            "basin_other_std": f"{arrs['basin_other_std'][i]:.5f}",
            "pinned_node_frac": f"{arrs['pinned_node_frac'][i]:.5f}",
            "prob_any_pinned": f"{arrs['prob_any_pinned'][i]:.4f}",
            "mean_R1": f"{arrs['mean_R1'][i]:.5f}",
            "mean_R2": f"{arrs['mean_R2'][i]:.5f}",
            "fixed_point_frac": f"{arrs['fixed_point_frac'][i]:.5f}",
            "wall_sec": f"{arrs['wall_sec'][i]:.2f}",
        }

    print(
        f"=== [Exp4] Degree-Preserving vs WS Control (M={n_realizations}, B={n_trials}, "
        f"{n_realizations * n_trials} trajs/pt) ({ckpt.n_completed}/{n_pts} done) ===",
        flush=True,
    )
    with GracefulInterruptHandler() as handler:
        for idx, (sd, rew_id, mode_id, p, p1, p2) in enumerate(grid):
            if ckpt.is_done(idx):
                continue
            t0 = time.time()
            s1, s2 = 1.0 - sd, sd
            stats = evaluate_ensemble_point(
                N=N,
                base_edges=base_e,
                base_triangles=base_t,
                k1_mean=k1_m,
                k2_mean=k2_m,
                sigma1=s1,
                sigma2=s2,
                p1=p1,
                p2=p2,
                n_realizations=n_realizations,
                n_trials=n_trials,
                dt=dt,
                T_max=T_max,
                master_seed=master_seed,
                exp_tag=400,
                point_idx=idx,
                device=device,
                dtype=torch.float32,
                coupling_mode="symmetric",
                rewire_mode=REWIRE_NAMES[rew_id],
            )
            elapsed = time.time() - t0
            ckpt.record_and_save(
                idx,
                {
                    "sigma_delta": sd,
                    "rewire_id": rew_id,
                    "mode_id": mode_id,
                    "p": p,
                    "p1": p1,
                    "p2": p2,
                    "wall_sec": elapsed,
                    **stats,
                },
                csv_row_fn=make_csv_row,
            )
            rtag = "WS" if rew_id == 0 else "DP"
            print(
                f"  [{idx + 1:3d}/{n_pts}] sd={sd:.2f} {rtag} {MODE_NAMES[mode_id]:<8} p={p:.2f} | "
                f"-lam2={stats['lin_stab_mean']:.5f} | Sync={stats['basin_sync_mean']:.4f}±{stats['basin_sync_std']:.4f} | "
                f"2Cl={stats['basin_two_cluster_mean']:.4f} | PinProb={stats['prob_any_pinned']:.2f} | "
                f"{elapsed:.2f}s",
                flush=True,
            )
            if handler.interrupted:
                print(f"[Exp4] Paused cleanly at {ckpt.n_completed}/{n_pts}.")
                return False
    print("[Exp4] Completed Degree-Preserving vs WS control sweep successfully.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4: Degree-preserving vs WS control")
    parser.add_argument("--n-realizations", type=int, default=16)
    parser.add_argument("--n-trials", type=int, default=1024)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--t-max", type=float, default=600.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--force-restart", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    ok = run_exp4(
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

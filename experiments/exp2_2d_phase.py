"""
Step 2: Full 2D (p1, p2) Phase Diagram (`experiments/exp2_2d_phase.py`)

Maps the joint small-world parameter plane (p1, p2) in [0, 1]^2 at N=83, r=2,
(sigma1, sigma2) = (0.3, 0.7) (sigma_delta = 0.7), quantifying:
  - Local linear stability -lambda_2(p1, p2)
  - Global synchronization basin S_B^sync(p1, p2)
  - Competing twisted-state basin S_B^twisted(p1, p2)
  - Competing two-cluster basin S_B^2clust(p1, p2)

Uses a non-uniform 13x13 = 169 grid resolving both the sharp small-world onset
near p1, p2 <= 0.2 and the global saturation regime up to p1, p2 = 1.0.
Implements atomic per-grid-point checkpointing (`data/exp2_2d_phase.npz` & `.csv`).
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

DEFAULT_2D_AXIS = [
    0.00, 0.02, 0.05, 0.10, 0.15, 0.22,
    0.32, 0.45, 0.60, 0.80, 1.00,
]


def run_exp2(
    N: int = 83,
    r: int = 2,
    sigma_delta: float = 0.40,
    n_realizations: int = 8,
    n_trials: int = 1024,
    dt: float = 0.05,
    T_max: float = 600.0,
    master_seed: int = 202620,
    device: str = "cuda",
    force_restart: bool = False,
) -> bool:
    base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N, r)
    s1, s2 = 1.0 - sigma_delta, sigma_delta

    axis = DEFAULT_2D_AXIS
    n_axis = len(axis)
    grid = []
    for i1, p1 in enumerate(axis):
        for i2, p2 in enumerate(axis):
            grid.append((i1, i2, float(p1), float(p2)))

    n_pts = len(grid)
    csv_cols = [
        "idx", "i_p1", "i_p2", "p1", "p2",
        "lin_stab_mean", "lin_stab_std", "lambda_max_mean",
        "basin_sync_mean", "basin_sync_std",
        "basin_twisted_mean", "basin_twisted_std",
        "basin_two_cluster_mean", "basin_two_cluster_std",
        "basin_other_mean", "basin_other_std",
        "mean_R1", "mean_R2", "mean_sync_time", "fixed_point_frac", "wall_sec",
    ]

    ckpt = AtomicGridCheckpoint(
        stem="exp2_2d_phase",
        n_points=n_pts,
        metadata={
            "experiment": "exp2_2d_phase",
            "N": N,
            "r": r,
            "sigma_delta": sigma_delta,
            "sigma1": s1,
            "sigma2": s2,
            "n_axis": n_axis,
            "axis": axis,
            "n_points": n_pts,
            "n_realizations": n_realizations,
            "n_trials": n_trials,
            "dt": dt,
            "T_max": T_max,
        },
        field_shapes={
            "i_p1": (n_pts,),
            "i_p2": (n_pts,),
            "p1": (n_pts,),
            "p2": (n_pts,),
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
            "mean_R1": (n_pts,),
            "mean_R2": (n_pts,),
            "mean_sync_time": (n_pts,),
            "fixed_point_frac": (n_pts,),
            "wall_sec": (n_pts,),
        },
        field_dtypes={"i_p1": np.int32, "i_p2": np.int32},
        csv_columns=csv_cols,
        data_dir=DATA_DIR,
        force_restart=force_restart,
    )

    def make_csv_row(i: int, arrs: dict) -> dict:
        return {
            "idx": i,
            "i_p1": int(arrs["i_p1"][i]),
            "i_p2": int(arrs["i_p2"][i]),
            "p1": f"{arrs['p1'][i]:.4f}",
            "p2": f"{arrs['p2'][i]:.4f}",
            "lin_stab_mean": f"{arrs['lin_stab_mean'][i]:.6f}",
            "lin_stab_std": f"{arrs['lin_stab_std'][i]:.6f}",
            "lambda_max_mean": f"{arrs['lambda_max_mean'][i]:.6f}",
            "basin_sync_mean": f"{arrs['basin_sync_mean'][i]:.5f}",
            "basin_sync_std": f"{arrs['basin_sync_std'][i]:.5f}",
            "basin_twisted_mean": f"{arrs['basin_twisted_mean'][i]:.5f}",
            "basin_twisted_std": f"{arrs['basin_twisted_std'][i]:.5f}",
            "basin_two_cluster_mean": f"{arrs['basin_two_cluster_mean'][i]:.5f}",
            "basin_two_cluster_std": f"{arrs['basin_two_cluster_std'][i]:.5f}",
            "basin_other_mean": f"{arrs['basin_other_mean'][i]:.5f}",
            "basin_other_std": f"{arrs['basin_other_std'][i]:.5f}",
            "mean_R1": f"{arrs['mean_R1'][i]:.5f}",
            "mean_R2": f"{arrs['mean_R2'][i]:.5f}",
            "mean_sync_time": f"{arrs['mean_sync_time'][i]:.2f}",
            "fixed_point_frac": f"{arrs['fixed_point_frac'][i]:.5f}",
            "wall_sec": f"{arrs['wall_sec'][i]:.2f}",
        }

    print(
        f"=== [Exp2] 2D (p1, p2) Phase Diagram ({n_axis}x{n_axis}={n_pts}, sd={sigma_delta:.2f}, "
        f"M={n_realizations}, B={n_trials}) ({ckpt.n_completed}/{n_pts} done) ===",
        flush=True,
    )
    with GracefulInterruptHandler() as handler:
        for idx, (i1, i2, p1, p2) in enumerate(grid):
            if ckpt.is_done(idx):
                continue
            t0 = time.time()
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
                exp_tag=200,
                point_idx=idx,
                device=device,
                dtype=torch.float32,
                coupling_mode="symmetric",
            )
            elapsed = time.time() - t0
            ckpt.record_and_save(
                idx,
                {
                    "i_p1": i1,
                    "i_p2": i2,
                    "p1": p1,
                    "p2": p2,
                    "wall_sec": elapsed,
                    **stats,
                },
                csv_row_fn=make_csv_row,
            )
            print(
                f"  [{idx + 1:3d}/{n_pts}] (p1={p1:.2f}, p2={p2:.2f}) | "
                f"-lam2={stats['lin_stab_mean']:.5f} | Sync={stats['basin_sync_mean']:.4f} | "
                f"Twist={stats['basin_twisted_mean']:.4f} | 2Cl={stats['basin_two_cluster_mean']:.4f} | "
                f"{elapsed:.2f}s",
                flush=True,
            )
            if handler.interrupted:
                print(f"[Exp2] Paused cleanly at {ckpt.n_completed}/{n_pts}. Re-run to resume.")
                return False
    print("[Exp2] Completed 2D phase diagram sweep successfully.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: 2D (p1, p2) phase diagram")
    parser.add_argument("--sigma-delta", type=float, default=0.40)
    parser.add_argument("--n-realizations", type=int, default=8)
    parser.add_argument("--n-trials", type=int, default=1024)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--t-max", type=float, default=600.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--force-restart", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    ok = run_exp2(
        sigma_delta=args.sigma_delta,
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

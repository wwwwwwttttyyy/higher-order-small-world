"""
Step 1: High-Resolution 1D Small-World Rewiring Sweeps (`experiments/exp1_1d_slices.py`)

Compares three rewiring trajectories:
  - Mode 0 (`p1_only`):   (p1 = p, p2 = 0)  — pairwise shortcuts only
  - Mode 1 (`p2_only`):   (p1 = 0, p2 = p)  — triadic shortcuts only
  - Mode 2 (`p1_eq_p2`):  (p1 = p, p2 = p)  — coupled small-world shortcuts

across four physically distinct higher-order coupling ratios `sigma_delta`
(with conserved budget sigma1 = 1 - sigma_delta, sigma2 = sigma_delta):
  - sigma_delta = 0.25 (below analytical two-cluster threshold 1/3)
  - sigma_delta = 0.50 (balanced pairwise/triadic coupling)
  - sigma_delta = 0.70 (canonical Sci. Adv. 2024 higher-order regime)
  - sigma_delta = 0.85 (strongly triadic-dominated double-well regime)

Implements atomic per-grid-point checkpointing (`data/exp1_1d_slices.npz` & `.csv`).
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

DEFAULT_P_GRID = [
    0.00, 0.01, 0.02, 0.04, 0.07, 0.10, 0.15,
    0.20, 0.30, 0.45, 0.60, 0.80, 1.00,
]
DEFAULT_SIGMA_DELTAS = [0.25, 0.40, 0.50, 0.70]


def run_exp1(
    N: int = 83,
    r: int = 2,
    n_realizations: int = 8,
    n_trials: int = 1024,
    dt: float = 0.05,
    T_max: float = 600.0,
    master_seed: int = 202610,
    device: str = "cuda",
    force_restart: bool = False,
) -> bool:
    base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N, r)

    grid = []
    for sd in DEFAULT_SIGMA_DELTAS:
        for mode_id in (0, 1, 2):
            for p in DEFAULT_P_GRID:
                p1 = p if mode_id in (0, 2) else 0.0
                p2 = p if mode_id in (1, 2) else 0.0
                grid.append((float(sd), int(mode_id), float(p), float(p1), float(p2)))

    n_pts = len(grid)
    csv_cols = [
        "idx", "sigma_delta", "sigma1", "sigma2", "mode", "p", "p1", "p2",
        "lin_stab_mean", "lin_stab_std", "lambda_max_mean",
        "basin_sync_mean", "basin_sync_std",
        "basin_twisted_mean", "basin_twisted_std",
        "basin_two_cluster_mean", "basin_two_cluster_std",
        "basin_other_mean", "basin_other_std",
        "mean_R1", "mean_R2", "mean_sync_time", "fixed_point_frac", "wall_sec",
    ]

    ckpt = AtomicGridCheckpoint(
        stem="exp1_1d_slices",
        n_points=n_pts,
        metadata={
            "experiment": "exp1_1d_slices",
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
            "sigma1": (n_pts,),
            "sigma2": (n_pts,),
            "mode_id": (n_pts,),
            "p": (n_pts,),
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
        field_dtypes={"mode_id": np.int32},
        csv_columns=csv_cols,
        data_dir=DATA_DIR,
        force_restart=force_restart,
    )

    def make_csv_row(i: int, arrs: dict) -> dict:
        return {
            "idx": i,
            "sigma_delta": f"{arrs['sigma_delta'][i]:.3f}",
            "sigma1": f"{arrs['sigma1'][i]:.3f}",
            "sigma2": f"{arrs['sigma2'][i]:.3f}",
            "mode": MODE_NAMES[int(arrs["mode_id"][i])],
            "p": f"{arrs['p'][i]:.4f}",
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
        f"=== [Exp1] 1D Small-World Slices (N={N}, r={r}, M={n_realizations}, B={n_trials}) "
        f"({ckpt.n_completed}/{n_pts} done) ===",
        flush=True,
    )
    with GracefulInterruptHandler() as handler:
        for idx, (sd, mode_id, p, p1, p2) in enumerate(grid):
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
                exp_tag=100,
                point_idx=idx,
                device=device,
                dtype=torch.float32,
                coupling_mode="symmetric",
            )
            elapsed = time.time() - t0
            record = {
                "sigma_delta": sd,
                "sigma1": s1,
                "sigma2": s2,
                "mode_id": mode_id,
                "p": p,
                "p1": p1,
                "p2": p2,
                "wall_sec": elapsed,
                **stats,
            }
            ckpt.record_and_save(idx, record, csv_row_fn=make_csv_row)
            print(
                f"  [{idx + 1:3d}/{n_pts}] sd={sd:.2f} {MODE_NAMES[mode_id]:<8} p={p:.3f} | "
                f"-lam2={stats['lin_stab_mean']:.5f}±{stats['lin_stab_std']:.5f} | "
                f"Sync={stats['basin_sync_mean']:.4f}±{stats['basin_sync_std']:.4f} | "
                f"Twist={stats['basin_twisted_mean']:.4f} | 2Cl={stats['basin_two_cluster_mean']:.4f} | "
                f"{elapsed:.2f}s",
                flush=True,
            )
            if handler.interrupted:
                print(f"[Exp1] Paused cleanly at {ckpt.n_completed}/{n_pts}. Re-run to resume.")
                return False
    print("[Exp1] Completed all 1D slice sweeps successfully.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: High-res 1D rewiring sweeps")
    parser.add_argument("--n-realizations", type=int, default=8)
    parser.add_argument("--n-trials", type=int, default=1024)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--t-max", type=float, default=600.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--force-restart", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    ok = run_exp1(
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

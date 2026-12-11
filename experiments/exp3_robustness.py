"""
Step 3: Structural & Mechanistic Robustness Suite (`experiments/exp3_robustness.py`)

Conducts three decisive robustness & causal control experiments at sigma_delta = 0.70
(sigma1 = 0.3, sigma2 = 0.7):
  - Variant 0 (`N83_r2_sym`):   Baseline reference (N = 83, r = 2, symmetric sin(tv+tw-2tu))
  - Variant 1 (`N167_r2_sym`):  Finite-size scaling check (N = 167, r = 2, T_max scaled to 1200)
  - Variant 2 (`N83_r3_sym`):   Denser simplicial range check (N = 83, r = 3, k1=6, k2=9)
  - Variant 3 (`N83_r2_asym`):  Asymmetric triadic coupling sin(2*theta_j - theta_l - theta_i)
                                causal control breaking the -2*theta_i pi-cluster double well

Each variant sweeps all three 1D rewiring protocols (`p1_only`, `p2_only`, `p1_eq_p2`).
Implements atomic per-grid-point checkpointing (`data/exp3_robustness.npz` & `.csv`).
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

ROBUSTNESS_P_GRID = [0.00, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00]

# (variant_id, variant_name, N, r, coupling_mode, T_max_multiplier)
VARIANTS = [
    (0, "N83_r2_sym", 83, 2, "symmetric", 1.0),
    (1, "N167_r2_sym", 167, 2, "symmetric", 2.0),
    (2, "N83_r3_sym", 83, 3, "symmetric", 1.0),
    (3, "N83_r2_asym", 83, 2, "asymmetric", 1.0),
]


def run_exp3(
    sigma_delta: float = 0.40,
    n_realizations: int = 8,
    n_trials: int = 1024,
    dt: float = 0.05,
    base_T_max: float = 600.0,
    master_seed: int = 202630,
    device: str = "cuda",
    force_restart: bool = False,
) -> bool:
    s1, s2 = 1.0 - sigma_delta, sigma_delta

    base_topologies = {}
    for vid, vname, N, r, c_mode, t_mult in VARIANTS:
        base_topologies[vid] = cp.build_ring_hypergraph(N, r)

    grid = []
    for vid, vname, N, r, c_mode, t_mult in VARIANTS:
        for mode_id in (0, 1, 2):
            for p in ROBUSTNESS_P_GRID:
                p1 = p if mode_id in (0, 2) else 0.0
                p2 = p if mode_id in (1, 2) else 0.0
                grid.append((vid, vname, N, r, c_mode, base_T_max * t_mult, mode_id, float(p), float(p1), float(p2)))

    n_pts = len(grid)
    csv_cols = [
        "idx", "variant", "N", "r", "coupling", "T_max", "mode", "p", "p1", "p2",
        "lin_stab_mean", "lin_stab_std", "lambda_max_mean",
        "basin_sync_mean", "basin_sync_std",
        "basin_twisted_mean", "basin_twisted_std",
        "basin_two_cluster_mean", "basin_two_cluster_std",
        "basin_other_mean", "basin_other_std",
        "mean_R1", "mean_R2", "mean_sync_time", "fixed_point_frac", "wall_sec",
    ]

    ckpt = AtomicGridCheckpoint(
        stem="exp3_robustness",
        n_points=n_pts,
        metadata={
            "experiment": "exp3_robustness",
            "N": 83,  # primary reference N for metadata schema compatibility
            "r": 2,
            "sigma_delta": sigma_delta,
            "n_points": n_pts,
            "n_realizations": n_realizations,
            "n_trials": n_trials,
            "dt": dt,
            "base_T_max": base_T_max,
            "p_grid": ROBUSTNESS_P_GRID,
            "variants": [v[1] for v in VARIANTS],
        },
        field_shapes={
            "variant_id": (n_pts,),
            "N_val": (n_pts,),
            "r_val": (n_pts,),
            "is_asym": (n_pts,),
            "T_max_val": (n_pts,),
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
        field_dtypes={
            "variant_id": np.int32,
            "N_val": np.int32,
            "r_val": np.int32,
            "is_asym": np.int32,
            "mode_id": np.int32,
        },
        csv_columns=csv_cols,
        data_dir=DATA_DIR,
        force_restart=force_restart,
    )

    variant_lookup = {v[0]: v[1] for v in VARIANTS}

    def make_csv_row(i: int, arrs: dict) -> dict:
        return {
            "idx": i,
            "variant": variant_lookup[int(arrs["variant_id"][i])],
            "N": int(arrs["N_val"][i]),
            "r": int(arrs["r_val"][i]),
            "coupling": "asymmetric" if arrs["is_asym"][i] else "symmetric",
            "T_max": f"{arrs['T_max_val'][i]:.1f}",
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
        f"=== [Exp3] Robustness & Asymmetric Coupling Suite ({ckpt.n_completed}/{n_pts} done) ===",
        flush=True,
    )
    with GracefulInterruptHandler() as handler:
        for idx, (vid, vname, N, r, c_mode, t_max, mode_id, p, p1, p2) in enumerate(grid):
            if ckpt.is_done(idx):
                continue
            t0 = time.time()
            base_e, base_t, k1_m, k2_m = base_topologies[vid]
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
                T_max=t_max,
                master_seed=master_seed,
                exp_tag=300,
                point_idx=idx,
                device=device,
                dtype=torch.float32,
                coupling_mode=c_mode,
            )
            elapsed = time.time() - t0
            ckpt.record_and_save(
                idx,
                {
                    "variant_id": vid,
                    "N_val": N,
                    "r_val": r,
                    "is_asym": 1 if c_mode == "asymmetric" else 0,
                    "T_max_val": t_max,
                    "mode_id": mode_id,
                    "p": p,
                    "p1": p1,
                    "p2": p2,
                    "wall_sec": elapsed,
                    **stats,
                },
                csv_row_fn=make_csv_row,
            )
            print(
                f"  [{idx + 1:3d}/{n_pts}] {vname:<12} {MODE_NAMES[mode_id]:<8} p={p:.2f} | "
                f"-lam2={stats['lin_stab_mean']:.5f} | Sync={stats['basin_sync_mean']:.4f} | "
                f"Twist={stats['basin_twisted_mean']:.4f} | 2Cl={stats['basin_two_cluster_mean']:.4f} | "
                f"{elapsed:.2f}s",
                flush=True,
            )
            if handler.interrupted:
                print(f"[Exp3] Paused cleanly at {ckpt.n_completed}/{n_pts}. Re-run to resume.")
                return False
    print("[Exp3] Completed all robustness & asymmetric coupling sweeps successfully.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: Robustness & asymmetric coupling suite")
    parser.add_argument("--sigma-delta", type=float, default=0.40)
    parser.add_argument("--n-realizations", type=int, default=8)
    parser.add_argument("--n-trials", type=int, default=1024)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--base-t-max", type=float, default=600.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--force-restart", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    ok = run_exp3(
        sigma_delta=args.sigma_delta,
        n_realizations=args.n_realizations,
        n_trials=args.n_trials,
        dt=args.dt,
        base_T_max=args.base_t_max,
        device=args.device,
        force_restart=args.force_restart,
    )
    if not ok:
        sys.exit(130)


if __name__ == "__main__":
    main()

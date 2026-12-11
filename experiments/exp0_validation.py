"""
Step 0: Numerical Convergence Audit & Science Advances (2024) Baseline Reproduction
(`experiments/exp0_validation.py`)

Part A (`data/exp0_numerical_audit.npz` & `.csv`):
  Tests sensitivity to RK4 time step `dt` (0.05, 0.025, 0.01), integration horizon
  `T_max` (500, 1000), and floating-point precision (`FP32` vs `FP64`) on both the
  regular higher-order ring (p1=0, p2=0) and a rewired small-world hypergraph
  (p1=0.15, p2=0.15) at N=83, r=2, (sigma1, sigma2) = (0.3, 0.7).

Part B (`data/exp0_sciadv_baseline.npz` & `.csv`):
  Reproduces Zhang et al. (Science Advances 10, eado8049, 2024) "Deeper but smaller"
  phenomenon on the regular 2-simplicial ring (N=83, r=2, p1=p2=0) across:
    1) Conserved coupling budget: sigma1 = 1 - sigma_delta, sigma2 = sigma_delta in [0, 1]
    2) Additive triadic coupling: sigma1 = 1.0, sigma2 in [0, 2.5]

Supports daytime-only atomic per-grid-point checkpointing and Ctrl+C clean resume.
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
    derive_point_seeds,
    ensure_dirs,
    evaluate_ensemble_point,
)


def run_part_a_numerical_audit(
    n_trials: int = 4096,
    master_seed: int = 202600,
    device: str = "cuda",
    force_restart: bool = False,
) -> bool:
    """Returns True if completed all points, False if interrupted early."""
    N, r = 83, 2
    sigma1, sigma2 = 0.6, 0.4
    base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N, r)

    # Configurations: (label, p1, p2, dt, T_max, precision_str)
    audit_configs = [
        ("ring_dt0.05_T500_fp32", 0.0, 0.0, 0.05, 500.0, "fp32"),
        ("ring_dt0.025_T500_fp32", 0.0, 0.0, 0.025, 500.0, "fp32"),
        ("ring_dt0.05_T800_fp32", 0.0, 0.0, 0.05, 800.0, "fp32"),
        ("ring_dt0.05_T1200_fp32", 0.0, 0.0, 0.05, 1200.0, "fp32"),
        ("ring_dt0.05_T800_fp64", 0.0, 0.0, 0.05, 800.0, "fp64"),
        ("sw_dt0.05_T500_fp32", 0.15, 0.15, 0.05, 500.0, "fp32"),
        ("sw_dt0.025_T500_fp32", 0.15, 0.15, 0.025, 500.0, "fp32"),
        ("sw_dt0.01_T500_fp32", 0.15, 0.15, 0.01, 500.0, "fp32"),
        ("sw_dt0.05_T800_fp32", 0.15, 0.15, 0.05, 800.0, "fp32"),
        ("sw_dt0.05_T1200_fp32", 0.15, 0.15, 0.05, 1200.0, "fp32"),
        ("sw_dt0.05_T500_fp64", 0.15, 0.15, 0.05, 500.0, "fp64"),
        ("sw_dt0.025_T800_fp64", 0.15, 0.15, 0.025, 800.0, "fp64"),
    ]
    n_pts = len(audit_configs)

    # Pre-build one fixed small-world graph so all sw_* configs test the exact same topology & IC seed
    fixed_rng = np.random.default_rng(master_seed + 17)
    sw_edges, sw_triangles = cp.rewire_hypergraph(N, base_e, base_t, 0.15, 0.15, fixed_rng)

    csv_cols = [
        "idx", "label", "p1", "p2", "dt", "T_max", "precision",
        "lin_stab", "basin_sync", "basin_twisted", "basin_two_cluster",
        "basin_other", "mean_R1", "mean_R2", "mean_sync_time",
        "fixed_point_frac", "wall_sec",
    ]
    ckpt = AtomicGridCheckpoint(
        stem="exp0_numerical_audit",
        n_points=n_pts,
        metadata={
            "experiment": "exp0_numerical_audit",
            "N": N,
            "r": r,
            "n_points": n_pts,
            "n_trials": n_trials,
            "sigma1": sigma1,
            "sigma2": sigma2,
            "labels": [c[0] for c in audit_configs],
        },
        field_shapes={
            "p1": (n_pts,),
            "p2": (n_pts,),
            "dt": (n_pts,),
            "T_max": (n_pts,),
            "is_fp64": (n_pts,),
            "lin_stab": (n_pts,),
            "basin_sync": (n_pts,),
            "basin_twisted": (n_pts,),
            "basin_two_cluster": (n_pts,),
            "basin_other": (n_pts,),
            "mean_R1": (n_pts,),
            "mean_R2": (n_pts,),
            "mean_sync_time": (n_pts,),
            "fixed_point_frac": (n_pts,),
            "wall_sec": (n_pts,),
        },
        field_dtypes={"is_fp64": np.int32},
        csv_columns=csv_cols,
        data_dir=DATA_DIR,
        force_restart=force_restart,
    )

    def make_csv_row(i: int, arrs: dict) -> dict:
        return {
            "idx": i,
            "label": audit_configs[i][0],
            "p1": f"{arrs['p1'][i]:.3f}",
            "p2": f"{arrs['p2'][i]:.3f}",
            "dt": f"{arrs['dt'][i]:.4f}",
            "T_max": f"{arrs['T_max'][i]:.1f}",
            "precision": "fp64" if arrs["is_fp64"][i] else "fp32",
            "lin_stab": f"{arrs['lin_stab'][i]:.6f}",
            "basin_sync": f"{arrs['basin_sync'][i]:.5f}",
            "basin_twisted": f"{arrs['basin_twisted'][i]:.5f}",
            "basin_two_cluster": f"{arrs['basin_two_cluster'][i]:.5f}",
            "basin_other": f"{arrs['basin_other'][i]:.5f}",
            "mean_R1": f"{arrs['mean_R1'][i]:.5f}",
            "mean_R2": f"{arrs['mean_R2'][i]:.5f}",
            "mean_sync_time": f"{arrs['mean_sync_time'][i]:.2f}",
            "fixed_point_frac": f"{arrs['fixed_point_frac'][i]:.5f}",
            "wall_sec": f"{arrs['wall_sec'][i]:.2f}",
        }

    print(f"=== [Exp0-A] Numerical Convergence & FP32/FP64 Audit ({ckpt.n_completed}/{n_pts} done) ===")
    with GracefulInterruptHandler() as handler:
        for idx, (label, p1, p2, dt, t_max, prec) in enumerate(audit_configs):
            if ckpt.is_done(idx):
                continue
            t0 = time.time()
            edges = base_e if p1 == 0.0 else sw_edges
            triangles = base_t if p2 == 0.0 else sw_triangles
            dtype = torch.float64 if prec == "fp64" else torch.float32
            lin_stab, _ = cp.compute_linear_stability(N, edges, triangles, sigma1, sigma2, k1_m, k2_m)
            res = cp.run_basin_stability_gpu(
                N=N,
                edges=edges,
                triangles=triangles,
                sigma1=sigma1,
                sigma2=sigma2,
                k1_mean=k1_m,
                k2_mean=k2_m,
                n_trials=n_trials,
                dt=dt,
                T_max=t_max,
                seed=master_seed + (1 if p1 == 0.0 else 2),
                device=device,
                dtype=dtype,
            )
            elapsed = time.time() - t0
            ckpt.record_and_save(
                idx,
                {
                    "p1": p1,
                    "p2": p2,
                    "dt": dt,
                    "T_max": t_max,
                    "is_fp64": 1 if prec == "fp64" else 0,
                    "lin_stab": lin_stab,
                    "basin_sync": res["basin_sync"],
                    "basin_twisted": res["basin_twisted"],
                    "basin_two_cluster": res["basin_two_cluster"],
                    "basin_other": res["basin_other"],
                    "mean_R1": res["mean_R1"],
                    "mean_R2": res["mean_R2"],
                    "mean_sync_time": res["mean_sync_time"],
                    "fixed_point_frac": res["fixed_point_frac"],
                    "wall_sec": elapsed,
                },
                csv_row_fn=make_csv_row,
            )
            print(
                f"  [{idx + 1:2d}/{n_pts}] {label:<24} | -lam2={lin_stab:.5f} | "
                f"Sync={res['basin_sync']:.4f} | Twist={res['basin_twisted']:.4f} | "
                f"2Cl={res['basin_two_cluster']:.4f} | FP={res['fixed_point_frac']:.4f} | {elapsed:.2f}s",
                flush=True,
            )
            if handler.interrupted:
                print(f"[Exp0-A] Paused cleanly at {ckpt.n_completed}/{n_pts}.")
                return False
    return True


def run_part_b_sciadv_baseline(
    n_trials: int = 8192,
    dt: float = 0.05,
    T_max: float = 800.0,
    master_seed: int = 202601,
    device: str = "cuda",
    force_restart: bool = False,
) -> bool:
    """
    Reproduces "Deeper but smaller" on the regular ring (N=83, r=2, p1=p2=0)
    under both conserved-budget (protocol=0: s1=1-s_delta, s2=s_delta) and
    additive (protocol=1: s1=1.0, s2=s_delta) coupling parameterizations.
    """
    N, r = 83, 2
    base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N, r)

    conserved_grid = [(0, float(sd), float(1.0 - sd), float(sd)) for sd in np.linspace(0.0, 1.0, 21)]
    additive_grid = [(1, float(s2), 1.0, float(s2)) for s2 in np.linspace(0.0, 2.5, 21)]
    grid = conserved_grid + additive_grid
    n_pts = len(grid)

    csv_cols = [
        "idx", "protocol", "control_param", "sigma1", "sigma2",
        "lin_stab", "basin_sync", "basin_twisted", "basin_two_cluster",
        "basin_other", "mean_R1", "mean_R2", "mean_sync_time", "fixed_point_frac",
    ]
    ckpt = AtomicGridCheckpoint(
        stem="exp0_sciadv_baseline",
        n_points=n_pts,
        metadata={
            "experiment": "exp0_sciadv_baseline",
            "N": N,
            "r": r,
            "n_points": n_pts,
            "n_trials": n_trials,
            "dt": dt,
            "T_max": T_max,
        },
        field_shapes={
            "protocol": (n_pts,),
            "control_param": (n_pts,),
            "sigma1": (n_pts,),
            "sigma2": (n_pts,),
            "lin_stab": (n_pts,),
            "basin_sync": (n_pts,),
            "basin_twisted": (n_pts,),
            "basin_two_cluster": (n_pts,),
            "basin_other": (n_pts,),
            "mean_R1": (n_pts,),
            "mean_R2": (n_pts,),
            "mean_sync_time": (n_pts,),
            "fixed_point_frac": (n_pts,),
        },
        field_dtypes={"protocol": np.int32},
        csv_columns=csv_cols,
        data_dir=DATA_DIR,
        force_restart=force_restart,
    )

    def make_csv_row(i: int, arrs: dict) -> dict:
        proto_name = "conserved_s1_plus_s2_eq_1" if arrs["protocol"][i] == 0 else "additive_s1_eq_1"
        return {
            "idx": i,
            "protocol": proto_name,
            "control_param": f"{arrs['control_param'][i]:.4f}",
            "sigma1": f"{arrs['sigma1'][i]:.4f}",
            "sigma2": f"{arrs['sigma2'][i]:.4f}",
            "lin_stab": f"{arrs['lin_stab'][i]:.6f}",
            "basin_sync": f"{arrs['basin_sync'][i]:.5f}",
            "basin_twisted": f"{arrs['basin_twisted'][i]:.5f}",
            "basin_two_cluster": f"{arrs['basin_two_cluster'][i]:.5f}",
            "basin_other": f"{arrs['basin_other'][i]:.5f}",
            "mean_R1": f"{arrs['mean_R1'][i]:.5f}",
            "mean_R2": f"{arrs['mean_R2'][i]:.5f}",
            "mean_sync_time": f"{arrs['mean_sync_time'][i]:.2f}",
            "fixed_point_frac": f"{arrs['fixed_point_frac'][i]:.5f}",
        }

    print(f"=== [Exp0-B] Sci. Adv. 2024 Ring Baseline ({ckpt.n_completed}/{n_pts} done) ===")
    with GracefulInterruptHandler() as handler:
        for idx, (proto, ctrl, s1, s2) in enumerate(grid):
            if ckpt.is_done(idx):
                continue
            t0 = time.time()
            (_, torch_seed) = derive_point_seeds(master_seed, 10, idx, 1)[0]
            lin_stab, _ = cp.compute_linear_stability(N, base_e, base_t, s1, s2, k1_m, k2_m)
            res = cp.run_basin_stability_gpu(
                N=N,
                edges=base_e,
                triangles=base_t,
                sigma1=s1,
                sigma2=s2,
                k1_mean=k1_m,
                k2_mean=k2_m,
                n_trials=n_trials,
                dt=dt,
                T_max=T_max,
                seed=torch_seed,
                device=device,
                dtype=torch.float32,
            )
            elapsed = time.time() - t0
            ckpt.record_and_save(
                idx,
                {
                    "protocol": proto,
                    "control_param": ctrl,
                    "sigma1": s1,
                    "sigma2": s2,
                    "lin_stab": lin_stab,
                    "basin_sync": res["basin_sync"],
                    "basin_twisted": res["basin_twisted"],
                    "basin_two_cluster": res["basin_two_cluster"],
                    "basin_other": res["basin_other"],
                    "mean_R1": res["mean_R1"],
                    "mean_R2": res["mean_R2"],
                    "mean_sync_time": res["mean_sync_time"],
                    "fixed_point_frac": res["fixed_point_frac"],
                },
                csv_row_fn=make_csv_row,
            )
            tag = "Conserved" if proto == 0 else "Additive "
            print(
                f"  [{idx + 1:2d}/{n_pts}] {tag} s1={s1:.3f}, s2={s2:.3f} | "
                f"-lam2={lin_stab:.5f} | Sync={res['basin_sync']:.4f} | "
                f"Twist={res['basin_twisted']:.4f} | 2Cl={res['basin_two_cluster']:.4f} | {elapsed:.2f}s",
                flush=True,
            )
            if handler.interrupted:
                print(f"[Exp0-B] Paused cleanly at {ckpt.n_completed}/{n_pts}.")
                return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 0: Validation & SciAdv 2024 baseline")
    parser.add_argument("--audit-trials", type=int, default=4096)
    parser.add_argument("--baseline-trials", type=int, default=8192)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--t-max", type=float, default=800.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--force-restart", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    ok_a = run_part_a_numerical_audit(
        n_trials=args.audit_trials,
        device=args.device,
        force_restart=args.force_restart,
    )
    if not ok_a:
        sys.exit(130)
    ok_b = run_part_b_sciadv_baseline(
        n_trials=args.baseline_trials,
        dt=args.dt,
        T_max=args.t_max,
        device=args.device,
        force_restart=args.force_restart,
    )
    if not ok_b:
        sys.exit(130)
    print("[Exp0] All validation & baseline sweeps completed successfully.")


if __name__ == "__main__":
    main()

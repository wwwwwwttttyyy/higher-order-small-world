"""
Step 5 (PRE Full-Load Upgrade): Multi-Core CPU Spectral Atlas, 5-Size Finite-Size
Scaling (N = 41..251), and High-Resolution 15x15 2D Phase Diagram
(`experiments/exp5_highres_and_fss.py`)

Designed to saturate both AMD Ryzen 7 9700X (8C/16T via ProcessPoolExecutor) and
NVIDIA RTX 4070 Super (large M x B coalesced tensor batches):

  - Part A (`data/exp5_cpu_spectral_atlas.{npz,csv}`):
      14-worker parallel FP64 exact spectral & microscopic pi-pinning atlas across a
      31x31 = 961 grid x 48 realizations for WS vs Degree-Preserving topologies.
  - Part B (`data/exp5_fss_scaling.{npz,csv}`):
      Systematic Finite-Size Scaling across 5 prime sizes N in {41, 83, 127, 167, 251}
      at sigma_delta in {0.25, 0.40} across 5 canonical topological regimes (M=20, B=2048).
  - Part C (`data/exp5_2d_highres.{npz,csv}`):
      High-resolution 15x15 = 225 grid on (p1, p2) at sigma_delta = 0.40 with
      M=20 realizations x B=2048 trials = 40,960 trajectories/point (9.2M trajectories).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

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
)


def _cpu_spectral_worker(task: tuple) -> dict:
    """Top-level worker for Windows spawn multiprocessing on Ryzen 7 9700X."""
    idx, N, r, p1, p2, n_real, master_seed = task
    base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N, r)
    seeds = derive_point_seeds(master_seed, 501, idx, n_real)

    ws_lam2_025, ws_lam2_040, ws_lam2_070 = [], [], []
    dp_lam2_040 = []
    ws_ratio_040, dp_ratio_040 = [], []
    pin_prob_025, pin_prob_040 = [], []
    pin_frac_025, pin_frac_040 = [], []

    for graph_rng, _ in seeds:
        if p1 == 0.0 and p2 == 0.0:
            ew, tw = base_e, base_t
            ed, td = base_e, base_t
        else:
            rng_copy = np.random.default_rng(graph_rng.integers(0, 2**62))
            ew, tw = cp.rewire_hypergraph(N, base_e, base_t, p1, p2, graph_rng)
            ed, td = rewire_hypergraph_degree_preserving(N, base_e, base_t, p1, p2, rng_copy)

        ls25, _ = cp.compute_linear_stability(N, ew, tw, 0.75, 0.25, k1_m, k2_m)
        ls40, eig40 = cp.compute_linear_stability(N, ew, tw, 0.60, 0.40, k1_m, k2_m)
        ls70, _ = cp.compute_linear_stability(N, ew, tw, 0.30, 0.70, k1_m, k2_m)
        ls40_dp, eig40_dp = cp.compute_linear_stability(N, ed, td, 0.60, 0.40, k1_m, k2_m)

        ws_lam2_025.append(ls25)
        ws_lam2_040.append(ls40)
        ws_lam2_070.append(ls70)
        dp_lam2_040.append(ls40_dp)

        ws_ratio_040.append(float((-eig40[0]) / max(ls40, 1e-12)))
        dp_ratio_040.append(float((-eig40_dp[0]) / max(ls40_dp, 1e-12)))

        pf25, ap25 = compute_pinning_diagnostics(N, ew, tw, 0.75, 0.25, k1_m, k2_m)
        pf40, ap40 = compute_pinning_diagnostics(N, ew, tw, 0.60, 0.40, k1_m, k2_m)
        pin_frac_025.append(pf25)
        pin_prob_025.append(ap25)
        pin_frac_040.append(pf40)
        pin_prob_040.append(ap40)

    return {
        "idx": idx,
        "ws_lam2_025": float(np.mean(ws_lam2_025)),
        "ws_lam2_040": float(np.mean(ws_lam2_040)),
        "ws_lam2_070": float(np.mean(ws_lam2_070)),
        "dp_lam2_040": float(np.mean(dp_lam2_040)),
        "ws_eigenratio_040": float(np.mean(ws_ratio_040)),
        "dp_eigenratio_040": float(np.mean(dp_ratio_040)),
        "ws_pin_frac_025": float(np.mean(pin_frac_025)),
        "ws_pin_prob_025": float(np.mean(pin_prob_025)),
        "ws_pin_frac_040": float(np.mean(pin_frac_040)),
        "ws_pin_prob_040": float(np.mean(pin_prob_040)),
    }


def run_part_a_cpu_spectral_atlas(
    N: int = 83,
    r: int = 2,
    n_axis: int = 31,
    n_realizations: int = 48,
    max_workers: int = 14,
    master_seed: int = 202651,
    force_restart: bool = False,
) -> bool:
    axis = [float(x) for x in np.linspace(0.0, 1.0, n_axis)]
    grid = []
    for i1, p1 in enumerate(axis):
        for i2, p2 in enumerate(axis):
            grid.append((i1, i2, p1, p2))
    n_pts = len(grid)

    csv_cols = [
        "idx", "i_p1", "i_p2", "p1", "p2",
        "ws_lam2_025", "ws_lam2_040", "ws_lam2_070", "dp_lam2_040",
        "ws_eigenratio_040", "dp_eigenratio_040",
        "ws_pin_frac_025", "ws_pin_prob_025", "ws_pin_frac_040", "ws_pin_prob_040",
    ]
    ckpt = AtomicGridCheckpoint(
        stem="exp5_cpu_spectral_atlas",
        n_points=n_pts,
        metadata={
            "experiment": "exp5_cpu_spectral_atlas",
            "N": N,
            "r": r,
            "n_axis": n_axis,
            "axis": axis,
            "n_points": n_pts,
            "n_realizations": n_realizations,
        },
        field_shapes={
            "i_p1": (n_pts,),
            "i_p2": (n_pts,),
            "p1": (n_pts,),
            "p2": (n_pts,),
            "ws_lam2_025": (n_pts,),
            "ws_lam2_040": (n_pts,),
            "ws_lam2_070": (n_pts,),
            "dp_lam2_040": (n_pts,),
            "ws_eigenratio_040": (n_pts,),
            "dp_eigenratio_040": (n_pts,),
            "ws_pin_frac_025": (n_pts,),
            "ws_pin_prob_025": (n_pts,),
            "ws_pin_frac_040": (n_pts,),
            "ws_pin_prob_040": (n_pts,),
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
            "ws_lam2_025": f"{arrs['ws_lam2_025'][i]:.6f}",
            "ws_lam2_040": f"{arrs['ws_lam2_040'][i]:.6f}",
            "ws_lam2_070": f"{arrs['ws_lam2_070'][i]:.6f}",
            "dp_lam2_040": f"{arrs['dp_lam2_040'][i]:.6f}",
            "ws_eigenratio_040": f"{arrs['ws_eigenratio_040'][i]:.4f}",
            "dp_eigenratio_040": f"{arrs['dp_eigenratio_040'][i]:.4f}",
            "ws_pin_frac_025": f"{arrs['ws_pin_frac_025'][i]:.5f}",
            "ws_pin_prob_025": f"{arrs['ws_pin_prob_025'][i]:.4f}",
            "ws_pin_frac_040": f"{arrs['ws_pin_frac_040'][i]:.5f}",
            "ws_pin_prob_040": f"{arrs['ws_pin_prob_040'][i]:.4f}",
        }

    pending = [
        (idx, N, r, p1, p2, n_realizations, master_seed)
        for idx, (i1, i2, p1, p2) in enumerate(grid)
        if not ckpt.is_done(idx)
    ]
    print(
        f"=== [Exp5-A] 9700X {max_workers}-Worker CPU Spectral & Pinning Atlas "
        f"({n_axis}x{n_axis}={n_pts}, M={n_realizations}) ({ckpt.n_completed}/{n_pts} done) ===",
        flush=True,
    )
    if not pending:
        return True

    t0 = time.time()
    with GracefulInterruptHandler() as handler:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for count, out in enumerate(pool.map(_cpu_spectral_worker, pending, chunksize=4), start=1):
                idx = out.pop("idx")
                i1, i2, p1, p2 = grid[idx]
                out["i_p1"] = i1
                out["i_p2"] = i2
                out["p1"] = p1
                out["p2"] = p2
                for k, v in out.items():
                    ckpt.arrays[k][idx] = v
                ckpt.arrays["completed"][idx] = True
                if count % 32 == 0 or count == len(pending) or handler.interrupted:
                    ckpt.save_atomic(csv_row_fn=make_csv_row)
                    elapsed = time.time() - t0
                    print(
                        f"  [CPU Atlas] {ckpt.n_completed:3d}/{n_pts} saved ({elapsed:.1f}s elapsed)",
                        flush=True,
                    )
                if handler.interrupted:
                    print("[Exp5-A] Interrupted cleanly after saving batch.")
                    return False
    return True


def _cpu_fss_worker(task: tuple) -> Tuple[int, float, Dict[str, float]]:
    """Parallel CPU worker for 5-size FSS on Ryzen 7 9700X while GPU runs Exp4."""
    torch.set_num_threads(1)
    idx, sd, N_val, p1, p2, rmode, t_max, n_realizations, n_trials, dt, master_seed = task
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
        n_realizations=n_realizations,
        n_trials=n_trials,
        dt=dt,
        T_max=t_max,
        master_seed=master_seed,
        exp_tag=502,
        point_idx=idx,
        device="cpu",
        dtype=torch.float32,
        coupling_mode="symmetric",
        rewire_mode=rmode,
    )
    return idx, time.time() - t0, stats


def run_part_b_fss_scaling(
    n_realizations: int = 16,
    n_trials: int = 1024,
    dt: float = 0.05,
    master_seed: int = 202652,
    device: str = "cuda",
    cpu_workers: int = 12,
    force_restart: bool = False,
) -> bool:
    sizes = [41, 83, 127, 167, 251]
    sigma_deltas = [0.25, 0.40]
    # (regime_id, regime_name, p1, p2, rewire_mode)
    regimes = [
        (0, "ring_p0", 0.00, 0.00, "ws"),
        (1, "ws_p1_0.15", 0.15, 0.00, "ws"),
        (2, "ws_p1_0.60", 0.60, 0.00, "ws"),
        (3, "dp_p1_0.60", 0.60, 0.00, "degree_preserving"),
        (4, "ws_p2_0.15", 0.00, 0.15, "ws"),
    ]

    grid = []
    for sd in sigma_deltas:
        for reg_id, reg_name, p1, p2, rmode in regimes:
            for N_val in sizes:
                # Scale T_max for pure ring diffusive relaxation tau ~ N^2; shortcuts have O(1) gap
                if p1 == 0.0 and p2 == 0.0:
                    t_max = max(600.0, min(2400.0, 500.0 * ((N_val / 83.0) ** 2)))
                else:
                    t_max = 600.0 if N_val <= 127 else 900.0
                grid.append((float(sd), reg_id, reg_name, int(N_val), float(p1), float(p2), rmode, float(t_max)))

    n_pts = len(grid)
    csv_cols = [
        "idx", "sigma_delta", "regime", "rewire_mode", "N", "p1", "p2", "T_max",
        "lin_stab_mean", "lin_stab_std",
        "basin_sync_mean", "basin_sync_std",
        "basin_twisted_mean", "basin_two_cluster_mean", "basin_other_mean",
        "pinned_node_frac", "prob_any_pinned", "fixed_point_frac", "wall_sec",
    ]
    ckpt = AtomicGridCheckpoint(
        stem="exp5_fss_scaling",
        n_points=n_pts,
        metadata={
            "experiment": "exp5_fss_scaling",
            "N": 83,
            "r": 2,
            "sizes": sizes,
            "sigma_deltas": sigma_deltas,
            "regimes": [r[1] for r in regimes],
            "n_points": n_pts,
            "n_realizations": n_realizations,
            "n_trials": n_trials,
        },
        field_shapes={
            "sigma_delta": (n_pts,),
            "regime_id": (n_pts,),
            "N_val": (n_pts,),
            "p1": (n_pts,),
            "p2": (n_pts,),
            "T_max_val": (n_pts,),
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
            "rewired_e1_frac": (n_pts,),
            "rewired_e2_frac": (n_pts,),
            "mean_R1": (n_pts,),
            "mean_R2": (n_pts,),
            "mean_sync_time": (n_pts,),
            "fixed_point_frac": (n_pts,),
            "wall_sec": (n_pts,),
        },
        field_dtypes={"regime_id": np.int32, "N_val": np.int32},
        csv_columns=csv_cols,
        data_dir=DATA_DIR,
        force_restart=force_restart,
    )

    reg_lookup = {r[0]: (r[1], r[4]) for r in regimes}

    def make_csv_row(i: int, arrs: dict) -> dict:
        rname, rmode = reg_lookup[int(arrs["regime_id"][i])]
        return {
            "idx": i,
            "sigma_delta": f"{arrs['sigma_delta'][i]:.2f}",
            "regime": rname,
            "rewire_mode": rmode,
            "N": int(arrs["N_val"][i]),
            "p1": f"{arrs['p1'][i]:.2f}",
            "p2": f"{arrs['p2'][i]:.2f}",
            "T_max": f"{arrs['T_max_val'][i]:.1f}",
            "lin_stab_mean": f"{arrs['lin_stab_mean'][i]:.6f}",
            "lin_stab_std": f"{arrs['lin_stab_std'][i]:.6f}",
            "basin_sync_mean": f"{arrs['basin_sync_mean'][i]:.5f}",
            "basin_sync_std": f"{arrs['basin_sync_std'][i]:.5f}",
            "basin_twisted_mean": f"{arrs['basin_twisted_mean'][i]:.5f}",
            "basin_two_cluster_mean": f"{arrs['basin_two_cluster_mean'][i]:.5f}",
            "basin_other_mean": f"{arrs['basin_other_mean'][i]:.5f}",
            "pinned_node_frac": f"{arrs['pinned_node_frac'][i]:.5f}",
            "prob_any_pinned": f"{arrs['prob_any_pinned'][i]:.4f}",
            "fixed_point_frac": f"{arrs['fixed_point_frac'][i]:.5f}",
            "wall_sec": f"{arrs['wall_sec'][i]:.2f}",
        }

    print(
        f"=== [Exp5-B] 5-Size Finite-Size Scaling N in {sizes} (M={n_realizations}, B={n_trials}, dev={device}) "
        f"({ckpt.n_completed}/{n_pts} done) ===",
        flush=True,
    )
    if device == "cpu" and cpu_workers > 1:
        pending = [
            (idx, sd, N_val, p1, p2, rmode, t_max, n_realizations, n_trials, dt, master_seed)
            for idx, (sd, reg_id, reg_name, N_val, p1, p2, rmode, t_max) in enumerate(grid)
            if not ckpt.is_done(idx)
        ]
        if not pending:
            return True
        with GracefulInterruptHandler() as handler:
            with ProcessPoolExecutor(max_workers=cpu_workers) as pool:
                futures = [pool.submit(_cpu_fss_worker, t) for t in pending]
                from concurrent.futures import as_completed
                for fut in as_completed(futures):
                    idx, elapsed, stats = fut.result()
                    sd, reg_id, reg_name, N_val, p1, p2, rmode, t_max = grid[idx]
                    ckpt.record_and_save(
                        idx,
                        {
                            "sigma_delta": sd,
                            "regime_id": reg_id,
                            "N_val": N_val,
                            "p1": p1,
                            "p2": p2,
                            "T_max_val": t_max,
                            "wall_sec": elapsed,
                            **stats,
                        },
                        csv_row_fn=make_csv_row,
                    )
                    print(
                        f"  [{ckpt.n_completed:2d}/{n_pts}] sd={sd:.2f} {reg_name:<12} N={N_val:3d} | "
                        f"-lam2={stats['lin_stab_mean']:.5f} | Sync={stats['basin_sync_mean']:.4f} | "
                        f"2Cl={stats['basin_two_cluster_mean']:.4f} | PinP={stats['prob_any_pinned']:.2f} | "
                        f"{elapsed:.1f}s (CPU)",
                        flush=True,
                    )
                    if handler.interrupted:
                        print(f"[Exp5-B] Paused cleanly at {ckpt.n_completed}/{n_pts}.")
                        return False
        return True

    topos = {N_val: cp.build_ring_hypergraph(N_val, 2) for N_val in sizes}
    with GracefulInterruptHandler() as handler:
        for idx, (sd, reg_id, reg_name, N_val, p1, p2, rmode, t_max) in enumerate(grid):
            if ckpt.is_done(idx):
                continue
            t0 = time.time()
            base_e, base_t, k1_m, k2_m = topos[N_val]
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
                n_realizations=n_realizations,
                n_trials=n_trials,
                dt=dt,
                T_max=t_max,
                master_seed=master_seed,
                exp_tag=502,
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
                    "sigma_delta": sd,
                    "regime_id": reg_id,
                    "N_val": N_val,
                    "p1": p1,
                    "p2": p2,
                    "T_max_val": t_max,
                    "wall_sec": elapsed,
                    **stats,
                },
                csv_row_fn=make_csv_row,
            )
            print(
                f"  [{idx + 1:2d}/{n_pts}] sd={sd:.2f} {reg_name:<12} N={N_val:3d} | "
                f"-lam2={stats['lin_stab_mean']:.5f} | Sync={stats['basin_sync_mean']:.4f} | "
                f"2Cl={stats['basin_two_cluster_mean']:.4f} | PinP={stats['prob_any_pinned']:.2f} | "
                f"{elapsed:.2f}s",
                flush=True,
            )
            if handler.interrupted:
                print(f"[Exp5-B] Paused cleanly at {ckpt.n_completed}/{n_pts}.")
                return False
    return True


def run_part_c_highres_2d(
    N: int = 83,
    r: int = 2,
    sigma_delta: float = 0.40,
    n_realizations: int = 20,
    n_trials: int = 2048,
    dt: float = 0.05,
    T_max: float = 600.0,
    master_seed: int = 202653,
    device: str = "cuda",
    force_restart: bool = False,
) -> bool:
    axis = [
        0.00, 0.015, 0.03, 0.05, 0.08, 0.12, 0.16, 0.22,
        0.30, 0.40, 0.50, 0.62, 0.75, 0.88, 1.00,
    ]
    n_ax = len(axis)
    base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N, r)
    s1, s2 = 1.0 - sigma_delta, sigma_delta

    grid = [(i1, i2, float(p1), float(p2)) for i1, p1 in enumerate(axis) for i2, p2 in enumerate(axis)]
    n_pts = len(grid)

    csv_cols = [
        "idx", "i_p1", "i_p2", "p1", "p2",
        "lin_stab_mean", "lin_stab_std",
        "basin_sync_mean", "basin_sync_std",
        "basin_twisted_mean", "basin_two_cluster_mean", "basin_other_mean",
        "pinned_node_frac", "prob_any_pinned", "wall_sec",
    ]
    ckpt = AtomicGridCheckpoint(
        stem="exp5_2d_highres",
        n_points=n_pts,
        metadata={
            "experiment": "exp5_2d_highres",
            "N": N,
            "r": r,
            "sigma_delta": sigma_delta,
            "n_axis": n_ax,
            "axis": axis,
            "n_points": n_pts,
            "n_realizations": n_realizations,
            "n_trials": n_trials,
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
            "pinned_node_frac": (n_pts,),
            "prob_any_pinned": (n_pts,),
            "rewired_e1_frac": (n_pts,),
            "rewired_e2_frac": (n_pts,),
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
            "basin_sync_mean": f"{arrs['basin_sync_mean'][i]:.5f}",
            "basin_sync_std": f"{arrs['basin_sync_std'][i]:.5f}",
            "basin_twisted_mean": f"{arrs['basin_twisted_mean'][i]:.5f}",
            "basin_two_cluster_mean": f"{arrs['basin_two_cluster_mean'][i]:.5f}",
            "basin_other_mean": f"{arrs['basin_other_mean'][i]:.5f}",
            "pinned_node_frac": f"{arrs['pinned_node_frac'][i]:.5f}",
            "prob_any_pinned": f"{arrs['prob_any_pinned'][i]:.4f}",
            "wall_sec": f"{arrs['wall_sec'][i]:.2f}",
        }

    print(
        f"=== [Exp5-C] High-Res 15x15=225 2D Phase Diagram (M={n_realizations}, B={n_trials}) "
        f"({ckpt.n_completed}/{n_pts} done) ===",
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
                exp_tag=503,
                point_idx=idx,
                device=device,
                dtype=torch.float32,
                coupling_mode="symmetric",
                rewire_mode="ws",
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
                f"  [{idx + 1:3d}/{n_pts}] (p1={p1:.3f}, p2={p2:.3f}) | "
                f"-lam2={stats['lin_stab_mean']:.5f} | Sync={stats['basin_sync_mean']:.4f} | "
                f"2Cl={stats['basin_two_cluster_mean']:.4f} | PinP={stats['prob_any_pinned']:.2f} | "
                f"{elapsed:.2f}s",
                flush=True,
            )
            if handler.interrupted:
                print(f"[Exp5-C] Paused cleanly at {ckpt.n_completed}/{n_pts}.")
                return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5: PRE Full-Load Spectral Atlas, FSS & 2D High-Res")
    parser.add_argument("--part", choices=["all", "atlas", "fss", "2d"], default="all")
    parser.add_argument("--cpu-workers", type=int, default=12)
    parser.add_argument("--n-realizations", type=int, default=16)
    parser.add_argument("--n-trials", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--force-restart", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    if args.part in ("all", "atlas"):
        if not run_part_a_cpu_spectral_atlas(max_workers=args.cpu_workers, force_restart=args.force_restart):
            sys.exit(130)
    if args.part in ("all", "fss"):
        if not run_part_b_fss_scaling(
            n_realizations=args.n_realizations,
            n_trials=args.n_trials,
            device=args.device,
            cpu_workers=args.cpu_workers,
            force_restart=args.force_restart,
        ):
            sys.exit(130)
    if args.part in ("all", "2d"):
        if not run_part_c_highres_2d(
            n_realizations=args.n_realizations,
            n_trials=args.n_trials,
            device=args.device,
            force_restart=args.force_restart,
        ):
            sys.exit(130)
    print("[Exp5] Completed requested PRE expansion tasks successfully.")


if __name__ == "__main__":
    main()

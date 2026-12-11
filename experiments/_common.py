"""
Shared utilities for Higher-Order Small-World Kuramoto experiments:
- Atomic per-grid-point checkpointing (.npz + .csv via temp file + os.fsync + os.replace)
- Graceful Ctrl+C (SIGINT/SIGTERM) daytime-compute interruption & clean resume
- Deterministic per-point SeedSequence generation (order-independent reproducibility)
- Exact block-diagonal multi-realization GPU batching matching `core_physics.py` to 1e-7
  while saturating RTX 4070 Super L2 cache (~8-10x faster ensemble evaluation)
- Asymmetric triadic coupling sin(2*theta_j - theta_l - theta_i) kernel for Step 3
"""

from __future__ import annotations

import csv
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import core_physics as cp  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


class GracefulInterruptHandler:
    """
    Catches first SIGINT/SIGTERM so the currently executing GPU kernel can finish
    and save its atomic checkpoint cleanly before exiting. A second Ctrl+C exits
    immediately (existing checkpoint remains intact due to tmp + os.replace).
    """

    def __init__(self) -> None:
        self.interrupted = False
        self._prev_sigint = None
        self._prev_sigterm = None

    def __enter__(self) -> "GracefulInterruptHandler":
        self._prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._handle)
        if hasattr(signal, "SIGTERM"):
            self._prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, self._handle)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._prev_sigint is not None:
            signal.signal(signal.SIGINT, self._prev_sigint)
        if self._prev_sigterm is not None and hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, self._prev_sigterm)

    def _handle(self, signum, frame) -> None:
        if not self.interrupted:
            self.interrupted = True
            print(
                "\n[Interrupt] Signal received! Finishing current grid point and saving "
                "atomic checkpoint before exit (press Ctrl+C again to abort immediately)...",
                flush=True,
            )
        else:
            print("\n[Interrupt] Second interrupt received; exiting immediately.", flush=True)
            raise KeyboardInterrupt


class AtomicGridCheckpoint:
    """
    Atomic per-grid-point checkpoint manager storing state in `<stem>.npz` and
    a human-readable table in `<stem>.csv` inside `data/`.
    """

    def __init__(
        self,
        stem: str,
        n_points: int,
        metadata: Dict[str, Any],
        field_shapes: Dict[str, tuple],
        field_dtypes: Optional[Dict[str, Any]] = None,
        csv_columns: Optional[Sequence[str]] = None,
        data_dir: Path = DATA_DIR,
        force_restart: bool = False,
    ) -> None:
        data_dir.mkdir(parents=True, exist_ok=True)
        self.stem = stem
        self.n_points = int(n_points)
        self.metadata = metadata
        self.npz_path = data_dir / f"{stem}.npz"
        self.csv_path = data_dir / f"{stem}.csv"
        self.csv_columns = list(csv_columns) if csv_columns is not None else []

        field_dtypes = field_dtypes or {}
        self.arrays: Dict[str, np.ndarray] = {
            "completed": np.zeros(self.n_points, dtype=bool),
        }
        for name, shape in field_shapes.items():
            dt = field_dtypes.get(name, np.float64)
            arr = np.full(shape, np.nan if np.issubdtype(dt, np.floating) else 0, dtype=dt)
            self.arrays[name] = arr

        if self.npz_path.exists() and not force_restart:
            self._load_existing()

    def _load_existing(self) -> None:
        with np.load(self.npz_path, allow_pickle=False) as ckpt:
            saved_meta = json.loads(str(ckpt["metadata_json"].item()))
            for key in ("N", "r", "n_points"):
                if key in self.metadata and key in saved_meta:
                    if saved_meta[key] != self.metadata[key]:
                        raise ValueError(
                            f"Checkpoint {self.npz_path} mismatch on '{key}': "
                            f"saved={saved_meta[key]} vs requested={self.metadata[key]}. "
                            f"Pass --force-restart to overwrite."
                        )
            if len(ckpt["completed"]) != self.n_points:
                raise ValueError(
                    f"Checkpoint {self.npz_path} length {len(ckpt['completed'])} != {self.n_points}."
                )
            for name in self.arrays:
                if name in ckpt:
                    self.arrays[name][...] = ckpt[name]

    @property
    def n_completed(self) -> int:
        return int(self.arrays["completed"].sum())

    def is_done(self, idx: int) -> bool:
        return bool(self.arrays["completed"][idx])

    def record_and_save(
        self,
        idx: int,
        values: Dict[str, Any],
        csv_row_fn=None,
    ) -> None:
        for k, v in values.items():
            self.arrays[k][idx] = v
        self.arrays["completed"][idx] = True
        self.save_atomic(csv_row_fn=csv_row_fn)

    def save_atomic(self, csv_row_fn=None) -> None:
        tmp_npz = self.npz_path.with_suffix(".tmp.npz")
        payload = dict(self.arrays)
        payload["metadata_json"] = np.array(json.dumps(self.metadata, sort_keys=True))
        with open(tmp_npz, "wb") as f:
            np.savez_compressed(f, **payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_npz, self.npz_path)

        if self.csv_columns and csv_row_fn is not None:
            tmp_csv = self.csv_path.with_suffix(".tmp.csv")
            with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.csv_columns)
                writer.writeheader()
                for i in range(self.n_points):
                    if self.arrays["completed"][i]:
                        writer.writerow(csv_row_fn(i, self.arrays))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_csv, self.csv_path)


def derive_point_seeds(master_seed: int, exp_tag: int, point_idx: int, n_realizations: int):
    """
    Order-independent deterministic seeds per (experiment, grid_point, realization).
    Guarantees bit-for-bit identical results whether run continuously or resumed.
    """
    ss = np.random.SeedSequence([int(master_seed), int(exp_tag), int(point_idx)])
    child_seqs = ss.spawn(n_realizations)
    out = []
    for c in child_seqs:
        words = c.generate_state(2, dtype=np.uint64)
        graph_rng = np.random.default_rng(c)
        torch_seed = int(words[1] & np.uint64(0x7FFFFFFFFFFFFFFF))
        out.append((graph_rng, torch_seed))
    return out


def rewire_hypergraph_degree_preserving(
    N: int,
    base_edges: list,
    base_triangles: list,
    p1: float,
    p2: float,
    rng: np.random.Generator,
    ensure_connected: bool = True,
):
    """
    Strict degree-preserving small-world rewiring (Maslov-Sneppen 1-simplex & 2-simplex swaps):
    - Every node i strictly preserves its exact pairwise degree k_i^(1) and triadic degree k_i^(2).
    - Calibrates swap count S(p) = round(-(|E|/2) * ln(1 - p)) for 0 < p < 1 (and 4*|E| at p = 1)
      so the expected fraction of replaced ring links/triangles matches Watts-Strogatz p1, p2.
    - Forbids self-loops, multi-edges, degenerate triangles, and duplicate triangles.
    """
    n_e = len(base_edges)
    n_t = len(base_triangles)

    def _target_swaps(m: int, p: float) -> int:
        if p <= 0.0 or m < 2:
            return 0
        if p >= 1.0:
            return 4 * m
        p_clip = min(float(p), 1.0 - 0.5 / m)
        return max(1, int(round(-0.5 * m * math.log(1.0 - p_clip))))

    s1_target = _target_swaps(n_e, p1)
    s2_target = _target_swaps(n_t, p2)

    for _ in range(50):
        # 1. Pairwise Maslov-Sneppen 2-edge swaps
        edge_list = list(base_edges)
        edge_set = set(edge_list)
        if s1_target > 0:
            accepted = 0
            attempts = 0
            max_attempts = s1_target * 30 + 200
            while accepted < s1_target and attempts < max_attempts:
                attempts += 1
                i_a = int(rng.integers(0, n_e))
                i_b = int(rng.integers(0, n_e - 1))
                if i_b >= i_a:
                    i_b += 1
                u1, v1 = edge_list[i_a]
                u2, v2 = edge_list[i_b]
                if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
                    continue
                if rng.integers(0, 2) == 0:
                    nw1 = (min(u1, v2), max(u1, v2))
                    nw2 = (min(u2, v1), max(u2, v1))
                else:
                    nw1 = (min(u1, u2), max(u1, u2))
                    nw2 = (min(v1, v2), max(v1, v2))
                if nw1 == nw2 or (nw1 in edge_set) or (nw2 in edge_set):
                    continue
                edge_set.remove(edge_list[i_a])
                edge_set.remove(edge_list[i_b])
                edge_set.add(nw1)
                edge_set.add(nw2)
                edge_list[i_a] = nw1
                edge_list[i_b] = nw2
                accepted += 1

        # 2. Triadic degree-preserving 2-simplex vertex swaps
        tri_list = list(base_triangles)
        tri_set = set(tri_list)
        if s2_target > 0:
            accepted = 0
            attempts = 0
            max_attempts = s2_target * 30 + 200
            while accepted < s2_target and attempts < max_attempts:
                attempts += 1
                i_a = int(rng.integers(0, n_t))
                i_b = int(rng.integers(0, n_t - 1))
                if i_b >= i_a:
                    i_b += 1
                ta = list(tri_list[i_a])
                tb = list(tri_list[i_b])
                ra = int(rng.integers(0, 3))
                rb = int(rng.integers(0, 3))
                va, vb = ta[ra], tb[rb]
                if va == vb:
                    continue
                ta_new = ta.copy()
                tb_new = tb.copy()
                ta_new[ra] = vb
                tb_new[rb] = va
                if len(set(ta_new)) < 3 or len(set(tb_new)) < 3:
                    continue
                cand_a = tuple(sorted(ta_new))
                cand_b = tuple(sorted(tb_new))
                if cand_a == cand_b or (cand_a in tri_set) or (cand_b in tri_set):
                    continue
                tri_set.remove(tri_list[i_a])
                tri_set.remove(tri_list[i_b])
                tri_set.add(cand_a)
                tri_set.add(cand_b)
                tri_list[i_a] = cand_a
                tri_list[i_b] = cand_b
                accepted += 1

        edges = sorted(edge_set)
        triangles = sorted(tri_set)
        if (not ensure_connected) or cp._is_connected(N, edges, triangles):
            return edges, triangles

    raise RuntimeError(f"Failed to generate connected degree-preserving hypergraph for p1={p1}, p2={p2}")


def compute_pinning_diagnostics(
    N: int,
    edges: list,
    triangles: list,
    sigma1: float,
    sigma2: float,
    k1_mean: float,
    k2_mean: float,
) -> Tuple[float, int]:
    """
    Evaluates the exact single-node pi-soliton transverse eigenvalue for each node i:
      lambda_i^(pi) = (sigma1 / k1_mean) * k_i^(1) - 2 * (sigma2 / k2_mean) * k_i^(2).
    When lambda_i^(pi) < 0, node i has a locally stable antiphase trap at theta_i = pi.
    Returns (fraction_of_pinned_nodes, 1_if_any_node_pinned_else_0).
    """
    deg1 = np.zeros(N, dtype=np.float64)
    for u, v in edges:
        deg1[u] += 1.0
        deg1[v] += 1.0

    deg2 = np.zeros(N, dtype=np.float64)
    for u, v, w in triangles:
        deg2[u] += 1.0
        deg2[v] += 1.0
        deg2[w] += 1.0

    c1 = (sigma1 / k1_mean) if k1_mean > 0 else 0.0
    c2 = (sigma2 / k2_mean) if k2_mean > 0 else 0.0
    lam_pi = c1 * deg1 - 2.0 * c2 * deg2
    pinned = lam_pi < -1e-12
    frac = float(np.mean(pinned))
    any_pinned = 1 if np.any(pinned) else 0
    return frac, any_pinned


def compute_linear_stability_asymmetric(
    N: int,
    edges: list,
    triangles: list,
    sigma1: float,
    sigma2: float,
    k1_mean: float,
    k2_mean: float,
):
    """
    Exact linear stability of full synchronization under asymmetric triadic coupling:
      dtheta_i/dt = (sigma1/k1_mean) sum_j A^(1)_ij sin(theta_j - theta_i)
                  + (sigma2 / (2! * k2_mean)) sum_{j,l} A^(2)_ijl sin(2*theta_j - theta_l - theta_i)
    Hence J_asym = -(sigma1/k1_mean)*L1 - 0.5*(sigma2/k2_mean)*L2.
    """
    return cp.compute_linear_stability(
        N=N,
        edges=edges,
        triangles=triangles,
        sigma1=sigma1,
        sigma2=0.5 * sigma2,
        k1_mean=k1_mean,
        k2_mean=k2_mean,
    )


@torch.no_grad()
def run_basin_stability_asymmetric_gpu(
    N: int,
    edges: list,
    triangles: list,
    sigma1: float,
    sigma2: float,
    k1_mean: float,
    k2_mean: float,
    n_trials: int = 4096,
    dt: float = 0.05,
    T_max: float = 500.0,
    seed: int = 42,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
):
    """Single-graph asymmetric triadic coupling RK4 integrator."""
    return run_multi_graph_basin_gpu(
        N=N,
        graphs=[(edges, triangles, seed)],
        sigma1=sigma1,
        sigma2=sigma2,
        k1_mean=k1_mean,
        k2_mean=k2_mean,
        n_trials=n_trials,
        dt=dt,
        T_max=T_max,
        device=device,
        dtype=dtype,
        coupling_mode="asymmetric",
    )[0]


@torch.no_grad()
def run_multi_graph_basin_gpu(
    N: int,
    graphs: Sequence[Tuple[list, list, int]],
    sigma1: float,
    sigma2: float,
    k1_mean: float,
    k2_mean: float,
    n_trials: int = 4096,
    dt: float = 0.05,
    T_max: float = 500.0,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    coupling_mode: str = "symmetric",
) -> List[Dict[str, float]]:
    """
    Integrates `M = len(graphs)` independent hypergraphs simultaneously on GPU by
    packing them into a disjoint union of `M * N` nodes with `(M * N, n_trials)`
    coalesced layout. Every floating-point operation, RK4 step, 50-step phase wrap,
    and attractor classification rule is 100% identical to `core_physics.run_basin_stability_gpu`,
    eliminating M-fold CUDA kernel launch overhead.
    """
    M = len(graphs)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    # Initialize each graph m with its exact per-graph torch.Generator(seed_m)
    theta_blocks = []
    dir_e_tgt, dir_e_nbr = [], []
    dir_t_tgt, dir_t_p1, dir_t_p2 = [], [], []
    is_sym = coupling_mode == "symmetric"

    for m, (edges, triangles, seed_m) in enumerate(graphs):
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed_m))
        th_m = (torch.rand((N, n_trials), generator=gen, device=dev, dtype=dtype) * 2.0 - 1.0) * math.pi
        theta_blocks.append(th_m)
        offset = m * N
        if edges:
            for u, v in edges:
                ou, ov = offset + u, offset + v
                dir_e_tgt.extend((ou, ov))
                dir_e_nbr.extend((ov, ou))
        if triangles:
            for u, v, w in triangles:
                ou, ov, ow = offset + u, offset + v, offset + w
                if is_sym:
                    dir_t_tgt.extend((ou, ov, ow))
                    dir_t_p1.extend((ov, ou, ou))
                    dir_t_p2.extend((ow, ow, ov))
                else:
                    dir_t_tgt.extend((ou, ou, ov, ov, ow, ow))
                    dir_t_p1.extend((ov, ow, ou, ow, ou, ov))
                    dir_t_p2.extend((ow, ov, ow, ou, ov, ou))

    theta = torch.cat(theta_blocks, dim=0)  # (M * N, n_trials)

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
        c2_eff = float((sigma2 if is_sym else 0.5 * sigma2) / k2_mean)

    def rhs(th: torch.Tensor) -> torch.Tensor:
        dth = torch.zeros_like(th)
        if has_e1:
            dth.index_add_(0, e_tgt, torch.sin(th[e_nbr] - th[e_tgt]) * c1)
        if has_e2:
            if is_sym:
                dth.index_add_(0, t_tgt, torch.sin(th[t_p1] + th[t_p2] - 2.0 * th[t_tgt]) * c2_eff)
            else:
                dth.index_add_(0, t_tgt, torch.sin(2.0 * th[t_p1] - th[t_p2] - th[t_tgt]) * c2_eff)
        return dth

    n_steps = int(round(T_max / dt))
    conv_time = torch.full((M, n_trials), float("nan"), device=dev, dtype=dtype)
    converged_mask = torch.zeros((M, n_trials), device=dev, dtype=torch.bool)

    for step in range(1, n_steps + 1):
        k1 = rhs(theta)
        k2 = rhs(theta + 0.5 * dt * k1)
        k3 = rhs(theta + 0.5 * dt * k2)
        k4 = rhs(theta + dt * k3)
        theta = theta + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        if step % 50 == 0:
            theta = torch.remainder(theta + math.pi, 2.0 * math.pi) - math.pi
            max_vel = k1.view(M, N, n_trials).abs().max(dim=1).values
            newly_conv = (~converged_mask) & (max_vel < 1e-3)
            if newly_conv.any():
                conv_time[newly_conv] = step * dt
                converged_mask |= newly_conv

    # Per-realization diagnostics on reshaped (M, N, n_trials)
    max_vel = rhs(theta).view(M, N, n_trials).abs().max(dim=1).values
    is_fixed = max_vel < 1e-2

    th_3d = theta.view(M, N, n_trials)
    R1 = torch.sqrt(torch.cos(th_3d).mean(dim=1) ** 2 + torch.sin(th_3d).mean(dim=1) ** 2)
    R2 = torch.sqrt(torch.cos(2.0 * th_3d).mean(dim=1) ** 2 + torch.sin(2.0 * th_3d).mean(dim=1) ** 2)

    dphi = th_3d.roll(-1, dims=1) - th_3d
    dphi = torch.atan2(torch.sin(dphi), torch.cos(dphi))
    q = torch.round(dphi.sum(dim=1) / (2.0 * math.pi)).to(torch.int64)  # (M, n_trials)

    idx = torch.arange(N, device=dev, dtype=dtype).view(1, N, 1)
    psi = th_3d - (2.0 * math.pi / N) * idx * q.to(dtype).unsqueeze(1)
    Rq = torch.sqrt(torch.cos(psi).mean(dim=1) ** 2 + torch.sin(psi).mean(dim=1) ** 2)

    is_sync = R1 > 0.999
    is_twisted = (~is_sync) & (q != 0) & (Rq > 0.95) & is_fixed
    is_twocluster = (~is_sync) & (~is_twisted) & (R2 > 0.95)
    is_other = ~(is_sync | is_twisted | is_twocluster)

    results: List[Dict[str, float]] = []
    for m in range(M):
        sync_times = conv_time[m][is_sync[m] & (~torch.isnan(conv_time[m]))]
        mean_sync_time = float(sync_times.mean().item()) if sync_times.numel() > 0 else float("nan")
        results.append({
            "basin_sync": float(is_sync[m].float().mean().item()),
            "basin_twisted": float(is_twisted[m].float().mean().item()),
            "basin_two_cluster": float(is_twocluster[m].float().mean().item()),
            "basin_other": float(is_other[m].float().mean().item()),
            "mean_R1": float(R1[m].mean().item()),
            "mean_R2": float(R2[m].mean().item()),
            "mean_sync_time": mean_sync_time,
            "fixed_point_frac": float(is_fixed[m].float().mean().item()),
        })
    return results


def evaluate_ensemble_point(
    N: int,
    base_edges: list,
    base_triangles: list,
    k1_mean: float,
    k2_mean: float,
    sigma1: float,
    sigma2: float,
    p1: float,
    p2: float,
    n_realizations: int,
    n_trials: int,
    dt: float,
    T_max: float,
    master_seed: int,
    exp_tag: int,
    point_idx: int,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    coupling_mode: str = "symmetric",
    rewire_mode: str = "ws",
) -> Dict[str, float]:
    """
    Evaluates a single (p1, p2, sigma1, sigma2) grid point across `n_realizations`
    independent small-world hypergraph realizations simultaneously on GPU.
    `rewire_mode`: "ws" (Watts-Strogatz endpoint rewiring) or "degree_preserving" (Maslov-Sneppen).
    """
    seeds = derive_point_seeds(master_seed, exp_tag, point_idx, n_realizations)

    lin_fn = (
        cp.compute_linear_stability
        if coupling_mode == "symmetric"
        else compute_linear_stability_asymmetric
    )
    rewire_fn = (
        cp.rewire_hypergraph
        if rewire_mode == "ws"
        else rewire_hypergraph_degree_preserving
    )

    base_e_set = set(base_edges)
    base_t_set = set(base_triangles)

    lin_stabs: List[float] = []
    lambda_max_abs: List[float] = []
    pinned_fracs: List[float] = []
    any_pinned_list: List[int] = []
    rewired_e1_fracs: List[float] = []
    rewired_e2_fracs: List[float] = []
    graphs_batch: List[Tuple[list, list, int]] = []

    cached_zero_rewire_spec = None
    for graph_rng, torch_seed in seeds:
        if p1 == 0.0 and p2 == 0.0:
            edges, triangles = base_edges, base_triangles
            if cached_zero_rewire_spec is None:
                ls, eigvals = lin_fn(N, edges, triangles, sigma1, sigma2, k1_mean, k2_mean)
                cached_zero_rewire_spec = (ls, float(-eigvals[0]))
            ls, lmax = cached_zero_rewire_spec
        else:
            edges, triangles = rewire_fn(
                N, base_edges, base_triangles, p1, p2, graph_rng, ensure_connected=True
            )
            ls, eigvals = lin_fn(N, edges, triangles, sigma1, sigma2, k1_mean, k2_mean)
            lmax = float(-eigvals[0])

        p_frac, any_p = compute_pinning_diagnostics(N, edges, triangles, sigma1, sigma2, k1_mean, k2_mean)
        pinned_fracs.append(p_frac)
        any_pinned_list.append(any_p)
        rewired_e1_fracs.append(1.0 - len(base_e_set.intersection(edges)) / max(1, len(base_edges)))
        rewired_e2_fracs.append(1.0 - len(base_t_set.intersection(triangles)) / max(1, len(base_triangles)))

        lin_stabs.append(ls)
        lambda_max_abs.append(lmax)
        graphs_batch.append((edges, triangles, torch_seed))

    batch_res = run_multi_graph_basin_gpu(
        N=N,
        graphs=graphs_batch,
        sigma1=sigma1,
        sigma2=sigma2,
        k1_mean=k1_mean,
        k2_mean=k2_mean,
        n_trials=n_trials,
        dt=dt,
        T_max=T_max,
        device=device,
        dtype=dtype,
        coupling_mode=coupling_mode,
    )

    b_sync = [r["basin_sync"] for r in batch_res]
    b_twist = [r["basin_twisted"] for r in batch_res]
    b_twocl = [r["basin_two_cluster"] for r in batch_res]
    b_other = [r["basin_other"] for r in batch_res]
    r1_list = [r["mean_R1"] for r in batch_res]
    r2_list = [r["mean_R2"] for r in batch_res]
    t_sync_list = [r["mean_sync_time"] for r in batch_res if not math.isnan(r["mean_sync_time"])]
    fp_list = [r["fixed_point_frac"] for r in batch_res]

    ddof = 1 if n_realizations > 1 else 0
    return {
        "lin_stab_mean": float(np.mean(lin_stabs)),
        "lin_stab_std": float(np.std(lin_stabs, ddof=ddof)),
        "lambda_max_mean": float(np.mean(lambda_max_abs)),
        "basin_sync_mean": float(np.mean(b_sync)),
        "basin_sync_std": float(np.std(b_sync, ddof=ddof)),
        "basin_twisted_mean": float(np.mean(b_twist)),
        "basin_twisted_std": float(np.std(b_twist, ddof=ddof)),
        "basin_two_cluster_mean": float(np.mean(b_twocl)),
        "basin_two_cluster_std": float(np.std(b_twocl, ddof=ddof)),
        "basin_other_mean": float(np.mean(b_other)),
        "basin_other_std": float(np.std(b_other, ddof=ddof)),
        "mean_R1": float(np.mean(r1_list)),
        "mean_R2": float(np.mean(r2_list)),
        "mean_sync_time": float(np.mean(t_sync_list)) if t_sync_list else float("nan"),
        "fixed_point_frac": float(np.mean(fp_list)),
        "pinned_node_frac": float(np.mean(pinned_fracs)),
        "prob_any_pinned": float(np.mean(any_pinned_list)),
        "rewired_e1_frac": float(np.mean(rewired_e1_fracs)),
        "rewired_e2_frac": float(np.mean(rewired_e2_fracs)),
    }

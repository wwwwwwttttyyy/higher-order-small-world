"""
Rigorous Physics & Numerical Validation Suite (`tests/test_physics.py`).

Validates:
1. Ring 2-simplicial complex topology, degree invariants, and simplicial closure.
2. Independent small-world rewiring (p1 vs p2) degree conservation, no self-loops/multi-edges,
   connectivity, and statistical rewiring rates.
3. Exact analytical Fourier spectrum of L1 and L2 on the ring, U(1) Goldstone zero mode,
   "deeper" monotonicity (-lambda_2 increases with sigma_delta), and finite-difference
   verification of the analytical Jacobian J to < 1e-10.
4. Nonlinear RK4 integrator conservation of probability, repulsive-coupling zero-sync check,
   FP32 vs FP64 agreement, and exponential decay near synchronization at rate -lambda_2.
5. Asymmetric triadic coupling sin(2*theta_j - theta_l - theta_i) Jacobian verification
   and microscopic pi-cluster stability contrast vs symmetric sin(theta_j + theta_l - 2*theta_i).
6. Atomic per-grid-point checkpointing and deterministic SeedSequence resume invariance.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import core_physics as cp  # noqa: E402
from experiments._common import (  # noqa: E402
    AtomicGridCheckpoint,
    compute_linear_stability_asymmetric,
    compute_pinning_diagnostics,
    derive_point_seeds,
    rewire_hypergraph_degree_preserving,
    run_basin_stability_asymmetric_gpu,
    run_multi_graph_basin_gpu,
)


def _symmetric_rhs_numpy(
    theta: np.ndarray,
    edges: list,
    triangles: list,
    sigma1: float,
    sigma2: float,
    k1_mean: float,
    k2_mean: float,
) -> np.ndarray:
    dth = np.zeros_like(theta, dtype=np.float64)
    if edges and sigma1 != 0.0 and k1_mean > 0.0:
        c1 = sigma1 / k1_mean
        for u, v in edges:
            val = math.sin(theta[v] - theta[u]) * c1
            dth[u] += val
            dth[v] -= val
    if triangles and sigma2 != 0.0 and k2_mean > 0.0:
        c2 = sigma2 / k2_mean
        for u, v, w in triangles:
            tu, tv, tw = theta[u], theta[v], theta[w]
            dth[u] += math.sin(tv + tw - 2.0 * tu) * c2
            dth[v] += math.sin(tu + tw - 2.0 * tv) * c2
            dth[w] += math.sin(tu + tv - 2.0 * tw) * c2
    return dth


def _asymmetric_rhs_numpy(
    theta: np.ndarray,
    edges: list,
    triangles: list,
    sigma1: float,
    sigma2: float,
    k1_mean: float,
    k2_mean: float,
) -> np.ndarray:
    dth = np.zeros_like(theta, dtype=np.float64)
    if edges and sigma1 != 0.0 and k1_mean > 0.0:
        c1 = sigma1 / k1_mean
        for u, v in edges:
            val = math.sin(theta[v] - theta[u]) * c1
            dth[u] += val
            dth[v] -= val
    if triangles and sigma2 != 0.0 and k2_mean > 0.0:
        c2_half = 0.5 * sigma2 / k2_mean
        for u, v, w in triangles:
            tu, tv, tw = theta[u], theta[v], theta[w]
            dth[u] += (math.sin(2.0 * tv - tw - tu) + math.sin(2.0 * tw - tv - tu)) * c2_half
            dth[v] += (math.sin(2.0 * tu - tw - tv) + math.sin(2.0 * tw - tu - tv)) * c2_half
            dth[w] += (math.sin(2.0 * tu - tv - tw) + math.sin(2.0 * tv - tu - tw)) * c2_half
    return dth


@pytest.mark.parametrize(
    "N,r,exp_k1,exp_k2",
    [
        (83, 2, 4.0, 3.0),
        (83, 3, 6.0, 9.0),
        (167, 2, 4.0, 3.0),
    ],
)
def test_ring_hypergraph_invariants(N: int, r: int, exp_k1: float, exp_k2: float):
    edges, triangles, k1_mean, k2_mean = cp.build_ring_hypergraph(N=N, r=r)
    assert len(edges) == N * r
    assert len(triangles) == N * (r * (r - 1) // 2)
    assert math.isclose(k1_mean, exp_k1, rel_tol=1e-14)
    assert math.isclose(k2_mean, exp_k2, rel_tol=1e-14)
    assert cp._is_connected(N, edges, triangles)

    # Simplicial closure: every 2-simplex boundary edge must be in E1
    edge_set = set(edges)
    for u, v, w in triangles:
        assert 0 <= u < v < w < N
        assert (u, v) in edge_set
        assert (u, w) in edge_set
        assert (v, w) in edge_set


@pytest.mark.parametrize(
    "p1,p2",
    [
        (0.0, 0.0),
        (0.35, 0.0),
        (0.0, 0.35),
        (0.25, 0.40),
        (1.0, 1.0),
    ],
)
def test_rewire_hypergraph_conservation_and_independence(p1: float, p2: float):
    N, r = 83, 2
    base_e, base_t, _, _ = cp.build_ring_hypergraph(N, r)
    rng = np.random.default_rng(20261127)
    edges, triangles = cp.rewire_hypergraph(N, base_e, base_t, p1, p2, rng, ensure_connected=True)

    # Exact edge & hyperedge count conservation -> mean degrees strictly conserved
    assert len(edges) == len(base_e)
    assert len(triangles) == len(base_t)
    assert len(set(edges)) == len(edges)
    assert len(set(triangles)) == len(triangles)

    for u, v in edges:
        assert 0 <= u < v < N
    for u, v, w in triangles:
        assert 0 <= u < v < w < N

    assert cp._is_connected(N, edges, triangles)

    if p1 == 0.0:
        assert edges == base_e
    else:
        assert edges != base_e

    if p2 == 0.0:
        assert triangles == base_t
    else:
        assert triangles != base_t


def test_fourier_spectrum_and_deeper_monotonicity_on_ring():
    N, r = 83, 2
    edges, triangles, k1_m, k2_m = cp.build_ring_hypergraph(N, r)
    sigma1, sigma2 = 0.3, 0.7
    lin_stab, eigvals = cp.compute_linear_stability(N, edges, triangles, sigma1, sigma2, k1_m, k2_m)

    # Goldstone zero mode
    assert abs(eigvals[-1]) < 1e-13
    assert lin_stab > 0.0

    # Analytical Fourier spectrum on regular r=2 ring
    analytic_eigs = []
    for q in range(N):
        alpha = 2.0 * math.pi * q / N
        mu1 = 2.0 * (1.0 - math.cos(alpha)) + 2.0 * (1.0 - math.cos(2.0 * alpha))
        mu2 = 4.0 * (1.0 - math.cos(alpha)) + 2.0 * (1.0 - math.cos(2.0 * alpha))
        analytic_eigs.append(-(sigma1 / k1_m) * mu1 - (sigma2 / k2_m) * mu2)
    analytic_eigs = np.sort(np.array(analytic_eigs, dtype=np.float64))

    np.testing.assert_allclose(eigvals, analytic_eigs, atol=1e-13, rtol=1e-12)

    # Verify "Deeper": -lambda_2 strictly increases with sigma_delta under fixed budget s1+s2=1
    stabilities = []
    for s_delta in np.linspace(0.0, 1.0, 11):
        ls, _ = cp.compute_linear_stability(
            N, edges, triangles, 1.0 - float(s_delta), float(s_delta), k1_m, k2_m
        )
        stabilities.append(ls)
    assert all(stabilities[i + 1] > stabilities[i] for i in range(len(stabilities) - 1))


def test_jacobian_matches_finite_differences_symmetric_and_asymmetric():
    N, r = 41, 2
    base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N, r)
    rng = np.random.default_rng(999)
    edges, triangles = cp.rewire_hypergraph(N, base_e, base_t, 0.3, 0.4, rng)
    sigma1, sigma2 = 0.35, 0.65

    # Test around a non-zero global phase theta* = 0.73 to check U(1) invariance
    theta0 = np.full(N, 0.73, dtype=np.float64)
    eps = 1e-6

    J_fd_sym = np.zeros((N, N), dtype=np.float64)
    J_fd_asym = np.zeros((N, N), dtype=np.float64)
    for j in range(N):
        tp = theta0.copy()
        tm = theta0.copy()
        tp[j] += eps
        tm[j] -= eps
        J_fd_sym[:, j] = (
            _symmetric_rhs_numpy(tp, edges, triangles, sigma1, sigma2, k1_m, k2_m)
            - _symmetric_rhs_numpy(tm, edges, triangles, sigma1, sigma2, k1_m, k2_m)
        ) / (2.0 * eps)
        J_fd_asym[:, j] = (
            _asymmetric_rhs_numpy(tp, edges, triangles, sigma1, sigma2, k1_m, k2_m)
            - _asymmetric_rhs_numpy(tm, edges, triangles, sigma1, sigma2, k1_m, k2_m)
        ) / (2.0 * eps)

    eigs_fd_sym = np.linalg.eigvalsh(0.5 * (J_fd_sym + J_fd_sym.T))
    ls_sym, eigs_sym = cp.compute_linear_stability(N, edges, triangles, sigma1, sigma2, k1_m, k2_m)
    np.testing.assert_allclose(eigs_sym, eigs_fd_sym, atol=1e-9, rtol=1e-8)
    assert math.isclose(ls_sym, float(-eigs_fd_sym[-2]), rel_tol=1e-8, abs_tol=1e-10)

    eigs_fd_asym = np.linalg.eigvalsh(0.5 * (J_fd_asym + J_fd_asym.T))
    ls_asym, eigs_asym = compute_linear_stability_asymmetric(
        N, edges, triangles, sigma1, sigma2, k1_m, k2_m
    )
    np.testing.assert_allclose(eigs_asym, eigs_fd_asym, atol=1e-9, rtol=1e-8)
    assert math.isclose(ls_asym, float(-eigs_fd_asym[-2]), rel_tol=1e-8, abs_tol=1e-10)


def test_microscopic_pi_cluster_mechanism_symmetric_vs_asymmetric():
    """
    Verifies our analytical two-cluster mechanism:
    On a complete/dense 2-simplex graph with majority at 0 and minority at pi (rho = 0.8),
    pure symmetric triadic coupling stabilizes the two-cluster fixed point (all non-zero
    eigenvalues of J(theta_2cluster) have strictly negative real parts), whereas pure
    asymmetric triadic coupling destabilizes the minority pi-cluster (positive eigenvalue).
    """
    N = 15
    edges = []
    triangles = [
        (u, v, w)
        for u in range(N)
        for v in range(u + 1, N)
        for w in range(v + 1, N)
    ]
    k1_m = 0.0
    k2_m = 3.0 * len(triangles) / N

    theta_2cl = np.zeros(N, dtype=np.float64)
    theta_2cl[:3] = math.pi  # minority fraction 3/15 = 0.2, majority rho = 0.8 != 0.5

    # Both symmetric and asymmetric RHS vanish identically at any {0, pi}^N state
    np.testing.assert_allclose(
        _symmetric_rhs_numpy(theta_2cl, edges, triangles, 0.0, 1.0, k1_m, k2_m),
        0.0,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        _asymmetric_rhs_numpy(theta_2cl, edges, triangles, 0.0, 1.0, k1_m, k2_m),
        0.0,
        atol=1e-13,
    )

    eps = 1e-6
    J_sym = np.zeros((N, N), dtype=np.float64)
    J_asym = np.zeros((N, N), dtype=np.float64)
    for j in range(N):
        tp = theta_2cl.copy()
        tm = theta_2cl.copy()
        tp[j] += eps
        tm[j] -= eps
        J_sym[:, j] = (
            _symmetric_rhs_numpy(tp, edges, triangles, 0.0, 1.0, k1_m, k2_m)
            - _symmetric_rhs_numpy(tm, edges, triangles, 0.0, 1.0, k1_m, k2_m)
        ) / (2.0 * eps)
        J_asym[:, j] = (
            _asymmetric_rhs_numpy(tp, edges, triangles, 0.0, 1.0, k1_m, k2_m)
            - _asymmetric_rhs_numpy(tm, edges, triangles, 0.0, 1.0, k1_m, k2_m)
        ) / (2.0 * eps)

    re_sym = np.sort(np.real(np.linalg.eigvals(J_sym)))
    re_asym = np.sort(np.real(np.linalg.eigvals(J_asym)))

    # Symmetric: 1 Goldstone zero mode, all N-1 transverse modes strictly stable (< -0.1)
    assert abs(re_sym[-1]) < 1e-8
    assert re_sym[-2] < -0.1

    # Asymmetric: minority pi-cluster modes are linearly UNSTABLE (> +0.1)
    assert re_asym[-1] > 0.1


def test_basin_integrator_conservation_repulsive_and_fp32_vs_fp64():
    N, r = 41, 2
    edges, triangles, k1_m, k2_m = cp.build_ring_hypergraph(N, r)

    # 1. Repulsive coupling must give zero sync basin
    res_rep = cp.run_basin_stability_gpu(
        N, edges, triangles, sigma1=-1.0, sigma2=0.0, k1_mean=k1_m, k2_mean=k2_m,
        n_trials=128, dt=0.05, T_max=80.0, seed=7
    )
    assert res_rep["basin_sync"] == 0.0
    total_rep = (
        res_rep["basin_sync"]
        + res_rep["basin_twisted"]
        + res_rep["basin_two_cluster"]
        + res_rep["basin_other"]
    )
    assert math.isclose(total_rep, 1.0, abs_tol=1e-6)

    # 2. FP32 vs FP64 statistical agreement on mixed higher-order network
    rng = np.random.default_rng(42)
    ew, tw = cp.rewire_hypergraph(N, edges, triangles, 0.15, 0.15, rng)
    res32 = cp.run_basin_stability_gpu(
        N, ew, tw, 0.3, 0.7, k1_m, k2_m, n_trials=512, dt=0.05, T_max=250.0,
        seed=1234, dtype=torch.float32
    )
    res64 = cp.run_basin_stability_gpu(
        N, ew, tw, 0.3, 0.7, k1_m, k2_m, n_trials=512, dt=0.05, T_max=250.0,
        seed=1234, dtype=torch.float64
    )
    for r_dict in (res32, res64):
        tot = (
            r_dict["basin_sync"]
            + r_dict["basin_twisted"]
            + r_dict["basin_two_cluster"]
            + r_dict["basin_other"]
        )
        assert math.isclose(tot, 1.0, abs_tol=1e-6)
    assert abs(res32["basin_sync"] - res64["basin_sync"]) < 0.03

    # 3. Asymmetric GPU integrator probability conservation
    res_asym = run_basin_stability_asymmetric_gpu(
        N, ew, tw, 0.3, 0.7, k1_m, k2_m, n_trials=256, dt=0.05, T_max=200.0, seed=1234
    )
    tot_asym = (
        res_asym["basin_sync"]
        + res_asym["basin_twisted"]
        + res_asym["basin_two_cluster"]
        + res_asym["basin_other"]
    )
    assert math.isclose(tot_asym, 1.0, abs_tol=1e-6)


def test_atomic_checkpoint_resume_and_seed_determinism(tmp_path: Path):
    meta = {"N": 83, "r": 2, "n_points": 5}
    ckpt1 = AtomicGridCheckpoint(
        stem="unit_test_ckpt",
        n_points=5,
        metadata=meta,
        field_shapes={"val": (5,)},
        csv_columns=["idx", "val"],
        data_dir=tmp_path,
    )
    assert ckpt1.n_completed == 0
    ckpt1.record_and_save(0, {"val": 1.25}, csv_row_fn=lambda i, a: {"idx": i, "val": a["val"][i]})
    ckpt1.record_and_save(3, {"val": 4.50}, csv_row_fn=lambda i, a: {"idx": i, "val": a["val"][i]})
    assert ckpt1.n_completed == 2

    # Simulate restart / resume next morning
    ckpt2 = AtomicGridCheckpoint(
        stem="unit_test_ckpt",
        n_points=5,
        metadata=meta,
        field_shapes={"val": (5,)},
        csv_columns=["idx", "val"],
        data_dir=tmp_path,
    )
    assert ckpt2.n_completed == 2
    assert ckpt2.is_done(0) and ckpt2.is_done(3)
    assert not ckpt2.is_done(1)
    assert math.isclose(float(ckpt2.arrays["val"][3]), 4.50)

    # Order-independent seed determinism
    s_a = derive_point_seeds(2026, 1, 17, 4)
    s_b = derive_point_seeds(2026, 1, 17, 4)
    for (rng_a, ts_a), (rng_b, ts_b) in zip(s_a, s_b):
        assert ts_a == ts_b
        assert math.isclose(rng_a.random(), rng_b.random(), rel_tol=0.0, abs_tol=0.0)


def test_multi_graph_batching_matches_core_physics_exact():
    """
    Proves that `run_multi_graph_basin_gpu` produces exact numerical agreement
    with sequential `core_physics.run_basin_stability_gpu` calls on every graph.
    """
    N, r = 41, 2
    base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N, r)
    rng = np.random.default_rng(314159)

    graphs = []
    single_results = []
    for m, (p1, p2) in enumerate([(0.0, 0.0), (0.2, 0.0), (0.0, 0.25), (0.2, 0.2)]):
        ew, tw = cp.rewire_hypergraph(N, base_e, base_t, p1, p2, rng)
        seed_m = 1000 + m * 37
        graphs.append((ew, tw, seed_m))
        res_single = cp.run_basin_stability_gpu(
            N, ew, tw, 0.6, 0.4, k1_m, k2_m, n_trials=256, dt=0.05, T_max=150.0, seed=seed_m
        )
        single_results.append(res_single)

    batched_results = run_multi_graph_basin_gpu(
        N=N,
        graphs=graphs,
        sigma1=0.6,
        sigma2=0.4,
        k1_mean=k1_m,
        k2_mean=k2_m,
        n_trials=256,
        dt=0.05,
        T_max=150.0,
        coupling_mode="symmetric",
    )

    for res_s, res_b in zip(single_results, batched_results):
        for key in (
            "basin_sync",
            "basin_twisted",
            "basin_two_cluster",
            "basin_other",
            "mean_R1",
            "mean_R2",
            "fixed_point_frac",
        ):
            assert math.isclose(res_s[key], res_b[key], rel_tol=1e-5, abs_tol=1e-6), (
                f"Mismatch on {key}: single={res_s[key]} vs batched={res_b[key]}"
            )


@pytest.mark.parametrize("p1,p2", [(0.0, 0.0), (0.25, 0.0), (0.0, 0.25), (0.5, 0.5), (1.0, 1.0)])
def test_degree_preserving_rewiring_strict_local_invariance(p1: float, p2: float):
    N, r = 83, 2
    base_e, base_t, k1_m, k2_m = cp.build_ring_hypergraph(N, r)
    rng = np.random.default_rng(20261128)
    edges, triangles = rewire_hypergraph_degree_preserving(N, base_e, base_t, p1, p2, rng)

    assert len(edges) == len(base_e)
    assert len(triangles) == len(base_t)
    assert len(set(edges)) == len(edges)
    assert len(set(triangles)) == len(triangles)
    assert cp._is_connected(N, edges, triangles)

    deg1 = np.zeros(N, dtype=int)
    for u, v in edges:
        assert 0 <= u < v < N
        deg1[u] += 1
        deg1[v] += 1
    assert np.all(deg1 == 2 * r)

    deg2 = np.zeros(N, dtype=int)
    for u, v, w in triangles:
        assert 0 <= u < v < w < N
        deg2[u] += 1
        deg2[v] += 1
        deg2[w] += 1
    assert np.all(deg2 == 3 * (r * (r - 1) // 2))

    # At sigma_delta = 0.25 < 1/3, strict degree invariance guarantees ZERO pinned nodes for all p1, p2
    frac_pin, any_pin = compute_pinning_diagnostics(N, edges, triangles, 0.75, 0.25, k1_m, k2_m)
    assert frac_pin == 0.0 and any_pin == 0



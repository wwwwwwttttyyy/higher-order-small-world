import math
import time
import numpy as np
import torch


def build_ring_hypergraph(N: int = 83, r: int = 2):
    """
    构造规则环状 2-单纯复形（与 Zhang et al., Science Advances 2024 对齐）。
    - 二体边 E1: 每个节点连左右各 r 个邻居，共 N*r 条无向边，平均度 k1 = 2r
    - 三体超边 E2: 环上所有跨度 <= r 的闭合三角形，共 N*C(r,2) 个，平均度 k2 = 3*C(r,2)
    """
    edge_set = set()
    for i in range(N):
        for d in range(1, r + 1):
            u, v = i, (i + d) % N
            edge_set.add((min(u, v), max(u, v)))

    tri_set = set()
    for i in range(N):
        for a in range(1, r + 1):
            for b in range(a + 1, r + 1):
                tri = tuple(sorted((i, (i + a) % N, (i + b) % N)))
                tri_set.add(tri)

    edges = sorted(edge_set)
    triangles = sorted(tri_set)
    k1_mean = 2.0 * len(edges) / N
    k2_mean = 3.0 * len(triangles) / N
    return edges, triangles, k1_mean, k2_mean


def _is_connected(N: int, edges: list, triangles: list) -> bool:
    """检查二体+三体联合 1-骨架是否连通"""
    adj = [[] for _ in range(N)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    for u, v, w in triangles:
        adj[u].extend((v, w))
        adj[v].extend((u, w))
        adj[w].extend((u, v))
    visited = [False] * N
    stack = [0]
    visited[0] = True
    count = 1
    while stack:
        curr = stack.pop()
        for nxt in adj[curr]:
            if not visited[nxt]:
                visited[nxt] = True
                count += 1
                stack.append(nxt)
    return count == N


def rewire_hypergraph(
    N: int,
    base_edges: list,
    base_triangles: list,
    p1: float,
    p2: float,
    rng: np.random.Generator,
    ensure_connected: bool = True,
):
    """
    独立小世界重连（保持总边数与总三角形数严格不变，因此平均度 k1_mean, k2_mean 守恒）：
    - 二体边以概率 p1 重连：保留一个端点，另一端点随机连到新节点（无自环、无重边）
    - 三体超边以概率 p2 重连：保留一个锚点，另两个节点随机重选构成长程三体捷径（无重边）
    """
    for _ in range(50):  # 最多重试 50 次保证连通
        # 1. 重连二体边
        edge_set = set(base_edges)
        for e in list(base_edges):
            if p1 > 0.0 and rng.random() < p1:
                edge_set.remove(e)
                anchor = e[int(rng.integers(0, 2))]
                while True:
                    v_new = int(rng.integers(0, N))
                    if v_new == anchor:
                        continue
                    cand = (min(anchor, v_new), max(anchor, v_new))
                    if cand not in edge_set:
                        edge_set.add(cand)
                        break

        # 2. 重连三体超边
        tri_set = set(base_triangles)
        for t in list(base_triangles):
            if p2 > 0.0 and rng.random() < p2:
                tri_set.remove(t)
                anchor = t[int(rng.integers(0, 3))]
                while True:
                    v_new = int(rng.integers(0, N))
                    w_new = int(rng.integers(0, N))
                    if v_new == anchor or w_new == anchor or v_new == w_new:
                        continue
                    cand = tuple(sorted((anchor, v_new, w_new)))
                    if cand not in tri_set:
                        tri_set.add(cand)
                        break

        edges = sorted(edge_set)
        triangles = sorted(tri_set)
        if (not ensure_connected) or _is_connected(N, edges, triangles):
            return edges, triangles

    raise RuntimeError(f"Failed to generate connected rewired hypergraph for p1={p1}, p2={p2}")


def compute_linear_stability(
    N: int,
    edges: list,
    triangles: list,
    sigma1: float,
    sigma2: float,
    k1_mean: float,
    k2_mean: float,
):
    """
    计算完全同步态 (theta_1 = ... = theta_N) 的精确线性稳定性。
    在均一度归一化下，雅可比矩阵 J = -(sigma1/k1_mean)*L1 - (sigma2/k2_mean)*L2 严格实对称负半定：
    - L1 为标准图拉普拉斯矩阵
    - L2 为二阶广义拉普拉斯矩阵 (Lucas et al., Phys. Rev. Research 2020)
    返回：
    - linear_stability = -lambda_2 (>=0，越大代表势阱越深、微扰衰减越快)
    - eigvals: 完整特征值谱（升序，eigvals[-1] == 0）
    """
    L1 = np.zeros((N, N), dtype=np.float64)
    for u, v in edges:
        L1[u, v] -= 1.0
        L1[v, u] -= 1.0
        L1[u, u] += 1.0
        L1[v, v] += 1.0

    L2 = np.zeros((N, N), dtype=np.float64)
    for u, v, w in triangles:
        L2[u, v] -= 1.0
        L2[v, u] -= 1.0
        L2[u, w] -= 1.0
        L2[w, u] -= 1.0
        L2[v, w] -= 1.0
        L2[w, v] -= 1.0
        L2[u, u] += 2.0
        L2[v, v] += 2.0
        L2[w, w] += 2.0

    J = np.zeros((N, N), dtype=np.float64)
    if k1_mean > 0:
        J -= (sigma1 / k1_mean) * L1
    if k2_mean > 0:
        J -= (sigma2 / k2_mean) * L2

    eigvals = np.linalg.eigvalsh(J)  # 升序排列，eigvals[-1] 对应 0 特征值
    linear_stability = float(-eigvals[-2])
    return linear_stability, eigvals


@torch.no_grad()
def run_basin_stability_gpu(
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
    """
    PyTorch GPU 批处理 RK4 积分器（采用 (N, B) 内存布局实现显存合并访问）。
    在 RTX 4070 Super 上同时积分 4096~10000 条初值轨迹仅需数秒。
    
    将最终吸引子划分为四个互斥的物理类别：
    1. sync: 完全同步态 (q = 0, R1 > 0.999)
    2. twisted: 扭曲态/准扭曲态 (q != 0, R_q > 0.95 且收敛到不动点)
    3. two_cluster: 双簇反相态 (非同步非扭曲，二阶 Daido 序参量 R2 > 0.95)
    4. other: 其余无序态/多簇态/非定态
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    # 关键优化：张量排布为 (N, B)，让 B 维连续，CUDA index_add_(0, ...) 带宽极高
    theta = (torch.rand((N, n_trials), generator=gen, device=dev, dtype=dtype) * 2.0 - 1.0) * math.pi

    has_e1 = len(edges) > 0 and sigma1 != 0.0 and k1_mean > 0.0
    has_e2 = len(triangles) > 0 and sigma2 != 0.0 and k2_mean > 0.0

    if has_e1:
        e_arr = torch.tensor(edges, dtype=torch.long, device=dev)
        e_u, e_v = e_arr[:, 0], e_arr[:, 1]
        c1 = float(sigma1 / k1_mean)

    if has_e2:
        t_arr = torch.tensor(triangles, dtype=torch.long, device=dev)
        t_u, t_v, t_w = t_arr[:, 0], t_arr[:, 1], t_arr[:, 2]
        c2 = float(sigma2 / k2_mean)

    def rhs(th: torch.Tensor) -> torch.Tensor:
        dth = torch.zeros_like(th)
        if has_e1:
            diff = torch.sin(th[e_v] - th[e_u]) * c1
            dth.index_add_(0, e_u, diff)
            dth.index_add_(0, e_v, -diff)
        if has_e2:
            tu, tv, tw = th[t_u], th[t_v], th[t_w]
            dth.index_add_(0, t_u, torch.sin(tv + tw - 2.0 * tu) * c2)
            dth.index_add_(0, t_v, torch.sin(tu + tw - 2.0 * tv) * c2)
            dth.index_add_(0, t_w, torch.sin(tu + tv - 2.0 * tw) * c2)
        return dth

    n_steps = int(round(T_max / dt))
    conv_time = torch.full((n_trials,), float("nan"), device=dev, dtype=dtype)
    converged_mask = torch.zeros(n_trials, device=dev, dtype=torch.bool)

    for step in range(1, n_steps + 1):
        k1 = rhs(theta)
        k2 = rhs(theta + 0.5 * dt * k1)
        k3 = rhs(theta + 0.5 * dt * k2)
        k4 = rhs(theta + dt * k3)
        theta = theta + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        # 每 50 步包裹相位防精度漂移，并记录首次收敛时间
        if step % 50 == 0:
            theta = torch.remainder(theta + math.pi, 2.0 * math.pi) - math.pi
            max_vel = k1.abs().max(dim=0).values
            newly_conv = (~converged_mask) & (max_vel < 1e-3)
            if newly_conv.any():
                conv_time[newly_conv] = step * dt
                converged_mask |= newly_conv

    # 最终状态诊断
    max_vel = rhs(theta).abs().max(dim=0).values
    is_fixed = max_vel < 1e-2

    # 1. 一阶与二阶 Kuramoto/Daido 序参量
    R1 = torch.sqrt(torch.cos(theta).mean(dim=0) ** 2 + torch.sin(theta).mean(dim=0) ** 2)
    R2 = torch.sqrt(torch.cos(2.0 * theta).mean(dim=0) ** 2 + torch.sin(2.0 * theta).mean(dim=0) ** 2)

    # 2. 沿原始环顺序计算卷绕数 q 与广义扭曲序参量 R_q
    dphi = theta.roll(-1, dims=0) - theta
    dphi = torch.atan2(torch.sin(dphi), torch.cos(dphi))
    q = torch.round(dphi.sum(dim=0) / (2.0 * math.pi)).to(torch.int64)

    idx = torch.arange(N, device=dev, dtype=dtype).unsqueeze(1)
    psi = theta - (2.0 * math.pi / N) * idx * q.to(dtype).unsqueeze(0)
    Rq = torch.sqrt(torch.cos(psi).mean(dim=0) ** 2 + torch.sin(psi).mean(dim=0) ** 2)

    # 3. 互斥吸引子分类
    is_sync = R1 > 0.999
    is_twisted = (~is_sync) & (q != 0) & (Rq > 0.95) & is_fixed
    is_twocluster = (~is_sync) & (~is_twisted) & (R2 > 0.95)
    is_other = ~(is_sync | is_twisted | is_twocluster)

    sync_times = conv_time[is_sync & (~torch.isnan(conv_time))]
    mean_sync_time = float(sync_times.mean().item()) if sync_times.numel() > 0 else float("nan")

    return {
        "basin_sync": float(is_sync.float().mean().item()),
        "basin_twisted": float(is_twisted.float().mean().item()),
        "basin_two_cluster": float(is_twocluster.float().mean().item()),
        "basin_other": float(is_other.float().mean().item()),
        "mean_R1": float(R1.mean().item()),
        "mean_R2": float(R2.mean().item()),
        "mean_sync_time": mean_sync_time,
        "fixed_point_frac": float(is_fixed.float().mean().item()),
    }


if __name__ == "__main__":
    # 快速冒烟测试：15秒内验证 4070S 速度、复现"更深但更小"，并预览 p1 vs p2 非对称效应
    N, r = 83, 2
    base_e, base_t, k1_m, k2_m = build_ring_hypergraph(N, r)
    rng = np.random.default_rng(12345)

    configs = [
        ("纯二体环 (对照)", 1.0, 0.0, 0.0, 0.0),
        ("高阶环 (SciAdv2024)", 0.3, 0.7, 0.0, 0.0),
        ("高阶环 + 仅二体捷径 (p1=0.2)", 0.3, 0.7, 0.2, 0.0),
        ("高阶环 + 仅三体捷径 (p2=0.2)", 0.3, 0.7, 0.0, 0.2),
        ("高阶环 + 同步重连 (p1=p2=0.2)", 0.3, 0.7, 0.2, 0.2),
    ]

    print(f"Device: {'CUDA - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"{'场景':<28} | {'-λ2(深度)':>9} | {'Sync盆':>7} | {'Twisted':>7} | {'2-Clust':>7} | {'Other':>7} | {'耗时':>6}")
    print("-" * 88)
    for name, s1, s2, p1, p2 in configs:
        t0 = time.time()
        e, t = rewire_hypergraph(N, base_e, base_t, p1, p2, rng)
        lin_stab, _ = compute_linear_stability(N, e, t, s1, s2, k1_m, k2_m)
        res = run_basin_stability_gpu(N, e, t, s1, s2, k1_m, k2_m, n_trials=4096, dt=0.05, T_max=500.0)
        elapsed = time.time() - t0
        print(
            f"{name:<28} | {lin_stab:9.5f} | {res['basin_sync']:7.4f} | "
            f"{res['basin_twisted']:7.4f} | {res['basin_two_cluster']:7.4f} | "
            f"{res['basin_other']:7.4f} | {elapsed:5.2f}s"
        )

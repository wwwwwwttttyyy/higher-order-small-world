# *Physical Review E* 逐条审稿回复信（Response to Referee Report）

**稿件标题：** *Asymmetric Small-World Rewiring Reshapes the Linear-versus-Basin Stability Trade-Off in Higher-Order Kuramoto Networks*  
**修订稿文件：** [main.pdf](file:///C:/Users/tywei/.gemini/antigravity/scratch/higher_order_small_world/manuscript/main.pdf)（源码：[main.tex](file:///C:/Users/tywei/.gemini/antigravity/scratch/higher_order_small_world/manuscript/main.tex)）  
**新增控制实验脚本：** [exp7_referee_controls.py](file:///C:/Users/tywei/.gemini/antigravity/scratch/higher_order_small_world/experiments/exp7_referee_controls.py)

> [!IMPORTANT]
> **总体修订摘要**
> 感谢审稿人深入、严谨且极具建设性的评审。我们完全认同审稿人的核心诊断：初稿中若干基于固定背景或归一化权重的启发式结论在措辞上超出了严格数学证明的边界。在本次大修中，我们完成了 **6 组定向因果与统计控制实验（`Exp7`）**、重构了 **Sec. III 的变分/微扰理论与完整 $N\times N$ 二团簇雅可比谱理论**、新增了审稿人建议的四子图微观机制专图 **[Fig. 8](file:///C:/Users/tywei/.gemini/antigravity/scratch/higher_order_small_world/figures/fig8_microscopic_pinning_theory.pdf)**，并全面校准了全文术语与证据边界。

---

## 一、对主要审稿意见的逐条回复（Major Comments）

### 1. 关于谱交叉点 $\sigma_\Delta^* = 3/7$ 的数学严格性与参数依赖（Major Comment 1）
- **审稿人关切：** 令 $\sigma_1/\langle k^{(1)}\rangle = \sigma_2/\langle k^{(2)}\rangle$ 仅使两拉普拉斯算子前的系数相等，因重连后 $\tilde{L}^{(1)}$ 与 $\tilde{L}^{(2)}$ 不再对易且拓扑扰动不等价，不能构成严格谱交叉证明。要求给出特征值微扰分析、加密扫描交叉轨迹，并检验对 $p, N, r$ 与重连协议的依赖。
- **修订与补充结果（见 Sec. III.A Eqs. (8)–(10) 及 [Fig. 2(b) 插图](file:///C:/Users/tywei/.gemini/antigravity/scratch/higher_order_small_world/figures/fig2_1d_asymmetry_slices.pdf)）：**
  1. **Courant–Fischer 变分与一阶 Rayleigh–Schrödinger 微扰推导：** 我们在修订稿 Eq. (8) 明确写出非对易变分式，并指出由于 $L_{ii}^{(1)}=k_i^{(1)}$ 而 $L_{ii}^{(2)}=2k_i^{(2)}$，归一化算子迹满足 $\mathrm{Tr}(\tilde{L}^{(1)})=N$ 与 $\mathrm{Tr}(\tilde{L}^{(2)})=2N$。在 $q=\pm 1$ 简并环模子空间上展开一阶期望 Rayleigh 商［Eq. (10)］得到捷径斜率 $\frac{N}{N-1}[(1-\sigma_\Delta)p_1 + 2\sigma_\Delta p_2]$，给出**一阶微扰交叉值 $\sigma_{\Delta,\mathrm{pert}}^* = 1/3$**，并将 $\sigma_\Delta^{\mathrm{wt}} = 3/7$ 明确定位为归一化耦合权重参考尺度（characteristic reference scale）。
  2. **加密扫描经验谱交叉轨迹 $\sigma_\Delta^\times(p)$（每点 $64$ 个独立图实现）：** 在 Fig. 2(b) 新增插图直接测量 $-\lambda_2(p,0;\sigma_\Delta^\times) = -\lambda_2(0,p;\sigma_\Delta^\times)$：
     - 在 **WS 重连**（$N=83, r=2$）下，实际交叉点在整个 $p\in[0.10, 1.0]$ 区间稳定落在 **$\sigma_\Delta^\times(p)\in [0.33, 0.37]$**，与一阶微扰预言 $1/3$ 高度吻合（在 $N=167, r=2$ 下为 $0.350$；在 $|E_2|=|E_1|=3N$ 的 $r=3$ 下移至 $0.285$，而非权重比 $9/15=0.60$）。
     - 在 **DP 保度单顶点交换**（$r=2$）下，由于小 $p_2$ 时每次单顶点交换仍保留一条局部环边，长程弦效率减半，$\sigma_\Delta^\times(p)$ 由小 $p$ 处的 $0.60\text{--}0.72$ 随 $p\to 1$ 穿过 $3/7$ 降至 $0.285$。
  3. 全文已彻底删去“exact spectral crossover”表述，统一修订为由微扰与 Courant–Fischer 局域化共同决定的**特征谱交叉带（characteristic spectral crossover）**。

---

### 2. 关于完整二团簇雅可比矩阵横向特征谱与节点条件钉扎验证（Major Comment 2）
- **审稿人关切：** 原 Eq. (10) $\lambda_i^{(\pi)}$ 仅是固定背景近似下的对角元 $J_{ii}$，不等于完整系统横向本征值；要求推导任意 $\{0,\pi\}^N$ 二团簇态的完整 $N\times N$ 雅可比矩阵，并直接统计 $P(\text{实际钉扎}\mid \lambda_i^{(\pi)}<0)$ 与 $P(\text{实际钉扎}\mid \lambda_i^{(\pi)}>0)$。
- **修订与补充结果（见 Sec. III.C Eqs. (15)–(18)、Sec. V.B 及新增 [Fig. 8(c)–(d)](file:///C:/Users/tywei/.gemini/antigravity/scratch/higher_order_small_world/figures/fig8_microscopic_pinning_theory.pdf)）：**
  1. **任意二团簇平衡态 $\theta_i^* = s_i\pi$（伊辛变量 $\varsigma_i = (-1)^{s_i}$）的精确 $N\times N$ 雅可比矩阵［Eq. (15)］：** 导出完整解析矩阵元 $J_{uv}^{(1)} = (\sigma_1/\langle k^{(1)}\rangle)\varsigma_u\varsigma_v$ 及三体行贡献 $J_{uu}^{(2)} = -(2\sigma_2/\langle k^{(2)}\rangle)\sum\varsigma_v\varsigma_w,\; J_{uv}^{(2)} = (\sigma_2/\langle k^{(2)}\rangle)\sum\varsigma_v\varsigma_w$，指出混合构型下 $J(\bm{s})$ 的一般**非对称性**及完整横向稳定性判据 $\lambda_{\max}^\perp(\bm{s}) = \max_{\lambda\neq 0}\mathrm{Re}\,\lambda(J(\bm{s})) < 0$［Eq. (16)］，并将 $\lambda_i^{(\pi)} = J_{ii}(\bm{e}_i)$ 严格界定为单孤子构型的冻结背景对角元（Schur 补二阶邻域弛豫修正为小量正移）。
  2. **单孤子全谱对比［Fig. 8(d) 主图］：** 对 $32$ 张 WS 超图共 $2656$ 个单节点孤子构型精确对角化 $83\times 83$ 矩阵 $J(\bm{e}_i)$，$\lambda_{\max}^\perp(\bm{e}_i)$ 与对角近似 $\lambda_i^{(\pi)}$ 的**符号一致率达 $96.5\%$**；对动力学实际收敛的多缺陷二团簇吸引子进行全谱检验，**$93.0\%$ 严格满足 $\lambda_{\max}^\perp(\bm{s}) < 0$**［Fig. 8(d) 插图］。
  3. **节点级条件钉扎概率验证［Fig. 8(c)］：** 跨 $2656$ 个节点 $\times 1024$ 条随机初值轨迹（共 $32\,768$ 条轨迹）统计得：
     $$P(\text{pinned}\mid \lambda_i^{(\pi)} < 0) = \mathbf{0.0778} \quad (\text{其中 } 79.0\% \text{ 的节点在 } >1\% \text{ 轨迹中发生钉扎}),$$
     $$P(\text{pinned}\mid \lambda_i^{(\pi)} > 0) = \mathbf{0.00122},$$
     预测陷阱节点的实际反相捕获率**富集逾 $64$ 倍**，并在 $\lambda_i^{(\pi)}=0$ 处呈现陡峭阶跃开启。

---

### 3. 关于 $\sigma_{\Delta,c} = 1/3$ 适用范围与团簇间相对相位模（Major Comment 3）
- **审稿人关切：** 需引入两团簇间集体相对相位差 $\delta$ 的动力学与增长率 $\lambda_{\mathrm{rel}} = \sigma_1 - 2\sigma_2(2\rho-1)^2$，并严格区分单节点阈值、平均场阈值与一般稀疏度正则网络中的多节点反相态。
- **修订与补充结果（见 Sec. III.B Eqs. (11)–(14)）：**
  1. 在 Sec. III.B 同时导出平均场**团簇内横向模** $\lambda_{\mathrm{intra}}(\rho)$［Eq. (11)］与**团簇间集体相对相位方程** $\dot{\delta} = -[(1-\sigma_\Delta)+4\sigma_\Delta\rho(1-\rho)]\sin\delta - \sigma_\Delta[\rho^2+(1-\rho)^2]\sin 2\delta$ 及其 $\delta=\pi$ 增长率 $\lambda_{\mathrm{rel}}(\rho) = (1-\sigma_\Delta) - 2\sigma_\Delta(2\rho-1)^2$［Eqs. (12)–(13)］。指出在 $\rho\in(1/2,1)$ 内 $\lambda_{\mathrm{rel}}<0$ 比 $\lambda_{\mathrm{intra}}<0$ 更苛刻，而当 $\rho\to 1^-$ 时二者共同收敛至 $\sigma_{\Delta,c}^{\mathrm{MF}} = 1/3$［Eq. (14)］。
  2. 明确界定：$\sigma_{\Delta,c}^{\mathrm{MF}} = 1/3$ 仅禁止 $(4,3)$-正则超图上的**孤立单节点** $\pi$-缺陷，并不排除稀疏网络上的**多节点连续局部团簇**。当 `DP` 在 $p_1\to 1, p_2=0$ 时，未重连的局部环三角形内部若同时翻转相邻多节点，其二体边界张力低于均匀混合近似，定量解释了 `DP` 在 $\sigma_\Delta=0.25 < 1/3, p_1=1$ 处观测到的少量残余二团簇态（$S_B^{\mathrm{2\text{-}clust}} = 0.164$，而在 $p_1=0.60, N=503$ 时仅约 $0.023$）。

---

### 4. 关于保度重连因果分离与固定网络局部度数归一化控制（Major Comment 4）
- **审稿人关切：** WS 与 DP 除度分布外还可能改变路径长度、聚类或阶间重叠，不能仅凭二者对照声称“完全因果分离”；建议在**固定同一 WS 网络**上实施局部度数归一化控制并明确处理零度节点。
- **修订与补充结果（见 Sec. II.B Eq. (3)、Sec. V.B 及 [Fig. 8(b)](file:///C:/Users/tywei/.gemini/antigravity/scratch/higher_order_small_world/figures/fig8_microscopic_pinning_theory.pdf)）：**
  1. 首先在 Eq. (3) 定量测量阶间重叠率 $\mathcal{O}_{12}$，证实 WS 与 DP 在相同 $p_1$ 下重叠率几乎一致（如 $p_1=0.60$ 时分别为 $0.422$ 与 $0.401$）。
  2. 进一步按审稿人建议，在**完全同一批 WS 重连图与完全同一组初值**上运行局部度数归一化动力学 $\sigma_m/\max(k_i^{(m)}, 1)$（`Exp7-3`，Fig. 8b）：在不改变任何路径长度、聚类系数、度关联或阶间重叠的前提下，$p_1=0.55$（无零度节点）处的同步盆由标准 WS 的 **`0.505` 直接恢复至 `0.993`**（与 `DP` 的 `0.996` 一致）！而在 $p_1\ge 0.75$ 处，含有二体零度孤立节点（$k_i^{(1)}=0 \implies A_{ij}^{(1)}\equiv 0$，任何有限局部权重均无法提供二体恢复力矩）的图占比为 $P(\exists i: k_i^{(1)}=0) = 0.438$，局部归一化同步盆（$p_1=1$ 时为 `0.560`）精准贴合非孤立理论上限 $1 - 0.438 = 0.562$。同时删除了“complete causal separation”等过度措辞。

---

### 5. 关于匹配完整线性谱的 $2\sin(2\theta_j-\theta_l-\theta_i)$ 非对称三体耦合对照（Major Comment 5）
- **审稿人关切：** 原非对称耦合在同步态附近的线性三体项减半，同时改变了线性耦合强度与非线性谐波；建议引入 $f_{\mathrm{asym}} = 2\sin(2\theta_j-\theta_l-\theta_i)$ 使同步态雅可比矩阵完全一致。
- **修订与补充结果（见 Sec. II.C Eq. (5)、Sec. V.A 及更新后的 [Fig. 5(c)–(d)](file:///C:/Users/tywei/.gemini/antigravity/scratch/higher_order_small_world/figures/fig5_robustness_and_mechanism.pdf)）：**
  - 新增 `Exp7-2`（$\sigma_2^{\mathrm{asym}} = 2\sigma_\Delta = 0.80$，$27$ 个网格点 $\times 16\,384$ 条轨迹）。如 Fig. 5(c) 所示，$2\times$ 非对称模型与对称模型的 $-\lambda_2(p)$ 曲线完全重合（共享**完全相同的 $N\times N$ 同步态雅可比矩阵 $J$**）；然而在 Fig. 5(d) 中，消除 $-2\theta_i$ 二次谐波后全局同步盆依然单调升至 **`0.9995`**（$p_1$）、**`0.9965`**（$p_1=p_2$）与 **`0.7588`**（$p_2$，较对称模型 $0.0006$ 高出逾 **$1260$ 倍**），严格证明即使整个线性谱完全一致，非线性谐波结构仍决定全局吸引盆命运。

---

### 6. 关于固有频率异质性判据统一、局部势垒定义域与高斯缺陷计数（Major Comment 6）
- **审稿人关切：** (1) $R_1>0.92$ 会混入含 $1\text{--}3$ 个 $\pi$ 缺陷的状态；(2) $|\omega_{\mathrm{esc}}^{(\pi)}|\approx 0.0533$ 必须限定在相邻鞍点局部区间内，否则全局最大值为 $0.8686$；(3) 需区分 $|\omega_i|>0.0533$ 与标准差 $\gamma$，给出单节点有效势能图及不同 $\gamma$ 下实际缺陷数量与高斯理论对比。
- **修订与补充结果（见 Sec. V.C Eqs. (20)–(22)、更新后的 [Fig. 7(a)–(d)](file:///C:/Users/tywei/.gemini/antigravity/scratch/higher_order_small_world/figures/fig7_heterogeneous_freq.pdf) 及 [Fig. 8(a)](file:///C:/Users/tywei/.gemini/antigravity/scratch/higher_order_small_world/figures/fig8_microscopic_pinning_theory.pdf)）：**
  1. **统一严格零 $\pi$-缺陷半球一致锁相判据 $S_B^{\mathrm{unison}}$（`Exp7-5`）：** 要求锁频且**无任何反相缺陷** $n_\pi \equiv \sum_i \mathbb{I}[|\mathrm{wrap}(\theta_i-\Psi)|>\pi/2] = 0$（自动保证 $q=0$，并在 $\gamma=0$ 时与全同振子完全同步无缝衔接）。在此严格判据下，超临界 $\sigma_\Delta=0.40$ 的 `DP` $p_1=0.60$ 无缺陷同步盆从 $\gamma=0$ 的 **`0.071`** 飙升 **$11.4$ 倍**至 $\gamma=0.20$ 的 **`0.809`**（`WS` $p_1=0.60$ 从 `0.008` 飙升 **$30$ 倍**至 `0.243`），物理效应比原宽松判据更加显著！
  2. **明确局部鞍结分岔区间 $\phi\in(0, \phi_s)$ 与单节点势能图：** 在 Eq. (20)–(21) 明确定义相邻不稳定平衡点 $\phi_s = \arccos(\sigma_1/2\sigma_2) = \arccos(0.75) \approx 0.723\text{ rad}$，严格写出局部逃逸阈值 $|\omega_{\mathrm{esc}}^{(\pi)}| = \max_{\phi\in(0,\phi_s)}[\sigma_2\sin 2\phi - \sigma_1\sin\phi] \approx 0.0533$，并在 Fig. 8(a) 及其插图中直观展示主势阱、次级 $\pi$ 势阱、鞍点 $\pm(\pi-\phi_s)$ 与局部恢复力矩阴影域。
  3. **高斯解钉扎存活率与实际缺陷数对比［Eq. (22) & Fig. 7(c)］：** 从 $\omega_i\sim\mathcal{N}(0,\gamma^2)$ 导出平均存活反相缺陷数 $\langle n_\pi(\gamma)\rangle \approx n_0\,\mathrm{erf}[|\omega_{\mathrm{esc}}^{(\pi)}|/(\sqrt{2}\gamma)]$；Fig. 7(c) 显示实测 $\langle n_\pi\rangle$ 从 $3.85$（$\gamma=0$）单调降至 $0.33$（$\gamma=0.20$），与无自由参数高斯误差函数理论曲线定量吻合。

---

### 7. 关于扩展有限尺寸标度（至 $N=503$）与函数拟合对比（Major Comment 7）
- **审稿人关切：** 五个尺寸不足以证明 $N\to\infty$ 热力学极限，且 $1-(1-q_{\mathrm{starve}})^N$ 隐含独立性与必然捕获假设；建议扩展更大 $N$、对比 $e^{-aN}, N^{-\alpha}, S_\infty + b N^{-\beta}$，并将措辞改为“robust finite-size synchronization plateau”。
- **修订与补充结果（见 Sec. V.B、Table II 及 [Fig. 6(d)](file:///C:/Users/tywei/.gemini/antigravity/scratch/higher_order_small_world/figures/fig6_degree_preserving_and_fss.pdf)）：**
  1. 新增素数尺寸 **$N=379$ 与 $N=503$**（`Exp7-6`，跨越 $12.3$ 倍系统规模）：在 $N=503$ 下，`DP` $(0.60,0)$ 仍高达 **$S_B = 0.9767$**（$-\lambda_2=0.1663$），而 `WS` $(0.60,0)$ 跌至 **$S_B = 0.0072$**（$-\lambda_2=0.1746$），二者差距扩大至 **$135.7$ 倍**。
  2. 定量对比三种标度形式：`WS` $(0.60,0)$ 严格服从指数衰减 $S_B(N) = 1.076\,e^{-0.0100 N}$（**$R^2 = 0.9954$**，显著优于幂律 $N^{-0.94}$ 的 $R^2 = 0.9375$），且宏观指数衰减率 $a = 0.0100$ 与微观泊松捕获率乘积 $a_{\mathrm{micro}} \approx \langle f_{\mathrm{pin}}\rangle\,P(\text{pinned}\mid\lambda_i^{(\pi)}<0) = 0.144 \times 0.0778 = 0.0112$ 定量闭合！`DP` $(0.60,0)$ 则由渐近平台形式 $S_\infty + b N^{-\beta}$（$S_\infty \approx 0.972, \mathrm{RMSE}=1.3\times 10^{-3}$）最佳描述。
  3. 全文已移除所有“thermodynamic plateau/limit”表述，统一采用审稿人建议的 **“robust finite-size synchronization plateau ($N \le 503$)”**。

---

### 8. 关于严格配对初值数值收敛审计（Major Comment 8）
- **审稿人关切：** 原 Table III 中小世界 `FP32` ($0.4951$) 与 `FP64` ($0.5203$) 相差 $0.0252 \approx 3.2\sigma_{\mathrm{MC}}$，且同时改变了步长、时长与精度；要求固定完全相同的网络与初值逐项开展配对检验。
- **修订与补充结果（见 Appendix A、Table III 及更新后的 [Fig. 1(c)](file:///C:/Users/tywei/.gemini/antigravity/scratch/higher_order_small_world/figures/fig1_baseline_and_audit.pdf)）：**
  - 查明原差异源于分别以 `dtype=float32` 与 `dtype=float64` 调用 `torch.rand` 时消耗了不同长度的 Philox 随机数流（即实际上抽取了两组独立初值样本）。在 `Exp7-1` 中生成单一主初值张量 $\bm{\theta}(0)$（$B=4096$）并直接转型为 `FP64`，逐项单因子改变 $\Delta t$、$T_{\max}$ 与浮点精度后：规则环与小世界超图在 $\Delta t=0.05\to 0.01$ 及 `FP32` $\to$ `FP64` 下的**单轨迹翻转率均为 $0/4096$（`0.00%`，$S_B$ 四位小数完全一致：环 `0.4182`，小世界 `0.5142`）**；$T_{\max}=600\to 1200$ 仅翻转 $7/4096$（`0.17%`）条慢分界线轨迹。同时在正文与附录补充了 $M=8\to 16\to 48$ 网络实现集合收敛说明。

---

### 9. 关于单纯复形向下封闭性术语修正与阶间连接重叠率（Major Comment 9）
- **审稿人关切：** 独立重连后三体超边的边界不一定属于 $E_1$，违反单纯复形向下封闭性，应统一改称具有二体与三体相互作用的超图，并讨论阶间连接重叠程度的作用。
- **修订与补充结果（见 Abstract、Sec. I、Sec. II.B Eq. (3) 及 Sec. V.B）：**
  - 全文已统一术语：仅将 $p_1=p_2=0$ 基线称为规则 $2$-单纯环，将重连后结构严格称为具有二体与三体相互作用的小世界 $(1,2)$-超图（small-world hypergraphs）［引用 Bick *et al.*, *SIAM Rev.* 2023］。
  - 在 Sec. II.B 定义边界包含重叠率 $\mathcal{O}_{12}$［Eq. (3)］并给出解析式与实测值，阐明：(i) 在 $\sigma_\Delta < 1/3$ 下 WS 与 DP 拥有相等的 $\mathcal{O}_{12}$，故高 $p_1$ 坍缩由度饥饿主导；(ii) 在 $\sigma_\Delta > 1/3$（或 `DP` $p_1\to 1$）下，$\mathcal{O}_{12}$ 从 $1$ 降至 $\approx 0.05$ 解耦了局部三体与二体恢复边，是决定高阶超图多团簇化的辅助结构变量。

---

### 10. 关于相对于 Zhang *et al.* (*Sci. Adv.* 2024) 原创物理贡献的凝练（Major Comment 10）
- **修订结果（见 Abstract、Sec. I 第四至五段及 Sec. VI）：** 重写了引言核心问题定位，不再将落脚点放在验证“deeper-but-smaller”在随机网络上的延续，而是聚焦于本文独有的新物理机制：**为何本应促进全局同步的二体长程重连在高阶耦合存在下会诱发反常同步坍缩，以及局部度数亏损与 $-2\theta_i$ 自相位二次谐波如何通过微观 $\pi$-钉扎机制定量决定缺陷生成率与有限尺寸衰减率**。

---

## 二、对次要审稿意见的逐条回复（Minor Comments）

| 位置 | 审稿建议 | 修订落实情况 |
| :--- | :--- | :--- |
| **Abstract** | 精简长度并减少过多琐碎数值，突出核心物理发现 | 已精简至约 165 词（符合 *PRE* 标准），聚焦阶数非对称性、$\pi$-钉扎机制及五重定量验证 |
| **Introduction** | 用 “order-dependent asymmetry” 替代 “symmetry breaking” | 全文已统一替换为 “order-dependent asymmetry” |
| **Sec. II B** | 解释素数系统尺寸原因并验证必要性 | 已解释消除环上公度子晶格简并的原因，并补充合数尺寸 $N=84$ 对照实验（Sec. II.B），证实非素数尺寸结论完全一致 |
| **Sec. II C** | 明确所有吸引态的分类优先级及稳态判定条件 | 已在 Sec. II.C 按严格优先级 `(1) Sync -> (2) Twisted -> (3) Two-cluster -> (4) Other` 列出互斥判据与稳态条件 $\max_i|\dot{\theta}_i|<10^{-2}$ |
| **Fig. 2** | 在谱交叉区域增加局部放大/轨迹图 | 已在 Fig. 2(b) 新增经验谱交叉轨迹 $\sigma_\Delta^\times(p)$ 插图（对比 WS、DP、$1/3$ 与 $3/7$） |
| **Fig. 3** | 展示扭曲态、反相位态和多团簇态典型相位分布 | 已在 Fig. 3 下排新增 `(e)–(h)` 四类典型稳态相位剖面 $\theta_j^*$ vs. $j$ |
| **Fig. 4** | 标注实际计算网格点，避免插值虚假精度 | 已在 Fig. 4 全部四幅子图叠加 $15\times 15 = 225$ 个实测网格坐标白点标注 |
| **Fig. 6(c)** | 避免不同 $\sigma_\Delta$ 的钉扎密度与谱等高线混叠 | 已将 Fig. 6(c) 统一修正为**同一 $\sigma_\Delta=0.25$** 下的 WS 钉扎密度 $\langle f_{\mathrm{pin}}\rangle$ 与 $-\lambda_2^{\mathrm{WS}}$ 等高线 |
| **Fig. 7** | 统一相干性判据并说明频率实现抽样方式 | 已统一采用严格零缺陷判据 $S_B^{\mathrm{unison}}$（$n_\pi=0$），补充缺陷数 $\langle n_\pi\rangle(\gamma)$ 子图，并注明每点含 $M=16$ 组独立拓扑–频率联合实现 |
| **Conclusion** | 减少 “exact / complete / decisive / proving” 等过强措辞 | 已通篇排查并替换为严谨、克制的统计物理表述 |
| **Reproducibility** | 公开 GPU 积分代码、生成算法、种子与原始数据声明 | 已新增独立章节 `Data and Code Availability` 说明完整代码、确定性 `SeedSequence` 种子与 `.npz/.csv` 原始数据归档 |

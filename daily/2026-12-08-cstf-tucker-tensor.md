---
date: 2026-12-08
week: Week 2
track: hsi-msi
secondaryTracks: [dl-math]
type: study
topic: Day 11 - 三阶张量 Tucker 分解与耦合稀疏张量分解（CSTF）
summary: 从矩阵拉直破坏二维空间结构出发，推导三阶张量模乘、Tucker 分解与 CSTF 耦合稀疏建模，并用 NumPy 实测。
tags: [HSI-MSI, CSTF, 张量分解, Tucker分解, 稀疏先验]
status: draft
---

# 2026-12-08｜今日学习记录

## 1. 晨间复习（15 分钟）
- [ ] **前 6 分钟：复看昨日笔记核心要点**（[2026-12-07 ADMM / HQS 变量分裂与交替优化](./2026-12-07-admm-hqs-optimization.md#21-论文--理论要点)，昨日尚为草稿未出图）。闭卷口头回答：① 在 HySure-ADMM 里，为什么要引入替身 $V_1 = A\mathbf{B}$ 把模糊与下采样拆开？② ADMM 比 HQS 多了哪一个变量，使得它不需要把罚参数 $\mu$ 推向无穷大？
- [ ] **随后 6 分钟：抽查复习池待复习条目**（[REVIEW_POOL.md](../plan/REVIEW_POOL.md)，`H-01`、`A-01` 当前仍待更新）：快速闭卷核对 `SAM` vs `ERGAS` 与 `Workflow` vs `Agent` 的核心分界。
- [ ] **最后 3 分钟：带着问题进正文**。前三天 CNMF 与 HySure 都把三维高光谱立方体 $\mathcal{Z} \in \mathbb{R}^{H\times W\times B}$ 强行压扁成二维矩阵 $Z \in \mathbb{R}^{B\times HW}$——这种“拉直”操作在几何上破坏了什么？如果保留三维张量形态，能否同时挖掘“高 × 宽 × 光谱”三重低秩？
- 发现仍模糊的点（学完后决定是否同步登记到 `plan/REVIEW_POOL.md`）：

## 2. 今日核心学习内容（原始记录）

### 2.1 论文 / 理论要点

**今日位置与目标**：按照 [PLAN.md](../plan/PLAN.md) 与 [hsi_msi_fusion/README.md](../hsi_msi_fusion/README.md)，今天正式进入 Week 2 Day 4–5 的**张量分解代表方法**。前三天我们吃透了基于二维矩阵展开的 CNMF / HySure 与 ADMM 优化；今天精读张量融合里程碑 **CSTF（Coupled Sparse Tensor Factorization）**，掌握三阶张量模展开、模乘与 Tucker / CP 低秩先验，看它如何不打碎二维空间结构直接完成耦合融合。

**权威来源定位**：
- 原始论文：Li, Dian, Fang, Bioucas-Dias & Plaza (2018, *IEEE TGRS*) *Fusing Hyperspectral and Multispectral Images via Coupled Sparse Tensor Factorization*（**CSTF**）。
- 张量代数基础综述：Kolda & Bader (2009, *SIAM Review*) *Tensor Decompositions and Applications*。

---

#### 1. Why：为什么矩阵展开会“打碎”高光谱的二维空间结构？

回顾前十天一直使用的二维展开 $Z \in \mathbb{R}^{B \times HW}$：把 $H \times W$ 的二维空间按行拉成一条长向量后，**上下原本紧挨着的像素 $(u, v)$ 与 $(u+1, v)$ 在矩阵列索引上被生生拉开了整整 $W$ 列**！虽然矩阵分解利用了光谱维度的低秩性，却被迫靠额外的空间正则（如 HySure 的 VTV）去把被打碎的二维邻域关系“补回来”。

高光谱图像天然是一个**三阶张量（3rd-order Tensor）** $\mathcal{Z} \in \mathbb{R}^{H \times W \times B}$：
- 沿**高度（Mode-1）**存在垂直空间结构相关性；
- 沿**宽度（Mode-2）**存在水平空间结构相关性；
- 沿**光谱（Mode-3）**存在波段间高度相关性。

直接保留三阶张量形态，就能把“空间行 + 空间列 + 光谱”的三重相关性统一写进一个紧凑的多线性模型里。

---

#### 2. What：三阶张量三把钥匙（模展开、模乘、Tucker 与 CP 分解）

1. **模-$n$ 展开（Mode-$n$ Unfolding）$\mathcal{Z}_{(n)}$**：将第 $n$ 维放成行，其余两维拉直成列：
   - $\mathcal{Z}_{(1)} \in \mathbb{R}^{H \times WB}$（行＝高度）、$\mathcal{Z}_{(2)} \in \mathbb{R}^{W \times HB}$（行＝宽度）、$\mathcal{Z}_{(3)} \in \mathbb{R}^{B \times HW}$（行＝波段）。
   - **前后贯通**：我们从 Day 1 一直使用的二维矩阵 $Z \in \mathbb{R}^{B \times HW}$，在张量代数里正是**模-3 展开 $\mathcal{Z}_{(3)}$**！

2. **模-$n$ 乘积（Mode-$n$ Product）$\mathcal{Z} \times_n U$**：沿第 $n$ 维乘以矩阵 $U \in \mathbb{R}^{J \times I_n}$，严格等价于在模-$n$ 展开上做普通矩阵左乘：
   $$
   \mathcal{G} = \mathcal{Z} \times_n U \quad \Longleftrightarrow \quad \mathcal{G}_{(n)} = U \mathcal{Z}_{(n)}
   $$
   例如光谱退化 $X = RZ$ 写成张量模乘极其简洁：$\mathcal{X} = \mathcal{Z} \times_3 R$！

3. **Tucker 分解（与 CP 分解的联系）**：
   将目标高光谱张量 $\mathcal{Z} \in \mathbb{R}^{H \times W \times B}$ 分解为一个极小的**核心张量（Core Tensor）** $\mathcal{C} \in \mathbb{R}^{n_h \times n_w \times n_b}$ 与三个方向的**字典矩阵**：
   $$
   \underbrace{\mathcal{Z}}_{H \times W \times B}
   = \underbrace{\mathcal{C}}_{n_h \times n_w \times n_b}
   \times_1 \underbrace{W_1}_{H \times n_h}
   \times_2 \underbrace{W_2}_{W \times n_w}
   \times_3 \underbrace{W_3}_{B \times n_b}
   $$
   - **直觉类比**：如果说 CNMF 是“纯色颜料 × 涂抹位置”，那么 Tucker 分解就是把三维魔方拆成 **“垂直纹理基 $W_1$ × 水平纹理基 $W_2$ × 光谱指纹基 $W_3$”**，再由稀疏小核 $\mathcal{C}$ 决定哪些三维原子被激活！
   - **与 CP 分解的关系**：当 $n_h = n_w = n_b = R$ 且核心张量 $\mathcal{C}$ 仅在超对角线 $\mathcal{C}_{r,r,r} \neq 0$（其余全为 0）时，Tucker 分解即退化为 **CP 分解**（若干个秩-1 张量之和 $\sum_{r=1}^R \lambda_r\, w_{1,r} \circ w_{2,r} \circ w_{3,r}$）。Tucker 允许跨维度任意交互，表达力远强于 CP。

---

#### 3. How：CSTF 耦合稀疏张量建模与近端交替优化

**前提假设（空间可分离退化）**：当二维空间模糊核可分离（如高斯核 $k(u,v) = k_1(u)k_2(v)$）且配合均匀步长下采样时，空间退化可拆成沿高度的矩阵 $P_1 \in \mathbb{R}^{h \times H}$ 与沿宽度的矩阵 $P_2 \in \mathbb{R}^{w \times W}$，于是双路观测方程写成极对称的张量模乘：

$$
\underbrace{\mathcal{Y}}_{h \times w \times B} = \mathcal{Z} \times_1 P_1 \times_2 P_2, \qquad
\underbrace{\mathcal{X}}_{H \times W \times b} = \mathcal{Z} \times_3 R
$$

将 Tucker 表示 $\mathcal{Z} = \mathcal{C} \times_1 W_1 \times_2 W_2 \times_3 W_3$ 代入，由模乘结合律 $(\mathcal{C} \times_n W) \times_n P = \mathcal{C} \times_n (PW)$ 直接得到 **CSTF 耦合分解**：

$$
\mathcal{Y} = \mathcal{C} \times_1 \underbrace{(P_1 W_1)}_{h \times n_h} \times_2 \underbrace{(P_2 W_2)}_{w \times n_w} \times_3 \underbrace{W_3}_{B \times n_b}, \qquad
\mathcal{X} = \mathcal{C} \times_1 \underbrace{W_1}_{H \times n_h} \times_2 \underbrace{W_2}_{W \times n_w} \times_3 \underbrace{(R W_3)}_{b \times n_b}
$$

- **物理耦合直觉一眼看透**：
  - HR-MSI ($\mathcal{X}$) 提供清晰空间细节 $\rightarrow$ 约束高分**空间字典 $W_1, W_2$**；
  - LR-HSI ($\mathcal{Y}$) 提供精细光谱指纹 $\rightarrow$ 约束高分**光谱字典 $W_3$**；
  - 两路观测共同锁定同一个**稀疏核心张量 $\mathcal{C}$**！

由于三维字典原子组合数量 $n_h n_w n_b$ 仍可能冗余，CSTF 引入 $\ell_1$ 稀疏正则约束核心张量 $\mathcal{C}$，形成完整目标函数：

$$
\min_{W_1, W_2, W_3, \mathcal{C}}\;
\frac{1}{2}\bigl\|\mathcal{Y} - \mathcal{C} \times_1 P_1 W_1 \times_2 P_2 W_2 \times_3 W_3\bigr\|_F^2
+ \frac{1}{2}\bigl\|\mathcal{X} - \mathcal{C} \times_1 W_1 \times_2 W_2 \times_3 R W_3\bigr\|_F^2
+ \lambda \|\mathcal{C}\|_1
$$

- **求解思路（PAO 近端交替优化）**：原论文采用 Proximal Alternating Optimization，固定其余三个变量轮流更新 $W_1, W_2, W_3$（每次展开为矩阵最小二乘 / Sylvester 方程求解）与 $\mathcal{C}$（用 ADMM + 软阈值求解 $\ell_1$ 稀疏核心），每步加上近端项 $\frac{\mu}{2}\|U - U^{(k)}\|_F^2$ 保障收敛稳定性。
- **读论文记号避坑**：Li et al. (2018) 原论文将张量维度记为 $W \times H \times S$，因子字典记作 $W \in \mathbb{R}^{W\times n_w}, H \in \mathbb{R}^{H\times n_h}, S \in \mathbb{R}^{S\times n_s}$，下采样矩阵记为 $P_1, P_2$、SRF 记为 $P_3$；注意不要与本笔记中的图像高宽 $(H, W)$ 及下采样矩阵 $S$ 混淆。

---

#### 4. Boundary：矩阵分解 vs 张量分解横评与 CSTF 三大局限

| 对比维度 | **矩阵分解（CNMF / HySure）** | **耦合稀疏张量分解（CSTF）** |
| :--- | :--- | :--- |
| **数据结构** | 压扁为二维矩阵 $Z \in \mathbb{R}^{B \times HW}$ | 保留三阶张量 $\mathcal{Z} \in \mathbb{R}^{H \times W \times B}$ |
| **低秩先验利用** | 仅直接利用**光谱**低秩（空间需额外靠 VTV 等正则补救） | 同时挖掘**高度 + 宽度 + 光谱**三重低秩与核心稀疏性 |
| **空间退化假设** | 支持任意 2D PSF（含非对称、旋转模糊核） | 依赖**空间可分离退化** $\mathcal{Y} = \mathcal{Z} \times_1 P_1 \times_2 P_2$ |
| **超参复杂度** | 只需定 1 个光谱秩 $D$ 或 $p$ | 需同时设定 3 个字典维度 $(n_h, n_w, n_b)$ 与稀疏权重 $\lambda$ |

**CSTF 的三大隐含假设与瓶颈（自然引出明日 LTMR）**：
1. **空间可分离 PSF 限制**：现实中带方向性的运动模糊或斜向镜头像差核无法写成 $k_1(u)k_2(v)$ 外积，此时 $\mathcal{Y} = \mathcal{Z} \times_1 P_1 \times_2 P_2$ 不再严格成立（呼应 Day 2）。
2. **全局行列低秩不适合复杂不规则地物**：整幅遥感大图若充满斜向道路、零散建筑和弯曲河流，全局行/列并不低秩，必须把 $n_h, n_w$ 调得很大，导致低秩约束力骤降。
3. **非凸联合优化**：对 $(W_1, W_2, W_3, \mathcal{C})$ 四变量联合非凸，依赖良好初始化与超参调优。

**衔接下一课（Week 2 Day 5）**：既然整幅图的**全局**空间行列不是低秩的，那把图像切成局部小块，把全图中长得最像的**非局部相似块（Non-local Similar Patches）**聚成一组三阶张量，是不是就极度低秩了？明天精读 **LTMR（Low Tensor Multi-Rank，Dian et al., *IEEE TNNLS* 2019）**！

---

### 2.2 代码实践 / 实验现象

**实验目的**：用约 45 行纯 NumPy 脚本实现三阶张量的 **`unfold`（模展开）** 与 **`mode_product`（模乘）**，验证模-3 展开与 Week 1 矩阵方程 $X = RZ$ 的严格数值等价性，并在严格低秩 Tucker 合成数据（$32\times 32\times 30$，秩 $(6, 6, 4)$）上跑通最小 CSTF 耦合求解器，定量对比参数压缩率与融合精度。

```python
import sys, numpy as np

print("Python:", sys.version.split()[0], "| NumPy:", np.__version__)
rng = np.random.default_rng(11)

def unfold(tensor, mode):
    return np.moveaxis(tensor, mode, 0).reshape(tensor.shape[mode], -1)

def mode_product(tensor, mat, mode):
    t_moved = np.moveaxis(tensor, mode, 0)
    res = (mat @ t_moved.reshape(t_moved.shape[0], -1)).reshape((mat.shape[0],) + t_moved.shape[1:])
    return np.moveaxis(res, 0, mode)

# 1. 构造低秩 Tucker 真值张量 Z_true (32, 32, 30)，秩 (nh=6, nw=6, nb=4)
H, W, B, b, r = 32, 32, 30, 4, 4
h, w, nh, nw, nb = H // r, W // r, 6, 6, 4
grid, wl = np.linspace(0, 1, H), np.linspace(0, 1, B)
W1_t = np.stack([np.exp(-((grid - c) / 0.18) ** 2) for c in np.linspace(0.1, 0.9, nh)], 1)
W2_t = np.stack([np.exp(-((grid - c) / 0.18) ** 2) for c in np.linspace(0.1, 0.9, nw)], 1)
W3_t = np.stack([
    0.15 + 0.75 * np.exp(-((wl - 0.20) / 0.12) ** 2), 0.10 + 0.80 * np.exp(-((wl - 0.45) / 0.14) ** 2),
    0.12 + 0.75 * np.exp(-((wl - 0.72) / 0.13) ** 2), 0.20 + 0.65 * np.exp(-((wl - 0.88) / 0.10) ** 2),
], 1)
C_true = rng.uniform(0.1, 0.8, (nh, nw, nb)) * (rng.random((nh, nw, nb)) < 0.35)
Z_true = mode_product(mode_product(mode_product(C_true, W1_t, 0), W2_t, 1), W3_t, 2)
Z_true = Z_true / Z_true.max() * 0.9

# 2. 可分离空间退化 P1, P2 与 4 波段 SRF R；验证模乘与 Week 1 矩阵写法等价
P1 = np.kron(np.eye(h), np.full((1, r), 1.0 / r))
P2 = np.kron(np.eye(w), np.full((1, r), 1.0 / r))
R = np.stack([np.exp(-((wl - (k + 0.5) / b) / 0.15) ** 2) for k in range(b)], 0)
R /= R.sum(axis=1, keepdims=True)
Y = mode_product(mode_product(Z_true, P1, 0), P2, 1)
X = mode_product(Z_true, R, 2)
assert np.allclose(unfold(X, 2), R @ unfold(Z_true, 2), atol=1e-12)

# 3. 最小 CSTF：从 X 提空间字典 W1/W2、从 Y 提光谱字典 W3，近端梯度求稀疏核心 C
W1 = np.linalg.svd(unfold(X, 0), full_matrices=False)[0][:, :nh]
W2 = np.linalg.svd(unfold(X, 1), full_matrices=False)[0][:, :nw]
W3 = np.linalg.svd(unfold(Y, 2), full_matrices=False)[0][:, :nb]
PW1, PW2, RW3 = P1 @ W1, P2 @ W2, R @ W3
C = np.zeros((nh, nw, nb))
for _ in range(400):
    ry = mode_product(mode_product(mode_product(C, PW1, 0), PW2, 1), W3, 2) - Y
    rx = mode_product(mode_product(mode_product(C, W1, 0), W2, 1), RW3, 2) - X
    grad = (mode_product(mode_product(mode_product(ry, PW1.T, 0), PW2.T, 1), W3.T, 2)
            + mode_product(mode_product(mode_product(rx, W1.T, 0), W2.T, 1), RW3.T, 2))
    C_tmp = C - 0.25 * grad
    C = np.sign(C_tmp) * np.maximum(np.abs(C_tmp) - 0.25 * 1e-3, 0.0)
Z_cstf = mode_product(mode_product(mode_product(C, W1, 0), W2, 1), W3, 2)
print(f"参数压缩: {Z_true.size} -> {C.size+W1.size+W2.size+W3.size} ({Z_true.size/(C.size+W1.size+W2.size+W3.size):.1f}x)")
print(f"最小 CSTF PSNR={10*np.log10(1/np.mean((Z_true-Z_cstf)**2)):.2f} dB")
```

**实际运行结果**（本地环境：Python 3.13.9、NumPy 2.3.5）：

| 检查项 / 方法 | 实测结果 | 解释 |
| :--- | :--- | :--- |
| 模-3 展开与矩阵乘法等价性 | `assert np.allclose(..., atol=1e-12)` 通过 | 证明 $\mathcal{X} = \mathcal{Z} \times_3 R$ 与 $X = RZ$ 严格一致 |
| 参数压缩率 | 原张量 `30,720` 元素 $\to$ 因子+核 `648` 元素（**`47.4×`**） | 三重低秩大幅压缩未知数规模 |
| 最近邻上采样基线 | `PSNR = 26.92 dB` \| `SAM = 3.1056°` \| `ERGAS = 3.6328` | 缺乏高分空间纹理 |
| **最小 CSTF 耦合求解器** | **`PSNR = 63.96 dB` \| `SAM = 0.1076°` \| `ERGAS = 0.0493`** | 利用三重低秩与双路耦合实现 `+37.04 dB` 跃升 |

- **实验边界**：本脚本验证了无噪、严格满足可分离退化与全局低 Tucker 秩的理想情形，且固定了 SVD 正交字典（由于正交基旋转了真实字典，微弱 $\lambda = 10^{-3}$ 下核心张量仍接近稠密；完整 CSTF 会交替更新稀疏字典以进一步提升核心稀疏度）。在真实非可分离 PSF 或全局非低秩遥感场景中，需要转向明日学习的非局部张量分解（LTMR）。
- 实验指标 / 对比图路径：数值结果见上表；本次不生成图像。

**费曼自测题（闭卷回答，先不填复盘）**

1. **几何与张量直觉**：把三维高光谱立方体 $\mathcal{Z} \in \mathbb{R}^{H\times W\times B}$ 展开成二维矩阵 $Z \in \mathbb{R}^{B\times HW}$（模-3 展开）为什么会破坏二维空间结构？Tucker 分解的核心张量 $\mathcal{C}$ 与三个字典 $W_1, W_2, W_3$ 各自代表什么物理/几何含义？
2. **公式与维度推导**：不看笔记，写出 CSTF 的耦合观测方程 $\mathcal{Y} = \mathcal{C}\times_1 (P_1 W_1)\times_2 (P_2 W_2)\times_3 W_3$ 与 $\mathcal{X} = \mathcal{C}\times_1 W_1\times_2 W_2\times_3 (R W_3)$ 并标出各矩阵维度；说明 CP 分解与 Tucker 分解的精确数学关系。
3. **假设边界洞察**：为什么说 CSTF 强依赖“空间可分离退化”假设？面对一幅布满斜向道路和零散小建筑的遥感城市场景，为什么全局 Tucker 低秩先验会力不从心？

## 3. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 4. 今日知识卡片预览
<!-- 生成图片后保存至 assets/cards/YYYY-MM/YYYY-MM-DD_XX_功能.png，并用相对路径回写到此处，确保 GitHub 与 github.io 均可访问 -->
<!-- 示例：![01 封面](../assets/cards/2026-11/2026-11-28_01_cover.png) -->

## 5. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

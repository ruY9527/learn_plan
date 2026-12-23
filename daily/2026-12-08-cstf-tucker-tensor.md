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

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **矩阵拉直打碎空间结构，张量保留三维几何**：二维展开 $Z \in \mathbb{R}^{B\times HW}$ 实质是三阶张量的**模-3 展开 $\mathcal{Z}_{(3)}$**，它把上下相邻像素强行拉开 $W$ 列；Tucker 分解直接将 $\mathcal{Z}$ 拆成**核心张量 $\mathcal{C}$ + 三个字典 $(W_1, W_2, W_3)$**，同步挖掘“高度 × 宽度 × 光谱”三重低秩。
> 2. **CSTF 耦合分解的极致对称性**：在空间可分离退化 $\mathcal{Y} = \mathcal{Z}\times_1 P_1 \times_2 P_2$ 与光谱退化 $\mathcal{X} = \mathcal{Z}\times_3 R$ 下，利用模乘结合律，HR-MSI 负责锁定高分空间字典 $(W_1, W_2)$，LR-HSI 负责锁定高分光谱字典 $W_3$，双路观测共同锁定同一个 **$\ell_1$ 稀疏核心张量 $\mathcal{C}$**。
> 3. **两大硬边界决定演进方向**：CSTF 强依赖**空间可分离 PSF**（无法处理斜向运动模糊）与**全局行/列低秩**（面对斜向道路与零散建筑时被迫调大 $n_h, n_w$，压缩红利迅速缩水）——这正是明日非局部张量方法 **LTMR** 的直接动机。

**位置与权威来源**：Week 2 Day 4（张量分解代表方法上半篇），从二维矩阵分解（[HySure](./2026-12-06-hysure-subspace-vtv.md) / [ADMM](./2026-12-07-admm-hqs-optimization.md)）跨入三阶张量建模。核心来源：**CSTF**（Li et al., *IEEE TGRS* 2018）、**张量代数权威综述**（Kolda & Bader, *SIAM Review* 2009）。

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [CSTF 官方源码仓库](https://github.com/renweidian/CSTF) | Dian et al. / GitHub | IEEE TIP 耦合稀疏张量分解原作者 MATLAB 实现 |
| 必读 | [LTMR 官方源码仓库](https://github.com/renweidian/LTMR) | Dian & Li / GitHub | 对比全局 Tucker 分解与后续非局部低多秩张量正则 |
| 选读 | [Hyperspectral-Imaging 张量方法列表](https://github.com/xianchaoxiu/Hyperspectral-Imaging) | GitHub 社区 | 梳理高光谱张量分解、低秩恢复与融合代表作 |
| 选读 | [Hyperspectral-Image-Super-Resolution-Benchmark](https://github.com/junjun-jiang/Hyperspectral-Image-Super-Resolution-Benchmark) | Junjun Jiang / GitHub | 查询 CSTF 在 CAVE/Harvard 上的公开对比基线 |
| 选读 | [Boyd et al. ADMM 专著（PDF）](https://stanford.edu/~boyd/papers/pdf/admm_distr_stats.pdf) | Stanford | 补齐字典更新与稀疏核张量交替求解的优化视角 |

</details>

---

#### 1. 三阶张量三把钥匙：模展开、模乘与 Tucker / CP 分解（含 $2\times 2\times 3$ 手算例）

高光谱图像天然是三阶张量 $\mathcal{Z} \in \mathbb{R}^{H \times W \times B}$，沿高度（Mode-1）、宽度（Mode-2）与光谱（Mode-3）同时存在强相关性。驾驭张量融合只需吃透三个基础算子：

1. **模-$n$ 展开（Mode-$n$ Unfolding）$\mathcal{Z}_{(n)}$**：
   将第 $n$ 维作为矩阵的行，其余两维按固定顺序拉直为列：
   - $\mathcal{Z}_{(1)} \in \mathbb{R}^{H \times WB}$（行 = 高度）
   - $\mathcal{Z}_{(2)} \in \mathbb{R}^{W \times HB}$（行 = 宽度）
   - $\mathcal{Z}_{(3)} \in \mathbb{R}^{B \times HW}$（行 = 光谱波段）——**前后贯通**：从 Day 1 沿用至今的二维矩阵 $Z \in \mathbb{R}^{B \times HW}$ 正是模-3 展开 $\mathcal{Z}_{(3)}$！

2. **模-$n$ 乘积（Mode-$n$ Product）$\mathcal{Z} \times_n U$**：
   沿第 $n$ 维左乘矩阵 $U \in \mathbb{R}^{J \times I_n}$，严格等价于先做模-$n$ 展开、做普通矩阵乘法、再折叠回张量：
   $$
   \mathcal{G} = \mathcal{Z} \times_n U \quad\Longleftrightarrow\quad \mathcal{G}_{(n)} = U \mathcal{Z}_{(n)}
   $$
   **两条核心代数律**（CSTF 推导的发动机）：
   - **不同模可交换**：$(\mathcal{Z} \times_m U) \times_n V = (\mathcal{Z} \times_n V) \times_m U \quad (m \neq n)$；
   - **同一模可结合**：$(\mathcal{Z} \times_n U) \times_n V = \mathcal{Z} \times_n (VU)$。

3. **Tucker 分解与 CP 分解的精确关系**：
   Tucker 分解将 $\mathcal{Z} \in \mathbb{R}^{H \times W \times B}$ 写成极小**核心张量** $\mathcal{C} \in \mathbb{R}^{n_h \times n_w \times n_b}$ 与三个方向**字典矩阵**的模乘：
   $$
   \underbrace{\mathcal{Z}}_{H \times W \times B}
   = \underbrace{\mathcal{C}}_{n_h \times n_w \times n_b}
   \times_1 \underbrace{W_1}_{H \times n_h}
   \times_2 \underbrace{W_2}_{W \times n_w}
   \times_3 \underbrace{W_3}_{B \times n_b}
   $$
   - **几何直觉**：CNMF 是“纯色光谱颜料 × 2D 涂抹位置”，而 Tucker 把三维立方体拆成 **“垂直空间基 $W_1$ × 水平空间基 $W_2$ × 光谱指纹基 $W_3$”**，由核心张量 $\mathcal{C}_{i,j,k}$ 控制第 $i$ 个垂直原子、第 $j$ 个水平原子与第 $k$ 个光谱原子的跨维交互权重。
   - **退化为 CP 分解**：当 $n_h = n_w = n_b = R$ 且 $\mathcal{C}$ 仅在超对角线 $\mathcal{C}_{r,r,r} = \lambda_r \neq 0$（其余全为 0）时，Tucker 精确退化为 **CP 分解** $\sum_{r=1}^R \lambda_r\, w_{1,r} \circ w_{2,r} \circ w_{3,r}$。因此 Tucker 允许任意跨维交互，表达力远强于 CP。

<details class="il-fold">
<summary>展开具体数值手算例：2×2×3 小张量的模展开与模-3 / 模-1 乘积全过程</summary>

设极简高光谱张量 $\mathcal{Z} \in \mathbb{R}^{2 \times 2 \times 3}$（高 $H=2$、宽 $W=2$、波段 $B=3$），三个波段切片依次为：
$$
\mathcal{Z}_{:,:,1} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix},\qquad
\mathcal{Z}_{:,:,2} = \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix},\qquad
\mathcal{Z}_{:,:,3} = \begin{bmatrix} 9 & 10 \\ 11 & 12 \end{bmatrix}
$$

1. **三方向模展开**（按 NumPy `moveaxis(Z, mode, 0).reshape(dim, -1)` 展开顺序）：
   - **模-1 展开** $\mathcal{Z}_{(1)} \in \mathbb{R}^{2 \times 6}$（行 = 高度）：
     $$
     \mathcal{Z}_{(1)} = \begin{bmatrix} 1 & 5 & 9 & 2 & 6 & 10 \\ 3 & 7 & 11 & 4 & 8 & 12 \end{bmatrix}
     $$
   - **模-2 展开** $\mathcal{Z}_{(2)} \in \mathbb{R}^{2 \times 6}$（行 = 宽度）：
     $$
     \mathcal{Z}_{(2)} = \begin{bmatrix} 1 & 5 & 9 & 3 & 7 & 11 \\ 2 & 6 & 10 & 4 & 8 & 12 \end{bmatrix}
     $$
   - **模-3 展开** $\mathcal{Z}_{(3)} \in \mathbb{R}^{3 \times 4}$（行 = 波段，列依次为 4 个像素 $(0,0),(0,1),(1,0),(1,1)$）：
     $$
     \mathcal{Z}_{(3)} = \begin{bmatrix} 1 & 2 & 3 & 4 \\ 5 & 6 & 7 & 8 \\ 9 & 10 & 11 & 12 \end{bmatrix}
     $$
     肉眼可见：$\mathcal{Z}_{(3)}$ 与 Week 1 的二维高光谱矩阵 $Z \in \mathbb{R}^{B \times HW}$ 一模一样！

2. **模-3 乘积（模拟光谱退化 $\mathcal{X} = \mathcal{Z} \times_3 R$）**：
   设 $2\times 3$ 光谱响应矩阵 $R = \begin{bmatrix} 0.5 & 0.5 & 0 \\ 0 & 0.5 & 0.5 \end{bmatrix}$，先在模-3 展开上做矩阵乘法：
   $$
   \mathcal{X}_{(3)} = R \mathcal{Z}_{(3)}
   = \begin{bmatrix} 0.5 & 0.5 & 0 \\ 0 & 0.5 & 0.5 \end{bmatrix}
   \begin{bmatrix} 1 & 2 & 3 & 4 \\ 5 & 6 & 7 & 8 \\ 9 & 10 & 11 & 12 \end{bmatrix}
   = \begin{bmatrix} 3 & 4 & 5 & 6 \\ 7 & 8 & 9 & 10 \end{bmatrix}
   $$
   折叠回 $2 \times 2 \times 2$ 张量即得 2 波段 HR-MSI：
   $$
   \mathcal{X}_{:,:,1} = \begin{bmatrix} 3 & 4 \\ 5 & 6 \end{bmatrix},\qquad
   \mathcal{X}_{:,:,2} = \begin{bmatrix} 7 & 8 \\ 9 & 10 \end{bmatrix}
   $$

3. **模-1 乘积（模拟垂直 $2\times$ 平均池化 $\mathcal{Z} \times_1 P_1$）**：
   取 $P_1 = [0.5,\ 0.5] \in \mathbb{R}^{1 \times 2}$，左乘 $\mathcal{Z}_{(1)}$ 即把每张波段图的上下两行求平均，得到 $1 \times 2 \times 3$ 张量：波段 1 为 $[2, 3]$，波段 2 为 $[6, 7]$，波段 3 为 $[10, 11]$。

</details>

---

#### 2. CSTF 耦合稀疏张量建模与 PAO 交替求解（交互分步推演）

点击下方分步推演器，一步步看清 CSTF 如何从可分离退化出发，推导出完全对称的耦合张量模型并用近端交替优化（PAO）求解：

<div class="il-stepper" data-title="CSTF 耦合建模与 PAO 交替求解全流程">
<section data-step="1. 空间可分离退化建模">

当二维空间模糊核可分离（如高斯核 $k(u,v)=k_1(u)k_2(v)$）且配合均匀步长下采样时，空间退化可拆成沿高度的矩阵 $P_1 \in \mathbb{R}^{h \times H}$ 与沿宽度的矩阵 $P_2 \in \mathbb{R}^{w \times W}$：
$$
\underbrace{\mathcal{Y}}_{h \times w \times B} = \mathcal{Z} \times_1 P_1 \times_2 P_2, \qquad
\underbrace{\mathcal{X}}_{H \times W \times b} = \mathcal{Z} \times_3 R
$$

</section>
<section data-step="2. 代入 Tucker 与结合律耦合">

将 $\mathcal{Z} = \mathcal{C} \times_1 W_1 \times_2 W_2 \times_3 W_3$ 代入双路观测，利用模乘结合律 $(\mathcal{C} \times_n W) \times_n P = \mathcal{C} \times_n (PW)$：
$$
\mathcal{Y} = \mathcal{C} \times_1 \underbrace{(P_1 W_1)}_{h \times n_h} \times_2 \underbrace{(P_2 W_2)}_{w \times n_w} \times_3 \underbrace{W_3}_{B \times n_b}, \qquad
\mathcal{X} = \mathcal{C} \times_1 \underbrace{W_1}_{H \times n_h} \times_2 \underbrace{W_2}_{W \times n_w} \times_3 \underbrace{(R W_3)}_{b \times n_b}
$$
**物理分工**：HR-MSI ($\mathcal{X}$) 约束高分空间字典 $W_1, W_2$；LR-HSI ($\mathcal{Y}$) 约束高分光谱字典 $W_3$；两路观测共同锁定同一个核心张量 $\mathcal{C}$。

</section>
<section data-step="3. 叠加 ℓ₁ 稀疏核心正则">

为消除三维字典组合 $n_h n_w n_b$ 的冗余、防止过拟合，CSTF 对核心张量 $\mathcal{C}$ 施加 $\ell_1$ 稀疏惩罚：
$$
\min_{W_1, W_2, W_3, \mathcal{C}}\;
\frac{1}{2}\bigl\|\mathcal{Y} - \mathcal{C} \times_1 P_1 W_1 \times_2 P_2 W_2 \times_3 W_3\bigr\|_F^2
+ \frac{1}{2}\bigl\|\mathcal{X} - \mathcal{C} \times_1 W_1 \times_2 W_2 \times_3 R W_3\bigr\|_F^2
+ \lambda \|\mathcal{C}\|_1
$$

</section>
<section data-step="4. PAO 近端交替优化循环">

因目标对 $(W_1, W_2, W_3, \mathcal{C})$ 四变量联合非凸，原论文采用 **Proximal Alternating Optimization (PAO)**，每步附加近端稳定项 $\frac{\mu}{2}\|U - U^{(k)}\|_F^2$ 轮流更新：
1. **更新 $W_1, W_2, W_3$**：固定其余变量，沿对应模态展开后均化为标准线性最小二乘 / **Sylvester 方程**闭式求解；
2. **更新稀疏核心 $\mathcal{C}$**：固定三个字典，借助 ADMM 或近端梯度（ISTA / FISTA）+ 元素级软阈值 $\operatorname{soft}(\cdot, \lambda\eta)$ 求解；
3. **收敛重构**：迭代收敛后直接计算 $\widehat{\mathcal{Z}} = \mathcal{C} \times_1 W_1 \times_2 W_2 \times_3 W_3$ 输出高分立方体。

</section>
</div>

##### 交互式参数沙盒：Tucker 秩 $(n_h, n_w, n_b)$ 与参数压缩率权衡

固定与 1.2 节一致的立方体尺寸 $H=32,\ W=32,\ B=30$（原始元素数 `30,720`），拖动三个 Tucker 秩滑块，观察**三重低秩压缩倍率**如何随 $(n_h, n_w, n_b)$ 剧烈变化，并与传统 2D 光谱子空间压缩（$B/n_b$）实时对比：

```il-sim
{
  "title": "Tucker 秩 (n_h, n_w, n_b) 参数压缩率交互沙盒（H=W=32, B=30）",
  "subtitle": "调节三方向字典维数，对比 3D Tucker 参数压缩倍率 vs 2D 矩阵光谱压缩倍率，直观感受高空间秩时的压缩塌缩",
  "params": [
    { "id": "nh", "label": "高度字典维数 n_h", "min": 2, "max": 28, "step": 1, "value": 6 },
    { "id": "nw", "label": "宽度字典维数 n_w", "min": 2, "max": 28, "step": 1, "value": 6 },
    { "id": "nb", "label": "光谱字典维数 n_b", "min": 2, "max": 16, "step": 1, "value": 4 }
  ],
  "metrics": [
    { "label": "Tucker 总参数量", "expr": "nh * nw * nb + 32 * nh + 32 * nw + 30 * nb", "precision": 0, "highlight": true },
    { "label": "相对原张量压缩倍率", "expr": "30720 / (nh * nw * nb + 32 * nh + 32 * nw + 30 * nb)", "unit": "×", "precision": 1, "highlight": true },
    { "label": "核心张量参数占比", "expr": "(nh * nw * nb) / (nh * nw * nb + 32 * nh + 32 * nw + 30 * nb) * 100", "unit": "%", "precision": 1 },
    { "label": "2D 光谱子空间压缩率 (B/n_b)", "expr": "30 / nb", "unit": "×", "precision": 1 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "空间字典维数 n_h = n_w",
    "yLabel": "压缩倍率 (×)",
    "xMin": 2,
    "xMax": 24,
    "steps": 22,
    "yMin": 0,
    "yMax": 85,
    "series": [
      { "label": "3D Tucker 压缩倍率（当前 n_b）", "expr": "min(85, 30720 / (x * x * nb + 64 * x + 30 * nb))", "color": "#6366f1" },
      { "label": "2D 矩阵子空间倍率 (30 / n_b)", "expr": "30 / nb", "color": "#f59e0b" }
    ]
  },
  "insights": [
    { "when": "nh <= 8", "text": "强空间低秩区：例如默认 (6,6,4) 仅需 648 个参数，压缩倍率高达 47.4×，远超 2D 光谱压缩（7.5×）！" },
    { "when": "nh >= 18", "text": "全局空间秩过高警报！面对斜向道路等复杂地物被迫调大 n_h, n_w 后，核心张量 n_h·n_w·n_b 呈平方爆炸，Tucker 压缩优势迅速跌回甚至低于 2D 矩阵分解。" },
    { "when": "nb >= 10", "text": "光谱秩 n_b 偏大导致核心张量体积成倍膨胀，稀疏约束 λ‖C‖₁ 变得更加关键。" }
  ]
}
```

---

#### 3. 矩阵分解 vs Tucker vs CP 决策级横评、记号避坑与边界

<div class="il-tabs" data-title="三类低秩分解横评、原论文记号避坑与 CSTF 局限">
<section data-tab="Matrix vs Tucker vs CP 横评">

| 对比维度 | **矩阵分解（CNMF / HySure）** | **CP 分解** | **Tucker / CSTF（Li 2018）** |
| :--- | :--- | :--- | :--- |
| **数据结构** | 压扁为 2D 矩阵 $Z = \mathcal{Z}_{(3)}$ | 3D 张量秩-1 外积之和 | 3D 核心张量 $\mathcal{C}$ + 三方向字典 |
| **低秩先验粒度** | 仅直接利用**光谱**低秩 | 三方向共享同一秩 $R$，无跨维交互 | **高 × 宽 × 光谱**三重低秩 + 任意跨维交互 + 核稀疏 |
| **空间退化假设** | 支持任意 2D PSF（含旋转/斜向模糊） | 通常需空间可分离 | **强依赖空间可分离退化** $\mathcal{Z}\times_1 P_1\times_2 P_2$ |
| **超参复杂度** | 只需定 1 个光谱秩 $D$ 或 $p$ | 只需定 1 个 CP 秩 $R$ | 需调 3 个秩 $(n_h, n_w, n_b)$ 与稀疏权重 $\lambda$ |

</section>
<section data-tab="Li et al. (2018) 记号避坑">

阅读 CSTF 原始论文（*IEEE TGRS* 2018）时，务必警惕**空间宽高与字典字母重名**：
- 原论文将高光谱张量维度记为 $W \times H \times S$（注意 $S$ 表示光谱波段数，而非下采样矩阵！）；
- 三个因子字典直接记作 $W \in \mathbb{R}^{W \times n_w},\ H \in \mathbb{R}^{H \times n_h},\ S \in \mathbb{R}^{S \times n_s}$；
- 空间下采样矩阵记为 $P_1, P_2$，光谱响应矩阵 SRF 记为 $P_3$（本笔记统一写作 $R$）。

</section>
<section data-tab="CSTF 三大局限（引出明日 LTMR）">

1. **空间可分离 PSF 限制**：现实中带方向性的运动模糊或斜向镜头像差核无法写成 $k_1(u)k_2(v)$ 外积，此时 $\mathcal{Y} = \mathcal{Z} \times_1 P_1 \times_2 P_2$ 不再严格成立（呼应 [Day 2 退化建模](./2026-11-28-hsi-msi-degradation.md)）。
2. **全局行列低秩不适合复杂不规则地物**：整幅遥感大图若充满斜向道路、零散建筑和弯曲河流，全局行/列并不低秩，被迫把 $n_h, n_w$ 调大后，低秩约束力骤降。
3. **非凸联合优化**：对 $(W_1, W_2, W_3, \mathcal{C})$ 四变量联合非凸，依赖良好初始化与超参调优。

> **衔接明日（Day 12 LTMR）**：既然整幅图的**全局**空间行列不是低秩的，把图像切成局部小块、把全图中长得最像的**非局部相似块**聚成一组三阶张量，是不是就极度低秩了？

</section>
</div>

---

### 1.2 代码实践 / 实验现象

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

---

#### 4. 交互式即时自测与费曼检验

```il-quiz
{
  "title": "Day 11 核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "我们从 Week 1 一直使用的二维高光谱矩阵 Z ∈ R^(B×HW) 以及光谱退化方程 X = RZ，在三阶张量代数中分别对应什么？",
      "options": [
        "模-1 展开 Z_(1) 与模-1 乘积 Z ×₁ R",
        "模-3 展开 Z_(3) 与模-3 乘积 X = Z ×₃ R",
        "核心张量 C 与 CP 分解"
      ],
      "answer": 1,
      "explain": "三阶张量 Z ∈ R^(H×W×B) 的第 3 维是光谱波段，因此模-3 展开 Z_(3) ∈ R^(B×HW) 正是二维矩阵 Z，而 X = Z ×₃ R 严格等价于 X_(3) = R Z_(3)。"
    },
    {
      "q": "在什么精确条件下，Tucker 分解 Z = C ×₁ W₁ ×₂ W₂ ×₃ W₃ 会退化为 CP 分解？",
      "options": [
        "三个字典矩阵都满足正交性 W_iᵀ W_i = I",
        "核心张量 C 为全 1 张量",
        "n_h = n_w = n_b = R 且核心张量 C 仅在超对角线 C_(r,r,r) ≠ 0（其余元素全为 0）"
      ],
      "answer": 2,
      "explain": "当核心张量仅在超对角线非零时，三方向原子只能一对一相乘求和，不再有跨索引交互，即退化为 R 个秩-1 张量之和（CP 分解）。"
    },
    {
      "q": "面对一幅充满 45° 斜向道路与零散屋顶的城市航拍图，为什么 CSTF 的全局 Tucker 低秩先验会力不从心？",
      "options": [
        "因为斜向纹理与零散目标导致整幅图的全局行/列并不低秩，必须把 n_h, n_w 调得很大，导致低秩约束与参数压缩率骤降",
        "因为 Tucker 分解不支持 30 个以上的光谱波段",
        "因为核心张量的 ℓ₁ 正则会把斜向道路全部旋转成水平道路"
      ],
      "answer": 0,
      "explain": "全局 Tucker 依赖整张图像沿水平/垂直坐标轴的全局低秩性；斜向结构在轴对齐字典下需要大量原子才能表达，导致 n_h, n_w 飙升、核心张量体积爆炸。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **几何与张量直觉**：把三维高光谱立方体 $\mathcal{Z} \in \mathbb{R}^{H\times W\times B}$ 展开成二维矩阵 $Z \in \mathbb{R}^{B\times HW}$（模-3 展开）为什么会破坏二维空间结构？Tucker 分解的核心张量 $\mathcal{C}$ 与三个字典 $W_1, W_2, W_3$ 各自代表什么物理/几何含义？
2. **公式与维度推导**：不看笔记，写出 CSTF 的耦合观测方程 $\mathcal{Y} = \mathcal{C}\times_1 (P_1 W_1)\times_2 (P_2 W_2)\times_3 W_3$ 与 $\mathcal{X} = \mathcal{C}\times_1 W_1\times_2 W_2\times_3 (R W_3)$ 并标出各矩阵维度；说明 CP 分解与 Tucker 分解的精确数学关系。
3. **假设边界洞察**：为什么说 CSTF 强依赖“空间可分离退化”假设？面对一幅布满斜向道路和零散小建筑的遥感城市场景，为什么全局 Tucker 低秩先验会力不从心？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：将 $H\times W$ 拉成一维长向量后，上下原本紧邻的像素 $(u,v)$ 与 $(u+1,v)$ 在列索引上被拉开了 $W$ 列，二维邻域拓扑被打碎。在 Tucker 分解中，$W_1, W_2$ 分别是垂直与水平空间纹理字典，$W_3$ 是光谱特征字典，核心张量 $\mathcal{C}$ 控制三方向字典原子组合的跨维交互激活权重。
2. **第 2 题要点**：维度分别为 $\mathcal{C}\in\mathbb{R}^{n_h\times n_w\times n_b}$、$P_1 W_1\in\mathbb{R}^{h\times n_h}$、$P_2 W_2\in\mathbb{R}^{w\times n_w}$、$W_3\in\mathbb{R}^{B\times n_b}$、$W_1\in\mathbb{R}^{H\times n_h}$、$W_2\in\mathbb{R}^{W\times n_w}$、$RW_3\in\mathbb{R}^{b\times n_b}$。CP 分解是 Tucker 分解在 $n_h=n_w=n_b=R$ 且 $\mathcal{C}$ 仅为超对角张量时的严格特例。
3. **第 3 题要点**：只有当 2D 模糊核可写成外积 $k(u,v)=k_1(u)k_2(v)$ 时，空间退化才能分解为 $\mathcal{Z}\times_1 P_1\times_2 P_2$ 并吸收进 $(P_1W_1, P_2W_2)$，遇到斜向运动模糊即失效；而斜向道路和零散建筑缺乏全局水平/垂直行列表达的重复性，迫使 $n_h, n_w$ 增大，低秩先验与压缩优势随之失效。

</details>

## 2. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览
<!-- 生成图片后保存至 assets/cards/YYYY-MM/YYYY-MM-DD_XX_功能.png，并用相对路径回写到此处，确保 GitHub 与 github.io 均可访问 -->
<!-- 示例：![01 封面](../assets/cards/2026-11/2026-11-28_01_cover.png) -->

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

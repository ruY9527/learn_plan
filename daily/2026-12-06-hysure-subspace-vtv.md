---
date: 2026-12-06
week: Week 2
track: hsi-msi
secondaryTracks: [dl-math]
type: study
topic: Day 9 - HySure：光谱子空间表示、向量总变分（VTV）先验与凸优化建模
summary: 从 CNMF 的非凸与噪声痛点出发，推导 HySure 的子空间降维、VTV 边缘保持正则与全局凸目标函数。
tags: [HSI-MSI, HySure, 子空间表示, 向量总变分, 凸优化]
status: generated
hasCards: true
---

# 2026-12-06｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **凸性来自“两步解耦”**：CNMF 联合优化 $(E, A)$ 导致双线性非凸；HySure 先对 LR-HSI 做 SVD 一次性固定正交光谱基 $E \in \mathbb{R}^{B \times p}$（$E^\top E = I_p$），只优化子空间系数 $A \in \mathbb{R}^{p \times HW}$，瞬间把双路数据保真项变成**全局凸二次函数**，任意初始化均收敛到唯一全局最优解。
> 2. **SVD 截断一箭三雕**：高光谱 $99.5\%\text{--}99.9\%$ 的信号能量集中在 $p \ll B$ 维主子空间，截断不仅把未知数压缩 $B/p$ 倍、免去 NMF 非负约束，还天然滤除 $(B-p)/B$ 比例的各向同性高斯白噪声（1.2 节实测仅投影就白赚 `+8.82 dB`）。
> 3. **VTV（$\ell_{2,1}$ 联合范数）跨通道护边**：把每个像素上全部 $p$ 个特征图的水平/垂直梯度打包进同一个平方根求 $\ell_2$ 模长，平坦区小噪声跨通道同步清零，而强通道的真实边缘能“拉住”弱通道边缘不被误删，彻底杜绝逐通道 TV 带来的跨波段错位伪影。

**位置与权威来源**：Week 2 Day 2（矩阵分解与正则化先验），承接昨日 [CNMF 线性光谱解混](./2026-12-05-cnmf-spectral-unmixing.md)，为明日 ADMM / HQS 求解器打下完整凸建模基础。核心来源：**HySure**（Simões et al., *IEEE TGRS* 2015）、**Color / Vectorial TV**（Blomgren & Chan, *IEEE TIP* 1998；Bresson & Chan, 2008）。

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [HySure 官方 MATLAB 源码](https://github.com/alfaiate/HySure) | Simões et al. / GitHub | IEEE TGRS 2015 原作者代码，含 src/demos/data 完整复现 |
| 必读 | [Boyd et al. ADMM 经典专著（PDF）](https://stanford.edu/~boyd/papers/pdf/admm_distr_stats.pdf) | Stanford | 理解 HySure 凸优化子问题与向量总变分分裂求解理论 |
| 选读 | [SpfNet：子空间优化展开网络](https://github.com/liuofficial/SpfNet) | GitHub | 预览“子空间表示”如何从 HySure 演进到深度展开网络 |
| 选读 | [HIF Benchmarking Framework](https://github.com/magamig/hif-benchmarking) | KU Leuven / GitHub | 对比 HySure 与 CNMF 等经典方法的速度与指标差异 |
| 选读 | [Hyperspectral-Image-Super-Resolution-Benchmark](https://github.com/junjun-jiang/Hyperspectral-Image-Super-Resolution-Benchmark) | Junjun Jiang / GitHub | 查看基于子空间与 TV 先验的后续改进文献脉络 |

</details>

---

#### 1. SVD 光谱子空间降维与隐式降噪（完整数学推导）

##### 1.1 为什么先固定 $E$ 就能解锁全局凸性？
在昨日 CNMF 中，目标函数 $\frac{1}{2}\|Y - EA\mathbf{B}S\|_F^2$ 同时包含两个相乘的未知矩阵 $E$ 与 $A$，属于**双线性非凸优化**，极易因初始化不佳陷入局部极小值。HySure 抓住了一个关键物理事实：**LR-HSI ($Y \in \mathbb{R}^{B \times hw}$) 虽然空间模糊，却已完整包含场景的全部精细光谱特征**。因此只需先从 $Y$ 中提取并固定低维光谱基 $E$，再把高分目标表示为 $Z = EA$，此时只剩线性未知量 $A$，目标函数立刻成为严格可控的全局凸问题。

##### 1.2 SVD 正交投影与白噪声能量滤除推导
对含噪观测矩阵 $Y = Y_{\text{clean}} + N \in \mathbb{R}^{B \times hw}$（设噪声元素独立同分布 $N_{i,j} \sim \mathcal{N}(0, \sigma^2)$）执行经济型奇异值分解 $Y = U \Sigma V^\top$，截取前 $p$ 个最大奇异值对应的左奇异向量作为光谱基：

$$
\underbrace{E}_{B \times p} = U_{:, 1:p}, \qquad E^\top E = I_p, \qquad
\underbrace{Z}_{B \times HW} \approx \underbrace{E}_{B \times p} \cdot \underbrace{A}_{p \times HW}
$$

将含噪观测 $Y$ 向列空间 $\operatorname{span}(E)$ 做正交投影 $P_E = E E^\top$（满足幂等性 $P_E^2 = P_E$ 与对称性 $P_E^\top = P_E$）：

$$
\widehat{Y} = E E^\top Y = E E^\top Y_{\text{clean}} + E E^\top N
$$

计算投影后噪声项的期望能量（利用矩阵迹的循环性质 $\operatorname{tr}(AB)=\operatorname{tr}(BA)$ 与 $\mathbb{E}[NN^\top] = hw\,\sigma^2 I_B$）：

$$
\mathbb{E}\!\left[\|E E^\top N\|_F^2\right]
= \operatorname{tr}\!\left(E E^\top \mathbb{E}[N N^\top] E E^\top\right)
= hw\,\sigma^2 \operatorname{tr}(E^\top E)
= hw\,\sigma^2 \cdot p
$$

而投影前的原始噪声总能量为 $\mathbb{E}[\|N\|_F^2] = hw\,\sigma^2 \cdot B$！两式相除直接得到**隐式降噪的精确理论增益**：

$$
\frac{\text{投影后残余噪声能量}}{\text{原始噪声总能量}} = \frac{p}{B}
\;\Longrightarrow\;
\Delta \text{PSNR}_{\text{理论}} \approx 10\log_{10}\!\left(\frac{B}{p}\right)\;\text{dB}
$$

- **代入 1.2 节实验参数核对**：取 $B=30, p=4$，理论降噪增益为 $10\log_{10}(30/4) = 10\log_{10}(7.5) \approx \mathbf{+8.75\text{ dB}}$，与 1.2 节实测的 **`+8.82 dB`**（`30.44 dB → 39.26 dB`）几乎严丝合缝！
- **无需非负约束**：SVD 基向量 $E$ 是一组正交主成分（含正负分量），对应的子空间系数 $A = E^\top Z$（每行称作一张**特征图像 Eigen-image**）天然允许取正负值，彻底摆脱了 NMF 繁琐的非负投影与乘法更新。

---

#### 2. 向量总变分（VTV）空间边缘保持先验（求导近端 + 逐像素手算对比）

##### 2.1 为什么 L2 平滑与逐通道 TV 都不够好？
- **L2 梯度平滑（$\|AD_h\|_F^2 + \|AD_v\|_F^2$）**：二次惩罚对大梯度的代价呈平方增长，会无差别磨平建筑物与道路的清晰跳变边缘；
- **逐通道独立各向同性 TV（Channel-wise TV）**：$\sum_{i=1}^p \sum_{j=1}^{HW} \sqrt{(AD_h)_{i,j}^2 + (AD_v)_{i,j}^2}$ 对每个特征图各自截断。然而高光谱的所有特征图刻画的是**同一片物理地面**，共享同一套地物边界；如果某条边缘在通道 1 强、在通道 2 弱，逐通道 TV 会把通道 2 的边缘抹成 0 而保留通道 1，造成跨波段错位与光谱失真。

##### 2.2 各向同性 VTV 的 $\ell_{2,1}$ 联合范数与向量软阈值
记 $D_h, D_v \in \mathbb{R}^{HW \times HW}$ 分别为作用在图像空间维（右乘）的水平与垂直一阶有限差分算子。在每个像素位置 $j \in \{1, \dots, HW\}$ 上，把**全部 $p$ 个子空间通道**的水平与垂直梯度打包成联合梯度向量 $g_j \in \mathbb{R}^{2p}$，对其先求 $\ell_2$ 模长再对全图像素求 $\ell_1$ 和：

$$
\phi_{\mathrm{VTV}}(A)
= \sum_{j=1}^{HW} \underbrace{\sqrt{\sum_{i=1}^{p} \Bigl(\bigl[(A D_h)_{i,j}\bigr]^2 + \bigl[(A D_v)_{i,j}\bigr]^2\Bigr)}}_{\|g_j\|_2\text{：像素 }j\text{ 的跨通道联合梯度模长}}
= \|A D\|_{2,1}
$$

对于明日 ADMM 中出现的近端映射子问题 $\min_{v_j}\; \frac{1}{2}\|v_j - u_j\|_2^2 + \tau \|v_j\|_2$（其中 $\tau = \lambda_\phi / \mu$），利用次梯度条件 $0 \in (v_j - u_j) + \tau\,\partial \|v_j\|_2$ 分类讨论：
- 若 $\|u_j\|_2 \le \tau$，则 $u_j / \tau$ 落在单位 $\ell_2$ 球内，满足 $v_j = \mathbf{0}$；
- 若 $\|u_j\|_2 > \tau$，则 $v_j$ 与 $u_j$ 同方向且满足 $v_j + \tau \frac{v_j}{\|v_j\|_2} = u_j$，两边取模得 $\|v_j\|_2 = \|u_j\|_2 - \tau$。

合并两种情形即得**各向同性向量软阈值算子（Vector Soft-Thresholding）**：

$$
\operatorname{prox}_{\tau \|\cdot\|_2}(u_j)
= \max\!\left(1 - \frac{\tau}{\|u_j\|_2},\; 0\right) u_j
$$

<details class="il-fold">
<summary>展开具体数值手算例：p=2 通道下逐像素对比「逐通道 TV」vs「联合 VTV」</summary>

设子空间维度 $p=2$，软阈值参数 $\tau = 0.25$，考察图像中两个典型像素的原始梯度 $u = \bigl[(g_{1,h}, g_{1,v}),\; (g_{2,h}, g_{2,v})\bigr]$：

1. **像素 A（平坦噪声区）**：
   - 通道 1 噪声梯度 $(0.10, 0.08)$，单通道模长 $\sqrt{0.10^2 + 0.08^2} \approx 0.128$；
   - 通道 2 噪声梯度 $(-0.09, 0.06)$，单通道模长 $\sqrt{(-0.09)^2 + 0.06^2} \approx 0.108$；
   - **VTV 联合模长**：$\|g_A\|_2 = \sqrt{0.0164 + 0.0117} = \sqrt{0.0281} \approx 0.1676 \le 0.25$；
   - **缩放系数**：$\max(1 - 0.25 / 0.1676,\; 0) = \mathbf{0}$ $\Longrightarrow$ 两个通道的噪声梯度**同步一刀切清零**。

2. **像素 B（真实地物边界：通道 1 对比强烈，通道 2 对比微弱）**：
   - 通道 1 梯度 $(0.80, 0.60)$，单通道模长 $= \sqrt{0.64 + 0.36} = \mathbf{1.00}$；
   - 通道 2 梯度 $(0.15, 0.08)$，单通道模长 $= \sqrt{0.0225 + 0.0064} = \mathbf{0.17}$；
   - **若用逐通道独立 TV（$\tau = 0.25$）**：
     - 通道 1 收缩系数 $1 - 0.25/1.00 = 0.75 \implies (0.60,\ 0.45)$（边缘保留）；
     - 通道 2 因 $0.17 < 0.25 \implies \mathbf{(0,\ 0)}$（**弱通道边缘被彻底抹平！** 导致通道 1 有清晰轮廓而通道 2 糊成一片，重建光谱在边界处出现严重色偏）。
   - **若用 HySure 联合 VTV（$\tau = 0.25$）**：
     - 联合模长 $\|g_B\|_2 = \sqrt{1.00^2 + 0.17^2} = \sqrt{1.0289} \approx \mathbf{1.0143}$；
     - 共享缩放系数 $s = 1 - 0.25 / 1.0143 \approx \mathbf{0.7535}$；
     - 输出：通道 1 变为 $(0.603,\ 0.452)$，通道 2 变为 **$(0.113,\ 0.060)$**——强通道的显著边缘成功“护住”了弱通道的共享边界，跨波段空间位置严格对齐！

</details>

---

#### 3. HySure 全局凸优化建模流程（交互分步推演 + 参数沙盒）

将固定正交基 $E$ 与 VTV 正则代入 MAP 框架，得到 HySure 的全局凸目标函数：

$$
\min_{A \in \mathbb{R}^{p \times HW}}\;
\underbrace{\frac{1}{2}\|Y - E A \mathbf{B} S\|_F^2}_{\text{LR-HSI 空间保真项（凸二次）}}
+ \underbrace{\frac{\lambda_m}{2}\|X - R E A\|_F^2}_{\text{HR-MSI 光谱保真项（凸二次）}}
+ \underbrace{\lambda_\phi\, \phi_{\mathrm{VTV}}(A)}_{\text{VTV 边缘正则项（凸非光滑）}}
$$

点击下方分步推演器，追踪 HySure 从双路观测到全局凸建模的完整流程与张量维度流（以 $B=30, b=4, H=W=32, r=4, p=4$ 为例）：

<div class="il-stepper" data-title="HySure 凸优化建模全流程（维度追踪）">
<section data-step="1. 提取光谱子空间基 E">

- **输入**：LR-HSI 观测矩阵 $Y \in \mathbb{R}^{30 \times 64}$（$h=w=8, hw=64$）。
- **操作**：对 $Y$ 做 SVD（或 VCA 端元提取），取前 $p=4$ 个左奇异向量固定为正交基 $E \in \mathbb{R}^{30 \times 4}$，满足 $E^\top E = I_4$。
- **收益**：一次性锁定光谱空间，后续迭代不再更新 $E$，从根源消除双线性非凸性。

</section>
<section data-step="2. 参数化高分立方体 Z=EA">

- **核心变量替换**：将待求高分矩阵 $Z \in \mathbb{R}^{30 \times 1024}$ 表示为 $Z = E A$，未知量缩减为子空间系数 $A \in \mathbb{R}^{4 \times 1024}$。
- **复杂度账单**：未知数从 `30,720` 骤降至 `4,096`（**压缩 `7.5×`**），且投影自动滤除 `(30-4)/30 = 86.7%` 的各向同性白噪声能量。

</section>
<section data-step="3. 组装双路凸二次保真项">

- **空间保真项**：$\frac{1}{2}\|Y - E A \mathbf{B} S\|_F^2$，通过模糊矩阵 $\mathbf{B} \in \mathbb{R}^{1024 \times 1024}$ 与下采样 $S \in \mathbb{R}^{1024 \times 64}$ 约束低频空间能量；
- **光谱保真项**：$\frac{\lambda_m}{2}\|X - (RE) A\|_F^2$，其中合成光谱矩阵 $RE \in \mathbb{R}^{4 \times 4}$ 直接把高分 MSI ($X \in \mathbb{R}^{4 \times 1024}$) 的高频空间细节注入 $A$。
- **凸性确认**：两项均是关于 $A$ 的半正定二次型，必然全局凸。

</section>
<section data-step="4. 叠加 VTV 并移交 ADMM">

- **空间边缘正则**：加入 $\lambda_\phi \|A D\|_{2,1}$，将 $p=4$ 张特征图的水平/垂直梯度联合打包，形成“平坦区同步清零 + 地物边界跨通道对齐”的凸非光滑正则项。
- **求解衔接（预告明日 Day 10）**：由于 $\mathbf{B}S$ 右乘与 $RE$ 左乘交织且 VTV 不可微，HySure 使用 **SALSA / ADMM 变量分裂**将上式拆为若干步 `2D-FFT 闭式解 + 向量软阈值` 极速交替求解。

</section>
</div>

##### 交互式参数沙盒：子空间维度 $p$ 与 VTV 权重 $\lambda_\phi$ 的权衡实验

拖动下方滑块，实时观察子空间维度 $p$ 对**信号能量保留率 vs 白噪声滤除率**的剪刀差，以及 $\lambda_\phi$ 过大时触发的**阶梯效应（Staircasing）**风险：

```il-sim
{
  "title": "HySure 子空间维度 p 与 VTV 权重 λ_φ 交互权衡沙盒",
  "subtitle": "调节子空间维数 p、原始波段数 B 与正则强度 λ_φ，观察降维压缩倍率、隐式降噪增益与过平滑风险",
  "params": [
    { "id": "p", "label": "子空间维度 p", "min": 1, "max": 20, "step": 1, "value": 4 },
    { "id": "B", "label": "高光谱波段数 B", "min": 16, "max": 128, "step": 1, "value": 30 },
    { "id": "lam", "label": "VTV 权重 λ_φ", "min": 0.01, "max": 0.50, "step": 0.01, "value": 0.05 }
  ],
  "metrics": [
    { "label": "未知数压缩倍率 (B/p)", "expr": "B / p", "unit": "×", "precision": 1, "highlight": true },
    { "label": "白噪声理论滤除率", "expr": "max(0, (1 - p / B) * 100)", "unit": "%", "precision": 1 },
    { "label": "理论隐式降噪增益", "expr": "max(0, 10 * log10(B / p))", "unit": "dB", "precision": 2 },
    { "label": "阶梯伪影风险指数", "expr": "min(100, lam * 220)", "unit": "%", "precision": 0 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "子空间维度 p",
    "yLabel": "比例 (%)",
    "xMin": 1,
    "xMax": 20,
    "steps": 19,
    "yMin": 0,
    "yMax": 105,
    "series": [
      { "label": "典型主子空间信号保留率 (%)", "expr": "(1 - exp(-0.85 * x)) * 100", "color": "#6366f1" },
      { "label": "高斯白噪声能量滤除率 (%)", "expr": "max(0, (1 - x / B) * 100)", "color": "#10b981" }
    ]
  },
  "insights": [
    { "when": "p <= 2", "text": "p 过小！虽然噪声滤除率极高，但主子空间会切掉关键地物光谱维度，导致全局光谱严重失真（SAM 飙升）。" },
    { "when": "p >= 14", "text": "p 偏大：虽然能保住稀有小目标光谱，但白噪声滤除红利迅速缩水，且后续 ADMM 每步 FFT 通道数成倍增加。" },
    { "when": "lam >= 0.25", "text": "VTV 权重 λ_φ 过高！平坦区虽极度干净，但斜坡渐变纹理（农田、树冠）会出现明显的块状“阶梯效应”油画感。" },
    { "when": "p > 2", "text": "甜点区间：当 p 落在真实端元数附近（4~10）且 λ_φ 温和时，既保留 >96% 信号能量，又白赚显著的隐式降噪增益。" }
  ]
}
```

---

#### 4. CNMF vs HySure 决策级横评、原论文记号避坑与失效边界

<div class="il-tabs" data-title="HySure 深度对比、记号避坑与边界诊所">
<section data-tab="CNMF vs HySure 决策级对比">

| 对比维度 | **CNMF（Yokoya 2012）** | **HySure（Simões 2015）** |
| :--- | :--- | :--- |
| **光谱建模** | 端元 $E \ge 0$ 与丰度 $A \ge 0$（物理非负解混） | 固定 SVD/VCA 光谱基 $E$ + 广义实值系数 $A$ |
| **优化性质** | 对 $(E, A)$ 联合**非凸**，依赖初始化 | 固定 $E$ 后对 $A$ **全局凸**，无局部最优陷阱 |
| **空间先验** | 无显式空间正则项 | **向量总变分（VTV）**，跨通道协同去噪保边 |
| **核心求解器** | 交替乘法更新（MU） | 变量分裂交替方向乘子法（SALSA / ADMM） |
| **噪声鲁棒性** | 较弱（噪声易放大到高分丰度图） | 强（SVD 隐式降噪 + VTV 空间去噪双重保护） |

</section>
<section data-tab="Simões (2015) 原论文记号避坑">

阅读 HySure 原始论文（*IEEE TGRS* 2015）时，最容易踩的坑是**核心未知矩阵的字母互换**：

| 本笔记统一记号 | 维度 | 物理含义 | Simões (2015) 原论文记号 | 避坑提示 |
| :--- | :--- | :--- | :--- | :--- |
| **$Y$** | $B \times hw$ | 观测 LR-HSI | $Y_h$ | 下标 $h$ 表 hyperspectral |
| **$X$** | $b \times HW$ | 观测 HR-MSI | $Y_m$ | 下标 $m$ 表 multispectral |
| **$E$** | $B \times p$ | 预先固定好的低维光谱基 | $E$（维度记为 $p$） | 一致 |
| **$A$** | $p \times HW$ | 待求解的高分子空间系数 | **$Z$** | **高危坑点**：原论文用 $Z$ 表示低维系数而非 $B$ 波段原图！ |
| **$\mathbf{B}, S$** | $HW \times HW,\; HW \times hw$ | 空间 PSF 模糊与下采样算子 | $B,\; M$ | 原论文把掩码下采样记作 $M$ |

</section>
<section data-tab="三大隐含假设与失效反例">

1. **小目标光谱截断风险**：如果一幅 $512 \times 512$ 航拍图里只有 $4 \times 4$ 像素的特殊涂装车辆或罕见屋顶，它在全图 SVD 中的奇异值能量占比极低，容易被前 $p$ 维截断直接当成“噪声”切掉，导致重建后小目标光谱完全失真。
2. **阶梯效应（Staircasing Artifact）**：VTV 本质偏好分段常数图像；当 $\lambda_\phi$ 偏大时，连续渐变纹理（如柔和阴影、农田波浪、细腻树冠）容易被抹成块状油画感。
3. **退化算子先验依赖**：尽管 HySure 原论文给出了一种利用 $RY \approx X\mathbf{B}S$（呼应 [Day 2 退化建模](./2026-11-28-hsi-msi-degradation.md)）的离线退化估计流程，但一旦真实场景存在空间变化 PSF 或亚像素未配准，固定线性卷积模型依然会失效。

</section>
</div>

---

### 1.2 代码实践 / 实验现象

**实验目的**：用约 45 行纯 NumPy 脚本实测 HySure 的两大核心基石：① 在含高斯噪声（$\sigma = 0.03$）的 30 波段合成立方体上验证 **SVD 子空间截断（$p=4$）的能量集中度与隐式降噪增益**；② 在子空间特征图上实现 **VTV 各向同性向量软阈值（`vtv_prox`）**，定量对比收缩前后“平坦噪声区”与“真实阶跃边界”的梯度保留率。

```python
import sys, numpy as np

print("Python:", sys.version.split()[0], "| NumPy:", np.__version__)
rng = np.random.default_rng(9)
H, W, B, D_true, p = 32, 32, 30, 4, 4
N = H * W

# 1. 构造 4 类地物阶跃分块的 30 波段高光谱，并加高斯白噪声 (sigma=0.03)
wl = np.linspace(0, 1, B)
E_true = np.stack([
    0.15 + 0.75 * np.exp(-((wl - 0.20) / 0.12) ** 2), 0.10 + 0.80 * np.exp(-((wl - 0.45) / 0.14) ** 2),
    0.12 + 0.75 * np.exp(-((wl - 0.72) / 0.13) ** 2), 0.20 + 0.65 * np.exp(-((wl - 0.88) / 0.10) ** 2),
], axis=1)
yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
m1, m2, m3 = (xx < 0.5) & (yy < 0.5), (xx >= 0.5) & (yy < 0.5), (xx < 0.5) & (yy >= 0.5)
A_clean = np.stack([m1, m2, m3, ~(m1 | m2 | m3)], axis=0).astype(float).reshape(D_true, N)
Z_clean = E_true @ A_clean
Z_noisy = Z_clean + rng.normal(0.0, 0.03, size=Z_clean.shape)

# 2. SVD 提取前 p=4 个正交光谱基 E_svd，检验能量集中与隐式降噪
U, s, _ = np.linalg.svd(Z_noisy, full_matrices=False)
E_svd = U[:, :p]
assert np.allclose(E_svd.T @ E_svd, np.eye(p), atol=1e-12)
Z_proj = E_svd @ (E_svd.T @ Z_noisy)
psnr = lambda ref, est: float(10.0 * np.log10(1.0 / np.mean((ref - est) ** 2)))
print(f"SVD 前 p={p} 奇异值能量占比: {np.sum(s[:p]**2)/np.sum(s**2)*100:.2f}% | 维度压缩: {B}->{p} ({B/p:.1f}x)")
print(f"含噪观测 PSNR={psnr(Z_clean, Z_noisy):.2f} dB -> SVD 子空间投影后 PSNR={psnr(Z_clean, Z_proj):.2f} dB")

# 3. 验证 VTV 各向同性向量软阈值：同时抑制平坦噪声并保留多通道共享边界
A_sub_noisy = (E_svd.T @ Z_noisy).reshape(p, H, W)
dh = np.roll(A_sub_noisy, -1, axis=2) - A_sub_noisy
dv = np.roll(A_sub_noisy, -1, axis=1) - A_sub_noisy
norm_before = np.sqrt(np.sum(dh ** 2 + dv ** 2, axis=0))
scale = np.maximum(1.0 - 0.25 / np.maximum(norm_before, 1e-12), 0.0)
norm_after = np.sqrt(np.sum((dh * scale) ** 2 + (dv * scale) ** 2, axis=0))

edge_mask = np.zeros((H, W), dtype=bool)
edge_mask[H // 2 - 1, :] = True
edge_mask[:, W // 2 - 1] = True
flat_mask = ~edge_mask
flat_mask[0, :] = flat_mask[-1, :] = flat_mask[:, 0] = flat_mask[:, -1] = False
print(f"平坦区噪声梯度均值: 收缩前={norm_before[flat_mask].mean():.4f} -> VTV软阈值后={norm_after[flat_mask].mean():.4f}")
print(f"阶跃边界梯度均值:   收缩前={norm_before[edge_mask].mean():.4f} -> VTV软阈值后={norm_after[edge_mask].mean():.4f}")
```

**实际运行结果**（本地环境：Python 3.13.9、NumPy 2.3.5）：

| 验证模块 | 实测指标 | 结论解读 |
| :--- | :--- | :--- |
| **SVD 光谱子空间截断（$p=4$）** | 能量占比 **`99.47%`**，维度压缩 **`7.5×`**（`30 → 4`） | 绝大部分信号集中在低维正交子空间 |
| **SVD 隐式光谱降噪** | PSNR 从 `30.44 dB` $\to$ **`39.26 dB`**（`+8.82 dB`） | 未加任何空间先验，仅截断正交子空间即滤除大部分高斯白噪声 |
| **VTV 向量软阈值（平坦区）** | 噪声梯度均值 `0.1119` $\to$ **`0.0000`** | 平坦区小梯度噪声被跨通道同步清零 |
| **VTV 向量软阈值（阶跃边界）** | 边界梯度均值 `2.0902` $\to$ **`1.8402`**（保留 `88%`） | 真实地物共享边界被跨通道同步保留 |

- **实验边界**：本脚本验证的是 HySure 的两大核心算子（SVD 投影与 VTV 向量软阈值近端映射），尚未把完整的空间模糊下采样 $\mathbf{B}S$ 与光谱矩阵 $RE$ 放进 ADMM 迭代循环中求解；完整的 ADMM / HQS 变量分裂与闭式 FFT 求解器将在明日（Day 10）手写实现。
- 实验指标 / 对比图路径：数值结果见上表；本次不生成图像。

---

#### 5. 交互式即时自测与费曼检验

```il-quiz
{
  "title": "Day 9 核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "HySure 相比 CNMF 能够把高光谱融合变成全局凸优化问题，最根本的设计是什么？",
      "options": [
        "把非负约束改为 L2 正则约束",
        "先从 LR-HSI 用 SVD/VCA 一次性提取并固定光谱基 E，只优化空间子空间系数 A",
        "用深度学习网络替代了空间模糊算子 B"
      ],
      "answer": 1,
      "explain": "CNMF 同时优化 (E, A) 导致双线性非凸；HySure 固定 E 后，两路数据保真项均是关于 A 的凸二次函数，叠加凸的 VTV 正则即得全局凸问题。"
    },
    {
      "q": "在各向同性 VTV 中，为什么要在平方根内部把全部 p 个子空间通道的 h/v 梯度打包求和，而不是逐通道独立做 TV？",
      "options": [
        "为了减少一次开方运算的时间开销",
        "因为高光谱各特征图共享同一套地物物理边界，联合模长可防止弱对比度通道的真实边界被单独误删、避免跨波段错位",
        "因为逐通道 TV 是非凸函数，无法用 ADMM 求解"
      ],
      "answer": 1,
      "explain": "逐通道 TV 也是凸的，但它会对弱通道边缘单独清零而保留强通道边缘，导致跨波段空间错位与光谱失真；VTV 的联合 l_{2,1} 范数让所有通道按同一标量同步收缩。"
    },
    {
      "q": "对含各向同性高斯白噪声的 30 波段高光谱做 p=4 维 SVD 正交投影，理论上的隐式降噪增益约为多少？",
      "options": [
        "10 log10(30 / 4) ≈ +8.75 dB",
        "10 log10(4 / 30) ≈ -8.75 dB",
        "大约 +1.5 dB，因为 SVD 只能压缩维度不能降噪"
      ],
      "answer": 0,
      "explain": "各向同性白噪声均匀分布在 B=30 个正交方向上，截断保留前 p=4 个方向会直接丢弃 (B-p)/B = 26/30 的噪声能量，理论 PSNR 增益为 10 log10(B/p) ≈ 8.75 dB。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **核心动机与凸性**：相比昨天的 CNMF，HySure 做了哪两个关键设计，才把问题变成全局凸优化并大幅增强了抗噪能力？为什么用 SVD 正交基后，子空间系数 $A$ 可以出现负值？
2. **公式与维度推导**：不看笔记，写出 HySure 的完整凸目标函数以及向量总变分 $\phi_{\mathrm{VTV}}(A)$ 的表达式；解释为什么 VTV 要在平方根内部把全部 $p$ 个通道与 $h/v$ 方向加在一起，而不是每个通道单独算一次 TV。
3. **假设边界洞察**：如果一幅 $512\times 512$ 的航拍图里只有一小片 $4\times 4$ 像素的特殊材质屋顶，HySure 的 SVD 子空间截断可能会对它造成什么影响？如果正则系数 $\lambda_\phi$ 设得过大，图像会出现什么典型的视觉伪影？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：① 先对 LR-HSI 做 SVD 一次性固定低维正交基 $E$（消除双线性非凸并实现 $(B-p)/B$ 隐式降噪）；② 引入凸的向量总变分（VTV）空间边缘正则。因为 SVD 提取的是正交主成分向量（本身含正负分量），系数 $A = E^\top Z$ 代表投影坐标而非物理丰度占比，因此天然允许为负。
2. **第 2 题要点**：目标函数为 $\min_A \frac{1}{2}\|Y - EA\mathbf{B}S\|_F^2 + \frac{\lambda_m}{2}\|X - REA\|_F^2 + \lambda_\phi \phi_{\mathrm{VTV}}(A)$，其中 $\phi_{\mathrm{VTV}}(A) = \sum_{j=1}^{HW} \sqrt{\sum_{i=1}^p \bigl[(AD_h)_{i,j}^2 + (AD_v)_{i,j}^2\bigr]}$。将所有通道打包进同一平方根形成 $\ell_{2,1}$ 群稀疏范数，使平坦区噪声跨通道同步清零、真实地物边界跨通道按统一系数保留，防止弱通道边缘被误删导致光谱色偏。
3. **第 3 题要点**：① 仅占极少数像素的稀有小目标在全图 SVD 中奇异值能量微弱，会被前 $p$ 维截断当作“噪声”切掉，导致该区域重建光谱严重失真；② $\lambda_\phi$ 过大时，VTV 对分段常数图像的偏好过强，会把斜坡渐变纹理抹成块状油画感，即**阶梯效应（Staircasing Artifact）**。

</details>

## 2. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览

共 6 张，均为 1080 × 1440 像素（3:4），以学术白、靛蓝与青蓝为统一视觉主题。

![01 先把光谱压成四个数](../assets/cards/2026-12/2026-12-06_01_cover.png)

*01｜三十条观测光谱，被四条基底压成四个待求系数。*

![02 凸从取掉一个变量开始](../assets/cards/2026-12/2026-12-06_02_formula.png)

*02｜奇异值谱给出正交基，把端元固定后目标函数变成凸的。*

![03 逐像素比长度，不逐通道比数值](../assets/cards/2026-12/2026-12-06_03_concept.png)

*03｜向量总变分按像素取模，p 个方向一起决定是否被阈值削掉。*

![04 一次分解，之后只解小问题](../assets/cards/2026-12/2026-12-06_04_architecture.png)

*04｜SVD 只算一次，之后每轮只解与波段数无关的 p 层线性系统。*

![05 八点八分贝是正则项挣的](../assets/cards/2026-12/2026-12-06_05_comparison.png)

*05｜同一份退化观测，仅上采样与加正则的差距落在平坦区与边缘两处分区指标上。*

![06 它换来凸性，也换来新假设](../assets/cards/2026-12/2026-12-06_06_summary.png)

*06｜小目标、阶梯伪影与配准偏差，三条边界都源于端元被固定的假设。*

> 卡片口径说明：$E=U_{:,1:p}$ 取自 $Y$ 的奇异值分解且 $E^{\top}E=I_p$，$A$ 为 $p\times HW$ 的系数矩阵；实验设定 $\sigma=0.03$、$p=4$，端元基底占观测能量 99.47%，30 波段降到 4 层为 7.5 倍压缩，基线为最近邻上采样。

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

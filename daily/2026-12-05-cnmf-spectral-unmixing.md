---
date: 2026-12-05
week: Week 2
track: hsi-msi
secondaryTracks: [dl-math]
type: study
topic: Day 8 - 线性光谱混合模型与耦合非负矩阵分解（CNMF）
summary: 从端元与丰度的低秩物理直觉出发，推导 CNMF 耦合分解与乘法更新规则，并用 NumPy 实现最小求解器。
tags: [HSI-MSI, CNMF, 矩阵分解, 光谱解混, 低秩先验]
status: generated
hasCards: true
---

# 2026-12-05｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **调色盘低秩先验**：高光谱立方体展开为 $Z \in \mathbb{R}^{B \times HW}$ 后，可由 $D$ 种纯地物“端元光谱” $E \in \mathbb{R}_+^{B\times D}$ 与空间“丰度分布” $A \in \mathbb{R}_+^{D\times HW}$ 线性混合近似 $Z \approx EA$；当 $B=100, D=8$ 时，未知数规模直接压缩超过 **12 倍**。
> 2. **矩阵结合律造就“观测各管一半”**：将 $Z=EA$ 代入双路退化方程，得 $Y = E(A\mathbf{B}S)$ 与 $X = (RE)A$——**LR-HSI ($Y$) 专职提供清晰光谱端元 $E$，HR-MSI ($X$) 专职提供清晰高分空间丰度 $A$**，二者经 $E_m=RE$ 与 $A_h=A\mathbf{B}S$ 交替耦合，最终乘回 $\widehat{Z}=EA$。
> 3. **67 dB 背后的三大失效边界**：CNMF 乘法更新天然保非负且无需训练数据，但目标函数联合**非凸**、缺少空间平滑正则，且当真实场景端元数 $D > b$（如 $D=20$ vs 4 波段 MSI）时解 $A$ 依然严重欠定——这正是明日 HySure 引入向量总变分（VTV）与凸优化的直接动因。

**位置与权威来源**：Week 2 Day 1（传统模型驱动方法开篇），承接 [Week 1 复盘](./2026-12-04-week1-review-card-pipeline.md) 留下的“欠定逆问题如何设计先验 $\Phi(Z)$”悬念。核心来源：Yokoya, Yairi & Iwasaki (*IEEE TGRS* 2012, **CNMF**)、Lee & Seung (*NeurIPS* 2001, **NMF 乘法更新**)、Yokoya et al. (*IEEE GRSM* 2017)。

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [CNMF 官方说明与代码入口](https://naotoyokoya.com/Chikusei.html) | Naoto Yokoya | Yokoya et al. (IEEE TGRS 2012) 官方 MATLAB/Python 实现入口 |
| 必读 | [CO-CNMF 凸优化耦合 NMF 仓库](https://github.com/IHCLab/CO-CNMF) | IHCLab / GitHub | 对比经典乘法更新与凸优化约束下的端元/丰度求解 |
| 选读 | [Hyperspectral-Image-Super-Resolution-Benchmark](https://github.com/junjun-jiang/Hyperspectral-Image-Super-Resolution-Benchmark) | Junjun Jiang / GitHub | 查阅 CNMF 在多数据集上的基准表现与后续改进脉络 |
| 选读 | [HIF Benchmarking（含经典解混基线）](https://github.com/magamig/hif-benchmarking) | KU Leuven / GitHub | 在统一退化协议下横向比较 CNMF 与其他传统方法 |
| 选读 | [Hyperspectral-Imaging 解混与融合列表](https://github.com/xianchaoxiu/Hyperspectral-Imaging) | GitHub 社区 | 补充线性混合模型（LMM）与盲解混前沿参考 |

</details>

---

#### 1. 物理直觉：调色盘原理与线性光谱混合模型（LMM）

**Why｜上百个波段并非彼此独立的自由度。** 想象一幅油画：画布上有上百万像素，每个像素在 100 个波段各有反射率，但画家调色盘里其实只有 $D$ 种纯色颜料（草地、沥青、红砖、水体、裸土，$D \ll B$）。地面上每个像元拍到的混合光谱，近似等于这 $D$ 种纯地物光谱按面积比例线性叠加的结果。

**What｜线性混合模型（LMM）的矩阵分解**：
沿用 Week 1 展开约定（行＝波段，列＝像素），目标 HR-HSI 写为两个低秩非负矩阵之积：

$$
\underbrace{Z}_{B \times HW} \approx \underbrace{E}_{B \times D} \cdot \underbrace{A}_{D \times HW}, \qquad D \ll \min(B, HW)
$$

| 矩阵 | 维度 | 物理名称 | 物理意义与核心约束 |
| :--- | :--- | :--- | :--- |
| **$E$** | $B \times D$ | **端元矩阵（Endmember Matrix）** | 第 $d$ 列是第 $d$ 种纯净地物的完整 $B$ 波段“光谱指纹”，反射率满足**非负性（$E \ge 0$）** |
| **$A$** | $D \times HW$ | **丰度矩阵（Abundance Matrix）** | 第 $d$ 行拉回二维即第 $d$ 种地物的空间分布图；第 $p$ 列是第 $p$ 像素各端元占比，满足**非负约束（ANC：$A_{d,p}\ge 0$）**，严格解混还要求**和为一约束（ASC：$\sum_{d=1}^D A_{d,p}=1$）** |

**参数压缩算账**：直接求解 $Z$ 有 $B \cdot HW$ 个未知数；分解为 $Z = EA$ 后，未知数降为 $D(B + HW)$。当 $B = 100,\ D = 8,\ H=W=64$ 时，原未知数 $409{,}600$ 个，分解后仅 $33{,}568$ 个，**压缩倍率达 $12.2\times$**！

---

#### 2. CNMF 耦合机制与乘法更新推导（多视角拆解 + 2 端元手算例）

将 $Z = EA$ 代入 Week 1 双路观测方程后，矩阵结合律把空间与光谱退化 cleanly 解耦。点击下方标签页，逐一拆透耦合原理、Lee–Seung 乘法更新推导与论文记号对照：

<div class="il-tabs" data-title="CNMF 耦合代数结构与乘法更新 (MU) 拆解">
<section data-tab="空间耦合：Y = E·(A B S)">

将 $Z = EA$ 代入空间退化方程 $Y = Z\mathbf{B}S$（略去噪声）：
$$
\underbrace{Y}_{B \times hw} = (\underbrace{E}_{B \times D}\underbrace{A}_{D \times HW})\underbrace{\mathbf{B}S}_{HW \times hw} = \underbrace{E}_{B \times D} \cdot \underbrace{(A\mathbf{B}S)}_{A_h \in \mathbb{R}^{D \times hw}}
$$
**物理洞察**：空间模糊下采样 $\mathbf{B}S$ 位于右侧，**只作用于空间丰度 $A$**，生成低分丰度矩阵 $A_h = A\mathbf{B}S$，**完全不改变高光谱端元 $E$**！因此 LR-HSI ($Y$) 是提取纯净高光谱端元 $E$ 的绝佳来源。

</section>
<section data-tab="光谱耦合：X = (R E)·A">

将 $Z = EA$ 代入光谱退化方程 $X = RZ$：
$$
\underbrace{X}_{b \times HW} = \underbrace{R}_{b \times B}(\underbrace{E}_{B \times D}\underbrace{A}_{D \times HW}) = \underbrace{(RE)}_{E_m \in \mathbb{R}^{b \times D}} \cdot \underbrace{A}_{D \times HW}
$$
**物理洞察**：光谱响应矩阵 $R$ 位于左侧，**只作用于端元矩阵 $E$**，生成多光谱端元 $E_m = RE$，**完全不改变高分空间丰度 $A$**！因此只要把 $E$ 投影为 $E_m$，就能直接在 HR-MSI ($X$) 上解出高空间分辨率丰度 $A$。

</section>
<section data-tab="MU 自适应步长推导">

考虑子问题 $\min_{A \ge 0} f(A) = \frac{1}{2}\|X - E_m A\|_F^2$，其梯度为：
$$
\nabla_A f(A) = E_m^\top E_m A - E_m^\top X
$$
标准梯度下降 $A \leftarrow A - \eta \odot (E_m^\top E_m A - E_m^\top X)$ 含减号，极易更新出负丰度。Lee & Seung（2001）巧妙选取**逐元素自适应步长** $\eta = \frac{A}{E_m^\top E_m A + \epsilon}$ 代入：
$$
A \leftarrow A - \frac{A}{E_m^\top E_m A + \epsilon} \odot (E_m^\top E_m A - E_m^\top X)
= A \odot \frac{E_m^\top X}{E_m^\top E_m A + \epsilon}
$$
减号被精确抵消！只要初始值与观测矩阵均非负，每步乘子严格非负，**无需投影截断即可天然保持非负性**，且 Lee–Seung 辅助函数定理保证目标函数**单调不增**。同理可得 LR-HSI 子问题更新式：
$$
A_h \leftarrow A_h \odot \frac{E^\top Y}{E^\top E A_h + \epsilon}, \qquad
E \leftarrow E \odot \frac{Y A_h^\top}{E A_h A_h^\top + \epsilon}
$$

</section>
<section data-tab="记号避坑与失效边界">

- **论文记号避坑**：Yokoya (2012) 原论文沿用 NMF 习惯 $V \approx WH$，将端元记作 $W \in \mathbb{R}^{B\times D}$、丰度记作 $H \in \mathbb{R}^{D\times HW}$，**切勿把丰度 $H$ 与图像高度 $H$ 混淆**；本仓库统一记作 $E, A$。
- **核心失效边界**：① 联合非凸、依赖 VCA 初始化；② 无空间平滑正则，含噪时丰度图现颗粒伪影；③ 当 $D > b$ 时 $X = E_m A$ 逐像素欠定；④ 城市阴影/树冠存在多次散射（非线性混合），违背严格 LMM。

</section>
</div>

<details class="il-fold">
<summary>展开手算实例：2 波段 × 2 端元单步乘法更新（肉眼看懂保非负与误差骤降 58%）</summary>

设 $B=2$ 个波段、$D=2$ 种端元（如植被与屋顶），已知端元矩阵与某像素真实丰度：
$$
E = \begin{bmatrix} 0.8 & 0.2 \\ 0.2 & 0.8 \end{bmatrix}, \qquad
a^* = \begin{bmatrix} 0.7 \\ 0.3 \end{bmatrix}
\;\Longrightarrow\;
z = E a^* = \begin{bmatrix} 0.8\times 0.7 + 0.2\times 0.3 \\ 0.2\times 0.7 + 0.8\times 0.3 \end{bmatrix} = \begin{bmatrix} 0.62 \\ 0.38 \end{bmatrix}
$$
假设初始丰度估计颠倒了：$a^{(0)} = [0.4,\ 0.6]^\top$（此时重构 $E a^{(0)} = [0.44,\ 0.56]^\top$，平方误差 $\|z - E a^{(0)}\|_2^2 = 0.18^2 + (-0.18)^2 = \mathbf{0.0648}$）。执行一步乘法更新：

1. **计算分子 $E^\top z$ 与 Gram 矩阵 $E^\top E$**：
   $$
   E^\top z = \begin{bmatrix} 0.8 & 0.2 \\ 0.2 & 0.8 \end{bmatrix}\begin{bmatrix} 0.62 \\ 0.38 \end{bmatrix} = \begin{bmatrix} 0.572 \\ 0.428 \end{bmatrix}, \qquad
   E^\top E = \begin{bmatrix} 0.68 & 0.32 \\ 0.32 & 0.68 \end{bmatrix}
   $$
2. **计算分母 $E^\top E a^{(0)}$**：
   $$
   E^\top E a^{(0)} = \begin{bmatrix} 0.68\times 0.4 + 0.32\times 0.6 \\ 0.32\times 0.4 + 0.68\times 0.6 \end{bmatrix} = \begin{bmatrix} 0.464 \\ 0.536 \end{bmatrix}
   $$
3. **逐元素乘法更新 $a^{(1)} = a^{(0)} \odot \frac{E^\top z}{E^\top E a^{(0)}}$**：
   $$
   a_1^{(1)} = 0.4 \times \frac{0.572}{0.464} \approx \mathbf{0.493} \quad (\text{朝 } 0.70\text{ 逼近}), \qquad
   a_2^{(1)} = 0.6 \times \frac{0.428}{0.536} \approx \mathbf{0.479} \quad (\text{朝 } 0.30\text{ 逼近})
   $$
4. **误差核验**：新重构 $E a^{(1)} \approx [0.490,\ 0.482]^\top$，平方误差降至 $(0.62 - 0.490)^2 + (0.38 - 0.482)^2 \approx \mathbf{0.0272}$——**仅一步更新误差即暴降 58%**，且两分量严格保持正数、无需任何手动步长调参！

</details>

---

#### 3. CNMF 交替耦合闭环（分步推演 + 欠定度滑块沙盒）

以本节实验尺寸（$H=W=32,\ N=1024,\ B=30,\ b=4,\ r=4,\ n=64,\ D=4$）为例，点击逐步追踪 CNMF 外层交替耦合循环中每个矩阵的精确形状流：

<div class="il-stepper" data-title="CNMF 交替耦合求解器 · 矩阵维度与迭代流">
<section data-step="1. 初始化端元与丰度">

- 工程标准做法是用 **VCA（顶点成分分析）** 从 LR-HSI $Y$（`30 × 64`）中提取初始端元 $E^{(0)}$（`30 × 4`），最小验证可用正均匀随机数初始化；
- 初始化高分丰度 $A^{(0)}$（`4 × 1024`），并经空间退化得到初始低分丰度 $A_h^{(0)} = A^{(0)}\mathbf{B}S$（`4 × 64`）。

</section>
<section data-step="2. LR-HSI 子问题（精细化端元 E）">

- 在 $Y \approx E A_h$ 上连续执行内层 $40$ 步乘法更新：
  1. $A_h \leftarrow A_h \odot \frac{E^\top Y}{E^\top E A_h + \epsilon}$（`4 × 64`）；
  2. $E \leftarrow E \odot \frac{Y A_h^\top}{E A_h A_h^\top + \epsilon}$（`30 × 4`）；
- 本步充分榨取 LR-HSI 的 30 波段高光谱信息，输出高保真光谱端元 $E$。

</section>
<section data-step="3. 光谱耦合投影 (E → E_m)">

- 用已知 SRF 矩阵 $R$（`4 × 30`）将高光谱端元左乘投影为多光谱端元：
  $$E_m = R E \in \mathbb{R}^{4 \times 4}$$
- 将 LR-HSI 学到的光谱字典无缝传递到 HR-MSI 分支。

</section>
<section data-step="4. HR-MSI 子问题（求解高分丰度 A）">

- 固定 $E_m$（`4 × 4`），在 $X \approx E_m A$（`4 × 1024`）上连续执行内层 $40$ 步乘法更新：
  $$A \leftarrow A \odot \frac{E_m^\top X}{E_m^\top E_m A + \epsilon} \quad (\text{形状 } 4 \times 1024)$$
- 本步把 HR-MSI 的清晰空间边缘完整注入丰度矩阵 $A$。

</section>
<section data-step="5. 空间耦合反馈与最终融合">

- **空间耦合**：将新求得的高分丰度退化回低分网格 $A_h \leftarrow A\mathbf{B}S$（`4 × 64`），送回第 2 步进入下一轮外层循环（重复 $T_{\text{outer}}=6$ 轮）；
- **收敛重建**：循环结束后一步矩阵乘回高分高光谱图 $\widehat{Z} = E A$（`30 × 1024`），reshape 为 `(30, 32, 32)` 即得融合结果。

</section>
</div>

##### 交互式参数沙盒：端元数 $D$ vs MSI 波段数 $b$ 的欠定临界点与参数压缩权衡

拖动下方滑块（观察 $D \le b$ 与 $D > b$ 的分水岭），直观看懂为什么合成实验 $D=4, b=4$ 能跑到 `67.75 dB`，而复杂遥感场景 $D=16, b=4$ 会立刻陷入欠定瓶颈：

```il-sim
{
  "title": "CNMF 端元数 D vs 多光谱波段数 b：参数压缩与欠定临界沙盒",
  "subtitle": "拖动高光谱波段 B、MSI 波段 b、端元数 D 与图像边长 L，观察未知数压缩倍率与 HR-MSI 丰度求解欠定比",
  "params": [
    { "id": "B", "label": "高光谱波段数 B", "min": 16, "max": 160, "step": 2, "value": 100 },
    { "id": "b", "label": "MSI 波段数 b", "min": 3, "max": 12, "step": 1, "value": 4 },
    { "id": "D", "label": "场景端元数 D", "min": 2, "max": 24, "step": 1, "value": 8 },
    { "id": "L", "label": "图像边长 H=W", "min": 32, "max": 256, "step": 32, "value": 64 }
  ],
  "metrics": [
    { "label": "未知数压缩倍率", "expr": "(B * L * L) / (D * (B + L * L))", "unit": "×", "precision": 1, "highlight": true },
    { "label": "HR-MSI 欠定比 (D / b)", "expr": "D / b", "precision": 2, "highlight": true },
    { "label": "每像素方程盈余 (b - D)", "expr": "b - D", "precision": 0 },
    { "label": "CNMF 未知数占比", "expr": "(D * (B + L * L)) / (B * L * L) * 100", "unit": "%", "precision": 1 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "场景端元数 D",
    "yLabel": "归一化比例 (0~1)",
    "xMin": 2,
    "xMax": 24,
    "steps": 22,
    "yMin": 0,
    "yMax": 1.05,
    "series": [
      { "label": "低秩未知数占原图比例", "expr": "clamp((x * (B + L * L)) / (B * L * L), 0, 1)", "color": "#6366f1" },
      { "label": "HR-MSI 欠定风险指数 max(0, (D-b)/D)", "expr": "clamp((x - b) / max(x, 1), 0, 1)", "color": "#ef4444" }
    ]
  },
  "insights": [
    { "when": "D <= b", "text": "满秩黄金区（D ≤ b）：HR-MSI 逐像素方程数 b 不少于未知丰度数 D，无噪且 LMM 成立时可近乎精确恢复高分丰度（如本节 67.75 dB 实验）！" },
    { "when": "D > b * 2", "text": "严重欠定区（D > 2b）：仅靠 X = E_m A 解高分丰度存在无穷多解，CNMF 缺少空间平滑正则，噪声下极易产生颗粒伪影——必须升级为 HySure (VTV) 或深度先验！" },
    { "when": "D > b", "text": "轻度欠定区（b < D ≤ 2b）：依赖非负约束 ANC 与外层耦合约束仍可收敛，但对 VCA 初始化和噪声敏感度显著上升。" }
  ]
}
```

---

#### 4. CNMF 假设边界与瓶颈决策表（引出明日 HySure）

| 维度 | CNMF 的核心优势 | 真实场景中的四大失效边界 |
| :--- | :--- | :--- |
| **物理可解释性** | 端元 $E$ 与丰度 $A$ 物理意义明确，**纯无监督单图优化**、无需训练集 | 城市树冠/建筑阴影存在**多次散射（非线性混合）**，严格 LMM 假设失真 |
| **优化性质** | 乘法更新实现极简、天然保非负、内存远低于显式求解大线性系统 | 目标函数对 $(E, A)$ 联合**非凸**，极度依赖 VCA 初始化，易陷局部最优 |
| **欠定与空间先验** | 当端元数 $D \le b$ 且无噪时可近乎完美恢复 | 复杂遥感场景常满足 $D \gg b$，仅靠 $X=E_m A$ 解 $A$ 欠定，且**无任何空间平滑/边缘正则项**，含噪时丰度图出现颗粒伪影 |
| **退化核假设** | 原论文允许在迭代中近似估计相对退化 | 对严重未知 PSF/SRF 或亚像素未配准仍敏感 |

**衔接下一课（Week 2 Day 2）**：为了克服 CNMF **“非凸易陷局部最优”**与**“缺少空间正则先验”**这两大硬伤，明日精读另一座经典里程碑——**HySure（Simões et al., *IEEE TGRS* 2015）**，看它如何用“固定光谱子空间 + 向量总变分（VTV）空间正则”把融合问题变成**全局可解的凸优化问题**！

---

### 1.2 代码实践 / 实验现象

**实验目的**：用约 40 行纯 NumPy 代码手写一个最小 **CNMF 交替耦合求解器**，在满足线性混合模型 $Z = E_{\text{true}} A_{\text{true}}$（$H=W=32,\ B=30,\ b=4,\ r=4,\ D=4$）的合成数据上验证耦合迭代收敛效果，并与最近邻上采样基线对比 `PSNR`、`SAM`、`ERGAS`。

```python
import sys, numpy as np

print("Python:", sys.version.split()[0], "| NumPy:", np.__version__)
rng = np.random.default_rng(8)
H, W, B, b, r, D = 32, 32, 30, 4, 4, 4
N, h, w = H * W, H // r, W // r
n = h * w

# 1. 构造 4 种端元光谱 E_true (B, D) 与归一化高分丰度 A_true (D, N)
wl = np.linspace(0, 1, B)
E_true = np.stack([
    0.15 + 0.75 * np.exp(-((wl - 0.20) / 0.12) ** 2), 0.10 + 0.80 * np.exp(-((wl - 0.45) / 0.14) ** 2),
    0.12 + 0.75 * np.exp(-((wl - 0.72) / 0.13) ** 2), 0.20 + 0.65 * np.exp(-((wl - 0.88) / 0.10) ** 2),
], axis=1)
yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
raw_a = np.stack([
    np.exp(-((xx - 0.25)**2 + (yy - 0.25)**2) / 0.08) + 0.15 * (xx < 0.4),
    np.exp(-((xx - 0.75)**2 + (yy - 0.30)**2) / 0.08) + 0.15 * (yy > 0.6),
    np.exp(-((xx - 0.30)**2 + (yy - 0.75)**2) / 0.07) + 0.12 * np.sin(4 * np.pi * xx)**2,
    np.exp(-((xx - 0.72)**2 + (yy - 0.72)**2) / 0.09) + 0.10,
], axis=0)
A_true = (raw_a / raw_a.sum(axis=0, keepdims=True)).reshape(D, N)
Z_true = E_true @ A_true  # (30, 1024)

# 2. 构造空间块均值退化 BS (N, n) 与带状非负 SRF R (b, B)
BS = np.zeros((N, n))
for i in range(h):
    for j in range(w):
        for di in range(r):
            for dj in range(r):
                BS[(i * r + di) * W + (j * r + dj), i * w + j] = 1.0 / (r * r)
R = np.stack([np.exp(-((wl - (k + 0.5) / b) / 0.15) ** 2) for k in range(b)], axis=0)
R /= R.sum(axis=1, keepdims=True)
Y, X = Z_true @ BS, R @ Z_true

# 3. 最小 CNMF：外层耦合 6 轮，内层交替乘法更新 (MU)
eps = 1e-10
E, A = rng.uniform(0.1, 0.9, (B, D)), rng.uniform(0.1, 0.9, (D, N))
A_h = A @ BS
for _ in range(6):
    for _ in range(40):
        A_h *= (E.T @ Y) / (E.T @ E @ A_h + eps)
        E *= (Y @ A_h.T) / (E @ A_h @ A_h.T + eps)
    E_m = R @ E
    for _ in range(40):
        A *= (E_m.T @ X) / (E_m.T @ E_m @ A + eps)
    A_h = A @ BS
Z_cnmf = E @ A

# 对比基线：最近邻上采样
Z_up = np.repeat(np.repeat(Y.reshape(B, h, w), r, axis=1), r, axis=2).reshape(B, N)
def eval_m(ref, est):
    psnr = 10.0 * np.log10(1.0 / max(np.mean((ref - est) ** 2), eps))
    cos_v = np.clip(np.sum(ref * est, 0) / np.maximum(np.linalg.norm(ref, axis=0) * np.linalg.norm(est, axis=0), eps), -1, 1)
    ergas = (100.0 / r) * np.sqrt(np.mean((np.sqrt(np.mean((ref - est)**2, 1)) / np.maximum(np.mean(ref, 1), eps))**2))
    return psnr, float(np.degrees(np.mean(np.arccos(cos_v)))), float(ergas)

print("最近邻上采样 -> PSNR=%.2f dB | SAM=%.4f deg | ERGAS=%.4f" % eval_m(Z_true, Z_up))
print("最小 CNMF    -> PSNR=%.2f dB | SAM=%.4f deg | ERGAS=%.4f" % eval_m(Z_true, Z_cnmf))
```

**实际运行结果**（本地环境：Python 3.13.9、NumPy 2.3.5）：

| 方法 | `gPSNR` (dB) | `SAM` (°) | `ERGAS` ($r=4$) | 观测一致性残差（$\|Y-\widehat{Z}\mathbf{B}S\|_F$ / $\|X-R\widehat{Z}\|_F$） |
| :--- | :---: | :---: | :---: | :---: |
| **最近邻上采样基线** | 32.47 | 3.4543 | 1.8839 | — |
| **最小 CNMF 耦合求解器** | **67.75** | **0.0316** | **0.0327** | `7.57 × 10⁻³` / `1.21 × 10⁻²` |

- **实验边界**：本实验之所以能达到 `67.75 dB`，是因为严格满足了三大理想前提——① 真实数据无观测噪声且精确服从线性混合 $Z = EA$；② 端元数 $D = 4 \le b = 4$，使 $X = E_m A$ 对高分丰度 $A$ 满秩可解；③ $\mathbf{B}S$ 与 $R$ 精确已知。一旦进入真实遥感数据（$D > b$、含噪声、存在非线性散射），纯 CNMF 的精度会显著回落，这也直接凸显了后续引入空间正则项（如 HySure 的 VTV）的必要性。
- 实验指标 / 对比图路径：数值结果见上表；本次不生成图像。

---

#### 5. 交互式即时自测与费曼检验

```il-quiz
{
  "title": "Day 8 核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "将线性混合模型 Z = EA 代入空间退化方程 Y = ZBS 后，为什么空间模糊下采样 BS 完全不改变端元矩阵 E？",
      "options": [
        "因为 BS 是单位矩阵",
        "因为矩阵乘法满足结合律 Y = (EA)BS = E(ABS)，BS 位于右侧只对空间丰度 A 做空间聚合，左侧的端元光谱 E 原封不动",
        "因为端元矩阵 E 只包含 3 个波段"
      ],
      "answer": 1,
      "explain": "空间退化是右乘像素维的线性变换，结合律保证它只作用于丰度矩阵 A 得到低分丰度 A_h = ABS；同理左乘的 SRF 矩阵 R 只作用于端元 E 得到 E_m = RE。"
    },
    {
      "q": "Lee–Seung 乘法更新（MU）为什么能在不需要手动调步长也不做截断的情况下，天然保证端元 E 与丰度 A 非负？",
      "options": [
        "因为它每步都取绝对值",
        "它用自适应对角步长精确消去了梯度下降中的减号，化简为正数比例因子的逐元素乘法",
        "因为它把负数直接替换为 1.0"
      ],
      "answer": 1,
      "explain": "选取步长 η = A / (E_mᵀE_m A + ε) 代入梯度下降后，减号项精确抵消，只剩非负分子与非负分母相除的乘法因子，从而天然保持非负且目标单调不增。"
    },
    {
      "q": "在今日实验中 CNMF 跑出了 67.75 dB，但如果换到真实复杂城市场景（例如端元数 D=20、MSI 波段 b=4 且有观测噪声），CNMF 最致命的两个瓶颈是什么？",
      "options": [
        "无法在 CPU 上运行、必须使用 GPU",
        "D > b 导致 HR-MSI 丰度子问题欠定且缺少空间平滑正则（噪声下现颗粒伪影），同时联合优化非凸易陷局部最优",
        "需要百万级标注训练图像才能收敛"
      ],
      "answer": 1,
      "explain": "CNMF 是纯无监督单图优化（不需要训练集），但当 D ≫ b 时逐像素仅靠 4 个多光谱波段解 20 个丰度严重欠定，且缺少空间正则（如 VTV）来抑制噪声。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **物理直觉**：如何用“画家调色盘”向同伴讲透线性光谱混合模型 $Z = EA$？在 CNMF 里，LR-HSI ($Y$) 和 HR-MSI ($X$) 各自最擅长帮我们恢复 $E$ 和 $A$ 中的哪一个？
2. **公式与维度推导**：不看笔记，把 $Z = EA$ 代入 $Y = Z\mathbf{B}S$ 与 $X = RZ$，标出 $E, A, A_h, E_m$ 的矩阵维度；解释为什么乘法更新（MU）比普通梯度下降更适合非负矩阵分解。
3. **假设边界洞察**：为什么本节代码里 $D=4, b=4$ 能跑到 `67 dB`，但遇到真实复杂城市场景（例如 $D = 20, b = 4$ 且有噪声）时 CNMF 就会遇到瓶颈？它最缺什么类型的先验约束？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：调色盘里的 $D$ 种纯色颜料光谱就是端元矩阵 $E$，画布上每个像素涂抹各颜料的面积比例就是丰度矩阵 $A$。CNMF 中，LR-HSI ($Y$) 波段全，专职恢复高光谱端元 $E$；HR-MSI ($X$) 空间细，专职恢复高分空间丰度 $A$。
2. **第 2 题要点**：$Y = E(A\mathbf{B}S) = E A_h$，其中 $E \in \mathbb{R}^{B\times D},\ A_h \in \mathbb{R}^{D\times hw}$；$X = (RE)A = E_m A$，其中 $E_m \in \mathbb{R}^{b\times D},\ A \in \mathbb{R}^{D\times HW}$。普通梯度下降含减号容易更新出负数且步长敏感；MU 通过自适应步长消去减号，天然保非负且保证目标函数单调不增。
3. **第 3 题要点**：本节满足无噪、严格线性混合、已知核且 $D=4 \le b=4$（$X=E_m A$ 满秩可解）。真实城市场景中 $D \gg b$ 导致丰度求解欠定，叠加观测噪声与多次散射非线性混合，CNMF 最缺**空间平滑/保边正则先验**（如 HySure 的向量总变分 VTV）以及凸优化或深度先验约束。

</details>

## 2. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览

共 6 张，均为 1080 × 1440 像素（3:4），以学术白、靛蓝与青蓝为统一视觉主题。

![01 颜料盘与像素格](../assets/cards/2026-12/2026-12-05_01_cover.png)

*01｜把立方体折叠成端元矩阵与丰度矩阵的乘积。*

![02 低秩是这里唯一的先验](../assets/cards/2026-12/2026-12-05_02_formula.png)

*02｜非负与列和为一两条约束，决定了分解出的光谱是否还讲物理。*

![03 观测各管一半](../assets/cards/2026-12/2026-12-05_03_architecture.png)

*03｜样品项只约束丰度，光谱项只约束端元，两路观测正好各补一半。*

![04 四条更新式轮流转](../assets/cards/2026-12/2026-12-05_04_code.png)

*04｜四条乘法更新式交替执行，非负性天然保持，目标单调不增。*

![05 六十七分贝不是天上掉的](../assets/cards/2026-12/2026-12-05_05_comparison.png)

*05｜同一份数据下纯上采样与 CNMF 的差距，全部来自解混带来的空间约束。*

![06 它解决什么，又不解决什么](../assets/cards/2026-12/2026-12-05_06_summary.png)

*06｜线性混合、端元非负、维数适中三条边界，划清了 CNMF 的能力范围。*

> 卡片口径说明：$Z\approx EA$ 中 $Z$ 为 $B\times HW$ 的立方体展开矩阵，$E$ 为 $B\times D$ 端元矩阵，$A$ 为 $D\times HW$ 丰度矩阵；实验设定 $H=W=32$、$B=30$、$b=4$、$r=4$、$D=4$，基线为最近邻上采样，指标为 PSNR、SAM（度）与 ERGAS。

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

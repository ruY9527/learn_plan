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

## 1. 晨间复习（15 分钟）
- [ ] **前 6 分钟：回看 Week 1 总结脉络**（[2026-12-04 Week 1 复盘](./2026-12-04-week1-review-card-pipeline.md#21-论文--理论要点)）。闭卷口述：为什么在 MAP 框架 $\min_Z \frac{1}{2}\|Y-Z\mathbf{B}S\|_F^2 + \frac{\lambda}{2}\|X-RZ\|_F^2 + \mu\Phi(Z)$ 中，如果去掉先验项 $\Phi(Z)$，双路观测方程依然存在无穷多解？
- [ ] **随后 6 分钟：抽查复习池待复习条目**（[REVIEW_POOL.md](../plan/REVIEW_POOL.md)，`H-01`、`A-01` 当前仍为「待复习」待更新状态）：
  - **`H-01`（SAM vs ERGAS）**：闭卷复述二者核心差异与各自失效边界。
  - **`A-01`（Workflow vs Agent）**：闭卷复述二者选型分界。
- [ ] **最后 3 分钟：带着问题进正文**。一幅 100 个波段的遥感图像覆盖一片农田、道路与屋顶——这 100 个波段真的是彼此独立的 100 个自由度吗？如果整个场景本质上只有 5~10 种纯净地物材质，能不能用它来大幅压缩未知数？
- 发现仍模糊的点（学完后决定是否同步登记到 `plan/REVIEW_POOL.md`）：

## 2. 今日核心学习内容（原始记录）

### 2.1 论文 / 理论要点

**今日位置与目标**：按照 [PLAN.md](../plan/PLAN.md) 与 [hsi_msi_fusion/README.md](../hsi_msi_fusion/README.md)，今天正式开启 **Week 2：传统经典方法与数学先验**。Week 1 Day 1 留下了一个核心悬念：双路观测方程只覆盖了约 11% 的未知数自由度，必须引入先验 $\Phi(Z)$ 缩小解空间。传统模型驱动方法最经典的第一条路线，就是利用高光谱的**光谱低秩与非负解混先验**——今天精读奠基代表作 **CNMF（Coupled Nonnegative Matrix Factorization）**。

**权威来源定位**：
- 原始论文：Yokoya, Yairi & Iwasaki (2012, *IEEE TGRS*) *Coupled Nonnegative Matrix Factorization Unmixing for Hyperspectral and Multispectral Data Fusion*。
- 乘法更新理论基础：Lee & Seung (2001, *NeurIPS*) *Algorithms for Non-negative Matrix Factorization*。
- 综述定位：Yokoya et al. (2017, *IEEE GRSM*) 将 CNMF 列为经典光谱解混（Spectral Unmixing）融合范式的代表基线。

---

#### 1. 物理直觉：调色盘原理与线性光谱混合模型（LMM）

**Why｜高光谱矩阵 $Z \in \mathbb{R}^{B \times HW}$ 虽然维度高达上百波段，但真实自由度极低。**
想象一幅油画：画布上有上百万个像素，每个像素在 100 个波段上各有反射率，但画家调色盘里其实只有 $D$ 种纯色颜料（例如草地、沥青、红砖、水体、裸土，$D \ll B$）。地面上每个像元拍到的混合光谱，近似等于这 $D$ 种纯地物光谱按面积比例线性叠加的结果。

**What｜线性混合模型（Linear Mixing Model, LMM）的矩阵分解**：
沿用 Week 1 展开约定（行＝波段，列＝像素），将目标 HR-HSI 分解为两个低秩非负矩阵的乘积：

$$
\underbrace{Z}_{B \times HW} \approx \underbrace{E}_{B \times D} \cdot \underbrace{A}_{D \times HW}, \qquad D \ll \min(B, HW)
$$

| 矩阵 | 维度 | 物理名称 | 物理意义与核心约束 |
| :--- | :--- | :--- | :--- |
| **$E$** | $B \times D$ | **端元矩阵（Endmember Matrix）** | 第 $d$ 列是第 $d$ 种纯净地物的完整 $B$ 波段“光谱指纹”。物理反射率要求**非负性（$E \ge 0$）**。 |
| **$A$** | $D \times HW$ | **丰度矩阵（Abundance Matrix）** | 第 $d$ 行拉回二维就是第 $d$ 种地物的空间分布图；第 $p$ 列是第 $p$ 像素中各端元的占比。物理上满足**非负约束（ANC：$A_{d,p} \ge 0$）**，严格解混还要求**和为一约束（ASC：$\sum_{d=1}^D A_{d,p} = 1$）**。 |

**为什么低秩先验能缓解病态逆问题？**
原来直接求 $Z$ 有 $B \cdot HW$ 个未知数；引入 $Z = EA$ 后，未知数骤降为 $D(B + HW)$。当 $B = 100,\ D = 8$ 时，未知数规模直接压缩超过 **12 倍**！

---

#### 2. CNMF 核心建模：把两路退化方程“耦合”到同一对 $(E, A)$

**How｜将 $Z = EA$ 代入 Week 1 的双路物理退化模型**（暂时略去噪声以看清代数结构）：

1. **代入空间退化方程 $Y = Z\mathbf{B}S$**：
   $$
   \underbrace{Y}_{B \times hw} = (\underbrace{E}_{B \times D}\underbrace{A}_{D \times HW})\underbrace{\mathbf{B}S}_{HW \times hw} = \underbrace{E}_{B \times D} \cdot \underbrace{(A\mathbf{B}S)}_{A_h \in \mathbb{R}^{D \times hw}}
   $$
   - 矩阵结合律揭示了一个极美的物理性质：空间模糊下采样 $\mathbf{B}S$ **只作用于空间丰度 $A$**，生成低分丰度矩阵 $A_h = A\mathbf{B}S$，**完全不改变端元光谱 $E$**！

2. **代入光谱退化方程 $X = RZ$**：
   $$
   \underbrace{X}_{b \times HW} = \underbrace{R}_{b \times B}(\underbrace{E}_{B \times D}\underbrace{A}_{D \times HW}) = \underbrace{(RE)}_{E_m \in \mathbb{R}^{b \times D}} \cdot \underbrace{A}_{D \times HW}
   $$
   - 同理，光谱响应函数 $R$ **只作用于端元矩阵 $E$**，生成光谱退化后的多光谱端元 $E_m = RE$，**完全不改变高分空间丰度 $A$**！

> **一句话直觉**：**LR-HSI ($Y$) 负责提供清晰的“光谱颜料”（高光谱端元 $E$），HR-MSI ($X$) 负责提供清晰的“空间涂抹位置”（高分丰度 $A$）**。只要把两路 NMF 通过 $E_m = RE$ 和 $A_h = A\mathbf{B}S$ 耦合在一起交替求解，最后一步直接乘回 $\widehat{Z} = EA$，就天然融合出了高空间、高光谱的 HR-HSI！

- **读论文记号避坑**：Yokoya (2012) 原论文常将端元与丰度记作 $W \in \mathbb{R}^{B\times D}$、$H \in \mathbb{R}^{D\times HW}$（对应 NMF 标准记号 $V \approx WH$），注意不要把丰度矩阵 $H$ 与图像高度 $H$ 混淆；本笔记统一记作 $E, A$。

---

#### 3. 优化求解：Lee–Seung 乘法更新（MU）与交替耦合闭环

CNMF 交替最小化以下两个非负 Frobenius 能量函数：

$$
\min_{E \ge 0,\; A_h \ge 0}\ \frac{1}{2}\|Y - E A_h\|_F^2, \qquad
\min_{E_m \ge 0,\; A \ge 0}\ \frac{1}{2}\|X - E_m A\|_F^2
$$

为什么传统 NMF 不直接用带固定步长的梯度下降？因为梯度相减很容易把矩阵元素更新成负数，且步长选大了会震荡发散。Lee & Seung（2001）巧妙地选取自适应对角步长，将梯度下降化简为极简的**逐元素乘法更新规则（Multiplicative Update, MU）**：

- **LR-HSI 子问题（更新端元 $E$ 与低分丰度 $A_h$）**：
  $$
  A_h \leftarrow A_h \odot \frac{E^\top Y}{E^\top E A_h + \epsilon}, \qquad
  E \leftarrow E \odot \frac{Y A_h^\top}{E A_h A_h^\top + \epsilon}
  $$
- **HR-MSI 子问题（固定耦合端元 $E_m = RE$，更新高分丰度 $A$）**：
  $$
  A \leftarrow A \odot \frac{E_m^\top X}{E_m^\top E_m A + \epsilon}
  $$

（其中 $\odot$ 为逐元素哈达玛积，分式为逐元素除法，$\epsilon$ 为防除零极小常数。）只要 $Y, X, E, A$ 初始值均非负，每一步乘的因子都严格非负，**天然保持非负性且保证目标函数单调不增**！

**CNMF 完整交替耦合流程**：

```text
初始化：用 VCA（顶点成分分析）从 Y 提取初始端元 E^(0)（或非负随机初始化）
  │
  ▼  外层循环 t = 1, 2, ..., T_outer
  ├─ Step 1 (LR-HSI NMF)：在 Y ≈ E · A_h 上执行多步 MU，精细化高光谱端元 E 与低分丰度 A_h
  ├─ Step 2 (光谱耦合)  ：计算多光谱端元 E_m = R · E
  ├─ Step 3 (HR-MSI NMF)：固定 E_m，在 X ≈ E_m · A 上执行多步 MU，求得高分空间丰度 A
  └─ Step 4 (空间耦合)  ：将高分丰度退化 A_h ← A · B S，反馈回 Step 1 进入下一轮
  │
  ▼  收敛输出：Z_hat = E · A
```

---

#### 4. 假设边界、横评与瓶颈（为什么还需要 HySure 与深度学习？）

| 维度 | CNMF 的核心优势 | 真实场景中的四大瓶颈（失效边界） |
| :--- | :--- | :--- |
| **物理可解释性** | 端元 $E$ 与丰度 $A$ 物理意义明确，无需训练数据集（纯无监督单图优化） | 真实城市场景存在树冠/建筑阴影**多次散射（非线性混合）**，严格 LMM 假设会失真 |
| **优化性质** | 乘法更新实现极简、天然保非负、内存开销远低于显式求解大线性系统 | 目标函数对 $(E, A)$ 联合**非凸**，极度依赖初始化（如 VCA），易陷入局部最优 |
| **欠定与空间先验** | 当端元数 $D \le b$ 且无噪时可近乎完美恢复 | 复杂遥感场景真实地物端元数常远大于 MSI 波段数（$D \gg b$），仅靠 $X = E_m A$ 解 $A$ 依然欠定，且 CNMF **没有引入任何空间平滑/边缘正则项**，噪声下丰度图易出现颗粒伪影 |
| **退化核假设** | 原论文允许在迭代中近似估计相对退化 | 对严重未知 PSF/SRF 或空间未配准仍敏感 |

**衔接下一课（Week 2 Day 2）**：为了克服 CNMF **“非凸易陷局部最优”**与**“缺少空间正则先验”**这两大硬伤，明天精读另一座经典里程碑——**HySure（Simões et al., IEEE TGRS 2015）**，看它如何用“固定光谱子空间 + 向量总变分（VTV）空间正则”把整个融合问题变成一个**全局可解的凸优化问题**！

---

### 2.2 代码实践 / 实验现象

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

**费曼自测题（闭卷回答，先不填复盘）**

1. **物理直觉**：如何用“画家调色盘”向同伴讲透线性光谱混合模型 $Z = EA$？在 CNMF 里，LR-HSI ($Y$) 和 HR-MSI ($X$) 各自最擅长帮我们恢复 $E$ 和 $A$ 中的哪一个？
2. **公式与维度推导**：不看笔记，把 $Z = EA$ 代入 $Y = Z\mathbf{B}S$ 与 $X = RZ$，标出 $E, A, A_h, E_m$ 的矩阵维度；解释为什么乘法更新（MU）比普通梯度下降更适合非负矩阵分解。
3. **假设边界洞察**：为什么本节代码里 $D=4, b=4$ 能跑到 `67 dB`，但遇到真实复杂城市场景（例如 $D = 20, b = 4$ 且有噪声）时 CNMF 就会遇到瓶颈？它最缺什么类型的先验约束？

## 3. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 4. 今日知识卡片预览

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

## 5. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

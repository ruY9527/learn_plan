---
date: 2026-12-14
week: Week 3
track: hsi-msi
secondaryTracks: [dl-math]
type: study
topic: Day 17 - 深度展开进阶：从 PGD 到 HQS 闭式展开与 MoG-DCN 架构拆解
summary: 精推 HQS 光谱/空间闭式数据步、拆解 MoG-DCN 模型引导投影与跨阶段记忆流，配数值手算例、滑块沙盒与交互自测。
tags: [HSI-MSI, Deep Unfolding, MoG-DCN, HQS, PyTorch]
status: draft
---

# 2026-12-14｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **HQS 闭式步的数学本质**：把光谱保真子问题直接解析求逆 $Z_{\text{closed}} = (R^\top R + \mu^{(k)} I_B)^{-1}(R^\top X + \mu^{(k)} Z_{\text{sp}})$，只需对 $B\times B$（如 $31\times 31$）极小矩阵求解，即可在任意 $\mu^{(k)}>0$ 下**无震荡单调收缩光谱残差**，且对 MSI 未覆盖波段（$R$ 的零空间）做到**零污染保留**。
> 2. **MoG-DCN 的“模型引导”不是死写解析逆**：它把空间退化、上采样反投影封装成可学习的模型引导投影算子（兼容真实未知/非循环退化核），并用 **多尺度 U-Net + SE 通道注意力**替代浅层 ResBlock，同时解决感受野过小与跨波段权重失衡。
> 3. **跨阶段记忆流 $H^{(k)}$ 的双刃剑**：在阶段间并行传递高维特征流可打破“压回 $B$ 通道图像”的信息瓶颈、显著改善光谱角 `SAM`，但会拉长跨阶段反向传播链，**短程训练下反而可能收敛更慢**，必须配足训练预算或门控残差初始化。

**位置与权威来源**：Week 3 Day 3（深度展开进阶），承接昨日 MHF-Net，为明日多场景对比实验完成架构选型。核心来源：**MoG-DCN**（Dong et al., *IEEE TNNLS* 2021, *Model-Guided Deep Hyperspectral Image Super-Resolution*）、**USRNet / HQS 闭式展开**（Zhang et al., *CVPR* 2020）。

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [MoG-DCN 官方 PyTorch 实现](https://github.com/chengerr/Model-Guided-Deep-Hyperspectral-Image-Super-resolution) | Dong et al. / GitHub | 深入理解可学习退化算子与模型引导展开层细节 |
| 必读 | [MoG-DCN 西电官方项目页](https://see.xidian.edu.cn/faculty/wsdong/Projects/MoG-DCN.htm) | Xidian Univ. | 查看原论文摘要、实验对比结果与可视化展示 |
| 选读 | [MHF-Net 官方源码](https://github.com/XieQi2015/MHF-net) | Xie et al. / GitHub | 与 PGD 展开方案逐层对比梯度步和闭式步 |
| 选读 | [SpfNet 子空间展开仓库](https://github.com/liuofficial/SpfNet) | GitHub | 参考块感知子空间展开网络在计算效率上的优化 |
| 选读 | [Stanford Boyd ADMM 专著（PDF）](https://stanford.edu/~boyd/papers/pdf/admm_distr_stats.pdf) | Stanford | 巩固惩罚权重 μ 延续策略与条件数稳定性理论 |

</details>

---

#### 1. PGD 展开的三大本质瓶颈（多视角拆解 + 数值反例）

昨日 `MiniUnfoldingNet` 在单图 $r=4$ 上表现良好，但在真实遥感高倍率（$r=8/16$）与复杂地物下，标准一阶 PGD 展开存在三个结构性短板。点击下方标签页逐个拆透：

<div class="il-tabs" data-title="标准 PGD 展开的三大瓶颈与具体算账">
<section data-tab="瓶颈 1：病态曲率与锯齿震荡">

**核心机制**：PGD 数据步 $Z^{(k+\frac{1}{2})} = Z^{(k)} - \eta^{(k)} \bigl[(Z^{(k)}\mathbf{B}S - Y)S^\top\mathbf{B}^\top + \lambda^{(k)} R^\top(R Z^{(k)} - X)\bigr]$ 是一阶梯度法。设光谱算子 $R^\top R$ 的最大非零特征值为 $L = \sigma_{\max}^2(R)$：
- **稳定收敛条件**：必须满足 $0 < \eta < \frac{2}{L}$，一旦学习到的步长 $\eta$ 偏大，误差按 $|1 - \eta L|^k$ 来回震荡甚至发散；
- **具体数值反例**：设某两波段特征值分别为 $\sigma_1^2 = 1.0$、$\sigma_2^2 = 0.05$（条件数 $\kappa = 20$）。为防 $\sigma_1$ 方向发散，取安全步长 $\eta = 0.9$，则 $\sigma_2$ 方向每步残留系数为 $1 - 0.9 \times 0.05 = 0.955$——走完 $K=4$ 层后该方向残差仍剩 $0.955^4 \approx 83.2\%$，几乎没动！

</section>
<section data-tab="瓶颈 2：图像空间信息截断">

**核心机制**：在标准 MHF-Net / PGD 展开中，每个阶段的近端去噪网络内部把图像升维到 $C=64$ 通道提取边缘、纹理、多尺度上下文，但**阶段结束时必须用 `Conv(64 → B)` 强行压回 $B$ 通道图像 $Z^{(k)}$** 才能送入下一阶段的物理梯度步。

**信道容量算账（以 CAVE $B=31$ 为例）**：
- 阶段内部特征维度：$64 \times H \times W$；
- 阶段接口强行压缩：$31 \times H \times W$，且这 31 个通道必须严格代表物理反射率，**不能自由编码边缘方向、噪声方差估计或材质语义**；
- 后果：第 $k+1$ 阶段的去噪器被迫从零重新提取第 $k$ 阶段已经算好的浅层纹理特征，造成特征浪费与高频细节模糊。

</section>
<section data-tab="瓶颈 3：单尺度浅层去噪局限">

**核心机制**：简单 2 层 `3×3` ResBlock 的理论感受野仅 **$5 \times 5$ 像素**。

**具体场景反例**：
- 在 $r=8$ 下采样倍率下，**1 个 LR-HSI 低分像素就覆盖 $8 \times 8$ 个高分像素**；
- 仅靠 $5 \times 5$ 感受野的浅层去噪器，连“一个低分像素对应的完整邻域”都看全不了，更无法同时兼顾“大面积屋顶平滑去噪”与“细长道路跨像素连通锐化”。

</section>
</div>

---

#### 2. 升级一：HQS 闭式物理数据步（完整求导 + 3 波段手算例 + 交互沙盒）

##### 2.1 从半二次分裂（HQS）到可微闭式层
引入辅助变量 $V$ 将观测保真项与深度先验项解耦，第 $k$ 阶段交替求解：

$$
\begin{aligned}
Z^{(k)} &= \arg\min_{Z}\; \frac{1}{2}\|Y - Z\mathbf{B}S\|_F^2 + \frac{\lambda}{2}\|X - RZ\|_F^2 + \frac{\mu^{(k)}}{2}\|Z - V^{(k-1)}\|_F^2, \\[4pt]
V^{(k)} &= \operatorname{DenoiserNet}_{\theta^{(k)}}\!\bigl(Z^{(k)},\; \mu^{(k)}\bigr)
\end{aligned}
$$

为了在 PyTorch 前向传播中**避免构造不可承受的 $(B\cdot HW) \times (B\cdot HW)$ 巨型线性方程组**，工程上把数据步拆成**光谱闭式步**与**空间步（梯度步或 2D-FFT 闭式步）**交替执行：

1. **光谱闭式子问题逐项求导**：给定空间更新后的中间估计 $Z_{\text{sp}} \in \mathbb{R}^{B \times HW}$，求解
   $$
   \min_{Z}\; J(Z) = \frac{1}{2}\|X - RZ\|_F^2 + \frac{\mu^{(k)}}{2}\|Z - Z_{\text{sp}}\|_F^2
   $$
   对 $Z$ 求矩阵梯度并令其为 $0$：
   $$
   \nabla_Z J(Z) = R^\top (RZ - X) + \mu^{(k)}(Z - Z_{\text{sp}}) = 0
   \;\Longrightarrow\;
   \bigl(R^\top R + \mu^{(k)} I_B\bigr) Z = R^\top X + \mu^{(k)} Z_{\text{sp}}
   $$
   于是得到**逐像素共享、精确且可微的闭式解**：
   $$
   Z_{\text{closed}} = \Bigl(\underbrace{R^\top R + \mu^{(k)} I_B}_{B \times B\text{ 正定极小矩阵}}\Bigr)^{-1} \bigl(\underbrace{R^\top X + \mu^{(k)} Z_{\text{sp}}}_{B \times HW}\bigr)
   $$

2. **为什么 $R^\top R$ 必然奇异、为何必须保证 $\mu^{(k)} > 0$？**
   - 因为 $R \in \mathbb{R}^{b \times B}$ 且 $b \ll B$（如 $b=3, B=31$），所以 $\operatorname{rank}(R^\top R) \le b < B$——$R^\top R$ 至少有 $B - b$ 个特征值为 $0$，**直接求逆必然奇异爆炸**；
   - 加上 $\mu^{(k)} I_B$（$\mu^{(k)} > 0$）后，所有特征值整体平移 $+\mu^{(k)}$，矩阵严格正定可逆；
   - **复杂度算账**：对 $B=31$ 求逆仅需 $O(B^3) \approx 3\times 10^4$ 次浮点运算，且全图 $HW$ 个像素**共享同一个 $B\times B$ 逆矩阵**，在 GPU 上耗时几乎为 0（若利用 Woodbury 恒等式，甚至可进一步降到 $b \times b$ 如 $3\times 3$ 求逆！）。

3. **空间子问题的 2D-FFT 闭式解对照（USRNet / HySure 思路）**：
   - 若直接对空间域矩阵 $\mathbf{B}S$ 求逆，维度高达 $(HW) \times (HW)$（$64\times 64$ 图像就是 $4096\times 4096$，显存和 $O((HW)^3)$ 算力直接爆表）；
   - 当模糊核 $\mathbf{B}$ 满足循环边界假设时，可先按 Day 2/10 思路转到 2D 频域，将卷积变为逐点乘除，复杂度降至 $O(B \cdot HW \log(HW))$：
     $$
     \mathcal{F}(Z_{\text{sp}}) = \frac{\overline{\mathcal{F}(k)} \odot \mathcal{F}(Y_{\uparrow_0}) + \rho^{(k)} \mathcal{F}(V^{(k-1)})}{|\mathcal{F}(k)|^2 \downarrow_r + \rho^{(k)}}
     $$
   - **取舍判断**：循环边界 + 已知核时用 `torch.fft.rfft2 / irfft2` 闭式最快；面对真实非循环边界或未知退化核时，则改用下方 MoG-DCN 的可学习空间投影步。

<details class="il-fold">
<summary>展开手算实例：B=3, b=1 一步算透 HQS 光谱闭式解（含零空间零污染验证）</summary>

设高光谱有 $B=3$ 个波段、多光谱有 $b=1$ 个波段，SRF 矩阵仅覆盖前两个波段：
$$
R = \begin{bmatrix} 0.5 & 0.5 & 0 \end{bmatrix} \in \mathbb{R}^{1 \times 3}
$$
假设某像素真实光谱 $z^* = [0.8,\ 0.4,\ 0.2]^\top$，则多光谱观测值 $x = R z^* = 0.5\times 0.8 + 0.5\times 0.4 = 0.6$。当前空间步估计偏暗：$z_{\text{sp}} = [0.4,\ 0.2,\ 0.2]^\top$（此时 $R z_{\text{sp}} = 0.3$，光谱残差为 $-0.3$）。取惩罚权重 $\mu = 0.5$：

1. **构造正定矩阵并求逆**：
   $$
   R^\top R = \begin{bmatrix} 0.25 & 0.25 & 0 \\ 0.25 & 0.25 & 0 \\ 0 & 0 & 0 \end{bmatrix}
   \;\Longrightarrow\;
   A = R^\top R + 0.5 I_3 = \begin{bmatrix} 0.75 & 0.25 & 0 \\ 0.25 & 0.75 & 0 \\ 0 & 0 & 0.5 \end{bmatrix}
   $$
   特征值从 $(0.5, 0, 0)$ 变为 $(1.0, 0.5, 0.5)$，条件数 $\kappa(A) = 2.0$，解析逆为：
   $$
   A^{-1} = \begin{bmatrix} 1.5 & -0.5 & 0 \\ -0.5 & 1.5 & 0 \\ 0 & 0 & 2.0 \end{bmatrix}
   $$
2. **计算右端项与闭式解**：
   $$
   R^\top x + \mu z_{\text{sp}} = \begin{bmatrix} 0.3 \\ 0.3 \\ 0 \end{bmatrix} + 0.5\begin{bmatrix} 0.4 \\ 0.2 \\ 0.2 \end{bmatrix} = \begin{bmatrix} 0.5 \\ 0.4 \\ 0.1 \end{bmatrix}
   \;\Longrightarrow\;
   z_{\text{closed}} = A^{-1}\begin{bmatrix} 0.5 \\ 0.4 \\ 0.1 \end{bmatrix} = \begin{bmatrix} 0.55 \\ 0.35 \\ 0.20 \end{bmatrix}
   $$
3. **三条肉眼可见的物理性质**：
   - **精准收缩残差**：新投影 $R z_{\text{closed}} = 0.45$，残差从 $-0.30$ 精确缩为 $-0.15$（恰好乘以 $\frac{\mu}{\lambda_1+\mu} = \frac{0.5}{1.0} = 0.5$）；
   - **零空间零污染**：第 3 波段未被 MSI 覆盖（$R_{1,3}=0$），更新后 $z_{\text{closed},3} = 0.20$ **原封不动**，绝不会乱改未知波段；
   - **波段差值保持**：$z_{\text{closed},1} - z_{\text{closed},2} = 0.55 - 0.35 = 0.20$，与 $z_{\text{sp},1} - z_{\text{sp},2} = 0.20$ 完全一致——闭式解只在 $R$ 观测到的方向上拉齐均值，不破坏正交方向上的精细光谱差异！

</details>

##### 2.2 交互式参数沙盒：拖动 $\mu$ 与 $\eta$ 实时对比 PGD vs HQS 收敛性

```il-sim
{
  "title": "PGD 一阶步 vs HQS 光谱闭式步交互沙盒",
  "subtitle": "设主特征值 L=1.0：拖动 HQS 权重 μ、PGD 步长 η 与波段数 B，观察条件数、求逆算力与 8 阶段残差曲线",
  "params": [
    { "id": "mu", "label": "HQS 惩罚权重 μ", "min": 0.02, "max": 2.0, "step": 0.02, "value": 0.25 },
    { "id": "eta", "label": "PGD 一阶步长 η", "min": 0.1, "max": 2.1, "step": 0.05, "value": 0.65 },
    { "id": "B", "label": "高光谱波段数 B", "min": 8, "max": 128, "step": 1, "value": 31 }
  ],
  "metrics": [
    { "label": "矩阵条件数 κ(RᵀR+μI)", "expr": "(1 + mu) / mu", "precision": 1, "highlight": true },
    { "label": "HQS 单步残差收缩率", "expr": "mu / (1 + mu)", "precision": 3 },
    { "label": "PGD 单步收缩率 |1-η|", "expr": "abs(1 - eta)", "precision": 3 },
    { "label": "B×B 求逆量级 (B³)", "expr": "B^3 / 1000", "unit": "k FLOPs", "precision": 1 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "展开阶段 k",
    "yLabel": "归一化光谱残差",
    "xMin": 0,
    "xMax": 8,
    "steps": 16,
    "yMin": 0,
    "yMax": 1.3,
    "series": [
      { "label": "PGD 一阶步 |1-η|^k", "expr": "min(1.3, abs(1 - eta)^x)", "color": "#f59e0b" },
      { "label": "HQS 闭式步 (μ/(1+μ))^k", "expr": "(mu / (1 + mu))^x", "color": "#6366f1" }
    ]
  },
  "insights": [
    { "when": "eta >= 2.0", "text": "PGD 步长 η ≥ 2/L 突破稳定边界，一阶残差直接发散！而 HQS 闭式步依然稳健单调收敛。" },
    { "when": "mu < 0.06", "text": "μ 过小使条件数 κ 飙升（>17），虽然理论收缩极快，但反向传播通过线性求逆时梯度容易剧烈抖动。" },
    { "when": "eta < 0.3", "text": "PGD 步长过于保守，8 个阶段后残差仍居高不下；HQS 仅靠较小 μ 即可在前 2~3 阶段把残差压到极低。" },
    { "when": "mu >= 0.06", "text": "黄金工作区：HQS 条件数温和（反向传播平滑）且单步残差收缩显著，B=31 时求逆仅约 30k FLOPs。" }
  ]
}
```

---

#### 3. 升级二 & 三：MoG-DCN 架构拆解与跨阶段记忆流（交互分步张量追踪）

Dong 等人（*IEEE TNNLS* 2021）提出的 **MoG-DCN（Model-Guided Deep Convolutional Network）** 把深度展开推向了工程实用巅峰，其核心升级可归纳为两大支柱，配合现代展开网络的第三支柱（跨阶段隐藏记忆流）：

1. **模型引导投影（Model-Guided Projection，替代死板的解析逆）**：
   - 真实遥感图像往往不满足理想高斯模糊或周期边界。MoG-DCN 保留“计算观测残差 $\to$ 反投影更新”的物理骨架，但将空间退化算子 $\mathcal{D}_\downarrow$、上采样反投影算子 $\mathcal{D}_\uparrow$ 与光谱残差投影封装成**轻量可学习卷积/反卷积模块**，每阶段先算 $E_Y^{(k)} = \mathcal{D}_\downarrow(Z^{(k)}) - Y$ 与 $E_X^{(k)} = \mathcal{R}(Z^{(k)}) - X$，再将双路残差反投影叠加回高分估计 $Z^{(k+\frac{1}{2})}$。
2. **多尺度 U-Net + SE 通道注意力先验（替代浅层 ResBlock）**：
   - 将先验网络升级为带跳跃连接的 **多尺度编解码 U-Net**（瞬间把感受野扩大 4× 以上，覆盖完整下采样块）；
   - 在每个尺度的残差块中嵌入 **SE（Squeeze-and-Excitation）通道注意力**，先对特征 $F \in \mathbb{R}^{C\times H\times W}$ 做全局平均池化 $\operatorname{GAP}(F) \in \mathbb{R}^C$，再经两层瓶颈全连接输出波段/通道权重：
     $$
     s = \sigma\!\Bigl(W_2\,\operatorname{ReLU}\bigl(W_1 \operatorname{GAP}(F)\bigr)\Bigr) \in (0, 1)^C, \qquad \widetilde{F} = s \odot F
     $$
     物理直觉：不同高光谱波段的信噪比与边缘信息量差异极大，SE 让网络自适应放大高信噪比关键波段、抑制含噪波段。
3. **跨阶段隐藏特征记忆流（Cross-Stage Feature Memory）**：
   - 在相邻阶段之间开辟独立的高维特征高速通道 $H^{(k)} \in \mathbb{R}^{C \times H \times W}$：图像分支 $Z^{(k)}$ 严格过物理数据步保真，记忆分支 $H^{(k)}$ 绕过物理压缩直通下一阶段先验模块，与 $Z_{\text{closed}}$ 在通道维拼接汇合。

**交互式分步推演：以标准 CAVE patch（`N=1, B=31, b=3, H=64, W=64, r=4, C=64`）为例，点击逐步追踪单个展开阶段（Stage $k \to k+1$）的完整张量形状流**：

<div class="il-stepper" data-title="单阶段 HQS + MoG-DCN 记忆增强展开 · Tensor Shape Trace">
<section data-step="1. 阶段输入">

- **当前高分图像估计**：$Z^{(k)}$，形状 `[1, 31, 64, 64]`（Stage 0 为 `Y` 双线性上采样）；
- **上一阶段隐藏记忆流**：$H^{(k)}$，形状 `[1, 64, 64, 64]`（Stage 0 初始化为全 0 张量）；
- **双路观测输入**：LR-HSI `Y` 形状 `[1, 31, 16, 16]`，HR-MSI `X` 形状 `[1, 3, 64, 64]`，SRF `R` 形状 `[3, 31]`。

</section>
<section data-step="2. 空间退化残差步">

1. 将 $Z^{(k)}$（`[1, 31, 64, 64]`）送入空间退化算子 $\mathcal{D}_\downarrow$（已知核用 `avg_pool2d / conv2d`，MoG-DCN 用可学习步长卷积），得到预测低分图 `[1, 31, 16, 16]`；
2. 计算空间残差 $E_Y = \mathcal{D}_\downarrow(Z^{(k)}) - Y$，形状 `[1, 31, 16, 16]`；
3. 经精确伴随或可学习反投影 $\mathcal{D}_\uparrow$ 映回高分网格 `[1, 31, 64, 64]`，更新得 $Z_{\text{sp}} = Z^{(k)} - \eta^{(k)} \mathcal{D}_\uparrow(E_Y)$，形状保持 `[1, 31, 64, 64]`。

</section>
<section data-step="3. HQS 光谱闭式求逆">

1. 构造正定矩阵 $A = R^\top R + \mu^{(k)} I_{31}$，形状仅 `[31, 31]`（极小！）；
2. 计算右端项 `RHS = R^T X + mu_k * Z_sp`，形状 `[1, 31, 64, 64]`，展平空间维为 `[1, 31, 4096]`；
3. 调用 `torch.linalg.solve(A, RHS)` 一次性解出 4096 个像素的精确光谱闭式解，再 reshape 回 $Z_{\text{closed}}$，形状 `[1, 31, 64, 64]`。

> **工程细节**：优先用 `torch.linalg.solve(A, rhs)` 而非 `torch.linalg.inv(A) @ rhs`，数值精度更高、速度更快且梯度更稳定。

</section>
<section data-step="4. 记忆汇合 + 多尺度 U-Net / SE">

1. **打破图像空间瓶颈**：将 $Z_{\text{closed}}$（`[1, 31, 64, 64]`）与上一阶段隐藏记忆 $H^{(k)}$（`[1, 64, 64, 64]`）在通道维拼接为 `[1, 95, 64, 64]`；
2. **入口投影**：`Conv3x3(95 → 64)` 压缩回工作通道 `[1, 64, 64, 64]`；
3. **多尺度 U-Net + SE 先验**：下采样 `64×64 → 32×32 → 16×16` 扩大感受野覆盖完整 $r=4/8$ 低分像元，再经跳跃连接上采样回 `[1, 64, 64, 64]`，配合 SE 注意力按通道重标定权重，输出新记忆特征 $H^{(k+1)}$（`[1, 64, 64, 64]`）。

</section>
<section data-step="5. 残差输出与辅助监督">

1. **图像空间残差投影**：`Conv3x3(64 → 31)` 从 $H^{(k+1)}$ 预测高频残差 $\Delta Z^{(k)}$（`[1, 31, 64, 64]`）；
2. **阶段输出**：$Z^{(k+1)} = Z_{\text{closed}} + \Delta Z^{(k)}$（`[1, 31, 64, 64]`），与新记忆流 $H^{(k+1)}$（`[1, 64, 64, 64]`）并行送入下一阶段；
3. **多阶段辅助监督**：训练时对每个阶段 $Z^{(1)},\dots,Z^{(K)}$ 施加衰减权重 L1 损失 $\mathcal{L}_{\text{last}} + 0.1\sum_{k=1}^{K-1}\mathcal{L}_k$，防止深层展开梯度消失并保证逐层单调提分。

</section>
</div>

---

#### 4. 三代深度展开骨架决策级横评与工程避坑边界

| 展开骨架 | 物理数据步实现 | 跨阶段信息流 | 先验感受野与机制 | 适用场景判据 | 典型失效边界 / 工程坑 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PGD 展开（MHF-Net）** | 一阶空间 + 光谱梯度步 | 仅 $B$ 通道图像 $Z^{(k)}$ | 浅层 ResBlock（感受野小） | 显存极紧、快速验证展开基线 | 病态算子下收敛慢；阶段交界丢弃高维纹理 |
| **HQS 闭式展开（USRNet 风格）** | `linalg.solve` 光谱闭式 / `rfft2` 空间闭式 | 图像 $Z^{(k)}$ | 中等残差 / U-Net | **已知精确退化核（非盲）**，追求极致光谱保真 | $\mu^{(k)} \le 0$ 触发奇异报错；`rfft2` 依赖循环边界 |
| **MoG-DCN / 记忆增强展开** | 模型引导可学习投影 / HQS 闭式 | **$Z^{(k)}$ + 高维记忆流 $H^{(k)}$** | 多尺度 U-Net + SE 通道注意力 | **复杂纹理 / 真实未知退化**，追求 SOTA 精度 | 跨阶段记忆流拉长反传链，**短程训练易欠收敛**（见 2.2 节） |

**三条高频工程避坑**：
1. **用 `linalg.solve` 替代 `linalg.inv`**：虽然数学等价，但 `inv` 显式求逆再相乘会放大舍入误差；同时务必用 `mu_k = F.softplus(self.mu[k]) + 1e-3` 锁死正定下界。
2. **记忆流不是免费午餐**：隐藏流 $H^{(k)}$ 相当于在阶段维度上搭了一条类 RNN 的长程时间链，若训练步数不足或无残差门控，早期梯度噪声会被反复传递，反而拖慢 PSNR 爬升。
3. **全连接退化与真实场景边界**：无论是 HQS 闭式还是 MoG-DCN，只要在单一退化协议（固定 PSF/SRF）上监督训练，遇到跨传感器或未配准图像仍会性能下滑——这正是 Week 7–9 **盲融合与未配准融合**要攻克的硬骨头。

---

### 1.2 代码实践 / 实验现象

**实验目的**：用约 55 行 PyTorch 实现 **`HQSMemoryUnfoldingNet`**（包含可微的 $B\times B$ 光谱闭式求逆步与可选跨阶段隐藏记忆特征流 `h`），在固定 80 步短程 Adam 设定下开关 `use_memory=False / True`，重点观察**跨阶段记忆流对 `PSNR` 与 `SAM` 的分化影响**及逐阶段收敛轨迹。

```python
import os, sys, torch
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch.nn as nn
import torch.nn.functional as F

print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__}")
B, b, H, W, r = 16, 4, 32, 32, 4

# 1. 合成数据与双路物理退化算子
yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
tex = 0.35 + 0.25 * torch.sin(6 * torch.pi * xx) * torch.cos(6 * torch.pi * yy) + 0.20 * ((xx > 0.45) & (yy > 0.45)).float()
wl = torch.linspace(0, 1, B)
Z_gt = (tex[None] * (0.4 + 0.6 * torch.exp(-((wl[:, None, None] - 0.55) / 0.35) ** 2))).unsqueeze(0)
R = torch.stack([torch.exp(-((wl - (k + 0.5) / b) / 0.18) ** 2) for k in range(b)])
R = R / R.sum(dim=1, keepdim=True)
Y_lr = F.avg_pool2d(Z_gt, kernel_size=r, stride=r)
X_msi = torch.einsum("cb,bhw->chw", R, Z_gt[0]).unsqueeze(0)
spatial_down = lambda z: F.avg_pool2d(z, kernel_size=r, stride=r)
spatial_down_T = lambda y: F.interpolate(y, scale_factor=r, mode="nearest") / (r * r)

# 2. HQS 光谱闭式求逆步 + 可选跨阶段隐藏记忆流
class MemoryProxBlock(nn.Module):
    def __init__(self, B, hidden=24):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(B + hidden, hidden, 3, padding=1), nn.ReLU(inplace=True))
        self.mid = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(inplace=True))
        self.dec = nn.Conv2d(hidden, B, 3, padding=1)
    def forward(self, z, h_prev):
        h = self.enc(torch.cat([z, h_prev], dim=1))
        h = h + self.mid(h)
        return z + self.dec(h), h

class HQSMemoryUnfoldingNet(nn.Module):
    def __init__(self, B, K=4, hidden=24, use_memory=True):
        super().__init__()
        self.hidden, self.use_memory = hidden, use_memory
        self.eta = nn.ParameterList([nn.Parameter(torch.tensor(0.5)) for _ in range(K)])
        self.mu = nn.ParameterList([nn.Parameter(torch.tensor(0.5)) for _ in range(K)])
        self.proxs = nn.ModuleList([MemoryProxBlock(B, hidden) for _ in range(K)])

    def forward(self, Y, X, Rm):
        Z = F.interpolate(Y, scale_factor=r, mode="bilinear", align_corners=False)
        h = torch.zeros(Z.shape[0], self.hidden, Z.shape[2], Z.shape[3], device=Z.device)
        RtR, RtX, eyeB = Rm.t() @ Rm, torch.einsum("bc,nchw->nbhw", Rm.t(), X), torch.eye(Rm.shape[1], device=Z.device)
        stages = [Z]
        for k, prox in enumerate(self.proxs):
            Z_sp = Z - F.softplus(self.eta[k]) * spatial_down_T(spatial_down(Z) - Y)
            mu_k = F.softplus(self.mu[k]) + 1e-3
            inv_mat = torch.linalg.inv(RtR + mu_k * eyeB)                      # 生产环境建议改用 torch.linalg.solve
            Z_closed = torch.einsum("ij,njhw->nihw", inv_mat, RtX + mu_k * Z_sp)
            Z, h = prox(Z_closed, h if self.use_memory else torch.zeros_like(h))
            stages.append(Z)
        return stages

def calc_metrics(ref, est):
    psnr = float(10.0 * torch.log10(1.0 / torch.mean((ref - est) ** 2).clamp_min(1e-12)))
    r2, e2 = ref[0].reshape(B, -1), est[0].reshape(B, -1)
    sam = float(torch.rad2deg(torch.acos(((r2 * e2).sum(0) / (r2.norm(dim=0) * e2.norm(dim=0)).clamp_min(1e-12)).clamp(-1, 1)).mean()))
    return psnr, sam

for flag in (False, True):
    torch.manual_seed(17)
    model = HQSMemoryUnfoldingNet(B, K=4, hidden=24, use_memory=flag)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(80):
        opt.zero_grad(); stages = model(Y_lr, X_msi, R)
        loss = F.l1_loss(stages[-1], Z_gt) + 0.1 * sum(F.l1_loss(s, Z_gt) for s in stages[1:-1])
        loss.backward(); opt.step()
    with torch.no_grad():
        stages = model(Y_lr, X_msi, R)
        print(f"use_memory={str(flag):5s} -> PSNR={calc_metrics(Z_gt, stages[-1])[0]:.2f} dB | SAM={calc_metrics(Z_gt, stages[-1])[1]:.4f} deg | 逐层={[round(calc_metrics(Z_gt, s)[0], 2) for s in stages]}")
```

**实际运行结果**（本地环境：Python 3.13.9、PyTorch 2.13.0+cu126，参数量 `69,384`，相同 80 步短程 Adam）：

| 消融设定 | 最终 `PSNR` (dB) | 最终 `SAM` (°) | 逐阶段 PSNR 轨迹 `[Stage 0 → 4]` | 关键观察 |
| :--- | :---: | :---: | :--- | :--- |
| **HQS 光谱闭式步（无跨阶段记忆）** | **36.76** | 0.9843 | `[22.00, 24.29, 26.68, 28.93, 36.76]` | 80 步内收敛更直接，PSNR 更高 |
| **HQS 光谱闭式步（开跨阶段记忆）** | 34.14 | **0.8955** | `[22.00, 24.32, 26.62, 28.76, 34.14]` | **光谱角 `SAM` 更优（`-9.0%`）**，但因跨阶段长程梯度链，短程 80 步收敛偏慢 |

- **实验边界与明日衔接**：本脚本属于单场景机制验证（聚焦可微闭式光谱步与跨阶段记忆流的反向传播特性）；真实跨场景泛化对比将在明日（Day 18）的多场景独立训练集/测试集实验中完成，并接入 [hsi_vis.py](../hsi_msi_fusion/code/hsi_vis.py) 产出误差热力图与光谱曲线对比图。
- 实验指标 / 对比图路径：消融结果见上表；本次不生成图像。

---

#### 5. 交互式即时自测与费曼检验

```il-quiz
{
  "title": "Day 17 核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "在 HQS 光谱闭式步 Z_closed = (RᵀR + μI)⁻¹(RᵀX + μZ_sp) 中，为什么绝对不能让 μ = 0？",
      "options": [
        "因为 μ = 0 会导致网络无法使用 GPU 加速",
        "因为 R ∈ R^(b×B) 满足 b ≪ B，导致 RᵀR 必然秩亏奇异不可逆，必须加 μI (μ>0) 使其正定",
        "因为 μ = 0 会把卷积层退化成全连接层"
      ],
      "answer": 1,
      "explain": "RᵀR 的秩最多为 b（如 3 或 4），远小于波段数 B（如 31），存在至少 B-b 个零特征值；加 μI 后所有特征值平移 +μ，既保证严格正定可逆，又控制条件数稳定反向传播。"
    },
    {
      "q": "在我们的 3 波段手算例中（R = [0.5, 0.5, 0]），HQS 光谱闭式步对未被 MSI 覆盖的第 3 波段会产生什么影响？",
      "options": [
        "将其归零以消除噪声",
        "按前两波段的平均值覆盖第 3 波段",
        "完全保持原值不变（零空间零污染）"
      ],
      "answer": 2,
      "explain": "第 3 波段处于 R 的零空间中，RᵀR 对应行/列全为 0，闭式解第 3 分量退化为 (μ)⁻¹(μ z_sp,3) = z_sp,3，天然做到零污染保留。"
    },
    {
      "q": "为什么在 80 步短程训练实验中，开启跨阶段隐藏记忆流 H^(k) 后 PSNR 反而暂时低于无记忆版本，但 SAM 更优？",
      "options": [
        "记忆流会破坏物理闭式步的正确性",
        "跨阶段记忆流拉长了类似 RNN 的长程梯度反向传播链，短程步数下未充分收敛，但保留了更多跨波段语义上下文",
        "因为 hidden=24 比 B=16 小，发生了信息瓶颈"
      ],
      "answer": 1,
      "explain": "记忆流引入了阶段间的长程特征传递，在训练预算不足时更难一步到位压低像素均方误差，但高维上下文有助于保持光谱曲线形状（SAM 下降）；充分训练或加门控残差初始化后才能发挥完整威力。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **瓶颈与升级直觉**：相比昨日基础 PGD 展开（MHF-Net），**HQS 闭式数据步**、**MoG-DCN 多尺度 U-Net + SE** 和 **跨阶段特征记忆流**分别在解决哪一个量化瓶颈？
2. **闭式公式与工程算账**：不看笔记，从 $\min_Z \frac{1}{2}\|X - RZ\|_F^2 + \frac{\mu^{(k)}}{2}\|Z - Z_{\text{sp}}\|_F^2$ 一步步推出闭式解；说明为什么对光谱做矩阵求逆开销极小（$O(B^3)$），而对空间做矩阵求逆不可行、需改用 2D-FFT 或可学习投影。
3. **消融排查思维**：写自己论文的消融实验时，如果加上一个“理论上更强”的模块（如跨阶段记忆流）后某指标反降，你会按什么顺序排查（训练步数、学习率调度、门控初始化、还是独立测试集泛化）？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：① HQS 闭式步解决“病态条件数下一阶梯度锯齿震荡与慢收敛”；② MoG-DCN 多尺度 U-Net + SE 解决“浅层 3×3 卷积感受野小于 $r\times r$ 低分像元、无法自适应加权不同信噪比波段”，并用可学习投影兼容未知/非循环退化核；③ 跨阶段记忆流解决“阶段交界处将 64 通道强行压回 $B$ 通道图像导致的高维纹理丢弃”。
2. **第 2 题要点**：求导令 $\nabla_Z = R^\top(RZ - X) + \mu^{(k)}(Z - Z_{\text{sp}}) = 0$ 得 $(R^\top R + \mu^{(k)} I_B)Z = R^\top X + \mu^{(k)} Z_{\text{sp}}$。光谱矩阵仅 $B\times B$（如 $31\times 31$），全图共享一个逆矩阵仅需约 $30\text{k}$ FLOPs；空间矩阵是 $(HW)\times(HW)$（$64^2 = 4096$ 维），直接求逆 $O((HW)^3)$ 不可行，因此循环核用 2D-FFT $O(B\cdot HW\log(HW))$，非循环/未知核用可学习反投影。
3. **第 3 题要点**：标准排查顺序：① 先看训练 Loss 曲线判断是否**欠收敛**（延长步数/调大 lr 或加 Cosine 调度）；② 检查新分支的**初始化与梯度幅值**（给记忆流加零初始化门控 $\gamma\cdot H^{(k)}$，确保训练初期等价于基线）；③ 切换至**多场景独立测试集**看泛化差距，避免被单图过拟合指标误导。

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

---
date: 2026-12-27
week: Week 5
track: hsi-msi
secondaryTracks: [dl-math, nn-foundations]
type: study
topic: Day 30 - 高光谱融合损失函数设计全解与梯度平衡
summary: 系统推导 L1/L2/Charbonnier、1-cos 光谱损失、空谱梯度、FFT 频域与退化一致性损失，附梯度审计与消融实测。
tags: [HSI-MSI, 损失函数, Charbonnier, 光谱损失, 梯度平衡]
hasCards: false
status: draft
---

# 2026-12-27｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **损失函数决定了模型优化的“隐式先验”**：在相同网络结构与学习率调度下，把像素损失从 `L1` / `L2` 换成平滑的 **`Charbonnier`（$\epsilon=10^{-3}$）**，今日实测 `mPSNR` 分别提升 **`+3.28 dB`** / **`+2.12 dB`**（`29.38 / 30.54 → 32.66 dB`），`SAM` 同步压低 **`0.80°`**。
> 2. **直接把 `torch.acos(cos)` 当 SAM 损失是训练期定时炸弹**：当像素光谱夹角 $\theta \to 0.01^\circ$（$\cos\theta = 0.99999998$）时，float32 下 $\frac{-1}{\sqrt{1-c^2}}$ 与 $\sin\theta$ 触发 $\frac{0}{0}$ 奇点，实测直接爆出 **`NaN`**；即使加 `clamp` 也会产生零梯度死区。训练时必须改用平滑余弦光谱损失 **`1 - cos(θ)`**（梯度范数严格等于 $\sin\theta / \|\hat{z}\|_2$，零奇点、平滑衰减）。
> 3. **多损失组合的核心不是“堆数量”，而是“对齐梯度量级与避免梯度冲突”**：在 $32\times 32$ 分辨率下，`Cosine-SAM` 的梯度范数仅为 `L1` 的 **`0.13×`**（配 $\lambda=0.1$ 几乎失效），而 PyTorch 默认 `rfft2(..., norm="backward")` 的梯度范数是 `L1` 的 **`46.26×`**（放大 $\sqrt{HW}=32$ 倍）；频域损失必须使用 `norm="ortho"` 保持 Parseval 能量守恒，并按实测梯度范数标定权重。

**知识锚点与权威来源**：

| 前置依赖 | 今日核心攻坚 | 后续演进衔接 | 一手权威来源 |
| :--- | :--- | :--- | :--- |
| [Day 3 五大评价指标精推](./2026-11-30-hsi-msi-metrics.md)；[Day 15 ResTFNet 与 SSR-Net](./2026-12-12-restfnet-ssrnet-cnn.md)；[Day 24 FFT/DWT 双域融合](./2026-12-21-fft-dwt-dual-domain-fusion.md)；[Day 29 SOTA 复现审计](./2026-12-26-sota-repo-reproduction-guide.md) | 5 大类 HSI-MSI 融合损失函数的数学性质、数值奇点分析、梯度范数量级审计与多目标权重平衡 | Day 31–32 可复现消融实验与模块改进；阶段三无监督/零样本融合中的纯退化一致性损失 | Zhao et al. (*IEEE TCI* 2017, [arXiv:1511.08861](https://arxiv.org/abs/1511.08861))；Jiang et al. (*ICCV* 2021, [arXiv:2012.12821](https://arxiv.org/abs/2012.12821))；Zhang et al. (*IEEE TGRS* 2021, [SSR-Net](https://github.com/hw2hwei/SSRNET))；Chen et al. (*ICML* 2018, [arXiv:1711.02257](https://arxiv.org/abs/1711.02257)) |

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Loss Functions for Image Restoration with Neural Networks](https://arxiv.org/abs/1511.08861) | Zhao et al. / IEEE TCI 2017 | 图像复原损失函数奠基之作，系统对比 L1、L2 与结构相似性损失的梯度收敛特性 |
| 必读 | [Focal Frequency Loss for Image Reconstruction and Synthesis](https://arxiv.org/abs/2012.12821) | Jiang et al. / ICCV 2021 | 剖析神经网络“频谱偏置（Spectral Bias）”及频域加权损失的数学构造 |
| 选读 | [SSR-Net 官方开源仓库（空间/光谱边缘损失实现）](https://github.com/hw2hwei/SSRNET) | Zhang et al. / IEEE TGRS 2021 | 对照高光谱融合顶刊中空间边缘损失与光谱边缘损失的 PyTorch 源码写法 |
| 选读 | [GradNorm: Gradient Normalization for Adaptive Loss Balancing](https://arxiv.org/abs/1711.02257) | Chen et al. / ICML 2018 | 深入理解多任务/多损失训练中基于共享层梯度范数的动态配权机制 |
| 选读 | [PyTorch `torch.fft` 官方文档](https://pytorch.org/docs/stable/fft.html) | PyTorch Docs | 查阅 `rfft2` 中 `norm="backward" / "forward" / "ortho"` 的精确归一化因子与 Parseval 定理对应关系 |

</details>

---

#### 1. 问题动机与通俗直觉（Why & Intuition）

- **一句大白话类比**：训练高光谱融合网络就像**带一支乐队排练交响乐**——像素损失（L1/Charbonnier）管“整体音量准不准”，SAM 光谱损失管“每件乐器的音色对不对”，空谱梯度损失管“鼓点边缘清不清脆”，FFT 频域损失管“高频泛音丢没丢”，退化一致性损失管“录音棚回放和原始采样一不一致”。如果你直接把 5 项损失不看量级硬相加，就像给唢呐接了 46 倍功放（未归一化的 FFT 损失），而把小提琴调到 0.13 倍音量（未放大的 `1-cos` 损失），整场排练只会听见唢呐炸麦，其他声部全被淹没。
- **量化失效反例（来自今日本地实测）**：
  1. **数值炸裂反例**：在 [day30_loss_functions_and_grad_balance.py](../hsi_msi_fusion/code/day30_loss_functions_and_grad_balance.py) 实验 A 中，直接用 `torch.acos(cos_sim)` 求 SAM 损失，当预测光谱与真值夹角收敛到 **`0.01°`**（$\cos\theta = 0.99999998$）时，反向传播梯度直接变成 **`NaN`**，整个 batch 权重瞬间崩毁。
  2. **量级悬殊反例**：在实验 B 的 $32\times 32 \times 31$ 立方体同一残差下，各损失项反向传播梯度 L2 范数相差近 **800 倍**——`L2 (MSE)` 为 `0.000226`（`0.06×` L1）、`Cosine-SAM` 为 `0.000525`（`0.13×` L1）、`L1` 为 `0.003969`（`1.00×`），而默认 `FFT(norm="backward")` 高达 `0.183600`（**`46.26×`** L1）！如果到了 $256\times 256$ 分辨率，`FFT(backward)` 甚至会膨胀到 **`370×`** L1。

<div class="il-tabs" data-title="HSI-MSI 损失函数三大核心痛点拆解">
<section data-tab="痛点 1：L2 模糊 vs L1 零点抖动">

- **L2（MSE）**：误差平方 $e^2$ 对大离群值惩罚极重，但当残差降到 $e = 0.01$ 时，梯度 $2e = 0.02$ 迅速衰减（实测仅为 L1 梯度的 `0.06×`），模型倾向于输出局部均值以“讨巧”，导致建筑物边缘模糊、高频细节丢失。
- **L1（MAE）**：残差不管多小，梯度恒为 $\pm 1$，对细微边缘保持很强，但在 $e=0$ 处存在不可导尖点；当学习率略大时，像素值会在真值两侧反复跨越零点震荡（实验 C 中 L1 反比 Charbonnier 低 `3.28 dB`）。
- **破局**：**Charbonnier 损失** $\sqrt{e^2 + \epsilon^2}$ 在 $|e| \gg \epsilon$ 时表现如 L1，在 $|e| \ll \epsilon$ 时退化为光滑二次碗，兼顾锐利边缘与零点平滑收敛。

</section>
<section data-tab="痛点 2：像素准 ≠ 光谱形准">

- 像素损失（L1/L2/Charbonnier）把 $B$ 个波段视作相互独立的标量误差，对**光谱曲线的几何形状（方向）**不敏感。
- 举例：若暗地物真值光谱为 $[0.10, 0.20, 0.10]$，预测为 $[0.12, 0.18, 0.12]$，绝对误差仅 `0.02`（PSNR 高达 `34 dB`），但光谱夹角 SAM 却偏移了 **`8.13°`**，会导致下游地物分类/端元解混完全误判。
- 因此必须引入显式约束光谱向量夹角的 **`1 - cos(θ)` 光谱损失** 或 **一阶光谱差分损失**。

</section>
<section data-tab="痛点 3：神经网络的频谱偏置（Spectral Bias）">

- 深度网络在训练早期天然优先拟合低频平滑成分，对高频边缘与周期纹理收敛极慢（即 Rahaman 等人揭示的 *Spectral Bias*）。
- 单靠空域像素损失，高频误差能量占比极低，容易被低频大面积背景稀释；引入 **空谱一阶梯度损失**（高通差分算子）与 **2D-FFT 频域损失**（直接对齐所有频率分量的实部与虚部），可显著压低高频结构误差（实验 C 中 `GradMAE` 从 `0.026` 骤降至 `0.011`）。

</section>
</div>

---

#### 2. 核心原理与完整推导（What & How）

设预测 HR-HSI 立方体为 $\hat{Z} \in \mathbb{R}^{N \times B \times H \times W}$，真值为 $Z \in \mathbb{R}^{N \times B \times H \times W}$，单元素残差记为 $e = \hat{Z} - Z$，单像素光谱向量记为 $\hat{\mathbf{z}}_i, \mathbf{z}_i \in \mathbb{R}^{B}$。融合任务的总复合损失通常写为五大模块加权和：

$$
\mathcal{L}_{\text{total}} = \underbrace{\mathcal{L}_{\text{pix}}(\hat{Z}, Z)}_{\text{像素保真：Charbonnier}} + \lambda_{\text{sam}}\underbrace{\mathcal{L}_{\text{cos-SAM}}(\hat{Z}, Z)}_{\text{光谱形状：}1-\cos\theta} + \lambda_{\text{grad}}\underbrace{\mathcal{L}_{\text{grad}}(\hat{Z}, Z)}_{\text{空谱边缘一阶差分}} + \lambda_{\text{fft}}\underbrace{\mathcal{L}_{\text{FFT}}(\hat{Z}, Z)}_{\text{频域正交对齐}} + \lambda_{\text{deg}}\underbrace{\mathcal{L}_{\text{deg}}(\hat{Z}, Y, X)}_{\text{物理退化一致性}}
$$

##### 2.1 推导一：Charbonnier 损失的双区态导数分析
Charbonnier 损失定义为（通常取 $\epsilon = 10^{-3}$）：

$$
\mathcal{L}_{\text{Charb}}(e) = \sqrt{e^2 + \epsilon^2}
$$

对残差 $e$ 逐项求一阶导数与二阶导数：

$$
\frac{\partial \mathcal{L}_{\text{Charb}}}{\partial e} = \frac{e}{\sqrt{e^2 + \epsilon^2}}, \qquad \frac{\partial^2 \mathcal{L}_{\text{Charb}}}{\partial e^2} = \frac{\epsilon^2}{(e^2 + \epsilon^2)^{3/2}} > 0
$$

由此可严格看出两个工作区态：
1. **远零大残差区（$|e| \gg \epsilon$）**：$\sqrt{e^2 + \epsilon^2} \approx |e|$，故梯度 $\frac{e}{\sqrt{e^2+\epsilon^2}} \to \operatorname{sign}(e) \in \{-1, +1\}$，与 **L1 损失** 完全一致，对大异常值鲁棒且保持边缘锐度；
2. **近零细微残差区（$|e| \ll \epsilon$）**：$\sqrt{e^2 + \epsilon^2} \approx \epsilon + \frac{e^2}{2\epsilon}$，故梯度 $\approx \frac{e}{\epsilon}$ 线性衰减至 0，曲率恒为 $\frac{1}{\epsilon}$，与 **缩放后的 L2 损失** 一致，彻底消除 L1 在 0 点的不可导震荡。

##### 2.2 推导二：`acos` SAM 的数值奇点 vs `1 - cos` 的精确求导
记单像素余弦相似度为 $c(\hat{\mathbf{z}}) = \frac{\hat{\mathbf{z}}^\top \mathbf{z}}{\|\hat{\mathbf{z}}\|_2 \|\mathbf{z}\|_2} = \cos\theta$。先求 $c$ 对预测光谱向量 $\hat{\mathbf{z}} \in \mathbb{R}^B$ 的梯度：

$$
\nabla_{\hat{\mathbf{z}}} c = \frac{\mathbf{z}}{\|\hat{\mathbf{z}}\|_2 \|\mathbf{z}\|_2} - \frac{\hat{\mathbf{z}}^\top \mathbf{z}}{\|\hat{\mathbf{z}}\|_2^3 \|\mathbf{z}\|_2}\hat{\mathbf{z}} = \frac{1}{\|\hat{\mathbf{z}}\|_2}\left(\frac{\mathbf{z}}{\|\mathbf{z}\|_2} - c\,\frac{\hat{\mathbf{z}}}{\|\hat{\mathbf{z}}\|_2}\right)
$$

注意括号内向量是单位目标向量 $\mathbf{u} = \mathbf{z}/\|\mathbf{z}\|_2$ 在预测方向 $\hat{\mathbf{u}} = \hat{\mathbf{z}}/\|\hat{\mathbf{z}}\|_2$ 正交补上的投影，其模长满足：

$$
\|\mathbf{u} - c\,\hat{\mathbf{u}}\|_2 = \sqrt{\|\mathbf{u}\|_2^2 - 2c\,\mathbf{u}^\top\hat{\mathbf{u}} + c^2\|\hat{\mathbf{u}}\|_2^2} = \sqrt{1 - c^2} = \sin\theta
$$

因此 $\|\nabla_{\hat{\mathbf{z}}} c\|_2 = \frac{\sin\theta}{\|\hat{\mathbf{z}}\|_2}$。现在对比两种损失的反向传播：

1. **原始 `acos` 损失** $\mathcal{L}_{\text{acos}} = \arccos(c)$：
   $$
   \nabla_{\hat{\mathbf{z}}} \mathcal{L}_{\text{acos}} = \underbrace{-\frac{1}{\sqrt{1 - c^2}}}_{\to -\infty\text{ 当 }c\to 1} \cdot \underbrace{\nabla_{\hat{\mathbf{z}}} c}_{\text{模长 }\frac{\sin\theta}{\|\hat{\mathbf{z}}\|_2} \to 0}
   $$
   - **致命问题 1（$\frac{0}{0}$ 数值爆炸）**：数学上 $-\frac{1}{\sqrt{1-c^2}}$ 与 $\sin\theta$ 看似约掉，但在 float32 自动微分中二者分步计算！只要 $\theta \le 0.01^\circ$（float32 下 $c \approx 1.0$），$1 - c^2 = 0$，链式法则立即算出 `(-inf) * 0 = NaN`！
   - **致命问题 2（最优解附近不衰减）**：即使在 $\theta > 0.1^\circ$ 未爆 NaN 时，梯度模长恒为 $\frac{1}{\|\hat{\mathbf{z}}\|_2}$（不会随 $\theta \to 0$ 变小），而在 `clamp(1 - 1e-6)` 处梯度又突然截断为 `0`，造成零梯度死区。

2. **平滑余弦光谱损失** $\mathcal{L}_{\text{cos-SAM}} = 1 - c = 1 - \cos\theta \approx \frac{1}{2}\theta^2$（小角泰勒展开）：
   $$
   \nabla_{\hat{\mathbf{z}}} \mathcal{L}_{\text{cos-SAM}} = -\nabla_{\hat{\mathbf{z}}} c, \qquad \|\nabla_{\hat{\mathbf{z}}} \mathcal{L}_{\text{cos-SAM}}\|_2 = \frac{\sin\theta}{\|\hat{\mathbf{z}}\|_2} \xrightarrow{\theta \to 0} 0
   $$
   全程无需调用 `acos` 与平方根分母，无任何奇点，且在 $\theta \to 0$ 时梯度随 $\sin\theta$ 平滑归零，数值绝对稳定。

##### 2.3 推导三：2D-FFT 频域损失的 `norm="backward"` vs `norm="ortho"` 缩放陷阱
对于空间尺寸 $H \times W$ 的图像，PyTorch 默认 `torch.fft.rfft2(x, norm="backward")` 计算的是未归一化的前向 DFT：

$$
\mathcal{F}_{\text{backward}}(x)[u, v] = \sum_{h=0}^{H-1}\sum_{w=0}^{W-1} x[h, w] e^{-j2\pi(uh/H + vw/W)}
$$

由二维 **Parseval 定理**：

$$
\|\mathcal{F}_{\text{backward}}(\hat{Z}) - \mathcal{F}_{\text{backward}}(Z)\|_F = \sqrt{HW}\,\|\hat{Z} - Z\|_F
$$

而采用正交归一化 `norm="ortho"`（即前向和逆向均乘 $\frac{1}{\sqrt{HW}}$）后：

$$
\|\mathcal{F}_{\text{ortho}}(\hat{Z}) - \mathcal{F}_{\text{ortho}}(Z)\|_F = \|\hat{Z} - Z\|_F
$$

**直接结论**：使用默认 `norm="backward"` 会使频域损失值与梯度范数随图像分辨率线性放大 $\sqrt{HW}$ 倍——在 $32\times 32$ 时放大 **$32\times$**（今日实验 B 实测 `0.183600 / 0.005738 = 32.00×`！），在 $256\times 256$ 训练时则直接放大 **$256\times$**，导致你在小图上调好的 $\lambda_{\text{fft}}$ 换到大图直接失衡。

##### 2.4 其余两类核心损失定义
- **空谱一阶梯度损失**（如 SSR-Net）：
  $$
  \mathcal{L}_{\text{grad}} = \frac{1}{2}\bigl(\|\nabla_x \hat{Z} - \nabla_x Z\|_1 + \|\nabla_y \hat{Z} - \nabla_y Z\|_1\bigr) + \|\nabla_\lambda \hat{Z} - \nabla_\lambda Z\|_1
  $$
  其中 $\nabla_\lambda Z = Z[:, 1:] - Z[:, :-1]$ 约束相邻波段的反射率斜率连续性。
- **物理退化一致性损失**（监督正则 / 无监督主损失）：
  $$
  \mathcal{L}_{\text{deg}}(\hat{Z}, Y, X) = \|\hat{Z}\mathbf{B}S - Y\|_1 + \|R\hat{Z} - X\|_1
  $$
  直接把观测物理模型 $Y = Z\mathbf{B}S, X = RZ$ 嵌入反向传播，保证重建结果在物理退化投影后与真实观测严格一致。

**核心符号、维度与工程口径对照表**：

| 符号（本仓库统一） | 对应 PyTorch 算子 / 记号 | 张量维度 / 形状 | 物理或工程含义 |
| :--- | :---: | :---: | :--- |
| $\hat{Z}, Z$ | `pred, target` | `[N, B, H, W]` | 预测与真值 HR-HSI 立方体 |
| $\epsilon$ | `eps=1e-3` | 标量 | Charbonnier 零点平滑半径（划分 L1/L2 过渡区） |
| $c(\hat{\mathbf{z}}_i)$ | `cos_sim` | `[N, H, W]` | 逐像素 $B$ 维光谱向量余弦相似度 |
| $\nabla_x, \nabla_y, \nabla_\lambda$ | 沿 `W / H / B` 轴一阶差分 | `[N, B, H, W-1]` 等 | 空间高频边缘与光谱曲线斜率算子 |
| $\mathcal{F}_{\text{ortho}}$ | `torch.fft.rfft2(..., norm="ortho")` | `[N, B, H, W//2+1]`（复数） | 正交归一化 2D 实数快速傅里叶变换 |
| $\mathbf{B}S, R$ | `degrade_spatial / einsum` | PSF `[k,k]` / SRF `[b,B]` | 空间模糊下采样与光谱响应投影算子 |

<details class="il-fold">
<summary>展开微型数值手算例：用 B=3 像素向量算通 acos vs 1-cos 梯度与 Charbonnier 平滑区</summary>

设单像素真值光谱 $\mathbf{z} = [1, 0, 0]^\top$，预测光谱为单位向量 $\hat{\mathbf{z}} = [\cos\theta, \sin\theta, 0]^\top$：

1. **取小夹角 $\theta = 0.01^\circ \approx 1.745 \times 10^{-4}\text{ rad}$**：
   - 精确余弦值：$c = \cos\theta \approx 1 - \frac{\theta^2}{2} \approx 0.9999999848$。
   - **float32 精度截断**：float32 有效位数约 7 位小数（机器精度 $\approx 1.19\times 10^{-7}$），因此 `1 - c^2` 在 float32 下直接下溢为 **`0.0`**！
   - **`raw acos` 反向传播**：$\frac{-1}{\sqrt{0}} \times 0 = (-\infty) \times 0 \implies \mathbf{\text{NaN}}$（实验 A 第 5 行实测印证）。
   - **`1 - cos` 反向传播**：$\nabla_{\hat{\mathbf{z}}}(1 - c) = -\bigl([1,0,0] - \cos\theta[\cos\theta, \sin\theta, 0]\bigr) = [-\sin^2\theta, \sin\theta\cos\theta, 0]$，模长严格等于 $\sin\theta \approx \mathbf{0.000175}$（实验 A 实测 `0.0002`），零奇点且平滑趋零！

2. **Charbonnier ($\epsilon = 10^{-3}$) 两个工作区手算**：
   - 大残差 $e = 0.05$（边缘处）：$\frac{e}{\sqrt{e^2 + \epsilon^2}} = \frac{0.05}{\sqrt{0.0025 + 10^{-6}}} = \mathbf{0.9998} \approx 1.0$（几乎等同 L1 锐利梯度）。
   - 小残差 $e = 0.0002$（平滑背景处）：$\frac{e}{\sqrt{e^2 + \epsilon^2}} = \frac{0.0002}{\sqrt{4\times 10^{-8} + 10^{-6}}} = \mathbf{0.1961}$（梯度自动衰减 5 倍，避免像 L1 那样在真值附近反复震荡）。

</details>

---

#### 3. 架构 / 算法流程全追踪与设计取舍（Pipeline & Design Choices）

<div class="il-stepper" data-title="多目标复合损失前向计算与梯度平衡全流程追踪（N=4, B=31, H=W=32）">
<section data-step="1. 网络前向输出与物理域检查">

- 融合网络接收 LR-HSI `Y [4, 31, 8, 8]` 与 HR-MSI `X [4, 4, 32, 32]`，输出预测立方体 `pred [4, 31, 32, 32]`。
- **注意**：训练阶段**不要**对 `pred` 做硬 `clamp(0, 1)` 再算损失，否则超出 `[0, 1]` 范围的像素梯度会直接被截断为 0；只在验证/推理阶段做 `clamp(0, 1)`。

</section>
<section data-step="2. 五路损失前向张量形状追踪">

- **Charbonnier**：`(pred - gt)` 保持 `[4, 31, 32, 32]` → 逐元素开方均值 → 标量 $\mathcal{L}_{\text{Charb}}$。
- **Cosine-SAM**：沿 `dim=1`（波段维）做点积与 L2 范数（分母加 `eps=1e-8` 防全零暗像素除零）→ `[4, 32, 32]` → `mean(1 - cos)` → 标量 $\mathcal{L}_{\text{cos-SAM}}$。
- **空谱梯度**：空间差分得 `[4, 31, 32, 31]` 与 `[4, 31, 31, 32]`，光谱差分得 `[4, 30, 32, 32]` → 各自 L1 求和 → 标量 $\mathcal{L}_{\text{grad}}$。
- **FFT 频域**：`torch.fft.rfft2(pred, norm="ortho")` 得复数张量 `[4, 31, 32, 17]` → 分别取 `.real` 与 `.imag` 做 L1 均值 → 标量 $\mathcal{L}_{\text{FFT}}$。
- **退化一致性**：空间分组卷积+步长下采样得 `y_hat [4, 31, 8, 8]`，光谱 `einsum` 得 `x_hat [4, 4, 32, 32]` → 与观测 `Y, X` 做 L1 → 标量 $\mathcal{L}_{\text{deg}}$。

</section>
<section data-step="3. 梯度范数量级审计（标定 λ 的黄金一步）">

- 切忌拍脑袋按“Loss 标量大小”定权重！正确做法是在训练第 1 个 batch 上，分别对每个子损失 $\mathcal{L}_k$ 单独调用 `autograd.grad(L_k, pred)`，统计 $\|\nabla_{\hat{Z}} \mathcal{L}_k\|_2$。
- 目标原则：让主损失（如 Charbonnier）贡献 **60%–75%** 的梯度范数，各辅助损失按任务需求贡献 **10%–25%**，避免某一项以 `46×` 淹没全局，或以 `0.01×` 沦为摆设。

</section>
<section data-step="4. 复合反向传播与梯度冲突控制">

- 汇总 $\mathcal{L}_{\text{total}} = \sum_k \lambda_k \mathcal{L}_k$ 后执行 `loss.backward()`。
- 紧接调用 `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` 防止早期频域/边缘高频尖刺梯度破坏 Adam 二阶矩估计，再执行 `optimizer.step()` 与 Cosine LR 退火。

</section>
</div>

**关键设计取舍（Design Choices）**：
1. **为什么 `FFT` 损失要对实部 `.real` 和虚部 `.imag` 分别算 L1，而不是直接用 `torch.abs(fp - ft)`？**
   - 复数模长 $|a + jb| = \sqrt{a^2 + b^2}$ 在 $a = b = 0$（完美对齐频率点）处的导数分母 $\sqrt{a^2 + b^2} = 0$，在 PyTorch 自动微分中容易诱发 `NaN`；拆成 `|fp.real - ft.real| + |fp.imag - ft.imag|`（或 Charbonnier 形式 $\sqrt{\Delta a^2 + \Delta b^2 + \epsilon^2}$）同时约束振幅谱与相位谱，且完全规避零点除零。
2. **为什么不能“无脑把 5 个损失全堆上去”？**
   - 今日实验 C 清晰印证：在轻量 3 层 CNN 上，单纯 `Charbonnier` 达到 `32.66 dB`，而硬塞 5 项损失的 `Full Balanced` 反而降到 `31.33 dB`。原因是小容量网络在多目标之间存在**梯度方向冲突（Gradient Conflict）**：当你已有精准的真值监督时，引入过多弱相关辅助项会分散参数更新预算。**工程铁律**：以 `Charbonnier` 为稳健底座，每次只加 **1 个针对当前误差短板的辅助项**（如 SAM 偏高加 `1-cos`，高频模糊加 `FFT(ortho)`），用控制变量消融决定去留！

---

#### 4. 动态参数直觉实验（交互滑块沙盒）

```il-sim
{
  "title": "Charbonnier 平滑区与 SAM 梯度稳定性交互沙盒",
  "subtitle": "拖动平滑系数 ε、光谱夹角 θ 与分辨率边长 N，实时对比 L1/L2/Charbonnier 梯度曲线与 FFT 缩放倍率",
  "params": [
    { "id": "eps", "label": "Charbonnier ε (×1e-3)", "min": 0.2, "max": 10.0, "step": 0.2, "value": 1.0 },
    { "id": "theta", "label": "光谱夹角 θ (度)", "min": 0.05, "max": 30.0, "step": 0.05, "value": 2.0 },
    { "id": "res", "label": "图像边长 H=W", "min": 32, "max": 256, "step": 32, "value": 64 }
  ],
  "metrics": [
    { "label": "1-cos 梯度模长 sin(θ)", "expr": "sin(theta * pi / 180)", "precision": 4, "highlight": true },
    { "label": "acos 链式分母放大 1/sin(θ)", "expr": "1 / sin(theta * pi / 180)", "precision": 1 },
    { "label": "FFT(backward) 相对 ortho 放大", "expr": "res", "precision": 0 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "像素残差 |e| (×1e-2)",
    "yLabel": "像素损失梯度幅值 |∂L/∂e|",
    "xMin": 0,
    "xMax": 5,
    "steps": 40,
    "yMin": 0,
    "yMax": 1.15,
    "series": [
      { "label": "Charbonnier 梯度", "expr": "(x * 0.01) / sqrt((x * 0.01)^2 + (eps * 0.001)^2)", "color": "#6366f1" },
      { "label": "L1 梯度 (恒为 1)", "expr": "1.0", "color": "#f59e0b" },
      { "label": "L2 梯度 (2|e|, 已放大 5× 便于观察)", "expr": "min(1.15, 10 * x * 0.01)", "color": "#10b981" }
    ]
  },
  "insights": [
    { "when": "theta < 0.2", "text": "高危数值区：acos 分母 1/sin(θ) 已突破 286×，float32 下极易溢出为 NaN；1-cos 梯度平滑收敛至 0，绝对安全。" },
    { "when": "eps > 5.0", "text": "Charbonnier 平滑半径 ε 偏大（>0.005），在小残差区退化为类 L2 行为，边缘锐度会略有下降。" },
    { "when": "res >= 128", "text": "高分辨率警示：H=W>=128 时，若忘写 FFT norm='ortho'，频域梯度将被放大 128~256 倍，彻底淹没像素损失！" },
    { "when": "res < 128", "text": "黄金工作区：ε=1e-3 兼顾 L1 边缘锐度与零点平滑；请始终使用 1-cos 光谱损失与 norm='ortho' 频域损失。" }
  ]
}
```

---

#### 5. 决策级横向对比、工程避坑与前沿伏笔

| 对比维度 | `L2 (MSE)` | `L1 / Charbonnier` | `Cosine-SAM (1-cos)` | `空谱一阶梯度损失` | `FFT 频域损失 (ortho)` | `物理退化一致性损失` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **核心物理/几何目标** | 最小化均方能量（直接对齐 PSNR） | 像素级绝对保真（Charbonnier 消零点尖点） | 强制光谱曲线几何方向一致 | 对齐空间高频边缘与波段间斜率 | 全局对齐全频段振幅与相位，破除频谱偏置 | 强制重建结果满足 $Y=\hat{Z}\mathbf{B}S, X=R\hat{Z}$ |
| **梯度行为（实测相对 L1）** | 极弱（`0.06×`），小残差易停滞 | 稳定（`0.98×`），大误差不爆炸 | 偏弱（`0.13×`），随 $\sin\theta$ 平滑归零 | 偏强（`2.60×`），对边缘敏感 | 温和（`1.45×`；**`backward` 为 `46.26×`!**） | 温和（`1.54×`），低频与光谱通道耦合 |
| **最适用场景判据** | 仅作传统对照基线或与感知损失混用 | **所有监督融合任务的首选主损失** | 地物光谱保真要求高、SAM 指标落后时 | 遥感建筑/道路锐利边界易糊、相邻波段抖动时 | 存在周期纹理、高频细节丢失或网格伪影时 | 深度展开辅助正则；**无监督/零样本唯一主损失** |
| **典型失效边界** | 严重过平滑，边缘发虚 | 对光谱整体微小偏色不敏感 | 尺度缩放不变（$2\mathbf{z}$ 与 $\mathbf{z}$ 损失为 0），不可单独用 | 对输入噪声极其敏感，含噪数据会放大噪声 | 忘设 `norm="ortho"` 会随分辨率暴涨 | 盲融合中若 PSF/SRF 估计失配，会反向误导网络 |

**高频工程避坑对照（❌ 常见踩坑 → ✅ 正确做法）**：
1. **SAM 损失数值爆炸**：❌ 直接写 `torch.acos((p*t).sum(1) / (p.norm*t.norm))` → ✅ 训练一律用 **`1 - cos(θ)`**（并在分母加 `eps=1e-8` 防全零黑像素除零）；`acos` 仅用于 `torch.no_grad()` 验证指标计算。
2. **FFT 频域损失分辨率失衡**：❌ 直接调用 `torch.fft.rfft2(pred)`（默认 `norm="backward"`）并沿用小图权重 → ✅ 强制显式传入 **`norm="ortho"`**，且对 `.real` 与 `.imag` 分别算 L1/Charbonnier，避免复数模长零点求导奇点。
3. **只看 Loss 标量大小拍脑袋调 $\lambda$**：❌ 看到 `Cosine-SAM` 标量只有 `0.0015` 却还配 `λ=0.01`，或者看到 `Grad` 标量 `0.039` 就配 `λ=1.0` → ✅ 先跑 1 个 batch 的**梯度范数审计**，按 $\|\nabla_{\hat{Z}}\mathcal{L}_k\|_2$ 比例标定初始权重，再做单变量消融微调。
4. **把退化一致性损失当监督主损失**：❌ 在已知真值训练时给 $\mathcal{L}_{\text{deg}}$ 过大权重（$\lambda_{\text{deg}} \ge 1.0$），或使用与数据集生成方式不一致的 PSF/边界填充（如 `constant` vs `reflect`） → ✅ 监督训练时 $\mathcal{L}_{\text{deg}}$ 仅作轻量正则（$\lambda \le 0.1$），且必须复用与数据生成完全一致的 PSF/SRF 算子（可结合 Day 16 伴随算子断言核对）。

**前沿延展 / 课题创新伏笔**：今日系统拆解的 5 大损失中，前 4 类均强依赖 HR-HSI 真值 $Z$；而在真实星载场景（如 GF-5、PRISMA）中根本不存在 $Z$，此时**物理退化一致性损失 $\mathcal{L}_{\text{deg}}$** 将从“辅助配角”跃升为阶段三（Week 7–8）**无监督 / 零样本融合（DIP / ZSL）** 的核心驱动力——同时如何防止网络在 $\mathcal{L}_{\text{deg}}$ 下过拟合观测噪声或陷入零空间幻觉，正是后续盲融合与零样本研究的切入点。

---

### 1.2 代码实践 / 实验现象

**实验目的**：通过独立脚本 [day30_loss_functions_and_grad_balance.py](../hsi_msi_fusion/code/day30_loss_functions_and_grad_balance.py) 精准验证三项核心机制——① `raw acos` vs `clamped acos` vs `1-cos` 的微角梯度稳定性；② 7 类损失项在相同残差下的 Loss 标量与梯度 L2 范数量级差异（重点量化 `FFT norm="backward"` 的 $\sqrt{HW}$ 放大坑）；③ 固定随机种子与余弦退火下 6 组损失配置的跨场景消融。

核心模块化损失函数实现（完整可运行脚本见仓库 `hsi_msi_fusion/code/day30_loss_functions_and_grad_balance.py`）：

```python
import torch
import torch.nn.functional as F

def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = pred - target
    return torch.mean(torch.sqrt(diff * diff + eps * eps))

def cosine_sam_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # 用 1 - cos(theta) 替代 acos，彻底规避 cos->1 处的 0/0 NaN 与死区
    dot = (pred * target).sum(dim=1)
    norm_p = torch.sqrt((pred * pred).sum(dim=1) + eps)
    norm_t = torch.sqrt((target * target).sum(dim=1) + eps)
    return torch.mean(1.0 - dot / (norm_p * norm_t))

def fft_frequency_loss(pred: torch.Tensor, target: torch.Tensor, norm: str = "ortho") -> torch.Tensor:
    # 强制使用 norm="ortho" 维持 Parseval 能量守恒，并对实/虚部分别求 L1 防复数零点不可导
    fp = torch.fft.rfft2(pred, norm=norm)
    ft = torch.fft.rfft2(target, norm=norm)
    return torch.mean(torch.abs(fp.real - ft.real) + torch.abs(fp.imag - ft.imag))
```

**实际运行结果**（本地 Conda `thesis_baseline` 环境，CPU 实测，固定随机种子）：

#### 实验 A：SAM 光谱损失微角梯度稳定性（单位向量测试）

| 夹角 $\theta$ (deg) | $\cos\theta$ | `raw acos` 梯度范数 | `clamp(1-1e-6) acos` 梯度范数 | `1 - cos` 梯度范数（推荐） |
| :---: | :---: | :---: | :---: | :---: |
| `30.00°` | `0.86602540` | `1.0000` | `1.0000` | `0.5000` |
| `5.00°` | `0.99619470` | `1.0000` | `1.0000` | `0.0872` |
| `1.00°` | `0.99984770` | `1.0000` | `1.0000` | `0.0175` |
| `0.10°` | `0.99999848` | `1.0110`（精度抖动） | `1.0110` | `0.0017` |
| `0.01°` | `0.99999998` | **`NaN`（直接炸裂）** | **`0.0000`（死区截断）** | **`0.0002`（平滑衰减）** |
| `0.00°` | `1.00000000` | **`NaN`** | `0.0000` | `0.0000` |

#### 实验 B：同一残差状态下 7 类损失项 Loss 值与梯度范数审计（$H=W=32, B=31$）

| Loss 项 | Loss 标量值 | 梯度范数 $\|\nabla_{\hat{Z}}\mathcal{L}\|_2$ | 相对 L1 梯度倍率 | 工程解读 |
| :--- | :---: | :---: | :---: | :--- |
| `L1` | `0.021815` | `0.003969` | `1.00×` | 基准参考 |
| `L2 (MSE)` | `0.000812` | `0.000226` | **`0.06×`** | 残差小后梯度衰减 17 倍，细纹理收敛慢 |
| `Charbonnier (1e-3)` | `0.021886` | `0.003871` | `0.98×` | 远零等同 L1，近零自动平滑 |
| `Cosine-SAM (1-cos)` | `0.001575` | `0.000525` | **`0.13×`** | 梯度偏弱，需配 $\lambda \ge 1.0$ 才显效 |
| `Spatial+Spectral Grad` | `0.039319` | `0.010326` | `2.60×` | 高频敏感，通常取 $\lambda \in [0.05, 0.2]$ |
| `FFT L1 (norm="ortho")` | `0.026320` | `0.005738` | `1.45×` | 跨分辨率量级恒定，推荐标准写法 |
| `FFT L1 (norm="backward")` | `0.842250` | `0.183600` | **`46.26×`** | 精确放大 $\sqrt{HW}=32$ 倍，严重失衡！ |
| `Degrad Consistency` | `0.025115` | `0.006125` | `1.54×` | 与像素损失同量级，监督训练宜取小权重 |

#### 实验 C：轻量融合网络（6 训 2 测，350 步 + Cosine LR）6 组损失消融实测

| 损失配置 | `mPSNR (dB)` ↑ | `SAM (deg)` ↓ | `ERGAS` ↓ | `GradMAE` ↓ | 关键现象解读 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `1. L2 Only (MSE)` | `30.54` | `2.909` | `3.033` | `0.02612` | 边缘模糊，`GradMAE` 偏高 |
| `2. L1 Only` | `29.38` | `3.080` | `3.223` | `0.02885` | `lr=4e-3` 下零点不可导引发震荡，反低于 L2 |
| `3. Charbonnier (1e-3)` | **`32.66`** | **`2.278`** | **`2.471`** | `0.01839` | 全面碾压 L1（`+3.28 dB`）与 L2（`+2.12 dB`） |
| `4. Charb + 1.5*SAM` | `32.02` | `2.337` | `2.540` | `0.02081` | 小网络上额外目标引入轻微梯度竞争 |
| `5. Full Balanced (5 项全堆)` | `31.33` | `2.468` | `2.727` | `0.02092` | **反直觉警示**：小容量模型堆 5 损失引发梯度冲突 |
| `6. Charb + FFT(backward)` | **`36.35`** | **`1.840`** | **`2.125`** | **`0.01143`** | Adam 尺度不变性使该组近似纯 FFT 监督，极契合本实验周期+锐边频域稀疏场景 |

- **深度分析实验 C 的反直觉现象**：
  1. `Charbonnier` 相对 `L1` 暴涨 `+3.28 dB`，直观证明了“消去零点不可导尖点”在较大学习率下的巨大收益；
  2. `Full Balanced` 堆满 5 项损失反而掉到 `31.33 dB`，打破“损失越多指标必然越高”的迷思——对于仅有 3 层卷积的小容量网络，5 个目标的梯度方向难以同时满足，导致相互掣肘；
  3. `Charb + FFT(backward)` 飙升至 `36.35 dB`，是因为 Adam 优化器会按二阶矩自动归一化全局梯度尺度（该组实质等价于 `98% FFT L1 + 2% Charbonnier`），而合成数据包含锐利几何边缘与正弦周期纹理，在 2D 频域高度稀疏，因此 FFT 损失直接命中了该数据集的最优结构先验！这也再次说明：**选损失必须先诊断数据和模型的误差频谱，而不是盲目套公式**。
- **实验边界**：本实验使用 8 景 $32\times 32\times 31$ 合成多端元无噪立方体与 3 层轻量 CNN；在真实高噪遥感数据（如 PaviaU / WorldView）和大容量 Transformer/Unfolding 模型上，过强的高频 FFT 或空间梯度权重可能拟合传感器噪声，需在 Day 31–32 的真实数据集消融中重新标定权重上限。

---

#### 6. 交互式即时自测与费曼闭卷检验

```il-quiz
{
  "title": "今日核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "【直觉辨析】在训练 HSI-MSI 融合网络时，为什么推荐用 (1 - cos θ) 替代直接调用 torch.acos(cos θ) 作为光谱损失？",
      "options": [
        "因为 1 - cos θ 的计算速度比 acos 快 100 倍",
        "因为 acos 在 cos θ → 1 时链式法则触发 0/0 数值奇点极易产生 NaN，加 clamp 又会制造零梯度死区；而 1 - cos θ 全程平滑无奇点且梯度随 sin θ 归零",
        "因为 1 - cos θ 对像素亮度缩放敏感，能同时替代 L1 损失"
      ],
      "answer": 1,
      "explain": "raw acos 的导数包含 -1/sqrt(1-c^2)，在 float32 下只要夹角小于 0.01° 就直接爆 NaN；1-cos 梯度模长为 sin(theta)/||z_hat||，无奇点且最优解附近平滑衰减。注意余弦损失同样是尺度不变的，不能替代像素损失。"
    },
    {
      "q": "【公式/维度】对 H×W 图像调用 torch.fft.rfft2(pred)（默认 norm='backward'）计算频域损失时，其梯度 L2 范数相对正交归一化 norm='ortho' 会放大多少倍？",
      "options": [
        "放大 sqrt(H*W) 倍（例如 32×32 放大 32 倍，256×256 放大 256 倍）",
        "放大 H*W 倍",
        "完全相同，norm 参数不影响梯度大小"
      ],
      "answer": 0,
      "explain": "由二维 Parseval 定理，norm='backward' 下前向 DFT 能量放大 HW 倍，对应 L2 范数与梯度范数放大 sqrt(HW) 倍；使用 norm='ortho' 可保证跨分辨率量级恒定。"
    },
    {
      "q": "【工程踩坑】当你给融合网络同时加上 Charbonnier、Cosine-SAM、空谱梯度、FFT 与退化一致性共 5 项损失，却发现验证集 PSNR 比只用 Charbonnier 还低，最合理的排查第一步是什么？",
      "options": [
        "把学习率提高 10 倍强行冲过去",
        "单独审计每个子损失的梯度范数 ||∇L_k||_2，检查是否存在量级淹没（如 FFT backward）或小模型下的多目标梯度冲突，退回单主损失逐项做控制变量消融",
        "直接把预测结果 pred.clamp(0, 1) 放进损失函数里再训练"
      ],
      "answer": 1,
      "explain": "多损失掉点通常是梯度量级失衡或方向冲突导致的；应先审计各子项梯度范数并从稳健单主损失出发逐项增量消融。训练时硬 clamp 会截断越界像素梯度，反而恶化收敛。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **通俗直觉**：如果向不懂高光谱的同学解释“为什么只用 L2（MSE）训练出来的融合图既糊又偏色，而换成 Charbonnier + 光谱/频域约束就会变清”，你会用什么类比？
2. **公式 / 机制推导**：不看笔记，推导出 $\mathcal{L}_{\text{Charb}}(e)=\sqrt{e^2+\epsilon^2}$ 在 $|e|\gg\epsilon$ 与 $|e|\ll\epsilon$ 两个区态的梯度表现，并解释为什么 `raw acos` 在 $\theta \to 0$ 时数学上梯度为 1 却在 float32 反向传播中爆出 `NaN`。
3. **边界与工程权衡**：结合今日实验 C 的反直觉结果，说明为什么“多损失不是越多越好”，以及在你的课题中你会如何制定损失函数消融策略？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：L2 对小误差惩罚呈平方级衰减，为了偷懒会输出周围像素的平均值导致边缘发糊；同时逐波段独立算像素差不关心光谱曲线的整体几何朝向，暗地物微小误差即可导致很大光谱角偏移。Charbonnier 在大误差区保锐利、小误差区平滑不震荡，再配合 `1-cos` 锁死光谱形状与 `FFT(ortho)` 补齐高频细节。
2. **第 2 题要点**：Charbonnier 一阶导为 $e/\sqrt{e^2+\epsilon^2}$：大残差趋近 $\operatorname{sign}(e)$（类 L1），小残差趋近 $e/\epsilon$（类 L2 无尖点）。`raw acos` 反向传播将 $-\frac{1}{\sqrt{1-c^2}}$ 与 $\nabla c$（模长 $\sin\theta$）分步相乘，float32 下 $\theta \le 0.01^\circ$ 时 $1-c^2$ 下溢为 `0.0`，触发 `(-inf) * 0 = NaN`。
3. **第 3 题要点**：多损失存在两个核心风险——一是未做梯度范数对齐导致的量级淹没（如 `FFT backward` 放大 $\sqrt{HW}$ 倍，`Cosine-SAM` 仅 `0.13×`），二是模型容量有限或目标重叠引发的梯度方向冲突。工程上应以 `Charbonnier` 为基准，先做 1-batch 梯度范数审计，再按当前短板指标每次仅增 1 项做严格控制变量消融。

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

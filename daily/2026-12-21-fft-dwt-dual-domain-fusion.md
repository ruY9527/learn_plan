---
date: 2026-12-21
week: Week 4
track: hsi-msi
secondaryTracks: [dl-math, nn-foundations]
type: study
topic: Day 24 - 频域与小波双域视角（FFT / DWT Dual-Domain Fusion）
summary: 拆解 2D-FFT 振幅相位交互、2D Haar DWT 四子带高频注入，打通频域双域模块与 HQS 深度展开近端融合。
tags: [HSI-MSI, FFT, DWT, 频域融合, 双域网络]
hasCards: false
status: draft
---

# 2026-12-21｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **2D-FFT 是 $O(HW\log HW)$ 的天然全局感受野引擎**：由卷积定理，频域上每一个复数频点都由整张图像的所有像素加权求和而来；将复数谱拆成**振幅谱（纹理强度/对比度）**与**相位谱（空间几何位置）**分离交互，用极轻量的 `1×1` 卷积即可实现全图级长程建模，实测在 `64×64, C=32` 上仅需 **`2.76 ms`**。
> 2. **2D Haar DWT 实现零信息损失的“空间-频率”局部解耦**：与池化/步长卷积丢弃高频不同，正交归一化 Haar 小波把 $[B, C, H, W]$ 无损拆为低频基底 `LL`（由 LR-HSI 主导光谱）与三个方向高频细节 `LH / HL / HH`（由 HR-MSI 注入锐利边缘），满足 **Parseval 能量严格守恒**（实测重构误差 `2.38e-07`、能量差 `0.00e+00`）。
> 3. **双域块嵌入 HQS 深度展开 = 物理保真与全局多尺度先验的终极拼图**：在 Day 17 的 HQS 深度展开框架中，数据步用物理退化方程闭式求解，近端去噪步用**「空域窗口/卷积 + FFT 全局振幅相位 + DWT 高频注入」**双域先验替代普通 U-Net（如 `U2Net / DFormer / Fourmer` 思路），兼顾全局一致性、局部边缘锐度与跨尺度泛化。

**知识锚点与权威来源**：

| 前置依赖 | 今日核心攻坚 | 后续演进衔接 | 一手权威来源 |
| :--- | :--- | :--- | :--- |
| [Day 2 PSF 与 2D-FFT 对角化](./2026-11-29-psf-fft-srf.md)；[Day 17 HQS 闭式展开](./2026-12-14-deep-unfolding-hqs-mogdcn.md)；[Day 23 跨模态窗口交叉注意力](./2026-12-20-cross-modal-window-attention-hsrnet-interactformer.md) | 2D-FFT 振幅/相位分离调制、2D Haar DWT 四子带无损分解与高频注入、频域/Transformer 嵌入 HQS 近端步 | Day 25 CNN vs Deep Unfolding vs Transformer 显存/FLOPs 实测；Day 30 频域 FFT 损失函数设计 | Chi et al. (*NeurIPS* 2020) *Fast Fourier Convolution (FFC)*；Zhou et al. (*CVPR* 2022 / *TPAMI* 2023) *Spatial-Frequency Information Integration for Pansharpening / Fourmer*；Mallat (*IEEE TPAMI* 1989) *A Theory for Multiresolution Signal Decomposition* |

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [MIMO-SST（含小波高频 WHF 损失）](https://github.com/Freelancefangjian/MIMO-SST) | IEEE TGRS / GitHub | 查看小波域高频损失如何显式约束边缘与纹理恢复 |
| 必读 | [AWD-Net：自适应小波双分支融合](https://github.com/330162016/AWD-Net) | GitHub | 参考 DWT 分解与空间-光谱双分支协同设计 |
| 选读 | [AEWFNet：小波域卷积融合网络](https://github.com/LRuiRui517/AEWFNet) | GitHub | 观察自适应增强与小波域卷积的轻量化组合 |
| 选读 | [SciPy fft2 官方文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.fft2.html) | SciPy Docs | 复核二维 FFT 实现、正交归一化与实数谱对称性 |
| 选读 | [Hyperspectral-Image-Super-Resolution-Benchmark](https://github.com/junjun-jiang/Hyperspectral-Image-Super-Resolution-Benchmark) | Junjun Jiang / GitHub | 定位频域/小波双域网络在整体方法谱系中的位置 |

</details>

---

#### 1. 问题动机与通俗直觉（Why & Intuition）

- **一句大白话类比**：在空域直接做融合，就像**在嘈杂的菜市场里同时分辨大提琴的低音旋律和小提琴的高频泛音**——所有频率混在同一个像素网格里，普通 $3\times 3$ 卷积只能听见身边 1 米内的声音；而 **2D-FFT** 相当于打开一台**全局频谱均衡器**（把整张图的能量按频率高低摊开，还把“音量大小=振幅”和“节拍位置=相位”分开调），**2D-DWT（离散小波变换）**则像一套**四分频无损音响**（把图像无损拆成低频底色 `LL` + 横向边缘 `LH` + 纵向边缘 `HL` + 对角细节 `HH`），让 **LR-HSI 专心稳住低频光谱底色、HR-MSI 精准补齐三路高频边缘**。
- **量化失效反例（两类空域直觉在频域的“照妖镜”）**：
  1. **为什么不能只对齐振幅、忽视相位？** 在下方经典振幅-相位互换实测中，把图 B 的振幅谱与图 A 的相位谱拼在一起做逆变换，重建图与原图 A 的皮尔逊相关系数高达 **`0.8040`**（与图 B 仅 `0.3036`）！这量化证明：**相位谱承载了图像绝大部分空间几何与边缘位置信息**，若融合网络把 HR-MSI 的清晰相位揉碎了，振幅再准也会出现严重结构错位。
  2. **为什么双三次上采样 LR-HSI 救不回高频？** 对含精细纹理的 `64×64` 高分场景做 $4\times$ 模糊下采样再双三次上采样，经 Haar DWT 分解后发现：HR 原图的高频子带（`LH+HL+HH`）能量占比为 **`4.761%`**，而 4× 退化 LR 上采样后暴跌至 **`1.119%`**（**高频信息损失 4.3 倍**）——必须依靠 HR-MSI 的高频子带定向注入才能填平这道物理鸿沟。

<div class="il-tabs" data-title="频域与小波双域融合三大核心辨析">
<section data-tab="辨析 1：FFT 全局频域 vs DWT 局部时频域">

- **2D-FFT 的长板与短板**：每个频点 $(u, v)$ 聚合全图所有像素，**天然具备全图全局感受野**且复杂度仅 $O(HW\log HW)$；但它的基函数（正弦/余弦波）在空间上无限延伸，**完全丧失空间局部定位能力**——图像左上角一个噪声点会污染整个频谱。
- **2D-DWT 的长板与短板**：小波基函数在空间与频率上**同时局部化**，拆出的 `LH/HL/HH` 依然保留精确的 $(y, x)$ 空间坐标，能精准指出“哪里有水平屋顶边缘、哪里有垂直道路”；且可作为**零信息损失的下采样算子**替代 `Stride=2 Conv` 或 `MaxPool`。
- **双域协同**：FFT 负责全局结构与光照/光谱分布一致，DWT 负责局部方向性高频边缘无损注入。

</section>
<section data-tab="辨析 2：复数谱实部/虚部直接卷积 vs 振幅/相位分离调制">

- **实部/虚部直接拼通道（Real/Imag Concat）**：实现最简单、无 `atan2` 数值风险，但实部与虚部在物理意义上强耦合，难以显式区分“增强纹理对比度”还是“对齐边缘位置”。
- **振幅/相位分离调制（Amp/Phase Decoupling）**：显式拆出 $A(u,v) = \sqrt{\text{Re}^2+\text{Im}^2+\epsilon}$ 与 $\Phi(u,v) = \operatorname{atan2}(\text{Im}, \text{Re}+\epsilon)$ 分别用独立分支交互，物理可解释性强（可让 HR-MSI 重点引导相位对齐与高频振幅增强），但必须加 $\epsilon=10^{-8}$ 防零点梯度异常并注意相位 $2\pi$ 周期性（推荐残差式微小相位调制）。

</section>
<section data-tab="辨析 3：如何把双域块嵌入 HQS 深度展开近端步？">

- **回顾 Day 17 HQS 展开**：第 $k$ 阶段交替执行两步：
  1. **物理数据保真步**：$Z^{(k)} = \arg\min_Z \frac{1}{2}\|Y-Z\mathbf{B}S\|_F^2 + \frac{\lambda_m}{2}\|X-RZ\|_F^2 + \frac{\mu^{(k)}}{2}\|Z - V^{(k-1)}\|_F^2$（闭式求逆 / 2D-FFT 精确求解）；
  2. **双域神经近端步**：$V^{(k)} = \operatorname{Prox}_{\theta_k}\bigl(Z^{(k)}, X, H^{(k-1)}\bigr)$。
- **双域赋能机制**：把普通 U-Net 近端器升级为**「DWT 无损下采样编码器 + FFT 振幅相位全局瓶颈块 + 跨模态高频跳跃连接 + IDWT 无损上采样」**，既严守物理观测退化方程，又消除了传统 U-Net 下采样丢高频和卷积视野窄的两大顽疾。

</section>
</div>

---

#### 2. 核心原理与完整推导（What & How）

##### 2.1 2D-FFT 实数对称压缩（`rfft2`）与振幅-相位极坐标分解
对于实值特征图 $X \in \mathbb{R}^{H\times W}$，正交归一化 2D 离散傅里叶变换为：

$$
\mathcal{F}(X)[u, v] = \frac{1}{\sqrt{HW}}\sum_{y=0}^{H-1}\sum_{x=0}^{W-1} X[y, x]\, e^{-j 2\pi \left(\frac{uy}{H} + \frac{vx}{W}\right)} = \mathcal{R}[u, v] + j\,\mathcal{I}[u, v]
$$

由于 $X$ 为实数，其频谱满足**共轭对称性** $\mathcal{F}[H-u, W-v] = \overline{\mathcal{F}[u, v]}$，因此 PyTorch 的 `torch.fft.rfft2` 只需存储一半频谱，输出复数张量形状为 $\left[B, C, H, \lfloor W/2 \rfloor + 1\right]$，显存与算力直接减半。将其转入极坐标形式：

$$
\underbrace{\mathcal{A}[u, v]}_{\text{振幅谱（能量/纹理强度）}} = \sqrt{\mathcal{R}^2 + \mathcal{I}^2 + \epsilon}, \qquad \underbrace{\Phi[u, v]}_{\text{相位谱（空间几何位置）}} = \operatorname{atan2}\bigl(\mathcal{I},\, \mathcal{R} + \epsilon\bigr)
$$

经双模态独立调制网络 $g_A(\cdot), g_\Phi(\cdot)$ 融合后，重建复数频谱并逆变换回空域：

$$
\hat{\mathcal{A}} = \mathcal{A}_H + g_A([\mathcal{A}_H, \mathcal{A}_M]), \qquad \hat{\Phi} = \Phi_H + g_\Phi([\Phi_H, \Phi_M]), \qquad \hat{X} = \mathcal{F}^{-1}\!\Bigl(\hat{\mathcal{A}}\cos\hat{\Phi} + j\,\hat{\mathcal{A}}\sin\hat{\Phi}\Bigr)
$$

##### 2.2 正交 2D Haar DWT 的矩阵推导与 Parseval 能量守恒证明
1D 正交 Haar 变换由低通滤波器 $h_L = \frac{1}{\sqrt{2}}[1, 1]$ 与高通滤波器 $h_H = \frac{1}{\sqrt{2}}[1, -1]$ 构成（满足 $\|h_L\|_2 = \|h_H\|_2 = 1$ 且 $h_L \perp h_H$）。将其沿行、列做二维张量积（Kronecker 积），对任意 $2\times 2$ 局部像素块 $\begin{bmatrix} a & b \\ c & d \end{bmatrix}$，2D Haar DWT 等价于左乘 $4\times 4$ **正交矩阵 $W_{\text{Haar}}$**：

$$
\begin{bmatrix} LL \\ LH \\ HL \\ HH \end{bmatrix} = \underbrace{\frac{1}{2}\begin{bmatrix} 1 & 1 & 1 & 1 \\ 1 & 1 & -1 & -1 \\ 1 & -1 & 1 & -1 \\ 1 & -1 & -1 & 1 \end{bmatrix}}_{W_{\text{Haar}}} \begin{bmatrix} a \\ b \\ c \\ d \end{bmatrix}
$$

**核心数学性质证明（仅 2 行）**：
1. **严格正交与对称自逆**：直接验证 $W_{\text{Haar}}^\top = W_{\text{Haar}}$ 且 $W_{\text{Haar}}^\top W_{\text{Haar}} = \frac{1}{4}\cdot 4 I_4 = I_4 \implies \mathbf{W_{\text{Haar}}^{-1} = W_{\text{Haar}}}$！因此 IDWT 与 DWT 形式完全一致，可实现**零信息损失的完美重构**。
2. **Parseval 能量严格守恒**：对任意向量 $\mathbf{x} = [a, b, c, d]^\top$，
   $$
   LL^2 + LH^2 + HL^2 + HH^2 = \|W_{\text{Haar}}\mathbf{x}\|_2^2 = \mathbf{x}^\top (W_{\text{Haar}}^\top W_{\text{Haar}}) \mathbf{x} = \|\mathbf{x}\|_2^2 = a^2 + b^2 + c^2 + d^2
   $$
   四路子带能量之和严格等于原图总能量，**1 bit 空间/高频信息都不会在降采样中丢失**！

**核心符号与维度对照表**：

| 符号 / 算子 | 输入形状 | 输出形状 | 物理或工程含义 |
| :--- | :---: | :---: | :--- |
| `rfft2(x, norm="ortho")` | $[B, C, H, W]$ | $[B, C, H, \lfloor W/2 \rfloor+1]$ | 实数正交 2D-FFT，节省一半复数频谱存储 |
| `irfft2(spec, s=(H, W))` | $[B, C, H, \lfloor W/2 \rfloor+1]$ | $[B, C, H, W]$ | **必须传 `s=(H, W)`**，否则奇数 $W$ 会静默掉 1 列 |
| `haar_dwt2d(x)` | $[B, C, H, W]$ | $4 \times [B, C, H/2, W/2]$ | 无损分解为 `LL`（低频）+ `LH/HL/HH`（三向高频） |
| `haar_idwt2d(LL,LH,HL,HH)` | $4 \times [B, C, H/2, W/2]$ | $[B, C, H, W]$ | 零参数无损逆重构，可替代 `ConvTranspose2d` 消除棋盘格 |

<details class="il-fold">
<summary>展开微型数值手算例：2×2 垂直边缘块经 Haar DWT 分解、能量守恒与完美重构</summary>

设一个代表“左侧亮、右侧暗”清晰垂直边缘的 $2\times 2$ 像素块：
$$
X = \begin{bmatrix} a & b \\ c & d \end{bmatrix} = \begin{bmatrix} 4 & 0 \\ 4 & 0 \end{bmatrix}
$$
原块总能量：$\|X\|_F^2 = 4^2 + 0^2 + 4^2 + 0^2 = \mathbf{32}$。

1. **正变换（Haar DWT，系数 $0.5$）**：
   - 低频近似 $LL = 0.5\times(4 + 0 + 4 + 0) = \mathbf{4}$；
   - 水平边缘（垂直差分）$LH = 0.5\times(4 + 0 - 4 - 0) = \mathbf{0}$；
   - 垂直边缘（水平差分）$HL = 0.5\times(4 - 0 + 4 - 0) = \mathbf{4}$；
   - 对角纹理 $HH = 0.5\times(4 - 0 - 4 + 0) = \mathbf{0}$。
2. **核验 Parseval 能量守恒**：
   - 子带总能量 $= LL^2 + LH^2 + HL^2 + HH^2 = 4^2 + 0^2 + 4^2 + 0^2 = \mathbf{32} = \|X\|_F^2$（严格相等！）；
   - 而且 100% 的高频能量精准集中在 **`HL`（垂直边缘通道）**，`LH` 与 `HH` 严格为 0，方向解耦极其干净！
3. **逆变换（Haar IDWT）**：
   - $\hat{a} = 0.5(4+0+4+0) = 4,\; \hat{b} = 0.5(4+0-4-0) = 0,\; \hat{c} = 0.5(4-0+4-0) = 4,\; \hat{d} = 0.5(4-0-4+0) = 0 \implies \hat{X} = X$，误差严格为 `0`。

</details>

---

#### 3. 架构 / 算法流程全追踪与设计取舍（Pipeline & Design Choices）

下面追踪一次完整的 **「HQS 深度展开阶段内的 FFT + DWT 双域近端块」**在 `[1, 32, 64, 64]` 输入上的 **Tensor Shape Trace**：

<div class="il-stepper" data-title="双域近端块（FFT 振幅相位 + DWT 高频注入）5 步全追踪">
<section data-step="1. 接收 HQS 物理数据步输出与 HR-MSI 特征">

输入当前展开阶段物理保真步输出 `hsi_feat: [1, 32, 64, 64]` 与对齐的 HR-MSI 特征 `msi_feat: [1, 32, 64, 64]`：
- 若边长为奇数（如 `63×63`），DWT 分支先做 `F.pad(..., (0, W%2, 0, H%2), mode="reflect")` 补齐至偶数 `64×64`，FFT 分支直接原尺寸进入 `rfft2`。

</section>
<section data-step="2. FFT 分支：rfft2 极坐标解耦与全局频域调制">

对两路特征分别执行 `torch.fft.rfft2(..., norm="ortho")`：
- 频谱张量形状：`[1, 32, 64, 33]`（复数类型 `complex64`，宽度由 `64` 压缩为 `64//2 + 1 = 33`）；
- 安全提取 `amp_h, amp_m` 与 `pha_h, pha_m`（均为实数 `[1, 32, 64, 33]`），分别经 `1×1 Conv → GELU → 1×1 Conv` 做残差式跨模态调制，再 `torch.complex(amp*cos, amp*sin)` 经 `irfft2(..., s=(H, W), norm="ortho")` 还原回 `[1, 32, 64, 64]`。

</section>
<section data-step="3. DWT 分支：Haar 四子带无损分解">

对 `hsi_feat` 与 `msi_feat` 分别执行 `haar_dwt2d`：
- 每路拆出 4 个半分辨率子带：`LL, LH, HL, HH`，各自形状均为 `[1, 32, 32, 32]`；
- 总元素量 $4 \times 32 \times 32 \times 32 = 131{,}072$，与原图 $32 \times 64 \times 64$ 完全一致，**零信息损失**。

</section>
<section data-step="4. 高低频分治融合与 IDWT 无损重构">

- **低频基底分支（保光谱）**：拼接 `[LL_h, LL_m]` → `[1, 64, 32, 32]`，经轻量 `3×3 Conv` 残差微调 `LL_h`，避免破坏 LR-HSI 低频光谱辐射定标；
- **高频细节分支（注边缘）**：拼接三向高频 `[LH, HL, HH]`（每路 `[1, 96, 32, 32]`，双模态 `[1, 192, 32, 32]`），由 HR-MSI 高频引导生成残差高频细节，经 `haar_idwt2d` 还原回 `[1, 32, 64, 64]`（奇数尺寸切片 `[:, :, :H, :W]`）。

</section>
<section data-step="5. 双域特征门控汇聚输出至下一展开阶段">

将 FFT 全局频域输出与 DWT 局部多尺度输出拼接后经 `1×1` 卷积融合，残差回加至 `hsi_feat`，作为近端步输出 $V^{(k)}$ 送入第 $k+1$ 阶段的 HQS 物理闭式数据步。

</section>
</div>

**关键设计取舍（Design Choices）**：
1. **为什么在频域振幅/相位分支里只用 `1×1` 卷积，而不用 `3×3` 卷积？**
   - 频域里相邻两个频点 $(u, v)$ 与 $(u+1, v)$ 代表的是**全图不同空间频率的全局基波**，并不存在空域那样的平移局部相关性；在频域用 `1×1` 卷积做跨通道/跨模态逐频点调制，参数量少 9 倍、且不会错误混淆低频直流分量（DC）与相邻高频分量。
2. **为什么推荐用 `Haar DWT / IDWT` 替代 U-Net 里的 `Stride=2 Conv` 与 `ConvTranspose2d`？**
   - `Stride=2` 卷积本质是有损下采样，高频边缘在浅层就会混叠丢失；`ConvTranspose2d` 则极易产生棋盘格伪影。用正交 `Haar DWT / IDWT` 做上下采样零参数、可逆无损，还能把高频 `LH/HL/HH` 显式暴露出来给 HR-MSI 引导。

---

#### 4. 动态参数直觉实验（交互滑块沙盒）

拖动下方滑块，调节 **图像边长 $H$**、**空间下采样倍率 $r$** 与 **高频保留权重 $\alpha$**，直观对比「全局空间自注意力 $O(H^4)$」、「2D-FFT 频域模块 $O(H^2\log H)$」与「2D-DWT 小波模块 $O(H^2)$」的复杂度伸缩，以及 4×/8× 退化下高频能量缺失与注入补偿比例：

```il-sim
{
  "title": "FFT / DWT 双域复杂度与高频退化补偿交互沙盒",
  "subtitle": "拖动图像边长 H、下采样倍率 r 与通道数 C，实时对比 FFT/DWT vs 空间 MSA 算力倍率与高频缺失占比",
  "params": [
    { "id": "H", "label": "图像边长 H (= W)", "min": 32, "max": 256, "step": 32, "value": 64 },
    { "id": "C", "label": "特征通道数 C", "min": 16, "max": 128, "step": 16, "value": 32 },
    { "id": "r", "label": "空间下采样倍率 r", "min": 2, "max": 16, "step": 2, "value": 4 }
  ],
  "metrics": [
    { "label": "FFT 模块估算 MACs (M)", "expr": "(H * H * C * (log2(H) + 2 * C)) / 1000000", "precision": 2, "highlight": true },
    { "label": "相对全局空间 MSA 提速比", "expr": "(2 * (H^4) * C) / max(1, H * H * C * (log2(H) + 2 * C))", "precision": 1 },
    { "label": "LR-HSI 截止频率占比 (1/r² %)", "expr": "100 / (r * r)", "precision": 2 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "图像边长 x (H = W)",
    "yLabel": "单层运算量 (百万 MACs)",
    "xMin": 32,
    "xMax": 128,
    "steps": 12,
    "yMin": 0,
    "yMax": 200,
    "series": [
      { "label": "全局空间 MSA (M)", "expr": "min(200, 2 * (x^4) * C / 1000000)", "color": "#f59e0b" },
      { "label": "2D-FFT 双域调制块 (M)", "expr": "min(200, (x * x * C * (log2(x) + 2 * C)) / 1000000)", "color": "#4f46e5" },
      { "label": "2D-DWT 四子带卷积块 (M)", "expr": "min(200, (x * x * 1.5 * C * C) / 1000000)", "color": "#059669" }
    ]
  },
  "insights": [
    { "when": "r >= 8", "text": "超高倍率区（r≥8）：LR-HSI 仅保留了不足 1.6% 的低频面积，超过 98% 的二维频谱高频区完全依赖 HR-MSI 通过 DWT/FFT 注入补全！" },
    { "when": "H >= 128", "text": "高分辨率区（H≥128）：全局空间 MSA 早已呈 H^4 爆表，而 FFT 与 DWT 仍稳稳保持近线性像素增长，且 FFT 拥有全图全局感受野。" },
    { "when": "C >= 96", "text": "高通道区（C≥96）：FFT 内部 1×1 调制（O(C^2)）成为主要耗时项，可配合分组卷积或低秩瓶颈压缩进一步提速。" },
    { "when": "H < 128", "text": "常规融合甜点区：FFT 负责全图低/中频结构一致，DWT 负责三向高频无损注入，单层耗时均在 3 ms 量级。" }
  ]
}
```

---

#### 5. 决策级横向对比、工程避坑与前沿伏笔

| 对比维度 | 1. 纯空域 CNN (`ResTFNet`) | 2. 局部窗口 Transformer (`SW-CrossAttn`) | 3. 2D-FFT 频域模块 (`FFC / Fourmer`) | 4. 2D Haar DWT 小波模块 |
| :--- | :--- | :--- | :--- | :--- |
| **感受野与定位特性** | 局部空域（$3\times 3$），定位准 | 局部窗口 → 叠层扩至全局 | **单层即全图全局感受野**，无局部定位 | **空间-频率双局部化**，精准分方向 |
| **计算复杂度** | $O(HW C^2)$ | $O(HW M^2 C)$ | **$O(HW C \log(HW) + HW C^2)$** | **$O(HW C^2)$（零参数无损升降采样）** |
| **高频保持能力** | 中（步长下采样易混叠） | 中（注意力偏低通） | 高（可显式增强高频振幅与对齐相位） | **极强（`LH/HL/HH` 显式无损隔离）** |
| **最适用场景判据** | 浅层特征提取与局部锐化 | 大尺度跨模态结构检索 | 嵌入 HQS 近端步做全局一致性与去周期伪影 | 替代 U-Net 池化/反卷积、定向高频注入 |
| **典型失效边界** | 长程纹理建模弱 | 非 $M$ 整除需 Padding + Mask 缓存 | 周期边界假设（边缘跳变易产生振铃）；需 `s=(H,W)` | 奇数边长需先 `reflect` 补 1 像素再裁剪 |

**高频工程避坑对照（❌ 常见踩坑 → ✅ 正确做法）**：
1. **`irfft2` 忘记传 `s=(H, W)` 导致奇数宽图像静默丢 1 列**：❌ 写 `torch.fft.irfft2(torch.fft.rfft2(x))` 在 `64×64` 训练集一切正常，测试遇 `63×63` 直接静默输出 `(1, 16, 63, 62)` 触发残差相加报错 → ✅ **任何时候调用 `irfft2` 都必须显式传入 `s=(H, W)`**！
2. **忘记统一 `norm="ortho"` 导致频谱幅值随图像尺寸暴涨**：❌ 使用默认 `norm="backward"`，前向 `rfft2` 未除以 $\sqrt{HW}$，在 `256×256` 测试图上频谱幅值比 `64×64` 训练图大了 **4 倍**，直接把频域卷积激活推入饱和区 → ✅ **`rfft2` 与 `irfft2` 必须成对指定 `norm="ortho"`**，保证 Parseval 能量与分辨率无关！
3. **在 AMP FP16 混合精度下对非 2 的幂次尺寸跑 `rfft2` 报错**：❌ 在 `torch.autocast('cuda')` 下直接把 FP16 张量送进 cuFFT 且边长非 $2^n$ → ✅ cuFFT 对 FP16 仅支持 2 的幂次尺寸，频域算子内部应显式用 `with torch.amp.autocast('cuda', enabled=False): x = x.float()` 在 FP32 下执行后再转回。
4. **未加 `eps=1e-8` 直接对零值复数求振幅/相位反传**：❌ 在旧版 PyTorch 或 FP16 下 `sqrt(0^2+0^2)` 与 `atan2(0, 0)` 的导数出现 `0/0 = NaN` 炸毁整轮训练 → ✅ 始终写成 `sqrt(re^2 + im^2 + 1e-8)` 与 `atan2(im, re + 1e-8)`。

**前沿延展 / 课题创新伏笔**：到今天为止，我们已经系统吃透了 **CNN（Day 15）、Deep Unfolding（Day 16–17）、光谱/窗口 Transformer（Day 22–23）以及 FFT/DWT 频域双域块（Day 24）**。纸上谈兵不如真刀真枪——明天（Day 25）我们将做一次 **Week 4 压轴架构横评实测**，在统一多分辨率（$64^2 \to 256^2$）与多波段（$31 \to 128$）条件下，实测三类代表骨架的峰值显存、FLOPs、推理延迟与跨退化核泛化力。

---

### 1.2 代码实践 / 实验现象

**实验目的**：编写可独立运行的 PyTorch 验证脚本 [day24_fft_dwt_dual_domain.py](../hsi_msi_fusion/code/day24_fft_dwt_dual_domain.py)，实测验证 **4 项核心物理与工程命题**：① 2D-FFT 振幅-相位互换的结构相关性；② 正交 2D Haar DWT 完美重构误差、Parseval 能量守恒与 4× 退化高频能量损失；③ 奇数尺寸 `63×63` 漏传 `s=(H, W)` 静默丢列坑与全零张量梯度安全性；④ `FFTAmpPhaseBlock` 与 `DWTHighFreqInjectBlock` 在偶/奇尺寸下的前向耗时。

正交 2D Haar DWT 与梯度安全 `FFTAmpPhaseBlock` 核心摘录（完整脚本见 [day24_fft_dwt_dual_domain.py](../hsi_msi_fusion/code/day24_fft_dwt_dual_domain.py)）：

```python
def haar_dwt2d(x: torch.Tensor):
    """正交 2D Haar 小波分解（乘 0.5 保证 Parseval 能量严格守恒）。"""
    x00, x01 = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2]
    x10, x11 = x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
    return (
        (x00 + x01 + x10 + x11) * 0.5,  # LL: 低频光谱基底
        (x00 + x01 - x10 - x11) * 0.5,  # LH: 水平边缘
        (x00 - x01 + x10 - x11) * 0.5,  # HL: 垂直边缘
        (x00 - x01 - x10 + x11) * 0.5,  # HH: 对角高频
    )

class FFTAmpPhaseBlock(nn.Module):
    def forward(self, hsi_feat: torch.Tensor, msi_feat: torch.Tensor) -> torch.Tensor:
        _, _, h, w = hsi_feat.shape
        fh = torch.fft.rfft2(hsi_feat, norm="ortho")  # 正交归一化，防跨分辨率幅值漂移
        fm = torch.fft.rfft2(msi_feat, norm="ortho")
        amp_h = torch.sqrt(fh.real.pow(2) + fh.imag.pow(2) + self.eps)
        amp_m = torch.sqrt(fm.real.pow(2) + fm.imag.pow(2) + self.eps)
        pha_h = torch.atan2(fh.imag, fh.real + self.eps)
        pha_m = torch.atan2(fm.imag, fm.real + self.eps)
        amp_f = amp_h + self.amp_conv(torch.cat([amp_h, amp_m], dim=1))
        pha_f = pha_h + self.pha_conv(torch.cat([pha_h, pha_m], dim=1))
        fused = torch.complex(amp_f * torch.cos(pha_f), amp_f * torch.sin(pha_f))
        return torch.fft.irfft2(fused, s=(h, w), norm="ortho")  # 必传 s=(h, w)
```

**实际运行结果**（本地环境：`PyTorch 2.13.0+cu126`，CPU 确定性实测）：

| 验证实验项 | 测试设定 | 实测数值结果 | 关键物理 / 工程结论 |
| :--- | :--- | :---: | :--- |
| **1. 振幅-相位互换** | `Amp(B) + Phase(A)` | 与 A 相关 **`0.8040`** / 与 B `0.3036` | **相位谱主导空间几何与边缘位置** |
| **1. 振幅-相位互换** | `Amp(A) + Phase(B)` | 与 B 相关 **`0.8040`** / 与 A `0.3830` | 互换后几何轮廓完全跟随相位谱走 |
| **2. Haar DWT 正交重构** | `64×64` 含精细纹理场景 | `max_err = 2.38e-07` / 能量差 **`0.00e+00`** | FP32 精度内零损失重构 + Parseval 严格守恒 |
| **2. 4× 退化高频损失** | HR 原图 vs 4× LR 双三次上采样 | 高频占比 **`4.761% → 1.119%`** | 4× 退化导致高频子带能量损失 **4.3×** |
| **3. 奇数尺寸 `irfft2` 坑** | `(1, 16, 63, 63)` | 漏传 `s` → `(1, 16, 63, 62)`；传 `s` → `(1, 16, 63, 63)` | 漏传 `s=(H, W)` 会静默丢 1 列直接炸残差 |
| **4. 双域模块耗时 (`C=32`)** | `64×64` / `63×63` 前向均值 | FFT: **`2.76 / 3.18 ms`**；DWT: **`3.14 / 3.10 ms`** | 双域模块均在 3 ms 量级且奇偶尺寸全 `PASS` |

- **实验边界**：本脚本在 CPU FP32 下验证了物理性质、重构精度、奇数尺寸与梯度安全性（注：`PyTorch 2.13.0` 已对原生 `torch.abs(rfft2(0))` 做了零点次梯度保护，返回 `has_nan=False`，但为了兼容低版本 PyTorch 与 AMP FP16，工程中仍建议保留 `eps=1e-8`）；未在真实遥感数据集上训练端到端权重。

---

#### 6. 交互式即时自测与费曼闭卷检验

```il-quiz
{
  "title": "今日核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "【频域物理直觉】将图像 A 的相位谱与图像 B 的振幅谱组合做 2D 逆傅里叶变换，重建结果的空间几何轮廓会更像哪张图？",
      "options": [
        "更像图像 B（振幅决定轮廓）",
        "更像图像 A（相位谱主导空间几何与边缘位置，实测相关系数 0.804 vs 0.304）",
        "变成纯随机白噪声"
      ],
      "answer": 1,
      "explain": "在 2D-FFT 中，振幅谱记录各频率波的能量强弱（对比度），相位谱记录波峰波谷对齐叠加的空间坐标（边缘与结构），因此几何轮廓高度跟随相位谱。"
    },
    {
      "q": "【小波数学性质】正交归一化 2D Haar DWT（系数 0.5）把 [B, C, H, W] 拆成 LL/LH/HL/HH 四个 [B, C, H/2, W/2] 子带，相比 Stride=2 卷积下采样最大的本质优势是什么？",
      "options": [
        "参数量更大，拟合能力更强",
        "零参数、严格可逆（W_Haar^-1 = W_Haar）且满足 Parseval 能量守恒，1 bit 高频细节都不会丢失，还天然分出了横/纵/对角三向高频",
        "可以把奇数尺寸自动变成质数尺寸"
      ],
      "answer": 1,
      "explain": "Stride=2 卷积是有损下采样，容易引发高频混叠；正交 Haar DWT 是严格的四维正交旋转，零信息损失且把低频与三向高频干净解耦。"
    },
    {
      "q": "【工程避坑】在 PyTorch 中编写 FFT 频域模块，训练用 64×64 一切正常，测试遇到 63×63 图像时在残差相加 x + irfft2(rfft2(x)) 处报维度不匹配错误，原因是什么？",
      "options": [
        "rfft2 不支持奇数输入",
        "irfft2 默认假设输出宽度是偶数 2*(W_half - 1)，未显式传入 s=(H, W) 会把 63 静默变成 62",
        "因为 63 不是 4 的倍数"
      ],
      "answer": 1,
      "explain": "W=63 和 W=62 经 rfft2 后半谱宽均为 32，irfft2 无法凭空猜出原宽是奇还是偶，必须显式传 s=(H, W) 才能精确还原 63。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **双域互补直觉**：既然 2D-FFT 已经能提供全图全局感受野且复杂度只要 $O(HW\log HW)$，为什么高光谱融合网络还要再引入 2D-DWT 小波变换？两者各自弥补了对方什么短板？
2. **正交性与无损重构**：不翻笔记，写出 2D Haar DWT 作用在 $2\times 2$ 像素块上的 4 条公式（`LL, LH, HL, HH`），并解释为什么系数必须是 `0.5` 而不是 `0.25` 才能满足 Parseval 能量守恒？
3. **工程落地与深度展开**：如果在 HQS 深度展开的近端去噪步中嵌入 FFT 振幅/相位模块，从训练（`64×64` FP16 AMP）切换到真实遥感全图测试（`610×340` 或 `63×63`）时，哪 **3 个 PyTorch 细节**没写对就会当场翻车？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：2D-FFT 的正弦基是全局无限延伸的，擅长做全图一致性与全局低/中频结构交互，但**没有空间局部定位能力**（无法单独针对某栋建筑屋顶锐化）；2D-DWT 具备**空间-频率双局部化**，拆出的 `LH/HL/HH` 保留精确空间位置且零损失可逆，正好负责把 HR-MSI 的局部方向性高频边缘精准注入对应坐标。
2. **第 2 题要点**：$LL = 0.5(a+b+c+d),\; LH = 0.5(a+b-c-d),\; HL = 0.5(a-b+c-d),\; HH = 0.5(a-b-c+d)$。因为一维正交基除以 $\sqrt{2}$，二维张量积就除以 $\sqrt{2}\times\sqrt{2} = 2$（即乘 `0.5`），此时 $W_{\text{Haar}}^\top W_{\text{Haar}} = I_4$ 严格正交；若乘 `0.25` 会导致能量衰减为原来的 $1/4$，破坏正交性与 Parseval 守恒。
3. **第 3 题要点**：① `rfft2` 与 `irfft2` 成对指定 `norm="ortho"`，防止测试图变大导致频谱幅值漂移；② `irfft2` 必须显式传入 `s=(H, W)`，防止奇数边长静默丢列；③ AMP FP16 下 cuFFT 不支持非 2 的幂次尺寸，且 `sqrt/atan2` 零点易不稳定，应在频域模块内切回 `FP32`（`autocast(enabled=False)`）并加 `eps=1e-8`。

</details>

## 2. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览
<!-- 生成图片后保存至 assets/cards/2026-12/2026-12-21_XX_功能.png，并用相对路径回写到此处，确保 GitHub 与 github.io 均可访问 -->
<!-- 示例：![01 封面](../assets/cards/2026-12/2026-12-21_01_cover.png) -->

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

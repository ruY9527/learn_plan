---
date: 2027-01-02
week: Week 6
track: hsi-msi
secondaryTracks: [dl-math, nn-foundations]
type: study
topic: Day 36 - 扩散模型（Diffusion）用于 HSI-MSI 融合：条件引导与逆问题求解
summary: 精推 DDIM、DPS/DDNM 物理投影与 PLRDiff 子空间扩散，实测提速 8.4×、抑噪 +2.46 dB。
tags: [HSI-MSI, Diffusion, DDNM, DPS, PLRDiff]
hasCards: false
status: draft
---

# 2027-01-02｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **直接把自然图像扩散模型（DDPM/DDIM）搬到全波段高光谱必然“空间好看但光谱胡编”**：对 $B=31, b=4$ 的融合任务，光谱响应 $R\in\mathbb{R}^{4\times 31}$ 仅约束了 **4 维值域**，剩下 **27 维光谱零空间**完全没有被单通道空间先验锁住——今日实测全波段硬 DDNM 虽把 `||RZ - X||` 压到 `0.00006`，`mPSNR` 却卡死在 **`20.09 dB`**（`SAM = 14.86°`）。
> 2. **低秩子空间扩散（`PLRDiff` 思路）是打通“自然先验 × 高光谱保真”的胜负手**：先从 `LR-HSI` 用 SVD 提取正交光谱基底 $E\in\mathbb{R}^{31\times 5}$，把 31 波段融合压缩为 5 通道系数图 $A$ 上的扩散逆问题——不仅把光谱零空间从 **27 维骤降至 $p - b = 1$ 维**（无噪 `mPSNR` 暴涨 **`+18.82 dB`** 至 **`38.91 dB`**、`SAM` 骤降 **`5.9×`** 至 `2.54°`），还将单图 30 步采样耗时提速 **`8.4×`**（`2,170.4 → 258.8 ms`）。
> 3. **严格值域投影（DDNM）在真实噪声下会“把噪声原封不动抄进图像”，必须升级为噪声自适应 DDNM+ / DPS**：在 `SNR = 25 dB`（$\sigma\approx 0.0198$）观测下，硬 DDNM 把含噪观测残差压到更低（`0.00659`）反而引发严重过拟合（`29.83 dB / SAM 4.95°`）；引入 Wiener 噪声阻尼缩放 $\gamma_t = \frac{\sigma_t^2}{\sigma_t^2 + c\sigma_y^2}$ 后，真实 `mPSNR` 追回 **`+2.46 dB`**（`32.29 dB`），`SAM` 压低 **`-1.10°`**。

**知识锚点与权威来源**：

| 前置依赖 | 今日核心攻坚 | 后续演进衔接 | 一手权威来源 |
| :--- | :--- | :--- | :--- |
| [Day 9 HySure 子空间投影](./2026-12-06-hysure-subspace-vtv.md)；[Day 17 HQS 闭式步与 MoG-DCN](./2026-12-14-deep-unfolding-hqs-mogdcn.md)；[Day 35 Week 5 双线复盘](./2027-01-01-week5-dual-track-review.md) | DDPM/DDIM 反向采样与 Tweedie 估计、DPS 似然梯度引导、DDNM/DDNM+ 值域-零空间分解、PLRDiff 低秩子空间扩散 | Day 37 状态空间模型 Mamba（$O(L)$ 线性扫描提速）；Day 38 隐式神经表示 INR 任意倍率融合；Week 7 零样本与盲融合 | Ho et al. (*NeurIPS* 2020) *DDPM*；Song et al. (*ICLR* 2021) *DDIM*；Chung et al. (*ICLR* 2023) *DPS*；Wang et al. (*ICLR* 2023) *DDNM*；Rui et al. (*Inf. Fusion* 2024) *PLRDiff* |

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Zero-Shot Image Restoration Using Denoising Diffusion Null-Space Model (DDNM)](https://arxiv.org/abs/2212.00490) | Wang et al. / ICLR 2023 | 完整推导值域-零空间分解（RND）及含噪扩展 DDNM+，零训练解决任意线性逆问题 |
| 必读 | [Unsupervised Hyperspectral Pansharpening via Low-Rank Diffusion Model (PLRDiff)](https://arxiv.org/abs/2305.10925) | Rui et al. / Inf. Fusion 2024 | 高光谱子空间扩散代表作，阐明如何借 SVD 低秩分解让预训练自然/遥感扩散先验直接服务高光谱融合 |
| 选读 | [Diffusion Posterior Sampling for General Noisy Inverse Problems (DPS)](https://arxiv.org/abs/2209.14687) | Chung et al. / ICLR 2023 | 详解似然分数近似 $\nabla_{z_t}\log p(y|z_t) \approx \nabla_{z_t}\log p(y|\hat{z}_{0|t})$ 在高斯/泊松噪声与非线性退化中的通吃优势 |
| 选读 | [Denoising Diffusion Implicit Models (DDIM)](https://arxiv.org/abs/2010.02502) | Song et al. / ICLR 2021 | 非马尔可夫确定性反步推导，将 1000 步 DDPM 加速 20~50 倍至 20~50 步 |
| 选读 | [Denoising Diffusion Probabilistic Models (DDPM)](https://arxiv.org/abs/2006.11239) | Ho et al. / NeurIPS 2020 | 复习前向加噪重参数化、变分下界与噪声预测等价性（Tweedie 公式底座） |

</details>

---

#### 1. 问题动机与通俗直觉（Why & Intuition）

- **一句大白话类比**：传统判别式网络（CNN / Transformer 用 L1/L2 回归）像一位**“永远取平均数的保守修复师”**——面对 4×/8× 下采样丢失的高频屋顶瓦片和细窄道路，为了稳拿低 MSE，它倾向于把纹理抹成安全但发虚的“均值灰糊”；而**预训练扩散模型**像一位**“看过百万张高清航拍图的美术大师”**，擅长从纯噪声里一步步雕出极其逼真的高频纹理。但大师有个致命毛病：**没人拉着缰绳，他会按自己想象自由发挥（光谱幻觉）**。
  - **DPS** 相当于每画一笔，物理老师都在旁边**轻推一下画笔**（沿观测误差负梯度走一小步），温和且不怕参考图带噪点；
  - **DDNM** 相当于画完一笔，直接把物理仪器测得准的那部分**严丝合缝贴成底图（值域）**，只允许大师在仪器测不到的空白缝隙里补纹理（零空间）；
  - **PLRDiff** 则是先给大师发一份由 `LR-HSI` 提炼好的**“5 色物理调色盘（SVD 光谱基底 $E$）”**——画布从 31 个通道直接缩成 5 个通道，不仅作画快 8 倍，而且画出来的每一笔颜色都天然锁死在真实地物光谱流形上，彻底断绝光谱幻觉。
- **量化失效反例（来自今日 [day36_diffusion_inverse_projection.py](../hsi_msi_fusion/code/day36_diffusion_inverse_projection.py) 实测）**：
  1. **无约束自由扩散**：完全不加物理投影，30 步采样后 `mPSNR` 仅 **`12.44 dB`**，`SAM` 高达 **`44.96°`**（纹理看似光滑，光谱完全失真）。
  2. **全波段硬 DDNM 的 27 维零空间陷阱**：对 31 波段直接做硬值域-零空间投影，`||RZ - X||` 已达 `0.00006`，但因 27 维光谱零空间缺乏跨波段约束，`mPSNR` 仍停在 **`20.09 dB`**（`SAM = 14.86°`），反观 5 维子空间 `PLRDiff` 飙升至 **`38.91 dB / SAM 2.54°`**！
  3. **有噪场景下硬 DDNM 的“过拟合噪点”反噬**：在 `SNR = 25 dB` 噪声下，`PLRDiff + 硬 DDNM` 盲目把带噪 `X_noisy` 强贴进值域，`mPSNR` 跌至 **`29.83 dB`**；切换噪声自适应 `DDNM+` 后，虽然含噪残差 `||RZ - X_noisy||` 从 `0.00659` 放宽到 `0.01088`，真实 `mPSNR` 却暴涨 **`+2.46 dB`** 到 **`32.29 dB`**！

<div class="il-tabs" data-title="扩散模型落地 HSI-MSI 融合的三大核心痛点拆解">
<section data-tab="痛点 1：高维光谱零空间与光谱幻觉">

- 自然图像（RGB, $C=3$）与遥感高光谱（$B=31\sim 200$）存在巨大维度鸿沟：既没有百万级配对 HR-HSI 去从头训练 128 通道巨型扩散模型，单通道复用 RGB 扩散先验又完全丢失跨波段相关性。
- 在 $X = RZ$（$R\in\mathbb{R}^{4\times 31}$）下，任意在 $\ker(R)$ 中的扰动 $\Delta Z$ 都满足 $R(Z + \Delta Z) = X$，单靠值域约束无法阻止这 **27 维零空间**产生违背物理规律的虚假吸收峰。
- **解法**：借由 **SVD 低秩光谱分解 $Z = E A$**（$E\in\mathbb{R}^{B\times p}, p\ll B$），把未知数从 $31$ 维压缩到 $p=5$ 维，使 $\dim\ker(R_{\text{eff}}) = p - b$ 从 `27` 坍缩至 `1`！

</section>
<section data-tab="痛点 2：硬投影（DDNM）在真实噪声下的放大效应">

- 当观测含噪 $X_{\text{obs}} = RZ + N_m$ 时，严格值域投影 $R^\dagger X_{\text{obs}} + (I - R^\dagger R)\hat{Z}_{0|t}$ 会把 **$R^\dagger N_m$** 直接塞进每一步洁净估计 $\bar{Z}_{0|t}$。
- 若退化矩阵 $R$（或模糊下采样算子 $\mathbf{B}S$）存在较小奇异值 $\sigma_{\min} \ll 1$，伪逆 $A^\dagger$ 的奇异值 $\sigma_{\min}^{-1}$ 会把观测噪声按**病态条件数倍放大**，在反向采样后期彻底摧毁高频信噪比。
- **解法**：升级为 **DDNM+（噪声自适应 Wiener 缩放）** 或 **DPS（软似然梯度步）**，随当前扩散步噪声 $\sigma_t$ 与观测噪声 $\sigma_y$ 的比值动态阻尼投影强度。

</section>
<section data-tab="痛点 3：多步迭代的推理延迟瓶颈">

- 原始 DDPM 需要 $T = 1000$ 次 U-Net 前向传播，在 $256\times 256\times 31$ 上单景融合可能耗时数十秒，比单次前向的 CNN/Unfolding（~5 ms）慢上千倍。
- **工程提速三板斧**：① 用 **DDIM 确定性采样（$\eta=0$）** 将步数压缩 `20~50×` 至 $20\sim 50$ 步；② 用 **PLRDiff 低秩子空间**将每步通道数压缩 `B/p` 倍（`31 → 5` 实测直接快 **`8.4×`**）；③ 结合 **热启动截断采样（从插值/浅层网络加噪到 $t_{\text{start}} < T$ 起步）**进一步砍半步数。

</section>
</div>

---

#### 2. 核心原理与完整推导（What & How）

沿用本仓库统一退化模型：设目标 HR-HSI 展开为 $Z \in \mathbb{R}^{B \times HW}$，观测为 $Y = Z\mathbf{B}S + N_h$ 与 $X = R Z + N_m$。

##### 2.1 前向加噪、Tweedie 一步洁净估计与 DDIM 确定性反步

前向扩散在任意步 $t \in \{1,\dots,T\}$ 具有闭式重参数化分布（$\bar{\alpha}_t = \prod_{s=1}^t (1 - \beta_s)$）：

$$
Z_t = \sqrt{\bar{\alpha}_t}\, Z_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \qquad \epsilon \sim \mathcal{N}(\mathbf{0}, I)
$$

反向推理时，噪声预测网络 $\epsilon_\theta(Z_t, t)$ 给出当前噪图的噪声估计（等价于分数函数 $\nabla_{Z_t}\log p(Z_t) \approx -\frac{\epsilon_\theta(Z_t, t)}{\sqrt{1-\bar{\alpha}_t}}$）。直接反解上式即得 **Tweedie 一步洁净图像估计 $\hat{Z}_{0|t}$**：

$$
\hat{Z}_{0|t} = \mathbb{E}[Z_0 \mid Z_t] = \frac{1}{\sqrt{\bar{\alpha}_t}}\Bigl(\underbrace{Z_t}_{\text{当前含噪状态}} - \sqrt{1 - \bar{\alpha}_t}\, \epsilon_\theta(Z_t, t)\Bigr)
$$

> **核心桥接洞见**：物理观测 $(Y, X)$ 都是作用在**洁净图像 $Z_0$** 上的，绝不能直接硬替换含噪状态 $Z_t$！无论是 DPS 还是 DDNM，都是先算出洁净估计 $\hat{Z}_{0|t}$，在洁净域施加物理一致性修正得到 $\bar{Z}_{0|t}$，再用 **DDIM（$\eta=0$）** 确定性送回第 $t-1$ 步：
> $$
> Z_{t-1} = \sqrt{\bar{\alpha}_{t-1}}\, \bar{Z}_{0|t} + \sqrt{1 - \bar{\alpha}_{t-1}}\, \underbrace{\frac{Z_t - \sqrt{\bar{\alpha}_t}\, \bar{Z}_{0|t}}{\sqrt{1 - \bar{\alpha}_t}}}_{\text{修正后的等效方向 }\bar{\epsilon}_t}
> $$

##### 2.2 范式一：DPS 贝叶斯后验分数引导（Chung et al., ICLR 2023）

目标是采样后验 $p(Z_0 \mid Y, X)$。由贝叶斯法则，条件分数函数可严格拆分为**无条件先验分数 + 物理似然梯度**：

$$
\nabla_{Z_t} \log p(Z_t \mid Y, X) = \underbrace{\nabla_{Z_t} \log p(Z_t)}_{\text{预训练扩散先验}} + \underbrace{\nabla_{Z_t} \log p(Y, X \mid Z_t)}_{\text{观测似然（解析不可求）}}
$$

由于 $p(Y, X \mid Z_t) = \int p(Y, X \mid Z_0)\, p(Z_0 \mid Z_t)\, dZ_0$ 积分不可解，DPS 利用 Tweedie 点估计近似 $p(Y, X \mid Z_t) \approx p(Y, X \mid \hat{Z}_{0|t}(Z_t))$，在高斯观测噪声假设下得到可微引导步：

$$
Z_{t-1} = Z_{t-1}^{\text{uncond}} - \zeta_t\, \nabla_{Z_t}\!\left(\|Y - \hat{Z}_{0|t}\mathbf{B}S\|_F^2 + \lambda\|X - R\hat{Z}_{0|t}\|_F^2\right)
$$

- **代价与特点**：严格 DPS 需要对 $\hat{Z}_{0|t}(Z_t)$ 反向穿透整个 U-Net 计算雅可比向量积（显存翻倍）；工程简化版常直接在洁净域 $\hat{Z}_{0|t}$ 沿观测负梯度走软步长。优点是兼容噪声与非线性退化，缺点是对步长 $\zeta_t$ 敏感且固定步数下保真度低于解析投影。

##### 2.3 范式二：DDNM 值域-零空间分解与 DDNM+ 噪声阻尼（Wang et al., ICLR 2023）

对于线性算子 $R \in \mathbb{R}^{b \times B}$（行满秩，$R^\dagger = R^\top (R R^\top)^{-1}$ 满足 $R R^\dagger = I_b$），任意光谱图像 $Z$ 均可正交分解为**值域分量**（观测决定）与**零空间分量**（扩散先验填补）：

$$
Z \equiv \underbrace{R^\dagger R Z}_{\text{值域 }\mathcal{R}(R^\top)} + \underbrace{(I_B - R^\dagger R) Z}_{\text{零空间 }\ker(R)}
$$

**DDNM 精确一致性证明**：在每步 DDIM 中，把洁净估计 $\hat{Z}_{0|t}$ 的值域强替换为观测值域 $R^\dagger X$，零空间保留先验：

$$
\bar{Z}_{0|t}^{\text{DDNM}} = R^\dagger X + (I_B - R^\dagger R)\hat{Z}_{0|t} = \hat{Z}_{0|t} - R^\dagger (R \hat{Z}_{0|t} - X)
$$

左乘 $R$ 一步验算：
$$
R\,\bar{Z}_{0|t}^{\text{DDNM}} = (R R^\dagger) X + (R - \underbrace{R R^\dagger}_{I_b} R)\hat{Z}_{0|t} = I_b X + \mathbf{0} = X \qquad \blacksquare
$$

**为何 DDNM 在有噪时必须升级为 DDNM+（含噪 Wiener 正则推导）**：
若观测含噪 $X_{\text{obs}} = R Z + N_m$（噪声方差 $\sigma_y^2$），硬替换会把 $R^\dagger N_m$ 强行塞入结果。改求解带噪声自适应权重 $\mu_t = c\,\sigma_y^2 / \sigma_t^2$ 的近端问题 $\min_Z \frac{1}{2}\|R Z - X_{\text{obs}}\|_F^2 + \frac{\mu_t}{2}\|Z - \hat{Z}_{0|t}\|_F^2$（与 [Day 17 HQS 光谱闭式步](./2026-12-14-deep-unfolding-hqs-mogdcn.md) 深度统一！），得：

$$
\bar{Z}_{0|t}^{\text{DDNM+}} = \bigl(R^\top R + \mu_t I_B\bigr)^{-1}\bigl(R^\top X_{\text{obs}} + \mu_t \hat{Z}_{0|t}\bigr)
$$

- 当 $\sigma_y = 0$ 时 $\mu_t \to 0^+$，上式极限严格退化为无噪硬 DDNM 伪逆投影；
- 当 $\sigma_y > 0$ 且采样进入后期精细步（$\sigma_t \to 0$）时，$\mu_t$ 增大，等效值域权重 $\gamma_t = \frac{\sigma_t^2}{\sigma_t^2 + c\sigma_y^2}$ 主动下降，**阻断观测噪声灌入最终清晰图**！

##### 2.4 范式三：PLRDiff 低秩子空间扩散（Rui et al., *Inf. Fusion* 2024）

利用高光谱图像天然的强光谱低秩性，先对 `LR-HSI` 展开矩阵 $Y \in \mathbb{R}^{B \times hw}$ 做截断 SVD 取前 $p$ 列正交左奇异向量作为光谱基底 $E \in \mathbb{R}^{B \times p}$（$E^\top E = I_p,\; p \ll B$），令 $Z = E A$（$A \in \mathbb{R}^{p \times HW}$ 为空间丰度/特征系数图）。代入两大物理退化方程：

$$
\begin{cases}
Y_{\text{sub}} \triangleq E^\top Y = \underbrace{(E^\top E)}_{I_p} A \mathbf{B} S = A \mathbf{B} S & \text{（空间退化在 }p\text{ 维子空间完全解耦！）} \\[6pt]
X = (R E)\, A \triangleq R_{\text{eff}}\, A & \text{（等效 SRF }R_{\text{eff}}\in\mathbb{R}^{b\times p}\text{ 零空间维数骤降至 }p-b\text{！）}
\end{cases}
$$

**核心符号、维度与工程语义对照表**：

| 符号（本仓库统一） | 原论文常见记号 | 维度 / 形状 | 物理或工程含义 |
| :--- | :---: | :---: | :--- |
| $Z_t,\; \hat{Z}_{0|t}$ | $x_t,\; x_{0\|t}$ | $B \times HW$ | 第 $t$ 步含噪扩散状态与 Tweedie 一步洁净估计 |
| $E,\; A_t$ | $U / E,\; C_t$ | $B\times p$ / $p\times HW$ | SVD 预估正交光谱基底（$p=5$）与子空间扩散系数图 |
| $R^\dagger$ | $A^\dagger$ | $B \times b$ | Moore-Penrose 伪逆，$R^\dagger = R^\top(RR^\top)^{-1}$ |
| $R_{\text{eff}}$ | $R E$ | $b \times p$ | 投影至低秩子空间后的等效光谱响应矩阵（仅 $4\times 5$） |
| $\gamma_t,\; \mu_t$ | $\Sigma_t,\; \lambda_t$ | 标量 $\in(0,1]$ / $\ge 0$ | DDNM+ 噪声自适应值域缩放因子与正则权重 |

<details class="il-fold">
<summary>展开微型数值手算例：B=3, b=1 一步算透 DDNM 零空间零污染 vs 含噪放大反噬</summary>

设单像素 3 波段真实光谱为 $\mathbf{z}^* = [0.20,\; 0.60,\; 0.80]^\top$，1 波段全色响应 $R = [0.5,\; 0.5,\; 0]$（第 3 波段为观测盲区，落入 $\ker(R)$）：
- 真实无噪观测：$x = R\mathbf{z}^* = 0.5(0.20) + 0.5(0.60) = \mathbf{0.40}$；
- 伪逆矩阵：$R R^\top = 0.5^2 + 0.5^2 = 0.50 \Rightarrow R^\dagger = R^\top / 0.50 = [1,\; 1,\; 0]^\top$；
- 值域投影矩阵 $R^\dagger R$ 与零空间投影矩阵 $I_3 - R^\dagger R$：
  $$
  R^\dagger R = \begin{bmatrix} 0.5 & 0.5 & 0 \\ 0.5 & 0.5 & 0 \\ 0 & 0 & 0 \end{bmatrix}, \qquad
  I_3 - R^\dagger R = \begin{bmatrix} 0.5 & -0.5 & 0 \\ -0.5 & 0.5 & 0 \\ 0 & 0 & 1 \end{bmatrix}
  $$
- 设扩散先验给出的一步洁净估计偏暗且第 3 波段精准：$\hat{\mathbf{z}}_{0|t} = [0.10,\; 0.50,\; 0.80]^\top$（其投影 $R\hat{\mathbf{z}}_{0|t} = 0.30 \neq 0.40$）。

1. **情况 A（无噪硬 DDNM 投影）**：
   $$
   \bar{\mathbf{z}} = \hat{\mathbf{z}}_{0|t} - R^\dagger(R\hat{\mathbf{z}}_{0|t} - x)
   = \begin{bmatrix}0.10\\0.50\\0.80\end{bmatrix} - \begin{bmatrix}1\\1\\0\end{bmatrix}(0.30 - 0.40)
   = \mathbf{\begin{bmatrix}0.20\\0.60\\0.80\end{bmatrix}} = \mathbf{z}^*
   $$
   - 核验一致性：$R\bar{\mathbf{z}} = 0.5(0.20)+0.5(0.60) = \mathbf{0.40} = x$（误差严格为 `0`），且盲区第 3 波段 **`0.80` 毫发无损（零空间零污染）**！

2. **情况 B（含噪观测 $x_{\text{obs}} = 0.40 + 0.10 = 0.50$，对比硬 DDNM vs 正则 DDNM+）**：
   - **硬 DDNM**：$\bar{\mathbf{z}}_{\text{hard}} = [0.10, 0.50, 0.80]^\top + [1, 1, 0]^\top(0.20) = [0.30, 0.70, 0.80]^\top$，与真值 $\mathbf{z}^*$ 的 L2 误差飙升至 $\sqrt{0.1^2 + 0.1^2} = \mathbf{0.1414}$（观测噪声 `0.10` 被 $R^\dagger$ 直接放大了 $\sqrt{2}\approx 1.414\times$！）。
   - **正则 DDNM+（设 $\mu = 0.50$）**：值域修正系数收缩为 $\frac{1}{1 + \mu / (RR^\top)} = \frac{1}{1 + 0.5/0.5} = 0.50$，于是 $\bar{\mathbf{z}}_{\text{reg}} = [0.10, 0.50, 0.80]^\top + 0.5\times [0.20, 0.20, 0]^\top = \mathbf{[0.20, 0.60, 0.80]^\top}$，**反而在噪声中精准还原了真值！**

</details>

---

#### 3. 架构 / 算法流程全追踪与设计取舍（Pipeline & Design Choices）

<div class="il-stepper" data-title="PLRDiff + DDNM+ 低秩子空间扩散融合 5 步 Tensor Shape 全追踪">
<section data-step="1. LR-HSI 光谱子空间提取（SVD）">

输入 `LR-HSI` $Y\in[31, 16, 16]$ 与 `HR-MSI` $X\in[4, 64, 64]$。将 $Y$ 展平为 $[31, 256]$ 做截断 SVD，截取前 $p=5$ 个正交左奇异向量得基底 $E\in[31, 5]$；计算子空间低分观测 $Y_{\text{sub}} = E^\top Y \in [5, 16, 16]$ 与压缩等效响应 $R_{\text{eff}} = R E \in [4, 5]$。

</section>
<section data-step="2. 子空间初始化（通道压缩 6.2×）">

在低维系数空间采样标准高斯噪声 $A_T \sim \mathcal{N}(\mathbf{0}, I)$，形状仅 **`[5, 64, 64]`**（相比全波段 `[31, 64, 64]` 显存与单步算力直降 **`6.2×`**），按余弦调度生成 30 步 $\bar{\alpha}_k$ 序列。

</section>
<section data-step="3. Tweedie 一步去噪（扩散先验）">

在第 $k$ 步输入 $A_k\in[5, 64, 64]$，通过预训练扩散 U-Net（或本地脚本中的 HR-MSI 引导边缘保持先验代理）预测洁净子空间系数 $\hat{A}_{0|k}\in[5, 64, 64]$，注入高频边缘与自然图像结构先验。

</section>
<section data-step="4. 噪声自适应物理一致性投影（DDNM+）">

对 $\hat{A}_{0|k}$ 交替执行：① **光谱正则投影**（求解极小 $5\times 5$ 线性方程 $(R_{\text{eff}}^\top R_{\text{eff}} + \mu_k I_5)A = R_{\text{eff}}^\top X + \mu_k \hat{A}_{0|k}$）；② **空间伴随投影**（用严格伴随算子 $\mathbf{B}^\top S^\top$ 配合 Wiener 阻尼步长 $\gamma_k$ 逼近 $A\mathbf{B}S = Y_{\text{sub}}$），输出物理修正估计 $\bar{A}_{0|k}\in[5, 64, 64]$。

</section>
<section data-step="5. DDIM 确定性反步与基底回投重建">

由 $\bar{\epsilon}_k = (A_k - \sqrt{\bar{\alpha}_k}\bar{A}_{0|k})/\sqrt{1-\bar{\alpha}_k}$ 推进至 $A_{k-1} = \sqrt{\bar{\alpha}_{k-1}}\bar{A}_{0|k} + \sqrt{1-\bar{\alpha}_{k-1}}\bar{\epsilon}_k$。30 步循环结束后执行一次矩阵回投 $\hat{Z} = E A_0 \in [31, 64, 64]$，天然满足光谱流形约束。

</section>
</div>

**关键设计取舍（Design Choices）**：
1. **为什么把扩散过程搬进 SVD 光谱子空间 $A\in\mathbb{R}^{p\times HW}$，而不是直接训练一个 31/128 通道的端到端条件扩散模型？** ① 遥感/高光谱卫星波段数各不相同（CAVE `31`、PaviaU `103`、Chikusei `128`），端到端 31 通道扩散模型换一颗卫星就完全作废；而子空间维数 $p$ 可以统一固定（如 $p=3\sim 6$），实现**跨传感器免重训零样本迁移**。② 彻底消除 $(B - p)$ 维高频光谱噪声并把计算量砍掉 $B/p$ 倍。
2. **如果把子空间秩 $p$ 设得过小（如 $p=2$）或过大（如 $p=20$）会发生什么？** $p$ 过小会截断真实地物的窄吸收峰导致**基底截断误差上限锁死**；$p$ 过大则会重新放大零空间自由度（$p - b$ 增大）并把 `LR-HSI` 中的随机观测噪声编进尾部奇异向量，引发有噪场景掉点（经典经验甜点区：$p \in [4, 10]$，覆盖 `>99.5%` 能量）。

---

#### 4. 动态参数直觉实验（交互滑块沙盒）

```il-sim
{
  "title": "DDNM+ 值域噪声阻尼与 PLRDiff 子空间零空间压缩交互沙盒",
  "subtitle": "拖动波段数 B、子空间秩 p 与观测噪声 σ_y，直观查看零空间降维倍数、通道加速比及末期噪声阻尼曲线 γ(σ_t)",
  "params": [
    { "id": "B", "label": "高光谱波段数 B", "min": 16, "max": 128, "step": 1, "value": 31 },
    { "id": "p", "label": "子空间秩 p (PLRDiff)", "min": 4, "max": 16, "step": 1, "value": 5 },
    { "id": "sy", "label": "观测噪声标准差 σ_y", "min": 0.00, "max": 0.06, "step": 0.005, "value": 0.02 }
  ],
  "metrics": [
    { "label": "光谱零空间压缩比 (B-4)/max(1,p-4)", "expr": "(B - 4) / max(1, p - 4)", "precision": 1, "highlight": true },
    { "label": "单步扩散通道降维倍率 (B / p)", "expr": "B / p", "precision": 2 },
    { "label": "末期(σ_t=0.05) DDNM+ 缩放 γ", "expr": "(0.05 * 0.05) / (0.05 * 0.05 + 6 * sy * sy + 0.000001)", "precision": 3 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "反向采样噪声水平 σ_t (越靠左越接近最终清晰图)",
    "yLabel": "值域投影权重 γ(σ_t)",
    "xMin": 0.02,
    "xMax": 0.60,
    "steps": 29,
    "yMin": 0,
    "yMax": 1.1,
    "series": [
      { "label": "硬 DDNM (恒=1，有噪过拟合)", "expr": "1", "color": "#ef4444" },
      { "label": "DDNM+ 当前 σ_y 自适应阻尼", "expr": "(x * x) / (x * x + 6 * sy * sy + 0.000001)", "color": "#4f46e5" },
      { "label": "重噪参考线 (σ_y=0.04)", "expr": "(x * x) / (x * x + 6 * 0.04 * 0.04)", "color": "#f59e0b" }
    ]
  },
  "insights": [
    { "when": "sy <= 0.002", "text": "无噪理想区（σ_y ≈ 0）：DDNM+ 自动退化为严格 γ=1 的硬值域-零空间投影，在低秩子空间内实现机器精度数据一致。" },
    { "when": "p >= 12", "text": "子空间秩偏大警示（p ≥ 12）：零空间自由度扩大且尾部奇异向量易混入 LR-HSI 噪声，建议收缩至 p=5~8。" },
    { "when": "sy > 0.002", "text": "真实有噪工作区：越接近采样末期（σ_t → 0.02），DDNM+ 越主动压低值域替换权重 γ，避免把 σ_y 噪声直接抄进最终图像。" }
  ]
}
```

---

#### 5. 决策级横向对比、工程避坑与前沿伏笔

| 对比维度 | 条件监督扩散（如 DDPM-Fus） | 零样本 DPS 似然引导 | 零样本硬 DDNM 投影 | 低秩子空间扩散（PLRDiff + DDNM+） |
| :--- | :--- | :--- | :--- | :--- |
| **是否需要配对重训** | 是（强绑定特定传感器波段/PSF） | 否（复用预训练先验） | 否（复用预训练先验） | **否（SVD 解耦波段，跨传感器通用）** |
| **高频纹理与光谱保真** | 域内极高，跨核退化大 | 抗噪好，但保真度慢于解析投影 | 无噪优；**全波段存在 $(B-b)$ 零空间幻觉且怕噪** | **无噪/有噪双优，光谱零空间压至 $p-b$ 维** |
| **单图推理显存与时延** | 极高（全波段 50~200 步） | 极高（反向穿 U-Net 算梯度） | 高（全波段 $B$ 通道多步） | **低 `B/p` 倍（31→5 实测提速 `8.4×`）** |
| **典型失效边界** | 更换 PSF/SRF 或星载真实域偏移 | 步长 $\zeta_t$ 调大发散、调小欠拟合 | 真实观测含噪（SNR≤30 dB）时噪声放大 | 场景存在极端罕见点目标被截断在 $p$ 维基底外 |

**5 条高频工程避坑对照（❌ 常见踩坑 → ✅ 正确做法）**：
1. **坑点 1（把洁净观测直接硬投影到含噪状态 $Z_t$ 上）**：❌ 在第 $t$ 步直接令 $Z_t \leftarrow R^\dagger X + (I - R^\dagger R)Z_t$，导致洁净值域与含噪零空间分布严重失配并产生高频伪影 → ✅ 必须先经 Tweedie 公式算出洁净估计 $\hat{Z}_{0|t}$，在**洁净域**完成投影后再由 DDIM 送回 $Z_{t-1}$。
2. **坑点 2（全 31/128 波段直接套用自然图像扩散模型）**：❌ 忽视 $R\in\mathbb{R}^{4\times 31}$ 留下的 27 维光谱零空间，只盯着 `||RZ-X||≈0` 误以为融合成功 → ✅ 引入 `PLRDiff` 低秩子空间投影（或跨波段光谱先验），并始终同步审计 **`SAM` 与单像素光谱曲线**。
3. **坑点 3（有噪实测数据继续使用无正则硬 DDNM）**：❌ 把 `SNR=25 dB` 观测噪声直接经 $R^\dagger$ 放大灌入重建图，还因为 `||RZ - X_noisy||` 很小而误判收敛更好 → ✅ 必须按观测噪声方差 $\sigma_y^2$ 启用 **DDNM+ 噪声自适应正则**（$\mu_t \propto \sigma_y^2/\sigma_t^2$）。
4. **坑点 4（在 2D 空间退化投影里忽略伴随算子对齐）**：❌ 随便用双线性上采样代替模糊下采样的严格转置 $(\mathbf{B}S)^\top$，导致多步空间投影震荡或偏移 → ✅ 运行前先跑伴随内积强断言 $\langle \mathcal{A}(u), v \rangle = \langle u, \mathcal{A}^\top(v) \rangle$（今日实测相对误差 `2.00e-15`）。
5. **坑点 5（SVD 子空间基底从含重噪的 `LR-HSI` 盲目取过大秩 $p$）**：❌ 把 `p` 设成 `15~20` 把噪声主成分也吸收进基底 $E$ → ✅ 用奇异值能量拐点（或 HySime 自动估秩）将 $p$ 控制在 `4~8` 之间。

**前沿延展 / 课题创新伏笔**：扩散模型通过生成先验与物理投影打破了传统回归网络的“均值模糊”魔咒，但即便压缩到 25~30 步 DDIM，单图推理仍比单次前向网络慢一个数量级；同时在高分辨率遥感大图上，扩散 U-Net 内部的自注意力依然面临 $O(L^2)$ 显存墙——明天 **Day 37** 将切入 **状态空间模型（Mamba）用于 HSI-MSI 融合**，看 $O(L)$ 线性复杂度的选择性扫描如何用单次前向捕捉全局空间-光谱长程依赖。

---

### 1.2 代码实践 / 实验现象

**实验目的**：编写零大模型依赖、秒级可复现的验证脚本 [day36_diffusion_inverse_projection.py](../hsi_msi_fusion/code/day36_diffusion_inverse_projection.py)，在 $64\times 64\times 31$ 高光谱场景（$r=4, b=4$）下：① 强断言验证 DDNM 值域-零空间正交恒等式与空间伴随内积精度；② 在统一 30 步 DDIM 反向采样框架下，对比 5 种扩散逆问题范式在**无噪观测（Clean）**与**真实有噪观测（SNR = 25 dB）**上的精度、光谱保真与耗时。

#### 核心算法片段解读

```python
# 1. 光谱值域-零空间投影：reg=0 为严格 DDNM 伪逆，reg>0 为 DDNM+ 噪声自适应正则投影
def spectral_range_null_proj(z_hat, x_obs, r_mat, reg=0.0):
    b, h, w = z_hat.shape
    z_2d, x_2d = z_hat.reshape(b, -1), x_obs.reshape(r_mat.shape[0], -1)
    if reg <= 0.0:
        r_pinv = np.linalg.pinv(r_mat)
        z_proj = r_pinv @ x_2d + (np.eye(b) - r_pinv @ r_mat) @ z_2d
    else:
        z_proj = np.linalg.solve(r_mat.T @ r_mat + reg * np.eye(b), r_mat.T @ x_2d + reg * z_2d)
    return z_proj.reshape(b, h, w)

# 2. PLRDiff + DDNM+ 子空间反向采样核心循环（通道从 31 锐减至 p=5）
u, _, _ = np.linalg.svd(y_obs.reshape(b, -1), full_matrices=False)
e_basis = u[:, :subspace_rank]                  # (31, 5) 正交光谱基底
r_eff = r_mat @ e_basis                         # (4, 5)  等效 SRF，零空间仅剩 1 维
y_sub = np.einsum("bp,bhw->phw", e_basis, y_obs)
for k in range(steps, 0, -1):
    # Tweedie 先验去噪 -> DDNM+ 噪声自适应正则投影 -> DDIM 确定性反步
    reg_spec = 6.0 * (noise_sigma**2) / max(0.02, sig_t**2)
    gamma_spat = (sig_t**2) / (sig_t**2 + 8.0 * (noise_sigma**2))
    a_0_corr = spectral_range_null_proj(a_0_hat, x_obs, r_eff, reg=reg_spec)
    a_0_corr = spatial_range_proj(a_0_corr, y_sub, h_fft, ratio=4, gamma=max(0.15, gamma_spat), n_iters=3)
    eps_hat = (a_t - np.sqrt(ab_t) * a_0_corr) / sig_t
    a_t = np.sqrt(ab_prev) * a_0_corr + np.sqrt(max(0.0, 1.0 - ab_prev)) * eps_hat
```

**实际运行结果**（本地 Python 实测，`64×64×31`，`r=4`，`DDIM=30 步`；前置数学断言全部 `PASS`：光谱 Range-Null 误差 **`3.05e-16`**，空间伴随相对误差 **`2.00e-15`**）：

| 场景与采样范式 | mPSNR ↑ | SAM(°) ↓ | ERGAS ↓ | `||RZ - X||` | 单图耗时 (ms) | 关键机制解读 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **A1. 无噪 · 无物理约束自由扩散 (31ch)** | `12.44` | `44.96` | `19.46` | `0.14529` | `257.3` | 无观测牵引，光谱彻底幻觉 |
| **A2. 无噪 · DPS 似然梯度引导 (31ch)** | `19.19` | `16.41` | `9.35` | `0.01950` | `500.2` | 软梯度步收敛慢于解析投影 |
| **A3. 无噪 · DDNM 硬值域投影 (31ch)** | `20.09` | `14.86` | `8.45` | `0.00006` | `2170.4` | 值域精确但 **27 维光谱零空间失控** |
| **A4/A5. 无噪 · PLRDiff 子空间扩散 (5ch)** | **`38.91`** | **`2.54`** | **`1.83`** | **`0.00006`** | **`258.8`** | 零空间压缩至 1 维：**`+18.82 dB`、`8.4×` 提速** |
| **B3. 有噪(25dB) · DDNM 硬投影 (31ch)** | `19.83` | `15.47` | `8.70` | `0.00705` | `2379.1` | 零空间失控 + 观测噪声灌入 |
| **B4. 有噪(25dB) · PLRDiff + 硬 DDNM (5ch)** | `29.83` | `4.95` | `3.20` | `0.00659` | `292.1` | 含噪残差最低，但**硬贴噪声掉 2.46 dB** |
| **B5. 有噪(25dB) · PLRDiff + DDNM+ (5ch)** | **`32.29`** | **`3.85`** | **`2.56`** | `0.01088` | **`155.7`** | Wiener 噪声阻尼追回 **`+2.46 dB` / `-1.10°`** |

- **实验边界**：
  1. 本脚本采用 HR-MSI 引导边缘保持局部滤波作为扩散先验代理，旨在零大模型权重依赖下精确隔离并验证 **“值域-零空间分解 × 噪声自适应阻尼 × 低秩子空间降维”** 的核心数学机制；真实遥感场景接入预训练 2D 遥感扩散 U-Net（如 `PLRDiff` 官方权重）后，在复杂纹理（无 HR-MSI 对应细节的阴影区）上的生成能力会进一步增强，但单步前向耗时也会从毫秒级升至秒级。
  2. 实验假设已知精确 PSF 与 SRF（非盲场景）；当 PSF/SRF 未知时需结合 Week 7 盲融合交替核估计。

---

#### 6. 交互式即时自测与费曼闭卷检验

```il-quiz
{
  "title": "今日核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "【直觉辨析】在今天的无噪实测中，全波段 31 通道 DDNM 已经把 ||RZ - X|| 压到 0.00006，为什么 mPSNR 却仍卡在 20.09 dB，而 5 通道 PLRDiff 飙升到了 38.91 dB？",
      "options": [
        "因为 31 通道矩阵不能求伪逆",
        "因为 R 是 4×31 矩阵，全波段存在 27 维光谱零空间不受 MSI 约束；PLRDiff 先用 SVD 光谱基底降维至 p=5，把零空间压缩到仅 1 维并锁死了光谱流形",
        "因为 PLRDiff 偷偷用了地面真值 Z 来算 SVD"
      ],
      "answer": 1,
      "explain": "SVD 基底 E 仅从低分观测 LR-HSI 提取（零真值泄漏），却把光谱自由度从 31 压到 5，使 4 波段 MSI + 空间约束几乎完全决定整个立方体，彻底抑制 27 维零空间光谱幻觉。"
    },
    {
      "q": "【公式/投影域】在 DDIM 反向扩散的每一步，DDNM 的值域-零空间物理投影必须作用在哪个变量上？",
      "options": [
        "直接作用在当前强含噪状态 Z_t 上，用洁净观测覆盖 Z_t 的值域",
        "先通过 Tweedie 公式计算一步洁净估计 Z_{0|t}，在洁净域做值域-零空间投影后再由 DDIM 公式映射回 Z_{t-1}",
        "只在最后一步 t=0 做一次后处理，前 29 步完全自由扩散"
      ],
      "answer": 1,
      "explain": "物理观测 Y=ZBS、X=RZ 定义在洁净图像 Z_0 上；直接覆盖含噪 Z_t 会破坏扩散噪声分布，只在 t=0 投影则会导致前期轨迹已彻底跑偏无法挽回。"
    },
    {
      "q": "【工程踩坑】在真实有噪观测（SNR = 25 dB）下，为什么 PLRDiff + 硬 DDNM 的 ||RZ - X_noisy|| 比 DDNM+ 更小，真实 mPSNR 却反低了 2.46 dB？",
      "options": [
        "因为硬 DDNM 强行把含噪观测 X_noisy 经伪逆 R^+ 原样贴入值域，相当于把观测噪声放大灌进重建图像，必须改用 DDNM+ 的噪声自适应阻尼投影",
        "因为 DDNM+ 运行步数比硬 DDNM 多了 10 倍",
        "因为 SNR = 25 dB 时 PSNR 最高只能达到 29 dB"
      ],
      "answer": 0,
      "explain": "在含噪场景下，一味追求 ||RZ - X_noisy|| → 0 就是对观测噪声过拟合；DDNM+ 通过随 σ_y²/σ_t² 增大的正则权重主动放松值域约束，让先验滤除观测噪声。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **通俗直觉**：请用自己的话解释为什么扩散模型能克服 CNN/Transformer 回归网络的“高频模糊”，以及 **DPS（似然梯度）** 与 **DDNM（值域-零空间投影）** 在“给扩散模型套物理缰绳”上的核心区别是什么？
2. **公式 / 机制推导**：不看笔记，写出 DDNM 光谱投影公式 $\bar{Z}_{0|t} = R^\dagger X + (I - R^\dagger R)\hat{Z}_{0|t}$，一步证明 $R\bar{Z}_{0|t} = X$，并推导出当观测含噪 $X_{\text{obs}} = RZ + N_m$ 时它为何会放大噪声、以及如何退化回 [Day 17 HQS 闭式解](./2026-12-14-deep-unfolding-hqs-mogdcn.md)？
3. **边界与工程权衡**：为什么说 `PLRDiff` 的低秩子空间分解 $Z = E A$ 同时解决了扩散模型在 HSI-MSI 融合中的**“跨传感器泛化”、“光谱幻觉”与“推理太慢”**三大顽疾？它又会在什么极端地物场景下出现精度天花板？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：判别式网络最小化像素 L1/L2 误差本质上输出条件期望 $\mathbb{E}[Z|Y,X]$，高频细节多峰平均后必然发虚；扩散模型采样自真实数据分布，能生成锐利纹理。DPS 沿观测误差负梯度走软步长（兼容噪声与非线性算子但收敛慢、需调步长），DDNM 利用线性算子伪逆将观测值域直接替换、仅让扩散填补零空间（无噪一步到位，有噪需加 DDNM+ 阻尼）。
2. **第 2 题要点**：由 $R R^\dagger = I_b$，左乘得 $R\bar{Z}_{0|t} = (RR^\dagger)X + (R - RR^\dagger R)\hat{Z}_{0|t} = X$。含噪时 $R^\dagger X_{\text{obs}} = R^\dagger R Z + R^\dagger N_m$，若 $R$ 存在小奇异值则 $R^\dagger$ 按 $\sigma_{\min}^{-1}$ 放大噪声。改为求解带正则项 $\mu_t \propto \sigma_y^2/\sigma_t^2$ 的近端问题，即得 $(R^\top R + \mu_t I)^{-1}(R^\top X_{\text{obs}} + \mu_t \hat{Z}_{0|t})$——与 Day 17 HQS 光谱闭式步完全同构！
3. **第 3 题要点**：① **跨传感器**：无论 $B=31$ 还是 $128$，统一投影到固定维数 $p$ 的系数空间，预训练 2D 扩散先验无需重训；② **防光谱幻觉**：光谱零空间从 $B-b$ 坍缩至 $p-b$，且重建严格落在 `LR-HSI` 基底 $E$ 张成的物理流形内；③ **提速**：通道数缩减 $B/p$ 倍（今日实测提速 `8.4×`）。**局限**：若场景中存在占比极小（仅占几个像素）但光谱极其独特的罕见异常目标，可能在 `LR-HSI` SVD 截断时被丢出前 $p$ 个主成分，形成不可恢复的截断误差。

</details>

## 2. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览
<!-- 生成图片后保存至 assets/cards/YYYY-MM/YYYY-MM-DD_XX_功能.png，并用相对路径回写到此处，确保 GitHub 与 github.io 均可访问 -->
<!-- 示例：![01 封面](../assets/cards/2027-01/2027-01-02_01_cover.png) -->

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

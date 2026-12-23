---
date: 2026-11-28
week: Week 1
track: hsi-msi
type: study
topic: Day 1 - HSI-MSI 成像特性与物理退化模型 Y=ZBS / X=RZ
summary: 从光子预算权衡出发，用矩阵展开与左右乘讲透 HSI-MSI 双路物理退化模型与 MAP 逆问题框架。
tags: [HSI-MSI, 退化模型, 矩阵展开, NumPy]
hasCards: true
status: generated
---

# 2026-11-28｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **光子预算硬约束**：在曝光时间 $\Delta t$ 受限且信噪比底线 $E$ 不可破的前提下，$E \propto \Delta x \Delta y \cdot \Delta \lambda \cdot \Delta t$ 决定了单颗传感器无法同时兼得高空间分辨率（小 $\Delta x \Delta y$）与高光谱分辨率（窄 $\Delta \lambda$），HSI-MSI 融合本质是跨传感器的信息互补。
> 2. **Mode-3 展开与左右乘解耦**：将三维立方体 $\mathcal{Z}\in\mathbb{R}^{H\times W\times B}$ 按「行＝波段，列＝像素」展开为 $Z\in\mathbb{R}^{B\times HW}$ 后，**左乘 $R$ 只混波段（光谱退化 $X=RZ$）**，**右乘 $\mathbf{B}S$ 只混像素（空间退化 $Y=Z\mathbf{B}S$）**，空间与光谱退化在代数上完全解耦。
> 3. **高度欠定的 MAP 逆问题**：以 CAVE（$B=31, b=3, r=8$）为例，双路观测总量仅占未知数的 $11.24\%$，必须引入先验正则项 $\Phi(Z)$；整个领域从传统 ADMM、纯深度学习、深度展开到盲融合的演进，本质都是在升级 $\Phi(Z)$ 或放宽“退化核已知/严格配准”的理想假设。

**位置与权威来源**：Week 1 Day 1（物理模型奠基）。核心来源：Yokoya et al. (*IEEE GRSM*, 2017) *Hyperspectral and Multispectral Data Fusion*；Dian et al. (*Information Fusion*, 2021) *Recent Advances and New Guidelines on Hyperspectral and Multispectral Image Fusion*。

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Hyperspectral-Image-Super-Resolution-Benchmark](https://github.com/junjun-jiang/Hyperspectral-Image-Super-Resolution-Benchmark) | Junjun Jiang / GitHub | 系统梳理 HSI-MSI 融合经典与深度学习基线，含 Yokoya 2017 综述索引 |
| 必读 | [HIF Benchmarking Framework](https://github.com/magamig/hif-benchmarking) | KU Leuven / GitHub | 展示如何在统一退化算子 B/S/R 下生成 4×/8×/16× 模拟数据并对比算法 |
| 选读 | [Hyperspectral and Multispectral Data Fusion 资源页](https://naotoyokoya.com/Chikusei.html) | Naoto Yokoya / 个人主页 | 配套 IEEE GRSM 综述作者的公开数据与退化实验工具箱 |
| 选读 | [Open Remote Sensing 遥感融合知识库](https://openremotesensing.net/) | OpenRemoteSensing | 汇总遥感超分与融合领域的公开协议、评测代码与教程 |
| 选读 | [Hyperspectral-Imaging 精选论文与代码列表](https://github.com/xianchaoxiu/Hyperspectral-Imaging) | GitHub 社区 | 按去噪、融合、解混、张量分解分类梳理代表作 |

</details>

---

#### 1. 物理本质：空间-光谱分辨率权衡

普通 RGB 图像只在红、绿、蓝 3 个宽波段采样，而地物在不同波长下的反射率曲线就像**“光谱指纹”**（例如真草坪与绿色塑料草坪在 RGB 下相近，但在近红外波段反射率截然不同）。

- **高光谱图像（HSI）**：在连续光谱范围（如 400~2500 nm）划分出数十到数百个极窄波段（带宽常为 5~10 nm），每个像素都是一条精细的光谱曲线。
- **多光谱图像（MSI）**：划分出少量较宽的离散波段（通常 3~8 个，如 RGB 或 RGB+NIR），光谱信息粗略，但空间细节锐利。

光学传感器每个像元在单次曝光中收集到的入射光能量近似满足：

$$
E \propto \Delta x \Delta y \cdot \Delta \lambda \cdot \Delta t
$$

| 参数 | 名称 | 物理意义与具体作用 |
| :--- | :--- | :--- |
| **$E$** | 单像元接收光子能量 | 决定成像的**信噪比（SNR）**。光子太少会被噪声淹没，因此 $E$ 必须高于硬件底线。 |
| **$\Delta x, \Delta y$** | 瞬时视场空间尺度 | 单像素覆盖的地面长宽（如 1 m vs 30 m）。**越小，空间分辨率越高**。 |
| **$\Delta \lambda$** | 单波段光谱带宽 | 单通道接收的波长范围（如 10 nm vs 100 nm）。**越窄，光谱分辨率越高**。 |
| **$\Delta t$** | 曝光 / 积分时间 | 传感器对同一地面的持续感光时间。受限于平台高速运动导致的拖影，存在上限。 |

在 $\Delta t$ 受限且需保证 $E$ 不低于信噪比底线的前提下，$\Delta x \Delta y$ 与 $\Delta \lambda$ 形成硬性权衡：

| 传感器类型 | 光谱带宽 $\Delta \lambda$ | 瞬时视场 $\Delta x \Delta y$ | 成像结果 | 优缺点 |
| :--- | :--- | :--- | :--- | :--- |
| **高光谱传感器** | 极窄（几十~几百波段） | 被迫**放大**以凑够光子 | **LR-HSI**（低空间、高光谱） | 光谱指纹准，但空间像元糊 |
| **多光谱传感器** | 较宽（3~8 波段） | 可以做**很小** | **HR-MSI**（高空间、低光谱） | 空间纹理清，但光谱信息少 |

**融合目标**：将同一场景的 LR-HSI（精细光谱）与 HR-MSI（清晰空间）互补融合，重建出高空间、高光谱的 **HR-HSI**。

---

#### 2. 相邻任务边界与处理流程（多视角拆解）

| 任务名称 | 输入数据 | 物理约束方程 | 核心特点与难点 |
| :--- | :--- | :--- | :--- |
| **HSI-MSI 融合** | LR-HSI（$B$ 波段，31~200+）+ HR-MSI（$b$ 波段，3~8） | 双路：$Y=ZBS$ 且 $X=RZ$ | **主攻方向**。高维光谱保真；MSI 往往只覆盖部分光谱范围，对未覆盖波段的外推与退化核/配准误差极具挑战。 |
| **Pansharpening（全色锐化）** | LR-MSI（4~8 波段）+ HR-PAN（1 波段全色灰度图） | 双路（$b=1$ 特例）：$Y=ZBS$ 且 $P=r^\top Z$ | 可视为 HSI-MSI 融合的低维特例；无真值下的尺度域偏移（降尺度 vs 全分辨率）是核心痛点，Wald 协议与 QNR 均沿用至此。 |
| **单图 HSI 超分（Single-HSI SR）** | 仅 LR-HSI，无高分辅助图 | **单路**：仅 $Y=ZBS$ | 缺乏真实高分边缘锚点，高倍率（$r \ge 4$）下极易过平滑或产生纹理幻觉，定量遥感可靠性弱于多源融合。 |

点击下方标签页，逐一对比三类相邻任务的完整处理流程与核心差异：

<div class="il-tabs" data-title="三类相邻高光谱/遥感超分任务处理流程对比">
<section data-tab="HSI-MSI 图像融合">

```text
LR-HSI (h×w×B) ──┐
                 ├──► 1.预处理/配准 ──► 2.双分支特征提取/对齐 ──► 3.跨模态空间-光谱融合 ──► HR-HSI (H×W×B)
HR-MSI (H×W×b) ──┘
```

1. **输入与预处理**：剔除水汽吸收/坏波段、统一辐射归一化与空间配准（监督训练期按 $Y=ZBS$、$X=RZ$ 合成训练对）。
2. **对齐与特征提取**：将 LR-HSI 上采样至 $H \times W \times B$，或用双分支分别提取 LR-HSI 的精细光谱特征与 HR-MSI 的高频空间边缘特征。
3. **跨模态融合重建**：传统/深度展开路线交替优化空间保真项、光谱保真项与先验项；纯深度学习路线通过 CNN / Transformer / Mamba / Diffusion 将 $b$ 通道空间细节映射到 $B$ 通道立方体。
4. **输出与评测**：输出 **HR-HSI**（$H \times W \times B$），用 `PSNR / SSIM / ERGAS / Q2n` 与核心光谱指标 **`SAM`** 评测，辅以伪彩色图、残差热力图与单像素光谱曲线。

</section>
<section data-tab="Pansharpening（全色锐化）">

```text
LR-MSI (h×w×b) ──► 上采样 ──┐
                           ├──► 2.提取PAN高频细节 ──► 3.按波段增益注入/残差融合 ──► HR-MSI (H×W×b)
HR-PAN (H×W×1) ────────────┘
```

1. **输入与 Wald 协议预处理**：真实卫星无 HR-MSI 真值，训练期需按 **Wald's Protocol** 将原图整体再降采样一次，用原始 LR-MSI 作“伪真值”。
2. **上采样与细节提取**：将 LR-MSI 上采样至 HR-PAN 尺寸（$H \times W \times b$），并从单通道 HR-PAN 中剥离纯空间高频细节（如 $P - P_L$）。
3. **细节注入或残差融合**：传统方法（CS 成分替换 / MRA 多分辨率分析）按波段增益 $g_k$ 注入高频细节 $\hat{Z}_k = \tilde{Y}_k + g_k (P - P_L)$；深度学习（如 PanNet / FusionNet）拼接输入并预测高频残差加回上采样 MSI。
4. **输出与评测**：输出 **HR-MSI**（$H \times W \times b$，$b=4\sim 8$），分降尺度有参考（PSNR/SAM/ERGAS/Q2n）与全分辨率无参考（$D_\lambda, D_s, \text{QNR}$）两套评测。

</section>
<section data-tab="单图 HSI 超分（Single-HSI SR）">

```text
LR-HSI (h×w×B) ──► 1.浅层特征提取 ──► 2.光谱-空间联合先验建模 ──► 3.特征上采样(×r) + 全局残差 ──► HR-HSI (H×W×B)
```

1. **输入与退化对构造**：仅输入单张 **LR-HSI**（无需配准与 SRF），训练期仅施加空间退化 $Y = ZBS + N_h$。
2. **光谱-空间联合建模**：利用 3D 卷积、分组光谱卷积或空间-光谱 Transformer 挖掘高光谱自身相邻波段强相关性与局部空间先验。
3. **特征上采样重建**：经亚像素卷积（PixelShuffle）或转置卷积将空间尺寸放大 $r$ 倍，叠加全局跳跃连接 $\hat{Z} = \text{Bicubic}(Y) + \text{Net}_{\text{residual}}(Y)$。
4. **输出与评测**：输出 **HR-HSI**（$H \times W \times B$），用 PSNR / SSIM / SAM / ERGAS 评测；但在高倍率（$r \ge 4$）下缺少真实高分边缘约束，易产生纹理幻觉。

</section>
</div>

---

#### 3. 数学表示：三维立方体与二维矩阵展开（分步手算推演）

设空间下采样倍率为 $r$（$H = r \cdot h,\ W = r \cdot w$），且 $b \ll B,\ hw \ll HW$：
- **三维张量视角**：目标 HR-HSI $\mathcal{Z} \in \mathbb{R}^{H \times W \times B}$，观测 LR-HSI $\mathcal{Y} \in \mathbb{R}^{h \times w \times B}$，观测 HR-MSI $\mathcal{X} \in \mathbb{R}^{H \times W \times b}$。
- **二维矩阵展开视角（行＝波段，列＝像素）**：
  - $Z \in \mathbb{R}^{B \times HW}$：每**列**是一个高分像素的完整光谱向量；每**行**是一个波段的二维图像拉直后的行向量。
  - $Y \in \mathbb{R}^{B \times hw}$，$X \in \mathbb{R}^{b \times HW}$。
  - 展开后，**对波段做线性变换＝左乘矩阵，对像素做线性变换＝右乘矩阵**。
- **读论文避坑**：部分论文采用转置定义 $Z \in \mathbb{R}^{HW \times B}$（行＝像素，列＝波段），此时公式会变为 $Y = SBZ$ 与 $X = ZR^\top$，读论文第一步需先核对维度定义。

点击下方分步推演器，以 **$H=2, W=2, B=3, b=2, r=2$** 为具体数值手算例，逐步看清三维展开与左右乘的对应关系：

<div class="il-stepper" data-title="数值手算例（H=2, W=2, B=3, b=2, r=2）：三维展开与左右乘解耦">
<section data-step="1. 构造三维立方体">

假设高分立方体 $\mathcal{Z} \in \mathbb{R}^{2 \times 2 \times 3}$ 包含 3 个波段的 $2 \times 2$ 图像：

- **波段 1**：$\begin{bmatrix} 10 & 20 \\ 30 & 40 \end{bmatrix}$
- **波段 2**：$\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$
- **波段 3**：$\begin{bmatrix} 100 & 200 \\ 300 & 400 \end{bmatrix}$

此时共有 $HW = 4$ 个高分空间像素 $(p_1, p_2, p_3, p_4)$，每个像素携带 $B = 3$ 维光谱。

</section>
<section data-step="2. Mode-3 二维展开">

将每个波段按 $(p_1, p_2, p_3, p_4)$ 行优先拉直为一行，得到二维展开矩阵 $Z \in \mathbb{R}^{3 \times 4}$：

$$
Z = \begin{bmatrix}
10 & 20 & 30 & 40 \\
1 & 2 & 3 & 4 \\
100 & 200 & 300 & 400
\end{bmatrix} \in \mathbb{R}^{3 \times 4}
$$

- **每一行**＝单个波段的完整空间图像（共 3 行）；
- **每一列**＝单个像素的完整光谱向量（共 4 列，如第 1 像素光谱为 $[10, 1, 100]^\top$）。

</section>
<section data-step="3. 左乘 R（光谱退化）">

设光谱响应矩阵 $R = \begin{bmatrix} 0.5 & 0.5 & 0 \\ 0 & 0.5 & 0.5 \end{bmatrix} \in \mathbb{R}^{2 \times 3}$，执行左乘 $X = R Z$：

$$
X = R Z = \begin{bmatrix} 5.5 & 11 & 16.5 & 22 \\ 50.5 & 101 & 151.5 & 202 \end{bmatrix} \in \mathbb{R}^{2 \times 4}
$$

- **列数仍为 4**：4 个高分像素各自独立计算、**空间分辨率完整保留**；
- **行数从 3 压到 2**：波段维被加权压缩，折回三维即为 $2 \times 2 \times 2$ 的 **HR-MSI**。

</section>
<section data-step="4. 右乘 BS（空间退化）">

设 2 倍空间平均下采样算子 $BS = [0.25, 0.25, 0.25, 0.25]^\top \in \mathbb{R}^{4 \times 1}$，执行右乘 $Y = Z (BS)$：

$$
Y = Z (BS) = \begin{bmatrix} 25 \\ 2.5 \\ 250 \end{bmatrix} \in \mathbb{R}^{3 \times 1}
$$

- **行数仍为 3**：3 个波段各自独立平均、**光谱维完整保留**；
- **列数从 4 压到 1**：空间像素被模糊降采样，折回三维即为 $1 \times 1 \times 3$ 的 **LR-HSI**。

</section>
</div>

---

#### 4. 物理退化观测模型逐项精推

为建立具体维度直觉，以下表格以 **$H=4,\ W=4\ (HW=16)$、$r=2 \Rightarrow h=2,\ w=2\ (hw=4)$、$B=31$、$b=3$** 为示例。

##### 4.1 空间退化模型
$$
\underbrace{Y}_{B \times hw} = \underbrace{Z}_{B \times HW} \cdot \underbrace{B}_{HW \times HW} \cdot \underbrace{S}_{HW \times hw} + \underbrace{N_h}_{B \times hw}
$$

| 参数 | 维度（示例） | 名称 | 物理含义与数学作用 |
| :--- | :--- | :--- | :--- |
| **$Z$** | $B \times HW$（$31 \times 16$） | **目标 HR-HSI** | 待重建理想图像。第 $i$ 行为第 $i$ 波段的拉直图像，第 $p$ 列为第 $p$ 像素的完整光谱。 |
| **$B$** | $HW \times HW$（$16 \times 16$） | **空间模糊算子（PSF）** | 模拟光学衍射、像差、大气扰动与像元积分带来的空间低通模糊。元素 $B_{p,q}$ 为像素 $p$ 对模糊后像素 $q$ 的权重贡献，能量守恒下每列之和为 $1$。周期边界下 $B$ 为**块循环矩阵（BCCB）**，可被 2D-FFT 对角化（传统方法与深度展开快速求解伏笔）。 |
| **$S$** | $HW \times hw$（$16 \times 4$） | **空间下采样算子** | 极稀疏 0-1 抽样矩阵，**每列仅有一个 `1`**，按步长 $r$ 从 $HW$ 列中抽出 $hw$ 列。部分论文将 $BS$ 合并记为 $H$ 或 $P$。 |
| **$N_h$** | $B \times hw$（$31 \times 4$） | **LR-HSI 观测噪声** | 传感器热噪声、读出噪声等，经典建模为零均值、方差 $\sigma_h^2$ 的高斯白噪声。 |
| **$Y$** | $B \times hw$（$31 \times 4$） | **观测 LR-HSI** | 实际拍到的低空间、高光谱观测矩阵。 |

- **为什么 $B, S$ 右乘？**：$(ZB)_{i,q} = \sum_{p=1}^{HW} Z_{i,p} B_{p,q}$ —— 波段 $i$ 固定，仅在空间像素间做二维加权模糊，波段间不串扰。
- **为什么必须先 $B$ 后 $S$？**：物理上先低通模糊抗混叠再离散抽样；代数上 $ZSB$ 维度不匹配且 $ZBS \neq ZSB$。
- **工程实现避坑**：实际代码**绝不显式构造** $HW \times HW$ 矩阵 $B$（$512 \times 512$ 图像需 270 GB 显存），而是用 `conv2d` 或 `2D-FFT` 实现 $ZB$，用步长切片 `[:, ::r, ::r]` 实现 $S$。后续求梯度高频用到的转置算子对应为：**$S^\top$＝补零上采样**，**$B^\top$＝180° 翻转核卷积**（对称高斯核下 $B^\top = B$）。

##### 4.2 光谱退化模型
连续物理本源为滤光片透过率曲线 $r_k(\lambda)$ 的加权积分，离散化为矩阵左乘：

$$
X_k(u, v) = \int r_k(\lambda)\, Z(u, v, \lambda)\,\mathrm{d}\lambda \approx \sum_{j=1}^{B} R_{k,j}\, Z_j(u, v)
$$

$$
\underbrace{X}_{b \times HW} = \underbrace{R}_{b \times B} \cdot \underbrace{Z}_{B \times HW} + \underbrace{N_m}_{b \times HW}
$$

| 参数 | 维度（示例） | 名称 | 物理含义与数学作用 |
| :--- | :--- | :--- | :--- |
| **$R$** | $b \times B$（$3 \times 31$） | **光谱响应函数矩阵（SRF）** | 元素 $R_{k,j}$ 为多光谱第 $k$ 通道对高光谱第 $j$ 窄波段的透过率权重。满足**非负性**（$R_{k,j} \ge 0$）与常见**行归一化**（$\sum_j R_{k,j} = 1$），呈带状分布（如 CAVE 用 Nikon D700 的 $3 \times 31$ 矩阵生成 RGB）。 |
| **$Z$** | $B \times HW$（$31 \times 16$） | **目标 HR-HSI** | 与空间退化共享同一未知目标。 |
| **$N_m$** | $b \times HW$（$3 \times 16$） | **HR-MSI 观测噪声** | 多光谱观测噪声，方差 $\sigma_m^2$（通常 MSI 进光量大，$\sigma_m^2 < \sigma_h^2$）。 |
| **$X$** | $b \times HW$（$3 \times 16$） | **观测 HR-MSI** | 实际拍到的高空间、低光谱观测矩阵。 |

- **为什么 $R$ 左乘？**：$(RZ)_{k,p} = \sum_{j=1}^{B} R_{k,j} Z_{j,p}$ —— 空间像素 $p$ 固定，仅对该像素自身的 $B$ 个波段做加权合成，像素间不串扰。
- **工程实现**：代码里可直接 `R @ Z`，或等价用权重固定为 $R$ 的 **1×1 卷积**实现。

##### 4.3 理想模型的 4 个隐含假设（对应后续前沿痛点）
1. 假设 $B, S, R$ 完全已知 $\rightarrow$ 失效时催生 **盲融合（Blind Fusion）**。
2. 假设 $Y$ 与 $X$ 严格逐像素配准 $\rightarrow$ 失效时催生 **未配准融合（Unregistered Fusion）**。
3. 假设 $B$ 空间不变且各波段一致 $\rightarrow$ 实际存在镜头色差与视场边缘模糊差异。
4. 假设噪声为简单加性高斯白噪声（AWGN）$\rightarrow$ 实际还存在泊松散粒噪声、条带噪声与坏波段。

---

#### 5. 病态逆问题、欠定观测沙盒与 MAP 求解框架

未知数总量为 $B \cdot HW$，已知观测总量为 $B \cdot hw + b \cdot HW = \left(\frac{1}{r^2} + \frac{b}{B}\right) B \cdot HW$。以 CAVE（$B = 31,\ b = 3,\ r = 8$）为例：

$$
\frac{\text{观测总数}}{\text{未知数总数}} = \frac{1}{8^2} + \frac{3}{31} \approx 1.56\% + 9.68\% = 11.24\%
$$

拖动下方交互沙盒滑块，实时感受下采样倍率 $r$、高光谱波段数 $B$ 与多光谱通道数 $b$ 如何决定问题的欠定程度：

```il-sim
{
  "title": "HSI-MSI 欠定观测数量比交互沙盒",
  "subtitle": "拖动倍率 r、高光谱波段数 B 与多光谱通道数 b，观察观测总数占未知数总数的比例变化",
  "params": [
    { "id": "r", "label": "空间下采样倍率 r", "min": 2, "max": 16, "step": 1, "value": 8 },
    { "id": "B", "label": "高光谱波段数 B", "min": 10, "max": 224, "step": 1, "value": 31 },
    { "id": "b", "label": "多光谱通道数 b", "min": 1, "max": 8, "step": 1, "value": 3 }
  ],
  "metrics": [
    { "label": "总观测数量比 (1/r² + b/B)", "expr": "(1 / (r^2) + b / B) * 100", "unit": "%", "precision": 2, "highlight": true },
    { "label": "LR-HSI 空间贡献 (1/r²)", "expr": "(1 / (r^2)) * 100", "unit": "%", "precision": 2 },
    { "label": "HR-MSI 光谱贡献 (b/B)", "expr": "(b / B) * 100", "unit": "%", "precision": 2 },
    { "label": "待先验补全比例", "expr": "max(0, (1 - 1 / (r^2) - b / B) * 100)", "unit": "%", "precision": 2 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "空间下采样倍率 r",
    "yLabel": "观测数量比 (%)",
    "xMin": 2,
    "xMax": 16,
    "steps": 14,
    "yMin": 0,
    "yMax": 60,
    "series": [
      { "label": "总观测比 (1/r² + b/B)", "expr": "min(60, (1 / (x^2) + b / B) * 100)", "color": "#6366f1" },
      { "label": "仅 LR-HSI (1/r²)", "expr": "min(60, (1 / (x^2)) * 100)", "color": "#f59e0b" },
      { "label": "仅 HR-MSI (b/B)", "expr": "min(60, (b / B) * 100)", "color": "#10b981" }
    ]
  },
  "insights": [
    { "when": "r >= 8", "text": "高倍率（r ≥ 8）下 LR-HSI 的像素占比 1/r² 跌破 1.6%，绝大多数空间信息必须依赖 HR-MSI 与强先验补全。" },
    { "when": "B >= 100", "text": "上百波段星载高光谱（如 PaviaU/Chikusei）使 b/B 进一步萎缩，光谱低秩与子空间先验成为求解刚需。" },
    { "when": "b == 1", "text": "当 b = 1 时退化为全色锐化（Pansharpening）或高光谱全色锐化，跨波段光谱外推难度显著上升。" },
    { "when": "r <= 4", "text": "较低倍率（r ≤ 4）下 LR-HSI 保留了较多空间采样（≥6.25%），融合重建难度相对温和。" }
  ]
}
```

方程数远少于未知数，属于高度欠定的**病态逆问题（Ill-posed Inverse Problem）**，存在无穷多满足观测方程的解。必须在最大后验概率（MAP）框架下引入先验知识，统一为能量最小化问题：

$$
\min_{Z}\ \underbrace{\frac{1}{2}\|Y - ZBS\|_F^2}_{\text{空间保真项}} + \underbrace{\frac{\lambda}{2}\|X - RZ\|_F^2}_{\text{光谱保真项}} + \underbrace{\mu\,\Phi(Z)}_{\text{先验正则项}}
$$

| 符号 / 项 | 名称 | 详细作用与深层原理 |
| :--- | :--- | :--- |
| **$\|\cdot\|_F^2$** | **Frobenius 范数平方** | 矩阵所有元素平方和 $\sum_{i,j} A_{i,j}^2$。源于高斯白噪声最大似然取负对数后天然得到的 L2 平方误差。 |
| **$\frac{1}{2}$** | 求导简化系数 | 对 $Z$ 求梯度时与平方求导产生的 `2` 约掉，使梯度表达式更简洁。 |
| **$\|Y - ZBS\|_F^2$** | **空间数据保真项** | 约束重建 $Z$ 经空间退化后与 $Y$ 一致，保证**光谱不漂移、低频准确**。 |
| **$\|X - RZ\|_F^2$** | **光谱数据保真项** | 约束重建 $Z$ 经光谱压缩后与 $X$ 一致，保证**空间边缘与纹理锐利**。 |
| **$\lambda > 0$** | **双路平衡权重** | 理论上 $\lambda = \sigma_h^2 / \sigma_m^2$（噪声越小权重越大）。过大易光谱失真（SAM 变差），过小则空间发糊。 |
| **$\Phi(Z)$** | **先验正则项** | 约束解符合真实高光谱结构（如光谱低秩、空间总变分 TV、端元-丰度非负稀疏），将无穷解缩小到唯一合理解。 |
| **$\mu > 0$** | **正则化强度系数** | 权衡“相信物理观测”与“相信先验”。过大导致过平滑丢失细节，过小压不住噪声放大。 |

**从物理公式到四大主流融合架构的全景映射**：

```text
观测输入：Y (LR-HSI) + X (HR-MSI)
  │
  ├──► [1. 传统优化方法]（Week 2）
  │      └─ 手工设计先验 Φ(Z) → 用 ADMM / PGD 反复迭代求 Z
  │
  ├──► [2. 纯数据驱动深度学习]（Week 3~4）
  │      └─ CNN / Transformer 端到端黑盒直接映射 (Y, X) → Z
  │
  ├──► [3. 模型驱动深度展开 Deep Unfolding]（Week 3）
  │      └─ 优化迭代步展开为网络层：每层 = 物理梯度步 + 网络先验步（兼顾可解释性与高精度）
  │
  └──► [4. 盲融合 / 无监督 / 未配准前沿]（Week 7~10 创新切入点）
         └─ B, S, R 未知或无 GT → 联合估计退化核 + 退化一致性自监督损失
```

其中，**模型驱动深度展开（Deep Unfolding，如 MHF-Net / MoG-DCN）**直接由上述目标函数的近端梯度下降（PGD）迭代步展开而来：

$$
Z^{(k+1)} = \operatorname{Prox}_{\eta\mu\Phi}\!\Big(\, Z^{(k)} - \eta \big[\underbrace{(Z^{(k)}BS - Y)S^\top B^\top}_{\text{空间保真梯度}} + \underbrace{\lambda R^\top (R Z^{(k)} - X)}_{\text{光谱保真梯度}}\big]\,\Big)
$$

括号内由物理算子 $B, S, R$ 及其转置精确更新，括号外的先验近端算子 $\operatorname{Prox}_{\eta\mu\Phi}(\cdot)$ 用可学习的 CNN / Transformer 去噪模块替代，将 $K$ 步迭代堆叠为端到端可训练网络。

---

### 1.2 代码实践 / 实验现象

**实验目的**：用 25 行纯 NumPy 代码核对三维高光谱立方体 `(H, W, B)` 与二维展开矩阵 `Z (B, H*W)` 之间的互转，以及左乘 `R`（光谱退化）、右乘 `BS`（空间退化）的维度与数值一致性。

```python
import numpy as np

# 构造三维高光谱立方体 (H=2, W=2, B=3)
cube = np.stack([
    np.array([[10, 20], [30, 40]], dtype=float),
    np.array([[1, 2], [3, 4]], dtype=float),
    np.array([[100, 200], [300, 400]], dtype=float),
], axis=-1)
H, W, B = cube.shape

# 1. 三维立方体 (H, W, B) -> 二维展开矩阵 Z (B, H*W)
# 注意：必须先 transpose(2, 0, 1) 把波段维挪到第 0 维，切勿直接 cube.reshape(B, H * W)
Z = cube.transpose(2, 0, 1).reshape(B, H * W)

# 2. 光谱退化 X = R @ Z  (b=2, B=3)
R = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]])
X = R @ Z                                  # (2, 4)
X_cube = X.reshape(2, H, W).transpose(1, 2, 0)  # (2, 2, 2)

# 3. 空间退化 Y = Z @ (B @ S)  (r=2 均值下采样)
BS = np.full((H * W, 1), 0.25)
Y = Z @ BS                                 # (3, 1)
Y_cube = Y.reshape(B, 1, 1).transpose(1, 2, 0)  # (1, 1, 3)

# 4. 二维矩阵 Z 还原回三维立方体
cube_back = Z.reshape(B, H, W).transpose(1, 2, 0)
assert np.allclose(cube, cube_back)
print("Z:", Z.shape, "| X_cube:", X_cube.shape, "| Y_cube:", Y_cube.shape)
```

- **避坑点**：三维转二维时漏掉 `transpose(2, 0, 1)` 直接 `reshape(B, H*W)` 会把像素与波段交错打乱；同时工程中绝不显式构造 $HW \times HW$ 的模糊矩阵 $B$，而是用 `conv2d` 或 `2D-FFT` 等价实现（详见明日 [Day 2 空间退化算子与 SRF 工程建模](./2026-11-29-psf-fft-srf.md)）。
- **实验指标 / 对比图路径**：（首日理论验证，暂无需图像）

---

#### 6. 交互式即时自测与费曼检验

```il-quiz
{
  "title": "Day 1 核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "在「行＝波段，列＝像素」的展开约定 Z ∈ R^(B×HW) 下，为什么光谱响应矩阵 R 必须左乘，而空间模糊/下采样 BS 必须右乘？",
      "options": [
        "纯属论文书写习惯，左右互换结果完全一样",
        "左乘 R 对 Z 的行（波段）做线性组合且像素间不串扰；右乘 BS 对 Z 的列（空间像素）做线性组合且波段间不串扰",
        "因为矩阵 R 是方阵，只有左乘才能保持维度不变"
      ],
      "answer": 1,
      "explain": "Z 的行索引是波段、列索引是像素。左乘 R (b×B) 固定像素列、加权混合波段行；右乘 BS (HW×hw) 固定波段行、加权混合像素列，两者在代数上完全解耦。"
    },
    {
      "q": "将形状为 (H, W, B) 的 NumPy 高光谱立方体展开为 (B, H*W) 的二维矩阵 Z 时，最容易踩的工程坑是什么？",
      "options": [
        "直接调用 cube.reshape(B, H*W) 而忘记先 transpose(2, 0, 1)",
        "使用 float64 会导致矩阵乘法无法执行",
        "必须先把 B 维度 pad 到 2 的幂次"
      ],
      "answer": 0,
      "explain": "NumPy 默认行优先（C-order）按内存顺序拉直。若不先 transpose(2, 0, 1) 把波段轴换到最前，直接 reshape(B, H*W) 会把不同像素和不同波段的数值交错打乱。"
    },
    {
      "q": "以 CAVE（B=31, b=3, r=8）为例，双路观测总量占未知数的比例约为 11.24%。这一数字说明了什么？",
      "options": [
        "说明两路观测已经提供了 11.24% 的独立约束，只需线性最小二乘即可求得唯一解",
        "说明方程数远少于未知数，属于高度欠定的病态逆问题，必须引入先验正则项 Φ(Z) 或数据先验缩小解空间",
        "说明只要增大曝光时间就能让观测数量比达到 100%"
      ],
      "answer": 1,
      "explain": "11.24% 只是特定参数下的观测数量比（甚至不代表独立约束比例），方程数远小于未知数，存在无穷多满足 Y=ZBS 与 X=RZ 的可行解，必须依靠先验 Φ(Z) 筛选唯一合理解。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，核对理解深度）**

1. **物理直觉**：如何用一句话向外行解释“为什么卫星拍不出既清晰又带几百个波段的照片”？
2. **公式维度**：不看笔记，能否直接说出 $Z, B, S, R$ 的维度，以及为何 $B, S$ 在右乘、$R$ 在左乘？
3. **逆问题理解**：为何仅靠 $Y = ZBS$ 与 $X = RZ$ 解不出唯一 $Z$？先验项 $\Phi(Z)$ 起什么作用？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **物理直觉解答**：就像在暗处拍照需要“进光量”一样，卫星高速飞行、曝光时间有限，如果把光线拆成几百个极窄的颜色通道，每个通道分到的光就太微弱了，只能把像素格子做大来凑够光子（画面变糊）；反之想拍得极清晰（像素格子极小），就只能合并成少数几个宽颜色通道来凑光。两者受限于总光子能量与信噪比，无法单靠一颗传感器同时兼得。
2. **公式维度与左右乘解答**：
   - 按「行＝波段，列＝像素」展开：$Z \in \mathbb{R}^{B \times HW}$（目标 HR-HSI）、$B \in \mathbb{R}^{HW \times HW}$（空间 PSF 模糊算子）、$S \in \mathbb{R}^{HW \times hw}$（空间下采样算子）、$R \in \mathbb{R}^{b \times B}$（光谱响应函数 SRF 矩阵）。
   - $Z$ 的**列对应空间像素**，右乘 $B, S$ 只对列做线性组合（波段间不串扰）；$Z$ 的**行对应光谱波段**，左乘 $R$ 只对行做线性组合（像素间不串扰）。
3. **逆问题与先验项解答**：未知数总量为 $B \cdot HW$，而 $Y$ 和 $X$ 提供的总观测方程数仅为 $\left(\frac{1}{r^2} + \frac{b}{B}\right) B \cdot HW$（例如 CAVE 在 $r=8$ 时仅约 11.24%），属于高度欠定的**病态逆问题**。先验项 $\Phi(Z)$ 给解空间加上“真实高光谱图像应满足的规律”（如光谱低秩、空间局部平滑、非负/稀疏，或由深度网络学出的隐式分布先验），把无穷多个数学可行解约束、筛选到物理合理的清晰图像 $Z$。

</details>

## 2. 费曼复盘
- **今日最大收获 1（硬件权衡的物理本质）**：单颗光学传感器受限于曝光时间 $\Delta t$ 与最低信噪比底线（$E \propto \Delta x \Delta y \cdot \Delta \lambda \cdot \Delta t$），无法同时做到“像元极小”和“波段极窄”。HSI-MSI 图像融合本质上是在做**跨传感器的信息互补**——拿多光谱（HR-MSI）的清晰空间骨架，去填补高光谱（LR-HSI）上百个窄波段缺失的空间细节。
- **今日最大收获 2（矩阵展开与左右乘直觉）**：把三维高光谱立方体 $\mathcal{Z} \in \mathbb{R}^{H \times W \times B}$ 按「行＝波段，列＝像素」展开为 $Z \in \mathbb{R}^{B \times HW}$ 后，复杂的三维退化瞬间拆解成两条极简的线性代数规则：**左乘 $R$ 只混波段（光谱退化 $X = RZ$），右乘 $BS$ 只混像素（空间退化 $Y = ZBS$）**，二者完全解耦。
- **今日最大收获 3（一式看穿 12 周技术演进）**：双路观测方程只覆盖约 11% 的未知数自由度，是一个高度欠定的病态逆问题，必须靠先验正则项 $\Phi(Z)$ 缩小解空间。整个领域的演进（传统 ADMM → 纯数据驱动 CNN/Transformer → 模型驱动深度展开 Deep Unfolding → 盲融合/无监督前沿），本质上都是在围绕 MAP 能量函数 $\frac{1}{2}\|Y-ZBS\|_F^2 + \frac{\lambda}{2}\|X-RZ\|_F^2 + \mu\Phi(Z)$ 升级先验表达、或打破“退化核已知/严格配准”的理想假设。
- **今日踩坑 / 避坑点**：
  1. **论文记号转置坑**：部分论文把矩阵定义为 $Z \in \mathbb{R}^{HW \times B}$（行＝像素，列＝波段），此时公式会变成 $Y = SBZ$ 和 $X = ZR^\top$，读论文第一步务必先看维度定义。
  2. **代码实现两连坑**：三维转二维矩阵时必须先 `cube.transpose(2, 0, 1)` 再 `reshape(B, H*W)`，直接 `reshape` 会彻底打乱像素与波段；同时工程中绝不显式构造 $HW \times HW$ 的模糊矩阵 $B$，而是用 `conv2d` / `2D-FFT` 等价实现。
- **一句话总结（可做封面副标题）**：用两个矩阵乘法（$Y=ZBS,\ X=RZ$），一次性讲透高光谱-多光谱图像融合到底在融什么、为什么难解，以及它如何长出所有深度学习融合架构。

## 3. 今日知识卡片预览

共 6 张，均为 1080 × 1440 像素（3:4），以学术白、靛蓝与青蓝为统一视觉主题。

![01 封面 · 高光谱融合到底在融什么](../assets/cards/2026-11/2026-11-28_01_cover.png)

*01｜两路观测，共同寻找高空间、高光谱的目标图像。*

![02 核心直觉 · 空间采样与光谱带宽的权衡](../assets/cards/2026-11/2026-11-28_02_concept.png)

*02｜在曝光时间与信噪比约束下理解光子预算。*

![03 公式拆解 · 左乘混波段右乘混像素](../assets/cards/2026-11/2026-11-28_03_formula.png)

*03｜行是波段、列是像素；核对双路退化公式与变量维度。*

![04 重建架构 · 观测一致性与先验约束](../assets/cards/2026-11/2026-11-28_04_architecture.png)

*04｜观测总数与未知数总数之比约为 11.24%，仍需先验缩小解空间。*

![05 代码实践 · 先换轴再展开](../assets/cards/2026-11/2026-11-28_05_code.png)

*05｜10 行 NumPy 代码核对展开、双路退化与还原。*

![06 总结避坑 · 看目标查维度问先验](../assets/cards/2026-11/2026-11-28_06_summary.png)

*06｜用三条检查理解论文，并避免显式构造巨型模糊矩阵。*

> 卡片口径说明：11.24% 是给定参数下的观测数量比，不代表独立约束比例；先验帮助缩小解空间，不自动保证唯一解。代码结果用于维度与数值核对，未作为融合性能指标。

## 4. 今日总结与思考
- **底层脉络收束**：空间与光谱分辨率的权衡可从光子预算理解，融合则把两路不完整观测联合起来恢复同一目标。将目标展开为 B × HW 的矩阵 Z 后，左乘 R 混合波段，右乘模糊与采样算子处理空间；维度核对能帮助发现实现错误，但两路观测仍可能对应多个解，因此需要先验约束或监督学习来缩小解空间。
- **延伸思考与联想**：读融合论文时，应先核对目标、退化假设与矩阵方向，再看网络引入了什么先验，以及观测是否支持这些细节。卡片中的 11.24% 只是特定参数下的观测数量比，不能当作独立约束比例或唯一可恢复的证明。今天的 NumPy 示例验证了换轴、展开与退化的维度和数值；后续还需通过规范的重建实验检验模型效果。

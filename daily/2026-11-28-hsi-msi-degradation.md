---
date: 2026-11-28
week: Week 1
track: HSI-MSI
topic: Day 1 - HSI-MSI 成像特性与物理退化模型 Y=ZBS / X=RZ
status: draft
---

# 2026-11-28｜今日学习记录

## 1. 晨间复习（15 分钟）
- [x] 启动 Day 1：梳理双线 12 周学习计划与目录结构
- [ ] 抽查历史难点：（首日暂无）

## 2. 今日核心学习内容（原始记录）
### 2.1 论文 / 理论要点
- **来源**：Yokoya et al. (*IEEE GRSM*) *Hyperspectral and Multispectral Data Fusion*；Dian et al. (*Information Fusion*) *Recent Advances and New Guidelines on Hyperspectral and Multispectral Image Fusion*
- **核心问题**：高光谱（LR-HSI）与多光谱（HR-MSI）的空间-光谱分辨率权衡
- **关键公式或架构**：
  $$
  Y = Z B S + N_h, \qquad X = R Z + N_m
  $$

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

#### 2. 相邻任务边界与处理流程
| 任务名称 | 输入数据 | 物理约束方程 | 核心特点与难点 |
| :--- | :--- | :--- | :--- |
| **HSI-MSI 融合** | LR-HSI（$B$ 波段，31~200+）+ HR-MSI（$b$ 波段，3~8） | 双路：$Y=ZBS$ 且 $X=RZ$ | **主攻方向**。高维光谱保真；MSI 往往只覆盖部分光谱范围，对未覆盖波段的外推与退化核/配准误差极具挑战。 |
| **Pansharpening（全色锐化）** | LR-MSI（4~8 波段）+ HR-PAN（1 波段全色灰度图） | 双路（$b=1$ 特例）：$Y=ZBS$ 且 $P=r^\top Z$ | 可视为 HSI-MSI 融合的低维特例；无真值下的尺度域偏移（降尺度 vs 全分辨率）是核心痛点，Wald 协议与 QNR 均沿用至此。 |
| **单图 HSI 超分（Single-HSI SR）** | 仅 LR-HSI，无高分辅助图 | **单路**：仅 $Y=ZBS$ | 缺乏真实高分边缘锚点，高倍率（$r \ge 4$）下极易过平滑或产生纹理幻觉，定量遥感可靠性弱于多源融合。 |

##### 2.1 HSI-MSI 图像融合流程
```text
LR-HSI (h×w×B) ──┐
                 ├──► 1.预处理/配准 ──► 2.双分支特征提取/对齐 ──► 3.跨模态空间-光谱融合 ──► HR-HSI (H×W×B)
HR-MSI (H×W×b) ──┘
```
1. **输入与预处理**：剔除水汽吸收/坏波段、统一辐射归一化与空间配准（监督训练期按 $Y=ZBS$、$X=RZ$ 合成训练对）。
2. **对齐与特征提取**：将 LR-HSI 上采样至 $H \times W \times B$，或用双分支分别提取 LR-HSI 的精细光谱特征与 HR-MSI 的高频空间边缘特征。
3. **跨模态融合重建**：传统/深度展开路线交替优化空间保真项、光谱保真项与先验项；纯深度学习路线通过 CNN / Transformer / Mamba / Diffusion 将 $b$ 通道空间细节映射到 $B$ 通道立方体。
4. **输出与评测**：输出 **HR-HSI**（$H \times W \times B$），用 `PSNR / SSIM / ERGAS / Q2n` 与核心光谱指标 **`SAM`** 评测，辅以伪彩色图、残差热力图与单像素光谱曲线。

##### 2.2 Pansharpening（全色锐化）流程
```text
LR-MSI (h×w×b) ──► 上采样 ──┐
                           ├──► 2.提取PAN高频细节 ──► 3.按波段增益注入/残差融合 ──► HR-MSI (H×W×b)
HR-PAN (H×W×1) ────────────┘
```
1. **输入与 Wald 协议预处理**：真实卫星无 HR-MSI 真值，训练期需按 **Wald's Protocol** 将原图整体再降采样一次，用原始 LR-MSI 作“伪真值”。
2. **上采样与细节提取**：将 LR-MSI 上采样至 HR-PAN 尺寸（$H \times W \times b$），并从单通道 HR-PAN 中剥离纯空间高频细节（如 $P - P_L$）。
3. **细节注入或残差融合**：传统方法（CS 成分替换 / MRA 多分辨率分析）按波段增益 $g_k$ 注入高频细节 $\hat{Z}_k = \tilde{Y}_k + g_k (P - P_L)$；深度学习（如 PanNet / FusionNet）拼接输入并预测高频残差加回上采样 MSI。
4. **输出与评测**：输出 **HR-MSI**（$H \times W \times b$，$b=4\sim 8$），分降尺度有参考（PSNR/SAM/ERGAS/Q2n）与全分辨率无参考（$D_\lambda, D_s, \text{QNR}$）两套评测。

##### 2.3 单图 HSI 超分（Single-HSI SR）流程
```text
LR-HSI (h×w×B) ──► 1.浅层特征提取 ──► 2.光谱-空间联合先验建模 ──► 3.特征上采样(×r) + 全局残差 ──► HR-HSI (H×W×B)
```
1. **输入与退化对构造**：仅输入单张 **LR-HSI**（无需配准与 SRF），训练期仅施加空间退化 $Y = ZBS + N_h$。
2. **光谱-空间联合建模**：利用 3D 卷积、分组光谱卷积或空间-光谱 Transformer 挖掘高光谱自身相邻波段强相关性与局部空间先验。
3. **特征上采样重建**：经亚像素卷积（PixelShuffle）或转置卷积将空间尺寸放大 $r$ 倍，叠加全局跳跃连接 $\hat{Z} = \text{Bicubic}(Y) + \text{Net}_{\text{residual}}(Y)$。
4. **输出与评测**：输出 **HR-HSI**（$H \times W \times B$），用 PSNR / SSIM / SAM / ERGAS 评测。

#### 3. 数学表示：三维立方体与二维矩阵展开（Mode-3 Unfolding）
设空间下采样倍率为 $r$（$H = r \cdot h,\ W = r \cdot w$），且 $b \ll B,\ hw \ll HW$：
- **三维张量视角**：目标 HR-HSI $\mathcal{Z} \in \mathbb{R}^{H \times W \times B}$，观测 LR-HSI $\mathcal{Y} \in \mathbb{R}^{h \times w \times B}$，观测 HR-MSI $\mathcal{X} \in \mathbb{R}^{H \times W \times b}$。
- **二维矩阵展开视角（行＝波段，列＝像素）**：
  - $Z \in \mathbb{R}^{B \times HW}$：每**列**是一个高分像素的完整光谱向量；每**行**是一个波段的二维图像拉直后的行向量。
  - $Y \in \mathbb{R}^{B \times hw}$，$X \in \mathbb{R}^{b \times HW}$。
  - 展开后，**对波段做线性变换＝左乘矩阵，对像素做线性变换＝右乘矩阵**。
- **读论文避坑**：部分论文采用转置定义 $Z \in \mathbb{R}^{HW \times B}$（行＝像素，列＝波段），此时公式会变为 $Y = SBZ$ 与 $X = ZR^\top$，读论文第一步需先核对维度定义。

##### 3.1 数值手算示例（$H=2, W=2, B=3, b=2, r=2$）
假设高分立方体 $\mathcal{Z} \in \mathbb{R}^{2 \times 2 \times 3}$ 包含 3 个波段的 $2 \times 2$ 图像：

- 波段 1：$\begin{bmatrix} 10 & 20 \\ 30 & 40 \end{bmatrix}$，波段 2：$\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$，波段 3：$\begin{bmatrix} 100 & 200 \\ 300 & 400 \end{bmatrix}$

将每个波段按 $(p_1, p_2, p_3, p_4)$ 拉直为一行，得到二维展开矩阵 $Z \in \mathbb{R}^{3 \times 4}$：

$$
Z = \begin{bmatrix}
10 & 20 & 30 & 40 \\
1 & 2 & 3 & 4 \\
100 & 200 & 300 & 400
\end{bmatrix} \in \mathbb{R}^{3 \times 4}
$$

- **左乘 $R$（光谱退化 $X = RZ$）**：设 $R = \begin{bmatrix} 0.5 & 0.5 & 0 \\ 0 & 0.5 & 0.5 \end{bmatrix} \in \mathbb{R}^{2 \times 3}$，则
  $$
  X = R Z = \begin{bmatrix} 5.5 & 11 & 16.5 & 22 \\ 50.5 & 101 & 151.5 & 202 \end{bmatrix} \in \mathbb{R}^{2 \times 4}
  $$
  列数仍为 4（4 个高分像素独立计算、空间分辨率保留），行数从 3 压到 2（波段压缩），折回三维即 $2 \times 2 \times 2$ 的 HR-MSI。
- **右乘 $BS$（空间退化 $Y = ZBS$）**：设 2 倍空间平均下采样 $BS = [0.25, 0.25, 0.25, 0.25]^\top \in \mathbb{R}^{4 \times 1}$，则
  $$
  Y = Z (BS) = \begin{bmatrix} 25 \\ 2.5 \\ 250 \end{bmatrix} \in \mathbb{R}^{3 \times 1}
  $$
  行数仍为 3（3 个波段独立计算、光谱保留），列数从 4 压到 1（空间模糊降采样），折回三维即 $1 \times 1 \times 3$ 的 LR-HSI。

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

#### 5. 病态逆问题、MAP 求解框架与三大架构演进
未知数总量为 $B \cdot HW$，已知观测总量为 $B \cdot hw + b \cdot HW = \left(\frac{1}{r^2} + \frac{b}{B}\right) B \cdot HW$。
以 CAVE（$B = 31,\ b = 3,\ r = 8$）为例：

$$
\frac{\text{观测总数}}{\text{未知数总数}} = \frac{1}{8^2} + \frac{3}{31} \approx 1.56\% + 9.68\% = 11.24\%
$$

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

**从物理公式到三大主流融合架构的全景映射**：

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

#### 6. 费曼自测题（学完闭卷检验）
1. **物理直觉**：如何用一句话向外行解释“为什么卫星拍不出既清晰又带几百个波段的照片”？
2. **公式维度**：不看笔记，能否直接说出 $Z, B, S, R$ 的维度，以及为何 $B, S$ 在右乘、$R$ 在左乘？
3. **逆问题理解**：为何仅靠 $Y = ZBS$ 与 $X = RZ$ 解不出唯一 $Z$？先验项 $\Phi(Z)$ 起什么作用？

##### 参考解答
1. **物理直觉解答**：
   > 就像在暗处拍照需要“进光量”一样，卫星高速飞行、曝光时间有限，如果把光线拆成几百个极窄的颜色通道，每个通道分到的光就太微弱了，只能把像素格子做大来凑够光子（画面变糊）；反之想拍得极清晰（像素格子极小），就只能合并成少数几个宽颜色通道来凑光。两者受限于总光子能量与信噪比，无法单靠一颗传感器同时兼得。
2. **公式维度与左右乘解答**：
   - **四个矩阵的维度**（按「行＝波段，列＝像素」展开）：
     - $Z \in \mathbb{R}^{B \times HW}$（目标 HR-HSI）
     - $B \in \mathbb{R}^{HW \times HW}$（空间 PSF 模糊算子）
     - $S \in \mathbb{R}^{HW \times hw}$（空间下采样算子）
     - $R \in \mathbb{R}^{b \times B}$（光谱响应函数 SRF 矩阵）
   - **为什么 $B, S$ 右乘、$R$ 左乘**：
     - $Z$ 的**列对应空间像素**，右乘 $B, S$ 只对列做线性组合（即在每个波段内部做空间模糊与抽样，波段间不串扰）；
     - $Z$ 的**行对应光谱波段**，左乘 $R$ 只对行做线性组合（即对每个像素自身的光谱做加权压缩，像素间不串扰）。
3. **逆问题与先验项解答**：
   - **为何解不唯一**：未知数总量为 $B \cdot HW$，而 $Y$ 和 $X$ 提供的总观测方程数仅为 $\left(\frac{1}{r^2} + \frac{b}{B}\right) B \cdot HW$（例如 CAVE 在 $r=8$ 时仅约 11%）。方程数远少于未知数，属于高度欠定的**病态逆问题**，存在无穷多个 $Z$ 都能同时满足 $Y = ZBS$ 与 $X = RZ$。
   - **先验项 $\Phi(Z)$ 的作用**：给解空间加上“真实高光谱图像应满足的规律”（如光谱低秩、空间局部平滑、非负/稀疏，或由深度网络学出的隐式分布先验），把无穷多个数学可行解约束、筛选到唯一物理合理的清晰图像 $Z$。

### 2.2 代码实践 / 实验现象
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
- 避坑点：三维转二维时漏掉 `transpose(2, 0, 1)` 直接 `reshape(B, H*W)` 会把像素与波段交错打乱。
- 实验指标 / 对比图路径：（首日理论验证，暂无需图像）

## 3. 费曼复盘（供 AI 生成小红书 / 抖音卡片的核心素材）
- **今日最大收获 1（硬件权衡的物理本质）**：单颗光学传感器受限于曝光时间 $\Delta t$ 与最低信噪比底线（$E \propto \Delta x \Delta y \cdot \Delta \lambda \cdot \Delta t$），无法同时做到“像元极小”和“波段极窄”。HSI-MSI 图像融合本质上是在做**跨传感器的信息互补**——拿多光谱（HR-MSI）的清晰空间骨架，去填补高光谱（LR-HSI）上百个窄波段缺失的空间细节。
- **今日最大收获 2（矩阵展开与左右乘直觉）**：把三维高光谱立方体 $\mathcal{Z} \in \mathbb{R}^{H \times W \times B}$ 按「行＝波段，列＝像素」展开为 $Z \in \mathbb{R}^{B \times HW}$ 后，复杂的三维退化瞬间拆解成两条极简的线性代数规则：**左乘 $R$ 只混波段（光谱退化 $X = RZ$），右乘 $BS$ 只混像素（空间退化 $Y = ZBS$）**，二者完全解耦。
- **今日最大收获 3（一式看穿 12 周技术演进）**：双路观测方程只覆盖约 11% 的未知数自由度，是一个高度欠定的病态逆问题，必须靠先验正则项 $\Phi(Z)$ 缩小解空间。整个领域的演进（传统 ADMM → 纯数据驱动 CNN/Transformer → 模型驱动深度展开 Deep Unfolding → 盲融合/无监督前沿），本质上都是在围绕 MAP 能量函数 $\frac{1}{2}\|Y-ZBS\|_F^2 + \frac{\lambda}{2}\|X-RZ\|_F^2 + \mu\Phi(Z)$ 升级先验表达、或打破“退化核已知/严格配准”的理想假设。
- **今日踩坑 / 避坑点**：
  1. **论文记号转置坑**：部分论文把矩阵定义为 $Z \in \mathbb{R}^{HW \times B}$（行＝像素，列＝波段），此时公式会变成 $Y = SBZ$ 和 $X = ZR^\top$，读论文第一步务必先看维度定义。
  2. **代码实现两连坑**：三维转二维矩阵时必须先 `cube.transpose(2, 0, 1)` 再 `reshape(B, H*W)`，直接 `reshape` 会彻底打乱像素与波段；同时工程中绝不显式构造 $HW \times HW$ 的模糊矩阵 $B$，而是用 `conv2d` / `2D-FFT` 等价实现。
- **一句话总结（可做封面副标题）**：用两个矩阵乘法（$Y=ZBS,\ X=RZ$），一次性讲透高光谱-多光谱图像融合到底在融什么、为什么难解，以及它如何长出所有深度学习融合架构。

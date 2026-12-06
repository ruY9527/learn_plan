---
date: 2026-11-30
week: Week 1
track: hsi-msi
secondaryTracks: []
type: study
topic: Day 3 - HSI-MSI 融合有参考评价指标（PSNR / SSIM / SAM / ERGAS / Q2n）与口径避坑
summary: 逐项推导五大有参考指标的物理直觉、公式维度与论文口径差异，并用受控退化实验验证各自盲区。
tags: [HSI-MSI, 评价指标, SAM, ERGAS, Q2n]
status: generated
hasCards: true
---

# 2026-11-30｜今日学习记录

## 1. 晨间复习（15 分钟）
- [ ] **前 8 分钟：复看昨日笔记要点**（[2026-11-29 空间退化算子与 SRF 工程建模](./2026-11-29-psf-fft-srf.md#21-论文--理论要点)，昨日尚为草稿未出图）。遮住正文，口头复述：① 为什么同尺寸 2D-FFT 等价于循环边界卷积而非反射边界？② 为什么步长同为 $r$、输出尺寸相同，`0::r` 与 `1::r` 仍会造成系统性空间失配？
- [ ] **随后 4 分钟：核对复习池进度**（[REVIEW_POOL.md](../plan/REVIEW_POOL.md)）。当前 `H-01`（示例：SAM 与 ERGAS 的区别）与 `A-01`（示例：Workflow vs Agent 边界）均为「待复习」，下次复习日期为 `2026-12-01`（明日到期）。今天正好系统推导 `SAM` 与 `ERGAS`，学完后可在明日到期时闭卷完成首次回顾。
- [ ] **最后 3 分钟：带着问题进正文**。如果一个融合模型把整幅高光谱图像的像素值整体放大了 5%，`PSNR`、`SAM`、`ERGAS` 哪一个会完全“失明”？先写下直觉判断，再用 2.2 节脚本验证。
- 发现仍模糊的点（学完后决定是否同步登记到 `plan/REVIEW_POOL.md`）：

## 2. 今日核心学习内容（原始记录）

### 2.1 论文 / 理论要点

**今日位置与目标**：按照 [PLAN.md](../plan/PLAN.md) 与 [hsi_msi_fusion/README.md](../hsi_msi_fusion/README.md)，Day 3–4 属于 Week 1 的评价体系与验证协议奠基期。前两天把前向退化 $Y = Z\mathbf{B}S$、$X = RZ$ 讲清之后，今天先把 **有参考评价指标（Full-Reference Metrics）** 逐项推透、写通代码并拆穿常见论文口径陷阱；明日（Day 4）在此基础上承接 **Wald's Protocol（降尺度验证协议）**、全分辨率无参考指标（`QNR` / $D_\lambda$ / $D_s$）以及归一化与坏波段清洗等工程预处理。

**统一符号约定**（沿用 Day 1–2）：
- 参考真值（Ground Truth）HR-HSI 立方体记为 $\mathcal{Z} \in \mathbb{R}^{H \times W \times B}$，融合重建结果记为 $\widehat{\mathcal{Z}} \in \mathbb{R}^{H \times W \times B}$。
- 按「行＝波段，列＝像素」展开为二维矩阵 $Z, \widehat{Z} \in \mathbb{R}^{B \times N}$（总像素数 $N = HW$）：
  - 第 $k$ 个波段的二维图像记为 $Z_k, \widehat{Z}_k \in \mathbb{R}^{H \times W}$（$k = 1, \dots, B$）；
  - 第 $p$ 个像素的光谱列向量记为 $z_p, \hat{z}_p \in \mathbb{R}^{B \times 1}$（$p = 1, \dots, N$）。
- 空间下采样倍率记为 $r = H/h = W/w$（部分遥感文献写作 $l/h$ 或 $1/(h/l)$，下文专门标注）。

**权威来源定位**：
- 综述与评测口径：Yokoya et al. (*IEEE GRSM*, 2017) *Hyperspectral and Multispectral Data Fusion*；Dian et al. (*Information Fusion*, 2021) *Recent Advances and New Guidelines on Hyperspectral and Multispectral Image Fusion*。
- 指标原始文献：Kruse et al. (1993, *RSE*) 提出 `SAM`；Wald (2000 / 2002) 提出 `ERGAS`；Wang & Bovik (2002, *IEEE SPL*) 提出 `UIQI`，Wang et al. (2004, *IEEE TIP*) 提出 `SSIM`；Alparone et al. (2004) 与 Garzelli & Nencini (2009, *IEEE TGRS*) 将 `UIQI` 经超复数拓展至 `Q4` 与 `Q2n`。

---

#### 1. 为什么高光谱融合不能只看 PSNR？

**Why｜单指标必然存在盲区。** 高光谱立方体同时承载**空间纹理结构**（每一张单波段图清不清楚）、**光谱曲线形状**（每个像素的“光谱指纹”有没有畸变）以及**辐射幅值尺度**（各波段反射率/辐亮度有没有整体偏移）。没有任何单一标量能同时无损压缩这三个维度的误差：
- **只看 `PSNR`**：逐像素 L2 均方误差对高频模糊不敏感，且无法区分“所有波段一致偏移”与“局部波段光谱扭曲”；
- **只看 `SAM`**：只测光谱向量夹角，对整条光谱乘以正标量完全不敏感（暗处变亮一倍，`SAM` 仍为 $0^\circ$）；
- **只看逐波段 `mSSIM / mUIQI`**：每个波段各自与真值比较结构，对跨波段的相对增益错配（光谱失真）极其迟钝。

因此，HSI-MSI 顶会/顶刊论文几乎都要求至少同时汇报 **`PSNR`、`SSIM`、`SAM`、`ERGAS`、`Q2n`（或 `UIQI`）** 这组互补指标。

---

#### 2. PSNR（峰值信噪比）：全局 PSNR vs 逐波段 mPSNR 与 MAX 口径坑

**Why｜最通用的像素级保真度基准。** PSNR 从均方误差（MSE）出发，用对数分贝（dB）刻度放大高精度区间的差异，便于与传统图像复原任务对齐。

**What & How｜两种常见定义与维度标注**：
- **第 $k$ 波段 MSE 与单波段 PSNR**：
  $$
  \operatorname{MSE}_k = \frac{1}{HW}\sum_{u=1}^{H}\sum_{v=1}^{W}\bigl(\underbrace{Z_k[u,v]}_{\text{真值}} - \underbrace{\widehat{Z}_k[u,v]}_{\text{重建}}\bigr)^2, \qquad
  \operatorname{PSNR}_k = 10 \log_{10}\!\left(\frac{\mathrm{MAX}_k^2}{\operatorname{MSE}_k}\right)
  $$
- **逐波段平均 PSNR（mPSNR / MPSNR，HSI-MSI 论文最常用）**：
  $$
  \operatorname{mPSNR} = \frac{1}{B}\sum_{k=1}^{B} \operatorname{PSNR}_k = \frac{1}{B}\sum_{k=1}^{B} 10 \log_{10}\!\left(\frac{\mathrm{MAX}_k^2}{\operatorname{MSE}_k}\right)
  $$
- **全局 PSNR（gPSNR，先对整个立方体求均值 MSE 再取对数）**：
  $$
  \operatorname{gPSNR} = 10 \log_{10}\!\left(\frac{\mathrm{MAX}^2}{\frac{1}{B}\sum_{k=1}^{B}\operatorname{MSE}_k}\right)
  $$

**Boundary｜两个让跨论文对比直接失效的口径陷阱**：
1. **$\operatorname{mPSNR} \ge \operatorname{gPSNR}$ 恒成立（当 $\mathrm{MAX}_k \equiv \mathrm{MAX}$ 时）**：
   因为 $f(t) = -10\log_{10}(t)$ 是严格凸函数，由 **Jensen 不等式**，$\frac{1}{B}\sum_k f(\operatorname{MSE}_k) \ge f\!\bigl(\frac{1}{B}\sum_k \operatorname{MSE}_k\bigr)$。只要不同波段的误差不均匀（高光谱中暗波段绝对误差通常更小），`mPSNR` 就会系统性高于 `gPSNR`。
2. **`MAX`（动态范围 `data_range`）怎么取？**：
   - 归一化到 $[0, 1]$ 后固定取 $\mathrm{MAX} = 1.0$（或 16-bit 原始数据取 $65535$ / 某固定标定上限）；
   - 取整幅参考图最大值 $\max(\mathcal{Z})$；
   - 取**逐波段参考图最大值** $\mathrm{MAX}_k = \max(Z_k)$（常见于部分 MATLAB 评测脚本）。
   > **避坑警告**：同一组重建结果，仅仅把 $\mathrm{MAX}=1.0$ 换成逐波段峰值 $\max(Z_k)$，在暗波段较多的场景下 `mPSNR` 可相差 **3~6 dB**（见 2.2 节实测相差 4.83 dB）。复现与写实验表时，必须统一所有基线到同一份评测代码，并显式注明 `mPSNR` 还是 `gPSNR` 以及 `MAX` 口径。

---

#### 3. SSIM 与 UIQI：亮度、对比度、结构三因子拆解

**Why｜MSE 把空间结构打散了。** 同样大小的 MSE，可以是轻微均匀噪声，也可以是毁掉边缘的模糊。UIQI（Universal Image Quality Index）与 SSIM（Structural Similarity）在局部窗口内联合比较均值（亮度）、方差（对比度）和协方差（结构相关性）。

**What & How｜单波段局部窗口公式**：
在波段 $k$ 的某个局部窗口（如 $8\times 8$ 均值窗或 $11\times 11$ 高斯窗）内，记真值块与估计块的均值为 $\mu_x, \mu_y$，方差为 $\sigma_x^2, \sigma_y^2$，协方差为 $\sigma_{xy}$，则：

$$
\operatorname{UIQI}(x, y)
= \underbrace{\frac{\sigma_{xy}}{\sigma_x \sigma_y}}_{\text{相关性（结构）}}
\cdot \underbrace{\frac{2\mu_x\mu_y}{\mu_x^2 + \mu_y^2}}_{\text{亮度一致性}}
\cdot \underbrace{\frac{2\sigma_x\sigma_y}{\sigma_x^2 + \sigma_y^2}}_{\text{对比度一致性}}
= \frac{4\sigma_{xy}\,\mu_x\mu_y}{(\sigma_x^2 + \sigma_y^2)(\mu_x^2 + \mu_y^2)}
$$

在分子分母引入稳定常数 $C_1 = (K_1 L)^2$、$C_2 = (K_2 L)^2$（默认 $K_1 = 0.01,\ K_2 = 0.03$，$L$ 为动态范围 `data_range`），即得到标准 **SSIM**（令 $\alpha=\beta=\gamma=1, C_3=C_2/2$）：

$$
\operatorname{SSIM}(x, y)
= \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}
$$

对所有局部窗口取均值，再对 $B$ 个波段求平均，即得 **`mSSIM`** 与 **`mUIQI`**（理想值均为 $1$，越接近 $1$ 越好）。

**Boundary｜三个容易忽略的工程细节**：
1. **UIQI 是 $C_1 = C_2 = 0$ 的 SSIM 特例**：在全黑背景或完全平坦的窗口中，$\sigma_x^2 + \sigma_y^2 = 0$ 或 $\mu_x^2 + \mu_y^2 = 0$ 会直接导致 UIQI 除零（`NaN`），因此工程实现必须加极小值 $\epsilon$ 或过滤退化窗口。
2. **滑窗 vs 全局统计**：严格定义是在局部滑窗上逐窗计算再平均（捕捉局部纹理）；2.2 节为保持代码简洁演示了单波段全局统计，实际论文评测务必使用 `skimage.metrics.structural_similarity` 或与基线一致的局部窗口实现，并核对 `win_size`、是否使用高斯窗以及 `data_range`。
3. **跨波段盲区**：逐波段计算 `SSIM / UIQI` 再求平均时，哪怕第 1 波段偏亮 8%、第 2 波段偏暗 8%，只要每个波段内部的空间纹理形状没变，`mSSIM` 仍可高达 `0.99+`——它无法独立充当光谱保真度裁判。

---

#### 4. SAM（光谱角映射）：只认“光谱形状”，不认“整体亮暗”

**Why｜高光谱的核心价值是地物识别。** 在遥感分类与目标检测中，同一地物在阴影区和光照区的光谱幅值会整体缩放，但跨波段的相对比例（光谱曲线形状）保持不变。把每个像素的 $B$ 维光谱看作 $\mathbb{R}^B$ 中的一个向量，两者的夹角就是最直接的光谱畸变度量。

**What & How｜逐像素向量夹角公式**：
对第 $p$ 个像素的真值光谱列向量 $z_p \in \mathbb{R}^{B \times 1}$ 与重建光谱列向量 $\hat{z}_p \in \mathbb{R}^{B \times 1}$：

$$
\theta_p = \arccos\!\left(\frac{\langle \underbrace{z_p}_{B\times 1},\, \underbrace{\hat{z}_p}_{B\times 1} \rangle}{\|z_p\|_2 \, \|\hat{z}_p\|_2}\right)
= \arccos\!\left(\frac{z_p^\top \hat{z}_p}{\|z_p\|_2 \, \|\hat{z}_p\|_2}\right)
$$

整幅图像的 **SAM** 为所有像素夹角的平均值（理想值为 $0$，越小越好）：

$$
\operatorname{SAM}(Z, \widehat{Z}) = \frac{1}{N}\sum_{p=1}^{N} \theta_p
$$

**Boundary｜读论文与写代码的三连坑**：
1. **弧度（rad）vs 角度（deg）相差 $180/\pi \approx 57.3$ 倍**：
   - `CAVE / Harvard` 深度学习论文常见角度制（例如 `2.15°`），也有不少论文直接汇报弧度制（例如 `0.0375 rad`），但表格表头只写 `SAM` 不标单位！看到 `0.03` 与 `2.1` 务必先核对单位，切勿直接横比。
2. **正标量缩放不变性（核心盲区）**：
   - 对任意常数 $\alpha > 0$，令 $\widehat{Z} = \alpha Z$，则分子分母中的 $\alpha$ 精确抵消，$\operatorname{SAM}(Z, \alpha Z) \equiv 0$。
   - **但若对每个波段乘不同系数**（如 $\widehat{Z} = D Z$，其中对角阵 $D \neq \alpha I$），光谱向量方向被偏转，`SAM` 会立刻敏感地升高！
3. **数值实现两处必防的 `NaN`**：
   - 浮点舍入可能让余弦值算出 `1.0000000000000002`，直接丢进 `np.arccos` 会返回 `NaN`，**必须先 `np.clip(cos_val, -1.0, 1.0)`**；
   - 图像存在全零背景像素（如裁剪掩码区域）时分母 $\|z_p\|_2 \|\hat{z}_p\|_2 = 0$，需要加 `eps` 保护或排除无效掩码像素。

---

#### 5. ERGAS（相对无量纲全局综合误差）：统一倍率与多波段量纲

**Why｜不同波段幅值差异大、不同实验下采样倍率不同。** 在真实高光谱中，可见光与近红外波段的反射率均值可能相差数倍；直接用绝对 RMSE 求和会被高亮度波段垄断。Wald 提出的 **ERGAS**（法语 *Erreur Relative Globale Adimensionnelle de Synthèse* 缩写）通过“逐波段 RMSE 除以该波段真值均值”消除量纲与亮度差异，再乘以空间分辨率比 $h/l$ 对不同难度倍率做尺度标定。

**What & How｜公式与记号核对**：

$$
\operatorname{ERGAS}(Z, \widehat{Z})
= 100 \cdot \underbrace{\frac{h}{l}}_{\text{分辨率比 } 1/r} \sqrt{\frac{1}{B}\sum_{k=1}^{B}\left(\frac{\operatorname{RMSE}(Z_k, \widehat{Z}_k)}{\mu(Z_k)}\right)^2}
$$

其中：
- $\operatorname{RMSE}(Z_k, \widehat{Z}_k) = \sqrt{\operatorname{MSE}_k}$ 为第 $k$ 波段均方根误差；
- $\mu(Z_k) = \frac{1}{HW}\sum_{u,v} Z_k[u,v]$ 为**参考真值**第 $k$ 波段的像素均值；
- **记号避坑**：在 Wald 原论文中，$h$ 表示高分辨率像素地面采样距离（GSD，数值小），$l$ 表示低分辨率 GSD（数值大），因此 $h/l = 1/r$（例如 $r=4$ 倍融合时，$100 \cdot \frac{h}{l} = 25$）。注意不要把这里的 $h/l$ 与笔记里表示图像行数的 $H, h$ 混淆！

**Boundary｜三个核心适用边界**：
1. **无量纲与全局缩放特性**：将 $Z$ 与 $\widehat{Z}$ 同时乘以同一正数 $c$（例如反射率从 $[0, 1]$ 换成 $[0, 10000]$），分子 RMSE 与分母 $\mu(Z_k)$ 同步放大 $c$ 倍并抵消——**ERGAS 对全局单位缩放完全不变**（只要没有加性平移）。但如果仅估计图偏大 5%（$\widehat{Z}=1.05Z$），分子非零，ERGAS 立刻反映幅值误差（补足了 SAM 的盲区）。
2. **暗波段 / 零均值灾难**：如果某个波段均值 $\mu(Z_k) \approx 0$（例如未清洗的水汽吸收波段，或经过零均值标准化 `z-score` 的数据），$\operatorname{RMSE}_k / \mu(Z_k)$ 会剧烈爆炸，直接毁掉整幅图的 ERGAS。因此**绝不能在零均值化后的数据上算 ERGAS**。
3. **跨倍率不可直接比绝对值**：因为系数是 $100 / r$，$r=8$ 的系数只有 $r=4$ 的一半；看到 $r=8$ 的 ERGAS 数值比 $r=4$ 还小，未必代表重建绝对误差更小，而是倍率因子缩小了。经验上，同一遥感基准下 ERGAS $< 3$ 常被视为较高品质参考线，但仍需结合具体数据集与倍率判断。

---

#### 6. $Q2^n$（超复数拓展）：把全部波段打包成整体来评

**Why｜弥补 `mUIQI / mSSIM` 的跨波段盲区。** 前面看到，把每个波段单独算 UIQI 再取平均，丢失了波段之间的联合相关性。为了同时在**一个标量里联合度量空间失真与光谱失真**，Alparone 等先针对 4 波段多光谱提出基于四元数（Quaternion）的 `Q4`，随后 Garzelli & Nencini 利用 Cayley-Dickson 构造将其推广到任意 $2^n$ 维超复数（Hypercomplex Number），即 **$Q2^n$**。

**What & How｜核心思想（避免陷入繁琐代数展开）**：
1. **超复数编码**：选择最小的 $2^n \ge B$（如 $B=31 \Rightarrow 2^5 = 32$，空余维度补零），将每个像素 $p$ 的光谱向量映射为一个 $2^n$ 维超复数 $z_p \in \mathbb{H}_{2^n}$。
2. **局部块超复数统计**：将图像划分为若干 $N_{\text{blk}} \times N_{\text{blk}}$（遥感基准常用 $32 \times 32$）的局部块，在块内定义超复数均值 $\bar{z}, \bar{\hat{z}}$、实值方差 $\sigma_z^2, \sigma_{\hat{z}}^2$ 与超复数协方差 $\sigma_{z,\hat{z}}$，并构造与 UIQI 同构的模长指标：
   $$
   Q2^n_{\text{blk}}
   = \frac{|\sigma_{z,\hat{z}}|}{\sigma_z \sigma_{\hat{z}}}
   \cdot \frac{2\sigma_z \sigma_{\hat{z}}}{\sigma_z^2 + \sigma_{\hat{z}}^2}
   \cdot \frac{2|\bar{z}|\,|\bar{\hat{z}}|}{|\bar{z}|^2 + |\bar{\hat{z}}|^2}
   $$
3. **全局汇总**：对所有局部块的 $Q2^n_{\text{blk}}$ 取平均，值域在 $[0, 1]$，越接近 $1$ 越好。

**Boundary｜为什么复现 `Q2n` 容易对不上原论文？**
- 局部块尺寸 $N_{\text{blk}}$（如 `16` vs `32`）、是否重叠滑窗、零填充波段的排列顺序以及边界裁切方式都会轻微影响最终小数点后第 3~4 位。
- 工程实践建议：自己理解原理即可，正式发论文对比时优先调用领域公认标准实现（如 Vivone / Yokoya 基准工具箱的 `Q2n` 参考代码）并锁定块大小参数。

---

#### 7. 五大指标横向对比与口径避坑总表

| 指标 | 理想值（最优方向） | 核心测什么 | 对整体缩放 $\alpha Z$ | 对空间模糊 | 对波段光谱扭曲 | 论文/工程高频避坑点 |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **`PSNR` (`mPSNR`)** | $+\infty$（越大越好） | 像素级绝对 L2 误差 | 敏感 | 中等 | 敏感 | 必查 `mPSNR` vs `gPSNR`；必查 `MAX=1` 还是逐波段 `max(Z_k)` |
| **`SSIM` (`mSSIM`)** | $1$（越大越好） | 单波段局部亮度/对比度/结构 | 较弱 | 敏感 | **极迟钝** | 必查滑窗尺寸与 `data_range`；单看它抓不住光谱错配 |
| **`UIQI` (`mUIQI`)** | $1$（越大越好） | 无稳定常数的结构质量 | 较弱 | 敏感 | **极迟钝** | 平坦/全黑块易除零 `NaN`；是 $Q2^n$ 的单波段退化原型 |
| **`SAM`** | $0$（越小越好） | 逐像素光谱向量夹角（形状） | **完全失明（$0^\circ$）** | 较弱 | **极敏感** | 必查角度制 `deg` vs 弧度制 `rad`；`arccos` 前必须 `clip(-1, 1)` |
| **`ERGAS`** | $0$（越小越好） | 跨波段相对 RMSE + 倍率标定 | 敏感（相对误差） | 敏感 | 敏感 | 严禁用于零均值数据；不同倍率 $r$ 的数值不可直接横比 |
| **`Q2n`** | $1$（越大越好） | 空间-光谱联合超复数质量 | 敏感 | 敏感 | 敏感 | 必查块尺寸 $N_{\text{blk}}$ 与基准工具箱版本 |

**衔接下一课（Day 4）**：今天所有指标都建立在一个强前提之上——**我们手里有高分辨率真值 $\mathcal{Z}$**。但真实卫星拍摄到的只有 LR-HSI 与 HR-MSI，根本没有 HR-HSI 真值！明天我们学习 **Wald's Protocol（降尺度验证协议）** 如何构造“伪真值”，它带来的尺度域偏移问题，以及不依赖 GT 的全分辨率无参考指标（`QNR` / $D_\lambda$ / $D_s$）与预处理避坑。

---

### 2.2 代码实践 / 实验现象

**实验目的**：用 40 行纯 NumPy 脚本实现 `gPSNR`、`mPSNR`、`mSSIM`、`SAM`、`ERGAS` 与 `mUIQI`，在同一合成高光谱立方体上施加 **4 种受控失真**（整体缩放 1.05×、空间 3×3 模糊、波段光谱扭曲、加性高斯噪声），直观验证每个指标的灵敏度与盲区，并实测 `MAX` 口径差异导致的 `mPSNR` 跳变。

```python
import sys, numpy as np

print("Python:", sys.version.split()[0], "| NumPy:", np.__version__)
rng = np.random.default_rng(30)
H, W, B, r = 32, 32, 8, 4

# 构造参考 HR-HSI 立方体 Z，形状 (H, W, B)，值域 [0.05, 0.95]
yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
spatial = 0.40 + 0.22 * np.sin(2 * np.pi * xx) * np.cos(2 * np.pi * yy) + 0.16 * (xx > 0.5)
Z = np.clip(spatial[:, :, None] * np.linspace(0.45, 1.00, B)[None, None, :] + 0.03 * rng.random((H, W, B)), 0.05, 0.95)

def metrics_report(ref, est, ratio=4, data_range=1.0, eps=1e-12):
    mse_g = np.mean((ref - est) ** 2)
    psnr_g = 10.0 * np.log10(data_range**2 / max(mse_g, eps))
    mse_b = np.mean((ref - est) ** 2, axis=(0, 1))
    mpsnr = float(np.mean(10.0 * np.log10(data_range**2 / np.maximum(mse_b, eps))))
    # SAM（角度制）：先对余弦值 clip 防止浮点越界产生 NaN
    dot = np.sum(ref * est, axis=-1)
    cos_v = np.clip(dot / np.maximum(np.linalg.norm(ref, axis=-1) * np.linalg.norm(est, axis=-1), eps), -1.0, 1.0)
    sam_deg = float(np.degrees(np.mean(np.arccos(cos_v))))
    # ERGAS：逐波段相对 RMSE 汇总后按 100/ratio 缩放
    ergas = float((100.0 / ratio) * np.sqrt(np.mean((np.sqrt(mse_b) / np.maximum(np.mean(ref, axis=(0, 1)), eps)) ** 2)))
    # 逐波段全局 UIQI 与 SSIM（教学口径；真实评测常在局部滑窗上计算再平均）
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    uiqi_l, ssim_l = [], []
    for b in range(ref.shape[-1]):
        x, y = ref[:, :, b], est[:, :, b]
        mx, my, vx, vy = np.mean(x), np.mean(y), np.var(x), np.var(y)
        cxy = np.mean((x - mx) * (y - my))
        uiqi_l.append((4 * cxy * mx * my) / max((vx + vy) * (mx**2 + my**2), eps))
        ssim_l.append(((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2)))
    return psnr_g, mpsnr, float(np.mean(ssim_l)), sam_deg, ergas, float(np.mean(uiqi_l))

pad = np.pad(Z, ((1, 1), (1, 1), (0, 0)), mode="reflect")
cases = [
    ("1.整体缩放1.05x", Z * 1.05),                                                     # 光谱方向不变、幅值偏大
    ("2.空间3x3模糊", sum(pad[i:H+i, j:W+j, :] for i in range(3) for j in range(3)) / 9.0),
    ("3.波段光谱扭曲", Z * np.array([1.08, 0.92, 1.07, 0.93, 1.06, 0.94, 1.05, 0.95])[None, None, :]),
    ("4.加性高斯噪声", Z + rng.normal(0.0, 0.02, size=Z.shape)),
]
for name, est in cases:
    gp, mp, ms, sam, ergas, uiqi = metrics_report(Z, est, ratio=r)
    print(f"{name} | gPSNR={gp:6.2f} | mPSNR={mp:6.2f} | SSIM={ms:.4f} | SAM={sam:.4f} deg | ERGAS={ergas:.4f} | mUIQI={uiqi:.4f}")

# 口径对比：固定 MAX=1.0 vs 逐波段峰值 max(Z_b)
mse_b_spec = np.mean((Z - cases[2][1]) ** 2, axis=(0, 1))
mpsnr_peak = float(np.mean(10.0 * np.log10(np.max(Z, axis=(0, 1)) ** 2 / mse_b_spec)))
print(f"口径对比(波段光谱扭曲): fixed MAX=1.0 -> {metrics_report(Z, cases[2][1], r)[1]:.2f} dB | per-band MAX -> {mpsnr_peak:.2f} dB")
```

**实际运行结果**（本地环境：Python 3.13.9、NumPy 2.3.5）：

| 受控失真样本 | `gPSNR` (dB) | `mPSNR` (dB) | `mSSIM` | `SAM` (°) | `ERGAS` ($r=4$) | `mUIQI` | 关键现象诊断 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. 整体缩放 1.05×** | 34.28 | 34.78 | 0.9977 | **0.0000** | 1.2940 | 0.9976 | **SAM 完全失明**（$0^\circ$），但 PSNR 与 ERGAS 立刻抓出幅值偏移 |
| **2. 空间 3×3 模糊** | 37.36 | 37.58 | 0.9903 | 1.2437 | 0.9451 | 0.9896 | PSNR 比样本 1 高 3 dB，但空间结构指标 mSSIM/mUIQI 明显更低 |
| **3. 波段光谱扭曲** | 32.56 | 32.63 | **0.9958** | **3.4930** | **1.7065** | **0.9956** | **mSSIM/mUIQI 严重迟钝**（仍 0.995+），但 SAM 与 ERGAS 立刻大幅报警 |
| **4. 加性高斯噪声** | 34.13 | 34.14 | 0.9773 | 2.9415 | 1.4911 | 0.9757 | 高频结构与光谱同时受损，mSSIM/mUIQI 跌至四组最低 |

- **口径差异实测**：
  1. 四组样本均满足 `mPSNR >= gPSNR`（例如样本 1 中 `34.78 > 34.28 dB`），直接印证 Jensen 不等式；
  2. 对同一份“波段光谱扭曲”样本，仅把 `MAX` 从固定 `1.0` 改为逐波段峰值 `max(Z_b)`，`mPSNR` 就从 **`32.63 dB` 变为 `27.80 dB`（相差 4.83 dB）**。
- **实验边界**：本脚本中的 `mSSIM / mUIQI` 采用全波段全局均值与方差（便于 40 行内零外部依赖跑通），真实论文评测需使用局部滑窗（如 `11×11` 高斯窗或 `8×8` 块）并补充标准 `Q2n` 实现；上述数值仅用于展示指标特性与口径敏感度，不对应任何公开数据集榜单分数。
- 实验指标 / 对比图路径：数值结果见上表；本次不生成图像。

**费曼自测题（闭卷回答，先不填复盘）**

1. **物理直觉**：为什么对整幅高光谱图乘以 `1.05` 时 `SAM` 严格等于 $0^\circ$，而给不同波段分别乘 `[1.08, 0.92, ...]` 时 `mSSIM` 仍有 `0.995+` 但 `SAM` 飙升？这说明单看某一个指标有什么风险？
2. **公式与维度推导**：不看笔记，写出 `SAM` 与 `ERGAS` 的数学公式并标出向量/波段维度；用 Jensen 不等式解释为什么在 `MAX` 相同时 `mPSNR` 总是大于等于 `gPSNR`。
3. **口径与工程避坑**：复现别人论文表格时，如果发现你的 `PSNR` 比对方低了 4 dB、或者 `SAM` 比对方大了几十倍，在怀疑自己模型训坏之前，应该先排查哪 3 个评测口径问题？为什么不能在 `z-score`（零均值）标准化后的数据上直接算 `ERGAS`？

## 3. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 4. 今日知识卡片预览

共 6 张，均为 1080 × 1440 像素（3:4），以学术白、靛蓝与青蓝为统一视觉主题。

![01 五把尺子，五种盲区](../assets/cards/2026-11/2026-11-30_01_cover.png)

*01｜五个有参考指标量的是同一个立方体，惩罚的却不是同一种错误。*

![02 逐波段平均，天然偏乐观](../assets/cards/2026-11/2026-11-30_02_formula.png)

*02｜对数函数上凸，逐波段平均恒不低于整体平均，差值就是坏波段的体积。*

![03 只看方向，不看长短](../assets/cards/2026-11/2026-11-30_03_concept.png)

*03｜SAM 对整体亮度缩放完全免疫，光谱漂移才会让它抬起来。*

![04 归一化之后，谁在捣乱一目了然](../assets/cards/2026-11/2026-11-30_04_comparison.png)

*04｜ERGAS 逐波段归一化让弱能量波段有同等话语权，代价是单波段污染即爆表。*

![05 四种退化，四个盲区](../assets/cards/2026-11/2026-11-30_05_code.png)

*05｜同一份真值只改退化方式，四个场景跑出四种指标失效顺序。*

![06 两个指标打架时，先问它惩罚什么](../assets/cards/2026-11/2026-11-30_06_summary.png)

*06｜指标不是裁判而是探针，一张表至少并列一个空间指标与一个光谱指标。*

> 卡片口径说明：PSNR 的 L 取数据动态范围（本仓统一按 1.0 归一化，对应 0 dB 基准的约定）；SAM 一律以度为单位，弧度值乘以 57.3 换算；ERGAS 的 r 为 HR-MSI 与 LR-HSI 的空间比。四组实验数值均来自本日 notebook 的受控退化脚本，未经二次平滑。

## 5. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

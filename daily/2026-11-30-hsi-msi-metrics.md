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

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **指标不是裁判而是探针**：`PSNR` 对高频模糊迟钝、`SAM` 对整体亮暗缩放完全失明（$0^\circ$）、逐波段 `mSSIM` 对跨波段光谱扭曲极迟钝（仍 `0.995+`），顶会论文必须并列空间与光谱互补指标。
> 2. **PSNR 两大口径坑**：因 $-10\log_{10}(t)$ 严格凸，由 Jensen 不等式恒有 $\operatorname{mPSNR} \ge \operatorname{gPSNR}$；且把动态范围 `MAX` 从 `1.0` 换成逐波段峰值 `max(Z_k)`，同一份结果可凭空相差 **3~6 dB**（1.2 节实测相差 `4.83 dB`）。
> 3. **SAM 与 ERGAS 的精准分工**：`SAM` 测像素光谱向量夹角（需核对 `deg` vs `rad` 相差 $57.3\times$），`ERGAS` 逐波段除以均值 $\mu(Z_k)$ 并乘以 $100/r$，补足了 `SAM` 的幅值盲区，但**严禁用于零均值（`z-score`）或含近零坏波段的数据**。

**位置与权威来源**：Week 1 Day 3（有参考评价体系奠基），承接 [Day 2 空间与光谱算子](./2026-11-29-psf-fft-srf.md)，为明日 [Day 4 Wald 协议与 QNR](./2026-12-01-wald-qnr-preprocessing.md) 铺路。统一符号：参考真值 $\mathcal{Z}\in\mathbb{R}^{H\times W\times B}$（矩阵展开 $Z\in\mathbb{R}^{B\times N}, N=HW$），重建结果 $\widehat{\mathcal{Z}}$；第 $k$ 波段图 $Z_k\in\mathbb{R}^{H\times W}$，第 $p$ 像素光谱列向量 $z_p\in\mathbb{R}^{B\times 1}$，下采样倍率 $r = H/h = W/w$。权威来源：Yokoya et al. (*IEEE GRSM*, 2017)；Dian et al. (*Information Fusion*, 2021)；Kruse et al. (1993, `SAM`)；Wald (2000, `ERGAS`)；Wang et al. (2002/2004, `UIQI/SSIM`)；Garzelli & Nencini (2009, `Q2n`)。

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [HyperEvalSR 评测库（PyPI）](https://pypi.org/project/HyperEvalSR/) | PyPI 开源包 | 开箱即用的高光谱超分/融合评测指标（PSNR/SSIM/SAM/ERGAS/RMSE） |
| 必读 | [scikit-image structural_similarity 官方文档](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity) | scikit-image Docs | 核对 data_range、win_size 与高斯加权默认口径差异 |
| 选读 | [Hyperspectral Pansharpening Toolbox（含 Q2n）](https://github.com/matciotola/hyperspectral_pansharpening_toolbox) | GRIP-UNINA / GitHub | 对照 MATLAB 与 Python 实现中的 Q2n / SAM / ERGAS 计算细节 |
| 选读 | [PanCollection & DLPan 评测基准](https://github.com/liangjiandeng/PanCollection) | Deng et al. / GitHub | 参考主流融合论文中统一表格指标与多传感器口径 |
| 选读 | [HIF Benchmarking 指标计算模块](https://github.com/magamig/hif-benchmarking) | KU Leuven / GitHub | 查看跨数据集批量计算 PSNR/SSIM/SAM/ERGAS 的脚本组织 |

</details>

---

#### 1. 为什么高光谱融合不能只看 PSNR？（三大盲区手算拆解）

**Why｜单指标必然存在盲区。** 高光谱立方体同时承载**空间纹理结构**、**光谱曲线形状**与**辐射幅值尺度**三个维度，任何单一标量都无法无损压缩三者误差。点击下方标签页，通过 3 个极简数值手算例一眼看穿 `PSNR`、`SAM` 与 `ERGAS` 的盲区与陷阱：

<div class="il-tabs" data-title="三大指标核心陷阱 · 具体数值手算例">
<section data-tab="1. mPSNR vs gPSNR（Jensen 不等式）">

设 $B=2$ 个波段，固定 $\mathrm{MAX} = 1.0$，两波段误差不均匀：$\operatorname{MSE}_1 = 0.0001$（较干净），$\operatorname{MSE}_2 = 0.0009$（较差）。

- **逐波段平均 `mPSNR`**：
  - $\operatorname{PSNR}_1 = 10\log_{10}(1/0.0001) = 40.00\text{ dB}$
  - $\operatorname{PSNR}_2 = 10\log_{10}(1/0.0009) = 30.46\text{ dB}$
  - $\operatorname{mPSNR} = \frac{40.00 + 30.46}{2} = \mathbf{35.23\text{ dB}}$
- **全局平均 `gPSNR`**：
  - 全局均方误差 $\overline{\operatorname{MSE}} = \frac{0.0001 + 0.0009}{2} = 0.0005$
  - $\operatorname{gPSNR} = 10\log_{10}(1/0.0005) = \mathbf{33.01\text{ dB}}$

**结论**：同一份结果，`mPSNR` 天然比 `gPSNR` 高出 **`2.22 dB`**！若再把第 2 波段动态范围换成逐波段峰值 $\mathrm{MAX}_2 = 0.5$，该波段 PSNR 直接再掉 $20\log_{10}(0.5) = -6.02\text{ dB}$。

</section>
<section data-tab="2. SAM 整体缩放失明 vs 波段扭曲">

取某像素 3 波段真实光谱 $z = [0.4,\ 0.8,\ 0.6]^\top$（模长 $\|z\|_2 = \sqrt{0.16+0.64+0.36} = \sqrt{1.16}$）：

- **情形 A（整体放大 1.5 倍）**：$\hat{z}_A = 1.5 z = [0.6,\ 1.2,\ 0.9]^\top$
  $$
  \cos\theta_A = \frac{z^\top(1.5z)}{\|z\|_2 \cdot 1.5\|z\|_2} = \frac{1.5}{1.5} = 1 \;\Longrightarrow\; \theta_A = \mathbf{0.00^\circ}
  $$
  像素亮暗全错了一半，**`SAM` 却打满分 $0^\circ$**！
- **情形 B（波段增益偏斜 $[1.1, 0.9, 1.0]$）**：$\hat{z}_B = [0.44,\ 0.72,\ 0.60]^\top$
  - 内积 $z^\top \hat{z}_B = 0.176 + 0.576 + 0.360 = 1.112$；模长 $\|\hat{z}_B\|_2 = \sqrt{1.072}$
  - $\cos\theta_B = \frac{1.112}{\sqrt{1.16 \times 1.072}} \approx 0.99719 \;\Longrightarrow\; \theta_B = \arccos(0.99719) \approx \mathbf{4.30^\circ}$

**结论**：`SAM` 只认向量方向、不认长短；整体缩放完全免疫，但对跨波段相对扭曲极度敏感。

</section>
<section data-tab="3. ERGAS 暗波段均值爆炸">

设 $B=2$ 个波段、倍率 $r=4$（系数 $100/r = 25$），两波段绝对误差完全相同：$\operatorname{RMSE}_1 = \operatorname{RMSE}_2 = 0.01$。

- **正常亮度**：两波段均值 $\mu_1 = 0.50,\ \mu_2 = 0.50$：
  $$
  \operatorname{ERGAS} = 25 \sqrt{\frac{(0.01/0.50)^2 + (0.01/0.50)^2}{2}} = 25 \times 0.02 = \mathbf{0.50}
  $$
- **混入 1 个暗/水汽波段**：$\mu_1 = 0.50$，但第 2 波段均值 $\mu_2 = 0.01$：
  $$
  \operatorname{ERGAS} = 25 \sqrt{\frac{0.02^2 + 1.00^2}{2}} \approx 25 \times 0.7072 = \mathbf{17.68}
  $$

**结论**：仅仅把 1 个波段的均值从 `0.50` 降到 `0.01`，哪怕绝对误差丝毫没变，`ERGAS` 也瞬间暴涨 **35 倍**！若做 `z-score` 零均值化（$\mu_k \approx 0$），分母趋零直接导致指标报废。

</section>
</div>

---

#### 2. PSNR（峰值信噪比）：全局 PSNR vs 逐波段 mPSNR 与 MAX 口径坑

- **第 $k$ 波段 MSE 与单波段 PSNR**：
  $$
  \operatorname{MSE}_k = \frac{1}{HW}\sum_{u=1}^{H}\sum_{v=1}^{W}\bigl(\underbrace{Z_k[u,v]}_{\text{真值}} - \underbrace{\widehat{Z}_k[u,v]}_{\text{重建}}\bigr)^2, \qquad
  \operatorname{PSNR}_k = 10 \log_{10}\!\left(\frac{\mathrm{MAX}_k^2}{\operatorname{MSE}_k}\right)
  $$
- **逐波段平均 PSNR（`mPSNR`，HSI-MSI 论文最常用）** vs **全局 PSNR（`gPSNR`）**：
  $$
  \operatorname{mPSNR} = \frac{1}{B}\sum_{k=1}^{B} 10 \log_{10}\!\left(\frac{\mathrm{MAX}_k^2}{\operatorname{MSE}_k}\right), \qquad
  \operatorname{gPSNR} = 10 \log_{10}\!\left(\frac{\mathrm{MAX}^2}{\frac{1}{B}\sum_{k=1}^{B}\operatorname{MSE}_k}\right)
  $$

**Boundary｜两个让跨论文对比直接失效的口径陷阱**：
1. **$\operatorname{mPSNR} \ge \operatorname{gPSNR}$ 恒成立（当 $\mathrm{MAX}_k \equiv \mathrm{MAX}$）**：$f(t) = -10\log_{10}(t)$ 严格凸，由 Jensen 不等式，只要各波段误差不均匀，`mPSNR` 必然系统性高于 `gPSNR`。
2. **`MAX`（`data_range`）取法不同可差 3~6 dB**：常见有固定 `1.0`（归一化后）、全图峰值 $\max(\mathcal{Z})$、以及逐波段峰值 $\max(Z_k)$ 三种口径。复现对比必须统一所有基线到同一份评测代码，并显式注明 `mPSNR/gPSNR` 与 `MAX` 口径。

---

#### 3. SSIM 与 UIQI：亮度、对比度、结构三因子拆解

在波段 $k$ 的局部窗口（如 $8\times 8$ 均值窗或 $11\times 11$ 高斯窗）内，记真值与估计块的均值、方差与协方差为 $\mu_x, \mu_y, \sigma_x^2, \sigma_y^2, \sigma_{xy}$：

$$
\operatorname{UIQI}(x, y)
= \underbrace{\frac{\sigma_{xy}}{\sigma_x \sigma_y}}_{\text{相关性（结构）}}
\cdot \underbrace{\frac{2\mu_x\mu_y}{\mu_x^2 + \mu_y^2}}_{\text{亮度一致性}}
\cdot \underbrace{\frac{2\sigma_x\sigma_y}{\sigma_x^2 + \sigma_y^2}}_{\text{对比度一致性}}
= \frac{4\sigma_{xy}\,\mu_x\mu_y}{(\sigma_x^2 + \sigma_y^2)(\mu_x^2 + \mu_y^2)}
$$

引入稳定常数 $C_1 = (K_1 L)^2,\ C_2 = (K_2 L)^2$（默认 $K_1=0.01, K_2=0.03$，$L$ 为 `data_range`），即得标准 **SSIM**：

$$
\operatorname{SSIM}(x, y)
= \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}
$$

**Boundary｜三个工程细节**：
1. **UIQI 是 $C_1=C_2=0$ 的特例**：平坦/全黑块极易除零报 `NaN`，实现必加 $\epsilon$ 或过滤退化窗口；
2. **滑窗 vs 全局**：严格定义是在局部滑窗上逐窗计算再平均（1.2 节脚本为简洁采用全局统计，正式评测用 `skimage.metrics.structural_similarity` 并锁定 `win_size` 与 `data_range`）；
3. **跨波段盲区**：哪怕不同波段增益反向偏斜 $\pm 8\%$，只要单波段内部纹理未变，`mSSIM` 仍可达 `0.995+`。

---

#### 4. SAM（光谱角映射）：只认“光谱形状”，不认“整体亮暗”

对第 $p$ 个像素的真值与重建光谱列向量 $z_p, \hat{z}_p \in \mathbb{R}^{B \times 1}$：

$$
\theta_p = \arccos\!\left(\frac{\langle \underbrace{z_p}_{B\times 1},\, \underbrace{\hat{z}_p}_{B\times 1} \rangle}{\|z_p\|_2 \, \|\hat{z}_p\|_2}\right), \qquad
\operatorname{SAM}(Z, \widehat{Z}) = \frac{1}{N}\sum_{p=1}^{N} \theta_p
$$

**Boundary｜三连坑**：
1. **弧度（`rad`）vs 角度（`deg`）相差 $180/\pi \approx 57.3$ 倍**：论文表头常只写 `SAM` 不标单位，看到 `0.03` vs `2.1` 务必先核对单位；
2. **整体正标量缩放不变**：$\operatorname{SAM}(Z, \alpha Z) \equiv 0$（$\alpha>0$），但逐波段乘不同系数（$\widehat{Z}=DZ$）会立刻飙升；
3. **数值防 `NaN`**：`np.arccos` 前**必须 `np.clip(cos_val, -1.0, 1.0)`** 防浮点舍入越界（如 `1.0000000000000002`），并对全零掩码像素加 `eps` 或排除。

---

#### 5. ERGAS（相对无量纲全局综合误差）：统一倍率与多波段量纲

$$
\operatorname{ERGAS}(Z, \widehat{Z})
= 100 \cdot \underbrace{\frac{h}{l}}_{\text{分辨率比 } 1/r} \sqrt{\frac{1}{B}\sum_{k=1}^{B}\left(\frac{\operatorname{RMSE}(Z_k, \widehat{Z}_k)}{\mu(Z_k)}\right)^2}
$$

- **记号避坑**：Wald 原文中 $h$ 为高分地面采样距离 GSD（小）、$l$ 为低分 GSD（大），故 $h/l = 1/r$（如 $r=4 \Rightarrow 100/r = 25$），切勿与图像行数 $H, h$ 混淆；
- **适用边界**：对全局单位缩放（$cZ, c\widehat{Z}$）不变，对单侧幅值偏移（$\widehat{Z}=1.05Z$）敏感；**严禁用于零均值数据**；不同倍率 $r$ 之间不可直接横比绝对值（$r=8$ 的系数只有 $r=4$ 的一半）。

---

#### 6. $Q2^n$（超复数拓展）：分步拆解空间-光谱联合评测

为了弥补 `mUIQI / mSSIM` 丢失波段间联合相关性的短板，Garzelli & Nencini 利用 Cayley-Dickson 构造将四元数指标 `Q4` 推广至 $2^n$ 维超复数 **$Q2^n$**。点击下方分步推演器理清其计算流：

<div class="il-stepper" data-title="Q2n 超复数空间-光谱联合指标 · 四步计算流">
<section data-step="1. 2ⁿ 维超复数补零编码">

选择满足 $2^n \ge B$ 的最小 2 的幂次（例如 CAVE $B=31 \Rightarrow 2^5 = 32$，补 1 个零通道；PaviaU $B=103 \Rightarrow 2^7 = 128$），将每个像素 $p$ 的光谱向量映射为 $2^n$ 维超复数 $z_p \in \mathbb{H}_{2^n}$。

</section>
<section data-step="2. 局部块划分">

将 $H \times W$ 图像划分为若干 $N_{\text{blk}} \times N_{\text{blk}}$ 局部块（遥感标准基准常用 `32×32` 或 `16×16`）。

- 注意：块尺寸、是否重叠滑窗与边界裁切会轻微影响最终小数点后第 3~4 位。

</section>
<section data-step="3. 块内超复数统计">

在每个局部块内计算超复数均值 $\bar{z}, \bar{\hat{z}}$、实值方差 $\sigma_z^2, \sigma_{\hat{z}}^2$ 与超复数协方差 $\sigma_{z,\hat{z}}$，代入与 UIQI 同构的模长三因子公式：

$$
Q2^n_{\text{blk}}
= \frac{|\sigma_{z,\hat{z}}|}{\sigma_z \sigma_{\hat{z}}}
\cdot \frac{2\sigma_z \sigma_{\hat{z}}}{\sigma_z^2 + \sigma_{\hat{z}}^2}
\cdot \frac{2|\bar{z}|\,|\bar{\hat{z}}|}{|\bar{z}|^2 + |\bar{\hat{z}}|^2}
$$

</section>
<section data-step="4. 全局平均与工程复现">

对所有局部块的 $Q2^n_{\text{blk}}$ 求平均，得值域 $[0, 1]$（越接近 1 越好）的联合质量分。

- **工程建议**：发论文正式对比时，优先调用领域公认标准实现（Vivone / Yokoya 基准工具箱）并锁定块尺寸参数。

</section>
</div>

---

#### 7. 五大指标决策级横评与交互灵敏度沙盒

| 指标 | 理想值（最优方向） | 核心测什么 | 对整体缩放 $\alpha Z$ | 对空间模糊 | 对波段光谱扭曲 | 论文/工程高频避坑点 |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **`PSNR` (`mPSNR`)** | $+\infty$（越大越好） | 像素级绝对 L2 误差 | 敏感 | 中等 | 敏感 | 必查 `mPSNR` vs `gPSNR`；必查 `MAX=1` 还是逐波段 `max(Z_k)` |
| **`SSIM` (`mSSIM`)** | $1$（越大越好） | 单波段局部亮度/对比度/结构 | 较弱 | 敏感 | **极迟钝** | 必查滑窗尺寸与 `data_range`；单看它抓不住光谱错配 |
| **`UIQI` (`mUIQI`)** | $1$（越大越好） | 无稳定常数的结构质量 | 较弱 | 敏感 | **极迟钝** | 平坦/全黑块易除零 `NaN`；是 $Q2^n$ 的单波段退化原型 |
| **`SAM`** | $0$（越小越好） | 逐像素光谱向量夹角（形状） | **完全失明（$0^\circ$）** | 较弱 | **极敏感** | 必查角度制 `deg` vs 弧度制 `rad`；`arccos` 前必须 `clip(-1, 1)` |
| **`ERGAS`** | $0$（越小越好） | 跨波段相对 RMSE + 倍率标定 | 敏感（相对误差） | 敏感 | 敏感 | 严禁用于零均值数据；不同倍率 $r$ 的数值不可直接横比 |
| **`Q2n`** | $1$（越大越好） | 空间-光谱联合超复数质量 | 敏感 | 敏感 | 敏感 | 必查块尺寸 $N_{\text{blk}}$ 与基准工具箱版本 |

拖动下方交互沙盒滑块，实时观察 `RMSE`、倍率 `r`、波段均值 `μ(Z_k)` 与动态范围 `MAX` 如何剧烈撬动 `PSNR` 与 `ERGAS`：

```il-sim
{
  "title": "PSNR / ERGAS / SAM 灵敏度与口径陷阱交互沙盒",
  "subtitle": "拖动 RMSE、倍率 r、波段均值 μ 与动态范围 MAX，观察暗波段 ERGAS 爆炸与 MAX 口径导致的 PSNR 跳变",
  "params": [
    { "id": "rmse", "label": "波段均方根误差 RMSE", "min": 0.005, "max": 0.10, "step": 0.005, "value": 0.02 },
    { "id": "r", "label": "空间下采样倍率 r", "min": 2, "max": 16, "step": 1, "value": 4 },
    { "id": "mu", "label": "波段真值均值 μ(Z_k)", "min": 0.02, "max": 0.80, "step": 0.02, "value": 0.40 },
    { "id": "maxv", "label": "PSNR 动态范围 MAX", "min": 0.40, "max": 1.00, "step": 0.05, "value": 1.00 }
  ],
  "metrics": [
    { "label": "PSNR (当前 MAX)", "expr": "10 * log10((maxv^2) / (rmse^2))", "unit": "dB", "precision": 2, "highlight": true },
    { "label": "ERGAS (当前 r, μ)", "expr": "(100 / r) * (rmse / mu)", "precision": 2, "highlight": true },
    { "label": "MAX 口径偏移 (vs 1.0)", "expr": "20 * log10(maxv)", "unit": "dB", "precision": 2 },
    { "label": "纯整体缩放时 SAM", "expr": "0", "unit": "°", "precision": 2 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "波段真值均值 μ(Z_k)",
    "yLabel": "ERGAS 数值",
    "xMin": 0.02,
    "xMax": 0.60,
    "steps": 29,
    "yMin": 0,
    "yMax": 40,
    "series": [
      { "label": "当前倍率 r 的 ERGAS", "expr": "min(40, (100 / r) * (rmse / x))", "color": "#6366f1" },
      { "label": "基准 r=4 的 ERGAS", "expr": "min(40, 25 * (rmse / x))", "color": "#f59e0b" },
      { "label": "经验参考线 (ERGAS=3)", "expr": "3", "color": "#10b981" }
    ]
  },
  "insights": [
    { "when": "mu <= 0.08", "text": "暗波段警报！波段均值 μ 趋近 0 时 ERGAS 按 1/μ 急剧爆炸，水汽坏波段或 z-score 标准化会直接毁掉整图 ERGAS！" },
    { "when": "maxv <= 0.85", "text": "MAX 口径陷阱：仅把 MAX 从 1.0 降到当前值，在完全相同的 RMSE 下 PSNR 就凭空掉了好几个 dB！" },
    { "when": "r >= 8", "text": "倍率缩放效应：r ≥ 8 时前置系数 100/r 变小，相同 RMSE 下 ERGAS 数值反而更低，因此跨倍率不可直接比绝对值。" },
    { "when": "mu > 0.08", "text": "正常亮度区间：ERGAS 稳定度量相对误差，与对整体缩放失明的 SAM（0°）形成完美互补。" }
  ]
}
```

---

### 1.2 代码实践 / 实验现象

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

---

#### 8. 交互式即时自测与费曼检验

```il-quiz
{
  "title": "Day 3 核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "在动态范围 MAX 相同的情况下，为什么逐波段平均 mPSNR 总是大于等于全局 gPSNR？",
      "options": [
        "因为 mPSNR 忽略了误差最大的波段",
        "因为 f(t) = -10·log10(t) 是严格凸函数，由 Jensen 不等式，均值先取对数再平均 ≥ 先平均再取对数",
        "因为 mPSNR 使用的是自然对数 ln 而 gPSNR 使用 log10"
      ],
      "answer": 1,
      "explain": "f(t) = -10 log10(t) 的二阶导数 f''(t) = 10/(t² ln 10) > 0 严格凸。只要各波段 MSE 不完全相等，mPSNR 就严格高于 gPSNR。"
    },
    {
      "q": "某融合模型把整幅高光谱图像的反射率整体错误放大了 5%（Ẑ = 1.05 Z），以下哪个指标会完全“失明”？",
      "options": [
        "PSNR",
        "ERGAS",
        "SAM"
      ],
      "answer": 2,
      "explain": "SAM 只计算像素光谱向量的夹角，整体乘以正标量 α=1.05 时分子分母的 α 精确抵消，SAM 恒为 0°；而 PSNR 和 ERGAS 都会立刻报警。"
    },
    {
      "q": "复现论文时，为什么绝对不能在经过 z-score（零均值）标准化的数据上直接计算 ERGAS？",
      "options": [
        "因为 z-score 会把图像尺寸缩小 r 倍",
        "因为 ERGAS 的分母是各波段真值均值 μ(Z_k)，零均值化后分母趋近于 0，导致 ERGAS 直接爆炸失真",
        "因为 z-score 之后无法计算均方根误差 RMSE"
      ],
      "answer": 1,
      "explain": "ERGAS 逐波段计算 RMSE_k / μ(Z_k)。零均值化后 μ(Z_k) ≈ 0，除以极小值会让比值飙升至天文数字，彻底丧失评价意义。"
    }
  ]
}
```

**开放式费曼自测题（闭卷回答，先不填复盘）**

1. **物理直觉**：为什么对整幅高光谱图乘以 `1.05` 时 `SAM` 严格等于 $0^\circ$，而给不同波段分别乘 `[1.08, 0.92, ...]` 时 `mSSIM` 仍有 `0.995+` 但 `SAM` 飙升？这说明单看某一个指标有什么风险？
2. **公式与维度推导**：不看笔记，写出 `SAM` 与 `ERGAS` 的数学公式并标出向量/波段维度；用 Jensen 不等式解释为什么在 `MAX` 相同时 `mPSNR` 总是大于等于 `gPSNR`。
3. **口径与工程避坑**：复现别人论文表格时，如果发现你的 `PSNR` 比对方低了 4 dB、或者 `SAM` 比对方大了几十倍，在怀疑自己模型训坏之前，应该先排查哪 3 个评测口径问题？为什么不能在 `z-score`（零均值）标准化后的数据上直接算 `ERGAS`？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：整体乘 `1.05` 不改变像素光谱向量的方向，夹角为 $0^\circ$（SAM 失明）；波段分别乘 `[1.08, 0.92, ...]` 改变了光谱方向（SAM 飙升），但单个波段内部只是常数缩放、空间纹理相关性未变，故逐波段 `mSSIM` 仍高达 `0.995+`。单看任何指标都会放过其盲区里的严重失真，必须联合空间与光谱指标。
2. **第 2 题要点**：$\operatorname{SAM} = \frac{1}{N}\sum_{p=1}^N \arccos\!\bigl(\frac{z_p^\top \hat{z}_p}{\|z_p\|_2\|\hat{z}_p\|_2}\bigr)$（$z_p, \hat{z}_p\in\mathbb{R}^{B\times 1}$）；$\operatorname{ERGAS} = \frac{100}{r}\sqrt{\frac{1}{B}\sum_{k=1}^B (\frac{\operatorname{RMSE}_k}{\mu(Z_k)})^2}$。因 $f(t)=-10\log_{10}(t)$ 严格凸，由 Jensen 不等式 $\frac{1}{B}\sum_k f(\operatorname{MSE}_k) \ge f(\frac{1}{B}\sum_k \operatorname{MSE}_k)$，即 $\operatorname{mPSNR} \ge \operatorname{gPSNR}$。
3. **第 3 题要点**：优先排查 3 个口径：① `PSNR` 的动态范围 `MAX` 是固定 `1.0` 还是逐波段峰值 `max(Z_k)`（以及 `mPSNR` vs `gPSNR`）；② `SAM` 单位是角度制 `deg` 还是弧度制 `rad`（相差 $57.3\times$）；③ 是否包含边界裁切或不同归一化还原方式。`z-score` 使 $\mu(Z_k)\approx 0$，会导致 `ERGAS` 分母趋零直接爆炸。

</details>

## 2. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览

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

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

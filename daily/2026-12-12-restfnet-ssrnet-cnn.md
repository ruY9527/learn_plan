---
date: 2026-12-12
week: Week 3
track: hsi-msi
secondaryTracks: [dl-math]
type: study
topic: Day 15 - 纯数据驱动 CNN 双分支融合：ResTFNet 与 SSR-Net 精读
summary: 对比 ResTFNet 双分支残差架构与 SSR-Net 空间/光谱边缘物理损失，用 PyTorch 实测双边缘损失增益。
tags: [HSI-MSI, CNN, ResTFNet, SSR-Net, PyTorch]
status: draft
---

# 2026-12-12｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **ResTFNet 解决“异构模态硬拼”与“L2 模糊”**：用独立 HSI/MSI 双流编码器先各自抽取模态专属特征，再用 U-Net 残差解码；并用 **L1 损失替代 L2（MSE）**，避免平方误差对大边缘残差的过度惩罚导致的模糊平均解。
> 2. **SSR-Net 用两个一阶差分损失把黑盒拆白**：`CMMI → SpatR → SpecR` 将空间锐化与光谱精修分阶段解耦，实测仅加 $\mathcal{L}_{\text{spat}} + \mathcal{L}_{\text{spec}}$ 即令 `PSNR +1.62 dB`、光谱梯度误差骤降 **`35.9%`**；核心数学直觉是**保住相邻波段斜率就能直接压低 `SAM`**。
> 3. **纯 CNN 的致命天花板**：网络内部没有显式写入物理退化算子 $(\mathbf{B}, S, R)$，卷积核只能死记训练集的 PSF 与 SRF，一旦测试集换模糊核或换传感器即大幅掉分——这直接催生明日的 **MHF-Net 深度展开**。

**位置与权威来源**：Week 3 Day 1（阶段二 `4+2+1` 双线节奏启航，纯数据驱动 CNN 基石）。核心来源：**ResTFNet**（Liu, Liu & Wang, *Information Fusion* 2020）；**SSR-Net**（Zhang, Xu, Zhang & Shen, *IEEE TGRS* 2021）。

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [SSR-NET 官方 PyTorch 源码](https://github.com/hw2hwei/SSRNET) | Zhang et al. / GitHub | IEEE TGRS 2020 空间-光谱重建网络官方代码与损失实现 |
| 必读 | [TFNet / ResTFNet PyTorch 源码](https://github.com/liouxy/tfnet_pytorch) | Liu et al. / GitHub | 双流残差融合网络架构与 L1 损失训练脚本 |
| 选读 | [CNN-FUS 即插即用基线](https://github.com/renweidian/CNN-FUS) | Dian et al. / GitHub | 对比纯数据驱动 CNN 与模型驱动 PnP CNN 的泛化差异 |
| 选读 | [HSI-MSI-Image-Fusion 综合仓库](https://github.com/CVC-Lab/HSI-MSI-Image-Fusion) | CVC-Lab / GitHub | 查阅多种早期 CNN 融合基线的实现与对比 |
| 选读 | [Hyperspectral-Image-Super-Resolution-Benchmark](https://github.com/junjun-jiang/Hyperspectral-Image-Super-Resolution-Benchmark) | Junjun Jiang / GitHub | 追踪 CNN 之后从双流融合走向深度展开的演进路线 |

</details>

---

#### 1. ResTFNet：双流残差融合与“为什么 L1 比 L2 边缘更锐利”

早期 CNN 融合最直接的做法是把 LR-HSI 双三次上采样后与 HR-MSI 在通道维硬拼（`Concat`）送进单路网络。但两路输入的物理分布截然不同：上采样 LR-HSI 携带 $B$ 个精细光谱波段但空间高频全失，HR-MSI 携带锐利边缘但仅有 $b$ 个粗糙波段——单路首层卷积强行用同一组滤波器混合两类信号，极易顾此失彼。

**ResTFNet 的三步核心设计**：
1. **双流独立编码（Two-Stream Feature Extraction）**：HSI 分支对上采样后的 LR-HSI（`[N, B, H, W]`）单独提光谱特征；MSI 分支对 HR-MSI（`[N, b, H, W]`）单独提锐利空间边缘特征，先各自把特征对齐到同一语义维度 $C$。
2. **多尺度拼接与残差解码（Skip-Connected Residual Decoder）**：将两路编码特征在通道维拼接，经带 U-Net 跳跃连接的残差模块逐级融合重建，既防止深层梯度消失，又把浅层高分边缘无损送回解码端。
3. **L1 像素损失替代 L2（MSE）**：采用 $\|\widehat{\mathcal{Z}} - \mathcal{Z}\|_1$ 替代 $\|\widehat{\mathcal{Z}} - \mathcal{Z}\|_2^2$，显著抑制高频轮廓的过平滑模糊。

<details class="il-fold">
<summary>展开数值手算例：1D 阶跃边缘证明为什么 L2 偏爱“糊成一片”，而 L1 容忍锐利边缘</summary>

假设真实图像在 4 个连续像素上存在一条锐利阶跃边缘，反射率真值为 $z = [0,\ 0,\ 1,\ 1]$。由于下采样存在位置不确定性，网络在边缘像素（第 2、3 像素）面临两种预测候选：
- **候选 A（锐利但左移 1 像素）**：$\hat{z}_A = [0,\ 1,\ 1,\ 1]$（误差 $e_A = [0, +1, 0, 0]$）；
- **候选 B（模糊过渡取均值）**：$\hat{z}_B = [0,\ 0.5,\ 0.5,\ 1]$（误差 $e_B = [0, +0.5, -0.5, 0]$）。

分别计算两种损失：
- **用 L2（MSE 分子）评价**：
  - $\mathcal{L}_2(\hat{z}_A) = 0^2 + 1^2 + 0^2 + 0^2 = \mathbf{1.00}$；
  - $\mathcal{L}_2(\hat{z}_B) = 0^2 + 0.5^2 + (-0.5)^2 + 0^2 = \mathbf{0.50}$！
  - **结论**：L2 损失对大误差按平方惩罚，使得“糊成 0.5 均值”的惩罚直接腰斩（`0.50 < 1.00`），反向传播会强迫网络在所有存在位置不确定性的边缘输出**条件期望（模糊均值）**。
- **用 L1（MAE 分子）评价**：
  - $\mathcal{L}_1(\hat{z}_A) = |1| = \mathbf{1.00}$；
  - $\mathcal{L}_1(\hat{z}_B) = |0.5| + |-0.5| = \mathbf{1.00}$。
  - **结论**：L1 对应条件中位数而非均值，不再对锐利跃变施加二次方重罚，因此能保留更清晰的建筑轮廓与道路边缘。

</details>

---

#### 2. SSR-Net：分阶段解耦与空间/光谱双边缘物理损失

ResTFNet 仍是纯端到端黑盒——你无法知道网络里哪一层在修空间、哪一层在修光谱。**SSR-Net** 用极简纯卷积结构（仅数万参数）引入了清晰的**阶段物理分工**：

1. **CMMI（跨模态信息注入）**：在入口处将双线性上采样的 LR-HSI 与 HR-MSI 拼接并做跨模态初始融合。
2. **SpatR（空间重建）+ 空间边缘损失（SpatE Loss）**：输出中间预测 $\widehat{\mathcal{Z}}_{\text{spat}}$，直接用水平/垂直一阶差分监督二维轮廓：
   $$
   \mathcal{L}_{\text{spat}}
   = \bigl\|\nabla_x \widehat{\mathcal{Z}}_{\text{spat}} - \nabla_x \mathcal{Z}\bigr\|_F^2
   + \bigl\|\nabla_y \widehat{\mathcal{Z}}_{\text{spat}} - \nabla_y \mathcal{Z}\bigr\|_F^2,
   \quad
   \begin{cases}
   (\nabla_x \mathcal{Z})_{:,u,v} = \mathcal{Z}_{:,u,v+1} - \mathcal{Z}_{:,u,v} \\
   (\nabla_y \mathcal{Z})_{:,u,v} = \mathcal{Z}_{:,u+1,v} - \mathcal{Z}_{:,u,v}
   \end{cases}
   $$
3. **SpecR（光谱重建）+ 光谱边缘损失（SpecE Loss）**：紧接 SpatR 之后，专门修正被空间锐化扭曲的光谱曲线，对最终输出 $\widehat{\mathcal{Z}}$ 施加波段维一阶差分监督：
   $$
   \mathcal{L}_{\text{spec}} = \bigl\|\nabla_\lambda \widehat{\mathcal{Z}} - \nabla_\lambda \mathcal{Z}\bigr\|_F^2,
   \qquad (\nabla_\lambda \mathcal{Z})_{k,u,v} = \mathcal{Z}_{k+1,u,v} - \mathcal{Z}_{k,u,v}
   $$
4. **联合总损失**：
   $$
   \mathcal{L}_{\text{total}} = \underbrace{\|\widehat{\mathcal{Z}} - \mathcal{Z}\|_F^2}_{\mathcal{L}_{\text{fus}}} + \alpha\,\mathcal{L}_{\text{spat}} + \beta\,\mathcal{L}_{\text{spec}}
   $$

**交互式张量形状追踪**：以标准 CAVE patch（`N=1, B=31, b=3, H=64, W=64, r=4`）为例，点击逐步追踪 SSR-Net 前向与双边缘损失的完整张量流：

<div class="il-stepper" data-title="SSR-Net 完整前向张量流与双边缘损失（Tensor Shape Trace）">
<section data-step="1. 异构双输入与上采样对齐">

- **LR-HSI 输入**：`Y_lr` 形状 `[1, 31, 16, 16]` $\xrightarrow{\text{Bilinear } \times 4}$ `up` 形状 **`[1, 31, 64, 64]`**；
- **HR-MSI 输入**：`X_msi` 形状 **`[1, 3, 64, 64]`**；
- 此时两路张量空间尺寸完全对齐为 `64×64`，准备跨模态拼接。

</section>
<section data-step="2. CMMI 跨模态信息注入">

- **通道拼接**：`torch.cat([up, X_msi], dim=1)` $\to$ 形状 **`[1, 34, 64, 64]`**（$31+3=34$）；
- **跨模态融合卷积**：`Conv3x3(34 → 31) + ReLU` $\to$ 初始融合特征 `x` 形状 **`[1, 31, 64, 64]`**，把 HR-MSI 空间结构初步注入高光谱波段。

</section>
<section data-step="3. SpatR 空间重建 + L_spat 监督">

- **残差空间重建**：`out_spat = x + SpatR(x)`（两层 `Conv3x3(31→31)`），形状 **`[1, 31, 64, 64]`**；
- **空间梯度张量**：
  - 水平差分 `dx = out_spat[:, :, :, 1:] - out_spat[:, :, :, :-1]` $\to$ 形状 **`[1, 31, 64, 63]`**；
  - 垂直差分 `dy = out_spat[:, :, 1:, :] - out_spat[:, :, :-1, :]` $\to$ 形状 **`[1, 31, 63, 64]`**；
- 与真值 `Z_gt` 的 `(dx_g, dy_g)` 算 MSE 得到 $\mathcal{L}_{\text{spat}}$，强迫 SpatR 先把二维轮廓拉直。

</section>
<section data-step="4. SpecR 光谱重建 + L_fus & L_spec 监督">

- **残差光谱精修**：`out_spec = out_spat + SpecR(out_spat)`，最终预测 $\widehat{\mathcal{Z}}$ 形状 **`[1, 31, 64, 64]`**；
- **光谱梯度张量**：波段差分 `dlam = out_spec[:, 1:, :, :] - out_spec[:, :-1, :, :]` $\to$ 形状 **`[1, 30, 64, 64]`**（沿波段维减 1）；
- 同时计算像素重建 $\mathcal{L}_{\text{fus}}$ 与光谱斜率 $\mathcal{L}_{\text{spec}}$，将最终输出的光谱曲线拉回真实物理形状。

</section>
</div>

<details class="il-fold">
<summary>展开 3 波段数值手算例：同等 MSE 下，为什么 L_spec 能一眼揪出锯齿畸变并压低 SAM？</summary>

设某像素的 3 波段真实光谱向量为 $z = [0.2,\ 0.5,\ 0.8]^\top$（真实波段斜率 $\nabla_\lambda z = [0.3,\ 0.3]^\top$，模长 $\|z\|_2 = \sqrt{0.93} \approx 0.9644$）。现有两个预测结果，它们的**像素均方误差（MSE）完全相同**：
- **预测 A（波段锯齿抖动）**：$\hat{z}_A = [0.3,\ 0.4,\ 0.9]^\top$，逐波段误差 $e_A = [+0.1,\ -0.1,\ +0.1]^\top \implies \operatorname{MSE}_A = \mathbf{0.01}$；
- **预测 B（整体亮度微偏，但斜率完好）**：$\hat{z}_B = [0.3,\ 0.6,\ 0.9]^\top$，逐波段误差 $e_B = [+0.1,\ +0.1,\ +0.1]^\top \implies \operatorname{MSE}_B = \mathbf{0.01}$。

1. **计算光谱边缘损失 $\mathcal{L}_{\text{spec}}$**：
   - 预测 A 斜率 $\nabla_\lambda \hat{z}_A = [0.1,\ 0.5]^\top \implies \mathcal{L}_{\text{spec}}(\hat{z}_A) = (0.1-0.3)^2 + (0.5-0.3)^2 = \mathbf{0.08}$；
   - 预测 B 斜率 $\nabla_\lambda \hat{z}_B = [0.3,\ 0.3]^\top \implies \mathcal{L}_{\text{spec}}(\hat{z}_B) = 0^2 + 0^2 = \mathbf{0.00}$！
2. **计算光谱角 `SAM`**：
   - 预测 A：$\|\hat{z}_A\|_2 = \sqrt{1.06} \approx 1.0296$，$z^\top \hat{z}_A = 0.98 \implies \cos\theta_A \approx 0.9870 \implies \operatorname{SAM}_A \approx \mathbf{9.25^\circ}$；
   - 预测 B：$\|\hat{z}_B\|_2 = \sqrt{1.26} \approx 1.1225$，$z^\top \hat{z}_B = 1.08 \implies \cos\theta_B \approx 0.9977 \implies \operatorname{SAM}_B \approx \mathbf{3.88^\circ}$！

**硬核结论**：纯像素 MSE 对预测 A 和 B **完全瞎眼**（同为 `0.01`），但 $\mathcal{L}_{\text{spec}}$ 立刻给锯齿光谱 A 施加 `0.08` 的重罚、把 `SAM` 砍掉一半以上！这就是 1.2 节中 $\mathcal{L}_{\text{spec}}$ 让光谱梯度 MAE 暴降 `35.9%` 的数学本质。

</details>

---

#### 3. 三大纯 CNN 融合范式对比、交互沙盒与结构天花板

点击下方标签页，横向对比单路直拼、ResTFNet 与 SSR-Net 的决策级差异：

<div class="il-tabs" data-title="纯 CNN 融合三大范式对比：单路直拼 vs ResTFNet vs SSR-Net">
<section data-tab="单路 Early Concat（基线）">

- **做法**：LR-HSI 上采样后直接与 HR-MSI 拼接，送入普通单路堆叠 CNN。
- **优点**：实现最简单（10 行代码），适合做最低对照基线。
- **缺点**：首层卷积强行混合“高光谱模糊图”与“低光谱锐利图”，特征提取互相干扰；缺乏分阶段约束，容易空间模糊或光谱漂移。

</section>
<section data-tab="ResTFNet (2020)">

- **做法**：双流独立编码器分别提取 HSI 光谱特征与 MSI 空间特征，再通过带 U-Net 跳跃连接的残差解码器融合，配合 **L1 像素损失**。
- **优点**：缓解了异构模态冲突，L1 损失与多尺度 U-Net 显著提升高频轮廓清晰度与感受野。
- **缺点**：仍是端到端黑盒特征映射，参数量比 SSR-Net 大，缺乏显式光谱斜率约束。

</section>
<section data-tab="SSR-Net (2021)">

- **做法**：`CMMI → SpatR → SpecR` 串联轻量化残差卷积，用 **$\mathcal{L}_{\text{spat}}$（空间一阶梯度）+ $\mathcal{L}_{\text{spec}}$（光谱一阶梯度）** 显式分工两个阶段。
- **优点**：**极轻量**（纯 3×3 卷积仅数万参数）、可解释性更强、极擅长同时压低空间模糊与光谱角 `SAM`。
- **缺点**：纯 3×3 浅层堆叠的理论感受野较小（$L$ 层仅 $2L+1$ 像素），在 $r=8/16$ 超高倍率下难以覆盖完整低分像元邻域。

</section>
</div>

**交互式参数沙盒**：拖动空间/光谱边缘损失权重 $(\alpha, \beta)$、卷积层数 $L$ 与下采样倍率 $r$，观察纯 3×3 CNN 的**理论感受野是否盖得住 1 个低分像元**以及损失权重占比：

```il-sim
{
  "title": "SSR-Net 损失权重 (α, β) 与感受野覆盖率交互沙盒",
  "subtitle": "纯 3×3 卷积堆叠 L 层的理论感受野为 2L+1：拖动 α、β、层数 L 与倍率 r，检验感受野是否够用",
  "params": [
    { "id": "alpha", "label": "空间边缘权重 α", "min": 0, "max": 2.0, "step": 0.1, "value": 0.5 },
    { "id": "beta", "label": "光谱边缘权重 β", "min": 0, "max": 2.0, "step": 0.1, "value": 0.5 },
    { "id": "L", "label": "3×3 卷积总层数 L", "min": 2, "max": 12, "step": 1, "value": 5 },
    { "id": "r", "label": "空间下采样倍率 r", "min": 2, "max": 16, "step": 2, "value": 4 }
  ],
  "metrics": [
    { "label": "理论感受野 RF (2L+1)", "expr": "2 * L + 1", "unit": "px", "precision": 0, "highlight": true },
    { "label": "相对低分像元跨度 RF/r", "expr": "(2 * L + 1) / r", "unit": "×", "precision": 2 },
    { "label": "空间边缘损失权重占比", "expr": "alpha / (1 + alpha + beta) * 100", "unit": "%", "precision": 1 },
    { "label": "光谱边缘损失权重占比", "expr": "beta / (1 + alpha + beta) * 100", "unit": "%", "precision": 1 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "3×3 卷积堆叠层数 L",
    "yLabel": "像素跨度 (px)",
    "xMin": 1,
    "xMax": 12,
    "steps": 11,
    "yMin": 0,
    "yMax": 32,
    "series": [
      { "label": "纯 3×3 CNN 理论感受野 (2L+1)", "expr": "2 * x + 1", "color": "#6366f1" },
      { "label": "1 个 LR-HSI 低分像元跨度 (r)", "expr": "r", "color": "#f59e0b" },
      { "label": "2×2 低分邻域上下文需求 (2r)", "expr": "2 * r", "color": "#ef4444" }
    ]
  },
  "insights": [
    { "when": "2 * L + 1 < r", "text": "感受野严重不足（RF < r）：网络连 1 个 LR-HSI 低分像元覆盖的区域都看全不了！必须加深网络或改用多尺度 U-Net。" },
    { "when": "alpha == 0", "text": "关闭空间边缘损失（α=0）：SpatR 失去显式轮廓梯度监督，退化为普通像素拟合，边缘锐度下降。" },
    { "when": "beta == 0", "text": "关闭光谱边缘损失（β=0）：仅靠 MSE 无法惩罚波段间锯齿抖动，光谱角 SAM 极易恶化。" },
    { "when": "alpha + beta > 2.5", "text": "边缘梯度权重过高（α+β > 2.5）：高频差分项主导梯度，容易放大观测噪声并偏离全局辐射绝对亮度。" }
  ]
}
```

**纯数据驱动 CNN 的三大固有天花板（直通明日 MHF-Net 深度展开）**：
1. **隐式死记硬背退化核，跨退化泛化差**：ResTFNet 与 SSR-Net 都没有把已知物理算子 $(\mathbf{B}, S, R)$ 显式写进前向计算。网络只能靠卷积核权重死记训练集里的 PSF 和 SRF——一旦测试集更换模糊核或下采样协议，精度会大幅跳水。
2. **强依赖成对 HR-HSI 真值**：完全依赖监督训练（Wald 降尺度合成对），面对无真值真实卫星数据时仍受尺度域偏移困扰。
3. **局部感受野与固定通道数**：3×3 卷积缺乏长程空间非局部建模能力（Week 4 Transformer / Week 6 Mamba 的切入点）；且首尾卷积层绑定了固定波段数 $B, b$，换传感器需重新训练。

---

### 1.2 代码实践 / 实验现象

**实验目的**：用约 48 行 PyTorch 代码实现一个极简的 **`MiniSSRNet`（CMMI + SpatR + SpecR）**，在合成退化样本（`Y_lr=(1, 16, 8, 8)`、`X_msi=(1, 4, 32, 32)` $\to$ `Z_gt=(1, 16, 32, 32)`）上做受控消融实验，直接对比 **“仅像素 MSE 损失”** 与 **“SSR 空间/光谱双边缘物理损失”** 在 PSNR、空间梯度误差与光谱梯度误差上的真实差异。

```python
import os, sys, torch
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # Windows Anaconda 避免 OpenMP 双重加载报错
import torch.nn as nn
import torch.nn.functional as F

print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__}")
torch.manual_seed(15)
B, b, H, W, r = 16, 4, 32, 32, 4

# 1. 构造合成真值 Z_gt (1, B, H, W) 及物理退化观测 Y_lr, X_msi
yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
tex = 0.35 + 0.25 * torch.sin(6 * torch.pi * xx) * torch.cos(6 * torch.pi * yy) + 0.20 * ((xx > 0.45) & (yy > 0.45)).float()
wl = torch.linspace(0, 1, B)
Z_gt = (tex[None] * (0.4 + 0.6 * torch.exp(-((wl[:, None, None] - 0.55) / 0.35) ** 2))).unsqueeze(0)
R = torch.stack([torch.exp(-((wl - (k + 0.5) / b) / 0.18) ** 2) for k in range(b)])
R = R / R.sum(dim=1, keepdim=True)
Y_lr = F.avg_pool2d(Z_gt, kernel_size=r, stride=r)            # (1, 16, 8, 8)
X_msi = torch.einsum("cb,bhw->chw", R, Z_gt[0]).unsqueeze(0)  # (1, 4, 32, 32)

# 2. 最小 SSR-Net：CMMI 融合入口 + SpatR 空间重建 + SpecR 光谱精修
class MiniSSRNet(nn.Module):
    def __init__(self, B, b, r):
        super().__init__()
        self.r = r
        self.head = nn.Sequential(nn.Conv2d(B + b, B, 3, padding=1), nn.ReLU(inplace=True))
        self.spat = nn.Sequential(nn.Conv2d(B, B, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(B, B, 3, padding=1))
        self.spec = nn.Sequential(nn.Conv2d(B, B, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(B, B, 3, padding=1))

    def forward(self, lr_hsi, hr_msi):
        up = F.interpolate(lr_hsi, scale_factor=self.r, mode="bilinear", align_corners=False)
        x = self.head(torch.cat([up, hr_msi], dim=1))
        out_spat = x + self.spat(x)
        out_spec = out_spat + self.spec(out_spat)
        return out_spat, out_spec

spatial_grad = lambda t: (t[:, :, :, 1:] - t[:, :, :, :-1], t[:, :, 1:, :] - t[:, :, :-1, :])
spectral_grad = lambda t: t[:, 1:, :, :] - t[:, :-1, :, :]
calc_psnr = lambda ref, est: float(10.0 * torch.log10(1.0 / torch.mean((ref - est) ** 2).clamp_min(1e-12)))

def train_once(use_edge_loss=True, steps=80):
    torch.manual_seed(15)
    model = MiniSSRNet(B, b, r)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        opt.zero_grad()
        out_spat, out_spec = model(Y_lr, X_msi)
        loss = F.mse_loss(out_spec, Z_gt)
        if use_edge_loss:
            dx_p, dy_p = spatial_grad(out_spat); dx_g, dy_g = spatial_grad(Z_gt)
            loss = loss + 0.5 * (F.mse_loss(dx_p, dx_g) + F.mse_loss(dy_p, dy_g)) + 0.5 * F.mse_loss(spectral_grad(out_spec), spectral_grad(Z_gt))
        loss.backward(); opt.step()
    with torch.no_grad():
        _, pred = model(Y_lr, X_msi)
        return calc_psnr(Z_gt, pred), F.l1_loss(spatial_grad(pred)[0], spatial_grad(Z_gt)[0]).item(), F.l1_loss(spectral_grad(pred), spectral_grad(Z_gt)).item()

print("仅像素 MSE 损失   -> PSNR=%.2f dB | 空间梯度MAE=%.5f | 光谱梯度MAE=%.5f" % train_once(False))
print("SSR双边缘物理损失 -> PSNR=%.2f dB | 空间梯度MAE=%.5f | 光谱梯度MAE=%.5f" % train_once(True))
```

**实际运行结果**（本地环境：Python 3.13.9、PyTorch 2.13.0+cu126，CPU，参数量 `12,176`）：

| 对照设定（相同网络结构、相同 80 步 Adam） | `PSNR` (dB) | 空间水平梯度 `MAE` | 光谱相邻波段梯度 `MAE` | 消融结论 |
| :--- | :---: | :---: | :---: | :--- |
| **双线性上采样基线** | 22.00 | — | — | 缺少高分空间细节 |
| **仅像素 MSE 损失（$\mathcal{L}_{\text{fus}}$）** | 31.43 | 0.01407 | 0.01700 | 像素值拟合较快，但空间与光谱斜率残差较大 |
| **SSR 双边缘物理损失（$\mathcal{L}_{\text{fus}}+0.5\mathcal{L}_{\text{spat}}+0.5\mathcal{L}_{\text{spec}}$）** | **33.05**（`+1.62 dB`） | **0.01169**（`-16.9%`） | **0.01090**（`-35.9%`） | 双边缘梯度监督同步压低空间模糊与光谱曲线畸变 |

- **工程避坑记录**：在 Windows Anaconda 环境中直接运行 PyTorch 可能触发 `OMP: Error #15: Initializing libiomp5md.dll`，在脚本顶部或 PowerShell 中设置 `KMP_DUPLICATE_LIB_OK=TRUE` 即可正常执行；PyTorch 卷积默认采用 **`[N, C, H, W]`** 布局，接入 Week 1 的 `(H, W, B)` 统一数据契约时务必做好 `permute(2, 0, 1)` 轴序转换。
- **实验边界**：本脚本是在单张微型合成样本上验证 SSR-Net 架构与双边缘物理损失对梯度保真的直接作用（属于过拟合式机制验证，非跨场景泛化评测）；完整跨场景训练与测试集验证将在 Week 3 Day 4 实操完成。
- 实验指标 / 对比图路径：数值消融结果见上表；本次不生成图像。

---

#### 4. 交互式即时自测与费曼检验

```il-quiz
{
  "title": "Day 15 ResTFNet & SSR-Net 即时自测（点击作答）",
  "items": [
    {
      "q": "相比 L2（MSE）损失，为什么 ResTFNet 采用 L1 像素损失能重建出更锐利的高频空间边缘？",
      "options": [
        "因为 L1 损失在零点处二阶可导，收敛速度比 L2 快 10 倍",
        "因为 L2 对大残差按平方重罚，会强迫网络在边缘不确定处输出模糊的条件均值；而 L1 对应条件中位数，不会过度惩罚锐利跃变",
        "因为 L1 损失自动包含了光谱响应函数 R"
      ],
      "answer": 1,
      "explain": "如 1D 阶跃手算例所示，面对位置不确定的边缘，L2 给模糊均值 [0.5, 0.5] 的惩罚仅为锐利边缘的一半，从而诱导图像发糊；L1 避免了二次方重罚。"
    },
    {
      "q": "SSR-Net 的光谱边缘损失 L_spec 沿波段维做一阶差分（Z_{k+1} - Z_k），为什么它能显著压低 SAM 光谱角？",
      "options": [
        "因为它把所有波段的数值强制归一化为 1",
        "因为相同像素 MSE 下，相邻波段反向锯齿抖动会严重扭转光谱向量方向（SAM 飙升），而 L_spec 直接惩罚波段斜率畸变",
        "因为它能增大 3×3 卷积的空间感受野"
      ],
      "answer": 1,
      "explain": "3 波段手算例表明：同样 0.01 的 MSE，锯齿误差导致 SAM 高达 9.25° 且 L_spec=0.08，而保持斜率一致时 L_spec=0 且 SAM 降至 3.88°。"
    },
    {
      "q": "当测试集更换了与训练集不同的空间模糊核（PSF）或传感器光谱响应（SRF）时，为什么 ResTFNet 和 SSR-Net 往往会大幅掉分？",
      "options": [
        "因为 PyTorch 的 Conv2d 不支持非正方形图像",
        "因为纯 CNN 没有把显式物理退化算子 (B, S, R) 写入前向网络，只能靠卷积权重隐式死记训练集的固定退化分布",
        "因为它们的参数量太少导致欠拟合"
      ],
      "answer": 1,
      "explain": "纯数据驱动 CNN 将退化逆过程完全打包进静态卷积权重，缺乏显式物理数据保真步，因此跨退化核泛化是其固有短板。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **架构动机直觉**：相比直接把上采样 LR-HSI 和 HR-MSI 硬拼在一起扔进单路 CNN，ResTFNet 的“双流编码”和 SSR-Net 的“SpatR $\to$ SpecR 分阶段重建”分别试图解决什么痛点？
2. **物理损失公式**：不看笔记，写出 SSR-Net 的空间边缘损失 $\mathcal{L}_{\text{spat}}$ 与光谱边缘损失 $\mathcal{L}_{\text{spec}}$；解释为什么 $\mathcal{L}_{\text{spec}}$ 沿着波段维做一阶差分就能有效压低 `SAM` 光谱角误差？
3. **泛化边界洞察**：为什么说 ResTFNet 和 SSR-Net 这类纯数据驱动 CNN 在更换测试集 PSF 或传感器 SRF 时容易“翻车”？如果让你把物理退化方程 $Y=Z\mathbf{B}S, X=RZ$ 嵌进网络里，你会怎么改？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：① 单路早拼强行用同一组卷积核混合“高光谱低空间”与“低光谱高空间”两种异构分布，特征易互相打架；**ResTFNet 双流编码**让两路先独立提取模态特征再融合；② **SSR-Net 分阶段重建**把黑盒拆成“SpatR 先靠 $\mathcal{L}_{\text{spat}}$ 修空间轮廓 $\to$ SpecR 再靠 $\mathcal{L}_{\text{spec}}$ 修光谱曲线”，赋予中间层明确物理职责。
2. **第 2 题要点**：$\mathcal{L}_{\text{spat}} = \|\nabla_x \widehat{\mathcal{Z}}_{\text{spat}} - \nabla_x \mathcal{Z}\|_F^2 + \|\nabla_y \widehat{\mathcal{Z}}_{\text{spat}} - \nabla_y \mathcal{Z}\|_F^2$，$\mathcal{L}_{\text{spec}} = \|\nabla_\lambda \widehat{\mathcal{Z}} - \nabla_\lambda \mathcal{Z}\|_F^2$。`SAM` 衡量光谱向量方向夹角，像素 MSE 无法区分“整体微偏（低 SAM）”与“相邻波段反向锯齿（高 SAM）”，而波段一阶差分 $\nabla_\lambda$ 直接锁死光谱曲线斜率形状，从而大幅压低 `SAM`。
3. **第 3 题要点**：纯 CNN 没有把 $(\mathbf{B}, S, R)$ 显式放进前向计算，只能死记训练集退化分布；改法就是明天要学的 **Deep Unfolding（深度展开）**——在网络每一层显式插入物理梯度步 $(Z\mathbf{B}S - Y)S^\top\mathbf{B}^\top + \lambda R^\top(RZ - X)$，让卷积网络只负责学习与退化核解耦的图像先验。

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

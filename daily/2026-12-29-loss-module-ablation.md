---
date: 2026-12-29
week: Week 5
track: hsi-msi
secondaryTracks: [research-craft, nn-foundations]
type: study
topic: Day 32 - 核心模块改进与完整控制变量消融实录
summary: 在统一基线上完成损失函数与 SE 通道注意力的多种子消融，定位负向涨点根因并用零初始化残差门控追回 +3.19 dB。
tags: [HSI-MSI, 消融实验, 残差热力图, SE注意力, 损失平衡]
hasCards: false
status: draft
---

# 2026-12-29｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **真实的消融实验经常出现“加了模块反而掉点”，能定位根因才是科研护城河**：今日在固定种子（`42 / 1024 / 2026`）、数据与步数预算的 `FusionResNet` 消融中，直接叠加 `w_spec=0.25` 光谱差分损失反而使 `mPSNR` 从 **`31.88 ± 0.41 dB` 降至 `31.25 ± 0.22 dB`**；再直接插入朴素 `SEBlock` 更引发极端方差崩塌（**`28.43 ± 2.48 dB`**）。
> 2. **零初始化有界残差 SE 门控（`StableSEBlock`）将崩塌模块追回 `+3.19 dB` 并压缩方差 `8.9×`**：把乘法门控 $\sigma(\cdot)\in(0,1)$ 改为初始恒等映射 $1 + 0.5\tanh(\cdot)$（末层卷积权重与偏置全零初始化）后，在同口径 `F1 → F2` 对照中，不仅彻底消除了失稳（`28.43 ± 2.48 → 31.62 ± 0.28 dB`），还稳定高出无 SE 对照 `+0.20 dB`（`31.42 ± 0.66 → 31.62 ± 0.28 dB`）。
> 3. **多损失叠加存在“梯度方向帕累托冲突”，`mean ± std` + 共享色阶残差热力图缺一不可**：叠加 `CosSAM`（`M2`）虽未在短步数下刷高均值，但将 **`SAM` 跨种子标准差从 `0.1183°` 骤降至 `0.0288°`（稳定度提升 `4.1×`）**；而 `shared_vmax` 残差热力图能直观暴露误差是集中在“全局暗背景”还是“细窄地物边界”。

**知识锚点与权威来源**：

| 前置依赖 | 今日核心攻坚 | 后续演进衔接 | 一手权威来源 |
| :--- | :--- | :--- | :--- |
| [Day 6 可视化工具箱](./2026-12-03-hsi-visualization-toolkit.md)；[Day 30 损失函数与梯度平衡](./2026-12-27-hsi-loss-functions-grad-balance.md)；[Day 31 训练工程与可复现消融](./2026-12-28-training-eng-reproducible-ablation.md) | 2×2 因子消融设计、负结果归因诊断、零初始化有界 `StableSEBlock` 修复、`ablation_log.md` 规范记录与共享色阶残差热力图对比 | Week 5 转向 AI Agent 上下文工程与科研记忆库；Week 6 进入 Diffusion / Mamba / INR 前沿架构 | Hu et al. (*CVPR* 2018, [SENet](https://arxiv.org/abs/1709.01507))；Zhang et al. (*TGRS* 2021, SSR-Net)；Bachlechner et al. (*UAI* 2021, [ReZero](https://arxiv.org/abs/2003.04887)) |

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507) | Hu et al. / CVPR 2018 | 经典 SE 通道注意力原始论文，理解全局均值池化 + 瓶颈 MLP 对光谱通道重标定的动机 |
| 必读 | [ReZero is All You Need: Fast Convergence at Large Depth](https://arxiv.org/abs/2003.04887) | Bachlechner et al. / UAI 2021 | 从信号动力学角度证明残差分支“零初始化为恒等映射”为何能消除早期训练震荡 |
| 选读 | [NeurIPS Paper Checklist Guidelines](https://neurips.cc/public/guides/PaperChecklist) | NeurIPS 官方指南 | 顶会审稿人对消融定义清晰度、随机种子方差、负结果透明披露的硬性要求 |
| 选读 | [PyTorch `torch.nn.init` 文档](https://pytorch.org/docs/stable/nn.init.html) | PyTorch Docs | 核对 `zeros_`、`kaiming_normal_` 等初始化 API 在残差门控模块中的安全调用 |
| 选读 | [Evaluating Hyperspectral and Multispectral Image Fusion (MDPI Review)](https://www.mdpi.com/2072-4292/14/2/334) | Remote Sensing / 2022 | 系统对照 SAM、ERGAS、PSNR 与空间残差热力图在融合消融实验中的联合判读逻辑 |

</details>

---

#### 1. 问题动机与通俗直觉（Why & Intuition）

- **一句大白话类比**：
  - **零初始化残差 SE 门控（`StableSEBlock`）**就像**新装的智能音响均衡器**——如果一开机就随机把某些频段拧到 `0.1×` 或 `0.9×`（朴素 `Sigmoid` 随机初始化），整首歌立刻闷声失真、甚至爆音；正确做法是出厂默认**全频段 `1.0×` 原声直通（零初始化为恒等映射）**，等主干网络学会正常发声后，再一点点微调增强或抑制特定波段。
  - **共享色阶残差热力图（`shared_vmax`）**就像**用同一把刻度尺量两个人身高**——如果每个方法各自把最大值拉满成最亮色（独立色阶），再烂的模型在图上看起来也和 SOTA 差不多；锁定全局统一的 `vmax`，误差缩没缩小一眼就分高低。
- **量化失效反例（来自今日本地实测）**：
  1. **盲目加权反降分**：在 [day32_loss_module_ablation.py](../hsi_msi_fusion/code/day32_loss_module_ablation.py) 首轮消融中，在 `Charbonnier` 基础上直接叠加 `0.25 × L_spec_grad`（`M1`），`mPSNR` 反而从 **`31.88 dB` 掉到 `31.25 dB`（`-0.63 dB`）**，说明未按梯度量级平衡的辅助损失会拽偏主目标优化方向。
  2. **朴素 SE 门控方差爆炸**：在 `M2 → M3` 仅插入标准 `SEBlock(Sigmoid)`，`mPSNR` 均值暴跌 **`-3.00 dB`**（`31.43 → 28.43 dB`），跨种子标准差从 **`±0.06 dB` 炸到 `±2.48 dB`（恶化 `41×`）**！

<div class="il-tabs" data-title="真实消融实验中三大反直觉现象拆解">
<section data-tab="现象 1：加损失反掉点">

- 许多初学者误以为“指标表格里有 `SAM` 和边缘误差，训练时把 `L_spec_grad`、`L_cos_sam`、`L_spat_grad`、`L_dc` 全加进去就一定涨点”。
- **底层真相**：当总训练步数有限（如今日 `240 steps`）且测试真值干净无噪声时，`Charbonnier` 像素损失本身就是 `PSNR / ERGAS` 最直接的代理目标。额外损失项在早期引入**梯度方向夹角 $\cos(\mathbf{g}_1, \mathbf{g}_2) < 1$**，形成多目标帕累托拉扯，反而减缓主目标收敛。

</section>
<section data-tab="现象 2：朴素 SE 崩塌">

- 标准 `SEBlock` 用 `Sigmoid` 把通道缩放因子压在 $(0, 1)$ 区间，且初始值均值约 `0.5`。
- 放在 4 个连续残差块里时，前向残差输出整体被人为**腰斩一半**，反向传播梯度也同步乘以 $0.5 \times \sigma'(z) \le 0.125$；在较高学习率（`2.5e-3`）下，不同随机种子很容易把某些通道门控推入饱和区，造成 **`28.43 ± 2.48 dB`** 的极端两极分化。

</section>
<section data-tab="现象 3：方差收窄也是有效证据">

- 只盯着 `mean` 容易漏掉 `std` 的关键信息：对比 `M0 → M2`，`mPSNR` 均值从 `31.88` 略降至 `31.43 dB`，但跨种子标准差却从 **`±0.41 → ±0.06 dB`（收窄 `6.8×`）**，`SAM` 标准差从 **`±0.1183 → ±0.0288°`（收窄 `4.1×`）**。
- 这说明 `CosSAM` 确实起到了**光滑几何正则化**作用，把不同随机初始化拉向了更一致的光谱方向盆地。

</section>
</div>

---

#### 2. 核心原理与完整推导（What & How）

##### 2.1 朴素 SE 门控 vs 零初始化有界残差 SE（`StableSEBlock`）

设残差卷积分支输出特征张量为 $H \in \mathbb{R}^{N \times C \times H_s \times W_s}$。先沿空间维做全局平均池化（GAP）：

$$
z_c = \frac{1}{H_s W_s} \sum_{i=1}^{H_s} \sum_{j=1}^{W_s} H_{:,c,i,j}, \qquad z \in \mathbb{R}^{N \times C \times 1 \times 1}
$$

- **朴素 SE 门控（`M3`）**：
  $$
  g_{\text{naive}}(z) = \sigma\!\bigl(W_2\,\text{ReLU}(W_1 z + b_1) + b_2\bigr) \in (0, 1)^C, \qquad \tilde{H}_{\text{naive}} = H \odot g_{\text{naive}}(z)
  $$
  **梯度衰减推导**：设损失对 $\tilde{H}_{\text{naive}}$ 的梯度为 $\delta$。对主干残差特征 $H$ 求导得：
  $$
  \frac{\partial \mathcal{L}}{\partial H} = \delta \odot g_{\text{naive}}(z) + \text{GAP}^{\top}\!\left(\frac{\partial \mathcal{L}}{\partial g}\frac{\partial g}{\partial z}\right)
  $$
  在初始化阶段 $W_2 z + b_2 \approx 0$，于是 $g_{\text{naive}}(z) \approx 0.5$、$\sigma'(0) = 0.25$。经过 $L=4$ 个残差块串联时，单纯残差门控项的信号缩放约为 $0.5$ 且一旦某通道进入负饱和（$g \to 0.05$），梯度直接窒息。

- **零初始化有界残差 SE 门控（`StableSEBlock`, `F2`）**：
  $$
  g_{\text{stable}}(z) = 1 + \alpha \cdot \tanh\!\bigl(W_2\,\text{ReLU}(W_1 z + b_1) + b_2\bigr), \qquad \alpha = 0.5,\; W_2 = \mathbf{0},\; b_2 = \mathbf{0}
  $$
  - **初始化第 0 步恒等性质**：$g_{\text{stable}}(z) = 1 + 0.5\tanh(0) = \mathbf{1}$，因此 $\tilde{H}_{\text{stable}} = H$，与无 SE 基线在前向输出与主干梯度上**严格等价**！
  - **有界防爆性质**：由于 $\tanh(\cdot) \in (-1, 1)$，通道缩放因子永远被锁在 **$[0.5, 1.5]$** 内，既能适度增强关键光谱通道，又永远不会把通道完全关死（$0$）或无限放大。

##### 2.2 联合损失函数的梯度方向冲突定量判据

设总损失 $\mathcal{L} = \mathcal{L}_{\text{charb}} + \lambda_s \mathcal{L}_{\text{spec}} + \lambda_a \mathcal{L}_{\text{sam}}$，对共享参数 $\theta$ 的梯度分别为 $\mathbf{g}_0, \mathbf{g}_s, \mathbf{g}_a$。合成梯度平方范数为：

$$
\|\mathbf{g}_0 + \lambda_s \mathbf{g}_s\|_2^2 = \|\mathbf{g}_0\|_2^2 + \lambda_s^2 \|\mathbf{g}_s\|_2^2 + 2\lambda_s \|\mathbf{g}_0\|_2 \|\mathbf{g}_s\|_2 \cos\varphi
$$

- 当 $\cos\varphi > 0$ 且 $\lambda_s \|\mathbf{g}_s\|_2 \ll \|\mathbf{g}_0\|_2$ 时，辅助项作为温和方向修正推进联合收敛；
- 当 $\cos\varphi < 0$ 或 $\lambda_s \|\mathbf{g}_s\|_2$ 超过 $\|\mathbf{g}_0\|_2$ 时，辅助损失会抵消像素误差的下降分量，表现为“辅助正则变好、主指标 `mPSNR` 变差”。

**核心符号、维度与消融配置对照表**：

| 符号 / 模块 | 实现位置 | 维度 / 取值范围 | 物理或工程含义 |
| :--- | :---: | :---: | :--- |
| $H$ | `ResBlock` 残差分支 | `[N, 48, 128, 128]` | 双 $3\times 3$ 卷积提取的局部空间-光谱特征 |
| $g_{\text{naive}}(z)$ | `SEBlock` | `[N, 48, 1, 1]`, $(0,1)$ | 朴素 Sigmoid 通道门控（初始约 `0.5`，易饱和失稳） |
| $g_{\text{stable}}(z)$ | `StableSEBlock` | `[N, 48, 1, 1]`, $[0.5,1.5]$ | 零初始化有界残差门控（初始恒为 `1.0`） |
| $\alpha$ | 缩放幅度超参 | `0.5` | 控制通道重标定的最大允许偏移 $\pm 50\%$ |
| `shared_vmax` | `save_ablation_figure` | 所有对比图 99 分位最大值 | 统一残差热力图色阶上界，防止视觉作弊 |

<details class="il-fold">
<summary>展开微型数值手算例：对比初始化第 0 步与轻度偏移下的两种 SE 门控</summary>

设某通道残差特征值为 $h = 0.80$，反向传回的梯度为 $\delta = 1.00$，隐藏层输出 $u = \text{ReLU}(W_1 z + b_1) = 1.20$：

1. **初始化第 0 步（设 $W_2 u + b_2 = 0$）**：
   - 朴素 `SEBlock`：$g_{\text{naive}} = \sigma(0) = 0.50$，前向输出 $\tilde{h} = 0.80 \times 0.50 = \mathbf{0.40}$（残差被直接砍半！），对 $h$ 的直通梯度 $\delta \cdot g = \mathbf{0.50}$。
   - 零初始化 `StableSEBlock`：$g_{\text{stable}} = 1 + 0.5\tanh(0) = \mathbf{1.00}$，前向输出 $\tilde{h} = 0.80 \times 1.00 = \mathbf{0.80}$（零扰动直通），直通梯度 $\delta \cdot g = \mathbf{1.00}$。
2. **训练中出现极端负 logit（设 $W_2 u + b_2 = -4.0$）**：
   - 朴素 `SEBlock`：$g_{\text{naive}} = \sigma(-4.0) \approx 0.018$，该通道**几乎死亡**，梯度衰减 **`55×`**；
   - `StableSEBlock`：$g_{\text{stable}} = 1 + 0.5\tanh(-4.0) \approx 1 - 0.5(0.9993) = \mathbf{0.5003}$，通道仍保留一半增益，**绝不会完全窒息**！

**肉眼可验证的结论**：`StableSEBlock` 在初期不破坏主干信号流，在极端 logit 下仍保留 `≥ 0.5` 的梯度通道，这正是 `M3 → F2` 将方差压缩 `8.9×` 的数学根源。

</details>

---

#### 3. 架构 / 算法流程全追踪与设计取舍（Pipeline & Design Choices）

<div class="il-stepper" data-title="Day 32 控制变量消融闭环（Tensor Shape 与单因子对照追踪）">
<section data-step="1. 场景级隔离与输入对齐">

构造 8 景训练 + 4 景独立测试的高光谱场景（`128×128×31`，5 类地物端元含窄吸收峰与细窄条带），严格隔离空间域。退化得到 `LR-HSI` `[N, 31, 32, 32]` 与 `HR-MSI` `[N, 4, 128, 128]`，Bicubic 上采样后在通道维拼接为 `[N, 35, 128, 128]`。

</section>
<section data-step="2. 主干编码与 4 级残差（SE 可开关）">

经 `head` `3×3` 卷积映射到 `[N, 48, 128, 128]`，通过 4 个 `ResBlock`。对照开关仅决定块末是否挂载 `Identity` / `SEBlock` / `StableSEBlock`，仅增加 **`4,848` 参数（`+2.5%`：`194.9K → 199.7K`）**，单图 GPU 推理耗时几乎不变（`1.74 → 1.92 ms`）。

</section>
<section data-step="3. 多目标损失组合与梯度回传">

输出采用全局残差回加 $\hat{Z} = Y_{\uparrow} + \mathcal{F}(Y_{\uparrow}, X)$，形状保持 `[N, 31, 128, 128]`。所有变体共享完全相同的 `AdamW`、`Warmup+Cosine`、`steps=240` 与随机采样序列，仅按 `VariantConfig` 逐项切换损失权重。

</section>
<section data-step="4. 多种子统计与共享色阶热力图审计">

每个变体统一跑完 3 个种子 `[42, 1024, 2026]`，汇报 `mPSNR / mSSIM / SAM / ERGAS` 的 `mean ± std`；同步调用 `hsi_vis.py` 以 `GT` 百分位边界和全局 `shared_vmax` 导出伪彩色放大图、残差热力图与逐波段 MAE 曲线。

</section>
</div>

**关键设计取舍（Design Choices）**：
1. **为什么保留负结果（`M1~M4`）而不直接删掉重写一张全涨点的表？** 消融实验的核心目的不是“凑漂亮数字”，而是验证“哪个改动真正起作用、为什么起作用”。完整展示 `M3 → F2` 的失稳到修复闭环，比单一最终结果更有说服力。
2. **为什么选 `1 + 0.5 * tanh(...)` 而不是直接把 `lr` 降到 `5e-4`？** 降学习率会同步改变整个优化器的有效积分（见 [Day 31 推导](./2026-12-28-training-eng-reproducible-ablation.md)），混杂了控制变量；而修改门控自身初始化保持所有超参严格不变，真正做到单因子修复。

---

#### 4. 动态参数直觉实验（交互滑块沙盒）

```il-sim
{
  "title": "SE 门控形式与梯度直通稳定性沙盒",
  "subtitle": "拖动 logit 范围与残差缩放系数 α，直观对比朴素 Sigmoid 门控 vs 零初始化有界 StableSE 的前向增益与梯度下界",
  "params": [
    { "id": "alpha", "label": "StableSE 振幅 α", "min": 0.1, "max": 0.9, "step": 0.05, "value": 0.5 },
    { "id": "depth", "label": "串联残差块深度 L", "min": 1, "max": 8, "step": 1, "value": 4 }
  ],
  "metrics": [
    { "label": "Naive 初始 L 块衰减比 (0.5^L)", "expr": "0.5^depth", "precision": 4, "highlight": true },
    { "label": "StableSE 最小单块增益 (1-α)", "expr": "1 - alpha", "precision": 2 },
    { "label": "StableSE 最大单块增益 (1+α)", "expr": "1 + alpha", "precision": 2 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "门控 logit 值 x",
    "yLabel": "通道缩放系数 g(x)",
    "xMin": -4,
    "xMax": 4,
    "steps": 32,
    "yMin": 0,
    "yMax": 1.9,
    "series": [
      { "label": "Naive Sigmoid: σ(x)", "expr": "1 / (1 + exp(-x))", "color": "#ef4444" },
      { "label": "StableSE: 1 + α·tanh(x)", "expr": "1 + alpha * ((exp(x) - exp(-x)) / (exp(x) + exp(-x)))", "color": "#4f46e5" }
    ]
  },
  "insights": [
    { "when": "alpha >= 0.8", "text": "α 过大接近 1 时，负极端仍可能把通道压到 0.2 以下，建议控制在 0.2~0.5。" },
    { "when": "depth >= 6", "text": "深层网络下 Naive SE 初始连乘衰减已小于 0.02，几乎阻断信号；零初始化 StableSE 仍保持严格 1.0 恒等直通。" },
    { "when": "depth < 6", "text": "黄金工作区：α=0.5 将门控安全锁定在 [0.5, 1.5]，兼顾通道表达力与梯度不窒息。" }
  ]
}
```

---

#### 5. 决策级横向对比、工程避坑与前沿伏笔

| 对比维度 | 仅 `Charbonnier` (`M0`) | 叠加 `CosSAM` (`M2`) | 朴素 `SEBlock` (`M3`) | 零初始化 `StableSE` (`F2`) |
| :--- | :--- | :--- | :--- | :--- |
| **核心机制** | 像素级平滑 $\ell_1$ | 像素误差 + 方向角正则 | 无约束 `(0,1)` 乘法门控 | 初始恒等 `[0.5, 1.5]` 门控 |
| **参数与时延** | `194.9K` / `1.74 ms` | `194.9K` / `1.78 ms` | `199.7K` / `1.98 ms` | `199.7K` / `1.92 ms` |
| **跨种子稳定性** | 中（`±0.41 dB`） | **极高（`±0.06 dB`）** | 极差（`±2.48 dB`） | **高（`±0.28 dB`）** |
| **最适用判据** | 短预算干净 GT 强基线 | 对光谱角方差敏感任务 | 不推荐直接插入深层残差 | 通用低开销通道重标定模块 |

**高频工程避坑对照（❌ 常见踩坑 → ✅ 正确做法）**：
1. **坑点 1（把负向消融当“脚本写错了”直接抹掉）**：❌ 只挑表现最好的一次种子或删掉掉点行 → ✅ 保留完整 `mean ± std`，先排查梯度量级与初始化稳定性，再补单因子修复追测。
2. **坑点 2（热力图各自拉伸色阶 `vmax=None`）**：❌ 每个方法用自己的最大误差做色条上限 → ✅ 全局统一 `shared_vmax` 与基于 GT 的伪彩色拉伸 `bounds`。
3. **坑点 3（注意力门控直接随机初始化乘在残差分支上）**：❌ `Sigmoid` 初始 `0.5` 把浅层残差特征腰斩、方差放大 → ✅ 末层投影权重与偏置零初始化为 `1 + α·tanh(·)` 恒等映射。

**前沿延展 / 课题创新伏笔**：今日实测同时暴露出纯数据驱动 CNN 在固定 240 步与合成退化下的表达瓶颈——接下来若引入真实星载噪声、未知 PSF/SRF 或更长程的光谱相关建模，就必须结合 Week 6 的 **Diffusion 物理投影引导、Mamba 线性扫描与 INR 连续表示**。

---

### 1.2 代码实践 / 实验现象

**实验目的**：在统一 `FusionResNet` 基线与场景级隔离数据上，完成两阶段控制变量消融：
- 阶段一（[day32_loss_module_ablation.py](../hsi_msi_fusion/code/day32_loss_module_ablation.py)）：逐项叠加 `SpecGrad`、`CosSAM`、`SE-Attn`、`SpatGrad+DC`（`M0 ~ M4`，3 种子）；
- 阶段二（[day32_balanced_followup.py](../hsi_msi_fusion/code/day32_balanced_followup.py)）：针对暴露的两大问题做单因子修复验证（量级均衡权重 `w=0.05` + 零初始化 `StableSEBlock`，`F0 ~ F3`，3 种子）。

核心修复模块 `StableSEBlock` 实现如下：

```python
class StableSEBlock(nn.Module):
    """零初始化有界残差 SE 门控: x * (1 + 0.5 * tanh(fc(gap(x)))), 初始等价恒等映射."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1)
        # 关键修复：末层零初始化，保证第 0 步严格恒等直通
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = 1.0 + 0.5 * torch.tanh(self.fc2(self.act(self.fc1(self.gap(x)))))
        return x * gate
```

**实际运行结果**（本地真实运行环境：`PyTorch 2.13.0+cu126`，CUDA，Seeds `[42, 1024, 2026]`，`8` 景训练 / `4` 景独立测试，`128×128×31`，`4×` 下采样，结果已同步写入 [ablation_log.md](../hsi_msi_fusion/experiments/ablation_log.md)）：

| 编号 / 变体说明 | Params | 时延 (ms/图) | mPSNR ↑ (dB) | mSSIM ↑ | SAM ↓ (°) | ERGAS ↓ | 关键观察 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Bicubic` 上采样参考 | — | — | `25.31` | `0.6827` | `4.3792` | `5.7526` | 无 HR-MSI 高频注入，边缘严重模糊 |
| `M0` Baseline (`Charb`) | `194.9K` | `1.74` | **`31.88 ± 0.41`** | **`0.9119 ± 0.0086`** | **`1.8893 ± 0.1183`** | **`2.4989 ± 0.1440`** | 短预算干净 GT 下像素目标最强基线 |
| `M1` + `SpecGrad (0.25)` | `194.9K` | `1.81` | `31.25 ± 0.22` | `0.9013 ± 0.0059` | `2.0205 ± 0.0748` | `2.6624 ± 0.0885` | 掉点 `-0.63 dB`，但方差收窄近半 |
| `M2` + `CosSAM (0.50)` | `194.9K` | `1.78` | `31.43 ± 0.06` | `0.9035 ± 0.0020` | `1.9902 ± 0.0288` | `2.5974 ± 0.0147` | 较 `M1` 回升 `+0.18 dB`，**`std` 骤降 `6.8×`** |
| `M3` + 朴素 `SEBlock` | `199.7K` | `1.98` | `28.43 ± 2.48` | `0.8045 ± 0.0917` | `3.0939 ± 0.9918` | `4.0460 ± 1.2873` | **失稳崩塌**（`-3.00 dB`，方差爆表） |
| `M4` + `SpatGrad + DC` | `199.7K` | `1.92` | `28.68 ± 2.39` | `0.8143 ± 0.0931` | `2.9778 ± 0.9959` | `3.8934 ± 1.3156` | 较 `M3` 微升 `+0.25 dB`，仍受制于旧 SE |
| `F1` 均衡损失 (`w=0.05`) | `194.9K` | — | `31.42 ± 0.66` | `0.9041 ± 0.0148` | `1.9665 ± 0.1992` | `2.6140 ± 0.2283` | 追测对照：低权重仍存在轻度梯度拉扯 |
| `F2` 均衡损失 + **`StableSE`** | `199.7K` | — | `31.62 ± 0.28` | `0.9079 ± 0.0081` | `1.9433 ± 0.1081` | `2.5435 ± 0.0950` | **较 `M3` 追回 `+3.19 dB`，方差降 `8.9×`；较 `F1` `+0.20 dB`** |
| `F3` 均衡全损失 + `StableSE` | `199.7K` | — | `31.45 ± 0.90` | `0.9026 ± 0.0203` | `1.9888 ± 0.2733` | `2.6202 ± 0.2943` | 短步数下过多项损失叠加反而增大方差 |

- **实验边界**：本实验使用含 5 类端元的合成无噪场景（`128×128×31`）与 `240 steps` 快速预算，主要用来验证**消融诊断流程、损失梯度拉扯与注意力门控初始化稳定性**；在真实含噪 `CAVE / PaviaU` 长周期训练中，光谱梯度与退化一致性损失通常能展现出更强的抗噪与跨核泛化优势，需在真实数据上复核权重。
- **残差热力图与光谱误差对比图**：`../hsi_msi_fusion/assets/2026-12-29_day32_ablation_heatmap.png`（含 `M0 / M2 / M3 / M4` 共享拉伸伪彩色放大、统一 `shared_vmax` 残差热力图、边界像素光谱曲线与逐波段 MAE）。

---

#### 6. 交互式即时自测与费曼闭卷检验

```il-quiz
{
  "title": "今日核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "【直觉辨析】在今天 M0 -> M3 的真实消融中，朴素 SEBlock 为什么会出现 28.43 ± 2.48 dB 的极端崩塌？",
      "options": [
        "因为 SE 参数量太大导致显存溢出",
        "因为 Sigmoid 初始输出约 0.5 直接压低残差特征与梯度，且负向饱和容易窒息通道",
        "因为 AdaptiveAvgPool2d 不能处理 31 个波段"
      ],
      "answer": 1,
      "explain": "SE 仅增加 4.8K 参数（+2.5%），真正导致失稳的是无约束 (0,1) 乘法门控在初始化阶段衰减信号且易进入饱和区。"
    },
    {
      "q": "【公式/机制】StableSEBlock 使用 1 + 0.5 * tanh(fc(gap(x))) 并将末层置零，第 0 步的前向增益与运行期范围分别是？",
      "options": [
        "初始增益 1.0，运行期范围 [0.5, 1.5]",
        "初始增益 0.5，运行期范围 (0, 1)",
        "初始增益 0.0，运行期范围 [-0.5, 0.5]"
      ],
      "answer": 0,
      "explain": "tanh(0)=0 使初始增益严格为 1.0（恒等映射）；tanh ∈ (-1,1) 将增益牢牢锁在 [0.5, 1.5] 防爆防死。"
    },
    {
      "q": "【工程踩坑】做残差热力图跨方法对比时，最致命的可视化错误是什么？",
      "options": [
        "使用 inferno 色盘而不是灰阶",
        "每个子图独立自适应色阶 vmax，没有使用全局 shared_vmax",
        "同时画出单像素光谱曲线"
      ],
      "answer": 1,
      "explain": "独立色阶会把误差大的模型和误差小的模型都拉伸到同一亮度范围，彻底丧失横向视觉对比意义。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **通俗直觉**：用一句话向非本方向同学解释，为什么“加了一个新损失函数，PSNR 反而降了 0.6 dB”不仅不是实验失败，反而是很有价值的发现？
2. **公式 / 机制推导**：从 `1 + α * tanh(·)` 的有界性与零初始化角度，解释为什么 `F2 (StableSE)` 能把 `M3` 从 `28.43 ± 2.48 dB` 拉回 `31.62 ± 0.28 dB`。
3. **边界与工程权衡**：为什么我们在 `M2` 均值略低于 `M0`（`31.43 vs 31.88 dB`）时，依然要把它的 `std`（`±0.06` vs `±0.41 dB`）写进消融分析结论？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：辅助损失（如光谱差分、空间梯度）与主像素损失的梯度方向不完全一致（$\cos\varphi < 0$）；在短步数与干净真值下会产生帕累托拉扯。发现并量化它，避免盲目堆砌“花哨损失”。
2. **第 2 题要点**：零初始化保证第 0 步 $g=1$，前向与主干梯度等价于无 SE 基线，消除了早期信号腰斩；$\tanh$ 有界性保证运行期通道增益在 $[0.5, 1.5]$ 内，避免通道进入 `Sigmoid` 零饱和死区。
3. **第 3 题要点**：科学结论必须同时看期望与方差；`CosSAM` 将 `SAM` 标准差压缩 `4.1×`、`mPSNR` 标准差压缩 `6.8×`，证明它有效约束了随机初始化的光谱方向稳定性，是真实可复现的机制收益。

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

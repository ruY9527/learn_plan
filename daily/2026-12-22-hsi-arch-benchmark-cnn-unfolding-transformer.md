---
date: 2026-12-22
week: Week 4
track: hsi-msi
secondaryTracks: [dl-math, nn-foundations]
type: study
topic: Day 25 - 架构横评与显存/FLOPs 实测：CNN vs Deep Unfolding vs Transformer
summary: 在 RTX 3060 同口径实测 CNN、HQS 深度展开与 MST++ 光谱 Transformer 的峰值显存、延迟与跨核泛化力。
tags: [HSI-MSI, Benchmark, CNN, Deep Unfolding, Transformer]
hasCards: false
status: draft
---

# 2026-12-22｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **空间注意力 vs 光谱注意力在 RTX 3060 上实测显存相差 151.8 倍**：同样是 `Batch=1, dim=48, heads=4` 的单层前向推理，当分辨率升至 `128×128` 时，全局空间自注意力峰值显存狂飙至 **`8,215.99 MB`（8.2 GB）**，而 `MST++` 光谱自注意力仅占 **`54.12 MB`**；到 `256×256` 时空间注意力直接突破 `128 GB` 必爆 OOM。
> 2. **显存与延迟的“隐形分水岭”在于是否停留在原始 $B$ 波段空间**：在 `256×256` 下，波段数从 `B=31` 增至 `B=128` 时，在原始波段空间做闭式求逆的 `HQS-4` 显存从 `102.44 MB` 跃升至 **`297.56 MB`**（+190%），而首层即投影至固定隐空间 `dim=48` 的 `MST++` 显存仅微增 `14%`（`185.45 → 211.79 MB`）；但 `MST++` 因 `LayerNorm / normalize / transpose` 访存开销，延迟（`35.17 ms`）是同宽 CNN（`7.32 ms`）的 **4.8 倍**。
> 3. **物理算子接口是跨退化核零重训泛化的护城河**：在跨退化核微实验中（训练 $\sigma=1.0, R_1$，测试 OOD $\sigma=2.2, R_2$），仅用 80 步训练，`HQS-4` 深度展开同域精度最高（`32.79 dB / 1.84°`）；面对传感器 $R_2$ 偏移，**无需重训直接替换传入 $R_2$** 即可将 PSNR 从 `31.69 dB` 瞬间拉回 **`32.86 dB`**，而无物理核接口的黑盒 CNN / Transformer 只能硬扛失配。

**知识锚点与权威来源**：

| 前置依赖 | 今日核心攻坚 | 后续演进衔接 | 一手权威来源 |
| :--- | :--- | :--- | :--- |
| [Day 15 CNN 双流](./2026-12-12-restfnet-ssrnet-cnn.md)；[Day 17 HQS 展开](./2026-12-14-deep-unfolding-hqs-mogdcn.md)；[Day 22–24 Transformer 与双域](./2026-12-21-fft-dwt-dual-domain-fusion.md) | 三大融合骨架（CNN / Deep Unfolding / Transformer）在多分辨率与多波段下的 GPU 显存、推理延迟、参数量与跨核泛化力实测横评 | Day 26–27 AI Agent 三大认知范式与 Reflection；Week 5 顶会开源仓库复现与受控消融实验 | Dian et al. (*Inf. Fusion* 2021) *Recent Advances and New Guidelines on HSI-MSI Fusion*；Cai et al. (*CVPRW* 2022) *MST++*；Dong et al. (*IEEE TNNLS* 2021) *MoG-DCN*；PyTorch CUDA Memory Profiler 文档 |

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Hyperspectral-Image-Super-Resolution-Benchmark](https://github.com/junjun-jiang/Hyperspectral-Image-Super-Resolution-Benchmark) | Junjun Jiang / GitHub | 横向对照 CNN、深度展开与 Transformer 的公开基准汇总 |
| 必读 | [SSR-NET 官方仓库（CNN 基线）](https://github.com/hw2hwei/SSRNET) | Zhang et al. / GitHub | 核对轻量纯 CNN 架构的参数量与推理效率 |
| 选读 | [MHF-Net 官方仓库（展开基线）](https://github.com/XieQi2015/MHF-net) | Xie et al. / GitHub | 核对模型驱动展开网络的跨核泛化与可解释性 |
| 选读 | [MST++ 官方仓库（Transformer 基线）](https://github.com/caiyuanhao1998/MST-plus-plus) | Cai et al. / GitHub | 核对光谱 Transformer 的 FLOPs、显存与精度权衡 |
| 选读 | [Restormer 官方仓库](https://github.com/swz30/Restormer) | Zamir et al. / GitHub | 对比通用通道注意力在高分辨率大图上的显存表现 |

</details>

---

#### 1. 问题动机与通俗直觉（Why & Intuition）

- **一句大白话类比**：选高光谱融合架构就像给科考队选交通工具：
  - **纯 CNN（`SSR-Net`）**是**轻便高速越野车**——跑得最快（`7.32 ms`）、油耗最低（`77.9 MB` 显存），在熟悉路面（同传感器同退化核）非常省心，但换到没见过的传感器地形（跨核失配）就容易迷路；
  - **深度展开（`HQS-4`）**是**自带物理导航仪的工程车**——每跑一段就拿真实物理公式（$R^\top R + \mu I$）校准一次坐标，样本少、收敛快，换传感器只要把新地图 $R_2$ 塞进导航仪就能零重训恢复高精度；但在 $B=128$ 超多波段上全程携带原始 $B$ 维状态，显存账单会显著变重；
  - **光谱 Transformer（`MST++`）**是**高维望远镜**——把 $B$ 维先压缩到固定隐空间 `dim=48`，参数最少、高波段显存最稳，但因为频繁转置/归一化导致 GPU 访存延迟偏高，且缺乏物理先验引导，小样本/短步数下收敛慢，需要大数据集与充分训练才能兑现长程建模天花板。
- **量化失效反例（只看 Params 和 FLOPs 选模型的两大错觉）**：
  1. **参数量最少 ≠ 跑得最快**：在 RTX 3060 `B=31, 256×256` 实测中，`MST++` 参数量仅 **`87.1 K`**（不到 `CNN 194.4 K` 的一半！），但实际推理延迟 **`35.17 ms`** 却是 `CNN 7.32 ms` 的 **4.8 倍**、峰值显存 **`185.45 MB`** 是 `CNN 77.93 MB` 的 **2.4 倍**——因为 **GPU 上决定真实速度和显存的往往不是参数量，而是激活张量读写带宽（Memory-Bound）**！
  2. **把全局空间注意力直接搬进 `128×128` 遥感图**：同样 `dim=48, heads=4`，单层前向（连反向传播梯度都没算！）峰值显存就高达 **`8,215.99 MB`**，对比光谱注意力 `54.12 MB` 暴涨 **151.8 倍**，直接把 12 GB RTX 3060 逼到崩溃边缘。

<div class="il-tabs" data-title="架构选型三大底层账本拆解（显存 / 延迟 / 泛化）">
<section data-tab="账本 1：GPU 显存到底花在哪？">

- **权重显存微不足道**：一个 `200 K` 参数的 FP32 模型权重仅占 $200\times 10^3 \times 4\text{ B} \approx \mathbf{0.8\text{ MB}}$，在整张 `100~300 MB` 显存账单里占比不足 1%！
- **激活值与中间张量才是真凶**：
  - **CNN**：只需暂存当前卷积层的 `[1, C, H, W]`，且 cuDNN 融合算子极省显存；
  - **HQS 深度展开**：由于数据步在原始 $B$ 波段空间做 `rtx`、`z_corr`、`z_data`（以及 FP32 强制转换），显存与 $B \cdot H W$ 强正相关，当 $B$ 从 `31` 暴涨到 `128` 时显存几乎翻 3 倍；
  - **Global Spatial MSA**：注意力矩阵 `[1, h, HW, HW]` 随边长四次方 $H^4$ 膨胀，`128×128` 单层即占 `8.2 GB`。

</section>
<section data-tab="账本 2：为什么 Params 减半延迟却翻 4.8 倍？">

- **Compute-Bound vs Memory-Bound（Roofline 模型直觉）**：现代 GPU（如 RTX 3060）的浮点算力极高（~12.7 TFLOPS FP32），但显存带宽相对有限（360 GB/s）。
- **算子碎片化惩罚**：标准 `Conv3×3` 计算访存比（Arithmetic Intensity）极高，cuDNN 能吃满 Tensor/CUDA Core；而 `SpectralMSABlock` 每层包含 `LayerNorm`、`flatten/transpose`、`F.normalize`、`DWConv`、`softmax` 等大量**低算术强度逐元素/访存密集算子**，频繁触发显存来回搬运与 Kernel Launch，导致“参数少、FLOPs 不高，但实际墙钟延迟（Wall-clock Latency）明显偏慢”。

</section>
<section data-tab="账本 3：跨退化核泛化力的本质分水岭">

- **隐式拟合 vs 显式物理约束**：纯数据驱动 CNN 与 Transformer 把训练集的 PSF $\mathbf{B}$ 和 SRF $R_1$ **暗中背进了卷积核和注意力权重里**，网络签名只有 `f(Y, X)`，换了新传感器 $R_2$ 根本无处传入；
- **深度展开的零重训优势**：`HQS-Net` 的前向签名天然是 `f(Y, X, R)`，只要标定出新传感器的光谱响应矩阵 $R_2$，无需重新训练权重，直接把 $R_2$ 送入闭式步 $(R_2^\top R_2 + \mu^{(k)} I)^{-1}$，即可在物理层面强行对齐新传感器观测方程。

</section>
</div>

---

#### 2. 核心原理与完整推导（What & How）

##### 2.1 三大骨架的激活显存与算术强度统一分析模型
设批量大小为 $N_b$，特征图空间尺寸 $H\times W$（记 $N = HW$），高光谱原始波段数 $B$，网络内部隐通道数 $C$，展开阶段数 $K$，单层特征张量在 FP32（4 字节）下的基础体积为 $V_{\text{feat}} = 4 N_b C N$ 字节，原始高光谱立方体体积为 $V_{\text{hsi}} = 4 N_b B N$ 字节。

1. **纯 CNN（$L$ 层残差块，隐通道 $C$）**：
   - 推理期峰值显存主要取决于输入输出与双缓冲特征图：
     $$
     \operatorname{VRAM}_{\text{CNN}}^{\text{infer}} \approx c_1 V_{\text{feat}} + c_2 V_{\text{hsi}} = O\bigl(N_b (C + B) HW\bigr)
     $$
   - 训练期（开启反向传播保存激活）随层数 $L$ 线性增长：$O(L N_b C HW)$。
2. **模型驱动深度展开（$K$ 阶段 HQS 闭式步 + 轻量近端步）**：
   - 每阶段物理步需计算 $B\times B$ 矩阵求逆（$O(B^3)$，对 $B \le 200$ 仅微秒级）以及 `[N_b, B, H, W]` 空间-光谱投影张量；
   - 当 $B \gg C$（如 `B=128, C=48`）时，推理峰值显存由原始波段缓冲主导：
     $$
     \operatorname{VRAM}_{\text{HQS}}^{\text{infer}} = O\bigl(N_b (\alpha B + C) HW + B^2\bigr)
     $$
     其中 $\alpha$ 为数据步临时张量系数（`z_corr / rhs / z_data / rtx` 共约 4~6 份 $V_{\text{hsi}}$），训练期若不启用 `gradient checkpointing` 则再乘以阶段数 $K$。
3. **Transformer 家族（Global Spatial MSA vs Spectral S-MSA）**：
   - **Global Spatial MSA**：注意力权重矩阵与 Softmax 中间缓冲（通常占 2 份 $[N_b, h, N, N]$）迅速吞噬全部显存：
     $$
     \operatorname{VRAM}_{\text{Spatial-MSA}}^{\text{infer}} = \underbrace{8\,N_b\, h\, (HW)^2}_{\text{注意力 + Softmax 双缓冲 (FP32 字节)}} + O(N_b C HW)
     $$
   - **Spectral S-MSA（`MST++`）**：注意力矩阵仅 $[N_b, h, d, d]$（$d=C/h$），可忽略不计，峰值显存来自 `q/k/v`、归一化与残差分支的多份隐特征缓冲：
     $$
     \operatorname{VRAM}_{\text{Spectral-MSA}}^{\text{infer}} = O\bigl(N_b (C_{\text{buf}} C + B) HW\bigr) \quad \text{（与 } B \text{ 几乎解耦，对 } HW \text{ 严格线性！）}
     $$

**三大骨架理论量级与 Roofline 瓶颈对照表**：

| 骨架类型 | 核心算力复杂度 | 推理显存主导项 | Roofline 瓶颈类型 | 跨传感器 $R$ 接口 |
| :--- | :---: | :---: | :---: | :---: |
| **CNN (`SSR-style`)** | $O(L C^2 HW)$ | $(C + B)HW$ | **Compute-Bound**（cuDNN 极度友好） | 无（黑盒） |
| **Deep Unfolding (`HQS`)** | $O(K(B^2 HW + BC HW))$ | **$(\alpha B + C)HW$**（高波段显存陡增） | 混合型（矩阵求逆 + 卷积） | **原生支持 $R, \mathbf{B}$ 替换** |
| **Spectral Trans (`MST++`)** | $O(L C^2 HW / h)$ | $(C_{\text{buf}} C + B)HW$（对 $B$ 钝感） | **Memory-Bound**（Norm/Transpose 访存） | 无（需嵌入展开框架） |
| **Global Spatial Trans** | $O(L (HW)^2 C)$ | **$h (HW)^2$（四次方 $H^4$ 爆炸）** | **显存容量直接 OOM** | 无 |

<details class="il-fold">
<summary>展开微型数值手算例：精确验算 H=W=128、h=4 下 Global Spatial MSA 为什么刚好占 ~8.2 GB 显存</summary>

代入我们在 RTX 3060 上的真实测试设定：$N_b = 1,\; H = W = 128 \Rightarrow N = 128^2 = 16{,}384$，多头数 $h = 4$，FP32 每元素 4 字节：

1. **单份注意力分数矩阵 `q @ k.T` 体积**：
   $$
   \text{Elem} = 1 \times 4 \times 16{,}384 \times 16{,}384 = 1{,}073{,}741{,}824 \text{ 个浮点数} = 1\text{ G elements}
   $$
   $$
   \text{Bytes} = 1{,}073{,}741{,}824 \times 4\text{ B} = 4{,}294{,}967{,}296\text{ B} = \mathbf{4{,}096\text{ MB} = 4.00\text{ GB}}
   $$
2. **执行 `.softmax(dim=-1)` 时的双缓冲峰值**：
   - PyTorch 非原地（Out-of-place）执行 `attn = ((q @ k.T) * scale).softmax(dim=-1)` 时，必须同时在显存中保留输入分数矩阵（`4,096 MB`）与 Softmax 输出概率矩阵（`4,096 MB`），合计 **`8,192 MB`**；
   - 加上特征张量 `x, q, k, v` 约 `24 MB`，理论峰值恰好为 **`8,216 MB`**！
3. **对照 RTX 3060 实测值**：脚本输出 `Spatial PeakVRAM = 8215.99 MB`——**理论手算与真实 GPU 硬件读数吻合到小数点后两位（误差 `< 0.01%`）**！
   - 若进一步推算到 `H = W = 256`（边长仅翻 2 倍）：显存乘以 $2^4 = 16$ 倍 $\implies 8.2\text{ GB} \times 16 \approx \mathbf{131\text{ GB}}$，连 80 GB 的 A100 都会单层瞬间 OOM！

</details>

---

#### 3. 架构 / 算法流程全追踪与设计取舍（Pipeline & Design Choices）

当你在实际科研课题或工程部署中面对一个新数据集（如 CAVE / PaviaU / Chikusei / 真实星载 GF-5），该如何一步步做出架构与显存预算决策？按以下 5 步标准诊断流执行：

<div class="il-stepper" data-title="高光谱融合架构选型与显存排障 5 步标准决策流">
<section data-step="1. 盘点数据规模与退化先验条件">

明确三个硬约束：① 波段数 $B$ 与最大测试图边长 $H_{\max}$（决定显存边界）；② 物理退化核 $\mathbf{B}, R$ 是否已知或可标定（决定是否上深度展开）；③ 训练样本量与显卡 VRAM 上限（如单卡 12 GB RTX 3060 vs 24 GB RTX 4090）。

</section>
<section data-step="2. 用 8·h·H^4 公式先排雷 OOM">

在写任何 Transformer 代码前，先心算注意力显存：若单图 $H \ge 64$，**绝对禁止**使用全局空间自注意力；必须切至 **Spectral S-MSA（`MST++`）**、**局部移位窗口（`M=8`）**或 **FFT/DWT 双域块**，把显存锁死在 $O(HW)$ 线性区间。

</section>
<section data-step="3. 根据“是否跨核 + 样本量”选定主骨架">

- **退化核已知/跨传感器迁移 / 小样本**：首选 **HQS/PGD 深度展开**（本实测 80 步即达 `32.79 dB`，换 $R_2$ 零重训恢复 `32.86 dB`）；
- **固定传感器 + 追求极致低延迟部署**：首选 **轻量 CNN + 物理梯度损失**（`256²` 仅 `7.32 ms`）；
- **大样本 + 复杂长程纹理 / 盲退化**：首选 **Spectral/Window Transformer 或 CNN-Transformer 混合骨架**。

</section>
<section data-step="4. 高波段（B≥100）深度展开防显存爆表优化">

如果选择深度展开跑 `PaviaU (B=103)` 或 `Chikusei (B=128)`，实测可见原始 $B$ 维缓冲会让显存暴增至 `297.56 MB`（训练期再乘 $K$ 阶段 + 梯度极易 OOM）：
- **解法 A**：结合 Day 9 HySure 思想，先用 SVD 光谱子空间降维至 $p \in [12, 24]$，在子空间内做展开；
- **解法 B**：对各展开阶段启用 `torch.utils.checkpoint.checkpoint`（用 20% 重算时间换取 60%+ 激活显存）。

</section>
<section data-step="5. 实测验证三件套（PeakVRAM / Latency / OOD 退化）">

论文与工程验收绝不只报单一 `Params / FLOPs`：必须同口径汇报 **GPU 实测 `PeakVRAM (MB)`**、**`torch.cuda.synchronize()` 后的真实 `Latency (ms)`**，以及**至少一组 OOD 失配退化核（$\sigma$ 或 $R$ 偏移）压力测试**。

</section>
</div>

**关键设计取舍（Design Choices）**：
1. **为什么科研前沿越来越流行「Deep Unfolding + Spectral/Window Transformer / Dual-Domain」合体（如 `DFormer / U2Net / MoG-Trans`）？**
   - 从今天的实测一眼就能看透互补性：**深度展开给了物理保真与跨核泛化力（换 $R_2$ 零重训不掉点）**，**光谱/窗口 Transformer 与 FFT/DWT 给了近端去噪器极强的长程纹理与高频重建能力**——两者合体恰好补齐了各自最大的短板。
2. **实测中为什么 `HQS-4` 的 `Params` 在 `B=128` 时从 `195.8 K` 飙升到 `533.1 K`，而 `CNN` 只从 `194.4 K` 增到 `278.8 K`？**
   - 因为 `HQS-4` 的 4 个独立近端卷积块每一阶段都要做 `Conv(B+b → dim)` 和 `Conv(dim → B)`，参数量中有 $2 K \cdot 9 \cdot B \cdot C$ 项与 $B$ 成正比；若改用**跨阶段权重共享**或 **SVD 子空间展开**，即可把高波段参数与显存同时压降 3~4 倍。

---

#### 4. 动态参数直觉实验（交互滑块沙盒）

拖动下方滑块，复现我们在 RTX 3060 上的显存账单模型：调节 **分辨率 $H$**、**波段数 $B$** 与 **显存上限（如 12 GB RTX 3060）**，实时观察全局空间注意力（$H^4$ 爆炸）vs 三大实用线性骨架（CNN / HQS / MST++）的显存对比与 OOM 临界点：

```il-sim
{
  "title": "HSI-MSI 四类骨架 GPU 峰值显存与 OOM 边界交互沙盒 (Batch=1, FP32)",
  "subtitle": "拖动边长 H、波段数 B 与头数 h，对比 Global Spatial MSA (H^4) 与线性骨架的真实显存鸿沟",
  "params": [
    { "id": "H", "label": "图像边长 H (= W)", "min": 32, "max": 256, "step": 32, "value": 128 },
    { "id": "B", "label": "高光谱波段数 B", "min": 31, "max": 191, "step": 32, "value": 31 },
    { "id": "h", "label": "注意力头数 h", "min": 1, "max": 8, "step": 1, "value": 4 }
  ],
  "metrics": [
    { "label": "Global Spatial 单层显存 (MB)", "expr": "8 * h * (H^4) / 1048576 + 24", "precision": 1, "highlight": true },
    { "label": "Spectral S-MSA 估算显存 (MB)", "expr": "12 + (0.0025 * (H^2)) + (4 * B * H * H / 1048576)", "precision": 1 },
    { "label": "Spatial / Spectral 显存倍数", "expr": "(8 * h * (H^4) / 1048576 + 24) / (12 + 0.0025 * (H^2) + 4 * B * H * H / 1048576)", "precision": 1 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "图像边长 x (H = W)",
    "yLabel": "推理峰值显存 (MB，截断上限 12000)",
    "xMin": 32,
    "xMax": 160,
    "steps": 16,
    "yMin": 0,
    "yMax": 12000,
    "series": [
      { "label": "Global Spatial MSA (MB)", "expr": "min(12000, 8 * h * (x^4) / 1048576 + 24)", "color": "#ef4444" },
      { "label": "HQS 深度展开 (MB)", "expr": "min(12000, 12 + (28 * B * x * x + 12 * 48 * x * x) / 1048576)", "color": "#4f46e5" },
      { "label": "Spectral S-MSA (MB)", "expr": "min(12000, 12 + (0.0025 * (x^2)) + (4 * B * x * x / 1048576))", "color": "#059669" }
    ]
  },
  "insights": [
    { "when": "H >= 160", "text": "OOM 绝对禁区（H≥160）：单层 Global Spatial MSA 显存已突破 12 GB 显卡上限（256² 需 ~131 GB），必须使用光谱/窗口注意力或切块推理！" },
    { "when": "H >= 128", "text": "实测爆点区（H=128, h=4）：单层 Global Spatial 实测高达 8,216 MB，是 Spectral S-MSA (54 MB) 的 151.8 倍！" },
    { "when": "B >= 120", "text": "高波段遥感区（B≥120）：HQS 深度展开因在原始 B 维空间运算，显存明显高于隐空间定宽的 Spectral S-MSA，建议改用子空间展开或激活重计算。" },
    { "when": "H <= 64", "text": "小 Patch 训练区（H≤64）：三类线性骨架显存均在 30 MB 以内极其轻松，但 Global Spatial 已超 500 MB。" }
  ]
}
```

---

#### 5. 决策级横向对比、工程避坑与前沿伏笔

| 对比维度 | CNN (`SSR-style`) | Deep Unfolding (`HQS-4`) | Spectral Transformer (`MST++`) | Global Spatial Transformer |
| :--- | :--- | :--- | :--- | :--- |
| **RTX 3060 显存 (`B=31, 256²`)** | **`77.93 MB`**（最省） | `102.44 MB` | `185.45 MB` | `> 130 GB`（必然 OOM） |
| **RTX 3060 显存 (`B=128, 256²`)** | **`120.19 MB`** | `297.56 MB`（随 $B$ 陡增） | `211.79 MB`（对 $B$ 最稳） | `> 130 GB`（必然 OOM） |
| **RTX 3060 延迟 (`B=31, 256²`)** | **`7.32 ms`**（最快） | `10.93 ms` | `35.17 ms`（访存开销偏高） | 无法运行 |
| **小步数收敛与跨核泛化** | 中（无物理核接口） | **极强（换 $R_2$ 零重训恢复 `32.86 dB`）** | 慢（需更长训练与大数据集） | 无物理核接口 |
| **最适用场景判据** | 实时/边缘端、固定传感器基线 | **物理核已知、跨传感器/小样本科研主力** | **高波段（$B\ge 100$）、大样本长程建模** | 仅限极小特征图瓶颈层（$H\le 16$） |

**高频工程避坑对照（❌ 常见踩坑 → ✅ 正确做法）**：
1. **GPU 测速忘加 `torch.cuda.synchronize()`**：❌ 直接在 `model(x)` 前后用 `time.perf_counter()` 计时 → ✅ CUDA 内核是异步发射的，不加同步测出来的只是 Python 派发命令的微秒数（虚假快 100 倍）；**计时开始前与结束后必须调用 `torch.cuda.synchronize()`**（或使用 `torch.cuda.Event`）。
2. **用 `torch.cuda.memory_allocated()` 代替 `max_memory_allocated()` 测峰值显存**：❌ 推理结束后再查当前显存，中间临时注意力矩阵早被释放了，看到的只是残余显存假象 → ✅ 每次测前调用 `torch.cuda.reset_peak_memory_stats()`，测后读 **`torch.cuda.max_memory_allocated()`** 才能抓到真实峰值。
3. **跨型号对比不清理上一个模型的显存缓存**：❌ 把 3 个模型同时 `.to('cuda')` 放进一个列表再依次测显存 → ✅ 后面测的模型峰值会被前面模型的权重占用污染；**必须逐个实例化、测完 `del mod` + `torch.cuda.empty_cache()`**。
4. **HQS 光谱求逆在 `einsum` 写错维度下标静默广播或报错**：❌ `rt` 形状 `[B, b]` 与 `x_hr` 形状 `[N_b, b, H, W]` 若混用同一个字母 `b` 表示 Batch 和波段会直接崩溃 → ✅ 严格区分字母命名（如 `n` 表 Batch、`c` 表高光谱波段、`m` 表多光谱波段：`einsum("cm,nmhw->nchw", rt, x_hr)`）。

**前沿延展 / 课题创新伏笔**：至此，Week 4 的 HSI-MSI 四天核心攻坚（空间 vs 光谱注意力 → 跨模态窗口交叉注意力 → FFT/DWT 频域双域 → RTX 3060 实测架构横评）圆满收官！明天（Day 26，周五）起我们切换至 AI Agent 主线，从底层 Tool-Calling 循环进阶到 **ReAct / Plan-and-Execute / CodeAct 三大认知范式**与 **Reflection 反思闭环**。

---

### 1.2 代码实践 / 实验现象

**实验目的**：在本地真实 GPU（`NVIDIA GeForce RTX 3060`，`PyTorch 2.13.0+cu126`）上运行 [day25_arch_benchmark.py](../hsi_msi_fusion/code/day25_arch_benchmark.py)，同口径对齐 `dim=48` 实测三类核心融合骨架（`CNN` / `HQS-4` / `MST++`）在 5 组 `(B, H×W)` 组合下的 **Params、PeakVRAM 与 Latency**；实测单层 **Global Spatial MSA vs Spectral S-MSA** 的显存倍差；并运行 80 步受控 **跨退化核泛化微实验**（训练 $\sigma=1.0, R_1$ → 测试 OOD $\sigma=2.2, R_2$）。

GPU 精确峰值显存与同步测速核心代码摘录（完整可运行基准见 [day25_arch_benchmark.py](../hsi_msi_fusion/code/day25_arch_benchmark.py)）：

```python
def measure_model(model: nn.Module, y_lr, x_hr, R, device: torch.device, repeats: int = 10):
    """严格重置峰值统计 + CUDA 同步计时，避免异步内核导致测速失真。"""
    model.eval()
    with torch.no_grad():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        _ = model(y_lr, x_hr, R)  # warmup + 捕获单次前向真实峰值显存
        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = model(y_lr, x_hr, R)
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0 / repeats, peak_mb
```

**实际运行结果**（本地硬件：`NVIDIA GeForce RTX 3060`，`PyTorch 2.13.0+cu126`，FP32 推理 `Batch=1, dim=48, r=4`）：

1. **三大融合骨架跨分辨率与波段数 GPU 实测**：

| 测试设定 | 骨架模型 | 参数量 (K) | RTX 3060 峰值显存 (MB) | RTX 3060 推理延迟 (ms) |
| :--- | :--- | :---: | :---: | :---: |
| **`B=31, 64×64`** | CNN (`SSR-style`) | `194.4` | **`4.57`** | **`0.97`** |
| **`B=31, 64×64`** | Deep Unfolding (`HQS-4`) | `195.8` | `14.20` | `4.22` |
| **`B=31, 64×64`** | Spectral Trans (`MST++`) | **`87.1`** | `19.53` | `2.87` |
| **`B=31, 128×128`** | CNN (`SSR-style`) | `194.4` | **`26.20`** | **`2.25`** |
| **`B=31, 128×128`** | Deep Unfolding (`HQS-4`) | `195.8` | `32.40` | `4.62` |
| **`B=31, 128×128`** | Spectral Trans (`MST++`) | **`87.1`** | `52.72` | `9.23` |
| **`B=31, 256×256`** | CNN (`SSR-style`) | `194.4` | **`77.93`** | **`7.32`** |
| **`B=31, 256×256`** | Deep Unfolding (`HQS-4`) | `195.8` | `102.44` | `10.93` |
| **`B=31, 256×256`** | Spectral Trans (`MST++`) | **`87.1`** | `185.45` | `35.17` |
| **`B=128, 64×64`** | CNN (`SSR-style`) | `278.8` | **`17.22`** | **`1.24`** |
| **`B=128, 64×64`** | Deep Unfolding (`HQS-4`) | `533.1` | `29.35` | `4.26` |
| **`B=128, 64×64`** | Spectral Trans (`MST++`) | **`171.4`** | `21.48` | `2.74` |
| **`B=128, 256×256`** | CNN (`SSR-style`) | `278.8` | **`120.19`** | **`8.98`** |
| **`B=128, 256×256`** | Deep Unfolding (`HQS-4`) | `533.1` | `297.56` | `22.62` |
| **`B=128, 256×256`** | Spectral Trans (`MST++`) | **`171.4`** | `211.79` | `36.58` |

2. **单层 Global Spatial MSA vs Spectral S-MSA 显存爆炸实测（`dim=48, heads=4`）**：

| 分辨率 $H\times W$ | Global Spatial PeakVRAM (MB) | Spectral S-MSA PeakVRAM (MB) | 显存倍差 |
| :---: | :---: | :---: | :---: |
| **`32×32`** | `43.99` | `13.87` | `3.2×` |
| **`64×64`** | `526.43` | `21.74` | **`24.2×`** |
| **`128×128`** | **`8,215.99`** | **`54.12`** | **`151.8×`** |

3. **跨退化核泛化微实验（合成 12 景训练 / 4 景测试，80 步 L1 + Adam `lr=2e-3`）**：

| 模型 | 同核测试 ID (`σ=1.0, R1`) | 失配核盲测 OOD (`σ=2.2, R2`) | 传入新传感器 `R2`（零重训） |
| :--- | :---: | :---: | :---: |
| **CNN (`SSR-style`)** | `30.39 dB / 2.39°` | `30.28 dB / 2.57°` | N/A（无物理核接口） |
| **Deep Unfolding (`HQS-4`)** | **`32.79 dB / 1.84°`** | `31.69 dB / 2.50°` | **`32.86 dB / 1.94°`**（瞬间恢复 +1.17 dB） |
| **Spectral Trans (`MST++`)** | `28.65 dB / 3.63°` | `28.75 dB / 3.64°` | N/A（无物理核接口） |

- **实验边界**：① 本脚本在 RTX 3060 FP32 下测得的是**精简代表骨架**（`dim=48`）的纯前向显存与延迟，未包含真实顶会完整多尺度 U-Net 编解码器与训练期反向传播显存（训练期显存通常为推理期的 3~5 倍）；② 跨核泛化微实验基于合成 4 端元平滑几何场景且仅训练 80 步，旨在低成本凸显“物理闭式接口的零重训恢复优势”与“Transformer 短步数收敛慢于物理引导展开”的机制差异，**不代表三类模型在真实 CAVE/PaviaU 充分训练后的最终 SOTA 排名**。

---

#### 6. 交互式即时自测与费曼闭卷检验

```il-quiz
{
  "title": "今日核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "【显存直觉】在 RTX 3060 上实测 dim=48, heads=4 的单层前向推理，分辨率 H=W=128 时 Global Spatial MSA 峰值显存高达 8,216 MB，而 Spectral S-MSA 仅 54 MB（相差 151.8 倍）。其中 8,216 MB 的主体是什么？",
      "options": [
        "模型 Linear 层的参数权重",
        "注意力分数矩阵 [1, 4, 16384, 16384] 与 Softmax 输出概率矩阵的双份 FP32 缓冲（2 × 4,096 MB = 8,192 MB）",
        "PyTorch 框架本身常驻显存"
      ],
      "answer": 1,
      "explain": "N=128²=16384，单份 4×N² 的 FP32 注意力矩阵就占 4,096 MB，非原地 Softmax 需同时驻留输入与输出两份矩阵共 8,192 MB，与实测 8,215.99 MB 完美吻合。"
    },
    {
      "q": "【性能分析】在 B=31, 256×256 实测中，MST++ 参数量（87.1 K）不到 CNN（194.4 K）的一半，为何推理延迟（35.17 ms）反而是 CNN（7.32 ms）的 4.8 倍？",
      "options": [
        "因为 MST++ 的参数量太小导致欠拟合",
        "因为 MST++ 包含大量 LayerNorm、F.normalize、transpose 等低算术强度的访存密集算子（Memory-Bound），GPU 显存读写开销远大于 cuDNN 融合卷积",
        "因为 GPU 不支持矩阵乘法"
      ],
      "answer": 1,
      "explain": "衡量真实部署延迟绝不能只看 Params 或理论 FLOPs；GPU 上算子碎片化与高访存读写（Memory-Bound）常常主导实际墙钟耗时。"
    },
    {
      "q": "【架构与波段扩展】当波段数从 B=31 暴增至 B=128（256×256）时，为何 HQS-4 深度展开的峰值显存激增近 3 倍（102 MB → 298 MB），而 MST++ 几乎不变（185 MB → 212 MB）？",
      "options": [
        "因为 HQS-4 在每个展开阶段的物理数据步都保留并操作原始 B 维立方体缓冲，而 MST++ 首层卷积已将 B 维压缩进固定通道 dim=48 的隐空间",
        "因为 MST++ 自动丢弃了后 97 个波段",
        "因为 HQS-4 没有使用 GPU"
      ],
      "answer": 0,
      "explain": "原生波段空间的深度展开显存与 B 强正相关；面对 B≥100 的高维遥感图，可结合 SVD 子空间展开或激活重计算（Gradient Checkpointing）显著降低显存。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **爆款科普直觉**：如果让你把今天的 RTX 3060 实测写成一篇科普图文《空间注意力 vs 光谱注意力显存相差 150 倍？》，你怎么用 3 组核心数字 + 1 句大白话讲透为什么 `128×128` 就能吃光 8.2 GB 显存？
2. **反常识性能剖析**：为什么工程上经常出现“参数量少一半、FLOPs 差不多，但 GPU 实测慢了将近 5 倍”的现象？在写 PyTorch GPU 显存和延迟 benchmark 时，哪两个 API 没用对会让数据完全造假？
3. **课题选型权衡**：假设你的课题要在 `PaviaU (B=103)` 和 `Chikusei (B=128)` 上做**跨传感器泛化融合**，且只有一张 12 GB 的 RTX 3060，你会如何组合 CNN / Deep Unfolding / Spectral Transformer 来同时兼顾跨核泛化力与不爆显存？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：① 3 组硬数字：`32²` 差 `3.2×`（`44 MB vs 14 MB`）、`64²` 差 `24.2×`（`526 MB vs 22 MB`）、`128²` 狂飙到 **`151.8×`**（`8,216 MB vs 54 MB`）；② 原因：空间注意力让所有像素两两配对，显存按边长四次方 $H^4$ 爆炸，单层 `128²` 的两份注意力矩阵就占 `8.19 GB`；而光谱注意力只在波段维两两配对，分辨率涨再多显存也只是温和线性增长。
2. **第 2 题要点**：① GPU 性能受 Roofline 显存带宽限制，Transformer 中的 `LayerNorm / normalize / transpose` 属于高访存、低计算密度的 Memory-Bound 算子，远不如 cuDNN 融合 `Conv3×3` 吃算力；② 两大必用 API：测速必用 `torch.cuda.synchronize()` 消除异步发射假快；测显存必用 `reset_peak_memory_stats()` + `max_memory_allocated()` 抓真实峰值。
3. **第 3 题要点**：采用 **「SVD 光谱子空间 + HQS 深度展开（保留 $R$ 物理闭式接口，把展开维度从 $B=128$ 压到 $p\approx 16$ 省下 3× 显存）+ 轻量 Spectral/Window Transformer 近端去噪器 + 训练期 Gradient Checkpointing」**，既能在 12 GB 显卡上流畅训练，又保留跨传感器替换 $R$ 的零重训泛化能力。

</details>

## 2. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览
<!-- 生成图片后保存至 assets/cards/2026-12/2026-12-22_XX_功能.png，并用相对路径回写到此处，确保 GitHub 与 github.io 均可访问 -->
<!-- 示例：![01 封面](../assets/cards/2026-12/2026-12-22_01_cover.png) -->

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

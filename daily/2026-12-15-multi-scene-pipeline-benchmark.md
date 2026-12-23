---
date: 2026-12-15
week: Week 3
track: hsi-msi
secondaryTracks: [dl-math, research-craft]
type: project
topic: Day 18 - 实战压轴：多场景训练评测流水线与 SSR-Net vs 深度展开实测
summary: 搭建场景级隔离 PyTorch+AMP 训练评测流水线，实测 HQS 深度展开较 SSR-Net 高 5.24 dB 且支持零重训换核。
tags: [HSI-MSI, PyTorch, SSR-Net, Deep Unfolding, AMP, Benchmark]
hasCards: false
status: draft
---

# 2026-12-15｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **从“玩具验证”到“科研基准”的分水岭**：单图过拟合脚本只能证明梯度能回传，绝不能评价模型泛化力；科研级流水线必须执行**场景级隔离（Scene-level Split）**、固定随机种子、独立验证集选优（`best_ckpt.pt`）与同口径四大指标（`mPSNR / mSSIM / SAM / ERGAS`）。
> 2. **混合精度 AMP 的隐形杀手**：开启 `torch.amp.autocast('cuda')` 可加速卷积并降显存，但 HQS 光谱闭式步中的 $(R^\top R + \mu I_B)^{-1}$ 在 FP16（仅 10-bit 尾数，机器精度 $\epsilon \approx 9.77\times 10^{-4}$）下极易因条件数放大而精度崩塌或出 `NaN`——**工程铁律：卷积进 FP16，线性方程求解 `torch.linalg.solve` 强制回切 FP32**。
> 3. **实测结论与帕累托权衡**：在本地 RTX 3060 上 24 景多场景基准（16 训 / 4 验 / 4 独立测试，$r=4$）实测中，**HQS-Unfolding 比 SSR-Net 高出 +5.24 dB（`38.20` vs `32.96 dB`）、`SAM` 暴降 41.1%（`1.61°` vs `2.74°`）**，且在测试核切换为 $\sigma=2.2$ 时支持**零重训直接换核**；代价是训练耗时约 **2.07×**、峰值显存约 **2.27×**。

**知识锚点与权威来源**：

| 前置依赖 | 今日核心攻坚 | 后续演进衔接 | 一手权威来源 |
| :--- | :--- | :--- | :--- |
| [Day 5 基准与防泄漏](./2026-12-02-hsi-benchmark-datasets.md)、[Day 6 可视化](./2026-12-03-hsi-visualization-toolkit.md)、[Day 15 SSR-Net](./2026-12-12-restfnet-ssrnet-cnn.md)、[Day 17 HQS/MoG-DCN](./2026-12-14-deep-unfolding-hqs-mogdcn.md) | 搭建端到端多场景 PyTorch 训练/AMP/Checkpoint/评测/可视化流水线，实测纯 CNN vs 深度展开的跨场景与跨核表现 | Week 3 收官后切入 Week 3 周五~周六 AI Agent；下周一进入 Week 4 高光谱 Transformer（长程注意力与显存算账） | PyTorch Automatic Mixed Precision 官方文档；Micikevicius et al., *ICLR* 2018 (*Mixed Precision Training*)；Loshchilov & Hutter, *ICLR* 2017 (*SGDR: Cosine Annealing*) |

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [HIF Benchmarking Framework](https://github.com/magamig/hif-benchmarking) | KU Leuven / GitHub | 多场景训练评测流水线与统一数据切分的参考架构 |
| 必读 | [SSR-NET 官方仓库](https://github.com/hw2hwei/SSRNET) | Zhang et al. / GitHub | 复核纯 CNN 双分支基线的训练超参设置 |
| 选读 | [MHF-Net 官方仓库](https://github.com/XieQi2015/MHF-net) | Xie et al. / GitHub | 复核深度展开网络在真实退化与盲设定下的测试脚本 |
| 选读 | [HyperEvalSR（PyPI）](https://pypi.org/project/HyperEvalSR/) | PyPI 开源包 | 统一多场景批处理验证指标，避免口径漂移 |
| 选读 | [PanCollection & DLPan Toolbox](https://github.com/liangjiandeng/PanCollection) | Deng et al. / GitHub | 借鉴大规模遥感融合基准的日志与评测表组织方式 |

</details>

---

#### 1. 问题动机与通俗直觉（Why & Intuition）

- **一句大白话类比**：前三天在单张 $32\times 32$ 图像上跑 80 步，好比**“把同一套模拟题背 80 遍再默写”**——谁参数多谁分高，根本考不出真本事；今天的多场景流水线，相当于**“用 16 套题库刷题、4 套模考调状态、最后拿 4 套从未见过的真题闭卷统考，还要加考一道换了题干参数（PSF 失配）的压轴题”**。
- **量化失效反例（空间切块泄漏算账）**：假设把同一张 $128\times 128$ 图像用步长 `stride=16` 切成 $64\times 64$ 的 Patch，再随机按 8:2 分给训练集和测试集。相邻两个 Patch 仅错开 16 像素，重叠区域面积高达 $(64-16)\times 64 / 64^2 = 75\%$！哪怕 CNN 只是死记硬背训练 Patch 的局部纹理，测试集 `mPSNR` 也能虚高 `3~6 dB`，一换新场景立刻原形毕露。

<div class="il-tabs" data-title="科研实验流水线的三大隐形陷阱">
<section data-tab="陷阱 1：空间数据泄漏">

- **常见错误**：先对大图滑窗切出所有 Patch，再 `random_split` 划分训练/测试集。
- **为什么致命**：相邻 Patch 共享大量相同像素与相同地物端元，网络靠“背相邻像素”就能拿到极高测试分，掩盖了纯 CNN 跨场景泛化差的真实短板。
- **根治方案**：严格采用**场景级切分（Scene-level Split）**——如本实验 24 景中 `0~15` 景训练、`16~19` 景验证、`20~23` 景独立测试；若面对 PaviaU/Chikusei 等单景大图，必须按 Day 5 规范先按地理坐标切块划界，再各自内部采 Patch。

</section>
<section data-tab="陷阱 2：AMP 闭式求逆 NaN">

- **常见错误**：把整个 `HQSUnfoldingNet.forward()` 直接包进 `torch.amp.autocast('cuda')`，放任 `torch.linalg.inv` 或 `solve` 在 FP16 下运行。
- **为什么致命**：FP16 仅有 10 位有效尾数（约 3.3 位十进制有效数字），当条件数 $\kappa(R^\top R + \mu I) > 100$ 时，有效精度只剩 1 位，反向传播梯度经矩阵逆二次放大极易上溢成 `Inf/NaN`（甚至 PyTorch 直接报错不支持半精度 `linalg`）。
- **根治方案**：卷积与特征提取走 FP16 吃满 Tensor Core 加速，**光谱闭式求解段显式 `.float()` 切回 FP32**，算完再 `.to(Z.dtype)` 交回卷积流。

</section>
<section data-tab="陷阱 3：评测口径与视觉造假">

- **常见错误**：① 用最后一个 Epoch 权重直接汇报（忽略后期震荡）；② 伪彩色图每个方法各自做 `2%~98%` 拉伸；③ 残差热力图每个方法各自用 `res.max()` 当色阶上限。
- **为什么致命**：各自拉伸会把明显偏色的结果“自动白平衡”掩盖掉；各自设 `vmax` 会让误差小的图看起来反而更亮。
- **根治方案**：验证集选优并重载 `best_ckpt.pt` 测测试集；可视化强制复用 [hsi_vis.py](../hsi_msi_fusion/code/hsi_vis.py) 的 **GT 共享拉伸界 `shared_bounds`** 与 **跨方法统一残差上限 `shared_vmax`**。

</section>
</div>

---

#### 2. 核心原理与完整推导（What & How）

科研级训练流水线的稳定性，核心取决于**学习率轨迹设计**与**混合精度数值误差边界**两大数学机制：

##### 2.1 Linear Warmup + Cosine Annealing 学习率调度
设总训练轮次为 $T$，预热轮次为 $T_w$，峰值学习率为 $\eta_{\max}$，最小学习率比例为 $\alpha_{\min}$（本实验取 $0.05$）：

$$
\eta(t) =
\begin{cases}
\eta_{\max} \cdot \dfrac{t + 1}{T_w}, & 0 \le t < T_w \quad \text{（线性预热：防初期大梯度冲飞深度展开步长 }\eta^{(k)},\mu^{(k)}\text{）} \\[8pt]
\eta_{\max} \cdot \left[\alpha_{\min} + (1 - \alpha_{\min})\cdot \dfrac{1 + \cos\!\left(\pi \cdot \dfrac{t - T_w}{T - T_w}\right)}{2}\right], & T_w \le t < T \quad \text{（余弦退火：末期平滑落入平坦极小值）}
\end{cases}
$$

##### 2.2 混合精度 AMP 下线性求解的数值扰动上界推导
回顾昨日 HQS 光谱闭式方程 $A z = b$，其中 $A = R^\top R + \mu I_B \in \mathbb{R}^{B \times B}$ 为对称正定矩阵。在有限精度浮点算术（机器精度 $\epsilon_{\text{mach}}$）下，矩阵与右端项引入舍入扰动 $\|\Delta A\|_2 \le \epsilon_{\text{mach}}\|A\|_2$、$\|\Delta b\|_2 \le \epsilon_{\text{mach}}\|b\|_2$。对 $(A + \Delta A)(z + \Delta z) = b + \Delta b$ 展开并忽略二阶小量 $\Delta A \Delta z$：

$$
A \Delta z \approx \Delta b - \Delta A \, z
\;\Longrightarrow\;
\Delta z \approx A^{-1}(\Delta b - \Delta A \, z)
$$

两边取 2-范数并利用 $\|b\|_2 = \|Az\|_2 \le \|A\|_2 \|z\|_2$，立刻得到经典的**线性方程组相对误差扰动上界**：

$$
\frac{\|\Delta z\|_2}{\|z\|_2}
\le \|A^{-1}\|_2 \left(\frac{\|\Delta b\|_2}{\|z\|_2} + \|\Delta A\|_2\right)
\le \|A^{-1}\|_2 \|A\|_2 \left(\frac{\|\Delta b\|_2}{\|b\|_2} + \frac{\|\Delta A\|_2}{\|A\|_2}\right)
\lesssim \underbrace{\kappa_2(A)}_{\frac{\lambda_{\max}(R^\top R)+\mu}{\mu}} \cdot 2\epsilon_{\text{mach}}
$$

**核心符号、维度与数值规格对照表**：

| 符号 / 术语 | 数值 / 维度规格 | 物理或工程含义 |
| :--- | :---: | :--- |
| $\epsilon_{\text{fp16}}$ vs $\epsilon_{\text{fp32}}$ | $2^{-10} \approx 9.77\times 10^{-4}$ vs $2^{-23} \approx 1.19\times 10^{-7}$ | IEEE-754 半精度与单精度的机器精度（相差约 **8192 倍**） |
| $\kappa_2(A)$ | $(\sigma_{\max}^2(R) + \mu) / \mu$ | HQS 闭式矩阵 $A = R^\top R + \mu I_B$ 的 2-范数条件数 |
| $S_{\text{scale}}$ | `GradScaler` 动态缩放因子（默认 $2^{16}=65536$） | 反传前将 Loss 乘 $S_{\text{scale}}$ 防 FP16 梯度下溢归零，更新前除回并检查 `Inf/NaN` |
| `clip_grad_norm_` | 阈值 $g_{\max} = 1.0$ | 若总梯度范数 $\|g\|_2 > 1.0$，按 $g \leftarrow g \cdot \frac{1.0}{\|g\|_2}$ 等比缩放，防深度展开跨层梯度尖峰 |

<details class="il-fold">
<summary>展开微型数值手算例：为什么 μ=0.01 时 FP16 闭式求逆会直接失真？</summary>

设归一化 SRF 满足 $\sigma_{\max}^2(R) = 1.0$，网络学到较小的正则权重 $\mu = 0.01$（强光谱保真）：

1. **条件数计算**：
   $$
   \kappa_2(A) = \frac{1.0 + 0.01}{0.01} = 101
   $$
2. **FP16 vs FP32 相对舍入误差上界对比**：
   - **若在 FP16 下求解**：
     $$
     \frac{\|\Delta z\|_2}{\|z\|_2} \lesssim 101 \times 2 \times 9.77 \times 10^{-4} \approx 0.197 \quad (\textbf{19.7\% 误差！})
     $$
     这意味着每经过 1 个展开阶段，光谱向量就可能出现近 20% 的数值漂移，反向传播对 $\mu$ 求导时误差进一步平方级放大（$\propto \kappa^2 \approx 10^4$），直接触发 `NaN`。
   - **切换 FP32 `torch.linalg.solve` 求解**：
     $$
     \frac{\|\Delta z\|_2}{\|z\|_2} \lesssim 101 \times 2 \times 1.19 \times 10^{-7} \approx 2.4 \times 10^{-5} \quad (\textbf{0.0024\% 误差})
     $$
     对 31 波段图像来说，$2.4\times 10^{-5}$ 对应的量化噪声底低于 **-92 dB**，远低于高光谱融合 40~50 dB 的精度需求，绝对安全。
3. **结论**：31×31 矩阵的 FP32 求解在 GPU 上仅耗时微秒级，切回 FP32 几乎零速度损失，却彻底根除了 AMP 数值爆炸。

</details>

---

#### 3. 架构 / 算法流程全追踪与设计取舍（Pipeline & Design Choices）

<div class="il-stepper" data-title="Day 18 多场景训练与评测流水线 5 步全追踪">
<section data-step="1. 场景生成与场景级隔离">

- 合成 24 个独立高光谱场景，每景形状 `(31, 128, 128)`（5~7 个随机物理光谱端元 + 圆盘/旋转矩形/高频斜条纹丰度线性混合）。
- **严格隔离**：`Scene 0~15` 训练、`Scene 16~19` 验证、`Scene 20~23` 独立测试；训练集每景随机裁 20 个 `(31, 64, 64)` Patch 并施加随机水平/垂直翻转与 $90^\circ$ 旋转增强，总计 `320` 训练样本/轮。

</section>
<section data-step="2. 物理退化与 DataLoader 组装">

- 通过 `SpatialDegradation`（`7×7` 高斯 PSF `sigma=1.2`，`reflect` 填充 + `stride=4`）与 `R (4, 31)` 实时生成成对观测：
  - 训练批次：`Y: [16, 31, 16, 16]`、`X: [16, 4, 64, 64]`、`Z: [16, 31, 64, 64]`；
  - 验证/测试全图：`Y: [4, 31, 32, 32]`、`X: [4, 4, 128, 128]`、`Z: [4, 31, 128, 128]`。
- `DataLoader` 开启 `pin_memory=True` 与 `.to(device, non_blocking=True)` 减少主机到显存拷贝等待。

</section>
<section data-step="3. AMP 前向传播与 FP32 闭式隔离">

- 外层进入 `torch.amp.autocast('cuda')`，卷积层以 FP16 运行；
- **SSR-Net**：`up [16, 31, 64, 64]` 与 `X [16, 4, 64, 64]` 拼接 → `CMMI (35→48→31)` → `SpatR` → `SpecR`，返回 `out` 与 `spat` 供空间/光谱双梯度损失监督；
- **HQS-Unfolding ($K=4$)**：每阶段先做空间梯度步，再显式转 FP32 构造 $A = R^\top R + \mu^{(k)} I_{31}$，用 `torch.linalg.solve` 对 `[16, 31, 4096]` 一次性精确求解，转回 FP16 送入多尺度 U-Net + SE 近端去噪器。

</section>
<section data-step="4. 损失反传、梯度裁剪与余弦调度">

- `optimizer.zero_grad(set_to_none=True)` 替代默认清零以减少显存写入；
- `scaler.scale(loss).backward()` → `scaler.unscale_(optimizer)` → `clip_grad_norm_(params, 1.0)` → `scaler.step(optimizer)` → `scaler.update()`；
- 每轮结束调用 `scheduler.step()`，前 3 轮线性预热，第 4~35 轮余弦平滑退火至 $0.05\times \text{lr}$。

</section>
<section data-step="5. Checkpoint 选优、跨核压测与科研出图">

- 每 5 轮及末轮在独立验证集算 `mPSNR`，仅当刷新最佳纪录时保存权重至 `output/day18_ckpts/{name}_best.pt`（位于 `.gitignore` 忽略目录，不污染 Git）；
- 训练结束重载 `best_ckpt.pt`，依次跑**同核测试集（$\sigma=1.2$）**与**跨核失配测试集（$\sigma=2.2$，含 HQS 零重训 `set_psf` 对比）**，最后调用 `hsi_vis.py` 输出 2×4 对比面板。

</section>
</div>

**关键设计取舍（Design Choices）**：
1. **为什么用 `torch.linalg.solve(A, rhs)` 而非 `torch.linalg.inv(A) @ rhs`？** `solve` 基于 LU/Cholesky 分解直接前代回代，数值稳定性更高、浮点运算量更少，且在批量维度 `[N, B, HW]` 上无需显式构造逆矩阵。
2. **为什么必须把 `best_ckpt.pt` 存在 `output/` 而不是 `hsi_msi_fusion/`？** 二进制权重文件动辄数 MB~数百 MB，放入 `output/` 可被 `.gitignore` 自动隔离，防止 Git 仓库膨胀，同时在实验日志 `ablation_log.md` 中完整沉淀可复现超参与指标。
3. **为什么特意加入“$\sigma=2.2$ 跨核压力测试”？** 同分布测试只能看“拟合上限”，加一道退化核切换题，才能直击纯数据驱动 CNN（把 PSF 死记在卷积核里）与模型驱动深度展开（显式挂载可替换物理算子）的**本质范式差异**。

---

#### 4. 动态参数直觉实验（交互滑块沙盒）

拖动 HQS 正则权重 $\mu$、展开阶段数 $K$ 与初始峰值学习率 $\eta_{\max}$，直观观察**条件数、FP16 vs FP32 相对误差上界、显存开销**以及 **35 轮 Warmup + Cosine 学习率退火曲线**：

```il-sim
{
  "title": "AMP 闭式求解误差边界、显存开销与 Cosine 调度沙盒",
  "subtitle": "调节 μ（影响条件数）、展开层数 K（影响显存）与峰值学习率 lr0（×1e-3），观察数值稳定性临界线与学习率轨迹",
  "params": [
    { "id": "mu", "label": "HQS 正则权重 μ", "min": 0.005, "max": 0.50, "step": 0.005, "value": 0.05 },
    { "id": "K", "label": "展开阶段数 K", "min": 1, "max": 8, "step": 1, "value": 4 },
    { "id": "lr0", "label": "峰值学习率 lr0 (×1e-3)", "min": 0.5, "max": 5.0, "step": 0.5, "value": 2.0 }
  ],
  "metrics": [
    { "label": "闭式矩阵条件数 κ", "expr": "(1 + mu) / mu", "precision": 1, "highlight": true },
    { "label": "FP16 相对误差上界", "expr": "((1 + mu) / mu) * 2 * 0.0977", "unit": "%", "precision": 2 },
    { "label": "FP32 相对误差上界", "expr": "((1 + mu) / mu) * 2 * 0.0000119", "unit": "%", "precision": 5 },
    { "label": "HQS 预估峰值显存", "expr": "80 + 72 * K", "unit": "MB", "precision": 0 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "训练轮次 Epoch (0 ~ 35)",
    "yLabel": "学习率 (×1e-3)",
    "xMin": 0,
    "xMax": 35,
    "steps": 35,
    "yMin": 0,
    "yMax": 5.5,
    "series": [
      { "label": "Warmup(3ep) + Cosine 退火 lr", "expr": "min(lr0 * (x + 1) / 3, lr0 * (0.05 + 0.95 * 0.5 * (1 + cos(pi * max(0, x - 3) / 32))))", "color": "#6366f1" },
      { "label": "恒定学习率基线", "expr": "lr0", "color": "#f59e0b" }
    ]
  },
  "insights": [
    { "when": "mu < 0.02", "text": "高危数值区：条件数 κ > 50，FP16 相对误差上界突破 10%，若不在闭式步强制切回 FP32 极易触发 NaN！" },
    { "when": "K >= 7", "text": "显存预警区：K 阶段展开的反向传播计算图按 K 线性增长，显存突破 580 MB，大图训练建议开启 gradient checkpointing。" },
    { "when": "lr0 >= 4.0", "text": "学习率偏高：深度展开的可学习步长 η^(k) 容易在初期震荡，必须配合线性 Warmup 与 clip_grad_norm_(1.0)。" },
    { "when": "mu >= 0.02", "text": "稳健工程区：FP32 闭式误差低于 0.003%，配合 Warmup + Cosine 退火可稳定收束至高精度平台。" }
  ]
}
```

---

#### 5. 决策级横向对比、工程避坑与前沿伏笔

| 对比维度 | `Bicubic`（纯插值） | `SSR-Net`（纯数据驱动 CNN） | `HQS-Unfolding`（模型驱动深度展开） |
| :--- | :--- | :--- | :--- |
| **核心先验 / 机制** | 无 HR-MSI 引导，纯空间双三次插值 | CMMI + SpatR + SpecR + 空间/光谱一阶梯度损失 | 空间物理梯度步 + 光谱 FP32 闭式解 + 多尺度 SE 近端去噪 |
| **参数量与显存（实测）** | 0 参数 / 极低 | `123.9K` 参数 / `162.4 MB` / `25.0s` | `179.8K` 参数 / `368.6 MB` / `51.9s` |
| **独立测试集精度（实测）** | `29.25 dB` / SAM `3.48°` | `32.96 dB` / SAM `2.74°` | **`38.20 dB`（+5.24 dB）** / SAM **`1.61°`（-41.1%）** |
| **跨退化核泛化能力** | 无参数可调 | 隐式绑定训练核，无法无重训适配 | 支持 `set_psf()` **零重训替换物理核**，失配场景即时回血 |
| **最适用场景与失效边界** | 仅作最低下界对照 | 算力/显存极度受限、退化核固定不变的端侧场景 | 已知或可估计退化核的科研/高精度场景；若 PSF/SRF 完全未知需升级盲融合 |

**高频工程避坑对照（❌ 常见踩坑 → ✅ 正确做法）**：
1. **数据划分顺序**：❌ 先滑窗切 Patch 再 `train_test_split` → ✅ 先按**独立场景（或无重叠地理区域）**划界，再在各自集合内切 Patch 与做几何增强。
2. **AMP 混合精度使用**：❌ 无脑全局 `autocast` 跑线性代数算子 → ✅ 卷积走 FP16，`torch.linalg.solve` / `fft` / 指标统计显式 `.float()` 隔离，并配合 `unscale_` 后再做 `clip_grad_norm_`。
3. **Checkpoint 与评测模式**：❌ 训练完直接拿最后一轮权重在 `model.train()` 下测测试集 → ✅ 独立验证集追踪最佳指标保存 `best_ckpt.pt`，测试前务必 `load_state_dict` + `model.eval()` + `@torch.no_grad()`。
4. **科研对比图口径**：❌ 各方法单独归一化伪彩色、残差图各用各的 `vmax` → ✅ 伪彩色共享 GT `2%~98%` 拉伸界，残差热力图共享全局 99.5% 分位数 `shared_vmax` 与感知均匀色图 `inferno`。

**前沿延展 / 课题创新伏笔**：本次实测验证了“物理闭式步 + 多尺度 CNN 去噪器”已大幅超越纯 CNN，但两个天花板依然清晰可见：① 局部卷积感受野难以直接建模整景图像的**长程非局部空间相关性与跨波段全局依赖**（自然引出下周 **Week 4 高光谱 Transformer**）；② 本实验仍假设测试时“已知或可替换 PSF/SRF”，一旦进入真实星载无真值、未知退化核场景，就必须迈向 **Week 7 盲融合与零样本融合**。

---

### 1.2 代码实践 / 实验现象

**实验目的**：完整实现并运行 [train_eval_pipeline.py](../hsi_msi_fusion/code/train_eval_pipeline.py)，在本地 GPU 上对 `Bicubic`、`SSR-Net`、`HQS-Unfolding` 做**多场景独立测试集公平对比**与 **PSF 失配（$\sigma: 1.2 \to 2.2$）压力测试**，并复用 [hsi_vis.py](../hsi_msi_fusion/code/hsi_vis.py) 生成 2×4 科研对比图。核心训练与 AMP 保护片段如下（完整 370 行工程脚本见仓库源码）：

```python
# 核心片段 1：HQS 光谱闭式步的 FP32 数值安全隔离（位于 HQSUnfoldingNet.forward）
R_f = self.R.float()
RtR = R_f.t() @ R_f
eyeB = torch.eye(self.B, device=Z.device, dtype=torch.float32)

for k in range(self.K):
    eta_k = F.softplus(self.eta[k])
    Z_sp = Z - eta_k * self.degrade.adjoint(self.degrade(Z) - Y, (H, W))

    # 强制 FP32 执行 torch.linalg.solve，避免 AMP FP16 下病态矩阵求逆 NaN
    mu_k = F.softplus(self.mu[k]).float() + 1e-3
    A_mat = RtR + mu_k * eyeB
    rhs = torch.einsum("bc,nchw->nbhw", R_f.t(), X.float()) + mu_k * Z_sp.float()
    Z_closed = torch.linalg.solve(
        A_mat.unsqueeze(0).expand(Z.shape[0], -1, -1),
        rhs.reshape(Z.shape[0], self.B, H * W),
    ).reshape(Z.shape[0], self.B, H, W).to(Z.dtype)

    Z = self.proxs[k](Z_closed)  # 多尺度 U-Net + SE 回到 FP16 卷积流

# 核心片段 2：AMP + 梯度裁剪 + 独立验证集 Checkpoint 保存（位于 train_model）
with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
    pred = model(Y, X)
    loss = loss_fn(pred, Z)
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
scaler.step(optimizer)
scaler.update()
```

**实际运行结果**（本地真实环境：`NVIDIA GeForce RTX 3060`、Python 3.13.9、PyTorch 2.13.0+cu126；24 景合成数据 `16 训 / 4 验 / 4 独立测试`，$128\times 128\times 31$，$r=4$，35 Epochs，AMP 开启；完整记录已同步写入 [ablation_log.md](../hsi_msi_fusion/experiments/ablation_log.md)）：

**表 1：同退化核（$\sigma=1.2$）多场景独立测试集跨场景评测结果**

| 模型 | 参数量 | 训练耗时 | 峰值显存 | `mPSNR` ↑ (dB) | `mSSIM` ↑ | `SAM` ↓ (°) | `ERGAS` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bicubic** | 0 | — | — | 29.25 | 0.7935 | 3.4757 | 3.0698 |
| **SSR-Net** | 123,885 | 25.04 s | 162.4 MB | 32.96 | 0.9121 | 2.7401 | 2.1081 |
| **HQS-Unfolding ($K=4$)** | 179,844 | 51.91 s | 368.6 MB | **38.20** | **0.9635** | **1.6130** | **1.2432** |

**表 2：跨 PSF 退化核失配压力测试（测试集切换为更宽模糊核 $\sigma=2.2$）**

| 测试设定 | `mPSNR` ↑ (dB) | `mSSIM` ↑ | `SAM` ↓ (°) | `ERGAS` ↓ | 关键观察 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Bicubic** | 29.43 | 0.7888 | 3.4317 | 2.9927 | 仅插值，空间细节全面丢失 |
| **SSR-Net（固定权重）** | 32.86 | 0.9078 | 2.8480 | 2.1367 | SAM 恶化 `+0.11°`，无法感知新 PSF |
| **HQS-Unfolding（沿用旧核 $\sigma=1.2$）** | 37.96 | 0.9601 | 1.7203 | 1.2946 | 退化核失配带来 `-0.24 dB` 掉点 |
| **HQS-Unfolding（零重训替换 $\sigma=2.2$）** | **38.04** | **0.9604** | **1.7119** | **1.2870** | 仅调用 `set_psf()` 即刻回升 `+0.08 dB`，全指标保持绝对领先 |

**科研级可视化对比面板（共享 GT 拉伸与统一色阶残差热力图）**：

![Day 18 多场景基准对比：Bicubic vs SSR-Net vs HQS-Unfolding](../hsi_msi_fusion/assets/2026-12-15_ssr_vs_unfolding.png)

- **肉眼可验证的三大视觉现象**：
  1. **高频斜向条纹与几何锐边**：上排红色 ROI 局部放大图中，`Bicubic` 严重糊化，`SSR-Net` 边缘仍有明显振铃/模糊，而 `HQS-Unfolding` 清晰还原了斜向条纹与红色旋转矩形锐边；
  2. **典型像素 `(52, 60)` 光谱曲线**：在 `540~600 nm` 波谷处，`SSR-Net`（蓝虚线）出现明显上漂，而 `HQS-Unfolding`（红点划线）几乎与 `GT`（黑实线）重合——直观印证了光谱闭式步对 `SAM`（`-41.1%`）的决定性贡献；
  3. **共享色阶残差热力图**：在统一 `[0, 0.085]` MAE 色阶下，平均误差从 `0.0196`（Bicubic）→ `0.0113`（SSR-Net）→ `0.0074`（HQS-Unfolding），边缘高亮残差大幅收敛。
- **实验边界**：本流水线采用端元线性混合生成的多场景合成数据，用于严格隔离变量并高效验证完整 PyTorch 工程链路；真实 CAVE / PaviaU 数据存在复杂阴影、非线性混合与传感器坏波段，将在 Week 5 开源仓库复现中无缝替换 `Dataset` 底座继续验证。
- 实验指标 / 对比图路径：`../hsi_msi_fusion/assets/2026-12-15_ssr_vs_unfolding.png`（完整流水线源码：`../hsi_msi_fusion/code/train_eval_pipeline.py`）。

---

#### 6. 交互式即时自测与费曼闭卷检验

```il-quiz
{
  "title": "Day 18 工程流水线与实测分析即时自测（点击作答）",
  "items": [
    {
      "q": "【工程避坑】在一张 128×128 高光谱图上滑窗切出 64×64 Patch 后随机按 8:2 划分训练/测试集，最核心的问题是什么？",
      "options": [
        "会导致 PyTorch DataLoader 无法使用 pin_memory 加速",
        "相邻 Patch 存在高达 50%~75% 的像素重叠，引发严重的空间数据泄漏与测试指标虚高",
        "会导致 mPSNR 无法计算"
      ],
      "answer": 1,
      "explain": "滑窗切块后再随机划分会让同一区域像素同时出现在训练集与测试集，模型靠死记邻域就能刷高分；必须先做场景级或地理区域级隔离再切 Patch。"
    },
    {
      "q": "【AMP 数值稳定】在开启混合精度 AMP 训练 HQS-Unfolding 时，为什么必须把光谱闭式求解 torch.linalg.solve 显式切回 FP32？",
      "options": [
        "因为 FP16 尾数仅 10-bit（ε≈9.77e-4），当矩阵条件数 κ 较大时线性求解舍入误差会被放大到 10% 以上甚至引发 NaN",
        "因为 FP32 的显存占用比 FP16 更低",
        "因为卷积层只能接收 FP32 输入"
      ],
      "answer": 0,
      "explain": "线性方程组相对误差上界约为 κ·2ε；FP16 精度比 FP32 低 8192 倍，在病态矩阵求逆下极易失真或梯度爆炸，而 31×31 矩阵切回 FP32 几乎零耗时开销。"
    },
    {
      "q": "【实验解读】在今日跨 PSF 退化核（σ 从 1.2 变为 2.2）压力测试中，为什么 HQS-Unfolding 能够“零重训”直接调用 set_psf() 提升精度，而 SSR-Net 不行？",
      "options": [
        "因为 HQS-Unfolding 的参数量比 SSR-Net 大 10 倍",
        "因为 HQS-Unfolding 在前向物理梯度步中显式解耦了空间退化算子 B*S 与近端先验网络，替换算子即可立即对齐新观测物理",
        "因为 SSR-Net 没有使用 CosineAnnealingLR 学习率调度"
      ],
      "answer": 1,
      "explain": "纯 CNN 把退化核隐式揉进卷积权重里无法解耦；模型驱动深度展开把物理算子 (B, S, R) 与图像先验显式分离，因此已知新核时可直接替换。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **防泄漏与公平评测**：如果审稿人质疑你的 HSI-MSI 融合实验存在“数据泄漏”或“对比图失真”，你会展示哪 4 条工程证据自证清白？
2. **AMP 混合精度底层机制**：不看笔记，讲清 `GradScaler` 的 `scale → unscale_ → clip_grad_norm_ → step → update` 顺序为什么不能颠倒，以及为什么 `torch.linalg.solve` 要强制 FP32？
3. **精度 vs 算力帕累托权衡**：结合今日实测数据（`HQS-Unfolding` 高出 `SSR-Net` 5.24 dB、但耗时 2.07×、显存 2.27×），在实际科研论文与工业端侧落地中，你会如何做选型取舍？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：① 场景级/地理划界隔离（训练集、验证集、测试集零像素重叠）；② 验证集选优保存 `best_ckpt.pt` 后在完全未见的独立测试集评测；③ 四大指标（`mPSNR / mSSIM / SAM / ERGAS`）同口径统一计算；④ 伪彩色共享 GT `2%~98%` 拉伸界、残差图共享全局 `shared_vmax` 与感知均匀色图 `inferno`。
2. **第 2 题要点**：`scale` 防 FP16 梯度下溢归零；必须在 `clip_grad_norm_` 之前 `unscale_`，否则裁剪的是被放大 65536 倍的梯度，导致有效梯度被过度压扁；`torch.linalg.solve` 误差上界 $\propto \kappa \cdot 2\epsilon_{\text{mach}}$，FP16 尾数仅 10-bit 极易数值失真或 NaN，切回 FP32 耗时微秒级且误差降至 $10^{-5}$ 量级。
3. **第 3 题要点**：科研高精度/已知退化核/跨核泛化场景优先选 `HQS-Unfolding`（用约 2× 显存换 +5.24 dB 与 -41% SAM，性价比极高）；若面向机载/端侧严格低延迟且传感器退化核恒定，则可用轻量化 `SSR-Net` 或将展开层数压缩至 $K=2$、或用知识蒸馏将深度展开的能力蒸馏给轻量 CNN。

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

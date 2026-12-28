---
date: 2026-12-28
week: Week 5
track: hsi-msi
secondaryTracks: [research-craft, nn-foundations]
type: study
topic: Day 31 - 训练工程与可复现消融实验设计（Controlled Ablation）
summary: 掌握确定性种子、Warmup+Cosine 与 EMA 数学机制、2D Hann 窗 Overlap-Add 无缝切块推理及控制变量消融表规范。
tags: [HSI-MSI, 训练工程, Overlap-Add, EMA, 消融实验]
hasCards: false
status: draft
---

# 2026-12-28｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **大图切块推理必须用 2D Hann 窗 Overlap-Add，硬切块与均匀重叠都会留下明显拼接缝**：在今日 $128\times 128\times 31$ 大图实测中，无重叠硬切块因 CNN 零填充边界畸变使 `mPSNR` 暴跌 **`-4.71 dB`**（`33.27 → 28.56 dB`）、接缝跳变误差暴涨 **`13.6×`**；即使 50% 均匀重叠平均仍损失 `-2.83 dB`；换用 **2D Hann 窗 Overlap-Add** 后直接恢复至 **`33.26 dB`**（距全图参考仅差 `0.01 dB`），接缝误差骤降 **`92.7%`**。
> 2. **Cosine Annealing 会把有效学习率积分减半，EMA 存在滞后窗 $\frac{1}{1-\beta}$**：Warmup + Cosine 在今日实测中将尾部 PSNR 抖动标准差压低了 **`5.6×`**（`0.1781 → 0.0315 dB`），但因为余弦曲线下面积仅为常数的 `50%`，在短步数预算下直接套用反而不如高常数 LR；EMA 亦需配合动态 warmup 衰减 $\beta_t = \min\bigl(\beta, \frac{1+t}{10+t}\bigr)$ 且只在接近收敛平台期才展现泛化收益。
> 3. **没有多种子统计的“+0.2 dB 涨点”大概率是随机噪声**：今日实验 C 在完全相同的网络与超参下，仅切换 3 个随机种子（`42 / 1024 / 2026`），`mPSNR` 就在 **`30.16 ~ 30.86 dB`** 之间自然波动（`30.59 ± 0.31 dB`，极差 `0.70 dB`）。顶会级消融实验必须做到**单变量隔离 + 固定数据/种子/总步数 + 多组统计校验**。

**知识锚点与权威来源**：

| 前置依赖 | 今日核心攻坚 | 后续演进衔接 | 一手权威来源 |
| :--- | :--- | :--- | :--- |
| [Day 5 基准数据集防泄漏切块](./2026-12-02-hsi-benchmark-datasets.md)；[Day 29 SOTA 复现审计](./2026-12-26-sota-repo-reproduction-guide.md)；[Day 30 损失函数与梯度平衡](./2026-12-27-hsi-loss-functions-grad-balance.md) | 确定性种子链、Warmup+Cosine LR 调度、EMA 权重平滑、2D Hann 窗 Overlap-Add 无缝推理与控制变量消融规范 | Day 32 动手改进核心模块并落地 `hsi_msi_fusion/experiments/` 完整消融表 | [PyTorch Reproducibility](https://pytorch.org/docs/stable/notes/reproducibility.html)；Loshchilov & Hutter (*ICLR* 2017, [SGDR](https://arxiv.org/abs/1608.03983))；Izmailov et al. (*UAI* 2018, [SWA](https://arxiv.org/abs/1803.05407))；Pineau et al. (*JMLR* 2021, [arXiv:2003.12206](https://arxiv.org/abs/2003.12206)) |

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [PyTorch Reproducibility 官方指南](https://pytorch.org/docs/stable/notes/reproducibility.html) | PyTorch Docs | 逐项核对 `manual_seed`、`cudnn.deterministic` 与 `DataLoader` `worker_init_fn` 确定性配置 |
| 必读 | [Improving Reproducibility in Machine Learning Research](https://arxiv.org/abs/2003.12206) | Pineau et al. / JMLR 2021 | NeurIPS 官方可复现性清单与科学消融实验设计的权威方法论总结 |
| 选读 | [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983) | Loshchilov & Hutter / ICLR 2017 | Cosine Annealing 学习率退火的数学形式与逃离尖锐极小值的实证分析 |
| 选读 | [Averaging Weights Leads to Wider Optima and Better Generalization](https://arxiv.org/abs/1803.05407) | Izmailov et al. / UAI 2018 | 从损失地形几何视角解释 SWA / EMA 权重平均为何能收敛到更平坦、泛化更好的极小值 |
| 选读 | [PyTorch `AveragedModel` 与 EMA 官方文档](https://pytorch.org/docs/stable/optim.html#weight-averaging-swa-and-ema) | PyTorch Docs | 查看内置 `AveragedModel` 与 `get_ema_multi_avg_fn` 的工程调用与 BN 统计量更新 |

</details>

---

#### 1. 问题动机与通俗直觉（Why & Intuition）

- **一句大白话类比**：
  - **Overlap-Add 切块推理**就像**拼接全景壁纸**——每张小块壁纸的四周边缘因为裁剪/卷积零填充都有“卷边畸变”。直接硬拼（Hard Tiling）会在接缝处留下刺眼的十字格网；简单 50% 重叠取平均（Uniform Overlap）相当于把好壁纸的中心和坏壁纸的卷边各算一半，接缝依然发灰；只有把每张壁纸做成“**中心实、边缘渐隐成透明**”（2D Hann 窗）再重叠归一化，才能让坏边缘权重归零、好中心无缝衔接。
  - **控制变量消融（Controlled Ablation）**就像**双盲药物临床试验**——如果你在测试新药的同时顺手给实验组换了更长的疗程、更贵的营养餐和不同的随机分组，就算实验组指标高了 0.5 dB，审稿人也根本无法判断到底是“新药有效”还是“营养餐起作用”。
- **量化失效反例（来自今日本地实测）**：
  1. **硬切块拼接缝崩塌**：在 [day31_training_eng_and_overlap_add.py](../hsi_msi_fusion/code/day31_training_eng_and_overlap_add.py) 实验 B 中，同一个训练好的 5 层 CNN（感受野 $11\times 11$）在 $128\times 128\times 31$ 大图上推理，全图直接推理为 **`33.27 dB`**，改用 $32\times 32$ 无重叠硬切块瞬间暴跌至 **`28.56 dB`**（**`-4.71 dB`**），接缝像素跳变误差 `SeamMAE` 从 `0.00486` 暴涨 **13.6 倍**至 `0.06615`！
  2. **单种子伪涨点陷阱**：在实验 C 中，同一份代码仅更换随机种子，`Seed 42` 为 `30.16 dB`，`Seed 1024` 为 `30.86 dB`——自然随机波动高达 **`0.70 dB`**！在顶会论文动辄以 `+0.15 ~ +0.30 dB` 分高下的 HSI-MSI 赛道，单种子跑一次就下结论极易把噪声当创新。

<div class="il-tabs" data-title="训练工程与可复现消融三大隐形杀手拆解">
<section data-tab="杀手 1：假固定随机种子">

- 只写一行 `torch.manual_seed(42)` 远远不够！常见 4 处漏网之鱼：
  1. Python 原生 `random` 与 `numpy.random`（切块随机坐标、随机翻转/旋转增强）；
  2. `DataLoader(num_workers > 0)` 中每个子进程默认继承相同或系统随机状态，必须配置 `worker_init_fn` 与 `generator`；
  3. GPU 上 `torch.backends.cudnn.benchmark = True` 会根据当前硬件耗时动态选不同卷积算法，引入非确定性；
  4. 多卡并行或非确定性原子加（如 `scatter_add` / 部分插值反向算子）。

</section>
<section data-tab="杀手 2：切块推理边界零填充畸变">

- 遥感星载 HSI（如 PaviaU `610×340`、Chikusei `2517×2335`）在显存受限时无法整图送入 Transformer/Unfolding 网络，必须切块推理。
- 设网络感受野半径为 $R_{\text{rf}}$（如 5 层 $3\times 3$ 卷积 $R_{\text{rf}}=5$）。在切块距离边缘 $< R_{\text{rf}}$ 的像素带内，卷积核会大量读入人为补的 **`0`（zero-padding）**，导致边缘像素亮度与光谱系统性偏低。
- **核心判据**：只要切块步长满足 `overlap >= 2 * R_rf` 且使用在边缘趋近于 0 的 **2D Hann / 高斯窗** 加权融合，边缘畸变像素的权重几乎被压制为 0，由相邻块的中心区域接管。

</section>
<section data-tab="杀手 3：偷换变量的“伪消融”">

- **经典反面教材**：Baseline 用论文默认 `lr=1e-4, 100 epochs, L2`；“Ours” 加了新模块的同时悄悄改成 `lr=3e-4 + Cosine + Charbonnier + EMA + 200 epochs`——这种对比在审稿人眼里叫 **Confounded Experiment（混杂实验）**，直接拒稿。
- **正确做法**：先把所有工程底座（种子、增强、优化器、LR 调度、损失口径）锁定为 **Strong Baseline (Model A)**，再按 **单因子递增（+Module 1 → +Module 2）** 或 **逐一剔除（Leave-One-Out）** 组织消融表，并同步汇报 `Params`、`FLOPs` 与多种子 `mean ± std`。

</section>
</div>

---

#### 2. 核心原理与完整推导（What & How）

##### 2.1 Warmup + Cosine Annealing 的精确表达式与“有效学习率积分”
设总迭代步数为 $T$，线性预热步数为 $T_w$，峰值学习率为 $\eta_{\max}$，最小学习率为 $\eta_{\min}$。第 $t \in [0, T]$ 步的学习率为：

$$
\eta(t) =
\begin{cases}
\eta_{\max}\cdot\dfrac{t + 1}{T_w}, & 0 \le t < T_w \quad (\text{Linear Warmup}) \\[10pt]
\eta_{\min} + \dfrac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\!\left(\pi\,\dfrac{t - T_w}{T - T_w}\right)\right), & T_w \le t \le T \quad (\text{Cosine Decay})
\end{cases}
$$

- **为什么前期必须 Linear Warmup？** 训练最初几十步权重处于随机初始化状态，Adam 的二阶矩估计 $v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$ 方差极大；直接上峰值学习率会把深层注意力/展开层瞬间推入病态局部区域，线性预热让 $v_t$ 先稳定再加速。
- **关键积分性质（解释实验 A 现象）**：忽略 $\eta_{\min}$ 与较短的 $T_w$，余弦退火全程的累计优化步长积分为：
  $$
  \int_{0}^{T} \frac{\eta_{\max}}{2}\left(1 + \cos\frac{\pi t}{T}\right)\,dt = \frac{\eta_{\max}}{2}\left[t + \frac{T}{\pi}\sin\frac{\pi t}{T}\right]_{0}^{T} = \mathbf{\frac{1}{2}\eta_{\max} T}
  $$
  **推论**：在相同总步数 $T$ 下，Cosine Annealing 的总优化积分只有 Constant LR 的 **一半**！因此当你把 Constant LR 换成 Cosine Annealing 时，通常需要适当调高 $\eta_{\max}$（例如 $1.5\times$）或保证足够总步数，才能在享受尾部低抖动的同时不损失收敛深度。

##### 2.2 EMA（指数移动平均）的展开权重、有效窗口与早期偏差修正
设第 $t$ 步实时模型参数为 $\theta_t$，EMA 影子参数为 $\tilde{\theta}_t$，衰减系数 $\beta \in (0, 1)$（常见 `0.99 ~ 0.999`）：

$$
\tilde{\theta}_t = \beta\,\tilde{\theta}_{t-1} + (1 - \beta)\,\theta_t = \beta^t \tilde{\theta}_0 + (1 - \beta)\sum_{k=1}^{t} \beta^{t-k}\theta_k
$$

计算该指数加权平均的**有效滞后步数（加权平均年龄）**：

$$
\mathbb{E}[\text{lag}] = (1 - \beta)\sum_{m=0}^{\infty} m\,\beta^m = \frac{\beta}{1 - \beta} \approx \frac{1}{1 - \beta}
$$

- 当 $\beta = 0.999$ 时，EMA 相当于对最近 **1000 步** 参数做平滑——若总训练仅 300 步，初始随机权重 $\tilde{\theta}_0$ 的残留占比仍高达 $0.999^{300} = \mathbf{74.1\%}$，直接导致模型“完全没训动”！
- **工程必配修复（Dynamic Decay Warmup）**：
  $$
  \beta_t = \min\!\left(\beta,\;\frac{1 + t}{10 + t}\right)
  $$
  在 $t=1$ 时 $\beta_1 = 0.18$（迅速甩掉随机初始化），随 $t$ 增大平滑过渡到目标 $\beta$。

##### 2.3 2D Hann 窗 Overlap-Add 的 COLA（恒定重叠相加）证明
设切块边长为 $P$，一维 Hann 窗定义为 $w[n] = \sin^2\!\left(\frac{\pi n}{P}\right) = \frac{1}{2}\left(1 - \cos\frac{2\pi n}{P}\right)$（$0 \le n < P$），二维可分离窗为：

$$
W(u, v) = w[u]\cdot w[v] \in [0, 1]^{P \times P}
$$

当步长 $S = P / 2$（**50% 重叠**）时，对任意非最外圈内部像素 $n$，相邻两个切块在该处的窗权重之和满足三角恒等式：

$$
w[n] + w\!\left[n - \frac{P}{2}\right] = \sin^2\!\left(\frac{\pi n}{P}\right) + \sin^2\!\left(\frac{\pi n}{P} - \frac{\pi}{2}\right) = \sin^2\!\left(\frac{\pi n}{P}\right) + \cos^2\!\left(\frac{\pi n}{P}\right) \equiv \mathbf{1}
$$

推广到二维四个相邻 50% 重叠块，权重和严格恒等于 $1 \times 1 = 1$（**2D COLA 性质**）！在任意重叠比与图像边界处，统一写成加权归一化 Overlap-Add 公式：

$$
\hat{Z}(y, x) = \frac{\sum_{k} W\!\left(y - y_k,\, x - x_k\right)\,\hat{Z}_k\!\left(y - y_k,\, x - x_k\right)}{\sum_{k} W\!\left(y - y_k,\, x - x_k\right) + \varepsilon}
$$

由于在切块边缘（$u \in \{0, P-1\}$）处 $W(u, v) \to 0$，受 CNN 零填充污染最严重的边缘预测自动获得近零权重，完全由覆盖该像素的相邻块中心区（$W \approx 1$）主导重建。

**核心符号与工程配置对照表**：

| 符号 / 配置项 | 典型取值 | 数学 / 工程含义 | 失效预警阈值 |
| :--- | :---: | :--- | :--- |
| $T_w / T$ | `5% ~ 10%` | Warmup 步数占总步数比例 | `0%` 易早期发散；`>30%` 浪费主衰减期 |
| $\beta$（EMA decay） | `0.99 ~ 0.999` | 权重平滑衰减率（有效窗 $\frac{1}{1-\beta}$） | 必须满足 $\frac{1}{1-\beta} \ll T$ |
| $P, S$（Patch / Stride） | $P=64, S=32$ | 切块大小与步长（须均为下采样比 $r$ 的整数倍） | 重叠 $P-S < 2R_{\text{rf}}$ 仍留残缝 |
| $\varepsilon$（窗底噪） | `1e-3` | 防止图像最外 4 个角点 $W=0$ 除零 | 不加 $\varepsilon$ 会导致最外 1 像素爆 `NaN` |

<details class="il-fold">
<summary>展开微型数值手算例：用 1D 切块（P=4, S=2）算通 Uniform vs Hann 窗如何消灭边缘畸变</summary>

设真实信号恒为 `1.0`，某 1D 卷积块在中心像素预测精准（`1.00`），但在最左/最右边缘因零填充偏低为 `0.70`：
- 块 1 覆盖位置 `[0, 1, 2, 3]`，预测 `[0.70, 1.00, 1.00, 0.70]`；
- 块 2 覆盖位置 `[2, 3, 4, 5]`，预测 `[0.70, 1.00, 1.00, 0.70]`。

观察接缝重叠位置 `x = 3`（块 1 的坏边缘 `0.70` vs 块 2 的好中心 `1.00`）：
1. **Hard Tiling（无重叠）**：直接取块 1 边缘 = **`0.70`**（误差 **`0.30`**，在 `x=3|4` 之间产生 `0.30` 断层！）。
2. **Uniform Overlap（50% 均值）**：$(0.70 + 1.00)/2 =$ **`0.85`**（误差仍有 **`0.15`**，坏边缘拉垮一半！）。
3. **Hann 窗 Overlap-Add**（`w = [0.001, 0.75, 0.75, 0.001]`，块 1 在 `x=3` 权重 `0.001`，块 2 在 `x=3` 权重 `0.75`）：
   $$
   \hat{z}[3] = \frac{0.001 \times 0.70 + 0.75 \times 1.00}{0.001 + 0.75} = \frac{0.7507}{0.751} = \mathbf{0.9996}
   $$
   误差从 `0.30` 骤降至 **`0.0004`**（下降 **750 倍**），接缝肉眼与指标彻底消失！

</details>

---

#### 3. 架构 / 算法流程全追踪与设计取舍（Pipeline & Design Choices）

<div class="il-stepper" data-title="顶会级可复现训练与消融实验标准流水线（5 步闭环）">
<section data-step="1. 确定性环境与配置快照">

- 调用 `seed_everything(seed)` 同步固定 `random / numpy / torch / cuda` 与 `DataLoader` `worker_init_fn`。
- 将完整超参（`seed / lr / batch_size / loss / patch / psf / srf / git_commit`）自动落盘为 `config.yaml`，确保 3 个月后仍能 100% 复现任意一行表格。

</section>
<section data-step="2. Warmup + Cosine 训练与梯度护栏">

- 前 $5\%$ 步线性 Warmup 稳定 Adam 二阶矩，随后按余弦曲线退火至 $\eta_{\min} = 0.02\eta_{\max}$。
- 每步反向传播后执行 `clip_grad_norm_(model.parameters(), 1.0)`，避免高频/光谱尖刺破坏权重轨迹。

</section>
<section data-step="3. EMA 影子权重同步与验证选优">

- 每次 `optimizer.step()` 后用动态衰减 $\beta_t = \min(\beta, \frac{1+t}{10+t})$ 更新 `ema_model`。
- 验证集定期同时记录 `raw_model` 与 `ema_model` 指标，保存最佳 Checkpoint 时明确标注权重来源，防止训练中途回退。

</section>
<section data-step="4. 2D Hann 窗 Overlap-Add 全分辨率推理">

- 切块前断言 `patch_size % ratio == 0` 且 `stride % ratio == 0`，保证 LR-HSI 与 HR-MSI 切块空间坐标严格像素对齐。
- 对不能整除大图尺寸的右侧/底侧边界，自动追加对齐末端的补块（`H - patch_size`），最后除以累计窗权重图 `weight_acc`。

</section>
<section data-step="5. 控制变量消融表与多种子核验">

- 先锁定 Strong Baseline（Model A），再逐项叠加或剔除单一模块（Model B / C / D），严格保持数据划分、总迭代步数、评测口径一致。
- 关键主对比与核心消融至少跑 3 个种子汇报 `mean ± std`，同时附上 `Params (M)` 与 `FLOPs (G)`，杜绝“靠加参数量硬涨点”的质疑。

</section>
</div>

**关键设计取舍（Design Choices）**：
1. **为什么 2D Hann 窗要额外加 `1e-3` 底噪（`hann_window + 1e-3`）？**
   - `torch.hann_window(P, periodic=False)` 的首尾元素严格为 `0.0`。对于图像内部接缝这毫无问题（相邻块权重为 `1.0`），但对于整张大图的**最外圈四条边与四个角点**，没有任何相邻块覆盖，若不加 `1e-3` 底噪，分母 `weight_acc` 将严格等于 `0`，导致最外 1 圈像素直接爆出 `NaN` 或被归零！
2. **为什么步长 $S$ 和切块大小 $P$ 必须同时是空间下采样倍率 $r$ 的整数倍？**
   - 在 HSI-MSI 融合中，HR-MSI 切块坐标 `[top : top+P]` 必须精确对应 LR-HSI 的 `[top//r : (top+P)//r]`。如果 `top` 或 `P` 不是 $r$ 的整数倍，LR-HSI 切块就会出现 **亚像素相位错位**（相当于人为引入未配准误差），哪怕用 Hann 窗也救不回来。

---

#### 4. 动态参数直觉实验（交互滑块沙盒）

```il-sim
{
  "title": "Warmup+Cosine 学习率曲线与 EMA 有效平滑窗交互沙盒",
  "subtitle": "调节 Warmup 占比、EMA 衰减 β 与总步数 T，实时观察学习率衰减轨迹、EMA 滞后步数与初始权重残留",
  "params": [
    { "id": "warm", "label": "Warmup 占比 (%)", "min": 2, "max": 25, "step": 1, "value": 8 },
    { "id": "beta", "label": "EMA 衰减系数 β", "min": 0.90, "max": 0.999, "step": 0.003, "value": 0.985 },
    { "id": "steps", "label": "总训练步数 T (×100)", "min": 2, "max": 20, "step": 1, "value": 5 }
  ],
  "metrics": [
    { "label": "EMA 有效平滑窗口 1/(1-β)", "expr": "1 / (1 - beta)", "precision": 1, "highlight": true },
    { "label": "窗口占总步数比 (%)", "expr": "100 / ((1 - beta) * steps * 100)", "precision": 1 },
    { "label": "无修正初始权重残留 β^T (%)", "expr": "100 * (beta ^ (steps * 100))", "precision": 2 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "训练进度 x (%)",
    "yLabel": "归一化学习率 η(x) / η_max",
    "xMin": 0,
    "xMax": 100,
    "steps": 50,
    "yMin": 0,
    "yMax": 1.1,
    "series": [
      { "label": "Warmup + Cosine LR", "expr": "min(x / warm, 0.02 + 0.98 * 0.5 * (1 + cos(pi * max(0, x - warm) / (100 - warm))))", "color": "#6366f1" },
      { "label": "Constant LR (1.0)", "expr": "1.0", "color": "#f59e0b" }
    ]
  },
  "insights": [
    { "when": "1 / ((1 - beta) * steps * 100) > 0.35", "text": "EMA 过度滞后警告：有效平滑窗已超过总步数的 35%，在短预算训练中 EMA 权重会严重落后于实时权重，请调小 β 或增大总步数 T！" },
    { "when": "warm >= 20", "text": "Warmup 占比偏高（>=20%），主余弦衰减阶段被压缩，适合极大 batch 或深层 Transformer，小网络建议控制在 5%~10%。" },
    { "when": "warm < 20", "text": "健康工作区：Warmup 稳住早期 Adam 二阶矩，Cosine 压低尾部抖动，且 EMA 有效窗远小于总训练步数。" }
  ]
}
```

---

#### 5. 决策级横向对比、工程避坑与前沿伏笔

| 对比维度 | Hard Tiling（硬切块） | Uniform Overlap（均值重叠） | 2D Hann OLA（推荐） | 整图直接推理（Full-Image） |
| :--- | :--- | :--- | :--- | :--- |
| **显存开销（相对整图）** | 极低（$P^2 / HW$） | 极低（$P^2 / HW$） | 极低（$P^2 / HW$） | 极高（大图易 OOM） |
| **推理耗时倍率（50% 重叠）** | `1.0×` | `~3.0–4.0×` | `~3.0–4.0×` | `1.0×`（最快） |
| **拼接缝误差（实测 SeamMAE）** | 极差（`0.06615`，`13.6×`） | 较差（`0.03387`，`7.0×`） | **极佳（`0.00485`，`1.00×`）** | 理论下界（`0.00486`） |
| **最适用场景判据** | **严禁用于论文出图与指标评测** | 仅用于粗略快速调试 | **所有大尺寸遥感图（PaviaU/Chikusei/星载）默认标配** | 显存充足的小图（如 CAVE `512×512`） |

**标准顶会控制变量消融表模板（明天 Day 32 直接复用）**：

| 变体编号 | 基础骨架 | 改进 A（如注意力） | 改进 B（如光谱损失） | `Params (M)` | `FLOPs (G)` | `mPSNR (dB)` ↑ | `SAM (deg)` ↓ | `ERGAS` ↓ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A（Baseline）** | ✓ | ✗ | ✗ | — | — | `mean ± std` | `mean ± std` | `mean ± std` |
| **Model B（+A）** | ✓ | ✓ | ✗ | — | — | `mean ± std` | `mean ± std` | `mean ± std` |
| **Model C（+B）** | ✓ | ✗ | ✓ | — | — | `mean ± std` | `mean ± std` | `mean ± std` |
| **Model D（Ours Full）** | ✓ | ✓ | ✓ | — | — | **`mean ± std`** | **`mean ± std`** | **`mean ± std`** |

**高频工程避坑对照（❌ 常见踩坑 → ✅ 正确做法）**：
1. **短步数强上大 decay EMA**：❌ 总共只训 200~300 步就设 `decay=0.999` 且无动态 warmup → ✅ 按总步数反推有效窗，保证 $\frac{1}{1-\beta} \le 0.1 T$，且必加 $\beta_t = \min(\beta, \frac{1+t}{10+t})$。
2. **切块步长未对齐下采样倍率 $r$**：❌ 在 $r=4$ 任务中设 `patch=50, stride=25` → ✅ 强制断言 `patch % r == 0` 且 `stride % r == 0`（如 `patch=64, stride=32`），避免 LR-HSI 切块发生亚像素相位错位。
3. **验证阶段忘关 `model.eval()` 或混用 `raw` 与 `ema` 权重**：❌ 训练脚本里保存了 `raw` 权重却在日志里打印 `ema` 指标，或含 BatchNorm/Dropout 层未切 `.eval()` → ✅ 统一封装 `evaluate(net)` 强制 `net.eval()` + `torch.no_grad()`，保存权重时显式存 `{"model": ..., "ema": ..., "config": ...}`。
4. **单种子挑最好结果写进消融表**：❌ Baseline 跑一次取平均，Ours 换 3 个种子挑最高一次 → ✅ 主表与关键消融固定同一组 3 种子（如 `42 / 1024 / 2026`），汇报 `mean ± std`；若提升幅度小于 $1\sigma$，诚实判定为“无显著差异”。

**前沿延展 / 课题创新伏笔**：今日把“随机种子、学习率调度、EMA、2D Hann 无缝切块、控制变量消融表”五大工程底座全部封板，明天（**Day 32**）即可把这套标准流水线真正跑起来——在基线模型上做一次严谨的模块/损失改进，并把指标与残差热力图正式沉淀进 `hsi_msi_fusion/experiments/`。

---

### 1.2 代码实践 / 实验现象

**实验目的**：通过独立脚本 [day31_training_eng_and_overlap_add.py](../hsi_msi_fusion/code/day31_training_eng_and_overlap_add.py) 在本地实测三项关键工程机制——① 4 种 LR/EMA 配置的收敛精度与尾部抖动；② $128\times 128\times 31$ 大图下硬切块 vs 均值重叠 vs 2D Hann 窗 Overlap-Add 的接缝误差量化；③ 3 个随机种子的自然方差范围。

核心 2D Hann 窗 Overlap-Add 推理实现（完整脚本见 `hsi_msi_fusion/code/day31_training_eng_and_overlap_add.py`）：

```python
def make_2d_window(patch_size: int, mode: str = "hann") -> torch.Tensor:
    if mode == "uniform":
        return torch.ones((1, 1, patch_size, patch_size), dtype=torch.float32)
    # 1e-3 底噪确保图像最外圈像素不会出现 0/0 除零
    w1d = torch.hann_window(patch_size, periodic=False) + 1e-3
    return torch.outer(w1d, w1d).view(1, 1, patch_size, patch_size)

@torch.no_grad()
def tiled_inference(model, y_lr, x_msi, ratio=4, patch_size=32, stride=16, window_mode="hann"):
    assert patch_size % ratio == 0 and stride % ratio == 0
    N, B, _, _ = y_lr.shape
    H, W = x_msi.shape[-2:]
    out = torch.zeros((N, B, H, W), dtype=y_lr.dtype)
    weight_acc = torch.zeros((1, 1, H, W), dtype=y_lr.dtype)
    win = make_2d_window(patch_size, mode=window_mode)

    ys = list(range(0, H - patch_size + 1, stride))
    if ys[-1] != H - patch_size: ys.append(H - patch_size)
    xs = list(range(0, W - patch_size + 1, stride))
    if xs[-1] != W - patch_size: xs.append(W - patch_size)

    for top in ys:
        for left in xs:
            yp = y_lr[:, :, top // ratio : (top + patch_size) // ratio, left // ratio : (left + patch_size) // ratio]
            xp = x_msi[:, :, top : top + patch_size, left : left + patch_size]
            out[:, :, top : top + patch_size, left : left + patch_size] += model(yp, xp) * win
            weight_acc[:, :, top : top + patch_size, left : left + patch_size] += win
    return out / weight_acc.clamp(min=1e-8)
```

**实际运行结果**（本地 Conda `thesis_baseline` 环境，CPU 实测）：

#### 实验 A：学习率调度与 EMA 权重平滑对比（Mini-batch=2, 240 步, Seed=42）

| 训练配置 | `mPSNR (dB)` ↑ | `SAM (deg)` ↓ | `ERGAS` ↓ | 尾部 PSNR 抖动 (`std`) ↓ | 现象解读 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `1. Constant LR (无调度)` | `32.04` | `2.320` | `2.438` | `0.1781` | 有效 LR 积分最大，但尾部震荡剧烈 |
| `2. StepLR (每 80 步 ×0.5)` | `30.59` | `2.703` | `2.800` | `0.1863` | 阶梯式衰减仍保留较大尾部方差 |
| `3. Warmup + Cosine` | `30.26` | `2.823` | `2.854` | **`0.0315`** | **尾部抖动暴降 `5.6×`**；因总步数短且积分减半，收敛尚浅 |
| `4. Warmup + Cosine + EMA` | `30.16` | `2.848` | `2.877` | `0.0753` | 未达收敛平台期时 EMA 滞后 `~25` 步，验证了“长步数再用 EMA” |

#### 实验 B：$128\times 128\times 31$ 大图切块推理拼接缝对比（`patch=32`，量化 `SeamMAE`）

| 推理切块策略 | `mPSNR (dB)` ↑ | `SAM (deg)` ↓ | 接缝跳变误差 `SeamMAE` ↓ | 相对硬切块改善 |
| :--- | :---: | :---: | :---: | :--- |
| `1. Full-Image (无切块参考)` | `33.27` | `2.214` | `0.004863` | 理论参考上界 |
| `2. Hard Tiling (stride=32, 0%)` | **`28.56`** | `3.296` | **`0.066150`** | 接缝误差暴涨 `13.6×`，暴跌 `-4.71 dB` |
| `3. Uniform Overlap (stride=16)` | `30.44` | `2.963` | `0.033871` | 边缘污染仍占 50%，仅恢复部分精度 |
| `4. 2D Hann OLA (stride=16, 推荐)` | **`33.26`** | **`2.215`** | **`0.004852`** | **`+4.70 dB`，接缝误差骤降 `92.7%`，几乎追平全图！** |

#### 实验 C：3 个随机种子（`42 / 1024 / 2026`）重复训练统计

| 随机种子 | `mPSNR (dB)` ↑ | `SAM (deg)` ↓ | `ERGAS` ↓ |
| :---: | :---: | :---: | :---: |
| `Seed 42` | `30.16` | `2.848` | `2.877` |
| `Seed 1024` | `30.86` | `2.441` | `2.602` |
| `Seed 2026` | `30.76` | `2.679` | `2.756` |
| **`3-Seed 统计 (mean ± std)`** | **`30.59 ± 0.31`** | **`2.656 ± 0.167`** | **`2.745 ± 0.112`** |

- **实验边界**：实验 A 故意限制在 240 步短预算以暴露余弦积分减半与 EMA 滞后效应，在数千至数万步的真实 CAVE/PaviaU 完整训练中，Warmup + Cosine + EMA 通常同时带来更高的峰值 PSNR 与更低验证波动；实验 B 针对标准 2D 卷积零填充网络，对于带全局空间自注意力（Global Attention）的模型，切块推理还会损失跨块长程上下文，需适当增大 `patch_size`。

---

#### 6. 交互式即时自测与费曼闭卷检验

```il-quiz
{
  "title": "今日核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "【直觉辨析】在 50% 重叠大图切块推理中，为什么 2D Hann 窗 Overlap-Add 能把接缝误差压低 92.7%，而 50% 均匀平均（Uniform Overlap）却仍然留有明显拼接缝？",
      "options": [
        "因为 Hann 窗运行速度比均匀平均快 10 倍",
        "因为切块边缘受卷积零填充污染严重，均匀平均让坏边缘占 50% 权重；Hann 窗在切块边缘权重趋近 0、中心趋近 1，自动由相邻块中心接管边缘像素",
        "因为 Hann 窗会在推理时自动微调网络卷积权重"
      ],
      "answer": 1,
      "explain": "卷积网络零填充导致切块外圈预测畸变；Uniform Overlap 仍给畸变边缘 50% 权重，而 2D Hann 窗满足 COLA 性质且边缘权重趋近 0，彻底屏蔽了边缘畸变。"
    },
    {
      "q": "【公式/维度】在 r=4 的 HSI-MSI 融合任务中，若对 128×128 大图做 Overlap-Add 切块推理，下列哪组 (patch_size, stride) 配置是严格合法且满足 50% 2D COLA 条件的？",
      "options": [
        "patch_size = 32, stride = 16",
        "patch_size = 30, stride = 15",
        "patch_size = 32, stride = 18"
      ],
      "answer": 0,
      "explain": "patch_size 与 stride 都必须是下采样比 r=4 的整数倍（32、16 均能被 4 整除），且 stride = patch_size / 2 满足 50% 重叠的 Hann 窗 COLA 恒定叠加性质。"
    },
    {
      "q": "【工程踩坑】你的基线模型在 3 个随机种子下的测试集 mPSNR 为 30.59 ± 0.31 dB，改完新模块后仅用单个种子跑了一次得到 30.72 dB，最严谨的科研结论是？",
      "options": [
        "新模块带来 +0.13 dB 稳定提升，可以直接写进论文主表",
        "+0.13 dB 远小于单倍随机标准差（0.31 dB），属于噪声区间内，必须用相同的 3 个随机种子复测并检查均值提升是否具有统计显著性",
        "把学习率调高 2 倍再换一个随机种子刷到 31.0 dB 即可"
      ],
      "answer": 1,
      "explain": "单种子 +0.13 dB 落在 ±0.31 dB 随机波动内，无法区分真实增益与随机噪声；科学消融必须固定同组多种子重复测试并汇报 mean ± std。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **通俗直觉**：请用自己的话解释，为什么在固定总步数很短时，把 Constant LR 换成 Warmup + Cosine + EMA，最终 PSNR 反而可能暂时偏低？这说明工程调参时该怎么配合使用它们？
2. **公式 / 机制推导**：不看笔记，写出 2D Hann 窗 Overlap-Add 的归一化公式，说明 50% 重叠下的 COLA 三角恒等式，以及为什么窗函数必须加上 `1e-3` 微小底噪。
3. **边界与工程权衡**：如果要把明天的模块改进写进论文消融表，你会锁定哪些变量、变化哪些变量，以及如何用 3 种子结果向审稿人证明涨点不是偶然？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：Cosine Annealing 曲线下面积只有 Constant LR 的 `50%`（有效优化积分减半），而 EMA 具有约 $\frac{1}{1-\beta}$ 步的滞后窗口；短步数欠收敛时二者会放大欠拟合。工程上应保证充足总步数（进入平台期）、配合动态 EMA warmup $\beta_t=\min(\beta,\frac{1+t}{10+t})$，必要时略微抬高峰值 $\eta_{\max}$。
2. **第 2 题要点**：$\hat{Z}=\frac{\sum_k W_k \hat{Z}_k}{\sum_k W_k + \varepsilon}$；50% 重叠时相邻 1D Hann 窗满足 $\sin^2(\theta)+\cos^2(\theta)\equiv 1$（2D 可分离乘积亦恒为 1）；加 `1e-3` 底噪是为了防止整张大图像素最外圈/四角没有任何相邻块覆盖时分母为 0 产生 `NaN`。
3. **第 3 题要点**：严格锁定数据划分、随机种子集、总迭代步数、优化器、学习率调度、基础损失与评测口径（`MAX`/指标脚本）；每次仅增减 1 个模块并同步列出 `Params/FLOPs`；以相同 3 种子汇报 `mean ± std`，确保真实增益超出随机噪声方差并配残差热力图佐证。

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

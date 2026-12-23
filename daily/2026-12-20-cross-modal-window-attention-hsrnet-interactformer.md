---
date: 2026-12-20
week: Week 4
track: hsi-msi
secondaryTracks: [dl-math, nn-foundations]
type: study
topic: Day 23 - 跨模态交叉注意力融合：HSR-Net 与 Interactformer
summary: 拆解 HR-MSI 作 Query 跨模态交叉注意力、Swin 移位窗口防泄漏掩码与 CNN-Transformer 混合分支互补机制。
tags: [HSI-MSI, Cross-Attention, Window Attention, Interactformer, HSR-Net]
hasCards: false
status: draft
---

# 2026-12-20｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **Query 方向决定融合边缘是“刀切”还是“发糊”**：在跨模态交叉注意力中，必须用**空间清晰的 HR-MSI 生成 Query（$Q$）**、用**光谱丰富的 LR-HSI 生成 Key/Value（$K, V$）**——让高分空间结构主动去检索同材质的光谱特征；若反向用模糊 LR-HSI 作 Query，边界跳变锐度直接腰斩（实测 `6.456 → 3.226`）。
> 2. **局部窗口 + 循环移位掩码 = 线性复杂度下的全图交互**：将 $H\times W$ 划分为互不重叠的 $M\times M$ 局部窗口，可将空间交叉注意力复杂度从 $O((HW)^2 C)$ 压到线性 $O(HW M^2 C)$（`64×64, M=8` 时算力暴降 **64 倍**、实测提速 **30.6 倍**）；相邻两层交替使用 `W-MSA` 与 `SW-MSA`（循环移位 `M/2` + 9 区域防跨边界泄漏掩码），即可零额外 MACs 打通跨窗信息流。
> 3. **CNN 与 Transformer 不是替代关系，而是高低频互补**：纯 Transformer 在高频尖锐边缘（屋顶折角、细小道路）归纳偏置较弱，而纯 CNN 缺乏大尺度非局部自相似检索能力；`Interactformer` 式**双分支并行交互（局部 CNN 分支 + 窗口 Transformer 分支）**通过跨分支特征调制实现了“局部锐度 + 全局纹理”的双赢。

**知识锚点与权威来源**：

| 前置依赖 | 今日核心攻坚 | 后续演进衔接 | 一手权威来源 |
| :--- | :--- | :--- | :--- |
| [Day 22 高光谱 Transformer：空间 vs 光谱自注意力](./2026-12-19-hsi-transformer-spatial-vs-spectral-attention.md)；[Day 15 CNN 双流融合](./2026-12-12-restfnet-ssrnet-cnn.md) | 跨模态交叉注意力（HR-MSI 引导 LR-HSI）、Swin 移位窗口（W-MSA / SW-MSA）防泄漏掩码、CNN-Transformer 混合双分支互补机制 | Day 24 频域与小波双域视角（FFT / DWT Dual-Domain Fusion）；Day 25 CNN vs Unfolding vs Transformer 显存延迟实测 | Liu et al. (*ICCV* 2021) *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*；Hu et al. (*IEEE TGRS* 2022) *HSRnet*；Liu et al. (*IEEE TGRS* 2022) *Interactformer: Interactive Transformer and CNN for Hyperspectral Image Super-Resolution* |

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Mixed-Attention-for-HSI-SR（Interactformer 作者仓库）](https://github.com/LYT-max/Mixed-Attention-for-HSI-SR) | Liu et al. / GitHub | IEEE TGRS 2022 混合注意力与 CNN-Transformer 交互实现 |
| 必读 | [HyperTransformer 官方源码](https://github.com/wgcban/HyperTransformer) | CVPR / GitHub | 参考跨模态纹理与光谱特征融合的交叉注意力机制 |
| 选读 | [MIMO-SST 空间-光谱 Transformer 仓库](https://github.com/Freelancefangjian/MIMO-SST) | IEEE TGRS / GitHub | 对照多输入多输出跨模态注意力与多尺度融合 |
| 选读 | [Hyperspectral-Image-Super-Resolution-Benchmark](https://github.com/junjun-jiang/Hyperspectral-Image-Super-Resolution-Benchmark) | Junjun Jiang / GitHub | 检索近三年窗口注意力与交叉注意力融合代表作 |
| 选读 | [MST++ 官方源码](https://github.com/caiyuanhao1998/MST-plus-plus) | Cai et al. / GitHub | 对比纯光谱注意力与空间-光谱联合注意力的取舍 |

</details>

---

#### 1. 问题动机与通俗直觉（Why & Intuition）

- **一句大白话类比**：把 HSI-MSI 融合想象成**给一张极清晰的黑白建筑线稿（HR-MSI）上精准的 31 色油画颜料（LR-HSI）**。
  - **早期直接拼接（Concat + Self-Attention）**像是把线稿和晕染开的水彩纸叠在一起揉成一团再修图，高频线条容易被模糊水彩带偏；
  - **跨模态交叉注意力（HR-MSI 作 Query，LR-HSI 作 Key/Value）**则是**左手拿着清晰线稿上的每一个精准像素（Query）**，问右手模糊但色彩丰富的颜料库（Key）：“我这里是一块清晰的水泥屋顶边界，请去你周围找到最像水泥屋顶的纯净像素，把它的 31 波段精准颜色（Value）借给我！”——**清晰结构指挥检索，丰富光谱提供内容**。
- **量化失效反例（两类常见设计失误的直接代价）**：
  1. **Query 方向写反**：在下方 1D 阶跃边缘（真值跳变 `8.0`）实测中，**HR-MSI 作 Query** 保持了 `6.456` 的清晰边界跳变（MAE=`0.772`），而把方向写反成 **LR-HSI 作 Query** 后，模糊边界向两侧泄漏，跳变锐度直接腰斩至 **`3.226`**（MAE 恶化至 `1.283`）；
  2. **只做非移位窗口（No-Shift Window）**：在 `16×16` 特征图上划分 $8\times 8$ 窗口，左上窗口边界像素 `(7,7)` 注入强脉冲信号，相邻右下窗口紧挨着的像素 `(8,8)` 在 `shift=0` 时响应严格为 **`0.000000`**——窗口接缝像一堵不透风的墙，叠再多层也无法跨窗传递信息！

<div class="il-tabs" data-title="跨模态融合与窗口注意力三大关键辨析">
<section data-tab="辨析 1：为何 HR-MSI 必须做 Query？">

- **数学本质**：交叉注意力输出的第 $i$ 行是所有 Value 的加权平均：$O_i = \sum_j \alpha_{i,j} V_j$，其中权重 $\alpha_{i,j}$ 由 $Q_i$ 与 $K_j$ 的相似度决定。
- **物理因果**：输出图第 $i$ 个像素的**空间归属（属于屋顶还是草地）**必须由空间分辨率最高、无模糊污染的 HR-MSI 决定。因此 $Q_i$ 来自 HR-MSI 才能确保“屋顶边界像素只去聚合纯净屋顶的 HSI 光谱”，而 $V_j$ 来自 LR-HSI 才能确保输出携带完整的 $B$ 波段光谱信息。

</section>
<section data-tab="辨析 2：为什么循环移位 (roll) 必须配防泄漏 Mask？">

- **直觉坑**：为了打破 $M\times M$ 固定窗口的隔绝，Swin 提出将特征图向左上循环平移 `(-M/2, -M/2)` 再划分窗口。但 `torch.roll` 会把图像**最左边和最上边的像素绕回最右边和最下边**！
- **后果与解法**：若不加掩码，右下角新窗口里会混入原本相隔十万八千里的“最左边缘 + 最上边缘 + 右下角”四块不相邻区域，强行做注意力会引入严重伪影。通过构造 9 区域编号图生成 `attn_mask`（同区域填 `0`，跨区域填 `-100`），经 Softmax 后跨区域权重严格归零，既打通相邻窗口又杜绝环绕污染。

</section>
<section data-tab="辨析 3：CNN 分支与 Transformer 分支如何互补？">

- **高频 vs 低频谱偏置（Spectral Bias）**：研究表明，多头自注意力本质上是加权平均，天然偏向**低通滤波（Low-pass）**，擅长整合大范围长程纹理与全局结构，但容易平滑掉 1~2 像素宽的极细边缘；而 $3\times 3$ 卷积天然具备局部差分能力，擅长捕捉**高频边缘（High-pass）**。
- **Interactformer 思路**：用 **CNN 分支提取局部高频边缘**、**Transformer 分支提取长程全局上下文**，在每个阶段通过特征门控/拼接双向交互，比单纯把 CNN 和 Transformer 首尾串行堆叠更具表现力。

</section>
</div>

---

#### 2. 核心原理与完整推导（What & How）

##### 2.1 跨模态局部窗口交叉注意力（Window Cross-Attention）形式化推导
设经过浅层特征对齐后的 HR-MSI 特征为 $\mathcal{F}_M \in \mathbb{R}^{H\times W\times C}$，上采样后的 LR-HSI 特征为 $\mathcal{F}_H \in \mathbb{R}^{H\times W\times C}$。将其划分为 $N_w = \frac{H}{M}\times \frac{W}{M}$ 个互不重叠的 $M\times M$ 局部窗口，对每个窗口 $w \in \{1,\dots,N_w\}$ 内的 $M^2$ 个像素展开为矩阵 $X_M^{(w)}, X_H^{(w)} \in \mathbb{R}^{M^2 \times C}$：

$$
Q^{(w)} = \underbrace{X_M^{(w)}}_{\text{清晰 HR-MSI}} W_Q,\qquad K^{(w)} = \underbrace{X_H^{(w)}}_{\text{LR-HSI}} W_K,\qquad V^{(w)} = \underbrace{X_H^{(w)}}_{\text{LR-HSI}} W_V
$$

对每个头 $j \in \{1,\dots,h\}$（单头维 $d = C/h$），引入相对位置偏置 $B_{\text{rel}} \in \mathbb{R}^{M^2 \times M^2}$ 与循环移位防泄漏掩码 $\mathcal{M}^{(w)} \in \{0, -\infty\}^{M^2 \times M^2}$：

$$
\operatorname{CrossAttn}_j^{(w)} = \operatorname{Softmax}\!\left(\frac{Q_j^{(w)} (K_j^{(w)})^\top}{\sqrt{d}} + B_{\text{rel}} + \mathcal{M}^{(w)}\right) V_j^{(w)} \in \mathbb{R}^{M^2 \times d}
$$

##### 2.2 复杂度推导：全局交叉注意力 vs 局部窗口交叉注意力
记总像素数 $N = HW$，窗口数 $N_w = N / M^2$，每窗像素数 $M^2$：
- **全局空间交叉注意力（$M = H$）**：
  $$
  \operatorname{MACs}_{\text{Global}} = 2 N^2 C = 2(HW)^2 C, \qquad \operatorname{Mem}_{\text{Global-Attn}} = h N^2
  $$
- **局部/移位窗口交叉注意力（窗口边长 $M$）**：
  每个窗口内算 $2 (M^2)^2 C = 2 M^4 C$ 次乘加，乘以窗口总数 $N / M^2$：
  $$
  \operatorname{MACs}_{\text{Window}} = \frac{N}{M^2} \cdot 2 M^4 C = \mathbf{2 N M^2 C = 2 HW M^2 C}, \qquad \operatorname{Mem}_{\text{Window-Attn}} = \frac{N}{M^2}\cdot h M^4 = \mathbf{h N M^2}
  $$
- **复杂度压缩比**：
  $$
  \frac{\operatorname{MACs}_{\text{Global}}}{\operatorname{MACs}_{\text{Window}}} = \frac{\operatorname{Mem}_{\text{Global-Attn}}}{\operatorname{Mem}_{\text{Window-Attn}}} = \mathbf{\frac{HW}{M^2}}
  $$
  - 例如在 `64×64` 上采用 `M=8`，算力与注意力显存直接压缩为全局的 $\frac{64}{4096} = \mathbf{1/64}$；在 `256×256` 上采用 `M=8`，压缩比飙升至 **1,024 倍**！
  - **有效感受野扩展**：单层 `W-MSA` 感受野为 $M\times M$；连续交替 $L$ 层（`W-MSA + SW-MSA`）后，跨窗信息沿横纵方向每层扩展 $M/2$ 像素，理论有效感受野边长随层数线性增长为 $M + (L-1)\frac{M}{2}$。

**核心符号、维度与工程含义对照表**：

| 符号（本仓库统一） | 维度 / 形状 | 物理或工程含义 |
| :--- | :---: | :--- |
| $Q^{(w)}$ | $[B\cdot N_w,\, h,\, M^2,\, d]$ | 由 HR-MSI 生成的窗口查询张量（主导清晰空间结构检索） |
| $K^{(w)}, V^{(w)}$ | $[B\cdot N_w,\, h,\, M^2,\, d]$ | 由 LR-HSI 生成的窗口键/值张量（提供高光谱特征库） |
| $\mathcal{M}^{(w)}$ | $[N_w,\, M^2,\, M^2]$ | 移位窗口防环绕泄漏掩码（`0` 允许，`-100` 屏蔽，应缓存为 `register_buffer`） |
| $B_{\text{rel}}$ | $[h,\, M^2,\, M^2]$ | 2D 相对位置偏置表（从 $(2M-1)\times(2M-1)$ 参数表索引） |
| `shift_size` | 标量（通常 $0$ 或 $\lfloor M/2 \rfloor$） | 相邻层交替切换，打破固定窗口边界割裂 |

<details class="il-fold">
<summary>展开微型数值手算例：为什么 HR-MSI 作 Query 比 LR-HSI 作 Query 边界锐度高 2 倍？</summary>

考虑一维 4 像素跨边界切片（像素 1、2 属于左区水泥，像素 3、4 属于右区草地）：
- **清晰 HR-MSI 特征**：$m_1 = [1,0],\; m_2 = [1,0],\; m_3 = [0,1],\; m_4 = [0,1]$；
- **模糊 LR-HSI 特征**（边界像素 2、3 发生混合）：$h_1 = [1,0],\; h_2 = [0.6, 0.4],\; h_3 = [0.4, 0.6],\; h_4 = [0, 1]$；
- **LR-HSI 光谱值**：$v = [10, 6.8, 5.2, 2]^\top$（理想清晰跳变为 $10 \to 2$，跳变幅度 `8.0`）。

重点对比边界左侧像素 `2` 与右侧像素 `3` 的注意力权重（以余弦相似度 $\times \tau=4$ 为例）：
1. **方向 A（HR-MSI 作 Query：$Q = m_2 = [1, 0]$）**：
   - $m_2$ 与清晰左区 $h_1=[1,0]$ 余弦相似度为 **`1.0`**，与模糊 $h_2=[0.6,0.4]$ 为 `0.832`，与右侧 $h_3=[0.4,0.6]$ 为 `0.555`，与纯右区 $h_4=[0,1]$ 为 **`0.0`**；
   - 经 Softmax($\tau=4$) 后，像素 `2` 把绝大部分权重押在纯净左区 $h_1$ 上，输出被强力拉回接近 `10`；同理像素 `3`（$m_3=[0,1]$）把权重押在纯净右区 $h_4$ 上，输出被拉回接近 `2` → **实测 8 像素版边界跳变高达 `6.456`**！
2. **方向 B（LR-HSI 作 Query：$Q = h_2 = [0.6, 0.4]$）**：
   - 因为查询向量 $h_2$ 自己就已经“骑墙模糊”了，它对左侧清晰 $m_1$ 的相似度仅 `0.832`，对右侧清晰 $m_4$ 的相似度却高达 `0.555`！
   - Softmax 权重向左右两侧严重扩散，导致像素 `2` 和 `3` 的输出都向均值 `6.0` 坍缩 → **实测边界跳变暴跌至 `3.226`（锐度腰斩）**。

</details>

---

#### 3. 架构 / 算法流程全追踪与设计取舍（Pipeline & Design Choices）

下面追踪一次完整的 **移位窗口跨模态交叉注意力（`SW-CrossAttn`）+ CNN 双分支混合块** 在 `[1, 64, 64, 64]` 输入上的 **Tensor Shape Trace**（`M=8, shift=4, heads=4`）：

<div class="il-stepper" data-title="移位窗口跨模态交叉注意力与混合分支 5 步追踪">
<section data-step="1. 双模态浅层对齐与循环移位 (Cyclic Shift)">

输入空间对齐的双模态特征 `msi_feat`, `hsi_feat` 均为 `[1, 64, 64, 64]`：
- 局部 CNN 分支：直接拼接为 `[1, 128, 64, 64]`，送入 `Conv3×3 → GELU → DWConv3×3` 提取高频局部边缘特征 `local_out: [1, 64, 64, 64]`；
- Transformer 分支：转为 NHWC `[1, 64, 64, 64]`，若 `shift_size = 4`，对 `msi_feat` 和 `hsi_feat` **同步执行** `torch.roll(shifts=(-4, -4), dims=(1, 2))`（绝不可只移一个模态！）。

</section>
<section data-step="2. 窗口切分 (Window Partition)">

调用 `window_partition(x, M=8)` 将 `64×64` 划分为 $8\times 8 = 64$ 个窗口：
- `q_win`: `[64, 64, 64]`（含义：`[B * num_windows=64, M^2=64, C=64]`）；
- `kv_win`: `[64, 64, 64]`。
（若输入 `H, W` 不是 `M` 的整数倍，必须先 `F.pad` 补齐至 `M` 的倍数并在第 5 步裁剪复原。）

</section>
<section data-step="3. 跨模态投影与防泄漏掩码加权">

线性投影并拆分为 `heads=4, head_dim=16`：
- `q`: `[64, 4, 64, 16]`（来自 HR-MSI）；`k, v`: `[64, 4, 64, 16]`（来自 LR-HSI）；
- 计算局部注意力矩阵 `attn = (q @ k.T) * scale` → `[64, 4, 64, 64]`（仅 `1,048,576` 元素，是全局 `67,108,864` 的 **1/64**）；
- 加上预缓存的 `attn_mask: [1, 64, 1, 64, 64]`，将因 `torch.roll` 拼在一起的跨边界伪相邻像素置为 `-100.0`，再做 `softmax(dim=-1)`。

</section>
<section data-step="4. 窗口还原与逆向移位 (Window Reverse + Unshift)">

执行 `out = (attn @ v)` 并经 `out_proj` 回到 `[64, 64, 64]`：
- `window_reverse` 还原回 `[1, 64, 64, 64]`；
- 若本层做了移位，**必须执行逆移位** `torch.roll(shifts=(+4, +4), dims=(1, 2))` 恢复原始像素坐标，转回 NCHW `[1, 64, 64, 64]` 得到 `global_out`。

</section>
<section data-step="5. CNN-Transformer 双分支门控融合与残差输出">

将局部高频特征 `local_out` 与跨模态窗口特征 `global_out` 沿通道拼接为 `[1, 128, 64, 64]`：
- 经 `1×1` 卷积（或 SE/门控注意力）压缩回 `[1, 64, 64, 64]`；
- 与原始 `hsi_feat` 残差相加 `hsi_feat + fused`，既保留 LR-HSI 低频光谱基底，又精准注入 HR-MSI 引导的高频空间细节。

</section>
</div>

**关键设计取舍（Design Choices）**：
1. **为什么工程上一定要把 `attn_mask` 缓存进 `register_buffer`，而不是像教学原型那样每次 `forward` 现场构造？**
   - 见下方真实实测表：`Window M=8 (NoShift)` 耗时仅 `2.81 ms`，而现场重建 Mask 的 `Window M=8 (Shifted)` 理论 MACs 完全相同（`33.55 M`），实测耗时却翻倍至 **`5.97 ms`**！原因正是每次前向都在动态生成并切分 `img_mask`。在固定尺寸训练时将 Mask 预计算缓存在 `register_buffer`（或按 `(H, W)` 做 LRU 字典缓存），可把这部分开销压到接近 0。
2. **窗口大小 $M$ 选 `4`、`8` 还是 `16`？**
   - $M=4$ 最快但单窗视野太窄（仅 $4\times 4$），需要叠更多层才能覆盖大建筑；$M=16$ 算力是 $M=8$ 的 4 倍；高光谱融合中 **`M=8`（配合 `shift=4`）** 几乎是兼顾速度、显存与感受野的黄金默认值。

---

#### 4. 动态参数直觉实验（交互滑块沙盒）

拖动下方滑块，调节 **图像边长 $H$**、**窗口大小 $M$** 与 **交替层数 $L$**，实时对比局部窗口交叉注意力 vs 全局交叉注意力的算力压缩比、显存开销与跨窗有效感受野覆盖率：

```il-sim
{
  "title": "Window Cross-Attention 窗口大小 M 与交替层数 L 交互沙盒",
  "subtitle": "固定通道 C=64、头数 h=4；拖动 H、窗口大小 M 与层数 L，观察算力压缩比、注意力显存与有效感受野覆盖率",
  "params": [
    { "id": "H", "label": "图像边长 H (= W)", "min": 32, "max": 256, "step": 32, "value": 64 },
    { "id": "M", "label": "局部窗口边长 M", "min": 4, "max": 32, "step": 4, "value": 8 },
    { "id": "L", "label": "W/SW 交替层数 L", "min": 1, "max": 12, "step": 1, "value": 4 }
  ],
  "metrics": [
    { "label": "相对全局算力压缩比 (HW/M²)", "expr": "max(1, (H * H) / (M * M))", "precision": 1, "highlight": true },
    { "label": "单层窗口注意力显存 (MB)", "expr": "4 * H * H * (M^2) * 4 / 1048576", "precision": 2 },
    { "label": "L 层理论感受野边长 (px)", "expr": "min(H, M + (L - 1) * (M / 2))", "precision": 0 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "图像边长 x (H = W)",
    "yLabel": "单层交叉注意力 MACs (十亿 G)",
    "xMin": 32,
    "xMax": 192,
    "steps": 16,
    "yMin": 0,
    "yMax": 30,
    "series": [
      { "label": "全局交叉注意力 2·H^4·C (G)", "expr": "min(30, 2 * (x^4) * 64 / 1000000000)", "color": "#f59e0b" },
      { "label": "局部窗口 (当前 M): 2·H^2·M^2·C (G)", "expr": "min(30, 2 * (x^2) * (M^2) * 64 / 1000000000)", "color": "#4f46e5" }
    ]
  },
  "insights": [
    { "when": "M >= 24", "text": "窗口偏大（M≥24）：单窗内 M^4 项迅速膨胀，窗口加速红利大幅缩水，显存占用逼近小型全局注意力。" },
    { "when": "L == 1", "text": "仅 1 层无移位窗口：像素被严格封死在各自 M×M 方格内，跨窗边界完全隔绝（实测响应=0），必须成对叠加 W-MSA + SW-MSA！" },
    { "when": "H >= 128", "text": "大分辨率区（H≥128）：全局交叉注意力呈 H^4 瞬间爆表，M=8 局部窗口可压缩 256×~1024× 算力，同时叠 4~8 层即可覆盖大范围纹理。" },
    { "when": "M <= 12", "text": "黄金工作区（M=8, L≥4）：单层显存极低且每增加 2 层感受野向外扩 M 像素，兼顾局部精度与跨窗长程交互。" }
  ]
}
```

---

#### 5. 决策级横向对比、工程避坑与前沿伏笔

| 对比维度 | 1. 拼接后自注意力 (Concat + MSA) | 2. 光谱自注意力 (`MST++` S-MSA) | 3. 移位窗口交叉注意力 (`SW-CrossAttn`) | 4. CNN-Transformer 混合分支 (`Interactformer`) |
| :--- | :--- | :--- | :--- | :--- |
| **跨模态引导机制** | 无显式引导（双模态混拼） | 隐式跨波段全局加权 | **显式 HR-MSI ($Q$) 引导 LR-HSI ($K,V$)** | **局部 CNN 高频分支 + 跨模态窗口分支双向互补** |
| **空间复杂度** | $O((HW)^2 C)$（易 OOM） | $O(HW C^2/h)$（线性） | **$O(HW M^2 C)$（线性）** | $O(HW (M^2 C + C^2))$（线性可控） |
| **局部锐边 vs 全局纹理** | 偏全局，边缘易模糊 | 光谱极强，空间依赖 DWConv | 局部窗口精准对齐，叠层后扩至全局 | **两者兼得（高频边缘 + 长程纹理）** |
| **最适用场景判据** | 仅极低分辨率瓶颈层 | 高波段数、强光谱重建主导任务 | 大分辨率（`≥128²`）跨模态空间结构迁移 | **追求 SOTA 综合指标（PSNR + SSIM + SAM）的主干** |
| **典型失效边界** | 显存爆炸 | 缺乏显式跨空间像素非局部检索 | 需处理非 $M$ 整数倍尺寸 Padding 与 Mask 缓存 | 参数量略增，需注意双分支特征尺度对齐（LayerNorm） |

**高频工程避坑对照（❌ 常见踩坑 → ✅ 正确做法）**：
1. **移位窗口只 `roll` 了 Query 忘了 `roll` Key/Value**：❌ 对 HR-MSI 做了 `torch.roll(-M/2)` 却把未移位的 LR-HSI 送进窗口切分 → ✅ 双模态像素坐标瞬间错位半个窗口，融合图直接重影；**`q_src` 与 `kv_src` 必须使用完全相同的 `shifts` 同步移位，输出后再逆移位**。
2. **输入测试图边长 `H, W` 不能被 `M` 整除导致 `view()` 崩溃**：❌ 训练用 `64×64` 正常，测试遇 `PaviaU` `610×340` 直接报错 `RuntimeError: shape is invalid` → ✅ 推理入口必须自动计算 `pad_h = (M - H % M) % M`、`pad_w = (M - W % M) % M`，用 `F.pad(..., mode='reflect')` 补齐，输出后再切片 `[:, :, :H, :W]` 还原。
3. **每次 `forward()` 动态重建 `attn_mask` 拖慢推理 2 倍**：❌ 未缓存移位掩码，每次前向都在 CPU/GPU 上重新遍历 9 个切片构造张量 → ✅ 固定训练分辨率用 `register_buffer` 预注册，可变测试分辨率按 `(H, W)` 做轻量字典缓存。
4. **把 `attn_mask` 填成 `-1e9` 在 FP16 混合精度（AMP）下溢出变 `NaN`**：❌ 在 AMP 开启时把屏蔽位置设为 `-1e9`（超出 FP16 最小有限值 `-65504`） → ✅ 遵循 Swin 官方做法，屏蔽值填 **`-100.0`**（$e^{-100} \approx 3.7\times 10^{-44}$，在 FP16/FP32 下均安全归零且永不溢出）。

**前沿延展 / 课题创新伏笔**：到今天为止，我们在空域（CNN / 局部窗口交叉注意力）和光谱域（S-MSA）都建立起了强大的深度学习武器。但图像的高频边缘纹理与低频全局轮廓在**频域（2D-FFT 振幅/相位谱）与小波域（DWT LL/LH/HL/HH）**中天然是解耦的！明天（Day 24）我们将把 Day 2 学的 2D-FFT 延伸到深度网络，探索 **FFT / DWT 频域双域融合**。

---

### 1.2 代码实践 / 实验现象

**实验目的**：编写可独立运行的 PyTorch 验证脚本 [day23_cross_modal_window_attention.py](../hsi_msi_fusion/code/day23_cross_modal_window_attention.py)，手写 `CrossModalWindowAttn`（含 `window_partition / window_reverse` 与 Swin 9 区域防泄漏掩码）及 `HybridCNNTransformerBlock` 双分支混合块，定量验证 **3 个核心命题**：① HR-MSI 作 Query vs LR-HSI 作 Query 的边缘跳变保持度；② `No-Shift` vs `Shifted Window` 的跨窗口脉冲通信；③ `M=4/8/16` 与全局交叉注意力在 `64×64, C=64, heads=4` 下的算力与耗时。

移位窗口跨模态交叉注意力与防泄漏掩码核心代码摘录（完整脚本见 [day23_cross_modal_window_attention.py](../hsi_msi_fusion/code/day23_cross_modal_window_attention.py)）：

```python
class CrossModalWindowAttn(nn.Module):
    """跨模态局部/移位窗口交叉注意力：q_src (HR-MSI) 提供 Query，kv_src (LR-HSI) 提供 K/V。"""
    def forward(self, q_src: torch.Tensor, kv_src: torch.Tensor) -> torch.Tensor:
        bsz, c, h, w = q_src.shape
        m = self.window_size
        q_feat, kv_feat = q_src.permute(0, 2, 3, 1), kv_src.permute(0, 2, 3, 1)
        if self.shift_size > 0:
            # 必须对双模态同步循环移位，防止跨模态空间错位
            q_feat = torch.roll(q_feat, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            kv_feat = torch.roll(kv_feat, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = build_shifted_window_mask(h, w, m, self.shift_size, q_src.device)
        else:
            attn_mask = None

        q_win, kv_win = window_partition(q_feat, m), window_partition(kv_feat, m)  # [B*nW, M^2, C]
        nw_b, n_tok, _ = q_win.shape
        q = self.q_proj(q_win).reshape(nw_b, n_tok, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = self.kv_proj(kv_win).reshape(nw_b, n_tok, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attn = (q @ kv[0].transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            attn = (attn.view(bsz, attn_mask.shape[0], self.num_heads, n_tok, n_tok)
                    + attn_mask.unsqueeze(0).unsqueeze(2)).view(-1, self.num_heads, n_tok, n_tok)
        out = self.out_proj((attn.softmax(dim=-1) @ kv[1]).transpose(1, 2).reshape(nw_b, n_tok, c))
        out = window_reverse(out, m, h, w)
        if self.shift_size > 0:
            out = torch.roll(out, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        return out.permute(0, 3, 1, 2).contiguous()
```

**实际运行结果**（本地环境：`PyTorch 2.13.0+cu126`，CPU 确定性基准，Hybrid 双分支 `24,960` 参数梯度校验 `PASS`）：

1. **Query 方向边缘保持与跨窗信息流通实测**：

| 实验验证项 | 对比设定 | 核心观测指标 | 结论 |
| :--- | :--- | :---: | :--- |
| **Query 方向（真值阶跃=8.0）** | **HR-MSI 作 Query（推荐）** | 边界跳变 **`6.456`** / MAE **`0.772`** | 清晰结构主导检索，有效恢复边缘锐度 |
| **Query 方向（真值阶跃=8.0）** | LR-HSI 作 Query（反向） | 边界跳变 `3.226` / MAE `1.283` | 模糊查询导致权重扩散，边缘锐度腰斩 |
| **跨窗脉冲通信（`(7,7)→(8,8)`）** | No-Shift (`shift=0`) | 相邻窗响应 = **`0.000000`** | 固定窗口边界完全隔绝，零跨窗交互 |
| **跨窗脉冲通信（`(7,7)→(8,8)`）** | **Shifted (`shift=M/2`)** | 相邻窗响应 = **`0.037752`** | 成功打破窗口围墙且经 Mask 隔离非相邻环绕区 |

2. **窗口大小 $M$ vs 全局交叉注意力基准（`64×64, C=64, heads=4`）**：

| 模式 | 注意力矩阵元素量 | 理论 MACs (M) | CPU 前向耗时 (ms) | 相对全局提速 |
| :--- | :---: | :---: | :---: | :---: |
| `Window M=4 (NoShift)` | `262,144` | `8.39` | **`1.54`** | `55.8×` |
| `Window M=8 (NoShift)` | `1,048,576` | `33.55` | **`2.81`** | **`30.6×`** |
| `Window M=8 (Shifted，未缓存 Mask)` | `1,048,576` | `33.55` | `5.97` | `14.4×`（多出的 `3.16 ms` 为动态建 Mask 开销） |
| `Window M=16 (NoShift)` | `4,194,304` | `134.22` | `6.46` | `13.3×` |
| `Global M=64 (Full)` | `67,108,864` | `2,147.48` | `86.01` | `1.0×`（基准） |

- **实验边界**：本脚本验证单层跨模态注意力与单块 CNN-Transformer 混合模块的机制正确性、跨窗通信与前向算力/耗时特征，未在真实 CAVE/PaviaU 数据集上训练端到端权重；同时实测暴露了“未缓存 `attn_mask` 会让移位窗口耗时翻倍”的真实工程细节，在后续完整网络中务必改用 `register_buffer` 预缓存。

---

#### 6. 交互式即时自测与费曼闭卷检验

```il-quiz
{
  "title": "今日核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "【跨模态直觉】在 HSI-MSI 跨模态交叉注意力中，为什么应该让 HR-MSI 提供 Query，让 LR-HSI 提供 Key 和 Value？",
      "options": [
        "因为 HR-MSI 的波段数比 LR-HSI 多",
        "因为 Query 决定每个输出像素的空间检索归属，用清晰的 HR-MSI 作 Query 才能精准定位边缘并从 LR-HSI 的 Value 中聚合纯净光谱",
        "因为 LR-HSI 不能做矩阵乘法"
      ],
      "answer": 1,
      "explain": "输出像素 i 是 Value 的加权和，权重由 Q_i 与 K_j 的相似度决定。HR-MSI 拥有清晰无模糊的边缘结构，作 Query 可防止边界像素向异类材质泄漏。"
    },
    {
      "q": "【移位窗口机制】在 Swin 风格的 Shifted Window Cross-Attention 中，对特征图执行 torch.roll(-M/2) 后为什么必须叠加 9 区域 attn_mask（填充 -100.0）？",
      "options": [
        "为了减少一半的窗口数量",
        "防止循环移位后被绕回同一窗口的原本不相邻图像边缘（如最左与最右）互相做注意力产生伪影，同时 -100.0 在 FP16 下安全不溢出",
        "因为 Softmax 不能处理正数"
      ],
      "answer": 1,
      "explain": "torch.roll 是循环平移，会把图像左/上边缘绕到右/下窗口里；attn_mask 把不同原始区域的像素屏蔽掉，且 -100.0 避免了 -1e9 在 AMP FP16 下变 NaN。"
    },
    {
      "q": "【工程避坑】在固定分辨率 64×64 上，Window M=8 (Shifted) 与 Window M=8 (NoShift) 的理论 MACs 完全相同（33.55 M），为何未优化的原型代码中 Shifted 耗时翻倍？",
      "options": [
        "因为 Shifted 的注意力矩阵大了 4 倍",
        "因为原型代码每次 forward 都动态重建了 attn_mask；生产代码中应将其缓存在 register_buffer 或按 (H, W) 字典缓存",
        "因为 torch.roll 会改变通道数 C"
      ],
      "answer": 1,
      "explain": "两者核心矩阵乘法 MACs 完全一致，多出的耗时来自每次前向重复构建和切分掩码张量，预缓存即可几乎消除该开销。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **通俗直觉**：请用“清晰线稿 + 模糊水彩颜料”的类比，向研一同学解释为什么交叉注意力中 **HR-MSI 必须做 Query、LR-HSI 做 Key/Value**，以及写反了会发生什么现象？
2. **机制与复杂度**：写出全局交叉注意力与 $M\times M$ 窗口交叉注意力的复杂度对比；为什么单用非移位窗口会有“砖墙效应”，而 `W-MSA + SW-MSA` 交替加 9 区域掩码就能完美解决？
3. **双分支互补与工程落地**：从频谱偏置（高频边缘 vs 低频全局纹理）的角度解释为什么 `Interactformer` 要把 CNN 和 Transformer 并行结合？如果测试时遇到 PaviaU `610×340` 这种不能被 `M=8` 整除的遥感图，你的推理代码该如何处理？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：线稿（HR-MSI）知道每个像素精准属于屋顶还是草地，拿它当 Query 去查颜料库（LR-HSI 的 K/V），就能让屋顶边界像素只提取纯净屋顶的 31 波段颜色；如果反过来拿已经晕开的模糊像素当 Query，它自己就骑墙在屋顶和草地中间，检索权重向两边扩散，边界锐度直接腰斩。
2. **第 2 题要点**：全局复杂度 $O((HW)^2 C)$，局部窗口降至 $O(HW M^2 C)$，压缩比为 $HW/M^2$（`64²` 上 `M=8` 降 64 倍）。非移位窗口在边界处完全零通信；交替层通过 `torch.roll(-M/2)` 让相邻窗口落入同一个新窗口实现跨窗交互，同时用 9 区域掩码屏蔽因循环平移误拼在一起的远端边缘，输出后再 `roll(+M/2)` 复原坐标。
3. **第 3 题要点**：① 自注意力是加权平均偏低通（长程全局纹理强、尖锐细边缘弱），$3\times 3$ 卷积偏高通（局部边缘锐化强、感受野窄），双分支并行交互正好高低频互补；② 面对 `610×340` 非整除尺寸，推理前计算 `pad_h=(8-610%8)%8=6`, `pad_w=(8-340%8)%8=4`，用 `reflect` 反射填充至 `616×344`（避免零填充黑边伪影），前向完成后切片 `[:, :, :610, :340]` 还原。

</details>

## 2. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览
<!-- 生成图片后保存至 assets/cards/2026-12/2026-12-20_XX_功能.png，并用相对路径回写到此处，确保 GitHub 与 github.io 均可访问 -->
<!-- 示例：![01 封面](../assets/cards/2026-12/2026-12-20_01_cover.png) -->

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

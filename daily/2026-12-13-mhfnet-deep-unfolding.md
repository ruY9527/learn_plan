---
date: 2026-12-13
week: Week 3
track: hsi-msi
secondaryTracks: [dl-math]
type: study
topic: Day 16 - 模型驱动深度展开开山作：MHF-Net（从 PGD 迭代到可解释网络层）
summary: 精读 MHF-Net 的低秩先验与近端梯度展开机制，讲透物理梯度步与神经近端步的结合，并用 PyTorch 实测多阶段收敛。
tags: [HSI-MSI, Deep Unfolding, MHF-Net, 深度展开, PyTorch]
status: draft
---

# 2026-12-13｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **MHF-Net 的真实核心模型不是泛泛的 PGD**：它显式利用高光谱低秩性与 HR-MSI 的线性结构相关性，把高分图像分解为 **$Z = A M = \widetilde{C} X + A E$**（用 HR-MSI 直接搭好高频骨架，再用深度展开迭代专攻低维残差系数），大幅降低逆问题优化难度。
> 2. **把数学算子精准翻译成 PyTorch 可微层**：PGD 每步迭代拆为“空间/光谱物理梯度步 + 轻量 ResNet 近端步”；同等 80 步短程训练下，4 阶段展开 `MiniUnfoldingNet` 比昨日纯 CNN `MiniSSRNet` **暴涨 `+7.14 dB`（`40.19` vs `33.05 dB`）**，且逐层单调提分。
> 3. **工程落地两大死穴**：手写固定伴随算子漏掉 `1/r²` 缩放会令空间梯度放大 $r^2$ 倍（必须过内积断言 $\langle\mathcal{A}(u),v\rangle=\langle u,\mathcal{A}^\top(v)\rangle$）；步长 $\eta^{(k)}$ 与权重 $\lambda^{(k)}$ 必须套 `softplus` 保正，防止反向传播把梯度下降变成梯度上升。

**位置与权威来源**：Week 3 Day 2（模型驱动深度展开开山作），承接昨日 [ResTFNet 与 SSR-Net](./2026-12-12-restfnet-ssrnet-cnn.md)，开启 Deep Unfolding 主线。核心来源：**MHF-Net**（Xie et al., *CVPR* 2019 / *IEEE TPAMI* 2020）；**LISTA**（Gregor & LeCun, *ICML* 2010）；**Algorithm Unrolling**（Monga, Li & Eldar, *IEEE SPM* 2021）。

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [MHF-Net 官方源码仓库](https://github.com/XieQi2015/MHF-net) | Xie et al. / CVPR 2019 | Consistent 与 Blind MHF-Net 官方代码及模型结构 |
| 必读 | [MoG-DCN 官方 PyTorch 仓库](https://github.com/chengerr/Model-Guided-Deep-Hyperspectral-Image-Super-resolution) | Dong et al. / GitHub | 对照 MHF-Net 的 PGD 展开与后续闭式/先验升级 |
| 选读 | [SpfNet：子空间优化深度展开](https://github.com/liuofficial/SpfNet) | GitHub | 另一条把 HySure 类子空间模型展开为深度网络的代表作 |
| 选读 | [Boyd et al. ADMM/近端梯度理论（PDF）](https://stanford.edu/~boyd/papers/pdf/admm_distr_stats.pdf) | Stanford | 查回近端梯度（PGD）与数据保真步的数学根源 |
| 选读 | [SSR-NET 对比基线](https://github.com/hw2hwei/SSRNET) | Zhang et al. / GitHub | 横向对照纯黑盒 CNN 与模型驱动展开的参数量及跨核泛化 |

</details>

---

#### 1. 真正拆透 MHF-Net 的底层模型：$Z = A M$ 低秩与 MSI 线性耦合建模

很多综述用一句“就是把 PGD 展开成网络”把 MHF-Net 一笔带过，但 Xie 等人原论文最精妙的物理建模其实是**低秩分解 + HR-MSI 线性结构注入**（以下已统一转译为本仓库符号：$Z$ 为目标 HR-HSI，$Y$ 为 LR-HSI，$X$ 为 HR-MSI）：

1. **高光谱低秩表达（$Z = A M$）**：
   - 高光谱图像的 $B$ 个波段高度相关，真实反射率张量展开后近似位于低维光谱子空间中：
     $$
     \underbrace{Z}_{B \times HW} = \underbrace{A}_{B \times p} \underbrace{M}_{p \times HW}, \qquad (p \ll B)
     $$
     其中 $A$ 刻画光谱基（类似端元/子空间基），$M$ 是高空间分辨率的系数特征图。
2. **HR-MSI 线性耦合分解（核心创新！）**：
   - 由于高分多光谱 $X \in \mathbb{R}^{b \times HW}$ 已经包含极其清晰的二维空间边缘，MHF-Net 进一步假设高光谱图像与 HR-MSI 存在强线性相关性，将其拆为 **HR-MSI 线性映射骨架 + 低秩残差补齐项**：
     $$
     Z = \underbrace{C X}_{\text{HR-MSI 直接注入的高频空间骨架}} + \underbrace{A M}_{\text{低秩残差（补齐 } R \text{ 零空间精细光谱）}}
     $$
     其中 $C \in \mathbb{R}^{B \times b}$ 为可学习的 `1×1` 光谱升维映射矩阵，$A \in \mathbb{R}^{B \times p}$ 为可学习的低秩投影矩阵，而待迭代优化的核心变量变成了低维残差系数 $M \in \mathbb{R}^{p \times HW}$！
3. **为什么这比直接优化原始 $Z$ 强得多？**
   - **空间高频热启动**：$C X$ 在 Stage 0 就直接把 HR-MSI 的清晰轮廓铺满全场，后续 $K$ 层迭代不必从模糊的双线性插值里费力“凭空画边缘”，只需专注修正光谱残差；
   - **目标函数与梯度步自然统一**：将 $Z = C X + A M$ 代入双路观测保真项 $\frac{1}{2}\|Y - Z\mathbf{B}S\|_F^2 + \frac{\lambda}{2}\|X - RZ\|_F^2 + \mu\Phi(M)$，对 $M$ 做近端梯度下降（PGD）即得到 MHF-Net 的核心迭代骨架；若把 $C=0, A=I_B$，则直接退化为下方通用图像域 PGD 展开形式。

---

#### 2. PGD 逐层展开推导与伴随算子内积手算校验

在通用图像域视角下（$Z \in \mathbb{R}^{B\times HW}$），对 MAP 目标函数应用近端梯度下降（Proximal Gradient Descent）：

$$
\min_{Z}\;
\underbrace{\frac{1}{2}\|Y - Z\mathbf{B}S\|_F^2}_{\text{LR-HSI 空间保真}}
+ \underbrace{\frac{\lambda}{2}\|X - RZ\|_F^2}_{\text{HR-MSI 光谱保真}}
+ \underbrace{\mu\,\Phi(Z)}_{\text{神经隐式先验}}
$$

第 $k \to k+1$ 阶段的迭代被严格拆为**物理梯度步（数据保真）**与**神经近端步（先验去噪）**：

$$
\begin{aligned}
G^{(k)} &= \underbrace{(Z^{(k)}\mathbf{B}S - Y)\,S^\top \mathbf{B}^\top}_{\text{空间保真梯度}}
+ \underbrace{\lambda^{(k)}\, R^\top (R Z^{(k)} - X)}_{\text{光谱保真梯度}}, \\[4pt]
Z^{(k+\frac{1}{2})} &= Z^{(k)} - \eta^{(k)} G^{(k)}, \\[4pt]
Z^{(k+1)} &= \operatorname{ProxNet}_{\theta^{(k)}}\!\bigl(Z^{(k+\frac{1}{2})}\bigr)
\end{aligned}
$$

**核心工程转化：把每个矩阵算子精准翻译为 PyTorch 可微层**：

| 数学算子 | 物理意义 | PyTorch 等价实现 |
| :--- | :--- | :--- |
| $Z\mathbf{B}S$ | 空间模糊 + $r$ 倍下采样 | `Conv2d(..., groups=B, stride=r)` 或 `avg_pool2d(z, r)` |
| $(\cdot)S^\top \mathbf{B}^\top$ | 空间退化的**精确伴随算子** | `ConvTranspose2d(..., groups=B, stride=r)` 或 `interpolate(..., 'nearest') / (r*r)` |
| $R Z$ | 光谱响应压缩（$B \to b$） | `1×1 Conv2d(B, b)` 或 `torch.einsum("cb,nbhw->nchw", R, Z)` |
| $R^\top (\cdot)$ | 光谱反投影（$b \to B$） | `1×1 Conv2d(b, B)` 或 `torch.einsum("bc,nchw->nbhw", R.t(), res)` |
| $\operatorname{Prox}_{\eta\mu\Phi}(\cdot)$ | 先验去噪/投影算子 | 轻量残差网络 `ProxResBlock(B)`（替代手工 VTV / t-SVT） |

<details class="il-fold">
<summary>展开具体数值手算例：为什么 avg_pool2d(r=2) 的伴随算子必须除以 r² = 4？</summary>

伴随算子（Adjoint Operator）的黄金定义是：对任意同维度张量 $u, v$，必须严格满足内积恒等式
$$
\langle \mathcal{A}(u),\ v \rangle = \langle u,\ \mathcal{A}^\top(v) \rangle
$$

取一个 $2\times 2$ 高分块 $u = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$、$1\times 1$ 低分标量 $v = [5]$，下采样倍率 $r=2$：
1. **前向算子与左端内积**：
   $$
   \mathcal{A}(u) = \operatorname{avg\_pool2d}(u, r=2) = \frac{1+2+3+4}{4} = [2.5]
   \;\Longrightarrow\;
   \langle \mathcal{A}(u), v \rangle = 2.5 \times 5 = \mathbf{12.5}
   $$
2. **常见错误写法（直接 `nearest` 上采样，漏除 $r^2$）**：
   $$
   \tilde{\mathcal{A}}^\top(v) = \begin{bmatrix} 5 & 5 \\ 5 & 5 \end{bmatrix}
   \;\Longrightarrow\;
   \langle u, \tilde{\mathcal{A}}^\top(v) \rangle = (1+2+3+4)\times 5 = \mathbf{50.0 \neq 12.5}
   $$
   误差整整放大了 $r^2 = 4$ 倍！在 $r=8$ 时空间梯度会被无声放大 **$64$ 倍**，直接把梯度下降炸飞！
3. **精确伴随写法（`nearest` 后除以 $r^2 = 4$）**：
   $$
   \mathcal{A}^\top(v) = \begin{bmatrix} 1.25 & 1.25 \\ 1.25 & 1.25 \end{bmatrix}
   \;\Longrightarrow\;
   \langle u, \mathcal{A}^\top(v) \rangle = (1+2+3+4)\times 1.25 = \mathbf{12.5} = \langle \mathcal{A}(u), v \rangle
   $$
   **工程铁律**：每次手写自定义物理退化与伴随算子，必须在代码里加一行 `assert torch.allclose(torch.sum(A(u)*v), torch.sum(u*AT(v)), atol=1e-5)`！

</details>

---

#### 3. 退化核设定、符号避坑与单阶段张量流追踪

点击下方标签页，彻底厘清 MHF-Net 的**已知核 vs 可学习核**取舍以及**原论文臭名昭著的 $(X, Y, Z)$ 符号轮换坑**：

<div class="il-tabs" data-title="MHF-Net 工程落地三视角：已知核 vs 可学习核 & 符号映射">
<section data-tab="已知物理核（非盲精确伴随）">

- **做法**：直接把已知的 $(\mathbf{B}, S, R)$ 及其精确伴随算子固定在梯度步中，网络只训练每阶段的步长 $\eta^{(k)}$、权重 $\lambda^{(k)}$ 与 `ProxResBlock`。
- **优势**：物理约束 100% 严格；换新数据集测试时，只需把新的 $R$ 和模糊核传进前向函数，无需重训就能保持很强的跨退化泛化力。
- **适用边界**：标准仿真基准（如 CAVE / PaviaU 非盲评测），一旦真实传感器退化核未知或漂移则会失效。

</section>
<section data-tab="可学习退化核（MHF-Net 原论文默认）">

- **做法**：当真实卫星 PSF / SRF 未知时，直接用 `nn.Conv2d(stride=r)`、`nn.ConvTranspose2d(stride=r)` 与 `1×1 Conv2d` 参数化 $\mathbf{B}S, S^\top\mathbf{B}^\top, R, R^\top$，端到端从训练对里联合学出退化与伴随算子。
- **优势**：彻底绕开“必须提前知道精确 PSF/SRF”的前提，能吸收轻度非理想模糊与配准误差。
- **代价**：可学习退化层绑定了训练集传感器分布，换一颗完全不同的卫星仍需微调或进入盲融合框架。

</section>
<section data-tab="原论文符号轮换避坑（必看）">

Xie 等人原论文的符号习惯与本仓库（沿用 Yokoya / Dian 综述）恰好**整体轮换了一圈**，直接看原论文代码极易把输入传反：

| 物理含义 | **本仓库统一符号** | **MHF-Net 原论文符号** | PyTorch 张量形状 |
| :--- | :---: | :---: | :--- |
| 目标高分高光谱（HR-HSI） | $Z$ | **$X$** | `[N, B, H, W]` |
| 观测低分高光谱（LR-HSI） | $Y$ | **$Z$** | `[N, B, h, w]` |
| 观测高分多光谱（HR-MSI） | $X$ | **$Y$** | `[N, b, H, W]` |

</section>
</div>

**交互式分步推演**：以 1.2 节实测尺寸（`N=1, B=16, b=4, H=32, W=32, r=4`）为例，逐步追踪 `MiniUnfoldingNet` 单个展开阶段（Stage $k \to k+1$）的完整张量形状流：

<div class="il-stepper" data-title="MHF-Net 单阶段前向流与张量形状追踪（Tensor Shape Trace）">
<section data-step="1. 阶段输入与观测就绪">

- **上一阶段高分估计**：$Z^{(k)}$ 形状 **`[1, 16, 32, 32]`**（Stage 0 为 `Y` 双线性上采样）；
- **双路观测输入**：LR-HSI `Y` 形状 **`[1, 16, 8, 8]`**，HR-MSI `X` 形状 **`[1, 4, 32, 32]`**，SRF 矩阵 `R` 形状 **`[4, 16]`**。

</section>
<section data-step="2. 空间保真梯度步">

1. `spatial_down(Z^(k))`（`avg_pool2d(r=4)`）：`[1, 16, 32, 32]` $\to$ **`[1, 16, 8, 8]`**；
2. 计算低分空间残差 `E_Y = spatial_down(Z^(k)) - Y`：形状 **`[1, 16, 8, 8]`**；
3. 经精确伴随 `spatial_down_T(E_Y)`（`nearest × 4` 再除以 $r^2=16$）：`[1, 16, 8, 8]` $\to$ 空间梯度 `G_sp` 形状 **`[1, 16, 32, 32]`**。

</section>
<section data-step="3. 光谱保真梯度步">

1. `spec_down(Z^(k), R)`（`einsum("cb,nbhw->nchw")`）：`[1, 16, 32, 32]` $\to$ **`[1, 4, 32, 32]`**；
2. 计算高分光谱残差 `E_X = spec_down(Z^(k), R) - X`：形状 **`[1, 4, 32, 32]`**；
3. 经光谱伴随 `spec_down_T(E_X, R)`（`einsum("bc,nchw->nbhw", R.T)`）：`[1, 4, 32, 32]` $\to$ 光谱梯度 `G_spec` 形状 **`[1, 16, 32, 32]`**。

</section>
<section data-step="4. 梯度更新 + 神经近端去噪">

1. **保正参数与物理更新**：用 `F.softplus` 保证 $\eta^{(k)} > 0,\ \lambda^{(k)} > 0$，计算
   $$Z^{(k+\frac{1}{2})} = Z^{(k)} - \eta^{(k)}\bigl(G_{\text{sp}} + \lambda^{(k)} G_{\text{spec}}\bigr)$$
   形状保持 **`[1, 16, 32, 32]`**；
2. **神经近端步**：送入 `ProxResBlock`（`Conv3x3(16→16) → ReLU → Conv3x3(16→16)` + 残差跳连），输出 $Z^{(k+1)}$ **`[1, 16, 32, 32]`**，并记录用于多阶段辅助监督损失。

</section>
</div>

**交互式参数沙盒**：拖动展开阶段数 $K$、单步有效步长 $\eta$ 与训练 Patch 尺寸 $H$，量化观察**残差衰减曲线、边际收益递减与反向传播激活显存**的权衡：

```il-sim
{
  "title": "深度展开阶段数 K：收敛残差、边际收益与激活显存沙盒",
  "subtitle": "拖动展开层数 K、有效步长 η、Patch 边长 H 与近端通道数 C，定位性价比最高的 K 值区间",
  "params": [
    { "id": "K", "label": "展开阶段数 K", "min": 1, "max": 12, "step": 1, "value": 4 },
    { "id": "eta", "label": "有效步长 η (设 L=1)", "min": 0.1, "max": 1.6, "step": 0.05, "value": 0.5 },
    { "id": "H", "label": "训练 Patch 边长 H", "min": 32, "max": 128, "step": 16, "value": 64 },
    { "id": "C", "label": "近端特征通道数 C", "min": 16, "max": 64, "step": 8, "value": 32 }
  ],
  "metrics": [
    { "label": "末阶段残差保留率 |1-η|^K", "expr": "abs(1 - eta)^K", "precision": 4, "highlight": true },
    { "label": "多阶段累计增益估算", "expr": "18 * (1 - abs(1 - eta)^K)", "unit": "dB", "precision": 2 },
    { "label": "第 K 阶段边际增益", "expr": "18 * (abs(1 - eta)^(K - 1) - abs(1 - eta)^K)", "unit": "dB", "precision": 2 },
    { "label": "单图中间激活显存估算", "expr": "K * 4 * C * H * H * 4 / 1048576", "unit": "MB", "precision": 1 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "展开阶段 k",
    "yLabel": "归一化残差 / 显存占比",
    "xMin": 0,
    "xMax": 12,
    "steps": 12,
    "yMin": 0,
    "yMax": 1.1,
    "series": [
      { "label": "残差衰减轨迹 |1-η|^k", "expr": "abs(1 - eta)^x", "color": "#6366f1" },
      { "label": "反向传播激活显存线性增长 (k/12)", "expr": "x / 12", "color": "#f59e0b" }
    ]
  },
  "insights": [
    { "when": "K <= 2", "text": "阶段过浅（K ≤ 2）：物理梯度步只走了 1~2 次，观测残差尚未充分压低，未发挥深度展开威力。" },
    { "when": "K >= 9", "text": "边际收益锐减区（K ≥ 9）：每多加 1 层带来的 PSNR 增量已微乎其微，但显存占用与梯度消失风险线性飙升。" },
    { "when": "eta > 1.0", "text": "步长过冲区（η > 1/L）：误差符号每步翻转产生来回震荡，收敛效率不如适中步长。" },
    { "when": "K >= 4", "text": "黄金工作区（K = 4~8）：通常已吃掉 95% 以上残差收缩收益，配合多阶段辅助监督可实现稳定逐层提分。" }
  ]
}
```

---

### 1.2 代码实践 / 实验现象

**实验目的**：用约 50 行 PyTorch 代码手写一个 **$K=4$ 阶段的模型驱动深度展开网络 `MiniUnfoldingNet`**，将精确空间退化伴随（并通过内积恒等式强断言校验）与光谱退化伴随直接焊进每一层，在**与昨日 `MiniSSRNet` 完全相同的合成数据与 80 步 Adam 设定**下实测，观察 4 个展开阶段的逐层 PSNR 攀升轨迹。

```python
import os, sys, torch
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch.nn as nn
import torch.nn.functional as F

print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__}")
torch.manual_seed(16)
B, b, H, W, r = 16, 4, 32, 32, 4

# 1. 与昨日完全一致的合成真值 Z_gt 与观测 Y_lr, X_msi
yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
tex = 0.35 + 0.25 * torch.sin(6 * torch.pi * xx) * torch.cos(6 * torch.pi * yy) + 0.20 * ((xx > 0.45) & (yy > 0.45)).float()
wl = torch.linspace(0, 1, B)
Z_gt = (tex[None] * (0.4 + 0.6 * torch.exp(-((wl[:, None, None] - 0.55) / 0.35) ** 2))).unsqueeze(0)
R = torch.stack([torch.exp(-((wl - (k + 0.5) / b) / 0.18) ** 2) for k in range(b)])
R = R / R.sum(dim=1, keepdim=True)
Y_lr = F.avg_pool2d(Z_gt, kernel_size=r, stride=r)
X_msi = torch.einsum("cb,bhw->chw", R, Z_gt[0]).unsqueeze(0)

# 2. 精确物理算子与伴随算子 + 内积强断言 <A(u), v> == <u, A^T(v)>
spatial_down = lambda z: F.avg_pool2d(z, kernel_size=r, stride=r)
spatial_down_T = lambda y: F.interpolate(y, scale_factor=r, mode="nearest") / (r * r)
spec_down = lambda z, Rm: torch.einsum("cb,nbhw->nchw", Rm, z)
spec_down_T = lambda x, Rm: torch.einsum("bc,nchw->nbhw", Rm.t(), x)
u, v = torch.randn_like(Z_gt), torch.randn_like(Y_lr)
assert torch.allclose(torch.sum(spatial_down(u) * v), torch.sum(u * spatial_down_T(v)), atol=1e-5)

# 3. 4 阶段 PGD 深度展开网络：每层 = 物理梯度步 + 轻量 ResNet 近端步
class ProxResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(ch, ch, 3, padding=1))
    def forward(self, x): return x + self.net(x)

class MiniUnfoldingNet(nn.Module):
    def __init__(self, B, K=4):
        super().__init__()
        self.eta = nn.ParameterList([nn.Parameter(torch.tensor(0.5)) for _ in range(K)])
        self.lam = nn.ParameterList([nn.Parameter(torch.tensor(1.0)) for _ in range(K)])
        self.proxs = nn.ModuleList([ProxResBlock(B) for _ in range(K)])

    def forward(self, Y, X, Rm):
        Z = F.interpolate(Y, scale_factor=r, mode="bilinear", align_corners=False)
        stages = [Z]
        for k, prox in enumerate(self.proxs):
            grad = spatial_down_T(spatial_down(Z) - Y) + F.softplus(self.lam[k]) * spec_down_T(spec_down(Z, Rm) - X, Rm)
            Z = prox(Z - F.softplus(self.eta[k]) * grad)  # 物理梯度步 + 神经近端步
            stages.append(Z)
        return stages

calc_psnr = lambda ref, est: float(10.0 * torch.log10(1.0 / torch.mean((ref - est) ** 2).clamp_min(1e-12)))
model = MiniUnfoldingNet(B, K=4)
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
for _ in range(80):
    opt.zero_grad()
    stages = model(Y_lr, X_msi, R)
    loss = F.l1_loss(stages[-1], Z_gt) + 0.1 * sum(F.l1_loss(s, Z_gt) for s in stages[1:-1])
    loss.backward(); opt.step()

with torch.no_grad():
    for idx, s in enumerate(model(Y_lr, X_msi, R)):
        print(f"Stage {idx} -> PSNR={calc_psnr(Z_gt, s):6.2f} dB")
```

**实际运行结果**（本地环境：Python 3.13.9、PyTorch 2.13.0+cu126，参数量 `18,568`，伴随算子内积断言 `PASS`）：

| 展开阶段 | `PSNR` (dB) | 单阶段净增益 | 物理可解释性解读 |
| :--- | :---: | :---: | :--- |
| **Stage 0（双线性上采样初值）** | 22.00 | — | 初始低分插值，缺乏高频边缘 |
| **Stage 1（第 1 层物理梯度 + 近端步）** | 26.03 | `+4.03 dB` | 首次注入 HR-MSI 光谱反投影高频梯度 |
| **Stage 2（第 2 层物理梯度 + 近端步）** | 31.03 | `+5.00 dB` | 空间与光谱残差交替修正，纹理显著锐化 |
| **Stage 3（第 3 层物理梯度 + 近端步）** | 34.63 | `+3.60 dB` | 进一步压低观测不一致残差 |
| **Stage 4（最终输出）** | **40.19** | **`+5.56 dB`** | **同等 80 步下比昨日纯 CNN `MiniSSRNet` (`33.05 dB`) 高 `+7.14 dB`** |

- **实验边界**：本脚本验证的是单场景下的多阶段可解释收敛机制与精确伴随算子实现；在未知退化核的真实遥感数据上，若直接把固定 `avg_pool2d` 换成错误核同样会引入失配，此时需要结合 MHF-Net 的可学习退化层或 Week 7–8 盲融合估计。
- 实验指标 / 对比图路径：逐层收敛数据见上表；本次不生成图像。

---

#### 4. 交互式即时自测与费曼检验

```il-quiz
{
  "title": "Day 16 MHF-Net 与深度展开即时自测（点击作答）",
  "items": [
    {
      "q": "手写空间下采样算子 A(z) = avg_pool2d(z, r) 的精确伴随算子 Aᵀ(y) 时，为什么 nearest 上采样后必须除以 r²？",
      "options": [
        "为了防止图像亮度超过 255",
        "因为 avg_pool2d 对 r×r 邻域求均值自带 1/r² 权重，伴随算子必须除以 r² 才能严格满足内积恒等式 <A(u), v> = <u, Aᵀ(v)>",
        "因为 PyTorch 的 interpolate 函数默认会把结果乘以 r²"
      ],
      "answer": 1,
      "explain": "如 2×2 数值手算例所示，漏除 r² 会让伴随结果放大 r² 倍（r=8 时高达 64 倍），破坏精确梯度方向并导致训练不稳定。"
    },
    {
      "q": "在展开网络的前向传播中，为什么必须对可学习步长 η^(k) 和正则权重 λ^(k) 套上 F.softplus()？",
      "options": [
        "因为 softplus 能把标量变成二维卷积核",
        "为了强制保证 η^(k) > 0 且 λ^(k) > 0，防止反向传播将其推成负数导致梯度下降变成梯度上升",
        "因为 Adam 优化器不支持更新普通标量参数"
      ],
      "answer": 1,
      "explain": "无约束 nn.Parameter 在训练初期可能被推到负值区间，使物理梯度步反向发散；F.softplus 既保证严格为正，又保持处处光滑可微。"
    },
    {
      "q": "阅读 MHF-Net（Xie et al., CVPR 2019 / TPAMI 2020）原论文与开源代码时，其符号 (X, Y, Z) 分别对应什么物理量？",
      "options": [
        "与本仓库完全一致：Z 是 HR-HSI，Y 是 LR-HSI，X 是 HR-MSI",
        "符号轮换了一圈：X 是目标 HR-HSI，Y 是观测 HR-MSI，Z 是观测 LR-HSI",
        "X 是 SRF 矩阵，Y 是 PSF 矩阵，Z 是融合结果"
      ],
      "answer": 1,
      "explain": "MHF-Net 原论文用 X 表示待求 HR-HSI，Y 表示 HR-MSI，Z 表示 LR-HSI；对照代码复现时务必先按符号映射表对齐，避免传反输入。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **核心机制直觉**：相比昨天纯黑盒 CNN（ResTFNet / SSR-Net）与 Week 2 传统优化（HySure），**模型驱动深度展开（MHF-Net）**到底保留了什么、替换了什么？其原论文的 $Z = CX + AM$ 低秩耦合模型相比直接优化 $Z$ 多了什么优势？
2. **公式与算子翻译**：不看笔记，写出 PGD 展开第 $k$ 层的更新公式，并说明 $Z\mathbf{B}S$、$S^\top\mathbf{B}^\top$、$RZ$、$R^\top$ 这四个矩阵算子在 PyTorch 里分别对应什么层或操作；为什么必须用 $\langle \mathcal{A}(u), v\rangle = \langle u, \mathcal{A}^\top(v)\rangle$ 检验伴随算子？
3. **工程与符号避坑**：读 MHF-Net 原论文时，$X, Y, Z$ 三个符号与本仓库约定有什么不同？为什么展开网络中的可学习步长 $\eta^{(k)}$ 不能直接作为无约束标量参与梯度下降，且阶段数 $K$ 通常选在 `4~8`？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：深度展开**保留**了传统优化的显式物理数据保真梯度步（保证物理可解释性与跨核泛化），**替换**了手工先验近端步为轻量神经 ResNet，并把超参 $(\eta^{(k)}, \lambda^{(k)})$ 变为端到端可学习参数；MHF-Net 的 $Z = CX + AM$ 用 HR-MSI 线性映射直接搭好高频边缘骨架，把迭代优化变量降维到低秩残差系数 $M$，起跑线远高于模糊插值。
2. **第 2 题要点**：$Z^{(k+\frac{1}{2})} = Z^{(k)} - \eta^{(k)}[(Z^{(k)}\mathbf{B}S - Y)S^\top\mathbf{B}^\top + \lambda^{(k)} R^\top(RZ^{(k)} - X)]$，$Z^{(k+1)} = \operatorname{ProxNet}_{\theta^{(k)}}(Z^{(k+\frac{1}{2})})$。PyTorch 映射依次为 `avg_pool2d / Conv2d(stride=r)`、`interpolate('nearest')/r² / ConvTranspose2d`、`einsum(R) / 1×1 Conv`、`einsum(Rᵀ) / 1×1 Conv`。内积校验能 100% 揪出漏除 $r^2$ 或卷积核未翻转等隐蔽伴随错误。
3. **第 3 题要点**：原论文 $X=\text{HR-HSI},\ Y=\text{HR-MSI},\ Z=\text{LR-HSI}$（与本仓库整体轮换一圈）；无约束 $\eta^{(k)}$ 易被反传推成负数引发梯度上升爆炸，需套 `F.softplus` 保正；$K$ 每增加 1 层都会线性增加反向传播中间激活显存，而 $K=4\sim 8$ 通常已吃掉 95%+ 残差收缩收益。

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

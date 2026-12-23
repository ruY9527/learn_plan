---
date: 2026-11-29
week: Week 1
track: hsi-msi
topic: Day 2 - 空间退化算子 B/S（PSF 卷积与 FFT 等价实现）与光谱响应函数 SRF 工程建模
summary: 从卷积与FFT等价性、抽样相位到真实SRF约束，理解退化失配及波段外推边界。
tags: [HSI-MSI, PSF, FFT, SRF, 退化建模]
status: generated
hasCards: true
---

# 2026-11-29｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **边界条件也是算子定义的一部分**：PyTorch `conv2d` 默认执行互相关（非对称核需翻转才是真卷积）；同尺寸 2D-FFT 仅与**循环边界（`wrap`）**精确等价，换用反射或零填充会在图像边缘产生系统分歧。
> 2. **相位对齐与算法复杂度拐点**：即使倍率 $r$ 与输出尺寸相同，抽取起点 `0::r` 与 `1::r` 仍对应完全不同的采样矩阵 $S_\delta$；大图上绝不显式构造 $O(BN^2)$ 稠密矩阵，而是按核尺寸 $K$ 在直接卷积 $O(BNK^2)$ 与 2D-FFT $O(BN\log_2 N)$ 间抉择。
> 3. **SRF 零空间与观测自洽边界**：当某高光谱波段不被 MSI 覆盖（$R$ 对应列为零）时，可显式构造双路观测均不可见的扰动 $\Delta Z = a v^\top$；因此无 GT 下的退化一致性 $RY = X\mathbf{B}S$ 只是必要条件，不能替代真值正确性证明。

**位置与权威来源**：Week 1 Day 2（物理算子工程落地），承接 [Day 1 退化模型](./2026-11-28-hsi-msi-degradation.md)（沿用 $Z\in\mathbb{R}^{B\times HW}$，正文用粗体 $\mathbf{B}$ 区分模糊矩阵与波段数 $B$，代码中分别记作 `Bmat` 与 `L`）。权威来源：[HySure 原论文 (Simões et al., arXiv:1411.4005)](https://arxiv.org/html/1411.4005v1)、[NumPy pad/fft2 文档](https://numpy.org/doc/stable/reference/generated/numpy.fft.fft2.html)、[PyTorch Conv2d/interpolate 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)、[Copernicus Sentinel-2C SRF 官方说明](https://sentinels.copernicus.eu/-/copernicus-sentinel-2c-spectral-response-functions)。

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [SciPy fft2 官方文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.fft2.html) | SciPy Docs | 查清二维快速傅里叶变换的归一化规范与频域卷积实现细节 |
| 必读 | [Image Deconvolution with Half-quadratic Splitting (课程笔记)](https://stanford.edu/~boyd/papers/pdf/admm_distr_stats.pdf) | Stanford Boyd | 理解循环卷积假设如何把空域求解化为频域逐点除法 |
| 选读 | [HySure 官方源码（含 PSF/SRF 频域建模）](https://github.com/alfaiate/HySure) | Simões et al. / GitHub | 参考顶刊作者如何对齐 PSF 中心shift 与 FFT 边界延拓 |
| 选读 | [HIF Benchmarking 退化算子实现](https://github.com/magamig/hif-benchmarking) | KU Leuven / GitHub | 对比不同传感器 SRF 矩阵与下采样核的工程写法 |
| 选读 | [Spectral Python (SPy) 官方文档](https://www.spectralpython.net/) | SPy Docs | 查看高光谱波段波长元数据读取与通道对齐方式 |

</details>

---

#### 1. PSF：一个光点如何扩散，以及图像边界之外放什么

**Why｜先确定“混入哪些邻居”，才能讨论空间细节来自哪里。** 一个理想光点经过光学系统、运动与像元积分后，会影响邻近像元。PSF（点扩散函数）描述这种空间分布；在离散模型里，常把这些影响合成一个有效模糊核。高斯核是方便的近似，真实核也可能具有方向性、偏斜或随位置变化。

**What｜明确离散真卷积约定。** 设高分辨率图像尺寸为 $H \times W$（总像素数 $N = HW$），均可被整数倍率 $r$ 整除，低分尺寸 $h = H/r,\ w = W/r$。奇数核边长为 $K = 2c + 1$，数组 $k[a, d]$ 的参考中心是 $(c, c)$。对第 $\ell$ 个波段，真卷积写为：

$$
\widetilde z_\ell[u,v]
= \sum_{a=0}^{K-1}\sum_{d=0}^{K-1} k[a,d] \cdot z_\ell^{\mathrm{ext}}[u - a + c,\, v - d + c]
$$

无额外增益的非负模糊满足 $k[a,d] \ge 0$ 且 $\sum_{a,d} k[a,d] = 1$（注意核中心是坐标参考点，不一定等于非对称核的质心）。

**How｜四大边界条件对比与 1D 数值手算例（点击切换视角）**：

<div class="il-tabs" data-title="四种边界延拓条件对比（以 1D 信号 [10, 20, 80, 90]、核 [0.25, 0.5, 0.25] 为例）">
<section data-tab="循环 / 周期 (wrap)">

- **延拓规则**：左右、上下首尾相接，1D 信号左右各扩 1 格变成 `[90 | 10, 20, 80, 90 | 10]`。
- **右边缘（索引 3，原值 90）卷积手算**：$0.25\times 80 + 0.5\times 90 + 0.25\times 10 = \mathbf{67.5}$（被左边缘的 `10` 强烈拉低！）。
- **算子性质**：平移不变，形成块循环矩阵（BCCB），**可用同尺寸 2D-FFT 精确对角化**；但对侧明暗悬殊的边缘会互相串扰。

</section>
<section data-tab="反射 (reflect)">

- **延拓规则**：围绕端点镜像，**不重复端点本身**（NumPy `reflect`），扩 1 格变成 `[20 | 10, 20, 80, 90 | 80]`。
- **右边缘（索引 3，原值 90）卷积手算**：$0.25\times 80 + 0.5\times 90 + 0.25\times 80 = \mathbf{85.0}$（无对侧串扰，平滑过渡）。
- **算子性质**：保持常量图不变（$\sum_p \mathbf{B}_{p,q} = 1$），但**不能自动保证总和守恒**（$\sum_q \mathbf{B}_{p,q} \neq 1$），且有限图上不再由同尺寸 DFT 直接对角化。

</section>
<section data-tab="对称 (symmetric)">

- **延拓规则**：镜像时**包含端点本身**（NumPy `symmetric`），扩 1 格变成 `[10 | 10, 20, 80, 90 | 90]`。
- **右边缘（索引 3，原值 90）卷积手算**：$0.25\times 80 + 0.5\times 90 + 0.25\times 90 = \mathbf{87.5}$（与 `reflect` 的 `85.0` 差 2.5！）。
- **工程避坑**：`reflect` 与 `symmetric` 的边缘权重明显不同，绝不能仅凭“都是镜像”随意互换。

</section>
<section data-tab="零填充 (constant=0)">

- **延拓规则**：视野外全部补 `0`，扩 1 格变成 `[0 | 10, 20, 80, 90 | 0]`。
- **右边缘（索引 3，原值 90）卷积手算**：$0.25\times 80 + 0.5\times 90 + 0.25\times 0 = \mathbf{65.0}$（出现明显的黑边变暗伪影）。
- **算子性质**：有限支撑线性卷积可借助充分补零的 FFT 实现，但即使核归一化为 1，边缘仍会发暗。

</section>
</div>

**Boundary｜两处容易被对称高斯核掩盖的错误**：
- **互相关 vs 真卷积**：PyTorch `conv2d` 执行互相关；实现真卷积需将核 180° 翻转。对称高斯核翻转后不变，错误会长期隐身，因此 1.2 节故意用非对称核验证。
- **深度卷积与空间口径**：按波段独立模糊应使用 `groups=B`；若真实 MSI 本身也有 PSF，写 $X = RZ$ 意味着将 $Z$ 定义在目标 HR 网格及其有效空间响应下、把 $\mathbf{B}$ 视作相对空间退化近似。

---

#### 2. 空间卷积与 2D-FFT：分步推演与复杂度拐点沙盒

**Why｜大图上需要快速施加模糊，绝不存储巨型矩阵。** 对每个波段显式算 $Z\mathbf{B}$ 会把局部卷积写成 $O(BN^2)$ 的稠密乘法。FFT 利用循环卷积定理，既能高速前向退化，也为后续 ADMM / HQS 频域闭式求解打基础。

点击下方分步推演器，走通循环边界下的 **2D-FFT 精确等价流水线**：

<div class="il-stepper" data-title="2D-FFT 循环卷积等价实现 · 四步标准流水线">
<section data-step="1. 小核补零至 H×W">

创建全零画布 $k_0 \in \mathbb{R}^{H \times W}$，将 $K \times K$ 离散核 $k$ 放入左上角 `k0[:K, :K] = k`。
- 注意：画布大小必须严格等于图像单波段空间尺寸 $H \times W$。

</section>
<section data-step="2. 原点对齐 roll(-c, -c)">

奇数核参考中心在 $(c, c)$（如 $3\times 3$ 核在 `(1, 1)`），将其循环移位至空间原点 `(0, 0)`：

```python
k0 = np.roll(k0, (-c, -c), axis=(0, 1))
```

- **高频坑**：切勿先对小核 `ifftshift` 再补零！那样负偏移索引无法落到 $H\times W$ 画布末端，会导致整体空间平移与频域相位错误。

</section>
<section data-step="3. 频域逐点相乘">

对核画布 $k_0$ 与单波段图像 $z_\ell$ 分别做 2D-FFT（对 `[B, H, W]` 张量仅变换最后两个空间轴，不碰波段轴）：

$$
\widehat k = \operatorname{FFT2}(k_0), \qquad
\widehat z_\ell = \operatorname{FFT2}(z_\ell), \qquad
\widehat{\widetilde z}_\ell = \widehat k \odot \widehat z_\ell
$$

共享 PSF 时只需算一次 $\widehat k$ 并缓存，所有波段与每轮迭代直接复用。

</section>
<section data-step="4. 逆变换与行向量转置关系">

执行逆变换并仅在虚部属于浮点舍入误差量级时取实部：$\widetilde z_\ell = \operatorname{Re}\bigl(\operatorname{IFFT2}(\widehat k \odot \widehat z_\ell)\bigr)$。

与行向量约定 $Z \in \mathbb{R}^{B\times N}$ 对齐：若列向量形式的循环卷积矩阵为 $C = F^{-1}\operatorname{diag}(\operatorname{vec}(\widehat k))F$（满足 $\operatorname{vec}(\widetilde z_\ell) = C x_\ell$），则行向量右乘满足：

$$
x_\ell^\top \mathbf{B} = (C x_\ell)^\top \;\Longrightarrow\; \mathbf{B} = C^\top
$$

对非对称核切勿漏掉此转置；同时循环卷积的伴随在频域为乘以复共轭 $\overline{\widehat k}$，而反射边界的伴随还需把边界贡献累加回原像素，不能直接照搬。

</section>
</div>

**四种实现方式渐近复杂度对照**：

| 实现方式 | 作用于 $B$ 个波段的主要时间复杂度 | 核 / 算子存储（不含公共输入输出） | 适用判断 |
| :--- | :--- | :--- | :--- |
| 显式稠密矩阵乘法 | $O(BN^2)$ | $O(N^2)$ | 只适合微型验证；不应在实际大图上构造 |
| 直接二维卷积 | $O(BNK^2)$ | $O(K^2)$ | 小核通常更合适；实际工作区受库实现影响 |
| 同尺寸循环 FFT | $O(BN \log_2 N)$ | 缓存频率响应 $O(N)$ | 大核或重复施加算子时有优势；另需复数中间数组 |
| 可分离核的两次一维卷积 | $O(BNK)$ | $O(K)$ | 仅当核可分离；并非所有真实 PSF 都满足 |

拖动下方交互沙盒滑块，直观对比三种空间模糊实现随图像尺寸 $H$、波段数 $B$ 与核边长 $K$ 的运算量量级差异：

```il-sim
{
  "title": "空间模糊实现复杂度对比沙盒：直接卷积 vs 2D-FFT vs 显式稠密矩阵",
  "subtitle": "比较渐近运算量 O(B·N·K²)、O(B·N·log₂N) 与 O(B·N²)（其中 N = H²；注：实测速度还受硬件常数项影响）",
  "params": [
    { "id": "B", "label": "高光谱波段数 B", "min": 1, "max": 200, "step": 1, "value": 31 },
    { "id": "H", "label": "图像边长 H (=W)", "min": 16, "max": 512, "step": 16, "value": 128 },
    { "id": "K", "label": "PSF 核边长 K", "min": 3, "max": 31, "step": 2, "value": 9 }
  ],
  "metrics": [
    { "label": "直接卷积 B·N·K²", "expr": "B * (H^2) * (K^2) / 1000000", "unit": "M Ops", "precision": 2, "highlight": true },
    { "label": "2D-FFT B·N·log₂N", "expr": "B * (H^2) * (log(H^2) / log(2)) / 1000000", "unit": "M Ops", "precision": 2, "highlight": true },
    { "label": "显式稠密矩阵 B·N²", "expr": "B * (H^4) / 1000000000", "unit": "G Ops", "precision": 2 },
    { "label": "渐近比值 K² / log₂N", "expr": "(K^2) / (log(H^2) / log(2))", "unit": "×", "precision": 2 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "PSF 核边长 K",
    "yLabel": "运算量对数 log10(Ops)",
    "xMin": 3,
    "xMax": 31,
    "steps": 14,
    "yMin": 4,
    "yMax": 14,
    "series": [
      { "label": "直接卷积 log10(B·N·K²)", "expr": "log10(B * (H^2) * (x^2))", "color": "#f59e0b" },
      { "label": "2D-FFT log10(B·N·log₂N)", "expr": "log10(B * (H^2) * (log(H^2) / log(2)))", "color": "#6366f1" },
      { "label": "稠密矩阵 log10(B·N²)", "expr": "min(14, log10(B * (H^4)))", "color": "#ef4444" }
    ]
  },
  "insights": [
    { "when": "H >= 256", "text": "当 H ≥ 256 时，显式稠密矩阵 B·N² 飙升至数千 G Ops 且单矩阵存储超数 GB，工程上完全不可行！" },
    { "when": "K <= 5", "text": "极小核（K ≤ 5）下 K² 仅 9~25，虽然渐近量级接近 log₂N，但计入 FFT 复数变换常数项后，直接卷积实测往往更快。" },
    { "when": "K >= 11", "text": "较大核（K ≥ 11）下直接卷积随 K² 陡增，而 2D-FFT 运算量与 K 无关，且可缓存频率响应供多轮迭代复用。" }
  ]
}
```

**Boundary｜同尺寸 FFT 不可盲用的两条铁律**：
1. **可快速模糊不等于可稳定反卷积**：模糊核在某些高频处响应幅值极小，直接相除会剧烈放大噪声；且 $\mathbf{B}$ 可被 FFT 对角化不代表先模糊后采样的组合算子 $\mathbf{B}S$ 可被同一 FFT 对角化（下采样会耦合频率并产生混叠）。
2. **反射卷积不能直接套原尺寸 FFT**：必须先构造镜像延拓画布，再对延拓图做充分补零的线性卷积（至少 $(H+K-1)\times(W+K-1)$）并裁剪。

---

#### 3. 下采样 S：倍率和尺寸一样，像素中心仍可能对不齐

**Why｜传感器抽取的是一个确定网格。** “每隔 $r$ 个取一个”还没有定义第一点在哪里。首点差一个 HR 像素，就相当于低分像元间距的 $1/r$，会在边缘表现为系统性位移。

**What → How｜把整数相位写进算子 $S_\delta$。** 指定行列抽取相位 $\delta_u, \delta_v \in \{0, \dots, r-1\}$：

$$
y_\ell[m,n] = \widetilde z_\ell[rm+\delta_u,\ rn+\delta_v], \qquad 0\le m<h,\quad 0\le n<w
$$

按行优先展开索引 $p = (rm+\delta_u)W + (rn+\delta_v)$、$q = mw+n$，令 $S_\delta[p, q] = 1$（其余为 0），即得 $Y_\delta = Z\mathbf{B}S_\delta$。因此 `blur[:, 0::r, 0::r]` 与 `blur[:, 1::r, 1::r]` 输出尺寸相同，却是两个不同的采样算子！此外，转置 $S_\delta^\top$ 是把 LR 值散射回原采样位置、其余位置补零（伴随算子），**绝不能用 `bicubic` 上采样替代**。

**半像素中心对齐公式**：采用常见半像素约定（`align_corners=False`）时，输出中心 $m$ 对应的输入坐标为：

$$
u_{\mathrm{half}}(m) = \left(m + \frac{1}{2}\right)\frac{H}{h} - \frac{1}{2} = rm + \frac{r-1}{2}
$$

当 $r = 2$ 时是 $2m + 0.5$，既不是 `0::2` 也不是 `1::2`；而端点对齐（`align_corners=True`）时 $u_{\mathrm{corner}}(m) = \frac{m(H-1)}{h-1}$，间距一般也不等于 $r$。

| 操作 | 定义了什么 | 不能默认等同于什么 |
| :--- | :--- | :--- |
| PSF 卷积后整数相位抽取 | 明确指定模糊核、边界条件和抽取起点 | 另一个起点，或任意 resize |
| `bicubic`，无抗混叠选项 | 在插值核与坐标规则下重采样 | 真实传感器 PSF；缩小时也不保证充分抗混叠 |
| `bicubic`，开启抗混叠 | 重采样时引入与缩放有关的滤波 | 固定高斯 PSF 后的整数抽取；仍需核对坐标、边界 |
| PSF 卷积后再用抗混叠 resize | 两个滤波过程叠加 | 原本只模糊一次的物理模型，除非有意如此建模 |

**切块（Patching）相位一致性约束**：若全图行抽取相位为 $\delta_u$，裁切 Patch 的 HR 行起点为 $a$，则局部抽取起点必须满足 $\delta_u^{\mathrm{patch}} \equiv \delta_u - a \pmod r$（列方向同理）。优先全图退化后配对裁剪，并记录核数组、参考中心、倍率、相位、边界与库版本。

---

#### 4. 真实 SRF 建模：从响应曲线到 $R$，归一化需要物理前提

**Why｜宽通道测到的是一个波长区间的加权响应。** 真实响应存在不对称带形、通道重叠与弱尾部，且随卫星型号与像元位置变化，手工高斯曲线只能定义合成协议，不能自动代表真实传感器。

**What → How｜先选定数据单位，再按区间宽度离散化。** 在“以归一化响应加权的波段平均辐亮度”口径下：

$$
x_{k,p} = \frac{\int q_k(\lambda)L_p(\lambda)\,\mathrm d\lambda}{\int q_k(\lambda)\,\mathrm d\lambda}, \qquad
R_{k,j} = \frac{q_k(\lambda_j)\Delta\lambda_j}{\sum_{t=1}^{B}q_k(\lambda_t)\Delta\lambda_t}, \qquad
\underbrace{X}_{b\times HW} \approx \underbrace{R}_{b\times B}\underbrace{Z}_{B\times HW}
$$

此时满足非负性 $R_{k,j} \ge 0$ 与行归一化 $R\mathbf{1}_B = \mathbf{1}_b$。但**绝不能把“行和为 1”当成无条件物理定律**：
- 原始 DN 含增益、曝光与偏置，未定标时行和不必为 1；非零偏置需仿射模型；
- 辐亮度、反射率及不同等级产品不可混用；HSI 波段自身也有有限响应宽度；
- **预处理对角缩放一致性**：若分别对 HSI 和 MSI 做可逆对角缩放 $Z' = D_h Z,\ X' = D_m X$，则有效响应矩阵必须同步变为 **$R' = D_m R D_h^{-1}$**！各图独立 min-max 后直接沿用原 $R$ 会彻底破坏物理一致性。

---

#### 5. MSI 未覆盖的 HSI 波段：零空间外推盲区与双路一致性

**Why｜共享纹理不是额外观测。** 若目标 HSI 的第 $j$ 个波段完全不被 MSI 覆盖，则 $R$ 的第 $j$ 列全为零。取单位向量 $a = e_j \in \mathbb{R}^{B\times 1}$，再取空间退化零空间中的任意非零向量 $v \in \mathbb{R}^{HW\times 1}$（满足 $v^\top \mathbf{B}S = 0$，因 $hw < HW$ 必然存在），构造扰动 $\Delta Z = a v^\top \in \mathbb{R}^{B\times HW}$：

$$
R\Delta Z = (Ra)v^\top = 0, \qquad \Delta Z \mathbf{B}S = a(v^\top \mathbf{B}S) = 0
$$

因此 $Z$ 与 $Z + \Delta Z$ 产生**完全相同的两路理想观测**！

<details class="il-fold">
<summary>展开极简数值手算例：构造一个让 Y 和 X 同时“完全失明”的扰动 ΔZ</summary>

设 $B=3, b=1$，像素数 $HW=2$，下采样倍率 $r=2$（2 像素均值降为 1 像素）：
- 光谱响应 $R = [0.5,\ 0.5,\ 0]$（第 3 波段不被 MSI 覆盖，第 3 列为 0）；
- 空间退化 $\mathbf{B}S = [0.5,\ 0.5]^\top$。

取 $a = [0,\ 0,\ 1]^\top$，取空间高频零空间向量 $v = [1,\ -1]^\top$（满足 $v^\top \mathbf{B}S = 0.5 - 0.5 = 0$），构造：
$$
\Delta Z = a v^\top = \begin{bmatrix} 0 & 0 \\ 0 & 0 \\ 1 & -1 \end{bmatrix}
$$
验证两路观测变化：
- 光谱观测增量：$R \Delta Z = [0.5, 0.5, 0]\begin{bmatrix} 0 & 0 \\ 0 & 0 \\ 1 & -1 \end{bmatrix} = [0,\ 0]$（MSI 完全看不见！）；
- 空间观测增量：$\Delta Z \mathbf{B}S = \begin{bmatrix} 0 & 0 \\ 0 & 0 \\ 1 & -1 \end{bmatrix}\begin{bmatrix} 0.5 \\ 0.5 \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \\ 0 \end{bmatrix}$（LR-HSI 也完全看不见！）。

可见，未覆盖波段的高频细节无法由观测唯一决定，必须依赖光谱相关性或深度先验迁移——切不可把先验补全当成真实物理观测。

</details>

**两类不完整覆盖对比**：

| 情形 | 模型后果 | 合理处理方向 |
| :--- | :--- | :--- |
| 目标 HSI 有某段波长，但 MSI 在该段无响应 | $R$ 对应列为零或很弱，缺少直接高分光谱约束 | 明确哪些细节来自先验迁移，按覆盖区域分析可靠性 |
| MSI 某通道含有目标 HSI 范围之外的重要响应 | $X = RZ$ 缺少带外积分项 | 限定共同支撑或显式增加带外建模假设（勿直接截断重归一化） |
| HSI 内部坏波段被删除，但 MSI 对该区间仍有响应 | 删除后的 $RZ$ 不再包含该部分能量 | 同步删 $R$ 对应列并评估近似误差 |

---

#### 6. 真实退化失配：盲融合 vs 无监督的两个独立维度

在严格配准、相同辐射口径、共享空间退化与空间不变 SRF 的理想无噪条件下，可得不需要 HR-HSI GT 的**跨路退化一致性关系**（对应 HySure 式 10）：

$$
\underbrace{RY}_{b\times hw} = \underbrace{RZ}_{b\times HW}\underbrace{\mathbf{B}S}_{HW\times hw} = \underbrace{X\mathbf{B}S}_{b\times hw}
$$

| 维度 / 设定 | 关注的问题 | 不自动解决的事 |
| :--- | :--- | :--- |
| **非盲融合** | 算子给定，用观测恢复 $Z$ | 给定的算子可能与真实数据失配 |
| **盲 / 半盲融合** | 一个或多个退化算子未知，需要估计或适配 | 不代表一定没有训练 GT，也不自动消除几何误差 |
| **有监督融合** | 训练时存在目标 HR-HSI GT | 不代表测试场景的退化完全已知 |
| **无监督 / 自监督融合** | 缺少目标 GT，借助观测、先验及一致性学习或优化 | 可用已知退化，也可联合盲估计；**观测自洽是必要证据，不能替代真值正确性证明** |

---

### 1.2 代码实践 / 实验现象

**实验目的**：用 44 行纯 NumPy 脚本验证同一循环 PSF 下的“显式矩阵乘法＝空间真卷积＝FFT”，同时展示尺寸相同的不同抽样相位，以及反射和循环边界的差异。仅依赖 NumPy，使用 CPU、float64 和固定随机种子；这里的非对称核是教学构造，不对应某个真实传感器。

```python
import numpy as np
rng = np.random.default_rng(29)
H, W, L, r = 8, 10, 3, 2  # L 对应笔记中的波段数 B
z = rng.random((L, H, W))  # float64；各波段共享同一个 PSF
k = np.arange(1, 10, dtype=float).reshape(3, 3)  # 非对称核检出翻转错误
k /= k.sum()
def conv(a, mode="wrap"):
    p = np.pad(a, ((0, 0), (1, 1), (1, 1)), mode=mode)
    return sum(
        k[i, j] * p[:, 2-i:H+2-i, 2-j:W+2-j]
        for i in range(3) for j in range(3))
# 只在微型图上构造矩阵：每行是对应单位脉冲的卷积响应
Z = z.reshape(L, H*W)
E = np.eye(H*W)
Bmat = conv(E.reshape(H*W, H, W)).reshape(H*W, H*W)
spatial = conv(z)
dense = (Z @ Bmat).reshape(L, H, W)
# 先补到图像大小，再把核中心 (1,1) 移到 FFT 的空间原点
k0 = np.zeros((H, W))
k0[:3, :3] = k
k0 = np.roll(k0, (-1, -1), axis=(0, 1))
freq = np.fft.ifft2(np.fft.fft2(z) * np.fft.fft2(k0)).real
err_dense = np.max(np.abs(dense - spatial))
err_fft = np.max(np.abs(freq - spatial))
assert max(err_dense, err_fft) < 1e-12
# 相同倍率与输出尺寸，起点 (0,0) 和 (1,1) 仍是不同的 S
idx = np.arange(H*W).reshape(H, W)[::r, ::r].ravel()
S = E[:, idx]
y0 = spatial[:, ::r, ::r]
y1 = spatial[:, 1::r, 1::r]
assert np.allclose(Z @ Bmat @ S, y0.reshape(L, -1), atol=1e-12, rtol=0)
phase_gap = np.mean(np.abs(y0 - y1))
assert phase_gap > 1e-3
# 反射与循环边界仅在边缘分歧；内部区域应相同
reflected = conv(z, "reflect")
assert np.allclose(reflected[:, 1:-1, 1:-1], spatial[:, 1:-1, 1:-1])
boundary_gap = np.max(np.abs(reflected - freq))
assert boundary_gap > 1e-3
print("Z, Bmat, S, Y:", Z.shape, Bmat.shape, S.shape, y0.reshape(L, -1).shape)
print(f"matrix_vs_conv_max_abs = {err_dense:.3e}")
print(f"fft_vs_conv_max_abs = {err_fft:.3e}")
print(f"phase_00_vs_11_MAE = {phase_gap:.6f}; shapes = {y0.shape}, {y1.shape}")
print(f"reflect_vs_circular_max_abs = {boundary_gap:.6f}")
print("all assertions passed")
```

**实际运行结果**：Python 3.13.9、NumPy 2.3.5；脚本正常结束，全部断言通过。

| 检查项 | 实测结果 | 解释 |
| :--- | :--- | :--- |
| Z、**B**、S、Y 的维度 | `(3,80), (80,80), (80,20), (3,20)` | 3 个波段、8×10 HR 网格，经 2 倍抽取变成 4×5 LR 网格 |
| 显式矩阵 vs 空间卷积，最大绝对误差 | 2.220 × 10⁻¹⁶ | 构造的行向量矩阵表示与空间操作一致 |
| FFT vs 空间卷积，最大绝对误差 | 3.331 × 10⁻¹⁶ | 核中心、边界与轴一致时，在浮点精度内等价 |
| 相位 (0, 0) vs (1, 1)，MAE | 0.096880；两者均为 `(3,4,5)` | 输出 shape 相同不能证明采样网格一致 |
| 反射 vs 循环边界，最大绝对误差 | 0.339919 | 整图不等价；脚本同时断言无边界依赖的内部区域一致 |

**如何读代码**：`Bmat` 的第 $p$ 行是“只在输入第 $p$ 点放一个单位脉冲”后的输出，因而适用于 `Z @ Bmat`，不需要再转置；FFT 则独立按卷积定理实现。只在 80 个像素的微型实验里显式构造模糊矩阵 **B** 和采样矩阵 $S$；实际大图使用卷积 / FFT 与切片。

**实验边界**：上表是算子一致性与受控差异的数值证据，不是融合模型的性能指标；相位 MAE 和边界差异也不能换算成真实数据集的 PSNR 损失。本脚本未调用 `bicubic` 或加载真实 SRF，其坐标与物理边界见 1.1 节第 3~5 部分。

- 实验指标 / 对比图路径：数值结果见上表；本次不生成图像。

---

#### 7. 交互式即时自测与费曼检验

```il-quiz
{
  "title": "Day 2 核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "用同尺寸 2D-FFT 实现 PSF 模糊时，为什么必须先把小核补零到 H×W 再 roll(-c, -c) 移到 (0, 0)？",
      "options": [
        "为了减少浮点乘法次数",
        "为了让核的负偏移坐标环绕到 H×W 画布末端，与循环卷积定理的原点约定严格对齐，避免空间平移和相位误差",
        "为了让反射边界自动变成循环边界"
      ],
      "answer": 1,
      "explain": "FFT 默认 (0,0) 为卷积参考中心。若先对小核 ifftshift 再补零，负偏移索引会留在左上角内部而不是大画布末端，导致输出图像整体错位。"
    },
    {
      "q": "在行向量展开约定下，两张同尺寸低分图 blur[:, 0::2, 0::2] 与 blur[:, 1::2, 1::2] 有什么本质区别？",
      "options": [
        "没有任何区别，因为输出 shape 完全一样",
        "它们对应不同抽取相位的采样矩阵 S_δ，在边缘处产生系统性空间位移，不能互换",
        "前者等价于 align_corners=False，后者等价于 align_corners=True"
      ],
      "answer": 1,
      "explain": "r=2 时的半像素对齐坐标是 2m+0.5，既不是 0::2 也不是 1::2；且 0::2 与 1::2 之间相差 1 个 HR 像素（半个 LR 像素），会造成系统性配准错位。"
    },
    {
      "q": "如果目标 HSI 的第 j 个波段完全不被 MSI 覆盖（R 的第 j 列全为 0），关于该波段的融合重建以下哪项正确？",
      "options": [
        "只要退化一致性损失 ‖Y - ẐBS‖ + ‖X - RẐ‖ 降为 0，就能保证该波段的高频细节完全恢复正确",
        "该波段在空间退化零空间方向上的扰动 ΔZ = e_j vᵀ 对 Y 和 X 均不可见，高频细节必须依赖先验迁移而非直接观测",
        "说明 LR-HSI 中也完全没有第 j 个波段的任何数据"
      ],
      "answer": 1,
      "explain": "LR-HSI 仍提供第 j 波段的低分信息，但满足 vᵀBS=0 的空间高频分量同时落在 R 和 BS 的零空间中，观测自洽无法唯一确定这些细节。"
    }
  ]
}
```

**开放式费曼自测题（闭卷回答，先不填复盘）**

1. **物理直觉**：一幅图的左边很亮、右边很暗，同一归一化 PSF 分别采用循环与反射边界，右边缘为什么可能不同？为什么“核和为 1”不能证明两种实现等价？
2. **公式 / 维度推导**：从列向量形式的卷积出发，解释为什么行向量约定中的模糊矩阵 **B** 等于列向量算子 $C$ 的转置。再以“图像高 8、宽 10、3 个波段、2 倍下采样”为例，给出目标矩阵 $Z$、模糊矩阵 **B**、采样矩阵 $S$ 和低分观测 $Y$ 的维度；推导半像素约定下 2 倍缩小的输入坐标，说明它为何不能直接用两个整数起点之一替代。
3. **工程边界**：若目标 HSI 某段波长不被 MSI 覆盖，如何构造两路观测都看不到的扰动 $\Delta Z$？若又没有 HR-HSI GT，为什么仅把退化一致性损失降得很低，仍不足以证明核、位移和重建细节都正确？请同时区分盲融合与无监督。

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：循环边界（`wrap`）把左边缘的亮像素环绕接到右边缘外侧，导致右边缘被拉亮；反射边界（`reflect`）镜像复制右边缘附近的暗像素，右边缘保持偏暗。核和为 1 仅保证常量图不变，不决定边界外填入什么值，因此两种边界条件定义的是不同的线性算子。
2. **第 2 题要点**：列向量卷积写作 $\operatorname{vec}(\widetilde z_\ell) = C x_\ell$，两端转置得 $x_\ell^\top C^\top = (C x_\ell)^\top$，对比行向量约定 $x_\ell^\top \mathbf{B}$ 即得 $\mathbf{B} = C^\top$。当 $H=8, W=10, B=3, r=2$ 时，$N=80, hw=20$，维度依次为 $Z:(3,80)$、$\mathbf{B}:(80,80)$、$S:(80,20)$、$Y:(3,20)$。半像素约定 $u_{\mathrm{half}}(m) = rm + \frac{r-1}{2}$ 在 $r=2$ 时为 $2m+0.5$，落在整数网格中间，既不等于 `0::2` 也不等于 `1::2`。
3. **第 3 题要点**：取 $a = e_j$（未覆盖波段单位向量）和空间零空间向量 $v \neq 0$（$v^\top\mathbf{B}S = 0$），构造 $\Delta Z = a v^\top$，则 $R\Delta Z = 0$ 且 $\Delta Z\mathbf{B}S = 0$。无 GT 时，退化一致性损失低仅说明估计满足观测方程（必要条件），但无法消除零空间歧义以及“核平移吸收采样相位错位”的互相补偿。**盲融合**关注退化算子未知（可有或无 GT），**无监督**关注训练无 GT（退化算子可已知或未知），二者是两个正交维度。

</details>

## 2. 费曼复盘

- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览

共 6 张，均为 1080 × 1440 像素（3:4），以学术白、靛蓝与青蓝为统一视觉主题。

![01 封面：把卷积与 SRF 写成算子](../assets/cards/2026-11/2026-11-29_01_cover.png)

*01｜两路观测各自丢掉一个维度，融合要同时补回。*

![02 互相关与真卷积](../assets/cards/2026-11/2026-11-29_02_concept.png)

*02｜核翻转与否，决定结果是否整体错位。*

![03 同尺寸 FFT 的循环边界](../assets/cards/2026-11/2026-11-29_03_formula.png)

*03｜频域等价只对循环边界成立，反射边界在边缘分道。*

![04 四种实现写法与代价](../assets/cards/2026-11/2026-11-29_04_comparison.png)

*04｜两条代价曲线的交点，决定该换哪种实现。*

![05 三条路径的数值复核](../assets/cards/2026-11/2026-11-29_05_code.png)

*05｜显式矩阵、FFT 与真卷积应当落在同一结果上。*

![06 边界与零空间盲区](../assets/cards/2026-11/2026-11-29_06_summary.png)

*06｜能拟合两路观测，不等于能恢复那个立方体。*

> 卡片口径说明：行是波段、列是像素；粗体 **B** 为空间模糊算子，S 为下采样算子，R 为光谱响应矩阵。复杂度与误差数值均取自当日实测脚本，未作归一化之外的额外修饰。

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

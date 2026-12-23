---
date: 2026-12-09
week: Week 2
track: hsi-msi
secondaryTracks: [dl-math]
type: study
topic: Day 12 - LTMR：光谱子空间、非局部相似块聚簇与低多秩张量恢复
summary: 从 CSTF 全局低秩在复杂纹理下的局限出发，推导 LTMR 的子空间降维、非局部张量构造与低多秩正则，并实测验证。
tags: [HSI-MSI, LTMR, 非局部自相似, 张量多秩, 低秩先验]
status: draft
---

# 2026-12-09｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **从“全局低秩”跃迁到“非局部局部低秩”**：斜向街道、弯曲农田打破了 CSTF 的全局行/列低秩假设；LTMR 把全图最相似的 $K_i$ 个 $d\times d$ 小块叠成三阶张量 $\mathcal{R}_i(\mathcal{A}) \in \mathbb{R}^{d^2 \times K_i \times p}$，使斜向纹理前 2 奇异值能量占比从 `86.23%` 飙升至 **`97.35%`**，且**彻底摆脱了空间可分离 PSF 限制**。
> 2. **t-SVD 与加权核范数（W-TNN）的频域魔法**：沿第 3 维做 1D-FFT 后，三阶张量在频域自动解耦为 $p$ 个独立矩阵切片；对每个切片按“大奇异值给极小权重、小噪声奇异值给大权重”执行**加权奇异值软阈值（W-tSVT）**再 1D-IFFT 还原，既保真实纹理又强力去噪。
> 3. **传统优化的巅峰与算力天花板**：LTMR 稳居传统方法精度第一梯队，但每轮 ADMM 需对数百个非局部聚簇执行数千次矩阵 SVD，单张大图推理耗时长达数十秒至数分钟，且强依赖 HR-MSI 无噪配准聚簇——这直接宣告了 Week 3 深度学习与深度展开的必然登场。

**位置与权威来源**：Week 2 Day 5（张量分解代表方法下半篇），承接昨日 [CSTF 全局 Tucker 分解](./2026-12-08-cstf-tucker-tensor.md)，为明日传统方法全景总评收官。核心来源：**LTMR**（Dian & Li, *IEEE TNNLS* 2019）、**t-SVD 与张量核范数 TNN**（Kilmer & Martin, *LAA* 2011；Zhang et al., *CVPR* 2014）。

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [LTMR 官方源码仓库](https://github.com/renweidian/LTMR) | Dian & Li / GitHub | IEEE TIP 2019 子空间低多秩非局部张量恢复官方代码 |
| 必读 | [CSTF 官方源码仓库](https://github.com/renweidian/CSTF) | Dian et al. / GitHub | 对照前一天全局稀疏张量与 LTMR 块聚簇的差异 |
| 选读 | [CNN-FUS：用 CNN 去噪器替代传统张量先验](https://github.com/renweidian/CNN-FUS) | Dian et al. / GitHub | 同一作者团队从 LTMR 走向即插即用（PnP）深度学习的桥梁 |
| 选读 | [HySure 子空间正则代码](https://github.com/alfaiate/HySure) | Simões et al. / GitHub | 对比 SVD 光谱子空间提取在两种方法中的复用方式 |
| 选读 | [Hyperspectral-Image-Super-Resolution-Benchmark](https://github.com/junjun-jiang/Hyperspectral-Image-Super-Resolution-Benchmark) | Junjun Jiang / GitHub | 横向查看非局部张量方法在精度与耗时上的定位 |

</details>

---

#### 1. 为什么“非局部相似块张量”比“全局整图”低秩得多？

在真实航拍或卫星图像中，斜向公路、弯曲河道与交错屋顶导致整张大图的全局行/列相关性很弱（1.2 节实测：斜向条纹整图前 2 奇异值能量占比仅 `86.23%`）。但自然与遥感图像普遍拥有极强的**非局部自相似性（Non-Local Self-Similarity, NLSS）**——整幅图里反复出现大量结构几乎相同的局部小块（同一栋楼的窗户、同一条马路的边缘、同一片农田的垄沟）。

把这 $K_i$ 个长得最像的 $d\times d$ 局部小块从全图各处提取出来，叠成一个三阶张量 $\mathcal{R}_i(\mathcal{A}) \in \mathbb{R}^{d^2 \times K_i \times p}$：
- **模-1（$d^2$，块内空间像素）**：所有切片共享同一局部边缘方向；
- **模-2（$K_i$，相似块索引）**：$K_i$ 个列向量彼此高度线性相关、几乎成比例；
- **模-3（$p$，子空间通道）**：各特征图跨通道共享相同的地物边界。

因此该局部张量在三个维度上同时呈现极强冗余（1.2 节实测前 2 奇异值能量占比跃升至 **`97.35%`**）。

---

#### 2. t-SVD、1D-FFT 频域解耦与加权张量核范数 W-TNN（含算账与手算例）

##### 2.1 基于 t-product 的 t-SVD 与张量多秩（Tensor Multi-Rank）
传统 Tucker 秩是三维模展开秩的三元组，直接最小化三方向核范数加权和往往存在权重难调与次优问题。Kilmer & Martin (2011) 基于循环卷积乘法（t-product）定义了三阶张量 $\mathcal{T} \in \mathbb{R}^{n_1 \times n_2 \times n_3}$ 的 **t-SVD**：

$$
\mathcal{T} = \mathcal{U} * \mathcal{S} * \mathcal{V}^\top
$$

其中 $*$ 表示沿第 3 维的块循环张量乘法。因为循环卷积在傅里叶域等价于逐点乘积，计算 t-SVD 与其核范数近端算子（**t-SVT**）只需三步：
1. **沿模-3 做 1D-FFT**：$\overline{\mathcal{T}} = \operatorname{fft}(\mathcal{T}, [], 3) \in \mathbb{C}^{n_1 \times n_2 \times n_3}$；
2. **频域正面切片解耦**：第 $k$ 个正面切片 $\overline{\mathcal{T}}^{(k)} \in \mathbb{C}^{n_1 \times n_2}$ 彼此完全独立，分别做常规矩阵 SVD：$\overline{\mathcal{T}}^{(k)} = \overline{U}^{(k)} \overline{\Sigma}^{(k)} (\overline{V}^{(k)})^{\mathsf{H}}$；**张量多秩**即全部切片的矩阵秩向量 $\bigl(\operatorname{rank}(\overline{\mathcal{T}}^{(1)}), \dots, \operatorname{rank}(\overline{\mathcal{T}}^{(n_3)})\bigr)$；
3. **加权奇异值软阈值（W-TNN）+ 1D-IFFT 还原**：对每个切片的奇异值 $\sigma_j^{(k)}$ 施加**反比自适应权重** $w_j^{(k)} = \frac{c}{\sigma_j^{(k)} + \varepsilon}$ 进行软阈值收缩 $\tilde{\sigma}_j^{(k)} = \max(\sigma_j^{(k)} - w_j^{(k)},\; 0)$，拼回后沿模-3 做 `ifft` 取实部即得去噪张量！

<details class="il-fold">
<summary>展开具体数值手算例：非局部张量 (36, 40, 8) 复杂度账单 + TNN vs W-TNN 收缩对比</summary>

1. **非局部张量维度与算力账单（以 $256\times 256\times 31$ CAVE 图像为例）**：
   - 取子空间维度 $p=8$、小块边长 $d=6$（$d^2=36$）、每组相似块数 $K_i=40$、全图聚簇数 $C=100$、ADMM 迭代 $30$ 步：
   - 单个非局部张量形状为 **$(36,\ 40,\ 8)$**；
   - 单个 $36\times 40$ 频域切片做一次矩阵 SVD 约需 $36^2 \times 40 = 51{,}840$ 次基础浮点操作；
   - 利用实张量 FFT 的共轭对称性，8 个切片中实际只需对 $\lceil(8+1)/2\rceil = 5$ 个切片求 SVD（约 $2.59\times 10^5$ ops/组）；若不先做 SVD 子空间降维（直接用 $B=31$），则需 16 个切片 SVD，算力暴涨 **$3.2\times$**（对 $B=103$ 卫星数据则暴涨 **$10\times$** 以上）；
   - 即使降维到 $p=8$，跑完 $C=100$ 组 × $30$ 轮 ADMM 仍需执行 **$15{,}000$ 次矩阵 SVD**——这就是传统 LTMR 推理耗时几十秒的根源！

2. **普通 TNN vs 加权 W-TNN 数值对比**：
   设某频域切片的奇异值为 $\sigma = [12.0,\ 3.5,\ 0.4,\ 0.2]$（前两个为真实纹理，后两个为高斯噪声）：
   - **普通等权 TNN（固定阈值 $\tau = 1.5$）**：
     $\tilde{\sigma} = \max(\sigma - 1.5,\; 0) = [\mathbf{10.5},\ 2.0,\ 0,\ 0]$。虽然清掉了噪声，但主结构 $\sigma_1 = 12.0$ 被白白砍掉 $1.5$（造成 $12.5\%$ 对比度衰减偏差）！
   - **LTMR 加权 W-TNN（取 $w_j = \frac{1.0}{\sigma_j + 0.1}$）**：
     - $\sigma_1 = 12.0 \Rightarrow w_1 = \frac{1.0}{12.1} \approx 0.083 \Rightarrow \tilde{\sigma}_1 = \mathbf{11.92}$（主结构几乎零损耗！）；
     - $\sigma_2 = 3.5 \Rightarrow w_2 = \frac{1.0}{3.6} \approx 0.278 \Rightarrow \tilde{\sigma}_2 = \mathbf{3.22}$；
     - $\sigma_3 = 0.4 \Rightarrow w_3 = \frac{1.0}{0.5} = 2.00 > 0.4 \Rightarrow \mathbf{0}$（噪声彻底清零！）；
     - $\sigma_4 = 0.2 \Rightarrow w_4 = \frac{1.0}{0.3} = 3.33 > 0.2 \Rightarrow \mathbf{0}$（噪声彻底清零！）。

</details>

---

#### 3. LTMR 完整优化目标与全流程（交互分步推演 + 参数沙盒）

将非局部低张量多秩先验代入双路物理退化模型（**支持任意通用空间模糊下采样 $\mathbf{B}S$**，不再受限于 CSTF 的可分离 PSF）：

$$
\min_{\mathcal{A}}\;
\underbrace{\frac{1}{2}\|Y - E \mathcal{A}_{(3)} \mathbf{B} S\|_F^2}_{\text{LR-HSI 空间保真}}
+ \underbrace{\frac{1}{2}\|X - R E \mathcal{A}_{(3)}\|_F^2}_{\text{HR-MSI 光谱保真}}
+ \underbrace{\lambda \sum_{i=1}^{C} \bigl\|\mathcal{R}_i(\mathcal{A})\bigr\|_{\text{W-TNN}}}_{\text{非局部低张量多秩先验}}
$$

点击下方分步推演器，逐步追踪 LTMR 从输入观测到迭代收敛的完整流水线：

<div class="il-stepper" data-title="LTMR 全流程分步推演（SVD → HR-MSI 聚簇 → t-SVT → 聚合）">
<section data-step="1. LR-HSI 光谱子空间降维">

- 对 LR-HSI ($Y \in \mathbb{R}^{B \times hw}$) 做 SVD，截取前 $p \ll B$ 个正交左奇异向量固定为光谱基 $E \in \mathbb{R}^{B \times p}$（$E^\top E = I_p$）；
- 将高分立方体表示为 $\mathcal{Z} = \mathcal{A} \times_3 E$，后续全部非局部聚簇与张量恢复仅在紧凑特征张量 $\mathcal{A} \in \mathbb{R}^{H \times W \times p}$ 上进行，计算量缩小约 $B/p$ 倍并完成隐式光谱降噪。

</section>
<section data-step="2. HR-MSI 引导非局部块聚簇">

- **为什么用 HR-MSI ($\mathcal{X}$) 而不是 LR-HSI 找相似块？** LR-HSI 空间严重模糊，根本找不到精准高分边缘匹配；
- 在清晰的 HR-MSI ($\mathcal{X} \in \mathbb{R}^{H\times W\times b}$) 上滑窗切出所有 $d \times d$ 重叠小块，通过 $k$-means / K-NN 欧氏距离划分为 $C$ 个相似簇；
- 记住每簇小块的空间坐标索引，映射到 $\mathcal{A}$ 上即可按需抽出 $C$ 组三阶非局部张量 $\mathcal{R}_i(\mathcal{A}) \in \mathbb{R}^{d^2 \times K_i \times p}$。

</section>
<section data-step="3. 1D-FFT 频域加权 t-SVT 去噪">

引入 ADMM 辅助变量 $\mathcal{V} = \mathcal{A}$ 与缩放对偶变量 $\mathcal{D}$。在 $\mathcal{V}$-子问题中，对每组抽取张量 $\mathcal{T}_i = \mathcal{R}_i(\mathcal{A} + \mathcal{D}) \in \mathbb{R}^{d^2 \times K_i \times p}$ 并行执行：
1. 沿第 3 维做 `1D-FFT` 得 $\overline{\mathcal{T}}_i$；
2. 对每个正面切片做矩阵 SVD 并按 $w_j = c / (\sigma_j + \varepsilon)$ 执行加权奇异值软阈值；
3. 沿第 3 维做 `1D-IFFT` 取实部，得到去噪后的非局部块张量 $\widehat{\mathcal{T}}_i$。

</section>
<section data-step="4. 重叠块聚合 + Sylvester 物理保真步">

1. **重叠块加权聚合**：将 $C$ 组去噪小块放回原像素坐标，对被多个重叠小块覆盖的像素按覆盖次数求平均，组装出完整去噪特征张量 $\mathcal{V}$；
2. **全局物理保真步（更新 $\mathcal{A}$）**：合并双路数据保真项与二次罚项 $\frac{\mu}{2}\|\mathcal{A} - \mathcal{V} + \mathcal{D}\|_F^2$，化为标准 **Sylvester 方程**，利用循环模糊的 2D-FFT 对角化与小矩阵特征分解闭式更新 $\mathcal{A}$；
3. **对偶更新与循环**：$\mathcal{D} \leftarrow \mathcal{D} + \mathcal{A} - \mathcal{V}$，重复步骤 3–4 直至收敛，最终输出 $\widehat{\mathcal{Z}} = \mathcal{A} \times_3 E$。

</section>
</div>

##### 交互式参数沙盒：块大小 $d$、相似块数 $K$ 与子空间维度 $p$ 的算力与低秩权衡

拖动下方滑块，观察局部块边长 $d$（按 $d^4$ 量级拉升 SVD 算力！）、相似块数 $K$ 与子空间维度 $p$ 对**单组 t-SVD 算力**与**非局部低秩集中度**的联动影响：

```il-sim
{
  "title": "LTMR 非局部张量参数 (d, K, p) 算力与低秩收益沙盒",
  "subtitle": "调节局部块边长 d、聚簇大小 K 与子空间维度 p，直观对比子空间 LTMR vs 全波段 (B=31) 的 t-SVD 算力爆炸曲线",
  "params": [
    { "id": "d", "label": "局部块边长 d", "min": 4, "max": 12, "step": 1, "value": 6 },
    { "id": "K", "label": "聚簇相似块数 K", "min": 10, "max": 80, "step": 5, "value": 20 },
    { "id": "p", "label": "子空间维度 p", "min": 2, "max": 20, "step": 1, "value": 4 }
  ],
  "metrics": [
    { "label": "非局部张量元素数 (d²·K·p)", "expr": "d * d * K * p", "precision": 0 },
    { "label": "单组 t-SVD 算力估算", "expr": "p * min(d * d, K)^2 * max(d * d, K) / 1000", "unit": "k ops", "precision": 1, "highlight": true },
    { "label": "相对全波段 (B=31) 加速比", "expr": "31 / p", "unit": "×", "precision": 1 },
    { "label": "估算非局部低秩能量集中度", "expr": "min(99.5, 86 + 13 * (1 - exp(-K / 12)) * exp(-(d - 4) / 18))", "unit": "%", "precision": 1 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "局部块边长 d",
    "yLabel": "单组 t-SVD 算力 (k ops)",
    "xMin": 4,
    "xMax": 12,
    "steps": 8,
    "yMin": 0,
    "yMax": 2500,
    "series": [
      { "label": "子空间 LTMR（当前 p）", "expr": "min(2500, p * min(x * x, K)^2 * max(x * x, K) / 1000)", "color": "#6366f1" },
      { "label": "不做子空间降维（B=31）", "expr": "min(2500, 31 * min(x * x, K)^2 * max(x * x, K) / 1000)", "color": "#ef4444" }
    ]
  },
  "insights": [
    { "when": "d >= 10", "text": "算力爆炸警告！d² 达到 100+，单组 t-SVD 算力随 d⁴ 急剧飙升，且大块更难在全图找到高度相似的局部匹配，低秩集中度反降！" },
    { "when": "K < 15", "text": "相似块数 K 偏少：虽然单组计算很快，但统计冗余不足，对强高斯噪声的抑制能力会明显打折。" },
    { "when": "p >= 14", "text": "子空间维度 p 过大，相对全波段 B=31 的加速红利所剩无几，且高维噪声通道会拖累 t-SVT 去噪精度。" },
    { "when": "d <= 8", "text": "经典甜点区（d=6~8, K=20~50, p=4~10）：兼顾高非局部低秩集中度与可控的单组 t-SVD 计算开销。" }
  ]
}
```

---

#### 4. Global Tucker (CSTF) vs Nonlocal Multi-Rank (LTMR) 决策级横评与瓶颈

<div class="il-tabs" data-title="张量融合方法全景对比与 LTMR 现实瓶颈">
<section data-tab="Global Tucker (CSTF) vs Nonlocal (LTMR)">

| 对比维度 | **CP 分解** | **CSTF（全局 Tucker，2018）** | **LTMR（子空间 + 非局部多秩，2019）** |
| :--- | :--- | :--- | :--- |
| **低秩先验粒度** | 全局秩-1 张量之和 | 全局行 × 列 × 光谱核心稀疏 | **光谱子空间 + 非局部相似块局部多秩** |
| **空间退化限制** | 通常需空间可分离 | **强依赖空间可分离 PSF** | **支持任意通用空间模糊 $\mathbf{B}S$** |
| **复杂斜向纹理能力** | 弱 | 中（受限于全局行列结构） | **强**（传统方法精度天花板梯队） |
| **单图推理耗时** | 较快 | 中等 | **很慢**（每轮需对数百组张量做 t-SVD） |

</section>
<section data-tab="LTMR 两大现实瓶颈（引出深度学习）">

1. **计算耗时高昂**：单张 $512 \times 512$ 遥感图往往包含数百个非局部聚簇组，每次 ADMM 迭代都要做数百次 SVD，单图推理动辄数十秒至数分钟，完全无法满足星上或大规模遥感实时生产需求。
2. **聚簇脆弱性与手工超参链**：高度依赖 HR-MSI 做非局部块匹配——一旦 HR-MSI 含强噪声、或与 LR-HSI 存在亚像素未配准（Unregistered），聚簇本身就会引入错误结构；同时 $(p, d, K, C, \lambda, \mu)$ 调参链条很长。

> **衔接下一课（Week 2 Day 6）**：明天是传统方法模块的大总结——我们将输出《传统 HSI-MSI 融合方法全景对比表（CNMF / HySure / CSTF / LTMR）》，彻底讲透“为什么传统先验做到极致后，依然必须走向深度学习与深度展开（Deep Unfolding）”。

</section>
</div>

---

### 1.2 代码实践 / 实验现象

**实验目的**：用约 40 行纯 NumPy 脚本实测 LTMR 的两大核心机制：① 在带斜向重复条纹的 4 通道特征张量上，定量对比 **“全局整图 SVD” vs “非局部相似块张量 SVD”** 的前 2 奇异值能量占比；② 手写 **t-SVT（1D-FFT $\to$ 切片 SVD 软阈值 $\to$ 1D-IFFT）** 近端算子，在含噪（$\sigma = 0.08$）非局部三阶张量 `(36, 20, 4)` 上验证无监督张量降噪增益。

```python
import sys, numpy as np

print("Python:", sys.version.split()[0], "| NumPy:", np.__version__)
rng = np.random.default_rng(12)

# 1. 构造含斜向重复纹理的 4 通道子空间特征张量 A_clean (32, 32, 4) 与含噪版本
H, W, p = 32, 32, 4
yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
diag_pat = 0.45 + 0.35 * np.sin(8 * np.pi * (xx + yy)) * ((xx + yy) < 1.35) + 0.15 * np.cos(6 * np.pi * (xx - yy))
A_clean = np.stack([diag_pat * c for c in [1.0, 0.85, 0.65, 0.45]], axis=-1)
A_noisy = A_clean + rng.normal(0.0, 0.08, size=A_clean.shape)

# 2. 提取重叠 6x6 小块，为第 0 块寻找 K=20 个最相似非局部块组成三阶张量 (d^2, K, p)
d, K = 6, 20
p_clean = np.stack([A_clean[y:y+d, x:x+d, :].reshape(d*d, p) for y in range(0, H-d+1, 2) for x in range(0, W-d+1, 2)])
p_noisy = np.stack([A_noisy[y:y+d, x:x+d, :].reshape(d*d, p) for y in range(0, H-d+1, 2) for x in range(0, W-d+1, 2)])
top_idx = np.argsort(np.linalg.norm(p_clean - p_clean[0:1], axis=(1, 2)))[:K]
T_clean = np.transpose(p_clean[top_idx], (1, 0, 2))  # (36, 20, 4)
T_noisy = np.transpose(p_noisy[top_idx], (1, 0, 2))

# 对比全局整图 vs 非局部相似块张量的前 2 奇异值能量占比
s_g = np.linalg.svd(A_clean[:, :, 0], compute_uv=False)
s_nl = np.linalg.svd(T_clean[:, :, 0], compute_uv=False)
print(f"斜向纹理前 2 奇异值能量占比: 全局整图={np.sum(s_g[:2]**2)/np.sum(s_g**2)*100:.2f}% | 非局部块张量={np.sum(s_nl[:2]**2)/np.sum(s_nl**2)*100:.2f}%")

# 3. t-SVD 张量核范数近端算子 (t-SVT): 沿第 3 维 1D-FFT -> 逐切片 SVD 软阈值 -> 1D-IFFT
def t_svt(tensor, tau):
    T_fft = np.fft.fft(tensor, axis=2)
    T_out = np.zeros_like(T_fft)
    for k in range(tensor.shape[2]):
        U, s, Vt = np.linalg.svd(T_fft[:, :, k], full_matrices=False)
        T_out[:, :, k] = (U * np.maximum(s - tau, 0.0)[None, :]) @ Vt
    return np.fft.ifft(T_out, axis=2).real

T_denoised = t_svt(T_noisy, tau=1.8)
psnr = lambda ref, est: float(10.0 * np.log10(1.0 / np.mean((ref - est) ** 2)))
print(f"非局部三阶张量 {T_noisy.shape}: t-SVT 降噪前 PSNR={psnr(T_clean, T_noisy):.2f} dB -> 降噪后 PSNR={psnr(T_clean, T_denoised):.2f} dB")
```

**实际运行结果**（本地环境：Python 3.13.9、NumPy 2.3.5）：

| 检查项 | 实测结果 | 物理与数学解读 |
| :--- | :--- | :--- |
| **斜向纹理前 2 奇异值能量占比** | 全局整图 **`86.23%`** vs 非局部块张量 **`97.35%`** | 证明全局不低秩的斜向纹理经非局部相似块聚簇后呈现极强低秩性 |
| **非局部张量尺寸** | `(36, 20, 4)`（$d^2=36,\ K=20,\ p=4$） | 将空间块内像素、相似块数量与子空间通道统一为三阶张量 |
| **t-SVT 频域奇异值软阈值** | PSNR 从 `22.03 dB` $\to$ **`25.10 dB`**（`+3.07 dB`） | 单次无监督 t-SVT 即可显著滤除高斯噪声（改用加权收缩后增益更高） |

- **实验边界**：本脚本聚焦验证 LTMR 最核心的“非局部低秩假设”与 `t-SVT` 频域近端算子，未嵌入完整全图多组聚簇与 Sylvester 数据保真交替循环；完整 LTMR 需在每轮迭代中对所有聚簇组执行加权 t-SVT 并做重叠块聚合。
- 实验指标 / 对比图路径：数值结果见上表；本次不生成图像。

---

#### 5. 交互式即时自测与费曼检验

```il-quiz
{
  "title": "Day 12 核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "LTMR 在构造非局部相似块张量 R_i(A) ∈ R^(d² × K_i × p) 时，为什么坚持在 HR-MSI (X) 上做相似块聚类，而不是在 LR-HSI (Y) 上聚类？",
      "options": [
        "因为 HR-MSI 波段数更多，光谱信息更丰富",
        "因为 LR-HSI 空间严重模糊、高频边缘早已糊成一片，无法准确匹配高分局部几何结构，而 HR-MSI 拥有清晰的高分空间纹理",
        "因为 LR-HSI 无法计算欧氏距离"
      ],
      "answer": 1,
      "explain": "非局部聚簇依赖清晰的高空间分辨率结构特征；HR-MSI 具备完整的 H×W 高分几何细节，聚类出的相似块索引直接映射到低维特征张量 A 上即可精准分组。"
    },
    {
      "q": "在 t-SVT 近端算子中，沿张量第 3 维执行 1D-FFT 的核心数学作用是什么？",
      "options": [
        "把空间域模糊核变成对角矩阵",
        "把三阶张量的块循环乘积（t-product）在频域彻底解耦为 p 个相互独立的二维矩阵正面切片，从而逐切片做常规 SVD 软阈值",
        "把复数矩阵转换成实数稀疏矩阵"
      ],
      "answer": 1,
      "explain": "t-product 本质是沿第 3 维的循环卷积；经过沿模-3 的 1D-FFT 后，各频域正面切片完全独立，可直接逐片执行矩阵 SVD 收缩再 1D-IFFT 还原。"
    },
    {
      "q": "LTMR 相比普通等权张量核范数（TNN）改用加权核范数（W-TNN，权重与奇异值成反比），最直接的好处是什么？",
      "options": [
        "大奇异值对应真实地物结构，赋予极小惩罚以减少对比度衰减偏差；小奇异值对应噪声，赋予大惩罚以彻底清零",
        "可以省去 1D-FFT 和 1D-IFFT 步骤",
        "可以把非凸优化变成全局凸优化"
      ],
      "answer": 0,
      "explain": "普通 TNN 对所有奇异值减去相同阈值 τ，会连带削弱代表主结构的大奇异值；W-TNN 用 w_j = c/(σ_j + ε) 实现了“保大压小”，更逼近真实秩函数。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **物理与几何直觉**：为什么面对斜向街道和零散屋顶时，CSTF 的全局 Tucker 低秩效果会变差，而 LTMR 把局部相似块聚在一起后低秩性立刻大幅提升？为什么 LTMR 坚持在 HR-MSI 上而不是 LR-HSI 上做相似块聚类？
2. **算法与维度推导**：不看笔记，说明 LTMR 非局部三阶张量 $\mathcal{R}_i(\mathcal{A}) \in \mathbb{R}^{d^2 \times K_i \times p}$ 三个维度的物理含义；简述 `t-SVT`（1D-FFT $\to$ 切片 SVD 软阈值 $\to$ 1D-IFFT）的计算流程。
3. **工程与演进边界**：LTMR 已经摆脱了 CSTF 的空间可分离 PSF 限制、且精度极高，为什么工业界和最新科研论文依然要转向深度学习（CNN / Deep Unfolding / Transformer）？请从推理耗时、超参敏感度与非理想场景（强噪声/未配准）三个角度作答。

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：全局 Tucker 依赖整图沿水平/垂直坐标轴的全局重复性，斜向道路与零散屋顶破坏了全局低秩；而局部 $d\times d$ 纹理在整幅图中大量重复出现，把最相似的 $K_i$ 块叠在一起后，列与列高度线性相关，局部张量立刻极度低秩。坚持在 HR-MSI 上聚簇是因为 LR-HSI 空间模糊、边缘丢失，只有 HR-MSI 保留了清晰的高分空间几何结构。
2. **第 2 题要点**：$d^2$ 是单个 $d\times d$ 局部小块拉直后的空间像素数，$K_i$ 是第 $i$ 个聚簇内的相似块数量，$p$ 是 SVD 光谱子空间维度。`t-SVT` 流程：① 沿第 3 维做 1D-FFT 将张量变换到频域；② 对每个独立的 $d^2 \times K_i$ 频域正面切片做矩阵 SVD 并对奇异值执行（加权）软阈值收缩；③ 沿第 3 维做 1D-IFFT 取实部还原回空域。
3. **第 3 题要点**：① **推理耗时**：单张大图含数百聚簇组，每轮 ADMM 需数百次 SVD，单图推理需数十秒至数分钟，无法实时部署；② **超参链长**：$(p, d, K, C, \lambda, \mu)$ 调参繁琐且随场景漂移；③ **非理想场景脆弱**：HR-MSI 含强噪声或与 LR-HSI 存在亚像素未配准时，聚簇匹配会引入错误先验，而深度展开/网络可端到端学习鲁棒多尺度特征与隐式对齐。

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

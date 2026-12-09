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

## 1. 晨间复习（15 分钟）
- [ ] **前 6 分钟：复看昨日笔记核心要点**（[2026-12-08 三阶张量 Tucker 分解与 CSTF](./2026-12-08-cstf-tucker-tensor.md#21-论文--理论要点)，昨日尚为草稿未出图）。闭卷口头回答：① 模-3 展开 $\mathcal{Z}_{(3)}$ 与 Week 1 矩阵 $Z$ 是什么关系？② 为什么说 CSTF 强依赖“空间可分离 PSF”和“全局行/列低秩”两大假设？
- [ ] **随后 6 分钟：抽查复习池待复习条目**（[REVIEW_POOL.md](../plan/REVIEW_POOL.md)，`H-01`、`A-01` 当前仍待更新）：快速闭卷核对 `SAM` vs `ERGAS` 与 `Workflow` vs `Agent` 的核心分界。
- [ ] **最后 3 分钟：带着问题进正文**。一幅遥感图里有一条 45° 斜向公路，整张图的全局行和列一点都不低秩——但如果我们把整张图切成无数个 $6\times 6$ 小块，把长得最像的斜向公路小块挑出来叠在一起，这个“局部小张量”会低秩吗？
- 发现仍模糊的点（学完后决定是否同步登记到 `plan/REVIEW_POOL.md`）：

## 2. 今日核心学习内容（原始记录）

### 2.1 论文 / 理论要点

**今日位置与目标**：按照 [PLAN.md](../plan/PLAN.md) 与 [hsi_msi_fusion/README.md](../hsi_msi_fusion/README.md)，今天是 Week 2 Day 4–5（张量分解代表方法）的下半篇。昨天 CSTF 让我们见识了三阶张量 Tucker 分解的威力，但也暴露了**全局行列低秩在复杂斜向纹理下失效**、以及**强依赖空间可分离 PSF** 两大短板。今天精读传统高光谱融合巅峰代表作之一 **LTMR（Low Tensor Multi-Rank）**，看它如何把 **“光谱子空间 + 非局部自相似块聚簇 + 低张量多秩（t-SVD）”** 融为一炉。

**权威来源定位**：
- 原始论文：Dian & Li (2019, *IEEE TNNLS*) *Hyperspectral Image Super-Resolution via Subspace-Based Low Tensor Multi-Rank Regularization*（**LTMR**）。
- 张量奇异值分解（t-SVD）与张量多秩理论基础：Kilmer & Martin (2011, *Linear Algebra and its Applications*)；Zhang et al. (2014, *CVPR*) Tensor Nuclear Norm (TNN)。

---

#### 1. Why：为什么“非局部相似块张量”比“全局整图”低秩得多？

**直觉反差**：在真实航拍或卫星图像中，斜向街道、弯曲农田、交错屋顶让整张大图的全局行/列相关性很弱（2.2 节实测：斜向条纹整图前 2 奇异值能量占比仅 `86.23%`）。但自然与遥感图像普遍具备极强的**非局部自相似性（Non-Local Self-Similarity, NLSS）**——整幅图里反复出现成百上千个结构几乎相同的局部小块（如同一栋楼的窗户、同一条马路的边缘、同一片农田的垄沟）。

把这 $K$ 个长得几乎一样的 $d\times d$ 小块从全图各处“揪出来”叠成一个三阶张量 $\mathcal{P}_i \in \mathbb{R}^{d^2 \times K \times p}$，它同时具备：
- **模-1（空间块内）**：局部几何结构一致；
- **模-2（相似块之间）**：$K$ 个切片高度冗余、几乎成比例；
- **模-3（光谱子空间）**：跨通道共享边界。

于是这个非局部张量的低秩性比整幅大图强出一个量级（2.2 节实测前 2 奇异值能量占比飙升至 `97.35%`）！

---

#### 2. What & How：LTMR 的三步核心架构

LTMR 巧妙地把 **HySure 的光谱子空间**、**HR-MSI 引导的非局部聚簇** 与 **t-SVD 低张量多秩先验** 串联起来：

##### Step 1：SVD 光谱子空间降维（沿用 HySure）
从 LR-HSI ($Y \in \mathbb{R}^{B \times hw}$) 用 SVD 提取正交光谱基 $E \in \mathbb{R}^{B \times p}$（$E^\top E = I_p,\ p \ll B$），将目标立方体表示为：

$$
\underbrace{\mathcal{Z}}_{H \times W \times B} = \underbrace{\mathcal{A}}_{H \times W \times p} \times_3 \underbrace{E}_{B \times p}
\qquad \Longleftrightarrow \qquad
\underbrace{Z}_{B \times HW} = \underbrace{E}_{B \times p} \cdot \underbrace{A}_{p \times HW}
$$

只对低维特征张量 $\mathcal{A} \in \mathbb{R}^{H \times W \times p}$ 做非局部搜索与张量恢复，直接把计算量缩小 $B/p$ 倍（约 10 倍），同时完成隐式光谱降噪。

##### Step 2：用清晰 HR-MSI ($\mathcal{X}$) 引导非局部相似块聚簇
- **为什么不在 LR-HSI 上找相似块？** LR-HSI 空间模糊，边缘早已糊成一片，根本找不准高分相似块。
- **LTMR 的妙招**：直接在高空间分辨率的 **HR-MSI ($\mathcal{X} \in \mathbb{R}^{H\times W\times b}$)** 上滑动切出所有 $d \times d$ 重叠小块，利用 $k$-means（或 K-NN 欧氏距离）将全图小块聚成 $C$ 个相似组。
- 将第 $i$ 组相似块的空间坐标索引直接映射到特征张量 $\mathcal{A}$ 上，提取并堆叠为三阶非局部张量：
  $$
  \mathcal{R}_i(\mathcal{A}) \in \mathbb{R}^{d^2 \times K_i \times p}, \qquad i = 1, \dots, C
  $$
  （其中 $d^2$ 是单个 $d\times d$ 块拉直后的空间像素数，$K_i$ 是第 $i$ 组内的相似块个数，$p$ 是子空间维度。）

##### Step 3：低张量多秩（Low Tensor Multi-Rank）与 t-SVD 收缩
传统 Tucker 秩是三维模展开秩的三元组，求解仍偏复杂；**张量多秩（Tensor Multi-Rank，基于 t-SVD）**给出了一种极优雅的频域分解：
1. 对三阶张量 $\mathcal{T} \in \mathbb{R}^{n_1 \times n_2 \times n_3}$ 沿第 3 维做 **1D-FFT**：$\overline{\mathcal{T}} = \operatorname{fft}(\mathcal{T}, [], 3)$；
2. 频域中每个正面切片 $\overline{\mathcal{T}}^{(k)} \in \mathbb{C}^{n_1 \times n_2}$ 彼此完全解耦！**张量多秩**就是由全部正面切片的矩阵秩组成的向量 $\bigl(\operatorname{rank}(\overline{\mathcal{T}}^{(1)}), \dots, \operatorname{rank}(\overline{\mathcal{T}}^{(n_3)})\bigr)$；
3. 作为非凸秩函数的凸/加权代理，对每个频域切片执行奇异值软阈值收缩（**t-SVT**，原论文进一步采用加权核范数：大奇异值对应真实结构、给极小惩罚，小奇异值对应噪声、给大惩罚），最后沿第 3 维做 **1D-IFFT** 还原回空域！

---

#### 3. How：LTMR 完整优化目标与 ADMM/HQS 交替求解

将非局部低多秩先验代入双路物理退化模型（注意：**不再需要 CSTF 的空间可分离 PSF 假设**，支持任意通用空间模糊下采样 $\mathbf{B}S$！）：

$$
\min_{\mathcal{A}}\;
\underbrace{\frac{1}{2}\|Y - E \mathcal{A}_{(3)} \mathbf{B} S\|_F^2}_{\text{LR-HSI 空间保真}}
+ \underbrace{\frac{1}{2}\|X - R E \mathcal{A}_{(3)}\|_F^2}_{\text{HR-MSI 光谱保真}}
+ \underbrace{\lambda \sum_{i=1}^{C} \bigl\|\mathcal{R}_i(\mathcal{A})\bigr\|_{\text{W-TNN}}}_{\text{非局部低张量多秩先验}}
$$

用变量分裂（引入辅助张量 $\mathcal{V} = \mathcal{A}$）拆成两步极清晰的交替迭代：
1. **全局物理保真步（更新 $\mathcal{A}$）**：合并双路数据保真项与二次罚项 $\frac{\mu}{2}\|\mathcal{A} - \mathcal{V} + \mathcal{D}\|_F^2$，化为标准 **Sylvester 方程**（利用循环模糊的 FFT 对角化与小矩阵特征分解即可高效闭式求解）；
2. **非局部张量去噪步（更新 $\mathcal{V}$）**：从 $\mathcal{A} + \mathcal{D}$ 中按预先聚类好的索引抽出 $C$ 组非局部张量 $\mathcal{R}_i(\mathcal{A}+\mathcal{D})$，对每组独立执行 **t-SVT（1D-FFT $\to$ 切片加权 SVD 软阈值 $\to$ 1D-IFFT）**，最后把去噪后的重叠小块加权平均放回原图像位置！

---

#### 4. Boundary：三大张量方法横评与 LTMR 的现实瓶颈

| 对比维度 | **CP 分解** | **CSTF（全局 Tucker，2018）** | **LTMR（子空间 + 非局部多秩，2019）** |
| :--- | :--- | :--- | :--- |
| **低秩先验粒度** | 全局秩-1 张量之和 | 全局行 × 列 × 光谱核心稀疏 | **光谱子空间 + 非局部相似块局部多秩** |
| **空间退化限制** | 通常需空间可分离 | **强依赖空间可分离 PSF** | **支持任意通用空间模糊 $\mathbf{B}S$** |
| **复杂斜向纹理能力** | 弱 | 中（受限于全局行列结构） | **强**（传统方法精度天花板梯队） |
| **计算耗时** | 较快 | 中等 | **很慢**（每轮需对大量非局部张量组做 t-SVD） |

**LTMR 的两大现实瓶颈（为明日传统方法总评 & Week 3 深度学习埋伏笔）**：
1. **计算耗时高昂**：单张 $512 \times 512$ 遥感图往往包含数百个非局部聚簇组，每次 ADMM 迭代都要做数百次 SVD，单图推理动辄数十秒至数分钟，完全无法满足星上或大规模遥感实时生产需求。
2. **聚簇脆弱性与手工超参链**：高度依赖 HR-MSI 做非局部块匹配——一旦 HR-MSI 含强噪声、或与 LR-HSI 存在亚像素未配准（Unregistered），聚簇本身就会引入错误结构；同时 $(p, d, K, C, \lambda, \mu)$ 调参链条很长。

**衔接下一课（Week 2 Day 6）**：明天是传统方法模块的大总结——我们将输出《传统 HSI-MSI 融合方法全景对比表（CNMF / HySure / CSTF / LTMR）》，彻底讲透“为什么传统先验做到极致后，依然必须走向深度学习与深度展开（Deep Unfolding）”。

---

### 2.2 代码实践 / 实验现象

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

**费曼自测题（闭卷回答，先不填复盘）**

1. **物理与几何直觉**：为什么面对斜向街道和零散屋顶时，CSTF 的全局 Tucker 低秩效果会变差，而 LTMR 把局部相似块聚在一起后低秩性立刻大幅提升？为什么 LTMR 坚持在 HR-MSI 上而不是 LR-HSI 上做相似块聚类？
2. **算法与维度推导**：不看笔记，说明 LTMR 非局部三阶张量 $\mathcal{R}_i(\mathcal{A}) \in \mathbb{R}^{d^2 \times K_i \times p}$ 三个维度的物理含义；简述 `t-SVT`（1D-FFT $\to$ 切片 SVD 软阈值 $\to$ 1D-IFFT）的计算流程。
3. **工程与演进边界**：LTMR 已经摆脱了 CSTF 的空间可分离 PSF 限制、且精度极高，为什么工业界和最新科研论文依然要转向深度学习（CNN / Deep Unfolding / Transformer）？请从推理耗时、超参敏感度与非理想场景（强噪声/未配准）三个角度作答。

## 3. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 4. 今日知识卡片预览
<!-- 生成图片后保存至 assets/cards/YYYY-MM/YYYY-MM-DD_XX_功能.png，并用相对路径回写到此处，确保 GitHub 与 github.io 均可访问 -->
<!-- 示例：![01 封面](../assets/cards/2026-11/2026-11-28_01_cover.png) -->

## 5. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

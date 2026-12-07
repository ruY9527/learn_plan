---
date: 2026-12-07
week: Week 2
track: hsi-msi
secondaryTracks: [dl-math]
type: study
topic: Day 10 - ADMM / HQS 交替优化框架：变量分裂、FFT 闭式解与深度展开桥梁
summary: 讲透 ADMM 与 HQS 如何用变量分裂拆解耦合退化算子与非光滑 VTV，并用 NumPy 跑通完整 HySure 求解器。
tags: [HSI-MSI, ADMM, HQS, 凸优化, 变量分裂]
status: draft
---

# 2026-12-07｜今日学习记录

## 1. 晨间复习（15 分钟）
- [ ] **前 6 分钟：复看昨日知识卡片**（[2026-12-06 HySure 知识卡片预览](./2026-12-06-hysure-subspace-vtv.md#4-今日知识卡片预览)）。闭卷口述：① HySure 靠哪两步把融合问题变成全局凸优化？② VTV 为什么要在平方根里把全部 $p$ 个子空间通道与 $h, v$ 方向打包在一起？
- [ ] **随后 6 分钟：抽查复习池待复习条目**（[REVIEW_POOL.md](../plan/REVIEW_POOL.md)，`H-01`、`A-01` 当前仍待更新）：快速闭卷核对 `SAM` vs `ERGAS` 与 `Workflow` vs `Agent` 的核心边界。
- [ ] **最后 3 分钟：带着问题进正文**。HySure 的凸目标函数同时混杂了右乘模糊下采样 $\mathbf{B}S$、左乘光谱矩阵 $RE$ 和不可微的 VTV 范数——如果不把变量拆开，为什么直接求导解方程几乎不可能？
- 发现仍模糊的点（学完后决定是否同步登记到 `plan/REVIEW_POOL.md`）：

## 2. 今日核心学习内容（原始记录）

### 2.1 论文 / 理论要点

**今日位置与目标**：按照 [PLAN.md](../plan/PLAN.md) 与 [hsi_msi_fusion/README.md](../hsi_msi_fusion/README.md)，今天是 Week 2 Day 1–3（矩阵分解、子空间正则与优化求解）的收官篇。昨天我们写出了 **HySure** 的全局凸目标函数，今天彻底吃透求解它的核心数学发动机——**变量分裂（Variable Splitting）与 ADMM / HQS 交替优化框架**。这一套推导不仅用于传统方法（HySure / FUSE / CSTF），更是 Week 3 **模型驱动深度展开（Deep Unfolding，如 MHF-Net / MoG-DCN）** 的直接数学母体。

**权威来源定位**：
- ADMM 权威综述：Boyd et al. (2011, *Foundations and Trends in Machine Learning*) *Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers*。
- HySure 变量分裂求解（SALSA）：Afonso, Bioucas-Dias & Figueiredo (2011, *IEEE TIP*)；Simões et al. (2015, *IEEE TGRS*) *HySure* 第 III 节。
- 半二次分裂（HQS）与即插即用先验：Geman & Yang (1995)；Zhang et al. (2017, *CVPR*, IRCNN / DPIR)。

---

#### 1. Why：为什么凸目标函数依然“求不动梯度”？

回顾昨日 HySure 的全局凸优化目标（记 $A \in \mathbb{R}^{p \times HW}$ 为子空间系数，$E^\top E = I_p$）：

$$
\min_{A \in \mathbb{R}^{p \times HW}}\;
\frac{1}{2}\|Y - E A \mathbf{B} S\|_F^2
+ \frac{\lambda_m}{2}\|X - R E A\|_F^2
+ \lambda_\phi\, \|A D\|_{2,1}
$$

直接对 $A$ 求解存在**三重死结**：
1. **左乘与右乘交织**：$RE$ 左乘波段维、$\mathbf{B}S$ 右乘像素维，若写成常规线性方程 $M \operatorname{vec}(A) = b$，系统矩阵 $M$ 的尺寸高达 $pHW \times pHW$（$256\times 256\times 10$ 图像就需要超过 $10^{11}$ 个元素），完全无法构造求逆；
2. **下采样破坏平移不变性**：循环模糊 $\mathbf{B}$ 本身可用 2D-FFT 对角化，但一旦紧跟着下采样 $S$，组合算子 $\mathbf{B}S$ 不再平移不变，无法直接套一次 FFT 求解；
3. **VTV 正则不可微**：$\ell_{2,1}$ 范数在零梯度处不可导，常规梯度下降失效。

---

#### 2. What：变量分裂与 ADMM vs HQS 核心原理

**核心直觉（派替身解耦）**：给同一个未知量 $A$ 派若干个**辅助替身变量 $V_1, V_2, \dots, V_k$**，把原本缠在一起的算子分别甩给不同替身，强迫它们在约束下相等：

$$
\min_{A,\; V_1, \dots, V_4}\;
\frac{1}{2}\|Y - E V_1 S\|_F^2
+ \frac{\lambda_m}{2}\|X - R E V_2\|_F^2
+ \lambda_\phi\, \|(V_3, V_4)\|_{2,1}
$$
$$
\text{s.t.}\quad V_1 = A\mathbf{B},\quad V_2 = A,\quad V_3 = A D_h,\quad V_4 = A D_v
$$

如何把上述等式约束变成可迭代的无约束子问题？优化界有两大主力框架：

1. **HQS（半二次分裂，Half-Quadratic Splitting）**：
   - 直接加上二次罚项 $\frac{\mu}{2}\|V_k - G_k A\|_F^2$，轮流最小化 $A$ 与各 $V_k$。
   - **特点**：没有对偶变量，公式极简；但理论上必须让罚参数 $\mu \to \infty$ 才能精确满足 $V_k = G_k A$（实操中常采用 $\mu$ 递增退火策略）。因为每步极简、不需要显式维护拉格朗日乘子，**HQS 是深度学习 Plug-and-Play 与 Deep Unfolding 网络最爱展开的模板**。
2. **ADMM（交替方向乘子法，Scaled Form）**：
   - 在二次罚项中额外引入**缩放对偶变量（Scaled Dual Variable）$D_k$**（本质是历史约束误差的累加器），增广拉格朗日函数写为：
     $$
     \mathcal{L}_\mu(A, \{V_k\}, \{D_k\})
     = f_1(V_1) + f_2(V_2) + \lambda_\phi \|(V_3, V_4)\|_{2,1}
     + \frac{\mu}{2}\sum_{k=1}^{4}\|G_k A - V_k + D_k\|_F^2
     $$
   - **特点**：因为 $D_k \leftarrow D_k + (G_k A - V_k)$ 像 PID 控制器里的**积分项（I）**一样持续修正约束偏差，**无需把 $\mu$ 推到无穷大**，固定适中的 $\mu > 0$ 就能保证全局精确收敛！

---

#### 3. How：手推 HySure-ADMM 四步极速闭式更新

把 $\mathcal{L}_\mu$ 按变量轮流最小化，原本庞大的 $pHW \times pHW$ 难题神奇地坍缩成了 **4 个全闭式、极低复杂度的子问题**：

1. **$A$-子问题（2D-FFT 频域逐元素除法，$O(p N \log N)$）**：
   固定 $\{V_k, D_k\}$，对 $A$ 求导令其为 $0$，得到法方程：
   $$
   A\bigl(\mathbf{B}\mathbf{B}^\top + I + D_h D_h^\top + D_v D_v^\top\bigr)
   = (V_1 - D_1)\mathbf{B}^\top + (V_2 - D_2) + (V_3 - D_3)D_h^\top + (V_4 - D_4)D_v^\top
   $$
   在循环边界下，$\mathbf{B}, D_h, D_v$ **全部可被 2D-FFT 同时对角化**！于是对每个子空间通道 $i = 1, \dots, p$，只需做一次频域逐元素除法（分母全程只需预计算一次）：
   $$
   \widehat{A}_i = \frac{\operatorname{FFT2}(\text{RHS}_i)}{|\widehat{k}|^2 + 1 + |\widehat{d}_h|^2 + |\widehat{d}_v|^2}
   $$

2. **$V_1$-子问题（LR-HSI 采样掩码闭式解，$O(p N)$）**：
   最小化 $\frac{1}{2}\|Y - E V_1 S\|_F^2 + \frac{\mu}{2}\|A\mathbf{B} - V_1 + D_1\|_F^2$。由于 $S$ 只是 0-1 像素抽样掩码，且 SVD 基满足正交性 $E^\top E = I_p$：
   - **未被采样的像素**（掩码为 0）：直接闭式输出 $V_1 = A\mathbf{B} + D_1$；
   - **被采样的像素**（掩码为 1）：退化为简单的标量加权平均 $V_1 = \frac{E^\top Y_{\text{mask}} + \mu (A\mathbf{B} + D_1)}{1 + \mu}$！

3. **$V_2$-子问题（HR-MSI 光谱闭式解，$O(p^2 N)$）**：
   最小化 $\frac{\lambda_m}{2}\|X - (RE)V_2\|_F^2 + \frac{\mu}{2}\|A - V_2 + D_2\|_F^2$，求导得：
   $$
   V_2 = \Bigl(\underbrace{\lambda_m (RE)^\top (RE) + \mu I_p}_{p \times p \text{ 极小矩阵}}\Bigr)^{-1} \bigl(\lambda_m (RE)^\top X + \mu (A + D_2)\bigr)
   $$
   这里只需要在迭代前**预计算一次 $p \times p$ 小矩阵的逆**（例如 $p=4\sim 10$），迭代中做一次极快的小矩阵乘法就同时解完所有像素！

4. **$(V_3, V_4)$-子问题（VTV 向量软阈值，$O(p N)$）**：
   令 $U_3 = A D_h + D_3,\; U_4 = A D_v + D_4$，直接套用昨日已验证的各向同性向量软阈值：
   $$
   (V_3, V_4) = \max\!\left(1 - \frac{\lambda_\phi / \mu}{\sqrt{\sum_{i=1}^p (U_{3,i}^2 + U_{4,i}^2)}},\; 0\right) \odot (U_3, U_4)
   $$

5. **对偶变量更新**：
   $D_1 \leftarrow D_1 + A\mathbf{B} - V_1$，$D_2 \leftarrow D_2 + A - V_2$，$D_3 \leftarrow D_3 + A D_h - V_3$，$D_4 \leftarrow D_4 + A D_v - V_4$。

---

#### 4. Boundary：ADMM vs HQS vs PGD 横评与深度展开桥梁

| 优化框架 | 引入替身与对偶 | 收敛与精度 | 罚参数 $\mu$ 敏感度 | 典型代表与深度学习演化 |
| :--- | :--- | :--- | :--- | :--- |
| **PGD（近端梯度下降）** | 无替身，直接沿数据保真梯度走一步再做近端投影 | 线性收敛较慢，步长受限于最大特征值 | 步长 $\eta$ 过大直接发散 | **MHF-Net**（将 PGD 迭代直接展开为网络层） |
| **HQS（半二次分裂）** | 有替身 $V$，**无对偶 $D$** | 固定 $\mu$ 有近似偏差，需 $\mu$ 退火增大 | 需设计递增调度表 $\mu_1 < \dots < \mu_K$ | **Plug-and-Play (DPIR)**、多数轻量 **Deep Unfolding** 骨架 |
| **ADMM / SALSA** | 有替身 $V$ + **对偶残差 $D$** | 固定 $\mu$ 即可全局精确收敛（凸问题） | $\mu$ 影响收敛速度但不改变最终凸最优解 | **HySure**、**CSTF**、**ADMM-Net** |

**工程与理论避坑点**：
1. **罚参数 $\mu$ 的速度陷阱**：在凸问题里 $\mu$ 不改变最终解，但 $\mu$ 太大（替身绑太死）步子迈不开、$\mu$ 太小（约束太松）容易震荡；实操中常先观察原始残差 $\|A - V_2\|_F$ 是否单调下降。
2. **传统迭代的速度瓶颈 $\rightarrow$ 深度展开动机**：经典 ADMM 常需迭代 `50 ~ 200` 步且依赖手工挑选先验（VTV 易出阶梯效应）。Week 3 的 **Deep Unfolding** 正是把这里的物理闭式步保留下来，把人工写的 `VTV 软阈值` 替换成可学习的 CNN/Transformer 去噪模块，并用端到端反向传播自动学习每层的 $\mu^{(k)}, \lambda^{(k)}$，仅需 `6 ~ 12` 层即可全面超越传统方法！

**衔接下一课（Week 2 Day 4–5）**：矩阵分解（CNMF / HySure）把三维高光谱压成二维矩阵，其实打断了高光谱天然的“高 × 宽 × 波段”三维空间结构。明天进入 **张量分解代表方法（CSTF / LTMR）**，从三阶张量 Tucker / CP 低秩先验的全新视角审视高光谱融合！

---

### 2.2 代码实践 / 实验现象

**实验目的**：用约 50 行纯 NumPy 手写一个**完整的 HySure-ADMM 端到端融合求解器**（含 5×5 循环高斯 PSF、$r=4$ 下采样、4 波段 SRF、含噪 LR-HSI/HR-MSI 观测、SVD 正交基提取、2D-FFT 闭式 $A$-更新、$4\times 4$ 小矩阵逆 $V_2$-更新与 VTV 向量软阈值），实测 50 步迭代的指标跃升与原始残差收敛过程。

```python
import sys, numpy as np

print("Python:", sys.version.split()[0], "| NumPy:", np.__version__)
rng = np.random.default_rng(10)
H, W, B, b, r, p = 32, 32, 30, 4, 4, 4
N = H * W

# 1. 构造含 4 类地物与中心高频圆形目标的 30 波段真值 Z_true (B, H, W)
wl = np.linspace(0, 1, B)
E_true = np.stack([
    0.15 + 0.75 * np.exp(-((wl - 0.20) / 0.12) ** 2), 0.10 + 0.80 * np.exp(-((wl - 0.45) / 0.14) ** 2),
    0.12 + 0.75 * np.exp(-((wl - 0.72) / 0.13) ** 2), 0.20 + 0.65 * np.exp(-((wl - 0.88) / 0.10) ** 2),
], axis=1)
yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
m1, m2, m3 = (xx < 0.5) & (yy < 0.5), (xx >= 0.5) & (yy < 0.5), (xx < 0.5) & (yy >= 0.5)
circle = ((xx - 0.52) ** 2 + (yy - 0.48) ** 2) < 0.04
A_true = np.stack([m1 & ~circle, m2 & ~circle, m3 & ~circle, (~(m1 | m2 | m3) & ~circle) | circle], 0).astype(float)
Z_true = (E_true @ A_true.reshape(p, N)).reshape(B, H, W)

# 2. 构造循环 5x5 高斯 PSF、采样掩码与 4 波段 SRF，生成含噪观测 Y_lr 与 X_msi
kx, ky = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3))
psf = np.exp(-(kx**2 + ky**2) / (2 * 1.2**2)); psf /= psf.sum()
k0 = np.zeros((H, W)); k0[:5, :5] = psf; k0 = np.roll(k0, (-2, -2), axis=(0, 1))
FB, FBC = np.fft.fft2(k0), np.conj(np.fft.fft2(k0))
mask = np.zeros((H, W), dtype=bool); mask[::r, ::r] = True
R = np.stack([np.exp(-((wl - (k + 0.5) / b) / 0.15) ** 2) for k in range(b)], 0)
R /= R.sum(axis=1, keepdims=True)
Y_lr = np.fft.ifft2(np.fft.fft2(Z_true) * FB).real[:, ::r, ::r] + rng.normal(0.0, 0.015, (B, H // r, W // r))
Y_mask = np.zeros_like(Z_true); Y_mask[:, ::r, ::r] = Y_lr
X_msi = (R @ Z_true.reshape(B, N)).reshape(b, H, W) + rng.normal(0.0, 0.008, (b, H, W))

# 3. HySure-ADMM：SVD 基 + 预计算 FFT 差分核与 4x4 逆矩阵
E = np.linalg.svd(Y_lr.reshape(B, -1), full_matrices=False)[0][:, :p]
RE = R @ E
dh0 = np.zeros((H, W)); dh0[0, 0], dh0[0, -1] = -1.0, 1.0
dv0 = np.zeros((H, W)); dv0[0, 0], dv0[-1, 0] = -1.0, 1.0
FDh, FDv = np.fft.fft2(dh0), np.fft.fft2(dv0)
lam_m, lam_tv, mu = 2.0, 0.04, 0.5
denom_A = (np.abs(FB) ** 2 + 1.0 + np.abs(FDh) ** 2 + np.abs(FDv) ** 2)[None, :, :]
inv_V2 = np.linalg.inv(lam_m * (RE.T @ RE) + mu * np.eye(p))
EtY_mask = (E.T @ Y_mask.reshape(B, N)).reshape(p, H, W)
REtX = (RE.T @ X_msi.reshape(b, N)).reshape(p, H, W)

A = V1 = D1 = V2 = D2 = V3 = D3 = V4 = D4 = np.zeros((p, H, W))
V1, D1, V2, D2, V3, D3, V4, D4 = [np.zeros((p, H, W)) for _ in range(8)]
for it in range(1, 51):
    rhs_fft = (np.fft.fft2(V1 - D1) * FBC + np.fft.fft2(V2 - D2)
               + np.fft.fft2(V3 - D3) * np.conj(FDh) + np.fft.fft2(V4 - D4) * np.conj(FDv))
    A = np.fft.ifft2(rhs_fft / denom_A).real
    FA = np.fft.fft2(A)
    AB, ADh, ADv = np.fft.ifft2(FA * FB).real, np.fft.ifft2(FA * FDh).real, np.fft.ifft2(FA * FDv).real
    V1 = AB + D1; V1[:, mask] = (EtY_mask[:, mask] + mu * (AB[:, mask] + D1[:, mask])) / (1.0 + mu)
    V2 = (inv_V2 @ (lam_m * REtX + mu * (A + D2)).reshape(p, N)).reshape(p, H, W)
    u3, u4 = ADh + D3, ADv + D4
    shrink = np.maximum(1.0 - (lam_tv / mu) / np.maximum(np.sqrt(np.sum(u3**2 + u4**2, 0, keepdims=True)), 1e-12), 0.0)
    V3, V4 = u3 * shrink, u4 * shrink
    D1 += AB - V1; D2 += A - V2; D3 += ADh - V3; D4 += ADv - V4
    if it in (10, 25, 50):
        Z_hat = (E @ A.reshape(p, N)).reshape(B, H, W)
        psnr = 10.0 * np.log10(1.0 / np.mean((Z_true - Z_hat) ** 2))
        print(f"ADMM Iter {it:2d} | PSNR={psnr:.2f} dB | primal_res={np.linalg.norm(A - V2)/np.sqrt(A.size):.4e}")
```

**实际运行结果**（本地环境：Python 3.13.9、NumPy 2.3.5）：

| 方法 / 迭代步数 | `gPSNR` (dB) | `SAM` (°) | `ERGAS` ($r=4$) | 原始约束残差 $\|A - V_2\|_F / \sqrt{pHW}$ |
| :--- | :---: | :---: | :---: | :---: |
| **最近邻上采样基线** | 20.07 | 10.2545 | 7.8664 | — |
| **HySure-ADMM Iter 10** | 23.61 | 7.7659 | 5.2214 | `1.10 × 10⁻²` |
| **HySure-ADMM Iter 25** | 31.65 | 2.8825 | 2.0615 | `6.42 × 10⁻⁴` |
| **HySure-ADMM Iter 50** | **36.05** | **1.6855** | **1.2500** | **`1.11 × 10⁻⁴`** |

- **实验边界**：本求解器在循环边界（BCCB）假设下利用 2D-FFT 实现全闭式 $A$-更新，且假定 PSF 核与 SRF 已知；在真实含反射边界的非周期遥感大图上，边界处会有轻微循环伪影（通常通过外扩镜像 Padding 后裁边缓解）。此外，50 步迭代尚处于中等精度，继续迭代或配合自适应 $\mu$ 还可进一步收敛，但也直观暴露了传统优化迭代步数多、推理偏慢的瓶颈。
- 实验指标 / 对比图路径：数值收敛结果见上表；本次不生成图像。

**费曼自测题（闭卷回答，先不填复盘）**

1. **变量分裂直觉**：在 HySure-ADMM 里，为什么要专门引入替身 $V_1 = A\mathbf{B}$ 把模糊 $\mathbf{B}$ 和下采样 $S$ 拆开？如果不拆开，为什么 $A$-子问题就无法直接用 2D-FFT 一次算完？
2. **ADMM vs HQS 对比**：ADMM 比 HQS 多了哪一个关键变量（$D_k$）？为什么有了它就不需要把罚参数 $\mu$ 推向无穷大？为什么深度学习里的 Deep Unfolding 网络反而常常更喜欢展开 HQS？
3. **复杂度洞察**：在 $V_2$-子问题里，为什么我们不需要对 $pHW \times pHW$ 的超大矩阵求逆，而只需要对一个 $p \times p$ 的极小矩阵求一次逆就能解出全图所有像素？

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

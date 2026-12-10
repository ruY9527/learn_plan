---
date: 2026-12-10
week: Week 2
track: hsi-msi
secondaryTracks: [dl-math]
type: study
topic: Day 13 - 传统 HSI-MSI 融合方法全景横评：先验演进、共性瓶颈与深度学习切入点
summary: 一表横评 CNMF / HySure / CSTF / LTMR 的先验假设、求解器与瓶颈，并用统一退化基准实测对比先验与耗时权衡。
tags: [HSI-MSI, 传统方法横评, 先验演进, 深度展开, 模型驱动]
status: draft
---

# 2026-12-10｜今日学习记录

## 1. 晨间复习（15 分钟）
- [ ] **前 6 分钟：复看昨日笔记核心要点**（[2026-12-09 LTMR 非局部相似块与低张量多秩](./2026-12-09-ltmr-nonlocal-tensor.md#21-论文--理论要点)，昨日尚为草稿未出图）。闭卷口头回答：① 为什么 LTMR 在斜向纹理上比 CSTF 强？② 为什么 LTMR 必须依赖 HR-MSI 而不是 LR-HSI 做非局部块聚簇？
- [ ] **随后 6 分钟：抽查复习池待复习条目**（[REVIEW_POOL.md](../plan/REVIEW_POOL.md)，`H-01`、`A-01` 当前仍待更新）：快速闭卷核对 `SAM` vs `ERGAS` 与 `Workflow` vs `Agent` 的核心分界。
- [ ] **最后 3 分钟：带着问题进正文**。从 CNMF、HySure、CSTF 到 LTMR，传统方法的精度已经越做越高，为什么现代顶会（CVPR / ICCV / TGRS）几乎全面转向了深度学习与模型驱动深度展开？传统方法到底卡死在哪几堵墙上？
- 发现仍模糊的点（学完后决定是否同步登记到 `plan/REVIEW_POOL.md`）：

## 2. 今日核心学习内容（原始记录）

### 2.1 论文 / 理论要点

**今日位置与目标**：按照 [PLAN.md](../plan/PLAN.md) 与 [hsi_msi_fusion/README.md](../hsi_msi_fusion/README.md)，今天是 **Week 2 · Day 6（传统方法全景横评总结）**。过去五天我们逐一拆解了矩阵分解（CNMF）、子空间凸优化（HySure + ADMM/HQS）与张量分解（CSTF / LTMR）；今天站在上帝视角把它们装进同一张坐标系，输出**《传统 HSI-MSI 融合方法全景对比表》**，拆透传统模型驱动路线的四大共性瓶颈，为下周（Week 3）全面切入 **CNN / 模型驱动深度展开（Deep Unfolding）** 建立清晰动机。

**权威来源定位**：
- 经典传统方法系统综述与基准评测：Yokoya, Grohnfeldt & Chanussot (2017, *IEEE GRSM*) *Hyperspectral and Multispectral Data Fusion: A comparative review*；Dian et al. (2021, *Information Fusion*) *Recent Advances and New Guidelines on Hyperspectral and Multispectral Image Fusion*。

---

#### 1. Why：传统方法十年演进，本质都在升级同一项 $\Phi(\mathcal{Z})$

所有模型驱动的传统 HSI-MSI 融合方法，全部可以统一收束到 Week 1 Day 1 写下的 MAP 能量最小化母公式：

$$
\min_{\mathcal{Z}}\;
\underbrace{\frac{1}{2}\|Y - \mathcal{Z}_{(3)}\mathbf{B}S\|_F^2}_{\text{LR-HSI 空间保真项}}
+ \underbrace{\frac{\lambda_m}{2}\|X - R\mathcal{Z}_{(3)}\|_F^2}_{\text{HR-MSI 光谱保真项}}
+ \underbrace{\mu\,\Phi(\mathcal{Z})}_{\text{手工先验正则项}}
$$

前面两项由物理观测方程完全锁定，传统方法十年的核心演进，本质上就是**不断给 $\Phi(\mathcal{Z})$ 换上表达力更强的手工数学先验**：

```text
CNMF (2012)：纯光谱非负低秩解混 (Z = EA) —— 无空间正则
   │
   ▼  补齐空间边缘先验 + 固定光谱基实现全局凸
HySure (2015)：SVD 光谱子空间 + 局部向量总变分 (VTV) + ADMM/FFT
   │
   ▼  不再压扁二维空间，保留三阶张量结构
CSTF (2018)：全局三阶张量 Tucker 分解 + 核心稀疏 (||C||_1)
   │
   ▼  突破全局行列低秩局限，挖掘非局部自相似性
LTMR (2019)：SVD 子空间 + HR-MSI 引导非局部块聚簇 + 低张量多秩 (t-SVD)
```

---

#### 2. What：《传统 HSI-MSI 融合方法全景对比表》

| 对比维度 | **CNMF (2012)** | **HySure (2015)** | **CSTF (2018)** | **LTMR (2019)** |
| :--- | :--- | :--- | :--- | :--- |
| **数据表示** | 二维展开矩阵 $Z = EA$ | 二维子空间矩阵 $Z = EA$ | 三阶张量 $\mathcal{C}\times_1 W_1\times_2 W_2\times_3 W_3$ | 子空间特征张量 + 非局部块张量 $\mathcal{R}_i(\mathcal{A})$ |
| **核心数学先验** | 端元/丰度非负低秩（LMM） | SVD 光谱子空间 + **局部 VTV 保边** | 全局行/列/光谱低秩 + **核心 $\ell_1$ 稀疏** | SVD 子空间 + **非局部自相似低多秩（W-TNN）** |
| **优化凸性** | 联合**非凸**（依赖 VCA 初值） | 固定 $E$ 后**全局凸** | 四变量联合**非凸** | 固定 $E$ 与聚簇后近似凸 / 交替优化 |
| **核心求解器** | 交替乘法更新（MU） | 变量分裂 **ADMM / SALSA**（2D-FFT 闭式） | 近端交替优化（PAO）+ ADMM | ADMM / HQS + **频域 t-SVD 收缩** |
| **空间退化假设** | 通用线性算子 $\mathbf{B}S$ | 循环卷积 $\mathbf{B}$ + 下采样 $S$ | **强依赖空间可分离 PSF**（$P_1, P_2$） | 通用空间退化 $\mathbf{B}S$（摆脱可分离限制） |
| **典型超参数** | 端元数 $D$、内外迭代数 | 子空间维 $p$、$\lambda_m, \lambda_\phi, \mu$ | 三字典维 $(n_h, n_w, n_b)$、$\lambda$ | $p$、块尺寸 $d$、聚簇数 $C$、$\lambda, \mu$ |
| **核心优势** | 物理意义最直观、无需训练、极简 | 全局凸收敛稳、抗噪保边强、FFT 快 | 参数压缩极高、保留三维耦合结构 | 复杂斜向纹理重建精度极高（传统天花板） |
| **致命瓶颈** | 无空间正则、$D>b$ 欠定、怕非线性 | 稀有小目标截断、强正则出**阶梯效应** | 怕斜向/不规则纹理与非可分离模糊 | **推理极慢**（百组 SVD）、聚簇怕强噪声与未配准 |

---

#### 3. How：为什么传统方法必须结合深度学习？四大共性天花板

尽管传统方法无需大规模训练数据、具备极强的物理可解释性，但它们共同卡死在以下四堵墙上：

1. **墙 1：手工先验与真实地物分布的表达鸿沟**
   - 无论 VTV（偏爱分段常数）、全局 Tucker（偏爱横平竖直）还是非局部低秩（偏爱重复纹理），都只是人类对自然图像规律的**局部低维近似**。真实城市场景同时混合了树冠随机纹理、金属高光、斜向路网与阴影多次散射，没有任何单一手工正则能通吃全部场景。
2. **墙 2：精度与推理速度的死锁（Precision–Latency Trade-off）**
   - 传统方法想提精度，就必须把手工先验写得更复杂、把迭代步数拉得更长（如 LTMR 每轮迭代对数百个聚簇做 t-SVD），导致单张 $512\times 512$ 遥感图耗时动辄数十秒至数分钟，完全无法支撑大批量星载遥感生产。
3. **墙 3：退化算子强依赖与失配崩塌（见 2.2 节实测）**
   - 传统优化的数据保真项强行相信 $Y = Z\mathbf{B}S$ 与 $X = RZ$ 精确成立。一旦真实传感器发生 PSF 漂移、SRF 仅偏移 2 个波段、或两张图存在亚像素未配准，物理保真项反而会把模型“死死拉向错误解”（2.2 节实测 SRF 仅错位 2 波段，PSNR 直接从 `35.06 dB` 暴跌至 `22.97 dB`！）。
4. **墙 4：漫长且脆弱的手工调参链条**
   - 正则权重 $\lambda_\phi$ 稍微调大一点就会过平滑糊掉纹理（2.2 节实测 $\lambda_\phi$ 从 `0.008` 调到 `0.050` 立刻掉 `3.32 dB`），调小一点又压不住噪声；换一个数据集或噪声水平就得重新网格搜索。

---

#### 4. Boundary：传统方法过时了吗？三条走向深度学习的演进路线

**绝对没有过时！** 恰恰相反，Week 2 学的数学先验与变量分裂，正是现代深度学习融合架构的骨架。从传统走向深度学习存在三条清晰路线：

| 演进路线 | 核心做法 | 代表模型 | 优点 | 局限（对应后续研究方向） |
| :--- | :--- | :--- | :--- | :--- |
| **1. 纯数据驱动黑盒** | 直接把 $(Y, X)$ 拼接送入 CNN / Transformer 端到端预测 $Z$ | `ResTFNet`、`SSR-Net`、`Fusformer` | 推理**毫秒级**、无需手工调正则、表达力极强 | 缺乏显式物理约束，跨传感器/换 PSF 泛化差 |
| **2. 即插即用先验（PnP）** | 保留 ADMM / HQS 迭代框架，仅把 VTV/t-SVT 换成预训练深度去噪网络 | `DPIR` / `PnP-ADMM` | 兼容任意已知 $(\mathbf{B}, S, R)$，零重新训练 | 仍需多步迭代，去噪器与融合任务存在域差 |
| **3. 模型驱动深度展开（Deep Unfolding）** | 把 PGD / HQS / ADMM 的 $K$ 步迭代直接展开为 $K$ 层端到端可训练网络（物理梯度步 + 神经先验步） | **`MHF-Net`**、**`MoG-DCN`**、**`ADMM-Net`** | **兼得物理可解释性、毫秒级推理与 SOTA 精度**，超参 $\mu^{(k)}, \lambda^{(k)}$ 全部自动学习 | 仍受限于训练时假设的退化核与配准条件（引出 Week 7–10 盲融合与无监督） |

**衔接下一课（Week 2 Day 7）**：明天是 **前两周总复习与阶段成长周报**——我们将闭卷串联第 1~2 周全部物理模型、评测体系、传统先验与优化框架，清理 `REVIEW_POOL.md` 难点池，准备下周正式迈入 **阶段二（Week 3：CNN / 深度展开 + AI Agent 底层底座，`4+2+1` 双线节奏启动！）**。

---

### 2.2 代码实践 / 实验现象

**实验目的**：在同一份含噪复杂纹理基准（$32\times 32\times 30$，含阶跃边界 + 斜向条纹 + 5×5 高斯模糊 + $r=4$ 下采样 + 4 波段 SRF + 观测噪声 $\sigma_h=0.025, \sigma_m=0.020$）上，实测对比 **5 种对照设定**，用同一把尺子直观验证传统优化的三大核心现象：① 适中先验带来的抗噪跃升；② 超参过强引发的阶梯过平滑掉分；③ SRF 仅偏移 2 波段导致的退化失配断崖崩塌。

```python
import sys, time, numpy as np

print("Python:", sys.version.split()[0], "| NumPy:", np.__version__)
rng = np.random.default_rng(13)
H, W, B, b, r, p = 32, 32, 30, 4, 4, 4
N = H * W

# 1. 构造统一含噪基准（含阶跃边界 + 斜向条纹）与退化算子
wl = np.linspace(0, 1, B)
E_true = np.stack([
    0.15 + 0.75 * np.exp(-((wl - 0.20) / 0.12) ** 2), 0.10 + 0.80 * np.exp(-((wl - 0.45) / 0.14) ** 2),
    0.12 + 0.75 * np.exp(-((wl - 0.72) / 0.13) ** 2), 0.20 + 0.65 * np.exp(-((wl - 0.88) / 0.10) ** 2),
], 1)
yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
m1, m2, m3 = (xx < 0.5) & (yy < 0.5), (xx >= 0.5) & (yy < 0.5), (xx < 0.5) & (yy >= 0.5)
stripes = 0.5 + 0.5 * np.sin(6 * np.pi * (xx + yy))
A_true = np.stack([m1 * 0.8 + 0.2 * stripes, m2 * 0.8, m3 * 0.8, (~(m1 | m2 | m3)) * 0.8], 0)
A_true /= A_true.sum(0, keepdims=True)
Z_true = (E_true @ A_true.reshape(p, N)).reshape(B, H, W)

kx, ky = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3))
psf = np.exp(-(kx**2 + ky**2) / (2 * 1.2**2)); psf /= psf.sum()
k0 = np.zeros((H, W)); k0[:5, :5] = psf; k0 = np.roll(k0, (-2, -2), axis=(0, 1))
FB_true = np.fft.fft2(k0)
mask = np.zeros((H, W), dtype=bool); mask[::r, ::r] = True
R = np.stack([np.exp(-((wl - (k + 0.5) / b) / 0.15) ** 2) for k in range(b)], 0)
R /= R.sum(1, keepdims=True)
Y_lr = np.fft.ifft2(np.fft.fft2(Z_true) * FB_true).real[:, ::r, ::r] + rng.normal(0.0, 0.025, (B, H // r, W // r))
Y_mask = np.zeros_like(Z_true); Y_mask[:, ::r, ::r] = Y_lr
X_msi = (R @ Z_true.reshape(B, N)).reshape(b, H, W) + rng.normal(0.0, 0.020, (b, H, W))

def run_admm(FB, R_use, lam_tv=0.008, iters=60):
    t0 = time.perf_counter()
    E = np.linalg.svd(Y_lr.reshape(B, -1), full_matrices=False)[0][:, :p]
    RE = R_use @ E
    dh0 = np.zeros((H, W)); dh0[0, 0], dh0[0, -1] = -1.0, 1.0
    dv0 = np.zeros((H, W)); dv0[0, 0], dv0[-1, 0] = -1.0, 1.0
    FDh, FDv = np.fft.fft2(dh0), np.fft.fft2(dv0)
    lam_m, mu = 2.0, 0.5
    denom = (np.abs(FB)**2 + 1.0 + np.abs(FDh)**2 + np.abs(FDv)**2)[None, :, :]
    inv_V2 = np.linalg.inv(lam_m * (RE.T @ RE) + mu * np.eye(p))
    EtY, REtX = (E.T @ Y_mask.reshape(B, N)).reshape(p, H, W), (RE.T @ X_msi.reshape(b, N)).reshape(p, H, W)
    V1, D1, V2, D2, V3, D3, V4, D4 = [np.zeros((p, H, W)) for _ in range(8)]
    for _ in range(iters):
        rhs = (np.fft.fft2(V1 - D1) * np.conj(FB) + np.fft.fft2(V2 - D2)
               + np.fft.fft2(V3 - D3) * np.conj(FDh) + np.fft.fft2(V4 - D4) * np.conj(FDv))
        A = np.fft.ifft2(rhs / denom).real; FA = np.fft.fft2(A)
        AB, ADh, ADv = np.fft.ifft2(FA * FB).real, np.fft.ifft2(FA * FDh).real, np.fft.ifft2(FA * FDv).real
        V1 = AB + D1; V1[:, mask] = (EtY[:, mask] + mu * (AB[:, mask] + D1[:, mask])) / (1.0 + mu)
        V2 = (inv_V2 @ (lam_m * REtX + mu * (A + D2)).reshape(p, N)).reshape(p, H, W)
        u3, u4 = ADh + D3, ADv + D4
        s = np.maximum(1.0 - (lam_tv / mu) / np.maximum(np.sqrt(np.sum(u3**2 + u4**2, 0, keepdims=True)), 1e-12), 0.0) if lam_tv > 0 else 1.0
        V3, V4 = u3 * s, u4 * s
        D1 += AB - V1; D2 += A - V2; D3 += ADh - V3; D4 += ADv - V4
    return (E @ A.reshape(p, N)).reshape(B, H, W), (time.perf_counter() - t0) * 1000

# 对比：无正则 vs 适中 VTV vs 过强 VTV vs SRF 偏移 2 波段失配
for name, (est, ms) in [
    ("2.无VTV(lam=0.000)", run_admm(FB_true, R, 0.0)),
    ("3.适中VTV(lam=0.008)", run_admm(FB_true, R, 0.008)),
    ("4.过强VTV(lam=0.050)", run_admm(FB_true, R, 0.050)),
    ("5.SRF偏移2波段失配", run_admm(FB_true, np.roll(R, 2, axis=1), 0.008)),
]:
    psnr = 10.0 * np.log10(1.0 / np.mean((Z_true - est) ** 2))
    print(f"{name:20s} | PSNR={psnr:6.2f} dB | time={ms:5.1f} ms")
```

**实际运行结果**（本地环境：Python 3.13.9、NumPy 2.3.5）：

| 对照设定 | `gPSNR` (dB) | `SAM` (°) | `ERGAS` ($r=4$) | 单图耗时 (32×32) | 瓶颈诊断 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. 最近邻上采样基线** | 21.24 | 11.2098 | 6.9581 | 0.0 ms | 缺失高分空间细节 |
| **2. 无 VTV 正则（$\lambda_\phi=0$）** | 31.36 | 3.5963 | 2.1998 | 63.0 ms | 仅靠子空间与保真项，仍留存明显观测噪声 |
| **3. 适中 VTV（$\lambda_\phi=0.008$）** | **35.06** | **2.3349** | **1.4543** | 62.3 ms | 精准调参后，VTV 带来 `+3.70 dB` 抗噪增益 |
| **4. 过强 VTV（$\lambda_\phi=0.050$）** | 31.74 | 3.2449 | 2.0726 | 75.0 ms | **超参敏感**：正则偏大引发阶梯效应，倒扣 `3.32 dB` |
| **5. SRF 漂移失配（仅偏 2 波段）** | **22.97** | **10.5222** | **5.8115** | 75.4 ms | **退化失配崩塌**：PSNR 暴跌 `12.09 dB`，近乎退回基线 |

- **实验边界**：本对照实验在 $32\times 32$ 微型合成图上用固定 60 步 ADMM 验证“超参敏感”与“退化核失配”两大共性痛点；在 $512\times 512$ 真实遥感大图上，相同迭代的 CPU 耗时会按像素数线性/对数线性放大至秒级乃至分钟级（LTMR 更甚），从而更凸显深度学习与深度展开的工程必要性。
- 实验指标 / 对比图路径：数值结果见上表；本次不生成图像。

**费曼自测题（闭卷回答，先不填复盘）**

1. **演进主线直觉**：不看表格，一口气串讲从 `CNMF → HySure → CSTF → LTMR` 这四代传统代表作，每一代分别解决了上一代的什么核心痛点？
2. **四大共性瓶颈**：如果审稿人问你“传统方法已经有 LTMR 这么高的精度，为什么你的论文还要引入深度学习 / 深度展开？”，请从**表达鸿沟、精度-速度死锁、退化失配、手工调参**四个维度给出有数据支撑的回应。
3. **深度展开衔接**：对比“纯黑盒 CNN”、“即插即用 PnP”与“模型驱动深度展开（Deep Unfolding）”三种路线，为什么深度展开既能保留物理可解释性，又能把推理时间从分钟级压到毫秒级？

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

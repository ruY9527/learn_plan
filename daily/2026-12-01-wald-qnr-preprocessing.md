---
date: 2026-12-01
week: Week 1
track: hsi-msi
secondaryTracks: []
type: study
topic: Day 4 - Wald 降尺度协议、全分辨率无参考指标（QNR / D_λ / D_s）与数据预处理避坑
summary: 讲透无真值遥感评测的 Wald 协议与 QNR 体系，并用实验验证尺度域偏移、归一化失配与坏波段污染。
tags: [HSI-MSI, Wald协议, QNR, 数据预处理, 尺度域偏移]
status: generated
hasCards: true
---

# 2026-12-01｜今日学习记录

## 1. 晨间复习（15 分钟）
- [ ] **前 6 分钟：复看昨日笔记核心要点**（[2026-11-30 五大有参考评价指标与口径避坑](./2026-11-30-hsi-msi-metrics.md#21-论文--理论要点)，昨日尚为草稿未出图）。闭卷口头回答：① 为什么在固定 `MAX` 下 `mPSNR >= gPSNR` 恒成立？② 为什么逐波段增益失配时 `mSSIM` 仍可高达 `0.995+`？
- [ ] **随后 6 分钟：抽查今日到期复习池条目**（[REVIEW_POOL.md](../plan/REVIEW_POOL.md)，**今日 2026-12-01 正式到期**）：
  - **`H-01`（示例：SAM 与 ERGAS 的区别，待复习，复习次数 0）**：闭卷用自己的话复述二者在数学本质、缩放不变性与倍率依赖上的核心差异（回看完成后再手动将复习次数更新为 `1`、下次复习日期顺延 `+7d` 至 `2026-12-08`）。
  - **`A-01`（示例：Workflow vs Agent 边界，待复习，复习次数 0）**：闭卷回答“什么时候该用确定性 Workflow，什么时候才需要把控制权交给 Agent？”
- [ ] **最后 3 分钟：带着问题进正文**。昨天我们用了 5 个有参考指标，但真实卫星根本拍不到高分高光谱真值 $Z$——如果把观测到的 $Y$ 和 $X$ 强行再降采样一次来凑“伪真值”，会带来什么隐患？
- 发现仍模糊的点（学完后决定是否同步登记到 `plan/REVIEW_POOL.md`）：

## 2. 今日核心学习内容（原始记录）

### 2.1 论文 / 理论要点

**今日位置与目标**：按照 [PLAN.md](../plan/PLAN.md) 与 [hsi_msi_fusion/README.md](../hsi_msi_fusion/README.md)，今天是 Week 1 Day 3–4 评价与验证体系的收官篇。昨天我们掌握了有真值（GT）条件下的五大有参考指标；今天直面遥感融合的头号现实困境——**真实世界没有 HR-HSI 真值**，系统拆解 **Wald's Protocol（降尺度验证协议）**、**全分辨率无参考指标（`QNR` / $D_\lambda$ / $D_s$）** 以及让无数复现实验翻车的 **四大预处理工程坑**。

**统一符号约定**（沿用 Day 1–3）：
- 真实但不可见的理想目标 HR-HSI 记为 $Z \in \mathbb{R}^{B \times HW}$（三维形态 $\mathcal{Z} \in \mathbb{R}^{H \times W \times B}$），融合重建结果记为 $\widehat{Z} \in \mathbb{R}^{B \times HW}$。
- 卫星实际拍到的观测为 LR-HSI $Y \in \mathbb{R}^{B \times hw}$ 与 HR-MSI $X \in \mathbb{R}^{b \times HW}$（全色锐化特例下 $b=1$，记作 HR-PAN $P \in \mathbb{R}^{1 \times HW}$），空间分辨率倍率 $r = H/h = W/w$。
- 空间退化组合算子记为 $\mathbf{B}_r S_r$（与 Day 2 定义一致：先按目标传感器 PSF 模糊，再按倍率 $r$ 下采样）。

**权威来源定位**：
- Wald 协议原始文献：Wald et al. (1997, *PE&RS*) *Fusion of satellite images of different spatial resolutions: Assessing the quality of resulting images*。
- 无参考 QNR 与改进版：Alparone et al. (2008, *PE&RS*) *Multispectral and panchromatic data fusion assessment without reference*；Khan et al. (2009, *IEEE TGRS*) 基于 MTF 退化的光谱一致性改进（`HQNR` 体系）。
- 遥感融合综述与预处理规范：Yokoya et al. (2017, *IEEE GRSM*)；Dian et al. (2021, *Information Fusion*)。

---

#### 1. 无真值困境与 Wald's Protocol（降尺度验证协议）

**Why｜真实遥感没有高分高光谱真值。** 在 CAVE、PaviaU 等基准实验里，我们通常拿一幅已有的高光谱图当作“真值 $Z$”，人为降采样生成 $Y$ 和 $X$；但面对真实星载双源数据（例如 `PRISMA` / `EnMAP` / `GF-5` 高光谱 + `Sentinel-2` / `WorldView` 多光谱），物理世界里**根本不存在**更高分辨率的真值 $Z$。那么既无法计算 `PSNR / SAM / ERGAS`，也无法直接做有监督训练。

**What｜Wald 提出的两大质量准则**：
1. **一致性准则（Consistency Property）**：将融合结果 $\widehat{Z}$ 经空间退化回到原始 LR-HSI 尺度后，应当与原始观测 $Y$ 尽可能一致（即 $\widehat{Z}\mathbf{B}_r S_r \approx Y$）。
2. **合成性准则（Synthesis Property）**：融合结果 $\widehat{Z}$ 应当尽可能接近理想高分高光谱传感器在同一时刻拍到的真实图像 $Z$（包括单波段空间纹理与跨波段联合光谱分布）。

**How｜降尺度验证协议（Reduced-Resolution Assessment）的具体做法**：
既然全分辨率 $(H \times W)$ 没有真值，Wald 协议的核心思想是**把整个问题整体往低分辨率退一步**，用“原始观测 $Y$”充当降尺度世界里的**伪真值（Pseudo-GT）**：

```text
【真实全分辨率世界（无 GT）】
  观测 Y (h×w×B) + 观测 X (H×W×b)  ──► 融合模型 ──► 预测 Z_hat (H×W×B)   [无真值，只能用无参考指标]
        │                  │
        ▼ (施加 B_r S_r)   ▼ (施加 B_r S_r)
【Wald 降尺度世界（有伪 GT）】
  Y_down (h/r × w/r × B) + X_down (h×w×b) ──► 融合模型 ──► 预测 Y_hat (h×w×B)
                                                               │
                                                               ▼ 与原始 Y (h×w×B) 对比
                                                      计算 PSNR / SSIM / SAM / ERGAS / Q2n
```

用矩阵展开明确核对各变量维度（以 $r$ 倍退化为例）：

$$
\underbrace{Y_\downarrow}_{B \times \frac{hw}{r^2}} = \underbrace{Y}_{B \times hw} \cdot \underbrace{\mathbf{B}_r^{(Y)} S_r^{(Y)}}_{hw \times \frac{hw}{r^2}}, \qquad
\underbrace{X_\downarrow}_{b \times hw} = \underbrace{X}_{b \times HW} \cdot \underbrace{\mathbf{B}_r^{(X)} S_r^{(X)}}_{HW \times hw}
$$

将 $(Y_\downarrow, X_\downarrow)$ 输入融合网络得到 $\widehat{Y} \in \mathbb{R}^{B \times hw}$，再将 $\widehat{Y}$ 与未退化的原始观测 $Y \in \mathbb{R}^{B \times hw}$ 做全套有参考指标评测。

**Boundary｜隐含强假设与“尺度域偏移（Scale Domain Shift）”**：
Wald 协议之所以能用来挑选模型，暗含了一个极强的**尺度不变性假设（Scale Invariance Hypothesis）**：*在低一级尺度（如 120 m + 30 m $\to$ 30 m）上表现最好的方法，在真实全分辨率尺度（30 m + 7.5 m $\to$ 7.5 m）上也一定最好。*

在真实遥感场景中，这一假设经常失效，催生了著名的 **尺度域偏移（Scale Domain Shift）**：
1. **地物纹理并非分形自相似**：30 m 分辨率下屋顶和道路是平滑色块，到了 7.5 m 突然出现车辆、树冠阴影、车道线等全新高频结构，降尺度训练集从未见过这种高频分布。
2. **退化核失配被监督学习记住**：降尺度训练时由人为设计的模糊核 $\mathbf{B}_r$（如高斯核或双三次核）构造 $Y_\downarrow, X_\downarrow$；深度网络会强力过拟合这个人为核。到了全分辨率推理时，真实星载传感器 PSF 与人为核不一致，结果反而出现振铃伪影或细节过平滑。
3. **前沿研究伏笔**：正是因为 Wald 协议存在尺度域偏移，才引出了 Week 7–8 的核心前沿方向——**无监督 / 自监督 / 零样本全分辨率融合（Zero-Shot / Self-Supervised Fusion）**，直接在全分辨率观测 $(Y, X)$ 上借助物理一致性与先验进行优化。

---

#### 2. 全分辨率无参考指标：`QNR`、$D_\lambda$ 与 $D_s$

**Why｜必须在全分辨率下直接验收融合结果。** 为了跳过 Wald 协议的降尺度假设，直接在真实全分辨率输出 $\widehat{Z} \in \mathbb{R}^{B \times HW}$ 上打分，Alparone 等（2008）提出了最经典的无参考综合指标 **QNR（Quality with No Reference）**，将融合失真拆分为**光谱失真 $D_\lambda$** 与**空间失真 $D_s$** 两项。

**What & How｜逐项公式与物理直觉**：
记 $Q(\cdot, \cdot)$ 为 Day 3 推导的单波段结构质量指标 **UIQI**（在局部窗口内计算后取均值）：

1. **光谱失真指数 $D_\lambda$（Spectral Distortion Index）**：
   - **直觉**：如果原始低分图像中波段 $i$ 与波段 $j$ 的相关性很强（$Q(Y_i, Y_j)$ 高），那么融合后的高分波段 $\widehat{Z}_i$ 与 $\widehat{Z}_j$ 也应当保持相近的跨波段相关性。
   - **公式**（理想值为 $0$，越小越好；通常取 $p = 1$）：
     $$
     D_\lambda = \sqrt[p]{\frac{1}{B(B-1)} \sum_{i=1}^{B} \sum_{\substack{j=1 \\ j \neq i}}^{B} \Bigl|\, Q(\widehat{Z}_i, \widehat{Z}_j) - Q(Y_i, Y_j) \,\Bigr|^p}
     $$
     其中求和遍历全部 $B(B-1)$ 个有序不同波段对（由于 $Q$ 对称，等价于对 $\binom{B}{2}$ 个无序波段对求平均）。

2. **空间失真指数 $D_s$（Spatial Distortion Index）**：
   - **直觉**：高分融合波段 $\widehat{Z}_k$ 与高分辅助图之间的空间结构相似度，应当与低分阶段 $Y_k$ 和降尺度辅助图之间的空间结构相似度保持一致。
   - **Pansharpening（单通道全色图 $P$ 与其降尺度版本 $P_\downarrow$）标准公式**（理想值为 $0$，越小越好；通常取 $q = 1$）：
     $$
     D_s = \sqrt[q]{\frac{1}{B} \sum_{k=1}^{B} \Bigl|\, Q(\widehat{Z}_k, P) - Q(Y_k, P_\downarrow) \,\Bigr|^q}
     $$
   - **推广到 HSI-MSI（$b > 1$ 个 MSI 波段）时的口径注意**：每个高光谱波段 $k$ 并不都与所有 MSI 波段强相关。工程上常见两种做法：① 依据 SRF 响应重叠或最高相关性为每个 HSI 波段 $k$ 匹配对应的 MSI 波段 $X_{m(k)}$；② 仅在 MSI 覆盖的光谱区间内配对计算。读论文或写实验时必须核对 $D_s$ 的配对口径。

3. **无参考综合指标 `QNR`**：
   $$
   \operatorname{QNR} = (1 - D_\lambda)^\alpha (1 - D_s)^\beta
   $$
   通常取 $\alpha = \beta = 1$，值域在 $[0, 1]$，越接近 $1$ 越好。

**Boundary｜经典 `QNR` 的两大理论软肋与 `HQNR` 改进**：
1. **“纯上采样作弊”陷阱**：如果直接把 LR-HSI 做简单插值放大（完全不注入 HR-MSI 的空间高频细节），其波段间相关性几乎原封不动，$D_\lambda \approx 0$，往往能让总分 `QNR` 虚高（见 2.2 节实测：纯上采样 $D_\lambda = 0.0000$、`QNR = 0.9429`，但真实图糊得一塌糊涂！）。
   > **铁律**：全分辨率实验**绝不能只汇报一个 `QNR` 总分**，必须同时列出 $D_\lambda$、$D_s$、$\text{QNR}$ 三列，并配上全分辨率局部放大视觉对比图！
2. **依然隐含跨尺度相关性不变假设**：$D_\lambda$ 要求 $Q(\widehat{Z}_i, \widehat{Z}_j) = Q(Y_i, Y_j)$，但高分辨率出现新地物边界时，真实跨波段相关性本就可能变化。为此，**Khan et al. (2009)** 提出改进版光谱失真 $D_\lambda^K$（组成 **HQNR / Hybrid QNR**）：将融合结果 $\widehat{Z}$ 用已知传感器 MTF/PSF 退化回低分尺度，直接计算 $D_\lambda^K = 1 - Q2^n(\widehat{Z}\mathbf{B}_r S_r, Y)$。它严格检验 Wald 一致性准则，避免了跨尺度假设，但代价是依赖准确的传感器 MTF 先验。

---

#### 3. 降尺度 vs 全分辨率评测体系横向对比

| 评测协议 | 融合输入与目标尺度 | 是否有参考 GT | 核心指标 | 核心优势 | 致命局限 | 顶会/顶刊汇报规范 |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **降尺度验证（Wald's Protocol）** | $(Y_\downarrow, X_\downarrow) \to \widehat{Y}$（$h\times w\times B$） | 有伪 GT（原始 $Y$） | `PSNR`、`SSIM`、`SAM`、`ERGAS`、`Q2n` | 客观定量、误差定义清晰、跨方法易对齐 | 存在**尺度域偏移**；易过拟合人为构造的退化核 | 明确说明降尺度 PSF/下采样方式与倍率 $r$ |
| **全分辨率验证（Full-Resolution）** | $(Y, X) \to \widehat{Z}$（$H\times W\times B$） | **无 GT** | $D_\lambda$（或 $D_\lambda^K$）、$D_s$、`QNR`（或 `HQNR`） | 直接检验真实目标尺度的泛化能力 | 无参考指标存在“纯模糊虚高”盲区；依赖一致性/跨尺度假设 | **三项同报**（$D_\lambda, D_s, \text{QNR}$）+ 局部放大视觉图 |

---

#### 4. 数据预处理四大工程避坑点

在写数据加载器（DataLoader）和评测脚本前，以下四个工程坑最容易让实验结果彻底失真：

##### 4.1 归一化口径与物理方程 $X = RZ$ 的冲突

| 归一化方式 | 公式 | 对物理模型 $X = RZ$ 的影响 | 对 `ERGAS` / `SAM` 的影响 | 适用建议 |
| :--- | :--- | :--- | :--- | :--- |
| **全局统一缩放（Global Scaling）** | $Z' = Z / c$，$X' = X / c$（$c$ 为统一常数或全图最大值） | **完美保持**：$X' = R Z'$ 严格成立 | `SAM`、`ERGAS` 完全不变；`PSNR` 与固定 `MAX=1` 对齐 | **强烈推荐（默认基准口径）** |
| **逐波段独立 Min-Max** | $Z'_k = \frac{Z_k - \min(Z_k)}{\max(Z_k)-\min(Z_k)}$ | **严重破坏**：不同波段缩放与平移各异，原 $R$ 失效（需改为 $R' = D_m R D_h^{-1}$ 且出现偏置项） | 扭曲像素光谱曲线形状，直接改变 `SAM` 与 `ERGAS` | **严禁直接套用原始 $R$**；若网络内部使用，评测前必须反归一化回原物理量纲 |
| **逐波段 z-score（零均值）** | $Z'_k = \frac{Z_k - \mu_k}{\sigma_k}$ | **严重破坏**：引入负值与偏置，破坏反射率非负性 | **致命灾难**：$\mu(Z'_k) = 0$，导致 `ERGAS` 分母为零直接爆炸 | **绝对禁止**在 `z-score` 空间直接计算 `ERGAS` 或 `SAM` |

##### 4.2 水汽吸收波段与噪声坏波段清洗
真实遥感高光谱传感器在大气水汽强吸收波长（如 $1.4\,\mu\text{m}$、$1.9\,\mu\text{m}$ 附近）以及传感器边缘波段，接收到的几乎是纯噪声或接近零的信号：
- **经典数据集实情**：`Pavia University` 原始 115 波段已清洗为 **103 波段**；`Indian Pines` 原始 224 波段常剔除 24 个水汽吸收与噪声波段保留 **200 波段**；`AVIRIS` / `PRISMA` / `EnMAP` 原始数据使用前必须先查官方坏波段掩码（Bad Band List）。
- **不清洗的三大后果**：① 坏波段均值 $\mu(Z_k) \approx 0$，直接把整幅图的 `ERGAS` 拉爆几十倍（见 2.2 节实测）；② 训练时噪声波段梯度干扰网络收敛；③ 清洗 HSI 坏波段时，**必须同步删除 SRF 矩阵 $R$ 的对应列**并重新核对响应覆盖（呼应 Day 2）。

##### 4.3 大图切块推理拼接（Patch Tiling）与边界伪影
遥感整景影像尺寸巨大（如 `Chikusei` 为 $2517 \times 2335 \times 128$），单卡显存无法整图前向推理，必须切块（Patching）：
- **无重叠硬拼的坑**：直接按 $64\times 64$ 无重叠切块送入卷积网络再拼回，由于每块边缘的 `Zero-Padding` 与感受野截断，拼出的整图会出现明显的**棋盘格接缝（Blocking Artifacts）**。
- **正确做法（Overlap-Add）**：推理时使用重叠滑窗（例如步长 `stride = patch_size // 2`），拼接时丢弃每个 Patch 外围若干像素（中心裁切）或用二维余弦/汉宁窗加权融合；同时按 Day 2 结论，确保 HR Patch 起点是倍率 $r$ 的整数倍，避免 LR/HR 网格相位错位。

##### 4.4 数据类型精度截断（`uint16` vs `uint8` vs `float32`）
- 室内数据集如 `CAVE` 原始单波段 PNG 是 **16-bit 无符号整数（`0 ~ 65535`）**，遥感 `.mat` 文件常为 `uint16`、`int16` 或 `float64`。
- **常见低级失误**：用默认 8-bit 图像读取接口（如某些不加 `cv2.IMREAD_UNCHANGED` 的 `cv2.imread`）把 16-bit 数据读成 `uint8` 截断，或者把 `0~65535` 错除以 `255.0`，都会导致动态范围严重丢失或数值溢出。读取后第一步务必打印 `dtype`、`min`、`max` 与 `shape` 做强断言检查。

**衔接下一课（Day 5–6）**：前四天我们已经把物理退化、评价指标、Wald/QNR 协议与预处理避坑全部打通。明天（Day 5–6）正式进入实战底座搭建：系统梳理 `CAVE / Harvard / PaviaU / Chikusei / Houston` 五大基准数据集，并动手编写可长期复用的统一数据读取、伪彩色合成、单像素光谱曲线与残差热力图可视化脚本！

---

### 2.2 代码实践 / 实验现象

**实验目的**：用约 45 行纯 NumPy 脚本在一幅合成高光谱数据上完成三项验证：① 核对 **Wald 降尺度协议**的维度流转；② 在全分辨率下实测 **`QNR`、$D_\lambda$、$D_s$** 对三种融合候选（接近理想、纯上采样无细节、跨波段光谱失配）的响应，拆穿“纯上采样 QNR 虚高”陷阱；③ 复现 **1 个水汽坏波段** 与 **`z-score` 零均值化** 导致 `ERGAS` 瞬间爆炸的工程灾难。

```python
import sys, numpy as np

print("Python:", sys.version.split()[0], "| NumPy:", np.__version__)
rng = np.random.default_rng(4)
H, W, B, r = 32, 32, 8, 2

# 1. 构造参考 HR-HSI Z (H, W, B)，生成观测 LR-HSI Y (h, w, B) 与单通道辅助图 P (H, W)
yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
tex = 0.20 * np.sin(6 * np.pi * xx) * np.cos(6 * np.pi * yy) + 0.15 * (xx > 0.5)
Z = np.clip((0.45 + tex)[:, :, None] * np.linspace(0.5, 1.0, B)[None, None, :] + 0.02 * rng.random((H, W, B)), 0.05, 0.95)

def blur_down(img, ratio=2):
    h, w = img.shape[0] // ratio, img.shape[1] // ratio
    return img.reshape(h, ratio, w, ratio, -1).mean(axis=(1, 3)) if img.ndim == 3 else img.reshape(h, ratio, w, ratio).mean(axis=(1, 3))

def uiqi(x, y, eps=1e-12):
    mx, my, vx, vy = np.mean(x), np.mean(y), np.var(x), np.var(y)
    return float((4 * np.mean((x - mx) * (y - my)) * mx * my) / max((vx + vy) * (mx**2 + my**2), eps))

def calc_qnr(fused, lr_hsi, hr_pan, eps=1e-12):
    pan_lr, nb = blur_down(hr_pan, r), fused.shape[-1]
    d_lam = np.mean([abs(uiqi(fused[:, :, i], fused[:, :, j], eps) - uiqi(lr_hsi[:, :, i], lr_hsi[:, :, j], eps))
                     for i in range(nb) for j in range(nb) if i != j])
    d_s = np.mean([abs(uiqi(fused[:, :, k], hr_pan, eps) - uiqi(lr_hsi[:, :, k], pan_lr, eps)) for k in range(nb)])
    return float(d_lam), float(d_s), float((1.0 - d_lam) * (1.0 - d_s))

def calc_ergas(ref, est, ratio=2, eps=1e-12):
    rmse_b = np.sqrt(np.mean((ref - est) ** 2, axis=(0, 1)))
    return float((100.0 / ratio) * np.sqrt(np.mean((rmse_b / np.maximum(np.abs(np.mean(ref, axis=(0, 1))), eps)) ** 2)))

# Wald 降尺度输入构造：将原始观测 Y、P 再退化 r 倍，用原始 Y 作为伪 GT
Y, P = blur_down(Z, r), np.mean(Z, axis=-1)
Y_down, P_down = blur_down(Y, r), blur_down(P, r)
print(f"Wald 尺度流转: 全分辨率 Y={Y.shape}, P={P.shape} -> 降尺度输入 Y_down={Y_down.shape}, P_down={P_down.shape} (伪GT=Y)")

# 对比三种全分辨率融合候选的 QNR 表现
cand_good = Z + rng.normal(0.0, 0.01, size=Z.shape)
cand_blur = np.repeat(np.repeat(Y, r, axis=0), r, axis=1)
cand_spec = Z * np.array([1.15, 0.85, 1.12, 0.88, 1.10, 0.90, 1.08, 0.92])[None, None, :]
for name, cand in [("A.接近理想融合", cand_good), ("B.纯上采样(无细节)", cand_blur), ("C.波段光谱失配", cand_spec)]:
    dl, ds, qnr = calc_qnr(cand, Y, P)
    print(f"{name:14s} | D_lambda={dl:.4f} | D_s={ds:.4f} | QNR={qnr:.4f} | 真实ERGAS={calc_ergas(Z, cand, r):.4f}")

# 预处理避坑演示：混入 1 个近零均值水汽坏波段 vs z-score 零均值标准化
Z_bad = np.concatenate([Z, np.full((H, W, 1), 0.002)], axis=-1)
E_bad = np.concatenate([cand_good, 0.002 + rng.normal(0.0, 0.005, (H, W, 1))], axis=-1)
Z_z = (Z - Z.mean(axis=(0, 1), keepdims=True)) / Z.std(axis=(0, 1), keepdims=True)
E_z = (cand_good - Z.mean(axis=(0, 1), keepdims=True)) / Z.std(axis=(0, 1), keepdims=True)
print(f"ERGAS 正常(8波段)={calc_ergas(Z, cand_good, r):.4f} | 混入1个水汽坏波段={calc_ergas(Z_bad, E_bad, r):.2f} | z-score零均值化={calc_ergas(Z_z, E_z, r):.2e}")
```

**实际运行结果**（本地环境：Python 3.13.9、NumPy 2.3.5）：

- **Wald 维度流转**：全分辨率观测 `Y=(16, 16, 8)`、`P=(32, 32)` $\rightarrow$ 降尺度输入 `Y_down=(8, 8, 8)`、`P_down=(16, 16)`（伪真值为原始 `Y`）。
- **全分辨率无参考 `QNR` 对比**：

| 全分辨率候选结果 | $D_\lambda$（越小越好） | $D_s$（越小越好） | `QNR`（越大越好） | 真实有参考 `ERGAS` | 关键现象诊断 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **A. 接近理想融合** | 0.0123 | 0.0062 | **0.9816** | 1.3519 | 光谱与空间失真均极低，与真实 ERGAS 一致 |
| **B. 纯上采样（无细节）** | **0.0000** | **0.0571** | 0.9429 | 3.9034 | $D_\lambda$ 为 0 拉高了 QNR，但 $D_s$ 明显飙升，暴露未注入高频细节 |
| **C. 波段光谱失配** | **0.0619** | 0.0413 | 0.8994 | 5.9231 | 空间边缘虽在，但 $D_\lambda$ 剧烈恶化（比 A 高 5 倍） |

- **预处理避坑实测**：
  - 正常 8 波段：`ERGAS = 1.3519`；
  - 仅混入 **1 个**均值 `0.002`、噪声 `0.005` 的水汽坏波段：`ERGAS` 飙升至 **`43.03`**（放大 31 倍）；
  - 使用 `z-score` 零均值标准化后计算：`ERGAS` 爆炸至 **`5.87 × 10¹²`**（完全失效）。
- **实验边界**：本脚本为简洁起见，使用 2×2 块均值模拟退化、单通道均值 $P$ 演示 $D_s$，且 `uiqi` 为全图全局统计（真实论文常采用 `32×32` 局部滑窗均值）。数值用于验证机制与工程陷阱，不代表特定真实卫星榜单分数。
- 实验指标 / 对比图路径：数值结果见上表；本次不生成图像。

**费曼自测题（闭卷回答，先不填复盘）**

1. **物理与协议直觉**：向一个刚入门的同学解释什么是 **Wald's Protocol**——为什么它在没有高分真值时能算出 PSNR/ERGAS？它隐含的“尺度不变假设”在真实卫星图像上为什么会失效？
2. **公式与维度推导**：写出无参考指标 $D_\lambda$、$D_s$ 与 `QNR` 的表达式；解释为什么把 LR-HSI 直接插值放大（完全不融合 HR-MSI）往往能得到极低的 $D_\lambda$ 甚至偏高的 `QNR`，以及论文里应该如何防范这种指标“假象”。
3. **工程预处理避坑**：为什么对高光谱做“逐波段独立 Min-Max”会破坏 $X = RZ$ 的物理一致性？为什么混入 1 个近零均值的水汽吸收坏波段会让整幅图的 `ERGAS` 直接报废，且清洗波段时必须同步处理哪个矩阵？

## 3. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 4. 今日知识卡片预览

共 6 张，均为 1080 × 1440 像素（3:4），以学术白、靛蓝与青蓝为统一视觉主题。

![01 没有真值，就自己造一个](../assets/cards/2026-12/2026-12-01_01_cover.png)

*01｜Wald 协议把可观测数据再退化一档，用退化过程本身生成一致解当真值。*

![02 两个因子，一个乘积](../assets/cards/2026-12/2026-12-01_02_formula.png)

*02｜QNR 把融合质量拆成光谱失真与空间失真两项，指数取值必须先声明。*

![03 分数高的那个反而错得最多](../assets/cards/2026-12/2026-12-01_03_comparison.png)

*03｜纯上采样方案空间失真最小、光谱偏得最狠，总分仍排第二。*

![04 指标爆表，常常死在预处理](../assets/cards/2026-12/2026-12-01_04_code.png)

*04｜逐波段 min-max 与 z-score 会破坏 X = RZ 的线性关系，ERGAS 直接从个位数跳到万亿量级。*

![05 为什么零样本是必然需求](../assets/cards/2026-12/2026-12-01_05_concept.png)

*05｜降尺度域里核可估、全分辨率域里核未知，偏移无法靠调参消除。*

![06 降尺度协议漏掉的那一半](../assets/cards/2026-12/2026-12-01_06_summary.png)

*06｜补一条 HQNR 全分辨率验证，才能看见降尺度协议抓不到的尺度域偏移。*

> 卡片口径说明：QNR 的 α、β 在本日实验均取 1；D_λ 遍历 B(B−1) 个有序波段对，判定函数 Q 用 UIQI。三候选数值来自 32×32、B=8、r=2 的 Wald 合成实验，其中 B 组为纯上采样解、C 组为刻意错配 SRF 的解。ERGAS 分母为逐波段均值，故任何把均值压成 0 的归一化都会让指标失去定义。

## 5. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

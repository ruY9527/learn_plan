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

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **Wald 协议的“造真值”与尺度域偏移**：真实星载数据没有 HR-HSI 真值，Wald 协议把 $(Y, X)$ 同倍率再退化一档、用原始 $Y$ 当伪 GT；但它隐含的“尺度不变假设”会在真实全分辨率下失效（新高频地物出现 + 过拟合人为退化核），直接催生了零样本/自监督融合前沿。
> 2. **QNR 的“纯上采样作弊”陷阱**：$\operatorname{QNR}=(1-D_\lambda)^\alpha(1-D_s)^\beta$ 中，若只把 LR-HSI 插值放大（不注入任何高频细节），$D_\lambda \approx 0$ 会把总分虚拉到 `0.94+`；全分辨率评测**必须三项同报（$D_\lambda, D_s, \text{QNR}$）+ 局部放大图**，或改用基于 MTF 退化的 `HQNR`。
> 3. **预处理翻车比模型设计更致命**：逐波段独立 Min-Max 会破坏 $X=RZ$ 的线性一致性；混入 1 个近零水汽坏波段即可把 `ERGAS` 放大 31 倍，而 `z-score` 零均值化会让 `ERGAS` 直接爆炸到 $10^{12}$ 量级。

**位置与权威来源**：Week 1 Day 4（评价与验证体系收官），承接 [Day 3 五大有参考评价指标](./2026-11-30-hsi-msi-metrics.md)。统一符号：不可见目标 $Z\in\mathbb{R}^{B\times HW}$，实际观测 $Y\in\mathbb{R}^{B\times hw}$、$X\in\mathbb{R}^{b\times HW}$（全色特例 $P\in\mathbb{R}^{1\times HW}$），空间退化算子 $\mathbf{B}_r S_r$。权威来源：Wald et al. (1997, *PE&RS*)；Alparone et al. (2008, *PE&RS*, `QNR`)；Khan et al. (2009, *IEEE TGRS*, `HQNR`)；Yokoya et al. (2017)；Dian et al. (2021)。

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Open Remote Sensing 评测协议与工具箱](https://openremotesensing.net/) | OpenRemoteSensing | Wald 降尺度协议与全分辨率无参考评价标准的核心出处 |
| 必读 | [Hyperspectral Pansharpening Toolbox](https://github.com/matciotola/hyperspectral_pansharpening_toolbox) | GRIP-UNINA / GitHub | 参考 QNR、D_λ、D_s 在高光谱场景下的代码实现 |
| 选读 | [PanCollection 全分辨率与降尺度数据集](https://github.com/liangjiandeng/PanCollection) | Deng et al. / GitHub | 对照真实传感器数据预处理、归一化与 MTF 退化管线 |
| 选读 | [HyperEvalSR 评测指标库](https://pypi.org/project/HyperEvalSR/) | PyPI 开源包 | 快速验证降尺度协议下的全参考误差汇总 |
| 选读 | [HIF Benchmarking 预处理流程](https://github.com/magamig/hif-benchmarking) | KU Leuven / GitHub | 对比不同尺度下模拟 LR-HSI 与 HR-MSI 的边界裁剪策略 |

</details>

---

#### 1. 无真值困境与 Wald's Protocol（分步流转推演）

**Why｜真实遥感没有高分高光谱真值。** 面对 `PRISMA / EnMAP / GF-5` 高光谱 + `Sentinel-2 / WorldView` 多光谱的真实星载配对，物理世界根本不存在更高分辨率的真值 $Z$。Wald 提出两大质量准则：**一致性准则**（$\widehat{Z}\mathbf{B}_r S_r \approx Y$）与**合成性准则**（$\widehat{Z}$ 接近理想高分传感器所拍真实图像）。

为了在无真值条件下仍能定量计算有参考指标，点击下方分步推演器，追踪 **Wald 降尺度验证协议**的完整维度流转（以 1.2 节脚本 `H=32, W=32, B=8, r=2` 与真实星载 `30m / 7.5m` 对照为例）：

<div class="il-stepper" data-title="Wald's Protocol（降尺度验证协议）· 四步流转与尺度域偏移">
<section data-step="1. 真实全分辨率观测（无 GT）">

卫星实际拍到两路观测：
- **LR-HSI $Y$**：形状 `(16, 16, 8)`（类比星载 `30 m` 分辨率）；
- **HR-MSI / PAN $X$**：形状 `(32, 32, b)`（类比星载 `7.5 m` 分辨率）。

真实目标 $Z$（`32×32×8`）不可见，无法直接计算 PSNR / SAM / ERGAS。

</section>
<section data-step="2. 双路同倍率空间退化">

将原始观测 $Y$ 与 $X$ 各自再施加一次 $r$ 倍空间退化算子 $\mathbf{B}_r S_r$，把整个问题整体往低分辨率退一步：

$$
\underbrace{Y_\downarrow}_{B \times \frac{hw}{r^2}} = \underbrace{Y}_{B \times hw} \cdot \underbrace{\mathbf{B}_r^{(Y)} S_r^{(Y)}}_{hw \times \frac{hw}{r^2}}, \qquad
\underbrace{X_\downarrow}_{b \times hw} = \underbrace{X}_{b \times HW} \cdot \underbrace{\mathbf{B}_r^{(X)} S_r^{(X)}}_{HW \times hw}
$$

- 在脚本示例（$r=2$）中：`Y_down` 变为 `(8, 8, 8)`，`P_down` 变为 `(16, 16)`（类比退化为 `120 m` + `30 m`）。

</section>
<section data-step="3. 降尺度融合与伪 GT 评测">

将降尺度对 $(Y_\downarrow, X_\downarrow)$ 输入融合模型，重建出降尺度输出 $\widehat{Y} \in \mathbb{R}^{B \times hw}$（形状 `(16, 16, 8)`）。

- 将 $\widehat{Y}$ 与**未退化的原始观测 $Y$**（充当**伪真值 Pseudo-GT**）逐像素对比，即可套用 Day 3 的全套有参考指标 `PSNR / SSIM / SAM / ERGAS / Q2n`！

</section>
<section data-step="4. 尺度域偏移（Scale Domain Shift）风险">

Wald 协议暗含强假设——**尺度不变性**：低一级尺度（`120 m + 30 m → 30 m`）表现最好的模型，在真实全分辨率（`30 m + 7.5 m → 7.5 m`）也一定最好。

真实遥感中该假设经常失效：
1. **地物非分形自相似**：30 m 下屋顶是平滑色块，7.5 m 突然冒出车辆、车道线、树冠阴影等降尺度训练集从未见过的新高频纹理；
2. **过拟合人为退化核**：网络强力记住构造 $Y_\downarrow, X_\downarrow$ 时的人为高斯/双三次核，到全分辨率遇到真实未知 PSF 时出现振铃伪影或过平滑——这正是 Week 7–8 **无监督 / 零样本全分辨率融合**的核心动机。

</section>
</div>

---

#### 2. 全分辨率无参考指标：`QNR`、$D_\lambda$、$D_s$ 与作弊陷阱沙盒

**Why｜必须在全分辨率下直接验收融合结果。** Alparone 等（2008）提出 **QNR（Quality with No Reference）**，记 $Q(\cdot, \cdot)$ 为 Day 3 的单波段结构质量指标 **UIQI**：

1. **光谱失真指数 $D_\lambda$**（理想值 $0$，越小越好；通常 $p=1$）：衡量融合后各波段间相关性是否保持与原 LR-HSI 一致：
   $$
   D_\lambda = \sqrt[p]{\frac{1}{B(B-1)} \sum_{i=1}^{B} \sum_{\substack{j=1 \\ j \neq i}}^{B} \Bigl|\, Q(\widehat{Z}_i, \widehat{Z}_j) - Q(Y_i, Y_j) \,\Bigr|^p}
   $$
2. **空间失真指数 $D_s$**（理想值 $0$，越小越好；通常 $q=1$）：衡量融合波段与高分辅助图的结构相似度是否与低分阶段一致（全色锐化单通道 $P$ 写法）：
   $$
   D_s = \sqrt[q]{\frac{1}{B} \sum_{k=1}^{B} \Bigl|\, Q(\widehat{Z}_k, P) - Q(Y_k, P_\downarrow) \,\Bigr|^q}
   $$
   - **推广到 HSI-MSI（$b>1$）**：需按 SRF 重叠或最高相关性为每个 HSI 波段 $k$ 匹配对应 MSI 波段 $X_{m(k)}$，或仅在 MSI 覆盖区间计算，论文中须显式说明配对口径。
3. **无参考综合指标 `QNR`**（默认 $\alpha=\beta=1$，值域 $[0, 1]$，越大越好）：
   $$
   \operatorname{QNR} = (1 - D_\lambda)^\alpha (1 - D_s)^\beta
   $$

拖动下方交互沙盒滑块，亲手复现 **“纯上采样作弊陷阱”**（将 $D_\lambda$ 拉到 `0.00`、观察即使 $D_s$ 明显变差时 `QNR` 如何依然虚高）：

```il-sim
{
  "title": "QNR 无参考指标交互沙盒：拆穿「纯上采样作弊」陷阱",
  "subtitle": "拖动光谱失真 D_λ、空间失真 D_s 与权重指数 α / β，观察 QNR = (1 - D_λ)^α · (1 - D_s)^β 的欺骗性",
  "params": [
    { "id": "dl", "label": "光谱失真 D_λ", "min": 0.00, "max": 0.40, "step": 0.005, "value": 0.00 },
    { "id": "ds", "label": "空间失真 D_s", "min": 0.00, "max": 0.40, "step": 0.005, "value": 0.06 },
    { "id": "alpha", "label": "光谱惩罚指数 α", "min": 0.5, "max": 3.0, "step": 0.1, "value": 1.0 },
    { "id": "beta", "label": "空间惩罚指数 β", "min": 0.5, "max": 3.0, "step": 0.1, "value": 1.0 }
  ],
  "metrics": [
    { "label": "综合 QNR 总分", "expr": "((1 - dl)^alpha) * ((1 - ds)^beta)", "precision": 4, "highlight": true },
    { "label": "光谱保真项 (1 - D_λ)^α", "expr": "(1 - dl)^alpha", "precision": 4 },
    { "label": "空间保真项 (1 - D_s)^β", "expr": "(1 - ds)^beta", "precision": 4 },
    { "label": "相对满分(1.0)总扣分", "expr": "1 - ((1 - dl)^alpha) * ((1 - ds)^beta)", "precision": 4 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "空间失真 D_s",
    "yLabel": "QNR 总分",
    "xMin": 0,
    "xMax": 0.4,
    "steps": 20,
    "yMin": 0.4,
    "yMax": 1.0,
    "series": [
      { "label": "当前 D_λ 下的 QNR", "expr": "((1 - dl)^alpha) * ((1 - x)^beta)", "color": "#6366f1" },
      { "label": "纯上采样作弊线 (D_λ=0)", "expr": "(1 - x)^beta", "color": "#f59e0b" },
      { "label": "轻微光谱波动 (D_λ=0.05)", "expr": "((1 - 0.05)^alpha) * ((1 - x)^beta)", "color": "#10b981" }
    ]
  },
  "insights": [
    { "when": "dl <= 0.01", "text": "警惕「纯上采样作弊」区间！D_λ ≈ 0 使光谱保真项满分 1.0，即便图像完全发糊（D_s 偏高），QNR 总分仍能虚高达 0.90+！" },
    { "when": "ds >= 0.12", "text": "空间失真 D_s 显著恶化（高频边缘缺失或注入过冲），绝不能只看总分，必须配合局部放大视觉图验收。" },
    { "when": "beta >= 1.5", "text": "调大空间惩罚指数 β 能有效压制纯模糊方案的虚高分数；注意顶会默认 α=β=1，若改动指数必须显式声明。" },
    { "when": "dl > 0.05", "text": "光谱失真 D_λ 明显上升（如波段增益错配或色偏），此时即使空间边缘锐利，QNR 也会被显著拉低。" }
  ]
}
```

**HQNR（Hybrid QNR）改进**：经典 $D_\lambda$ 仍隐含跨尺度相关性不变假设。**Khan et al. (2009)** 提出改用已知传感器 MTF/PSF 将融合结果退化回低分尺度，定义 $D_\lambda^K = 1 - Q2^n(\widehat{Z}\mathbf{B}_r S_r, Y)$ 组成 **HQNR**，严格检验 Wald 一致性准则，代价是依赖准确的传感器 MTF 先验。

---

#### 3. 降尺度 vs 全分辨率评测体系决策级横评

| 评测协议 | 融合输入与目标尺度 | 是否有参考 GT | 核心指标 | 核心优势 | 致命局限 | 顶会/顶刊汇报规范 |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **降尺度验证（Wald's Protocol）** | $(Y_\downarrow, X_\downarrow) \to \widehat{Y}$（$h\times w\times B$） | 有伪 GT（原始 $Y$） | `PSNR`、`SSIM`、`SAM`、`ERGAS`、`Q2n` | 客观定量、误差定义清晰、跨方法易对齐 | 存在**尺度域偏移**；易过拟合人为构造的退化核 | 明确说明降尺度 PSF/下采样方式与倍率 $r$ |
| **全分辨率验证（Full-Resolution）** | $(Y, X) \to \widehat{Z}$（$H\times W\times B$） | **无 GT** | $D_\lambda$（或 $D_\lambda^K$）、$D_s$、`QNR`（或 `HQNR`） | 直接检验真实目标尺度的泛化能力 | 无参考指标存在“纯模糊虚高”盲区；依赖一致性/跨尺度假设 | **三项同报**（$D_\lambda, D_s, \text{QNR}$）+ 局部放大视觉图 |

---

#### 4. 数据预处理四大工程避坑点（交互拆解 + 具体实例）

写 DataLoader 与评测脚本前，点击下方标签页逐个排雷：

<div class="il-tabs" data-title="HSI-MSI 数据预处理四大工程坑与正确姿势">
<section data-tab="坑 1：归一化破坏 X = RZ">

| 归一化方式 | 公式 | 对物理模型 $X = RZ$ 的影响 | 对 `ERGAS` / `SAM` 的影响 | 适用建议 |
| :--- | :--- | :--- | :--- | :--- |
| **全局统一缩放** | $Z' = Z / c,\ X' = X / c$ | **完美保持**：$X' = R Z'$ 严格成立 | `SAM`、`ERGAS` 完全不变；对齐 `MAX=1` | **强烈推荐（默认基准口径）** |
| **逐波段独立 Min-Max** | $Z'_k = \frac{Z_k - \min(Z_k)}{\max(Z_k)-\min(Z_k)}$ | **严重破坏**：原 $R$ 失效，需改为 $R'=D_m R D_h^{-1}$ 且多出偏置项 | 扭曲像素光谱曲线，直接改变 `SAM` 与 `ERGAS` | **严禁直接套原 $R$**；评测前必反归一化 |
| **逐波段 z-score** | $Z'_k = \frac{Z_k - \mu_k}{\sigma_k}$ | **严重破坏**：引入负值与偏置，破坏反射率非负性 | **致命灾难**：$\mu(Z'_k)=0$，导致 `ERGAS` 爆炸 | **绝对禁止**在 `z-score` 空间算 `ERGAS/SAM` |

</section>
<section data-tab="坑 2：水汽与噪声坏波段">

真实传感器在大气水汽强吸收波长（$1.4\,\mu\text{m}$、$1.9\,\mu\text{m}$ 附近）与边缘波段几乎全是纯噪声或近零信号：
- **经典数据集实情**：`Pavia University` 从 115 波段清洗为 **103 波段**；`Indian Pines` 从 224 波段剔除 24 个坏波段保留 **200 波段**；`AVIRIS / PRISMA / EnMAP` 原始数据必查官方 Bad Band List。
- **实测灾难（见 1.2 节）**：仅混入 1 个均值 `0.002` 的水汽坏波段，`ERGAS` 就从 `1.35` 暴涨至 **`43.03`（31 倍）**。
- **同步联动铁律**：清洗 HSI 坏波段时，**必须同步删除 SRF 矩阵 $R$ 的对应列**并重查响应覆盖（呼应 [Day 2](./2026-11-29-psf-fft-srf.md)）。

</section>
<section data-tab="坑 3：大图切块棋盘格接缝">

遥感整景影像尺寸巨大（如 `Chikusei` 为 $2517 \times 2335 \times 128$），单卡显存无法整图推理，必须切块（Patching）：
- **错误做法**：按 $64\times 64$ 无重叠硬切硬拼 $\rightarrow$ 每块边缘因卷积 `Zero-Padding` 与感受野截断产生明显**棋盘格接缝（Blocking Artifacts）**。
- **正确做法（Overlap-Add）**：推理时用重叠滑窗（如 `stride = patch_size // 2`），拼接时做中心裁切或二维余弦/汉宁窗加权融合；同时保证 HR Patch 起点是倍率 $r$ 的整数倍，避免 LR/HR 网格相位错位。

</section>
<section data-tab="坑 4：uint16 精度截断">

室内数据集如 `CAVE` 单波段 PNG 是 **16-bit 无符号整数（`0 ~ 65535`）**，遥感 `.mat` 常为 `uint16 / int16 / float64`。
- **高频低级失误**：用默认 8-bit 读取接口（如 `cv2.imread` 漏加 `cv2.IMREAD_UNCHANGED`）将 16-bit 截断为 `uint8`，或把 `0~65535` 错除以 `255.0`，导致动态范围严重丢失或数值溢出。
- **防呆检查**：DataLoader 读取后第一步必打印 `dtype`、`min`、`max` 与 `shape` 并写强断言。

</section>
</div>

---

### 1.2 代码实践 / 实验现象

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

---

#### 5. 交互式即时自测与费曼检验

```il-quiz
{
  "title": "Day 4 核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "为什么在 Wald 降尺度协议上表现 SOTA 的有监督模型，迁移到真实全分辨率遥感图像时往往性能下滑？",
      "options": [
        "因为全分辨率图像没有办法做卷积运算",
        "存在尺度域偏移（Scale Domain Shift）：真实高分辨率会出现低尺度未见的新高频地物，且模型易过拟合降尺度时的人为退化核",
        "因为全分辨率图像的波段数 B 会突然翻倍"
      ],
      "answer": 1,
      "explain": "Wald 协议依赖尺度不变性假设，但真实场景非分形自相似，且真实传感器 PSF 常与降尺度训练使用的人为核失配。"
    },
    {
      "q": "全分辨率评测中，为什么仅汇报一个 QNR 总分容易被“纯上采样（完全不注入高频细节）”的糊图蒙骗？",
      "options": [
        "因为纯上采样完全保留了 LR-HSI 的波段间相关性，使 D_λ ≈ 0，从而把 (1 - D_λ)(1 - D_s) 虚拉到高位",
        "因为纯上采样的空间失真 D_s 恒等于 0",
        "因为 QNR 计算时只使用了 HR-MSI 而没有使用 LR-HSI"
      ],
      "answer": 0,
      "explain": "纯上采样几乎不改变波段间 UIQI 相关性，D_λ ≈ 0 使光谱项满分 1.0，哪怕 D_s 变差总分仍可高达 0.94+；因此必须三项同报（D_λ, D_s, QNR）+ 局部放大图，或改用 HQNR。"
    },
    {
      "q": "预处理真实遥感高光谱数据时，若剔除了 24 个水汽吸收坏波段，以下哪项联动操作是必须同步完成的？",
      "options": [
        "把剩余波段全部做 z-score 零均值化",
        "同步删除光谱响应矩阵 R 中对应的 24 列，并重新核对响应覆盖与归一化口径",
        "把下采样倍率 r 同步减半"
      ],
      "answer": 1,
      "explain": "X = RZ 的矩阵乘法要求 R 的列数与 Z 的波段数 B 严格对应；删除 HSI 坏波段时必须同步删 R 的对应列并核查有效覆盖。"
    }
  ]
}
```

**开放式费曼自测题（闭卷回答，先不填复盘）**

1. **物理与协议直觉**：向一个刚入门的同学解释什么是 **Wald's Protocol**——为什么它在没有高分真值时能算出 PSNR/ERGAS？它隐含的“尺度不变假设”在真实卫星图像上为什么会失效？
2. **公式与维度推导**：写出无参考指标 $D_\lambda$、$D_s$ 与 `QNR` 的表达式；解释为什么把 LR-HSI 直接插值放大（完全不融合 HR-MSI）往往能得到极低的 $D_\lambda$ 甚至偏高的 `QNR`，以及论文里应该如何防范这种指标“假象”。
3. **工程预处理避坑**：为什么对高光谱做“逐波段独立 Min-Max”会破坏 $X = RZ$ 的物理一致性？为什么混入 1 个近零均值的水汽吸收坏波段会让整幅图的 `ERGAS` 直接报废，且清洗波段时必须同步处理哪个矩阵？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：Wald 协议把现有 $(Y, X)$ 按相同倍率 $r$ 再退化一档得到 $(Y_\downarrow, X_\downarrow)$，拿原始 $Y$ 当伪真值，从而算出 PSNR/ERGAS。其“尺度不变假设”在真实卫星上失效的原因有二：① 地物并非分形自相似，高分辨率会出现车辆、车道线等低分辨率不存在的新高频纹理；② 监督网络会过拟合构造降尺度数据时的人为模糊核，与真实全分辨率传感器 PSF 失配。
2. **第 2 题要点**：$D_\lambda = \frac{1}{B(B-1)}\sum_{i\neq j}|Q(\widehat{Z}_i,\widehat{Z}_j)-Q(Y_i,Y_j)|$，$D_s = \frac{1}{B}\sum_k |Q(\widehat{Z}_k,P)-Q(Y_k,P_\downarrow)|$，$\operatorname{QNR}=(1-D_\lambda)^\alpha(1-D_s)^\beta$。纯上采样几乎不改波段间相关性，导致 $D_\lambda\approx 0$、光谱保真项满分 1.0，把总分虚拉到 `0.94+`。防范规范：必须同时汇报 $D_\lambda, D_s, \text{QNR}$ 三列 + 全分辨率局部放大视觉图，或使用基于 MTF 退化的 `HQNR`。
3. **第 3 题要点**：逐波段独立 Min-Max 对每个波段施加了不同的缩放与平移，原线性关系 $X=RZ$ 不再成立（需改写为 $R'=D_m R D_h^{-1}$ 且引入偏置项）。水汽坏波段均值 $\mu(Z_k)\approx 0$ 会使 `ERGAS` 中的 $\operatorname{RMSE}_k/\mu(Z_k)$ 剧烈爆炸；清洗坏波段时必须同步删除 **SRF 矩阵 $R$ 的对应列**并重核响应覆盖。

</details>

## 2. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览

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

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

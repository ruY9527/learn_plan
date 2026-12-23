---
date: 2026-12-11
week: Week 2
track: review
secondaryTracks: [hsi-msi, dl-math]
type: review
topic: Day 14 - 前两周总复习与阶段周报：HSI-MSI 物理建模、评测底座与传统先验全闭环
summary: 串联前两周 13 篇核心公式、代码坑点与传统先验演进，完成难点池梳理并衔接 Week 3 深度展开与 AI Agent 双线节奏。
tags: [周复盘, 阶段总结, HSI-MSI, 难点池, 传统先验]
status: draft
---

# 2026-12-11｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **阶段一闭环已成**：14 天全勤打通“双路物理退化（$Y=Z\mathbf{B}S, X=RZ$）$\to$ 有/无参考评测体系与可视化工具箱 $\to$ 四大传统先验（CNMF / HySure / CSTF / LTMR）与 ADMM/HQS 分裂求解”，构建了完整的科研与工程地基。
> 2. **十条工程铁律保命底线**：绝大多数 HSI-MSI 复现翻车都不是算法写错，而是栽在**展开未换轴、逐波段 Min-Max 破坏 $X=RZ$、单景大图切块泄漏、PSNR 双口径混用、单一 QNR 假高分**等底层数据契约上。
> 3. **下周正式切换 `4+2+1` 双线稳态**：Week 3 起，周一~周四攻坚 CNN 与深度展开（ResTFNet / SSR-Net / MHF-Net / MoG-DCN），周五~周六启航 AI Agent 底层 Tool-Calling 循环，周日双线复盘。

**位置与目标**：Week 2 Day 7（Day 14，阶段一收官总复盘），依据 [PLAN.md](../plan/PLAN.md) 系统收束前两周核心公式、工程避坑铁律与 [REVIEW_POOL.md](../plan/REVIEW_POOL.md) 难点池，并衔接阶段二启动。

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Hyperspectral-Image-Super-Resolution-Benchmark](https://github.com/junjun-jiang/Hyperspectral-Image-Super-Resolution-Benchmark) | Junjun Jiang / GitHub | 阶段一总复习对照表：退化、指标与传统四大流派 |
| 必读 | [Boyd et al. ADMM 专著（PDF）](https://stanford.edu/~boyd/papers/pdf/admm_distr_stats.pdf) | Stanford | 回顾阶段一最重要的变量分裂与优化工具箱 |
| 选读 | [HySure 官方源码](https://github.com/alfaiate/HySure) | Simões et al. / GitHub | 复习子空间与 VTV 正则的闭环实现 |
| 选读 | [LTMR 官方源码](https://github.com/renweidian/LTMR) | Dian & Li / GitHub | 复习非局部张量低秩先验与交替更新 |
| 选读 | [Open Remote Sensing 评测与数据门户](https://openremotesensing.net/) | OpenRemoteSensing | 串联 Wald 协议与无参考指标的权威参考 |

</details>

---

#### 1. 阶段一（前两周）全景知识串联图谱

```text
=========================== Week 1：物理建模与工程底座 ===========================
[Day 1] 光子预算权衡 → 矩阵展开 Z ∈ R^(B×HW) → Y = ZBS, X = RZ → MAP 逆问题框架
   │
[Day 2] PSF 卷积 ↔ 循环 2D-FFT 边界 → 采样相位 δ → 真实 SRF 物理前提与零空间盲区
   │
[Day 3] 有参考五大指标：mPSNR(≥gPSNR) / mSSIM / SAM(缩放不变) / ERGAS(忌零均值) / Q2n
   │
[Day 4] 无真值评测：Wald 降尺度(尺度域偏移) + 全分辨率 QNR(D_λ, D_s) + 四大预处理坑
   │
[Day 5-6] 五大基准数据集(CAVE/Harvard/Pavia/Chikusei/Houston) + 四合一可视化工具箱 hsi_vis.py
   │
[Day 7] Week 1 复盘 + 实测跑通本地 3:4 卡片自动渲染流水线 (render_cards.py --test)

======================= Week 2：传统经典方法与数学先验演进 =======================
[Day 8]  CNMF：线性混合 Z = EA（端元×丰度非负解混）+ 交替乘法更新（无空间正则、非凸）
   │
[Day 9]  HySure：固定 SVD 光谱基 + 向量总变分 VTV (||AD||_{2,1}) → 全局凸优化
   │
[Day 10] ADMM / HQS：变量分裂解耦 B 与 S → 2D-FFT 闭式解 + p×p 小矩阵逆 + 向量软阈值
   │
[Day 11] CSTF：三阶张量模乘 + Tucker 核心稀疏（保留三维结构，但受限于可分离 PSF 与全局低秩）
   │
[Day 12] LTMR：SVD 子空间 + HR-MSI 引导非局部相似块聚簇 + 频域 t-SVD 低张量多秩
   │
[Day 13] 传统方法全景横评：拆解四大共性瓶颈（表达/速度/失配/调参）→ 直通深度展开 Deep Unfolding
```

---

#### 2. 前两周 8 大必背公式 × 10 条工程铁律（含“错例 vs 正解”交互速查）

点击下方标签页，按**物理建模 / 评测与数据 / 传统先验 / 难点池清单**四维闭卷核对，每一条核心铁律均配具体“错误写法 vs 正确写法”对照：

<div class="il-tabs" data-title="阶段一核心公式、工程十铁律（错例 vs 正解）与难点池清单">
<section data-tab="物理建模与数据契约">

**核心公式 1–2**：
1. **双路物理退化**：$Y = Z\mathbf{B}S + N_h,\quad X = RZ + N_m$（$Z\in\mathbb{R}^{B\times HW}$：左乘 $R$ 混波段，右乘 $\mathbf{B}S$ 混像素）。
2. **MAP 统一母框架**：$\min_Z \frac{1}{2}\|Y - Z\mathbf{B}S\|_F^2 + \frac{\lambda_m}{2}\|X - RZ\|_F^2 + \mu\Phi(Z)$。

**工程铁律（#1, #2, #6）错例 vs 正解**：
- **铁律 1 · 展开先换轴**：
  - ❌ `Z_mat = Z_hwB.reshape(B, -1)`（直接把不同空间像素和波段错位混在一起！）
  - ✅ `Z_mat = Z_hwB.transpose(2, 0, 1).reshape(B, -1)`（先将波段维换至第 0 轴再展平）。
- **铁律 2 · FFT 核中心与边界**：
  - ❌ 直接 `k0[:5,:5] = psf; fft2(k0)`（卷积结果整体平移 2 像素，PSNR 暴跌！）
  - ✅ `k0 = np.roll(k0, (-2, -2), axis=(0, 1))` 将核中心对齐 `(0, 0)`，并明确仅等价于循环边界；非对称核用 `conv2d` 须翻转 $180^\circ$。
- **铁律 6 · 全局缩放保物理方程**：
  - ❌ 对每个波段独立做 Min-Max 归一化 $\to$ 改变了波段间相对增益，**直接破坏 $X = RZ$**！
  - ✅ 统一除以全局最大值（或 16-bit 满量程 `65535.0`），清洗水汽坏波段时必须同步删去 $R$ 的对应列。

</section>
<section data-tab="评测指标与数据集防坑">

**核心公式 3–5**：
3. **光谱角 `SAM`**：$\frac{1}{N}\sum_{p=1}^N \arccos\!\left(\frac{z_p^\top \hat{z}_p}{\|z_p\|_2\|\hat{z}_p\|_2}\right)$（对正标量缩放完全不变）。
4. **全局误差 `ERGAS`**：$\frac{100}{r}\sqrt{\frac{1}{B}\sum_{k=1}^B \bigl(\operatorname{RMSE}_k / \mu(Z_k)\bigr)^2}$（严禁零均值输入）。
5. **无参考 `QNR`**：$(1 - D_\lambda)^\alpha (1 - D_s)^\beta$（必须与 $D_\lambda, D_s$ 及局部视觉放大图同报）。

**工程铁律（#3, #4, #5, #7, #8, #9）错例 vs 正解**：
- **铁律 3 · PSNR 双口径**：由 Jensen 不等式，固定 `MAX` 下恒有 $\operatorname{mPSNR} \ge \operatorname{gPSNR}$；用逐波段 `max(Z_k)` 替代 `MAX=1.0` 可虚高 4~5 dB，对比论文必须统一口径。
- **铁律 4 · SAM/ERGAS 数值雷**：
  - ❌ `np.arccos(cos_val)` 遇浮点 `1.0000001` 直接产出 `NaN`；在 `z-score` 数据上算 `ERGAS` 因分母 $\mu(Z_k)\approx 0$ 直接爆炸。
  - ✅ `np.arccos(np.clip(cos_val, -1.0, 1.0))` + 明确角度/弧度（$57.3\times$ 差）；保证非负反射率输入。
- **铁律 5 · 拒报单一 QNR**：双三次纯上采样即可拿到 $D_\lambda \approx 0$ 虚拉 `QNR`，必须同报 $(D_\lambda, D_s, \text{QNR})$ 与局部细节图。
- **铁律 7 & 8 · 读取与防泄漏**：
  - `Chikusei`（MATLAB v7.3 HDF5）用 `h5py` 读取后需 `.transpose(2, 1, 0)`；CAVE 16-bit PNG 需 `IMREAD_UNCHANGED` + 自然数字排序。
  - `PaviaU / Chikusei / Houston` 单景大图严禁先重叠切块再 `train_test_split`（严重空间泄漏！），必须先在物理坐标上划界隔离测试区。
- **铁律 9 · 对比图双共享**：伪彩色图跨方法共享 GT 的 2%–98% 拉伸界；误差热力图共享 `vmin=0` 与 `99.5%` 分位 `shared_vmax` + `inferno / viridis`。

</section>
<section data-tab="传统先验与优化铁律">

**核心公式 6–8**：
6. **CNMF 耦合分解**：$Y \approx E(A\mathbf{B}S),\quad X \approx (RE)A$（$Y$ 学高分光谱端元 $E$，$X$ 学高分空间丰度 $A$）。
7. **HySure VTV 先验**：$\phi_{\mathrm{VTV}}(A) = \sum_{j=1}^{HW}\sqrt{\sum_{i=1}^p \bigl((AD_h)_{i,j}^2 + (AD_v)_{i,j}^2\bigr)}$（跨通道联合 $\ell_{2,1}$ 范数，共享边缘保真）。
8. **CSTF 张量耦合**：$\mathcal{Y} = \mathcal{C}\times_1 P_1 W_1 \times_2 P_2 W_2 \times_3 W_3,\;\mathcal{X} = \mathcal{C}\times_1 W_1 \times_2 W_2 \times_3 R W_3$（模-3 展开即回退矩阵模型 $X=RZ$）。

**工程铁律（#10）错例 vs 正解**：
- **铁律 10 · 退化核不可盲目硬套**：
  - ❌ 在真实卫星数据上把仿真高斯 PSF 或错位 2 波段的 SRF 硬塞进固定核 ADMM $\to$ 实测 PSNR 直接暴跌 **`12.09 dB`**！
  - ✅ 非盲实验必须严格核对 PSF/SRF 与采样相位 $\delta$；真实未知退化场景须转向可学习退化展开网络（MHF-Net / MoG-DCN）或盲融合。

</section>
<section data-tab="难点池与待复习清单">

**已有到期条目核对**：[REVIEW_POOL.md](../plan/REVIEW_POOL.md) 中 `H-01`（SAM vs ERGAS）与 `A-01`（Workflow vs Agent）当前仍标记为「待复习」（复习次数 0），闭卷口述通过后可更新为第 1 次回顾（`+7d`）。

**Week 2 建议新增登记的 5 条高频难点**：

| 建议主题 | 一句话核心避坑要点 | 对应笔记 |
| :--- | :--- | :--- |
| **CNMF 非凸与 $D>b$ 欠定** | 乘法更新天然保非负但联合非凸；真实端元数 $D \gg b$ 时仅靠 $X=E_m A$ 解 $A$ 欠定且无空间正则。 | [Day 8](./2026-12-05-cnmf-spectral-unmixing.md) |
| **HySure 记号与阶梯效应** | Simões 原论文用 $Z$ 表示子空间系数 $A$；$\lambda_\phi$ 过大时 VTV 在斜坡纹理处产生块状阶梯过平滑。 | [Day 9](./2026-12-06-hysure-subspace-vtv.md) |
| **ADMM vs HQS 分裂差异** | ADMM 引入对偶累积变量 $D_k$ 固定 $\mu$ 精确收敛；HQS 无对偶需 $\mu$ 退火，但结构最简最常用于深度展开。 | [Day 10](./2026-12-07-admm-hqs-optimization.md) |
| **CSTF 空间可分离假设** | $\mathcal{Y}=\mathcal{Z}\times_1 P_1\times_2 P_2$ 仅适用于可分离模糊核，面对斜向运动模糊或全局非低秩纹理会失效。 | [Day 11](./2026-12-08-cstf-tucker-tensor.md) |
| **LTMR 非局部张量与 t-SVT** | 用清晰 HR-MSI 聚簇相似块构成 $(d^2, K_i, p)$ 张量，沿第 3 维 1D-FFT 后逐切片 SVD 收缩；精度高但极慢。 | [Day 12](./2026-12-09-ltmr-nonlocal-tensor.md) |

</section>
</div>

---

#### 3. HSI-MSI 逆问题规模、欠定率与显存账单沙盒

进入 Week 3 PyTorch 实战前，必须对“不同数据集与下采样倍率下，逆问题有多病态、单张图像占多少显存”有肌肉记忆级直觉。拖动下方滑块实时算账（例如模拟 CAVE `B=31, b=3, r=4` vs PaviaU `B=103, b=4, r=8`）：

```il-sim
{
  "title": "HSI-MSI 逆问题规模、观测欠定率与显存账单沙盒",
  "subtitle": "拖动倍率 r、高光谱波段 B、多光谱波段 b 与边长 H，量化观测方程占比与 FP32 张量显存开销",
  "params": [
    { "id": "r", "label": "空间下采样倍率 r", "min": 2, "max": 16, "step": 2, "value": 4 },
    { "id": "B", "label": "高光谱波段数 B", "min": 16, "max": 200, "step": 4, "value": 31 },
    { "id": "b", "label": "多光谱波段数 b", "min": 1, "max": 16, "step": 1, "value": 4 },
    { "id": "H", "label": "图像边长 H (= W)", "min": 64, "max": 512, "step": 64, "value": 256 }
  ],
  "metrics": [
    { "label": "观测/未知方程比 (越低越病态)", "expr": "(B / (r^2) + b) / B * 100", "unit": "%", "precision": 1, "highlight": true },
    { "label": "未知变量总数 B·H²", "expr": "B * H * H / 1000000", "unit": "M", "precision": 2 },
    { "label": "总观测数据量 (B/r²+b)·H²", "expr": "(B / (r^2) + b) * H * H / 1000000", "unit": "M", "precision": 2 },
    { "label": "单张 HR-HSI FP32 显存", "expr": "B * H * H * 4 / 1048576", "unit": "MB", "precision": 1 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "空间下采样倍率 r",
    "yLabel": "观测方程 / 未知数占比 (%)",
    "xMin": 2,
    "xMax": 16,
    "steps": 14,
    "yMin": 0,
    "yMax": 60,
    "series": [
      { "label": "双源融合 (LR-HSI + HR-MSI)", "expr": "min(60, (B / (x^2) + b) / B * 100)", "color": "#6366f1" },
      { "label": "仅靠 LR-HSI 单图超分", "expr": "min(60, (1 / (x^2)) * 100)", "color": "#f59e0b" }
    ]
  },
  "insights": [
    { "when": "r >= 8", "text": "超高倍率区（r ≥ 8）：LR-HSI 提供的方程占比已跌破 1.6%，融合质量高度依赖 HR-MSI 空间结构与强深度先验！" },
    { "when": "B >= 100", "text": "高维遥感波段（B ≥ 100，如 PaviaU/Chikusei）：光谱欠定度急剧升高，且 512×512 单图 FP32 已超 100 MB，训练须切 64×64 Patch。" },
    { "when": "b <= 3", "text": "少波段多光谱（如 RGB b=3）：光谱零空间维度高达 B-b，绝不能仅靠无约束线性反演，必须借力光谱低秩或深度展开。" },
    { "when": "r <= 4", "text": "常规基准倍率（r ≤ 4）：双源观测占比通常在 15%~35% 之间，适合作为 Week 3 深度展开网络的首发评测协议。" }
  ]
}
```

---

#### 4. 阶段一 → 阶段二（`4+2+1` 双线节奏）演进推演

从下周（Week 3）开始，学习节奏由“两周纯奠基”正式切换为 **`4+2+1` 双线稳态**。点击下方分步推演器梳理阶段衔接：

<div class="il-stepper" data-title="阶段一收官 → 阶段二（Week 3）双线启航路线">
<section data-step="1. 阶段一地基验收（Week 1–2）">

- **已完成资产**：14 篇连续笔记、54 张高清 3:4 知识卡片、统一四合一可视化工具箱 [hsi_vis.py](../hsi_msi_fusion/code/hsi_vis.py)。
- **已建立心智模型**：任何 HSI-MSI 融合方法都能秒速拆成“观测保真项 + 先验正则项 + 求解器”三件套，不再被五花八门的论文包装迷惑。

</section>
<section data-step="2. 主线一：周一~周四 HSI-MSI 深度学习">

- **精读与手写**：`ResTFNet` & `SSR-Net`（纯 CNN 双流与双边缘物理损失）$\to$ `MHF-Net`（PGD 深度展开开山作）$\to$ `MoG-DCN` & `HQS 闭式展开`（进阶展开骨架）。
- **实战目标**：跑通首个多场景独立训练/测试流水线，接入 `hsi_vis.py` 产出真实对比图与量化消融表。

</section>
<section data-step="3. 主线二：周五~周六 AI Agent 底层底座">

- **核心机制**：彻底吃透 LLM API 调用、Structured Output（结构化输出）与 Function Calling / Tool-Calling 多轮状态机。
- **实战目标**：不依赖重型黑盒框架，用纯 Python 手写一个 ≤60 行的最小 Tool-Calling Agent 循环，挂载本地笔记检索或指标计算工具。

</section>
<section data-step="4. 双线交汇：科研自动化闭环">

- **长期复利**：把前两周在 HSI-MSI 上重复做的确定性工程（如退化协议核对、PSNR/SAM/ERGAS 自动评测、`hsi_vis.py` 出图、3:4 卡片渲染）逐步封装为 Agent 可调用的 Tool，让第二主线直接反哺科研主线提效。

</section>
</div>

---

### 1.2 代码实践 / 实验现象

**实验目的**：编写一段 18 行纯 Python 进度盘点脚本，自动扫描仓库 `daily/` 笔记与 `assets/cards/` 卡片资产，量化核验阶段一（前两周）的真实产出、草稿状态与待补图队列，确保阶段周报数据 100% 源自仓库实测而非手算估算。

```python
from pathlib import Path
import re

daily_files = sorted(p for p in Path("daily").glob("*.md") if not p.name.endswith("_template.md"))
cards = sorted(p for p in Path("assets/cards").rglob("*.png"))
status_cnt = {"draft": 0, "generated": 0, "published": 0}
draft_list = []

for f in daily_files:
    m = re.search(r"^status:\s*(\w+)", f.read_text(encoding="utf-8"), re.M)
    st = m.group(1) if m else "unknown"
    status_cnt[st] = status_cnt.get(st, 0) + 1
    if st == "draft":
        draft_list.append(f.name)

print(f"Daily notes: {len(daily_files)} | Status: {status_cnt} | Total card PNGs: {len(cards)}")
print("Pending card generation (draft):", draft_list)
```

**实际运行结果**（本地环境：Python 3.13.9，统计截至写入本篇前）：

| 盘点维度 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| **阶段一笔记总数** | 13 篇（含今日共 **14 篇**） | Week 1（Day 1–7）与 Week 2（Day 8–14）连续 14 天全勤完成 |
| **已生成卡片篇数与张数** | **9 篇 / 54 张**高清 3:4 PNG | `2026-11-28` ~ `2026-12-06` 全部回写并通过 `check_repo.mjs` |
| **待补图草稿队列** | 4 篇（含今日共 5 篇） | `12-07` ~ `12-11`，定稿后可批量交由 `render_cards.py` 补齐 |
| **沉淀工程工具** | [hsi_vis.py](../hsi_msi_fusion/code/hsi_vis.py) + [2026-12-03_vis_demo.png](../hsi_msi_fusion/assets/2026-12-03_vis_demo.png) | 后续 Week 3 复现论文对比实验可直接复用 |

- **实验边界**：脚本仅统计仓库当前磁盘上的 Markdown Frontmatter 与 PNG 资产数量，不自动修改 `REVIEW_POOL.md` 或 `PLAN.md` 的勾选状态，保留用户本人确认权。
- 实验指标 / 对比图路径：量化统计见上表；本次不生成图像。

---

#### 5. 阶段一通关交互自测与费曼检验

```il-quiz
{
  "title": "阶段一（前两周）高频避坑通关自测（点击作答）",
  "items": [
    {
      "q": "预处理高光谱立方体 Z ∈ R^(H×W×B) 时，为什么严禁对每个波段独立做 Min-Max 归一化？",
      "options": [
        "因为独立归一化计算量太大，CPU 会卡死",
        "因为独立改变各波段缩放比例与零点会破坏物理观测方程 X = RZ 的线性一致性",
        "因为独立归一化会导致 SAM 光谱角变成负数"
      ],
      "answer": 1,
      "explain": "X = RZ 依赖于 Z 各波段处于同一绝对/相对物理量纲下；逐波段独立缩放相当于左乘了一个未知对角阵与偏置，直接破坏 SRF 线性响应关系。"
    },
    {
      "q": "在 PaviaU / Chikusei 这类单景大型遥感图上划分训练集与测试集，以下哪种做法是正确且无数据泄漏的？",
      "options": [
        "先以步长 16 切出所有 64×64 重叠 Patch，再随机 80%/20% 划分 train_test_split",
        "先在原图物理空间坐标上划定互不重叠的测试区域，再分别在训练区和测试区内部切块",
        "先对整图做双三次上采样后再随机划分像素"
      ],
      "answer": 1,
      "explain": "先重叠切块再随机划分会导致训练集和测试集包含高达 75% 以上的重合像素，产生严重的虚假高 PSNR；必须先做物理空间划界隔离。"
    },
    {
      "q": "在全分辨率无真值评测中，为什么不能只汇报单一 QNR 指标来宣称模型最好？",
      "options": [
        "因为 QNR 的计算不需要用到 LR-HSI",
        "因为简单的双三次上采样就能拿到极低的 D_λ（接近 0），从而虚拉 QNR 总分，必须与 D_λ、D_s 和局部视觉放大图同报",
        "因为 QNR 只能用于 3 波段 RGB 图像"
      ],
      "answer": 1,
      "explain": "QNR = (1 - D_λ)^α (1 - D_s)^β；纯插值图像光谱几乎不变所以 D_λ ≈ 0，但空间极度模糊（D_s 偏大），单看 QNR 容易被光谱高分掩盖空间失真。"
    }
  ]
}
```

**阶段一（前两周）闭卷通关开放题（先口述，暂不填复盘）**

1. **全链路贯通**：给定一对真实卫星的 LR-HSI 与 HR-MSI，请一口气说出从“数据读取与清洗 $\to$ 退化建模 $\to$ 传统优化求解 $\to$ 降尺度/全分辨率指标评测 $\to$ 四合一可视化验收”全流程中最容易踩的 5 个坑。
2. **先验与优化本质**：不翻笔记，对比 `CNMF`、`HySure`、`CSTF`、`LTMR` 四种传统方法各自用什么数学结构表达先验 $\Phi(\mathcal{Z})$，并解释为什么 `ADMM / HQS` 的变量分裂思想能直接演化出 Week 3 的 **Deep Unfolding** 深度展开网络。
3. **双线启动准备**：下周正式开启 `4+2+1` 节奏（前 4 天 HSI-MSI 深度学习，后 2 天 AI Agent），想一想：前两周我们在 HSI-MSI 上重复做过的哪些确定性工作（如论文退化配置核对、指标脚本调用、卡片渲染），最适合在 Week 3 的 Agent 实战里做成第一个工具（Tool）？

<details class="il-fold">
<summary>点击核对：3 道阶段一通关自测题核心参考要点</summary>

1. **第 1 题要点**：① 读取阶段：`h5py` 反序未 `.transpose(2,1,0)` 或逐波段 Min-Max 破坏 $X=RZ$；② 退化建模：2D-FFT 未将核中心 `roll` 到 `(0,0)` 或单景大图先切块后随机划分导致空间泄漏；③ 优化求解：错位 SRF/PSF 硬套固定核导致 PSNR 崩塌；④ 指标评测：混用 `mPSNR/gPSNR`、`arccos` 未 `clip`、在零均值数据上算 `ERGAS`、只报单一 `QNR`；⑤ 可视化：未跨方法共享 GT 拉伸界与误差热力图 `shared_vmax`。
2. **第 2 题要点**：CNMF 用非负端元-丰度矩阵分解（LMM）；HySure 用固定 SVD 光谱基 + 跨通道联合 VTV；CSTF 用三阶 Tucker 分解 + 核心 $\ell_1$ 稀疏；LTMR 用 HR-MSI 引导非局部相似块聚簇 + 频域 W-TNN 低多秩。ADMM/HQS 把数据保真步与先验去噪步彻底解耦，使得深度展开只需把外层迭代展开成 $K$ 层网络、用轻量 CNN/U-Net 替换近端步即可端到端训练。
3. **第 3 题要点**：最适合优先封装为确定性 Tool 的三类任务：① **指标评测工具**（输入预测与 GT 路径，统一按仓库标准输出 `gPSNR / mPSNR / SAM / ERGAS` JSON，彻底消灭口径混乱）；② **退化配置校验工具**（检查张量维度、核中心对齐、SRF 归一化与坏波段同步剔除）；③ **仓库笔记/难点池检索工具**（按关键词拉取历史笔记与 `REVIEW_POOL.md` 待复习条目）。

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

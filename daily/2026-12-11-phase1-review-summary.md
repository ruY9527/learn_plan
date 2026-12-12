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

## 1. 晨间复习（15 分钟）
- [ ] **前 6 分钟：回看昨日传统方法全景横评**（[2026-12-10 传统方法横评总结](./2026-12-10-traditional-methods-comparison.md#21-论文--理论要点)）。闭卷口述：从 `CNMF → HySure → CSTF → LTMR`，每一代分别升级了哪一项先验？传统方法共同卡死在哪四堵墙上？
- [ ] **随后 9 分钟：集中清查复习池待复习条目**（[REVIEW_POOL.md](../plan/REVIEW_POOL.md)）。先不看答案闭卷核对 `H-01`（SAM vs ERGAS）与 `A-01`（Workflow vs Agent 边界），回顾完成后手动更新复习次数（`0 → 1`）与下次复习日期（`+7d`），并从下方 2.1 节筛选仍模糊的 Week 2 难点同步登记入池。
- 发现仍模糊的点（今日总复盘后集中登记到 `plan/REVIEW_POOL.md`）：

## 2. 今日核心学习内容（原始记录）

### 2.1 论文 / 理论要点

**今日位置与目标**：按照 [PLAN.md](../plan/PLAN.md)，今天是 **Week 2 · Day 7（Day 14）**，标志着 **阶段一（第 1~2 周奠基期）** 正式收官！过去 13 天我们零中断打通了 HSI-MSI 图像融合的物理模型、评测体系、基准数据集、科研可视化工具与四大传统先验。今天系统完成三件事：① 串联前两周完整知识图谱与 8 大必背公式速查表；② 汇总前两周工程避坑十铁律与 Week 2 难点池候选；③ 明确下周 **阶段二（Week 3：`4+2+1` 双线节奏正式启动——深度学习/深度展开 + AI Agent 底层底座）** 的 3 个核心目标。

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

#### 2. 前两周 8 大必背核心公式速查表（闭卷手推清单）

| 序号 | 所属主题 | 核心公式 | 关键维度与一句话直觉 |
| :---: | :--- | :--- | :--- |
| **1** | 双路物理退化 | $Y = Z\mathbf{B}S + N_h,\quad X = RZ + N_m$ | $Z\in\mathbb{R}^{B\times HW}$：左乘 $R$ 混波段，右乘 $\mathbf{B}S$ 混像素 |
| **2** | MAP 统一母框架 | $\min_Z \frac{1}{2}\|Y - Z\mathbf{B}S\|_F^2 + \frac{\lambda_m}{2}\|X - RZ\|_F^2 + \mu\Phi(Z)$ | 前两项保物理观测，后一项靠先验缩小欠定解空间 |
| **3** | 光谱角 `SAM` | $\frac{1}{N}\sum_{p=1}^N \arccos\!\left(\frac{z_p^\top \hat{z}_p}{\|z_p\|_2\|\hat{z}_p\|_2}\right)$ | 测逐像素光谱向量夹角，对正标量缩放完全不变 |
| **4** | 全局误差 `ERGAS` | $\frac{100}{r}\sqrt{\frac{1}{B}\sum_{k=1}^B \bigl(\operatorname{RMSE}_k / \mu(Z_k)\bigr)^2}$ | 按波段均值消量纲、按倍率 $r$ 标定，严禁零均值输入 |
| **5** | 无参考 `QNR` | $(1 - D_\lambda)^\alpha (1 - D_s)^\beta$ | 全分辨率无 GT 评价；须与 $D_\lambda, D_s$ 及视觉图同报 |
| **6** | CNMF 耦合分解 | $Y \approx E(A\mathbf{B}S),\quad X \approx (RE)A$ | $Y$ 学高分光谱端元 $E$，$X$ 学高分空间丰度 $A$ |
| **7** | HySure VTV 先验 | $\phi_{\mathrm{VTV}}(A) = \sum_{j=1}^{HW}\sqrt{\sum_{i=1}^p \bigl((AD_h)_{i,j}^2 + (AD_v)_{i,j}^2\bigr)}$ | 跨通道联合 $\ell_{2,1}$ 范数，平坦区清零、共享边缘保真 |
| **8** | CSTF 张量耦合 | $\mathcal{Y} = \mathcal{C}\times_1 P_1 W_1 \times_2 P_2 W_2 \times_3 W_3,\;\mathcal{X} = \mathcal{C}\times_1 W_1 \times_2 W_2 \times_3 R W_3$ | 保留三阶张量结构，模-3 展开即回退矩阵模型 $X=RZ$ |

---

#### 3. 难点池（`REVIEW_POOL.md`）扫尾与 Week 2 候选难点清单

**已有到期条目核对**：[REVIEW_POOL.md](../plan/REVIEW_POOL.md) 中 `H-01`（SAM vs ERGAS）与 `A-01`（Workflow vs Agent）当前仍标记为「待复习」（复习次数 0），建议今天闭卷口述通过后统一更新为第 1 次回顾（`+7d`）。

**Week 2 建议新增登记的 5 条高频难点**（回看后勾选依然模糊的条目写入 `REVIEW_POOL.md`）：

| 建议主题 | 一句话核心避坑要点 | 对应笔记 |
| :--- | :--- | :--- |
| **CNMF 非凸与 $D>b$ 欠定** | 乘法更新天然保非负但联合非凸；真实地物端元数 $D \gg b$ 时仅靠 $X=E_m A$ 解 $A$ 仍欠定且无空间正则。 | [Day 8](./2026-12-05-cnmf-spectral-unmixing.md) |
| **HySure 记号与阶梯效应** | Simões 原论文用 $Z$ 表示子空间系数 $A$；$\lambda_\phi$ 过大时 VTV 会在斜坡纹理处产生块状阶梯过平滑。 | [Day 9](./2026-12-06-hysure-subspace-vtv.md) |
| **ADMM vs HQS 分裂差异** | ADMM 引入对偶累积变量 $D_k$ 固定 $\mu$ 即可精确收敛；HQS 无对偶需 $\mu$ 退火，但结构最简最常被展开成深度网络。 | [Day 10](./2026-12-07-admm-hqs-optimization.md) |
| **CSTF 空间可分离假设** | $\mathcal{Y}=\mathcal{Z}\times_1 P_1\times_2 P_2$ 仅适用于可分离模糊核，面对斜向运动模糊或全局非低秩复杂纹理会失效。 | [Day 11](./2026-12-08-cstf-tucker-tensor.md) |
| **LTMR 非局部张量与 t-SVT** | 用清晰 HR-MSI 聚簇相似块构成 $(d^2, K_i, p)$ 张量，沿第 3 维 1D-FFT 后逐切片 SVD 收缩；精度高但推理极慢。 | [Day 12](./2026-12-09-ltmr-nonlocal-tensor.md) |

---

#### 4. 前两周工程与代码避坑十铁律（Phase 1 精华沉淀）

1. **展开先换轴**：三维 `(H, W, B)` 转二维 `(B, H*W)` 必须先 `transpose(2, 0, 1)` 再 `reshape`，切勿直接 `reshape`。
2. **FFT 认清边界与核中心**：同尺寸 2D-FFT 仅等价于**循环边界**，且必须把核中心 `roll` 到 `(0, 0)`；`conv2d` 互相关在非对称核下需翻转 $180^\circ$。
3. **核对 PSNR 双口径**：固定 `MAX` 下恒有 $\operatorname{mPSNR} \ge \operatorname{gPSNR}$；`MAX=1.0` 与逐波段 `max(Z_k)` 可差 4~5 dB。
4. **防 `SAM` 与 `ERGAS` 数值雷**：`arccos` 前必须 `clip(-1, 1)`；核对角度/弧度 57.3× 单位差；严禁在 `z-score` 或含近零坏波段数据上算 `ERGAS`。
5. **全分辨率拒报单一 `QNR`**：纯上采样可拿到 $D_\lambda \approx 0$ 拉高 `QNR`，必须同报 $D_\lambda, D_s, \text{QNR}$ 与局部放大视觉图。
6. **全局缩放保物理方程**：逐波段独立 Min-Max 会破坏 $X = RZ$；清洗水汽坏波段时必须同步删去 $R$ 对应列。
7. **HDF5 反序与自然排序**：`h5py` 读 MATLAB v7.3（如 `Chikusei`）需 `.transpose(2, 1, 0)`；CAVE 散装 16-bit PNG 需 `IMREAD_UNCHANGED` + 自然数字排序。
8. **单景大图空间防泄漏**：`PaviaU / Chikusei / Houston` 必须先在物理坐标上划界隔离测试区，严禁先重叠切块再随机 `train_test_split`。
9. **科研对比图双共享**：伪彩色图必须跨方法共享 GT 的 2%–98% 拉伸界；误差残差热力图必须共享 `vmin=0` 与 `99.5%` 分位 `shared_vmax` 并使用 `inferno / viridis`。
10. **传统方法退化核不可硬套**：SRF 仅偏移 2 个波段即可令 ADMM 掉分 `12+ dB`，真实无先验场景需结合学习型架构或盲融合。

---

#### 5. 阶段二（Week 3）启动预告：`4+2+1` 双线节奏正式开启

从下周（Week 3）开始，仓库正式由“2 周纯奠基”切换为 **`4+2+1` 双线稳态节奏**：
1. **周一 ~ 周四（HSI-MSI 深度学习与深度展开）**：精读 **SSR-Net**、**ResTFNet**、**MHF-Net**（重点对照 Week 2 的 PGD/HQS/ADMM 推导看懂 Deep Unfolding 如何把物理迭代变成网络层），并动手跑通第 1 个开源融合仓库的训练与测试流程，用 `hsi_vis.py` 产出第一组真实对比图与指标表。
2. **周五 ~ 周六（AI Agent 底层底座正式启航）**：掌握 LLM API 调用、Structured Output（结构化输出）与 Function Calling / Tool Use，不依赖重型框架用纯 Python 手写一个 ≤60 行的最小 Tool-Calling 循环（挂载本地笔记读取 / 指标计算工具）。
3. **周日（双线复盘）**：沉淀《Week 3 双线成长周报》，串联科研模型与智能体工程进展。

---

### 2.2 代码实践 / 实验现象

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

**阶段一（前两周）闭卷通关自测题**

1. **全链路贯通**：给定一对真实卫星的 LR-HSI 与 HR-MSI，请一口气说出从“数据读取与清洗 $\to$ 退化建模 $\to$ 传统优化求解 $\to$ 降尺度/全分辨率指标评测 $\to$ 四合一可视化验收”全流程中最容易踩的 5 个坑。
2. **先验与优化本质**：不翻笔记，对比 `CNMF`、`HySure`、`CSTF`、`LTMR` 四种传统方法各自用什么数学结构表达先验 $\Phi(\mathcal{Z})$，并解释为什么 `ADMM / HQS` 的变量分裂思想能直接演化出 Week 3 的 **Deep Unfolding** 深度展开网络。
3. **双线启动准备**：下周正式开启 `4+2+1` 节奏（前 4 天 HSI-MSI 深度学习，后 2 天 AI Agent），想一想：前两周我们在 HSI-MSI 上重复做过的哪些确定性工作（如论文退化配置核对、指标脚本调用、卡片渲染），最适合在 Week 3 的 Agent 实战里做成第一个工具（Tool）？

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

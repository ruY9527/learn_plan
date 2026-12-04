---
date: 2026-12-04
week: Week 1
track: review
secondaryTracks: [hsi-msi]
type: review
topic: Day 7 - Week 1 复盘：HSI-MSI 物理退化、评价协议与 3:4 出图流水线闭环
summary: 串联 Week 1 六天物理模型、指标协议与可视化底座，逐条解析复习池难点并实测跑通 3:4 卡片测试渲染流水线。
tags: [周复盘, HSI-MSI, 难点池, 卡片流水线]
status: draft
---

# 2026-12-04｜今日学习记录

## 1. 晨间复习（15 分钟）
- [ ] **前 5 分钟：复看昨日笔记与示范图**（[2026-12-03 科研级高光谱可视化](./2026-12-03-hsi-visualization-toolkit.md#21-论文--理论要点) 与 [2026-12-03_vis_demo.png](../hsi_msi_fusion/assets/2026-12-03_vis_demo.png)）。闭卷回答：为什么跨方法残差图必须强制共享 `vmin=0` 与 `shared_vmax`？为什么伪彩色图必须共享 GT 的 `2%–98%` 拉伸界？
- [ ] **随后 10 分钟：集中抽查本周复习池到期条目**（[REVIEW_POOL.md](../plan/REVIEW_POOL.md)）。先不看下方 2.1 节第 2 部分的参考解析，闭卷口述 `H-01` 与 `A-01` 的核心要点，完成后手动在 `REVIEW_POOL.md` 中更新复习次数（`0 → 1`）与下次复习日期（`+7d`）。
- 发现仍模糊的点（周复盘结束后集中登记到 `plan/REVIEW_POOL.md`）：

## 2. 今日核心学习内容（原始记录）

### 2.1 论文 / 理论要点

**今日位置与目标**：按照 [PLAN.md](../plan/PLAN.md)，今天是 **Week 1 · Day 7（阶段周复盘 + 跑通本地 3:4 卡片出图流水线）**。过去六天我们集中完成了 HSI-MSI 图像融合的全部基础设施奠基；今天做三件事：① 把 6 天零散知识串成一条端到端科研闭环主线；② 逐条扫尾复习池并筛出本周最值得登记的高频难点；③ 在本地实测跑通 `scripts/render_cards.py --test` 卡片渲染与质量门禁闭环。

---

#### 1. Week 1 知识串联图谱（6 天主线一次打通）

```text
[Day 1 物理建模] 光子预算 E ∝ ΔxΔy·Δλ·Δt → 空间-光谱硬权衡
       │         矩阵展开 Z ∈ R^(B×HW)：左乘 R 混波段 (X=RZ)，右乘 BS 混像素 (Y=ZBS)
       ▼         欠定病态逆问题（约 11% 自由度）→ MAP 框架 + 先验正则项 Φ(Z)
[Day 2 算子工程] 空间 PSF 卷积 ↔ 同尺寸 2D-FFT（仅循环边界+核中心对齐时等价）
       │         下采样相位 δ 决定像素网格；真实 SRF 归一化依赖物理单位与波长支撑
       ▼         零空间构造证明未覆盖波段外推盲区 → 埋下盲融合与无监督伏笔
[Day 3 有参考指标] 单指标均有盲区 → 五大互补指标：mPSNR / mSSIM / SAM / ERGAS / Q2n
       │           实测口径坑：mPSNR ≥ gPSNR (Jensen)；MAX 口径差 4.83 dB；SAM 缩放不变
       ▼
[Day 4 无参考与清洗] 真实星载无 GT → Wald 降尺度协议（隐含尺度不变假设 → 尺度域偏移）
       │             全分辨率无参考 QNR (D_λ, D_s) 及纯上采样虚高盲区 → HQNR 改进
       ▼             四大预处理坑：全局缩放保持 X=RZ；坏波段/z-score 引爆 ERGAS；Overlap-Add
[Day 5 基准数据集] 室内 (CAVE/Harvard) vs 机载 (PaviaU/Chikusei/Houston) vs 星载无参考
       │           防坑：HDF5 轴序 (B,W,H) 反转、16-bit 自然排序、单景图空间防泄漏切分
       ▼           统一数据契约：(H, W, B) float32、[0, 1]、H%r==0 & W%r==0
[Day 6 科研可视化] 四合一视觉证据链：共享 GT 2%–98% 伪彩色 + 红框 Zoom-in
                   + 共享 vmax (99.5% 分位) inferno 残差图 + 单像素物理波长光谱曲线
                   → 已沉淀至 hsi_msi_fusion/code/hsi_vis.py
```

**一句话看穿 Week 1 底层脉络**：前 6 天解决的核心问题只有一个——**在训练任何神经网络之前，先确保物理观测方程不写错、数据不泄漏、指标不算歪、对比图不造假。**

---

#### 2. 复习池（`REVIEW_POOL.md`）到期条目抽查与精炼解析

以下针对 [REVIEW_POOL.md](../plan/REVIEW_POOL.md) 中当前状态为「待复习」且已到期的两条示例条目给出闭卷检验题与精炼解析（不替代本人回顾，自测通过后再手动更新复习记录）：

| 编号 | 抽查自测题 | 精炼解析（核对用） |
| :--- | :--- | :--- |
| **`H-01`**<br>SAM vs ERGAS | 若将一幅高光谱融合结果整体乘以 `1.05`，`SAM` 与 `ERGAS` 分别怎么变化？如果改用 `z-score` 零均值标准化后计算，谁会直接爆炸？ | **本质差异**：`SAM` 测逐像素光谱向量夹角（只认“形状”），对正标量缩放完全不变（`1.05×` 下仍为 $0^\circ$），但对跨波段增益扭曲极敏感；`ERGAS` 测逐波段相对 RMSE 并按空间倍率 $100/r$ 缩放，能立刻抓出幅值偏移，但分母含真值均值 $\mu(Z_k)$，遇零均值 `z-score` 或近零坏波段会直接爆炸。 |
| **`A-01`**<br>Workflow vs Agent | 什么场景应该坚持用确定性 Workflow，什么场景才值得把控制权交给自主 Agent？ | **选型边界**：步骤固定、输入输出清晰、追求低延迟与高确定性（如每日固定脚本渲染 3:4 卡片、跑固定评测管线）用 **Workflow**；当任务路径事先不可穷举、需要根据中间工具反馈动态规划与探索（如开放式论文调研、多轮报错定位与自动修复）时再用 **Agent**。 |

**本周建议新增登记入 `REVIEW_POOL.md` 的 4 条高频候选难点**（学完后勾选仍模糊的条目登记）：
1. **循环 FFT 与反射卷积边界**：同尺寸 2D-FFT 严格等价于循环边界（BCCB），与反射边界仅在图像内部一致、边缘不等价，且必须先把核中心移至 `(0, 0)`。
2. **PSNR 两大口径坑**：固定 `MAX` 下由 Jensen 不等式恒有 $\operatorname{mPSNR} \ge \operatorname{gPSNR}$；`MAX=1.0` 与逐波段 `max(Z_k)` 可差 4~5 dB。
3. **Wald 尺度域偏移与 QNR 盲区**：降尺度训练过拟合人为 PSF 导致全分辨率泛化下降；纯上采样可拿到 $D_\lambda \approx 0$ 拉高 `QNR`，必须同报 $D_\lambda, D_s, \text{QNR}$ 与视觉图。
4. **工程格式与可视化铁律**：`Chikusei`（MATLAB v7.3 HDF5）读入为 `(B, W, H)` 需 `.transpose(2, 1, 0)`；跨方法残差热力图必须强制共享 `vmin=0` 与 `shared_vmax`。

---

#### 3. Week 1 高频易混概念横评表

| 易混概念对 | 核心区别 | 常见踩坑后果 |
| :--- | :--- | :--- |
| **`Z` 展开方向**（$B\times HW$ vs $HW\times B$） | 前者右乘空间算子 $Y=Z\mathbf{B}S$、左乘 $X=RZ$；后者全部转置为 $Y=S\mathbf{B}Z$、$X=ZR^\top$ | 读论文不先看维度定义，公式推导与代码转置全错 |
| **真卷积 vs `conv2d` 互相关** | 真卷积需将空间核翻转 $180^\circ$；PyTorch `conv2d` 默认执行互相关 | 对称高斯核下隐藏错误，一旦换非对称真实 PSF 立刻失配 |
| **`mPSNR` vs `gPSNR`** | 前者先逐波段取对数再平均，后者先全局平均 MSE 再取对数 | 混用两种口径横向对表，出现系统性虚高 |
| **全局缩放 vs 逐波段 Min-Max** | 全局缩放保持 $X'=RZ'$；逐波段独立归一化引入对角矩阵与偏置项 | 在逐波段归一化数据上沿用原 $R$，物理保真项失效 |
| **降尺度验证 vs 全分辨率验证** | 前者有伪 GT（原始 $Y$），后者无 GT 靠 $D_\lambda / D_s / \text{QNR}$ | 只看降尺度高分忽略全分辨率伪影，或只报单一 `QNR` 总分 |
| **独立拉伸 vs 共享 GT 拉伸** | 共享 GT 的 2%–98% 界与统一 `vmax` 保证跨方法公平可比 | 各方法独立拉伸抹平辐射色偏；独立色阶让差方法显得更干净 |

---

#### 4. Week 1 周报素材提炼与 Week 2 衔接

- **Week 1 进度盘点**：
  - 连续 6 天完成 Week 1 全部学习主题（[Day 1](./2026-11-28-hsi-msi-degradation.md) ~ [Day 6](./2026-12-03-hsi-visualization-toolkit.md)），覆盖物理退化、算子实现、指标体系、无参考协议、基准数据与可视化工具；
  - 代码沉淀：在 [hsi_vis.py](../hsi_msi_fusion/code/hsi_vis.py) 落地可复用四合一科研绘图工具箱，并产出示范图 [2026-12-03_vis_demo.png](../hsi_msi_fusion/assets/2026-12-03_vis_demo.png)；
  - 卡片产出进度：已完成 Day 1 正式卡片 1 套（6 张），其余草稿笔记可在定稿后按需批量渲染。
- **Week 2 核心目标预习衔接（传统模型驱动方法与数学先验）**：
  1. **Day 1–3（矩阵分解与稀疏表示）**：精读 **CNMF** 与 **HySure**，吃透端元（Endmember）× 丰度（Abundance）低秩/非负分解与 ADMM / HQS 交替优化；
  2. **Day 4–5（张量分解）**：精读 **CSTF** 与 **LTMR**，从三阶张量 Tucker / CP 低秩视角理解空间-光谱联合先验；
  3. **Day 6–7（传统方法横评与双周总复盘）**：输出传统先验对比表，为 Week 3 的**模型驱动深度展开（Deep Unfolding）**彻底铺平数学地基。

---

### 2.2 代码实践 / 实验现象

**实验目的**：完成 Week 1 Day 7 的工程闭环——在本地实测跑通仓库通用 3:4 知识卡片渲染引擎 `scripts/render_cards.py`（Markdown 规格 JSON → HTML/KaTeX → Playwright Headless Chromium 截图 → 自动版面与公式质检），严格使用 `--test` 模式将所有测试产物隔离在 `output/cards-work/2026-12-04/`，不污染 `assets/cards/`。

**最小测试规格示例**（`output/cards-work/2026-12-04/test-spec.json`）：

```json
{
  "date": "2026-12-04",
  "track": "review",
  "cards": [
    {
      "kind": "summary",
      "title": "Week 1 底座闭环：从退化公式到科研出图",
      "body": [
        {
          "type": "text",
          "text": "本周六天完整打通高光谱融合基础链路：建立双路退化模型与左右乘直觉，验证循环卷积与二维快速傅里叶变换边界，推导五大有参考指标、降尺度协议与无参考评价，并沉淀统一数据加载契约与共享色阶可视化工具。"
        },
        {
          "type": "math",
          "tex": "\\begin{aligned} Y &= Z\\mathbf{B}S + N_h \\\\ X &= RZ + N_m \\end{aligned}"
        },
        {
          "type": "callout",
          "text": "下周进入传统模型驱动方法：从物理保真项走向低秩、非负与稀疏先验。"
        }
      ]
    }
  ]
}
```

**运行命令与三轮实测排坑记录**（本地环境：Python 3.13.9 + Playwright Chromium）：

```powershell
python scripts/render_cards.py --spec output/cards-work/2026-12-04/test-spec.json --test
```

| 实测轮次 | 触发的自动质检结果 | 根因定位 | 修复动作 |
| :--- | :--- | :--- | :--- |
| **第 1 次** | `ERROR: 177 effective body words outside configured limits` | 正文字数超出引擎默认的 `70–130` 有效词密度护栏 | 压缩冗余修饰语，将正文精炼至 `119` 有效词 |
| **第 2 次** | `ERROR: math or layout validation failed` | 查 `validation.json` 发现单行 `\qquad` 双公式右侧坐标 `right=1057.9px` 溢出安全边距 | 将双公式改为 `aligned` 环境的双行对齐排版 |
| **第 3 次** | `{"ok": true, "test": true, "cards": 1, "effective_words": [119]}` | 全部通过：`1080×1440`、`katex_errors: 0`、`overflows: []`、`overlaps: []`、文件大小约 `129 KB < 500 KB` | 流水线验收通过，正式出图时去掉 `--test` 即可自动校验并归档至 `assets/cards/YYYY-MM/` |

- **实验边界**：本次仅在 `--test` 模式下验证了单张复盘卡片的端到端渲染、KaTeX 公式防溢出与字数密度门禁，所有临时产物均隔离在 `output/cards-work/2026-12-04/test/`（被 `.gitignore` 忽略），未向 `assets/cards/` 写入正式卡片。
- 实验指标 / 对比图路径：测试产物保存在本地隔离目录 `output/cards-work/2026-12-04/test/`（不随 Git 提交）。

**Week 1 综合闭卷自测题（检验是否真正吃透第 1 周）**

1. **物理到算子闭环**：从双路观测方程 $Y = Z\mathbf{B}S + N_h$ 与 $X = RZ + N_m$ 出发，串讲“为什么需要 MAP 先验 $\Phi(Z)$”、“为什么同尺寸 2D-FFT 不能直接替代反射边界卷积”以及“为什么 MSI 未覆盖波段存在不可见零空间扰动 $\Delta Z$”。
2. **评测到数据闭环**：如果给你一张真实卫星拍到的 `PRISMA` 高光谱图（有坏波段、无 HR-HSI 真值）和一张 `Sentinel-2` 多光谱图，你会按什么完整顺序完成：① 预处理清洗与归一化；② 降尺度训练/评测；③ 全分辨率无参考与四合一视觉验收？
3. **出图流水线护栏**：`scripts/render_cards.py` 的 `--test` 模式和自动质检机制分别在防什么坑？为什么长公式在 3:4 竖版卡片里优先使用多行 `aligned` 环境？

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

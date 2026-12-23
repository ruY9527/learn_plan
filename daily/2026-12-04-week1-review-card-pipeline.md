---
date: 2026-12-04
week: Week 1
track: review
secondaryTracks: [hsi-msi]
type: review
topic: Day 7 - Week 1 复盘：HSI-MSI 物理退化、评价协议与 3:4 出图流水线闭环
summary: 串联 Week 1 六天物理模型、指标协议与可视化底座，逐条解析复习池难点并实测跑通 3:4 卡片测试渲染流水线。
tags: [周复盘, HSI-MSI, 难点池, 卡片流水线]
status: generated
hasCards: true
---

# 2026-12-04｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **Week 1 底层一句话收束**：在训练任何神经网络之前，前 6 天只做一件事——**确保物理观测方程不写错、数据不泄漏、指标不算歪、对比图不造假**，任何一环静默出错都会让后续全部实验失真。
> 2. **静默错误比报错更危险**：循环 FFT 混用反射边界、逐波段归一化破坏 $X=RZ$、`Chikusei` 漏转置 `(B, W, H)`、残差图不共享 `vmax`，这四类 Bug **都不会触发程序报错**，但会系统性污染科研结论。
> 3. **3:4 知识卡片的自动化质量门禁**：`scripts/render_cards.py --test` 通过 **有效词密度护栏（70–130 词）+ KaTeX 渲染检查 + 元素边界/重叠检测（1080×1440）** 把排版返工关进本地测试沙盒，确认 `ok: true` 后再写入正式资产目录。

**位置与目标**：Week 1 Day 7（周复盘 + 出图流水线闭环），系统收束 [Day 1](./2026-11-28-hsi-msi-degradation.md) ~ [Day 6](./2026-12-03-hsi-visualization-toolkit.md) 的全部底座知识，解析复习池到期条目，并跑通本地 3:4 卡片测试渲染闭环，为 Week 2 传统模型驱动方法（CNMF / HySure / 张量分解）做好铺垫。

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Hyperspectral-Image-Super-Resolution-Benchmark](https://github.com/junjun-jiang/Hyperspectral-Image-Super-Resolution-Benchmark) | Junjun Jiang / GitHub | 复盘本周物理建模、数据与评测口径时对照全景目录 |
| 必读 | [HIF Benchmarking Framework](https://github.com/magamig/hif-benchmarking) | KU Leuven / GitHub | 把本周的退化、指标与数据加载串联为可复现流水线 |
| 选读 | [HyperEvalSR（PyPI）](https://pypi.org/project/HyperEvalSR/) | PyPI 开源包 | 用于后续模型对比实验的统一指标复核 |
| 选读 | [Spectral Python (SPy) 官方文档](https://www.spectralpython.net/) | SPy Docs | 复习波段拉伸与光谱曲线可视化规范 |
| 选读 | [Open Remote Sensing 知识库](https://openremotesensing.net/) | OpenRemoteSensing | 衔接第二周传统优化与子空间方法前的权威索引 |

</details>

---

#### 1. Week 1 知识串联图谱（6 天端到端科研闭环）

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

---

#### 2. Week 1 核心公式、暗坑与复习池精解（多视角选项卡）

点击下方标签页，按「物理算子 / 评价口径 / 数据可视化 / 复习池到期条目」四个视角复盘本周全部高危知识点与具体排错案例：

<div class="il-tabs" data-title="Week 1 核心公式、静默坑点与复习池复盘">
<section data-tab="物理建模与算子边界">

**核心方程**：$Y = Z\mathbf{B}S + N_h$（右乘混像素），$X = RZ + N_m$（左乘混波段），对应 MAP 目标：
$$
\widehat{Z} = \arg\min_{Z}\; \frac{1}{2}\|Y - Z\mathbf{B}S\|_F^2 + \frac{\lambda}{2}\|X - RZ\|_F^2 + \mu\Phi(Z)
$$
**高频排查实例**：
1. **循环 FFT vs 反射边界**：同尺寸 2D-FFT 严格等价于循环卷积（BCCB），必须先将 PSF 核中心移到 `(0, 0)`；若与反射延拓混用，图像四边会出现明显的周期性亮暗伪影。
2. **真卷积 vs `conv2d` 互相关**：PyTorch `conv2d` 默认执行互相关（不翻转卷积核 $180^\circ$），对称高斯核下误差为 0，一旦换非对称真实 PSF 会立刻暴露偏移。
3. **SRF 零空间盲区**：对于 MSI 未覆盖的波段，$R$ 存在非零零空间扰动 $\Delta Z$ 满足 $R\Delta Z = 0$，仅靠光谱保真项永远看不到这些波段的误差。

</section>
<section data-tab="指标口径与无参考盲区">

**具体数值口径案例**：
- **Jensen 不等式**：固定 `MAX` 下恒有 $\operatorname{mPSNR} \ge \operatorname{gPSNR}$；不同论文把 `MAX` 设为 `1.0` 还是逐波段 `max(Z_k)`，同一张图能硬生生差出 **`4.83 dB`**！
- **`SAM` 缩放不变与 `ERGAS` 分母爆炸**：将融合图整体乘以 `1.05`，`SAM` 仍为 `0°`（完全失明），而 `ERGAS` 立刻报警；但若误用 `z-score` 零均值标准化，`ERGAS` 分母 $\mu(Z_k) \to 0$ 会直接炸成 `Inf`。
- **Wald 协议与 `QNR` 盲区**：Wald 降尺度存在“尺度域偏移”；全分辨率 `QNR` 中，毫无空间细节的纯上采样能拿到 $D_\lambda \approx 0$ 从而拉高总分，必须同报 $D_\lambda, D_s, \text{QNR}$ 与四合一视觉图。

</section>
<section data-tab="数据契约与可视化铁律">

**四大静默数据/出图坑**：
1. **轴序反转**：`Chikusei`（MATLAB v7.3 HDF5）读入为 `(B, W, H)`，必须 `.transpose(2, 1, 0)` 才能对齐统一契约 `(H, W, B)`。
2. **空间数据泄漏**：`PaviaU` 单景图先滑窗切块（`64×64, stride=16`）再随机分 Train/Test，相邻块重叠 **75%**，必须先按原图物理坐标隔离切分。
3. **伪彩色独立拉伸**：各方法独立做 2%–98% 拉伸会约掉全局缩放因子，掩盖辐射色偏——必须仅在 GT 上算一次 `(L_GT, U_GT)`。
4. **残差图独立 `vmax`**：不共享 `vmin=0, vmax=shared_vmax`（合并 99.5% 分位）会让最大误差更大的差方法在视觉上反而更暗更干净。

</section>
<section data-tab="复习池到期条目 (H-01 / A-01)">

针对 [REVIEW_POOL.md](../plan/REVIEW_POOL.md) 到期条目的闭卷核对解析（自测通过后手动将复习次数 `0 → 1`，下次复习日顺延 `+7d`）：

| 编号 | 核心差异与决策边界 |
| :--- | :--- |
| **`H-01`（SAM vs ERGAS）** | `SAM` 测逐像素光谱向量夹角（只认形状、对正标量缩放 `1.05×` 完全不变，但对跨波段增益扭曲极敏感）；`ERGAS` 测逐波段相对 RMSE 并乘以 $100/r$，能抓出整体幅值偏移，但分母含 $\mu(Z_k)$，遇 `z-score` 零均值或坏波段会直接爆炸。 |
| **`A-01`（Workflow vs Agent）** | 步骤固定、输入输出清晰、追求确定性与低延迟（如 `render_cards.py` 渲染卡片、固定评测脚本）用 **Workflow**；任务路径不可穷举、需根据中间工具反馈动态规划与试错（如开放式论文调研、多轮报错定位修复）再用 **Agent**。 |

**本周新增登记入 `REVIEW_POOL.md` 的 4 条候选难点**：① 循环 FFT 与反射边界；② `mPSNR ≥ gPSNR` 与 `MAX` 口径差；③ Wald 尺度域偏移与 `QNR` 纯上采样盲区；④ `Chikusei` HDF5 轴序与残差图共享 `vmax`。

</section>
</div>

---

#### 3. Week 1 高频易混概念决策横评表

| 易混概念对 | 核心判据差异 | 静默踩坑后果 |
| :--- | :--- | :--- |
| **`Z` 展开方向**（$B\times HW$ vs $HW\times B$） | 前者右乘空间算子 $Y=Z\mathbf{B}S$、左乘 $X=RZ$；后者全部转置为 $Y=S\mathbf{B}Z$、$X=ZR^\top$ | 读论文不先看维度定义，公式推导与代码转置全错 |
| **真卷积 vs `conv2d` 互相关** | 真卷积需将空间核翻转 $180^\circ$；PyTorch `conv2d` 默认执行互相关 | 对称高斯核下隐藏错误，一旦换非对称真实 PSF 立刻失配 |
| **`mPSNR` vs `gPSNR`** | 前者先逐波段取对数再平均，后者先全局平均 MSE 再取对数 | 混用两种口径横向对表，出现系统性虚高 |
| **全局缩放 vs 逐波段 Min-Max** | 全局缩放保持 $X'=RZ'$；逐波段独立归一化引入对角矩阵与偏置项 | 在逐波段归一化数据上沿用原 $R$，物理保真项失效 |
| **降尺度验证 vs 全分辨率验证** | 前者有伪 GT（原始 $Y$），后者无 GT 靠 $D_\lambda / D_s / \text{QNR}$ | 只看降尺度高分忽略全分辨率伪影，或只报单一 `QNR` 总分 |
| **独立拉伸 vs 共享 GT 拉伸** | 共享 GT 的 2%–98% 界与统一 `vmax` 保证跨方法公平可比 | 各方法独立拉伸抹平辐射色偏；独立色阶让差方法显得更干净 |

---

#### 4. 3:4 知识卡片自动化出图流水线（分步推演 + 布局密度沙盒）

本周除了打通科研代码底座，还在本地跑通了 `Markdown 笔记 → Spec JSON → HTML/KaTeX → Playwright 3:4 PNG → 自动质检门禁` 的完整卡片渲染闭环。点击逐步查看单张卡片的生成与排障流程：

<div class="il-stepper" data-title="Markdown → Spec → Playwright 3:4 卡片自动化流水线">
<section data-step="1. 提炼结构化 Spec JSON">

- 从每日笔记的 `TL;DR`、核心公式与实验表中抽取 6 张卡片结构（`cover / formula / comparison / concept / code / summary`）；
- 每张卡片严格控制为 **1 个核心论点**，正文目标落在 **`70–130` 有效词**密度窗口内，避免变成密密麻麻的 PPT 截屏。

</section>
<section data-step="2. HTML + KaTeX 离线编译">

- 引擎 `scripts/render_cards.py` 将 Spec JSON 注入 1080×1440（3:4）统一学术模板（学术白底 + 专题配色）；
- 使用本地 KaTeX 渲染所有 `math` 块，长公式优先用 `\begin{aligned}...\end{aligned}` 多行对齐，避免单行 `\qquad` 横向撑破安全边距。

</section>
<section data-step="3. Playwright 无头截图与 DOM 质检">

- 启动 Playwright Headless Chromium，按精确视口 `1080×1440` 渲染并输出 `validation.json`；
- 自动执行 5 项硬门禁：① 有效词数在 `[70, 130]`；② `katex_errors == 0`；③ 所有元素边界未超出安全区（`overflows == []`）；④ 块间无重叠（`overlaps == []`）；⑤ 单图体积 `< 500 KB`。

</section>
<section data-step="4. --test 隔离排障与正式归档">

- 调试阶段始终携带 `--test` 参数，将临时产物隔离在 `output/cards-work/YYYY-MM-DD/test/`（不污染 `assets/cards/`）；
- 待质检返回 `{"ok": true}` 后去掉 `--test` 正式输出至 `assets/cards/YYYY-MM/`，并回写进笔记第 3 节完成图文闭环。

</section>
</div>

##### 交互式参数沙盒：3:4 知识卡片版面密度与防溢出预算模拟

拖动下方滑块模拟 `1080 × 1440` 竖版卡片的有效词数、公式行数、正文字号与安全边距，直观理解为什么引擎要卡死 `70–130` 词门禁与 `aligned` 换行：

```il-sim
{
  "title": "3:4 知识卡片 (1080×1440) 版面密度与溢出预算沙盒",
  "subtitle": "调节有效词数、公式行数、字号与边距，实时估算垂直内容占用高度、留白率与词数门禁余量",
  "params": [
    { "id": "words", "label": "正文有效词数", "min": 40, "max": 200, "step": 5, "value": 119 },
    { "id": "math_lines", "label": "KaTeX 公式行数", "min": 0, "max": 4, "step": 1, "value": 2 },
    { "id": "font_px", "label": "正文字号 (px)", "min": 24, "max": 38, "step": 2, "value": 30 },
    { "id": "margin_px", "label": "安全边距 (px)", "min": 48, "max": 96, "step": 8, "value": 72 }
  ],
  "metrics": [
    { "label": "可用内容宽度", "expr": "1080 - 2 * margin_px", "unit": "px", "precision": 0 },
    { "label": "预估垂直占用高度", "expr": "260 + (words * font_px * 1.55 / max((1080 - 2 * margin_px) / font_px, 10)) * font_px * 1.65 + math_lines * 96 + 150", "unit": "px", "precision": 0, "highlight": true },
    { "label": "剩余呼吸留白率", "expr": "clamp((1440 - 2 * margin_px - (260 + (words * font_px * 1.55 / max((1080 - 2 * margin_px) / font_px, 10)) * font_px * 1.65 + math_lines * 96 + 150)) / (1440 - 2 * margin_px), -0.5, 1) * 100", "unit": "%", "precision": 1 },
    { "label": "130 词上限余量", "expr": "130 - words", "unit": "词", "precision": 0 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "正文有效词数",
    "yLabel": "卡片垂直高度 (px)",
    "xMin": 40,
    "xMax": 200,
    "steps": 16,
    "yMin": 400,
    "yMax": 1600,
    "series": [
      { "label": "预估内容总高度 (px)", "expr": "260 + (x * font_px * 1.55 / max((1080 - 2 * margin_px) / font_px, 10)) * font_px * 1.65 + math_lines * 96 + 150", "color": "#6366f1" },
      { "label": "1440px 安全天花板", "expr": "1440 - 2 * margin_px", "color": "#ef4444" }
    ]
  },
  "insights": [
    { "when": "words > 130", "text": "触发词数超限门禁（>130 词）：如实测第 1 轮 177 词所示，必须删去修饰语压缩密度，否则视觉压迫感极强且易底边溢出。" },
    { "when": "words < 70", "text": "低于 70 词密度下限：卡片信息量过稀、留白空洞，应补充 1 条具体数值或反例判据。" },
    { "when": "words >= 70", "text": "黄金排版区间（70–130 词）：如第 3 轮 119 词 + 2 行 aligned 公式，既有呼吸留白又能一屏读完核心结论。" }
  ]
}
```

- **Week 2 衔接预告**：下周进入**传统模型驱动方法与数学先验**——[Day 8 精读 CNMF](./2026-12-05-cnmf-spectral-unmixing.md)（端元×丰度低秩非负解混），随后攻克 HySure（子空间 + 向量总变分凸优化）与 CSTF / LTMR（三阶张量分解），为 Week 3 深度展开铺平数学地基。

---

### 1.2 代码实践 / 实验现象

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

---

#### 5. 交互式即时自测与费曼检验

```il-quiz
{
  "title": "Week 1 综合闭环即时自测（点击作答）",
  "items": [
    {
      "q": "以下哪项操作会静默破坏物理观测方程 X = RZ 的线性一致性，但程序运行完全不会报错？",
      "options": [
        "全立方体除以单一全局最大值 denom 缩放到 [0, 1]",
        "对高光谱每个波段各自独立做 Min-Max 归一化后再沿用原始 SRF 矩阵 R",
        "将空间维度按倍率 r 裁齐到整数倍"
      ],
      "answer": 1,
      "explain": "逐波段独立归一化会引入各波段不同的缩放对角阵与偏置项，使 X' ≠ R Z'；全局统一缩放才能严格保持线性关系。"
    },
    {
      "q": "为什么在 3:4 竖版卡片（1080×1440）第 2 轮测试中，双退化方程会触发 math or layout validation failed？",
      "options": [
        "因为 KaTeX 不支持 \\mathbf{B} 命令",
        "因为单行 \\qquad 并排双公式横向过宽，右侧坐标达到 1057.9px 溢出了安全边距，改为双行 aligned 后即通过",
        "因为卡片背景色不是纯白色"
      ],
      "answer": 1,
      "explain": "3:4 竖版卡片水平有效宽度有限，长公式必须用 \\begin{aligned} 拆成多行对齐以防止右侧溢出。"
    },
    {
      "q": "关于复习池条目 A-01（Workflow vs Agent），以下哪种场景最应该坚持使用确定性 Workflow？",
      "options": [
        "开放式多论文文献调研与未知报错的自主排查修复",
        "每日固定执行 render_cards.py 渲染 3:4 卡片并运行 5 项固定质检门禁",
        "根据实验失败日志自由决定下一步消融假设"
      ],
      "answer": 1,
      "explain": "步骤固定、输入输出明确、要求高确定性与可复现性的渲染/评测管线是确定性 Workflow 的典型主场，强行上 Agent 只会增加延迟与不确定性。"
    }
  ]
}
```

**Week 1 综合闭卷自测题（检验是否真正吃透第 1 周）**

1. **物理到算子闭环**：从双路观测方程 $Y = Z\mathbf{B}S + N_h$ 与 $X = RZ + N_m$ 出发，串讲“为什么需要 MAP 先验 $\Phi(Z)$”、“为什么同尺寸 2D-FFT 不能直接替代反射边界卷积”以及“为什么 MSI 未覆盖波段存在不可见零空间扰动 $\Delta Z$”。
2. **评测到数据闭环**：如果给你一张真实卫星拍到的 `PRISMA` 高光谱图（有坏波段、无 HR-HSI 真值）和一张 `Sentinel-2` 多光谱图，你会按什么完整顺序完成：① 预处理清洗与归一化；② 降尺度训练/评测；③ 全分辨率无参考与四合一视觉验收？
3. **出图流水线护栏**：`scripts/render_cards.py` 的 `--test` 模式和自动质检机制分别在防什么坑？为什么长公式在 3:4 竖版卡片里优先使用多行 `aligned` 环境？

<details class="il-fold">
<summary>点击核对：3 道 Week 1 综合自测题核心参考要点</summary>

1. **第 1 题要点**：双路观测方程仅提供约 11% 的自由度，属严重欠定逆问题，必须靠 MAP 先验 $\Phi(Z)$ 收缩解空间；同尺寸 2D-FFT 严格对应循环边界（BCCB）卷积，与反射边界在边缘不等价；$R \in \mathbb{R}^{b\times B}$ 秩至多为 $b \ll B$，对未覆盖波段存在满足 $R\Delta Z=0$ 的零空间扰动。
2. **第 2 题要点**：① 剔除水汽吸收坏波段、按 `(H, W, B)` `float32` 统一契约做**全局统一缩放**并裁齐为 $r$ 的整数倍；② 按 Wald 协议用已知/估计 PSF 与 SRF 同步降尺度构造伪真值（原 LR-HSI）训练并报五大有参考指标；③ 切回全分辨率输出，同报 $D_\lambda, D_s, \text{QNR/HQNR}$ 并用 `hsi_vis.py` 绘制共享拉伸伪彩色 + Zoom-in + 残差/光谱曲线验收。
3. **第 3 题要点**：`--test` 将调试产物隔离在 `output/cards-work/` 防止半成品污染 `assets/cards/`；自动质检拦截词数过密/过稀、KaTeX 语法错、元素溢出和重叠。3:4 竖版宽度仅 `1080px`，单行长公式极易右侧越界（如实测 `right=1057.9px`），改为 `aligned` 多行对齐可彻底避免水平溢出。

</details>

## 2. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览

共 6 张，均为 1080 × 1440 像素（3:4），以学术白、琥珀与靛蓝为统一视觉主题。

![01 六天串成一条链](../assets/cards/2026-12/2026-12-04_01_cover.png)

*01｜前六天是一条从物理退化到可视化输出的完整链路，断一环后面对不上。*

![02 两个反复出错的判断](../assets/cards/2026-12/2026-12-04_02_table.png)

*02｜SAM 被当成综合指标、工作流被当成智能体，根因都是把手段当判据。*

![03 六组对偶，一眼分辨](../assets/cards/2026-12/2026-12-04_03_comparison.png)

*03｜六对易混概念并排放，只记差异那半句，出事时能立刻定位。*

![04 循环卷积与反射边界](../assets/cards/2026-12/2026-12-04_04_concept.png)

*04｜FFT 等价的是循环卷积，与反射延拓的边界处理混用会在边缘留周期性伪影。*

![05 复盘新增的四个坑](../assets/cards/2026-12/2026-12-04_05_summary.png)

*05｜边界、口径、尺度、轴序四条静默错误，指标不报警而图照常能画。*

![06 把误差关进渲染门禁](../assets/cards/2026-12/2026-12-04_06_code.png)

*06｜出图跑三轮才通过：字数超限、公式右溢、最后 ok true。*

> 卡片口径说明：难点池编号 H-01 与 A-01 沿用复习池原编号；六组对偶中「conv2d 实为互相关」指 PyTorch 的 conv2d 在数学上执行的是互相关运算。流水线三轮返工的报错原文为 177 词超限、right=1057.9px 溢出与第三轮 ok true（119 词、约 129KB）。

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

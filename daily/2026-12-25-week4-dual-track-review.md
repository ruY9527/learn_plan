---
date: 2026-12-25
week: Week 4
track: review
secondaryTracks: [hsi-msi, agent]
type: review
topic: Day 28 - Week 4 双线复盘与成长周报：Transformer/双域融合 × Agent 认知范式与反思闭环
summary: 复盘 Week 4：串联光谱注意力、窗口/双域融合与 Agent 范式及反思，衔接 Week 5。
tags: [周复盘, 阶段总结, Transformer, 双域融合, AI Agent, Reflection]
hasCards: false
status: draft
---

# 2026-12-25｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **Week 4 双线再攀高峰（全勤 28 天无断更）**：HSI-MSI 侧打通了 **光谱自注意力（`MST++` S-MSA）→ 跨模态窗口注意力（`HSR-Net / Interactformer`）→ FFT/DWT 双域融合 → CNN / 深度展开 / Transformer 同口径显存与跨核泛化横评**；AI Agent 侧打通了 **`ReAct / Plan-and-Execute / CodeAct` 认知范式横评（Token 相差 34.3 倍）** 与 **`L1 硬规则 + L2 软 Rubric` 双层 Reflection 闭环**。
> 2. **本周最底层的统一母题是“重构计算坐标系”**：
>    - 高光谱侧把注意力从 $O((HW)^2 C)$ 像素空间搬到 **$O(C^2 HW / h)$ 光谱维**、**$O(HWM^2 C)$ 移位窗口**与 **$O(HW\log HW)$ 频域/小波域**；
>    - Agent 侧把确定性循环从 **$O(M^2)$ 的 LLM 对话上下文**搬回 **`O(1)` 轮数的 Python 沙箱（CodeAct）**，并把格式检查从昂贵软评审搬回**零成本硬规则门禁（L1）**。
> 3. **Week 5 跃迁主线清晰**：HSI-MSI 进入 **顶会级实验工程与消融方法论**（复现第 2 个 SOTA 仓库、损失函数梯度平衡、Overlap-Add 与控制变量消融）；AI Agent 进入 **Context Engineering（上下文工程）与带出处溯源的本地 HSI-MSI 科研 RAG 记忆库**。

**知识锚点与权威来源**：

| 前置依赖 | 今日核心攻坚 | 后续演进衔接 | 一手权威来源 |
| :--- | :--- | :--- | :--- |
| [Day 21 Week 3 双线复盘](./2026-12-18-week3-dual-track-review.md)；Week 4 全 6 篇笔记（Day 22–27） | Week 4 知识串联图谱、核心复杂度/预算公式速查、10 条双线避坑铁律、难点池登记建议与仓库资产实盘 | Day 29 复现第 2 个代表性开源仓库；Day 33–34 上下文工程与本地 HSI-MSI RAG 记忆库 | [PLAN.md](../plan/PLAN.md)；[REVIEW_POOL.md](../plan/REVIEW_POOL.md)；[MST++](https://arxiv.org/abs/2204.07908)；[CodeAct](https://arxiv.org/abs/2402.01030)；[Reflexion](https://arxiv.org/abs/2303.11366) |

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [MST++: Multi-stage Spectral-wise Transformer](https://arxiv.org/abs/2204.07908) | Cai et al. / CVPRW 2022 | 回顾 Week 4 光谱多头自注意力（S-MSA）线性复杂度设计源头 |
| 必读 | [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) | Anthropic Research / 2024 | 串联 ReAct、Plan-and-Execute、Evaluator-Optimizer 选型判据 |
| 选读 | [Swin Transformer: Hierarchical Vision Transformer](https://arxiv.org/abs/2103.14030) | Liu et al. / ICCV 2021 | 巩固局部窗口与移位窗口防跨边界泄漏掩码原理解析 |
| 选读 | [CodeAct（arXiv:2402.01030）](https://arxiv.org/abs/2402.01030) | Wang et al. / ICML 2024 | 复习图灵完备代码动作空间如何把批处理轮次压至常数级 |
| 选读 | [Reflexion（arXiv:2303.11366）](https://arxiv.org/abs/2303.11366) | Shinn et al. / NeurIPS 2023 | 复习外部验证反馈驱动的反思记忆与防空转护栏 |

</details>

---

#### 1. Week 4 双线全景知识串联图谱与量化战果

- **一句大白话类比**：Week 4 像是给上周搭好的“双塔主楼”换上了**涡轮引擎与自动驾驶仪表盘**——左塔（HSI-MSI）不再局限于局部 $3\times 3$ 卷积视野，而是学会了用“**光谱转置注意力 + 移位窗口 + 频域/小波双域**”在 RTX 3060 显存预算内同时抓全局与保锐度；右塔（AI Agent）不再局限于单一 `while` 工具循环，而是掌握了**按任务形态选认知范式（ReAct / Plan-and-Execute / CodeAct）**，并装上了**双层反思 + 快照回滚**的质量安全气囊。
- **本周实测硬核数字汇总（100% 源自仓库真实运行日志）**：
  - **HSI-MSI 侧**：`128×128, dim=48` 下空间自注意力峰值显存高达 **`8,215.99 MB`**，而 `MST++` 光谱注意力仅 **`54.12 MB`**（相差 **151.8 倍**）；跨模态交叉注意力用 HR-MSI 作 Query 时边界锐度 **`6.456`**，反向用模糊 LR-HSI 作 Query 时腰斩至 **`3.226`**；跨退化核测试（$R_1 \to R_2$）中 `HQS-4` 仅需零重训替换算子即可将 PSNR 从 `31.69 dB` 拉回 **`32.86 dB`**。
  - **AI Agent 侧**：扫描本仓库真实 `daily/` 25 篇笔记并统计聚合时，纯串行 `ReAct` 耗费 **27 轮 / `92,161` tokens**，批处理 `ReAct (batch=4)` **9 轮 / `22,922` tokens**，`Plan-and-Execute` **4 轮 / `5,662` tokens**，而 **`CodeAct` 仅 2 轮 / `2,688` tokens（相差 34.3 倍，直省 97.1%）**；Day 27 双层 Reflection 在场景 B 中成功拦截 `2**x` 退化（`68 → 55`）并自动回滚至 `Round 1`。

```text
======================= 主线一（周一~周四）：HSI-MSI 长程依赖与频域双域 =======================
[Day 22] 光谱自注意力 S-MSA (MST++)：O((HW)^2 C) 显存爆炸 → O(C^2 HW/h) 线性空间扩展
   │  (痛点：纯光谱注意力缺乏跨模态高频空间结构显式引导)
[Day 23] 跨模态窗口注意力 (HSR-Net / Interactformer)：HR-MSI 作 Q + 移位窗口防泄漏 + CNN 并行分支
   │  (痛点：空间域窗口仍受局部尺度限制，高频纹理易被平滑)
[Day 24] 频域与小波双域 (FFT / DWT)：振幅/相位解耦全球感受野 + Haar 四子带零损高频注入
   │  (收口：把 CNN / Unfolding / Transformer 放上同一把尺子)
[Day 25] RTX 3060 实测横评：峰值显存相差 151.8x、延迟 4.8x、跨核零重训泛化护城河

======================= 主线二（周五~周六）：AI Agent 认知范式与反思闭环 =======================
[Day 26] 三大认知范式对比：ReAct (27轮/92k) vs Plan-and-Execute (4轮/5.7k) vs CodeAct (2轮/2.7k)
   │  (痛点：执行完初稿可能存在语法损坏、摘要超长或越改越差)
[Day 27] 双层 Reflection / Evaluator-Optimizer：L1 硬规则 + L2 软 Rubric + 四重护栏与 Best-so-far 回滚
```

---

#### 2. Week 4 核心公式速查 × 10 条双线避坑铁律 × 难点池清单

<div class="il-tabs" data-title="Week 4 双线核心公式、十条避坑铁律（❌/✅）与难点池清单">
<section data-tab="HSI-MSI 公式与 5 条铁律">

**核心公式速查**：
1. **空间 vs 光谱注意力计算量比值**：$\dfrac{\text{MACs}_{\text{spatial}}}{\text{MACs}_{\text{spectral}}} = \dfrac{h \cdot HW}{C}$（$HW \gg C$ 时光谱注意力压倒性胜出）。
2. **局部窗口注意力复杂度**：$O(HW M^2 C)$（相比全局空间注意力提速 $(HW / M^2)$ 倍）。
3. **2D-FFT 全局感受野复杂度**：$O(HW \log HW)$，满足实数信号共轭对称性（可用 `rfft2` 省一半内存）。

**HSI-MSI 五条工程避坑铁律**：
1. **铁律 1 · 别在融合任务里做粗暴 ViT Patchify**：❌ 套用 `16×16` 非重叠步长卷积 → ✅ 采用无步长卷积 + `3×3` DWConv 隐式位置编码，消除块状棋盘伪影。
2. **铁律 2 · 跨模态 Attention 的 Query 方向不可写反**：❌ 用模糊的 LR-HSI 当 $Q$ → ✅ 强制用空间锐利的 **HR-MSI 作 $Q$** 检索 LR-HSI 的 $K/V$ 光谱特征。
3. **铁律 3 · 移位窗口必须配循环防泄漏掩码**：❌ `torch.roll` 移位后直接算窗口注意力 → ✅ 叠加 9 区域 `-100` 注意力掩码，严防图像左上角和右下角错误交互。
4. **铁律 4 · 频域网络别只改振幅丢了相位**：❌ 仅用卷积处理 `abs(F)` 忽略 `angle(F)` → ✅ 振幅管纹理强度、相位管空间几何结构位置，须双分支或复数协同保留。
5. **铁律 5 · 架构选型必须看“原始 $B$ 波段”瓶颈与物理接口**：❌ 大波段（$B=128$）盲目堆叠全分辨率空间注意力 → ✅ 显存敏感先投影至隐空间 `dim=48`，跨传感器/跨核场景优先保留 HQS 物理算子接口。

</section>
<section data-tab="AI Agent 协议与 5 条铁律">

**核心公式速查**：
1. **ReAct 串行 Token 二次方爆炸**：$I_{\text{ReAct}}(M, b) \approx (K+1)P + \frac{K(K+1)}{2}(c + bo) = O(M^2 / b)$。
2. **CodeAct 常数轮输入下界**：$I_{\text{CodeAct}}(M) = 2P + L_{\text{code}} + r_{\text{agg}} = O(1)$。
3. **Reflection 指数衰减增量与早停**：$\Delta_t = G_0 \rho (1-\rho)^{t-1} < \delta_{\min} \Rightarrow$ 触发平台期早停。

**AI Agent 五条工程避坑铁律**：
6. **铁律 6 · 别让 ReAct 当人肉 `for` 循环**：❌ 批量扫描 25+ 篇文件逐篇调原子工具 → ✅ 控制流下沉到确定性代码或 `CodeAct` 沙箱，省掉 90%+ Token。
7. **铁律 7 · 绝不在宿主机裸跑 `exec()`**：❌ 只靠正则或 AST 审查就敢执行模型生成代码 → ✅ 生产级 `CodeAct` 必须叠加容器/MicroVM（`--network=none`）与 CPU/内存/超时硬配额。
8. **铁律 8 · L1 硬规则永远排在 L2 软评审前面**：❌ 连 JSON 和公式括号都没检查就花 Token 调 LLM 评审文采 → ✅ 用字典序 `(hard_pass, soft_score)` 赋予硬规则一票否决权。
9. **铁律 9 · 严禁把最后一轮 `drafts[-1]` 直接当成品**：❌ 假设反思轮数越多一定越好 → ✅ 必须维护 **Best-so-far 快照**，发现改写退化立即回滚。
10. **铁律 10 · 反思必须携带具体报错证据与早停阈值**：❌ 只写“请再检查一遍”且不设 `min_delta` → ✅ 注入精确错误行号/字段名并叠加 `max_rounds` + `target_score` + `min_delta` 三重刹车。

</section>
<section data-tab="难点池梳理与更新建议">

核对 [REVIEW_POOL.md](../plan/REVIEW_POOL.md) 当前状态：原有示例项仍待完成回顾。

**Week 4 建议新增登记至难点池的 4 条核心难点**：

| 建议编号 | 主题 / 机制 | 一句话核心避坑要点 | 来源笔记 |
| :--- | :--- | :--- | :--- |
| **H-04** | 光谱注意力 L2 归一化与温度 | `MST++` 对 `Q/K` 沿空间维做 L2 归一化并乘可学习温度 $\sigma_j$，防止高分辨率下点积方差爆炸。 | [Day 22](./2026-12-19-hsi-transformer-spatial-vs-spectral-attention.md) |
| **H-05** | SW-MSA 移位窗口掩码 | 循环移位后图像四边被拼到窗口内，必须构造区域掩码屏蔽跨边界注意力。 | [Day 23](./2026-12-20-cross-modal-window-attention-hsrnet-interactformer.md) |
| **A-04** | CodeAct 沙箱逃逸风险 | AST 黑名单可被 `__class__.__mro__` 等链式反射绕过，安全边界必须在 OS/容器隔离层。 | [Day 26](./2026-12-23-react-plan-execute-codeact-paradigms.md) |
| **A-05** | LLM-as-a-Judge 三大偏差 | 位置偏置、冗长偏置与自我偏好会扭曲打分，必须用正交 Rubric + 证据引用 + 独立评审缓解。 | [Day 27](./2026-12-24-reflection-evaluator-optimizer.md) |

</section>
</div>

---

#### 3. 阶段跃迁推演：Week 4 收官 → Week 5 攻坚路线

<div class="il-stepper" data-title="Week 4 验收 → Week 5 双线三大核心目标推演">
<section data-step="1. 验收 Week 4 全勤成果与代码资产">

- **HSI-MSI 侧**：新增 4 份独立可复现基准脚本（S-MSA、Cross-Modal Window Attention、FFT/DWT 双域、RTX 3060 架构横评）。
- **AI Agent 侧**：新增 2 份核心脚本（三大范式同任务账本对比、双层 Reflection + 四重终止护栏）。

</section>
<section data-step="2. Week 5 目标一：复现第 2 个代表性开源仓库">

- 在 `hsi_msi_fusion/` 中跑通第 2 个 SOTA 开源仓库（深度展开或 Transformer 代表作），严格对齐数据切分、预处理与评价口径。

</section>
<section data-step="3. Week 5 目标二：吃透融合损失函数与可控消融实验">

- 系统对比 `L1 / Charbonnier / 1-cos(SAM) / 梯度 / FFT` 联合损失，掌握随机种子、Warmup+Cosine、EMA、Overlap-Add 推理并完成 1 组带热力图的控制变量消融。

</section>
<section data-step="4. Week 5 目标三：上下文工程与带溯源本地 HSI-MSI RAG">

- 攻克 Context Rot 压缩、Prompt Caching 与混合检索（BM25 + Embedding + RRF），把仓库 `daily/` 与论文笔记变成支持自然语言问答且**强制返回文件路径与章节**的科研记忆库。

</section>
</div>

---

#### 4. 双线架构协同直觉沙盒（数据规模 $M$ 与分辨率 $H$ 的双重拐点）

拖动下方滑块同时观察「**分辨率 $H$** 上升时空间 vs 光谱注意力的显存比值」与「**批处理文件数 $M$** 上升时串行 ReAct vs CodeAct 的 Token 倍率」：

```il-sim
{
  "title": "Week 4 双线复杂度拐点沙盒（空间/光谱比 vs ReAct/CodeAct 比）",
  "subtitle": "固定波段 C=31、窗口 M=8；拖动分辨率边长 H 与扫描文档数 M，感受坐标系重构的威力",
  "params": [
    { "id": "H", "label": "图像边长 H (=W)", "min": 16, "max": 256, "step": 16, "value": 128 },
    { "id": "M", "label": "Agent 批处理记录数 M", "min": 5, "max": 50, "step": 5, "value": 25 }
  ],
  "metrics": [
    { "label": "空间/光谱注意力算力比 (H²/C)", "expr": "H * H / 31", "precision": 0, "highlight": true },
    { "label": "全局/窗口(8×8)加速比", "expr": "(H * H) / 64", "precision": 0 },
    { "label": "串行 ReAct / CodeAct 倍率估算", "expr": "(M * 1200 + M * (M + 1) * 75) / 2688", "precision": 1 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "规模倍数 x (1~10)",
    "yLabel": "相对开销倍数",
    "xMin": 1,
    "xMax": 10,
    "steps": 9,
    "yMin": 0,
    "yMax": 200,
    "series": [
      { "label": "ReAct 平方增长 (相对 x=1)", "expr": "x * x", "color": "#f59e0b" },
      { "label": "CodeAct 常数级 (≈1)", "expr": "1", "color": "#10b981" },
      { "label": "S-MSA 线性空间增长 (≈x)", "expr": "x", "color": "#4f46e5" }
    ]
  },
  "insights": [
    { "when": "H >= 128", "text": "分辨率 ≥128²：全局空间注意力算力已达光谱注意力的 528 倍以上，必须切换到光谱注意力、窗口注意力或频域/小波分支。" },
    { "when": "M >= 20", "text": "批处理条目 ≥20：串行 ReAct 的 O(M²) 历史重发已大幅吞噬预算，应优先下沉至 CodeAct 沙箱或 Plan-and-Execute 执行器。" },
    { "when": "H < 128", "text": "中小尺寸探索区：窗口注意力与光谱注意力均可轻松跑在单卡上，重点关注跨退化核泛化与局部边缘锐度。" }
  ]
}
```

---

### 1.2 代码实践 / 实验现象

**实验目的**：执行只读仓库资产盘点脚本，核验截至 Week 4 收官（写入本篇 Day 28 前）的真实笔记数、卡片资产、状态分布与新增代码清单。

```python
from pathlib import Path
import re

daily = sorted(p for p in Path("daily").glob("*.md") if not p.name.endswith("_template.md"))
cards = sorted(Path("assets/cards").rglob("*.png"))
status_cnt, track_cnt = {}, {}
for f in daily:
    t = f.read_text(encoding="utf-8")
    if m := re.search(r"^status:\s*(\w+)", t, re.M):
        status_cnt[m.group(1)] = status_cnt.get(m.group(1), 0) + 1
    if m := re.search(r"^track:\s*([\w-]+)", t, re.M):
        track_cnt[m.group(1)] = track_cnt.get(m.group(1), 0) + 1
print("notes:", len(daily), "cards:", len(cards), "status:", status_cnt, "tracks:", track_cnt)
```

**真实运行结果**（本地 `D:\software_env\anaconda3\python.exe`，统计截至写入 Day 28 前）：

| 盘点维度 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| **累计学习笔记总数** | 27 篇（含今日共 **28 篇**） | 连续 4 周（Week 1–4）全勤无断更 |
| **按专题分布（写入前）** | `hsi-msi: 20` / `agent: 4` / `review: 3` | 写入本篇后 `review` 增至 4 篇 |
| **状态与卡片资产** | `generated: 9`（54 张 PNG）/ `draft: 18` | Week 4 全部 7 篇（含今日）暂为 `draft`，待集中定稿后批量渲染 |
| **Week 4 新增可运行代码** | **6 份核心工程脚本** | HSI-MSI 4 份：`day22_spatial_vs_spectral_msa.py`、`day23_cross_modal_window_attention.py`、`day24_fft_dwt_dual_domain.py`、`day25_arch_benchmark.py`；Agent 2 份：`day26_agent_paradigms_comparison.py`、`day27_reflection_evaluator_optimizer.py` |
| **参考博客体系升级** | 全站 **28 篇每日笔记 + 7 篇专题手册** | 已完成统一 5 篇精选参考博客/官方文档折叠表覆盖，并写入生成规范模板 |

- **实验边界**：仅统计当前磁盘文件状态，未自动修改 `plan/REVIEW_POOL.md` 中的复习次数与状态字段，保留人工闭卷确认边界。

---

#### 5. Week 4 双线综合自测与费曼闭卷检验

```il-quiz
{
  "title": "Week 4 双线通关综合自测（点击作答）",
  "items": [
    {
      "q": "【HSI-MSI 架构】在 128×128、B=31 的高光谱特征图上，为什么 MST++ 光谱自注意力比标准空间自注意力省下 150 倍以上显存？",
      "options": [
        "因为 MST++ 删除了所有卷积层",
        "因为它沿波段维计算注意力矩阵（C×C）而非像素维（HW×HW），复杂度对分辨率严格线性",
        "因为它把图像裁剪成了 8×8 丢弃了其余像素"
      ],
      "answer": 1,
      "explain": "空间注意力矩阵尺寸为 (HW)×(HW)，随边长四次方暴涨；光谱注意力把每张波段图作 Token，矩阵仅 C×C，对空间分辨率线性扩展。"
    },
    {
      "q": "【AI Agent 范式】当任务需要“遍历 30 篇笔记并按标签/日期做筛选统计聚合”时，哪种范式 Token 效率最高？",
      "options": [
        "纯串行 ReAct 逐篇调用原子读取工具",
        "在系统 Prompt 里写十遍“请简洁思考”",
        "CodeAct：生成紧凑 Python 脚本在隔离沙箱内完成循环聚合，仅回传最终统计摘要"
      ],
      "answer": 2,
      "explain": "串行 ReAct 的输入 Token 随条目数 M 呈 O(M^2) 膨胀；CodeAct 把控制流放回代码层，交互轮次压至常数 2 轮。"
    },
    {
      "q": "【反思闭环】为什么双层 Reflection 必须同时配备 Best-so-far 回滚与平台期早停（min_delta）？",
      "options": [
        "Best-so-far 防止最后一轮改写反而退化破坏成品，min_delta 防止 Δ≈0 时无效空转烧钱",
        "两者都只是为了让代码看起来更长",
        "为了允许硬规则失败的稿件也能通过"
      ],
      "answer": 0,
      "explain": "Day 27 实测场景 B 证明了模型确实可能在后期改写中重新引入禁用语法 2**x；快照回滚保下限，平台期早停控成本。"
    }
  ]
}
```

**3 道开放式费曼自测题（闭卷口述）**：
1. 对比 `MST++`、`Interactformer` 与 `FFT/DWT` 双域网络：它们分别用什么数学/工程思路绕开了“全局空间注意力显存爆炸”？
2. 结合 Day 26 的实测数据，如果让你为自己设计一个**高光谱科研助手**，哪类子任务交给 `ReAct`、哪类交给 `Plan-and-Execute`、哪类交给 `CodeAct`？
3. 本周我们为全站 28 篇笔记都补上了 5 篇权威参考资源，在 Week 5 搭建本地科研 RAG 时，这些外部链接和内部笔记应该怎样分块（Chunking）才能避免检索噪音？

<details class="il-fold">
<summary>点击核对：3 道 Week 4 双线费曼自测题核心参考要点</summary>

1. **第 1 题要点**：① `MST++` 将注意力转置到通道/波段维，把复杂度从 $O((HW)^2 C)$ 降为 $O(C^2 HW/h)$；② `Interactformer / Swin` 将空间切成 $M\times M$ 局部窗口并靠移位掩码跨窗通信，复杂度降为 $O(HWM^2 C)$；③ `FFT/DWT` 借助快速傅里叶变换 $O(HW\log HW)$ 获取全图感受野，并用小波无损拆分高低频子带。
2. **第 2 题要点**：探索未知报错/交互式查资料用 `ReAct`；多阶段长流程（文献调研 → 方案设计 → 实验对比 → 汇总报告）用 `Plan-and-Execute`；批量扫描文件、重算指标矩阵、筛选过滤画图用沙箱隔离的 `CodeAct`。
3. **第 3 题要点**：按 Markdown 标题层级语义切块（避免把公式或表格截断），将 Frontmatter（`date/track/tags`）与所在标题路径作为元数据注入每个 Chunk，并用 BM25 + 向量混合检索 + RRF 重排，返回答案时强制附上 `文件路径 + 章节标题`。

</details>

## 2. 费曼复盘

<!-- 在此用自己的话记录 Week 4 最大收获、模糊概念与下周提醒 -->

## 3. 今日知识卡片预览

<!-- 卡片出图后由 codex_note_to_cards.md 流程自动回写，并将 hasCards 改为 true -->

## 4. 今日总结与思考

- **底层脉络收束**：
- **延伸思考与联想**：

---
date: 2026-12-18
week: Week 3
track: review
secondaryTracks: [hsi-msi, agent]
type: review
topic: Day 21 - Week 3 双线复盘与成长周报：深度展开实战 × AI Agent 底层底座
summary: 系统复盘首个 4+2+1 双线周：串联 CNN/深度展开到多场景训练与纯 Python Agent 循环，沉淀十条避坑铁律并衔接 Week 4。
tags: [周复盘, 阶段总结, Deep Unfolding, AI Agent, 难点池]
hasCards: false
status: draft
---

# 2026-12-18｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **首个 `4+2+1` 双线周完整闭环**：周一~周四完成了 HSI-MSI 从纯 CNN（`ResTFNet / SSR-Net`）到模型驱动深度展开（`MHF-Net` PGD / `MoG-DCN` HQS 闭式步）再到多场景 AMP 训练评测流水线的跨越；周五~周六彻底拆穿 AI Agent 黑盒，亲手实现了 Pydantic 结构化抽取闭环与 ≤60 行纯 Python Tool-Calling 核心循环。
> 2. **双线底层同构性显现**：HSI-MSI 深度展开的本质是“**物理数据步（确定性算子）+ 神经近端步（学习先验）**”交替迭代；AI Agent 的本质是“**本地安全工具步（确定性代码）+ LLM 决策步（概率推理）**”交替循环——两者成败都取决于**确定性边界守卫**（伴随算子内积断言 / `tool_call_id` 强配对与熔断）。
> 3. **下周（Week 4）双线跃迁方向**：HSI-MSI 迈向长程依赖与频域双域（`Fusformer / MST++` 光谱注意力、跨模态交叉注意力与 FFT/DWT）；AI Agent 升级至三大认知范式（`ReAct / Plan-and-Execute / CodeAct`）与 `Reflection` 反思闭环。

**知识锚点与权威来源**：

| 前置依赖 | 今日核心攻坚 | 后续演进衔接 | 一手权威来源 |
| :--- | :--- | :--- | :--- |
| [Day 14 阶段一总复盘](./2026-12-11-phase1-review-summary.md)；Week 3 全 6 篇笔记（Day 15–20） | Week 3 双线知识串联图谱、核心公式/协议速查、10 条双线避坑铁律、难点池梳理与进度盘点 | Day 22 高光谱 Transformer（空间 vs 光谱自注意力）；Day 26–27 ReAct / CodeAct 与 Reflection 实战 | [PLAN.md](../plan/PLAN.md)；[REVIEW_POOL.md](../plan/REVIEW_POOL.md)；[hsi_msi_fusion/README.md](../hsi_msi_fusion/README.md)；[ai_agent/README.md](../ai_agent/README.md) |

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) | Anthropic Research | 复盘 AI Agent 底层底座时的权威工程判据清单 |
| 必读 | [MHF-Net 官方源码](https://github.com/XieQi2015/MHF-net) | Xie et al. / GitHub | 复盘 Week 3 深度展开主线的经典实现 |
| 选读 | [MoG-DCN 官方 PyTorch 实现](https://github.com/chengerr/Model-Guided-Deep-Hyperspectral-Image-Super-resolution) | Dong et al. / GitHub | 回顾 PGD → HQS → 可学习退化算子的演进 |
| 选读 | [OpenAI Function Calling 官方指南](https://platform.openai.com/docs/guides/function-calling) | OpenAI Docs | 速查手写工具调用循环的协议字段 |
| 选读 | [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) | Lilian Weng / Blog | 衔接 Week 4 ReAct / Plan-and-Execute / CodeAct 进阶 |

</details>

---

#### 1. Week 3 双线全景知识串联图谱与痛点回顾

- **一句大白话类比**：Week 3 是把前两周建好的“物理地基”正式盖成**双塔主楼**的一周——左塔（HSI-MSI）把传统优化的每一步展开成可训练的神经网络层，既保留了物理退化约束又获得毫秒级推理速度；右塔（AI Agent）拒绝盲目堆砌重型框架，直接从无状态 API、约束解码和 45 行 Tool-Calling 循环手写起，并在 Day 20 用 `read_daily_note` + `compute_hsi_metrics` 在双塔之间架起了第一座真正可运行的空中连廊。
- **量化对照（为什么 Week 3 的“去黑盒”思路远胜盲目调包）**：
  - **HSI-MSI 侧**：在 Day 17–18 的对比中，纯数据驱动 CNN 面对跨退化核失配时性能陡降，而把 $R^\top R + \mu I$ 闭式光谱步嵌入展开层后，单步即可严格保持光谱零空间无污染；
  - **AI Agent 侧**：在 Day 19–20 的实测中，朴素 `json.loads` 在 12 类故障集上的静默脏数据污染率高达 **50.0%**，加入 Pydantic 校验 + 错误回填闭环后降至 **0.0%**；把 6 个无依赖工具从串行改为全并行，输入 Token 开销直降 **71.4%**（`21,000 → 6,000`）。

```text
======================= 主线一（周一~周四）：HSI-MSI 深度融合 =======================
[Day 15] ResTFNet & SSR-Net：双流编码 + L1 保锐度 + 空间/光谱一阶梯度物理损失
   │  (痛点：纯黑盒 CNN 未显式利用退化算子 B, S, R，跨核泛化弱)
[Day 16] MHF-Net：低秩耦合 Z = CX + AM + PGD 逐层展开 + 伴随内积强断言 <Au,v>=<u,A^Tv>
   │  (痛点：一阶 PGD 步长受 2/L 限制，收敛慢、强约束区易震荡)
[Day 17] HQS & MoG-DCN：B×B 光谱闭式求逆 + 2D-FFT 空间闭式 + 跨阶段隐藏记忆流 H^(k)
   │  (落地：告别单图玩具脚本)
[Day 18] 多场景完整训练评测流水线 (train_eval_pipeline.py)：Dataset/AMP/Checkpoint + 四合一图

======================= 主线二（周五~周六）：AI Agent 底层底座 =======================
[Day 19] 无状态 API (O(n^2) 账本) + Prompt Caching + 温度熵 + Strict Schema + Pydantic 自修复
   │  (升级：把“结构化输出”升级为“可执行函数调用意图”)
[Day 20] ≤60 行纯 Python Tool-Calling 循环：ID 强配对 + 并行降本 + 异常回填自愈 + max_turns 熔断
   └──▶ 双线合体雏形：Agent 真实挂载 read_daily_note + compute_hsi_metrics 两个仓库工具
```

---

#### 2. Week 3 核心公式 / 协议速查 × 10 条双线避坑铁律

点击下方标签页，按 **HSI-MSI 核心公式与 5 铁律 / AI Agent 核心协议与 5 铁律 / 难点池登记建议** 三维闭卷核对：

<div class="il-tabs" data-title="Week 3 双线核心公式、十条避坑铁律（❌/✅）与难点池清单">
<section data-tab="HSI-MSI 公式与 5 条铁律">

**核心公式速查**：
1. **SSR-Net 空间/光谱物理梯度损失**：$\mathcal{L} = \|\hat{Z}-Z\|_1 + \alpha\|(\hat{Z}-Z)\mathbf{B}S\|_1 + \beta\|R(\hat{Z}-Z)\|_1$。
2. **MHF-Net 伴随算子强断言**：$\langle \mathcal{A}(u), v \rangle = \langle u, \mathcal{A}^\top(v) \rangle$（误差须 $< 10^{-5}$）。
3. **HQS 光谱闭式步**：$Z^{(k)} = (R^\top R + \mu^{(k)} I_B)^{-1}(R^\top X + \mu^{(k)} V^{(k)})$（$\mu^{(k)} > 0$ 保证秩亏 $R^\top R$ 可逆）。

**HSI-MSI 五条工程避坑铁律**：
1. **铁律 1 · L1 vs L2 边缘锐度**：❌ 盲目用 MSE (`L2`) 训练融合网络导致边缘发糊 → ✅ 优先用 `L1` 或 `Charbonnier` 损失，避免大误差平方主导梯度抹平高频纹理。
2. **铁律 2 · 伴随算子不能靠目测**：❌ 手写 `ConvTranspose2d` 当作模糊下采样的转置却从未验证伴随性 → ✅ 必须写单元测试验证随机向量内积 $\langle \mathcal{A}(u), v \rangle = \langle u, \mathcal{A}^\top(v) \rangle$。
3. **铁律 3 · HQS 惩罚项 $\mu^{(k)}$ 必须严格为正**：❌ 直接把可学习参数 $\mu$ 无约束初始化导致训练中变负或趋零、求逆爆炸 → ✅ 用 `F.softplus(raw_mu) + 1e-3` 锁死正定性与条件数上限。
4. **铁律 4 · 展开层数不是越多越好**：❌ 盲目堆叠 15+ 阶段导致显存爆炸与梯度消失 → ✅ 常规 $K \in [4, 8]$ 配合跨阶段记忆特征 $H^{(k)}$ 性价比最高。
5. **铁律 5 · 多场景防泄漏与 AMP 精度**：❌ 混合精度训练时把 `SAM` 的 `arccos` 放在 FP16 下算导致 `NaN` → ✅ 指标计算与光谱求逆强制在 `torch.float32` 下执行。

</section>
<section data-tab="AI Agent 协议与 5 条铁律">

**核心公式与协议速查**：
1. **无状态多轮 Token 账本**：$I_{\text{total}}(n) = n(P+u) + \frac{n(n-1)}{2}\Delta$（呈 $O(n^2)$ 增长）。
2. **温度采样概率比**：$p_1 / p_2 = \exp(\Delta z / T)$；约束解码在非法 token 上施加 $-\infty$ logit 掩码。
3. **并行 Tool Calling 累计输入**：$I_{\text{total}}(N, B) = \left(\frac{N}{B} + 1\right)\left(P + \frac{N\Delta_{\text{tool}}}{2}\right)$（全并行降至串行的 $\frac{2}{N+1}$）。

**AI Agent 五条工程避坑铁律**：
6. **铁律 6 · 静态前缀放最前保缓存**：❌ 在 System Prompt 第一行塞精确到秒的时间戳 → ✅ 动态时间/任务数据放 `user` 末尾，守住 Prompt Caching 命中率。
7. **铁律 7 · 语法合法 ≠ 事实正确**：❌ 以为 `strict: true` 就绝对安全、省掉应用层校验 → ✅ 必配 `finish_reason` 截断守卫 + Pydantic 物理范围校验 + `extra="forbid"` + 可空字段留白出口。
8. **铁律 8 · `tool_call_id` 强配对不变量**：❌ 漏追加 `assistant` 原消息或跳过报错工具的 `role: "tool"` 回执 → ✅ 先追加 `assistant_msg`，再为每个 `tc["id"]` 严格产出一份成功或错误 JSON 回执。
9. **铁律 9 · 安全边界永远在代码层**：❌ 仅靠 Prompt 叮嘱“别删文件、别越界读目录” → ✅ 白名单注册表 + 严格正则 + `Path.resolve()` 父目录归属断言。
10. **铁律 10 · 必设截断与熔断双保险**：❌ 把万字工具日志直塞上下文，或把 `tool_choice="required"` 写死在循环里 → ✅ 强制 `max_output_chars` 截断 + `max_turns` 熔断器，首轮后切回 `"auto"`。

</section>
<section data-tab="难点池梳理与更新建议">

核对 [REVIEW_POOL.md](../plan/REVIEW_POOL.md) 当前状态：原有示例项 `H-01`（SAM vs ERGAS）与 `A-01`（Workflow vs Agent 边界）仍待完成第 1 次回顾（`+7d`）。

**Week 3 建议新增登记至难点池的 4 条核心难点**：

| 建议编号 | 主题 / 机制 | 一句话核心避坑要点 | 来源笔记 |
| :--- | :--- | :--- | :--- |
| **H-02** | 伴随算子内积校验 | `Conv2d` 与 `ConvTranspose2d` 的 stride/padding/output_padding 极易不对称，必须用随机内积断言 $\langle \mathcal{A}(u),v\rangle=\langle u,\mathcal{A}^\top(v)\rangle$ 验收。 | [Day 16](./2026-12-13-mhfnet-deep-unfolding.md) |
| **H-03** | HQS 闭式步条件数控制 | $R^\top R$ 秩亏奇异，必须通过 `softplus` 保证 $\mu^{(k)}>0$；$\mu$ 过小虽降残差但会导致求逆梯度抖动。 | [Day 17](./2026-12-14-deep-unfolding-hqs-mogdcn.md) |
| **A-02** | Strict Schema 递归加固 | Pydantic 原始 `model_json_schema()` 不自动满足 OpenAI `strict: true`，须递归为每个 `object` 注入 `additionalProperties: false` 与全量 `required`。 | [Day 19](./2026-12-16-llm-api-structured-output.md) |
| **A-03** | Tool-Calling 异常自愈与熔断 | 工具报错不应 `raise` 打崩主循环，而应返回带修复线索的结构化 JSON 供模型自愈，并用 `max_turns` 兜底防死循环。 | [Day 20](./2026-12-17-minimal-tool-calling-loop.md) |

</section>
</div>

---

#### 3. 阶段跃迁推演：Week 3 收官 → Week 4 攻坚路线

<div class="il-stepper" data-title="Week 3 成果验收 → Week 4 双线三大目标推演">
<section data-step="1. 验收 Week 3 双线工程底座">

- **HSI-MSI 侧**：已跑通 [train_eval_pipeline.py](../hsi_msi_fusion/code/train_eval_pipeline.py) 多场景训练评测框架，彻底掌握从 CNN 到 PGD/HQS 深度展开的数学与代码映射。
- **AI Agent 侧**：已沉淀 [day19_structured_paper_extractor.py](../ai_agent/demos/day19_structured_paper_extractor.py) 与 [day20_minimal_tool_calling_loop.py](../ai_agent/demos/day20_minimal_tool_calling_loop.py) 两份零依赖核心底座脚本。

</section>
<section data-step="2. Week 4 目标一：吃透高光谱 Transformer 复杂度拐点">

- 拆解 `Fusformer` 与 `MST++`（光谱多头自注意力 S-MSA），用理论推导 + PyTorch 实测彻底算清空间注意力 $O((HW)^2 C)$ 显存爆炸 vs 光谱注意力 $O(B^2 HW)$ 线性空间复杂度的本质差异。

</section>
<section data-step="3. Week 4 目标二：打通跨模态交叉注意力与频域双域视角">

- 精读 `HSR-Net / Interactformer`（HR-MSI 作 Query 引导 LR-HSI）与 FFT/DWT 双域融合（振幅/相位解耦、高低频小波注入），并在 Day 25 完成 CNN vs Deep Unfolding vs Transformer 的同口径显存/延迟横评。

</section>
<section data-step="4. Week 4 目标三：升级 Agent 认知范式与 Reflection 闭环">

- 周五对比 `ReAct`、`Plan-and-Execute` 与 `CodeAct` 的适用边界；周六亲手给本仓库的笔记/卡片流水线加上 **Reflection（硬规则校验 + 软评审反思）** 自检节点，实现初稿到精修稿的自动化质量跃升。

</section>
</div>

---

#### 4. 双线预算协同直觉沙盒（展开层数 vs Agent 轮次）

双线工程都面临同一个核心权衡：**迭代深度越深，单次效果往往更好，但边际收益递减、成本（显存/Token）却超线性飙升**。拖动下方滑块对比「深度展开步数 $K$」与「Agent 最大轮次 $T_{\max}$」的性价比甜点区：

```il-sim
{
  "title": "Week 3 双线迭代深度性价比沙盒（展开步数 K vs Agent 轮次 T）",
  "subtitle": "固定展开单步基础显存 180MB、Agent 固定前缀 1500 tokens；拖动 K 与 T 观察精度/成功率收益与成本曲线",
  "params": [
    { "id": "K", "label": "深度展开阶段数 K", "min": 1, "max": 16, "step": 1, "value": 6 },
    { "id": "T", "label": "Agent 轮次上限 max_turns", "min": 1, "max": 12, "step": 1, "value": 5 }
  ],
  "metrics": [
    { "label": "展开相对理论收敛率 (%)", "expr": "100 * (1 - 0.55^K)", "precision": 1, "highlight": true },
    { "label": "展开激活显存估算 (MB)", "expr": "180 * K", "precision": 0 },
    { "label": "Agent 满载累计输入 (kTok)", "expr": "(T * 1500 + T * (T - 1) * 350) / 1000", "precision": 2 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "迭代深度 x (K 或 T)",
    "yLabel": "归一化指标 (%)",
    "xMin": 1,
    "xMax": 12,
    "steps": 11,
    "yMin": 0,
    "yMax": 105,
    "series": [
      { "label": "深度展开收益 1-0.55^x (%)", "expr": "100 * (1 - 0.55^x)", "color": "#4f46e5" },
      { "label": "Agent 成本占比 (相对 T=12)", "expr": "100 * (x * 1500 + x * (x - 1) * 350) / (12 * 1500 + 12 * 11 * 350)", "color": "#f59e0b" }
    ]
  },
  "insights": [
    { "when": "K <= 3", "text": "展开层数偏浅（K≤3）：物理残差尚未充分收缩，精度仍有明显上升空间，建议提升至 K=5~8。" },
    { "when": "T >= 9", "text": "Agent 轮次预算偏高（T≥9）：O(T^2) 历史重发成本急剧攀升，若任务经常跑超 8 轮，应改为并行工具调用或拆分确定性 Workflow。" },
    { "when": "K >= 10", "text": "展开层数进入边际递减区（K≥10）：理论收敛率已超 99.7%，继续加层主要消耗显存并增加梯度反向传播风险。" },
    { "when": "K >= 4", "text": "黄金甜点区（K∈[4,8], T∈[3,6]）：深度展开兼顾收敛与显存，Agent 循环兼顾自愈容错与成本可控。" }
  ]
}
```

---

### 1.2 代码实践 / 实验现象

**实验目的**：运行仓库磁盘资产盘点脚本（零手动估算），核验截至 Week 3 收官的真实笔记数、专题分布、卡片资产与实战代码沉淀，并明确待补图队列。

```python
from pathlib import Path
import re

daily_files = sorted(p for p in Path("daily").glob("*.md") if not p.name.endswith("_template.md"))
cards = sorted(Path("assets/cards").rglob("*.png"))
status_cnt, track_cnt = {}, {}

for f in daily_files:
    text = f.read_text(encoding="utf-8")
    if m := re.search(r"^status:\s*(\w+)", text, re.M):
        status_cnt[m.group(1)] = status_cnt.get(m.group(1), 0) + 1
    if m := re.search(r"^track:\s*([\w-]+)", text, re.M):
        track_cnt[m.group(1)] = track_cnt.get(m.group(1), 0) + 1

print("notes:", len(daily_files), "cards:", len(cards), "status:", status_cnt, "tracks:", track_cnt)
```

**实际运行结果**（本地环境：`Python 3.13.9`，统计截至写入本篇 Day 21 前的仓库真实状态）：

| 盘点维度 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| **累计学习笔记总数** | 20 篇（含今日共 **21 篇**） | 连续 3 周（Week 1–3）全勤无断更 |
| **按专题分布（写入前）** | `hsi-msi: 16` / `agent: 2` / `review: 2` | 写入本篇后 `review` 增至 3 篇，双线比例对齐 `4+2+1` 规划 |
| **状态与卡片资产** | `generated: 9`（54 张 PNG）/ `draft: 11` | `12-07` 起的新笔记均保留为 `draft`，待集中定稿后批量出图 |
| **Week 3 新增可运行代码** | **3 份核心工程脚本** | [train_eval_pipeline.py](../hsi_msi_fusion/code/train_eval_pipeline.py)、[day19_structured_paper_extractor.py](../ai_agent/demos/day19_structured_paper_extractor.py)、[day20_minimal_tool_calling_loop.py](../ai_agent/demos/day20_minimal_tool_calling_loop.py) |

- **实验边界**：脚本仅做只读磁盘统计，不改动 `REVIEW_POOL.md` 的复习次数与下次复习日期，确保复习状态由本人闭卷确认后更新。

---

#### 5. Week 3 双线综合自测与费曼闭卷检验

```il-quiz
{
  "title": "Week 3 双线通关综合自测（点击作答）",
  "items": [
    {
      "q": "【HSI-MSI 深度展开】在 MoG-DCN / HQS 光谱闭式步 (R^T R + μI)^(-1) 中，为什么必须用 softplus 强制 μ > 0？",
      "options": [
        "因为 R 的形状是 b×B (b ≪ B)，R^T R 必然秩亏奇异，必须加正定项 μI 才能稳定求逆且控制条件数",
        "因为 PyTorch 不支持对负数做矩阵乘法",
        "为了让网络参数量翻倍"
      ],
      "answer": 0,
      "explain": "R^T R 的秩至多为多光谱波段数 b，在 B×B 空间中必然存在 B-b 维零空间（奇异不可逆），必须加 μI (μ>0) 保证严格正定。"
    },
    {
      "q": "【AI Agent 协议】以下哪种做法会同时破坏 Prompt Caching 命中率并引发隐蔽的 API 400 协议错误？",
      "options": [
        "把静态规则放 System Prompt 开头，按 tool_call_id 逐条回填结果",
        "在 System Prompt 第一行写入精确到秒的动态时间，且并行工具报错时跳过不写该条 role: tool 回执",
        "把 temperature 设为 0.1 并开启 Pydantic extra='forbid'"
      ],
      "answer": 1,
      "explain": "首行动态时间戳每轮改变前缀字节会 100% 击穿缓存；跳过报错工具的 role: tool 回执会破坏 tool_call_id 一一配对不变量，直接触发 400 错误。"
    },
    {
      "q": "【双线工程选型】以下哪项任务最应该写成确定性 Workflow 脚本，而不是交给自主规划的 Tool-Calling Agent？",
      "options": [
        "每天固定把定稿笔记按模板渲染为 6 张 1080×1440 PNG 并跑 check_repo.mjs 校验",
        "根据用户开放式提问，自主决定检索哪几天的笔记、重算哪几组光谱指标并汇总对比",
        "排查一个未知报错原因的陌生开源仓库"
      ],
      "answer": 0,
      "explain": "步骤完全确定、追求 100% 稳定与零多余 Token 消耗的固定流水线应优先用确定性 Workflow；路径动态变化、需要自主决策时才上 Agent。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **HSI-MSI 演进脉络**：不看笔记，用 3 句话讲清从 `SSR-Net`（纯 CNN）→ `MHF-Net`（PGD 展开）→ `MoG-DCN`（HQS 闭式展开）每一步到底解决了上一代的什么具体痛点？
2. **Agent 底层解剖**：如果让你脱离任何框架，给一位同学在白板上画出 Day 19 + Day 20 合起来的完整架构图，哪 4 道防线能把“玩具脚本”变成“可上线的科研助手”？
3. **双线融合展望**：Week 4 我们将进入 Transformer 架构与 ReAct/Reflection 范式，思考一个具体场景——如何用 `Reflection` 反思闭环来自动质检你的高光谱实验消融表或 3:4 知识卡片？

<details class="il-fold">
<summary>点击核对：3 道 Week 3 双线费曼自测题核心参考要点</summary>

1. **第 1 题要点**：① `SSR-Net` 用双流与物理梯度损失提升了纯 CNN 的边缘与光谱保真，但依然是黑盒拟合、退化核一换就掉点；② `MHF-Net` 把物理退化算子显式展开成 PGD 梯度步 + 神经近端步，首次打通物理可解释与端到端学习，但一阶梯度步受 $2/L$ 步长限制收敛较慢；③ `MoG-DCN / HQS` 把数据保真步升级为精确闭式求逆并引入跨阶段记忆流 $H^{(k)}$，大幅加速收敛且保证零空间无污染。
2. **第 2 题要点**：四道核心防线：① **输入与缓存防线**（静态前缀在前 + Strict JSON Schema 约束解码）；② **输出契约防线**（`finish_reason` 截断守卫 + Pydantic 物理校验 + `extra="forbid"`）；③ **执行安全防线**（工具白名单 + 路径穿越沙箱 + 输出截断）；④ **循环韧性防线**（`tool_call_id` 强配对 + 异常结构化回填自愈 + `max_turns` 熔断器）。
3. **第 3 题要点**：设计“双层 Reflection”——第一层**确定性硬规则**（检查表格行数、单位是否为 `dB / deg`、PNG 是否 `< 500 KB`、LaTeX 括号是否闭合），不通过直接把精确报错路径打回重写；第二层**LLM 软评审**（按信息密度、是否出现空话套话打分），并设 `max_revisions=2` 防无限重写。

</details>

## 2. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览
<!-- 生成图片后保存至 assets/cards/2026-12/2026-12-18_XX_功能.png，并用相对路径回写到此处，确保 GitHub 与 github.io 均可访问 -->
<!-- 示例：![01 封面](../assets/cards/2026-12/2026-12-18_01_cover.png) -->

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

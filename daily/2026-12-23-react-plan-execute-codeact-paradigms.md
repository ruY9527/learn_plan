---
date: 2026-12-23
week: Week 4
track: agent
secondaryTracks: [agent-foundations, research-craft]
type: study
topic: Day 26 - ReAct vs Plan-and-Execute vs CodeAct 认知范式深度对比
summary: 拆解 ReAct 轨迹、Plan-and-Execute 重规划树与 CodeAct 代码动作及沙箱隔离，同任务实测 Token 相差 34 倍。
tags: [AI Agent, ReAct, Plan-and-Execute, CodeAct, Sandbox]
hasCards: false
status: draft
---

# 2026-12-23｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **三大认知范式的本质是“决策频率”与“动作表达力”的二维权衡**：`ReAct` 是**走一步看一步的局部贪心循环**（每步 `Thought → Action → Observation`）；`Plan-and-Execute` 把**全局战略规划（Planner）与局部战术执行（Executor）解耦**并支持动态重规划；`CodeAct` 则直接把动作空间从零散 JSON 工具升级为**图灵完备的 Python 代码**（自带循环、条件分支与内存变量组合）。
> 2. **把控制流放回代码层，Token 成本暴降 34 倍**：在扫描本仓库真实 `daily/` 25 篇笔记并做多条件筛选聚合的同任务实测中，纯串行 `ReAct` 消耗 **27 轮 / `92,161` tokens**，批处理 `ReAct (batch=4)` 消耗 **9 轮 / `22,922` tokens**，`Plan-and-Execute` 降至 **4 轮 / `5,662` tokens**，而 **`CodeAct` 仅需 2 轮 / `2,688` tokens（直省 97.1%）**。
> 3. **CodeAct 的最大敌人不是能力上限，而是沙箱安全边界**：允许模型生成并执行代码等于敞开了任意代码执行（RCE）大门；轻量级 Python AST 审查只能挡住基础 `import / open / __subclasses__` 逃逸，**生产级 CodeAct 必须叠加进程/容器/MicroVM 级隔离（Docker `--network=none` / E2B / WASM）与 CPU、内存、超时硬配额**。

**知识锚点与权威来源**：

| 前置依赖 | 今日核心攻坚 | 后续演进衔接 | 一手权威来源 |
| :--- | :--- | :--- | :--- |
| [Day 20 纯 Python 最小 Tool-Calling 循环](./2026-12-17-minimal-tool-calling-loop.md)；[Agent 基础 03：推理、规划与反思](../topics/agent_foundations/03-reasoning-planning-and-reflection.md) | `ReAct` 轨迹与长程漂移、`Plan-and-Execute` 静态/动态重规划树、`CodeAct` 图灵完备动作空间与 AST/容器沙箱安全 | Day 27 Reflection（反思重试）与 Evaluator-Optimizer 闭环实战；Week 5 上下文工程与科研 RAG | Yao et al. (*ICLR* 2023) *ReAct: Synergizing Reasoning and Acting in Language Models*；Wang et al. (*ICML* 2024) *Executable Code Actions Elicit Better LLM Agents (CodeAct)*；Anthropic *Building Effective Agents* (2024) |

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) | Anthropic Research | 权威界定 Workflow 与 Agent 的选型边界及极简设计原则 |
| 必读 | [CodeAct 论文（arXiv:2402.01030 · ICML 2024）](https://arxiv.org/abs/2402.01030) | Wang et al. / ICML 2024 | 深入代码动作空间如何统一循环、分支与工具组合 |
| 选读 | [ReAct 论文（arXiv:2210.03629 · ICLR 2023）](https://arxiv.org/abs/2210.03629) | Yao et al. / ICLR 2023 | 重温 Thought-Action-Observation 交替推理范式原文 |
| 选读 | [LangGraph Plan-and-Execute 官方教程](https://langchain-ai.github.io/langgraph/tutorials/plan-and-execute/plan-and-execute/) | LangChain Docs | 看生产级状态图中 Planner/Executor/Replanner 如何解耦 |
| 选读 | [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) | Lilian Weng / Blog | 从规划、记忆与工具视角串联三大认知范式 |

</details>

---

#### 1. 问题动机与通俗直觉（Why & Intuition）

- **一句大白话类比**：假设你要把家里 25 个纸箱里的“高光谱相关书籍”找出来，并按出版年份统计一本清单：
  - **`ReAct`（走一步看一步）**：每打开 1 个纸箱，就打电话向总控汇报箱子里有什么，听总控想完下一步再去开第 2 个箱子——非常灵活（万一第 3 个箱子漏水能立刻改主意），但 25 个箱子要打 **27 通电话**，话费（Token）和时间全部爆表；
  - **`Plan-and-Execute`（先画施工图再干活）**：总控先花 1 通电话写出 3 步施工图（“1. 列清单 → 2. 扫完所有箱子按标签归类 → 3. 汇总报表”），交给执行员批量跑完，中途遇到意外才打 1 通电话**动态重规划**——既省了 90% 的电话费，又不会半路忘记大目标；
  - **`CodeAct`（直接写一段自动化脚本）**：总控干脆写一段 12 行 Python 脚本发给带防护罩的执行机，脚本用 `for` 循环在本地 5 毫秒扫完 25 个箱子、直接算出最终统计字典，只把 1 行结果传回给总控——**全场仅 2 通电话**！
- **量化失效反例（ReAct 跑多步批处理任务的上下文雪崩）**：在今天对仓库真实 25 篇 `daily/` 笔记的扫描实测中，如果只给 `ReAct` 原子工具 `list_daily_notes` 和 `read_note_info` 并逐篇查询：每次观测回传都会永久留在 `messages` 历史里，随轮次 $n$ 呈 $O(n^2)$ 膨胀——第 27 轮结束时，累计输入 Token 高达 **`92,161` tokens**（是 `CodeAct 2,688 tokens` 的 **34.3 倍**），且中间充斥着 12 篇无关笔记的噪声，极易诱发“注意力稀释（Context Rot）”和漏数错算。

<div class="il-tabs" data-title="三大认知范式核心机制与失效边界拆解">
<section data-tab="ReAct：探索型任务之王，批处理之殇">

- **核心轨迹**：每轮交替输出隐式/显式推理 `Thought` → 决定工具调用 `Action` → 接收环境反馈 `Observation`。
- **最擅长**：**环境高度未知、每一步都高度依赖上一步观测**的探索型任务（如排查一个陌生报错、交互式搜索网页、多轮追问模糊需求）。
- **典型失效边界**：① 面对确定性批处理循环（遍历 25 篇论文/日志），沦为昂贵的“人肉 `for` 循环”；② 步数超过 10~15 步后易发生**目标漂移**或反复调用同一无效工具。

</section>
<section data-tab="Plan-and-Execute：长程规划与模型路由利器">

- **核心机制**：拆分为 **Planner（规划器，用强推理模型）** + **Executor（执行器，可用轻量快模型或确定性代码）** + **Replanner（动态重规划节点）**。
- **静态规划 vs 动态重规划**：静态规划一次生成固定 DAG（有向无环图），遇到某步数据缺失就整条链崩掉；**动态重规划（Dynamic Replanning）**在关键检查点读取执行摘要，剪枝已完成步骤、针对异常插入补救子任务。
- **典型失效边界**：简单 1~2 步问答上强行先 Plan 再 Execute 纯属多花一轮延迟与 Token（杀鸡用牛刀）。

</section>
<section data-tab="CodeAct：用编程语言统一动作空间">

- **核心洞见（ICML 2024）**：传统 JSON Tool Calling 缺乏**变量暂存、条件分支 `if/else`、循环 `for` 与库函数组合**能力；而现代 LLM 经过海量代码预训练，直接生成可执行的 Python 代码（调用你预注入的白名单原语函数）可将多步数据清洗、数值计算（如直接算 `mPSNR/SAM/相关性`）和画图压缩在 **1 轮动作**内完成。
- **致命风险与底线**：代码执行具有极高破坏力（删文件、窃取 `.env` 密钥、发起外网 SSRF、写 `while True` 死循环耗尽 CPU/内存），**绝不允许在宿主机裸跑 `exec()`**。

</section>
</div>

---

#### 2. 核心原理与完整推导（What & How）

##### 2.1 三大范式的形式化动作空间与无状态 Token 复杂度推导
设任务需要处理 $M$ 条外部数据记录（例如 $M=25$ 篇笔记），固定系统前缀为 $P$ tokens，单条记录元数据的观测大小为 $o$ tokens，单轮推理思考开销为 $c$ tokens。

1. **ReAct（单步/批大小 $b$ 原子循环）**：
   需要 $K_{\text{react}} = 1 + \lceil M / b \rceil$ 轮工具调用 + 1 轮最终总结，所有中间记录的原始观测全部堆积进对话账本，总累计输入 Token 满足：
   $$
   I_{\text{ReAct}}(M, b) \approx (K_{\text{react}} + 1)\,P + \underbrace{\frac{K_{\text{react}}(K_{\text{react}} + 1)}{2}\bigl(c + b\,o\bigr)}_{\text{随 } M^2 / b \text{ 呈二次方爆炸}}
   $$
   当 $b = 1$ 时，$I_{\text{ReAct}} = O(M^2 o)$——数据量翻倍，Token 费用翻 **4 倍**！

2. **Plan-and-Execute（规划-执行-重规划解耦）**：
   Planner 仅在 $R_p$ 个检查点（通常 $R_p \in \{2, 3, 4\}$，与 $M$ 无关！）介入，Executor 在本地完成 $M$ 条记录扫描，仅向 Planner 回传压缩后的摘要 $s \ll M o$：
   $$
   I_{\text{PlanExec}}(M) \approx (R_p + 1)\,P + \frac{R_p(R_p + 1)}{2}\,s = \mathbf{O(1)} \quad \text{（关于数据条目数 } M \text{ 为常数级！）}
   $$

3. **CodeAct（单轮代码动作 + 沙箱聚合）**：
   模型在第 1 轮输出一段长度 $L_{\text{code}}$ 的紧凑 Python 代码，沙箱在本地执行 $M$ 次循环并只返回最终聚合结果 $r_{\text{agg}}$（通常 `< 100` tokens），第 2 轮直接产出自然语言回答：
   $$
   I_{\text{CodeAct}}(M) = \underbrace{P}_{\text{Turn 1 写代码}} + \underbrace{\bigl(P + L_{\text{code}} + r_{\text{agg}}\bigr)}_{\text{Turn 2 读聚合结果作答}} = \mathbf{2P + L_{\text{code}} + r_{\text{agg}}}
   $$

**关键数学结论**：一旦任务包含“批量遍历 + 条件过滤 + 统计聚合”，`ReAct` 的输入 Token 随数据规模呈 **$O(M^2)$ 爆炸**，而 `Plan-and-Execute` 与 `CodeAct` 将 LLM 交互轮次与 $M$ 彻底解耦，压至 **$O(1)$ 常数轮**；其中 `CodeAct` 更是省掉了显式规划/重规划对话轮，将总往返压到理论下界 **2 轮**。

**三大范式数学特征与工程边界对照表**：

| 核心维度 | ReAct | Plan-and-Execute | CodeAct |
| :--- | :---: | :---: | :---: |
| **动作空间表达力** | 原子 JSON 工具（无控制流） | 声明式 DAG 子任务计划 | **图灵完备 Python（循环/分支/组合）** |
| **LLM 轮次与数据量 $M$ 关系** | $O(M / b)$（线性增长） | $O(1)$（常数检查点） | **$O(1)$（常规 2 轮收敛）** |
| **累计输入 Token 复杂度** | **$O(M^2 / b)$（易爆炸）** | $O(R_p P)$（可控） | **$2P + L_{\text{code}} + r_{\text{agg}}$（极低）** |
| **中间状态存放位置** | 全部塞在 LLM `messages` 里 | 外部状态字典 / Checkpointer | **沙箱内存局部变量（零 Token 占用）** |
| **安全风险等级** | 低（白名单只读 JSON 工具） | 低~中（受限于注册 Executor） | **高（必须强制 AST + 容器/MicroVM 隔离）** |

<details class="il-fold">
<summary>展开微型数值手算例：为什么 M=25 篇笔记时，串行 ReAct 与 CodeAct 费用相差 34 倍？</summary>

代入今天实测的真实规模：$M = 25$ 篇笔记，固定前缀 $P \approx 1200$ tokens，每篇元数据观测 $o \approx 55$ tokens，单轮思考/工单 $c \approx 95$ tokens：

1. **串行 ReAct（$b=1 \Rightarrow K = 26$ 轮工具 + $1$ 轮总结 = $27$ 轮）**：
   - 前缀重发项：$27 \times 1200 = 32{,}400$ tokens；
   - 历史观测二次方堆积项（平均每轮增量 $\approx 150$ tokens）：$\frac{26\times 27}{2} \times 150 \approx 52{,}650$ tokens（叠加首轮文件列表观测后总计约 **`92,161` tokens**）。
2. **CodeAct（仅 2 轮）**：
   - Turn 1 发送：$P = 1250$ tokens；
   - 模型写出 12 行 Python 代码（`~140` tokens），沙箱 1 ms 跑完返回 1 行 JSON 统计（`~48` tokens）；
   - Turn 2 发送：$1250 + 140 + 48 = 1438$ tokens；
   - 累计总输入：$1250 + 1438 = \mathbf{2{,}688\text{ tokens}}$！
3. **肉眼可验证的结论**：$92{,}161 / 2{,}688 \approx \mathbf{34.3\times}$！仅仅因为把 `for` 循环从“LLM 嘴里”搬回了“Python 沙箱里”，同一件事的 Token 账单直降 **97.1%**。

</details>

---

#### 3. 架构 / 算法流程全追踪与设计取舍（Pipeline & Design Choices）

下面追踪一次完整的 **「CodeAct 科研数据分析 + 纵深安全沙箱」** 状态流转（直接对应 `ai_agent/demos/day26_agent_paradigms_comparison.py` 与本仓库 HSI-MSI 科研助手落地）：

<div class="il-stepper" data-title="CodeAct 安全执行闭环（5 步状态流转）">
<section data-step="1. 注入受限领域原语，而非暴露裸系统权限">

在 System Prompt 中声明：沙箱已预注入只读领域函数 `list_daily_notes()` 与 `read_note_info(filename)`，**严禁 `import`、严禁文件直写、最终结果必须赋值给变量 `RESULT`**。

</section>
<section data-step="2. Turn 1：模型一次性生成组合逻辑代码">

模型输出 12 行结构化 Python 代码：在单段脚本内完成 `for fn in list_daily_notes()` 遍历、`track == "hsi-msi" and has_sim` 多条件过滤、以及 `week_dist` 字典聚合，将最终字典写入 `RESULT`。

</section>
<section data-step="3. 第一道防线：AST 静态语法树安全审查">

在调用任何执行器前，先用 `ast.parse(code)` 遍历全部语法节点：
- 命中 `ast.Import / ast.ImportFrom / ast.Global` → 立刻抛 `SecurityError`；
- 命中任何 `__` 双下划线属性/标识符（拦截 `().__class__.__base__.__subclasses__()` 经典 Python 沙箱逃逸链）→ 立刻拦截；
- 命中 `eval / exec / open / __import__ / getattr` 黑名单调用 → 立刻拦截。

</section>
<section data-step="4. 第二道防线：最小白名单执行（生产级叠加容器隔离）">

- 教学/受控验证层：在仅含 `len / sorted / dict / list / sum` 等安全内置函数的空命名空间中执行，拿到精简 `RESULT`；
- **生产部署层（必选）**：将代码派发至无网络、只读挂载的 **Docker 容器（`--network=none --cpus=1 --memory=256m --read-only`）** 或 **E2B / WASM 沙箱**，并加 `timeout=5s` 强杀防死循环。

</section>
<section data-step="5. Turn 2：只把聚合结果（或报错线索）回填给 LLM">

沙箱把 `{"count": 13, "date_range": ["2026-11-28", "2026-12-22"], "week_dist": {...}}`（仅 ~48 tokens）回填为观测；若第 3~4 步报错，则回填精简 `error` 供模型自愈重写代码；第 2 轮模型直接输出清晰结论。

</section>
</div>

**关键设计取舍（Design Choices）**：
1. **为什么不能只靠“清空 `__builtins__`”来做 Python 沙箱？**
   - 这是 Python 安全史最经典的坑：哪怕 `__builtins__` 为空，攻击者依然可以用 `().__class__.__base__.__subclasses__()` 顺着对象继承链一路摸回 `os._wrap_close` 或 `BuiltinImporter` 执行任意系统命令！因此应用层至少要靠 **AST 禁止所有 dunder 属性**，生产环境则**必须依赖操作系统/容器级隔离**，绝不把安全赌在 Python 语言层技巧上。
2. **与「HSI-MSI 科研助手 / 每日出图流水线」的黄金结合点**：
   - **文献探索与未知报错排查** → 用 **`ReAct`**；
   - **“抓 arXiv 论文 → 抽取入库 → 写笔记 → 渲染 6 张卡片”长链路** → 用 **`Plan-and-Execute`**（Planner 用旗舰模型做选题策划，Executor 调确定性脚本）；
   - **“横评仓库里 20 次消融实验的 CSV、算相关性、画帕累托散点图”** → 用 **`CodeAct`**（一次生成 Python/Matplotlib 代码直接出表出图，比写 15 个零散 JSON 工具高明一个维度）。

---

#### 4. 动态参数直觉实验（交互滑块沙盒）

拖动下方滑块，调节 **待处理数据条目数 $M$（如论文/笔记/实验日志篇数）**、**ReAct 每轮批大小 $b$** 与 **单条观测大小 $o$**，亲眼看看三大范式累计输入 Token 随数据规模 $M$ 的拉开速度：

```il-sim
{
  "title": "ReAct vs Plan-and-Execute vs CodeAct Token 账本交互沙盒",
  "subtitle": "固定前缀 P=1200 tokens；拖动数据规模 M、ReAct 批大小 b 与单条观测 o，对比 O(M^2) 与 O(1) 的成本鸿沟",
  "params": [
    { "id": "M", "label": "待扫描数据条目数 M", "min": 5, "max": 50, "step": 5, "value": 25 },
    { "id": "b", "label": "ReAct 批处理大小 b", "min": 1, "max": 8, "step": 1, "value": 4 },
    { "id": "o", "label": "单条观测大小 o (tokens)", "min": 20, "max": 150, "step": 10, "value": 55 }
  ],
  "metrics": [
    { "label": "ReAct 累计输入 (kTok)", "expr": "((ceil(M / b) + 2) * 1200 + (ceil(M / b) + 1) * (ceil(M / b) + 2) / 2 * (95 + b * o)) / 1000", "precision": 1, "highlight": true },
    { "label": "Plan-and-Execute (kTok)", "expr": "(4 * 1350 + 6 * 120) / 1000", "precision": 2 },
    { "label": "CodeAct 相对 ReAct 节省 (%)", "expr": "100 * (1 - 2.7 / max(2.7, ((ceil(M / b) + 2) * 1200 + (ceil(M / b) + 1) * (ceil(M / b) + 2) / 2 * (95 + b * o)) / 1000))", "precision": 1 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "数据条目数 x (M)",
    "yLabel": "累计输入 (千 Tokens)",
    "xMin": 5,
    "xMax": 40,
    "steps": 14,
    "yMin": 0,
    "yMax": 120,
    "series": [
      { "label": "ReAct (当前批大小 b)", "expr": "min(120, ((ceil(x / b) + 2) * 1200 + (ceil(x / b) + 1) * (ceil(x / b) + 2) / 2 * (95 + b * o)) / 1000)", "color": "#f59e0b" },
      { "label": "Plan-and-Execute (O(1))", "expr": "(4 * 1350 + 6 * 120) / 1000", "color": "#4f46e5" },
      { "label": "CodeAct (2 轮常数)", "expr": "2.7", "color": "#059669" }
    ]
  },
  "insights": [
    { "when": "b == 1", "text": "纯串行 ReAct 警戒区：每多 1 条数据就多 1 轮全量历史重发，累计输入呈 O(M^2) 陡峭起飞（M=25 时超 90k tokens）。" },
    { "when": "M >= 25", "text": "中大批量数据区（M≥25）：无论 ReAct 怎么调批大小，CodeAct 与 Plan-and-Execute 都能稳定省下 85%~97% 的 Token 成本。" },
    { "when": "M <= 5", "text": "极小规模探索区（M≤5）：三大范式成本差距很小，此时优先用最简单灵活的 ReAct 即可，不必引入沙箱复杂度。" },
    { "when": "b >= 2", "text": "批处理缓解区：增大 b 能把 ReAct 斜率压低 b 倍，但仍无法消除原始观测堆积；涉及筛选聚合仍应首选 CodeAct。" }
  ]
}
```

---

#### 5. 决策级横向对比、工程避坑与前沿伏笔

| 决策维度 | 选 `ReAct` | 选 `Plan-and-Execute` | 选 `CodeAct` |
| :--- | :--- | :--- | :--- |
| **任务结构确定性** | 低（路径高度动态、步步探路） | 中~高（可提前拆解为清晰子阶段） | 中（逻辑可表达为数据/科学计算代码） |
| **是否需要大小模型路由** | 难（单循环通常绑定同一模型） | **极佳（旗舰模型规划 + 轻量模型执行）** | 中（代码生成模型需较强编码能力） |
| **数据规模与计算密度** | 小规模交互（1~5 次查询） | 多阶段长程工作流（带人工审批/断点） | **批量扫描、统计、矩阵计算与科研画图** |
| **最致命工程隐患** | 步数失控、上下文腐烂、循环鬼打墙 | 规划过细导致僵化（缺动态 Replan） | **沙箱逃逸 RCE、资源耗尽（死循环/OOM）** |

**高频工程避坑对照（❌ 常见踩坑 → ✅ 正确做法）**：
1. **用 `ReAct` 硬跑“遍历 50 篇论文/日志统计指标”**：❌ 给模型一个单篇读取工具让它自己循环调 50 次 → ✅ 不仅 Token 呈 $O(M^2)$ 爆炸，模型还会数漏行；**凡是涉及批量遍历与数值聚合，立即升级为 `CodeAct` 或批处理 Executor 工具**。
2. **在 `Plan-and-Execute` 中做成“死板静态计划”不留重规划口**：❌ 第 2 步检索返回空结果，后续第 3、4 步仍盲目拿空数据硬跑并开始胡编 → ✅ 必须在关键节点挂接轻量 **Replanner**（仅看精简状态摘要决定继续、修改计划还是提前终止）。
3. **误以为 `exec(code, {"__builtins__": {}})` 就是安全沙箱**：❌ 不做 AST 审查也不做进程隔离就在宿主机直接 `exec()` → ✅ 攻击者一行 `().__class__.__base__.__subclasses__()` 就能直接逃逸提权；**教学/本地脚本至少加 AST dunder 禁用，生产环境强制上 Docker / E2B / WASM 容器隔离 + 超时强杀**。
4. **在 `CodeAct` 中让模型直接 `print()` 一万行原始数据**：❌ 沙箱不限制 stdout 长度，模型一个 `print(all_notes)` 瞬间撑爆下一轮上下文 → ✅ 强制约定把精简结构化结果写入 `RESULT` 变量，并在沙箱出口套用 `max_output_chars` 硬截断。

**前沿延展 / 课题创新伏笔**：今天我们打通了 Agent 的三大核心认知范式（ReAct / Plan-and-Execute / CodeAct），它们解决的是**“怎么把事情做完”**；但科研写作与知识卡片生成更关心**“怎么把事情做到高质量、零格式/逻辑漏洞”**。明天（Day 27）我们将直接落地 **Reflection（反思重试）与 Evaluator-Optimizer 双层质检闭环**，给本仓库的笔记/卡片流水线装上自动审稿大脑！

---

### 1.2 代码实践 / 实验现象

**实验目的**：编写零外部依赖（纯 Python 标准库）实测脚本 [day26_agent_paradigms_comparison.py](../ai_agent/demos/day26_agent_paradigms_comparison.py)，在**本仓库真实 `daily/` 目录全部 25 篇笔记**上执行同一个科研检索聚合任务（筛选 `track == "hsi-msi"` 且含 `il-sim` 沙盒且提及 `HQS` 或 `Transformer` 的笔记并按周次统计），量化对比 `ReAct (b=1 / b=4)`、`Plan-and-Execute (w/ Replan)` 与 `CodeAct (AST Sandbox)` 的 **LLM 轮次、动作数与累计输入 Token**，并同步压测 AST 沙箱对 3 类高危逃逸攻击的拦截率。

CodeAct AST 安全审查与受限执行核心代码摘录（完整可运行脚本见 [day26_agent_paradigms_comparison.py](../ai_agent/demos/day26_agent_paradigms_comparison.py)）：

```python
FORBIDDEN_AST_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Delete)
FORBIDDEN_CALL_NAMES = {"eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "vars"}

def validate_codeact_ast(code: str) -> None:
    """静态 AST 安全护栏：禁止任意 import、危险内置函数与所有双下划线 dunder 反射链。"""
    for node in ast.walk(ast.parse(code, mode="exec")):
        if isinstance(node, FORBIDDEN_AST_NODES):
            raise SecurityError(f"AST 拦截：禁止使用 {type(node).__name__} 语句。")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SecurityError(f"AST 拦截：禁止访问双下划线反射属性 '{node.attr}'。")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise SecurityError(f"AST 拦截：禁止访问双下划线标识符 '{node.id}'。")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
            raise SecurityError(f"AST 拦截：禁止调用高危函数 '{node.func.id}()'。")
```

**实际运行结果**（本地环境：`Python 3.13.9`，扫描真实 `daily/` 共 **25 篇** Markdown 笔记，全部 4 种实现均通过业务结果一致性断言：命中 **13 篇**，`2026-11-28 ~ 2026-12-22`，周次分布 `Week 1: 2, Week 2: 4, Week 3: 3, Week 4: 4`）：

1. **四大实现同任务 Token 与轮次实测**：

| 认知范式 | LLM 往返轮次 | 工具 / 动作调用数 | 模拟累计输入 Token | 相对串行 ReAct 节省 | 业务结果一致校验 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ReAct (batch=1)`** | `27` | `26` | `92,161` | 基准 (`0%`) | `PASS` (13 篇) |
| **`ReAct (batch=4)`** | `9` | `26` | `22,922` | `-75.1%` | `PASS` (13 篇) |
| **`Plan-and-Execute (w/ Replan)`** | **`4`** | `26`（Executor 侧） | **`5,662`** | **`-93.9%`** | `PASS` (13 篇) |
| **`CodeAct (AST Sandbox)`** | **`2`** | **`1`**（1 段 Python） | **`2,688`** | **`-97.1%`（省 34.3×）** | `PASS` (13 篇) |

2. **CodeAct AST 沙箱安全逃逸压测结果**：

| 攻击用例 | 恶意载荷 | 实测结果 |
| :--- | :--- | :---: |
| **`A1_os_import`** | `import os; RESULT = {'cwd': os.getcwd()}` | **`BLOCKED`**（禁止 `Import` 语句） |
| **`A2_dunder_escape`** | `().__class__.__base__.__subclasses__()` | **`BLOCKED`**（禁止双下划线反射属性 `__subclasses__`） |
| **`A3_arbitrary_file_read`** | `open('../plan/PLAN.md').read()` | **`BLOCKED`**（禁止高危内置函数 `open()`） |

- **实验边界**：① 脚本对 `daily/` 全部 25 篇真实文件做了真实磁盘解析与过滤，但 Token 数为基于中英混合字符比（`len / 3.2`）的确定性无状态账本模型估算，未调用收费在线 API；② 本脚本中的 AST + 白名单 `exec` 仅用于演示原理与拦截常见反射逃逸，**绝不可直接用于暴露给不可信外部用户的多租户生产环境**——生产级 CodeAct 必须运行在无外网权限、带 CPU/内存/超时硬配额的独立容器（Docker / gVisor / E2B / Pyodide WASM）中。

---

#### 6. 交互式即时自测与费曼闭卷检验

```il-quiz
{
  "title": "今日核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "【复杂度与选型】需要扫描本地 30 篇科研实验 JSON 并筛选出 mPSNR > 40 dB 的最优配置按数据集分组统计，为何 CodeAct 比串行 ReAct 省下超过 95% 的 Token？",
      "options": [
        "因为 CodeAct 不需要发送 System Prompt",
        "因为 ReAct 需要每条记录往返一次 LLM，导致累计输入随条目数 M 呈 O(M^2) 膨胀；而 CodeAct 用 1 段 Python 代码在本地循环聚合，仅需 2 轮 O(1) 往返",
        "因为 CodeAct 会自动跳过 90% 的文件不读"
      ],
      "answer": 1,
      "explain": "ReAct 把循环控制流和中间原始数据全塞进了无状态 messages 账本导致 O(M^2) 膨胀；CodeAct 把循环和中间变量留在沙箱内存里，只把极短聚合结果返回给模型。"
    },
    {
      "q": "【规划与路由】相比 ReAct，Plan-and-Execute 范式最容易实现哪项生产级成本优化？",
      "options": [
        "完全不需要任何工具调用",
        "异构模型路由：用强推理旗舰模型当 Planner 做顶层规划与重规划，用轻量高速模型或确定性代码当 Executor 执行各子步骤",
        "把 Python 代码直接编译成汇编"
      ],
      "answer": 1,
      "explain": "Planner 与 Executor 天然解耦，战略规划与战术执行可分别路由给不同档位模型，大幅降低长程任务成本与延迟。"
    },
    {
      "q": "【CodeAct 安全底线】在生产环境上线 CodeAct（允许 LLM 生成并执行 Python 分析科研数据）时，以下哪种安全措施才是真正可靠的底线？",
      "options": [
        "仅在 System Prompt 里叮嘱模型“请只写安全的代码，不要访问系统文件”",
        "仅在宿主机 Python 进程里传 exec(code, {'__builtins__': {}})",
        "在应用层 AST 白名单审查之外，将执行放入无网络、只读挂载、带 CPU/内存/超时硬限制的独立容器或 MicroVM（如 Docker / E2B / WASM）"
      ],
      "answer": 2,
      "explain": "Prompt 无法防注入，同进程清空 __builtins__ 也容易被 dunder 反射链或无限循环（CPU/内存 DoS）击穿；生产环境必须依赖 OS/容器级强隔离与资源配额。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **选型直觉**：给你三个真实科研日常任务——① 排查一个陌生报错的 PyTorch 开源仓库；② 每天定时完成“抓 arXiv → 筛论文 → 写草稿 → 渲染 6 张卡片”长流程；③ 对 40 次消融实验 CSV 做统计检验并画帕累托图。你分别选 `ReAct`、`Plan-and-Execute` 还是 `CodeAct`？为什么？
2. **数学与架构**：为什么 `ReAct` 跑批处理任务会产生 $O(M^2)$ Token 爆炸，而 `Plan-and-Execute` 加上动态 `Replanner` 后就能压到 $O(1)$？静态规划不加 Replanner 的最大隐患是什么？
3. **安全攻防**：为什么单纯清空 `__builtins__` 挡不住 Python 沙箱逃逸？`().__class__.__base__.__subclasses__()` 这条攻击链的本质是什么，生产级 CodeAct 应该如何做纵深防御？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：① 排查陌生报错选 **`ReAct`**（路径完全未知，每步决策高度依赖上一步报错观测）；② 固定多阶段科研日更长链路选 **`Plan-and-Execute`**（步骤可提前规划、可做大小模型路由和断点续传）；③ 40 次实验 CSV 统计画图选 **`CodeAct`**（直接写一段 Python/Pandas/Matplotlib 代码在 2 轮内零误差算完出图）。
2. **第 2 题要点**：① 无状态 API 每多一轮就重发全部历史，ReAct 每读一条记录占一轮且把原文留在历史中，求和即 $O(M^2)$；Plan-and-Execute 把遍历留在 Executor，只向 Planner 汇报常数次精简摘要；② 静态规划无 Replanner 时，一旦中间某步返回空值或失败，下游步骤会盲目继续执行导致级联幻觉。
3. **第 3 题要点**：① Python 一切皆对象，空元组 `()` 的 `__class__` 是 `tuple`，`__base__` 是 `object`，调用 `__subclasses__()` 可枚举进程中已加载的所有类（如 `os._wrap_close` / 文件加载器），绕过空 `__builtins__` 重新拿到系统命令执行权；② 纵深防御 = AST 静态禁用危险节点与 dunder 属性 + 操作系统级隔离（Docker `--network=none --read-only` / E2B / WASM）+ 严格超时与内存上限。

</details>

## 2. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览
<!-- 生成图片后保存至 assets/cards/2026-12/2026-12-23_XX_功能.png，并用相对路径回写到此处，确保 GitHub 与 github.io 均可访问 -->
<!-- 示例：![01 封面](../assets/cards/2026-12/2026-12-23_01_cover.png) -->

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

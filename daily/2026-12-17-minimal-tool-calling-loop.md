---
date: 2026-12-17
week: Week 3
track: agent
secondaryTracks: [agent-foundations, research-craft]
type: study
topic: Day 20 - 纯 Python 手写最小 Tool-Calling 循环（拒绝黑盒框架）
summary: 吃透 Function Schema、ID 强配对、并行调用与异常自愈，≤60 行纯 Python 零框架手写 Agent 循环。
tags: [AI Agent, Tool Calling, Function Calling, Agent Loop, Python]
hasCards: false
status: draft
---

# 2026-12-17｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **模型永远不执行代码**：所谓 Tool Calling（Function Calling），本质上是把昨天学的 **Structured Output 升级为“可执行的函数调用意图（Intent）”**——LLM 只负责吐出 `{id, name, arguments}` 结构化请求，真正运行函数、捕获异常并把结果塞回 `messages` 的，是客户端那个不到 60 行的 `for` 循环。
> 2. **协议不变量决定生死**：在 Chat Completions 协议里，每一条 `assistant.tool_calls[i]` **必须**紧跟一条 `role: "tool"` 且 `tool_call_id` 严格相等的回执消息（哪怕执行报错也不能跳过或吞掉），否则服务端会直接报 `400 Bad Request` 拒绝后续对话。
> 3. **工程韧性四件套**：最小可用 Agent 与“一碰就炸的玩具”之间只差四道防线——**白名单路由防幻觉工具**、**异常结构化回填让模型自愈**、**超长输出截断防上下文爆炸**，以及 **`max_turns` 熔断器防无限循环烧光 Token**。

**知识锚点与权威来源**：

| 前置依赖 | 今日核心攻坚 | 后续演进衔接 | 一手权威来源 |
| :--- | :--- | :--- | :--- |
| [Day 19 无状态 API 与 Structured Output](./2026-12-16-llm-api-structured-output.md)；[Agent 基础 01](../topics/agent_foundations/01-agent-anatomy-and-minimal-loop.md) & [02](../topics/agent_foundations/02-tool-use-and-function-calling.md) | Function Schema 契约、`tool_call_id` 协议不变量、并行调用 Token/延迟账本、异常回填自愈、≤60 行纯 Python 核心循环 | Day 21 Week 3 双线复盘；Week 4 ReAct / Plan-and-Execute / CodeAct 与 Reflection 范式；Week 6 MCP 标准化工具协议 | OpenAI *Function Calling Guide*；Anthropic *Tool Use Implementation & Building Effective Agents* (2024)；Schick et al. (*NeurIPS* 2023) *Toolformer* |

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [OpenAI Function Calling 官方指南](https://platform.openai.com/docs/guides/function-calling) | OpenAI Docs | 完整 Tool Calling 请求/回传 schema 与多轮并行调用规范 |
| 必读 | [Claude Tool Use 官方总览](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) | Anthropic Docs | 了解 tool_use / tool_result 消息块与错误处理最佳实践 |
| 选读 | [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) | Anthropic Research | 为什么官方推荐先手写极简循环再决定是否引入框架 |
| 选读 | [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) | Lilian Weng / Blog | 深入工具调用、反思与记忆管理的设计模式 |
| 选读 | [Structured Outputs 官方文档](https://platform.openai.com/docs/guides/structured-outputs) | OpenAI Docs | 对比结构化参数校验与 strict 模式的工程边界 |

</details>

---

#### 1. 问题动机与通俗直觉（Why & Intuition）

- **一句大白话类比**：把 LLM 想象成一位**被关在纯文本密室里、没有电脑也没有计算器的顶尖博导**，而你写的 Python 主循环就是站在密室门口的**科研执行助理**。当你给博导一张**工具菜单（`tools` JSON Schema）**后，他不能自己打开电脑读文件或算 PSNR，但可以递出一张标准工单（`tool_calls`）：“请帮我查 `2026-12-16` 的笔记（工单号 `#01`），顺便算一下这组矩阵的 mPSNR 和 SAM（工单号 `#02`）。”助理在密室外真正跑完 Python 函数，把两份回执按工单号原封不动塞回门缝（`role: "tool"`），博导读完回执后再决定是继续开新工单，还是直接写出最终结论。
- **量化失效反例（黑盒框架盲用 + 串行无护栏的成本与崩溃账）**：假设我们要让 Agent 核查最近 6 天的 HSI-MSI 笔记并重算指标。若不理解底层循环而直接串行调用、不做并行合并与熔断：
  1. **延迟与 Token 膨胀**：每次调用只查 1 个工具，6 次工具调用需要 **7 轮 LLM 往返**（假设每轮 LLM 延迟 `2.5 s`、固定前缀 `P = 1500` tokens、每次工具返回 `O = 500` tokens），仅串行等待就耗时 `17.5 s`，累计重发输入高达 **`21,000` tokens**；若启用并行调用（单轮一次下发 6 个 `tool_calls`），往返骤降至 **2 轮**、延迟降至 **`5.0 s`**（提速 **3.5×**），累计输入仅 **`6,000` tokens**（直省 **71.4%**）！
  2. **异常直崩反例**：只要第 3 次调用模型把文件名拼错一位（`2026-12-99`），如果客户端没有 `try/except` 捕获并把错误信息作为 `role: "tool"` 回填，整个程序会直接 `FileNotFoundError` 崩溃退出，前 2 轮已花掉的 Token 全部打水漂。

<div class="il-tabs" data-title="Tool Calling 底层机制三大核心辨析">
<section data-tab="误区 1：大模型自己运行了工具">

- **直觉误区**：在请求里传了 `tools=[...]` 参数，以为 OpenAI/Claude 服务器会自动帮我执行本地 Python 函数并直接吐出答案。
- **真实机制**：LLM 服务器**完全无法触碰你的本地文件系统或内存**。它只是根据 `tools` 里的 JSON Schema 描述，做了一次带约束解码的预测，把 `finish_reason` 设为 `"tool_calls"`，并在 `assistant.tool_calls` 里返回纯文本 JSON 参数。**调用方代码（你的 Python 循环）才是唯一的执行者。**
- **工程推论**：因为执行权 100% 在你手里，所有权限隔离、路径穿越校验、超时控制和敏感操作人工审批（HITL），都必须在客户端的 `execute_tool_safely()` 包装层强制把关，绝不能指望 Prompt 里的“请不要删文件”来兜底。

</section>
<section data-tab="误区 2：报错就该 raise 终止">

- **直觉误区**：工具执行时遇到 `JSONDecodeError`、`FileNotFoundError` 或参数越界，应该立刻 `raise` 抛出异常终止程序。
- **真实机制**：LLM 非常擅长阅读结构化报错信息并**自我修复（Self-Healing）**。如果你在工具层捕获异常，返回 `{"ok": false, "error": "未找到 2026-12-99，最近可用日期: ['2026-12-14', '2026-12-15', '2026-12-16']"}` 作为 `role: "tool"` 内容，下一轮模型就能立刻修正参数重试成功。
- **工程推论**：**工具函数对 Agent 来说不应该“崩”，而应该返回“带修复线索的结构化错误”**；只有当连续报错或总步数触及 `max_turns` 熔断线时，才由外层主循环优雅退出。

</section>
<section data-tab="误区 3：必须用框架才能写 Agent">

- **直觉误区**：要实现多工具并行调用、状态流转和错误重试，必须先装几十个依赖的 LangChain / CrewAI / AutoGen 等重型框架。
- **真实机制**：任何单 Agent 的核心引擎拆到最底层，都只是一个 **`for turn in range(max_turns)` + `if not tool_calls: break` + `messages.append(tool_result)`** 的循环。框架真正解决的是状态持久化（Checkpointing）、分布式并发与可视化追踪（Tracing），而不是循环本身。
- **工程推论**：学习期和轻量科研工具**必须先手写 ≤60 行纯 Python 循环**——亲眼看清每一条 `messages` 怎么增长、每个 `tool_call_id` 怎么配对，之后再用 LangGraph 或 MCP 时，你看到的就不再是魔法，而是清晰的状态机。

</section>
</div>

---

#### 2. 核心原理与完整推导（What & How）

##### 2.1 Agent 循环的形式化状态机与协议不变量
将单 Agent 的执行抽象为一个有界离散状态转移系统。记第 $t$ 轮（$t = 1, 2, \dots, T_{\max}$）的上下文历史账本为 $M_t$（初始 $M_0 = [m_{\text{sys}}, m_{\text{user}}]$），工具白名单集合为 $\mathcal{T} = \{f_1, \dots, f_K\}$，其 JSON Schema 描述集合为 $\Sigma$：

$$
\begin{aligned}
a_t &= \text{LLM}\!\left(\underbrace{M_{t-1}}_{\text{全量历史账本}}, \underbrace{\Sigma}_{\text{工具 Schema}}\right) \\
\mathcal{C}_t &= \text{ToolCalls}(a_t) = \bigl\{(id_{t,j},\, \text{name}_{t,j},\, \text{args}_{t,j})\bigr\}_{j=1}^{m_t}
\end{aligned}
$$

- **终止条件（Base Case）**：若 $m_t = |\mathcal{C}_t| = 0$（即 `finish_reason == "stop"`），循环正常终止并输出 $\text{content}(a_t)$；若达到 $t = T_{\max}$ 仍有 $m_t > 0$，触发**熔断器（Circuit Breaker）**强制退出。
- **转移方程（Transition）**：若 $m_t \ge 1$，客户端对每个工单 $j \in \{1,\dots,m_t\}$ 安全执行并截断输出 $o_{t,j} = \text{SafeExec}_{\mathcal{T}}(\text{name}_{t,j}, \text{args}_{t,j})$，按如下严格顺序追加到账本：

$$
M_t = M_{t-1} \;\Vert\; \bigl[a_t\bigr] \;\Vert\; \Bigl[\,\bigl(\text{role}=\text{"tool"},\; \text{tool\_call\_id}=id_{t,j},\; \text{content}=o_{t,j}\bigr)\,\Bigr]_{j=1}^{m_t}
$$

**协议三大硬不变量（Protocol Invariants）**：
1. **一一配对不变量**：对于任意包含 `tool_calls` 的 `assistant` 消息，紧随其后的 `tool` 消息集合必须满足 $\{ \text{tool\_call\_id} \} = \{ id_{t,1}, \dots, id_{t,m_t} \}$，缺一个、多一个或插一条普通 `user` 消息在中间，都会触发 API `400` 协议错误。
2. **输出长度有界不变量**：$\forall (t, j),\; |o_{t,j}| \le L_{\max}$（例如截断上限 `1200` 字符），防止单个工具返回整篇 5 万字日志瞬间撑爆上下文窗口。
3. **白名单最小权限不变量**：仅当 $\text{name}_{t,j} \in \mathcal{T}$ 且参数通过安全校验（如禁止 `../` 路径穿越）时才真正触发本地执行。

##### 2.2 并行调用 vs 串行调用的 Token 账本与延迟闭式推导
延续 Day 19 的无状态 $O(n^2)$ Token 账本模型，设需要执行总计 $N$ 次独立工具调用，每次调用参数与单条回执净增上下文 $\Delta_{\text{tool}} = c_{\text{call}} + c_{\text{obs}}$ tokens，固定前缀（System + User + 所有 Tool Schemas）为 $P$ tokens。若每轮并行批大小为 $B \in [1, N]$（$B=1$ 为纯串行，$B=N$ 为全并行）：

1. **所需 LLM 总往返轮次**（工具轮 + 最终总结轮）：
   $$
   R(N, B) = \underbrace{\left\lceil \frac{N}{B} \right\rceil}_{\text{工具调用轮数 } K} + 1
   $$
2. **总端到端延迟**（设单次 LLM 请求耗时 $L_{\text{llm}}$，单次工具执行耗时 $L_{\text{tool}}$，并行执行取批内最大值）：
   $$
   T_{\text{total}}(N, B) = \bigl(K + 1\bigr) L_{\text{llm}} + K \cdot L_{\text{tool}} \quad \text{（并行工具执行）}
   $$
3. **累计总输入 Token 量**（假设 $N$ 被 $B$ 整除，每轮新增 $B\Delta_{\text{tool}}$ tokens，第 $r$ 轮发送 $P + (r-1)B\Delta_{\text{tool}}$）：
   $$
   I_{\text{total}}(N, B) = \sum_{r=1}^{K+1} \Bigl[P + (r-1)B\Delta_{\text{tool}}\Bigr] = (K+1)P + \frac{K(K+1)}{2}\,B\Delta_{\text{tool}}
   $$
   将 $B = N / K$ 代入第二项，得到极其优雅的闭式结论：
   $$
   I_{\text{total}}(N, B) = \underbrace{\left(\frac{N}{B} + 1\right) P}_{\text{前缀重发随 } B \text{ 线性下降}} + \underbrace{\frac{N}{2}\left(\frac{N}{B} + 1\right)\Delta_{\text{tool}}}_{\text{历史观测重发随 } B \text{ 线性下降}} = \left(\frac{N}{B} + 1\right)\!\left(P + \frac{N\Delta_{\text{tool}}}{2}\right)
   $$

**关键洞见**：把 $N$ 个无依赖工具从串行（$B=1$）改为全并行（$B=N$），累计输入 Token 与 LLM 轮次同步压缩为原来的 $\dfrac{2}{N+1}$！当 $N=6$ 时，开销直接打到 $\dfrac{2}{7} \approx 28.6\%$。

**核心协议字段与工程契约对照表**：

| 协议字段 / 概念 | 所属消息角色 | 类型 / 约束 | 核心作用与常见坑 |
| :--- | :---: | :---: | :--- |
| `tools[i].function` | Request 参数 | `{name, description, parameters, strict}` | `description` 是模型选工具的**唯一依据**，必须写清“何时用、何时不用、参数单位” |
| `tool_choice` | Request 参数 | `"auto" \| "none" \| "required" \| {type, function}` | 默认 `"auto"`；若设为 `"required"` 必须在循环内切回 `"auto"`，否则必死循环 |
| `tool_calls[j].id` | `assistant` | 唯一字符串（如 `call_abc123`） | 工单号；并行多工具时用于把每个回执精准对齐到对应调用 |
| `tool_calls[j].function.arguments` | `assistant` | **JSON 编码后的字符串 `str`**（非 `dict`！） | 必须先 `json.loads()`；未开 `strict: true` 时可能产出非法 JSON，须 `try/except` |
| `tool_call_id` | `tool` | 必须严格等于某条 `tool_calls[j].id` | 缺失或不匹配直接触发 `400 Bad Request` |
| `content` | `tool` | `str`（推荐序列化 JSON 字符串） | 报错也要包装成 `{"ok": false, "error": "..."}` 字符串返回，供模型自愈 |

<details class="il-fold">
<summary>展开微型数值手算例：N=6 个工具调用时，纯串行 (B=1) vs 全并行 (B=6) 精确 Token 与延迟对账</summary>

设固定前缀 $P = 1500$ tokens，单次工具调用（工单 + 观测回执）净增 $\Delta_{\text{tool}} = 500$ tokens，单次 LLM 响应耗时 $L_{\text{llm}} = 2.5\text{ s}$，单次本地工具执行耗时 $L_{\text{tool}} = 0.2\text{ s}$，共需调用 $N = 6$ 个工具：

1. **方案 A：纯串行调用（$B = 1 \Rightarrow K = 6$ 轮工具 + $1$ 轮总结 = $7$ 轮）**：
   - 第 1~7 轮发送的输入 Token 依次为：$1500,\; 2000,\; 2500,\; 3000,\; 3500,\; 4000,\; 4500$
   - 累计总输入 Token：
     $$I_{\text{total}}(6, 1) = (6 + 1)\times\left(1500 + \frac{6\times 500}{2}\right) = 7 \times 3000 = \mathbf{21{,}000\text{ tokens}}$$
   - 总延迟：$T_{\text{total}}(6, 1) = 7 \times 2.5 + 6 \times 0.2 = \mathbf{18.7\text{ s}}$。
2. **方案 B：全并行调用（$B = 6 \Rightarrow K = 1$ 轮工具 + $1$ 轮总结 = $2$ 轮）**：
   - 第 1 轮发送：$1500$ tokens；第 2 轮发送：$1500 + 6 \times 500 = 4500$ tokens
   - 累计总输入 Token：
     $$I_{\text{total}}(6, 6) = (1 + 1)\times\left(1500 + \frac{6\times 500}{2}\right) = 2 \times 3000 = \mathbf{6{,}000\text{ tokens}}$$
   - 总延迟：$T_{\text{total}}(6, 6) = 2 \times 2.5 + 1 \times 0.2 = \mathbf{5.2\text{ s}}$。
3. **肉眼可验证的结论**：
   - 即使拿到完全相同的结果，**并行调用比串行直省 `15,000` tokens（节省 71.4%）**，端到端耗时从 `18.7 s` 压缩到 `5.2 s`（提速 **3.6×**）；
   - 这也是为什么在设计工具 Schema 时，应当鼓励模型对无前后依赖的只读查询（如同时查多天笔记 + 算多组指标）一次性并行下发。

</details>

---

#### 3. 架构 / 算法流程全追踪与设计取舍（Pipeline & Design Choices）

下面追踪一次真实的 **「HSI-MSI 科研助手双工具并行调用 + 错误回填自愈」** 完整状态流转（直接对应 `ai_agent/demos/day20_minimal_tool_calling_loop.py`）：

<div class="il-stepper" data-title="纯 Python Tool-Calling 循环全链路追踪（5 步状态流转）">
<section data-step="1. 初始化账本与工具注册表">

构造初始 `messages`（长度 2）与工具双映射：
- `messages = [{"role": "system", "content": "..."}, {"role": "user", "content": "查 2026-12-16 笔记并算 3×2 高光谱矩阵的 PSNR/SAM"}]`
- `TOOLS_SCHEMA`（发给 LLM 的声明清单，`strict: true`，禁止未知键）
- `TOOL_REGISTRY = {"read_daily_note": read_daily_note, "compute_hsi_metrics": compute_hsi_metrics}`（仅存在于客户端内存的白名单执行表）。

</section>
<section data-step="2. Turn 1：模型输出并行 tool_calls 意图">

将 `(messages, TOOLS_SCHEMA)` 发给 LLM，收到 `assistant_msg` 并**先原样追加进 `messages`**（此时长度 3）：
```json
{
  "role": "assistant",
  "content": null,
  "tool_calls": [
    {"id": "call_note_01", "type": "function", "function": {"name": "read_daily_note", "arguments": "{\"date_prefix\": \"2026-12-16\"}"}},
    {"id": "call_metric_02", "type": "function", "function": {"name": "compute_hsi_metrics", "arguments": "{\"gt\": [[0.8,0.4],[0.6,0.5],[0.2,0.9]], \"pred\": [[0.78,0.42],[0.61,0.49],[0.21,0.88]]}"}}
  ]
}
```
注意：`tool_calls` 非空，循环继续，绝不把 `content: null` 当成最终回复。

</section>
<section data-step="3. 客户端安全分发与异常捕获（Safe Execution）">

遍历 `tool_calls`，逐个进入 `execute_tool_safely(name, raw_arguments, registry)`：
1. **白名单校验**：若模型幻觉出 `delete_all_notes`，不执行，返回 `{"ok": false, "error": "Unknown tool", "available_tools": [...]}`；
2. **参数解析与沙箱执行**：`json.loads(raw_arguments)` → 检查路径正则 `\d{4}-\d{2}-\d{2}` 防 `../` 穿越 → 执行本地 Python 函数；
3. **异常捕获与截断**：若触发 `JSONDecodeError / FileNotFoundError / ValueError`，包装为 `{"ok": false, "error_type": ..., "error": ...}`；若序列化输出超过 `1200` 字符则追加 `...[TRUNCATED]`。

</section>
<section data-step="4. 严格按 ID 回填 Observation 至账本">

为每个工单严格追加一条 `role: "tool"` 消息（此时 `messages` 长度增至 5）：
- `{"role": "tool", "tool_call_id": "call_note_01", "name": "read_daily_note", "content": "{\"ok\": true, \"data\": {\"file\": \"daily/2026-12-16-llm-api-structured-output.md\", ...}}"}`
- `{"role": "tool", "tool_call_id": "call_metric_02", "name": "compute_hsi_metrics", "content": "{\"ok\": true, \"data\": {\"shape\": \"3x2\", \"mPSNR_dB\": 36.6667, \"SAM_deg\": 1.3591}}"}`
（若某条回执是 `"ok": false`，模型将在下一轮读取报错线索并重新发起修正调用，即**自愈循环**。）

</section>
<section data-step="5. Turn 2：模型综合观测输出终态或触发熔断">

携带包含两条真实观测的 5 条 `messages` 再次请求 LLM：
- **正常收敛**：模型判断信息已完备，返回 `tool_calls: []` 且 `content` 为基于真实观测汇总的最终答案 → 命中 `if not tool_calls: return` 正常退出；
- **异常熔断**：若失控模型反复调用工具直到 `turn == max_turns`，跳出 `for` 循环并返回 `[CIRCUIT BREAKER]` 降级状态，锁死成本上限。

</section>
</div>

**关键设计取舍（Design Choices）**：
1. **为什么工具执行报错要返回 JSON 字符串，而不是直接把 Python 完整 Traceback 栈扔给模型？**
   - 完整 Traceback 动辄 30~50 行，既浪费大量输入 Token，又可能泄露本机绝对路径与敏感环境变量；精简的 `{"ok": false, "error_type": "FileNotFoundError", "error": "未找到 2026-12-99，最近可用日期: [...]"}` 信息密度最高，能让模型一轮内精准自愈。
2. **与「HSI-MSI 科研助手 / 每日出图流水线」的落地结合点**：
   - 在本仓库中，我们**不需要把整套固定出图脚本塞进 Agent**（渲染 HTML → Playwright 截图是确定性 Workflow，直接命令行跑更稳）；真正适合挂载为 Tool-Calling 工具的，是**探索型只读/计算原语**——如今天的 `read_daily_note`（跨日查阅历史笔记）、`compute_hsi_metrics`（按需重算任意两张预测图的 PSNR/SAM/ERGAS），以及后续 Week 5~6 要接入的 `search_arxiv_hsi` 与 `check_card_overflow` 质检工具。

---

#### 4. 动态参数直觉实验（交互滑块沙盒）

拖动下方滑块，直观体验 **总工具调用次数 $N$**、**单轮并行批大小 $B$** 与 **单条工具输出长度 $\Delta_{\text{tool}}$** 如何共同决定累计输入 Token 成本与串行/并行加速比（固定前缀 $P = 1500$ tokens、单轮 LLM 耗时 `2.5 s`）：

```il-sim
{
  "title": "Tool Calling 串行 vs 并行 Token 账本与延迟沙盒",
  "subtitle": "固定前缀 P=1500 tokens、单轮 LLM 2.5s；拖动 N、并行度 B 与单条观测长度，对比总开销与节省率",
  "params": [
    { "id": "N", "label": "总工具调用次数 N", "min": 2, "max": 12, "step": 1, "value": 6 },
    { "id": "B", "label": "单轮并行工具数 B", "min": 1, "max": 12, "step": 1, "value": 3 },
    { "id": "obs", "label": "单条工具净增 Token Δ", "min": 100, "max": 1200, "step": 100, "value": 500 }
  ],
  "metrics": [
    { "label": "当前累计输入 Token", "expr": "(ceil(N / min(B, N)) + 1) * (1500 + N * obs / 2)", "precision": 0, "highlight": true },
    { "label": "相对纯串行节省 (%)", "expr": "100 * (1 - (ceil(N / min(B, N)) + 1) / (N + 1))", "precision": 1 },
    { "label": "端到端总延迟 (s)", "expr": "(ceil(N / min(B, N)) + 1) * 2.5 + ceil(N / min(B, N)) * 0.2", "precision": 1 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "总工具调用次数 x (N)",
    "yLabel": "累计输入 (千 Tokens)",
    "xMin": 1,
    "xMax": 12,
    "steps": 11,
    "yMin": 0,
    "yMax": 70,
    "series": [
      { "label": "纯串行 (B=1)", "expr": "min(70, (x + 1) * (1500 + x * obs / 2) / 1000)", "color": "#f59e0b" },
      { "label": "当前并行度 B", "expr": "min(70, (ceil(x / min(B, x)) + 1) * (1500 + x * obs / 2) / 1000)", "color": "#059669" }
    ]
  },
  "insights": [
    { "when": "B == 1", "text": "当前处于纯串行模式：累计输入随工具次数 N 呈 O(N^2) 陡增，且每多调一次工具就多等一整轮 LLM 往返。" },
    { "when": "obs >= 900", "text": "单条工具返回偏长（≥900 tokens）：即使并行调用，总上下文也会迅速膨胀，务必启用 max_output_chars 截断或摘要化返回。" },
    { "when": "B >= N", "text": "已达全并行最优区：所有独立工具压缩在 1 轮完成，仅需 2 次 LLM 往返，相对纯串行节省率达到理论极值 (N-1)/(N+1)。" },
    { "when": "B > 1", "text": "批并行工作区：显著削平 O(N^2) 二次方斜率；若工具间存在前后依赖，则需按拓扑层级分批并行。" }
  ]
}
```

---

#### 5. 决策级横向对比、工程避坑与前沿伏笔

| 对比维度 | 1. 确定性 Workflow（硬编码脚本） | 2. 原生纯 Python Tool-Calling 循环（今日方案） | 3. 重型编排框架（LangGraph / Agents SDK） |
| :--- | :--- | :--- | :--- |
| **核心控制权** | 100% 确定性代码分支 | LLM 决定“调什么工具、何时停”，代码掌控循环与安全 | 图状态机 + 内置 Checkpoint / 中断 / 追踪 |
| **代码量与心智负担** | 极低（直接函数调用） | **极低（核心循环 ≤60 行，零黑盒、好调试）** | 中高（需学习 State/Reducer/Node 抽象） |
| **适用场景判据** | 步骤完全固定（如每天定时渲染 3:4 卡片、批量跑评测表） | 1~10 个工具、路径动态变化、需要自愈的轻量科研/个人助手 | 跨天长程任务、人工审批断点续传、多 Agent 复杂协作 |
| **典型失效边界** | 面对开放式问题无法自主探索 | 缺少持久化断点恢复与复杂多角色路由时需自行补齐 | 简单场景下过度设计，抽象层反而掩盖协议错误 |

**高频工程避坑对照（❌ 常见踩坑 → ✅ 正确做法）**：
1. **忘把 `assistant` 的 `tool_calls` 消息追加进 `messages`**：❌ 拿到 `tool_calls` 后直接运行工具并只把 `role: "tool"` 塞进 `messages` → ✅ 服务端会直接报 `400: messages with role 'tool' must be a response to a preceding message with 'tool_calls'`；**必须先 `messages.append(assistant_msg)`，再依次追加每条 `role: "tool"`**。
2. **并行调用只回了第一条或漏了报错那条的 `tool_call_id`**：❌ 遇到第 2 个工具抛异常就 `continue` 跳过不写回执 → ✅ 破坏“一一配对不变量”导致整轮对话作废；**无论成功还是异常，每个 `tc["id"]` 都必须产出且仅产出一条 `role: "tool"` 回执**。
3. **工具里用 `eval()` 或直接拼接文件路径**：❌ 模型传 `date_prefix="../plan/PLAN.md"` 就直接 `open(DAILY_DIR / date_prefix)` → ✅ 存在严重路径穿越与任意文件读取漏洞；**必须做白名单正则校验 + `Path.resolve()` 父目录归属断言**。
4. **把 `tool_choice="required"` 写死在循环里**：❌ 想强制模型先查工具，却忘记在首轮之后把 `tool_choice` 改回 `"auto"` → ✅ 模型每轮都被强迫调工具永远无法输出文本，必然撞穿 `max_turns` 熔断器。
5. **不截断大体积工具输出**：❌ 把整份 800 行 Markdown 或完整 Tensor 数值直接塞回 `tool.content` → ✅ 单轮吃掉数万 Token 甚至触发 `context_length_exceeded`；**必须只返回结构化摘要（Frontmatter + TL;DR）并加硬截断上限 `max_output_chars`**。

**前沿延展 / 课题创新伏笔**：今天我们用不到 60 行纯 Python 亲手搭起了单 Agent 的“心脏（Tool-Calling Loop）”。但当面对需要 10+ 步复杂规划的任务（如“先检索 5 篇盲融合论文 → 汇总退化假设 → 写脚本复现并画对比图”）时，朴素循环容易出现**盲目试错与目标漂移**——这正是下周 Week 4 要攻克的 **ReAct / Plan-and-Execute / CodeAct 认知范式与 Reflection 反思闭环**。

---

### 1.2 代码实践 / 实验现象

**实验目的**：编写零外部依赖（仅用 Python 标准库）的本地可运行脚本 [day20_minimal_tool_calling_loop.py](../ai_agent/demos/day20_minimal_tool_calling_loop.py)，实现 **≤60 行核心 Tool-Calling 循环**（`execute_tool_safely` + `run_tool_agent`），挂载本仓库两个真实工具（读取 `daily/` 真实笔记的 `read_daily_note` 与计算高光谱 $B\times N$ 矩阵 `mPSNR / SAM` 的 `compute_hsi_metrics`），并在 **4 组本地确定性场景**（并行双工具调用、非法参数与缺文件自愈、幻觉工具与路径穿越拦截、`max_turns` 死循环熔断）中验证协议不变量与容错边界。

核心 ≤45 行纯 Python Agent 循环摘录（完整可运行脚本与 4 组测试驱动见 [day20_minimal_tool_calling_loop.py](../ai_agent/demos/day20_minimal_tool_calling_loop.py)）：

```python
def execute_tool_safely(name: str, raw_arguments: str, registry: dict, max_output_chars: int = 1200) -> tuple[bool, str]:
    """白名单校验 + JSON 参数解析 + 异常结构化回填 + 输出截断，永不打崩主循环。"""
    if name not in registry:
        return False, json.dumps({"ok": False, "error": f"Unknown tool: '{name}'", "available_tools": list(registry)}, ensure_ascii=False)
    try:
        kwargs = json.loads(raw_arguments)
        if not isinstance(kwargs, dict):
            raise ValueError("arguments 必须解析为 JSON 对象 (dict)。")
        serialized = json.dumps({"ok": True, "data": registry[name](**kwargs)}, ensure_ascii=False)
    except Exception as exc:
        return False, json.dumps({"ok": False, "error_type": type(exc).__name__, "error": str(exc)}, ensure_ascii=False)
    return True, (serialized[:max_output_chars] + "...[TRUNCATED]" if len(serialized) > max_output_chars else serialized)

def run_tool_agent(user_query: str, llm_call, registry=TOOL_REGISTRY, tools_schema=TOOLS_SCHEMA, max_turns: int = 5) -> dict:
    """核心 Agent Loop：请求模型 → 解析 tool_calls → 执行回填 → 熔断收束。"""
    messages = [
        {"role": "system", "content": "你是 BaoyLab 科研助手，仅使用已注册工具并如实汇报观测结果。"},
        {"role": "user", "content": user_query},
    ]
    stats = {"turns": 0, "tool_calls": 0, "tool_errors": 0, "status": "running", "trace": []}

    for turn in range(1, max_turns + 1):
        stats["turns"] = turn
        assistant_msg = llm_call(messages, tools_schema)
        messages.append(assistant_msg)  # 必须先追加 assistant 消息，再回填 tool 观测

        tool_calls = assistant_msg.get("tool_calls") or []
        if not tool_calls:
            stats["status"] = "completed"
            return {"answer": assistant_msg.get("content", ""), "messages": messages, "stats": stats}

        for tc in tool_calls:
            stats["tool_calls"] += 1
            fn_name, fn_args = tc["function"]["name"], tc["function"]["arguments"]
            ok, observation = execute_tool_safely(fn_name, fn_args, registry)
            if not ok:
                stats["tool_errors"] += 1
            stats["trace"].append({"turn": turn, "id": tc["id"], "tool": fn_name, "ok": ok})
            messages.append({"role": "tool", "tool_call_id": tc["id"], "name": fn_name, "content": observation})

    stats["status"] = "max_turns_exceeded"
    return {"answer": f"[CIRCUIT BREAKER] 已达最大轮次上限 max_turns={max_turns}。", "messages": messages, "stats": stats}
```

**实际运行结果**（本地环境：`Python 3.13.9`，纯标准库零第三方依赖，运行命令 `python ai_agent/demos/day20_minimal_tool_calling_loop.py`，全部 4 场景通过 `called_ids == returned_ids` 协议不变量断言）：

| 测试场景 | 终态 `status` | 消耗轮次 `turns` | 工具调用数 / 报错拦截数 | ID 强配对断言 | 实测真实工具输出与观察 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **S1：单轮并行双工具** | `completed` | `2` | `2 / 0` | `PASS` | 读取真实 `daily/2026-12-16-llm-api-structured-output.md`，并行算得 `3×2` 高光谱样本 `mPSNR=36.6667 dB`、`SAM=1.3591°` |
| **S2：缺文件 + 坏 JSON 自愈** | `completed` | `3` | `4 / 2` | `PASS` | 首轮 `2026-12-99`（`FileNotFoundError`）与缺括号 JSON（`JSONDecodeError`）均以结构化错误回填；第 2 轮自主修正读取 `2026-12-15` 笔记并算得 `mPSNR=43.0103 dB`、`SAM=0.6615°` |
| **S3：幻觉工具 + 路径穿越拦截** | `completed` | `3` | `3 / 2` | `PASS` | 幻觉工具 `delete_all_notes` 被白名单拦截、`../plan/PLAN.md` 被正则与父目录沙箱拦截；安全降级读取 `daily/2026-12-14-deep-unfolding-hqs-mogdcn.md` |
| **S4：失控死循环熔断** | `max_turns_exceeded` | `3` | `3 / 0` | `PASS` | 连续 3 轮只下发工具调用不收敛，触发 `max_turns=3` 熔断器干净退出，零失控消耗 |

- **实验边界**：本脚本中的两个工具（读取仓库 `daily/` Markdown 与纯 Python 计算 `mPSNR / SAM`）均执行了**真实本地 I/O 与数值计算**；LLM 推理侧采用确定性本地 Mock Driver 以实现零 API 费用、100% 可复现的协议与边界压测。若接入真实在线模型（OpenAI / Gemini / DeepSeek），只需将 `llm_call(messages, tools_schema)` 替换为一次标准 HTTP / SDK `chat.completions.create(model=..., messages=messages, tools=tools_schema)` 调用，并补充网络超时重试（指数退避）与真实 `usage` Token 费用监控即可无缝迁移。

---

#### 6. 交互式即时自测与费曼闭卷检验

```il-quiz
{
  "title": "今日核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "【协议不变量】LLM 在同一轮返回了 2 个并行 tool_calls（id 分别为 call_1 和 call_2），其中 call_2 执行时抛出 FileNotFoundError。客户端应当如何更新 messages？",
      "options": [
        "只把 call_1 的结果作为 role: tool 追加，跳过报错的 call_2",
        "先追加包含 2 个 tool_calls 的 assistant 消息，再分别为 call_1（成功 JSON）和 call_2（结构化错误 JSON）各追加一条 tool_call_id 对应的 role: tool 消息",
        "删掉这条 assistant 消息，重新发一遍原始 user 提问"
      ],
      "answer": 1,
      "explain": "Chat Completions 协议强制要求每条 tool_call_id 都必须有且仅有一条对应的 role: tool 回执；把 call_2 的报错包装为 JSON 回填，既满足协议不变量又能让模型下一轮自主修正。"
    },
    {
      "q": "【成本与延迟推导】固定前缀 P=1500、单次工具净增 500 tokens，需执行 6 个彼此独立的只读工具查询。将纯串行（B=1）改为全并行（B=6）后，累计总输入 Token 变为原来的多少？",
      "options": [
        "完全不变（都是查 6 次工具）",
        "变为原来的 2/7（约 28.6%），从 21,000 tokens 降到 6,000 tokens",
        "反而翻倍，因为并行要发送 6 份 System Prompt"
      ],
      "answer": 1,
      "explain": "由闭式公式 I_total(N, B) = (N/B + 1)(P + N*Δ/2) 可知，B 从 1 变为 N=6 时，轮次系数从 N+1=7 骤降至 2，累计输入压缩至 2/7。"
    },
    {
      "q": "【工程避坑与安全】为了防止 Agent 在读取本地 daily/ 笔记时发生路径穿越攻击（如传入 ../plan/PLAN.md），最可靠的防线设在哪里？",
      "options": [
        "仅在 System Prompt 里用加粗字体警告模型“绝对不要读取 daily 以外的文件”",
        "在客户端工具函数内部做严格格式正则校验 + Path.resolve() 父目录归属断言，并在注册表实行白名单隔离",
        "把温度 temperature 调成 0 即可杜绝路径穿越"
      ],
      "answer": 1,
      "explain": "Prompt 约束与低温采样都无法抵御模型幻觉或间接提示词注入；真正决定安全边界的永远是客户端工具执行层的确定性代码校验与最小权限白名单。"
    }
  ]
}
```

**开放式费曼自测题（闭卷口述，先不填复盘）**

1. **通俗直觉**：如果有人问你“听说 AI Agent 很复杂，不用框架自己写一个 Tool-Calling Agent 到底要干哪几件事？”，你怎么用 3 句话讲清它的完整闭环？
2. **协议与数学**：为什么说“并行调用”不仅降低延迟，还能把无状态 API 的输入 Token 费用从 $O(N^2)$ 狠狠压扁？请写出核心原因；同时说明 `tool_call_id` 一一配对不变量被破坏后会发生什么。
3. **工程与安全**：在给你的 HSI-MSI 科研助手挂载本地文件读取与代码评测工具时，为什么“工具函数捕获异常返回 JSON”比“直接抛出 Python 异常崩溃”更适合 Agent？又要如何防止它因为反复修不好而陷入死循环？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：① 把工具菜单（JSON Schema）和对话历史发给 LLM；② 如果 LLM 返回的是普通文本就直接交付，如果返回的是 `tool_calls` 工单，就由我自己的 Python 代码在本地安全执行对应函数；③ 把每个工单的返回结果（含报错线索）按 `tool_call_id` 塞回对话历史再问一次 LLM，直到它给出最终答案或触发 `max_turns` 熔断。
2. **第 2 题要点**：① 无状态 API 每多一轮往返，就要把固定前缀 $P$ 和之前所有历史工具结果重新发送计费一次；并行调用把 $N$ 轮压缩成 1 轮工具 + 1 轮总结，直接把前缀与历史重发次数从 $N+1$ 砍到 $2$（省到原来的 $2/(N+1)$）；② `tool_call_id` 缺失、不匹配或漏写 `assistant` 原消息会直接违反协议状态机，导致服务端返回 `400 Bad Request` 中断会话。
3. **第 3 题要点**：① 工具调用中的拼写错误、参数缺漏或文件不存在往往只需模型看一眼错误提示就能自愈，结构化回填 `{"ok": false, "error": "...", "hint": "..."}` 能把单次小错转化为自修复机会；② 防止死循环必须靠硬熔断（`max_turns` 上限，生产环境还可叠加连续报错次数上限与重复调用检测）以及不把 `tool_choice="required"` 写死在循环里。

</details>

## 2. 费曼复盘
- **今日最大收获 1**：
- **今日最大收获 2**：
- **今日最大收获 3**：
- **今日踩坑 / 避坑点**：
- **一句话总结（可做封面副标题）**：

## 3. 今日知识卡片预览
<!-- 生成图片后保存至 assets/cards/2026-12/2026-12-17_XX_功能.png，并用相对路径回写到此处，确保 GitHub 与 github.io 均可访问 -->
<!-- 示例：![01 封面](../assets/cards/2026-12/2026-12-17_01_cover.png) -->

## 4. 今日总结与思考
- **底层脉络收束**：
- **延伸思考与联想**：

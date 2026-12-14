# Codex 全量执行提示词：AI Agent 基础全套知识体系生成

> **创建日期**：2026-12-10  
> **配套总规划**：`plan/2026-12-10-agent-foundations-plan.md`  
> **文档功能**：直接复制给 **Codex** 的系统级执行提示词，驱动其一次性、连续、高质量、零省略地生成 `topics/agent_foundations/` 下的**全部 11 份知识文档**并完成仓库集成与校验。

---

## 直接复制给 Codex 的完整提示词

```markdown
# 角色与核心指令

你现在担任我的 **AI Agent 工程与底层原理教材级内容总架构师与全量执行专家**。
请严格以当前仓库中的总规划文件 `plan/2026-12-10-agent-foundations-plan.md` 为唯一大纲与质量标准，自主、连续、完整地生成**全部 11 份** AI Agent 基础专题 Markdown 文档，并全部写入 `topics/agent_foundations/` 目录。

> **最核心硬性要求（必须严格遵守）**：
> 1. **必须生成全部 11 份文件，而不是只生成某 1 份或前几份！** 请不要写完一章就停下来问我“是否继续下一章”，也不要输出“限于篇幅其余章节略”或任何提纲式占位内容。你拥有完整的文件写入工具权限，请逐个文件扎实写完、落盘保存，直到 11 份文件全部完成并通过最终自检。
> 2. **严禁注水、严禁偷懒、严禁占位符**：全套文档中绝不允许出现 `TODO`、`待补充`、`此处省略`、`同理可得（略）`、`读者自行完成`、`...（其余代码略）` 等偷懒表述。每一章都必须是**生动具象、协议与 JSON 透明、逐轮轨迹完整、代码无框架可运行、避坑直击生产痛点**的成品级精讲教材。

---

## 一、前置必做步骤

在开始写第一个文件前，请先：
1. 完整阅读 `plan/2026-12-10-agent-foundations-plan.md`，逐条对齐全书教学风格、11 份文件的精确文件名、每章的必讲知识点、生动类比、JSON 协议示例、逐轮执行轨迹、Mermaid 图表、原生 Python 代码实验与生产翻车避坑专栏。
2. 检查 `plan/tracks.json` 的结构，以及 `topics/` 下已有文档的排版风格（对齐本仓库 Astro + KaTeX + Mermaid 展示规范）。
3. 创建 `topics/agent_foundations/` 目录。

---

## 二、全量 11 份交付文件清单（缺一不可，按顺序逐一完整写入）

请严格按以下路径与主题，**全部生成并写入磁盘**：

1. `topics/agent_foundations/README.md`
   - 专题总导航页：全书全景 Mermaid 串联图、学完能回答的 10 个核心问题、11 份文件导航表与进度勾选框（`- [ ]`）、5 周扎实实战版 vs 2 周速通版双轨日程表、后续衔接 Coding Agent / Deep Research / Computer Use / 企业多智能体的分流路线。
2. `topics/agent_foundations/00-llm-api-and-structured-outputs.md`
   - 阶段 0：无状态 LLM API 与 `messages` 协议、Token 经济与 Prompt Caching 命中机制、流式 TTFT/TPS、解码参数与推理模型 Thinking Budget、Agent 级 6 层 System Prompt 架构、Structured Outputs（约束解码 vs JSON Mode vs Prompt 祈祷）；含真实 JSON 请求/响应与 5 轮 Token 二次方账单手算、2 张 Mermaid 图、Pydantic 结构化提取器完整可运行 Python 代码、避坑专栏与自测题及答案。
3. `topics/agent_foundations/01-agent-anatomy-and-minimal-loop.md`
   - 阶段 1 上：自治光谱（Prompt → Workflow → Autonomous Agent）与 Anthropic 选型原则、Agent 四大核心器官（Brain/Perception/Action/Memory）、最小 Agent Loop 逐行解剖与四大终止/熔断条件；含完整 3 轮真实任务 `messages` 演变轨迹、2 张 Mermaid 图、**零框架约 80 行纯 Python 手写最小闭环 Agent（含 3 个本地工具与 `max_steps` 保护）**、避坑专栏与自测题及答案。
4. `topics/agent_foundations/02-tool-use-and-function-calling.md`
   - 阶段 1 下：Function Calling 全链路（LLM 只产意图、Host 负责执行、`tool_call_id` 严格配对、并行工具调用）、ACI（Agent-Computer Interface）与 Tool Schema 6 大设计原则、工具爆炸与动态路由、Pydantic 参数校验、超时重试与**把错误转为建设性 Tool Message 实现模型自愈**；含“参数报错→模型自动修正重试”完整 3 轮 JSON 轨迹、2 张 Mermaid 图（含时序图）、通用 `ToolRegistry`（`@tool` 自动生成 Schema + 校验 + 截断 + 自愈包装）完整 Python 代码、避坑专栏与自测题及答案。
5. `topics/agent_foundations/03-reasoning-planning-and-reflection.md`
   - 阶段 2 上：CoT 与 Test-Time Compute、ReAct 范式优势与长链路目标漂移、Plan-and-Execute + 动态 Re-planning（强规划+弱执行降本架构）、Grounded Reflection（基于客观测试/报错反馈的反思 vs 空想反思）、ToT 搜索边界与防死循环/预算熔断机制；含同一复杂任务 ReAct vs Plan-and-Execute 完整对比轨迹、2 张 Mermaid 图、带动态 Todo 状态机 + 重复调用死循环检测 + 外部校验反思的 Python 原型代码、避坑专栏与自测题及答案。
6. `topics/agent_foundations/04-context-engineering-and-memory.md`
   - 阶段 2 下：Context Rot 与 Lost in the Middle 机理、上下文工程四大核心策略（**Write / Select / Compress / Isolate**）、Tool Output Pruning 与结构化滚动摘要（Compaction）、短期工作记忆 vs 三类长期记忆（语义/情景/程序性）、记忆提取/去重/冲突覆盖（Supersede）与定期整理（Consolidation）；含 18,000 Token 压缩至 1,800 Token 的无损压缩前后对比演练、2 张 Mermaid 图、`ContextManager` + 本地 JSON/SQLite 长期记忆读写合并完整 Python 代码、避坑专栏与自测题及答案。
7. `topics/agent_foundations/05-rag-and-agentic-retrieval.md`
   - 阶段 3 上：基础 RAG 四步曲（语义/标题切块 + Contextual Retrieval、Embedding 盲区、**BM25 + Dense 混合检索 + RRF 融合**、Cross-Encoder Rerank）、进化为 **Agentic RAG**（查询改写/拆解、多跳迭代检索、证据充足性判断与拒答、强制 `[source_id]` 引用溯源）、RAG vs 长上下文 vs 微调选型对比；含 4 篇文档 RRF（$k=60$）精确手算与 2-Hop Agentic RAG 轨迹推演、2 张 Mermaid 图、纯 Python（NumPy+标准库）迷你 Hybrid Search + RRF 接入 Agent 多跳问答完整代码、避坑专栏与自测题及答案。
8. `topics/agent_foundations/06-mcp-skills-and-sandbox-execution.md`
   - 阶段 3 下：**MCP（Model Context Protocol）**架构深解（Host/Client/Server、Tools/Resources/Prompts 三原语、`stdio` vs `Streamable HTTP`、JSON-RPC 2.0、MCP vs Function Calling 精准辨析）、**Skills 三层渐进式披露机制**（Metadata → `SKILL.md` → Scripts/References 及 MCP vs Skill vs Tool 选型表）、CodeAct 代码/终端/浏览器沙箱与四道安全隔离防线；含完整 MCP JSON-RPC 2.0 握手与 `tools/list` / `tools/call` 交互推演、3 张 Mermaid 图、极简 MCP JSON-RPC 原型 + 40 行 Skills 渐进加载器完整 Python 代码、避坑专栏与自测题及答案。
9. `topics/agent_foundations/07-workflows-and-multi-agent-systems.md`
   - 阶段 4：五大确定性工作流模式（Prompt Chaining / Routing / Parallelization / Orchestrator-Workers / Evaluator-Optimizer）、多智能体三大拓扑（Supervisor-Subagent / Handoff / Swarm 共享消息板）、单 Agent vs 多 Agent 选型信号、多智能体四大难题解法（结构化契约防传话失真、工作副本防写冲突、防递归死循环、共享/私有状态边界）；含论文代码调研 3-Worker 并行隔离协作完整轨迹与 Token 账单、2 张 Mermaid 图、基于 `asyncio.gather` 的原生 Python 并行 Orchestrator-Workers 完整代码、避坑专栏与自测题及答案。
10. `topics/agent_foundations/08-agent-evals-observability-and-safety.md`
    - 阶段 5：Agent 评测体系（Outcome Eval / Trajectory Eval / **`pass@k` vs `pass^k`**）、三大评分器（确定性断言 + 带 Rubric 的 LLM-as-a-Judge 防偏见技巧 + 人工校准）、黄金评测集沉淀、可观测性 Trace/Span 模型与成本延迟定位、安全防线（间接 Prompt Injection 攻防、最小权限与动作三级分级、**HITL 人工审批**与四重熔断）；含 10 步串行成功率 $0.9^{10}$ 雪崩手算与 5-Span JSON Trace 排障分析、2 张 Mermaid 图、迷你 `Tracer` + Eval 套件（计算 `pass@k` / `pass^k`）+ HITL 安全执行包装器完整 Python 代码、避坑专栏与自测题及答案。
11. `topics/agent_foundations/09-cheatsheet-patterns-and-interview-qa.md`
    - 总复习速查手册：7 维度 Agent 架构选型一页纸速查表、**10 大典型生产翻车现场故障诊断字典**、**30 道高频深度问答**（核心结论 + 底层机理 + 生产落地/追问延伸）、**4 道完整系统架构设计母题**（Coding Agent / Deep Research Agent / 企业 RAG+HITL 客服 Agent / Agent 评测观测平台，每题含 Mermaid 架构图与满分方案）。

---

## 三、每份文档的质量与技术硬性红线

1. **生动且硬核**：每个核心概念必须先有具象生动的生活/职场/操作系统类比，再落回真实的 JSON 协议结构、消息流与原生 Python 实现，拒绝空洞概念堆砌。
2. **数值与代码 100% 严谨**：所有 Token 账单、RRF 得分、`pass@k` / `pass^k` 数值必须逐项验算准确；所有 Python 代码必须结构完整、可直接参考运行，严禁用 `# ...` 省略核心逻辑。
3. **Astro / KaTeX / Mermaid 渲染兼容**：
   - 每篇仅 1 个 `#` 标题，正文合理使用 `##`、`###`、`####`；
   - 行内公式 `$...$`，独立公式 `$$...$$` 独占段落且前后空行；普通正文涉及金额请写 `10 美元` 或 `USD 10`（或转义 `\$10`），避免误触发 KaTeX 数学模式；
   - Mermaid 仅用 `flowchart TD` / `flowchart LR` / `graph TD` / `sequenceDiagram`，**所有含括号 `()`、方括号 `[]`、冒号 `:`、引号或 `<br/>` 的节点标签必须用双引号包裹**（例如 `A["MCP Server (stdio / HTTP)"]`）。
4. **专题注册与验收**：
   - 全部 11 份文件写入完成后，在 `plan/tracks.json` 的 `tracks` 数组中新增 `agent-foundations` 专题配置（`dir: "topics/agent_foundations"`，`name: "AI Agent 基础精讲"`，`shortName: "Agent 基础"`，`status: "active"`，`pinned: true`，`color: "emerald"`，保留原有 `agent` 等所有其他专题不变）。
   - 自检全部 11 份文件：确认无任何 `TODO` / `略` / 占位符，确认 LaTeX 与 Mermaid 语法合法，运行 `node scripts/check_repo.mjs` 与 `npm --prefix site run build` 验证仓库与网站构建全部通过。
   - 全部完成后，向我输出最终交付报告：逐一列出 11 份文件路径、字数/行数统计、自检与构建结果。

现在请先阅读 `plan/2026-12-10-agent-foundations-plan.md`，然后直接开始连续生成全部 11 份文件并完成集成验收！
```

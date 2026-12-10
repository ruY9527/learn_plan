# Codex 全量执行提示词：LangChain 与 LangGraph 全套知识体系生成

> **创建日期**：2026-12-10  
> **配套总规划**：`plan/2026-12-10-langchain-foundations-plan.md`  
> **文档功能**：直接复制给 **Codex** 的系统级执行提示词，驱动其一次性、连续、高质量、零省略地生成 `topics/langchain_foundations/` 下的**全部 11 份知识文档**并完成仓库集成与校验。

---

## 直接复制给 Codex 的完整提示词

```markdown
# 角色与核心指令

你现在担任我的 **现代 LangChain + LangGraph + LangSmith 全栈工程教材级内容总架构师与全量执行专家**。
请严格以当前仓库中的总规划文件 `plan/2026-12-10-langchain-foundations-plan.md` 为唯一大纲与质量标准，自主、连续、完整地生成**全部 11 份** LangChain 与 LangGraph 专题 Markdown 文档，并全部写入 `topics/langchain_foundations/` 目录。

> **最核心硬性要求（必须严格遵守）**：
> 1. **必须生成全部 11 份文件，而不是只生成某 1 份或前几份！** 请不要写完一章就停下来问我“是否继续下一章”，也不要输出“限于篇幅其余章节略”或任何提纲式占位内容。你拥有完整的文件写入工具权限，请逐个文件扎实写完、落盘保存，直到 11 份文件全部完成并通过最终自检。
> 2. **严格对齐现代版本，拒绝过时 API**：全部推荐代码必须基于现代模块化生态（`langchain_core`、`init_chat_model` / provider 包、LCEL、`with_structured_output`、`@tool` + `InjectedToolArg`/`InjectedState`、`langchain-mcp-adapters`、`langgraph` 的 `StateGraph` / `add_messages` / `Checkpointer` / `Store` / `interrupt` / `Command` / `Send`、`langsmith`）。严禁把已废弃的 `LLMChain`、`ConversationBufferMemory`、旧版 `AgentExecutor` 作为推荐方案（仅允许在“❌ 过时写法 vs ✅ 现代写法”对比框中作为反面避坑教材）。
> 3. **严禁注水、严禁偷懒、严禁占位符**：全套文档中绝不允许出现 `TODO`、`待补充`、`此处省略`、`同理可得（略）`、`读者自行完成`、`...（其余代码略）` 等偷懒表述。每一章都必须是**生动具象、数据流/状态快照透明、代码完整可运行、避坑直击生产报错**的成品级精讲教材。

---

## 一、前置必做步骤

在开始写第一个文件前，请先：
1. 完整阅读 `plan/2026-12-10-langchain-foundations-plan.md`，逐条对齐全书教学风格、11 份文件的精确文件名、每章的必讲知识点、生动类比、新旧 API 对照、状态快照/数据流演练、Mermaid 图表、现代 Python 代码实验与踩坑实录。
2. 检查 `plan/tracks.json` 的结构，以及 `topics/` 下已有文档的排版风格（对齐本仓库 Astro + KaTeX + Mermaid 展示规范）。
3. 创建 `topics/langchain_foundations/` 目录。

---

## 二、全量 11 份交付文件清单（缺一不可，按顺序逐一完整写入）

请严格按以下路径与主题，**全部生成并写入磁盘**：

1. `topics/langchain_foundations/README.md`
   - 专题总导航页：现代 LangChain 生态全景 Mermaid 串联图、30 秒看懂版本演进与过时 API 避雷表、11 份文件导航表与进度勾选框（`- [ ]`）、5 周扎实全栈版 vs 2 周速通版双轨日程表、与原生 Agent 原理专题的联动导读。
2. `topics/langchain_foundations/00-langchain-architecture-and-ecosystem.md`
   - 阶段 0：六大模块化包分层架构（`langchain-core` / Provider 包 / `langchain` / `langchain-community` / `langgraph` / `langsmith`）、版本演进与过时 API 对照表、客观工程选型（原生 SDK vs LCEL vs LangGraph）、环境配置与 `init_chat_model` 多模型统一调用；含 2 张 Mermaid 图、多模型切换 + `usage_metadata` 统计完整代码、踩坑实录与自测题及答案。
3. `topics/langchain_foundations/01-models-messages-prompts-and-structured-output.md`
   - 阶段 1 上：ChatModels 统一接口（`invoke`/`stream`/`batch`/`rate_limiter`）、Message 家族（System/Human/AI/Tool/Remove + 多模态）、`ChatPromptTemplate` & `MessagesPlaceholder` & `partial`、**`model.with_structured_output()` 深度剖析**（`json_schema` vs `function_calling`、`include_raw=True` 与 `parsing_error` 修正重试）；含 Pydantic 嵌套 Schema 完整数据流追踪、2 张 Mermaid 图、带失败自动修正重试的结构化抽取器完整代码、踩坑实录与自测题及答案。
4. `topics/langchain_foundations/02-runnable-protocol-and-lcel.md`
   - 阶段 1 下：`Runnable` 统一接口家族（`invoke`/`batch`/`stream`/`astream_events` 与 `RunnableConfig`）、LCEL 管道 `|`、`RunnableParallel`、`RunnablePassthrough.assign`、`RunnableLambda` / `@chain`、`configurable_alternatives`、生产容错（`with_retry` + `with_fallbacks`）、LCEL 能力边界警示；含管道键值对逐步演变追踪、2 张 Mermaid 图、并行双视角分析 + 容灾降级 + `astream_events` 监听完整代码、踩坑实录与自测题及答案。
5. `topics/langchain_foundations/03-tools-binding-and-mcp-integration.md`
   - 阶段 2 上：`@tool` / `args_schema` / `StructuredTool` / `response_format="content_and_artifact"`、`bind_tools` 与 `tool_choice`、手动工具调用闭环、**`InjectedToolArg` / `InjectedState` 隐藏敏感参数防越权**、LangGraph `ToolNode(handle_tool_errors=True)`、**`langchain-mcp-adapters` (`MultiServerMCPClient`) 接入 stdio 与 Streamable HTTP MCP Server**；含加/不加 `InjectedToolArg` 的 Schema 对比与双轨返回示例、2 张 Mermaid 图、完整工具注册闭环代码 + MCP 接入代码、踩坑实录与自测题及答案。
6. `topics/langchain_foundations/04-rag-pipeline-and-retrievers.md`
   - 阶段 2 下：离线索引（`Document`/Loaders/`MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter`/Embeddings/VectorStore/增量索引防重复）、高级检索（`similarity`/`mmr`/`score_threshold`、**BM25 + 向量混合检索 + RRF**、`MultiQueryRetriever`、`ContextualCompressionRetriever` + Cross-Encoder Rerank、`SelfQueryRetriever`）、LCEL + `with_structured_output` 强制引用溯源链；含 Markdown 元数据继承与引用溯源演练、2 张 Mermaid 图、端到端 Hybrid RAG 溯源问答完整代码、踩坑实录与自测题及答案。
7. `topics/langchain_foundations/05-langgraph-fundamentals-and-state-machine.md`
   - 阶段 3 上：为何告别黑盒 `AgentExecutor`、LangGraph 五大核心原语（`State`、`Annotated` Reducer 与 **`add_messages`**、`Node`、`Edge`/`Conditional Edge`/`Command`、`compile` 与 `recursion_limit`）、从零用 `StateGraph` 手写 ReAct Agent + 插入风控预检与校验打回环；含 2 次工具调用任务每步 `State` 完整快照演变、2 张 Mermaid 图、完整手写 `StateGraph`（含 `draw_mermaid()` 导出与 `recursion_limit`）代码、踩坑实录与自测题及答案。
8. `topics/langchain_foundations/06-memory-checkpointing-and-hitl.md`
   - 阶段 3 下：`Checkpointer`（`InMemorySaver`/`SqliteSaver`/`PostgresSaver`）与 `thread_id` 短期持久化、`trim_messages`（防拆散工具调用对）与 `RemoveMessage` 滚动摘要、**`BaseStore` 跨会话长期记忆（Namespace + 语义检索）**、**HITL 现代范式 `interrupt()` + `Command(resume=...)`**（批准/改参/拒绝三种模式）与 Time-Travel 状态回放分叉；含高危删库审批挂起与恢复完整时序追踪、2 张 Mermaid 图、持久化 + 裁剪 + Store + `interrupt()` 审批完整实战代码、踩坑实录与自测题及答案。
9. `topics/langchain_foundations/07-langgraph-multi-agent-and-subgraphs.md`
   - 阶段 4：预构建组件 vs 自定义图、**Subgraph 子图状态映射与上下文隔离**、三大主流多智能体拓扑（Supervisor 总控 / **Handoff `Command(goto=..., graph=Command.PARENT)`** / **`Send` API 动态并行 Map-Reduce**）、综合实战 **LangGraph Agentic RAG 图**（检索 → 文档评分 → 查询改写循环 → 熔断生成）；含 Agentic RAG 改写重搜路径追踪、2 张 Mermaid 图、完整 `Send` Map-Reduce 研报生成器代码 + Agentic RAG 状态机代码、踩坑实录与自测题及答案。
10. `topics/langchain_foundations/08-streaming-langsmith-evals-and-production.md`
    - 阶段 5：LangGraph 四大流式模式（`values`/`updates`/`messages`/`custom` + `get_stream_writer()`）与 FastAPI SSE 推送、LangSmith 全链路 Tracing（环境变量 + `@traceable` + 瓶颈定位）、LangSmith 自动化评测（Golden Dataset + 确定性/轨迹/LLM-as-a-Judge Evaluators + 实验对比）、生产稳定性工程（全异步、缓存、限流、降级与护栏）；含多模式流式事件片段与 Trace 归因表、2 张 Mermaid 图、FastAPI 多模式 SSE 流式代码 + LangSmith `evaluate()` 评测脚本、踩坑实录与自测题及答案。
11. `topics/langchain_foundations/09-cheatsheet-migration-and-interview-qa.md`
    - 总复习速查手册：12 组新旧 API 迁移对照表、7 维度核心原语一页纸速查表、**10 大高频报错与生产翻车故障诊断字典**、**30 道高频深度问答**（核心结论 + 底层机制 + 现代代码/实战延伸）、**4 道 LangChain+LangGraph 系统架构设计母题**（Agentic RAG / HITL+MCP 研发运维助手 / `Send`+Subgraph 多智能体研报 / 高并发持久化与 LangSmith 评测平台，每题含 Mermaid 架构图与完整设计方案）。

---

## 三、每份文档的质量与技术硬性红线

1. **生动且紧跟现代标准**：每个抽象必须先用生活/软件工程类比讲透直觉，再给现代写法代码与清晰的状态/数据流快照；遇到历史上易混的旧 API，务必给出“❌ 过时写法 vs ✅ 现代写法”避坑提示。
2. **代码完整严谨**：所有 Python 代码必须使用现代包路径（`langchain_core.*`、`langgraph.*`、`langchain_openai` / `init_chat_model` 等），结构完整、注释清晰，严禁用 `# ...` 省略核心逻辑。
3. **Astro / KaTeX / Mermaid 渲染兼容**：
   - 每篇仅 1 个 `#` 标题，正文合理使用 `##`、`###`、`####`；
   - 行内公式 `$...$`，独立公式 `$$...$$` 独占段落且前后空行；普通正文涉及美元金额请写 `10 美元` 或 `USD 10`（或转义 `\$10`），避免误触发 KaTeX 数学模式；
   - Mermaid 仅用 `flowchart TD` / `flowchart LR` / `graph TD` / `sequenceDiagram`，**所有含括号 `()`、方括号 `[]`、冒号 `:`、竖线 `|`、引号或 `<br/>` 的节点标签必须用双引号包裹**（例如 `A["LCEL 管道 (prompt | model | parser)"]`）。
4. **专题注册与验收**：
   - 全部 11 份文件写入完成后，在 `plan/tracks.json` 的 `tracks` 数组中新增 `langchain-foundations` 专题配置（`dir: "topics/langchain_foundations"`，`name: "LangChain 与 LangGraph 精讲"`，`shortName: "LangChain"`，`status: "active"`，`pinned: true`，`color: "sky"`，保留原有其他所有专题不变）。
   - 自检全部 11 份文件：确认无任何 `TODO` / `略` / 占位符，确认无推荐过时 API，确认 LaTeX 与 Mermaid 语法合法，运行 `node scripts/check_repo.mjs` 与 `npm --prefix site run build` 验证仓库与网站构建全部通过。
   - 全部完成后，向我输出最终交付报告：逐一列出 11 份文件路径、字数/行数统计、自检与构建结果。

现在请先阅读 `plan/2026-12-10-langchain-foundations-plan.md`，然后直接开始连续生成全部 11 份文件并完成集成验收！
```

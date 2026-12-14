# LangChain 与 LangGraph 全量学习路线、知识框架与内容生成总规划

> **创建日期**：2026-12-10  
> **文档定位**：面向 **ChatGPT / Codex** 的可执行级全量课程设计蓝图与内容生产总规范  
> **目标目录**：`topics/langchain_foundations/`（共 11 份系统化 Markdown 资料：`README.md` + `00`～`09` 全量精讲与速查手册）  
> **技术基线**：严格基于 **现代 LangChain（v0.3 / v1.0+ 模块化架构）+ LCEL + LangGraph + LangSmith + MCP Adapters**，明确标注并摒弃过时 API（如旧版 `LLMChain`、`ConversationBufferMemory`、`AgentExecutor` 黑盒写法），确保学完即对齐一线生产标准  
> **受众画像**：具备基础 Python 能力与大模型/Agent 基础认知，希望系统掌握 LangChain 底层协议（`Runnable` / LCEL）、工具与 RAG 管道、LangGraph 状态机编排、持久化记忆与 HITL 审批、多智能体协作及 LangSmith 评测上线的工程与科研学习者  
> **核心理念**：拒绝把 LangChain 学成“死背过时 API 的拼凑工具”，而是讲透**「为什么这样抽象 → 底层数据流长什么样 → 现代推荐写法代码 → 完整执行轨迹追踪 → 新旧 API 避坑与生产排障」**。

---

## 一、总体知识框架与教学设计哲学

### 1.1 现代 LangChain 生态的四大核心支柱

初学者学 LangChain 最大的痛点是“包太多、版本变得太快、网上教程 80% 都在教已经废弃的旧写法”。全套资料必须以以下**四大支柱**为骨架，把庞杂的生态收束为清晰的工程心智模型：

```mermaid
flowchart TD
    Root["现代 LangChain 全栈生态体系"]
    P1["支柱一：核心抽象与 LCEL 组合引擎<br/>langchain-core / Runnable / Structured Output"]
    P2["支柱二：工具绑定、RAG 与 MCP 生态<br/>@tool / Retrievers / Hybrid RAG / MCP Adapters"]
    P3["支柱三：LangGraph 状态机与持久化<br/>StateGraph / Checkpointer / Store / HITL 中断"]
    P4["支柱四：多智能体、流式与 LangSmith 生产化<br/>Subgraph / Send Map-Reduce / Streaming / Evals"]

    Root --> P1
    Root --> P2
    Root --> P3
    Root --> P4

    P1 --> P1a["ChatModels / Messages / ChatPromptTemplate"]
    P1 --> P1b["Runnable 统一接口 (invoke/batch/stream) 与管道 |"]

    P2 --> P2a["bind_tools / InjectedState / ToolNode / MCP"]
    P2 --> P2b["Document / Splitter / VectorStore / Rerank 检索"]

    P3 --> P3a["State + Reducer (add_messages) + 条件边闭环"]
    P3 --> P3b["thread_id 短期持久化 / Store 长期记忆 / interrupt 审批"]

    P4 --> P4a["Supervisor / Handoff / Subgraph 多智能体协作"]
    P4 --> P4b["多模式流式输出 / LangSmith Trace 与自动化评测"]
```

### 1.2 给执行模型（ChatGPT / Codex）的强制写作风格规范

为了让生成出来的每一章既**生动好懂**又**彻底远离过时代码坑**，所有正文章节必须严格遵守以下 7 条教学剧本规范：

1. **生动现实类比开场**：每个核心抽象必须先用生活/软件工程类比建立直觉（例如：把 `Runnable` 与 `|` 管道比作“Unix 命令行管道 `cat | grep | sort` 与统一接口的乐高积木”；把 LangGraph 的 `State` 比作“在流水线各工位之间传递的共享病历本”，`Reducer` 是“追加病历页而不是撕掉旧页的装订规则”；把 `Checkpointer` 比作“单机游戏的自动存档点”，`interrupt()` 比作“高危操作弹窗暂停等玩家按确认键”）。
2. **明确划清“现代写法 vs 过时写法”红线**：每章涉及历史上改版过的组件时，必须给出**「❌ 过时旧写法（勿学） vs ✅ 现代推荐写法」**对照块，避免读者照抄网上陈旧博客踩坑。
3. **输入/输出数据结构与状态演变全程可视化**：展示每一步真实流转的 `Message` 对象、`AIMessage.tool_calls`、LangGraph `State` 字典快照（Step 0 → Step 1 → Step 2 → Step 3 逐轮变化），绝不让抽象停留在黑盒。
4. **对比表格驱动架构选型**：凡是有多种组件或模式的地方（LCEL vs LangGraph、InMemorySaver vs PostgresSaver、`trim_messages` vs 摘要、Supervisor vs Handoff vs Subgraph、4 种 Stream Mode），必须给出结构化对比表。
5. **Mermaid 可视化架构与状态图**：每章配备 **2～3 张高质量 Mermaid 图**（组件管道图、LangGraph 状态机图、HITL 中断恢复时序图、多智能体拓扑图），配合网站点击放大查看。
6. **完整可运行的现代 Python 代码实验室**：每章提供基于现代包导入（`langchain_core.*`、`langchain_openai` / `init_chat_model`、`langgraph.graph`、`langgraph.checkpoint`、`pydantic`）的完整可运行代码，带类型注解与打印输出示例，绝不使用已废弃的 `langchain.chains.LLMChain` 或 `langchain.memory.ConversationBufferMemory` 作为推荐方案！
7. **“LangChain 踩坑实录”专栏 + 分层自测题**：每章末尾总结 4～6 条高频真实报错/陷阱，并附 5～8 道自测题（概念辨析 + 代码找茬 + 架构改造）及完整参考答案。

---

## 二、全量交付目录与 11 份文件总览

目标落盘目录：`topics/langchain_foundations/`

| 序号 | 目标文件路径 | 对应阶段 | 主题定位 | 建议篇幅目标 |
| :---: | :--- | :---: | :--- | :---: |
| 0 | `topics/langchain_foundations/README.md` | 总导航 | 全景知识地图、新旧 API 避坑速览、双轨日程与进度勾选表 | 2500～4000 字 |
| 1 | `topics/langchain_foundations/00-langchain-architecture-and-ecosystem.md` | 阶段 0 | LangChain 现代模块化架构全景、为什么选 LangGraph 与环境搭桥 | 6000～8500 字 |
| 2 | `topics/langchain_foundations/01-models-messages-prompts-and-structured-output.md` | 阶段 1 上 | ChatModels、Message 家族、Prompt 模板与 `with_structured_output` | 6500～9500 字 |
| 3 | `topics/langchain_foundations/02-runnable-protocol-and-lcel.md` | 阶段 1 下 | `Runnable` 统一协议、LCEL 管道 `|`、并行分支、重试与回退降级 | 7500～10500 字 |
| 4 | `topics/langchain_foundations/03-tools-binding-and-mcp-integration.md` | 阶段 2 上 | `@tool`、`bind_tools`、`InjectedState`、`ToolNode` 与 MCP 协议接入 | 7500～10500 字 |
| 5 | `topics/langchain_foundations/04-rag-pipeline-and-retrievers.md` | 阶段 2 下 | Document/Splitter/VectorStore/Retriever、混合检索、Rerank 与溯源链 | 7500～10500 字 |
| 6 | `topics/langchain_foundations/05-langgraph-fundamentals-and-state-machine.md` | 阶段 3 上 | LangGraph 核心建模（State/Reducer/Node/Edge）与从零手写 ReAct 图 | 8000～11000 字 |
| 7 | `topics/langchain_foundations/06-memory-checkpointing-and-hitl.md` | 阶段 3 下 | Checkpointer 短期记忆、上下文裁剪、Store 长期记忆、HITL 审批与时间旅行 | 8000～11000 字 |
| 8 | `topics/langchain_foundations/07-langgraph-multi-agent-and-subgraphs.md` | 阶段 4 | Subgraph 隔离、Supervisor / Handoff 多智能体、Send Map-Reduce 与 Agentic RAG | 8000～11000 字 |
| 9 | `topics/langchain_foundations/08-streaming-langsmith-evals-and-production.md` | 阶段 5 | 4 种流式模式、LangSmith Trace 与回归评测、缓存降级与安全护栏 | 7500～10500 字 |
| 10 | `topics/langchain_foundations/09-cheatsheet-migration-and-interview-qa.md` | 总复习 | 新旧 API 迁移表、10 大报错排障字典、30 道高频深度问答与 4 道架构母题 | 8000～11000 字 |

---

## 三、逐章超详细内容规划与生动教学剧本

> 以下为每一份目标文件的**逐节生产规格说明书**。ChatGPT / Codex 在生成对应文件时，必须逐条落实每一个小节、类比、新旧对照、数据流/状态快照、Mermaid 图表、完整代码实验与避坑点，**不得删减、不得合并省略、不得留占位符**。

---

### 文件 0：`topics/langchain_foundations/README.md`（专题总导航）

- **定位**：LangChain + LangGraph 现代全栈学习首页与仪表盘。
- **必须包含内容**：
  1. **一图看懂现代 LangChain 生态全景**：高信息密度 Mermaid `flowchart LR`，串联 `00`～`09`（从模块化包架构 → Models/Messages/Structured Output → LCEL 管道 → Tool/MCP 与 RAG → LangGraph 状态机 → Checkpointer/Store/HITL → 多智能体与 Map-Reduce → Streaming/LangSmith 生产化）。
  2. **新手防踩坑声明（30 秒看懂版本演进）**：一张精炼表格速览“为什么别再学 `LLMChain` / `ConversationBufferMemory` / 旧版 `AgentExecutor`”，对应现代替代方案是什么。
  3. **全量 11 份文件导航表**：相对路径链接、核心主题、预计耗时、必做实战任务与进度勾选框（`- [ ]`）。
  4. **双轨学习日程表**：
     - **A 轨（5 周扎实全栈版）**：每周 2 章 + 亲手跑通代码，最终交付一个带持久化记忆、HITL 审批、MCP 工具与 LangSmith 评测的完整多智能体应用。
     - **B 轨（2 周紧凑速通版）**：聚焦 `langchain-core`、`with_structured_output`、`LangGraph StateGraph`、`Checkpointer + interrupt` 与 `LangSmith`。
  5. **与原生 Agent 基础专题的联动说明**：建议结合原理解析（无框架手写）与本专题（框架工程化），真正做到“知其然更知其所以然”。

---

### 文件 1：`00-langchain-architecture-and-ecosystem.md`（阶段 0：现代 LangChain 架构全景与选型心智）

- **本章定位**：帮读者在写第一行代码前先看清整个生态的地图，彻底消除“到底该装哪个包、从哪里 import、什么时候该用/不该用 LangChain”的困惑。
- **生动开场类比**：
  - 把早期的 LangChain v0.0/v0.1 比作“一个把所有工具、螺丝刀、电钻、水管全塞进同一个巨型行李箱的杂物堆”（依赖爆炸、牵一发动全身）；
  - 把现代 LangChain 生态比作“**高度模块化的乐高建筑体系**”：
    - `langchain-core` = **统一尺寸的乐高底板与凸点标准**（零重依赖，定义 `Runnable`、`BaseMessage`、`BaseChatModel`、`BaseTool`）；
    - Provider 独立包（`langchain-openai`、`langchain-anthropic`、`langchain-google-genai`、`langchain-ollama`）= **各家厂商标准接口的专用积木**；
    - `langchain` = **常用预组装件**（高级链、检索/Agent 便捷工厂）；
    - `langchain-community` = **社区大集市**（数百种第三方 Loader/VectorStore）；
    - `langgraph` = **工业级状态机与持久化控制中枢**（负责循环、分支、记忆存档、人类审批与多智能体）；
    - `langsmith` = **黑匣子飞行记录仪 + 自动化考场**（Tracing、费用分析与回归评测）。
- **逐节必须覆盖的内容**：
  - **§1 现代 LangChain 分层包架构全解**（配详细包职责与依赖关系表）。
  - **§2 版本演进史与“过时 API 避雷清单”**：
    - `LLMChain` → LCEL `prompt | model | parser`；
    - `ConversationBufferMemory` → LangGraph `Checkpointer` + `MessagesState`；
    - 旧版黑盒 `AgentExecutor` → LangGraph `StateGraph` / 预构建 ReAct Agent。
  - **§3 客观工程选型：什么时候用 LangChain/LangGraph，什么时候直接写原生 SDK？**
    - 避免盲目吹捧框架！客观分析何时原生 SDK 更轻量（简单单次调用、极简 50 行循环），何时 LangChain/LangGraph 带来巨大工程红利（多模型无缝切换、统一流式事件、状态持久化与断点续跑、HITL 人工审批、LangSmith 可观测）。
  - **§4 标准开发环境搭建与第一个多模型最小示例**：
    - `uv` / `pip` 现代依赖安装、`.env` 密钥管理、使用 `init_chat_model()` 一行切换 OpenAI / Anthropic / Gemini / DeepSeek 兼容接口。
- **必配 Mermaid 图表**：
  1. 现代 LangChain 六大包分层依赖架构图。
  2. “原生 SDK vs LCEL vs LangGraph” 三级工程选型决策树。
- **必配代码实验**：
  - 编写一个最小“多模型统一调用脚本”，演示用 `init_chat_model` 仅改一个字符串参数就在不同模型提供商之间无缝切换，并打印 `response_metadata` 中的精确 Token 消耗统计。
- **避坑专栏**：混装不兼容版本的 `langchain` 与 `langchain-core` 导致 `ImportError`、直接从过时路径 `from langchain.chat_models import ChatOpenAI` 导入触发弃用警告、盲目安装整个 `langchain-community` 却找不到某个 Loader 的额外依赖包。

---

### 文件 2：`01-models-messages-prompts-and-structured-output.md`（阶段 1 上：模型、消息、提示词模板与结构化输出）

- **本章定位**：夯实 `langchain-core` 最底层的四大基础积木，彻底掌握如何用统一对象驾驭文本、多模态、对话历史与强类型结构化输出。
- **生动开场类比**：
  - 把 `Messages` 家族比作“**不同颜色的便签纸**”：金色便签 `SystemMessage`（最高宪法）、蓝色便签 `HumanMessage`（用户提问）、白色便签 `AIMessage`（模型回答 + 工具调用清单）、绿色便签 `ToolMessage`（工具执行回执）——所有厂商 API 的格式差异都被 LangChain 翻译成这 4 种标准便签！
- **逐节必须覆盖的内容**：
  - **§1 ChatModels 统一接口与高级配置**：
    - `invoke` / `stream` / `batch` 基础调用；`temperature`、`max_tokens`、`timeout`、`max_retries`、`rate_limiter`（内置令牌桶限流器 `InMemoryRateLimiter`）。
    - 读取 `AIMessage` 完整结构：`content`、`tool_calls`、`usage_metadata`（`input_tokens`、`output_tokens`、`cache_read`）、`response_metadata`。
  - **§2 Message 家族与多模态输入**：
    - `SystemMessage`、`HumanMessage`、`AIMessage`、`ToolMessage`、`RemoveMessage` 的精确语义与 `id` 字段作用。
    - 用统一 `content` block 列表传递**图文多模态**（Base64 / URL 图像）消息。
  - **§3 Prompt Templates 工程化管理**：
    - `ChatPromptTemplate.from_messages(...)`、`MessagesPlaceholder("history")` 动态插入多轮历史、`partial()` 预绑定静态变量（如当前日期/格式说明）。
    - `FewShotChatMessagePromptTemplate` 动态少样本提示。
  - **§4 `model.with_structured_output()` 深度剖析（核心重点）**：
    - 对比 3 种输出解析方式：旧版 `PydanticOutputParser`（拼格式指令易出错）vs `with_structured_output(Schema, method="json_schema")`（原生约束解码，100% 合规）vs `method="function_calling"`。
    - 实战技巧：`include_raw=True` 同时拿回原始 `AIMessage`、解析后的 Pydantic 对象和 `parsing_error`（方便优雅降级与记录 Token 消耗！）；用 `Field(description=...)` 写好每个字段的语义约束。
- **必配数据流演练**：
  - 展示一个包含嵌套列表与枚举的 Pydantic Schema（如 `PaperReviewResult`），完整追踪从 `ChatPromptTemplate` 渲染出的 `ChatPromptValue` → 模型返回的 `raw AIMessage` → 解析得到的强类型对象。
- **必配 Mermaid 图表**：
  1. `ChatPromptTemplate` + `MessagesPlaceholder` → `ChatModel` → `with_structured_output` 数据流转图。
  2. `OutputParser` vs `json_mode` vs `with_structured_output (json_schema / function_calling)` 选型对比图。
- **必配代码实验**：
  - 实现一个完整的**“多维科研文献/工单结构化抽取器”**：使用 `ChatPromptTemplate` + `MessagesPlaceholder` + `model.with_structured_output(Schema, include_raw=True)`，演示字段校验失败时如何利用 `parsing_error` 自动触发一次修正重试。
- **避坑专栏**：在 `ChatPromptTemplate` 中写原生 JSON 样例忘记用双大括号 `{{` `}}` 转义导致 `KeyError`、给不支持原生 `json_schema` 的模型硬传 `method="json_schema"` 报错、直接把裸字符串塞进 `MessagesPlaceholder` 而不传 `Message` 列表、忽略 `usage_metadata` 导致成本黑盒。

---

### 文件 3：`02-runnable-protocol-and-lcel.md`（阶段 1 下：Runnable 统一协议与 LCEL 组合引擎）

- **本章定位**：揭开 LangChain 最核心的设计模式——`Runnable` 协议与 LCEL（LangChain Expression Language）管道运算符 `|`，同时讲清楚 **LCEL 的能力边界（什么时候该停用 LCEL、改写普通 Python 函数或上 LangGraph）**。
- **生动开场类比**：
  - 把 `Runnable` 比作**“集装箱国际标准”**：不管里面装的是 Prompt、LLM、检索器、解析器还是你写的普通 Python 函数，只要套上集装箱（实现 `Runnable` 接口），就自动支持**单次吊装（`invoke`）、批量装船（`batch`）、实时传送带（`stream`）、异步高并发（`ainvoke`/`abatch`/`astream`）和全程监控（`astream_events`）**！
- **逐节必须覆盖的内容**：
  - **§1 `Runnable` 统一接口家族**：
    - `invoke` / `ainvoke`、`batch` / `abatch`（带 `max_concurrency` 并发控制）、`stream` / `astream`、`astream_events(version="v2")`（精细捕获链条内部每个节点的流式事件）。
    - `RunnableConfig` 透传机制：`tags`、`metadata`、`callbacks`、`configurable`（运行时动态切换模型或参数）。
  - **§2 LCEL 核心编排原语**：
    - 顺序管道 `|`（`RunnableSequence`）：底层就是重载了 `__or__`！
    - 并行扇出 `RunnableParallel`（字典简写 `{ "a": chain_a, "b": chain_b }`）：自动并发执行多个独立分支并汇总结果。
    - 数据透传 `RunnablePassthrough` 与 `.assign(...)`（保留上游全部字段并追加新计算字段，RAG 管道核心技巧！）。
    - 自定义函数包装 `RunnableLambda`（以及 `@chain` 装饰器——写复杂分支时比硬拧 LCEL 可读性高 10 倍！）。
    - 运行时动态配置 `.configurable_alternatives(...)` 与 `.configurable_fields(...)`。
  - **§3 生产级容错三件套**：
    - `.with_retry(stop_after_attempt=3, wait_exponential_jitter=True)`（指数退避防限流抖动）；
    - `.with_fallbacks([backup_model])`（主模型超时/429 限流时毫秒级自动切换备用模型！）。
  - **§4 LCEL 的黄金边界（反过度工程警示）**：
    - 线性/简单 DAG 用 LCEL 极度优雅；一旦出现**循环（Loops）、复杂状态累加、人类中断审批**，立刻停止在 LCEL 里写天书般的嵌套字典，直接迁移到 **LangGraph**！
- **必配数据流演练**：
  - 追踪一条 `RunnableParallel` + `RunnablePassthrough.assign` 组合链的输入/输出字典在每一个管道节点前后的精确键值对变化。
- **必配 Mermaid 图表**：
  1. `RunnableSequence`（串行）+ `RunnableParallel`（并行扇出）+ `with_fallbacks`（容灾降级）组合流转图。
  2. LCEL vs `@chain` Python 函数 vs LangGraph 的复杂度适用边界图。
- **必配代码实验**：
  - 搭建一条**“并行双视角分析 + 容灾降级管道”**：输入一段技术文本，用 `RunnableParallel` 并发生成「核心摘要」和「潜在风险清单」，再汇总给终审节点，配置 `with_retry` + `with_fallbacks`，并演示 `batch(max_concurrency=3)` 与 `astream_events` 实时监听内部节点输出。
- **避坑专栏**：把 50 行带 `if/else` 和循环的逻辑强行写成嵌套三层的 `RunnableLambda` 导致完全不可读不可调试、在 `RunnableLambda` 里写同步阻塞函数却拿去 `ainvoke` 拖垮事件循环、忘记 `.assign()` 导致上游字段在管道中丢失。

---

### 文件 4：`03-tools-binding-and-mcp-integration.md`（阶段 2 上：工具定义、安全参数注入与 MCP 生态接入）

- **本章定位**：系统掌握 LangChain 中定义、绑定、执行工具的全套现代最佳实践，重点讲透**生产级安全技巧 `InjectedToolArg` / `InjectedState`** 以及如何用 **`langchain-mcp-adapters`** 一键把任意 MCP Server 变成 LangChain 工具！
- **生动开场类比**：
  - 为什么不能把 `user_id`、`db_connection` 或 `api_token` 作为普通参数暴露给 LLM？就像你不会把**公司金库密码**写在给实习生的任务单上让他自己填——万一他手滑（幻觉）填成别人的 `user_id` 就越权了！
  - **`InjectedToolArg` / `InjectedState`** 就像“后台自动盖章机”：这个参数**对 LLM 的 JSON Schema 完全隐身**，由运行时代码在真正执行工具时自动安全注入！
- **逐节必须覆盖的内容**：
  - **§1 定义工具的三种现代方式**：
    - `@tool` 装饰器（`parse_docstring=True` 自动提取 Google 风格文档作为参数描述）；
    - `@tool(args_schema=MyPydanticModel)`（推荐：强类型、枚举、正则与字段说明最清晰）；
    - `StructuredTool.from_function(...)` 与 `BaseTool` 子类（适合有内部状态或同时支持同步/异步 `_run` + `_arun` 的复杂工具）。
    - `response_format="content_and_artifact"`（**隐藏神器**：把精简文字 `content` 给 LLM 看省 Token，同时把原始大对象如 DataFrame/图像/检索 Document 列表作为 `artifact` 留在程序里给下游用！）。
  - **§2 工具绑定与手动调用闭环**：
    - `llm_with_tools = model.bind_tools(tools, tool_choice=...)`（`auto` / `any` / 指定工具名 / `parallel_tool_calls`）。
    - 完整拆解 `AIMessage.tool_calls` → 执行工具 → 构造 `ToolMessage(content=..., tool_call_id=...)` → 再次调用模型的底层闭环。
  - **§3 生产级安全注入与 LangGraph `ToolNode`**：
    - `Annotated[str, InjectedToolArg]` 与 `Annotated[dict, InjectedState]`（隐藏敏感上下文、防止越权和 Token 浪费）。
    - `ToolNode(tools, handle_tool_errors=True)` 如何自动并行执行多个 `tool_calls` 并将异常优雅转为 `ToolMessage` 让模型自愈。
  - **§4 用 `langchain-mcp-adapters` 接入 MCP 生态**：
    - `MultiServerMCPClient` 同时挂载多个本地 `stdio` 与远程 `streamable_http` MCP Server；
    - `await client.get_tools()` 自动把 MCP Tools 转换为标准 LangChain `BaseTool` 列表，无缝喂给 `bind_tools` 或 LangGraph Agent！
- **必配完整协议与数据流演练**：
  - 对比展示同一个 `query_user_orders(user_id, status)` 工具在**未加 `InjectedToolArg`** 与 **加上 `InjectedToolArg`** 后发给 LLM 的 JSON Schema 差异，以及一次 `content_and_artifact` 的双轨返回数据结构。
- **必配 Mermaid 图表**：
  1. `bind_tools` → `AIMessage.tool_calls` → `ToolNode (并行执行 + 错误自愈)` → `ToolMessage` 闭环时序图。
  2. `MultiServerMCPClient` 聚合多个 MCP Server（stdio / HTTP）并桥接到 LangGraph Agent 的架构图。
- **必配代码实验**：
  - 实验 1：编写 3 个现代工具（含 `args_schema`、`InjectedToolArg` 隐藏 `user_id`、`response_format="content_and_artifact"`），手动跑通完整的 `bind_tools` + 工具分发 + `ToolMessage` 回传循环。
  - 实验 2：编写一份完整的 `MultiServerMCPClient` 接入示例代码（展示同时配置本地 `stdio` 与远程 `streamable_http` MCP Server 并绑定到 LangGraph Agent）。
- **避坑专栏**：工具 Docstring 写得含糊不清导致模型频繁填错参数、忘记设置 `handle_tool_errors=True` 导致单次工具异常直接炸毁整个图执行、把敏感 `user_id` 暴露给 LLM 引发 Prompt Injection 越权、在同步函数里直接调异步 MCP 工具引发事件循环冲突。

---

### 文件 5：`04-rag-pipeline-and-retrievers.md`（阶段 2 下：LangChain RAG 全链路与高级检索器）

- **本章定位**：把 LangChain 最经典也最容易被写烂的 RAG 模块彻底讲透——从基础索引管道，一路进阶到**混合检索（BM25+向量）、重排（Rerank）、元数据过滤与带精确引用溯源的 LCEL 问答链**。
- **生动开场类比**：
  - 把 `Document(page_content, metadata)` 比作“**带档案袋标签的活页纸**”：正文是内容，档案袋上的 `source / page / section / date` 是元数据——只存正文不留好 `metadata`，检索出来就像一堆没页码没书名的碎纸片，既没法过滤也没法溯源！
- **逐节必须覆盖的内容**：
  - **§1 索引阶段（Indexing Pipeline）核心组件**：
    - `Document` 标准对象与常用 `DocumentLoader`（Markdown / PDF / Web / 目录批量加载）。
    - **Text Splitters 切块策略对比**：`RecursiveCharacterTextSplitter`（通用首选）vs `MarkdownHeaderTextSplitter`（保留章节层级元数据！）vs 代码语法感知切分；`chunk_size` 与 `chunk_overlap` 调优法则。
    - `Embeddings` 接口与 `VectorStore` 统一操作（`add_documents`、`similarity_search_with_score`、`as_retriever`），以及**增量索引防重复（LangChain `Indexing API` / `RecordManager` 思路）**。
  - **§2 检索器（Retriever）抽象与高级检索增强**：
    - `BaseRetriever` 本质上就是一个 `Runnable[str, list[Document]]`，可直接用 `|` 拼进 LCEL！
    - 检索模式对比：`similarity` vs `mmr`（最大边际相关性：去冗余保多样性）vs `similarity_score_threshold`（相关性硬门槛防无关文档污染）。
    - **混合检索（Hybrid Search）**：结合 `BM25Retriever` + 向量 `VectorStoreRetriever` + RRF 融合（弥补向量搜不到精确术语/代码标识符的致命短板）。
    - **查询转换与精排压缩**：`MultiQueryRetriever`（多视角改写扩召回）、`ContextualCompressionRetriever` + Cross-Encoder Reranker（先粗排 Top-20 再精排 Top-4）、`SelfQueryRetriever`（自然语言自动提取元数据过滤条件）。
  - **§3 用 LCEL 构建带严格引用溯源的 RAG 链**：
    - 使用 `RunnablePassthrough.assign(context=...)` 保留检索到的 `Document` 原文与 `metadata`，结合 `with_structured_output` 强制返回 `{answer: str, citations: list[Citation]}`！
- **必配具体管道演练**：
  - 追踪一份 Markdown 技术文档经过 `MarkdownHeaderTextSplitter` → `RecursiveCharacterTextSplitter` 后，每个切块自动继承 `{"H1": ..., "H2": ..., "source": ...}` 元数据，并在检索与最终带 `[1][2]` 引用回答中的完整流转。
- **必配 Mermaid 图表**：
  1. Indexing（离线建库）与 Retrieval-Generation（在线问答：Hybrid + Rerank + Citation）双流水线全景图。
  2. 不同切块策略与检索增强组件（MMR / Hybrid / MultiQuery / Rerank）的选型对照图。
- **必配代码实验**：
  - 编写一份**端到端可运行的现代 LangChain RAG 代码**：对本地 Markdown 笔记按标题切分 → 写入轻量本地向量库（FAISS/InMemoryVectorStore）+ BM25 构建 RRF 混合检索器 → 用 LCEL + `with_structured_output` 产出带精确文件名和章节引用的结构化回答。
- **避坑专栏**：切块后忘记保留原始章节标题导致“代词悬空/背景丢失”、每次重启程序重复调用 Embedding API 烧钱且写入重复文档、不设相似度阈值把毫不相关的 Top-4 垃圾文档硬塞给模型诱导幻觉、在 RAG 链中只传拼接后的纯字符串而丢掉了 `Document` 对象导致前端无法展示引用来源。

---

### 文件 6：`05-langgraph-fundamentals-and-state-machine.md`（阶段 3 上：LangGraph 核心建模与从零手写状态机 Agent）

- **本章定位**：整套课程的**灵魂转折点**！讲透为什么现代 LangChain 生态全面转向 LangGraph，让读者彻底掌握用“有向循环图（Cyclic StateGraph）”设计可控、可调试、可扩展 Agent 的思维方式。
- **生动开场类比**：
  - 旧版 `AgentExecutor` 像一台**焊死外壳的微波炉**：你只能按“开始”，里面怎么转、卡在哪一步、想在第 3 步插一个人工审核根本拆不开；
  - **LangGraph `StateGraph`** 像一张**完全透明的工业电路板（状态机）**：
    - `State` = 电路板上的**公共总线数据**；
    - `Node` = 各个独立芯片（每个 Node 只干一件事：读当前 State → 返回要更新的局部字段字典）；
    - `Reducer`（如 `Annotated[list, add_messages]`）= **总线合并规则**（决定新数据是“覆盖旧值”还是“追加合并”）；
    - `Edge / Conditional Edge` = **导线与开关**（由确定性 Python 路由函数决定下一跳去工具节点、重试节点还是 `END`）。
- **逐节必须覆盖的内容**：
  - **§1 为什么必须用 LangGraph 取代旧版 `AgentExecutor`？**（对比表：可控性、循环与分支灵活性、持久化、流式粒度、HITL 支持）。
  - **§2 LangGraph 五大核心原语精讲**：
    1. **State Schema**：`TypedDict` / Pydantic `BaseModel` / 内置 `MessagesState`；
    2. **Reducers（重中之重）**：默认覆盖语义 vs `operator.add` vs **`add_messages`**（智能按消息 ID 合并、更新甚至配合 `RemoveMessage` 删除消息！）；
    3. **Nodes**：普通 Python 函数 `(state, config) -> partial_state_dict`，支持同步与 `async`；
    4. **Edges & Conditional Edges**：`START`、`END`、`add_edge`、`add_conditional_edges`（路由函数返回目标节点名或使用 `Command(update=..., goto=...)` 一步同时完成状态更新与跳转！）；
    5. **Compile & Execution**：`graph = builder.compile()`、可视化 `graph.get_graph().draw_mermaid()`、`recursion_limit`（全局最大步数防死循环熔断！）。
  - **§3 从零手写标准 ReAct Agent 状态机**：
    - 仅需两个核心节点：`agent_node`（调用 `llm_with_tools`）与 `tools_node`（`ToolNode`），加一条条件边 `tools_condition`（有 `tool_calls` 就跳 `tools`，否则跳 `END`）！
    - 进阶改造：如何在 ReAct 图中轻松插入一个“输入安全预检节点”或“输出格式校验+不合规自动打回重写环”？——瞬间体会 LangGraph 相比黑盒 `AgentExecutor` 的碾压级可控性！
- **必配完整状态快照推演**：
  - 展示上述手写 ReAct 图跑完一个 2 次工具调用任务时，**每经过一个 Node 后 `State["messages"]` 与 `step_count` 的完整快照演变**（Step 0 → `agent` → `tools` → `agent` → `tools` → `agent` → `END`）。
- **必配 Mermaid 图表**：
  1. 标准 ReAct `StateGraph` 结构图（`START` → `agent` ↔ `tools` → `END`）。
  2. 带“输入风控节点 + 反思校验打回环 + 步数熔断”的增强型 `StateGraph` 架构图。
- **必配代码实验**：
  - 从零手写一个完整的 `StateGraph`（含自定义 `AgentState`、`add_messages` Reducer、`step_count` 计数器、`agent_node`、`ToolNode`、条件路由与 `recursion_limit=10` 保护），并演示调用 `graph.get_graph().draw_mermaid()` 自动导出图结构！
- **避坑专栏**：忘记给 `messages` 字段加 `Annotated[list, add_messages]` 导致下一节点把所有历史消息直接覆盖清空！在 Node 里直接原地修改 `state["messages"].append(...)` 破坏不可变状态语义、忘记配置 `recursion_limit` 导致图陷入无限循环、条件边漏写映射分支导致运行时找不到目标节点。

---

### 文件 7：`06-memory-checkpointing-and-hitl.md`（阶段 3 下：持久化记忆、上下文裁剪与人在回路 HITL）

- **本章定位**：LangGraph 最具杀手级价值的工程能力——让 Agent 真正拥有**“跨轮次不丢记忆、跨会话记住用户、高危动作随时暂停等人类批准、出错还能时光倒流重放”**的生产级特性。
- **生动开场类比**：
  - **Checkpointer（检查点）** = **游戏的每回合自动存档（Superstep Snapshot）**：每走完一个图节点就存一个快照到数据库，靠 `thread_id` 区分不同玩家（不同会话）；就算服务器半夜重启，第二天也能从断点丝滑续跑！
  - **`interrupt()` + `Command(resume=...)`（HITL 人在回路）** = **银行大额转账的短信验证码弹窗**：Agent 走到“执行转账/删库”节点时主动按下暂停键把控制权交还人类，等人类点“批准 / 修改参数 / 拒绝”后再原封不动恢复执行！
  - **Time-Travel（时间旅行）** = **S/L 读档大法**：发现 Agent 第 4 步走歪了，直接回溯到第 3 步的 `checkpoint_id`，改掉状态重新分叉运行！
- **逐节必须覆盖的内容**：
  - **§1 短期会话记忆：Checkpointer 与 `thread_id`**：
    - `InMemorySaver`（开发测试）→ `SqliteSaver`（本地单机持久化）→ `PostgresSaver`（生产高并发）。
    - 调用时传入 `config={"configurable": {"thread_id": "user-42-session-1"}}` 实现天然多用户会话隔离。
  - **§2 长对话防爆：上下文裁剪与滚动摘要**：
    - `trim_messages(...)` 按精确 Token 预算保留 System Prompt + 最近 N 轮合法对话（自动保证不拆散 `AIMessage(tool_calls)` 与紧随其后的 `ToolMessage` 对！）。
    - 滚动摘要节点模式：对话超过阈值时，调用轻量模型把早期消息压缩进 `state["summary"]`，并用 `RemoveMessage(id=msg.id)` 从持久化历史中清理已摘要旧消息。
  - **§3 跨会话长期记忆：`BaseStore`（`InMemoryStore` / `PostgresStore`）**：
    - 彻底区分 **Checkpointer（单会话线程内的状态轨迹）** vs **Store（跨 `thread_id` 的用户画像、偏好与语义记忆，支持按 Namespace `(user_id, "memories")` 组织与语义向量检索）**。
  - **§4 Human-in-the-Loop（HITL 人工审批）现代范式**：
    - 现代核心 API：`langgraph.types.interrupt(payload)` 在节点内动态暂停，返回待审详情给前端；人类决策后用 `graph.invoke(Command(resume=human_decision), config)` 精确恢复执行！
    - 三种标准人工介入模式：① 批准/拒绝高危工具；② 人工修改工具参数后继续；③ 人工补充缺失信息回答 Agent 反问。
  - **§5 状态检查与时间旅行调试（Time-Travel）**：
    - `graph.get_state(config)`、`graph.get_state_history(config)`、`graph.update_state(config, ...)` 从任意历史 `checkpoint_id` 分叉重跑。
- **必配完整时序与状态演练**：
  - 展示一次**“Agent 申请执行 `delete_database_records` → `interrupt()` 暂停并落盘 Checkpoint → 前端弹窗展示参数 → 人类修改筛选条件并批准 → `Command(resume=...)` 恢复执行成功”**的完整状态与时序追踪。
- **必配 Mermaid 图表**：
  1. `Checkpointer (thread_id 短期状态)` vs `Store (namespace 跨会话长期记忆)` 双层记忆架构图。
  2. `interrupt()` 挂起 → 人类审批 → `Command(resume=...)` 恢复与 Time-Travel 分叉回放时序图。
- **必配代码实验**：
  - 编写一个完整的 **LangGraph 持久化 + HITL 审批实战 Demo**：集成 `InMemorySaver`、`trim_messages` 窗口保护、`InMemoryStore` 记住用户偏好，以及一个带 `interrupt()` 人工确认（支持批准/修改参数/拒绝）的高危操作工具节点，演示完整的暂停与 `Command(resume=...)` 恢复流程。
- **避坑专栏**：`trim_messages` 截断位置切在 `AIMessage(tool_calls)` 和 `ToolMessage` 中间导致 API 400 报错（孤儿工具消息！）、在 `interrupt()` 之前的同一节点代码里放了**有副作用的非幂等操作**（恢复时会重跑该节点从头到 `interrupt()`，必须把副作用放在 `interrupt()` 之后或独立节点！）、生产环境用 `InMemorySaver` 导致内存无限泄漏且重启丢数据。

---

### 文件 8：`07-langgraph-multi-agent-and-subgraphs.md`（阶段 4：多智能体架构、子图隔离与动态并行 Map-Reduce）

- **本章定位**：掌握用 LangGraph 编排复杂生产级系统的四大王牌模式——子图封装、Supervisor 总控、Handoff 接力与 `Send` 动态并行扇出，并亲手落地一个完整的 **Agentic RAG 图**。
- **生动开场类比**：
  - **Subgraph（子图）** = **独立核算的子公司/黑盒微模块**：主图只关心给它派什么任务、收什么精炼结论，子图内部 20 轮繁琐的试错和脏日志全部关在子图私有 State 里，**彻底避免污染主图上下文**！
  - **`Send` API（Map-Reduce）** = **临时按需招募的并行施工队**：主图不知道要调研 3 篇还是 12 篇论文，运行时根据实际列表长度动态 `Send("worker", {"item": x})` 并发派活，最后靠 Reducer 自动汇总结果！
- **逐节必须覆盖的内容**：
  - **§1 预构建组件 vs 自定义图**：
    - 何时直接用预构建 ReAct Agent 快速原型，何时手写 `StateGraph` 精确控制每条边与状态字段。
  - **§2 Subgraph（子图）与上下文隔离**：
    - 共享 State Schema 的子图直接当节点挂载 vs **不同 State Schema 的子图**（通过包装函数做输入/输出字段映射，实现完美的上下文隔离！）。
  - **§3 三大主流多智能体拓扑的 LangGraph 实现**：
    1. **Supervisor（总控-专家模式）**：中央 Supervisor 节点负责意图拆解与路由，把子任务分发给 `research_agent` / `coder_agent` / `reviewer_agent`，全部汇报回 Supervisor 汇总；
    2. **Handoff（去中心化接力移交模式）**：利用 **`Command(goto="target_agent", update=..., graph=Command.PARENT)`**，专家 Agent 在需要时直接把对话控制权移交给另一位专家（如客服售前 → 技术支持 → 退款专员）；
    3. **Orchestrator-Workers + `Send` API（动态并行 Map-Reduce）**：动态生成不定数量并行 Worker 节点并发执行，再用 `Annotated[list, operator.add]` 归约汇总写终稿。
  - **§4 综合实战架构：用 LangGraph 实现 Agentic RAG 图**：
    - 节点链路：`decide_retrieve_or_answer` → `retrieve` → `grade_documents`（相关性打分：够好就 `generate`，不够好就走 `rewrite_query` 环回重搜，最多重试 2 次防死循环！）。
- **必配架构流转推演**：
  - 展示 **Agentic RAG 图** 在“首次检索文档不相关 → 自动触发 `rewrite_query` 改写关键词 → 二次检索命中 → 生成带出处答案”的完整路径追踪。
- **必配 Mermaid 图表**：
  1. Supervisor vs Handoff（`Command(goto=...)`）vs `Send` Map-Reduce 三种 LangGraph 编排拓扑图。
  2. 完整 Agentic RAG（检索 → 文档相关性评分 → 改写重搜环 → 生成）状态机图。
- **必配代码实验**：
  - 实验 1：用 LangGraph `Send` API 编写一个**“多主题并行调研 Map-Reduce 报告生成器”**（Planner 动态产出 N 个子主题 → `Send` 并发扇出 N 个 Researcher 节点 → `operator.add` 归约 → Writer 汇总）。
  - 实验 2：编写一个完整的 **LangGraph Agentic RAG 状态机**代码（含相关性评分路由、查询改写循环与最大重试次数熔断）。
- **避坑专栏**：把所有子 Agent 的全量 `messages` 混在同一个根 State 里导致互相污染上下文爆炸、Handoff 移交时忘记传递关键上下文或陷入 A→B→A 互相踢皮球死循环、`Send` 扇出节点忘了给汇总字段配 `operator.add` Reducer 导致并发写入报错 `InvalidUpdateError`。

---

### 文件 9：`08-streaming-langsmith-evals-and-production.md`（阶段 5：流式体验、LangSmith 可观测评测与生产上线）

- **本章定位**：把本地跑通的 LangGraph Demo 真正打磨成**体验丝滑、成本透明、改动敢回归、上线扛并发**的生产级系统。
- **生动开场类比**：
  - **没有流式输出（Streaming）的 Agent** 像一个“让你盯着空白屏幕干等 25 秒、最后突然甩给你一大坨字”的客服——用户第 5 秒就以为卡死关网页了；
  - **LangSmith** 就像给你的 Agent 装上了**“CT 扫描仪（Trace）+ 自动化高考考场（Dataset & Evaluators）”**：不仅能一层层点开看清每一步到底发了什么 Prompt、花了多少毫秒和美分，还能在每次修改 Prompt 或换模型前，一键把 50 道黄金用例全跑一遍出对比报表！
- **逐节必须覆盖的内容**：
  - **§1 LangGraph 四大流式输出模式（Streaming）全解**：
    - `stream_mode="values"`（每步吐出完整 State 快照）；
    - `stream_mode="updates"`（仅吐出当前刚执行完的 Node 名称与增量更新，最适合前端展示“正在调用搜索工具...”进度条！）；
    - `stream_mode="messages"`（逐 Token 实时流式吐出 LLM 生成文本，打字机体验）；
    - `stream_mode="custom"`（配合 `get_stream_writer()` 在工具或长任务节点内部主动推送自定义进度事件，如“已处理 3/10 份文件”）；
    - 支持同时开启多模式 `stream_mode=["updates", "messages", "custom"]` 并接入 FastAPI SSE（Server-Sent Events）推送前端。
  - **§2 LangSmith 全链路可观测性（Tracing）**：
    - 环境变量零侵入开启追踪（`LANGSMITH_TRACING=true`、`LANGSMITH_PROJECT`）；
    - 用 `@traceable` 装饰普通 Python 辅助函数纳入同一条 Trace 树；
    - 实战定位三大问题：首字慢（TTFT）、某步工具输出撑爆 Input Token、某分支逻辑走错。
  - **§3 LangSmith 自动化评测体系（Datasets & Evaluators）**：
    - 构建 Golden Dataset（从线上失败 Trace 一键沉淀为测试样例）；
    - 编写三类 Evaluator：① 确定性代码校验（工具是否调用正确、字段是否合规）；② 轨迹评测（Trajectory Match）；③ LLM-as-a-Judge（结合结构化 Rubric 评分）；
    - 对比实验（Experiment A vs B）：量化评估“换模型 / 改 Prompt / 换切块参数”后的准确率、延迟与成本变化。
  - **§4 生产部署与稳定性工程清单**：
    - 异步全链路（`ainvoke`/`astream` + 异步数据库 Checkpointer）；
    - 缓存（LLM Cache / Embedding Cache）、限流（`InMemoryRateLimiter`）、超时与降级（`with_fallbacks`）；
    - 安全护栏：输入/输出校验节点、敏感信息脱敏、LangGraph Server / FastAPI 封装要点。
- **必配流式与 Trace 实例**：
  - 展示同时开启 `stream_mode=["updates", "messages"]` 时前端收到的真实事件流片段，以及一条典型 LangSmith Trace 的层级耗时与 Token 归因剖析表。
- **必配 Mermaid 图表**：
  1. LangGraph 多模式流式事件 → FastAPI SSE → 前端“思考步骤卡片 + 逐字打字机输出”数据流图。
  2. LangSmith “线上 Trace 捕获异常 → 沉淀 Dataset → 改动代码 → Evaluators 回归对比 → 发布上线”闭环图。
- **必配代码实验**：
  - 实验 1：编写一段完整的 `graph.astream(..., stream_mode=["updates", "messages", "custom"])` + FastAPI SSE 端点示例，展示如何优雅地区分“节点进度提示”和“正文打字机 Token”。
  - 实验 2：编写一份基于 `langsmith` SDK 的自动化评测脚本骨架（创建 Dataset、定义确定性轨迹 Evaluator + LLM-as-a-Judge Evaluator、运行 `evaluate()` 输出对比结果）。
- **避坑专栏**：把整个 LangGraph 的 `astream` 包装在同步 Flask 视图里导致阻塞超时、在 `stream_mode="messages"` 中没按 `metadata["langgraph_node"]` 过滤导致把内部路由节点/摘要节点的隐藏输出全吐给了用户前端！把开发测试 Trace 和生产线上 Trace 混在同一个 LangSmith Project 里污染统计指标。

---

### 文件 10：`09-cheatsheet-migration-and-interview-qa.md`（总复习：迁移速查卡、排障字典与 30 问）

- **本章定位**：日常写 LangChain/LangGraph 代码的随身速查手册、升级旧项目代码的迁移对照表，以及 AI 工程面试高分题库。
- **必须包含内容**：
  - **§1 新旧 LangChain API 迁移对照一页纸**：完整列出 12 组最常见的旧写法 vs 现代推荐写法（`LLMChain`、`SequentialChain`、`ConversationBufferMemory`、`AgentExecutor`、`initialize_agent`、`PydanticOutputParser`、`RetrievalQA`、`from langchain.chat_models` 等）。
  - **§2 LangChain / LangGraph 核心原语一页纸速查表**：按「模型与输出、LCEL 组合、工具与 MCP、RAG 检索、LangGraph 图与状态、记忆与 HITL、流式与 LangSmith」7 大类精炼总结。
  - **§3 10 大高频报错与生产翻车故障诊断字典**：
    1. `KeyError`（Prompt 中 JSON 大括号未转义）；
    2. `InvalidUpdateError`（并发节点写同一无 Reducer 字段）；
    3. `GraphRecursionError`（图陷入死循环触达 `recursion_limit`）；
    4. API 400 `tool_call_id` 不匹配（`trim_messages` 拆散工具调用对）；
    5. `interrupt()` 恢复时前面代码重复执行产生重复扣费/发邮件；
    6. `stream_mode="messages"` 把内部路由/摘要文本泄露给前端；
    7. 历史消息越跑越丢（忘加 `add_messages` Reducer）；
    8. `with_structured_output` 在特定模型上解析失败或返回 `None`；
    9. 多 Agent 互相 Handoff 踢皮球；
    10. 异步环境中混用同步工具导致事件循环卡死。
  - **§4 30 道高频深度问答（覆盖原理、工程与面试）**：每题采用「核心结论先行 + 底层机制剖析 + 现代代码/实战延伸」。
  - **§5 4 道 LangChain + LangGraph 系统架构设计母题**（每题含 Mermaid 架构图、State 定义、节点划分、Checkpointer/Store/HITL 与评测方案）：
    1. **多源企业文档 Agentic RAG 问答系统**（Hybrid + Rerank + 查询改写 + 引用溯源）；
    2. **带人工审批（HITL）与 MCP 接入的自动化研发/运维助手**；
    3. **基于 `Send` Map-Reduce + Subgraph 的多智能体深度研报生成系统**；
    4. **高并发多用户持久化聊天与 LangSmith 回归评测平台设计**。

---

## 四、双轨学习节奏规划（供学习者自选）

### 4.1 A 轨：5 周扎实全栈工程版（推荐）

| 周次 | 学习文件 | 核心目标与产出 | 必过验收关卡 |
| :---: | :--- | :--- | :--- |
| **第 1 周** | `00` + `01` | 厘清现代包架构、吃透 Messages 与 `with_structured_output` | 跑通多模型切换与强类型 Pydantic 结构化抽取（含失败重试） |
| **第 2 周** | `02` + `03` | 精通 LCEL 管道容错、`@tool`、`InjectedToolArg` 与 MCP 接入 | 写出并行降级管道 + 接入本地/远程 MCP 工具并实现错误自愈 |
| **第 3 周** | `04` + `05` | 落地 Hybrid+Rerank 溯源 RAG；跨越到 LangGraph `StateGraph` | 从零用 `StateGraph` 手写可控 ReAct Agent 并导出 Mermaid 图 |
| **第 4 周** | `06` + `07` | 攻克 Checkpointer/Store 记忆、HITL 审批与多智能体编排 | 实现 `interrupt()` 审批恢复 + `Send` 并行 Map-Reduce + Agentic RAG 图 |
| **第 5 周** | `08` + `09` | 打通多模式流式 SSE、LangSmith Trace/Eval 与全量复盘 | 跑通 FastAPI 流式接口 + LangSmith 自动化评测 + 闭卷过 30 问 |

### 4.2 B 轨：2 周紧凑速通版（适合已有 Agent 基础、快速上手 LangGraph 项目）
- **第 1 周**：`00` → `01` → `02` → `03` → `04`（核心抽象、LCEL、工具/MCP、RAG 快速拉通）
- **第 2 周**：`05` → `06` → `07` → `08` → `09`（重兵投入 LangGraph 状态机、HITL、多智能体与 LangSmith）

---

## 五、仓库集成与渲染技术规范（硬性红线）

所有生成的文件都将直接由本仓库的 **Astro 静态网站**（含 KaTeX 数学渲染、Mermaid 可放大图表、H2–H5 侧边栏目录树）构建展示，必须严格遵守：

1. **目录与文件命名**：全部放入 `topics/langchain_foundations/`，文件名严格对齐第二节表格（小写英文 + 数字前缀 + 短横线）。
2. **专题注册（`plan/tracks.json`）**：全部 11 份文件完成后，在 `plan/tracks.json` 中新增专题 `langchain-foundations`（`dir: "topics/langchain_foundations"`，`name: "LangChain 与 LangGraph 精讲"`，`shortName: "LangChain"`，`status: "active"`，`pinned: true`，`color: "sky"`，保留原有其他所有专题不变）。
3. **标题层级规范**：每篇文档仅一个 `#` 一级标题，正文清晰使用 `##`、`###`、`####`。
4. **LaTeX / KaTeX 规范**：行内公式 `$...$`，独立公式 `$$...$$` 独占段落且前后空行；普通正文涉及美元金额写 `10 美元` / `USD 10`（或转义 `\$10`），严禁未闭合 `$`。
5. **Mermaid 语法规范**：仅使用标准 `flowchart TD` / `flowchart LR` / `graph TD` / `sequenceDiagram`；**凡节点文本包含括号 `()`、方括号 `[]`、冒号 `:`、竖线 `|`、引号或 `<br/>`，节点标签必须用双引号包裹**（例如 `A["LCEL 管道 (prompt | model | parser)"]`）。
6. **严禁过时代码与占位符红线**：
   - 严禁把废弃的 `LLMChain`、`ConversationBufferMemory`、`AgentExecutor` 当作现代推荐写法（仅可在“❌ 过时写法 vs ✅ 现代写法”对比框中作为反面教材提及）；
   - 全套 11 份文件中绝不允许出现 `TODO`、`待补充`、`此处省略`、`略` 等任何偷懒内容。

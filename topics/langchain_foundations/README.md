# LangChain 与 LangGraph：从统一积木到可恢复的工程系统

> 创建于2026-12-10。课程大纲：[全量总规划](../../plan/archive/2026-12-10-langchain-foundations-plan.md)。本专题对应框架工程；[AI Agent 原理专题](../agent_foundations/README.md)对应无框架机制，两者可以交叉学习。

## 1. 先知道每块积木负责什么

如果把一次模型调用比作发动机，LangChain Core提供统一插口，provider包把不同发动机接到插口上，LCEL把工序串成管道，LangGraph管理分支、循环、状态和恢复，LangSmith记录运行与比较实验。增加组件的理由应是解决已经出现的工程问题，而不是让目录看起来更复杂。

全书围绕四根支柱：核心抽象与LCEL；工具、MCP与检索；图状态、持久化和审批；多智能体、流式与评测。学习时每出现一个新组件，都问它读取什么、返回什么、谁保存状态、失败后从哪里继续。

```mermaid
flowchart LR
  A["00 模块化生态与环境"] --> B["01 模型、消息、Prompt、结构化"]
  B --> C["02 Runnable 与 LCEL"] --> D["03 工具绑定与 MCP"]
  D --> E["04 Hybrid RAG 与引用"] --> F["05 StateGraph 状态机"]
  F --> G["06 Checkpointer、Store、HITL"] --> H["07 Subgraph、Send、Agentic RAG"]
  H --> I["08 Streaming、LangSmith、生产"] --> J["09 迁移、排障、30 问与设计"]
  J --> F
```

## 2. 学完能回答的十个核心问题

1. Core、provider包、LangGraph和LangSmith分别解决哪一层问题，为什么版本号不用相同？
2. AIMessage中的tool_calls与已经执行的ToolMessage如何通过ID关联？
3. with_structured_output保证哪些结构，哪些事实和业务规则还需验证？
4. `prompt | model | parser`每一段输入输出是什么，assign怎样保留原始字段？
5. 工具绑定、可信参数注入和MCP发现分别发生在哪里？
6. Document怎样经过切块、混合召回和重排，还能保留有效引用？
7. State、Reducer、条件边与Command如何共同决定一个ReAct循环？
8. Checkpointer、Store与interrupt各自保存什么，重启后怎样恢复？
9. Subgraph、Supervisor、Handoff与Send如何控制上下文、责任方和并行归约？
10. 怎样过滤公开流事件，并用Trace、Dataset和Evaluator判断一次改动是否可上线？

回答时应能指向本书的运行脚本、State快照或失败用例。单记住方法名不足以说明恢复、权限或数据契约已经正确。

## 3. 三十秒版本避雷：对比区中的旧名字不是推荐代码

版本号不是一条全包统一的数字线。`langchain`、`langchain-core`、provider、`langgraph`、checkpoint扩展和`langsmith`分别发布。不能把“某篇教程写v0.3”当作所有包都装0.3。以本专题实际验证的依赖清单为复现基线，升级后重跑示例。

| ❌ 历史写法，仅用于识别旧教程 | ✅ 本专题采用的路径 | 为什么迁移 |
| :--- | :--- | :--- |
| LLMChain | `prompt \| model \| parser` | 输入输出可组合、可观察 |
| ConversationBufferMemory | 图消息状态与Checkpointer | 会话状态、恢复与存档明确 |
| 旧AgentExecutor | `StateGraph`或当前`create_agent` | 可插入校验、审批与自定义路由 |
| 从旧聚合chat_models路径导入 | provider包或`init_chat_model` | 依赖和能力归属清楚 |
| 把解析器当原生约束保证 | 支持模型的`with_structured_output` | 区分文本解析、工具协议与原生Schema |

`PydanticOutputParser`仍有适用场景，并非名字出现就代表废弃；错误的是把它与原生约束解码混成同等保证。裁剪、Schema和持久化也都需要正确使用：不把“有了框架”当成可靠性已经完成。

## 4. 十一个文件与个人进度

| 文档 | 核心问题 | 前置 | 预计精读实验 | 必做产出 |
| :--- | :--- | :--- | :--- | :--- |
| [README](README.md) | 怎样安排路线 | Python | 1小时 | 选择日程、准备环境 |
| [00 生态与架构](00-langchain-architecture-and-ecosystem.md) | 包与能力在哪层 | 原生API基础 | 4小时 | 多模型统一调用与usage |
| [01 模型与结构化](01-models-messages-prompts-and-structured-output.md) | 消息怎样进入强类型结果 | 00 | 5小时 | 嵌套Schema、失败修正 |
| [02 Runnable与LCEL](02-runnable-protocol-and-lcel.md) | 管道的数据字典怎样变化 | 01 | 5小时 | 并行、重试、降级和事件 |
| [03 工具与MCP](03-tools-binding-and-mcp-integration.md) | 意图怎样变执行 | 01、02 | 6小时 | 注入参数、ToolMessage、本地MCP |
| [04 RAG管道](04-rag-pipeline-and-retrievers.md) | 文档怎样变有来源的回答 | 02、03 | 6小时 | 标题切块、混合检索、引用核验 |
| [05 图与状态机](05-langgraph-fundamentals-and-state-machine.md) | 谁决定下一节点 | 02、03 | 6小时 | 两次工具调用、完整状态快照 |
| [06 记忆与审批](06-memory-checkpointing-and-hitl.md) | 暂停后从哪里恢复 | 05 | 6小时 | Checkpoint、Store、批准/修改/拒绝 |
| [07 多智能体与子图](07-langgraph-multi-agent-and-subgraphs.md) | 隔离和并行怎样实现 | 05、06 | 6小时 | Send归约、子图映射、RAG重搜 |
| [08 流式与生产](08-streaming-langsmith-evals-and-production.md) | 怎样观测和比较系统 | 02、05—07 | 6小时 | SSE、Trace、离线与在线Eval |
| [09 速查与设计](09-cheatsheet-migration-and-interview-qa.md) | 升级与排障怎样落地 | 全部 | 5小时 | 30问、四个架构方案 |

- [ ] README：写下任务范围、依赖版本与验收标准。
- [ ] 00：能解释六层包职责，打印统一usage而不猜字段。
- [ ] 01：看到raw、parsed、parsing_error三条路径。
- [ ] 02：预测每个管道节点的输入输出类型与键。
- [ ] 03：敏感参数不暴露模型，工具结果与调用ID配对。
- [ ] 04：每个答案引用能回到原文与章节。
- [ ] 05：导出图，解释Reducer与条件边的实际行为。
- [ ] 06：三种审批决策都跑通，恢复不重复副作用。
- [ ] 07：并行结果正确归约，子图私有消息不泄漏到父图。
- [ ] 08：区分进度与正文，完成一轮可比较评测。
- [ ] 09：闭卷定位十类错误并设计有恢复路径的系统。

进度框属于读者个人记录，交付时保持未勾选。看懂代码、自己运行、制造失败并恢复，是三个不同验收层次。

## 5. 五周扎实全栈版

每周五天，每天约1.5—2小时；周末可整理失败日志，不强制新增内容。

| 周 | 第1—2天 | 第3—4天 | 第5天验收 |
| :--- | :--- | :--- | :--- |
| 1 | 00 包、版本、模型切换 | 01 Message与Schema | 结构化提取器返回有效对象并恢复一次失败 |
| 2 | 02 LCEL数据流与容错 | 03 工具、注入、MCP | 本地服务真实调用、调用ID完整配对 |
| 3 | 04 文档、混合检索、引用 | 05 图与Reducer | RAG保留来源，ReAct导出图并打印状态 |
| 4 | 06 SQLite、Store、HITL | 07 子图与Send | 三种审批、动态并行、检索改写环 |
| 5 | 08 SSE、Trace与Eval | 09 迁移和系统设计 | 可恢复应用、评测报告和失败用例 |

每次学习先手写一个数据快照再执行：输入是字符串、字典还是Message列表？节点返回全部State还是局部更新？这能把“知道某个方法名”变成可调试的数据流理解。出错时先保留异常和版本，不要立即把所有包升级或降级。

## 6. 两周速通版

| 天 | 主线 | 交付 |
| :--- | :--- | :--- |
| 1 | 00 架构与环境 | 依赖清单、模型调用 |
| 2 | 01 消息与结构化 | 提取与校验 |
| 3 | 02 LCEL | 双分支与降级 |
| 4 | 03 工具与MCP | 隐藏参数、真实本地服务 |
| 5 | 04 RAG | 带引用问答 |
| 6 | 05 StateGraph | 状态与路由 |
| 7 | 06 记忆与HITL | 挂起与恢复 |
| 8 | 07 Send与子图 | 并行归约、重搜 |
| 9 | 08 Streaming与Eval | SSE接口、本地评分 |
| 10 | 09 综合设计 | 回归集与完整方案 |

速通保留全部代码与状态验收，压缩的是扩展阅读。不要跳过工具消息配对和中断恢复语义；它们往往是“Demo能跑、线上翻车”的分界。

## 7. 原理专题怎样联动

```mermaid
flowchart TD
  A["原生Agent：while循环、消息、工具与证据"] --> B["Core/LCEL：统一接口与组合"]
  B --> C["LangGraph：状态、路由、恢复"]
  C --> D["LangSmith：记录与回归"]
  D --> E["反查原理：权限、幂等、预算、事实支持"]
```

原理专题01对应本专题03和05：同样是模型意图、宿主执行、观察回传，只是现在变成Message对象与图节点。原理专题04对应本专题06：工作记忆与持久状态仍不同。原理专题05对应本专题04和07：有检索器不等于证据充分。原理专题08对应本专题08：工具框架不会替你设计黄金集或动作授权。

默认代码以固定本地响应或确定性数据验证真实框架行为，避免把API密钥和付费模型当作学习前提。在线模型、远程MCP与LangSmith云端写入采用明确开关，参数从环境读取。教材不会把本地fixture的输出冒充真实模型能力或线上性能。所有推荐导入路径以实际安装验证为准，完整版本与验证边界写入最终报告。

---

## 延伸参考博客与官方文档（精选）

<details class="il-fold">
<summary>点击展开：5 篇权威参考资源（按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与本专题的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [LangChain 官方文档](https://python.langchain.com/docs/) | LangChain Docs | Models、Messages、LCEL Runnable 与工具绑定一手参考 |
| 必读 | [LangGraph 官方文档](https://langchain-ai.github.io/langgraph/) | LangChain Docs | 状态图、Checkpointing、HITL 与多智能体编排权威手册 |
| 选读 | [LangGraph Plan-and-Execute 教程](https://langchain-ai.github.io/langgraph/tutorials/plan-and-execute/plan-and-execute/) | LangChain Docs | Planner / Executor / Replanner 解耦实战范例 |
| 选读 | [LangSmith 官方文档](https://docs.smith.langchain.com/) | LangChain Docs | Tracing 观测、数据集回放与自动化 Evals |
| 选读 | [Model Context Protocol (MCP) 官方规范](https://modelcontextprotocol.io/specification) | MCP Spec | 理解 LangChain MCP 适配层背后的协议契约 |

</details>

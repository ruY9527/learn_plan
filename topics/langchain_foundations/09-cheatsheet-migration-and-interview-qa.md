# 09 迁移速查、故障字典、30问与四套系统设计

> [导航](README.md) · [上一章](08-streaming-langsmith-evals-and-production.md)。用本章检验四根支柱是否连起来：接口、证据、状态、恢复与评测都要有具体对象。

## 1. 十二组迁移对比区

左列仅用于识别历史写法，右列是本专题的现代路线。迁移先固定基线，再改一层，不能以import成功代替行为验收。

| ❌ 旧教程或不当用法 | ✅ 现代路线 | 不能丢的行为 |
| :--- | :--- | :--- |
| LLMChain | Prompt、模型、Parser的LCEL组合 | 输入变量、返回类型 |
| SequentialChain | LCEL或清晰Python函数 | 字典键与顺序依赖 |
| ConversationBufferMemory | MessagesState与Checkpointer | thread连续性与窗口策略 |
| 旧AgentExecutor | 当前create_agent或StateGraph | 调用、终止、失败恢复 |
| initialize_agent | 明确工具与当前Agent工厂/图 | 工具权限和预算 |
| 旧chat_models聚合导入 | provider包/初始化工厂 | provider能力和依赖 |
| RetrievalQA黑盒路线 | 显式检索、生成、引用验证 | 原Document和metadata |
| 把PydanticOutputParser当约束解码 | 支持模型的with_structured_output | Parser仍可用，保证不同 |
| 只存聊天字符串 | BaseMessage与消息Reducer | ID、工具调用配对 |
| 固定内存列表承载会话 | Checkpointer与thread_id | 重启、并发与权限 |
| 固定并行分支处理任意任务数 | Send动态扇出与Reducer | 去重、排序和全局预算 |
| 人工等候写成while轮询 | interrupt与Command(resume) | 可信审批、幂等与恢复语义 |

## 2. 七维核心原语

| 维度 | 核心对象 | 选型问题 |
| :--- | :--- | :--- |
| 模型与输出 | init_chat_model、Messages、with_structured_output | 能力支持什么，事实谁验证 |
| LCEL | Sequence、Parallel、assign、Lambda | 输入输出类型与键是否清楚 |
| 工具与MCP | tool、bind_tools、ToolNode、MCP Client | 身份谁注入，执行谁授权 |
| RAG | Document、Splitter、VectorStore、Retriever | 来源、版本、ACL是否保留 |
| 图与状态 | StateGraph、Reducer、Edge、Command | 更新、路由与终止是否完整 |
| 记忆与HITL | Checkpointer、Store、interrupt | thread、namespace、批准是否可信 |
| 流式与评测 | stream modes、traceable、evaluate | 哪些字段公开，如何比较版本 |

## 3. 十大故障诊断字典

| 故障 | 常见根因 | 抓手与修复 |
| :--- | :--- | :--- |
| Prompt KeyError | JSON花括号当变量 | 打印input_variables，转义或变量化JSON |
| InvalidUpdateError | 并行写同一普通字段 | 查同superstep写入，配置Reducer或单一owner |
| GraphRecursionError | 无终点或路由循环 | 查State变化与conditional分支，不只加步数 |
| API 400工具ID不匹配 | 孤儿ToolMessage或漏结果 | 发请求前验证所有调用与回执 |
| 中断恢复重复发信 | interrupt前非幂等副作用 | 拆节点、动作ID与持久幂等 |
| 内部路由文本出现在前端 | messages/updates未过滤 | 白名单节点与字段，测试敏感fixture |
| 历史越跑越少 | messages默认覆盖 | add_messages，只返回新增消息 |
| structured返回None | 解析失败、拒绝或能力不符 | include_raw与结束状态分层检查 |
| A/B互相移交 | owner与验收不清 | task_id、移交次数、全局预算 |
| async接口卡住 | 同步I/O或CPU任务阻塞 | 异步依赖、执行池、超时和并发监测 |

## 4. 三十道深度问答

### 1. Core与provider有什么区别？

结论：前者定义协议，后者适配具体服务。机制：统一Message/Runnable映射到厂商请求。延伸：统一invoke不代表工具、图片、Schema能力都相同，切provider要重新测。

### 2. 为什么包版本不必一致？

结论：分发独立发布。机制：兼容性由依赖约束决定，不由数字相等决定。延伸：隔离环境、pip check和锁定清单共同建立复现基线。

### 3. 何时直接用原生SDK？

结论：一次调用或极简固定流程可优先轻量实现。机制：框架收益来自复用接口、组合与恢复。延伸：依据真实复杂度升级，不为抽象而抽象。

### 4. AIMessage和AIMessageChunk区别？

结论：完整结果与增量片段。机制：流式片段可聚合，usage可能后到。延伸：不能把每块content当成完整JSON或完整工具参数立刻执行。

### 5. id与tool_call_id区别？

结论：消息身份与动作关联。机制：add_messages按消息id合并，ToolMessage用tool_call_id对应AI调用。延伸：同名工具多次并发时更不能只按名字匹配。

### 6. MessagesPlaceholder为什么要列表？

结论：它插入多条消息而非一段普通模板文本。机制：保留角色与顺序。延伸：把历史压成字符串会丢工具配对和角色边界。

### 7. partial有什么价值？

结论：预绑定稳定模板变量。机制：减少重复传参并保留剩余输入契约。延伸：动态日期应有明确更新时机，不能把旧值永久冻结后忘记。

### 8. with_structured_output保证什么？

结论：按所选机制提供结构化解析或约束。机制：原生Schema与工具协议不同，仍处理拒绝、截断和业务规则。延伸：用include_raw观察失败，不把结构合规当事实真实。

### 9. parsing_error怎样恢复？

结论：有限、分类地修正。机制：字段错误反馈约束，不支持方法改配置，永久认证停止。延伸：所有尝试都计入usage与延迟。

### 10. RunnableParallel怎样分发输入？

结论：同一上游输入交给每个分支。机制：独立执行后按键汇总。延伸：分支若依赖对方输出就应串行，而非希望字典按书写顺序执行。

### 11. assign与普通Lambda有何不同？

结论：assign保留字典并追加或覆盖字段。机制：分支读上游字典。延伸：新字段互相依赖时拆多次assign，避免误读同批新增值。

### 12. batch限制并发就不会限流吗？

结论：不会保证。机制：账户还按请求、Token、时间窗和其他进程限流。延伸：生产需要服务级共享限流与预算。

### 13. with_retry和fallback区别？

结论：重复同一实现与换备用实现。机制：前者适合暂时错误，后者要求兼容输出契约。延伸：多层重试会乘法放大，副作用不可整链盲重跑。

### 14. LCEL为何不适合硬写所有循环？

结论：状态、恢复和路由会变得难读。机制：LCEL长于组合数据流，图长于显式控制。延伸：局部复杂计算用Python函数，跨节点恢复用StateGraph。

### 15. bind_tools会执行函数吗？

结论：不会。机制：绑定定义供模型产生意图，Host再校验执行。延伸：工具选择、参数与权限都要分别验收。

### 16. InjectedToolArg如何防越权？

结论：减少模型可填写的敏感字段。机制：从调用Schema隐藏，Host注入身份。延伸：不替代后端ACL，State本身也必须可信。

### 17. content_and_artifact为什么有用？

结论：模型看摘要，程序保大对象。机制：ToolMessage携带两条数据路径。延伸：artifact不是秘密保险箱，日志和重新拼Prompt仍需管控。

### 18. MCP与ToolNode各管什么？

结论：服务发现通信与图内执行分发。机制：adapter把MCP工具变BaseTool，ToolNode运行它。延伸：transport错误和工具isError不同，按层恢复。

### 19. Document为什么要metadata？

结论：支持过滤、引用、版本与权限。机制：子块继承source/section等标签。延伸：只拼正文字符串会让后续引用和ACL难以核验。

### 20. Hybrid与Rerank解决同一问题吗？

结论：不同，前者补召回，后者改善候选顺序。机制：BM25/Dense融合后再联合评分。延伸：候选外证据无法靠重排找回。

### 21. 默认State更新是什么？

结论：普通字段按覆盖处理。机制：Reducer定义同字段合并。延伸：并行同step多写要显式归约，不能期待最后一个自动胜出。

### 22. add_messages与operator.add差别？

结论：按消息ID合并与简单拼接。机制：同ID更新，RemoveMessage删除。延伸：节点返回新增消息，避免重复全历史或意外替换。

### 23. recursion_limit限制什么？

结论：图的superstep推进。机制：不是Python栈深或工具总数。延伸：另设模型轮数、动作、Token、费用与时间预算。

### 24. Checkpointer与Store怎样配合？

结论：thread轨迹与跨thread资料互补。机制：存档保存当前运行，namespace保存记忆项。延伸：thread和namespace都是寻址，不自动鉴权。

### 25. interrupt恢复为何会重复代码？

结论：节点从头重跑。机制：到对应interrupt取得resume值，非栈快照原地续行。延伸：副作用放后或独立节点，真实执行仍需幂等。

### 26. 时间旅行能撤销支付吗？

结论：不能。机制：图状态回放不回滚外部系统。延伸：任务ID、事务状态、补偿和再次授权独立设计。

### 27. Subgraph自动隔离一切吗？

结论：不会。机制：共享Schema字段可流动，不同Schema包装映射更明确。延伸：它不是OS沙箱，文件、网络和凭证权限另设。

### 28. Send结果顺序可靠真实吗？

结论：不要当作业务顺序契约。机制：并行归约与完成顺序不同。延伸：稳定index排序、task_id去重，重放不重复计数。

### 29. SSE为什么要过滤updates和messages？

结论：两者都可能携带内部信息。机制：只公开白名单节点正文与进度字段。延伸：加入私有路由fixture断言，防泄漏回归。

### 30. LangSmith分数怎样支持上线？

结论：只在评测集、规则和版本明确时有意义。机制：结果、轨迹、rubric和人工校准互补。延伸：保留留出集与高风险门槛，平均提升不能抵消越权回归。

## 5. 四道系统设计母题

### 母题一：企业Agentic RAG

State定义为`question,tenant_id,query,documents,attempts,answer,citations`，documents保Document与版本，attempts有硬上限。入口认证绑定tenant_id，检索前后都校验ACL；Hybrid召回、RRF融合、Cross-Encoder重排后评分，缺证据改写，最多两次后拒答。生成使用结构化Citation，输出节点核对来源与支持关系。

```mermaid
flowchart TD
  U["认证问题与租户"] --> R["Hybrid+Rerank"] --> G["文档充分性评分"]
  G --> W["查询改写，最多两次"] --> R
  G --> A["结构化回答与引用"] --> V["引用、事实、权限验证"]
  G --> F["证据不足拒答"]
```

Checkpointer按会话保存未决查询，Store只写明确可复用且授权的事实，不把每次模型答案自动变记忆。只读问答通常无需逐次HITL，资料导出或外部写按授权策略处理。评测分别看召回、重排、支持率、拒答和跨租户泄漏；Trace保存索引与文档版本。恢复后索引更新时重新确认旧引用仍可访问。

### 母题二：HITL+MCP研发运维助手

State为`task_id,authenticated_actor,plan,tool_calls,proposal_digest,approval,action_receipt,result`。MCP工具目录动态选择，只读诊断与外部变更分级；变更先生成具体参数和预期diff，interrupt交给可信审批入口。Command恢复后核对摘要、资源版本与审批有效期，再用持久幂等键执行。

```mermaid
flowchart LR
  T["已认证任务"] --> D["MCP只读诊断"] --> P["具体变更提案"]
  P --> I["interrupt：审批与改参"] --> C["Command恢复并校验"]
  C --> E["幂等执行与状态查询"] --> V["结果验收与审计"]
```

Checkpointer采用生产数据库，Store保存操作手册和已确认环境事实。工具超时不等于未执行，先查action_receipt；断开浏览器也不自动取消已批准变更。评测覆盖拒绝、改参、过期审批、重复提交、MCP掉线和注入；不以模型自称管理员授权。恢复点不能放在已扣费动作之前却不记录幂等状态。

### 母题三：Send+Subgraph研报系统

父State为`question,topics,budget,responses,report,open_questions`，responses有按task_id去重的Reducer。Planner生成受限任务数，Send分派每个topic，Worker子图只接相关材料并保留private_notes，返回claims/evidence/artifact/usage。主控按原index汇总，评价器核对来源和冲突，有限打回。

```mermaid
flowchart TD
  P["Planner与总预算"] --> S["Send：N个任务"] --> W["隔离Worker子图"]
  W --> R["Reducer：ID去重与稳定排序"] --> A["Writer"] --> E["证据评价"]
  E --> A
  E --> F["报告与未决项"]
```

父图Checkpointer保存任务板，子图继承或配置存档时注意命名空间；Store保存已接受证据索引，不保存无来源猜测。文件用隔离目录，统一集成。Worker超时仍进入分母，允许部分成果并明确关键依赖未完成。评测与同预算单Agent比较，区分并行收益和额外采样预算。公开发布报告是独立动作，不默认由调研授权覆盖。

### 母题四：高并发持久会话与评测平台

State为`messages,summary,thread_version,request_id,response_status`，可信入口绑定user/thread。异步模型、工具、数据库Checkpointer贯穿I/O路径，Store按用户namespace持久记忆，缓存键包含租户和模型/数据版本。SSE只发送白名单正文，后台任务有取消与恢复策略。

```mermaid
flowchart LR
  U["认证与请求ID"] --> Q["限流、队列与幂等入口"] --> G["异步Graph"]
  G --> D["数据库Checkpoint与Store"]
  G --> S["过滤后的SSE"]
  G --> T["脱敏Trace"] --> E["Golden Dataset与evaluate"] --> R["版本比较与发布门槛"]
```

并发同一thread需串行或版本锁，不能让两个请求互相覆盖。Postgres连接池、迁移和清理明确，敏感日志受控；审批用于真实高风险动作而非每条聊天。评测保留完整成功/失败/超时样本，记录P95/P99、Token、缓存命中、正确率与越权率。回放旧State时检查图版本与Schema兼容，不把旧checkpoint直接交给任意新代码。

## 6. 可运行综合实验：在图中验证系统契约

这不是四套完整生产部署，而是一个可执行的设计验收骨架，使用真实StateGraph与结构化方案数据。每套系统都必须有恢复和验证策略，再进入可审阅报告。

```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
class ReviewState(TypedDict):
    name: str
    proposal: dict
    checks: dict
    verdict: str
def inspect_plan(s):
    required = ['state', 'nodes', 'checkpoint', 'store', 'hitl', 'evals', 'recovery']
    return {'checks': {k: bool(s['proposal'].get(k)) for k in required}}
def decide(s):
    return {'verdict': 'reviewable' if all(s['checks'].values()) else 'incomplete'}
b = StateGraph(ReviewState)
b.add_node('inspect', inspect_plan)
b.add_node('decide', decide)
b.add_edge(START, 'inspect')
b.add_edge('inspect', 'decide')
b.add_edge('decide', END)
graph = b.compile()
for name in ['rag', 'mcp_ops', 'research', 'chat_platform']:
    proposal = {'state': '显式业务字段', 'nodes': ['prepare', 'execute', 'validate'],
                'checkpoint': '按thread保存', 'store': '按用户namespace',
                'hitl': '按已知授权与动作风险处理', 'evals': '结果、轨迹与边界',
                'recovery': '查询状态与幂等动作ID'}
    result = graph.invoke({'name': name, 'proposal': proposal, 'checks': {}, 'verdict': ''})
    assert result['verdict'] == 'reviewable'
    print(result)
```

## 7. 踩坑与六道终局自测

踩坑：把兼容导入当最新推荐；只画组件不定义State；恢复等于重做所有动作；所有分数揉成一个均值；以角色数证明架构先进；线上只留成功样本。

1. **问：迁移首步是什么？** 答：固定版本、跑基线、保存真实输入输出和失败，再逐层替换。
2. **问：框架测试通过等于业务通过？** 答：不，仍需任务、证据、权限和状态验收。
3. **问：并发同thread安全吗？** 答：需要明确串行或版本控制，thread寻址不提供完整业务并发策略。
4. **问：HITL必须每次都问用户吗？** 答：按风险、策略与既有授权范围处理，缺必要授权时展示具体可审阅动作。
5. **问：Fixture为何有价值又有限？** 答：验证框架机制可重复，但不证明真实模型规划或在线服务可靠性。
6. **问：何谓学会全栈？** 答：能解释并实现消息、组合、状态、证据、恢复和评测的完整链路，并定位一条失败轨迹。

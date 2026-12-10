# 06 记忆、检查点与HITL：存档后等待，恢复时重新核对

> [导航](README.md) · [上一章](05-langgraph-fundamentals-and-state-machine.md) · [下一章](07-langgraph-multi-agent-and-subgraphs.md)。图与持久化支柱：会话连续、长期记忆和动作授权是三种不同问题。

## 1. 游戏存档与公司档案柜

Checkpointer像游戏存档，保存某条thread的状态、下一步等运行信息；Store像档案柜，按namespace保存跨thread事实。存档不会自动成为长期知识库，档案柜也不会保存每条执行路径。两者可一起用，但权限和生命周期需分别设计。

检查点主要按superstep边界保存，不是“每个并行节点各保存一份完整独立State”。并行任务的待写入信息与故障恢复还有细节；应用应依赖正式恢复语义，而非凭节点数量推算快照数量。参见[持久化说明](https://docs.langchain.com/oss/python/langgraph/persistence)。

| 后端 | 适合 | 持久性 | 工程边界 |
| :--- | :--- | :--- | :--- |
| InMemorySaver | 单进程教学与测试 | 进程内 | 重启丢失，不代替生产存储 |
| SqliteSaver | 本地单机应用 | 本地文件 | 并发写和部署拓扑有限 |
| PostgresSaver | 多实例服务 | 数据库 | 连接池、迁移、权限、备份与清理 |
| InMemoryStore | namespace与检索实验 | 进程内 | 需配置embedding才有语义检索 |
| PostgresStore等 | 跨会话长期记忆 | 数据库 | 索引、删除、租户边界与版本 |

thread_id是状态寻址键，不是认证凭证。不能让用户随便指定别人的thread_id就读取其对话；HTTP入口应把认证主体与可访问thread绑定。Store的namespace同样要来自可信身份，而非模型自由填写。

## 2. 裁剪与摘要：保持消息协议完整

trim_messages按给定counter和策略选择消息。counter可用模型计数或真实tokenizer；`approximate`是估算，不能称精确。start_on、end_on、include_system、allow_partial决定边界。**它不是任意配置下自动修复工具调用配对的通用保证**：裁剪后应检查AI调用与ToolMessage的ID集合、顺序和完成状态。

滚动摘要把早期事实存入summary，用RemoveMessage删除已经归档的旧消息。必须先保存源证据与准确ID，不能把“未通过测试”概括成“测试已处理”。摘要作为事实背景，不创造新的权限。每次节点只返回删除更新与新增摘要，交给add_messages合并。

```mermaid
flowchart LR
  T["thread_id：当前会话状态"] --> C["Checkpointer：快照与下一步"]
  U["user_id：可信身份"] --> N["namespace：用户长期记忆"] --> S["Store：put/get/search"]
  C --> G["恢复图执行"]
  S --> G
  G --> W["发送前裁剪、摘要与配对检查"]
```

## 3. interrupt不是暂停Python栈后原地继续

节点调用interrupt(payload)后，运行时将中断信息交给调用者，配合checkpointer保存。恢复使用同一thread的Command(resume=decision)。节点会从头重新运行，到对应interrupt时取得resume值，因此中断之前的非幂等副作用可能再发生。不要用宽泛try/except吞掉中断信号，也不要随意调整同节点多个interrupt的顺序。[官方中断规则](https://docs.langchain.com/oss/python/langgraph/interrupts)明确这些边界。

批准、拒绝、修改参数都应作为结构化决策。前端展示具体动作、目标、范围和风险，可信入口记录批准者、版本与有效期。模型声称“用户已经批准”不能成为resume授权。若已有明确授权，应用策略应识别其覆盖范围，而非重复弹窗。

```mermaid
sequenceDiagram
  participant G as Graph
  participant C as Checkpointer
  participant U as 可信审批入口
  participant T as 执行器
  G->>C: 保存申请与中断状态
  G->>U: interrupt：动作、参数、版本
  U->>G: 同thread的Command(resume=批准/修改/拒绝)
  G->>G: 节点重跑，取得决策并再校验
  G->>T: 仅执行已授权动作，使用幂等键
  T->>G: 实际结果
  G->>C: 保存完成状态
```

## 4. 完整实验：SQLite存档、Store、三种审批与回放

独立运行，只对内存中的fixture记录演示删除，不接真实数据库。审批由固定测试决策提供，不冒充真人批准。使用SQLite检查点可关闭后重连读取；Store仍是进程内教学后端。裁剪实验用近似counter，并显式验证配对。

```python
import tempfile
from pathlib import Path
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, RemoveMessage, trim_messages
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import interrupt, Command

class State(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: str
    selected_id: int
    result: str
    summary: str

def embeddings(texts: list[str]) -> list[list[float]]:
    return [[float('简洁' in t), float('中文' in t), 1.] for t in texts]

store: BaseStore = InMemoryStore(index={'dims': 3, 'embed': embeddings})
store.put(('user-1', 'memories'), 'style', {'text': '偏好中文简洁回答'})
print('semantic search', store.search(('user-1', 'memories'), query='中文简洁', limit=1))
executions = []
def build(saver):
    def prepare(state: State):
        item = store.get((state['user_id'], 'memories'), 'style')
        return {'summary': item.value['text'] if item else '无偏好'}
    def approval(state: State):
        decision = interrupt({'action': 'delete_database_records',
                              'selected_id': state['selected_id'], 'scope': 'fixture-only'})
        if decision.get('action') == 'reject':
            return {'result': 'rejected'}
        if decision.get('action') not in ['approve', 'edit']:
            raise ValueError('无效审批决策')
        ident = decision.get('selected_id', state['selected_id'])
        if type(ident) is not int or ident not in [1, 2]:
            raise ValueError('目标超出允许fixture范围')
        # 只在interrupt之后执行；真实后端还需要持久化幂等键。
        executions.append(ident)
        return {'selected_id': ident, 'result': f'deleted-fixture-{ident}'}
    builder = StateGraph(State)
    builder.add_node('prepare', prepare)
    builder.add_node('approval', approval)
    builder.add_edge(START, 'prepare')
    builder.add_edge('prepare', 'approval')
    builder.add_edge('approval', END)
    return builder.compile(checkpointer=saver, store=store)

with tempfile.TemporaryDirectory() as folder:
    path = str(Path(folder) / 'checkpoints.sqlite')
    with SqliteSaver.from_conn_string(path) as saver:
        graph = build(saver)
        for mode, decision in [('approve', {'action': 'approve'}),
                               ('edit', {'action': 'edit', 'selected_id': 2}),
                               ('reject', {'action': 'reject'})]:
            config = {'configurable': {'thread_id': f'user-1-{mode}'}}
            state = {'messages': [HumanMessage(content='申请处理fixture记录', id='u1')],
                     'user_id': 'user-1', 'selected_id': 1, 'result': '', 'summary': ''}
            paused = graph.invoke(state, config)
            assert paused.get('__interrupt__')
            print('paused', mode, paused['__interrupt__'])
            final = graph.invoke(Command(resume=decision), config)
            print('resumed', mode, final['result'])
            assert bool(final['result'])
        config = {'configurable': {'thread_id': 'user-1-edit'}}
        snapshots = list(graph.get_state_history(config))
        print('history snapshots', len(snapshots), 'latest next', graph.get_state(config).next)
        branch = graph.update_state(config, {'summary': '人工修订摘要'}, as_node='approval')
        assert graph.get_state(branch).values['summary'] == '人工修订摘要'
    with SqliteSaver.from_conn_string(path) as restored:
        recovered = build(restored).get_state({'configurable': {'thread_id': 'user-1-edit'}})
        assert recovered.values['summary'] == '人工修订摘要'
assert executions == [1, 2]

messages = [HumanMessage(content='旧问', id='h1'),
    AIMessage(content='', id='a1', tool_calls=[{'name': 'add', 'args': {'a': 1, 'b': 2},
                                            'id': 'c1', 'type': 'tool_call'}]),
    ToolMessage(content='3', tool_call_id='c1', id='t1'),
    HumanMessage(content='新问题', id='h2')]
window = trim_messages(messages, max_tokens=1000, token_counter='approximate',
                       strategy='last', start_on='human', allow_partial=False)
calls = {c['id'] for m in window if isinstance(m, AIMessage) for c in m.tool_calls}
receipts = {m.tool_call_id for m in window if isinstance(m, ToolMessage)}
assert calls == receipts
compacted = add_messages(messages, [RemoveMessage(id=m.id) for m in messages[:3]])
assert len(compacted) == 1 and compacted[0].id == 'h2'
print('trim pair check and RemoveMessage passed')
# 内存后端同样可用于上述build，适合不要求重启保存的测试。
assert build(InMemorySaver()) is not None
```

### 4.1 时间旅行不会撤销外部世界

get_state_history返回带checkpoint配置的历史。选择某快照的config继续运行可重放后续路径；update_state生成新检查点，用于修正与分叉。示例在最新完成节点后分叉摘要，不重复删除；若从审批之前重放，就可能再次到达动作，需要重新确认授权并用幂等记录防重复。

回放不是数据库事务回滚，已经发送的邮件不会自动收回。旧checkpoint与新代码Schema可能不兼容，生产需要图版本、迁移和保留策略。State里存巨大二进制对象还会显著增加存储与恢复成本，通常存引用与必要摘要。

### 4.2 生产化的两个分离

第一，模型输入窗口与持久历史分离：仅在发给模型前裁剪，不一定要删检查点审计记录；真正删除时还需处理摘要、索引与保留策略。第二，线程状态与跨线程记忆分离：某个任务的暂时失败不自动变成用户永久偏好，记忆写入应有来源、作用域和版本。

## 5. 踩坑实录与六道自测

1. **内存Saver期待重启恢复**：进程结束数据即丢失。跨进程恢复用持久后端，做关闭连接、重新打开数据库后的真实读取测试。

2. **thread_id被当认证凭证**：知道键名不等于有权访问。HTTP入口把认证主体绑定允许的thread，Store namespace也来自可信身份。

3. **interrupt前执行非幂等动作**：恢复会从节点开头再跑一次。副作用放审批之后或独立节点，外部写入仍携带幂等键和结果记录。

4. **宽泛except吞中断**：运行时的中断信号被误当业务失败，审批不再正确挂起。不要包围interrupt捕获所有异常，只处理已知业务错误。

5. **裁剪出孤儿工具消息**：仅按长度截断可能破坏调用与回执配对。保留完整调用组，发送前校验ID集合、顺序和未完成状态。

6. **以为时间旅行撤销外部世界**：读取旧checkpoint只改变图状态，不会自动退款或撤回已发消息。重放隔离副作用，必要时执行有记录的业务补偿。

1. **问：Checkpointer和Store区别？** 答：前者保存thread运行状态，后者保存应用定义的跨thread资料。
2. **问：恢复从节点哪开始？** 答：节点重新执行，到对应interrupt取得resume值，前面的代码可能重复。
3. **问：trim保证工具对永远正确吗？** 答：取决于策略和输入，应用仍要检查配对及边界。
4. **问：修改审批参数后能直接执行？** 答：还需类型、范围、权限与版本校验，不能信任任意resume字典。
5. **问：时间旅行会回滚删除吗？** 答：不会，外部状态需独立幂等与补偿设计。
6. **问：namespace能自动鉴权吗？** 答：不能，必须由可信入口限定用户可访问的namespace。

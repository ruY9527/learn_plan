# 05 StateGraph：把循环拆成可检查的状态与路由

> [导航](README.md) · [上一章](04-rag-pipeline-and-retrievers.md) · [下一章](06-memory-checkpointing-and-hitl.md)。图与状态支柱：不是所有应用都必须用图，但需要显式循环与恢复时，图让控制点看得见。

## 1. 共享病历本和装订规则

State像沿工位传递的病历本；Node读取当前病历并返回局部更新；Reducer决定新页覆盖、追加还是按ID修订；Edge决定下一工位。类比的边界是：节点不能随意原地改共享列表，更新应通过返回值交给运行时合并。

❌ **历史对比区**：旧AgentExecutor把常见循环封装起来，插入特殊校验与审批往往不直观。✅ **现代选择**：普通原型可用当前create_agent，复杂业务用StateGraph明确State、节点和条件。不是所有旧执行器都完全不可调试，也不是每个两步任务都需要图。

## 2. 五种核心原语

### 2.1 State Schema与Reducer

TypedDict说明字段结构，不自动执行所有运行时业务校验；Pydantic可以验证更多约束但有成本与边界。MessagesState提供带消息Reducer的基础状态。State应保存未来步骤需要的事实和标识，而非把所有中间大对象一直塞进去。

默认Reducer通常覆盖旧值。`Annotated[list, operator.add]`做列表拼接；`Annotated[list, add_messages]`按消息ID合并，新ID追加，同ID更新，并识别RemoveMessage。重复提交整段历史会重复或替换不符合预期的内容，节点通常只返回新增消息。

| 字段类型 | 合并语义 | 合适用途 | 风险 |
| :--- | :--- | :--- | :--- |
| 普通标量 | 覆盖 | 当前查询、状态标志 | 并行多写可能冲突 |
| list+operator.add | 追加 | 独立Worker结果 | 重跑重复项、顺序不应盲信 |
| messages+add_messages | 按ID合并 | 对话与工具轨迹 | ID冲突会更新旧消息 |
| 自定义Reducer | 业务定义 | 去重、按版本合并 | 需满足并发与重放要求 |

### 2.2 Node、Edge与Command

Node通常形如`(state, config)->partial_update`，也可async。普通Edge是固定后继，conditional edge由路由函数选择；START/END是入口出口标识。Command(update=...,goto=...)把更新与路由合在一个返回值里，但不会自动取消节点已有固定边；同时配置两种路由时可能触发额外执行。

compile验证图结构并绑定checkpointer等运行参数，之后才能invoke/stream。recursion_limit限制运行中的superstep推进，不是Python递归深度，也不等于工具调用总数。多个并行节点可能位于同一superstep，准确语义见[Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)。

```mermaid
flowchart LR
  S["START"] --> A["agent：读取消息并决策"]
  A --> T["tools：执行调用并返回观察"]
  T --> A
  A --> E["END：合法最终输出"]
```

## 3. 两次工具调用的完整快照

任务先算2+3，再将结果加7。定义step_count为模型决策次数，初始0；工具节点不增加它。这个计数和图superstep不同，避免用同一个数字混淆两种预算。

| 位置 | step_count | messages按顺序包含的完整业务内容 |
| :--- | :--- | :--- |
| 初始 | 0 | Human：先算2+3，再加7 |
| agent1 | 1 | 前述Human；AI c1：add(a=2,b=3) |
| tools1 | 1 | 前两条；Tool c1：5 |
| agent2 | 2 | 前三条；AI c2：add(a=5,b=7) |
| tools2 | 2 | 前四条；Tool c2：12 |
| agent3 | 3 | 前五条；AI：total=12 |
| END | 3 | 与agent3相同，最终结果来自两个观察 |

每次只追加一条新消息，不把Tool结果覆盖成唯一历史。若第一次工具失败，第二次决策应看到明确错误再修正；不要根据预设步骤数假装拿到了结果。

## 4. 把安全预检与输出校验插入循环

预检是可信代码的输入/权限检查，不是让模型自己决定是否越权。输出validator检查格式、证据或业务约束；失败时返回修正反馈并计数，超过预算停止。任何模型自评“通过”不能替代实际检查。

```mermaid
flowchart TD
  S["START"] --> P["precheck：目标与范围"] --> A["agent"]
  A --> T["ToolNode：执行合法工具"] --> A
  A --> V["validator：格式与结果核验"]
  V --> A
  V --> E["END"]
  A --> B["预算不足：明确停止"]
```

## 5. 完整实战：State、Reducer、工具循环与打回

独立运行。Fixture模型使用BaseChatModel与bind_tools，真实ToolNode执行加法；第一次最终文本故意不满足verified前缀，validator打回一次。recursion_limit=10限制图运行，step_count另限模型轮数。代码打印每一步完整State消息，导出可复查图结构。

```python
from pathlib import Path
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, RemoveMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    step_count: int
    valid: bool
    corrections: int

@tool
def add(a: int, b: int) -> str:
    '''两个整数相加，只读。'''
    return str(a + b)

class DecisionFixture(BaseChatModel):
    @property
    def _llm_type(self):
        return 'decision-fixture'
    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools, **kwargs)
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        receipts = [m for m in messages if isinstance(m, ToolMessage)]
        if len(receipts) < 2:
            args = {'a': 2, 'b': 3} if not receipts else {'a': int(receipts[-1].content), 'b': 7}
            msg = AIMessage(content='', tool_calls=[{'name': 'add', 'args': args,
                    'id': f'c{len(receipts)+1}', 'type': 'tool_call'}])
        else:
            corrected = any(isinstance(m, HumanMessage) and 'verified' in m.content for m in messages)
            msg = AIMessage(content=('verified:' if corrected else 'total=')+receipts[-1].content)
        return ChatResult(generations=[ChatGeneration(message=msg)])

bound = DecisionFixture().bind_tools([add])
def precheck(state: AgentState) -> dict:
    if 'delete' in str(state['messages'][0].content).lower():
        raise PermissionError('本例只允许计算任务')
    return {'valid': False}
def agent(state: AgentState) -> dict:
    if state['step_count'] >= 5:
        raise RuntimeError('模型轮数预算耗尽')
    reply = bound.invoke(state['messages'])
    return {'messages': [reply], 'step_count': state['step_count'] + 1}
def route(state: AgentState) -> str:
    return 'tools' if state['messages'][-1].tool_calls else 'validate'
def validate(state: AgentState) -> dict:
    ok = state['messages'][-1].content == 'verified:12'
    if ok:
        return {'valid': True}
    if state['corrections'] >= 1:
        raise ValueError('输出修正失败')
    return {'messages': [HumanMessage(content='结果必须以verified:开头，并使用工具观察的值。')],
            'corrections': state['corrections'] + 1, 'valid': False}

builder = StateGraph(AgentState)
builder.add_node('precheck', precheck)
builder.add_node('agent', agent)
builder.add_node('tools', ToolNode([add], handle_tool_errors=True))
builder.add_node('validate', validate)
builder.add_edge(START, 'precheck')
builder.add_edge('precheck', 'agent')
builder.add_conditional_edges('agent', route, {'tools': 'tools', 'validate': 'validate'})
builder.add_edge('tools', 'agent')
builder.add_conditional_edges('validate', lambda s: 'end' if s['valid'] else 'retry',
                              {'end': END, 'retry': 'agent'})
graph = builder.compile()
initial = {'messages': [HumanMessage(content='先算2+3，再加7。', id='request')],
           'step_count': 0, 'corrections': 0, 'valid': False}
last = None
for state in graph.stream(initial, config={'recursion_limit': 10}, stream_mode='values'):
    last = state
    print({'step_count': state['step_count'], 'corrections': state['corrections'],
           'valid': state['valid'], 'messages': [m.model_dump() for m in state['messages']]})
assert last['valid'] and last['step_count'] == 4
Path('react-graph.mmd').write_text(graph.get_graph().draw_mermaid(), encoding='utf-8')
print('draw_mermaid exported')
history = [HumanMessage(content='旧内容', id='m1')]
history = add_messages(history, [HumanMessage(content='修订内容', id='m1')])
assert len(history) == 1 and history[0].content == '修订内容'
history = add_messages(history, [RemoveMessage(id='m1')])
assert history == []
```

### 5.1 为什么不原地append

运行时依靠返回更新和Reducer跟踪变化、处理并发与存档。直接修改state中的共享列表，可能让代码在单线程看似正确，却使重放与并行边界难以推断。节点返回新增消息，运行时统一合并；这也方便用固定旧State测试单个节点。

### 5.2 预算和错误的层次

recursion_limit触发GraphRecursionError表示图未在允许superstep内收敛，先查路由和停止条件，不要立即改成巨大数。模型轮数、工具动作数、Token、费用、时间都需要自己的预算。一个节点可能调用多个工具，甚至嵌套子图，不能把图步数当作一切资源的上限。

compile通过只证明结构足够构建，不证明业务一定结束、状态字段一定有值、外部工具一定成功。为每条conditional分支准备测试，尤其无工具调用、工具错误、校验失败和预算耗尽路径。

## 6. 踩坑实录与六道自测

1. **messages使用默认覆盖**：新节点返回一条消息后整段历史消失。声明add_messages，节点只返回增量，测试同ID更新和新ID追加。

2. **原地append共享列表**：并发与恢复时更新来源不清。节点返回局部更新而不修改输入State，把归约交给运行时。

3. **并发写普通标量**：多个同superstep节点写同键可触发InvalidUpdateError。改成独立字段、明确Reducer或串行依赖，不能随便取最后写入。

4. **固定边与Command路由叠加**：Command不会取消已有固定边。检查每节点所有出边，用draw_mermaid和执行轨迹确认实际后继。

5. **没有退出与预算**：条件边只在agent/tools间互跳，工具错误会放大循环。分别限制模型轮数、工具预算与recursion_limit，并返回明确停止原因。

6. **把superstep当工具计数**：并行节点可在同一步，模型也可一次发多个调用。State中单独记录业务计数，不按图步数推算成本。

1. **问：StateGraph节点返回全部State吗？** 答：通常返回局部更新，运行时按Reducer合并。
2. **问：add_messages只是append吗？** 答：不是，它按ID更新、追加并处理删除。
3. **问：两个并行节点能写同一普通字段吗？** 答：通常会冲突，需Reducer或重新设计归属。
4. **问：Command.goto会移除固定边吗？** 答：不会，混用时需明确所有后继。
5. **问：10个superstep等于10次工具吗？** 答：不等，节点、并行和动作粒度不同。
6. **问：为什么第一次最终答案被打回？** 答：数字正确但格式契约未过，validator提出具体反馈后有限修正。

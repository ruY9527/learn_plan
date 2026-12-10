# 03 工具、隐藏参数与MCP：模型选择动作，宿主掌管身份

> [导航](README.md) · [上一章](02-runnable-protocol-and-lcel.md) · [下一章](04-rag-pipeline-and-retrievers.md)。工具与协议支柱：把清楚的能力契约接入模型，同时保留可信执行边界。

## 1. 调料标签和员工门禁不是同一张卡

工具Schema像调料瓶标签，告诉模型参数单位和用途；用户身份像门禁卡，应由登录系统提供。让模型自由填写user_id，再相信它不会越权，相当于让访客自己写一张通行证。隐藏参数可以减少模型控制面，却仍需服务端权限检查。

`@tool`从函数、注解和docstring构造BaseTool；args_schema用Pydantic显式约束字段。StructuredTool.from_function适合已有函数与自定义说明，BaseTool子类适合管理内部状态或同步/异步实现。不要为了包装一个普通函数就先写大类。

| 机制 | 模型可见 | Host负责 | 边界 |
| :--- | :--- | :--- | :--- |
| 普通参数 | 名称、类型、描述 | 校验并执行 | 不能把模型输入当已授权资源 |
| `InjectedToolArg` | 从工具调用Schema隐藏 | 显式注入可信值 | 手动分发不会凭注解自动取登录用户 |
| `InjectedState` | 隐藏状态参数 | ToolNode从图State注入 | State里的身份也需来自可信入口 |
| content_and_artifact | 精简content进入模型 | artifact保留大对象 | artifact不是加密或独立权限系统 |

### 1.1 Schema对比

未注入工具公开`{"status":"string","user_id":"string"}`；加入InjectedToolArg后，模型调用Schema只含status。但工具执行所需的完整input_schema仍可能包含user_id。调试应看tool_call_schema或convert_to_openai_tool的结果，而不是只看完整参数模型后误以为隐藏无效。

## 2. bind_tools不会替你运行函数

`model.bind_tools(tools)`返回绑定工具定义的可调用对象。tool_choice通常可选auto、any或指定工具，支持范围由provider决定；强制工具模式也要在结束前解除或切换，否则模型可能一直调用。parallel_tool_calls限制模型一次产生并行意图，不等于所有工具可以安全并行执行。

```mermaid
sequenceDiagram
  participant A as 应用
  participant M as 绑定工具的模型
  participant H as Host或ToolNode
  participant T as 工具实现
  A->>M: 合法消息历史与工具Schema
  M->>H: AIMessage.tool_calls
  H->>H: 参数、身份、权限与预算
  H->>T: 执行或并发独立动作
  T->>H: content、artifact或错误
  H->>M: 对应ID的ToolMessage
  M->>A: 下一调用或最终答案
```

ToolNode能执行调用并生成ToolMessage，也支持状态注入。handle_tool_errors=True可将受支持的执行错误返回给模型；它不是网络、进程、取消和所有内部故障都会被吞掉的承诺。错误回传应有修复信息，永久认证失败或未知副作用不能无限重试。

❌ **历史路线对比**：把工具交给旧AgentExecutor后忽视中间消息和身份来源。✅ **现代写法**：明确bind、校验、分发、配对，或在StateGraph里使用ToolNode并保留控制节点。

## 3. 完整实验一：三个工具与手动闭环

本地模型仅产生固定调用，实际使用Core绑定协议、工具Schema、校验与ToolMessage。不执行真实订单查询，数据为fixture。关键身份由Host注入而不是模型生成。

```python
import json
from typing import Annotated, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool, InjectedToolArg, StructuredTool
from langgraph.prebuilt import ToolNode, InjectedState
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

class AddArgs(BaseModel):
    a: int = Field(description='第一个整数')
    b: int = Field(description='第二个整数')

@tool(args_schema=AddArgs)
def add(a: int, b: int) -> str:
    '''对两个整数求和，只读。'''
    return str(a + b)

@tool
def orders(status: Literal['open', 'closed'],
           user_id: Annotated[str, InjectedToolArg]) -> str:
    '''读取已登录用户的订单摘要，身份由Host注入。'''
    if user_id != 'user-safe':
        raise PermissionError('未授权身份')
    return json.dumps({'user_id': user_id, 'status': status, 'count': 2})

@tool(response_format='content_and_artifact')
def report(topic: str) -> tuple[str, dict]:
    '''返回简短结论与程序侧完整证据。'''
    return f'{topic}有两条记录', {'topic': topic, 'rows': [{'id': 1}, {'id': 2}]}

class ToolFixture(BaseChatModel):
    @property
    def _llm_type(self):
        return 'tool-fixture'
    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools, **kwargs)
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        count = sum(isinstance(m, ToolMessage) for m in messages)
        actions = [('add', {'a': 2, 'b': 3}),
                   ('orders', {'status': 'open'}), ('report', {'topic': '订单'})]
        if count < len(actions):
            name, args = actions[count]
            msg = AIMessage(content='', tool_calls=[{'id': f'call-{count}',
                            'name': name, 'args': args, 'type': 'tool_call'}])
        else:
            msg = AIMessage(content='求和为5；当前用户有2条open订单，报告已生成。')
        return ChatResult(generations=[ChatGeneration(message=msg)])

print('full input schema', orders.get_input_schema().model_json_schema())
print('model tool schema', orders.tool_call_schema.model_json_schema())
assert 'user_id' not in orders.tool_call_schema.model_json_schema()['properties']
tools = {t.name: t for t in [add, orders, report]}
model = ToolFixture().bind_tools(list(tools.values()), tool_choice='auto')
messages = [HumanMessage(content='求2+3，查询我的open订单并生成报告。')]
for step in range(5):
    reply = model.invoke(messages)
    messages.append(reply)
    if not reply.tool_calls:
        break
    for call in reply.tool_calls:
        args = dict(call['args'])
        if call['name'] == 'orders':
            args['user_id'] = 'user-safe'  # 覆盖不可信输入，来自认证上下文
        result = tools[call['name']].invoke({**call, 'args': args})
        assert isinstance(result, ToolMessage) and result.tool_call_id == call['id']
        print('tool content', result.content, 'artifact', result.artifact)
        messages.append(result)
else:
    raise RuntimeError('工具循环超步数')
assert len([m for m in messages if isinstance(m, ToolMessage)]) == 3
print('final', messages[-1].content)

@tool
def state_orders(status: str, state: Annotated[dict, InjectedState]) -> str:
    '''演示ToolNode从图状态注入已认证身份。'''
    return f'{state["user_id"]}:{status}'

node = ToolNode([state_orders, add], handle_tool_errors=True)
state = {'user_id': 'user-safe', 'messages': [AIMessage(content='', tool_calls=[
    {'name': 'state_orders', 'args': {'status': 'open'}, 'id': 's1', 'type': 'tool_call'},
    {'name': 'add', 'args': {'a': 'bad', 'b': 3}, 'id': 's2', 'type': 'tool_call'}])]}
class ToolState(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: str
builder = StateGraph(ToolState)
builder.add_node('tools', node)
builder.add_edge(START, 'tools')
builder.add_edge('tools', END)
out = builder.compile().invoke(state)
assert out['messages'][-2].content == 'user-safe:open'
assert out['messages'][-1].status == 'error'
print('ToolNode', [m.model_dump() for m in out['messages']])
```

状态轨迹为Human→AI(add)→Tool(5)→AI(orders)→Tool(count=2)→AI(report)→Tool(content+artifact)→AI(final)。artifact保持在程序对象中，只有content作为标准模型可见内容；如果应用把artifact重新拼进Prompt，它仍会消耗Token。隐藏不代表永远不会被应用暴露。

## 4. MCP适配器：工具发现与模型绑定之间的桥

MCP Client与Server协商能力、发现工具、执行请求；adapter把MCP工具转换成BaseTool。Function Calling仍是模型向Host表达意图的协议，两者互补。当前适配器连接参数的HTTP传输名使用`http`，服务端运行名可能是`streamable-http`，不能把两个API字符串凭感觉统一替换。

```mermaid
flowchart LR
  S["本地 stdio MCP Server"] --> C["MultiServerMCPClient"]
  H["远程 Streamable HTTP Server"] --> C
  C --> T["get_tools：BaseTool 列表"]
  T --> B["bind_tools / ToolNode"] --> G["StateGraph Agent"]
```

### 4.1 完整实验二：自带本地Server的接入脚本

保存为`mcp_lab.py`。默认启动本脚本的stdio子进程并真实调用工具，无外部服务或密钥。若另开终端执行`python mcp_lab.py --http`，可将LC_MCP_HTTP_URL设为`http://127.0.0.1:8765/mcp`，同时连接两种传输。远端URL与headers必须来自可信配置。

```python
import asyncio
import os
import sys
from pathlib import Path
from mcp.server.fastmcp import FastMCP
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode

server = FastMCP('lesson', host='127.0.0.1', port=8765)
@server.tool()
def multiply(a: int, b: int) -> int:
    '''两个整数相乘，只读。'''
    return a * b

async def client_main():
    connections = {'local': {'transport': 'stdio', 'command': sys.executable,
                    'args': [str(Path(__file__).resolve()), '--stdio']}}
    if os.getenv('LC_MCP_HTTP_URL'):
        connections['remote'] = {'transport': 'http', 'url': os.environ['LC_MCP_HTTP_URL']}
    client = MultiServerMCPClient(connections, tool_name_prefix=True)
    tools = await client.get_tools()
    print('discovered', [t.name for t in tools])
    for prefix in connections:
        selected = next(t for t in tools if t.name == f'{prefix}_multiply')
        builder = StateGraph(MessagesState)
        builder.add_node('tools', ToolNode([selected], handle_tool_errors=True))
        builder.add_edge(START, 'tools')
        builder.add_edge('tools', END)
        graph = builder.compile()
        call_id=f'mcp-{prefix}'
        call = AIMessage(content='', tool_calls=[{'name': selected.name,
            'args': {'a': 6, 'b': 7}, 'id': call_id, 'type': 'tool_call'}])
        result = await graph.ainvoke({'messages': [call]})
        receipt = result['messages'][-1]
        assert isinstance(receipt, ToolMessage) and receipt.tool_call_id == call_id
        print(prefix, 'MCP receipt', receipt.content, 'artifact', receipt.artifact)
        assert '42' in str(receipt.content)

if __name__ == '__main__':
    if '--stdio' in sys.argv:
        server.run(transport='stdio')
    elif '--http' in sys.argv:
        server.run(transport='streamable-http')
    else:
        asyncio.run(client_main())
```

stdio的stdout是协议通道，服务日志不能随意print进去。get_tools的会话与执行生命周期由适配器管理；需要连接状态的服务要按其会话API使用，而非假设每个调用都共享长期会话。工具执行isError与传输失败也不同，后者仍需处理。实际版本行为见[适配器参考](https://reference.langchain.com/python/langchain-mcp-adapters/client/MultiServerMCPClient)。

## 5. 踩坑实录与六道自测

1. **工具描述缺单位与范围**：模型可能把分钟当秒或给超大limit。Schema约束数值范围，docstring说明单位和返回语义，宿主继续验证。

2. **让模型填写可信身份**：隐藏参数只是不出现在模型Schema，不会自行认证。从会话身份覆盖user_id，服务端再次校验目标资源。

3. **只看完整schema判断模型可见字段**：输入schema和tool_call_schema用途不同。直接打印发给模型的Schema，确认注入参数不可见，再测试恶意同名输入被覆盖。

4. **同步工具内嵌套asyncio.run**：已有事件循环时会报错或阻塞。为网络工具提供真正async实现，并由ainvoke或图异步路径调用。

5. **MCP stdout混入日志**：stdio是JSON-RPC通道，普通print会污染协议。服务日志走stderr或正式日志接口，客户端区分传输错误与工具isError。

6. **失败后重复外部写**：连接断开不代表动作没有完成。为写操作传幂等键，恢复先查状态，别让handle_tool_errors掩盖不确定结果。

1. **问：InjectedToolArg会自己查登录身份吗？** 答：不会，手动Host注入可信值；ToolNode能对特定注入类型自动取State。
2. **问：绑定工具就等于执行？** 答：不是，绑定提供Schema，调用意图还需执行和结果配对。
3. **问：artifact一定不出程序吗？** 答：只是不作为工具简短content直接送模型，应用仍可能误记录或重注入。
4. **问：ToolNode能吞所有网络故障吗？** 答：不能，按版本区分可处理执行错误与传输/内部故障。
5. **问：http与streamable-http何时用？** 答：分别按适配器连接配置与服务端运行接口使用，查实际签名。
6. **问：MCP替代权限吗？** 答：不，工具发现与标准通信不等于用户有权调用全部能力。

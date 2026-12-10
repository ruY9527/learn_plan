# 02 Tool Use 与 Function Calling：把工具说明书设计成可操作界面

> [导航](README.md) · [上一章](01-agent-anatomy-and-minimal-loop.md) · [下一章](03-reasoning-planning-and-reflection.md)。行动与协议支柱：模型产生意图，宿主承担执行、校验与权限责任。

## 1. 调料瓶标签写错，厨师再聪明也会放错盐

“工具1，参数字符串”像没有单位的调料瓶。好的工具说明应让使用者知道何时调用、输入单位、边界、失败含义和副作用。这就是 ACI：给模型使用的界面。它不是把现有 API 的每个内部函数一股脑公开。

六条设计原则：职责单一但不过碎；命名直接；参数说明格式、单位、边界和示例；有限集合使用 enum；返回紧凑结构而非整页 HTML；声明幂等与可逆性。工具数量没有通用的 20 或 30 硬阈值，应从 Schema Token 占比、混淆率和选择准确率判断何时增加路由或检索。

| 设计 | 模型看到的界面 | 运行后果 |
| :--- | :--- | :--- |
| `process(data)` | 不知道处理什么 | 参数猜测与错误调用 |
| `search_notes(query, limit)` | 搜索目标、数量边界明确 | 易观察、可限流 |
| 全工具常驻 | 选择集合大、前缀长 | 成本与混淆增加 |
| 动态工具检索 | 当前任务只暴露相关能力 | 需测工具召回率，避免漏掉必要工具 |

## 2. 调用意图与执行结果是两种消息

```mermaid
sequenceDiagram
  participant U as 用户
  participant H as Host
  participant L as LLM
  participant T as Tool
  U->>H: 查询笔记
  H->>L: messages 与工具 Schema
  L->>H: assistant tool_calls 与 ID
  H->>H: 校验名称、参数、权限、预算
  H->>T: 执行合法调用
  T->>H: 结构化结果或可恢复错误
  H->>L: 配对 tool_call_id 的 tool 观察
  L->>H: 修正调用或最终答复
```

一次 assistant 可给多个 tool_calls。宿主可以并发独立只读查询，但依赖前次输出、写相同文件或共享事务的动作不可盲目并发。返回顺序可以不同，绑定依靠 ID，所有结果到齐或明确失败后再进入下一轮模型请求。

### 2.1 参数错误到修正的三轮轨迹

初始消息为 system“查笔记，limit 范围 1—5”，user“找 attention 相关笔记”。下面是每轮追加事件，按顺序附到同一 messages；数据为本章回放 fixture。

```json
[
  {"role":"assistant","content":null,"tool_calls":[{"id":"a1","type":"function","function":{"name":"search_notes","arguments":"{\"query\":\"attention\",\"limit\":99}"}}]},
  {"role":"tool","tool_call_id":"a1","content":"{\"ok\":false,\"error\":{\"code\":\"validation\",\"message\":\"limit 必须为 1—5；请缩小 limit 后重试\"}}"},
  {"role":"assistant","content":null,"tool_calls":[{"id":"a2","type":"function","function":{"name":"search_notes","arguments":"{\"query\":\"attention\",\"limit\":2}"}}]},
  {"role":"tool","tool_call_id":"a2","content":"{\"ok\":true,\"result\":[{\"id\":\"n1\",\"title\":\"attention scaling\"},{\"id\":\"n2\",\"title\":\"causal attention\"}]}"},
  {"role":"assistant","content":"找到 n1 与 n2，两条笔记分别讨论缩放与因果掩码。"}
]
```

第一轮失败不改变知识状态；第二轮得到两个真实 fixture ID；第三轮总结。预算假设初始 300 Token，第一对追加 120、第二对 150，则模型输入 300、420、570，总 1290；输出按 50、50、60 为 160。该账本展示错误修复也有成本，线上以 usage 统计。

### 2.2 建设性错误不是泄露内部堆栈

错误结果给稳定 code、可修正字段、允许边界和 retryable。不要返回密钥、完整服务器路径、数据库连接串或原始异常堆栈。校验失败可以让模型改参数；认证失败需修复凭证；写动作超时结果不明时，先查询幂等键状态，不能直接重放造成重复付款或重复提交。

```mermaid
flowchart TD
  A["调用到达"] --> V["名称、Schema、权限校验"]
  V --> E["失败：结构化错误与修复建议"]
  V --> R["执行并设置超时"]
  R --> O["成功：结构化结果与长度限制"]
  R --> T["失败：区分可重试、永久、结果未知"]
  E --> L["模型修正，受重试预算限制"]
```

## 3. 通用 ToolRegistry

独立运行，需 Pydantic v2。装饰器从类型注解建立参数模型；例子使用 async 工具，超时通过协作式取消实现。真正不可控的同步代码应放到可终止进程或执行服务里，线程超时不能保证副作用停止。

```python
import asyncio
import inspect
import json
from typing import Annotated, Any, get_type_hints
from pydantic import ConfigDict, Field, ValidationError, create_model

class ToolRegistry:
    def __init__(self, timeout: float = 1.0, max_chars: int = 500):
        self.tools: dict[str, tuple] = {}
        self.timeout, self.max_chars = timeout, max_chars
    def tool(self, fn):
        if fn.__name__ in self.tools:
            raise ValueError('工具名称重复')
        if not inspect.iscoroutinefunction(fn):
            raise TypeError('本原型仅接受可取消 async 工具')
        fields, hints = {}, get_type_hints(fn, include_extras=True)
        for name, param in inspect.signature(fn).parameters.items():
            if name not in hints:
                raise TypeError('工具参数必须有类型注解')
            default = ... if param.default is inspect.Parameter.empty else param.default
            fields[name] = (hints[name], default)
        model = create_model(fn.__name__ + 'Args',
                             __config__=ConfigDict(extra='forbid', strict=True), **fields)
        self.tools[fn.__name__] = (fn, model)
        return fn
    def schemas(self) -> list[dict]:
        return [{'type': 'function', 'function': {'name': name,
                 'description': inspect.getdoc(fn) or name,
                 'parameters': model.model_json_schema()}}
                for name, (fn, model) in self.tools.items()]
    async def execute(self, name: str, arguments: str) -> dict[str, Any]:
        if name not in self.tools:
            return {'ok': False, 'error': {'code': 'unknown_tool', 'retryable': False,
                    'message': '请选择已提供的工具名称'}}
        fn, model = self.tools[name]
        try:
            args = model.model_validate_json(arguments)
        except (ValidationError, ValueError) as err:
            return {'ok': False, 'error': {'code': 'validation', 'retryable': True,
                    'message': str(err)[:500], 'hint': '根据参数 Schema 修正后使用新 ID 重试'}}
        try:
            result = await asyncio.wait_for(fn(**args.model_dump()), timeout=self.timeout)
            raw = json.dumps(result, ensure_ascii=False)
            if len(raw) > self.max_chars:
                result = {'truncated': True, 'preview': raw[:self.max_chars],
                          'original_chars': len(raw)}
            return {'ok': True, 'result': result}
        except asyncio.TimeoutError:
            return {'ok': False, 'error': {'code': 'timeout', 'retryable': False,
                    'message': '执行超时；有副作用时先核查状态，不能盲目重放'}}
        except Exception:
            return {'ok': False, 'error': {'code': 'execution', 'retryable': False,
                    'message': '工具执行失败，查看受保护服务日志'}}
    async def dispatch(self, calls: list[dict]) -> list[dict]:
        ids = [c['id'] for c in calls]
        if len(set(ids)) != len(ids):
            raise ValueError('重复 tool_call_id')
        async def one(call):
            fn = call['function']
            result = await self.execute(fn['name'], fn['arguments'])
            return {'role': 'tool', 'tool_call_id': call['id'],
                    'content': json.dumps(result, ensure_ascii=False)}
        # 本例仅用于独立只读工具；写动作应另行序列化或事务化。
        return await asyncio.gather(*(one(c) for c in calls))

registry = ToolRegistry()
@registry.tool
async def search_notes(query: Annotated[str, Field(min_length=1, max_length=80,
                       description='笔记检索词，例如 attention')],
                       limit: Annotated[int, Field(ge=1, le=5,
                       description='返回条数，范围 1—5')] = 2) -> list[dict]:
    '''只读搜索本地笔记；可安全重复执行。'''
    notes = [{'id': 'n1', 'title': 'attention scaling'},
             {'id': 'n2', 'title': 'causal attention'}]
    return [n for n in notes if query.lower() in n['title'].lower()][:limit]

async def main():
    print(json.dumps(registry.schemas(), ensure_ascii=False))
    for i, limit in enumerate([99, 2]):
        calls = [{'id': f'a{i}', 'type': 'function', 'function': {'name': 'search_notes',
                  'arguments': json.dumps({'query': 'attention', 'limit': limit})}}]
        result = await registry.dispatch(calls)
        print(json.dumps(result, ensure_ascii=False))
        assert json.loads(result[0]['content'])['ok'] == (limit == 2)

asyncio.run(main())
```

本例先回放错误参数再回放修正，模型自动选择修正仍需在线或更大策略 fixture 验证。截断结果保留外层 JSON 合法；生产应写完整结果到对象存储并返回可授权读取的引用，而不是把被截断的 JSON 片段当作可解析结果。

## 4. 从原型到执行服务：把不变量写成契约

### 4.1 请求与结果要能重新关联

一次动作至少有任务 ID、调用 ID、工具版本、规范化参数、开始时间、结束状态和结果引用。模型调用 ID 用于 messages 配对，宿主动作 ID 用于幂等与审计，二者可以关联但不应假定所有 API 的调用 ID 天然适合长期幂等。重试生成新模型调用 ID 时，若仍是同一笔外部事务，业务幂等键应保持一致。

结果建议固定外层为 ok、data、error、metadata。成功与失败不要同时填含糊散文；错误字段包含稳定 code、可恢复性和允许的下一动作。metadata 可给原始字符数、截断标记、数据版本、来源与授权读取引用。返回“没有找到文件”时，可以提供当前允许目录内的候选名称，不能顺带泄露整个服务器目录。

### 4.2 校验应按顺序分层

先验证消息本身可解析，再检查工具名是否在当前任务暴露集合，再校验字段类型、枚举和范围，然后做业务关系检查，例如开始日期不能晚于结束日期；最后才检查主体是否有权限操作该资源。某个字段符合字符串类型，不代表它是可访问路径或合法租户 ID。权限检查不能交给模型通过自然语言回答“我有权”。

对于数值，单位必须进入名称或描述，例如 timeout_seconds 而不是 timeout，金额使用最小货币单位或明确 Decimal 规则而不是含糊浮点。对于路径，明确相对哪个根、是否允许符号链接、文件不存在的语义，以及读取大小上限。对于批量接口，定义最大批数和部分失败格式，避免一个坏条目迫使所有成功项重做。

### 4.3 并发不是一行 gather 的全部含义

两个只读搜索通常可并发，但它们可能仍共享速率限制或昂贵连接池，需要并发信号量。两个写不同本地文件的任务，若最后都更新同一个索引，也仍然共享可变状态。应把“读写集合”作为工具元数据，用依赖图或资源锁决定并发；不能只看工具名字不同就认定独立。

并发结果返回后，宿主先核对每个调用都有终态，再交给模型。某路失败但其他路成功时，应保留成功结果并返回失败详情，允许策略只重试失败部分。取消任务要记录是否真正取消成功；对非协作式外部执行，取消等待并不等于取消动作。

### 4.4 建设性自愈的边界实验

参数范围错误的期望路径是“validation→修改参数→成功”，重复同一错误三次则触发熔断。资源不存在的期望路径是“not_found→核对允许候选→使用正确 ID”，不能让模型自行创建缺失业务对象。认证失败的期望路径是停止并修复连接条件，不能通过换随机账号名称继续猜。结果未知的期望路径是状态查询，不能直接把 timeout 当未执行。

这些路径应该进入回归集。若修改工具描述后 validation 错误减少，但越权尝试增加，说明模型变得更容易行动却没有更正确。评测同时看首次调用准确率、可恢复错误成功率、无效重试数、动作数和风险拒绝的正确性，才能解释 ACI 改动的实际效果。

### 4.5 Schema 版本变化怎样保持可回放

工具参数改名、单位改变或默认值变化时，保留工具版本与旧调用记录，避免用新Schema错误解释旧Trace。若limit原本表示文档数，后来改成片段数，同一个整数2对应不同业务含义；即使JSON仍能通过类型校验，回放语义也已改变。对破坏兼容的变化可使用新工具名或版本字段，并给旧调用显式迁移规则。

测试集同时覆盖正常参数、最小最大边界、缺字段、多字段、错误类型、空集合和跨字段冲突。尤其注意布尔值在某些语言中可被当整数，严格校验应与业务预期一致。工具说明应从同一参数模型生成，避免文档写1—5、服务却允许1—100。Schema、描述、执行器和验收器保持一致，才真正形成透明接口。

## 5. 翻车与六道自测

翻车：同名工具覆盖；Schema 单位不清；吞掉异常只给 500；超时后重复外部写；并发覆盖同一文件；截断 JSON 后不告知内容不完整。

1. **问：谁执行函数？** 答：Host。LLM 只返回名称与参数意图，Host 决定授权、校验和实际执行。
2. **问：并行只靠不同 ID 就安全吗？** 答：不，ID 只关联结果；还需判断数据依赖和副作用冲突。
3. **问：strict Schema 后还需本地校验？** 答：需，服务可能不支持全部约束，业务规则和权限也不属于结构保证。
4. **问：错误应该返给模型还是直接崩溃？** 答：可恢复错误返建设性观察，致命状态安全停止，两者都受预算控制。
5. **问：线程 wait 超时是否取消付款？** 答：不，底层调用可能继续；用幂等键和结果查询处理未知状态。
6. **问：动态工具路由有什么新风险？** 答：遗漏必要工具，需对工具召回率和任务成功率做单独评测。

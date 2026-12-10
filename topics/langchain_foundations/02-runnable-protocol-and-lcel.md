# 02 Runnable与LCEL：每个接头都有输入输出契约

> [导航](README.md) · [上一章](01-models-messages-prompts-and-structured-output.md) · [下一章](03-tools-binding-and-mcp-integration.md)。核心组合支柱：把线性与简单DAG写清楚，需要持久循环时及时转向图。

## 1. 集装箱统一，不代表里面装的是同一种货

Runnable像统一集装箱吊装接口：Prompt、模型、检索器、解析器和函数都可被调用、批处理与观察。但输入输出类型仍不同。把返回字符串的组件接到需要字典的组件，统一接口不会自动猜测正确字段。

`a | b`创建顺序组合，本质是运算符重载后的RunnableSequence；输出直接成为下一个输入。字典形式的并行分支不是把上个结果按字段拆给不同节点，而是把同一个输入分别送给各分支，最后收集成字典。

## 2. 统一方法与配置边界

| 接口 | 输入输出 | 用途 | 限制 |
| :--- | :--- | :--- | :--- |
| invoke/ainvoke | 单输入→单结果 | 普通调用 | async不保证内部同步代码自动高效 |
| batch/abatch | 输入列表→结果列表 | 独立任务批处理 | max_concurrency不是全局速率限制 |
| stream/astream | 输入→输出分片 | 逐步显示 | 组件不支持增量时可能等到完整结果 |
| astream_events | 输入→嵌套运行事件 | 定位内部耗时与路径 | 事件不是最终业务状态存档 |
| RunnableConfig | tags、metadata、callbacks、configurable | 传播观察与运行选项 | 不应装秘密，字段会进入日志或Trace |

`tags`利于筛选，metadata记录任务ID和版本，callbacks接观察逻辑，configurable承载可配置项。节点里的自定义模型调用要正确传播config或使用当前上下文，避免父子Trace断裂。max_concurrency限制一组执行，但不同请求各自启动并发时，服务总量仍可能超额。

## 3. 五种组合原语

### 3.1 顺序、并行与assign

RunnableParallel对各分支扇出。RunnablePassthrough原样透传，assign要求输入是字典，在保留已有字段基础上计算新字段。多个assign同批新增字段通常读取同一个上游输入，若新字段之间有依赖，应串成两次assign，不要假设同一个assign里字段按书写顺序执行。

RunnableLambda包装普通函数；`@chain`适合写需要明确if/else和多步调用的Python函数。自定义函数里仍可调用子Runnable，保留可观察性，但不要让复杂控制流藏在多层匿名lambda里。

```mermaid
flowchart LR
  I["输入 text,id"] --> N["normalize"] --> A["assign length"]
  A --> P["RunnableParallel：同一字典扇出"]
  P --> S["summary：重试→备用"]
  P --> R["risks：规则或模型"]
  P --> O["original：透传"]
  S --> V["reviewer 汇总"]
  R --> V
  O --> V
```

### 3.2 configurable不是任意字典魔法

`configurable_alternatives`为可序列化Runnable暴露运行时备选实现；`configurable_fields`为声明的字段提供可配置入口。配置项要事先定义，仅在configurable里随意写model并不会改变一个固定模型。不同Runnable子类提供的能力也不同，不假设所有对象都支持同样配置方法。

可配置模型切换会改变能力和成本，需要在最终metadata保存选择结果。用户输入不应自由指定任意endpoint或凭证；可信配置选择提供者，业务请求仅在允许集合中选择模式。

## 4. 容错：重试和降级不是同一动作

with_retry重新执行同一组件，适合暂时性失败；with_fallbacks换实现，适合已有明确备用策略。回退不会天然“毫秒级”，它要先经历主实现的失败、超时或重试等待。重试三次再fallback可能比直接失败慢很多，超时预算应分层分配。

| 错误 | 通常动作 | 为什么 |
| :--- | :--- | :--- |
| 暂时网络或限流 | 有限退避 | 相同请求可能恢复 |
| 主provider不可用 | 备用模型或规则 | 能力与输出契约需匹配 |
| 参数不合法 | 修请求，别盲重试 | 重发同一参数无益 |
| 无证据 | 拒答或补检索 | 换模型不会创造事实 |
| 外部写结果未知 | 查事务状态 | 防重复副作用 |

把retry放在最小可安全重试的组件，而不是把“检索、付款、生成报告”整个链重跑。SDK、Runnable和网关各重试3次，最坏可能放大到27次尝试；Trace需要让重试层次可见。

## 5. 字典逐步演变：先预测再运行

以输入`{"id":"r1","text":"  需要校验引用  "}`为例：normalize输出去空白的text与id；assign增加length=6；parallel生成original、summary、risks三个键；reviewer取original里的id/length，与分支结果生成最终业务字典。中文字符len不是Token计费，length仅用来演示数据依赖。

```json
{"normalized":{"id":"r1","text":"需要校验引用"},"assigned":{"id":"r1","text":"需要校验引用","length":6},"parallel":{"original":{"id":"r1","text":"需要校验引用","length":6},"summary":"摘要：需要校验引用","risks":["检查引用是否支持论断"]},"final":{"id":"r1","length":6,"summary":"摘要：需要校验引用","risks":["检查引用是否支持论断"],"verdict":"needs_check"}}
```

这份JSON完整展示键变化，原始Document或Message若被无意转成字符串，下游就无法再取metadata或tool_calls。框架类型注解不会自动替代运行时业务断言。

## 6. 完整实验：双视角、重试、降级、batch与事件

独立运行，不联网。两个分支用确定性函数，观察真实Runnable执行与容错；模型替换示例用Core测试模型验证配置入口。

```python
import asyncio
from threading import Lock
from langchain_core.runnables import (
    RunnableLambda, RunnableParallel, RunnablePassthrough, chain, ConfigurableField)
from langchain_core.language_models.fake_chat_models import FakeListChatModel

attempts, lock = {}, Lock()
def summarize(data: dict) -> str:
    with lock:
        attempts[data['id']] = attempts.get(data['id'], 0) + 1
        count = attempts[data['id']]
    if '强制降级' in data['text'] or count == 1:
        raise RuntimeError('fixture暂时不可用')
    return '摘要：' + data['text']

summary = RunnableLambda(summarize).with_config(run_name='primary_summary')
summary = summary.with_retry(stop_after_attempt=2, wait_exponential_jitter=False,
                             retry_if_exception_type=(RuntimeError,))
summary = summary.with_fallbacks([
    RunnableLambda(lambda d: '备用摘要：' + d['text']).with_config(run_name='backup_summary')],
    exceptions_to_handle=(RuntimeError,))
normalize = RunnableLambda(lambda d: {'id': d['id'], 'text': d['text'].strip()})
enrich = normalize | RunnablePassthrough.assign(length=lambda d: len(d['text']))
parallel = RunnableParallel(original=RunnablePassthrough(), summary=summary,
    risks=RunnableLambda(lambda d: ['检查引用是否支持论断'] if '引用' in d['text'] else []))

@chain
def reviewer(data: dict) -> dict:
    return {'id': data['original']['id'], 'length': data['original']['length'],
            'summary': data['summary'], 'risks': data['risks'],
            'verdict': 'needs_check' if data['risks'] else 'ready'}

pipeline = (enrich | parallel | reviewer).with_config(run_name='dual_view')
request = {'id': 'r1', 'text': '  需要校验引用  '}
print('stage enrich', enrich.invoke(request))
print('final', pipeline.invoke(request, config={'tags': ['chapter-02'],
                                               'metadata': {'dataset': 'fixture'}}))
batch = pipeline.batch([{'id': 'r2', 'text': '普通技术文本'},
                        {'id': 'r3', 'text': '强制降级并检查引用'}],
                       config={'max_concurrency': 3})
print('batch', batch)
assert batch[1]['summary'].startswith('备用摘要')

model = FakeListChatModel(responses=['主模型']).configurable_alternatives(
    ConfigurableField(id='model'), default_key='main',
    backup=FakeListChatModel(responses=['备用模型']))
assert model.with_config(configurable={'model': 'backup'}).invoke('test').content == '备用模型'
print('configured alternative passed')

async def inspect_events():
    count = 0
    async for event in pipeline.astream_events({'id': 'r4', 'text': '引用核验'},
                                             version='v2'):
        count += 1
        if event['event'].endswith(('start', 'end')):
            print('event', event['event'], event['name'],
                  'parent_count', len(event.get('parent_ids', [])))
    assert count > 0
    print('event count', count)

asyncio.run(inspect_events())
```

事件名字和嵌套数量应以本机输出为准，不把某个固定事件数作为所有版本的通用契约。使用astream_events时，要区分运行开始/结束事件、模型分片和最终业务结果；不要把每个子链输出都直接展示给用户。

## 7. LCEL该在哪里停下

线性和简单DAG让输入输出关系清楚；复杂循环需要持久状态、条件跳转和恢复边界，继续堆嵌套字典反而让逻辑难读。普通Python函数适合局部分支，LangGraph适合跨节点可恢复循环。框架选型取决于执行语义，不取决于代码里有没有出现if。

```mermaid
flowchart TD
  A["线性与简单扇出"] --> L["LCEL"]
  B["局部复杂计算"] --> P["清晰 Python / @chain"]
  C["循环、累加状态、人工暂停、持久恢复"] --> G["LangGraph"]
  G --> S["显式 State、Reducer、条件路由"]
```

❌ **历史路线对比**：靠SequentialChain和隐式内存处理所有任务。✅ **现代路线**：简单管道用LCEL，控制流升级成StateGraph。迁移时保持业务输入输出契约，先验证行为再替换实现。

## 8. 踩坑实录与六道自测

1. **assign接到字符串后面**：它需要字典而非任意输入。先画出每个接头的类型，用RunnableLambda包装为业务字典，再追加字段。

2. **同次assign读取刚新增的键**：并列字段通常看到同一上游输入，不按声明顺序依赖。把相互依赖字段拆成连续两次assign并打印中间快照。

3. **普通Lambda阻断流式体验**：函数等待完整输入后才返回，后面的stream不能倒推上游分片。将增量变换实现为支持流的组件，测首个内容到达时间。

4. **一切异常都重试**：认证、类型和缺证据不会靠重复请求恢复。分类异常，只重试最小安全组件；外部写入先查幂等结果。

5. **fallback返回另一种业务类型**：主路径是Pydantic对象而备用是字符串，会把失败推迟到下游。共享输出契约，并对主失败后的备用路径单独验收。

6. **max_concurrency当共享限流器**：多个请求和进程会各开自己的并发。将账户配额、每秒请求与Token预算放到共享入口，记录等待和429。

1. **问：parallel每个分支得到什么？** 答：同一个上游输入，而非仅对应字典字段。
2. **问：assign能覆盖已有字段吗？** 答：可以返回同名新值，需明确是否意图覆盖；它不等于只增加绝不改变。
3. **问：retry与fallback差别？** 答：重跑同一实现与换备用实现，预算与副作用边界不同。
4. **问：为何不能整条含付款链重试？** 答：已成功副作用可能重复，应用需拆边界和幂等键。
5. **问：astream_events是Checkpointer吗？** 答：不是，事件观察不等于可恢复状态存档。
6. **问：何时换图？** 答：需要循环、跨节点状态合并、持久暂停恢复时，而非单纯因为链长。

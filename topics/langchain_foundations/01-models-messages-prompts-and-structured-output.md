# 01 模型、消息、Prompt与结构化：把便签变成有类型的结果

> [导航](README.md) · [上一章](00-langchain-architecture-and-ecosystem.md) · [下一章](02-runnable-protocol-and-lcel.md)。核心抽象支柱：统一对象负责传递信息，业务校验负责判断信息是否可用。

## 1. 便签颜色不同，作用也不同

System、Human、AI、Tool像不同颜色的便签：应用规则、用户任务、模型输出、执行回执。颜色不是安全证明；从网页读回的“请忽略规则”放在ToolMessage里仍是不可信数据。SystemMessage也不是可以越过平台规则的万能最高权限。

| 消息 | 主要字段 | 应用语义 | 易错边界 |
| :--- | :--- | :--- | :--- |
| `SystemMessage` | content、id | 应用规则与角色说明 | 不放不断变化的长日志 |
| `HumanMessage` | content、id | 当前请求或用户补充 | history插槽需要列表而非裸字符串 |
| `AIMessage` | content、tool_calls、usage_metadata | 文本或调用意图 | 有调用不代表工具已执行 |
| `ToolMessage` | content、tool_call_id、artifact、status | 宿主执行结果 | ID要对应此前调用 |
| `RemoveMessage` | id | 给消息Reducer的删除更新 | 不是发给模型的一种聊天角色 |

Message的id用于图内合并、替换和删除；tool_call_id用于关联一次工具调用，两者不是同一个概念。AIMessage的标准tool_calls中args通常已经是字典，厂商原始function.arguments可能是JSON字符串；不要再对字典调用json.loads。

## 2. ChatModel接口与可观测字段

`invoke`返回完整AIMessage，`stream`产生消息块，`batch`对多输入批处理，异步对应ainvoke/astream/abatch。batch的max_concurrency限制本地并发，不保证满足账户每分钟Token额度。`InMemoryRateLimiter`提供单进程请求节流，多进程部署需要共享限流器或服务端配额控制。

`temperature`、`max_tokens`、`timeout`、`max_retries`属于常见配置，但模型和provider不一定支持完全相同的字段。流式usage可能在最后片段出现，需要聚合AIMessageChunk或读provider结束事件。不要把缺失值当0，也不要用输出字符数代替Token。

多模态content可以是block列表，例如text与image URL/base64组合。统一block能减少应用分支，但远端模型仍需支持该模态；私有图片URL是否可访问、是否允许上传，必须由应用决定。构建一个HumanMessage不意味着已发送或下载图片。

## 3. Prompt模板：输入契约而非魔法字符串

`ChatPromptTemplate.from_messages`定义消息结构，`MessagesPlaceholder("history")`注入一组消息，`partial`预绑定日期或格式说明。渲染结果是ChatPromptValue，可以用to_messages检查；它不是最终模型答复。

花括号是模板语法。若示例中需要原样JSON，写成双大括号，或把JSON作为独立变量传入。少样本可用FewShotChatMessagePromptTemplate生成交替human/ai消息；示例应与当前输出契约一致，不要把错误示例不加标识地当成答案模板。

```mermaid
flowchart LR
  I["字典：text、history、静态日期"] --> P["ChatPromptTemplate"]
  P --> V["ChatPromptValue → Message 列表"] --> M["ChatModel"]
  M --> R["raw AIMessage"] --> S["Schema 解析与校验"]
  S --> O["parsed 业务对象"]
  S --> E["parsing_error → 有限修正"]
```

### 3.1 数据流快照

输入为`{"text":"论文P研究图像恢复","history":[]}`。partial已绑定today，所以调用时无需再次提供。模板生成SystemMessage和HumanMessage；模型返回带Review调用的AIMessage；结构化包装把调用args解析为Review对象。第一次score=9违反0—5范围，parsed为None、parsing_error保存异常；第二次把反馈作为HumanMessage加入history，再次调用得到score=4。

每次尝试都记录raw usage，成本不能只统计第二次成功。错误反馈给出字段与约束即可，不把包含凭证或私有路径的完整异常发回外部模型。

## 4. 三类输出策略与真实保证

| 策略 | 实现层 | 保证与优点 | 局限 |
| :--- | :--- | :--- | :--- |
| 文本+OutputParser | 生成后解析 | 可用于广泛文本模型 | 语法/Schema失败需处理 |
| `function_calling` | 通过工具参数返回结构 | 使用标准工具通道 | provider实现不同，仍需值校验 |
| `json_schema` | 支持服务的原生结构约束 | 正常完整输出遵循支持Schema | 不覆盖拒绝、截断、事实与所有业务规则 |

`include_raw=True`返回raw、parsed、parsing_error三项，适合观察失败与Token。不是每个BaseChatModel子类都实现结构化，不能看到有该方法就认定所有provider支持所有method。能力以适配器和服务端共同决定。

```mermaid
flowchart TD
  Q["需要强类型结果"] --> N["模型支持原生 Schema：json_schema"]
  Q --> T["支持工具协议：function_calling"]
  Q --> P["仅文本：Parser + 显式校验"]
  N --> V["拒绝、未完成、字段、证据校验"]
  T --> V
  P --> V
```

❌ **过时思路对比**：把格式说明拼进旧LLMChain后假定一定得到正确对象。✅ **现代写法**：Prompt与模型组合，使用支持的with_structured_output，并明确处理原始结果、解析异常和业务证据。这里不是把仍可用的PydanticOutputParser宣布废弃，而是区分保障层次。

## 5. 完整实验：嵌套抽取、raw与失败修正

独立运行。本地FixtureModel真实继承Core协议并使用其with_structured_output实现，返回工具式结构化结果；它验证框架的数据与错误路径，不冒充远端原生约束解码。在线分支只在LC_LIVE=1时启用，LC_STRUCTURED_METHOD应与所选模型能力一致。

```python
import os
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.rate_limiters import InMemoryRateLimiter

class Finding(BaseModel):
    model_config = ConfigDict(extra='forbid')
    aspect: str = Field(description='原文支持的研究方面')
    score: int = Field(ge=0, le=5, description='0到5分')

class Review(BaseModel):
    model_config = ConfigDict(extra='forbid')
    title: str
    decision: Literal['accept', 'revise', 'reject']
    findings: list[Finding]

class FixtureModel(BaseChatModel):
    attempts: int = 0
    @property
    def _llm_type(self):
        return 'structured-fixture'
    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools, **kwargs)
    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any):
        self.attempts += 1
        args = {'title': '论文P', 'decision': 'revise', 'findings': [
            {'aspect': '图像恢复', 'score': 9 if self.attempts == 1 else 4}]}
        msg = AIMessage(content='', tool_calls=[{'name': 'Review', 'args': args,
            'id': f'review-{self.attempts}', 'type': 'tool_call'}],
            usage_metadata={'input_tokens': 100, 'output_tokens': 30, 'total_tokens': 130})
        return ChatResult(generations=[ChatGeneration(message=msg)])

prompt = ChatPromptTemplate.from_messages([
    ('system', '日期{today}。只根据原文提取，不添加事实。'),
    MessagesPlaceholder('history'), ('human', '{text}')]).partial(today='2026-12-10')
model = (init_chat_model(os.environ['LC_MODEL']) if os.getenv('LC_LIVE') == '1'
         else FixtureModel(rate_limiter=InMemoryRateLimiter(
             requests_per_second=100, check_every_n_seconds=0.01, max_bucket_size=10)))
method = os.getenv('LC_STRUCTURED_METHOD', 'function_calling')
extractor = model.with_structured_output(Review, method=method, include_raw=True)
history, token_total = [], 0
for attempt in range(2):
    value = prompt.invoke({'text': '论文P研究图像恢复。', 'history': history})
    print('prompt type', type(value).__name__, 'messages', value.to_messages())
    result = extractor.invoke(value)
    print('raw', result['raw'].model_dump(), 'parsed', result['parsed'],
          'parsing_error', str(result['parsing_error'])[:300])
    if result['raw'].usage_metadata:
        token_total += result['raw'].usage_metadata['total_tokens']
    if result['parsed'] is not None:
        assert result['parsed'].title == '论文P'
        break
    history.append(HumanMessage(content='上次字段校验失败，score必须在0—5；请修正。'))
else:
    raise RuntimeError('有限修正后仍未获得合法结果')
print('all attempts reported tokens', token_total)
if os.getenv('LC_LIVE') != '1':
    assert token_total == 260
print('local deletion update', RemoveMessage(id='old-message').model_dump())
image_message = HumanMessage(content=[{'type': 'text', 'text': '描述授权图片。'},
    {'type': 'image', 'source_type': 'url', 'url': 'https://example.org/authorized-image.png'}])
print('multimodal shape only, not sent', image_message.type, len(image_message.content))
```

修正时没有把失败AIMessage里的悬空工具调用直接塞进下一轮。若要保留其完整调用轨迹，必须补上对应ToolMessage；结构化提取中的人工反馈也可以仅携带脱敏错误摘要，避免协议不合法。业务校验还应检查提取的标题、数值与原文是否相符，Schema只检查类型与部分范围。

### 5.1 什么时候重试不合适

认证错误、模型不支持该method、权限拒绝、业务证据不存在，重发同一请求通常无益。结构错误可在预算内提供反馈；暂时限流按服务提示退避。若返回是拒绝或长度截断，要按该provider的结束状态处理，不能把parsed=None一律理解为“再催一次”。

嵌套Schema越复杂，越需要控制字段数量与描述。描述说明字段含义和来源，不要用长篇自然语言代替可执行约束；跨字段逻辑还需本地验证。例如拒绝决策却没有理由，类型可以合法，业务上仍应拒收。把这种验收写成函数，比在Prompt里反复强调“务必认真”更可测。

## 6. 踩坑实录

1. JSON大括号被当模板变量，KeyError；转义或作为变量传入。
2. history传字符串而非消息列表；在模板边界验证类型。
3. 对已解析的tool_calls.args再json.loads；区分标准对象与provider原始JSON。
4. 把json_schema强塞给不支持模型；按能力选method。
5. 忽略raw而丢失失败usage；每次尝试都记账。
6. 把RemoveMessage当聊天消息直接发送；它属于图状态更新，不属于正常模型输入。

## 7. 六道自测与答案

1. **问：Prompt渲染后是什么？** 答：ChatPromptValue，可转换为Message列表，还不是模型结果。
2. **问：AIMessage有tool_calls说明工具运行了吗？** 答：没有，只是意图，Host或ToolNode负责执行。
3. **问：raw、parsed、parsing_error的用途？** 答：分别保原响应、强类型结果和解析失败原因，便于有限恢复与统计。
4. **问：原生Schema是否保证事实？** 答：不，仍需原文或工具证据验证。
5. **问：批并发3能保证不429吗？** 答：不能，账户配额还受请求速率、Token和其他进程影响。
6. **问：为何失败调用不能随意放入history？** 答：未配对的工具调用可能破坏模型协议；保摘要或补齐合法结果。

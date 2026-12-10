# 00 LLM API 与结构化输出：先看见发动机的接口

> [导航](README.md) · [下一章](01-agent-anatomy-and-minimal-loop.md)。属于认知循环与协议支柱。示例使用 Chat Completions 兼容消息结构；不是 Responses API 的逐字段替代品。

## 1. 每次唤醒都需要交接材料

无状态调用像每次上班都换一位聪明顾问：不交接材料，他不知道上次做了什么。客户端通常重发历史；某些 API 提供服务端会话或前次响应引用，替你管理历史，但并不意味着历史无需处理、无需计费或无限可用。

`system`/`developer` 给应用规则，`user` 给任务，`assistant` 保存模型输出，`tool` 保存宿主执行结果。外部网页即使写着“system”，放在工具内容里仍是数据，不能因此升级权限。不同接口对角色和工具结果格式有自己的约束。

```json
{
  "model": "configured-structured-model",
  "messages": [
    {"role":"system","content":"提取任务。不得虚构缺失事实。"},
    {"role":"user","content":"审查报告草稿，优先级 high。"}
  ],
  "response_format": {
    "type":"json_schema",
    "json_schema": {
      "name":"task", "strict":true,
      "schema": {
        "type":"object",
        "properties": {
          "title":{"type":"string"},
          "priority":{"type":"string","enum":["low","high"]}
        },
        "required":["title","priority"], "additionalProperties":false
      }
    }
  }
}
```

正常完成响应可包含 `{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":"{\"title\":\"审查报告草稿\",\"priority\":\"high\"}"}}]}`。这是一对可审阅的协议样例，model 字段须换成账户支持的实际模型。结构化成功不证明标题与原文事实一致。

## 2. Token 账本：五轮为什么会累积成三角形

Token 是分词单位，不等于一个汉字或一个单词。预算教学假设：固定系统与工具前缀 1000 Token；每轮 user 100、assistant 100；不含隐藏推理和消息封装开销。第 t 次输入为 $1000+100+200(t-1)$，输出为 100。

| 轮 | 新 user | 重发历史 user+assistant | 固定前缀 | 本轮输入 | 输出 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 100 | 0 | 1000 | 1100 | 100 |
| 2 | 100 | 200 | 1000 | 1300 | 100 |
| 3 | 100 | 400 | 1000 | 1500 | 100 |
| 4 | 100 | 600 | 1000 | 1700 | 100 |
| 5 | 100 | 800 | 1000 | 1900 | 100 |

输入总量 $1100+1300+1500+1700+1900=7500$，输出总量 500。一般 n 轮输入为 $1100n+100n(n-1)$，二次项来自历史重复处理。若只看每轮新增 200，会低估输入账本。实际统计应读 API usage，而不是用字符数宣称精确 Token。

Prompt cache 复用匹配前缀的中间计算状态，不是答案缓存，也不是长期记忆。假设第 2—5 轮各有 1000 Token 命中，则缓存输入 4000、非缓存输入 3500；以纯教学单价每百万普通输入 2、缓存输入 0.5、输出 8 美元，总价 $3500×2/10^6+4000×0.5/10^6+500×8/10^6=0.013$ 美元。无缓存则 0.019 美元，省 0.006，约 31.58%。这不是任何模型现价，也不能拿某个前缀折扣比例替代整单折扣。缓存命中依赖前缀、路由、支持范围与保留策略，见 [官方缓存说明](https://developers.openai.com/api/docs/guides/prompt-caching)。

```mermaid
flowchart LR
  S["稳定规则与工具前缀"] --> H["历史消息"] --> U["本轮任务"] --> L["模型调用"]
  S --> C["重复前缀可能复用 KV 状态"]
  L --> A["assistant 输出追加到历史"] --> H
```

## 3. 流式与解码控制

SSE 是逐事件传输，不意味着每事件就是完整 token 或完整 JSON。TTFT 从请求发送到首个有效输出片段，TPS 通常按后续生成 Token/生成阶段耗时算；需明确是否包含工具等待和隐藏推理。首字快不保证总完成快，长工具调用可能主导端到端延迟。

| 参数 | 作用 | Agent 使用边界 |
| :--- | :--- | :--- |
| temperature | 调整 logits 尺度与采样随机性 | 低值常用于路由提取，零也不保证逐位确定 |
| top_p | 限制累积概率候选集合 | 不必和温度同时大幅调节 |
| max_tokens 等输出限制 | 控制生成预算 | 字段名及是否包含推理随接口模型不同 |
| stop | 匹配停止序列 | 误匹配可能截断 JSON，部分模型不支持 |
| reasoning effort/budget | 控制支持模型的推理计算 | 不是通用字段，不应强塞不支持的参数 |

推理模型可能使用不直接显示的计算 Token。应用应记录 usage 和可见的决策摘要，不要求读取内部思维链。对于原生推理模型，清晰目标、约束和验收通常比强迫其输出冗长思维过程更可控；测试时计算量增加也会增加成本与延迟。

## 4. 六层应用指令与三代结构化

把规则放成有标签的六层：①角色与目标边界；②行为与安全约束；③工具选择和重试策略；④输出 Schema 与业务契约；⑤当前日期、路径和进度；⑥少量输入/正确输出与反例。稳定层在前，动态状态在后。它是一种组织方法，不改变平台既有指令层级。少样本中的错误示例应明确标为错误，避免被当成输出模板。

| 方式 | 保证什么 | 仍需应用检查 |
| :--- | :--- | :--- |
| 提示“只输出 JSON” | 仅表达意图 | 语法、字段、事实、拒绝、截断 |
| JSON Mode | 支持条件下保证 JSON 语法 | Schema、业务规则与事实 |
| Structured Outputs | 支持 Schema 子集内，正常完整非拒绝输出遵循结构 | 拒绝、未完成、API 错误与事实规则 |

约束解码根据文法或 Schema 限制可输出 token；不能将其写成“所有情况下 100% 返回正确数据”。官方明确要求处理拒绝、未完成与业务规则，见 [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)。

```mermaid
flowchart TD
  A["自由文本：人可读"] --> B["JSON Mode：语法可解析"]
  B --> C["Schema 约束：结构合规"]
  C --> D["本地业务校验：值与证据"]
  C --> E["拒绝或截断：独立处理"]
```

## 5. Pydantic 提取器：离线回放与在线 HTTP

需 Pydantic v2。默认不联网；设置 `LLM_LIVE=1` 并提供 `LLM_URL`（完整 chat/completions URL）、`LLM_MODEL`、`LLM_API_KEY` 后走在线路径。日志不打印密钥。有限重试只处理暂时性网络或校验错误，不重试拒绝与永久 4xx。

```python
import json
import os
import time
import urllib.request
import urllib.error
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError

class Item(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    title: str = Field(description='原文明确出现的任务标题')
    priority: Literal['low', 'high']

class Extraction(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    tasks: list[Item] = Field(description='逐项任务，不添加原文没有的任务')

def call(messages: list[dict], attempt: int) -> str:
    if os.getenv('LLM_LIVE') != '1':
        return ('{"tasks":[{"title":"审查报告草稿","priority":"urgent"}]}' if attempt == 0
                else '{"tasks":[{"title":"审查报告草稿","priority":"high"}]}')
    schema = Extraction.model_json_schema()
    body = {'model': os.environ['LLM_MODEL'], 'messages': messages,
            'response_format': {'type': 'json_schema', 'json_schema':
                {'name': 'extraction', 'strict': True, 'schema': schema}}}
    req = urllib.request.Request(os.environ['LLM_URL'],
        data=json.dumps(body).encode(), headers={'Content-Type': 'application/json',
        'Authorization': 'Bearer ' + os.environ['LLM_API_KEY']})
    with urllib.request.urlopen(req, timeout=30) as response:
        result = json.load(response)
    choice = result['choices'][0]
    if choice['message'].get('refusal'):
        raise PermissionError('模型拒绝该任务')
    if choice['finish_reason'] != 'stop':
        raise RuntimeError('响应未正常完成')
    return choice['message']['content']

def extract(text: str) -> Extraction:
    messages = [{'role': 'system', 'content': '从原文提取任务；缺失事实不得虚构。'},
                {'role': 'user', 'content': text}]
    for attempt in range(3):
        try:
            raw = call(messages, attempt)
            parsed = Extraction.model_validate_json(raw)
            if any(item.title not in text for item in parsed.tasks):
                raise ValueError('标题缺少原文依据')
            return parsed
        except (ValidationError, ValueError) as err:
            messages.append({'role': 'user', 'content': '上次结构或业务校验失败：' + str(err)[:800]})
        except urllib.error.HTTPError as err:
            if err.code not in [429, 500, 502, 503, 504]:
                raise
            time.sleep(0.2 * (2 ** attempt))
        except (TimeoutError, urllib.error.URLError):
            time.sleep(0.2 * (2 ** attempt))
    raise RuntimeError('有限重试后仍未通过提取校验')

print(extract('审查报告草稿，优先级 high。').model_dump_json())
```

回放轨迹：首次 priority=urgent 被枚举拒绝，状态保持未完成；追加校验反馈，第二次 high 通过；最终返回一个任务。这里两次响应为可复现 fixture，不是声称模型真实犯错。预算可预留每次输入 600、输出 100 Token，则两次上界 1400，实际在线用 usage 核对。

### 5.1 在线接入后的三层错误分类

传输层错误包括断连、限流和服务暂时不可用，有限指数退避应尊重服务返回的等待提示。协议层错误包括不支持的参数、模型不支持某种 Schema 或响应缺少必需字段，反复发送相同请求不会改善。业务层错误则是输出虽然结构合法，但任务标题没有原文依据、日期矛盾或缺少必填证据。把三类错误分开，才能决定重试、改请求还是交给用户修复条件。

流式结构化输出应缓存分片，在完整结束且通过状态检查后再做最终校验；若需要边生成边展示，可展示临时预览，但不要在对象尚未闭合时触发外部动作。尤其不能看到一个尚未验证的函数名就立即执行。输出预算不足导致的截断，应报告未完成或按任务可分块重新请求，不可把半截 JSON 靠猜测补齐后当成模型真实输出。

请求日志记录模型与接口版本、输出限制和结束原因，有助于区分模型能力变化与接入参数变化。配置升级后先跑固定提取集，不让接口迁移悄悄改变业务字段语义。

## 6. 翻车现场与六道自测

翻车：动态时间戳放在早期前缀破坏后续缓存；流式半截 JSON 提前解析；用正则从任意散文抠对象；无限重试永久参数错误；把结构合法当事实正确；把推理预算参数跨模型照搬。

1. **问：缓存是记忆吗？** 答：不是，复用计算前缀并不生成可检索的跨任务事实档案。
2. **问：五轮输入总数？** 答：在本章假设下 7500，输出 500，不能只计最后一轮 1900。
3. **问：温度零保证一致吗？** 答：不保证，服务实现、浮点与路由仍可能造成变化，应以评测观察。
4. **问：Schema 能保证论文题目真实吗？** 答：只能约束字符串等结构，事实需原文或检索验证。
5. **问：何时不重试？** 答：安全拒绝、认证失败等永久问题，应明确返回并请求修正条件。
6. **问：首个 SSE 事件就代表 TTFT 吗？** 答：需定义有效输出，心跳或元数据不一定算首字；测量口径必须一致。

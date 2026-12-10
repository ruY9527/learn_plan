# 01 Agent 解剖学与最小循环：观察反馈后再决定下一步

> [导航](README.md) · [上一章](00-llm-api-and-structured-outputs.md) · [下一章](02-tool-use-and-function-calling.md)。认知循环是本章支柱：给模型工具不等于已经形成可靠的自主系统。

## 1. 问路、流水线和自行办事

问路人只提供建议；固定流水线按规定顺序执行；Agent 根据当前观察决定是否再查询、换工具或交付。自治是一条光谱：单次 Prompt → Prompt Chaining → 带路由的 Workflow → 动态 Agent。更高自治意味着更大的路径空间，也意味着更高测试成本。

| 方案 | 路径由谁决定 | 优势 | 延迟、成本与边界 |
| :--- | :--- | :--- | :--- |
| 确定性代码 | 程序 | 可测试、可预测 | 规则已知时优先 |
| 单次 LLM | 单次生成 | 提取与改写简单 | 不做外部闭环 |
| Workflow | 程序与有限路由 | 控制明确 | 固定步骤多时合适 |
| Agent | 模型与宿主共同控制 | 适应未知反馈 | 多轮费用、漂移与终止风险 |

先从最简单可行系统开始，再以任务需要增加复杂度，是 [Anthropic 的工程建议](https://www.anthropic.com/research/building-effective-agents)。不要把这种选型原则理解为动态 Agent 永远不值得用；探索性任务的反馈结构事先未知时，它恰有价值。

```mermaid
flowchart LR
  P["Prompt：一次回答"] --> C["Chaining：固定步骤"]
  C --> W["Workflow：条件路由"] --> A["Agent：动态行动"]
  A --> M["多 Agent：隔离与并行，额外协调成本"]
```

## 2. 四个器官与四种停止出口

Brain 是策略模型，决定行动意图；Perception 是用户输入、工具结果与环境状态；Action 是宿主提供的可执行能力；Memory/State 保存当前轨迹和持久事实。模型不是直接执行者：任何函数调用必须经过宿主检查和分发。

循环开始前固定目标与成功标准，每轮把 assistant 原始工具调用追加到 messages，再执行并为每个 ID 写入 tool 结果。没有工具调用的回复可以结束，但宿主仍需检查是否满足任务契约。模型说“完成”不能替代文件存在、测试通过或数据状态验证。

四种出口：①合法最终答复并通过验收；②最大步数；③费用/Token/时间预算；④安全拦截或等待人工输入。异常结束应保留已完成事实、未完成项与恢复条件，不能伪装成功。

```mermaid
flowchart TD
  S["目标、messages、工具与预算"] --> L["调用模型"]
  L --> F["无工具调用：验收后答复"]
  L --> T["有调用：校验与执行"]
  T --> O["追加配对 tool 观察"] --> B["检查步数、费用、时间"]
  B --> L
  B --> E["超限：明确报告未完成"]
  T --> H["高风险或缺条件：挂起"]
```

## 3. 查最近三个 Python 文件：三轮完整轨迹

以下目录与行数是教学 fixture：`app.py=10`、`utils.py=20`、`test_app.py=30`，修改顺序已固定；并未读取用户真实项目。初始 M0 只有两条消息：system“查询目录，只读”，user“列出最近修改的三个 Python 文件并统计总行数”。每轮输入是上一轮 M 加上本轮新事件，代码可原样保存以下 JSON 作为回放。

```json
[
  {"role":"system","content":"查询目录，只读；按观察作答。"},
  {"role":"user","content":"列出最近修改的三个 Python 文件并统计总行数。"},
  {"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"list_files","arguments":"{\"limit\":3,\"suffix\":\".py\"}"}}]},
  {"role":"tool","tool_call_id":"c1","content":"{\"files\":[\"app.py\",\"utils.py\",\"test_app.py\"],\"order\":\"mtime_desc\"}"},
  {"role":"assistant","content":null,"tool_calls":[{"id":"c2","type":"function","function":{"name":"count_lines","arguments":"{\"paths\":[\"app.py\",\"utils.py\",\"test_app.py\"]}"}}]},
  {"role":"tool","tool_call_id":"c2","content":"{\"counts\":{\"app.py\":10,\"utils.py\":20,\"test_app.py\":30},\"total\":60}"},
  {"role":"assistant","content":"最近三个文件为 app.py、utils.py、test_app.py，总计 60 行。"}
]
```

M1 为前四条，M2 为前六条，M3 为全部七条，没有隐藏的历史删除。预算演算若前缀与任务 200 Token、每对调用/观察各增加 100，则三次模型输入为 200、300、400，总输入 900；三次输出各按 50 预算，总输出 150。真实 tokenizer 会产生不同数字。状态从“尚未找到路径”→“路径已知”→“行数已验证”→“最终交付”。

## 4. 零框架三工具循环

独立运行默认走本地脚本模型，验证消息闭环而非真实模型规划能力。`AGENT_LIVE=1` 切换到兼容 HTTP 服务，需 `LLM_URL/LLM_MODEL/LLM_API_KEY`。工具只有安全算术、当前时间和受限笔记读取；不执行任意代码。

```python
import ast
import json
import os
import operator
import time
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv}
def calculator(expression: str) -> float:
    if len(expression) > 120:
        raise ValueError('表达式过长')
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError('只允许数值与加减乘除')
    return visit(ast.parse(expression, mode='eval').body)

def get_current_time() -> str:
    return datetime.now(timezone.utc).isoformat()

def llm(messages: list[dict], schemas: list[dict], step: int) -> dict:
    if os.getenv('AGENT_LIVE') != '1':
        actions = [('read_local_note', {'name': 'task.txt'}),
                   ('calculator', {'expression': '12+30'}), ('get_current_time', {})]
        if step >= len(actions):
            observations = [json.loads(m['content']) for m in messages if m['role'] == 'tool']
            return {'role': 'assistant', 'content': json.dumps(observations, ensure_ascii=False)}
        name, args = actions[step]
        return {'role': 'assistant', 'content': None, 'tool_calls': [{'id': f'c{step}',
                'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}]}
    body = {'model': os.environ['LLM_MODEL'], 'messages': messages, 'tools': schemas}
    req = urllib.request.Request(os.environ['LLM_URL'], data=json.dumps(body).encode(),
          headers={'Content-Type': 'application/json',
                   'Authorization': 'Bearer ' + os.environ['LLM_API_KEY']})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.load(response)['choices'][0]['message']

def run(root: Path, max_steps: int = 6, max_chars: int = 20000) -> str:
    root = root.resolve()
    def read_local_note(name: str) -> str:
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('笔记路径不存在或越界')
        return path.read_text(encoding='utf-8')[:1000]
    tools = {'calculator': calculator, 'get_current_time': get_current_time,
             'read_local_note': read_local_note}
    fields = {'calculator': {'expression': {'type': 'string'}},
              'get_current_time': {}, 'read_local_note': {'name': {'type': 'string'}}}
    schemas = [{'type': 'function', 'function': {'name': name, 'description': name,
                'parameters': {'type': 'object', 'properties': props,
                               'required': list(props), 'additionalProperties': False}}}
               for name, props in fields.items()]
    messages = [{'role': 'system', 'content': '只用已提供工具；结果来自观察。'},
                {'role': 'user', 'content': '读取 task.txt，计算总数并记录 UTC 时间。'}]
    start = time.monotonic()
    for step in range(max_steps):
        if len(json.dumps(messages)) > max_chars or time.monotonic() - start > 60:
            raise RuntimeError('上下文字符预算或时间预算耗尽，任务未完成')
        answer = llm(messages, schemas, step)
        messages.append(answer)
        calls = answer.get('tool_calls') or []
        if not calls:
            if not answer.get('content'):
                raise RuntimeError('空最终答复')
            print(json.dumps(messages, ensure_ascii=False, indent=2))
            return answer['content']
        for call in calls:
            try:
                fn = call['function']
                result = tools[fn['name']](**json.loads(fn['arguments']))
                observation = {'ok': True, 'result': result}
            except (ValueError, TypeError, KeyError, OSError, ZeroDivisionError) as err:
                observation = {'ok': False, 'error': str(err)[:300]}
            messages.append({'role': 'tool', 'tool_call_id': call['id'],
                             'content': json.dumps(observation, ensure_ascii=False)})
            print(f'\033[36mstep={step} tool={call["function"]["name"]}\033[0m')
    raise RuntimeError('max_steps 耗尽，任务未完成')

with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    (root / 'task.txt').write_text('计算 12+30。', encoding='utf-8')
    print('final:', run(root))
```

字符上限不是精确 Token 或费用上限；在线生产需要从 usage 累加成本并在调用前预留最坏预算。时间检查也不强制终止已开始的工具，真实执行层还要给每个动作超时。下一章把这些边界进一步封装。

最小循环应把“模型轮数”和“工具动作数”分开计量：一轮可能产生三个并行工具，max_steps=6 并不代表最多六个动作。若工具会产生费用或写入，必须另设动作上限并在执行前预留预算。最终答复也要进入轨迹，便于以后确认模型当时看到了哪些结果、哪些失败没有解决。

## 5. 翻车与六道自测

翻车：无限 while 烧预算；缺 assistant 调用消息导致协议错误；未配对所有并行结果；未经检查执行模型拼出的函数名；路径拼接越界；把模型宣称完成当成客观验收。

1. **问：Agent 必须多智能体吗？** 答：不，单模型加动态工具循环已经可构成 Agent。
2. **问：固定三步 ETL 该用 Agent 吗？** 答：优先确定性代码或 Workflow，除非有实际未知决策需要模型处理。
3. **问：只有 tool 消息够吗？** 答：不够，需对应 assistant 的 tool_calls，ID 与结果一一配对。
4. **问：最终答复没有工具调用就算成功？** 答：只是模型结束意图，宿主还要检验任务要求。
5. **问：达到步数上限后应输出什么？** 答：已验证成果、未完成项和原因，不能把中断伪装为成功。
6. **问：回放通过证明线上可靠？** 答：只证明宿主机制在固定输入上的行为，模型路由、服务错误和安全攻击需另测。

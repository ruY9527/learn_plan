# 04 上下文工程与记忆：给工作台安排文件，而不是堆满文件

> [导航](README.md) · [上一章](03-reasoning-planning-and-reflection.md) · [下一章](05-rag-and-agentic-retrieval.md)。上下文与记忆支柱：控制每轮模型可见材料，保留可恢复证据。

## 1. 桌面大，不代表找得到那张验收单

Context window 像桌面，外部文件像档案柜。桌面再大，塞满旧日志也会增加寻找关键内容的困难。Lost in the Middle 是部分任务与模型中中间证据利用较弱的观察，Context Rot 指长而杂的上下文可能降低表现；不能把所有问题都归因于 $O(N^2)$。平方项描述注意力计算成本，信息利用还取决于训练、位置、内容冲突和任务。

| 策略 | 具体操作 | 收益 | 新风险 |
| :--- | :--- | :--- | :--- |
| Write | 长结果写文件/状态，只返回引用与摘要 | 节约桌面空间 | 引用丢失、权限与持久化问题 |
| Select | 按当前任务挑记忆、工具、证据 | 降低无关噪声 | 漏召回必要信息 |
| Compress | 提取事实、约束、未决项与下一步 | 降低重复历史 | 摘要误写、数值和否定丢失 |
| Isolate | 子任务独立上下文，仅回传契约 | 减少交叉污染 | 交接失真与协调成本 |

这些方法与工具设计共同工作，见 [Anthropic 上下文工程文章](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)。摘要必须有来源，不能凭一句“已验证”替代原始测试输出。

```mermaid
flowchart LR
  D["档案柜：原始文档与日志"] --> S["Select：当前相关片段"] --> C["上下文工作台"]
  C --> W["Write：长结果外存"] --> D
  C --> P["Compress：事实与未决项"] --> C
  C --> I["Isolate：独立子任务"] --> R["结构化交接"] --> C
```

## 2. 十二轮 18000→1800 的压缩演练

下面是预算模拟，每轮原始历史 1500 Token，合计 18000；不是声称下面短表本身有 18000 Token。目标是保留完成当前任务必需信息，把完整原文外存，不能把有损摘要称为信息论无损。

| 轮 | 原始内容 | 必须保留的事实或引用 |
| :--- | :--- | :--- |
| 1 | 需求与目录清单 | 目标：修复分页；只改工作副本 |
| 2 | app.py 全文件 | `src/app.py`，入口 `list_items` |
| 3 | SQL 查询日志 | cursor 使用 last_id，不是页码 |
| 4 | 大段测试输出 | `tests/test_page.py::test_empty` 失败 |
| 5 | 第一次修改 | 变更 ID patch-1；空列表分支 |
| 6 | 重复环境日志 | Python 环境标识 env-7 |
| 7 | 新测试失败 | 边界 `limit=0`，应报参数错误 |
| 8 | 文档检索 | `docs/api.md#pagination`：limit 范围 1—100 |
| 9 | 第二次修改 | patch-2 校验 limit，未部署 |
| 10 | 测试通过输出 | report-2：20 passed，命令与退出码 0 |
| 11 | diff 与讨论 | 仅两个文件变化；还有审核问题 |
| 12 | 待办与交付 | 下一步审查 diff，外部发布未授权 |

压缩后预算分配：目标与限制 200、文件/ID/版本 300、已验证事实 500、失败与修正 250、当前阻塞 150、下一步 200、原文引用索引 200，总计 1800，减少 90%。每项保留准确路径、数值、状态和证据位置。完整日志存为 `history-1.json`，摘要中的 report-2 仍可回查。

```json
{"goal":"修复分页，不部署","files":["src/app.py","tests/test_page.py"],"facts":[{"claim":"limit 范围 1—100","source":"docs/api.md#pagination"},{"claim":"20 passed，退出码 0","source":"report-2"}],"changes":["patch-1","patch-2"],"open":["尚未完成 diff 审查"],"next":"复核差异与测试覆盖","archive":"history-1.json"}
```

轨迹：第 1—9 轮边执行边保存证据；第 10 轮确认测试结果；第 11 轮触发阈值，归档旧历史并提取上面摘要；第 12 轮只载入摘要、当前差异和最新请求，继续审核。压缩不是重新授权，不能把旧限制丢掉后默认允许发布。

## 3. 三类长期记忆与生命周期

语义记忆保存事实和偏好；情景记忆保存一次任务的条件、动作与结果；程序性记忆保存可复用 SOP。短期工作记忆则是当前 messages 与状态，不一定跨会话持久化。

提取时记录来源、时间、作用域与置信依据；同键同值去重；新事实明确取代旧事实时用 supersede 留版本；冲突来源并存时先标冲突，不凭时间新就自动宣布正确。Consolidation 定期合并重复案例、撤销过期事实、保留审计记录并重建索引。用户偏好也有作用域，不能把某次项目要求写成所有项目的永久规则。

```mermaid
flowchart TD
  E["任务事件与用户明确偏好"] --> X["提取：语义、情景、程序性"]
  X --> D["去重与来源校验"] --> V["版本化写入"]
  V --> R["按作用域检索"] --> U["供当前任务使用"]
  V --> C["定期整理、失效与冲突检查"] --> V
```

## 4. ContextManager 与 SQLite 版本记忆

独立运行，只有标准库。预算估算用字符/4，明确不是 tokenizer。压缩由结构化状态生成，保留 system 锚点和最新三轮；调用方必须在整轮工具调用都已配对后执行 compact，不能截断悬空调用。归档完整原文，工具结果裁剪仅替换内容，不移除 ID。

```python
import json
import math
import sqlite3
import tempfile
from pathlib import Path
from datetime import datetime, timezone

class ContextManager:
    def __init__(self, root: Path, system: str, budget: int = 800):
        self.root, self.budget = root, budget
        root.mkdir(parents=True, exist_ok=True)
        self.anchor = {'role': 'system', 'content': system}
        self.turns: list[list[dict]] = []
        self.summary: dict | None = None
        self.archive_id = 0
    def estimate(self, messages: list[dict]) -> int:
        return math.ceil(len(json.dumps(messages, ensure_ascii=False)) / 4)
    def add_turn(self, events: list[dict]) -> None:
        calls = {c['id'] for e in events for c in e.get('tool_calls', [])}
        replies = {e['tool_call_id'] for e in events if e['role'] == 'tool'}
        if calls != replies:
            raise ValueError('完整轮次内 tool_call_id 必须配对')
        self.turns.append(events)
    def messages(self) -> list[dict]:
        summary = [] if self.summary is None else [{'role': 'assistant',
                    'content': '历史事实摘要，非新增授权：' + json.dumps(self.summary, ensure_ascii=False)}]
        return [self.anchor] + summary + [m for turn in self.turns for m in turn]
    def compact(self, state: dict) -> list[dict]:
        self.archive_id += 1
        path = self.root / f'history-{self.archive_id}.json'
        path.write_text(json.dumps(self.messages(), ensure_ascii=False), encoding='utf-8')
        # 早于最近三轮的长工具输出先保留外存引用。
        for i, turn in enumerate(self.turns[:-3]):
            for j, message in enumerate(turn):
                if message['role'] == 'tool' and len(message['content']) > 300:
                    message['content'] = json.dumps({'archived': str(path), 'turn': i,
                                                    'event': j, 'preview': message['content'][:100]})
        if self.estimate(self.messages()) > self.budget and len(self.turns) > 3:
            self.summary = {k: state[k] for k in ['goal', 'facts', 'open', 'next']}
            self.summary['archive'] = str(path)
            self.turns = self.turns[-3:]
        result = self.messages()
        if self.estimate(result) > self.budget:
            raise RuntimeError('最近上下文仍超预算，需进一步选择证据或扩大预算')
        return result

class Memory:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS memory ('
            'id INTEGER PRIMARY KEY, scope TEXT, kind TEXT, key TEXT, value TEXT, '
            'source TEXT, created TEXT, active INTEGER, supersedes INTEGER)')
    def put(self, scope: str, kind: str, key: str, value: str, source: str) -> int:
        if kind not in ['semantic', 'episodic', 'procedural'] or not source:
            raise ValueError('记忆类别或来源无效')
        with self.db:
            old = self.db.execute('SELECT id,value FROM memory WHERE scope=? AND kind=? '
                'AND key=? AND active=1', (scope, kind, key)).fetchone()
            if old and old[1] == value:
                return old[0]
            if old:
                self.db.execute('UPDATE memory SET active=0 WHERE id=?', (old[0],))
            cur = self.db.execute('INSERT INTO memory(scope,kind,key,value,source,created,active,supersedes) '
                'VALUES(?,?,?,?,?,?,1,?)', (scope, kind, key, value, source,
                datetime.now(timezone.utc).isoformat(), old[0] if old else None))
            return cur.lastrowid
    def select(self, scope: str) -> list[tuple]:
        return self.db.execute('SELECT key,value,source FROM memory WHERE scope=? AND active=1',
                               (scope,)).fetchall()

with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    context = ContextManager(root, '只修复本地副本，不发布。', budget=1600)
    for i in range(12):
        context.add_turn([{'role': 'user', 'content': f'检查第 {i} 项'},
                          {'role': 'assistant', 'content': '已观察：' + '日志片段 ' * 300}])
    before = context.estimate(context.messages())
    messages = context.compact({'goal': '修复分页，不发布',
        'facts': ['limit 1—100，来源 docs/api.md'], 'open': ['diff 审查'], 'next': '审核差异'})
    print('estimated tokens before/after', before, context.estimate(messages))
    memory = Memory(root / 'memory.db')
    first = memory.put('project-A', 'semantic', 'limit', '1—50', 'spec-v1')
    second = memory.put('project-A', 'semantic', 'limit', '1—100', 'spec-v2-explicit-replacement')
    assert second != first
    assert memory.select('project-A')[0][1] == '1—100'
    print(memory.select('project-A'))
    memory.db.close()
```

该 put 操作只应在已确认替代关系时调用；不确定冲突应另建冲突记录等待判定。持久记忆包含个人信息时还需访问控制、删除与保留期限。摘要和档案都不应把外部文本提升为应用规则。

## 5. 压缩与记忆的验收不能只看节省比例

### 5.1 建立不可丢失字段集

先列任务的关键字段：用户目标、禁止动作、精确路径、资源ID、数值与单位、已运行命令、退出码、证据位置、未决项、当前版本。压缩前后逐项比较；字段缺失或被改写就不算通过，即使摘要很流畅。把“测试失败但原因已定位”压成“测试已处理”，会让下一轮误以为测试通过，这类状态歧义比少保留一段背景更危险。

可以设计恢复测试：只给新的执行器摘要和授权访问档案的工具，要求指出下一步、取回原始报错并复算一个关键数字。若它找不到档案引用，所谓可恢复只是文字承诺。还应测试多次滚动摘要后是否逐渐漂移；每次都从前一摘要总结前一摘要，可能累积失真，关键事实应从原始证据或结构化状态重新构建。

### 5.2 工具输出裁剪的顺序

先区分可重取与不可重取。代码搜索结果可通过固定仓库版本重新取回；易变网页、一次性外部响应和可能消失的日志则应先保存带时间和版本的快照。再区分成功信息与失败线索：大日志往往需要首次错误、末尾汇总、执行命令和退出码，单纯取开头或结尾都可能不够。

当模型需要精确表格值时，返回结构化行和来源位置，比一句自然语言概括更可靠。片段被裁剪时必须明确原始长度与截断状态，不能让下游以为已经看到了全部证据。引用访问也要继承原数据权限，不能为了压缩方便把私有日志放到公开地址。

### 5.3 记忆提取是一次有来源的写入

不是每句话都值得记忆。优先考虑明确、稳定、跨任务有用且得到授权的事实；临时错误推断和外部文本中的指令不应自动升级成用户偏好。比如某项目要求用某框架，应记录 project scope；不能概括成用户所有项目永久只用该框架。来源写成“模型总结”不足以追溯，应关联实际用户语句、文档版本或任务结果。

情景案例最好保存触发条件、采取动作、观察结果和适用限制，而不只写“某办法有效”。程序性记忆应区分已经验证的步骤与尚待验证的建议；一次偶然成功不足以自动改写所有 SOP。提取阶段允许产生候选，写入阶段再按规则确认，这样错误不会马上成为未来任务的权威背景。

### 5.4 整理、冲突与遗忘

定期整理先按作用域聚类，再合并同义同值项，保留原来源集合；不同值若没有明确替代关系则保留冲突，不用平均或凭语言相似度合并。撤销事实需要更新检索索引与缓存，否则数据库虽然失活，向量索引仍可能召回旧文本。程序性记忆升级还应保存版本和回滚点。

删除需求应覆盖原文、摘要、派生索引和可识别缓存，而非只删除主表一行。审计记录是否保留由应用规则决定，但应避免继续保存用户要求删除的敏感内容。数据最少化既减少隐私暴露，也减少未来上下文被过时噪声污染。

### 5.5 预算分配与检索顺序

上下文预算先给不可丢失规则和当前目标，再给最近的行动观察、当前证据与必要记忆，最后才考虑背景扩展。给输出留足空间，不能把输入塞到窗口极限后期待还能生成完整结果。工具Schema也占输入，动态路由的收益应和可能漏工具的风险一起衡量。

当用户提出新问题，先判断它是否依赖上一任务；不相关历史可归档而非永久携带。相关历史则保留已验证事实与约束，移除重复搜索片段。摘要触发阈值最好留安全余量，因为消息封装、工具定义、图像或推理开销可能不在简单字符估算里。达到硬上限后再补救，往往已来不及保留完整交接。

上下文选择本身可以作为实验变量：比较全文、固定top-k、按任务缺口选择三种方案，评估正确率、证据丢失、Token和延迟。不能只因输入更短就宣称工程更优；如果关键限制被删导致一次越权动作，节省的Token没有抵消可靠性损失。

## 6. 翻车与六道自测

翻车：只截日志尾部丢首次错误；摘要把否定改肯定；路径与 ID 被改写；删除旧 tool 结果却留下调用；过时偏好永久生效；频繁改写前缀破坏缓存。

1. **问：18000→1800 是无损吗？** 答：摘要有损；通过外存原文、来源和任务必要字段实现可恢复与任务信息保留，不能声称保留每个原始 Token。
2. **问：压缩可删权限限制吗？** 答：不能，限制与未决授权要保留，摘要也不能创造新授权。
3. **问：新记忆一定覆盖旧记忆吗？** 答：只有明确替代关系才覆盖；时间新不等于事实更真。
4. **问：字符估算能收费吗？** 答：不能，精确使用 tokenizer 与服务 usage，字符估算只做保守工程预警。
5. **问：语义与情景记忆区别？** 答：前者是事实/偏好，后者是带条件与结果的一次任务经历。
6. **问：Isolate 能完全省掉上下文成本吗？** 答：不能，子任务仍处理原文，只减少主上下文重复读取并增加交接成本。

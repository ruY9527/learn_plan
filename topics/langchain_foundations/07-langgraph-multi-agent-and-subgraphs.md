# 07 子图、Handoff与Send：隔离上下文，归约并行结果

> [导航](README.md) · [上一章](06-memory-checkpointing-and-hitl.md) · [下一章](08-streaming-langsmith-evals-and-production.md)。编排支柱：多角色只有在隔离、并行或权限异构带来实际收益时才值得引入。

## 1. 子公司只向总公司交付契约

Subgraph像独立核算部门，父图给任务，子图保留内部探索，只返回约定产物。但“子图”本身不自动隐藏全部状态：共享Schema直接挂载时共享字段会流动；不同Schema用包装函数映射，才可明确限制输入输出。隔离的是状态与上下文边界，不是操作系统权限沙箱。

| 模式 | 控制权 | 适合 | 新成本 |
| :--- | :--- | :--- | :--- |
| 当前create_agent | 常规工具循环 | 快速基线 | 特殊状态与路由需扩展 |
| 自定义StateGraph | 应用显式边与条件 | 审批、复杂恢复、业务校验 | 更认真建模与测试 |
| Supervisor | 主控派发并验收 | 独立专家任务 | 主控上下文与汇总瓶颈 |
| Handoff | 当前角色移交控制 | 有清晰owner的接力 | 交接缺信息、互踢循环 |
| Send Map-Reduce | 动态扇出后归约 | 不定数量独立工作 | 并发写Reducer、排序、预算 |

❌ **历史对比区**：为每个角色创建一个旧AgentExecutor再互相聊天。✅ **现代写法**：定义State和控制权，子图映射、Command移交或Send扇出，设置全局预算与验收。

```mermaid
flowchart TD
  S["Supervisor"] --> A["专家子图A"] --> S
  S --> B["专家子图B"] --> S
  H1["Handoff：当前角色"] --> H2["目标角色，明确owner"]
  P["Planner：N个任务"] --> W["Send：N个独立Worker"] --> R["Reducer归约"] --> O["Writer验收"]
```

## 2. 三种机制最容易混淆的边界

Command(goto=...)决定下一节点；graph=Command.PARENT从子图转到父图节点。移交不仅传一句“请你处理”，还要带任务ID、目标、已验证事实、限制与未决项。移交之后旧角色是否继续，取决于图边和返回方式，不能默认两人都不会再运行。

Send创建动态任务输入，每个Worker可只拿一个topic，而非父图整份messages。多个Worker写results时，必须用合适Reducer；普通list字段默认覆盖不能接受同superstep多个写入。operator.add只拼接，不能防重复或保证业务顺序；汇总时按稳定index排序，重跑时按task_id去重。

子图直接作为节点适合共享字段；包装函数适合不同Schema。例如父图question映射到子图task，子图private_notes不回父图，只把answer映射成final。checkpointer是否继承、子图命名空间和调用方式会影响恢复，需用实际后端测试，不把私有Python对象塞进可序列化状态。

## 3. 完整实验一：Send动态研报与子图输入输出映射

本例使用固定资料，不声称已联网调研。真实运行Send、归约、子图与Command.PARENT。报告按照原任务顺序稳定输出，不依赖并行完成次序。

```python
import operator
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send, Command

class ReportState(TypedDict):
    question: str
    topics: list[str]
    results: Annotated[list, operator.add]
    final: str
class Work(TypedDict):
    index: int
    topic: str
def plan(state):
    return {'topics': [x.strip() for x in state['question'].split(',') if x.strip()]}
def dispatch(state):
    return [Send('worker', {'index': i, 'topic': topic})
            for i, topic in enumerate(state['topics'])] if state['topics'] else 'write'
def worker(state: Work):
    return {'results': [{'index': state['index'], 'topic': state['topic'],
                         'finding': '需要固定版本、证据和测量条件'}]}
def write(state):
    ordered = sorted(state['results'], key=lambda r: r['index'])
    return {'final': '\n'.join(f"{r['topic']}: {r['finding']}" for r in ordered)}
b = StateGraph(ReportState)
b.add_node('plan', plan)
b.add_node('worker', worker)
b.add_node('write', write)
b.add_edge(START, 'plan')
b.add_conditional_edges('plan', dispatch, ['worker', 'write'])
b.add_edge('worker', 'write')
b.add_edge('write', END)
report = b.compile().invoke({'question': '向量检索,状态恢复,审批', 'results': [], 'final': ''},
                            config={'max_concurrency': 3, 'recursion_limit': 10})
assert len(report['results']) == 3
print('Send report', report['final'])

class ChildState(TypedDict):
    task: str
    private_notes: str
    answer: str
child_builder = StateGraph(ChildState)
child_builder.add_node('solve', lambda s: {'private_notes': '内部探索不交给父图',
                                         'answer': '已核查：' + s['task']})
child_builder.add_edge(START, 'solve')
child_builder.add_edge('solve', END)
child = child_builder.compile()
class ParentState(TypedDict):
    question: str
    final: str
def isolated(state):
    result = child.invoke({'task': state['question'], 'private_notes': '', 'answer': ''})
    return {'final': result['answer']}
parent_builder = StateGraph(ParentState)
parent_builder.add_node('isolated', isolated)
parent_builder.add_edge(START, 'isolated')
parent_builder.add_edge('isolated', END)
result = parent_builder.compile().invoke({'question': '恢复语义', 'final': ''})
assert 'private_notes' not in result
print('mapped child', result)

class Shared(TypedDict):
    notes: Annotated[list[str], operator.add]
    final: str
handoff_builder = StateGraph(Shared)
def handoff(state):
    return Command(graph=Command.PARENT, goto='review', update={'notes': ['子图已移交核验']})
handoff_builder.add_node('handoff', handoff)
handoff_builder.add_edge(START, 'handoff')
root = StateGraph(Shared)
root.add_node('specialist', handoff_builder.compile())
root.add_node('review', lambda s: {'final': ';'.join(s['notes'])})
root.add_edge(START, 'specialist')
root.add_edge('review', END)
out = root.compile().invoke({'notes': [], 'final': ''})
assert out['final'] == '子图已移交核验'
print('parent handoff', out)
```

## 4. Agentic RAG：失败检索必须改变下一次查询

图上把检索、文档评分、改写、生成分开。第一次问题用含糊词“项目评分”，fixture检索无结果；grader不通过，rewrite把查询改为已知标准名ScoreX；第二次找到定义后generate给引用。若仍不相关，最多改写两次，然后明确拒答，不能无限绕环。

```mermaid
flowchart TD
  S["START"] --> D["decide：是否需要外部证据"]
  D --> R["retrieve"] --> G["grade_documents"]
  G --> A["generate：带引用"] --> E["END"]
  G --> W["rewrite_query：记录尝试数"] --> R
  G --> F["拒答：无证据或超预算"] --> E
```

### 4.1 完整实验二：查询改写与熔断

```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

class RagState(TypedDict):
    question: str
    query: str
    documents: list[dict]
    relevant: bool
    rewrites: int
    answer: str

def decide(s):
    return {'query': s['question']}
def retrieve(s):
    docs = ([{'source_id': 'metric-v1', 'text': 'ScoreX=2PR/(P+R), P+R>0'}]
            if 'ScoreX' in s['query'] else [])
    return {'documents': docs}
def grade(s):
    return {'relevant': any('ScoreX=' in d['text'] for d in s['documents'])}
def route(s):
    if s['relevant']:
        return 'generate'
    return 'rewrite' if s['rewrites'] < 2 else 'refuse'
def rewrite(s):
    return {'query': 'ScoreX definition', 'rewrites': s['rewrites'] + 1}
def generate(s):
    d = s['documents'][0]
    return {'answer': d['text'] + ' [' + d['source_id'] + ']'}
def refuse(s):
    return {'answer': '证据不足，无法确认指标定义。'}

b = StateGraph(RagState)
for name, fn in [('decide', decide), ('retrieve', retrieve), ('grade', grade),
                 ('rewrite', rewrite), ('generate', generate), ('refuse', refuse)]:
    b.add_node(name, fn)
b.add_edge(START, 'decide')
b.add_edge('decide', 'retrieve')
b.add_edge('retrieve', 'grade')
b.add_conditional_edges('grade', route,
                         {'generate': 'generate', 'rewrite': 'rewrite', 'refuse': 'refuse'})
b.add_edge('rewrite', 'retrieve')
b.add_edge('generate', END)
b.add_edge('refuse', END)
graph = b.compile()
initial = {'question': '项目评分怎样算', 'query': '', 'documents': [],
           'relevant': False, 'rewrites': 0, 'answer': ''}
final = None
for state in graph.stream(initial, config={'recursion_limit': 15}, stream_mode='values'):
    final = state
    print('snapshot', state)
assert final['rewrites'] == 1 and '[metric-v1]' in final['answer']
```

这是可复现控制流fixture，真正模型改写必须保留原问题实体、版本与限制。相关性评分不等于事实支持；生成后仍需引用核验。decide节点也可以对不需外部事实的请求走直接回答分支，但该分支不能成为绕过证据要求的捷径。

## 5. 并行与恢复的工程边界

相同输入分成N个任务，只降低主上下文重复读取，不消除Worker成本。总控应在扇出前预留总Token、并发与时间预算。每个Worker单独拿到全部预算，整体可能放大N倍。子图内部也有循环时，需全局深度和任务去重。

持久恢复后Worker可能重执行，结果Reducer要考虑重复；列表顺序不作为任务完成顺序契约。不同Worker写隔离文件，主控集成，外部共享资源另用事务与幂等。Handoff的owner、版本和返回条件明确，否则A→B→A的礼貌移交仍会耗尽步数。

## 6. 踩坑实录与六道自测

1. **全部私有messages进入根State**：多个专家的试错记录互相污染上下文。定义子图私有Schema，通过包装节点只映射任务和精炼结果。

2. **Send汇总字段没有Reducer**：并发Worker写同一键会冲突。用operator.add或业务去重Reducer，结果带稳定item_id便于重放。

3. **把归约顺序当业务顺序**：并行完成顺序不应承担排序语义。汇总时按原始任务索引或稳定键排序，再生成报告。

4. **子图包装误传凭证**：隔离Schema不代表传入任意字典都安全。按白名单映射，凭证由工具执行上下文持有，别塞进模型消息。

5. **Handoff来回踢皮球**：专家没有明确owner和终止条件就可能无限转交。State记录当前责任方、交接计数和预算，设不可处理的显式出口。

6. **检索失败只重跑原查询**：没有状态变化的循环只增加成本。保存原问题与当前query，改写可观察的检索词，限制重试并保留失败证据。

1. **问：Subgraph自动完全隔离吗？** 答：不，共享字段仍流动，不同Schema映射才能明确收发边界。
2. **问：Send为何要Reducer？** 答：并行Worker同step写同一结果字段，需要合并规则而非默认覆盖。
3. **问：Command.PARENT做什么？** 答：把控制交给父图中的目标节点，需有完整移交契约。
4. **问：operator.add防重复吗？** 答：不，只拼接，稳定ID去重需自定义逻辑。
5. **问：RAG为何限制改写次数？** 答：防无信息增益循环，证据不足时应可拒答。
6. **问：模型grader说相关就能引用？** 答：不能，还需检查来源、内容支持和权限。

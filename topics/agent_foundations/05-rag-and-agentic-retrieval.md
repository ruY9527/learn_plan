# 05 RAG 与多跳检索：找到证据，再让结论跟着证据走

> [导航](README.md) · [上一章](04-context-engineering-and-memory.md) · [下一章](06-mcp-skills-and-sandbox-execution.md)。上下文与记忆支柱：检索为当前问题提供可定位的外部知识。

## 1. 开卷考试也要会翻目录

只用模型参数像闭卷；一次检索像只准翻一次目录；Agentic RAG 像研究员发现新术语后再查定义。多跳不等于多搜几次同一个词，应该由明确的证据缺口驱动。

### 1.1 基础四步与失败位置

解析与切块：先确认 PDF、表格、代码、公式解析正确，再按标题、段落或 AST 边界切块。固定长度简单，可能截断主语与限定条件；重叠缓和边界但增加重复。Contextual Retrieval 给片段补文档与章节背景，新增背景仍需来自原文，不能生成虚构事实。

Embedding：bi-encoder 分别编码查询与文档，能预计算、适合粗排；精确函数名、报错码、数字、否定和领域术语可能是盲区，但不应声称所有向量模型都对它们毫无感知。BM25 为词法匹配补充信号。

Retrieval：双路召回后融合。Rerank：cross-encoder 同时看查询与候选，可做细粒度匹配，通常只在少量候选上使用以控制延迟。重排不能找回从未召回的证据。

```mermaid
flowchart LR
  D["解析与语义切块"] --> B["BM25"]
  D --> V["Dense 向量"]
  Q["查询"] --> B
  Q --> V
  B --> R["RRF 融合"]
  V --> R
  R --> C["Cross-Encoder 重排"] --> E["证据充分性检查"]
  E --> A["带 source_id 作答"]
  E --> N["缺口→第二跳查询"] --> Q
```

## 2. 四篇文档的 RRF 精确手算

RRF 使用排名而非原始分数，避免 BM25 与余弦量纲不同。排名从 1 开始，缺席某检索列表则该路贡献为 0。取 k=60：

$$
RRF(d)=\sum_r\frac1{60+rank_r(d)}.
$$

| 文档 | BM25 排名 | Dense 排名 | 展开计算 | 得分 |
| :--- | :--- | :--- | :--- | :--- |
| A | 1 | 3 | 1/61+1/63 | 0.0322664585 |
| B | 2 | 1 | 1/62+1/61 | 0.0325224749 |
| C | 3 | 2 | 1/63+1/62 | 0.0320020481 |
| D | 4 | 4 | 2/64 | 0.0312500000 |

最终 B>A>C>D。B 在两路都靠前，超过只在词法第一的 A；但排名融合并不保证结果真实相关。k 是平滑参数，不是返回条数；若需要路径或版本精确约束，应先过滤而非依赖排序碰巧满足。

## 3. 两跳轨迹与拒答边界

教学资料四篇：A 说明项目 A 使用 ScoreX；B 定义 ScoreX=2PR/(P+R)；C 说明错误码 E_AUTH_4012；D 是无关缓存说明。三轮过程为：第一轮检索项目 A，得到 A；第二轮按 A 中的新术语检索 ScoreX，得到 B；第三轮用 A+B 生成限定答案，若 B 缺失则明确无法确定定义。

```json
[
  {"role":"assistant","tool_calls":[{"id":"r1","type":"function","function":{"name":"hybrid_search","arguments":"{\"query\":\"project A metric\"}"}}]},
  {"role":"tool","tool_call_id":"r1","content":"{\"source_id\":\"A\",\"text\":\"Project A uses ScoreX.\"}"},
  {"role":"assistant","tool_calls":[{"id":"r2","type":"function","function":{"name":"hybrid_search","arguments":"{\"query\":\"ScoreX definition formula\"}"}}]},
  {"role":"tool","tool_call_id":"r2","content":"{\"source_id\":\"B\",\"text\":\"ScoreX = 2PR/(P+R), P+R>0.\"}"},
  {"role":"assistant","content":"项目 A 使用 ScoreX [A]，其定义为 2PR/(P+R)，前提 P+R>0 [B]。"}
]
```

预算假设输入分别 400、650、900，输出各 80、80、120，总输入 1950、输出 280。状态是“项目→指标名→定义及前提”，不是靠模型补出公式。程序检查 source_id 存在只是第一层，还要检查引用片段是否支持论断与限定条件。

查询改写保留实体、版本和原问题；拆解区分需要多个证据的问题；HyDE 用假设答案帮助召回，但假设文本不能直接当证据。CRAG/Self-RAG 类思想可概括为检索后评价与纠正，实际机制因方法而异。证据不足时可改词、扩源或拒答，不用更多低相关片段凑满窗口。

| 方案 | 优势 | 成本与适用边界 |
| :--- | :--- | :--- |
| 长上下文 | 少量完整文档易保留上下文 | 全文处理成本与定位质量需测 |
| RAG | 海量与动态资料、可溯源、可做权限过滤 | 解析、索引与召回维护成本 |
| 微调 | 改变行为、风格和任务分布适应 | 不是实时知识查询替代品，更新与删除知识困难 |

```mermaid
flowchart TD
  Q["需要什么变化"] --> K["动态事实与出处：RAG"]
  Q --> L["少量可容纳完整资料：长上下文"]
  Q --> F["稳定行为或风格：评测后考虑微调"]
  K --> P["先权限过滤，再检索与引用"]
```

## 4. NumPy+标准库迷你 Hybrid Search

独立运行。Dense 部分是显式同义概念向量，用来教学余弦与融合；它不是训练好的语义 embedding，也不宣称真实检索质量。在线可替换 encoder，宿主融合与引用接口保留。

```python
import json
import math
import re
from collections import Counter
import numpy as np

DOCS = {
    'A': 'Project A uses ScoreX as its evaluation metric.',
    'B': 'ScoreX definition formula is 2PR/(P+R) when P+R>0. P is precision R is recall.',
    'C': 'E_AUTH_4012 means invalid credential. Rotate the test credential.',
    'D': 'Prompt cache reuses a matching prefix and is not long term memory.'}
def tokens(text: str) -> list[str]:
    return re.findall(r'[a-z0-9_]+', text.lower())

class HybridSearch:
    def __init__(self, docs: dict[str, str]):
        self.docs, self.ids = docs, list(docs)
        self.words = [tokens(docs[i]) for i in self.ids]
        self.tf = [Counter(w) for w in self.words]
        self.avg = sum(map(len, self.words)) / len(self.words)
        self.df = Counter(w for words in self.words for w in set(words))
        self.concepts = [{'project', 'a'}, {'scorex', 'metric', 'evaluation'},
                         {'formula', 'definition', 'precision', 'recall'},
                         {'e_auth_4012', 'credential', 'auth'}, {'cache', 'prefix', 'memory'}]
        self.vecs = np.stack([self.encode(docs[i]) for i in self.ids])
    def encode(self, text: str) -> np.ndarray:
        words = Counter(tokens(text))
        v = np.array([sum(words[w] for w in group) for group in self.concepts], dtype=float)
        return v / max(np.linalg.norm(v), 1e-12)
    def bm25(self, query: str) -> list[float]:
        result = []
        n, k1, b = len(self.ids), 1.5, 0.75
        for words, counts in zip(self.words, self.tf):
            score = 0.
            for term in set(tokens(query)):
                df, freq = self.df[term], counts[term]
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                denom = freq + k1 * (1 - b + b * len(words) / self.avg)
                score += idf * freq * (k1 + 1) / denom
            result.append(score)
        return result
    def search(self, query: str, limit: int = 2) -> list[dict]:
        if not query.strip() or not 1 <= limit <= len(self.ids):
            raise ValueError('查询为空或 limit 越界')
        lexical = np.asarray(self.bm25(query))
        dense = self.vecs @ self.encode(query)
        fused = np.zeros(len(self.ids))
        for scores in [lexical, dense]:
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], self.ids[i]))
            for rank, i in enumerate(order, 1):
                if scores[i] > 0:
                    fused[i] += 1 / (60 + rank)
        order = sorted(range(len(fused)), key=lambda i: (-fused[i], self.ids[i]))
        return [{'source_id': self.ids[i], 'text': self.docs[self.ids[i]], 'rrf': float(fused[i])}
                for i in order[:limit] if fused[i] > 0]

searcher = HybridSearch(DOCS)
evidence, messages = {}, [{'role': 'user', 'content': '项目 A 指标怎样计算？'}]
tools = {'hybrid_search': searcher.search}
def policy(step: int) -> dict:
    # 可替换为第01章在线llm接口；本地策略依据观察决定是否补第二跳。
    if 'A' in evidence and 'B' in evidence:
        return {'role': 'assistant', 'content':
                '项目 A 使用 ScoreX [A]；ScoreX=2PR/(P+R)，P+R>0 [B]。'}
    if step >= 2:
        return {'role': 'assistant', 'content': '证据不足，无法确认指标定义。'}
    query = 'ScoreX definition formula' if 'A' in evidence else 'project A metric'
    return {'role': 'assistant', 'content': None, 'tool_calls': [{'id': f'r{step}',
            'type': 'function', 'function': {'name': 'hybrid_search',
            'arguments': json.dumps({'query': query, 'limit': 1})}}]}
for step in range(4):
    reply = policy(step)
    messages.append(reply)
    if not reply.get('tool_calls'):
        answer = reply['content']
        break
    for call in reply['tool_calls']:
        fn = call['function']
        hits = tools[fn['name']](**json.loads(fn['arguments']))
        evidence.update({h['source_id']: h['text'] for h in hits})
        messages.append({'role': 'tool', 'tool_call_id': call['id'],
                         'content': json.dumps(hits)})
else:
    raise RuntimeError('检索循环步数耗尽')
for source in re.findall(r'\[([A-Z])\]', answer):
    assert source in evidence
assert 'uses ScoreX' in evidence.get('A', '') and '2PR/(P+R)' in evidence.get('B', '')
assert sum(m['role'] == 'tool' for m in messages) == 2
print(json.dumps(messages, ensure_ascii=False, indent=2))
ranks = {'A': (1, 3), 'B': (2, 1), 'C': (3, 2), 'D': (4, 4)}
print('hand calculation', {d: sum(1 / (60 + r) for r in rs) for d, rs in ranks.items()})
```

这里沿用第01章的assistant调用→Host执行→配对tool观察→下一轮协议，将`searcher.search`注册为只读`hybrid_search`，并通过观察决定第二跳。策略是可检查的本地回放，不宣称通用LLM规划能力；可把policy替换为第01章的在线llm接口。真实系统还需索引版本、租户ACL、删除同步、召回集评测与重排模型。

## 5. 检索系统怎样单独验收

### 5.1 BM25 的长度归一化在控制什么

本章代码采用常见形式：单词 t 在文档 d 的贡献为

$$
\log\left(1+\frac{N-df_t+0.5}{df_t+0.5}\right)
\frac{f_{t,d}(k_1+1)}{f_{t,d}+k_1(1-b+b|d|/avgdl)}.
$$

N 是文档总数，df 是包含词的文档数，f 是词频，文档长度和平均长度使用同一分词口径。词频增加收益逐渐饱和，避免长文仅靠重复关键词压倒所有片段；长度归一化又缓解不同文档长短差异。k1、b 与分词方式都是检索配置，中文、代码、错误码和数学符号不能不经检查就用同一切词规则。

如果精确标识 E_AUTH_4012 被分成多个碎片，可能错过最强词法信号；如果所有标点都保留成词，又可能引入大量噪声。应从实际查询失败中设计 tokenizer 测试，确认函数名、版本号、带单位数字与路径能按业务需要匹配。

### 5.2 召回、排序与生成分别测

先建立有标准证据的查询集。Recall@k 检查应有证据是否进入前k候选，MRR 看首个相关结果的倒数名次，nDCG 可表达多级相关与排序位置。再测重排把候选里的相关片段推到哪里，最后才测生成答案是否准确且有证据支持。如果仅看最终答案，模型可能凭记忆答对而掩盖检索漏召回，也可能在检索正确时错误综合。

例如三条查询首个相关结果排名分别1、2、未召回，按未召回贡献0，MRR为 $(1+1/2+0)/3=0.5$。若三条各只有一份必需证据，前2内命中两条，查询级命中率为2/3。含多个必需证据的问题还要检查是否都找到，不能只找到一个来源就称“证据充分”。

### 5.3 切块边界与上下文恢复

一个公式片段若只有“ScoreX=2PR/(P+R)”，没有P、R定义和适用条件，生成器可能误解。可以给块附带父标题、来源、前后邻接块ID和版本；召回后按需要扩展邻接上下文，而不是固定把整篇全部塞回。表格需要保留列名、单位和行标题，代码需要保留所属类、函数签名与相关类型。

重叠块会造成同一证据重复进入候选，融合时最好按文档/片段ID去重，再按来源多样性选择。不同版本的同一文档可能相互冲突，排序分数不能决定哪版适用；先用用户指定版本或时间范围过滤，无法判断时把冲突明示出来。

### 5.4 引用是一个可验证的数据结构

source_id 对应稳定文档版本和片段位置，answer_claim_id 对应一个具体断言，二者之间保存支持关系。程序先验证ID存在、用户有权限、来源未失效，再检查片段是否支持断言。自动蕴含判断仍有错误率，高风险结论可以人工抽检或要求多个独立来源。

“项目使用ScoreX”和“ScoreX定义为何”来自两份资料，不能只在段末随便放一个引用。结论中新增的推断需要写清推断步骤和前提，不能把推断伪装成来源原话。引用字符串存在只是格式合格，引用准确还要求内容对应、版本对应和范围对应。

### 5.5 多跳什么时候停止

每次检索前写明缺口，返回后更新证据表；如果新结果没有增加可用信息、查询重复或超预算，就停止扩展。对于资料里确实没有的字段，拒答是正确结果，不是检索系统失败。相反，因索引未更新、权限过滤错误或解析乱码导致的无结果是系统问题，必须在Trace中可区分。

在线联网补证也不能绕过原来的来源范围、访问权限与可信度要求。新资料应进入同样的解析、版本与引用流程，而不是因为搜索引擎排名高就直接当最终结论。把检索动作与证据验收连接起来，才形成有边界的 Agentic RAG。

### 5.6 权限、索引与缓存的一致性

检索前过滤ACL减少越权片段进入候选，但取原文时仍需再次检查，以应对权限刚被撤销的情况。检索缓存键应包含租户、主体可见范围、查询和索引版本，不能让管理员的结果缓存被普通用户命中。删除文档时，同步清理全文、向量、词法索引与派生摘要，避免“主库已删，检索仍返回”。

资料更新后保留稳定文档ID与版本号，答案引用具体版本。若查询要求某个历史时间的制度，最新版本可能恰好不是正确答案；时间过滤是任务语义的一部分，不能只按更新时间降序。发现两版冲突时，先核对生效日期和用户场景，再选择或并列说明。

这些约束应在检索服务端实现，不能仅靠模型承诺不引用越权资料。评测中增加权限撤销、跨租户同名文档、过时缓存和历史版本查询，才能验证整个知识供给管道，而不是只验证向量相似度。

## 6. 翻车与六道自测

翻车：乱码 PDF 直接索引；精确错误码只走向量；片段丢主语；top-k 过大挤掉任务；引用 ID 存在却不支持论断；跨租户检索泄漏。

1. **问：RRF 为何不用分数相加？** 答：两种检索分数量纲不同，排名融合减少尺度依赖，但丢失分数间距信息。
2. **问：本例谁第一？** 答：B，得分 0.0325224749，略高于 A。
3. **问：第二跳依据是什么？** 答：第一跳只得到 ScoreX 名称，定义是明确未决问题，所以用该实体继续查询。
4. **问：重排能修复漏召回吗？** 答：不能，候选集合没有证据时只能扩大或改写检索。
5. **问：HyDE 文档是证据吗？** 答：不是，它是召回辅助的生成假设，必须返回真实来源验证。
6. **问：微调完全不能学知识吗？** 答：可能记住知识，但动态更新、删除、权限与可溯源供给通常更适合检索，不能绝对化。

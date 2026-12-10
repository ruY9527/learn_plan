# 04 RAG管道与Retriever：活页纸要带着档案标签走完全程

> [导航](README.md) · [上一章](03-tools-binding-and-mcp-integration.md) · [下一章](05-langgraph-fundamentals-and-state-machine.md)。检索与工具支柱：从原文切块到答案引用，metadata不能在中途丢失。

## 1. 只有正文的碎纸片不能做证据

Document像带标签的活页纸，page_content是正文，metadata记录source、section、page、版本与权限。检索出一句话却不知道出自哪版资料，就不能可靠回答政策或配置问题。RAG的目标不是把向量库接上模型，而是让每个关键断言有可定位的支持。

## 2. 离线索引：解析、切块、向量与去重

| 组件 | 输入输出 | 适用 | 风险 |
| :--- | :--- | :--- | :--- |
| Loader | 文件/网页→Document | Markdown、PDF、目录、Web | 额外依赖、乱码、权限、表格丢结构 |
| MarkdownHeaderTextSplitter | Markdown→带标题层级片段 | 技术笔记与规范 | 默认标题是否保留需明确 |
| RecursiveCharacterTextSplitter | Document→有重叠的子块 | 控制长度 | 字符长度不等于Token，断句不等于语义完整 |
| Embeddings | 文本→固定维向量 | 语义召回 | 模型版本与维度变更需重建索引 |
| VectorStore | 向量、正文、metadata | 相似查询与过滤 | ID、删除与更新需一致 |

先标题切分再递归切块，可继承H1/H2；先写source和版本再拆分，子块应保留它们。PDF加载器可能需要单独OCR，代码最好保留类、函数和签名；不把通用字符切分当作理解了所有结构。

稳定ID可由文档版本、章节和内容哈希生成。相同ID重复add通常更新，而随机新ID每次启动都会重复写。生产Indexing API/RecordManager思路是记录源文档与块的关系、内容哈希和更新时间，增量更新并删除失效块。删除主库记录却不删向量和词法索引，会让旧知识继续被召回。

```mermaid
flowchart LR
  F["原文与版本"] --> L["Loader → Document"] --> H["标题切分保留元数据"]
  H --> S["递归切块与稳定ID"] --> V["向量库"]
  S --> B["BM25索引"]
  Q["问题与权限"] --> R["双路召回 + RRF + 可选精排"]
  V --> R
  B --> R
  R --> G["保留Document的生成链"] --> C["引用与事实支持校验"]
```

## 3. Retriever是可组合的检索接口

BaseRetriever遵循Runnable调用，典型输入str、输出list[Document]。VectorStore的as_retriever提供统一查询入口，search_type和search_kwargs决定具体行为；不是所有后端都支持完全同样选项。

| 模式 | 作用 | 适用边界 |
| :--- | :--- | :--- |
| similarity | 最近的若干向量 | top-k总会给结果，不代表相关 |
| mmr | 相关性与多样性折中 | fetch_k候选不足时无法补证据 |
| similarity_score_threshold | 过滤低相关 | 先确认该后端分数方向和归一化 |
| BM25+Dense+RRF | 精确术语与语义互补 | 融合排名不能替代权限或证据判断 |
| Cross-Encoder rerank | 对查询和候选联合评分 | 候选外证据仍无法找回 |

RRF按排名融合，$score(d)=\sum_r1/(60+rank_r(d))$。不同路原始分数不能随便相加；缺席列表贡献0，排名从1开始。元数据过滤应在检索边界执行，不能先把越权内容送进模型再要求它别引用。

例如词法排名[A,B,C]、向量排名[B,C,A]，A得1/61+1/63，B得1/62+1/61，C得1/63+1/62。因此B>A>C：比较B与A只需比较1/62和1/63，比较A与C只需比较1/61和1/62。共同项抵消后仍能清楚验证排序，不必把两路不可比的距离分数硬相加。

召回、融合与重排像先从两个书架各拿候选，再请审稿人逐对读题与材料。Cross-Encoder输入query-document对并联合编码；它比只比较已有向量更细，但候选数越多成本越高。下面实验保留可替换rerank节点，用明确的词项重合分数作本地排序fixture，验证排序后Document和引用仍完整，不把词项规则称作已加载的Cross-Encoder。

### 3.1 请求中的高级组件怎样定位

MultiQueryRetriever对应查询扩展，ContextualCompressionRetriever对应检索后压缩/重排，SelfQueryRetriever对应从问题生成metadata过滤。在当前v1生态，这些历史高级封装可位于langchain-classic兼容包，而不是原来的langchain.retrievers路径。本章主实现用现代Runnable组合这些操作，不把兼容路径当作新项目必经路线。

MultiQuery要保留原查询与实体，避免扩展成另一个问题；压缩要保留限定条件和出处；Self-query只允许声明过的字段与操作符，用户不能用自然语言绕过租户过滤。Cross-Encoder是真正联合编码模型，下面的本地演示不伪装加载了它；部署时在融合候选之后替换精排节点即可。

```mermaid
flowchart TD
  A["失败发生在哪层"] --> B["切块丢前提：保标题与邻接块"]
  A --> C["精确术语漏召回：BM25/Hybrid"]
  A --> D["候选重复：MMR/去重"]
  A --> E["候选有证据却排后：Rerank"]
  A --> F["问题含明确筛选：受限Self-query"]
```

## 4. 完整数据流：标题到Citation

原文`# Project A`下有`## Metric`和`## Runtime`。标题切块得到metadata H1/H2；补source=`notes/project-a.md`、version=`v1`；递归子块继承这些字段。双路检索返回Document列表，不先降成只有正文的字符串。生成时序列化所选证据，但链上仍保留原Document，方便最终核验citation的source、section和quote。

输出结构`{answer,citations:[{source,section,quote}]}`只能约束引用字段存在；还需检查source/section属于本次检索结果、quote确实出现在原文。更高风险结论还应检查引文是否支持整个断言，而不是只含某个词。

❌ **历史路线对比**：旧RetrievalQA式黑盒调用后只拿一段回答，无法明确每个断言来源。✅ **现代写法**：保留Document与metadata，用LCEL构造检索、生成、引用验证的显式阶段。

## 5. 完整实验：本地Hybrid RAG与结构化引用

需Core、text-splitters、Community和rank-bm25。使用可解释概念向量作为教学embedding，不宣称其语义性能；真实VectorStore、BM25、LCEL和结构化包装全部运行。原文是脚本内fixture，不读取私有笔记。

```python
import hashlib
import json
import math
import re
from pydantic import BaseModel
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.retrievers import BM25Retriever
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

class ConceptEmbeddings(Embeddings):
    def one(self, text):
        words = set(re.findall(r'[a-z0-9_]+', text.lower()))
        groups = [{'metric', 'scorex', 'precision', 'recall'},
                  {'runtime', 'seconds', 'latency'}, {'project', 'a'}, {'memory', 'cache'}]
        v = [float(len(words & group)) for group in groups]
        norm = math.sqrt(sum(x*x for x in v)) or 1
        return [x/norm for x in v]
    def embed_documents(self, texts):
        return [self.one(t) for t in texts]
    def embed_query(self, text):
        return self.one(text)

markdown = '# Project A\n\n## Metric\n\nScoreX = 2PR/(P+R). P is precision and R is recall. P+R must be positive.\n\n## Runtime\n\nRuntime is measured in seconds with a fixed batch size.'
splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[('#', 'H1'), ('##', 'H2')])
sections = splitter.split_text(markdown)
for d in sections:
    d.metadata.update(source='notes/project-a.md', version='v1')
docs = RecursiveCharacterTextSplitter(chunk_size=220, chunk_overlap=20).split_documents(sections)
ids = [hashlib.sha256((json.dumps(d.metadata, sort_keys=True)+d.page_content).encode()).hexdigest()
       for d in docs]
for d, ident in zip(docs, ids):
    d.metadata['chunk_id'] = ident
store = InMemoryVectorStore(ConceptEmbeddings())
store.add_documents(docs, ids=ids)
store.add_documents(docs, ids=ids)
assert len(store.get_by_ids(ids)) == len(ids)
vector = store.as_retriever(search_type='similarity', search_kwargs={'k': 2})
bm25 = BM25Retriever.from_documents(docs, preprocess_func=lambda s: re.findall(r'[a-z0-9_]+', s.lower()))
bm25.k = 2
def hybrid(question: str) -> list[Document]:
    scores, by_id = {}, {}
    for ranking in [bm25.invoke(question), vector.invoke(question)]:
        for rank, d in enumerate(ranking, 1):
            ident = d.metadata['chunk_id']
            by_id[ident] = d
            scores[ident] = scores.get(ident, 0) + 1/(60+rank)
    return [by_id[i] for i in sorted(scores, key=lambda i: (-scores[i], i))]

class Citation(BaseModel):
    source: str
    section: str
    quote: str
class Answer(BaseModel):
    answer: str
    citations: list[Citation]
class RagFixture(BaseChatModel):
    @property
    def _llm_type(self):
        return 'rag-fixture'
    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools, **kwargs)
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        evidence = json.loads(messages[-2].content)
        d = next(x for x in evidence if 'ScoreX = 2PR/(P+R)' in x['text'])
        args = {'answer': 'ScoreX=2PR/(P+R)，要求P+R>0。', 'citations': [
            {'source': d['source'], 'section': d['section'], 'quote': 'ScoreX = 2PR/(P+R)'}]}
        msg = AIMessage(content='', tool_calls=[{'name': 'Answer', 'args': args,
                                               'id': 'cite-1', 'type': 'tool_call'}])
        return ChatResult(generations=[ChatGeneration(message=msg)])

prompt = ChatPromptTemplate.from_messages([
    ('system', '仅按给定证据回答，并提供原文引用。'), ('human', '{context}'), ('human', '{question}')])
structured = RagFixture().with_structured_output(Answer)

def rerank(data):
    # 本地确定性排序fixture；生产可替换为真正的Cross-Encoder批评分。
    query=set(re.findall(r'[a-z0-9_]+', data['question'].lower()))
    def key(d):
        words=set(re.findall(r'[a-z0-9_]+', d.page_content.lower()))
        return (-len(query & words), d.metadata['chunk_id'])
    return sorted(data['docs'], key=key)[:1]
def generate(data):
    context = [{'text': d.page_content, 'source': d.metadata['source'],
                'section': d.metadata['H2']} for d in data['docs']]
    return structured.invoke(prompt.invoke({'context': json.dumps(context), 'question': data['question']}))
def validate(data):
    answer = data['result']
    for cite in answer.citations:
        assert any(d.metadata['source'] == cite.source and d.metadata['H2'] == cite.section
                   and cite.quote in d.page_content for d in data['docs'])
    assert answer.citations
    return data
rag = (RunnablePassthrough.assign(docs=lambda d: hybrid(d['question']))
       | RunnablePassthrough.assign(docs=rerank)
       | RunnablePassthrough.assign(result=generate) | RunnableLambda(validate))
out = rag.invoke({'question': 'Project A ScoreX metric formula'})
print('chunks', [d.model_dump() for d in docs])
print('result', out['result'].model_dump())
```

## 6. 验收与索引维护

先测证据召回，再测排序，最后测答案。Recall@k、MRR和引用支持可以分别定位“没找到”“排太后”“找到了却说错”。重排不能弥补候选外证据，增加top-k也可能把关键约束挤出窗口。分数阈值要在验证集调节，不能复制另一个向量库的数值。

增量更新时，同步全文、向量、BM25、metadata与缓存。Embedding模型变化通常要重嵌入，维度相同也不保证空间兼容。索引缓存键应含版本、租户与可见权限，权限撤销后不能继续返回旧缓存内容。

## 7. 踩坑实录与六道自测

1. **切块丢掉标题与版本**：答案引用只剩正文，无法确定限定条件。先补metadata再split_documents，抽查每个子块是否继承source、section和version。

2. **每次启动生成随机ID**：相同内容反复写入使召回重复。用稳定内容/版本标识，维护源到块的关系，并同步删除失效块。

3. **看反向量分数方向**：距离越低越相似与相关分越高越相似不是同一口径。检查后端文档，用已知正负例校准阈值，不跨后端复制数值。

4. **引用只有文件名**：真实文件存在也不证明断言有支持。验证本次候选中的source、section、quote，并检查片段是否支持答案的全部关键限制。

5. **兼容包导入当新项目统一入口**：高级历史封装可能已移到classic。按锁定版本确认实际路径，优先显式Runnable管道，避免照抄旧聚合导入。

6. **召回后才让模型过滤权限**：越权内容已进入上下文就无法靠一句规则收回。检索前绑定租户过滤，缓存键含权限版本，撤权同步清理。

1. **问：Retriever返回什么？** 答：典型是list[Document]，正文和metadata一起保留。
2. **问：相同ID重复add为何重要？** 答：有明确更新语义，避免每次重启产生重复块，仍需处理已删除块。
3. **问：MMR改善什么？** 答：候选多样性与冗余，不保证补齐未召回证据。
4. **问：RRF的60是top-k吗？** 答：不是，是排名分母平滑参数，返回条数另设。
5. **问：Schema引用合法就事实正确？** 答：不，需核对来源、原文与断言支持关系。
6. **问：为何主链保留Document？** 答：便于后续引用、权限和证据复查，避免纯字符串丢标签。

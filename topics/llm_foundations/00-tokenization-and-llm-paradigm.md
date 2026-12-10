# 00 分词与自回归：模型读的是编号，不是天然的字和词

> [导航](README.md) · [下一章](01-modern-llm-architecture-llama-to-moe.md)。分词与架构支柱：Token决定序列长度、词表参数、计费与部分错误模式。

## 1. 密码词典里的积木

人看strawberry会逐字母检查，模型输入却是若干Token ID；具体切法由tokenizer决定，不能未经运行就断言必然切成哪三段。字符计数困难与分词、训练和推理方式有关，不是“模型完全看不见字母”的证明。需要精确计数时，工具执行比猜测更可靠。

| 粒度 | 优点 | 代价 | 使用边界 |
| :--- | :--- | :--- | :--- |
| 字符 | 基础单元少 | 序列长，跨字符模式需学习 | Unicode、字节与字符不是同一单位 |
| 整词 | 常见词紧凑 | 新词、代码、拼写变化导致OOV | 词表与语言依赖强 |
| 子词 | 压缩常见片段，组合罕见词 | 词表与序列长度折中 | BPE、WordPiece、Unigram机制不同 |
| Byte-level子词 | 256基础字节覆盖任意UTF-8文本 | 某些字符先占多字节 | 可避免传统未知字符，但不保证每字一Token |

词表变大可缩短某些中文、代码等文本的序列，却增加Embedding/LM Head和每步输出计算。是否值得取决于语料、模型宽度与训练推理成本，不能把“大词表”简单等价成“模型更聪明”。

## 2. BPE：反复合并最常一起出现的相邻对

先规定训练单位和词边界。这里按字符拆每个单词，末尾加`</w>`，词频作为权重。每轮统计**当前符号**的相邻对，取最高频合并。并列最高时用符号对字典序作为明确规则，否则相同语料可能得到不同手算轨迹。

```mermaid
flowchart LR
  C["加权语料→字符或字节"] --> P["统计当前相邻对"] --> M["最高频合并，保存顺序"]
  M --> P
  M --> V["合并规则与词表"] --> I["文本→Token IDs"] --> E["Embedding向量"]
```

### 2.1 前四轮完整手算

语料为low×5、lower×2、newest×6、widest×3。初始符号串分别是`l o w </w>`、`l o w e r </w>`、`n e w e s t </w>`、`w i d e s t </w>`。基础词表为`d,e,i,l,n,o,r,s,t,w,</w>`，共11个符号。

**第一轮全部频次**：`d,e:3；e,r:2；e,s:9；e,w:6；i,d:3；l,o:7；n,e:6；o,w:7；r,</w>:2；s,t:9；t,</w>:9；w,</w>:5；w,e:8；w,i:3`。最高9有三组，按约定选(e,s)。新增es，newest变`n e w es t </w>`，widest变`w i d es t </w>`，low与lower不变。

**第二轮全部频次**：`d,es:3；e,r:2；e,w:6；es,t:9；i,d:3；l,o:7；n,e:6；o,w:7；r,</w>:2；t,</w>:9；w,</w>:5；w,e:2；w,es:6；w,i:3`。选(es,t)，新增est；两词分别变`n e w est </w>`、`w i d est </w>`。

**第三轮全部频次**：`d,est:3；e,r:2；e,w:6；est,</w>:9；i,d:3；l,o:7；n,e:6；o,w:7；r,</w>:2；w,</w>:5；w,e:2；w,est:6；w,i:3`。合并(est,</w>)，新增`est</w>`，两词变`n e w est</w>`、`w i d est</w>`。

**第四轮全部频次**：`d,est</w>:3；e,r:2；e,w:6；i,d:3；l,o:7；n,e:6；o,w:7；r,</w>:2；w,</w>:5；w,e:2；w,est</w>:6；w,i:3`。最高7为(l,o)与(o,w)，取(l,o)，新增lo；low变`lo w </w>`，lower变`lo w e r </w>`。

词表依次增加es、est、est</w>、lo，得到15个符号。最初加权符号数为`4×5+6×2+7×6+7×3=95`；每轮分别少9、9、9、7，最终61，减少34/95=35.7895%。这是当前语料上的符号压缩，不是模型质量提升百分比。

### 2.2 编码和训练不是同一个过程

训练需要统计整个语料，编码新词按已保存合并顺序应用，不重新为这一个词训练词表。Byte-level BPE从字节开始，基础覆盖强；本章代码为字符级教学实现，遇未见基础字符明确报错，不伪装已有完整字节回退。WordPiece与Unigram也不是换个名字的同一合并算法。

## 3. 词表经济学：152K×4096的精确账本

输入Embedding形状`(V,d)`，V=152000、d=4096，参数为$152000×4096=622592000$。FP16每元素2字节，存储1245184000字节=1.245184GB=1.15966797GiB。

若输出LM Head独立，也有622592000参数、同样内存；两者合计1245184000参数、2490368000字节=2.490368GB=2.31933594GiB。若tied embeddings共享同一矩阵，只存一份，但每个输出位置仍需用隐藏向量与词表权重计算logits，不能把存储节省误解为输出投影计算消失。

大词表缩短序列可能降低注意力与KV缓存成本，但增加输出头成本。训练时还要考虑这部分参数的梯度和优化器状态；输入输出是否共享、是否量化、是否分片都要按具体配置核对。不能只说“152K词表”就推断整个模型大小。

## 4. Chat Template：把角色序列化到一条Token流

模型最终消费一维ID序列。模板把system/user/assistant边界、换行、结束符与生成起点编码进去。`<|im_start|>`、`<|im_end|>`、`<|eot_id|>`等属于不同模型家族；`<think>`也不是所有模型通用控制协议。必须使用该模型tokenizer附带并经过训练的模板。

```mermaid
flowchart LR
  M["messages：角色与内容"] --> T["apply_chat_template"]
  T --> S["模型原生角色标记与结束符"] --> I["一维Token IDs"]
  I --> A["自回归预测下一Token"] --> E["达到正确EOS或预算后停止"]
```

模板已插入特殊Token后，再用普通encode默认添加BOS可能重复。常见安全路径是直接`apply_chat_template(...,tokenize=True)`；若先渲染字符串再编码，通常需按模型要求设置add_special_tokens=False。add_generation_prompt控制是否追加assistant起点，不等于添加训练答案。

EOS不匹配可能导致停止行为失常，但不是所有复读唯一原因。pad_token=eos_token本身也未必错误，关键是不能按token值把真实EOS监督一起屏蔽；padding应按attention_mask或实际长度处理。第03和05章会把标签mask展开。

## 5. 自回归目标与PPL

概率链式法则为

$$
P(x_1,\ldots,x_T)=\prod_{t=1}^{T}P(x_t\mid x_{<t}),\qquad
L=-\frac1T\sum_t\log P(x_t\mid x_{<t}),\quad PPL=e^L.
$$

预测第t个Token只看之前Token，训练用移位标签并行计算，生成仍需逐步产生未知后继。PPL是“在该分词和评测条件下，几何平均的不确定度”，不能跨不同tokenizer直接当绝对智力排名。

手算三个真Token概率为0.5、0.25、0.125，负对数和为$\log2+\log4+\log8=\log64$，平均为$\log4=1.38629436$，PPL=4。它不是候选数2、4、8的算术平均4.6667。评测时应按有效Token总数加权，padding与被忽略位置不进入分母。

## 6. 完整代码：字符BPE的train、encode与decode

只用标准库，独立运行。编码接口接受单个词，明确不承诺保留任意空白；合并规则、未知基础字符和解码边界都有定义。

```python
from collections import Counter

class BPE:
    def __init__(self):
        self.merges = []
        self.vocab = {}
    @staticmethod
    def apply(symbols, pair):
        out, i = [], 0
        while i < len(symbols):
            if i+1 < len(symbols) and (symbols[i], symbols[i+1]) == pair:
                out.append(symbols[i]+symbols[i+1]); i += 2
            else:
                out.append(symbols[i]); i += 1
        return tuple(out)
    def train(self, corpus: dict[str, int], rounds: int = 4):
        words = {tuple(word)+('</w>',): count for word, count in corpus.items()}
        alphabet = sorted({s for word in words for s in word})
        self.vocab = {s: i for i, s in enumerate(alphabet)}
        self.merges = []
        for step in range(rounds):
            counts = Counter()
            for word, freq in words.items():
                for pair in zip(word, word[1:]):
                    counts[pair] += freq
            if not counts:
                break
            pair = min(counts, key=lambda p: (-counts[p], p))
            self.merges.append(pair)
            merged = ''.join(pair)
            if merged not in self.vocab:
                self.vocab[merged] = len(self.vocab)
            words = {self.apply(word, pair): freq for word, freq in words.items()}
            print('round', step+1, 'all counts', sorted(counts.items()), 'merge', pair)
        return words
    def encode(self, word: str) -> list[int]:
        if any(c not in self.vocab for c in word):
            raise ValueError('字符教学版遇到未知基础字符；byte-level版本需字节回退')
        symbols = tuple(word)+('</w>',)
        for pair in self.merges:
            symbols = self.apply(symbols, pair)
        return [self.vocab[s] for s in symbols]
    def decode(self, ids: list[int]) -> str:
        inverse = {i: s for s, i in self.vocab.items()}
        text = ''.join(inverse[i] for i in ids)
        if not text.endswith('</w>'):
            raise ValueError('单词结束符缺失')
        return text[:-4]

corpus = {'low': 5, 'lower': 2, 'newest': 6, 'widest': 3}
tokenizer = BPE()
words = tokenizer.train(corpus)
assert tokenizer.merges == [('e', 's'), ('es', 't'), ('est', '</w>'), ('l', 'o')]
for word in corpus:
    ids = tokenizer.encode(word)
    assert tokenizer.decode(ids) == word
    print(word, ids)
assert sum(len(w)*f for w, f in words.items()) == 61
assert 152000*4096*2 == 1245184000
print('compression', 61/95, 'embedding bytes', 152000*4096*2)
```

## 7. 踩坑实录与六道自测

1. **字符数冒充Token数**：相同字符数在不同语言、代码和模板下分词长度不同。先用部署的确切tokenizer编码完整请求，连角色标记、工具Schema和生成预算一起计数；字符近似只用来预警。

2. **BPE并列频次规则缺失**：手算与程序在同频候选上选了不同pair，后续词表都可能不同。把tie-break和词边界写进算法定义，比较每轮当前符号而非一直统计原始字符。

3. **训练和编码混用**：为每条新输入重新统计pair会改变模型认识的ID语义。推理只加载训练时固定的词表、合并顺序和规范化规则，不能临时为新词重训。

4. **重复BOS或错用生成起点**：先套模板再默认encode可能多加特殊Token。打印最终ID并核对首尾；训练答案与推理assistant起点分别设置，不把已知答案拼进测试Prompt。

5. **EOS监督被一起删除**：pad与EOS同ID时按ID屏蔽会删掉真实句末目标。用实际padding位置屏蔽，抽一条无padding、一条有padding样本逐位对照labels。

6. **跨分词器直接比PPL**：Token粒度改变分母与事件空间。固定数据、模板和tokenizer比较；换分词方案时另报可比较的字节/字符指标及任务分数。

1. **问：第一轮为什么不是s,t？** 答：频次同为9，本章约定字典序选e,s；换tie-break会有不同合法轨迹。
2. **问：第四轮后总符号数？** 答：95-9-9-9-7=61，是加权语料的计数。
3. **问：共享词嵌入省掉什么？** 答：一份权重存储及相关训练状态，不省每步所有输出logits计算。
4. **问：PPL=4意味着固定四个候选？** 答：不是，是对该评测Token的几何平均等效不确定度。
5. **问：模型分词固定为三个片段吗？** 答：必须运行指定tokenizer，不能凭印象给具体切法。
6. **问：模板不匹配怎样排查？** 答：对照训练与推理渲染字符串、ID、角色边界、EOS和生成起点。

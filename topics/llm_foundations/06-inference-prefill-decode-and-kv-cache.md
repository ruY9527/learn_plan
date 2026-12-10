# 06 Prefill、Decode与KV Cache：计算菜单，再逐步读取笔记

> [导航](README.md) · [上一章](05-finetuning-data-engineering-and-practice.md) · [下一章](07-flashattention-pagedattention-and-vllm.md)。推理支柱：区分算力、带宽与容量，才能解释首字和吐字速度。

## 1. 同一次生成，有两种工作负载

Prefill并行处理已知Prompt，矩阵运算有较多复用，常较接近算力瓶颈；Decode每步产生未知下一个Token，低batch下大量权重读取和KV访问，常受带宽限制。这是常见工作负载直觉，不是所有序列长度、设备与batch下永恒成立的分类。

TTFT是请求到首个输出的延迟，含排队、预处理、prefill和可能的采样；TPOT是后续Token间时间，TPS是速率。总体吞吐与单用户TPS不同，batch增大可能提高总吞吐却增加排队和每用户延迟。

```mermaid
flowchart LR
  P["Prompt已知：多位置并行Prefill"] --> K["每层保存K/V"] --> D["新Token：只计算新位置Q/K/V"]
  D --> A["查询历史K/V，输出下一个Token"] --> D
  D --> E["EOS或预算结束，回收缓存"]
```

## 2. Cache省掉什么，没省掉什么

因果模型的旧位置不读取未来Token，权重与位置条件不变时，旧K/V无需重算。新Token仍需经过所有层和输出头，注意力仍要读取历史K/V。缓存用显存换重算，不能把生成改成完全并行。

若每次重算长度1到T的全Attention，注意力项总量为Σt²=O(T³)；用Cache每步只算新查询对历史，Σt=O(T²)。但完整模型还含投影/FFN，不能只用这个幂次给所有小模型或有限长度承诺某个加速倍数。

缓存形状常为每层K、V各`(B,h_kv,S,d_h)`。标准RoPE实现通常在缓存前把K旋转到实际绝对位置；新Token的position从已缓存长度继续，不能从0重来。只看mask形状正确也不够，缓存位置与padding语义必须一致。

## 3. KV容量的精确公式

同长度batch的缓存字节为

$$
M_{KV}=2BSLh_{kv}d_hb_{elem}.
$$

2表示K和V，S是总已缓存长度而非只含用户最后一条输入，b_elem为每元素字节。变长请求更准确写为$2Lh_{kv}d_hb_{elem}\sum_iS_i$，再加分页尾部与元数据。缓存量化时使用实际KV格式，不因权重INT4就自动把KV也算4-bit。

### 3.1 8B、8K、16并发

L=32、h_kv=8、d_h=128、FP16=2字节：每Token每请求为$2×32×8×128×2=131072$字节=128KiB。S=8192时每请求1073741824字节=1GiB；B=16时17179869184字节=16GiB=17.179869184GB。

若把名义8B权重按16GB计，总和是33.179869184GB，不是把16GiB误写成16GB后得32GB；还没加工作区。24GB设备不能容纳这组条件。GQA相对32KV头使缓存减为1/4，但权重和其他成本不变，总并发不一定严格四倍。

### 3.2 释放与复用

请求结束释放独占块，共享前缀块用引用计数，取消和超时也要回收。Prefix cache只在Token前缀、模型权重、adapter、位置与其他计算条件匹配时复用，不是文本看起来相似就能共享。不同租户或敏感数据还需要缓存隔离策略。

Agent把稳定规则、工具Schema和公共文档放在可复用前缀，可减少重复prefill。缓存没有让输入从上下文窗口消失，也不保证固定费用折扣；服务计价、命中与生命周期见其具体协议。动态时间戳靠前会截断后续匹配，但前面更早的稳定前缀仍可能复用，不能一律说全部归零。

## 4. Roofline：跑得快取决于搬运与计算哪一个慢

算术强度I=FLOPs/Bytes，性能上界为min(计算峰值,带宽×I)。相应时间下界$\max(F/C,Bytes/BW)$。低batch稠密线性推理每Token约2P FLOPs，FP16权重约2P字节，粗略强度约1 FLOP/byte；batch复用权重可提高强度，但KV与激活访问也增长。

用[NVIDIA规格中的4090带宽约1008GB/s](https://www.nvidia.com/en-us/geforce/graphics-cards/compare/)做理想权重读取模型：16GB权重对应1008/16=63 Token/s；假设实际INT4模型权重连元数据4.5GB，对应224 Token/s。比例约3.56，不是任何INT4实现的实测加速。反量化、kernel、缓存访问和有效带宽都会降低结果。

长上下文时读取KV也可能主导；只有权重带宽公式低估了每步字节。高batch时计算和调度约束也更明显。不能据“高TFLOPS”单一指标选Decode硬件，也不能拿理论峰值TPS直接承诺生产P99。

## 5. 投机采样与采样策略

Draft小模型先提多个Token，Target并行验证。要保持Target采样分布，需要按$\min(1,p/q)$接受，在首次拒绝时按归一化的$\max(p-q,0)$补采样；全部接受后还有额外Target Token。只用“两个模型答案一样就接受”不能替代完整分布校正。

假设每个草稿Token独立接受概率0.8，提5个，一轮期望输出$1+0.8+0.8^2+0.8^3+0.8^4+0.8^5=3.68928$，但总时间包含草稿和验证，不保证固定1.5—2.5倍。Draft差、batch大、验证开销高时可能不划算。

```mermaid
flowchart TD
  P["相同Token前缀与计算条件"] --> C["共享前缀KV块"]
  D["Draft提多个Token"] --> T["Target并行验证概率"]
  T --> A["按接受率与残差分布校正"] --> O["输出已接受与校正Token"]
  C --> T
```

Greedy选最大概率，Beam保多条高分路径；temperature缩放logits，top-k限制数量，top-p保累积概率集合，min-p按相对最高概率阈值筛选。重复、frequency等惩罚的实现定义不同，组合顺序会影响结果。评测与部署保持模板、停止符和采样参数一致，才能解释微调前后差异。

### 5.1 用三个候选看懂分布校正

把Draft看成快速排练，Target是最终标准。取q=[0.5,0.3,0.2]、p=[0.2,0.5,0.3]。三个候选的接受率分别为[0.4,1,1]，通过接受路径产生的概率质量为q×accept=[0.2,0.3,0.2]，总和0.7。拒绝概率为0.3，残差max(p-q,0)=[0,0.2,0.1]，归一化为[0,2/3,1/3]。把拒绝路径补回后，最终分布为[0.2,0.3,0.2]+0.3×[0,2/3,1/3]=[0.2,0.5,0.3]，恰好恢复p。

这也解释为何目标p应包含部署所选的温度与筛选规则。若验证用原始logits、最终输出却声称服从另一个温度分布，分布保持的前提就变了。有限精度、零概率支持与实现中的停止规则还要分别测试。

| 策略 | 对概率做什么 | 一个容易检查的小例 |
| :--- | :--- | :--- |
| Temperature T | softmax(logits/T)，T>0 | T升高通常让分布更平，T→0对应极限最大值选择 |
| Top-k | 只保概率最大的k项后归一化 | [0.5,0.3,0.2]、k=2得到[0.625,0.375,0] |
| Top-p | 保最小排序前缀使累积概率达到p，再归一化 | 阈值0.7保前两项，结果同上 |
| Min-p | 保p_i≥阈值×p_max的候选，再归一化 | 阈值0.5时保≥0.25项，仍保前两项 |
| 重复惩罚 | 按历史对已出现项调整logits或分数 | 必须核对具体引擎定义，不能把不同公式共用同一数值 |

## 6. 完整实验：200 Token有无Cache对齐与计时

独立运行，CPU float64微型模型验证缓存逻辑，固定输入和权重、无dropout；不把小模型加速比推广为8B服务。每一步比较logits，而不只看偶然相同的greedy输出。

```python
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1);torch.manual_seed(7)

class TinyLM(nn.Module):
    def __init__(self,vocab=32,dim=64,heads=4):
        super().__init__();self.h=heads;self.dh=dim//heads
        self.embed=nn.Embedding(vocab,dim);self.pos=nn.Embedding(512,dim)
        self.qkv=nn.Linear(dim,3*dim,bias=False);self.out=nn.Linear(dim,dim,bias=False)
        self.head=nn.Linear(dim,vocab,bias=False)
    def forward(self,ids,past_key_values=None):
        b,t=ids.shape;offset=0 if past_key_values is None else past_key_values[0].shape[2]
        x=self.embed(ids)+self.pos(torch.arange(offset,offset+t,device=ids.device))[None]
        q,k,v=self.qkv(x).reshape(b,t,3,self.h,self.dh).permute(2,0,3,1,4).unbind(0)
        if past_key_values is not None:
            k=torch.cat([past_key_values[0],k],dim=2)
            v=torch.cat([past_key_values[1],v],dim=2)
        scores=q@k.transpose(-2,-1)/(self.dh**.5)
        query_positions=torch.arange(offset,offset+t,device=ids.device)[:,None]
        key_positions=torch.arange(k.shape[2],device=ids.device)[None,:]
        scores=scores.masked_fill(key_positions>query_positions,float('-inf'))
        y=(scores.softmax(-1)@v).transpose(1,2).reshape(b,t,-1)
        return self.head(x+self.out(y)),(k,v)

model=TinyLM().double().eval()
prompt=torch.randint(0,32,(1,8))
@torch.no_grad()
def generate(cached,steps=200):
    ids=prompt.clone();history=[];cache=None
    for step in range(steps):
        feed=ids[:,-1:] if cached and cache is not None else ids
        logits,new_cache=model(feed,cache if cached else None)
        history.append(logits[:,-1].clone())
        if cached:cache=new_cache
        ids=torch.cat([ids,logits[:,-1].argmax(-1,keepdim=True)],dim=1)
    return ids,torch.stack(history)
generate(False,3);generate(True,3)
times=[];outputs=[]
for cached in [False,True]:
    start=time.perf_counter();result=generate(cached);elapsed=time.perf_counter()-start
    times.append(elapsed);outputs.append(result)
    print('cached',cached,'seconds',elapsed)
assert torch.equal(outputs[0][0],outputs[1][0])
error=(outputs[0][1]-outputs[1][1]).abs().max().item()
assert error<1e-5
kv=2*16*8192*32*8*128*2
assert kv==17179869184
print('max logits error',error,'measured speedup',times[0]/times[1],
      'KV GB/GiB',kv/1e9,kv/2**30)
```

训练时多层KV包含每层历史，不能只存最后一层；本例只有一层用于理解。动态cat会不断分配与复制，生产通常预分配、分页或用专用cache结构。GPU计时必须预热和同步，不能测异步入队时间。真实峰值还要观察内存分配器和服务并发。

## 7. 踩坑实录与六道自测

1. **新Token的位置从零重来**：缓存K与新Q不在一致的位置体系。令新位置接续past长度，并在多长度、不同Prompt和连续生成下逐步比较未缓存参考logits。

2. **非方形因果mask写反**：Q长1、K长S时不能机械套方形上三角。按绝对query/key位置构造可见关系，防止新查询只看到第一项或误读未来。

3. **权重量化就把KV也算INT4**：权重格式与cache格式是两个配置。读取实际KV dtype、头数和分片方式，再用整数字节公式估容量。

4. **只按权重选择设备**：长窗和并发KV可能超过权重本身。用输入加最大生成长度预算，并预留工作区；真实压测观察排队、拒绝与峰值。

5. **跨adapter或租户误复用缓存**：相同文本不保证相同计算条件或授权。缓存键包含模型、adapter、Token和相关位置条件，命名空间绑定可信身份。

6. **带宽除权重当生产承诺**：该式忽略KV、反量化、kernel与调度。把它标为上界，报告真实TTFT、TPOT和分位数，GPU计时前后同步。

1. **问：8B示例每请求8K KV多少？** 答：1073741824字节=1GiB，16请求为16GiB。
2. **问：Cache省掉所有旧位置读取吗？** 答：省重算K/V，不省新查询对旧K/V的访问。
3. **问：Prefill永远算力瓶颈吗？** 答：不是，输入规模、batch、硬件与kernel改变主瓶颈。
4. **问：1008/4.5等于多少？** 答：224，是给定权重字节的理想读取上限，不含其他开销。
5. **问：投机采样为何要残差校正？** 答：Draft分布不同，拒绝后校正才能恢复Target目标分布。
6. **问：输出Token一致就证明Cache正确？** 答：不够，比较每步logits及mask、位置和不同长度边界。

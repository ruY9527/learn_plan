# 07 FlashAttention、PagedAttention与调度：分别减少IO、浪费与等待

> [导航](README.md) · [上一章](06-inference-prefill-decode-and-kv-cache.md) · [下一章](08-quantization-and-local-serving.md)。推理支柱：三个名字解决三个层次，不能把任意加速都归给同一个kernel。

## 1. 冷库、案板与取货路径

GPU主显存容量大，片上共享内存/寄存器容量小但近。标准Attention若物化N×N分数和概率矩阵，产生大量读写；FlashAttention把块放在片上处理，用Online Softmax跨块校正，避免完整中间矩阵落主显存。消费卡主显存通常是GDDR，数据中心常见HBM，不能把所有GPU都叫HBM设备。

片上SRAM、L2和共享内存不是同一个固定20MB容器，大小随架构变化。这里只用“主存与近端小容量存储”的类比，不把某个数字当所有GPU规格。[FlashAttention](https://arxiv.org/abs/2205.14135)的关键是IO-aware精确Attention，而非删减注意力连接。

```mermaid
flowchart LR
  S["标准：QK转置→N×N分数→Softmax→N×N概率"] --> H["主显存中间读写"]
  F["Flash：Q/K/V分块"] --> O["片上Online Softmax与累加"] --> Y["只写必要输出与统计"]
```

## 2. Online Softmax怎样保持同一个结果

对一行分数，维护已处理最大值m、归一化和l、未归一化加权分子a。新块分数s、对应V到达时：

$$
m'=\max(m,\max_j s_j),\quad
l'=e^{m-m'}l+\sum_j e^{s_j-m'},\quad
a'=e^{m-m'}a+\sum_je^{s_j-m'}v_j.
$$

最后输出a/l。旧分数的指数原来相对m计算，最大值变为m'后必须乘e^(m-m')，否则两块不在同一尺度。初始m=-∞、l=0、a=0。实数域和全局Softmax相同，浮点顺序不同会产生舍入误差，不能要求逐bit相等。

### 2.1 四元素两块手算

分数[2,4,1,5]，第一块[2,4]：m₁=4，l₁=e^-2+1=1.135335283。第二块[1,5]使m₂=5，旧分母改尺度为e^-1×l₁=e^-3+e^-1，新增块贡献e^-4+1。总l₂=1+e^-1+e^-3+e^-4=1.435982148。

最终四个概率分别是e^-3/l₂、e^-1/l₂、e^-4/l₂、1/l₂，约[0.034671,0.256187,0.012755,0.696387]。它与整向量先减5再Softmax完全同一公式。只保存m/l不能恢复所有概率逐项输出，但可直接保持a并得到Attention加权结果。

反向可使用保存的输出、log-sum-exp等统计重算局部分数，增加部分计算换掉N²中间存储。真正加速还依赖GPU分块、融合和并行；下面Python原型验证数学，不是实现一个比CUDA kernel快的FlashAttention。

### 2.2 加权分子与反向重计算也能手算

为四个位置设置标量V=[1,2,3,4]。第一块的未归一化分子a₁=e^-2+2=2.135335283。切换最大值到5后，旧分子乘e^-1，新增3e^-4+4，得到$a_2=e^{-3}+2e^{-1}+3e^{-4}+4=4.840492867$，除l₂得到约3.370858665。它等于四个最终概率与V的点积，不必把所有概率保存到主显存。

对单行输出O=Σp_jv_j，上游梯度为向量g，先有$dP_j=g^Tv_j$，Softmax反向为$dS_j=p_j(dP_j-\sum_kp_kdP_k)$。其中公共项Σp_kdP_k=gᵀO可以从保存的O与g得到；p_j可由重算的score和保存的log-sum-exp恢复。因此反向能按块求dS再累加dQ、dK、dV，省掉完整概率矩阵。实际FlashAttention还需针对并行归约、mask与数值精度设计kernel。

## 3. PagedAttention：逻辑连续，物理不必连续

KV按固定Token块分配，每请求逻辑块号通过block table指向物理块。请求变长只增新块，结束后回收。共享前缀可多个请求引用同一块，写入共享尾块前用Copy-on-Write复制，避免一个请求覆盖另一个。

```mermaid
flowchart LR
  A["请求A逻辑块0、1、2"] --> T1["页表：4、9、2"]
  B["请求B逻辑块0、1、2"] --> T2["页表：4、9、7"]
  T1 --> P["物理块4/9：共享前缀，引用计数"]
  T2 --> P
  T1 --> A2["块2：A独占尾部"]
  T2 --> B2["块7：写时复制后的B尾部"]
```

它减少连续预留和外部碎片，仍有尾块内部碎片、页表、分配粒度和共享管理开销。每块16Token、请求长度17时需要2块，15个槽暂时空闲；短请求比例高时尾部浪费不一定小于4%。不能把论文特定负载数字写成所有部署保证。原理与服务系统见[PagedAttention论文](https://arxiv.org/abs/2309.06180)。

## 4. Continuous Batching与Chunked Prefill

静态batch像等同车最慢乘客结束才接下一车；连续批处理在每次迭代检查完成请求，及时填入新请求。它优化调度与容量利用，不改变单个Token数学。长prefill仍可能独占较长计算片段，Chunked Prefill把它拆成更小工作，与Decode调度平衡，代价是更多调度、可能的缓存与吞吐取舍。

```mermaid
flowchart TD
  S["静态：一组全部结束再换组"] --> I["短请求完成后空槽等待"]
  C["连续：每轮回收完成槽位"] --> N["新请求按预算填入"] --> C
  P["长Prefill拆块"] --> N
  N --> L["兼顾Token预算、TTFT与Decode延迟"]
```

Prefill-Decode分离把两类负载放不同设备组，需要转移KV并协调网络、容量和调度，不能只因为分开就假定更快。真实系统要同时看总吞吐、TTFT、TPOT和P95/P99，而不是只报告最容易优化的均值。

## 5. 引擎选型

| 路线 | 适合 | 工程收益 | 边界 |
| :--- | :--- | :--- | :--- |
| Transformers | 研究、训练集成、单机基线 | 生态与可定制性 | 直接并发generate不等于完整服务调度 |
| vLLM | GPU多请求服务 | 分页KV、动态调度、服务接口 | 模型/量化/kernel与平台兼容需核对 |
| SGLang | 结构化多调用与前缀复用等服务 | 前缀组织与调度优化 | 实测收益随负载变化 |
| llama.cpp/Ollama | 本地CPU/GPU混合与便捷部署 | GGUF与端侧生态 | 并发、支持格式与性能需具体测 |

没有通用“比HF快10—24倍”的保底数字，baseline、硬件、batch、长度与服务约束不同，倍数就不同。教材原型能验证机制，不能替代目标部署基准。

## 6. 完整实验一：分块Attention数学核验

只需NumPy，独立运行。不物化全长分数行，只在测试参考中计算全矩阵；每块都更新旧分子分母尺度。

```python
import numpy as np
rng=np.random.default_rng(7)
def tiled_attention(q,k,v,block=3):
    result=[];scale=q.shape[-1]**-.5
    for row in q:
        m=-np.inf;denom=0.;acc=np.zeros(v.shape[-1])
        for start in range(0,len(k),block):
            scores=(k[start:start+block]@row)*scale
            new_m=max(m,float(scores.max()))
            correction=np.exp(m-new_m)
            weights=np.exp(scores-new_m)
            acc=correction*acc+weights@v[start:start+block]
            denom=correction*denom+weights.sum()
            m=new_m
        result.append(acc/denom)
    return np.stack(result)
q,k,v=rng.normal(size=(7,4)),rng.normal(size=(11,4)),rng.normal(size=(11,5))
s=q@k.T/2;s=np.exp(s-s.max(1,keepdims=True));s/=s.sum(1,keepdims=True)
reference=s@v
for block in [1,2,3,8,20]:
    actual=tiled_attention(q,k,v,block)
    error=np.max(np.abs(reference-actual))
    assert error<1e-6
    print('block',block,'max error',error)
x=np.array([2.,4.,1.,5.]);global_p=np.exp(x-x.max());global_p/=global_p.sum()
m=-np.inf;l=0.
for chunk in [x[:2],x[2:]]:
    nm=max(m,float(chunk.max()));l=np.exp(m-nm)*l+np.exp(chunk-nm).sum();m=nm
np.testing.assert_allclose(np.exp(x-m)/l,global_p,atol=1e-15)
print('online m,l,p',m,l,global_p)
```

## 7. 完整实验二：静态与连续调度仿真

标准库独立运行。所有请求时刻0到达，容量2，每轮每活跃请求恰生成1Token，忽略prefill与真实硬件成本；“利用率”是槽位利用率，不是GPU profiler利用率。

```python
import math
durations=[1,4,1,4]
capacity=2
static_ticks=sum(max(durations[i:i+capacity]) for i in range(0,len(durations),capacity))
queue=list(enumerate(durations));active=[];ticks=0;timeline=[]
while queue or active:
    while queue and len(active)<capacity:
        active.append(queue.pop(0))
    timeline.append([ident for ident,remaining in active])
    active=[(ident,remaining-1) for ident,remaining in active if remaining>1]
    ticks+=1
work=sum(durations)
assert static_ticks==8 and ticks==6
print('static ticks',static_ticks,'continuous ticks',ticks,'timeline',timeline)
print('slot utilization',work/(static_ticks*capacity),work/(ticks*capacity),
      'throughput ratio',static_ticks/ticks)
assert math.isclose(work/(static_ticks*capacity),.625)
assert math.isclose(work/(ticks*capacity),5/6)
```

手算同样得到静态两组各4轮，共8；连续第一槽先做长度1、1、4，第二槽做长度4，因此6轮完成。总有效Token10，槽位利用率62.5%→83.3333%，吞吐比8/6=1.3333。若请求全等长或到达稀疏，收益可能不同。

## 8. 踩坑实录与六道自测

1. **最大值变了却不缩放旧累加器**：旧指数仍相对旧m，新块相对新m，直接相加必错。分母和加权分子都乘exp(m-m_new)，用跨块最大值变化的用例检查。

2. **精确Attention要求逐bit相等**：分块顺序改变浮点舍入。与稳定全矩阵参考用合理容差比较，另测因果mask、尾块和极端logits，而非只测一个随机输入。

3. **分页等于没有任何浪费**：尾部内部碎片和页表仍存在。根据真实请求长度分布计算尾块浪费，观察块大小对容量、访存和共享的影响。

4. **仿真槽位占用当GPU利用率**：脚本没有模拟矩阵大小、带宽或kernel。只报告调度模型中的槽位利用率；真实性能用目标引擎与设备测量。

5. **吞吐变高却忽略P99**：更大batch或长prefill可能让交互请求等待更久。限制每轮Token预算，比较TTFT、TPOT和尾延迟后再决定调度配置。

6. **服务最大长度超过KV预算**：模型支持长窗不意味着当前并发可容纳。按最大生成保留缓存，处理取消与超时回收，并测试共享块的引用计数和写时复制。

1. **问：FlashAttention近似删除注意力吗？** 答：不是，数学目标是同一稠密Attention，浮点顺序有误差。
2. **问：第二块m变大为何缩旧累积？** 答：旧指数相对旧m，新块相对新m，要统一尺度。
3. **问：分页能完全消除浪费？** 答：不能，尾块与管理元数据仍有开销。
4. **问：Continuous Batching改模型输出吗？** 答：主要改调度，若数值和采样条件一致，目标数学不变。
5. **问：本例吞吐增多少？** 答：相同10Token工作，8轮降6轮，比值4/3，仅在给定仿真假设下。
6. **问：Chunked Prefill一定降低所有延迟？** 答：不，需在公平调度、吞吐和TTFT/TPOT间实测权衡。

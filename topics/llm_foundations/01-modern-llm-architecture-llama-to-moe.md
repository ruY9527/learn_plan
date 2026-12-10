# 01 现代LLM架构：RoPE、GQA、门控前馈与稀疏专家

> [导航](README.md) · [上一章](00-tokenization-and-llm-paradigm.md) · [下一章](02-pretraining-scaling-laws-and-long-context.md)。分词与架构支柱：把基础Transformer改造成适合大规模自回归与缓存的系统。

## 1. 现代Decoder不是原始翻译Transformer删掉一半就结束

Decoder-only用因果目标统一续写与条件生成，适合大规模训练和KV复用；但“所有任务都必须Decoder-only”“它天然最高效”都不是定理。Encoder和Encoder-Decoder仍适合表征与特定条件任务。这里聚焦一类LLaMA式基线，再说明变化的成本。

```mermaid
flowchart TD
  X["残差输入 B,T,D"] --> N["Pre-RMSNorm"] --> A["Q/K加RoPE，GQA因果Attention"]
  A --> R["残差相加"]
  X --> R
  R --> N2["RMSNorm"] --> F["SwiGLU：gate、up、down"] --> Y["残差相加"]
  R --> Y
```

## 2. Pre-RMSNorm与SwiGLU的精确形状

RMSNorm对最后特征维D计算$r=\sqrt{D^{-1}\sum_i x_i^2+\epsilon}$，输出$y_i=g_i x_i/r$，g:(D,)。它不减均值，和LN对整体平移的行为不同。用FP32计算归约再转回输入dtype可减少低精度误差；是否更快取决于实现与模型，不能承诺固定10%—20%。

SwiGLU对行输入X:(B,T,D)用gate/up:(D,M)、down:(M,D)：

$$
F(X)=[\operatorname{SiLU}(XW_g)\odot(XW_u)]W_d.
$$

三个矩阵参数3DM；普通两投影、隐藏4D的FFN参数8D²。若只为相同参数预算，令3DM=8D²，得到M=8D/3，再按硬件对齐取整。具体模型可选择不同预算：本章8B配置M=14336=3.5D，不是8D/3，不能拿预算推导强行改真实配置。

## 3. RoPE：给每对坐标一只旋转手表

二维旋转矩阵为

$$
R(\phi)=\begin{bmatrix}\cos\phi&-\sin\phi\\\sin\phi&\cos\phi\end{bmatrix}.
$$

位置m的Query为R(mθ)q，位置n的Key为R(nθ)k。利用$R(a)^T=R(-a)$与$R(a)R(b)=R(a+b)$，可逐步得到

$$
\langle R(m\theta)q,R(n\theta)k\rangle
=q^TR(-m\theta)R(n\theta)k
=q^TR((n-m)\theta)k.
$$

所以位置变换的影响仅依赖相对差n-m；并非说q、k内容和任何绝对位置因素都消失。多维时按坐标对用不同频率，常见$\omega_i=base^{-2i/d_h}$。高频转得快，区分局部位置；低频波长长，提供较慢变化。超长外推仍需训练与缩放验证。

手算q=k=(1,0)，θ=π/6，m=2、n=5。旋转后q=(1/2,√3/2)，k=(-√3/2,1/2)，内积$-\sqrt{3}/4+\sqrt{3}/4=0$。右式是$\cos((5-2)π/6)=\cos(π/2)=0$。两位置同时加7，相对差仍3，结果不变。

本章基线只旋转Q/K，V保存被加权的内容；不同架构可能有其他位置设计，不能把此实现规则扩大成所有模型的绝对禁令。加载权重还要匹配偶奇配对或分半配对约定，公式相似也可能不兼容。

## 4. MHA、MQA与GQA：共享参考书，而不是共享问题

| 方法 | Query头 | KV头 | Q投影 | 每层K、V投影各自 | KV占用相对MHA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| MHA | h_q | h_q | D×h_qd_h | D×h_qd_h | 1 |
| MQA | h_q | 1 | 同左 | D×d_h | 1/h_q |
| GQA | h_q | h_kv | 同左 | D×h_kvd_h | h_kv/h_q |

h_q需能分成h_kv组。每组Query共享K/V，Query仍不同，Attention权重也可不同。h_q=32、h_kv=8时，缓存变原来的1/4，节约75%；端到端最大并发不一定恰好4倍，因为权重、工作区、调度和其他缓存也占内存。

MLA把部分KV信息压进较低维潜在表示，再结合位置路径和投影重构/吸收减少缓存；它不是简单把KV头数改成1。不同模型需按自己的压缩与位置维度算缓存，不能把GQA公式直接套到所有MLA实现。

```mermaid
flowchart LR
  Q["多Query头，问题各不相同"] --> M["MHA：每头独立K/V"]
  Q --> G["GQA：若干Query共享一组K/V"]
  Q --> U["MQA：全部Query共享一组K/V"]
  T["Token表示"] --> R["MoE Router：Top-k"] --> E1["选中专家1"]
  R --> E2["选中专家2"]
  E1 --> S["加权求和，可加共享专家"]
  E2 --> S
```

## 5. 8B配置逐模块参数账本

固定L=32、D=4096、h_q=32、h_kv=8、d_h=128、M=14336、V=128256，无线性bias，输入输出Embedding不共享。该结构参数可从[公开配置镜像](https://huggingface.co/NousResearch/Meta-Llama-3-8B/blob/main/config.json)核对，以下总数由公式独立计算。

| 模块 | 每层展开 | 参数 |
| :--- | :--- | ---: |
| Q | 4096×4096 | 16777216 |
| K | 4096×1024 | 4194304 |
| V | 4096×1024 | 4194304 |
| O | 4096×4096 | 16777216 |
| Attention合计 | Q+K+V+O | 41943040 |
| SwiGLU | 3×4096×14336 | 176160768 |
| 两个RMSNorm | 2×4096 | 8192 |
| 每个Block | 三部分相加 | 218112000 |
| 32层 | 32×218112000 | 6979584000 |
| 单Embedding/Head | 128256×4096 | 525336576 |

最终Norm4096，两个独立词表矩阵1050673152，总计$6979584000+1050673152+4096=8030261248$参数，约8.03026B。FP16仅权重16060522496字节；这不是训练或长上下文服务的全部内存。

## 6. MoE：总医院很大，一次只接诊少数专家

Router把每个Token的D维表示映射为E个分数，选Top-k专家并加权输出。总参数包括所有专家，激活参数只包括当前Token使用的专家及共享部分。它省的是每Token部分计算，并不自动消除所有权重存储；专家可分片或offload，但会付出通信/传输成本。

如果六个Token路由给四个专家，计数为4、2、0、0，两个专家闲置而一个过载。容量限制可能丢Token或重路由，all-to-all通信和长尾延迟会损害收益。辅助均衡损失利用分配比例与路由概率约束偏载；无辅助损失的动态偏置与共享专家也是不同方法，不能把“无辅助”误读成不需要平衡。

MoE常见总/激活参数标签不能简单相除当速度倍数，Attention、路由、共享专家、通信和内存仍在。对部署而言，模型是否能加载、每设备放哪些专家、请求分布和batch大小都重要。

### 6.1 从路由分数到负载均衡

把专家看作分诊台：Router给的是倾向，真正排队的却是Top-k后的离散任务。令一个Token的路由分数为z，先求$p_e=\exp z_e/\sum_j\exp z_j$，选集合K，再用集合内归一化权重$g_e=p_e/\sum_{j\in K}p_j$，输出$\sum_{e\in K}g_eE_e(x)$。这是一个明确的Top-k归一化变体；其他模型可能在选取和归一化次序上不同。

对Top-1教学例，定义f_e为实际分配给专家e的Token比例，P_e为batch平均软路由概率，一类辅助损失为$L_{bal}=\alpha E\sum_e f_eP_e$。四个专家、六个Token的计数[4,2,0,0]给f=[2/3,1/3,0,0]；若平均软概率P=[0.5,0.3,0.1,0.1]，内积为1/3+1/10=13/30，损失为26α/15。完全均匀时f=P=[1/4,1/4,1/4,1/4]，损失为α。

这个例子说明软概率与硬分配需要一起看。f经过Top-k通常不直接可微，训练主要通过P等可微路径推动Router；负载指标本身仍应单独监控。均衡项过强也可能压制有益的专门化，因此同时看任务loss、专家使用分布、溢出率与通信等待。

## 7. 完整代码：现代LLaMA式Block与RoPE断言

独立运行，微型尺寸验证数学和梯度，不加载8B权重。GQA的repeat_interleave是清楚的教学实现，真实融合kernel应避免把小KV缓存永久复制为h_q份。

```python
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(7)

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__(); self.weight = nn.Parameter(torch.ones(dim)); self.eps = eps
    def forward(self, x):
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True)+self.eps)
        return normalized.to(x.dtype) * self.weight

def apply_rope(x, positions, base=10000.):
    # x: B,H,T,dh；每一对相邻坐标独立旋转。
    dh = x.shape[-1]
    if dh % 2:
        raise ValueError('head维必须为偶数')
    inv = base ** (-torch.arange(0, dh, 2, device=x.device, dtype=x.dtype)/dh)
    angle = positions.to(x.dtype)[:, None] * inv[None, :]
    c, s = angle.cos()[None, None], angle.sin()[None, None]
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even*c-odd*s, even*s+odd*c], dim=-1).flatten(-2)

class GQA(nn.Module):
    def __init__(self, dim, heads=8, kv_heads=2):
        super().__init__()
        if dim % heads or heads % kv_heads:
            raise ValueError('维度或头分组不整除')
        self.h, self.kv, self.dh = heads, kv_heads, dim//heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, kv_heads*self.dh, bias=False)
        self.v = nn.Linear(dim, kv_heads*self.dh, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
    def forward(self, x):
        b, t, d = x.shape
        q = self.q(x).reshape(b,t,self.h,self.dh).transpose(1,2)
        k = self.k(x).reshape(b,t,self.kv,self.dh).transpose(1,2)
        v = self.v(x).reshape(b,t,self.kv,self.dh).transpose(1,2)
        positions = torch.arange(t, device=x.device)
        q, k = apply_rope(q, positions), apply_rope(k, positions)
        k = k.repeat_interleave(self.h//self.kv, dim=1)
        v = v.repeat_interleave(self.h//self.kv, dim=1)
        out = F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0)
        return self.o(out.transpose(1,2).reshape(b,t,d))

class SwiGLU(nn.Module):
    def __init__(self, dim):
        super().__init__(); hidden = math.ceil((8*dim/3)/64)*64
        self.gate = nn.Linear(dim,hidden,bias=False)
        self.up = nn.Linear(dim,hidden,bias=False)
        self.down = nn.Linear(hidden,dim,bias=False)
    def forward(self,x):
        return self.down(F.silu(self.gate(x))*self.up(x))
class Block(nn.Module):
    def __init__(self,dim):
        super().__init__(); self.n1=RMSNorm(dim); self.n2=RMSNorm(dim)
        self.attn=GQA(dim); self.ffn=SwiGLU(dim)
    def forward(self,x):
        x=x+self.attn(self.n1(x))
        return x+self.ffn(self.n2(x))

net=Block(256)
x=torch.randn(2,16,256)
y=net(x); assert y.shape==x.shape
y.square().mean().backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
q,k=torch.randn(1,1,1,32,dtype=torch.float64),torch.randn(1,1,1,32,dtype=torch.float64)
dot1=(apply_rope(q,torch.tensor([2]))*apply_rope(k,torch.tensor([5]))).sum()
dot2=(apply_rope(q,torch.tensor([9]))*apply_rope(k,torch.tensor([12]))).sum()
torch.testing.assert_close(dot1,dot2,atol=1e-12,rtol=1e-12)
params=32*(41943040+176160768+8192)+2*128256*4096+4096
assert params==8030261248
print('block',y.shape,'RoPE shift error',abs(dot1-dot2).item(),'8B params',params)
```

## 8. 踩坑实录与六道自测

1. **SwiGLU仍取4D却声称预算不变**：三个投影在4D时是12D²，已超过普通4D FFN的8D²。先用3DM列参数，再根据实际配置和硬件对齐取M。

2. **预算推导覆盖真实模型配置**：8D/3只是相同参数预算的解。读取checkpoint配置中的intermediate_size、bias与tie_word_embeddings，逐模块重算而不按模型名字猜。

3. **RoPE坐标配对与权重不匹配**：相邻偶奇与前后半维配对不是仅改reshape就可互换。加载已训练权重时核对原实现，除相对位置断言外还比较官方参考logits。

4. **展开KV后仍按小缓存算容量**：repeat_interleave便于理解GQA，但永久保存展开结果会失去缓存节省。教学代码用于验证；服务端检查实际cache形状及融合kernel的共享方式。

5. **MoE激活参数当驻留参数**：每步只访问少数专家不代表其他专家不需存储。先列每设备专家、共享层、路由与缓存，再计算offload和all-to-all成本。

6. **只看专家平均负载**：平均值相同仍可能有单步热点与跨设备长尾。记录各专家计数、容量溢出、通信等待和尾延迟，连同任务质量调均衡机制。

1. **问：8D/3来自哪里？** 答：3DM=8D²的参数预算，不是所有模型必须使用的宽度。
2. **问：RoPE内积只依赖位置差是否消除内容？** 答：不是，q、k内容仍在，位置变换部分变成相对差。
3. **问：32Q/8KV省多少缓存？** 答：同长度精度下KV变1/4，省75%，总服务容量不必严格4倍。
4. **问：8B精确参数数？** 答：在本章无bias、双独立词表矩阵假设下8030261248。
5. **问：Top-2专家就只需两专家显存吗？** 答：通常不能，其他专家要驻留、分片或offload，每种都有成本。
6. **问：RMSNorm为何用float归约？** 答：减少低精度平方与归约误差，再按接口转回计算dtype。

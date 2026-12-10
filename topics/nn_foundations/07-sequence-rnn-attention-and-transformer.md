# 07 RNN、Attention 与 Transformer：从速记员到圆桌会议

> [导航](README.md) · [上一章](06-classic-vision-backbones-and-unet.md) · [下一章](08-engineering-debugging-and-ablation.md)。本章属于表达与优化支柱：建立跨位置关系，同时追踪序列长度带来的工程成本。

## 1. 一个固定大小的笔记本

RNN 像逐字听写的速记员，把过去内容不断写进固定大小笔记本。$h_t=\tanh(W_{xh}x_t+W_{hh}h_{t-1}+b)$，列输入 $x_t:(D,1)$、状态 $h_t:(H,1)$、权重 $W_{xh}:(H,D)$、$W_{hh}:(H,H)$。训练时 BPTT 沿时间展开，$\partial h_t/\partial h_{t-1}=\operatorname{diag}(1-h_t^2)W_{hh}$，远期影响包含这些 Jacobian 连乘，仍面临消失与爆炸。梯度裁剪限制爆炸幅度，但不能恢复已经消失的信息。

LSTM 给笔记本加三个门：$f_t,i_t,o_t=\sigma(W[h_{t-1};x_t]+b)$，各门使用独立参数；候选 $\tilde c_t=\tanh(W_c[h_{t-1};x_t]+b_c)$，更新

$$
c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t,\qquad
h_t=o_t\odot\tanh(c_t).
$$

所有状态和门为 `(H,1)`。固定门值的直接细胞路径导数是 $f_t$，加法路径有助于保存信息；完整导数还包含门对输入状态的依赖。GRU 合并状态，用更新门在旧状态与候选状态间插值，并用重置门控制旧信息进入候选的程度，参数较少但能力差异需任务验证。

经典 Seq2Seq 若仅把最后状态交给解码器，会形成固定上下文瓶颈。Bahdanau 加性打分或 Luong 点积打分让每个输出位置重新查询所有编码状态。Attention 因而不是凭空替代记忆，而是提供可访问的状态集合。

```mermaid
flowchart LR
  A["RNN：x1→h1"] --> B["x2 与 h1→h2"] --> C["x3 与 h2→h3"]
  P["Attention：所有 token 同时投影"] --> Q["所有查询与键打分"]
  Q --> V["每个位置加权读取 Value"]
```

## 2. QKV：全员会议里的需求、名片与内容

每个 token 发出 Query（想找什么），每个 token 提供 Key（如何被找到）和 Value（传递什么）。相似度形成权重，再加权内容。不是“找到唯一最相似词”，也不是 Q、K、V 必须相同。

对单头 $X:(B,L,D)$，$W_Q,W_K:(D,d_k)$、$W_V:(D,d_v)$，得到 $Q,K:(B,L,d_k)$、$V:(B,L,d_v)$，于是

$$
S=QK^T/\sqrt{d_k}:(B,L,L),\quad
A=\operatorname{softmax}_{last}(S+M),\quad O=AV:(B,L,d_v).
$$

### 2.1 为什么除以平方根

假设 $q_i,k_i$ 独立、零均值、单位方差，且跨维度不相关，则 $E[q_ik_i]=0$、$\operatorname{Var}(q_ik_i)=E[q_i^2]E[k_i^2]=1$。$q^Tk=\sum_iq_ik_i$ 的方差为 $d_k$，除以 $\sqrt{d_k}$ 后为 1。真实训练不必严格满足独立假设，但该尺度控制避免维度增加时 logits 自然放大、Softmax 过尖。过尖的概率使许多 Jacobian 项 $p_i(\delta_{ij}-p_j)$ 变小。

Padding mask 屏蔽填充键位置；causal mask 屏蔽 j>i 的未来键位置。加法 mask 的屏蔽值为负无穷，Softmax 后概率为 0；加 0 只是保持原分数。全行都被屏蔽会出现未定义归一化，应在构造或实现中处理。

### 2.2 三 token、d_k=4 的完整手算

取 Q=K，三行为 `(2,0,0,0)`、`(0,2,0,0)`、`(0,0,2,0)`，V 三行为 `(1,0,0,0)`、`(0,1,0,0)`、`(1,1,0,0)`。点积矩阵对角 4、其余 0；除以 $\sqrt4=2$ 后为对角 2、其余 0。每行分母 $e^2+1+1=9.38905610$，对角概率 $a=0.78698604$、非对角 $b=0.10650698$，即

$$
A=\begin{bmatrix}a&b&b\\b&a&b\\b&b&a\end{bmatrix},\quad
O=\begin{bmatrix}a+b&2b&0&0\\2b&a+b&0&0\\a+b&a+b&0&0\end{bmatrix}.
$$

输出三行是 `(0.89349302,0.21301396,0,0)`、`(0.21301396,0.89349302,0,0)`、`(0.89349302,0.89349302,0,0)`。例如第一行第一项明确来自 $a×1+b×0+b×1$，第二项来自 $a×0+b×1+b×1$。

加因果 mask 后，第一行只允许自己，权重 `(1,0,0)`，输出 `(1,0,0,0)`；第二行分母为 $1+e^2=8.38905610$，权重 `(0.11920292,0.88079708,0)`，输出同其前两项。第三行无未来位置，权重 `(b,b,a)`，输出仍为 `(0.89349302,0.89349302,0,0)`。Mask 改变了归一化分母，不是把最终输出后几项清零。

## 3. 多头、位置与块结构

多头将模型维 D 拆为 h 个子空间，$d_k=D/h$。形状路径为 `(B,L,D)→(B,L,h,d_k)→(B,h,L,d_k)`；每头得到 `(B,h,L,L)` 注意力，合并前 transpose 回 `(B,L,h,d_k)`，再 reshape 为 `(B,L,D)`，最后输出投影。固定 D 时主要矩阵计算量同量级，但显式存储注意力权重随 h 增加，不能说所有成本完全相同。

```mermaid
flowchart TD
  X["X：B,L,D"] --> N["LayerNorm"] --> Q["QKV；拆头 B,h,L,dk"]
  Q --> A["缩放、Mask、Softmax、加权 V"]
  A --> O["合头与输出投影 B,L,D"]
  O --> R["加输入残差"]
  X --> R
  R --> F["LayerNorm → FFN D→4D→D"] --> Y["再加残差"]
  R --> Y
```

没有位置线索且 mask 随置换一致变化时，Self-Attention 对置换矩阵 P 满足 $\operatorname{Attn}(PX)=P\operatorname{Attn}(X)$。因为 Q、K、V 同步置换，分数变成 $PSP^T$，按行 Softmax 也相应置换。它知道内容关系，却无法凭自身确定原先词序。

正弦位置编码用 $PE(pos,2i)=\sin(pos/10000^{2i/D})$、$PE(pos,2i+1)=\cos(pos/10000^{2i/D})$；可学习位置向量直接为每个位置设参数。RoPE 在 Q、K 的二维子空间按位置旋转，使内积包含相对位移信息；不同位置策略有不同长度外推边界，不能无验证延长训练长度。

Pre-LN 是 $u=x+\operatorname{Attn}(LN(x))$，$y=u+FFN(LN(u))$；Post-LN 是 $u=LN(x+\operatorname{Attn}(x))$，第二子层同理。Pre-LN 的残差路径更直接，常用于稳定深层训练，Post-LN 也可配合初始化与调度有效训练，不是过时即不可用。FFN 在每个 token 上独立做非线性升降维，与跨 token 交互的注意力互补；“键值记忆库”是理解视角，不是全部数学定义。

| 范式 | 可见范围 | 典型用途 | 注意点 |
| :--- | :--- | :--- | :--- |
| Encoder-only | 通常双向 | BERT 表征、ViT 分类 | 不适合直接无掩码下一词生成 |
| Decoder-only | 因果历史 | GPT 类自回归生成 | 训练并行，生成逐 token |
| Encoder-Decoder | 输入双向，输出因果并交叉读取输入 | 翻译、条件生成 | cross-attention Q 与 K/V 来自不同序列 |

## 4. ViT：把图像变为一串局部证据

用 `Conv2d(3,D,kernel_size=P,stride=P)` 等价于对每个不重叠 patch 展平后做共享线性投影。32×32 图像 P=8 得 4×4=16 个 token，再加 CLS 是 17。位置向量形状 `(1,17,D)`，广播 batch。若 H,W 不能被 P 整除，必须明确裁剪或填充策略。

```mermaid
flowchart LR
  X["B,3,32,32 图像"] --> P["P=8 的 Conv：B,D,4,4"]
  P --> T["flatten+transpose：B,16,D"]
  T --> C["加 CLS 与位置：B,17,D"]
  C --> E["Transformer Encoder"] --> H["CLS 线性分类"]
```

| 方面 | CNN | 全局 ViT |
| :--- | :--- | :--- |
| 先验 | 局部、共享、近似平移等变 | 全局动态关系，位置需显式提供 |
| 长度成本 | 固定核下空间位置线性增长 | 注意力部分对 token 数平方增长 |
| 数据 | 局部先验常提高小数据效率 | 通常更依赖数据、预训练与增强 |
| 限制 | 长程交互需深度或扩展结构 | 高分辨率注意力显存开销大 |

这里复杂度比较固定通道和核宽；完整模型还含投影与 FFN 的 $O(LD^2)$。Swin 用窗口和跨窗口连接限制成本；ConvNeXt 改造卷积块与训练；Mamba 类状态空间结构在其扫描设定下提供近线性序列计算，但机制和可用任务不同，不能仅以复杂度取代精度评价。

## 5. 手写 MHA、Pre-LN Block 与 MiniViT

独立运行。布尔 mask 约定 True=允许；这与部分高层模块的布尔 mask 约定相反，因此不能原样混用。官方 [scaled dot product attention 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) 同样要求注意 mask 语义及 dropout 设置。

```python
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
torch.manual_seed(7)

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        if dim % heads:
            raise ValueError('dim 必须可被 heads 整除')
        self.heads, self.dk = heads, dim // heads
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
    def forward(self, x, attn_mask=None):
        b, length, dim = x.shape
        qkv = self.qkv(x).reshape(b, length, 3, self.heads, self.dk)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        score = q @ k.transpose(-2, -1) / self.dk ** 0.5
        if attn_mask is not None:
            if attn_mask.dtype != torch.bool:
                raise TypeError('本实现 mask 使用 bool，True 表示允许')
            if not attn_mask.any(dim=-1).all():
                raise ValueError('不能屏蔽某查询的所有键')
            score = score.masked_fill(~attn_mask, float('-inf'))
        a = score.softmax(-1)
        self.last_attention = a.detach()
        out = (a @ v).transpose(1, 2).reshape(b, length, dim)
        return self.proj(out)

class TransformerBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, heads)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
    def forward(self, x, attn_mask=None):
        x = x + self.attn(self.n1(x), attn_mask)
        return x + self.ffn(self.n2(x))

class MiniViT(nn.Module):
    def __init__(self, dim=32, patch=8, size=32):
        super().__init__()
        if size % patch:
            raise ValueError('图像大小必须可被 patch 整除')
        self.size = size
        self.patch = nn.Conv2d(3, dim, patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, (size // patch) ** 2 + 1, dim) * 0.02)
        self.block = TransformerBlock(dim, 4)
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, 10)
    def forward(self, x):
        if x.shape[-2:] != (self.size, self.size):
            raise ValueError('输入大小与位置表不匹配')
        t = self.patch(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(x), -1, -1), t], 1) + self.pos
        return self.head(self.norm(self.block(t))[:, 0])

net = MiniViT()
out = net(torch.randn(2, 3, 32, 32))
nn.functional.cross_entropy(out, torch.tensor([1, 3])).backward()
a = net.block.attn.last_attention
print('logits', out.shape, 'attention', a.shape, 'row sums', a.sum(-1))
torch.testing.assert_close(a.sum(-1), torch.ones_like(a.sum(-1)))
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())

attn = MultiHeadSelfAttention(8, 2).eval()
x = torch.randn(1, 3, 8)
mask = torch.ones(3, 3, dtype=torch.bool).tril()
with torch.no_grad():
    y1 = attn(x, mask)
    x[:, 2] += 100
    y2 = attn(x, mask)
torch.testing.assert_close(y1[:, :2], y2[:, :2])
print('causal test passed')
```

行和在浮点计算中应按容差等于 1，而非使用精确相等判断。注意力 dropout 若存在，训练时 dropout 后的权重单次行和未必为 1；上面的实现没有加入它。

## 6. Attention 的反向与计算瓶颈

### 6.1 从输出责任逐级回到 Q、K、V

省去 batch/head 轴，设 A:(L,L)、V:(L,d_v)、O=AV，上游 G:(L,d_v)。矩阵乘法给 $g_V=A^TG:(L,d_v)$，$g_A=GV^T:(L,L)$。对每行 a 的 Softmax，已知上游向量 u，局部导数展开后为 $g_{s_j}=a_j(u_j-\sum_ia_iu_i)$。因此不需要显式构造每行 L×L Jacobian，只需点积、广播和逐元素乘法。

再用 $S=QK^T/\sqrt{d_k}$，得到 $g_Q=g_SK/\sqrt{d_k}:(L,d_k)$，$g_K=g_S^TQ/\sqrt{d_k}:(L,d_k)$。被 mask 的位置在正确实现下不会贡献分数梯度；若 mask 被错误乘0而非在 Softmax 前屏蔽，归一化路径就不同。继续回传投影层时，Q/K/V 三条对 X 的贡献还要相加，这与第02章共享输入的多分支规则完全一致。

### 6.2 多头并不消除平方项

L=1024、h=8、B=2 时，显式注意力权重有 $2×8×1024²=16777216$ 个元素；FP32 单这一张量64MiB，L增至2048后变成256MiB。实际反向还需其他缓存。缩小每头宽度可以改变点积成本，却没有消除 L×L 的权重矩阵。某些融合注意力实现通过分块和重计算避免完整落盘，数学目标仍是同一注意力，不能据此把所有计算都说成线性。

因果生成使用 KV cache 保存过去键和值，避免每次重算整个历史投影；每生成新 token 仍需与已有键交互。缓存随上下文增长，还受 batch 和层数影响。训练阶段同时计算所有位置，而推理时未来 token 尚未知，二者的并行性与主要瓶颈不同。

### 6.3 两个实用反例

若没有位置编码与因果约束，将一串 token 置换，再把输出按相反置换还原，结果应一致到浮点误差；若不一致，检查是否混入位置、mask 或随机 dropout。反过来，因果 mask 固定在位置坐标上时，随意打乱词序已改变可见历史，所以不能再要求同一种置换等变性。

若给所有 Key 添加同一个向量 c，每个 Query 的所有分数都增加同一标量 $q^Tc$，该行 Softmax 不变；给所有 Value 添加同一向量 c，则因行权重和为1，输出每行也增加 c。这两个小性质可用来设计单元级 sanity check，帮助定位错误的 Softmax 轴和广播轴。

检查padding时，还要分清屏蔽键和屏蔽损失：屏蔽填充键可阻止其他位置读取无效内容，但填充查询本身仍可能产生输出。若任务不应监督填充位置，损失也需按有效token掩码归约，并除以实际有效元素数，而不是包含padding的固定长度。这两种mask解决不同问题。

## 7. 避坑专栏

1. Mask 的 True 在不同 API 中含义不同，必须用一个未来 token 干预测试确认。
2. 全行负无穷使 Softmax 无法归一化，padding query 也应妥善处理。
3. `transpose` 后直接 view 可能不兼容，合头使用 reshape 或先 contiguous。
4. token 数翻倍，显式注意力矩阵元素增加四倍；图像边长翻倍时 patch 数增四倍，注意力元素增十六倍。
5. 位置编码长度不匹配不能靠错误广播解决，需明确插值或长度策略。
6. 训练可并行不代表自回归生成全并行；未来 token 尚未产生，生成仍逐步进行。

## 8. 六道自测与答案

1. **问：LSTM 加法路径保证永久记忆吗？** 答：不。遗忘门持续小于 1 时仍衰减，完整状态还受到门依赖和训练数据影响。
2. **问：d_k=64 时缩放因子多少？** 答：除以 8，使独立单位方差假设下点积方差由 64 降到 1。
3. **问：D=96、h=3，每头多宽？** 答：32；Q 变成 `(B,3,L,32)`，注意力为 `(B,3,L,L)`。
4. **问：本例第二行因果权重为什么不是原行简单清零？** 答：屏蔽第三项后分母从 $e^2+2$ 变为 $e^2+1$，其余权重必须重新归一化。
5. **问：32 图像、patch 4、加 CLS，序列多长？** 答：8×8+1=65，单头注意力含 4225 个元素每样本。
6. **问：CLS 是唯一分类方式吗？** 答：不是，还可聚合 patch token；选择会改变结构与训练配方，应控制其他条件比较。

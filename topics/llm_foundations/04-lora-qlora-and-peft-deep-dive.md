# 04 LoRA与QLoRA：冻结正文，学习低秩修订，再核对合并

> [导航](README.md) · [上一章](03-post-training-sft-dpo-and-grpo.md) · [下一章](05-finetuning-data-engineering-and-practice.md)。PEFT支柱：减少可训练状态，不把冻结基座与激活内存从账本里删掉。

## 1. 修订薄膜与原书

全参微调像重排整本书，LoRA像在正文旁放一层可学习修订薄膜。低秩是对适配增量的结构约束，不是证明所有任务最优改变量必然低秩，也不是保证任意小r都与全参相同。

令线性层存储W₀:(d_out,d_in)，行输入X:(B,d_in)，LoRA的A:(r,d_in)、B:(d_out,r)，缩放s=α/r：

$$
Y=XW_0^T+s(XA^T)B^T,\qquad W_{merge}=W_0+sBA.
$$

只有A、B更新时，基座仍需参与前后向传播到adapter；冻结只是无需保存其参数梯度与优化器状态，不等于基座不占内存或不做计算。

```mermaid
flowchart LR
  X["输入 X"] --> W["冻结 W0"] --> Y["相加输出"]
  X --> A["可训练 A：din→r"] --> B["可训练 B：r→dout"] --> S["乘 alpha/r"] --> Y
  M["eval合并：W0+sBA"] --> I["单路线性推理"]
```

## 2. 初始化、梯度与超参数

设上游G:(B,d_out)，U=XAᵀ:(B,r)。对B的梯度为sGᵀU，对A的梯度为s(GB)ᵀX。A随机、B零使初始BA=0；第一步A梯度为0，B梯度通常非零，B更新后A才能收到信号。若两者都零，二者梯度都为0。并非数学上绝不能两者随机，而是那样不再从原模型函数精确起步。

| 选择 | 作用 | 取舍与验收 |
| :--- | :--- | :--- |
| r | 限制增量秩 | 增大提高容量与状态成本，不保证单调提升 |
| alpha/r | 缩放更新 | 与学习率耦合，比较r时要控制有效尺度 |
| target_modules | 决定适配位置 | q/v小成本，全线性更灵活但更大 |
| dropout | 训练旁路正则 | 合并验算必须eval，关闭随机mask |
| adapter热切换 | 多任务复用基座 | 保留旁路有计算与管理开销 |

所有q/k/v/o和gate/up/down挂LoRA是常见强基线，不是每个任务都必然优于局部适配。任务、数据和预算决定选型；不能把目标模块少直接当loss不降唯一原因。

## 3. 两组精确参数手算

单个4096×4096基座有16777216参数。r=16时A为16×4096=65536，B为4096×16=65536，共131072。比例131072/16777216=1/128=0.78125%，参数数目少128倍。冻结基座仍保留原权重，这不是整个模型存储压缩128倍。

对第01章8B配置，每层LoRA参数：Q和O各16×(4096+4096)=131072；K和V各16×(4096+1024)=81920；四个Attention投影共425984。三个FFN投影各16×(4096+14336)=294912，共884736。每层1310720，32层总41943040，约占8.030B的0.5223%。未适配Embedding与LM Head。

若adapter训练状态按16字节/参数预算，共671088640字节=0.671089GB=0.625GiB；仅Adam m/v按8字节为335544320字节=0.335544GB。不能把“优化器状态低于0.5GB”错写为全部adapter状态低于0.5GB。

## 4. QLoRA：存储低精度，计算另有dtype

[QLoRA](https://arxiv.org/abs/2305.14314)把冻结基座量化存储，让梯度穿过其计算路径去更新LoRA，关键包括NF4、double quantization和paged optimizers。原论文演示65B在48GB单卡微调，不能改写成任何70B都能24GB训练。

| 机制 | 节省什么 | 不保证什么 |
| :--- | :--- | :--- |
| NF4 | 对近正态权重分布使用非均匀4-bit码本 | 所有权重都严格正态、所有任务无损 |
| Double quantization | 再压缩块尺度等元数据 | 所有元数据消失，固定0.37bit适用所有布局 |
| Paged optimizer | 用统一内存处理部分状态峰值 | 激活峰值自动全部解决，换出没有时延 |
| BF16/FP16 compute | 反量化或融合计算的运算精度 | NF4存储就能直接4-bit完成所有训练算术 |

```mermaid
flowchart TD
  W["冻结权重"] --> Q["块量化NF4与尺度"] --> D["尺度再量化"]
  D --> C["按计算dtype进行矩阵运算"] --> L["梯度更新LoRA"]
  L --> O["优化器状态，分页可缓解部分峰值"]
```

### 4.1 8B的量化账本不能只写“约4GB”

若所有8030261248参数都理想4-bit，裸码为4015130624字节，尚无尺度、对齐或未量化层。实际常仅量化Block线性层：其参数6979321856，裸码3489660928字节；独立词嵌入、LM Head与Norm共1050939392参数，BF16为2101878784字节。

再用教学布局“每64个线性权重存一个8-bit尺度”估计尺度109051904字节，则此简化基座共$3489660928+109051904+2101878784=5700591616$字节，约5.70059GB；外层尺度、对齐和kernel工作区另计。它解释了为什么不能把4.5GB当任何8B QLoRA的固定事实。加adapter状态约0.671GB后仍未计激活。

## 5. rsLoRA、DoRA与合并边界

rsLoRA用α/√r调整随rank变化的尺度，DoRA将幅值与方向分开适配，LoRA+给A、B不同学习率。它们改变参数化与优化，不是任何任务免费提高精度的开关。比较时保持数据、预算、目标模块和有效缩放清楚。

| 方案 | 参数化变化 | 多出的工程检查 |
| :--- | :--- | :--- |
| LoRA | W₀+(α/r)BA | rank、模块覆盖、缩放与合并容差 |
| QLoRA | 低精度冻结W₀+浮点adapter | 量化范围、尺度元数据、计算dtype与反量化误差 |
| rsLoRA | 用α/√r替换α/r | 相同α与学习率不代表相同有效更新尺度 |
| DoRA | 将方向适配与幅值学习分开 | 幅值参数、归一化、支持模块和合并实现 |

DoRA可把每个输出方向的权重写成$W=m\odot V/\lVert V\rVert$，V由基座方向加低秩更新形成，m单独学习幅值。范数沿哪个轴、是否含bias等细节必须与层存储布局一致。它不是简单再给LoRA加一个全局scalar。rsLoRA则针对rank变化时更新尺度的行为：r从16变64且α固定，α/r缩小4倍，α/√r缩小2倍；是否改善结果仍看受控实验。

普通浮点LoRA在eval时可以代数合并，函数在实数域相同，浮点乘加顺序会产生小误差；不能要求逐bit相等。QLoRA合并到量化权重还涉及反量化和再量化，可能改变误差，通常先用可承载的浮点基座合并或保留adapter运行，并重新验收。合并后不再热切换adapter，业务灵活性与旁路开销有取舍。

## 6. 从零手写LoRALinear并验算

独立运行，使用float64降低数值噪声，dropout仅用于训练。merge有幂等保护，合并后不继续叠加旁路；代码分别核对初始函数、首步梯度和合并前后误差。

```python
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
torch.manual_seed(7)

class LoRALinear(nn.Module):
    def __init__(self,din,dout,r=4,alpha=8,dropout=.1):
        super().__init__()
        self.base=nn.Linear(din,dout,bias=False)
        self.base.weight.requires_grad_(False)
        self.A=nn.Parameter(torch.randn(r,din)/math.sqrt(din))
        self.B=nn.Parameter(torch.zeros(dout,r))
        self.scale=alpha/r;self.drop=nn.Dropout(dropout);self.merged=False
    def forward(self,x):
        y=self.base(x)
        return y if self.merged else y+self.scale*F.linear(F.linear(self.drop(x),self.A),self.B)
    @torch.no_grad()
    def merge_weights(self):
        if self.training:
            raise RuntimeError('合并前先eval，保证没有随机dropout')
        if not self.merged:
            self.base.weight.add_(self.scale*(self.B@self.A))
            self.merged=True

layer=LoRALinear(16,12).double()
x=torch.randn(8,16,dtype=torch.float64)
torch.testing.assert_close(layer(x),layer.base(x))
loss=(layer(x)-torch.randn(8,12,dtype=torch.float64)).square().mean()
loss.backward()
assert layer.base.weight.grad is None
assert layer.A.grad.abs().sum()==0 and layer.B.grad.abs().sum()>0
opt=torch.optim.AdamW([layer.A,layer.B],lr=.01)
opt.step();opt.zero_grad(set_to_none=True)
layer.eval()
before=layer(x).detach()
layer.merge_weights();after=layer(x).detach()
error=(before-after).abs().max().item()
assert torch.allclose(before,after,atol=1e-6,rtol=1e-6)
layer.merge_weights()
torch.testing.assert_close(after,layer(x))
lora=32*16*(2*(4096+4096)+2*(4096+1024)+3*(4096+14336))
assert lora==41943040
print('merge max error',error,'adapter params',lora,'16-byte state GiB',lora*16/2**30)
```

## 7. 调参和验收

先用少量样本确认mask、模板和梯度，再比较目标模块、rank、缩放与学习率。LoRA常用学习率可能高于全参，但没有固定10倍规则；数据量、优化器和有效batch都会改变范围。val loss、任务分数、通用回归和格式合规一起看。

gradient checkpointing减少激活存储，不直接压缩基座；use_cache通常在训练时关闭，避免与重计算及内存目标冲突。保存adapter同时保存基座标识、精确revision、tokenizer和模板。加载了“同系列”不同权重的基座，并不等于恢复了训练时函数。

## 8. 踩坑实录与六道自测

1. **A和B都初始化为零**：两条梯度都被另一零因子阻断。令一个随机、另一个零，先核对初始函数与基座一致，再检查首步哪一项收到梯度。

2. **冻结等于不占内存**：基座仍要存储和参与计算，激活也仍可能很大。分别统计冻结权重、adapter训练状态、激活和临时缓冲，不能只报可训练参数。

3. **训练态直接合并验算**：dropout使旁路随机，合并后的固定线性层不可能逐样本匹配这种随机函数。先eval，并固定输入、dtype与容差。

4. **二次merge重复添加更新**：反复调用无保护的加法会得到W₀+2sBA。维护merged状态，第二次调用必须保持函数不变；合并后停用旁路。

5. **量化合并当浮点恒等式**：再量化会带来新舍入与尺度变化。先确定导出格式，分别评估原adapter、浮点合并和再次量化路径的质量与内存。

6. **只有adapter没有基座版本**：同系列不同revision可能已改变基础函数。保存基座标识、revision、目标模块、模板和tokenizer，重载后用固定输入回归。

1. **问：首步A为何没梯度？** 答：对A梯度含B，初始B=0；B先更新后A才有信号。
2. **问：4096层r16占比？** 答：131072/16777216=0.78125%，不包括基座存储。
3. **问：8B全Block线性LoRA参数？** 答：本配置41943040，不含词表适配。
4. **问：NF4是计算dtype吗？** 答：主要是冻结权重存储格式，计算和归约使用相应浮点或融合实现。
5. **问：无额外推理开销何时成立？** 答：普通浮点adapter正确合并且无需动态切换时，线性层形状不增加；量化需另测。
6. **问：QLoRA保证24GB跑70B？** 答：不，参数、未量化层、序列、激活和优化器都决定容量。

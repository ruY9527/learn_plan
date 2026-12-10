# 02 预训练、长上下文与分片：先把算力和内存分开记账

> [导航](README.md) · [上一章](01-modern-llm-architecture-llama-to-moe.md) · [下一章](03-post-training-sft-dpo-and-grpo.md)。预训练支柱：宏观预算、数据质量、位置扩展和分布式状态是不同控制面。

## 1. 大脑、书和预算要一起分配

只增参数却不给足数据，像买巨大书架只读一本书；只增数据却容量不足也会受限。[Chinchilla研究](https://arxiv.org/abs/2203.15556)中的Scaling laws是在特定实验范围内拟合的损失与规模关系，不是适用于所有架构、数据和任务的自然常数。“约20 Token/参数”是一类计算最优经验，不是必须遵守的训练配方。

## 2. 数据流水线决定预算花在哪

先解析和规范编码，过滤明显乱码、垃圾重复和低质量文本，再做精确与近似去重、来源与权限审计、数据混合和去污染。Exact hash识别完全相同文本，MinHash等近似方法识别相似片段；阈值过低会删掉合法相似内容，过高会留下大量重复。

训练集与评测集去污染按文档、题目、代码仓库和时间等边界处理；仅逐行随机切分可能把同源资料分进两侧。代码、数学、网页和书籍的比例应由目标与验证决定，不能把“代码训练一定提高所有推理”写成普遍因果结论。

重复样本会改变有效采样权重。某个网页出现100次，不等于提供100份独立知识；也不是所有重复都绝对有害，关键是数据分布与训练预算是否被不合理支配。记录原始来源、过滤规则、去重版本和最终Token数，才能复查模型差异。

## 3. 6ND算力：先声明近似范围

对稠密Transformer，一种常用粗估为$C\approx6ND$，N是参数数，D是训练Token数。它主要捕捉前向和反向线性层成本，长序列Attention、Embedding、重计算、MoE通信和优化器等不全部包含。因此是预算起点，不是逐算子精确FLOPs。

手算7B、1T Token：$N=7×10^9,D=10^{12}$，$C=6×7×10^9×10^{12}=4.2×10^{22}$ FLOPs。以教学峰值1000TFLOP/s、MFU=0.4为例，有效吞吐$4×10^{14}$ FLOP/s，时间$1.05×10^8$秒=29166.6667 GPU小时。8卡理想线性并行需3645.8333小时，约151.91天；通信、故障和数据等待使墙钟时间更长。

这里1000TFLOP/s是接近H100 SXM稠密FP16峰值的取整假设，不能与含稀疏加速的数字混用；真实SKU参考[NVIDIA H100架构资料](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c)。MFU也必须注明采用的模型FLOPs口径。

### 3.1 推理最优为何可能选择“过训练”小模型

计算最优只优化某个训练预算下的损失，产品还要重复服务大量推理请求。更小模型多训练一些Token，可能增加一次性训练成本却降低长期推理权重读取、缓存和设备成本。是否值得取决于流量、质量目标、训练数据和生命周期，不是“Token越多永远越好”。

训练质量还受到数据分布和重复影响。达到某比例后继续喂低质量或高度重复数据，不保证沿原有缩放曲线改善。比较模型时必须同时给参数、Token、数据来源、训练配方与评测协议，不能只看N与D两个数。

### 3.2 固定计算预算怎样决定模型与数据配比

把预算想成固定面积的矩形：一边是参数N，一边是Token D。采用一个经验拟合$L=L_\infty+aN^{-\alpha}+bD^{-\beta}$，其中a、b、α、β都必须由相应数据与模型族实验估计。固定C=6ND，先代入D=C/(6N)，得到$L(N)=L_\infty+aN^{-\alpha}+b(6N/C)^\beta$。

对N求导并令零：$-\alpha aN^{-\alpha-1}+\beta b(6/C)^\beta N^{\beta-1}=0$；移项并乘$N^{\alpha+1}$，得到$N^{\alpha+\beta}=\alpha a(C/6)^\beta/(\beta b)$。因此$N\propto C^{\beta/(\alpha+\beta)}$，再由D=C/(6N)得到$D\propto C^{\alpha/(\alpha+\beta)}$。当两个指数接近，N和D都近似随计算量平方根增长。常见配比来自拟合系数和适用范围，不能从6ND单独推导一个普适的20。

## 4. 长上下文：改变位置映射还要补训练与评测

RoPE每对坐标频率$\omega_i=base^{-2i/d_h}$，位置p用角pω。线性插值把p换为p/s，使更长位置压入原角范围，同时降低所有频段的局部分辨率。调大base改变不同维度频率，第一频段i=0不变，低频段变化更显著。NTK-aware是特定缩放构造与分析，不等于随便改一个大数就有可靠长窗。

YaRN类方法分频段处理插值/外推，并配合其他校正与继续训练。具体配置字段、缩放因子和位置语义要与模型权重一致；把另一个模型的rope_theta直接复制过来可能破坏短距与长距表现。

### 4.1 三种缩放的数学区别

线性插值统一使用$\omega'_i=\omega_i/s$。一种静态NTK-aware构造在d_h>2时令$base'=base\,s^{d_h/(d_h-2)}$，所以$\omega'_i=\omega_i s^{-2i/(d_h-2)}$。第0频段不变，最后一对i=d_h/2-1恰好缩小为1/s，中间平滑过渡。动态NTK变体还会让因子随有效长度变化，不能与这个静态式混称同一配置。

YaRN的频段混合可用教学式$\omega'_i=\gamma_i\omega_i+(1-\gamma_i)\omega_i/s$理解：高频更接近原频率，低频更接近插值，中间用过渡带。真实实现还定义如何按训练范围内转数确定过渡、如何进行注意力幅值校正；这个式子只说明频率混合，不代替完整算法。s=4时，线性插值让所有周期变4倍；上述NTK式只让最低频周期变4倍，最高频周期保持不变。配置类型与当前接口参见[Transformers RoPE工具说明](https://huggingface.co/docs/transformers/main/internal/rope_utils)。

```mermaid
flowchart LR
  A["原始RoPE与训练长度"] --> B["位置线性插值：全部角度压缩"]
  A --> C["基频缩放：不同频率变化不同"]
  B --> Y["分频段方法与继续训练"]
  C --> Y
  Y --> E["长短文本、检索、推理与成本评测"]
```

“能接收128K”只是长度接口或训练范围，不代表128K内任意位置证据都能精确利用。要测试不同位置、干扰、多个证据组合和真实业务，而不只测一个藏针数字。更长窗口还增加KV与prefill成本，位置编码技巧不会消除资源账本。

## 5. DDP、ZeRO与FSDP：合租哪些设备

DDP像每个人各买全套家具；ZeRO逐步共享优化器、梯度和权重。以下固定每参数16字节：FP16权重2、FP16梯度2、FP32主权重4、Adam m/v共8。把后面三项合称优化器相关状态12。其他实现可能用FP32梯度或不同主权重布局，要重新列账。

设P参数、n卡，单卡静态状态为：

$$
M_{DDP}=16P,\quad
M_{Z1}=4P+12P/n,\quad
M_{Z2}=2P+14P/n,\quad
M_{Z3}=16P/n.
$$

| 7B、8卡 | 权重 | 梯度 | 主权重+m/v | 单卡合计GB |
| :--- | ---: | ---: | ---: | ---: |
| DDP | 14 | 14 | 84 | 112 |
| ZeRO-1 | 14 | 14 | 10.5 | 38.5 |
| ZeRO-2 | 14 | 1.75 | 10.5 | 26.25 |
| ZeRO-3 | 1.75 | 1.75 | 10.5 | 14 |

这是按总规划明确字节假设重算后的值；42/30GB不能由这组假设直接得到，不能为了对齐示例数字修改算术。若加入额外缓冲或采用别的梯度dtype，应把差异单列。

```mermaid
flowchart TD
  D["DDP：每卡完整权重、梯度、优化器"] --> Z1["ZeRO-1：分片优化器相关状态"]
  Z1 --> Z2["ZeRO-2：再分片梯度"] --> Z3["ZeRO-3：再分片权重"]
  Z3 --> C["更频繁收集/分发，通信与临时缓冲"]
```

FSDP也通过分片和按需all-gather/reduce-scatter减少冗余，具体策略与ZeRO阶段不是每个实现逐字段完全等价。权重分片后，计算时仍需临时取得相关层权重；通信桶、预取和峰值buffer使实际显存高于静态公式。

单个隐藏激活`(1,4096,4096)`用FP16为33554432字节=32MiB；32层仅保存每层一个这样的张量就是1GiB，真实反向还要其他激活。gradient checkpointing用重计算换内存，影响吞吐，不能把静态14GB当训练峰值。

## 6. 完整计算器与波长实验

标准库独立运行，参数含序列长与微批，打印明确的激活下界而非伪造精确峰值。可传`--params 7000000000 --gpus 8 --tokens 1000000000000`改变条件。

```python
import argparse
import math

def memory(params: int, gpus: int, stage: int) -> dict:
    if params <= 0 or gpus <= 0 or stage not in [0,1,2,3]:
        raise ValueError('参数量、GPU数或阶段无效')
    weight = params*2/(gpus if stage == 3 else 1)
    grad = params*2/(gpus if stage >= 2 else 1)
    optimizer = params*12/(gpus if stage >= 1 else 1)
    return {'weight_GB': weight/1e9, 'grad_GB': grad/1e9,
            'master_and_adam_GB': optimizer/1e9, 'total_GB': (weight+grad+optimizer)/1e9}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--params',type=int,default=7000000000)
    ap.add_argument('--gpus',type=int,default=8)
    ap.add_argument('--tokens',type=int,default=1000000000000)
    ap.add_argument('--seq',type=int,default=4096)
    ap.add_argument('--micro-batch',type=int,default=1)
    args=ap.parse_args()
    for stage in range(4):
        print('stage',stage,memory(args.params,args.gpus,stage))
    flops=6*args.params*args.tokens
    gpu_hours=flops/(1000e12*.4)/3600
    print('FLOPs',flops,'GPU-hours',gpu_hours,'ideal wall hours',gpu_hours/args.gpus)
    lower=args.micro_batch*args.seq*4096*32*2
    print('one hidden tensor/layer activation subtotal GiB',lower/2**30)
    for base in [10000,500000,1000000]:
        waves=[2*math.pi*base**(2*i/128) for i in [0,16,32,63]]
        print('base',base,'wavelengths',waves)
    if args.params==7000000000 and args.gpus==8:
        assert [memory(args.params,8,s)['total_GB'] for s in range(4)]==[112,38.5,26.25,14]
        assert math.isclose(gpu_hours,29166.6666666667)

if __name__=='__main__':main()
```

## 7. 踩坑实录与六道自测

1. **用推理权重估训练峰值**：14GB只对应名义7B的FP16权重。先加梯度、主权重、Adam，再加按序列和微批变化的激活及通信缓冲，最后实测峰值。

2. **混用每参数16字节账本**：某实现梯度用FP32，另一实现把主权重算入优化器，两张表就不能直接相加。逐项写dtype、分片阶段和设备数，差异有来源才能比较。

3. **GB与GiB混算**：设备标称、框架显示和Python除数可能不同。先保留整数字节，最后分别除10⁹与2³⁰；不要在中途把取整结果当精确容量。

4. **长窗接口当质量证明**：接受长输入只说明接口未拒绝。用不同证据位置、多个证据、干扰和长短混合任务检查，同时记录prefill与KV成本。

5. **只改RoPE配置不做回归**：频率改变可能损伤短距分辨率与权重匹配。按模型支持方案继续训练或使用已适配权重，再测原始短窗和目标长窗。

6. **盲目提高分片级别**：ZeRO-3降低静态冗余却增加收集与通信。先识别内存是否真是瓶颈，再测互联、通信桶和重计算；卡更多不保证更快。

1. **问：7B、1T的6ND是多少？** 答：4.2×10²² FLOPs，属于说明过范围的近似。
2. **问：ZeRO-1为何38.5GB？** 答：权重14+梯度14+优化器84/8=38.5。
3. **问：ZeRO-3的14GB是峰值吗？** 答：不是，只是给定静态状态，另加激活、通信和临时权重。
4. **问：插值会影响短距吗？** 答：可能，全部角度压缩改变局部分辨率，需同时测短长任务。
5. **问：推理最优为何多训小模型？** 答：一次训练成本换长期服务成本，是否划算要看流量和质量。
6. **问：数据去重是越多越好？** 答：不是，阈值和粒度要保留有效多样性，记录规则并用验证评估。

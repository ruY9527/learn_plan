# LLM底层、微调与推理：从Token到显存与吞吐

> 日期：2026-12-10。大纲：[LLM全量总规划](../../plan/archive/2026-12-10-llm-foundations-plan.md)。本专题承接[神经网络基础](../nn_foundations/README.md)，解释[Agent](../agent_foundations/README.md)与[LangChain工程](../langchain_foundations/README.md)背后的模型、成本和部署机制。

## 1. 一条完整生命周期

把模型想成读书、训练和上岗的员工：分词决定它看到的最小单元，架构决定信息怎样交互，预训练积累模式，后训练改变任务行为，微调适配具体要求，推理系统把计算映射到真实硬件。这些环节相互影响，但不能用某一层技巧包治全部问题。

四根支柱分别是分词与架构、预训练与后训练、PEFT与数据、推理与量化。每章都给小数字手算和可运行实验，区分精确公式、近似容量模型、教学仿真与真实设备测量。

```mermaid
flowchart LR
  A["00 Tokenizer与自回归"] --> B["01 RMSNorm、RoPE、GQA、MoE"]
  B --> C["02 预训练、长上下文、ZeRO"] --> D["03 SFT、DPO、GRPO"]
  D --> E["04 LoRA与QLoRA"] --> F["05 数据工程与微调脚手架"]
  F --> G["06 Prefill、Decode、KV Cache"] --> H["07 FlashAttention、分页与调度"]
  H --> I["08 量化与服务部署"] --> J["09 速算、30问与五母题"]
```

## 2. 学完应回答的十个硬核问题

1. BPE怎样训练，为什么Token数不等于字符数，Chat Template与EOS怎样影响停止？
2. 152000×4096的词嵌入占多少参数，输入输出共享与不共享差多少显存？
3. RoPE为何让Q/K内积包含相对位置，GQA又怎样减少KV头和缓存？
4. 8B模型的Attention、SwiGLU、Norm与词表参数分别是多少？
5. 7B训练的16字节/参数账本来自哪里，ZeRO各阶段分的究竟是哪几块？
6. SFT的-100、DPO的相对概率差、GRPO的组内优势各自改变什么？
7. LoRA为什么一边随机、一边零初始化，何时能合并，QLoRA省掉哪些内存？
8. Prefill与Decode为何瓶颈不同，KV Cache怎样随长度和并发增长？
9. Online Softmax、PagedAttention和Continuous Batching分别解决IO、容量还是调度？
10. INT4量化的尺度、零点、组大小怎样影响误差，怎样同时验收质量和时延？

回答时必须写出假设：GB还是GiB、权重精度、KV精度、头数、层数、batch、总序列长、硬件型号和测量口径。没有这些条件，一个“能跑多少Token”的数字没有可复查意义。

## 3. 十一份文档导航与个人进度

| 文件 | 主线 | 前置 | 预计耗时 | 必做实验 |
| :--- | :--- | :--- | :--- | :--- |
| [README](README.md) | 地图、条件与验收 | Python | 1小时 | 选择路线、记录环境 |
| [00 分词与范式](00-tokenization-and-llm-paradigm.md) | BPE、模板、PPL | 概率与字符串 | 5小时 | 四轮BPE与词表账本 |
| [01 现代架构](01-modern-llm-architecture-llama-to-moe.md) | RoPE、GQA、SwiGLU、MoE | 基础Attention | 7小时 | 手写LLaMA式Block |
| [02 预训练与长上下文](02-pretraining-scaling-laws-and-long-context.md) | Scaling、ZeRO、位置扩展 | 01 | 5小时 | 算力与内存计算器 |
| [03 后训练](03-post-training-sft-dpo-and-grpo.md) | SFT、DPO、GRPO | CE与策略概率 | 6小时 | 掩码、偏好损失、优势 |
| [04 LoRA与QLoRA](04-lora-qlora-and-peft-deep-dive.md) | 低秩、量化基座与合并 | 矩阵反传 | 6小时 | 旁路梯度与合并断言 |
| [05 数据与微调](05-finetuning-data-engineering-and-practice.md) | 模板、回放、PEFT/TRL | 03、04 | 7小时 | 微型模型训练与QLoRA路径 |
| [06 推理与KV](06-inference-prefill-decode-and-kv-cache.md) | 两阶段、缓存与Roofline | 01 | 7小时 | 有无Cache的logits对齐 |
| [07 Attention与引擎](07-flashattention-pagedattention-and-vllm.md) | 分块、分页与调度 | 06 | 6小时 | Online Attention与调度仿真 |
| [08 量化与部署](08-quantization-and-local-serving.md) | INT4、AWQ、服务与压测 | 04、06、07 | 6小时 | 量化误差与服务客户端 |
| [09 速查与问答](09-cheatsheet-calculators-and-interview-qa.md) | 公式、故障、30问、五题 | 全部 | 6小时 | 闭卷手算与复核 |

- [ ] README：明确训练、推理、实验三种目标。
- [ ] 00：写出BPE前四轮全部频次并正确处理并列。
- [ ] 01：算出8B模块参数并跑通前后向。
- [ ] 02：区分静态模型状态与激活峰值，复算ZeRO。
- [ ] 03：确认只有应监督Token有梯度。
- [ ] 04：验证零增量起点、首步梯度与合并误差。
- [ ] 05：跑通本地微型SFT，核对数据、模板与保存。
- [ ] 06：缓存与全重算logits匹配，计时先同步。
- [ ] 07：分块与全局Attention匹配，调度仿真条件明确。
- [ ] 08：同时报告权重误差、输出误差、任务质量与速度。
- [ ] 09：完成30问和五道手算母题。

这些框表示读者自己的进度。文档生成完成不意味着读者已经掌握，也不意味着真实8B模型、长周期训练或生产服务都已在本机运行。

## 4. 五周扎实版

每周五天，每天约1.5—2小时；实验耗时随CPU/GPU不同而变化。

| 周 | 前两天 | 中间两天 | 第五天验收 |
| :--- | :--- | :--- | :--- |
| 1 | 00 分词、模板与PPL | 01 架构与参数 | BPE、Block与RoPE断言 |
| 2 | 02 算力、分片、长上下文 | 03 后训练目标 | ZeRO账本与三种损失代码 |
| 3 | 04 LoRA、NF4与合并 | 05 数据与Trainer | 微型SFT训练、adapter保存与回归 |
| 4 | 06 KV、Roofline、采样 | 07 IO、分页、调度 | logits对齐、Online Softmax与仿真 |
| 5 | 08 量化与部署协议 | 09 速算与故障 | 质量/成本/延迟报告与五母题 |

每次学习分三步：先手算小例，运行断言，再改变一个假设。比如只改n_kv看缓存变化，只改组大小看误差，只改用户前缀看缓存复用条件。不要同时更换模型、量化、模板和采样后把所有差异归因于其中一项。

## 5. 两周速通版

| 天 | 重点 | 必保留的验收 |
| :--- | :--- | :--- |
| 1 | 00 Token与模板 | BPE和EOS |
| 2 | 01 RoPE、GQA、FFN | 参数和相对位置 |
| 3 | 02 训练账本 | ZeRO与算力 |
| 4 | 03 SFT与偏好 | mask和梯度 |
| 5 | 04 LoRA/QLoRA | 合并与内存 |
| 6 | 05 数据与实战 | 本地SFT、保存 |
| 7 | 06 KV与两阶段 | logits和容量 |
| 8 | 07 Flash/分页/调度 | 分块误差与仿真 |
| 9 | 08 量化与服务 | 精度和压测口径 |
| 10 | 09 全量复习 | 30问、五道手算 |

速通不是跳过数学条件。若只有带宽上限而没有KV、算子、调度与有效带宽，就不能把结果当成实测TPS承诺。若只有adapter参数而没有冻结基座和激活，就不能据此选显卡。

## 6. 环境与统一口径

基础实验用Python、NumPy和PyTorch，先导入NumPy再导入Torch以兼容本机现有OpenMP环境。微调实验另需transformers、peft、trl、datasets，真实4-bit路径需兼容硬件与bitsandbytes。默认实验不下载大型权重：微型模型从配置随机初始化，用于验证代码与训练链路，不报告真实语言能力。

全书GB=$10^9$字节，GiB=$2^{30}$字节；一次乘加约2 FLOPs。训练16字节/参数是明确给定的混合精度Adam账本，不是所有实现唯一布局。缓存公式使用总已缓存长度，量化权重还需比例尺、零点、未量化层与对齐开销。真实服务、真实QLoRA和本地数学验证在最终报告中分别说明。

```mermaid
flowchart LR
  N["神经网络：梯度与Attention"] --> L["本专题：模型、训练与硬件"]
  L --> A["Agent：Token、预算与前缀复用"]
  L --> C["LangChain：模型接口与本地服务"]
  C --> E["共同验收：事实、质量、延迟与资源"]
```

学完后，把任何“更快、更省、无损”的说法展开成条件与测试：针对什么模型、什么精度、什么输入分布、什么设备与预算，质量如何验证。能自己复算并复现这条链，才真正掌握了底层。

---

## 延伸参考博客与官方文档（精选）

<details class="il-fold">
<summary>点击展开：5 篇权威参考资源（按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与本专题的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/chapter1/1) | Hugging Face | 从分词、预训练到微调推理的系统化实践课程 |
| 必读 | [LoRA 论文（arXiv:2106.09685）](https://arxiv.org/abs/2106.09685) | Hu et al. / 2021 | 低秩微调（PEFT）开山之作，对应第 04 章推导 |
| 选读 | [QLoRA 论文（arXiv:2305.14314）](https://arxiv.org/abs/2305.14314) | Dettmers et al. / 2023 | NF4 量化与双重量化高效微调详解 |
| 选读 | [FlashAttention-2 论文（arXiv:2307.08691）](https://arxiv.org/abs/2307.08691) | Dao / 2023 | IO 感知分块注意力与显存带宽优化 |
| 选读 | [PagedAttention / vLLM 论文（arXiv:2309.06180）](https://arxiv.org/abs/2309.06180) | Kwon et al. / 2023 | KV Cache 分页管理与高吞吐推理服务架构 |

</details>

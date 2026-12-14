# LLM 核心原理、微调（LoRA/QLoRA）与推理加速（KV Cache/量化）全量学习路线与内容生成总规划

> **创建日期**：2026-12-10  
> **文档定位**：面向 **ChatGPT / Codex** 的可执行级全量课程设计蓝图与内容生产总规范  
> **目标目录**：`topics/llm_foundations/`（共 11 份系统化 Markdown 资料：`README.md` + `00`～`09` 全量精讲与速查手册）  
> **课程定位**：架起**“神经网络/基础 Transformer”**与**“AI Agent/LangChain 应用工程”**之间最关键的承重桥梁——彻底讲透现代大语言模型（LLaMA / Qwen / DeepSeek 范式）的**底层架构演进、后训练与推理模型对齐、LoRA/QLoRA 高效微调、KV Cache 与 Prefill/Decode 推理瓶颈、FlashAttention/PagedAttention 及 INT4/AWQ/GGUF 量化部署**  
> **核心理念**：拒绝浮于表面的概念科普，也拒绝只贴晦涩论文公式；坚持 **「生动硬核类比 → 严谨数学/硬件推导 → 精确显存与算力手算 → 架构 Mermaid 蓝图 → 可运行 PyTorch/PEFT/推理代码实验 → 生产翻车避坑指南」** 六位一体。

---

## 一、总体知识框架与教学设计哲学

### 1.1 现代 LLM 全生命周期的四大核心支柱

所有大语言模型技术都可以清晰归入以下**四大支柱**。每一章讲解新机制时，必须显式说明它处于 LLM 生命周期的哪一环、攻克了什么硬件或算法瓶颈：

```mermaid
flowchart TD
    Root["现代 LLM 全生命周期知识体系"]
    P1["支柱一：分词与现代架构 Architecture<br/>从原始 Transformer 到 LLaMA / Qwen / MoE"]
    P2["支柱二：预训练与后训练对齐 Training<br/>如何把续写机变成智能助手与推理模型？"]
    P3["支柱三：高效微调与数据工程 PEFT & Data<br/>如何用消费级显卡低成本定制领域模型？"]
    P4["支柱四：推理加速、KV Cache 与量化 Serving<br/>为什么生成慢、显存爆？如何榨干 GPU 吞吐？"]

    Root --> P1
    Root --> P2
    Root --> P3
    Root --> P4

    P1 --> P1a["BPE 分词与词表经济学 / Chat Template"]
    P1 --> P1b["RMSNorm / SwiGLU / RoPE / GQA / MoE"]

    P2 --> P2a["Scaling Laws / 长上下文外推 / ZeRO 显存切分"]
    P2 --> P2b["SFT Loss Mask / RLHF / DPO / GRPO 推理模型"]

    P3 --> P3a["LoRA 低秩适配 / QLoRA (NF4 + 双重量化)"]
    P3 --> P3b["Prompt vs RAG vs FT / 数据配比与防遗忘"]

    P4 --> P4a["Prefill vs Decode / KV Cache / Prefix Caching"]
    P4 --> P4b["FlashAttention / PagedAttention / AWQ / GGUF / vLLM"]
```

### 1.2 给执行模型（ChatGPT / Codex）的强制写作风格规范

为了让每一章既拥有**系统级硬件直觉**（懂显存、懂带宽、懂 Roofline），又拥有**算法级推导清晰度**，所有正文章节必须严格遵循以下 7 条教学剧本规范：

1. **生动现实/硬件类比开场**：每个硬核概念先用一眼就懂的类比建立直觉（例如：把 **RoPE 旋转位置编码** 比作“给每个词向量戴上一块按位置匀速旋转的指针手表，两个词的相对距离只取决于指针夹角”；把 **LoRA** 比作“不动原著精装书正文，只在书页旁边贴一张轻薄的透明修正便利贴”；把 **Prefill vs Decode** 比作“一次把整本菜单看完（算力密集） vs 每说一个字都要跑回书架翻一遍所有笔记（显存带宽密集）”；把 **PagedAttention** 比作“操作系统用虚拟内存分页彻底治好磁盘碎片”；把 **AWQ 量化** 比作“搬家压缩行李时，给那 1% 的易碎古董（离群权重通道）单独套防震泡沫”）。
2. **精确的显存与算力手算（Back-of-the-Envelope Math）**：LLM 工程的灵魂是**会算账**！每章涉及参数量、KV Cache 显存、LoRA 可训练参数、ZeRO 切分、量化压缩比、GPU 显存带宽上限 TPS 时，必须给出**通用公式 + 真实 7B/8B/70B 模型的逐项精确手算**，绝不拍脑袋估数。
3. **直连前序专题（神经网络 + Agent）**：主动点出底层原理对上层应用的直接解释（例如：用 **KV Cache** 讲透为什么 Agent 里 **Prompt Caching** 能省 90% 钱；用 **BPE 分词** 讲透为什么模型数不清 `strawberry` 里有几个 `r`；用 **GQA** 讲透为什么现代模型能支持 128K 长上下文）。
4. **对比表格驱动工程选型**：凡是有多种方案的地方（MHA vs MQA vs GQA、SFT vs DPO vs GRPO、Prompt vs RAG vs Fine-tuning、LoRA vs QLoRA vs DoRA、GPTQ vs AWQ vs GGUF vs FP8、vLLM vs Ollama），必须给出结构化对比表。
5. **Mermaid 可视化架构与计算流图**：每章配备 **2～3 张高质量 Mermaid 图**（架构改造对比图、RoPE/GQA 数据流图、LoRA 旁路注入与合并图、KV Cache 生命周期图、PagedAttention 页表映射图）。
6. **可运行 PyTorch / HuggingFace 代码实验室**：每章提供可直接运行的精简 PyTorch 代码（如从零手写 BPE、手写 RoPE + GQA、手写 30 行 `LoRALinear` 含权重合并验算、手写带 KV Cache 的自回归推理对比加速比、完整的 `peft`+`trl` QLoRA 微调脚本、INT4 对称/非对称量化误差实测）。
7. **“炼丹与部署踩坑实录”专栏 + 分层自测题**：每章末尾总结 4～6 条真实高发坑点，并附 5～8 道自测题（概念辨析 + 显存/算力手算 + 故障诊断）及完整参考答案。

---

## 二、全量交付目录与 11 份文件总览

目标落盘目录：`topics/llm_foundations/`

| 序号 | 目标文件路径 | 对应阶段 | 主题定位 | 建议篇幅目标 |
| :---: | :--- | :---: | :--- | :---: |
| 0 | `topics/llm_foundations/README.md` | 总导航 | 全景知识地图、双轨学习计划、10 大核心问题导读与进度勾选表 | 2500～4000 字 |
| 1 | `topics/llm_foundations/00-tokenization-and-llm-paradigm.md` | 阶段 0 | BPE 分词算法手推、词表经济学、Chat Template 与自回归本质 | 6000～9000 字 |
| 2 | `topics/llm_foundations/01-modern-llm-architecture-llama-to-moe.md` | 阶段 1 上 | 现代 LLM 架构全解剖：RMSNorm、SwiGLU、RoPE、GQA 与 MoE | 8000～11000 字 |
| 3 | `topics/llm_foundations/02-pretraining-scaling-laws-and-long-context.md` | 阶段 1 下 | 预训练数据、Scaling Laws、长上下文外推与 ZeRO/FSDP 分布式显存切分 | 7000～10000 字 |
| 4 | `topics/llm_foundations/03-post-training-sft-dpo-and-grpo.md` | 阶段 2 上 | 后训练三部曲：SFT Loss Mask、RLHF/DPO 偏好对齐与 GRPO 推理模型 | 8000～11000 字 |
| 5 | `topics/llm_foundations/04-lora-qlora-and-peft-deep-dive.md` | 阶段 2 下 | LoRA 低秩分解数学与合并、QLoRA（NF4+双重量化）与 DoRA/rsLoRA | 8000～11000 字 |
| 6 | `topics/llm_foundations/05-finetuning-data-engineering-and-practice.md` | 阶段 3 | Prompt vs RAG vs 微调决策、数据工程、PEFT+TRL 实战与防灾难性遗忘 | 7500～10500 字 |
| 7 | `topics/llm_foundations/06-inference-prefill-decode-and-kv-cache.md` | 阶段 4 上 | Prefill vs Decode、KV Cache 显存精算、Roofline 带宽瓶颈与投机采样 | 8500～11500 字 |
| 8 | `topics/llm_foundations/07-flashattention-pagedattention-and-vllm.md` | 阶段 4 下 | FlashAttention（SRAM 分块）、PagedAttention、Continuous Batching 与 vLLM | 8000～11000 字 |
| 9 | `topics/llm_foundations/08-quantization-and-local-serving.md` | 阶段 5 | 精度格式全景、离群点难题、AWQ/GPTQ/GGUF/FP8 量化与本地/生产部署 | 8000～11000 字 |
| 10 | `topics/llm_foundations/09-cheatsheet-calculators-and-interview-qa.md` | 总复习 | 显存/吞吐速算公式卡、10 大微调推理翻车字典、30 问与 5 道硬核手算母题 | 8500～12000 字 |

---

## 三、逐章超详细内容规划与生动教学剧本

> 以下为每一份目标文件的**逐节生产规格说明书**。ChatGPT / Codex 在生成对应文件时，必须逐条落实每一个小节、类比、精确公式、手算数值样例、Mermaid 图表、可运行代码实验与避坑点，**不得删减、不得合并省略、不得留占位符**。

---

### 文件 0：`topics/llm_foundations/README.md`（专题总导航）

- **定位**：LLM 核心原理、微调与推理专题首页与学习仪表盘。
- **必须包含内容**：
  1. **一图看懂现代 LLM 全链路**：高信息密度 Mermaid `flowchart LR`，串联 `00`～`09`（分词 → 现代架构 → 预训练与长上下文 → SFT/DPO/GRPO 后训练 → LoRA/QLoRA 微调与数据工程 → KV Cache & Prefill/Decode → FlashAttention & PagedAttention/vLLM → 量化与部署 → 速算与 30 问）。
  2. **学完能独立回答的 10 个硬核问题**（如：为什么 7B 模型推理只需要 ~14GB 显存而全参训练需要 >110GB？为什么 RoPE 能表达相对位置？为什么 Decode 阶段 GPU 算力利用率极低却卡在显存带宽？LoRA 为什么初始化 $B=0$？AWQ 为什么比朴素 INT4 精度高得多？）。
  3. **全量 11 份文件导航表**：相对路径链接、核心主题、预计耗时、必做代码实验与进度勾选框（`- [ ]`）。
  4. **双轨学习日程表**：
     - **A 轨（5 周扎实全栈版）**：每周 2 章 + 亲手跑通 PyTorch/PEFT/量化实验与显存精算。
     - **B 轨（2 周紧凑速通版）**：聚焦现代架构（`01`）、LoRA/QLoRA（`04`+`05`）、KV Cache/vLLM（`06`+`07`）与量化（`08`+`09`）。
  5. **与现有专题的承上启下关系**：左侧衔接 `topics/nn_foundations/`（基础 Transformer），右侧直接赋能 `topics/agent_foundations/` 与 `topics/langchain_foundations/`（深度理解 Prompt Caching、Token 成本、结构化输出与本地私有化部署）。

---

### 文件 1：`00-tokenization-and-llm-paradigm.md`（阶段 0：分词器与自回归语言建模本质）

- **本章定位**：打破“大模型是在看一个个汉字或英文单词”的错觉——从 **Token** 出发，理解 LLM 世界的最小原子与一切推理/计费/怪异行为的根源。
- **生动开场类比**：
  - LLM 的世界里根本没有“字母”和“汉字”，只有一本**编号从 0 到 151,935 的密码词典（Vocabulary）**。为什么顶级大模型有时会数错 `strawberry` 里有几个 `r`？因为它看到的不是 10 个字母，而是 `[str, aw, berry]` 这 3 个打包好的数字 ID！
- **逐节必须覆盖的内容**：
  - **§1 为什么需要子词分词（Subword Tokenization）？**：
    - 字符级（序列太长、语义稀疏）vs 词级（OOV 未登录词爆炸、词表过大）→ 子词级（BPE / WordPiece / Unigram）的黄金平衡。
  - **§2 BPE（Byte Pair Encoding）与 Byte-Level BPE 算法精讲**：
    - 完整训练流程：从字节/字符出发 → 统计相邻符号对频次 → 合并最高频对加入词表 → 重复直到达到目标词表大小 $V$。
    - 为什么现代模型（GPT-4 / LLaMA-3 / Qwen-2.5）词表越做越大（从 32K → 128K / 152K）？（大幅提高中文/代码压缩率、缩短序列长度加速推理，代价是 Embedding 和 LM Head 参数量增大）。
  - **§3 Chat Template 与特殊控制 Token（Special Tokens）**：
    - `<|im_start|>`, `<|im_end|>`, `<|eot_id|>`, `<think>`, `</think>` 如何把一段对话拼成一维 Token 序列；
    - 为什么微调和推理时 **Chat Template 错一个换行符或 EOS Token** 就会导致模型无限复读停不下来！
  - **§4 自回归语言建模（Causal LM）本质**：
    - 条件概率链式分解 $P(x_1, \dots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$ 与交叉熵损失、困惑度（Perplexity, $\text{PPL} = \exp(\mathcal{L})$）的物理直觉（“平均每步在多少个等概率候选词里犹豫”）。
- **必配手算数值样例**：
  - 给定微型语料 `{"low": 5, "lower": 2, "newest": 6, "widest": 3}`，**一步一步手算 BPE 前 4 轮合并过程**，列出每轮频次表与新词表。
  - 计算词表大小 $V=152{,}000$、隐藏维 $d=4096$ 时，仅输入 Embedding 矩阵与输出 LM Head（是否共享权重 Tied Embeddings）各自占用多少参数与 FP16 显存。
- **必配 Mermaid 图表**：
  1. BPE 迭代合并与文本 → Token IDs → Embedding 向量流转图。
  2. 多轮对话通过 Chat Template 序列化为一维自回归 Token 流与 EOS 终止示意图。
- **必配代码实验**：
  - 仅用纯 Python 标准库手写一个 50 行极简 **BPE Tokenizer**（含 `train`、`encode`、`decode`），验证合并过程与压缩率对比。
- **避坑专栏**：微调时忘记添加或对齐 EOS 终止符导致模型永远吐字不停止、直接用字符数粗估中文/代码 Token 数导致超窗、忽略 `add_special_tokens=False` 导致 `<BOS>` 被重复拼接两次。

---

### 文件 2：`01-modern-llm-architecture-llama-to-moe.md`（阶段 1 上：现代 LLM 架构全解剖——从 LLaMA 到 MoE）

- **本章定位**：精准对比“2017 原始 Transformer 论文”和“2024–2026 主流开源大模型（LLaMA-3 / Qwen-2.5 / DeepSeek-V3）”的五大架构革新，讲透每一项改动背后的数学与显存收益。
- **生动开场类比**：
  - **RoPE（旋转位置编码）** = 给每个位置的向量装上一枚按位置角速度 $\theta_i$ 旋转的时钟指针：位置 $m$ 的 Query 和位置 $n$ 的 Key 做内积时，结果**天然只依赖于相对位置差 $m - n$**！
  - **GQA（分组查询注意力）** = 8 个审稿人（Query Heads）不用每人各自买一套参考书（K/V Heads），而是每 4 个人共用 1 套参考书——阅读质量几乎不降，书架占地面积（KV Cache 显存）直接暴砍 **75%**！
  - **MoE（混合专家）** = 一家大型三甲医院：虽然全院有 64 位专科名医（总参数量大，知识渊博），但每位病人（每个 Token）挂号后由分诊台（Router）只派给最对口的 **Top-2 位专家**看诊（激活参数量极小，推理飞快）！
- **逐节必须覆盖的内容**：
  - **§1 为什么现代 LLM 清一色选择 Decoder-only？**（无损支持任意长度续写、天然适配 KV Cache 复用、Scaling 效率最高）。
  - **§2 归一化与激活升级：Pre-RMSNorm + SwiGLU**：
    - RMSNorm 去掉均值中心化，公式 $\bar{x}_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum x_j^2 + \epsilon}} \cdot g_i$，提速 10%~20% 且数值更稳；
    - SwiGLU 门控前馈网络：$\text{SwiGLU}(x) = (\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})) W_{\text{down}}$，注意因为多了第三个矩阵，中间隐藏维通常从 $4d$ 调为 $\frac{8}{3}d$（对齐 128/256 倍数）以保持参数量守恒！
  - **§3 RoPE（Rotary Position Embedding）几何与数学深解**：
    - 二维复数旋转矩阵推导，证明 $\langle R_m q, R_n k \rangle = q^T R_{n-m} k$ 的相对位置不变性；
    - 多维配对旋转与高频（短距精细定位）/低频（长距粗粒度感知）波长直觉。
  - **§4 注意力头演进：MHA → MQA → GQA（及 DeepSeek MLA 简要一瞥）**：
    - 精确对比三者的 Q/K/V 投影矩阵维度与 KV Cache 显存缩减倍数；简要介绍 DeepSeek **MLA（Multi-Head Latent Attention）** 低秩压缩 KV 的革命性思路。
  - **§5 MoE（Mixture of Experts）稀疏架构精讲**：
    - Router 门控路由（Top-K）、总参数量 vs 激活参数量（如 Mixtral 8x7B、DeepSeek-V3 671B/37B）、**负载均衡难题（Load Balancing）**（辅助均衡损失 Auxiliary Loss vs 无辅助损失动态偏置调节）与 Shared Experts（共享专家）。
- **必配手算数值样例**：
  - 以典型 **8B 模型**（$L=32, d=4096, n_q=32, n_{kv}=8, d_h=128, d_{ff}=14336, V=128256$）为例，**逐模块手算 Attention、SwiGLU FFN、Embedding 参数量**，验证总参数量约 8.03B，并手算 GQA ($n_{kv}=8$) 相比 MHA ($n_{kv}=32$) 节省了多少倍 KV Cache。
  - 给定二维向量 $q=[1, 0], k=[1, 0]$ 与旋转角 $\theta = \pi/6$，手算位置 $m=2, n=5$ 经 RoPE 旋转后的点积，验证其严格等于相对位移 $n-m=3$ 的余弦值 $\cos(\pi/2)=0$。
- **必配 Mermaid 图表**：
  1. 原始 Transformer Block vs 现代 LLaMA/Qwen Block（Pre-RMSNorm + RoPE + GQA + SwiGLU）结构对比图。
  2. MHA vs MQA vs GQA 头分组共享示意图与 MoE Top-2 路由稀疏激活图。
- **必配代码实验**：
  - 用纯 PyTorch 从零手写一个完整的现代 **LLaMA-style Decoder Block**（包含 `RMSNorm`、`apply_rope`、`GroupedQueryAttention`、`SwiGLU`），验证输入 `(B=2, L=16, D=256)` 前向与反向畅通，并用代码断言验证 RoPE 的相对位置内积不变性！
- **避坑专栏**：写 SwiGLU 时把中间维度仍设为 $4d$ 导致参数量暴涨 50%、RoPE 错用在 Value 向量上（注意 RoPE **只作用于 Q 和 K，绝不作用于 V**！）、MoE 只看总参数量忽略显存需求（虽然激活参数少计算快，但**所有专家权重依然要全部装进显存**！）。

---

### 文件 3：`02-pretraining-scaling-laws-and-long-context.md`（阶段 1 下：预训练、缩放定律、长上下文与分布式训练入门）

- **本章定位**：建立大模型训练的宏观“算力-数据-显存”全局观，看懂论文里动辄提到的 Chinchilla 最优、YaRN 长上下文外推与 ZeRO-1/2/3 显存切分。
- **生动开场类比**：
  - **Chinchilla Scaling Laws** = 考前复习分配时间：与其买一台超大内存大脑（极大参数量）却只看半本书（数据太少，欠训练），不如让模型大小和训练 Token 数按黄金比例（约 $1:20$，推理导向模型甚至过训练到 $1:100+$）同步放大！
  - **ZeRO-1/2/3（分布式显存切分）** = 4 个人合租一套大房子：DDP 是每人都在自己房间各买一整套冰箱洗衣机厨房（显存完全冗余 4 份）；ZeRO 则是把**优化器状态（ZeRO-1）→ 梯度（ZeRO-2）→ 模型参数（ZeRO-3）**依次搬到客厅公用、按需借用，单卡显存瞬间降到 $1/N$！
- **逐节必须覆盖的内容**：
  - **§1 预训练数据工程核心流水线**：清洗过滤（启发式规则 + 质量分类器）、去重（Exact + MinHash 模糊去重，为什么重复数据会严重伤害泛化？）、数据配比（网页/代码/数学/书籍，代码数据如何意外提升逻辑推理能力？）。
  - **§2 Scaling Laws 与推理最优过训练（Inference-Optimal Over-training）**：
    - Kaplan vs Chinchilla（$C \approx 6ND$ 算力估算公式）；为什么现代小模型（如 LLaMA-3 8B 训了 15T Tokens）远超 Chinchilla 比例？（为了部署推理便宜，宁可预训练多花算力把小模型喂饱！）。
  - **§3 长上下文扩展原理（从 4K 到 128K / 1M）**：
    - 为什么直接把 4K 训出的 RoPE 喂 32K 文本会直接崩坏？（超出训练期见过的位置角范围）；
    - Position Interpolation（线性内插）、NTK-Aware Scaling（调大 `rope_theta` 基频，如从 10,000 调到 500,000 / 1,000,000）、**YaRN**（分频段差异化缩放：高频保留局部精度、低频拉长外推）与两阶段长文本继续预训练。
  - **§4 分布式训练显存切分直觉（DDP vs ZeRO-1/2/3 / FSDP）**：
    - 精确对比混合精度 AdamW 训练时（每参数 16 字节：`2B FP16权重 + 2B FP16梯度 + 12B FP32主权重与m/v状态`），DDP、ZeRO-1、ZeRO-2、ZeRO-3 在 $N$ 张卡上的单卡静态显存公式与通信代价权衡。
- **必配手算数值样例**：
  - 用 $C \approx 6ND$ 估算训练一个 7B 模型在 1T Tokens 上的总 FLOPs，并按单张 H100（~1000 TFLOPS FP16，MFU=40%）估算需要多少 GPU-小时。
  - 手算一个 **7B 模型** 用混合精度 AdamW 在 8 卡上分别跑 **DDP / ZeRO-1 / ZeRO-2 / ZeRO-3** 时，单卡静态显存占用（112 GB → 42 GB → 30 GB → 14 GB），震撼直观！
- **必配 Mermaid 图表**：
  1. DDP vs ZeRO-1 vs ZeRO-2 vs ZeRO-3 在 4 张 GPU 上的显存切分对比图。
  2. RoPE 长上下文外推演进路线图（线性内插 → NTK 基频放大 → YaRN 分频缩放）。
- **必配代码实验**：
  - 编写一个精准的 Python **LLM 预训练算力与 ZeRO 显存计算器脚本**，输入模型参数量、GPU 数量、ZeRO 阶段与序列长度，自动打印各分项显存占用与预估训练时长，并附带演示调节 `rope_theta` 对不同频率维度波长的影响曲线数据。
- **避坑专栏**：只按 `2B × 参数量` 估算训练显存结果一跑就 OOM（忘了优化器状态和梯度占了 14B/参数！）、把长上下文支持等同于“大海捞针 100% 精准召回”、在通信带宽极慢的 PCIe 多卡机上盲开 ZeRO-3 导致通信拖垮吞吐。

---

### 文件 4：`03-post-training-sft-dpo-and-grpo.md`（阶段 2 上：后训练对齐——SFT、RLHF、DPO 与 GRPO 推理模型）

- **本章定位**：讲透“预训练完的基座模型（Base Model）只是个见字续写的野马，如何通过 SFT、偏好对齐和强化学习，把它驯化成听话的 Chat 助手乃至会深度思考的 Reasoning 推理模型”。
- **生动开场类比**：
  - **预训练（Pre-training）** = 读完整个国家图书馆的通识教育（满腹经纶，但你问他“地球为什么是圆的”，他可能续写“这是一个好问题，下一个问题：月亮为什么...”）；
  - **SFT（监督微调）** = 岗前礼仪与标准示范课（教他一问一答、按格式输出、调用工具）；
  - **RLHF / DPO（偏好对齐）** = 老师拿两份作业对比打分（“这份回答更安全准确，以后多往这份靠，离那份胡言乱语远点”）；
  - **GRPO / RLVR（可验证奖励强化学习，如 DeepSeek-R1）** = 刷数学/编程竞赛题库：不靠人类主观打分，**只看最终答案对不对、代码通不通单元测试**，模型自己摸索出长思维链、自我验证与回溯（Aha Moment）！
- **逐节必须覆盖的内容**：
  - **§1 SFT（Supervised Fine-Tuning）核心细节**：
    - **关键工程机制：Loss Masking（仅对 Assistant 回复部分计算交叉熵损失，User 提问和 System Prompt 的标签全部置 `-100` 忽略！）**——为什么不对提问算 Loss？
    - Packing（多条短样本拼接填满上下文 + Block-Diagonal Attention Mask 防止样本间串味）大幅提升训练效率。
  - **§2 RLHF（Reward Model + PPO）原理与工程痛点**：
    - Bradley-Terry 偏好排序模型；PPO 四模型同时驻留显存（Policy / Reference / Reward / Critic）为何极其沉重且调参脆弱？KL 散度惩罚项（$\beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$）如何防止 Reward Hacking（模型钻奖励模型空子胡说八道）？
  - **§3 DPO（Direct Preference Optimization）数学精讲**：
    - 巧妙消去显式 Reward Model 与强化学习采样，直接把偏好对齐变成一个稳定的分类损失：
      $$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \right]$$
    - 拆解梯度直觉：对“模型本来判断错的样本（给差回答 $y_l$ 打分反而比好回答 $y_w$ 高）”赋予更大的更新权重！
  - **§4 GRPO 与推理模型（Test-Time Scaling）革命**：
    - **GRPO（Group Relative Policy Optimization）**：彻底砍掉庞大 Critic 价值网络！对同一个问题采样一组 $G$ 个回答，直接用**组内平均分与标准差**算出每个回答的相对优势 $A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r)}$；
    - 可验证奖励（RLVR：数学标准答案、代码单测、格式校验）如何催生出 o1/o3/R1 的长思维链与自我反思能力。
- **必配手算数值样例**：
  - 给定一条 DPO 样本的对数概率（$\log \pi_\theta(y_w|x), \log \pi_{\text{ref}}(y_w|x), \log \pi_\theta(y_l|x), \log \pi_{\text{ref}}(y_l|x)$）与 $\beta = 0.1$，手算隐式奖励差与 DPO Loss；
  - 给定 GRPO 对同一道数学题采样 $G=4$ 个回答的二元奖励 $[1, 0, 1, 0]$，手算组内相对优势 $A_i$。
- **必配 Mermaid 图表**：
  1. LLM 训练三阶段演进全景图（Pre-training → SFT → DPO / GRPO 对齐与推理增强）。
  2. PPO（4 模型）vs DPO（2 模型离线）vs GRPO（无 Critic 组内相对优势）架构对比图。
- **必配代码实验**：
  - 用纯 PyTorch 编写两个极简可运行核验函数：① **SFT Completion-Only Loss Masking**（演示如何把 User Token 标为 `-100`）；② **DPO Loss 与 GRPO Advantage 完整实现**并代入具体张量验证梯度方向正确性。
- **避坑专栏**：SFT 训练时忘记屏蔽 User Prompt 的 Loss 导致模型学会“自己给自己提问”、DPO 的 $\beta$ 设得过小导致模型迅速崩坏输出乱码、用离线陈旧数据做 DPO 导致分布偏移、在非可验证主观任务上盲目照搬 GRPO 引发奖励黑客。

---

### 文件 5：`04-lora-qlora-and-peft-deep-dive.md`（阶段 2 下：LoRA、QLoRA 与参数高效微调深度解剖）

- **本章定位**：本专题最核心的实战理论章节！把 **LoRA 和 QLoRA** 从第一性原理推演到每一行 PyTorch 代码，彻底搞懂“为什么只训 0.5% 的参数就能逼近全参微调效果，且能在单张 16GB/24GB 消费级显卡上微调 7B/14B 模型”。
- **生动开场类比**：
  - **全参微调** = 为了给一本 1000 页的百科全书增补“高光谱图像”新词条，把整本书拆了重排重印（既烧显存又容易把原来的常识搞忘——灾难性遗忘）；
  - **LoRA（Low-Rank Adaptation）** = 冻结原书一字不动，只在书页旁夹入两张极薄的透明薄膜 $A$ 和 $B$（低秩增量 $\Delta W = B A$），训练时只修改薄膜上的字；上线推理时，把薄膜上的字直接拓印合并回原矩阵 $W_{\text{merged}} = W_0 + \frac{\alpha}{r} BA$——**推理阶段零额外延迟**！
- **逐节必须覆盖的内容**：
  - **§1 为什么全参微调平民玩不起？（显存账单回顾）**
  - **§2 LoRA 核心数学与精妙工程设计**：
    - 内在低秩假设（Intrinsic Rank Hypothesis）：任务适配时的权重变化矩阵 $\Delta W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 具有极低的内在秩，可分解为 $B \in \mathbb{R}^{d_{\text{out}} \times r}$ 与 $A \in \mathbb{R}^{r \times d_{\text{in}}}$（$r \ll \min(d_{\text{in}}, d_{\text{out}})$）。
    - **经典面试必考：为什么初始化 $A \sim \mathcal{N}(0, \sigma^2)$ 而 $B = 0$（绝不能全 0，也不能全高斯）？**（保证训练起点 $\Delta W = BA = 0$，不破坏预训练模型的优良初始状态；且反向传播时 $\frac{\partial L}{\partial B} \propto A \neq 0$，梯度能立刻激活更新！若全 0 则梯度永久为 0）。
    - **核心超参深度调优指南**：
      - 秩 $r$（`r=8/16/32/64`）：什么时候小秩够用（格式/风格），什么时候需要大秩（注入大量领域知识/代码）？
      - 缩放系数 $\alpha$（`lora_alpha`，通常设为 $r$ 或 $2r$，有效缩放 $\frac{\alpha}{r}$ 与学习率的耦合关系）；
      - **`target_modules` 该挂在哪些层？**（QLoRA 论文核心结论：**把所有线性层 `q/k/v/o_proj + gate/up/down_proj` 全挂上 LoRA**，远胜只挂 `q_proj, v_proj`！）；
      - 权重合并（`merge_and_unload()`）与多租户动态热切换多组 LoRA Adapter。
  - **§3 QLoRA 三大黑科技（单卡 24GB 训 33B/70B 的秘密）**：
    1. **NF4（4-bit NormalFloat）**：针对预训练权重天然服从正态分布的特性，设计信息论最优的**分位数非均匀 4-bit 量化表**（在 0 附近刻度更密、两端更疏），远胜均匀 INT4！
    2. **Double Quantization（双重量化）**：连量化用的缩放因子（FP32 `absmax`）也再量化成 FP8，每参数再抠出 ~0.37 bit 显存！
    3. **Paged Optimizers（分页优化器）**：借助 NVIDIA 统一内存，在遇到超长序列引起显存尖峰时，自动把优化器状态临时换出到 CPU 内存防 OOM！
    - 明确区分 QLoRA 的**存储精度（NF4）**与**计算精度（反量化回 BF16 做矩阵乘）**！
  - **§4 PEFT 进阶变体速览**：**rsLoRA**（用 $\frac{\alpha}{\sqrt{r}}$ 解决大秩 $r$ 下梯度坍缩）、**DoRA**（把权重分解为幅值 Magnitude 和方向 Direction 分别更新，更逼近全参微调）、LoRA+（$A$ 和 $B$ 用不同学习率）。
- **必配手算数值样例**：
  - 给定单个线性层 $d_{\text{in}} = 4096, d_{\text{out}} = 4096$，分别手算全参（16.78M）vs LoRA $r=16$（仅 131K，**占比 0.78%，压缩 128 倍**！）；再推广算整个 8B 模型全线性层挂 $r=16$ 的 LoRA 总可训练参数量与 QLoRA 静态显存（~4.5 GB 权重 + <0.5 GB LoRA 优化器状态）。
- **必配 Mermaid 图表**：
  1. LoRA 训练期双分支旁路（冻结 $W_0$ + 可训练 $A/B$）vs 推理期无损权重合并（$W_0 + \frac{\alpha}{r}BA$）对比图。
  2. QLoRA 显存压缩三板斧（NF4 量化存储 → BF16 动态反量化计算 → 双重量化 + 分页优化器）流程图。
- **必配代码实验**：
  - **硬核手写实战**：用纯 PyTorch 从零手写一个 40 行的 `LoRALinear(nn.Module)`（含正确初始化、Dropout、缩放 $\alpha/r$、`merge_weights()` 方法），并用 `torch.allclose` 严格验证**合并前双路前向输出与合并后单路前向输出数值完全一致（误差 $< 10^{-6}$）**！
- **避坑专栏**：只给 `q_proj, v_proj` 挂 LoRA 导致复杂任务学不动、QLoRA 训练时忘记开启 `gradient_checkpointing` 仍被激活值撑爆显存、直接把 NF4 量化模型和 LoRA 合并导致精度严重掉点（应反量化回 FP16/BF16 后再合并，或推理时保持原样）、微调学习率照搬全参微调的 `1e-5`（LoRA 通常需要大 10 倍，如 `1e-4 ~ 2e-4`）。

---

### 文件 6：`05-finetuning-data-engineering-and-practice.md`（阶段 3：微调实战、数据工程与避坑闭环）

- **本章定位**：从理论落地到“手里有一份领域任务，怎么决定要不要微调、怎么造数据、怎么用标准生态跑通一次高质量微调并科学验收”。
- **生动开场类比**：
  - **Prompt Engineering** = 临时口头交代任务；
  - **RAG** = 给员工配一个随时可查的公司知识库；
  - **Fine-tuning（微调）** = 给员工做半个月**肌肉记忆式岗前特训**（改变说话风格、固化复杂输出格式、掌握领域专属术语与推理习惯，或把大模型的昂贵能力“蒸馏”给便宜快速的小模型）。
  - 记住铁律：**“垃圾数据 + 顶配 A100 = 更快地训出一个垃圾模型”**（LIMA 论文启示：1000 条极高质量精挑数据，往往吊打 10 万条脏数据！）。
- **逐节必须覆盖的内容**：
  - **§1 工程黄金决策树：Prompt vs RAG vs Fine-tuning vs RAG+FT**（详细选型对比表：知识更新频率、成本、延迟、可控性、典型场景）。
  - **§2 微调数据工程 5 步法**：
    1. 格式标准化（ShareGPT / OpenAI `messages` 格式与模型原生 Chat Template 严格对齐）；
    2. 质量优先与多样性采样（去重、过滤截断/拒答/幻觉样本）；
    3. 合成数据蒸馏（用顶级强模型生成种子数据 + 确定性规则/单元测试筛选）；
    4. **防灾难性遗忘的数据配比**：在垂直领域数据中混入 **10%～20% 通用高质量指令数据**（Replay Buffer），保住模型的通用推理与指令遵循能力！
    5. 严格划分 Train / Val / Hold-out Test，绝不让测试集泄漏。
  - **§3 现代微调标准实战栈（`transformers` + `peft` + `bitsandbytes` + `trl`）**：
    - 完整拆解 `BitsAndBytesConfig`（NF4 + `bnb_4bit_use_double_quant=True` + `bf16`）、`LoraConfig`、`SFTConfig`、`SFTTrainer`（配合 `assistant_only_loss` / completion-only collator）、`paged_adamw_8bit`、Cosine LR + Warmup 与 `gradient_checkpointing`。
  - **§4 微调训练监控与效果验收**：
    - 怎么看 SFT 的 Train/Val Loss？（通常 **2～3 个 Epoch** 即可，Val Loss 一旦反弹立刻停——过度训练会严重背诵并丧失泛化！）；
    - 验收三维：目标任务基准集提升 + 通用能力回归测试（确认没变傻）+ 输出格式合规率。
- **必配完整实战配置样例**：
  - 展示同一条领域问答样本在原始 JSONL → ChatML 渲染 → Loss Mask（`-100` 屏蔽区间与有效计算区间）三阶段的精确变换。
- **必配 Mermaid 图表**：
  1. Prompt vs RAG vs Fine-tuning 工程选型决策树。
  2. 端到端 QLoRA 微调流水线（数据清洗与通用回放配比 → 4-bit 加载与 LoRA 注入 → SFTTrainer 训练 → 合并导出与回归评测）。
- **必配代码实验**：
  - 提供一份**可直接作为个人微调脚手架的完整 Python 脚本**（基于 `transformers` + `peft` + `bitsandbytes` + `trl` 的 `SFTTrainer`），包含 QLoRA 4-bit 配置、全线性层 `LoraConfig`、BF16 混合精度、梯度检查点、梯度累积、验证集评估与模型权重合并保存逻辑。
- **避坑专栏**：微调 10 个 Epoch 把模型训成只会复读训练集的复读机、不混入通用数据导致模型连基本对话和格式都忘了（灾难性遗忘）、用微调试图往模型里硬塞“昨天的新闻/动态价格”（该用 RAG）、`pad_token` 错设成 `eos_token` 导致模型学不会在句尾输出 EOS 停止生成！

---

### 文件 7：`06-inference-prefill-decode-and-kv-cache.md`（阶段 4 上：推理引擎核心——Prefill/Decode 与 KV Cache 精算）

- **本章定位**：揭开 LLM 推理性能的全部秘密！学完这一章，你将用硬件第一性原理一眼看穿“为什么并发一高就 OOM、为什么加长输入首字慢、为什么生成速度永远卡在某个天花板”。
- **生动开场类比**：
  - 把自回归生成 500 个字比作**写一篇 500 字的作文**：
    - **无 KV Cache**：每写一个新字，都要把前面已经写好的所有字重新从头算一遍注意力（总计算量 $O(N^3)$，极度浪费！）；
    - **有 KV Cache**：把前面算过的 Key 和 Value 向量存进“草稿本（显存）”，每写一个新字只需要算这个新字的 Q/K/V，拿它去查草稿本即可（计算量直降到 $O(N^2)$，**以显存换算力**！）。
  - **Prefill（预填充）vs Decode（解码）**：
    - **Prefill**：一次并行吃进全部 Prompt（大矩阵乘大矩阵 GEMM）→ **Compute-Bound（算力密集）**，决定 **TTFT（首字延迟）**；
    - **Decode**：每次只吐 1 个新 Token（向量乘矩阵 GEMV），但每吐 1 个字都必须把整个 14GB 模型权重 + 全部 KV Cache 从显存搬到计算单元一次！→ **Memory-Bandwidth-Bound（显存带宽密集）**，决定 **TPOT / TPS（吐字速度）**！
- **逐节必须覆盖的内容**：
  - **§1 自回归推理两阶段深度解剖（Prefill vs Decode）**：
    - 算术强度（Arithmetic Intensity = FLOPs / Bytes）与 **Roofline 模型直觉**；
    - 为什么 Batch Size=1 时，Decode 阶段 H100 的算力利用率不到 5%？增大 Batch Size 如何把 GEMV 变成 GEMM 从而大幅提升总吞吐？
  - **§2 KV Cache 精确显存计算公式（面试与容量规划必背）**：
    $$\text{KV Cache Bytes} = 2 \times B \times S \times L \times n_{kv} \times d_h \times \text{bytes\_per\_elem}$$
    - 逐项拆解每个因子（$2$ 代表 K 和 V，$B$ 为 Batch Size，$S$ 为总序列长，$L$ 为层数，$n_{kv}$ 为 KV 头数，$d_h$ 为每头维度）；
    - 展示为什么 GQA（$n_{kv}=8$ vs $32$）直接让单卡支持的最大并发数翻 4 倍！
  - **§3 Prefix Caching（前缀缓存 / RadixAttention）**：
    - 多个请求共享相同的 System Prompt、Tool Schema 或长文档前缀时，直接复用已算好的 KV Cache 块——彻底打通 Agent 章节里的 **Prompt Caching 底层原理**！
  - **§4 Speculative Decoding（投机采样）无损加速**：
    - “小模型（Draft Model）飞快一口气草拟 5 个 Token → 大模型（Target Model）一次并行 Prefill 校验接收几个”——利用大模型的算力富余，在不改变输出概率分布的前提下实现 **1.5×～2.5× 无损加速**！
  - **§5 解码采样策略精讲**：Greedy、Beam Search、Temperature、Top-k、Top-p (Nucleus)、Min-p、Repetition / Frequency Penalty 的直观作用与组合顺序。
- **必配手算数值样例**：
  - **算账 1（KV Cache 显存）**：计算 **LLaMA-3 8B**（$L=32, n_{kv}=8, d_h=128$, FP16=2B）在序列长 $S=8192$、并发 $B=16$ 时的 KV Cache 总显存（$2 \times 16 \times 8192 \times 32 \times 8 \times 128 \times 2 \approx 16\text{ GB}$），加上 16 GB 模型权重 = 32 GB，立刻算出 24GB 显卡放不下！
  - **算账 2（Roofline 带宽理论极限 TPS）**：单张 RTX 4090 显存带宽约 $1008\text{ GB/s}$，跑 FP16 的 8B 模型（权重 16 GB），Batch=1 时每吐 1 个 Token 至少搬运 16 GB 权重 → 理论极限速度 $\le 1008 / 16 \approx 63\text{ tokens/s}$！而 INT4 量化（权重 4.5 GB）瞬间把带宽上限拉到 $\sim 220\text{ tokens/s}$——瞬间悟透为什么量化在单并发下能直接提速 3～4 倍！
- **必配 Mermaid 图表**：
  1. Prefill（并行吃 Prompt，Compute-Bound）vs Decode（逐字查 KV Cache，Memory-Bound）两阶段对比流程图。
  2. Prefix Caching 多请求共享 KV 块树与 Speculative Decoding（小模型起草 + 大模型一次并行验签）示意图。
- **必配代码实验**：
  - 用纯 PyTorch 手写一个带与不带 `past_key_values`（KV Cache）的微型 Causal Self-Attention 自回归生成对比实验，实测生成 200 个 Token 时的真实耗时差异，并验证两种方式输出的 logits 数值误差 $< 10^{-5}$！
- **避坑专栏**：只按模型权重大小买显卡而忘了算高并发长上下文下的 KV Cache 爆炸、把不同用户的动态内容放进 System Prompt 头部导致 Prefix Caching 命中率归零、在 Decode 瓶颈场景下盲目追求更高 TFLOPS 算力却忽略 GPU 显存带宽。

---

### 文件 8：`07-flashattention-pagedattention-and-vllm.md`（阶段 4 下：FlashAttention、PagedAttention 与现代推理框架）

- **本章定位**：深入现代 LLM 推理系统三大神级工程创新——**FlashAttention、PagedAttention、Continuous Batching**，看懂 vLLM / SGLang 为什么能比朴素 HuggingFace `generate()` 快上 **10～24 倍**！
- **生动开场类比**：
  - **GPU 显存层级**：HBM（高带宽主显存，如 80GB，空间大但取货慢）vs SRAM（片上高速缓存，仅 ~20MB，极小但速度快 **10~20 倍**）。标准 Attention 就像做一道菜每切一刀都要把食材搬回楼下冷库（HBM）再搬回来，把 $N \times N$ 巨大的注意力矩阵反复读写 HBM；**FlashAttention** 则是把食材切小块（Tiling），在案板（SRAM）上一气呵成算完 Online Softmax，**全程绝不把 $N \times N$ 矩阵写回 HBM**！
  - **PagedAttention** = 传统 KV Cache 要提前按最大长度（如 4096）分配一块连续显存（就算最后只生成 50 个字也占着 4096 的坑，浪费 60%~80% 显存！）；PagedAttention 借鉴操作系统**虚拟内存分页**，把 KV Cache 切成一个个固定大小的 Block（如每块 16 个 Token），按需动态申请、物理不连续、通过 Block Table 逻辑映射——显存浪费降到 **<4%**，并发吞吐暴涨数倍！
  - **Continuous Batching（连续批处理）** = 传统静态批处理像“一车 8 个乘客必须等最慢的那个买完东西才发车”；Continuous Batching 则是**迭代级调度（Iteration-Level Scheduling）**——每吐完 1 个 Token，谁写完了立刻下车，新请求立刻无缝上车补位！
- **逐节必须覆盖的内容**：
  - **§1 FlashAttention（IO-Aware Exact Attention）核心原理**：
    - 为什么标准 Attention 的瓶颈不是计算量而是 HBM 读写（$O(N^2)$ 显存占用与 IO）？
    - 分块计算（Tiling）+ **Online Softmax**（维护局部最大值 $m$ 与归一化分母 $l$ 的递推修正公式，保证数学结果 **100% 精确无近似**！）+ 反向重计算（Recomputation 用少量额外算力换取彻底免存 $N \times N$ 矩阵）。
  - **§2 PagedAttention 内存管理革命**：
    - 内部碎片、外部碎片与预留浪费剖析；
    - Logical KV Blocks → Block Table → Physical KV Blocks 的映射机制，以及如何天然支持 Beam Search / 并行采样时的 **Copy-on-Write（写时复制）** 显存共享！
  - **§3 调度引擎进化：Continuous Batching 与 Chunked Prefill**：
    - Static Batching 气泡浪费 vs Continuous Batching 满载吞吐；
    - **Chunked Prefill（分块预填充）**：把一个 16K 的超长 Prefill 切成若干小块，与正在 Decode 的请求混批执行，防止长输入请求把其他在线用户的 Decode 延迟卡顿好几秒！
    - Prefill-Decode 分离部署（PD Disaggregation）前沿直觉简介。
  - **§4 现代推理引擎选型对比**：HuggingFace `transformers` vs **vLLM** vs **SGLang**（RadixAttention 前缀树复用在多轮 Agent 场景极强）vs **llama.cpp / Ollama**（个人端侧 CPU/混合推理神器）。
- **必配手算/算法推演样例**：
  - 给定长度为 4 的 logits 向量 $[2.0, 4.0, 1.0, 5.0]$，分两块 `[2.0, 4.0]` 和 `[1.0, 5.0]` **手算一遍 Online Softmax 递推更新过程**，验证最终输出与一次性全局 Softmax 100% 严格相等！
- **必配 Mermaid 图表**：
  1. 标准 Attention（频繁往返 HBM 存 $N\times N$ 矩阵）vs FlashAttention（SRAM 分块融合计算）内存 IO 对比图。
  2. PagedAttention 逻辑块 → Block Table → 非连续物理块（含共享前缀 Copy-on-Write）映射图。
  3. Static Batching（大量灰色等待气泡）vs Continuous Batching（迭代级无缝插队）时间轴对比图。
- **必配代码实验**：
  - 用纯 Python/NumPy 手写一个 35 行的 **Tiled Online Softmax + 分块 Attention 教学原型**，验证与标准全局 Attention 的输出最大绝对误差 $< 10^{-6}$；并附带编写一个模拟 **Static Batching vs Continuous Batching** 吞吐对比的轻量仿真脚本，直观打印 GPU 利用率提升倍数！
- **避坑专栏**：把 HuggingFace 原生 `model.generate()` 直接包进 FastAPI 上生产高并发导致吞吐低 10 倍且迅速 OOM、在 vLLM 中忘记根据显卡容量调优 `--gpu-memory-utilization` 和 `--max-model-len` 导致启动失败、忽略 Chunked Prefill 导致偶发长 Prompt 拖慢全局 P99 延迟。

---

### 文件 9：`08-quantization-and-local-serving.md`（阶段 5：模型量化原理、AWQ/GPTQ/GGUF 与部署实战）

- **本章定位**：彻底讲透“怎么把一个 16GB/140GB 的大模型无损/微损压缩 2～4 倍，塞进单张消费级显卡或笔记本，同时还能跑得飞快”，涵盖核心数学、离群点难题与主流生态实战。
- **生动开场类比**：
  - **量化（Quantization）** 就像把一张 24-bit 无损 RAW 照片压成高质量 WebP：人眼几乎看不出画质下降，体积却小了 4 倍，加载速度快了 4 倍！
  - **LLM 量化的头号杀手——激活值离群点（Activation Outliers）**：如果一个班 99 个人身高都在 1.6m~1.8m，突然混进一个 10 米高的巨人，为了把巨人也塞进只有 16 个刻度的 INT4 尺子里，剩下 99 个普通人全都被挤到了同 1 个刻度里（精度彻底毁灭！）。**LLM.int8()、SmoothQuant、AWQ** 全部都是为了解决这“1% 的巨人”而生的！
- **逐节必须覆盖的内容**：
  - **§1 浮点数与整数格式全景**：
    - FP32 / FP16（指数位 5 位，易溢出）/ BF16（指数位 8 位同 FP32，训练首选）/ **FP8（E4M3 / E5M2，H100+ 原生硬件加速）** / INT8 / INT4；
    - 区分 **仅权重量化（Weight-Only：W4A16，省显存 + 提 Decode 带宽速度）** vs **权重+激活联合量化（W8A8 / FP8，利用 Tensor Core 提 Prefill 算力速度）**。
  - **§2 对称量化与非对称量化数学推导**：
    - 缩放因子 $s$、零点 $z$、量化 $q = \text{clamp}(\text{round}(x/s) + z)$ 与反量化 $\hat{x} = s(q - z)$；
    - 量化粒度演进：Per-Tensor（太粗）→ Per-Channel（按行/列）→ **Per-Group（如 group_size=128，当前 INT4 标配，极低开销换极高精度）**。
  - **§3 主流 LLM 量化算法全景对比**：
    - **LLM.int8()**：离群通道分离回 FP16 计算（显存省了但计算变慢）；
    - **SmoothQuant**：数学等价迁移难度（把激活值的离群倍率平滑转移到权重上：$Y = (X \operatorname{diag}(s)^{-1}) \cdot (\operatorname{diag}(s) W)$，实现高效 W8A8）；
    - **GPTQ**：基于二阶海森矩阵逐列量化并补偿剩余列误差（需要校准集，精度高但偶尔过拟合校准集）；
    - **AWQ（Activation-aware Weight Quantization，当前 GPU W4A16 黄金标准）**：核心洞察——**并非所有权重同等重要，只看激活值幅值就能找出 1% 的关键权重通道**，通过通道缩放保护这 1% 权重，无需反向传播、泛化极强、推理极快！
    - **GGUF & K-Quants（`Q4_K_M` / `Q5_K_M` / `Q8_0`）**：`llama.cpp` 与 Ollama 的混合精度块量化魔法（对敏感层给更多 bit，性价比之王 `Q4_K_M`）。
  - **§4 生产部署与本地压测实战**：
    - 生产 GPU 服务：**vLLM** 启动 OpenAI 兼容服务（支持 AWQ/FP8、`--enable-prefix-caching`、无缝接入前面的 LangChain/Agent！）；
    - 本地开发/端侧：**Ollama / llama.cpp** 运行 GGUF 模型与显存分层 offload；
    - 压测关键指标：TTFT、TPOT、总吞吐（tokens/s）、P95/P99 延迟与困惑度/任务精度退化检验。
- **必配手算数值样例**：
  - 给定一组 4 个 FP16 权重 `[-1.2, 0.3, 0.8, 2.4]`，分别手算 **INT4 对称量化（$[-7, 7]$）** 与 **INT4 非对称量化（$[0, 15]$）** 的缩放因子 $s$、零点 $z$、量化整数 $q$、反量化值 $\hat{x}$ 及均方量化误差 MSE，直观看到非对称量化在偏斜分布上的明显优势！
- **必配 Mermaid 图表**：
  1. 精度格式（FP32/BF16/FP8/INT8/INT4）与量化粒度（Per-Tensor → Per-Channel → Per-Group）对比图。
  2. 离群点破坏量化示意 + GPTQ / AWQ / SmoothQuant / GGUF 四大算法选型决策树。
- **必配代码实验**：
  - 用纯 PyTorch/NumPy 手写 **Per-Tensor vs Per-Group (g=128) INT4 对称与非对称量化/反量化器**，在一个带离群通道的合成权重矩阵上实测量化误差，并演示 **AWQ 风格的通道缩放保护**如何把误差降低一个数量级！同时给出完整的 **vLLM 启动 AWQ/Prefix-Caching 服务 + OpenAI 客户端压测脚本**。
- **避坑专栏**：给 1B~3B 小模型硬压 INT4 导致智商断崖式下跌（模型越小对低比特量化越敏感！）、不测业务准确率只看显存变小就上线、把 AWQ 模型错用纯 CPU 跑导致速度极慢（CPU/混合推理用 GGUF，NVIDIA GPU 高并发用 AWQ/FP8 + vLLM）、忽视量化校准集与目标业务领域差异。

---

### 文件 10：`09-cheatsheet-calculators-and-interview-qa.md`（总复习：显存吞吐速算卡、翻车字典与 30 问）

- **本章定位**：微调炼丹、推理选卡、架构评审与大模型算法/工程面试前的终极速查手册。
- **必须包含内容**：
  - **§1 LLM 显存与吞吐速算公式一页纸**：
    - 模型权重显存（FP32 / FP16 / INT8 / INT4）；
    - 全参训练 vs LoRA vs QLoRA 显存估算公式；
    - KV Cache 精确公式与主流模型（7B/8B/32B/70B）单 Token KV 字节数速查表；
    - 预训练算力 $C \approx 6ND$ 与推理带宽上限 $\text{TPS}_{\max} \approx \text{BW} / \text{ModelBytes}$ 速算表。
  - **§2 10 大微调与推理生产翻车故障诊断字典**：
    1. 微调后模型无限复读停不下来（EOS / Chat Template 不匹配）；
    2. 微调后垂直任务好了一点但通用能力暴跌（灾难性遗忘/缺通用回放数据）；
    3. QLoRA 训练依然 OOM（激活值未开 `gradient_checkpointing` 或序列过长）；
    4. LoRA Loss 降不下去（学习率太小或 `target_modules` 挂太少）；
    5. 推理并发稍高就 OOM（KV Cache 爆炸/未调 `max_model_len`）；
    6. 单并发生成速度慢如蜗牛（权重精度过高触达显存带宽墙）；
    7. 长 Prompt 进来把所有在线用户卡顿数秒（未开 Chunked Prefill）；
    8. INT4 量化后代码/数学能力暴跌（离群点未保护或小模型过度量化）；
    9. Prompt Caching 始终不命中（头部塞了动态时间/随机 ID）；
    10. 推理结果和微调评估时不一致（Chat Template 或量化/采样参数不一致）。
  - **§3 30 道高频深度面试与科研问答**：每题必须采用「核心结论先行 + 底层数学/硬件机理 + 工程选型与追问延伸」，全覆盖 Tokenizer、RoPE、GQA、SwiGLU、MoE、Scaling Laws、ZeRO、SFT Loss Mask、RLHF vs DPO vs GRPO、LoRA 初始化与合并、QLoRA 三板斧、Prefill vs Decode、KV Cache、Roofline、FlashAttention、PagedAttention、Continuous Batching、Speculative Decoding、AWQ vs GPTQ vs GGUF。
  - **§4 5 道硬核综合手算母题（零跳步满分答案）**：
    1. 现代 8B 模型（GQA + SwiGLU）逐模块参数量与 GQA 显存节余精算；
    2. 7B 模型全参 DDP vs ZeRO-3 vs LoRA vs QLoRA 显存对比精算；
    3. 某 32B 模型在 2×A100 80GB 上支持 16K 上下文的最大并发 Batch Size 估算（含 KV Cache）；
    4. INT4 非对称量化与反量化误差逐项手算；
    5. Roofline 模型估算单卡 RTX 4090 / A100 运行 FP16 vs AWQ INT4 模型的理论最大吐字速度（tokens/s）。

---

## 四、双轨学习节奏规划（供学习者自选）

### 4.1 A 轨：5 周扎实全栈版（推荐）

| 周次 | 学习文件 | 核心目标与产出 | 必过验收关卡 |
| :---: | :--- | :--- | :--- |
| **第 1 周** | `00` + `01` | 吃透 BPE、Chat Template 与现代 LLaMA/MoE 架构 | 手写极简 BPE 与现代 LLaMA Block（RoPE + GQA + SwiGLU） |
| **第 2 周** | `02` + `03` | 掌握 Scaling Laws、ZeRO 切分与 SFT/DPO/GRPO 后训练 | 独立手算 ZeRO 显存；手写 SFT Loss Mask 与 DPO/GRPO Loss |
| **第 3 周** | `04` + `05` | 彻底攻克 LoRA/QLoRA 数学、数据工程与微调闭环 | 手写 `LoRALinear` 验算无损合并；跑通完整 `SFTTrainer` QLoRA 脚手架 |
| **第 4 周** | `06` + `07` | 吃透 Prefill/Decode、KV Cache、FlashAttention 与 vLLM | 手写带 KV Cache 生成与 Tiled Online Softmax；精确手算并发显存 |
| **第 5 周** | `08` + `09` | 精通 INT4/AWQ/GGUF 量化部署与全量速算复盘 | 手写 Per-Group 量化对比实验；闭卷通过 30 问与 5 道硬核手算母题 |

### 4.2 B 轨：2 周紧凑速通版（适合快速微调/部署或算法面试冲刺）
- **第 1 周**：`00` → `01`（重点 RoPE/GQA/MoE）→ `03`（SFT/DPO/GRPO）→ `04` → `05`（LoRA/QLoRA 实战）
- **第 2 周**：`06`（KV Cache & Roofline）→ `07`（FlashAttention & PagedAttention）→ `08`（AWQ/GGUF/vLLM）→ `09`（速算与 30 问）

---

## 五、仓库集成与渲染技术规范（硬性红线）

所有生成的文件都将直接由本仓库的 **Astro 静态网站**（含 KaTeX 数学渲染、Mermaid 可放大图表、H2–H5 侧边栏目录树）构建展示，必须严格遵守：

1. **目录与文件命名**：全部放入 `topics/llm_foundations/`，文件名严格对齐第二节表格（小写英文 + 数字前缀 + 短横线）。
2. **专题注册（`plan/tracks.json`）**：全部 11 份文件完成后，在 `plan/tracks.json` 中新增专题 `llm-foundations`（`dir: "topics/llm_foundations"`，`name: "LLM 原理、微调与推理"`，`shortName: "LLM 底层"`，`status: "active"`，`pinned: true`，`color: "violet"`，保留原有其他所有专题不变）。
3. **标题层级规范**：每篇文档仅一个 `#` 一级标题，正文清晰使用 `##`、`###`、`####`。
4. **LaTeX / KaTeX 规范**：行内公式 `$...$`，独立公式 `$$...$$` 独占段落且前后空行；普通正文涉及美元金额写 `10 美元` / `USD 10`（或转义 `\$10`），严禁未闭合 `$`。
5. **Mermaid 语法规范**：仅使用标准 `flowchart TD` / `flowchart LR` / `graph TD` / `sequenceDiagram`；**凡节点文本包含括号 `()`、方括号 `[]`、冒号 `:`、竖线 `|`、引号或 `<br/>`，节点标签必须用双引号包裹**（例如 `A["QLoRA (NF4 存储 + BF16 计算)"]`）。
6. **数值验算与零占位符红线**：
   - 所有参数量、显存、算力、量化误差、DPO/GRPO 数值必须逐项真实计算并复核无误；
   - 全套 11 份文件中绝不允许出现 `TODO`、`待补充`、`此处省略`、`略` 等任何偷懒内容。

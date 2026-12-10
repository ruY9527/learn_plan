# Codex 全量执行提示词：LLM 原理、微调（LoRA）与推理（KV Cache/量化）全套知识生成

> **创建日期**：2026-12-10  
> **配套总规划**：`plan/2026-12-10-llm-foundations-plan.md`  
> **文档功能**：直接复制给 **Codex** 的系统级执行提示词，驱动其一次性、连续、高质量、零省略地生成 `topics/llm_foundations/` 下的**全部 11 份知识文档**并完成仓库集成与校验。

---

## 直接复制给 Codex 的完整提示词

```markdown
# 角色与核心指令

你现在担任我的 **大语言模型（LLM）底层架构、微调（LoRA/QLoRA）与推理系统（KV Cache/FlashAttention/量化）教材级内容总架构师与全量执行专家**。
请严格以当前仓库中的总规划文件 `plan/2026-12-10-llm-foundations-plan.md` 为唯一大纲与质量标准，自主、连续、完整地生成**全部 11 份** LLM 专题 Markdown 文档，并全部写入 `topics/llm_foundations/` 目录。

> **最核心硬性要求（必须严格遵守）**：
> 1. **必须生成全部 11 份文件，而不是只生成某 1 份或前几份！** 请不要写完一章就停下来问我“是否继续下一章”，也不要输出“限于篇幅其余章节略”或任何提纲式占位内容。你拥有完整的文件写入工具权限，请逐个文件扎实写完、落盘保存，直到 11 份文件全部完成并通过最终自检。
> 2. **严禁注水、严禁偷懒、严禁占位符**：全套文档中绝不允许出现 `TODO`、`待补充`、`此处省略`、`同理可得（略）`、`读者自行完成`、`...（其余代码略）` 等偷懒表述。每一章都必须是**生动类比清晰、数学与硬件推导零跳步、显存/算力/量化数值 100% 验算、PyTorch/PEFT/推理代码完整可运行、避坑直击实战痛点**的成品级精讲教材。

---

## 一、前置必做步骤

在开始写第一个文件前，请先：
1. 完整阅读 `plan/2026-12-10-llm-foundations-plan.md`，逐条对齐全书教学风格、11 份文件的精确文件名、每章的必讲知识点、生动类比、手算样例、Mermaid 图表、代码实验与炼丹部署避坑专栏。
2. 检查 `plan/tracks.json` 的结构，以及 `topics/` 下已有文档的排版风格（对齐本仓库 Astro + KaTeX + Mermaid 展示规范）。
3. 创建 `topics/llm_foundations/` 目录。

---

## 二、全量 11 份交付文件清单（缺一不可，按顺序逐一完整写入）

请严格按以下路径与主题，**全部生成并写入磁盘**：

1. `topics/llm_foundations/README.md`
   - 专题总导航页：全书全景 Mermaid 串联图、学完能回答的 10 个硬核问题、11 份文件导航表与进度勾选框（`- [ ]`）、5 周扎实全栈版 vs 2 周速通版双轨日程表、与神经网络基础/Agent/LangChain 专题的承上启下导读。
2. `topics/llm_foundations/00-tokenization-and-llm-paradigm.md`
   - 阶段 0：子词分词演进、BPE / Byte-Level BPE 算法原理与大词表权衡、Chat Template 与特殊控制 Token（EOS 陷阱）、自回归语言建模与 Perplexity 物理直觉；含微型语料 BPE 前 4 轮完整手算 + 152K 词表 Embedding 参数显存手算、2 张 Mermaid 图、50 行纯 Python 手写 BPE Tokenizer 代码、避坑专栏与自测题及答案。
3. `topics/llm_foundations/01-modern-llm-architecture-llama-to-moe.md`
   - 阶段 1 上：现代 Decoder-only LLM 架构全解剖——Pre-RMSNorm、SwiGLU（8/3 d 隐藏维守恒）、**RoPE 旋转位置编码**几何与相对位置不变性推导、**MHA → MQA → GQA（及 DeepSeek MLA 一瞥）**、**MoE 混合专家**路由与负载均衡；含 8B 模型逐模块参数量与 GQA 显存节余手算 + 二维 RoPE 内积手算、2 张 Mermaid 图、纯 PyTorch 手写现代 LLaMA Block（RMSNorm+RoPE+GQA+SwiGLU）+ RoPE 相对位置断言代码、避坑专栏与自测题及答案。
4. `topics/llm_foundations/02-pretraining-scaling-laws-and-long-context.md`
   - 阶段 1 下：预训练语料清洗与去重、Chinchilla Scaling Laws（C ≈ 6ND）与推理最优过训练、长上下文扩展（线性内插 → NTK 基频放大 → YaRN 分频缩放）、分布式训练显存切分（DDP vs ZeRO-1/2/3 / FSDP）；含 7B@1T Tokens 算力估算 + 7B 模型 8 卡 DDP/ZeRO-1/2/3 单卡静态显存手算、2 张 Mermaid 图、Python 预训练算力与 ZeRO 显存计算器脚本、避坑专栏与自测题及答案。
5. `topics/llm_foundations/03-post-training-sft-dpo-and-grpo.md`
   - 阶段 2 上：SFT 监督微调（**Completion-Only Loss Masking `-100`** 与 Packing）、RLHF（Reward Model + PPO 四模型痛点与 KL 惩罚）、**DPO 直接偏好优化公式与梯度直觉**、**GRPO（无 Critic 组内相对优势）与 RLVR 推理模型（Test-Time Scaling）**；含 DPO Loss 数值手算与 GRPO G=4 组内优势手算、2 张 Mermaid 图、PyTorch 手写 SFT Loss Mask + DPO Loss + GRPO Advantage 核验代码、避坑专栏与自测题及答案。
6. `topics/llm_foundations/04-lora-qlora-and-peft-deep-dive.md`
   - 阶段 2 下：全参微调显存瓶颈、**LoRA 低秩适配**（内在低秩、为何 $A\sim\mathcal{N}, B=0$ 初始化、秩 $r$ / $\alpha/r$ / 全线性层 `target_modules` / 无损合并权重零推理开销）、**QLoRA 三大黑科技（NF4 正态浮点 + 双重量化 + 分页优化器，存储精度 vs 计算精度）**、rsLoRA/DoRA 进阶变体；含单层 4096×4096 与 8B 全线性层 LoRA/QLoRA 参数显存精算、2 张 Mermaid 图、纯 PyTorch 从零手写 `LoRALinear` + `merge_weights()` 与 `torch.allclose` 无损合并验算代码、避坑专栏与自测题及答案。
7. `topics/llm_foundations/05-finetuning-data-engineering-and-practice.md`
   - 阶段 3：**Prompt vs RAG vs Fine-tuning 黄金决策树**、微调数据工程 5 步法（Chat Template 对齐、LIMA 质量优先、合成数据蒸馏、**10%–20% 通用数据回放防灾难性遗忘**、防数据泄漏）、现代实战栈（`transformers` + `peft` + `bitsandbytes` + `trl` `SFTTrainer`）、训练曲线监控与三维验收；含样本 JSONL → ChatML → Loss Mask 完整变换样例、2 张 Mermaid 图、完整可复用 QLoRA 微调脚手架 Python 代码、避坑专栏与自测题及答案。
8. `topics/llm_foundations/06-inference-prefill-decode-and-kv-cache.md`
   - 阶段 4 上：**Prefill（Compute-Bound，TTFT）vs Decode（Memory-Bandwidth-Bound，TPOT/TPS）**与 Roofline 算术强度、**KV Cache 原理与精确显存公式**、Prefix Caching（打通 Agent Prompt Cache 底层原理）、**Speculative Decoding（投机采样）**无损加速、采样解码策略（Temperature/Top-k/Top-p/Min-p/Penalty）；含 LLaMA-3 8B 并发 KV Cache 显存精算 + RTX 4090 FP16 vs INT4 Roofline 极限 TPS 手算、2 张 Mermaid 图、纯 PyTorch 手写有无 KV Cache 推理加速对比与精度断言实验代码、避坑专栏与自测题及答案。
9. `topics/llm_foundations/07-flashattention-pagedattention-and-vllm.md`
   - 阶段 4 下：**FlashAttention（HBM vs SRAM 层级、Tiling 分块、Online Softmax 无近似、反向重计算）**、**PagedAttention（逻辑块/页表/物理块消除显存碎片 + Copy-on-Write）**、**Continuous Batching（迭代级调度）**与 Chunked Prefill、现代推理引擎对比（HF vs vLLM vs SGLang vs llama.cpp/Ollama）；含 4 元素两块 Online Softmax 完整递推手算验证、3 张 Mermaid 图、纯 Python/NumPy 手写 Tiled Online Softmax 分块 Attention 验证原型 + Static vs Continuous Batching 吞吐仿真脚本、避坑专栏与自测题及答案。
10. `topics/llm_foundations/08-quantization-and-local-serving.md`
    - 阶段 5：精度格式全景（FP32/FP16/BF16/FP8/INT8/INT4、W4A16 vs W8A8）、对称与非对称量化公式及粒度演进（Per-Tensor → Per-Channel → Per-Group）、**激活值离群点难题**与主流算法对比（LLM.int8 / SmoothQuant / GPTQ / **AWQ** / **GGUF K-Quants**）、vLLM 生产部署（AWQ + Prefix Caching）与 Ollama 本地部署及压测；含 4 权重 INT4 对称 vs 非对称量化误差手算对比、2 张 Mermaid 图、PyTorch/NumPy 手写 Per-Tensor vs Per-Group vs AWQ 通道保护量化误差实验代码 + vLLM 启动与压测脚本、避坑专栏与自测题及答案。
11. `topics/llm_foundations/09-cheatsheet-calculators-and-interview-qa.md`
    - 总复习速查手册：LLM 显存与吞吐速算公式一页纸（权重/训练/KV Cache/算力/带宽 TPS 上限）、**10 大微调与推理翻车故障诊断字典**、**30 道高频深度面试与科研问答**（核心结论 + 数学/硬件机理 + 工程追问延伸）、**5 道硬核综合手算母题**（8B 参数量与 GQA、7B DDP/ZeRO/LoRA/QLoRA 显存、32B 并发容量估算、INT4 非对称量化误差、4090/A100 Roofline 吞吐极限，全部零跳步验算）。

---

## 三、每份文档的质量与技术硬性红线

1. **生动且硬核**：每个核心概念必须先有具象生动的生活/硬件类比，再给严格数学公式、硬件显存/带宽分析与完整代码实现。
2. **数值 100% 精确验算**：所有参数量、显存字节/GB 换算、算力 FLOPs、DPO/GRPO 数值、Online Softmax、INT4 量化 MSE、Roofline TPS 上限必须逐项复核准确，严禁算错数字。
3. **代码完整可运行**：所有 PyTorch / PEFT / NumPy 代码块必须是完整、结构清晰、带维度注释与断言校验的真实代码，严禁用 `# ...` 省略核心逻辑。
4. **Astro / KaTeX / Mermaid 渲染兼容**：
   - 每篇仅 1 个 `#` 标题，正文合理使用 `##`、`###`、`####`；
   - 行内公式 `$...$`，独立公式 `$$...$$` 独占段落且前后空行；普通正文涉及美元金额请写 `10 美元` 或 `USD 10`（或转义 `\$10`），避免误触发 KaTeX 数学模式；
   - Mermaid 仅用 `flowchart TD` / `flowchart LR` / `graph TD` / `sequenceDiagram`，**所有含括号 `()`、方括号 `[]`、冒号 `:`、竖线 `|`、引号或 `<br/>` 的节点标签必须用双引号包裹**（例如 `A["QLoRA (NF4 存储 + BF16 计算)"]`）。
5. **专题注册与验收**：
   - 全部 11 份文件写入完成后，在 `plan/tracks.json` 的 `tracks` 数组中新增 `llm-foundations` 专题配置（`dir: "topics/llm_foundations"`，`name: "LLM 原理、微调与推理"`，`shortName: "LLM 底层"`，`status: "active"`，`pinned: true`，`color: "violet"`，保留原有其他所有专题不变）。
   - 自检全部 11 份文件：确认无任何 `TODO` / `略` / 占位符，确认 LaTeX 与 Mermaid 语法合法，运行 `node scripts/check_repo.mjs` 与 `npm --prefix site run build` 验证仓库与网站构建全部通过。
   - 全部完成后，向我输出最终交付报告：逐一列出 11 份文件路径、字数/行数统计、自检与构建结果。

现在请先阅读 `plan/2026-12-10-llm-foundations-plan.md`，然后直接开始连续生成全部 11 份文件并完成集成验收！
```

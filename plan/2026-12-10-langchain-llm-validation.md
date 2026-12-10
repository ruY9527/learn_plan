# LangChain 与 LLM 教材交付与验证报告

日期：2026-12-10。两个新增专题各11份，共22份Markdown，已按各自总规划的精确文件名落盘并注册。此前神经网络与AI Agent的22份文档继续保留。

## LangChain 专题检查

- 11份文件与总规划逐项匹配；README含11个读者进度框和5周/2周日程。
- 13个Python代码块逐个执行成功；最终源码SHA-256与运行记录一致。
- 实测Core消息、结构化解析失败修正、LCEL容错与配置、工具注入、混合检索与本地重排fixture、StateGraph循环、SQLite重启恢复、Store、批准/修改/拒绝、时间旅行、Send、子图映射、父图移交、查询重写、流式SSE与本地LangSmith evaluate。
- MCP同时发现并实际执行本地stdio与Streamable HTTP工具，两个回执均为42。
- 复习章包含12组迁移、7类原语、10类故障、30道问答、4道有State/恢复/评测方案的系统设计；每个00—09章另有6道自测与答案。

## LLM 专题检查

- 11份文件与总规划逐项匹配；覆盖分词、架构、预训练、后训练、PEFT、微调数据、KV、Attention/调度、量化部署和速算复习。
- 12个Python代码块逐个执行成功，包含200 Token逐步cache logits对齐、LoRA首步梯度与合并、分块Attention、调度仿真、独立校准/测试量化误差、SFT/DPO/GRPO和速算断言。
- 第05章实际运行PEFT+TRL微型SFT、评估、保存adapter、浮点合并；另在RTX 3060上用本地随机微型LLaMA真实运行NF4+double quantization+LoRA+SFTTrainer两步训练和评估，最终eval_loss约2.32626。此数字只证明链路运行，不表示语言能力。
- SSE客户端通过临时本地HTTP服务检查，2个内容事件、3个usage Token，确认不把分片数当Token数。
- 复习章包含10类故障、30道深度问答、5道逐项手算；每个00—09章另有6道自测与答案。

## 占位符、LaTeX 与 Mermaid 检查

- LangChain：1处公式通过严格KaTeX解析，24张Mermaid通过真实解析器；单H1、标题层级、代码围栏、美元定界、相对链接与JSON均无错误。
- LLM：68处公式通过严格KaTeX解析，23张Mermaid通过真实解析器；单H1、标题层级、代码围栏、美元定界、相对链接与JSON均无错误。
- 未检出TODO、待补充、此处省略、其余代码略等占位内容。检索针对省略式占位，不误判“策略”“忽略”等正常词。
- 连同此前两个专题，44份文档共656处公式、95张图通过解析。新生成22个HTML页面均存在，未含katex-error。

## 仓库检查

- `node scripts/check_repo.mjs`：PASS，54张PNG、54个卡片引用，专题配置有效，无临时资产。
- `git diff --check -- plan/tracks.json scripts/validate_foundations.mjs`：通过。
- 配置快照比较：去除本次新增的langchain-foundations与llm-foundations后，site及全部原有tracks对象与修改前完全相同。
- 未改动用户原有BaseLayout.astro与global.css；没有提交、推送或部署。

## 站点构建检查

- `npm --prefix site run build`：退出码0，137个页面构建成功。
- 新增两个专题各11个页面均存在，没有KaTeX错误节点；最终构建日志保存在证据目录。

## 逐文件篇幅统计

行数包含空行。非空白字符包含正文、Markdown、公式与完整代码，不能等同中文正文字数；另列汉字数。规划中的建议篇幅不替代知识点与运行验收。

### LangChain 与 LangGraph

| 文件路径 | 行数 | 非空白字符 | 汉字 |
| :--- | ---: | ---: | ---: |
| [topics/langchain_foundations/README.md](../topics/langchain_foundations/README.md) | 123 | 4422 | 1930 |
| [topics/langchain_foundations/00-langchain-architecture-and-ecosystem.md](../topics/langchain_foundations/00-langchain-architecture-and-ecosystem.md) | 173 | 6733 | 2304 |
| [topics/langchain_foundations/01-models-messages-prompts-and-structured-output.md](../topics/langchain_foundations/01-models-messages-prompts-and-structured-output.md) | 168 | 6752 | 1821 |
| [topics/langchain_foundations/02-runnable-protocol-and-lcel.md](../topics/langchain_foundations/02-runnable-protocol-and-lcel.md) | 176 | 6280 | 2045 |
| [topics/langchain_foundations/03-tools-binding-and-mcp-integration.md](../topics/langchain_foundations/03-tools-binding-and-mcp-integration.md) | 237 | 8527 | 1639 |
| [topics/langchain_foundations/04-rag-pipeline-and-retrievers.md](../topics/langchain_foundations/04-rag-pipeline-and-retrievers.md) | 212 | 8266 | 2022 |
| [topics/langchain_foundations/05-langgraph-fundamentals-and-state-machine.md](../topics/langchain_foundations/05-langgraph-fundamentals-and-state-machine.md) | 193 | 6797 | 1692 |
| [topics/langchain_foundations/06-memory-checkpointing-and-hitl.md](../topics/langchain_foundations/06-memory-checkpointing-and-hitl.md) | 186 | 7103 | 1816 |
| [topics/langchain_foundations/07-langgraph-multi-agent-and-subgraphs.md](../topics/langchain_foundations/07-langgraph-multi-agent-and-subgraphs.md) | 216 | 6899 | 1567 |
| [topics/langchain_foundations/08-streaming-langsmith-evals-and-production.md](../topics/langchain_foundations/08-streaming-langsmith-evals-and-production.md) | 226 | 7991 | 1683 |
| [topics/langchain_foundations/09-cheatsheet-migration-and-interview-qa.md](../topics/langchain_foundations/09-cheatsheet-migration-and-interview-qa.md) | 273 | 8126 | 3449 |
| 合计 | 2183 | 77896 | 21968 |

### LLM 原理、微调与推理

| 文件路径 | 行数 | 非空白字符 | 汉字 |
| :--- | ---: | ---: | ---: |
| [topics/llm_foundations/README.md](../topics/llm_foundations/README.md) | 110 | 3887 | 1632 |
| [topics/llm_foundations/00-tokenization-and-llm-paradigm.md](../topics/llm_foundations/00-tokenization-and-llm-paradigm.md) | 169 | 6004 | 1880 |
| [topics/llm_foundations/01-modern-llm-architecture-llama-to-moe.md](../topics/llm_foundations/01-modern-llm-architecture-llama-to-moe.md) | 212 | 7385 | 1887 |
| [topics/llm_foundations/02-pretraining-scaling-laws-and-long-context.md](../topics/llm_foundations/02-pretraining-scaling-laws-and-long-context.md) | 154 | 5977 | 2348 |
| [topics/llm_foundations/03-post-training-sft-dpo-and-grpo.md](../topics/llm_foundations/03-post-training-sft-dpo-and-grpo.md) | 168 | 6734 | 2360 |
| [topics/llm_foundations/04-lora-qlora-and-peft-deep-dive.md](../topics/llm_foundations/04-lora-qlora-and-peft-deep-dive.md) | 163 | 5724 | 2003 |
| [topics/llm_foundations/05-finetuning-data-engineering-and-practice.md](../topics/llm_foundations/05-finetuning-data-engineering-and-practice.md) | 194 | 9088 | 1835 |
| [topics/llm_foundations/06-inference-prefill-decode-and-kv-cache.md](../topics/llm_foundations/06-inference-prefill-decode-and-kv-cache.md) | 166 | 6397 | 2137 |
| [topics/llm_foundations/07-flashattention-pagedattention-and-vllm.md](../topics/llm_foundations/07-flashattention-pagedattention-and-vllm.md) | 167 | 5839 | 1907 |
| [topics/llm_foundations/08-quantization-and-local-serving.md](../topics/llm_foundations/08-quantization-and-local-serving.md) | 218 | 8035 | 1992 |
| [topics/llm_foundations/09-cheatsheet-calculators-and-interview-qa.md](../topics/llm_foundations/09-cheatsheet-calculators-and-interview-qa.md) | 260 | 7422 | 2898 |
| 合计 | 1981 | 72492 | 22879 |

## 依赖与实际验证边界

LangChain使用独立虚拟环境，pip check通过。实测langchain 1.5.3、langchain-core 1.9.3、langgraph 1.3.1、langsmith 0.16.10、MCP adapters 0.3.2；完整锁定清单在证据目录。LLM环境复用本机已安装的NumPy与CUDA PyTorch，并在隔离环境安装Transformers/PEFT/TRL等；精确版本另存JSON与requirements列表。版本记录不是对所有未来版本或平台的兼容承诺。
本机NumPy/Torch需要按教材所示导入次序避免重复OpenMP运行时；未设置允许重复运行时的非安全绕过。当前TRL使用warmup_steps与activation_checkpointing；当前Transformers显式use_kernels=False，避免不受本机平台支持的可选Hub kernel替换。NF4微型矩阵触发较慢kernel回退警告，不影响链路正确性，不能据其速度评价大型训练性能。构建仅有既存npm用户配置提示，没有内容或构建错误。
未执行付费/远端模型调用、真实LLM Judge、LangSmith云端写入、大型7B/8B微调、完整预训练/PPO/GRPO、vLLM/Ollama模型加载和真实性能压测。提供了完整可选分支与命令；MCP HTTP/SSE只访问127.0.0.1。RAG embedding、rerank及模型响应fixture均明确标注；纯NumPy Attention与调度脚本只验证数学和仿真模型。

## 修正过的易错结论

1. 给定16字节/参数账本，7B/8卡ZeRO-1和2分别38.5GB、26.25GB，不能照抄42/30。
2. 8B/16并发/8K的FP16 KV为17179869184字节=16GiB=17.179869184GB。
3. 精确8B配置总8030261248参数，全Block线性r16 LoRA为41943040参数；adapter全训练状态0.625GiB与仅Adam状态区分。
4. QLoRA包含未量化词表层与尺度，不能一概按所有参数0.5字节计算；论文65B/48GB不能改成70B/24GB保证。
5. LoRA合并是实数代数等价，浮点需容差，再量化还会引入误差；FlashAttention精确算法同样不等于逐bit输出相同。
6. 4090权重读取理想上限1008/16=63、1008/4.5=224 Token/s，不能当实测或全系统保证。
7. trim_messages并非任意参数下都自动保证工具配对；interrupt恢复从节点开头重跑；PydanticOutputParser并未因现代结构化接口出现就整体废弃。

## 验证证据与复现入口

证据目录：[plan/validation/2026-12-10-langchain-llm](validation/2026-12-10-langchain-llm/)。其中final-audit.json记录每文件SHA-256，两个labs.json记录每代码块SHA-256、退出码和实际输出；structure-audit.json、supplemental-checks.json、tiny-nf4-training.json及原始构建日志分别记录检查结果。
保留的run脚本按根目录下.langchain-validation结构运行：先按依赖记录建立venv与llm-venv，再执行相应脚本。它们从教材提取代码，不维护容易过期的第二份实验实现。补充HTTP/NF4检查复用已提取的labs文件。临时模型、虚拟环境与Node依赖在交付后清理，证据和教材保留。

渲染复查可在临时目录安装mermaid与jsdom，把FOUNDATIONS_VALIDATION_DEPS指向其node_modules，随后运行`node scripts/validate_foundations.mjs langchain_foundations llm_foundations`；省略目录参数会检查四个专题。仓库检查与构建仍使用上面两条命令。

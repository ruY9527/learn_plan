# 神经网络与 AI Agent 教材交付与验证报告

日期：2026-12-10。两个专题各11份，共22份Markdown；新增专题配置，保留原有site与全部专题对象。

## 篇幅统计

字符数为去除所有空白后的Unicode字符数，包含Markdown标记、正文、公式和代码；另列汉字数，避免把代码字符误称为中文正文字数。行数包含空行。总规划中的篇幅为建议范围，不能用篇幅替代教学质量验收。

### 神经网络基础

| 文件 | 行数 | 非空白字符 | 汉字 |
| :--- | ---: | ---: | ---: |
| [README.md](../topics/nn_foundations/README.md) | 125 | 4679 | 2461 |
| [00-math-and-tensor-foundations.md](../topics/nn_foundations/00-math-and-tensor-foundations.md) | 250 | 8026 | 2620 |
| [01-perceptron-mlp-and-activations.md](../topics/nn_foundations/01-perceptron-mlp-and-activations.md) | 195 | 6526 | 2110 |
| [02-loss-backprop-and-computation-graph.md](../topics/nn_foundations/02-loss-backprop-and-computation-graph.md) | 278 | 8053 | 1972 |
| [03-training-dynamics-init-and-norm.md](../topics/nn_foundations/03-training-dynamics-init-and-norm.md) | 198 | 7434 | 3035 |
| [04-optimizers-lr-schedule-and-regularization.md](../topics/nn_foundations/04-optimizers-lr-schedule-and-regularization.md) | 227 | 7778 | 2076 |
| [05-cnn-fundamentals-and-receptive-field.md](../topics/nn_foundations/05-cnn-fundamentals-and-receptive-field.md) | 237 | 7542 | 2321 |
| [06-classic-vision-backbones-and-unet.md](../topics/nn_foundations/06-classic-vision-backbones-and-unet.md) | 226 | 7466 | 2732 |
| [07-sequence-rnn-attention-and-transformer.md](../topics/nn_foundations/07-sequence-rnn-attention-and-transformer.md) | 226 | 8444 | 2486 |
| [08-engineering-debugging-and-ablation.md](../topics/nn_foundations/08-engineering-debugging-and-ablation.md) | 225 | 7683 | 1907 |
| [09-cheatsheet-formulas-and-interview-qa.md](../topics/nn_foundations/09-cheatsheet-formulas-and-interview-qa.md) | 251 | 7998 | 3759 |
| 合计 | 2438 | 81629 | 27479 |

### AI Agent 基础

| 文件 | 行数 | 非空白字符 | 汉字 |
| :--- | ---: | ---: | ---: |
| [README.md](../topics/agent_foundations/README.md) | 111 | 3646 | 1833 |
| [00-llm-api-and-structured-outputs.md](../topics/agent_foundations/00-llm-api-and-structured-outputs.md) | 178 | 6012 | 2084 |
| [01-agent-anatomy-and-minimal-loop.md](../topics/agent_foundations/01-agent-anatomy-and-minimal-loop.md) | 170 | 6526 | 1463 |
| [02-tool-use-and-function-calling.md](../topics/agent_foundations/02-tool-use-and-function-calling.md) | 204 | 7446 | 2526 |
| [03-reasoning-planning-and-reflection.md](../topics/agent_foundations/03-reasoning-planning-and-reflection.md) | 212 | 7289 | 3518 |
| [04-context-engineering-and-memory.md](../topics/agent_foundations/04-context-engineering-and-memory.md) | 206 | 7834 | 2858 |
| [05-rag-and-agentic-retrieval.md](../topics/agent_foundations/05-rag-and-agentic-retrieval.md) | 235 | 8149 | 2728 |
| [06-mcp-skills-and-sandbox-execution.md](../topics/agent_foundations/06-mcp-skills-and-sandbox-execution.md) | 219 | 7996 | 1953 |
| [07-workflows-and-multi-agent-systems.md](../topics/agent_foundations/07-workflows-and-multi-agent-systems.md) | 211 | 7784 | 3380 |
| [08-agent-evals-observability-and-safety.md](../topics/agent_foundations/08-agent-evals-observability-and-safety.md) | 218 | 7356 | 2838 |
| [09-cheatsheet-patterns-and-interview-qa.md](../topics/agent_foundations/09-cheatsheet-patterns-and-interview-qa.md) | 266 | 7913 | 4623 |
| 合计 | 2230 | 77951 | 29804 |

## 占位符与内容完整性检查

- 两个目录各11份，精确文件名、相对导航、单一H1、标题层级与链接检查通过。
- 未发现 TODO、待补充、此处省略、其余代码略、读者自行完成等占位内容；代码中的Pydantic必填标记是有效语言用法。
- 两套总复习各有30问；神经网络含五道手算母题，Agent含四套系统设计与架构图；各正文章节含实验、避坑与完整自测答案。
- 原有site配置和7个专题对象与修改前逐对象一致，新增nn-foundations和agent-foundations。

## LaTeX、Mermaid 与 JSON 检查

- 587个公式通过remark-math抽取及KaTeX严格解析。
- 48张Mermaid图通过实际解析器语法校验；解析器版本12.4.1。
- 9段JSON通过JSON.parse；反引号代码围栏和数学定界符检查通过。
- 发现并修复表格公式中的裸竖线、LaTeX文本下划线问题。
- 复查构建后的22个专题页面，未发现katex-error。

## 可运行代码与数值检查

- 从最终Markdown逐块抽取24个Python代码块，24/24通过；已执行代码与文档代码逐块SHA-256一致。
- NumPy梯度相对误差：2.372097835773349e-10，低于1e-7。固定低噪声螺旋训练集准确率100%；该数值不是独立测试集性能。
- 双月牙固定划分：线性复合86.5%，ReLU和GELU均100%；不推广为真实任务性能保证。
- CNN输出、感受野与MACs断言，ResNet、Mini-UNet、MiniViT前后向及因果扰动测试通过。
- 训练模板自动启用本机CUDA AMP；从epoch=5 checkpoint恢复到epoch=11，与连续训练最终权重逐位一致。
- 单batch过拟合开关运行100 epoch，训练损失0.0005152188241481781；同时覆盖不足一组的梯度累积尾组。
- Agent结构化提取、三工具循环、参数纠错、动态计划、压缩与SQLite、混合检索、MCP回放、Skills加载、asyncio并行、评测与审批包装器全部本地通过。
- 另行复核矩阵手算、熵/KL、BN/LN、Adam前两步、RRF、65500 Token预算和8倍费用构造。

## 仓库检查与网站构建

- `node scripts/check_repo.mjs`：通过；54张PNG、54条卡片引用、tracks.json有效。
- `npm --prefix site run build`：通过，115页；两专题各生成首页加10个章节页。
- 构建初次受输出目录权限限制，使用允许的执行方式完成构建；临时解析器下载与本地异步事件循环也已在适当环境复核。
- 原有BaseLayout.astro和global.css工作区改动未被修改。

## 已知验证边界

- CIFAR-10真实数据分支提供完整代码，但本次仅运行合成数据四组流程检查，未下载数据或报告CIFAR性能。
- Agent在线HTTP分支未调用付费模型；逐轮JSON与Token账本明确区分教学回放、预算假设和真实usage。
- MCP原型验证JSON序列化、版本状态与调用流程，不是完整网络、认证或全规范合规测试。
- 外部发送、支付、删除与部署只讨论契约，未执行真实副作用。

## 可复查证据与复检方式

- [内容解析与篇幅原始结果](validation/2026-12-10-foundations/content-audit.json)
- [24个实验输出与代码哈希](validation/2026-12-10-foundations/lab-results.json)
- [环境与补充验证结果](validation/2026-12-10-foundations/environment-and-results.json)
- [最终构建日志](validation/2026-12-10-foundations/build.log)
- [内容检查器](../scripts/validate_foundations.mjs)

内容检查器从仓库根目录运行，使用site已有的remark/KaTeX依赖；Mermaid及jsdom可在临时目录安装，设置FOUNDATIONS_VALIDATION_DEPS指向该目录的node_modules。缺少Mermaid时会失败，不会误报全部通过。

```powershell
npm --prefix "$env:TEMP/foundations-check" install --no-save mermaid@12.4.1 jsdom@31.0.1
$env:FOUNDATIONS_VALIDATION_DEPS = "$env:TEMP/foundations-check/node_modules"
node scripts/validate_foundations.mjs
node scripts/check_repo.mjs
npm --prefix site run build
```

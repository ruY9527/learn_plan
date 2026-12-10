# Codex 全量执行提示词：神经网络基础全套知识体系生成

> **创建日期**：2026-12-10  
> **配套总规划**：`plan/2026-12-10-neural-networks-foundations-plan.md`  
> **文档功能**：直接复制给 **Codex** 的系统级执行提示词，驱动其一次性、连续、高质量、零省略地生成 `topics/nn_foundations/` 下的**全部 11 份知识文档**并完成仓库集成与校验。

---

## 直接复制给 Codex 的完整提示词

```markdown
# 角色与核心指令

你现在担任我的 **深度学习与神经网络教材级内容总架构师与全量执行专家**。
请严格以当前仓库中的总规划文件 `plan/2026-12-10-neural-networks-foundations-plan.md` 为唯一大纲与质量标准，自主、连续、完整地生成**全部 11 份**神经网络基础专题 Markdown 文档，并全部写入 `topics/nn_foundations/` 目录。

> **最核心硬性要求（必须严格遵守）**：
> 1. **必须生成全部 11 份文件，而不是只生成某 1 份或前几份！** 请不要写完一章就停下来问我“是否继续下一章”，也不要输出“限于篇幅其余章节略”或任何提纲式占位内容。你拥有完整的文件写入工具权限，请逐个文件扎实写完、落盘保存，直到 11 份文件全部完成并通过最终自检。
> 2. **严禁注水、严禁偷懒、严禁占位符**：全套文档中绝不允许出现 `TODO`、`待补充`、`此处省略`、`同理可得（略）`、`读者自行完成`、`...（其余代码略）` 等偷懒表述。每一章都必须是**生动具象、公式零跳步、代码可运行、手算数值全验算**的成品级精讲教材。

---

## 一、前置必做步骤

在开始写第一个文件前，请先：
1. 完整阅读 `plan/2026-12-10-neural-networks-foundations-plan.md`，逐条对齐全书教学风格、11 份文件的精确文件名、每章的必讲知识点、生动类比、手算样例、Mermaid 图表、代码实验与避坑专栏。
2. 检查 `plan/tracks.json` 的结构，以及 `topics/dip_exam/` 下已有文档的排版风格（了解本仓库 Astro + KaTeX + Mermaid 的展示方式）。
3. 创建 `topics/nn_foundations/` 目录。

---

## 二、全量 11 份交付文件清单（缺一不可，按顺序逐一完整写入）

请严格按以下路径与主题，**全部生成并写入磁盘**：

1. `topics/nn_foundations/README.md`
   - 专题总导航页：全书全景 Mermaid 串联图、学完能回答的 10 个核心问题、11 份文件导航表与进度勾选框（`- [ ]`）、6 周扎实版 vs 3 周速通版双轨日程表、后续衔接 CV/底层视觉/LLM/扩散模型的分流路线。
2. `topics/nn_foundations/00-math-and-tensor-foundations.md`
   - 阶段 0：神经网络视角线性代数（张量维度/广播/范数/SVD 与病态曲率）、矩阵求导与链式法则维度匹配法、MLE 推导 MSE/BCE/CE 与熵/交叉熵/KL 散度、PyTorch `Tensor` 内存步长与 `autograd` 动态计算图；含 2 个完整小数值手算、2 张 Mermaid 图、2 个可运行代码实验、避坑专栏与 6 道自测题及答案。
3. `topics/nn_foundations/01-perceptron-mlp-and-activations.md`
   - 阶段 1 上：线性模型与 Softmax 数值稳定技巧、感知机与 XOR 线性不可分证明及 2 层手算构造解、MLP 与深度优势、激活函数全景演进（Sigmoid/Tanh/ReLU/LeakyReLU/GELU/SiLU/SwiGLU 对比表与 Dead ReLU 剖析）；含完整手算、2 张 Mermaid 图、PyTorch 双月牙对照实验、避坑专栏与自测题及答案。
4. `topics/nn_foundations/02-loss-backprop-and-computation-graph.md`
   - 阶段 1 下：回归/分类损失函数全景、计算图前向缓存与反向局部梯度（加法/乘法/Max 门直觉）、全连接/ReLU/Softmax+CE 矩阵级零跳步反向传播推导、中心差分梯度检验；含完整 2 层网络具体数值 Forward→Loss→Backward→SGD 更新验算、2 张 Mermaid 图、**纯 NumPy（零 PyTorch）从零手写 2 层 MLP + 梯度检验 + 螺旋数据训练完整代码**、避坑专栏与自测题及答案。
5. `topics/nn_foundations/03-training-dynamics-init-and-norm.md`
   - 阶段 2 上：梯度消失/爆炸连乘机理、全零对称性灾难、Xavier 与 Kaiming 初始化方差守恒推导、归一化家族全解剖（BN 训练/推理差异、LN、IN、GN、RMSNorm 对比表）；含 `shape=(2,2,2,2)` 张量 BN vs LN 完整手算对比、2 张 Mermaid 图、10 层 MLP 激活方差监控与 `eval()` 遗漏灾难实验代码、避坑专栏与自测题及答案。
6. `topics/nn_foundations/04-optimizers-lr-schedule-and-regularization.md`
   - 阶段 2 下：Mini-Batch SGD、Momentum/NAG、AdaGrad/RMSProp、Adam（含偏差修正推导）与 **AdamW 解耦权重衰减**深度剖析、学习率调度（Warmup/Cosine/OneCycle）、偏差-方差权衡与正则化武器库（L1/L2 几何直觉、Inverted Dropout、数据增强/Mixup/CutMix、Label Smoothing、Early Stopping）；含病态二次曲面 SGD vs Momentum vs Adam 前 2 步手算对比与 Dropout 期望验证、2 张 Mermaid 图、优化器与正则化消融实验代码、避坑专栏与自测题及答案。
7. `topics/nn_foundations/05-cnn-fundamentals-and-receptive-field.md`
   - 阶段 3 上：卷积局部连接/权值共享/平移等变性、多通道卷积运作机制、输出尺寸/感受野/有效感受野公式、池化与上采样（含转置卷积棋盘伪影与 PixelShuffle）、特殊卷积全家桶（1×1、空洞、分组、深度可分离提速比推导）、Params 与 FLOPs 精算；含 2 个完整手算样例（多通道卷积 + 4 层网络 RF/Params/MACs 精算）、2 张 Mermaid 图、PyTorch 深度可分离对比与自动统计脚本、避坑专栏与自测题及答案。
8. `topics/nn_foundations/06-classic-vision-backbones-and-unet.md`
   - 阶段 3 下：以“解决的核心瓶颈”为线索精讲 LeNet → AlexNet → VGG → Inception → **ResNet（退化问题、BasicBlock/Bottleneck、梯度高速公路 $+1$ 证明）** → DenseNet → MobileNetV1/V2（倒残差与 Linear Bottleneck）→ SE/CBAM 注意力插件、**U-Net 编码器-解码器与跳跃连接深度解剖**（衔接分割/去噪/超分/融合）；含 VGG vs Bottleneck 参数量手算对比、2 张 Mermaid 图、PyTorch 从零手写 `Mini-ResNet18` 与 `Mini-UNet` 完整代码、避坑专栏与自测题及答案。
9. `topics/nn_foundations/07-sequence-rnn-attention-and-transformer.md`
   - 阶段 4：RNN/BPTT 与 LSTM/GRU 门控精髓、Seq2Seq 信息瓶颈、**Scaled Dot-Product Attention（严格推导为何除以 $\sqrt{d_k}$）**、Padding/Causal Mask、Multi-Head Attention 精确张量变形轨迹、位置编码（正弦/可学习/RoPE 直觉）、Pre-LN vs Post-LN Transformer Block、Encoder/Decoder 三范式、**ViT 与 CNN 深度对比表**；含 3-Token $d_k=4$ 完整 Attention + Causal Mask 手算、3 张 Mermaid 图、PyTorch 从零手写 `MultiHeadSelfAttention` + `TransformerBlock` + `MiniViT` 完整代码、避坑专栏与自测题及答案。
10. `topics/nn_foundations/08-engineering-debugging-and-ablation.md`
    - 阶段 5：PyTorch 工程骨架（`DataLoader`/断点续训 Checkpoint/随机种子）、**Karpathy 科学调试 7 步法**（数据检查/理论初始 Loss/单 Batch 过拟合黄金法则/梯度范数监控）、GPU 显存四块构成与提速三板斧（AMP FP16/BF16、梯度累积、梯度裁剪）、规范消融实验设计；含 100M 参数模型 FP32+AdamW 显存占用手算、2 张 Mermaid 图、可直接复用的完整科研级 PyTorch 训练脚手架代码、避坑专栏与自测题及答案。
11. `topics/nn_foundations/09-cheatsheet-formulas-and-interview-qa.md`
    - 总复习速查手册：8 大模块核心公式一页纸汇总表、8 种常见 Loss/Acc 异常曲线故障诊断字典、**30 道高频深度问答**（每题含核心结论+原理解析+公式+追问延伸）、**5 道综合手算母题**（含零跳步满分答案与数值验算）。

---

## 三、每份文档的质量与技术硬性红线

1. **生动且严谨**：每个核心概念必须先有具象生动的生活/物理/几何类比，再给严格数学公式与张量形状标注（如 `(B, C, H, W)`、`(B, L, D)`），确保读起来有画面感、推起来有严谨度。
2. **数值 100% 验算**：所有手算数值样例（矩阵乘法、Softmax、反向传播、BN/LN、感受野、Params/FLOPs、Attention 权重、显存估算）必须逐项真实计算并复核，严禁算错数字。
3. **代码完整可运行**：所有 NumPy / PyTorch 代码块必须是完整、可直接复制运行的真实代码，带清晰的维度注释与打印校验，绝不用 `# ...` 省略核心逻辑。
4. **Astro / KaTeX / Mermaid 渲染兼容**：
   - 每篇仅 1 个 `#` 标题，正文合理使用 `##`、`###`、`####`；
   - 行内公式 `$...$`，独立公式 `$$...$$` 独占段落且前后空行；
   - Mermaid 仅用 `flowchart TD` / `flowchart LR` / `graph TD` / `sequenceDiagram`，**所有含括号 `()`、方括号 `[]`、冒号 `:` 或 `<br/>` 的节点标签必须用双引号包裹**（例如 `A["BatchNorm (沿 B,H,W 归一化)"]`）。
5. **专题注册与验收**：
   - 全部 11 份文件写入完成后，在 `plan/tracks.json` 的 `tracks` 数组中新增 `nn-foundations` 专题配置（`dir: "topics/nn_foundations"`，`name: "神经网络基础精讲"`，`shortName: "NN 基础"`，`status: "active"`，`pinned: true`，`color: "indigo"`，不改动原有其他专题）。
   - 自检全部 11 份文件：确认无任何 `TODO` / `略` / 占位符，确认 LaTeX 与 Mermaid 语法合法，运行 `node scripts/check_repo.mjs` 与 `npm --prefix site run build` 验证仓库与网站构建全部通过。
   - 全部完成后，向我输出最终交付报告：逐一列出 11 份文件路径、字数/行数统计、自检与构建结果。

现在请先阅读 `plan/2026-12-10-neural-networks-foundations-plan.md`，然后直接开始连续生成全部 11 份文件并完成集成验收！
```

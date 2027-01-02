# 双线科研与成长大纲（12 周深度知识图谱）：HSI-MSI 图像融合 + AI Agent

> **执行节奏**：前 2 周纯奠基 + 第 3 周起周内 `4+2+1` 分块（周一~周四 HSI-MSI，周五~周六 AI Agent，周日双线复盘与周报）  
> **内容标准**：遵循 [daily_learning_generator.md](./prompts/daily_learning_generator.md)（4 节精简结构，去晨间复习，每知识点配通俗直觉 + 详细推导 + 具体实例 + 博客交互沙盒与即时自测）  
> **起始日期**：2026-11-28 ｜ **分方向总览**：[HSI-MSI README](../hsi_msi_fusion/README.md) ｜ [AI Agent README](../ai_agent/README.md) ｜ **难点池**：[REVIEW_POOL.md](./REVIEW_POOL.md)

---

## 一、 每日高效学习闭环

| 环节 | 核心动作 | 产出物 |
| :--- | :--- | :--- |
| **1. 核心深度学习** | 精读论文/一手文档 → 推公式/做微型手算例 → 跑差异化验证代码 → 体验博客交互沙盒与自测 | `daily/YYYY-MM-DD-<topic-slug>.md` |
| **2. 费曼复盘沉淀** | 闭卷口述 3 大收获 + 1 个避坑点，将易混概念/公式登记到 [REVIEW_POOL.md](./REVIEW_POOL.md) | 回填笔记第 2、4 节 |
| **3. 卡片出图与同步** | 按 [codex_note_to_cards.md](./prompts/codex_note_to_cards.md) 渲染 5~6 张 3:4 卡片回写第 3 节，`git push` 自动部署博客 | `assets/cards/YYYY-MM/*.png` + 图文发布 |

---

## 二、 12 周详细知识大纲与实战路线图

### 阶段一：第 1~2 周（奠基期 —— 打通 HSI-MSI 物理底座与传统先验）✅ 已完成

#### Week 1：HSI-MSI 物理退化模型、评价体系、基准数据集与可视化
- [x] **Day 1（`2026-11-28`）｜成像特性与物理退化模型**
  - 光子能量预算权衡 $E \propto \Delta x\Delta y\cdot\Delta\lambda\cdot\Delta t$；相邻任务边界（HSI-MSI / Pansharpening / Single-HSI SR）
  - Mode-3 矩阵展开 $Z\in\mathbb{R}^{B\times HW}$ 与左乘 $R$ / 右乘 $\mathbf{B}S$ 物理含义；欠定观测比 $1/r^2 + b/B$ 与 MAP 逆问题统一框架
- [x] **Day 2（`2026-11-29`）｜PSF 空间退化、2D-FFT 等价性与真实 SRF 建模**
  - 4 种边界条件（`wrap/reflect/symmetric/constant`）、BCCB 循环矩阵与 2D-FFT 对角化、核中心对齐与采样相位偏移
  - 真实传感器 SRF 非负/归一化约束、波段覆盖盲区（$R$ 的零空间）与 PyTorch 互相关核翻转坑
- [x] **Day 3（`2026-11-30`）｜有参考五大评价指标精推与口径避坑**
  - `mPSNR` vs `gPSNR`（Jensen 不等式）、`MAX` 口径差、`mSSIM`、`SAM`（缩放不变性与弧度/角度 57.3× 换算）、`ERGAS`（暗波段除零爆炸）、`Q2n` 超复数原理
- [x] **Day 4（`2026-12-01`）｜Wald 降尺度协议、全分辨率 QNR 与预处理四铁律**
  - Wald's Protocol 一致性/合成性原则与尺度域偏移；无参考 `QNR`（$D_\lambda, D_s$）与上采样虚高陷阱；全局缩放、坏波段与 $R$ 同步清洗
- [x] **Day 5（`2026-12-02`）｜五大基准数据集与防空间泄漏切块规范**
  - `CAVE`、`Harvard`、`PaviaU/C`、`Chikusei`（HDF5 转置）、`Houston` 传感器特性；单景大图先划界再切块防数据泄漏
- [x] **Day 6（`2026-12-03`）｜科研级可视化工具箱 `hsi_vis.py`**
  - 跨方法共享 GT `2%–98%` 拉伸伪彩色、局部放大框、`shared_vmax` 误差残差热力图（`inferno/viridis`）、单像素光谱曲线图
- [x] **Day 7（`2026-12-04`）｜Week 1 总复盘与 3:4 卡片自动渲染流水线**
  - 跑通 `render_cards.py` 本地 Markdown → Spec JSON → HTML/KaTeX → Playwright 截图与三轮视觉质检

#### Week 2：传统经典优化方法与数学先验演进
- [x] **Day 8（`2026-12-05`）｜线性混合模型与耦合非负矩阵分解（CNMF）**
  - 端元 $E$ × 丰度 $A$ 非负低秩先验、VCA 初始化、耦合交替乘法更新（MU）推导、非凸性与 $D>b$ 欠定瓶颈
- [x] **Day 9（`2026-12-06`）｜子空间投影与向量总变分凸优化（HySure）**
  - SVD 光谱子空间降维与白噪声衰减 $\Delta\text{PSNR}\approx 10\log_{10}(B/p)$、$\ell_{2,1}$ 跨通道联合 VTV 保边先验、固定基全局凸性与阶梯效应
- [x] **Day 10（`2026-12-07`）｜变量分裂交替优化核心引擎：ADMM vs HQS**
  - 增广拉格朗日与缩放对偶变量 $D_k$ 推导、HySure-ADMM 变量分裂解耦 $\mathbf{B}$ 与 $S$、2D-FFT 闭式解 + 向量软阈值；HQS 永久偏差 vs ADMM 精确收敛
- [x] **Day 11（`2026-12-08`）｜三阶张量代数与耦合稀疏张量分解（CSTF）**
  - 模-$n$ 展开与模乘、Tucker 分解 vs CP 分解、可分离空间退化 $\mathcal{Y}=\mathcal{Z}\times_1 P_1\times_2 P_2$、$\ell_1$ 稀疏核与 PAO 求解、斜向纹理失效边界
- [x] **Day 12（`2026-12-09`）｜非局部自相似性与低张量多秩（LTMR）**
  - HR-MSI 引导非局部相似块聚簇、沿 Mode-3 1D-FFT 解耦的 t-SVD 与加权张量核范数（W-TNN）、精度天花板与推理速度死锁
- [x] **Day 13（`2026-12-10`）｜传统方法全景横评与四大共性天花板**
  - 统一 MAP 视角横评 CNMF/HySure/CSTF/LTMR；表达鸿沟、精度-耗时死锁、退化失配崩塌、手工调参链条 → 引出 PnP 与深度展开
- [x] **Day 14（`2026-12-11`）｜阶段一（前两周）总复习与避坑十铁律**
  - 8 大必背公式速查、10 条工程避坑铁律、仓库盘点与阶段二双线切换准备

---

### 阶段二：第 3~6 周（核心突破期 —— `4+2+1` 双线节奏全面推进）

#### Week 3：CNN / 模型驱动深度展开 + AI Agent 底层底座
- **周一 ~ 周四（HSI-MSI：从黑盒 CNN 到模型驱动深度展开）**
  - [x] **Day 15（`2026-12-12`）｜纯数据驱动 CNN 双流基石：`ResTFNet` 与 `SSR-Net`**
    - 双流独立编码 vs 早期拼接、L1 vs L2 边缘锐度证明、CMMI + SpatR + SpecR 分阶段架构与空间/光谱一阶梯度物理损失
  - [x] **Day 16（`2026-12-13`）｜深度展开开山作：`MHF-Net`（低秩耦合 + PGD 逐层展开）**
    - $Z = CX + AM$ 线性-残差低秩分解、PGD 展开物理梯度步与神经近端步、PyTorch 算子映射与伴随算子内积强断言 $\langle\mathcal{A}(u),v\rangle=\langle u,\mathcal{A}^\top(v)\rangle$
  - [x] **Day 17（`2026-12-14`）｜深度展开进阶：HQS 闭式数据步与 `MoG-DCN` 架构拆解**
    - HQS 光谱 $B\times B$ 闭式求逆（零空间零污染）与 2D-FFT 空间闭式对照、MoG-DCN 模型引导投影 + 多尺度 U-Net + SE 通道注意力、跨阶段隐藏记忆流 $H^{(k)}$ 消融
  - [x] **Day 18（`2026-12-15`）｜实战压轴：多场景完整训练与评测流水线（SSR-Net vs Deep Unfolding）**
    - 在 `hsi_msi_fusion/code/` 搭建多场景训练集 + 独立测试集（PyTorch `Dataset / DataLoader`、学习率调度、混合精度 AMP、Checkpoint 保存）
    - 产出第一组完整跨场景指标表（`PSNR / SSIM / SAM / ERGAS`）与 `hsi_vis.py` 伪彩色 + 残差热力图 + 光谱曲线对比图
    - *自媒体选题*：《手把手复现并对比第一个 HSI-MSI 融合模型：SSR-Net vs 深度展开实测》
- **周五 ~ 周六（AI Agent：底层协议与原生工具循环）**
  - [x] **Day 19（`2026-12-16`）｜LLM 无状态 API 机制、System Prompt 分层与 Structured Output**
    - 吃透 Messages 上下文数组、Temperature/Top-P/Stop/Logprobs 参数边界、JSON Schema / Pydantic 严格结构化输出与解析失败自动修复机制
    - 实战：用 Pydantic 定义标准论文元数据抽取 Schema，对比自由文本 vs Structured Output 解析稳定性
  - [x] **Day 20（`2026-12-17`）｜纯 Python 手写最小 Tool-Calling 循环（拒绝黑盒框架）**
    - 掌握 Function Schema 描述规范、Tool Call ID 匹配、多工具并行调用、最大轮次限制（`max_turns`）与异常结果回填模型自愈
    - 实战：≤60 行纯 Python 手写 Tool-Calling 循环，挂载「读取本地 `daily/` 笔记 + 计算 PSNR/SAM 指标」两个真实工具
    - *自媒体选题*：《不用任何框架，60 行 Python 彻底搞懂 AI Agent 的 Tool Calling 底层循环》
- [x] **周日（Day 21，`2026-12-18`）**：Week 3 双线复盘 + 更新难点池 + 成长周报

---

#### Week 4：Transformer 空间-光谱交互与频域双域融合 + Agent 核心认知范式
- **周一 ~ 周四（HSI-MSI：长程依赖建模与频域增强）**
  - [x] **Day 22（`2026-12-19`）｜高光谱 Transformer 核心机制：空间自注意力 vs 光谱自注意力复杂度算账**
    - 拆解 `Fusformer` 与 `MST++`（光谱多头自注意力 S-MSA）：对比空间注意力 $O((HW)^2 C)$ 显存爆炸 vs 光谱注意力 $O(B^2 HW)$ 线性空间复杂度
    - 推导 Q/K/V 维度投影、位置编码（相对位置偏置 / 深度卷积隐式位置编码）与 Patch Embedding 边界伪影
  - [x] **Day 23（`2026-12-20`）｜跨模态交叉注意力融合：`HSR-Net` 与 `Interactformer`**
    - 拆解 HR-MSI 作为 Query 引导 LR-HSI Key/Value 提取高频空间-光谱对应关系的交叉注意力（Cross-Attention）机制
    - 对比 Window Attention（Swin 风格局部窗口 + 移位交互）与 CNN-Transformer 混合分支在局部边缘与全局长程纹理上的互补性
  - [x] **Day 24（`2026-12-21`）｜频域与小波双域视角（FFT / DWT Dual-Domain Fusion）**
    - 从 Day 2 2D-FFT 延展到深度频域网络：振幅谱（空间纹理强度）与相位谱（结构位置）分离交互；2D 离散小波变换（LL/LH/HL/HH）高低频解耦注入
    - 结合深度展开：将 Transformer / 频域块嵌入 HQS 近端去噪器（如 `U2Net` / `DFormer` 思路）
  - [x] **Day 25（`2026-12-22`）｜架构横评与显存/FLOPs 实测：CNN vs Deep Unfolding vs Transformer**
    - 用 PyTorch 实测不同分辨率（$64^2 \to 256^2$）与波段数（$31 \to 128$）下三类骨架的峰值显存、推理延迟与跨退化核泛化力
    - *自媒体选题*：《Transformer 进军高光谱融合：空间注意力 vs 光谱注意力显存相差 100 倍？》
- **周五 ~ 周六（AI Agent：三大认知范式与代码动作）**
  - [x] **Day 26（`2026-12-23`）｜ReAct vs Plan-and-Execute vs CodeAct 认知范式深度对比**
    - 拆解 ReAct 的 `Thought → Action → Observation` 轨迹、Plan-and-Execute 的静态/动态重规划树、以及 **CodeAct**（让模型直接写并执行 Python 代码替代零散 Tool）的适用边界与沙箱风险
  - [x] **Day 27（`2026-12-24`）｜Reflection（反思重试）与 Evaluator-Optimizer 闭环实战**
    - 设计「规则硬校验（字数/JSON/LaTeX 语法）+ LLM 软评审（逻辑/深度打分）」双层反思循环与终止条件（防无限重写）
    - 实战：给本仓库的笔记/卡片生成流程加上 Reflection 自检节点，实测一次初稿到精修稿的质量跃升
    - *自媒体选题*：《给 AI 加一个“反思循环”：Reflection 范式如何把笔记和代码质量拉满》
- [x] **周日（Day 28，`2026-12-25`）**：Week 4 双线复盘 + 成长周报

---

#### Week 5：开源复现深化与消融实验方法论 + 上下文工程与 RAG 科研记忆库
- **周一 ~ 周四（HSI-MSI：顶会级实验工程与消融方法论）**
  - [x] **Day 29（`2026-12-26`）｜跑通第 2 个代表性开源仓库（Unfolding 或 Transformer SOTA）**
    - 梳理顶会开源仓库标准结构（配置管理、数据预处理脚本、训练/测试入口、权重对齐），复现基准数据集（CAVE / PaviaU）完整指标并核对论文口径
  - [x] **Day 30（`2026-12-27`）｜高光谱融合损失函数设计全解与梯度平衡**
    - 系统对比 `L1 / L2 / Charbonnier` 像素损失、`SAM` 余弦光谱损失（防 `acos` 梯度爆炸的 `1 - cos` 替代）、空间/光谱梯度损失、频域 FFT 损失与退化一致性损失
  - [x] **Day 31（`2026-12-28`）｜训练工程与可复现消融实验设计（Controlled Ablation）**
    - 掌握随机种子固定、Cosine Annealing + Warmup、EMA 权重平滑、切块重叠推理（Overlap-Add 消除拼接缝）与控制变量消融表规范
  - [x] **Day 32（`2026-12-29`）｜动手改进 1 个核心模块并完成完整消融记录**
    - 在已跑通的基线中替换注意力/近端先验或加入光谱梯度+SAM 联合损失，记录 `hsi_msi_fusion/experiments/` 消融表与残差热力图对比
    - *自媒体选题*：《科研消融实验实录：改了一个损失函数，SAM、ERGAS 和残差热力图怎么变？》
- **周五 ~ 周六（AI Agent：上下文工程与科研 RAG 记忆系统）**
  - [x] **Day 33（`2026-12-30`）｜Context Engineering（上下文工程）与记忆分层架构**
    - 吃透上下文腐烂（Context Rot）现象、滚动摘要压缩、工具大返回截断与引用存盘、**Prompt Caching** 命中条件与成本测算；区分短期工作记忆、语义记忆与情景记忆
  - [x] **Day 34（`2026-12-31`）｜科研级 RAG 全链路与本地 HSI-MSI 论文记忆库实战**
    - 掌握 Markdown 按标题语义分块（Chunking）、混合检索（BM25 关键词 + 向量 Embedding + RRF 融合）、Rerank 重排与**强制出处溯源（Citation）**
    - 实战：将仓库内 `daily/` 与 `hsi_msi_fusion/papers/` 构建为本地可检索知识库，支持自然语言问答并精准返回文件路径与章节
    - *自媒体选题*：《读了 30 篇论文总忘细节？用混合检索 RAG 搭一个带溯源的高光谱科研记忆库》
- [x] **周日（Day 35，`2027-01-01`）**：Week 5 双线复盘 + 成长周报

---

#### Week 6：2024~2026 前沿新架构（Diffusion / Mamba / INR）+ MCP 协议与 Skills 生态
- **周一 ~ 周四（HSI-MSI：前沿架构底层拆解）**
  - [x] **Day 36（`2027-01-02`）｜扩散模型（Diffusion）用于 HSI-MSI 融合：条件引导与逆问题求解**
    - 拆解 DDPM/DDIM 采样与逆问题免训练/条件引导范式（**DPS / DDNM / 空间-光谱子空间扩散**，如 `DDIF` / `PLRDiff` 等思路）：如何在每步去噪中嵌入物理退化一致性投影，兼顾高频纹理生成与光谱不幻觉
  - [ ] **Day 37｜状态空间模型（Mamba）用于 HSI-MSI 融合：线性复杂度全局建模**
    - 推导连续状态空间离散化（ZOH）与 **S6 选择性扫描**机制；拆解高光谱 3D 立方体的多方向扫描策略（2D 空间四向扫描 SS2D + 光谱双向扫描），对比 Mamba $O(L)$ 与 Transformer $O(L^2)$ 显存曲线
  - [ ] **Day 38｜隐式神经表示（INR）与任意尺度融合（Arbitrary-Scale Fusion）**
    - 掌握连续坐标映射 $f_\theta(x, y, \lambda)$、傅里叶特征编码（Fourier Features）与局部隐式图像函数（LIIF）思想，看 INR 如何一次性适配 $r=2/4/8/16$ 非整数倍率融合
  - [ ] **Day 39｜十年技术演进全景图谱与架构选型矩阵**
    - 绘制《传统优化 → CNN → Deep Unfolding → Transformer → Diffusion / Mamba / INR》完整演进图谱（先验来源、复杂度、推理速度、泛化边界）
    - *自媒体选题（潜在爆款）*：《一图梳理高光谱图像融合十年演进路线：从 CNMF 到 Mamba 与扩散模型》
- **周五 ~ 周六（AI Agent：MCP 协议与 Skills 模块化生态）**
  - [ ] **Day 40｜MCP（Model Context Protocol）协议架构深度拆解**
    - 吃透 `Host ↔ Client ↔ Server` 三层拓扑、三大核心原语（`Tools / Resources / Prompts`）、`stdio` 本地传输 vs `Streamable HTTP` 远程传输、以及 JSON-RPC 2.0 生命周期握手
  - [ ] **Day 41｜Skills 渐进式披露机制 + 封装本仓库科研/出图工具为标准 MCP Server**
    - 对比 MCP（统一工具接入层）与 Skills（按需加载的领域 SOP 与工作流知识包）的互补分工
    - 实战：将「arXiv HSI-MSI 论文抓取」或「3:4 卡片渲染质检脚本」封装为最小 MCP Tool 供 Agent 直接调用
    - *自媒体选题*：《MCP 与 Skills 到底什么关系？手把手把本地科研脚本接进 AI Agent》
- **周日（Day 42 · 阶段二大复盘）**：完成前半程（Week 1~6）双线系统总结与月度干货合集

---

### 阶段三：第 7~12 周（科研创新切入 + Agent 编排评测与双线合体期）

#### Week 7~8：真实场景痛点一（盲融合与无监督/零样本）+ Workflow 与 Multi-Agent 编排
- **HSI-MSI（Week 7~8 周一~周四）**
  - [ ] **盲融合（Blind HSI-MSI Fusion）**：未知 PSF 与 SRF 下的联合估计建模、退化核物理正则（非负/归一化/平滑/带状支撑）、交替估计与可微盲展开网络（如 `BusIF / UAL / ZSL-Blind` 思路）
  - [ ] **无监督 / 自监督 / 零样本融合（Unsupervised & Zero-Shot）**：无 HR-HSI 真值场景下的 **DIP（Deep Image Prior）测试时优化**、双路退化一致性自监督损失 $\|Y - \hat{Z}\mathbf{B}S\| + \lambda\|X - R\hat{Z}\|$、以及防止过拟合观测噪声的早停/正则技巧
  - [ ] **真实星载无参考数据迁移实测**：在真实星载场景（如 `WorldView-2/3`、`GF-5`、`PRISMA`、`EnMAP` 口径）下分析尺度域偏移，综合 `QNR`、$D_\lambda$、$D_s$ 与全分辨率局部视觉放大图评测
- **AI Agent（Week 7~8 周五~周六）**
  - [ ] **Workflow vs Multi-Agent 选型边界与 LangGraph 核心机制**：`StateGraph`、状态归约器（Reducer）、条件边（Conditional Edges）、子图（Subgraph）、**Checkpointing 断点续传**与 **Human-in-the-Loop（人工审批中断）**
  - [ ] **Multi-Agent 四大协作模式实战**：路由分发（Routing）、并行扇出（Parallel Fan-out）、主从编排（Orchestrator-Worker）、评审对抗（Evaluator-Optimizer）；落地「选题策划 + 内容精修 + 卡片排版质检」多角色流水线
- **周日**：双线复盘 + 成长周报

#### Week 9~10：真实场景痛点二（未配准融合与轻量化）+ Agent 评测、成本路由与安全护栏
- **HSI-MSI（Week 9~10 周一~周四）**
  - [ ] **空间未配准融合（Unregistered HSI-MSI Fusion）**：亚像素偏移与局部几何形变建模；显式配准（光流估计 / STN 空间变换网络）vs 隐式特征对齐（可变形卷积 DCN / 跨模态非局部注意力）对比
  - [ ] **跨传感器泛化与轻量化部署**：可变波段数适配（动态卷积 / 光谱位置编码 / 子空间解耦）、模型轻量化（深度可分离卷积、知识蒸馏、通道剪枝）与 `Params / FLOPs / Latency / PSNR` 帕累托前沿分析
  - [ ] **锁定个人课题创新切入点**：综合盲融合、零样本、未配准或 Mamba/Diffusion 轻量化痛点，写出 1 页纸《课题动机与方法假设提案（Problem Statement + Core Hypothesis）》
- **AI Agent（Week 9~10 周五~周六）**
  - [ ] **Tracing 链路追踪与 Eval 自动化评测体系**：构建 Golden Dataset 测试集，区分端到端结果评测与**轨迹评测（Trajectory Eval：工具选对率、参数合规率、步数效率）**，设计防偏差的 `LLM-as-a-Judge` 评分 Rubric
  - [ ] **模型路由（Model Routing）与安全护栏（Security Guardrails）**：轻量模型做分类/清洗 + 旗舰模型做推理规划的成本路由策略；防范 **Indirect Prompt Injection（间接提示词注入）**、命令/文件沙箱隔离、最小权限与死循环熔断
- **周日**：双线复盘 + 成长周报

#### Week 11~12：课题原型验证与顶会论文产出 + 双线合体自动化系统
- **HSI-MSI（Week 11~12 周一~周四）**
  - [ ] **搭建个人创新方法原型并跑通基准实验**：完成核心模块实现、与 3~5 个主流 SOTA 方法（传统 / CNN / Unfolding / Transformer）的公平同口径对比实验
  - [ ] **顶会论文级实验图表与写作资产沉淀**：完成主实验指标表、关键模块消融表、超参敏感度曲线、模型复杂度-精度帕累托图、以及 `hsi_vis.py` 高分辨率伪彩色/残差热力图/光谱曲线组合图
- **AI Agent（Week 11~12 周五~周六）**
  - [ ] **双线合体收官大项目：《HSI-MSI 科研助手 + 自媒体日更 Agent》**：
    1. 自动抓取 arXiv 最新 HSI-MSI / Hyperspectral Super-Resolution 论文并按相关性与创新点打分过滤
    2. 结构化抽取退化假设、网络模块、指标对比写入本地 RAG 科研记忆库并生成交互式笔记草稿
    3. 一键触发 Reflection 质检 → 渲染 3:4 高清知识卡片 → 输出发布配套文案
    - *自媒体选题（系列收官爆款）*：《我用 AI Agent 给自己搭了一套高光谱科研追踪 + 交互博客 + 小红书日更系统》
- **周日（Day 84）**：12 周全局总复盘与下一阶段（论文投稿 / 工程开源）规划

---

## 三、 分层精选论文与一手资料种子清单

### A. HSI-MSI 图像融合（按技术代际）
- **必读系统综述**：
  - Yokoya et al. (*IEEE GRSM* 2017) *Hyperspectral and Multispectral Data Fusion: A Comparative Review*
  - Dian et al. (*Information Fusion* 2021) *Recent Advances and New Guidelines on Hyperspectral and Multispectral Image Fusion*
- **传统优化先验**：`CNMF` (Yokoya, *TGRS* 2012) ｜ `HySure` (Simões, *TGRS* 2015) ｜ `CSTF` (Li, *TGRS* 2018) ｜ `LTMR` (Dian, *TNNLS* 2019)
- **CNN 与深度展开**：`ResTFNet` (Liu, *Inf. Fusion* 2020) ｜ `SSR-Net` (Zhang, *TGRS* 2021) ｜ `MHF-Net` (Xie, *CVPR* 2019 / *TPAMI* 2020) ｜ `MoG-DCN` (Dong, *TNNLS* 2021) ｜ `USRNet` (Zhang, *CVPR* 2020)
- **Transformer / 频域 / Diffusion / Mamba / INR**：`Fusformer` (Hu, *TGRS* 2022) ｜ `MST++` (Cai, *CVPRW* 2022) ｜ `HSR-Net` / `Interactformer` ｜ `DDIF / PLRDiff`（扩散融合代表）｜ `HSIMamba / FusMamba`（状态空间融合代表）｜ `LIIF / Arbitrary-Scale HSI-MSI`
- **真实痛点前沿（盲 / 无监督 / 未配准）**：`UAL / BusIF`（盲融合）｜ `ZSL / DIP-HSI`（零样本/自监督）｜ `Non-rigid / Unregistered HSI-MSI Fusion` 代表工作
- **前沿追踪期刊/会议**：`CVPR`、`ICCV`、`ECCV`、`AAAI`、`IEEE TPAMI`、`IEEE TGRS`、`IEEE TIP`、`Information Fusion`

### B. AI Agent 工程与底层协议
- **权威工程指南**：Anthropic *Building Effective Agents* & *Effective Context Engineering for AI Agents* ｜ OpenAI *A Practical Guide to Building Agents*
- **经典范式论文**：`ReAct` (Yao et al., *ICLR* 2023) ｜ `Reflexion` (Shinn et al., *NeurIPS* 2023) ｜ `Toolformer` (Schick et al., *NeurIPS* 2023) ｜ `CodeAct` (Wang et al., *ICML* 2024)
- **协议与框架一手文档**：Model Context Protocol (MCP) 官方规范 ｜ LangGraph / LangSmith 官方文档 ｜ OpenAI / Claude Agent SDK 文档 ｜ Pydantic Structured Outputs 指南

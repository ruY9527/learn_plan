# 双线科研与成长计划：HSI-MSI 图像融合 + AI Agent

> **执行节奏**：前 2 周纯奠基 + 第 3 周起周内 `4+2+1` 分块（周一~周四 HSI-MSI，周五~周六 Agent，周日双线复习与周报）  
> **输出闭环**：每日学习原始笔记 → 晚间费曼提炼 → AI 一键渲染 3:4 图文卡片 → 同步发布小红书 / 抖音图文  
> **起始日期**：2026-11-28（可按实际启动日期微调）  
> **分方向详细规划**：[HSI-MSI 图像融合 README](../hsi_msi_fusion/README.md) ｜ [AI Agent README](../ai_agent/README.md)

---

## 一、 每日固定闭环（学习 + 复习 + 出图）

| 时段 | 建议耗时 | 核心动作 | 产出物 |
| :--- | :--- | :--- | :--- |
| **1. 开始前复习** | 15~20 min | 翻看昨天生成的图文卡片；抽查 3 天前 / 7 天前标星公式或架构 | 更新 [REVIEW_POOL.md](./REVIEW_POOL.md) |
| **2. 核心深度学习** | 主时段（75%+） | 精读论文/文档 + 推公式/跑代码/做实验可视化 | `daily/YYYY-MM-DD-<topic-slug>.md`（如 `2026-11-28-hsi-msi-degradation.md`） |
| **3. 费曼复盘 + 出图** | 20~25 min | 提炼 3 个收获 + 1 个踩坑点；调用 AI 渲染 4~6 张 3:4 卡片；人工快检后发布 | `assets/cards/YYYY-MM/*.png` + 小红书/抖音发布 |

---

## 二、 12 周详细学习路线图（可勾选追踪）

### 阶段一：第 1~2 周（奠基期 —— 打通 HSI-MSI 基准线 + 跑通出图流水线）

#### Week 1：HSI-MSI 物理退化模型、评价指标与基准数据集
- [x] **Day 1-2｜成像特性与物理退化模型**
  - 掌握高光谱（低空间分辨率、高光谱分辨率）与多光谱（高空间分辨率、低光谱分辨率）互补原理
  - 推导观测退化模型：$Y = Z B S$（空间模糊 PSF + 下采样）、$X = R Z$（光谱响应函数 SRF）
  - *自媒体选题*：《一张图看懂 HSI-MSI 图像融合到底在融什么》
- [x] **Day 3-4｜评价指标、Wald 协议与预处理避坑**
  - 手推并用 Python/NumPy 实现有参考指标：`PSNR`、`SSIM`、`SAM`、`ERGAS`、`Q2n / UIQI`
  - 掌握 **Wald's Protocol（降尺度验证协议）** 与无参考全分辨率指标（`QNR`、$D_\lambda$、$D_s$），明确数据归一化口径与波段清洗避坑点
  - *自媒体选题*：《高光谱图像融合评价指标与 Wald 协议避坑指南（附公式与代码）》
- [x] **Day 5-6｜基准数据集与可视化工具脚本**
  - 熟悉主流数据集格式与波段范围：CAVE、Harvard、PaviaU / PaviaC、Chikusei、Houston
  - 编写统一脚本：数据读取、RGB 伪彩色合成、单像素光谱曲线对比图、误差残差热力图（Residual Map）
  - *自媒体选题*：《论文里的高光谱误差热力图（Residual Map）怎么画才好看？》
- [x] **Day 7｜周复习 + 搭建“笔记→3:4 卡片”出图流水线**
  - 闭卷复述退化模型与 5 大指标含义
  - 跑通本地 Markdown → HTML/CSS → Playwright 3:4 截图脚本
  - *自媒体选题*：《科研党自制：每天 10 分钟，用 AI 自动生成小红书学习卡片》

#### Week 2：传统经典方法与数学先验（理解模型驱动的根基）
- [x] **Day 1-3｜矩阵分解与稀疏表示代表方法**
  - 精读 **CNMF**、**HySure** 核心建模思路
  - 理解光谱端元（Endmember）、丰度（Abundance）非负/低秩先验，以及 ADMM / HQS 交替优化框架
- [x] **Day 4-5｜张量分解代表方法**
  - 精读 **CSTF**、**LTMR** 核心思想
  - 理解将高光谱立方体视作三阶张量的 Tucker / CP 低秩先验
- [x] **Day 6｜传统方法横评总结**
  - 输出《传统 HSI-MSI 融合方法对比表》（假设条件、优化算法、优点、瓶颈）
  - *自媒体选题*：《为什么传统高光谱融合需要结合深度学习？一表讲透先验与瓶颈》
- [x] **Day 7｜前两周总复习与周报**
  - 梳理前两周所有公式与代码坑点，更新 `REVIEW_POOL.md`

---

### 阶段二：第 3~6 周（核心突破期 —— 正式启动 `4+2+1` 周内节奏）

#### Week 3：CNN / 模型驱动深度展开 + Agent 底层底座
- **周一 ~ 周四（HSI-MSI）**
  - [ ] 精读代表作：**SSR-Net**、**ResTFNet**、**MHF-Net**（重点看模型驱动深度展开 Deep Unfolding 如何把迭代优化映射为网络层）
  - [ ] 跑通第 1 个开源仓库的完整训练与测试流程，产出第一组自己跑出来的融合结果对比图与指标表
  - *自媒体选题*：《手把手复现第一个 HSI-MSI 融合模型：踩坑记录与可视化对比》
- **周五 ~ 周六（Agent）**
  - [ ] 掌握 LLM API 调用、Structured Output（结构化输出）、Function Calling / Tool Use
  - [ ] 不依赖重型框架，用纯 Python 手写一个最小的 Tool-Calling 循环（如给模型挂载“读取本地笔记 + 计算指标”工具）
  - *自媒体选题*：《不用任何框架，50 行 Python 搞懂 AI Agent 的 Tool Calling 底层原理》
- **周日**：双线复习 + 发布《第 3 周成长周报》

#### Week 4：Transformer 空间-光谱交互 + Agent 核心认知范式
- **周一 ~ 周四（HSI-MSI）**
  - [ ] 精读代表作：**Fusformer**、**HSR-Net**、**Interactformer**（或同类空间-光谱交叉注意力代表作）
  - [ ] 对比总结：CNN 局部感受野 vs Transformer 长程光谱/空间依赖建模的优缺点与显存代价
  - *自媒体选题*：《Transformer 引入高光谱融合：空间注意力与光谱注意力到底怎么交互？》
- **周五 ~ 周六（Agent）**
  - [ ] 吃透三大核心范式：**ReAct**、**Plan-and-Execute**、**Reflection（反思重试）**
  - [ ] 实战：升级你的图文生成器，加入 Reflection 环节（自动检查每页字数是否超限、LaTeX 公式语法是否报错，自动重写）
  - *自媒体选题*：《给 AI 加一个“反思循环”：Reflection 范式让自动生成的笔记质量翻倍》
- **周日**：双线复习 + 周报

#### Week 5：代码深化与消融实验 + 上下文工程与记忆系统
- **周一 ~ 周四（HSI-MSI）**
  - [ ] 跑通第 2 个代表性开源仓库（Unfolding 或 Transformer 架构）
  - [ ] 动手修改 1 个模块（如替换注意力机制或增加光谱梯度/SAM 损失函数），完成一次小型消融实验并记录指标变化
  - *自媒体选题*：《科研消融实验实录：改了一个损失函数，SAM 和 ERGAS 怎么变？》
- **周五 ~ 周六（Agent）**
  - [ ] 学习 **Context Engineering（上下文工程）**、短期上下文压缩与长期记忆 / RAG 检索
  - [ ] 实战：把你前 5 周积累的 HSI-MSI 论文笔记做成可检索的本地知识库，支持自然语言问答溯源
  - *自媒体选题*：《读了 30 篇论文总忘细节？用 RAG 搭一个自己的高光谱科研记忆库》
- **周日**：双线复习 + 周报

#### Week 6：前沿架构（Diffusion / Mamba）+ MCP 与现代工具协议
- **周一 ~ 周四（HSI-MSI）**
  - [ ] 精读 2024~2026 顶会/顶刊（CVPR / ICCV / TGRS / TIP / Information Fusion）中 **Diffusion（扩散模型）** 与 **Mamba（状态空间模型）** 用于 HSI-MSI 融合的代表论文 2~3 篇
  - [ ] 总结新架构解决的核心痛点（如生成细节恢复 vs 线性复杂度全局建模）
- **周五 ~ 周六（Agent）**
  - [ ] 学习 **MCP（Model Context Protocol）** 与 Skills 机制
  - [ ] 实战：将你的“arXiv 论文抓取”或“小红书卡片渲染脚本”封装为标准工具，供 Agent 直接调用
- **周日（阶段大复盘）**
  - [ ] 绘制完整的《HSI-MSI 图像融合技术演进图谱（传统 → CNN → Unfolding → Transformer → Diffusion / Mamba）》
  - *自媒体选题（潜在爆款合集）*：《一图梳理高光谱图像融合十年演进路线》

---

### 阶段三：第 7~12 周（科研创新切入 + Agent 实战合体期）

#### Week 7~8：盲融合与无监督/零样本 + Workflow 与 Multi-Agent 编排
- **周一 ~ 周四（HSI-MSI）**
  - [ ] 调研 **盲融合（Blind Fusion，未知 PSF/SRF 估计）** 代表工作
  - [ ] 调研 **无监督 / 自监督 / 零样本融合（Zero-Shot）**，分析真实遥感数据缺乏 GT（Ground Truth）的解决思路
- **周五 ~ 周六（Agent）**
  - [ ] 学习 Workflow（确定性工作流）与 Multi-Agent（多智能体协作）的选型边界（LangGraph / Agent SDK）
  - [ ] 实战：拆解“选题策划 Agent + 卡片排版 Agent + 质检审核 Agent”三角色流水线
- **周日**：双线复习 + 周报

#### Week 9~10：未配准融合与轻量化 + Agent 评测与稳定性（Eval）
- **周一 ~ 周四（HSI-MSI）**
  - [ ] 调研 **空间未配准融合（Unregistered HSI-MSI Fusion）** 与跨传感器泛化问题
  - [ ] 调研模型轻量化、推理加速与参数量/FLOPs 权衡，初步锁定自己的研究创新切入点
- **周五 ~ 周六（Agent）**
  - [ ] 学习 Agent 的 **Tracing（链路追踪）**、**Eval（自动化评测）**、**模型路由（成本优化）**、**Checkpointing（断点续传）** 与 **安全护栏（防 Prompt Injection / 沙箱隔离）**
  - [ ] 为你的科研/出图 Agent 编写一套基础质量评测用例与异常重试机制
- **周日**：双线复习 + 周报

#### Week 11~12：课题原型验证 + 双线合体大项目
- **周一 ~ 周四（HSI-MSI）**
  - [ ] 搭建自己的创新方法原型代码，完成基准对比（vs SOTA）与核心消融实验
  - [ ] 沉淀论文 Method 核心公式图、消融表格与高质量可视化对比图
- **周五 ~ 周六（Agent 合体项目）**
  - [ ] 完整串联 **“HSI-MSI 科研助手 + 自媒体日更 Agent”**：
    1. 自动抓取 arXiv 最新 HSI-MSI 论文并按相关性打分
    2. 自动提取退化假设、网络结构与指标对比，写入本地笔记库
    3. 一键将当日学习笔记转化为小红书/抖音 3:4 高清图文卡片 + 文案
  - *自媒体选题（系列收官爆款）*：《我用 AI Agent 给自己搭了一套高光谱科研+自媒体日更系统》
- **周日**：12 周总复盘与下一阶段（论文投稿 / 工程开源）规划

---

## 三、 经典论文与资源种子清单（持续补充）

### HSI-MSI 图像融合
- **综述类**：Yokoya et al. (IEEE GRSM) *Hyperspectral and Multispectral Data Fusion*；Dian et al. (Information Fusion) *Recent Advances and New Guidelines on Hyperspectral and Multispectral Image Fusion*
- **传统方法**：CNMF、HySure、CSTF、LTMR
- **深度学习 / 展开 / Transformer**：SSR-Net、ResTFNet、MHF-Net、Fusformer、HSR-Net、Interactformer
- **前沿追踪期刊/会议**：IEEE TGRS、IEEE TIP、Information Fusion、CVPR、ICCV、ECCV、AAAI

### AI Agent
- **核心范式**：ReAct、Reflexion、Toolformer、Anthropic *Building Effective Agents*
- **协议与工程**：Model Context Protocol (MCP) 官方文档、LangGraph / Agent SDK 官方示例、Context Engineering & Evals 最佳实践

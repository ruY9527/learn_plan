# AI Agent（智能体）研究与探索计划

> **方向定位**：第二研究方向（工程落地 + 科研提效 + 自媒体破圈双引擎）  
> **执行节奏**：第 3 周起每周 **周五 ~ 周六** 推进，**周日** 集中复习（前 2 周可顺手用 AI 跑通本地出图脚本作为热身）  
> **总计划入口**：[PLAN.md](../plan/PLAN.md) ｜ **难点复习池**：[REVIEW_POOL.md](../plan/REVIEW_POOL.md)

---

## 一、 核心定位与学习原则

学习 AI Agent 最容易陷入“只追新框架名字、不动手写底层循环”的陷阱。本方向坚持 **“底层原理 + 工程协议 + 强场景落地”** 三条主线：
1. **先手写，再用框架**：先用纯 Python 理解 Tool Calling、循环控制与上下文管理，再对比学习主流编排框架。
2. **与主业和自媒体强绑定**：所有实战项目都直接服务于你的 **HSI-MSI 科研** 和 **每日图文同步工作流**，避免做无意义的玩具 Demo。
3. **关注可靠性与评测**：不仅让 Agent 能“跑起来”，还要学会如何评测（Eval）、追踪（Tracing）和控制幻觉/成本。

---

## 二、 系统知识图谱与核心模块

### 1. 底层交互底座
- **LLM API 与控制参数**：流式输出、Temperature、System Prompt 分层设计。
- **Structured Output（结构化输出）**：利用 JSON Schema / Pydantic 约束模型输出，保证下游程序解析 100% 稳定。
- **Function Calling / Tool Use**：工具定义（Schema）、参数解析、工具执行结果回填与多轮循环终止条件。

### 2. 核心认知与控制范式
- **ReAct（Reasoning + Acting）**：思考 → 选工具 → 观察结果 → 下一步决策。
- **Plan-and-Execute**：先全局拆解子任务清单，再分步执行与动态重规划。
- **Reflection（反思与自检）**：生成 → 规则/模型质检 → 发现问题自动修正（极适合用于图文卡片字数与公式语法质检）。

### 3. 上下文工程与记忆系统（Context Engineering & Memory）
- **上下文窗口治理**：长对话摘要压缩、工具返回结果截断、Prompt Caching 降本提速。
- **记忆分层**：短期工作记忆（当前会话状态）vs 长期语义/情景记忆（本地 Markdown/向量库检索，RAG）。

### 4. 现代协议与工具生态
- **MCP（Model Context Protocol）**：标准化的“模型 ↔ 外部工具/数据源”接入协议，实现工具一次封装、多端复用。
- **Skills 机制**：将领域工作流、最佳实践和脚本封装为按需加载的技能包。
- **代码执行与动作范式（Code-as-Action / GUI & Browser Agent）**：掌握 CodeAct（直接生成并运行 Python 代码完成分析、画图与渲染，突破固定 Tool 的局限）以及 Browser / GUI Agent 自动化交互思路。

### 5. 编排架构与多智能体（Workflow vs Multi-Agent）
- **选型边界**：步骤确定、追求高稳定性和低延迟时用 **Workflow（确定性工作流）**；路径不确定、需要自主探索决策时才用 **Autonomous Agent**。
- **状态持久化与断点续传（Checkpointing）**：长程任务（如批量抓论文、等待实验结束）的状态快照保存、失败断点恢复与人工审批节点（Human-in-the-Loop）。
- **Multi-Agent 协作模式**：路由分发（Routing）、并行扇出（Parallel Fan-out）、主从编排（Orchestrator-Worker）、评审对抗（Evaluator-Optimizer）。
- **主流参考框架**：LangGraph、OpenAI Agents SDK、Claude Agent SDK 等。

### 6. 评测、成本优化与安全护栏（Eval, Routing & Security）
- **Tracing & Eval**：记录每步 Prompt、工具入参/出参、耗时与 Token 消耗；构建测试集从工具调用准确率、任务完成率、格式合规率量化迭代效果。
- **模型路由与成本优化（Model Routing）**：简单清洗/分类/格式校验走轻量高速模型，复杂规划/公式推演/深度反思走旗舰推理模型，兼顾效果与成本。
- **安全护栏与权限隔离**：防范 **间接提示词注入（Indirect Prompt Injection）**，落实沙箱隔离、最小权限原则、最大步数限制与循环检测。

---

## 三、 分阶段探索与实战计划（Week 3~12）

| 阶段 | 周期 | 核心学习主题 | 动手实战产出 |
| :--- | :--- | :--- | :--- |
| **Phase 1：底座与范式** | Week 3~4 | Structured Output、Tool Calling、ReAct、Plan-and-Execute、Reflection | 1. 50 行纯 Python 手写最小 Tool-Calling 循环；<br>2. 带 Reflection 自检的笔记转卡片文案生成器。 |
| **Phase 2：记忆与协议** | Week 5~6 | Context Engineering、RAG 记忆库、MCP 协议、Skills 机制 | 1. 本地 HSI-MSI 论文笔记 RAG 问答助手；<br>2. 将论文检索或卡片渲染脚本封装为标准工具/MCP。 |
| **Phase 3：编排与评测** | Week 7~10 | Workflow vs Multi-Agent（LangGraph / SDK）、Tracing、Eval 与防死循环 | 1. 拆解“策划 + 排版 + 质检”多角色图文生成流水线；<br>2. 为 Agent 编写基础评测用例与日志追踪。 |
| **Phase 4：双线合体系统** | Week 11~12 | 端到端系统集成与长期运行打磨 | **完整版《HSI-MSI 科研助手 + 自媒体日更 Agent》**。 |

---

## 四、 三大标志性落地项目（兼顾科研提效与爆款素材）

1. **项目 A：每日学习笔记 → 小红书/抖音 3:4 卡片自动生成 Agent**
   - 输入：当天 `daily/YYYY-MM-DD.md` + 实验图片路径
   - 流程：结构化提炼 → Reflection 自检（字数/LaTeX 语法/信息密度）→ HTML/CSS + Playwright 渲染 1080×1440 高清组图 → 输出发布文案与标签。
2. **项目 B：HSI-MSI 个人科研记忆库（RAG + 对比分析）**
   - 将自己精读的每一篇高光谱融合论文结构化入库，支持提问如“哪些盲融合论文没有使用已知 SRF？它们在 PaviaU 上的 SAM 分别是多少？”并给出出处溯源。
3. **项目 C：arXiv 高光谱论文每日追踪与精读 Agent**
   - 自动拉取 arXiv 最新 HSI-MSI / Hyperspectral Super-Resolution 论文 → 相关性打分过滤 → 生成结构化精读草稿 → 可选一键生成前沿速递卡片。

---

## 五、 建议目录结构与自媒体同步方向

后续在本目录下按需扩展以下子目录：
- `notes/`：Agent 架构、论文与协议精读笔记
- `demos/`：单点机制最小复现代码（Tool Calling、ReAct、Reflection、MCP Demo）
- `projects/`：三大落地实战项目源码
- `evals/`：测试用例与质量评测记录

**高频易爆自媒体选题**：
- 硬核入门向：《不用任何框架，50 行 Python 搞懂 AI Agent 底层循环》《什么时候不该用 Agent？Workflow 与 Agent 的边界》
- 科研提效向：《我用 RAG 给自己搭了一个高光谱论文记忆库》《用 MCP 把本地科研脚本接入 AI》
- Meta 破圈向：《我写了一个 Agent，每天自动把我的科研笔记做成小红书图文》

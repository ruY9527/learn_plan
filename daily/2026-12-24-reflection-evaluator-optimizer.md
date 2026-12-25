---
date: 2026-12-24
week: Week 4
track: agent
secondaryTracks: [agent-foundations, research-craft]
type: study
topic: Day 27 - Reflection（反思重试）与 Evaluator-Optimizer 闭环实战
summary: 构建硬规则校验+软 Rubric 评审双层 Reflection 循环，配合四重终止护栏防止无限重写与退化。
tags: [AI Agent, Reflection, Evaluator-Optimizer, LLM-as-a-Judge, Guardrails]
hasCards: false
status: draft
---

# 2026-12-24｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **没有外部证据的“纯口头反思”只是换种说法自我催眠**：`Self-Refine` / `Reflexion` 能带来质量跃升的核心前提是**可验证的反馈信号**（编译器报错、JSON/Schema 校验、单元测试或结构化 Rubric）。把 **L1 硬规则校验（确定性、零成本、零幻觉）** 放在 **L2 LLM 软评审（逻辑/深度打分）** 之前，能拦掉绝大多数语法与结构缺陷。
> 2. **反思的收益递减，但成本线性甚至超线性累加**：设单轮生成+评审消耗 $c$ tokens、单轮未解决率衰减因子为 $\gamma \in (0,1)$，若不设 `max_rounds` 与 `min_delta` 平台期早停，系统很容易在 `Δ=0` 的空转改写里烧干预算。
> 3. **工业级 Evaluator-Optimizer 必须自带 Best-so-far 回滚**：在今天的本仓库笔记自检实测中，场景 B 第 2 轮改写反而把 `2^x` 写成了禁用语法 `2**x` 并丢失推导段（软分从 `68` 跌至 `55`），**没有最优版本快照的反思循环会把好稿改烂**。

**知识锚点与权威来源**：

| 前置依赖 | 今日核心攻坚 | 后续演进衔接 | 一手权威来源 |
| :--- | :--- | :--- | :--- |
| [Day 26 ReAct / Plan-and-Execute / CodeAct](./2026-12-23-react-plan-execute-codeact-paradigms.md)；[Agent 基础 03：推理、规划与反思](../topics/agent_foundations/03-reasoning-planning-and-reflection.md) | `L1 硬规则 + L2 软 Rubric` 双层反思架构、四重终止护栏（达标 / 上限 / 平台期 / 最优回滚）、`LLM-as-a-Judge` 偏差控制 | Day 28 Week 4 双线复盘；Week 5 上下文工程与科研 RAG；Week 9 Trajectory Eval 评测体系 | Shinn et al. (*NeurIPS* 2023) *Reflexion*；Madaan et al. (*NeurIPS* 2023) *Self-Refine*；Zheng et al. (*NeurIPS* 2023) *Judging LLM-as-a-Judge*；Anthropic *Building Effective Agents* (2024) |

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366) | Shinn et al. / NeurIPS 2023 | 拆解“语言强化学习”如何用情节记忆存储失败反思并跨轮次纠错 |
| 必读 | [Building Effective Agents（Evaluator-Optimizer）](https://www.anthropic.com/research/building-effective-agents) | Anthropic Research / 2024 | 权威界定何时值得使用生成-评审闭环，避免过度工程化 |
| 选读 | [Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651) | Madaan et al. / NeurIPS 2023 | 对比同一模型自评自改在代码、写作与数学任务上的边际收益曲线 |
| 选读 | [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) | Zheng et al. / NeurIPS 2023 | 详解位置偏置、冗长偏置与自我偏好三大评审陷阱及缓解技巧 |
| 选读 | [LangGraph Workflows Tutorials](https://langchain-ai.github.io/langgraph/tutorials/workflows/) | LangChain Docs | 用状态图 + 条件边规范实现可恢复的 Evaluator-Optimizer 闭环 |

</details>

---

#### 1. 问题动机与通俗直觉（Why & Intuition）

- **一句大白话类比**：写一篇硬核技术博客就像出版一本书。如果只让作者自己“再检查一遍有没有写得更好”（无外部标准的口头反思），他大概率只会把“很好”改成“非常好”，甚至改出新的错别字；真正高效的出版流水线是**先过机器质检员（L1 硬规则：查字数、公式闭合、JSON 语法、断链），再过主编审稿单（L2 软评审：按“直觉类比 / 推导完整 / 实例具体 / 避坑对照”逐项打分并写修改意见）**，而且编辑手里永远留着**历史最高分定稿复印件**，改坏了立刻退回上一版。
- **量化失效反例（单次生成 vs 无护栏反思）**：在今天的本仓库笔记自检实测中（`ai_agent/demos/day27_reflection_evaluator_optimizer.py`），初稿 `Round 0` 一次性踩中 **6 个硬规则错误**（摘要 65 字超限、`$$` 未闭合、缺 `## 4.`、`il-sim` 含禁用语法 `Math.pow`、`il-fold` 缺空行），软分仅 `40/100`。若无反思循环直接入库，博客构建与交互组件将直接渲染失败；反之，如果只靠“无限重写直到满意”，一旦在 `Round 2` 进入平台期（`Δ=0`）或发生退化（`Δ=-13` 且重新引入 `2**x`），就会同时毁掉Token 预算与成稿质量。

<div class="il-tabs" data-title="三类反思机制与常见认知误区拆解">
<section data-tab="L1 硬规则门禁（Deterministic）">

- **检查对象**：能用正则、解析器或测试命令 **100% 确定性判定** 的事实——如 Frontmatter `summary <= 60` 字、`$$` 成对闭合、`json.loads()`、`il-sim` 禁用语法扫描、旧版 `#21-` 失效锚点链接拦截。
- **优势**：**零 Token 成本、毫秒级执行、零幻觉**，永远不会“放水”或误判格式。
- **边界**：它不知道一段推导有没有跳步、类比是否贴切，必须交给 L2 补位。

</section>
<section data-tab="L2 软 Rubric 评审（LLM-as-a-Judge）">

- **检查对象**：难以写死正则的语义维度——如通俗直觉清晰度、推导严谨性、实例具体性、`❌/✅` 避坑针对性。
- **核心写法**：绝不问“这篇笔记怎么样？（打个 1~10 分）”，必须拆成**正交 Rubric 维度 + 锚定证据引用 + 可执行修改指令**。
- **三大已知偏差（MT-Bench 2023）**：① **位置偏置**（偏爱选项 A/先出现稿件）；② **冗长偏置**（字越多分越高）；③ **自我偏好**（倾向给自己家族模型打高分）。

</section>
<section data-tab="Self-Refine vs Reflexion vs Evaluator-Optimizer">

- **`Self-Refine`**：单模型自生、自评、自改（成本低，但容易“自己原谅自己”）。
- **`Reflexion`**：把失败轨迹压缩为**语言级经验反思**写入短期记忆缓冲区，指导下一轮行动或重解同一任务。
- **`Evaluator-Optimizer`（Anthropic 命名）**：明确解耦 **Generator（生成者）** 与 **Evaluator（独立评审者）**，通常用**轻量规则 + 独立 Prompt/强模型**把关，最适合笔记精修、代码修复与卡片质检。

</section>
</div>

---

#### 2. 核心原理与完整推导（What & How）

设第 $t$ 轮候选产出为 $y_t$（$t = 0, 1, \dots, T-1$），**双层评估算子**定义为字典序（Lexicographic）二元组：

$$
\mathcal{E}(y_t) = \bigl(\underbrace{h(y_t)}_{\in \{0,1\}\text{ 硬规则通过}},\; \underbrace{s(y_t)}_{\in [0,100]\text{ 软 Rubric 分}}\bigr)
$$

其中硬规则门禁 $h(y_t) = \mathbb{I}\bigl[|\text{RuleErrors}(y_t)| = 0\bigr]$ 具有**一票否决权**——只要任一硬错误未清零，无论软分多高都严格劣于任何通过硬规则的候选版本：

$$
\mathcal{E}(y_a) \succ \mathcal{E}(y_b) \iff \bigl(h(y_a) > h(y_b)\bigr) \;\lor\; \bigl(h(y_a) = h(y_b) \land s(y_a) > s(y_b)\bigr)
$$

##### 2.1 反思循环的边际收益与总预算公式
设初稿距满分的质量缺口为 $G_0 = S_{\max} - s_0$，每轮反思可有效修复剩余缺口的比例为 $\rho \in (0,1)$（且受限于反馈信噪比），单轮生成+评审开销为 $c$ tokens，固定初始开销为 $c_0$：

1. **第 $t$ 轮预期得分与单轮增量**：
   $$
   s_t = S_{\max} - G_0 (1 - \rho)^t, \qquad \Delta_t = s_t - s_{t-1} = G_0 \rho (1 - \rho)^{t-1}
   $$
   可见 $\Delta_t$ 随轮次呈**指数衰减**：第 1 轮修掉最显眼的硬伤收益最大，往后每轮增幅迅速趋近 0。

2. **平台期早停最优轮次 $t^*$**：
   当单轮增量跌破阈值 $\delta_{\min}$（`min_delta`）时继续重写已得不偿失，解 $\Delta_t < \delta_{\min}$ 得理论早停上界：
   $$
   t^* = \left\lceil 1 + \frac{\ln(\delta_{\min} / (G_0 \rho))}{\ln(1 - \rho)} \right\rceil
   $$

3. **四重终止护栏下的最终输出（Best-so-far 回滚）**：
   $$
   y^* = \arg\max_{t \in \{0, \dots, t_{\text{stop}}\}} \mathcal{E}(y_t)
   $$

**核心符号、维度与工程语义对照表**：

| 符号 / 字段 | 类型 / 取值范围 | 物理或工程含义 |
| :--- | :---: | :--- |
| $h(y_t)$ | $\{0, 1\}$ | L1 确定性硬规则是否全部清零（一票否决） |
| $s(y_t)$ | $[0, 100]$ | L2 软 Rubric 综合评分（4 维各 25 分） |
| $\Delta_t$ | $[-100, +100]$ | 相邻两轮软分变化量（负值表示**改写退化**） |
| $\rho$ | $(0, 1)$ | 反馈有效修复率（取决于评审意见的具体程度） |
| `max_rounds` | 正整数（建议 `2~4`） | 绝对预算熔断上限 |
| `min_delta` | 正数（如 `5` 分） | 平台期早停阈值，拦截 `Δ=0` 的无效空转 |

<details class="il-fold">
<summary>展开微型数值手算例：为什么大多数任务在 2~3 轮后就该早停？</summary>

设初稿得分 $s_0 = 40$（缺口 $G_0 = 60$），每轮有效修复率 $\rho = 0.50$，平台期早停阈值 $\delta_{\min} = 8$ 分，单轮重写+评审固定耗费 $c = 320$ tokens：

1. **Round 1**：$\Delta_1 = 60 \times 0.50 \times 0.50^0 = \mathbf{+30.0}$ 分 $\Rightarrow s_1 = 70.0$，累计 $\approx 640$ tokens（每 1 分成本 **21.3 tokens**）。
2. **Round 2**：$\Delta_2 = 60 \times 0.50 \times 0.50^1 = \mathbf{+15.0}$ 分 $\Rightarrow s_2 = 85.0$，累计 $\approx 960$ tokens（每 1 分增量成本升至 **21.3 tokens**，已触达目标 `85` 分！）。
3. **Round 3（假设未早停）**：$\Delta_3 = 60 \times 0.50 \times 0.50^2 = \mathbf{+7.5 < 8}$ 分 $\Rightarrow s_3 = 92.5$，再花 `320` tokens（每 1 分边际成本飙升至 **42.7 tokens**，翻倍！）。
4. **肉眼可验证的结论**：**前 2 轮吃掉了 75% 的质量缺口**，第 3 轮起单位得分的 Token 成本开始指数上升；因此设置 `max_rounds=3~4` + `target_score` + `min_delta` 是最稳妥的工程甜点区。

</details>

---

#### 3. 架构 / 算法流程全追踪与设计取舍（Pipeline & Design Choices）

<div class="il-stepper" data-title="BaoyLab 笔记双层 Reflection 闭环 5 步状态追踪">
<section data-step="1. 生成初稿 y_0 与快照建档">

Generator 依据 `daily_learning_generator.md` 生成 `y_0`，系统立即初始化 `best = (h=-1, s=-1, round=-1)` 与 `round = 0` 计数器，并记录估算 Token 账本。

</section>
<section data-step="2. 执行 L1 硬规则门禁（零成本）">

`rule_check(y_t)` 并行扫描：Frontmatter `summary <= 60` 字、4 节顶层骨架、`$$` 成对闭合、`il-sim`/`il-quiz` JSON 解析与禁用语法（`Math.`/`**`/`&&`/`||`/`?:`）、`il-fold` 首尾空行、旧 `#21-` 锚点。

</section>
<section data-step="3. 执行 L2 软 Rubric 评审">

若业务允许，可在硬规则通过后才调用 LLM-as-a-Judge（省钱）；按 **直觉类比 / 严谨推导 / 具体实例 / ❌-✅ 避坑** 4 个维度各 25 分独立打分并输出具体缺陷清单。

</section>
<section data-step="4. 字典序比较与 Best-so-far 更新">

计算 `key = (1 if passed_hard else 0, soft_score)`。仅当 `key > best_key` 时更新最优快照——若本轮改写把好代码/合法 JSON 改坏，直接拒绝覆盖。

</section>
<section data-step="5. 四重终止判定或定向重写">

依次判定：① 硬通过且 `score >= target_score` → **达标早停**；② `0 <= Δ < min_delta` → **平台期早停**；③ 达到 `max_rounds` → **预算熔断**。否则只把**具体错误列表与低分维度**回传 Generator 执行局部精修。

</section>
</div>

**关键设计取舍（Design Choices）**：
1. **为什么把硬校验（L1）放在软评审（L2）前面？** 因为硬校验只需 `~1 ms`、零 Token；如果初稿连 JSON 都坏了或 `$$` 没闭合，先让昂贵的 LLM Judge 去点评“文采如何”纯属浪费钱，且修完语法后软分可能剧烈变化。
2. **为什么用字典序 `(hard_pass, soft_score)` 而不是加权总分？** 若把硬错误和软分混成加权和，一份“文采 95 分但 `il-sim` JSON 崩溃”的稿子可能压过“75 分但全站可正常渲染”的稿子——工程底线必须**不可被软分补偿**。

---

#### 4. 动态参数直觉实验（交互滑块沙盒）

```il-sim
{
  "title": "Reflection 边际收益与预算效率交互沙盒",
  "subtitle": "拖动修复率 ρ 与早停阈值 δ_min，观察指数衰减的增量得分与 Token 累计开销",
  "params": [
    { "id": "rho", "label": "单轮有效修复率 ρ", "min": 0.15, "max": 0.80, "step": 0.05, "value": 0.50 },
    { "id": "gap", "label": "初稿质量缺口 G₀", "min": 20, "max": 70, "step": 5, "value": 60 },
    { "id": "cost", "label": "单轮评审+重写 Token (百)", "min": 2, "max": 12, "step": 1, "value": 4 }
  ],
  "metrics": [
    { "label": "第 2 轮结束得分", "expr": "100 - gap * (1 - rho)^2", "precision": 1, "highlight": true },
    { "label": "第 3 轮增量 Δ₃", "expr": "gap * rho * (1 - rho)^2", "precision": 1 },
    { "label": "3 轮总消耗 (百 Token)", "expr": "cost * 3", "precision": 0 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "反思轮次 t",
    "yLabel": "得分 (0-100)",
    "xMin": 0,
    "xMax": 6,
    "steps": 12,
    "yMin": 20,
    "yMax": 100,
    "series": [
      { "label": "预期软分 s(t)", "expr": "100 - gap * (1 - rho)^x", "color": "#10b981" },
      { "label": "达标线 (85 分)", "expr": "85", "color": "#6366f1" }
    ]
  },
  "insights": [
    { "when": "rho < 0.3", "text": "反馈过于笼统（如“再改好一点”）导致 ρ < 0.3，多轮反思收益很慢，应先升级 Rubric 具体度或补硬规则。" },
    { "when": "100 - gap * (1 - rho)^2 >= 85", "text": "黄金甜点区：前 2 轮即跨越 85 分达标线，继续盲目扩轮次只会成倍抬高边际 Token 成本。" },
    { "when": "rho >= 0.3", "text": "中等反馈效率：建议配合 max_rounds=3~4 与 min_delta 早停，在达标与预算间取平衡。" }
  ]
}
```

---

#### 5. 决策级横评与工程避坑清单

| 方案维度 | 单次生成（Zero-Shot） | 纯口头 Self-Refine | 双层 Reflection（L1+L2） | 多轮辩论 / Multi-Agent 互评 |
| :--- | :---: | :---: | :---: | :---: |
| **外部事实锚点** | 无 | 弱（同模型自说自话） | **强（硬解析器 + 独立 Rubric）** | 中~强（角色视角互补） |
| **Token 成本倍数** | $1\times$ | $2\times \sim 3\times$ | **$1.5\times \sim 3\times$（可早停）** | $4\times \sim 8\times$ |
| **防退化能力** | 无 | 弱 | **强（Best-so-far 快照回滚）** | 中 |
| **适用场景** | 简单摘要/分类 | 轻量润色 | **笔记质检、代码修复、Schema 提取** | 高价值架构评审/开放研究 |

**5 条高频工程避坑清单**：
1. **❌ 只写一句“请自我反思并改进”** → **✅ 必须注入具体的失败证据与可执行指令**（如“第 18 行 `il-sim` 含 `Math.pow`，请改为 `^`”），没有新信息的重写极易产生同义反复。
2. **❌ 把最终一轮 `drafts[-1]` 直接当成品输出** → **✅ 必须维护 `(hard_pass, soft_score)` 最优快照并回滚**，防止模型越改越差（过度修改/引入新 bug）。
3. **❌ 只设 `max_rounds=10` 不设 `min_delta` 早停** → **✅ 叠加达标早停 + 平台期早停（`Δ < min_delta`）**，避免在收益归零后继续空转烧钱。
4. **❌ 让评审模型只打一个笼统总分** → **✅ 拆分 3~5 个正交 Rubric 维度并强制给出扣分句证据**，显著降低位置偏置与冗长偏置（MT-Bench 2023）。
5. **❌ 在所有简单问答上都强加反思循环** → **✅ 遵循 Anthropic 原则**：只有存在**明确可验证标准**且**多轮收益大于延迟/成本**时才开启闭环。

> **前沿延展**：当任务从单篇笔记升级为「自动生成 + 渲染 3:4 卡片 + 多页站点验证」时，可以将 L1 硬规则直接接入真实 `node scripts/check_repo.mjs` 与 Playwright 截图尺寸检查，并把成功修复模式沉淀进 `plan/REVIEW_POOL.md` 或 Week 5 的本地科研 RAG 记忆库。

---

### 1.2 代码实践 / 实验现象

完整可运行零依赖源码已落盘：[day27_reflection_evaluator_optimizer.py](../ai_agent/demos/day27_reflection_evaluator_optimizer.py)。脚本用纯 Python 标准库复现了 BaoyLab 笔记的 **L1 硬规则校验（`rule_check`）+ L2 确定性 Rubric 评分（`soft_rubric_score`）+ 四重终止护栏循环（`reflection_loop`）**。

#### 核心循环片段解读
```python
key = (1 if ev.passed_hard else 0, ev.soft_score)
if key > best_key:           # 字典序：硬规则清零严格优先于软分
    best_key = key
    best_round = r

# 终止条件 1：硬规则清零且软分达标
if ev.passed_hard and ev.soft_score >= target_score:
    stop_reason = f"硬规则通过且软分 {ev.soft_score} >= {target_score}（达标早停）"
    break

# 终止条件 2：进入收益平台期（防无效空转）
if delta is not None and ev.passed_hard and 0 <= delta < min_delta:
    stop_reason = f"收益进入平台期（Δ={delta} < {min_delta}），早停省 Token"
    break
```

#### 真实运行结果表（`D:\software_env\anaconda3\python.exe ai_agent\demos\day27_reflection_evaluator_optimizer.py`）

| 测试场景 | 运行轮次 | 各轮轨迹（`hard_errs / score / Δ`） | 最终选定版本 | 估算总 Token* | 触发的终止/回滚机制 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **场景 A：正常精修达标** | 3 | R0 `6/40/—` → R1 `0/68/+28` → R2 `0/100/+32` | **Round 2 (`100/100`)** | `953` | 硬规则通过且 `100 >= 85`（达标早停） |
| **场景 B：改写退化反例** | 3 | R0 `6/40/—` → R1 `0/68/+28` → R2 `1/55/-13` | **Round 1 (`68/100`)** | `923` | `best_round` 拦截 `2**x` 退化，自动回滚 |
| **场景 C：收益平台期** | 2 | R0 `0/70/—` → R1 `0/70/+0` | **Round 0 (`70/100`)** | `444` | `Δ=0 < 5` 平台期早停（直省后续轮次） |

> *注：表内 Token 数为脚本按 `round(len(text)/1.8) + 120` 估算的相对对照值（非在线 tokenizer 实测），软分 `soft_rubric_score` 为本地确定性 Rubric 模拟；接入真实 LLM API 后只需替换 `evaluate_note` 中的 L2 打分函数与每轮重写调用。*

#### 明确实验边界
1. 本地回放验证的是**控制流、字典序裁决、早停与回滚状态机**；真实线上 LLM 还需额外处理 API 超时重试、评审输出 JSON 解析失败（可结合 Day 19 Structured Output 兜底）以及多维度打分波动。
2. `rule_check` 当前覆盖 7 类高频格式硬伤，未包含外链 HTTP 连通性探测与数学推导语义等价性验证。

---

#### 交互式即时自测与费曼闭卷检验

```il-quiz
{
  "title": "今日核心概念即时自测（点击作答）",
  "items": [
    {
      "q": "为什么在双层 Reflection 中必须用字典序 (hard_pass, soft_score) 而不是加权总分？",
      "options": [
        "因为字典序算起来比加法快",
        "因为硬规则是工程底线（如 JSON/公式语法可渲染），不可被高软分抵消放行",
        "因为软评审模型不支持输出小数"
      ],
      "answer": 1,
      "explain": "一份文采极高但 il-sim JSON 损坏的笔记会导致站点渲染异常；硬规则拥有一票否决权才能守住底线。"
    },
    {
      "q": "在场景 B 中，Round 1 得分 68（0 错误），Round 2 退化为 55（1 个 2**x 错误），系统应该输出哪一版？",
      "options": [
        "Round 2，因为它是最新版本",
        "Round 0，因为它的 Token 最少",
        "Round 1，因为 Best-so-far 快照只允许更优版本覆盖"
      ],
      "answer": 2,
      "explain": "若不维护 Best-so-far 快照，后一轮改写一旦引入新错误或降低质量，系统就会把好稿改烂。"
    },
    {
      "q": "以下哪种做法最能缓解 LLM-as-a-Judge 的“冗长偏置”和自嗨打分？",
      "options": [
        "提高 Generator 的 temperature",
        "拆解正交 Rubric 维度并要求引用具体扣分/得分证据，必要时使用独立评审模型",
        "让模型连续口头反思 10 轮"
      ],
      "answer": 1,
      "explain": "结构化 Rubric + 证据锚定 + 生成/评审解耦是 MT-Bench 与 Anthropic 官方指南一致推荐的抗偏差手段。"
    }
  ]
}
```

**3 道开放式费曼自测题**：
1. 为什么“没有外部反馈的纯口头反思”经常收益有限，而挂载了编译器/正则/测试后效果跃升？
2. 请用你自己的话解释：`max_rounds`、`target_score`、`min_delta` 和 `Best-so-far` 这四道护栏各自防的是哪一种工程事故？
3. 如果要把这套双层 Reflection 接到你的 **HSI-MSI 科研助手**（自动读论文 + 写笔记 + 出 3:4 卡片）里，L1 硬规则和 L2 软评审分别应该检查什么？

<details class="il-fold">
<summary>点击核对：3 道费曼自测题核心参考要点</summary>

1. **第 1 题要点**：模型在无新信息输入时受限于自身原有概率分布，容易重复同一错误模式或同义改写；外部工具（解析器、单元测试、硬规则）提供**新的、客观的、不可辩驳的错误定位信号**，直接把搜索空间约束到真正出错的位置。
2. **第 2 题要点**：`target_score` 防止“已经够好还在精雕细琢”；`min_delta` 防止“原地踏步（`Δ=0`）无限空转”；`max_rounds` 是绝对预算与延迟熔断底线；`Best-so-far` 防止“最后一轮改写反而退化（把好稿改烂）”。
3. **第 3 题要点**：L1 硬规则可检查论文 `DOI/arXiv ID` 真实存在、公式符号维度自洽、`check_repo.mjs` 通过、卡片 PNG 小于 500 KB 且无临时文件；L2 软评审可检查退化模型假设是否写清、创新点与基线对比是否公平、通俗类比与避坑清单是否扎实。

</details>

## 2. 费曼复盘

<!-- 在此用自己的话记录今日 3 个核心收获与 1 个易踩坑点 -->

## 3. 今日知识卡片预览

<!-- 卡片出图后由 codex_note_to_cards.md 流程自动回写，并将 hasCards 改为 true -->

## 4. 今日总结与思考

- **底层脉络收束**：
- **延伸思考与联想**：

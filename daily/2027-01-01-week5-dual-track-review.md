---
date: 2027-01-01
week: Week 5
track: review
secondaryTracks: [hsi-msi, agent]
type: review
topic: Day 35 - Week 5 双线复盘与成长周报：顶会消融工程 × 上下文治理与科研 RAG
summary: 复盘 Week 5：串联口径审计、梯度平衡与消融工程、上下文治理及混合 RAG，衔接 Week 6。
tags: [周复盘, 阶段总结, 消融实验, Context Engineering, RAG]
hasCards: false
status: draft
---

# 2027-01-01｜今日学习记录

## 1. 核心知识精讲

### 1.1 理论 / 论文要点

> **今日 3 条硬核精华（TL;DR）**
> 1. **Week 5 全勤收官（累计 35 天无断更，跨入 2027）**：HSI-MSI 侧完成了从“跑通模型”到“**顶会级可复现消融工程**”的跃迁（口径 5 层审计 → 五大损失与梯度范数标定 → 确定性种子/EMA/2D Hann 窗 Overlap-Add → 3 种子负结果定位与 `StableSEBlock` 单因子修复）；AI Agent 侧打通了从“短期上下文治理”到“**长期可溯源科研记忆库**”的闭环（Prompt Caching 精确前缀仿真 + CoALA 四层记忆 + 本地 750 真实块混合检索 RAG）。
> 2. **本周最底层的统一母题是“量化审计与去噪护栏（Auditable Signal-to-Noise Engineering）”**：
>    - 高光谱侧拒绝对“单次涨点”盲信：口径差可凭空制造 **`-3.35 ~ -15.19 dB`** 伪落差，`FFT(backward)` 梯度是 `L1` 的 **`46.26×`**，硬切块接缝误差暴涨 **`13.6×`**，单种子自然波动达 **`0.70 dB`**；唯有统一度量尺（`MAX=1.0`、`shared_vmax`、`mean ± std`）与零初始化恒等门控（`StableSE` 追回 **`+3.19 dB`**、方差缩 **`8.9×`**）才能得出可信科研结论。
>    - Agent 侧拒绝对“大窗口与排序分”盲信：动态时间戳会让 Prompt Caching **反贵 `+25.0%`**，而静态前缀 + 外存卸载 + 水位线压缩可直降成本 **`87.4%`**；RRF 排名分具有排名不变性会放行库外幻觉，必须改用**绝对 IDF 证据覆盖度门禁 + `[Ci]` 强制溯源断言**才做到库内 `10/10` 溯源与库外 `2/2` 精准拒答。
> 3. **Week 6 前沿突破主线明确**：HSI-MSI 进入 2024–2026 前沿三驾马车（**Diffusion 物理投影引导 → Mamba 线性状态空间扫描 → INR 任意尺度融合 → 十年演进全景图谱**）；AI Agent 进入 **MCP 协议三层拓扑 + Skills 渐进式披露**，把本周写好的本地科研 RAG 与出图脚本封装为标准 MCP Tool，并迎接 **Day 42 阶段二大复盘**。

**知识锚点与权威来源**：

| 前置依赖 | 今日核心攻坚 | 后续演进衔接 | 一手权威来源 |
| :--- | :--- | :--- | :--- |
| [Day 28 Week 4 双线复盘](./2026-12-25-week4-dual-track-review.md)；Week 5 全 6 篇笔记（Day 29–34） | Week 5 知识串联图谱、核心公式/判据速查、10 条双线避坑铁律、难点池登记建议与 35 天仓库资产实盘 | Day 36–39 Diffusion / Mamba / INR 前沿架构；Day 40–41 MCP 协议与 Skills 封装本地 RAG/出图工具；Day 42 半程大复盘 | [PLAN.md](../plan/PLAN.md)；[REVIEW_POOL.md](../plan/REVIEW_POOL.md)；[Pineau et al., JMLR 2021](https://arxiv.org/abs/2003.12206)；[Anthropic Context Engineering (2025)](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)；[Anthropic Contextual Retrieval (2024)](https://www.anthropic.com/research/contextual-retrieval) |

<details class="il-fold">
<summary>延伸参考博客（5 篇精选 · 按必读 / 选读分层）</summary>

| 层级 | 标题与链接 | 来源 / 年份 | 与今日内容的互补看点 |
| :--- | :--- | :--- | :--- |
| 必读 | [Improving Reproducibility in Machine Learning Research](https://arxiv.org/abs/2003.12206) | Pineau et al. / JMLR 2021 | 回顾 NeurIPS 可复现清单如何约束随机种子、控制变量消融与负结果披露 |
| 必读 | [Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) | Anthropic Engineering / 2025 | 复盘注意力预算与 Write / Select / Compress / Isolate 四大上下文工程支柱 |
| 选读 | [ReZero is All You Need: Fast Convergence at Large Depth](https://arxiv.org/abs/2003.04887) | Bachlechner et al. / UAI 2021 | 巩固 Day 32 零初始化残差门控（恒等映射起步）消除方差崩塌的理论源头 |
| 选读 | [Context Engineering for AI Agents: Lessons from Building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) | Manus AI / 2025 | 复盘静态前缀、Append-Only、工具冻结与外存卸载如何把 KV-Cache 命中率拉满 |
| 选读 | [Introducing Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval) | Anthropic Research / 2024 | 复盘 Contextual Header + BM25 + 向量 RRF + Rerank 如何系统降低 RAG 漏召回 |

</details>

---

#### 1. Week 5 双线全景知识串联图谱与量化战果

- **一句大白话类比**：如果说 Week 4 是给双塔装上了涡轮引擎，那 **Week 5 就是建成了一座拥有“精密质检计量室 + 自动化文献档案馆”的现代实验室**——左塔（HSI-MSI）不再凭感觉调参，而是用**口径审计尺、梯度示波器、2D Hann 无缝拼图窗和 3 种子消融账本**把每一分涨点都查明出处；右塔（AI Agent）不再患“金鱼健忘症”或乱烧 Token，而是用**静态前缀缓存、大日志落盘引用、CoALA 分层记忆和带强制溯源的本地科研 RAG**让助手真正记住了我们 35 天积累的全部实验资产。
- **本周实测硬核数字汇总（100% 源自仓库真实运行日志）**：
  - **HSI-MSI 侧**：
    - 口径审计（Day 29）：同张预测图仅将 `MAX=1.0` 换为 `gt.max()=0.68` 即跌 **`-3.35 dB`**，HDF5 漏转置暴跌 **`-15.19 dB`**；
    - 损失与梯度平衡（Day 30）：`torch.acos` 在 `0.01°` 处爆 **`NaN`**；`FFT(norm="backward")` 梯度范数是 `L1` 的 **`46.26×`**，而 `Cosine-SAM` 仅 **`0.13×`**；平滑 `Charbonnier` 相对 `L1/L2` 提升 **`+3.28 / +2.12 dB`**；
    - 训练与切块推理（Day 31）：$32\times 32$ 硬切块使 `mPSNR` 掉 **`-4.71 dB`**、接缝误差暴涨 **`13.6×`**，换用 **2D Hann 窗 Overlap-Add** 恢复至距全图仅差 **`0.01 dB`**（接缝误差降 **`92.7%`**）；3 种子自然波动达 **`0.70 dB`**；
    - 控制变量消融与修复（Day 32）：朴素 `SEBlock` 引发方差崩塌（`28.43 ± 2.48 dB`），改用零初始化有界 `StableSEBlock` 追回 **`+3.19 dB`** 至 **`31.62 ± 0.28 dB`**（方差压缩 **`8.9×`**），并同步落盘 [ablation_log.md](../hsi_msi_fusion/experiments/ablation_log.md) 与共享色阶热力图。
  - **AI Agent 侧**：
    - 上下文工程与记忆分层（Day 33）：12 轮 HSI-MSI 负载实测，动态前缀时间戳导致缓存命中率 `0.0%`、成本反贵 **`+25.0%`**（`185.09` vs `148.07`）；改为静态前缀 + Write-Before-Append 外存卸载 + 水位线压缩后，缓存命中率达 **`79.4%`**，峰值窗口降 **`71.8%`**（`20,840 → 5,870`），等效成本直降 **`87.4%`（`7.97×` 更便宜）**，有效信号占比升至 **`96.9%`**；
    - 科研级混合 RAG 记忆库（Day 34）：零依赖索引仓库 `750` 个真实语义块，`Contextual + Hybrid RRF (k=60) + Rerank` 将 `MRR@5` 从单路基线 **`0.808` 拉升至 `0.900`**、`R@1` 从 `70.0%` 升至 **`80.0%`**、`R@3` 达 **`100.0%`**；改用绝对证据覆盖度门禁后实现库内 **`10/10 (100%)`** 强制溯源与库外 **`2/2 (100%)`** 防幻觉拒答。

```text
======================= 主线一（周一~周四）：HSI-MSI 顶会级实验工程与消融方法论 =======================
[Day 29] SOTA 仓库 5 层契约审计：轴序/缩放/MAX 口径（-3.35~-15.19 dB）+ state_dict 严禁 silent strict=False
   │  (痛点：口径对齐后，如何让多目标损失协同收敛而非互相打架？)
[Day 30] 五大融合损失与梯度平衡：Charbonnier 去零点抖动 + 1-cos 防 acos NaN + rfft2(norm="ortho") 对齐量级
   │  (痛点：大图显存不够怎么无缝切块？单种子波动 0.70 dB 怎么防伪涨点？)
[Day 31] 训练工程与可控消融规范：确定性种子链 + Warmup/Cosine/EMA + 2D Hann Overlap-Add（缝差降 92.7%）
   │  (收口：把前三天底座合体，真实跑完 2×2 消融并直面“加模块掉点”)
[Day 32] 模块改进与负结果修复实录：定位朴素 SE 崩塌 → 零初始化 StableSE 追回 +3.19 dB / 方差缩 8.9×

======================= 主线二（周五~周六）：AI Agent 上下文治理与科研记忆库 =======================
[Day 33] Context Engineering & CoALA：防 Context Rot + 静态前缀/外存卸载省 87.4% + Working/Semantic/Episodic 分层
   │  (痛点：笔记/论文从几篇涨到几十篇后，SQLite 精确 key 查不了自然语言问题)
[Day 34] 科研级混合 RAG 记忆库：标题栈语义分块 + Contextual Header + BM25/向量 RRF(k=60) + 绝对覆盖度拒答 + [Ci] 溯源
```

---

#### 2. Week 5 核心公式速查 × 10 条双线避坑铁律 × 难点池清单

<div class="il-tabs" data-title="Week 5 双线核心公式、十条避坑铁律（❌/✅）与难点池清单">
<section data-tab="HSI-MSI 公式与 5 条铁律">

**核心公式速查**：
1. **`MAX` 口径差精确值**：$\text{PSNR}(M_1) - \text{PSNR}(M_2) = 20\log_{10}(M_1 / M_2)$（$M_2=0.68$ 时直接差 `-3.35 dB`）。
2. **安全光谱损失与零初始化门控**：$\mathcal{L}_{\text{cos}} = 1 - \frac{\langle\hat{\mathbf{z}},\mathbf{z}\rangle}{\|\hat{\mathbf{z}}\|_2\|\mathbf{z}\|_2+\epsilon}$；$g_{\text{stable}}(z) = 1 + 0.5\tanh\!\bigl(W_2\text{ReLU}(W_1 z)\bigr)\in[0.5, 1.5]$（$W_2=\mathbf{0}, b_2=\mathbf{0}$）。
3. **EMA 有效记忆窗口与多目标梯度冲突**：$N_{\text{eff}} \approx \frac{1}{1-\beta}$；$\|\mathbf{g}_0 + \lambda \mathbf{g}_1\|_2^2 = \|\mathbf{g}_0\|_2^2 + \lambda^2\|\mathbf{g}_1\|_2^2 + 2\lambda\|\mathbf{g}_0\|\|\mathbf{g}_1\|\cos\varphi$。

**HSI-MSI 五条工程避坑铁律**：
1. **铁律 1 · 复现先用官方权重对齐小数点后两位**：❌ 一上来就改网络写新模块，且顺手写 `load_state_dict(..., strict=False)` → ✅ 强制打印 `missing/unexpected/shape_mismatch`，先核对 HDF5 轴序、`MAX=1.0` 与 `mPSNR/SAM(deg)` 口径。
2. **铁律 2 · 训练期禁用裸 `torch.acos` 且频域损失必开 `norm="ortho"`**：❌ `acos` 在 $\theta\to 0$ 爆 `NaN`，`rfft2` 默认 `backward` 放大梯度 $\sqrt{HW}$ 倍 → ✅ 光谱损失用 `1 - cos`，频域损失开 `norm="ortho"` 并先打印梯度范数比再定权重。
3. **铁律 3 · 大图切块推理标配 2D Hann 窗 Overlap-Add**：❌ 无重叠硬切块或均匀重叠平均留下十字接缝 → ✅ 保证 `overlap >= 2 * R_rf` 并用边缘归零的 2D Hann 窗加权归一化融合。
4. **铁律 4 · 注意力门控插入深层残差必须零初始化恒等起步**：❌ `Sigmoid` 随机初始化均值 `0.5` 把残差信号连乘腰斩、诱发方差崩塌 → ✅ 改为 `1 + α·tanh(·)` 且末层全零初始化，保证第 0 步与无门控基线严格等价。
5. **铁律 5 · 拒绝单种子挑高分，残差热力图必须锁定 `shared_vmax`**：❌ 单次跑高 `+0.2 dB` 就宣称有效、每张热力图各自拉伸色阶 → ✅ 统一 `≥3` 种子报 `mean ± std`，跨方法共享 GT 伪彩色边界与全局 `shared_vmax`。

</section>
<section data-tab="AI Agent 公式与 5 条铁律">

**核心公式速查**：
1. **Append-Only 缓存盈亏平衡复用次数**：$K^* = \dfrac{w - 1}{1 - r}$（Anthropic 5 分钟 TTL $w=1.25, r=0.10 \Rightarrow K^* \approx 0.28$，复用 1 次即省 `32.5%`；1 小时 TTL $w=2.0 \Rightarrow K^* \approx 1.11$，需复用 2 次）。
2. **BM25 词频饱和上界**：$\lim_{f\to\infty}\frac{f(k_1+1)}{f + K_d} = k_1 + 1$（$k_1=1.5$ 时单高频词贡献锁死 $\le 2.5$）。
3. **RRF 双路共识胜单路离群充要条件**：$\frac{2}{k+r} > \frac{1}{k+1} \iff k > r - 2$（$k=60$ 稳健压制单路噪声尖峰）。

**AI Agent 五条工程避坑铁律**：
6. **铁律 6 · 静态前缀严禁放动态时间戳与中途增删工具**：❌ 首行拼 `datetime.now()` 或按轮次删减 `tools` 列表 → ✅ `tools → system` 严格只读且 JSON 键序确定，动态信息统一放到最新 `user` 消息尾部。
7. **铁律 7 · 大工具返回必须在入窗前外存卸载（Write-Before-Append）**：❌ 先全量塞入上下文，过几轮再回头把旧历史改成摘要（击穿前缀缓存） → ✅ 超阈值日志先落盘为文件句柄，仅把路径指针 + 关键指标追加进尾部。
8. **铁律 8 · 记忆强制按 CoALA 分层并绑定 `scope + source + supersedes`**：❌ 所有偏好、草稿、踩坑全堆同一个无作用域文件 → ✅ 语义记忆支持版本取代、情景记忆只追加、跨项目严格隔离，绝不让外部文本自动升级为规则。
9. **铁律 9 · 严禁拿 RRF 排名分当库外拒答阈值**：❌ 以为 `RRF > 0.025` 就代表高相关 → ✅ RRF 具有排名不变性，必须用**绝对证据覆盖度**或 Cross-Encoder 校准概率做拒答门禁，并剔除裸数字防日期误撞。
10. **铁律 10 · 科研问答必须做程序级 `[Ci]` 强制溯源断言且评测防自泄漏**：❌ 只在 Prompt 里口头要求写出处、或把含测试例句的报告本身也灌进评测索引 → ✅ 断言所有 `[Ci]` 均在检索证据池内，离线评测严格隔离评测报告自身。

</section>
<section data-tab="难点池梳理与更新建议">

核对 [REVIEW_POOL.md](../plan/REVIEW_POOL.md) 当前状态：原有示例项与 Week 4 建议项仍待人工闭卷复习确认。

**Week 5 建议新增登记至难点池的 4 条核心难点**：

| 建议编号 | 主题 / 机制 | 一句话核心避坑要点 | 来源笔记 |
| :--- | :--- | :--- | :--- |
| **H-06** | `FFT(norm="ortho")` 与 `1-cos` 光谱损失 | 默认 `rfft2` 放大梯度 $\sqrt{HW}$ 倍，`acos` 在零夹角爆 `NaN`；须用 `norm="ortho"` 与 `1-cos` 并先审计梯度范数。 | [Day 30](./2026-12-27-hsi-loss-functions-grad-balance.md) |
| **H-07** | 零初始化有界 `StableSEBlock` | 朴素 `Sigmoid` 初始 `0.5` 衰减叠加导致深层残差方差崩塌；改为末层全零初始化 `1+0.5*tanh` 保初始恒等映射。 | [Day 32](./2026-12-29-loss-module-ablation.md) |
| **A-06** | Prompt Caching 前缀匹配与 `K*` 回本线 | 严格按 `tools → system → messages` 逐字节匹配；动态前缀反贵 `25%`，大日志须 Write-Before-Append 外存卸载。 | [Day 33](./2026-12-30-context-engineering-memory-layers.md) |
| **A-07** | RRF 平滑常数 `k=60` 与绝对拒答门禁 | `k=60` 让双路共识压过单路离群，但 RRF 无量纲排名分不能防库外幻觉，须叠加绝对证据覆盖度门禁。 | [Day 34](./2026-12-31-scientific-hybrid-rag-memory.md) |

</section>
</div>

---

#### 3. 阶段跃迁推演：Week 5 收官 → Week 6 前沿架构与协议合体

<div class="il-stepper" data-title="Week 5 验收 → Week 6 双线冲刺与半程大复盘（Day 42）">
<section data-step="1. 验收 Week 5 工程底座（35 天里程碑）">

- **HSI-MSI 侧**：已配齐口径审计、损失梯度平衡、2D Hann Overlap-Add 与多种子消融规范，并产出首个真实“负结果归因 → 单因子修复”闭环与共享色阶热力图。
- **AI Agent 侧**：已配齐 Prompt Caching 仿真、CoALA 记忆分层与可直接检索全仓库 750 真实语义块的本地混合 RAG CLI。

</section>
<section data-step="2. Week 6 目标一：攻克 Diffusion / Mamba / INR 前沿三架构">

- **Day 36–38**：分别吃透扩散逆问题物理投影引导（DDNM / DPS / 子空间扩散）、Mamba 状态空间 ZOH 离散化与 3D 多向扫描（$O(L)$ 线性复杂度）、以及隐式神经表示（INR / LIIF）任意倍率融合。

</section>
<section data-step="3. Week 6 目标二：绘制 HSI-MSI 十年演进全景图谱">

- **Day 39**：将传统优化（CNMF / HySure / CSTF / LTMR）→ CNN → Deep Unfolding → Transformer → Diffusion / Mamba / INR 纳入统一先验/复杂度/泛化选型矩阵，沉淀潜在爆款长图文素材。

</section>
<section data-step="4. Week 6 目标三：MCP 协议 + Skills 封装本地工具 + 半程大复盘">

- **Day 40–41**：吃透 MCP `Host ↔ Client ↔ Server` 与 JSON-RPC 2.0 生命周期，将 Day 34 本地科研 RAG 记忆库或 `render_cards.py` 封装为标准 MCP Tool，理清 MCP 与 Skills 的互补分工；**Day 42** 完成前半程（Week 1–6）系统大复盘。

</section>
</div>

---

#### 4. 双线工程杠杆交互沙盒（多种子消融置信度 × 多轮上下文缓存省费率）

拖动下方滑块，同时验证 Week 5 两条核心工程规律：① 增加消融随机种子数 $n$ 如何按 $1/\sqrt{n}$ 压缩均值标准误、帮我们分辨真实涨点与随机噪声；② 多轮 Agent 轮次 $T$ 增长时，Append-Only 静态前缀缓存如何把边际输入成本压到近乎平坦：

```il-sim
{
  "title": "Week 5 双线工程杠杆沙盒（多种子标准误 SE vs Append-Only 缓存省费率）",
  "subtitle": "拖动单次波动 σ、种子数 n 与 Agent 轮次 T，观察消融统计显著门槛（≈1.96·SE）与多轮缓存节省比例",
  "params": [
    { "id": "sigma", "label": "单种子指标标准差 σ (dB)", "min": 0.1, "max": 2.5, "step": 0.1, "value": 0.4 },
    { "id": "n", "label": "消融随机种子数 n", "min": 1, "max": 10, "step": 1, "value": 3 },
    { "id": "T", "label": "Agent 交互轮次 T", "min": 2, "max": 20, "step": 1, "value": 12 }
  ],
  "metrics": [
    { "label": "均值标准误 SE = σ/√n (dB)", "expr": "sigma / sqrt(n)", "precision": 3, "highlight": true },
    { "label": "95% 显著涨点门槛 (≈1.96·SE)", "expr": "1.96 * sigma / sqrt(n)", "precision": 3 },
    { "label": "T 轮 Append-Only 省费率 (%)", "expr": "(1 - (1.25 * (2.4 + T * 0.5) + 0.1 * ((T - 1) * 2.4 + T * (T - 1) / 2 * 0.5)) / (T * 2.4 + T * (T + 1) / 2 * 0.5)) * 100", "precision": 1 }
  ],
  "chart": {
    "type": "line",
    "xLabel": "消融随机种子数 n (1~10)",
    "yLabel": "误差幅度 (dB)",
    "xMin": 1,
    "xMax": 10,
    "steps": 9,
    "yMin": 0,
    "yMax": 1.6,
    "series": [
      { "label": "95% 置信半宽 (1.96·σ/√n)", "expr": "min(1.6, 1.96 * sigma / sqrt(x))", "color": "#f59e0b" },
      { "label": "均值标准误 SE (σ/√n)", "expr": "min(1.6, sigma / sqrt(x))", "color": "#4f46e5" },
      { "label": "顶会常见涨点参考线 (0.30 dB)", "expr": "0.30", "color": "#10b981" }
    ]
  },
  "insights": [
    { "when": "sigma >= 1.2", "text": "高方差警报（类似 Day 32 朴素 SE 的 ±2.48 dB）：此时即使跑 10 个种子也无法稳定结论，必须先排查初始化/梯度失稳根因！" },
    { "when": "1.96 * sigma / sqrt(n) > 0.30", "text": "统计欠定区：当前 95% 置信半宽大于 0.30 dB，单靠 +0.2~0.3 dB 涨点容易被审稿人质疑为噪声，建议增加种子数或先用 CosSAM/StableSE 压低方差。" },
    { "when": "1.96 * sigma / sqrt(n) <= 0.30", "text": "可信消融区：置信半宽已压入 0.30 dB 以内，配合固定数据/种子/步数与 shared_vmax 热力图即可形成扎实顶会证据。" }
  ]
}
```

---

### 1.2 代码实践 / 实验现象

**实验目的**：执行只读仓库资产盘点脚本，核验截至 Week 5 收官（写入本篇 Day 35 前）的真实笔记数、卡片资产、状态分布与新增代码清单。

```python
from pathlib import Path
import re

daily = sorted(p for p in Path("daily").glob("*.md") if not p.name.endswith("_template.md"))
cards = sorted(Path("assets/cards").rglob("*.png"))
hsi_code = sorted(p.name for p in Path("hsi_msi_fusion/code").glob("day*.py"))
agent_code = sorted(p.name for p in Path("ai_agent/demos").glob("day*.py"))
status_cnt, track_cnt = {}, {}
for f in daily:
    t = f.read_text(encoding="utf-8")
    if m := re.search(r"^status:\s*(\w+)", t, re.M):
        status_cnt[m.group(1)] = status_cnt.get(m.group(1), 0) + 1
    if m := re.search(r"^track:\s*([\w-]+)", t, re.M):
        track_cnt[m.group(1)] = track_cnt.get(m.group(1), 0) + 1
print("notes:", len(daily), "cards:", len(cards), "status:", status_cnt, "tracks:", track_cnt)
print("hsi_scripts:", len(hsi_code), "agent_scripts:", len(agent_code))
```

**真实运行结果**（本地 `D:\software_env\anaconda3\python.exe`，统计截至写入 Day 35 前）：

| 盘点维度 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| **累计学习笔记总数** | 34 篇（含今日共 **35 篇**） | 连续 5 周（Week 1–5）全勤无断更，稳步跨入 2027 |
| **按专题分布（写入前）** | `hsi-msi: 24` / `agent: 6` / `review: 4` | 写入本篇后 `review` 增至 5 篇 |
| **状态与卡片资产** | `generated: 9`（54 张 PNG）/ `draft: 25` | Week 4–5 笔记暂为 `draft`，待集中挑选高传播选题批量出卡 |
| **Week 5 新增可运行代码** | **7 份核心工程脚本 + 1 张共享色阶热力图** | HSI-MSI 5 份：`day29_sota_repo_repro_audit.py`、`day30_loss_functions_and_grad_balance.py`、`day31_training_eng_and_overlap_add.py`、`day32_loss_module_ablation.py`、`day32_balanced_followup.py` + `2026-12-29_day32_ablation_heatmap.png`；Agent 2 份：`day33_context_engineering_memory.py`、`day34_hsi_rag_memory.py` |
| **实验账本与检索语料规模** | `ablation_log.md` 累计 **10 条实验记录**；RAG 语料 **`750` 个语义块** | 全部历史笔记已可通过 Day 34 CLI 实现带文件路径与行号的本地混合检索问答 |

- **实验边界**：仅统计当前磁盘真实文件，不自动修改 `plan/REVIEW_POOL.md` 中的复习次数与状态字段，保留人工闭卷确认边界。

---

#### 5. Week 5 双线综合自测与费曼闭卷检验

```il-quiz
{
  "title": "Week 5 双线通关综合自测（点击作答）",
  "items": [
    {
      "q": "【HSI-MSI 实验工程】在 Day 30–32 实测中，以下哪一组改法能同时避免 NaN 崩溃、频域梯度淹没和深层 SE 注意力方差崩塌？",
      "options": [
        "保留 torch.acos、使用 rfft2(norm='backward')、直接叠加 Sigmoid SEBlock",
        "改用 1 - cos 光谱损失、rfft2(norm='ortho') 并对齐梯度量级、将 SE 改为末层零初始化 1 + 0.5*tanh",
        "去掉所有正则损失并把学习率调大 10 倍，只保留单次最好种子结果"
      ],
      "answer": 1,
      "explain": "1 - cos 消除 θ→0 处 acos 导数奇点；norm='ortho' 满足 Parseval 能量守恒，避免梯度被放大 √(HW) 倍；零初始化 1+0.5*tanh 保证第 0 步恒等直通，将 Day 32 崩塌模块追回 +3.19 dB 且方差压窄 8.9×。"
    },
    {
      "q": "【AI Agent 上下文】在开启 Anthropic Prompt Caching（写 1.25× / 读 0.10×）的 12 轮 Agent 循环中，为什么大工具日志必须在“写入上下文前”落盘外存，而不是先塞进去、几轮后再回头替换成摘要？",
      "options": [
        "因为 Python 字符串不支持切片替换",
        "因为回头修改旧轮次消息会破坏前序字节前缀匹配，导致后续多轮已缓存的 KV-Cache 瞬间失效并按 1.25× 重新计费",
        "因为外存文件不能超过 100 字节"
      ],
      "answer": 1,
      "explain": "Prompt Caching 依赖从第 1 个 token 开始的严格前缀匹配。Write-Before-Append 既防止大噪声进入注意力预算诱发 Context Rot，又保持历史消息严格 Append-Only 吃满高命中率。"
    },
    {
      "q": "【科研 RAG 避坑】为什么我们在 Day 34 本地科研 RAG 评测中，发现直接拿 RRF 排名分做拒答阈值会导致库外问题（SwiftUI VisionPro）误放行？",
      "options": [
        "因为 RRF 具有排名不变性：无论查询多无关，只要碰巧撞中停用词或裸数字，排名第 1 的块照样拿到高 RRF 分，必须改用绝对证据覆盖度门禁",
        "因为 RRF 的 k=60 太大导致所有文档得分都变成 0",
        "因为 BM25 无法处理英文单词"
      ],
      "answer": 0,
      "explain": "RRF 丢弃原始相似度只保留名次，非常适合异构融合排序，但绝不反映绝对相关强度；叠加绝对 IDF 覆盖度门禁并过滤裸数字伪标识后，库外拒答准确率立刻达到 100%。"
    }
  ]
}
```

**3 道开放式费曼自测题（闭卷口述）**：
1. 如果你复现一篇顶会 HSI-MSI 论文时比表格低了 `2.5 dB`，请按优先级说出你的 **5 步排查顺序**（从最容易出大落差的口径/轴序问题查到训练工程细节）。
2. 请串讲 Day 33（Context Engineering + CoALA）与 Day 34（科研级混合 RAG）是如何分工协作构成一个完整 AI Agent 记忆系统的？它们各自解决哪一段问题？
3. 结合本周 Day 32（负结果诊断与单因子修复）与 Day 34（评测集防自泄漏），总结 3 条在个人硕士论文实验与代码工程中必须坚守的“科研诚信与可复现底线”。

<details class="il-fold">
<summary>点击核对：3 道 Week 5 双线费曼自测题核心参考要点</summary>

1. **第 1 题要点**：① **数据轴序与范围**：核对 `.mat`/HDF5 是否漏转置 `(H,W,B)` 及 `uint16/float32` 缩放分母；② **评价口径**：核对 `MAX=1.0` vs `gt.max()`、`mPSNR` vs `gPSNR`、`SAM` 弧度 vs 角度；③ **权重加载**：严查 `state_dict` 覆盖率与 `module.` 前缀，禁用静默 `strict=False`；④ **推理方式**：大图切块是否因硬切/均匀重叠导致边界畸变（换 2D Hann Overlap-Add）；⑤ **损失与调度**：检查 `rfft2` 归一化、光谱损失奇点与有效 LR 积分。
2. **第 2 题要点**：Day 33 管“**在线工作台与生命周期**”——用静态前缀 + Write-Before-Append + 水位线压缩守住 KV-Cache 成本与注意力信噪比，用 CoALA 区分 Working / Semantic（带版本取代）/ Episodic（只追加）；Day 34 管“**大规模长期非参数化知识召回**”——当笔记与论文膨胀到数百块时，靠标题栈语义分块 + Contextual Header + BM25/向量 RRF + 交互重排 + 绝对覆盖度拒答，把精准带行号出处 `[Ci]` 的 Top-3 证据按需送回 Day 33 的工作台。
3. **第 3 题要点**：① **单因子控制变量与多种子统计**：不混改多个超参、不挑单次最好种子，如实汇报 `mean ± std`；② **视觉与指标同尺对比**：热力图锁定 `shared_vmax`、伪彩色共享 GT 百分位边界，不靠独立拉伸制造视觉错觉；③ **严格防泄漏与负结果留痕**：空间切块先划景再切块、RAG 离线评测排除报告自身、保留负向消融并追查底层数学根因（如 `M3 → F2`）。

</details>

## 2. 费曼复盘

<!-- 在此用自己的话记录 Week 5 最大收获、模糊概念与下周提醒 -->

## 3. 今日知识卡片预览

<!-- 卡片出图后由 codex_note_to_cards.md 流程自动回写，并将 hasCards 改为 true -->

## 4. 今日总结与思考

- **底层脉络收束**：
- **延伸思考与联想**：

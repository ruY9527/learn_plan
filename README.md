# Learn Plan：HSI-MSI 图像融合 & AI Agent 双线科研与成长库

> 一个面向 **科研深耕 + 工程落地 + 费曼输出（Build in Public）** 的个人双线学习与知识沉淀仓库。  
> **在线博客（GitHub Pages 自动部署）**：https://ruY9527.github.io/learn_plan/  
> 记录 **HSI-MSI 图像融合（主研究方向）** 与 **AI Agent（第二研究方向）** 的 12 周系统学习计划、每日复盘笔记、难点复习池，以及面向 **小红书 / 抖音图文** 的半自动知识卡片同步工作流。

---

## 一、 仓库定位与核心目标

1. **科研主线不中断**：系统打通高光谱-多光谱图像融合（HSI-MSI Fusion）从物理退化模型、传统优化先验、深度学习（CNN / Deep Unfolding / Transformer / Diffusion / Mamba）到前沿痛点（盲融合、无监督/零样本、未配准融合）的完整链路。
2. **第二方向强赋能**：系统掌握 AI Agent 的底层机制、协议生态（MCP / Skills）与编排评测（Workflow / Multi-Agent / Eval），并直接落地为服务科研与内容创作的实战工具。
3. **以输出倒逼输入（一鱼三吃）**：通过「GitHub 沉淀笔记与代码 + 小红书/抖音同步 3:4 高清知识卡片」形成学习、复习与个人学术/工程品牌的正向闭环。
   > **学术合规与版权边界**：公开平台仅分享已发表论文精读、通用理论、开源工具链与个人学习方法论，不泄露课题组未发表成果；引用论文图表注明出处，优先使用自绘架构图与个人复现实验图。

---

## 二、 目录结构说明

```text
learn_plan/
├── README.md                     # 本文件：仓库总览、目录说明与使用指南
├── daily/                        # 按天学习记录（时间线，push 即自动更新博客）
├── plan/                         # 全局学习计划、复习机制与标准模板
│   ├── PLAN.md                   # 12 周双线详细路线图与每日闭环
│   ├── REVIEW_POOL.md            # 四轮复习难点池（公式 / 报错 / 核心概念）
│   ├── templates/                # 每日学习模板 & 周日双线复盘模板
│   └── prompts/                  # 每日学习内容生成 & 笔记转 3:4 卡片提示词
├── hsi_msi_fusion/               # 第一主方向：HSI-MSI 图像融合研究与探索
│   ├── README.md                 # 物理建模、演进图谱、创新切入点与实践计划
│   ├── papers/                   # 顶会论文精读笔记
│   ├── code/                     # 评测、可视化与模型复现代码
│   ├── experiments/              # 消融实验记录表
│   └── assets/                   # 伪彩色图、残差热力图、光谱曲线图
├── ai_agent/                     # 第二方向：AI Agent 原理、协议与科研合体项目
│   ├── README.md                 # 技术栈图谱、分阶段实战与三大标志性项目
│   ├── notes/                    # 架构与协议精读笔记
│   ├── demos/                    # 单点机制最小复现
│   ├── projects/                 # 三大落地实战项目
│   └── evals/                    # 测试用例与评测记录
├── site/                         # Astro + Tailwind 响应式双主题科研博客源码
├── scripts/                      # 笔记 → 小红书/抖音 3:4 卡片自动渲染脚本
├── assets/                       # 通用配图资源
├── output/                       # 生成的图文卡片输出（默认 git 忽略）
└── .github/workflows/deploy.yml  # GitHub Actions 自动构建并部署至 GitHub Pages
```

---

## 三、 执行节奏与工作流

### 1. 双线排期策略（2 周奠基 + `4+2+1` 周内分块）
- **第 1~2 周（奠基期）**：集中打通 HSI-MSI 物理退化模型、五大评价指标、基准数据集与传统方法先验，同时跑通本地出图流水线。
- **第 3 周起（稳态周内分块）**：
  - **周一 ~ 周四（4 天）**：主攻 **HSI-MSI 图像融合**（精读论文、推公式、复现代码、跑消融实验）。
  - **周五 ~ 周六（2 天）**：主攻 **AI Agent**（学架构协议、写 Demo、迭代科研助手与出图工具）。
  - **周日（1 天）**：**双线集中复习 + 周报复盘**（维护难点池，输出成长周报）。

### 2. 每日闭环（学习 + 复习 + 同步发布）
1. **晨间复习（15~20 min）**：翻看昨日生成的 3:4 知识卡片，抽查 3 天/7 天前登记在 [`plan/REVIEW_POOL.md`](./plan/REVIEW_POOL.md) 中的模糊点。
2. **核心学习（主时段）**：基于 [`plan/templates/daily.md`](./plan/templates/daily.md) 记录当日论文推导、代码实践与实验可视化图。
3. **费曼复盘与出图（20~25 min）**：用 [`plan/prompts/note_to_cards.md`](./plan/prompts/note_to_cards.md) 将原始笔记结构化，渲染为 4~6 张 3:4 竖版卡片，人工快速核对后同步发布至小红书与抖音图文。

---

## 四、 快速导航

- 全局 12 周路线图与进度追踪：[`plan/PLAN.md`](./plan/PLAN.md)
- 难点与四轮复习池：[`plan/REVIEW_POOL.md`](./plan/REVIEW_POOL.md)
- 主方向研究规划（HSI-MSI 图像融合）：[`hsi_msi_fusion/README.md`](./hsi_msi_fusion/README.md)
- 第二方向探索规划（AI Agent）：[`ai_agent/README.md`](./ai_agent/README.md)

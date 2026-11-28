# Learn Plan：HSI-MSI 图像融合 & AI Agent 双线科研与成长库

> 一个面向 **科研深耕 + 工程落地 + 费曼输出（Build in Public）** 的个人双线学习与知识沉淀仓库。  
> **在线博客（GitHub Pages 自动部署）**：https://ruY9527.github.io/learn_plan/  
> 记录 **HSI-MSI 图像融合（主研究方向）** 与 **AI Agent（第二研究方向）** 的 12 周系统学习计划、每日复盘笔记、难点复习池，以及面向 **小红书 / 抖音图文** 的 3:4 知识卡片同步工作流。

---

## 一、 仓库定位与核心特性

1. **科研主线不中断**：系统打通高光谱-多光谱图像融合（HSI-MSI Fusion）从物理退化模型、Wald 协议与评价指标、传统优化先验、深度学习（CNN / Deep Unfolding / Transformer / Diffusion / Mamba）到前沿痛点（盲融合、无监督/零样本、未配准融合）的完整链路。
2. **第二方向强赋能**：系统掌握 AI Agent 的底层机制、协议生态（MCP / Skills）、编排评测（Workflow / Multi-Agent / Checkpointing / Eval）与安全护栏，并直接落地为服务科研与内容创作的实战工具。
3. **一源多发（GitHub + 个人博客 + 小红书/抖音）**：
   - 每天只写一份 `daily/YYYY-MM-DD.md` 笔记；
   - 生成的 3:4 知识卡片按年月归档至 `assets/cards/YYYY-MM/` 并回写到当日笔记；
   - `git push` 后由 GitHub Actions 自动部署至 **https://ruY9527.github.io/learn_plan/**（支持**现代极简学术白 + 科技暗黑双主题**、手机/iPad/桌面全端自适应、12 周学习热力图、KaTeX 公式、代码一键复制、图片灯箱放大与 `Ctrl+K` 全站搜索）。
   > **学术合规与版权边界**：公开平台仅分享已发表论文精读、通用理论、开源工具链与个人学习方法论，不泄露课题组未发表成果；引用论文图表注明出处，优先使用自绘架构图与个人复现实验图。

---

## 二、 目录结构说明

```text
learn_plan/
├── README.md                     # 本文件：仓库总览、目录说明与使用指南
├── daily/                        # 按天学习记录（时间线，push 即自动更新博客）
├── plan/                         # 全局学习计划、复习机制、标准模板与 AI 提示词
│   ├── README.md                 # plan/ 下各文档详细使用指南与每日 SOP
│   ├── PLAN.md                   # 12 周双线详细路线图与每日闭环
│   ├── REVIEW_POOL.md            # 四轮复习难点池（公式 / 报错 / 核心概念）
│   ├── templates/                # 每日学习模板 (daily.md) & 周日复盘模板 (weekly_review.md)
│   └── prompts/                  # 笔记转 3:4 卡片提示词 (note_to_cards.md)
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
├── assets/                       # 公开可访问的图片资产（随仓库提交，博客直接展示）
│   └── cards/YYYY-MM/            # 按年月归档的每日 3:4 知识卡片（YYYY-MM-DD_XX_功能.png）
├── site/                         # Astro + Tailwind 响应式双主题科研博客源码
├── scripts/                      # 笔记 → 小红书/抖音 3:4 卡片自动渲染脚本
├── output/                       # 临时 HTML / 调试导出目录（默认被 .gitignore 忽略）
└── .github/workflows/deploy.yml  # GitHub Actions 自动构建并部署至 GitHub Pages
```

---

## 三、 `plan/` 下核心文档怎么用？（详细说明见 [`plan/README.md`](./plan/README.md)）

| 文档 | 核心作用 | 使用时机 |
| :--- | :--- | :--- |
| [`plan/PLAN.md`](./plan/PLAN.md) | 12 周双线学习路线图与可勾选任务清单 | 每日对照推进、完成后打钩 `[x]` |
| [`plan/REVIEW_POOL.md`](./plan/REVIEW_POOL.md) | 3-7-30 四轮复习难点池 | 晨间抽查复习、周日登记难点、月底清零合集 |
| [`plan/templates/daily.md`](./plan/templates/daily.md) | 每日学习记录标准模板（含博客 Frontmatter 与卡片预览区） | 每天复制为 `daily/YYYY-MM-DD.md` |
| [`plan/templates/weekly_review.md`](./plan/templates/weekly_review.md) | 周日双线成长复盘模板 | 每周周日总结本周进度与下周 3 个核心目标 |
| [`plan/prompts/note_to_cards.md`](./plan/prompts/note_to_cards.md) | 旗舰级 AI 出图提示词（3:4 组图 + 年月归档 + 相对路径回写 + 平台文案） | 每天学完后喂给 Codex / AI 生成知识卡片 |

---

## 四、 执行节奏与每日工作流

### 1. 双线排期策略（2 周奠基 + `4+2+1` 周内分块）
- **第 1~2 周（奠基期）**：集中打通 HSI-MSI 物理退化模型、Wald 协议与评价指标、基准数据集与传统方法先验，同时跑通本地出图流水线。
- **第 3 周起（稳态周内分块）**：
  - **周一 ~ 周四（4 天）**：主攻 **HSI-MSI 图像融合**（精读论文、推公式、复现代码、跑消融实验）。
  - **周五 ~ 周六（2 天）**：主攻 **AI Agent**（学架构协议、写 Demo、迭代科研助手与出图工具）。
  - **周日（1 天）**：**双线集中复习 + 周报复盘**（维护难点池，输出成长周报）。

### 2. 每日闭环与博客本地预览
1. **晨间复习（15~20 min）**：翻看昨日 3:4 卡片，抽查 [`plan/REVIEW_POOL.md`](./plan/REVIEW_POOL.md) 历史难点。
2. **核心学习（主时段）**：基于 [`plan/templates/daily.md`](./plan/templates/daily.md) 填写 `daily/YYYY-MM-DD.md`。
3. **出图与回写（20 min）**：用 [`plan/prompts/note_to_cards.md`](./plan/prompts/note_to_cards.md) 生成 3:4 卡片至 `assets/cards/YYYY-MM/YYYY-MM-DD_XX_功能.png`，并用相对路径 `../assets/cards/YYYY-MM/...` 回写到今日笔记。
4. **一键同步上线**：执行 `git push`，GitHub Actions 自动部署至 [https://ruY9527.github.io/learn_plan/](https://ruY9527.github.io/learn_plan/)，同时手动发布至小红书与抖音图文。

> **本地实时预览博客**：在仓库根目录运行 `npm --prefix site run dev` 即可在浏览器预览。

---

## 五、 快速导航

- 在线科研成长博客：[https://ruY9527.github.io/learn_plan/](https://ruY9527.github.io/learn_plan/)
- `plan/` 使用指南与每日 SOP：[`plan/README.md`](./plan/README.md)
- 全局 12 周路线图：[`plan/PLAN.md`](./plan/PLAN.md)
- 难点与四轮复习池：[`plan/REVIEW_POOL.md`](./plan/REVIEW_POOL.md)
- 主方向研究规划（HSI-MSI 图像融合）：[`hsi_msi_fusion/README.md`](./hsi_msi_fusion/README.md)
- 第二方向探索规划（AI Agent）：[`ai_agent/README.md`](./ai_agent/README.md)

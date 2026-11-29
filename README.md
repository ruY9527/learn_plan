# LearnLog：个人科研与工程长期成长系统

> 一个面向 **科研深耕 + 工程落地 + 费曼输出（Build in Public）** 的个人多专题学习与知识沉淀仓库。
> **在线博客（GitHub Pages 自动部署）**：https://ruY9527.github.io/learn_plan/
> 以 HSI-MSI 图像融合和 AI Agent 为当前主攻方向，同时覆盖数学基础、科研工具、复盘与跨界随笔。专题由 `plan/tracks.json` 统一注册，串联每日笔记、常青文档、知识卡片与到期复习。

---

## 一、 仓库定位与核心特性

1. **科研主线不中断**：系统打通高光谱-多光谱图像融合（HSI-MSI Fusion）从物理退化模型、Wald 协议与评价指标、传统优化先验、深度学习（CNN / Deep Unfolding / Transformer / Diffusion / Mamba）到前沿痛点（盲融合、无监督/零样本、未配准融合）的完整链路。
2. **第二方向强赋能**：系统掌握 AI Agent 的底层机制、协议生态（MCP / Skills）、编排评测（Workflow / Multi-Agent / Checkpointing / Eval）与安全护栏，并直接落地为服务科研与内容创作的实战工具。
3. **一源多发（GitHub + 个人博客 + 小红书/抖音）**：
   - 每天只写一份 `daily/YYYY-MM-DD-<topic-slug>.md` 笔记；
   - 生成的 3:4 知识卡片按年月归档至 `assets/cards/YYYY-MM/` 并回写到当日笔记；
   - `git push` 后由 GitHub Actions 自动部署至 **https://ruY9527.github.io/learn_plan/**（支持**现代极简学术白 + 科技暗黑双主题**、手机/iPad/桌面全端自适应、52 / 26 周可切换学习热力图、KaTeX 公式、代码一键复制、图片灯箱放大与 `Ctrl+K` 全站搜索）。
   > **学术合规与版权边界**：公开平台仅分享已发表论文精读、通用理论、开源工具链与个人学习方法论，不泄露课题组未发表成果；引用论文图表注明出处，优先使用自绘架构图与个人复现实验图。

---

## 二、 目录结构说明

```text
learn_plan/
├── README.md                     # 本文件：仓库总览、目录说明与使用指南
├── daily/                        # 按天学习记录（时间线，push 即自动更新博客）
├── plan/                         # 全局学习计划、复习机制、标准模板与 AI 提示词
│   ├── README.md                 # plan/ 下各文档详细使用指南与每日 SOP
│   ├── tracks.json               # LearnLog 品牌、任意专题、目录映射与主题配色
│   ├── PLAN.md                   # 12 周双线详细路线图与每日闭环
│   ├── REVIEW_POOL.md            # 四轮复习难点池（公式 / 报错 / 核心概念）
│   ├── templates/                # 每日学习模板 (daily.md) & 周日复盘模板 (weekly_review.md)
│   └── prompts/                  # AI 提示词（每日学习生成 / Codex 旗舰 3:4 出图 / 通用出图）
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
├── topics/                      # 数学、科研工具、随笔等扩展专题的常青 Markdown 文档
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
| [`plan/templates/daily.md`](./plan/templates/daily.md) | 每日学习记录标准模板（含博客 Frontmatter 与卡片预览区） | 每天复制为 `daily/YYYY-MM-DD-<topic-slug>.md` |
| [`plan/templates/weekly_review.md`](./plan/templates/weekly_review.md) | 周日双线成长复盘模板 | 每周周日总结本周进度与下周 3 个核心目标 |
| [`plan/prompts/daily_learning_generator.md`](./plan/prompts/daily_learning_generator.md) | 每日深度学习讲义生成与多轮精修提示词 | 每天开始学习前让 Codex / AI 生成当日笔记初稿并精修 |
| [`plan/prompts/codex_note_to_cards.md`](./plan/prompts/codex_note_to_cards.md) | **Codex 旗舰级 3:4 出图提示词（推荐）**（防压线 + 视觉复检 + 资产隔离 + 公私分离） | 每天笔记定稿后喂给 Codex 端到端生成卡片并回写 |
| [`plan/prompts/note_to_cards.md`](./plan/prompts/note_to_cards.md) | 通用版 AI 出图提示词（基础设计规范参考） | 非 Codex 环境下手动出图参考 |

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
2. **核心学习（主时段）**：基于 [`plan/templates/daily.md`](./plan/templates/daily.md) 与 [`plan/prompts/daily_learning_generator.md`](./plan/prompts/daily_learning_generator.md) 编写并打磨 `daily/YYYY-MM-DD-<topic-slug>.md`。
3. **Codex 一键出图与回写（10~15 min）**：笔记定稿后，按 [`plan/prompts/codex_note_to_cards.md`](./plan/prompts/codex_note_to_cards.md) 让 Codex 渲染 5~6 张 `1080×1440` 卡片至 `assets/cards/YYYY-MM/YYYY-MM-DD_XX_功能.png`，自动完成程序+视觉双层复检，并用相对路径 `../assets/cards/YYYY-MM/...` 回写到今日笔记（中间 HTML/调试产物自动隔离在 `output/cards-work/`，不污染 Git）。
4. **一键同步上线**：执行 Codex 给出的 `git push` 命令，GitHub Actions 自动部署至 [https://ruY9527.github.io/learn_plan/](https://ruY9527.github.io/learn_plan/)，同时用对话中输出的标题、正文与标签发布至小红书与抖音图文。

### 3. 每次如何使用 `plan/prompts/codex_note_to_cards.md`？
每天学完并完成 `daily/YYYY-MM-DD-<topic-slug>.md` 后，在 Codex 中直接发送以下对应口令即可（把文件路径替换为当天笔记）：

- **日常标准出图（最常用）**：
  ```text
  请严格按照 plan/prompts/codex_note_to_cards.md 执行，基于 daily/2026-11-29-<topic-slug>.md 生成今日 3:4 高清知识卡片，完成自检与笔记回写，并在对话中输出发布配套包。
  ```
- **需要强调特定公式 / 插入本地实验图时**：
  ```text
  请严格按照 plan/prompts/codex_note_to_cards.md 执行，基于 daily/2026-11-29-<topic-slug>.md 生成今日 3:4 知识卡片。特殊要求：重点突出 XXX 公式，并将 hsi_msi_fusion/assets/xxx.png 排入实验对比页。
  ```
- **某一张图需要局部微调时**：
  ```text
  请仅修改今天已生成的第 02 张卡片（保留其余卡片不变），按以下要求调整并重渲染覆盖 assets/cards/2026-11/ 中对应 PNG：[写出具体调整点]，完成后复检尺寸与视觉无重叠。
  ```

> **本地实时预览博客**：在仓库根目录运行 `npm --prefix site run dev` 即可在浏览器预览。

---

## 五、 快速导航

- 在线科研成长博客：[https://ruY9527.github.io/learn_plan/](https://ruY9527.github.io/learn_plan/)
- `plan/` 使用指南与每日 SOP：[`plan/README.md`](./plan/README.md)
- 全局 12 周路线图：[`plan/PLAN.md`](./plan/PLAN.md)
- 难点与四轮复习池：[`plan/REVIEW_POOL.md`](./plan/REVIEW_POOL.md)
- 主方向研究规划（HSI-MSI 图像融合）：[`hsi_msi_fusion/README.md`](./hsi_msi_fusion/README.md)
- 第二方向探索规划（AI Agent）：[`ai_agent/README.md`](./ai_agent/README.md)


## 六、 多专题路由与每日五节结构

`plan/tracks.json` 是专题 id、别名、内容目录和 `theme.gradient` / `theme.tint` 的共同来源。新增方向先注册专题，再在对应 `dir` 下沉淀文档；扩展专题推荐放在 `topics/`。旧的 HSI-MSI / Agent 别名仍兼容，新笔记优先使用 `hsi-msi` / `agent` 等规范 id。

| 页面 | 路由 |
| :--- | :--- |
| 每日时间线与文章 | `/daily/`、`/daily/<date-topic-slug>/` |
| 专题总览与常青文档 | `/topics/`、`/topics/<track>/`、`/topics/<track>/<doc-slug>/` |
| 计划与到期复习池 | `/plan/`、`/plan/#review` |
| 归档、标签与搜索数据 | `/archive/`、`/tags/<tag>/`、`/search-index.json` |

每日笔记严格采用五节：`1. 晨间复习` → `2. 今日核心学习内容` → `3. 费曼复盘` → `4. 今日知识卡片预览` → `5. 今日总结与思考`。第 3、5 节默认留白，由本人填写或口述后润色；卡片回写只更新第 4 节，保留个人思考。公开正文不存放发布清单、平台文案、推广标签、Git 命令或质检日志，状态统一在 Frontmatter 中使用 `draft | generated | published`。

Frontmatter 与 `site/src/content.config.ts` 对齐：`date`、`track`、`topic`、`type`、`secondaryTracks`、`summary`、`tags`、`status`；`week`、`duration`、`hasCards` 按需填写。`type` 支持 `study | paper | project | review | note`，新专题不需要修改专题枚举。

**笔记生成口令**：

```text
请按 plan/prompts/daily_learning_generator.md，先读取 plan/tracks.json，再对齐专题与当前进度，生成 YYYY-MM-DD 的学习笔记至 daily/YYYY-MM-DD-<topic-slug>.md；第 3、5 节保持留白。
```

**通用出图引擎与提交前检查**（仓库根目录执行，沿用现有 Python 环境）：

```powershell
python scripts/render_cards.py --help
python scripts/render_cards.py --spec output/cards-work/YYYY-MM-DD/spec.json --test
python scripts/render_cards.py --spec output/cards-work/YYYY-MM-DD/spec.json
node scripts/check_repo.mjs
$env:ASTRO_TELEMETRY_DISABLED='1'
npm --prefix site run build
```

规格包含 `date`、`track` 和 `cards`，每张卡片提供 `kind`、`title`、`body`。`body` 支持 `text`、`callout`、`math`、`code`、`table`、`svg` 块；具体字段见脚本 `--help`。测试必须加 `--test`：测试 PNG、HTML、拼图和验证 JSON 全部留在 `output/cards-work/`。正式模式先验证临时 PNG，再将合格图片复制到 `assets/cards/YYYY-MM/`。旧的带日期脚本仅保留为 Day 1 历史实现。

GitHub Actions 在构建前运行 `scripts/check_repo.mjs`，检查资产目录纯净、PNG 小于 500 KB、笔记卡片路径真实存在以及专题 JSON 合法。首页区分今日到期与未到期复习项，具体 +3d / +7d / +30d 更新规则见复习池。

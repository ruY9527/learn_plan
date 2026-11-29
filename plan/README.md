# `plan/` 目录使用指南

> 本目录存放 LearnLog 多专题学习体系的**顶层路线图、复习机制、标准笔记模板与 AI 出图提示词**。
> 所有文件均使用标准相对路径，可在本地与 GitHub 阅读；`PLAN.md` 与 `REVIEW_POOL.md` 同步渲染到在线博客的 `/plan/` 页面，模板与提示词供生成流程调用。

---

## 一、 文件清单与使用说明

| 文件路径 | 定位 | 什么时候用 & 怎么用 |
| :--- | :--- | :--- |
| [`tracks.json`](./tracks.json) | **专题与站点注册表** | 新增方向时维护 id、别名、dir 与主题配色；笔记和卡片共用同一来源。 |
| [`PLAN.md`](./PLAN.md) | **12 周双线总路线图** | **每周初 / 每日对照**：记录「2 周奠基 + `4+2+1` 周内分块」的详细任务、论文清单、代码里程碑与自媒体选题。每完成一项直接把 `[ ]` 改为 `[x]`，同步到博客的「学习计划」页。 |
| [`REVIEW_POOL.md`](./REVIEW_POOL.md) | **四轮复习难点池** | **每日晨间 & 每周周日**：记录仍模糊的公式、代码报错或概念（按 HSI-MSI 与 Agent 分区）。每周日登记难点、每月底集中清零并移入「已掌握归档」，顺手整理成月度干货合集发帖。 |
| [`templates/daily.md`](./templates/daily.md) | **每日学习笔记模板** | **每天开始学习前**：复制一份到根目录 `daily/YYYY-MM-DD-<topic-slug>.md`，按模板填写头部 Frontmatter（`date`、`track`、`secondaryTracks`、`type`、`topic`、`summary`、`tags`、`status`，`week` 可选）、当日理论/代码记录与费曼复盘，并预留「今日知识卡片预览」区。 |
| [`templates/weekly_review.md`](./templates/weekly_review.md) | **周日双线复盘模板** | **每周周日**：复制一份到 `daily/YYYY-MM-DD-<topic-slug>.md`（将 `track` 设为 `review`，`type` 设为 `review`），盘点本周 HSI-MSI 与 Agent 完成项、扫尾难点池并定下周 3 个核心目标。 |
| [`prompts/daily_learning_generator.md`](./prompts/daily_learning_generator.md) | **每日深度学习讲义提示词** | **每天开始学习前**：让 Codex / AI 对齐 `PLAN.md` 与 `REVIEW_POOL.md`，生成当日高密度理论与可运行代码笔记至 `daily/YYYY-MM-DD-<topic-slug>.md`，支持多轮局部精修。 |
| [`prompts/codex_note_to_cards.md`](./prompts/codex_note_to_cards.md) | **Codex 旗舰级 3:4 出图提示词（推荐）** | **每天学完定稿后**：直接发给 Codex，按规范渲染 5~6 张 `1080×1440` 高清 PNG 至 `assets/cards/YYYY-MM/`（中间产物自动隔离到 `output/cards-work/`），强制完成自动与视觉双层复检，干净回写今日笔记并在对话中输出发布文案与 Git 命令。 |
| [`prompts/note_to_cards.md`](./prompts/note_to_cards.md) | **通用版 AI 出图提示词** | 基础视觉规范备份，适合非 Codex 环境下参考。 |

---

## 二、 每日标准操作流程（SOP）

1. **晨间复习（15 min）**：打开在线博客或昨日卡片图复习一遍，抽查 [`REVIEW_POOL.md`](./REVIEW_POOL.md) 中 1~2 条历史难点。
2. **新建今日笔记**：复制 [`templates/daily.md`](./templates/daily.md) 为 `daily/YYYY-MM-DD-<topic-slug>.md`，对照 [`PLAN.md`](./PLAN.md) 推进今日任务。
3. **生成 3:4 知识卡片**：用 [`prompts/codex_note_to_cards.md`](./prompts/codex_note_to_cards.md) 处理今日笔记，将生成的图片按年月存放在 `assets/cards/YYYY-MM/YYYY-MM-DD_XX_功能.png`。
4. **回写与同步**：在 `daily/YYYY-MM-DD-<topic-slug>.md` 中使用相对路径 `../assets/cards/YYYY-MM/文件名.png` 插入图片，更新 `status: generated`，执行 `git push`。
5. **自动上线与发布**：GitHub Actions 自动将含卡片图片的今日笔记部署到 `github.io` 博客；人工快速核对图片后，手动发布至小红书与抖音图文。

---

## 三、 配合 Codex 一键出图调用示例

每天定稿 `daily/YYYY-MM-DD-<topic-slug>.md` 后，直接把下面对应口令发给 Codex（把路径替换为当天笔记即可）：

- **日常标准出图（推荐）**：
  ```text
  请严格按照 plan/prompts/codex_note_to_cards.md 执行，基于 daily/2026-11-29-<topic-slug>.md 生成今日 3:4 高清知识卡片，完成自检与笔记回写，并在对话中输出发布配套包。
  ```
- **附带特殊侧重（如嵌入实验图/强调公式）**：
  ```text
  请严格按照 plan/prompts/codex_note_to_cards.md 执行，基于 daily/2026-11-29-<topic-slug>.md 生成今日 3:4 知识卡片。特殊要求：重点突出 XXX 公式，并将 hsi_msi_fusion/assets/xxx.png 排入实验对比页。
  ```
- **单张局部返工微调**：
  ```text
  请仅修改今天已生成的第 02 张卡片（保留其余卡片不变），按以下要求调整并重渲染覆盖 assets/cards/2026-11/ 中对应 PNG：[写出具体调整点]，完成后复检尺寸与视觉无重叠。
  ```



## 四、 五节骨架与专题扩展

1. `## 1. 晨间复习（15 分钟）`：优先抽查复习池已到期项。
2. `## 2. 今日核心学习内容（原始记录）`：理论与代码分为 2.1、2.2，核心知识点用 H4，细分点用 H5。
3. `## 3. 费曼复盘`：默认留白，等待本人填写。
4. `## 4. 今日知识卡片预览`：正式 PNG 使用 `../assets/cards/YYYY-MM/文件名.png`；博客自动展示网格画廊，支持灯箱左右切图。
5. `## 5. 今日总结与思考`：保留「底层脉络收束」「延伸思考与联想」，默认留白，不被出图步骤覆盖。

状态仅保存在 Frontmatter 的 `status: draft | generated | published`。公开正文不接收平台文案、推广标签、Git 命令或质检日志。规范文件名为 `daily/YYYY-MM-DD-<topic-slug>.md`，同一天允许多篇不同主题。

新增专题先更新 [`tracks.json`](./tracks.json)，再将常青文档放到注册的 `dir`，数学与工具等扩展文档推荐放在根目录 `topics/`。专题入口是 `/topics/<track>/`，文档入口是 `/topics/<track>/<doc-slug>/`；笔记仍从 `/daily/` 进入，归档从 `/archive/` 进入。

## 五、 生成、渲染与质量门禁

```text
请严格按 plan/prompts/daily_learning_generator.md 执行，先读取 plan/tracks.json，生成今天的指定专题笔记，保留第 3、5 节留白。
```

笔记定稿后的 Codex 出图口令沿用上一节，通用脚本在仓库根目录运行：

```powershell
python scripts/render_cards.py --help
python scripts/render_cards.py --spec output/cards-work/YYYY-MM-DD/spec.json --test
node scripts/check_repo.mjs
$env:ASTRO_TELEMETRY_DISABLED='1'
npm --prefix site run build
```

`--test` 是最小规格验证模式，所有测试文件都写到 `output/cards-work/`。正式出图去掉 `--test`，规格字段、正文等效字数与可选浏览器配置详见脚本帮助；`spec.json` 的主专题配色自动从注册表获取。HTML、JSON、拼图始终不进入 `assets/cards/`。

每次复习在 [`REVIEW_POOL.md`](./REVIEW_POOL.md) 更新次数、上次日期与下次日期；新登记 +3d，第一次完成回顾后 +7d，之后 +30d。首页分别统计已到期和未来排期，不能只改状态而遗漏日期。

部署工作流会先运行 `node scripts/check_repo.mjs` 再构建；本地通过后再自行提交和推送。

# `plan/` 目录使用指南

> 本目录存放整个双线学习体系的**顶层路线图、复习机制、标准笔记模板与 AI 出图提示词**。  
> 所有文件均使用标准相对路径，既可在本地与 GitHub 直接阅读，也会自动同步渲染到在线博客（[https://ruY9527.github.io/learn_plan/](https://ruY9527.github.io/learn_plan/)）。

---

## 一、 文件清单与使用说明

| 文件路径 | 定位 | 什么时候用 & 怎么用 |
| :--- | :--- | :--- |
| [`PLAN.md`](./PLAN.md) | **12 周双线总路线图** | **每周初 / 每日对照**：记录「2 周奠基 + `4+2+1` 周内分块」的详细任务、论文清单、代码里程碑与自媒体选题。每完成一项直接把 `[ ]` 改为 `[x]`，同步到博客的「学习计划」页。 |
| [`REVIEW_POOL.md`](./REVIEW_POOL.md) | **四轮复习难点池** | **每日晨间 & 每周周日**：记录仍模糊的公式、代码报错或概念（按 HSI-MSI 与 Agent 分区）。每周日登记难点、每月底集中清零并移入「已掌握归档」，顺手整理成月度干货合集发帖。 |
| [`templates/daily.md`](./templates/daily.md) | **每日学习笔记模板** | **每天开始学习前**：复制一份到根目录 `daily/YYYY-MM-DD.md`，按模板填写头部 Frontmatter（`date`、`week`、`track`、`topic`、`summary`、`tags`）、当日理论/代码记录与费曼复盘，并预留「今日知识卡片预览」区。 |
| [`templates/weekly_review.md`](./templates/weekly_review.md) | **周日双线复盘模板** | **每周周日**：复制一份到 `daily/YYYY-MM-DD.md`（将 `track` 设为 `Review`），盘点本周 HSI-MSI 与 Agent 完成项、扫尾难点池并定下周 3 个核心目标。 |
| [`prompts/note_to_cards.md`](./prompts/note_to_cards.md) | **AI 笔记转 3:4 卡片提示词** | **每天学完后（收尾阶段）**：将本提示词与当日 `daily/YYYY-MM-DD.md` 一起发给 Codex / AI，按规范生成 5~6 张 `1080×1440` 高颜值卡片至 `assets/cards/YYYY-MM/`，自动回写相对路径到今日笔记，并产出小红书/抖音发布文案。 |

---

## 二、 每日标准操作流程（SOP）

1. **晨间复习（15 min）**：打开在线博客或昨日卡片图复习一遍，抽查 [`REVIEW_POOL.md`](./REVIEW_POOL.md) 中 1~2 条历史难点。
2. **新建今日笔记**：复制 [`templates/daily.md`](./templates/daily.md) 为 `daily/YYYY-MM-DD.md`，对照 [`PLAN.md`](./PLAN.md) 推进今日任务。
3. **生成 3:4 知识卡片**：用 [`prompts/note_to_cards.md`](./prompts/note_to_cards.md) 处理今日笔记，将生成的图片按年月存放在 `assets/cards/YYYY-MM/YYYY-MM-DD_XX_功能.png`。
4. **回写与同步**：在 `daily/YYYY-MM-DD.md` 中使用相对路径 `../assets/cards/YYYY-MM/文件名.png` 插入图片，更新 `status: generated`，执行 `git push`。
5. **自动上线与发布**：GitHub Actions 自动将含卡片图片的今日笔记部署到 `github.io` 博客；人工快速核对图片后，手动发布至小红书与抖音图文。

---

## 三、 配合 Codex / AI 一键出图调用示例

每天写完 `daily/YYYY-MM-DD.md` 后，可以直接把下面这句话发给 Codex 或当前 AI 助手（把日期换成当天即可）：

```text
请严格按照 plan/prompts/note_to_cards.md 中的提示词规范，基于 daily/2026-11-28.md 的学习内容生成 5~6 张 1080x1440 的 3:4 高清知识卡片，按年月保存至 assets/cards/2026-11/（命名格式 YYYY-MM-DD_XX_功能.png），回写相对路径到 daily/2026-11-28.md，并输出小红书/抖音发布文案与标签。
```


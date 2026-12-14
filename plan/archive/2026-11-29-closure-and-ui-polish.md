# LearnLog 全流程闭环与 UI 细节优化清单（2026-11-29）

> **排查日期**：2026-11-29  
> **目标**：补齐升级为「个人长期多专题学习站（LearnLog）」后剩余的 **5 处流程闭环断层** 与 **5 处 UI/交互体验细节**，让日常“写笔记 → 出卡片 → 博客展示 → 自动部署 → 复习回顾”全链路零摩擦闭环。

---

## 一、 第一批：UI 与阅读体验收口（高感知、立即可见）

### 1.1 `## 4. 今日知识卡片预览` 升级为响应式网格画廊
- **现状问题**：当前文章正文中的 6 张 3:4 知识卡片呈单列竖直堆叠，桌面端阅读需要连续滚动 5~6 屏才能看到 `## 5. 今日总结与思考`。
- **改造方案**：
  - 在 `site/src/layouts/BaseLayout.astro` 的前端增强脚本（或 `DocView.astro`）中，自动识别文章内紧邻 `## 4. 今日知识卡片预览` 区域下的连续卡片图片及其斜体图注，将其包裹为响应式网格容器（`.card-gallery`）；
  - 在 `site/src/styles/global.css` 中为 `.card-gallery` 配置响应式网格：桌面端 `3 列`、平板 `2 列`、手机端 `2 列`，每张卡片保持 `3:4` 比例圆角卡片样式 + 柔和悬停微浮效果 + 底部极简图注；
  - 点击任意卡片继续无缝触发已有的全屏左右切图灯箱（Lightbox）。
- **验收标准**：打开 Day 1 文章页，6 张 3:4 卡片在桌面端整齐排为 2 行 × 3 列，不再拉长正文；点击任意卡片可放大并支持键盘 `← / →` 切换。

### 1.2 补齐正文 `.prose-academic h5` 排版与锚点偏移
- **现状问题**：`site/src/styles/global.css` 仅定义了 `h1~h4`，漏掉了 `h5`。目前 H2~H5 目录支持点击跳转到 H5（如 `##### 4.1 空间退化模型`），但正文 H5 既无清晰字号/加粗层次，又缺少 `scroll-margin-top: 5.5rem`，跳转后标题会被顶部 Sticky Header 遮挡。
- **改造方案**：在 `site/src/styles/global.css` 为 `.prose-academic h5` 补齐 `color: var(--text-primary)`、`font-size: 0.9375rem`、`font-weight: 600`、`margin-top: 1.1rem`、`margin-bottom: 0.4rem` 与 `scroll-margin-top: 5.5rem`。
- **验收标准**：在 Day 1 文章页点击目录中的任意 H5 节点，正文标题完整露出不被导航栏遮挡且视觉层级清晰。

### 1.3 长文章增加「一键返回顶部」快捷按钮
- **现状问题**：长篇笔记（如 Day 2 共 480 行）读到底部时缺少一键回顶部入口。
- **改造方案**：在 `DocView.astro`（桌面端右侧目录底栏，或桌面端右下角）增加一个极简「↑ 顶部」按钮（滚动超过 400px 时显示，点击平滑滚动到页面顶部，不与移动端左下/右下目录 FAB 冲突）。
- **验收标准**：滚动到文章中下部时出现返回顶部入口，点击平滑回到页首。

### 1.4 首页热力图补齐月份与星期刻度
- **现状问题**：`site/src/components/Heatmap.astro` 当前仅有 26 周格子，缺少时间坐标刻度。
- **改造方案**：
  - 在热力图格子上方增加月份刻度行（当某列周首跨入新月份时显示如 `11月`、`12月`、`1月`）；
  - 在格子左侧增加极简星期标签列（`一 / 三 / 五`）；
  - 保持明暗双主题与移动端横向滚动不错位。
- **验收标准**：首页热力图清晰展示月份与星期刻度，格子与月份列对齐。

### 1.5 宽屏目录微调 & 明暗主题切换时 Mermaid 同步
- **现状问题**：
  - 当目录某一条同时命中多个内容微标签（`∑ / </> / ⊞`）时，在 `280px` 宽度下标题略挤；
  - `BaseLayout.astro` 切换明暗主题时，页面已渲染的 Mermaid 流程图不会实时切主题。
- **改造方案**：
  - 在 `DocView.astro` 中于 `2xl` 超宽屏将右侧栏微调至 `300px`（`xl:grid-cols-[minmax(0,1fr)_280px] 2xl:grid-cols-[minmax(0,1fr)_300px]`），同步更新 `daily/[...slug].astro` 底部上下篇导航对齐宽度；
  - 在 `BaseLayout.astro` 中为 Mermaid 原始代码保留 `data-mermaid-source`，点击明暗主题切换按钮时若页面存在 `.mermaid` 节点，自动按新主题重渲染。
- **验收标准**：宽屏目录更舒展；含 Mermaid 图的页面切换明暗模式后流程图主题实时同步。

---

## 二、 第二批：全流程逻辑彻底闭环

### 2.1 AI 提示词全面对齐 `plan/tracks.json` 多专题体系
- **现状问题**：
  - `plan/prompts/daily_learning_generator.md` 仍写着 `track: HSI-MSI # 仅限：HSI-MSI | Agent | Review`，未提及 `plan/tracks.json`、`type`、`secondaryTracks`，且末尾仍引用旧的 `plan/prompts/note_to_cards.md`；
  - `plan/prompts/codex_note_to_cards.md` 仍只硬编码了 3 套配色，未约定从 `plan/tracks.json` 读取任意专题配色。
- **改造方案**：
  - 更新 `plan/prompts/daily_learning_generator.md`：上下文对齐第一步先读 `plan/tracks.json`；Frontmatter 对齐 Schema v2（`track` 支持所有注册专题 ID、`secondaryTracks`、`type`）；内容深度标准补充「通用工程/数学/工具/随笔专题（`dl-math` / `research-craft` / `misc`）」的通用高质量写作要求；收尾指引统一指向 `plan/prompts/codex_note_to_cards.md`；
  - 更新 `plan/prompts/codex_note_to_cards.md`：配色规则改为**优先读取 `plan/tracks.json` 对应专题的 `theme.gradient` 与 `theme.tint`**（未注册专题自动回退默认 `slate` 学术灰蓝），页脚品牌统一为 `LearnLog · 个人科研与工程成长日志`。
- **验收标准**：两份提示词均与 `plan/tracks.json` 及 Schema v2 100% 一致，支持任意新专题生成笔记与出图。

### 2.2 卡片渲染脚本通用化：`scripts/render_cards.py`
- **现状问题**：`scripts/render_cards_2026_11_28.py` 硬编码了 Day 1 日期、文案、6 张卡片、Windows 字体路径与本机 Playwright Chromium 绝对路径，无法复用于每天日更。
- **改造方案**：
  - 新增通用渲染引擎 `scripts/render_cards.py`（保留 `render_cards_2026_11_28.py` 或标注为历史脚本），支持 CLI 参数：`python scripts/render_cards.py --spec output/cards-work/YYYY-MM-DD/spec.json`；
  - 自动读取 `plan/tracks.json` 匹配专题渐变色与浅底色；
  - 动态探测系统字体与 Playwright 浏览器（优先 Playwright 默认自带 Chromium，不写死 `Administrator` 路径）；
  - 中间 HTML、缩略拼图 `contact-sheet.png` 与 `validation.json` 全部输出到 `output/cards-work/YYYY-MM-DD/`，仅将最终 PNG 输出到 `assets/cards/YYYY-MM/`；
  - 升级 `scripts/capture_cards.cjs` 的字数统计为**中英文等效字数**（汉字 + 英文词），并补充文本盒重叠检测与单图 `< 500 KB` 校验。
- **验收标准**：通用脚本可通过 `--help` 与一个最小示例 `spec.json` 跑通，且不硬编码本机用户名与日期。

### 2.3 顶层文档与新版 `LearnLog` 站点同步
- **现状问题**：根目录 `README.md` 与 `plan/README.md` 仍使用旧品牌 `LearnPlan · 双线科研`、旧文件名 `daily/YYYY-MM-DD.md`，未说明 `plan/tracks.json`、`topics/` 与 5 节笔记新结构。
- **改造方案**：更新根目录 `README.md` 与 `plan/README.md`，准确反映 `LearnLog` 多专题定位、目录结构（含 `plan/tracks.json` 与 `topics/`）、每日 5 节笔记骨架以及最新的 Codex 笔记生成与出图口令。
- **验收标准**：两份 README 描述与当前仓库真实目录、路由和提示词完全一致。

### 2.4 复习池补齐到期机制 & 补全 Day 1 第 5 节
- **现状问题**：
  - `plan/REVIEW_POOL.md` 缺少 `上次复习` 与 `下次复习` 列，首页提醒无法区分“今日到期”与“未到期”；
  - `daily/2026-11-28-hsi-msi-degradation.md` 末尾 `## 5. 今日总结与思考` 目前为空。
- **改造方案**：
  - 在 `plan/REVIEW_POOL.md` 表格中增加 `上次复习`、`下次复习` 列（按 `+3d / +7d / +30d` 约定），并更新 `site/src/utils/helpers.ts` 中的 `countPendingReviewItems()` 支持统计待复习/到期项；
  - 严格基于 Day 1 已有内容，为 `daily/2026-11-28-hsi-msi-degradation.md` 补全精炼的 `## 5. 今日总结与思考`（底层脉络收束 + 延伸思考与联想）。
- **验收标准**：`REVIEW_POOL.md` 表格结构清晰可读，Day 1 笔记第 5 节饱满无空话。

### 2.5 GitHub Actions 部署前增加质量门禁
- **现状问题**：`.github/workflows/deploy.yml` 仅执行 `npm run build`，缺少资产与链接校验。
- **改造方案**：在 `deploy.yml` 的 `Build Astro static site` 之前增加一个轻量的 Node 校验脚本（如 `scripts/check_repo.mjs`），自动检查：
  1. `assets/cards/` 目录下不存在 `*.html` 或 `.capture-metrics.json` 等临时文件；
  2. `assets/cards/` 下所有 `.png` 单张体积 `< 500 KB`；
  3. `daily/` 下所有文章引用的 `../assets/cards/...` 图片文件均真实存在；
  4. `plan/tracks.json` JSON 语法合法。
- **验收标准**：本地运行 `node scripts/check_repo.mjs` 通过（退出码 0），并已接入 `.github/workflows/deploy.yml`。

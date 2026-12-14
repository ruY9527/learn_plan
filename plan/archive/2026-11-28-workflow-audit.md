# LearnPlan 全流程与逻辑深度审计报告（2026-11-28）

> **审计日期**：2026-11-28  
> **审计范围**：顶层规划与复习机制（`plan/`）、每日学习记录（`daily/`）、3:4 知识卡片渲染流水线（`scripts/` & `assets/cards/`）、Astro 博客站点（`site/`）与 GitHub Actions 部署（`.github/workflows/deploy.yml`）。

---

## 总体结论

**整体架构思路非常清晰，且 Day 1 的端到端链路已经跑通，但距离“84 天长期稳定、低摩擦日更”还不完善。**

目前全流程中存在 **2 个会直接触发线上故障/构建崩溃的 P0 级硬 Bug**、**多项跨文档规范冲突与工程不可复用问题（P1）**，以及 **博客体验与知识管理闭环的若干漏洞（P2）**。下面先梳理现有全流程，再按模块逐一拆解缺陷并给出修复路线图。

---

## 一、 当前全流程全景梳理

```text
[阶段 0：规划底座]  plan/PLAN.md + plan/REVIEW_POOL.md + 两方向 README.md
        │
        ▼
[阶段 1：每日学习与精修]  plan/prompts/daily_learning_generator.md + plan/templates/daily.md
        │                 ──► 产出 daily/YYYY-MM-DD-<slug>.md
        ▼
[阶段 2：笔记转 3:4 卡片]  plan/prompts/note_to_cards.md + scripts/render_cards_*.py + scripts/capture_cards.cjs
        │                 ──► 产出 assets/cards/YYYY-MM/*.png (+ *_cards.html)
        │                 ──► 回写 daily/*.md（卡片预览 + 发布文案 + status: generated）
        ▼
[阶段 3：博客自动部署]  git push ──► .github/workflows/deploy.yml ──► Astro (site/) 构建上线 github.io
        │
        ▼
[阶段 4：自媒体与复盘]  手动发小红书/抖音 ──► 周日 weekly_review.md ──► 维护 REVIEW_POOL.md & PLAN.md
```

---

## 二、 存在的缺陷详细列举与分析

> 优先级标注：
> - **`[P0]`**：会直接导致构建失败或线上死链；
> - **`[P1]`**：会导致后续日更频繁踩坑、仓库体积膨胀或核心功能失效；
> - **`[P2]`**：影响长期可维护性、统计准确性与阅读体验。

---

### 模块 A：流程闭环与跨文档规范冲突

1. **`[P0]` 周日复盘模板缺少必填字段，放入 `daily/` 会直接导致 Astro 构建崩溃**
   - `site/src/content.config.ts`（L6-L14）中 `daily` 集合要求 `topic: z.string()` 为**必填项**。
   - 但 [`plan/templates/weekly_review.md`](./templates/weekly_review.md)（L1-L5）的 Frontmatter 仅有 `date`、`week`、`track: Review`，**缺少 `topic`**（以及 `summary`、`tags`、`status`）。
   - 而 [`plan/README.md`](./README.md)（L15）指示周日直接将该模板复制到 `daily/`。一旦照做，本地构建和 GitHub Actions 部署都会因 Zod 校验失败直接报错中断。

2. **`[P1]` 全仓库对每日笔记的命名规范严重冲突（无 slug vs 带 slug）**
   - **带 slug 规范**（`daily/YYYY-MM-DD-<topic-slug>.md`）：见 [`plan/prompts/daily_learning_generator.md`](./prompts/daily_learning_generator.md)（L32）、[`plan/PLAN.md`](./PLAN.md)（L15），以及实际已生成的 [`daily/2026-11-28-hsi-msi-degradation.md`](../daily/2026-11-28-hsi-msi-degradation.md)。
   - **无 slug 规范**（`daily/YYYY-MM-DD.md`）：见根目录 [`README.md`](../README.md)（L14）、[`plan/README.md`](./README.md)（L14-L35）、[`plan/prompts/note_to_cards.md`](./prompts/note_to_cards.md)（L3）和 [`ai_agent/README.md`](../ai_agent/README.md)（L66）。
   - **后果**：后续按 `plan/README.md` 的快捷口令调用 AI 出图时，AI 会找不到 `daily/YYYY-MM-DD.md`，或创建出两套命名风格混杂的文件。

3. **`[P1]` 卡片存放目录规范未统一**
   - [`plan/PLAN.md`](./PLAN.md)（L16）仍写着产出物路径为 `output/YYYY-MM-DD/*.png`；
   - 而 [`.gitignore`](../.gitignore)（L30）忽略了 `output/*`，[`plan/prompts/note_to_cards.md`](./prompts/note_to_cards.md)（L50-L51）也明确禁止输出到 `output/`、要求放入 `assets/cards/YYYY-MM/`。

4. **`[P1]` `daily_learning_generator.md` 游离于主流程文档之外，且章节号与模板错位**
   - 根目录 [`README.md`](../README.md)（L57-L64）和 [`plan/README.md`](./README.md)（L10-L27）均未收录 [`plan/prompts/daily_learning_generator.md`](./prompts/daily_learning_generator.md)，SOP 仍停留在“手动复制模板”。
   - `daily_learning_generator.md`（L54）定义的骨架是 `## 4. 平台发布记录`（漏掉了卡片预览节），而 [`plan/templates/daily.md`](./templates/daily.md)（L40-L44）是 `## 4. 今日知识卡片预览` + `## 5. 平台发布记录`。配合 `note_to_cards.md`（L63）回写时，容易出现两个 `## 4.`。
   - Day 1 笔记 [`daily/2026-11-28-hsi-msi-degradation.md`](../daily/2026-11-28-hsi-msi-degradation.md)（L1-L7）实际也漏写了 `summary` 和 `tags`，导致首页卡片摘要退化为硬截断正文（把“启动 Day 1…”当成了文章摘要）。

5. **`[P2]` 公开博客正文混入了内部运维/开发信息**
   - [`daily/2026-11-28-hsi-msi-degradation.md`](../daily/2026-11-28-hsi-msi-degradation.md)（L344-L361）把 `git add / commit / push` 命令、小红书备选标题和脚本质检清单（如“Astro 临时输出目录构建通过”）全部写进了公开文章末尾，会直接暴露在在线博客页面中。

---

### 模块 B：3:4 知识卡片渲染与质检流水线

1. **`[P1]` `2026-11-28_cards.html`（1.79 MB）放入了 Git 资产目录，长期会导致仓库严重膨胀**
   - [`scripts/render_cards_2026_11_28.py`](../scripts/render_cards_2026_11_28.py)（L230-L247）把 `katex.min.css` 中的全部字体（`.woff2` + `.woff` + `.ttf` 三套格式全量 base64 内联）打包进 HTML，导致单个 `assets/cards/2026-11/2026-11-28_cards.html` 高达 **1.79 MB**（比 6 张 PNG 总和还大 2.2 倍），且在 Day 1 笔记（L349）中建议一并 `git add`。
   - **后果**：84 天下来仅无用的中间 HTML 就会产生 **~150 MB** 的 Git 历史体积，而博客和发帖根本不需要它。中间 HTML 应留在被 `.gitignore` 忽略的 `output/` 目录。

2. **`[P1]` 渲染脚本完全硬编码，无法直接复用为每日通用工具**
   - [`scripts/render_cards_2026_11_28.py`](../scripts/render_cards_2026_11_28.py) 将日期、输出目录、6 张卡片的文案与 SVG、总页数（写死 `range(1, 7)` 与 `06`）、徽章文字（`HSI-MSI 科研打卡`）和主题色全部硬编码在脚本中。
   - **缺失能力**：未实现 [`plan/prompts/note_to_cards.md`](./prompts/note_to_cards.md)（L25-L28）要求的 **AI Agent（翡翠绿）** 与 **Review（琥珀金）** 两套主题色；也没有做“通用渲染引擎（读取 JSON/YAML 分镜配置）+ 模板化布局”的解耦，否则 84 天会产生 84 份重复脚本。

3. **`[P1]` 强耦合本机绝对路径与隐式双运行时依赖**
   - 字体路径硬编码 Windows 系统目录：`C:/Windows/Fonts/msyh.ttc` / `msyhbd.ttc`（`scripts/render_cards_2026_11_28.py` L237-L238）。
   - Chromium 路径硬编码了特定用户名与版本号：`C:/Users/Administrator/AppData/Local/ms-playwright/chromium_headless_shell-1234/...`（`scripts/render_cards_2026_11_28.py` L268），升级 Playwright 或换机即崩。
   - 同时依赖 Python（`numpy`, `fontTools`, `Pillow`, `playwright`）+ Node.js + `site/node_modules/katex`，但根目录没有任何 `requirements.txt` / `pyproject.toml` 声明 Python 依赖。

4. **`[P1]` 自动质检逻辑存在明显盲区**
   - **字数统计只数汉字**：[`scripts/capture_cards.cjs`](../scripts/capture_cards.cjs)（L28）仅匹配 `[\u3400-\u9fff]`，未来写 AI Agent 方向（大量英文术语如 `Tool Calling`、`MCP`、`LangGraph`）时，极易出现“实际很满但汉字不足 70 报错”或“英文撑爆但汉字合规”的误判。
   - **未检测元素重叠与顶部越界**：`scripts/capture_cards.cjs`（L36-L46）采集了 `text_boxes`，但 Python 端从未校验文本框之间是否重叠；`overflows` 也只查了左/右/底，未查是否撞到 `header`。
   - **临时文件污染风险**：`scripts/capture_cards.cjs`（L53）把 `.capture-metrics.json` 临时写进公开目录 `assets/cards/YYYY-MM/`，若脚本异常中断会残留隐藏文件。

5. **`[P2]` 平台分发未自动化且缺少安全区差异适配**
   - 抖音图文右侧有较宽的点赞/收藏/评论悬浮栏，小红书底部有标题栏，目前只有统一 `70px` 四周安全边距；且发布步骤仍为纯手工，未衔接草稿箱自动化能力。

---

### 模块 C：Astro 静态博客（`site/`）与部署层

1. **`[P0]` Markdown 内部的相对文档链接在博客中会全部变成 404 死链**
   - [`plan/PLAN.md`](./PLAN.md)（L6）、[`hsi_msi_fusion/README.md`](../hsi_msi_fusion/README.md)（L5）、[`ai_agent/README.md`](../ai_agent/README.md)（L5）中大量使用了 `../plan/PLAN.md`、`./REVIEW_POOL.md`、`../hsi_msi_fusion/README.md` 等 GitHub 相对链接。
   - 但 [`site/astro.config.mjs`](../site/astro.config.mjs) 没有配置 remark/rehype 链接重写插件，博客渲染后会原样输出这些 `.md` 路径，点击全部 **404**。

2. **`[P1]` 全站搜索存在“1500 字截断”和未转义 HTML 的缺陷**
   - [`site/src/pages/search-index.json.ts`](../site/src/pages/search-index.json.ts)（L19）只截取了正文前 **1500 字符**（`d.body.slice(0, 1500)`）。像 Day 1 笔记超过 1 万字，后面 85% 的公式、代码、避坑点和费曼复盘**完全搜不到**。
   - [`site/src/layouts/BaseLayout.astro`](../site/src/layouts/BaseLayout.astro)（L267-L279）直接用 `innerHTML` 拼接 `item.title` 与 `item.excerpt` 且未做 HTML 转义，若标题/摘要含 `<`、`>`（如代码泛型或不等式），会破坏搜索弹窗 DOM。

3. **`[P1]` `plan.astro` 双 `<DocView>` 导致阅读进度条失效，且搜索无法直达复习池 Tab**
   - [`site/src/pages/plan.astro`](../site/src/pages/plan.astro)（L33-L62）在同一页面渲染了两个 `<DocView>`，导致页面出现**重复的 `id="read-progress"`** 和两个重复的 `scroll` 监听器；切换到「难点与四轮复习池」Tab 时，第一个 `read-progress` 随 `panel-plan` 一起被 `hidden` 隐藏，**阅读进度条彻底消失**。
   - `site/src/pages/search-index.json.ts`（L38）将 `PLAN.md` 和 `REVIEW_POOL.md` 都指向 `/plan`，而 `plan.astro`（L64-L88）不支持通过 URL hash（如 `/plan#review`）自动切换 Tab。

4. **`[P1]` 空白模板 `paper_template.md` 被误当作正式论文笔记上线**
   - [`site/src/content.config.ts`](../site/src/content.config.ts)（L19）使用 `papers/*.md` 匹配所有文件，导致 [`hsi_msi_fusion/papers/paper_template.md`](../hsi_msi_fusion/papers/paper_template.md) 会直接渲染在 `/hsi-msi` 列表页并进入全站搜索。

5. **`[P1]` Prompt 要求写 Mermaid 流程图，但博客未集成 Mermaid 渲染**
   - [`plan/prompts/daily_learning_generator.md`](./prompts/daily_learning_generator.md)（L74）明确建议 Agent 笔记用 Mermaid 展示交互流程，但 [`site/package.json`](../site/package.json) 和 [`site/astro.config.mjs`](../site/astro.config.mjs) 未引入任何 Mermaid 插件，届时只会渲染为原始代码块。

6. **`[P2]` 统计口径、时区与展示细节缺陷**
   - **热力图与进度计数**：[`site/src/components/Heatmap.astro`](../site/src/components/Heatmap.astro)（L17-L22）写死了 `startDate = '2026-11-28'` 且按 `dateStr` 做 Map 映射（同日两篇笔记会静默覆盖前一篇；超过 84 天不显示）；[`site/src/pages/index.astro`](../site/src/pages/index.astro)（L11-L14）的“双线打卡分布”漏掉了 `Review` 计数，会出现 `HSI-MSI + Agent < 总天数` 的视觉困惑。
   - **时区偏移隐患**：[`site/src/utils/helpers.ts`](../site/src/utils/helpers.ts)（L7-L13）对 YAML 解析出的 UTC 零点 `Date` 对象调用了本地时区的 `getFullYear()/getMonth()/getDate()`，在负时区环境构建会导致日期往前偏 1 天。
   - **双 H1 与 Tags 闲置**：[`site/src/pages/daily/[...slug].astro`](../site/src/pages/daily/%5B...slug%5D.astro)（L27-L38）中 `DocView` 头部渲染一个 `<h1>`（`topic`），正文又自带一个 `# YYYY-MM-DD｜今日学习记录`（H1）；Frontmatter 定义的 `tags` 在列表页和详情页均未展示，也无 `404.astro` 页面。

---

### 模块 D：科研知识管理与工程运维层

1. **`[P1]` `daily/` 与专题目录（`hsi_msi_fusion/papers/`、`ai_agent/notes/`）存在“双源割裂”**
   - 整个 SOP 和两个 Prompt 都没有规定：**精读一篇论文或整理一份 Agent 协议笔记时，应该写在 `daily/` 还是专题目录？两者如何引用去重？**
   - 如果两边都写，维护成本翻倍极易断更；如果只写 `daily/`，专题目录会长期空置，且 Week 5 搭建 RAG 科研记忆库时知识结构松散。

2. **`[P2]` 3-7-30 四轮复习池缺乏“到期触发”机制**
   - [`plan/REVIEW_POOL.md`](./REVIEW_POOL.md)（L13-L15）只有 `登记日期`、`复习次数`、`状态`，缺少 `上次复习日期` 和 `下次应复习日期`（+3d / +7d / +30d），也没有规定复习满几次自动迁入“已掌握归档”，实际运行中会退化为随缘抽查。

3. **`[P2]` 状态同步全靠人工记忆 + 缺少 CI 质量门禁 + 本地 Git 权限报错**
   - 每日结束后需手动同步 4 处状态（`daily` 的 `status: published`、底部发布清单、`PLAN.md` 勾选框、`REVIEW_POOL.md`），缺少统一的“收尾检查/状态更新”机制。
   - [`.github/workflows/deploy.yml`](../.github/workflows/deploy.yml) 只跑了 `npm run build`，未做图片死链/体积校验、Frontmatter 校验或 `daily` 内嵌示例代码校验。
   - 当前本地仓库触发了 Git 安全校验报错（`fatal: detected dubious ownership in repository at 'E:/thesis-code/gemini_env/learn_plan'`），需先执行 `git config --global --add safe.directory E:/thesis-code/gemini_env/learn_plan`，否则后续任何自动化 `git` 操作都会失败。

---

## 三、 建议的修复优先级路线图

### 第一批（立刻修 P0 + 规范统一）
- [ ] 修复 `plan/templates/weekly_review.md` 的 Frontmatter 必填字段（补齐 `topic`、`summary`、`tags`、`status`）。
- [ ] 在 `site/astro.config.mjs` 中增加自定义 remark 插件，把仓库内相对 `.md` 链接自动重写为博客路由。
- [ ] 统一全仓库文档的命名规范（全部对齐 `daily/YYYY-MM-DD-<slug>.md` 与 `assets/cards/YYYY-MM/`），并将 `plan/prompts/daily_learning_generator.md` 正式纳入总 SOP，同时统一 `## 4.` / `## 5.` 章节编号。

### 第二批（工程化升级 P1）
- [ ] 把 `scripts/render_cards_2026_11_28.py` 重构为**通用卡片渲染引擎**（支持 CLI 参数 + JSON 分镜输入 + 三套方向主题色 + 动态浏览器/字体探测 + 中英文等效字数与重叠检测），并将中间 `*_cards.html` 移回 `output/`、从 `assets/cards/` 移除 1.79 MB HTML，补充 `requirements.txt`。
- [ ] 修复博客：`plan.astro` 阅读进度条与 `#review` hash 路由、全站搜索全文索引与 XSS 转义、排除 `paper_template.md`、补齐 Mermaid 流程图渲染支持。

### 第三批（体验与闭环打磨 P2）
- [ ] 明确 `daily/` 与 `hsi_msi_fusion/papers/`、`ai_agent/notes/` 的分工约定（例如：专题目录放深度沉淀，`daily/` 做当日日志与卡片汇总并链接专题）。
- [ ] 给 `plan/REVIEW_POOL.md` 补齐“上次复习日期 / 下次应复习日期”列与归档判定规则。
- [ ] 博客补齐 `tags` 展示、首页 `Review` 统计、`404.astro` 与时区安全的日期格式化，并分离公开正文与内部运维命令。
- [ ] 配置本机 `git safe.directory`，并在 GitHub Actions 中补充基础校验门禁。

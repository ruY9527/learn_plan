# BaoyLab 品牌命名与全站文案升级方案（2026-11-29）

> **日期**：2026-11-29  
> **目标**：将原站点品牌 `LearnLog · 个人科研与工程长期成长系统` 升级为更具个人辨识度、兼顾学术深度与工程质感的 **`BaoyLab · 科研探索与工程构建日志`**，并将品牌标识（Logo 缩写、页眉页脚、卡片渲染脚本、提示词与文档）统一收敛到 `plan/tracks.json` 单一数据源。

---

## 一、 品牌升级定稿

### 1.1 默认执行方案（推荐）

| 字段 / 位置 | 升级前 | 升级后 | 说明 |
| --- | --- | --- | --- |
| **站点主名称** (`site.name`) | `LearnLog` | **`BaoyLab`** | 融入个人标识 `Baoy`，`Lab` 天然兼顾「科研实验」与「工程构建」双重语境，简洁有辨识度 |
| **Logo 徽标缩写** (`site.badge`) | 硬编码 `LL` | **`BY`** | 改为从 `plan/tracks.json` 读取，取代 `BaseLayout.astro` 中的硬编码 `LL` |
| **站点副标题** (`site.subtitle`) | `个人科研与工程长期成长系统` | **`科研探索与工程构建日志`** | 去掉略显生硬的「个人…系统」表述，节奏利落，适配导航栏、`<title>` 与知识卡片页脚 |
| **站点简介** (`site.description`) | `记录科研深耕、AI 工程、数学基础、论文写作与跨界探索的长期个人学习与知识沉淀站。` | **`Baoy 的长期知识花园：以费曼输出沉淀科研思考、AI 工程实践、数学直觉与跨界探索。`** | 更具个人色彩与叙事感，同时覆盖所有专题方向 |
| **作者标识** (`site.author`) | `ruY9527` | **`baoy`** | 与个人品牌统一（保留 `repoUrl` 不变，不影响 GitHub 链接） |
| **首页主标题** (`index.astro` Hero `<h1>`) | `以费曼输出倒逼深度思考的` / `个人长期学习与知识沉淀库` | `以费曼输出倒逼深度思考` / **`Baoy 的科研与工程知识花园`** | 与新品牌和简介形成首尾呼应 |
| **知识卡片页脚** (`render_cards.py`) | 硬编码 `LearnLog · 个人科研与工程成长日志` | **动态读取 `plan/tracks.json`**，默认呈现 **`BaoyLab · 科研探索与工程构建日志`** | 后续改名无需再改脚本 |

> **提示（如需微调名字）**：若希望更偏「日常日志」感，可将主名称替换为 `BaoyLog`（徽标 `BL`）；若希望更偏「个人数字花园」感，可替换为 `Baoy's Lab` 或 `BaoySpace`。未特别指定时，**严格按上表 `BaoyLab` 方案执行**。

---

## 二、 逐文件改造清单

### 2.1 单一数据源：`plan/tracks.json`
- 更新 `site` 对象为：
  ```json
  "site": {
    "name": "BaoyLab",
    "badge": "BY",
    "subtitle": "科研探索与工程构建日志",
    "description": "Baoy 的长期知识花园：以费曼输出沉淀科研思考、AI 工程实践、数学直觉与跨界探索。",
    "author": "baoy",
    "repoUrl": "https://github.com/ruY9527/learn_plan",
    "startDate": "2026-11-28"
  }
  ```
- **保持不变**：`repoUrl`、`startDate` 以及 `tracks` 数组全部字段。

### 2.2 前端配置与页面：`site/src/`
1. **`site/src/config/tracks.ts`**
   - 在 `SiteConfig` 接口中新增可选字段：`badge?: string;`。
2. **`site/src/layouts/BaseLayout.astro`**
   - 将导航栏左侧品牌徽标中硬编码的 `LL` 替换为 `{SITE_CONFIG.badge ?? 'BY'}`。
   - 确认 `<title>`、Header 品牌名/副标题、Footer 均继续通过 `SITE_CONFIG.name` 与 `SITE_CONFIG.subtitle` 渲染。
3. **`site/src/pages/index.astro`**
   - 将 Hero 区域 `<h1>` 更新为：
     - 第一行：`以费曼输出倒逼深度思考`
     - 渐变高亮行：`Baoy 的科研与工程知识花园`

### 2.3 知识卡片渲染脚本：`scripts/render_cards.py`
- 改造 `prepare_html()`，直接从已加载的 `plan/tracks.json` 中读取 `site.name` 与 `site.subtitle`（若缺失则回退为 `BaoyLab` 与 `科研探索与工程构建日志`）：
  - 卡片 `<footer>` 改为：`{site_name} · {site_subtitle}`（即 `BaoyLab · 科研探索与工程构建日志`）。
  - HTML `<title>` 改为：`{spec["date"]} · {site_name}`。
- 确保不破坏现有 CLI 参数、字体检测、KaTeX 渲染与校验逻辑。

### 2.4 提示词与顶层文档同步
1. **`README.md`**
   - 顶行标题更新为 `# BaoyLab · 科研探索与工程构建日志`。
   - 将文中对品牌名 `LearnLog` 的引用同步为 `BaoyLab`（保留仓库路径 `learn_plan` 与命令不变）。
2. **`plan/README.md`**
   - 将文中 `LearnLog` 同步为 `BaoyLab`。
3. **`plan/prompts/daily_learning_generator.md`**
   - 将角色设定与正文中 `LearnLog` 同步为 `BaoyLab`。
4. **`plan/prompts/codex_note_to_cards.md`**
   - 将页脚品牌约定更新为：从 `plan/tracks.json` 读取 `site.name` 与 `site.subtitle`，统一呈现为 `BaoyLab · 科研探索与工程构建日志`。
5. **`plan/prompts/note_to_cards.md`**
   - 同步页脚标识为 `BaoyLab · 科研探索与工程构建日志`。
6. **`.github/workflows/deploy.yml`**
   - 将工作流名称更新为 `name: Deploy BaoyLab to GitHub Pages`。

---

## 三、 明确不修改的范围（Non-Goals）

- **不修改** GitHub 仓库地址（`repoUrl`）及 Astro `base` 路径（`/learn_plan`），避免破坏已有部署链接。
- **不修改** 历史审计/历史计划文档（`plan/2026-11-28-workflow-audit.md`、`plan/2026-11-29-closure-and-ui-polish.md`）。
- **不修改** 历史归档脚本（`scripts/render_cards_2026_11_28.py`）以及已生成并归档的旧卡片 PNG（`assets/cards/2026-11/*.png`）。
- **不修改** 测试辅助域名（如 `scripts/verify_site.cjs` 中的本地虚拟 host `learnlog.test`，除非测试断言强依赖站点标题文本）。

---

## 四、 验收标准与校验命令

执行完成后，依次运行以下校验并确保全部通过：

1. **仓库完整性检查**：
   ```bash
   node scripts/check_repo.mjs
   ```
2. **站点构建与测试**：
   ```bash
   cd site && npm test && npm run build
   ```
3. **品牌一致性抽检**：
   - 检查 `site/dist/index.html` 包含 `BaoyLab`、`科研探索与工程构建日志`、`BY` 且不再出现 `LearnLog` 或 `个人科研与工程长期成长系统`。
   - 检查 `scripts/render_cards.py --help` 正常退出（退出码 0），且代码中无硬编码的 `LearnLog`。

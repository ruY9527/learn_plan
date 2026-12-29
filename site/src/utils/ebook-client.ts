import type {
  BookAppendixOptions,
  BookArticleChunk,
  BookArticleMeta,
  BookCollectionKind,
  BookElementFilters,
  BookManifest,
  BookRecipe,
  BookRecipeFilter,
  BookRecipeItem,
  BookSectionChunk,
  BookSectionMeta,
  BookSectionRole,
  BookStyleOptions,
} from './ebook';

export const BASKET_STORAGE_KEY = 'baoylab:ebook-basket:v1';
const RECIPE_STORAGE_KEY = 'baoylab:ebook-recipe:v1';

const ROLE_LABELS: Record<BookSectionRole, string> = {
  preamble: '导言',
  morning: '晨间复习',
  core: '核心内容',
  feynman: '费曼复盘',
  cards: '知识卡片',
  summary: '总结思考',
  other: '其他小节',
};

const ALL_ROLES: BookSectionRole[] = [
  'preamble',
  'morning',
  'core',
  'feynman',
  'cards',
  'summary',
  'other',
];

const PRESET_ROLES: Record<Exclude<BookRecipe['preset'], 'custom'>, BookSectionRole[]> = {
  full: ['preamble', 'morning', 'core', 'feynman', 'cards', 'summary', 'other'],
  lecture: ['preamble', 'core', 'other'],
  review: ['morning', 'feynman', 'cards'],
  thinking: ['feynman', 'summary'],
};

const COLLECTION_LABELS: Record<BookCollectionKind, string> = {
  daily: '每日笔记',
  hsiDocs: 'HSI-MSI',
  agentDocs: 'AI Agent',
  topicDocs: '扩展专题',
};

const PAGE_WORDS_ESTIMATE: Record<BookStyleOptions['pageSize'], number> = {
  a4: 580,
  a5: 340,
  tablet: 460,
  scroll: 520,
};

function defaultRecipe(): BookRecipe {
  return {
    id: `custom-${Date.now()}`,
    title: 'BaoyLab 自定义精选合集',
    subtitle: '从日常笔记与专题文档中自由编排的个人电子书',
    author: 'BaoyLab',
    description: '支持按条件筛选或手动选篇，并可按五节结构、小节与元素粒度自由裁剪。',
    mode: 'static',
    preset: 'full',
    enabledRoles: [...PRESET_ROLES.full],
    elements: {
      formulas: true,
      codeBlocks: true,
      tables: true,
      images: true,
      cards: true,
      blockquotes: true,
    },
    appendix: {
      toc: true,
      colophon: true,
      tagIndex: true,
      cardGallery: true,
      formulaSheet: false,
      references: true,
    },
    style: {
      theme: 'academic',
      pageSize: 'a4',
      fontSize: 15,
      lineHeight: 1.78,
      showHeaderFooter: true,
      coverGradient: ['#4f46e5', '#06b6d4'],
      imageMode: 'external',
    },
    filter: {
      collections: [],
      tracks: [],
      types: [],
      statuses: ['generated', 'published'],
      tags: [],
      tagMode: 'or',
      dateFrom: '',
      dateTo: '',
      week: '',
      onlyWithCards: false,
      query: '',
    },
    items: [],
  };
}

function escapeHtml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function safeJsonParse<T>(raw: string | null, fallback: T): T {
  if (!raw) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

export function readBasket(): string[] {
  const arr = safeJsonParse<unknown>(localStorage.getItem(BASKET_STORAGE_KEY), []);
  return Array.isArray(arr) ? arr.filter((x): x is string => typeof x === 'string') : [];
}

export function writeBasket(keys: string[]): void {
  const unique = Array.from(new Set(keys));
  localStorage.setItem(BASKET_STORAGE_KEY, JSON.stringify(unique));
  window.dispatchEvent(new CustomEvent('baoylab:basket-change', { detail: { keys: unique } }));
}

export function toggleBasketKey(key: string): boolean {
  const current = readBasket();
  const idx = current.indexOf(key);
  if (idx >= 0) {
    current.splice(idx, 1);
    writeBasket(current);
    return false;
  }
  current.push(key);
  writeBasket(current);
  return true;
}

export function updateNavBasketBadges(): void {
  const count = readBasket().length;
  document.querySelectorAll<HTMLElement>('[data-basket-badge]').forEach((el) => {
    el.textContent = count > 99 ? '99+' : String(count);
    el.classList.toggle('hidden', count === 0);
  });
}

export function initBasketButtons(): void {
  const buttons = document.querySelectorAll<HTMLButtonElement>('[data-basket-toggle]');
  if (buttons.length === 0) return;

  const syncButtons = () => {
    const set = new Set(readBasket());
    buttons.forEach((btn) => {
      const key = btn.dataset.basketToggle || '';
      const active = set.has(key);
      btn.dataset.inBasket = active ? 'true' : 'false';
      const label = btn.querySelector<HTMLElement>('[data-basket-label]');
      if (label) {
        label.textContent = active ? '已在制书篮' : '加入制书篮';
      }
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  };

  buttons.forEach((btn) => {
    if (btn.dataset.basketBound === 'true') return;
    btn.dataset.basketBound = 'true';
    btn.addEventListener('click', () => {
      const key = btn.dataset.basketToggle || '';
      if (!key) return;
      toggleBasketKey(key);
      syncButtons();
    });
  });

  window.addEventListener('baoylab:basket-change', syncButtons);
  syncButtons();
}

function encodeRecipeToHash(recipe: BookRecipe): string {
  const bytes = new TextEncoder().encode(JSON.stringify(recipe));
  let binary = '';
  for (let i = 0; i < bytes.length; i++) binary += String.fromCharCode(bytes[i]);
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

function decodeRecipeFromHash(hashValue: string): BookRecipe | null {
  try {
    const padded = hashValue.replace(/-/g, '+').replace(/_/g, '/').padEnd(Math.ceil(hashValue.length / 4) * 4, '=');
    const binary = atob(padded);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    const parsed = JSON.parse(new TextDecoder().decode(bytes)) as BookRecipe;
    if (parsed && parsed.title && Array.isArray(parsed.items)) return parsed;
    return null;
  } catch {
    return null;
  }
}

function downloadBlob(content: string | Blob, filename: string, mime: string): void {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function slugFileName(title: string): string {
  return (
    title
      .trim()
      .replace(/[\\/:*?"<>|]+/g, '-')
      .replace(/\s+/g, '-')
      .slice(0, 60) || 'baoylab-ebook'
  );
}

function applyElementFiltersToHtml(html: string, elements: BookElementFilters): string {
  const tpl = document.createElement('template');
  tpl.innerHTML = html;
  const root = tpl.content;

  if (!elements.cards) {
    root.querySelectorAll('.card-gallery, figure.knowledge-card').forEach((el) => el.remove());
  }
  if (!elements.images) {
    root.querySelectorAll('img').forEach((img) => {
      if (!img.closest('.card-gallery') && !img.closest('figure.knowledge-card')) {
        const parent = img.parentElement;
        img.remove();
        if (parent && parent.tagName === 'P' && !parent.textContent?.trim() && parent.children.length === 0) {
          parent.remove();
        }
      }
    });
  }
  if (!elements.formulas) {
    root.querySelectorAll('.katex-display, .katex').forEach((el) => {
      const span = document.createElement('span');
      span.className = 'ebook-omitted-chip';
      span.textContent = el.classList.contains('katex-display') ? '[已省略公式块]' : '[公式]';
      el.replaceWith(span);
    });
  }
  if (!elements.codeBlocks) {
    root.querySelectorAll('pre.astro-code, pre').forEach((el) => {
      const note = document.createElement('div');
      note.className = 'ebook-omitted-chip';
      note.textContent = '[已省略代码块]';
      el.replaceWith(note);
    });
  }
  if (!elements.tables) {
    root.querySelectorAll('table').forEach((el) => {
      const note = document.createElement('div');
      note.className = 'ebook-omitted-chip';
      note.textContent = '[已省略表格]';
      el.replaceWith(note);
    });
  }
  if (!elements.blockquotes) {
    root.querySelectorAll('blockquote').forEach((el) => el.remove());
  }

  return tpl.innerHTML;
}

function applyElementFiltersToMarkdown(md: string, elements: BookElementFilters): string {
  let out = md;
  if (!elements.codeBlocks) {
    out = out.replace(/```[\s\S]*?```/g, '\n_[已省略代码块]_\n');
  }
  if (!elements.formulas) {
    out = out.replace(/\$\$[\s\S]*?\$\$/g, '\n_[已省略公式块]_\n');
  }
  if (!elements.cards) {
    out = out.replace(/!\[[^\]]*\]\([^)]*assets\/cards\/[^)]+\)/gi, '');
  }
  if (!elements.images) {
    out = out.replace(/!\[[^\]]*\]\((?!.*assets\/cards\/)[^)]+\)/gi, '');
  }
  if (!elements.tables) {
    out = out.replace(/^\|.+\|\s*\r?\n\|[\s:|-]+\|(?:\r?\n\|.+\|)*/gm, '\n_[已省略表格]_\n');
  }
  if (!elements.blockquotes) {
    out = out.replace(/^>\s?.*(?:\r?\n|$)/gm, '');
  }
  return out.replace(/\n{3,}/g, '\n\n').trim();
}

function buildStandaloneBookCss(style: BookStyleOptions, forPrint = false): string {
  const isDark = !forPrint && style.theme === 'dark';
  const isMinimal = style.theme === 'minimal';
  const isJournal = style.theme === 'journal';
  const bg = isDark ? '#0b1120' : '#ffffff';
  const text = isDark ? '#e2e8f0' : '#1e293b';
  const heading = isDark ? '#f8fafc' : '#0f172a';
  const muted = isDark ? '#94a3b8' : '#64748b';
  const border = isDark ? 'rgba(148,163,184,0.22)' : 'rgba(15,23,42,0.12)';
  const subtle = isDark ? '#1e293b' : '#f8fafc';
  const maxWidth =
    style.pageSize === 'a5' ? '148mm' : style.pageSize === 'tablet' ? '760px' : style.pageSize === 'a4' ? '210mm' : '820px';
  const pageRule =
    style.pageSize === 'a5' ? 'A5' : style.pageSize === 'tablet' ? '190mm 254mm' : 'A4';

  return `
    @page {
      size: ${pageRule};
      margin: 18mm 16mm 20mm 16mm;
      ${
        style.showHeaderFooter
          ? `@bottom-center { content: counter(page); font-size: 9pt; color: #64748b; }
             @top-right { content: "${escapeHtml(style.theme === 'academic' ? 'BaoyLab' : '')}"; font-size: 8.5pt; color: #94a3b8; }`
          : ''
      }
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: ${isJournal ? '"Georgia", "Songti SC", "Noto Serif SC", serif' : '"Inter", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif'};
      font-size: ${style.fontSize}px;
      line-height: ${style.lineHeight};
      color: ${text};
      background: ${isMinimal ? '#fff' : isDark ? '#020617' : '#f1f5f9'};
      -webkit-font-smoothing: antialiased;
    }
    .ebook-shell {
      max-width: ${maxWidth};
      margin: 0 auto;
      background: ${bg};
      min-height: 100vh;
      box-shadow: ${forPrint ? 'none' : '0 18px 60px rgba(15,23,42,0.12)'};
    }
    .ebook-cover {
      min-height: ${forPrint ? '245mm' : '540px'};
      padding: 64px 52px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      color: #fff;
      background: linear-gradient(135deg, ${style.coverGradient[0]} 0%, ${style.coverGradient[1]} 100%);
      page-break-after: always;
      break-after: page;
    }
    .ebook-cover-badge {
      display: inline-block;
      padding: 4px 12px;
      border-radius: 999px;
      border: 1px solid rgba(255,255,255,0.35);
      background: rgba(255,255,255,0.14);
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      width: fit-content;
    }
    .ebook-cover h1 { font-size: 36px; line-height: 1.2; margin: 22px 0 12px; font-weight: 800; letter-spacing: -0.02em; }
    .ebook-cover p.subtitle { font-size: 17px; opacity: 0.92; max-width: 520px; margin: 0; line-height: 1.55; }
    .ebook-cover-meta { font-size: 13px; opacity: 0.9; border-top: 1px solid rgba(255,255,255,0.28); padding-top: 16px; display: flex; flex-wrap: wrap; gap: 18px; }
    .ebook-page { padding: 40px 46px; page-break-after: always; break-after: page; }
    .ebook-chapter { padding: 36px 46px; page-break-after: always; break-after: page; }
    .ebook-chapter:last-child { page-break-after: auto; break-after: auto; }
    .ebook-part {
      padding: 96px 52px;
      page-break-before: always;
      page-break-after: always;
      break-before: page;
      break-after: page;
      border-left: 6px solid ${style.coverGradient[0]};
      background: ${subtle};
    }
    .ebook-part-kicker { font-size: 12px; letter-spacing: 0.14em; text-transform: uppercase; color: ${style.coverGradient[0]}; font-weight: 700; }
    .ebook-part h2 { font-size: 30px; color: ${heading}; margin: 12px 0 8px; }
    .ebook-toc h2, .ebook-appendix h2 { font-size: 24px; color: ${heading}; border-bottom: 2px solid ${border}; padding-bottom: 10px; margin-top: 0; }
    .ebook-toc-list { list-style: none; padding: 0; margin: 0; }
    .ebook-toc-part { font-weight: 700; color: ${style.coverGradient[0]}; margin: 18px 0 6px; font-size: 15px; }
    .ebook-toc-item { display: flex; justify-content: space-between; align-items: baseline; padding: 5px 0; border-bottom: 1px dashed ${border}; font-size: 14px; }
    .ebook-toc-item a { color: ${heading}; text-decoration: none; }
    .ebook-toc-item span.meta { color: ${muted}; font-size: 12px; white-space: nowrap; margin-left: 12px; }
    .ebook-article-header { margin-bottom: 22px; padding-bottom: 14px; border-bottom: 1px solid ${border}; break-after: avoid; page-break-after: avoid; }
    .ebook-article-kicker { font-size: 12px; color: ${muted}; margin-bottom: 6px; }
    .ebook-article-header h2 { font-size: 24px; color: ${heading}; margin: 0 0 8px; line-height: 1.3; }
    .ebook-intro-note { background: ${subtle}; border-left: 3px solid ${style.coverGradient[0]}; padding: 10px 14px; font-size: 0.92em; color: ${muted}; margin: 12px 0 18px; border-radius: 6px; }
    .ebook-body h2 { font-size: 1.25em; color: ${heading}; margin: 1.5em 0 0.6em; padding-bottom: 4px; border-bottom: 1px solid ${border}; break-after: avoid; }
    .ebook-body h3 { font-size: 1.08em; color: ${heading}; margin: 1.2em 0 0.45em; break-after: avoid; }
    .ebook-body p { margin: 0.7em 0; }
    .ebook-body pre { background: ${subtle}; border: 1px solid ${border}; border-radius: 8px; padding: 12px 14px; overflow-x: auto; font-size: 0.84em; line-height: 1.55; break-inside: avoid; page-break-inside: avoid; }
    .ebook-body code { font-family: "JetBrains Mono", "Fira Code", Consolas, monospace; font-size: 0.88em; }
    .ebook-body table { width: 100%; border-collapse: collapse; margin: 1em 0; font-size: 0.88em; break-inside: avoid; page-break-inside: avoid; }
    .ebook-body th, .ebook-body td { border: 1px solid ${border}; padding: 7px 10px; text-align: left; }
    .ebook-body th { background: ${subtle}; color: ${heading}; font-weight: 600; }
    .ebook-body blockquote { margin: 1em 0; padding: 8px 14px; border-left: 3px solid ${style.coverGradient[0]}; background: ${subtle}; color: ${muted}; border-radius: 0 6px 6px 0; }
    .ebook-body img { max-width: 100%; height: auto; border-radius: 8px; break-inside: avoid; page-break-inside: avoid; }
    .card-gallery { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin: 14px 0; }
    .knowledge-card { margin: 0; border: 1px solid ${border}; border-radius: 10px; overflow: hidden; break-inside: avoid; page-break-inside: avoid; background: ${bg}; }
    .knowledge-card img { display: block; width: 100%; border-radius: 0; }
    .knowledge-card figcaption { padding: 6px 10px; font-size: 12px; color: ${muted}; text-align: center; }
    .katex-display { overflow-x: auto; overflow-y: hidden; padding: 6px 0; break-inside: avoid; page-break-inside: avoid; }
    .ebook-omitted-chip { display: inline-block; padding: 2px 8px; margin: 2px 0; border-radius: 6px; font-size: 12px; background: ${subtle}; color: ${muted}; border: 1px dashed ${border}; }
    .ebook-tag-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; font-size: 13px; }
    .ebook-tag-card { border: 1px solid ${border}; border-radius: 8px; padding: 10px 12px; background: ${subtle}; }
    .ebook-formula-item { border: 1px solid ${border}; border-radius: 8px; padding: 10px 14px; margin-bottom: 10px; background: ${subtle}; break-inside: avoid; }
    .ebook-formula-src { font-size: 11px; color: ${muted}; margin-bottom: 4px; }
    @media print {
      body { background: #fff !important; }
      .ebook-shell { max-width: none !important; box-shadow: none !important; }
      .ebook-no-print { display: none !important; }
      .ebook-cover { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
    }
  `;
}

export function initEbookStudio(): void {
  const root = document.getElementById('ebook-studio');
  if (!root) return;

  const manifestUrl = root.dataset.manifestUrl || '/learn_plan/book-manifest.json';
  const chunksBase = root.dataset.chunksBase || '/learn_plan/book-chunks';

  let manifest: BookManifest | null = null;
  const articleMap = new Map<string, BookArticleMeta>();
  const chunkCache = new Map<string, BookArticleChunk>();
  let recipe: BookRecipe = defaultRecipe();
  let expandedKeys = new Set<string>();
  let previewTab: 'all' | 'cover' | 'toc' | 'body' | 'appendix' = 'all';
  let mobilePane: 'library' | 'compose' | 'preview' = 'compose';
  let dragItemIndex: number | null = null;

  const toastEl = document.getElementById('eb-toast');
  let toastTimer: number | null = null;
  const toast = (msg: string, tone: 'info' | 'ok' | 'warn' = 'info') => {
    if (!toastEl) return;
    toastEl.textContent = msg;
    toastEl.dataset.tone = tone;
    toastEl.classList.remove('hidden');
    if (toastTimer) window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => toastEl.classList.add('hidden'), 2800);
  };

  const persistRecipe = () => {
    recipe.updatedAt = new Date().toISOString();
    localStorage.setItem(RECIPE_STORAGE_KEY, JSON.stringify(recipe));
  };

  const loadInitialRecipe = () => {
    const hash = window.location.hash || '';
    if (hash.startsWith('#recipe=')) {
      const decoded = decodeRecipeFromHash(hash.slice('#recipe='.length));
      if (decoded) {
        recipe = { ...defaultRecipe(), ...decoded };
        toast('已从分享链接载入制书配方', 'ok');
        return;
      }
    }
    const stored = safeJsonParse<BookRecipe | null>(localStorage.getItem(RECIPE_STORAGE_KEY), null);
    if (stored && Array.isArray(stored.items)) {
      recipe = {
        ...defaultRecipe(),
        ...stored,
        elements: { ...defaultRecipe().elements, ...(stored.elements || {}) },
        appendix: { ...defaultRecipe().appendix, ...(stored.appendix || {}) },
        style: { ...defaultRecipe().style, ...(stored.style || {}) },
        filter: { ...defaultRecipe().filter, ...(stored.filter || {}) },
      };
    }
  };

  const fetchChunk = async (meta: BookArticleMeta): Promise<BookArticleChunk | null> => {
    if (chunkCache.has(meta.key)) return chunkCache.get(meta.key)!;
    try {
      const res = await fetch(`${chunksBase}/${meta.chunkKey}.json`);
      if (!res.ok) return null;
      const chunk = (await res.json()) as BookArticleChunk;
      chunkCache.set(meta.key, chunk);
      return chunk;
    } catch {
      return null;
    }
  };

  const getFilteredArticles = (): BookArticleMeta[] => {
    if (!manifest) return [];
    const f = recipe.filter;
    const q = (f.query || '').trim().toLowerCase();
    const collections = new Set(f.collections || []);
    const tracks = new Set(f.tracks || []);
    const types = new Set(f.types || []);
    const statuses = new Set(f.statuses || []);
    const tags = f.tags || [];

    return manifest.articles.filter((a) => {
      if (collections.size > 0 && !collections.has(a.collection)) return false;
      if (tracks.size > 0 && !tracks.has(a.track) && !a.secondaryTracks.some((st) => tracks.has(st))) return false;
      if (types.size > 0 && !types.has(a.type)) return false;
      if (statuses.size > 0 && !statuses.has(a.status)) return false;
      if (f.onlyWithCards && !a.hasCards) return false;
      if (f.dateFrom && (!a.date || a.date < f.dateFrom)) return false;
      if (f.dateTo && (!a.date || a.date > f.dateTo)) return false;
      if (f.week && (!a.week || !a.week.toLowerCase().includes(f.week.trim().toLowerCase()))) return false;
      if (tags.length > 0) {
        const set = new Set(a.tags.map((t) => t.toLowerCase()));
        if (f.tagMode === 'and') {
          if (!tags.every((t) => set.has(t.toLowerCase()))) return false;
        } else {
          if (!tags.some((t) => set.has(t.toLowerCase()))) return false;
        }
      }
      if (q) {
        const hay = `${a.title} ${a.summary} ${a.tags.join(' ')} ${a.trackName} ${a.date || ''}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  };

  const getSelectedArticleKeys = (): Set<string> => {
    const s = new Set<string>();
    for (const item of recipe.items) {
      if (item.kind === 'article') s.add(item.key);
    }
    return s;
  };

  const getActiveSectionsForItem = (
    meta: BookArticleMeta,
    item: Extract<BookRecipeItem, { kind: 'article' }>
  ): BookSectionMeta[] => {
    if (Array.isArray(item.includedSectionIds)) {
      const inc = new Set(item.includedSectionIds);
      return meta.sections.filter((s) => inc.has(s.id));
    }
    const excluded = new Set(item.excludedSectionIds || []);
    const roles = new Set(recipe.enabledRoles);
    return meta.sections.filter((s) => roles.has(s.role) && !excluded.has(s.id));
  };

  const getActiveChunkSections = (
    meta: BookArticleMeta,
    chunk: BookArticleChunk,
    item: Extract<BookRecipeItem, { kind: 'article' }>
  ): BookSectionChunk[] => {
    const allowedIds = new Set(getActiveSectionsForItem(meta, item).map((s) => s.id));
    return chunk.sections.filter((s) => allowedIds.has(s.id));
  };

  const computeBookStats = () => {
    let articles = 0;
    let sections = 0;
    let words = 0;
    let formulas = 0;
    let cards = 0;
    let images = 0;
    let codeBlocks = 0;

    for (const item of recipe.items) {
      if (item.kind !== 'article') continue;
      const meta = articleMap.get(item.key);
      if (!meta) continue;
      articles++;
      const active = getActiveSectionsForItem(meta, item);
      sections += active.length;
      for (const s of active) {
        words += s.stats.words;
        if (recipe.elements.formulas) formulas += s.stats.formulas;
        if (recipe.elements.cards) cards += s.stats.cards;
        if (recipe.elements.images) images += s.stats.images;
        if (recipe.elements.codeBlocks) codeBlocks += s.stats.codeBlocks;
      }
    }

    const wordsPerPage = Math.max(200, Math.round(PAGE_WORDS_ESTIMATE[recipe.style.pageSize] * (15 / recipe.style.fontSize)));
    const extraPages = (recipe.appendix.toc ? 1 : 0) + (recipe.appendix.colophon ? 1 : 0) + 1;
    const estPages = articles === 0 ? 0 : Math.max(extraPages + 1, extraPages + Math.ceil(words / wordsPerPage) + Math.ceil(cards / 4));
    const readMinutes = Math.max(0, Math.round(words / 320));

    return { articles, sections, words, formulas, cards, images, codeBlocks, estPages, readMinutes };
  };

  const syncFormInputs = () => {
    const setVal = (id: string, val: string) => {
      const el = document.getElementById(id) as HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement | null;
      if (el && el.value !== val) el.value = val;
    };
    const setCheck = (id: string, checked: boolean) => {
      const el = document.getElementById(id) as HTMLInputElement | null;
      if (el) el.checked = checked;
    };

    setVal('eb-title', recipe.title);
    setVal('eb-subtitle', recipe.subtitle);
    setVal('eb-author', recipe.author);
    setVal('eb-theme', recipe.style.theme);
    setVal('eb-pagesize', recipe.style.pageSize);
    setVal('eb-fontsize', String(recipe.style.fontSize));
    setVal('eb-imagemode', recipe.style.imageMode);
    setVal('eb-mode', recipe.mode);
    setVal('eb-preset', recipe.preset);

    setVal('eb-filter-query', recipe.filter.query || '');
    setVal('eb-filter-from', recipe.filter.dateFrom || '');
    setVal('eb-filter-to', recipe.filter.dateTo || '');
    setVal('eb-filter-week', recipe.filter.week || '');
    setVal('eb-filter-tagmode', recipe.filter.tagMode || 'or');
    setCheck('eb-filter-cards', Boolean(recipe.filter.onlyWithCards));

    const elKeys: (keyof BookElementFilters)[] = ['formulas', 'codeBlocks', 'tables', 'images', 'cards', 'blockquotes'];
    elKeys.forEach((k) => setCheck(`eb-el-${k}`, recipe.elements[k]));

    const apKeys: (keyof BookAppendixOptions)[] = ['toc', 'colophon', 'tagIndex', 'cardGallery', 'formulaSheet', 'references'];
    apKeys.forEach((k) => setCheck(`eb-ap-${k}`, recipe.appendix[k]));

    ALL_ROLES.forEach((role) => setCheck(`eb-role-${role}`, recipe.enabledRoles.includes(role)));
  };

  const renderOfficialShelf = () => {
    const container = document.getElementById('eb-official-shelf');
    if (!container || !manifest) return;
    if (manifest.officialRecipes.length === 0) {
      container.innerHTML = '';
      return;
    }
    container.innerHTML = manifest.officialRecipes
      .map(
        (r) => `
        <button type="button" data-load-official="${escapeHtml(r.id)}"
          class="text-left p-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-card)] hover:border-indigo-400/60 hover:shadow-md transition-all cursor-pointer group">
          <div class="flex items-center justify-between gap-2 mb-1.5">
            <span class="w-8 h-2 rounded-full shrink-0" style="background: linear-gradient(90deg, ${escapeHtml(r.style.coverGradient[0])}, ${escapeHtml(r.style.coverGradient[1])})"></span>
            <span class="text-[10px] px-2 py-0.5 rounded-full bg-[var(--bg-subtle)] text-[var(--text-muted)]">${escapeHtml(r.badge || '官方配方')}</span>
          </div>
          <div class="text-sm font-semibold text-[var(--text-primary)] group-hover:text-indigo-600 dark:group-hover:text-indigo-300 line-clamp-1">${escapeHtml(r.title)}</div>
          <div class="text-xs text-[var(--text-muted)] line-clamp-2 mt-1">${escapeHtml(r.description || r.subtitle)}</div>
        </button>`
      )
      .join('');

    container.querySelectorAll<HTMLButtonElement>('[data-load-official]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.dataset.loadOfficial;
        const found = manifest?.officialRecipes.find((r) => r.id === id);
        if (!found) return;
        recipe = JSON.parse(JSON.stringify(found)) as BookRecipe;
        if (recipe.mode === 'dynamic' && recipe.items.length === 0) {
          const matches = getFilteredArticles();
          recipe.items = matches.map((m) => ({ kind: 'article', key: m.key }));
        }
        persistRecipe();
        syncFormInputs();
        renderAll();
        toast(`已载入官方配方：${found.title}`, 'ok');
      });
    });
  };

  const renderFilterChips = () => {
    if (!manifest) return;
    const trackBox = document.getElementById('eb-filter-tracks');
    if (trackBox) {
      const selected = new Set(recipe.filter.tracks || []);
      trackBox.innerHTML = manifest.tracks
        .map((t) => {
          const active = selected.has(t.id);
          return `<button type="button" data-filter-track="${escapeHtml(t.id)}"
            class="px-2 py-1 rounded-lg text-[11px] font-medium border cursor-pointer transition-colors ${
              active
                ? 'bg-indigo-600 text-white border-indigo-600'
                : 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] border-transparent hover:border-[var(--border-strong)]'
            }">${escapeHtml(t.shortName)}</button>`;
        })
        .join('');
      trackBox.querySelectorAll<HTMLButtonElement>('[data-filter-track]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const id = btn.dataset.filterTrack!;
          const arr = new Set(recipe.filter.tracks || []);
          arr.has(id) ? arr.delete(id) : arr.add(id);
          recipe.filter.tracks = Array.from(arr);
          persistRecipe();
          renderFilterChips();
          renderCandidates();
          renderDynamicSyncHint();
        });
      });
    }

    const colBox = document.getElementById('eb-filter-collections');
    if (colBox) {
      const selected = new Set(recipe.filter.collections || []);
      const cols: BookCollectionKind[] = ['daily', 'hsiDocs', 'agentDocs', 'topicDocs'];
      colBox.innerHTML = cols
        .map((c) => {
          const active = selected.has(c);
          return `<button type="button" data-filter-col="${c}"
            class="px-2 py-1 rounded-lg text-[11px] font-medium border cursor-pointer transition-colors ${
              active
                ? 'bg-cyan-600 text-white border-cyan-600'
                : 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] border-transparent hover:border-[var(--border-strong)]'
            }">${COLLECTION_LABELS[c]}</button>`;
        })
        .join('');
      colBox.querySelectorAll<HTMLButtonElement>('[data-filter-col]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const col = btn.dataset.filterCol as BookCollectionKind;
          const arr = new Set(recipe.filter.collections || []);
          arr.has(col) ? arr.delete(col) : arr.add(col);
          recipe.filter.collections = Array.from(arr);
          persistRecipe();
          renderFilterChips();
          renderCandidates();
          renderDynamicSyncHint();
        });
      });
    }

    const tagBox = document.getElementById('eb-filter-tags');
    if (tagBox) {
      const counts = new Map<string, number>();
      manifest.articles.forEach((a) => a.tags.forEach((t) => counts.set(t, (counts.get(t) || 0) + 1)));
      const topTags = Array.from(counts.entries())
        .sort((a, b) => b[1] - a[1])
        .slice(0, 24);
      const selected = new Set(recipe.filter.tags || []);
      tagBox.innerHTML = topTags
        .map(([tag, cnt]) => {
          const active = selected.has(tag);
          return `<button type="button" data-filter-tag="${escapeHtml(tag)}"
            class="px-2 py-0.5 rounded-md text-[11px] border cursor-pointer transition-colors ${
              active
                ? 'bg-emerald-600 text-white border-emerald-600'
                : 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] border-transparent hover:border-[var(--border-strong)]'
            }">#${escapeHtml(tag)} <span class="opacity-65">${cnt}</span></button>`;
        })
        .join('');
      tagBox.querySelectorAll<HTMLButtonElement>('[data-filter-tag]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const tag = btn.dataset.filterTag!;
          const arr = new Set(recipe.filter.tags || []);
          arr.has(tag) ? arr.delete(tag) : arr.add(tag);
          recipe.filter.tags = Array.from(arr);
          persistRecipe();
          renderFilterChips();
          renderCandidates();
          renderDynamicSyncHint();
        });
      });
    }
  };

  const renderDynamicSyncHint = () => {
    const el = document.getElementById('eb-dynamic-hint');
    if (!el) return;
    const filtered = getFilteredArticles();
    const selected = getSelectedArticleKeys();
    const missing = filtered.filter((a) => !selected.has(a.key));
    if (missing.length > 0 && recipe.mode === 'dynamic') {
      el.classList.remove('hidden');
      el.innerHTML = `<span>检测到 <strong>${missing.length}</strong> 篇符合当前筛选条件但尚未入书的文章</span>
        <button type="button" id="eb-sync-dynamic-btn" class="px-2 py-0.5 rounded-md bg-indigo-600 text-white text-[11px] font-medium cursor-pointer hover:bg-indigo-700">一键同步</button>`;
      document.getElementById('eb-sync-dynamic-btn')?.addEventListener('click', () => {
        missing.forEach((a) => recipe.items.push({ kind: 'article', key: a.key }));
        persistRecipe();
        renderAll();
        toast(`已同步新增 ${missing.length} 篇文章`, 'ok');
      });
    } else {
      el.classList.add('hidden');
      el.innerHTML = '';
    }
  };

  const renderCandidates = () => {
    const list = document.getElementById('eb-candidate-list');
    const countEl = document.getElementById('eb-candidate-count');
    if (!list) return;
    const filtered = getFilteredArticles();
    const selected = getSelectedArticleKeys();
    if (countEl) countEl.textContent = `${filtered.length} 篇匹配`;

    if (filtered.length === 0) {
      list.innerHTML = `<div class="p-6 text-center text-xs text-[var(--text-muted)]">当前筛选条件下没有文章，试着放宽条件或清空搜索词。</div>`;
      return;
    }

    list.innerHTML = filtered
      .map((a) => {
        const isAdded = selected.has(a.key);
        return `
        <div class="p-2.5 rounded-xl border transition-colors ${
          isAdded
            ? 'border-indigo-300/80 bg-indigo-50/40 dark:border-indigo-500/35 dark:bg-indigo-500/10'
            : 'border-[var(--border-subtle)] bg-[var(--bg-card)] hover:border-[var(--border-strong)]'
        }">
          <div class="flex items-start justify-between gap-2">
            <div class="min-w-0 flex-1">
              <div class="text-xs font-semibold text-[var(--text-primary)] line-clamp-2 leading-snug">${escapeHtml(a.title)}</div>
              <div class="flex flex-wrap items-center gap-x-2 gap-y-0.5 mt-1 text-[10px] text-[var(--text-muted)]">
                ${a.date ? `<span class="font-mono">${escapeHtml(a.date)}</span>` : ''}
                <span>${escapeHtml(a.trackShortName)}</span>
                <span>${a.stats.words} 字</span>
                ${a.hasCards ? '<span class="text-emerald-600 dark:text-emerald-400">含卡片</span>' : ''}
                ${a.isDaily5Section ? '<span class="text-indigo-600 dark:text-indigo-400">五节</span>' : ''}
              </div>
            </div>
            <button type="button" data-toggle-article="${escapeHtml(a.key)}"
              class="shrink-0 px-2 py-1 rounded-lg text-[11px] font-medium cursor-pointer transition-colors ${
                isAdded
                  ? 'bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-500/15'
                  : 'bg-indigo-600 text-white hover:bg-indigo-700'
              }">${isAdded ? '移除' : '加入'}</button>
          </div>
        </div>`;
      })
      .join('');

    list.querySelectorAll<HTMLButtonElement>('[data-toggle-article]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.toggleArticle!;
        const idx = recipe.items.findIndex((it) => it.kind === 'article' && it.key === key);
        if (idx >= 0) {
          recipe.items.splice(idx, 1);
        } else {
          recipe.items.push({ kind: 'article', key });
        }
        persistRecipe();
        renderCandidates();
        renderOutline();
        renderStats();
        renderPreview();
      });
    });
  };

  const renderOutline = () => {
    const container = document.getElementById('eb-outline-list');
    if (!container) return;

    if (recipe.items.length === 0) {
      container.innerHTML = `<div class="p-8 text-center text-xs text-[var(--text-muted)] border border-dashed border-[var(--border-strong)] rounded-xl">
        书单还是空的<br/><span class="opacity-80">从左栏勾选文章、导入制书篮，或点击上方「官方精选配方」快速开始。</span>
      </div>`;
      return;
    }

    container.innerHTML = recipe.items
      .map((item, idx) => {
        if (item.kind === 'part') {
          return `
          <div class="rounded-xl border border-indigo-200/80 dark:border-indigo-400/25 bg-indigo-50/50 dark:bg-indigo-500/10 p-2.5" draggable="true" data-drag-idx="${idx}">
            <div class="flex items-center gap-2">
              <span class="text-[var(--text-muted)] cursor-grab text-xs select-none" title="拖拽排序">⋮⋮</span>
              <span class="text-[10px] font-bold uppercase tracking-wider text-indigo-600 dark:text-indigo-300 shrink-0">分卷</span>
              <input type="text" value="${escapeHtml(item.title)}" data-part-title="${idx}"
                class="flex-1 min-w-0 bg-transparent text-xs font-semibold text-[var(--text-primary)] border-b border-transparent focus:border-indigo-400 focus:outline-none px-1 py-0.5" />
              <div class="flex items-center gap-1 shrink-0">
                <button type="button" data-move-up="${idx}" class="w-6 h-6 rounded hover:bg-[var(--bg-subtle)] text-xs cursor-pointer" title="上移">↑</button>
                <button type="button" data-move-down="${idx}" class="w-6 h-6 rounded hover:bg-[var(--bg-subtle)] text-xs cursor-pointer" title="下移">↓</button>
                <button type="button" data-remove-idx="${idx}" class="w-6 h-6 rounded hover:bg-rose-50 dark:hover:bg-rose-500/20 text-rose-500 text-xs cursor-pointer" title="删除">✕</button>
              </div>
            </div>
          </div>`;
        }

        const meta = articleMap.get(item.key);
        if (!meta) return '';
        const isExpanded = expandedKeys.has(item.key);
        const activeSecs = getActiveSectionsForItem(meta, item);
        const hasOverride = Array.isArray(item.includedSectionIds) || (item.excludedSectionIds && item.excludedSectionIds.length > 0);
        const activeSet = new Set(activeSecs.map((s) => s.id));

        const sectionsHtml = isExpanded
          ? `<div class="mt-2.5 pt-2.5 border-t border-[var(--border-subtle)] space-y-1.5">
              <div class="flex items-center justify-between gap-2 text-[10px] text-[var(--text-muted)]">
                <span>勾选本篇要收录的小节（${activeSecs.length}/${meta.sections.length}）</span>
                <div class="flex items-center gap-2">
                  <button type="button" data-sec-all="${escapeHtml(item.key)}" class="text-indigo-600 dark:text-indigo-300 hover:underline cursor-pointer">全选</button>
                  <button type="button" data-sec-none="${escapeHtml(item.key)}" class="text-slate-500 hover:underline cursor-pointer">清空</button>
                  ${hasOverride ? `<button type="button" data-sec-reset="${escapeHtml(item.key)}" class="text-amber-600 dark:text-amber-300 hover:underline cursor-pointer">恢复全局</button>` : ''}
                </div>
              </div>
              <div class="max-h-56 overflow-y-auto space-y-1 pr-1">
                ${meta.sections
                  .map((s) => {
                    const checked = activeSet.has(s.id);
                    return `<label class="flex items-start gap-2 text-[11px] py-1 px-1.5 rounded-lg hover:bg-[var(--bg-subtle)] cursor-pointer ${s.depth === 3 ? 'pl-5' : ''}">
                      <input type="checkbox" class="mt-0.5 accent-indigo-600" data-sec-toggle="${escapeHtml(item.key)}" data-sec-id="${escapeHtml(s.id)}" ${checked ? 'checked' : ''} />
                      <span class="flex-1 min-w-0">
                        <span class="text-[var(--text-primary)] ${s.depth === 2 ? 'font-medium' : ''}">${escapeHtml(s.heading)}</span>
                        <span class="ml-1.5 text-[10px] text-[var(--text-muted)]">${ROLE_LABELS[s.role]} · ${s.stats.words}字${s.stats.formulas ? ` · ${s.stats.formulas}公式` : ''}${s.stats.cards ? ` · ${s.stats.cards}卡` : ''}</span>
                      </span>
                    </label>`;
                  })
                  .join('')}
              </div>
              <div class="pt-1.5">
                <input type="text" data-intro-note="${escapeHtml(item.key)}" value="${escapeHtml(item.introNote || '')}"
                  placeholder="可选：为本篇添加书内导读备注（不修改原 Markdown）"
                  class="w-full px-2.5 py-1.5 rounded-lg text-[11px] border border-[var(--border-subtle)] bg-[var(--bg-page)] text-[var(--text-primary)] focus:outline-none focus:border-indigo-400" />
              </div>
            </div>`
          : '';

        return `
        <div class="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-card)] p-2.5 transition-colors" draggable="true" data-drag-idx="${idx}">
          <div class="flex items-start gap-2">
            <span class="text-[var(--text-muted)] cursor-grab text-xs select-none mt-0.5" title="拖拽排序">⋮⋮</span>
            <div class="flex-1 min-w-0">
              <div class="text-xs font-semibold text-[var(--text-primary)] line-clamp-1">${escapeHtml(meta.title)}</div>
              <div class="flex flex-wrap items-center gap-x-2 gap-y-0.5 mt-0.5 text-[10px] text-[var(--text-muted)]">
                ${meta.date ? `<span class="font-mono">${escapeHtml(meta.date)}</span>` : ''}
                <span>${escapeHtml(meta.trackShortName)}</span>
                <span>已选 ${activeSecs.length}/${meta.sections.length} 节</span>
                ${hasOverride ? '<span class="px-1.5 rounded bg-amber-100 text-amber-700 dark:bg-amber-500/20 dark:text-amber-300">单篇定制</span>' : ''}
              </div>
            </div>
            <div class="flex items-center gap-0.5 shrink-0">
              <button type="button" data-expand-key="${escapeHtml(item.key)}"
                class="px-2 py-1 rounded-lg text-[10px] font-medium border border-[var(--border-subtle)] hover:bg-[var(--bg-subtle)] cursor-pointer ${isExpanded ? 'bg-indigo-50 text-indigo-700 dark:bg-indigo-500/20 dark:text-indigo-300' : 'text-[var(--text-secondary)]'}">
                ${isExpanded ? '收起' : '选节'}
              </button>
              <button type="button" data-move-up="${idx}" class="w-6 h-6 rounded hover:bg-[var(--bg-subtle)] text-xs cursor-pointer" title="上移">↑</button>
              <button type="button" data-move-down="${idx}" class="w-6 h-6 rounded hover:bg-[var(--bg-subtle)] text-xs cursor-pointer" title="下移">↓</button>
              <button type="button" data-remove-idx="${idx}" class="w-6 h-6 rounded hover:bg-rose-50 dark:hover:bg-rose-500/20 text-rose-500 text-xs cursor-pointer" title="移除">✕</button>
            </div>
          </div>
          ${sectionsHtml}
        </div>`;
      })
      .join('');

    // Drag & drop reorder
    container.querySelectorAll<HTMLElement>('[data-drag-idx]').forEach((el) => {
      el.addEventListener('dragstart', (e) => {
        dragItemIndex = Number(el.dataset.dragIdx);
        el.classList.add('opacity-50');
        if (e.dataTransfer) e.dataTransfer.effectAllowed = 'move';
      });
      el.addEventListener('dragend', () => {
        el.classList.remove('opacity-50');
        dragItemIndex = null;
      });
      el.addEventListener('dragover', (e) => {
        e.preventDefault();
        if (e.dataTransfer) e.dataTransfer.dropEffect = 'move';
      });
      el.addEventListener('drop', (e) => {
        e.preventDefault();
        const targetIdx = Number(el.dataset.dragIdx);
        if (dragItemIndex === null || dragItemIndex === targetIdx) return;
        const [moved] = recipe.items.splice(dragItemIndex, 1);
        recipe.items.splice(targetIdx, 0, moved);
        dragItemIndex = null;
        persistRecipe();
        renderOutline();
        renderPreview();
      });
    });

    container.querySelectorAll<HTMLButtonElement>('[data-expand-key]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.expandKey!;
        expandedKeys.has(key) ? expandedKeys.delete(key) : expandedKeys.add(key);
        renderOutline();
      });
    });

    container.querySelectorAll<HTMLButtonElement>('[data-move-up]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const idx = Number(btn.dataset.moveUp);
        if (idx <= 0) return;
        [recipe.items[idx - 1], recipe.items[idx]] = [recipe.items[idx], recipe.items[idx - 1]];
        persistRecipe();
        renderOutline();
        renderPreview();
      });
    });

    container.querySelectorAll<HTMLButtonElement>('[data-move-down]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const idx = Number(btn.dataset.moveDown);
        if (idx >= recipe.items.length - 1) return;
        [recipe.items[idx + 1], recipe.items[idx]] = [recipe.items[idx], recipe.items[idx + 1]];
        persistRecipe();
        renderOutline();
        renderPreview();
      });
    });

    container.querySelectorAll<HTMLButtonElement>('[data-remove-idx]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const idx = Number(btn.dataset.removeIdx);
        recipe.items.splice(idx, 1);
        persistRecipe();
        renderAll();
      });
    });

    container.querySelectorAll<HTMLInputElement>('[data-part-title]').forEach((input) => {
      input.addEventListener('input', () => {
        const idx = Number(input.dataset.partTitle);
        const item = recipe.items[idx];
        if (item && item.kind === 'part') {
          item.title = input.value;
          persistRecipe();
          renderPreview();
        }
      });
    });

    container.querySelectorAll<HTMLInputElement>('[data-intro-note]').forEach((input) => {
      input.addEventListener('input', () => {
        const key = input.dataset.introNote!;
        const item = recipe.items.find((it) => it.kind === 'article' && it.key === key);
        if (item && item.kind === 'article') {
          item.introNote = input.value;
          persistRecipe();
        }
      });
    });

    container.querySelectorAll<HTMLInputElement>('[data-sec-toggle]').forEach((cb) => {
      cb.addEventListener('change', () => {
        const key = cb.dataset.secToggle!;
        const secId = cb.dataset.secId!;
        const meta = articleMap.get(key);
        const item = recipe.items.find((it) => it.kind === 'article' && it.key === key);
        if (!meta || !item || item.kind !== 'article') return;
        const current = new Set(getActiveSectionsForItem(meta, item).map((s) => s.id));
        cb.checked ? current.add(secId) : current.delete(secId);
        item.includedSectionIds = Array.from(current);
        delete item.excludedSectionIds;
        persistRecipe();
        renderOutline();
        renderStats();
        renderPreview();
      });
    });

    container.querySelectorAll<HTMLButtonElement>('[data-sec-all]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.secAll!;
        const meta = articleMap.get(key);
        const item = recipe.items.find((it) => it.kind === 'article' && it.key === key);
        if (!meta || !item || item.kind !== 'article') return;
        item.includedSectionIds = meta.sections.map((s) => s.id);
        delete item.excludedSectionIds;
        persistRecipe();
        renderOutline();
        renderStats();
        renderPreview();
      });
    });

    container.querySelectorAll<HTMLButtonElement>('[data-sec-none]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.secNone!;
        const item = recipe.items.find((it) => it.kind === 'article' && it.key === key);
        if (!item || item.kind !== 'article') return;
        item.includedSectionIds = [];
        delete item.excludedSectionIds;
        persistRecipe();
        renderOutline();
        renderStats();
        renderPreview();
      });
    });

    container.querySelectorAll<HTMLButtonElement>('[data-sec-reset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.secReset!;
        const item = recipe.items.find((it) => it.kind === 'article' && it.key === key);
        if (!item || item.kind !== 'article') return;
        delete item.includedSectionIds;
        delete item.excludedSectionIds;
        persistRecipe();
        renderOutline();
        renderStats();
        renderPreview();
      });
    });
  };

  const renderStats = () => {
    const stats = computeBookStats();
    const set = (id: string, text: string) => {
      const el = document.getElementById(id);
      if (el) el.textContent = text;
    };
    set('eb-stat-articles', `${stats.articles} 篇`);
    set('eb-stat-sections', `${stats.sections} 节`);
    set('eb-stat-words', `${stats.words.toLocaleString()} 字`);
    set('eb-stat-pages', `约 ${stats.estPages} 页`);
    set('eb-stat-read', `${stats.readMinutes} 分钟`);
    set('eb-basket-import-count', String(readBasket().length));
  };

  const assembleBookHtml = async (forExport = false, inlineImages = false): Promise<string> => {
    const stats = computeBookStats();
    const articleItems = recipe.items.filter((it): it is Extract<BookRecipeItem, { kind: 'article' }> => it.kind === 'article');
    const metas = articleItems.map((it) => articleMap.get(it.key)).filter((m): m is BookArticleMeta => Boolean(m));

    // Fetch required chunks in parallel (for live preview cap to first 8 when tab !== 'all' or load all on export)
    const fetchList = forExport ? metas : metas;
    await Promise.all(fetchList.map((m) => fetchChunk(m)));

    const dates = metas.map((m) => m.date).filter((d): d is string => Boolean(d)).sort();
    const dateRange = dates.length > 0 ? `${dates[0]} ~ ${dates[dates.length - 1]}` : new Date().toISOString().slice(0, 10);

    const coverHtml = `
      <section class="ebook-cover" id="eb-cover">
        <div class="ebook-cover-badge">${escapeHtml(recipe.author || 'BaoyLab')} · 定制电子书</div>
        <div>
          <h1>${escapeHtml(recipe.title || '未命名电子书')}</h1>
          <p class="subtitle">${escapeHtml(recipe.subtitle || '')}</p>
        </div>
        <div class="ebook-cover-meta">
          <span>收录 ${stats.articles} 篇 / ${stats.sections} 节</span>
          <span>${stats.words.toLocaleString()} 字 · 约 ${stats.estPages} 页</span>
          <span>时间范围 ${escapeHtml(dateRange)}</span>
        </div>
      </section>
    `;

    const colophonHtml = recipe.appendix.colophon
      ? `
      <section class="ebook-page">
        <h2 style="margin-top:0">出版信息与编排说明</h2>
        <p>${escapeHtml(recipe.description || recipe.subtitle || '')}</p>
        <ul>
          <li><strong>编者 / 来源</strong>：${escapeHtml(recipe.author || 'BaoyLab')}</li>
          <li><strong>编排模式</strong>：${recipe.mode === 'dynamic' ? '动态规则书单' : '静态手动快照'}</li>
          <li><strong>内容预设</strong>：${escapeHtml(recipe.preset)}（角色：${recipe.enabledRoles.map((r) => ROLE_LABELS[r]).join('、')}）</li>
          <li><strong>生成时间</strong>：${new Date().toLocaleString('zh-CN')}</li>
          <li><strong>统计摘要</strong>：${stats.articles} 篇文章 · ${stats.sections} 小节 · ${stats.words.toLocaleString()} 字 · ${stats.formulas} 个公式 · ${stats.cards} 张卡片</li>
        </ul>
      </section>`
      : '';

    let partIdx = 0;
    let chapIdx = 0;
    const tocEntries: string[] = [];
    const bodyBlocks: string[] = [];
    const tagMap = new Map<string, string[]>();
    const collectedCards: Array<{ title: string; html: string }> = [];
    const collectedFormulas: Array<{ title: string; html: string }> = [];
    const refList: Array<{ title: string; url: string; sourcePath: string }> = [];

    for (const item of recipe.items) {
      if (item.kind === 'part') {
        partIdx++;
        tocEntries.push(`<li class="ebook-toc-part">第 ${partIdx} 卷 · ${escapeHtml(item.title)}</li>`);
        bodyBlocks.push(`
          <section class="ebook-part" id="part-${partIdx}">
            <div class="ebook-part-kicker">Part ${partIdx}</div>
            <h2>${escapeHtml(item.title)}</h2>
            ${item.subtitle ? `<p>${escapeHtml(item.subtitle)}</p>` : ''}
          </section>
        `);
        continue;
      }

      const meta = articleMap.get(item.key);
      if (!meta) continue;
      chapIdx++;
      const chunk = chunkCache.get(meta.key);
      const activeSecs = chunk ? getActiveChunkSections(meta, chunk, item) : [];
      const activeWords = activeSecs.reduce((s, x) => s + x.stats.words, 0);

      tocEntries.push(`
        <li class="ebook-toc-item">
          <a href="#chap-${chapIdx}">${chapIdx}. ${escapeHtml(meta.title)}</a>
          <span class="meta">${escapeHtml(meta.date || meta.trackShortName)} · ${activeWords}字</span>
        </li>
      `);

      meta.tags.forEach((t) => {
        const list = tagMap.get(t) || [];
        list.push(`${chapIdx}. ${meta.title}`);
        tagMap.set(t, list);
      });
      refList.push({ title: meta.title, url: meta.url, sourcePath: meta.sourcePath });

      const sectionHtmlParts: string[] = [];
      for (const sec of activeSecs) {
        const filtered = applyElementFiltersToHtml(sec.html, { ...recipe.elements, ...(item.elementsOverride || {}) });
        sectionHtmlParts.push(filtered);

        // Extract appendices
        if (recipe.appendix.cardGallery && sec.role === 'cards') {
          const tpl = document.createElement('template');
          tpl.innerHTML = sec.html;
          tpl.content.querySelectorAll('figure.knowledge-card, .card-gallery img').forEach((node) => {
            collectedCards.push({ title: meta.title, html: node.outerHTML });
          });
        }
        if (recipe.appendix.formulaSheet) {
          const tpl = document.createElement('template');
          tpl.innerHTML = sec.html;
          tpl.content.querySelectorAll('.katex-display').forEach((node) => {
            collectedFormulas.push({ title: `${chapIdx}. ${meta.title} · ${sec.heading}`, html: node.outerHTML });
          });
        }
      }

      bodyBlocks.push(`
        <article class="ebook-chapter" id="chap-${chapIdx}">
          <header class="ebook-article-header">
            <div class="ebook-article-kicker">
              第 ${chapIdx} 章 · ${escapeHtml(meta.trackName)}${meta.date ? ` · ${escapeHtml(meta.date)}` : ''} · ${escapeHtml(meta.typeLabel)}
            </div>
            <h2>${escapeHtml(meta.title)}</h2>
            ${meta.tags.length > 0 ? `<div style="font-size:12px;color:#64748b">${meta.tags.map((t) => `#${escapeHtml(t)}`).join('  ')}</div>` : ''}
          </header>
          ${item.introNote ? `<div class="ebook-intro-note">编者按：${escapeHtml(item.introNote)}</div>` : ''}
          <div class="ebook-body">
            ${sectionHtmlParts.join('\n') || '<p style="color:#94a3b8"><em>（本篇未勾选任何小节内容）</em></p>'}
          </div>
        </article>
      `);
    }

    const tocHtml = recipe.appendix.toc
      ? `
      <section class="ebook-page ebook-toc" id="eb-toc">
        <h2>目录</h2>
        <ul class="ebook-toc-list">${tocEntries.join('')}</ul>
      </section>`
      : '';

    const appendixParts: string[] = [];
    if (recipe.appendix.tagIndex && tagMap.size > 0) {
      const sorted = Array.from(tagMap.entries()).sort((a, b) => b[1].length - a[1].length);
      appendixParts.push(`
        <section class="ebook-page ebook-appendix" id="eb-ap-tags">
          <h2>附录 · 标签索引</h2>
          <div class="ebook-tag-grid">
            ${sorted
              .map(
                ([tag, refs]) => `
                <div class="ebook-tag-card">
                  <strong>#${escapeHtml(tag)}</strong> <span style="opacity:0.65">(${refs.length})</span>
                  <div style="margin-top:4px;font-size:12px;opacity:0.82">${refs.map((r) => escapeHtml(r)).join('；')}</div>
                </div>`
              )
              .join('')}
          </div>
        </section>
      `);
    }
    if (recipe.appendix.formulaSheet && collectedFormulas.length > 0) {
      appendixParts.push(`
        <section class="ebook-page ebook-appendix" id="eb-ap-formulas">
          <h2>附录 · 核心公式速查表（共 ${collectedFormulas.length} 式）</h2>
          ${collectedFormulas
            .map(
              (f) => `<div class="ebook-formula-item"><div class="ebook-formula-src">${escapeHtml(f.title)}</div>${f.html}</div>`
            )
            .join('')}
        </section>
      `);
    }
    if (recipe.appendix.cardGallery && collectedCards.length > 0) {
      appendixParts.push(`
        <section class="ebook-page ebook-appendix" id="eb-ap-cards">
          <h2>附录 · 知识卡片画廊（共 ${collectedCards.length} 张）</h2>
          <div class="card-gallery">
            ${collectedCards.map((c) => c.html).join('')}
          </div>
        </section>
      `);
    }
    if (recipe.appendix.references && refList.length > 0) {
      appendixParts.push(`
        <section class="ebook-page ebook-appendix" id="eb-ap-refs">
          <h2>附录 · 收录篇目与来源路径</h2>
          <ol style="font-size:13px;line-height:1.8">
            ${refList
              .map(
                (r) =>
                  `<li><strong>${escapeHtml(r.title)}</strong> — <code>${escapeHtml(r.sourcePath)}</code></li>`
              )
              .join('')}
          </ol>
        </section>
      `);
    }

    let html = '';
    if (!forExport && previewTab === 'cover') {
      html = coverHtml + colophonHtml;
    } else if (!forExport && previewTab === 'toc') {
      html = tocHtml || '<div class="ebook-page"><p>已关闭目录页</p></div>';
    } else if (!forExport && previewTab === 'body') {
      html = bodyBlocks.join('\n') || '<div class="ebook-page"><p>请先选择至少一篇文章。</p></div>';
    } else if (!forExport && previewTab === 'appendix') {
      html = appendixParts.join('\n') || '<div class="ebook-page"><p>暂无可生成的附录内容。</p></div>';
    } else {
      html = [coverHtml, colophonHtml, tocHtml, bodyBlocks.join('\n'), appendixParts.join('\n')].join('\n');
    }

    if (inlineImages && recipe.style.imageMode === 'inline') {
      html = await inlineLocalImages(html);
    }

    return html;
  };

  const inlineLocalImages = async (html: string): Promise<string> => {
    const tpl = document.createElement('template');
    tpl.innerHTML = html;
    const imgs = Array.from(tpl.content.querySelectorAll<HTMLImageElement>('img'));
    await Promise.all(
      imgs.map(async (img) => {
        const src = img.getAttribute('src') || '';
        if (!src || src.startsWith('data:') || src.startsWith('http://') || src.startsWith('https://')) return;
        try {
          const res = await fetch(src);
          if (!res.ok) return;
          const blob = await res.blob();
          const dataUrl = await new Promise<string>((resolve) => {
            const reader = new FileReader();
            reader.onloadend = () => resolve(String(reader.result));
            reader.readAsDataURL(blob);
          });
          img.setAttribute('src', dataUrl);
        } catch {
          // Keep original src on failure
        }
      })
    );
    return tpl.innerHTML;
  };

  let previewSeq = 0;
  const renderPreview = async () => {
    const frame = document.getElementById('eb-preview-content');
    if (!frame) return;
    const mySeq = ++previewSeq;

    if (recipe.items.length === 0) {
      frame.innerHTML = `<div class="p-10 text-center text-sm text-[var(--text-muted)]">在左侧选择文章后，这里将实时呈现电子书封面、目录、正文与附录预览。</div>`;
      return;
    }

    frame.innerHTML = `<div class="p-8 text-center text-xs text-[var(--text-muted)]">正在加载文章切片与公式排版…</div>`;
    const bodyHtml = await assembleBookHtml(false, false);
    if (mySeq !== previewSeq) return;

    const css = buildStandaloneBookCss(recipe.style, false);
    frame.innerHTML = `<style>${css.replace(/body\s*\{[^}]*\}/, '').replace(/\.ebook-shell\s*\{[^}]*\}/, '.ebook-shell{width:100%;box-shadow:none;}')}</style>
      <div class="ebook-shell rounded-xl overflow-hidden border border-[var(--border-subtle)]">${bodyHtml}</div>`;
  };

  const exportPrintPdf = async () => {
    if (recipe.items.length === 0) {
      toast('请先选择至少一篇文章', 'warn');
      return;
    }
    toast('正在生成打印排版视图…', 'info');
    const bodyHtml = await assembleBookHtml(true, false);
    const katexLink = `<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/katex.min.css" crossorigin="anonymous" />`;
    const doc = `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>${escapeHtml(recipe.title)}</title>
  ${katexLink}
  <style>${buildStandaloneBookCss(recipe.style, true)}</style>
</head>
<body>
  <div class="ebook-no-print" style="position:sticky;top:0;z-index:10;background:#0f172a;color:#fff;padding:10px 20px;display:flex;align-items:center;justify-content:space-between;font-family:system-ui,sans-serif;font-size:13px;">
    <span>🖨️ 已就绪：请在打印对话框选择「另存为 PDF」并开启「背景图形」以保留封面渐变。</span>
    <button onclick="window.print()" style="background:#4f46e5;color:#fff;border:none;padding:6px 14px;border-radius:8px;cursor:pointer;font-weight:600;">立即打印 / 另存 PDF</button>
  </div>
  <div class="ebook-shell">${bodyHtml}</div>
</body>
</html>`;
    const win = window.open('', '_blank');
    if (!win) {
      downloadBlob(doc, `${slugFileName(recipe.title)}-print.html`, 'text/html;charset=utf-8');
      toast('弹窗被拦截，已下载可打印 HTML 文件', 'warn');
      return;
    }
    win.document.open();
    win.document.write(doc);
    win.document.close();
    win.focus();
    setTimeout(() => win.print(), 650);
  };

  const exportStandaloneHtml = async () => {
    if (recipe.items.length === 0) {
      toast('请先选择至少一篇文章', 'warn');
      return;
    }
    toast('正在打包单文件离线 HTML 电子书…', 'info');
    const bodyHtml = await assembleBookHtml(true, recipe.style.imageMode === 'inline');
    const katexLink = `<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/katex.min.css" crossorigin="anonymous" />`;
    const doc = `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(recipe.title)}</title>
  ${katexLink}
  <style>${buildStandaloneBookCss(recipe.style, false)}</style>
</head>
<body>
  <div class="ebook-shell">${bodyHtml}</div>
</body>
</html>`;
    downloadBlob(doc, `${slugFileName(recipe.title)}.html`, 'text/html;charset=utf-8');
    toast('已导出离线 HTML 电子书', 'ok');
  };

  const exportMergedMarkdown = async () => {
    if (recipe.items.length === 0) {
      toast('请先选择至少一篇文章', 'warn');
      return;
    }
    toast('正在合成纯净 Markdown…', 'info');
    const metas = recipe.items
      .filter((it): it is Extract<BookRecipeItem, { kind: 'article' }> => it.kind === 'article')
      .map((it) => articleMap.get(it.key))
      .filter((m): m is BookArticleMeta => Boolean(m));
    await Promise.all(metas.map((m) => fetchChunk(m)));

    const lines: string[] = [
      `# ${recipe.title}`,
      '',
      recipe.subtitle ? `> ${recipe.subtitle}` : '',
      `> 作者：${recipe.author} ｜ 生成时间：${new Date().toISOString().slice(0, 10)}`,
      '',
      '---',
      '',
    ];

    if (recipe.appendix.toc) {
      lines.push('## 目录', '');
      let p = 0;
      let c = 0;
      for (const item of recipe.items) {
        if (item.kind === 'part') {
          p++;
          lines.push(`- **第 ${p} 卷 · ${item.title}**`);
        } else {
          const meta = articleMap.get(item.key);
          if (!meta) continue;
          c++;
          lines.push(`  - ${c}. ${meta.title}${meta.date ? ` (${meta.date})` : ''}`);
        }
      }
      lines.push('', '---', '');
    }

    let p = 0;
    let c = 0;
    for (const item of recipe.items) {
      if (item.kind === 'part') {
        p++;
        lines.push(`# 第 ${p} 卷 · ${item.title}`, '');
        continue;
      }
      const meta = articleMap.get(item.key);
      if (!meta) continue;
      c++;
      const chunk = chunkCache.get(meta.key);
      const activeSecs = chunk ? getActiveChunkSections(meta, chunk, item) : [];
      lines.push(`# ${c}. ${meta.title}`, '');
      if (meta.date || meta.tags.length > 0) {
        lines.push(`_${[meta.date, meta.trackName, meta.tags.map((t) => `#${t}`).join(' ')].filter(Boolean).join(' · ')}_`, '');
      }
      if (item.introNote) {
        lines.push(`> 编者按：${item.introNote}`, '');
      }
      for (const sec of activeSecs) {
        const cleaned = applyElementFiltersToMarkdown(sec.markdown, { ...recipe.elements, ...(item.elementsOverride || {}) });
        if (cleaned) lines.push(cleaned, '');
      }
      lines.push('---', '');
    }

    downloadBlob(lines.join('\n'), `${slugFileName(recipe.title)}.md`, 'text/markdown;charset=utf-8');
    toast('已导出纯净 Markdown 文件', 'ok');
  };

  const renderAll = () => {
    renderFilterChips();
    renderDynamicSyncHint();
    renderCandidates();
    renderOutline();
    renderStats();
    renderPreview();
  };

  const setMobilePane = (pane: typeof mobilePane) => {
    mobilePane = pane;
    document.querySelectorAll<HTMLElement>('[data-eb-pane]').forEach((el) => {
      el.dataset.active = el.dataset.ebPane === pane ? 'true' : 'false';
    });
    document.querySelectorAll<HTMLButtonElement>('[data-eb-mobile-tab]').forEach((btn) => {
      btn.dataset.active = btn.dataset.ebMobileTab === pane ? 'true' : 'false';
    });
  };

  const bindEvents = () => {
    document.querySelectorAll<HTMLButtonElement>('[data-eb-mobile-tab]').forEach((btn) => {
      btn.addEventListener('click', () => setMobilePane(btn.dataset.ebMobileTab as typeof mobilePane));
    });

    const bindInput = (id: string, cb: (val: string) => void) => {
      document.getElementById(id)?.addEventListener('input', (e) => {
        cb((e.target as HTMLInputElement).value);
        persistRecipe();
      });
    };

    bindInput('eb-title', (v) => {
      recipe.title = v;
      renderPreview();
    });
    bindInput('eb-subtitle', (v) => {
      recipe.subtitle = v;
      renderPreview();
    });
    bindInput('eb-author', (v) => {
      recipe.author = v;
      renderPreview();
    });
    bindInput('eb-filter-query', (v) => {
      recipe.filter.query = v;
      renderCandidates();
      renderDynamicSyncHint();
    });
    bindInput('eb-filter-from', (v) => {
      recipe.filter.dateFrom = v;
      renderCandidates();
      renderDynamicSyncHint();
    });
    bindInput('eb-filter-to', (v) => {
      recipe.filter.dateTo = v;
      renderCandidates();
      renderDynamicSyncHint();
    });
    bindInput('eb-filter-week', (v) => {
      recipe.filter.week = v;
      renderCandidates();
      renderDynamicSyncHint();
    });

    document.getElementById('eb-filter-tagmode')?.addEventListener('change', (e) => {
      recipe.filter.tagMode = (e.target as HTMLSelectElement).value as 'or' | 'and';
      persistRecipe();
      renderCandidates();
    });
    document.getElementById('eb-filter-cards')?.addEventListener('change', (e) => {
      recipe.filter.onlyWithCards = (e.target as HTMLInputElement).checked;
      persistRecipe();
      renderCandidates();
    });

    document.getElementById('eb-mode')?.addEventListener('change', (e) => {
      recipe.mode = (e.target as HTMLSelectElement).value as 'static' | 'dynamic';
      persistRecipe();
      renderDynamicSyncHint();
    });

    document.getElementById('eb-theme')?.addEventListener('change', (e) => {
      recipe.style.theme = (e.target as HTMLSelectElement).value as BookStyleOptions['theme'];
      persistRecipe();
      renderPreview();
    });
    document.getElementById('eb-pagesize')?.addEventListener('change', (e) => {
      recipe.style.pageSize = (e.target as HTMLSelectElement).value as BookStyleOptions['pageSize'];
      persistRecipe();
      renderStats();
      renderPreview();
    });
    document.getElementById('eb-fontsize')?.addEventListener('input', (e) => {
      recipe.style.fontSize = Number((e.target as HTMLInputElement).value) || 15;
      persistRecipe();
      renderStats();
      renderPreview();
    });
    document.getElementById('eb-imagemode')?.addEventListener('change', (e) => {
      recipe.style.imageMode = (e.target as HTMLSelectElement).value as BookStyleOptions['imageMode'];
      persistRecipe();
    });

    document.getElementById('eb-preset')?.addEventListener('change', (e) => {
      const preset = (e.target as HTMLSelectElement).value as BookRecipe['preset'];
      recipe.preset = preset;
      if (preset !== 'custom') {
        recipe.enabledRoles = [...PRESET_ROLES[preset]];
        syncFormInputs();
      }
      persistRecipe();
      renderOutline();
      renderStats();
      renderPreview();
    });

    ALL_ROLES.forEach((role) => {
      document.getElementById(`eb-role-${role}`)?.addEventListener('change', (e) => {
        const checked = (e.target as HTMLInputElement).checked;
        const set = new Set(recipe.enabledRoles);
        checked ? set.add(role) : set.delete(role);
        recipe.enabledRoles = Array.from(set);
        recipe.preset = 'custom';
        syncFormInputs();
        persistRecipe();
        renderOutline();
        renderStats();
        renderPreview();
      });
    });

    (['formulas', 'codeBlocks', 'tables', 'images', 'cards', 'blockquotes'] as (keyof BookElementFilters)[]).forEach((k) => {
      document.getElementById(`eb-el-${k}`)?.addEventListener('change', (e) => {
        recipe.elements[k] = (e.target as HTMLInputElement).checked;
        persistRecipe();
        renderStats();
        renderPreview();
      });
    });

    (['toc', 'colophon', 'tagIndex', 'cardGallery', 'formulaSheet', 'references'] as (keyof BookAppendixOptions)[]).forEach((k) => {
      document.getElementById(`eb-ap-${k}`)?.addEventListener('change', (e) => {
        recipe.appendix[k] = (e.target as HTMLInputElement).checked;
        persistRecipe();
        renderStats();
        renderPreview();
      });
    });

    document.getElementById('eb-add-filtered-btn')?.addEventListener('click', () => {
      const filtered = getFilteredArticles();
      const existing = getSelectedArticleKeys();
      let added = 0;
      filtered.forEach((a) => {
        if (!existing.has(a.key)) {
          recipe.items.push({ kind: 'article', key: a.key });
          added++;
        }
      });
      persistRecipe();
      renderAll();
      toast(added > 0 ? `已批量加入 ${added} 篇文章` : '筛选结果已在书单中', added > 0 ? 'ok' : 'info');
    });

    document.getElementById('eb-sort-date-btn')?.addEventListener('click', () => {
      recipe.items.sort((a, b) => {
        if (a.kind !== 'article' || b.kind !== 'article') return 0;
        const da = articleMap.get(a.key)?.date || '9999-99-99';
        const db = articleMap.get(b.key)?.date || '9999-99-99';
        return da.localeCompare(db);
      });
      persistRecipe();
      renderOutline();
      renderPreview();
      toast('已按时间正序排列', 'ok');
    });

    document.getElementById('eb-add-part-btn')?.addEventListener('click', () => {
      recipe.items.unshift({ kind: 'part', id: `part-${Date.now()}`, title: '新分卷标题' });
      persistRecipe();
      renderOutline();
      renderPreview();
    });

    document.getElementById('eb-clear-items-btn')?.addEventListener('click', () => {
      if (recipe.items.length === 0) return;
      recipe.items = [];
      persistRecipe();
      renderAll();
      toast('已清空书单', 'info');
    });

    document.getElementById('eb-import-basket-btn')?.addEventListener('click', () => {
      const basket = readBasket();
      if (basket.length === 0) {
        toast('制书篮当前为空，可在文章页点击「加入制书篮」收藏', 'warn');
        return;
      }
      const existing = getSelectedArticleKeys();
      let added = 0;
      basket.forEach((key) => {
        if (!existing.has(key) && articleMap.has(key)) {
          recipe.items.push({ kind: 'article', key });
          added++;
        }
      });
      persistRecipe();
      renderAll();
      toast(`已从制书篮导入 ${added} 篇文章`, 'ok');
    });

    document.getElementById('eb-reset-filter-btn')?.addEventListener('click', () => {
      recipe.filter = defaultRecipe().filter;
      syncFormInputs();
      persistRecipe();
      renderFilterChips();
      renderCandidates();
      renderDynamicSyncHint();
    });

    document.querySelectorAll<HTMLButtonElement>('[data-eb-preview-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        previewTab = btn.dataset.ebPreviewTab as typeof previewTab;
        document.querySelectorAll<HTMLButtonElement>('[data-eb-preview-tab]').forEach((b) => {
          b.dataset.active = b === btn ? 'true' : 'false';
        });
        renderPreview();
      });
    });

    document.getElementById('eb-export-pdf-btn')?.addEventListener('click', exportPrintPdf);
    document.getElementById('eb-export-html-btn')?.addEventListener('click', exportStandaloneHtml);
    document.getElementById('eb-export-md-btn')?.addEventListener('click', exportMergedMarkdown);
    document.getElementById('eb-export-recipe-btn')?.addEventListener('click', () => {
      downloadBlob(JSON.stringify(recipe, null, 2), `${slugFileName(recipe.title)}.recipe.json`, 'application/json');
      toast('已导出 book-recipe.json 配方', 'ok');
    });
    document.getElementById('eb-share-link-btn')?.addEventListener('click', async () => {
      const url = `${window.location.origin}${window.location.pathname}#recipe=${encodeRecipeToHash(recipe)}`;
      try {
        await navigator.clipboard.writeText(url);
        toast('已复制配方分享链接', 'ok');
      } catch {
        prompt('复制以下链接分享配方：', url);
      }
    });

    document.getElementById('eb-import-recipe-input')?.addEventListener('change', async (e) => {
      const file = (e.target as HTMLInputElement).files?.[0];
      if (!file) return;
      try {
        const parsed = JSON.parse(await file.text()) as BookRecipe;
        if (!parsed || !Array.isArray(parsed.items)) throw new Error('格式无效');
        recipe = { ...defaultRecipe(), ...parsed };
        persistRecipe();
        syncFormInputs();
        renderAll();
        toast(`已导入配方：${recipe.title}`, 'ok');
      } catch {
        toast('配方 JSON 格式无效，请检查文件', 'warn');
      }
      (e.target as HTMLInputElement).value = '';
    });

    window.addEventListener('baoylab:basket-change', renderStats);
  };

  loadInitialRecipe();
  bindEvents();
  setMobilePane('compose');

  fetch(manifestUrl)
    .then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.json() as Promise<BookManifest>;
    })
    .then((data) => {
      manifest = data;
      data.articles.forEach((a) => articleMap.set(a.key, a));
      // If user has an empty initial draft, pre-load a sensible first official recipe or newest 3 notes
      if (recipe.items.length === 0 && !localStorage.getItem(RECIPE_STORAGE_KEY)) {
        const firstOfficial = data.officialRecipes[0];
        if (firstOfficial && firstOfficial.items.length > 0) {
          recipe = JSON.parse(JSON.stringify(firstOfficial)) as BookRecipe;
        }
      }
      syncFormInputs();
      renderOfficialShelf();
      renderAll();
    })
    .catch(() => {
      const list = document.getElementById('eb-candidate-list');
      if (list) list.innerHTML = `<div class="p-6 text-center text-xs text-rose-500">加载书库索引失败，请刷新重试。</div>`;
    });
}

export interface SearchEntry {
  title: string;
  category: string;
  url: string;
  excerpt: string;
  tags: string[];
  content: string;
}

export interface SearchController {
  open(): Promise<void>;
  close(): void;
}

function escapeHtml(str: string): string {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function highlightPlainText(text: string, query: string): string {
  const q = query.trim();
  if (!q) return escapeHtml(text);
  const lowerText = text.toLowerCase();
  const lowerQ = q.toLowerCase();
  const parts: string[] = [];
  let cursor = 0;
  while (cursor < text.length) {
    const idx = lowerText.indexOf(lowerQ, cursor);
    if (idx === -1) {
      parts.push(escapeHtml(text.slice(cursor)));
      break;
    }
    if (idx > cursor) parts.push(escapeHtml(text.slice(cursor, idx)));
    parts.push(
      `<mark class="bg-indigo-100 text-indigo-800 dark:bg-indigo-500/30 dark:text-indigo-200 rounded px-0.5">${escapeHtml(
        text.slice(idx, idx + q.length)
      )}</mark>`
    );
    cursor = idx + q.length;
  }
  return parts.join('');
}

function buildSnippet(item: SearchEntry, query: string): string {
  const q = query.toLowerCase();
  const source = item.content || item.excerpt || '';
  const idx = source.toLowerCase().indexOf(q);
  let snippet = item.excerpt || source.slice(0, 110);
  if (idx >= 0) {
    const start = Math.max(0, idx - 36);
    const end = Math.min(source.length, idx + q.length + 72);
    snippet = (start > 0 ? '…' : '') + source.slice(start, end) + (end < source.length ? '…' : '');
  }
  return highlightPlainText(snippet, query);
}

export function initSearch(searchIndexUrl: string): SearchController {
  const searchModal = document.getElementById('search-modal');
  const openSearchBtn = document.getElementById('open-search-btn');
  const closeSearchBtn = document.getElementById('close-search-btn');
  const searchInput = document.getElementById('search-input') as HTMLInputElement | null;
  const searchResults = document.getElementById('search-results');

  let searchCache: SearchEntry[] | null = null;
  let activeResultIdx = -1;
  let debounceTimer: ReturnType<typeof setTimeout> | undefined;

  async function loadIndex(): Promise<SearchEntry[]> {
    if (searchCache) return searchCache;
    try {
      const res = await fetch(searchIndexUrl);
      searchCache = (await res.json()) as SearchEntry[];
    } catch {
      searchCache = [];
    }
    return searchCache;
  }

  function highlightActiveResult() {
    const links = searchResults?.querySelectorAll<HTMLAnchorElement>('a[data-search-item]');
    if (!links) return;
    links.forEach((el, i) => {
      el.classList.toggle('bg-[var(--bg-subtle)]', i === activeResultIdx);
      if (i === activeResultIdx) el.scrollIntoView({ block: 'nearest' });
    });
  }

  function renderResults(items: SearchEntry[], query: string) {
    if (!searchResults) return;
    activeResultIdx = -1;
    if (!query.trim()) {
      searchResults.innerHTML =
        '<p class="p-4 text-xs text-center text-[var(--text-muted)]">输入关键词开始全文检索（支持 ↑↓ 方向键与 Enter 直达）</p>';
      return;
    }
    if (items.length === 0) {
      searchResults.innerHTML =
        '<p class="p-6 text-sm text-center text-[var(--text-muted)]">未找到相关记录</p>';
      return;
    }
    searchResults.innerHTML = items
      .slice(0, 14)
      .map(
        (item) => `
        <a data-search-item href="${escapeHtml(item.url)}" class="block px-3.5 py-3 rounded-xl hover:bg-[var(--bg-subtle)] transition-colors">
          <div class="flex items-center justify-between gap-2 mb-1">
            <span class="text-sm font-semibold text-[var(--text-primary)] line-clamp-1">${highlightPlainText(item.title, query)}</span>
            <span class="text-[11px] px-2 py-0.5 rounded-full bg-[var(--bg-subtle)] text-[var(--text-muted)] shrink-0">${escapeHtml(item.category)}</span>
          </div>
          <p class="text-xs text-[var(--text-muted)] line-clamp-2">${buildSnippet(item, query)}</p>
        </a>`
      )
      .join('');
  }

  async function runQuery(raw: string) {
    const q = raw.toLowerCase();
    const data = await loadIndex();
    if (!q) {
      renderResults([], '');
      return;
    }
    const matched = data.filter(
      (item) =>
        (item.title || '').toLowerCase().includes(q) ||
        (item.excerpt || '').toLowerCase().includes(q) ||
        (item.category || '').toLowerCase().includes(q) ||
        (item.tags || []).some((t) => String(t).toLowerCase().includes(q)) ||
        (item.content || '').toLowerCase().includes(q)
    );
    renderResults(matched, raw);
  }

  async function open() {
    searchModal?.classList.remove('hidden');
    searchModal?.classList.add('flex');
    searchInput?.focus();
    await loadIndex();
  }

  function close() {
    searchModal?.classList.add('hidden');
    searchModal?.classList.remove('flex');
  }

  openSearchBtn?.addEventListener('click', () => void open());
  closeSearchBtn?.addEventListener('click', close);
  searchModal?.addEventListener('click', (e) => {
    if (e.target === searchModal) close();
  });

  searchInput?.addEventListener('input', (e) => {
    const raw = (e.target as HTMLInputElement).value.trim();
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(() => {
      void runQuery(raw);
    }, 120);
  });

  searchInput?.addEventListener('keydown', (e) => {
    const links = searchResults?.querySelectorAll<HTMLAnchorElement>('a[data-search-item]');
    if (!links || links.length === 0) return;
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      activeResultIdx = (activeResultIdx + 1) % links.length;
      highlightActiveResult();
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      activeResultIdx = (activeResultIdx - 1 + links.length) % links.length;
      highlightActiveResult();
    } else if (e.key === 'Enter' && activeResultIdx >= 0) {
      e.preventDefault();
      links[activeResultIdx].click();
    }
  });

  return { open, close };
}

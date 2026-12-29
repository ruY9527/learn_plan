import { initMermaidModal, renderMermaidDiagrams } from './mermaid-client';
import { initSearch } from './search-client';
import { enhanceInteractiveWidgets } from './interactive-client';
import { initBasketButtons, updateNavBasketBadges } from './ebook-client';

function initSiteShell() {
  const searchIndexUrl = document.documentElement.dataset.searchIndex || '/learn_plan/search-index.json';
  const search = initSearch(searchIndexUrl);
  const mermaidModal = initMermaidModal();

  // Theme toggle
  const themeBtn = document.getElementById('theme-toggle-btn');
  themeBtn?.addEventListener('click', () => {
    const isDark = document.documentElement.classList.toggle('dark');
    localStorage.setItem('theme', isDark ? 'dark' : 'light');
    renderMermaidDiagrams();
  });

  // Reading progress bar
  const readBar = document.getElementById('read-progress');
  if (readBar) {
    window.addEventListener(
      'scroll',
      () => {
        const scrollTop = window.scrollY;
        const docHeight = document.documentElement.scrollHeight - window.innerHeight;
        const pct = docHeight > 0 ? Math.min(100, (scrollTop / docHeight) * 100) : 0;
        readBar.style.width = `${pct}%`;
      },
      { passive: true }
    );
  }

  // Mobile drawer
  const menuBtn = document.getElementById('mobile-menu-btn');
  const drawer = document.getElementById('mobile-drawer');
  const iconOpen = document.getElementById('menu-icon-open');
  const iconClose = document.getElementById('menu-icon-close');
  menuBtn?.addEventListener('click', () => {
    const isHidden = drawer?.classList.toggle('hidden');
    menuBtn.setAttribute('aria-expanded', String(!isHidden));
    iconOpen?.classList.toggle('hidden', !isHidden);
    iconClose?.classList.toggle('hidden', Boolean(isHidden));
  });

  // Lightbox
  let galleryImgs: HTMLImageElement[] = [];
  let galleryIdx = -1;
  const lightbox = document.getElementById('lightbox');
  const lightboxImg = document.getElementById('lightbox-img') as HTMLImageElement | null;
  const lightboxCaption = document.getElementById('lightbox-caption');
  const lightboxPrev = document.getElementById('lightbox-prev');
  const lightboxNext = document.getElementById('lightbox-next');

  function showLightboxAt(idx: number) {
    if (!lightbox || !lightboxImg || galleryImgs.length === 0) return;
    galleryIdx = (idx + galleryImgs.length) % galleryImgs.length;
    const img = galleryImgs[galleryIdx];
    lightboxImg.src = img.src;
    lightboxImg.alt = img.alt;
    if (lightboxCaption) {
      lightboxCaption.textContent = img.alt
        ? `${galleryIdx + 1} / ${galleryImgs.length} · ${img.alt}`
        : `${galleryIdx + 1} / ${galleryImgs.length}`;
    }
    lightbox.classList.remove('hidden');
    lightbox.classList.add('flex');
  }

  function closeLightbox() {
    lightbox?.classList.add('hidden');
    lightbox?.classList.remove('flex');
  }

  // Global keyboard shortcuts
  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      void search.open();
    } else if (e.key === 'Escape') {
      search.close();
      closeLightbox();
      mermaidModal.close();
    } else if (mermaidModal.isOpen()) {
      if (e.key === '+' || e.key === '=') {
        e.preventDefault();
        mermaidModal.zoomIn();
      } else if (e.key === '-') {
        e.preventDefault();
        mermaidModal.zoomOut();
      } else if (e.key === '0') {
        e.preventDefault();
        mermaidModal.fit();
      }
    } else if (lightbox && !lightbox.classList.contains('hidden')) {
      if (e.key === 'ArrowLeft') showLightboxAt(galleryIdx - 1);
      if (e.key === 'ArrowRight') showLightboxAt(galleryIdx + 1);
    }
  });

  // Enhance prose tables, code blocks, Mermaid diagrams, and images
  const enhanceProse = () => {
    document.querySelectorAll('.prose-academic table').forEach((table) => {
      if (table.parentElement?.classList.contains('table-wrap')) return;
      const wrapper = document.createElement('div');
      wrapper.className = 'table-wrap';
      table.parentNode?.insertBefore(wrapper, table);
      wrapper.appendChild(table);
    });

    const mermaidPres: HTMLPreElement[] = [];
    document.querySelectorAll<HTMLPreElement>('.prose-academic pre').forEach((pre) => {
      const lang = (pre.getAttribute('data-language') || '').toLowerCase();
      if (lang === 'mermaid') {
        mermaidPres.push(pre);
        return;
      }
      if (lang === 'il-sim' || lang === 'il-quiz') {
        return;
      }
      if (pre.querySelector('.copy-code-btn')) return;
      const rawCode = pre.querySelector('code')?.textContent || pre.textContent || '';
      const copyCode = async (targetBtn: HTMLButtonElement, defaultLabel: string) => {
        try {
          await navigator.clipboard.writeText(rawCode);
          targetBtn.textContent = '已复制';
          setTimeout(() => {
            targetBtn.textContent = defaultLabel;
          }, 1500);
        } catch {
          targetBtn.textContent = '失败';
        }
      };

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'copy-code-btn';
      btn.textContent = '复制';
      btn.addEventListener('click', () => void copyCode(btn, '复制'));
      pre.appendChild(btn);

      // Collapse multi-line code blocks by default (keep short snippets & text/ASCII diagrams open)
      const isPlainDiagram = lang === '' || lang === 'text' || lang === 'plaintext' || lang === 'ascii';
      const lineCount = rawCode.replace(/\r?\n$/, '').split(/\r?\n/).length;
      if (!isPlainDiagram && lineCount >= 8 && !pre.closest('details')) {
        const details = document.createElement('details');
        details.className = 'il-code-fold';

        const summary = document.createElement('summary');
        summary.className = 'il-code-summary';

        const langBadge = document.createElement('span');
        langBadge.className = 'il-code-lang';
        langBadge.textContent = lang.toUpperCase();

        const labelEl = document.createElement('span');
        labelEl.className = 'il-code-label';
        const closedText = `点击展开查看完整代码（${lineCount} 行）`;
        const openText = `收起代码（${lineCount} 行）`;
        labelEl.textContent = closedText;

        const quickCopy = document.createElement('button');
        quickCopy.type = 'button';
        quickCopy.className = 'il-code-copy';
        quickCopy.textContent = '复制代码';
        quickCopy.addEventListener('click', (e) => {
          e.preventDefault();
          e.stopPropagation();
          void copyCode(quickCopy, '复制代码');
        });

        summary.append(langBadge, labelEl, quickCopy);
        details.addEventListener('toggle', () => {
          labelEl.textContent = details.open ? openText : closedText;
        });

        pre.parentNode?.insertBefore(details, pre);
        details.append(summary, pre);
      }
    });

    if (mermaidPres.length > 0) {
      mermaidPres.forEach((pre) => {
        const frame = document.createElement('div');
        frame.className = 'mermaid-frame';

        const zoomBtn = document.createElement('button');
        zoomBtn.type = 'button';
        zoomBtn.className = 'mermaid-zoom-btn';
        zoomBtn.setAttribute('aria-label', '放大查看图表');
        zoomBtn.innerHTML =
          '<svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5M11 8v6M8 11h6" stroke-linecap="round"/></svg><span>放大查看</span>';

        const div = document.createElement('div');
        div.className = 'mermaid flex justify-center overflow-x-auto';
        div.dataset.mermaidSource = pre.querySelector('code')?.textContent || pre.textContent || '';
        div.textContent = div.dataset.mermaidSource;

        zoomBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          const svg = div.querySelector('svg');
          if (svg) mermaidModal.open(svg);
        });

        frame.appendChild(zoomBtn);
        frame.appendChild(div);
        pre.replaceWith(frame);
      });
      renderMermaidDiagrams();
    }

    enhanceInteractiveWidgets(document);
    initBasketButtons();
    updateNavBasketBadges();

    galleryImgs = Array.from(document.querySelectorAll<HTMLImageElement>('.prose-academic img'));
    galleryImgs.forEach((img, idx) => {
      img.addEventListener('click', () => showLightboxAt(idx));
    });
  };

  document.addEventListener('click', (e) => {
    const target = e.target;
    if (!(target instanceof Element)) return;
    const mermaidEl = target.closest('.mermaid');
    if (!mermaidEl || mermaidEl.closest('#mermaid-modal')) return;
    const svg = mermaidEl.querySelector('svg');
    if (svg) mermaidModal.open(svg);
  });

  lightboxPrev?.addEventListener('click', (e) => {
    e.stopPropagation();
    showLightboxAt(galleryIdx - 1);
  });
  lightboxNext?.addEventListener('click', (e) => {
    e.stopPropagation();
    showLightboxAt(galleryIdx + 1);
  });
  lightbox?.addEventListener('click', (e) => {
    if (e.target === lightbox || e.target === lightboxImg) closeLightbox();
  });

  window.addEventListener('baoylab:basket-change', updateNavBasketBadges);

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', enhanceProse, { once: true });
  } else {
    enhanceProse();
  }
}

initSiteShell();

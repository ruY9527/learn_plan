interface TocEntry {
  element: HTMLLIElement;
  link: HTMLAnchorElement;
  toggle: HTMLButtonElement | null;
  children: HTMLUListElement | null;
  slug: string;
}

// Geometry respects responsive utilities such as `hidden xl:flex` and hidden tabs alike.
const isVisible = (element: HTMLElement) => !element.closest('[hidden], [aria-hidden="true"]')
  && element.getClientRects().length > 0 && getComputedStyle(element).visibility !== 'hidden';

/** Every listener, heading lookup, filter, and expansion state belongs to one DocView. */
function initTocRoot(root: HTMLElement) {
  if (root.dataset.tocReady) return;
  root.dataset.tocReady = 'true';
  const content = root.querySelector<HTMLElement>('[data-toc-content]');
  if (!content) return;
  const entries: TocEntry[] = Array.from(root.querySelectorAll<HTMLLIElement>('[data-toc-node]')).map((element) => ({
    element,
    slug: element.dataset.tocNode!,
    link: element.querySelector<HTMLAnchorElement>(':scope > [data-toc-row] > [data-toc-link]')!,
    toggle: element.querySelector<HTMLButtonElement>(':scope > [data-toc-row] > [data-toc-toggle]'),
    children: element.querySelector<HTMLUListElement>(':scope > [data-toc-children]'),
  }));
  if (!entries.length) return;
  const headings = Array.from(content.querySelectorAll<HTMLElement>('h2[id], h3[id], h4[id], h5[id]'));
  const headingBySlug = new Map(headings.map((heading) => [heading.id, heading]));
  const expanded = new Set(entries.filter((entry) => entry.toggle?.getAttribute('aria-expanded') === 'true').map((entry) => entry.slug));
  const filters = Array.from(root.querySelectorAll<HTMLInputElement>('[data-toc-filter]'));
  const sheet = root.querySelector<HTMLDialogElement>('[data-toc-sheet]');
  const fab = root.querySelector<HTMLButtonElement>('[data-toc-open]');
  const desktop = root.querySelector<HTMLElement>('[data-toc-desktop]');
  const backToTop = root.querySelector<HTMLButtonElement>('[data-back-to-top]');
  const controller = new AbortController();
  const { signal } = controller;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const desktopMedia = window.matchMedia('(min-width: 80rem)');
  let activeSlug = '';
  let query = '';
  let beforeFilter: Set<string> | undefined;
  let frame = 0;
  let previousOverflow = '';
  let sheetLocked = false;
  let wasVisible = false;

  const renderExpansion = () => {
    for (const entry of entries) {
      if (!entry.toggle || !entry.children) continue;
      const open = expanded.has(entry.slug);
      entry.children.hidden = !open;
      entry.toggle.setAttribute('aria-expanded', String(open));
      entry.toggle.setAttribute('aria-label', `${open ? '折叠' : '展开'}：${entry.link.title}`);
    }
  };

  const revealActive = () => {
    for (const entry of entries.filter((entry) => entry.slug === activeSlug)) {
      // Open its branch and immediate child branches as well as all ancestors.
      if (entry.children) {
        expanded.add(entry.slug);
        for (const child of Array.from(entry.children.children)) {
          const slug = (child as HTMLElement).dataset.tocNode;
          if (slug) expanded.add(slug);
        }
      }
      let ancestor = entry.element.parentElement?.closest<HTMLElement>('[data-toc-node]');
      while (ancestor && root.contains(ancestor)) {
        expanded.add(ancestor.dataset.tocNode!);
        ancestor = ancestor.parentElement?.closest<HTMLElement>('[data-toc-node]');
      }
    }
    renderExpansion();
  };

  const keepActiveInView = (panel: HTMLElement | null) => {
    if (!panel || !isVisible(panel)) return;
    const link = Array.from(panel.querySelectorAll<HTMLAnchorElement>('[data-toc-link]')).find((link) => link.dataset.slug === activeSlug);
    const scroll = panel.querySelector<HTMLElement>('[data-toc-scroll]');
    if (!link || !scroll || !isVisible(link)) return;
    const bounds = scroll.getBoundingClientRect();
    const rect = link.getBoundingClientRect();
    if (rect.top < bounds.top || rect.bottom > bounds.bottom) {
      link.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: reducedMotion.matches ? 'auto' : 'smooth' });
    }
  };

  const releaseSheet = () => {
    if (sheetLocked) document.body.style.overflow = previousOverflow;
    sheetLocked = false;
    fab?.setAttribute('aria-expanded', 'false');
  };
  const closeSheet = (returnFocus = true) => {
    if (!sheet?.open) return;
    sheet.close();
    releaseSheet();
    if (returnFocus && fab && isVisible(fab)) fab.focus({ preventScroll: true });
  };

  const update = () => {
    frame = 0;
    if (!isVisible(root)) {
      if (backToTop) backToTop.hidden = true;
      wasVisible = false;
      closeSheet(false);
      return;
    }
    const becameVisible = !wasVisible;
    wasVisible = true;
    if (backToTop) backToTop.hidden = window.scrollY <= 400;
    if (desktopMedia.matches) closeSheet(false);
    const visibleHeadings = headings.filter(isVisible);
    if (!visibleHeadings.length) return;
    // Heading scroll margins match this line immediately below the sticky page header.
    const readingLine = Number.parseFloat(getComputedStyle(visibleHeadings[0]).scrollMarginTop) || 88;
    let current = visibleHeadings[0];
    for (const heading of visibleHeadings) {
      if (heading.getBoundingClientRect().top <= readingLine + 1) current = heading;
      else break;
    }
    const bounds = content.getBoundingClientRect();
    const start = bounds.top + window.scrollY - readingLine;
    const end = bounds.bottom + window.scrollY - window.innerHeight;
    if (window.scrollY > start && bounds.bottom <= window.innerHeight) current = visibleHeadings[visibleHeadings.length - 1];
    const progress = Math.round(Math.max(0, Math.min(1, (window.scrollY - start) / Math.max(1, end - start))) * 100);
    root.querySelectorAll<HTMLElement>('[data-toc-progress]').forEach((element) => { element.textContent = `${progress}%`; });

    if (activeSlug === current.id && !becameVisible) return;
    activeSlug = current.id;
    for (const entry of entries) {
      const active = entry.slug === activeSlug;
      entry.link.classList.toggle('toc-link-active', active);
      if (active) entry.link.setAttribute('aria-current', 'location');
      else entry.link.removeAttribute('aria-current');
    }
    const name = entries.find((entry) => entry.slug === activeSlug)?.link.title ?? current.textContent ?? '';
    root.querySelectorAll<HTMLElement>('[data-toc-current]').forEach((element) => {
      element.textContent = name;
      element.title = name;
    });
    revealActive();
    keepActiveInView(desktop ?? null);
  };
  const scheduleUpdate = () => { if (!frame) frame = requestAnimationFrame(update); };

  const filterTree = (value: string) => {
    const nextQuery = value.trim().toLocaleLowerCase();
    if (!query && nextQuery) beforeFilter = new Set(expanded);
    if (query && !nextQuery && beforeFilter) {
      expanded.clear();
      beforeFilter.forEach((slug) => expanded.add(slug));
      beforeFilter = undefined;
    }
    query = nextQuery;
    filters.forEach((input) => { input.value = value; });
    // Bottom-up visibility retains precisely the matching nodes and their ancestors.
    for (const entry of [...entries].reverse()) {
      const childMatches = entry.children && Array.from(entry.children.children).some((child) => !(child as HTMLElement).hidden);
      entry.element.hidden = !!query && !entry.link.title.toLocaleLowerCase().includes(query) && !childMatches;
      if (query && childMatches) expanded.add(entry.slug);
    }
    root.querySelectorAll<HTMLElement>('[data-toc-empty]').forEach((empty) => { empty.hidden = entries.some((entry) => !entry.element.hidden); });
    root.querySelectorAll<HTMLButtonElement>('[data-toc-collapse-all]').forEach((button) => { button.disabled = !!query; });
    renderExpansion();
  };

  root.addEventListener('input', (event) => {
    const input = event.target;
    if (input instanceof HTMLInputElement && input.matches('[data-toc-filter]')) filterTree(input.value);
  }, { signal });

  root.addEventListener('click', (event) => {
    if (!(event.target instanceof Element)) return;
    if (event.target.closest('[data-back-to-top]')) window.scrollTo({ top: 0, behavior: reducedMotion.matches ? 'instant' : 'smooth' });
    const toggle = event.target.closest<HTMLButtonElement>('[data-toc-toggle]');
    if (toggle) {
      const slug = toggle.closest<HTMLElement>('[data-toc-node]')!.dataset.tocNode!;
      if (expanded.has(slug)) expanded.delete(slug);
      else expanded.add(slug);
      renderExpansion();
    }
    if (event.target.closest('[data-toc-expand-all], [data-toc-collapse-all]')) {
      const open = !!event.target.closest('[data-toc-expand-all]');
      entries.forEach((entry) => { if (open) expanded.add(entry.slug); else expanded.delete(entry.slug); });
      renderExpansion();
    }
    if (event.target.closest('[data-toc-close]')) closeSheet();
    if (event.target.closest('[data-toc-open]') && sheet && !sheet.open) {
      previousOverflow = document.body.style.overflow;
      sheet.showModal();
      sheetLocked = true;
      document.body.style.overflow = 'hidden';
      fab?.setAttribute('aria-expanded', 'true');
      revealActive();
      keepActiveInView(sheet);
    }
    const link = event.target.closest<HTMLAnchorElement>('[data-toc-link]');
    if (!link || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    const heading = headingBySlug.get(link.dataset.slug!);
    if (!heading || !isVisible(heading)) return;
    event.preventDefault();
    closeSheet(false);
    const inline = root.querySelector<HTMLDetailsElement>('[data-toc-inline]');
    if (inline) inline.open = false;
    // Avoid global ID lookups and hashchange handlers that may belong to a different tab.
    if (window.location.hash !== link.hash) history.pushState(null, '', link.hash);
    heading.scrollIntoView({ block: 'start', behavior: reducedMotion.matches ? 'auto' : 'smooth' });
    heading.setAttribute('tabindex', '-1');
    heading.focus({ preventScroll: true });
    scheduleUpdate();
  }, { signal });

  sheet?.addEventListener('click', (event) => {
    const bounds = sheet.getBoundingClientRect();
    if (event.target === sheet && (event.clientY < bounds.top || event.clientY > bounds.bottom || event.clientX < bounds.left || event.clientX > bounds.right)) closeSheet();
  }, { signal });
  sheet?.addEventListener('cancel', (event) => { event.preventDefault(); closeSheet(); }, { signal });
  sheet?.addEventListener('close', releaseSheet, { signal });
  root.querySelector('[data-toc-inline]')?.addEventListener('toggle', () => {
    keepActiveInView(root.querySelector('[data-toc-inline]'));
  }, { signal });
  window.addEventListener('scroll', scheduleUpdate, { passive: true, signal });
  window.addEventListener('resize', scheduleUpdate, { signal });
  window.addEventListener('hashchange', scheduleUpdate, { signal });
  window.addEventListener('load', scheduleUpdate, { signal });
  const resizeObserver = new ResizeObserver(scheduleUpdate);
  resizeObserver.observe(content);
  // Observe only ancestors: TOC highlight/class changes must not trigger this observer.
  const visibilityObserver = new MutationObserver(scheduleUpdate);
  for (let ancestor = root.parentElement; ancestor; ancestor = ancestor.parentElement) {
    visibilityObserver.observe(ancestor, { attributes: true, attributeFilter: ['class', 'style', 'hidden', 'aria-hidden'] });
  }
  document.addEventListener('astro:before-swap', () => {
    closeSheet(false);
    controller.abort();
    resizeObserver.disconnect();
    visibilityObserver.disconnect();
    cancelAnimationFrame(frame);
    delete root.dataset.tocReady;
  }, { once: true, signal });
  scheduleUpdate();
}

export function initTocRoots() {
  document.querySelectorAll<HTMLElement>('[data-toc-root]').forEach(initTocRoot);
}

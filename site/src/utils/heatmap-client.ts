function getBeijingToday(): string {
  return new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Asia/Shanghai',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  }).format(new Date());
}

export function initHeatmaps() {
  const clientToday = getBeijingToday();
  document.querySelectorAll<HTMLElement>('[data-heatmap]').forEach((root) => {
    if (root.dataset.heatmapReady) return;
    root.dataset.heatmapReady = 'true';
    const scroll = root.querySelector<HTMLElement>('[data-heatmap-scroll]')!;
    const tooltip = root.querySelector<HTMLElement>('[data-heatmap-tooltip]')!;
    const buttons = root.querySelectorAll<HTMLButtonElement>('[data-heatmap-select]');
    const views = root.querySelectorAll<HTMLElement>('[data-heatmap-view]');
    // Calibrate today & future cells against browser Beijing date so static builds stay fresh
    views.forEach((view) => {
      view.querySelectorAll<HTMLElement>('[data-tip-date]').forEach((cell) => {
        const d = cell.dataset.tipDate || '';
        const isToday = d === clientToday;
        const isFuture = d > clientToday;
        cell.classList.toggle('heatmap-today', isToday);
        cell.dataset.tipFuture = isFuture ? 'true' : 'false';
        if (isToday) cell.tabIndex = 0;
        else if (cell.tabIndex === 0) cell.tabIndex = -1;
        if (!cell.matches('a')) {
          cell.classList.toggle('heatmap-future', isFuture);
          cell.classList.toggle('heatmap-empty', !isFuture);
        }
      });
    });
    const closeTip = () => { tooltip.hidden = true; };
    const latest = () => requestAnimationFrame(() => { scroll.scrollLeft = scroll.scrollWidth; });
    buttons.forEach((button) => button.addEventListener('click', () => {
      closeTip();
      buttons.forEach((other) => other.setAttribute('aria-pressed', String(other === button)));
      views.forEach((view) => {
        view.hidden = view.dataset.heatmapView !== button.dataset.heatmapSelect;
        if (!view.hidden) root.querySelector('[data-heatmap-stats]')!.textContent = `累计打卡 ${view.dataset.days} 天 · 共 ${view.dataset.count} 篇记录`;
      });
      latest();
    }));
    const showTip = (cell: HTMLElement) => {
      tooltip.replaceChildren();
      const date = document.createElement('strong');
      date.textContent = `${cell.dataset.tipDate}（周${cell.dataset.tipWeekday}）`;
      tooltip.append(date);
      const items: Array<{ title: string; track: string; color: string }> = JSON.parse(cell.dataset.tipItems || '[]');
      if (!items.length || cell.dataset.tipFuture === 'true') {
        const note = document.createElement('p');
        note.textContent = cell.dataset.tipFuture === 'true' ? '未来日期' : '尚未打卡';
        tooltip.append(note);
      }
      items.forEach((item) => {
        const row = document.createElement('p');
        const dot = document.createElement('i');
        dot.style.backgroundColor = item.color;
        const text = document.createElement('span');
        text.textContent = `${item.track} · ${item.title}`;
        row.append(dot, text);
        tooltip.append(row);
      });
      tooltip.hidden = false;
      const bounds = cell.getBoundingClientRect();
      const box = tooltip.getBoundingClientRect();
      tooltip.style.left = `${Math.max(8, Math.min(window.innerWidth - box.width - 8, bounds.left + bounds.width / 2 - box.width / 2))}px`;
      const top = bounds.top - box.height - 9;
      tooltip.style.top = `${Math.max(8, Math.min(window.innerHeight - box.height - 8, top >= 8 ? top : bounds.bottom + 9))}px`;
    };
    root.addEventListener('pointerover', (event) => {
      const cell = (event.target as Element).closest<HTMLElement>('[data-tip-date]');
      if (cell) showTip(cell);
    });
    root.addEventListener('pointerout', (event) => {
      const cell = (event.target as Element).closest<HTMLElement>('[data-tip-date]');
      if (cell && event.relatedTarget instanceof Node && cell.contains(event.relatedTarget)) return;
      closeTip();
    });
    root.addEventListener('focusin', (event) => {
      const cell = (event.target as Element).closest<HTMLElement>('[data-tip-date]');
      if (cell) showTip(cell);
    });
    root.addEventListener('focusout', closeTip);
    root.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') closeTip();
      const cell = (event.target as Element).closest<HTMLElement>('[data-tip-date]');
      if (!cell) return;
      const delta = ({ ArrowLeft: -7, ArrowRight: 7, ArrowUp: -1, ArrowDown: 1 } as Record<string, number>)[event.key];
      if (!delta) return;
      event.preventDefault();
      const cells = Array.from(cell.parentElement!.querySelectorAll<HTMLElement>('[data-tip-date]'));
      const next = cells[Math.max(0, Math.min(cells.length - 1, cells.indexOf(cell) + delta))];
      cell.tabIndex = -1;
      next.tabIndex = 0;
      next.focus();
    });
    views.forEach((view) => { if (!view.querySelector('[tabindex="0"]')) view.querySelector<HTMLElement>('a[data-tip-date]')?.setAttribute('tabindex', '0'); });
    scroll.addEventListener('scroll', closeTip, { passive: true });
    window.addEventListener('scroll', closeTip, { passive: true });
    window.addEventListener('resize', closeTip);
    latest();
  });
}

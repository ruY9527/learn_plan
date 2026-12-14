const MERMAID_CDN_URL = 'https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.esm.min.mjs';

interface MermaidApi {
  initialize(opts: { startOnLoad: boolean; theme: string }): void;
  run(opts: { nodes: HTMLElement[] }): Promise<void>;
}

let mermaidModule: Promise<{ default: MermaidApi }> | undefined;
let mermaidTask: Promise<void> = Promise.resolve();
let mermaidRevision = 0;

export function renderMermaidDiagrams(): void {
  if (!document.querySelector('[data-mermaid-source]')) return;
  const revision = ++mermaidRevision;
  mermaidTask = mermaidTask
    .catch(() => {})
    .then(async () => {
      mermaidModule ||= import(/* @vite-ignore */ MERMAID_CDN_URL);
      const { default: mermaid } = await mermaidModule;
      if (revision !== mermaidRevision) return;
      const nodes = Array.from(document.querySelectorAll<HTMLElement>('[data-mermaid-source]'));
      nodes.forEach((node) => {
        node.removeAttribute('data-processed');
        node.textContent = node.dataset.mermaidSource || '';
      });
      mermaid.initialize({
        startOnLoad: false,
        theme: document.documentElement.classList.contains('dark') ? 'dark' : 'neutral',
      });
      await mermaid.run({ nodes });
    })
    .catch((error) => {
      console.warn('Mermaid 渲染未完成，已保留原始代码。', error);
      mermaidModule = undefined;
    });
}

export interface MermaidModalController {
  isOpen(): boolean;
  open(svgEl: SVGSVGElement): void;
  close(): void;
  zoomIn(): void;
  zoomOut(): void;
  fit(): void;
}

export function initMermaidModal(): MermaidModalController {
  const modal = document.getElementById('mermaid-modal');
  const viewport = document.getElementById('mermaid-viewport');
  const canvas = document.getElementById('mermaid-canvas');
  const zoomLabel = document.getElementById('mermaid-zoom-label');
  const zoomInBtn = document.getElementById('mermaid-zoom-in');
  const zoomOutBtn = document.getElementById('mermaid-zoom-out');
  const zoomFitBtn = document.getElementById('mermaid-zoom-fit');
  const zoomResetBtn = document.getElementById('mermaid-zoom-reset');
  const closeBtn = document.getElementById('mermaid-modal-close');

  const state = { scale: 1, fitScale: 1, tx: 0, ty: 0, natW: 800, natH: 400 };
  const activePointers = new Map<number, { x: number; y: number }>();
  let lastPinchDist = 0;

  const isOpen = () => Boolean(modal && !modal.classList.contains('hidden'));

  function applyTransform() {
    if (!canvas) return;
    canvas.style.transform = `translate(${state.tx}px, ${state.ty}px) scale(${state.scale})`;
    if (zoomLabel) zoomLabel.textContent = `${Math.round(state.scale * 100)}%`;
  }

  function centerAt(targetScale: number) {
    if (!viewport) return;
    const rect = viewport.getBoundingClientRect();
    state.scale = Math.min(6, Math.max(0.2, targetScale));
    state.tx = (rect.width - state.natW * state.scale) / 2;
    state.ty = (rect.height - state.natH * state.scale) / 2;
    applyTransform();
  }

  function fit() {
    if (!viewport) return;
    const rect = viewport.getBoundingClientRect();
    const pad = rect.width < 640 ? 24 : 56;
    const availW = Math.max(120, rect.width - pad);
    const availH = Math.max(120, rect.height - pad);
    const fitScale = Math.min(availW / state.natW, availH / state.natH);
    state.fitScale = Math.min(2.2, Math.max(0.25, fitScale));
    centerAt(state.fitScale);
  }

  function zoomAt(nextScale: number, clientX: number, clientY: number) {
    if (!viewport) return;
    const clamped = Math.min(6, Math.max(0.2, nextScale));
    const rect = viewport.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    const ratio = clamped / state.scale;
    state.tx = px - (px - state.tx) * ratio;
    state.ty = py - (py - state.ty) * ratio;
    state.scale = clamped;
    applyTransform();
  }

  function zoomCenter(factor: number) {
    if (!viewport) return;
    const rect = viewport.getBoundingClientRect();
    zoomAt(state.scale * factor, rect.left + rect.width / 2, rect.top + rect.height / 2);
  }

  function open(svgEl: SVGSVGElement) {
    if (!modal || !canvas) return;
    const vb = svgEl.viewBox?.baseVal;
    const box = svgEl.getBoundingClientRect();
    let natW = vb && vb.width > 0 ? vb.width : parseFloat(svgEl.getAttribute('width') || '') || box.width || 800;
    let natH = vb && vb.height > 0 ? vb.height : parseFloat(svgEl.getAttribute('height') || '') || box.height || 400;
    if (!Number.isFinite(natW) || natW <= 0) natW = 800;
    if (!Number.isFinite(natH) || natH <= 0) natH = 400;

    const clone = svgEl.cloneNode(true) as SVGSVGElement;
    clone.setAttribute('width', String(natW));
    clone.setAttribute('height', String(natH));
    clone.style.width = `${natW}px`;
    clone.style.height = `${natH}px`;
    clone.style.maxWidth = 'none';
    clone.style.maxHeight = 'none';
    clone.style.display = 'block';

    canvas.replaceChildren(clone);
    state.natW = natW;
    state.natH = natH;
    activePointers.clear();
    lastPinchDist = 0;

    modal.classList.remove('hidden');
    modal.classList.add('flex');
    document.body.style.overflow = 'hidden';
    requestAnimationFrame(() => fit());
  }

  function close() {
    if (!isOpen() || !modal) return;
    modal.classList.add('hidden');
    modal.classList.remove('flex');
    document.body.style.overflow = '';
    activePointers.clear();
    lastPinchDist = 0;
  }

  zoomInBtn?.addEventListener('click', () => zoomCenter(1.25));
  zoomOutBtn?.addEventListener('click', () => zoomCenter(1 / 1.25));
  zoomFitBtn?.addEventListener('click', fit);
  zoomLabel?.addEventListener('click', fit);
  zoomResetBtn?.addEventListener('click', () => centerAt(1));
  closeBtn?.addEventListener('click', close);
  modal?.addEventListener('click', (e) => {
    if (e.target === modal) close();
  });

  viewport?.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      zoomAt(state.scale * factor, e.clientX, e.clientY);
    },
    { passive: false }
  );

  viewport?.addEventListener('dblclick', (e) => {
    if (Math.abs(state.scale - state.fitScale) < 0.08) {
      const target = Math.min(3, Math.max(state.fitScale * 1.8, 1.5));
      zoomAt(target, e.clientX, e.clientY);
    } else {
      fit();
    }
  });

  viewport?.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    viewport.setPointerCapture(e.pointerId);
    activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (activePointers.size === 2) {
      const [p1, p2] = Array.from(activePointers.values());
      lastPinchDist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
    }
  });

  viewport?.addEventListener('pointermove', (e) => {
    if (!activePointers.has(e.pointerId)) return;
    const prev = activePointers.get(e.pointerId)!;
    activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (activePointers.size === 1) {
      state.tx += e.clientX - prev.x;
      state.ty += e.clientY - prev.y;
      applyTransform();
    } else if (activePointers.size === 2) {
      const [p1, p2] = Array.from(activePointers.values());
      const dist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
      if (lastPinchDist > 0 && dist > 0) {
        zoomAt(state.scale * (dist / lastPinchDist), (p1.x + p2.x) / 2, (p1.y + p2.y) / 2);
      }
      lastPinchDist = dist;
    }
  });

  const releasePointer = (e: PointerEvent) => {
    activePointers.delete(e.pointerId);
    if (activePointers.size < 2) lastPinchDist = 0;
  };
  viewport?.addEventListener('pointerup', releasePointer);
  viewport?.addEventListener('pointercancel', releasePointer);

  return {
    isOpen,
    open,
    close,
    zoomIn: () => zoomCenter(1.25),
    zoomOut: () => zoomCenter(1 / 1.25),
    fit,
  };
}

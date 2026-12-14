/**
 * Interactive Learning Widget Engine for BaoyLab Astro Blog.
 * Enhances declarative Markdown blocks inside `.prose-academic`:
 *  1. `.il-tabs`   — Tabbed panels (<section data-tab="...">)
 *  2. `.il-stepper`— Step-by-step walkthrough (<section data-step="...">)
 *  3. ```il-sim    — Live parameter slider sandbox + KPI metrics + SVG chart
 *  4. ```il-quiz   — Interactive self-test quiz with instant explanations
 */

type Env = Record<string, number>;

const MATH_FUNCS: Record<string, (...args: number[]) => number> = {
  abs: Math.abs,
  sqrt: Math.sqrt,
  exp: Math.exp,
  log: Math.log,
  ln: Math.log,
  log10: Math.log10,
  log2: Math.log2,
  sin: Math.sin,
  cos: Math.cos,
  tan: Math.tan,
  min: Math.min,
  max: Math.max,
  pow: Math.pow,
  floor: Math.floor,
  ceil: Math.ceil,
  round: Math.round,
  clamp: (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v)),
};

/** Safe recursive-descent math & comparison expression evaluator (no eval/Function). */
function evalExpr(source: string, env: Env): number {
  let i = 0;
  const s = source.trim();

  const skipWs = () => {
    while (i < s.length && /\s/.test(s[i])) i++;
  };

  const parseComparison = (): number => {
    let left = parseAddSub();
    skipWs();
    const ops = ['<=', '>=', '==', '!=', '<', '>'];
    for (const op of ops) {
      if (s.startsWith(op, i)) {
        i += op.length;
        const right = parseAddSub();
        if (op === '<=') return left <= right ? 1 : 0;
        if (op === '>=') return left >= right ? 1 : 0;
        if (op === '==') return Math.abs(left - right) < 1e-12 ? 1 : 0;
        if (op === '!=') return Math.abs(left - right) >= 1e-12 ? 1 : 0;
        if (op === '<') return left < right ? 1 : 0;
        if (op === '>') return left > right ? 1 : 0;
      }
    }
    return left;
  };

  const parseAddSub = (): number => {
    let left = parseMulDiv();
    while (true) {
      skipWs();
      if (s[i] === '+') {
        i++;
        left += parseMulDiv();
      } else if (s[i] === '-') {
        i++;
        left -= parseMulDiv();
      } else {
        break;
      }
    }
    return left;
  };

  const parseMulDiv = (): number => {
    let left = parsePower();
    while (true) {
      skipWs();
      if (s[i] === '*') {
        i++;
        left *= parsePower();
      } else if (s[i] === '/') {
        i++;
        const denom = parsePower();
        left = denom === 0 ? NaN : left / denom;
      } else {
        break;
      }
    }
    return left;
  };

  const parsePower = (): number => {
    const base = parseUnary();
    skipWs();
    if (s[i] === '^') {
      i++;
      return Math.pow(base, parsePower());
    }
    return base;
  };

  const parseUnary = (): number => {
    skipWs();
    if (s[i] === '+') {
      i++;
      return parseUnary();
    }
    if (s[i] === '-') {
      i++;
      return -parseUnary();
    }
    return parsePrimary();
  };

  const parsePrimary = (): number => {
    skipWs();
    if (s[i] === '(') {
      i++;
      const val = parseComparison();
      skipWs();
      if (s[i] === ')') i++;
      return val;
    }

    const numMatch = s.slice(i).match(/^(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/);
    if (numMatch) {
      i += numMatch[0].length;
      return parseFloat(numMatch[0]);
    }

    const idMatch = s.slice(i).match(/^[A-Za-z_][A-Za-z0-9_]*/);
    if (idMatch) {
      const name = idMatch[0];
      i += name.length;
      skipWs();
      if (s[i] === '(') {
        i++;
        const args: number[] = [];
        skipWs();
        if (s[i] !== ')') {
          args.push(parseComparison());
          while (true) {
            skipWs();
            if (s[i] === ',') {
              i++;
              args.push(parseComparison());
            } else {
              break;
            }
          }
        }
        skipWs();
        if (s[i] === ')') i++;
        const fn = MATH_FUNCS[name];
        return fn ? fn(...args) : NaN;
      }
      if (name === 'pi' || name === 'PI') return Math.PI;
      if (name === 'e' || name === 'E') return Math.E;
      return name in env ? env[name] : NaN;
    }

    return NaN;
  };

  try {
    return parseComparison();
  } catch {
    return NaN;
  }
}

function formatNum(val: number, precision = 2): string {
  if (!Number.isFinite(val)) return '—';
  if (Math.abs(val) >= 1e5 || (Math.abs(val) > 0 && Math.abs(val) < 1e-4)) {
    return val.toExponential(2);
  }
  return val.toFixed(precision);
}

/* -------------------------------------------------------------------------- */
/* 1. Interactive Tabs (.il-tabs)                                             */
/* -------------------------------------------------------------------------- */
function initTabs(root: ParentNode) {
  root.querySelectorAll<HTMLElement>('.il-tabs').forEach((container) => {
    if (container.dataset.ilInit === '1') return;
    const panels = Array.from(container.children).filter(
      (el): el is HTMLElement => el.tagName === 'SECTION' && el.hasAttribute('data-tab')
    );
    if (panels.length === 0) return;
    container.dataset.ilInit = '1';

    const bar = document.createElement('div');
    bar.className = 'il-tabs-bar';
    bar.setAttribute('role', 'tablist');

    const titleText = container.getAttribute('data-title');
    if (titleText) {
      const header = document.createElement('div');
      header.className = 'il-widget-header';
      header.innerHTML = `<span class="il-widget-badge">交互切换</span><span class="il-widget-title"></span>`;
      header.querySelector('.il-widget-title')!.textContent = titleText;
      container.insertBefore(header, container.firstChild);
    }

    const buttons: HTMLButtonElement[] = [];

    const activate = (idx: number) => {
      buttons.forEach((btn, i) => {
        const active = i === idx;
        btn.setAttribute('aria-selected', String(active));
        btn.classList.toggle('is-active', active);
        btn.tabIndex = active ? 0 : -1;
      });
      panels.forEach((panel, i) => {
        panel.hidden = i !== idx;
        panel.classList.add('il-tab-panel');
      });
    };

    panels.forEach((panel, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'il-tab-btn';
      btn.setAttribute('role', 'tab');
      btn.textContent = panel.getAttribute('data-tab') || `选项 ${idx + 1}`;
      btn.addEventListener('click', () => activate(idx));
      btn.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowRight') {
          e.preventDefault();
          const next = (idx + 1) % panels.length;
          activate(next);
          buttons[next].focus();
        } else if (e.key === 'ArrowLeft') {
          e.preventDefault();
          const prev = (idx - 1 + panels.length) % panels.length;
          activate(prev);
          buttons[prev].focus();
        }
      });
      buttons.push(btn);
      bar.appendChild(btn);
    });

    const bodyWrap = document.createElement('div');
    bodyWrap.className = 'il-tabs-body';
    panels.forEach((p) => bodyWrap.appendChild(p));
    container.appendChild(bar);
    container.appendChild(bodyWrap);
    activate(0);
  });
}

/* -------------------------------------------------------------------------- */
/* 2. Interactive Stepper (.il-stepper)                                       */
/* -------------------------------------------------------------------------- */
function initSteppers(root: ParentNode) {
  root.querySelectorAll<HTMLElement>('.il-stepper').forEach((container) => {
    if (container.dataset.ilInit === '1') return;
    const steps = Array.from(container.children).filter(
      (el): el is HTMLElement => el.tagName === 'SECTION' && el.hasAttribute('data-step')
    );
    if (steps.length === 0) return;
    container.dataset.ilInit = '1';

    let current = 0;

    const header = document.createElement('div');
    header.className = 'il-widget-header';
    const title = container.getAttribute('data-title') || '分步推演';
    header.innerHTML = `<span class="il-widget-badge">分步推演</span><span class="il-widget-title"></span><span class="il-step-counter"></span>`;
    header.querySelector('.il-widget-title')!.textContent = title;
    const counterEl = header.querySelector('.il-step-counter')!;

    const pills = document.createElement('div');
    pills.className = 'il-stepper-pills';
    const pillBtns: HTMLButtonElement[] = [];

    const bodyWrap = document.createElement('div');
    bodyWrap.className = 'il-stepper-body';
    steps.forEach((s) => {
      s.classList.add('il-step-panel');
      bodyWrap.appendChild(s);
    });

    const footer = document.createElement('div');
    footer.className = 'il-stepper-footer';
    const prevBtn = document.createElement('button');
    prevBtn.type = 'button';
    prevBtn.className = 'il-btn';
    prevBtn.textContent = '← 上一步';
    const nextBtn = document.createElement('button');
    nextBtn.type = 'button';
    nextBtn.className = 'il-btn il-btn-primary';
    nextBtn.textContent = '下一步 →';
    footer.append(prevBtn, nextBtn);

    const render = () => {
      counterEl.textContent = `${current + 1} / ${steps.length}`;
      steps.forEach((step, idx) => {
        step.hidden = idx !== current;
      });
      pillBtns.forEach((btn, idx) => {
        btn.classList.toggle('is-active', idx === current);
        btn.classList.toggle('is-done', idx < current);
        btn.setAttribute('aria-current', idx === current ? 'step' : 'false');
      });
      prevBtn.disabled = current === 0;
      nextBtn.disabled = current === steps.length - 1;
    };

    steps.forEach((step, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'il-step-pill';
      btn.innerHTML = `<span class="il-step-num">${idx + 1}</span><span class="il-step-label"></span>`;
      btn.querySelector('.il-step-label')!.textContent = step.getAttribute('data-step') || `步骤 ${idx + 1}`;
      btn.addEventListener('click', () => {
        current = idx;
        render();
      });
      pillBtns.push(btn);
      pills.appendChild(btn);
    });

    prevBtn.addEventListener('click', () => {
      if (current > 0) {
        current--;
        render();
      }
    });
    nextBtn.addEventListener('click', () => {
      if (current < steps.length - 1) {
        current++;
        render();
      }
    });

    container.append(header, pills, bodyWrap, footer);
    render();
  });
}

/* -------------------------------------------------------------------------- */
/* 3. Interactive Parameter Simulator (```il-sim JSON)                        */
/* -------------------------------------------------------------------------- */
interface SimParam {
  id: string;
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  unit?: string;
}

interface SimMetric {
  label: string;
  expr: string;
  unit?: string;
  precision?: number;
  highlight?: boolean;
}

interface SimSeries {
  label: string;
  expr: string;
  color?: string;
}

interface SimChart {
  type?: 'line' | 'bar';
  xLabel?: string;
  yLabel?: string;
  xMin: number;
  xMax: number;
  steps?: number;
  yMin?: number;
  yMax?: number;
  series: SimSeries[];
}

interface SimInsight {
  when: string;
  text: string;
}

interface SimConfig {
  title: string;
  subtitle?: string;
  params: SimParam[];
  metrics?: SimMetric[];
  chart?: SimChart;
  insights?: SimInsight[];
}

const DEFAULT_PALETTE = ['#6366f1', '#06b6d4', '#10b981', '#f59e0b', '#ec4899'];

function renderSimChart(svgWrap: HTMLElement, chart: SimChart, env: Env) {
  const width = 560;
  const height = 210;
  const pad = { top: 18, right: 18, bottom: 32, left: 46 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const steps = Math.max(4, Math.min(80, chart.steps ?? (chart.type === 'bar' ? 8 : 36)));
  const xs: number[] = [];
  for (let k = 0; k <= steps; k++) {
    xs.push(chart.xMin + ((chart.xMax - chart.xMin) * k) / steps);
  }

  const allSeries = chart.series.map((ser, sIdx) => {
    const pts = xs.map((x) => {
      const y = evalExpr(ser.expr, { ...env, x });
      return { x, y: Number.isFinite(y) ? y : 0 };
    });
    return {
      label: ser.label,
      color: ser.color || DEFAULT_PALETTE[sIdx % DEFAULT_PALETTE.length],
      pts,
    };
  });

  let yMin = chart.yMin ?? Infinity;
  let yMax = chart.yMax ?? -Infinity;
  if (chart.yMin === undefined || chart.yMax === undefined) {
    for (const ser of allSeries) {
      for (const p of ser.pts) {
        if (chart.yMin === undefined && p.y < yMin) yMin = p.y;
        if (chart.yMax === undefined && p.y > yMax) yMax = p.y;
      }
    }
    if (!Number.isFinite(yMin) || !Number.isFinite(yMax) || yMin === yMax) {
      yMin = 0;
      yMax = 1;
    } else {
      const span = yMax - yMin;
      if (chart.yMin === undefined) yMin = yMin >= 0 ? Math.max(0, yMin - span * 0.08) : yMin - span * 0.1;
      if (chart.yMax === undefined) yMax = yMax + span * 0.12;
    }
  }

  const mapX = (x: number) => pad.left + ((x - chart.xMin) / Math.max(1e-9, chart.xMax - chart.xMin)) * plotW;
  const mapY = (y: number) => pad.top + plotH - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * plotH;

  const gridLines: string[] = [];
  for (let g = 0; g <= 4; g++) {
    const val = yMin + ((yMax - yMin) * g) / 4;
    const py = mapY(val);
    gridLines.push(
      `<line x1="${pad.left}" y1="${py.toFixed(1)}" x2="${width - pad.right}" y2="${py.toFixed(1)}" stroke="currentColor" stroke-opacity="0.12" stroke-dasharray="3 3"/>` +
        `<text x="${pad.left - 6}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="currentColor" opacity="0.65">${formatNum(val, Math.abs(yMax - yMin) < 5 ? 2 : 1)}</text>`
    );
  }

  const xTicks: string[] = [];
  for (let g = 0; g <= 4; g++) {
    const val = chart.xMin + ((chart.xMax - chart.xMin) * g) / 4;
    const px = mapX(val);
    xTicks.push(
      `<text x="${px.toFixed(1)}" y="${height - 14}" text-anchor="middle" font-size="10" fill="currentColor" opacity="0.65">${formatNum(val, Number.isInteger(val) ? 0 : 1)}</text>`
    );
  }

  const shapes = allSeries
    .map((ser) => {
      if (chart.type === 'bar') {
        const barW = Math.max(4, (plotW / (ser.pts.length * allSeries.length)) * 0.72);
        const sIdx = allSeries.indexOf(ser);
        const baseY = mapY(Math.max(yMin, 0));
        return ser.pts
          .map((p) => {
            const cx = mapX(p.x) + (sIdx - (allSeries.length - 1) / 2) * (barW + 2);
            const py = mapY(p.y);
            const h = Math.max(1, Math.abs(baseY - py));
            return `<rect x="${(cx - barW / 2).toFixed(1)}" y="${Math.min(py, baseY).toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${ser.color}" fill-opacity="0.82"/>`;
          })
          .join('');
      }
      const d = ser.pts
        .map((p, idx) => `${idx === 0 ? 'M' : 'L'}${mapX(p.x).toFixed(1)},${mapY(p.y).toFixed(1)}`)
        .join(' ');
      const last = ser.pts[ser.pts.length - 1];
      return (
        `<path d="${d}" fill="none" stroke="${ser.color}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>` +
        `<circle cx="${mapX(last.x).toFixed(1)}" cy="${mapY(last.y).toFixed(1)}" r="3.5" fill="${ser.color}"/>`
      );
    })
    .join('');

  const legend = allSeries
    .map(
      (ser) =>
        `<span class="il-sim-legend-item"><span class="il-sim-dot" style="background:${ser.color}"></span><span>${ser.label}</span></span>`
    )
    .join('');

  const xAxisLabel = chart.xLabel
    ? `<text x="${pad.left + plotW / 2}" y="${height - 2}" text-anchor="middle" font-size="10" fill="currentColor" opacity="0.72">${chart.xLabel}</text>`
    : '';
  const yAxisLabel = chart.yLabel
    ? `<text x="12" y="${pad.top + plotH / 2}" text-anchor="middle" font-size="10" fill="currentColor" opacity="0.72" transform="rotate(-90 12 ${pad.top + plotH / 2})">${chart.yLabel}</text>`
    : '';

  svgWrap.innerHTML =
    `<div class="il-sim-legend">${legend}</div>` +
    `<svg viewBox="0 0 ${width} ${height}" class="il-sim-svg" role="img" aria-label="${chart.yLabel || '交互曲线图'}">` +
    gridLines.join('') +
    xTicks.join('') +
    `<line x1="${pad.left}" y1="${pad.top + plotH}" x2="${width - pad.right}" y2="${pad.top + plotH}" stroke="currentColor" stroke-opacity="0.28"/>` +
    `<line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="currentColor" stroke-opacity="0.28"/>` +
    shapes +
    xAxisLabel +
    yAxisLabel +
    `</svg>`;
}

function buildSimWidget(host: HTMLElement, raw: string) {
  let config: SimConfig;
  try {
    config = JSON.parse(raw) as SimConfig;
  } catch {
    return;
  }
  if (!config || !Array.isArray(config.params)) return;

  const env: Env = {};
  config.params.forEach((p) => {
    env[p.id] = p.value;
  });

  const card = document.createElement('div');
  card.className = 'il-sim-card';

  const header = document.createElement('div');
  header.className = 'il-widget-header';
  header.innerHTML = `<span class="il-widget-badge">交互沙盒</span><span class="il-widget-title"></span>`;
  header.querySelector('.il-widget-title')!.textContent = config.title || '参数交互实验';

  const resetBtn = document.createElement('button');
  resetBtn.type = 'button';
  resetBtn.className = 'il-btn il-btn-xs';
  resetBtn.textContent = '重置默认';
  header.appendChild(resetBtn);
  card.appendChild(header);

  if (config.subtitle) {
    const sub = document.createElement('p');
    sub.className = 'il-sim-subtitle';
    sub.textContent = config.subtitle;
    card.appendChild(sub);
  }

  const controls = document.createElement('div');
  controls.className = 'il-sim-controls';
  const inputs: Array<{ input: HTMLInputElement; valEl: HTMLElement; param: SimParam }> = [];

  config.params.forEach((param) => {
    const row = document.createElement('label');
    row.className = 'il-sim-control';

    const top = document.createElement('div');
    top.className = 'il-sim-control-top';
    const labelSpan = document.createElement('span');
    labelSpan.className = 'il-sim-label';
    labelSpan.textContent = param.label;
    const valSpan = document.createElement('span');
    valSpan.className = 'il-sim-val';
    top.append(labelSpan, valSpan);

    const input = document.createElement('input');
    input.type = 'range';
    input.className = 'il-sim-range';
    input.min = String(param.min);
    input.max = String(param.max);
    input.step = String(param.step);
    input.value = String(param.value);

    row.append(top, input);
    controls.appendChild(row);
    inputs.push({ input, valEl: valSpan, param });
  });
  card.appendChild(controls);

  const metricsWrap = document.createElement('div');
  metricsWrap.className = 'il-sim-metrics';
  const metricEls: Array<{ valueEl: HTMLElement; metric: SimMetric }> = [];
  if (config.metrics?.length) {
    config.metrics.forEach((metric) => {
      const box = document.createElement('div');
      box.className = metric.highlight ? 'il-sim-metric is-highlight' : 'il-sim-metric';
      const lbl = document.createElement('div');
      lbl.className = 'il-sim-metric-label';
      lbl.textContent = metric.label;
      const val = document.createElement('div');
      val.className = 'il-sim-metric-val';
      box.append(lbl, val);
      metricsWrap.appendChild(box);
      metricEls.push({ valueEl: val, metric });
    });
    card.appendChild(metricsWrap);
  }

  const chartWrap = document.createElement('div');
  chartWrap.className = 'il-sim-chart-wrap';
  if (config.chart) card.appendChild(chartWrap);

  const insightEl = document.createElement('div');
  insightEl.className = 'il-sim-insight';
  if (config.insights?.length) card.appendChild(insightEl);

  const update = () => {
    inputs.forEach(({ input, valEl, param }) => {
      const v = parseFloat(input.value);
      env[param.id] = v;
      const decimals = String(param.step).includes('.') ? String(param.step).split('.')[1].length : 0;
      valEl.textContent = `${v.toFixed(decimals)}${param.unit ? ` ${param.unit}` : ''}`;
    });

    metricEls.forEach(({ valueEl, metric }) => {
      const res = evalExpr(metric.expr, env);
      valueEl.textContent = `${formatNum(res, metric.precision ?? 2)}${metric.unit ? ` ${metric.unit}` : ''}`;
    });

    if (config.chart) {
      renderSimChart(chartWrap, config.chart, env);
    }

    if (config.insights?.length) {
      const matched = config.insights.find((item) => evalExpr(item.when, env) > 0);
      if (matched) {
        insightEl.hidden = false;
        insightEl.textContent = `💡 实时现象解读：${matched.text}`;
      } else {
        insightEl.hidden = true;
      }
    }
  };

  inputs.forEach(({ input }) => input.addEventListener('input', update));
  resetBtn.addEventListener('click', () => {
    inputs.forEach(({ input, param }) => {
      input.value = String(param.value);
    });
    update();
  });

  update();
  host.replaceWith(card);
}

/* -------------------------------------------------------------------------- */
/* 4. Interactive Quiz (```il-quiz JSON)                                      */
/* -------------------------------------------------------------------------- */
interface QuizItem {
  q: string;
  options: string[];
  answer: number;
  explain: string;
}

interface QuizConfig {
  title?: string;
  items: QuizItem[];
}

function buildQuizWidget(host: HTMLElement, raw: string) {
  let config: QuizConfig;
  try {
    config = JSON.parse(raw) as QuizConfig;
  } catch {
    return;
  }
  if (!config || !Array.isArray(config.items) || config.items.length === 0) return;

  const card = document.createElement('div');
  card.className = 'il-quiz-card';

  const header = document.createElement('div');
  header.className = 'il-widget-header';
  header.innerHTML = `<span class="il-widget-badge">交互自测</span><span class="il-widget-title"></span><span class="il-quiz-score"></span>`;
  header.querySelector('.il-widget-title')!.textContent = config.title || '概念辨析即时测验';
  const scoreEl = header.querySelector('.il-quiz-score')!;

  const resetBtn = document.createElement('button');
  resetBtn.type = 'button';
  resetBtn.className = 'il-btn il-btn-xs';
  resetBtn.textContent = '重做';
  header.appendChild(resetBtn);
  card.appendChild(header);

  const list = document.createElement('div');
  list.className = 'il-quiz-list';
  card.appendChild(list);

  const answers = new Array<number | null>(config.items.length).fill(null);

  const updateScore = () => {
    const answered = answers.filter((a) => a !== null).length;
    const correct = answers.filter((a, i) => a === config.items[i].answer).length;
    scoreEl.textContent = answered === 0 ? `共 ${config.items.length} 题` : `已答 ${answered}/${config.items.length} · 正确 ${correct}`;
  };

  const renderAll = () => {
    list.innerHTML = '';
    config.items.forEach((item, qIdx) => {
      const box = document.createElement('div');
      box.className = 'il-quiz-item';

      const qEl = document.createElement('div');
      qEl.className = 'il-quiz-q';
      qEl.textContent = `${qIdx + 1}. ${item.q}`;
      box.appendChild(qEl);

      const optsWrap = document.createElement('div');
      optsWrap.className = 'il-quiz-opts';

      const explainEl = document.createElement('div');
      explainEl.className = 'il-quiz-explain';
      explainEl.hidden = answers[qIdx] === null;
      explainEl.textContent = `解析：${item.explain}`;

      item.options.forEach((optText, oIdx) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'il-quiz-opt';
        const letter = String.fromCharCode(65 + oIdx);
        btn.innerHTML = `<span class="il-quiz-letter">${letter}</span><span class="il-quiz-opt-text"></span>`;
        btn.querySelector('.il-quiz-opt-text')!.textContent = optText;

        const chosen = answers[qIdx];
        if (chosen !== null) {
          btn.disabled = true;
          if (oIdx === item.answer) btn.classList.add('is-correct');
          else if (oIdx === chosen) btn.classList.add('is-wrong');
        }

        btn.addEventListener('click', () => {
          if (answers[qIdx] !== null) return;
          answers[qIdx] = oIdx;
          renderAll();
          updateScore();
        });
        optsWrap.appendChild(btn);
      });

      box.append(optsWrap, explainEl);
      list.appendChild(box);
    });
  };

  resetBtn.addEventListener('click', () => {
    answers.fill(null);
    renderAll();
    updateScore();
  });

  renderAll();
  updateScore();
  host.replaceWith(card);
}

export function enhanceInteractiveWidgets(root: ParentNode = document) {
  initTabs(root);
  initSteppers(root);
  root.querySelectorAll<HTMLElement>('.prose-academic [data-il-widget]').forEach((slot) => {
    const kind = (slot.getAttribute('data-il-widget') || '').toLowerCase();
    const raw = slot.querySelector('script[type="application/json"]')?.textContent || '';
    if (kind === 'il-sim') buildSimWidget(slot, raw);
    else if (kind === 'il-quiz') buildQuizWidget(slot, raw);
  });
  root.querySelectorAll<HTMLPreElement>('.prose-academic pre').forEach((pre) => {
    const lang = (pre.getAttribute('data-language') || '').toLowerCase();
    const raw = pre.querySelector('code')?.textContent || pre.textContent || '';
    if (lang === 'il-sim') buildSimWidget(pre, raw);
    else if (lang === 'il-quiz') buildQuizWidget(pre, raw);
  });
}

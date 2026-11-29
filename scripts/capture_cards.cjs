// Usage: node scripts/capture_cards.cjs <playwright-package> <HTML> <output-dir> [browser-executable]
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require(process.argv[2]);
const os = require('node:os');

async function launchBrowser() {
  const options = { headless: true, timeout: 20000 };
  if (process.argv[5]) return chromium.launch({ ...options, executablePath: process.argv[5] });
  try { return await chromium.launch(options); }
  catch (original) {
    const roots = [process.env.PLAYWRIGHT_BROWSERS_PATH, path.join(os.homedir(), 'AppData/Local/ms-playwright'), path.join(os.homedir(), '.cache/ms-playwright'), path.join(os.homedir(), 'Library/Caches/ms-playwright')].filter(Boolean);
    const candidates = [];
    const collect = (dir, depth = 0) => {
      if (depth > 4 || !fs.existsSync(dir)) return;
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const file = path.join(dir, entry.name);
        if (entry.isDirectory()) collect(file, depth + 1);
        else if (/^(chrome-headless-shell|headless_shell|chrome)(\.exe)?$/.test(entry.name)) candidates.push(file);
      }
    };
    roots.forEach((root) => collect(root));
    for (const file of candidates.sort().reverse()) {
      try { return await chromium.launch({ ...options, executablePath: file }); } catch {}
    }
    throw new Error(`No usable Playwright Chromium. Run python -m playwright install chromium or pass --browser-executable. ${original.message}`);
  }
}

async function captureCards() {
  const browser = await launchBrowser();
  fs.mkdirSync(process.argv[4], { recursive: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1200, height: 1600 }, deviceScaleFactor: 1 });
    const errors = [];
    page.on('pageerror', err => errors.push(String(err)));
    await page.goto(pathToFileURL(process.argv[3]).href, { waitUntil: 'load' });
    await page.evaluate(() => document.fonts.ready);
    const reports = [];
    for (const card of await page.locator('.card').all()) {
      const metrics = await card.evaluate(el => {
        const rect = el.getBoundingClientRect();
        const footer = el.querySelector('footer').getBoundingClientRect();
        const safeLeft = parseFloat(getComputedStyle(el).paddingLeft) || 64;
        const safeRight = parseFloat(getComputedStyle(el).paddingRight) || 64;
        const main = el.querySelector('main');
        const clone = main.cloneNode(true);
        clone.querySelectorAll('h1,.kicker,.math,code,.line-no').forEach(n => n.remove());
        const body = clone.textContent;
        const chinese = (body.match(/[\u3400-\u9fff]/g) || []).length;
        const english = (body.replace(/[\u3400-\u9fff]/g, ' ').match(/[A-Za-z0-9]+(?:[_'-][A-Za-z0-9]+)*/g) || []).length;
        const overflows = [];
        el.querySelectorAll('main *').forEach(n => {
          const b = n.getBoundingClientRect();
          if (b.width && b.height && (b.right > rect.right - safeRight + 1 || b.left < rect.left + safeLeft - 1 || b.bottom > footer.top - 12)) {
            overflows.push({tag: n.tagName, cls: typeof n.className === 'string' ? n.className : 'svg', text: n.textContent.slice(0, 60), right: b.right - rect.left, left: b.left - rect.left, bottom: b.bottom - rect.top});
          }
        });
        const textBoxes = [];
        const walker = document.createTreeWalker(main, NodeFilter.SHOW_TEXT);
        while (walker.nextNode()) {
          const n = walker.currentNode;
          if (!n.textContent.trim() || n.parentElement.closest('.katex')) continue;
          const range = document.createRange();
          range.selectNodeContents(n);
          for (const b of range.getClientRects()) {
            if (b.width && b.height) textBoxes.push({left: b.left - rect.left, right: b.right - rect.left, top: b.top - rect.top, bottom: b.bottom - rect.top});
          }
        }
        const overlaps = [];
        for (let i = 0; i < textBoxes.length; i++) for (let j = i + 1; j < textBoxes.length; j++) {
          const a = textBoxes[i], b = textBoxes[j];
          if (Math.min(a.right, b.right) - Math.max(a.left, b.left) > 2 && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 2) overlaps.push({ first: i, second: j });
        }
        return { filename: el.dataset.filename, width: rect.width, height: rect.height, chinese_body_chars: chinese, english_words: english, effective_words: chinese + english, body_text: body.trim(), overflows, overlaps, text_boxes: textBoxes, katex_errors: el.querySelectorAll('.katex-error').length, math_count: el.querySelectorAll('.katex').length };
      });
      await card.screenshot({ path: path.join(process.argv[4], metrics.filename), animations: 'disabled' });
      metrics.bytes = fs.statSync(path.join(process.argv[4], metrics.filename)).size;
      metrics.file_size_ok = metrics.bytes < 500_000;
      reports.push(metrics);
    }
    if (errors.length) throw new Error(errors.join('\n'));
    fs.writeFileSync(process.argv[6] || path.join(path.dirname(process.argv[3]), '.capture-metrics.json'), JSON.stringify(reports, null, 2));
    process.stdout.write(JSON.stringify(reports));
    if (reports.some((report) => !report.file_size_ok || report.katex_errors || report.overflows.length || report.overlaps.length)) process.exitCode = 1;
  } finally {
    await browser.close();
  }
}
module.exports = { launchBrowser };
if (require.main === module) captureCards().catch(err => { console.error(err); process.exitCode = 1; });

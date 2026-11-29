// Offline integration regression checks. Pass an existing Playwright package directory.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const { launchBrowser } = require('./capture_cards.cjs');
const root = path.resolve(__dirname, '..');
const dist = path.join(root, 'site/dist');
const work = path.join(root, 'output/cards-work/closure-verification');
const mime = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.webp': 'image/webp', '.png': 'image/png', '.woff2': 'font/woff2' };

(async () => {
  fs.mkdirSync(work, { recursive: true });
  const browser = await launchBrowser();
  const checks = [];
  try {
    async function pageFor(width, height) {
      const page = await browser.newPage({ viewport: { width, height } });
      await page.emulateMedia({ colorScheme: 'light', reducedMotion: 'reduce' });
      page.on('pageerror', (error) => { throw error; });
      await page.route('**/*', async (route) => {
        const url = new URL(route.request().url());
        if (url.hostname === 'cdn.jsdelivr.net') {
          // Test the application's retained-source and theme sequencing offline.
          return route.fulfill({ contentType: 'text/javascript', body: 'let theme; export default { initialize(o){theme=o.theme}, async run({nodes}){for(const n of nodes){n.innerHTML=`<svg data-test-theme="${theme}"><text>offline Mermaid test</text></svg>`;n.setAttribute("data-processed","true")}} };' });
        }
        if (url.hostname !== 'learnlog.test') return route.abort();
        const relative = decodeURIComponent(url.pathname).replace(/^\/learn_plan\/?/, '');
        let file = path.resolve(dist, relative);
        if (!file.startsWith(dist + path.sep) && file !== dist) return route.abort();
        if (fs.existsSync(file) && fs.statSync(file).isDirectory()) file = path.join(file, 'index.html');
        if (!fs.existsSync(file)) return route.fulfill({ status: 404, body: 'missing fixture' });
        return route.fulfill({ body: fs.readFileSync(file), contentType: mime[path.extname(file)] || 'application/octet-stream' });
      });
      return page;
    }
    const desktop = await pageFor(1440, 1000);
    await desktop.goto('http://learnlog.test/learn_plan/');
    await desktop.locator('[data-heatmap-ready]').waitFor();
    assert.equal(await desktop.locator('[data-heatmap-view="52"] [data-tip-date]').count(), 364);
    const full = await desktop.locator('[data-heatmap-view="52"]').boundingBox();
    const last = await desktop.locator('[data-heatmap-view="52"] [data-tip-date]').last().boundingBox();
    assert.ok(Math.abs(full.x + full.width - last.x - last.width) < 2, 'desktop grid must fill full width');
    assert.ok(Math.abs(last.width - last.height) < 1, 'heatmap cells must be square');
    await desktop.locator('[data-heatmap-select="26"]').click();
    assert.ok(await desktop.locator('[data-heatmap-view="26"]').isVisible());
    const half = await desktop.locator('[data-heatmap-view="26"]').boundingBox();
    const halfLast = await desktop.locator('[data-heatmap-view="26"] [data-tip-date]').last().boundingBox();
    assert.ok(Math.abs(half.x + half.width - halfLast.x - halfLast.width) < 2);
    assert.ok(Math.abs(halfLast.width - halfLast.height) < 1);
    await desktop.locator('[data-heatmap-view="26"] .heatmap-today').hover();
    assert.ok(await desktop.locator('[data-heatmap-tooltip]').isVisible());
    checks.push('desktop 52/26 switch, full-width square cells, tooltip');
    await desktop.locator('#theme-toggle-btn').click();
    assert.equal(await desktop.locator('html').getAttribute('class'), 'dark');
    await desktop.locator('#theme-toggle-btn').click();
    await desktop.keyboard.press('Control+k');
    await desktop.locator('#search-input').fill('SRF');
    await desktop.locator('[data-search-item]').first().waitFor();
    assert.ok(await desktop.locator('#search-results').innerText().then((text) => text.includes('SRF')));
    await desktop.keyboard.press('Escape');
    checks.push('light/dark theme, full-text search and Escape');

    await desktop.goto('http://learnlog.test/learn_plan/daily/2026-11-28-hsi-msi-degradation/');
    assert.equal(await desktop.locator('.card-gallery figure').count(), 6);
    const images = desktop.locator('.card-gallery img');
    const boxes = await images.evaluateAll((nodes) => nodes.map((node) => { const b = node.getBoundingClientRect(); return { x: b.x, y: b.y }; }));
    assert.ok(Math.abs(boxes[0].y - boxes[2].y) < 1 && boxes[3].y > boxes[0].y, 'desktop gallery must have 3 columns');
    await images.first().scrollIntoViewIfNeeded();
    await desktop.waitForFunction(() => Array.from(document.querySelectorAll('.card-gallery img')).every((image) => image.complete && image.naturalWidth > 0));
    await desktop.locator('.card-gallery').screenshot({ path: path.join(work, 'gallery.png') });
    await images.first().click();
    await desktop.locator('#lightbox.flex').waitFor();
    const original = await desktop.locator('#lightbox-img').getAttribute('src');
    await desktop.keyboard.press('ArrowRight');
    assert.notEqual(await desktop.locator('#lightbox-img').getAttribute('src'), original);
    await desktop.keyboard.press('ArrowLeft');
    assert.equal(await desktop.locator('#lightbox-img').getAttribute('src'), original);
    await desktop.keyboard.press('Escape');
    checks.push('3-column gallery, lightbox click, left/right and Escape');
    await desktop.locator('[data-toc-desktop] [data-toc-expand-all]').click();
    const h5 = desktop.locator('[data-toc-desktop] [data-depth="5"] [data-toc-link]').first();
    const slug = await h5.getAttribute('data-slug');
    await h5.click();
    await desktop.waitForFunction((slug) => {
      const h = Array.from(document.querySelectorAll('[data-toc-content] h5')).find((node) => node.id === slug);
      return h && h.getBoundingClientRect().top >= 80 && h.getBoundingClientRect().top < 90;
    }, slug);
    assert.ok(await desktop.locator('[data-toc-desktop] .toc-link-active').getAttribute('data-slug').then((value) => value === slug));
    await desktop.locator('[data-back-to-top]:visible').click();
    await desktop.waitForFunction(() => window.scrollY < 2);
    await desktop.setViewportSize({ width: 1600, height: 1000 });
    assert.ok(await desktop.locator('[data-toc-desktop]').evaluate((node) => Math.abs(node.getBoundingClientRect().width - 300) < 1));
    checks.push('H5 anchor offset, ScrollSpy, return-to-top');
    await desktop.evaluate(() => {
      const node = document.createElement('div');
      node.className = 'mermaid';
      node.dataset.mermaidSource = 'graph TD; A-->B';
      document.querySelector('[data-toc-content]').append(node);
    });
    await desktop.locator('#theme-toggle-btn').click();
    await desktop.locator('.mermaid svg[data-test-theme="dark"]').waitFor();
    await desktop.locator('#theme-toggle-btn').click();
    await desktop.locator('.mermaid svg[data-test-theme="neutral"]').waitFor();
    assert.equal(await desktop.locator('[data-mermaid-source]').getAttribute('data-mermaid-source'), 'graph TD; A-->B');
    checks.push('Mermaid retained source + theme re-render (offline interface fixture)');
    await desktop.screenshot({ path: path.join(work, 'desktop.png') });

    const mobile = await pageFor(390, 844);
    await mobile.goto('http://learnlog.test/learn_plan/');
    await mobile.waitForFunction(() => document.querySelector('[data-heatmap-scroll]').scrollLeft > 0);
    await mobile.locator('[data-heatmap-select="26"]').click();
    await mobile.waitForFunction(() => { const el = document.querySelector('[data-heatmap-scroll]'); return Math.abs(el.scrollWidth - el.clientWidth - el.scrollLeft) < 2; });
    await mobile.locator('[data-heatmap-view="26"] .heatmap-today').hover();
    const tip = await mobile.locator('[data-heatmap-tooltip]').boundingBox();
    assert.ok(tip.x >= 7 && tip.x + tip.width <= 383, 'mobile tooltip must remain inside viewport');
    await mobile.screenshot({ path: path.join(work, 'mobile-heatmap.png') });
    checks.push('mobile horizontal latest-week alignment, view switch and tooltip clipping');
    await mobile.goto('http://learnlog.test/learn_plan/daily/2026-11-28-hsi-msi-degradation/');
    await mobile.locator('[data-toc-open]').click();
    await mobile.locator('[data-toc-sheet][open]').waitFor();
    await mobile.keyboard.press('Escape');
    assert.equal(await mobile.locator('[data-toc-sheet]').getAttribute('open'), null);
    await mobile.locator('[data-toc-open]').click();
    await mobile.locator('[data-toc-sheet] [data-depth="4"] [data-toc-link]').first().click();
    assert.equal(await mobile.locator('[data-toc-sheet]').getAttribute('open'), null);
    const mobileImages = await mobile.locator('.card-gallery img').evaluateAll((nodes) => nodes.slice(0, 3).map((node) => node.getBoundingClientRect().top));
    assert.ok(Math.abs(mobileImages[0] - mobileImages[1]) < 1 && mobileImages[2] > mobileImages[0]);
    checks.push('mobile sheet, Escape, anchor auto-close, 2-column gallery');
    fs.writeFileSync(path.join(work, 'site-ui.json'), JSON.stringify({ ok: true, checks }, null, 2));
    console.log(JSON.stringify({ ok: true, checks }, null, 2));
  } finally { await browser.close(); }
})().catch((error) => { console.error(error); process.exitCode = 1; });

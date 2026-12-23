import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { getReviewCounts } from '../src/utils/review.ts';
import { checkRepo } from '../../scripts/check_repo.mjs';
import { rehypeCardGallery } from '../src/plugins/rehype-card-gallery.mjs';

test('review due dates include today, exclude future and mastered rows, and retain legacy reminders', () => {
  const body = '| 编号 | 下次复习 | 状态 |\n| --- | --- | --- |\n| A | 2026-11-29 | 待复习 |\n| B | 2026-12-01 | 待复习 |\n| C | — | 待复习 |\n| D | 2026-11-01 | 已掌握 |';
  assert.deepEqual(getReviewCounts(body, '2026-11-29'), { pending: 3, due: 2, scheduled: 1, undated: 1 });
  assert.deepEqual(getReviewCounts('| 编号 | 状态 |\n| --- | --- |\n| A | 待复习 |', '2026-11-29'), { pending: 1, due: 1, scheduled: 0, undated: 1 });
  assert.equal(getReviewCounts('| 状态 | 下次复习 |\n| 待复习 | 2026-02-31 |', '2026-11-29').undated, 1);
});

test('card galleries preserve captions and never consume section 5 or unrelated images', () => {
  const text = (value) => ({ type: 'text', value });
  const el = (tagName, children) => ({ type: 'element', tagName, properties: {}, children });
  const image = () => el('p', [el('img', [])]);
  const root = { children: [el('h2', [text('4. 今日知识卡片预览')]), image(), el('p', [el('em', [text('caption')])]), image(), el('h2', [text('5. 今日总结与思考')]), image()] };
  rehypeCardGallery()(root);
  assert.deepEqual(root.children.map((node) => node.tagName), ['h2', 'div', 'h2', 'p']);
  assert.equal(root.children[1].children.length, 2);
  assert.equal(root.children[1].children[0].children[1].tagName, 'figcaption');
  const once = JSON.stringify(root);
  rehypeCardGallery()(root);
  assert.equal(JSON.stringify(root), once);
});

test('repository gate rejects temporary assets, oversized PNGs, missing links, and broken track JSON', () => {
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../output/cards-work/quality-gate-test');
  fs.mkdirSync(root, { recursive: true });
  const fixture = fs.mkdtempSync(path.join(root, 'case-'));
  try {
    fs.mkdirSync(path.join(fixture, 'assets/cards/2026-11'), { recursive: true });
    fs.mkdirSync(path.join(fixture, 'daily'));
    fs.mkdirSync(path.join(fixture, 'plan'));
    const png = path.join(fixture, 'assets/cards/2026-11/2026-11-29_01_test.png');
    const tracks = path.join(fixture, 'plan/tracks.json');
    const note = path.join(fixture, 'daily/test.md');
    fs.writeFileSync(png, 'small fixture');
    fs.writeFileSync(tracks, JSON.stringify({ site: {}, tracks: [{ id: 'test', theme: { color: 'indigo' } }] }));
    fs.writeFileSync(note, '![card](../assets/cards/2026-11/2026-11-29_01_test.png)\n<!-- ![ignored](../assets/cards/missing.png) -->');
    assert.equal(checkRepo(fixture).ok, true);
    const extra = path.join(fixture, 'assets/cards/test.html');
    fs.writeFileSync(extra, 'temporary');
    assert.equal(checkRepo(fixture).ok, false);
    fs.unlinkSync(extra);
    fs.writeFileSync(png, Buffer.alloc(500_000));
    assert.equal(checkRepo(fixture).ok, false);
    fs.unlinkSync(png);
    assert.equal(checkRepo(fixture).ok, false);
    fs.writeFileSync(tracks, '{bad');
    assert.ok(checkRepo(fixture).errors.some((error) => error.includes('tracks.json')));
  } finally {
    assert.ok(path.relative(root, fixture).startsWith('case-'));
    fs.rmSync(fixture, { recursive: true });
  }
});

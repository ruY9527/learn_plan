import assert from 'node:assert/strict';
import test from 'node:test';
import { buildTocTree } from '../src/utils/toc.ts';

const heading = (depth, text, slug = text) => ({ depth, text, slug });
const flatten = (nodes) => nodes.flatMap((node) => [node, ...flatten(node.children)]);
const none = { math: false, code: false, table: false, image: false };

test('H2–H5 hierarchy, skipped levels, descendant counts, and H1 boundaries', () => {
  const tree = buildTocTree([
    heading(1, 'Title'), heading(2, 'A'), heading(4, 'B'), heading(5, 'C'),
    heading(6, 'Excluded'), heading(3, 'D'), heading(1, 'New document'), heading(4, 'E'),
  ]);
  assert.deepEqual(flatten(tree).map(({ depth }) => depth), [2, 4, 5, 3, 4]);
  assert.equal(tree[0].descendantCount, 3);
  assert.equal(tree[0].children[0].descendantCount, 1);
  assert.equal(tree[1].text, 'E');
  assert.equal(tree[1].descendantCount, 0);
});

test('removes inline math delimiters and preserves Astro slugs without rawBody', () => {
  const [node] = buildTocTree([heading(5, 'Example ($H=2, W=2$), $x$', 'astro-generated-slug')]);
  assert.equal(node.text, 'Example (H=2, W=2), x');
  assert.equal(node.slug, 'astro-generated-slug');
  assert.deepEqual(node.badges, none);
});

test('badges describe only each heading’s own body, excluding fenced comments and examples', () => {
  const source = [
    'Preamble $ignored$ ![ignored](x.png)', '## Parent', 'Plain introduction.',
    '#### Code', '````python', '# Python comment', '#### Not a heading',
    '$fake$', '| --- | --- |', '![fake](x.png)', '```', '# Still inside longer fence', '````',
    '#### Math', '$x$ and $x+y$', '$$', 'z = x + y', '$$',
    '##### Table', '| A | B |', '| :--- | ---: |', '| 1 | 2 |',
    '##### Image', '![diagram](plot.png)', '#### Inline code', '`$x$ ![fake](x)`',
  ].join('\n');
  const nodes = flatten(buildTocTree([
    heading(2, 'Parent'), heading(4, 'Code'), heading(4, 'Math'),
    heading(5, 'Table'), heading(5, 'Image'), heading(4, 'Inline code'),
  ], source));
  assert.deepEqual(nodes.map(({ badges }) => badges), [
    none, { ...none, code: true }, { ...none, math: true },
    { ...none, table: true }, { ...none, image: true }, none,
  ]);
});

test('tilde fences, setext headings, frontmatter, repeated titles, and H6 section boundaries', () => {
  const source = [
    '---', 'title: "$notMath$"', '---', 'Parent', '------',
    '#### Repeat', '~~~python', '## Fake', '~~~',
    '#### Repeat', '![real](x.png)', '###### Detail excluded from TOC', '$notInRepeat$',
    '#### Last', '| A |', '| --- |', '| 1 |',
  ].join('\n');
  const nodes = flatten(buildTocTree([
    heading(2, 'Parent'), heading(4, 'Repeat', 'repeat'), heading(4, 'Repeat', 'repeat-1'),
    heading(6, 'Detail excluded from TOC'), heading(4, 'Last'),
  ], source));
  assert.deepEqual(nodes.map(({ badges }) => badges), [none, { ...none, code: true }, { ...none, image: true }, { ...none, table: true }]);
});

test('escaped syntax and inline code do not create badges', () => {
  const source = '## A\n\\$x\\$ and \\![escaped](x) and `$x$`\n## B\nPlain.';
  const nodes = buildTocTree([heading(2, 'A'), heading(2, 'B')], source);
  assert.deepEqual(nodes.map(({ badges }) => badges), [none, none]);
});

test('display math with an isolated equals sign cannot split a section as Setext', () => {
  const source = ['#### Sampling', '$$', '\\underbrace{Y}_{B \\times hw}', '=', 'ZBS', '$$', '| A |', '| --- |', '#### Next', 'Plain'].join('\n');
  const nodes = buildTocTree([heading(4, 'Sampling'), heading(4, 'Next')], source);
  assert.deepEqual(nodes.map(({ badges }) => badges), [{ ...none, math: true, table: true }, none]);
});

test('commented image templates and headings are invisible; code comments remain code', () => {
  const source = ['## A', '<!-- example: ![cover](cover.png) -->', '<!--', '#### Hidden heading', '$hidden$', '-->', '#### B', '```html', '<!--', '```', '#### C', '$x$'].join('\n');
  const nodes = flatten(buildTocTree([heading(2, 'A'), heading(4, 'B'), heading(4, 'C')], source));
  assert.deepEqual(nodes.map(({ badges }) => badges), [none, { ...none, code: true }, { ...none, math: true }]);
});

test('literal HTML comment openers in inline code do not consume later sections', () => {
  const source = ['## A', 'Use `<!--` or ``a ` <!--`` literally.', '#### B', '$x$', '#### C', '![real](plot.png)'].join('\n');
  const nodes = flatten(buildTocTree([heading(2, 'A'), heading(4, 'B'), heading(4, 'C')], source));
  assert.deepEqual(nodes.map(({ badges }) => badges), [none, { ...none, math: true }, { ...none, image: true }]);
});

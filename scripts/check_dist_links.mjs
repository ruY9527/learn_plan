import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const defaultRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const BASE_PREFIX = '/learn_plan';

const walk = (dir) =>
  fs.existsSync(dir)
    ? fs.readdirSync(dir, { withFileTypes: true }).flatMap((entry) =>
        entry.isDirectory() ? walk(path.join(dir, entry.name)) : [path.join(dir, entry.name)]
      )
    : [];

function resolveDistTarget(distDir, rawUrl, exactFiles) {
  const clean = rawUrl.split('#')[0].split('?')[0];
  if (!clean || clean === BASE_PREFIX || clean === `${BASE_PREFIX}/`) {
    return exactFiles.has('index.html') ? path.join(distDir, 'index.html') : null;
  }
  if (!clean.startsWith(`${BASE_PREFIX}/`)) return null;
  let rel;
  try {
    rel = decodeURIComponent(clean.slice(BASE_PREFIX.length + 1));
  } catch {
    return '__INVALID_URI__';
  }
  const direct = path.resolve(distDir, rel);
  if (!direct.startsWith(distDir + path.sep) && direct !== distDir) return '__OUT_OF_DIST__';
  const norm = path.relative(distDir, direct).split(path.sep).join('/');
  if (exactFiles.has(norm)) return direct;
  const asIndex = norm ? `${norm}/index.html` : 'index.html';
  if (exactFiles.has(asIndex)) return path.join(distDir, asIndex);
  const asHtml = `${norm}.html`;
  if (exactFiles.has(asHtml)) return path.join(distDir, asHtml);
  return null;
}

export function checkDistLinks(root = defaultRoot) {
  const distDir = path.join(root, 'site', 'dist');
  if (!fs.existsSync(distDir)) {
    return { ok: false, files: 0, checked: 0, errors: ['site/dist 不存在，请先执行 npm --prefix site run build'] };
  }

  const allFiles = walk(distDir);
  const exactFiles = new Set(allFiles.map((f) => path.relative(distDir, f).split(path.sep).join('/')));
  const htmlFiles = allFiles.filter((f) => f.endsWith('.html'));
  const errors = [];
  let checked = 0;

  for (const file of htmlFiles) {
    const content = fs.readFileSync(file, 'utf8');
    const relFile = path.relative(distDir, file);
    for (const match of content.matchAll(/\b(?:href|src)="([^"]+)"/g)) {
      const url = match[1].trim();
      if (!url.startsWith(`${BASE_PREFIX}/`) && url !== BASE_PREFIX) continue;
      checked++;
      const resolved = resolveDistTarget(distDir, url, exactFiles);
      if (!resolved || resolved === '__INVALID_URI__' || resolved === '__OUT_OF_DIST__') {
        errors.push(`站内死链：${relFile} → ${url}`);
      }
    }
  }

  return { ok: errors.length === 0, files: htmlFiles.length, checked, errors };
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  const result = checkDistLinks(defaultRoot);
  if (result.ok) {
    console.log(`PASS: checked ${result.checked} internal links across ${result.files} HTML files; 0 broken links.`);
  } else {
    result.errors.slice(0, 50).forEach((error) => console.error(`FAIL: ${error}`));
    if (result.errors.length > 50) console.error(`... and ${result.errors.length - 50} more broken links.`);
  }
  process.exitCode = result.ok ? 0 : 1;
}

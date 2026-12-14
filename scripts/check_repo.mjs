import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const defaultRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const walk = (dir) =>
  fs.existsSync(dir)
    ? fs.readdirSync(dir, { withFileTypes: true }).flatMap((entry) =>
        entry.isDirectory() ? walk(path.join(dir, entry.name)) : [path.join(dir, entry.name)]
      )
    : [];

const ALLOWED_COLORS = new Set([
  'indigo', 'emerald', 'sky', 'violet', 'amber', 'slate',
  'cyan', 'teal', 'orange', 'rose', 'fuchsia',
]);

export function checkRepo(root = defaultRoot) {
  const errors = [];
  const warnings = [];
  const assets = path.join(root, 'assets/cards');
  const files = walk(assets);
  const allPngs = new Set();
  const referencedPngs = new Set();

  let images = 0;
  for (const file of files) {
    const name = path.basename(file);
    if (name === '.gitkeep') continue;
    if (!/^\d{4}-\d{2}-\d{2}_\d{2}_[a-z][a-z0-9_-]*\.png$/.test(name)) {
      errors.push(`资产目录含临时文件或非规范 PNG：${path.relative(root, file)}`);
    }
    if (path.extname(file).toLowerCase() === '.png') {
      images++;
      allPngs.add(path.resolve(file));
      if (fs.statSync(file).size >= 500_000) {
        errors.push(`PNG 必须小于 500 KB：${path.relative(root, file)}`);
      }
    }
  }

  let config = null;
  try {
    config = JSON.parse(fs.readFileSync(path.join(root, 'plan/tracks.json'), 'utf8'));
    if (!Array.isArray(config.tracks) || !config.site) throw new Error('缺少 site 或 tracks 数组');
    const ids = config.tracks.map((track) => track.id);
    if (ids.some((id) => typeof id !== 'string' || !id) || new Set(ids).size !== ids.length) {
      throw new Error('专题 id 为空或重复');
    }
    const seenColors = new Map();
    for (const track of config.tracks) {
      if (track.dir) {
        const dirPath = path.join(root, track.dir);
        if (!fs.existsSync(dirPath) || !fs.statSync(dirPath).isDirectory()) {
          errors.push(`tracks.json 专题目录不存在：${track.id} → ${track.dir}`);
        }
      }
      const color = track.theme?.color;
      if (!ALLOWED_COLORS.has(color)) {
        errors.push(`tracks.json 专题配色不受支持：${track.id} → ${color}`);
      } else if (seenColors.has(color)) {
        warnings.push(`tracks.json 专题配色冲突：${track.id} 与 ${seenColors.get(color)} 同为 ${color}`);
      } else {
        seenColors.set(color, track.id);
      }
    }
  } catch (error) {
    errors.push(`tracks.json 无效：${error.message}`);
  }

  const canonicalIds = new Set((config?.tracks || []).map((t) => t.id));
  let references = 0;
  for (const note of walk(path.join(root, 'daily')).filter((file) => file.endsWith('.md') && !file.endsWith('_template.md'))) {
    const raw = fs.readFileSync(note, 'utf8');
    const fmMatch = raw.match(/^---\r?\n([\s\S]*?)\r?\n---/);
    const fm = fmMatch ? fmMatch[1] : '';
    const trackMatch = fm.match(/^track:\s*([^\r\n#]+)/m);
    if (trackMatch && canonicalIds.size > 0) {
      const trackVal = trackMatch[1].trim().replace(/^['"]|['"]$/g, '');
      if (!canonicalIds.has(trackVal)) {
        warnings.push(`笔记使用了非规范专题 id：${path.relative(root, note)} → track: ${trackVal}`);
      }
    }

    let fenced = '';
    const body = raw
      .replace(/<!--[\s\S]*?-->/g, '')
      .split(/\r?\n/)
      .filter((line) => {
        const marker = line.match(/^ {0,3}(`{3,}|~{3,})/);
        if (marker && !fenced) { fenced = marker[1]; return false; }
        if (fenced) {
          if (new RegExp(`^ {0,3}${fenced[0]}{${fenced.length},}\\s*$`).test(line)) fenced = '';
          return false;
        }
        return true;
      })
      .join('\n')
      .replace(/(`+)[\s\S]*?\1/g, '');

    const links = [...body.matchAll(/!\[[^\]]*\]\(\s*<?(\.\.\/assets\/cards\/[^\s)>]+)>?(?:\s+["'][^\n]*?["'])?\s*\)/g)].map((match) => match[1]);
    const definitions = new Map(
      [...body.matchAll(/^\s*\[([^\]]+)\]:\s*<?(\.\.\/assets\/cards\/[^\s>]+)>?/gm)].map((match) => [match[1].toLowerCase(), match[2]])
    );
    for (const match of body.matchAll(/!\[([^\]]*)\]\[([^\]]*)\]/g)) {
      const destination = definitions.get((match[2] || match[1]).toLowerCase());
      if (destination) links.push(destination);
    }

    const hasCardsMatch = fm.match(/^hasCards:\s*(true|false)\b/m);
    if (hasCardsMatch) {
      const declared = hasCardsMatch[1] === 'true';
      if (declared && links.length === 0) {
        errors.push(`笔记声明 hasCards: true 但未引用任何卡片：${path.relative(root, note)}`);
      }
      if (!declared && links.length > 0) {
        errors.push(`笔记声明 hasCards: false 但实际引用了 ${links.length} 张卡片：${path.relative(root, note)}`);
      }
    }

    for (const link of links) {
      references++;
      let decoded;
      try { decoded = decodeURIComponent(link.split(/[?#]/)[0]); } catch { errors.push(`图片 URL 编码无效：${link}`); continue; }
      const destination = path.resolve(path.dirname(note), decoded);
      const relative = path.relative(assets, destination);
      if (relative.startsWith('..') || path.isAbsolute(relative) || !fs.existsSync(destination) || !fs.statSync(destination).isFile()) {
        errors.push(`笔记图片不存在或越出卡片目录：${path.relative(root, note)} → ${link}`);
      } else {
        referencedPngs.add(destination);
      }
    }
  }

  for (const png of allPngs) {
    if (!referencedPngs.has(png)) {
      warnings.push(`孤儿卡片 PNG（未被任何 daily 笔记引用）：${path.relative(root, png)}`);
    }
  }

  return { ok: !errors.length, images, references, errors, warnings };
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  const index = process.argv.indexOf('--root');
  const result = checkRepo(index >= 0 ? path.resolve(process.argv[index + 1]) : defaultRoot);
  result.warnings.forEach((warning) => console.warn(`WARN: ${warning}`));
  if (result.ok) {
    console.log(`PASS: ${result.images} PNG, ${result.references} card references, tracks.json valid; no temporary assets.`);
  } else {
    result.errors.forEach((error) => console.error(`FAIL: ${error}`));
  }
  process.exitCode = result.ok ? 0 : 1;
}

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const defaultRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const walk = (dir) => fs.existsSync(dir) ? fs.readdirSync(dir, { withFileTypes: true }).flatMap((entry) => entry.isDirectory() ? walk(path.join(dir, entry.name)) : [path.join(dir, entry.name)]) : [];

export function checkRepo(root = defaultRoot) {
  const errors = [];
  const assets = path.join(root, 'assets/cards');
  const files = walk(assets);
  let images = 0;
  for (const file of files) {
    const name = path.basename(file);
    if (name === '.gitkeep') continue;
    if (!/^\d{4}-\d{2}-\d{2}_\d{2}_[a-z][a-z0-9_-]*\.png$/.test(name)) errors.push(`资产目录含临时文件或非规范 PNG：${path.relative(root, file)}`);
    if (path.extname(file).toLowerCase() === '.png') {
      images++;
      if (fs.statSync(file).size >= 500_000) errors.push(`PNG 必须小于 500 KB：${path.relative(root, file)}`);
    }
  }
  let references = 0;
  for (const note of walk(path.join(root, 'daily')).filter((file) => file.endsWith('.md') && !file.endsWith('_template.md'))) {
    let fenced = '';
    const body = fs.readFileSync(note, 'utf8').replace(/<!--[\s\S]*?-->/g, '').split(/\r?\n/).filter((line) => {
      const marker = line.match(/^ {0,3}(`{3,}|~{3,})/);
      if (marker && !fenced) { fenced = marker[1]; return false; }
      if (fenced) { if (new RegExp(`^ {0,3}${fenced[0]}{${fenced.length},}\\s*$`).test(line)) fenced = ''; return false; }
      return true;
    }).join('\n').replace(/(`+)[\s\S]*?\1/g, '');
    const links = [...body.matchAll(/!\[[^\]]*\]\(\s*<?(\.\.\/assets\/cards\/[^\s)>]+)>?(?:\s+["'][^\n]*?["'])?\s*\)/g)].map((match) => match[1]);
    const definitions = new Map([...body.matchAll(/^\s*\[([^\]]+)\]:\s*<?(\.\.\/assets\/cards\/[^\s>]+)>?/gm)].map((match) => [match[1].toLowerCase(), match[2]]));
    for (const match of body.matchAll(/!\[([^\]]*)\]\[([^\]]*)\]/g)) {
      const destination = definitions.get((match[2] || match[1]).toLowerCase());
      if (destination) links.push(destination);
    }
    for (const link of links) {
      references++;
      let decoded;
      try { decoded = decodeURIComponent(link.split(/[?#]/)[0]); } catch { errors.push(`图片 URL 编码无效：${link}`); continue; }
      const destination = path.resolve(path.dirname(note), decoded);
      const relative = path.relative(assets, destination);
      if (relative.startsWith('..') || path.isAbsolute(relative) || !fs.existsSync(destination) || !fs.statSync(destination).isFile()) errors.push(`笔记图片不存在或越出卡片目录：${path.relative(root, note)} → ${link}`);
    }
  }
  try {
    const config = JSON.parse(fs.readFileSync(path.join(root, 'plan/tracks.json'), 'utf8'));
    if (!Array.isArray(config.tracks) || !config.site) throw new Error('缺少 site 或 tracks 数组');
    const ids = config.tracks.map((track) => track.id);
    if (ids.some((id) => typeof id !== 'string' || !id) || new Set(ids).size !== ids.length) throw new Error('专题 id 为空或重复');
  } catch (error) { errors.push(`tracks.json 无效：${error.message}`); }
  return { ok: !errors.length, images, references, errors };
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  const index = process.argv.indexOf('--root');
  const result = checkRepo(index >= 0 ? path.resolve(process.argv[index + 1]) : defaultRoot);
  if (result.ok) console.log(`PASS: ${result.images} PNG, ${result.references} card references, tracks.json valid; no temporary assets.`);
  else result.errors.forEach((error) => console.error(`FAIL: ${error}`));
  process.exitCode = result.ok ? 0 : 1;
}

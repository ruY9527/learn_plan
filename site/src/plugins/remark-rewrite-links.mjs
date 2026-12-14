import fs from 'node:fs';
import path from 'node:path';

function walkTree(node, visitor) {
  if (!node || typeof node !== 'object') return;
  visitor(node);
  if (Array.isArray(node.children)) {
    for (const child of node.children) {
      walkTree(child, visitor);
    }
  }
}

function loadTracksConfig(repoRoot) {
  const configPath = path.join(repoRoot, 'plan', 'tracks.json');
  try {
    return JSON.parse(fs.readFileSync(configPath, 'utf8'));
  } catch {
    return { site: {}, tracks: [] };
  }
}

export function remarkRewriteRepoLinks(options = {}) {
  const base = (options.base || '/learn_plan').replace(/\/$/, '');
  const repoRoot = path.resolve(options.repoRoot || path.resolve(process.cwd(), '..'));
  const config = loadTracksConfig(repoRoot);
  const repoUrl = (config?.site?.repoUrl || '').replace(/\/$/, '');

  // Build normalized dir -> trackId table from plan/tracks.json (SSOT)
  const dirMappings = (config?.tracks || [])
    .filter((t) => typeof t.dir === 'string' && t.dir.trim())
    .map((t) => ({
      dir: t.dir.replace(/\\/g, '/').replace(/^\/+|\/+$/g, ''),
      lowerDir: t.dir.replace(/\\/g, '/').replace(/^\/+|\/+$/g, '').toLowerCase(),
      id: t.id,
    }))
    .sort((a, b) => b.lowerDir.length - a.lowerDir.length);

  return (tree, file) => {
    const filePath = file?.history?.[0] || file?.path;
    if (!filePath) return;
    const fileDir = path.dirname(filePath);

    walkTree(tree, (node) => {
      if (node.type !== 'link' || typeof node.url !== 'string') return;
      const rawUrl = node.url.trim();
      if (
        !rawUrl ||
        rawUrl.startsWith('#') ||
        rawUrl.startsWith('http://') ||
        rawUrl.startsWith('https://') ||
        rawUrl.startsWith('mailto:') ||
        rawUrl.startsWith('/')
      ) {
        return;
      }

      const [pathPart, hashPart] = rawUrl.split('#');
      if (!pathPart.toLowerCase().endsWith('.md')) return;

      const resolved = path.resolve(fileDir, pathPart);
      const rel = path.relative(repoRoot, resolved).replace(/\\/g, '/');
      if (rel.startsWith('..')) return;

      const hash = hashPart ? `#${hashPart}` : '';
      const lower = rel.toLowerCase();

      if (lower === 'plan/plan.md') {
        node.url = `${base}/plan${hash}`;
        return;
      }
      if (lower === 'plan/review_pool.md') {
        node.url = `${base}/plan#review`;
        return;
      }
      if (lower.startsWith('daily/')) {
        const slug = rel.slice('daily/'.length).replace(/\.md$/i, '');
        node.url = `${base}/daily/${slug}${hash}`;
        return;
      }

      for (const mapping of dirMappings) {
        if (lower === `${mapping.lowerDir}/readme.md`) {
          node.url = `${base}/topics/${mapping.id}${hash}`;
          return;
        }
        if (lower.startsWith(`${mapping.lowerDir}/`)) {
          const sub = rel.slice(mapping.dir.length + 1).replace(/\.md$/i, '');
          node.url = `${base}/topics/${mapping.id}/${sub}${hash}`;
          return;
        }
      }

      // Fallback for unregistered topics/<folder>/... directories
      if (lower.startsWith('topics/')) {
        const rest = rel.slice('topics/'.length).replace(/\.md$/i, '');
        const parts = rest.split('/');
        const folder = parts[0].toLowerCase().replace(/_/g, '-');
        const sub = parts.slice(1).join('/');
        node.url =
          !sub || sub.toLowerCase() === 'readme'
            ? `${base}/topics/${folder}${hash}`
            : `${base}/topics/${folder}/${sub}${hash}`;
        return;
      }

      // Repo-only markdown files (e.g. plan/archive/*, README.md) -> link to GitHub blob
      if (repoUrl) {
        node.url = `${repoUrl}/blob/main/${rel}${hash}`;
      }
    });
  };
}

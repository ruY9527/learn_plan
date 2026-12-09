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

export function remarkRewriteRepoLinks(options = {}) {
  const base = (options.base || '/learn_plan').replace(/\/$/, '');
  const repoRoot = path.resolve(options.repoRoot || path.resolve(process.cwd(), '..'));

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
      } else if (lower === 'plan/review_pool.md') {
        node.url = `${base}/plan#review`;
      } else if (lower.startsWith('daily/')) {
        const slug = rel.slice('daily/'.length).replace(/\.md$/i, '');
        node.url = `${base}/daily/${slug}${hash}`;
      } else if (lower === 'hsi_msi_fusion/readme.md') {
        node.url = `${base}/topics/hsi-msi${hash}`;
      } else if (lower.startsWith('hsi_msi_fusion/')) {
        const slug = rel.slice('hsi_msi_fusion/'.length).replace(/\.md$/i, '');
        node.url = `${base}/topics/hsi-msi/${slug}${hash}`;
      } else if (lower === 'ai_agent/readme.md') {
        node.url = `${base}/topics/agent${hash}`;
      } else if (lower.startsWith('ai_agent/')) {
        const slug = rel.slice('ai_agent/'.length).replace(/\.md$/i, '');
        node.url = `${base}/topics/agent/${slug}${hash}`;
      } else if (lower.startsWith('topics/')) {
        const rest = rel.slice('topics/'.length).replace(/\.md$/i, '');
        const parts = rest.split('/');
        const folder = parts[0];
        const sub = parts.slice(1).join('/');
        const folderToTrack = {
          dip_exam: 'dip-exam',
          dl_math: 'dl-math',
          research_craft: 'research-craft',
          misc: 'misc',
        };
        const trackId = folderToTrack[folder.toLowerCase()] || folder.toLowerCase();
        if (!sub || sub.toLowerCase() === 'readme') {
          node.url = `${base}/topics/${trackId}${hash}`;
        } else {
          node.url = `${base}/topics/${trackId}/${sub}${hash}`;
        }
      }
    });
  };
}

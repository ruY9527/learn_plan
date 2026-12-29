import fs from 'node:fs';
import path from 'node:path';
import { createMarkdownProcessor } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { remarkRewriteRepoLinks } from '../plugins/remark-rewrite-links.mjs';
import { remarkInteractiveWidgets } from '../plugins/remark-interactive-widgets.mjs';
import { rehypeCardGallery } from '../plugins/rehype-card-gallery.mjs';

const BASE = '/learn_plan';
const REPO_ROOT = path.resolve(process.cwd(), '..');

let processorPromise: ReturnType<typeof createMarkdownProcessor> | null = null;

function getProcessor() {
  if (!processorPromise) {
    processorPromise = createMarkdownProcessor({
      remarkPlugins: [
        remarkMath,
        remarkInteractiveWidgets,
        [remarkRewriteRepoLinks, { base: BASE, repoRoot: REPO_ROOT }],
      ],
      rehypePlugins: [rehypeKatex, rehypeCardGallery],
      shikiConfig: {
        themes: {
          light: 'github-light',
          dark: 'github-dark-dimmed',
        },
        wrap: true,
      },
    });
  }
  return processorPromise;
}

/**
 * Rewrites relative Markdown image paths (e.g. ../assets/cards/2026-11/x.png)
 * to our static /learn_plan/book-assets/<repo-rel-path> endpoint so images work
 * identically in dev, preview, GitHub Pages, PDF print, and standalone HTML export.
 */
export function rewriteRelativeImagePaths(markdown: string, sourceAbsPath: string): string {
  const fileDir = path.dirname(sourceAbsPath);
  return markdown.replace(
    /(!\[[^\]]*\]\(\s*<?)([^)\s>]+)(>?(?:\s+["'][^"']*["'])?\s*\))/g,
    (full, prefix: string, rawTarget: string, suffix: string) => {
      const target = rawTarget.trim();
      if (
        !target ||
        target.startsWith('http://') ||
        target.startsWith('https://') ||
        target.startsWith('data:') ||
        target.startsWith('/')
      ) {
        return full;
      }
      const cleanTarget = decodeURIComponent(target.split(/[?#]/)[0]);
      const resolved = path.resolve(fileDir, cleanTarget);
      const rel = path.relative(REPO_ROOT, resolved).replace(/\\/g, '/');
      if (rel.startsWith('..') || !fs.existsSync(resolved)) {
        return full;
      }
      return `${prefix}${BASE}/book-assets/${rel}${suffix}`;
    }
  );
}

export async function renderSectionMarkdown(
  markdown: string,
  sourceAbsPath: string
): Promise<string> {
  if (!markdown.trim()) return '';
  const rewritten = rewriteRelativeImagePaths(markdown, sourceAbsPath);
  const processor = await getProcessor();
  const result = await processor.render(rewritten, {
    frontmatter: {},
    fileURL: new URL(`file:///${sourceAbsPath.replace(/\\/g, '/')}`),
  });
  return result.code;
}

import fs from 'node:fs';
import path from 'node:path';
import type { APIRoute, GetStaticPaths } from 'astro';
import { collectAllBookSources } from '../../utils/ebook';

const REPO_ROOT = path.resolve(process.cwd(), '..');

const MIME_MAP: Record<string, string> = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.svg': 'image/svg+xml',
};

function collectReferencedAssetPaths(markdown: string, sourceAbsPath: string): string[] {
  const fileDir = path.dirname(sourceAbsPath);
  const found: string[] = [];
  const matches = markdown.matchAll(/!\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+["'][^"']*["'])?\s*\)/g);
  for (const match of matches) {
    const target = match[1]?.trim();
    if (
      !target ||
      target.startsWith('http://') ||
      target.startsWith('https://') ||
      target.startsWith('data:') ||
      target.startsWith('/')
    ) {
      continue;
    }
    let cleanTarget = target.split(/[?#]/)[0];
    try {
      cleanTarget = decodeURIComponent(cleanTarget);
    } catch {
      continue;
    }
    const resolved = path.resolve(fileDir, cleanTarget);
    const rel = path.relative(REPO_ROOT, resolved).replace(/\\/g, '/');
    const ext = path.extname(resolved).toLowerCase();
    if (
      !rel.startsWith('..') &&
      !rel.startsWith('output/') &&
      !rel.startsWith('site/') &&
      MIME_MAP[ext] &&
      fs.existsSync(resolved) &&
      fs.statSync(resolved).isFile()
    ) {
      found.push(rel);
    }
  }
  return found;
}

export const getStaticPaths: GetStaticPaths = async () => {
  const sources = await collectAllBookSources();
  const uniqueRelPaths = new Set<string>();

  for (const src of sources) {
    const absPath = path.resolve(REPO_ROOT, src.sourcePath);
    for (const rel of collectReferencedAssetPaths(src.rawBody, absPath)) {
      uniqueRelPaths.add(rel);
    }
  }

  return Array.from(uniqueRelPaths).map((rel) => ({
    params: { path: rel },
    props: { rel },
  }));
};

export const GET: APIRoute = async ({ props }) => {
  const rel = props.rel as string;
  const absPath = path.resolve(REPO_ROOT, rel);
  if (!absPath.startsWith(REPO_ROOT + path.sep) || !fs.existsSync(absPath)) {
    return new Response('Not found', { status: 404 });
  }
  const ext = path.extname(absPath).toLowerCase();
  const contentType = MIME_MAP[ext] || 'application/octet-stream';
  const data = fs.readFileSync(absPath);
  return new Response(data, {
    headers: {
      'Content-Type': contentType,
      'Cache-Control': 'public, max-age=31536000, immutable',
    },
  });
};

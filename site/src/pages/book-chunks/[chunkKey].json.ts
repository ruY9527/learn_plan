import path from 'node:path';
import type { APIRoute, GetStaticPaths } from 'astro';
import {
  collectAllBookSources,
  parseMarkdownSections,
  type BookArticleChunk,
  type BookSectionChunk,
} from '../../utils/ebook';
import { renderSectionMarkdown, rewriteRelativeImagePaths } from '../../utils/ebook-markdown';

const REPO_ROOT = path.resolve(process.cwd(), '..');

export const getStaticPaths: GetStaticPaths = async () => {
  const sources = await collectAllBookSources();
  return sources.map((src) => ({
    params: { chunkKey: src.meta.chunkKey },
    props: { source: src },
  }));
};

export const GET: APIRoute = async ({ props }) => {
  const source = props.source as Awaited<ReturnType<typeof collectAllBookSources>>[number];
  const sourceAbsPath = path.resolve(REPO_ROOT, source.sourcePath);
  const parsedSections = parseMarkdownSections(source.rawBody);

  const sections: BookSectionChunk[] = await Promise.all(
    parsedSections.map(async (sec) => {
      const html = await renderSectionMarkdown(sec.markdown, sourceAbsPath);
      const cleanMarkdown = rewriteRelativeImagePaths(sec.markdown, sourceAbsPath);
      return {
        id: sec.id,
        slug: sec.slug,
        depth: sec.depth,
        heading: sec.heading,
        role: sec.role,
        parentId: sec.parentId,
        stats: sec.stats,
        html,
        markdown: cleanMarkdown,
      };
    })
  );

  const payload: BookArticleChunk = {
    key: source.meta.key,
    chunkKey: source.meta.chunkKey,
    title: source.meta.title,
    sourcePath: source.sourcePath,
    sections,
  };

  return new Response(JSON.stringify(payload), {
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
};

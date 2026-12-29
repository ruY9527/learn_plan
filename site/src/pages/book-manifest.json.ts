import path from 'node:path';
import type { APIRoute } from 'astro';
import { SITE_CONFIG, TRACKS } from '../config/tracks';
import { collectAllBookSources, loadOfficialRecipes, type BookManifest } from '../utils/ebook';
import { withBase } from '../utils/helpers';

const REPO_ROOT = path.resolve(process.cwd(), '..');

export const GET: APIRoute = async () => {
  const sources = await collectAllBookSources();
  const officialRecipes = loadOfficialRecipes(REPO_ROOT);

  const manifest: BookManifest = {
    version: 1,
    generatedAt: new Date().toISOString(),
    site: {
      name: SITE_CONFIG.name,
      subtitle: SITE_CONFIG.subtitle,
      author: SITE_CONFIG.author,
      baseUrl: withBase('/'),
    },
    tracks: TRACKS.map((t) => ({
      id: t.id,
      name: t.name,
      shortName: t.shortName,
      color: t.theme.color,
      gradient: t.theme.gradient,
      tint: t.theme.tint,
    })),
    articles: sources.map((s) => s.meta),
    officialRecipes,
  };

  return new Response(JSON.stringify(manifest), {
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
};

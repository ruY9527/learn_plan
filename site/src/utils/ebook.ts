import fs from 'node:fs';
import path from 'node:path';
import { getCollection } from 'astro:content';
import { TRACKS, getTrackStyle, resolveTrackId } from '../config/tracks';
import {
  countEffectiveWords,
  extractExcerpt,
  formatDate,
  getTypeLabel,
  hasEmbeddedCards,
  withBase,
} from './helpers';
import { getAllTopicDocs } from './topics';

export type BookSectionRole = 'morning' | 'core' | 'feynman' | 'cards' | 'summary' | 'preamble' | 'other';

export type BookCollectionKind = 'daily' | 'hsiDocs' | 'agentDocs' | 'topicDocs';

export interface BookSectionStats {
  words: number;
  formulas: number;
  codeBlocks: number;
  tables: number;
  images: number;
  cards: number;
  blockquotes: number;
}

export interface BookSectionMeta {
  id: string;
  slug: string;
  depth: number; // 0 = preamble, 2 = H2, 3 = H3
  heading: string;
  role: BookSectionRole;
  parentId: string | null;
  stats: BookSectionStats;
}

export interface BookSectionChunk extends BookSectionMeta {
  html: string;
  markdown: string;
}

export interface BookArticleMeta {
  key: string; // e.g. daily/2026-11-28-hsi-msi-degradation
  chunkKey: string; // URL-safe flat id for /book-chunks/<chunkKey>.json
  collection: BookCollectionKind;
  sourcePath: string; // repo-relative path to .md file
  url: string;
  title: string;
  subtitle?: string;
  date?: string;
  week?: string;
  track: string;
  trackName: string;
  trackShortName: string;
  secondaryTracks: string[];
  type: string;
  typeLabel: string;
  status: string;
  tags: string[];
  hasCards: boolean;
  summary: string;
  isDaily5Section: boolean;
  sections: BookSectionMeta[];
  stats: BookSectionStats;
}

export interface BookArticleChunk {
  key: string;
  chunkKey: string;
  title: string;
  sourcePath: string;
  sections: BookSectionChunk[];
}

export interface BookElementFilters {
  formulas: boolean;
  codeBlocks: boolean;
  tables: boolean;
  images: boolean;
  cards: boolean;
  blockquotes: boolean;
}

export interface BookAppendixOptions {
  toc: boolean;
  colophon: boolean;
  tagIndex: boolean;
  cardGallery: boolean;
  formulaSheet: boolean;
  references: boolean;
}

export interface BookStyleOptions {
  theme: 'academic' | 'minimal' | 'dark' | 'journal';
  pageSize: 'a4' | 'a5' | 'tablet' | 'scroll';
  fontSize: number; // px base
  lineHeight: number;
  showHeaderFooter: boolean;
  coverGradient: [string, string];
  imageMode: 'external' | 'inline' | 'skip-cards' | 'none';
}

export type BookRecipeItem =
  | {
      kind: 'part';
      id: string;
      title: string;
      subtitle?: string;
    }
  | {
      kind: 'article';
      key: string;
      includedSectionIds?: string[]; // undefined = inherit global preset/roles
      excludedSectionIds?: string[];
      elementsOverride?: Partial<BookElementFilters>;
      introNote?: string;
    };

export interface BookRecipeFilter {
  collections?: BookCollectionKind[];
  tracks?: string[];
  types?: string[];
  statuses?: string[];
  tags?: string[];
  tagMode?: 'or' | 'and';
  dateFrom?: string;
  dateTo?: string;
  week?: string;
  onlyWithCards?: boolean;
  query?: string;
}

export interface BookRecipe {
  id: string;
  title: string;
  subtitle: string;
  author: string;
  description: string;
  mode: 'static' | 'dynamic';
  preset: 'full' | 'lecture' | 'review' | 'thinking' | 'custom';
  enabledRoles: BookSectionRole[];
  elements: BookElementFilters;
  appendix: BookAppendixOptions;
  style: BookStyleOptions;
  filter: BookRecipeFilter;
  items: BookRecipeItem[];
  updatedAt?: string;
  badge?: string;
}

export interface BookTrackInfo {
  id: string;
  name: string;
  shortName: string;
  color: string;
  gradient: [string, string];
  tint: string;
}

export interface BookManifest {
  version: number;
  generatedAt: string;
  site: {
    name: string;
    subtitle: string;
    author: string;
    baseUrl: string;
  };
  tracks: BookTrackInfo[];
  articles: BookArticleMeta[];
  officialRecipes: BookRecipe[];
}

export interface ParsedMarkdownSection {
  id: string;
  slug: string;
  depth: number;
  heading: string;
  role: BookSectionRole;
  parentId: string | null;
  markdown: string;
  stats: BookSectionStats;
}

export const ROLE_LABELS: Record<BookSectionRole, string> = {
  preamble: '导言',
  morning: '晨间复习',
  core: '核心学习内容',
  feynman: '费曼复盘',
  cards: '知识卡片',
  summary: '总结与思考',
  other: '其他小节',
};

export function toChunkKey(key: string): string {
  return key
    .toLowerCase()
    .replace(/[^a-z0-9/_-]+/g, '-')
    .replace(/\//g, '__')
    .replace(/-+/g, '-')
    .replace(/^[-_]+|[-_]+$/g, '');
}

export function slugifyHeading(text: string): string {
  const cleaned = text
    .replace(/[*_`~]/g, '')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/<[^>]+>/g, '')
    .trim()
    .toLowerCase();
  const slug = cleaned
    .replace(/[^\p{L}\p{N}\s-]+/gu, '')
    .replace(/\s+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^-|-$/g, '');
  return slug || 'section';
}

export function detectSectionRole(heading: string, depth: number): BookSectionRole {
  if (depth === 0) return 'preamble';
  const clean = heading.replace(/[*_`]/g, '').trim();
  if (/^(?:1\s*[.、:：]\s*)?.*晨间复习|复习回顾|昨日回顾/.test(clean)) return 'morning';
  if (/^(?:2\s*[.、:：]\s*)?.*(?:核心学习|今日核心|主要内容|正文|核心内容)/.test(clean)) return 'core';
  if (/^(?:3\s*[.、:：]\s*)?.*费曼/.test(clean)) return 'feynman';
  if (/^(?:[34]\s*[.、:：]\s*)?.*知识卡片/.test(clean)) return 'cards';
  if (/^(?:[45]\s*[.、:：]\s*)?.*(?:总结与思考|今日总结|思考与反思|总结复盘|小结)/.test(clean)) return 'summary';
  return 'other';
}

export function stripFrontmatter(raw: string): string {
  return raw.replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n?/, '');
}

export function computeSectionStats(markdown: string, role: BookSectionRole): BookSectionStats {
  const withoutComments = markdown.replace(/<!--[\s\S]*?-->/g, '');
  const codeBlockMatches = withoutComments.match(/```[\s\S]*?```/g) || [];
  const withoutCode = withoutComments.replace(/```[\s\S]*?```/g, ' ');

  const displayMath = withoutCode.match(/\$\$[\s\S]*?\$\$/g) || [];
  const withoutDisplayMath = withoutCode.replace(/\$\$[\s\S]*?\$\$/g, ' ');
  const inlineMath = withoutDisplayMath.match(/(?<!\$)\$(?!\$)[^\n$]{1,120}?(?<!\$)\$(?!\$)/g) || [];

  const tableLines = withoutCode.match(/^\|.+\|\s*\r?\n\|[\s:|-]+\|/gm) || [];
  const imageMatches = withoutCode.match(/!\[[^\]]*\]\([^)]+\)/g) || [];
  const cardMatches = withoutCode.match(/!\[[^\]]*\]\([^)]*assets\/cards\/[^)]+\.png[^)]*\)/gi) || [];
  const blockquoteMatches = withoutCode.match(/^>\s+.+/gm) || [];

  const isCardSection = role === 'cards';
  return {
    words: countEffectiveWords(withoutComments),
    formulas: displayMath.length + inlineMath.length,
    codeBlocks: codeBlockMatches.length,
    tables: tableLines.length,
    images: imageMatches.length,
    cards: isCardSection ? Math.max(cardMatches.length, imageMatches.length) : cardMatches.length,
    blockquotes: blockquoteMatches.length,
  };
}

export function sumSectionStats(sections: Array<{ stats: BookSectionStats }>): BookSectionStats {
  return sections.reduce<BookSectionStats>(
    (acc, s) => ({
      words: acc.words + s.stats.words,
      formulas: acc.formulas + s.stats.formulas,
      codeBlocks: acc.codeBlocks + s.stats.codeBlocks,
      tables: acc.tables + s.stats.tables,
      images: acc.images + s.stats.images,
      cards: acc.cards + s.stats.cards,
      blockquotes: acc.blockquotes + s.stats.blockquotes,
    }),
    { words: 0, formulas: 0, codeBlocks: 0, tables: 0, images: 0, cards: 0, blockquotes: 0 }
  );
}

/**
 * Splits a Markdown document into Preamble / H2 / H3 sections while respecting fenced code blocks.
 * H3 sections inherit their parent H2's role so presets like "核心学习内容" naturally keep sub-sections.
 */
export function parseMarkdownSections(rawBody: string | undefined): ParsedMarkdownSection[] {
  if (!rawBody) return [];
  const body = stripFrontmatter(rawBody);
  const lines = body.split(/\r?\n/);

  interface RawBucket {
    depth: number;
    heading: string;
    lines: string[];
  }

  const buckets: RawBucket[] = [];
  let current: RawBucket | null = null;
  let fence = '';
  let skippedTopH1 = false;

  for (const line of lines) {
    const fenceMatch = line.match(/^ {0,3}(`{3,}|~{3,})/);
    if (fenceMatch) {
      if (!fence) {
        fence = fenceMatch[1];
      } else if (new RegExp(`^ {0,3}${fence[0]}{${fence.length},}\\s*$`).test(line)) {
        fence = '';
      }
    }

    if (!fence) {
      const h1 = line.match(/^#\s+(.+)$/);
      if (h1 && !skippedTopH1 && buckets.length === 0 && (!current || current.lines.every((l) => !l.trim()))) {
        skippedTopH1 = true;
        continue;
      }

      const h23 = line.match(/^(#{2,3})\s+(.+)$/);
      if (h23) {
        if (current) {
          const text = current.lines.join('\n').trim();
          if (current.depth > 0 || text.length > 0) {
            buckets.push(current);
          }
        }
        current = {
          depth: h23[1].length,
          heading: h23[2].replace(/\s+#+\s*$/, '').trim(),
          lines: [line],
        };
        continue;
      }
    }

    if (!current) {
      current = { depth: 0, heading: '导言', lines: [] };
    }
    current.lines.push(line);
  }

  if (current) {
    const text = current.lines.join('\n').trim();
    if (current.depth > 0 || text.length > 0) {
      buckets.push(current);
    }
  }

  const usedSlugs = new Map<string, number>();
  let currentH2Id: string | null = null;
  let currentH2Role: BookSectionRole = 'other';

  return buckets.map((bucket, idx) => {
    const baseSlug = bucket.depth === 0 ? 'preamble' : slugifyHeading(bucket.heading);
    const count = usedSlugs.get(baseSlug) ?? 0;
    usedSlugs.set(baseSlug, count + 1);
    const slug = count === 0 ? baseSlug : `${baseSlug}-${count + 1}`;
    const id = `s${idx}-${slug.slice(0, 40)}`;

    let role: BookSectionRole;
    let parentId: string | null = null;
    if (bucket.depth === 0) {
      role = 'preamble';
    } else if (bucket.depth === 2) {
      role = detectSectionRole(bucket.heading, 2);
      currentH2Id = id;
      currentH2Role = role;
    } else {
      parentId = currentH2Id;
      const ownRole = detectSectionRole(bucket.heading, 3);
      role = ownRole !== 'other' ? ownRole : currentH2Role;
    }

    const markdown = bucket.lines.join('\n').trim();
    // Skip empty placeholder preamble
    const stats = computeSectionStats(markdown, role);

    return {
      id,
      slug,
      depth: bucket.depth,
      heading: bucket.heading,
      role,
      parentId,
      markdown,
      stats,
    };
  });
}

function resolveDocSourcePath(collection: BookCollectionKind, id: string, trackId?: string): string {
  if (collection === 'daily') return `daily/${id}.md`;
  if (collection === 'hsiDocs') return `hsi_msi_fusion/${id}.md`;
  if (collection === 'agentDocs') return `ai_agent/${id}.md`;
  const track = TRACKS.find((t) => t.id === trackId);
  if (track?.dir) {
    return `${track.dir.replace(/\/$/, '')}/${id.split('/').slice(1).join('/') || 'README'}.md`;
  }
  return `topics/${id}.md`;
}

export interface CollectedBookSource {
  meta: BookArticleMeta;
  rawBody: string;
  sourcePath: string;
}

export function loadOfficialRecipes(repoRoot: string): BookRecipe[] {
  const dir = path.join(repoRoot, 'plan', 'books');
  if (!fs.existsSync(dir)) return [];
  const files = fs
    .readdirSync(dir)
    .filter((f) => f.endsWith('.json'))
    .sort();
  const recipes: BookRecipe[] = [];
  for (const file of files) {
    try {
      const parsed = JSON.parse(fs.readFileSync(path.join(dir, file), 'utf8')) as BookRecipe;
      if (parsed && parsed.id && parsed.title) {
        recipes.push(parsed);
      }
    } catch {
      // Ignore malformed recipe files gracefully
    }
  }
  return recipes;
}

export async function collectAllBookSources(): Promise<CollectedBookSource[]> {
  const [daily, topicDocs] = await Promise.all([getCollection('daily'), getAllTopicDocs()]);
  const sources: CollectedBookSource[] = [];

  for (const d of daily) {
    const trackId = resolveTrackId(d.data.track);
    const trackStyle = getTrackStyle(trackId);
    const key = `daily/${d.id}`;
    const sourcePath = resolveDocSourcePath('daily', d.id, trackId);
    const parsedSections = parseMarkdownSections(d.body);
    const rolesSet = new Set(parsedSections.filter((s) => s.depth === 2).map((s) => s.role));
    const isDaily5Section =
      rolesSet.has('morning') && rolesSet.has('core') && (rolesSet.has('feynman') || rolesSet.has('cards'));

    sources.push({
      rawBody: d.body || '',
      sourcePath,
      meta: {
        key,
        chunkKey: toChunkKey(key),
        collection: 'daily',
        sourcePath,
        url: withBase(`/daily/${d.id}`),
        title: d.data.topic,
        subtitle: d.data.summary,
        date: formatDate(d.data.date),
        week: d.data.week,
        track: trackId,
        trackName: trackStyle.label,
        trackShortName: trackStyle.shortName,
        secondaryTracks: (d.data.secondaryTracks || []).map((t) => resolveTrackId(t)),
        type: d.data.type,
        typeLabel: getTypeLabel(d.data.type),
        status: d.data.status,
        tags: d.data.tags || [],
        hasCards: hasEmbeddedCards(d.body, d.data.hasCards),
        summary: d.data.summary || extractExcerpt(d.body, 110),
        isDaily5Section,
        sections: parsedSections.map(({ markdown: _m, ...meta }) => meta),
        stats: sumSectionStats(parsedSections),
      },
    });
  }

  // Sort daily newest first, then topic docs by track + title
  sources.sort((a, b) => (b.meta.date || '').localeCompare(a.meta.date || ''));

  const topicSources: CollectedBookSource[] = [];
  for (const d of topicDocs) {
    const collection: BookCollectionKind =
      d.trackId === 'hsi-msi' ? 'hsiDocs' : d.trackId === 'agent' ? 'agentDocs' : 'topicDocs';
    const trackStyle = getTrackStyle(d.trackId);
    const key = `${collection}/${d.entry.id}`;
    const sourcePath = resolveDocSourcePath(collection, d.entry.id, d.trackId);
    const parsedSections = parseMarkdownSections(d.entry.body);

    topicSources.push({
      rawBody: d.entry.body || '',
      sourcePath,
      meta: {
        key,
        chunkKey: toChunkKey(key),
        collection,
        sourcePath,
        url: d.url,
        title: d.title,
        subtitle: d.category,
        date: d.entry.data.date ? formatDate(d.entry.data.date) : undefined,
        track: d.trackId,
        trackName: trackStyle.label,
        trackShortName: trackStyle.shortName,
        secondaryTracks: [],
        type: 'note',
        typeLabel: d.category,
        status: 'published',
        tags: d.tags || [],
        hasCards: hasEmbeddedCards(d.entry.body),
        summary: d.summary || extractExcerpt(d.entry.body, 110),
        isDaily5Section: false,
        sections: parsedSections.map(({ markdown: _m, ...meta }) => meta),
        stats: sumSectionStats(parsedSections),
      },
    });
  }

  topicSources.sort(
    (a, b) => a.meta.track.localeCompare(b.meta.track) || a.meta.title.localeCompare(b.meta.title, 'zh-CN')
  );

  return [...sources, ...topicSources];
}

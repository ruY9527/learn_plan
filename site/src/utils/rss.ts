import type { CollectionEntry } from 'astro:content';
import { SITE_CONFIG, getTrackStyle } from '../config/tracks';
import { extractExcerpt, formatDate, getTypeLabel, withBase } from './helpers';

const DEFAULT_SITE_ORIGIN = 'https://ruY9527.github.io';

export function escapeXml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

export function toAbsoluteUrl(site: URL | undefined, pathname: string): string {
  const origin = site ? site.origin : DEFAULT_SITE_ORIGIN;
  const normalized = pathname.startsWith('/') ? pathname : `/${pathname}`;
  return `${origin}${normalized}`;
}

export function formatRfc822Date(date: Date | string): string {
  const ds = formatDate(date);
  const parsed = new Date(`${ds}T08:00:00+08:00`);
  if (Number.isNaN(parsed.getTime())) {
    return new Date().toUTCString();
  }
  return parsed.toUTCString();
}

export interface RssFeedOptions {
  title: string;
  description: string;
  site: URL | undefined;
  linkPath: string;
  feedPath: string;
  entries: CollectionEntry<'daily'>[];
}

export function buildDailyRssXml(options: RssFeedOptions): string {
  const { title, description, site, linkPath, feedPath, entries } = options;
  const channelLink = toAbsoluteUrl(site, withBase(linkPath));
  const selfLink = toAbsoluteUrl(site, withBase(feedPath));
  const sorted = [...entries].sort((a, b) => {
    const diff = b.data.date.getTime() - a.data.date.getTime();
    return diff !== 0 ? diff : b.id.localeCompare(a.id);
  });

  const lastBuildDate =
    sorted.length > 0 ? formatRfc822Date(sorted[0].data.date) : new Date().toUTCString();

  const itemsXml = sorted
    .map((entry) => {
      const style = getTrackStyle(entry.data.track);
      const dateStr = formatDate(entry.data.date);
      const itemTitle = `${dateStr} · ${entry.data.topic}`;
      const itemUrl = toAbsoluteUrl(site, withBase(`/daily/${entry.id}`));
      const summary = entry.data.summary?.trim() || extractExcerpt(entry.body, 140);
      const typeLabel = getTypeLabel(entry.data.type);
      const weekPart = entry.data.week ? ` · ${entry.data.week}` : '';
      const richDesc = `${summary}（${style.label}${weekPart} · ${typeLabel}｜访问网页版可体验 KaTeX 公式与交互式参数沙盒）`;

      const categories = Array.from(
        new Set([style.shortName, ...(entry.data.tags || [])].filter(Boolean))
      );
      const categoriesXml = categories
        .map((cat) => `      <category>${escapeXml(cat)}</category>`)
        .join('\n');

      return [
        '    <item>',
        `      <title>${escapeXml(itemTitle)}</title>`,
        `      <link>${escapeXml(itemUrl)}</link>`,
        `      <guid isPermaLink="true">${escapeXml(itemUrl)}</guid>`,
        `      <pubDate>${formatRfc822Date(entry.data.date)}</pubDate>`,
        `      <description>${escapeXml(richDesc)}</description>`,
        categoriesXml,
        '    </item>',
      ]
        .filter(Boolean)
        .join('\n');
    })
    .join('\n');

  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">',
    '  <channel>',
    `    <title>${escapeXml(title)}</title>`,
    `    <link>${escapeXml(channelLink)}</link>`,
    `    <description>${escapeXml(description)}</description>`,
    '    <language>zh-CN</language>',
    `    <managingEditor>${escapeXml(SITE_CONFIG.author)}</managingEditor>`,
    `    <lastBuildDate>${lastBuildDate}</lastBuildDate>`,
    `    <atom:link href="${escapeXml(selfLink)}" rel="self" type="application/rss+xml" />`,
    itemsXml,
    '  </channel>',
    '</rss>',
    '',
  ]
    .filter((line) => line !== '')
    .join('\n');
}

import type { APIRoute } from 'astro';
import { getCollection } from 'astro:content';
import {
  extractExcerpt,
  extractFirstHeading,
  formatDate,
  getTrackStyle,
  stripMarkdownForSearch,
  withBase,
} from '../utils/helpers';
import { getAllTopicDocs } from '../utils/topics';

const MAX_CONTENT_CHARS = 1200;

function extractHeadings(body: string | undefined): string {
  if (!body) return '';
  return Array.from(body.matchAll(/^#{1,4}\s+(.+)$/gm))
    .map((m) => m[1].replace(/[*_`]/g, '').trim())
    .join(' · ');
}

function buildCompactContent(body: string | undefined): string {
  const headings = extractHeadings(body);
  const plain = stripMarkdownForSearch(body).slice(0, MAX_CONTENT_CHARS);
  return headings ? `${headings} | ${plain}` : plain;
}

export const GET: APIRoute = async () => {
  const [daily, topicDocs, planDocs] = await Promise.all([
    getCollection('daily'),
    getAllTopicDocs(),
    getCollection('planDocs'),
  ]);

  const items = [
    ...daily.map((d) => {
      const style = getTrackStyle(d.data.track);
      return {
        title: `${formatDate(d.data.date)} · ${d.data.topic}`,
        category: `每日学习 · ${style.shortName}`,
        url: withBase(`/daily/${d.id}`),
        excerpt: d.data.summary || extractExcerpt(d.body, 110),
        tags: d.data.tags || [],
        content: buildCompactContent(d.body),
      };
    }),
    ...topicDocs.map((d) => {
      const style = getTrackStyle(d.trackId);
      return {
        title: d.title,
        category: `专题 · ${style.shortName}`,
        url: d.url,
        excerpt: d.summary,
        tags: d.tags,
        content: buildCompactContent(d.entry.body),
      };
    }),
    ...planDocs.map((d) => {
      const isReview = d.id.toLowerCase().includes('review');
      return {
        title: extractFirstHeading(d.body, d.id),
        category: isReview ? '难点复习池' : '学习计划',
        url: isReview ? withBase('/plan#review') : withBase('/plan'),
        excerpt: extractExcerpt(d.body, 110),
        tags: [],
        content: buildCompactContent(d.body),
      };
    }),
  ];

  return new Response(JSON.stringify(items), {
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
};

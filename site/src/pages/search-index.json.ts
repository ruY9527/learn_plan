import type { APIRoute } from 'astro';
import { getCollection } from 'astro:content';
import { extractExcerpt, extractFirstHeading, formatDate, withBase } from '../utils/helpers';

export const GET: APIRoute = async () => {
  const [daily, hsiDocs, agentDocs, planDocs] = await Promise.all([
    getCollection('daily'),
    getCollection('hsiDocs'),
    getCollection('agentDocs'),
    getCollection('planDocs'),
  ]);

  const items = [
    ...daily.map((d) => ({
      title: `${formatDate(d.data.date)} · ${d.data.topic}`,
      category: `每日学习 · ${d.data.track}`,
      url: withBase(`/daily/${d.id}`),
      excerpt: d.data.summary || extractExcerpt(d.body, 110),
      content: (d.body || '').slice(0, 1500),
    })),
    ...hsiDocs.map((d) => ({
      title: d.data.title || extractFirstHeading(d.body, d.id),
      category: 'HSI-MSI 融合',
      url: d.id.toLowerCase() === 'readme' ? withBase('/hsi-msi') : withBase(`/hsi-msi/${d.id}`),
      excerpt: extractExcerpt(d.body, 110),
      content: (d.body || '').slice(0, 1500),
    })),
    ...agentDocs.map((d) => ({
      title: d.data.title || extractFirstHeading(d.body, d.id),
      category: 'AI Agent',
      url: d.id.toLowerCase() === 'readme' ? withBase('/agent') : withBase(`/agent/${d.id}`),
      excerpt: extractExcerpt(d.body, 110),
      content: (d.body || '').slice(0, 1500),
    })),
    ...planDocs.map((d) => ({
      title: extractFirstHeading(d.body, d.id),
      category: '学习计划',
      url: withBase('/plan'),
      excerpt: extractExcerpt(d.body, 110),
      content: (d.body || '').slice(0, 1500),
    })),
  ];

  return new Response(JSON.stringify(items), {
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
};

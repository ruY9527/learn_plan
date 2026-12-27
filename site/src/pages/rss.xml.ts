import type { APIRoute } from 'astro';
import { getCollection } from 'astro:content';
import { SITE_CONFIG } from '../config/tracks';
import { buildDailyRssXml } from '../utils/rss';

export const GET: APIRoute = async ({ site }) => {
  const daily = await getCollection('daily');
  const xml = buildDailyRssXml({
    title: `${SITE_CONFIG.name} · ${SITE_CONFIG.subtitle}`,
    description: SITE_CONFIG.description,
    site,
    linkPath: '/',
    feedPath: '/rss.xml',
    entries: daily,
  });

  return new Response(xml, {
    headers: {
      'Content-Type': 'application/rss+xml; charset=utf-8',
    },
  });
};

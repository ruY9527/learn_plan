import type { APIRoute } from 'astro';
import { getCollection } from 'astro:content';
import { SITE_CONFIG, TRACKS, getTrack, resolveTrackId } from '../../config/tracks';
import { buildDailyRssXml } from '../../utils/rss';

export async function getStaticPaths() {
  const daily = await getCollection('daily');
  const trackIds = new Set<string>(TRACKS.map((t) => t.id));
  for (const entry of daily) {
    trackIds.add(resolveTrackId(entry.data.track));
  }

  return Array.from(trackIds).map((trackId) => ({
    params: { track: trackId },
  }));
}

export const GET: APIRoute = async ({ params, site }) => {
  const trackId = params.track || 'misc';
  const track = getTrack(trackId);
  const daily = await getCollection('daily');
  const relatedDaily = daily.filter((entry) => {
    const mainId = resolveTrackId(entry.data.track);
    const secIds = (entry.data.secondaryTracks || []).map(resolveTrackId);
    return mainId === track.id || secIds.includes(track.id);
  });

  const xml = buildDailyRssXml({
    title: `${track.name} · ${SITE_CONFIG.name}`,
    description: `${track.description}（${SITE_CONFIG.name} 专题 RSS 订阅源）`,
    site,
    linkPath: `/topics/${track.id}`,
    feedPath: `/rss/${track.id}.xml`,
    entries: relatedDaily,
  });

  return new Response(xml, {
    headers: {
      'Content-Type': 'application/rss+xml; charset=utf-8',
    },
  });
};

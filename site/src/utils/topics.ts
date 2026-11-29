import { getCollection, type CollectionEntry } from 'astro:content';
import { TRACKS, type TrackConfig } from '../config/tracks';
import { extractExcerpt, extractFirstHeading, withBase } from './helpers';

export interface UnifiedTopicDoc {
  trackId: string;
  slug: string; // e.g. 'readme' or 'papers/cnmf'
  isReadme: boolean;
  title: string;
  summary: string;
  category: string;
  tags: string[];
  url: string;
  entry:
    | CollectionEntry<'hsiDocs'>
    | CollectionEntry<'agentDocs'>
    | CollectionEntry<'topicDocs'>;
}

function inferCategory(slug: string, explicit?: string): string {
  if (explicit) return explicit;
  const lower = slug.toLowerCase();
  if (lower.startsWith('papers/')) return '论文精读';
  if (lower.startsWith('experiments/')) return '实验记录';
  if (lower.startsWith('notes/')) return '核心笔记';
  if (lower.startsWith('projects/')) return '项目实战';
  if (lower.startsWith('evals/')) return '评测记录';
  return '专题文档';
}

export async function getAllTopicDocs(): Promise<UnifiedTopicDoc[]> {
  const [hsiDocs, agentDocs, topicDocs] = await Promise.all([
    getCollection('hsiDocs'),
    getCollection('agentDocs'),
    getCollection('topicDocs'),
  ]);

  const docs: UnifiedTopicDoc[] = [];

  for (const d of hsiDocs) {
    const isReadme = d.id.toLowerCase() === 'readme';
    docs.push({
      trackId: 'hsi-msi',
      slug: d.id,
      isReadme,
      title: d.data.title || extractFirstHeading(d.body, d.id),
      summary: d.data.summary || extractExcerpt(d.body, 110),
      category: inferCategory(d.id, d.data.category),
      tags: d.data.tags || [],
      url: isReadme ? withBase('/topics/hsi-msi') : withBase(`/topics/hsi-msi/${d.id}`),
      entry: d,
    });
  }

  for (const d of agentDocs) {
    const isReadme = d.id.toLowerCase() === 'readme';
    docs.push({
      trackId: 'agent',
      slug: d.id,
      isReadme,
      title: d.data.title || extractFirstHeading(d.body, d.id),
      summary: d.data.summary || extractExcerpt(d.body, 110),
      category: inferCategory(d.id, d.data.category),
      tags: d.data.tags || [],
      url: isReadme ? withBase('/topics/agent') : withBase(`/topics/agent/${d.id}`),
      entry: d,
    });
  }

  // Map topics/<subdir>/... to trackId via tracks.json `dir`
  const dirToTrack = new Map<string, TrackConfig>();
  for (const t of TRACKS) {
    if (t.dir && t.dir.startsWith('topics/')) {
      const sub = t.dir.slice('topics/'.length).replace(/\/$/, '').toLowerCase();
      dirToTrack.set(sub, t);
    }
  }

  for (const d of topicDocs) {
    const parts = d.id.split('/');
    const folder = parts[0]?.toLowerCase() || '';
    const subSlug = parts.slice(1).join('/') || 'readme';
    const track = dirToTrack.get(folder);
    const trackId = track ? track.id : folder;
    const isReadme = subSlug.toLowerCase() === 'readme';
    docs.push({
      trackId,
      slug: subSlug,
      isReadme,
      title: d.data.title || extractFirstHeading(d.body, subSlug),
      summary: d.data.summary || extractExcerpt(d.body, 110),
      category: inferCategory(subSlug, d.data.category),
      tags: d.data.tags || [],
      url: isReadme ? withBase(`/topics/${trackId}`) : withBase(`/topics/${trackId}/${subSlug}`),
      entry: d,
    });
  }

  return docs;
}

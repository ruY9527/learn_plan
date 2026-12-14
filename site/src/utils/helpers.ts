import { getTrackStyle, resolveTrackId, type TrackStyle } from '../config/tracks';
import { getReviewCounts } from './review';

export { getTrackStyle, resolveTrackId, type TrackStyle };

export function withBase(path: string): string {
  const base = import.meta.env.BASE_URL.replace(/\/$/, '');
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${base}${normalized}`;
}

export function formatDate(date: Date | string): string {
  if (typeof date === 'string') {
    const m = date.match(/^(\d{4}-\d{2}-\d{2})/);
    if (m) return m[1];
  }
  const d = typeof date === 'string' ? new Date(date) : date;
  const year = d.getUTCFullYear();
  const month = String(d.getUTCMonth() + 1).padStart(2, '0');
  const day = String(d.getUTCDate()).padStart(2, '0');
  return `${year}-${month}-${day}`;
}

export function formatYearMonth(date: Date | string): string {
  const ds = formatDate(date);
  const [y, m] = ds.split('-');
  return `${y} 年 ${Number(m)} 月`;
}

export function extractFirstHeading(body: string | undefined, fallback: string): string {
  if (!body) return fallback;
  const match = body.match(/^#\s+(.+)$/m);
  return match ? match[1].trim() : fallback;
}

export function extractExcerpt(body: string | undefined, maxLen = 110): string {
  if (!body) return '';
  const cleaned = body
    .replace(/^---[\s\S]*?---/, '')
    .replace(/^#+\s+.*$/gm, '')
    .replace(/```[\s\S]*?```/g, '')
    .replace(/\$\$[\s\S]*?\$\$/g, '[公式]')
    .replace(/!\[[^\]]*\]\([^)]+\)/g, '')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/[*_`>#-]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  return cleaned.length > maxLen ? `${cleaned.slice(0, maxLen)}…` : cleaned;
}

export function stripMarkdownForSearch(body: string | undefined): string {
  if (!body) return '';
  return body
    .replace(/^---[\s\S]*?---/, '')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/!\[([^\]]*)\]\([^)]+\)/g, '$1')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/[#*_`>|]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function countEffectiveWords(body: string | undefined): number {
  if (!body) return 0;
  const text = stripMarkdownForSearch(body);
  const cjk = (text.match(/[\u4e00-\u9fff]/g) || []).length;
  const latin = (text.replace(/[\u4e00-\u9fff]/g, ' ').match(/[A-Za-z0-9_]+/g) || []).length;
  return cjk + latin;
}

export function estimateReadingMinutes(body: string | undefined): number {
  const words = countEffectiveWords(body);
  return Math.max(1, Math.round(words / 320));
}

export function hasEmbeddedCards(body: string | undefined, flag?: boolean): boolean {
  if (typeof flag === 'boolean') return flag;
  if (!body) return false;
  const cleaned = body
    .replace(/<!--[\s\S]*?-->/g, '')
    .replace(/```[\s\S]*?```/g, '');
  return /\.\.\/assets\/cards\/[^\s)>]+\.png/i.test(cleaned);
}

const TYPE_LABELS: Record<string, string> = {
  study: '深度学习',
  paper: '论文精读',
  project: '项目实战',
  review: '复盘总结',
  note: '随笔笔记',
};

export function getTypeLabel(type: string | undefined): string {
  if (!type) return '深度学习';
  return TYPE_LABELS[type] ?? type;
}

export function getBeijingToday(now = new Date()): string {
  return new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Asia/Shanghai',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  }).format(now);
}

export function computeStreak(dateStrings: string[], today = getBeijingToday()): number {
  const unique = Array.from(new Set(dateStrings)).filter((d) => d <= today).sort().reverse();
  if (unique.length === 0) return 0;
  const todayMs = new Date(`${today}T00:00:00Z`).getTime();
  const latestMs = new Date(`${unique[0]}T00:00:00Z`).getTime();
  if (todayMs - latestMs > 86400000) return 0;
  let streak = 1;
  for (let i = 1; i < unique.length; i++) {
    const prev = new Date(`${unique[i - 1]}T00:00:00Z`).getTime();
    const curr = new Date(`${unique[i]}T00:00:00Z`).getTime();
    if (prev - curr === 86400000) {
      streak++;
    } else {
      break;
    }
  }
  return streak;
}

export function computeLongestStreak(dateStrings: string[]): number {
  const unique = Array.from(new Set(dateStrings)).sort();
  if (unique.length === 0) return 0;
  let longest = 1;
  let current = 1;
  for (let i = 1; i < unique.length; i++) {
    const prev = new Date(`${unique[i - 1]}T00:00:00Z`).getTime();
    const curr = new Date(`${unique[i]}T00:00:00Z`).getTime();
    if (curr - prev === 86400000) {
      current++;
      if (current > longest) longest = current;
    } else {
      current = 1;
    }
  }
  return longest;
}

export function countPendingReviewItems(
  body: string | undefined,
  today = getBeijingToday(),
  mode: 'pending' | 'due' = 'pending'
): number {
  return getReviewCounts(body, today)[mode];
}

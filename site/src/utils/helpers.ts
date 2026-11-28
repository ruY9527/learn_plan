export function withBase(path: string): string {
  const base = import.meta.env.BASE_URL.replace(/\/$/, '');
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${base}${normalized}`;
}

export function formatDate(date: Date | string): string {
  const d = typeof date === 'string' ? new Date(date) : date;
  const year = d.getFullYear();
  const month = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  return `${year}-${month}-${day}`;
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
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/[*_`>#-]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  return cleaned.length > maxLen ? `${cleaned.slice(0, maxLen)}…` : cleaned;
}

export interface TrackStyle {
  label: string;
  badgeClass: string;
  dotClass: string;
}

export function getTrackStyle(track: string): TrackStyle {
  switch (track) {
    case 'HSI-MSI':
      return {
        label: 'HSI-MSI 融合',
        badgeClass:
          'bg-indigo-50 text-indigo-700 border-indigo-200/80 dark:bg-indigo-500/15 dark:text-indigo-300 dark:border-indigo-400/25',
        dotClass: 'bg-indigo-500 dark:bg-indigo-400',
      };
    case 'Agent':
      return {
        label: 'AI Agent',
        badgeClass:
          'bg-emerald-50 text-emerald-700 border-emerald-200/80 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-400/25',
        dotClass: 'bg-emerald-500 dark:bg-emerald-400',
      };
    default:
      return {
        label: '双线复盘',
        badgeClass:
          'bg-amber-50 text-amber-700 border-amber-200/80 dark:bg-amber-500/15 dark:text-amber-300 dark:border-amber-400/25',
        dotClass: 'bg-amber-500 dark:bg-amber-400',
      };
  }
}

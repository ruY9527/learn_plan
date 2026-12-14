import rawConfig from '../../../plan/tracks.json';

export type TrackStatus = 'active' | 'evergreen' | 'archived';
export type TrackColorKey =
  | 'indigo'
  | 'emerald'
  | 'sky'
  | 'violet'
  | 'amber'
  | 'slate'
  | 'cyan'
  | 'teal'
  | 'orange'
  | 'rose'
  | 'fuchsia';

export interface TrackConfig {
  id: string;
  aliases?: string[];
  name: string;
  shortName: string;
  status: TrackStatus;
  pinned?: boolean;
  description: string;
  dir: string | null;
  theme: {
    color: TrackColorKey;
    gradient: [string, string];
    tint: string;
  };
}

export interface SiteConfig {
  name: string;
  badge?: string;
  subtitle: string;
  description: string;
  author: string;
  repoUrl: string;
  startDate: string;
}

export interface TrackStyle {
  id: string;
  label: string;
  shortName: string;
  badgeClass: string;
  dotClass: string;
  cellClass: string;
  cardTintClass: string;
  barGradientClass: string;
  accentTextClass: string;
}

export const SITE_CONFIG: SiteConfig = rawConfig.site;
export const TRACKS: TrackConfig[] = rawConfig.tracks as TrackConfig[];

const COLOR_STYLES: Record<TrackColorKey, Omit<TrackStyle, 'id' | 'label' | 'shortName'>> = {
  indigo: {
    badgeClass:
      'bg-indigo-50 text-indigo-700 border-indigo-200/80 dark:bg-indigo-500/15 dark:text-indigo-300 dark:border-indigo-400/25',
    dotClass: 'bg-indigo-500 dark:bg-indigo-400',
    cellClass: 'bg-indigo-500 dark:bg-indigo-400 hover:ring-indigo-300',
    cardTintClass:
      'bg-indigo-50/70 dark:bg-indigo-500/10 border-indigo-200/50 dark:border-indigo-400/20',
    barGradientClass: 'from-indigo-500 to-cyan-400',
    accentTextClass: 'text-indigo-700 dark:text-indigo-300',
  },
  emerald: {
    badgeClass:
      'bg-emerald-50 text-emerald-700 border-emerald-200/80 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-400/25',
    dotClass: 'bg-emerald-500 dark:bg-emerald-400',
    cellClass: 'bg-emerald-500 dark:bg-emerald-400 hover:ring-emerald-300',
    cardTintClass:
      'bg-emerald-50/70 dark:bg-emerald-500/10 border-emerald-200/50 dark:border-emerald-400/20',
    barGradientClass: 'from-emerald-500 to-teal-400',
    accentTextClass: 'text-emerald-700 dark:text-emerald-300',
  },
  sky: {
    badgeClass:
      'bg-sky-50 text-sky-700 border-sky-200/80 dark:bg-sky-500/15 dark:text-sky-300 dark:border-sky-400/25',
    dotClass: 'bg-sky-500 dark:bg-sky-400',
    cellClass: 'bg-sky-500 dark:bg-sky-400 hover:ring-sky-300',
    cardTintClass: 'bg-sky-50/70 dark:bg-sky-500/10 border-sky-200/50 dark:border-sky-400/20',
    barGradientClass: 'from-sky-500 to-indigo-400',
    accentTextClass: 'text-sky-700 dark:text-sky-300',
  },
  violet: {
    badgeClass:
      'bg-violet-50 text-violet-700 border-violet-200/80 dark:bg-violet-500/15 dark:text-violet-300 dark:border-violet-400/25',
    dotClass: 'bg-violet-500 dark:bg-violet-400',
    cellClass: 'bg-violet-500 dark:bg-violet-400 hover:ring-violet-300',
    cardTintClass:
      'bg-violet-50/70 dark:bg-violet-500/10 border-violet-200/50 dark:border-violet-400/20',
    barGradientClass: 'from-violet-500 to-pink-400',
    accentTextClass: 'text-violet-700 dark:text-violet-300',
  },
  amber: {
    badgeClass:
      'bg-amber-50 text-amber-700 border-amber-200/80 dark:bg-amber-500/15 dark:text-amber-300 dark:border-amber-400/25',
    dotClass: 'bg-amber-500 dark:bg-amber-400',
    cellClass: 'bg-amber-400 dark:bg-amber-400 hover:ring-amber-300',
    cardTintClass:
      'bg-amber-50/70 dark:bg-amber-500/10 border-amber-200/50 dark:border-amber-400/20',
    barGradientClass: 'from-amber-500 to-indigo-400',
    accentTextClass: 'text-amber-700 dark:text-amber-300',
  },
  cyan: {
    badgeClass:
      'bg-cyan-50 text-cyan-700 border-cyan-200/80 dark:bg-cyan-500/15 dark:text-cyan-300 dark:border-cyan-400/25',
    dotClass: 'bg-cyan-500 dark:bg-cyan-400',
    cellClass: 'bg-cyan-500 dark:bg-cyan-400 hover:ring-cyan-300',
    cardTintClass: 'bg-cyan-50/70 dark:bg-cyan-500/10 border-cyan-200/50 dark:border-cyan-400/20',
    barGradientClass: 'from-cyan-500 to-blue-500',
    accentTextClass: 'text-cyan-700 dark:text-cyan-300',
  },
  teal: {
    badgeClass:
      'bg-teal-50 text-teal-700 border-teal-200/80 dark:bg-teal-500/15 dark:text-teal-300 dark:border-teal-400/25',
    dotClass: 'bg-teal-500 dark:bg-teal-400',
    cellClass: 'bg-teal-500 dark:bg-teal-400 hover:ring-teal-300',
    cardTintClass: 'bg-teal-50/70 dark:bg-teal-500/10 border-teal-200/50 dark:border-teal-400/20',
    barGradientClass: 'from-teal-500 to-emerald-400',
    accentTextClass: 'text-teal-700 dark:text-teal-300',
  },
  orange: {
    badgeClass:
      'bg-orange-50 text-orange-700 border-orange-200/80 dark:bg-orange-500/15 dark:text-orange-300 dark:border-orange-400/25',
    dotClass: 'bg-orange-500 dark:bg-orange-400',
    cellClass: 'bg-orange-500 dark:bg-orange-400 hover:ring-orange-300',
    cardTintClass:
      'bg-orange-50/70 dark:bg-orange-500/10 border-orange-200/50 dark:border-orange-400/20',
    barGradientClass: 'from-orange-500 to-amber-400',
    accentTextClass: 'text-orange-700 dark:text-orange-300',
  },
  rose: {
    badgeClass:
      'bg-rose-50 text-rose-700 border-rose-200/80 dark:bg-rose-500/15 dark:text-rose-300 dark:border-rose-400/25',
    dotClass: 'bg-rose-500 dark:bg-rose-400',
    cellClass: 'bg-rose-500 dark:bg-rose-400 hover:ring-rose-300',
    cardTintClass: 'bg-rose-50/70 dark:bg-rose-500/10 border-rose-200/50 dark:border-rose-400/20',
    barGradientClass: 'from-rose-500 to-pink-400',
    accentTextClass: 'text-rose-700 dark:text-rose-300',
  },
  fuchsia: {
    badgeClass:
      'bg-fuchsia-50 text-fuchsia-700 border-fuchsia-200/80 dark:bg-fuchsia-500/15 dark:text-fuchsia-300 dark:border-fuchsia-400/25',
    dotClass: 'bg-fuchsia-500 dark:bg-fuchsia-400',
    cellClass: 'bg-fuchsia-500 dark:bg-fuchsia-400 hover:ring-fuchsia-300',
    cardTintClass:
      'bg-fuchsia-50/70 dark:bg-fuchsia-500/10 border-fuchsia-200/50 dark:border-fuchsia-400/20',
    barGradientClass: 'from-fuchsia-500 to-purple-400',
    accentTextClass: 'text-fuchsia-700 dark:text-fuchsia-300',
  },
  slate: {
    badgeClass:
      'bg-slate-100 text-slate-700 border-slate-200/80 dark:bg-slate-500/15 dark:text-slate-300 dark:border-slate-400/25',
    dotClass: 'bg-slate-500 dark:bg-slate-400',
    cellClass: 'bg-slate-500 dark:bg-slate-400 hover:ring-slate-300',
    cardTintClass:
      'bg-slate-100/70 dark:bg-slate-500/10 border-slate-200/60 dark:border-slate-400/20',
    barGradientClass: 'from-slate-600 to-slate-400',
    accentTextClass: 'text-slate-700 dark:text-slate-300',
  },
};

export function resolveTrackId(raw: string | undefined): string {
  if (!raw) return 'misc';
  const normalized = raw.trim().toLowerCase();
  for (const t of TRACKS) {
    if (t.id.toLowerCase() === normalized) return t.id;
    if (t.aliases?.some((a) => a.toLowerCase() === normalized)) return t.id;
    if (t.name.toLowerCase() === normalized || t.shortName.toLowerCase() === normalized) {
      return t.id;
    }
  }
  return normalized;
}

export function getTrack(raw: string | undefined): TrackConfig {
  const id = resolveTrackId(raw);
  const found = TRACKS.find((t) => t.id === id);
  if (found) return found;
  return {
    id,
    name: raw?.trim() || '其他主题',
    shortName: raw?.trim() || '其他',
    status: 'evergreen',
    pinned: false,
    description: '自定义专题学习记录。',
    dir: null,
    theme: {
      color: 'slate',
      gradient: ['#334155', '#64748B'],
      tint: '#F8FAFC',
    },
  };
}

export function getTrackStyle(raw: string | undefined): TrackStyle {
  const track = getTrack(raw);
  const palette = COLOR_STYLES[track.theme.color] ?? COLOR_STYLES.slate;
  return {
    id: track.id,
    label: track.name,
    shortName: track.shortName,
    ...palette,
  };
}

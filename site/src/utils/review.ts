export interface ReviewCounts { pending: number; due: number; scheduled: number; undated: number; }
export function getReviewCounts(body: string | undefined, today: string): ReviewCounts {
  const counts = { pending: 0, due: 0, scheduled: 0, undated: 0 };
  let columns: string[] = [];
  for (const line of (body || '').split('\n')) {
    if (!line.trim().startsWith('|')) { columns = []; continue; }
    const cells = line.trim().replace(/^\||\|$/g, '').split(/(?<!\\)\|/).map((cell) => cell.trim().replace(/[*`]/g, ''));
    if (cells.includes('状态')) { columns = cells; continue; }
    if (!columns.length || cells.every((cell) => /^:?-{3,}:?$/.test(cell))) continue;
    if (cells[columns.indexOf('状态')] !== '待复习') continue;
    counts.pending++;
    const next = cells[columns.indexOf('下次复习')] || '';
    const valid = /^\d{4}-\d{2}-\d{2}$/.test(next) && !Number.isNaN(Date.parse(next)) && new Date(next).toISOString().slice(0, 10) === next;
    if (!valid) { counts.undated++; counts.due++; }
    else if (next <= today) counts.due++;
    else counts.scheduled++;
  }
  return counts;
}

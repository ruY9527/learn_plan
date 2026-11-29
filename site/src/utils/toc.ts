export interface TocHeading {
  depth: number;
  slug: string;
  text: string;
}

export interface TocBadges {
  math: boolean;
  code: boolean;
  table: boolean;
  image: boolean;
}

export interface TocNode extends TocHeading {
  children: TocNode[];
  descendantCount: number;
  badges: TocBadges;
}

const emptyBadges = (): TocBadges => ({ math: false, code: false, table: false, image: false });

/** Keep readable math while removing its unescaped dollar delimiters. */
export function cleanTocText(text: string): string {
  return text.replace(/(?<!\\)\$+/g, '').replace(/\\\$/g, '$').trim();
}

interface Section {
  depth: number;
  text: string;
  badges: TocBadges;
}

/** Each section ends at the next heading, including H1/H6: badges never bubble up. */
function parseSections(rawBody: string): Section[] {
  const sections: Section[] = [];
  const lines = rawBody.replace(/\r\n?/g, '\n').split('\n');
  let section: Section | undefined;
  let fence: { marker: string; length: number } | undefined;
  let mathBlock = false;
  let comment = false;
  let body: string[] = [];
  let frontmatter = lines[0]?.trim() === '---';

  const flush = () => {
    if (!section) { body = []; return; }
    // Fenced and inline code cannot contribute formula, image, or table badges.
    const text = body.join('\n').replace(/(`+)[\s\S]*?\1/g, '');
    section.badges.math = /(?<!\\)\$\$[\s\S]+?(?<!\\)\$\$|(?<![\\$])\$(?!\s|\$)[^\n$]*?\S(?<!\\)\$(?!\$)/.test(text)
      || /(?<![\\$])\$[^\s$](?<!\\)\$(?!\$)/.test(text);
    section.badges.table = /^ {0,3}(?=[^\n]*\|)\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*$/m.test(text);
    section.badges.image = /(?<!\\)!\[/.test(text);
    body = [];
  };

  for (let index = 0; index < lines.length; index++) {
    let line = lines[index];
    if (frontmatter) {
      if (index > 0 && /^(---|\.\.\.)\s*$/.test(line)) frontmatter = false;
      continue;
    }
    if (fence) {
      const closing = line.match(/^ {0,3}(`+|~+)\s*$/);
      if (closing && closing[1][0] === fence.marker && closing[1].length >= fence.length) fence = undefined;
      continue;
    }
    // Templates often contain commented-out image examples and even headings.
    let visible = '';
    let rest = line;
    while (rest) {
      if (comment) {
        const end = rest.indexOf('-->');
        if (end < 0) break;
        rest = rest.slice(end + 3);
        comment = false;
      } else {
        const start = rest.indexOf('<!--');
        // A literal comment opener inside an inline code span is ordinary text.
        const codeStart = rest.search(/(?<!\\)`/);
        if (codeStart >= 0 && (start < 0 || codeStart < start)) {
          const marker = rest.slice(codeStart).match(/^`+/)![0];
          const tail = rest.slice(codeStart + marker.length);
          const closing = Array.from(tail.matchAll(/`+/g)).find((match) => match[0].length === marker.length);
          if (closing) {
            const end = codeStart + marker.length * 2 + closing.index!;
            visible += rest.slice(0, end);
            rest = rest.slice(end);
            continue;
          }
        }
        if (start < 0) { visible += rest; break; }
        visible += rest.slice(0, start);
        rest = rest.slice(start + 4);
        comment = true;
      }
    }
    line = visible;
    // An isolated '=' inside display math is not a Setext heading underline.
    if (mathBlock) {
      body.push(line);
      if (/(?<!\\)\$\$/.test(line)) mathBlock = false;
      continue;
    }
    const mathOpening = line.match(/^ {0,3}\$\$(.*)$/);
    if (mathOpening) {
      body.push(line);
      mathBlock = !/(?<!\\)\$\$/.test(mathOpening[1]);
      continue;
    }
    const opening = line.match(/^ {0,3}(`{3,}|~{3,})(.*)$/);
    if (opening && !(opening[1][0] === '`' && opening[2].includes('`'))) {
      fence = { marker: opening[1][0], length: opening[1].length };
      if (section) section.badges.code = true;
      body.push('');
      continue;
    }
    const atx = line.match(/^ {0,3}(#{1,6})(?:[\t ]+(.+?)|[\t ]*)$/);
    // Also accept Setext H1/H2 headings without treating a lone thematic rule as one.
    const setext = !atx && line.trim() ? /^ {0,3}(=+|-+)\s*$/.exec(lines[index + 1] ?? '') : null;
    if (atx || setext) {
      flush();
      section = {
        depth: atx ? atx[1].length : (setext![1][0] === '=' ? 1 : 2),
        text: atx ? (atx[2] ?? '').replace(/[\t ]+#+[\t ]*$/, '') : line.trim(),
        badges: emptyBadges(),
      };
      sections.push(section);
      if (setext) index++;
    } else {
      body.push(line);
    }
  }
  flush();
  return sections;
}

const matchText = (text: string) => cleanTocText(text)
  .replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
  .replace(/<[^>]*>/g, '')
  .replace(/[*_`\\]/g, '')
  .replace(/\s+/g, '');

export function buildTocTree(headings: TocHeading[], rawBody?: string): TocNode[] {
  const roots: TocNode[] = [];
  const stack: TocNode[] = [];
  const sections = rawBody === undefined ? [] : parseSections(rawBody);
  let cursor = 0;

  for (const heading of headings) {
    // Match in document order (including repeated titles); slugs always come from Astro.
    let sectionIndex = sections.findIndex((section, index) => index >= cursor
      && section.depth === heading.depth && matchText(section.text) === matchText(heading.text));
    // Math/HTML plugins may rewrite heading text. A same-depth next section is still aligned.
    if (sectionIndex < 0 && sections[cursor]?.depth === heading.depth) sectionIndex = cursor;
    const badges = sectionIndex < 0 ? emptyBadges() : { ...sections[sectionIndex].badges };
    if (sectionIndex >= 0) cursor = sectionIndex + 1;

    while (stack.length && stack[stack.length - 1].depth >= heading.depth) stack.pop();
    if (heading.depth < 2 || heading.depth > 5) continue;
    const node: TocNode = { ...heading, text: cleanTocText(heading.text), children: [], descendantCount: 0, badges };
    if (stack.length) stack[stack.length - 1].children.push(node);
    else roots.push(node);
    for (const ancestor of stack) ancestor.descendantCount++;
    stack.push(node);
  }
  return roots;
}

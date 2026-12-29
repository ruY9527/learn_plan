#!/usr/bin/env python3
"""BaoyLab E-Book Builder (CLI)

Build publication-grade e-books from a `book-recipe.json` exported by `/books/`
or stored under `plan/books/*.json`.

Supported formats:
  - md   : Clean merged Markdown with optional TOC
  - html : Standalone responsive HTML e-book (optional base64 image inlining)
  - epub : Standards-compliant EPUB 3 archive (pure stdlib, no extra deps!)
  - pdf  : High-fidelity PDF via Playwright/Chromium (optional dependency)
  - all  : md + html + epub (+ pdf if Playwright is installed)

Usage:
  python scripts/build_ebook.py --recipe plan/books/hsi-msi-phase1.json --format all
  python scripts/build_ebook.py --recipe my.recipe.json --format epub --out output/ebooks
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import html
import json
import mimetypes
import pathlib
import re
import sys
import uuid
import zipfile
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

ROLE_LABELS = {
    "preamble": "导言",
    "morning": "晨间复习",
    "core": "核心内容",
    "feynman": "费曼复盘",
    "cards": "知识卡片",
    "summary": "总结思考",
    "other": "其他小节",
}


def strip_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    match = re.match(r"^---\r?\n([\s\S]*?)\r?\n---\r?\n?", text)
    if not match:
        return {}, text
    fm_raw = match.group(1)
    body = text[match.end() :]
    meta: dict[str, Any] = {}
    for line in fm_raw.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if v.startswith("[") and v.endswith("]"):
            meta[k] = [x.strip().strip('"').strip("'") for x in v[1:-1].split(",") if x.strip()]
        elif v.lower() in ("true", "false"):
            meta[k] = v.lower() == "true"
        else:
            meta[k] = v
    return meta, body


def slugify(text: str) -> str:
    cleaned = re.sub(r"[*_`~]", "", text).strip().lower()
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\s-]+", "", cleaned)
    cleaned = re.sub(r"\s+", "-", cleaned)
    cleaned = re.sub(r"-+", "-", cleaned).strip("-")
    return cleaned or "section"


def detect_role(heading: str, depth: int) -> str:
    if depth == 0:
        return "preamble"
    clean = re.sub(r"[*_`]", "", heading).strip()
    if re.search(r"^(?:1\s*[.、:：]\s*)?.*(晨间复习|复习回顾|昨日回顾)", clean):
        return "morning"
    if re.search(r"^(?:2\s*[.、:：]\s*)?.*(核心学习|今日核心|主要内容|正文|核心内容)", clean):
        return "core"
    if re.search(r"^(?:3\s*[.、:：]\s*)?.*费曼", clean):
        return "feynman"
    if re.search(r"^(?:[34]\s*[.、:：]\s*)?.*知识卡片", clean):
        return "cards"
    if re.search(r"^(?:[45]\s*[.、:：]\s*)?.*(总结与思考|今日总结|思考与反思|总结复盘|小结)", clean):
        return "summary"
    return "other"


def parse_sections(raw_body: str) -> list[dict[str, Any]]:
    lines = raw_body.splitlines()
    buckets: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    fence = ""
    skipped_h1 = False

    for line in lines:
        fm = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if fm:
            if not fence:
                fence = fm.group(1)
            elif re.match(rf"^ {{0,3}}{re.escape(fence[0])}{{{len(fence)},}}\s*$", line):
                fence = ""

        if not fence:
            if (
                not skipped_h1
                and re.match(r"^#\s+", line)
                and not buckets
                and (current is None or all(not l.strip() for l in current["lines"]))
            ):
                skipped_h1 = True
                continue
            hm = re.match(r"^(#{2,3})\s+(.+)$", line)
            if hm:
                if current and (current["depth"] > 0 or "".join(current["lines"]).strip()):
                    buckets.append(current)
                current = {"depth": len(hm.group(1)), "heading": hm.group(2).strip(), "lines": [line]}
                continue

        if current is None:
            current = {"depth": 0, "heading": "导言", "lines": []}
        current["lines"].append(line)

    if current and (current["depth"] > 0 or "".join(current["lines"]).strip()):
        buckets.append(current)

    used: dict[str, int] = {}
    cur_h2_role = "other"
    sections: list[dict[str, Any]] = []
    for idx, b in enumerate(buckets):
        base = "preamble" if b["depth"] == 0 else slugify(b["heading"])
        cnt = used.get(base, 0)
        used[base] = cnt + 1
        slug = base if cnt == 0 else f"{base}-{cnt + 1}"
        sec_id = f"s{idx}-{slug[:40]}"
        if b["depth"] == 0:
            role = "preamble"
        elif b["depth"] == 2:
            role = detect_role(b["heading"], 2)
            cur_h2_role = role
        else:
            own = detect_role(b["heading"], 3)
            role = own if own != "other" else cur_h2_role
        sections.append(
            {
                "id": sec_id,
                "slug": slug,
                "depth": b["depth"],
                "heading": b["heading"],
                "role": role,
                "markdown": "\n".join(b["lines"]).strip(),
            }
        )
    return sections


def filter_markdown_elements(md: str, elements: dict[str, bool]) -> str:
    out = md
    if not elements.get("codeBlocks", True):
        out = re.sub(r"```[\s\S]*?```", "\n_[已省略代码块]_\n", out)
    if not elements.get("formulas", True):
        out = re.sub(r"\$\$[\s\S]*?\$\$", "\n_[已省略公式块]_\n", out)
    if not elements.get("cards", True):
        out = re.sub(r"!\[[^\]]*\]\([^)]*assets/cards/[^)]+\)", "", out, flags=re.IGNORECASE)
    if not elements.get("images", True):
        out = re.sub(r"!\[[^\]]*\]\((?!.*assets/cards/)[^)]+\)", "", out, flags=re.IGNORECASE)
    if not elements.get("tables", True):
        out = re.sub(r"^\|.+\|\s*\r?\n\|[\s:|-]+\|(?:\r?\n\|.+\|)*", "\n_[已省略表格]_\n", out, flags=re.MULTILINE)
    if not elements.get("blockquotes", True):
        out = re.sub(r"^>\s?.*(?:\r?\n|$)", "", out, flags=re.MULTILINE)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def resolve_article_path(key: str) -> pathlib.Path | None:
    if key.startswith("daily/"):
        p = REPO_ROOT / "daily" / f"{key[len('daily/'):]}.md"
    elif key.startswith("hsiDocs/"):
        p = REPO_ROOT / "hsi_msi_fusion" / f"{key[len('hsiDocs/'):]}.md"
    elif key.startswith("agentDocs/"):
        p = REPO_ROOT / "ai_agent" / f"{key[len('agentDocs/'):]}.md"
    elif key.startswith("topicDocs/"):
        p = REPO_ROOT / "topics" / f"{key[len('topicDocs/'):]}.md"
    else:
        return None
    return p if p.is_file() else None


def discover_matching_keys(flt: dict[str, Any]) -> list[str]:
    collections = set(flt.get("collections") or ["daily"])
    tracks = set(flt.get("tracks") or [])
    statuses = set(flt.get("statuses") or [])
    only_cards = bool(flt.get("onlyWithCards"))
    date_from = flt.get("dateFrom") or ""
    date_to = flt.get("dateTo") or ""
    results: list[str] = []

    if "daily" in collections:
        for p in sorted((REPO_ROOT / "daily").glob("*.md")):
            if p.name.endswith("_template.md"):
                continue
            raw = p.read_text(encoding="utf-8")
            fm, body = strip_frontmatter(raw)
            track = str(fm.get("track") or "misc")
            status = str(fm.get("status") or "draft")
            date_val = str(fm.get("date") or "")[:10]
            has_cards = bool(fm.get("hasCards")) or bool(re.search(r"\.\./assets/cards/[^\s)>]+\.png", body))
            if tracks and track not in tracks:
                continue
            if statuses and status not in statuses:
                continue
            if only_cards and not has_cards:
                continue
            if date_from and date_val < date_from:
                continue
            if date_to and date_val > date_to:
                continue
            results.append(f"daily/{p.stem}")
    return results


def simple_md_to_html(md: str, source_dir: pathlib.Path, asset_collector: dict[str, pathlib.Path] | None = None, inline_images: bool = False) -> str:
    """Lightweight, dependency-free Markdown -> clean XHTML converter."""
    lines = md.splitlines()
    out: list[str] = []
    in_code = False
    code_lang = ""
    code_buf: list[str] = []
    in_ul = False

    def close_ul() -> None:
        nonlocal in_ul
        if in_ul:
            out.append("</ul>")
            in_ul = False

    def inline_format(text: str) -> str:
        # Handle images first
        def repl_img(m: re.Match[str]) -> str:
            alt = html.escape(m.group(1))
            src = m.group(2).strip()
            if src.startswith(("http://", "https://", "data:")):
                return f'<img src="{html.escape(src)}" alt="{alt}" />'
            target = (source_dir / src).resolve()
            if target.is_file():
                if asset_collector is not None:
                    arc_name = f"images/{target.name}"
                    asset_collector[arc_name] = target
                    return f'<img src="{arc_name}" alt="{alt}" />'
                if inline_images:
                    mime = mimetypes.guess_type(target.name)[0] or "image/png"
                    b64 = base64.b64encode(target.read_bytes()).decode("ascii")
                    return f'<img src="data:{mime};base64,{b64}" alt="{alt}" />'
                return f'<img src="{target.as_uri()}" alt="{alt}" />'
            return f'<img src="{html.escape(src)}" alt="{alt}" />'

        esc = html.escape(text)
        esc = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", repl_img, esc)
        esc = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', esc)
        esc = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
        esc = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", esc)
        esc = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", esc)
        return esc

    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            if in_code:
                out.append(f'<pre class="code lang-{html.escape(code_lang)}"><code>{html.escape(chr(10).join(code_buf))}</code></pre>')
                code_buf = []
                in_code = False
            else:
                close_ul()
                code_lang = line[3:].strip()
                in_code = True
            i += 1
            continue

        if in_code:
            code_buf.append(line)
            i += 1
            continue

        stripped = line.strip()
        if not stripped:
            close_ul()
            i += 1
            continue

        hm = re.match(r"^(#{1,4})\s+(.+)$", line)
        if hm:
            close_ul()
            lvl = min(4, len(hm.group(1)))
            out.append(f"<h{lvl}>{inline_format(hm.group(2).strip())}</h{lvl}>")
            i += 1
            continue

        if stripped.startswith(">"):
            close_ul()
            out.append(f"<blockquote><p>{inline_format(stripped[1:].strip())}</p></blockquote>")
            i += 1
            continue

        if re.match(r"^[-*]\s+", stripped):
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{inline_format(re.sub(r'^[-*]\\s+', '', stripped))}</li>")
            i += 1
            continue

        if stripped == "---":
            close_ul()
            out.append("<hr />")
            i += 1
            continue

        close_ul()
        out.append(f"<p>{inline_format(stripped)}</p>")
        i += 1

    close_ul()
    return "\n".join(out)


def resolve_book_items(recipe: dict[str, Any]) -> list[dict[str, Any]]:
    raw_items = list(recipe.get("items") or [])
    if recipe.get("mode") == "dynamic":
        existing = {it["key"] for it in raw_items if it.get("kind") == "article"}
        for key in discover_matching_keys(recipe.get("filter") or {}):
            if key not in existing:
                raw_items.append({"kind": "article", "key": key})
                existing.add(key)

    enabled_roles = set(recipe.get("enabledRoles") or list(ROLE_LABELS.keys()))
    elements = recipe.get("elements") or {}
    resolved: list[dict[str, Any]] = []

    for item in raw_items:
        if item.get("kind") == "part":
            resolved.append({"kind": "part", "title": item.get("title", "分卷"), "subtitle": item.get("subtitle", "")})
            continue
        key = item.get("key", "")
        path = resolve_article_path(key)
        if not path:
            continue
        fm, body = strip_frontmatter(path.read_text(encoding="utf-8"))
        sections = parse_sections(body)
        if isinstance(item.get("includedSectionIds"), list):
            inc = set(item["includedSectionIds"])
            active = [s for s in sections if s["id"] in inc]
        else:
            exc = set(item.get("excludedSectionIds") or [])
            active = [s for s in sections if s["role"] in enabled_roles and s["id"] not in exc]
        md_parts = [filter_markdown_elements(s["markdown"], {**elements, **(item.get("elementsOverride") or {})}) for s in active]
        resolved.append(
            {
                "kind": "article",
                "key": key,
                "path": path,
                "title": str(fm.get("topic") or fm.get("title") or path.stem),
                "date": str(fm.get("date") or "")[:10],
                "track": str(fm.get("track") or ""),
                "introNote": item.get("introNote") or "",
                "markdown": "\n\n".join(p for p in md_parts if p),
            }
        )
    return resolved


def build_css(recipe: dict[str, Any]) -> str:
    style = recipe.get("style") or {}
    g0, g1 = (style.get("coverGradient") or ["#4f46e5", "#06b6d4"])[:2]
    font_size = int(style.get("fontSize") or 15)
    line_height = float(style.get("lineHeight") or 1.75)
    return f"""
body {{ font-family: "PingFang SC", "Microsoft YaHei", system-ui, sans-serif; font-size: {font_size}px; line-height: {line_height}; color: #1e293b; margin: 0; padding: 0; }}
.shell {{ max-width: 820px; margin: 0 auto; background: #fff; }}
.cover {{ min-height: 520px; padding: 56px 48px; color: #fff; background: linear-gradient(135deg, {g0}, {g1}); display: flex; flex-direction: column; justify-content: space-between; page-break-after: always; }}
.cover h1 {{ font-size: 34px; margin: 16px 0 8px; }}
.page, .chapter {{ padding: 36px 44px; page-break-after: always; }}
.chapter:last-child {{ page-break-after: auto; }}
.part {{ padding: 80px 48px; border-left: 6px solid {g0}; background: #f8fafc; page-break-before: always; page-break-after: always; }}
h2 {{ border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }}
pre.code {{ background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; overflow-x: auto; font-size: 0.85em; }}
blockquote {{ border-left: 3px solid {g0}; margin: 12px 0; padding: 6px 12px; background: #f8fafc; color: #475569; }}
img {{ max-width: 100%; height: auto; border-radius: 8px; }}
"""


def write_markdown(recipe: dict[str, Any], items: list[dict[str, Any]], out_path: pathlib.Path) -> None:
    lines = [f"# {recipe.get('title', 'BaoyLab E-Book')}", "", f"> {recipe.get('subtitle', '')}", ""]
    if (recipe.get("appendix") or {}).get("toc", True):
        lines.extend(["## 目录", ""])
        c = 0
        for it in items:
            if it["kind"] == "part":
                lines.append(f"- **{it['title']}**")
            else:
                c += 1
                lines.append(f"  - {c}. {it['title']} ({it['date']})" if it["date"] else f"  - {c}. {it['title']}")
        lines.extend(["", "---", ""])
    c = 0
    for it in items:
        if it["kind"] == "part":
            lines.extend([f"# {it['title']}", ""])
        else:
            c += 1
            lines.extend([f"# {c}. {it['title']}", ""])
            if it.get("introNote"):
                lines.extend([f"> 编者按：{it['introNote']}", ""])
            lines.extend([it["markdown"], "", "---", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def build_html_document(recipe: dict[str, Any], items: list[dict[str, Any]], inline_images: bool = False) -> str:
    title = html.escape(recipe.get("title", "BaoyLab E-Book"))
    subtitle = html.escape(recipe.get("subtitle", ""))
    author = html.escape(recipe.get("author", "BaoyLab"))
    css = build_css(recipe)
    body_parts = [
        f'<section class="cover"><div><small>{author}</small><h1>{title}</h1><p>{subtitle}</p></div>'
        f'<div>生成日期：{dt.date.today().isoformat()}</div></section>'
    ]
    toc_items: list[str] = []
    chapter_parts: list[str] = []
    c = 0
    for idx, it in enumerate(items):
        if it["kind"] == "part":
            toc_items.append(f"<li><strong>{html.escape(it['title'])}</strong></li>")
            chapter_parts.append(f'<section class="part" id="p{idx}"><h2>{html.escape(it["title"])}</h2><p>{html.escape(it.get("subtitle", ""))}</p></section>')
        else:
            c += 1
            toc_items.append(f'<li><a href="#c{c}">{c}. {html.escape(it["title"])}</a></li>')
            inner = simple_md_to_html(it["markdown"], it["path"].parent, inline_images=inline_images)
            note = f'<blockquote>编者按：{html.escape(it["introNote"])}</blockquote>' if it.get("introNote") else ""
            chapter_parts.append(
                f'<article class="chapter" id="c{c}"><header><small>第 {c} 章 · {html.escape(it["date"])}</small><h2>{html.escape(it["title"])}</h2></header>{note}{inner}</article>'
            )
    if (recipe.get("appendix") or {}).get("toc", True):
        body_parts.append(f'<section class="page"><h2>目录</h2><ul>{"".join(toc_items)}</ul></section>')
    body_parts.extend(chapter_parts)
    return f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8" /><meta name="viewport" content="width=device-width,initial-scale=1" /><title>{title}</title><style>{css}</style></head>
<body><div class="shell">{''.join(body_parts)}</div></body>
</html>"""


def write_epub(recipe: dict[str, Any], items: list[dict[str, Any]], out_path: pathlib.Path) -> None:
    """Create a valid EPUB 3 file using only Python's standard library."""
    book_id = f"urn:uuid:{uuid.uuid4()}"
    title = html.escape(recipe.get("title", "BaoyLab E-Book"))
    author = html.escape(recipe.get("author", "BaoyLab"))
    modified = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    css = build_css(recipe)

    assets: dict[str, pathlib.Path] = {}
    chapters: list[tuple[str, str, str]] = []  # (filename, title, xhtml)
    c = 0
    for it in items:
        if it["kind"] == "part":
            c += 1
            fname = f"chap_{c:03d}.xhtml"
            body = f'<section class="part"><h2>{html.escape(it["title"])}</h2><p>{html.escape(it.get("subtitle", ""))}</p></section>'
            chapters.append((fname, it["title"], body))
        else:
            c += 1
            fname = f"chap_{c:03d}.xhtml"
            inner = simple_md_to_html(it["markdown"], it["path"].parent, asset_collector=assets)
            note = f'<blockquote><p>编者按：{html.escape(it["introNote"])}</p></blockquote>' if it.get("introNote") else ""
            body = f'<article><h1>{html.escape(it["title"])}</h1>{note}{inner}</article>'
            chapters.append((fname, it["title"], body))

    manifest_items = [
        '<item id="style" href="styles.css" media-type="text/css"/>',
        '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
    ]
    spine_items = []
    nav_links = []
    for idx, (fname, chap_title, _) in enumerate(chapters, 1):
        manifest_items.append(f'<item id="c{idx}" href="{fname}" media-type="application/xhtml+xml"/>')
        spine_items.append(f'<itemref idref="c{idx}"/>')
        nav_links.append(f'<li><a href="{fname}">{html.escape(chap_title)}</a></li>')

    for idx, arc in enumerate(sorted(assets.keys()), 1):
        mime = mimetypes.guess_type(arc)[0] or "image/png"
        manifest_items.append(f'<item id="img{idx}" href="{arc}" media-type="{mime}"/>')

    container_xml = """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
</container>"""

    opf_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="bookid">{book_id}</dc:identifier>
    <dc:title>{title}</dc:title>
    <dc:creator>{author}</dc:creator>
    <dc:language>zh-CN</dc:language>
    <meta property="dcterms:modified">{modified}</meta>
  </metadata>
  <manifest>{''.join(manifest_items)}</manifest>
  <spine>{''.join(spine_items)}</spine>
</package>"""

    nav_xhtml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="zh-CN">
<head><meta charset="utf-8"/><title>目录</title><link rel="stylesheet" href="styles.css"/></head>
<body><nav epub:type="toc" id="toc"><h1>目录</h1><ol>{''.join(nav_links)}</ol></nav></body>
</html>"""

    with zipfile.ZipFile(out_path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", opf_xml)
        zf.writestr("OEBPS/styles.css", css)
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml)
        for fname, chap_title, body in chapters:
            xhtml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" lang="zh-CN">
<head><meta charset="utf-8"/><title>{html.escape(chap_title)}</title><link rel="stylesheet" href="styles.css"/></head>
<body>{body}</body>
</html>"""
            zf.writestr(f"OEBPS/{fname}", xhtml)
        for arc, src_path in assets.items():
            zf.write(src_path, f"OEBPS/{arc}")


def write_pdf(html_content: str, out_path: pathlib.Path, page_size: str = "A4") -> bool:
    try:
        from playwright.sync_api import sync_playwright  # type: ignore
    except ImportError:
        print("WARN: Playwright not installed; skipping PDF export. Install with `pip install playwright && playwright install chromium`.", file=sys.stderr)
        return False
    fmt = "A5" if page_size.lower() == "a5" else "A4"
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content(html_content, wait_until="networkidle")
        page.pdf(path=str(out_path), format=fmt, print_background=True, margin={"top": "16mm", "right": "14mm", "bottom": "18mm", "left": "14mm"})
        browser.close()
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Build e-books from BaoyLab book-recipe.json")
    parser.add_argument("--recipe", required=True, help="Path to recipe JSON file")
    parser.add_argument("--format", default="all", choices=["md", "html", "epub", "pdf", "all"], help="Output format")
    parser.add_argument("--out", default=str(REPO_ROOT / "output" / "ebooks"), help="Output directory")
    parser.add_argument("--inline-images", action="store_true", help="Base64-inline local images into HTML export")
    args = parser.parse_args()

    recipe_path = pathlib.Path(args.recipe)
    if not recipe_path.is_file():
        print(f"ERROR: Recipe file not found: {recipe_path}", file=sys.stderr)
        return 1

    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    items = resolve_book_items(recipe)
    if not items:
        print("ERROR: No matching articles resolved from recipe.", file=sys.stderr)
        return 1

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = slugify(recipe.get("title") or recipe.get("id") or "baoylab-ebook")

    formats = ["md", "html", "epub", "pdf"] if args.format == "all" else [args.format]
    html_doc = ""
    if "md" in formats:
        p = out_dir / f"{stem}.md"
        write_markdown(recipe, items, p)
        print(f"OK: {p}")
    if "html" in formats or "pdf" in formats:
        html_doc = build_html_document(recipe, items, inline_images=args.inline_images)
    if "html" in formats:
        p = out_dir / f"{stem}.html"
        p.write_text(html_doc, encoding="utf-8")
        print(f"OK: {p}")
    if "epub" in formats:
        p = out_dir / f"{stem}.epub"
        write_epub(recipe, items, p)
        print(f"OK: {p}")
    if "pdf" in formats:
        p = out_dir / f"{stem}.pdf"
        if write_pdf(html_doc, p, str((recipe.get("style") or {}).get("pageSize") or "A4")):
            print(f"OK: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

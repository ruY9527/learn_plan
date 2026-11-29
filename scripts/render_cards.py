"""Render reusable 1080×1440 knowledge cards from a JSON specification.

Spec: {"date":"YYYY-MM-DD", "track":"dl-math", "cards":[
  {"kind":"concept", "title":"A title", "body":[
    {"type":"text", "text":"Your explanation"},
    {"type":"math", "tex":"E=mc^2"},
    {"type":"code", "language":"python", "text":"print(1)"}
  ]}
]}
Supported blocks: text, callout, math, code, table (headers/rows), svg (html).
An optional body_html string supports custom locally authored layouts.
Default body length: 70–130 Chinese characters + English words, excluding
titles, formulas, and code. Override via validation.min_words/max_words.
Use --test for smoke tests: ALL outputs then stay under output/cards-work/.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import html
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = ROOT / 'output/cards-work'


def theme_for(track: str, config: dict | None = None) -> tuple[str, dict]:
    if config is None:
        config = json.loads((ROOT / 'plan/tracks.json').read_text(encoding='utf-8'))
    for item in config['tracks']:
        names = [item['id'], item['name'], item['shortName'], *item.get('aliases', [])]
        if track.casefold() in [name.casefold() for name in names]:
            return item['shortName'], item['theme']
    return track, {'color': 'slate', 'gradient': ['#334155', '#64748B'], 'tint': '#F8FAFC'}


def detect_fonts() -> tuple[Path | None, Path | None]:
    candidates = []
    if os.environ.get('WINDIR'):
        candidates += [Path(os.environ['WINDIR']) / 'Fonts/msyh.ttc', Path(os.environ['WINDIR']) / 'Fonts/simhei.ttf']
    candidates += [Path('/System/Library/Fonts/PingFang.ttc'), Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')]
    if shutil.which('fc-match'):
        result = subprocess.run(['fc-match', '-f', '%{file}', 'sans:lang=zh'], capture_output=True, text=True)
        if result.returncode == 0 and result.stdout: candidates.insert(0, Path(result.stdout))
    regular = next((font for font in candidates if font.is_file()), None)
    mono = ROOT / 'scripts/fonts/JetBrainsMono-Regular.ttf'
    return regular, mono if mono.is_file() else None


def embedded_font(path: Path, characters: str) -> str:
    try:
        from fontTools import subset
        from fontTools.ttLib import TTFont
        font = TTFont(str(path), fontNumber=0 if path.suffix.lower() == '.ttc' else -1)
        options = subset.Options()
        options.flavor = 'woff2'
        sub = subset.Subsetter(options=options)
        sub.populate(text=characters)
        sub.subset(font)
        font.flavor = 'woff2'
        buffer = io.BytesIO()
        font.save(buffer)
        return 'data:font/woff2;base64,' + base64.b64encode(buffer.getvalue()).decode()
    except ImportError:
        return path.as_uri()


def run_node(script: str, value: object, *args: str) -> str:
    node = shutil.which('node')
    if not node: raise RuntimeError('Node.js is required for KaTeX and Playwright capture.')
    result = subprocess.run([node, '-e', script, *args], input=json.dumps(value), capture_output=True, text=True, encoding='utf-8', timeout=60)
    if result.returncode: raise RuntimeError(result.stderr)
    return result.stdout


def math_assets(cards: list[dict]) -> tuple[dict[str, str], str]:
    formulas = [block['tex'] for card in cards for block in card.get('body', []) if block.get('type') == 'math']
    if not formulas: return {}, ''
    katex = ROOT / 'site/node_modules/katex'
    script = 'const k=require(process.argv[1]);let s="";process.stdin.setEncoding("utf8");process.stdin.on("data",d=>s+=d);process.stdin.on("end",()=>process.stdout.write(JSON.stringify(JSON.parse(s).map(t=>k.renderToString(t,{displayMode:true,throwOnError:true})))));'
    rendered = json.loads(run_node(script, formulas, str(katex)))
    css = (katex / 'dist/katex.min.css').read_text(encoding='utf-8')
    css = re.sub(r'url\((fonts/[^)]+)\)', lambda match: 'url(data:font/' + (Path(match[1]).suffix[1:]) + ';base64,' + base64.b64encode((katex / 'dist' / match[1]).read_bytes()).decode() + ')', css)
    return dict(zip(formulas, rendered)), css


def block_html(block: dict, formulas: dict[str, str]) -> str:
    kind = block.get('type', 'text')
    text = html.escape(str(block.get('text', '')))
    if kind == 'text': return f'<p>{text}</p>'
    if kind == 'callout': return f'<aside class="callout">{text}</aside>'
    if kind == 'math': return f'<div class="math">{formulas[block["tex"]]}</div>'
    if kind == 'code': return f'<pre><code>{text}</code></pre>'
    if kind == 'svg': return f'<div class="visual">{block["html"]}</div>'
    if kind == 'table':
        headers = ''.join(f'<th>{html.escape(str(cell))}</th>' for cell in block.get('headers', []))
        rows = ''.join('<tr>' + ''.join(f'<td>{html.escape(str(cell))}</td>' for cell in row) + '</tr>' for row in block.get('rows', []))
        return f'<table><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table>'
    raise ValueError(f'Unsupported block type: {kind}')


CSS = '''
*{box-sizing:border-box}html,body{margin:0;background:#e2e8f0;color:#0f172a;font-family:CardSans,"Microsoft YaHei",sans-serif}
.card{position:relative;width:1080px;height:1440px;padding:64px 84px 72px 70px;margin:24px auto;background:#fafbfd;overflow:hidden;background-image:radial-gradient(#0f172a09 .7px,transparent .7px);background-size:20px 20px}
.card:before{content:"";position:absolute;left:0;right:0;top:0;height:7px;background:linear-gradient(90deg,var(--accent),var(--secondary))}
header{display:flex;justify-content:space-between;align-items:center;height:46px;color:#64748b;font-size:20px;font-family:CardMono,monospace}.badge{padding:9px 16px;border:1px solid var(--accent);border-radius:99px;color:var(--accent);background:var(--tint)}
main{padding-top:48px}.kicker{font:20px/1.5 CardMono,monospace;color:#64748b;margin-bottom:14px}h1{font-size:52px;line-height:1.35;margin:0 0 34px;letter-spacing:-1px}.cover h1{font-size:70px}
.body{display:grid;gap:26px}.body p,.callout{margin:0;font-size:27px;line-height:1.7;color:#334155;white-space:pre-line}.callout{padding:24px;border-left:4px solid var(--accent);border-radius:0 16px 16px 0;background:var(--tint)}
.math{font-size:36px;border:1px solid #0f172a14;border-radius:24px;background:white;padding:28px}.math .katex-display{margin:0}.math .katex{font-size:1em}
pre{margin:0;padding:26px;border-radius:20px;background:#0f172a;color:#e2e8f0;font:24px/1.65 CardMono,monospace;white-space:pre-wrap;overflow-wrap:anywhere}code{font:inherit}table{border-collapse:collapse;width:100%;font-size:24px;line-height:1.6;background:white}td,th{padding:14px;text-align:left;border:1px solid #e2e8f0}th{background:var(--tint)}
.visual svg{display:block;width:100%;height:auto;max-height:440px}footer{position:absolute;left:70px;right:84px;bottom:72px;border-top:1px solid #0f172a20;padding-top:20px;color:#64748b;font-size:20px;line-height:1.5}
'''


def prepare_html(spec: dict, work: Path) -> tuple[Path, dict]:
    config = json.loads((ROOT / 'plan/tracks.json').read_text(encoding='utf-8'))
    site = config.get('site') or {}
    site_name = html.escape(site.get('name') or 'BaoyLab')
    site_subtitle = html.escape(site.get('subtitle') or '科研探索与工程构建日志')
    track, theme = theme_for(str(spec.get('track', 'misc')), config)
    for color in [*theme['gradient'], theme['tint']]:
        if not re.fullmatch(r'#[0-9A-Fa-f]{6}', color): raise ValueError('Theme colors must be six-digit hex values.')
    formulas, math_css = math_assets(spec['cards'])
    sections = []
    for index, card in enumerate(spec['cards'], 1):
        kind = card.get('kind', 'concept')
        if not re.fullmatch(r'[a-z][a-z0-9_-]*', kind): raise ValueError('Card kind must be a lowercase filename component.')
        filename = f'{spec["date"]}_{index:02}_{kind}.png'
        body = ''.join(block_html(block, formulas) for block in card.get('body', [])) + card.get('body_html', '')
        sections.append(f'<section class="card {kind}" data-filename="{filename}" style="--accent:{theme["gradient"][0]};--secondary:{theme["gradient"][1]};--tint:{theme["tint"]}"><header><span class="badge">{html.escape(track)}</span><span>{spec["date"]} · {index:02} / {len(spec["cards"]):02}</span></header><main><div class="kicker">{html.escape(card.get("kicker", "今日知识卡片"))}</div><h1>{html.escape(card["title"])}</h1><div class="body">{body}</div></main><footer>{site_name} · {site_subtitle}</footer></section>')
    markup = '\n'.join(sections)
    fonts = ''
    regular, mono = detect_fonts()
    for family, font in [('CardSans', regular), ('CardMono', mono)]:
        if font: fonts += f'@font-face{{font-family:{family};src:url("{embedded_font(font, html.unescape(re.sub("<[^>]*>", "", markup)))}");font-display:block}}'
    target = work / 'cards.html'
    target.write_text(f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=1080"><title>{spec["date"]} · {site_name}</title><style>{fonts}{math_css}{CSS}</style><body>{markup}</body></html>', encoding='utf-8')
    return target, {'track': track, 'theme': theme, 'fonts': [str(font) for font in [regular, mono] if font]}


def playwright_package(override: str | None) -> str:
    if override: return str(Path(override).resolve())
    module = importlib.util.find_spec('playwright')
    if module and module.origin:
        package = Path(module.origin).parent / 'driver/package'
        if package.is_dir(): return str(package)
    # A Node-only Playwright installation is supported too.
    for base in [ROOT, ROOT / 'site']:
        for name in ['playwright', 'playwright-core']:
            package = base / 'node_modules' / name
            if package.is_dir(): return str(package)
    raise RuntimeError('Playwright unavailable. Install playwright in the current Python environment, then python -m playwright install chromium.')


def render(spec: dict, work: Path, test: bool, package: str | None, browser: str | None) -> dict:
    from PIL import Image
    document, metadata = prepare_html(spec, work)
    staged = work / ('test-png' if test else 'rendered')
    staged.mkdir(exist_ok=True)
    metrics_path = work / '.capture-metrics.json'
    metrics_path.unlink(missing_ok=True)
    command = [shutil.which('node') or 'node', str(ROOT / 'scripts/capture_cards.cjs'), playwright_package(package), str(document), str(staged), browser or '', str(metrics_path)]
    result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', timeout=180)
    if not metrics_path.exists(): raise RuntimeError(result.stderr or result.stdout or 'Capture produced no metrics.')
    reports = json.loads(metrics_path.read_text(encoding='utf-8'))
    if len(reports) != len(spec['cards']): raise RuntimeError('Capture count differs from specification.')
    errors, thumbnails = [], []
    limits = spec.get('validation', {})
    for report in reports:
        image_path = staged / report['filename']
        with Image.open(image_path) as image:
            rgb = image.convert('RGB')
            rgb.save(image_path, optimize=True, compress_level=9)
            thumbnails.append(rgb.resize((270, 360), Image.Resampling.LANCZOS))
        report['bytes'] = image_path.stat().st_size
        report['file_size_ok'] = report['bytes'] < 500_000
        if (report['width'], report['height']) != (1080, 1440): errors.append(f'{report["filename"]}: incorrect dimensions')
        if not report['file_size_ok']: errors.append(f'{report["filename"]}: PNG >= 500 KB')
        if report['katex_errors'] or report['overflows'] or report['overlaps']: errors.append(f'{report["filename"]}: math or layout validation failed')
        if not limits.get('min_words', 70) <= report['effective_words'] <= limits.get('max_words', 130): errors.append(f'{report["filename"]}: {report["effective_words"]} effective body words outside configured limits')
    columns = min(3, len(thumbnails))
    sheet = Image.new('RGB', (270 * columns, 360 * ((len(thumbnails) + columns - 1) // columns)), '#E2E8F0')
    for index, image in enumerate(thumbnails): sheet.paste(image, ((index % columns) * 270, (index // columns) * 360))
    sheet.save(work / 'contact-sheet.png', optimize=True)
    report = {'ok': not errors, 'date': spec['date'], 'test': test, **metadata, 'cards': reports, 'errors': errors}
    (work / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if errors: raise RuntimeError('; '.join(errors) + f'. See {work / "validation.json"}')
    if result.returncode and result.stderr.strip(): raise RuntimeError(result.stderr)
    if not test:
        destination = ROOT / 'assets/cards' / spec['date'][:7]
        destination.mkdir(parents=True, exist_ok=True)
        for item in reports: shutil.copy2(staged / item['filename'], destination / item['filename'])
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--spec', required=True, type=Path, help='JSON card specification')
    parser.add_argument('--test', action='store_true', help='Keep ALL test PNGs and intermediate files in output/cards-work/')
    parser.add_argument('--playwright-package', help='Optional existing Node Playwright package directory')
    parser.add_argument('--browser-executable', help='Optional installed Chromium executable; default: automatic detection')
    args = parser.parse_args()
    try:
        spec = json.loads(args.spec.read_text(encoding='utf-8-sig'))
        if dt.date.fromisoformat(spec['date']).isoformat() != spec['date']: raise ValueError('date must be YYYY-MM-DD')
        if not isinstance(spec.get('cards'), list) or not 1 <= len(spec['cards']) <= 20: raise ValueError('Provide 1–20 cards')
        work = WORK_ROOT / spec['date'] / ('test' if args.test else 'production')
        work.mkdir(parents=True, exist_ok=True)
        report = render(spec, work, args.test, args.playwright_package, args.browser_executable)
        print(json.dumps({'ok': True, 'test': args.test, 'cards': len(report['cards']), 'work': str(work), 'effective_words': [card['effective_words'] for card in report['cards']]}, ensure_ascii=False))
        return 0
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    sys.exit(main())

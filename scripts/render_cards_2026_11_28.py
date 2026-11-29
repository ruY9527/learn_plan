"""Build and render the six Day 1 knowledge cards using local KaTeX and Chromium.

Run from the repository root with the existing Python environment.
The resulting HTML embeds fonts, math styling and SVGs; it needs no network.
"""
from __future__ import annotations

import base64
import io
import json
import keyword
import re
import subprocess
import sys
import tokenize
from pathlib import Path

import numpy as np
from fontTools import subset
from fontTools.ttLib import TTFont
from PIL import Image
import playwright

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "assets/cards/2026-11"
WORK = ROOT / "output/cards-work"
DATE = "2026-11-28"
KATEX = ROOT / "site/node_modules/katex"
INDIGO, CYAN = "#4F46E5", "#06B6D4"


def svg(body: str, view: str, label: str) -> str:
    return f'<svg viewBox="{view}" role="img" aria-label="{label}" xmlns="http://www.w3.org/2000/svg">{body}</svg>'


def cube(x: int, y: int, size: int = 120, depth: int = 58) -> str:
    s, d = size, depth
    parts = [f'<path d="M{x},{y} l{d},-{d//2} h{s} l-{d},{d//2} Z" fill="#EEF2FF" stroke="{INDIGO}" stroke-width="2"/>',
             f'<path d="M{x+s},{y} l{d},-{d//2} v{s} l-{d},{d//2} Z" fill="#CFFAFE" stroke="{CYAN}" stroke-width="2"/>',
             f'<rect x="{x}" y="{y}" width="{s}" height="{s}" rx="3" fill="white" stroke="{INDIGO}" stroke-width="2"/>']
    for i in range(1, 6):
        t = s * i / 6
        parts.append(f'<path d="M{x+t},{y} v{s} M{x},{y+t} h{s}" stroke="#A5B4FC" stroke-width="1"/>')
        off = d * i / 6
        parts.append(f'<path d="M{x+s+off},{y-off/2} v{s}" stroke="#67E8F9" stroke-width="2"/>')
    return ''.join(parts)


def pixels(x: int, y: int, n: int, size: int, colors: list[str]) -> str:
    a = []
    for r in range(n):
        for c in range(n):
            col = colors[(r * 3 + c * 2 + (r > n // 2)) % len(colors)]
            a.append(f'<rect x="{x+c*size}" y="{y+r*size}" width="{size-3}" height="{size-3}" rx="3" fill="{col}"/>')
    return ''.join(a)


def arrow(path: str, color: str = INDIGO) -> str:
    return f'<path d="{path}" fill="none" stroke="{color}" stroke-width="3" marker-end="url(#arrow)"/>'


ARROW_DEF = '<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 Z" fill="#64748B"/></marker></defs>'


def math(tex: str, css: str = "") -> str:
    return f'<div class="math {css}" data-tex="{tex}"></div>'


def highlight_python(source: str) -> list[str]:
    """Color Python tokens while preserving the exact source spacing."""
    from html import escape
    lines = source.splitlines()
    parts = [[] for _ in lines]
    cursors = [0] * len(lines)
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        css = None
        if token.type == tokenize.NUMBER:
            css = 'tok-number'
        elif token.type == tokenize.NAME:
            if keyword.iskeyword(token.string):
                css = 'tok-keyword'
            elif token.string == 'float' or token.line[token.end[1]:].lstrip().startswith('('):
                css = 'tok-call'
        if css:
            row, col = token.start
            i = row - 1
            parts[i].append(escape(lines[i][cursors[i]:col]))
            parts[i].append(f'<span class="{css}">{escape(token.string)}</span>')
            cursors[i] = token.end[1]
    return [''.join(p) + escape(line[pos:]) for p, line, pos in zip(parts, lines, cursors)]


def build_cards() -> list[dict]:
    hero = svg(ARROW_DEF + cube(335, 60, 146, 70) +
        '<text x="444" y="283" text-anchor="middle" class="svg-label">目标 HR-HSI</text>' +
        arrow('M335,170 C240,170 230,335 176,355') + arrow('M552,170 C650,170 663,335 719,355', CYAN) +
        pixels(97, 368, 3, 37, ['#A5B4FC', '#C7D2FE', '#818CF8']) +
        '<path d="M102,504 C125,470 142,530 160,483 S197,507 216,470" fill="none" stroke="#4F46E5" stroke-width="3"/>' +
        '<text x="153" y="565" text-anchor="middle" class="svg-label">LR-HSI</text>' +
        pixels(665, 367, 6, 20, ['#06B6D4', '#67E8F9', '#0891B2', '#CFFAFE']) +
        '<text x="724" y="565" text-anchor="middle" class="svg-label">HR-MSI</text>' +
        '<rect x="117" y="291" width="116" height="40" rx="10" fill="white"/>' +
        '<text x="175" y="319" text-anchor="middle" class="svg-small">空间退化</text>' +
        '<rect x="656" y="291" width="116" height="40" rx="10" fill="white"/>' +
        '<text x="714" y="319" text-anchor="middle" class="svg-small">光谱退化</text>', '0 0 900 600', '高空间高光谱目标经双路退化形成两个观测')

    photon = svg('''
        <path d="M65,46 H790" stroke="#CBD5E1" stroke-width="2"/>
        <path d="M65,46 C180,46 180,80 295,80 H410" fill="none" stroke="#4F46E5" stroke-width="3"/>
        <path d="M65,46 C180,46 180,122 295,122 H610" fill="none" stroke="#06B6D4" stroke-width="3"/>
        <g fill="#4F46E5"><circle cx="315" cy="80" r="5"/><circle cx="344" cy="80" r="5"/><circle cx="373" cy="80" r="5"/></g>
        <g fill="#06B6D4"><circle cx="320" cy="122" r="5"/><circle cx="365" cy="122" r="5"/><circle cx="410" cy="122" r="5"/><circle cx="455" cy="122" r="5"/><circle cx="500" cy="122" r="5"/><circle cx="545" cy="122" r="5"/></g>
        <text x="430" y="87" class="svg-small">窄波段 · 进光少</text>
        <text x="628" y="129" class="svg-small">宽波段 · 进光多</text>
        <text x="65" y="24" class="svg-label">同一场景的光</text>
        ''', '0 0 840 150', '窄波段收集的光子更少，宽波段积累更多光子，示意图')

    matrix = svg('''
        <g fill="#C7D2FE"><rect x="76" y="60" width="92" height="30" rx="6"/><rect x="76" y="101" width="92" height="30" rx="6"/><rect x="76" y="142" width="92" height="30" rx="6"/></g>
        <g fill="#CFFAFE"><rect x="212" y="60" width="30" height="112" rx="6"/><rect x="254" y="60" width="30" height="112" rx="6"/><rect x="296" y="60" width="30" height="112" rx="6"/><rect x="338" y="60" width="30" height="112" rx="6"/></g>
        <text x="76" y="34" class="svg-small">行：波段</text><text x="212" y="34" class="svg-small">列：像素</text>
        <path d="M425,60 V172 M425,60 H450 M425,172 H450" stroke="#CBD5E1" stroke-width="2" fill="none"/>
        <text x="486" y="91" class="svg-label">左乘 R → 混波段</text>
        <text x="486" y="151" class="svg-label">右乘 BS → 混像素</text>
        ''', '0 0 840 210', '矩阵的行对应波段，列对应像素；左乘混合行，右乘混合列')

    architecture = svg(ARROW_DEF + '''
        <rect x="296" y="25" width="248" height="76" rx="20" fill="#EEF2FF" stroke="#C7D2FE"/>
        <text x="420" y="73" text-anchor="middle" class="svg-label">候选重建 Z</text>
        ''' + arrow('M355,101 L195,170') + arrow('M485,101 L645,170', CYAN) + '''
        <rect x="55" y="185" width="280" height="118" rx="22" fill="white" stroke="#C7D2FE"/>
        <rect x="505" y="185" width="280" height="118" rx="22" fill="white" stroke="#A5F3FC"/>
        <text x="195" y="232" text-anchor="middle" class="svg-label">空间退化 BS</text>
        <text x="195" y="276" text-anchor="middle" class="svg-small">与观测 Y 对照</text>
        <text x="645" y="232" text-anchor="middle" class="svg-label">光谱退化 R</text>
        <text x="645" y="276" text-anchor="middle" class="svg-small">与观测 X 对照</text>
        ''' + arrow('M195,303 L355,377') + arrow('M645,303 L485,377', CYAN) + '''
        <rect x="275" y="391" width="290" height="84" rx="22" fill="#EEF2FF" stroke="#C7D2FE"/>
        <text x="420" y="443" text-anchor="middle" class="svg-label">观测一致性 + 先验</text>
        ''', '0 0 840 500', '候选重建分别与两路观测核对，并结合先验约束')

    code = '''import numpy as np
cube = np.array([[[10,1,100],[20,2,200]],
                 [[30,3,300],[40,4,400]]], float)
H, W, B = cube.shape
Z = cube.transpose(2,0,1).reshape(B,-1)
R = np.array([[.5,.5,0],[0,.5,.5]])
X = R @ Z
Y = Z @ np.full((H*W,1), .25)
back = Z.reshape(B,H,W).transpose(1,2,0)
assert np.allclose(back, cube)'''
    code_html = ''.join(f'<div class="code-line {"highlight" if i in [4,9] else ""}"><span class="line-no">{i+1:02}</span><code>{line}</code></div>' for i, line in enumerate(highlight_python(code)))

    return [
        dict(kind='cover', title='高光谱融合<br>到底在<span>融什么？</span>', kicker='DAY 01 / PHYSICS FIRST', body=f'''
          <p class="lede">一张看清光谱，一张看清纹理。<br>两路观测，共同寻找同一个清晰立方体。</p>
          <div class="hero visual">{hero}</div>
          <div class="two-col cover-notes">
            <div><b>保留光谱指纹</b><p>高光谱提供细致的波段信息，<br>却缺少高分辨率空间细节。</p></div>
            <div><b>借助空间骨架</b><p>多光谱提供清晰边缘，<br>但只有少量较宽的波段。</p></div>
          </div>
          <div class="takeaway">目标：重建高空间、高光谱的 <strong>HR-HSI</strong>。</div>'''),
        dict(kind='concept', title='像元越小，波段为何难窄？', kicker='01 / INTUITION', body=f'''
          <p class="lede">曝光时间受限、又要保证信噪比时，<br>空间采样与光谱带宽需要分配有限的光子。</p>
          <div class="panel photon visual">{photon}{math(r'E \propto \Delta x\Delta y \cdot \Delta\lambda \cdot \Delta t', 'photon-budget')}</div>
          <div class="two-col comparison">
            <div class="panel"><div class="label indigo">HSI / 高光谱</div><div class="square-demo">{pixels(20,20,3,34,['#818CF8','#C7D2FE','#A5B4FC'])}</div><h2>窄波段 · 大像元</h2><p>细分波长后，每通道进光减少，<br>常以较大的像元积累光子。</p></div>
            <div class="panel"><div class="label cyan">MSI / 多光谱</div><div class="square-demo">{pixels(20,20,6,18,['#06B6D4','#CFFAFE','#67E8F9','#0891B2'])}</div><h2>宽波段 · 小像元</h2><p>较宽波段收集更多光子，<br>常能支持更细的空间采样。</p></div>
          </div>
          <div class="takeaway">这是给定成像条件下的权衡，<strong>并非绝对定律</strong>。</div>'''),
        dict(kind='formula', title='左乘混波段，右乘混像素', kicker='02 / FORWARD MODEL', body=f'''
          <p class="lede">先固定展开约定：行是波段，列是像素。<br>两条退化方程，都从同一个目标出发。</p>
          <div class="panel equation visual"><div class="label">空间退化 / 保留波段数</div>{math(r'Y = Z\mathbf{{B}}S + N_h')}<div class="dims">B × hw ← (B × HW) · (HW × HW) · (HW × hw)</div></div>
          <div class="panel equation visual"><div class="label cyan">光谱退化 / 保留像素数</div>{math(r'X = RZ + N_m')}<div class="dims">b × HW ← (b × B) · (B × HW)</div></div>
          <div class="capsules"><span><b>Z</b> 目标</span><span><b>Y / X</b> 两路观测</span><span><b>B</b> 模糊</span><span><b>S</b> 抽样</span><span><b>R</b> 光谱响应</span><span><b>Nₕ / Nₘ</b> 噪声</span></div>
          <div class="matrix visual">{matrix}</div>
          <p class="micro">B / b 表示两类波段数；加粗 B 表示模糊算子。<br>空间退化先模糊后抽样，光谱退化做波段加权。</p>'''),
        dict(kind='architecture', title='观测一致，还需要先验', kicker='03 / INVERSE PROBLEM', body=f'''
          <p class="lede">重建结果退化后，应与两路观测相符。<br>但观测不足时，满足方程的解通常不止一个。</p>
          <div class="panel architecture visual">{architecture}</div>
          <div class="stat-row"><div class="stat">11.24<span>%</span><div class="label">观测总数 / 未知数总数</div></div><div class="stat-note">{math(r'\frac{{1}}{{8^2}}+\frac{{3}}{{31}}')}<div class="dims">B = 31 · b = 3 · r = 8</div></div></div>
          <div class="takeaway">先验用低秩、平滑或学习到的结构缩小解空间，<br><strong>并不自动保证唯一解</strong>。</div>
          <p class="micro">这里是数量比，不能直接当作独立约束比例。</p>'''),
        dict(kind='code', title='先换轴，再 reshape', kicker='04 / NUMPY CHECK', body=f'''
          <p class="lede">例子采用两行两列、三个波段的立方体。<br>先把波段轴挪到前面，再把空间展成一列列像素。</p>
          <div class="code-window visual"><div class="window-bar"><span></span><span></span><span></span><label>degradation_demo.py · NumPy</label></div><div class="code-content">{code_html}</div></div>
          <div class="results visual"><div><span class="label">SHAPE</span><b>Z : 3 × 4</b><p>X : 2 × 4　Y : 3 × 1</p></div><div><span class="label">均值下采样结果</span>{math(r'Y=\begin{bmatrix}25 & 2.5 & 250\end{bmatrix}^\top')}</div></div>
          <div class="takeaway">断言检查展开后能否还原。<br><strong>直接 reshape 会打乱波段与像素对应</strong>。</div>
          <p class="micro">仅核对维度与数值；B 表示波段数。</p>'''),
        dict(kind='summary', title='读论文前，先过这三关', kicker='05 / KEEP THIS CHECKLIST', body='''
          <p class="lede">读对退化，才能理解重建。<br>先核对公式与代码，再讨论恢复策略。</p>
          <div class="summary-list visual">
            <div class="panel"><span class="num">01</span><div><h2>看目标</h2><p>低分高光谱与高分多光谱，<br>共同重建高分高光谱。</p></div></div>
            <div class="panel"><span class="num">02</span><div><h2>查维度</h2><p>行是波段，列是像素；<br>左乘混波段，右乘混像素。</p></div></div>
            <div class="panel"><span class="num">03</span><div><h2>问先验</h2><p>观测约束仍有歧义，<br>先验帮助选择合理重建。</p></div></div>
          </div>
          <div class="warning"><b>实现避坑</b><p>勿显式构造巨型模糊矩阵，<br>可用卷积或匹配边界条件的 FFT。</p></div>
          <div class="question">不看笔记，你能说出 Z、B、S、R 的维度吗？</div>'''),
    ]


CSS = r'''
*{box-sizing:border-box}html,body{margin:0;padding:0;background:#E2E8F0}body{font-family:CardSans,'Microsoft YaHei',sans-serif;color:#0F172A;-webkit-font-smoothing:antialiased}
.card{position:relative;width:1080px;height:1440px;margin:32px auto;padding:70px;background-color:#FAFBFD;background-image:radial-gradient(rgba(15,23,42,.05) .8px,transparent .8px);background-size:20px 20px;overflow:hidden;isolation:isolate}
.card:before{content:'';position:absolute;top:0;left:0;right:0;height:7px;background:linear-gradient(90deg,#4F46E5,#06B6D4)}
header{height:44px;display:flex;align-items:center;justify-content:space-between;font:20px CardMono,Consolas,monospace;color:#64748B;gap:20px}.badge{border:1px solid #C7D2FE;background:#EEF2FF;border-radius:99px;padding:10px 16px;font-size:20px;color:#4F46E5}.header-left,.header-right{display:flex;align-items:center;gap:20px}.progress{display:flex;gap:5px}.progress i{width:18px;height:4px;background:#DDE3EE;border-radius:3px}.progress i.on{background:#4F46E5}
main{padding-top:50px}.kicker{font:20px CardMono,Consolas,monospace;color:#64748B;letter-spacing:.7px;margin-bottom:17px}h1{font-size:46px;line-height:1.35;letter-spacing:-1px;margin:0;font-weight:700}h1 span{color:#4F46E5}p{margin:0;font-size:27px;line-height:1.65;color:#334155}b,strong{font-weight:700;color:#0F172A}h2{font-size:28px;line-height:1.5;margin:0 0 12px;font-weight:700}.lede{margin-top:25px;font-size:28px;line-height:1.65}.label{font:20px CardMono,CardSans,monospace;line-height:1.6;color:#64748B}.indigo{color:#4F46E5}.cyan{color:#0891B2}.micro{font:21px/1.65 CardMono,CardSans,monospace;color:#64748B}.panel{background:#FFF;border:1px solid rgba(15,23,42,.08);border-radius:28px;box-shadow:0 10px 30px rgba(15,23,42,.025)}.two-col{display:grid;grid-template-columns:1fr 1fr;gap:24px}.takeaway{font-size:27px;line-height:1.65;border-left:4px solid #4F46E5;padding-left:22px;color:#334155}.visual svg{width:100%;height:100%;display:block;overflow:visible}.svg-label{font-family:CardSans,sans-serif;font-size:27px;fill:#0F172A;font-weight:700}.svg-small{font-family:CardMono,CardSans,monospace;font-size:21px;fill:#64748B}
footer{position:absolute;left:70px;right:70px;bottom:70px;padding-top:20px;border-top:1px solid rgba(15,23,42,.1);display:flex;justify-content:space-between;align-items:center;font:20px/1.5 CardMono,CardSans,monospace;color:#64748B}.brand-mark{display:flex;gap:6px}.brand-mark i{width:5px;height:19px;background:#4F46E5;border-radius:3px}.brand-mark i:nth-child(2){background:#818CF8;height:25px}.brand-mark i:nth-child(3){background:#06B6D4;height:31px}
.cover main{padding-top:47px}.cover h1{font-size:74px;line-height:1.28;letter-spacing:-2px}.cover .lede{margin-top:23px}.hero{height:490px;margin-top:13px}.cover-notes{margin-top:10px}.cover-notes b{font-size:28px}.cover-notes p{margin-top:13px}.cover .takeaway{margin-top:42px}
.photon{height:244px;margin-top:37px;padding:18px 35px;display:grid;grid-template-rows:minmax(0,1fr) auto;gap:8px}.photon svg{min-height:0}.photon-budget{font-size:25px;text-align:center}.comparison{margin-top:24px}.comparison .panel{padding:27px 28px 30px}.square-demo{height:130px;margin:17px 0}.square-demo svg{width:140px;height:130px}.comparison h2{margin-top:10px}.comparison p{font-size:26px}.concept .takeaway{margin-top:37px}
.equation{padding:23px 30px 21px;margin-top:25px}.equation .math{font-size:43px;text-align:center;margin:9px 0 17px}.math .katex-display{margin:0}.dims{font:20px/1.55 CardMono,Consolas,monospace;color:#64748B;text-align:center}.capsules{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:23px}.capsules span{display:flex;align-items:center;justify-content:center;padding:9px 16px;border:1px solid #E0E7FF;border-radius:30px;background:#EEF2FF;font-size:24px;color:#334155;white-space:nowrap}.capsules b{font-family:CardMono,CardSans,monospace;font-size:24px;margin-right:6px;color:#4F46E5}.matrix{height:205px;margin-top:34px}.formula .micro{margin-top:20px}
.architecture .panel.architecture{margin-top:35px;height:450px;padding:20px 32px}.stat-row{display:flex;align-items:center;justify-content:space-between;margin:32px 24px}.stat{font:76px/1.15 CardMono,Consolas,monospace;letter-spacing:-4px;color:#4F46E5}.stat>span{font-size:38px;letter-spacing:0}.stat .label{letter-spacing:0;margin-top:9px}.stat-note .math{font-size:28px;text-align:center;margin-bottom:14px}.architecture .takeaway{margin-top:27px}.architecture .micro{margin-top:22px}
.code-window{background:#0F172A;border-radius:25px;overflow:hidden;margin-top:38px;box-shadow:0 16px 35px rgba(15,23,42,.08)}.window-bar{display:flex;align-items:center;gap:9px;height:60px;padding:0 25px;border-bottom:1px solid #263248}.window-bar>span{width:12px;height:12px;border-radius:50%;background:#F87171}.window-bar>span:nth-child(2){background:#FBBF24}.window-bar>span:nth-child(3){background:#34D399}.window-bar label{font:20px CardMono,Consolas,monospace;color:#94A3B8;margin-left:auto}.code-content{padding:24px 0 26px}.code-line{display:flex;align-items:center;min-height:40px;line-height:1.5;padding:0 18px 0 22px;white-space:pre;font-size:26px;font-family:CardMono,Consolas,monospace;color:#E2E8F0}.code-line code{font:inherit}.line-no{flex:none;color:#64748B;font-size:20px;width:44px;margin-right:8px}.highlight{background:rgba(129,140,248,.16);border-left:3px solid #818CF8;padding-left:19px;color:#C7D2FE}.results{display:grid;grid-template-columns:1fr 1.25fr;gap:20px;margin-top:31px;padding:22px 5px}.results>div{min-width:0}.results b{display:block;font:29px/1.7 CardMono,Consolas,monospace;margin-top:9px}.results p{font:24px/1.7 CardMono,Consolas,monospace}.results .math{font-size:24px;margin-top:20px}.code .takeaway{margin-top:24px}.code .micro{margin-top:21px}
.summary-list{display:grid;gap:20px;margin-top:38px}.summary-list .panel{padding:23px 28px;display:flex;gap:26px;align-items:flex-start}.num{font:37px/1.5 CardMono,Consolas,monospace;color:#4F46E5;flex:none;width:62px;border-right:1px solid #E0E7FF}.summary-list h2{margin-bottom:7px}.summary-list p{font-size:27px}.warning{margin-top:28px;border:1px solid #FCA5A5;border-left:5px solid #EF4444;border-radius:20px;padding:22px 27px;background:#FFF7F7;display:flex;align-items:flex-start;gap:24px}.warning b{font-size:26px;color:#B91C1C;flex:none}.warning p{font-size:26px}.question{font-size:27px;color:#4F46E5;line-height:1.65;margin-top:31px}
.code .takeaway{margin-top:15px}.code .micro{margin-top:12px}
.code-line .tok-keyword{color:#C4B5FD}.code-line .tok-number{color:#E8BF88}.code-line .tok-call{color:#7DD3FC}
@media print{.card{margin:0;page-break-after:always}body{background:white}}
'''


def font_data(path: Path, text: str, font_number: int = -1) -> str:
    font = TTFont(str(path), fontNumber=font_number)
    opts = subset.Options()
    opts.flavor = 'woff2'
    opts.name_IDs = ['*']
    sub = subset.Subsetter(options=opts)
    sub.populate(text=text)
    sub.subset(font)
    font.flavor = 'woff2'
    buf = io.BytesIO()
    font.save(buf)
    return base64.b64encode(buf.getvalue()).decode()


def prepare_html(cards: list[dict]) -> Path:
    from html import escape
    sections = []
    for i, c in enumerate(cards, 1):
        c['filename'] = f'{DATE}_{i:02}_{c["kind"]}.png'
        bars = ''.join(f'<i class="{"on" if n <= i else ""}"></i>' for n in range(1, 7))
        content = c['body']
        # Pixel swatches are kept vector based, including in the two-column panels.
        content = re.sub(r'(<div class="square-demo">)(.*?)(</div>)', lambda m: m[1] + svg(m[2], '0 0 150 140', '空间像元示意') + m[3], content)
        sections.append(f'''<section class="card {c['kind']}" data-filename="{c['filename']}">
        <header><div class="header-left"><span class="badge">HSI-MSI 科研打卡</span><span>{DATE}</span></div><div class="header-right"><span class="progress">{bars}</span><span>{i:02} / 06</span></div></header>
        <main><div class="kicker">{c['kicker']}</div><h1>{c['title']}</h1>{content}</main>
        <footer><span>LearnPlan · HSI-MSI × AI Agent 科研成长日志</span><span class="brand-mark"><i></i><i></i><i></i></span></footer></section>''')
    markup = '\n'.join(sections)
    # Resolve all math with the installed official KaTeX renderer, before capture.
    formulas = re.findall(r'data-tex="([^"]+)"', markup)
    js = 'const k=require(process.argv[1]); let s="";process.stdin.setEncoding("utf8");process.stdin.on("data",d=>s+=d);process.stdin.on("end",()=>{process.stdout.write(JSON.stringify(JSON.parse(s).map(t=>k.renderToString(t,{displayMode:true,throwOnError:true,output:"html"}))));});'
    result = subprocess.run(['node', '-e', js, str(KATEX)], input=json.dumps(formulas), text=True, encoding='utf-8', capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    rendered = json.loads(result.stdout)
    for tex, out in zip(formulas, rendered):
        markup = markup.replace(f'data-tex="{tex}"></div>', f'data-tex="{escape(tex, quote=True)}">{out}</div>', 1)
    katex_css = (KATEX / 'dist/katex.min.css').read_text(encoding='utf-8')
    def embed(m):
        p = KATEX / 'dist' / m[1]
        mime = 'font/woff2' if p.suffix == '.woff2' else ('font/woff' if p.suffix == '.woff' else 'font/ttf')
        return 'url(data:' + mime + ';base64,' + base64.b64encode(p.read_bytes()).decode() + ')'
    katex_css = re.sub(r'url\((fonts/[^)]+)\)', embed, katex_css)
    chars = re.sub('<[^>]*>', '', markup) + '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz /·×—→%:：，。？；（）+−=ₕₘ'
    regular = font_data(Path('C:/Windows/Fonts/msyh.ttc'), chars, 0)
    bold = font_data(Path('C:/Windows/Fonts/msyhbd.ttc'), chars, 0)
    mono_path = ROOT / 'scripts/fonts/JetBrainsMono-Regular.ttf'
    mono = font_data(mono_path, chars)
    fonts = f'''@font-face{{font-family:CardSans;src:url(data:font/woff2;base64,{regular}) format('woff2');font-weight:400;font-display:block}}
    @font-face{{font-family:CardSans;src:url(data:font/woff2;base64,{bold}) format('woff2');font-weight:700;font-display:block}}
    @font-face{{font-family:CardMono;src:url(data:font/woff2;base64,{mono}) format('woff2');font-weight:400;font-display:block}}'''
    path = WORK / f'{DATE}_cards.html'
    license_text = (ROOT / 'scripts/fonts/OFL-JetBrainsMono.txt').read_text(encoding='utf-8')
    license_comment = '<!-- JetBrains Mono source: https://github.com/JetBrains/JetBrainsMono\n' + license_text.replace('--', '—') + '\n-->'
    path.write_text(f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=1080"><title>{DATE} · HSI-MSI 物理退化模型 · LearnPlan</title>{license_comment}<style>{fonts}\n{katex_css}\n{CSS}</style><body>{markup}</body></html>', encoding='utf-8')
    return path


def validate_demo() -> dict:
    cube = np.array([[[10, 1, 100], [20, 2, 200]], [[30, 3, 300], [40, 4, 400]]], float)
    H, W, B = cube.shape
    Z = cube.transpose(2, 0, 1).reshape(B, -1)
    R = np.array([[.5, .5, 0], [0, .5, .5]])
    X = R @ Z
    Y = Z @ np.full((H * W, 1), .25)
    back = Z.reshape(B, H, W).transpose(1, 2, 0)
    assert np.array_equal(back, cube)
    assert np.allclose(Y[:, 0], [25, 2.5, 250])
    assert np.allclose(X, [[5.5, 11, 16.5, 22], [50.5, 101, 151.5, 202]])
    assert not np.array_equal(cube.reshape(B, -1), Z)
    return dict(Z=Z.tolist(), X=X.tolist(), Y=Y.tolist(), observation_ratio=1 / 64 + 3 / 31)


def render(path: Path) -> list[dict]:
    package = Path(playwright.__file__).parent / 'driver/package'
    browser_path = Path('C:/Users/Administrator/AppData/Local/ms-playwright/chromium_headless_shell-1234/chrome-headless-shell-win64/chrome-headless-shell.exe')
    result = subprocess.run(['node', str(ROOT/'scripts/capture_cards.cjs'), str(package), str(path), str(DEST), str(browser_path)], capture_output=True, text=True, encoding='utf-8', timeout=120)
    if result.returncode:
        raise RuntimeError(result.stderr)
    reports = json.loads(result.stdout)
    (DEST/'.capture-metrics.json').unlink(missing_ok=True)
    for metrics in reports:
        target = DEST / metrics['filename']
        with Image.open(target) as im:
            im.convert('RGB').save(target, optimize=True, compress_level=9)
        metrics['bytes'] = target.stat().st_size
        print(json.dumps({k: v for k, v in metrics.items() if k not in ['text_boxes', 'body_text']}, ensure_ascii=False), flush=True)
    thumbs=[]
    for r in reports:
        with Image.open(DEST / r['filename']) as im:
            thumbs.append(im.resize((360, 480), Image.Resampling.LANCZOS).convert('RGB'))
    sheet=Image.new('RGB',(360*3,480*2),'#E2E8F0')
    for i, im in enumerate(thumbs): sheet.paste(im,((i%3)*360,(i//3)*480))
    sheet.save(WORK/'contact-sheet.png',optimize=True)
    return reports


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    DEST.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    demo = validate_demo()
    cards = build_cards()
    path = prepare_html(cards)
    reports = render(path)
    (WORK/'validation.json').write_text(json.dumps({'demo':demo,'cards':reports},ensure_ascii=False,indent=2),encoding='utf-8')
    for r in reports:
        assert (r['width'],r['height']) == (1080,1440)
        assert r['bytes'] < 500_000, r['filename']
        assert r['katex_errors'] == 0
        assert 70 <= r['chinese_body_chars'] <= 130, (r['filename'],r['chinese_body_chars'])
        assert not r['overflows'], (r['filename'],r['overflows'])
    print('Validated six 1080×1440 cards, body length, layout, KaTeX, file sizes and numerical example.')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Build the conference poster (61 cm x 85 cm, portrait) for S15 and its ablation study.

    python3 poster/build_poster.py            # stdlib only; reads poster/qr.json
    google-chrome --headless=new --no-pdf-header-footer --virtual-time-budget=20000 \
        --print-to-pdf=poster/poster.pdf poster/poster.html

Writes poster/poster.html (the print page, @page 610 mm x 850 mm) and poster/canvas/Main.dc.html (the same
poster as a Design-canvas artboard). Every number is taken from STUDY.md / description-s15.md, or from the
development repo's analysis outputs behind STUDY.md's figures (r3_ablation.tsv, u32 count fit, per-cut scores).
Layout is in CSS px at 96 px/in: 2305 x 3212 px = 610 x 850 mm.
"""

from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
W, H = 2305, 3212
MARGIN = 80
COL, GUT = 677, 57            # three columns of 677 px with 57 px gutters = 2145 px of content
SPAN2 = 2 * COL + GUT          # 1411

# ---------------------------------------------------------------- palette (dataviz reference, validated)
INK, INK2, INK3 = "#141a22", "#424b57", "#5f6873"
GRID, AXIS = "#e3e7ec", "#aab2bc"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
NEUTRAL = "#8a939e"            # reference series / interval that includes zero
ACCENT, DEEP, TINT, TINT2 = "#1757ac", "#0f4a96", "#eef4fc", "#f4f6f9"
SANS = "Inter, 'Helvetica Neue', Arial, sans-serif"
DISPLAY = "'Space Grotesk', Inter, sans-serif"
FONTS = ("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700"
         "&family=Space+Grotesk:wght@500;600;700&display=swap")


def st(**kw) -> str:
    """Inline style from keyword arguments (underscores become dashes)."""
    return ";".join(f"{k.replace('_', '-')}:{v}" for k, v in kw.items())


def e(s: str) -> str:
    return escape(s, quote=True)


# ---------------------------------------------------------------- svg primitives (explicitly closed tags)
def svg_open(w: float, h: float, label: str) -> str:
    return (f'<svg role="img" aria-label="{e(label)}" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'style="display:block;overflow:visible;font-family:{SANS}">')


def line(x1, y1, x2, y2, stroke=GRID, sw=1.5, extra="") -> str:
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linecap="round"{extra}></line>')


def circle(cx, cy, r, fill, ring="#ffffff", ring_w=3) -> str:
    return (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" stroke="{ring}" '
            f'stroke-width="{ring_w}"></circle>')


def text(x, y, s, size=20, fill=INK3, anchor="start", weight=400, extra="") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" dominant-baseline="middle"{extra}>{e(s)}</text>')


def diamond(cx, cy, r, stroke=INK, fill="#ffffff", sw=2.5) -> str:
    pts = f"{cx:.1f},{cy - r:.1f} {cx + r:.1f},{cy:.1f} {cx:.1f},{cy + r:.1f} {cx - r:.1f},{cy:.1f}"
    return f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"></polygon>'


def hbar(x0, x1, yc, thick, fill, r=8) -> str:
    """Horizontal bar from baseline x0 to x1: square at the baseline, rounded data-end."""
    y0, y1 = yc - thick / 2, yc + thick / 2
    r = min(r, abs(x1 - x0), thick / 2)
    return (f'<path d="M {x0:.1f} {y0:.1f} H {x1 - r:.1f} A {r} {r} 0 0 1 {x1:.1f} {y0 + r:.1f} '
            f'V {y1 - r:.1f} A {r} {r} 0 0 1 {x1 - r:.1f} {y1:.1f} H {x0:.1f} Z" fill="{fill}"></path>')


def vbar(xc, y0, y1, thick, fill, r=8) -> str:
    """Vertical column from baseline y0 (bottom) up to y1: rounded top, square base."""
    x0, x1 = xc - thick / 2, xc + thick / 2
    r = min(r, abs(y0 - y1), thick / 2)
    return (f'<path d="M {x0:.1f} {y0:.1f} V {y1 + r:.1f} A {r} {r} 0 0 1 {x0 + r:.1f} {y1:.1f} '
            f'H {x1 - r:.1f} A {r} {r} 0 0 1 {x1:.1f} {y1 + r:.1f} V {y0:.1f} Z" fill="{fill}"></path>')


# ---------------------------------------------------------------- html building blocks
P = st(margin="0", font_size="25px", line_height="1.36", color="#1f2630")
SMALL = st(margin="0", font_size="22px", line_height="1.36", color=INK2)
B = 'style="font-weight:600;color:#10161d"'


def heading(num: str, title: str) -> str:
    return (f'<div style="{st(display="flex", align_items="baseline", gap="18px", padding_bottom="14px", border_bottom=f"3px solid {INK}")}">'
            f'<span style="{st(font_family=DISPLAY, font_size="44px", font_weight="700", color=ACCENT, line_height="1")}">{num}</span>'
            f'<h2 style="{st(margin="0", font_family=DISPLAY, font_size="44px", line_height="1.08", font_weight="700", color=INK, letter_spacing="-0.01em")}">{title}</h2>'
            f'</div>')


def section(num: str, title: str, body: str, width: int, gap: int = 20) -> str:
    return (f'<section style="{st(width=f"{width}px", display="flex", flex_direction="column", gap=f"{gap}px", min_width="0")}">'
            f'{heading(num, title)}{body}</section>')


def bullets(items: list[str], size: int = 27, gap: int = 12) -> str:
    out = [f'<div style="{st(display="flex", flex_direction="column", gap=f"{gap}px")}">']
    for it in items:
        out.append(f'<div style="{st(display="flex", gap="16px", align_items="flex-start")}">'
                   f'<span style="{st(flex="none", width="11px", height="11px", margin_top=f"{size * 0.5:.0f}px", background=ACCENT, border_radius="2px")}"></span>'
                   f'<p style="{st(margin="0", font_size=f"{size}px", line_height="1.36", color="#1f2630")}">{it}</p></div>')
    out.append("</div>")
    return "".join(out)


def legend(items: list[tuple[str, str]], size: int = 22) -> str:
    """items: (marker html, label)."""
    out = [f'<div style="{st(display="flex", flex_wrap="wrap", column_gap="28px", row_gap="8px", align_items="center")}">']
    for mk, lab in items:
        out.append(f'<div style="{st(display="flex", align_items="center", gap="10px", font_size=f"{size}px", color=INK2)}">{mk}<span>{lab}</span></div>')
    out.append("</div>")
    return "".join(out)


def mk_dot(color, r=8):
    d = 2 * r + 6
    return (f'<svg aria-hidden="true" width="{d}" height="{d}" viewBox="0 0 {d} {d}" style="display:block">'
            f'{circle(d / 2, d / 2, r, color)}</svg>')


def mk_line(color, w=34):
    return (f'<svg aria-hidden="true" width="{w}" height="18" viewBox="0 0 {w} 18" style="display:block">'
            f'{line(2, 9, w - 2, 9, color, 4)}{circle(w / 2, 9, 6, color, ring_w=2)}</svg>')


def mk_ci(color, w=46):
    return (f'<svg aria-hidden="true" width="{w}" height="20" viewBox="0 0 {w} 20" style="display:block">'
            f'{line(3, 10, w - 3, 10, color, 4)}{circle(w / 2, 10, 7, color)}</svg>')


def mk_diamond():
    return ('<svg aria-hidden="true" width="24" height="24" viewBox="0 0 24 24" style="display:block">'
            f'{diamond(12, 12, 9)}</svg>')


def mk_open(color=INK2):
    return ('<svg aria-hidden="true" width="24" height="24" viewBox="0 0 24 24" style="display:block">'
            f'<circle cx="12" cy="12" r="8" fill="#ffffff" stroke="{color}" stroke-width="3"></circle></svg>')


# ================================================================= charts
def chart_cut_curves(w=COL, h=392) -> str:
    """STUDY Fig. 1: macro W-bMAE by minutes cut from the start of every test recording (5 folds)."""
    xs = [0, 1, 3, 5, 7, 10, 15]
    series = [
        ("S15 pool, cut-trained", BLUE, [37.11, 36.41, 33.89, 33.37, 32.61, 33.02, 29.16], True),
        ("S6 pool, uncut streams", ORANGE, [35.97, 37.64, 41.35, 44.09, 42.29, 43.78, 46.39], True),
        ("one cut-trained network", AQUA, [38.53, 37.82, 35.25, 34.25, 33.43, 34.30, 30.45], False),
        ("constant 35 s", NEUTRAL, [61.94, 60.12, 55.21, 51.84, 50.27, 50.05, 41.53], True),
    ]
    L, R, T, Bm = 62, 74, 34, 74
    pw, ph = w - L - R, h - T - Bm
    y0, y1 = 25, 65
    X = lambda v: L + v / 15 * pw
    Y = lambda v: T + (y1 - v) / (y1 - y0) * ph
    o = [svg_open(w, h, "Macro W-bMAE by minutes cut from the start of every test recording, for four models")]
    o.append(f'<rect x="{X(3):.1f}" y="{T}" width="{X(10) - X(3):.1f}" height="{ph}" fill="{TINT2}"></rect>')
    o.append(text((X(3) + X(10)) / 2, T - 16, "cuts averaged by tCV", 20, INK3, "middle"))
    for v in range(30, 61, 10):
        o.append(line(L, Y(v), L + pw, Y(v)))
        o.append(text(L - 12, Y(v), str(v), 20, INK3, "end"))
    o.append(line(L, T + ph, L + pw, T + ph, AXIS, 2))
    for v in (0, 3, 5, 7, 10, 15):
        o.append(text(X(v), T + ph + 22, str(v), 20, INK3, "middle"))
    o.append(text(L + pw / 2, h - 16, "minutes removed from the start of each test recording", 21, INK2, "middle"))
    for name, col, vals, lab in series[::-1]:
        pts = " ".join(f"{X(x):.1f},{Y(v):.1f}" for x, v in zip(xs, vals))
        o.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"></polyline>')
        for x, v in zip(xs, vals):
            o.append(circle(X(x), Y(v), 6.5, col, ring_w=2.5))
        if lab:
            dy = 6 if name.startswith("S15") else 0
            o.append(text(X(15) + 14, Y(vals[-1]) + dy, f"{vals[-1]:.1f}", 21, INK2, weight=600))
    o.append("</svg>")
    return "".join(o)


def chart_metric_weights(w=COL, h=142) -> str:
    bins = [("≥ 300 s", 1), ("90–300 s", 3), ("40–90 s", 5), ("< 40 s", 10)]
    L, T, Bm = 10, 30, 58
    ph = h - T - Bm
    step = (w - L) / 4
    o = [svg_open(w, h, "Metric bin weights: 1, 3, 5 and 10 from far to near onset")]
    base = T + ph
    for i, (lab, wt) in enumerate(bins):
        xc = L + step * (i + 0.5)
        top = base - wt / 10 * ph
        o.append(vbar(xc, base, top, 60, BLUE if wt == 10 else "#84b9f3"))
        o.append(text(xc, top - 16, f"×{wt}", 22, INK, "middle", 600))
        o.append(text(xc, base + 22, lab, 21, INK2, "middle"))
    o.append(line(L, base, w, base, AXIS, 2))
    o.append(text(w / 2, h - 10, "true time left to N2 (far → near onset)", 19, INK3, "middle"))
    o.append("</svg>")
    return "".join(o)


def forest(rows, w, xmin, xmax, ticks, label_w, row_h=33, brk=None, title="", value_fmt="{:+.2f}",
           show_pool=True, top_pad=8, axis_label="") -> str:
    """Interval plot. rows: ("#group", label) or (label, d, lo, hi, pool_d).
    brk = (bx_min, bx_max, ticks, px) appends a narrow broken-axis segment on the right."""
    val_w = 74
    brk_gap = 22 if brk else 0
    brk_px = brk[3] if brk else 0
    pw = w - label_w - val_w - brk_gap - brk_px
    x_l = label_w

    def X(v):
        if brk and v > xmax:
            return x_l + pw + brk_gap + (min(v, brk[1]) - brk[0]) / (brk[1] - brk[0]) * brk_px
        return x_l + (max(min(v, xmax), xmin) - xmin) / (xmax - xmin) * pw

    n = len(rows)
    T = top_pad
    h = T + n * row_h + 64
    o = [svg_open(w, h, title)]
    base_y = T + n * row_h
    for t in ticks:
        o.append(line(X(t), T, X(t), base_y, GRID, 1.5))
        o.append(text(X(t), base_y + 22, f"{t:g}" if t <= 0 else f"+{t:g}", 20, INK3, "middle"))
    if brk:
        for t in brk[2]:
            o.append(line(X(t), T, X(t), base_y, GRID, 1.5))
            o.append(text(X(t), base_y + 22, f"+{t:g}", 20, INK3, "middle"))
        bx = x_l + pw + brk_gap / 2
        for dx in (-4, 4):
            o.append(line(bx + dx - 4, base_y + 8, bx + dx + 4, base_y - 8, INK3, 2))
    o.append(line(X(0), T - 4, X(0), base_y, INK2, 2))
    o.append(line(x_l, base_y, x_l + pw, base_y, AXIS, 2))
    if brk:
        o.append(line(x_l + pw + brk_gap, base_y, X(brk[1]), base_y, AXIS, 2))
    if axis_label:
        o.append(text(x_l + pw / 2, base_y + 52, axis_label, 20, INK2, "middle"))
    for i, r in enumerate(rows):
        yc = T + (i + 0.5) * row_h
        if r[0] == "#group":
            o.append(text(0, yc + 2, r[1].upper(), 18, ACCENT, weight=700, extra=' letter-spacing="1.5"'))
            continue
        lab, d, lo, hi, pd = r
        sig = lo > 0 or hi < 0
        col = BLUE if sig else NEUTRAL
        o.append(text(label_w - 14, yc, lab, 21, INK, "end"))
        o.append(line(X(lo), yc, X(hi), yc, col, 4.5))
        if show_pool and pd is not None:
            o.append(diamond(X(pd), yc, 8.5, INK, "#ffffff", 2.5))
        o.append(circle(X(d), yc, 7.5, col, ring_w=2.5))
        o.append(text(X(hi) + 12, yc, value_fmt.format(d), 19, INK2, weight=500))
    o.append("</svg>")
    return "".join(o)


def chart_ablation(w=930) -> str:
    G = "#group"
    rows = [
        (G, "Training regime"),
        ("uncut streams, no random cuts", 13.9335, 10.6259, 17.2412, 13.0950),
        ("− augmentation", 6.13, 4.6501, 7.5999, 4.7184),
        ("− weight averaging", 1.7776, 1.0167, 2.5384, 0.3923),
        ("− auxiliary encoder loss", 1.35, 0.6840, 2.0052, 1.0979),
        ("− post-onset windows (aux)", 0.2362, -0.1193, 0.5917, 0.3189),
        ("cuts 0–15 min, not 0–5", -0.1605, -0.6128, 0.2918, -0.0012),
        (G, "Window encoders"),
        ("features only (no CNNs)", 5.3354, 4.1524, 6.5183, 5.0180),
        ("− raw-window CNN", 2.0425, 0.9604, 3.1245, 1.8918),
        ("− Morlet encoder", 1.0526, 0.4907, 1.6146, 1.0350),
        ("band powers for Morlet", 0.4965, 0.1542, 0.8388, 0.4392),
        ("STFT for Morlet", 0.4169, 0.1034, 0.7304, 0.3938),
        ("− sleeper-relative features", -0.0008, -0.2801, 0.2785, 0.0478),
        ("− all hand-crafted features", -0.4886, -0.9797, 0.0026, -0.3150),
        (G, "Context and time"),
        ("+ 30-s context encoder", -0.4578, -0.7624, -0.1531, -0.3775),
        ("− elapsed time", 0.2008, -0.0219, 0.4236, 0.1913),
        ("transformer for GRU", 0.1620, -0.4263, 0.7504, 0.2371),
    ]
    return forest(rows, w, -1.5, 7.6, [-1, 0, 1, 2, 3, 4, 5, 6, 7], label_w=318, row_h=29,
                  brk=(10, 18, [10, 18], 84),
                  title="Component ablation: change of tCV against the base recipe, 95% intervals",
                  axis_label="change of tCV vs the base recipe (s)  ·  right = worse")


def chart_augment(w) -> str:
    rows = [
        ("− channel drop", 3.76, 2.5, 5.1, 2.83),
        ("− left/right swap", 0.47, 0.2, 0.8, 0.45),
        ("− white noise", 0.28, -0.2, 0.7, 0.14),
        ("− per-channel gain", 0.22, -0.1, 0.6, 0.16),
        ("all four removed", 6.13, 4.65, 7.60, 4.72),
    ]
    return forest(rows, w, -0.5, 7.8, [0, 2, 4, 6], label_w=218, row_h=30,
                  title="Augmentation, one part removed: change of tCV", axis_label="change of tCV (s)")


def chart_subjects(w, h=214) -> str:
    pts = [(25, 37.06), (50, 36.05), (75, 34.84), (100, 34.31)]
    L, R, T, Bm = 58, 74, 26, 66
    pw, ph = w - L - R, h - T - Bm
    lx = lambda p: math.log2(p / 25)
    X = lambda p: L + lx(p) / 2 * pw
    y0, y1 = 33.5, 37.5
    Y = lambda v: T + (y1 - v) / (y1 - y0) * ph
    o = [svg_open(w, h, "tCV by the share of training subjects")]
    for v in (34, 35, 36, 37):
        o.append(line(L, Y(v), L + pw, Y(v)))
        o.append(text(L - 10, Y(v), str(v), 20, INK3, "end"))
    o.append(line(L, T + ph, L + pw, T + ph, AXIS, 2))
    pl = " ".join(f"{X(p):.1f},{Y(v):.1f}" for p, v in pts)
    o.append(f'<polyline points="{pl}" fill="none" stroke="{BLUE}" stroke-width="4" stroke-linejoin="round"></polyline>')
    place = {25: (14, -20, "start"), 50: (14, -20, "start"), 75: (-14, 22, "end"), 100: (14, 0, "start")}
    for p, v in pts:
        dx, dy, anc = place[p]
        o.append(circle(X(p), Y(v), 7, BLUE))
        o.append(text(X(p) + dx, Y(v) + dy, f"{v:.2f}", 19, INK2, anc, 500))
        o.append(text(X(p), T + ph + 22, f"{p} %", 20, INK3, "middle"))
    o.append(text(L + pw / 2, h - 14, "share of the 203 training subjects (log scale)", 20, INK2, "middle"))
    o.append("</svg>")
    return "".join(o)


def chart_decision(w=COL) -> str:
    rows = [("expected-metric", "decision (served)", 33.22, BLUE),
            ("weighted median,", "class mid-points", 34.53, "#84b9f3"),
            ("posterior median", "", 53.52, NEUTRAL)]
    label_w, row_h, T = 236, 66, 34
    pw = w - label_w - 70
    X = lambda v: label_w + v / 60 * pw
    n = len(rows)
    h = T + n * row_h + 56
    base_y = T + n * row_h
    o = [svg_open(w, h, "tCV of three decision rules applied to the same pooled probabilities")]
    for t in (0, 20, 40, 60):
        o.append(line(X(t), T - 6, X(t), base_y, GRID))
        o.append(text(X(t), base_y + 22, str(t), 20, INK3, "middle"))
    for i, (a, b, v, col) in enumerate(rows):
        yc = T + (i + 0.5) * row_h
        if b:
            o.append(text(label_w - 14, yc - 11, a, 20, INK, "end"))
            o.append(text(label_w - 14, yc + 12, b, 20, INK, "end"))
        else:
            o.append(text(label_w - 14, yc, a, 21, INK, "end"))
        o.append(hbar(X(0), X(v), yc, 34, col))
        o.append(text(X(v) + 10, yc, f"{v:.2f}", 21, INK, weight=600 if i == 0 else 500))
    cx = X(51.85)
    o.append(line(cx, T - 22, cx, base_y, ORANGE, 3))
    o.append(text(cx - 8, T - 20, "constant 35 s guess: 51.85", 19, INK2, "end", 500))
    o.append(line(X(0), T - 6, X(0), base_y, AXIS, 2))
    o.append(text(label_w + pw / 2, h - 12, "tCV (s), lower is better", 20, INK2, "middle"))
    o.append("</svg>")
    return "".join(o)


def chart_pool(w=COL) -> str:
    rows = [("artifact bursts", -0.054, 0.064),
            ("class-loss weight 0.25", -0.103, 0.043),
            ("learning rate 0.001", -0.127, 0.056),
            ("+ 30-s context encoder", -0.178, -0.192),
            ("training cuts 0–5 min", 0.025, -0.298),
            ("featureless nets mixed in", -0.169, -0.107)]
    label_w, row_h, T = 262, 40, 12
    xmin, xmax = -0.46, 0.13
    pw = w - label_w - 70
    X = lambda v: label_w + (v - xmin) / (xmax - xmin) * pw
    n = len(rows)
    base_y = T + n * row_h
    h = base_y + 60
    o = [svg_open(w, h, "Change of tCV for single networks and for the pool, per training change")]
    for t in (-0.4, -0.3, -0.2, -0.1, 0.0, 0.1):
        o.append(line(X(t), T, X(t), base_y, GRID))
        o.append(text(X(t), base_y + 22, f"{t:+.1f}" if t else "0", 20, INK3, "middle"))
    o.append(line(X(0), T - 4, X(0), base_y, INK2, 2))
    for i, (lab, s, p) in enumerate(rows):
        yc = T + (i + 0.5) * row_h
        col = BLUE if p < 0 else ORANGE
        o.append(text(label_w - 14, yc, lab, 21, INK, "end"))
        o.append(line(X(s), yc, X(p), yc, "#c3cad3", 4))
        o.append(f'<circle cx="{X(s):.1f}" cy="{yc:.1f}" r="7.5" fill="#ffffff" stroke="{INK2}" stroke-width="3"></circle>')
        o.append(circle(X(p), yc, 8.5, col))
        if p < s:
            o.append(text(X(p) - 16, yc, f"{p:+.2f}", 19, INK2, "end", 600))
        else:
            o.append(text(X(p) + 16, yc, f"{p:+.2f}", 19, INK2, weight=600))
    o.append(line(label_w, base_y, label_w + pw, base_y, AXIS, 2))
    o.append(text(label_w + pw / 2, h - 12, "change of tCV (s) · left = better", 20, INK2, "middle"))
    o.append("</svg>")
    return "".join(o)


def chart_bars(rows, w, xmax, ticks, label_w, title, axis_label="", row_h=38, fmt="+{:.2f}") -> str:
    """rows: (label, value, colour)."""
    T = 6
    pw = w - label_w - 78
    X = lambda v: label_w + v / xmax * pw
    n = len(rows)
    base_y = T + n * row_h
    h = base_y + (58 if axis_label else 36)
    o = [svg_open(w, h, title)]
    for t in ticks:
        o.append(line(X(t), T, X(t), base_y, GRID))
        o.append(text(X(t), base_y + 22, f"{t:g}", 20, INK3, "middle"))
    for i, (lab, v, col) in enumerate(rows):
        yc = T + (i + 0.5) * row_h
        o.append(text(label_w - 14, yc, lab, 21, INK, "end"))
        o.append(hbar(X(0), X(v), yc, 20, col, 6))
        o.append(text(X(v) + 10, yc, fmt.format(v), 19, INK2, weight=600))
    o.append(line(X(0), T, X(0), base_y, AXIS, 2))
    if axis_label:
        o.append(text(label_w + pw / 2, h - 12, axis_label, 20, INK2, "middle"))
    o.append("</svg>")
    return "".join(o)


def headband(w=236, h=236) -> str:
    cx, cy, r = w / 2, 128, 82
    o = [svg_open(w, h, "Top view of the head with the four Muse electrodes: AF7 and AF8 on the forehead, "
                        "TP9 and TP10 behind the ears, reference at Fpz")]
    o.append(f'<path d="M {cx - 18} {cy - r + 3} L {cx} {cy - r - 22} L {cx + 18} {cy - r + 3}" fill="#ffffff" stroke="{INK3}" stroke-width="3" stroke-linejoin="round"></path>')
    for sx in (-1, 1):
        o.append(f'<ellipse cx="{cx + sx * (r + 7)}" cy="{cy + 6}" rx="11" ry="26" fill="#ffffff" stroke="{INK3}" stroke-width="3"></ellipse>')
    o.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#ffffff" stroke="{INK3}" stroke-width="3"></circle>')
    # headband arc
    o.append(f'<path d="M {cx - r * 0.97} {cy + 22} A {r} {r} 0 0 1 {cx + r * 0.97} {cy + 22}" fill="none" stroke="#c9d3df" stroke-width="10" stroke-linecap="round"></path>')

    def at(deg, rad):
        a = math.radians(deg - 90)
        return cx + rad * math.cos(a), cy + rad * math.sin(a)

    fx, fy = at(0, r * 0.92)
    o.append(f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="7" fill="#ffffff" stroke="{NEUTRAL}" stroke-width="3"></circle>')
    o.append(text(fx, fy + 24, "Fpz ref", 17, INK3, "middle"))
    for name, deg, col, dx in (("AF7", -42, ORANGE, -1), ("AF8", 42, ORANGE, 1),
                               ("TP9", -112, BLUE, -1), ("TP10", 112, BLUE, 1)):
        x, y = at(deg, r * 0.96)
        o.append(circle(x, y, 11, col, ring_w=3))
        if name.startswith("AF"):
            o.append(text(x + dx * 2, y - 28, name, 20, INK, "middle", 600))
        else:
            o.append(text(x + dx * 2, y + 32, name, 20, INK, "end" if dx < 0 else "start", 600))
    o.append("</svg>")
    return "".join(o)


def qr_svg(size=210) -> str:
    data = json.loads((HERE / "qr.json").read_text())
    m = data["matrix"]
    n = len(m)
    quiet = 2
    tot = n + 2 * quiet
    d = []
    for y, row in enumerate(m):
        x = 0
        while x < n:
            if row[x]:
                x0 = x
                while x < n and row[x]:
                    x += 1
                d.append(f"M{x0 + quiet} {y + quiet}h{x - x0}v1h-{x - x0}z")
            else:
                x += 1
    return (f'<svg role="img" aria-label="QR code: {e(data["url"])}" width="{size}" height="{size}" '
            f'viewBox="0 0 {tot} {tot}" style="display:block" shape-rendering="crispEdges">'
            f'<rect width="{tot}" height="{tot}" fill="#ffffff"></rect>'
            f'<path d="{"".join(d)}" fill="{INK}"></path></svg>')


# ================================================================= method diagram (placed cards + arrows)
_marker = [0]
ARROW = "#56606c"
SW = 3


def _arrow_svg(left, top, wd, ht, path, label, head) -> str:
    style = st(position="absolute", left=f"{left}px", top=f"{top}px", width=f"{wd}px", height=f"{ht}px",
               overflow="visible", fill="none", stroke=ARROW, stroke_width=str(SW), stroke_linecap="round",
               stroke_linejoin="round")
    if head:
        _marker[0] += 1
        mid = f"dc-arrow-head-filled-{_marker[0]}"
        defs = (f'<defs><marker id="{mid}" orient="auto" markerWidth="5" markerHeight="5" refX="2" refY="2" overflow="visible">'
                f'<path d="M0 0 L4 2 L0 4 Z" fill="{ARROW}" stroke="none" style="stroke: none; fill: {ARROW}; fill: context-stroke"></path></marker></defs>')
        aria = f'role="img" aria-label="{e(label)}"'
        return (f'<svg {aria} width="{wd}" height="{ht}" viewBox="0 0 {wd} {ht}" preserveAspectRatio="none" style="{style}">'
                f'{defs}<path d="{path}" marker-end="url(#{mid})"></path></svg>')
    return (f'<svg aria-hidden="true" width="{wd}" height="{ht}" viewBox="0 0 {wd} {ht}" preserveAspectRatio="none" style="{style}">'
            f'<path d="{path}"></path></svg>')


def h_arrow(x, y, n, label="", head=True) -> str:
    h = 2 * SW if head else 0
    return _arrow_svg(x, y - 4, n, 8, f"M 0 4 L {n - h} 4", label, head)


def v_arrow(x, y, n, label="", head=True) -> str:
    h = 2 * SW if head else 0
    return _arrow_svg(x - 4, y, 8, n, f"M 4 0 L 4 {n - h}", label, head)


def card(x, y, w, h, html, kind="plain", align="center") -> str:
    bg, bd = {"plain": ("#ffffff", "#b8c3d0"), "key": (TINT, BLUE), "out": (DEEP, DEEP)}[kind]
    color = "#ffffff" if kind == "out" else INK
    return (f'<div style="{st(position="absolute", left=f"{x}px", top=f"{y}px", width=f"{w}px", height=f"{h}px", box_sizing="border-box", padding="8px 12px", display="flex", align_items="center", justify_content=align, text_align=align, background=bg, border=f"2.5px solid {bd}", border_radius="12px", font_size="21px", line_height="1.3", color=color)}">'
            f'<span>{html}</span></div>')


def method_diagram(w=SPAN2, h=430) -> str:
    _marker[0] = 0
    Y = 236
    x_in, w_in, h_in = 0, 168, 196
    x_enc, w_enc = 228, 388
    enc_h = [66, 66, 66, 66, 48]
    gap = 10
    tot = sum(enc_h) + gap * (len(enc_h) - 1)
    ys, yy = [], Y - tot / 2
    for hh in enc_h:
        ys.append(yy)
        yy += hh + gap
    centers = [round(y + hh / 2) for y, hh in zip(ys, enc_h)]
    x_seq, w_seq, h_seq = x_enc + w_enc + 54, 214, 284
    x_pool, w_pool, h_pool = x_seq + w_seq + 70, 168, 132
    x_dec = x_pool + w_pool + 54
    w_dec, h_dec = w - x_dec, 226
    grp_l, grp_r = x_enc - 20, x_seq + w_seq + 22
    trunk1 = (x_in + w_in + grp_l) // 2 - 2
    trunk2 = x_enc + w_enc + 27

    o = [f'<div style="{st(position="relative", width=f"{w}px", height=f"{h}px")}">']
    o.append(f'<div style="{st(position="absolute", left=f"{grp_l}px", top="0px", width=f"{grp_r - grp_l}px", height=f"{h - 2}px", box_sizing="border-box", border=f"2.5px dashed #8d99a8", border_radius="18px", background="#fafbfd")}"></div>')
    o.append(f'<div style="{st(position="absolute", left=f"{grp_l + 18}px", top="9px", font_size="19px", line_height="24px", font_weight="700", color=ACCENT, letter_spacing="0.05em")}">ONE NETWORK · ×24 = 4 RECIPES × 6 SEEDS</div>')
    o.append(h_arrow(x_in + w_in, Y, trunk1 - (x_in + w_in), head=False))
    o.append(v_arrow(trunk1, centers[0], centers[-1] - centers[0], head=False))
    names = ["hand-crafted features", "raw-window CNN", "Morlet-wavelet CNN", "30-s context CNN", "elapsed time"]
    for c, nm in zip(centers, names):
        o.append(h_arrow(trunk1, c, x_enc - 1 - trunk1, f"From the 5-s window to the {nm}"))
    for c in centers:
        o.append(h_arrow(x_enc + w_enc, c, trunk2 - (x_enc + w_enc), head=False))
    o.append(v_arrow(trunk2, centers[0], centers[-1] - centers[0], head=False))
    o.append(h_arrow(trunk2, Y, x_seq - 1 - trunk2, "From the encoders to the sequence model"))
    o.append(h_arrow(x_seq + w_seq, Y, x_pool - 1 - (x_seq + w_seq), "From each network's class head to the pool"))
    o.append(h_arrow(x_pool + w_pool, Y, x_dec - 1 - (x_pool + w_pool), "From the pool to the exact decision"))
    y_dec_t = Y - h_dec // 2
    y_dec_b = y_dec_t + h_dec
    o.append(v_arrow(x_dec + w_dec // 2, y_dec_b, 34, "From the decision to the answer"))
    o.append(card(x_in, Y - h_in // 2, w_in, h_in,
                  '<b>5-s window</b><br>4 channels<br>× 640 samples<br><span style="color:#424b57">raw µV,<br>every 5 s</span>'))
    sub = 'style="color:#424b57;font-size:18px"'
    enc_txt = [
        f'<b>Hand-crafted features</b> → 48<br><span {sub}>137 per window + 23 sleeper-relative</span>',
        f'<b>Raw-window CNN</b> → 32<br><span {sub}>6 derivations, dilated residual blocks</span>',
        f'<b>Morlet-wavelet CNN</b> → 32<br><span {sub}>24 wavelets, 1–45 Hz, log power</span>',
        f'<b>30-s context CNN</b> → 32<br><span {sub}>last 6 windows as one signal (18 nets)</span>',
        '<b>Elapsed time</b> → 2',
    ]
    for y, hh, t in zip(ys, enc_h, enc_txt):
        o.append(card(x_enc, round(y), w_enc, hh, t, align="left"))
    o.append(card(x_seq, Y - h_seq // 2, w_seq, h_seq,
                  '<b>GRU</b> (96 units)<br>or <b>causal<br>transformer</b><br><span style="color:#424b57">2 layers, ALiBi,<br>KV cache</span><br>'
                  '<span style="display:inline-block;margin-top:10px"><b>17-class head</b><br>P(time left)</span>'))
    o.append(card(x_pool, Y - h_pool // 2, w_pool, h_pool, '<b>Pool of 24</b><br>mean of log-<br>probabilities'))
    o.append(card(x_dec, y_dec_t, w_dec, h_dec,
                  '<b>Exact decision</b><br>the answer that minimises the <b>expected <span style="white-space:nowrap">W-bMAE</span></b> under the pooled posterior and an onset prior',
                  kind="key"))
    o.append(card(x_dec, y_dec_b + 35, w_dec, 46, '<b>seconds to N2</b>', kind="out"))
    o.append("</div>")
    return "".join(o)


# ================================================================= page
def recipe_table() -> str:
    """The four recipes. Their short names (STUDY.md section 4.2) are decoded in the column headers and the note:
    pa = post-onset windows in the auxiliary loss, t = transformer, ctx = 30-s context CNN, pe = muscle features."""
    th = st(text_align="left", vertical_align="bottom", padding="5px 8px", font_size="20px", font_weight="600",
            color=INK2, border_bottom=f"2px solid {INK}", line_height="1.2", white_space="nowrap")
    thr = th + ";text-align:right"
    td = st(padding="4px 8px", font_size="21px", border_bottom=f"1.5px solid {GRID}", color=INK,
            line_height="1.25", white_space="nowrap")
    tdr = td + ";text-align:right;font-variant-numeric:tabular-nums"
    code = 'style="color:#10161d;font-weight:700"'
    rows = [("pa", "GRU", "–", "–", "34.46 ± 0.18"),
            ("pa+ctx", "GRU", "yes", "–", "33.92 ± 0.13"),
            ("tpa+ctx", "transformer", "yes", "–", "34.12 ± 0.21"),
            ("tpe+post+ctx", "transformer", "yes", "yes", "34.19 ± 0.15")]
    o = [f'<table style="{st(border_collapse="collapse", width="100%", font_family=SANS)}"><thead><tr>'
         f'<th style="{th}">Recipe</th>'
         f'<th style="{th}">Sequence model<br>(<b {code}>t</b> = transformer)</th>'
         f'<th style="{th}">30-s context<br>CNN (<b {code}>ctx</b>)</th>'
         f'<th style="{th}">Muscle (EMG)<br>features (<b {code}>pe</b>)</th>'
         f'<th style="{thr}">tCV, one network<br>(± sd, 10 seeds)</th></tr></thead><tbody>']
    for r in rows:
        o.append(f'<tr><td style="{td};font-weight:600">{r[0]}</td><td style="{td}">{r[1]}</td><td style="{td}">{r[2]}</td>'
                 f'<td style="{td}">{r[3]}</td><td style="{tdr}">{r[4]}</td></tr>')
    o.append(f'<tr><td colspan="4" style="{td};font-weight:700;border-bottom:2px solid {INK}">S15 = pool of all 24 (4 recipes × 6 seeds)</td>'
             f'<td style="{tdr};font-weight:700;border-bottom:2px solid {INK}">33.22</td></tr>')
    o.append("</tbody></table>")
    o.append(f'<p style="{st(margin="8px 0 0", font_size="19px", line_height="1.3", color=INK2)}">'
             f'<b {code}>pa</b> = post-onset windows in the auxiliary loss (all four; <b {code}>+post</b> in tpe+post+ctx): '
             f'the first 60 windows after N2 as extra “onset reached” examples for the encoders only.</p>')
    return "".join(o)


def tile(big: str, label: str) -> str:
    return (f'<div style="{st(background=TINT, border_radius="16px", padding="20px 28px 22px", display="flex", flex_direction="column", gap="8px", min_width="0")}">'
            f'<div style="{st(font_family=DISPLAY, font_size="68px", line_height="1", font_weight="700", color=DEEP, letter_spacing="-0.02em")}">{big}</div>'
            f'<p style="{st(margin="0", font_size="23px", line_height="1.3", color="#1f2630")}">{label}</p></div>')


def row(children: str, top: int) -> str:
    return (f'<div style="{st(display="flex", gap=f"{GUT}px", margin_top=f"{top}px", align_items="flex-start")}">'
            f'{children}</div>')


def body() -> str:
    o = []
    root = st(position="relative", width=f"{W}px", height=f"{H}px", box_sizing="border-box",
              padding=f"0 {MARGIN}px 0", background="#ffffff", font_family=SANS, color=INK,
              display="flex", flex_direction="column", overflow="hidden")
    o.append(f'<div style="{root}">')
    o.append(f'<div style="{st(position="absolute", left="0px", top="0px", width=f"{W}px", height="18px", background=ACCENT)}"></div>')

    # ---------------- header
    o.append(f'<header style="{st(display="flex", justify_content="space-between", align_items="flex-start", gap="48px", padding_top="62px")}">')
    o.append(f'<div style="{st(display="flex", flex_direction="column", gap="14px", min_width="0")}">')
    o.append(f'<div style="{st(font_size="28px", line_height="1.2", font_weight="700", letter_spacing="0.005em", color=ACCENT, white_space="nowrap")}">'
             'EEG/EMG Foundation Challenge · Brain and Body Workshop at NeurIPS 2026'
             f'<span style="{st(font_weight="600", color=INK2)}"> · Track 3 · Sleep onset from a Muse headband</span></div>')
    o.append(f'<h1 style="{st(margin="0", font_family=DISPLAY, font_size="92px", line_height="1.04", font_weight="700", letter_spacing="-0.025em", color=INK, max_width="1820px")}">'
             'Predicting time to sleep onset from a consumer EEG headband</h1>')
    o.append(f'<p style="{st(margin="2px 0 0", font_size="30px", line_height="1.2", color=INK, font_weight="600")}">Volodymyr Sokhatskyi'
             f'<span style="{st(font_weight="500", color=INK2)}"> · AI/ML Researcher at SciForce · '
             f'<a href="mailto:vova.sokhatskyi@gmail.com" style="{st(color=INK2, text_decoration="none")}">vova.sokhatskyi@gmail.com</a></span></p>')
    o.append("</div>")
    o.append(f'<div style="{st(flex="none", display="flex", flex_direction="column", align_items="center", gap="8px", padding_top="2px")}">'
             f'{qr_svg(200)}<div style="{st(font_size="19px", line_height="1.3", color=INK2, text_align="center")}">Code and full study<br>(GitHub)</div></div>')
    o.append("</header>")

    # ---------------- key numbers
    o.append(f'<div style="{st(display="grid", grid_template_columns="repeat(4, minmax(0, 1fr))", gap="40px", margin_top="42px")}">')
    o.append(tile("31.59 s", f"sealed test W-bMAE of S15, our final entry: <b {B}>joint-best</b> on the final board"))
    o.append(tile("−13.9 s", f"from training on <b {B}>randomly cut streams</b> instead of uncut ones"))
    o.append(tile("−20.3 s", f"from the <b {B}>exact expected-metric decision</b> vs the posterior median"))
    o.append(tile("−0.97 s", f"from <b {B}>pooling 24 networks</b> vs their average member"))
    o.append("</div>")

    # ---------------- row C: task | method
    task = (f'<div style="{st(display="flex", gap="22px", align_items="flex-start")}">{headband()}'
            f'<div style="{st(display="flex", flex_direction="column", gap="12px", min_width="0")}">'
            f'<p style="{P}"><b {B}>Input:</b> every 5 s, the newest 5-s window from 4 dry electrodes (128 Hz, raw µV).</p>'
            f'<p style="{P}"><b {B}>Output:</b> seconds until the first N2 (stage-2 sleep) epoch, clipped to [0, 600]. Causal, no metadata.</p>'
            f'</div></div>'
            f'<p style="{P}"><b {B}>Data:</b> 540 home recordings, 203 people, one label each.</p>'
            f'<p style="{P}"><b {B}>Metric (W-bMAE):</b> absolute error averaged in four bins of time left, weighted '
            f'10 / 5 / 3 / 1: <b {B}>53 % of the score</b> is in the last 40 s.</p>'
            f'{chart_metric_weights()}'
            f'<p style="{P}"><b {B}>The twist:</b> the sealed test cut the first minutes of each recording. '
            f'Our best entry trained uncut (S6) fell from 35.20 to <b {B}>52.31</b>, the level of a constant guess.</p>'
            f'<p style="{P}"><b {B}>tCV</b>, our score: 5-fold subject-wise CV, each test recording cut by 3, 5, 7 and 10 min.</p>')
    method = (method_diagram()
              + f'<div style="{st(display="flex", gap="34px", margin_top="4px")}">'
              f'<div style="{st(width="808px", flex="none")}">{recipe_table()}</div>'
              f'<div style="{st(min_width="0")}">'
              + bullets([f'<b {B}>Random stream starts:</b> each epoch, every recording starts at a cut drawn from 0–5 min.',
                         f'<b {B}>Augmentation:</b> left/right swap, gain, ≤ 1 µV noise, channel drop (p = 0.15).',
                         f'<b {B}>Losses:</b> 17-class CE, an auxiliary CE per encoder, a metric-weighted L1 head.',
                         f'<b {B}>Weight averaging</b> over the last 25 % of epochs.'], size=22, gap=8)
              + f'<p style="{st(margin="12px 0 0", font_size="19px", line_height="1.35", color=INK2)}">11.3 M parameters · 9.6 ms per window · '
              'a retrain is bit-identical (2 h 53 min on one RTX 2080 SUPER)</p>'
              '</div></div>')
    o.append(row(section("1", "The task", task, COL, gap=16)
                 + section("2", "S15: 24 small causal networks and one exact decision", method, SPAN2, gap=20), 56))

    # ---------------- row D: ablation | cut
    side_w = SPAN2 - 930 - 44
    abl = (f'<p style="{SMALL}">Base: <b {B}>pa</b> (GRU, random cuts). One change per arm, 3 seeds; '
           f'tCV change with a 95 % interval (subject bootstrap + seed spread).</p>'
           + legend([(mk_ci(BLUE), "one network, interval excludes 0"), (mk_ci(NEUTRAL), "interval includes 0"),
                     (mk_diamond(), "3-seed pool")], size=21)
           + f'<div style="{st(display="flex", gap="44px", align_items="flex-start")}">'
           f'<div style="{st(flex="none", width="930px")}">{chart_ablation(930)}</div>'
           f'<div style="{st(display="flex", flex_direction="column", gap="10px", min_width="0", width=f"{side_w}px")}">'
           f'<p style="{st(margin="0", font_size="23px", font_weight="600", color=INK)}">Augmentation, one part removed</p>'
           f'{chart_augment(side_w)}'
           f'<p style="{st(margin="8px 0 0", font_size="23px", font_weight="600", color=INK)}">More training subjects</p>'
           f'{chart_subjects(side_w)}'
           f'<p style="{st(margin="0", font_size="22px", line_height="1.35", color="#1f2630")}">≈ 1.4 s per doubling; not flat at 203 subjects.</p>'
           f'</div></div>'
           + bullets([f'<b {B}>Regime beats architecture:</b> trained on random cuts, GRU, transformer and temporal CNN land within 0.6 s.',
                      f'<b {B}>Channel drop</b> is 3.8 of augmentation’s 6.1 s. <b {B}>Weight averaging</b> is worth 1.8 s alone, 0.4 s in a pool.'],
                     size=23, gap=6))
    cut = (legend([(mk_line(BLUE), "S15 pool, random cuts"), (mk_line(ORANGE), "S6 pool, uncut streams"),
                   (mk_line(AQUA), "one network, random cuts"), (mk_line(NEUTRAL), "constant 35 s")], size=21)
           + chart_cut_curves()
           + f'<p style="{P}">Trained on uncut streams, a model learns that <i>the first minutes are far from N2</i> '
           f'and fails when they are cut. Over 30 recipes, CV on uncut streams did not predict the cut score '
           f'(rank correlation −0.25).</p>'
           + f'<p style="{P}">A new random cut every epoch fixed it: every recipe scores 33.8–35.0 tCV, and every '
           f'cut-trained entry scored 0.95–0.96 × tCV on the sealed test.</p>')
    o.append(row(section("3", "Ablation: what each component is worth", abl, SPAN2, gap=14)
                 + section("4", "Train for the cut", cut, COL, gap=14), 58))

    # ---------------- row E: decision | pooling | reading
    dec = (chart_decision()
           + f'<p style="{P}">Same pooled probabilities, three ways to answer. The metric weighs a window in the last 40 s '
           f'about 75× one more than 5 min out, so the best answer lies far below the posterior median: the metric’s '
           f'weights are worth <b {B}>19 s</b>, the onset prior within each class <b {B}>1.3 s</b> more. '
           f'<b {B}>A plain median scores worse than a constant guess.</b></p>')
    pool = (legend([(mk_open(), "single networks (mean)"), (mk_dot(BLUE), "pool better"), (mk_dot(ORANGE), "pool worse")], size=21)
            + chart_pool()
            + f'<p style="{P}">Changes that improved every network made them <b {B}>more alike</b>: lost diversity '
            f'cancelled 72–164 % of the gain. Mixing recipes beats more seeds of one (tCV = 33.17 + 0.18 / seeds). '
            f'<b {B}>Screen changes on pools.</b></p>')
    el_rows = [("both ears lost", 15.7, BLUE), ("both forehead lost", 1.72, ORANGE), ("TP9 lost", 1.24, BLUE),
               ("TP10 lost", 1.01, BLUE), ("AF8 lost", 0.64, ORANGE), ("AF7 lost", 0.51, ORANGE)]
    bd_rows = [("beta 16–30 Hz × 2", 40.6, BLUE), ("delta 1–4 Hz × 0.5", 37.8, BLUE), ("whole signal × 2", 3.43, NEUTRAL)]
    read = (f'<p style="{st(margin="0", font_size="22px", font_weight="600", color=INK)}">Electrodes zeroed at test time: tCV cost (s)</p>'
            + chart_bars(el_rows, COL, 18, [0, 5, 10, 15], 236, "tCV cost of electrodes zeroed at test time", row_h=27, fmt="+{:g}")
            + f'<p style="{st(margin="2px 0 0", font_size="22px", font_weight="600", color=INK)}">One band rescaled at test time: tCV cost (s)</p>'
            + chart_bars(bd_rows, COL, 45, [0, 10, 20, 30, 40], 236, "tCV cost of rescaling one frequency band",
                         row_h=27, fmt="+{:g}")
            + f'<p style="{P}">The <b {B}>ear electrodes</b> carry the EEG. The networks read the <b {B}>balance between '
            f'bands</b>, not amplitude: more slow or less fast power reads as nearer N2.</p>')
    o.append(row(section("5", "The decision rule: worth 20 s", dec, COL, gap=14)
                 + section("6", "Pool for diversity", pool, COL, gap=14)
                 + section("7", "What the networks read", read, COL, gap=10), 58))

    # ---------------- footer
    o.append(f'<footer style="{st(margin_top="auto", margin_bottom="50px", padding_top="16px", border_top=f"2px solid {GRID}", display="flex", justify_content="space-between", gap="40px", font_size="19px", line_height="1.3", color=INK2, white_space="nowrap")}">'
             '<span>Data: NEMAR nm000287 v1.0.0. No external data or pretrained weights. A retrain on other hardware is expected at 31.65 ± 0.16 s.</span>'
             f'<span>DOI: <a href="https://doi.org/10.5281/zenodo.24889629" style="{st(color=INK2, text_decoration="none")}">'
             '10.5281/zenodo.24889629</a> · '
             f'ORCID: <a href="https://orcid.org/0009-0003-5984-6019" style="{st(color=INK2, text_decoration="none")}">'
             'https://orcid.org/0009-0003-5984-6019</a></span></footer>')
    o.append("</div>")
    return "".join(o)


# Static TrueType instances (SIL OFL) in poster/fonts/: Chrome embeds them as TrueType in the PDF, where the
# variable web fonts would become Type 3 fonts that some print RIPs handle badly.
LOCAL_FONTS = "\n".join(
    f"@font-face {{ font-family: '{fam}'; font-weight: {wt}; font-style: normal; "
    f"src: url('fonts/{fam.replace(' ', '')}-{wt}.ttf') format('truetype'); }}"
    for fam, wts in (("Inter", (400, 500, 600, 700)), ("Space Grotesk", (500, 600, 700))) for wt in wts)


def page_html(b: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Predicting time to sleep onset from a consumer EEG headband — poster</title>
<style>
{LOCAL_FONTS}
@page {{ size: 610mm 850mm; margin: 0; }}
html, body {{ margin: 0; padding: 0; background: #ffffff; }}
* {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
</style>
</head>
<body>
{b}
</body>
</html>
"""


def dc_html(b: str) -> str:
    props = json.dumps({"$preview": {"width": W, "height": H}})
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Sleep-onset poster</title>
<script src="./support.js"></script>
</head>
<body>
<x-dc>
<helmet>
<link rel="stylesheet" href="{FONTS}">
<style>
body{{margin:0}}
a{{color:#1757ac}}a:hover{{color:#0f4a96}}
</style>
</helmet>
{b}
</x-dc>
<script type="text/x-dc" data-dc-script data-props='{props}'>
class Component extends DCLogic {{
renderVals() {{
return {{}};
}}
}}
</script>
</body>
</html>
"""


def main() -> None:
    b = body()
    (HERE / "poster.html").write_text(page_html(b), encoding="utf-8")
    out = HERE / "canvas"
    out.mkdir(exist_ok=True)
    (out / "Main.dc.html").write_text(dc_html(b), encoding="utf-8")
    print("wrote poster/poster.html and poster/canvas/Main.dc.html")


if __name__ == "__main__":
    main()

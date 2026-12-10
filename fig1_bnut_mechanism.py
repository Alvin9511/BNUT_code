#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate Figure 1 of the BNUT paper: a network-structure diagram that
explains the BNUT mechanism.

No third-party Python packages are required. The script writes a clean vector
SVG (publication ready) and, when Chrome/Edge is available, optionally
rasterises it to PNG and/or prints it to PDF.

Usage
-----
    python fig1_bnut_mechanism.py --outdir .
    python fig1_bnut_mechanism.py --outdir . --formats svg png pdf
    python fig1_bnut_mechanism.py --outdir . --raster-width 4000

The generated figure has three panels:
    (a) Mem SNN network structure and the training / deployment data flow;
    (b) zoom-in of one BNUT synapse: bounded uniform sampling in the device
        feasible interval, with a differential conductance pair;
    (c) the mechanism chain: bounded sampling -> implicit curvature penalty
        -> flat minimum -> slower accuracy collapse under device-spread drift.
"""

from __future__ import annotations

import argparse
import html
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

# ----------------------------------------------------------------------------
# Palette and typography
# ----------------------------------------------------------------------------
INK = "#1F2937"
MUTED = "#5B6675"
PANEL_BG = "#F8FAFD"
PANEL_LINE = "#C9D4E2"
BLUE = "#2F6FB5"
BLUE_LIGHT = "#E8F1FB"
PURPLE = "#7A5BC4"
PURPLE_LIGHT = "#F0EBFA"
ORANGE = "#D97736"
ORANGE_LIGHT = "#FDF0E4"
GREEN = "#2E8B72"
GREEN_LIGHT = "#E7F5F0"
RED = "#C0504D"
GRAY_LIGHT = "#EDF1F6"
WHITE = "#FFFFFF"

W, H = 1600, 900

SVG_STYLE = """
<style>
  text { font-family: "Microsoft YaHei", "SimSun", "Noto Sans CJK SC", sans-serif; fill: #1F2937; }
  .title { font-size: 30px; font-weight: 700; fill: #16324F; }
  .subtitle { font-size: 17px; fill: #5B6675; }
  .panel-title { font-size: 21px; font-weight: 700; fill: #20456E; }
  .body { font-size: 16px; }
  .small { font-size: 14px; fill: #4B5563; }
  .tiny { font-size: 12px; fill: #6B7280; }
  .box-title { font-size: 15px; font-weight: 700; }
  .math { font-family: "Times New Roman", "SimSun", serif; font-style: italic; }
  .mono { font-family: Consolas, "Courier New", monospace; }
</style>
"""

DEFS = """
<defs>
  <marker id="arr-blue" viewBox="0 0 10 10" refX="9" refY="3" markerWidth="9" markerHeight="9" orient="auto-start-reverse">
    <path d="M 0 0 L 10 3 L 0 6 z" fill="#2F6FB5"/>
  </marker>
  <marker id="arr-purple" viewBox="0 0 10 10" refX="9" refY="3" markerWidth="9" markerHeight="9" orient="auto-start-reverse">
    <path d="M 0 0 L 10 3 L 0 6 z" fill="#7A5BC4"/>
  </marker>
  <marker id="arr-orange" viewBox="0 0 10 10" refX="9" refY="3" markerWidth="9" markerHeight="9" orient="auto-start-reverse">
    <path d="M 0 0 L 10 3 L 0 6 z" fill="#D97736"/>
  </marker>
  <marker id="arr-green" viewBox="0 0 10 10" refX="9" refY="3" markerWidth="9" markerHeight="9" orient="auto-start-reverse">
    <path d="M 0 0 L 10 3 L 0 6 z" fill="#2E8B72"/>
  </marker>
  <marker id="arr-gray" viewBox="0 0 10 10" refX="9" refY="3" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
    <path d="M 0 0 L 10 3 L 0 6 z" fill="#94A3B8"/>
  </marker>
  <linearGradient id="panel-grad" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0%" stop-color="#FFFFFF"/>
    <stop offset="100%" stop-color="#F6F9FD"/>
  </linearGradient>
</defs>
"""


# ----------------------------------------------------------------------------
# Small SVG helpers
# ----------------------------------------------------------------------------
def esc(value: str) -> str:
    return html.escape(str(value), quote=False)


def fmt(value: str) -> str:
    """Convert _{...} / ^{...} into SVG tspans and escape the rest."""
    out: list[str] = []
    i = 0
    s = str(value)
    while i < len(s):
        ch = s[i]
        if ch in "_{^" and i + 1 < len(s) and s[i + 1] == "{":
            end = s.find("}", i + 2)
            if end != -1:
                inner = s[i + 2:end]
                shift = "sub" if ch == "_" else "super"
                out.append(
                    '<tspan baseline-shift="%s" font-size="0.76em">%s</tspan>'
                    % (shift, esc(inner))
                )
                i = end + 1
                continue
        out.append(esc(ch))
        i += 1
    return "".join(out)


def txt(
    x: float,
    y: float,
    value: str,
    size: int = 16,
    fill: str = INK,
    anchor: str = "start",
    weight: str = "",
    cls: str = "",
    extra: str = "",
) -> str:
    classes = " ".join(p for p in (cls, weight) if p)
    cls_attr = f' class="{classes}"' if classes else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-size="{size}" fill="{fill}"{cls_attr} {extra}>{fmt(value)}</text>'
    )


def lines(x: float, y: float, items: list[str], leading: int = 22, **kwargs) -> str:
    return "".join(txt(x, y + i * leading, item, **kwargs) for i, item in enumerate(items))


def rect(x, y, w, h, fill=WHITE, stroke="none", rx=0, sw=1, extra="") -> str:
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>'
    )


def line(x1, y1, x2, y2, stroke=MUTED, sw=1.5, marker="", dash="", extra="") -> str:
    attrs = (
        f' x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{sw}"'
    )
    if marker:
        attrs += f' marker-end="url(#arr-{marker})"'
    if dash:
        attrs += f' stroke-dasharray="{dash}"'
    return f"<line{attrs} {extra}/>"


def path(d: str, stroke=MUTED, sw=2, fill="none", dash="", marker="") -> str:
    attrs = f'd="{d}" stroke="{stroke}" stroke-width="{sw}" fill="{fill}"'
    if dash:
        attrs += f' stroke-dasharray="{dash}"'
    if marker:
        attrs += f' marker-end="url(#arr-{marker})"'
    return f"<path {attrs}/>"


def circle(cx, cy, r, fill=WHITE, stroke=MUTED, sw=1.5) -> str:
    return (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
    )


def panel(x, y, w, h, title: str) -> str:
    parts = [
        rect(x, y, w, h, fill="url(#panel-grad)", stroke=PANEL_LINE, rx=14, sw=1.3),
        txt(x + 22, y + 32, title, size=21, fill="#20456E", weight="panel-title"),
    ]
    return "".join(parts)


# ----------------------------------------------------------------------------
# Icon helpers
# ----------------------------------------------------------------------------
def crossbar_icon(x: float, y: float, w: float, h: float, highlight: bool) -> str:
    """A small memristor crossbar matrix inside a layer block."""
    parts: list[str] = []
    cols, rows = 8, 4
    pad_x, pad_y = 14, 26
    cell_w = (w - 2 * pad_x) / cols
    cell_h = (h - pad_y - 24) / rows
    rng = random.Random(7)
    for r in range(rows):
        for c in range(cols):
            cx = x + pad_x + c * cell_w
            cy = y + pad_y + r * cell_h
            hot = highlight and rng.random() < 0.18
            fill = ORANGE if hot else "#C7D9EC"
            stroke = ORANGE if hot else "#A9C1D8"
            parts.append(rect(cx + 1, cy + 1, cell_w - 3, cell_h - 3, fill=fill, stroke=stroke, rx=1.5, sw=0.6))
    return "".join(parts)


def spike_icon(x: float, y: float, w: float, h: float) -> str:
    parts = []
    xs = [x + 16 + i * 11 for i in range(6)]
    for i, px in enumerate(xs):
        parts.append(line(px, y + 14, px, y + h - 14, stroke="#9FB3C8", sw=1.4))
        sy = y + 24 + ((i * 13) % 24)
        parts.append(line(px - 3, sy + 8, px, sy, stroke=BLUE, sw=1.8))
        parts.append(line(px, sy, px + 3, sy + 8, stroke=BLUE, sw=1.8))
    return "".join(parts)


def lif_icon(cx: float, cy: float) -> str:
    return "".join(
        [
            circle(cx, cy, 15, fill=WHITE, stroke=BLUE, sw=1.8),
            path(f"M {cx-8} {cy+6} L {cx-2} {cy+6} L {cx+1} {cy-6} L {cx+5} {cy+3} L {cx+9} {cy+3}",
                 stroke=BLUE, sw=1.6),
            line(cx - 20, cy + 20, cx + 20, cy + 20, stroke="#9FB3C8", sw=1, dash="3,3"),
        ]
    )


def readout_icon(x: float, y: float, w: float, h: float) -> str:
    heights = [22, 36, 18, 44, 28, 50]
    base = y + h - 16
    bw = 12
    gap = 7
    start = x + (w - (len(heights) * bw + (len(heights) - 1) * gap)) / 2
    parts = []
    for i, bh in enumerate(heights):
        bx = start + i * (bw + gap)
        parts.append(rect(bx, base - bh, bw, bh, fill=GREEN if i == 3 else "#A7CFC0", stroke="none", rx=2))
    parts.append(line(start - 8, base, start + len(heights) * (bw + gap), base, stroke="#9FB3C8", sw=1.2))
    return "".join(parts)


def sampler_icon(x: float, y: float, w: float, h: float) -> str:
    parts = [rect(x, y, w, h, fill=PURPLE_LIGHT, stroke=PURPLE, rx=10, sw=1.4)]
    parts.append(txt(x + w / 2, y + 20, "BNUT 采样器", size=14, fill=PURPLE, anchor="middle", weight="box-title"))
    parts.append(txt(x + w / 2, y + 39, "g ~ U(c−Δ, c+Δ)", size=13, anchor="middle", fill="#5B4B8A", cls="math"))
    return "".join(parts)


# ----------------------------------------------------------------------------
# Panel (a): network structure and data flow
# ----------------------------------------------------------------------------
def draw_panel_a() -> str:
    px, py, pw, ph = 40, 100, 1520, 310
    parts = [panel(px, py, pw, ph, "(a) 网络结构与训练 / 部署数据流")]

    cy = 258
    blocks = [
        (70, 95, "input"),
        (205, 150, "cb1"),
        (395, 85, "lif1"),
        (520, 150, "cb2"),
        (710, 85, "lif2"),
        (835, 150, "cb3"),
        (1025, 85, "lif3"),
        (1150, 170, "readout"),
    ]
    labels = {
        "input": ["脉冲输入", "x(t), T = 12"],
        "cb1": ["忆阻交叉阵列", "W₁ = g⁺ − g⁻", "784 → 256"],
        "cb2": ["忆阻交叉阵列", "W₂ = g⁺ − g⁻", "256 → 128"],
        "cb3": ["忆阻交叉阵列", "W₃ = g⁺ − g⁻", "128 → 10"],
        "lif1": ["LIF", "发放 / 复位"],
        "lif2": ["LIF", "发放 / 复位"],
        "lif3": ["LIF", "发放 / 复位"],
        "readout": ["发放率读出", "logits → 10 类"],
    }

    for x, w, kind in blocks:
        h = 100 if kind.startswith("cb") else (95 if kind == "readout" else 80)
        y = cy - h / 2
        is_cb = kind.startswith("cb")
        fill = BLUE_LIGHT if is_cb else (GREEN_LIGHT if kind == "readout" else WHITE)
        stroke = BLUE if is_cb else (GREEN if kind == "readout" else "#9FB3C8")
        parts.append(rect(x, y, w, h, fill=fill, stroke=stroke, rx=9, sw=1.5))
        if kind == "input":
            parts.append(spike_icon(x, y, w, h))
            parts.append(txt(x + w / 2, y + h + 20, "Input spikes", size=13, anchor="middle", fill=MUTED))
        elif is_cb:
            parts.append(crossbar_icon(x, y, w, h, highlight=True))
            parts.append(txt(x + w / 2, y + 17, labels[kind][0], size=14, anchor="middle", fill="#20456E", weight="box-title"))
            parts.append(txt(x + w / 2, y + h - 7, labels[kind][1], size=12, anchor="middle", fill=MUTED, cls="math"))
            parts.append(txt(x + w / 2, y + h + 20, labels[kind][2], size=12, anchor="middle", fill=MUTED))
        elif kind.startswith("lif"):
            parts.append(lif_icon(x + w / 2, y + h / 2 - 6))
            parts.append(txt(x + w / 2, y + h - 5, "LIF", size=13, anchor="middle", fill="#20456E", weight="box-title"))
        else:
            parts.append(readout_icon(x, y, w, h))
            parts.append(txt(x + w / 2, y + 20, labels[kind][0], size=14, anchor="middle", fill="#1E6B58", weight="box-title"))
            parts.append(txt(x + w / 2, y + h - 6, labels[kind][1], size=12, anchor="middle", fill=MUTED))

    # Forward arrows between blocks.
    gaps = [(165, 205), (355, 395), (480, 520), (670, 710), (795, 835), (985, 1025), (1110, 1150)]
    for a, b in gaps:
        parts.append(line(a + 3, cy, b - 4, cy, stroke=BLUE, sw=2.2, marker="blue"))

    # Sampler badges above the crossbars (training only).
    parts.append(txt(205, 146, "训练前向：逐突触独立采样（仅训练阶段）", size=13, fill=PURPLE))
    for bx in (205, 520, 835):
        parts.append(sampler_icon(bx, 156, 150, 48))
        parts.append(line(bx + 75, 204, bx + 75, 208, stroke=PURPLE, sw=1.4, dash="4,3", marker="purple"))

    # Training / deployment bands.
    parts.append(rect(70, 330, 700, 58, fill=BLUE_LIGHT, stroke="#B7D2EC", rx=10, sw=1))
    parts.append(txt(86, 353, "训练态  采样电导前向 → 替代梯度 BPTT 只更新中心点 c", size=15, fill="#1E5288"))
    parts.append(txt(86, 375, "Δ = η·(g_max − g_min)/2；g⁺、g⁻ 独立采样；物理边界钳位保公平", size=13, fill=MUTED, cls="math"))

    parts.append(rect(800, 330, 520, 58, fill=ORANGE_LIGHT, stroke="#F0C9A8", rx=10, sw=1))
    parts.append(txt(816, 353, "部署态  关闭采样，g = c* 作为初始电导", size=15, fill="#A25722"))
    parts.append(txt(816, 375, "逐器件幂律漂移 g(k) = g(0)(k+1)^(−νᵢ)；偏置不漂移", size=13, fill=MUTED, cls="math"))

    # Legend.
    lx, ly = 1345, 150
    parts.append(rect(lx, ly, 195, 238, fill=WHITE, stroke="#D8E1EC", rx=10, sw=1))
    parts.append(txt(lx + 14, ly + 25, "图例", size=15, weight="box-title", fill="#20456E"))
    legend = [
        (BLUE, "网络前向 / 替代梯度"),
        (PURPLE, "BNUT 有界采样（训练）"),
        (ORANGE, "漂移与部署阶段"),
        (GREEN, "鲁棒性与速率读出"),
    ]
    for i, (color, label) in enumerate(legend):
        yy = ly + 52 + i * 42
        parts.append(rect(lx + 16, yy - 12, 18, 14, fill=color, stroke="none", rx=3))
        parts.append(txt(lx + 44, yy, label, size=13, fill=MUTED))
    parts.append(line(lx + 14, ly + 220, lx + 181, ly + 220, stroke="#D8E1EC", sw=1))
    parts.append(txt(lx + 14, ly + 233, "无归一化层；末层发放率读出", size=11.5, fill=MUTED))
    return "".join(parts)


# ----------------------------------------------------------------------------
# Panel (b): synapse-level bounded sampling
# ----------------------------------------------------------------------------
def draw_interval_row(x0, x1, y0, y1, center, delta, label, offset_seed):
    parts = []
    parts.append(rect(x0, y0, x1 - x0, y1 - y0, fill=GRAY_LIGHT, stroke="#C9D4E2", rx=8, sw=1))
    parts.append(rect(x0 + 105, y0, 410, y1 - y0, fill=BLUE_LIGHT, stroke="none", rx=0))
    parts.append(txt(x0 + 12, (y0 + y1) / 2 + 6, label, size=17, fill="#20456E", cls="math"))

    lo, hi = center - delta, center + delta
    bar_y = (y0 + y1) / 2 - 13
    parts.append(rect(lo, bar_y, hi - lo, 26, fill=ORANGE_LIGHT, stroke=ORANGE, rx=6, sw=1.4))
    rng = random.Random(offset_seed)
    for i in range(11):
        sx = lo + 12 + (hi - lo - 24) * i / 10 + rng.uniform(-4, 4)
        parts.append(circle(sx, bar_y + 13, 3.6, fill=ORANGE, stroke=WHITE, sw=0.8))
    parts.append(line(center, y0 + 8, center, y1 - 8, stroke=PURPLE, sw=1.6, dash="5,4"))
    parts.append(txt(center, y0 - 7, "c", size=14, anchor="middle", fill=PURPLE, cls="math"))

    # Bracket marking Δ on both sides of the centre.
    by = y1 - 12
    parts.append(line(lo, by, hi, by, stroke=ORANGE, sw=1.4))
    parts.append(line(lo, by - 5, lo, by + 5, stroke=ORANGE, sw=1.4))
    parts.append(line(hi, by - 5, hi, by + 5, stroke=ORANGE, sw=1.4))
    parts.append(txt(center, by + 17, "Δ", size=14, anchor="middle", fill=ORANGE, cls="math"))
    return "".join(parts)


def draw_panel_b() -> str:
    px, py, pw, ph = 40, 430, 720, 430
    parts = [panel(px, py, pw, ph, "(b) 突触放大：器件可行域内的有界均匀采样")]

    x0, x1 = 105, 725
    parts.append(txt(x0, 505, "中心点钳位域  c ∈ [c_low, c_high]", size=13, fill="#1E5288"))
    parts.append(txt(x1, 505, "物理边界  [g_min, g_max]", size=13, anchor="end", fill=MUTED))

    parts.append(draw_interval_row(x0, x1, 525, 625, center=410, delta=70, label="g⁺", offset_seed=11))
    parts.append(draw_interval_row(x0, x1, 650, 750, center=505, delta=70, label="g⁻", offset_seed=23))

    parts.append(txt(x0, 522, "g_min", size=12, fill=MUTED, cls="math"))
    parts.append(txt(x1, 522, "g_max", size=12, anchor="end", fill=MUTED, cls="math"))
    parts.append(txt(x0 + 105, 522, "c_low", size=12, fill=MUTED, cls="math"))
    parts.append(txt(x0 + 515, 522, "c_high", size=12, anchor="end", fill=MUTED, cls="math"))

    parts.append(rect(62, 768, 676, 34, fill=GREEN_LIGHT, stroke="#BFE3D6", rx=8, sw=1))
    parts.append(txt(76, 790, "采样区间完整落在 [g_min, g_max] 内 → 越界截断率 = 0；无需 ν / 标定曲线", size=13.5, fill="#1E6B58"))

    parts.append(rect(62, 812, 676, 34, fill=WHITE, stroke="#D8E1EC", rx=8, sw=1))
    parts.append(txt(76, 834, "L = η(g_max − g_min)，Δ = L/2，w_eff = g⁺ − g⁻，c± ∈ [g_min+Δ, g_max−Δ]", size=13.5, fill="#20456E", cls="math"))
    return "".join(parts)


# ----------------------------------------------------------------------------
# Panel (c): mechanism chain
# ----------------------------------------------------------------------------
def step_box(x, y, w, h, title, icon, body_lines, accent):
    parts = [
        rect(x, y, w, h, fill=WHITE, stroke="#D5DEE9", rx=11, sw=1.2),
        rect(x, y, w, 5, fill=accent, stroke="none", rx=2.5),
        icon(x, y),
        txt(x + w / 2, y + 92, title, size=15, anchor="middle", fill=accent, weight="box-title"),
    ]
    for i, item in enumerate(body_lines):
        parts.append(txt(x + 12, y + 118 + i * 21, item, size=12.6, fill=MUTED))
    return "".join(parts)


def icon_uniform(x, y):
    bx, by, bw, bh = x + 18, y + 22, 129, 24
    parts = [rect(bx, by, bw, bh, fill=ORANGE_LIGHT, stroke=ORANGE, rx=4, sw=1)]
    for i in range(7):
        parts.append(circle(bx + 14 + i * 17, by + bh / 2, 3, fill=ORANGE, stroke="none"))
    parts.append(line(bx, by + bh + 9, bx + bw, by + bh + 9, stroke="#9FB3C8", sw=1))
    parts.append(txt(x + w_center(x), y + 70, "支撑有界", size=11.5, anchor="middle", fill=MUTED))
    return "".join(parts)


def w_center(x):
    return 82.5


def icon_curvature(x, y):
    parts = [
        path(f"M {x+20} {y+60} Q {x+60} {y+20} {x+72} {y+60}", stroke=RED, sw=2),
        path(f"M {x+82} {y+60} Q {x+118} {y+44} {x+146} {y+60}", stroke=GREEN, sw=2),
        line(x + 16, y + 63, x + 150, y + 63, stroke="#CBD5E1", sw=1),
        txt(x + 82, y + 20, "E[L] ≈ L + Δ²/3·tr(H)", size=11, anchor="middle", fill="#4B5563", cls="math"),
    ]
    return "".join(parts)


def icon_flat(x, y):
    parts = [
        path(f"M {x+18} {y+30} Q {x+82} {y+82} {x+146} {y+30}", stroke=GREEN, sw=2.4),
        line(x + 48, y + 44, x + 116, y + 44, stroke=GREEN, sw=1.2, dash="4,3"),
        circle(x + 82, y + 52, 6, fill=GREEN, stroke=WHITE, sw=1),
        txt(x + 82, y + 22, "损失近不变", size=11.5, anchor="middle", fill=MUTED),
    ]
    return "".join(parts)


def icon_drift(x, y):
    parts = [
        rect(x + 20, y + 24, 128, 44, fill=ORANGE_LIGHT, stroke="none", rx=4),
        path(f"M {x+22} {y+28} Q {x+70} {y+42} {x+146} {y+62}", stroke=ORANGE, sw=2),
        path(f"M {x+22} {y+30} Q {x+70} {y+52} {x+146} {y+66}", stroke=RED, sw=1.8, dash="5,3"),
        txt(x + 84, y + 20, "漂移散布带", size=11.5, anchor="middle", fill=MUTED),
    ]
    return "".join(parts)


def draw_panel_c() -> str:
    px, py, pw, ph = 780, 430, 780, 430
    parts = [panel(px, py, pw, ph, "(c) 机理链：有界采样 → 隐式曲率惩罚 → 漂移鲁棒")]

    xs = [805, 990, 1175, 1360]
    y, bw, bh = 500, 165, 200
    steps = [
        ("有界均匀采样", icon_uniform, ["支撑 ⊂ [g_min,g_max]", "无越界截断", "覆盖散布有效幅度"], ORANGE),
        ("隐式曲率惩罚", icon_curvature, ["E[L] ≈ L + Δ²/3 tr(H)", "方差驱动平坦化", "差分对口径"], PURPLE),
        ("平坦极小值", icon_flat, ["Δ 邻域内损失近不变", "对参数偏移不敏感", "漂移容差提升"], GREEN),
        ("部署期鲁棒", icon_drift, ["g = c*，逐器件 νᵢ 漂移", "有界采样覆盖散布带", "精度拐点更晚"], BLUE),
    ]
    for i, (title, icon, body, accent) in enumerate(steps):
        parts.append(step_box(xs[i], y, bw, bh, title, icon, body, accent))
        if i < 3:
            parts.append(line(xs[i] + bw + 2, y + 100, xs[i + 1] - 4, y + 100, stroke="#94A3B8", sw=1.8, marker="gray"))

    parts.append(rect(805, 725, 720, 105, fill="#F4F7FB", stroke="#DCE4EE", rx=10, sw=1))
    parts.append(txt(822, 754, "等方差口径下二阶项与高斯一致 → 差异来自有限支撑、中心点钳位与尾部（§V-F）", size=13.5, fill="#3F4B5B"))
    parts.append(txt(822, 782, "训练：单路干净前向 + 替代梯度；推理：零额外采样、零硬件改动", size=13.5, fill="#3F4B5B"))
    parts.append(txt(822, 810, "η 为无量纲区间比例，可跨器件量程迁移；无需重新标定 σ", size=13.5, fill="#3F4B5B"))
    return "".join(parts)


# ----------------------------------------------------------------------------
# Assemble the figure
# ----------------------------------------------------------------------------
def build_svg() -> str:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" aria-label="BNUT mechanism network diagram">',
        DEFS,
        SVG_STYLE,
        rect(0, 0, W, H, fill=WHITE),
        txt(40, 48, "BNUT 机理总览：面向忆阻脉冲神经网络的有界区间化电导训练", size=30, fill="#16324F", weight="title"),
        txt(40, 78, "Bounded Non-idealism-Unaware Training · 训练期器件粒度有界采样 → 隐式曲率惩罚 → 部署期漂移鲁棒", size=17, fill=MUTED),
        draw_panel_a(),
        draw_panel_b(),
        draw_panel_c(),
        "</svg>",
    ]
    return "\n".join(parts)


def html_wrapper(svg: str) -> str:
    return (
        '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<style>'
        '@page { size: 300mm 168.75mm; margin: 0; }'
        'html,body { margin:0; padding:0; width:100%; height:100%; overflow:hidden; background:#fff; }'
        'svg { display:block; width:100vw; height:100vh; }'
        '@media print { html,body { width:300mm; height:168.75mm; } svg { width:300mm; height:168.75mm; } }'
        '</style></head><body>' + svg + "</body></html>"
    )


def find_browser(explicit: str | None = None) -> str | None:
    candidates = []
    if explicit:
        candidates.append(explicit)
    for name in ("chrome", "google-chrome", "msedge"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    candidates.extend(
        [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        ]
    )
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return candidate
    return None


def run_browser(browser: str, html_path: Path, out_path: Path, kind: str, raster_width: int) -> bool:
    cmd = [browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run", "--no-default-browser-check"]
    if kind == "png":
        height = int(round(raster_width * H / W))
        cmd += [
            f"--window-size={raster_width},{height}",
            "--force-device-scale-factor=1",
            f"--screenshot={out_path}",
        ]
    else:
        cmd += ["--no-pdf-header-footer", f"--print-to-pdf={out_path}"]
    cmd.append(html_path.as_uri())
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and out_path.exists()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", default=str(Path(__file__).resolve().parent), help="Output directory")
    parser.add_argument("--formats", nargs="+", default=["svg", "png"], choices=["svg", "png", "pdf", "html"])
    parser.add_argument("--raster-width", type=int, default=3200, help="PNG width in pixels (default: 3200)")
    parser.add_argument("--browser", default=None, help="Explicit path to Chrome/Edge for PNG/PDF export")
    args = parser.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    stem = "fig1_bnut_mechanism"
    svg = build_svg()

    written: list[Path] = []
    svg_path = outdir / f"{stem}.svg"
    svg_path.write_text(svg, encoding="utf-8")
    written.append(svg_path)
    html_path = outdir / f"{stem}.html"
    html_path.write_text(html_wrapper(svg), encoding="utf-8")

    formats = set(args.formats)
    if "html" in formats:
        written.append(html_path)

    if formats & {"png", "pdf"}:
        browser = find_browser(args.browser)
        if browser is None:
            print("[warn] Chrome/Edge not found; only SVG/HTML written.", file=sys.stderr)
        else:
            if "png" in formats:
                png_path = outdir / f"{stem}.png"
                if run_browser(browser, html_path, png_path, "png", args.raster_width):
                    written.append(png_path)
                else:
                    print("[warn] PNG export failed.", file=sys.stderr)
            if "pdf" in formats:
                pdf_path = outdir / f"{stem}.pdf"
                if run_browser(browser, html_path, pdf_path, "pdf", args.raster_width):
                    written.append(pdf_path)
                else:
                    print("[warn] PDF export failed.", file=sys.stderr)

    for item in written:
        print(f"[ok] {item} ({item.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

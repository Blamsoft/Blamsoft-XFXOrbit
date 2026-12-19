#!/usr/bin/env python3
"""Generate the XFX Sampler panel SVGs (24 HP, one per tab) and optional preview PNGs.

Usage (from the repo root):
  XFX_REF=/path/to/xfx-ref python3 scripts/make_sampler_panel.py            # writes res/XFXSamplerPanel{0,1,2}.svg
  XFX_REF=/path/to/xfx-ref python3 scripts/make_sampler_panel.py --preview /tmp/sampler-shots
  python3 scripts/make_sampler_panel.py --layout                             # prints every coordinate as JSON

XFX_REF is a folder holding checkouts of the public Blamsoft-XFXReverb and Blamsoft-XFXWave repos
(scripts/make_panel.py reads the logo, jack and knob art from them). Needs fontTools, svgpathtools, and
(for --preview only) cairosvg.
"""
import os, sys, math, random, json, re
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
os.environ.setdefault('XFX_REF', '/tmp/xfx-ref')
sys.path.insert(0, HERE)
import make_panel as mp
from make_panel import text, text_width, place, inner_svg, CREAM, BG, DISP, DARKLINE, NUD, TER, KNOB_M, KNOB_S, PORT, TRIM
# Knob: XFX Wave's small knob (25.78 px), the next XFX knob size below the 33.45 px small knob, pointer tinted to the accent.
KNOB = os.path.join(os.environ['XFX_REF'], 'Blamsoft-XFXWave', 'res', 'XFXWaveSmallKnob.svg')
KNOB_D = 25.78
def place_knob(cx, cy):
    body = inner_svg(KNOB, cx - KNOB_D / 2, cy - KNOB_D / 2)[0]
    return body.replace('stroke: #00aab7', 'stroke: ' + ACCENT)
# Sampler accent: light violet #a78bfa (hue 255), between Tube/Wave blues (196/184) and F-35 magenta (296).
ACCENT = os.environ.get('ACCENT', '#a78bfa')
mp.ACCENT = ACCENT

HP = 24
W, H = HP * 15, 380          # 24 HP = 121.92 mm x 128.5 mm
DX = (W - 315) / 2           # shift of the centred XFX logo relative to the 21 HP Chain panel
SUB = os.environ.get('SUB', 'SAMPLER')

LOGO_DY = 0   # frame bottom at 358.8 and the wordmark unshifted, matching XFX Chain

def header_footer():
    """Header and footer art. LOGO_DY shifts the bottom wordmark; 0 matches XFX Chain."""
    from svgpathtools import parse_path
    import re as _re
    out = []
    for ln in mp.header_footer().replace('translate(52.5,0)', f'translate({52.5 + DX},0)').split('\n'):
        m = _re.search(r' (d|points)="([^"]+)"', ln)
        if m:
            if m.group(1) == 'points':
                n = [float(v) for v in _re.findall(r'-?\d+\.?\d*', m.group(2))]; y0 = min(n[1::2])
            else:
                y0 = parse_path(m.group(2)).bbox()[2]
            if y0 > 345 and LOGO_DY:
                ln = ln.replace('translate(', f'translate(0,{LOGO_DY}) translate(', 1)
        out.append(ln)
    return '\n'.join(out)

def frame():
    st = f'fill: none;stroke: {CREAM};stroke-miterlimit: 10'
    l = f'<path d="M{98.23 + DX:.2f},{358.8 + LOGO_DY:.2f}H12.33a5,5,0,0,1-5-5V24.8a5,5,0,0,1,5-5H{95.16 + DX:.2f}" style="{st}"/>'
    r = f'<path d="M{220.41 + DX:.2f},19.8H{W - 12.33:.2f}a5,5,0,0,1,5,5v{329 + LOGO_DY:.2f}a5,5,0,0,1-5,5H{215.73 + DX:.2f}" style="{st}"/>'
    return l + r

TABS = ['PLAY', 'LOOP', 'GRAIN']
KNOBS = {
    'LOOP':  [['INPUT', 'FEEDBACK', 'FADE', 'THRESHOLD', 'MIX'], ['QUANTIZE', 'BARS', 'REC MODE']],
    'PLAY':  [['MODE', 'START', 'LENGTH', 'ROOT', 'PITCH'], ['ATTACK', 'RELEASE', 'SPEED', 'GLIDE']],
    'GRAIN': [['DENSITY', 'POSITION', 'SPRAY', 'SCAN'], ['SIZE', 'SHAPE', 'DETUNE', 'SPREAD', 'BLUR']],
}
LCD = ['REC', 'PLAY', 'ODUB', 'LOAD', 'CROP', 'REV', 'SWAP']
LCD_BOX_X, LCD_BOX_W, LCD_PAD, LCD_GAP = 14.0, 332.0, 2.0, 3.0
LCD_CELL_W = (LCD_BOX_W - 2 * LCD_PAD - (len(LCD) - 1) * LCD_GAP) / len(LCD)
def lcd_x(i):
    return LCD_BOX_X + LCD_PAD + i * (LCD_CELL_W + LCD_GAP)
LCD_ON, LCD_OFF = '#ffce3a', '#c6c6c6'
MARGIN = 14
TAB_PAD = 13.31
TAB_W = text_width('GRAIN') + TAB_PAD
TAB_H, TAB_GAP, TAB_RX = 17, 4, 3
TAB_X = MARGIN
DISP_X = 66.51
DISP_Y = 52
DISP_H = 3 * TAB_H + 2 * TAB_GAP
DISPLAY = (DISP_X, DISP_Y, 275.82, DISP_H)
# The A/B tabs sit above the waveform. Their bottom stays at 50; the
# waveform starts lower so the gap is more than the old 2 px. Left tabs,
# knobs, and the frame are unchanged. Waveform bottom stays at 111.
WAVE_Y = 56.0
WAVE_H = (DISP_Y + DISP_H) - WAVE_Y
KROW = (131.06, 175.26)
KNOB_LBL_DY = 24.93
DIV1, FUNC_Y = 207.47, 214.00
FUNC_B = FUNC_Y + 26
DIV2 = 247.00
CV_LBL, CV_Y = 261.60, 279.30
AUD_LBL, AUD_Y, AUD_NUM = 307.00, 324.70, 349.60
# IN I/II, LISTEN, and OUT I/II stay put. SYNC, REC, and EOC are one group
# at the same 8 px edge gap as V/OCT, GATE, and VEL, centered between LISTEN and OUT I.
# EOC is the end-of-cycle jack. Its label is centered on the same jack.
AUD_IN_I, AUD_IN_II = 38.00, 78.00
AUD_MON = 115.70
AUD_SYNC, AUD_REC, AUD_TRIG = 163.835, 196.265, 228.695
AUD_OUT_I, AUD_OUT_II = W - 78.00, W - 38.00
SWITCH = os.path.join(ROOT, 'res', 'XFXSamplerSwitch0.svg')
# Header engine slide. Left of the XFX chevrons (x>=120.65) and above the PLAY tab (y=52).
ENG_LABEL_X, ENG_LABEL_Y = 17.0, 36.0
ENG_W, ENG_H = 52.0, 13.0
ENG_CX = ENG_LABEL_X + text_width('ENGINE') + 8.0 + ENG_W / 2
ENG_CY = 32.5
ENGINE0 = os.path.join(ROOT, 'res', 'XFXSamplerEngine0.svg')

def embed_group(fn, cx, cy):
    """Place artwork as a <g>. A nested <svg> makes nanosvg resize the whole panel."""
    s = open(fn).read()
    m = re.search(r'<svg[^>]*>', s)
    vb = re.search(r'viewBox="([^"]+)"', m.group(0)).group(1)
    w, h = [float(v) for v in vb.split()[2:4]]
    body = s[m.end():s.rfind('</svg>')]
    x, y = cx - w / 2.0, cy - h / 2.0
    return f'<g transform="translate({x:.2f},{y:.2f})">{body}</g>'

def write_engine_frames():
    """Horizontal 4-position rocker, the LISTEN switch turned on its side."""
    w, h = ENG_W, ENG_H
    inner_x, inner_y = 1.15, 1.15
    inner_w, inner_h = w - 2.3, h - 2.3
    slot = inner_w / 4.0
    for pos in range(4):
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            f'<title>XFXSamplerEngine{pos}</title>',
            f'<rect x="0.38" y="0.38" width="{w - 0.76:.2f}" height="{h - 0.76:.2f}" rx="1.5" style="fill: none;stroke: #f4f4e6;stroke-width: 0.75;stroke-miterlimit: 10"/>',
            f'<rect x="{inner_x}" y="{inner_y}" width="{inner_w:.2f}" height="{inner_h:.2f}" rx="0.6" style="fill: #414042"/>',
        ]
        x0 = inner_x + pos * slot + 1.15
        bar_w, gap = 1.15, 0.85
        y0 = inner_y + 0.7
        bh = inner_h - 1.4
        x = x0
        while x + bar_w < inner_x + (pos + 1) * slot - 0.4:
            parts.append(f'<rect x="{x:.2f}" y="{y0:.2f}" width="{bar_w}" height="{bh:.2f}" style="fill: #a78bfa"/>')
            x += bar_w + gap
        parts.append('</svg>')
        open(os.path.join(ROOT, 'res', f'XFXSamplerEngine{pos}.svg'), 'w').write('\n'.join(parts) + '\n')

def build(tab_idx, artwork=True, lit=('PLAY',)):
    tab = TABS[tab_idx]
    e = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
         f'<title>XFX Sampler - {tab} tab</title>',
         f'<rect width="{W}" height="{H}" style="fill: {BG}"/>', frame(), header_footer()]
    e.append(text(SUB, W / 2, 43.35, font=TER, fill=ACCENT, track=2.6))
    e.append(text('ENGINE', ENG_LABEL_X, ENG_LABEL_Y, anchor='start'))
    e.append(embed_group(ENGINE0, ENG_CX, ENG_CY))
    for i, t in enumerate(TABS):
        y = DISP_Y + i * (TAB_H + TAB_GAP)
        act = i == tab_idx
        e.append(f'<rect x="{TAB_X:.2f}" y="{y:.2f}" width="{TAB_W:.2f}" height="{TAB_H}" rx="{TAB_RX}" style="fill: {ACCENT if act else DISP};stroke: {CREAM};stroke-miterlimit: 10"/>')
        e.append(text(t, TAB_X + TAB_W / 2, y + TAB_H / 2 + 3.5, fill=BG if act else CREAM))
    dx, dw = DISP_X, 275.82
    e.append(f'<rect x="{dx}" y="{WAVE_Y:.2f}" width="{dw}" height="{WAVE_H:.2f}" rx="4" style="fill: {DISP};stroke: {CREAM};stroke-miterlimit: 10"/>')
    pitch = 64
    for row, cy in zip(KNOBS[tab], KROW):
        n = len(row)
        for c, lab in enumerate(row):
            cx = W / 2 + (c - (n - 1) / 2) * pitch
            if artwork:
                e.append(place_knob(cx, cy))
            e.append(text(lab, cx, cy + KNOB_LBL_DY))
    e.append(f'<line x1="16" y1="{DIV1}" x2="{W - 16}" y2="{DIV1}" style="fill: none;stroke: {DARKLINE};stroke-miterlimit: 10"/>')
    bx, by, bw, bh = 14, FUNC_Y, W - 28, 26
    e.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="4" style="fill: {DISP};stroke: {CREAM};stroke-miterlimit: 10"/>')
    e.append(f'<line x1="16" y1="{DIV2}" x2="{W - 16}" y2="{DIV2}" style="fill: none;stroke: {DARKLINE};stroke-miterlimit: 10"/>')
    # A then B, same size and y, right edge flush with the display.
    ab_y, ab_h, ab_w, ab_gap = 35.0, 15.0, 22.0, 4.0
    ab_x0 = DISP_X + 275.82 - (2 * ab_w + ab_gap)
    for i, lab in enumerate(('A', 'B')):
        x = ab_x0 + i * (ab_w + ab_gap)
        on = i == 0
        e.append(f'<rect x="{x:.2f}" y="{ab_y:.2f}" width="{ab_w:.2f}" height="{ab_h:.2f}" rx="3" style="fill: {ACCENT if on else DISP};stroke: {CREAM};stroke-miterlimit: 10"/>')
        e.append(text(lab, x + ab_w / 2, ab_y + ab_h / 2 + 3.5, fill=BG if on else CREAM, size=10))
    line = f'fill: none;stroke: {CREAM};stroke-miterlimit: 10'
    # Performance jacks share one edge gap. Each CV jack and its trim is a unit,
    # with a wider gap between those units, and a still wider gap before CV 1.
    jacks = [('V/OCT', 34.73, None), ('GATE', 67.16, None), ('VEL', 99.59, 127.59),
             ('CV 1', 177.81, 205.81), ('CV 2', 240.03, 268.03), ('CV 3', 302.24, 330.24)]
    for lab, x, trim in jacks:
        if trim is not None:
            e.append(f'<line x1="{x + 8:.2f}" y1="{CV_Y}" x2="{trim - 4:.2f}" y2="{CV_Y}" style="{line}"/>')
        e.append(text(lab, x, CV_LBL))
        if artwork:
            e.append(place(PORT, x, CV_Y))
            if trim is not None:
                e.append(place(TRIM, trim, CV_Y))
    e.append(text('IN', 58, AUD_LBL)); e.append(text('OUT', W - 58, AUD_LBL))
    e.append(text('LISTEN', AUD_MON, AUD_LBL))
    for lab, x in (('I', AUD_IN_I), ('II', AUD_IN_II), ('I', AUD_OUT_I), ('II', AUD_OUT_II)):
        if artwork:
            e.append(place(PORT, x, AUD_Y))
        e.append(text(lab, x, AUD_NUM))
    for lab, x in (('SYNC', AUD_SYNC), ('REC', AUD_REC), ('EOC', AUD_TRIG)):
        e.append(text(lab, x, AUD_LBL))
        if artwork:
            e.append(place(PORT, x, AUD_Y))
    if artwork:
        e.append(place(SWITCH, AUD_MON, AUD_Y))
    e.append('</svg>')
    return '\n'.join(e)

def spacing_problems(tab_idx):
    """Bounding boxes for knobs, labels, jacks, and the LCD strip. 0 overlaps, nothing closer than 1 px."""
    import itertools
    tab = TABS[tab_idx]
    boxes = []
    problems_pitch = []
    pw, ph = inner_svg(PORT, 0, 0)[1:]
    tw, th = inner_svg(TRIM, 0, 0)[1:]
    def add(name, box):
        boxes.append((name, box))
    def label_box(lab, x, y):
        lw = text_width(lab)
        add('label ' + lab, (x - lw / 2, y - 7, x + lw / 2, y))
    def jack_box(name, x, y):
        add('jack ' + name, (x - pw / 2, y - ph / 2, x + pw / 2, y + ph / 2))
    for row, cy in zip(KNOBS[tab], KROW):
        n = len(row)
        xs = []
        for c, lab in enumerate(row):
            cx = W / 2 + (c - (n - 1) / 2) * 64
            xs.append(cx)
            add('knob ' + lab, (cx - KNOB_D / 2, cy - KNOB_D / 2, cx + KNOB_D / 2, cy + KNOB_D / 2))
            label_box(lab, cx, cy + KNOB_LBL_DY)
        steps = [round(b - a, 3) for a, b in zip(xs, xs[1:])]
        if steps and set(steps) != {64.0}:
            problems_pitch.append(tab)
    for i, lab in enumerate(LCD):
        x = lcd_x(i)
        add('cell ' + lab, (x, FUNC_Y + 4, x + LCD_CELL_W, FUNC_Y + 22))
    if abs(LCD_PAD - 2.0) > 0.01 or abs(LCD_GAP - 3.0) > 0.01:
        problems_pitch.append('lcd pad')
    if abs(lcd_x(0) - (LCD_BOX_X + LCD_PAD)) > 0.01:
        problems_pitch.append('lcd left pad')
    if abs((lcd_x(len(LCD) - 1) + LCD_CELL_W) - (LCD_BOX_X + LCD_BOX_W - LCD_PAD)) > 0.05:
        problems_pitch.append('lcd right pad')
    # A/B above the display. Subtitle and logo stay clear of them.
    sw = text_width('SAMPLER', TER, 2.6)
    add('subtitle', (W / 2 - sw / 2, 43.35 - 7, W / 2 + sw / 2, 43.35))
    # Measured chevrons + XFX mark. The old full-width stand-in hid the header switch.
    add('logo', (120.65, 7.89, 214.56, 32.83))
    eng_w = text_width('ENGINE')
    add('label ENGINE', (ENG_LABEL_X, ENG_LABEL_Y - 7, ENG_LABEL_X + eng_w, ENG_LABEL_Y))
    add('switch ENGINE', (ENG_CX - ENG_W / 2, ENG_CY - ENG_H / 2, ENG_CX + ENG_W / 2, ENG_CY + ENG_H / 2))
    add('display', (DISP_X, WAVE_Y, DISP_X + 275.82, WAVE_Y + WAVE_H))
    ab_x0 = DISP_X + 275.82 - (2 * 22.0 + 4.0)
    for i, lab in enumerate(('A', 'B')):
        x = ab_x0 + i * (22.0 + 4.0)
        add('bank ' + lab, (x, 35.0, x + 22.0, 50.0))
    upper = [('V/OCT', 34.73, None), ('GATE', 67.16, None), ('VEL', 99.59, 127.59),
             ('CV 1', 177.81, 205.81), ('CV 2', 240.03, 268.03), ('CV 3', 302.24, 330.24)]
    # Frame stroke, so labels and trims keep a 1 px gap from the border.
    add('frame left', (12.33, 24.8, 12.83, 358.8))
    add('frame right', (347.17, 19.8, 347.67, 358.8))
    for lab, x, trim in upper:
        label_box(lab, x, CV_LBL)
        jack_box(lab, x, CV_Y)
        if trim is not None:
            add('trim ' + lab, (trim - tw / 2, CV_Y - th / 2, trim + tw / 2, CV_Y + th / 2))
    sw, sh = inner_svg(SWITCH, 0, 0)[1:]
    label_box('IN', 58, AUD_LBL)
    label_box('OUT', W - 58, AUD_LBL)
    label_box('LISTEN', AUD_MON, AUD_LBL)
    add('switch LISTEN', (AUD_MON - sw / 2, AUD_Y - sh / 2, AUD_MON + sw / 2, AUD_Y + sh / 2))
    for lab, x in (('IN I', AUD_IN_I), ('IN II', AUD_IN_II), ('SYNC', AUD_SYNC), ('REC', AUD_REC), ('TRIG', AUD_TRIG), ('OUT I', AUD_OUT_I), ('OUT II', AUD_OUT_II)):
        jack_box(lab, x, AUD_Y)
    for lab, x in (('I', AUD_IN_I), ('II', AUD_IN_II), ('I-out', AUD_OUT_I), ('II-out', AUD_OUT_II)):
        label_box(lab, x, AUD_NUM)
    for lab, x in (('SYNC', AUD_SYNC), ('REC', AUD_REC), ('EOC', AUD_TRIG)):
        label_box(lab, x, AUD_LBL)
    problems = ['knob pitch is not 64 on ' + t for t in problems_pitch]
    for a, b in itertools.combinations(boxes, 2):
        ax0, ay0, ax1, ay1 = a[1]
        bx0, by0, bx1, by1 = b[1]
        dx = max(bx0 - ax1, ax0 - bx1, 0.0)
        dy = max(by0 - ay1, ay0 - by1, 0.0)
        if dx == 0.0 and dy == 0.0:
            problems.append('OVERLAP %s | %s' % (a[0], b[0]))
        elif math.hypot(dx, dy) < 1.0:
            problems.append('TOUCH %.2f %s | %s' % (math.hypot(dx, dy), a[0], b[0]))
    if abs((358.8 + LOGO_DY) - 358.8) > 0.01:
        problems.append('frame bottom is not 358.8')
    ab_bottom = 35.0 + 15.0
    gap = WAVE_Y - ab_bottom
    if gap < 4.0:
        problems.append('waveform-to-tab gap is only %.2f px' % gap)
    return problems

if __name__ == '__main__':
    out = os.path.join(ROOT, 'res')
    os.makedirs(out, exist_ok=True)
    bad = 0
    write_engine_frames()
    for i, t in enumerate(TABS):
        fn = f'{out}/XFXSamplerPanel{i}.svg'
        open(fn, 'w').write(build(i, artwork=False))
        problems = spacing_problems(i)
        bad += len(problems)
        print(fn, 'problems', len(problems))
        for p in problems:
            print('  ', p)
    pw, tw = 24.43, 20.0
    def edge(a_right, b_left):
        return round(b_left - a_right, 2)
    voct, gate, vel = 34.73, 67.16, 99.59
    vel_t, cv = 127.59, [(177.81, 205.81), (240.03, 268.03), (302.24, 330.24)]
    perf = [edge(voct + pw / 2, gate - pw / 2), edge(gate + pw / 2, vel - pw / 2)]
    vel_trim = edge(vel + pw / 2, vel_t - tw / 2)
    group = edge(vel_t + tw / 2, cv[0][0] - pw / 2)
    pairs = [edge(cv[i][1] + tw / 2, cv[i + 1][0] - pw / 2) for i in range(2)]
    own = [edge(j + pw / 2, t - tw / 2) for j, t in [(vel, vel_t)] + cv]
    label_left = round(voct - text_width('V/OCT') / 2, 2)
    trim_right = round(cv[-1][1] + tw / 2, 2)
    left_m = round(label_left - 12.83, 2)
    right_m = round(347.17 - trim_right, 2)
    print('V/OCT|GATE edge %.2f px; GATE|VEL edge %.2f px' % tuple(perf))
    print('jack-to-own-trim edges %s px' % own)
    print('CV pair edges %s px; performance-to-CV edge %.2f px' % (pairs, group))
    print('left margin %.2f px; right margin %.2f px; play row 2 pitch 64 px' % (left_m, right_m))
    ab_bottom = 35.0 + 15.0
    print('A/B bottom %.2f waveform top %.2f gap %.2f px (was 2.00)' % (ab_bottom, WAVE_Y, WAVE_Y - ab_bottom))
    eoc_w = text_width('EOC')
    print('EOC label center (%.3f, %.2f) same y as SYNC/REC %.2f font size 10 width %.2f box x %.2f..%.2f y %.2f..%.2f' % (
        AUD_TRIG, AUD_LBL, AUD_LBL, eoc_w, AUD_TRIG - eoc_w / 2, AUD_TRIG + eoc_w / 2, AUD_LBL - 7, AUD_LBL))
    def knob_at(tab, lab):
        rows = KNOBS[tab]
        for ri, row in enumerate(rows):
            if lab not in row:
                continue
            c = row.index(lab)
            n = len(row)
            cx = W / 2 + (c - (n - 1) / 2) * 64
            cy = KROW[ri]
            return cx, cy
        return None
    print('PLAY MODE', knob_at('PLAY', 'MODE'))
    print('GRAIN DENSITY', knob_at('GRAIN', 'DENSITY'))
    print('ENGINE switch center', round(ENG_CX, 2), ENG_CY)
    print('LCD cells %d width %.4f gap %.2f pad %.2f' % (len(LCD), LCD_CELL_W, LCD_GAP, LCD_PAD))
    for i, lab in enumerate(LCD):
        x = lcd_x(i)
        print('LCD %s x %.4f..%.4f' % (lab, x, x + LCD_CELL_W))
    print('GRAIN SIZE', knob_at('GRAIN', 'SIZE'))
    sw = inner_svg(SWITCH, 0, 0)[1]
    def body_edge(a_c, a_w, b_c, b_w):
        return round((b_c - b_w / 2) - (a_c + a_w / 2), 2)
    audio = [
        ('IN I', AUD_IN_I, pw), ('IN II', AUD_IN_II, pw), ('LISTEN', AUD_MON, sw),
        ('SYNC', AUD_SYNC, pw), ('REC', AUD_REC, pw), ('TRIG', AUD_TRIG, pw),
        ('OUT I', AUD_OUT_I, pw), ('OUT II', AUD_OUT_II, pw),
    ]
    audio_edges = [body_edge(audio[i][1], audio[i][2], audio[i + 1][1], audio[i + 1][2]) for i in range(len(audio) - 1)]
    names = ['%s|%s' % (audio[i][0], audio[i + 1][0]) for i in range(len(audio) - 1)]
    for name, gap in zip(names, audio_edges):
        print('audio edge %s %.2f px' % (name, gap))
    label_centers = [('IN', 58.0), ('LISTEN', AUD_MON), ('SYNC', AUD_SYNC), ('REC', AUD_REC), ('EOC', AUD_TRIG), ('OUT', float(W) - 58.0)]
    label_gaps = []
    for i in range(len(label_centers) - 1):
        a, ac = label_centers[i]
        b, bc = label_centers[i + 1]
        gap = (bc - text_width(b) / 2) - (ac + text_width(a) / 2)
        label_gaps.append(gap)
        print('label %s|%s %.2f px' % (a, b, gap))
    print('minimum label gap %.2f px' % min(label_gaps))
    if min(label_gaps) < 6.0:
        print('a label gap is under 6 px')
        bad += 1
    # audio_edges: 0 IN pair, 1 IN II|LISTEN, 2 LISTEN|SYNC, 3 SYNC|REC, 4 REC|TRIG, 5 TRIG|OUT I, 6 OUT pair
    if abs(audio_edges[3] - audio_edges[4]) > 0.05 or abs(audio_edges[3] - 8.0) > 0.05:
        print('SYNC, REC, and TRIG are not grouped at 8 px')
        bad += 1
    if abs(audio_edges[2] - audio_edges[5]) > 0.05:
        print('LISTEN|SYNC and TRIG|OUT I gaps differ')
        bad += 1
    if min(audio_edges) < 1.0:
        print('a jack or rocker gap touches')
        bad += 1
    if audio_edges[0] != audio_edges[-1]:
        print('IN pair and OUT pair gaps differ')
        bad += 1
    if perf[0] != perf[1] or min(pairs) < 8 or group < min(pairs) + 10 or abs(left_m - right_m) > 0.2:
        print('group spacing is uneven')
        bad += 1
    if bad:
        raise SystemExit(1)

"""build_deck.py: builds the course presentation template from an outline (format: references/outline-format.md).

    python build_deck.py presentation/outline.md presentation/deck.pptx

White 16:9 slides in Arial: a title slide with the project name and the members, a large title on every slide,
bullets at 28 pt, pictures, videos, tables, formulas, input-to-output diagrams and loops, speaker notes, slide
numbers. Prints what it put on every slide and warns about missing files, long titles, too much text, and
pictures that had to be shrunk (their text shrinks with them: redraw them at the size printed).
"""
import io
import math
import os
import re
import sys

from lxml import etree
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slidefig import CONTENT, GAP, GRID_GAP, LABEL_H, SLIDE_H, SLIDE_W, TEXT_W, TITLE_BOX  # noqa: E402

FONT = "Arial"
DARK, GREY, WHITE = RGBColor(0x22, 0x22, 0x22), RGBColor(0x59, 0x59, 0x59), RGBColor(0xFF, 0xFF, 0xFF)
ACCENT, LIGHT, PALE = RGBColor(0x00, 0x72, 0xB2), RGBColor(0xDD, 0xEB, 0xF6), RGBColor(0xEE, 0xEE, 0xEE)
ARROW = RGBColor(0x6E, 0x6E, 0x6E)
TITLE_PT, MIN_TITLE_PT, BULLET_PT, SUB_PT, BOX_PT, LABEL_PT, TABLE_PT, MATH_PT = 36, 28, 28, 24, 20, 20, 20, 32
ITEMS = ["motivation", "problem", "input-output", "sota", "representation", "design-space", "mapping",
         "objectives", "inverse-design", "results", "comparison", "conclusions", "future-work"]
KEYS = {"items", "seconds", "figure", "video", "math", "text", "table", "flow", "loop", "pseudocode", "notes"}
BLOCKS = ("text", "table", "flow", "loop", "pseudocode", "notes")
KEYWORDS = re.compile(r"\b(for each|for|while|repeat|until|if|then|else|return|do|end|break|Input|Output|"
                      r"function|procedure)\b")
WARN = []


def warn(msg):
    WARN.append(msg)
    print("  WARN " + msg)


# ---------------------------------------------------------------------------------------------- the outline

def parse(path):
    lines = open(path, encoding="utf-8-sig").read().splitlines()
    meta, slides, i = {}, [], 0
    if lines and lines[0].strip() == "---":
        i = 1
        while i < len(lines) and lines[i].strip() != "---":
            m = re.match(r"\s*([A-Za-z_]+)\s*:\s*(.*)$", lines[i])
            if m:
                meta[m.group(1).lower()] = m.group(2).strip()
            i += 1
        i += 1
    backup, cur, block = False, None, None
    for n in range(i, len(lines)):
        ln = lines[n]
        if re.match(r"^#\s+backup\s*$", ln, re.I):
            backup, cur, block = True, None, None
            continue
        if ln.startswith("## "):
            cur = dict(title=ln[3:].strip(), backup=backup, items=[], seconds=None, media=[], math=[], text=[],
                       table=[], flow=[], loop=[], pseudo=[], notes=[], line=n + 1)
            slides.append(cur)
            block = None
            continue
        if ln.startswith("# ") or cur is None:
            continue
        m = re.match(r"^([a-z]+):\s*(.*)$", ln)
        if m and m.group(1) in KEYS:
            key, val = m.group(1), m.group(2).strip()
            block = key if key in BLOCKS else None
            if key == "items":
                cur["items"] = [t.strip().lower() for t in val.split(",") if t.strip()]
                for t in cur["items"]:
                    if t not in ITEMS:
                        warn(f"line {n + 1}: unknown item tag {t!r} (tags: {', '.join(ITEMS)})")
            elif key == "seconds":
                try:
                    cur["seconds"] = float(val)
                except ValueError:
                    warn(f"line {n + 1}: seconds is not a number: {val!r}")
            elif key == "figure":
                p, _, lab = val.partition("|")
                cur["media"].append(dict(kind="figure", path=p.strip(), label=lab.strip()))
            elif key == "video":
                p, _, poster = val.partition("|")
                cur["media"].append(dict(kind="video", path=p.strip(), poster=poster.strip(), label=""))
            elif key == "math":
                cur["math"].append(val)
            elif key == "notes" and val:
                cur["notes"].append(val)
            continue
        if block == "notes":
            cur["notes"].append(ln)
            continue
        if not ln.strip():
            continue
        if block == "pseudocode":
            cur["pseudo"].append(ln.rstrip().expandtabs(4))
            continue
        if block in ("text", "flow", "loop"):
            mm = re.match(r"^(\s*)[-*]\s+(.*)$", ln)
            if mm:
                content = mm.group(2).strip()
                if block == "text":
                    cur["text"].append((1 if len(mm.group(1).expandtabs(4)) >= 2 else 0, content))
                elif block == "loop":
                    cur["loop"].append(content)
                else:
                    k, _, v = content.partition(":")
                    if k.strip().lower() in ("in", "box", "out") and v.strip():
                        cur["flow"].append((k.strip().lower(), v.strip()))
                    else:
                        warn(f"line {n + 1}: a flow line is '- in: ...', '- box: ...' or '- out: ...': {ln.strip()!r}")
                continue
        if block == "table" and ln.strip().startswith("|"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if not all(re.match(r"^:?-{2,}:?$", c) for c in cells if c):
                cur["table"].append(cells)
            continue
        warn(f"line {n + 1}: not understood, ignored: {ln.strip()[:60]!r}")
    return meta, slides


# ---------------------------------------------------------------------------------------------- text helpers

_FONTS = {}


def _font_file(bold):
    names = (["arialbd.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf"] if bold
             else ["arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"])
    dirs = [r"C:\Windows\Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts",
            "/usr/share/fonts/truetype/msttcorefonts", "/usr/share/fonts/truetype/liberation",
            "/usr/share/fonts/liberation-sans"]
    for d in dirs:
        for f in names:
            if os.path.exists(os.path.join(d, f)):
                return os.path.join(d, f)
    try:
        import matplotlib
        f = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf",
                         "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        return f if os.path.exists(f) else None
    except ImportError:
        return None


def width_in(text, pt, bold=False):
    """Width of a line of text in inches (Arial metrics when the font is installed)."""
    key = (round(pt * 4), bold)
    if key not in _FONTS:
        f = _font_file(bold)
        _FONTS[key] = ImageFont.truetype(f, key[0]) if f else None
    font = _FONTS[key]
    if font is None:
        return len(text) * pt * (0.57 if bold else 0.52) / 72
    return font.getlength(text) / (4 * 72)


def n_lines(text, pt, w, bold=False):
    lines, cur = 1, ""
    for word in plain(text).split():
        c = (cur + " " + word).strip()
        if width_in(c, pt, bold) > w and cur:
            lines, cur = lines + 1, word
        else:
            cur = c
    return lines


def plain(text):
    return text.replace("**", "")


def add_runs(p, text, pt, color=DARK, bold=False):
    for part in re.split(r"(\*\*[^*]+\*\*)", text):
        if not part:
            continue
        b = part.startswith("**") and part.endswith("**") and len(part) > 4
        r = p.add_run()
        r.text = part[2:-2] if b else part
        r.font.name, r.font.size, r.font.bold = FONT, Pt(pt), bold or b
        r.font.color.rgb = color


def textbox(s, x, y, w, h, anchor=MSO_ANCHOR.TOP, name=None):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap, tf.auto_size, tf.vertical_anchor = True, MSO_AUTO_SIZE.NONE, anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    return tf


def bullets(s, area, items, anchor):
    x, y, w, h = area
    size = BULLET_PT
    while True:
        need = sum(n_lines(t, size if lv == 0 else SUB_PT, w - 0.45 - 0.35 * lv) * (size if lv == 0 else SUB_PT) * 1.2 / 72
                   + 0.17 for lv, t in items)
        if need <= h or size <= 24:
            break
        size -= 2
    if need > h:
        warn(f"bullets need {need:.1f} in but have {h:.1f} in: cut words")
    tf = textbox(s, x, y, w, h, anchor)
    for k, (lv, t) in enumerate(items):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.space_after = Pt(12)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Inches(0.4 + 0.35 * lv)))
        pPr.set("indent", str(-Inches(0.4)))
        bc = etree.SubElement(pPr, qn("a:buClr"))
        etree.SubElement(bc, qn("a:srgbClr")).set("val", "0072B2")
        etree.SubElement(pPr, qn("a:buFont")).set("typeface", FONT)
        etree.SubElement(pPr, qn("a:buChar")).set("char", "\u2022" if lv == 0 else "\u2013")
        add_runs(p, t, size if lv == 0 else SUB_PT)


def title(s, text):
    x, y, w, h = TITLE_BOX
    pt = TITLE_PT
    while width_in(text, pt, True) > w - 0.15 and pt > MIN_TITLE_PT:
        pt -= 2
    if width_in(text, pt, True) > w - 0.15:
        warn(f"title wraps to two lines even at {pt} pt: shorten it ({len(text)} characters)")
    elif pt < TITLE_PT:
        print(f"  note: title set at {pt} pt to fit one line")
    tf = textbox(s, x, y, w, h, MSO_ANCHOR.MIDDLE, name="Title")
    add_runs(tf.paragraphs[0], text, pt, DARK, True)


def number(s, n):
    tf = textbox(s, SLIDE_W - 1.3, SLIDE_H - 0.55, 0.85, 0.4, MSO_ANCHOR.MIDDLE, name="Slide Number")
    tf.paragraphs[0].alignment = PP_ALIGN.RIGHT
    add_runs(tf.paragraphs[0], str(n), 16, GREY)


# ---------------------------------------------------------------------------------------------- diagrams

def box(s, x, y, w, h, text, fill, color, bold=False, pt=BOX_PT):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.12
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap, tf.auto_size, tf.vertical_anchor = True, MSO_AUTO_SIZE.NONE, MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.1)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    add_runs(p, text, pt, color, bold)
    return shp


def arrow(s, x1, y1, x2, y2):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = ARROW
    c.line.width = Pt(2.5)
    t = etree.SubElement(c.line._get_or_add_ln(), qn("a:tailEnd"))
    t.set("type", "triangle")
    t.set("w", "med")
    t.set("len", "med")


def box_pt(texts, w, h, sizes=(BOX_PT, 18)):
    """Largest of the sizes at which every text fits a box of w x h inches."""
    for pt in sizes:
        if all(n_lines(t, pt, w - 0.25, True) * pt * 1.2 / 72 + 0.12 <= h for t in texts):
            return pt
    warn("diagram text does not fit its boxes: keep each box to about five words")
    return 18


def flow_height(flow, compact):
    rows = max(1, sum(k == "in" for k, _ in flow), sum(k == "out" for k, _ in flow))
    return rows * (0.85 if compact else 1.2) + (rows - 1) * 0.22


def draw_flow(s, area, flow, roomy=False):
    x, y, w, h = area
    ins = [t for k, t in flow if k == "in"]
    outs = [t for k, t in flow if k == "out"]
    cols = ([("in", ins)] if ins else []) + [("box", [t]) for k, t in flow if k == "box"] + ([("out", outs)] if outs else [])
    n, ag = len(cols), 0.55
    cw = (w - (n - 1) * ag) / n
    rows = max(len(c) for _, c in cols)
    bh = min(1.2 if roomy else 1.05, (h - (rows - 1) * 0.22) / rows)
    pt = box_pt([t for _, c in cols for t in c], cw, bh, (24, 20, 18) if roomy else (BOX_PT, 18))
    placed = []
    for ci, (kind, texts) in enumerate(cols):
        cx = x + ci * (cw + ag)
        colh = len(texts) * bh + (len(texts) - 1) * 0.22
        cy0 = y + (h - colh) / 2
        col = []
        for ti, t in enumerate(texts):
            by = cy0 + ti * (bh + 0.22)
            if kind == "box":
                box(s, cx, by, cw, bh, t, ACCENT, WHITE, True, pt)
            else:
                box(s, cx, by, cw, bh, t, PALE, DARK, False, pt)
            col.append((cx, by + bh / 2))
        placed.append(col)
    for a, b in zip(placed, placed[1:]):
        pairs = list(zip(a, b)) if len(a) > 1 and len(b) > 1 else [(p, q) for p in a for q in b]
        for (x1, y1), (x2, y2) in pairs:
            arrow(s, x1 + cw + 0.04, y1, x2 - 0.04, y2)


def draw_loop(s, area, steps):
    x, y, w, h = area
    n = len(steps)
    if not 3 <= n <= 6:
        warn(f"a loop has 3 to 5 steps; this one has {n}")
    bw, bh = min(3.2, w * 0.42), min(1.15, h * 0.25)
    pt = box_pt(steps, bw, bh, (24, 20, 18) if bw > 2.9 else (BOX_PT, 18))
    cx, cy, rx, ry = x + w / 2, y + h / 2, (w - bw) / 2, (h - bh) / 2
    cs = [(cx + rx * math.cos(-math.pi / 2 + 2 * math.pi * k / n), cy + ry * math.sin(-math.pi / 2 + 2 * math.pi * k / n))
          for k in range(n)]
    for k, (px, py) in enumerate(cs):
        box(s, px - bw / 2, py - bh / 2, bw, bh, steps[k], ACCENT if k == 0 else LIGHT, WHITE if k == 0 else DARK, k == 0, pt)

    def edge(px, py, dx, dy):
        t = min(((bw / 2 + 0.07) / abs(dx)) if dx else 1e9, ((bh / 2 + 0.07) / abs(dy)) if dy else 1e9)
        return px + t * dx, py + t * dy
    for k in range(n):
        (ax_, ay), (bx, by) = cs[k], cs[(k + 1) % n]
        arrow(s, *edge(ax_, ay, bx - ax_, by - ay), *edge(bx, by, ax_ - bx, ay - by))


def draw_pseudo(s, area, lines, where):
    """High-level pseudocode on a pale panel: keywords bold, two spaces of indentation per level."""
    x, y, w, h = area
    ind = min(len(t) - len(t.lstrip(" ")) for t in lines)
    rows = [((len(t) - len(t.lstrip(" ")) - ind) // 2, t.strip().replace("<-", "←").replace("->", "→"))
            for t in lines]
    if len(rows) > 10:
        warn(f"{where}: pseudocode of {len(rows)} lines: high level is 5 to 8 lines; move details to the report")
    size = 24

    def need(pt):
        return sum(n_lines(t, pt, w - 0.5 - 0.35 * lv) * pt * 1.25 / 72 + 0.06 for lv, t in rows) + 0.4
    while need(size) > h and size > 20:
        size -= 2
    if need(size) > h:
        warn(f"{where}: pseudocode does not fit at {size} pt: shorten the lines")
    ph = min(h, need(size))
    py = y + (h - ph) / 2
    panel = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(py), Inches(w), Inches(ph))
    panel.adjustments[0] = 0.04
    panel.fill.solid()
    panel.fill.fore_color.rgb = RGBColor(0xF4, 0xF6, 0xF8)
    panel.line.color.rgb = RGBColor(0xC8, 0xD3, 0xDE)
    panel.line.width = Pt(1)
    panel.shadow.inherit = False
    panel.name = "Pseudocode panel"
    tf = textbox(s, x + 0.2, py + 0.15, w - 0.4, ph - 0.3, MSO_ANCHOR.MIDDLE, name="Pseudocode")
    for k, (lv, t) in enumerate(rows):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.space_after = Pt(4)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Inches(0.35 * lv + 0.3)))
        pPr.set("indent", str(-Inches(0.3)))
        pos = 0
        for m in KEYWORDS.finditer(t):
            if m.start() > pos:
                add_runs(p, t[pos:m.start()], size, DARK)
            add_runs(p, m.group(0), size, ACCENT if m.group(0) in ("Input", "Output") else DARK, True)
            pos = m.end()
        if pos < len(t):
            add_runs(p, t[pos:], size, DARK)
    print(f"  pseudocode: {len(rows)} lines at {size} pt")


def draw_table(s, area, rows, rh=0.6, size=TABLE_PT):
    x, y, w, _ = area
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    if len(rows) > 5 or ncol > 4:
        warn(f"table of {len(rows)} rows x {ncol} columns: at most 4 x 4 on a slide; move the rest to backup or plot it")
    lens = [max(len(plain(r[c])) for r in rows) + 4 for c in range(ncol)]
    widths = [w * v / sum(lens) for v in lens]
    gf = s.shapes.add_table(len(rows), ncol, Inches(x), Inches(y), Inches(w), Inches(rh * len(rows)))
    tbl = gf.table
    sid = tbl._tbl.find(qn("a:tblPr")).find(qn("a:tableStyleId"))
    if sid is not None:
        sid.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"          # No Style, Table Grid
    tbl.first_row, tbl.horz_banding = True, False
    for c, cw in enumerate(widths):
        tbl.columns[c].width = Inches(cw)
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(rh)
        for c, txt in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = PALE if r == 0 else WHITE
            tf = cell.text_frame
            tf.word_wrap = True
            add_runs(tf.paragraphs[0], txt, size, DARK, r == 0)
    return rh * len(rows)


def math_png(tex):
    """The formula rendered at MATH_PT by matplotlib mathtext: (png bytes, width in, height in), or None."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        matplotlib.rcParams["mathtext.fontset"] = "cm"
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, f"${tex}$", fontsize=MATH_PT, color="#222222")
        buf = io.BytesIO()
        fig.savefig(buf, dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
        plt.close(fig)
        im = Image.open(io.BytesIO(buf.getvalue()))
        return buf.getvalue(), im.size[0] / 300, im.size[1] / 300
    except Exception as e:                                        # bad TeX, or no matplotlib
        warn(f"formula not rendered ({type(e).__name__}): {tex[:50]!r}; shown as text")
        return None


# ---------------------------------------------------------------------------------------------- pictures, videos

def poster_for(path, base):
    """A poster frame for a video: the first frame (OpenCV), else a grey placeholder."""
    out = os.path.splitext(path)[0] + "_poster.png"
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        ok, frame = cap.read()
        cap.release()
        if ok:
            Image.fromarray(frame[:, :, ::-1]).save(out)
            return out
    except ImportError:
        pass
    im = Image.new("RGB", (1280, 720), (230, 230, 230))
    ImageDraw.Draw(im).text((560, 340), "video", fill=(90, 90, 90))
    im.save(out)
    warn(f"no poster for {os.path.relpath(path, base)}: give one ('video: clip.mp4 | clip_poster.png')")
    return out


def video_ms(path):
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        ms = 1000 * cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(cap.get(cv2.CAP_PROP_FPS), 1.0)
        cap.release()
        return int(ms) if ms > 0 else 10000
    except ImportError:
        return 10000


MOVIES = {}


def autoplay(s):
    """Every video of the slide starts when the slide appears and loops until the next slide."""
    items = MOVIES.get(s._element)
    if not items:
        return
    sld = s._element
    for t in sld.findall(qn("p:timing")):
        sld.remove(t)
    n = [4]

    def nid():
        n[0] += 1
        return n[0]
    eff = ""
    for k, (sh, dur) in enumerate(items):
        eff += (f'<p:par><p:cTn id="{nid()}" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" '
                f'nodeType="{"afterEffect" if k == 0 else "withEffect"}"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
                f'<p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr><p:cTn id="{nid()}" dur="{dur}" fill="hold"/>'
                f'<p:tgtEl><p:spTgt spid="{sh.shape_id}"/></p:tgtEl></p:cBhvr></p:cmd></p:childTnLst></p:cTn></p:par>')
    vid = ""
    for sh, dur in items:
        vid += (f'<p:video><p:cMediaNode vol="80000"><p:cTn id="{nid()}" repeatCount="indefinite" fill="hold" display="0">'
                f'<p:stCondLst><p:cond delay="indefinite"/></p:stCondLst></p:cTn><p:tgtEl><p:spTgt spid="{sh.shape_id}"/></p:tgtEl>'
                f'</p:cMediaNode></p:video>')
    xml = ('<p:timing xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:tnLst><p:par>'
           '<p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
           '<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
           '<p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/>'
           '<p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>'
           '<p:par><p:cTn id="4" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
           + eff +
           '</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn>'
           '<p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
           '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
           + vid + '</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>')
    sld.find(qn("p:clrMapOvr")).addnext(etree.fromstring(xml))


def picture(s, m, cell, base, where):
    """Place a figure or video in cell = (x, y, w, h), as large as fits, centered. Reports the scale of PNG figures."""
    x, y, w, h = cell
    path = os.path.join(base, m["path"])
    if not os.path.exists(path):
        warn(f"{where}: file not found: {m['path']}")
        box(s, x, y, w, h, "missing: " + m["path"], PALE, DARK)
        return
    if m["kind"] == "video":
        poster = os.path.join(base, m["poster"]) if m.get("poster") else poster_for(path, base)
        if not os.path.exists(poster):
            poster = poster_for(path, base)
        src = poster
    else:
        src = path
    with Image.open(src) as im:
        pw, ph = im.size
        dpi = im.info.get("dpi")
    a = pw / ph
    dw, dh = (h * a, h) if w / h > a else (w, w / a)
    px, py = x + (w - dw) / 2, y + (h - dh) / 2
    if m["kind"] == "video":
        sh = s.shapes.add_movie(path, Inches(px), Inches(py), Inches(dw), Inches(dh), poster_frame_image=poster,
                                mime_type="video/mp4")
        MOVIES.setdefault(s._element, []).append((sh, video_ms(path)))
        mb = os.path.getsize(path) / 1e6
        print(f"  video {m['path']} ({mb:.1f} MB) at {dw:.2f} x {dh:.2f} in, plays and loops")
        if mb > 25:
            warn(f"{where}: video of {mb:.0f} MB: compress it (under about 20 MB)")
        return
    s.shapes.add_picture(path, Inches(px), Inches(py), Inches(dw), Inches(dh))
    line = f"  figure {m['path']} shown at {dw:.2f} x {dh:.2f} in (slot {w:.2f} x {h:.2f} in)"
    if path.lower().endswith(".png") and dpi and dpi[0] > 50:
        native = pw / float(dpi[0])
        scale = dw / native
        line += f", drawn at {native:.2f} x {ph / float(dpi[1]):.2f} in: scale {scale:.2f}"
        print(line)
        if scale < 0.8:
            warn(f"{where}: {m['path']} is shown at {scale:.2f} of its drawn size, so its 18 pt text shows at "
                 f"{18 * scale:.0f} pt: redraw it at {w:.2f} x {h:.2f} in (slidefig.figure(({w:.2f}, {h:.2f})))")
    else:
        print(line + f", {pw / dw:.0f} pixels per inch")
        if pw / dw < 90:
            warn(f"{where}: {m['path']} has {pw / dw:.0f} pixels per inch on the slide: it will look blurry")


def media_grid(s, area, media, base, where):
    x, y, w, h = area
    n = min(len(media), 6)
    if len(media) > 6:
        warn(f"{where}: {len(media)} pictures; only the first 6 are placed (make a gallery figure instead)")
    nr, nc = {1: (1, 1), 2: (1, 2), 3: (1, 3), 4: (2, 2), 5: (2, 3), 6: (2, 3)}[n]
    cw, ch = (w - (nc - 1) * GRID_GAP) / nc, (h - (nr - 1) * GRID_GAP) / nr
    for k, m in enumerate(media[:n]):
        r, c = divmod(k, nc)
        cx, cy = x + c * (cw + GRID_GAP), y + r * (ch + GRID_GAP)
        if m.get("label"):
            tf = textbox(s, cx, cy, cw, LABEL_H, MSO_ANCHOR.BOTTOM)
            tf.paragraphs[0].alignment = PP_ALIGN.CENTER
            add_runs(tf.paragraphs[0], m["label"], LABEL_PT, DARK)
            picture(s, m, (cx, cy + LABEL_H, cw, ch - LABEL_H), base, where)
        else:
            picture(s, m, (cx, cy, cw, ch), base, where)


# ---------------------------------------------------------------------------------------------- slides

def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def title_slide(prs, meta, base):
    s = blank(prs)
    fig = meta.get("figure")
    tx, tw = (0.8, 6.6) if fig else (1.0, SLIDE_W - 2.0)
    align = PP_ALIGN.LEFT if fig else PP_ALIGN.CENTER
    name = meta.get("title", "Project name")
    pt = 44
    while n_lines(name, pt, tw - 0.1, True) > 3 and pt > 32:
        pt -= 2
    tf = textbox(s, tx, 0.9, tw, 3.0, MSO_ANCHOR.BOTTOM, name="Title")
    tf.paragraphs[0].alignment = align
    add_runs(tf.paragraphs[0], name, pt, DARK, True)
    members = meta.get("members") or meta.get("team") or ""
    if not members:
        warn("title slide: no members (add 'members: name, name' to the front block)")
    tf = textbox(s, tx, 4.25, tw, 2.6, MSO_ANCHOR.TOP, name="Members")
    first = True
    for txt, size, color, before in ((members, 28, DARK, 0), (meta.get("course", ""), 20, GREY, 24),
                                     (meta.get("date", ""), 20, GREY, 4)):
        if txt:
            q = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            q.alignment = align
            q.space_before = Pt(before)
            add_runs(q, txt, size, color)
    if fig:
        picture(s, dict(kind="figure", path=fig, label=""), (7.6, 1.15, 5.2, 5.2), base, "title slide")
    print(f"slide 1: title slide: {name!r}; members: {members!r}")
    return s


def divider(prs, text, num):
    s = blank(prs)
    tf = textbox(s, 1.0, 2.8, SLIDE_W - 2.0, 1.5, MSO_ANCHOR.MIDDLE, name="Title")
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    add_runs(tf.paragraphs[0], text, 40, DARK, True)
    number(s, num)
    print(f"slide {num}: divider {text!r}")


def content_slide(prs, sp, num, base):
    s = blank(prs)
    where = f"slide {num} ({sp['title'][:40]})"
    print(f"slide {num}: {sp['title']!r}" + (f"  [{', '.join(sp['items'])}]" if sp["items"] else "")
          + (f"  {sp['seconds']:.0f} s" if sp["seconds"] else ""))
    title(s, sp["title"])
    number(s, num)
    x, y, w, h = CONTENT
    has_vis = sp["media"] or sp["math"] or sp["table"] or sp["flow"] or sp["loop"]
    if sp["pseudo"]:
        if sp["text"]:
            warn(f"{where}: bullets and pseudocode on one slide: the bullets were left out (say them, or put them in the notes)")
            sp["text"] = []
        if has_vis:
            pw = 6.4
            draw_pseudo(s, (x, y, pw, h), sp["pseudo"], where)
            x, w = x + pw + GAP, w - pw - GAP
        else:
            draw_pseudo(s, (x + 0.8, y, w - 1.6, h), sp["pseudo"], where)
    if sp["text"]:
        words = sum(len(plain(t).split()) for _, t in sp["text"])
        if len(sp["text"]) > 4:
            warn(f"{where}: {len(sp['text'])} bullets: three is the aim, four the most")
        if words > 25:
            warn(f"{where}: {words} words in the bullets: about 20 is the aim; move the rest to the notes")
        for _, t in sp["text"]:
            if len(plain(t).split()) > 10:
                warn(f"{where}: long bullet ({len(plain(t).split())} words): {plain(t)[:50]!r}")
        if has_vis:
            bullets(s, (x, y, TEXT_W, h), sp["text"], MSO_ANCHOR.MIDDLE)
            x, w = x + TEXT_W + GAP, w - TEXT_W - GAP
        else:
            bullets(s, (x + 0.3, y + 0.2, w - 0.6, h - 0.4), sp["text"], MSO_ANCHOR.TOP)
    if not has_vis and not sp["pseudo"]:
        if not sp["text"]:
            warn(f"{where}: empty slide")
        elif not sp["backup"]:
            warn(f"{where}: no visual: show the concept as a picture, plot or diagram")
    top, bottom = y, y + h
    others = bool(sp["media"] or sp["loop"])
    maths = [(tex, math_png(tex)) for tex in sp["math"]]
    heights = [min(1.0, w / r[1]) * r[2] if r else 0.7 for _, r in maths]
    trh = 0.6 if others else 0.72
    fh = flow_height(sp["flow"], others) if sp["flow"] else 0.0
    stack = heights + ([trh * len(sp["table"])] if sp["table"] else []) + ([fh] if sp["flow"] else [])
    if stack and not others:                        # formulas, table and diagram alone: center them as a group
        top = y + max(0.0, (h - sum(stack) - GAP * (len(stack) - 1)) / 2)
    for (tex, r), mh in zip(maths, heights):
        if r:
            png, mw, _ = r
            sc = min(1.0, w / mw)
            if sc < 0.8:
                warn(f"{where}: formula shrunk to {sc:.2f} to fit: split it into two lines")
            s.shapes.add_picture(io.BytesIO(png), Inches(x + (w - mw * sc) / 2), Inches(top), Inches(mw * sc), Inches(mh))
        else:
            tf = textbox(s, x, top, w, 0.7)
            tf.paragraphs[0].alignment = PP_ALIGN.CENTER
            add_runs(tf.paragraphs[0], tex, 28, DARK)
        top += mh + GAP
    if sp["table"]:
        top += draw_table(s, (x, top, w, bottom - top), sp["table"], trh, TABLE_PT if others else 24) + GAP
    if sp["flow"]:
        draw_flow(s, (x, top, w, fh), sp["flow"], roomy=not others)
        top += fh + GAP
    if sp["loop"] and sp["media"]:
        lw = w * 0.48
        draw_loop(s, (x, top, lw, bottom - top), sp["loop"])
        media_grid(s, (x + lw + GAP, top, w - lw - GAP, bottom - top), sp["media"], base, where)
    elif sp["loop"]:
        draw_loop(s, (x, top, w, bottom - top), sp["loop"])
    elif sp["media"]:
        if bottom - top < 1.8:
            warn(f"{where}: only {bottom - top:.1f} in left for the pictures: move something to another slide")
        media_grid(s, (x, top, w, bottom - top), sp["media"], base, where)
    elif has_vis and bottom - top > 2.5 and not sp["flow"]:
        print(f"  note: {bottom - top:.1f} in of the slide left empty below the formula or table")
    notes = "\n".join(sp["notes"]).strip()
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    elif not sp["backup"]:
        warn(f"{where}: no speaker notes")
    if sp["items"]:
        s._element.cSld.set("name", "items: " + ", ".join(sp["items"]))
    autoplay(s)
    return s


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = sys.argv[1], sys.argv[2]
    base = os.path.dirname(os.path.abspath(src))
    meta, slides = parse(src)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SLIDE_W), Inches(SLIDE_H)
    title_slide(prs, meta, base)
    num, in_backup, total, seen = 1, False, 10.0, {}
    for sp in slides:
        if sp["backup"] and not in_backup:
            in_backup = True
            num += 1
            divider(prs, "Backup", num)
        num += 1
        content_slide(prs, sp, num, base)
        if not sp["backup"]:
            total += sp["seconds"] or 0
            if sp["seconds"] is None:
                warn(f"slide {num}: no 'seconds:'")
            for t in sp["items"]:
                seen.setdefault(t, num)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    prs.save(out)
    main_n = sum(1 for sp in slides if not sp["backup"]) + 1
    print(f"\nwrote {out}: {main_n} main slides, {len(prs.slides) - main_n} backup; planned {total:.0f} s "
          f"({total / 60:.1f} min, counting 10 s for the title slide)")
    limit = float(meta.get("minutes", 10)) * 60
    if total > limit:
        warn(f"the plan takes {total:.0f} s, more than {limit:.0f} s: cut")
    missing = [t for t in ITEMS if t not in seen]
    if missing:
        warn("required items on no slide (items: tags): " + ", ".join(missing))
    order = [seen[t] for t in ITEMS if t in seen]
    if order != sorted(order):
        warn("the required items are not in the order of project-requirements.md")
    print(f"{len(WARN)} warnings" if WARN else "no warnings")


if __name__ == "__main__":
    main()

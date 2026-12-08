"""check_deck.py: checks a .pptx against the course template and the required items. Works on any deck, also one
made in PowerPoint, Keynote or Google Slides (export it as .pptx).

    python check_deck.py deck.pptx [--minutes 10] [--json report.json]

FAIL  text below 15 pt; more than 60 words on a slide; a required item not named in any slide title;
      speaker notes that take longer to say than the talk may last
WARN  text below 18 pt; more than 35 words or 4 bullet lines on a slide; a picture that is blurry or stretched;
      text that may overflow its box; shapes off the slide; no notes; a missing, long or decorated title;
      fonts other than Arial; a background that is not white; items out of order; too many slides for the time

Slides after a slide titled "Backup" are backup slides: not timed, and not required to have notes.
"""
import argparse
import io
import json
import math
import os
import re
import sys

from PIL import Image, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE, PP_PLACEHOLDER
from pptx.oxml.ns import qn
from pptx.util import Emu

ITEMS = [
    ("motivation", "Motivation", r"motivat"),
    ("problem", "Problem statement", r"problem"),
    ("input-output", "Input and output", r"\binputs?\b|\boutputs?\b"),
    ("sota", "State of the art", r"state[- ]of[- ]the[- ]art|\bsota\b|related work|prior work|existing (designs?|methods?|work)"),
    ("representation", "The design and its representation", r"represent|parametri[sz]ation|encoding"),
    ("design-space", "Design space", r"design space|search space|parameter space"),
    ("mapping", "Design to performance", r"design to performance|performance (model|space|map|evaluation|prediction)|forward model|simulat|surrogate"),
    ("objectives", "Performance objectives", r"objective|metric"),
    ("inverse-design", "Optimization / inverse design", r"optimi[sz]|inverse design|design search|generative design"),
    ("results", "Results", r"result"),
    ("comparison", "Comparison to the state of the art", r"compar|\bvs\.?\b|versus|baseline|benchmark"),
    ("conclusions", "Conclusions", r"conclusion"),
    ("future-work", "Future work", r"future|next steps|outlook"),
]
FILLER = (r"revolution|game[- ]?chang|cutting[- ]edge|seamless|unlock|unleash|leverag|empower|groundbreaking|"
          r"supercharg|the power of|key takeaways?|journey|delv|harness|next[- ]level|magic")
WPM = 140


def inches(v):
    return Emu(v).inches if v is not None else 0.0


# ---------------------------------------------------------------------------------------------- font sizes

def lvl_size(style, lvl):
    if style is None:
        return None
    p = style.find(qn(f"a:lvl{lvl + 1}pPr"))
    d = p.find(qn("a:defRPr")) if p is not None else None
    return int(d.get("sz")) / 100 if d is not None and d.get("sz") else None


def placeholder_size(shape, slide, lvl):
    ph = shape.placeholder_format
    layout = slide.slide_layout
    for src in (layout, layout.slide_master):
        for other in src.placeholders:
            same = other.placeholder_format.idx == ph.idx if src is layout else other.placeholder_format.type == ph.type
            if same and other.has_text_frame:
                v = lvl_size(other.text_frame._txBody.find(qn("a:lstStyle")), lvl)
                if v:
                    return v
    tx = layout.slide_master._element.find(qn("p:txStyles"))
    if tx is None:
        return None
    kind = "p:titleStyle" if ph.type in (PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.CENTER_TITLE) else \
        "p:bodyStyle" if ph.type in (PP_PLACEHOLDER.BODY, PP_PLACEHOLDER.OBJECT, PP_PLACEHOLDER.SUBTITLE) else "p:otherStyle"
    return lvl_size(tx.find(qn(kind)), lvl)


def run_size(run, para, shape, slide, default):
    if run.font.size is not None:
        return run.font.size.pt
    lvl = para.level
    pPr = para._p.pPr
    if pPr is not None:
        d = pPr.find(qn("a:defRPr"))
        if d is not None and d.get("sz"):
            return int(d.get("sz")) / 100
    v = lvl_size(shape.text_frame._txBody.find(qn("a:lstStyle")), lvl)
    if v:
        return v
    if shape.is_placeholder:
        v = placeholder_size(shape, slide, lvl)
        if v:
            return v
    return lvl_size(default, lvl) or 18.0


def font_scale(shape):
    bp = shape.text_frame._txBody.find(qn("a:bodyPr"))
    na = bp.find(qn("a:normAutofit")) if bp is not None else None
    return int(na.get("fontScale")) / 100000 if na is not None and na.get("fontScale") else 1.0


_FONT = {}


def width_in(text, pt):
    key = round(pt * 4)
    if key not in _FONT:
        f = None
        for c in (r"C:\Windows\Fonts\arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
                  "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
            if os.path.exists(c):
                f = c
                break
        _FONT[key] = ImageFont.truetype(f, key) if f else None
    return _FONT[key].getlength(text) / 288 if _FONT[key] else len(text) * pt * 0.52 / 72


def text_height(shape, sizes, width):
    """Estimated height in inches of the text of a shape when wrapped to width (each paragraph at its largest size)."""
    h = 0.0
    for para, pt in sizes:
        words, lines, cur = para.split(), 1, ""
        for w in words:
            c = (cur + " " + w).strip()
            if width_in(c, pt) > width and cur:
                lines, cur = lines + 1, w
            else:
                cur = c
        h += lines * pt * 1.2 / 72
    return h


# ---------------------------------------------------------------------------------------------- the deck

def walk(shapes):
    for sh in shapes:
        if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from walk(sh.shapes)
        else:
            yield sh


def theme_fonts(prs):
    try:
        from pptx.opc.constants import RELATIONSHIP_TYPE as RT
        from lxml import etree
        part = prs.slide_master.part.part_related_by(RT.THEME)
        x = etree.fromstring(part.blob)
        ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
        maj = x.find(".//a:majorFont/a:latin", ns).get("typeface")
        mnr = x.find(".//a:minorFont/a:latin", ns).get("typeface")
        return maj, mnr
    except Exception:
        return None, None


def is_title(sh):
    if sh.is_placeholder and sh.placeholder_format.type in (PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.CENTER_TITLE):
        return True
    return sh.name.lower().startswith("title") and sh.has_text_frame


def is_number(sh, H, W):
    if sh.is_placeholder and sh.placeholder_format.type == PP_PLACEHOLDER.SLIDE_NUMBER:
        return True
    t = sh.text_frame.text.strip() if sh.has_text_frame else ""
    return t.isdigit() and inches(sh.top) > H - 1.2


def white_bg(el):
    bg = el.find(qn("p:cSld")).find(qn("p:bg"))
    if bg is None:
        return None
    clr = bg.find(".//" + qn("a:srgbClr"))
    if clr is not None:
        return clr.get("val").upper() == "FFFFFF"
    sch = bg.find(".//" + qn("a:schemeClr"))
    if sch is not None and bg.find(".//" + qn("a:blipFill")) is None and bg.find(".//" + qn("a:gradFill")) is None:
        return sch.get("val") in ("bg1", "lt1")
    return False


PSEUDO = re.compile(r"^\s*(for each|for|while|repeat|until|if|return|Input|Output|function|procedure)\b|<-|←")


def off_theme(rgb):
    """True for a saturated color that is not a blue (the theme is blue, grey and black)."""
    import colorsys
    r, g, b = (int(rgb[k:k + 2], 16) / 255 for k in (0, 2, 4))
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return s > 0.35 and v > 0.25 and not (0.47 <= h <= 0.75)


def picture_off_theme(blob):
    """Fraction of the pixels of a picture that are saturated and not blue."""
    try:
        import numpy as np
        with Image.open(io.BytesIO(blob)) as im:
            im = im.convert("RGB")
            im.thumbnail((200, 200))
            hsv = np.asarray(im.convert("HSV"), float) / 255
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        return float(((s > 0.35) & (v > 0.25) & ~((h >= 0.47) & (h <= 0.75))).mean())
    except Exception:
        return 0.0


def check(path, minutes=None):
    prs = Presentation(path)
    W, H = inches(prs.slide_width), inches(prs.slide_height)
    default = prs.part._element.find(qn("p:defaultTextStyle"))
    major, minor = theme_fonts(prs)
    report = dict(file=os.path.abspath(path), slide_size=[round(W, 3), round(H, 3)], slides=[], coverage={}, problems=[])
    out = report["problems"]

    def flag(level, n, msg):
        out.append(dict(level=level, slide=n, msg=msg))

    if abs(W / H - 16 / 9) > 0.02:
        flag("WARN", None, f"slide size {W:.2f} x {H:.2f} in is not 16:9")
    master_white = white_bg(prs.slide_master._element)
    if master_white is False:
        flag("WARN", None, "the master background is not plain white")
    backup = False
    fonts_seen = {}
    for n, slide in enumerate(prs.slides, 1):
        shapes = list(walk(slide.shapes))
        title_sh = next((sh for sh in shapes if is_title(sh) and sh.text_frame.text.strip()), None)
        if title_sh is None:      # no title placeholder: the topmost text near the top
            tops = [sh for sh in shapes if sh.has_text_frame and sh.text_frame.text.strip() and inches(sh.top) < 1.3
                    and not is_number(sh, H, W)]
            title_sh = min(tops, key=lambda s_: inches(s_.top)) if tops else None
        title = " ".join(title_sh.text_frame.text.split()) if title_sh is not None else ""
        if re.match(r"^backup\b", title, re.I):
            backup = True
        info = dict(n=n, title=title, backup=backup, words=0, lines=0, min_pt=None, pictures=[], videos=0,
                    notes_words=0, items=[], pseudocode=False, table_words=0)
        odd = sorted({c.get("val").upper() for c in slide._element.iter(qn("a:srgbClr")) if off_theme(c.get("val"))})
        if odd:
            flag("WARN", n, "colors outside blue, grey and black in shapes or text: #" + ", #".join(odd[:4]))
        name = slide._element.find(qn("p:cSld")).get("name", "")
        if name.startswith("items:"):
            info["items"] = [t.strip() for t in name[6:].split(",") if t.strip()]
        bgw = white_bg(slide._element)
        if bgw is False or (bgw is None and white_bg(slide.slide_layout._element) is False):
            flag("WARN", n, "background is not plain white")
        small = []
        for sh in shapes:
            l, t, w, h = inches(sh.left), inches(sh.top), inches(sh.width), inches(sh.height)
            if sh.width is not None and (l < -0.05 or t < -0.05 or l + w > W + 0.05 or t + h > H + 0.05):
                flag("WARN", n, f"shape {sh.name!r} reaches outside the slide")
            if sh.shape_type == MSO_SHAPE_TYPE.MEDIA:
                info["videos"] += 1
                continue
            if sh.shape_type == MSO_SHAPE_TYPE.PICTURE or (sh.is_placeholder and hasattr(sh, "image")):
                try:
                    blob = sh.image.blob
                except Exception:
                    continue
                with Image.open(io.BytesIO(blob)) as im:
                    pw, ph = im.size
                vw = pw * (1 - sh.crop_left - sh.crop_right)
                vh = ph * (1 - sh.crop_top - sh.crop_bottom)
                ppi = vw / w if w else 0
                stretch = (w / h) / (vw / vh) if h and vh else 1
                info["pictures"].append(dict(name=sh.name, ppi=round(ppi), stretch=round(stretch, 3),
                                             size_in=[round(w, 2), round(h, 2)]))
                if ppi < 90:
                    flag("WARN", n, f"picture {sh.name!r} has {ppi:.0f} pixels per inch: blurry when projected")
                if abs(stretch - 1) > 0.03:
                    flag("WARN", n, f"picture {sh.name!r} is stretched by {100 * (stretch - 1):+.0f}%")
                frac = picture_off_theme(blob)
                info["pictures"][-1]["off_theme"] = round(frac, 3)
                if frac > 0.004:
                    flag("WARN", n, f"picture {sh.name!r}: {100 * frac:.0f}% of its pixels are colors outside blue, grey "
                                    f"and black (fine for a photo; redraw plots and diagrams in the theme)")
                continue
            if getattr(sh, "has_table", False) and sh.has_table:
                for row in sh.table.rows:
                    for cell in row.cells:
                        for p in cell.text_frame.paragraphs:
                            for r in p.runs:
                                if r.text.strip():
                                    sz = r.font.size.pt if r.font.size else 18.0
                                    small.append((sz, r.text))
                        info["table_words"] += len(re.findall(r"\w+", cell.text_frame.text))
                continue
            if not sh.has_text_frame or not sh.text_frame.text.strip():
                continue
            if is_number(sh, H, W):
                continue
            scale = font_scale(sh)
            sizes = []
            for p in sh.text_frame.paragraphs:
                runs = [r for r in p.runs if r.text.strip()]
                if not runs:
                    continue
                pts = [run_size(r, p, sh, slide, default) * scale for r in runs]
                for r, pt in zip(runs, pts):
                    small.append((pt, r.text))
                    fname = r.font.name or (major if sh is title_sh else minor)
                    if fname:
                        fonts_seen.setdefault(fname, set()).add(n)
                sizes.append(("".join(r.text for r in runs), max(pts)))
            if scale < 0.95:
                flag("WARN", n, f"text in {sh.name!r} is shrunk to {100 * scale:.0f}% to fit its box: cut words")
            paras = [t for t, _ in sizes]
            if sh.name.startswith("Pseudocode") or sum(bool(PSEUDO.search(t)) for t in paras) >= 3:
                info["pseudocode"] = True
                if len(paras) > 10:
                    flag("WARN", n, f"pseudocode of {len(paras)} lines: high level is 5 to 8 lines")
            elif sh is not title_sh:
                info["words"] += len(re.findall(r"\w+", sh.text_frame.text))
                if sh.shape_type == MSO_SHAPE_TYPE.TEXT_BOX or (sh.is_placeholder and not is_title(sh)):
                    info["lines"] += len(sizes)
            bp = sh.text_frame._txBody.find(qn("a:bodyPr"))
            wrap = bp is None or bp.get("wrap") != "none"
            if sizes and wrap and w > 0.3:
                need = text_height(sh, sizes, w - 0.2) + 0.1
                grows = bp is not None and bp.find(qn("a:spAutoFit")) is not None
                if (grows and t + need > H - 0.05) or (not grows and need > h + 0.2 and scale >= 0.95):
                    flag("WARN", n, f"text of {sh.name!r} may overflow its box ({need:.1f} in needed, {h:.1f} in given)")
        if small:
            info["min_pt"] = round(min(s for s, _ in small), 1)
            tiny = sorted({(round(s, 1), txt.strip()[:40]) for s, txt in small if s < 15})
            low = sorted({(round(s, 1), txt.strip()[:40]) for s, txt in small if 15 <= s < 18})
            if tiny:
                flag("FAIL", n, f"{len(tiny)} text runs below 15 pt, smallest {tiny[0][0]} pt: {tiny[0][1]!r}")
            if low:
                flag("WARN", n, f"{len(low)} text runs between 15 and 18 pt, e.g. {low[0][0]} pt: {low[0][1]!r}")
        if slide.has_notes_slide:
            info["notes_words"] = len(slide.notes_slide.notes_text_frame.text.split())
        if not title:
            flag("WARN", n, "no title")
        else:
            if len(title) > 48 and n > 1:
                flag("WARN", n, f"long title ({len(title)} characters): may wrap; keep it to one line")
            if re.search(FILLER, title, re.I) or title.endswith(("!", "?")):
                flag("WARN", n, f"title reads like a slogan or question: {title!r}: name what the slide shows")
        body_text = " ".join(sh.text_frame.text for sh in shapes if sh.has_text_frame and sh is not title_sh)
        table_text = " ".join(c.text_frame.text for sh in shapes if getattr(sh, "has_table", False) and sh.has_table
                              for r in sh.table.rows for c in r.cells)
        info["years"] = len(re.findall(r"\b(?:19|20)\d{2}\b", body_text + " " + table_text))
        if re.search(FILLER, body_text, re.I):
            flag("WARN", n, "sales words on the slide (" + re.search(FILLER, body_text, re.I).group(0) + "...): say it plainly")
        if n > 1:
            if info["words"] > 60:
                flag("FAIL", n, f"{info['words']} words on the slide: about 20 is the aim")
            elif info["words"] > 35:
                flag("WARN", n, f"{info['words']} words on the slide: about 20 is the aim")
            if info["table_words"] > 50:
                flag("WARN", n, f"{info['table_words']} words in tables: keep a table to short cells, at most 4 x 4")
            if info["lines"] > 4:
                flag("WARN", n, f"{info['lines']} lines of bullets or text: three is the aim")
            if not backup and info["notes_words"] == 0:
                flag("WARN", n, "no speaker notes")
            if not (info["pictures"] or info["videos"]) and not backup:
                autos = [sh for sh in shapes if sh.shape_type in (MSO_SHAPE_TYPE.AUTO_SHAPE, MSO_SHAPE_TYPE.LINE)
                         or getattr(sh, "has_chart", False) and sh.has_chart or getattr(sh, "has_table", False) and sh.has_table]
                if not autos and not re.match(r"^backup$", title, re.I):
                    flag("WARN", n, "no picture, plot, diagram or table: make the concept visual")
        report["slides"].append(info)
    main = [s for s in report["slides"] if not s["backup"]]
    if not main:
        flag("FAIL", None, "the deck has no slides")
        return report
    secs = sum(s["notes_words"] for s in main) / WPM * 60
    report["notes_seconds"] = round(secs)
    report["main_slides"], report["backup_slides"] = len(main), len(report["slides"]) - len(main)
    if minutes:
        if secs > minutes * 60:
            flag("FAIL", None, f"the speaker notes take {secs / 60:.1f} min to say at {WPM} words a minute; the talk is "
                               f"{minutes:g} min: cut notes and slides")
        elif secs > minutes * 60 * 0.95:
            flag("WARN", None, f"the speaker notes take {secs / 60:.1f} min: aim to finish 30 s early")
        if len(main) > minutes * 1.3 + 1:
            flag("WARN", None, f"{len(main)} main slides for {minutes:g} min: about one per 50 seconds is the most")
    report["pseudocode_slides"] = [s["n"] for s in report["slides"] if s["pseudocode"]]
    if not report["pseudocode_slides"]:
        flag("WARN", None, "no pseudocode found: if the project has an algorithm, show it as high-level pseudocode "
                           "(instructor's rule)")
    first = []
    for tag, label, pat in ITEMS:
        hits = [s["n"] for s in main[1:] if (tag in s["items"]) or (re.search(pat, s["title"], re.I) and not
                (tag == "sota" and re.search(r"compar|\bvs\.?\b|versus", s["title"], re.I)))]
        report["coverage"][tag] = hits
        if not hits:
            flag("FAIL", None, f"required item not found in any title: {label} (name it in the title of its slide)")
        else:
            first.append((hits[0], label))
            if tag == "sota" and sum(s.get("years", 0) for s in main if s["n"] in hits) < 2:
                flag("WARN", hits[0], "the state-of-the-art slide lists no actual publications: name each prior work by "
                                      "authors, year and venue (instructor's rule), not only by method")
    if [f for f, _ in first] != sorted(f for f, _ in first):
        flag("WARN", None, "the required items are not in the order of the requirements: " +
             ", ".join(f"{lab} ({f})" for f, lab in first))
    other = {f: sorted(v) for f, v in fonts_seen.items() if f.lower() != "arial"}
    for f, ns in other.items():
        flag("WARN", None, f"font {f!r} used (slides {', '.join(map(str, ns[:8]))}{'...' if len(ns) > 8 else ''}): the template is Arial")
    return report


def show(rep, minutes):
    print(f"{rep['file']}\n{len(rep['slides'])} slides ({rep.get('main_slides', 0)} main, {rep.get('backup_slides', 0)} backup), "
          f"{rep['slide_size'][0]} x {rep['slide_size'][1]} in")
    print(f"\n {'#':>2}  {'title':44s} {'words':>5} {'lines':>5} {'min pt':>6} {'pics':>4} {'notes':>5} {'~sec':>5}")
    for s in rep["slides"]:
        sec = s["notes_words"] / WPM * 60
        mp = f"{s['min_pt']:.0f}" if s["min_pt"] else "-"
        print(f" {s['n']:2d}  {(('[backup] ' if s['backup'] else '') + s['title'])[:44]:44s} {s['words']:5d} {s['lines']:5d} "
              f"{mp:>6} {len(s['pictures']) + s['videos']:4d} {s['notes_words']:5d} {sec:5.0f}")
    if "notes_seconds" in rep:
        t = rep["notes_seconds"]
        print(f"\nspeaker notes of the main slides: about {t // 60}:{t % 60:02d} at {WPM} words a minute"
              + (f" (limit {minutes:g}:00)" if minutes else ""))
    print("\nrequired items -> slides")
    for tag, label, _ in ITEMS:
        hits = rep["coverage"].get(tag, [])
        print(f"  {label:36s} {', '.join(map(str, hits)) if hits else 'NOT FOUND'}")
    ps = rep.get("pseudocode_slides", [])
    print(f"  {'Pseudocode (if there is an algorithm)':36s} {', '.join(map(str, ps)) if ps else 'none found'}")
    probs = rep["problems"]
    print()
    for level in ("FAIL", "WARN"):
        for p in probs:
            if p["level"] == level:
                print(f"{level} " + (f"slide {p['slide']}: " if p["slide"] else "") + p["msg"])
    nf = sum(p["level"] == "FAIL" for p in probs)
    nw = sum(p["level"] == "WARN" for p in probs)
    print(f"\n{nf} FAIL, {nw} WARN")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("deck")
    ap.add_argument("--minutes", type=float, default=None, help="length of the talk")
    ap.add_argument("--json", default=None, help="write the report as JSON to this file")
    a = ap.parse_args()
    rep = check(a.deck, a.minutes)
    show(rep, a.minutes)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
        print("wrote", a.json)
    sys.exit(1 if any(p["level"] == "FAIL" for p in rep["problems"]) else 0)


if __name__ == "__main__":
    main()

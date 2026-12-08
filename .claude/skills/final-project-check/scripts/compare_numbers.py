"""compare_numbers.py: finds numbers that disagree between the talk, the report and the results files.

    python compare_numbers.py --deck presentation/deck.pptx --report report --data results [more folders or files]

Lists, with where each number appears:
  1. numbers on the slides that the report does not have, and result-like numbers in the report missing from the talk
  2. pairs that are close but not equal (within 2%): the same quantity reported two ways, or a typo
  3. numbers on the slides or in the report that match no value in the data files (at the precision shown):
     derived by arithmetic, taken from a paper, or wrong. Each one needs a source.
These are leads to check by reading, not verdicts: a number can be legitimately derived (a percentage, a median).
Years, slide numbers, small counts (0 to 12) and section or figure numbers are left out.
"""
import argparse
import glob
import json
import os
import re
import sys

NUM = re.compile(r"(?<![\w.,])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w]|\.\d)")


def tokens(text, where):
    out = []
    for m in NUM.finditer(text):
        tok = m.group(0)
        raw = tok.replace(",", "")
        try:
            v = float(raw)
        except ValueError:
            continue
        dec = len(raw.split(".")[1].split("e")[0].split("E")[0]) if "." in raw else 0
        if dec == 0 and (abs(v) <= 12 or 1900 <= v <= 2100):
            continue
        ctx = " ".join(text[max(0, m.start() - 35):m.end() + 25].split())
        out.append(dict(v=v, tok=tok, dec=dec, where=where, ctx=ctx))
    return out


def deck_numbers(path):
    from pptx import Presentation
    out = []
    for n, s in enumerate(Presentation(path).slides, 1):
        parts = []
        for sh in s.shapes:
            if getattr(sh, "has_table", False) and sh.has_table:
                parts += [c.text_frame.text for r in sh.table.rows for c in r.cells]
            elif sh.has_text_frame and not sh.text_frame.text.strip().isdigit():
                parts.append(sh.text_frame.text)
        out += tokens(" | ".join(parts), f"slide {n}")
        if s.has_notes_slide:
            out += tokens(s.notes_slide.notes_text_frame.text, f"notes {n}")
    return out


def report_numbers(folder):
    out = []
    files = sorted(glob.glob(os.path.join(folder, "**", "*.tex"), recursive=True))
    for f in files:
        t = open(f, encoding="utf-8", errors="replace").read()
        t = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in t.splitlines())
        t = re.sub(r"\\(?:label|ref|cref|Cref|eqref|cite\w*|includegraphics|bibliography\w*|input|include|usepackage|"
                   r"documentclass|definecolor|vspace|hspace|setlength)\*?(?:\[[^\]]*\])*\{[^}]*\}(?:\{[^}]*\})*", " ", t)
        t = re.sub(r"\[(?:width|height|scale)=[^\]]*\]|\\begin\{[a-z*]+\}(?:\[[^\]]*\])?|\\end\{[a-z*]+\}", " ", t)
        out += tokens(t, os.path.relpath(f, folder))
    return out


def data_values(paths):
    vals = []
    files = []
    for p in paths:
        if os.path.isdir(p):
            for ext in ("csv", "json", "txt", "md", "yaml", "yml", "log", "tsv", "dat"):
                files += glob.glob(os.path.join(p, "**", "*." + ext), recursive=True)
        elif os.path.exists(p):
            files.append(p)
    for f in files:
        if os.path.getsize(f) > 20e6:
            continue
        t = open(f, encoding="utf-8", errors="replace").read()
        for m in re.finditer(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?", t):
            try:
                vals.append(float(m.group(0).replace(",", "")))
            except ValueError:
                pass
        if f.lower().endswith((".csv", ".tsv")):                # the number of data rows is a value too
            vals.append(float(max(0, t.count("\n") - 1)))
            vals.append(float(t.count("\n")))
    return sorted(set(vals)), len(files)


def in_data(x, vals):
    """True when some data value rounds to x at the precision x is shown with."""
    import bisect
    half = 0.5 * 10 ** (-x["dec"]) * 1.0000001
    i = bisect.bisect_left(vals, x["v"] - half)
    return i < len(vals) and vals[i] <= x["v"] + half


def same(a, b):
    d = min(a["dec"], b["dec"])
    return round(a["v"], d) == round(b["v"], d)


def uniq(items):
    seen, out = {}, []
    for x in items:
        k = (x["v"], x["dec"])
        if k in seen:
            seen[k]["also"] = seen[k].get("also", 0) + 1
        else:
            seen[k] = x
            out.append(x)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deck")
    ap.add_argument("--report")
    ap.add_argument("--data", nargs="*", default=[])
    ap.add_argument("--json")
    a = ap.parse_args()
    deck = uniq(deck_numbers(a.deck)) if a.deck else []
    rep = uniq(report_numbers(a.report)) if a.report else []
    out = dict(deck_only=[], report_only=[], close=[], untraced=[])
    if deck and rep:
        out["deck_only"] = [x for x in deck if not any(same(x, y) for y in rep)]
        out["report_only"] = [y for y in rep if (y["dec"] > 0 or abs(y["v"]) >= 100) and not any(same(y, x) for x in deck)]
        for x in deck:
            for y in rep:
                if not same(x, y) and x["v"] and abs(x["v"] - y["v"]) <= 0.02 * abs(x["v"]) and (x["dec"] or y["dec"] or abs(x["v"]) >= 100):
                    out["close"].append((x, y))
    if a.data:
        vals, nfiles = data_values(a.data)
        print(f"data: {len(vals)} distinct values in {nfiles} files")
        out["untraced"] = [x for x in uniq(deck + rep) if not in_data(x, vals)]

    def line(x):
        return f"  {x['tok']:>12s}  {x['where']:<28s} ...{x['ctx']}..."
    if deck and rep:
        print(f"\n1a. on the slides, not in the report ({len(out['deck_only'])})")
        for x in out["deck_only"][:60]:
            print(line(x))
        print(f"\n1b. in the report, not in the talk ({len(out['report_only'])}; fine for details the talk leaves out)")
        for x in out["report_only"][:60]:
            print(line(x))
        print(f"\n2. close but not equal, within 2% ({len(out['close'])}): the same quantity, or a slip")
        for x, y in out["close"][:40]:
            print(f"  {x['tok']} ({x['where']}: ...{x['ctx'][:50]}...)  vs  {y['tok']} ({y['where']}: ...{y['ctx'][:50]}...)")
    if a.data:
        print(f"\n3. matching no value in the data files ({len(out['untraced'])}): derived, from a paper, or wrong")
        for x in out["untraced"][:80]:
            print(line(x))
    if a.json:
        json.dump(out, open(a.json, "w", encoding="utf-8"), indent=1, default=str)
        print("wrote", a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())

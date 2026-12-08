r"""check_report.py: checks the LaTeX report against the instructor's rules, before submission.

    python check_report.py report [--bib related-work/references.bib] [--json report_check.json]

FAIL  a required section missing or out of order; an abstract of 150 words or more; no list of contributions in
      the introduction; a cited key missing from the BibTeX file, or cited but not downloaded into related-work/;
      \missing{} gaps left; LaTeX errors, undefined citations or references, or missing figures in the last build
WARN  a technical subsection missing (design and representation, design space, mapping to performance, metrics,
      optimization, sim-to-real gap); no algorithm in pseudocode; few equations in the technical details; fewer than
      5 works cited in the related work; no citation in the comparison; no table or figure in the ablations; a figure
      or table never referred to; figure colors outside blue, grey and black; a file with more than one section;
      sales words; a build older than the sources

The bibliography defaults to related-work/references.bib next to the report folder (else report/references.bib).
"""
import argparse
import io
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sources  # noqa: E402

REQ = [("introduction", "Introduction", r"introduction", None),
       ("related", "Related work", r"related work|state of the art|prior work|background", r"compar"),
       ("overview", "Method overview", r"overview", None),
       ("technical", "Technical details", r"technical|method|approach|formulation", r"overview"),
       ("results", "Results", r"result|experiment|evaluation", r"compar"),
       ("comparison", "Comparison to the state of the art", r"compar", None),
       ("ablations", "Ablations", r"ablation", None),
       ("conclusions", "Conclusions", r"conclusion", None),
       ("future", "Future work", r"future", None)]
TECH = [("representation", "Design and representation", r"represent|the design\b|design model|parametri"),
        ("design-space", "Design space", r"design space|search space|parameter space"),
        ("mapping", "Mapping to performance (simulation)", r"simulat|mapping|forward|performance model|surrogate"),
        ("metrics", "Performance metrics", r"metric|objective"),
        ("optimization", "Optimization / inverse design", r"optimi|inverse"),
        ("sim2real", "Sim-to-real gap", r"sim.?to.?real|sim2real|reality gap|real.?world|fabricat")]
FILLER = (r"revolution|game[- ]?chang|cutting[- ]edge|seamless|unlock|unleash|leverag|empower|groundbreaking|"
          r"supercharg|the power of|journey|delv|harness|next[- ]level|paradigm shift")
CITE = re.compile(r"\\(?:no)?cite(?:p|t|alp|alt|author|year|yearpar)?\*?(?:\[[^\]]*\]){0,2}\{([^}]*)\}")


def strip_comments(t):
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in t.splitlines())


def words_of(t):
    t = re.sub(r"\$[^$]*\$", " M ", t)
    t = re.sub(r"\\(?:cite\w*|ref|cref|Cref|label|eqref)\*?(\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t)
    t = t.replace("{", " ").replace("}", " ").replace("~", " ")
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-.]*", t)


def off_theme_fraction(path):
    """Fraction of pixels that are saturated and not blue (the theme is blue, grey and black)."""
    try:
        import numpy as np
        from PIL import Image
        if path.lower().endswith(".pdf"):
            import fitz
            with fitz.open(path) as d:
                pix = d[0].get_pixmap(dpi=60)
                im = Image.open(io.BytesIO(pix.tobytes("png")))
        else:
            im = Image.open(path)
        im = im.convert("RGB")
        im.thumbnail((200, 200))
        hsv = np.asarray(im.convert("HSV"), float) / 255
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        return float(((s > 0.35) & (v > 0.25) & ~((h >= 0.47) & (h <= 0.75))).mean())
    except Exception:
        return None


def find_image(folder, name):
    p = os.path.join(folder, name)
    for ext in ("", ".pdf", ".png", ".jpg", ".jpeg", ".eps"):
        if os.path.exists(p + ext):
            return p + ext
    return None


def check(folder, bib=None):
    folder = os.path.abspath(folder)
    rep = dict(folder=folder, sections=[], technical={}, problems=[], abstract_words=None)
    out = rep["problems"]

    def flag(level, msg):
        out.append(dict(level=level, msg=msg))

    main = os.path.join(folder, "main.tex")
    if not os.path.exists(main):
        flag("FAIL", "no main.tex")
        return rep
    mtext = strip_comments(open(main, encoding="utf-8", errors="replace").read())
    files = []
    for name in re.findall(r"\\(?:input|include)\{([^}]+)\}", mtext):
        p = os.path.normpath(os.path.join(folder, name if name.endswith(".tex") else name + ".tex"))
        if not os.path.exists(p):
            flag("FAIL", f"main.tex inputs {name}, which does not exist")
            continue
        files.append(p)
    if not files:
        flag("FAIL", "main.tex inputs no section files: the instructor asks for one file per section")
    texts = {p: strip_comments(open(p, encoding="utf-8", errors="replace").read()) for p in files}
    full = mtext + "\n" + "\n".join(texts[p] for p in files)
    # sections and subsections, in document order
    heads = []
    for p in files:
        t = texts[p]
        n_sec = 0
        for m in re.finditer(r"\\(section|subsection)\*?\{([^}]*)\}", t):
            heads.append(dict(kind=m.group(1), title=m.group(2).strip(), file=os.path.relpath(p, folder), path=p, pos=m.start()))
            n_sec += m.group(1) == "section"
        if n_sec > 1:
            flag("WARN", f"{os.path.relpath(p, folder)} holds {n_sec} sections: the instructor asks for one file per section")
    for k, h in enumerate(heads):                               # the text under each heading, up to the next one
        t = texts[h["path"]]
        nxt = heads[k + 1] if k + 1 < len(heads) else None
        h["i"], h["text"] = k, t[h["pos"]:nxt["pos"] if nxt and nxt["path"] == h["path"] else len(t)]
    secs = [h for h in heads if h["kind"] == "section"]

    def section_text(i):
        a = secs[i]["i"]
        b = secs[i + 1]["i"] if i + 1 < len(secs) else len(heads)
        return "".join(h["text"] for h in heads[a:b])
    found = {}
    for tag, label, pat, excl in REQ:
        for i, h in enumerate(secs):
            if re.search(pat, h["title"], re.I) and not (excl and re.search(excl, h["title"], re.I)):
                found[tag] = i
                break
        rep["sections"].append(dict(tag=tag, label=label, title=secs[found[tag]]["title"] if tag in found else None,
                                    file=secs[found[tag]]["file"] if tag in found else None))
        if tag not in found:
            flag("FAIL", f"no section '{label}' (a \\section whose title names it)")
    idx = [found[t] for t, *_ in REQ if t in found]
    if idx != sorted(idx):
        flag("FAIL", "sections out of the required order: " + ", ".join(secs[i]["title"] for i in idx))
    # abstract
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", full, re.S)
    if not m:
        flag("FAIL", "no abstract (\\begin{abstract} ... \\end{abstract})")
    else:
        n = len(words_of(re.sub(r"\\missing\{[^}]*\}", " ", m.group(1))))
        rep["abstract_words"] = n
        if n >= 150:
            flag("FAIL", f"abstract of {n} words: it must be under 150")
        elif n < 60 and "\\missing" not in m.group(1):
            flag("WARN", f"abstract of only {n} words: give the problem, the approach and the main result in numbers")
    # introduction: list of contributions
    if "introduction" in found:
        t = section_text(found["introduction"])
        c = re.search(r"contribution", t, re.I)
        lst = re.search(r"\\begin\{(itemize|enumerate)\}(.*?)\\end\{\1\}", t[c.start():], re.S) if c else None
        if not (c and lst and lst.group(2).count("\\item") >= 2):
            flag("FAIL", "the introduction does not end with a list of contributions (itemize or enumerate, 2 items or more)")
    # technical subsections, between the overview (or technical section) and the results
    lo = found.get("technical", found.get("overview", 0))
    hi = found.get("results", len(secs))
    lo_i = secs[lo]["i"] if secs else 0
    hi_i = secs[hi]["i"] if hi < len(secs) else len(heads)
    titles = [h["title"] for h in heads[lo_i:hi_i]]
    tech_text = "".join(h["text"] for h in heads[lo_i:hi_i])
    for tag, label, pat in TECH:
        hit = next((t for t in titles if re.search(pat, t, re.I)), None)
        rep["technical"][tag] = hit
        if not hit:
            flag("WARN", f"technical details: no subsection on '{label}'"
                 + (" (if there is no gap to discuss, say why in one sentence)" if tag == "sim2real" else ""))
    neq = len(re.findall(r"\\begin\{(?:equation|align|gather|multline)\*?\}|\\\[", tech_text))
    rep["equations_in_technical"] = neq
    if neq < 4:
        flag("WARN", f"{neq} displayed equations in the technical details: formalize the design, the design space, the "
                     f"mapping to performance, the metrics and the optimization problem")
    nalg = len(re.findall(r"\\begin\{algorithm\*?\}", full))
    rep["algorithms"] = nalg
    if nalg == 0:
        flag("WARN", "no algorithm environment: if the project has an algorithm, it must be written as pseudocode")
    # citations and sources
    keys_all = set()
    for m in CITE.finditer(full):
        keys_all.update(k.strip() for k in m.group(1).split(",") if k.strip())
    bibpath = bib or next((p for p in (os.path.join(os.path.dirname(folder), "related-work", "references.bib"),
                                       os.path.join(folder, "references.bib")) if os.path.exists(p)), None)
    rep["bib"] = bibpath
    if not bibpath:
        flag("FAIL", "no BibTeX file: related-work/references.bib")
        entries = {}
    else:
        entries = {e["key"]: e for e in sources.parse_bib(open(bibpath, encoding="utf-8").read())}
        root = os.path.dirname(os.path.abspath(bibpath))
        if os.path.basename(root) != "related-work":
            alt = os.path.join(os.path.dirname(folder), "related-work")
            root = alt if os.path.isdir(alt) else root
        for k in sorted(keys_all):
            if k not in entries:
                flag("FAIL", f"\\cite{{{k}}} has no entry in {os.path.basename(bibpath)}")
                continue
            p = sources.local_path(entries[k], root)
            if not p or not os.path.exists(p):
                flag("FAIL", f"{k} is cited but not downloaded into related-work/ (papers/{k}.pdf or code/{k}/)")
        unused = sorted(set(entries) - keys_all)
        if unused:
            flag("WARN", "BibTeX entries never cited: " + ", ".join(unused[:10]) + ("..." if len(unused) > 10 else ""))
    rep["cited"] = sorted(keys_all)
    if "\\bibliography{" not in mtext:
        flag("FAIL", "main.tex has no \\bibliography{...}")
    if "related" in found:
        k = set()
        for m in CITE.finditer(section_text(found["related"])):
            k.update(x.strip() for x in m.group(1).split(",") if x.strip())
        rep["related_cited"] = len(k)
        if len(k) < 5:
            flag("WARN", f"the related work cites {len(k)} works: cover the state of the art for the problem and the related methods")
    if "comparison" in found and not CITE.search(section_text(found["comparison"])):
        flag("WARN", "the comparison cites no work: compare with the state of the art named in the related work")
    if "ablations" in found and not re.search(r"\\begin\{(table|figure|tabular)", section_text(found["ablations"])):
        flag("WARN", "the ablations section has no table or figure")
    # figures and tables
    refs = set()
    for m in re.finditer(r"\\(?:ref|cref|Cref|autoref|eqref|pageref)\{([^}]*)\}", full):
        refs.update(x.strip() for x in m.group(1).split(","))
    nfig = 0
    for env in ("figure", "table"):
        for m in re.finditer(r"\\begin\{%s\*?\}(.*?)\\end\{%s\*?\}" % (env, env), full, re.S):
            body = m.group(1)
            if "\\missing" in body and "\\includegraphics" not in body:
                continue
            lab = re.search(r"\\label\{([^}]*)\}", body)
            what = f"{env} '{lab.group(1)}'" if lab else f"a {env}"
            if "\\caption" not in body:
                flag("WARN", f"{what} has no caption")
            if not lab:
                flag("WARN", f"{what} has no label, so it cannot be referred to")
            elif lab.group(1) not in refs:
                flag("WARN", f"{what} is never referred to in the text")
            for g in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", body):
                nfig += 1
                p = find_image(folder, g)
                if not p:
                    flag("FAIL", f"figure file not found: {g}")
                    continue
                frac = off_theme_fraction(p)
                if frac is not None and frac > 0.004:
                    flag("WARN", f"{g}: {100 * frac:.0f}% of its pixels are colors outside blue, grey and black")
    rep["figures"] = nfig
    # gaps, placeholders, wording
    gaps = len(re.findall(r"\\missing\{", full))
    rep["missing_marks"] = gaps
    if gaps:
        flag("FAIL", f"{gaps} gaps still marked \\missing{{...}}")
    todo = re.findall(r"\bTODO\b|\bTBD\b|XXX|\?\?", full)
    if todo:
        flag("WARN", f"{len(todo)} placeholders (TODO, TBD, XXX, ??) left")
    fil = re.search(FILLER, full, re.I)
    if fil:
        flag("WARN", f"sales words in the text ('{fil.group(0)}...'): say it plainly")
    # the last build
    log, pdf = os.path.join(folder, "main.log"), os.path.join(folder, "main.pdf")
    if os.path.exists(log):
        newest = max(os.path.getmtime(p) for p in files + [main])
        if os.path.getmtime(log) < newest:
            flag("WARN", "the last build is older than the sources: run build_report.py again")
        lt = open(log, encoding="utf-8", errors="replace").read()
        for kind, pat in (("citations", r"Citation `([^']+)' .*undefined"), ("references", r"Reference `([^']+)' .*undefined")):
            u = sorted(set(re.findall(pat, lt)))
            if u:
                flag("FAIL", f"undefined {kind} in the last build: " + ", ".join(u[:8]))
        if re.search(r"^! ", lt, re.M):
            flag("FAIL", "the last build had LaTeX errors: run build_report.py and fix them")
        m = re.search(r"Output written on .*?\((\d+) pages?", lt)
        rep["pages"] = int(m.group(1)) if m else None
    else:
        flag("WARN", "not built yet: run build_report.py")
    if not os.path.exists(pdf):
        rep["pages"] = None
    return rep


def show(rep):
    print(rep["folder"])
    print("\nrequired sections")
    for s in rep["sections"]:
        print(f"  {s['label']:36s} " + (f"{s['file']}: {s['title']}" if s["title"] else "NOT FOUND"))
    print("technical details")
    for tag, label, _ in TECH:
        t = rep["technical"].get(tag)
        print(f"  {label:36s} " + (t if t else "not found"))
    print(f"\nabstract: {rep['abstract_words']} words (under 150)   equations in the technical details: "
          f"{rep.get('equations_in_technical')}   algorithms: {rep.get('algorithms')}   figures: {rep.get('figures')}")
    print(f"cited works: {len(rep.get('cited', []))} ({rep.get('related_cited', 0)} in the related work)   "
          f"pages: {rep.get('pages')}   \\missing marks: {rep.get('missing_marks')}")
    print()
    for level in ("FAIL", "WARN"):
        for p in rep["problems"]:
            if p["level"] == level:
                print(f"{level} {p['msg']}")
    nf = sum(p["level"] == "FAIL" for p in rep["problems"])
    nw = sum(p["level"] == "WARN" for p in rep["problems"])
    print(f"\n{nf} FAIL, {nw} WARN")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--bib", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rep = check(a.folder, a.bib)
    show(rep)
    if a.json:
        json.dump(rep, open(a.json, "w", encoding="utf-8"), indent=1)
        print("wrote", a.json)
    sys.exit(1 if any(p["level"] == "FAIL" for p in rep["problems"]) else 0)


if __name__ == "__main__":
    main()

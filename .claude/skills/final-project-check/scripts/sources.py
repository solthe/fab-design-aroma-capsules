"""sources.py: the papers and code of the state of the art and related work, downloaded into the project folder.

    python sources.py check related-work/references.bib [--cited report/sections/*.tex]
        every entry has its local file; each PDF is readable and its first pages contain the entry's title;
        with --cited, every \\cite{key} in those files has an entry. Exit code 1 if anything is missing.
    python sources.py fetch related-work/references.bib
        downloads what can be downloaded without a login: arXiv papers (eprint field, or an arxiv.org url or doi),
        direct links to PDFs (url or pdf field ending in .pdf), and code (git clone of a github, gitlab or
        bitbucket url, for @software entries or entries whose file field starts with code/). Lists the rest with
        the link to download them by hand (MIT Libraries for paywalled papers). Never overwrites a file.

Layout (shared by the presentation, report and self-check skills):
    related-work/references.bib          one BibTeX entry per paper or code base
    related-work/papers/<key>.pdf        file = {papers/<key>.pdf}
    related-work/code/<key>/             file = {code/<key>}, url = {https://github.com/...}, note = {commit <hash>}
Ask the team before downloading: list what will be fetched and from where.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import urllib.request

UA = "Mozilla/5.0 (course project source fetcher; python urllib)"


# ---------------------------------------------------------------------------------------------- BibTeX

def parse_bib(text):
    entries, i = [], 0
    head = re.compile(r"@(\w+)\s*\{")
    while True:
        m = head.search(text, i)
        if not m:
            return entries
        typ, j, depth, k = m.group(1).lower(), m.end(), 1, m.end()
        while k < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[k], 0)
            k += 1
        i = k
        if typ in ("comment", "preamble", "string"):
            continue
        key, _, rest = text[j:k - 1].partition(",")
        e = dict(type=typ, key=key.strip())
        e.update(parse_fields(rest))
        entries.append(e)


def parse_fields(s):
    out, i = {}, 0
    name_re = re.compile(r"[\s,]*([A-Za-z_\-]+)\s*=\s*")
    while i < len(s):
        m = name_re.match(s, i)
        if not m:
            break
        name, i = m.group(1).lower(), m.end()
        if i < len(s) and s[i] == "{":
            depth, j = 0, i
            while j < len(s):
                depth += {"{": 1, "}": -1}.get(s[j], 0)
                if depth == 0:
                    break
                j += 1
            val, i = s[i + 1:j], j + 1
        elif i < len(s) and s[i] == '"':
            j = i + 1
            while j < len(s) and not (s[j] == '"' and s[j - 1] != "\\"):
                j += 1
            val, i = s[i + 1:j], j + 1
        else:
            m2 = re.compile(r"[^,\s}]+").match(s, i)
            val, i = (m2.group(0), m2.end()) if m2 else ("", i + 1)
        out[name] = re.sub(r"\s+", " ", val).strip()
    return out


def words(t):
    t = re.sub(r"\\[a-zA-Z]+\s*", " ", t or "")
    t = re.sub(r"[{}$\\^_~]", "", t).lower()
    return [w for w in re.findall(r"[a-z0-9]+", t) if len(w) > 2]


def local_path(e, root):
    f = e.get("file", "")
    if f:
        f = f.split(";")[0]
        if f.count(":") >= 2:                 # JabRef/Zotero style  ":path/to/file.pdf:PDF"
            f = f.split(":")[1]
        return os.path.normpath(os.path.join(root, f))
    for c in (os.path.join(root, "papers", e["key"] + ".pdf"), os.path.join(root, "code", e["key"])):
        if os.path.exists(c):
            return c
    return None


def pdf_text(path, pages=2):
    try:
        import fitz
        with fitz.open(path) as d:
            return " ".join(d[i].get_text() for i in range(min(pages, len(d))))
    except ImportError:
        pass
    try:
        from pypdf import PdfReader
        r = PdfReader(path)
        return " ".join((r.pages[i].extract_text() or "") for i in range(min(pages, len(r.pages))))
    except ImportError:
        return None


# ---------------------------------------------------------------------------------------------- check

def check(bib, cited=None):
    root = os.path.dirname(os.path.abspath(bib))
    entries = parse_bib(open(bib, encoding="utf-8").read())
    bad = 0
    print(f"{bib}: {len(entries)} entries\n")
    print(f"{'key':24s} {'status':8s} what")
    for e in entries:
        p = local_path(e, root)
        title = e.get("title", "")
        if not p or not os.path.exists(p):
            status, what = "MISSING", f"no local file (expected papers/{e['key']}.pdf or code/{e['key']}/)"
            bad += 1
        elif os.path.isdir(p):
            n = sum(len(fs) for _, _, fs in os.walk(p))
            status = "OK" if n else "EMPTY"
            what = f"code, {n} files" + (f", {e['note']}" if "commit" in e.get("note", "") else
                                          ", add note = {commit <hash>}" if n else "")
            bad += status != "OK"
        else:
            with open(p, "rb") as f:
                magic = f.read(5)
            if magic != b"%PDF-":
                status, what = "NOT PDF", f"{os.path.relpath(p, root)} is not a PDF (a saved web page?)"
                bad += 1
            else:
                txt = pdf_text(p)
                tw = words(title)
                if txt is None:
                    status, what = "OK?", "PDF present; install pymupdf or pypdf to check its title"
                elif not tw:
                    status, what = "OK?", "PDF present; the entry has no title"
                else:
                    have = set(words(re.sub(r"-\s*\n\s*", "", txt)))
                    frac = sum(w in have for w in tw) / len(tw)
                    status = "OK" if frac >= 0.6 else "TITLE?"
                    what = f"{os.path.relpath(p, root)}, {frac:.0%} of the title words on its first pages"
                    if status != "OK":
                        what += ": is it the right paper? (or a scan without text)"
        print(f"{e['key'][:24]:24s} {status:8s} {what}")
        for f in ("title", "year"):
            if not e.get(f):
                print(f"{'':24s} {'':8s} entry has no {f}")
        if not (e.get("author") or e.get("organization") or e.get("institution")):
            print(f"{'':24s} {'':8s} entry has no author")
    if cited:
        keys = {e["key"] for e in entries}
        used = set()
        for pat in cited:
            for f in glob.glob(pat):
                for m in re.finditer(r"\\(?:no)?cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", open(f, encoding="utf-8").read()):
                    used.update(k.strip() for k in m.group(1).split(",") if k.strip())
        missing = sorted(used - keys)
        print(f"\ncited keys: {len(used)}; without a BibTeX entry: {', '.join(missing) if missing else 'none'}")
        unused = sorted(keys - used)
        if unused:
            print("entries never cited: " + ", ".join(unused))
        bad += len(missing)
    print(f"\n{bad} problem(s)" if bad else "\nall sources are local")
    return bad


# ---------------------------------------------------------------------------------------------- fetch

def arxiv_id(e):
    for f in ("eprint", "url", "doi", "pdf"):
        v = e.get(f, "")
        m = re.search(r"(?:arxiv\.org/(?:abs|pdf)/|arxiv\.|^)(\d{4}\.\d{4,5}(?:v\d+)?)", v, re.I)
        if m and (f == "eprint" or "arxiv" in v.lower()):
            return m.group(1)
    return None


def download(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    if not data.startswith(b"%PDF-"):
        raise ValueError("the link did not return a PDF (probably a web page or a login)")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as f:
        f.write(data)
    return len(data)


def fetch(bib):
    root = os.path.dirname(os.path.abspath(bib))
    entries = parse_bib(open(bib, encoding="utf-8").read())
    by_hand = []
    for e in entries:
        p = local_path(e, root)
        if p and os.path.exists(p):
            print(f"{e['key']}: already local")
            continue
        url = e.get("url", "") or e.get("code", "")
        is_code = e["type"] == "software" or e.get("file", "").startswith("code/") or "code" in e
        if is_code and re.search(r"github\.com|gitlab\.com|bitbucket\.org", url):
            dest = os.path.join(root, "code", e["key"])
            if not shutil.which("git"):
                by_hand.append((e, f"install git, or download the repository zip from {url} into code/{e['key']}/"))
                continue
            r = subprocess.run(["git", "clone", "--depth", "1", url, dest], capture_output=True, text=True)
            if r.returncode:
                by_hand.append((e, f"git clone failed: {r.stderr.strip()[-200:]}"))
                continue
            commit = subprocess.run(["git", "-C", dest, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            print(f"{e['key']}: cloned {url} at commit {commit[:12]} -> code/{e['key']}/  "
                  f"(add file = {{code/{e['key']}}}, note = {{commit {commit[:12]}}})")
            continue
        dest = os.path.join(root, "papers", e["key"] + ".pdf")
        aid = arxiv_id(e)
        links = ([f"https://arxiv.org/pdf/{aid}"] if aid else []) + \
                [v for v in (e.get("pdf", ""), e.get("url", "")) if v.lower().split("?")[0].endswith(".pdf")]
        done = False
        for link in links:
            try:
                n = download(link, dest)
                print(f"{e['key']}: downloaded {link} ({n / 1e6:.1f} MB) -> papers/{e['key']}.pdf  "
                      f"(add file = {{papers/{e['key']}.pdf}})")
                done = True
                break
            except Exception as ex:                                  # try the next link
                print(f"{e['key']}: {link}: {type(ex).__name__}: {str(ex)[:120]}")
        if not done:
            doi = e.get("doi", "")
            hint = (f"open https://libproxy.mit.edu/login?url=https://doi.org/{doi} (MIT login) or the authors' page"
                    if doi else f"find the PDF (arXiv, the authors' page; {url or 'no url in the entry'})")
            by_hand.append((e, hint + f", and save it as related-work/papers/{e['key']}.pdf"))
    if by_hand:
        print("\nto download by hand:")
        for e, hint in by_hand:
            print(f"  {e['key']}: {e.get('title', '')[:70]}\n      {hint}")
    print("\nthen run:  python sources.py check " + bib)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check", "fetch"])
    ap.add_argument("bib")
    ap.add_argument("--cited", nargs="*", help="files (globs) whose \\cite keys must all be in the bib")
    a = ap.parse_args()
    if a.command == "check":
        sys.exit(1 if check(a.bib, a.cited) else 0)
    fetch(a.bib)


if __name__ == "__main__":
    main()

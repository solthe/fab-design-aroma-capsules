"""build_report.py: compiles the report to PDF and lists what LaTeX complained about.

    python build_report.py report            Tectonic if found, else pdflatex, bibtex, pdflatex, pdflatex -> report/main.pdf
    python build_report.py report --zip      also writes report.zip (sources, figures, references.bib) for Overleaf

Before compiling it copies ../related-work/references.bib (next to the report folder) to report/references.bib, so
the bibliography is always the downloaded-sources file. Tectonic (one small program that fetches the packages it
needs and runs BibTeX itself) is looked for on the PATH, in $TECTONIC and in tools/tectonic/ of the project folder;
pdflatex on the PATH and in the usual MiKTeX, TeX Live and MacTeX folders. Without either: upload report.zip to
Overleaf (New Project > Upload Project) and compile there.
Exit code 1 when there are LaTeX errors, undefined citations or references, or missing figures.
"""
import argparse
import glob
import os
import platform
import re
import shutil
import subprocess
import sys
import zipfile


def find(tool):
    p = shutil.which(tool)
    if p:
        return p
    home = os.path.expanduser("~")
    exe = tool + (".exe" if platform.system() == "Windows" else "")
    cands = [os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "MiKTeX", "miktex", "bin", "x64", exe),
             os.path.join("C:\\Program Files", "MiKTeX", "miktex", "bin", "x64", exe),
             os.path.join(home, "AppData", "Local", "Programs", "MiKTeX", "miktex", "bin", "x64", exe),
             "/Library/TeX/texbin/" + tool, "/usr/local/bin/" + tool, "/usr/bin/" + tool]
    cands += sorted(glob.glob("C:\\texlive\\*\\bin\\windows\\" + exe) + glob.glob("C:\\texlive\\*\\bin\\win32\\" + exe), reverse=True)
    cands += sorted(glob.glob("/usr/local/texlive/*/bin/*/" + tool), reverse=True)
    return next((c for c in cands if c and os.path.exists(c)), None)


def find_tectonic(folder):
    """Tectonic: one small program that fetches the LaTeX packages it needs and runs BibTeX itself."""
    p = os.environ.get("TECTONIC") or shutil.which("tectonic")
    if p:
        return p
    exe = "tectonic.exe" if platform.system() == "Windows" else "tectonic"
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.path.join(d, "tools", "tectonic", exe) for d in (os.path.dirname(folder), os.path.join(here, "..", ".."),
                                                                os.path.join(here, ".."))]
    cands += [os.path.expanduser("~/.cargo/bin/" + exe), "/opt/homebrew/bin/tectonic", "/usr/local/bin/tectonic"]
    return next((os.path.abspath(c) for c in cands if os.path.exists(c)), None)


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace", timeout=300)
    return r.returncode, r.stdout + r.stderr


def sync_bib(folder):
    src = os.path.join(os.path.dirname(os.path.abspath(folder)), "related-work", "references.bib")
    dst = os.path.join(folder, "references.bib")
    if os.path.exists(src):
        body = open(src, encoding="utf-8").read()
        with open(dst, "w", encoding="utf-8", newline="\n") as f:
            f.write("% COPY of ../related-work/references.bib, made by build_report.py. Edit that file, not this one.\n" + body)
        print("bibliography: copied related-work/references.bib")
    elif os.path.exists(dst):
        print("bibliography: using report/references.bib (no related-work/references.bib next to the report folder)")
    else:
        print("bibliography: none found; create related-work/references.bib")


def make_zip(folder):
    out = os.path.join(os.path.dirname(os.path.abspath(folder)), "report.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(folder):
            for f in files:
                if f.endswith((".tex", ".bib", ".bst", ".cls", ".sty", ".pdf", ".png", ".jpg", ".jpeg", ".eps")) and f != "main.pdf":
                    p = os.path.join(root, f)
                    z.write(p, os.path.relpath(p, folder))
    print("wrote", out, "(upload it to Overleaf: New Project > Upload Project)")


def log_report(folder):
    log = os.path.join(folder, "main.log")
    if not os.path.exists(log):
        return ["no main.log"], []
    t = open(log, encoding="utf-8", errors="replace").read()
    errors = re.findall(r"^(?:! .*|.*:\d+: .*)$", t, re.M)
    warns = []
    cites = sorted(set(re.findall(r"Citation `([^']+)' .*undefined", t)))
    refs = sorted(set(re.findall(r"Reference `([^']+)' .*undefined", t)))
    figs = sorted(set(re.findall(r"File `([^']+)' not found", t)))
    if cites:
        errors.append("undefined citations: " + ", ".join(cites))
    if refs:
        errors.append("undefined references: " + ", ".join(refs))
    if figs:
        errors.append("files not found: " + ", ".join(figs))
    for m in re.finditer(r"Overfull \\hbox \(([\d.]+)pt too wide\)[^\n]*lines (\d+)--(\d+)", t):
        if float(m.group(1)) > 10:
            warns.append(f"overfull line, {float(m.group(1)):.0f} pt too wide (source lines {m.group(2)}-{m.group(3)})")
    m = re.search(r"Output written on .*?\((\d+) pages?", t)
    if m:
        warns.insert(0, f"{m.group(1)} pages")
    return errors, warns


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--zip", action="store_true")
    ap.add_argument("--engine", default="auto", choices=["auto", "tectonic", "pdflatex"],
                    help="auto: Tectonic if found, else pdflatex and bibtex")
    a = ap.parse_args()
    folder = os.path.abspath(a.folder)
    if not os.path.exists(os.path.join(folder, "main.tex")):
        sys.exit(f"no main.tex in {folder}: start with new_report.py")
    sync_bib(folder)
    if a.zip:
        make_zip(folder)
    tect = find_tectonic(folder) if a.engine in ("auto", "tectonic") else None
    if tect:
        print("engine: tectonic (" + tect + ")")
        code, out = run([tect, "main.tex", "--keep-logs", "--keep-intermediates"], folder)
        errs, warns = log_report(folder)
        if code != 0:
            print("tectonic stopped with errors:")
            for line in [l for l in out.splitlines() if l.startswith("error") or ": error" in l][:15] or out.strip().splitlines()[-15:]:
                print("  " + line)
            sys.exit(1)
        print(f"built {os.path.join(folder, 'main.pdf')}")
        for w in warns:
            print("  " + w)
        for e in errs:
            print("  ERROR " + e)
        sys.exit(1 if errs else 0)
    if a.engine == "tectonic":
        sys.exit("tectonic not found: see https://tectonic-typesetting.github.io (or use --engine pdflatex)")
    tex, bib = find("pdflatex"), find("bibtex")
    if not tex or not bib:
        print("No LaTeX found. The lightest option is Tectonic, one program that fetches what it needs:")
        print("  Windows: download tectonic-*-x86_64-pc-windows-msvc.zip from")
        print("           https://github.com/tectonic-typesetting/tectonic/releases and put tectonic.exe on the PATH")
        print("           (or in tools/tectonic/ in the project folder)")
        print("  macOS:   brew install tectonic        Linux: conda install -c conda-forge tectonic")
        print("Or compile on Overleaf:  python build_report.py " + a.folder + " --zip, then upload report.zip.")
        sys.exit(2)
    opts = ["-interaction=nonstopmode", "-file-line-error", "-halt-on-error"]
    if "miktex" in tex.lower():
        opts.append("--disable-installer")          # a missing package fails with its name instead of opening a dialog
    steps = [([tex] + opts + ["main.tex"], "pdflatex"), ([bib, "main"], "bibtex"),
             ([tex] + opts + ["main.tex"], "pdflatex"), ([tex] + opts + ["main.tex"], "pdflatex")]
    for cmd, name in steps:
        code, out = run(cmd, folder)
        if code != 0 and name == "pdflatex":
            errs, _ = log_report(folder)
            print(f"{name} stopped with errors:")
            for e in errs[:15]:
                print("  " + e)
            if "not checked for MiKTeX updates" in out or "finish the setup" in out:
                print("  MiKTeX is installed but not set up. Open the MiKTeX Console, check for updates and install them,")
                print("  and set 'Install missing packages on-the-fly' to Always (Settings). Then build again; or compile on")
                print("  Overleaf:  python build_report.py " + a.folder + " --zip")
            elif errs == ["no main.log"] or not errs:
                print("  " + "\n  ".join(out.strip().splitlines()[-15:]))
            miss = re.findall(r"File `([^']+\.(?:sty|cls|bst|def))' not found", out + open(os.path.join(folder, "main.log"), encoding="utf-8", errors="replace").read()
                              if os.path.exists(os.path.join(folder, "main.log")) else out)
            if miss:
                print("missing LaTeX packages: " + ", ".join(sorted(set(miss))) + " (install them with the MiKTeX Console, "
                      "tlmgr install <name>, or compile on Overleaf)")
            sys.exit(1)
        if code != 0 and name == "bibtex":
            print("bibtex reported problems:\n  " + "\n  ".join(l for l in out.splitlines() if re.search(r"error|Warning|I didn't find", l, re.I))[:1500])
    errs, warns = log_report(folder)
    print(f"built {os.path.join(folder, 'main.pdf')}")
    for w in warns:
        print("  " + w)
    for e in errs:
        print("  ERROR " + e)
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()

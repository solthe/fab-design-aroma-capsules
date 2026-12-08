"""new_report.py: starts the report from the course template (one file per section).

    python new_report.py report --title "Stiffest truss beam in 40 tests" --authors "Ana Chen, Ben Okafor, Carla Silva"

Copies the template into the folder given (report/ in the team's project folder): main.tex, sections/00-abstract.tex
... sections/09-future-work.tex, figures/. Fills in the title and the authors. Never overwrites an existing file
unless --force is given. Every gap is marked \\missing{...}; check_report.py counts the ones left.
"""
import argparse
import os
import shutil
import sys

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "template")


def tex_escape(s):
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}")):
        s = s.replace(a, b)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--title", default=None)
    ap.add_argument("--authors", default=None, help="comma-separated names")
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    a = ap.parse_args()
    made, kept = [], []
    for root, _, files in os.walk(TEMPLATE):
        rel = os.path.relpath(root, TEMPLATE)
        os.makedirs(os.path.join(a.folder, rel), exist_ok=True)
        for f in files:
            dst = os.path.normpath(os.path.join(a.folder, rel, f))
            if os.path.exists(dst) and not a.force:
                kept.append(dst)
                continue
            shutil.copyfile(os.path.join(root, f), dst)
            made.append(dst)
    os.makedirs(os.path.join(a.folder, "figures"), exist_ok=True)
    main_tex = os.path.normpath(os.path.join(a.folder, "main.tex"))
    if main_tex in made:
        s = open(main_tex, encoding="utf-8").read()
        if a.title:
            s = s.replace(r"\title{Project title}", r"\title{" + tex_escape(a.title) + "}")
        if a.authors:
            names = [tex_escape(n.strip()) for n in a.authors.split(",") if n.strip()]
            s = s.replace(r"\author{First Member \and Second Member \and Third Member}", r"\author{" + r" \and ".join(names) + "}")
        open(main_tex, "w", encoding="utf-8", newline="\n").write(s)
    print(f"{len(made)} files written to {a.folder}" + (f"; {len(kept)} existing files kept (use --force to replace)" if kept else ""))
    for p in kept:
        print("  kept " + p)
    print("next: write the sections, then  python build_report.py " + a.folder + "  and  python check_report.py " + a.folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())

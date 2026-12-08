"""Render REPORT.md and sim/EXPERIMENTS.md as standalone HTML pages inside walkthrough/ (for GitHub Pages or any
static host), copying the figures they embed. Run from fab/: python sim/export_site_docs.py"""
import re, shutil, pathlib, markdown
ROOT = pathlib.Path(__file__).resolve().parent.parent; OUT = ROOT / "walkthrough"
CSS = """body{margin:0;background:#fff;color:#1d1424;font:16px/1.6 Inter,system-ui,sans-serif}
main{max-width:960px;margin:0 auto;padding:32px 20px 64px}
h1,h2,h3{font-family:Fraunces,Georgia,serif;line-height:1.15;letter-spacing:-.01em}h1{font-size:38px}h2{font-size:28px;margin-top:2em}
a{color:#5b3aa0}img{max-width:100%;border:1px solid #e6dfeb;border-radius:8px}
table{border-collapse:collapse;font-size:14px;display:block;overflow-x:auto;margin:1em 0}th,td{border-bottom:1px solid #e6dfeb;padding:6px 8px;text-align:left;vertical-align:top}
code{background:#f4eef8;padding:1px 4px;border-radius:4px;overflow-wrap:anywhere}pre{background:#f4eef8;padding:12px;overflow-x:auto;border-radius:8px}
nav{background:#2b1638;padding:12px 20px}nav a{color:#fff;margin-right:18px;text-decoration:none}
@media(prefers-color-scheme:dark){body{background:#140b1b;color:#f1ebf5}a{color:#c9b0f0}code,pre{background:#241631}th,td{border-color:#33253f}img{background:#fff}}"""
GH = "https://github.com/solthe/fab-design-aroma-capsules/blob/sim-v2/"
def render(src, dst, title, base):
    md = (ROOT / src).read_text()
    figs = set(re.findall(r"\]\(((?:sim/)?runs/v2/(?:figs|anim)/[^)\s]+)\)", md))
    for f in figs:
        p = ROOT / (f if f.startswith("sim/") else "sim/" + f)
        if p.exists():
            (OUT / "figs").mkdir(exist_ok=True); shutil.copy(p, OUT / "figs" / p.name); md = md.replace(f"]({f})", f"](figs/{p.name})")
    md = re.sub(r"\]\((?!https?:|figs/|#)([^)\s]+)\)", lambda m: f"]({GH}{base}{m.group(1)})", md)
    html = markdown.markdown(md, extensions=["tables", "fenced_code", "toc"])
    (OUT / dst).write_text(f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&family=Inter:wght@400;600&display=swap" rel="stylesheet"><style>{CSS}</style></head>
<body><nav><a href="index.html">Interactive walkthrough</a><a href="report.html">Report</a><a href="experiments.html">Experiment log</a></nav><main>{html}</main></body></html>""")
    print("wrote", dst, len(figs), "figures")
render("REPORT.md", "report.html", "Timed aroma capsules: report", "")
render("sim/EXPERIMENTS.md", "experiments.html", "Timed aroma capsules: experiment log", "sim/")

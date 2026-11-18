"""Write viewer.html: a self-contained page with the coverage matrix and full-text search.

Usage: python3 export_viewer.py   (run build_db.py first)
"""
import json, pathlib, sqlite3

ROOT = pathlib.Path(__file__).parent


def main():
    con = sqlite3.connect(ROOT / "papers.db")
    con.row_factory = sqlite3.Row
    ings = [dict(r) for r in con.execute("SELECT id, label FROM ingredients ORDER BY ord")]
    cov = {}
    for r in con.execute("SELECT paper_id, ingredient, value, source FROM coverage"):
        cov.setdefault(r["paper_id"], {})[r["ingredient"]] = r["value"]
    papers = []
    for r in con.execute("SELECT * FROM papers"):
        d = {k: r[k] for k in ("id", "doi", "title", "year", "venue", "authors", "abstract", "cited_by",
                               "cluster", "core", "key_claim", "limitation", "short_label", "oa_url")}
        d["cov"] = cov.get(r["id"], {})
        papers.append(d)
    data = json.dumps({"ingredients": ings, "papers": papers}, ensure_ascii=False)
    html = (ROOT / "viewer_template.html").read_text().replace("/*__DATA__*/null", data)
    (ROOT / "viewer.html").write_text(html)
    print(f"viewer.html: {len(papers)} papers, {sum(p['core'] for p in papers)} core, {len(html)//1024} KB")


if __name__ == "__main__":
    main()

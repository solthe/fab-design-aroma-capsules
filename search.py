"""Search papers.db from the command line (FTS5, BM25 ranking).

Examples
  python3 search.py "sequential aroma release"
  python3 search.py "rupture compression" --covers simulation
  python3 search.py "inverse design" --core
  python3 search.py --matrix            # print the curated coverage matrix

Query syntax is SQLite FTS5: words are ANDed, "quoted phrases", OR, NEAR(a b, 5), prefix*.
"""
import argparse, pathlib, sqlite3, textwrap

DB = pathlib.Path(__file__).parent / "papers.db"
MARK = {1.0: "●", 0.5: "◐", 0.0: "·"}


def matrix(con):
    ings = con.execute("SELECT id FROM ingredients ORDER BY ord").fetchall()
    ings = [i for (i,) in ings]
    print(f"{'paper':44s} " + " ".join(f"{i[:5]:>5s}" for i in ings) + "  sum")
    rows = con.execute("""SELECT p.id, p.short_label FROM papers p WHERE core=1""").fetchall()
    scored = []
    for pid, label in rows:
        vals = dict(con.execute("SELECT ingredient, value FROM coverage WHERE paper_id=?", (pid,)).fetchall())
        scored.append((sum(vals.values()), label, vals))
    for s, label, vals in sorted(scored, key=lambda r: -r[0]):
        print(f"{label[:44]:44s} " + " ".join(f"{MARK[vals[i]]:>5s}" for i in ings) + f"  {s:.1f}")
    print(f"{'THIS PROJECT':44s} " + " ".join(f"{'●':>5s}" for _ in ings) + f"  {len(ings):.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("-n", type=int, default=15)
    ap.add_argument("--core", action="store_true", help="curated core papers only")
    ap.add_argument("--cluster", help="food-science, pharma, hci, metamaterials, microfluidics, mechanics")
    ap.add_argument("--covers", action="append", default=[], help="require an ingredient (repeatable)")
    ap.add_argument("--matrix", action="store_true")
    a = ap.parse_args()
    con = sqlite3.connect(DB)
    if a.matrix:
        return matrix(con)
    if not a.query:
        ap.error("give a query or --matrix")

    sql = """SELECT p.id, p.year, p.title, p.venue, p.doi, p.cluster, p.core, p.key_claim,
                    snippet(papers_fts, 2, '[', ']', '…', 18), bm25(papers_fts, 0, 10.0, 1.0, 0.5, 0.5, 3.0) AS score
             FROM papers_fts JOIN papers p ON p.id = papers_fts.id
             WHERE papers_fts MATCH ?"""
    args = [a.query]
    if a.core:
        sql += " AND p.core = 1"
    if a.cluster:
        sql += " AND p.cluster = ?"
        args.append(a.cluster)
    for ing in a.covers:
        sql += " AND EXISTS (SELECT 1 FROM coverage c WHERE c.paper_id = p.id AND c.ingredient = ? AND c.value > 0)"
        args.append(ing)
    sql += " ORDER BY score LIMIT ?"
    args.append(a.n)

    for i, (pid, year, title, venue, doi, cluster, core, claim, snip, score) in enumerate(con.execute(sql, args), 1):
        star = "★ " if core else ""
        print(f"{i:2d}. {star}{title} ({year}) — {venue} [{cluster}]")
        print(f"    {'https://doi.org/' + doi if doi else pid}")
        text = claim or snip
        if text:
            print(textwrap.fill(text, 100, initial_indent="    ", subsequent_indent="    "))


if __name__ == "__main__":
    main()

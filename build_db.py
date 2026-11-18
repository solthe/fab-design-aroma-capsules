"""Build papers.db (SQLite + FTS5) from raw/openalex/*.json and curation.csv.

Tables
  papers      one row per work (deduplicated on OpenAlex id), with abstract and auto tags
  hits        which harvest query found which paper (provenance)
  coverage    one row per (paper, ingredient): value 0 / 0.5 / 1, source 'auto' or 'curated'
  papers_fts  FTS5 index over title, abstract, venue, authors, notes (BM25 ranking)

Usage: python3 build_db.py
"""
import csv, json, pathlib, re, sqlite3

ROOT = pathlib.Path(__file__).parent
RAW = ROOT / "raw" / "openalex"
DB = ROOT / "papers.db"

# The project's ingredients: a paper covering every column would already be this project.
INGREDIENTS = {
    "edible":     ("Edible / food system",          r"\b(food|edible|chew|gum|confection|candy|chocolate|jelly|beverage|mouth)"),
    "aroma":      ("Aroma or flavor payload",        r"\b(aroma|flavou?r|fragrance|volatile|odou?r|scent|perfume|olfact)"),
    "multi_time": ("Multiple payloads, timed",       r"\b(sequential|two-step|pulsatile|programm?ed release|multiple (ingredients|drugs|actives|payloads|cargo)|delayed release|staged|time-controlled|temporal)"),
    "oral":       ("In-mouth triggers (saliva, chewing)", r"\b(saliva|mastication|chewing|oral processing|in-mouth|in vivo aroma|bite|retronasal)"),
    "simulation": ("Physics model / simulation",     r"\b(simulat|finite element|mass transfer model|mechanistic model|numerical model|computational model|diffusion model|multiphysics)"),
    "inverse":    ("Inverse design / optimization",  r"\b(inverse (design|problem)|topology optimi|design optimi|optimi[sz]ation of (geometry|shape|structure)|automatic differentiation)"),
    "fabricated": ("Fabricated design",              r"\b(3d[- ]print|additive manufactur|printed|microfluidic|fabricat|molding|moulding)"),
}


def abstract(inv):
    if not inv:
        return ""
    words = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in words)


def norm_doi(doi):
    return (doi or "").lower().replace("https://doi.org/", "") or None


def main():
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    con.executescript("""
    CREATE TABLE papers (
      id TEXT PRIMARY KEY, doi TEXT, title TEXT, year INTEGER, venue TEXT, authors TEXT,
      abstract TEXT, cited_by INTEGER, type TEXT, oa_url TEXT, cluster TEXT,
      core INTEGER DEFAULT 0, key_claim TEXT, limitation TEXT, short_label TEXT);
    CREATE TABLE hits (paper_id TEXT, query_id TEXT, query TEXT, rank INTEGER);
    CREATE TABLE coverage (paper_id TEXT, ingredient TEXT, value REAL, source TEXT,
      PRIMARY KEY (paper_id, ingredient));
    CREATE TABLE ingredients (id TEXT PRIMARY KEY, label TEXT, ord INTEGER);
    CREATE VIRTUAL TABLE papers_fts USING fts5(id UNINDEXED, title, abstract, venue, authors, notes,
      tokenize='porter unicode61');
    """)
    for i, (k, (label, _)) in enumerate(INGREDIENTS.items()):
        con.execute("INSERT INTO ingredients VALUES (?,?,?)", (k, label, i))

    seen = {}
    for f in sorted(RAW.glob("*.json")):
        d = json.loads(f.read_text())
        for rank, w in enumerate(d["results"], 1):
            pid = w["id"].rsplit("/", 1)[-1]
            con.execute("INSERT INTO hits VALUES (?,?,?,?)", (pid, d["query_id"], d["query"], rank))
            cluster = d["cluster"]
            if pid in seen:
                if seen[pid] == "seed" and cluster != "seed":
                    con.execute("UPDATE papers SET cluster=? WHERE id=?", (cluster, pid))
                    seen[pid] = cluster
                continue
            seen[pid] = cluster
            loc = w.get("primary_location") or {}
            venue = ((loc.get("source") or {}).get("display_name")) or ""
            authors = "; ".join(a["author"]["display_name"] for a in w.get("authorships", [])[:8])
            con.execute("INSERT INTO papers (id,doi,title,year,venue,authors,abstract,cited_by,type,oa_url,cluster)"
                        " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (pid, norm_doi(w.get("doi")), w.get("title") or "", w.get("publication_year"), venue,
                         authors, abstract(w.get("abstract_inverted_index")), w.get("cited_by_count"),
                         w.get("type"), (w.get("open_access") or {}).get("oa_url"), cluster))

    # automatic tags from title + abstract
    for pid, title, abs_ in con.execute("SELECT id,title,abstract FROM papers").fetchall():
        text = f"{title} {abs_}".lower()
        for k, (_, rx) in INGREDIENTS.items():
            con.execute("INSERT INTO coverage VALUES (?,?,?, 'auto')", (pid, k, 1.0 if re.search(rx, text) else 0.0))

    # curated rows override auto tags and mark the paper as core
    by_doi = dict(con.execute("SELECT doi,id FROM papers WHERE doi IS NOT NULL").fetchall())
    missing = []
    with open(ROOT / "curation.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            pid = by_doi.get(row["doi"].lower()) if row["doi"] else None
            if not pid and not row["doi"]:
                # manual entry (patent or item not indexed by OpenAlex)
                pid = "manual:" + row["short_label"].split(" ·")[0].replace(" ", "")
                con.execute("INSERT INTO papers (id,title,year,venue,oa_url,cluster,abstract,authors)"
                            " VALUES (?,?,?,?,?,?,'','')",
                            (pid, row["title"], int(row["year"]), row["venue"], row["url"], row["cluster"]))
                for k in INGREDIENTS:
                    con.execute("INSERT INTO coverage VALUES (?,?,0,'auto')", (pid, k))
            if not pid:
                missing.append(row["doi"])
                continue
            con.execute("UPDATE papers SET core=1, cluster=?, key_claim=?, limitation=?, short_label=? WHERE id=?",
                        (row["cluster"], row["key_claim"], row["limitation"], row["short_label"], pid))
            for k in INGREDIENTS:
                con.execute("UPDATE coverage SET value=?, source='curated' WHERE paper_id=? AND ingredient=?",
                            (float(row[k]), pid, k))

    con.execute("INSERT INTO papers_fts SELECT id,title,abstract,venue,authors,"
                "coalesce(key_claim,'')||' '||coalesce(limitation,'') FROM papers")
    con.commit()
    n = con.execute("SELECT count(*) FROM papers").fetchone()[0]
    nc = con.execute("SELECT count(*) FROM papers WHERE core=1").fetchone()[0]
    print(f"papers: {n}  core (curated): {nc}  hits: {con.execute('SELECT count(*) FROM hits').fetchone()[0]}")
    if missing:
        print("curation DOIs not in harvest:", missing)


if __name__ == "__main__":
    main()

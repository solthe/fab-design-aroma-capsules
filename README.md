# Timed aroma capsules

| Folder | What |
|---|---|
| `sim/` | Simulator, optimisers and all experiments. Start at [`sim/README.md`](sim/README.md) (v2 results) and [`sim/EXPERIMENTS.md`](sim/EXPERIMENTS.md). |
| `docs/` | [`CONCEPTS_GUIDE.md`](docs/CONCEPTS_GUIDE.md) (plain-language guide), [`RELATED_PHARMA.md`](docs/RELATED_PHARMA.md) (pharma computational design and what we took from it). |
| `checkpoint/`, `proposal/` | Course deliverables. |
| this folder | Prior-art database (below). |

## Prior-art database

Step 1 of the 6.4420 project. A searchable database of prior work, plus a coverage matrix
that shows which parts of the project each paper already covers. The matrix is slide 2
(state of the art).

## Files

| File | What |
|---|---|
| `harvest.py` | Pulls candidates from the OpenAlex API (30 title+abstract queries in 6 fields) and seed papers verified in the 2026-10-16 sweep. Writes `raw/openalex/*.json`; queries already on disk are skipped. |
| `curation.csv` | **Edit this.** The hand-judged core papers: one row each, with a 0 / 0.5 / 1 value for each project ingredient, a key claim and a limitation. Rows without a DOI (e.g. the gum patent) are added as manual entries. |
| `build_db.py` | Builds `papers.db` (SQLite): `papers`, `hits` (which query found what), `coverage`, `ingredients`, and an FTS5 index `papers_fts`. |
| `search.py` | Command-line search (BM25), with filters, and `--matrix` to print the matrix. |
| `export_viewer.py` + `viewer_template.html` | Write `viewer.html`: one self-contained page with the matrix and live search. |

## Ingredients (matrix columns)

edible / food system · aroma or flavor payload · multiple payloads, timed · in-mouth triggers
(saliva, chewing) · physics model / simulation · inverse design / optimization · fabricated design.

The **core** rows are judged by hand from abstracts. **Auto** tags on the other ~400 papers come from
keyword matching on title and abstract and will be wrong sometimes. Use them for search filtering,
not as evidence.

## Run

```bash
python3 harvest.py
```

```bash
python3 build_db.py && python3 export_viewer.py
```

```bash
python3 search.py "sequential aroma release" --core
```

```bash
python3 search.py "rupture OR fracture" --covers simulation
```

```bash
python3 search.py --matrix
```

FTS5 query syntax: words are ANDed; also "exact phrase", OR, NEAR(a b, 5), prefix*.

## Known gaps

- Only one source (OpenAlex). Without an API key, requests share a small free daily budget.
- AromaBite (CHI EA 2025) and ChewTect (DIS 2026): only the abstracts or summaries were read.
- Patents beyond US 4485118 have not been searched systematically.
- Next, after the pitch: `compounds` (PubChem), `materials` and `release_timing` (the lecture 7 dataset).

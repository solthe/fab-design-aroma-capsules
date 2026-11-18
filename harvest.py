"""Harvest candidate prior-art papers from OpenAlex into raw/openalex/*.json.

Each query is one OpenAlex request (title+abstract search, top results by relevance),
so the whole harvest costs about twenty requests. Seed papers (verified in the
2026-10-16 sweep) are fetched in one batched DOI lookup.

Usage: python3 harvest.py [--per-query 25]
"""
import argparse, json, pathlib, re, time, urllib.parse, urllib.request

API = "https://api.openalex.org/works"
SELECT = ("id,doi,title,publication_year,authorships,primary_location,"
          "abstract_inverted_index,cited_by_count,type,open_access")
RAW = pathlib.Path(__file__).parent / "raw" / "openalex"

# query id -> (field cluster, OpenAlex title_and_abstract search string)
QUERIES = {
    "food_multilayer_aroma":   ("food-science", "multilayer encapsulation aroma release"),
    "food_sequential_flavor":  ("food-science", "sequential flavor release encapsulation"),
    "food_lbl_fragrance":      ("food-science", "layer-by-layer capsules fragrance release"),
    "food_gum_flavor_release": ("food-science", "chewing gum flavor release encapsulated"),
    "food_mastication_model":  ("food-science", "aroma release mastication model"),
    "food_retronasal_release": ("food-science", "in vivo retronasal aroma release kinetics"),
    "food_saliva_release":     ("food-science", "saliva aroma release hydrocolloid gel"),
    "food_3dp_flavor":         ("food-science", "3D printed food flavor release"),
    "food_core_shell_print":   ("food-science", "core-shell 3D food printing encapsulation"),
    "pharma_inverse_release":  ("pharma", "inverse design drug release profile tablet"),
    "pharma_3dp_multilayer":   ("pharma", "3D printed multilayer tablet drug release"),
    "pharma_topopt_release":   ("pharma", "topology optimization drug release"),
    "pharma_dissolution_model":("pharma", "dissolution model polymer erosion drug release geometry"),
    "micro_capsule_in_capsule":("microfluidics", "microfluidic capsules sequential release multiple"),
    "micro_rupture_fem":       ("mechanics", "microcapsule rupture compression finite element"),
    "meta_edible":             ("metamaterials", "edible mechanical metamaterial"),
    "meta_lattice_release":    ("metamaterials", "lattice porous structure controlled release 3D printed"),
    "hci_food_fabrication":    ("hci", "computational food fabrication texture"),
    "hci_olfactory_eating":    ("hci", "retronasal olfaction interface eating"),
    "hci_edible_interface":    ("hci", "edible interface flavor experience"),
    "food_flavour_controlled": ("food-science", "flavour controlled release"),
    "food_aroma_gel":          ("food-science", "aroma release gel"),
    "food_retronasal":         ("food-science", "retronasal aroma release"),
    "food_4d_printing":        ("food-science", "4D food printing"),
    "food_isomalt_glass":      ("food-science", "isomalt dissolution"),
    "food_perfume_mech":       ("mechanics", "perfume microcapsules mechanical"),
    "micro_multicompartment":  ("microfluidics", "multicompartment capsules release"),
    "pharma_pulsatile":        ("pharma", "pulsatile release 3D printed"),
    "hci_olfactory_food":      ("hci", "olfactory display food"),
    "hci_taste_interface":     ("hci", "taste interface human-food interaction"),
}

# Seeds whose DOI is unknown or not indexed: look up by exact title.
SEED_TITLES = [
    "Layer-by-Layer Assembled Multilayer Shells for Encapsulation and Release of Fragrance",
    "PILL-CoDe: Inverse Design of Polypills via Automatic Differentiation for Prescribed Drug-Release Kinetics",
    "FlavorSync: An Interactive Multisensory Platform for Flavorful Smell and Taste Experience",
    "Microfluidic Production of Capsules-in-Capsules for Programed Release of Multiple Ingredients",
    "BubblEat: Designing a Bubble-Based Olfactory Delivery for Retronasal Smell in Every Spoonful",
]

# Verified in the 2026-10-16 prior-art sweep (02-Lit-Log/2026-10-16-SWEEP-timed-aroma-capsules.md)
SEED_DOIS = [
    "10.1021/acs.nanolett.5b01688", # Gupta 2015 programmable release capsules
    "10.1208/s12249-018-1176-z",    # Virtual prototyping 3DP tablets
    "10.1021/jf980090f",            # Harrison & Hills 1998
    "10.1002/advs.76523",           # Shen 2026 multiscale mastication
    "10.1039/d1sm01761f",           # Souto 2022 edible metamaterials
    "10.1145/3800645.3812893",      # ChewTect DIS 2026
    "10.1145/3706599.3720200",      # AromaBite CHI EA 2025
    "10.1021/acs.molpharmaceut.5b00510", # multinozzle multilayer devices
    "10.48550/arxiv.2512.09154",    # PILL-CoDe / PILLTOP
    "10.1145/3746058.3758395",      # FlavorSync
    "10.1145/3411764.3445097",      # Freeform fabrication of fluidic edible materials
]


def get(params):
    url = API + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-query", type=int, default=25)
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    for qid, (cluster, q) in QUERIES.items():
        out = RAW / f"{qid}.json"
        if out.exists():
            continue
        data = get({"filter": f"title_and_abstract.search:{q}",
                    "per-page": args.per_query, "select": SELECT})
        out.write_text(json.dumps({"query_id": qid, "cluster": cluster, "query": q,
                                   "results": data["results"]}, indent=1))
        print(f"{qid:28s} {data['meta']['count']:>7} hits, kept {len(data['results'])}")
        time.sleep(0.5)

    out = RAW / "seeds.json"
    if not out.exists():
        data = get({"filter": "doi:" + "|".join(SEED_DOIS), "per-page": 50, "select": SELECT})
        out.write_text(json.dumps({"query_id": "seeds", "cluster": "seed", "query": "verified sweep DOIs",
                                   "results": data["results"]}, indent=1))
        found = {(w["doi"] or "").lower().replace("https://doi.org/", "") for w in data["results"]}
        print(f"seeds: {len(found)}/{len(SEED_DOIS)} resolved; missing:",
              [d for d in SEED_DOIS if d.lower() not in found])

    out = RAW / "seed_titles.json"
    if not out.exists():
        results = []
        for t in SEED_TITLES:
            q = re.sub(r"[^\w\s-]", " ", t)
            data = get({"filter": f"title.search:{q}", "per-page": 1, "select": SELECT})
            hit = data["results"][:1]
            print(f"title seed {'OK ' if hit else 'MISS'} {t[:70]}")
            results += hit
            time.sleep(0.5)
        out.write_text(json.dumps({"query_id": "seed_titles", "cluster": "seed",
                                   "query": "verified sweep titles", "results": results}, indent=1))


if __name__ == "__main__":
    main()

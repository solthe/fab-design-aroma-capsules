"""Add a short-form source line at the bottom of every slide that uses prior work (course style: publications in
short form on the slide, full references in the speaker notes of the backup references slide and in the report).

Run after build_deck.py and add_qr.py. Every work named here is in related-work/references.bib and downloaded in
related-work/papers/. Slides are found by title, so the script survives reordering; it is idempotent.
Usage: python add_citations.py presentation/deck.pptx"""
import os, re, sys
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

FAB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CITES = {   # slide title -> short-form sources (bib keys in brackets)
    "Motivation": "Wang et al., CRFS 2026 [wang2026potatochips]; Carroll et al., patent 1984 [us4485118gum]",
    "State of the art": "Images: Padhy et al., CAD 2026, Fig. 1 [padhy2026pillcode]; Yoo et al., DDTR 2026, "
                        "Fig. 2 [yoo2026multicompartment]; Meng et al., Food Hydrocoll. 2026, Fig. 9 [meng2026emulsions]; "
                        "Carroll et al., US patent 4,485,118, 1984 [us4485118gum]",
    "Problem statement": "Rates θ: Peltier et al., bioRxiv 2026 [peltier2026digimouth]; others in sim/PARAMS.md",
    "Design to performance: exact erosion solver": "3D check solves the eikonal equation of Sethian, PNAS 1996 "
                                                   "[sethian1996fastmarching]",
    "Performance objectives": "f2: FDA guidance 1997 [fda1997dissolution]; prior families: "
                              "Carroll et al. 1984 [us4485118gum], Yoo et al. 2026 [yoo2026multicompartment]",
    "Optimization / inverse design: CMA-ES + QP": "CMA-ES: Hansen, arXiv 2016 [hansen2016cmaes]",
    "Results: the sequential capsule": "f2 pass at 50: FDA dissolution guidance 1997 [fda1997dissolution]",
    "Results: 6–8 coats come within 3–10% of best": "Bound in the spirit of Angeris, Vučković and Boyd, arXiv 2018 "
                                                  "[angeris2019bounds]",
}
GREY = RGBColor(0x59, 0x59, 0x59)

deck = sys.argv[1] if len(sys.argv) > 1 else f"{FAB}/presentation/deck.pptx"
prs = Presentation(deck); done = []
for s in prs.slides:
    for sh in list(s.shapes):
        if sh.name == "Citation":
            sh._element.getparent().remove(sh._element)
    title = next((sh.text_frame.text for sh in s.shapes if sh.name.startswith("Title") and sh.has_text_frame), "")
    if title not in CITES:
        continue
    text = re.sub(r"\s*\[[^\]]+\]", "", CITES[title])   # keys are for checking, not shown
    two = len(text) > 75                                                   # long lists take two lines
    tb = s.shapes.add_textbox(Inches(0.6), Inches(6.6 if two else 6.98), Inches(11.2), Inches(0.76 if two else 0.38))
    tb.name = "Citation"
    tf = tb.text_frame; tf.word_wrap = True
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    r = tf.paragraphs[0].add_run(); r.text = text
    r.font.size = Pt(18); r.font.name = "Arial"; r.font.color.rgb = GREY
    done.append(title)
prs.save(deck)
missing = set(CITES) - set(done)
print(f"citations on {len(done)} slides of {deck}" + (f"; titles not found: {sorted(missing)}" if missing else ""))

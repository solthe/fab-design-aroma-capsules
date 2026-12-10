"""State-of-the-art slide figure: prior designs pictured beside ours, each with its publication (course style).

Crops one figure from each downloaded paper in related-work/papers/ (page and box in PDF points below) and puts
it beside our sequential result. The Carroll patent has no drawings, so it gets a text tile.
Usage (from the project root): python presentation/scripts/make_sota_fig.py
Needs pymupdf and matplotlib."""
import io, os
import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

FAB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = f"{FAB}/related-work/papers"
plt.rcParams.update({"font.family": "Arial", "font.size": 20})

def crop(pdf, page, box, dpi=300):
    pix = fitz.open(f"{P}/{pdf}")[page - 1].get_pixmap(dpi=dpi, clip=fitz.Rect(*box))
    return Image.open(io.BytesIO(pix.tobytes("png")))

def pad(img, aspect=1.35):                                    # same box for every tile, image centred
    w, h = img.size
    W, H = (w, round(w / aspect)) if w / h > aspect else (round(h * aspect), h)
    box = Image.new("RGB", (W, H), "white"); box.paste(img.convert("RGB"), ((W - w) // 2, (H - h) // 2))
    return box

ours = Image.open(f"{FAB}/presentation/figures/results_sequential_poster.png")
w, h = ours.size
ours = ours.crop((0, int(0.36 * h), w, h))                      # the curves, without the half section

TILES = [  # image, publication, what it does / its number
    (crop("padhy2026pillcode.pdf", 2, (304, 104, 514, 218)), "Padhy et al.\nCAD 2026",
     "drug pill, hours,\nNRMSE 1%"),
    (crop("yoo2026multicompartment.pdf", 4, (380, 270, 548, 392)), "Yoo et al.\nDDTR 2026",
     "wall sets lag,\n2.5–10 h"),
    (None, "Carroll et al.\npatent 1984", "gum, 2–3 min,\nby hand"),
    (crop("meng2026emulsions.pdf", 11, (100, 398, 282, 548)), "Meng et al.\nFH 2026",
     "2 aromas,\nby emulsifier"),
    (ours, "Ours\n ", "2 aromas,\ndesigned timeline"),
]

fig, axes = plt.subplots(1, 5, figsize=(14, 4.4), gridspec_kw=dict(wspace=0.15))
for ax, (img, pub, what) in zip(axes, TILES):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if img is None:
        ax.imshow(pad(Image.new("RGB", (1350, 1000), "white")))
        ax.text(0.5, 0.5, "no drawings\nin the patent", ha="center", va="center", color="#777777",
                transform=ax.transAxes, fontsize=18)
    else:
        ax.imshow(pad(img))
    color = "#0072B2" if pub.startswith("Ours") else "black"
    ax.set_title(pub, fontsize=19, fontweight="bold", color=color, pad=10)
    ax.text(0.5, -0.06, what, ha="center", va="top", transform=ax.transAxes, fontsize=18, color=color)
out = f"{FAB}/presentation/figures/sota_pictured.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
print("wrote", out)

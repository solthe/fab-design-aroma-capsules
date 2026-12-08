"""Add a QR code and a clickable link to the interactive website on the title slide of presentation/deck.pptx.

Run after build_deck.py (which this does not change). Input: the deck, the site URL. The QR matrix comes from
qr_matrix.js (npm's vendored QR encoder, level M); it is drawn as figures/qr_site.png with a 4-module quiet zone.
Output: the deck, updated in place.  Usage: python add_qr.py presentation/deck.pptx"""
import json, os, shutil, subprocess, sys
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

FAB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
URL = "https://solthe.github.io/fab-design-aroma-capsules/"
NODE = os.environ.get("NODE", shutil.which("node") or "node")

rows = json.loads(subprocess.run([NODE, f"{FAB}/presentation/scripts/qr_matrix.js", URL], capture_output=True, text=True, check=True).stdout)
n, q, px = len(rows), 4, 20
im = Image.new("L", ((n + 2 * q) * px,) * 2, 255)
for r, row in enumerate(rows):
    for c, v in enumerate(row):
        if v:
            im.paste(0, ((c + q) * px, (r + q) * px, (c + q + 1) * px, (r + q + 1) * px))
png = f"{FAB}/presentation/figures/qr_site.png"; im.save(png)

deck = sys.argv[1] if len(sys.argv) > 1 else f"{FAB}/presentation/deck.pptx"
prs = Presentation(deck); s = prs.slides[0]
for sh in list(s.shapes):                                   # idempotent: drop an earlier QR and link
    if sh.name in ("Site QR", "Site link"):
        sh._element.getparent().remove(sh._element)
x, y, side = 0.7, 6.0, 1.3
pic = s.shapes.add_picture(png, Inches(x), Inches(y), Inches(side), Inches(side)); pic.name = "Site QR"
pic.click_action.hyperlink.address = URL
tb = s.shapes.add_textbox(Inches(x + side + 0.15), Inches(y + 0.2), Inches(5.0), Inches(1.0)); tb.name = "Site link"
tf = tb.text_frame; tf.word_wrap = True
for i, (txt, link) in enumerate((("Interactive website", None), ("solthe.github.io/fab-design-aroma-capsules", URL))):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); r = p.add_run(); r.text = txt
    r.font.size = Pt(18); r.font.name = "Arial"; r.font.color.rgb = RGBColor(0x22, 0x22, 0x22) if not link else RGBColor(0x00, 0x72, 0xB2)
    if link:
        r.hyperlink.address = link
prs.save(deck)
print(f"QR {n}x{n} modules for {URL} -> {png}; title slide of {deck} updated")

"""render_deck.py: renders every slide of a deck to PNG and makes contact sheets (6 slides each) to look at.

    python render_deck.py deck.pptx outdir [--engine auto|powerpoint|keynote|libreoffice]

Writes outdir/slide_01.png ... and outdir/sheet_01.png ... Tries PowerPoint (Windows: pywin32, else PowerShell),
Keynote (macOS), then LibreOffice (any system; its fonts and spacing can differ slightly from PowerPoint's).
Exits with code 2 when no renderer works. Open every sheet and look at every slide.
"""
import argparse
import glob
import os
import platform
import shutil
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont

WIDTH = 1600


def via_pywin32(src, out):
    import pythoncom
    import win32com.client
    pythoncom.CoInitialize()
    app = win32com.client.DispatchEx("PowerPoint.Application")
    before = app.Presentations.Count
    pres = app.Presentations.Open(src, ReadOnly=True, Untitled=False, WithWindow=False)
    try:
        ratio = pres.PageSetup.SlideHeight / pres.PageSetup.SlideWidth
        for i in range(1, pres.Slides.Count + 1):
            pres.Slides(i).Export(os.path.join(out, "slide_%02d.png" % i), "PNG", WIDTH, int(round(WIDTH * ratio)))
    finally:
        pres.Close()
        if before == 0 and app.Presentations.Count == 0:
            app.Quit()


def via_powershell(src, out):
    ps = r"""
$ErrorActionPreference = 'Stop'
$app = New-Object -ComObject PowerPoint.Application
$before = $app.Presentations.Count
$p = $app.Presentations.Open('%s', -1, 0, 0)
try {
  $h = [int](%d * $p.PageSetup.SlideHeight / $p.PageSetup.SlideWidth)
  for ($i = 1; $i -le $p.Slides.Count; $i++) {
    $p.Slides.Item($i).Export((Join-Path '%s' ('slide_{0:D2}.png' -f $i)), 'PNG', %d, $h)
  }
} finally {
  $p.Close()
  if ($before -eq 0 -and $app.Presentations.Count -eq 0) { $app.Quit() }
}
""" % (src.replace("'", "''"), WIDTH, out.replace("'", "''"), WIDTH)
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True, text=True,
                       timeout=600)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[-400:])


def via_keynote(src, out):
    tmp = tempfile.mkdtemp()
    script = f'''
tell application "Keynote"
  set d to open POSIX file "{src}"
  export d to POSIX file "{tmp}" as slide images with properties {{image format:PNG, skipped slides:false}}
  close d saving no
end tell'''
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[-400:])
    files = sorted(glob.glob(os.path.join(tmp, "**", "*.png"), recursive=True))
    if not files:
        raise RuntimeError("Keynote exported no images")
    for i, f in enumerate(files, 1):
        shutil.move(f, os.path.join(out, "slide_%02d.png" % i))


def soffice():
    for c in (shutil.which("soffice"), shutil.which("libreoffice"),
              r"C:\Program Files\LibreOffice\program\soffice.exe", r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
              "/Applications/LibreOffice.app/Contents/MacOS/soffice"):
        if c and os.path.exists(c):
            return c
    return None


def via_libreoffice(src, out):
    exe = soffice()
    if not exe:
        raise RuntimeError("LibreOffice (soffice) not found")
    tmp = tempfile.mkdtemp()
    r = subprocess.run([exe, "--headless", "--convert-to", "pdf", "--outdir", tmp, src], capture_output=True, text=True,
                       timeout=600)
    pdfs = glob.glob(os.path.join(tmp, "*.pdf"))
    if not pdfs:
        raise RuntimeError("LibreOffice made no PDF: " + (r.stderr or r.stdout).strip()[-300:])
    try:
        import fitz                                                  # PyMuPDF
        doc = fitz.open(pdfs[0])
        for i, page in enumerate(doc, 1):
            zoom = WIDTH / page.rect.width
            page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).save(os.path.join(out, "slide_%02d.png" % i))
        return
    except ImportError:
        pass
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-png", "-scale-to-x", str(WIDTH), "-scale-to-y", "-1", pdfs[0],
                        os.path.join(tmp, "p")], check=True, timeout=600)
        for i, f in enumerate(sorted(glob.glob(os.path.join(tmp, "p*.png"))), 1):
            shutil.move(f, os.path.join(out, "slide_%02d.png" % i))
        return
    raise RuntimeError("PDF made, but neither PyMuPDF (pip install pymupdf) nor pdftoppm is available to rasterize it")


def sheets(out, cols=2, rows=3, tw=900):
    files = sorted(glob.glob(os.path.join(out, "slide_*.png")))
    if not files:
        return []
    with Image.open(files[0]) as im:
        th = int(round(tw * im.size[1] / im.size[0]))
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    made, per, pad, lab = [], cols * rows, 8, 30
    for k in range(0, len(files), per):
        sheet = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + lab + pad) + pad), "white")
        d = ImageDraw.Draw(sheet)
        for j, f in enumerate(files[k:k + per]):
            x, y = pad + (j % cols) * (tw + pad), pad + (j // cols) * (th + lab + pad)
            d.text((x + 4, y + 4), "slide %d" % (k + j + 1), fill="black", font=font)
            with Image.open(f) as im:
                sheet.paste(im.convert("RGB").resize((tw, th), Image.LANCZOS), (x, y + lab))
            d.rectangle([x, y + lab, x + tw - 1, y + lab + th - 1], outline="#999999")
        p = os.path.join(out, "sheet_%02d.png" % (k // per + 1))
        sheet.save(p)
        made.append(p)
    return made


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("deck")
    ap.add_argument("outdir")
    ap.add_argument("--engine", default="auto", choices=["auto", "powerpoint", "keynote", "libreoffice"])
    a = ap.parse_args()
    src, out = os.path.abspath(a.deck), os.path.abspath(a.outdir)
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(os.path.join(out, "slide_*.png")) + glob.glob(os.path.join(out, "sheet_*.png")):
        os.remove(f)
    system = platform.system()
    order = {"auto": (["powerpoint"] if system == "Windows" else []) + (["keynote"] if system == "Darwin" else [])
             + ["libreoffice"]}.get(a.engine, [a.engine])
    errors = []
    for eng in order:
        try:
            if eng == "powerpoint":
                try:
                    via_pywin32(src, out)
                except ImportError:
                    via_powershell(src, out)
            elif eng == "keynote":
                via_keynote(src, out)
            else:
                via_libreoffice(src, out)
            n = len(glob.glob(os.path.join(out, "slide_*.png")))
            if n:
                made = sheets(out)
                print(f"rendered {n} slides with {eng} into {out}")
                print("contact sheets (look at every one):")
                for p in made:
                    print("  " + p)
                return
            errors.append(f"{eng}: no images written")
        except Exception as e:                                       # try the next renderer
            errors.append(f"{eng}: {type(e).__name__}: {str(e)[:300]}")
    print("could not render the deck:")
    for e in errors:
        print("  " + e)
    print("Install LibreOffice (https://www.libreoffice.org) or open the deck in PowerPoint, Keynote or Google Slides "
          "and look at every slide yourself.")
    sys.exit(2)


if __name__ == "__main__":
    main()

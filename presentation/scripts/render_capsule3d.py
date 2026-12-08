"""Render the sequential capsule in 3D, in the deck's colours, for the motivation slide.

Input: walkthrough/printkit/web/sequential_capsule.gltf.json (print kit web model) and walkthrough/capsule3d-render.js
(mesh refinement), drawn by render_capsule3d.html with three.js r128 (CDN) in headless Chromium.
Colours: lime coat blue #0072B2, lavender coats light blue #6BAED6, plain isomalt #EDEDED, plain gelatin #BDBDBD.
Output: presentation/figures/capsule3d_render.png (1400 x 1200, transparent background).
Usage (Playwright env): PLAYWRIGHT_BROWSERS_PATH=... python -I render_capsule3d.py"""
import os, shutil, subprocess, sys, tempfile, time
from playwright.sync_api import sync_playwright

FAB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tmp = tempfile.mkdtemp()
shutil.copy(f"{FAB}/presentation/scripts/render_capsule3d.html", f"{tmp}/index.html")
shutil.copy(f"{FAB}/walkthrough/capsule3d-render.js", tmp)
shutil.copy(f"{FAB}/walkthrough/printkit/web/sequential_capsule.gltf.json", tmp)
srv = subprocess.Popen([sys.executable, "-m", "http.server", "8772", "--directory", tmp], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1.5)
try:
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        pg = b.new_page(viewport={"width": 1400, "height": 1200})
        pg.goto("http://localhost:8772/index.html"); pg.wait_for_function("document.title === 'done'", timeout=120000)
        pg.wait_for_timeout(500); out = f"{FAB}/presentation/figures/capsule3d_render.png"
        pg.screenshot(path=out, omit_background=True); print("saved", out); b.close()
finally:
    srv.terminate(); shutil.rmtree(tmp)

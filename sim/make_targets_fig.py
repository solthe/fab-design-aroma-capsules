"""Figure of the four sketched target curves, drawn in Roboto."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as _fm
for _w in ("Regular", "Medium", "Bold"):
    try:
        _fm.fontManager.addfont("/Users/solc/Library/Unity/cache/packages/packages.unity.com/com.unity.searcher@4.9.2/Editor/Resources/FlatSkin/Font/Roboto-%s.ttf" % _w)
    except OSError:
        pass
plt.rcParams["font.family"] = "Roboto"
names = ["sequential", "lavender_first", "burst_then_sustain", "strong_lime"]
fig, ax = plt.subplots(1, 4, figsize=(16, 3.4), sharey=True)
for a, n in zip(ax, names):
    d = json.load(open("targets/%s.json" % n))
    for k, c in (("lime", "tab:green"), ("lavender", "tab:purple")):
        t, y = zip(*d[k])
        a.plot(t, y, c=c, label=k)
    a.set_title(n.replace("_", " ")); a.set_xlabel("t (s)")
ax[0].set_ylabel("target intensity (a.u.)"); ax[0].legend()
plt.tight_layout(); plt.savefig("targets.png", dpi=100); plt.close()
print("ok")

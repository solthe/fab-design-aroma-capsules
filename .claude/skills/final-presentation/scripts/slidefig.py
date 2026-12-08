"""slidefig.py: matplotlib figures drawn at the size they are shown on the slide, so that the font sizes are true.

    import sys; sys.path.insert(0, "<skill>/scripts")
    from slidefig import figure, save, band, best_so_far, COLORS

    fig, ax = figure("right")                 # the slot beside the bullets; see the sizes below
    band(ax, tests, runs_bo, COLORS["ours"], "BO")         # median line and 25-75% band over repeated runs
    band(ax, tests, runs_random, COLORS["baseline"], "random")
    ax.axhline(best_known, color=COLORS["sota"], ls="--", label="state of the art")
    ax.set_xlabel("number of tests"); ax.set_ylabel("deflection"); ax.legend()
    save(fig, "presentation/figures/convergence.png")

    python slidefig.py                        prints the slot sizes (inches) of the course template

Colors are blue (the team's method), grey (baselines) and black (state of the art, references) only.
Text is 20 pt (labels) and 18 pt (ticks, legends) at the drawn size. A figure drawn for a slot and placed in it by
build_deck.py is shown at scale 1, so 18 pt stays 18 pt. Arial is used when it is installed, else a similar font.
"""
import os

# The course template, in inches (16:9). build_deck.py uses the same numbers.
SLIDE_W, SLIDE_H = 13.333, 7.5
MARGIN = 0.6
TITLE_BOX = (MARGIN, 0.35, SLIDE_W - 2 * MARGIN, 0.95)
CONTENT = (MARGIN, 1.45, SLIDE_W - 2 * MARGIN, 5.45)        # from under the title to 6.90 in
TEXT_W, GAP, LABEL_H, GRID_GAP = 4.6, 0.35, 0.45, 0.3

_W, _H = CONTENT[2], CONTENT[3]
_R = _W - TEXT_W - GAP
SLOTS = {
    "full": (_W, _H),                                       # the whole content area
    "right": (_R, _H),                                      # beside a column of bullets
    "half": ((_W - GRID_GAP) / 2, _H),                      # one of two figures side by side
    "third": ((_W - 2 * GRID_GAP) / 3, _H),                 # one of three
    "quarter": ((_W - GRID_GAP) / 2, (_H - GRID_GAP) / 2),  # one of four (2 x 2)
    "right-half": ((_R - GRID_GAP) / 2, _H),                # one of two figures beside bullets
    "title": (5.4, 5.2),                                    # the picture on the title slide
}

COLORS = {                   # blue, grey and black only (instructor's rule)
    "ours": "#0072B2",       # the team's method: blue on every slide
    "ours2": "#6BAED6",      # a second variant of the team's method: light blue
    "baseline": "#7F7F7F",   # baselines: grey; more baselines in GREYS, also with dashed or dotted lines
    "sota": "#000000",       # the state of the art and reference values: black (dashed for a reference line)
}
GREYS = ["#7F7F7F", "#4D4D4D", "#B3B3B3"]
CMAP = "Blues"               # fields and images; "Greys" for black and white


def size(slot="full", label=False, above=0.0):
    """(width, height) in inches of a slot; label=True leaves room for a label above it; above = inches taken
    by a formula, diagram or table placed above the picture on the same slide."""
    w, h = slot if isinstance(slot, (tuple, list)) else SLOTS[slot]
    return w, h - (LABEL_H if label else 0.0) - above


def style():
    """Set the matplotlib style of the template (called by figure)."""
    import matplotlib
    from cycler import cycler
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    sans = [f for f in ("Arial", "Liberation Sans", "Arimo", "Helvetica") if f in have] + ["DejaVu Sans"]
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": sans,
        "font.size": 20, "axes.labelsize": 20, "axes.titlesize": 20,
        "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18,
        "lines.linewidth": 3, "lines.markersize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 1.2, "xtick.major.width": 1.2, "ytick.major.width": 1.2,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.8,
        "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
        "figure.constrained_layout.use": True, "mathtext.fontset": "dejavusans",
        "axes.prop_cycle": cycler(color=[COLORS["ours"], COLORS["baseline"], COLORS["sota"], COLORS["ours2"],
                                         GREYS[1], GREYS[2]]),
        "image.cmap": CMAP,
    })


def figure(slot="full", label=False, above=0.0, **kw):
    """A figure of the size of the slot (name from SLOTS, or (w, h) in inches). kw go to plt.subplots
    (nrows, ncols, sharey, ...). Returns (fig, ax) like plt.subplots."""
    import matplotlib
    if not os.environ.get("MPLBACKEND"):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style()
    return plt.subplots(figsize=size(slot, label, above), **kw)


def save(fig, path, dpi=200):
    """Save at the drawn size (no tight cropping, so the size stays the slot size), as PNG with its dpi recorded."""
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi)
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"saved {path}  ({w:.2f} x {h:.2f} in)")


def best_so_far(values, minimize=True):
    """Running best of a sequence of evaluations (for convergence curves, which can then only improve)."""
    import numpy as np
    v = np.asarray(values, float)
    return np.minimum.accumulate(v, axis=-1) if minimize else np.maximum.accumulate(v, axis=-1)


def band(ax, x, runs, color, label, lo=25, hi=75, alpha=0.2, **kw):
    """Median line of repeated runs (array: runs x points) with a shaded band from the lo-th to the hi-th
    percentile (lo=0, hi=100 gives min to max). Say in the speaker notes which band it is."""
    import numpy as np
    r = np.asarray(runs, float)
    ax.fill_between(x, np.percentile(r, lo, axis=0), np.percentile(r, hi, axis=0), color=color, alpha=alpha, lw=0)
    return ax.plot(x, np.median(r, axis=0), color=color, label=label, **kw)[0]


def gallery(images, path, slot="full", ncols=None, titles=None, cmap="gray_r", label=False, above=0.0):
    """A grid of design pictures (2D arrays or RGB images) drawn at the slot size, without axes. titles: one short
    string per picture (shown at 18 pt). Same scale for all pictures, so that designs can be compared."""
    import math
    import numpy as np
    n = len(images)
    w, h = size(slot, label, above)
    if ncols is None:
        a = np.asarray(images[0]).shape
        aspect = a[1] / a[0]
        ncols = min(n, max(1, round(math.sqrt(n * w / (h * aspect)))))
    nrows = math.ceil(n / ncols)
    fig, axs = figure((w, h), nrows=nrows, ncols=ncols, squeeze=False)
    for k, ax in enumerate(axs.ravel()):
        ax.set_axis_off()
        if k < n:
            ax.imshow(images[k], cmap=cmap, interpolation="nearest")
            if titles:
                ax.set_title(titles[k], fontsize=18)
    save(fig, path)


if __name__ == "__main__":
    print("slot sizes of the course template, in inches (width x height):")
    for k, (w, h) in SLOTS.items():
        print(f"  {k:11s} {w:5.2f} x {h:4.2f}    with a label above: {w:5.2f} x {h - LABEL_H:4.2f}")
    print("A formula, diagram or table above a picture takes its height from the picture: build_deck.py prints the")
    print("size each picture was shown at; redraw with figure((w, h)) at that size.")

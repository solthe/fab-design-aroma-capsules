"""reportfig.py: matplotlib figures drawn at their printed size in the report, in blue, grey and black.

    import sys; sys.path.insert(0, "<skill>/scripts")
    from reportfig import figure, save, band, best_so_far, COLORS

    fig, ax = figure("full")                      # the text width (6.5 in) of the template; see SIZES
    band(ax, tests, runs_bo, COLORS["ours"], "BO (ours)")
    band(ax, tests, runs_random, COLORS["baseline"], "random")
    ax.axhline(best_known, color=COLORS["sota"], ls="--", label="state of the art")
    ax.set_xlabel("number of tests"); ax.set_ylabel("deflection"); ax.legend()
    save(fig, "report/figures/convergence.pdf")  # vector PDF; include with \\includegraphics[width=\\linewidth]{...}

    python reportfig.py                           prints the sizes

Text is 9 pt at the printed size (the caption is about 10 pt), so include the figure at its drawn width:
width=\\linewidth for "full" and "wide", width=0.48\\linewidth for "half" (two side by side in a subfigure).
Colors: the team's method blue, baselines grey, the state of the art and reference values black (instructor's rule).
"""
import os

TEXT_W = 6.5                                   # inches: letter paper with 1 in margins (the template)
SIZES = {
    "full": (TEXT_W, 2.6),                     # a plot across the text width
    "wide": (TEXT_W, 3.6),                     # a taller plot, a gallery, or two panels in one figure
    "half": (3.15, 2.4),                       # one of two side by side (subfigure, 0.48\linewidth)
    "third": (2.05, 1.9),                      # one of three side by side
}
COLORS = {
    "ours": "#0072B2",                         # the team's method
    "ours2": "#6BAED6",                        # a second variant of the team's method
    "baseline": "#7F7F7F",                     # baselines (more: GREYS, with dashed or dotted lines)
    "sota": "#000000",                         # the state of the art and reference values
}
GREYS = ["#7F7F7F", "#4D4D4D", "#B3B3B3"]
CMAP = "Blues"


def size(slot="full"):
    return tuple(slot) if isinstance(slot, (tuple, list)) else SIZES[slot]


def style():
    import matplotlib
    from cycler import cycler
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    sans = [f for f in ("Arial", "Liberation Sans", "Helvetica") if f in have] + ["DejaVu Sans"]
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": sans, "mathtext.fontset": "cm",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "lines.linewidth": 1.6, "lines.markersize": 4,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "legend.frameon": False,
        "figure.facecolor": "white", "savefig.facecolor": "white", "figure.constrained_layout.use": True,
        "pdf.fonttype": 42, "image.cmap": CMAP,
        "axes.prop_cycle": cycler(color=[COLORS["ours"], COLORS["baseline"], COLORS["sota"], COLORS["ours2"],
                                         GREYS[1], GREYS[2]]),
    })


def figure(slot="full", **kw):
    """A figure of the printed size (name from SIZES, or (w, h) in inches); kw go to plt.subplots."""
    import matplotlib
    if not os.environ.get("MPLBACKEND"):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style()
    return plt.subplots(figsize=size(slot), **kw)


def save(fig, path, dpi=300):
    """Save at the drawn size. Use .pdf for plots (vector); .png at 300 dpi for images."""
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi)
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"saved {path}  ({w:.2f} x {h:.2f} in)")


def best_so_far(values, minimize=True):
    import numpy as np
    v = np.asarray(values, float)
    return np.minimum.accumulate(v, axis=-1) if minimize else np.maximum.accumulate(v, axis=-1)


def band(ax, x, runs, color, label, lo=25, hi=75, alpha=0.2, **kw):
    """Median of repeated runs (runs x points) with a band from the lo-th to the hi-th percentile; say which in the caption."""
    import numpy as np
    r = np.asarray(runs, float)
    ax.fill_between(x, np.percentile(r, lo, axis=0), np.percentile(r, hi, axis=0), color=color, alpha=alpha, lw=0)
    return ax.plot(x, np.median(r, axis=0), color=color, label=label, **kw)[0]


if __name__ == "__main__":
    print("printed sizes of the report template, in inches (width x height):")
    for k, (w, h) in SIZES.items():
        print(f"  {k:6s} {w:4.2f} x {h:4.2f}")

"""E33 figures: runs/v2/figs/e33_printkit.png (mould halves, silicone master, cut-away display models) and
runs/v2/anim/e33_build.gif (the sequential capsule built inside out, one coat per stage, in its mould).
Geometry comes from e33_printkit (the same functions that wrote the STLs). usage: python e33_figs.py"""
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import manifold3d as mf
import e33_printkit as K

M = K.M
LIGHT = np.array([0.4, -0.6, 0.7]); LIGHT /= np.linalg.norm(LIGHT)


def draw(ax, m, colour, alpha=1.0, offset=(0, 0, 0)):
    t = K.to_tm(m)
    tri = t.vertices[t.faces] + np.asarray(offset)
    sh = 0.35 + 0.65 * np.clip(t.face_normals @ LIGHT, 0, 1)
    fc = np.clip(np.asarray(colour)[None, :3] * sh[:, None], 0, 1)
    rgba = np.c_[fc, np.full(len(fc), alpha)]
    pc = Poly3DCollection(tri, facecolors=rgba, edgecolors=rgba, linewidths=0.15)
    ax.add_collection3d(pc)
    return t.bounds


def draw_many(ax, items):
    """items: list of (manifold, colour[, alpha]); one collection so triangles are depth-sorted together."""
    tris, cols = [], []
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for it in items:
        m, colour = it[0], it[1]; alpha = it[2] if len(it) > 2 else 1.0
        t = K.to_tm(m)
        if len(t.faces) == 0:
            continue
        sh = 0.35 + 0.65 * np.clip(t.face_normals @ LIGHT, 0, 1)
        fc = np.clip(np.asarray(colour)[None, :3] * sh[:, None], 0, 1)
        tris.append(t.vertices[t.faces]); cols.append(np.c_[fc, np.full(len(fc), alpha)])
        lo = np.minimum(lo, t.bounds[0]); hi = np.maximum(hi, t.bounds[1])
    rgba = np.concatenate(cols)
    ax.add_collection3d(Poly3DCollection(np.concatenate(tris), facecolors=rgba, edgecolors=rgba, linewidths=0.15))
    return np.array([lo, hi])


def frame(ax, lo, hi, elev=28, azim=-60, title=None):
    c = (np.asarray(lo) + np.asarray(hi)) / 2; r = (np.asarray(hi) - np.asarray(lo)).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev, azim); ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9)


def recipe(tn):
    rec, _, _ = K.load_recipe(tn)
    d = rec["design"]
    tot = (sum(c["lime_mass"] for c in d), sum(c["lavender_mass"] for c in d))
    return d, tot


def figure():
    tn = "sequential"
    d, tot = recipe(tn)
    st = K.stages_of(d)
    s = st[3]                                                    # the isomalt timer coat
    md = K.mould(s["r_out"], s["r_in"], s["material"], s["stage"])
    sm = K.silicone_master(md, s["r_in"], s["stage"])
    fig = plt.figure(figsize=(14, 7.2))
    grey, light = K.hexcol("#8E99A6"), K.hexcol("#C3CBD3")
    panels = [(md["A"], grey, f"direct mould, half A (pins, needle hole,\nstandoffs), stage {s['stage']}: cavity D {md['rc'] * 2:.2f} mm"),
              (md["B"], light, "half B (pin holes, sprue + funnel, vent,\nstandoffs); both print flat back down"),
              (sm["master_B"], K.hexcol("#D9A441"), "silicone path: printed master B\n(dome + sprue/vent rods + keys)")]
    for i, (m, c, ttl) in enumerate(panels):
        ax = fig.add_subplot(2, 4, i + 1, projection="3d")
        b = draw(ax, m, c)
        frame(ax, b[0], b[1], title=ttl)
    ax = fig.add_subplot(2, 4, 4, projection="3d")      # assembled section with the part inside
    cut = lambda m: m ^ K.box(-50, 50, 0, 50, -50, 50)
    items = [(cut(md["A_asm"]), grey), (cut(md["B_asm"]).translate((0, 0, 4)), light)]
    for k in range(s["stage"] + 1):
        c = st[k]
        sh = K.vsphere(c["r_out"], 48) - (K.vsphere(c["r_in"], 48) if c["r_in"] > 0 else M())
        items.append((cut(sh), K.coat_colour(c, tot)[0]))
    b = draw_many(ax, items)
    b[0][2] -= 0; b[1][2] -= 4
    frame(ax, b[0], b[1] + np.array([0, 0, 4]), elev=12, azim=-80, title=f"section: stage-{s['stage'] - 1} part centred in the cavity,\ncoat {s['coat_from_surface']} ({s['material']} + {K.coat_colour(s, tot)[1]}) cast")
    for j, t in enumerate(K.TARGETS):
        dd, tt = recipe(t)
        pairs = [(K.R - c["depth_mm"][0], (K.R - c["depth_mm"][1]) if k < len(dd) - 1 else 0.0) for k, c in enumerate(dd)]
        bodies = K.shells_model(pairs, 4.0, "half")
        ax = fig.add_subplot(2, 4, 5 + j, projection="3d")
        draw_many(ax, [(b_.rotate((-90, 0, 0)), K.coat_colour(c, tt)[0]) for c, b_ in zip(dd, bodies)])  # cut face to camera
        frame(ax, (-24, -6, -24), (24, 30, 24), elev=18, azim=-75,
              title=f"{t.replace('_', ' ')}: display model x4\n" + " | ".join(f"{c['material'][:3]}{'+' + K.coat_colour(c, tt)[1] if K.coat_colour(c, tt)[1] != 'blank' else ''}" for c in dd))
    fig.suptitle("E33 print kit: moulds for building each capsule inside out, silicone masters, cut-away teaching models "
                 "(colour = material, tinted green for lime and purple for lavender)", fontsize=10)
    fig.tight_layout()
    fig.savefig("runs/v2/figs/e33_printkit.png", dpi=130)
    plt.close(fig)


def anim(tn="sequential"):
    d, tot = recipe(tn)
    st = K.stages_of(d)
    grey = K.hexcol("#9AA5B1")
    cut = lambda m: m ^ K.box(-50, 50, 0, 50, -50, 50)
    fig = plt.figure(figsize=(9, 4.6))
    w = PillowWriter(fps=1)
    with w.saving(fig, "runs/v2/anim/e33_build.gif", dpi=80):
        for s in st:
            md = K.mould(s["r_out"], s["r_in"], s["material"], s["stage"])
            for phase in (0, 1):
                fig.clf()
                ax = fig.add_subplot(1, 2, 1, projection="3d")
                items = [(cut(md["A_asm"]), grey)]
                for k in range(s["stage"] + phase):
                    c = st[k]
                    sh = K.vsphere(c["r_out"], 40) - (K.vsphere(c["r_in"], 40) if c["r_in"] > 0 else M())
                    items.append((cut(sh), K.coat_colour(c, tot)[0]))
                b = draw_many(ax, items)
                frame(ax, b[0], b[1] + np.array([0, 0, md["rc"]]), elev=15, azim=-80,
                      title=(f"stage {s['stage']}: " + ("part seated on standoffs / needle" if s["stage"] and not phase else
                             ("empty mould" if not phase else f"cast {s['material']} coat, D {2 * s['r_out']:.2f} mm"))))
                ax2 = fig.add_subplot(1, 2, 2, projection="3d")
                n_have = s["stage"] + phase
                its = []
                for k in range(n_have):
                    c = st[k]
                    sh = K.vsphere(c["r_out"], 40) - (K.vsphere(c["r_in"], 40) if c["r_in"] > 0 else M())
                    its.append((sh - K.box(0, 7, -7, 0, -7, 7), K.coat_colour(c, tot)[0]))
                if its:
                    draw_many(ax2, its)
                lst = st[n_have - 1] if n_have else s
                lab = K.coat_colour(lst, tot)[1]
                frame(ax2, (-6, -6, -6), (6, 6, 6), elev=25, azim=-60,
                      title=f"capsule so far ({n_have}/{len(st)} coats), last added:\n{lst['material']} {lab}, "
                            f"{lst['thickness']:.2f} mm" if n_have else "capsule so far: nothing yet")
                fig.suptitle(f"E33: building the {tn.replace('_', ' ')} capsule inside out (one mould per coat)", fontsize=10)
                w.grab_frame()
        for _ in range(2):
            w.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    figure()
    anim()
    print("ok")

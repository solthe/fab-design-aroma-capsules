"""E33: a ready-to-print kit for the concentric aroma capsules (moulds, silicone masters, a cut-away display
model, build sheets and web assets).

Input  : runs/v2/recipes_exact/{target}_K5.json (falls back to runs/v2/recipes/, marked OLD SOLVER),
         runs/v2/printkit/predictions.json (e33_predict.py: timing + build tolerance), optionally
         runs/v2/e31/b/*.json (non-concentric E31b designs: display model only).
Output : runs/v2/printkit/<target>/ {direct/, silicone/, model/, BUILD.md, recipe.json}, web/, checks.json, README.md.

A capsule is built from the inside out: stage 0 = the core sphere, stage s = coat s cast around the stage s-1
part in a two-part spherical cavity of the coat's outer diameter. Every mould is built with manifold3d
(exact mesh booleans; output is manifold by construction) and checked again with trimesh (watertight,
consistent winding), for cavity volume (assembled halves, measured from the meshes) and for overhangs in
the print orientation (faces steeper than 45 deg that are not on the bed would need support).

Geometry conventions (mm): capsule radius R = 6; coat k from the surface spans depth [d0, d1], so its outer
radius is R - d0. Spheres are tessellated with a radius scaled so the faceted volume equals the ideal
sphere volume (volume-preserving tessellation), so cavity volume errors measure the mould, not the facets.

usage: python e33_printkit.py   (needs manifold3d + trimesh, pip-installed into the aroma env for E33)
"""
import copy, dataclasses, glob, io, json, math, os, struct, zipfile
import numpy as np
import manifold3d as mf
import trimesh

M = mf.Manifold
R = 6.0
OUT = "runs/v2/printkit"
TARGETS = ("sequential", "lavender_first", "burst_then_sustain", "alternating")
GH = "https://github.com/solthe/fab-design-aroma-capsules"
BRANCH = "sim-v2"

# ---------------------------------------------------------------- materials (see BUILD.md for sources)
DENSITY = dict(isomalt=1.45, gelatin=1.25, cocoa_butter=0.91)   # g/cm^3 = mg/mm^3, fabricate.py (E7) values
# linear shrinkage allowance: cavity radius = coat radius x (1 + s)
ALLOW = dict(
    gelatin=(0.003, "water-based gel cast at ~45 C and chilled to 4 C: water density 0.9902 -> 0.99997 g/cm^3 "
                    "(standard water tables) = 1.0% volume = 0.33% linear; gel assumed to contract like water [ASSUMPTION: "
                    "no syneresis within the build time]"),
    isomalt=(0.003, "glassy isomalt contracts on cooling below its glass transition; no clean coefficient found "
                    "[ASSUMPTION: 0.3% linear, measure and adjust]"),
    cocoa_butter=(0.02, "max. linear contraction ~2% for well-seeded cocoa butter solidified at 16 C, almost all within "
                        "30 min (Lovegren & Feuge 1965, JAOCS 42, doi 10.1007/BF02540135); the maximum is used, so "
                        "a shell around a rigid core may end slightly thick or crack [measure and adjust]"))
PROCESS = dict(   # temperature, set, from fabricate.PROCESS (E7) unless marked
    gelatin=dict(pour="40-50 C (fabricate.py E7); cast as cool as it still pours (~35-37 C) when the core is gelatin "
                      "or cocoa butter, so the core surface does not remelt [ASSUMPTION]",
                 set="chill at 4-10 C (E7) for >= 20 min before opening [ASSUMPTION: conduction time r^2/alpha is "
                     "~4 min for r = 6 mm, alpha = 1.4e-7 m^2/s (water); gelation needs longer]",
                 prep="10-25% gelatin solution with the aroma emulsified in (E7)"),
    isomalt=dict(pour="melt at 160 C, cool to 120-130 C BEFORE adding aroma (E7: limonene boils at 176 C, linalool "
                      "at 198 C)",
                 set="room temperature, 5-10 min until glassy and hard [ASSUMPTION]",
                 prep="isomalt glass; aroma stirred in at 120-130 C (E7)"),
    cocoa_butter=dict(pour="temper: melt 45 C, cool 27 C, rework 31-32 C (E7); pour at 31-32 C",
                      set="15-18 C (E7) for >= 30 min (contraction is mostly complete in 30 min at 16 C, Lovegren & "
                          "Feuge 1965)",
                      prep="aroma dissolved in the fat (E7)"))
MELT_C = dict(gelatin=33, cocoa_butter=34, isomalt=60)  # [ASSUMPTION] approximate softening of a set core
POUR_C = dict(gelatin=45, cocoa_butter=32, isomalt=125)
AROMA_TOTAL_MG = (2.0, 2.0)          # lime, lavender per capsule (fabricate.shells_recipe default, E7)
OIL_DENSITY = dict(lime=0.84, lavender=0.86)   # g/mL, d-limonene / linalool (approximate) for µL conversions

COL_MAT = dict(isomalt="#E9C46A", gelatin="#F4A3A8", cocoa_butter="#8D5B3E")
COL_ARO = dict(lime="#7CC242", lavender="#9B6FD6")


@dataclasses.dataclass
class P:
    wall: float = 3.0          # side wall around the cavity (>= 2 mm)
    back: float = 3.0          # material behind the cavity pole (flat back)
    min_box: float = 22.0      # smallest mould block (handling)
    pin_d: float = 3.0
    pin_h: float = 3.0
    pin_clear: float = 0.3     # diametral clearance of the pin holes (FDM); 0.15 for resin
    sprue_min: float = 1.6
    sprue_max: float = 3.0
    funnel_deg: float = 35.0   # funnel half-angle (<= 45 deg: no support on the bed side)
    vent_d: float = 1.0
    needle_d: float = 0.8      # hole for a 0.5-0.6 mm stainless pin (drill out on FDM)
    post_min: float = 0.4
    post_max: float = 1.0
    min_gap_post: float = 0.2  # no standoffs if the coat is thinner than this
    tol: float = 0.02          # tessellation sagitta, mm
    sil_cover: float = 6.0     # silicone above the master dome
    frame_wall: float = 2.4


PP = P()


# ---------------------------------------------------------------- geometry helpers
def nseg(r, tol=PP.tol, lo=24, hi=128):
    n = math.pi * math.sqrt(max(r, 0.1) / (2 * tol))
    return int(min(hi, max(lo, 4 * math.ceil(n / 4))))


_VK = {}


def vsphere(r, n):
    """Sphere whose faceted volume equals 4/3 pi r^3."""
    if n not in _VK:
        _VK[n] = (4 / 3 * math.pi / M.sphere(1.0, n).volume()) ** (1 / 3)
    return M.sphere(r * _VK[n], n)


def cyl(x, y, z0, z1, d, d_top=None, n=32):
    return M.cylinder(z1 - z0, d / 2, (d_top if d_top is not None else d) / 2, n).translate((x, y, z0))


def box(x0, x1, y0, y1, z0, z1):
    return M.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def to_tm(m):
    me = m.to_mesh()
    return trimesh.Trimesh(np.asarray(me.vert_properties)[:, :3].astype(np.float64), np.asarray(me.tri_verts), process=False)


def write_stl(m, path, name="e33"):
    """Binary STL with numpy (no extra library needed)."""
    t = to_tm(m) if not isinstance(m, trimesh.Trimesh) else m
    tri = t.vertices[t.faces].astype(np.float32)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"] = nrm; rec["v"] = tri
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(name.encode()[:80].ljust(80, b" ")); f.write(struct.pack("<I", len(tri))); f.write(rec.tobytes())
    return t


def mesh_check(m, name, bed=True):
    t = to_tm(m)
    c = dict(file=name, triangles=int(len(t.faces)), manifold_status=str(m.status()).split(".")[-1],
             watertight=bool(t.is_watertight), winding_consistent=bool(t.is_winding_consistent),
             volume_mm3=round(float(m.volume()), 3), bodies=int(len(m.decompose())))
    if bed:   # overhang area in the print orientation (bed at z min)
        zmin = t.bounds[0, 2]; fn = t.face_normals; ctr = t.triangles_center
        over = (fn[:, 2] < -math.cos(math.radians(45))) & (ctr[:, 2] > zmin + 1e-3)
        c["overhang_area_mm2"] = round(float(t.area_faces[over].sum()), 3)
        c["bed_area_mm2"] = round(float(t.area_faces[(fn[:, 2] < -0.999) & (ctr[:, 2] < zmin + 1e-3)].sum()), 1)
    c["ok"] = bool(c["watertight"] and c["winding_consistent"] and c["manifold_status"] == "NoError"
                   and c["volume_mm3"] > 0 and (not bed or c["overhang_area_mm2"] < 0.5))
    return c


def hexcol(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0


def coat_colour(c, totals):
    base = hexcol(COL_MAT[c["material"]])
    sl = c["lime_mass"] / (totals[0] + 1e-12); sv = c["lavender_mass"] / (totals[1] + 1e-12)
    if max(sl, sv) < 0.02:
        return base, "blank"
    w_l, w_v = sl / (sl + sv), sv / (sl + sv)
    aro = w_l * hexcol(COL_ARO["lime"]) + w_v * hexcol(COL_ARO["lavender"])
    k = 0.45 + 0.35 * min(1.0, max(sl, sv) / 0.5)      # stronger tint for a larger share of the aroma
    lab = ("lime" if sl >= 0.02 else "") + ("+" if sl >= 0.02 and sv >= 0.02 else "") + ("lavender" if sv >= 0.02 else "")
    return (1 - k) * base + k * aro, lab


def to_hex(c):
    return "#" + "".join(f"{int(round(255 * min(1, max(0, v)))):02X}" for v in c)


# ---------------------------------------------------------------- moulds
def mould(r_out, r_core, material, stage, p=PP):
    """Two-half mould for a sphere of radius r_out around a core of radius r_core (0 for the core stage).
    Returns dict with print-oriented half A (bottom: pins, needle hole, standoffs), half B (top: pin holes,
    sprue, vent, standoffs), the assembled halves, cavity check and metadata."""
    s, _ = ALLOW[material]
    rc = r_out * (1 + s)
    W = max(p.min_box, 2 * rc + 2 * p.wall + 2 * (p.pin_d + 2.0))
    H = rc + p.back
    n = nseg(rc)
    a = W / 2 - p.pin_d / 2 - 1.5                      # pin centres (diagonal corners)
    gap = rc - r_core
    cav = vsphere(rc, n)
    sprue_d = min(float(np.clip(0.5 * rc, p.sprue_min, p.sprue_max)), rc)      # never wider than half the cavity
    vent_d = min(p.vent_d, 0.4 * rc)
    x_v = 0.6 * rc
    post_d = float(np.clip(0.3 * r_core, p.post_min, p.post_max))
    meta = dict(stage=stage, material=material, r_out=r_out, r_core=r_core, allowance=s, cavity_r=rc,
                cavity_d=2 * rc, block_mm=[W, W, 2 * H], gap_mm=gap, sprue_d=sprue_d, vent_d=vent_d)
    # --- half A, assembled frame: z in [-H, 0]
    A = box(-W / 2, W / 2, -W / 2, W / 2, -H, 0) - cav
    for (x, y) in ((a, a), (-a, -a)):
        A = A + cyl(x, y, -0.5, p.pin_h, p.pin_d, p.pin_d - 0.4)
    centring = []
    rhoA = 0.55 * r_core
    okA = stage > 0 and gap >= p.min_gap_post and rhoA - post_d / 2 > p.needle_d / 2 + 0.2 and r_core >= 0.8
    postsA, postsB = [], []
    if okA:
        for phi in (90, 210, 330):
            x, y = rhoA * math.cos(math.radians(phi)), rhoA * math.sin(math.radians(phi))
            z_top = -math.sqrt(r_core ** 2 - rhoA ** 2); z_bot = -math.sqrt(rc ** 2 - rhoA ** 2) - 0.4
            postsA.append(cyl(x, y, z_bot, z_top, post_d, n=16))
        A = A + M.batch_boolean(postsA, mf.OpType.Add) if len(postsA) > 1 else A
        centring.append(f"3 standoffs in half A ({post_d:.2f} mm posts touching the core at {rhoA:.2f} mm from the axis)")
    if stage > 0:
        A = A - cyl(0, 0, -H - 1, 0, p.needle_d, n=16)
        centring.append(f"needle hole on the axis of half A ({p.needle_d} mm, for a 0.5-0.6 mm stainless pin)")
    # stage dots on the parting face (count = stage + 1)
    for i in range(stage + 1):
        A = A - cyl(a - 2.5 * (i + 1) + 1.0, -a, -0.6, 0.1, 1.2, n=12)
    # --- half B, assembled frame: z in [0, H]
    B = box(-W / 2, W / 2, -W / 2, W / 2, 0, H) - cav
    for (x, y) in ((a, a), (-a, -a)):
        B = B - cyl(x, y, -0.1, p.pin_h + 0.5, p.pin_d + p.pin_clear)
    rhoB = max(0.55 * r_core, sprue_d / 2 + post_d / 2 + 0.4)
    okB = stage > 0 and gap >= p.min_gap_post and rhoB <= 0.8 * r_core
    if okB:
        for phi in (90, 210, 330):
            x, y = rhoB * math.cos(math.radians(phi)), rhoB * math.sin(math.radians(phi))
            z_bot = math.sqrt(r_core ** 2 - rhoB ** 2); z_top = math.sqrt(rc ** 2 - rhoB ** 2) + 0.4
            postsB.append(cyl(x, y, z_bot, z_top, post_d, n=16))
        B = B + M.batch_boolean(postsB, mf.OpType.Add)
        centring.append(f"3 standoffs in half B (hold the core down against buoyancy, {rhoB:.2f} mm from the axis)")
    fun_h = 2.0
    fun_top = sprue_d + 2 * fun_h * math.tan(math.radians(p.funnel_deg))
    B = B - cyl(0, 0, -0.1, H + 0.1, sprue_d) - cyl(0, 0, H - fun_h, H + 0.01, sprue_d, fun_top)
    B = B - cyl(x_v, 0, 0, H + 0.1, vent_d, n=16)
    for i in range(stage + 1):
        B = B - cyl(a - 2.5 * (i + 1) + 1.0, a, -0.1, 0.6, 1.2, n=12)
    if stage > 0 and not (okA or okB):
        centring.append("no standoffs fit (core or gap too small): centre on the needle only")
    # --- cavity check from the assembled meshes
    shell = box(-W / 2, W / 2, -W / 2, W / 2, -H, H) - (A + B)
    cavity = shell ^ vsphere(rc * 1.01 + 0.002, 128)          # 1% margin keeps sprue/vent stubs negligible
    v_ideal = 4 / 3 * math.pi * rc ** 3
    v_posts = sum(m.volume() for m in postsA + postsB) if (postsA or postsB) else 0.0
    v_posts_in = sum((m ^ vsphere(rc, n)).volume() for m in postsA + postsB) if (postsA or postsB) else 0.0
    vc = cavity.volume()
    meta["cavity_check"] = dict(cavity_mesh_mm3=round(vc, 3), ideal_cavity_mm3=round(v_ideal, 3),
                                err_vs_cavity_pct=round(100 * (vc - v_ideal) / v_ideal, 3),
                                standoff_mm3=round(v_posts, 4),
                                err_without_standoffs_pct=round(100 * (vc + v_posts_in - v_ideal) / v_ideal, 3),
                                cavity_vs_nominal_coat_sphere_pct=round(100 * (vc - 4 / 3 * math.pi * r_out ** 3)
                                                                        / (4 / 3 * math.pi * r_out ** 3), 3))
    meta["centring"] = centring or ["core stage: nothing to centre"]
    A_print = A.translate((0, 0, H))                    # back on the bed, parting face up (cavity opens up)
    B_print = B.rotate((180, 0, 0)).translate((0, 0, H))
    return dict(A=A_print, B=B_print, A_asm=A, B_asm=B, meta=meta, W=W, H=H, rc=rc, n=n,
                posts=(okA, okB, rhoA, rhoB, post_d), a=a, x_v=x_v, sprue_d=sprue_d, vent_d=vent_d)


def isomalt_plug(md, r_core, p=PP):
    """Plug for casting an isomalt hemispherical CUP in half A (alternative to pouring 125 C isomalt onto a
    soft core): a plate that seats on A's parting face over its pins, with a hemisphere of the core radius."""
    W = md["W"]; a = md["a"]
    plate = box(-W / 2, W / 2, -W / 2, W / 2, 0, 2.0)
    for (x, y) in ((a, a), (-a, -a)):
        plate = plate - cyl(x, y, -0.1, 2.1, p.pin_d + p.pin_clear)
    dome = vsphere(r_core, nseg(r_core)) ^ box(-r_core - 1, r_core + 1, -r_core - 1, r_core + 1, -r_core - 1, 0.5)
    plug = plate + dome
    # print orientation: plate on the bed, dome up
    return plug.rotate((180, 0, 0)).translate((0, 0, 2.0))


def silicone_master(md, r_core, stage, p=PP):
    """Masters for the food-safe path: print these (PLA/PETG/resin), cast platinum silicone halves on them."""
    rc, n, W = md["rc"], md["n"], md["W"]
    a = md["a"]
    base_t = 3.0
    Wp = W
    plate = box(-Wp / 2, Wp / 2, -Wp / 2, Wp / 2, -base_t, 0)
    dome = vsphere(rc, n) ^ box(-rc - 1, rc + 1, -rc - 1, rc + 1, -0.5, rc + 1)   # overlaps the plate (no internal faces)
    key_r = 1.5
    keys = [vsphere(key_r, 24).translate((x, y, 0)) ^ box(x - 2, x + 2, y - 2, y + 2, -0.5, 2) for (x, y) in ((a, -a), (-a, a))]
    dimples = [vsphere(key_r, 24).translate((x, y, 0)) for (x, y) in ((a, a), (-a, -a))]
    base = plate + dome + keys[0] + keys[1] - dimples[0] - dimples[1]
    okA, okB, rhoA, rhoB, post_d = md["posts"]
    # blind holes in the dome -> silicone standoffs (the dome is the cavity; silicone posts point to the core)
    holes = []
    rho = rhoB if okB else (rhoA if okA else None)
    if rho is not None:
        for phi in (90, 210, 330):
            x, y = rho * math.cos(math.radians(phi)), rho * math.sin(math.radians(phi))
            holes.append(cyl(x, y, math.sqrt(r_core ** 2 - rho ** 2), rc + 0.5, post_d, n=16))
        for h in holes:
            base = base - h
    H_sil = rc + p.sil_cover
    sprue = cyl(0, 0, -0.5, H_sil + 1.0, md["sprue_d"])                 # rods start inside the plate/dome
    vent = cyl(md["x_v"], 0, -0.5, H_sil + 1.0, md["vent_d"], n=16)
    mA = base
    mB = base + sprue + vent
    # frame: four walls around the plate; inner = plate + 0.4 clearance
    ci = Wp + 0.4; fw = p.frame_wall
    frame = box(-ci / 2 - fw, ci / 2 + fw, -ci / 2 - fw, ci / 2 + fw, 0, base_t + H_sil) - box(-ci / 2, ci / 2, -ci / 2, ci / 2, -1, base_t + H_sil + 1)
    v_sil = Wp * Wp * H_sil - 2 / 3 * math.pi * rc ** 3
    return dict(master_A=mA.translate((0, 0, base_t)), master_B=mB.translate((0, 0, base_t)), frame=frame,
                silicone_ml_per_half=v_sil / 1000.0, H_sil=H_sil, standoffs=bool(holes))


# ---------------------------------------------------------------- display model
def shells_model(radii_pairs, scale=4.0, cut="half"):
    """radii_pairs: list of (r_out, r_in) per coat (from the surface). Returns list of Manifolds (cut)."""
    rmax = max(r for r, _ in radii_pairs) * scale
    n = nseg(rmax, tol=0.05, hi=96)
    out = []
    for ro, ri in radii_pairs:
        m = vsphere(ro * scale, n)
        if ri > 1e-6:
            m = m - vsphere(ri * scale, n)
        if cut == "half":
            m = m ^ box(-rmax - 1, rmax + 1, -rmax - 1, rmax + 1, 0, rmax + 1)
        elif cut == "quadrant":
            m = m - box(0, rmax + 1, -rmax - 1, 0, -rmax - 1, rmax + 1)
        out.append(m)
    return out


def write_3mf(bodies, names, colours, path):
    """3MF with one coloured mesh object per body and a parent object holding them as components (slicers
    import it as one multi-part object; assign one filament per colour)."""
    objs, comps = [], []
    mats = "".join(f'<base name="{nm}" displaycolor="{to_hex(c)}FF"/>' for nm, c in zip(names, colours))
    for i, b in enumerate(bodies):
        t = to_tm(b)
        vs = "".join(f'<vertex x="{v[0]:.4f}" y="{v[1]:.4f}" z="{v[2]:.4f}"/>' for v in t.vertices)
        ts = "".join(f'<triangle v1="{f[0]}" v2="{f[1]}" v3="{f[2]}"/>' for f in t.faces)
        objs.append(f'<object id="{i + 2}" name="{names[i]}" type="model" pid="1" pindex="{i}"><mesh><vertices>{vs}</vertices>'
                    f'<triangles>{ts}</triangles></mesh></object>')
        comps.append(f'<component objectid="{i + 2}"/>')
    pid = len(bodies) + 2
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<resources><basematerials id="1">{mats}</basematerials>{"".join(objs)}'
             f'<object id="{pid}" name="capsule_cutaway" type="model"><components>{"".join(comps)}</components></object>'
             f'</resources><build><item objectid="{pid}"/></build></model>')
    ct = ('<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ct); z.writestr("_rels/.rels", rels); z.writestr("3D/3dmodel.model", model)


def write_glb(bodies, colours, names, path, alpha=None):
    sc = trimesh.Scene()
    for i, (b, c, nm) in enumerate(zip(bodies, colours, names)):
        t = to_tm(b)
        a = 1.0 if alpha is None else alpha[i]
        mat = trimesh.visual.material.PBRMaterial(name=nm, baseColorFactor=[*[float(v) for v in c], a],
                                                  metallicFactor=0.0, roughnessFactor=0.7,
                                                  alphaMode="BLEND" if a < 1 else "OPAQUE")
        t.visual = trimesh.visual.TextureVisuals(material=mat)
        sc.add_geometry(t, node_name=nm, geom_name=nm)
    data = sc.export(file_type="glb")
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


# ---------------------------------------------------------------- recipes
def load_recipe(tn):
    p = f"runs/v2/recipes_exact/{tn}_K5.json"
    if os.path.exists(p):
        return json.load(open(p)), p, "shell_exact (E29/E30)"
    p = f"runs/v2/recipes/{tn}_K5.json"
    return json.load(open(p)), p, "OLD SOLVER aroma_sim (recipes_exact missing)"


def stages_of(design):
    """Build stages inside-out: stage 0 = innermost coat (core sphere)."""
    st = []
    for i, c in enumerate(reversed(design)):
        k = len(design) - 1 - i                     # index from the surface
        d0, d1 = c["depth_mm"]
        r_out, r_in = R - d0, (R - d1 if i > 0 else 0.0)
        if i == 0:
            r_in = 0.0
        st.append(dict(stage=i, coat_from_surface=k + 1, r_out=r_out, r_in=r_in, thickness=r_out - r_in, **c))
    return st


def method_for(t, stage, material, r_out):
    if stage == 0:
        if 2 * r_out < 3.0:
            return ("core", "drop-form or resin/silicone mould",
                    f"a {2 * r_out:.2f} mm core is below FDM resolution: cast it in a resin-printed or silicone mould, or "
                    "form it as a drop (gelatin: drip warm solution into chilled oil; cocoa butter/isomalt: a drop on a "
                    "cold non-stick sheet, then roll) and check the diameter [ASSUMPTION: technique choice]")
        return ("core", "cast", "cast the core sphere in the stage-0 mould")
    if t >= 1.0:
        return ("cast", "cast", "cast around the previous stage in this stage's mould")
    if t >= 0.5:
        return ("cast or dip", "cast (resin/silicone mould) or dip",
                "thin enough that a printed FDM mould is too coarse: cast in a resin-printed or silicone mould, or dip-coat "
                "and use the mould cavity as a go/no-go gauge")
    return ("dip", "dip coat; mould = gauge",
            "below ~0.5 mm a melt will not fill the gap reliably [ASSUMPTION, E4: 0.3 mm = dip coating, moulding ~1.2 mm]: "
            "dip-coat (repeat dips), then use this cavity as a go/no-go gauge (the part must close in it)")


# ---------------------------------------------------------------- per-recipe kit
def build_recipe(tn, preds, checks, web_index):
    rec, path, solver = load_recipe(tn)
    design = rec["design"]
    tot = (sum(c["lime_mass"] for c in design), sum(c["lavender_mass"] for c in design))
    st = stages_of(design)
    d = f"{OUT}/{tn}"
    for sub in ("direct", "silicone", "model"):
        os.makedirs(f"{d}/{sub}", exist_ok=True)
    files, stage_rows = [], []
    pred = preds.get(tn) if preds else None
    tol_by_depth = {round(t["depth_mm"], 4): t["tolerance_mm"] for t in pred["tolerance"]} if pred else {}
    cum_mass = 0.0
    for s in st:
        mat = s["material"]
        md = mould(s["r_out"], s["r_in"], mat, s["stage"])
        sm = silicone_master(md, s["r_in"], s["stage"])
        tag = f"stage{s['stage']}_{mat}_D{2 * s['r_out']:.2f}"
        out = {f"direct/{tag}_half_A.stl": md["A"], f"direct/{tag}_half_B.stl": md["B"],
               f"silicone/{tag}_master_A.stl": sm["master_A"], f"silicone/{tag}_master_B.stl": sm["master_B"],
               f"silicone/{tag}_frame.stl": sm["frame"]}
        if mat == "isomalt" and s["stage"] > 0 and s["thickness"] >= 0.5:
            out[f"direct/{tag}_isomalt_cup_plug.stl"] = isomalt_plug(md, s["r_in"])
        for rel, m in out.items():
            write_stl(m, f"{d}/{rel}", name=f"E33 {tn} {rel}")
            c = mesh_check(m, f"{tn}/{rel}")
            checks["meshes"].append(c); files.append(rel)
        cc = md["meta"]["cavity_check"]
        checks["cavities"].append(dict(target=tn, stage=s["stage"], material=mat, **cc,
                                       ok=abs(cc["err_vs_cavity_pct"]) < 2))
        vol = 4 / 3 * math.pi * (s["r_out"] ** 3 - s["r_in"] ** 3)
        mass = vol * DENSITY[mat]
        cum_mass += mass
        lime_mg = s["lime_mass"] / (tot[0] + 1e-12) * AROMA_TOTAL_MG[0]
        lav_mg = s["lavender_mass"] / (tot[1] + 1e-12) * AROMA_TOTAL_MG[1]
        how = method_for(s["thickness"], s["stage"], mat, s["r_out"])
        depth_top = round(R - s["r_out"], 4)
        tol = tol_by_depth.get(depth_top)
        warn = []
        if s["stage"] > 0:
            core_mat = st[s["stage"] - 1]["material"]
            if core_mat == mat:
                warn.append(f"the {mat} part's surface remelts and fuses with the new coat: fine for one material, but keep "
                            "contact short so aroma does not migrate across the boundary [ASSUMPTION]")
            elif POUR_C[mat] > MELT_C[core_mat] + 2:
                warn.append(f"pour {POUR_C[mat]} C onto a {core_mat} part that softens near {MELT_C[core_mat]} C: "
                            + ("pre-chill/freeze the part and pour minimal melt, or cast two isomalt cups with the plug "
                               "and join them around the part with a dab of molten isomalt (as for chocolate shells, E7)"
                               if mat == "isomalt" else "pre-chill the part, pour as cool as possible"))
            if DENSITY[mat] > DENSITY[core_mat]:
                warn.append(f"the part ({core_mat}, {DENSITY[core_mat]}) is lighter than the melt ({mat}, {DENSITY[mat]}): "
                            "it will float; keep the needle in / rely on the half-B standoffs")
        colour, aro_lab = coat_colour(s, tot)
        stage_rows.append(dict(stage=s["stage"], coat_from_surface=s["coat_from_surface"], material=mat,
                               r_out=s["r_out"], r_in=s["r_in"], thickness=s["thickness"],
                               outer_d=2 * s["r_out"], cavity_d=md["meta"]["cavity_d"], allowance=ALLOW[mat][0],
                               volume_mm3=vol, mass_mg=mass, cum_mass_mg=cum_mass,
                               lime_share=s["lime_mass"] / (tot[0] + 1e-12), lav_share=s["lavender_mass"] / (tot[1] + 1e-12),
                               lime_mg=lime_mg, lav_mg=lav_mg, method=how, tol_mm=tol, warnings=warn,
                               centring=md["meta"]["centring"], files=[r for r in out], block=md["meta"]["block_mm"],
                               silicone_ml=sm["silicone_ml_per_half"], colour=to_hex(colour), aroma_label=aro_lab,
                               sub_doses=s.get("sub_doses")))
    # display model: 4x, cut in half, one body per coat
    pairs = [(R - c["depth_mm"][0], (R - c["depth_mm"][1]) if k < len(design) - 1 else 0.0) for k, c in enumerate(design)]
    bodies = shells_model(pairs, 4.0, "half")
    cols = [coat_colour(c, tot)[0] for c in design]
    names = [f"coat{k + 1}_{c['material']}_{coat_colour(c, tot)[1]}" for k, c in enumerate(design)]
    for k, b in enumerate(bodies):
        rel = f"model/{names[k]}_x4_half.stl"
        write_stl(b, f"{d}/{rel}"); files.append(rel)
        checks["meshes"].append(mesh_check(b, f"{tn}/{rel}", bed=False))
    union = M.batch_boolean(bodies, mf.OpType.Add)
    checks["meshes"].append(mesh_check(union, f"{tn}/model (all coats as one print, x4)"))
    write_3mf(bodies, names, cols, f"{d}/model/{tn}_cutaway_x4.3mf"); files.append(f"model/{tn}_cutaway_x4.3mf")
    # web assets (1x scale, mm)
    os.makedirs(f"{OUT}/web", exist_ok=True)
    q = shells_model(pairs, 1.0, "quadrant")
    q = [b for b in q]
    sz = write_glb(q, cols, names, f"{OUT}/web/{tn}_capsule.glb")
    last = stage_rows[-1]
    mo = mould(last["r_out"], last["r_in"], last["material"], last["stage"])
    A_asm, B_asm = mo["A_asm"], mo["B_asm"]
    gap = 6.0
    szm = write_glb([A_asm.translate((0, 0, -gap)), B_asm.translate((0, 0, gap))],
                    [hexcol("#9AA5B1"), hexcol("#C9D1D9")], ["half_A", "half_B"], f"{OUT}/web/{tn}_mould_outer.glb",
                    alpha=[1.0, 0.55])
    raw = f"https://raw.githubusercontent.com/solthe/fab-design-aroma-capsules/{BRANCH}/sim/{OUT}"
    blob = f"{GH}/blob/{BRANCH}/sim/{OUT}"
    web = dict(target=tn, recipe=path, solver=solver, R_mm=R, display_scale=4.0, aroma_total_mg=AROMA_TOTAL_MG,
               coats=[dict(coat_from_surface=k + 1, build_stage=len(design) - 1 - k, material=c["material"],
                           r_outer_mm=round(R - c["depth_mm"][0], 4),
                           r_inner_mm=round((R - c["depth_mm"][1]) if k < len(design) - 1 else 0.0, 4),
                           thickness_mm=round(c["thickness_mm"], 4),
                           lime_share=round(c["lime_mass"] / (tot[0] + 1e-12), 4),
                           lavender_share=round(c["lavender_mass"] / (tot[1] + 1e-12), 4),
                           color=to_hex(cols[k]), label=coat_colour(c, tot)[1],
                           method=next(r["method"][0] for r in stage_rows if r["coat_from_surface"] == k + 1))
                      for k, c in enumerate(design)],
               mass_mg=round(cum_mass, 1),
               predicted=(dict(onset_s=pred["nominal"]["onset_s"], peak_s=pred["nominal"]["peak_s"],
                               eaters_p10_p50_p90=pred["eaters_p10_p50_p90"]) if pred else None),
               assets=dict(capsule_glb=f"web/{tn}_capsule.glb", capsule_glb_kb=round(sz / 1024, 1),
                           mould_glb=f"web/{tn}_mould_outer.glb", mould_glb_kb=round(szm / 1024, 1)),
               downloads=dict(build_sheet=f"{blob}/{tn}/BUILD.md", kit_zip=f"{raw}/{tn}_kit.zip",
                              folder=f"{GH}/tree/{BRANCH}/sim/{OUT}/{tn}",
                              files={r: f"{raw}/{tn}/{r}" for r in files}))
    json.dump(web, open(f"{OUT}/web/{tn}.json", "w"), indent=1)
    web_index[tn] = dict(json=f"web/{tn}.json", capsule_glb=web["assets"]["capsule_glb"], mould_glb=web["assets"]["mould_glb"])
    write_build_md(tn, rec, path, solver, stage_rows, pred, d, tot, names, cols)
    json.dump(dict(target=tn, source=path, solver=solver, stages=stage_rows), open(f"{d}/recipe.json", "w"), indent=1)
    with zipfile.ZipFile(f"{OUT}/{tn}_kit.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in files + ["BUILD.md", "recipe.json"]:
            z.write(f"{d}/{f}", f"{tn}/{f}")
    return stage_rows


def fmt_tol(t):
    return (">=" if t is not None and t >= 0.3 else "") + (f"+-{2 * t:.2f}" if t is not None else "n/a")


def write_build_md(tn, rec, path, solver, rows, pred, d, tot, names, cols):
    L = [f"# Build sheet: {tn.replace('_', ' ')} capsule (5 coats, 12 mm)", "",
         f"Recipe: `sim/{path}` (solver: {solver}; source: {rec.get('source', '?')}). Generated by `sim/e33_printkit.py` (E33).",
         "Everything marked [ASSUMPTION] is not measured; check it on a test build. Masses use the densities in",
         "`sim/fabricate.py` (E7: isomalt 1.45, gelatin 1.25, cocoa butter 0.91 g/cm^3); a hydrated gelatin gel is closer",
         "to ~1.05 g/cm^3 [ASSUMPTION], so weigh a blank gelatin sphere first and rescale the gelatin masses.",
         f"Aroma: {AROMA_TOTAL_MG[0]} mg lime + {AROMA_TOTAL_MG[1]} mg lavender per capsule (E7 convention), on a pure-compound basis",
         "(d-limonene / linalool); scale by the assay of the flavour oil you use.", "",
         "## Two ways to make the moulds", "",
         "1. **Food-safe (recommended): silicone from printed masters.** Print `silicone/*_master_A.stl`, `*_master_B.stl` and",
         "   `*_frame.stl` (PLA, PETG or resin; 0.1-0.2 mm layers; sand or coat the dome smooth). Put the frame over master A,",
         "   pour degassed food-grade platinum-cure silicone (rated for food contact, e.g. compliant with FDA 21 CFR 177.2600,",
         "   and for >= 150 C if the stage is isomalt) to the frame top, cure, demould. Repeat on master B (it carries the sprue",
         "   and vent rods). The two silicone halves are identical in their keys (bump + dimple), so either one mates with the",
         "   other when flipped. Printed plastic is porous and scratches; do not use it in repeated food contact.",
         "   Platinum silicone shrinks < 0.1% linear [ASSUMPTION: typical datasheet value].",
         "2. **Quick prototype: print the mould directly** (`direct/*_half_A.stl`, `*_half_B.stl`). Only for one-off tests with",
         "   food you do not eat. PLA softens near 60 C and PETG near 80 C, so neither takes isomalt (120-130 C); use a",
         "   high-temperature resin or the silicone path for isomalt. Both halves print flat back down, parting face up, no",
         "   supports (checked: no overhang > 45 deg off the bed). Half A has the pins, the needle hole and the lower",
         "   standoffs; half B has the pin holes, the sprue (with funnel), the vent and the upper standoffs. Dots on the parting",
         "   face count the stage (stage 0 = 1 dot).", "",
         "Cavity diameters include a linear shrinkage allowance per material: " +
         "; ".join(f"**{k}** +{100 * v[0]:.1f}% ({v[1]})" for k, v in ALLOW.items()) + ".",
         "FDM holes and cavities print ~0.1-0.2 mm undersize and resin ~0.05 mm, which is larger than these allowances for",
         "small parts: print the stage's mould, cast one blank sphere, measure it, and correct the scale in the slicer.", "",
         "## Bill of materials (per capsule)", "",
         "| stage | coat (from surface) | material | aroma | outer D mm | thickness mm | volume mm^3 | mass mg | lime mg (share) | lavender mg (share) | conc. mg aroma / g |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        conc = f"{1000 * r['lime_mg'] / r['mass_mg']:.2f} / {1000 * r['lav_mg'] / r['mass_mg']:.2f}"
        L.append(f"| {r['stage']} | {r['coat_from_surface']} | {r['material']} | {r['aroma_label']} | {r['outer_d']:.3f} | "
                 f"{r['thickness']:.3f} | {r['volume_mm3']:.1f} | {r['mass_mg']:.1f} | {r['lime_mg']:.3f} ({100 * r['lime_share']:.1f}%) | "
                 f"{r['lav_mg']:.3f} ({100 * r['lav_share']:.1f}%) | {conc} |")
    tm = rows[-1]["cum_mass_mg"]
    L += ["", f"Total capsule mass about {tm:.0f} mg. Batch: mix each coat material at the concentration above (mg aroma per g",
          "of coat material); e.g. a 10 g batch takes 10 x that many mg of aroma compound. Casting wastes most of a batch",
          f"(sprue, film); mix at least 5-10 g per coat. Silicone per stage: about 2 x the 'silicone mL' in the step table.",
          "Note: the doses assume the coat volume as designed; a coat that ends thicker carries more aroma. The",
          "weigh-each-stage check below catches this.", ""]
    if any(r["sub_doses"] for r in rows):
        L += ["Some coats have graded sub-doses (`sub_doses`): they are built as equal sub-layers by dip coating.", ""]
    L += ["## Step order (inside out)", ""]
    for r in rows:
        f = r["files"]
        L += [f"### Stage {r['stage']}: coat {r['coat_from_surface']} from the surface, {r['material']}"
              f"{' + ' + r['aroma_label'] if r['aroma_label'] != 'blank' else ' (blank)'}", "",
              f"- Target: sphere D = **{r['outer_d']:.3f} mm** (coat {r['thickness']:.3f} mm"
              + (f" around the {2 * r['r_in']:.3f} mm stage-{r['stage'] - 1} part" if r['stage'] else "") + f"); "
              f"cavity D = {r['cavity_d']:.3f} mm (allowance +{100 * r['allowance']:.1f}%).",
              f"- Method: **{r['method'][1]}**. {r['method'][2]}.",
              f"- Mould: `{f[0]}` + `{f[1]}` (direct) or silicone from `{f[2]}`, `{f[3]}`, `{f[4]}`"
              f" (about {r['silicone_ml']:.0f} mL silicone per half); block {r['block'][0]:.0f} x {r['block'][1]:.0f} x {r['block'][2]:.1f} mm."
              + (f" Isomalt cup alternative: `{f[5]}`." if len(f) > 5 else ""),
              f"- Material prep: {PROCESS[r['material']]['prep']}; pour: {PROCESS[r['material']]['pour']}.",
              f"- Centring: {'; '.join(r['centring'])}.",
              f"- Set: {PROCESS[r['material']]['set']}.",
              f"- Check: weigh the part, expect +{r['mass_mg']:.1f} mg (cumulative {r['cum_mass_mg']:.1f} mg, density-dependent); "
              f"calipers: D = {r['outer_d']:.3f} mm, {fmt_tol(r['tol_mm'])} mm for timing (onsets +-1 s), and the coat within "
              f"+-20% (D +-{0.4 * r['thickness']:.2f} mm); two perpendicular readings; "
              "trim the sprue stub and fill standoff/needle pits with a drop of the same material."]
        for w in r["warnings"]:
            L.append(f"- **Risk:** {w}.")
        L.append("")
    L += ["## Quality checks", "",
          "- **Weigh every stage** (0.1 mg balance if available; otherwise weigh 5 capsules together). A coat more than 20%",
          "  off its expected mass fails (the same 20% rule as `docs/LAB_PROTOCOL.md` stage C for thickness).",
          "- **Diameter** with calipers after each stage, two perpendicular readings; the tolerance below is the largest",
          "  shift of that coat boundary that keeps both onsets within 1 s of the design (exact solver, one boundary at a",
          "  time, both signs, coat aroma masses fixed, `sim/e33_predict.py`; half of the protocol's +-2 s onset criterion).",
          "  Apply the tighter of this and the 20% thickness rule.",
          "- **Cut a sacrificial capsule in half** and measure each coat (LAB_PROTOCOL stage C: discard if any coat is > 20% off).", ""]
    if pred:
        L += ["| boundary | depth mm | diameter at that stage mm | boundary tolerance mm (onsets +-1 s) | caliper tolerance on D mm | boundary tolerance mm if f2 may drop <= 5 |",
              "|---|---|---|---|---|---|"]
        for t in pred["tolerance"]:
            ge = ">=" if t["tolerance_mm"] >= 0.3 else ""
            f2t = t.get("tolerance_onset_and_f2_mm")
            L.append(f"| {'outer surface' if t['boundary'] == 0 else 'coat ' + str(t['boundary']) + '/' + str(t['boundary'] + 1)} | "
                     f"{t['depth_mm']:.3f} | {t['diameter_mm']:.3f} | {ge}+-{t['tolerance_mm']:.3f} | {ge}+-{2 * t['tolerance_mm']:.3f} | "
                     f"{'<' if f2t == 0 else ('>=' if f2t and f2t >= 0.3 else '')}+-{max(f2t or 0, 0.025):.3f} |")
        L += ["", "The f2 similarity score is far more sensitive than the onsets: 25-50 µm on most boundaries already costs",
              "5 f2 points. Dip coating and casting are unlikely to hold that, so expect the measured f2 to scatter below the",
              "design value even when the onsets are on target. (Scan step 0.025 mm; '<' = fails even at 0.025 mm.)", ""]
        n = pred["nominal"]; e = pred["eaters_p10_p50_p90"]
        L += ["## Predicted release, to compare against", "",
              f"Exact solver, nominal eater: lime onset {n['onset_s'][0]:.1f} s, peak {n['peak_s'][0]:.0f} s; lavender onset "
              f"{n['onset_s'][1]:.1f} s, peak {n['peak_s'][1]:.0f} s (target onsets {n['onset_target_s'][0]:.1f} / "
              f"{n['onset_target_s'][1]:.1f} s); loss {n['loss']:.4f}, f2 {n['f2'][0]:.0f} / {n['f2'][1]:.0f}.",
              f"Over 256 fresh eaters (E20 draws), p10 / p50 / p90: lime onset {'/'.join(f'{v:.1f}' for v in e['onset_lime'])} s, "
              f"lavender onset {'/'.join(f'{v:.1f}' for v in e['onset_lav'])} s, lime peak {'/'.join(f'{v:.0f}' for v in e['peak_lime'])} s, "
              f"lavender peak {'/'.join(f'{v:.0f}' for v in e['peak_lav'])} s; both f2 >= 50 for {100 * e['pass_share_f2_both']:.0f}% of eaters.", ""]
        lp = "runs/v2/e30/lab_predictions_exact.json"
        if tn == "sequential" and os.path.exists(lp):
            j = json.load(open(lp))
            L += [f"The pre-registered stage C comparison (`sim/{lp}`, 128 eaters): lavender onset "
                  f"{'/'.join(f'{v:.1f}' for v in j['eaters_p10_p50_p90']['onset_lav'])} s (p10/p50/p90); vs gelatin speed "
                  + ", ".join(f"{k}x: {v['onset_s'][1]:.1f} s" for k, v in j["vs_v_gel"].items()) + ".", ""]
    L += ["## Display model (4x, multi-colour FDM)", "",
          f"`model/{tn}_cutaway_x4.3mf`: the capsule at 4x (48 mm) cut in half, one body per coat, coloured by material",
          "and aroma; the same bodies as separate STLs in `model/`. Load the 3MF as one multi-part object, give each colour",
          "a filament, print flat (cut) face down, no supports. Colour key:", "",
          "| coat | body | colour |", "|---|---|---|"]
    for k, (nm, c) in enumerate(zip(names, cols)):
        L.append(f"| {k + 1} | {nm} | {to_hex(c)} |")
    L += ["", "Material base colours: " + ", ".join(f"{k} {v}" for k, v in COL_MAT.items()) + "; aroma tints: " +
          ", ".join(f"{k} {v}" for k, v in COL_ARO.items()) + " (tint strength grows with the coat's share of that aroma).", ""]
    open(f"{d}/BUILD.md", "w").write("\n".join(L))


# ---------------------------------------------------------------- E31 (non-concentric) designs: display model
def e31_models(checks, web_index):
    files = sorted(glob.glob("runs/v2/e31/b/*.json"))
    if not files:
        return []
    import e31b_3d as B3
    best = {}
    for f in files:
        j = json.load(open(f))
        if "coats" not in j or "features" not in j:
            continue
        if j["target"] not in best or j["loss"] < best[j["target"]][1]["loss"]:
            best[j["target"]] = (f, j)
    done = []
    os.makedirs(f"{OUT}/e31", exist_ok=True)
    for tn, (f, j) in sorted(best.items()):
        coats, feats = j["coats"], j["features"]
        tot = (sum(c["lime_mass"] for c in coats) + sum(v.get("lime_mass", 0) for v in feats.values()),
               sum(c["lavender_mass"] for c in coats) + sum(v.get("lavender_mass", 0) for v in feats.values()))
        def geom(S, n, n_p, n_c):
            dirs = B3.DIRS; masks = B3.MASKS
            def feat_body(kind):
                ft = feats.get(kind)
                if not ft or ft.get("n", 0) == 0:
                    return None
                msk = masks[B3.COUNTS.index(int(ft["n"]))]
                parts = []
                for dv in dirs[msk]:
                    dv = np.asarray(dv, float)
                    if kind == "pockets":
                        parts.append(vsphere(ft["radius_mm"] * S, n_p).translate(tuple((R - ft["depth_mm"]) * S * dv)))
                    else:
                        Lc = ft["depth_mm"] + 0.5
                        c = M.cylinder(Lc * S, ft["radius_mm"] * S, ft["radius_mm"] * S, n_c)
                        zax = np.array([0, 0, 1.0]); ax = np.cross(zax, dv); s_ = np.linalg.norm(ax); c_ = float(zax @ dv)
                        if s_ < 1e-9:
                            rot = np.eye(3) if c_ > 0 else np.diag([1, -1, -1.0])
                        else:
                            k = ax / s_; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                            rot = np.eye(3) + s_ * K + (1 - c_) * K @ K
                        T = np.hstack([rot, (rot @ np.array([0, 0, (R - ft["depth_mm"]) * S]))[:, None]])
                        parts.append(c.transform(T.tolist()))
                return M.batch_boolean(parts, mf.OpType.Add) ^ vsphere(R * S, n)
            ch = feat_body("channels"); po = feat_body("pockets")
            if po is not None and ch is not None:
                po = po - ch
            bodies, names, cols, regions = [], [], [], []
            occ = [b for b in (ch, po) if b is not None]
            occupied = M.batch_boolean(occ, mf.OpType.Add) if occ else None
            for k, c in enumerate(coats):
                ro = (R - c["depth_mm"][0]) * S; ri = (R - c["depth_mm"][1]) * S if k < len(coats) - 1 else 0
                b = vsphere(ro, n) - (vsphere(ri, n) if ri > 0 else M())
                if occupied is not None:
                    b = b - occupied
                bodies.append(b); col, lab = coat_colour(c, tot); cols.append(col)
                names.append(f"coat{k + 1}_{c['material']}_{lab}")
                regions.append(dict(kind="coat", **{a: c[a] for a in ("material", "lime_mass", "lavender_mass")}))
            for kind, b in (("pockets", po), ("channels", ch)):
                if b is None:
                    continue
                ft = feats[kind]; col, lab = coat_colour(ft, tot)
                bodies.append(b); cols.append(col); names.append(f"{kind}_{ft['material']}_{lab}")
                regions.append(dict(kind=kind, n=ft["n"], radius_mm=ft["radius_mm"], depth_mm=ft["depth_mm"],
                                    **{a: ft[a] for a in ("material", "lime_mass", "lavender_mass")}))
            return bodies, names, cols, regions
        S = 4.0
        bodies, names, cols, regions = geom(S, nseg(R * S, tol=0.05, hi=96), 32, 24)
        half = [b ^ box(-R * S - 1, R * S + 1, -R * S - 1, R * S + 1, 0, R * S + 1) for b in bodies]
        keep = [i for i, b in enumerate(half) if not b.is_empty()]
        d = f"{OUT}/e31/{tn}"
        os.makedirs(d, exist_ok=True)
        for i in keep:
            write_stl(half[i], f"{d}/{names[i]}_x4_half.stl")
            checks["meshes"].append(mesh_check(half[i], f"e31/{tn}/{names[i]}_x4_half.stl", bed=False))
        write_3mf([half[i] for i in keep], [names[i] for i in keep], [cols[i] for i in keep], f"{d}/{tn}_e31_cutaway_x4.3mf")
        wb, _, _, _ = geom(1.0, 36, 12, 10)                 # coarser tessellation for the web (< ~300 KB)
        q = [b - box(0, R + 1, -R - 1, 0, -R - 1, R + 1) for b in wb]
        qk = [i for i, b in enumerate(q) if not b.is_empty()]
        sz = write_glb([q[i] for i in qk], [cols[i] for i in qk], [names[i] for i in qk], f"{OUT}/web/{tn}_e31_capsule.glb")
        vols = [b.volume() / S ** 3 for b in bodies]
        rows = []
        for nm, rg, v in zip(names, regions, vols):
            mass = v * DENSITY[rg["material"]]
            rows.append(dict(body=nm, volume_mm3=round(v, 2), mass_mg=round(mass, 1),
                             lime_mg=round(rg["lime_mass"] / (tot[0] + 1e-12) * AROMA_TOTAL_MG[0], 3),
                             lavender_mg=round(rg["lavender_mass"] / (tot[1] + 1e-12) * AROMA_TOTAL_MG[1], 3), **rg))
        json.dump(dict(target=tn, source=f, loss=j["loss"], regions=rows, glb=f"web/{tn}_e31_capsule.glb", glb_kb=round(sz / 1024, 1),
                       colours=[to_hex(c) for c in cols]), open(f"{OUT}/web/{tn}_e31.json", "w"), indent=1)
        L = [f"# E31 design (non-concentric): {tn.replace('_', ' ')}", "",
             f"Source: `sim/{f}` (best of the E31b seeds, loss {j['loss']:.4f}). This design has pockets/channels, so it cannot",
             "be built by casting concentric coats: it is made by multi-material extrusion printing (`sim/e31c_fab.py` writes the",
             "G-code; two hemispheres printed flat side down, then joined). Here only a 4x cut-away display model is provided",
             f"(`{tn}_e31_cutaway_x4.3mf`, bodies also as STL).", "",
             "| body | material | volume mm^3 | mass mg | lime mg | lavender mg |", "|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['body']} | {r['material']} | {r['volume_mm3']} | {r['mass_mg']} | {r['lime_mg']} | {r['lavender_mg']} |")
        open(f"{d}/BUILD.md", "w").write("\n".join(L) + "\n")
        web_index[f"{tn}_e31"] = dict(json=f"web/{tn}_e31.json", capsule_glb=f"web/{tn}_e31_capsule.glb")
        done.append(tn)
    return done


def write_readme(summary, checks, e31):
    sm = checks["summary"]
    L = ["# E33 print kit for the timed aroma capsules", "",
         "Generated by `sim/e33_printkit.py` (moulds, masters, models, build sheets), `sim/e33_predict.py` (release timing and",
         "build tolerances, `predictions.json`) and `sim/e33_figs.py`. Notes and assumptions: `sim/runs/v2/E33_PRINTKIT_NOTE.md`.", "",
         "Each capsule (12 mm, 5 concentric coats) is built from the inside out: cast the core, then cast or dip each coat",
         "around the previous part, one mould per coat. Start with the build sheet.", "",
         "| recipe | build sheet | whole kit (zip) | capsule mass |", "|---|---|---|---|"]
    for tn, rows in summary.items():
        L.append(f"| {tn.replace('_', ' ')} | [{tn}/BUILD.md]({tn}/BUILD.md) | [{tn}_kit.zip]({tn}_kit.zip) | {rows[-1]['cum_mass_mg']:.0f} mg |")
    L += ["", "Per recipe folder:", "",
          "- `silicone/` **food-safe path (recommended)**: printed masters (`*_master_A.stl`, `*_master_B.stl`) and a pouring",
          "  frame (`*_frame.stl`) for casting two food-grade platinum-silicone mould halves per stage;",
          "- `direct/` quick-test path: the two mould halves printed directly (`*_half_A.stl` with pins, needle hole and",
          "  standoffs; `*_half_B.stl` with pin holes, sprue, vent and standoffs), plus an isomalt cup plug where useful.",
          "  Printed plastic is not food-safe for repeated contact, and PLA/PETG cannot take molten isomalt;",
          "- `model/` a 4x cut-away teaching model, one body per coat (STL each, and a coloured multi-body 3MF);",
          "- `recipe.json` every number on the build sheet.", "",
          "File names: `stage<k>_<material>_D<outer diameter mm>_...`; stage 0 is the core.", "",
          f"Checks (`checks.json`): {sm['meshes_ok']}/{sm['meshes']} meshes watertight, consistently wound, manifold and (for",
          "printed parts) free of > 45 deg overhangs off the bed; assembled cavity volume within "
          f"{sm['max_abs_cavity_err_pct']:.2f}% of the intended sphere for all {sm['cavities']} moulds.", "",
          "`web/`: compact JSON per recipe for a three.js viewer, GLB models (< 300 KB each), and `web/index.json`."]
    if e31:
        L += ["", "`e31/`: display models of the non-concentric E31b designs (" + ", ".join(e31) + "); these are printed,",
              "not cast (see `sim/e31c_fab.py`)."]
    L += ["", "To download one file on GitHub: open it and press 'Download raw file'. The zip holds a recipe's whole kit."]
    open(f"{OUT}/README.md", "w").write("\n".join(L) + "\n")


def main():
    preds = None
    if os.path.exists(f"{OUT}/predictions.json"):
        preds = json.load(open(f"{OUT}/predictions.json"))["targets"]
    checks = dict(meshes=[], cavities=[], params=dataclasses.asdict(PP),
                  allowance={k: v[0] for k, v in ALLOW.items()})
    web_index, summary = {}, {}
    for tn in TARGETS:
        rows = build_recipe(tn, preds, checks, web_index)
        summary[tn] = rows
        print(tn, "stages", len(rows), "mass", round(rows[-1]["cum_mass_mg"], 1), flush=True)
    e31 = e31_models(checks, web_index)
    print("e31 models:", e31, flush=True)
    checks["summary"] = dict(meshes=len(checks["meshes"]), meshes_ok=sum(c["ok"] for c in checks["meshes"]),
                             max_abs_cavity_err_pct=max(abs(c["err_vs_cavity_pct"]) for c in checks["cavities"]),
                             max_abs_err_without_standoffs_pct=max(abs(c["err_without_standoffs_pct"]) for c in checks["cavities"]),
                             cavities_ok=sum(c["ok"] for c in checks["cavities"]), cavities=len(checks["cavities"]))
    json.dump(checks, open(f"{OUT}/checks.json", "w"), indent=1)
    sizes = {os.path.basename(p): round(os.path.getsize(p) / 1024, 1) for p in sorted(glob.glob(f"{OUT}/web/*.glb"))}
    json.dump(dict(note="E33 print kit, web index (sim/e33_printkit.py). Asset paths are relative to sim/runs/v2/printkit/.",
                   github_folder=f"{GH}/tree/{BRANCH}/sim/{OUT}",
                   raw_base=f"https://raw.githubusercontent.com/solthe/fab-design-aroma-capsules/{BRANCH}/sim/{OUT}",
                   colours=dict(material=COL_MAT, aroma=COL_ARO), recipes=web_index, glb_kb=sizes),
              open(f"{OUT}/web/index.json", "w"), indent=1)
    write_readme(summary, checks, e31)
    print(json.dumps(checks["summary"]), sizes)


if __name__ == "__main__":
    main()

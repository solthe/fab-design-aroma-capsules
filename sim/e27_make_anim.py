"""E27 animation: the 5-coat recipe for a FAST gelatin eater (v_gel 0.13 mm/s, other rates nominal),
biting at the usual 3 s vs at the personal cue chosen by the E27a policy. -> runs/v2/anim/e27_recipe_bite.gif"""
import json, os, sys
import numpy as np, jax.numpy as jnp
import e27_sim as ES
from e15_design_space import desc_to_params
from e27a_bite import GRID
from e27_anim import make_gif

tn = sys.argv[1] if len(sys.argv) > 1 else "sequential"
vg = float(sys.argv[2]) if len(sys.argv) > 2 else 0.13
desc = json.load(open(f"runs/v2/recipes/{tn}_K5.json"))["design"]
ps = ES.PSim(tn); p = desc_to_params(desc, ps.grid)
th = ES.NOM.copy(); th[1] = vg
Ls = [float(ps.score1(p, jnp.asarray(np.r_[th[:9], t], jnp.float32))[0]) for t in GRID]
tb = float(GRID[int(np.argmin(Ls))]); print("losses", np.round(Ls, 4), "cue", tb)
os.makedirs("runs/v2/anim", exist_ok=True)
make_gif(tn, [("5-coat recipe, usual bite", desc, np.r_[th[:9], 3.0]), ("5-coat recipe, personal bite cue", desc, np.r_[th[:9], tb])],
         f"runs/v2/anim/e27_recipe_bite_{tn[:3]}.gif")

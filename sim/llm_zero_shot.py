"""E3b: score the LLM's zero-shot designs as-is (no search)."""
import json, numpy as np, jax.numpy as jnp
import common as Cm, designspaces as DS
llm = json.load(open("runs/v2/llm_designs.json")); out = {}
for tn in Cm.TARGETS:
    pr = Cm.Problem(tn); rows = []
    for d in llm[tn]:
        x = DS.shells_to_vec(d); p = DS.hard(DS.shells_params(DS.vec_to_shells(jnp.asarray(x, jnp.float32), 4), pr.grid, 6.0, pr.cfg.dx))
        m = pr.metrics(p); m.pop("C"); rows.append(m)
    out[tn] = rows
    print(tn, "LLM zero-shot losses", [round(r["loss"], 3) for r in rows])
json.dump(out, open("runs/v2/llm_zero_shot.json", "w"), indent=1)

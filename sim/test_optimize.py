import json, numpy as np
import optimize as O

def test_optimizer_reduces_loss_and_orders_aromas():
    spec = json.load(open("targets/sequential.json"))
    cfg = O.fast_config()
    logs = []
    res = O.optimize(spec, cfg, steps=60, seeds=[1], log=logs.append)
    first = float(logs[0].split("loss")[1].split()[0])
    assert res["loss"] < 0.2 * first                      # binary design is much better than the start
    C = np.asarray(res["sim"](res["params"], 8.0)["C"])
    assert C[:, 0].argmax() < C[:, 1].argmax()            # lime peaks before lavender

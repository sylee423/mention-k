"""
What the viz asks of the model. Runs in the browser via Pyodide, next to model.py.

The page sends the current settings as JSON and gets back every number it
draws. Nothing here adds to the model: it only calls model.py and reshapes
the results.
"""

import json

import numpy as np

from model import REPLY_SIZE, Model, Scenario, softmax

# The map's axes: cost of naming a place (x) by uncertainty about the questioner (y).
MAP_COSTS = np.linspace(0, 0.4, 201)
MAP_SIGMAS = np.linspace(0, 0.3, 109)

# When two replies tie, prefer this order (shorter replies first), so the
# "most probable reply" is well defined.
TIE_ORDER = [1, 2, 4, 3, 5, 6, 7, 0]


def best_reply(utility: np.ndarray) -> int:
    """The highest-utility reply, breaking ties by TIE_ORDER."""
    return TIE_ORDER[int(np.argmax(utility[..., TIE_ORDER]))]


def size_map(model: Model, sc: Scenario) -> list:
    """
    How many places the most probable reply names, for every (sigma, cost) on the
    map. Cost enters U linearly, so U is computed once per sigma and the cost
    term is added on a grid. Shape (sigma, cost).
    """
    sizes = []
    for sigma in MAP_SIGMAS:
        s = Scenario(sc.positions, sc.x0, float(sigma), sc.known, sc.prior)
        base = (1 - model.beta) * -model.kl(s) + model.beta * model.relevance(s)   # (reply,)
        u = base[None, :] - MAP_COSTS[:, None] * REPLY_SIZE[None, :]              # (cost, reply)
        best = np.array(TIE_ORDER)[np.argmax(u[:, TIE_ORDER], axis=1)]
        sizes.append(REPLY_SIZE[best].tolist())
    return sizes


def viz_state(params_json: str) -> str:
    p = json.loads(params_json)
    model = Model(beta=p["beta"], length_cost=p["cost"])
    sc = Scenario(positions=tuple(p["positions"]), x0=p["x0"], sigma=p["sigma"],
                  known=tuple(p["known"]))
    kl, rel, u = model.kl(sc), model.relevance(sc), model.utility(sc)
    out = {
        "kl": kl.tolist(),
        "relevance": rel.tolist(),
        "utility": u.tolist(),
        "probs": softmax(model.alpha * u).tolist(),
        "best": best_reply(u),
        "size": REPLY_SIZE.tolist(),
        "alpha": model.alpha,
        "gamma": model.gamma,
    }
    if p.get("with_map"):
        out["map"] = {"costs": MAP_COSTS.tolist(), "sigmas": MAP_SIGMAS.tolist(),
                      "sizes": size_map(model, sc)}
    return json.dumps(out)

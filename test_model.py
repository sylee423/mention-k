"""
Checks for model.py. Run with `python test_model.py`.

Each test compares a quantity computed from its definition (by summing over
worlds) with an independent calculation, or checks a case the model must get
right.
"""

import math
import sys

import numpy as np

sys.path.insert(0, "viz")
from bridge import best_reply, size_map, viz_state  # noqa: E402
from model import REPLIES, REPLY_SIZE, Model, Scenario, softmax  # noqa: E402

TOL = 1e-9


def test_distributions_normalize():
    m, sc = Model(), Scenario()
    assert np.allclose(m.literal_listener(sc).sum(axis=1), 1)
    assert math.isclose(m.respondent_belief(sc).sum(), 1)
    assert math.isclose(m.respondent(sc).sum(), 1)


def test_kl_matches_per_place_formula():
    """Both L0 and P_kappa factor over places, so the KL is a sum of per-place terms."""
    for known in [(True, True, True), (True, False, True), (False, False, False)]:
        m, sc = Model(), Scenario(known=known)
        for r in REPLIES:
            expected = 0.0
            for i in range(3):
                p = m.gamma if known[i] else sc.prior
                if (r >> i) & 1:      # named: listener is certain place i has a gym
                    expected += math.log(1 / p)
                else:                 # not named: listener stays at the prior
                    q = sc.prior
                    expected += q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))
            assert abs(m.kl(sc)[r] - expected) < TOL, (known, r)


def test_beta_zero_is_lee_hawkins_r0():
    """At beta = 0, R1(r) ∝ exp(alpha * (-KL - lambda |r|)), L&H eq. 5."""
    for known in [(True, True, True), (True, True, False)]:
        m, sc = Model(beta=0.0), Scenario(known=known)
        expected = softmax(m.alpha * (-m.kl(sc) - m.length_cost * REPLY_SIZE))
        assert np.allclose(m.respondent(sc), expected)


def test_beta_zero_names_exactly_the_known_places():
    """L&H's epistemic mention-some: with Crosstown unknown, name Campus and Corner."""
    m, sc = Model(beta=0.0), Scenario(known=(True, True, False))
    assert best_reply(m.utility(sc)) == 0b011


def test_value_matches_bernoulli_shortcut():
    """
    Under L0(.|r), place i has a gym with probability 1 if named, else the prior,
    so EU(a_i) = P(w_i = 1 | r) * (1 - |x - g_i|).
    """
    m, sc = Model(), Scenario()
    xs = np.linspace(0, 1, 11)
    for r in REPLIES:
        p_gym = np.where([(r >> i) & 1 for i in range(3)], 1.0, sc.prior)
        for k, x in enumerate(xs):
            eu = p_gym * (1 - np.abs(x - np.array(sc.positions)))
            pol = softmax(m.alpha * eu)
            assert abs(m.value(sc, xs)[k, r] - (pol * eu).sum()) < TOL


def test_regression_against_first_viz():
    """The numbers the first version of the viz showed at its default settings."""
    first_viz = [0.030, 0.141, 0.133, 0.195, 0.037, 0.142, 0.129, 0.192]
    assert np.allclose(Model().respondent(Scenario()), first_viz, atol=1e-3)


def test_map_agrees_with_model():
    """Spot-check the viz's map against the model at a few (sigma, cost) points."""
    from bridge import MAP_COSTS, MAP_SIGMAS
    sc = Scenario()
    sizes = size_map(Model(), sc)
    for b in [0, 30, 108]:
        for a in [0, 50, 200]:
            m = Model(length_cost=float(MAP_COSTS[a]))
            s = Scenario(sc.positions, sc.x0, float(MAP_SIGMAS[b]), sc.known)
            assert sizes[b][a] == REPLY_SIZE[best_reply(m.utility(s))], (b, a)


def test_viz_state_runs():
    import json
    out = json.loads(viz_state(json.dumps({
        "positions": [0.25, 0.47, 0.9], "x0": 0.35, "sigma": 0.12, "beta": 0.8,
        "cost": 0.1, "known": [True, True, True], "with_map": True})))
    assert math.isclose(sum(out["probs"]), 1)
    assert len(out["map"]["sizes"]) == 109


if __name__ == "__main__":
    tests = [(name, f) for name, f in globals().items() if name.startswith("test_")]
    failed = 0
    for name, f in tests:
        try:
            f()
            print(f"  ok    {name}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {name}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)

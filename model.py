"""Mention-k answers: the respondent model behind viz/index.html.

The model extends the respondent of Lee & Hawkins (2026, CogSci) with the
action-relevance term of Hawkins et al. (2025, Phil. Trans. B). At beta = 0 it
is the Lee & Hawkins respondent R0 (their eq. 5).

Scenario. Three places (Campus, Corner, Crosstown) at positions on a street
[0, 1]. A world w in {0,1}^3 says which places have a gym. A reply S is a set
of places (a bit mask), meaning "S have gyms".

  Literal listener (Lee & Hawkins eq. 4)
    L0(w | S) ∝ 1[S is true in w] P(w), with P uniform (P_C = 0.5).
    Gyms are independent, so after S: P(w_i = 1) = 1 if i in S, else 0.5.

  Respondent belief (Lee & Hawkins eq. 3)
    P_kappa(w) = prod_i p_i^w_i (1 - p_i)^(1 - w_i),
    p_i = gamma for a gym the respondent knows about, 0.5 otherwise.

  Decision problem (indexed by the questioner's position x)
    actions: go to place i
    payoff u(a_i, w, x) = w_i (1 - |x - g_i|)
    policy pi(a_i | S, x) ∝ exp(alpha EU(a_i | S, x)),
      EU(a_i | S, x) = P_L0(w_i = 1 | S) (1 - |x - g_i|)   (Lee & Hawkins eq. 6)
    value V(S; x) = sum_i pi(a_i | S, x) EU(a_i | S, x)    (Lee & Hawkins eq. 8, V)

  Respondent (Lee & Hawkins eq. 5 at beta = 0; Hawkins et al. eq. 2.5 otherwise)
    U(S) = (1 - beta) (-KL(L0(.|S) || P_kappa)) + beta E_x[V(S; x)] - cost |S|
    R1(S) ∝ exp(alpha U(S))
    x ~ Normal(x0, sigma), truncated to [0, 1] on a 61-point grid.

Defaults: alpha = 4.8 and gamma = 0.92 (fit in Lee & Hawkins, 2026), cost = 0.1
(their lambda). Every function here has a same-named counterpart in the
<script> of viz/index.html.
"""

import argparse
import math

NAMES = ["Campus", "Corner", "Crosstown"]
ALPHA = 4.8
GAMMA = 0.92
GRID = 60


def size(S):
    return bin(S).count("1")


def softmax(xs, a):
    top = max(xs)
    e = [math.exp(a * (x - top)) for x in xs]
    z = sum(e)
    return [v / z for v in e]


def kl_of(S, known, gamma=GAMMA):
    """KL(L0(.|S) || P_kappa). Both are products over gyms, so the KL is a sum."""
    t = 0.0
    for i in range(3):
        p = gamma if known[i] else 0.5
        if (S >> i) & 1:          # L0 puts w_i = 1 with probability 1
            t += math.log(1 / p)
        else:                     # L0 leaves w_i at the prior 0.5
            t += 0.5 * math.log(0.5 / p) + 0.5 * math.log(0.5 / (1 - p))
    return t


def value_at(x, S, pos, alpha=ALPHA):
    """V(S; x): expected payoff of the questioner's softmax policy after S."""
    eu = [(1 if (S >> i) & 1 else 0.5) * (1 - abs(x - g)) for i, g in enumerate(pos)]
    pol = softmax(eu, alpha)
    return sum(p * u for p, u in zip(pol, eu))


def relevance(S, pos, x0, sigma, alpha=ALPHA):
    """E_x[V(S; x)] with x ~ Normal(x0, sigma) on a grid over [0, 1]."""
    if sigma < 1e-3:
        return value_at(x0, S, pos, alpha)
    w = [math.exp(-0.5 * ((i / GRID - x0) / sigma) ** 2) for i in range(GRID + 1)]
    z = sum(w)
    return sum(w[i] / z * value_at(i / GRID, S, pos, alpha) for i in range(GRID + 1))


def utilities(pos, x0, sigma, beta, cost, known, alpha=ALPHA, gamma=GAMMA):
    return [
        (1 - beta) * -kl_of(S, known, gamma)
        + beta * relevance(S, pos, x0, sigma, alpha)
        - cost * size(S)
        for S in range(8)
    ]


def respondent(pos, x0, sigma, beta, cost, known, alpha=ALPHA, gamma=GAMMA):
    """R1(S) for S = 0..7."""
    return softmax(utilities(pos, x0, sigma, beta, cost, known, alpha, gamma), alpha)


def phrase(S):
    n = [NAMES[i] for i in range(3) if (S >> i) & 1]
    return "none" if not n else "all three" if len(n) == 3 else " or ".join(n)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pos", type=float, nargs=3, default=[0.25, 0.47, 0.9])
    ap.add_argument("--x0", type=float, default=0.35)
    ap.add_argument("--sigma", type=float, default=0.12)
    ap.add_argument("--beta", type=float, default=0.8)
    ap.add_argument("--cost", type=float, default=0.1)
    ap.add_argument("--unknown", nargs="*", default=[], choices=NAMES,
                    help="gyms the respondent does not know about")
    args = ap.parse_args()
    known = [n not in args.unknown for n in NAMES]
    pr = respondent(args.pos, args.x0, args.sigma, args.beta, args.cost, known)
    for S in sorted(range(8), key=lambda s: -pr[s]):
        print(f"{phrase(S):28s} {pr[S]:6.3f}")


if __name__ == "__main__":
    main()

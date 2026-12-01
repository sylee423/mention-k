"""
Mention-k answer model: how many places does a respondent name?

A questioner asks "Where's a good place to work out?". Three places (Campus,
Corner, Crosstown) sit along a street. The respondent chooses which of them to
name. This module computes the respondent's distribution over replies.

The respondent is the R0 of Lee & Hawkins (2026, CogSci), extended with the
action-relevance term of Hawkins et al. (2025, Phil. Trans. B):

    U(r) = (1 - beta) * -KL(L0(.|r) || P_kappa)          informativity  (L&H eq. 5)
           + beta * E_x[ V(r; x) ]                         action relevance (HTBGF eq. 2.5)
           - length_cost * |r|                             cost
    R1(r) ∝ exp(alpha * U(r))

At beta = 0 this is exactly the Lee & Hawkins respondent: mention-some can
only come from the respondent's partial knowledge. At beta > 0 a second route
opens up: a fully informed respondent can name fewer places because only some
are useful, given its uncertainty about where the questioner is (x).

DESIGN:
- Worlds and replies are bitmasks over the three places, enumerated exactly
  (2^3 = 8 of each), as in wh-questions-bitmask.py from the CogSci paper.
- Every quantity is computed directly from its definition by summing over
  worlds. Nothing relies on a closed-form shortcut; test_model.py checks the
  shortcuts against these definitions instead.
- The viz (viz/index.html) runs this file in the browser via Pyodide, so the
  numbers on the page come from this code and nothing else.
"""

from dataclasses import dataclass

import numpy as np

# === THE WORLD ===

N_PLACES = 3
NAMES = ("Campus", "Corner", "Crosstown")

# A world w is a bitmask: bit i is 1 if place i has a gym.
# A reply r is a bitmask: bit i is 1 if the reply names place i.
WORLDS = np.arange(2 ** N_PLACES)
REPLIES = np.arange(2 ** N_PLACES)


def to_bits(x: int) -> np.ndarray:
    """Bitmask -> array of 0/1 indicators, one per place."""
    return np.array([(x >> i) & 1 for i in range(N_PLACES)])


WORLD_BITS = np.array([to_bits(w) for w in WORLDS])   # (world, place)
REPLY_BITS = np.array([to_bits(r) for r in REPLIES])  # (reply, place)
REPLY_SIZE = REPLY_BITS.sum(axis=1)                   # (reply,) number of places named


def meaning(r: int, w: int) -> bool:
    """
    Literal meaning: reply r is true in world w iff every place it names has a gym.

    The empty reply ("I can't recommend one") names nothing and is true in every
    world, so it leaves the listener at the prior. (In Lee & Hawkins, 2026, the
    empty reply instead asserted that no vial had the property.)
    """
    return (r & w) == r


MEANING = np.array([[meaning(r, w) for w in WORLDS] for r in REPLIES], dtype=float)  # (reply, world)


@dataclass(frozen=True)
class Scenario:
    """
    One situation: where the places are, and what the respondent knows.

    positions: location of each place on the street [0, 1]
    x0:        where the respondent thinks the questioner most likely is
    sigma:     respondent's uncertainty about the questioner's position (sd)
    known:     for each place, does the respondent know it has a gym?
    prior:     everyone's prior probability that a place has a gym (L&H's P_C)
    """
    positions: tuple = (0.25, 0.47, 0.9)
    x0: float = 0.35
    sigma: float = 0.12
    known: tuple = (True, True, True)
    prior: float = 0.5


@dataclass
class Model:
    """
    Hyperparameters:
        alpha:       rationality of both the questioner's policy and the respondent
                     (one alpha, as fit in Lee & Hawkins, 2026)
        gamma:       respondent's confidence about a place it knows (L&H's gamma)
        length_cost: cost per place named (L&H's lambda)
        beta:        weight on action relevance vs. informativity (HTBGF's beta)
        n_grid:      points used to integrate over the questioner's position
    """
    alpha: float = 4.8
    gamma: float = 0.92
    length_cost: float = 0.1
    beta: float = 0.8
    n_grid: int = 61

    # === PUBLIC API ===

    def respondent(self, sc: Scenario) -> np.ndarray:
        """R1(r) for every reply r. Shape (reply,)."""
        return softmax(self.alpha * self.utility(sc))

    def utility(self, sc: Scenario) -> np.ndarray:
        """U(r) for every reply r. Shape (reply,)."""
        return ((1 - self.beta) * -self.kl(sc)
                + self.beta * self.relevance(sc)
                - self.length_cost * REPLY_SIZE)

    # === INFORMATIVITY (Lee & Hawkins eqs. 3-5) ===

    def world_prior(self, sc: Scenario) -> np.ndarray:
        """P(w): each place independently has a gym with probability sc.prior."""
        return np.prod(np.where(WORLD_BITS == 1, sc.prior, 1 - sc.prior), axis=1)

    def literal_listener(self, sc: Scenario) -> np.ndarray:
        """L0(w | r) ∝ [[r]](w) P(w)  (L&H eq. 4). Shape (reply, world)."""
        joint = MEANING * self.world_prior(sc)
        return joint / joint.sum(axis=1, keepdims=True)

    def respondent_belief(self, sc: Scenario) -> np.ndarray:
        """
        P_kappa(w)  (L&H eq. 3). Shape (world,).

        Independent per place: gamma for a place the respondent knows has a gym,
        the prior otherwise.
        """
        p = np.where(np.array(sc.known), self.gamma, sc.prior)          # (place,)
        return np.prod(np.where(WORLD_BITS == 1, p, 1 - p), axis=1)

    def kl(self, sc: Scenario) -> np.ndarray:
        """KL(L0(.|r) || P_kappa) for every reply r  (L&H eq. 5). Shape (reply,)."""
        L0 = self.literal_listener(sc)
        P = self.respondent_belief(sc)
        terms = np.where(L0 > 0, L0 * np.log(np.where(L0 > 0, L0, 1) / P), 0.0)
        return terms.sum(axis=1)

    # === ACTION RELEVANCE (Hawkins et al. 2025, eq. 2.2; L&H eqs. 6, 8) ===

    def payoff(self, sc: Scenario, xs: np.ndarray) -> np.ndarray:
        """
        u(a_i, w; x) = w_i * (1 - |x - g_i|): going to place i pays off only if it
        has a gym, less the distance travelled. Shape (position, action, world).
        """
        closeness = 1 - np.abs(xs[:, None] - np.array(sc.positions)[None, :])  # (position, action)
        return closeness[:, :, None] * WORLD_BITS.T[None, :, :]

    def value(self, sc: Scenario, xs: np.ndarray) -> np.ndarray:
        """
        V(r; x): expected payoff of the questioner's softmax policy after hearing r,
        under the listener's posterior L0(.|r)  (L&H eqs. 6 and 8). Shape (position, reply).
        """
        eu = np.einsum("rw,xaw->xra", self.literal_listener(sc), self.payoff(sc, xs))
        policy = softmax(self.alpha * eu, axis=-1)                       # over actions
        return (policy * eu).sum(axis=-1)

    def position_belief(self, sc: Scenario):
        """
        The respondent's belief about where the questioner is: Normal(x0, sigma),
        truncated to the street and discretized. Returns (positions, weights).
        """
        if sc.sigma < 1e-3:
            return np.array([sc.x0]), np.array([1.0])
        xs = np.linspace(0, 1, self.n_grid)
        w = np.exp(-0.5 * ((xs - sc.x0) / sc.sigma) ** 2)
        return xs, w / w.sum()

    def relevance(self, sc: Scenario) -> np.ndarray:
        """E_x[V(r; x)] under the respondent's belief about x. Shape (reply,)."""
        xs, w = self.position_belief(sc)
        return w @ self.value(sc, xs)


# === HELPERS ===

def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def phrase(r: int) -> str:
    names = [NAMES[i] for i in range(N_PLACES) if (r >> i) & 1]
    if not names:
        return "none"
    return "all three" if len(names) == N_PLACES else " or ".join(names)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Print the respondent's distribution over replies.")
    ap.add_argument("--positions", type=float, nargs=3, default=Scenario.positions)
    ap.add_argument("--x0", type=float, default=Scenario.x0)
    ap.add_argument("--sigma", type=float, default=Scenario.sigma)
    ap.add_argument("--beta", type=float, default=Model.beta)
    ap.add_argument("--length-cost", type=float, default=Model.length_cost)
    ap.add_argument("--unknown", nargs="*", default=[], choices=NAMES,
                    help="places the respondent does not know about")
    args = ap.parse_args()

    model = Model(beta=args.beta, length_cost=args.length_cost)
    sc = Scenario(positions=tuple(args.positions), x0=args.x0, sigma=args.sigma,
                  known=tuple(n not in args.unknown for n in NAMES))
    kl, rel, u, pr = model.kl(sc), model.relevance(sc), model.utility(sc), model.respondent(sc)
    print(f"{'reply':24s} {'KL':>6s} {'relev':>6s} {'U':>7s} {'R1':>6s}")
    for r in sorted(REPLIES, key=lambda r: -pr[r]):
        print(f"{phrase(r):24s} {kl[r]:6.3f} {rel[r]:6.3f} {u[r]:7.3f} {pr[r]:6.3f}")


if __name__ == "__main__":
    main()

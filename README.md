# mention-k

Preliminary model of mention-some and mention-all answers to wh-questions ("where's a good place to work out?"), extending the respondent of Lee & Hawkins (2026) with the action-relevance term of Hawkins et al. (2025).

## Running it

- **Viz:** open `viz/index.html` in a browser. Nothing to install. (Fonts load from Google Fonts; everything else is in the file.)
- **Model:** `python3 model.py` prints the respondent's distribution over replies. Options mirror the viz controls, e.g. `python3 model.py --beta 0 --unknown Crosstown`.

The Python file and the `<script>` in the viz implement the same functions under the same names (`kl_of`/`klOf`, `value_at`/`valueAt`, `relevance`/`terms`, `utilities`/`scores`), so either can be checked against the other.

## The model

Three places (Campus, Corner, Crosstown) at positions g_i on a street [0, 1]. A world w ∈ {0,1}³ says which places have a gym. A reply S is a set of places.

| | Definition | Source |
|---|---|---|
| Literal listener | L0(w \| S) ∝ 1[S true in w] P(w), P uniform. After S, P(w_i = 1) = 1 if i ∈ S, else 0.5 | L&H eq. 4 |
| Respondent belief | P_κ(w) = ∏ p_i^{w_i}(1 − p_i)^{1−w_i}, p_i = γ if the respondent knows gym i, else 0.5 | L&H eq. 3 |
| Payoff | u(a_i, w, x) = w_i (1 − \|x − g_i\|) for a questioner at x | new (graded singleton) |
| Questioner policy | π(a_i \| S, x) ∝ exp(α EU(a_i \| S, x)), EU under L0 | L&H eq. 6 |
| Value | V(S; x) = Σ_i π(a_i \| S, x) EU(a_i \| S, x) | L&H eq. 8; HTBGF eq. 2.2 |
| Respondent | U(S) = (1 − β)(−KL(L0(·\|S) ‖ P_κ)) + β E_x[V(S; x)] − λ\|S\|, R1(S) ∝ exp(α U(S)) | L&H eq. 5 at β = 0; HTBGF eq. 2.5 |
| Uncertainty about the decision problem | x ~ Normal(x0, σ), truncated to [0, 1] | new |

Defaults: α = 4.8 and γ = 0.92 (fit in Lee & Hawkins, 2026); λ = 0.1; β = 0.8.

**At β = 0 this is the Lee & Hawkins respondent.** Mention-some then comes only from the respondent's partial knowledge: it names the gyms it knows about. At β > 0 a second route appears. A fully informed respondent names only the gyms that matter given its uncertainty about where the questioner is (σ), traded against the cost λ.

## Not yet in the model

- The respondent's belief about the decision problem is a fixed prior over x. In Hawkins et al. (2025) it is updated by reasoning about why the questioner chose this question, π(D | q) ∝ Q(q | D) π(D). That step is where the wording of the question ("a good place" vs. "some places") would enter.
- There is no outside option (e.g., not going to a gym).

## References

- Hawkins, R. D., Tsvilodub, P., Bergey, C. A., Goodman, N. D., & Franke, M. (2025). Relevant answers to polar questions. *Phil. Trans. R. Soc. B*, 380(1932).
- Lee, S., & Hawkins, R. D. (2026). A utility-based account of the choice of constituent question polarity. *Proceedings of CogSci 48*.
- van Rooy, R. (2003). Questioning to resolve decision problems. *Linguistics and Philosophy*, 26(6), 727–763.

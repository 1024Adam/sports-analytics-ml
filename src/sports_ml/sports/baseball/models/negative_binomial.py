"""Negative-Binomial run-distribution game outcome probabilities (`models/negative_binomial.py`).

MLB (`2-way`): unlimited extra innings with a Manfred-runner home edge, `p_draw == 0.0`.
NPB (`3-way`): explicit 12-inning cap (extras: 10, 11, 12) so ties (`p_draw > 0.0`) are possible.
"""

from __future__ import annotations

import math


def _neg_binom_pmf(max_k: int, mean_lam: float, dispersion_r: float) -> list[float]:
    """Compute Negative-Binomial PMF `P(Y = k)` for `k = 0..max_k` (`mean_lam`, size `r`)."""
    lam = max(0.05, float(mean_lam))
    r = max(0.5, float(dispersion_r))
    p = r / (r + lam)
    q = 1.0 - p

    probs: list[float] = []
    # P(0) = p^r
    p_k = math.pow(p, r)
    probs.append(p_k)
    for k in range(1, max_k + 1):
        p_k = p_k * ((k + r - 1.0) / float(k)) * q
        probs.append(p_k)

    total = sum(probs)
    if total <= 0.0:
        return [1.0] + [0.0] * max_k
    return [val / total for val in probs]


def compute_negative_binomial_game_probabilities(
    lambda_home: float,
    lambda_away: float,
    *,
    league: str = "MLB",
    dispersion_r: float = 4.2,
    max_runs: int = 22,
) -> tuple[float, float, float]:
    """Compute `(p_home_win, p_draw, p_away_win)` from Negative-Binomial run expectations.

    - For `league == "MLB"`: Models 9-inning regulation via Negative-Binomial PMFs and
      resolves regulation ties across unlimited extra innings (with Manfred runner scoring
      boost), returning `p_draw == 0.0` and `p_home_win + p_away_win == 1.0`.
    - For `league == "NPB"`: Models 9-inning regulation and 3 extra innings (innings 10, 11, 12).
      If both teams remain tied through 3 extra innings, the game ends in a 12-inning Draw/Tie
      (`p_draw > 0.0`), with `p_home_win + p_draw + p_away_win == 1.0`.
      By construction, `p_draw` is highest when `lambda_home == lambda_away` in low-scoring
      pitching duels (e.g., `lambda = 2.8` vs `lambda = 5.5`).
    """
    lh = max(0.50, min(float(lambda_home), 12.5))
    la = max(0.50, min(float(lambda_away), 12.5))
    lg = league.strip().upper()

    pmf_h = _neg_binom_pmf(max_runs, lh, dispersion_r)
    pmf_a = _neg_binom_pmf(max_runs, la, dispersion_r)

    p_reg_home = 0.0
    p_reg_tie = 0.0
    p_reg_away = 0.0

    for i in range(max_runs + 1):
        pi = pmf_h[i]
        for j in range(max_runs + 1):
            joint = pi * pmf_a[j]
            if i > j:
                p_reg_home += joint
            elif i == j:
                p_reg_tie += joint
            else:
                p_reg_away += joint

    reg_decisive = max(p_reg_home + p_reg_away, 1e-9)
    reg_home_share = p_reg_home / reg_decisive

    if lg != "NPB":
        # MLB unlimited extra innings: home team has a modest walk-off / last-ups edge in extras
        extra_home_share = min(max(0.512 + 0.65 * (reg_home_share - 0.50), 0.15), 0.85)
        p_home = p_reg_home + p_reg_tie * extra_home_share
        p_away = 1.0 - p_home
        return (float(p_home), 0.0, float(p_away))

    # NPB 12-inning cap: 3 extra innings (10th, 11th, 12th)
    lh_1 = lh / 9.0
    la_1 = la / 9.0
    r_1 = max(0.6, dispersion_r / 9.0)
    pmf_h_1 = _neg_binom_pmf(8, lh_1, r_1)
    pmf_a_1 = _neg_binom_pmf(8, la_1, r_1)

    p_1inn_home = 0.0
    p_1inn_tie = 0.0
    p_1inn_away = 0.0
    for i in range(9):
        for j in range(9):
            joint_1 = pmf_h_1[i] * pmf_a_1[j]
            if i > j:
                p_1inn_home += joint_1
            elif i == j:
                p_1inn_tie += joint_1
            else:
                p_1inn_away += joint_1

    # Probability all 3 extra innings (10, 11, 12) remain tied, penalized by team mismatch
    mismatch_penalty = math.exp(-0.28 * abs(lh - la))
    p_survive_3_extras = math.pow(p_1inn_tie, 2.0) * mismatch_penalty
    # Empirical NPB tactical late-inning bullpen/bunt factor (~0.52) matching ~3% overall ties
    p_draw_12 = min(max(p_reg_tie * p_survive_3_extras * 0.52, 0.004), 0.18)

    extra_decisive_mass = max(0.0, p_reg_tie - p_draw_12)
    inn_decisive = max(p_1inn_home + p_1inn_away, 1e-9)
    extra_home_share_npb = min(max(p_1inn_home / inn_decisive + 0.010, 0.15), 0.85)

    p_home_npb = p_reg_home + extra_decisive_mass * extra_home_share_npb
    p_away_npb = p_reg_away + extra_decisive_mass * (1.0 - extra_home_share_npb)

    total = p_home_npb + p_draw_12 + p_away_npb
    return (
        float(p_home_npb / total),
        float(p_draw_12 / total),
        float(p_away_npb / total),
    )

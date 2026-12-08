# Game-theory analysis of YOUR OWN results (a first, honest step)
#
# We treat the evaluation as a two-player zero-sum game, separately for each attack size eps:
#   - Row player (defender): picks which trained agent to deploy (Standard, Noise-trained, ...)
#   - Column player (attacker): picks which attack to use (Random, FGSM, ...)
#   - Payoff = average reward of the agent (the defender wants it high, the attacker wants it low)
#
# What this script computes for each eps:
#   - the worst-case reward of each agent (its weakest point)
#   - the best pure "safe" choice (maximin)
#   - the game value and the optimal MIXED strategies for both players (linear programming)
#   - the "exploitability gap" of each agent: how far its worst case is below the game value
#
# HOW TO USE:
#   1. Replace the numbers in DATA with the values from YOUR printed console tables.
#      (The numbers below are PLACEHOLDERS read approximately from the plots.)
#   2. After you run rl_golpo_v0.py, add an "Adv-trained (v0)" entry to every eps.
#   3. After you implement PGD, add a third attack column.
#   Run in Colab or locally:  pip install numpy scipy ; python game_theory_analysis.py

import numpy as np
from scipy.optimize import linprog

ATTACKS = ["Random", "FGSM"]               # add "PGD" later
# DATA[eps][agent] = [reward under Random, reward under FGSM]   <-- EDIT THESE (placeholders)
DATA = {
    0.05: {"Standard": [500, 435], "Noise-trained": [439, 483]},
    0.10: {"Standard": [500, 430], "Noise-trained": [422, 134]},
    0.20: {"Standard": [165, 15],  "Noise-trained": [399, 30]},
    0.30: {"Standard": [73, 10],   "Noise-trained": [260, 18]},
}


def solve_zero_sum(M):
    """M[i][j] = payoff to the row player. Returns (value, row_mix, col_mix)."""
    m, n = M.shape
    # Row player: maximize v subject to  sum_i x_i M[i][j] >= v  for every column j
    c = np.zeros(m + 1); c[-1] = -1
    A_ub = np.hstack([-M.T, np.ones((n, 1))]); b_ub = np.zeros(n)
    A_eq = np.hstack([np.ones((1, m)), np.zeros((1, 1))])
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1],
                bounds=[(0, None)] * m + [(None, None)])
    x, v = r.x[:m], r.x[m]
    # Column player: minimize w subject to  sum_j M[i][j] y_j <= w  for every row i
    c2 = np.zeros(n + 1); c2[-1] = 1
    A_ub2 = np.hstack([M, -np.ones((m, 1))]); b_ub2 = np.zeros(m)
    A_eq2 = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
    r2 = linprog(c2, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq2, b_eq=[1],
                 bounds=[(0, None)] * n + [(None, None)])
    return v, x, r2.x[:n]


for eps, table in DATA.items():
    agents = list(table.keys())
    M = np.array([table[a] for a in agents], dtype=float)
    value, x, y = solve_zero_sum(M)
    worst = M.min(axis=1)
    print(f"\n=== attack size eps = {eps} ===")
    print("agent".ljust(16) + "".join(a.rjust(10) for a in ATTACKS) + "   worst-case")
    for a, row, w in zip(agents, M, worst):
        print(a.ljust(16) + "".join(f"{v:10.0f}" for v in row) + f"   {w:8.0f}")
    best = agents[int(worst.argmax())]
    print(f"Best pure (maximin) choice: {best}  (worst-case reward {worst.max():.0f})")
    print(f"Game value (optimal mixed play): {value:.1f}")
    print("Defender mix : " + ", ".join(f"{a} {p:.2f}" for a, p in zip(agents, x)))
    print("Attacker mix : " + ", ".join(f"{a} {p:.2f}" for a, p in zip(ATTACKS, y)))
    print("Exploitability gap (value - worst case): " +
          ", ".join(f"{a} {value - w:.0f}" for a, w in zip(agents, worst)))
print("\nNote: with only these few agents and attacks, this is a small matrix game, not a full")
print("equilibrium of the real attacker-vs-agent game. Treat it as a first, honest analysis.")

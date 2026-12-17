
import numpy as np
from scipy.optimize import linprog

ATTACKS = ["Random", "FGSM"]

DATA = {
    0.05: {
        "Standard": [500.0, 500.0],
        "Noise-trained": [443.9, 485.8],
        "Adv-trained (GOLPO v0)": [500.0, 500.0],
    },
    0.10: {
        "Standard": [500.0, 500.0],
        "Noise-trained": [457.7, 136.6],
        "Adv-trained (GOLPO v0)": [500.0, 142.9],
    },
    0.20: {
        "Standard": [258.2, 9.9],
        "Noise-trained": [460.3, 29.2],
        "Adv-trained (GOLPO v0)": [497.1, 20.8],
    },
    0.30: {
        "Standard": [84.4, 8.6],
        "Noise-trained": [394.3, 16.8],
        "Adv-trained (GOLPO v0)": [473.7, 12.2],
    },
}


def solve_zero_sum(M):
    """M[i][j] = payoff to the row player. Returns (value, row_mix, col_mix)."""
    m, n = M.shape

    # Row player: maximize v
    c = np.zeros(m + 1)
    c[-1] = -1

    A_ub = np.hstack([-M.T, np.ones((n, 1))])
    b_ub = np.zeros(n)

    A_eq = np.hstack([np.ones((1, m)), np.zeros((1, 1))])

    r = linprog(
        c, A_ub=A_ub, b_ub=b_ub,
        A_eq=A_eq, b_eq=[1],
        bounds=[(0, None)] * m + [(None, None)]
    )

    if not r.success:
        raise RuntimeError(r.message)

    x, v = r.x[:m], r.x[m]

    # Column player: minimize w
    c2 = np.zeros(n + 1)
    c2[-1] = 1

    A_ub2 = np.hstack([M, -np.ones((m, 1))])
    b_ub2 = np.zeros(m)

    A_eq2 = np.hstack([np.ones((1, n)), np.zeros((1, 1))])

    r2 = linprog(
        c2, A_ub=A_ub2, b_ub=b_ub2,
        A_eq=A_eq2, b_eq=[1],
        bounds=[(0, None)] * n + [(None, None)]
    )

    if not r2.success:
        raise RuntimeError(r2.message)

    return v, x, r2.x[:n]


for eps, table in DATA.items():

    # Do not calculate with incomplete data
    if any(
        value is None
        for rewards in table.values()
        for value in rewards
    ):
        print(f"\n=== eps = {eps}: Random results missing; skipped ===")
        continue

    agents = list(table.keys())
    M = np.array([table[a] for a in agents], dtype=float)

    value, x, y = solve_zero_sum(M)
    worst = M.min(axis=1)

    print(f"\n=== attack size eps = {eps} ===")
    print("agent".ljust(28) + "".join(a.rjust(10) for a in ATTACKS) + "   worst-case")

    for a, row, w in zip(agents, M, worst):
        print(
            a.ljust(28)
            + "".join(f"{v:10.1f}" for v in row)
            + f"   {w:8.1f}"
        )

    best = agents[int(worst.argmax())]

    print(f"Best pure (maximin) choice: {best} (worst-case reward {worst.max():.1f})")
    print(f"Game value (optimal mixed play): {value:.1f}")

    print("Defender mix : " + ", ".join(
        f"{a} {p:.2f}" for a, p in zip(agents, x)
    ))

    print("Attacker mix : " + ", ".join(
        f"{a} {p:.2f}" for a, p in zip(ATTACKS, y)
    ))

    print("Exploitability gap (value - worst case): " +
          ", ".join(
              f"{a} {value - w:.1f}" for a, w in zip(agents, worst)
          ))

print("\nNote: This is a small matrix game, not a full")
print("equilibrium of the real attacker-vs-agent game.")

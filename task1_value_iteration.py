from pathlib import Path
from itertools import product
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "results"
L, X0, H = 20, 40, 60
GRID = np.arange(L, H, dtype=float)
S0 = X0 - L
ALPHA, GAMMA = 0.03, 0.95
P_UP = np.arange(30, 50, 2) / 100
UP, DOWN = 0.5, -0.25
PORTFOLIOS = np.array([[1.] * 10, [2.] * 10, [4.] * 10])
NAMES = np.array(["A", "B", "C"])
COST = PORTFOLIOS.sum(axis=1)
FEASIBLE = np.array([COST <= x for x in GRID])
M, K = FEASIBLE.shape


def utility(y):
    return -np.expm1(-ALPHA * y)  # Same as 1 - exp(-alpha*y).


def project(y):
    # -1 means Low. M means High.
    if y < L:
        return -1
    if y >= H:
        return M
    return int(np.floor(y)) - L


def build_model():
    returns = np.array(list(product([DOWN, UP], repeat=10)))
    probability = np.prod(np.where(returns == UP, P_UP, 1 - P_UP), axis=1)
    profits = returns @ PORTFOLIOS.T
    reward = np.zeros((M, K))
    transition = np.zeros((M, K, M))
    for s, x in enumerate(GRID):
        for a in np.flatnonzero(FEASIBLE[s]):
            y = x + profits[:, a]
            reward[s, a] = probability @ utility(y)  # Use wealth before rounding.
            next_states = [project(wealth) for wealth in y]
            for next_s, chance in zip(next_states, probability):
                if 0 <= next_s < M:
                    transition[s, a, next_s] += chance
    return reward, transition


def action_values(value, reward, transition):
    q = reward + GAMMA * (transition @ value)
    q[~FEASIBLE] = -np.inf  # Exclude choices we cannot afford.
    return q


def value_iteration(model, eta=1e-10):
    reward, transition = model
    value = np.zeros(M)
    history = [0.0]
    while True:
        updated = action_values(value, reward, transition).max(axis=1)
        change = np.max(np.abs(updated - value))
        value = updated
        history.append(float(value[S0]))
        if change <= eta:
            break
    greedy = action_values(value, reward, transition).argmax(axis=1)
    return value, greedy, history


def save_json(filename, data):
    OUT.mkdir(exist_ok=True)
    (OUT / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def save_plot(filename):
    OUT.mkdir(exist_ok=True)
    plt.tight_layout(pad=0.5)
    plt.savefig(OUT / (filename + ".pdf"))
    plt.close()


if __name__ == "__main__":
    value, greedy, history = value_iteration(build_model())
    save_json("task1.json", {
        "eta": 1e-10,
        "sweeps": len(history) - 1,
        "value_x0": float(value[S0]),
        "portfolio_x0": str(NAMES[greedy[S0]]),
        "history": history,
    })
    plt.figure(figsize=(7.5, 1.9))
    plt.plot(history, color="#174778", linewidth=1.6)
    plt.xlabel("Sweep k")
    plt.ylabel(r"$v_k(40)$")
    plt.grid(alpha=0.25)
    save_plot("value_iteration")
    print("Sweeps:", len(history) - 1)
    print(f"v(40) = {value[S0]:.10f}, choice = {NAMES[greedy[S0]]}")

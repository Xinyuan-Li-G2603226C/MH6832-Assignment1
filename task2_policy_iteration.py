import numpy as np
from task1_value_iteration import (
    L, GRID, S0, M, K, NAMES, FEASIBLE, GAMMA, build_model, action_values,
    value_iteration, save_json, save_plot,
)
import matplotlib.pyplot as plt

TIE_TOL = 1e-12


def policy_matrix(greedy, epsilon=0.0):
    policy = np.zeros((M, K))
    for s in range(M):
        actions = np.flatnonzero(FEASIBLE[s])
        policy[s, actions] = epsilon / len(actions)
        policy[s, greedy[s]] += 1 - epsilon
    return policy


def evaluate(policy, reward, transition):
    r = np.zeros(M)
    p = np.zeros((M, M))
    for s in range(M):
        for a in np.flatnonzero(FEASIBLE[s]):
            r[s] += policy[s, a] * reward[s, a]
            p[s] += policy[s, a] * transition[s, a]
    return np.linalg.solve(np.eye(M) - GAMMA * p, r)


def policy_iteration(model):
    reward, transition = model
    greedy = np.zeros(M, dtype=int)  # Start with A at every state.
    policies, history = [], []
    while True:
        value = evaluate(policy_matrix(greedy), reward, transition)
        policies.append(greedy.copy())
        history.append(float(value[S0]))
        q = action_values(value, reward, transition)
        new_policy = greedy.copy()
        for s in range(M):
            best = np.argmax(q[s])
            # Change only when the new action is better.
            if q[s, best] > q[s, greedy[s]] + TIE_TOL:
                new_policy[s] = best
        if np.array_equal(new_policy, greedy):
            return value, greedy, policies, history
        greedy = new_policy


if __name__ == "__main__":
    model = build_model()
    reward, transition = model
    value, greedy, policies, history = policy_iteration(model)
    vi, vi_greedy, _ = value_iteration(model)
    difference = float(np.max(np.abs(value - vi)))
    q = action_values(value, reward, transition)
    residual = np.max(np.abs(value - q[np.arange(M), greedy]))
    rows = []
    for x in [20, 40, 43]:
        s = x - L
        rows.append([x, str(NAMES[policies[0][s]]),
                     str(NAMES[policies[1][s]]), str(NAMES[greedy[s]])])
    save_json("task2.json", {
        "value_x0": float(value[S0]),
        "policy_round_values": history,
        "improvements": len(policies) - 1,
        "max_evaluation_residual": float(residual),
        "tie_tolerance": TIE_TOL,
        "max_vi_difference": difference,
        "table1": rows,
        "differing_vi_choices": GRID[greedy != vi_greedy].tolist(),
    })
    plt.figure(figsize=(7.5, 1.8))
    plt.plot(history, "o-", color="#174778")
    plt.xticks(range(len(history)))
    plt.xlabel("Policy round j (initial policy: j=0)")
    plt.ylabel(r"$v_{\pi_j}(40)$")
    plt.grid(alpha=0.25)
    save_plot("policy_iteration")
    print(f"v(40) = {value[S0]:.10f}")
    print(f"Largest difference from Task 1: {difference:.3g}")
    print("Table 1: wealth, initial, first change, final")
    for row in rows:
        print(*row)

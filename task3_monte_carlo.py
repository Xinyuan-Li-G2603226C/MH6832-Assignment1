import numpy as np
from task1_value_iteration import (
    M, K, S0, GRID, FEASIBLE, PORTFOLIOS, P_UP, UP, DOWN, GAMMA, NAMES,
    utility, project, build_model, save_json, save_plot,
)
from task2_policy_iteration import policy_matrix, evaluate, policy_iteration
import matplotlib.pyplot as plt

CHECKPOINTS = [100, 1000, 5000, 20000, 50000]
TEST_EPISODES = 10000
OPTIONS = [np.flatnonzero(row) for row in FEASIBLE]
PAIRS = np.argwhere(FEASIBLE)


def episode(greedy, epsilon, rng, exploring_starts=False):
    if exploring_starts:
        s, first_action = PAIRS[rng.integers(len(PAIRS))]
    else:
        s = S0
        first_action = None
    trajectory = []
    while 0 <= s < M:  # Run until exit.
        if first_action is not None:
            a = int(first_action)
            first_action = None
        elif epsilon > 0 and rng.random() < epsilon:
            a = int(rng.choice(OPTIONS[s]))
        else:
            a = int(greedy[s])
        z = np.where(rng.random(10) < P_UP, UP, DOWN)
        y = GRID[s] + PORTFOLIOS[a] @ z
        trajectory.append((s, a, float(utility(y))))
        s = project(y)
    return trajectory, s


def train(epsilon, seed, model, benchmark):
    rng = np.random.default_rng(seed)
    q = np.zeros((M, K))
    counts = np.zeros((M, K), dtype=int)
    greedy = np.zeros(M, dtype=int)  # Start with A.
    records, lengths = [], []
    for n in range(1, CHECKPOINTS[-1] + 1):
        trajectory, _ = episode(greedy, epsilon, rng, exploring_starts=(epsilon == 0))
        lengths.append(len(trajectory))
        returns = np.empty(len(trajectory))
        total = 0.0
        for t in range(len(trajectory)-1, -1, -1):
            total = trajectory[t][2] + GAMMA * total
            returns[t] = total
        seen = set()
        visited = set()
        # Update each pair only on its first visit.
        for t, (s, a, _) in enumerate(trajectory):
            visited.add(s)
            if (s, a) not in seen:
                seen.add((s, a))
                counts[s, a] += 1
                q[s, a] += (returns[t] - q[s, a]) / counts[s, a]
        # Change the policy after the episode.
        for s in visited:
            greedy[s] = OPTIONS[s][np.argmax(q[s, OPTIONS[s]])]  # Ties follow A, B, C.
        if n in CHECKPOINTS:
            value = evaluate(policy_matrix(greedy, epsilon), model[0], model[1])
            records.append(dict(episodes=n, value_x0=float(value[S0]),
                gap=float(benchmark - value[S0]), greedy_x0=str(NAMES[greedy[S0]])))
    return greedy, dict(epsilon=epsilon, seed=seed, checkpoints=records,
        policy=NAMES[greedy].tolist(), mean_training_length=float(np.mean(lengths)),
        max_training_length=max(lengths))


def exit_test(greedy, epsilon, seed, n=TEST_EPISODES):
    rng = np.random.default_rng(seed)  # New seed for the test.
    low, high, weeks = 0, 0, 0
    for _ in range(n):
        trajectory, terminal = episode(greedy, epsilon, rng)
        low += int(terminal == -1)
        high += int(terminal == M)
        weeks += len(trajectory)
    return dict(episodes=n, seed=seed, low_fraction=low/n, high_fraction=high/n,
                mean_weeks=weeks/n)


def pilot():
    rng = np.random.default_rng(202600)
    rows = []
    for action in range(K):
        greedy = np.where(FEASIBLE[:, action], action, 0)
        lengths = [len(episode(greedy, 0.0, rng)[0]) for _ in range(1000)]
        rows.append(dict(action=str(NAMES[action]), mean=float(np.mean(lengths)),
                         maximum=max(lengths)))
    return rows


if __name__ == "__main__":
    model = build_model()
    optimal, _, _, _ = policy_iteration(model)
    data = dict(benchmark=float(optimal[S0]), pilot_seed=202600, pilot=pilot(), runs={})
    labels = ["Exploring starts (greedy)", "On-policy epsilon=0.10", "On-policy epsilon=0.30"]
    plt.figure(figsize=(7.5, 2.3))
    for label, epsilon, seed, color in zip(labels, [0.0, 0.10, 0.30],
            [202601, 202602, 202603], ["#174778", "#d97706", "#169b88"]):
        greedy, record = train(epsilon, seed, model, float(optimal[S0]))
        if epsilon in [0.0, 0.10]:
            record["test"] = exit_test(greedy, epsilon, 202701 if epsilon == 0 else 202702)
        data["runs"][label] = record
        points = record["checkpoints"]
        plt.plot([p["episodes"] for p in points], [p["gap"] for p in points],
                 "o-", label=label, color=color, markersize=3)
        print(label, flush=True)
        print("Final gap:", points[-1]["gap"], flush=True)
        if "test" in record:
            print("Table 2:", record["test"], flush=True)
    plt.xscale("log")
    plt.xlabel("Training episodes n (log scale)")
    plt.ylabel(r"$v^*(40)-v_{\pi_n}(40)$")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=7, loc="best")
    save_plot("exploration_sensitivity")
    save_json("task3.json", data)

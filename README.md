# Assignment 1

Li Xinyuan | G2603226C

## Setup

I used Python 3.13, NumPy 2.5.3 and Matplotlib 3.11.2.
Keep the three Python files in the same folder.

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.3 matplotlib==3.11.2
```

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy==2.5.3 matplotlib==3.11.2
```

## Run

Run these commands from this folder:

```bash
python task1_value_iteration.py
python task2_policy_iteration.py
python task3_monte_carlo.py
```

Each task can run on its own. Task 3 takes several minutes.
Results are saved in `results/`.

| Task | Figure | Numbers and tables |
| --- | --- | --- |
| 1 | `value_iteration.pdf` | `task1.json` |
| 2 | `policy_iteration.pdf` | `task2.json` |
| 3 | `exploration_sensitivity.pdf` | `task3.json` |

## Market

There are 10 stocks. Their starting prices are 100.
Each weekly return is 0.50 or -0.25.
For stock i, the up probability is 0.28+0.02i, where i=1,...,10.
These probabilities are all different. Returns are independent across stocks and weeks.

L=20, x0=40, H=60, alpha=0.03 and gamma=0.95.
The grid is {20,...,59}. Low and High are the two end states.
A, B and C invest 1, 2 and 4 dollars per stock. Their costs are 10, 20 and 40.
A choice must cost no more than current wealth. Cash earns no interest.

After trading, y=x+a dot Z. The reward is 1-exp(-alpha*y).
This includes the last trade. If y<20, exit Low. If y>=60, exit High.
Otherwise, next wealth is floor(y). The fraction is lost.
Reward scores do not add to wealth. Future rewards are zero after exit.

A and B have mean profits 0.425 and 0.850.
Their variances are 1.319625 and 5.278500. Both are feasible at 40.
B has higher expected profit and risk.
Four all-up weeks under A take wealth from 40 to 60. This has positive probability.

## Task 1

Start with v=0. Update all states using the previous sweep's values.
Stop when the largest change is at most 1e-10.
The result is 394 sweeps, v(40)=14.3592745893 and choice B.
Figure 1 includes sweep 0. Its data are in `task1.json`.

## Task 2

Start with A everywhere. Solve (I-gamma P)v=r to evaluate each policy.
Keep the current action in a tie within 1e-12. Other ties follow A, B, C.
Stop when the policy stays the same.

The final value is 14.3592745909. The largest difference from Task 1 is about 1.63e-9.
This is below eta/(1-gamma)=2e-9. Both methods give the same actions.
Table 1 uses wealth 20, 40 and 43. Round 0 is the initial policy.
Figure 2 and Table 1 data are in `task2.json`.

## Task 3

Each run starts separately with Q=0 and greedy action A everywhere.
Ties follow A, B, C. Each episode runs to exit.
Calculate discounted returns after the episode.
For each state-action pair, update Q using only its first visit.
Use the sample mean of those returns. Then improve the policy at visited states.
Leave other states unchanged.

| Run | Seed | Start |
| --- | --- | --- |
| Exploring starts (ES) | 202601 | Uniform over all 100 feasible state-action pairs |
| epsilon=0.10 | 202602 | Wealth 40 |
| epsilon=0.30 | 202603 | Wealth 40 |

ES takes the sampled first action, then follows the greedy policy.
The other runs use epsilon-greedy from the first action.
The greedy action has probability 1-epsilon+epsilon/number_of_feasible_actions.
Each other feasible action has probability epsilon/number_of_feasible_actions.

Each run has 50,000 episodes. Check results at 100, 1,000, 5,000, 20,000 and 50,000.
Training samples stock returns. Checkpoint evaluation uses the known probabilities.
Evaluate ES greedily. Keep the stated epsilon for the other two policies.
Task 3 calculates its own PI value. Earlier output files are not needed.
Final gaps are 0.08594, 0.56018 and 1.38102, in the order above.

For Table 2, test each final policy on 10,000 new episodes from 40.
Use seed 202701 for ES and 202702 for epsilon=0.10.
These seeds are separate from training.

| Policy | Low fraction | High fraction | Mean weeks |
| --- | --- | --- | --- |
| ES | 0.0153 | 0.9847 | 160.4463 |
| epsilon=0.10 | 0.0157 | 0.9843 | 113.7310 |

The pilot uses seed 202600. It runs 1,000 episodes for each constant portfolio.
Use A when the chosen portfolio is too expensive.
Figure 3 data, Table 2 and episode lengths are in `task3.json`.

## Report

Submit the two-page PDF separately on NTULearn.
The three commands above create the figures used in the report.
The `results` folder is created when the code runs.
Keep the fixed seeds to reproduce the numbers above.

## Remark

None (no other student's code or work used).

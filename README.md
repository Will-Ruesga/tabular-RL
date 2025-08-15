# Tabular RL in a Stochastic Windy Gridworld

This repository contains a compact, **tabular, value‑based Reinforcement Learning** project implemented for a master's assignment. It studies Dynamic Programming (Q‑value iteration) and several **model‑free** methods — **Q‑learning**, **SARSA**, **n‑step Q‑learning**, and **Monte Carlo** — on the same task: a **stochastic variant of the Windy Gridworld** popularized by Sutton & Barto.


## Environment

We use a 10×7 **Stochastic Windy Gridworld**:
- Start at **(0, 3)**; goal at **(7, 3)**.
- Reward **−1** per step; reaching the goal yields **+40** and terminates the episode.
- A vertical wind pushes the agent upward: columns `[3,4,5,8]` push **+1**; columns `[6,7]` push **+2**.
- The wind **blows with probability 0.8**, making transitions stochastic.

The environment is implemented in `Environment.py` (`StochasticWindyGridworld`) with both step-based simulation and a tabular model (`p_sas`, `r_sas`) to enable planning (DP). Rendering uses Matplotlib; Q‑values and greedy arrows can be overlaid when desired.


## Implemented algorithms

- **Dynamic Programming – Q‑value iteration** (`DynamicProgramming.py`)
  - Sweeps all state–action pairs and updates:


    \[Q(s,a) \leftarrow \sum_{s'} p(s'\mid s,a)\big[r(s,a,s') + \gamma \max_{a'} Q(s',a')\big]\]
  - Produces a greedy policy after convergence.

- **Model‑free RL**
  - **Q‑learning** (`Q_learning.py`): off‑policy, 1‑step bootstrap with \(\max_{a'} Q(s',a')\).
  - **SARSA** (`SARSA.py`): on‑policy, 1‑step bootstrap with the **actually taken** next action.
  - **n‑step Q‑learning** (`Nstep.py`): backs up multiple rewards before bootstrapping.
  - **Monte Carlo** (`MonteCarlo.py`): no bootstrapping; returns accumulated to the end of episode.
  - Action selection: **ε‑greedy** and **softmax (Boltzmann)** — both available across agents.
  - Utilities for plotting learning curves and smoothing are in `Helper.py`.

- **Experiment harness** (`Experiment.py`)
  - Runs systematic comparisons: exploration (ε vs. τ), **on‑ vs off‑policy** backups, and **backup depth** (n‑step vs. Monte Carlo).
  - Includes averaging across repetitions and smoothed learning curves; saves figures.


## Installation

**Python:** 3.8+ is recommended.

```bash
# (optional) create and activate a virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# install dependencies
pip install -r requirements.txt
```

## Quick start

Run any script directly; each provides a small `test()` or `experiment()` entry point.

```bash
# Dynamic Programming (planning with a tabular model)
python DynamicProgramming.py

# Single-run Q-learning / SARSA / MC / n-step
python Q_learning.py
python SARSA.py
python MonteCarlo.py
python Nstep.py

# Reproduce the paper-style experiments and save plots
python Experiment.py
```

Generated figures (e.g., `depth_1.png`) are saved in the repo root.


## Reproducing the experiments

`Experiment.py` contains ready-to-run blocks (some commented for speed). You can toggle sections to compare:

- **Exploration:** ε‑greedy (ε ∈ {0.02, 0.1, 0.3}) vs. softmax (τ ∈ {0.01, 0.1, 1.0}).
- **On‑ vs off‑policy:** SARSA vs Q‑learning across learning rates α ∈ {0.02, 0.1, 0.4}.
- **Backup depth:** n‑step Q‑learning with n ∈ {1, 3, 10, 30} vs **Monte Carlo**.

The DP optimum used as a reference line in plots is the average reward per timestep obtained from Q‑value iteration.


## Notable findings

- **Dynamic Programming** (with a known model) converges to a strong policy and sets an upper bound used for comparison in later experiments.
- **Exploration:** All tested ε/τ values are viable; **very large ε** degrades performance due to excessive random actions.
- **On vs Off‑policy:** Both learn well in this gridworld; **Q‑learning** benefits more from higher α, while **SARSA** prefers a moderate α.
- **Backup depth:** In this stochastic domain, **larger n** (and **Monte Carlo**) tended to learn slower and achieved lower final reward; **smaller n** performed better.


## References

- Sutton, R. S., & Barto, A. G. *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press, 2018.
- See `RL_A1_GCR.pdf` for the full write-up and experiment details.

---

*© 2023 — Educational project for tabular RL experiments.*
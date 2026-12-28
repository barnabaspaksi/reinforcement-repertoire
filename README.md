# rlsuite

Reinforcement learning algorithms mapped section by section to Sutton & Barto, *Reinforcement Learning: An
Introduction* (2nd ed.), extended with approximate dynamic programming in the sense of Bertsekas, exploration methods
with guarantees, and deep RL. There are 116 algorithms and 37 tasks, all on the Gymnasium API.

Each script holds one approach. Its docstring states the update rule, convergence, cost, pitfalls, when to use it, and
how it relates to Bertsekas and other authors, so that you can judge its relevance before reading the code.

**[Chapter map: every algorithm with its section, file and preset task](docs/BOOK_MAP.md)**

## Install

```bash
pip install -e ".[deep,dev]"     # without "deep", everything except the 11 PyTorch algorithms works
```

## Use

```python
from rlsuite import run, build, demo

result = run("sarsa", "windy_gridworld", episodes=300, alpha=0.5, eval_episodes=10)
result.agent.Q                      # learned table
result.history.returns              # one return per episode
result.evaluation.mean_return()     # greedy policy

run("true_online_sarsa", "mountain_car", episodes=100, alpha=0.5 / 8, epsilon=0.0, lam=0.9)
run("policy_iteration", "jacks_car_rental").agent.solution.V
run("ppo", "CartPole-v1", steps=40_000)      # any Gymnasium id or environment instance works
demo("tdc")                                  # preset experiment of an algorithm
```

```bash
python -m rlsuite list --chapter 12          # also --kind control, --tag off-policy
python -m rlsuite info gtd_lambda            # the theory docstring
python -m rlsuite run sarsa windy_gridworld --episodes 300 --set alpha=0.5
```

`build(algorithm, task, ...)` returns `(agent, env)` for your own loop. Every agent follows the pseudocode's time index:

```python
action = agent.start(obs)
action = agent.step(reward, obs)
agent.end(reward, obs, terminated)   # terminated=False means a time limit: the agent bootstraps
agent.act(obs)                       # learned policy, no learning
```

## Layout

| Package | Contents | May import |
|---|---|---|
| `core/` | contracts: agent, registry, runner, finite MDPs, agent state | nothing else |
| `approach_utils/` | features, schedules, policies, base classes, replay, networks | `core` |
| `algorithms/` | one script per approach, grouped by chapter, plus `adp/`, `ext_exploration/`, `deep/` | `core`, `approach_utils` |
| `tasks/` | environments and what is known about them, `task_utils.py` | `core`, `approach_utils` |
| `experiment.py`, `presets.py`, `cli.py` | the only modules that know both algorithms and tasks | all |

A test enforces the import rules, so approach code and use-case code cannot mix.

How to add tasks, algorithms, partial observability or automata is described in **[docs/EXTENDING.md](docs/EXTENDING.md)**.

## Tests

```bash
pytest -m "not slow"     # about 3 minutes
pytest                   # all 400, about 8 minutes: adds longer learning runs, among them the deep algorithms
```

The tests compare with exact solutions, with numbers printed in the book (Examples 3.5, 3.8, 4.1, 4.2, 4.3, 5.4, 5.5, 6.5,
11.2, 13.1), and use identities between algorithms, for example that true online TD(λ) equals the online λ-return
algorithm step for step.

## Limits

- Presets show that a method works on a suitable task. They are not tuned and not a benchmark.
- Finite models are dense arrays, which suits up to a few thousand states.
- Deep agents use one environment and the CPU.
- `prioritized_dqn` and `qr_dqn` are tested against exact values on a gridworld. On CartPole their results varied between
  runs, and no test covers that.
- Section numbers were checked against the book's table of contents. Equation numbers and the literature notes in the
  docstrings were written without such a check, so verify them before you cite them.

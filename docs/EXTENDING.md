# Extending the suite

## Add a domain task

Write a Gymnasium environment in `rlsuite/tasks/` and register a factory. Everything except the name is optional; what
you supply decides which algorithms fit.

```python
# rlsuite/tasks/glucose.py
import gymnasium as gym
import numpy as np

from ..approach_utils.features import Fourier
from .spec import register_task
from .task_utils import Binning

LOW, HIGH = np.array([40.0, 0.0]), np.array([400.0, 10.0])


class Glucose(gym.Env):
    ...                                   # reset(seed, options) and step(action), as usual


@register_task("glucose", gamma=0.99, max_steps=288,
               features=lambda env: Fourier(LOW, HIGH, order=3),        # linear methods
               tabular=lambda env: Binning(env, LOW, HIGH, 20))         # tabular methods
def glucose(patient=0):
    """One line that appears in `python -m rlsuite tasks`."""
    return Glucose(patient)
```

Import the module in `rlsuite/tasks/__init__.py`. Tasks kept in another repository only need to call `register_task` before
`run`. For finite problems, `mdp_from_rule` in `task_utils.py` builds a `TabularMDP` from a transition rule, and `MDPEnv` turns it
into an environment, so that planners and learners can both use it.

### Simulators in biology, medicine and electronics

| Property | How to express it here |
|---|---|
| Continuous time | Let `step` integrate over a decision interval `dt`. With discount rate β use `gamma = exp(-β dt)`, so that results do not depend on `dt`. For decisions of varying length see `smdp_q_learning`. |
| Hidden state (most patients and cells) | Return only what is measurable and add memory with `AgentStateWrapper`, see below. |
| Slow simulator | Prefer methods that reuse data: `dyna_q`, `lstd`, `lspi`, `fitted_q_iteration`, `sac`. `run(..., callback=...)` sees every episode for early stopping. |
| Logged data, no experiments | Build a list of `core.Transition` and call `run("fitted_q_iteration", task, data=transitions)`. The other batch methods take the same argument. Off-policy evaluators (§5.5 to §5.9, §11, §12) currently learn from a live environment with a given `behavior` policy, not from logs. |
| Safety limits | Report the violation in `info`, e.g. `info["cost"]`, and make unsafe states terminal or penalised. No constrained algorithm is included yet; `linear_programming` is the natural start for finite problems. |
| Known model, need for guarantees | Exact solvers of Ch. 4, `lookahead_rollout`, `mcts`, `approximate_linear_programming`. |

Time limits must be reported as `truncated`, not `terminated`. Otherwise the agent learns that nothing happens afterwards.

## Add an algorithm

One script, one approach. Choose a base class from `approach_utils/online.py` and write `_update`; all else is inherited.

```python
"""Speedy Q-learning.                       <- first line: shown in lists

Book:         Extends S&B §6.5. ...
Rule:         ...
Convergence:  ...
Cost:         ...
Pitfalls:     ...
Use when:     ...
Beyond S&B:   ...
"""

from ...approach_utils.online import TabularControl
from ...core.registry import register


@register("speedy_q", book="ext 6.5", kind="control", needs=("discrete",), tags=("td", "off-policy"))
class SpeedyQ(TabularControl):
    def _update(self, s, a, r, s2, a2, done):
        ...
```

Modules below `rlsuite/algorithms/` are found automatically. Then add an entry to `presets.py` and run
`python -m rlsuite map > docs/BOOK_MAP.md`; the tests check both, as well as the docstring sections.

| Base class | For |
|---|---|
| `TabularControl`, `TabularPrediction` | tables Q and V |
| `LinearControl`, `LinearPrediction` | linear function approximation; with `OneHot` features they are the tabular case |
| `NStepMixin`, `EpisodicMixin` | delayed updates by n steps or a whole episode |
| `PolicyGradientAgent` | softmax or Gaussian policies |
| `Planner`, `BatchAgent` | known model (`_solve`), fixed data (`fit`) |
| `OnPolicyActorCritic`, `DQN`, `DDPG` | deep variants through hooks |

## Partial observability (POMDPs)

Algorithms never see raw observations, only an *agent state* S' = u(S, A, O') (S&B §17.3). `core/agent_state.py` defines u as the
protocol `StateUpdate` with `reset`, `update` and `reward`. `HistoryWindow` is the first implementation:

```python
from rlsuite.core import AgentStateWrapper, HistoryWindow

env = AgentStateWrapper(env, HistoryWindow(env, k=4))
run("sac", env, steps=50_000)
```

A belief state needs one new class whose `update` is the Bayes filter; every method for continuous states then applies. A finite
POMDP is a `TabularMDP` plus an observation kernel. Agents that carry memory of their own clear it in `Agent.reset`.

## Reward machines and other automata

A reward machine is also a `StateUpdate`: `update` advances the automaton on labels of the observation and returns the pair
(observation, automaton state), and `reward` returns the machine's output. For finite problems the product with the automaton is
again a `TabularMDP`, so the exact solvers work. `intra_option_q_learning` is the pattern for counterfactual updates of all
automaton states from one step.

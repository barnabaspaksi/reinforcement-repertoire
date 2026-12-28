"""Deep algorithms: exact checks on small problems, and slow learning runs."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rlsuite import build, demo, run  # noqa: E402
from rlsuite.approach_utils.replay import PrioritizedReplay  # noqa: E402
from rlsuite.core import train  # noqa: E402


@pytest.mark.parametrize("name", ["dqn", "double_dqn", "dueling_dqn", "prioritized_dqn", "qr_dqn"])
def test_value_networks_recover_exact_q(name):
    best = run("value_iteration", "gridworld_4x4", gamma=0.9).agent.solution.Q
    agent = run(name, "gridworld_4x4", steps=6000, gamma=0.9, epsilon=0.5, target_every=100, hidden=(64,)).agent
    np.testing.assert_allclose([agent.q(s) for s in range(1, 15)], best[1:15], atol=0.05)


def test_sum_tree_frequencies(rng):
    buffer = PrioritizedReplay(10, 1, alpha=1.0, beta=1.0, eps=0.0)
    for i in range(7):
        buffer.add([i], 0, 0.0, [i], False)
    priority = np.array([1.0, 2, 3, 4, 5, 6, 7])
    buffer.update(np.arange(7), priority)
    batch = [buffer.sample(70, rng) for _ in range(300)]
    counts = np.bincount(np.concatenate([b.index for b in batch]), minlength=7)
    np.testing.assert_allclose(counts / counts.sum(), priority / priority.sum(), atol=0.01)
    weights = batch[0].weight * priority[batch[0].index]
    np.testing.assert_allclose(weights, weights[0], rtol=1e-5)  # weights are proportional to 1/p


def test_gae_matches_direct_sum():
    """Two episodes, one terminated and one truncated, against the definition of the lambda-return."""
    agent, _ = build("ppo", "cartpole", seed=0, n_steps=5, gamma=0.9, lam=0.8, normalize_advantage=False)
    captured = []
    agent._learn = captured.append
    obs = np.random.default_rng(0).normal(size=(7, 4)).astype(np.float32)
    agent.start(obs[0])
    agent.step(1.0, obs[1])
    agent.end(2.0, obs[2], True)
    agent.start(obs[3])
    agent.step(3.0, obs[4])
    agent.step(4.0, obs[5])
    agent.end(5.0, obs[6], False)
    with torch.no_grad():
        v = agent.critic(torch.as_tensor(obs))[:, 0].numpy().astype(float)
    d = [1 + 0.9 * v[1] - v[0], 2 - v[1], 3 + 0.9 * v[4] - v[3], 4 + 0.9 * v[5] - v[4], 5 + 0.9 * v[6] - v[5]]
    c = 0.9 * 0.8
    expected = [d[0] + c * d[1], d[1], d[2] + c * d[3] + c * c * d[4], d[3] + c * d[4], d[4]]
    np.testing.assert_allclose(captured[0].advantage.numpy(), expected, rtol=1e-5)


def test_sac_log_density_is_consistent():
    """The density of tanh(u) must integrate to one."""
    agent, _ = build("sac", "pendulum", seed=0)
    s = torch.zeros(200_000, 3)
    with torch.no_grad():
        a, log_p = agent._sample(s)
    inside = (a[:, 0].abs() < 0.5).float()
    assert float((inside * torch.exp(-log_p)).mean()) == pytest.approx(1.0, abs=0.02)  # length of (-0.5, 0.5)


def test_trpo_respects_the_trust_region():
    from torch.distributions import kl_divergence

    agent, env = build("trpo", "cartpole", seed=0, n_steps=256, critic_epochs=1)
    learn, kls = agent._learn, []

    def spy(batch):
        with torch.no_grad():
            before = agent.actor(batch.s)
        learn(batch)
        with torch.no_grad():
            kls.append(float(kl_divergence(before, agent.actor(batch.s)).mean()))

    agent._learn = spy
    train(env, agent, steps=1500, seed=0)
    assert len(kls) >= 5 and max(kls) <= 0.0101 and max(kls) > 1e-4


@pytest.mark.slow
@pytest.mark.parametrize("name, floor", [("ppo", 400), ("trpo", 400), ("a2c", 200), ("dqn", 200),
                                         ("ddpg", -300), ("td3", -300), ("sac", -300)])
def test_presets_learn(name, floor):
    assert demo(name).evaluation.mean_return() > floor

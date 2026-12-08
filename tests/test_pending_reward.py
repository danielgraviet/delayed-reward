"""The pending-reward observation: the delayed goal reward's countdown, visible to the agent."""

from __future__ import annotations

import numpy as np
from hypothesis import given, strategies as st

from delayed_reward.config import EnvKind, EnvSpec
from delayed_reward.environments.factory import create_empty_dqn_env
from delayed_reward.environments.reward_delay import DelayedReward

FORWARD, RIGHT = 2, 1
PATH_TO_GOAL_5X5 = (FORWARD, FORWARD, RIGHT, FORWARD, FORWARD)
SPIN = 0


def _env(delay: int, *, observe: bool, seed: int = 0):
    return create_empty_dqn_env(
        env_id="MiniGrid-Empty-5x5-v0", seed=seed, delay=delay, max_steps=60, observe_pending_reward=observe
    )


def test_countdown_runs_from_goal_contact_to_payout() -> None:
    env = _env(3, observe=True)
    env.reset()
    features = []
    for action in (*PATH_TO_GOAL_5X5, SPIN, SPIN, SPIN):
        obs, reward, terminated, _truncated, _info = env.step(action)
        features.append((*(round(float(value), 4) for value in obs[-2:]), float(reward), terminated))

    assert features == [
        (0.0, 0.0, 0.0, False),
        (0.0, 0.0, 0.0, False),
        (0.0, 0.0, 0.0, False),
        (0.0, 0.0, 0.0, False),
        (1.0, 1.0, 0.0, False),
        (1.0, 0.6667, 0.0, False),
        (1.0, 0.3333, 0.0, False),
        (0.0, 0.0, 1.0, True),
    ]


def test_reset_clears_the_countdown() -> None:
    env = _env(5, observe=True)
    env.reset()
    for action in PATH_TO_GOAL_5X5:
        env.step(action)
    obs, _ = env.reset()

    assert obs[-2:].tolist() == [0.0, 0.0]


def test_hidden_countdown_keeps_shape_and_zeroes_slots_during_delay() -> None:
    hidden = _env(3, observe=False)
    observed = _env(3, observe=True)
    try:
        assert hidden.observation_space.shape == observed.observation_space.shape
        obs, _ = hidden.reset()
        assert obs[-2:].tolist() == [0.0, 0.0]
        for action in (*PATH_TO_GOAL_5X5, SPIN, SPIN, SPIN):
            obs, _reward, _terminated, _truncated, _info = hidden.step(action)
            assert obs[-2:].tolist() == [0.0, 0.0]
    finally:
        hidden.close()
        observed.close()


def test_pending_reward_observation_supports_key_delay() -> None:
    spec = EnvSpec(kind=EnvKind.KEYDOOR, delay=4, delayed_reward=DelayedReward.KEY, observe_pending_reward=True)
    assert spec.reward_delay.target is DelayedReward.KEY
    assert spec.reward_delay.observe_countdown is True
    assert spec.reward_delay.steps == 4


def _paid_observation_seen_unpaid(delay: int, actions: list[int], *, observe: bool, seed: int) -> bool:
    """Whether the observation the reward was paid from also occurred, unpaid, in the same episode."""
    env = _env(delay, observe=observe, seed=seed)
    obs, _ = env.reset()
    seen: list[bytes] = []
    for action in actions:
        key = obs.tobytes()
        obs, reward, terminated, truncated, _info = env.step(action)
        if float(reward) > 0:
            return seen.count(key) > 0
        seen.append(key)
        if terminated or truncated:
            obs, _ = env.reset()
            seen = []
    return False


@given(
    delay=st.integers(1, 12),
    seed=st.integers(0, 2**16),
    actions=st.lists(st.integers(0, 2), min_size=5, max_size=200),
)
def test_observed_countdown_makes_the_delayed_reward_markov(delay: int, seed: int, actions: list[int]) -> None:
    assert not _paid_observation_seen_unpaid(delay, actions, observe=True, seed=seed)


def test_without_the_countdown_the_paid_observation_recurs_unpaid() -> None:
    """Guard: the property above only means something if aliasing happens without the countdown."""
    rng = np.random.default_rng(0)
    aliased = sum(
        _paid_observation_seen_unpaid(4, rng.integers(0, 3, size=200).tolist(), observe=False, seed=0)
        for _ in range(100)
    )
    assert aliased >= 10

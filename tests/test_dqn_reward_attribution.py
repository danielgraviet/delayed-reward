"""Where a delayed key reward is stored in a real SB3 replay buffer.

Each test runs ``model.learn`` with exploration only, then inspects the filled
replay buffer. A key-pickup transition is recognized from its stored state: the
key is on the grid before the step and gone after it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from minigrid.core.constants import OBJECT_TO_IDX

from delayed_reward.agents.dqn.callbacks import EpisodeMetricsCallback
from delayed_reward.agents.dqn.model import build_model
from delayed_reward.config import DQNParams, DQNTrialConfig, EnvKind, EnvSpec, RewardAttribution
from delayed_reward.environments.keydoor_actions import KeyDoorActionWrapper
from delayed_reward.environments.registry import HALLWAY_KEYDOOR_ENV_ID
from delayed_reward.experiments.dqn import build_dqn_env

PENALTY = 0.001
SUBGOAL_REWARD = 0.3
STEPS = 6_000
POSE_VALUES = 6
KEY = OBJECT_TO_IDX["key"]


@dataclass(frozen=True)
class ReplayContents:
    """The rewards a run stored, and which stored transitions picked up the key."""

    rewards: np.ndarray
    is_pickup: np.ndarray


def _key_on_grid(observations: np.ndarray) -> np.ndarray:
    grid_values = observations.shape[1] - POSE_VALUES - len(KeyDoorActionWrapper.ACTIONS)
    cells = observations[:, :grid_values].reshape(len(observations), -1, 3)
    return (cells[:, :, 0] == KEY).any(axis=1)


def _replay_after_exploring(attribution: RewardAttribution, *, delay: int) -> ReplayContents:
    env = EnvSpec(
        kind=EnvKind.KEYDOOR,
        env_id=HALLWAY_KEYDOOR_ENV_ID,
        max_steps=200,
        delay=delay,
        subgoal_reward=SUBGOAL_REWARD,
        step_penalty=PENALTY,
    )
    config = DQNTrialConfig(env=env, total_timesteps=STEPS, params=DQNParams(learning_starts=STEPS + 1), seed=3)
    model = build_model(config, build_dqn_env(env, seed=config.trial_seed))
    model.learn(STEPS, callback=EpisodeMetricsCallback(reward_attribution=attribution))
    buffer = model.replay_buffer
    assert buffer is not None
    before, after = buffer.observations[:STEPS, 0], buffer.next_observations[:STEPS, 0]
    return ReplayContents(
        rewards=buffer.rewards[:STEPS, 0].copy(),
        is_pickup=_key_on_grid(before) & ~_key_on_grid(after),
    )


def _carries_subgoal_reward(rewards: np.ndarray) -> np.ndarray:
    return np.isclose(rewards, SUBGOAL_REWARD - PENALTY)


@pytest.mark.parametrize("delay", [1, 4])
def test_origin_stores_delayed_reward_on_pickup_transition(delay: int) -> None:
    replay = _replay_after_exploring(RewardAttribution.ORIGIN, delay=delay)

    assert replay.is_pickup.sum() >= 3
    np.testing.assert_allclose(replay.rewards[replay.is_pickup], SUBGOAL_REWARD - PENALTY)


@pytest.mark.parametrize("delay", [1, 4])
def test_origin_leaves_no_subgoal_reward_or_debt_elsewhere(delay: int) -> None:
    replay = _replay_after_exploring(RewardAttribution.ORIGIN, delay=delay)
    others = replay.rewards[~replay.is_pickup]

    assert not _carries_subgoal_reward(others).any()
    assert others.min() >= -PENALTY - 1e-6


@pytest.mark.parametrize("delay", [1, 4])
def test_arrival_stores_delayed_reward_after_pickup(delay: int) -> None:
    replay = _replay_after_exploring(RewardAttribution.ARRIVAL, delay=delay)

    assert replay.is_pickup.sum() >= 3
    np.testing.assert_allclose(replay.rewards[replay.is_pickup], -PENALTY)
    assert _carries_subgoal_reward(replay.rewards[~replay.is_pickup]).sum() >= replay.is_pickup.sum() - 1


def test_origin_and_arrival_store_the_same_total_reward() -> None:
    origin = _replay_after_exploring(RewardAttribution.ORIGIN, delay=4)
    arrival = _replay_after_exploring(RewardAttribution.ARRIVAL, delay=4)

    assert origin.rewards.sum() == pytest.approx(arrival.rewards.sum(), abs=1e-4)

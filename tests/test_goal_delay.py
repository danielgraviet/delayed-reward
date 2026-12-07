"""Delaying the key-door goal reward: the key pays at pickup, the goal pays ``delay`` steps after it is reached."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch as th
from stable_baselines3 import DQN

from delayed_reward.config import DQNParams, DQNTrialConfig, EnvKind, EnvSpec, EvalSpec
from delayed_reward.environments.factory import create_keydoor_dqn_env
from delayed_reward.environments.keydoor_actions import KeyDoorActionWrapper
from delayed_reward.environments.reward_delay import DelayedReward, PostGoalMode, RewardDelay
from delayed_reward.environments.unwrap import minigrid_env
from delayed_reward.experiments.dqn import train_trial

LEFT, RIGHT, FORWARD, PICKUP, TOGGLE = 0, 1, 2, 3, 4
PATH_TO_GOAL_6X6 = (
    LEFT,
    PICKUP,
    FORWARD,
    LEFT,
    FORWARD,
    FORWARD,
    RIGHT,
    TOGGLE,
    FORWARD,
    FORWARD,
    RIGHT,
    FORWARD,
    FORWARD,
    FORWARD,
)
PICKUP_STEP_INDEX = 1
GOAL_STEP_INDEX = 13
SUBGOAL_REWARD = 0.3
MASK_SIZE = len(KeyDoorActionWrapper.ACTIONS)


def _walk_to_goal_then_spin(delay: RewardDelay, spins: int) -> list[tuple[float, bool, tuple[float, ...]]]:
    """(reward, terminated, countdown features) for each step of the scripted path and the spins after it."""
    env = create_keydoor_dqn_env(
        env_id="MiniGrid-DoorKey-6x6-v0", seed=0, reward_delay=delay, subgoal_reward=SUBGOAL_REWARD
    )
    env.reset()
    steps = []
    for action in (*PATH_TO_GOAL_6X6, *([LEFT] * spins)):
        obs, reward, terminated, _truncated, _info = env.step(action)
        countdown = obs[-MASK_SIZE - 2 : -MASK_SIZE]
        steps.append((round(float(reward), 4), terminated, tuple(round(float(v), 4) for v in countdown)))
        if terminated:
            break
    env.close()
    return steps


def test_goal_delay_pays_key_at_pickup_and_goal_after_the_countdown() -> None:
    steps = _walk_to_goal_then_spin(RewardDelay(steps=2, target=DelayedReward.GOAL), spins=5)

    assert steps[PICKUP_STEP_INDEX][0] == SUBGOAL_REWARD
    assert steps[GOAL_STEP_INDEX:] == [
        (0.0, False, (0.0, 0.0)),
        (0.0, False, (0.0, 0.0)),
        (1.0, True, (0.0, 0.0)),
    ]
    assert all(countdown == (0.0, 0.0) for _reward, _terminated, countdown in steps)


def test_goal_delay_zero_pays_the_goal_on_arrival() -> None:
    steps = _walk_to_goal_then_spin(RewardDelay(steps=0, target=DelayedReward.GOAL), spins=5)

    assert len(steps) == GOAL_STEP_INDEX + 1
    assert steps[GOAL_STEP_INDEX] == (1.0, True, (0.0, 0.0))


def test_observed_countdown_counts_down_from_goal_contact() -> None:
    delay = RewardDelay(steps=2, target=DelayedReward.GOAL, observe_countdown=True)
    steps = _walk_to_goal_then_spin(delay, spins=5)

    countdowns = [countdown for _reward, _terminated, countdown in steps]
    assert countdowns[GOAL_STEP_INDEX - 1 :] == [(0.0, 0.0), (1.0, 1.0), (1.0, 0.5), (0.0, 0.0)]


def test_hidden_and_observed_match_shape_observations_and_weights_at_delay_zero(tmp_path: Path) -> None:
    """Hidden and observed countdown runs share obs shape, delay=0 obs, and trained weights for the same seed."""
    hidden_env = create_keydoor_dqn_env(
        env_id="MiniGrid-DoorKey-6x6-v0",
        seed=0,
        reward_delay=RewardDelay(steps=0, target=DelayedReward.GOAL, observe_countdown=False),
    )
    observed_env = create_keydoor_dqn_env(
        env_id="MiniGrid-DoorKey-6x6-v0",
        seed=0,
        reward_delay=RewardDelay(steps=0, target=DelayedReward.GOAL, observe_countdown=True),
    )
    try:
        assert hidden_env.observation_space.shape == observed_env.observation_space.shape
        hidden_obs, _ = hidden_env.reset()
        observed_obs, _ = observed_env.reset()
        assert np.array_equal(hidden_obs, observed_obs)
        for action in PATH_TO_GOAL_6X6:
            hidden_obs, *_ = hidden_env.step(action)
            observed_obs, *_ = observed_env.step(action)
            assert np.array_equal(hidden_obs, observed_obs)
    finally:
        hidden_env.close()
        observed_env.close()

    base_env = EnvSpec(
        kind=EnvKind.KEYDOOR,
        env_id="MiniGrid-DoorKey-6x6-v0",
        delay=0,
        max_steps=40,
        delayed_reward=DelayedReward.GOAL,
    )
    for name, observe in (("hidden", False), ("observed", True)):
        config = DQNTrialConfig(
            env=EnvSpec(
                kind=base_env.kind,
                env_id=base_env.env_id,
                delay=base_env.delay,
                max_steps=base_env.max_steps,
                delayed_reward=base_env.delayed_reward,
                observe_pending_reward=observe,
            ),
            params=DQNParams(learning_starts=50, batch_size=16, train_freq=4),
            eval=EvalSpec(every_episodes=None),
            total_timesteps=200,
            schedule_timesteps=200,
            seed=100,
        )
        trial_dir = tmp_path / name
        trial_dir.mkdir()
        train_trial(config, trial_dir)

    hidden_state = DQN.load(tmp_path / "hidden" / "model").q_net.state_dict()
    observed_state = DQN.load(tmp_path / "observed" / "model").q_net.state_dict()
    assert hidden_state.keys() == observed_state.keys()
    for key in hidden_state:
        assert th.equal(hidden_state[key], observed_state[key])


@pytest.mark.parametrize("delay", [0, 1, 10, 50])
def test_step_penalty_freezes_during_goal_delay_countdown(delay: int) -> None:
    """Total return depends only on steps to goal (14), not on the post-goal delay countdown."""
    penalty = 0.001
    env = create_keydoor_dqn_env(
        env_id="MiniGrid-DoorKey-6x6-v0",
        seed=0,
        reward_delay=RewardDelay(steps=delay, target=DelayedReward.GOAL),
        subgoal_reward=SUBGOAL_REWARD,
        step_penalty=penalty,
        max_steps=100,
    )
    env.reset()
    rewards: list[float] = []
    try:
        for action in (*PATH_TO_GOAL_6X6, *([LEFT] * (delay + 5))):
            _obs, reward, terminated, truncated, _info = env.step(action)
            rewards.append(float(reward))
            if terminated or truncated:
                assert terminated
                break
    finally:
        env.close()

    assert len(rewards) == len(PATH_TO_GOAL_6X6) + delay
    if delay > 0:
        assert rewards[GOAL_STEP_INDEX] == pytest.approx(-penalty)
        assert rewards[GOAL_STEP_INDEX + 1 : -1] == [0.0] * (delay - 1)
        assert rewards[-1] == pytest.approx(1.0)
    assert sum(rewards) == pytest.approx(1.0 + SUBGOAL_REWARD - len(PATH_TO_GOAL_6X6) * penalty)


def test_step_penalty_still_charges_every_step_for_key_delay() -> None:
    """When DelayedReward.KEY is active, StepPenaltyWrapper runs without DelayedRewardWrapper in the stack."""
    penalty = 0.001
    env = create_keydoor_dqn_env(
        env_id="MiniGrid-DoorKey-6x6-v0",
        seed=0,
        reward_delay=RewardDelay(steps=3, target=DelayedReward.KEY),
        subgoal_reward=SUBGOAL_REWARD,
        step_penalty=penalty,
    )
    env.reset()
    total_reward = 0.0
    try:
        for action in PATH_TO_GOAL_6X6:
            _obs, reward, terminated, _truncated, _info = env.step(action)
            total_reward += float(reward)
            if terminated:
                break
    finally:
        env.close()

    assert total_reward == pytest.approx(1.0 + SUBGOAL_REWARD - len(PATH_TO_GOAL_6X6) * penalty)


def test_key_reward_is_the_default_delay_on_keydoor() -> None:
    assert EnvSpec(kind=EnvKind.KEYDOOR).delayed_reward is DelayedReward.KEY
    assert EnvSpec(kind=EnvKind.EMPTY).delayed_reward is DelayedReward.GOAL


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        pytest.param({"kind": EnvKind.EMPTY, "delayed_reward": DelayedReward.KEY}, "has no key", id="key-on-empty"),
        pytest.param(
            {"kind": EnvKind.KEYDOOR, "observe_pending_reward": True}, "needs delayed_reward goal", id="observe-key"
        ),
    ],
)
def test_impossible_delay_settings_are_rejected(spec: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        EnvSpec(**spec)


def test_frozen_post_goal_mode_locks_pose_through_countdown() -> None:
    """In PostGoalMode.FROZEN, agent_pos and agent_dir stay locked on the goal for all d countdown steps."""
    delay = 4
    penalty = 0.001
    env = create_keydoor_dqn_env(
        env_id="MiniGrid-DoorKey-6x6-v0",
        seed=0,
        reward_delay=RewardDelay(
            steps=delay,
            target=DelayedReward.GOAL,
            observe_countdown=True,
            post_goal_mode=PostGoalMode.FROZEN,
        ),
        subgoal_reward=SUBGOAL_REWARD,
        step_penalty=penalty,
        max_steps=100,
    )
    env.reset()
    try:
        goal_obs = None
        info: dict[str, object] = {}
        for action in PATH_TO_GOAL_6X6:
            goal_obs, _reward, terminated, truncated, info = env.step(action)
            assert not terminated and not truncated
        assert info.get("goal_reached") is True
        assert goal_obs is not None

        core = minigrid_env(env)
        goal_pos = tuple(int(v) for v in core.agent_pos)
        goal_dir = int(core.agent_dir)

        countdowns: list[tuple[float, ...]] = [tuple(round(float(v), 4) for v in goal_obs[-MASK_SIZE - 2 : -MASK_SIZE])]
        total_post_goal_rewards: list[float] = []
        for idx, action in enumerate((LEFT, FORWARD, RIGHT, LEFT)):
            obs, reward, terminated, truncated, _info = env.step(action)
            assert tuple(int(v) for v in core.agent_pos) == goal_pos
            assert int(core.agent_dir) == goal_dir
            assert np.array_equal(obs[: -MASK_SIZE - 2], goal_obs[: -MASK_SIZE - 2])
            assert np.array_equal(obs[-MASK_SIZE:], goal_obs[-MASK_SIZE:])
            countdowns.append(tuple(round(float(v), 4) for v in obs[-MASK_SIZE - 2 : -MASK_SIZE]))
            total_post_goal_rewards.append(float(reward))
            assert not truncated
            assert terminated is (idx == delay - 1)
    finally:
        env.close()

    assert countdowns == [(1.0, 1.0), (1.0, 0.75), (1.0, 0.5), (1.0, 0.25), (0.0, 0.0)]
    assert total_post_goal_rewards == [0.0, 0.0, 0.0, 1.0]

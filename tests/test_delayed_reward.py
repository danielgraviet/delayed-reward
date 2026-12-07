"""Tests for DelayedRewardWrapper against a real MiniGrid Empty env.

On Empty-5x5 the agent starts at (1, 1) facing right and the goal is at (3, 3).
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import minigrid  # noqa: F401
import pytest
from minigrid.wrappers import ReseedWrapper

from delayed_reward.environments.binary_reward import BinarySuccessRewardWrapper
from delayed_reward.environments.delayed_reward import DelayedRewardWrapper
from delayed_reward.environments.nav_actions import NavActionWrapper
from delayed_reward.environments.reward_delay import PostGoalMode
from delayed_reward.environments.unwrap import minigrid_env

LEFT, RIGHT, FORWARD = 0, 1, 2

PATH_TO_GOAL_5X5 = (FORWARD, FORWARD, RIGHT, FORWARD, FORWARD)


def make_env(
    *, delay: int, max_steps: int | None = None, seed: int = 0, post_goal_mode: PostGoalMode = PostGoalMode.FREE
) -> gym.Env:
    """Real MiniGrid stack with navigation actions + delayed reward."""
    kwargs: dict[str, Any] = {}
    if max_steps is not None:
        kwargs["max_steps"] = max_steps
    env: gym.Env = gym.make("MiniGrid-Empty-5x5-v0", **kwargs)
    env = NavActionWrapper(env)
    env = BinarySuccessRewardWrapper(env)
    env = DelayedRewardWrapper(env, delay=delay, post_goal_mode=post_goal_mode)
    env = ReseedWrapper(env, seeds=(seed,))
    return env


def step_sequence(env: gym.Env, actions: tuple[int, ...]):
    """Apply actions; return the list of (reward, terminated, truncated, info)."""
    outcomes = []
    for action in actions:
        _obs, reward, terminated, truncated, info = env.step(action)
        outcomes.append((float(reward), bool(terminated), bool(truncated), dict(info)))
        if terminated or truncated:
            break
    return outcomes


def test_negative_delay_rejected() -> None:
    env = gym.make("MiniGrid-Empty-5x5-v0")
    with pytest.raises(ValueError, match="delay must be >= 0"):
        DelayedRewardWrapper(env, delay=-1)
    env.close()


def test_delay_zero_rewards_and_terminates_on_goal() -> None:
    env = make_env(delay=0)
    env.reset()
    outcomes = step_sequence(env, PATH_TO_GOAL_5X5)
    env.close()

    assert len(outcomes) == len(PATH_TO_GOAL_5X5)
    *pre_goal, goal = outcomes
    for reward, terminated, _truncated, _info in pre_goal:
        assert reward == 0.0
        assert terminated is False

    reward, terminated, truncated, info = goal
    assert reward == 1.0
    assert terminated is True
    assert truncated is False
    assert "delayed_reward_delivered" not in info


def test_delay_holds_reward_then_delivers_after_n_steps() -> None:
    """After reaching the goal the agent spins in place (turning never leaves the goal) until delivery."""
    delay = 2
    env = make_env(delay=delay)
    env.reset()

    to_goal = step_sequence(env, PATH_TO_GOAL_5X5)
    reward, terminated, truncated, info = to_goal[-1]
    assert reward == 0.0
    assert terminated is False
    assert truncated is False
    assert info.get("goal_reached") is True
    assert tuple(minigrid_env(env).agent_pos) == (3, 3)

    during = step_sequence(env, (LEFT,) * delay)
    env.close()

    assert len(during) == delay
    *waiting, delivered = during
    for reward, terminated, _truncated, _info in waiting:
        assert reward == 0.0
        assert terminated is False

    reward, terminated, truncated, info = delivered
    assert reward == 1.0
    assert terminated is True
    assert truncated is False
    assert info.get("delayed_reward_delivered") is True


def test_reset_clears_pending_reward() -> None:
    """A countdown pending at reset is dropped: the next episode's first turn pays nothing and does not end."""
    env = make_env(delay=5)
    env.reset()
    step_sequence(env, PATH_TO_GOAL_5X5)

    env.reset()
    _obs, reward, terminated, truncated, info = env.step(LEFT)
    env.close()

    assert reward == 0.0
    assert terminated is False
    assert truncated is False
    assert "goal_reached" not in info
    assert "delayed_reward_delivered" not in info


def test_reentering_goal_during_delay_does_not_reset_timer() -> None:
    """Walk onto goal, leave, walk back; delivery still happens on original schedule.

    The agent arrives facing down, turns left twice to face up, steps north off the goal and back.
    Delivery still lands on the 3rd post-goal step.
    """
    delay = 3
    env = make_env(delay=delay)
    env.reset()
    step_sequence(env, PATH_TO_GOAL_5X5)

    leave_and_return = (LEFT, LEFT, FORWARD, LEFT, LEFT, FORWARD)
    outcomes = step_sequence(env, leave_and_return)
    env.close()

    assert len(outcomes) == 3
    for reward, terminated, _truncated, _info in outcomes[:2]:
        assert reward == 0.0
        assert terminated is False

    reward, terminated, _truncated, info = outcomes[2]
    assert reward == 1.0
    assert terminated is True
    assert info.get("delayed_reward_delivered") is True


def test_truncation_during_delay_delivers_pending_reward() -> None:
    """With a 5-step path, a 7-step limit and delay 5, truncation on step 7 delivers the pending reward."""
    env = make_env(delay=5, max_steps=7)
    env.reset()
    step_sequence(env, PATH_TO_GOAL_5X5)

    outcomes = step_sequence(env, (LEFT, LEFT, LEFT, LEFT, LEFT))
    env.close()

    assert len(outcomes) == 2
    reward, terminated, truncated, info = outcomes[-1]
    assert reward == 1.0
    assert terminated is True
    assert truncated is True
    assert info.get("delayed_reward_delivered") is True


def test_frozen_mode_keeps_pose_locked_and_still_respects_max_steps_truncation() -> None:
    """In frozen mode, post-goal actions leave pose unchanged while still advancing toward max_steps."""
    env = make_env(delay=5, max_steps=7, post_goal_mode=PostGoalMode.FROZEN)
    env.reset()
    step_sequence(env, PATH_TO_GOAL_5X5)
    goal_pos = tuple(minigrid_env(env).agent_pos)
    goal_dir = int(minigrid_env(env).agent_dir)

    outcomes = []
    for action in (LEFT, FORWARD, RIGHT):
        _obs, reward, terminated, truncated, info = env.step(action)
        assert tuple(minigrid_env(env).agent_pos) == goal_pos
        assert int(minigrid_env(env).agent_dir) == goal_dir
        outcomes.append((float(reward), bool(terminated), bool(truncated), dict(info)))
        if terminated or truncated:
            break
    env.close()

    assert len(outcomes) == 2
    assert outcomes[0][:3] == (0.0, False, False)
    reward, terminated, truncated, info = outcomes[-1]
    assert reward == 1.0
    assert terminated is True
    assert truncated is True
    assert info.get("delayed_reward_delivered") is True

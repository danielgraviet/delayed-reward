"""Delaying the key-door goal reward: the key pays at pickup, the goal pays ``delay`` steps after it is reached."""

from __future__ import annotations

import pytest

from delayed_reward.config import EnvKind, EnvSpec
from delayed_reward.environments.factory import create_keydoor_dqn_env
from delayed_reward.environments.keydoor_actions import KeyDoorActionWrapper
from delayed_reward.environments.reward_delay import DelayedReward, RewardDelay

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
        countdown = obs[-MASK_SIZE - 2 : -MASK_SIZE] if delay.observe_countdown else ()
        steps.append((round(float(reward), 4), terminated, tuple(round(float(v), 4) for v in countdown)))
        if terminated:
            break
    env.close()
    return steps


def test_goal_delay_pays_key_at_pickup_and_goal_after_the_countdown() -> None:
    steps = _walk_to_goal_then_spin(RewardDelay(steps=2, target=DelayedReward.GOAL), spins=5)

    assert steps[PICKUP_STEP_INDEX][0] == SUBGOAL_REWARD
    assert steps[GOAL_STEP_INDEX:] == [(0.0, False, ()), (0.0, False, ()), (1.0, True, ())]


def test_goal_delay_zero_pays_the_goal_on_arrival() -> None:
    steps = _walk_to_goal_then_spin(RewardDelay(steps=0, target=DelayedReward.GOAL), spins=5)

    assert len(steps) == GOAL_STEP_INDEX + 1
    assert steps[GOAL_STEP_INDEX] == (1.0, True, ())


def test_observed_countdown_counts_down_from_goal_contact() -> None:
    delay = RewardDelay(steps=2, target=DelayedReward.GOAL, observe_countdown=True)
    steps = _walk_to_goal_then_spin(delay, spins=5)

    countdowns = [countdown for _reward, _terminated, countdown in steps]
    assert countdowns[GOAL_STEP_INDEX - 1 :] == [(0.0, 0.0), (1.0, 1.0), (1.0, 0.5), (0.0, 0.0)]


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

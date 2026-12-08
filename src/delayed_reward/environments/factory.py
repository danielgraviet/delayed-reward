"""Build the wrapped MiniGrid environments the experiments train on."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from minigrid.wrappers import FullyObsWrapper

from delayed_reward.environments.action_mask import ActionMaskObservationWrapper
from delayed_reward.environments.adapter import MinigridAdapter
from delayed_reward.environments.binary_reward import BinarySuccessRewardWrapper
from delayed_reward.environments.delayed_reward import DelayedRewardWrapper
from delayed_reward.environments.keydoor_actions import KeyDoorActionWrapper
from delayed_reward.environments.layout import (
    NO_RANDOMIZATION,
    FixedSeedWrapper,
    LayoutRandomization,
    SeedOnceWrapper,
)
from delayed_reward.environments.nav_actions import NavActionWrapper
from delayed_reward.environments.observation import DQNObservationWrapper, PendingRewardObservationWrapper
from delayed_reward.environments.pose_encoder import PoseEncoder
from delayed_reward.environments.registry import (
    DEFAULT_ENV_ID,
    HALLWAY_KEYDOOR_ENV_ID,
    KEYDOOR_DISTRACTOR_ENV_ID,
    KEYDOOR_ENV_ID,
    supports_layout_randomization,
)
from delayed_reward.environments.reward_delay import NO_DELAY, DelayedReward, PostGoalMode, RewardDelay
from delayed_reward.environments.step_penalty import StepPenaltyWrapper
from delayed_reward.environments.subgoal_delayed_reward import (
    SubgoalDelayedRewardWrapper,
)


def _make(env_id: str, *, render_mode: str | None, max_steps: int | None, **kwargs: Any) -> gym.Env:
    if max_steps is not None:
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        kwargs["max_steps"] = max_steps
    return gym.make(env_id, render_mode=render_mode, **kwargs)


def _empty_env(
    *,
    env_id: str,
    seed: int,
    delay: int,
    render_mode: str | None,
    max_steps: int | None,
    post_goal_mode: PostGoalMode = PostGoalMode.FREE,
) -> gym.Env:
    """Fully observed Empty MiniGrid with the delayed binary goal reward, reseeded every episode."""
    env = _make(env_id, render_mode=render_mode, max_steps=max_steps)
    env = NavActionWrapper(env)
    env = FullyObsWrapper(env)
    env = BinarySuccessRewardWrapper(env)
    env = DelayedRewardWrapper(env, delay=delay, post_goal_mode=post_goal_mode)
    return FixedSeedWrapper(env, seed)


def create_empty_env(
    *,
    env_id: str = DEFAULT_ENV_ID,
    seed: int = 0,
    delay: int = 0,
    render_mode: str | None = None,
    max_steps: int | None = None,
    post_goal_mode: PostGoalMode = PostGoalMode.FREE,
) -> MinigridAdapter:
    """Build a fixed Empty Minigrid with optional delayed goal reward, for the tabular agent.

    Parameters
    ----------
    delay:
        Steps after goal contact before the success reward is delivered and the
        episode terminates. ``0`` restores the default immediate-reward MDP.
    max_steps:
        Episode truncation horizon. ``None`` keeps MiniGrid's default
        (``4 * size**2``, 400 on Empty-10x10). A pending delayed reward is
        delivered at truncation, so delays longer than this horizon are cut short.
    post_goal_mode:
        Whether the agent keeps moving (``free``) or stays frozen on the goal
        tile (``frozen``) during the countdown.
    """
    env = _empty_env(
        env_id=env_id,
        seed=seed,
        delay=delay,
        render_mode=render_mode,
        max_steps=max_steps,
        post_goal_mode=post_goal_mode,
    )
    return MinigridAdapter(env, encoder=PoseEncoder())


def create_empty_dqn_env(
    *,
    env_id: str = DEFAULT_ENV_ID,
    seed: int = 0,
    delay: int = 0,
    render_mode: str | None = None,
    max_steps: int | None = None,
    observe_pending_reward: bool = False,
    post_goal_mode: PostGoalMode = PostGoalMode.FREE,
) -> gym.Env:
    """Create a Gymnasium MiniGrid env with a flat numeric DQN observation.

    ``observe_pending_reward`` exposes the delayed reward's countdown in the
    appended pending-reward slots; when False those two slots stay zero so
    observation shape matches across conditions (see ``PendingRewardObservationWrapper``).
    """
    env = _empty_env(
        env_id=env_id,
        seed=seed,
        delay=delay,
        render_mode=render_mode,
        max_steps=max_steps,
        post_goal_mode=post_goal_mode,
    )
    env = DQNObservationWrapper(env)
    return PendingRewardObservationWrapper(env, delay=delay, enabled=observe_pending_reward)


def create_keydoor_dqn_env(
    *,
    env_id: str = KEYDOOR_ENV_ID,
    seed: int = 0,
    reward_delay: RewardDelay = NO_DELAY,
    subgoal_reward: float = 1.0,
    render_mode: str | None = None,
    max_steps: int | None = None,
    num_distractors: int = 0,
    step_penalty: float = 0.0,
    randomize: LayoutRandomization = NO_RANDOMIZATION,
) -> gym.Env:
    """Create a key-door MiniGrid with a flat numeric DQN observation.

    ``reward_delay`` picks the delayed reward. With ``DelayedReward.KEY`` (the
    default) only the key-pickup subgoal reward is delayed and reaching the goal
    pays instantly (see ``SubgoalDelayedRewardWrapper``). With ``DelayedReward.GOAL``
    the key reward is paid at pickup and the goal reward is held for the delay
    while the episode continues (see ``DelayedRewardWrapper``). In either mode,
    its countdown can be observed via ``PendingRewardObservationWrapper``.

    ``num_distractors`` scatters that many cosmetic, non-interactive colored
    tiles on the agent's side of the room (see ``environments.distractors``)
    to probe robustness to irrelevant visual clutter. Only ``env_id``s backed
    by ``RectangularDoorKeyEnv`` (e.g. ``KEYDOOR_DISTRACTOR_ENV_ID`` or
    ``HALLWAY_KEYDOOR_ENV_ID``) accept it; passing a nonzero value with
    MiniGrid's own built-in ``KEYDOOR_ENV_ID`` raises a ``TypeError``.

    ``step_penalty`` subtracts a fixed cost from every navigation step's reward
    (applied after the delayed/subgoal reward, and paused during a
    ``DelayedRewardWrapper`` post-goal countdown so the living cost depends on
    steps to the goal rather than ``delay``). See ``StepPenaltyWrapper``.

    ``randomize`` re-samples the chosen layout elements (agent start, key,
    door) uniformly every episode; the rest stay at the env's fixed positions.
    Like ``num_distractors`` it needs an env backed by ``RectangularDoorKeyEnv``
    (see ``supports_layout_randomization``); ``KEYDOOR_DISTRACTOR_ENV_ID`` is
    the 8x8 one.
    """
    kwargs: dict[str, Any] = {}
    if num_distractors:
        kwargs["num_distractors"] = num_distractors
    if randomize.any:
        if not supports_layout_randomization(env_id):
            raise ValueError(
                f"{env_id} does not support layout randomization; use an env backed by "
                f"RectangularDoorKeyEnv, e.g. {KEYDOOR_DISTRACTOR_ENV_ID} or {HALLWAY_KEYDOOR_ENV_ID}"
            )
        kwargs["randomize"] = randomize
    env = _make(env_id, render_mode=render_mode, max_steps=max_steps, **kwargs)
    env = KeyDoorActionWrapper(env)
    env = FullyObsWrapper(env)
    env = BinarySuccessRewardWrapper(env)
    delays_goal = reward_delay.target is DelayedReward.GOAL
    env = SubgoalDelayedRewardWrapper(
        env, delay=0 if delays_goal else reward_delay.steps, subgoal_reward=subgoal_reward
    )
    if delays_goal:
        env = DelayedRewardWrapper(env, delay=reward_delay.steps, post_goal_mode=reward_delay.post_goal_mode)
    if step_penalty:
        env = StepPenaltyWrapper(env, penalty=step_penalty)
    env = SeedOnceWrapper(env, seed) if randomize.any else FixedSeedWrapper(env, seed)
    env = DQNObservationWrapper(env)
    if delays_goal or reward_delay.observe_countdown:
        env = PendingRewardObservationWrapper(env, delay=reward_delay.steps, enabled=reward_delay.observe_countdown)
    return ActionMaskObservationWrapper(env)

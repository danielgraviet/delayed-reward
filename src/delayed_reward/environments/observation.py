"""Flat numeric observation for the DQN learners."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from delayed_reward.environments.unwrap import minigrid_env


class DQNObservationWrapper(gym.ObservationWrapper):
    """Flatten the fully observed grid and agent pose into a numeric vector."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        image_space = env.observation_space["image"]  # type: ignore[index]
        self._image_shape = image_space.shape
        width, height = int(image_space.shape[0]), int(image_space.shape[1])
        self.observation_space = spaces.Box(
            low=0.0,
            high=255.0,
            shape=(int(np.prod(image_space.shape)) + 6,),
            dtype=np.float32,
        )
        self._width = width
        self._height = height

    def observation(self, observation: dict[str, object]) -> np.ndarray:
        grid = np.asarray(observation["image"], dtype=np.float32).reshape(-1)
        core = minigrid_env(self.env)
        x, y = (int(value) for value in core.agent_pos)
        direction = int(core.agent_dir)
        pose = np.zeros(6, dtype=np.float32)
        pose[0] = x / max(1, self._width - 1)
        pose[1] = y / max(1, self._height - 1)
        pose[2 + direction] = 1.0
        return np.concatenate((grid, pose))


class PendingRewardObservationWrapper(gym.ObservationWrapper):
    """Append whether a delayed reward is pending and the share of its countdown left.

    Without these two values the delayed reward is not a function of the
    observation: the agent cannot tell a step that will be paid from an
    identical-looking one that will not. With them, delay is a pure
    credit-assignment problem. Reads ``steps_until_reward`` from whichever
    delayed-reward wrapper sits inside the stack (``DelayedRewardWrapper`` or
    ``SubgoalDelayedRewardWrapper``).

    When ``enabled=False``, the wrapper keeps the same ``+2`` observation
    shape and fills those two slots with zeros so hidden-countdown and
    observed-countdown runs share identical network dimensions and initial
    weights.
    """

    def __init__(self, env: gym.Env, *, delay: int, enabled: bool = True) -> None:
        super().__init__(env)
        base = env.observation_space
        if not isinstance(base, spaces.Box):
            raise TypeError("PendingRewardObservationWrapper needs a flat Box observation")
        self._delay = delay
        self._enabled = enabled
        self.observation_space = spaces.Box(
            low=np.concatenate([base.low, np.zeros(2, dtype=np.float32)]),
            high=np.concatenate([base.high, np.ones(2, dtype=np.float32)]),
            dtype=np.float32,
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        if not self._enabled:
            return np.concatenate([observation, np.zeros(2, dtype=np.float32)])
        remaining = self.env.get_wrapper_attr("steps_until_reward")
        pending = 0.0 if remaining is None else 1.0
        fraction_left = 0.0 if remaining is None else remaining / max(self._delay, 1)
        return np.concatenate([observation, np.array([pending, fraction_left], dtype=np.float32)])

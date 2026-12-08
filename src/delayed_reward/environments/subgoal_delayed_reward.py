"""Delay only the key-pickup subgoal reward; the goal reward stays instant."""

from __future__ import annotations

from collections import deque
from typing import Any, SupportsFloat

import gymnasium as gym

from delayed_reward.environments.unwrap import minigrid_env


class SubgoalDelayedRewardWrapper[ObsType, ActType](gym.Wrapper[ObsType, ActType, ObsType, ActType]):
    """Hold the key-pickup reward for ``delay`` steps; goal reward is untouched.

    Semantics
    ---------
    - On first pickup of the key (``unwrapped.carrying`` goes ``None`` -> object),
      flag ``info["subgoal_reached"] = True`` immediately.
    - ``delay=0``: the subgoal reward is added to that same step's reward.
    - ``delay=N>0``: the subgoal reward is stashed and added ``N`` steps later
      (on top of whatever reward that later step already carries).
    - Reaching the goal always terminates on the step it happens, with its own
      (binary) reward delivered instantly, regardless of the subgoal timer.
    - If the episode ends (terminated or truncated) before a pending subgoal
      reward's scheduled delivery step, it is flushed immediately on that
      final step instead of carrying over into a later episode. Every reward
      earned in an episode is realized within that same episode.
    """

    def __init__(self, env: gym.Env[ObsType, ActType], *, delay: int = 0, subgoal_reward: float = 1.0) -> None:
        if delay < 0:
            raise ValueError(f"delay must be >= 0, got {delay}")
        super().__init__(env)
        self.delay = delay
        self.subgoal_reward = subgoal_reward
        self._picked_up = False
        self._pending: deque[tuple[int, int, float]] = deque()
        self._global_step = 0

    @property
    def steps_until_reward(self) -> int | None:
        """Steps left before the held subgoal reward is paid; None when no reward is pending."""
        if not self._pending:
            return None
        return self._pending[0][0] - self._global_step

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[ObsType, dict[str, Any]]:
        self._picked_up = False
        self._pending.clear()
        return self.env.reset(seed=seed, options=options)

    def step(self, action: ActType) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._global_step += 1
        reward = float(reward)
        info = dict(info)
        info["environment_step"] = self._global_step

        just_picked_up = not self._picked_up and minigrid_env(self.env).carrying is not None
        if just_picked_up:
            self._picked_up = True
            info["subgoal_reached"] = True
            if self.delay == 0:
                reward += self.subgoal_reward
                info["subgoal_reward_delivered"] = True
                info["subgoal_reward_origin_step"] = self._global_step
                info["subgoal_reward_amount"] = self.subgoal_reward
            else:
                self._pending.append((self._global_step + self.delay, self._global_step, self.subgoal_reward))

        while self._pending and self._pending[0][0] <= self._global_step:
            _release_step, origin_step, amount = self._pending.popleft()
            reward += amount
            info["subgoal_reward_delivered"] = True
            info["subgoal_reward_origin_step"] = origin_step
            info["subgoal_reward_amount"] = float(info.get("subgoal_reward_amount", 0.0)) + amount

        if (terminated or truncated) and self._pending:
            while self._pending:
                _release_step, origin_step, amount = self._pending.popleft()
                reward += amount
                info["subgoal_reward_delivered"] = True
                info["subgoal_reward_origin_step"] = origin_step
                info["subgoal_reward_amount"] = float(info.get("subgoal_reward_amount", 0.0)) + amount

        return obs, reward, terminated, truncated, info

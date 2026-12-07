"""Delay sparse goal rewards by a configurable number of steps."""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym

from delayed_reward.environments.reward_delay import PostGoalMode


class DelayedRewardWrapper[ObsType, ActType](gym.Wrapper[ObsType, ActType, ObsType, ActType]):
    """Hold the goal reward for ``delay`` steps after the agent reaches the goal.

    Semantics
    ---------
    - ``delay=0``: passthrough (immediate reward + terminate on goal).
    - ``delay=N>0``: on goal contact, stash the success reward, return reward 0 and
      ``terminated=False``. In ``PostGoalMode.FREE`` the agent keeps stepping in
      the inner env; in ``PostGoalMode.FROZEN`` the agent stays locked at the
      goal observation while the countdown ticks down and total episode steps
      still count toward ``max_steps`` truncation. After exactly N further steps,
      deliver the stashed reward and terminate.
    - If the episode truncates while a reward is pending, deliver it immediately
      and terminate (the agent already earned success by reaching the goal).
    - Re-entering the goal during the delay does not reset the timer or reward.
    """

    def __init__(
        self,
        env: gym.Env[ObsType, ActType],
        delay: int = 0,
        *,
        post_goal_mode: PostGoalMode = PostGoalMode.FREE,
    ) -> None:
        if delay < 0:
            raise ValueError(f"delay must be >= 0, got {delay}")
        super().__init__(env)
        self.delay = delay
        self.post_goal_mode = PostGoalMode(post_goal_mode)
        self._pending_reward: float | None = None
        self._steps_remaining: int | None = None
        self._goal_obs: ObsType | None = None
        self._total_steps = 0

    @property
    def steps_until_reward(self) -> int | None:
        """Steps left before the held goal reward is paid; None when no reward is pending."""
        return self._steps_remaining

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[ObsType, dict[str, Any]]:
        self._pending_reward = None
        self._steps_remaining = None
        self._goal_obs = None
        self._total_steps = 0
        return self.env.reset(seed=seed, options=options)

    def step(self, action: ActType) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        if self._steps_remaining is None:
            obs, reward, terminated, truncated, info = self.env.step(action)
            self._total_steps += 1
            info = dict(info)
            if self.delay == 0:
                if terminated and float(reward) > 0.0:
                    info["goal_reached"] = True
                return obs, reward, terminated, truncated, info
            if terminated and float(reward) > 0.0:
                self._pending_reward = float(reward)
                self._steps_remaining = self.delay
                self._goal_obs = obs
                info["goal_reached"] = True
                if truncated:
                    return self._deliver(obs, truncated, info)
                return obs, 0.0, False, truncated, info
            return obs, reward, terminated, truncated, info

        if self.post_goal_mode is PostGoalMode.FROZEN:
            self._total_steps += 1
            assert self._goal_obs is not None
            obs = self._goal_obs
            max_steps = getattr(self.env.unwrapped, "max_steps", None)
            truncated = isinstance(max_steps, int) and self._total_steps >= max_steps
            info = {}
        else:
            obs, _reward, _terminated, truncated, info = self.env.step(action)
            self._total_steps += 1
            info = dict(info)

        self._steps_remaining -= 1
        info["delay_steps_remaining"] = self._steps_remaining
        if self._steps_remaining <= 0 or truncated:
            return self._deliver(obs, truncated, info)
        return obs, 0.0, False, truncated, info

    def _deliver(
        self,
        obs: ObsType,
        truncated: bool,
        info: dict[str, Any],
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        assert self._pending_reward is not None
        reward = self._pending_reward
        self._pending_reward = None
        self._steps_remaining = None
        self._goal_obs = None
        info["delayed_reward_delivered"] = True
        return obs, reward, True, truncated, info

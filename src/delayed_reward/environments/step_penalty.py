"""Per-step living-cost reward wrapper.

The project's success rewards are otherwise sparse and binary (see
``binary_reward.py``), which leaves near-zero, near-tied Q-values for
idling/turning versus making progress toward the goal under heavy discounting.
A small per-step penalty breaks that tie so a greedy policy strictly prefers
reaching the goal sooner over spinning in place indefinitely.
"""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym

from delayed_reward.environments.delayed_reward import DelayedRewardWrapper


class StepPenaltyWrapper(gym.Wrapper):
    """Subtract a fixed penalty from every navigation step's reward.

    When a ``DelayedRewardWrapper`` sits inside the stack and a delayed goal
    reward is already pending at the start of a step, that step is part of the
    post-goal waiting countdown and is not charged the penalty.
    """

    def __init__(self, env: gym.Env, *, penalty: float) -> None:
        if penalty < 0.0:
            raise ValueError("penalty must be >= 0 (it is subtracted from reward)")
        super().__init__(env)
        self.penalty = penalty
        self._delayed_goal = self._find_delayed_goal()

    def _find_delayed_goal(self) -> DelayedRewardWrapper | None:
        current: gym.Env | None = self.env
        while current is not None:
            if isinstance(current, DelayedRewardWrapper):
                return current
            current = getattr(current, "env", None)
        return None

    def step(self, action: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        goal_pending = self._delayed_goal is not None and self._delayed_goal.steps_until_reward is not None
        obs, reward, terminated, truncated, info = self.env.step(action)
        if not goal_pending:
            reward = float(reward) - self.penalty
        return obs, reward, terminated, truncated, info

"""Which reward a key-door episode delays, by how many steps, and whether the agent can see the countdown."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class DelayedReward(StrEnum):
    """The reward that is held back: the key-pickup subgoal reward, or the goal reward itself."""

    KEY = "key"
    GOAL = "goal"


class PostGoalMode(StrEnum):
    """How the agent behaves after reaching the goal while a delayed goal reward counts down."""

    FREE = "free"
    FROZEN = "frozen"


@dataclass(frozen=True, kw_only=True)
class RewardDelay:
    """``steps`` of delay on ``target``; ``observe_countdown`` appends the countdown to the observation.

    With ``target=GOAL`` the key reward is paid at pickup and reaching the goal
    starts the countdown; the episode keeps running until the goal reward is paid.
    ``post_goal_mode`` controls whether the agent keeps moving (``free``) or stays
    locked on the goal tile (``frozen``) during the goal countdown.
    """

    steps: int = 0
    target: DelayedReward = DelayedReward.KEY
    observe_countdown: bool = False
    post_goal_mode: PostGoalMode = PostGoalMode.FREE

    def __post_init__(self) -> None:
        object.__setattr__(self, "target", DelayedReward(self.target))
        object.__setattr__(self, "post_goal_mode", PostGoalMode(self.post_goal_mode))
        if self.steps < 0:
            raise ValueError(f"delay steps must be >= 0, got {self.steps}")
        if self.observe_countdown and self.target is not DelayedReward.GOAL:
            raise ValueError("observe_countdown needs the goal reward to be the delayed one")


NO_DELAY = RewardDelay()

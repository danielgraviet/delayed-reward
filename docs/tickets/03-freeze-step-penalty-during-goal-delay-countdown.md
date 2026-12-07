# Ticket 03: Do Not Charge `step_penalty` During the Post-Goal Reward Countdown COMPLETED (COMMIT 8c53762)

## Research Motivation

In `create_keydoor_dqn_env` (`src/delayed_reward/environments/factory.py`), the wrapper order when delaying the goal reward (`DelayedReward.GOAL`) is currently:

1. `BinarySuccessRewardWrapper`
2. `SubgoalDelayedRewardWrapper`
3. `DelayedRewardWrapper(env, delay=reward_delay.steps)`
4. `StepPenaltyWrapper(env, penalty=step_penalty)`

Because `StepPenaltyWrapper` sits outside `DelayedRewardWrapper`, the agent continues paying `-step_penalty` (`-0.001`) on every single step of the post-goal delay countdown *after* it has already reached the goal:
- At `delay=0`, a 25-step solve earns $1.0 - 0.025 = 0.975$.
- At `delay=256`, the exact same 25-step solve is forced to run for 256 additional countdown steps, earning $1.0 - 0.281 = 0.719$ (losing over 25% of the reward before any $\gamma$ discounting).
- At `delay=1000` (needed for the $\gamma=0.999$ effective-horizon test), the post-goal step penalty subtracts $-1.000$ during the countdown, reducing the net goal reward to $\le 0$.

The living cost should penalize taking longer *to reach the goal*, not penalize the mandatory delay countdown after the goal has been reached.

## Scope

1. **`src/delayed_reward/environments/step_penalty.py`**:
   - Update `StepPenaltyWrapper` (turning it into a `gym.Wrapper` or inspecting `self.env`) or place `StepPenaltyWrapper` so that no step penalty is subtracted on steps where a delayed goal reward is already pending or being delivered after a countdown.
   - Specifically: in `DelayedRewardWrapper` (`src/delayed_reward/environments/delayed_reward.py`), once `goal_reached` triggers on step $t_g$ (which itself was a real navigation step and pays the step penalty), the subsequent $d$ countdown steps are post-goal waiting steps and should not be charged `step_penalty`.
   - Cleanest implementation: in `StepPenaltyWrapper.step(action)`, check if the goal was already reached on a *prior* step (for instance, check `self.env.get_wrapper_attr("steps_until_reward") is not None` *before* calling `self.env.step(action)`). If a goal reward was already pending before this step began, do not subtract `self.penalty`.
2. **`src/delayed_reward/results/analysis.py`**:
   - Check `_checkpoint_solved(row, config)` in `src/delayed_reward/results/analysis.py`. Note that `eval_metrics.csv` records `goal_rate`, which `_checkpoint_solved` checks first (`if row.get("goal_rate") not in (None, ""): return float(row["goal_rate"]) >= 1 - _TOLERANCE`). Ensure the fallback reward bookkeeping remains consistent and well-tested.
3. **`tests/test_fuzz_envs.py` & unit tests**:
   - Add a deterministic test where an agent reaches the goal in $k$ steps under `DelayedReward.GOAL` with `delay=d` and `step_penalty=p`: verify that the total episode return is `1.0 + subgoal_reward - k * p` regardless of `d` ($d = 0, 1, 10, 50$).
   - Ensure `test_keydoor_stack_invariants` in `tests/test_fuzz_envs.py` passes (`make check` and `make fuzz`).

## Constraints

- No `#` comments; no mocks; `make check` must pass.

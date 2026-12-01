# Ticket 04: Measure `optimal_steps` by Steps-to-Goal Rather Than Steps-to-Termination COMPLETED BY KIMI K3 4:30 PM DEC 1ST

## Research Motivation

In `GreedyEvalCallback._run_eval` (`src/delayed_reward/agents/dqn/callbacks.py`), each evaluation rollout counts `length` until `terminated` or `truncated`, and then checks:

```python
if self.optimal_steps is not None:
    all_optimal = all_optimal and reached_goal and length <= self.optimal_steps
```

When `DelayedReward.GOAL` is active with `delay = d > 0`, `DelayedRewardWrapper` withholds `terminated = True` until $d$ steps *after* the agent reaches the goal (`info["goal_reached"] == True`). Consequently:

$$\text{length} = \text{steps\_to\_goal} + d$$

Because of this, Stage B had to set `--optimal-steps 1200` (the truncation limit `max_steps`), which reduced `optimal_steps` to a mere check for non-truncation and counted a 900-step wandering episode as an "optimal solve". Worse, if an agent reaches the goal at step $1050$ when `delay = 256` and `max_steps = 1200`, the episode truncates at step 1200 during the countdown (`terminated=True, truncated=True`), which interacts poorly with step-count thresholds.

## Scope

1. **`src/delayed_reward/agents/dqn/callbacks.py`**:
   - In `GreedyEvalCallback._run_eval`, inspect `info` returned by `self.eval_env.step(int(action))`.
   - Record `goal_step`: the `length` at the step where `info.get("goal_reached")` is truthy, or where `terminated` becomes `True` if `goal_reached` was not set earlier.
   - Count the episode as having reached the goal (`reached_goal = True`) if `terminated` is `True` (note: `DelayedRewardWrapper` delivers the pending reward with `terminated = True` even if `truncated` happens during the post-goal countdown).
   - Compare `goal_step <= self.optimal_steps` (instead of total `length <= self.optimal_steps`) when checking `all_optimal`.
2. **Tests (`tests/test_time_to_optimal.py`)**:
   - Add a live test with `DelayedReward.GOAL`, `delay = 20`, and `optimal_steps = 15` on a small room where the agent reaches the goal in $\le 15$ steps (so total episode length until `terminated` is $> 20 > 15$), and verify that `GreedyEvalCallback` marks the evaluation as optimal (`eval_optimal == [True]`).

## Constraints

- Preserve existing behavior when `delay = 0` or `DelayedReward.KEY` is used (where `goal_step == length`).
- No `#` comments; no mocks; `make check` must pass.

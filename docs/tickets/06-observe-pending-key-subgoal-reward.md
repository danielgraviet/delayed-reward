# Ticket 06: Support `--observe-pending-reward` When Delaying the Key Subgoal Reward COMPLETED BY GEMINI 4 HYDROGEN 5:02 PM DEC 7TH

## Research Motivation

Currently, `EnvSpec.__post_init__` (`src/delayed_reward/config.py:108`) raises a `ValueError` if `observe_pending_reward=True` and `delayed_reward != DelayedReward.GOAL`.

However, Stage A (`DelayedReward.KEY`, implemented by `SubgoalDelayedRewardWrapper` in `src/delayed_reward/environments/subgoal_delayed_reward.py`) showed an even sharper collapse under hidden delay (`run_20261118_stageA_budget_1m`: 8/10 at `delay=0`, dropping to 4/10 with 0.0 final success rate at `delay=1`). Why? Because when the key reward is delayed by $d$ steps without a countdown in the observation, the $+0.3$ subgoal reward arrives on an arbitrary navigation step $d$ steps after pickup, aliasing identical corridor states.

Supporting `--observe-pending-reward` for `DelayedReward.KEY` as well as `DelayedReward.GOAL` allows testing whether observing the subgoal countdown fixes Stage A just as it fixed Stage B (and compares directly against `RewardAttribution.ORIGIN`).

## Scope

1. **`src/delayed_reward/environments/subgoal_delayed_reward.py`**:
   - Add a `@property def steps_until_reward(self) -> int | None:` to `SubgoalDelayedRewardWrapper` that returns `self._pending[0][0] - self._global_step` when `self._pending` is non-empty, or `None` when no subgoal reward is pending.
2. **`src/delayed_reward/environments/reward_delay.py` & `src/delayed_reward/config.py`**:
   - Remove the restriction in `RewardDelay.__post_init__` and `EnvSpec.__post_init__` that rejected `observe_countdown=True` / `observe_pending_reward=True` when `target is DelayedReward.KEY`.
3. **`src/delayed_reward/environments/factory.py`**:
   - Ensure `PendingRewardObservationWrapper` reads `steps_until_reward` from whichever wrapper has the active delayed reward (`DelayedRewardWrapper` when `target is DelayedReward.GOAL`, or `SubgoalDelayedRewardWrapper` when `target is DelayedReward.KEY`).
4. **Tests (`tests/test_fuzz_envs.py`, `tests/test_fuzz_config.py`)**:
   - Update `test_keydoor_stack_invariants` in `tests/test_fuzz_envs.py` so `observe_countdown=st.booleans()` is fuzzed for `DelayedReward.KEY` as well as `DelayedReward.GOAL`.
   - Add a direct test on `create_keydoor_dqn_env` with `RewardDelay(steps=4, target=DelayedReward.KEY, observe_countdown=True)`: verify that picking up the key sets the countdown observation columns to `(1.0, 1.0)`, `(1.0, 0.75)`, `(1.0, 0.5)`, `(1.0, 0.25)`, and then back to `(0.0, 0.0)` when the subgoal reward is delivered 4 steps later.

## Constraints

- Check existing config validation tests in `tests/` that asserted `observe_pending_reward` raised `ValueError` on `DelayedReward.KEY` (keep the check that `EnvKind.EMPTY` cannot use `DelayedReward.KEY`).
- No `#` comments; no mocks; `make check` must pass.

# Ticket 02: Match Observation Dimensions Between Hidden and Observed Countdown Runs COMPLETED BY GEMINI 4 HYDROGEN 5:00 PM DEC 1ST

## Research Motivation

In the Stage B experiments (`run_20261118_stageB_hidden` vs. `run_20261118_stageB_observed`), the two conditions solved at different rates at `delay=0` (8/10 vs. 5/10) despite using the exact same `--seed 100` and identical reward dynamics (`delay=0` pays immediately on goal contact in both conditions).

The root cause is in `src/delayed_reward/environments/factory.py`:
- When `observe_pending_reward=False`, `PendingRewardObservationWrapper` is omitted, giving observation dimension $D$.
- When `observe_pending_reward=True`, `PendingRewardObservationWrapper` appends `[pending, fraction_left]`, giving observation dimension $D + 2$.
- When Stable-Baselines3 initializes the Q-network's first layer `nn.Linear(obs_dim, 128)`, drawing $128 \times (D + 2)$ vs. $128 \times D$ random weights shifts the PyTorch RNG state. As a result, initial network weights and every subsequent exploration action diverge between `hidden` and `observed`, even at `delay=0`.

If `PendingRewardObservationWrapper` is always applied when `delayed_reward == DelayedReward.GOAL` (or appends `[0.0, 0.0]` when `observe_pending_reward=False`), both conditions share the exact same network architecture and initial weights, making `delay=0` identical across `hidden` and `observed` and enabling paired per-seed comparisons at `delay > 0`.

## Scope

1. **`src/delayed_reward/environments/observation.py`**:
   - Add an `enabled: bool = True` parameter to `PendingRewardObservationWrapper.__init__(self, env: gym.Env, *, delay: int, enabled: bool = True)`.
   - Always expand `observation_space` by 2 floats (`[0.0, 0.0]` to `[1.0, 1.0]`).
   - When `self._enabled` is `False`, `observation()` appends `np.zeros(2, dtype=np.float32)` without revealing `steps_until_reward`. When `self._enabled` is `True`, it appends `[pending, fraction_left]` as before.
2. **`src/delayed_reward/environments/factory.py`**:
   - In `create_keydoor_dqn_env`, when `delays_goal` is `True` (`reward_delay.target is DelayedReward.GOAL`), wrap with `PendingRewardObservationWrapper(env, delay=reward_delay.steps, enabled=reward_delay.observe_countdown)` so `DelayedReward.GOAL` always has a consistent observation shape whether `observe_countdown` is `True` or `False`.
   - Do the same in `create_empty_dqn_env`: wrap with `PendingRewardObservationWrapper(env, delay=delay, enabled=observe_pending_reward)`.
3. **Tests**:
   - Add a test verifying that at `delay=0`, `create_keydoor_dqn_env` with `RewardDelay(steps=0, target=DelayedReward.GOAL, observe_countdown=False)` and `RewardDelay(steps=0, target=DelayedReward.GOAL, observe_countdown=True)` have the exact same `observation_space.shape` and produce bit-for-bit identical observations and trained Q-network weights after a short `train_trial` run with the same seed.
   - Add a test verifying that at `delay > 0` with `observe_countdown=False`, the two countdown columns in the observation remain `(0.0, 0.0)` even after reaching the goal.

## Constraints

- Check all existing tests in `tests/` that inspect observation vector lengths on `create_empty_dqn_env` or `create_keydoor_dqn_env` and update expected dimensions cleanly.
- No `#` comments; no test mocks; `make check` must pass.

# Ticket 10: Eliminate Hypothesis `.example()` and `ReseedWrapper` Warnings in `make check` COMPLETED BY KIMI K3 4:30 PM DEC 1ST

## Motivation

Running `make check` currently passes 233 tests but emits 13 warnings:

1. **2 `NonInteractiveExampleWarning` warnings in `tests/test_fuzz_config.py:154`**:
   ```python
   built = [build(strategy.example()) is not None for _ in range(200)]
   ```
   Hypothesis warns against calling `strategy.example()` inside pytest runs because `.example()` is intended for interactive REPL exploration rather than deterministic test execution.
2. **11 `UserWarning` warnings from `minigrid.wrappers.ReseedWrapper`**:
   ```
   UserWarning: WARN: A seed has been passed to `ReseedWrapper.reset` which is ignored.
   ```
   Stable-Baselines3 passes `seed=self.seed` on the initial `env.reset(seed=...)` call inside `BaseAlgorithm._setup_model()`, whereas `minigrid.wrappers.ReseedWrapper.reset()` logs a `UserWarning` whenever `seed is not None`.

## Scope

1. **`src/delayed_reward/environments/layout.py` & `src/delayed_reward/environments/factory.py`**:
   - Add a small `FixedSeedWrapper(gym.Wrapper)` in `src/delayed_reward/environments/layout.py` (alongside `SeedOnceWrapper`) that resets `self.env` with its configured fixed `seed` on every `reset()` call without emitting MiniGrid's `logger.warn(...)` when an outer caller (like SB3) passes `seed=...`.
   - Use `FixedSeedWrapper(env, seed)` in `src/delayed_reward/environments/factory.py` instead of `minigrid.wrappers.ReseedWrapper(env, seeds=(seed,))`.
2. **`tests/test_fuzz_config.py`**:
   - Replace `strategy.example()` in `test_fuzzers_mostly_build_valid_configs` with `@given(st.lists(strategy, min_size=50, max_size=50))` (with `@settings(max_examples=5)`) and assert that at least 15 of the 50 generated overrides build a valid config.
3. **Verification**:
   - Run `make check` and confirm `0 warnings` in the pytest summary output.

## Constraints

- Verify that `FixedSeedWrapper` produces the exact same episode layouts as `ReseedWrapper(env, seeds=(seed,))` on every `reset()`.
- No `#` comments; no mocks; `make check` must pass with zero warnings.

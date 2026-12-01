# Ticket 01: Expose `--gamma` and Core DQN Hyperparameters on the CLI COMPLETED BY KIMI K3 4:30 PM DEC 1ST

## Research Motivation

In `docs/Meeting Notes/2026-11-19-dr-killian-1on1.md`, the primary hypothesis is that the maximum survivable reward delay $d^*$ scales with the effective discount horizon:

$$d^* \propto \frac{1}{1 - \gamma}$$

Testing this law requires sweeping $\gamma \in \{0.98, 0.99, 0.995, 0.999\}$ on Daytona (`delayed-reward-daytona`). `DQNParams.gamma` already exists in `src/delayed_reward/config.py` (default `0.995`) and is passed to Stable-Baselines3 in `src/delayed_reward/agents/dqn/model.py`, but `--gamma` is missing from `add_dqn_args()` in `src/delayed_reward/cli/dqn.py`.

## Scope

1. **`src/delayed_reward/cli/dqn.py`**:
   - In `add_dqn_args(parser)`, add:
     - `--gamma` (`type=float, default=0.995`, help explaining discount factor $\gamma \in [0, 1]$).
     - `--buffer-size` (`type=int, default=150_000`, help explaining replay buffer capacity).
     - `--target-update-interval` (`type=int, default=1_000`, help explaining target network sync period in timesteps).
   - In `dqn_config_from_args(args)`, pass `gamma=args.gamma`, `buffer_size=args.buffer_size`, and `target_update_interval=args.target_update_interval` into `DQNParams(...)`.
2. **`tests/test_fuzz_config.py`**:
   - Add `"--gamma"`, `"--buffer-size"`, and `"--target-update-interval"` to `DQN_FLAGS` so the CLI Hypothesis fuzzer tests valid and invalid values (including `nan`, `-0.1`, `1.5`, `0.99`, `0.999`).
3. **`tests/test_cli_live.py`** (or config/CLI unit test):
   - Verify that passing `--gamma 0.99 --buffer-size 5000 --target-update-interval 250` produces a `DQNTrialConfig` (and `summary.json`) recording those exact values.

## Constraints

- Do not add `#` comments in any `.py` file (use docstrings or self-explanatory names).
- Do not use mocks in tests.
- Run `make check` and confirm all checks pass.

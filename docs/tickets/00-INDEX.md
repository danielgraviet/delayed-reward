# Research & Engineering Tickets (`docs/tickets/`)

These tickets break the next phase of the **Delayed Reward** research project into small, self-contained tasks that can be handed one at a time to a coding agent.

> **Why `docs/tickets/`?**
> `tests/test_codebase_rules.py` (`test_markdown_only_in_allowed_places`) enforces that all Markdown files in the repository live in `README.md`, `AGENTS.md`, `TODO.md`, or under `docs/`. Keeping tickets in `docs/tickets/` keeps `make check` green without weakening the house rules.

## House Rules for Every Ticket

Before marking any ticket done, the agent must verify:

1. **Layer contract (`uv run lint-imports`)**:
   `protocols`, `tracking` < `results` < `environments` < `config` < `agents` < `experiments` < `sweep` < `cli`
2. **Single config definition (`src/delayed_reward/config.py`)**:
   Every new trial setting goes on `EnvSpec`, `DQNParams`, `EvalSpec`, or `DQNTrialConfig` with validation in `__post_init__`, serialization in `to_dict()`, and fuzzer coverage in `tests/test_fuzz_config.py`.
3. **No `#` comments in Python files (`tests/test_codebase_rules.py`)**:
   Only tool pragmas (`noqa`, `type: ignore`, `pyright: ignore`) may use `#`. Put explanations in docstrings and descriptive identifiers.
4. **Live tests only (`tests/test_codebase_rules.py`)**:
   `monkeypatch`, `Mock`, `MagicMock`, `patch`, `SimpleNamespace`, and `Fake*` classes are banned. Test against real Gymnasium environments and real Stable-Baselines3 models.
5. **Run `make check`**:
   Runs `ruff format --check`, `ruff check`, `pyright`, `lint-imports`, and `pytest`.

---

## Ticket Sequence & Research Roadmap

| Ticket | Title | Purpose |
|---|---|---|
| [01](01-cli-expose-gamma-and-dqn-params.md) | Expose `--gamma` and core DQN hyperparameters on the CLI | Unblocks the $\gamma$-scaling law sweeps ($\gamma \in \{0.98, 0.99, 0.995, 0.999\}$) via `delayed-reward-dqn-sweep` and `delayed-reward-daytona`. |
| [02](02-matched-observation-dimension-hidden-vs-observed.md) | Match observation dimensions between Hidden and Observed countdown runs | Fixes the RNG / weight-initialization divergence where `--observe-pending-reward` changes `obs_dim` by $+2$ and alters `delay=0` trajectories for identical seeds. |
| [03](03-freeze-step-penalty-during-goal-delay-countdown.md) | Do not charge `step_penalty` during the post-goal reward countdown | Eliminates the $-0.001 \times d$ return tax after the agent has already reached the goal. |
| [04](04-exclude-goal-delay-from-optimal-steps-check.md) | Measure `optimal_steps` by steps-to-goal rather than steps-to-termination | Allows tight `--optimal-steps` thresholds (e.g., 50 steps on the 20×6 hallway) that remain valid even when `--delay 256` adds 256 post-goal countdown steps. |
| [05](05-post-goal-waiting-mode-ablation.md) | Add `--post-goal-mode {free,frozen}` ablation to `DelayedRewardWrapper` | Separates **spatial post-goal state fan-out** (wandering around the grid during the countdown) from **pure temporal $d$-step TD bootstrapping**. |
| [06](06-observe-pending-key-subgoal-reward.md) | Support `--observe-pending-reward` when delaying the key subgoal reward | Extends `PendingRewardObservationWrapper` to `SubgoalDelayedRewardWrapper` (`--delayed-reward key`) so Stage A and Stage B can both be tested observed vs. hidden. |
| [07](07-n-step-dqn-returns.md) | Wire `--n-steps` into `DQNParams` and SB3 `DQN` / `DoubleDQN` | Enables multi-step TD returns ($n \in \{1, 3, 5, 10, 20\}$) to test whether $n$-step bootstrapping shifts the survivable delay horizon as $n / (1 - \gamma)$. |
| [08](08-cross-run-comparison-and-gamma-collapse-charts.md) | Add `delayed-reward-compare` CLI for multi-run & $\gamma$-collapse plots | Generates publication-ready multi-run comparison plots with 95% Wilson confidence intervals and normalized delay $d(1 - \gamma)$ horizon-collapse curves. |
| [09](09-experiment-sweep-gamma-scaling-and-30-trial-power.md) | Run the $\gamma$-scaling law and 30-trial transition-region sweeps on Daytona | Executes the flagship experiments from the 2026-11-19 research plan once tickets 01–04 are merged. |
| [10](10-fix-test-warnings-hypothesis-and-reseed.md) | Eliminate Hypothesis `.example()` and `ReseedWrapper` warnings in `make check` | Cleans up all 13 pytest warnings during `make check`. |

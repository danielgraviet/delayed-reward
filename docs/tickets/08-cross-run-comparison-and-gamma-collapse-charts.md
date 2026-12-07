# Ticket 08: Add `delayed-reward-compare` CLI for Multi-Run & $\gamma$-Collapse Plots COMPLETED BY GEMINI 4 HYDROGEN 4:52 PM DEC 7TH

## Research Motivation

`delayed-reward-replot` generates single-run charts (`time_to_solve.png`, `success_rate.png`, `trial_timelines.png`). However, the core research claims compare **multiple runs side-by-side**:
1. **Hidden vs. Observed countdown** (`stageB_hidden` vs. `stageB_observed`), showing the gap in solve rate and time-to-solve as delay $d$ increases, with 95% binomial confidence intervals (so we can see at a glance which gaps exceed trial noise).
2. **The $\gamma$-scaling law collapse**: plotting solve rate against raw delay $d$ in panel A and against **horizon-normalized delay** $d \cdot (1 - \gamma)$ (or $\gamma^d$) in panel B across runs with $\gamma \in \{0.98, 0.99, 0.995, 0.999\}$. If the curves collapse onto a single curve in panel B, that visually proves $d^* \propto 1 / (1 - \gamma)$.

## Scope

1. **`src/delayed_reward/results/analysis.py`**:
   - Add a pure helper `wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]` computing the 95% Wilson score binomial confidence interval for $k$ solved trials out of $n$ (handles $k=0$ and $k=n$ gracefully without collapsing to zero width).
   - Add a helper `load_run_gamma(run_dir: Path) -> float | None` that reads the first available `summary.json` under `run_dir` and returns `config.get("gamma")`.
2. **`src/delayed_reward/results/comparison_charts.py`**:
   - Note layer rules: `results` may only import from `results`, `tracking`, and `protocols` (never `config` or `environments`).
   - Implement `plot_comparison(run_dirs: Sequence[Path], *, labels: Sequence[str] | None = None, output_dir: Path) -> list[Path]` producing:
     - `compare_solve_rate.png`: Solve rate ($n_{\text{solved}} / n_{\text{trials}}$) vs. delay $d$ (on a $\text{symlog}$ or $\log_2(1 + d)$ axis) with 95% Wilson error bars/bands for each run.
     - `compare_normalized_delay.png`: Solve rate vs. normalized delay $d \cdot (1 - \gamma)$ (using each run's `gamma` from `summary.json`), to test the $1 / (1 - \gamma)$ horizon collapse.
     - `compare_time_to_solve.png`: Censored median time-to-solve vs. delay $d$ for each run.
     - `comparison.json`: Machine-readable summary of each run's `(delay, gamma, normalized_delay, n_trials, n_solved, solve_rate, wilson_low, wilson_high, median_time_to_solve)`.
3. **`src/delayed_reward/cli/compare.py` & `pyproject.toml`**:
   - Register `delayed-reward-compare = "delayed_reward.cli.compare:main"` in `pyproject.toml` under `[project.scripts]`.
   - Accept `run_dirs: list[Path]` (`nargs="+"`), `--labels` (`nargs="+"`, optional, defaults to `run_dir.name`), and `--output-dir` (`type=Path`, required).
4. **Tests**:
   - Add unit tests for `wilson_interval` (checking $0/10$, $5/10$, $10/10$ bounds) and a live test in `tests/test_cli_live.py` or `tests/test_analysis.py` running `plot_comparison` on two synthetic/small real run directories and verifying all 3 `.png` files and `comparison.json` are created.

## Constraints

- Respect `import-linter` layer contract (`delayed_reward.results` must not import from `delayed_reward.config` or above).
- No `#` comments; no mocks; `make check` must pass.

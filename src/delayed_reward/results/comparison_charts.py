"""Cross-run comparison and effective-horizon collapse charts."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter, NullLocator, PercentFormatter

from delayed_reward.results.analysis import (
    DelaySummary,
    load_run_gamma,
    load_trial_evals,
    summarize,
    wilson_interval,
)
from delayed_reward.results.learning_charts import GRID, INK, MUTED, SURFACE, _save, _style, short_count

PALETTE = ["#2a78d6", "#d95f02", "#1b9e77", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]


@dataclass(frozen=True, kw_only=True)
class RunComparison:
    """Loaded summary statistics and discount factor for one compared run."""

    label: str
    run_dir: Path
    gamma: float | None
    cap: int
    summaries: list[DelaySummary]


def _load_run(run_dir: Path, label: str) -> RunComparison:
    trials_by_delay = load_trial_evals(run_dir)
    if not trials_by_delay:
        raise ValueError(f"no greedy evaluation records found under {run_dir}")
    cap = max(trial.cap for trials in trials_by_delay.values() for trial in trials)
    return RunComparison(
        label=label,
        run_dir=run_dir,
        gamma=load_run_gamma(run_dir),
        cap=cap,
        summaries=summarize(trials_by_delay),
    )


def _comparison_payload(runs: Sequence[RunComparison]) -> dict[str, object]:
    entries = []
    for run in runs:
        delays_payload = []
        for s in run.summaries:
            lo, hi = wilson_interval(s.n_solved, s.n_trials)
            norm = None if run.gamma is None else s.delay * (1.0 - run.gamma)
            delays_payload.append(
                {
                    "delay": s.delay,
                    "gamma": run.gamma,
                    "normalized_delay": norm,
                    "n_trials": s.n_trials,
                    "n_solved": s.n_solved,
                    "solve_rate": s.n_solved / s.n_trials,
                    "wilson_low": lo,
                    "wilson_high": hi,
                    "median_time_to_solve": s.median_time_to_solve,
                }
            )
        entries.append(
            {
                "label": run.label,
                "run_dir": str(run.run_dir),
                "gamma": run.gamma,
                "delays": delays_payload,
            }
        )
    return {"runs": entries}


def _style_axes(ax: Axes, title: str, subtitle: str) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"{title}\n{subtitle}", loc="left", color=INK, fontsize=11)


def _plot_rate_series(
    ax: Axes,
    xs: np.ndarray,
    summaries: Sequence[DelaySummary],
    *,
    color: str,
    label: str,
    band_alpha: float,
) -> None:
    ys = np.array([s.n_solved / s.n_trials for s in summaries], dtype=float)
    bounds = [wilson_interval(s.n_solved, s.n_trials) for s in summaries]
    lows = np.array([b[0] for b in bounds], dtype=float)
    highs = np.array([b[1] for b in bounds], dtype=float)
    yerr = np.vstack([ys - lows, highs - ys])
    ax.errorbar(
        xs,
        ys,
        yerr=yerr,
        fmt="o-",
        color=color,
        markeredgecolor=SURFACE,
        markeredgewidth=1.0,
        linewidth=2.0,
        capsize=3,
        label=label,
        zorder=3,
    )
    ax.fill_between(xs, lows, highs, color=color, alpha=band_alpha, zorder=2)


def _plot_solve_rate_vs_delay(runs: Sequence[RunComparison], output_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    all_delays = sorted({s.delay for run in runs for s in run.summaries})
    for idx, run in enumerate(runs):
        xs = np.array([s.delay for s in run.summaries], dtype=float)
        _plot_rate_series(
            ax,
            xs,
            run.summaries,
            color=PALETTE[idx % len(PALETTE)],
            label=run.label,
            band_alpha=0.12,
        )

    ax.set_xscale("symlog", linthresh=1.0, base=2)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(all_delays, [str(d) for d in all_delays])
    ax.set_xlim(left=-0.35, right=max(max(all_delays) * 1.25, 1.0))
    ax.set_ylim(-0.04, 1.06)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Reward delay d (steps, symlog scale)")
    ax.set_ylabel("Solve rate (3 consecutive greedy evals)")
    _style_axes(
        ax,
        "Solve rate vs. reward delay",
        "Error bars and shaded bands show 95% Wilson binomial confidence intervals",
    )
    ax.legend(frameon=False, loc="best")
    return _save(fig, output_path)


def _plot_normalized_delay(runs: Sequence[RunComparison], output_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = 0
    for idx, run in enumerate(runs):
        if run.gamma is None:
            continue
        plotted += 1
        xs = np.array([s.delay * (1.0 - run.gamma) for s in run.summaries], dtype=float)
        gamma_tag = f"gamma={run.gamma:g}"
        label = run.label if gamma_tag in run.label else f"{run.label} ({gamma_tag})"
        _plot_rate_series(
            ax,
            xs,
            run.summaries,
            color=PALETTE[idx % len(PALETTE)],
            label=label,
            band_alpha=0.10,
        )

    if plotted:
        ax.axvline(1.0, color=MUTED, linestyle="--", linewidth=1.2, label="1 effective horizon: d(1 - gamma) = 1")
        ax.legend(frameon=False, loc="best")
    else:
        ax.text(0.5, 0.5, "No runs recorded gamma in summary.json", ha="center", va="center", transform=ax.transAxes)
    ax.set_ylim(-0.04, 1.06)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Horizon-normalized delay d * (1 - gamma)")
    ax.set_ylabel("Solve rate (3 consecutive greedy evals)")
    _style_axes(
        ax,
        "Effective-horizon collapse: solve rate vs. d * (1 - gamma)",
        "If d* scales as 1 / (1 - gamma), curves across discount factors collapse along x",
    )
    return _save(fig, output_path)


def _plot_time_to_solve(runs: Sequence[RunComparison], output_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    all_delays = sorted({s.delay for run in runs for s in run.summaries})
    max_cap = max(run.cap for run in runs)
    for idx, run in enumerate(runs):
        color = PALETTE[idx % len(PALETTE)]
        solved_pairs = [(s.delay, s.median_time_to_solve) for s in run.summaries if s.median_time_to_solve is not None]
        censored_delays = [s.delay for s in run.summaries if s.median_time_to_solve is None]
        if solved_pairs:
            ax.plot(
                [p[0] for p in solved_pairs],
                [p[1] for p in solved_pairs],
                "o-",
                color=color,
                markeredgecolor=SURFACE,
                markeredgewidth=1.0,
                linewidth=2.0,
                label=run.label,
                zorder=3,
            )
        if censored_delays:
            ax.scatter(
                censored_delays,
                [run.cap] * len(censored_delays),
                s=42,
                facecolor="none",
                edgecolor=color,
                linewidth=1.3,
                label=None if solved_pairs else f"{run.label} (all censored)",
                zorder=3,
            )

    ax.axhline(max_cap, color=MUTED, linestyle=":", linewidth=1.0)
    ax.set_xscale("symlog", linthresh=1.0, base=2)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(all_delays, [str(d) for d in all_delays])
    ax.set_xlim(left=-0.35, right=max(max(all_delays) * 1.25, 1.0))
    ax.set_ylim(0, max_cap * 1.08)
    ax.yaxis.set_major_formatter(FuncFormatter(short_count))
    ax.set_xlabel("Reward delay d (steps, symlog scale)")
    ax.set_ylabel("Censored median timesteps to solve")
    _style_axes(
        ax,
        "Median time to solve vs. reward delay",
        "Solid points = censored median when >= half solved · hollow points at cap = < half solved",
    )
    ax.legend(frameon=False, loc="best")
    return _save(fig, output_path)


def plot_comparison(
    run_dirs: Sequence[Path],
    *,
    labels: Sequence[str] | None = None,
    output_dir: Path,
) -> list[Path]:
    """Generate multi-run comparison plots, horizon-collapse chart, and ``comparison.json``."""
    if not run_dirs:
        raise ValueError("run_dirs must not be empty")
    if labels is not None and len(labels) != len(run_dirs):
        raise ValueError(f"labels length ({len(labels)}) must match run_dirs length ({len(run_dirs)})")
    resolved_labels = [path.name for path in run_dirs] if labels is None else list(labels)
    runs = [_load_run(path, label) for path, label in zip(run_dirs, resolved_labels, strict=True)]

    _style()
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_json = output_dir / "comparison.json"
    comparison_json.write_text(json.dumps(_comparison_payload(runs), indent=2) + "\n")
    return [
        _plot_solve_rate_vs_delay(runs, output_dir / "compare_solve_rate.png"),
        _plot_normalized_delay(runs, output_dir / "compare_normalized_delay.png"),
        _plot_time_to_solve(runs, output_dir / "compare_time_to_solve.png"),
        comparison_json,
    ]

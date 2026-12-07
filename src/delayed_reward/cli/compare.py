"""Generate multi-run comparison and effective-horizon collapse charts."""

from __future__ import annotations

import argparse
from pathlib import Path

from delayed_reward.results.comparison_charts import plot_comparison


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+", help="Run directories to compare")
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="Display labels matching run_dirs in order (defaults to each directory name)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write comparison charts and comparison.json",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    for run_dir in args.run_dirs:
        if not run_dir.is_dir():
            raise SystemExit(f"not a directory: {run_dir}")
    if args.labels is not None and len(args.labels) != len(args.run_dirs):
        raise SystemExit(f"--labels count ({len(args.labels)}) must match run_dirs count ({len(args.run_dirs)})")
    try:
        written = plot_comparison(args.run_dirs, labels=args.labels, output_dir=args.output_dir)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    for path in written:
        print(f"COMPARE {path.resolve()}", flush=True)


if __name__ == "__main__":
    main()

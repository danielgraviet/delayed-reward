# Daytona CPU sweep runbook

The DQN workload (128×128 MLP, batch 64) is bound by env stepping on the CPU,
so trials run on Daytona CPU sandboxes. Each pending `(delay, trial)` gets its
own sandbox. Finished `trial_N/` folders (plus `daytona.log`) are downloaded
into a local `results/run_*` directory, which uses the same layout and resume
rules as `delayed-reward-dqn-sweep`.

Only DQN sweeps (`delayed-reward-daytona`) have a Daytona launcher; tabular
`delayed-reward-sweep` runs are short enough to run locally.

## Setup

```sh
uv sync --group cloud
set -a; source .env; set +a                                  # exports DAYTONA_API_KEY
uv run --group cloud delayed-reward-daytona-snapshot         # build CPU snapshot (~minutes, once)
```

The launcher does not read `.env` itself, so export `DAYTONA_API_KEY` (or source
`.env`) in your shell before running `delayed-reward-daytona` or
`delayed-reward-daytona-snapshot`.

The snapshot holds Python 3.13, CPU-only torch, and the exact versions from
`uv.lock` (no CUDA wheels). Its name embeds a hash of the locked dependencies
and resources (`delayed-reward-cpu-<cpu>c<memory>g-<hash>`), so changing
`uv.lock` or `--cpu`/`--memory`/`--disk` builds a new snapshot automatically.
Project source is **not** baked in—each sandbox receives a tarball of
`src/delayed_reward` and `pyproject.toml` at launch, so code edits take effect
without a rebuild. Use `--rebuild` on `delayed-reward-daytona-snapshot` to force
a rebuild.

## Running a sweep

```sh
uv run --group cloud delayed-reward-daytona \
  --env-kind keydoor --env-id MiniGrid-DoorKey-Hallway-20x6-v0 \
  --delay 0 1 2 4 8 16 32 64 128 256 --trials 10 \
  --step-penalty 0.001 --wandb --max-sandboxes 30
```

- **Flag forwarding:** all `delayed-reward-dqn-sweep` flags are forwarded. The
  launcher sets `--run-dir`, `--delay`, `--trial-ids`, `--workers`, and
  `--results-dir` per sandbox.
- **Resume:** pass `--run-dir results/run_X`. Trials with a matching
  `summary.json` are skipped, and settings mismatches are refused.
- **Sizing and quota:** `--cpu/--memory/--disk` select the snapshot (default
  2 vCPU / 4 GiB / 10 GiB; default `--max-sandboxes 40`). Keep
  `max-sandboxes × cpu` within your Daytona org vCPU quota. On a 2-vCPU
  sandbox, 1M-step hallway trials typically take ~14–20 min (or ~2.5–13 min when
  early-stopped with `--stop-on-sustained`).
- **W&B:** forwards `WANDB_API_KEY` from the environment or `~/.netrc` for
  `WANDB_BASE_URL` (default `https://api.forge.coreweave.com`), along with
  `WANDB_ENTITY` and `WANDB_PROJECT` if set.
- **Dry run and spot:** `--dry-run` prints the plan without creating sandboxes.
  `--spot` uses preemptible sandboxes; infra errors and evictions retry from
  scratch up to `--retries` times (default 2).

## Safety and troubleshooting

- **Lifetime caps:** sandboxes have auto-stop disabled (training produces no
  interactive activity) and a hard `--ttl-hours` cap (default 24) so nothing
  bills indefinitely.
- **Cancellation and cleanup:** Ctrl-C (or `SIGTERM`/`SIGHUP`) cancels pending
  trials and deletes every live sandbox (deletes run asynchronously and finish
  ~20 s later). Note that `uv run` does not forward a `kill -INT` sent to the
  `uv` parent process; send signals to the Python child or use terminal Ctrl-C.
  To remove any stray sandboxes left behind by a crash, run:
  ```sh
  uv run --group cloud delayed-reward-daytona --cleanup
  ```
  This deletes all sandboxes labelled `app=delayed-reward`.
- **Failed trials:** training failures are not retried; their logs are saved to
  `RUN_DIR/_daytona_logs/delay_<d>_trial_<t>.log`. Pass `--keep-failed` to leave
  failed sandboxes running for inspection (delete them with `--cleanup`
  afterwards).
- **Machine consistency:** sandboxes record `device: cpu` in each
  `summary.json`. Keep a run directory to one machine type so timings stay
  comparable.

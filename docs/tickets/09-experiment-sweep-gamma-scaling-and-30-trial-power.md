# Ticket 09: Run the $\gamma$-Scaling Law and 30-Trial Transition-Region Sweeps on Daytona

## Research Motivation

Once Tickets 01–04 (and optionally 08) are complete, execute the two primary empirical studies outlined in `docs/Meeting Notes/2026-11-19-dr-killian-1on1.md` on Daytona CPU sandboxes (`delayed-reward-daytona`).

## Prerequisites

- Ticket 01 (`--gamma` exposed on CLI)
- Ticket 02 (matched observation dimensions for `hidden` vs. `observed`)
- Ticket 03 (`step_penalty` frozen during post-goal countdown)
- Ticket 04 (`optimal_steps` measured by steps-to-goal)
- `.env` configured with `DAYTONA_API_KEY` (and `WANDB_API_KEY` if logging to W&B).

---

## Experiment A: Testing the Effective-Horizon Law $d^* \propto \frac{1}{1 - \gamma}$

Run the **Observed** countdown hallway task across three discount factors ($\gamma \in \{0.98, 0.99, 0.995, 0.999\}$) with delays spanning $0.25\times$ to $2\times$ each $\gamma$'s effective horizon $H_{\text{eff}} = \frac{1}{1 - \gamma}$:

| $\gamma$ | $H_{\text{eff}} = \frac{1}{1-\gamma}$ | Delays to sweep | Run directory |
|---|---|---|---|
| `0.98` | 50 steps | `0 16 32 48 64 96 128` | `results/run_gamma_098_observed` |
| `0.99` | 100 steps | `0 32 64 96 128 192 256` | `results/run_gamma_099_observed` |
| `0.995` | 200 steps | `0 64 128 192 256 384` | `results/run_gamma_0995_observed` |
| `0.999` | 1000 steps | `0 64 128 256 384 512` | `results/run_gamma_0999_observed` |

### Commands (15 trials per cell)

```sh
set -a; source .env; set +a

for spec in \
  "0.98:results/run_gamma_098_observed:0 16 32 48 64 96 128" \
  "0.99:results/run_gamma_099_observed:0 32 64 96 128 192 256" \
  "0.995:results/run_gamma_0995_observed:0 64 128 192 256 384" \
  "0.999:results/run_gamma_0999_observed:0 64 128 256 384 512"
do
  IFS=":" read -r gamma run_dir delays <<< "$spec"
  mkdir -p "$run_dir"
  uv run --group cloud delayed-reward-daytona \
    --run-dir "$run_dir" \
    --env-kind keydoor \
    --env-id MiniGrid-DoorKey-Hallway-20x6-v0 \
    --delayed-reward goal \
    --observe-pending-reward \
    --subgoal-reward 0.0 \
    --step-penalty 0.001 \
    --gamma "$gamma" \
    --delay $delays \
    --trials 15 \
    --timesteps 1000000 \
    --schedule-timesteps 500000 \
    --seed 100 \
    --optimal-steps 100 \
    --sustain-evals 3 \
    --stop-on-sustained \
    --wandb \
    --max-sandboxes 40
done
```

---

## Experiment B: 30-Trial High-Power Sweep Across the Transition Region

To pin down the inflection point between `hidden` and `observed` at $\gamma = 0.995$ with tight binomial confidence intervals ($\text{SE} \le \pm 9\%$):

- **Delays**: `0 64 128 192 256 384`
- **Trials**: `30` (`--seed 100`)
- **Conditions**:
  1. `results/run_stageB_30t_observed` (`--observe-pending-reward`)
  2. `results/run_stageB_30t_hidden` (without `--observe-pending-reward`)

> **Tip**: Because `--run-dir` skips completed trials whose `summary.json` matches the requested config, `run_gamma_0995_observed` from Experiment A (which runs trials `0..14` on delays `0 64 128 192 256 384`) can be copied or resumed directly with `--trials 30` to run only the remaining 15 trials (`15..29`)!

---

## Deliverable

1. Run `uv run delayed-reward-inspect` on each finished run directory.
2. Run `uv run delayed-reward-compare` (from Ticket 08) to generate `compare_solve_rate.png` and `compare_normalized_delay.png`.
3. Write a concise summary of the results in `docs/Meeting Notes/` and update the Linear issue.

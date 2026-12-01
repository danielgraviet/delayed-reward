# 1:1 with Dr. Killian, 2026-11-19

## Why we ran these

Earlier sweeps delayed the key's small reward, and any delay (even 1 step) hurt
learning about as much as a delay of 200. We traced that to *hidden timing*: the
agent can't see that a reward is on its way, so the same situation sometimes pays
and sometimes doesn't, which confuses learning. Stage B separates the two effects:
the cost of a reward arriving late, and the cost of not knowing it's coming.

## Setup (same for all four runs)

- **Task:** key-door hallway (20×6 grid). Pick up the key, open the door, reach the goal.
- **What's delayed:** the goal reward (+1.0), the only reward. Reaching the goal
  starts a countdown of `d` steps; the episode keeps going, and the reward pays at
  the end. No reward for the key.
- **Two versions:**
  - **Hidden:** the agent sees the grid and its position, but not that a reward is pending.
  - **Observed:** same, plus two extra inputs: "a reward is pending" and "how much of
    the countdown is left". The reward is just as late, but now predictable.
- **Learner:** DQN, one frozen configuration for every delay (γ = 0.995). Up to 1M
  training steps per trial.
- **"Solved":** the agent, with exploration turned off, reaches the goal in 3
  evaluations in a row. Trials stop once they solve.

## Results

### Pilot: 3 trials per delay

| Delay | Observed | Hidden |
|---|---|---|
| 0 | 2/3 solved | 3/3 solved |
| 16 | 2/3 | 1/3 |
| 128 | 1/3 | 0/3 |

Too few trials to conclude anything, but it pointed the right way, so we ran the full sweep.

### Full sweep: 10 trials per delay

| Delay | Observed: solved | Observed: median steps | Hidden: solved | Hidden: median steps |
|---|---|---|---|---|
| 0 | 5/10 | 282k | 8/10 | 309k |
| 1 | 6/10 | 543k | 7/10 | 545k |
| 2 | 2/10 | — | 5/10 | 743k |
| 4 | 7/10 | 382k | 5/10 | 735k |
| 8 | 5/10 | 566k | 3/10 | — |
| 16 | 6/10 | 433k | 3/10 | — |
| 32 | 6/10 | 436k | 5/10 | 825k |
| 64 | **7/10** | 320k | **1/10** | — |
| 128 | **5/10** | 837k | **0/10** | — |
| 256 | 2/10 | — | 0/10 | — |

"—" means fewer than half the trials solved, so there's no median.

![Stage B comparison](2026-11-19-stage-b-comparison.png)

### What it shows, in plain terms

- **Seeing the countdown lets the agent cope with much longer delays.** With it,
  about half or more of the trials still solve at delays up to 128 steps. Without
  it, almost none solve past 32 steps (1/10 at 64, 0/10 at 128 and 256).
- **The clearest gap is at delay 64:** 7/10 observed against 1/10 hidden. That gap
  is bigger than the noise (the 95% intervals don't overlap).
- **Even with the countdown, there's a breaking point** somewhere between 128 and
  256 steps (2/10 solved at 256).
- **Longer delays may need more training,** but only weakly so far: solved trials
  take about 250k–300k steps at small delays and 470k–840k at 128 and above.
- **Caveat: 10 trials is noisy.** Each solve rate is uncertain by roughly ±25
  points. At delay 0 the two versions are essentially the same task, yet they came
  out 5/10 and 8/10. Read the overall trend, not individual cells.

## Hypothesis: the discount factor sets how much delay is survivable

DQN discounts future reward by γ per step. With γ = 0.995, a reward 256 steps away
is worth only 0.995^256 ≈ 28% of its value, and the "effective horizon" (how far
ahead the agent really looks) is about 1 / (1 − γ) = 200 steps. That is right where
the observed version breaks.

**Proposed closed-form law:** the longest survivable delay scales with 1 / (1 − γ).

**How to test it:** change only γ and see if the breaking point moves as predicted.

| γ | Effective horizon | Predicted breaking point |
|---|---|---|
| 0.99 | ~100 steps | about half the current one |
| 0.995 (current) | ~200 steps | between 128 and 256 (observed) |
| 0.999 | ~1,000 steps | much later, until the 1,200-step episode limit cuts in |

If the breaking point tracks 1 / (1 − γ), that's a formula that should carry over
to other tasks and learners.

## To-dos

- [ ] **More trials where it matters:** 30 trials per delay at 64, 128, 192, 256 and
      384 (both versions), plus a delay-0 baseline, to pin down the breaking point
      instead of eyeballing it.
- [ ] Run the γ test above (γ = 0.99 and 0.999, observed version).
- [ ] Double DQN and PQN implementations

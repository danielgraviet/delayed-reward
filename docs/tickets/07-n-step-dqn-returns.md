# Ticket 07: Wire `--n-steps` into `DQNParams` and SB3 `DQN` / `DoubleDQN` COMPLETED BY GEMINI 4 HYDROGEN 5:05 PM DEC 7TH

## Research Motivation

In 1-step DQN (`n_steps=1`), a reward delayed by $d$ steps must be backed up one step at a time across $d$ distinct countdown transitions. With $n$-step returns ($n > 1$), the TD target sums the actual discounted rewards over $n$ steps and bootstraps from $s_{t+n}$:

$$Y_t^{(n)} = \sum_{k=0}^{n-1} \gamma^k r_{t+k} + \gamma^n Q_{\text{target}}(s_{t+n}, a^*)$$

Testing $n \in \{1, 4, 8, 16, 32\}$ directly answers whether multi-step bootstrapping shifts the breaking-point delay $d^*$ linearly ($d^* \propto \frac{n}{1 - \gamma}$).

The installed Stable-Baselines3 (`2.9.0`) natively supports `n_steps: int = 1` in `DQN.__init__` (using `NStepReplayBuffer`), and `DoubleDQN.train()` in `src/delayed_reward/agents/dqn/double_dqn.py:38` already uses `replay_data.discounts` from `NStepReplayBuffer`!

## Scope

1. **`src/delayed_reward/config.py`**:
   - Add `n_steps: int = 1` to `DQNParams`, validated with `_at_least("n_steps", self.n_steps, 1)` in `DQNParams.__post_init__`.
   - In `DQNTrialConfig.__post_init__`, validate that if `self.reward_attribution is RewardAttribution.ORIGIN`, `self.params.n_steps == 1` (because `EpisodeMetricsCallback._move_delayed_rewards_to_origin` indexes 1-step `ReplayBuffer` slots directly, whereas `NStepReplayBuffer` buffers transitions over $n$ steps before insertion). Raise a descriptive `ValueError` if `reward_attribution == ORIGIN` and `n_steps > 1`.
   - Add `"n_steps": params.n_steps` to `DQNTrialConfig.to_dict()`.
2. **`src/delayed_reward/agents/dqn/model.py`**:
   - Pass `n_steps=params.n_steps` into `algorithm(...)` inside `build_model(config, env)`.
3. **`src/delayed_reward/cli/dqn.py`**:
   - Add `--n-steps` (`type=int, default=1`, help explaining multi-step TD return horizon) to `add_dqn_args` and pass `n_steps=args.n_steps` into `DQNParams` in `dqn_config_from_args`.
4. **Tests**:
   - Add `"params.n_steps"` and `"--n-steps"` to `tests/test_fuzz_config.py`.
   - In `tests/test_double_dqn.py` (or a new test in `tests/`), run a live training trial with `n_steps=4` for both `double_dqn=False` and `double_dqn=True` and verify `model.n_steps == 4`, `replay_data.discounts` works cleanly, and `summary.json` records `"n_steps": 4`.

## Constraints

- Check if any existing tests compare `DQNTrialConfig.to_dict()` keys literally and update them to include `"n_steps"`.
- No `#` comments; no mocks; `make check` must pass.

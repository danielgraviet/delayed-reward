# Ticket 05: Add `--post-goal-mode {free,frozen}` Ablation to `DelayedRewardWrapper` COMPLETED BY GEMINI 4 HYDROGEN 4:58 PM DEC 7TH

## Research Motivation

In `DelayedRewardWrapper` (`src/delayed_reward/environments/delayed_reward.py`), after the agent reaches the goal at step $t_g$, the episode continues for $d$ steps while the agent keeps executing actions in the environment (`"free"` mode).

Under $\epsilon$-greedy exploration ($\epsilon \ge 0.05$), the agent wanders around the right-hand room (or back through the open door) during those $d$ countdown steps. This introduces a major spatial confound on top of temporal delay:
- In **Observed** mode, the Q-network must learn $Q(\text{grid}, x, y, \text{dir}, \text{pending}=1, k/d, a) \approx \gamma^k$ across *every pose* $(x, y, \text{dir})$ the agent might wander into during the countdown.
- In **Hidden** mode, wandering off the goal tile mixes post-goal transitions with pre-goal navigation states in the same room.

Adding a `"frozen"` post-goal waiting mode—where once the goal is reached, the agent remains locked on the goal tile (its action is a physical no-op while the countdown ticks down by 1 each step)—allows a clean two-factor ablation:
1. **`free` vs. `frozen` (Observed)**: Does Observed DQN break at $d \in [128, 256]$ because of 1-step TD bootstrapping depth / $\gamma^d$, or because post-goal spatial exploration fans the countdown out across too many `(pose, fraction_left)` combinations?
2. **`free` vs. `frozen` (Hidden)**: If the agent is held on the goal square during the countdown (a state never visited *before* reaching the goal), can Hidden DQN solve long delays because standing on the goal square itself acts as an implicit "pending reward" indicator?

## Scope

1. **`src/delayed_reward/environments/reward_delay.py` & `delayed_reward.py`**:
   - Define `class PostGoalMode(StrEnum): FREE = "free"; FROZEN = "frozen"`.
   - Add `post_goal_mode: PostGoalMode = PostGoalMode.FREE` to `RewardDelay` and `DelayedRewardWrapper`.
   - In `DelayedRewardWrapper`:
     - Save the observation `self._goal_obs` when `goal_reached` first triggers (while `self._steps_remaining is not None`).
     - When `self.post_goal_mode is PostGoalMode.FROZEN` and `self._steps_remaining is not None`, do not step the inner `self.env` (or ignore spatial movement by keeping the inner env at the goal state while incrementing a post-goal step counter towards `max_steps` truncation); decrement `self._steps_remaining` by 1 and return `self._goal_obs`.
     - Ensure truncation still triggers if total episode steps (pre-goal steps + frozen countdown steps) reaches the inner env's `max_steps`.
2. **`src/delayed_reward/config.py`**:
   - Add `post_goal_mode: PostGoalMode = PostGoalMode.FREE` to `EnvSpec`, validate/coerce in `__post_init__`, pass to `RewardDelay`, and record `"post_goal_mode": env.post_goal_mode.value` in `DQNTrialConfig.to_dict()`.
3. **`src/delayed_reward/cli/dqn.py`**:
   - Add `--post-goal-mode` (`type=PostGoalMode, choices=list(PostGoalMode), default=PostGoalMode.FREE`) to `add_dqn_args` and wire into `dqn_config_from_args`.
4. **Tests (`tests/test_fuzz_envs.py`, `tests/test_fuzz_config.py`)**:
   - Add `post_goal_mode` to the Hypothesis fuzzers in both `test_fuzz_config.py` and `test_fuzz_envs.py`.
   - Write a deterministic test verifying that in `PostGoalMode.FROZEN`, once the agent steps onto the goal, `minigrid_env(env).agent_pos` and `agent_dir` remain unchanged for all $d$ countdown steps until the reward is delivered and `terminated=True`.

## Constraints

- Maintain the layer order (`environments` defines `PostGoalMode`; `config` imports it from `environments.reward_delay`).
- No `#` comments; no mocks; `make check` must pass.

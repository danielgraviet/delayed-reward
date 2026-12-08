"""Double DQN target and its training wiring."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import torch as th
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import NStepReplayBuffer

from delayed_reward.agents.dqn.double_dqn import DoubleDQN, double_dqn_next_q
from delayed_reward.config import DQNParams, DQNTrialConfig, EnvKind, EnvSpec, EvalSpec, RewardAttribution
from delayed_reward.environments.registry import HALLWAY_KEYDOOR_ENV_ID
from delayed_reward.experiments.dqn import train_trial


def test_online_net_picks_and_target_net_scores():
    """Row 0: online picks action 1, target prefers 0, so the target is 2 (plain DQN would take 5).

    The Double DQN target is never larger than the plain-DQN target.
    """
    q_online = th.tensor([[0.0, 1.0, -1.0], [3.0, 0.0, 0.0]])
    q_target = th.tensor([[5.0, 2.0, 0.0], [4.0, 9.0, 1.0]])
    assert double_dqn_next_q(q_online, q_target).tolist() == [[2.0], [4.0]]
    assert (double_dqn_next_q(q_online, q_target) <= q_target.max(dim=1, keepdim=True).values).all()


def test_masked_actions_are_never_chosen():
    """A masked action carries the policy's -1e8 in both nets, so it can't be the online argmax."""
    q_online = th.tensor([[-1.0e8, 0.5, 0.1]])
    q_target = th.tensor([[-1.0e8, 0.3, 7.0]])
    assert double_dqn_next_q(q_online, q_target).item() == pytest.approx(0.3)


def test_train_trial_uses_and_records_double_dqn():
    trial_dir = Path(tempfile.mkdtemp())
    config = DQNTrialConfig(
        env=EnvSpec(kind=EnvKind.KEYDOOR, env_id=HALLWAY_KEYDOOR_ENV_ID, step_penalty=0.001),
        total_timesteps=2_000,
        params=DQNParams(double_dqn=True),
        eval=EvalSpec(every_episodes=None),
    )
    train_trial(config, trial_dir)
    config = json.loads((trial_dir / "summary.json").read_text())["config"]
    assert config["double_dqn"] is True
    assert isinstance(DoubleDQN.load(trial_dir / "model"), DoubleDQN)


@pytest.mark.parametrize("double_dqn", [False, True])
def test_train_trial_supports_n_step_returns(double_dqn: bool, tmp_path: Path) -> None:
    """Both DQN and DoubleDQN train cleanly with n_steps=4 and NStepReplayBuffer."""
    config = DQNTrialConfig(
        env=EnvSpec(kind=EnvKind.KEYDOOR, env_id=HALLWAY_KEYDOOR_ENV_ID, max_steps=40, step_penalty=0.001),
        total_timesteps=120,
        params=DQNParams(double_dqn=double_dqn, n_steps=4, learning_starts=40, batch_size=16),
        eval=EvalSpec(every_episodes=None),
    )
    train_trial(config, tmp_path)
    saved = json.loads((tmp_path / "summary.json").read_text())["config"]
    assert saved["n_steps"] == 4
    loader = DoubleDQN if double_dqn else DQN
    model = loader.load(tmp_path / "model")
    assert model.n_steps == 4
    assert isinstance(model.replay_buffer, NStepReplayBuffer)


def test_origin_attribution_rejects_multi_step_returns() -> None:
    with pytest.raises(ValueError, match="n_steps"):
        DQNParams(n_steps=0)
    with pytest.raises(ValueError, match="origin"):
        DQNTrialConfig(
            env=EnvSpec(kind=EnvKind.KEYDOOR),
            total_timesteps=1_000,
            params=DQNParams(n_steps=4),
            reward_attribution=RewardAttribution.ORIGIN,
        )

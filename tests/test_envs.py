"""The environment factory and the real LunarLander-v3 game."""

from __future__ import annotations

import numpy as np
import pytest
from stable_baselines3.common.monitor import Monitor

from rocket_lander.config import build_config
from rocket_lander.envs import apply_reward_wrappers, make_env
from rocket_lander.outcomes import OutcomeWrapper
from rocket_lander.wrappers import HoverBonusWrapper, ProgressRewardWrapper, TimePenaltyWrapper

from conftest import UPRIGHT_SLOW, ScriptedEnv


def wrapper_chain(env):
    chain = []
    while hasattr(env, "env"):
        chain.append(type(env))
        env = env.env
    return chain


@pytest.mark.parametrize(
    "preset, expected",
    [
        ("default", []),
        ("time_penalty", [TimePenaltyWrapper]),
        ("hover_hack", [HoverBonusWrapper]),
        ("progress_only", [ProgressRewardWrapper]),
        ("fixed", [TimePenaltyWrapper, ProgressRewardWrapper]),
    ],
)
def test_presets_build_the_same_wrappers_as_the_original_modes(preset, expected):
    env = apply_reward_wrappers(ScriptedEnv([UPRIGHT_SLOW]), build_config(preset).reward)
    assert wrapper_chain(env) == expected


def test_reward_wrappers_receive_the_preset_values():
    cfg = build_config("fixed", {"reward.time_penalty.penalty": 0.2, "reward.upright.max_tilt": 0.1})
    env = apply_reward_wrappers(ScriptedEnv([UPRIGHT_SLOW]), cfg.reward)
    assert env.penalty == 0.2
    assert env.env.max_tilt == 0.1


def test_monitor_sits_inside_the_shaping_so_it_logs_the_true_score():
    env = make_env(build_config("fixed"))
    chain = wrapper_chain(env)
    assert chain.index(TimePenaltyWrapper) < chain.index(Monitor) < chain.index(OutcomeWrapper)


def test_unshaped_env_has_no_reward_wrappers():
    chain = wrapper_chain(make_env(build_config("hover_hack"), shaped=False))
    assert not {TimePenaltyWrapper, HoverBonusWrapper, ProgressRewardWrapper} & set(chain)


@pytest.mark.parametrize("preset", ["default", "time_penalty", "hover_hack", "progress_only", "fixed"])
def test_real_game_runs_every_preset_and_reports_an_outcome(preset):
    env = make_env(build_config(preset))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (8,) and env.action_space.n == 4
    rng = np.random.default_rng(0)
    for _ in range(2000):
        obs, _, terminated, truncated, info = env.step(int(rng.integers(4)))
        if terminated or truncated:
            assert "outcome" in info
            break
    else:
        pytest.fail("a random agent should end an episode within 2000 frames")
    env.close()


def test_real_game_is_seeded(cfg):
    a, _ = make_env(cfg).reset(seed=123)
    b, _ = make_env(cfg).reset(seed=123)
    assert (a == b).all()


def test_default_config_targets_v3(cfg):
    # Old tutorials say LunarLander-v2; current Gymnasium only has v3.
    assert cfg.env.id == "LunarLander-v3"

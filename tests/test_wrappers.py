"""Unit tests for the reward-shaping wrappers (no physics needed)."""

from __future__ import annotations

import numpy as np
import pytest

from rocket_lander.wrappers import (
    HoverBonusWrapper,
    ProgressRewardWrapper,
    TimePenaltyWrapper,
    is_upright_and_slow,
)

from conftest import TUMBLING, UPRIGHT_SLOW, ScriptedEnv, lander_obs


def run(env, n_steps):
    env.reset(seed=0)
    out = []
    for _ in range(n_steps):
        _, reward, terminated, truncated, info = env.step(0)
        out.append((reward, info))
        if terminated or truncated:
            break
    return out


# --- is_upright_and_slow ----------------------------------------------------


def test_upright_and_slow_true_for_calm_lander():
    assert is_upright_and_slow(np.array(UPRIGHT_SLOW), max_tilt=0.2, max_speed=0.3)


@pytest.mark.parametrize(
    "obs",
    [
        lander_obs(angle=0.5),  # tilted
        lander_obs(angle=-0.5),  # tilted the other way
        lander_obs(vx=0.4),  # drifting sideways
        lander_obs(vy=-0.4),  # falling
        lander_obs(vx=0.25, vy=0.25),  # each slow, but combined speed is not
    ],
)
def test_upright_and_slow_false(obs):
    assert not is_upright_and_slow(np.array(obs), max_tilt=0.2, max_speed=0.3)


# --- TimePenaltyWrapper -----------------------------------------------------


def test_time_penalty_subtracts_exactly_the_penalty():
    env = TimePenaltyWrapper(ScriptedEnv([UPRIGHT_SLOW] * 5, base_reward=2.5), penalty=0.05)
    for reward, info in run(env, 4):
        assert reward == pytest.approx(2.5 - 0.05)
        assert info["env_reward"] == pytest.approx(2.5)


def test_time_penalty_rejects_negative():
    with pytest.raises(ValueError):
        TimePenaltyWrapper(ScriptedEnv([UPRIGHT_SLOW]), penalty=-1.0)


# --- HoverBonusWrapper (the deliberate bug) ---------------------------------


def test_hover_bonus_pays_only_when_upright_and_slow():
    obs = [UPRIGHT_SLOW, UPRIGHT_SLOW, TUMBLING, UPRIGHT_SLOW, TUMBLING]
    env = HoverBonusWrapper(ScriptedEnv(obs), bonus=1.0)
    rewards = [r for r, _ in run(env, 4)]
    # step t returns obs[t]
    assert rewards == [1.0, 0.0, 1.0, 0.0]


def test_hover_bonus_accumulates_while_hovering():
    """The bug in one line: a lander that just hangs there earns +1 every frame."""
    env = HoverBonusWrapper(ScriptedEnv([UPRIGHT_SLOW] * 1001), bonus=1.0)
    total = sum(r for r, _ in run(env, 1000))
    assert total == pytest.approx(1000.0)


# --- ProgressRewardWrapper (the fix) ----------------------------------------


def test_progress_reward_is_near_zero_while_state_does_not_change():
    env = ProgressRewardWrapper(ScriptedEnv([UPRIGHT_SLOW] * 1001), gamma=0.999)
    total = sum(r for r, _ in run(env, 1000))
    # Each frame pays gamma*1 - 1 = -0.001, so hovering never pays.
    assert total == pytest.approx(-1.0, abs=1e-6)
    assert total <= 0.0


def test_progress_reward_pays_once_for_improvement():
    obs = [TUMBLING, UPRIGHT_SLOW, UPRIGHT_SLOW, UPRIGHT_SLOW]
    env = ProgressRewardWrapper(ScriptedEnv(obs), gamma=1.0)
    rewards = [r for r, _ in run(env, 3)]
    assert rewards == pytest.approx([1.0, 0.0, 0.0])


def test_progress_reward_charges_for_getting_worse():
    obs = [UPRIGHT_SLOW, TUMBLING, TUMBLING]
    env = ProgressRewardWrapper(ScriptedEnv(obs), gamma=1.0)
    rewards = [r for r, _ in run(env, 2)]
    assert rewards == pytest.approx([-1.0, 0.0])


def test_progress_reward_telescopes_over_an_episode():
    """With gamma=1 the shaping over a full episode is phi(end) - phi(start)."""
    rng = np.random.default_rng(0)
    obs = [UPRIGHT_SLOW if rng.random() < 0.5 else TUMBLING for _ in range(200)]
    obs[0] = TUMBLING
    env = ProgressRewardWrapper(ScriptedEnv(obs, terminate_at=150), gamma=1.0)
    total = sum(r for r, _ in run(env, 1000))
    # Terminal potential is 0 and the start was tumbling (0): net shaping is 0.
    assert total == pytest.approx(0.0)


# --- shared behaviour -------------------------------------------------------


@pytest.mark.parametrize(
    "wrap",
    [
        lambda e: TimePenaltyWrapper(e, penalty=0.1),
        lambda e: HoverBonusWrapper(e, bonus=1.0),
        lambda e: ProgressRewardWrapper(e),
        lambda e: TimePenaltyWrapper(ProgressRewardWrapper(e), penalty=0.1),
    ],
)
def test_env_reward_is_untouched_game_reward(wrap):
    env = wrap(ScriptedEnv([TUMBLING, UPRIGHT_SLOW, UPRIGHT_SLOW], base_reward=-3.0))
    for _, info in run(env, 2):
        assert info["env_reward"] == pytest.approx(-3.0)

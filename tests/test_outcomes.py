"""Episode outcomes are read from the simulator and agree with the game's own reward."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from rocket_lander.config import build_config
from rocket_lander.envs import make_env
from rocket_lander.outcomes import Outcome, classify


def fake_game(awake=True, game_over=False, x=10.0, legs=(True, True)):
    return SimpleNamespace(
        lander=SimpleNamespace(awake=awake, position=SimpleNamespace(x=x)),
        legs=[SimpleNamespace(ground_contact=c) for c in legs],
        game_over=game_over,
        helipad_x1=8.0,
        helipad_x2=12.0,
    )


@pytest.mark.parametrize(
    "game, terminated, truncated, expected",
    [
        (fake_game(), False, False, None),
        (fake_game(), False, True, Outcome.TIMEOUT),
        (fake_game(awake=False), True, False, Outcome.LANDED_ON_PAD),
        (fake_game(awake=False, x=3.0), True, False, Outcome.LANDED_OFF_PAD),
        (fake_game(awake=False, legs=(True, False)), True, False, Outcome.LANDED_OFF_PAD),
        (fake_game(game_over=True), True, False, Outcome.CRASHED),
        (fake_game(), True, False, Outcome.OUT_OF_BOUNDS),
        # The game checks "came to rest" last, so it wins (and pays +100).
        (fake_game(awake=False, game_over=True), True, False, Outcome.LANDED_ON_PAD),
    ],
)
def test_classify(game, terminated, truncated, expected):
    assert classify(game, terminated, truncated) == expected


def test_outcome_matches_the_final_game_reward_on_real_episodes():
    """LunarLander-v3 sets the final reward to exactly -100 (crash / off screen) or +100 (at rest)."""
    env = make_env(build_config(), shaped=False)
    rng = np.random.default_rng(0)
    seen = set()
    for seed in range(30):
        env.reset(seed=seed)
        done = False
        while not done:
            # Mostly fire the main engine so some episodes drift to rest instead of crashing.
            action = 2 if rng.random() < 0.55 else int(rng.integers(4))
            _, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        outcome = Outcome(info["outcome"])
        seen.add(outcome)
        if outcome in (Outcome.CRASHED, Outcome.OUT_OF_BOUNDS):
            assert reward == -100
        elif outcome.landed:
            assert reward == 100
    env.close()
    assert Outcome.CRASHED in seen or Outcome.OUT_OF_BOUNDS in seen

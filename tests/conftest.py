"""Shared test fixtures."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

from rocket_lander.config import build_config


class ScriptedEnv(gym.Env):
    """A tiny stand-in for LunarLander that replays a fixed list of observations.

    It lets the wrapper tests control exactly what state the "lander" is in on
    every frame, without running Box2D physics.
    """

    metadata = {"render_modes": []}

    def __init__(self, observations, base_reward: float = 0.0, terminate_at: int | None = None):
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)
        self.action_space = spaces.Discrete(4)
        self._obs = [np.asarray(o, dtype=np.float32) for o in observations]
        self.base_reward = base_reward
        self.terminate_at = terminate_at
        self._t = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._t = 0
        return self._obs[0], {}

    def step(self, action):
        self._t += 1
        obs = self._obs[min(self._t, len(self._obs) - 1)]
        terminated = self.terminate_at is not None and self._t >= self.terminate_at
        return obs, self.base_reward, terminated, False, {}


def lander_obs(vx=0.0, vy=0.0, angle=0.0, x=0.0, y=1.0):
    """Build an 8-number LunarLander observation with the given state."""
    return [x, y, vx, vy, angle, 0.0, 0.0, 0.0]


UPRIGHT_SLOW = lander_obs(vx=0.0, vy=-0.05, angle=0.01)
TUMBLING = lander_obs(vx=0.5, vy=-0.8, angle=1.0)


@pytest.fixture
def cfg():
    return build_config()


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs short real training jobs (deselect with -m 'not slow')")

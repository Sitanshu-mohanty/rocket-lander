"""Reward-shaping wrappers for LunarLander.

Each wrapper sits between the game and the agent: it takes the reward the
environment returns, adds or subtracts its own terms, and passes the total on.
The untouched game reward is always kept in ``info["env_reward"]`` so the true
score can be logged no matter what shaping is applied.

Observation layout (LunarLander-v3)::

    0 x position      1 y position
    2 x velocity      3 y velocity
    4 angle (rad)     5 angular velocity
    6 left leg down   7 right leg down
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np


def is_upright_and_slow(obs: np.ndarray, max_tilt: float, max_speed: float) -> bool:
    """True when the lander is nearly upright and moving slowly."""
    tilt = abs(float(obs[4]))
    speed = float(np.hypot(obs[2], obs[3]))
    return tilt < max_tilt and speed < max_speed


class _RewardTermWrapper(gym.Wrapper):
    """Base class: records the original reward and the shaping terms in ``info``."""

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        info.setdefault("env_reward", float(reward))
        bonus = self.shaping(obs, float(reward), terminated, truncated)
        info[f"shaping/{type(self).__name__}"] = bonus
        return obs, float(reward) + bonus, terminated, truncated, info

    def shaping(
        self, obs: np.ndarray, reward: float, terminated: bool, truncated: bool
    ) -> float:  # pragma: no cover - abstract
        raise NotImplementedError


class TimePenaltyWrapper(_RewardTermWrapper):
    """Charge a small fee every frame so that taking longer costs something.

    The built-in reward has no time cost apart from fuel. With this wrapper the
    agent should still land, just with less dawdling.
    """

    def __init__(self, env: gym.Env, penalty: float = 0.05):
        super().__init__(env)
        if penalty < 0:
            raise ValueError("penalty must be >= 0 (it is subtracted)")
        self.penalty = float(penalty)

    def shaping(self, obs, reward, terminated, truncated) -> float:
        return -self.penalty


class HoverBonusWrapper(_RewardTermWrapper):
    """DELIBERATE BUG: pay a bonus every frame the lander is upright and slow.

    An episode is cut off at 1,000 frames, so a lander that just hangs in the
    air can collect up to ``1000 * bonus`` from this rule while paying at most
    ~300 in main-engine fuel. Landing ends the episode and stops the payments,
    so hovering can beat landing. Training may learn exactly that: this is
    reward hacking.
    """

    def __init__(
        self,
        env: gym.Env,
        bonus: float = 1.0,
        max_tilt: float = 0.2,
        max_speed: float = 0.3,
    ):
        super().__init__(env)
        self.bonus = float(bonus)
        self.max_tilt = float(max_tilt)
        self.max_speed = float(max_speed)

    def shaping(self, obs, reward, terminated, truncated) -> float:
        return self.bonus if is_upright_and_slow(obs, self.max_tilt, self.max_speed) else 0.0


class ProgressRewardWrapper(_RewardTermWrapper):
    """THE FIX: pay for getting better, not for sitting in a nice spot.

    Uses potential-based shaping (Ng, Harada & Russell, 1999)::

        F(s, s') = scale * (gamma * phi(s') - phi(s))

    where ``phi(s) = 1`` if the lander is upright and slow, else ``0``. Moving
    into a good state earns a one-off bonus, leaving it costs the same, and
    staying put earns nothing (slightly negative when ``gamma < 1``). Because the
    term telescopes over an episode, it cannot change which policy is optimal,
    so there is nothing to farm. On termination ``phi(s') = 0`` by convention.

    Combine with :class:`TimePenaltyWrapper` so that waiting also costs something.
    """

    def __init__(
        self,
        env: gym.Env,
        scale: float = 1.0,
        gamma: float = 0.999,
        max_tilt: float = 0.2,
        max_speed: float = 0.3,
    ):
        super().__init__(env)
        self.scale = float(scale)
        self.gamma = float(gamma)
        self.max_tilt = float(max_tilt)
        self.max_speed = float(max_speed)
        self._prev_phi = 0.0

    def potential(self, obs: np.ndarray) -> float:
        return 1.0 if is_upright_and_slow(obs, self.max_tilt, self.max_speed) else 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_phi = self.potential(obs)
        return obs, info

    def shaping(self, obs, reward, terminated, truncated) -> float:
        phi = 0.0 if terminated else self.potential(obs)
        term = self.scale * (self.gamma * phi - self._prev_phi)
        self._prev_phi = phi
        return term

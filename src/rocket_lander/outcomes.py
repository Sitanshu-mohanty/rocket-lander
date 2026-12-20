"""How an episode ended, read from the simulator's own state.

LunarLander-v3 ends an episode in one of four ways, and its ``step`` checks them
in this order (the later check wins when two are true on the same frame)::

    game_over (body touched the ground)  -> reward -100
    |x| >= 1  (flew off the screen)       -> reward -100
    lander asleep (came to rest)          -> reward +100

A fifth ending, the time limit, comes from Gymnasium's ``TimeLimit`` wrapper.
:class:`OutcomeWrapper` reproduces that logic from the physics objects rather
than guessing from the reward, and also records whether the rocket came to
rest *on the pad* (the game pays +100 for resting anywhere).
"""

from __future__ import annotations

from enum import Enum
from typing import Any

import gymnasium as gym


class Outcome(str, Enum):
    LANDED_ON_PAD = "landed_on_pad"
    LANDED_OFF_PAD = "landed_off_pad"
    CRASHED = "crashed"
    OUT_OF_BOUNDS = "out_of_bounds"
    TIMEOUT = "timeout"

    @property
    def label(self) -> str:
        return _LABELS[self]

    @property
    def landed(self) -> bool:
        return self in (Outcome.LANDED_ON_PAD, Outcome.LANDED_OFF_PAD)


_LABELS = {
    Outcome.LANDED_ON_PAD: "Landed on pad",
    Outcome.LANDED_OFF_PAD: "Landed off pad",
    Outcome.CRASHED: "Crashed",
    Outcome.OUT_OF_BOUNDS: "Flew off screen",
    Outcome.TIMEOUT: "Timed out",
}


def classify(game: Any, terminated: bool, truncated: bool) -> Outcome | None:
    """Return the outcome of a finished episode, or ``None`` while it is still running.

    ``game`` is the unwrapped ``LunarLander`` instance.
    """
    if terminated:
        if not game.lander.awake:  # checked last by the game, so it wins
            on_pad = game.helipad_x1 <= game.lander.position.x <= game.helipad_x2
            both_legs = all(leg.ground_contact for leg in game.legs)
            return Outcome.LANDED_ON_PAD if on_pad and both_legs else Outcome.LANDED_OFF_PAD
        if game.game_over:
            return Outcome.CRASHED
        return Outcome.OUT_OF_BOUNDS
    if truncated:
        return Outcome.TIMEOUT
    return None


class OutcomeWrapper(gym.Wrapper):
    """Add ``info["outcome"]`` (an :class:`Outcome` value string) on the last frame of an episode."""

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)
        outcome = classify(self.env.unwrapped, terminated, truncated)
        if outcome is not None:
            info = {**info, "outcome": outcome.value}
        return obs, reward, terminated, truncated, info

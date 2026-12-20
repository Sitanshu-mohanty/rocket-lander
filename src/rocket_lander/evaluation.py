"""Score a policy on the plain game reward, with every shaping term switched off.

Evaluation uses its own *test* seeds (``evaluate.test_seed`` onwards), which
are kept apart from the training seeds and from the validation seeds used
during training, so a model is never scored on starts it was selected on.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Protocol

import numpy as np

from rocket_lander.config import ExperimentConfig
from rocket_lander.envs import make_env
from rocket_lander.outcomes import Outcome


class Policy(Protocol):
    def __call__(self, obs: np.ndarray) -> int: ...


def model_policy(model, deterministic: bool = True) -> Policy:
    """Wrap a Stable-Baselines3 model as ``obs -> action``."""

    def act(obs: np.ndarray) -> int:
        action, _ = model.predict(obs, deterministic=deterministic)
        return int(action)

    return act


def random_policy(seed: int = 0) -> Policy:
    rng = np.random.default_rng(seed)
    return lambda obs: int(rng.integers(4))


@dataclass
class Episode:
    seed: int
    score: float
    frames: int
    outcome: str


@dataclass
class EvaluationReport:
    episodes: list[Episode]
    solved_threshold: float = 200.0
    meta: dict = field(default_factory=dict)

    @property
    def scores(self) -> np.ndarray:
        return np.array([e.score for e in self.episodes])

    def outcome_counts(self) -> dict[str, int]:
        found = [e.outcome for e in self.episodes]
        return {o.value: found.count(o.value) for o in Outcome}

    def summary(self) -> dict:
        s = self.scores
        return {
            "n_episodes": len(s),
            "mean_score": float(s.mean()),
            "std_score": float(s.std()),
            "median_score": float(np.median(s)),
            "min_score": float(s.min()),
            "max_score": float(s.max()),
            "mean_frames": float(np.mean([e.frames for e in self.episodes])),
            "outcomes": self.outcome_counts(),
            "solved": bool(s.mean() >= self.solved_threshold),
            "solved_threshold": float(self.solved_threshold),
        }

    def to_dict(self) -> dict:
        return {
            "summary": self.summary(),
            "meta": self.meta,
            "episodes": [asdict(e) for e in self.episodes],
        }


def run_episode(env, policy: Policy, seed: int) -> Episode:
    obs, _ = env.reset(seed=seed)
    score, frames, done = 0.0, 0, False
    info: dict = {}
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        score += float(reward)
        frames += 1
        done = terminated or truncated
    return Episode(seed=seed, score=score, frames=frames, outcome=info["outcome"])


def evaluate(
    policy: Policy,
    cfg: ExperimentConfig,
    n_episodes: int | None = None,
    first_seed: int | None = None,
    on_episode: Callable[[int, Episode], None] | None = None,
) -> EvaluationReport:
    """Play ``n_episodes`` test episodes (seeds ``first_seed``, ``first_seed + 1``, ...) without shaping."""
    n = n_episodes or cfg.evaluate.n_episodes
    first = cfg.evaluate.test_seed if first_seed is None else first_seed
    env = make_env(cfg, shaped=False)
    episodes = []
    try:
        for i in range(n):
            episode = run_episode(env, policy, first + i)
            episodes.append(episode)
            if on_episode:
                on_episode(i, episode)
    finally:
        env.close()
    meta = {"first_seed": first, "deterministic": cfg.evaluate.deterministic, "shaping": "off"}
    return EvaluationReport(episodes, cfg.evaluate.solved_threshold, meta)

"""Aggregate results over training seeds, with honest uncertainty.

RL results vary a lot between training seeds (Henderson et al., 2018), so a
comparison is made across *seeds*, not across the episodes of one model. Each
seed contributes one number (its mean test score), and we report the mean of
those with a 95% percentile-bootstrap confidence interval (Agarwal et al., 2021).
With 5 seeds the interval is wide; that width is the honest answer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rocket_lander.outcomes import Outcome


def bootstrap_ci(values, confidence: float = 0.95, n_resamples: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """Percentile-bootstrap confidence interval of the mean."""
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return float(x.mean()), float(x.mean())
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_resamples, len(x)), replace=True).mean(axis=1)
    alpha = (1 - confidence) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


@dataclass
class GroupSummary:
    """Results of one configuration trained with several seeds."""

    name: str
    seeds: list[int]
    seed_means: list[float]
    outcomes: dict[str, int]
    mean_frames: float
    solved_threshold: float = 200.0

    @property
    def mean(self) -> float:
        return float(np.mean(self.seed_means))

    @property
    def ci(self) -> tuple[float, float]:
        return bootstrap_ci(self.seed_means)

    @property
    def n_episodes(self) -> int:
        return sum(self.outcomes.values())

    def rate(self, *outcomes: Outcome) -> float:
        return sum(self.outcomes.get(o.value, 0) for o in outcomes) / max(self.n_episodes, 1)

    @property
    def seeds_solved(self) -> int:
        return sum(m >= self.solved_threshold for m in self.seed_means)


DEFAULT_SOLVED_THRESHOLD = 200.0  # Gymnasium's convention; used for evaluation files that predate the field


def summarise_group(name: str, evaluations: list[tuple[int, dict]]) -> GroupSummary:
    """``evaluations`` is a list of ``(seed, evaluation.json contents)``.

    The "solved" bar is read from the evaluations themselves, and every seed in a
    group must have been judged against the same bar.
    """
    seeds, means, frames = [], [], []
    outcomes = {o.value: 0 for o in Outcome}
    thresholds = {float(ev["summary"].get("solved_threshold", DEFAULT_SOLVED_THRESHOLD)) for _, ev in evaluations}
    if len(thresholds) > 1:
        raise ValueError(f"{name}: seeds were tested against different solved thresholds {sorted(thresholds)}")
    threshold = thresholds.pop() if thresholds else DEFAULT_SOLVED_THRESHOLD
    for seed, ev in sorted(evaluations, key=lambda t: t[0]):
        s = ev["summary"]
        seeds.append(seed)
        means.append(s["mean_score"])
        frames.append(s["mean_frames"])
        for key, count in s["outcomes"].items():
            outcomes[key] = outcomes.get(key, 0) + count
    return GroupSummary(name, seeds, means, outcomes, float(np.mean(frames)), threshold)

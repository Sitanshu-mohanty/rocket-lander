"""Aggregation across training seeds."""

from __future__ import annotations

import numpy as np
import pytest

from rocket_lander.outcomes import Outcome
from rocket_lander.stats import bootstrap_ci, summarise_group


def test_bootstrap_ci_brackets_the_mean_and_is_reproducible():
    values = [250.0, 262.0, 240.0, 275.0, 258.0]
    lo, hi = bootstrap_ci(values)
    assert lo <= np.mean(values) <= hi
    assert (lo, hi) == bootstrap_ci(values)
    assert min(values) <= lo and hi <= max(values)


def test_bootstrap_ci_of_one_value_is_that_value():
    assert bootstrap_ci([5.0]) == (5.0, 5.0)


def evaluation(mean, outcomes, threshold=None):
    summary = {"mean_score": mean, "mean_frames": 300.0, "outcomes": outcomes}
    if threshold is not None:
        summary["solved_threshold"] = threshold
    return {"summary": summary}


def test_summarise_group_counts_seeds_and_outcomes():
    group = summarise_group(
        "fixed",
        [
            (1, evaluation(150.0, {"landed_on_pad": 6, "crashed": 4})),
            (0, evaluation(250.0, {"landed_on_pad": 9, "timeout": 1})),
        ],
    )
    assert group.seeds == [0, 1]
    assert group.mean == pytest.approx(200.0)
    assert group.seeds_solved == 1
    assert group.n_episodes == 20
    assert group.rate(Outcome.LANDED_ON_PAD) == pytest.approx(0.75)
    assert group.rate(Outcome.CRASHED, Outcome.TIMEOUT) == pytest.approx(0.25)


def test_solved_bar_comes_from_the_evaluations():
    group = summarise_group("fixed", [(0, evaluation(250.0, {}, 260.0)), (1, evaluation(270.0, {}, 260.0))])
    assert group.solved_threshold == 260.0
    assert group.seeds_solved == 1


def test_older_evaluations_without_a_bar_use_200():
    assert summarise_group("fixed", [(0, evaluation(250.0, {}))]).solved_threshold == 200.0


def test_seeds_judged_against_different_bars_are_rejected():
    with pytest.raises(ValueError, match="different solved thresholds"):
        summarise_group("fixed", [(0, evaluation(250.0, {}, 200.0)), (1, evaluation(250.0, {}, 260.0))])

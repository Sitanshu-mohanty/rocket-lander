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


def evaluation(mean, outcomes):
    return {"summary": {"mean_score": mean, "mean_frames": 300.0, "outcomes": outcomes}}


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

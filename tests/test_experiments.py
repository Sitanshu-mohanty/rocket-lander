"""Experiment folders: resuming safely, and reports that only describe finished runs."""

from __future__ import annotations

import pytest

from rocket_lander.config import build_config
from rocket_lander.experiments import collect, prepare_grid
from rocket_lander.reporting import _curves
from rocket_lander.runs import Run


def fake_run(out, preset: str, seed: int, status: str, last_timestep: int) -> Run:
    """A run folder with a progress log and, when finished, a test result (no training needed)."""
    run = Run.create(out / preset / f"seed_{seed}", build_config(preset, {"seed": seed}), preset=preset)
    for t in range(1000, last_timestep + 1, 1000):
        run.append_progress({"timesteps": t, "score": float(seed), "timeout_rate": 0.0})
    summary = {"mean_score": 250.0, "mean_frames": 300.0, "outcomes": {"landed_on_pad": 10}, "solved": True}
    if status == "finished":
        run.save_evaluation({"summary": summary, "meta": {}, "episodes": []})
    run.update(status=status)
    return run


def test_learning_curves_only_use_the_seeds_the_table_counts(tmp_path):
    fake_run(tmp_path, "fixed", 0, "finished", 10_000)
    fake_run(tmp_path, "fixed", 1, "finished", 10_000)
    fake_run(tmp_path, "fixed", 2, "stopped", 3_000)  # stopped early: not in the table, so not in the curves

    group = collect(tmp_path)["fixed"]
    assert group.seeds == [0, 1]
    grid, curves = _curves(tmp_path, group, "score")
    assert len(curves) == 2
    assert grid[-1] == 10_000  # a short, unfinished seed no longer cuts the shared axis


def test_resuming_never_deletes_a_run_that_is_still_training(tmp_path):
    busy = fake_run(tmp_path, "fixed", 0, "training", 1_000)
    with pytest.raises(RuntimeError, match="still in progress"):
        prepare_grid(["fixed"], [0, 1], tmp_path)
    assert busy.meta_path.exists()
    assert not (tmp_path / "fixed" / "seed_1").exists()  # nothing was prepared either


def test_resuming_restarts_unfinished_runs_and_keeps_finished_ones(tmp_path):
    done = fake_run(tmp_path, "fixed", 0, "finished", 1_000)
    fake_run(tmp_path, "fixed", 1, "failed", 1_000)
    todo = prepare_grid(["fixed"], [0, 1], tmp_path)
    assert [r.path.name for r in todo] == ["seed_1"]
    assert todo[0].meta()["status"] == "queued" and not todo[0].progress()
    assert done.evaluation() is not None

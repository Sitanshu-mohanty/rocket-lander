"""Run folders: creation, status, stopping and listing."""

from __future__ import annotations

import json
import time

import pytest

from rocket_lander.config import build_config
from rocket_lander.runs import HEARTBEAT_TIMEOUT_S, Heartbeat, Run, list_runs


def test_create_writes_config_and_metadata(tmp_path):
    cfg = build_config("hover_hack", {"seed": 4})
    run = Run.create(tmp_path / "r", cfg, preset="hover_hack")
    meta = run.meta()
    assert run.config() == cfg
    assert meta["status"] == "queued"
    assert meta["fingerprint"] == cfg.fingerprint()
    assert meta["preset"] == "hover_hack" and meta["seed"] == 4
    assert {"torch", "stable_baselines3", "gymnasium"} <= meta["versions"].keys()


def test_create_refuses_to_overwrite(tmp_path):
    Run.create(tmp_path / "r", build_config())
    with pytest.raises(FileExistsError):
        Run.create(tmp_path / "r", build_config())


def test_create_in_gives_unique_folders(tmp_path):
    a = Run.create_in(tmp_path, build_config("fixed"))
    b = Run.create_in(tmp_path, build_config("fixed"))
    assert a.path != b.path
    assert {r.path for r in list_runs(tmp_path)} == {a.path, b.path}


def test_silent_active_run_is_reported_as_interrupted(tmp_path):
    run = Run.create(tmp_path / "r", build_config())
    run.update(status="training")
    assert run.status() == "training"
    meta = run.meta()
    meta["heartbeat_at"] = time.time() - HEARTBEAT_TIMEOUT_S - 1
    run.meta_path.write_text(json.dumps(meta))
    assert run.status() == "interrupted"


def test_stop_flag(tmp_path):
    run = Run.create(tmp_path / "r", build_config())
    assert not run.stop_requested
    run.request_stop()
    assert run.stop_requested


def test_progress_rows_round_trip(tmp_path):
    run = Run.create(tmp_path / "r", build_config())
    run.append_progress({"timesteps": 1, "score": -100.0})
    run.append_progress({"timesteps": 2, "score": -90.0})
    assert [row["timesteps"] for row in run.progress()] == [1, 2]


def _make_run_json_stale(run: Run) -> None:
    meta = run.meta()
    meta["heartbeat_at"] = time.time() - HEARTBEAT_TIMEOUT_S - 1
    run.meta_path.write_text(json.dumps(meta))


def test_heartbeat_keeps_a_slow_but_alive_run_active(tmp_path):
    """A long PPO update writes nothing to run.json; the heartbeat file still shows the process is alive."""
    run = Run.create(tmp_path / "r", build_config())
    run.update(status="training")
    _make_run_json_stale(run)
    assert run.status() == "interrupted"
    with Heartbeat(run, interval=0.01):
        time.sleep(0.05)
    assert run.heartbeat_path.exists()
    assert run.status() == "training"


def test_heartbeat_thread_stops_on_exit(tmp_path):
    run = Run.create(tmp_path / "r", build_config())
    beat = Heartbeat(run, interval=0.01)
    with beat:
        pass
    assert not beat._thread.is_alive()


def test_atomic_writes_leave_no_temporary_files(tmp_path):
    run = Run.create(tmp_path / "r", build_config())
    for i in range(5):
        run.update(timesteps_done=i)
    assert run.meta()["timesteps_done"] == 4
    assert not list(run.path.glob("*.tmp"))

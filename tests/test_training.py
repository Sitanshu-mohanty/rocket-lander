"""Short real training runs: the pipeline works, and every entry point gives identical results."""

from __future__ import annotations

import time

import pytest
import torch
from stable_baselines3 import PPO

from rocket_lander import jobs
from rocket_lander.cli import main as cli
from rocket_lander.config import build_config
from rocket_lander.runs import FINAL_STATUSES, Run
from rocket_lander.training import execute_run

TINY = {
    "train.total_timesteps": 2048,
    "train.eval_freq": 0,
    "env.n_envs": 2,
    "ppo.n_steps": 512,
    "evaluate.n_episodes": 2,
}


def weights(run: Run) -> dict[str, torch.Tensor]:
    return PPO.load(run.model_path, device="cpu").policy.state_dict()


def assert_same_weights(a: Run, b: Run) -> None:
    wa, wb = weights(a), weights(b)
    assert wa.keys() == wb.keys()
    for key in wa:
        assert torch.equal(wa[key], wb[key]), key


@pytest.mark.slow
@pytest.mark.parametrize("preset", ["hover_hack", "fixed"])
def test_execute_run_trains_tests_and_records_everything(tmp_path, preset):
    run = Run.create(tmp_path / preset, build_config(preset, TINY), preset=preset)
    assert execute_run(run) == "finished"
    meta = run.meta()
    assert run.model_path.exists() and run.progress()
    assert meta["summary"]["n_episodes"] == 2
    assert run.evaluation()["meta"]["shaping"] == "off"
    assert list(run.monitor_dir.glob("*.monitor.csv"))


@pytest.mark.slow
def test_command_line_and_app_background_job_give_identical_results(tmp_path):
    """The app has no shortcut code path: its background job reproduces the CLI exactly."""
    overrides = [f"--set={k}={v}" for k, v in TINY.items()]
    cli(["train", "--preset", "fixed", "--seed", "3", "--run-dir", str(tmp_path / "cli"), *overrides])
    from_cli = Run(tmp_path / "cli")

    from_app = jobs.launch(build_config("fixed", {**TINY, "seed": 3}), tmp_path / "app", preset="fixed")
    deadline = time.time() + 300
    while from_app.status() not in FINAL_STATUSES and time.time() < deadline:
        time.sleep(0.5)

    assert from_app.status() == "finished", from_app.log_path.read_text()
    assert_same_weights(from_cli, from_app)
    assert from_cli.evaluation()["episodes"] == from_app.evaluation()["episodes"]


@pytest.mark.slow
def test_stop_request_ends_training_early(tmp_path):
    cfg = build_config("default", {**TINY, "train.total_timesteps": 200_000})
    run = Run.create(tmp_path / "r", cfg)
    run.request_stop()
    assert execute_run(run) == "stopped"
    assert run.model_path.exists()
    assert run.meta()["timesteps_done"] < 200_000
    assert run.evaluation() is None


@pytest.mark.slow
def test_stop_request_during_testing_ends_the_run_without_a_result(tmp_path, monkeypatch):
    import rocket_lander.training as training

    real_train = training.train

    def train_then_ask_to_stop(cfg, run, verbose=0):
        result = real_train(cfg, run, verbose=verbose)
        run.request_stop()  # arrives while the run is being tested
        return result[0], False

    monkeypatch.setattr(training, "train", train_then_ask_to_stop)
    run = Run.create(tmp_path / "r", build_config("default", {**TINY, "evaluate.n_episodes": 5}))
    assert execute_run(run) == "stopped"
    meta = run.meta()
    assert meta["eval_episodes_done"] == 1
    assert run.evaluation() is None and "summary" not in meta
    assert run.model_path.exists()


@pytest.mark.slow
def test_finished_run_records_its_process_and_solved_bar(tmp_path):
    import os

    run = Run.create(tmp_path / "r", build_config("default", {**TINY, "evaluate.solved_threshold": 150.0}))
    assert execute_run(run) == "finished"
    meta = run.meta()
    assert meta["pid"] == os.getpid()
    assert meta["summary"]["solved_threshold"] == 150.0
    assert run.heartbeat_path.exists()

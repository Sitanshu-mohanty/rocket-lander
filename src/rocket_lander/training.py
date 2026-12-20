"""Train, then test: the single code path used by the command line, the
experiment runner and the app."""

from __future__ import annotations

import os
import time
import traceback

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, EvalCallback
from stable_baselines3.common.utils import set_random_seed

from rocket_lander.callbacks import ProgressReporter
from rocket_lander.config import ExperimentConfig
from rocket_lander.envs import make_vec_env
from rocket_lander.evaluation import evaluate, model_policy
from rocket_lander.runs import Heartbeat, Run, utc_now


def build_model(cfg: ExperimentConfig, env, tensorboard_log: str | None = None, verbose: int = 0) -> PPO:
    ppo = cfg.ppo.model_dump()
    net_arch = ppo.pop("net_arch")
    return PPO(
        "MlpPolicy",
        env,
        seed=cfg.seed,
        device=cfg.train.device,
        tensorboard_log=tensorboard_log,
        policy_kwargs={"net_arch": net_arch},
        verbose=verbose,
        **ppo,
    )


def train(cfg: ExperimentConfig, run: Run, verbose: int = 0) -> tuple[PPO, bool]:
    """Train PPO and save ``model.zip``. Returns the model and whether training was stopped early."""
    if cfg.train.torch_threads > 0:
        torch.set_num_threads(cfg.train.torch_threads)
    set_random_seed(cfg.seed)

    env = make_vec_env(cfg, n_envs=cfg.env.n_envs, seed=cfg.seed, monitor_dir=run.monitor_dir)
    callbacks = [ProgressReporter(run)]
    eval_env = None
    if cfg.train.eval_freq > 0:
        # Validation during training: plain game reward, validation seeds (never the test seeds).
        eval_env = make_vec_env(cfg, n_envs=1, seed=cfg.train.val_seed, shaped=False)
        callbacks.append(
            EvalCallback(
                eval_env,
                n_eval_episodes=cfg.train.eval_episodes,
                eval_freq=max(cfg.train.eval_freq // cfg.env.n_envs, 1),
                log_path=str(run.path),
                deterministic=True,
                verbose=verbose,
            )
        )

    model = build_model(cfg, env, tensorboard_log=str(run.path / "tb"), verbose=verbose)
    try:
        model.learn(total_timesteps=cfg.train.total_timesteps, callback=CallbackList(callbacks), tb_log_name="ppo")
    finally:
        env.close()
        if eval_env is not None:
            eval_env.close()
    model.save(run.model_path)
    return model, run.stop_requested


class _StopTesting(Exception):
    """Raised between test episodes when a stop is requested."""


def execute_run(run: Run, verbose: int = 0) -> str:
    """Train and test a prepared run, recording every stage in ``run.json``. Returns the final status.

    A stop request ends training after the current rollout, or testing after the
    current episode. Either way the model is kept but the run is not tested.
    """
    cfg = run.config()
    start = time.time()
    with Heartbeat(run):
        try:
            run.update(status="training", started_at=utc_now(), pid=os.getpid())
            model, stopped = train(cfg, run, verbose=verbose)
            if stopped:
                run.update(status="stopped", elapsed_s=round(time.time() - start, 1))
                return "stopped"

            run.update(status="evaluating", train_elapsed_s=round(time.time() - start, 1))
            n = cfg.evaluate.n_episodes

            def on_episode(i: int, _episode) -> None:
                run.update(eval_episodes_done=i + 1, eval_episodes_total=n)
                if run.stop_requested:
                    raise _StopTesting

            report = evaluate(model_policy(model, cfg.evaluate.deterministic), cfg, on_episode=on_episode)
            report.meta.update({"run": run.id, "model": run.model_path.name, "fingerprint": cfg.fingerprint()})
            run.save_evaluation(report.to_dict())
            run.update(status="finished", elapsed_s=round(time.time() - start, 1), summary=report.summary())
            return "finished"
        except _StopTesting:
            run.update(status="stopped", elapsed_s=round(time.time() - start, 1))
            return "stopped"
        except Exception as exc:  # recorded for the app, then re-raised for the console
            run.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
            raise

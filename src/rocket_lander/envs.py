"""Environment factories: the one place that decides how a game is wrapped.

Wrapper order, from the game outwards::

    LunarLander-v3 (+ TimeLimit)
      -> OutcomeWrapper   adds info["outcome"] on the last frame
      -> Monitor          logs the TRUE game score, length and outcome
      -> reward wrappers  progress, hover bonus, time fee (only those enabled)

Because ``Monitor`` sits inside the reward wrappers, every logged score is the
plain game score, comparable across reward settings.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from rocket_lander.config import ExperimentConfig, RewardConfig
from rocket_lander.outcomes import OutcomeWrapper
from rocket_lander.wrappers import HoverBonusWrapper, ProgressRewardWrapper, TimePenaltyWrapper


def apply_reward_wrappers(env: gym.Env, reward: RewardConfig) -> gym.Env:
    """Wrap ``env`` with every enabled reward term. With none enabled it is returned unchanged."""
    upright = reward.upright.model_dump()
    if reward.progress.enabled:
        env = ProgressRewardWrapper(env, scale=reward.progress.scale, gamma=reward.progress.gamma, **upright)
    if reward.hover_bonus.enabled:
        env = HoverBonusWrapper(env, bonus=reward.hover_bonus.bonus, **upright)
    if reward.time_penalty.enabled:
        env = TimePenaltyWrapper(env, penalty=reward.time_penalty.penalty)
    return env


def make_env(
    cfg: ExperimentConfig,
    *,
    shaped: bool = True,
    render_mode: str | None = None,
    monitor_file: str | Path | None = None,
) -> gym.Env:
    """Build one game. ``shaped=False`` gives the plain game reward, as used for all evaluation."""
    env = gym.make(cfg.env.id, render_mode=render_mode, max_episode_steps=cfg.env.max_episode_steps)
    env = OutcomeWrapper(env)
    if monitor_file is not None:
        Path(monitor_file).parent.mkdir(parents=True, exist_ok=True)
    env = Monitor(env, filename=str(monitor_file) if monitor_file else None, info_keywords=("outcome",))
    return apply_reward_wrappers(env, cfg.reward) if shaped else env


def make_vec_env(
    cfg: ExperimentConfig,
    *,
    n_envs: int,
    seed: int,
    shaped: bool = True,
    monitor_dir: str | Path | None = None,
) -> VecEnv:
    """``n_envs`` seeded copies of the game; copy ``i`` is reset with ``seed + i``."""

    def factory(rank: int) -> Callable[[], gym.Env]:
        def _init() -> gym.Env:
            monitor_file = Path(monitor_dir) / f"env_{rank}" if monitor_dir else None
            env = make_env(cfg, shaped=shaped, monitor_file=monitor_file)
            env.action_space.seed(seed + rank)
            return env

        return _init

    vec_cls = SubprocVecEnv if cfg.train.vec_env == "subproc" and n_envs > 1 else DummyVecEnv
    venv = vec_cls([factory(i) for i in range(n_envs)])
    venv.seed(seed)
    return venv

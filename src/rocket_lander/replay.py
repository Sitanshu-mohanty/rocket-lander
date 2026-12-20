"""Play episodes and return the rendered frames, for live viewing and GIFs.

Every frame comes from the simulator as the policy acts; nothing is pre-recorded.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rocket_lander.config import ExperimentConfig
from rocket_lander.envs import make_env
from rocket_lander.evaluation import Episode, Policy

ACTION_NAMES = ("Coast", "Left engine", "Main engine", "Right engine")


@dataclass
class Frame:
    image: np.ndarray
    step: int
    score: float
    action: int
    outcome: str | None = None


def play_episode(policy: Policy, cfg: ExperimentConfig, seed: int) -> Iterator[Frame]:
    """Yield one :class:`Frame` per simulator step (plain game reward, shaping off)."""
    env = make_env(cfg, shaped=False, render_mode="rgb_array")
    try:
        obs, _ = env.reset(seed=seed)
        yield Frame(env.render(), 0, 0.0, 0)
        score, step, done = 0.0, 0, False
        while not done:
            action = policy(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            score += float(reward)
            step += 1
            done = terminated or truncated
            yield Frame(env.render(), step, score, action, info.get("outcome") if done else None)
    finally:
        env.close()


def save_gif(
    agents: list[tuple[Policy, ExperimentConfig]],
    seeds: list[int],
    out: Path,
    fps: int = 30,
    frame_skip: int = 2,
) -> list[list[Episode]]:
    """Record one episode per seed into a GIF. Several agents are shown side by side on the same starts.

    Returns, for each agent, the episodes it played.
    """
    from PIL import Image

    images: list[Image.Image] = []
    results: list[list[Episode]] = [[] for _ in agents]
    for seed in seeds:
        clips = []
        for i, (policy, cfg) in enumerate(agents):
            frames = list(play_episode(policy, cfg, seed))
            last = frames[-1]
            results[i].append(Episode(seed, last.score, last.step, last.outcome))
            clips.append([f.image for f in frames[::frame_skip]] + [last.image])
        length = max(len(c) for c in clips)
        for t in range(length):  # an agent that finished early holds its last frame
            row = np.concatenate([c[min(t, len(c) - 1)] for c in clips], axis=1)
            images.append(Image.fromarray(row))
    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0, optimize=True)
    return results

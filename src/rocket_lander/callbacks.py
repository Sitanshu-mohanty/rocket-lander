"""Training callbacks: progress reporting and graceful stopping."""

from __future__ import annotations

import time
from collections import deque

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from rocket_lander.runs import Run


class ProgressReporter(BaseCallback):
    """Record what the agent is doing after every PPO rollout, and stop when asked.

    Each row written to ``progress.jsonl`` holds, over the last ``window``
    finished episodes:

    * ``score``: mean TRUE game score (from the Monitor, inside the shaping).
    * ``shaped_score``: mean reward the agent actually optimised.
    * ``timeout_rate``: share of episodes cut off by the time limit. A rising
      shaped score with a rising timeout rate is the signature of reward hacking.
    * ``landed_rate``: share of episodes that came to rest.

    Training stops cleanly (after the current rollout) once ``run.stop_requested``.
    """

    def __init__(self, run: Run | None = None, window: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self.run = run
        self.window = window
        self._true = deque(maxlen=window)
        self._shaped = deque(maxlen=window)
        self._length = deque(maxlen=window)
        self._outcomes = deque(maxlen=window)
        self._running: np.ndarray | None = None
        self._start = 0.0

    def _on_training_start(self) -> None:
        self._running = np.zeros(self.training_env.num_envs, dtype=np.float64)
        self._start = time.time()

    def _on_step(self) -> bool:
        self._running += self.locals["rewards"]
        for i, done in enumerate(self.locals["dones"]):
            if not done:
                continue
            info = self.locals["infos"][i]
            episode = info.get("episode", {})
            self._shaped.append(self._running[i])
            self._true.append(float(episode.get("r", np.nan)))
            self._length.append(float(episode.get("l", np.nan)))
            self._outcomes.append(info.get("outcome", "unknown"))
            self._running[i] = 0.0
        return not (self.run is not None and self.run.stop_requested)

    def _on_rollout_end(self) -> None:
        if not self._true:
            return
        outcomes = list(self._outcomes)
        row = {
            "timesteps": int(self.num_timesteps),
            "elapsed_s": round(time.time() - self._start, 2),
            "score": float(np.mean(self._true)),
            "shaped_score": float(np.mean(self._shaped)),
            "episode_length": float(np.mean(self._length)),
            "timeout_rate": outcomes.count("timeout") / len(outcomes),
            "landed_rate": sum(o.startswith("landed") for o in outcomes) / len(outcomes),
        }
        self.logger.record("rollout/ep_shaped_rew_mean", row["shaped_score"])
        self.logger.record("rollout/timeout_rate", row["timeout_rate"])
        self.logger.record("rollout/landed_rate", row["landed_rate"])
        if self.run is not None:
            self.run.append_progress(row)
            self.run.update(timesteps_done=row["timesteps"], elapsed_s=row["elapsed_s"])

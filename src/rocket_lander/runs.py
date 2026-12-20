"""Run folders: every training run is a self-describing directory.

::

    <run>/
      run.json          status, timings, seed, config fingerprint, library versions
      config.yaml       the full resolved configuration
      progress.jsonl    one line per PPO update (true and shaped score, timeout rate)
      monitor/          per-episode true score, length and outcome during training
      evaluations.npz   periodic validation results (validation seeds)
      model.zip         the final policy
      evaluation.json   test results (shaping off, test seeds)
      train.log         console output when run in the background
      STOP              present when a stop was requested

Nothing in the app is shown unless it can be read back from one of these files.
"""

from __future__ import annotations

import json
import os
import platform
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rocket_lander.config import ExperimentConfig, load_config, save_config

ACTIVE_STATUSES = ("queued", "training", "evaluating")
FINAL_STATUSES = ("finished", "stopped", "failed", "interrupted")
HEARTBEAT_TIMEOUT_S = 180.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def library_versions() -> dict[str, str]:
    import gymnasium
    import stable_baselines3
    import torch

    from rocket_lander import __version__

    return {
        "rocket_lander": __version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "gymnasium": gymnasium.__version__,
        "platform": platform.platform(terse=True),
    }


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "run"


@dataclass(frozen=True)
class Run:
    """A handle on one run directory."""

    path: Path

    # --- creation and lookup -------------------------------------------------

    @classmethod
    def create(cls, path: str | Path, cfg: ExperimentConfig, preset: str | None = None) -> Run:
        path = Path(path)
        if (path / "run.json").exists():
            raise FileExistsError(f"{path} already holds a run")
        path.mkdir(parents=True, exist_ok=True)
        save_config(cfg, path / "config.yaml")
        run = cls(path)
        _write_json_atomic(
            run.meta_path,
            {
                "name": cfg.name,
                "preset": preset,
                "seed": cfg.seed,
                "fingerprint": cfg.fingerprint(),
                "status": "queued",
                "created_at": utc_now(),
                "heartbeat_at": time.time(),
                "total_timesteps": cfg.train.total_timesteps,
                "timesteps_done": 0,
                "versions": library_versions(),
            },
        )
        return run

    @classmethod
    def create_in(cls, runs_dir: str | Path, cfg: ExperimentConfig, preset: str | None = None) -> Run:
        """Create ``<runs_dir>/<date-time>_<name>_s<seed>`` (a suffix is added if taken)."""
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = Path(runs_dir) / f"{stamp}_{_slug(cfg.name)}_s{cfg.seed}"
        path, n = base, 1
        while path.exists():
            n += 1
            path = base.with_name(f"{base.name}-{n}")
        return cls.create(path, cfg, preset)

    # --- files ---------------------------------------------------------------

    @property
    def id(self) -> str:
        return self.path.name

    @property
    def meta_path(self) -> Path:
        return self.path / "run.json"

    @property
    def config_path(self) -> Path:
        return self.path / "config.yaml"

    @property
    def model_path(self) -> Path:
        return self.path / "model.zip"

    @property
    def evaluation_path(self) -> Path:
        return self.path / "evaluation.json"

    @property
    def progress_path(self) -> Path:
        return self.path / "progress.jsonl"

    @property
    def monitor_dir(self) -> Path:
        return self.path / "monitor"

    @property
    def log_path(self) -> Path:
        return self.path / "train.log"

    @property
    def stop_flag(self) -> Path:
        return self.path / "STOP"

    # --- state ---------------------------------------------------------------

    def meta(self) -> dict[str, Any]:
        return json.loads(self.meta_path.read_text(encoding="utf-8"))

    def config(self) -> ExperimentConfig:
        return load_config(self.config_path)

    def update(self, **fields: Any) -> dict[str, Any]:
        meta = {**self.meta(), **fields, "heartbeat_at": time.time()}
        _write_json_atomic(self.meta_path, meta)
        return meta

    def status(self) -> str:
        """Current status. An active run whose process stopped reporting is shown as ``interrupted``."""
        meta = self.meta()
        status = meta["status"]
        if status in ACTIVE_STATUSES:
            if time.time() - meta.get("heartbeat_at", 0) > HEARTBEAT_TIMEOUT_S:
                return "interrupted"
        return status

    def request_stop(self) -> None:
        self.stop_flag.touch()

    @property
    def stop_requested(self) -> bool:
        return self.stop_flag.exists()

    def append_progress(self, row: dict[str, Any]) -> None:
        with open(self.progress_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def progress(self) -> list[dict[str, Any]]:
        if not self.progress_path.exists():
            return []
        lines = self.progress_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def evaluation(self) -> dict[str, Any] | None:
        if not self.evaluation_path.exists():
            return None
        return json.loads(self.evaluation_path.read_text(encoding="utf-8"))

    def save_evaluation(self, report: dict[str, Any]) -> None:
        _write_json_atomic(self.evaluation_path, report)


def list_runs(*roots: str | Path) -> list[Run]:
    """All runs under the given folders (searched recursively), newest first."""
    runs = []
    for root in map(Path, roots):
        if root.exists():
            runs.extend(Run(p.parent) for p in root.rglob("run.json"))
    return sorted(runs, key=lambda r: r.meta().get("created_at", ""), reverse=True)

"""Start training runs in the background, as separate processes.

The app never trains inside its own process: it prepares a run folder and
starts ``python -m rocket_lander execute <run>`` beside it. The job reports
through the run folder (``run.json``, ``progress.jsonl``) and stops cleanly when
a ``STOP`` file appears, so the page stays responsive and a browser refresh
loses nothing.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from rocket_lander.config import ExperimentConfig
from rocket_lander.runs import Run


def launch(cfg: ExperimentConfig, runs_dir: str | Path, preset: str | None = None) -> Run:
    """Create a run folder and start training it in a new process. Returns immediately."""
    run = Run.create_in(runs_dir, cfg, preset)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    with open(run.log_path, "w", encoding="utf-8") as log:
        # The job records its own pid and status in run.json; the app only reads that file.
        subprocess.Popen(
            [sys.executable, "-m", "rocket_lander", "execute", str(run.path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=flags,
            start_new_session=sys.platform != "win32",
        )
    return run

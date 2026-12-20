"""Multi-seed experiments: train every (preset, seed) pair, then summarise.

Layout: ``<out>/<preset>/seed_<k>/`` is an ordinary run folder (see
:mod:`rocket_lander.runs`). The grid is resumable: finished runs are skipped,
and anything else is started again from scratch.
"""

from __future__ import annotations

import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from rocket_lander.config import build_config, list_presets
from rocket_lander.runs import ACTIVE_STATUSES, Run
from rocket_lander.stats import GroupSummary, summarise_group


def _execute(path: str) -> tuple[str, str]:
    from rocket_lander.training import execute_run

    return path, execute_run(Run(Path(path)))


def prepare_grid(
    presets: list[str], seeds: list[int], out_dir: str | Path, overrides: dict[str, Any] | None = None
) -> list[Run]:
    """Create the run folders still to be done.

    Finished runs are kept as they are, and stopped, failed or interrupted runs
    are started again from scratch. A run that is still in progress (another
    process is training it) is never touched: that raises an error instead.
    """
    paths = [Path(out_dir) / preset / f"seed_{seed}" for preset in presets for seed in seeds]
    busy = [p for p in paths if (p / "run.json").exists() and Run(p).status() in ACTIVE_STATUSES]
    if busy:
        raise RuntimeError(
            "These runs are still in progress in another process; wait for them or stop them first: "
            + ", ".join(map(str, busy))
        )
    todo = []
    for preset in presets:
        for seed in seeds:
            path = Path(out_dir) / preset / f"seed_{seed}"
            if (path / "run.json").exists():
                if Run(path).status() == "finished":
                    continue
                shutil.rmtree(path)
            cfg = build_config(preset, {**(overrides or {}), "seed": seed})
            todo.append(Run.create(path, cfg, preset=preset))
    return todo


def run_grid(runs: list[Run], jobs: int = 1) -> dict[str, str]:
    """Execute runs, ``jobs`` at a time, each in its own process. Returns ``{run path: status}``."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per run is far faster when running in parallel
    results: dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        futures = {pool.submit(_execute, str(run.path)): str(run.path) for run in runs}
        for future in as_completed(futures):
            path = futures[future]
            try:
                _, status = future.result()
            except Exception as exc:  # the run folder records the traceback
                status = f"failed ({type(exc).__name__}: {exc})"
            results[path] = status
            print(f"[{len(results)}/{len(runs)}] {status:9s} {path}", flush=True)
    return results


def collect(out_dir: str | Path) -> dict[str, GroupSummary]:
    """Summarise every finished run under ``out_dir``, grouped by preset (in preset display order)."""
    groups: dict[str, list[tuple[int, dict]]] = {}
    for meta_path in sorted(Path(out_dir).glob("*/seed_*/run.json")):
        run = Run(meta_path.parent)
        evaluation = run.evaluation()
        if run.status() != "finished" or evaluation is None:
            continue
        meta = run.meta()
        groups.setdefault(meta["preset"] or meta["name"], []).append((meta["seed"], evaluation))
    order = {name: i for i, name in enumerate(list_presets())}
    names = sorted(groups, key=lambda n: (order.get(n, len(order)), n))
    return {name: summarise_group(name, groups[name]) for name in names}

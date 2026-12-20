"""Where the app finds runs, and cached loaders for the expensive bits."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from rocket_lander.config import PROJECT_ROOT
from rocket_lander.experiments import collect
from rocket_lander.runs import Run, list_runs
from rocket_lander.stats import GroupSummary

RUNS_DIR = PROJECT_ROOT / "runs"
REFERENCE_DIR = PROJECT_ROOT / "reference"
HUMAN_SCORES = RUNS_DIR / "human_scores.jsonl"


@dataclass(frozen=True)
class RunEntry:
    run: Run
    label: str
    source: str  # "reference" or "yours"
    preset: str | None
    seed: int
    status: str


def describe(run: Run) -> RunEntry:
    meta = run.meta()
    reference = REFERENCE_DIR in run.path.parents
    name = meta.get("preset") or meta.get("name", "run")
    label = f"{name}, seed {meta['seed']}" + ("" if reference else f" ({run.id[:15]})")
    return RunEntry(run, label, "reference" if reference else "yours", meta.get("preset"), meta["seed"], run.status())


def all_runs(finished_only: bool = False) -> list[RunEntry]:
    entries = [describe(r) for r in list_runs(RUNS_DIR)] + sorted(
        (describe(r) for r in list_runs(REFERENCE_DIR)), key=lambda e: (e.preset or "", e.seed)
    )
    return [e for e in entries if e.status == "finished"] if finished_only else entries


@st.cache_resource(max_entries=8, show_spinner=False)
def load_model(model_path: str, mtime: float):
    """Load a policy once per file version (``mtime`` busts the cache when a run is overwritten)."""
    from stable_baselines3 import PPO

    return PPO.load(model_path, device="cpu")


def model_for(run: Run):
    return load_model(str(run.model_path), run.model_path.stat().st_mtime)


@st.cache_data(ttl=60, show_spinner=False)
def reference_groups() -> dict[str, GroupSummary]:
    """Multi-seed results shipped in ``reference/``, by preset."""
    return collect(REFERENCE_DIR)

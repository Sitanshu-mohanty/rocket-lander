"""Typed, validated experiment configuration.

One :class:`ExperimentConfig` describes a whole run: the environment, the
reward terms, PPO, training and evaluation. The defaults live here, in code,
as the single source of truth. A run is built from those defaults plus an
optional *preset* (``rocket_lander/presets/*.yaml``), an optional YAML file and
individual ``a.b.c=value`` overrides, and every field is checked by pydantic.
The field descriptions and bounds below are also what the app shows as
tooltips and input limits, so they are written for people, not just code.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

_REPO_ROOT = Path(__file__).resolve().parents[2]
# Run folders and reference results live in the repository when installed from a clone
# (pip install -e .), and in the current folder otherwise.
PROJECT_ROOT = _REPO_ROOT if (_REPO_ROOT / "pyproject.toml").exists() else Path.cwd()
PRESET_DIR = Path(__file__).resolve().parent / "presets"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --- environment -------------------------------------------------------------


class EnvConfig(_Section):
    # Fixed: outcomes, wrappers and the app read LunarLander's own physics objects. Not allowing any other
    # id also means a config file cannot make Gymnasium import an arbitrary module ("module:Env" ids).
    id: Literal["LunarLander-v3"] = Field("LunarLander-v3", description="Gymnasium environment id.")
    n_envs: int = Field(16, ge=1, le=64, description="Parallel copies of the game used to collect experience.")
    max_episode_steps: int = Field(
        1000, ge=100, le=5000, description="Frames before an episode is cut off (timeout). 50 frames = 1 second."
    )


# --- reward ------------------------------------------------------------------


class UprightConfig(_Section):
    """The shared definition of "upright and slow" used by the hover and progress terms."""

    max_tilt: float = Field(0.2, gt=0, le=1.5, description="Tilt (radians) below which the rocket counts as upright.")
    max_speed: float = Field(0.3, gt=0, le=2.0, description="Speed (game units) below which the rocket counts as slow.")


class TimePenaltyConfig(_Section):
    enabled: bool = Field(False, description="Charge a fee every frame so that taking longer costs something.")
    penalty: float = Field(0.05, ge=0, le=2.0, description="Fee subtracted every frame.")


class HoverBonusConfig(_Section):
    enabled: bool = Field(
        False, description="Pay a bonus every frame the rocket is upright and slow (the reward hack)."
    )
    bonus: float = Field(1.0, ge=0, le=5.0, description="Bonus paid per upright-and-slow frame.")


class ProgressConfig(_Section):
    enabled: bool = Field(
        False, description="Pay only for *becoming* upright and slow (potential-based shaping, Ng et al. 1999)."
    )
    scale: float = Field(1.0, ge=0, le=10.0, description="Size of the one-off payment for reaching the good state.")
    gamma: float = Field(
        0.999, gt=0, le=1.0, description="Discount used by the shaping term. Must equal PPO's gamma for the guarantee."
    )


class RewardConfig(_Section):
    upright: UprightConfig = UprightConfig()
    time_penalty: TimePenaltyConfig = TimePenaltyConfig()
    hover_bonus: HoverBonusConfig = HoverBonusConfig()
    progress: ProgressConfig = ProgressConfig()

    @property
    def is_shaped(self) -> bool:
        return self.time_penalty.enabled or self.hover_bonus.enabled or self.progress.enabled


# --- agent and training ------------------------------------------------------


class PPOConfig(_Section):
    """PPO hyperparameters. Defaults follow the Hugging Face Deep RL Course (Unit 1)."""

    n_steps: int = Field(1024, ge=16, le=8192, description="Frames each env collects before every update.")
    batch_size: int = Field(64, ge=8, le=4096, description="Minibatch size for each gradient step.")
    n_epochs: int = Field(4, ge=1, le=30, description="Passes over each batch of experience.")
    gamma: float = Field(
        0.999, gt=0, le=1.0, description="Discount: how far ahead the agent plans (0.999 ≈ 1000 frames)."
    )
    gae_lambda: float = Field(0.98, ge=0, le=1.0, description="Bias/variance trade-off of the advantage estimate.")
    ent_coef: float = Field(0.01, ge=0, le=0.5, description="Bonus for exploring (keeping actions random).")
    learning_rate: float = Field(3e-4, gt=0, le=0.01, description="Step size of each update.")
    clip_range: float = Field(0.2, gt=0, le=1.0, description="How far one update may move the policy.")
    net_arch: list[int] = Field([64, 64], min_length=1, max_length=4, description="Hidden layer sizes of the network.")


class TrainConfig(_Section):
    total_timesteps: int = Field(1_000_000, ge=1_000, le=20_000_000, description="Total frames of experience.")
    device: Literal["cpu", "cuda", "auto"] = Field("cpu", description="The network is tiny, so CPU is usually fastest.")
    torch_threads: int = Field(1, ge=0, le=64, description="Torch CPU threads (0 = torch default).")
    vec_env: Literal["dummy", "subproc"] = Field("dummy", description="Run envs in one process or many.")
    eval_freq: int = Field(50_000, ge=0, description="Frames between validation checks during training (0 = off).")
    eval_episodes: int = Field(10, ge=1, le=200, description="Episodes per validation check.")
    val_seed: int = Field(1_000_000, ge=0, description="First seed of the validation episodes.")


class EvaluateConfig(_Section):
    n_episodes: int = Field(100, ge=1, le=1000, description="Test episodes per model (the 'solved' bar uses 100).")
    test_seed: int = Field(2_000_000, ge=0, description="First seed of the test episodes, kept apart from validation.")
    deterministic: bool = Field(True, description="Always pick the most likely action.")
    solved_threshold: float = Field(200.0, description="Mean score counted as solved (Gymnasium's convention).")


# --- whole experiment --------------------------------------------------------


class ExperimentConfig(_Section):
    name: str = Field("custom", description="Short label for the run.")
    description: str = Field("", description="One line saying what this configuration tests.")
    seed: int = Field(0, ge=0, description="Training seed (network weights, env starts, exploration).")
    env: EnvConfig = EnvConfig()
    reward: RewardConfig = RewardConfig()
    ppo: PPOConfig = PPOConfig()
    train: TrainConfig = TrainConfig()
    evaluate: EvaluateConfig = EvaluateConfig()

    @model_validator(mode="after")
    def _check_consistency(self) -> ExperimentConfig:
        rollout = self.ppo.n_steps * self.env.n_envs
        if self.ppo.batch_size > rollout:
            raise ValueError(f"ppo.batch_size ({self.ppo.batch_size}) exceeds n_steps × n_envs ({rollout})")
        return self

    def theory_notes(self) -> list[str]:
        """Plain-language warnings where a setting breaks a guarantee or a known pitfall."""
        r, notes = self.reward, []
        if r.progress.enabled and abs(r.progress.gamma - self.ppo.gamma) > 1e-9:
            notes.append(
                f"Progress shaping uses gamma {r.progress.gamma} but PPO uses {self.ppo.gamma}. "
                "The 'cannot change the best behaviour' guarantee only holds when they match."
            )
        if r.time_penalty.enabled:
            notes.append(
                "The time fee is not potential-based: it does change which behaviour is best "
                "(it rewards finishing sooner). That is intended, but it is not 'free' shaping."
            )
        if r.hover_bonus.enabled:
            limit = self.env.max_episode_steps * r.hover_bonus.bonus
            notes.append(
                f"Hover bonus can pay up to {limit:,.0f} per episode by hovering until the timeout, "
                "far more than a landing (+100 to +300). Expect reward hacking."
            )
        if self.train.total_timesteps < 500_000:
            notes.append("Under 500k frames PPO usually has not learned to land yet; treat results as a preview.")
        return notes

    def fingerprint(self) -> str:
        """Short hash of every setting that affects results (not the name or description)."""
        payload = self.model_dump(exclude={"name", "description"})
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


# --- loading -----------------------------------------------------------------


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return data


def parse_override(text: str) -> tuple[str, Any]:
    """Parse ``a.b.c=value``; the value is read as YAML, so ``0.1``, ``true`` and ``[64, 64]`` work."""
    key, sep, raw = text.partition("=")
    if not sep or not key.strip():
        raise ValueError(f"Override {text!r} must look like section.key=value")
    return key.strip(), yaml.safe_load(raw)


def _apply_override(data: dict[str, Any], dotted_key: str, value: Any) -> dict[str, Any]:
    *parents, leaf = dotted_key.split(".")
    nested: dict[str, Any] = {leaf: value}
    for key in reversed(parents):
        nested = {key: nested}
    return _deep_merge(data, nested)


def list_presets() -> list[str]:
    """Preset names in display order (the ``order`` key in each file)."""
    entries = [(_read_yaml(p).get("order", 99), p.stem) for p in PRESET_DIR.glob("*.yaml")]
    return [name for _, name in sorted(entries)]


def preset_path(name: str) -> Path:
    path = PRESET_DIR / f"{name}.yaml"
    if not path.exists():
        raise ValueError(f"Unknown preset {name!r}; choose from {list_presets()}")
    return path


def build_config(
    preset: str | None = None,
    overrides: dict[str, Any] | list[str] | None = None,
    config_file: str | Path | None = None,
) -> ExperimentConfig:
    """Defaults, then a preset, then a YAML file, then ``a.b.c`` overrides (last wins)."""
    data: dict[str, Any] = {}
    if preset:
        preset_data = _read_yaml(preset_path(preset))
        preset_data.pop("order", None)
        data = _deep_merge(data, preset_data)
    if config_file:
        data = _deep_merge(data, _read_yaml(Path(config_file)))
    if isinstance(overrides, list):
        overrides = dict(parse_override(o) for o in overrides)
    for key, value in (overrides or {}).items():
        data = _apply_override(data, key, value)
    return ExperimentConfig.model_validate(data)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load a complete config saved with a run."""
    return ExperimentConfig.model_validate(_read_yaml(Path(path)))


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.model_dump(), fh, sort_keys=False)

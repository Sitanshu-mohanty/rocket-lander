"""Configuration: presets, overrides and validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from rocket_lander.config import (
    ExperimentConfig,
    build_config,
    list_presets,
    load_config,
    parse_override,
    save_config,
)


def test_presets_are_listed_in_display_order():
    assert list_presets() == ["default", "time_penalty", "hover_hack", "progress_only", "fixed", "quick_demo"]


@pytest.mark.parametrize("name", list_presets())
def test_every_preset_is_valid_and_named(name):
    cfg = build_config(name)
    assert cfg.name == name
    assert cfg.description


@pytest.mark.parametrize(
    "preset, terms",
    [
        ("default", set()),
        ("time_penalty", {"time_penalty"}),
        ("hover_hack", {"hover_bonus"}),
        ("progress_only", {"progress"}),
        ("fixed", {"progress", "time_penalty"}),
    ],
)
def test_presets_enable_exactly_their_reward_terms(preset, terms):
    reward = build_config(preset).reward
    enabled = {name for name in ("time_penalty", "hover_bonus", "progress") if getattr(reward, name).enabled}
    assert enabled == terms


def test_presets_only_differ_in_reward_except_quick_demo():
    base = build_config("default").model_dump(exclude={"name", "description", "reward"})
    for name in ("time_penalty", "hover_hack", "progress_only", "fixed"):
        assert build_config(name).model_dump(exclude={"name", "description", "reward"}) == base


def test_overrides_apply_last_and_parse_yaml_values():
    cfg = build_config("fixed", ["reward.time_penalty.penalty=0.1", "ppo.net_arch=[128, 128]", "seed=7"])
    assert cfg.reward.time_penalty.penalty == 0.1
    assert cfg.ppo.net_arch == [128, 128]
    assert cfg.seed == 7
    assert cfg.reward.progress.enabled  # the rest of the preset is kept


@pytest.mark.parametrize("bad", ["no_equals_sign", "=3"])
def test_malformed_override_is_rejected(bad):
    with pytest.raises(ValueError):
        parse_override(bad)


@pytest.mark.parametrize(
    "overrides",
    [
        {"reward.time_penalty.penalty": -1},
        {"ppo.gamma": 1.5},
        {"ppo.learnign_rate": 1e-3},  # typo: unknown keys are errors, not silently ignored
        {"ppo.batch_size": 4096, "ppo.n_steps": 16, "env.n_envs": 1},
        {"env.id": "CartPole-v1"},  # everything here reads LunarLander's physics
        {"env.id": "os:system"},  # "module:Env" ids would make Gymnasium import a module
    ],
)
def test_invalid_settings_are_rejected(overrides):
    with pytest.raises(ValidationError):
        build_config(overrides=overrides)


def test_unknown_preset_is_rejected():
    with pytest.raises(ValueError, match="Unknown preset"):
        build_config("nope")


def test_fingerprint_ignores_labels_but_not_settings():
    a = build_config("fixed")
    assert a.fingerprint() == a.model_copy(update={"name": "x", "description": "y"}).fingerprint()
    assert a.fingerprint() != build_config("fixed", {"seed": 1}).fingerprint()


def test_theory_notes_flag_gamma_mismatch_only_when_shaping_is_on():
    def mismatch_note(cfg: ExperimentConfig) -> bool:
        return any("guarantee" in note for note in cfg.theory_notes())

    assert not mismatch_note(build_config("fixed"))
    assert mismatch_note(build_config("fixed", {"ppo.gamma": 0.99}))
    assert not mismatch_note(build_config("default", {"ppo.gamma": 0.99}))


def test_config_round_trips_through_yaml(tmp_path):
    cfg = build_config("hover_hack", {"seed": 3})
    save_config(cfg, tmp_path / "config.yaml")
    assert load_config(tmp_path / "config.yaml") == cfg

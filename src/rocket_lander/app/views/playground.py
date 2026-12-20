"""Playground: pick a preset, adjust anything, train on this computer, see the result."""

from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from rocket_lander import jobs
from rocket_lander.app import components as ui
from rocket_lander.app import theme
from rocket_lander.app.data import RUNS_DIR, all_runs, reference_groups
from rocket_lander.config import ExperimentConfig, build_config, list_presets
from rocket_lander.runs import ACTIVE_STATUSES, Run

FRAME_CHOICES = [50_000, 150_000, 300_000, 500_000, 1_000_000, 1_500_000, 2_000_000, 3_000_000]
SETUP_VIEW, RUNS_VIEW = "Set up", "Your runs"
NETWORKS = {"Small (64 × 64)": [64, 64], "Medium (128 × 128)": [128, 128], "Large (256 × 256)": [256, 256]}


def _settings(base: ExperimentConfig, k: str) -> dict:
    """Every adjustable setting, starting from the preset's values. Returns dotted-key overrides."""
    r, p, t = base.reward, base.ppo, base.train
    o: dict = {}
    reward_tab, train_tab, agent_tab, test_tab = st.tabs(["Reward", "Training", "Agent (PPO)", "Testing"])

    with reward_tab:
        st.caption("Switch reward terms on or off. The game's own reward is always included.")
        a, b, c = st.columns(3, gap="medium")
        with a:
            st.markdown("**Time fee**")
            o["reward.time_penalty.enabled"] = ui.toggle(r.time_penalty, "enabled", "Charge per frame", f"{k}tp")
            o["reward.time_penalty.penalty"] = ui.number(
                r.time_penalty,
                "penalty",
                "Fee per frame",
                f"{k}tpv",
                step=0.01,
                fmt="%.3f",
                disabled=not o["reward.time_penalty.enabled"],
            )
        with b:
            st.markdown("**Hover bonus** (the bug)")
            o["reward.hover_bonus.enabled"] = ui.toggle(r.hover_bonus, "enabled", "Pay for hovering", f"{k}hb")
            o["reward.hover_bonus.bonus"] = ui.number(
                r.hover_bonus,
                "bonus",
                "Bonus per frame",
                f"{k}hbv",
                step=0.1,
                disabled=not o["reward.hover_bonus.enabled"],
            )
        with c:
            st.markdown("**Progress shaping** (the fix)")
            o["reward.progress.enabled"] = ui.toggle(r.progress, "enabled", "Pay for improving", f"{k}pr")
            off = not o["reward.progress.enabled"]
            o["reward.progress.scale"] = ui.number(
                r.progress, "scale", "Size of payment", f"{k}prs", step=0.1, disabled=off
            )
            o["reward.progress.gamma"] = ui.number(
                r.progress, "gamma", "Shaping gamma", f"{k}prg", step=0.001, fmt="%.4f", disabled=off
            )
        st.space("small")
        st.markdown("**What counts as upright and slow** (used by both the bonus and the fix)")
        a, b, _ = st.columns(3, gap="medium")
        with a:
            o["reward.upright.max_tilt"] = ui.number(r.upright, "max_tilt", "Max tilt (radians)", f"{k}ut", step=0.05)
        with b:
            o["reward.upright.max_speed"] = ui.number(r.upright, "max_speed", "Max speed", f"{k}us", step=0.05)

    with train_tab:
        a, b = st.columns(2, gap="medium")
        with a:
            choices = sorted(set(FRAME_CHOICES) | {t.total_timesteps})
            o["train.total_timesteps"] = st.select_slider(
                "Training length (frames)",
                choices,
                value=t.total_timesteps,
                format_func=lambda v: f"{v:,}",
                help=type(t).model_fields["total_timesteps"].description,
                key=f"{k}steps",
            )
            o["seed"] = ui.number(base, "seed", "Training seed", f"{k}seed")
        with b:
            o["env.n_envs"] = ui.number(base.env, "n_envs", "Parallel games", f"{k}nenv")
            o["env.max_episode_steps"] = ui.number(base.env, "max_episode_steps", "Time limit (frames)", f"{k}max")

    with agent_tab:
        st.caption("Defaults follow the Hugging Face Deep RL Course and reliably solve the game in about 1M frames.")
        a, b, c = st.columns(3, gap="medium")
        with a:
            o["ppo.learning_rate"] = ui.number(p, "learning_rate", "Learning rate", f"{k}lr", step=1e-4, fmt="%.5f")
            o["ppo.gamma"] = ui.number(p, "gamma", "Discount (gamma)", f"{k}g", step=0.001, fmt="%.4f")
            o["ppo.ent_coef"] = ui.number(p, "ent_coef", "Exploration bonus", f"{k}ent", step=0.005, fmt="%.3f")
        with b:
            o["ppo.n_steps"] = ui.number(p, "n_steps", "Frames per update (per game)", f"{k}ns", step=128)
            o["ppo.batch_size"] = ui.number(p, "batch_size", "Batch size", f"{k}bs", step=16)
            o["ppo.n_epochs"] = ui.number(p, "n_epochs", "Epochs per update", f"{k}ep")
        with c:
            o["ppo.gae_lambda"] = ui.number(p, "gae_lambda", "GAE lambda", f"{k}gl", step=0.01)
            o["ppo.clip_range"] = ui.number(p, "clip_range", "Clip range", f"{k}cr", step=0.05)
            current = next((n for n, v in NETWORKS.items() if v == p.net_arch), None)
            choice = st.selectbox(
                "Network",
                [*NETWORKS] if current else [*NETWORKS, "Custom (from preset)"],
                index=[*NETWORKS].index(current) if current else len(NETWORKS),
                help=type(p).model_fields["net_arch"].description,
                key=f"{k}net",
            )
            o["ppo.net_arch"] = NETWORKS.get(choice, p.net_arch)

    with test_tab:
        st.caption("After training, the agent is tested with every shaping term off, on start positions it never saw.")
        a, _ = st.columns(2)
        with a:
            o["evaluate.n_episodes"] = ui.number(base.evaluate, "n_episodes", "Test episodes", f"{k}neval", step=10)
    return o


def _start_training(cfg: ExperimentConfig, preset: str, modified: bool) -> None:
    """Button callback: runs before the page redraws, so it may switch the view."""
    name = f"{preset}-custom" if modified else preset
    run = jobs.launch(cfg.model_copy(update={"name": name}), RUNS_DIR, preset=preset)
    st.session_state["active_run"] = str(run.path)
    st.session_state["playground_view"] = RUNS_VIEW
    st.toast(f"Training started: {run.id}", icon=":material/rocket_launch:")


def _launch_panel(cfg: ExperimentConfig, preset: str, modified: bool) -> None:
    for note in cfg.theory_notes():
        st.info(note, icon=":material/lightbulb:")
    with st.container(border=True):
        left, right = st.columns([3, 1], vertical_alignment="center")
        with left:
            label = theme.preset_label(preset) + (" (modified)" if modified else "")
            st.markdown(
                f"**{label}**, {cfg.train.total_timesteps:,} frames, training seed {cfg.seed}, "
                f"{cfg.evaluate.n_episodes} test episodes  \n"
                f'<span class="rl-note">Trains on this computer\'s CPU in a separate process. '
                f"Config fingerprint <code>{cfg.fingerprint()}</code></span>",
                unsafe_allow_html=True,
            )
        with right:
            st.button(
                "Start training",
                type="primary",
                icon=":material/rocket_launch:",
                width="stretch",
                on_click=_start_training,
                args=(cfg, preset, modified),
            )


def _show_run(run_path: str) -> None:
    run = Run(Path(run_path))
    meta, status = run.meta(), run.status()
    cfg = run.config()
    progress = pd.DataFrame(run.progress())
    total = cfg.train.total_timesteps
    done = min(meta.get("timesteps_done", 0), total)

    head, action = st.columns([4, 1], vertical_alignment="center")
    with head:
        st.subheader(f"{theme.preset_label(meta['name'])}, seed {meta['seed']}", anchor=False)
    if status in ACTIVE_STATUSES:
        with action:
            if st.button("Stop", icon=":material/stop_circle:", width="stretch", disabled=run.stop_requested):
                run.request_stop()
                st.toast(
                    "Stopping after the current test episode…"
                    if status == "evaluating"
                    else "Stopping after the current update…"
                )

    if status == "queued":
        st.progress(0.0, text="Starting the training process…")
    elif status == "training":
        elapsed = meta.get("elapsed_s", 0.0)
        eta = elapsed / done * (total - done) if done else None
        text = f"Training: {done:,} of {total:,} frames in {elapsed / 60:.1f} min"
        text += f", about {eta / 60:.1f} min left" if eta else ""
        st.progress(done / total, text=text + (". Stopping after this update…" if run.stop_requested else ""))
    elif status == "evaluating":
        n, k = meta.get("eval_episodes_total", 1), meta.get("eval_episodes_done", 0)
        text = f"Testing with shaping off: episode {k} of {n}"
        st.progress(k / n, text=text + (". Stopping after this episode…" if run.stop_requested else ""))
    elif status == "failed":
        st.error(f"Training failed: {meta.get('error', 'unknown error')}. The full log is in `{run.log_path}`.")
    elif status == "interrupted":
        st.warning("This run stopped reporting because its process was closed. The partial files are kept.")
    elif status == "stopped":
        st.warning("Stopped early. The model so far is saved and you can watch it, but it was not tested.")

    a, b = st.columns(2, gap="medium")
    a.plotly_chart(ui.training_chart(progress, total, cfg.reward.is_shaped), width="stretch", config=ui.CHART_CONFIG)
    b.plotly_chart(ui.rate_chart(progress, total), width="stretch", config=ui.CHART_CONFIG)

    if status == "finished":
        st.subheader("Test result", anchor=False)
        group = reference_groups().get(meta.get("preset") or "")
        reference = group if group and meta.get("preset") != "quick_demo" else None
        ui.result_summary(meta["summary"], reference)
        st.page_link("views/watch.py", label="Watch this agent fly", icon=":material/play_circle:")
    ui.provenance(run)


@st.fragment(run_every=2)
def _follow_run(run_path: str) -> None:
    """Refresh every 2 s while the run is active, then hand over to a static view."""
    _show_run(run_path)
    if Run(Path(run_path)).status() not in ACTIVE_STATUSES:
        st.rerun()


def _setup_view() -> None:
    preset = (
        st.pills("Start from", list_presets(), default="fixed", key="preset", format_func=theme.preset_label) or "fixed"
    )
    base = build_config(preset)
    theme.html(f'<p class="rl-quiet">{escape(base.description)}</p>')
    with st.container(border=True):
        overrides = _settings(base, k=f"{preset}:")
    try:
        cfg = build_config(preset, overrides)
    except ValidationError as exc:
        st.error("These settings don't fit together: " + "; ".join(e["msg"] for e in exc.errors()))
        return
    _launch_panel(cfg, preset, modified=cfg.fingerprint() != base.fingerprint())


def _runs_view() -> None:
    yours = [e for e in all_runs() if e.source == "yours"]
    if not yours:
        st.info("No runs yet. Set one up and press Start training.", icon=":material/tune:")
        return
    labels = {str(e.run.path): e.label for e in yours}
    active = st.session_state.get("active_run")
    paths = list(labels)
    choice = st.selectbox("Run", paths, index=paths.index(active) if active in paths else 0, format_func=labels.get)
    st.session_state["active_run"] = choice
    if Run(Path(choice)).status() in ACTIVE_STATUSES:
        _follow_run(choice)
    else:
        _show_run(choice)


def page() -> None:
    theme.header(
        "Train your own lander",
        "Start from a preset, change anything you like, and train a fresh agent on this computer. "
        "Progress and results are read live from the run's own files.",
    )
    st.session_state.setdefault("playground_view", SETUP_VIEW)
    view = (
        st.segmented_control("View", [SETUP_VIEW, RUNS_VIEW], key="playground_view", label_visibility="collapsed")
        or SETUP_VIEW
    )
    st.space("small")
    if view == SETUP_VIEW:
        _setup_view()
    else:
        _runs_view()


page()

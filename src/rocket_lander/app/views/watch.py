"""Watch: load any trained agent and let it fly a fresh episode, live."""

from __future__ import annotations

import random
from html import escape

import streamlit as st

from rocket_lander.app import components as ui
from rocket_lander.app import theme
from rocket_lander.app.data import all_runs, model_for
from rocket_lander.config import ExperimentConfig

TEST_SEED = 2_000_000


def _new_start() -> None:
    """Button callback: runs before the widgets are drawn, so it may set the start position's value."""
    st.session_state["start_seed"] = random.randrange(TEST_SEED, TEST_SEED + 1_000_000)


def page() -> None:
    theme.header(
        "Watch an agent fly",
        "Every frame is simulated as the agent acts, so nothing here is a recording. "
        "Keep the start position and switch agents to compare them on exactly the same flight.",
    )

    entries = [e for e in all_runs(finished_only=False) if e.run.model_path.exists()]
    options = ["random"] + [str(e.run.path) for e in entries]
    labels = {"random": "Random agent (no learning)"} | {
        str(e.run.path): f"{'Reference' if e.source == 'reference' else 'Yours'}: {e.label}" for e in entries
    }
    if "start_seed" not in st.session_state:
        st.session_state["start_seed"] = TEST_SEED

    stage, panel = st.columns([1.75, 1], gap="large")
    with panel:
        choice = st.selectbox(
            "Agent", options, format_func=labels.get, index=min(1, len(options) - 1), key="watch_agent"
        )
        seed = st.number_input(
            "Start position",
            min_value=0,
            step=1,
            key="start_seed",
            help="Sets the terrain and the rocket's first push. Starts from 2,000,000 onwards are the test starts.",
        )
        speed = (
            st.segmented_control(
                "Speed", [0.5, 1.0, 2.0], default=1.0, format_func=lambda s: f"{s:g}×", key="watch_speed"
            )
            or 1.0
        )
        left, right = st.columns(2)
        fly = left.button("Fly", type="primary", icon=":material/play_arrow:", width="stretch")
        right.button("New start", icon=":material/shuffle:", width="stretch", on_click=_new_start)

        st.space("small")
        if choice == "random":
            model, cfg = None, ExperimentConfig(name="random")
            st.markdown("**Random agent**")
            theme.html('<p class="rl-quiet">Fires a random engine every frame. Every agent starts out like this.</p>')
        else:
            entry = next(e for e in entries if str(e.run.path) == choice)
            model, cfg = model_for(entry.run), entry.run.config()
            st.markdown(f"**{entry.label}**")
            theme.html(f'<p class="rl-quiet">{escape(cfg.description)}</p>')
            summary = entry.run.meta().get("summary")
            if summary:
                theme.figures(
                    theme.figure(
                        f"{summary['mean_score']:.1f}",
                        f"Mean test score over {summary['n_episodes']} test starts",
                        theme.preset_color(entry.preset),
                    )
                )
            ui.provenance(entry.run)
        st.caption("The score is the plain game score. Any shaping used in training is switched off.")

    with stage:
        if fly:
            ui.live_replay(model, cfg, int(seed), speed=float(speed))
        else:
            theme.html(f'<div class="rl-window">Press Fly to simulate start {int(seed):,}</div>')


page()

"""Fly: play the game yourself and compare with the AI on the same start position."""

from __future__ import annotations

import random
import subprocess
import sys

import pandas as pd
import streamlit as st

from rocket_lander.app import theme
from rocket_lander.app.data import HUMAN_SCORES, all_runs, model_for
from rocket_lander.envs import make_env
from rocket_lander.evaluation import model_policy, run_episode
from rocket_lander.outcomes import Outcome
from rocket_lander.play import human_config, load_attempts


@st.cache_data(show_spinner=False, max_entries=512)
def ai_score(run_path: str, seed: int) -> tuple[float, str]:
    """Let the AI fly the same start now, under the same rules as the person (computed, then cached)."""
    entry = next(e for e in all_runs(finished_only=True) if str(e.run.path) == run_path)
    env = make_env(human_config(), shaped=False)
    try:
        episode = run_episode(env, model_policy(model_for(entry.run)), seed)
    finally:
        env.close()
    return episode.score, episode.outcome


def page() -> None:
    theme.header(
        "Fly it yourself",
        "A game window opens on this computer. You get the same simulator, the same four controls and the "
        "same scoring as the AI, so your score compares directly with its score.",
    )

    a, b = st.columns([1.2, 1], gap="large")
    with a:
        st.subheader("Controls", anchor=False)
        st.markdown(
            "- **↑** or **W** fires the main engine\n"
            "- **←** and **→**, or **A** and **D**, fire the side engines\n"
            "- One engine per frame, like the AI. Holding two keys alternates between them.\n"
            "- When a round ends, **R** retries the same start, **Space** gives a new one and **Esc** closes."
        )
        if "fly_seed" not in st.session_state:
            st.session_state["fly_seed"] = random.randrange(2_000_000, 2_000_100)
        c1, c2 = st.columns([1.4, 1], vertical_alignment="bottom")
        seed = c1.number_input(
            "Start position",
            min_value=0,
            step=1,
            key="fly_seed",
            help="Use the same number in Watch to see how the AI flies it.",
        )
        if c2.button("Open game window", type="primary", icon=":material/sports_esports:", width="stretch"):
            subprocess.Popen(
                [sys.executable, "-m", "rocket_lander", "play", "--seed", str(int(seed)), "--scores", str(HUMAN_SCORES)]
            )
            st.toast("The game window is opening. Click it to give it the keyboard.", icon=":material/sports_esports:")
    with b:
        st.subheader("Scoring", anchor=False)
        theme.html(
            '<p class="rl-quiet">Moving closer to the pad, slowing down and staying level earn points, and drifting '
            "away loses them. The main engine costs 0.3 per frame and each side engine 0.03. Coming to rest pays "
            "+100 and crashing costs 100. A score of 200 or more is a solved-level landing.</p>"
        )

    st.divider()
    attempts = list(reversed(load_attempts(HUMAN_SCORES)))
    st.subheader("Your attempts", anchor=False)
    if not attempts:
        st.caption("Each finished round appears here. Refresh the page after you close the game window.")
        return
    best = max(attempts, key=lambda t: t.score)
    theme.figures(
        theme.figure(f"{best.score:+.1f}", "Your best score"),
        theme.figure(str(len(attempts)), "Rounds played"),
        theme.figure(str(sum(Outcome(t.outcome).landed for t in attempts)), "Rounds that came to rest"),
    )
    st.space("small")

    agents = [e for e in all_runs(finished_only=True) if e.preset == "fixed" or e.source == "yours"]
    if not agents:
        st.dataframe(pd.DataFrame([t.__dict__ for t in attempts]), hide_index=True, width="stretch")
        return
    labels = {str(e.run.path): f"{'Reference' if e.source == 'reference' else 'Yours'}: {e.label}" for e in agents}
    rival = st.selectbox("Compare with", list(labels), format_func=labels.get)
    rows = []
    with st.spinner("The AI is flying your start positions…"):
        for t in attempts[:20]:
            score, outcome = ai_score(rival, t.seed)
            rows.append(
                {
                    "When": t.played_at,
                    "Start": t.seed,
                    "You": t.score,
                    "Your ending": Outcome(t.outcome).label,
                    "AI": score,
                    "AI ending": Outcome(outcome).label,
                    "Difference": t.score - score,
                }
            )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={k: st.column_config.NumberColumn(format="%+.1f") for k in ("You", "AI", "Difference")},
    )
    st.caption("The AI's score for each start comes from flying it now on that start, not from a lookup.")


page()

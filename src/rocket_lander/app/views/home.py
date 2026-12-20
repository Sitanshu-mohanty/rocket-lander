"""Home: two real flights from one start, the story in three steps, and where to go next."""

from __future__ import annotations

import json

import streamlit as st

from rocket_lander.app import components as ui
from rocket_lander.app import theme
from rocket_lander.app.data import REFERENCE_DIR, model_for, reference_groups
from rocket_lander.evaluation import model_policy
from rocket_lander.outcomes import Outcome
from rocket_lander.runs import Run

STORY = [
    (
        "The reward",
        "Each frame the game scores how close, slow and level the rocket is. PPO learns to make that score go up.",
    ),
    (
        "The hack",
        "Add +1 for every frame the rocket is upright and slow. Hovering until time runs out now pays more "
        "than landing, and the agent works that out.",
    ),
    (
        "The fix",
        "Pay only for reaching a better state (potential-based shaping). There is nothing left to farm, "
        "so landing wins again.",
    ),
]


def _shared_start(a: Run, b: Run) -> int | None:
    """First test start where agent ``a`` lands on the pad and agent ``b`` runs out of time."""
    first = json.loads(a.path.joinpath("evaluation.json").read_text())["episodes"]
    second = {e["seed"]: e for e in json.loads(b.path.joinpath("evaluation.json").read_text())["episodes"]}
    for e in first:
        if e["outcome"] == Outcome.LANDED_ON_PAD and second.get(e["seed"], {}).get("outcome") == Outcome.TIMEOUT:
            return e["seed"]
    return None


@st.cache_data(show_spinner=False)
def _flights(fixed_path: str, hack_path: str) -> tuple[int, list[ui.FlightPath]] | None:
    fixed, hack = Run(REFERENCE_DIR / fixed_path), Run(REFERENCE_DIR / hack_path)
    seed = _shared_start(fixed, hack)
    if seed is None:
        return None
    return seed, [ui.fly_path(model_policy(model_for(r)), r.config(), seed) for r in (fixed, hack)]


def _hero() -> None:
    text, chart = st.columns([1, 1.25], gap="large", vertical_alignment="center")
    with text:
        theme.html(
            '<h1 class="rl-hero-title">Teach a rocket to land, then watch it learn to cheat.</h1>'
            '<p class="rl-lead">An agent learns to land purely from the reward you give it. Change that reward '
            "and it learns something else, sometimes something you never meant. Everything here runs on your "
            "computer.</p>"
        )
    if not (REFERENCE_DIR / "fixed/seed_0/model.zip").exists():
        return
    with chart:
        with st.spinner("Flying both agents from the same start…"):
            result = _flights("fixed/seed_0", "hover_hack/seed_0")
        if result is None:
            return
        seed, (fixed, hack) = result
        landed = Outcome(fixed.outcome).label.lower()
        hovered = Outcome(hack.outcome).label.lower()
        st.plotly_chart(
            ui.flight_chart(
                [
                    (f"Fixed reward: {landed} in {len(fixed.x) / ui.FPS:.1f} s", theme.preset_color("fixed"), fixed),
                    (
                        f"Hover hack: {hovered} after {len(hack.x) / ui.FPS:.0f} s",
                        theme.preset_color("hover_hack"),
                        hack,
                    ),
                ]
            ),
            width="stretch",
            config=ui.CHART_CONFIG,
        )
        st.caption(
            f"Two trained agents, flown just now from test start {seed:,}. There is one dot for every half second, "
            "so time spent hovering shows up as a dense cluster."
        )


def _story() -> None:
    steps = "".join(
        f'<div class="rl-step"><span class="rl-step-n">{i}</span><h4>{title}</h4><p>{body}</p></div>'
        for i, (title, body) in enumerate(STORY, start=1)
    )
    theme.html(f'<div class="rl-steps">{steps}</div>')


def _evidence() -> None:
    groups = reference_groups()
    if not {"default", "hover_hack", "fixed"} <= groups.keys():
        return
    default, hack, fixed = groups["default"], groups["hover_hack"], groups["fixed"]
    st.subheader("What the reference study found", anchor=False)

    def ci(g) -> str:
        return f"95% CI {g.ci[0]:.0f} to {g.ci[1]:.0f}"

    theme.figures(
        theme.figure(
            f"{default.mean:.0f}", f"Game reward, mean test score ({ci(default)})", theme.preset_color("default")
        ),
        theme.figure(f"{hack.mean:.0f}", f"Hover hack, mean test score ({ci(hack)})", theme.preset_color("hover_hack")),
        theme.figure(
            f"{hack.rate(Outcome.TIMEOUT):.0%}",
            "of hover hack test flights run out of time",
            theme.preset_color("hover_hack"),
        ),
        theme.figure(f"{fixed.mean:.0f}", f"Fixed reward, mean test score ({ci(fixed)})", theme.preset_color("fixed")),
    )
    st.caption(
        f"Read from the reference runs in `reference/`: {len(default.seeds)} training seeds per reward, tested with "
        "shaping off. The fix removes the hack and matches the plain game reward. It does not beat it."
    )


def _next_steps() -> None:
    st.subheader("Try it yourself", anchor=False)
    c1, c2, c3, c4 = st.columns(4)
    c1.page_link("views/playground.py", label="Train your own agent", icon=":material/tune:")
    c2.page_link("views/watch.py", label="Watch an agent fly", icon=":material/play_circle:")
    c3.page_link("views/compare.py", label="Compare rewards", icon=":material/insights:")
    c4.page_link("views/fly.py", label="Fly it yourself", icon=":material/sports_esports:")


def page() -> None:
    _hero()
    _story()
    st.divider()
    _evidence()
    st.divider()
    _next_steps()


page()

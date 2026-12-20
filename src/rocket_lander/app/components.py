"""Reusable pieces of the interface."""

from __future__ import annotations

import time
from dataclasses import dataclass
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from annotated_types import Ge, Gt, Le
from pydantic import BaseModel

from rocket_lander.app import theme
from rocket_lander.config import ExperimentConfig
from rocket_lander.envs import make_env
from rocket_lander.evaluation import Policy, model_policy, random_policy
from rocket_lander.outcomes import Outcome
from rocket_lander.replay import ACTION_NAMES, play_episode
from rocket_lander.runs import Run
from rocket_lander.stats import DEFAULT_SOLVED_THRESHOLD, GroupSummary

CHART_CONFIG = {"displayModeBar": False}
FPS = 50  # the game runs at 50 frames per second

# --- settings ----------------------------------------------------------------


def _bounds(model: type[BaseModel], field: str) -> tuple[float | None, float | None]:
    lo = hi = None
    for m in model.model_fields[field].metadata:
        if isinstance(m, (Ge, Gt)):
            lo = getattr(m, "ge", None) if isinstance(m, Ge) else m.gt
        elif isinstance(m, Le):
            hi = m.le
    return lo, hi


def number(
    section: BaseModel,
    field: str,
    label: str,
    key: str,
    step: float | None = None,
    fmt: str | None = None,
    disabled: bool = False,
):
    """A number input whose limits and help text come from the config schema."""
    model = type(section)
    lo, hi = _bounds(model, field)
    value = getattr(section, field)
    cast = int if isinstance(value, int) and not isinstance(value, bool) else float
    return st.number_input(
        label,
        min_value=None if lo is None else cast(lo),
        max_value=None if hi is None else cast(hi),
        value=value,
        step=None if step is None and cast is float else cast(step or 1),
        format=fmt,
        help=model.model_fields[field].description,
        key=key,
        disabled=disabled,
    )


def toggle(section: BaseModel, field: str, label: str, key: str) -> bool:
    return st.toggle(label, value=getattr(section, field), help=type(section).model_fields[field].description, key=key)


# --- charts ------------------------------------------------------------------


def solved_line(fig: go.Figure) -> None:
    fig.add_hline(
        y=200,
        line=dict(color=theme.SLATE, width=1, dash="dot"),
        annotation_text="Solved (200)",
        annotation_position="top left",
        annotation_font=dict(color=theme.SLATE, size=12),
    )


def training_chart(progress: pd.DataFrame, total: int | None = None, shaped: bool = True) -> go.Figure:
    fig = go.Figure()
    if not progress.empty:
        x = progress["timesteps"]
        fig.add_scatter(
            x=x, y=progress["score"], mode="lines", name="True game score", line=dict(color=theme.TRUE_SCORE, width=2)
        )
        if shaped:
            fig.add_scatter(
                x=x,
                y=progress["shaped_score"],
                mode="lines",
                name="Shaped reward (what the agent optimises)",
                line=dict(color=theme.SHAPED_SCORE, width=2, dash="dash"),
            )
    solved_line(fig)
    fig.update_layout(**theme.plotly_layout(height=340, title=dict(text="Score per episode, last 100 episodes")))
    fig.update_xaxes(title_text="Training frames", range=[0, total] if total else None)
    return fig


def rate_chart(progress: pd.DataFrame, total: int | None = None) -> go.Figure:
    fig = go.Figure()
    if not progress.empty:
        x = progress["timesteps"]
        fig.add_scatter(
            x=x,
            y=progress["timeout_rate"],
            mode="lines",
            name="Timed out",
            line=dict(color=theme.OUTCOME_COLORS["timeout"], width=2),
        )
        fig.add_scatter(
            x=x,
            y=progress["landed_rate"],
            mode="lines",
            name="Came to rest",
            line=dict(color=theme.OUTCOME_COLORS["landed_on_pad"], width=2),
        )
    fig.update_layout(**theme.plotly_layout(height=340, title=dict(text="How episodes end, last 100 episodes")))
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    fig.update_xaxes(title_text="Training frames", range=[0, total] if total else None)
    return fig


def outcome_bar(outcomes: dict[str, int]) -> go.Figure:
    total = max(sum(outcomes.values()), 1)
    fig = go.Figure()
    for outcome in Outcome:
        count = outcomes.get(outcome.value, 0)
        if count:
            fig.add_bar(
                x=[count / total],
                y=[""],
                width=0.6,
                orientation="h",
                name=f"{outcome.label} ({count})",
                marker=dict(color=theme.OUTCOME_COLORS[outcome.value], line=dict(color=theme.HAZE, width=2)),
                hovertemplate=f"{outcome.label}: {count} of {total}<extra></extra>",
            )
    fig.update_layout(
        **theme.plotly_layout(
            height=92,
            barmode="stack",
            showlegend=True,
            hovermode="closest",
            margin=dict(l=0, r=0, t=34, b=0),
            legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, traceorder="normal"),
        )
    )
    fig.update_xaxes(tickformat=".0%", range=[0, 1], showgrid=False, showticklabels=False)
    fig.update_yaxes(showgrid=False)
    return fig


# --- flight paths (Home) -----------------------------------------------------


@dataclass
class FlightPath:
    x: np.ndarray
    y: np.ndarray
    outcome: str
    score: float
    terrain: list[tuple[float, float]]
    pad: tuple[float, float, float]  # x1, x2, y


def fly_path(policy: Policy, cfg: ExperimentConfig, seed: int) -> FlightPath:
    """Fly one episode now, without rendering, and keep the lander's position on every frame."""
    env = make_env(cfg, shaped=False)
    try:
        obs, _ = env.reset(seed=seed)
        game = env.unwrapped
        terrain = [p[0] for p in game.sky_polys] + [game.sky_polys[-1][1]]
        pad = (game.helipad_x1, game.helipad_x2, game.helipad_y)
        xs, ys, score, done, info = [], [], 0.0, False, {}
        while not done:
            pos = game.lander.position
            xs.append(pos.x)
            ys.append(pos.y)
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            score += float(reward)
            done = terminated or truncated
    finally:
        env.close()
    return FlightPath(np.array(xs), np.array(ys), info.get("outcome", "timeout"), score, terrain, pad)


def flight_chart(paths: list[tuple[str, str, FlightPath]]) -> go.Figure:
    """Draw real flight paths over the terrain. One dot every half second, so loitering shows as a cluster."""
    fig = go.Figure()
    terrain = paths[0][2].terrain
    tx, ty = zip(*terrain, strict=True)
    fig.add_scatter(
        x=[tx[0], *tx, tx[-1]],
        y=[0, *ty, 0],
        mode="lines",
        fill="toself",
        fillcolor="#DCE3E9",
        line=dict(color="#B9C4CE", width=1),
        hoverinfo="skip",
        showlegend=False,
    )
    x1, x2, pad_y = paths[0][2].pad
    fig.add_scatter(
        x=[x1, x1, None, x2, x2],
        y=[pad_y, pad_y + 1.1, None, pad_y, pad_y + 1.1],
        mode="lines",
        line=dict(color=theme.SLATE, width=1.5),
        hoverinfo="skip",
        showlegend=False,
    )
    for name, color, p in paths:
        half_second = slice(None, None, FPS // 2)
        seconds = np.arange(len(p.x))[half_second] / FPS
        fig.add_scatter(
            x=p.x,
            y=p.y,
            mode="lines",
            line=dict(color=color, width=2),
            opacity=0.55,
            hoverinfo="skip",
            showlegend=False,
        )
        fig.add_scatter(
            x=p.x[half_second],
            y=p.y[half_second],
            mode="markers",
            name=name,
            marker=dict(color=color, size=8, line=dict(color=theme.HAZE, width=2)),
            customdata=seconds,
            hovertemplate=f"{name}<br>%{{customdata:.1f}} s<extra></extra>",
        )
    fig.update_layout(
        **theme.plotly_layout(
            height=410,
            hovermode="closest",
            margin=dict(l=0, r=0, t=8, b=0),
            legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(color=theme.INK, size=13)),
        )
    )
    fig.update_xaxes(visible=False, range=[0, 20])
    fig.update_yaxes(visible=False, range=[0, 14.2], scaleanchor="x", scaleratio=1)
    return fig


# --- results -----------------------------------------------------------------


def result_summary(summary: dict, reference: GroupSummary | None = None) -> None:
    """Headline numbers of a finished run's test evaluation, and the reference study's result for its preset."""
    n = summary["n_episodes"]
    threshold = summary.get("solved_threshold", DEFAULT_SOLVED_THRESHOLD)
    outcomes = summary["outcomes"]
    landed = outcomes.get("landed_on_pad", 0) + outcomes.get("landed_off_pad", 0)
    verdict = "Solved" if summary["solved"] else "Not solved"
    theme.figures(
        theme.figure(f"{summary['mean_score']:.1f}", f"Mean test score over {n} unseen starts, shaping off"),
        theme.figure(f"± {summary['std_score']:.1f}", "Spread (standard deviation)"),
        theme.figure(f"{landed} / {n}", "Episodes that came to rest"),
        theme.figure(verdict, f"Solved means a mean score of {threshold:g} or more"),
    )
    st.plotly_chart(outcome_bar(outcomes), width="stretch", config=CHART_CONFIG)
    if reference:
        lo, hi = reference.ci
        st.caption(
            f"Reference for this preset across {len(reference.seeds)} training seeds: "
            f"{reference.mean:.1f} (95% CI {lo:.1f} to {hi:.1f}). "
            "One run landing outside that range is normal, because the seed matters in RL."
        )


def provenance(run: Run) -> None:
    """Where a result came from, so any number on screen can be traced to its run folder."""
    meta = run.meta()
    v = meta.get("versions", {})
    with st.expander("Run details"):
        theme.details(
            {
                "Run": f"<code>{escape(run.id)}</code>",
                "Config fingerprint": f"<code>{escape(str(meta['fingerprint']))}</code>",
                "Training seed": escape(str(meta["seed"])),
                "Frames trained": f"{meta.get('timesteps_done', 0):,}",
                "Training time": f"{meta.get('elapsed_s', 0) / 60:.1f} min",
                "Libraries": escape(
                    f"torch {v.get('torch', '?')}, SB3 {v.get('stable_baselines3', '?')}, "
                    f"gymnasium {v.get('gymnasium', '?')}"
                ),
            }
        )


# --- live replay -------------------------------------------------------------

_NIGHT = np.array([int(theme.NIGHT[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)
_MOON = np.array([int(theme.MOON[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)


def tint(image: np.ndarray) -> np.ndarray:
    """Recolour the simulator's pure black sky and pure white ground to the app's night palette.

    Only those two exact colours change; the lander, flags and flames keep the game's own colours.
    """
    out = image.copy()
    out[(image == 0).all(axis=-1)] = _NIGHT
    out[(image == 255).all(axis=-1)] = _MOON
    return out


def telemetry(**items: str) -> str:
    cells = "".join(f"<span>{k}<b>{v}</b></span>" for k, v in items.items())
    return f'<div class="rl-telemetry">{cells}</div>'


def live_replay(model, cfg: ExperimentConfig, seed: int, speed: float = 1.0, frame_skip: int = 2) -> dict:
    """Run one episode now and stream the frames to the page. Returns the final numbers."""
    image = st.empty()
    status = st.empty()
    policy = model_policy(model, deterministic=True) if model is not None else random_policy(seed)
    interval = frame_skip / FPS / speed
    last, next_due = None, time.perf_counter()
    for frame in play_episode(policy, cfg, seed):
        last = frame
        if frame.step % frame_skip and not frame.outcome:
            continue
        image.image(tint(frame.image), width="stretch")
        status.markdown(
            telemetry(
                Time=f"{frame.step / FPS:.1f} s",
                Score=f"{frame.score:+.1f}",
                Engine=ACTION_NAMES[frame.action],
            ),
            unsafe_allow_html=True,
        )
        next_due += interval
        time.sleep(max(0.0, next_due - time.perf_counter()))
    outcome = Outcome(last.outcome)
    status.markdown(
        theme.tag(outcome.label, theme.OUTCOME_COLORS[outcome.value])
        + telemetry(Score=f"{last.score:+.1f}", Time=f"{last.step / FPS:.1f} s", Start=f"{seed:,}"),
        unsafe_allow_html=True,
    )
    return {"score": last.score, "frames": last.step, "outcome": outcome.value}

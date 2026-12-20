"""Compare: the multi-seed reference study, and any runs side by side."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rocket_lander.app import components as ui
from rocket_lander.app import theme
from rocket_lander.app.data import all_runs, reference_groups
from rocket_lander.outcomes import Outcome

CHART_CONFIG = ui.CHART_CONFIG


def _seed_chart(groups) -> go.Figure:
    fig = go.Figure()
    names = list(groups)
    for i, (name, g) in enumerate(groups.items()):
        lo, hi = g.ci
        fig.add_scatter(
            x=[i] * 2,
            y=[lo, hi],
            mode="lines",
            line=dict(color=theme.LAKE, width=14),
            opacity=0.18,
            hoverinfo="skip",
            showlegend=False,
        )
        fig.add_scatter(
            x=[i + 0.16] * len(g.seed_means),
            y=g.seed_means,
            mode="markers",
            showlegend=False,
            marker=dict(color=theme.LAKE, size=9, line=dict(color=theme.HAZE, width=2)),
            customdata=g.seeds,
            hovertemplate="seed %{customdata}: %{y:.1f}<extra></extra>",
        )
        fig.add_scatter(
            x=[i],
            y=[g.mean],
            mode="markers",
            showlegend=False,
            marker=dict(color=theme.INK, size=16, symbol="line-ew", line=dict(color=theme.INK, width=2.5)),
            hovertemplate=f"{theme.preset_label(name)}: mean {g.mean:.1f} (95% CI {lo:.1f} to {hi:.1f})<extra></extra>",
        )
    ui.solved_line(fig)
    fig.update_layout(
        **theme.plotly_layout(height=380, hovermode="closest", title=dict(text="Mean test score per training seed"))
    )
    fig.update_xaxes(tickvals=list(range(len(names))), ticktext=[theme.preset_label(n) for n in names], showgrid=False)
    return fig


def _outcome_chart(groups) -> go.Figure:
    fig = go.Figure()
    names = [theme.preset_label(n) for n in groups]
    for outcome in Outcome:
        rates = [g.rate(outcome) for g in groups.values()]
        if any(rates):
            fig.add_bar(
                y=names,
                x=rates,
                orientation="h",
                name=outcome.label,
                marker=dict(color=theme.OUTCOME_COLORS[outcome.value], line=dict(color=theme.HAZE, width=2)),
                hovertemplate="%{y}: %{x:.0%}<extra>" + outcome.label + "</extra>",
            )
    fig.update_layout(
        **theme.plotly_layout(
            height=380,
            barmode="stack",
            bargap=0.45,
            hovermode="closest",
            legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, traceorder="normal"),
            title=dict(text="How test episodes end, all seeds"),
        )
    )
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def _reference_section() -> None:
    groups = reference_groups()
    st.subheader("Reference study", anchor=False)
    if not groups:
        st.info(
            "No reference results yet. Create them with `rocket-lander experiment --presets default "
            "time_penalty hover_hack progress_only fixed --jobs 4`."
        )
        return
    n_seeds = max(len(g.seeds) for g in groups.values())
    n_eps = max(g.n_episodes for g in groups.values()) // n_seeds
    frames = next(e.run.meta()["total_timesteps"] for e in all_runs() if e.source == "reference")
    st.markdown(
        f'<p class="rl-quiet">Each preset was trained from scratch with {n_seeds} seeds for {frames:,} frames, '
        f"then tested on {n_eps} unseen start positions with shaping off. Each dot is one seed, the short "
        "line is the mean, and the shaded bar is the 95% confidence interval of that mean.</p>",
        unsafe_allow_html=True,
    )
    a, b = st.columns([1.1, 1], gap="large")
    a.plotly_chart(_seed_chart(groups), width="stretch", config=CHART_CONFIG)
    b.plotly_chart(_outcome_chart(groups), width="stretch", config=CHART_CONFIG)
    table = pd.DataFrame(
        {
            "Preset": theme.preset_label(name),
            "Mean score": g.mean,
            "95% CI": f"{g.ci[0]:.1f} to {g.ci[1]:.1f}",
            "Seeds solved": f"{g.seeds_solved} / {len(g.seeds)}",
            "On pad": g.rate(Outcome.LANDED_ON_PAD),
            "Timed out": g.rate(Outcome.TIMEOUT),
            "Mean frames": g.mean_frames,
        }
        for name, g in groups.items()
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Mean score": st.column_config.NumberColumn(format="%.1f"),
            "On pad": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "Timed out": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "Mean frames": st.column_config.NumberColumn(format="%.0f"),
        },
    )


def _runs_section() -> None:
    st.subheader("Compare runs", anchor=False)
    entries = all_runs(finished_only=True)
    if not entries:
        st.caption("No finished runs yet. Train one in Playground and it will appear here.")
        return
    labels = {str(e.run.path): f"{'Reference' if e.source == 'reference' else 'Yours'}: {e.label}" for e in entries}
    default = [p for p in labels if "seed 0" in labels[p] and "Reference" in labels[p]][:3]
    chosen = st.multiselect("Runs", list(labels), default=default, format_func=labels.get)
    if not chosen:
        return
    fig, rows = go.Figure(), []
    for path in chosen:
        entry = next(e for e in entries if str(e.run.path) == path)
        progress = pd.DataFrame(entry.run.progress())
        if not progress.empty:
            fig.add_scatter(
                x=progress["timesteps"],
                y=progress["score"],
                mode="lines",
                name=entry.label,
                line=dict(color=theme.preset_color(entry.preset), width=2),
            )
        s = entry.run.meta()["summary"]
        rows.append(
            {
                "Run": labels[path],
                "Mean test score": s["mean_score"],
                "Std": s["std_score"],
                "Landed on pad": s["outcomes"].get("landed_on_pad", 0) / s["n_episodes"],
                "Timed out": s["outcomes"].get("timeout", 0) / s["n_episodes"],
                "Fingerprint": entry.run.meta()["fingerprint"],
            }
        )
    ui.solved_line(fig)
    fig.update_layout(**theme.plotly_layout(height=360, title=dict(text="True game score while training")))
    fig.update_xaxes(title_text="Training frames")
    st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "Mean test score": st.column_config.NumberColumn(format="%.1f"),
            "Std": st.column_config.NumberColumn(format="%.1f"),
            "Landed on pad": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "Timed out": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
        },
    )
    st.caption("Runs from the same preset share a colour. Two runs with the same fingerprint used identical settings.")


def page() -> None:
    theme.header(
        "Compare rewards",
        "Each reward is judged across several training seeds, because one lucky or unlucky run proves little.",
    )
    _reference_section()
    st.divider()
    _runs_section()


page()

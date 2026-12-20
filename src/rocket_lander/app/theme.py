"""Visual language of the app: one calm daylight palette, used on every page.

The pages use a light palette and the simulator frame is the only dark surface.
Colours carry meaning and never change between pages: the true game score is always blue, the shaped reward the agent
optimised is always orange, and each way an episode can end has one colour.
Data colours come from a categorical set checked for colour-vision deficiency
and contrast against the page background.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st

STATIC_DIR = Path(__file__).with_name("static")

# --- palette -----------------------------------------------------------------

HAZE = "#EEF2F5"  # page
PANEL = "#F8FAFB"  # inputs and raised surfaces
RULE = "#D2DAE1"  # hairlines and container borders
CONTROL_EDGE = "#7F8C9A"  # input outlines (3:1 against the page)
INK = "#1C2836"  # text
SLATE = "#536173"  # secondary text (5.6:1 against the page)
LAKE = "#2C6A8F"  # the single interface accent: primary buttons, focus, selection
NIGHT = "#121A26"  # the simulator window
MOON = "#C7CFD8"  # terrain inside the simulator window

TRUE_SCORE = "#257DE0"
SHAPED_SCORE = "#F47230"

OUTCOME_COLORS = {
    "landed_on_pad": "#008A17",
    "landed_off_pad": "#00B894",
    "crashed": "#EC4647",
    "out_of_bounds": "#6A4CE2",
    "timeout": "#F2A600",
}

PRESET_COLORS = {
    "default": "#257DE0",
    "time_penalty": "#00B894",
    "hover_hack": "#F47230",
    "progress_only": "#6A4CE2",
    "fixed": "#008A17",
    "quick_demo": "#EE7FAC",
}

FONT = "Atkinson Hyperlegible Next"
MONO = "Atkinson Hyperlegible Mono"

# Passed to `streamlit run` by the launcher, so the theme lives in code, in one place.
STREAMLIT_THEME = {
    "theme.base": "light",
    "theme.primaryColor": LAKE,
    "theme.backgroundColor": HAZE,
    "theme.secondaryBackgroundColor": PANEL,
    "theme.textColor": INK,
    "theme.linkColor": LAKE,
    "theme.borderColor": RULE,
    "theme.dataframeBorderColor": RULE,
    "theme.dataframeHeaderBackgroundColor": PANEL,
    "theme.font": f"'{FONT}', system-ui, sans-serif",
    "theme.codeFont": f"'{MONO}', ui-monospace, monospace",
    "theme.codeBackgroundColor": "#E3E9EE",
    "theme.codeTextColor": INK,
    "theme.blueBackgroundColor": "#DDE9F0",
    "theme.blueTextColor": "#21516E",
    "theme.blueColor": LAKE,
    "theme.baseRadius": "0.5rem",
    "theme.buttonRadius": "0.5rem",
    "theme.showWidgetBorder": "true",
    "server.enableStaticServing": "true",
    "client.toolbarMode": "minimal",
}

_FONT_URL = "app/static/fonts"

_CSS = f"""
<style>
@font-face {{ font-family: '{FONT}'; src: url('{_FONT_URL}/AtkinsonHyperlegibleNext.woff2') format('woff2');
             font-weight: 200 800; font-display: swap; }}
@font-face {{ font-family: '{MONO}'; src: url('{_FONT_URL}/AtkinsonHyperlegibleMono.woff2') format('woff2');
             font-weight: 400 500; font-display: swap; }}

:root {{ --rl-ink: {INK}; --rl-slate: {SLATE}; --rl-rule: {RULE}; --rl-lake: {LAKE};
        --rl-panel: {PANEL}; --rl-night: {NIGHT}; }}

.block-container {{ max-width: 1120px; padding-top: 4.5rem; padding-bottom: 5rem; }}
p, li {{ line-height: 1.6; }}

/* type scale, ratio 1.25 from a 16px body */
h1 {{ font-size: 2.44rem !important; font-weight: 650 !important; letter-spacing: -0.022em;
      line-height: 1.12 !important; padding-bottom: 0 !important; }}
h2 {{ font-size: 1.56rem !important; font-weight: 620 !important; letter-spacing: -0.012em; }}
h3 {{ font-size: 1.25rem !important; font-weight: 620 !important; letter-spacing: -0.006em; }}
h4 {{ font-size: 1rem !important; font-weight: 650 !important; }}

.rl-lead {{ color: var(--rl-slate); font-size: 1.125rem; line-height: 1.6; max-width: 40rem;
           margin: .6rem 0 2rem 0; }}
.rl-hero-title {{ font-size: clamp(2.2rem, 4.6vw, 3.4rem); font-weight: 680; line-height: 1.04;
                 letter-spacing: -0.03em; color: var(--rl-ink); max-width: 15ch; margin: 0; }}
.rl-note {{ color: var(--rl-slate); font-size: .875rem; }}
.rl-quiet {{ color: var(--rl-slate); }}

/* The story on Home is a real sequence, so it gets a numbered rail. */
.rl-steps {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 2.5rem;
            border-top: 1px solid var(--rl-rule); padding-top: 1.4rem; margin: .5rem 0 1rem 0; }}
.rl-step-n {{ font-variant-numeric: tabular-nums; color: var(--rl-lake); font-weight: 650; font-size: .95rem; }}
.rl-step h4 {{ margin: .2rem 0 .4rem 0; padding: 0; }}
.rl-step p {{ color: var(--rl-slate); margin: 0; font-size: .95rem; }}
@media (max-width: 760px) {{ .rl-steps {{ grid-template-columns: 1fr; gap: 1.4rem; }} }}

/* Figures: a number with its plain-language meaning beside it, not KPI tiles. */
.rl-figures {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(13rem, 1fr)); gap: 1.5rem 2.5rem;
               margin-bottom: .75rem; }}
.rl-figure {{ display: flex; flex-direction: column; gap: .15rem; }}
.rl-figure-value {{ font-size: 2rem; font-weight: 620; letter-spacing: -0.02em;
                   font-variant-numeric: tabular-nums; color: var(--rl-ink); line-height: 1.1; }}
.rl-figure-label {{ color: var(--rl-slate); font-size: .9rem; line-height: 1.45; }}
.rl-swatch {{ display: inline-block; width: .7rem; height: .7rem; border-radius: 3px;
             margin-right: .45rem; vertical-align: baseline; }}

/* Outcome tag: a colour dot plus the outcome's name, so colour never stands alone. */
.rl-tag {{ display: inline-flex; align-items: center; gap: .45rem; padding: .15rem .65rem .15rem .55rem;
          border-radius: 999px; background: {PANEL}; border: 1px solid var(--rl-rule);
          font-size: .875rem; font-weight: 600; color: var(--rl-ink); }}
.rl-tag i {{ width: .55rem; height: .55rem; border-radius: 50%; display: inline-block; }}

/* The simulator window. */
.rl-window {{ background: var(--rl-night); border-radius: 14px; aspect-ratio: 3 / 2; display: flex;
             align-items: center; justify-content: center; color: #AEB9C5; font-size: .95rem; }}
[data-testid="stImage"] img {{ border-radius: 14px; }}
.rl-telemetry {{ display: flex; flex-wrap: wrap; gap: .4rem 2rem; margin-top: .75rem;
                font-variant-numeric: tabular-nums; }}
.rl-telemetry span {{ color: var(--rl-slate); font-size: .875rem; }}
.rl-telemetry b {{ color: var(--rl-ink); font-weight: 620; margin-left: .35rem; }}

/* Run details: a small definition list instead of a dotted string. */
.rl-details {{ display: grid; grid-template-columns: max-content 1fr; gap: .2rem 1.2rem; margin: .6rem 0 0 0;
              font-size: .85rem; color: var(--rl-slate); }}
.rl-details dt {{ color: var(--rl-slate); }}
.rl-details dd {{ margin: 0; color: var(--rl-ink); overflow-wrap: anywhere; }}
.rl-details code {{ font-size: .8rem; padding: 0 .25rem; }}

/* Controls: outlines strong enough to see (WCAG 1.4.11), focus always visible. */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {{
    border-color: {CONTROL_EDGE} !important; }}
:focus-visible {{ outline: 2px solid var(--rl-lake) !important; outline-offset: 2px; }}
[data-testid="stMetricValue"] {{ font-variant-numeric: tabular-nums; font-weight: 620; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: var(--rl-slate) !important;
    opacity: 1 !important; }}
hr {{ margin: 1.5rem 0 !important; border-color: var(--rl-rule) !important; }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
"""


def apply() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def header(title: str, lead: str) -> None:
    st.title(title, anchor=False)
    html(f'<p class="rl-lead">{lead}</p>')


def tag(text: str, color: str) -> str:
    return f'<span class="rl-tag"><i style="background:{color}"></i>{escape(text)}</span>'


def figure(value: str, label: str, color: str | None = None) -> str:
    swatch = f'<span class="rl-swatch" style="background:{color}"></span>' if color else ""
    return (
        f'<div class="rl-figure"><span class="rl-figure-value">{escape(value)}</span>'
        f'<span class="rl-figure-label">{swatch}{escape(label)}</span></div>'
    )


def figures(*items: str) -> None:
    html(f'<div class="rl-figures">{"".join(items)}</div>')


def details(rows: dict[str, str]) -> None:
    body = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows.items())
    html(f'<dl class="rl-details">{body}</dl>')


def preset_label(name: str) -> str:
    return name.replace("_", " ").capitalize()


def preset_color(name: str | None) -> str:
    return PRESET_COLORS.get(name or "", SLATE)


def plotly_layout(**overrides) -> dict:
    axis = dict(
        gridcolor=RULE,
        zerolinecolor=RULE,
        linecolor=RULE,
        tickfont=dict(color=SLATE, size=12),
        title_font=dict(color=SLATE, size=12),
    )
    layout = dict(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=f"{FONT}, system-ui, sans-serif", color=INK, size=13),
        title=dict(font=dict(size=15, color=INK), x=0, xanchor="left", pad=dict(l=0)),
        margin=dict(l=8, r=8, t=44, b=8),
        legend=dict(
            orientation="h", yanchor="top", y=-0.2, x=0, bgcolor="rgba(0,0,0,0)", font=dict(color=SLATE, size=12)
        ),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=RULE, font=dict(color=INK, family=FONT, size=13)),
        xaxis=axis,
        yaxis=axis,
        hovermode="x unified",
    )
    for key, value in overrides.items():
        layout[key] = {**layout[key], **value} if isinstance(value, dict) and key in layout else value
    return layout

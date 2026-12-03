"""Plotly charts for the dashboard.

Colours were checked with the data-visualisation palette validator:
* single-series bars/lines: one teal (#009688)
* priority (ordered Low -> Critical): one hue, light -> dark (ordinal ramp, passes)
* tone: diverging coral / grey midpoint / teal (values are always labelled on the bars)
Thin marks, rounded bar ends, recessive grid, values as text, hover on every mark.
"""
from __future__ import annotations

import pandas as pd

SERIES = "#009688"
PRIORITY_COLORS = {"Low": "#EFA08A", "Medium": "#DF6E52", "High": "#BE452B",
                   "Critical": "#7E240D", "Not available": "#C8CFD1"}
TONE_COLORS = {"Negative": "#D9573B", "Neutral": "#A3ADB0", "Positive": "#009688",
               "Not available": "#C8CFD1"}
TEXT, MUTED, GRID = "#30383A", "#5F6A6D", "#E3EAEA"  # axis text 5.2:1 on white


def _go():
    import plotly.graph_objects as go  # imported lazily so the rest of the app works without it
    return go


def _layout(fig, height: int = 320, legend: bool = False):
    fig.update_layout(
        height=height, margin=dict(l=8, r=16, t=8, b=8), showlegend=legend,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
        font=dict(family="sans-serif", size=13, color=TEXT), barcornerradius=4,
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=GRID, font=dict(color=TEXT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID,
                     tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID,
                     tickfont=dict(color=MUTED))
    return fig


def _labels(df: pd.DataFrame) -> list[str]:
    return [f"{t:,} ({s:.0%})" for t, s in zip(df["tickets"], df["share"])]


def category_bar(cat: pd.DataFrame):
    go = _go()
    d = cat.iloc[::-1]  # largest at the top of a horizontal bar chart
    fig = go.Figure(go.Bar(
        x=d["tickets"], y=d["label"], orientation="h", marker_color=SERIES,
        text=_labels(d), textposition="outside", textfont=dict(color=TEXT), cliponaxis=False,
        hovertemplate="%{y}: %{x:,} tickets<extra></extra>"))
    top = float(d["tickets"].max()) if len(d) else 1.0
    # leave room after the longest bar so its "626 (21%)" label is never cut off
    fig.update_xaxes(title=None, showgrid=True, range=[0, top * 1.18])
    return _layout(fig, height=max(240, 38 * len(d) + 40))


def ordered_bar(df: pd.DataFrame, colors: dict[str, str]):
    go = _go()
    fig = go.Figure(go.Bar(
        x=df["label"], y=df["tickets"],
        marker=dict(color=[colors.get(lbl, SERIES) for lbl in df["label"]],
                    line=dict(color="#FFFFFF", width=2)),
        text=_labels(df), textposition="outside", textfont=dict(color=TEXT), cliponaxis=False,
        hovertemplate="%{x}: %{y:,} tickets<extra></extra>"))
    top = float(df["tickets"].max()) if len(df) else 1.0
    fig.update_yaxes(title=None, range=[0, top * 1.15])  # room for the labels above bars
    return _layout(fig)


def priority_bar(pr: pd.DataFrame):
    return ordered_bar(pr, PRIORITY_COLORS)


def tone_bar(tn: pd.DataFrame):
    return ordered_bar(tn, TONE_COLORS)


def volume_line(vol: pd.DataFrame, unit: str):
    go = _go()
    partial = vol["is_partial"] if "is_partial" in vol else pd.Series(False, index=vol.index)
    fig = go.Figure(go.Scatter(
        x=vol["period"], y=vol["tickets"], mode="lines+markers",
        line=dict(color=SERIES, width=2),
        # incomplete first/last periods: hollow markers, so a short week isn't read as a drop
        marker=dict(size=9, color=["#FFFFFF" if p else SERIES for p in partial],
                    line=dict(color=SERIES, width=2)),
        customdata=["incomplete " + unit if p else "" for p in partial],
        hovertemplate=f"{unit.title()} of %{{x|%d %b %Y}}: %{{y:,}} tickets "
                      "%{customdata}<extra></extra>"))
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(title=f"Tickets per {unit}", rangemode="tozero")
    return _layout(fig)


def category_priority_stacked(tab: pd.DataFrame):
    go = _go()
    d = tab.loc[tab.sum(axis=1).sort_values().index]  # largest category at the top
    fig = go.Figure()
    for level in tab.columns:
        fig.add_bar(y=d.index, x=d[level], name=level, orientation="h",
                    marker=dict(color=PRIORITY_COLORS[level], line=dict(color="#FFFFFF", width=2)),
                    hovertemplate=f"%{{y}} · {level}: %{{x:,}} tickets<extra></extra>")
    fig.update_layout(barmode="stack", legend_traceorder="normal")  # Low…Critical, as stacked
    fig.update_xaxes(title=None, rangemode="tozero")
    return _layout(fig, height=max(260, 38 * len(d) + 70), legend=True)


def phrases_bar(ph: pd.DataFrame):
    return category_bar(ph.rename(columns={"phrase": "label"}))

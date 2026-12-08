"""Plotly figures for the dashboard (all data comes from inspection results)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .styles import FONT, PALETTE, STATUS_COLORS

GRID = "#e8ebef"
LAYOUT = dict(
    paper_bgcolor="#ffffff",
    plot_bgcolor="#ffffff",
    font=dict(family=FONT, color=PALETTE["text"], size=11),
    margin=dict(l=8, r=8, t=34, b=8),
    legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1,
                font=dict(size=10.5)),
    hoverlabel=dict(bgcolor="#ffffff", bordercolor=PALETTE["border"], font=dict(family=FONT, size=11)),
)
PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}


def _style(fig, title=None, height=300):
    fig.update_layout(**LAYOUT, height=height)
    if title:
        fig.update_layout(title=dict(text=title, x=0, xanchor="left", y=0.98,
                                     font=dict(size=12, color=PALETTE["navy"], family=FONT)))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=PALETTE["border"], linecolor=PALETTE["border"],
                     tickfont=dict(size=10, color=PALETTE["muted"]))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=PALETTE["border"], linecolor=PALETTE["border"],
                     tickfont=dict(size=10, color=PALETTE["muted"]))
    return fig


def status_distribution(counts: dict) -> go.Figure:
    """One stacked bar over every JSON entry: present / absent / uncertain / not inspectable."""
    parts = [("Present", counts["present"], STATUS_COLORS["PRESENT"]),
             ("Absent", counts["absent"], STATUS_COLORS["ABSENT"]),
             ("Uncertain", counts["uncertain"], STATUS_COLORS["UNCERTAIN"]),
             ("Not inspectable in this view", counts["not_inspectable"], "#c3c9d2")]
    fig = go.Figure()
    for name, v, c in parts:
        fig.add_bar(y=["JSON entries"], x=[v], name=f"{name} ({v})", orientation="h", marker_color=c,
                    text=[v if v else ""], textposition="inside", insidetextanchor="middle",
                    textfont=dict(color="#ffffff", size=11), hovertemplate=f"{name}: %{{x}}<extra></extra>")
    fig.update_layout(barmode="stack", bargap=0.35, showlegend=False)  # HTML legend below (wraps cleanly)
    fig.update_yaxes(visible=False)
    fig.update_xaxes(range=[0, counts["total_in_json"]], dtick=4, showgrid=False)
    _style(fig, None, 96)
    fig.update_layout(margin=dict(l=4, r=4, t=4, b=4))
    return fig


def family_bars(fam_df: pd.DataFrame) -> go.Figure:
    df = fam_df[fam_df["expected_visible"] > 0]
    fig = go.Figure()
    for col, name, color in [("detected", "Present", PALETTE["present"]),
                             ("missing", "Absent", PALETTE["absent"]),
                             ("uncertain", "Uncertain", PALETTE["uncertain"])]:
        fig.add_bar(y=df["family"], x=df[col], name=name, orientation="h", marker_color=color)
    fig.update_layout(barmode="stack", bargap=0.4)
    fig.update_xaxes(dtick=1)
    return _style(fig, "Inspectable instances per family", max(200, 70 + 34 * len(df)))


STAGE_LABELS = {"edge_support": "edge", "completeness": "contour", "edge_vs_peers": "edge vs peers",
                "completeness_vs_peers": "contour vs peers", "size_consistency": "size consistency",
                "at_measured_size": "at measured size", "strongest_cue": "strongest cue"}


def evidence_bars(contrib: dict) -> go.Figure:
    k = [x for x in contrib if isinstance(contrib[x], (int, float)) and not isinstance(contrib[x], bool)]
    v = [contrib[x] for x in k]
    lim = contrib.get("limiting_stage")
    colors = [PALETTE["warning"] if x == lim else PALETTE["accent"] for x in k]
    fig = go.Figure(go.Bar(x=v, y=[STAGE_LABELS.get(x, x) for x in k], orientation="h", marker_color=colors,
                           text=[f"{x:.2f}" for x in v], textposition="outside", cliponaxis=False))
    fig.update_xaxes(range=[0, 1.12], dtick=0.25)
    fig = _style(fig, "Consistency stages (score = minimum; limiting stage in amber)", 240)
    fig.update_layout(title_font_size=11)
    return fig


def position_scatter(df: pd.DataFrame, magnify: float = 3.0) -> go.Figure:
    d = df.dropna(subset=["detected_x"])
    fig = go.Figure()
    fig.add_scatter(x=d["expected_x"], y=d["expected_y"], mode="markers", name="CAD nominal",
                    marker=dict(color=PALETTE["cad"], size=10, symbol="circle-open", line=dict(width=2)))
    tip_x = d["expected_x"] + (d["detected_x"] - d["expected_x"]) * magnify
    tip_y = d["expected_y"] + (d["detected_y"] - d["expected_y"]) * magnify
    warn = d["geometric_status"] != "WITHIN_TOLERANCE"
    fig.add_scatter(x=tip_x, y=tip_y, mode="markers+text", name=f"Measured (deviation ×{magnify:g})",
                    text=d["component_id"].astype(str), textposition="top center",
                    textfont=dict(size=10, color=PALETTE["muted"]),
                    marker=dict(color=np.where(warn, PALETTE["warning"], PALETTE["present"]), size=8))
    for (_, r), tx, ty in zip(d.iterrows(), tip_x, tip_y):
        fig.add_annotation(x=tx, y=ty, ax=r["expected_x"], ay=r["expected_y"], xref="x", yref="y",
                           axref="x", ayref="y", showarrow=True, arrowhead=2, arrowwidth=1.3,
                           arrowcolor=PALETTE["warning"] if r["geometric_status"] != "WITHIN_TOLERANCE"
                           else PALETTE["present"])
    fig.update_yaxes(autorange="reversed", scaleanchor="x", title=dict(text="y (px)", font=dict(size=10)))
    fig.update_xaxes(title=dict(text="x (px)", font=dict(size=10)))
    return _style(fig, "Nominal vs measured position (registered px, image y-down)", 460)


def deviation_bars(df: pd.DataFrame, col: str, tol: float, title: str, unit: str) -> go.Figure:
    d = df.dropna(subset=[col]).sort_values(col, ascending=False)
    colors = [PALETTE["warning"] if v > tol else PALETTE["present"] for v in d[col]]
    fig = go.Figure(go.Bar(x=d["component_id"].astype(str) + " · " + d["component_name"].str.slice(0, 16),
                           y=d[col], marker_color=colors))
    fig.add_hline(y=tol, line_dash="dash", line_color=PALETTE["absent"], line_width=1,
                  annotation_text=f"tolerance {tol:g}{unit}", annotation_font_color=PALETTE["absent"],
                  annotation_font_size=10)
    fig.update_yaxes(title=dict(text=unit.strip(), font=dict(size=10)))
    fig.update_xaxes(tickangle=-40)
    return _style(fig, title, 320)


def zoomable_image(img_rgb: np.ndarray, height: int = 640) -> go.Figure:
    fig = px.imshow(img_rgb)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(**{**LAYOUT, "margin": dict(l=0, r=0, t=0, b=0), "paper_bgcolor": "#f7f8fa"},
                      height=height, dragmode="pan")
    return fig


def timing_bars(timings: dict) -> go.Figure:
    k = [x for x in timings if x != "total"]
    fig = go.Figure(go.Bar(x=[timings[x] for x in k], y=[x.replace("_", " ") for x in k], orientation="h",
                           marker_color=PALETTE["accent"], text=[f"{timings[x]:.1f}s" for x in k],
                           textposition="outside", cliponaxis=False))
    fig.update_xaxes(title=dict(text="seconds", font=dict(size=10)))
    return _style(fig, f"Processing stages (total {timings.get('total', 0):.1f} s)", 230)

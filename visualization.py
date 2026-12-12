"""
visualization.py
================

Plotly figures for the interactive application and matplotlib renderings for
PNG export (no browser/Chrome dependency).

Visual conventions
------------------
Peak 1 theoretical profile  blue   #257de0
Peak 2 theoretical profile  orange #f47230
Combined (recorded) signal  dark grey #2b2b2b
Integration baseline        grey   #8c8c8c
Dropline (boundary)         green  #00a383, dashed
Area assigned to peak 1     translucent blue fill
Area assigned to peak 2     translucent orange fill
P1 signal assigned to P2    blue hatching ("lost by P1")
P2 signal assigned to P1    orange hatching ("gained by P1")
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from integration_engine import STATUS_VALLEY, STATUS_SHOULDER, STATUS_NON_INTEGRABLE

C_P1 = "#257de0"
C_P2 = "#f47230"
C_SIG = "#2b2b2b"
C_BASE = "#8c8c8c"
C_DROP = "#00a383"
C_REF = "#6a4ce2"
C_GRID = "#e6e6e6"
C_TEXT = "#191919"
C_TEXT2 = "#666666"
F_P1 = "rgba(37,125,224,0.16)"
F_P2 = "rgba(244,114,48,0.16)"
STATUS_COLORS = {"Valley": "#257de0", "Shoulder": "#f2a600", "Non-integrable": "#9c9c9c"}
DIVERGING = [[0.0, "#1f5fae"], [0.5, "#f2f2f2"], [1.0, "#c4511a"]]

PLOTLY_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "modeBarButtonsToAdd": ["drawline", "eraseshape"],
    "toImageButtonOptions": {"format": "png", "scale": 3, "filename": "chromatogram"},
}


@dataclass
class DisplayOptions:
    show_p1: bool = True
    show_p2: bool = True
    show_signal: bool = True
    show_baseline: bool = True
    show_dropline: bool = True
    show_integrated_fill: bool = True
    show_gain_loss: bool = True
    show_maxima: bool = True
    show_zero_bias_ref: bool = False
    show_noise_free: bool = False
    hovermode: str = "x unified"
    zoom: str = "Peak cluster"
    height: int = 640
    uirevision: str = "keep"


def _layout(fig, height, title=None, hovermode="x unified"):
    fig.update_layout(
        height=height, template="simple_white", hovermode=hovermode,
        margin=dict(l=70, r=20, t=50 if title else 20, b=55),
        font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color=C_TEXT),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                    font=dict(size=12), groupclick="toggleitem"),
        title=dict(text=title, x=0, font=dict(size=15)) if title else None,
        plot_bgcolor="white", paper_bgcolor="white",
    )
    fig.update_xaxes(showgrid=True, gridcolor=C_GRID, zeroline=False, ticks="outside",
                     showline=True, linecolor="#bdbdbd", showspikes=True, spikemode="across",
                     spikethickness=1, spikedash="dot", spikecolor="#999999")
    fig.update_yaxes(showgrid=True, gridcolor=C_GRID, zeroline=False, ticks="outside",
                     showline=True, linecolor="#bdbdbd")
    return fig


def _polygon(x, top, bottom):
    return np.concatenate([x, x[::-1]]), np.concatenate([top, bottom[::-1]])


def _sel(t, a, b):
    return (t >= a) & (t <= b)


def _segment(t, y, a, b):
    """Samples of y on [a, b] including linearly interpolated end points."""
    m = (t > a) & (t < b)
    xs = np.concatenate([[a], t[m], [b]])
    ys = np.interp(xs, t, y)
    return xs, ys


def zoom_range(r, mode: str):
    """x/y ranges for a zoom preset (None = autoscale)."""
    t = r.chrom.t
    ig = r.integ
    sig = r.chrom.signal
    base = r.chrom.params.baseline_offset
    fw = max(r.params.fwhm1, r.params.fwhm2)
    if mode == "Full window":
        return [float(t[0]), float(t[-1])], None
    if mode == "Peak cluster":
        if ig.integrable:
            a, b = ig.start_time, ig.end_time
        else:
            a, b = ig.start_time if np.isfinite(ig.start_time) else t[0], ig.end_time if np.isfinite(ig.end_time) else t[-1]
        pad = 0.15 * (b - a) + fw
        return [float(max(t[0], a - pad)), float(min(t[-1], b + pad))], None
    if mode == "Dropline region":
        c = ig.drop_time if ig.integrable else ig.main_apex_time
        return [float(c - 2.5 * fw), float(c + 2.5 * fw)], None
    if mode == "Minor-peak detail (y × 10)":
        xr, _ = zoom_range(r, "Peak cluster")
        top = base + 0.1 * (np.nanmax(sig) - base)
        span = top - base
        return xr, [float(base - 0.05 * span), float(top)]
    return None, None


def chromatogram_figure(r, opt: Optional[DisplayOptions] = None, title: Optional[str] = None) -> go.Figure:
    """Main interactive chromatogram for one SimulationResult."""
    opt = opt or DisplayOptions()
    c, ig, bal = r.chrom, r.integ, r.balance
    t = c.t
    off = c.baseline_true
    sig = c.signal
    base_int = ig.raw["baseline"]
    fig = go.Figure()

    if ig.integrable and opt.show_integrated_fill:
        for (a, b, col, name, val) in [(ig.start_time, ig.drop_time, F_P1, "Integrated P1", bal.int_pct1),
                                       (ig.drop_time, ig.end_time, F_P2, "Integrated P2", bal.int_pct2)]:
            xs, ys = _segment(t, sig, a, b)
            _, bs = _segment(t, base_int, a, b)
            px_, py_ = _polygon(xs, ys, bs)
            fig.add_trace(go.Scatter(x=px_, y=py_, fill="toself", fillcolor=col, mode="lines",
                                     line=dict(width=0), name=f"{name} {val:.3f} %",
                                     hoverinfo="skip", legendgroup="fill"))

    if ig.integrable and opt.show_gain_loss:
        # P1 signal on the peak-2 side of the dropline -> lost by P1
        xs, y1 = _segment(t, c.p1 + off, ig.drop_time, ig.end_time)
        _, b1 = _segment(t, off, ig.drop_time, ig.end_time)
        px_, py_ = _polygon(xs, y1, b1)
        fig.add_trace(go.Scatter(
            x=px_, y=py_, fill="toself", mode="lines", line=dict(width=0.6, color=C_P1),
            fillcolor="rgba(37,125,224,0.10)",
            fillpattern=dict(shape="/", fgcolor=C_P1, size=7, solidity=0.25),
            name=f"P1 → P2 (lost by P1) {bal.pct_of_total(bal.lost1):.3f} %",
            hoverinfo="skip", legendgroup="gl"))
        xs, y2 = _segment(t, c.p2 + off, ig.start_time, ig.drop_time)
        _, b2 = _segment(t, off, ig.start_time, ig.drop_time)
        px_, py_ = _polygon(xs, y2, b2)
        fig.add_trace(go.Scatter(
            x=px_, y=py_, fill="toself", mode="lines", line=dict(width=0.6, color=C_P2),
            fillcolor="rgba(244,114,48,0.10)",
            fillpattern=dict(shape="\\", fgcolor=C_P2, size=7, solidity=0.25),
            name=f"P2 → P1 (gained by P1) {bal.pct_of_total(bal.gained1):.3f} %",
            hoverinfo="skip", legendgroup="gl"))

    if opt.show_baseline:
        fig.add_trace(go.Scatter(x=t, y=base_int, mode="lines", name="Integration baseline",
                                 line=dict(color=C_BASE, width=1.5),
                                 hovertemplate="%{y:.4f} mAU"))
    if opt.show_p1:
        fig.add_trace(go.Scatter(x=t, y=c.p1 + off, mode="lines", name="Peak 1 theoretical",
                                 line=dict(color=C_P1, width=2), hovertemplate="%{y:.4f} mAU"))
    if opt.show_p2:
        fig.add_trace(go.Scatter(x=t, y=c.p2 + off, mode="lines", name="Peak 2 theoretical",
                                 line=dict(color=C_P2, width=2), hovertemplate="%{y:.4f} mAU"))
    if opt.show_noise_free and r.params.noise_sd > 0:
        fig.add_trace(go.Scatter(x=t, y=c.combined_true, mode="lines", name="Combined (noise-free)",
                                 line=dict(color="#7a7a7a", width=1.2, dash="dot"), hovertemplate="%{y:.4f} mAU"))
    if opt.show_signal:
        fig.add_trace(go.Scatter(x=t, y=sig, mode="lines", name="Combined signal",
                                 line=dict(color=C_SIG, width=2), hovertemplate="%{y:.4f} mAU"))

    ymax = float(np.nanmax(sig))
    ymin = float(min(np.nanmin(sig), np.nanmin(base_int)))
    if ig.integrable and opt.show_dropline:
        yb = float(np.interp(ig.drop_time, t, base_int))
        ys = float(np.interp(ig.drop_time, t, sig))
        fig.add_trace(go.Scatter(x=[ig.drop_time, ig.drop_time], y=[yb, ymax * 1.04 if ymax > 0 else ys],
                                 mode="lines", name=f"Dropline {ig.drop_time:.4f} min",
                                 line=dict(color=C_DROP, width=2.5, dash="dash"),
                                 hovertemplate=f"Dropline {ig.drop_time:.4f} min<extra></extra>"))
        fig.add_trace(go.Scatter(x=[ig.drop_time], y=[ys], mode="markers",
                                 name=f"{ig.status_label} point",
                                 marker=dict(symbol="diamond", size=11, color=C_DROP,
                                             line=dict(color="white", width=2)),
                                 hovertemplate=(f"{ig.status_label} point<br>t = {ig.drop_time:.4f} min"
                                                f"<br>signal = {ys:.4f} mAU<extra></extra>")))
        for tt, lab in [(ig.start_time, "Integration start"), (ig.end_time, "Integration end")]:
            fig.add_trace(go.Scatter(x=[tt], y=[float(np.interp(tt, t, base_int))], mode="markers",
                                     name=lab, showlegend=False,
                                     marker=dict(symbol="line-ns", size=14, line=dict(color=C_BASE, width=2)),
                                     hovertemplate=f"{lab}: {tt:.4f} min<extra></extra>"))

    if opt.show_maxima:
        xs_, ys_, txt = [], [], []
        xs_.append(ig.main_apex_time)
        ys_.append(float(np.interp(ig.main_apex_time, t, sig)))
        txt.append("Main maximum")
        if ig.status == STATUS_VALLEY and np.isfinite(ig.second_time):
            xs_.append(ig.second_time)
            ys_.append(float(np.interp(ig.second_time, t, sig)))
            txt.append("Second maximum")
        fig.add_trace(go.Scatter(x=xs_, y=ys_, mode="markers", name="Detected maxima",
                                 marker=dict(symbol="triangle-down", size=11, color=C_SIG,
                                             line=dict(color="white", width=1.5)),
                                 text=txt, hovertemplate="%{text}<br>t = %{x:.4f} min<br>%{y:.4f} mAU<extra></extra>"))

    if opt.show_zero_bias_ref and np.isfinite(r.zero_bias_time):
        fig.add_trace(go.Scatter(x=[r.zero_bias_time] * 2, y=[ymin, ymax * 1.04], mode="lines",
                                 name=f"Zero-bias partition (theoretical ref.) {r.zero_bias_time:.4f} min",
                                 line=dict(color=C_REF, width=1.5, dash="dot"),
                                 hovertemplate="Zero-bias reference %{x:.4f} min<extra></extra>"))

    _layout(fig, opt.height, title, opt.hovermode)
    fig.update_xaxes(title_text="Retention time (min)")
    fig.update_yaxes(title_text="Signal (mAU)")
    xr, yr = zoom_range(r, opt.zoom)
    if xr:
        fig.update_xaxes(range=xr)
    if yr:
        fig.update_yaxes(range=yr)
    fig.update_layout(uirevision=opt.uirevision)
    return fig


def derivative_figure(r, height: int = 620) -> go.Figure:
    """Diagnostic: smoothed signal, first and second derivatives."""
    ig = r.integ
    raw = ig.raw
    t = r.chrom.t
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=("Smoothed, baseline-corrected signal",
                                        "First derivative d1 (slope)", "Second derivative d2 (curvature)"))
    fig.add_trace(go.Scatter(x=t, y=raw["smoothed"], name="Smoothed signal", line=dict(color=C_SIG, width=1.8)), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=raw["d1"], name="d1", line=dict(color="#257de0", width=1.8)), 2, 1)
    fig.add_trace(go.Scatter(x=t, y=raw["d2"], name="d2", line=dict(color="#6a4ce2", width=1.8)), 3, 1)
    sd1 = float(raw["noise_sd_d1"]) * r.settings.noise_k
    if sd1 > 0:
        for sgn in (1, -1):
            fig.add_hline(y=sgn * sd1, line=dict(color=C_BASE, dash="dot", width=1), row=2, col=1)
    for row in (2, 3):
        fig.add_hline(y=0, line=dict(color="#bdbdbd", width=1), row=row, col=1)
    if ig.integrable:
        for row in (1, 2, 3):
            fig.add_vline(x=ig.drop_time, line=dict(color=C_DROP, dash="dash", width=2), row=row, col=1)
        if ig.status == STATUS_SHOULDER and np.isfinite(ig.second_time):
            fig.add_trace(go.Scatter(x=[ig.second_time], y=[float(np.interp(ig.second_time, t, raw["d1"]))],
                                     mode="markers", name="Shoulder slope maximum",
                                     marker=dict(symbol="circle-open", size=12, color=C_DROP, line=dict(width=2))), 2, 1)
            fig.add_trace(go.Scatter(x=[ig.drop_time], y=[float(np.interp(ig.drop_time, t, raw["d1"]))],
                                     mode="markers", name="Slope minimum (dropline)",
                                     marker=dict(symbol="diamond", size=11, color=C_DROP)), 2, 1)
    fig.add_trace(go.Scatter(x=[ig.main_apex_time], y=[float(np.interp(ig.main_apex_time, t, raw["smoothed"]))],
                             mode="markers", name="Main maximum",
                             marker=dict(symbol="triangle-down", size=10, color=C_SIG)), 1, 1)
    _layout(fig, height)
    fig.update_layout(margin=dict(t=80), legend=dict(y=1.06))
    fig.update_xaxes(title_text="Retention time (min)", row=3, col=1)
    fig.update_yaxes(title_text="mAU", row=1, col=1)
    fig.update_yaxes(title_text="mAU/min", row=2, col=1)
    fig.update_yaxes(title_text="mAU/min²", row=3, col=1)
    xr, _ = zoom_range(r, "Peak cluster")
    fig.update_xaxes(range=xr)
    return fig


def percent_comparison_figure(bal, height: int = 330) -> go.Figure:
    """Theoretical vs integrated % area, one panel per peak (separate scales)."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Peak 1", "Peak 2"), horizontal_spacing=0.18)
    for col, (th, it, colr) in enumerate([(bal.theo_pct1, bal.int_pct1, C_P1),
                                         (bal.theo_pct2, bal.int_pct2, C_P2)], start=1):
        fig.add_trace(go.Bar(x=["Theoretical", "Integrated"], y=[th, it],
                             marker=dict(color=[colr, colr], pattern=dict(shape=["", "/"], fgcolor="white"),
                                         line=dict(color="white", width=2)),
                             text=[f"{th:.3f} %", f"{it:.3f} %" if np.isfinite(it) else "n/a"],
                             textposition="outside", cliponaxis=False, showlegend=False,
                             hovertemplate="%{x}: %{y:.4f} %<extra></extra>"), 1, col)
        hi = np.nanmax([th, it if np.isfinite(it) else 0])
        fig.update_yaxes(range=[0, hi * 1.25 + 1e-9], title_text="% area", row=1, col=col)
    _layout(fig, height, hovermode="closest")
    fig.update_layout(bargap=0.45)
    return fig


def waterfall_figure(bal, peak: int = 1, height: int = 360) -> go.Figure:
    """Decomposition of the integrated % area of one peak (exact sum)."""
    T = bal.theo_total
    It = bal.int_total
    if peak == 1:
        th, lost, gain, out, res, I = bal.theo_area1, bal.lost1, bal.gained1, bal.outside1, bal.residual1, bal.int_area1
        other = "Peak 2"
        colr = C_P1
    else:
        th, lost, gain, out, res, I = bal.theo_area2, bal.lost2, bal.gained2, bal.outside2, bal.residual2, bal.int_area2
        other = "Peak 1"
        colr = C_P2
    norm = 100.0 * I / It - 100.0 * I / T
    steps = [("Theoretical", 100 * th / T, "absolute"),
             (f"Lost to {other}", -100 * lost / T, "relative"),
             (f"Gained from {other}", 100 * gain / T, "relative"),
             ("Outside limits", -100 * out / T, "relative"),
             ("Baseline / noise", 100 * res / T, "relative"),
             ("Normalisation", norm, "relative"),
             ("Integrated", 100 * I / It, "total")]
    fig = go.Figure(go.Waterfall(
        x=[s[0] for s in steps], y=[s[1] if s[2] != "total" else 0 for s in steps],
        measure=[s[2] for s in steps],
        text=[f"{s[1]:+.4f}" if s[2] == "relative" else f"{s[1]:.4f} %" for s in steps],
        textposition="outside", cliponaxis=False,
        connector=dict(line=dict(color="#bdbdbd", width=1)),
        increasing=dict(marker=dict(color="#00a383")), decreasing=dict(marker=dict(color="#c4511a")),
        totals=dict(marker=dict(color=colr)),
        hovertemplate="%{x}: %{text}<extra></extra>"))
    _layout(fig, height, title=f"Peak {peak}: from theoretical to integrated % area (percentage points)",
            hovermode="closest")
    fig.update_yaxes(title_text="% of area")
    vals = np.cumsum([s[1] for s in steps[:-1]])
    lo, hi = float(min(vals.min(), steps[-1][1])), float(max(vals.max(), steps[-1][1]))
    span = max(hi - lo, 1e-6)
    fig.update_yaxes(range=[0.0 if lo >= 0 else lo - 0.6 * span, hi + 0.35 * max(span, hi - min(lo, 0.0))])
    return fig


def comparison_figure(results: Sequence, shared_axes: bool = True, ncols: int = 2,
                      show_fills: bool = True, height_per_row: int = 330) -> go.Figure:
    n = len(results)
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    titles = []
    for r in results:
        b = r.balance
        bias = f"{b.bias1:+.3f} pp" if np.isfinite(b.bias1) else "n/a"
        titles.append(f"<b>{r.label}</b><br><span style='font-size:11px'>{r.integ.status_label} · "
                      f"Rs {r.actual_rs:.2f} · P1 bias {bias}</span>")
    # Axes are linked with 'matches' and explicit ranges (make_subplots' shared "all" axes combined with an
    # explicit x range trigger a plotly.js autorange fallback to [-1, 4]).
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=titles,
                        vertical_spacing=min(0.3, 0.22 / max(1, nrows - 1) + 0.08) if nrows > 1 else 0.1,
                        horizontal_spacing=0.07)
    for k, r in enumerate(results):
        row, col = k // ncols + 1, k % ncols + 1
        c, ig = r.chrom, r.integ
        t = c.t
        off = c.baseline_true
        first = k == 0
        if ig.integrable and show_fills:
            for a, b, fc, nm in [(ig.start_time, ig.drop_time, F_P1, "Integrated P1"),
                                 (ig.drop_time, ig.end_time, F_P2, "Integrated P2")]:
                xs, ys = _segment(t, c.signal, a, b)
                _, bs = _segment(t, ig.raw["baseline"], a, b)
                px_, py_ = _polygon(xs, ys, bs)
                fig.add_trace(go.Scatter(x=px_, y=py_, fill="toself", fillcolor=fc, line=dict(width=0),
                                         name=nm, legendgroup=nm, showlegend=first, hoverinfo="skip"), row, col)
        fig.add_trace(go.Scatter(x=t, y=c.p1 + off, line=dict(color=C_P1, width=1.6), name="Peak 1 theoretical",
                                 legendgroup="p1", showlegend=first, hovertemplate="P1 %{y:.3f}<extra></extra>"), row, col)
        fig.add_trace(go.Scatter(x=t, y=c.p2 + off, line=dict(color=C_P2, width=1.6), name="Peak 2 theoretical",
                                 legendgroup="p2", showlegend=first, hovertemplate="P2 %{y:.3f}<extra></extra>"), row, col)
        fig.add_trace(go.Scatter(x=t, y=c.signal, line=dict(color=C_SIG, width=1.8), name="Combined signal",
                                 legendgroup="sig", showlegend=first,
                                 hovertemplate="t %{x:.4f}<br>signal %{y:.3f}<extra></extra>"), row, col)
        if ig.integrable:
            ymax = float(np.nanmax(c.signal))
            fig.add_trace(go.Scatter(x=[ig.drop_time] * 2, y=[float(off[0]), ymax], mode="lines",
                                     line=dict(color=C_DROP, width=2, dash="dash"), name="Dropline",
                                     legendgroup="drop", showlegend=first,
                                     hovertemplate=f"Dropline {ig.drop_time:.4f} min<extra></extra>"), row, col)
    fig_h = max(420, nrows * height_per_row + 170)
    _layout(fig, fig_h, hovermode="closest")
    fig.update_annotations(font_size=12)
    plot_h = fig_h - 90 - 120
    fig.update_layout(margin=dict(t=90, b=120),
                      legend=dict(orientation="h", yanchor="top", y=-70.0 / plot_h, xanchor="left", x=0))
    fig.update_xaxes(title_text="Retention time (min)", row=nrows)
    fig.update_yaxes(title_text="Signal (mAU)", col=1)
    if shared_axes:
        lo = min(float(r.integ.start_time) for r in results if np.isfinite(r.integ.start_time))
        hi = max(float(r.integ.end_time) for r in results if np.isfinite(r.integ.end_time))
        pad = 0.1 * (hi - lo)
        ymin = min(float(np.nanmin(r.chrom.signal)) for r in results)
        ymax = max(float(np.nanmax(r.chrom.signal)) for r in results)
        span = max(ymax - ymin, 1e-9)
        fig.update_xaxes(range=[lo - pad, hi + pad], matches="x")
        fig.update_yaxes(range=[ymin - 0.04 * span, ymax + 0.06 * span], matches="y")
    return fig


def width_overlay_figure(results: Sequence, labels: Sequence[str], height: int = 440) -> go.Figure:
    """Combined signals for several widths (sequential single-hue ramp)."""
    n = len(results)
    ramp = ["#a9cdf6", "#78afee", "#4a90e4", "#257de0", "#1a5fb0", "#11427d", "#0a2a52"]
    idx = np.linspace(0, len(ramp) - 1, n).round().astype(int) if n > 1 else [3]
    fig = go.Figure()
    for r, lab, i in zip(results, labels, idx):
        fig.add_trace(go.Scatter(x=r.chrom.t, y=r.chrom.signal, name=lab, line=dict(color=ramp[i], width=2),
                                 hovertemplate=f"{lab}<br>t %{{x:.4f}}<br>%{{y:.3f}} mAU<extra></extra>"))
        if r.integ.integrable:
            fig.add_trace(go.Scatter(x=[r.integ.drop_time] * 2,
                                     y=[0, float(np.interp(r.integ.drop_time, r.chrom.t, r.chrom.signal))],
                                     mode="lines", line=dict(color=ramp[i], width=1.5, dash="dash"),
                                     showlegend=False, hoverinfo="skip"))
    _layout(fig, height, hovermode="closest")
    fig.update_xaxes(title_text="Retention time (min)")
    fig.update_yaxes(title_text="Signal (mAU)")
    return fig


def sweep_figure(df_a: pd.DataFrame, df_b: pd.DataFrame, ycol: str, ytitle: str, current_scale: float,
                 height: int = 330) -> go.Figure:
    fig = go.Figure()
    for df, name, colr, dash in [(df_a, "Mode A · fixed retention times", "#257de0", "solid"),
                                 (df_b, "Mode B · fixed target resolution", "#f47230", "dash")]:
        fig.add_trace(go.Scatter(x=df["width_scale"], y=df[ycol], mode="lines+markers", name=name,
                                 line=dict(color=colr, width=2, dash=dash), marker=dict(size=6),
                                 customdata=df[["integration_type"]].values,
                                 hovertemplate="scale %{x:.2f}<br>%{y:.4f}<br>%{customdata[0]}<extra>" + name + "</extra>"))
    fig.add_vline(x=current_scale, line=dict(color=C_DROP, dash="dot", width=1.5))
    _layout(fig, height, hovermode="x unified")
    fig.update_xaxes(title_text="Width scale (× reference FWHM)")
    fig.update_yaxes(title_text=ytitle)
    return fig


# ---------------------------------------------------------------------------
# Monte Carlo dashboard
# ---------------------------------------------------------------------------
def binned_stats(df: pd.DataFrame, x: str, edges, y: str = "bias1") -> pd.DataFrame:
    cats = pd.cut(df[x], bins=edges, include_lowest=True)
    g = df.groupby(cats, observed=False)[y]
    out = pd.DataFrame({"n": g.size(), "mean": g.mean(), "sd": g.std(),
                        "p05": g.quantile(0.05), "p95": g.quantile(0.95), "median": g.median()})
    out["center"] = 0.5 * (np.asarray(edges[:-1]) + np.asarray(edges[1:]))
    return out.reset_index(drop=True)


def binned_bias_figure(df: pd.DataFrame, x: str, edges, xtitle: str, by_type: bool = False,
                       height: int = 360) -> go.Figure:
    fig = go.Figure()
    groups = [("All integrated", df, "#2b2b2b")]
    if by_type:
        groups = [("Valley", df[df.status_code == STATUS_VALLEY], STATUS_COLORS["Valley"]),
                  ("Shoulder", df[df.status_code == STATUS_SHOULDER], STATUS_COLORS["Shoulder"])]
    for name, sub, colr in groups:
        if sub.empty:
            continue
        st = binned_stats(sub, x, edges)
        st = st[st["n"] > 0]
        rgba = _rgba(colr, 0.15)
        fig.add_trace(go.Scatter(x=np.concatenate([st["center"], st["center"][::-1]]),
                                 y=np.concatenate([st["p95"], st["p05"][::-1]]), fill="toself", fillcolor=rgba,
                                 mode="lines", line=dict(width=0), name=f"{name}: 5–95th percentile", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=st["center"], y=st["mean"], mode="lines+markers", name=f"{name}: mean",
                                 line=dict(color=colr, width=2), marker=dict(size=6),
                                 customdata=np.c_[st["n"], st["sd"], st["median"]],
                                 hovertemplate=("%{x:.3f}<br>mean %{y:.4f} pp<br>median %{customdata[2]:.4f}"
                                                "<br>SD %{customdata[1]:.4f}<br>n = %{customdata[0]:,}<extra>"
                                                + name + "</extra>")))
    fig.add_hline(y=0, line=dict(color="#bdbdbd", width=1))
    _layout(fig, height, hovermode="closest")
    fig.update_xaxes(title_text=xtitle)
    fig.update_yaxes(title_text="Peak 1 bias (percentage points)")
    return fig


def _rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def box_by_category_figure(df: pd.DataFrame, cat: str, xtitle: str, height: int = 360,
                           color_map: Optional[dict] = None) -> go.Figure:
    """Pre-computed box plots (quartiles, 5/95th percentile whiskers)."""
    fig = go.Figure()
    for key, sub in df.groupby(cat, observed=True):
        b = sub["bias1"].astype(float)
        if b.empty:
            continue
        q = b.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).values
        lab = f"{key:.1f}" if isinstance(key, (float, np.floating)) else str(key)
        colr = (color_map or {}).get(str(key), "#257de0")
        fig.add_trace(go.Box(x=[f"{lab}<br>n = {len(b):,}"], q1=[q[1]], median=[q[2]], q3=[q[3]],
                             lowerfence=[q[0]], upperfence=[q[4]], mean=[b.mean()], name=lab, marker_color=colr,
                             line=dict(width=1.5), fillcolor=_rgba(colr, 0.25), boxpoints=False, width=0.55))
    fig.add_hline(y=0, line=dict(color="#bdbdbd", width=1))
    _layout(fig, height, hovermode="closest")
    fig.update_layout(showlegend=False, boxmode="overlay")
    fig.update_xaxes(title_text=xtitle, type="category", tickangle=0, tickfont=dict(size=11))
    fig.update_yaxes(title_text="Peak 1 bias (pp) · whiskers 5–95th pct")
    return fig


def success_rate_figure(all_df: pd.DataFrame, edges, height: int = 360) -> go.Figure:
    cats = pd.cut(all_df["resolution"], bins=edges, include_lowest=True)
    ct = pd.crosstab(cats, all_df["status_code"])
    for code in (0, 1, 2):
        if code not in ct.columns:
            ct[code] = 0
    n = ct.sum(axis=1)
    centers = 0.5 * (np.asarray(edges[:-1]) + np.asarray(edges[1:]))
    centers = centers[: len(ct)]
    fig = go.Figure()
    for code, name in [(1, "Valley"), (2, "Shoulder"), (0, "Non-integrable")]:
        pct = 100.0 * ct[code].values / np.maximum(n.values, 1)
        fig.add_trace(go.Bar(x=centers, y=pct, name=name, marker=dict(color=STATUS_COLORS[name],
                                                                       line=dict(color="white", width=1)),
                             customdata=np.c_[ct[code].values, n.values],
                             hovertemplate=f"{name}: %{{y:.2f}} %<br>%{{customdata[0]:,}} of %{{customdata[1]:,}}<extra></extra>"))
    _layout(fig, height, hovermode="x unified")
    fig.update_layout(barmode="stack", bargap=0.08)
    fig.update_xaxes(title_text="Resolution (Rs, bin centre)")
    fig.update_yaxes(title_text="% of simulations", range=[0, 100])
    return fig


def heatmap_figure(df: pd.DataFrame, rs_edges, area_edges, stat: str = "mean", min_n: int = 20,
                   height: int = 460) -> go.Figure:
    rc = pd.cut(df["resolution"], bins=rs_edges, include_lowest=True)
    ac = pd.cut(df["p1_area_pct"], bins=area_edges, include_lowest=True)
    g = df.groupby([ac, rc], observed=False)["bias1"]
    val = (g.mean() if stat == "mean" else g.apply(lambda s: s.abs().mean())).unstack()
    n = g.size().unstack()
    z = val.values.astype(float)
    z[n.values < min_n] = np.nan
    xc = 0.5 * (np.asarray(rs_edges[:-1]) + np.asarray(rs_edges[1:]))
    yc = 0.5 * (np.asarray(area_edges[:-1]) + np.asarray(area_edges[1:]))
    zmax = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
    if stat == "mean":
        cs, zmin, zmx, title = DIVERGING, -zmax, zmax, "Mean P1 bias (pp)"
    else:
        cs, zmin, zmx, title = [[0, "#f2f2f2"], [1, "#11427d"]], 0, zmax, "Mean |P1 bias| (pp)"
    fig = go.Figure(go.Heatmap(x=xc, y=yc, z=z, colorscale=cs, zmin=zmin, zmax=zmx,
                               customdata=n.values, colorbar=dict(title=dict(text=title, side="right")),
                               hovertemplate="Rs %{x:.3f}<br>P1 area %{y:.2f} %<br>" + title +
                                             " %{z:.4f}<br>n = %{customdata:,}<extra></extra>",
                               xgap=1, ygap=1))
    _layout(fig, height, hovermode="closest")
    fig.update_xaxes(title_text="Resolution (Rs)", showspikes=False)
    fig.update_yaxes(title_text="Peak 1 theoretical area (%)")
    return fig


def histogram_figure(values: np.ndarray, title: str, xtitle: str, nbins: int = 120, log_y: bool = False,
                     clip_pct: float = 0.5, color: str = "#257de0", height: int = 340) -> go.Figure:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    fig = go.Figure()
    if v.size:
        lo, hi = np.percentile(v, [clip_pct, 100 - clip_pct])
        if hi <= lo:
            lo, hi = v.min() - 1e-6, v.max() + 1e-6
        counts, edges = np.histogram(v, bins=nbins, range=(lo, hi))
        centers = 0.5 * (edges[:-1] + edges[1:])
        fig.add_trace(go.Bar(x=centers, y=counts, width=np.diff(edges) * 0.92, marker_color=color,
                             hovertemplate="%{x:.4f}<br>count %{y:,}<extra></extra>", showlegend=False))
        out = int(((v < lo) | (v > hi)).sum())
        fig.add_annotation(text=f"n = {v.size:,} · {out:,} values outside the displayed "
                                f"{clip_pct:g}–{100 - clip_pct:g}th percentile range",
                           xref="paper", yref="paper", x=0, y=1.08, showarrow=False,
                           font=dict(size=11, color=C_TEXT2), xanchor="left")
    _layout(fig, height, title=title, hovermode="closest")
    fig.update_xaxes(title_text=xtitle)
    fig.update_yaxes(title_text="Count", type="log" if log_y else "linear")
    return fig


# ---------------------------------------------------------------------------
# PNG export (matplotlib)
# ---------------------------------------------------------------------------
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": C_GRID, "grid.linewidth": 0.6})
    return plt


def _draw_mpl(ax, r, opt: DisplayOptions, xr=None, yr=None, legend=True, compact=False):
    c, ig, bal = r.chrom, r.integ, r.balance
    t = c.t
    off = c.baseline_true
    base_int = ig.raw["baseline"]
    if ig.integrable and opt.show_integrated_fill:
        m1 = _sel(t, ig.start_time, ig.drop_time)
        m2 = _sel(t, ig.drop_time, ig.end_time)
        ax.fill_between(t[m1], base_int[m1], c.signal[m1], color=C_P1, alpha=0.16, lw=0,
                        label=f"Integrated P1 ({bal.int_pct1:.3f} %)")
        ax.fill_between(t[m2], base_int[m2], c.signal[m2], color=C_P2, alpha=0.16, lw=0,
                        label=f"Integrated P2 ({bal.int_pct2:.3f} %)")
    if ig.integrable and opt.show_gain_loss and not compact:
        ml = _sel(t, ig.drop_time, ig.end_time)
        mg = _sel(t, ig.start_time, ig.drop_time)
        ax.fill_between(t[ml], off[ml], c.p1[ml] + off[ml], facecolor="none", edgecolor=C_P1, hatch="////",
                        lw=0, label=f"P1 → P2 (lost by P1) {bal.pct_of_total(bal.lost1):.3f} %")
        ax.fill_between(t[mg], off[mg], c.p2[mg] + off[mg], facecolor="none", edgecolor=C_P2, hatch="\\\\\\\\",
                        lw=0, label=f"P2 → P1 (gained by P1) {bal.pct_of_total(bal.gained1):.3f} %")
    if opt.show_baseline:
        ax.plot(t, base_int, color=C_BASE, lw=1.0, label="Integration baseline")
    if opt.show_p1:
        ax.plot(t, c.p1 + off, color=C_P1, lw=1.4, label="Peak 1 theoretical")
    if opt.show_p2:
        ax.plot(t, c.p2 + off, color=C_P2, lw=1.4, label="Peak 2 theoretical")
    if opt.show_signal:
        ax.plot(t, c.signal, color=C_SIG, lw=1.5, label="Combined signal")
    if ig.integrable and opt.show_dropline:
        ax.axvline(ig.drop_time, color=C_DROP, ls="--", lw=1.6,
                   label=f"Dropline ({ig.status_label.lower()}) {ig.drop_time:.4f} min")
    if opt.show_zero_bias_ref and np.isfinite(r.zero_bias_time) and not compact:
        ax.axvline(r.zero_bias_time, color=C_REF, ls=":", lw=1.2, label="Zero-bias reference")
    if xr:
        ax.set_xlim(xr)
    if yr:
        ax.set_ylim(yr)
    ax.set_xlabel("Retention time (min)")
    ax.set_ylabel("Signal (mAU)")
    if legend:
        ax.legend(fontsize=7, frameon=False, loc="upper right")


def chromatogram_png(r, opt: Optional[DisplayOptions] = None, dpi: int = 200) -> bytes:
    plt = _mpl()
    opt = opt or DisplayOptions()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    xr, yr = zoom_range(r, opt.zoom)
    _draw_mpl(ax, r, opt, xr, yr)
    b = r.balance
    p = r.params
    ttl = (f"{r.label or 'Custom parameters'} — {r.integ.status_label}; P1 theo {b.theo_pct1:.3f} % / "
           f"integrated {b.int_pct1:.3f} %; bias {b.bias1:+.4f} pp; Rs (actual) {r.actual_rs:.3f}; "
           f"As₂ {p.symmetry2:.2f}")
    ax.set_title(ttl, fontsize=8.5, loc="left")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return buf.getvalue()


def comparison_png(results: Sequence, shared_axes: bool = True, ncols: int = 2, dpi: int = 170) -> bytes:
    plt = _mpl()
    n = len(results)
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.4 * nrows), squeeze=False,
                             sharex=shared_axes, sharey=shared_axes)
    opt = DisplayOptions(show_gain_loss=False, show_baseline=False)
    for k, r in enumerate(results):
        ax = axes[k // ncols][k % ncols]
        _draw_mpl(ax, r, opt, legend=(k == 0), compact=True)
        b = r.balance
        bias = f"{b.bias1:+.3f} pp" if np.isfinite(b.bias1) else "n/a"
        ax.set_title(f"{r.label}\n{r.integ.status_label} · Rs {r.actual_rs:.2f} · P1 bias {bias}", fontsize=8, loc="left")
    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    if shared_axes:
        lo = min(float(r.integ.start_time) for r in results)
        hi = max(float(r.integ.end_time) for r in results)
        pad = 0.1 * (hi - lo)
        axes[0][0].set_xlim(lo - pad, hi + pad)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return buf.getvalue()

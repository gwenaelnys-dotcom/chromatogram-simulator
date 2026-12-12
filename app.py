"""
Interactive Chromatogram Simulator and Integration Explorer
===========================================================

Launch with::

    streamlit run app.py
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from chromatogram_engine import (ChromatogramParameters, RT_MODE_FIXED, RT_MODE_TARGET,
                                 separation_for_resolution, resolution_from_times, symmetry_to_sigma_ratio)
from integration_engine import IntegrationSettings, STATUS_LABELS, STATUS_VALLEY, STATUS_SHOULDER, REASON_TEXT
from analysis_engine import transfer_matrix
from simulation_engine import (simulate, predefined_scenarios, scenario_parameters, width_sweep,
                               chromatogram_dataframe, single_report, MonteCarloConfig, run_monte_carlo,
                               load_results, DEFAULT_MC_SEED, APP_VERSION)
import visualization as viz

APP_DIR = Path(__file__).resolve().parent
MC_DIR = APP_DIR / "mc_results"
SCENARIOS = predefined_scenarios()
MODE_TARGET = "Target resolution (t₂ computed)"
MODE_FIXED = "Fixed retention times (Rs computed)"
RS_PRESETS = (0.5, 0.8, 1.0, 1.2, 1.5, 2.0)

st.set_page_config(page_title="Chromatogram Integration Explorer", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 100%;}
  section[data-testid="stSidebar"] .block-container {padding-top: 1rem;}
  div[data-testid="stMetric"] {background: #fafafa; border: 1px solid #ececec; border-radius: 6px;
                               padding: 6px 10px;}
  div[data-testid="stMetricLabel"] p {font-size: 0.78rem; color: #555;}
  div[data-testid="stMetricValue"] {font-size: 1.25rem;}
  .chip {display:inline-block; padding:2px 10px; border-radius: 12px; font-weight:600; font-size:0.85rem;
         border: 1px solid; margin-right: 6px;}
  .chip-valley {color:#1a5fb0; background:#e8f1fc; border-color:#9cc3f0;}
  .chip-shoulder {color:#7a5200; background:#fff4d6; border-color:#f2c75c;}
  .chip-non {color:#555; background:#efefef; border-color:#c8c8c8;}
  .small-note {color:#666; font-size:0.82rem;}
  .scn-card {border:1px solid #e3e3e3; border-radius:8px; padding:10px 14px; background:#fcfcfc;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state: defaults, synced widgets, callbacks
# ---------------------------------------------------------------------------
_P = ChromatogramParameters()
_S = IntegrationSettings()
DEFAULTS = {
    "p_area1": _P.p1_area_pct, "p_area1__sl": _P.p1_area_pct,
    "p_t1": _P.t1, "p_fwhm1": _P.fwhm1, "p_fwhm2": _P.fwhm2, "p_sym2": _P.symmetry2,
    "p_rt_mode": MODE_TARGET,
    "p_target_rs": _P.target_resolution, "p_target_rs__sl": _P.target_resolution,
    "p_t2": _P.t1 + float(separation_for_resolution(_P.target_resolution, _P.fwhm1, _P.fwhm2)),
    "p_total_area": _P.total_area, "p_dt": _P.dt, "p_auto_range": True, "p_margin": _P.range_margin_fwhm,
    "p_t_start": _P.t_start, "p_t_end": _P.t_end, "p_baseline": 0.0,
    "p_noise_on": False, "p_noise_sd": 1.0, "p_noise_seed": _P.noise_seed,
    "s_baseline_model": _S.baseline_model, "s_noise_k": _S.noise_k, "s_smooth": _S.smoothing_fraction,
    "s_valley": _S.valley_min_depth_rel * 100, "s_shoulder": _S.shoulder_min_depth_rel * 100,
    "s_shoulder_slope": _S.shoulder_min_slope_rel * 100, "s_min_peak": _S.min_peak_height_rel * 100,
    "s_limit": _S.limit_threshold_rel * 100,
}
SYNCED = {"p_area1": (0.0, 100.0, 0.1), "p_target_rs": (0.3, 3.0, 0.01)}

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("active_scenario", None)
st.session_state.setdefault("scn_select", 0)
st.session_state.setdefault("snapshots", {})
st.session_state.setdefault("mc", None)
st.session_state.setdefault("mc_loaded_from", None)
st.session_state.setdefault("from_mc_sim", None)


def _snap(key, v):
    lo, hi, step = SYNCED[key]
    return float(np.clip(round(round(v / step) * step, 6), lo, hi))


def set_param(key, value):
    """Set a parameter (and its synced slider twin) from a callback."""
    st.session_state[key] = value
    if key in SYNCED:
        st.session_state[key + "__sl"] = _snap(key, value)


def _from_slider(key):
    st.session_state[key] = st.session_state[key + "__sl"]
    _touch()


def _from_number(key):
    st.session_state[key + "__sl"] = _snap(key, st.session_state[key])
    _touch()


def _touch():
    st.session_state.from_mc_sim = None


def reset_parameters():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.session_state.active_scenario = None
    st.session_state.from_mc_sim = None


def apply_scenario(i):
    i = int(i) % len(SCENARIOS)
    sc = SCENARIOS[i]
    set_param("p_area1", sc["p1_area_pct"])
    set_param("p_target_rs", sc["target_resolution"])
    st.session_state.p_sym2 = sc["symmetry2"]
    st.session_state.p_rt_mode = MODE_TARGET
    st.session_state.scn_select = i
    st.session_state.active_scenario = i
    st.session_state.from_mc_sim = None


def nav_scenario(step):
    cur = st.session_state.active_scenario
    apply_scenario(0 if cur is None and step > 0 else (len(SCENARIOS) - 1 if cur is None else cur + step))


def on_select_scenario():
    apply_scenario(st.session_state.scn_select)


def set_rs_preset(v):
    set_param("p_target_rs", v)
    st.session_state.p_rt_mode = MODE_TARGET
    _touch()


def on_mode_change():
    """Keep the chromatogram continuous when switching retention mode."""
    s = st.session_state
    if s.p_rt_mode == MODE_FIXED:
        s.p_t2 = round(s.p_t1 + float(separation_for_resolution(s.p_target_rs, s.p_fwhm1, s.p_fwhm2)), 4)
    else:
        rs = float(resolution_from_times(s.p_t1, s.p_fwhm1, s.p_t2, s.p_fwhm2))
        set_param("p_target_rs", round(max(0.3, min(3.0, rs)), 4))
    _touch()


def params_from_state() -> ChromatogramParameters:
    s = st.session_state
    return ChromatogramParameters(
        p1_area_pct=float(s.p_area1), total_area=float(s.p_total_area), t1=float(s.p_t1),
        fwhm1=float(s.p_fwhm1), fwhm2=float(s.p_fwhm2), symmetry2=float(s.p_sym2), symmetry1=1.0,
        rt_mode=RT_MODE_TARGET if s.p_rt_mode == MODE_TARGET else RT_MODE_FIXED,
        target_resolution=float(s.p_target_rs), t2=float(s.p_t2), dt=float(s.p_dt),
        auto_range=bool(s.p_auto_range), range_margin_fwhm=float(s.p_margin),
        t_start=float(s.p_t_start), t_end=float(s.p_t_end), baseline_offset=float(s.p_baseline),
        noise_sd=float(s.p_noise_sd) if s.p_noise_on else 0.0, noise_seed=int(s.p_noise_seed))


def settings_from_state() -> IntegrationSettings:
    s = st.session_state
    return IntegrationSettings(
        baseline_model=s.s_baseline_model, noise_k=float(s.s_noise_k), smoothing_fraction=float(s.s_smooth),
        valley_min_depth_rel=float(s.s_valley) / 100, shoulder_min_depth_rel=float(s.s_shoulder) / 100,
        shoulder_min_slope_rel=float(s.s_shoulder_slope) / 100, min_peak_height_rel=float(s.s_min_peak) / 100,
        limit_threshold_rel=float(s.s_limit) / 100)


def apply_params_to_state(p: ChromatogramParameters, s: IntegrationSettings | None = None):
    set_param("p_area1", float(p.p1_area_pct))
    set_param("p_target_rs", float(p.target_resolution))
    st.session_state.update({
        "p_t1": p.t1, "p_fwhm1": p.fwhm1, "p_fwhm2": p.fwhm2, "p_sym2": p.symmetry2,
        "p_rt_mode": MODE_TARGET if p.rt_mode == RT_MODE_TARGET else MODE_FIXED, "p_t2": p.effective_t2(),
        "p_total_area": p.total_area, "p_dt": p.dt, "p_auto_range": p.auto_range,
        "p_margin": p.range_margin_fwhm, "p_t_start": p.t_start, "p_t_end": p.t_end,
        "p_baseline": p.baseline_offset, "p_noise_on": p.noise_sd > 0,
        "p_noise_sd": p.noise_sd if p.noise_sd > 0 else st.session_state.p_noise_sd,
        "p_noise_seed": p.noise_seed})
    if s is not None:
        st.session_state.update({
            "s_baseline_model": s.baseline_model, "s_noise_k": s.noise_k, "s_smooth": s.smoothing_fraction,
            "s_valley": s.valley_min_depth_rel * 100, "s_shoulder": s.shoulder_min_depth_rel * 100,
            "s_shoulder_slope": s.shoulder_min_slope_rel * 100, "s_min_peak": s.min_peak_height_rel * 100,
            "s_limit": s.limit_threshold_rel * 100})


def scenario_status():
    """(label, modified?) of the parameters currently in the panel."""
    i = st.session_state.active_scenario
    if i is None:
        return None, False
    sc = SCENARIOS[i]
    s = st.session_state
    same = (abs(s.p_area1 - sc["p1_area_pct"]) < 1e-9 and abs(s.p_sym2 - sc["symmetry2"]) < 1e-9
            and abs(s.p_target_rs - sc["target_resolution"]) < 1e-9 and s.p_rt_mode == MODE_TARGET)
    return sc, not same


def current_label():
    if st.session_state.from_mc_sim is not None:
        return f"Monte Carlo simulation #{st.session_state.from_mc_sim}"
    sc, modified = scenario_status()
    if sc is None:
        return "Custom parameters"
    return f"{sc['id']} (modified)" if modified else sc["label"]


def chip(label):
    cls = {"Valley": "chip-valley", "Shoulder": "chip-shoulder"}.get(label, "chip-non")
    return f"<span class='chip {cls}'>{label}</span>"


def fmt(v, nd=4, unit=""):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:.{nd}f}{unit}"


def show_plot(fig, key, config=None):
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config=config or viz.PLOTLY_CONFIG)


# ---------------------------------------------------------------------------
# Sidebar - parameter control panel
# ---------------------------------------------------------------------------
def synced(container, label, key, fmt_="%.2f", help_=None):
    lo, hi, step = SYNCED[key]
    container.slider(label, lo, hi, step=step, key=key + "__sl", on_change=_from_slider, args=(key,), help=help_)
    container.number_input(f"{label} (exact value)", lo, hi, step=step, key=key, format=fmt_,
                           on_change=_from_number, args=(key,), label_visibility="collapsed")


with st.sidebar:
    st.markdown("### Parameter panel")
    sc, modified = scenario_status()
    if st.session_state.from_mc_sim is not None:
        st.info(f"Loaded **Monte Carlo simulation #{st.session_state.from_mc_sim}**")
    elif sc is not None:
        st.markdown(f"Scenario **{sc['id']}**" + (" · <span class='small-note'>modified</span>" if modified else ""),
                    unsafe_allow_html=True)
    else:
        st.markdown("Custom parameters")
    c1, c2 = st.columns(2)
    c1.button("◀ Scenario", on_click=nav_scenario, args=(-1,), width="stretch", help="Previous predefined scenario")
    c2.button("Scenario ▶", on_click=nav_scenario, args=(1,), width="stretch", help="Next predefined scenario")
    st.button("Reset parameters", on_click=reset_parameters, width="stretch", type="primary")

    with st.expander("Peak 1 · Gaussian", expanded=True):
        synced(st, "Peak 1 theoretical area (%)", "p_area1", "%.4f")
        st.number_input("Retention time t₁ (min)", 0.5, 100.0, step=0.05, key="p_t1", format="%.4f", on_change=_touch)
        st.slider("Peak 1 width, FWHM (min)", 0.02, 0.50, step=0.005, key="p_fwhm1", format="%.3f", on_change=_touch)
        st.caption("Shape: Gaussian · symmetry factor As₁ = 1.00 (fixed)")

    with st.expander("Peak 2 · bi-Gaussian", expanded=True):
        st.markdown(f"Peak 2 theoretical area: **{100 - st.session_state.p_area1:.4f} %** "
                    "<span class='small-note'>(100 % − peak 1)</span>", unsafe_allow_html=True)
        st.slider("Peak 2 width, FWHM (min)", 0.02, 0.50, step=0.005, key="p_fwhm2", format="%.3f", on_change=_touch)
        st.slider("Peak 2 symmetry factor As₂", 0.7, 1.4, step=0.1, key="p_sym2", format="%.1f", on_change=_touch,
                  help="Ph. Eur./USP symmetry factor As = W₀.₀₅/(2d). 1.0 = symmetric, <1 fronting, >1 tailing. "
                       "Model: σ_trailing/σ_leading = 2·As − 1.")
        r = float(symmetry_to_sigma_ratio(st.session_state.p_sym2))
        kind = "symmetric" if abs(st.session_state.p_sym2 - 1) < 1e-9 else (
            "fronting" if st.session_state.p_sym2 < 1 else "tailing")
        st.caption(f"{kind} · σ_trailing/σ_leading = b/a(10 %) = {r:.2f}")

    with st.expander("Retention & resolution", expanded=True):
        st.radio("Retention mode", [MODE_TARGET, MODE_FIXED], key="p_rt_mode", on_change=on_mode_change)
        if st.session_state.p_rt_mode == MODE_TARGET:
            synced(st, "Target resolution Rs", "p_target_rs", "%.4f")
            st.caption("Presets")
            cols = st.columns(3)
            for j, v in enumerate(RS_PRESETS):
                cols[j % 3].button(f"{v:.1f}", key=f"rs_{v}", on_click=set_rs_preset, args=(v,), width="stretch")
            t2_now = st.session_state.p_t1 + float(separation_for_resolution(
                st.session_state.p_target_rs, st.session_state.p_fwhm1, st.session_state.p_fwhm2))
            st.caption(f"Computed t₂ = {t2_now:.4f} min")
        else:
            st.number_input("Retention time t₂ (min)", 0.5, 100.0, step=0.01, key="p_t2", format="%.4f",
                            on_change=_touch)
            rs_now = float(resolution_from_times(st.session_state.p_t1, st.session_state.p_fwhm1,
                                                 st.session_state.p_t2, st.session_state.p_fwhm2))
            st.caption(f"Resolution from retention times and widths: Rs = {rs_now:.4f}")

    with st.expander("Acquisition & signal", expanded=False):
        st.number_input("Total theoretical area (mAU·min)", 1.0, 10000.0, step=10.0, key="p_total_area",
                        on_change=_touch)
        st.number_input("Sampling interval (min)", 0.0002, 0.05, step=0.0005, key="p_dt", format="%.4f",
                        on_change=_touch)
        st.caption(f"{min(st.session_state.p_fwhm1, st.session_state.p_fwhm2) / st.session_state.p_dt:.0f} "
                   "points per FWHM (narrower peak)")
        st.checkbox("Automatic time range", key="p_auto_range", on_change=_touch)
        if st.session_state.p_auto_range:
            st.slider("Margin around peaks (× FWHM)", 6.0, 40.0, step=1.0, key="p_margin", on_change=_touch)
        else:
            c1, c2 = st.columns(2)
            c1.number_input("Start (min)", 0.0, 100.0, step=0.1, key="p_t_start", format="%.3f", on_change=_touch)
            c2.number_input("End (min)", 0.1, 200.0, step=0.1, key="p_t_end", format="%.3f", on_change=_touch)
        st.number_input("Baseline offset (mAU)", -1000.0, 1000.0, step=1.0, key="p_baseline", on_change=_touch)
        st.toggle("Add Gaussian noise", key="p_noise_on", on_change=_touch)
        if st.session_state.p_noise_on:
            c1, c2 = st.columns(2)
            c1.number_input("Noise SD (mAU)", 0.0, 100.0, step=0.1, key="p_noise_sd", on_change=_touch)
            c2.number_input("Noise seed", 0, 10**9, step=1, key="p_noise_seed", on_change=_touch)

    with st.expander("Integration thresholds (advanced)", expanded=False):
        st.caption("Documented detection criteria. The integrator only sees the recorded signal.")
        st.selectbox("Baseline model", ["flat", "linear"], key="s_baseline_model")
        st.number_input("Noise significance factor k (× robust SD)", 1.0, 20.0, step=0.5, key="s_noise_k")
        st.number_input("Savitzky–Golay window (× estimated FWHM)", 0.05, 1.0, step=0.05, key="s_smooth")
        st.number_input("Valley: minimum dip (% of smaller maximum)", 0.0, 50.0, step=0.05, key="s_valley",
                        format="%.3f")
        st.number_input("Shoulder: minimum slope-dip depth (% of smaller slope maximum)", 0.1, 90.0, step=0.5,
                        key="s_shoulder", format="%.2f")
        st.number_input("Shoulder: minimum slope maximum (% of flank slope maximum)", 0.0, 50.0, step=0.1,
                        key="s_shoulder_slope", format="%.3f")
        st.number_input("Second maximum: minimum height (% of main maximum)", 0.0, 50.0, step=0.05,
                        key="s_min_peak", format="%.3f")
        st.number_input("Integration start/end threshold (% of main maximum)", 0.0, 5.0, step=0.005,
                        key="s_limit", format="%.4f")

    st.caption(f"v{APP_VERSION} · model-based simulation; not experimentally validated chromatographic behaviour.")

# ---------------------------------------------------------------------------
# Current simulation (single chromatogram, generated on demand)
# ---------------------------------------------------------------------------
PARAMS = params_from_state()
SETTINGS = settings_from_state()
PROBLEMS = PARAMS.validate()
RESULT = None
if not PROBLEMS:
    try:
        RESULT = simulate(PARAMS, SETTINGS, label=current_label())
    except Exception as exc:  # pragma: no cover - defensive UI guard
        PROBLEMS = [f"Simulation failed: {exc}"]

st.markdown("## Chromatogram Integration Explorer")
st.caption("Two-component chromatogram simulation · perpendicular-dropline integration · area transfer analysis")

tabs = st.tabs(["Interactive Explorer", "Scenario Comparison", "Peak Width & Resolution",
                "Monte Carlo Simulation", "Statistical Analysis", "Model & Methods"])


# ---------------------------------------------------------------------------
# Tab 1 - Interactive explorer
# ---------------------------------------------------------------------------
def metrics_row(r):
    b, ig = r.balance, r.integ
    cols = st.columns([1.15, 1, 1, 1, 1, 1.15])
    with cols[0]:
        st.markdown("<div class='small-note'>Integration</div>" + chip(ig.status_label), unsafe_allow_html=True)
        st.markdown(f"<div class='small-note'>{r.label}</div>", unsafe_allow_html=True)
    tgt = PARAMS.nominal_resolution()
    kw = dict(delta_color="off", delta_arrow="off")
    cols[1].metric("Actual Rs", fmt(r.actual_rs, 3), delta=f"nominal {tgt:.3f}", **kw,
                   help="Half-height resolution re-measured on the generated individual profiles "
                        "(nominal = value implied by the parameters).")
    cols[2].metric("Peak 1 integrated", fmt(b.int_pct1, 3, " %"), delta=f"theoretical {b.theo_pct1:.3f} %", **kw,
                   help="Integrated % area (normalised to the integrated total) vs theoretical % area.")

    def word(x):
        if not np.isfinite(x):
            return "n/a"
        return "no bias" if abs(x) < 0.005 else ("underestimated" if x > 0 else "overestimated")

    cols[3].metric("Peak 1 bias", fmt(b.bias1, 4, " pp"), delta=word(b.bias1), **kw,
                   help="Theoretical % − integrated %. Positive: peak 1 underestimated; negative: overestimated.")
    cols[4].metric("Peak 2 bias", fmt(b.bias2, 4, " pp"), delta=word(b.bias2), **kw,
                   help="Theoretical % − integrated %. Positive: peak 2 underestimated; negative: overestimated.")
    cols[5].metric("Net transfer P1 → P2", fmt(b.pct_of_total(b.net_transfer_1_to_2), 4, " %"),
                   delta=f"{fmt(b.net_transfer_1_to_2, 4)} mAU·min", **kw,
                   help="(P1 signal assigned to P2) − (P2 signal assigned to P1), as % of total theoretical area.")


LAYERS = ["Peak 1 profile", "Peak 2 profile", "Combined signal", "Baseline", "Dropline",
          "Integrated areas", "Gain/loss regions", "Detected maxima", "Zero-bias reference", "Noise-free signal"]
LAYER_DEFAULT = LAYERS[:8]


def gain_loss_table(b):
    rows = {
        "Theoretical area (mAU·min)": [b.theo_area1, b.theo_area2],
        "Integrated area (mAU·min)": [b.int_area1, b.int_area2],
        "Area gained from other peak": [b.gained1, b.gained2],
        "Area lost to other peak": [b.lost1, b.lost2],
        "Outside integration limits": [b.outside1, b.outside2],
        "Baseline / noise residual": [b.residual1, b.residual2],
        "Net area difference (integrated − theoretical)": [b.int_area1 - b.theo_area1, b.int_area2 - b.theo_area2],
        "Theoretical % area": [b.theo_pct1, b.theo_pct2],
        "Integrated % area": [b.int_pct1, b.int_pct2],
        "% area bias (theo − int, pp)": [b.bias1, b.bias2],
    }
    return pd.DataFrame(rows, index=["Peak 1", "Peak 2"]).T


with tabs[0]:
    if PROBLEMS:
        for p in PROBLEMS:
            st.error(p)
    else:
        r = RESULT
        metrics_row(r)
        layers = st.pills("Display layers", LAYERS, selection_mode="multi", default=LAYER_DEFAULT, key="layers")
        oc2, oc3, _ = st.columns([3.2, 1.2, 2])
        zoom = oc2.segmented_control("Zoom preset", ["Peak cluster", "Dropline region", "Minor-peak detail (y × 10)",
                                             "Full window"], default="Peak cluster", key="zoom",
                                     required=True)
        zoom = zoom or "Peak cluster"
        oc3.write("")
        keep = oc3.toggle("Keep my zoom", value=True, key="keep_zoom",
                          help="Keep the current zoom/pan when parameters change. Double-click the chart to reset.")
        opt = viz.DisplayOptions(
            show_p1="Peak 1 profile" in layers, show_p2="Peak 2 profile" in layers,
            show_signal="Combined signal" in layers, show_baseline="Baseline" in layers,
            show_dropline="Dropline" in layers, show_integrated_fill="Integrated areas" in layers,
            show_gain_loss="Gain/loss regions" in layers, show_maxima="Detected maxima" in layers,
            show_zero_bias_ref="Zero-bias reference" in layers, show_noise_free="Noise-free signal" in layers,
            zoom=zoom, height=640,
            uirevision=zoom if keep else f"{zoom}-{hash(json.dumps(PARAMS.to_dict(), sort_keys=True))}")
        show_plot(viz.chromatogram_figure(r, opt), "main_chart")
        ig = r.integ
        if ig.integrable:
            st.success(f"**{ig.status_label} integration.** {ig.explanation}")
        else:
            st.warning(f"**Non-integrable.** {ig.explanation}")
        st.markdown("<span class='small-note'>Zoom: drag a box · pan: shift-drag or the pan tool · "
                    "scroll to zoom · double-click to reset · click legend entries to toggle traces · "
                    "camera icon saves a PNG.</span>", unsafe_allow_html=True)

        st.markdown("#### Area gain / loss")
        b = r.balance
        if ig.integrable:
            g1, g2 = st.columns([1.05, 1])
            with g1:
                st.dataframe(gain_loss_table(b).style.format("{:.5f}"), width="stretch")
                ident = abs(b.lost1 - b.gained2) + abs(b.gained1 - b.lost2)
                st.markdown(
                    f"<span class='small-note'>Absolute areas are baseline-corrected signal areas (mAU·min). "
                    f"Percentages are normalised to the integrated total ({b.int_total:.4f} mAU·min). "
                    f"Single dropline identity: area lost by P1 = area gained by P2 "
                    f"({b.lost1:.6f} = {b.gained2:.6f}); |Δ| = {ident:.1e}.</span>", unsafe_allow_html=True)
                st.markdown("**Transfer matrix** · % of total theoretical area · rows = true origin of the signal")
                st.dataframe(transfer_matrix(b, True).style.format("{:.4f}"), width="stretch")
                st.markdown(
                    f"<span class='small-note'>P1 → P2 transferred: <b>{b.pct_of_total(b.lost1):.4f} %</b> · "
                    f"P2 → P1 transferred: <b>{b.pct_of_total(b.gained1):.4f} %</b> · "
                    f"bias explained by net transfer: {b.transfer_bias_pp:+.4f} pp; other contributions "
                    f"(truncation, baseline, noise, normalisation): {b.other_bias_pp:+.4f} pp.</span>",
                    unsafe_allow_html=True)
            with g2:
                show_plot(viz.percent_comparison_figure(b), "pct_bars")
                wf_peak = st.segmented_control("Waterfall for", ["Peak 1", "Peak 2"], default="Peak 1",
                                               key="wf_peak")
                show_plot(viz.waterfall_figure(b, 2 if wf_peak == "Peak 2" else 1), "waterfall")
        else:
            st.info("No areas are reported for a non-integrable chromatogram. Theoretical areas: "
                    f"P1 {b.theo_pct1:.3f} %, P2 {b.theo_pct2:.3f} %.")

        with st.expander("Derivative diagnostics (valley / shoulder detection)", expanded=False):
            st.markdown(
                f"Savitzky–Golay window **{ig.smoothing_window} points** (signal-estimated FWHM "
                f"{ig.fwhm_estimate:.4f} min) · estimated noise SD "
                f"{(f'{ig.noise_sd:.3g} mAU') if ig.noise_sd > 1e-9 else '≈ 0 (noise-free)'} · "
                f"valley depth {fmt(ig.valley_depth_rel * 100, 3, ' %')} · shoulder slope-dip depth "
                f"{fmt(ig.shoulder_depth_rel * 100, 2, ' %')} · curvature minima (d2) in cluster: {ig.curvature_lobes}")
            show_plot(viz.derivative_figure(r), "deriv_chart")
            st.caption("A valley is a sign change of d1 between two maxima. A shoulder is a local minimum of the "
                       "slope magnitude on one flank (two slope maxima, d2 crossing zero twice); the dropline is "
                       "placed at that slope minimum. Dotted lines in the d1 panel: ± k × derivative noise SD.")

        with st.expander("Profile measurements and full result table", expanded=False):
            m1, m2 = r.meas["peak1"], r.meas["peak2"]
            mt = pd.DataFrame({
                "Peak 1": [m1["apex_time"], m1["height"], m1["fwhm"], m1["tangent_width"], m1["symmetry"],
                           m1["asym_b_a_10"], m1["area"]],
                "Peak 2": [m2["apex_time"], m2["height"], m2["fwhm"], m2["tangent_width"], m2["symmetry"],
                           m2["asym_b_a_10"], m2["area"]]},
                index=["Apex time (min)", "Height (mAU)", "FWHM (min)", "Tangent base width (min)",
                       "Symmetry factor As (5 %)", "Asymmetry b/a (10 %)", "Area in window (mAU·min)"])
            st.dataframe(mt.style.format("{:.5f}"), width="stretch")
            st.write(f"Actual resolution: half-height **{r.meas['rs_half_height']:.5f}**, tangent (USP) "
                     f"**{r.meas['rs_tangent']:.5f}** · nominal {PARAMS.nominal_resolution():.5f} · "
                     f"theoretical overlap {r.overlap['overlap_pct_of_p1']:.3f} % of P1 area · zero-bias "
                     f"partition time (reference only) {fmt(r.zero_bias_time, 5)} min")
            tab = r.table()
            tab["Value"] = tab["Value"].astype(str)
            st.dataframe(tab, width="stretch", hide_index=True)

        st.markdown("#### Export")
        e1, e2, e3, e4 = st.columns(4)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        e1.download_button("Chromatogram PNG", data=lambda r=r, opt=opt: viz.chromatogram_png(r, opt),
                           file_name=f"chromatogram_{stamp}.png", mime="image/png", on_click="ignore",
                           width="stretch")
        e2.download_button("Chromatogram data CSV",
                           data=lambda r=r: chromatogram_dataframe(r).to_csv(index=False).encode(),
                           file_name=f"chromatogram_data_{stamp}.csv", mime="text/csv", on_click="ignore",
                           width="stretch")
        e3.download_button("Parameters & results CSV", data=lambda r=r: r.table().to_csv(index=False).encode(),
                           file_name=f"scenario_results_{stamp}.csv", mime="text/csv", on_click="ignore",
                           width="stretch")
        e4.download_button("Traceability report TXT", data=lambda r=r: single_report(r).encode("utf-8"),
                           file_name=f"traceability_{stamp}.txt", mime="text/plain", on_click="ignore",
                           width="stretch")


# ---------------------------------------------------------------------------
# Tab 2 - Scenario explorer and comparison
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=32)
def scenario_overview(base_dict, settings_dict):
    base = ChromatogramParameters(**base_dict)
    s = IntegrationSettings(**settings_dict)
    rows = []
    for sc in SCENARIOS:
        r = simulate(scenario_parameters(base, sc), s)
        rows.append({"ID": sc["id"], "P1 area (%)": sc["p1_area_pct"], "As₂": sc["symmetry2"],
                     "Target Rs": sc["target_resolution"], "Actual Rs": r.actual_rs,
                     "Integration": r.integ.status_label, "Integrated P1 (%)": r.balance.int_pct1,
                     "Integrated P2 (%)": r.balance.int_pct2, "P1 bias (pp)": r.balance.bias1,
                     "P1→P2 (% of total)": r.balance.pct_of_total(r.balance.lost1),
                     "P2→P1 (% of total)": r.balance.pct_of_total(r.balance.gained1)})
    return pd.DataFrame(rows)


def add_snapshot():
    name = st.session_state.get("snap_name", "").strip() or f"Snapshot {len(st.session_state.snapshots) + 1}"
    st.session_state.snapshots[name] = {"params": params_from_state().to_dict(),
                                        "settings": settings_from_state().to_dict()}
    sel = list(st.session_state.get("cmp_sel", []))
    if f"★ {name}" not in sel:
        sel.append(f"★ {name}")
    st.session_state.cmp_sel = sel


def clear_snapshots():
    st.session_state.snapshots = {}
    st.session_state.cmp_sel = [x for x in st.session_state.get("cmp_sel", []) if not x.startswith("★")]


with tabs[1]:
    st.markdown("#### Scenario explorer · 27 predefined conditions")
    st.markdown("<span class='small-note'>Scenarios set the peak 1 area (2, 5, 10 %), the peak 2 symmetry "
                "(0.8, 1.0, 1.2) and the target resolution (0.8, 1.0, 1.5). Peak widths, t₁, acquisition and "
                "integration settings come from the parameter panel. After loading a scenario, any parameter "
                "can be changed in the panel; the chromatogram is recalculated immediately.</span>",
                unsafe_allow_html=True)
    n1, n2, n3 = st.columns([1, 6, 1])
    n1.button("◀ Previous", on_click=nav_scenario, args=(-1,), width="stretch", key="prev2")
    n2.selectbox("Scenario", list(range(len(SCENARIOS))), format_func=lambda i: SCENARIOS[i]["label"],
                 key="scn_select", on_change=on_select_scenario, label_visibility="collapsed")
    n3.button("Next ▶", on_click=nav_scenario, args=(1,), width="stretch", key="next2")
    if st.session_state.active_scenario is None:
        st.info("Custom parameters are active. Select a scenario or use Previous/Next to load one.")
    if RESULT is not None:
        r = RESULT
        sc, modified = scenario_status()
        left, right = st.columns([1, 2.6])
        with left:
            title = sc["id"] if sc else "Custom"
            st.markdown(f"<div class='scn-card'><b>Current: {title}</b>"
                        + (" <span class='small-note'>(modified)</span>" if modified else "")
                        + f"<br>{chip(r.integ.status_label)}</div>", unsafe_allow_html=True)
            b = r.balance
            info = pd.DataFrame({"Value": [
                f"{PARAMS.p1_area_pct:.4f} %", f"{PARAMS.p2_area_pct:.4f} %", f"{PARAMS.symmetry2:.2f}",
                f"{PARAMS.nominal_resolution():.4f}", fmt(r.actual_rs, 4), f"{PARAMS.fwhm1:.3f} / {PARAMS.fwhm2:.3f} min",
                f"{PARAMS.t1:.4f} / {PARAMS.effective_t2():.4f} min", r.integ.status_label,
                fmt(b.int_pct1, 4, " %"), fmt(b.int_pct2, 4, " %"), fmt(b.bias1, 4, " pp"),
                fmt(b.pct_of_total(b.lost1), 4, " %"), fmt(b.pct_of_total(b.gained1), 4, " %")]},
                index=["Peak 1 theoretical area", "Peak 2 theoretical area", "Peak 2 symmetry As₂",
                       "Target / nominal Rs", "Actual Rs", "FWHM P1 / P2", "t₁ / t₂", "Integration type",
                       "Integrated P1", "Integrated P2", "Peak 1 bias", "P1 → P2 transfer", "P2 → P1 transfer"])
            st.dataframe(info, width="stretch")
        with right:
            show_plot(viz.chromatogram_figure(r, viz.DisplayOptions(height=470, uirevision="scn")), "scn_chart")

    with st.expander("All 27 scenarios with the current panel settings", expanded=False):
        base_dict = PARAMS.to_dict()
        ov = scenario_overview(base_dict, SETTINGS.to_dict())
        st.dataframe(ov.style.format({"Actual Rs": "{:.3f}", "Integrated P1 (%)": "{:.4f}",
                                      "Integrated P2 (%)": "{:.4f}", "P1 bias (pp)": "{:+.4f}",
                                      "P1→P2 (% of total)": "{:.4f}", "P2→P1 (% of total)": "{:.4f}"}, na_rep="—"),
                     width="stretch", hide_index=True, height=420)
        st.download_button("Download scenario table CSV", data=ov.to_csv(index=False).encode(),
                           file_name="scenario_overview.csv", mime="text/csv", on_click="ignore")

    st.divider()
    st.markdown("#### Side-by-side comparison")
    options = [s["label"] for s in SCENARIOS] + [f"★ {k}" for k in st.session_state.snapshots]
    st.session_state.setdefault("cmp_sel", [SCENARIOS[i]["label"] for i in (3, 4, 5)])
    st.session_state.cmp_sel = [x for x in st.session_state.cmp_sel if x in options]
    c1, c2, c3, c4 = st.columns([4, 1.4, 1, 1])
    c1.multiselect("Chromatograms to compare (predefined scenarios use the panel's widths/acquisition; "
                   "★ = saved snapshots of complete parameter sets)", options, key="cmp_sel")
    ncols = c2.number_input("Columns", 1, 4, value=2, step=1, key="cmp_cols")
    shared = c3.toggle("Shared axes", value=True, key="cmp_shared")
    fills = c4.toggle("Area fills", value=True, key="cmp_fills")
    s1, s2, s3 = st.columns([3, 1.4, 1.2])
    s1.text_input("Snapshot name", key="snap_name", placeholder="e.g. Rs 1.0, wide peak 2",
                  label_visibility="collapsed")
    s2.button("Add current parameters as snapshot", on_click=add_snapshot, width="stretch")
    s3.button("Clear snapshots", on_click=clear_snapshots, width="stretch")
    sel = st.session_state.cmp_sel
    if len(sel) >= 1:
        cmp_results = []
        for lab in sel:
            if lab.startswith("★"):
                snap = st.session_state.snapshots[lab[2:]]
                cmp_results.append(simulate(ChromatogramParameters(**snap["params"]),
                                            IntegrationSettings(**snap["settings"]), label=lab))
            else:
                sc = next(s for s in SCENARIOS if s["label"] == lab)
                cmp_results.append(simulate(scenario_parameters(PARAMS, sc), SETTINGS, label=sc["label"]))
        show_plot(viz.comparison_figure(cmp_results, shared_axes=shared, ncols=int(ncols), show_fills=fills),
                  "cmp_chart")
        ct = pd.DataFrame([{
            "Chromatogram": r.label, "P1 theo (%)": r.balance.theo_pct1, "P1 int (%)": r.balance.int_pct1,
            "P2 theo (%)": r.balance.theo_pct2, "P2 int (%)": r.balance.int_pct2,
            "P1 bias (pp)": r.balance.bias1, "Integration": r.integ.status_label, "Actual Rs": r.actual_rs,
            "FWHM1": r.params.fwhm1, "FWHM2": r.params.fwhm2, "As₂": r.params.symmetry2,
            "Dropline (min)": r.integ.drop_time if r.integ.integrable else np.nan,
            "P1→P2 (%)": r.balance.pct_of_total(r.balance.lost1),
            "P2→P1 (%)": r.balance.pct_of_total(r.balance.gained1)} for r in cmp_results])
        ct_show = ct.copy()
        for c in ct_show.columns:
            if c not in ("Chromatogram", "Integration"):
                ct_show[c] = [f"{v:.4f}" if np.isfinite(v) else "—" for v in ct_show[c].astype(float)]
        st.dataframe(ct_show, width="stretch", hide_index=True)
        d1, d2, _ = st.columns([1, 1, 3])
        d1.download_button("Comparison PNG",
                           data=lambda res=cmp_results, sh=shared, nc=int(ncols): viz.comparison_png(res, sh, nc),
                           file_name="comparison.png", mime="image/png", on_click="ignore", width="stretch")
        d2.download_button("Comparison table CSV", data=ct.to_csv(index=False).encode(),
                           file_name="comparison.csv", mime="text/csv", on_click="ignore", width="stretch")
    else:
        st.info("Select at least one chromatogram to compare.")


# ---------------------------------------------------------------------------
# Tab 3 - Peak width and resolution
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=64)
def cached_sweep(base_dict, settings_dict, mode, which, scales):
    return width_sweep(ChromatogramParameters(**base_dict), IntegrationSettings(**settings_dict),
                       list(scales), mode, which)


def apply_width_study():
    s = st.session_state
    base = params_from_state()
    f1 = base.fwhm1 * s.ws_scale1
    f2 = base.fwhm2 * s.ws_scale2
    if s.ws_mode.startswith("Mode A"):
        st.session_state.p_t2 = base.effective_t2()
        st.session_state.p_rt_mode = MODE_FIXED
    else:
        set_param("p_target_rs", round(base.nominal_resolution(), 4))
        st.session_state.p_rt_mode = MODE_TARGET
    st.session_state.p_fwhm1 = float(np.clip(round(f1, 4), 0.02, 0.5))
    st.session_state.p_fwhm2 = float(np.clip(round(f2, 4), 0.02, 0.5))
    st.session_state.ws_scale1 = 1.0
    st.session_state.ws_scale2 = 1.0
    _touch()


def build_width_params(base, s1, s2, mode_a):
    p = base.copy(fwhm1=base.fwhm1 * s1, fwhm2=base.fwhm2 * s2, auto_range=True,
                  dt=base.dt * min(1.0, s1, s2))
    if mode_a:
        return p.copy(rt_mode=RT_MODE_FIXED, t2=base.effective_t2())
    return p.copy(rt_mode=RT_MODE_TARGET, target_resolution=base.nominal_resolution())


with tabs[2]:
    st.markdown("#### Peak width versus peak separation")
    st.markdown("<span class='small-note'>The reference chromatogram is the one defined in the parameter "
                "panel. Scale the widths here to separate the effect of peak width from the effect of peak "
                "separation. <b>Mode A</b> keeps both retention times: wider peaks lower the actual "
                "resolution. <b>Mode B</b> keeps the target resolution: t₂ moves so that Rs stays constant "
                "while the widths change.</span>", unsafe_allow_html=True)
    if RESULT is None:
        st.error("Fix the parameter errors first.")
    else:
        st.session_state.setdefault("ws_scale1", 1.0)
        st.session_state.setdefault("ws_scale2", 1.0)
        w1, w2, w3, w4 = st.columns([2.2, 1.6, 1.6, 1.3])
        mode = w1.radio("Mode", ["Mode A · fixed retention times", "Mode B · fixed target resolution"],
                        key="ws_mode")
        w2.slider("Peak 1 width scale", 0.25, 3.0, step=0.05, key="ws_scale1")
        w3.slider("Peak 2 width scale", 0.25, 3.0, step=0.05, key="ws_scale2")
        w4.button("Apply widths to the parameter panel", on_click=apply_width_study, width="stretch",
                  help="Mode A switches the panel to fixed retention times; Mode B to target resolution.")
        mode_a = mode.startswith("Mode A")
        s1, s2 = st.session_state.ws_scale1, st.session_state.ws_scale2
        pm = build_width_params(PARAMS, s1, s2, mode_a)
        ref = RESULT
        try:
            mod = simulate(pm, SETTINGS, label=f"Modified (×{s1:.2f} / ×{s2:.2f})")
        except ValueError as e:
            mod = None
            st.error(str(e))
        if mod is not None:
            ref.label = "Reference (panel)"
            mt = pd.DataFrame({
                "Reference": [PARAMS.fwhm1, PARAMS.fwhm2, PARAMS.effective_t2() - PARAMS.t1,
                              PARAMS.nominal_resolution(), ref.actual_rs, ref.overlap["overlap_pct_of_p1"],
                              ref.integ.status_label, ref.balance.int_pct1, ref.balance.bias1],
                "Modified": [pm.fwhm1, pm.fwhm2, pm.effective_t2() - pm.t1,
                             pm.nominal_resolution() if not mode_a else np.nan, mod.actual_rs,
                             mod.overlap["overlap_pct_of_p1"], mod.integ.status_label, mod.balance.int_pct1,
                             mod.balance.bias1]},
                index=["FWHM peak 1 (min)", "FWHM peak 2 (min)", "Apex separation t₂ − t₁ (min)",
                       "Target resolution", "Actual resolution (profiles)", "Theoretical overlap (% of P1)",
                       "Integration type", "Integrated P1 (%)", "P1 bias (pp)"])
            a, bcol = st.columns([1, 2.4])
            with a:
                st.dataframe(mt.map(lambda v: f"{v:.4f}" if isinstance(v, (float, np.floating)) and np.isfinite(v)
                                    else ("—" if isinstance(v, float) else v)), width="stretch")
                st.caption("Target resolution is shown only where it is imposed (Mode B, or reference in "
                           "target mode). Actual resolution is always re-measured from the profiles.")
            with bcol:
                show_plot(viz.comparison_figure([ref, mod], shared_axes=True, ncols=2), "ws_cmp")
        which = st.segmented_control("Sweep", ["both", "p1", "p2"], default="both", key="ws_which",
                                     format_func={"both": "Both widths", "p1": "Peak 1 width only",
                                                  "p2": "Peak 2 width only"}.get)
        scales = tuple(np.round(np.arange(0.4, 2.51, 0.1), 2))
        da = cached_sweep(PARAMS.to_dict(), SETTINGS.to_dict(), RT_MODE_FIXED, which or "both", scales)
        db = cached_sweep(PARAMS.to_dict(), SETTINGS.to_dict(), RT_MODE_TARGET, which or "both", scales)
        cur = s1 if which == "p1" else (s2 if which == "p2" else s1)
        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown("**Actual resolution vs width**")
            show_plot(viz.sweep_figure(da, db, "actual_rs", "Actual Rs (profiles)", cur), "sw_rs")
        with g2:
            st.markdown("**Theoretical overlap vs width**")
            show_plot(viz.sweep_figure(da, db, "overlap_pct_of_p1", "Overlap (% of P1 area)", cur), "sw_ov")
        with g3:
            st.markdown("**Peak 1 bias vs width**")
            show_plot(viz.sweep_figure(da, db, "bias1", "P1 bias (pp)", cur), "sw_bias")
        st.caption("Gaps in the bias curve mark non-integrable chromatograms. In Mode B the actual resolution "
                   "stays at the target value: changes in bias there reflect the peak-shape/area configuration "
                   "at constant Rs, not a loss of separation.")
        with st.expander("Overlay of chromatograms at several widths", expanded=False):
            sc_list = [0.5, 0.75, 1.0, 1.5, 2.0]
            res_list = [simulate(build_width_params(PARAMS, x if which != "p2" else 1.0,
                                                    x if which != "p1" else 1.0, mode_a), SETTINGS)
                        for x in sc_list]
            show_plot(viz.width_overlay_figure(res_list, [f"× {x:g}" for x in sc_list]), "ws_overlay")
            st.dataframe(pd.DataFrame({"Width scale": sc_list,
                                       "Actual Rs": [r.actual_rs for r in res_list],
                                       "Integration": [r.integ.status_label for r in res_list],
                                       "P1 bias (pp)": [r.balance.bias1 for r in res_list]}),
                         hide_index=True)
        st.download_button("Download sweep CSV (both modes)",
                           data=pd.concat([da.assign(mode="A_fixed_rt"), db.assign(mode="B_fixed_rs")]
                                          ).to_csv(index=False).encode(),
                           file_name="width_resolution_sweep.csv", mime="text/csv", on_click="ignore")


# ---------------------------------------------------------------------------
# Tab 4 - Monte Carlo
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Monte Carlo results…", max_entries=4)
def cached_load(path, mtime):
    return load_results(path)


def list_runs():
    if not MC_DIR.exists():
        return []
    runs = [p for p in MC_DIR.iterdir() if (p / "mc_config.json").exists() and (p / "mc_successful.csv").exists()]
    return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)


def load_run(path: Path):
    st.session_state.mc = cached_load(str(path), (path / "mc_config.json").stat().st_mtime)
    st.session_state.mc_loaded_from = str(path)


with tabs[3]:
    st.markdown("#### Monte Carlo simulation")
    st.markdown("<span class='small-note'>Independent of the interactive explorer: chromatograms are generated "
                "and integrated in batches with the same integration engine and then discarded; only "
                "per-simulation results are kept and written to CSV. The explorer never needs this run.</span>",
                unsafe_allow_html=True)
    with st.form("mc_form"):
        f1, f2, f3, f4 = st.columns(4)
        n_sim = f1.number_input("Number of simulations", 1000, 5_000_000, value=1_000_000, step=50_000)
        seed = f2.number_input("Random seed (documented)", 0, 2**31 - 1, value=DEFAULT_MC_SEED, step=1)
        batch = f3.number_input("Batch size", 500, 50_000, value=5000, step=500)
        ppf = f4.number_input("Points per FWHM", 10, 200, value=40, step=5)
        g1, g2, g3, g4 = st.columns(4)
        a_rng = g1.slider("Peak 1 area range (%)", 0.0, 100.0, (0.0, 100.0), step=0.5)
        rs_rng = g2.slider("Resolution range", 0.3, 3.0, (0.8, 2.0), step=0.05)
        fw1 = g3.number_input("FWHM peak 1 (min)", 0.02, 0.5, value=float(PARAMS.fwhm1), step=0.005, format="%.3f")
        fw2 = g4.number_input("FWHM peak 2 (min)", 0.02, 0.5, value=float(PARAMS.fwhm2), step=0.005, format="%.3f")
        syms = st.multiselect("Peak 2 symmetry levels (equiprobable)", [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4],
                              default=[0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4])
        st.caption("Peak 1 symmetry 1.0 (Gaussian) · peak 2 area = 100 % − peak 1 · noise-free, flat baseline · "
                   "integration thresholds from the parameter panel. Expected run time for 1,000,000 "
                   "chromatograms: roughly 2–4 minutes on a typical laptop.")
        submitted = st.form_submit_button("Run Monte Carlo simulation", type="primary")
    if submitted:
        if not syms:
            st.error("Select at least one symmetry level.")
        else:
            cfg = MonteCarloConfig(n_simulations=int(n_sim), seed=int(seed), batch_size=int(batch),
                                   p1_area_min=a_rng[0], p1_area_max=a_rng[1], rs_min=rs_rng[0], rs_max=rs_rng[1],
                                   symmetry2_levels=tuple(sorted(syms)), fwhm1=float(fw1), fwhm2=float(fw2),
                                   points_per_fwhm=float(ppf), total_area=float(PARAMS.total_area), t1=float(PARAMS.t1))
            out_dir = MC_DIR / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_n{int(n_sim)}_seed{int(seed)}"
            bar = st.progress(0.0, text="Starting…")

            def prog(done, total, el):
                rate = done / el if el > 0 else 0
                eta = (total - done) / rate if rate > 0 else float("nan")
                bar.progress(done / total, text=f"{done:,} / {total:,} chromatograms · {el:.0f} s elapsed · "
                                                f"≈ {eta:.0f} s remaining")

            out = run_monte_carlo(cfg, str(out_dir), SETTINGS, progress=prog)
            bar.progress(1.0, text=f"Finished in {out['meta']['runtime_s']:.1f} s · results in {out_dir}")
            cached_load.clear()
            load_run(out_dir)
            st.success("Monte Carlo finished. Results are available below and in the Statistical Analysis tab.")

    runs = list_runs()
    if runs:
        l1, l2 = st.columns([4, 1])
        names = [p.name for p in runs]
        cur = Path(st.session_state.mc_loaded_from).name if st.session_state.mc_loaded_from else None
        pick = l1.selectbox("Saved runs (mc_results/)", names, index=names.index(cur) if cur in names else 0)
        if l2.button("Load selected run", width="stretch"):
            load_run(MC_DIR / pick)
    mc = st.session_state.mc
    if mc is None and runs:
        load_run(runs[0])
        mc = st.session_state.mc
    if mc is not None:
        meta = mc["meta"]
        st.markdown(f"**Loaded run:** `{st.session_state.mc_loaded_from}` · created {meta['created_utc']} · "
                    f"seed {meta['config']['seed']} · runtime {meta['runtime_s']:.1f} s")
        summ = mc["summary"]
        res = mc["results"]
        k1, k2, k3, k4, k5 = st.columns(5)
        n = len(res)
        ok = res[res.status_code != 0]
        k1.metric("Simulations", f"{n:,}")
        k2.metric("Integration success", f"{100 * len(ok) / n:.2f} %")
        k3.metric("Valley", f"{100 * (res.status_code == 1).mean():.2f} %")
        k4.metric("Shoulder", f"{100 * (res.status_code == 2).mean():.2f} %")
        k5.metric("Mean |P1 bias| (integrated)", f"{ok['abs_bias1'].mean():.4f} pp")
        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.dataframe(summ.assign(Value=[f"{v:,.0f}" if float(v).is_integer() else f"{v:,.4f}" for v in summ["Value"]]),
                         width="stretch", hide_index=True, height=360)
        with c2:
            st.markdown("**Downloads**")
            files = mc["files"]
            for key, label in [("summary", "Simulation summary CSV"), ("by_resolution", "Summary by resolution CSV"),
                               ("by_symmetry", "Summary by symmetry CSV"), ("report", "Traceability report TXT"),
                               ("config", "Configuration JSON"), ("successful", "Successfully integrated CSV"),
                               ("rejected", "Rejected (non-integrable) CSV")]:
                pth = files.get(key)
                if pth and os.path.exists(pth):
                    size = os.path.getsize(pth)
                    sz = f"{size / 1e6:.1f} MB" if size > 1e5 else f"{size / 1e3:.1f} kB"
                    st.download_button(f"{label} ({sz})", data=lambda p=pth: open(p, "rb").read(),
                                       file_name=os.path.basename(pth), on_click="ignore", key=f"dl_{key}",
                                       width="stretch")

            def zip_all(fs=dict(files)):
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                    for p in fs.values():
                        if os.path.exists(p):
                            z.write(p, arcname=os.path.basename(p))
                return buf.getvalue()

            st.download_button("All results as ZIP", data=zip_all, file_name="monte_carlo_results.zip",
                               mime="application/zip", on_click="ignore", width="stretch", type="primary")
        with st.expander("Traceability report", expanded=False):
            st.code(mc.get("report", ""), language=None)
    else:
        st.info("No Monte Carlo results yet. Configure and run a simulation above, or run it from the command "
                "line: `python simulation_engine.py --n 1000000 --out mc_results/my_run`.")


# ---------------------------------------------------------------------------
# Tab 5 - Statistical analysis
# ---------------------------------------------------------------------------
def open_mc_sim(sim_id):
    mc = st.session_state.mc
    res = mc["results"]
    row = res[res.sim_id == sim_id]
    if row.empty:
        st.session_state.mc_open_error = f"Simulation #{sim_id} not found."
        return
    row = row.iloc[0]
    cfgd = dict(mc["meta"]["config"])
    cfgd["symmetry2_levels"] = tuple(cfgd["symmetry2_levels"])
    cfg = MonteCarloConfig(**cfgd)
    # recover the exact (double precision) inputs from the documented seed
    area, rs, sym = cfg.draw_parameters()
    i = int(sim_id)
    p = cfg.explorer_parameters(area[i], rs[i], sym[i])
    apply_params_to_state(p, IntegrationSettings(**mc["meta"]["integration_settings"]))
    st.session_state.active_scenario = None
    st.session_state.from_mc_sim = i
    st.session_state.mc_open_error = None


def _memo(key, fn):
    store = st.session_state.setdefault("_memo", {})
    if key not in store:
        if len(store) > 40:
            store.clear()
        store[key] = fn()
    return store[key]


with tabs[4]:
    st.markdown("#### Statistical analysis of Monte Carlo results")
    mc = st.session_state.mc
    if mc is None:
        st.info("Load or run a Monte Carlo simulation in the Monte Carlo tab first.")
    else:
        res = mc["results"]
        cfg = mc["meta"]["config"]
        run_id = st.session_state.mc_loaded_from
        f1, f2, f3, f4 = st.columns([1.3, 1.3, 1.4, 1.4])
        rs_lo, rs_hi = float(cfg["rs_min"]), float(cfg["rs_max"])
        rs_f = f1.slider("Resolution range", rs_lo, rs_hi, (rs_lo, rs_hi), step=0.01, key="f_rs")
        ar_f = f2.slider("Peak 1 area range (%)", float(cfg["p1_area_min"]), float(cfg["p1_area_max"]),
                         (float(cfg["p1_area_min"]), float(cfg["p1_area_max"])), step=0.5, key="f_area")
        sym_levels = sorted(float(x) for x in cfg["symmetry2_levels"])
        sym_f = f3.multiselect("Peak 2 symmetry", sym_levels, default=sym_levels, key="f_sym")
        type_f = f4.multiselect("Integration type (bias plots)", ["Valley", "Shoulder"], default=["Valley", "Shoulder"],
                                key="f_type")
        fkey = (run_id, rs_f, ar_f, tuple(sym_f), tuple(type_f))

        def compute():
            base = res[(res.resolution >= rs_f[0]) & (res.resolution <= rs_f[1]) &
                       (res.p1_area_pct >= ar_f[0]) & (res.p1_area_pct <= ar_f[1]) &
                       (res.symmetry2.astype(np.float64).round(2).isin([round(float(s), 2) for s in sym_f]))]
            codes = [{"Valley": 1, "Shoulder": 2}[t] for t in type_f]
            integ = base[base.status_code.isin(codes)]
            return base, integ

        base, integ = _memo(("filter",) + fkey, compute)
        n_all = len(base)
        n_ok = int((base.status_code != 0).sum())
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Simulations in filter", f"{n_all:,}")
        s2.metric("Integration success rate", f"{100 * n_ok / n_all:.2f} %" if n_all else "n/a",
                  help="Successfully integrated / all simulations in the filter (independent of the type filter).")
        s3.metric("Bias sample size", f"{len(integ):,}", help="Successfully integrated simulations of the selected types.")
        s4.metric("Mean P1 bias", f"{integ.bias1.mean():+.4f} pp" if len(integ) else "n/a")
        s5.metric("Mean |P1 bias|", f"{integ.abs_bias1.mean():.4f} pp" if len(integ) else "n/a")
        st.caption("Success rates refer to all simulations in the filter; all bias statistics refer only to "
                   "successfully integrated chromatograms of the selected integration types.")
        if n_all == 0:
            st.warning("No simulations match the filter.")
        else:
            rs_edges = np.round(np.linspace(rs_f[0], rs_f[1], 25), 4)
            ar_edges = np.linspace(ar_f[0], ar_f[1], 41)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Peak 1 bias vs resolution**")
                show_plot(_memo(("b_rs",) + fkey, lambda: viz.binned_bias_figure(
                    integ, "resolution", rs_edges, "Resolution (Rs)")), "st_b_rs")
            with c2:
                st.markdown("**Peak 1 bias vs theoretical peak 1 area**")
                show_plot(_memo(("b_ar",) + fkey, lambda: viz.binned_bias_figure(
                    integ, "p1_area_pct", ar_edges, "Peak 1 theoretical area (%)")), "st_b_ar")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Peak 1 bias vs peak 2 symmetry**")
                show_plot(_memo(("b_sym",) + fkey, lambda: viz.box_by_category_figure(
                    integ, "symmetry2", "Peak 2 symmetry factor As₂")), "st_b_sym")
            with c2:
                st.markdown("**Valley vs shoulder integration bias**")
                show_plot(_memo(("b_type",) + fkey, lambda: viz.binned_bias_figure(
                    integ, "resolution", rs_edges, "Resolution (Rs)", by_type=True)), "st_b_type")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Integration outcome vs resolution** (all simulations in filter)")
                show_plot(_memo(("succ",) + fkey, lambda: viz.success_rate_figure(base, rs_edges)), "st_succ")
            with c2:
                st.markdown("**Bias by integration type** (whiskers: 5th–95th percentile)")
                show_plot(_memo(("box_type",) + fkey, lambda: viz.box_by_category_figure(
                    integ.assign(type_lbl=integ.integration_type.astype(str)), "type_lbl", "Integration type",
                    color_map=viz.STATUS_COLORS)), "st_box_type")
            hm1, hm2 = st.columns([3, 1])
            stat = hm2.radio("Heatmap statistic", ["mean", "abs"], format_func={"mean": "Mean bias",
                                                                                 "abs": "Mean |bias|"}.get,
                             key="hm_stat")
            min_n = hm2.number_input("Hide cells with n <", 1, 10000, value=20, key="hm_min")
            with hm1:
                st.markdown("**Heatmap of peak 1 bias vs resolution and peak 1 area**")
                show_plot(_memo(("hm", stat, min_n) + fkey, lambda: viz.heatmap_figure(
                    integ, np.round(np.linspace(rs_f[0], rs_f[1], 25), 4), np.linspace(ar_f[0], ar_f[1], 21),
                    stat=stat, min_n=int(min_n))), "st_hm")
            c1, c2 = st.columns(2)
            logy = st.toggle("Logarithmic count axis for distributions", value=True, key="hist_log")
            with c1:
                show_plot(_memo(("h1", logy) + fkey, lambda: viz.histogram_figure(
                    integ.bias1.values, "Distribution of peak 1 bias", "Peak 1 bias (pp)", log_y=logy)), "st_h1")
            with c2:
                show_plot(_memo(("h2", logy) + fkey, lambda: viz.histogram_figure(
                    integ.abs_bias1.values, "Distribution of absolute peak 1 bias", "|Peak 1 bias| (pp)",
                    log_y=logy, color="#11427d")), "st_h2")

            st.divider()
            st.markdown("#### Inspect an individual simulation in the Interactive Explorer")
            st.caption("The chromatogram is regenerated on demand from the documented seed; the 1,000,000 "
                       "simulations are not rerun.")
            top = integ.reindex(integ.abs_bias1.sort_values(ascending=False).index).head(15)
            st.dataframe(top[["sim_id", "p1_area_pct", "resolution", "symmetry2", "integration_type", "int_pct1",
                              "bias1"]].style.format({"p1_area_pct": "{:.3f}", "resolution": "{:.3f}",
                                                      "symmetry2": "{:.1f}", "int_pct1": "{:.4f}",
                                                      "bias1": "{:+.4f}"}),
                         hide_index=True, width="stretch")
            o1, o2, _ = st.columns([1, 1.4, 3])
            sim_id = o1.number_input("Simulation ID", 0, int(res.sim_id.max()),
                                     value=int(top.sim_id.iloc[0]) if len(top) else 0, step=1, key="open_id")
            o2.button("Open in Interactive Explorer", on_click=open_mc_sim, args=(int(sim_id),), type="primary",
                      width="stretch")
            if st.session_state.get("mc_open_error"):
                st.error(st.session_state.mc_open_error)
            elif st.session_state.from_mc_sim is not None:
                st.success(f"Simulation #{st.session_state.from_mc_sim} is loaded in the parameter panel - open "
                           "the Interactive Explorer tab.")


# ---------------------------------------------------------------------------
# Tab 6 - Model & methods
# ---------------------------------------------------------------------------
with tabs[5]:
    st.markdown(r"""
#### Peak model
Both peaks are **bi-Gaussian** (split-Gaussian) profiles sharing apex time $t_R$ and height $h$:

$$y(t)=h\,\exp\!\left(-\frac{(t-t_R)^2}{2\sigma^2}\right),\quad \sigma=\sigma_L\ (t<t_R),\ \ \sigma=\sigma_R\ (t\ge t_R)$$

* Area $A = h\sqrt{\pi/2}\,(\sigma_L+\sigma_R)$, width at half height $W_{0.5}=\sqrt{2\ln 2}\,(\sigma_L+\sigma_R)$.
* The **peak width** control is $W_{0.5}$ (FWHM). At constant FWHM, height and area do not depend on symmetry.
* The **symmetry** control is the Ph. Eur. 2.2.46 / USP symmetry factor $A_s = W_{0.05}/(2d)$. For this model
  $A_s = (\sigma_L+\sigma_R)/(2\sigma_L)$, i.e. $\sigma_R/\sigma_L = 2A_s-1$ (equal to the asymmetry factor $b/a$).
  $A_s=1$: symmetric; $A_s<1$: fronting (broader leading edge); $A_s>1$: tailing (broader trailing edge).
* Peak 1 is Gaussian ($A_s = 1$). Theoretical areas are exact: $A_1 = A_{tot}\cdot\%_1/100$, $A_2 = A_{tot}-A_1$.

#### Resolution
$$R_s = \sqrt{2\ln 2}\,\frac{t_2-t_1}{W_{0.5,1}+W_{0.5,2}} \approx 1.1774\,\frac{t_2-t_1}{W_{0.5,1}+W_{0.5,2}}$$
(Ph. Eur. rounds the constant to 1.18). For bi-Gaussian peaks this equals the tangent (USP) resolution.
*Target* mode places $t_2 = t_1 + R_s (W_1+W_2)/1.1774$. *Actual* resolution is re-measured numerically on the
generated individual profiles (apex by one-sided log-parabola fits, half-height crossings by local cubic
interpolation, tangents at the inflection points).

#### Integration (signal only)
1. Baseline = median of the first and last 5 % of the window (flat or linear model).
2. Noise = 1.4826 × MAD of the baseline regions (signal and derivatives).
3. Savitzky–Golay smoothing and derivatives (cubic), window = 0.25 × FWHM estimated from the signal.
4. **Valley** (priority 1): second maximum ≥ max(k·σ, 0.1 % of main maximum) and dip ≥ max(0.1 % of the
   smaller maximum, k·σ) → dropline at the valley minimum.
5. **Shoulder** (priority 2): on one flank the slope has two maxima separated by a slope minimum (d2 changes
   sign twice); slope-dip depth ≥ 5 % of the smaller slope maximum and ≥ k·σ(d1) → dropline at the slope minimum.
6. **Non-integrable** (priority 3) otherwise — no result is forced.
7. Integration limits: outward from the outermost component until the smoothed signal < max(k·σ, 0.01 % of H).
8. Trapezoidal areas with exact interpolation at the dropline.

All thresholds are editable in *Integration thresholds (advanced)* and recorded in every report.

#### Bias and area transfer
$\text{bias}_k = \%_{k,\text{theoretical}} - \%_{k,\text{integrated}}$ (percentage points). Positive: underestimated.
With dropline $t_d$: lost$_1 = \int_{t_d}^{t_e} p_1$ (P1 signal assigned to P2), gained$_1 = \int_{t_s}^{t_d} p_2$
(P2 signal assigned to P1); lost$_1$ = gained$_2$ and gained$_1$ = lost$_2$ exactly. The integrated area obeys
$I_1 = T_1 - \text{lost}_1 + \text{gained}_1 - \text{outside}_1 + \text{residual}_1$.

#### Limitations
This is a mathematical model. It is **not** experimentally validated chromatographic behaviour: real peaks
(e.g. exponentially modified shapes), detector non-linearity, drift and real integrator event logic may differ.
""")

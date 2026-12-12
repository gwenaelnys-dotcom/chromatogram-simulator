"""
simulation_engine.py
====================

* :func:`simulate` - one chromatogram on demand (interactive explorer).
* :func:`predefined_scenarios` - the 27 scenario grid.
* :func:`width_sweep` - peak-width / resolution investigation.
* :func:`run_monte_carlo` - batched Monte Carlo (default 1,000,000
  chromatograms) that never keeps signals in memory and writes CSV files.
* Traceability report builders.

The Monte Carlo and the interactive explorer are independent: the explorer
always generates a single chromatogram from the selected parameters.

Command line::

    python simulation_engine.py --n 1000000 --seed 20261211 --out mc_results
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from itertools import product
from typing import Callable, Optional

import numpy as np
import pandas as pd

from chromatogram_engine import (ChromatogramParameters, Chromatogram, generate_chromatogram,
                                 generate_batch, separation_for_resolution, time_axis,
                                 measure_peak, actual_resolution, RT_MODE_TARGET, RT_MODE_FIXED,
                                 SQRT_2LN2)
from integration_engine import (IntegrationSettings, IntegrationResult, integrate, integrate_batch,
                                STATUS_LABELS, STATUS_NON_INTEGRABLE, STATUS_VALLEY,
                                STATUS_SHOULDER, REASON_TEXT)
from analysis_engine import (AreaBalance, compute_area_balance, batch_area_balance,
                             profile_measurements, overlap_metrics, zero_bias_partition_time,
                             results_table)

DEFAULT_MC_SEED = 20261211
APP_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Single chromatogram
# ---------------------------------------------------------------------------
@dataclass
class SimulationResult:
    params: ChromatogramParameters
    settings: IntegrationSettings
    chrom: Chromatogram
    integ: IntegrationResult
    balance: AreaBalance
    meas: dict
    overlap: dict
    zero_bias_time: float
    label: str = ""

    @property
    def actual_rs(self) -> float:
        return self.meas["rs_half_height"]

    def table(self) -> pd.DataFrame:
        return results_table(self.params, self.integ, self.balance, self.meas)


def simulate(params: ChromatogramParameters, settings: Optional[IntegrationSettings] = None,
             label: str = "") -> SimulationResult:
    settings = settings or IntegrationSettings()
    problems = params.validate()
    if problems:
        raise ValueError(" ".join(problems))
    chrom = generate_chromatogram(params)
    integ = integrate(chrom.t, chrom.signal, settings)
    bal = compute_area_balance(chrom, integ)
    meas = profile_measurements(chrom)
    ov = overlap_metrics(chrom.t, chrom.p1, chrom.p2)
    zb = zero_bias_partition_time(chrom.t, chrom.p1, chrom.p2)
    return SimulationResult(params, settings, chrom, integ, bal, meas, ov, zb, label)


def chromatogram_dataframe(r: SimulationResult) -> pd.DataFrame:
    """Point-by-point export of the current chromatogram."""
    c, ig = r.chrom, r.integ
    t = c.t
    assign = np.zeros(t.size, dtype=int)
    if ig.integrable:
        assign[(t >= ig.start_time) & (t < ig.drop_time)] = 1
        assign[(t >= ig.drop_time) & (t <= ig.end_time)] = 2
    nearest = np.zeros(t.size, dtype=int)
    if ig.integrable:
        nearest[int(np.argmin(np.abs(t - ig.drop_time)))] = 1
    return pd.DataFrame({
        "time_min": t,
        "peak1_theoretical_mAU": c.p1,
        "peak2_theoretical_mAU": c.p2,
        "combined_noise_free_mAU": c.combined_true,
        "recorded_signal_mAU": c.signal,
        "true_baseline_mAU": c.baseline_true,
        "integration_baseline_mAU": ig.raw["baseline"],
        "baseline_corrected_signal_mAU": ig.raw["corrected"],
        "smoothed_signal_mAU": ig.raw["smoothed"],
        "first_derivative_mAU_per_min": ig.raw["d1"],
        "second_derivative_mAU_per_min2": ig.raw["d2"],
        "assigned_component": assign,          # 0 = not integrated, 1 = peak 1, 2 = peak 2
        "integration_boundary_time_min": ig.drop_time if ig.integrable else np.nan,
        "is_nearest_boundary_point": nearest,
    })


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
SCENARIO_AREAS = (2.0, 5.0, 10.0)
SCENARIO_SYMMETRIES = (0.8, 1.0, 1.2)
SCENARIO_RESOLUTIONS = (0.8, 1.0, 1.5)


def predefined_scenarios() -> list:
    out = []
    for n, (a, s, rs) in enumerate(product(SCENARIO_AREAS, SCENARIO_SYMMETRIES, SCENARIO_RESOLUTIONS), 1):
        out.append({"id": f"S{n:02d}", "p1_area_pct": a, "symmetry2": s, "target_resolution": rs,
                    "label": f"S{n:02d} · P1 {a:g} % · As₂ {s:.1f} · Rs {rs:.1f}"})
    return out


def scenario_parameters(base: ChromatogramParameters, scenario: dict) -> ChromatogramParameters:
    return base.copy(p1_area_pct=scenario["p1_area_pct"], symmetry2=scenario["symmetry2"],
                     target_resolution=scenario["target_resolution"], rt_mode=RT_MODE_TARGET)


# ---------------------------------------------------------------------------
# Peak width / resolution investigation
# ---------------------------------------------------------------------------
def width_sweep(base: ChromatogramParameters, settings: IntegrationSettings, scales,
                mode: str, which: str = "both") -> pd.DataFrame:
    """Scale peak widths and record resolution, overlap and integration.

    mode = RT_MODE_FIXED  (Mode A): retention times fixed at the base values.
    mode = RT_MODE_TARGET (Mode B): t2 re-computed to keep the target Rs.
    which = 'p1', 'p2' or 'both'.
    """
    t2_base = base.effective_t2()
    rows = []
    for sc in scales:
        f1 = base.fwhm1 * (sc if which in ("p1", "both") else 1.0)
        f2 = base.fwhm2 * (sc if which in ("p2", "both") else 1.0)
        p = base.copy(fwhm1=f1, fwhm2=f2, rt_mode=mode, t2=t2_base,
                      target_resolution=base.nominal_resolution() if mode == RT_MODE_TARGET else base.target_resolution,
                      auto_range=True)
        # keep the sampling density (points per FWHM) constant
        p.dt = base.dt * min(1.0, f1 / base.fwhm1, f2 / base.fwhm2)
        r = simulate(p, settings)
        rows.append({
            "width_scale": sc, "fwhm1": f1, "fwhm2": f2, "t2": p.effective_t2(),
            "target_rs": p.nominal_resolution() if mode == RT_MODE_TARGET else np.nan,
            "nominal_rs": p.nominal_resolution(), "actual_rs": r.actual_rs,
            "overlap_pct_of_p1": r.overlap["overlap_pct_of_p1"],
            "integration_type": r.integ.status_label,
            "int_pct1": r.balance.int_pct1, "bias1": r.balance.bias1,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------
@dataclass
class MonteCarloConfig:
    n_simulations: int = 1_000_000
    seed: int = DEFAULT_MC_SEED
    batch_size: int = 5000
    p1_area_min: float = 0.0
    p1_area_max: float = 100.0
    rs_min: float = 0.8
    rs_max: float = 2.0
    symmetry1: float = 1.0
    symmetry2_levels: tuple = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4)
    total_area: float = 100.0
    t1: float = 5.0
    fwhm1: float = 0.10
    fwhm2: float = 0.10
    points_per_fwhm: float = 40.0
    window_margin_fwhm: float = 8.0
    baseline_offset: float = 0.0
    noise_sd: float = 0.0
    profile_check_samples: int = 2000

    def grid(self):
        fw = max(self.fwhm1, self.fwhm2)
        dt = min(self.fwhm1, self.fwhm2) / self.points_per_fwhm
        dmax = float(separation_for_resolution(self.rs_max, self.fwhm1, self.fwhm2))
        lo = self.t1 - self.window_margin_fwhm * fw
        hi = self.t1 + dmax + self.window_margin_fwhm * fw
        return time_axis(lo, hi, dt)

    def to_dict(self):
        d = asdict(self)
        d["symmetry2_levels"] = list(self.symmetry2_levels)
        return d

    def draw_parameters(self):
        """All random inputs, drawn up-front so that results do not depend
        on the batch size (numpy PCG64 generator, documented seed)."""
        rng = np.random.default_rng(self.seed)
        n = self.n_simulations
        area = rng.uniform(self.p1_area_min, self.p1_area_max, n)
        rs = rng.uniform(self.rs_min, self.rs_max, n)
        sym_levels = np.asarray(self.symmetry2_levels, dtype=float)
        sym = sym_levels[rng.integers(0, sym_levels.size, n)]
        return area, rs, sym

    def explorer_parameters(self, area, rs, sym) -> ChromatogramParameters:
        t = self.grid()
        return ChromatogramParameters(
            p1_area_pct=float(area), total_area=self.total_area, t1=self.t1, fwhm1=self.fwhm1,
            fwhm2=self.fwhm2, symmetry2=float(sym), symmetry1=self.symmetry1, rt_mode=RT_MODE_TARGET,
            target_resolution=float(rs), dt=float(t[1] - t[0]), auto_range=False,
            t_start=float(t[0]), t_end=float(t[-1]), baseline_offset=self.baseline_offset,
            noise_sd=self.noise_sd)


MC_COLUMNS = ["sim_id", "p1_area_pct", "p2_area_pct", "resolution", "symmetry1", "symmetry2",
              "integration_type", "status_code", "reason_code", "drop_time_min",
              "theo_area1", "theo_area2", "int_area1", "int_area2",
              "int_pct1", "int_pct2", "bias1", "bias2", "abs_bias1",
              "lost1_p1_to_p2", "gained1_p2_to_p1", "transfer_bias_pp",
              "valley_depth_rel", "shoulder_depth_rel"]


def _batch(cfg: MonteCarloConfig, t, ids, area, rs, sym, settings):
    T1 = cfg.total_area * area / 100.0
    T2 = cfg.total_area - T1
    t2 = cfg.t1 + separation_for_resolution(rs, cfg.fwhm1, cfg.fwhm2)
    P1, P2 = generate_batch(t, cfg.t1, cfg.fwhm1, T1, cfg.symmetry1, t2, cfg.fwhm2, T2, sym)
    Y = P1 + P2 + cfg.baseline_offset
    if cfg.noise_sd > 0:
        nrng = np.random.default_rng([cfg.seed, int(ids[0])])
        Y = Y + nrng.normal(0.0, cfg.noise_sd, Y.shape)
    res = integrate_batch(t, Y, settings, return_diagnostics=True)
    bal = batch_area_balance(t, P1, P2, res["corrected"], res, T1, T2)
    status = res["status"]
    df = pd.DataFrame({
        "sim_id": ids, "p1_area_pct": area, "p2_area_pct": 100.0 - area, "resolution": rs,
        "symmetry1": cfg.symmetry1, "symmetry2": sym,
        "integration_type": pd.Categorical.from_codes(status, ["Non-integrable", "Valley", "Shoulder"]),
        "status_code": status, "reason_code": res["reason"],
        "drop_time_min": res["drop_time"],
        "theo_area1": T1, "theo_area2": T2, "int_area1": bal["int_area1"], "int_area2": bal["int_area2"],
        "int_pct1": bal["int_pct1"], "int_pct2": bal["int_pct2"], "bias1": bal["bias1"],
        "bias2": bal["bias2"], "abs_bias1": np.abs(bal["bias1"]),
        "lost1_p1_to_p2": bal["lost1"], "gained1_p2_to_p1": bal["gained1"],
        "transfer_bias_pp": bal["transfer_bias_pp"],
        "valley_depth_rel": res["valley_depth_rel"], "shoulder_depth_rel": res["shoulder_depth_rel"],
    })
    # numerical consistency of the gain/loss identity (single dropline, flat baseline)
    integ = status != STATUS_NON_INTEGRABLE
    ident = np.abs(bal["int_area1"] - (bal["theo_area1"] - bal["lost1"] + bal["gained1"]
                                      - bal["outside1"] + bal["residual1"]))
    max_ident = float(np.nanmax(ident[integ])) if integ.any() else 0.0
    return df, max_ident


def run_monte_carlo(cfg: MonteCarloConfig, out_dir: str,
                    settings: Optional[IntegrationSettings] = None,
                    progress: Optional[Callable[[int, int, float], None]] = None) -> dict:
    """Run the Monte Carlo in batches and write results to ``out_dir``.

    Files written:
      mc_successful.csv, mc_rejected.csv, mc_summary.csv, mc_by_resolution.csv,
      mc_by_symmetry.csv, mc_config.json, mc_traceability_report.txt
    Returns a dict with the summary and the path of every file.
    """
    settings = settings or IntegrationSettings()
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    t = cfg.grid()
    area, rs, sym = cfg.draw_parameters()
    n = cfg.n_simulations
    f_ok = os.path.join(out_dir, "mc_successful.csv")
    f_rej = os.path.join(out_dir, "mc_rejected.csv")
    for f in (f_ok, f_rej):
        if os.path.exists(f):
            os.remove(f)
    parts = []
    max_ident = 0.0
    done = 0
    for b0 in range(0, n, cfg.batch_size):
        b1 = min(n, b0 + cfg.batch_size)
        ids = np.arange(b0, b1)
        df, mi = _batch(cfg, t, ids, area[b0:b1], rs[b0:b1], sym[b0:b1], settings)
        max_ident = max(max_ident, mi)
        ok = df["status_code"] != STATUS_NON_INTEGRABLE
        df[ok].to_csv(f_ok, mode="a", header=not os.path.exists(f_ok), index=False, float_format="%.8g")
        df[~ok].drop(columns=["int_area1", "int_area2", "int_pct1", "int_pct2", "bias1", "bias2", "abs_bias1",
                               "lost1_p1_to_p2", "gained1_p2_to_p1", "transfer_bias_pp", "drop_time_min"]
                     ).to_csv(f_rej, mode="a", header=not os.path.exists(f_rej), index=False, float_format="%.8g")
        parts.append(compact(df))
        done = b1
        if progress:
            progress(done, n, time.time() - t0)
    results = pd.concat(parts, ignore_index=True)
    runtime = time.time() - t0

    # independent check: actual resolution re-measured from profiles on a subsample
    rs_check = _resolution_check(cfg, t, area, rs, sym)

    summary = summarize(results)
    by_rs = grouped_summary(results, "resolution", np.round(np.arange(cfg.rs_min, cfg.rs_max + 1e-9, 0.1), 2))
    by_sym = grouped_summary(results, "symmetry2", None)
    f_sum = os.path.join(out_dir, "mc_summary.csv")
    f_rs = os.path.join(out_dir, "mc_by_resolution.csv")
    f_sym = os.path.join(out_dir, "mc_by_symmetry.csv")
    summary.to_csv(f_sum, index=False)
    by_rs.to_csv(f_rs, index=False)
    by_sym.to_csv(f_sym, index=False)
    meta = {"app_version": APP_VERSION, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "runtime_s": runtime, "n_points_per_chromatogram": int(t.size),
            "time_window_min": [float(t[0]), float(t[-1])], "dt_min": float(t[1] - t[0]),
            "config": cfg.to_dict(), "integration_settings": settings.to_dict(),
            "max_gain_loss_identity_error": max_ident, "resolution_check": rs_check,
            "software": software_versions()}
    f_cfg = os.path.join(out_dir, "mc_config.json")
    with open(f_cfg, "w") as fh:
        json.dump(meta, fh, indent=2, default=float)
    files = {"successful": f_ok, "rejected": f_rej, "summary": f_sum, "by_resolution": f_rs,
             "by_symmetry": f_sym, "config": f_cfg}
    report = monte_carlo_report(meta, summary, by_rs, by_sym, files)
    f_rep = os.path.join(out_dir, "mc_traceability_report.txt")
    with open(f_rep, "w", encoding="utf-8") as fh:
        fh.write(report)
    files["report"] = f_rep
    return {"results": results, "summary": summary, "by_resolution": by_rs, "by_symmetry": by_sym,
            "meta": meta, "files": files, "report": report}


def compact(df: pd.DataFrame) -> pd.DataFrame:
    """Memory-light copy of the per-simulation table for the dashboard."""
    keep = ["sim_id", "p1_area_pct", "resolution", "symmetry2", "integration_type", "status_code",
            "reason_code", "int_pct1", "bias1", "abs_bias1", "transfer_bias_pp"]
    out = df[keep].copy()
    for c in ["p1_area_pct", "resolution", "symmetry2", "int_pct1", "bias1", "abs_bias1", "transfer_bias_pp"]:
        out[c] = out[c].astype(np.float32)
    out["sim_id"] = out["sim_id"].astype(np.int32)
    out["status_code"] = out["status_code"].astype(np.int8)
    out["reason_code"] = out["reason_code"].astype(np.int8)
    return out


def _resolution_check(cfg, t, area, rs, sym):
    n = min(cfg.profile_check_samples, cfg.n_simulations)
    if n == 0:
        return {}
    rng = np.random.default_rng(cfg.seed + 1)
    sel = rng.choice(cfg.n_simulations, n, replace=False)
    dev = []
    for i in sel:
        p = cfg.explorer_parameters(max(area[i], 1.0), rs[i], sym[i])   # area does not affect Rs
        p1, p2 = p.peaks()
        m1, m2 = measure_peak(t, p1.profile(t)), measure_peak(t, p2.profile(t))
        dev.append(actual_resolution(m1, m2)["rs_half_height"] - rs[i])
    dev = np.abs(np.asarray(dev))
    return {"n_checked": int(n), "max_abs_deviation": float(dev.max()), "mean_abs_deviation": float(dev.mean())}


def load_results(out_dir: str) -> dict:
    """Load a previous Monte Carlo run written by :func:`run_monte_carlo`."""
    ok = pd.read_csv(os.path.join(out_dir, "mc_successful.csv"))
    rej = pd.read_csv(os.path.join(out_dir, "mc_rejected.csv"))
    for c in ok.columns.difference(rej.columns):
        rej[c] = np.nan
    df = pd.concat([ok, rej[ok.columns]], ignore_index=True)
    res = compact(df)
    out = {"results": res}
    with open(os.path.join(out_dir, "mc_config.json")) as fh:
        out["meta"] = json.load(fh)
    out["summary"] = pd.read_csv(os.path.join(out_dir, "mc_summary.csv"))
    rp = os.path.join(out_dir, "mc_traceability_report.txt")
    out["report"] = open(rp, encoding="utf-8").read() if os.path.exists(rp) else ""
    out["files"] = {k: os.path.join(out_dir, f) for k, f in [
        ("successful", "mc_successful.csv"), ("rejected", "mc_rejected.csv"), ("summary", "mc_summary.csv"),
        ("by_resolution", "mc_by_resolution.csv"), ("by_symmetry", "mc_by_symmetry.csv"),
        ("config", "mc_config.json"), ("report", "mc_traceability_report.txt")]}
    return out


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    n = len(results)
    ok = results[results["status_code"] != STATUS_NON_INTEGRABLE]
    rows = [("Simulations", n), ("Successfully integrated", len(ok)),
            ("Success rate (%)", 100.0 * len(ok) / n if n else np.nan)]
    for code, lab in STATUS_LABELS.items():
        c = int((results["status_code"] == code).sum())
        rows.append((f"{lab} (n)", c))
        rows.append((f"{lab} (% of all)", 100.0 * c / n if n else np.nan))
    for lab, sub in [("All integrated", ok), ("Valley", ok[ok.status_code == STATUS_VALLEY]),
                     ("Shoulder", ok[ok.status_code == STATUS_SHOULDER])]:
        b = sub["bias1"].astype(float)
        rows += [(f"{lab}: mean P1 bias (pp)", b.mean()), (f"{lab}: SD P1 bias (pp)", b.std()),
                 (f"{lab}: median P1 bias (pp)", b.median()),
                 (f"{lab}: mean |P1 bias| (pp)", b.abs().mean()),
                 (f"{lab}: 95th pct |P1 bias| (pp)", b.abs().quantile(0.95) if len(b) else np.nan),
                 (f"{lab}: max |P1 bias| (pp)", b.abs().max())]
    return pd.DataFrame(rows, columns=["Statistic", "Value"])


def grouped_summary(results: pd.DataFrame, col: str, edges) -> pd.DataFrame:
    df = results
    if edges is not None:
        key = pd.cut(df[col], bins=edges, include_lowest=True)
    else:
        key = df[col].round(2)
    g = df.groupby(key, observed=True)
    out = pd.DataFrame({
        "n": g.size(),
        "success_rate_pct": g["status_code"].apply(lambda s: 100.0 * (s != 0).mean()),
        "valley_pct": g["status_code"].apply(lambda s: 100.0 * (s == 1).mean()),
        "shoulder_pct": g["status_code"].apply(lambda s: 100.0 * (s == 2).mean()),
        "n_integrated": g["status_code"].apply(lambda s: int((s != 0).sum())),
        "mean_bias1_pp": g["bias1"].mean(),
        "sd_bias1_pp": g["bias1"].std(),
        "mean_abs_bias1_pp": g["abs_bias1"].mean(),
    }).reset_index().rename(columns={col: f"{col}_group"})
    out[f"{col}_group"] = out[f"{col}_group"].astype(str)
    return out


# ---------------------------------------------------------------------------
# Traceability reports
# ---------------------------------------------------------------------------
def software_versions() -> dict:
    import scipy
    vers = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "platform": platform.platform()}
    for mod in ("streamlit", "plotly"):
        try:
            vers[mod] = __import__(mod).__version__
        except Exception:
            pass
    return vers


MODEL_TEXT = """MODEL AND ASSUMPTIONS
- Peaks: bi-Gaussian (split Gaussian). Apex at the retention time; leading SD sL, trailing SD sR.
  y(t) = h exp(-(t-tR)^2 / (2 s^2)), s = sL for t < tR, s = sR for t >= tR.
- Width parameter: FWHM W = sqrt(2 ln 2) (sL + sR). Area A = h sqrt(pi/2) (sL + sR).
- Symmetry parameter: Ph. Eur. 2.2.46 symmetry factor As = W0.05/(2d) = (sL + sR)/(2 sL),
  i.e. sR/sL = 2 As - 1 (= asymmetry factor b/a). As = 1 symmetric, < 1 fronting, > 1 tailing.
- Peak 1: Gaussian (As = 1.0). Peak 2 area = 100 % - peak 1 area.
- Resolution: Rs = sqrt(2 ln 2) (t2 - t1)/(W1 + W2) = 1.1774 dt/(W1 + W2) (half-height definition;
  Ph. Eur. rounds the constant to 1.18). For bi-Gaussian peaks identical to the tangent (USP) value.
  Target-resolution mode: t2 = t1 + Rs (W1 + W2)/1.1774.
- Baseline: flat (offset), optional white Gaussian noise. Detector linear, no drift, no extra-column effects.
- This is a mathematical model, NOT experimentally validated chromatographic behaviour.

INTEGRATION (signal-only; theoretical profiles/areas are never used to place the dropline)
- Baseline: median of the first/last {brf:.0%} of the window ({bm}).
- Noise: robust SD (1.4826 x MAD) of the baseline regions; significance factor k = {k}.
- Smoothing/derivatives: Savitzky-Golay (order {po}); window = {sf} x FWHM estimated from the signal
  (>= {mw} points, odd).
- Priority 1 Valley: second local maximum with height >= max(k sd, {mph} H) and dip (prominence)
  >= max({vd} x smaller maximum, k sd). Dropline at the valley minimum.
- Priority 2 Shoulder: oriented slope (d1 on the leading flank, -d1 on the trailing flank) shows a second
  maximum (>= max(k sd_d1, {ssr} x flank slope max)) separated by a slope minimum whose depth
  >= {sd} x the smaller slope maximum and >= k sd_d1. Dropline at the slope minimum (d2 = 0).
- Priority 3 Non-integrable otherwise (no forced result).
- Integration limits: walk outward until the smoothed corrected signal < max(k sd, {lt:g} H).
- Areas: trapezoidal rule with exact linear interpolation at the dropline.
- Bias: theoretical % - integrated % (percentage points); positive = underestimated."""


def model_text(settings: IntegrationSettings) -> str:
    return MODEL_TEXT.format(brf=settings.baseline_region_fraction, bm=settings.baseline_model,
                             k=settings.noise_k, po=settings.sg_polyorder, sf=settings.smoothing_fraction,
                             mw=settings.min_window_points, mph=settings.min_peak_height_rel,
                             vd=settings.valley_min_depth_rel, ssr=settings.shoulder_min_slope_rel,
                             sd=settings.shoulder_min_depth_rel, lt=settings.limit_threshold_rel)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def monte_carlo_report(meta, summary, by_rs, by_sym, files) -> str:
    cfg = meta["config"]
    s = IntegrationSettings(**meta["integration_settings"])
    L = ["=" * 78, "MONTE CARLO SIMULATION - TRACEABILITY REPORT",
         "Interactive Chromatogram Simulator and Integration Explorer v" + meta["app_version"],
         "=" * 78, f"Created (UTC): {meta['created_utc']}", f"Runtime: {meta['runtime_s']:.1f} s", "",
         "SOFTWARE", *[f"  {k}: {v}" for k, v in meta["software"].items()], "",
         "RANDOM NUMBER GENERATION",
         f"  numpy.random.default_rng (PCG64), seed = {cfg['seed']}",
         "  All random inputs are drawn up-front in the order: peak-1 area (uniform),",
         "  resolution (uniform), peak-2 symmetry index (integers) - results do not depend on batch size.", "",
         "SIMULATION DESIGN",
         f"  Number of simulations: {cfg['n_simulations']:,}",
         f"  Batch size: {cfg['batch_size']:,} (signals are discarded after each batch)",
         f"  Peak 1 theoretical area: U({cfg['p1_area_min']}, {cfg['p1_area_max']}) %",
         "  Peak 2 theoretical area: 100 % - peak 1",
         f"  Resolution: U({cfg['rs_min']}, {cfg['rs_max']})",
         f"  Peak 1 symmetry: {cfg['symmetry1']}",
         f"  Peak 2 symmetry levels (equiprobable): {cfg['symmetry2_levels']}",
         f"  Total area: {cfg['total_area']} mAU*min; t1 = {cfg['t1']} min; FWHM1 = {cfg['fwhm1']} min; "
         f"FWHM2 = {cfg['fwhm2']} min",
         f"  Sampling: {cfg['points_per_fwhm']} points per FWHM (dt = {meta['dt_min']:.6g} min); "
         f"{meta['n_points_per_chromatogram']} points per chromatogram",
         f"  Time window: {meta['time_window_min'][0]:.4f} - {meta['time_window_min'][1]:.4f} min",
         f"  Baseline offset: {cfg['baseline_offset']}; noise SD: {cfg['noise_sd']}", "",
         model_text(s), "",
         "NUMERICAL CONSISTENCY CHECKS",
         f"  Max |I1 - (T1 - lost1 + gained1 - outside1 + residual1)|: {meta['max_gain_loss_identity_error']:.3e} mAU*min",
         ]
    rc = meta.get("resolution_check") or {}
    if rc:
        L.append(f"  Actual Rs re-measured from profiles on {rc['n_checked']} random simulations: "
                 f"max |actual - nominal| = {rc['max_abs_deviation']:.2e}, mean = {rc['mean_abs_deviation']:.2e}")
    L += ["", "SUMMARY"]
    for _, r in summary.iterrows():
        v = r["Value"]
        vs = f"{v:,.0f}" if float(v).is_integer() else f"{v:,.4f}"
        L.append(f"  {r['Statistic']:<45} {vs}")
    L += ["", "BY RESOLUTION (bias statistics among successfully integrated simulations only)",
          by_rs.to_string(index=False, float_format=lambda x: f"{x:.4f}"), "",
          "BY PEAK 2 SYMMETRY", by_sym.to_string(index=False, float_format=lambda x: f"{x:.4f}"), "",
          "OUTPUT FILES (SHA-256)"]
    for k, f in files.items():
        if os.path.exists(f):
            L.append(f"  {os.path.basename(f)}  {_sha256(f)}")
    L += ["", "Reason codes for non-integrable simulations:"]
    L += [f"  {k}: {v}" for k, v in REASON_TEXT.items() if k]
    L += ["", "Note: integration success rates refer to all simulations; bias statistics refer to the",
          "successfully integrated subset only. This is a model-based study, not experimental validation."]
    return "\n".join(L) + "\n"


def single_report(r: SimulationResult) -> str:
    tab = r.table()
    L = ["=" * 78, "SINGLE CHROMATOGRAM - TRACEABILITY REPORT",
         "Interactive Chromatogram Simulator and Integration Explorer v" + APP_VERSION, "=" * 78,
         f"Created (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
         f"Scenario: {r.label or 'custom parameters'}", "", "SOFTWARE",
         *[f"  {k}: {v}" for k, v in software_versions().items()], ""]
    for sec in tab["Section"].unique():
        L.append(sec.upper())
        for _, row in tab[tab["Section"] == sec].iterrows():
            v = row["Value"]
            vs = f"{v:.6g}" if isinstance(v, (float, np.floating)) else str(v)
            L.append(f"  {row['Quantity']:<58} {vs} {row['Unit']}")
        L.append("")
    L += ["INTEGRATION DECISION", "  " + r.integ.explanation, "",
          "CONSISTENCY CHECKS",
          f"  Generated window area / analytical area, peak 1: "
          f"{r.balance.window_area1 / r.balance.theo_area1 if r.balance.theo_area1 else float('nan'):.8f}",
          f"  Generated window area / analytical area, peak 2: "
          f"{r.balance.window_area2 / r.balance.theo_area2 if r.balance.theo_area2 else float('nan'):.8f}",
          f"  Area lost by P1 = area gained by P2: {r.balance.lost1:.6g} = {r.balance.gained2:.6g}",
          f"  Area gained by P1 = area lost by P2: {r.balance.gained1:.6g} = {r.balance.lost2:.6g}",
          f"  Bias P1 + bias P2 = {r.balance.bias1 + r.balance.bias2:.3e} (should be 0)",
          f"  Zero-bias partition time (theoretical reference, not used): {r.zero_bias_time:.5f} min", "",
          "INTEGRATION SETTINGS", *[f"  {k}: {v}" for k, v in r.settings.to_dict().items()], "",
          model_text(r.settings), ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Batched Monte Carlo of two-peak chromatogram integration.")
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=DEFAULT_MC_SEED)
    ap.add_argument("--batch", type=int, default=5000)
    ap.add_argument("--fwhm1", type=float, default=0.10)
    ap.add_argument("--fwhm2", type=float, default=0.10)
    ap.add_argument("--points-per-fwhm", type=float, default=40.0)
    ap.add_argument("--out", default="mc_results/default_run")
    a = ap.parse_args(argv)
    cfg = MonteCarloConfig(n_simulations=a.n, seed=a.seed, batch_size=a.batch, fwhm1=a.fwhm1,
                           fwhm2=a.fwhm2, points_per_fwhm=a.points_per_fwhm)

    def prog(done, total, el):
        if done == total or (done // cfg.batch_size) % 20 == 0:
            print(f"  {done:>9,}/{total:,}  {el:6.1f} s", flush=True)

    out = run_monte_carlo(cfg, a.out, progress=prog)
    print(out["summary"].to_string(index=False))
    print("Files:", *out["files"].values(), sep="\n  ")


if __name__ == "__main__":
    main()

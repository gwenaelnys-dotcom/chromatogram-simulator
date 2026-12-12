"""
analysis_engine.py
==================

Area accounting, gain/loss decomposition and bias.

Definitions (peak 1 elutes first; ``td`` = dropline, ``ts``/``te`` =
integration start/end chosen by the integrator; ``p1``, ``p2`` = noise-free
theoretical profiles; ``z`` = baseline-corrected recorded signal)::

    T1, T2          analytical (theoretical) areas of the two peaks
    I1 = int_ts^td z dt          integrated area of peak 1
    I2 = int_td^te z dt          integrated area of peak 2

    retained_1 = int_ts^td p1    peak-1 signal correctly kept by peak 1
    lost_1     = int_td^te p1    peak-1 signal assigned to peak 2  (P1 -> P2)
    gained_1   = int_ts^td p2    peak-2 signal assigned to peak 1  (P2 -> P1)
    retained_2 = int_td^te p2
    lost_2     = gained_1 ;  gained_2 = lost_1     (single dropline identity)
    outside_k  = T_k - int_ts^te p_k               (tails outside the limits
                                                    + discretisation error)
    residual_k = I_k - (retained_k + gained_k)     (baseline-estimation and
                                                    noise contribution)

so that exactly ``I1 = T1 - lost_1 + gained_1 - outside_1 + residual_1``.

Percentage areas are normalised to the integrated total ``I1 + I2``;
theoretical percentages are the input percentages ``100 T_k/(T1+T2)``::

    bias_1 = theoretical % P1 - integrated % P1   (> 0: P1 underestimated)
    bias_2 = theoretical % P2 - integrated % P2   (= -bias_1)

The *transfer* contribution to the bias (in percentage points) is the net
area transferred from P1 to P2 expressed as % of the total theoretical area,
``100 (lost_1 - gained_1)/(T1 + T2)``; the remainder of the bias is due to
truncation, baseline/noise and re-normalisation.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from chromatogram_engine import (Chromatogram, measure_peak, actual_resolution,
                                 ChromatogramParameters)
from integration_engine import (IntegrationResult, cumulative_trapezoid, integral_at,
                                STATUS_NON_INTEGRABLE, STATUS_LABELS)


def batch_area_balance(t, P1, P2, Z, res, T1, T2) -> dict:
    """Vectorised area decomposition for a batch.

    P1, P2: (B, N) theoretical profiles (no baseline); Z: (B, N) corrected
    signal actually integrated; res: output of ``integrate_batch``;
    T1, T2: (B,) analytical areas.
    """
    dt = float(t[1] - t[0])
    integ = res["status"] != STATUS_NON_INTEGRABLE
    ts = res["start_idx"]
    te = res["end_idx"]
    td = np.where(integ, res["drop_idx"], ts)
    C1 = cumulative_trapezoid(P1, dt)
    C2 = cumulative_trapezoid(P2, dt)
    a1s, a1d, a1e = (integral_at(C1, P1, dt, x) for x in (ts, td, te))
    a2s, a2d, a2e = (integral_at(C2, P2, dt, x) for x in (ts, td, te))
    nan = np.where(integ, 1.0, np.nan)
    retained1 = (a1d - a1s) * nan
    lost1 = (a1e - a1d) * nan
    gained1 = (a2d - a2s) * nan
    retained2 = (a2e - a2d) * nan
    outside1 = (T1 - (a1e - a1s)) * nan
    outside2 = (T2 - (a2e - a2s)) * nan
    I1 = res["area1"]
    I2 = res["area2"]
    resid1 = I1 - (retained1 + gained1)
    resid2 = I2 - (retained2 + lost1)
    Tt = T1 + T2
    It = I1 + I2
    with np.errstate(divide="ignore", invalid="ignore"):
        th1 = 100.0 * T1 / Tt
        int1 = 100.0 * I1 / It
        int2 = 100.0 * I2 / It
        bias1 = th1 - int1
        bias2 = (100.0 - th1) - int2
        transfer_pp = 100.0 * (lost1 - gained1) / Tt
    return dict(theo_area1=T1, theo_area2=T2, int_area1=I1, int_area2=I2,
                retained1=retained1, lost1=lost1, gained1=gained1, retained2=retained2,
                outside1=outside1, outside2=outside2, residual1=resid1, residual2=resid2,
                theo_pct1=th1, theo_pct2=100.0 - th1, int_pct1=int1, int_pct2=int2,
                bias1=bias1, bias2=bias2, transfer_bias_pp=transfer_pp,
                other_bias_pp=bias1 - transfer_pp)


@dataclass
class AreaBalance:
    theo_area1: float
    theo_area2: float
    window_area1: float          # numerical integral of p1 over the full window
    window_area2: float
    int_area1: float
    int_area2: float
    retained1: float
    lost1: float
    gained1: float
    retained2: float
    outside1: float
    outside2: float
    residual1: float
    residual2: float
    theo_pct1: float
    theo_pct2: float
    int_pct1: float
    int_pct2: float
    bias1: float
    bias2: float
    transfer_bias_pp: float
    other_bias_pp: float

    # --- convenience ------------------------------------------------------
    @property
    def lost2(self):
        return self.gained1

    @property
    def gained2(self):
        return self.lost1

    @property
    def net_transfer_1_to_2(self):
        return self.lost1 - self.gained1

    @property
    def theo_total(self):
        return self.theo_area1 + self.theo_area2

    @property
    def int_total(self):
        return self.int_area1 + self.int_area2

    def pct_of_total(self, x):
        return 100.0 * x / self.theo_total

    def to_dict(self):
        d = asdict(self)
        d.update(lost2=self.lost2, gained2=self.gained2,
                 net_transfer_1_to_2=self.net_transfer_1_to_2)
        return d


def compute_area_balance(chrom: Chromatogram, integ: IntegrationResult) -> AreaBalance:
    t = chrom.t
    P1 = chrom.p1[None, :]
    P2 = chrom.p2[None, :]
    Z = integ.raw["corrected"][None, :]
    res = {k: np.atleast_1d(v) for k, v in integ.raw.items() if np.ndim(v) <= 1}
    T1 = np.array([chrom.peak1.area])
    T2 = np.array([chrom.peak2.area])
    b = batch_area_balance(t, P1, P2, Z, res, T1, T2)
    b = {k: float(np.asarray(v)[0]) for k, v in b.items()}
    return AreaBalance(window_area1=float(np.trapezoid(chrom.p1, t)),
                       window_area2=float(np.trapezoid(chrom.p2, t)), **b)


def zero_bias_partition_time(t, p1, p2):
    """Dropline position at which the area lost by P1 equals the area it
    gains from P2 (theoretical reference only; never used by the integrator).
    Returns NaN if not bracketed inside the window."""
    dt = float(t[1] - t[0])
    c1 = cumulative_trapezoid(p1[None, :], dt)[0]
    c2 = cumulative_trapezoid(p2[None, :], dt)[0]
    f = (c1[-1] - c1) - c2          # lost1(td) - gained1(td): decreasing
    if not (f[0] > 0 > f[-1]):
        return np.nan
    i = int(np.argmax(f <= 0))
    f0, f1v = f[i - 1], f[i]
    return float(t[i - 1] + f0 / (f0 - f1v) * dt)


def overlap_metrics(t, p1, p2) -> dict:
    """Theoretical overlap of the two profiles."""
    common = np.minimum(p1, p2)
    a_common = float(np.trapezoid(common, t))
    a1 = float(np.trapezoid(p1, t))
    a2 = float(np.trapezoid(p2, t))
    return {
        "overlap_area": a_common,
        "overlap_pct_of_p1": 100.0 * a_common / a1 if a1 > 0 else np.nan,
        "overlap_pct_of_total": 100.0 * a_common / (a1 + a2) if (a1 + a2) > 0 else np.nan,
    }


def profile_measurements(chrom: Chromatogram) -> dict:
    m1 = measure_peak(chrom.t, chrom.p1)
    m2 = measure_peak(chrom.t, chrom.p2)
    if np.isfinite(m1["fwhm"]) and np.isfinite(m2["fwhm"]):
        rs = actual_resolution(m1, m2)
    else:
        rs = {"rs_half_height": np.nan, "rs_tangent": np.nan}
    return {"peak1": m1, "peak2": m2, **rs}


def results_table(params: ChromatogramParameters, integ: IntegrationResult,
                  bal: AreaBalance, meas: dict) -> pd.DataFrame:
    """Parameter + result table (used for display and CSV export)."""
    p1, p2 = params.peaks()
    rows = [
        ("Input", "Peak 1 theoretical area", params.p1_area_pct, "%"),
        ("Input", "Peak 2 theoretical area", params.p2_area_pct, "%"),
        ("Input", "Total theoretical area", params.total_area, "mAU·min"),
        ("Input", "Peak 1 retention time", p1.retention_time, "min"),
        ("Input", "Peak 2 retention time", p2.retention_time, "min"),
        ("Input", "Peak 1 FWHM", params.fwhm1, "min"),
        ("Input", "Peak 2 FWHM", params.fwhm2, "min"),
        ("Input", "Peak 1 symmetry (As)", params.symmetry1, "-"),
        ("Input", "Peak 2 symmetry (As)", params.symmetry2, "-"),
        ("Input", "Retention mode", params.rt_mode, ""),
        ("Input", "Target resolution", params.target_resolution if params.rt_mode == "target_resolution" else np.nan, "-"),
        ("Input", "Nominal resolution (from parameters)", params.nominal_resolution(), "-"),
        ("Input", "Sampling interval", params.dt, "min"),
        ("Input", "Window start", params.window()[0], "min"),
        ("Input", "Window end", params.window()[1], "min"),
        ("Input", "Baseline offset", params.baseline_offset, "mAU"),
        ("Input", "Noise SD", params.noise_sd, "mAU"),
        ("Input", "Noise seed", params.noise_seed, ""),
        ("Profile", "Actual resolution (half height, from profiles)", meas["rs_half_height"], "-"),
        ("Profile", "Actual resolution (tangent/USP, from profiles)", meas["rs_tangent"], "-"),
        ("Profile", "Peak 1 measured FWHM", meas["peak1"]["fwhm"], "min"),
        ("Profile", "Peak 2 measured FWHM", meas["peak2"]["fwhm"], "min"),
        ("Profile", "Peak 2 measured symmetry (5 % height)", meas["peak2"]["symmetry"], "-"),
        ("Profile", "Peak 2 asymmetry b/a (10 % height)", meas["peak2"]["asym_b_a_10"], "-"),
        ("Integration", "Integration type", integ.status_label, ""),
        ("Integration", "Dropline time", integ.drop_time, "min"),
        ("Integration", "Integration start", integ.start_time, "min"),
        ("Integration", "Integration end", integ.end_time, "min"),
        ("Integration", "Estimated baseline level", integ.baseline_level, "mAU"),
        ("Integration", "Estimated noise SD", integ.noise_sd, "mAU"),
        ("Integration", "Savitzky-Golay window", integ.smoothing_window, "points"),
        ("Integration", "Valley depth (rel. smaller maximum)", integ.valley_depth_rel, "fraction"),
        ("Integration", "Shoulder slope-dip depth", integ.shoulder_depth_rel, "fraction"),
        ("Areas", "Peak 1 theoretical area", bal.theo_area1, "mAU·min"),
        ("Areas", "Peak 2 theoretical area", bal.theo_area2, "mAU·min"),
        ("Areas", "Peak 1 integrated area", bal.int_area1, "mAU·min"),
        ("Areas", "Peak 2 integrated area", bal.int_area2, "mAU·min"),
        ("Areas", "Total integrated area", bal.int_total, "mAU·min"),
        ("Areas", "Peak 1 area lost to peak 2 (P1→P2)", bal.lost1, "mAU·min"),
        ("Areas", "Peak 1 area gained from peak 2 (P2→P1)", bal.gained1, "mAU·min"),
        ("Areas", "Net transfer P1→P2", bal.net_transfer_1_to_2, "mAU·min"),
        ("Areas", "Peak 1 area outside integration limits", bal.outside1, "mAU·min"),
        ("Areas", "Peak 2 area outside integration limits", bal.outside2, "mAU·min"),
        ("Areas", "Peak 1 baseline/noise residual", bal.residual1, "mAU·min"),
        ("Areas", "Peak 2 baseline/noise residual", bal.residual2, "mAU·min"),
        ("Percent", "Peak 1 theoretical % area", bal.theo_pct1, "%"),
        ("Percent", "Peak 1 integrated % area", bal.int_pct1, "%"),
        ("Percent", "Peak 2 theoretical % area", bal.theo_pct2, "%"),
        ("Percent", "Peak 2 integrated % area", bal.int_pct2, "%"),
        ("Percent", "Peak 1 bias (theoretical − integrated)", bal.bias1, "percentage points"),
        ("Percent", "Peak 2 bias (theoretical − integrated)", bal.bias2, "percentage points"),
        ("Percent", "Bias explained by net transfer", bal.transfer_bias_pp, "percentage points"),
        ("Percent", "Other bias (truncation, baseline, noise, normalisation)", bal.other_bias_pp, "percentage points"),
    ]
    return pd.DataFrame(rows, columns=["Section", "Quantity", "Value", "Unit"])


def transfer_matrix(bal: AreaBalance, as_percent: bool = True) -> pd.DataFrame:
    """Rows: true origin of the signal; columns: peak it was assigned to."""
    f = (lambda x: 100.0 * x / bal.theo_total) if as_percent else (lambda x: x)
    data = {
        "Assigned to Peak 1": [f(bal.retained1), f(bal.gained1)],
        "Assigned to Peak 2": [f(bal.lost1), f(bal.retained2)],
        "Outside limits": [f(bal.outside1), f(bal.outside2)],
        "Theoretical total": [f(bal.theo_area1), f(bal.theo_area2)],
    }
    return pd.DataFrame(data, index=["Signal from Peak 1", "Signal from Peak 2"])


def bias_interpretation(bias1: float) -> str:
    if not np.isfinite(bias1):
        return "not available"
    if abs(bias1) < 0.005:
        return "no significant bias"
    return "Peak 1 underestimated" if bias1 > 0 else "Peak 1 overestimated"

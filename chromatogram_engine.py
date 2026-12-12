"""
chromatogram_engine.py
======================

Mathematical generation of two-component chromatograms.

Peak model
----------
Every peak is a **bi-Gaussian** (split-Gaussian) function: two Gaussian half
profiles that share the same apex (retention time ``tR``) and height ``h`` but
have different standard deviations on the leading (``sL``) and trailing
(``sR``) side::

    y(t) = h * exp(-(t - tR)^2 / (2 sL^2))   for t <  tR
    y(t) = h * exp(-(t - tR)^2 / (2 sR^2))   for t >= tR

Closed-form properties (exact, used throughout the application):

* apex (maximum) at ``t = tR`` for every symmetry value;
* area                       ``A = h * sqrt(pi/2) * (sL + sR)``;
* width at fraction ``f`` of height ``W_f = sqrt(2 ln(1/f)) * (sL + sR)``;
* full width at half height  ``W_0.5 = sqrt(2 ln 2) * (sL + sR)``;
* front half-width at ``f``  ``d_f = sqrt(2 ln(1/f)) * sL``.

Width parameter
---------------
The user-controlled *peak width* is the full width at half height ``W_0.5``
(FWHM, minutes).  For a fixed FWHM the sum ``sL + sR`` is fixed, so the area
and height of a peak do **not** depend on its symmetry; only the distribution
of the width between the leading and trailing side changes.

Symmetry parameter
------------------
The symmetry parameter is the pharmacopoeial **symmetry factor** (Ph. Eur.
2.2.46, identical to the USP tailing factor)::

    As = W_0.05 / (2 d)

with ``W_0.05`` the peak width at 5 % of the height and ``d`` the distance
between the perpendicular from the apex and the leading edge at 5 % height.
For the bi-Gaussian model this ratio is independent of the height fraction::

    As = (sL + sR) / (2 sL)   <=>   sR / sL = 2 As - 1

* ``As = 1.0``  -> ``sR = sL``  : symmetric Gaussian peak;
* ``As < 1.0``  -> ``sR < sL``  : fronting (broader leading edge);
* ``As > 1.0``  -> ``sR > sL``  : tailing (broader trailing edge).

The model requires ``As > 0.5`` (``sR > 0``).  The equivalent *asymmetry
factor* at 10 % height (``b/a``) equals ``sR/sL = 2 As - 1``.

Resolution
----------
Resolution is the half-height definition (Ph. Eur. 2.2.46)::

    Rs = sqrt(2 ln 2) * (t2 - t1) / (W0.5_1 + W0.5_2)  ~=  1.1774 (t2 - t1) / (W1 + W2)

(the Pharmacopoeia rounds the constant to 1.18).  For bi-Gaussian peaks this
is identical to the tangent (USP) resolution ``2 (t2 - t1)/(Wb1 + Wb2)`` with
``Wb = 2 (sL + sR)``.  Both are re-measured numerically from the generated
profiles (:func:`measure_peak`, :func:`actual_resolution`).

All quantities are in arbitrary but consistent units: time in minutes,
signal in mAU, area in mAU*min.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
from typing import Optional

import numpy as np

SQRT_2LN2 = float(np.sqrt(2.0 * np.log(2.0)))      # 1.177410...
SQRT_PI_2 = float(np.sqrt(np.pi / 2.0))             # 1.253314...
RS_CONSTANT = SQRT_2LN2                             # Ph. Eur. uses 1.18
MIN_SYMMETRY = 0.55
MAX_SYMMETRY = 3.0


# ---------------------------------------------------------------------------
# Peak model
# ---------------------------------------------------------------------------
def symmetry_to_sigma_ratio(symmetry):
    """Return sR/sL (= asymmetry factor b/a) for a Ph. Eur. symmetry factor."""
    return 2.0 * np.asarray(symmetry, dtype=float) - 1.0


def sigma_ratio_to_symmetry(ratio):
    """Inverse of :func:`symmetry_to_sigma_ratio`."""
    return (1.0 + np.asarray(ratio, dtype=float)) / 2.0


def bigaussian_sigmas(fwhm, symmetry):
    """Leading and trailing standard deviations for a given FWHM and As.

    Works element-wise on arrays.
    """
    fwhm = np.asarray(fwhm, dtype=float)
    ratio = symmetry_to_sigma_ratio(symmetry)
    s_sum = fwhm / SQRT_2LN2
    s_left = s_sum / (1.0 + ratio)
    s_right = s_sum - s_left
    return s_left, s_right


def bigaussian_height(area, fwhm, symmetry=1.0):
    """Apex height giving the requested analytical area."""
    s_left, s_right = bigaussian_sigmas(fwhm, symmetry)
    return np.asarray(area, dtype=float) / (SQRT_PI_2 * (s_left + s_right))


def bigaussian(t, retention_time, height, s_left, s_right):
    """Evaluate the bi-Gaussian profile.

    All parameters broadcast, so ``t`` of shape (N,) and parameters of shape
    (B, 1) give a (B, N) batch of profiles.
    """
    t = np.asarray(t, dtype=float)
    dt = t - retention_time
    sigma = np.where(dt < 0.0, s_left, s_right)
    return height * np.exp(-0.5 * (dt / sigma) ** 2)


@dataclass(frozen=True)
class PeakSpec:
    """Complete definition of one theoretical peak."""

    name: str
    retention_time: float          # apex time, min
    fwhm: float                    # full width at half height, min
    area: float                    # analytical area, mAU*min
    symmetry: float = 1.0          # Ph. Eur. symmetry factor As

    @property
    def sigmas(self):
        s_l, s_r = bigaussian_sigmas(self.fwhm, self.symmetry)
        return float(s_l), float(s_r)

    @property
    def height(self) -> float:
        return float(bigaussian_height(self.area, self.fwhm, self.symmetry))

    def profile(self, t) -> np.ndarray:
        s_l, s_r = self.sigmas
        return bigaussian(t, self.retention_time, self.height, s_l, s_r)

    def support(self, n_sigma: float = 8.0):
        """Time interval containing the peak down to exp(-n_sigma^2/2)."""
        s_l, s_r = self.sigmas
        return self.retention_time - n_sigma * s_l, self.retention_time + n_sigma * s_r


# ---------------------------------------------------------------------------
# Resolution helpers
# ---------------------------------------------------------------------------
def resolution_from_times(t1, fwhm1, t2, fwhm2):
    """Half-height resolution from retention times and FWHM values."""
    return RS_CONSTANT * (np.asarray(t2) - np.asarray(t1)) / (np.asarray(fwhm1) + np.asarray(fwhm2))


def separation_for_resolution(resolution, fwhm1, fwhm2):
    """Apex separation (t2 - t1) giving the requested half-height resolution."""
    return np.asarray(resolution) * (np.asarray(fwhm1) + np.asarray(fwhm2)) / RS_CONSTANT


# ---------------------------------------------------------------------------
# Simulation parameters
# ---------------------------------------------------------------------------
RT_MODE_TARGET = "target_resolution"
RT_MODE_FIXED = "fixed_retention"


@dataclass
class ChromatogramParameters:
    """All user-adjustable inputs of a single simulated chromatogram."""

    p1_area_pct: float = 10.0          # theoretical % area of peak 1
    total_area: float = 100.0          # A1 + A2, mAU*min
    t1: float = 5.0                    # retention time of peak 1, min
    fwhm1: float = 0.10                # FWHM of peak 1, min
    fwhm2: float = 0.10                # FWHM of peak 2, min
    symmetry2: float = 1.0             # Ph. Eur. symmetry factor of peak 2
    symmetry1: float = 1.0             # fixed (Gaussian) - kept for completeness
    rt_mode: str = RT_MODE_TARGET      # how t2 is obtained
    target_resolution: float = 1.5     # used in RT_MODE_TARGET
    t2: float = 5.25                   # used in RT_MODE_FIXED
    dt: float = 0.002                  # sampling interval, min
    auto_range: bool = True            # automatic time window
    range_margin_fwhm: float = 10.0    # auto window margin, in FWHM units
    t_start: float = 3.0               # manual window start, min
    t_end: float = 7.0                 # manual window end, min
    baseline_offset: float = 0.0       # mAU
    noise_sd: float = 0.0              # mAU, Gaussian white noise
    noise_seed: int = 12345

    # ----- derived quantities -------------------------------------------
    @property
    def p2_area_pct(self) -> float:
        return 100.0 - self.p1_area_pct

    def effective_t2(self) -> float:
        if self.rt_mode == RT_MODE_TARGET:
            return float(self.t1 + separation_for_resolution(self.target_resolution, self.fwhm1, self.fwhm2))
        return float(self.t2)

    def nominal_resolution(self) -> float:
        """Resolution implied by the parameters (exact for the model)."""
        return float(resolution_from_times(self.t1, self.fwhm1, self.effective_t2(), self.fwhm2))

    def peaks(self):
        a1 = self.total_area * self.p1_area_pct / 100.0
        a2 = self.total_area - a1
        p1 = PeakSpec("Peak 1", self.t1, self.fwhm1, a1, self.symmetry1)
        p2 = PeakSpec("Peak 2", self.effective_t2(), self.fwhm2, a2, self.symmetry2)
        return p1, p2

    def window(self):
        if not self.auto_range:
            return float(self.t_start), float(self.t_end)
        t2 = self.effective_t2()
        lo = min(self.t1, t2) - self.range_margin_fwhm * max(self.fwhm1, self.fwhm2)
        hi = max(self.t1, t2) + self.range_margin_fwhm * max(self.fwhm1, self.fwhm2)
        return float(lo), float(hi)

    def validate(self):
        """Return a list of human-readable problems (empty if OK)."""
        problems = []
        if not 0.0 <= self.p1_area_pct <= 100.0:
            problems.append("Peak 1 area must lie between 0 and 100 %.")
        if self.fwhm1 <= 0 or self.fwhm2 <= 0:
            problems.append("Peak widths must be positive.")
        if not MIN_SYMMETRY <= self.symmetry2 <= MAX_SYMMETRY:
            problems.append(f"Peak 2 symmetry must lie in [{MIN_SYMMETRY}, {MAX_SYMMETRY}].")
        if self.effective_t2() <= self.t1:
            problems.append("Peak 2 must elute after peak 1 (t2 > t1).")
        lo, hi = self.window()
        if hi <= lo:
            problems.append("Time window end must be after its start.")
        elif (hi - lo) / self.dt > 400_000:
            problems.append("Too many data points: increase the sampling interval or shorten the window.")
        if self.dt <= 0:
            problems.append("Sampling interval must be positive.")
        if self.noise_sd < 0:
            problems.append("Noise standard deviation cannot be negative.")
        return problems

    def to_dict(self):
        return asdict(self)

    def copy(self, **changes):
        return replace(self, **changes)


# ---------------------------------------------------------------------------
# Chromatogram container and generation
# ---------------------------------------------------------------------------
def time_axis(t_start: float, t_end: float, dt: float) -> np.ndarray:
    n = int(np.floor((t_end - t_start) / dt + 1e-9)) + 1
    return t_start + dt * np.arange(n)


@dataclass
class Chromatogram:
    t: np.ndarray                 # time axis, min
    p1: np.ndarray                # theoretical peak 1 profile (no baseline)
    p2: np.ndarray                # theoretical peak 2 profile (no baseline)
    baseline_true: np.ndarray     # true baseline
    noise: np.ndarray             # added noise
    peak1: PeakSpec
    peak2: PeakSpec
    params: ChromatogramParameters = field(repr=False, default=None)

    @property
    def combined_true(self) -> np.ndarray:
        """Noise-free combined signal (p1 + p2 + baseline)."""
        return self.p1 + self.p2 + self.baseline_true

    @property
    def signal(self) -> np.ndarray:
        """Recorded detector signal, i.e. what the integrator sees."""
        return self.combined_true + self.noise

    @property
    def dt(self) -> float:
        return float(self.t[1] - self.t[0])


def generate_chromatogram(params: ChromatogramParameters) -> Chromatogram:
    peak1, peak2 = params.peaks()
    lo, hi = params.window()
    t = time_axis(lo, hi, params.dt)
    p1 = peak1.profile(t)
    p2 = peak2.profile(t)
    baseline = np.full_like(t, float(params.baseline_offset))
    if params.noise_sd > 0:
        rng = np.random.default_rng(int(params.noise_seed))
        noise = rng.normal(0.0, float(params.noise_sd), size=t.size)
    else:
        noise = np.zeros_like(t)
    return Chromatogram(t=t, p1=p1, p2=p2, baseline_true=baseline, noise=noise,
                        peak1=peak1, peak2=peak2, params=params)


def generate_batch(t, t1, fwhm1, area1, sym1, t2, fwhm2, area2, sym2):
    """Vectorised generation of B two-peak chromatograms on one time axis.

    Every argument except ``t`` is an array of shape (B,) (or a scalar).
    Returns (P1, P2) of shape (B, N).
    """
    def col(x):
        return np.atleast_1d(np.asarray(x, dtype=float))[:, None]

    sl1, sr1 = bigaussian_sigmas(col(fwhm1), col(sym1))
    sl2, sr2 = bigaussian_sigmas(col(fwhm2), col(sym2))
    h1 = col(area1) / (SQRT_PI_2 * (sl1 + sr1))
    h2 = col(area2) / (SQRT_PI_2 * (sl2 + sr2))
    P1 = bigaussian(t[None, :], col(t1), h1, sl1, sr1)
    P2 = bigaussian(t[None, :], col(t2), h2, sl2, sr2)
    return P1, P2


# ---------------------------------------------------------------------------
# Numerical measurement of a single profile (used for "actual" values)
# ---------------------------------------------------------------------------
def _crossing(t, y, level, i_from, step):
    """Time where y crosses ``level`` walking from i_from (cubic local
    interpolation through the 4 samples around the crossing)."""
    i = i_from
    n = len(y)
    while 0 <= i + step < n and y[i + step] >= level:
        i += step
    j = i + step
    if j < 0 or j >= n:
        return np.nan
    a, b = min(i, j), max(i, j)
    y0, y1 = y[a], y[b]
    t_lin = float(t[a] + (level - y0) / (y1 - y0) * (t[b] - t[a])) if y0 != y1 else float(t[a])
    lo, hi = max(0, a - 1), min(n, b + 2)
    if hi - lo < 4:
        return t_lin
    tt = t[lo:hi] - t[a]
    coef = np.polyfit(tt, y[lo:hi] - level, 3)
    roots = np.roots(coef)
    span = t[b] - t[a]
    ok = [r.real for r in roots if abs(r.imag) < 1e-12 * max(1.0, abs(r.real)) and -1e-12 <= r.real <= span + 1e-12]
    if not ok:
        return t_lin
    return float(t[a] + min(ok, key=lambda r: abs(r - (t_lin - t[a]))))


def _log_parabola_vertex(tt, yy):
    """Vertex of a parabola fitted to log(y) (Caruana's Gaussian apex method)."""
    a, b, c = np.polyfit(tt, np.log(yy), 2)
    if a >= 0:
        return np.nan, np.nan
    tv = -b / (2 * a)
    return float(tv), float(np.exp(c - b * b / (4 * a)))


def _refine_apex(t, y, i):
    """Sub-sample apex estimate.

    A log-parabola is fitted separately to the three samples on each side of
    the highest sample (i-3..i-1 and i+1..i+3).  These samples are guaranteed
    to lie on one flank each, so the estimate is not disturbed by the
    curvature discontinuity of an asymmetric apex; the two estimates are
    averaged.  Falls back to the highest sample near the window edges.
    """
    n = len(y)
    est = []
    for idx in (np.arange(i - 3, i), np.arange(i + 1, i + 4)):
        if idx.min() >= 0 and idx.max() < n and np.all(y[idx] > 0):
            tv, hv = _log_parabola_vertex(t[idx] - t[i], y[idx])
            if np.isfinite(tv) and abs(tv) <= 1.5 * (t[1] - t[0]):
                est.append((tv + t[i], hv))
    if not est:
        return float(t[i]), float(y[i])
    return float(np.mean([e[0] for e in est])), float(max(np.mean([e[1] for e in est]), y[i]))


def measure_peak(t, y) -> dict:
    """Measure apex, widths, symmetry and area of an isolated profile.

    Returns NaN entries when the profile is empty or truncated by the window.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    out = dict(apex_time=np.nan, height=np.nan, fwhm=np.nan, w005=np.nan,
               d005=np.nan, symmetry=np.nan, asym_b_a_10=np.nan,
               tangent_width=np.nan, area=float(np.trapezoid(y, t)) if y.size else np.nan)
    if y.size < 3 or not np.any(y > 0):
        return out
    i = int(np.argmax(y))
    apex_t, h = _refine_apex(t, y, i)
    out["apex_time"] = float(apex_t)
    out["height"] = h
    left05, right05 = _crossing(t, y, 0.5 * h, i, -1), _crossing(t, y, 0.5 * h, i, +1)
    left005, right005 = _crossing(t, y, 0.05 * h, i, -1), _crossing(t, y, 0.05 * h, i, +1)
    left01, right01 = _crossing(t, y, 0.10 * h, i, -1), _crossing(t, y, 0.10 * h, i, +1)
    out["fwhm"] = right05 - left05
    out["w005"] = right005 - left005
    out["d005"] = apex_t - left005
    out["symmetry"] = out["w005"] / (2.0 * out["d005"]) if out["d005"] > 0 else np.nan
    a10 = apex_t - left01
    b10 = right01 - apex_t
    out["asym_b_a_10"] = b10 / a10 if a10 > 0 else np.nan
    # tangent width: tangents through the inflection points (max |slope|)
    g = np.gradient(y, t)
    il = int(np.argmax(g[: i + 1])) if i > 0 else 0
    ir = i + int(np.argmin(g[i:]))
    def d4(k):  # 4th-order central difference (falls back to np.gradient)
        if 2 <= k < len(y) - 2:
            return (-y[k + 2] + 8 * y[k + 1] - 8 * y[k - 1] + y[k - 2]) / (12.0 * (t[1] - t[0]))
        return g[k]

    def intercept(k):
        """Base intercept of the tangent at the inflection near sample k.

        x(t) = t - y/y' is stationary at the inflection point, so the
        stationary value of a parabola through x(k-1), x(k), x(k+1) removes
        the grid offset of the inflection point."""
        ks = [kk for kk in (k - 1, k, k + 1) if 0 <= kk < len(y)]
        xs = []
        for kk in ks:
            gk = d4(kk)
            if gk == 0:
                return np.nan
            xs.append(t[kk] - y[kk] / gk)
        if len(xs) < 3:
            return xs[len(xs) // 2]
        a, b, c = xs
        den = a - 2 * b + c
        return b - (a - c) ** 2 / (8 * den) if den != 0 else b

    if d4(il) > 0 and d4(ir) < 0:
        out["tangent_width"] = float(intercept(ir) - intercept(il))
    return out


def actual_resolution(m1: dict, m2: dict) -> dict:
    """Resolution re-measured from the generated (individual) profiles."""
    dt_apex = m2["apex_time"] - m1["apex_time"]
    rs_half = RS_CONSTANT * dt_apex / (m1["fwhm"] + m2["fwhm"])
    rs_tan = 2.0 * dt_apex / (m1["tangent_width"] + m2["tangent_width"])
    return {"rs_half_height": float(rs_half), "rs_tangent": float(rs_tan)}

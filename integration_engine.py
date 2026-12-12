"""
integration_engine.py
=====================

Signal-only perpendicular-dropline integration of a two-component cluster.

The algorithm sees **only the recorded signal** (time axis + detector
signal).  It never uses the theoretical areas, retention times, widths or the
individual theoretical profiles.  The same vectorised code integrates one
chromatogram (interactive explorer) or a (B, N) batch (Monte Carlo), so both
always use identical rules.

Processing steps (all thresholds are fields of :class:`IntegrationSettings`)
--------------------------------------------------------------------------
1. **Baseline** - the median of the first and last ``baseline_region_fraction``
   of the window (signal-free regions).  ``flat``: the pooled median;
   ``linear``: a line through the two medians.  Corrected signal
   ``z = y - baseline``.
2. **Noise** - robust standard deviation (1.4826 * MAD) of the baseline
   regions, computed for the smoothed signal and for each derivative.
3. **Smoothing / derivatives** - Savitzky-Golay filter (``scipy.signal.
   savgol_filter``, cubic) gives the smoothed signal, the first derivative
   ``d1`` and the second derivative ``d2``.  The window (odd number of points)
   is ``smoothing_fraction`` x the FWHM *estimated from the signal itself*
   (2 x the narrower half-width at half height of the tallest maximum), with a
   minimum of ``min_window_points``.
4. **Main apex** ``m`` - global maximum of the smoothed signal, height ``H``.
5. **Priority 1 - Valley.**  Every other local maximum ``k`` of the smoothed
   signal with height >= max(``noise_k`` x sigma, ``min_peak_height_rel`` x H)
   is a candidate second component.  Its prominence (the scipy.signal
   definition for a two-maximum cluster) is ``z[k] - min(z between k and m)``.
   A **valley** exists if, for the most prominent candidate,
   ``prominence >= max(valley_min_depth_rel x z[k], noise_k x sigma)``.
   The dropline is placed at the valley minimum (parabolic sub-sample
   refinement).  If the minimum is a flat plateau (baseline-resolved peaks)
   the centre of the plateau (points within the noise tolerance of the
   minimum) is used - the allocated areas are identical anywhere on it.
6. **Priority 2 - Shoulder.**  With no valley, each flank of the main peak
   (between the cluster limits and the apex) is examined with the oriented
   slope ``s = d1`` (leading flank) or ``s = -d1`` (trailing flank).  On a
   clean flank ``s`` has a single maximum (the inflection point).  A hidden
   second component creates a second local maximum of ``s`` separated from
   the first by a local **slope minimum**, i.e. ``d2`` changes sign twice on
   the same flank.  For each candidate slope maximum ``k`` (height >=
   max(``noise_k`` x sigma_d1, ``shoulder_min_slope_rel`` x max flank slope))
   the slope dip depth relative to the smaller of the two slope maxima is::

        shoulder depth = (s[k] - min(s between k and j)) / s[k]

   where ``j`` is the flank's main slope maximum.  A **shoulder** is
   accepted if ``depth >= shoulder_min_depth_rel`` and the absolute dip is
   >= ``noise_k`` x sigma_d1.  The dropline is placed at the slope minimum
   (point of minimum |slope|; d2 = 0 crossing), refined parabolically.
   The dropline is never placed by any other rule (e.g. half-way between
   maxima).
7. **Priority 3 - Non-integrable** otherwise.  The reason is reported
   (single maximum without significant shoulder; shoulder too weak - with its
   measured depth; second-derivative evidence of a hidden component).
8. **Integration limits** - from the outermost component positions the
   integrator walks outward until the smoothed corrected signal drops below
   max(``noise_k`` x sigma, ``limit_threshold_rel`` x H).
9. **Areas** - trapezoidal integration of the corrected *raw* signal,
   with exact linear interpolation at the fractional dropline position:
   ``A1 = int_{start}^{drop} z dt``, ``A2 = int_{drop}^{end} z dt``.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Optional

import numpy as np
from scipy.signal import savgol_filter

STATUS_NON_INTEGRABLE = 0
STATUS_VALLEY = 1
STATUS_SHOULDER = 2
STATUS_LABELS = {STATUS_NON_INTEGRABLE: "Non-integrable",
                 STATUS_VALLEY: "Valley",
                 STATUS_SHOULDER: "Shoulder"}

# Reason codes for non-integrable chromatograms
REASON_NONE = 0
REASON_NO_SIGNAL = 1          # no peak above threshold
REASON_SINGLE_NO_SHOULDER = 2  # single maximum, no second slope maximum
REASON_SHOULDER_TOO_WEAK = 3   # slope dip exists but below threshold
REASON_VALLEY_TOO_SHALLOW = 4  # second maximum exists but dip below threshold and no shoulder
REASON_TEXT = {
    REASON_NONE: "",
    REASON_NO_SIGNAL: "No peak exceeds the detection threshold.",
    REASON_SINGLE_NO_SHOULDER: ("Only one maximum was found and the slope (first derivative) of both "
                                "flanks is unimodal: no valley and no slope minimum (shoulder) exists."),
    REASON_SHOULDER_TOO_WEAK: ("Only one maximum was found. A slope minimum exists on a flank, but its "
                               "depth is below the shoulder acceptance threshold."),
    REASON_VALLEY_TOO_SHALLOW: ("A second maximum exists but the dip between the maxima is below the "
                                "valley threshold, and no acceptable shoulder was found."),
}


@dataclass
class IntegrationSettings:
    """Documented, user-adjustable integration thresholds."""

    baseline_model: str = "flat"             # 'flat' or 'linear'
    baseline_region_fraction: float = 0.05   # each end of the window
    smoothing_fraction: float = 0.25         # SG window / estimated FWHM
    sg_polyorder: int = 3
    min_window_points: int = 5
    noise_k: float = 4.0                     # significance factor (x robust SD)
    min_peak_height_rel: float = 0.001       # min. 2nd-maximum height / main height
    valley_min_depth_rel: float = 0.001      # min. dip / height of smaller maximum
    shoulder_min_depth_rel: float = 0.05     # min. slope dip / smaller slope maximum
    shoulder_min_slope_rel: float = 0.005    # min. shoulder slope max / main flank slope max
    limit_threshold_rel: float = 1e-4        # integration start/end threshold / H

    def to_dict(self):
        return asdict(self)


def _robust_sd(x, axis=1):
    med = np.median(x, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(x - med), axis=axis)


def _parabolic_offset(Y, rows, i):
    """Sub-sample offset of an extremum at integer index i (vectorised)."""
    N = Y.shape[1]
    ic = np.clip(i, 1, N - 2)
    a, b, c = Y[rows, ic - 1], Y[rows, ic], Y[rows, ic + 1]
    den = a - 2 * b + c
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(den != 0, 0.5 * (a - c) / den, 0.0)
    off = np.clip(np.nan_to_num(off), -0.5, 0.5)
    off = np.where((i >= 1) & (i <= N - 2), off, 0.0)
    return ic + off - (ic - i)


def _min_between(X, ref, idx):
    """For every position k: min(X[min(k,ref) .. max(k,ref)]) (vectorised)."""
    big = np.inf
    ref_c = ref[:, None]
    a_left = np.where(idx[None, :] <= ref_c, X, big)
    lmin = np.minimum.accumulate(a_left[:, ::-1], axis=1)[:, ::-1]
    a_right = np.where(idx[None, :] >= ref_c, X, big)
    rmin = np.minimum.accumulate(a_right, axis=1)
    return np.where(idx[None, :] < ref_c, lmin, rmin)


def _local_maxima(X):
    lm = np.zeros(X.shape, dtype=bool)
    lm[:, 1:-1] = (X[:, 1:-1] > X[:, :-2]) & (X[:, 1:-1] >= X[:, 2:])
    return lm


def _masked_argmin(X, mask):
    return np.argmin(np.where(mask, X, np.inf), axis=1)


def _masked_argmax(X, mask):
    return np.argmax(np.where(mask, X, -np.inf), axis=1)


def cumulative_trapezoid(Y, dt):
    C = np.zeros_like(Y)
    C[:, 1:] = np.cumsum((Y[:, 1:] + Y[:, :-1]) * (0.5 * dt), axis=1)
    return C


def integral_at(C, Y, dt, x):
    """Integral from index 0 to fractional index x of the linearly
    interpolated signal (exact for the trapezoid rule; linear in Y)."""
    B, N = Y.shape
    rows = np.arange(B)
    x = np.clip(np.asarray(x, dtype=float), 0.0, N - 1.0)
    i = np.clip(np.floor(x).astype(int), 0, N - 2)
    f = x - i
    yi = Y[rows, i]
    yj = Y[rows, i + 1]
    return C[rows, i] + dt * (yi * f + (yj - yi) * 0.5 * f * f)


def segment_integral(Y, dt, a, b, C=None):
    """Integral of each row of Y between fractional indices a and b."""
    if C is None:
        C = cumulative_trapezoid(Y, dt)
    return integral_at(C, Y, dt, b) - integral_at(C, Y, dt, a)


def _smooth_group(Z, window, polyorder, dt):
    w = int(window)
    if w > Z.shape[1]:
        w = Z.shape[1] - (1 - Z.shape[1] % 2)
    p = min(polyorder, w - 1)
    zs = savgol_filter(Z, w, p, deriv=0, axis=1)
    d1 = savgol_filter(Z, w, p, deriv=1, delta=dt, axis=1)
    d2 = savgol_filter(Z, w, p, deriv=2, delta=dt, axis=1)
    return zs, d1, d2


def integrate_batch(t, Y, settings: Optional[IntegrationSettings] = None,
                    return_diagnostics: bool = False) -> dict:
    """Integrate a batch of chromatograms sharing one equidistant time axis.

    Parameters
    ----------
    t : (N,) time axis (equidistant)
    Y : (B, N) or (N,) recorded signals
    Returns a dict of (B,) arrays (and (B, N) diagnostic arrays on request).
    Positions are given both as fractional indices (``*_idx``) and times.
    """
    s = settings or IntegrationSettings()
    t = np.asarray(t, dtype=float)
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    B, N = Y.shape
    dt = float(t[1] - t[0])
    idx = np.arange(N)
    rows = np.arange(B)
    k = float(s.noise_k)

    # ---- 1. baseline ---------------------------------------------------
    nb = max(5, int(round(s.baseline_region_fraction * N)))
    left_reg, right_reg = Y[:, :nb], Y[:, -nb:]
    if s.baseline_model == "linear":
        lm, rm = np.median(left_reg, axis=1), np.median(right_reg, axis=1)
        tl, tr = np.median(t[:nb]), np.median(t[-nb:])
        baseline = lm[:, None] + (rm - lm)[:, None] * (t[None, :] - tl) / (tr - tl)
    else:
        b0 = np.median(np.concatenate([left_reg, right_reg], axis=1), axis=1)
        baseline = np.repeat(b0[:, None], N, axis=1)
    Z = Y - baseline

    # ---- 2/3. signal-based width estimate -> smoothing window ------------
    m0 = np.argmax(Z, axis=1)
    H0 = Z[rows, m0]
    half = 0.5 * H0[:, None]
    below = Z < half
    left_i = np.where(below & (idx[None, :] < m0[:, None]), idx[None, :], -1).max(axis=1)
    right_i = np.where(below & (idx[None, :] > m0[:, None]), idx[None, :], N).min(axis=1)
    hw_left = (m0 - left_i) * dt
    hw_right = (right_i - m0) * dt
    fwhm_est = 2.0 * np.minimum(hw_left, hw_right)
    fwhm_est = np.where(H0 > 0, fwhm_est, 10 * dt)
    w = np.round(s.smoothing_fraction * fwhm_est / dt).astype(int)
    w = np.maximum(w, int(s.min_window_points))
    w = np.where(w % 2 == 0, w + 1, w)
    w = np.minimum(w, N - 1 if (N - 1) % 2 == 1 else N - 2)

    Zs = np.empty_like(Z)
    D1 = np.empty_like(Z)
    D2 = np.empty_like(Z)
    for wv in np.unique(w):
        sel = np.nonzero(w == wv)[0]
        zs, d1, d2 = _smooth_group(Z[sel], wv, s.sg_polyorder, dt)
        Zs[sel], D1[sel], D2[sel] = zs, d1, d2

    def edge_sd(X):
        return _robust_sd(np.concatenate([X[:, :nb], X[:, -nb:]], axis=1))

    sd_raw = edge_sd(Z)
    sd_s = edge_sd(Zs)
    sd_d1 = edge_sd(D1)
    sd_d2 = edge_sd(D2)

    # ---- 4. main apex -----------------------------------------------------
    m = np.argmax(Zs, axis=1)
    H = Zs[rows, m]
    thr_peak = np.maximum(k * sd_s, s.min_peak_height_rel * H)
    thr_lim = np.maximum(k * sd_s, s.limit_threshold_rel * H)
    has_signal = H > np.maximum(k * sd_s, 0.0) + 1e-300

    status = np.full(B, STATUS_NON_INTEGRABLE, dtype=np.int8)
    reason = np.full(B, REASON_NONE, dtype=np.int8)
    drop_idx = np.full(B, np.nan)
    second_idx = np.full(B, np.nan)       # 2nd maximum (valley) or shoulder slope max
    valley_depth_rel = np.full(B, np.nan)
    shoulder_depth_rel = np.full(B, np.nan)

    # ---- 5. valley -----------------------------------------------------------
    lmax = _local_maxima(Zs) & (Zs >= thr_peak[:, None])
    lmax[rows, m] = False
    between = _min_between(Zs, m, idx)
    prom = np.where(lmax, Zs - between, -np.inf)
    k2 = np.argmax(prom, axis=1)
    prom2 = prom[rows, k2]
    z_k2 = Zs[rows, k2]
    has_second_max = np.isfinite(prom2) & has_signal
    with np.errstate(divide="ignore", invalid="ignore"):
        vdepth = np.where(has_second_max, prom2 / z_k2, np.nan)
    valley_depth_rel[:] = vdepth
    is_valley = has_second_max & (prom2 >= np.maximum(s.valley_min_depth_rel * z_k2, k * sd_s))

    if np.any(is_valley):
        r = np.nonzero(is_valley)[0]
        lo = np.minimum(k2[r], m[r])
        hi = np.maximum(k2[r], m[r])
        seg = (idx[None, :] >= lo[:, None]) & (idx[None, :] <= hi[:, None])
        zr = Zs[r]
        imin = _masked_argmin(zr, seg)
        vmin = zr[np.arange(r.size), imin]
        tol = np.maximum(k * sd_s[r], 1e-9 * H[r])
        near = seg & (zr <= (vmin + tol)[:, None])
        first = np.where(near.any(axis=1), np.argmax(near, axis=1), imin)
        last = N - 1 - np.argmax(near[:, ::-1], axis=1)
        refined = _parabolic_offset(zr, np.arange(r.size), imin)
        plateau = (last - first) >= 2
        drop_idx[r] = np.where(plateau, 0.5 * (first + last), refined)
        second_idx[r] = k2[r]
        status[r] = STATUS_VALLEY

    # ---- cluster limits around the main apex (for the shoulder search) ----
    below_lim = Zs < thr_lim[:, None]
    start0 = np.where(below_lim & (idx[None, :] < m[:, None]), idx[None, :], 0).max(axis=1)
    end0 = np.where(below_lim & (idx[None, :] > m[:, None]), idx[None, :], N - 1).min(axis=1)

    # ---- 6. shoulder ---------------------------------------------------------
    cand_rows = np.nonzero((status == STATUS_NON_INTEGRABLE) & has_signal)[0]
    best_depth_any = np.full(B, np.nan)   # deepest slope dip found (even if rejected)
    if cand_rows.size:
        r = cand_rows
        nr = r.size
        rr = np.arange(nr)
        mr = m[r]
        S_all = np.where(idx[None, :] <= mr[:, None], D1[r], -D1[r])
        lmS = _local_maxima(S_all)
        best_depth = np.full(nr, -np.inf)
        best_drop = np.full(nr, np.nan)
        best_k = np.full(nr, np.nan)
        best_ok = np.zeros(nr, dtype=bool)
        for flank in ("left", "right"):
            if flank == "left":
                fmask = (idx[None, :] >= start0[r][:, None]) & (idx[None, :] <= mr[:, None])
            else:
                fmask = (idx[None, :] >= mr[:, None]) & (idx[None, :] <= end0[r][:, None])
            Sf = np.where(fmask, S_all, -np.inf)
            j = np.argmax(Sf, axis=1)
            smax = Sf[rr, j]
            slope_thr = np.maximum(k * sd_d1[r], s.shoulder_min_slope_rel * smax)
            cand = lmS & fmask & (S_all >= slope_thr[:, None])
            cand[rr, j] = False
            Sm = np.where(fmask, S_all, np.inf)
            btw = _min_between(Sm, j, idx)
            dip = np.where(cand, S_all - btw, -np.inf)
            with np.errstate(divide="ignore", invalid="ignore"):
                depth = np.where(cand, dip / S_all, -np.inf)
            kk = np.argmax(depth, axis=1)
            d_best = depth[rr, kk]
            dip_best = dip[rr, kk]
            ok = np.isfinite(d_best) & (d_best >= s.shoulder_min_depth_rel) & (dip_best >= k * sd_d1[r])
            # slope-minimum location between kk and j
            lo = np.minimum(kk, j)
            hi = np.maximum(kk, j)
            seg = (idx[None, :] >= lo[:, None]) & (idx[None, :] <= hi[:, None])
            imin = _masked_argmin(S_all, seg)
            drop = _parabolic_offset(S_all, rr, imin)
            # keep the better flank: accepted beats rejected, then deeper
            better = (ok & ~best_ok) | ((ok == best_ok) & (d_best > best_depth))
            better &= np.isfinite(d_best)
            best_depth = np.where(better, d_best, best_depth)
            best_drop = np.where(better, drop, best_drop)
            best_k = np.where(better, kk, best_k)
            best_ok = np.where(better, ok, best_ok)
        best_depth_any[r] = np.where(np.isfinite(best_depth), best_depth, np.nan)
        shoulder_depth_rel[r] = best_depth_any[r]
        acc = best_ok
        ra = r[acc]
        drop_idx[ra] = best_drop[acc]
        second_idx[ra] = best_k[acc]
        status[ra] = STATUS_SHOULDER

    # ---- 7. reasons for non-integrable --------------------------------------
    ni = status == STATUS_NON_INTEGRABLE
    reason[ni & ~has_signal] = REASON_NO_SIGNAL
    rem = ni & has_signal
    sig_second = has_second_max & (prom2 >= k * sd_s)     # second maximum not explained by noise
    reason[rem & sig_second] = REASON_VALLEY_TOO_SHALLOW
    rem2 = rem & ~sig_second
    reason[rem2 & np.isfinite(best_depth_any)] = REASON_SHOULDER_TOO_WEAK
    reason[rem2 & ~np.isfinite(best_depth_any)] = REASON_SINGLE_NO_SHOULDER

    # ---- 8. integration limits ---------------------------------------------
    integ = status != STATUS_NON_INTEGRABLE
    comp_lo = np.where(integ, np.minimum(np.nan_to_num(second_idx, nan=m), m), m).astype(int)
    comp_hi = np.where(integ, np.maximum(np.nan_to_num(second_idx, nan=m), m), m).astype(int)
    start = np.where(below_lim & (idx[None, :] < comp_lo[:, None]), idx[None, :], 0).max(axis=1)
    end = np.where(below_lim & (idx[None, :] > comp_hi[:, None]), idx[None, :], N - 1).min(axis=1)
    start = start.astype(float)
    # number of significant curvature lobes (local minima of d2 below -thr) in the cluster
    cl = (idx[None, :] >= start[:, None]) & (idx[None, :] <= end[:, None])
    negD2 = -D2
    d2_thr = np.maximum(k * sd_d2, 0.01 * np.max(np.where(cl, negD2, 0.0), axis=1))
    lobes = (_local_maxima(negD2) & cl & (negD2 > d2_thr[:, None])).sum(axis=1)

    end = end.astype(float)

    # ---- 9. areas -------------------------------------------------------------
    C = cumulative_trapezoid(Z, dt)
    cluster_area = segment_integral(Z, dt, start, end, C)
    d_safe = np.where(integ, drop_idx, start)
    a1 = np.where(integ, segment_integral(Z, dt, start, d_safe, C), np.nan)
    a2 = np.where(integ, segment_integral(Z, dt, d_safe, end, C), np.nan)

    def to_time(x):
        return t[0] + np.asarray(x, dtype=float) * dt

    res = dict(
        status=status,
        reason=reason,
        drop_idx=drop_idx,
        drop_time=to_time(drop_idx),
        start_idx=start,
        end_idx=end,
        start_time=to_time(start),
        end_time=to_time(end),
        main_apex_idx=m.astype(float),
        main_apex_time=to_time(m) ,
        main_apex_height=H,
        second_idx=second_idx,
        second_time=to_time(second_idx),
        area1=a1,
        area2=a2,
        cluster_area=cluster_area,
        baseline_level=baseline[:, 0],
        baseline_slope=(baseline[:, -1] - baseline[:, 0]) / (t[-1] - t[0]),
        noise_sd=sd_raw,
        noise_sd_smoothed=sd_s,
        noise_sd_d1=sd_d1,
        fwhm_estimate=fwhm_est,
        smoothing_window=w,
        valley_depth_rel=valley_depth_rel,
        shoulder_depth_rel=shoulder_depth_rel,
        curvature_lobes=lobes,
    )
    # main apex time refined
    res["main_apex_time"] = to_time(_parabolic_offset(Zs, rows, m))
    if return_diagnostics:
        res.update(dict(baseline=baseline, corrected=Z, smoothed=Zs, d1=D1, d2=D2,
                        thr_peak=thr_peak, thr_lim=thr_lim))
    return res


@dataclass
class IntegrationResult:
    """Convenience view of a single (B = 1) integration."""

    status: int
    status_label: str
    reason_code: int
    explanation: str
    drop_time: float
    start_time: float
    end_time: float
    area1: float
    area2: float
    cluster_area: float
    main_apex_time: float
    second_time: float
    baseline_level: float
    noise_sd: float
    smoothing_window: int
    fwhm_estimate: float
    valley_depth_rel: float
    shoulder_depth_rel: float
    curvature_lobes: int
    raw: dict = field(repr=False)

    @property
    def integrable(self) -> bool:
        return self.status != STATUS_NON_INTEGRABLE

    @property
    def total_area(self) -> float:
        return self.area1 + self.area2 if self.integrable else np.nan

    @property
    def pct1(self) -> float:
        return 100.0 * self.area1 / self.total_area if self.integrable else np.nan

    @property
    def pct2(self) -> float:
        return 100.0 * self.area2 / self.total_area if self.integrable else np.nan


def explain(res: dict, i: int, settings: IntegrationSettings) -> str:
    st = int(res["status"][i])
    if st == STATUS_VALLEY:
        return (f"Valley detected: two maxima separated by a minimum whose depth is "
                f"{100 * res['valley_depth_rel'][i]:.2f} % of the smaller maximum "
                f"(threshold {100 * settings.valley_min_depth_rel:.2f} %). "
                f"Perpendicular dropline placed at the valley minimum.")
    if st == STATUS_SHOULDER:
        vtxt = ""
        if np.isfinite(res["valley_depth_rel"][i]):
            vtxt = (f" A second maximum exists, but its dip ({100 * res['valley_depth_rel'][i]:.3f} %) is "
                    f"below the valley threshold.")
        return (f"No valley between maxima.{vtxt} A shoulder was identified from the first derivative: "
                f"the slope on one flank shows two maxima separated by a slope minimum whose depth is "
                f"{100 * res['shoulder_depth_rel'][i]:.1f} % of the smaller slope maximum "
                f"(threshold {100 * settings.shoulder_min_depth_rel:.1f} %). Perpendicular dropline "
                f"placed at the slope minimum (second-derivative zero crossing).")
    code = int(res["reason"][i])
    txt = REASON_TEXT.get(code, "")
    if code == REASON_SHOULDER_TOO_WEAK:
        txt += (f" Measured slope-dip depth {100 * res['shoulder_depth_rel'][i]:.2f} % < "
                f"{100 * settings.shoulder_min_depth_rel:.1f} %.")
    if code == REASON_VALLEY_TOO_SHALLOW:
        txt += f" Measured dip {100 * res['valley_depth_rel'][i]:.4f} %."
    lobes = int(res["curvature_lobes"][i])
    if code != REASON_NO_SIGNAL and lobes >= 2:
        txt += (f" Note: the second derivative shows {lobes} curvature minima, which suggests a hidden "
                f"component, but it does not meet the predefined valley/shoulder criteria, so no result "
                f"is forced.")
    elif code != REASON_NO_SIGNAL:
        txt += " The second derivative shows a single curvature minimum: the components cannot be distinguished."
    return txt + " No integration result is reported."


def integrate(t, y, settings: Optional[IntegrationSettings] = None) -> IntegrationResult:
    """Integrate a single chromatogram and return an :class:`IntegrationResult`."""
    s = settings or IntegrationSettings()
    res = integrate_batch(t, np.asarray(y)[None, :], s, return_diagnostics=True)
    st = int(res["status"][0])
    return IntegrationResult(
        status=st,
        status_label=STATUS_LABELS[st],
        reason_code=int(res["reason"][0]),
        explanation=explain(res, 0, s),
        drop_time=float(res["drop_time"][0]),
        start_time=float(res["start_time"][0]),
        end_time=float(res["end_time"][0]),
        area1=float(res["area1"][0]),
        area2=float(res["area2"][0]),
        cluster_area=float(res["cluster_area"][0]),
        main_apex_time=float(res["main_apex_time"][0]),
        second_time=float(res["second_time"][0]),
        baseline_level=float(res["baseline_level"][0]),
        noise_sd=float(res["noise_sd"][0]),
        smoothing_window=int(res["smoothing_window"][0]),
        fwhm_estimate=float(res["fwhm_estimate"][0]),
        valley_depth_rel=float(res["valley_depth_rel"][0]),
        shoulder_depth_rel=float(res["shoulder_depth_rel"][0]),
        curvature_lobes=int(res["curvature_lobes"][0]),
        raw={kk: (v[0] if np.ndim(v) == 1 else (v[0] if np.ndim(v) == 2 else v))
             for kk, v in res.items()},
    )

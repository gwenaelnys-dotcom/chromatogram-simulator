"""
validation.py
=============

Scientific validation of the simulator (section 14 of the specification).

Run::

    python validation.py            # prints the report, writes validation_report.txt

Every check is independent of the implementation where possible:
* theoretical and partial areas are compared with closed-form erf integrals
  of the bi-Gaussian model;
* valley positions are cross-checked with ``scipy.signal.find_peaks``;
* shoulder positions are cross-checked with an independent finite-difference
  derivative of the noise-free signal;
* the batch (Monte Carlo) engine is compared with the single-chromatogram
  engine used by the interactive explorer.
Exit status is 1 if any check fails.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone

import numpy as np
from scipy.signal import find_peaks
from scipy.special import erf

from chromatogram_engine import (ChromatogramParameters, RT_MODE_FIXED, separation_for_resolution,
                                 bigaussian_sigmas, measure_peak)
from integration_engine import IntegrationSettings, STATUS_VALLEY, STATUS_SHOULDER, STATUS_NON_INTEGRABLE
from simulation_engine import simulate, MonteCarloConfig, _batch, software_versions

LINES = []
FAILURES = []


def log(s=""):
    print(s)
    LINES.append(s)


def check(name, ok, detail=""):
    tag = "PASS" if ok else "FAIL"
    log(f"  [{tag}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


# ---------------------------------------------------------------------------
# Closed-form reference integrals of the bi-Gaussian
# ---------------------------------------------------------------------------
def bigauss_cdf_area(peak, a, b):
    """Exact integral of a bi-Gaussian peak between a and b."""
    sl, sr = peak.sigmas
    h = peak.height
    tr = peak.retention_time

    def F(x):  # antiderivative, F(-inf) = 0
        if x < tr:
            return h * sl * np.sqrt(np.pi / 2) * (1 + erf((x - tr) / (np.sqrt(2) * sl)))
        return h * sl * np.sqrt(np.pi / 2) + h * sr * np.sqrt(np.pi / 2) * erf((x - tr) / (np.sqrt(2) * sr))
    return F(b) - F(a)


def generic_checks(r, label):
    """Checks applied to every validation case."""
    p1, p2 = r.chrom.peak1, r.chrom.peak2
    b, ig = r.balance, r.integ
    t = r.chrom.t
    # 1. theoretical areas accurately generated
    for pk, wa in ((p1, b.window_area1), (p2, b.window_area2)):
        if pk.area > 0:
            exact_window = bigauss_cdf_area(pk, t[0], t[-1])
            check(f"{label}: {pk.name} generated area (window) = analytical",
                  abs(wa - exact_window) / pk.area < 1e-6 and abs(exact_window - pk.area) / pk.area < 1e-9,
                  f"rel. err {abs(wa - exact_window) / pk.area:.1e}")
    # 2. actual resolution consistent
    if p1.area > 0 and p2.area > 0:
        nom = r.params.nominal_resolution()
        check(f"{label}: actual Rs (half-height & tangent) = nominal",
              abs(r.meas["rs_half_height"] - nom) / nom < 1e-3 and abs(r.meas["rs_tangent"] - nom) / nom < 2e-3,
              f"nominal {nom:.4f}, half-height {r.meas['rs_half_height']:.5f}, tangent {r.meas['rs_tangent']:.5f}")
    if not ig.integrable:
        return
    # 3. integrated areas numerically consistent
    check(f"{label}: I1 + I2 = cluster area", abs(b.int_total - ig.cluster_area) < 1e-9 * max(1, ig.cluster_area),
          f"|diff| {abs(b.int_total - ig.cluster_area):.1e}")
    if r.params.noise_sd == 0:
        ts, td, te = ig.start_time, ig.drop_time, ig.end_time
        i1_exact = bigauss_cdf_area(p1, ts, td) + bigauss_cdf_area(p2, ts, td)
        i2_exact = bigauss_cdf_area(p1, td, te) + bigauss_cdf_area(p2, td, te)
        check(f"{label}: integrated areas = exact erf integrals",
              abs(b.int_area1 - i1_exact) < 1e-4 * b.theo_total and abs(b.int_area2 - i2_exact) < 1e-4 * b.theo_total,
              f"dI1 {b.int_area1 - i1_exact:.2e}, dI2 {b.int_area2 - i2_exact:.2e} mAU·min")
        lost_exact = bigauss_cdf_area(p1, td, te)
        gain_exact = bigauss_cdf_area(p2, ts, td)
        check(f"{label}: area lost by P1 = area gained by P2 (exact erf)",
              abs(b.lost1 - lost_exact) < 1e-4 * b.theo_total and abs(b.gained2 - lost_exact) < 1e-4 * b.theo_total
              and abs(b.gained1 - gain_exact) < 1e-4 * b.theo_total,
              f"lost1 {b.lost1:.6f}, gained2 {b.gained2:.6f}, exact {lost_exact:.6f}")
    # 4. bias sign convention
    check(f"{label}: bias = theoretical % − integrated %; bias1 = −bias2",
          abs(b.bias1 - (b.theo_pct1 - b.int_pct1)) < 1e-12 and abs(b.bias1 + b.bias2) < 1e-9)
    if abs(b.transfer_bias_pp) > 10 * abs(b.other_bias_pp) and abs(b.transfer_bias_pp) > 1e-3:
        check(f"{label}: positive net transfer P1→P2 gives positive P1 bias (underestimation)",
              np.sign(b.bias1) == np.sign(b.net_transfer_1_to_2),
              f"net transfer {b.net_transfer_1_to_2:+.4f}, bias1 {b.bias1:+.4f} pp")


def independent_boundary_check(r, label):
    ig = r.integ
    t = r.chrom.t
    y = r.chrom.combined_true - r.chrom.baseline_true
    dt = t[1] - t[0]
    if ig.status == STATUS_VALLEY:
        pk, prop = find_peaks(y, prominence=1e-3 * y.max())
        check(f"{label}: scipy.signal.find_peaks finds 2 maxima", len(pk) == 2, f"{len(pk)} maxima")
        if len(pk) == 2:
            seg = np.arange(pk[0], pk[1] + 1)
            imin = seg[np.argmin(y[seg])]
            flat = y[imin] < 1e-6 * y.max()
            ok = flat or abs(t[imin] - ig.drop_time) <= 1.5 * dt
            check(f"{label}: dropline at the valley minimum", ok,
                  f"dropline {ig.drop_time:.5f}, argmin {t[imin]:.5f}" + (" (baseline-resolved)" if flat else ""))
    elif ig.status == STATUS_SHOULDER:
        pk, _ = find_peaks(y, prominence=1e-6 * y.max())
        check(f"{label}: no valley (single maximum, scipy.signal.find_peaks)", len(pk) == 1, f"{len(pk)} maxima")
        g = np.gradient(y, t)
        i = int(round((ig.drop_time - t[0]) / dt))
        w = 3
        loc = np.abs(g[i - w:i + w + 1])
        check(f"{label}: dropline at a local minimum of |slope| (independent np.gradient)",
              np.argmin(loc) in (w - 1, w, w + 1) and np.abs(g[i]) > 0,
              f"|d1| at dropline {abs(g[i]):.3f} mAU/min")


def case(label, **kw):
    log("")
    log(f"Case: {label}")
    p = ChromatogramParameters(**kw)
    r = simulate(p, IntegrationSettings(), label=label)
    b = r.balance
    log(f"  P1 {p.p1_area_pct:g} %, As2 {p.symmetry2:g}, FWHM {p.fwhm1:g}/{p.fwhm2:g} min, nominal Rs "
        f"{p.nominal_resolution():.3f} -> {r.integ.status_label}; dropline {r.integ.drop_time:.4f} min; "
        f"integrated P1 {b.int_pct1:.4f} %; bias {b.bias1:+.4f} pp; P1→P2 {b.pct_of_total(b.lost1):.4f} %, "
        f"P2→P1 {b.pct_of_total(b.gained1):.4f} %")
    generic_checks(r, label)
    independent_boundary_check(r, label)
    return r


def main():
    log("=" * 78)
    log("SCIENTIFIC VALIDATION REPORT - Chromatogram Simulator and Integration Explorer")
    log(f"Created (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    log("Software: " + ", ".join(f"{k} {v}" for k, v in software_versions().items()))
    log("=" * 78)

    # 1 clearly separated
    r = case("1. Two clearly separated Gaussian peaks", p1_area_pct=50, target_resolution=3.0)
    check("1: valley integration, negligible bias", r.integ.status == STATUS_VALLEY and abs(r.balance.bias1) < 1e-4,
          f"bias {r.balance.bias1:+.2e} pp")
    # 2 distinct valley
    r = case("2. Two peaks with a distinct valley", p1_area_pct=30, target_resolution=1.0)
    check("2: valley integration with a dip > 10 %", r.integ.status == STATUS_VALLEY and r.integ.valley_depth_rel > 0.1,
          f"dip {100 * r.integ.valley_depth_rel:.1f} %")
    # 3 shoulder
    r = case("3. Overlapping peaks with a shoulder and no valley", p1_area_pct=10, target_resolution=0.8)
    check("3: shoulder integration", r.integ.status == STATUS_SHOULDER)
    # 4 not distinguishable
    for lab, kw in [("4a. Equal peaks, Rs 0.4", dict(p1_area_pct=50, target_resolution=0.4)),
                    ("4b. 2 % peak, Rs 0.5", dict(p1_area_pct=2, target_resolution=0.5)),
                    ("4c. Single peak (P1 = 0 %)", dict(p1_area_pct=0, target_resolution=1.5))]:
        r = case(lab, **kw)
        check(f"{lab}: classified non-integrable, no result forced",
              r.integ.status == STATUS_NON_INTEGRABLE and not np.isfinite(r.balance.int_pct1))
    # 5 strongly unequal
    for a, rs in [(1.0, 1.5), (0.5, 2.0), (99.0, 1.5)]:
        r = case(f"5. Strongly unequal areas P1 {a:g} %, Rs {rs}", p1_area_pct=a, target_resolution=rs)
        check(f"5 ({a:g} %): integrated", r.integ.integrable)
    # 6 different widths
    r = case("6a. Different widths (P2 = 3 × P1), Rs 1.5", p1_area_pct=20, fwhm1=0.08, fwhm2=0.24, target_resolution=1.5)
    r = case("6b. Different widths (P1 = 2.5 × P2), Rs 1.2", p1_area_pct=20, fwhm1=0.25, fwhm2=0.10, target_resolution=1.2)
    # 7 symmetries
    log("")
    log("Case: 7. Peak 2 symmetry 0.7 - 1.4 (P1 10 %, Rs 1.2)")
    for sym in np.round(np.arange(0.7, 1.41, 0.1), 1):
        p = ChromatogramParameters(p1_area_pct=10, symmetry2=float(sym), target_resolution=1.2)
        r = simulate(p)
        m2 = measure_peak(r.chrom.t, r.chrom.p2)
        log(f"  As2 {sym:.1f}: measured As {m2['symmetry']:.5f}, b/a {m2['asym_b_a_10']:.5f}; "
            f"{r.integ.status_label}; bias {r.balance.bias1:+.4f} pp")
        check(f"7: As2 {sym:.1f} measured on profile (5 % height)", abs(m2["symmetry"] - sym) < 1e-3)
        generic_checks(r, f"7 As2 {sym:.1f}")
    # 8 resolution
    log("")
    log("Case: 8. Resolution 0.6 - 3.0 (P1 10 %, As2 1.0)")
    prev = None
    mono = True
    for rs in [0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0]:
        r = simulate(ChromatogramParameters(p1_area_pct=10, target_resolution=rs))
        log(f"  Rs {rs:.1f}: actual {r.actual_rs:.4f}; {r.integ.status_label}; bias {r.balance.bias1:+.5f} pp")
        generic_checks(r, f"8 Rs {rs}")
        if r.integ.status == STATUS_VALLEY:
            if prev is not None and abs(r.balance.bias1) > prev + 1e-9:
                mono = False
            prev = abs(r.balance.bias1)
    check("8: |bias| decreases monotonically with Rs among valley integrations", mono)
    # fixed retention mode
    r = case("8b. Fixed retention times (t1 5.0, t2 5.12)", p1_area_pct=25, rt_mode=RT_MODE_FIXED, t2=5.12)

    # baseline offset and noise
    log("")
    log("Case: baseline offset and noise robustness")
    r0 = simulate(ChromatogramParameters(p1_area_pct=10, target_resolution=1.0))
    r50 = simulate(ChromatogramParameters(p1_area_pct=10, target_resolution=1.0, baseline_offset=50.0))
    check("Baseline offset 50 mAU gives identical integration",
          abs(r0.balance.int_pct1 - r50.balance.int_pct1) < 1e-8 and abs(r0.integ.drop_time - r50.integ.drop_time) < 1e-9,
          f"{r0.balance.int_pct1:.8f} vs {r50.balance.int_pct1:.8f}")
    pcts = []
    for seed in range(50):
        rn = simulate(ChromatogramParameters(p1_area_pct=10, target_resolution=1.0, noise_sd=0.5, noise_seed=seed))
        if rn.integ.integrable:
            pcts.append(rn.balance.int_pct1)
            generic_checks(rn, f"noise seed {seed}") if seed < 3 else None
    log(f"  noise SD 0.5 mAU (S/N of P1 ≈ {r0.chrom.peak1.height / 0.5:.0f}): {len(pcts)}/50 integrated, "
        f"integrated P1 {np.mean(pcts):.4f} ± {np.std(pcts):.4f} % (noise-free {r0.balance.int_pct1:.4f} %)")
    check("Noise: all 50 replicates integrated, mean within 0.1 pp of noise-free",
          len(pcts) == 50 and abs(np.mean(pcts) - r0.balance.int_pct1) < 0.1)

    # batch (Monte Carlo) engine == single engine
    log("")
    log("Case: Monte Carlo batch engine vs interactive single-chromatogram engine")
    cfg = MonteCarloConfig(n_simulations=300, seed=7, batch_size=300)
    area, rs, sym = cfg.draw_parameters()
    t = cfg.grid()
    df, ident = _batch(cfg, t, np.arange(300), area, rs, sym, IntegrationSettings())
    maxdiff = 0.0
    same_status = True
    for i in range(300):
        rr = simulate(cfg.explorer_parameters(area[i], rs[i], sym[i]))
        same_status &= rr.integ.status == int(df.status_code.iloc[i])
        if rr.integ.integrable:
            maxdiff = max(maxdiff, abs(rr.balance.int_pct1 - df.int_pct1.iloc[i]))
    check("Batch and single engines give identical classification", bool(same_status))
    check("Batch and single engines give identical integrated %", maxdiff < 1e-9, f"max |diff| {maxdiff:.1e} pp")
    check("Batch gain/loss identity holds", ident < 1e-9, f"max residual {ident:.1e}")

    log("")
    log("=" * 78)
    log(f"RESULT: {'ALL CHECKS PASSED' if not FAILURES else f'{len(FAILURES)} CHECK(S) FAILED'}")
    for f in FAILURES:
        log(f"  failed: {f}")
    log("Note: validation verifies numerical/mathematical consistency of the model and algorithm. It does not")
    log("constitute experimental validation of chromatographic behaviour.")
    with open("validation_report.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())

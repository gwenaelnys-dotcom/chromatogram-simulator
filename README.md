# Interactive Chromatogram Simulator and Integration Explorer

An interactive Python/Streamlit application for simulating two overlapping chromatographic
peaks, integrating them by perpendicular dropline (valley → shoulder → non-integrable), and
quantifying exactly how much area is transferred between peak 1 and peak 2 and how that biases
the reported % area.

> This is a **mathematical model**. It is not experimentally validated chromatographic
> behaviour.

---

## 1. Installation and launch

Requires Python ≥ 3.10 (tested with Python 3.13).

```bash
cd chromatogram_simulator
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The application opens at <http://localhost:8501>.

Optional command-line tools:

```bash
python validation.py                                     # scientific validation (writes validation_report.txt)
python simulation_engine.py --n 1000000 --seed 20261211 --out mc_results/my_run   # Monte Carlo without the UI
```

## 2. Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface (6 tabs + parameter panel) |
| `chromatogram_engine.py` | Bi-Gaussian peak model, parameters, resolution, profile measurements |
| `integration_engine.py` | Signal-only valley/shoulder detection and perpendicular-dropline integration (vectorised; one engine for the explorer and the Monte Carlo) |
| `analysis_engine.py` | Area balance, gain/loss decomposition, bias, transfer matrix, overlap |
| `simulation_engine.py` | Single simulation, 27 scenarios, width sweeps, batched Monte Carlo, traceability reports, CLI |
| `visualization.py` | Plotly figures and matplotlib PNG export |
| `validation.py` | Validation suite for section 14 of the specification |
| `validation_report.txt` | Output of the last validation run (255 checks, all passed) |
| `examples/` | Example exports: PNG, chromatogram CSV, results CSV, traceability report |
| `mc_results/run_reference_n1000000_seed20261211/` | Reference Monte Carlo run of 1,000,000 chromatograms (auto-loaded by the app) |

## 3. Using the application

**Parameter panel (sidebar)**: drives tabs 1–3. All changes recompute the chromatogram and
integration immediately.

* Peak 1: theoretical % area (slider + exact field), t₁, FWHM; Gaussian (As = 1.0, fixed).
* Peak 2: % area = 100 − peak 1; FWHM; symmetry factor As₂ from 0.7 to 1.4 in steps of 0.1.
* Retention and resolution: either set a **target Rs** (t₂ is computed; presets 0.5, 0.8, 1.0,
  1.2, 1.5 and 2.0) or set **fixed retention times** (Rs is computed). Switching modes keeps
  the chromatogram continuous.
* Acquisition: total area, sampling interval, automatic or manual time window, baseline
  offset (default 0), optional Gaussian noise (off by default) with a seed.
* Integration thresholds (advanced): every detection criterion is editable and is recorded in
  the reports.
* **◀ Scenario / Scenario ▶** steps through the 27 predefined scenarios; **Reset parameters**
  restores the defaults.

**Tab 1, Interactive Explorer**: a large Plotly chromatogram showing the peak 1 and peak 2
theoretical profiles, the combined signal, the integration baseline, the detected maxima, the
valley or shoulder point, the dashed dropline, and the integrated areas. Hatching shows the
**P1 signal assigned to P2** (lost by P1) and the **P2 signal assigned to P1** (gained by
P1).
Layers can be toggled with the pills or the legend. Zoom presets are: peak cluster, dropline
region, minor-peak detail (y × 10) and full window. "Keep my zoom" keeps your zoom/pan when
parameters change. Below the chart:

* the gain/loss table;
* the transfer matrix;
* theoretical vs integrated % bars;
* a waterfall from the theoretical % to the integrated % (lost, gained, outside limits,
  baseline/noise, normalisation);
* derivative diagnostics (smoothed signal, d1, d2);
* profile measurements;
* exports: PNG, chromatogram CSV, parameters/results CSV, traceability TXT.

**Tab 2, Scenario Comparison**: previous/next/selector over the 27 scenarios (P1 area 2, 5,
10 % × As₂ 0.8, 1.0, 1.2 × Rs 0.8, 1.0, 1.5), the current scenario card, and a table of all 27
scenarios. Side-by-side comparison of any scenarios and **snapshots** of complete parameter
sets (for example to compare different widths), with shared axes by default, a results table,
and PNG/CSV export.

**Tab 3, Peak Width & Resolution**: scale the peak 1 and/or peak 2 widths. **Mode A** keeps the
retention times, so the actual Rs changes. **Mode B** keeps the target Rs, so t₂ moves.
Reference and modified chromatograms are shown side by side. Sweeps compare both modes for
actual Rs, theoretical overlap and peak 1 bias. Includes an overlay at several widths.

**Tab 4, Monte Carlo Simulation**: configure the run (default 1,000,000 chromatograms, seed
20261211) and execute it with a progress bar. You can then load saved runs and download the
summary, by-resolution and by-symmetry tables, the traceability report, the configuration, the
successful and rejected per-simulation CSVs, or a ZIP of everything.

**Tab 5, Statistical Analysis**: filter by resolution range, peak 1 area range, peak 2
symmetry and integration type. Plots cover:

* bias vs Rs;
* bias vs peak 1 area;
* bias vs As₂;
* valley vs shoulder bias;
* integration outcome vs Rs;
* bias by integration type;
* a heatmap of mean bias (or mean |bias|) over Rs × peak 1 area;
* distributions of bias and |bias|.

Sample sizes are shown everywhere. Success rates (all simulations) are kept separate from bias
statistics (integrated simulations only). **Open in Interactive Explorer** regenerates any
single simulation on demand from the documented seed, so the 1,000,000 runs are never repeated.

**Tab 6, Model & Methods**: equations and assumptions.

## 4. Mathematical model

**Peak shape**: bi-Gaussian (split Gaussian) with apex at tR, leading SD σL and trailing SD σR:

```
y(t) = h·exp(−(t−tR)²/(2σL²))  for t < tR
y(t) = h·exp(−(t−tR)²/(2σR²))  for t ≥ tR
Area A = h·√(π/2)·(σL+σR)      FWHM W = √(2 ln2)·(σL+σR)
```

* **Width parameter** = FWHM. At a fixed FWHM, the area and height do not depend on symmetry.
* **Symmetry parameter** = Ph. Eur. 2.2.46 / USP symmetry factor `As = W0.05/(2d)`. For this
  model `As = (σL+σR)/(2σL)`, i.e. **σR/σL = 2·As − 1**, which is also the asymmetry factor
  b/a.
  As = 1.0 is symmetric, As < 1 is fronting, As > 1 is tailing. Range 0.7–1.4 means σR/σL from
  0.4 to 1.8.
* **Resolution** (half-height): `Rs = √(2 ln2)·(t2−t1)/(W1+W2) ≈ 1.1774·Δt/(W1+W2)`
  (Ph. Eur. rounds this to 1.18). For bi-Gaussian peaks it equals the tangent (USP) value.
  Target mode places `t2 = t1 + Rs·(W1+W2)/1.1774`.
* **Actual resolution** is re-measured on the generated individual profiles. The apex comes
  from one-sided log-parabola fits, which are insensitive to the curvature jump at an
  asymmetric apex. Half-height crossings use local cubic interpolation, and the tangents are
  taken at the inflection points. The agreement is better than 0.003 % at 50 points/FWHM.
* Theoretical areas are exact: `A1 = A_tot·%1/100` and `A2 = A_tot − A1`.

## 5. Integration algorithm and thresholds

The integrator sees **only the recorded signal**. It never uses the theoretical areas or the
individual profiles.

| Step | Rule | Default |
|---|---|---|
| Baseline | median of first + last 5 % of the window (flat; linear optional) | 5 % |
| Noise | robust SD = 1.4826·MAD of the baseline regions (signal, d1, d2) | – |
| Significance factor | k × robust SD | k = 4 |
| Smoothing/derivatives | Savitzky–Golay, cubic, window = 0.25 × FWHM estimated from the signal (2 × narrower half-width of the main maximum), ≥ 5 points | 0.25 |
| **Valley** (priority 1) | second local maximum with height ≥ max(k·σ, 0.1 % H) and dip (prominence) ≥ max(0.1 % of the smaller maximum, k·σ); dropline at the valley minimum (centre of a flat baseline plateau if baseline-resolved) | 0.1 % |
| **Shoulder** (priority 2) | no valley; on one flank the oriented slope (d1, or −d1 on the trailing flank) has two maxima separated by a slope minimum (d2 changes sign twice). Depth of the slope dip ≥ 5 % of the smaller slope maximum and ≥ k·σ(d1); secondary slope maximum ≥ 0.5 % of the flank's maximum slope. Dropline at the slope minimum (point of minimum \|slope\|, d2 = 0) | 5 % |
| **Non-integrable** (priority 3) | otherwise. The reason is reported, and no result is forced | – |
| Integration limits | from the outermost component, walk outward until the smoothed signal < max(k·σ, 0.01 % H) | 0.01 % |
| Areas | trapezoidal rule with exact linear interpolation at the fractional dropline | – |

The dropline is never placed by any other rule (for example halfway between the maxima).

## 6. Area accounting and bias

With integration start `ts`, dropline `td` and end `te`:

```
lost₁   = ∫td→te p1   (P1 signal assigned to P2)  = gained₂
gained₁ = ∫ts→td p2   (P2 signal assigned to P1)  = lost₂
I1 = T1 − lost₁ + gained₁ − outside₁ + residual₁        (exact identity)
bias_k = theoretical %_k − integrated %_k   (percentage points; > 0 = underestimated)
```

* Integrated % values are normalised to the integrated total, so `bias₂ = −bias₁`.
* The bias is split into the **net transfer** part, `100·(lost₁ − gained₁)/(T1+T2)`, and an
  "other" part (truncation, baseline estimation, noise, normalisation).
* **Absolute** areas (mAU·min) and **normalised %** areas are always labelled separately.

## 7. Monte Carlo

* 1,000,000 chromatograms. Peak 1 area U(0, 100) %; peak 2 = 100 − peak 1; Rs U(0.8, 2.0);
  As₁ = 1.0; As₂ ∈ {0.7, …, 1.4} equiprobable.
* FWHM 0.1 min for both peaks, 40 points/FWHM, noise-free, flat baseline. All of these can be
  changed in the UI or the CLI.
* Random seed **20261211** (`numpy.random.default_rng`, PCG64). All inputs are drawn up front,
  so the results do not depend on the batch size.
* Processed in batches of 5,000. Signals are discarded after each batch, and only the
  per-simulation results are written (CSV, appended batch by batch).
* Output files:
  * `mc_successful.csv` and `mc_rejected.csv`;
  * `mc_summary.csv`, `mc_by_resolution.csv` and `mc_by_symmetry.csv`;
  * `mc_config.json`;
  * `mc_traceability_report.txt`, which records versions, seed, design, model, thresholds,
    consistency checks, summaries and SHA-256 checksums.
* Performance (reference machine, 4 cores): 1,000,000 chromatograms in **≈ 125 s**, peak
  memory ≈ 0.8 GB.

Reference run, from `mc_results/run_reference_n1000000_seed20261211/mc_traceability_report.txt`:

| | Value |
|---|---|
| Integration success | 99.17 % (valley 97.06 %, shoulder 2.11 %, non-integrable 0.83 %) |
| Mean \|P1 bias\|, all integrated | 0.377 pp (valley 0.322 pp, shoulder 2.92 pp) |
| Mean \|P1 bias\| at Rs 0.8–0.9 vs 1.9–2.0 | 2.04 pp vs 0.004 pp |
| Gain/loss identity residual | 1.4 × 10⁻¹⁴ mAU·min |
| Actual vs nominal Rs (2,000 sampled) | max deviation 1.9 × 10⁻⁶ |

The reference run's `mc_successful.csv` is ~200 MB. Delete the folder if you don't need it;
the app works without it, and a new run can be started from the Monte Carlo tab.

## 8. Validation

`python validation.py` runs the cases from section 14 of the specification:

* clearly separated peaks;
* a distinct valley;
* a shoulder without a valley;
* indistinguishable peaks;
* strongly unequal areas;
* different widths;
* As₂ 0.7–1.4;
* Rs 0.6–3.0;
* fixed retention times, a baseline offset, and noise replicates.

For each case it checks the following, as independently of the implementation as possible:

* generated areas against closed-form erf integrals;
* actual vs nominal Rs (half-height and tangent);
* the dropline position, against `scipy.signal.find_peaks` for valleys and an independent
  `np.gradient` for shoulders;
* integrated areas against exact erf integrals;
* the bias sign convention, and bias₁ = −bias₂;
* area lost by P1 = area gained by P2;
* that the Monte Carlo batch engine and the interactive engine give identical results.

The current status is **255/255 checks passed** (`validation_report.txt`).

## 9. Assumptions and limitations

* Bi-Gaussian peaks are a convenient analytical model; real tailing often follows an
  exponentially modified Gaussian. A new shape can be added in `chromatogram_engine.py`: add a
  profile function and use it in `PeakSpec.profile` / `generate_batch`.
* Flat baseline, linear detector, white Gaussian noise, no drift. The integrator is a
  documented, simplified rule set, not a replica of any commercial chromatography data system.
* With noise, the integration-limit threshold (k·σ) truncates the peak tails. The waterfall
  shows this as "outside limits".
* The two-component assumption is built into the integrator (at most one dropline).

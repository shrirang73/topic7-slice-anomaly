# Project reference: quickest detection of QoS violations across 5G network slices

*Self-contained briefing on the project as of December 2026. It is written so that a person or another LLM can pick the project up without the conversation that produced it. Every number below comes from a notebook in the repository. Items marked **unverified** or **open** have not been established.*

---

## 0. How to use this document (instructions for an LLM reading it)

- **Treat the numbers here as results from simulation**, not as facts about real 5G networks. Most come from our own simulator; notebooks 22–24 use independent data (emulated and simulated) and an independent simulator. Nothing comes from a real network yet.
- **Do not invent papers, results or APIs.** Section 12 lists the references and how far each was checked. If you need something not listed, say so rather than guessing.
- **The project has corrected itself twice. Use the corrected claims (Sections 7 and 9), not the earlier ones:**
  1. the "heavy-tail cancellation" explanation was refuted;
  2. the "zero-frequency rule predicts the gain" claim was refined to a finite-ARL version.
- **The owner (Shrirang Bhale, Math + EEE, BITS Pilani Goa) wants:**
  - explanations linked to signals and systems, probability and detection theory;
  - maths checked numerically;
  - small runnable steps and reproducibility;
  - to be asked before big design decisions.

---

## 1. The project at a glance

- **Context:** an independent simulation study of real-time QoS deviation and anomaly detection across 5G network slices, started in October 2026 and still in progress.
- **Constraints:**
  - laptop only, no hardware (no SDR, no testbed), Windows 11, Python;
  - executability matters more than ambition.
- **Goals:**
  1. an executable project;
  2. new findings about when joint monitoring of slices helps (novelty must be checked, not assumed).
- **Working title:** *Quickest detection of QoS violations in 5G network slices with shared resources.*
- **Core idea in one paragraph.**
  - Network slices (eMBB, URLLC, mMTC) are virtual lanes sharing one physical resource pool, which behaves like weighted fair queueing (generalised processor sharing).
  - So the slices' KPIs are correlated, and a fault in one slice can affect the others.
  - Most anomaly detection watches each KPI separately.
  - We ask when a *coupled* detector, which models the cross-slice correlation, detects faults faster at the *same* false-alarm rate, and why.
- **Headline finding so far.**
  - The useful coupling between slices lives at **low frequency**: slices share slow noise from traffic bursts and capacity drift.
  - A detector that whitens the slices *jointly* (a vector autoregression) and runs a CUSUM on the result detects small slice-local faults **6–33× faster** than per-slice CUSUM in every simulated setting with shared slow noise.
  - Instantaneous correlation, the usual way to reason about coupling, underestimates this by about an order of magnitude.
  - The size of the gain is predicted by detection theory: zero-frequency information rates converted into delays at the operating false-alarm rate.
  - A pre-registered experiment confirmed that the gain grows with the false-alarm interval as predicted.
  - A simpler detector does the same: the *pair*, Hawkins' regression adjustment combined with per-slice CUSUMs, is 5.8–34× faster in the same cases (notebook 32) and 7.6–27× on new seeds (notebook 33).
  - Independent checks (notebooks 22–24) show that this needs a slow driver common to the slices.
    - With hard partitioning the slices share no slow noise.
    - With one shared scheduler and users that fade independently, they share little.
    - Where a work-conserving scheduler passes a busy but unsaturated slice's spare capacity to the others, they share a lot. The long-delay limit of the gain is then 4–5 in an independent simulator, against 15–24 in ours.
  - Known shifts added to that simulator's recorded noise (notebook 25, pre-registered, 3 of 5 hold): the matched joint detector is 2–13× faster exactly where the slices share slow noise, and about 1× elsewhere. But the finite-ARL rule, fed with a 5-s long-run estimate, underestimates the size there (up to 4×), and the practical VAR bank is often slower than per-slice CUSUMs for short shifts where there is no coupling.

---

## 2. Background maths (what the reader needs)

### 2.1 Quickest change detection and CUSUM

- **The problem.** A stream $x_1, x_2, \dots$ changes distribution at an unknown time $\nu$. Raise an alarm as soon as possible after $\nu$, with few false alarms.
- **CUSUM** (Page): $W_n = \max(0, W_{n-1} + \ell_n)$, where $\ell_n$ is the log-likelihood ratio of post-change vs pre-change, or a stand-in such as $z_n - k$. Alarm when $W_n \ge h$.
  - For a Gaussian mean shift $\mu$ in unit-variance noise, the matched choice is $k = \mu/2$.
- **The false-alarm metric is the ARL (average run length) to false alarm.** We report it in 100 ms windows; ARL 1000 windows = 100 s.
  - We calibrate thresholds by **simulation** on fault-free runs, with restarts after each alarm, because asymptotic formulas are badly off on real-looking KPIs.
- **The delay metric is the conditional delay:** the mean over runs with no false alarm before the change. A miss counts as the horizon (30 s or 60 s).
- **First-order theory:** delay ≈ log(ARL)/KL, where KL is the information per sample.
- **Siegmund's approximation** gives the ARL and delay of a CUSUM with $N(D,1)$ increments, $E[T] \approx (e^{-2Db} + 2Db - 1)/(2D^2)$ with $b = h + 1.166$. It was checked against Monte Carlo in notebook 01, and we use it for finite-ARL predictions.

### 2.2 The coupled-detector gain

- **Setting:** a sustained mean shift $d$ across slices, with noise covariance $S$.
- **Rates:** the coupled detector's information rate is $\tfrac12 d^\top S^{-1} d$; the best single slice's is $\max_j \tfrac12 d_j^2/S_{jj}$.
- **Asymptotic (long-delay) gain:**
  $$G = \frac{d^\top S^{-1} d}{\max_j d_j^2/S_{jj}}.$$
- **Fault in slice $j$ alone:** $G = S_{jj}(S^{-1})_{jj} = 1/(1-R_j^2)$, where $R_j^2$ is the squared multiple correlation of slice $j$ with the others.
- **Signals intuition:** the other slices act like the reference input of an adaptive noise canceller. Coupling helps only if the fault is *not* in the shared part of the noise.
  - A fault that moves the slices the way normal noise does gains nothing (gain exactly 1).
  - A fault that moves them in opposite directions gains the most.
- **2-slice example** (unit variance, correlation ρ):

  | shift (slice 1, slice 2) | ρ = 0.6 | ρ = 0.9 |
  |---|---|---|
  | (1, 0) | 1.56 | 5.26 |
  | (1, ρ) | 1.00 | 1.00 |
  | (1, 1) | 1.25 | 1.05 |
  | (1, −ρ) | 3.25 | 18.05 |

### 2.3 Autocorrelation, whitening and the zero-frequency (long-run) covariance

- **CUSUM theory assumes independent samples,** but queue latencies have lag-1 autocorrelation 0.6–0.8.
  - We whiten each stream with an AR(1) prediction-error filter (`StreamModel`), giving $z$.
  - That is the prewhitening step before a matched filter in coloured noise.
- **For a sustained (DC) fault the relevant noise covariance is the long-run covariance.** It is not the instantaneous one:
  $$\Sigma_{LR} = \sum_{\ell} \operatorname{Cov}(z_t, z_{t-\ell}) = 2\pi \times \text{cross-spectral density at frequency } 0,$$
  estimated with Bartlett weights over $L$ lags (`long_run_cov`). Equivalently, $\Sigma_{LR}$ with $L = n-1$ lags is $n$ times the covariance of $n$-window averages.
- **The zero-frequency gain** for a fault in slice $j$ alone is $1/(1-R^2_{j,\mathrm{DC}})$, where $R^2_{\mathrm{DC}}$ is the squared multiple *coherence* at frequency zero.
- **Joint whitening with a vector autoregression**, $x_t = \sum_\ell A_\ell x_{t-\ell} + e_t$ (`VARModel`):
  - a step shift $\mu$ appears in the innovations as $A(1)\mu$, with $A(1) = I - \sum_\ell A_\ell$;
  - since $\Sigma_{LR} = A(1)^{-1}\Sigma_e A(1)^{-\top}$, a CUSUM on the innovations has the same long-run rate as the $\Sigma_{LR}$ matched filter, with white increments;
  - per-slice whitening, however rich, cannot change a single stream's long-run rate $\mu_j^2/\Sigma_{LR,jj}$ (invariance under invertible filtering). Only the other slices can remove shared slow noise.
- **Proved and checked numerically** (`slicead.theory`, `tests/test_theory.py`; full derivations in [theory.md](theory.md)):
  - for a Gaussian linear process, a sustained shift $d$ carries $\tfrac12 d^\top\Sigma_{LR}^{-1}d$ of information per window. For a VAR this holds exactly for every window after the first $p$. One stream alone carries $d_j^2/(2\Sigma_{LR,jj})$;
  - their ratio, $G_{\mathrm{DC}}$, is at least 1, with equality only for a fault that moves the slices the way their shared slow noise does;
  - with Siegmund's approximation, the finite-ARL gain $G_{\mathrm{fin}}$ lies strictly between 1 and $G_{\mathrm{DC}}$, rises with the ARL, and approaches $G_{\mathrm{DC}}$ only logarithmically: each predicted delay is about $(\log(\mathrm{ARL}\cdot\mathrm{KL}) - 1)/\mathrm{KL}$;
  - `zero_frequency_gain`, `matched_cusum_delay` and `finite_arl_gain` implement these formulas, and the last reproduces notebook 13's $G_{\mathrm{fin}}$;
  - a detector that sees only a fixed linear map $Bx$ of the KPIs (for PCA's residual, $B = V^\top$ with $V$ the residual axes) has rate $\tfrac12 (Bd)^\top(B\Sigma_{LR}B^\top)^{-1}Bd = \cos^2\theta$ times the joint rate, never more (`projected_rate`). This bounds rates, i.e. long delays; notebook 20 shows that it does not order detectors when delays are a few windows.

---

## 3. The simulator (`src/slicead/sim/`)

- **Model:**
  - slotted numpy model: 1 ms slots, KPIs per 100 ms window;
  - all runs are advanced together as arrays, and results are reproducible from a seed.
- **Resource sharing:** one server with work-conserving weighted water-filling (GPS per slot). Capacity follows an AR(1) fluctuation around nominal, standing for radio conditions.
- **Traffic:**
  - eMBB: on-off (Markov-modulated Poisson);
  - URLLC and mMTC: Poisson.
- **Losses:** tail-drop buffers (sized in ms of guaranteed rate) plus radio loss.
- **Delay:** exact fluid FIFO delay from the cumulative arrival and service curves (network-calculus style).
- **KPIs per slice:** throughput, latency, jitter, loss. Notebooks 06 onward also have a cell-level utilisation (like PRB utilisation).
- **Default scenario** (`configs/sim_default.yaml`):
  - 100 Mbit/s capacity (±10% AR(1) variation, 500 ms correlation time);
  - weights eMBB 0.5, URLLC 0.3, mMTC 0.2;
  - eMBB on-off 96/12 Mbit/s (200 ms on, 300 ms off); URLLC 2 Mbit/s; mMTC 8 Mbit/s;
  - offered load 56%.
  - All values are illustrative assumptions, not measurements.
- **Five settings** used in notebooks 11–13 (`configs/sim_*.yaml`):

  | setting | change from default | load |
  |---|---|---|
  | default | – | 56% |
  | high_load | bigger eMBB bursts (120/24 Mbit/s) | 72% |
  | new_mix | weights 0.3/0.3/0.4, 2× URLLC and mMTC traffic, slow eMBB bursts (1 s on, 1.5 s off) | 70% |
  | light_load | small eMBB bursts, 5% capacity variation | 38% |
  | control | constant capacity, Poisson eMBB: **no shared slow noise** | 38% |

- **Fault injection** (`Fault`, `configs/faults.yaml`): a fault multiplies one parameter (capacity, or a slice's traffic, radio loss or scheduling weight), as a step or a ramp. Runs carry labels. There are 7 scenarios:

  | scenario | what | expected type |
  |---|---|---|
  | capacity_drop | capacity ×0.7 | shared |
  | capacity_degradation | capacity ×0.7 as a 60 s ramp | shared |
  | embb_surge | eMBB traffic ×1.3 | shared |
  | urllc_surge | URLLC traffic ×5 | local |
  | mmtc_storm | mMTC traffic ×3 | local/competitive |
  | urllc_loss_burst | URLLC radio loss ×1000 | local (loss only) |
  | urllc_weight_misconfig | URLLC weight ×0.1 | competitive |

  **Magnitude sweep:** factor$^{s}$ for strength $s \in \{0.03, 0.1, 0.25, 0.5, 1\}$. For example, $s = 0.1$ of a ×5 surge is ×1.17.

---

## 4. Evaluation methodology (applies to every result)

- **Equal false-alarm rate.** Every detector is calibrated to the same ARL by simulation on separate fault-free runs (bisection on the threshold, with restarts). Multi-stream detectors use **equalised** per-stream or per-candidate thresholds, so that no single stream eats the false-alarm budget.
- **Delay:** conditional mean delay, with misses counted as the horizon; we also report the detection rate and the median delay.
- **No point-adjusted scoring**, which is known to inflate results (Kim et al., AAAI 2022).
- **Fixed seeds and common random numbers** across detectors; 32 or 64 runs per case.
- **Theory checks** on i.i.d. Gaussian data before trusting simulator results.
- **Pre-registration** where possible: the predictions of notebooks 13, 17, 19, 20, 21 and 22 were written before the runs that test them.

---

## 5. Detectors implemented (`src/slicead/detectors/`)

| detector | what it is |
|---|---|
| `Shewhart` | alarm if any $\lvert z\rvert$ exceeds a threshold |
| `Threshold` | one-sided static threshold on the current value (used for Lakhina's test on the SPE) |
| `EWMA` | exponentially weighted moving average, λ = 0.2 |
| `CUSUM` | two-sided per-stream CUSUM, $k = 0.5$ |
| `CUSUMBank` | bank of coupled CUSUMs, one per candidate direction $d$, increment $z^\top S^{-1}d/\lVert d\rVert - k$ (Healy 1987; Pignatiello & Runger 1990). With $S = \Sigma$ it is the instantaneous bank; with $S = \Sigma_{LR}$ the zero-frequency bank; on VAR innovations with directions $A(1)d$ the VAR bank. `k` is configurable, and `CUSUMBank.matched(shift, Sigma)` gives a CUSUM matched to a known shift. |
| `candidate_directions` | 20 candidates for 3 streams: each slice alone, all together, each pair same-sign and opposite-sign, both signs |
| `MEWMA` | multivariate EWMA (Hotelling $T^2$ of the smoothed vector) |
| `Union` | runs several detectors on their own columns and alarms when any does; jointly calibrated |
| `StreamModel` | per-stream mean, sd, AR(1) fit; `standardize`, `whiten` |
| `VARModel` | per-stream AR(p) (`diagonal=True`) or joint VAR(p), order by BIC; `whiten`, `dc_gain` (= A(1)), `residual_directions` |
| `long_run_cov` | Bartlett estimate of $\Sigma_{LR}$ |
| `PCASubspace` | PCA subspace method (Lakhina et al. 2004, as commonly described): fit on standardised fault-free data, $r$ fixed or the fewest axes explaining a variance share (default 90%), standardised squared prediction error (SPE) of the residual |

Evaluation helpers (`src/slicead/eval/metrics.py`): `arl_with_restarts`, `calibrate_threshold`, `calibrate_per_stream`, `calibrate_bank`, `calibrate_union`, `first_alarms`, `summarize_delays`.

---

## 6. Results, notebook by notebook

All notebooks are in `notebooks/`. Each exports its figures, tables and key numbers to `report/` (Section 10).

### 01 – CUSUM basics (i.i.d. Gaussian)
- Monte Carlo ARL and delay match Siegmund's approximation (for δ ≤ 1).
- The first-order log(ARL)/KL rule overestimates delay by about 1 − log KL; delay ≈ (log(KL·ARL) − 1)/KL.
- Autocorrelated (AR(1)) noise causes far more false alarms than theory predicts. So we whiten first, and calibrate by simulation.

### 02 – Coupled gain, Monte Carlo (2 streams)
- **Measured speed-ups are below the KL ratio.** At ARL 1000, ρ = 0.9:
  - shape (1,0): 3.75× (KL ratio 5.26);
  - shape (1,−ρ): 10.0× (KL ratio 18.05).
  - At ARL 10⁴ the same shapes give 4.15× and 11.9×. This was an early sign of the finite-ARL effect (notebooks 12–13).
- **Wrong shape is dangerous.** A coupled CUSUM tuned for (1,0) is 12.7× *slower* than single-slice CUSUM on (1,1), and 6.4× slower on (1,ρ). Hence a **bank over candidate shapes**.

### 03 – Simulator in normal operation
- **Coupling lives in latency, not throughput.** Cross-slice latency correlation is 0.62–0.89 raw and 0.41–0.72 after AR(1) whitening. Throughput is uncorrelated, because slices below their share deliver what arrives.
- Latency lag-1 autocorrelation is 0.6–0.8, and AR(1) whitening removes most of it.

### 04 – Fault signatures
- **Surges** show mainly in the slice's own throughput. The **loss burst** shows only in URLLC loss. **Capacity faults** move all latencies moderately.
- The **weight misconfiguration** sends URLLC latency up about 38 sd and mMTC latency *down* 2 sd.
- **First-order coupled latency gain** (instantaneous Σ): shared faults 1.03–1.07; one-slice faults 2.0–2.24.

### 05 – Detectors and magnitude sweep (11 KPIs, ARL 100 s)
- **I.i.d. thresholds are badly wrong** (ARL 26 windows instead of 1000), so calibration by simulation is essential.
- **Slice-local faults are easy** (URLLC surge ×1.17 in 0.4 s).
- **Shared capacity faults below about 8% are not detected** (chance level within 30 s is about 26%).
- **The URLLC loss burst is undetected;** it needs a count model.

### 06 – Utilisation KPI (negative result)
- Cell utilisation is load-driven and saturates during eMBB bursts.
- A full 30% capacity drop moves it by only 0.37 sd, so it does not help shared faults.

### 07 – Robust coupled detectors on the simulator (latency, ARL 100 s)
- **A shape-agnostic bank of 20 coupled CUSUMs beats per-slice CUSUM on small slice-local faults:**
  - URLLC surge, s = 0.25: 6.2×;
  - mMTC storm, s = 0.25: 11.6×;
  - weight misconfiguration, s = 0.1: 19× (0.4 s vs 7.5 s).
  - First-order theory predicted only about 2.1–2.2×.
- **The bank equals the oracle** on local faults, so not knowing the shape costs nothing there.
- **Shared faults:** 0.94–0.96×, no gain.
- **Against the full 11-KPI detector:** about 10× faster on the weight misconfiguration (0.4 s vs 4.1 s), a fault that changes no traffic.

### 08 – Combined detector
- **What it is:** per-KPI CUSUM on all 11 KPIs ∪ the coupled latency bank, jointly calibrated. Each part alone gets ARL 2000 windows, then one factor brings the union to 1000.
- **It matches the faster part on every fault** without knowing the fault type: median delay ratio to the better part 1.00, max 1.24.
- **Mean delay over the sweep:** 12.4 s, against 12.6 s for the per-KPI detector and 14.8 s for the bank.

### Demo (`demo/app.py`, Streamlit)
- **What it does:** simulates 60 s of three slices with a user-chosen fault and plays back KPIs and the statistics of three detectors (standard, coupled, combined).
- **Default case** (URLLC weight misconfiguration, s = 0.1, seed 5): coupled alarm 0.3 s after the fault, standard 5.1 s after it (after notebook 14's upgrade).
- **Run it:** `python -m streamlit run demo/app.py --server.address localhost`.

### 09 – Why coupling beats Gaussian theory (mechanism)
- **Heavy-tail cancellation is refuted.** The common mode carries 70% of the variance but is only mildly non-Gaussian (excess kurtosis 0.66). Σ⁻¹ barely thins the URLLC/mMTC tails (kurtosis about 0.3 → 0.2).
- **The excess gain comes from the noise, not the signal.** On the simulator the regression residual is 4.0–12.6× faster. On Gaussian data with the same Σ and the same fault shift it is only 1.5–2.7×.
- **A shuffle test shows the 2× lower threshold comes from memory, not tails.** Shuffling time collapses it to 1.0.
- **The mechanism is low-frequency common-mode cancellation.** The relevant quantity is the coherence at zero frequency: gain 1/(1−R²_DC) ≈ 21–22, against the instantaneous 2.1–2.3.

### 10 – Zero-frequency coupled detectors (default setting, ARL 100 s)
- **Five detectors were compared:**
  - per-slice AR(1) and per-slice AR(p) (BIC p = 3);
  - the bank on Σ and the bank on Σ_LR;
  - the bank on joint VAR(3) innovations.
- **At s = 0.1, gain over per-slice AR(1) (mean delay):**
  - VAR bank **18.6–24.2×** (median-delay gains 16.5–21.3×);
  - Σ_LR bank 13–28×;
  - Σ bank 3.5–19×;
  - **richer per-slice whitening 0.8–1.0× (no help).**
- **Barely visible faults (s = 0.03):** the VAR bank finds 93–100% (weight misconfiguration in 1.6 s on average), against 41–75% for the Σ bank and about 30% per-slice.
- **Shared faults:** no gain; the VAR bank is somewhat worse on a medium capacity drop.
- **Robustness:** the Σ_LR bank is robust to the lag window L = 25–100.

### 11 – Five settings
- **Measured VAR-bank gain at the weakest strength with ≥ 80% per-slice detection:**
  - **control:** 0.94–1.21×, predicted 1.0–2.1, so correctly no gain;
  - **default / high load / new mix:** 14–33×, asymptotic rule 12.5–37 (measured/predicted 0.59–1.53); instantaneous theory 1.3–2.8, eight to fifteen times too low;
  - **light load:** 6.4–10.8×, against a predicted 15–39, which the rule *over-predicts* 2.4–4.8×.
- **Coherence builds up over different time-scales in each setting.** The Σ_LR estimate is ill-conditioned as R²_DC → 1: Bartlett and VAR-implied estimates differ by up to 3× in high load and new mix.

### 12 – Matched detectors: explaining the light-load miss
- **Design:** four *oracle* detectors that know the fault direction: best single slice and VAR innovations, each with fixed k = 0.5 or k matched to the fault size.
- **H1 (fixed reference k) is refuted.** Matching leaves light load over-predicted (measured/predicted 0.23–0.51).
- **Correction of notebook 11.** Matching moves gains in both directions elsewhere, so notebook 11's good agreement in three settings was partly the fixed-k handicap of the per-slice baseline.
- **H2 (short delays) is supported.**
  - Treat each matched detector as a Gaussian CUSUM with signal-to-noise $\mu = \sqrt{2\,\mathrm{KL}}$, using the long-run rates ($d_{j}^2/(2\Sigma_{LR,jj})$ for the slice; $\lVert\delta\rVert^2/2$ for the white VAR innovations).
  - Predict each delay with Siegmund at the actual ARL ($G_{\text{fin}}$ = ratio of predicted delays).
  - $G_{\text{fin}}$ is within ×2 of the measured gain in **30/30** cases (median 0.83), against 20/30 for the asymptotic ratio. In coupled settings without floor cases: 16/16 vs 9/16.

### 13 – ARL sweep (pre-registered test of H2)
- **Setup:** matched oracle detectors at ARL 100, 1000 and 10 000 windows, five settings, 23 usable cases.
- **Predictions written before the run, with outcomes:**
  - **P1 (gain rises with ARL in coupled settings): holds,** 17/17 cases; median ×2.64 from ARL 100 to 10 000 (predicted ×2.12).
  - **P2 (G_fin within ×2 at every ARL): holds at ARL 1000 and 10 000** (23/23). **At ARL 100, 21/23;** the two misses are high-load cases.
  - **P3 (control stays flat): holds,** 0.97–1.09 for single-slice faults and 1.4–2.0 for the two-slice weight misconfiguration (whose no-coupling value is about 2).
- **The asymptotic ratio becomes accurate only for long delays:** median measured/G_DC is 0.35, 0.65 and 0.92 at the three ARLs.
- **Open:** at ARL 10 000 the gain is 0.84 of the Bartlett limit but 0.46 of the VAR-implied one, and still rising, so which limit is right is unknown.

### 14 – Combined detector with the VAR bank (the recommended practical detector)
- **What changed:** the combined detector's coupled part is now the bank on jointly VAR-whitened latencies, instead of the instantaneous-Σ bank. It uses the same sweep and seeds as notebook 08, and reproduces notebook 08's detectors exactly.
- **Delay-only fault:** URLLC weight misconfiguration at s = 0.03 goes from 17.4 s to **1.7 s** (found 72% → 100%); at s = 0.1, 0.43 s → 0.33 s.
- **Overall:** mean delay 12.4 s → 11.7 s; faults found within 30 s 71% → 73%.
- **No meaningful loss:** new/old median 1.00 over 27 informative cells. It is slower by more than 10% in only 2 cells, both under a second. Against the better of its two parts: median 1.00, worst 1.14.
- **Hidden gains:** the VAR bank's gains on small surges and storms don't show inside the combination, because the per-KPI part already catches them through throughput.
- **Detection is not diagnosis:** right after a fault, several bank candidates score almost equally, so the winning candidate is not a reliable label. The demo names the symptom from the per-slice whitened latencies (Σ regression residual) instead.
- **The demo now uses this detector.** Default seed 5 is the smallest seed with no false alarm in 60 s; over seeds 0–19 the coupled detector was first in 13/13 clean runs.

### 15 – Bootstrap confidence intervals for the main results
- **Method:** re-runs notebooks 10–12 and 14 with the same seeds, keeping every run (point estimates reproduce them exactly); 95% percentile bootstrap, 2000 resamples of the runs, paired across detectors.
- **Default setting, s = 0.1:**
  - VAR bank 18.6× [13.8, 25.1], 20.3× [14.6, 27.0], 24.2× [18.1, 32.0];
  - Σ bank 3.5× [2.4, 5.5], 4.8× [3.1, 7.6], 18.9× [13.1, 27.7];
  - AR(p) per-slice 0.8–1.0× (intervals within 0.7–1.0).
- **Five settings:**
  - VAR-bank gain 6.4–32.7× in the coupled settings, with the lowest interval bound 3.7×;
  - instantaneous theory below the whole interval in 11 of 12 coupled cases;
  - the asymptotic G_DC inside the interval in 7 of 15 cases;
  - light load: intervals end at or below 14.7 while predictions start at 15.2, so the miss is real.
- **Finite-ARL rule (30 oracle cases):**
  - median relative interval width 58%;
  - the whole interval within ×2 of G_fin in 21 of 30 (G_DC: 14 of 30);
  - G_fin inside the interval in only 14 of 30, mostly over-predicting.
  - **So it is an approximate rule, not a precise law.**
- **Combined detector:** weight misconfiguration at s = 0.03: 1.7 s [1.4, 2.2] vs 17.4 s [13.5, 21.4], ×10.1 [7.0, 14.0]; overall mean delay 0.63 s [0.31, 0.94] better.
- **Not covered:** the ARL sweep (notebook 13).

### 16 – Isolation Forest baseline at the same ARL
- **Setup:**
  - IF (200 trees, defaults) trained on fault-free windows of the 11 standardised KPIs: the current window ("point", 11 features) or the last 10 windows ("window", 110 features);
  - the standardised anomaly score is used with a threshold or with a one-sided CUSUM (k = 0.5);
  - all variants calibrated to ARL 1000 windows; the notebook 14 sweep and seeds (reference detectors reproduced exactly).
- **Overall mean delay (35 cells) [95% CI]:**
  - IF threshold, point 20.1 [19.6, 20.5]; IF threshold, window 21.5;
  - IF + CUSUM, point 15.0; IF + CUSUM, window 14.9 [14.5, 15.3];
  - per-KPI CUSUM 12.6; combined (VAR bank) 11.7 [11.4, 12.1].
  - **The best IF is 3.2 s [2.8, 3.7] behind the combined detector.**
  - Faults found: 52 / 42 / 66 / 68 / 70 / 73%.
- **Small slice-local faults:** the combined detector is 16–49× faster than the best IF (e.g. weight misconfiguration at s = 0.1: 0.33 s vs 16.2 s).
- **Shared capacity faults:** comparable. Gradual capacity degradation at s = 0.25: IF finds 48–54% vs 25% (the CI of the difference only just excludes 0; not at s = 0.5). **This is a lead, not a finding;** it may reflect IF's joint-KPI model.
- **Caveats:** IF untuned; the only ML family tested.

### 17 – Where the coherence comes from: a factor model and a pre-registered time-scale sweep
- **Model:** latency $x_j = g_j(f) + \varepsilon_j$.
  - $f$: the observable slow factors (eMBB offered load, capacity, utilisation; 9 nonlinear features);
  - $\varepsilon_j$: approximately independent per-slice noise.
  - **One-factor formula:** $1/(1-R^2_{j,DC}) = (1+s_j)(1+S-s_j)/(1+S)$, with $s_k = P b_k^2/D_k$ and $P$ ≈ Var × 2τ for a slow factor. So the gain grows roughly linearly with the time-scale of the shared noise.
- **Default setting:** $R^2$ 81% (URLLC), 95% (mMTC); residual long-run correlation 0.20; factor-model gain 24.8 / 25.9 vs 29.4 / 30.9 measured (200 Bartlett lags).
- **Sweep:** eMBB burst durations and/or capacity correlation time × m, m = 0.25–4.
  - **P1** (gain rises with m): holds for both and capacity; **fails** for bursts alone (26.6 → 26.1 → 29.4 → 32.1 → 42.5; capacity drift dominates).
  - **P2** (instantaneous gain within ×1.5): **fails**; it *falls* ×2.0 while the zero-frequency gain rises ×11 (per-slice whitening absorbs slow common factors).
  - **P3** (model fitted at m = 1 predicts the others within ±30%): **holds 15/15** (0.84–1.00, over an 11-fold range).
  - **P4** (matched detection gain rises with m): holds; URLLC surge 4.8 → 22.1, weight misconfiguration 9.2 → 41.0; finite-ARL within ×1.5 in 10/10.
  - Log-log slope of gain − 1 vs m (both): 0.87–0.89.
- **Next:** derive $g_j$ from a fluid GPS model; test on independent data.

### 18 – The coupling from first principles: a fluid model of the scheduler
- **Derivation:**
  - **Rate:** in a slot, a busy slice gets $w_j C/W$ ($W$ = total weight of the busy slices).
  - **Delay:** a lightly loaded slice clears each slot's arrivals within the slot, so its window latency is $\ell_j \approx \kappa_j H$, with $\kappa_j = L_j(1+\lambda_j)/(2w_j)$ and $H$ = window mean of $W/C$ (`SimResult.gps_factor`, added for this).
  - **Own noise:** $E[(\kappa_j H)^2](\lambda_j+2)/(n(1+\lambda_j)^2)$.
  - **Gain:** from notebook 17's one-factor formula; one-line form $\approx 1 + n(1+\lambda_U)^2/(\lambda_U+2)\cdot\mathrm{LRV}(H)/E[H]^2$.
  - **Tests:** the two-slice GPS delay formula is checked in `tests/test_sim.py`.
- **Default setting:** slopes / derived κ 1.007 (URLLC), 1.000 (mMTC); predicted gain 31.7 vs 29.4 measured, nothing fitted.
- **19 settings** (time-scale sweeps of nb 17; URLLC traffic ×0.25–4; mMTC ×0.25–0.5), pre-registered:
  - **Q1 slope within ±5%:** mMTC 19/19, URLLC 18/19 (fails at URLLC ×0.25: 1.07).
  - **Q2 noise within ±30%:** mMTC 19/19, URLLC 17/19 (fails at ×0.25, ×0.5).
  - **Q3 gain within ±30%, nothing fitted:** 18/19; ratio 1.05–1.27 elsewhere (systematically high because the noise formula is 13–20% low).
  - **Q4 direction under traffic changes:** 6/6.
- **Scope:** slices busy in most slots. At URLLC ×0.25 (idle half the slots) the derivation's key assumption fails.

### 19 – The coupling predicted from the configuration alone
- **Model** (`src/slicead/theory.py`, tests in `tests/test_theory.py`):
  - **light slices:** busy with probability $1-e^{-\lambda}$, independently in each slot;
  - **eMBB:** busy while ON or backlogged, otherwise only when a packet arrives. By flow balance, its ON-or-backlogged fraction is $p_{\text{on}}k(c)$, with $k(c) = 1 + \frac{r_{\text{on}}-c}{c-r_{\text{off}}}(1-e^{-B/((r_{\text{on}}-c)T_{\text{on}})})$ for $c < r_{\text{on}}$ ($c$: the capacity the light slices leave);
  - **capacity:** a Gaussian AR(1) process, expanded in Hermite polynomials, so H's mean, variance and long-run variance are closed-form sums;
  - **own noise:** notebook 18's formula plus $\frac{4\lambda^2+6\lambda+1}{n\lambda(1+\lambda)^2}\varepsilon$, the within-window variation of $W/C$.
- **Development** (notebook 18's settings, 17 in scope; not a test):
  - long-run variance of H 0.98–1.14, own noise 0.97–1.02, gain from the configuration 0.92–1.14 (median 1.01);
  - without the backlog term the gain is 0.77–0.98 (median 0.89); without the within-window term, 1.11–1.36 (median 1.22);
  - the one-factor step alone (measured H and noise) gives 0.89–1.09.
- **Pre-registered test on 8 new settings:** spread σ 0.05 and 0.15, capacity 90 and 120 Mbit/s, eMBB OFF rate ×2, ON/OFF 100/400 ms, weights 0.6/0.25/0.15, 200-slot windows. Predictions were saved before any of them was simulated.
  - **R1 (H):** mean 0.999–1.002, variance 1.02–1.16, long-run variance 0.97–1.09. Holds.
  - **R2 (own noise within ±10%):** 0.95–1.02. Holds.
  - **R3 (gain within ±20%):** 0.89–1.16. Holds. σ 0.05: 12.7 predicted against 12.5 measured; σ 0.15: 61.8 against 60.3.
  - **R4 (changes from the default):** holds. Two sizes are off: ON/OFF 100/400 (−18% predicted, −6% measured; the error is in the one-factor step) and 90 Mbit/s (+3% predicted, −9% measured; the quasi-static backlog term).
- **Scope:** one ON/OFF heavy slice; light slices busy in most slots; Gaussian AR(1) capacity; simulation only.

### 20 – PCA subspace baseline at the same ARL (pre-registered)
- **Method** (`PCASubspace`, `Threshold`): the PCA subspace method of Lakhina, Crovella and Diot (SIGCOMM 2004), implemented as commonly described; the paper is not yet read in full.
  - PCA is fitted on standardised fault-free data. The first $r$ axes (the fewest explaining 90% of the variance) span the normal subspace; the squared prediction error (SPE) is the squared length of the residual.
  - Two variants: Lakhina's test (a threshold on the SPE, no memory) and a one-sided CUSUM on the standardised SPE ($k = 0.5$).
  - Both are calibrated by simulation to ARL 1000 windows (100 s), like every other detector.
- **Pre-registration:** 12 predictions in `results/20_pca_subspace/preregistered.csv`, written after fitting PCA on fault-free data but before any fault data went through it. **9 of 12 hold.**
- **Part A, three latencies in notebook 11's five settings** (reference detectors reproduce notebook 11 exactly):
  - **PCA finds the coupling mechanism on its own.** Where the slices share slow noise, the residual ($r = 2$) is close to the mMTC − URLLC latency difference, which cancels the shared slow noise.
  - PCA + CUSUM is faster than per-slice CUSUM in 12 of 12 coupled test cases, by a median 18.4× (VAR bank: 18.9×; Lakhina's test: 6.1×).
  - **Failed prediction (A2, high confidence):** PCA beat the VAR bank in 5 of 12 coupled cases. These are exactly the $r = 2$ cases where the fault's per-window SNR² in the residual is at least 8.3 (at most 3.5 where PCA lost), and the delays are a few windows. The share of the long-run information that the residual keeps (0.58–0.92) does not separate the two groups (post hoc). Notebook 21 explains the failure: the bank's search and fixed reference, not its innovations.
  - **The 90% rule chose badly in light load** ($r = 1$): $r = 2$ would have been faster in all three cases. With $r = 0$ (the whole squared length) PCA is slower than per-slice CUSUM in all 12 coupled cases.
  - Control (no shared noise): both variants are slower than per-slice CUSUM.
- **Part B, 11 KPIs, all 7 faults, notebook 16's sweep** (reference detectors reproduce notebook 16 run by run):
  - **Overall mean delay [95% CI]:** PCA + CUSUM 15.7 [15.2, 16.1], PCA test 16.3 [15.8, 16.8]; combined (VAR bank) 11.7, per-KPI CUSUM 12.6, IF + CUSUM (window) 14.9. The combined detector is 4.0 s [3.5, 4.5] faster than the better PCA variant.
  - **Why PCA loses:** the rule keeps $r = 7$ of 11 axes, which include the throughput directions. Only 4.3% (URLLC) and 3.3% (mMTC) of a throughput shift is left in the residual. So PCA misses the start of traffic surges: it is 11.5 s [10.7, 12.3] slower than per-KPI CUSUM on the URLLC surge and mMTC storm.
  - **No choice of $r$ rescues it:** the best $r$ over all cells (picked after seeing the faults) gives 14.7 s. On slice-local faults the delay ranges over 6.5–11.9 s with $r$, and the rule's $r = 7$ gives 9.9 s.
  - **Other failed predictions:** PCA + CUSUM is level with per-KPI CUSUM on the weight misconfiguration (+0.30 s [−0.44, +1.06]; B3). It is 0.78 s [0.28, 1.27] slower than Isolation Forest overall (B5).
  - **Weak holds:** two predictions hold only weakly. On capacity faults the difference (+0.18 s) has an interval that includes zero. B6's best $r$ comes from a nearly flat curve.
  - **Lead, not tested further:** on large eMBB surges ($s \ge 0.5$) PCA is the fastest detector.
- **Caveats:** one implementation from the standard description; a fixed variance rule for $r$; simulation only.

### 21 – Why PCA beat the VAR bank on large faults (pre-registered)
- **Question:** in notebook 20, PCA beat the VAR bank in 5 of 12 coupled test cases, against a high-confidence prediction (A2). Notebook 20 suggested, without testing, that the VAR's innovations keep only part of a level shift.
- **Design:** the same runs as notebooks 11 and 20 (the VAR bank and PCA reproduce notebook 20's delays exactly). Two *oracle* VAR CUSUMs know the fault's measured shift $d$ and are calibrated to the same ARL:
  - *oracle direction, $k = 0.5$*: one candidate in the direction $A(1)d$, with the bank's reference. This removes the bank's search over 20 directions;
  - *matched*: the same direction with $k$ = half the fault's size. This also removes the fixed-reference cost.
- **Pre-registration:** 5 predictions in `results/21_large_faults/preregistered.csv`, written after fault-free VAR fits only. **5 of 5 hold.**
- **Results:**
  - **The innovations reading is wrong.** In the five cases the bank's statistic in the fault's first window is 0.91–1.07 times its sustained value: no spike that fades. These faults move the fast URLLC–mMTC difference, so $A(1)d \approx d$. Innovations are an invertible transform of the levels, so they cannot lose information about a shift.
  - **Search cost.** Each of the bank's 20 candidates needs a threshold of about 8.0, against 5.1 for one CUSUM (Siegmund). The oracle-direction CUSUM is faster than the bank in 12 of 12 cases, and the search accounts for a median 79% (49–106%) of the bank's gap to the matched CUSUM.
  - **Reference cost.** The rest of the gap is the fixed $k = 0.5$, largest for the largest faults (the weight misconfiguration).
  - **A matched VAR CUSUM beats PCA** + CUSUM in all five cases (by 0.04–0.38 windows), and beats or ties Lakhina's test. Siegmund's formula predicts its delay within a factor 0.90–1.42 in 12 of 12 cases.
  - **Why PCA does well here:** with three streams and $r = 2$, PCA's residual is one axis that lies close to these faults, so PCA acts like a single detector already pointed at them, with a statistic that grows with the square of the fault's size.
- **Caveats:** the oracle detectors know the fault and only bound practical detectors; a bank built for large faults (several $k$ per direction, or a likelihood ratio over size) is not tested; simulation only.

### 22 – Do slices in an emulated Open RAN share slow noise? ColO-RAN pilot (pre-registered)
- **Question:** our coupling results all come from our own simulator. Do the slices of an independently built network share slow noise, the condition under which joint monitoring pays off?
- **Data:** the public ColO-RAN dataset (Polese et al., IEEE TMC 2022; GPL-3.0), recorded on the Colosseum emulator with software-defined radios running srsRAN. Fetched with a sparse checkout of commit bd86629 into `data/external/coloran` (not committed; README, "External data").
  - **Network:** 7 base stations, each with 6 static users (2 per slice). eMBB traffic is constant bitrate (4 Mbit/s per user); MTC and URLLC are Poisson (30 and 10 packets/s of 125 B per user).
  - **Slicing is a fixed PRB mask per slice,** so the slices never share radio resources.
  - **Metrics:** per-user values every 250 ms, about 8.7 min per run. There is no latency column; the downlink buffer stands in for it.
  - **Pilot subset:** round-robin scheduling and allocations tr0–tr3 (eMBB 6–24 PRBs, MTC 21–39, URLLC 5), 5 repeat runs each: 140 base-station runs.
- **Data quality** (per slice only, before the predictions):
  - 118 runs have 2 users per slice; 113 are usable, giving 24 (allocation, base station) pairs with at least 3 runs.
  - Users join at different times, and a few drop out and reconnect.
  - eMBB is overloaded in all four allocations: its queue sits at a buffer cap.
  - The MTC and URLLC queues are empty in 97–98% and 71–73% of steps.
  - Analysis window: 2–8 min after the start, which avoids a start-up burst and the wind-down.
- **Pre-registration:** 4 predictions in `results/22_coloran_pilot/preregistered.csv`, written after the per-slice checks but before any statistic combining slices. **3 of 4 hold.**
- **Results:**
  - **No shared slow noise.** For the buffer, rate and CQI of every slice, the median $R^2_{\mathrm{DC}}$ on the other two slices (Bartlett, L = 50 steps; runs pooled per base station) is 0.005–0.030. This is the level of surrogates that combine independent runs (0.006–0.022). So $G_{\mathrm{DC}} \le 1.03$, against about 14–50 for a fault in one slice in the simulator.
  - **Failed prediction (C4, low confidence):** the channel (CQI) shows no shared slow noise either. With static users and every cell's eMBB slice saturated, inter-cell interference barely changes.
  - **Post hoc power check:** a shared AR(1) factor planted in the real series is recovered. True $R^2_{\mathrm{DC}}$ 0.14, 0.33 and 0.71 is estimated at 0.135, 0.338 and 0.711 for CQI, and a little high for the spiky buffers.
- **Meaning:** this is the theory's boundary case. With hard partitioning of radio resources and independent traffic nothing slow is shared, so joint monitoring has nothing to gain. The shared-scheduler mechanism is **not** tested here; notebooks 23 and 24 test it.
- **Caveats:** one pilot subset (all with an overloaded eMBB slice); the buffer stands in for latency; static users; no faults.

### 23 – Does one congested, shared scheduler make slices share slow noise? Tier-2 test (pre-registered)
- **Question:** the ColO-RAN slices never share radio resources. On data we did not generate, do slices that share one scheduler share slow noise?
- **Data:** the public Tier-2 Full dataset (Sebnat et al., Data in Brief 2026; Zenodo, CC-BY-4.0, 10 MB), simulated by another group with ns-3.46 and 5G-LENA. It is unpacked into `data/external/tier2` (not committed; README, "External data"). The notebook checks the 20 files it uses against the dataset's SHA-256 list.
  - **Network:** one cell. URLLC (4 users), eMBB (6) and mMTC (50) share one bandwidth part and one OFDMA QoS scheduler. URLLC has a guaranteed bit rate and is served first; eMBB and mMTC share one non-GBR class.
  - **Metrics:** per-slice delay, jitter, delivered rate, loss and SINR every 100 ms; runs of 60 s, 5 seeds per scenario.
- **Data quality** (per slice only, before the predictions):
  - A generation bug makes the runs labelled T0L1 copies of T1L1, so there are 27 distinct scenarios, not 36.
  - Only one scenario queues: vehicular users, NLOS with shadowing. Elsewhere the delay sits at its floor of 3.5 ms.
  - That scenario has 3 distinct traffic settings: constant bit rate at load 0.7, ON/OFF at 0.7 and ON/OFF at 1.2.
  - Analysis: t ≥ 5 s (15 runs of 550 windows). Each setting's mean path over its 5 seeds, a time profile shared by all its runs, is removed first.
- **Pre-registration:** 5 predictions in `results/23_tier2_coherence/preregistered.csv`, written after the per-slice checks but before any statistic combining slices. **1 of 5 holds.**
- **Results:**
  - **Little shared slow noise in delay and rate.** The median $R^2_{\mathrm{DC}}$ of the delay on the other two slices (Bartlett, L = 50) is 0.087 (URLLC), 0.045 (eMBB) and 0.131 (mMTC). The noise floor comes from 36 surrogates per slice and metric that combine slices from different seeds. Only mMTC is above them, and only just. So $G_{\mathrm{DC}} \le 1.15$ for delay faults. For the rate, $R^2_{\mathrm{DC}} \le 0.05$.
  - **More in the loss and jitter of eMBB and mMTC, which share a QoS class:**
    - loss 0.18 and 0.20 ($G_{\mathrm{DC}} \le 1.25$);
    - jitter 0.46 ($G_{\mathrm{DC}} \approx 1.85$). The jitter's shared part is mostly fast: the instantaneous $R^2$ is almost as large.
  - **The prediction that holds:** the channel (SINR) shares little ($R^2_{\mathrm{DC}} \le 0.07$). We had expected the congested scheduler to pass slow noise between the slices, as in our simulator.
  - **Power check:** a planted shared factor with true $R^2_{\mathrm{DC}}$ 0.20 is estimated at a median of 0.18 for delay.
  - **Post hoc:**
    - The results do not change on a log scale or with L = 25–150.
    - The delay's shared part appears only where eMBB is bursty but not saturated (ON/OFF at load 0.7): 0.21 (eMBB) and 0.26 (mMTC).
    - With constant bit rate, or with eMBB saturated, it is at most 0.13.
- **Meaning:** a shared scheduler does not create shared slow noise by itself; it passes on slow changes.
  - In our simulator, something slow moves every slice at once: a cell-wide capacity drift, and eMBB's bursts passed on by a work-conserving split.
  - In this cell, each user moves and fades on its own, and a saturated slice takes the same share all the time.
- **Caveats:** one cell; 15 runs of 55 s; the mean path is estimated from 5 seeds; no faults; constant bit rate is seen at one load only.

### 24 – Which shared schedulers create shared slow noise? A controlled test in Py5cheSim (pre-registered)
- **Question:** the Tier-2 cell has one scheduler but no slow driver common to the slices. In an independent simulator where we choose the scheduler and the load, when do the slices share slow noise?
- **Simulator:** Py5cheSim (Pereyra, Inglés, Rattaro and Belzarena, CLEI Electronic Journal 2022; GPL-3.0), a 5G RAN slicing simulator in Python and SimPy. We use commit 1b757ffc, unchanged (README, "External data"). `src/slicead/py5che.py` adds three things from outside:
  - a work-conserving inter-slice scheduler (water-filling over queued bytes every 1 ms, the sharing rule of our simulator);
  - per-packet delay logging and per-window KPIs;
  - common random numbers: a given seed gives the same traffic and channels under every scheduler.
- **Cell:** one 20 MHz FR1 cell with 106 PRBs.
  - eMBB: 4 users, 15 kHz subcarriers.
  - URLLC: 4 users, 60 kHz, 4.2 Mbit/s.
  - mMTC: 8 users, 15 kHz, 2.3 Mbit/s.
  - Packet sizes and inter-arrival times are Pareto, and each user's SINR is a random walk.
- **Design** (`configs/py5che_coherence.yaml`, fixed before any run):
  - three inter-slice schedulers: RR (Py5cheSim's fixed equal split, i.e. hard partitioning), RRp (its equal split among the slices with queued packets) and WF (ours);
  - eMBB offered 16, 24 and 32 Mbit/s;
  - 8 seeds per cell, so 72 runs of 610 s, analysed after 10 s (6000 windows of 100 ms per run).
- **Data quality** (per slice only, before the predictions):
  - no failed transport blocks, no unaccounted packets, at most 106 PRBs in use, and the same traffic under every scheduler;
  - eMBB loses 12/25/37% of its packets under RR, 10/22/34% under RRp and 0.02/5.6/10.4% under WF (at 16/24/32 Mbit/s).
- **Method:** as in notebook 23.
  - $R^2_{\mathrm{DC}}$ uses Bartlett's estimator with L = 50, with the 8 runs of a cell pooled as mean-removed segments.
  - Each cell has 42 surrogates that combine slices from different seeds, and a family-wise noise-floor test.
  - Two families: a slice's delay on the other slices' delays, and on their delay, PRBs and delivered bytes.
- **Pre-registration:** 2 controls and 6 predictions in `results/24_py5che_coherence/preregistered.csv`, written after the per-slice checks but before any statistic combining slices, with a SHA-256 hash. **6 of 8 hold.**
- **Results:**
  - **The controls hold.** Offered traffic and SINR are at the noise floor, and the PRBs are tied under WF and RRp.
  - **Fixed split (RR):** the delays share nothing ($R^2_{\mathrm{DC}} \le 0.06$), as in ColO-RAN.
  - **WF at 16 Mbit/s, eMBB busy but not saturated:** the other slices explain 0.74 of URLLC's and 0.77 of mMTC's slow delay noise, against a surrogate 95th percentile of 0.10. So $G_{\mathrm{DC}}$ = 3.9 and 4.4. The small slices take the PRBs that eMBB leaves over, and these follow eMBB's slowly drifting backlog.
  - **WF at 24 and 32 Mbit/s:** 0.24–0.32, within the surrogates' range (95th percentiles 0.31–0.39).
  - **Failed (P2):** under RRp the other slices' PRBs mirror a slice's own allocation. So they explain 0.47–0.66 of mMTC's slow delay noise, while the delays themselves share little (at most 0.11).
  - **Failed (P6):** the coupling at 16 Mbit/s exceeds the bound of 0.75 we had set. An unsaturated, work-conserving split is itself a slow driver common to the slices.
  - **Power check:** a planted shared factor with true $R^2_{\mathrm{DC}}$ 0.20 is estimated at medians of 0.24 (RR), 0.23 (RRp) and 0.33 (WF).
- **Post hoc: a timing artifact in Py5cheSim.**
  - *Cause:* each user moves new packets to its radio bearer every 0.05 ms (`tUdQueue` in `Cell.py`), and SimPy builds these tick times by repeated floating-point addition. The rounding decides whether a packet that arrives just before a slot boundary makes that slot.
  - *When:* between 38.6 and 154.2 s of simulated time it does not (also between 2.4 and 9.6 s, and again from about 617 s). That adds about 0.05 ms to every slice's mean delay, the same in every seed.
  - *Effect:* it raised the noise floor at 24 and 32 Mbit/s and so let P4 pass.
  - *A missed warning:* the per-slice checks had shown it (URLLC's delay fell between the two halves of each run), but it was not followed up before the predictions.
- **Post hoc: without the artifact (after 160 s):**
  - WF at 16 Mbit/s gives 0.79 and 0.80 ($G_{\mathrm{DC}}$ 4.8 and 5.0).
  - At 24 Mbit/s, eMBB and mMTC share a little (0.23, against 0.03–0.05 for the surrogates), so P4 fails there.
  - At 32 Mbit/s nothing is shared (at most 0.01).
  - At 16 Mbit/s, the two small slices track each other (0.79) more closely than eMBB's backlog (0.25–0.29), because the spare PRBs depend on that backlog non-linearly.
- **Meaning:** a shared scheduler creates shared slow noise where one slice's backlog drifts slowly and its spare capacity goes to the others. It does not where the split is fixed, or where that slice is always saturated.
  - With notebooks 22 and 23, this brackets the condition: the coupling gain needs a slow driver common to the slices, and an unsaturated, work-conserving split is one.
  - The long-delay limit here ($G_{\mathrm{DC}}$ 4–5) is smaller than in our simulator (15–24 with the same estimator), which also has a cell-wide capacity drift.
- **Caveats:** one cell; our own scheduler inside someone else's simulator; random-walk channels and Pareto traffic; no faults yet (a separately pre-registered second stage would test detection). Later Py5cheSim runs should analyse only 154.2–617 s.

### 25 – Does joint detection pay off where the slices share slow noise? Known shifts in Py5cheSim (pre-registered)

- **Question:** notebook 24 found shared slow noise in one Py5cheSim cell only (WF at 16 Mbit/s, $G_{\mathrm{DC}}$ about 5). Is joint detection faster there, and only there, and by as much as the finite-ARL rule $G_{\mathrm{fin}}$ (notebooks 12–13) predicts?
- **Data:** notebook 24's 72 fault-free runs, after 160 s (4500 windows of 100 ms per run, inside the artifact-free part). Window mean delays of the three slices.
- **Design** (`configs/py5che_detection.yaml`; library `slicead.eval.injected`, tests in `tests/test_injected.py`):
  - known step shifts added at 14 zero-start onsets per run (windows 100, 350, …, 3350), each followed for 1000 windows; a miss counts as 1000 windows in the mean delay;
  - three directions: URLLC only, mMTC only, and "URLLC with the noise pattern" (the URLLC column of the long-run covariance; $G_{\mathrm{DC}}$ = 1 exactly, a control);
  - three sizes per direction and cell, set so that Siegmund's delay for the best single slice is 30, 100 and 300 windows (3, 10, 30 s) at ARL 1000; 81 cases;
  - whitening: AR($p$) per slice and VAR($p$) over the slices (BIC up to 30; it picks 30, or 20–30 for the VAR). Shifted residuals = fault-free residuals + the whitened step response (whitening is linear and time-invariant);
  - matched pair (oracles): a one-sided CUSUM on the best slice's AR($p$) residual against one on the VAR residuals, each matched to its steady residual shift;
  - practical pair: two-sided per-slice CUSUMs ($k$ = 0.5) on AR($p$) residuals against the VAR bank (20 candidates); equal-share calibration;
  - every threshold gives ARL 1000 windows on the same 8 fault-free runs (primary). The run-to-run level differences (4–22 standard errors) and the poor transfer of thresholds between seed halves made this the primary choice; cross-fitted halves and a pooled baseline are secondary.
- **Pre-registration:** predictions A1–A5 in `results/25_py5che_detection/preregistered.csv` and `preregistered_cases.csv` (with $G_{\mathrm{fin}}$ per case), written on Dec 11, 2026 before any detector ran on shifted data, with SHA-256 hashes. **3 of 5 hold.**
- **Results:**
  - **The gain follows the noise structure (A2 holds).** Under WF at 16 Mbit/s the matched gain is 2.97, 8.05 and 2.20 (URLLC; 3, 10, 30 s) and 3.12, 12.89 and 1.96 (mMTC), all run-bootstrap intervals above 1.5. In the other 8 cells it is 0.88–1.41.
  - **The control holds (A4, matched half).** For the noise-pattern shift the matched gain is 0.83–1.04 everywhere. The practical half of A4 had no eligible case (untested).
  - **A5 holds:** the gain falls from 10 s to 30 s, but far more than $G_{\mathrm{fin}}$ implies.
  - **Failed (A1):** 58 of 60 eligible cases are within ×2 of $G_{\mathrm{fin}}$, but not the two that matter most: WF at 16 Mbit/s with 10-s shifts, at 2.70 and 4.18 times $G_{\mathrm{fin}}$.
  - **Failed (A3):** the practical VAR bank beats per-slice CUSUMs strongly under WF at 16 Mbit/s (9.5 and 13.2 at 3 s), but where there is no coupling it is often slower for short shifts (0.22–1.11, median 0.84; only 2 of 6 eligible cases in 0.8–1.25). Per-slice CUSUMs with $k$ = 0.5 miss most 10-s and 30-s shifts (21–64% found), so those cases do not count.
  - **Secondary:** thresholds set on one half of the seeds give ARLs of 47 windows to no alarm on the other (target 1000). Cross-fitted matched gains are close to the primary ones; a pooled baseline shrinks the WF gains (2.4–4.3) but keeps the pattern.
- **Post hoc (not registered): why $G_{\mathrm{fin}}$ misses.**
  - The calibrated thresholds match Gaussian theory (median ratio 1.0).
  - But each matched detector's information rate under its own fitted model is only 0.15–0.74 (median 0.28) of the registered rate from the 50-lag Bartlett covariance. The AR(30)/VAR models see slow noise beyond 5 s, consistent with $G_{\mathrm{DC}}$ growing with the lag (4.8–5.0 at 50 lags, 5.5–6.0 at 500). At the models' own rates the 10-s WF gain would be 4.8–5.0, and the models' long-run coupling is near 12.
  - A whitened step is a burst: the URLLC residual starts at about 1.1 noise SDs and settles at 0.15–0.25 within tens of windows. Fast detectors (3-s shifts; the joint detector at 10 s) ride on it; slow ones do not. So matched delays are about 0.5× Siegmund at 3 s and about 2× at 10–30 s.
  - The same shape appeared in the synthetic check before registration (measured / $G_{\mathrm{fin}}$ 0.65–0.68 at 3 s, 1.42–1.51 at 10 s).
- **Meaning:** in a simulator we did not write, the coupling gain is real, large and confined to where the slices share slow noise. The finite-ARL rule predicts where it appears but not its size. A useful prediction needs the rates of the detectors' own models and the onset transient. A practical joint detector has a cost where there is no coupling.
- **Caveats:** additive step shifts on real noise, not physical faults (stage 2 part B, notebook 27, will inject those); one cell; 100-s follow-up censors the 30-s cases; the explanation of A1's failure is post hoc.

### 26 – A joint detector that does not lose? The combined detector on Py5cheSim's known shifts (pre-registered)

- **Question:** notebook 25's VAR bank gains strongly where the slices share slow noise but is often slower where they do not. Does notebook 14's combined detector (per-slice CUSUMs ∪ the VAR bank) keep the gain and remove the loss?
- **Design:** notebook 25's primary design and registered shifts. Each part at its stand-alone threshold (equal shares, ARL 1000 windows), then one factor (1.03–1.12) brings the union to ARL 1000. Library: `evaluate_combined` and `combined_detector` in `slicead.eval.injected`. Check: the two parts reproduce notebook 25's 18,144 delays exactly.
- **Pre-registration:** predictions B1–B4 in `results/26_py5che_combined/preregistered.csv`, written on Dec 11, 2026, before the combined detector ran on Py5cheSim data (it had run only on synthetic Gaussian data), with a SHA-256 hash. **2 of 4 hold.**
- **Results:**
  - **B3 holds:** under WF at 16 Mbit/s the combined detector is 8.99 and 12.27× faster than per-slice CUSUMs for 3-s URLLC and mMTC shifts, and 3.23 and 2.30× for 10-s ones (bank alone: 9.53, 13.21, 3.56, 2.78).
  - **B2 holds** on 2 eligible cases (cost 1.10 and 1.21); over all 10-s and 30-s cases the cost is at most 1.21.
  - **Failed (B1):** in 5 of the 16 eligible 3-s cases the combined detector's mean delay is 1.51–2.77 times the faster part's (bound 1.4).
  - **Failed (B4):** where there is no coupling, against per-slice CUSUMs it reaches 0.36–1.04, only 3 of 6 within 0.8–1.25 (bank alone 0.22–0.95).
- **Post hoc (not registered):** the cost is in the tail. Median delays rise by at most 25%, and 1–5 points fewer onsets are found within 100 s. A whitened step is large for 10–20 windows and then settles to a small shift that $k$ = 0.5 hardly sees. A threshold 10% higher (the union's price) lets a few more onsets slip past this burst; each is then found late or never. Example: RR 16 Mbit/s, 3-s URLLC shift, per-slice detector alone: the median goes from 12 to 15 windows, but the share found falls from 98% to 90% and the mean from 50 to 152 windows.
- **Meaning:** the union is not the answer for a recommended detector. Two candidates, tested in notebook 28: choose the detector from the fault-free $G_{\mathrm{DC}}$, known before deployment; or a per-slice part with a smaller $k$ that keeps tracking the settled shift.

### 27 – A corrected delay rule, tested on fresh Py5cheSim seeds (pre-registered)

- **Question:** notebook 25's rule (Siegmund at the Bartlett-50 rate) failed. Does a corrected rule predict matched-CUSUM delays on data it was not built on?
- **Rule:** `transient_delay` in `slicead.eval.injected`. It simulates the matched CUSUM on Gaussian white innovations with the model's residual correlation, plus the exact whitened step response (an innovation-sized burst, then the whitening model's own long-run rate), at the Gaussian-theory threshold `theory.matched_cusum_threshold`. Built after notebook 25 on seeds 1–8 (91% within ×2 there; not a test).
- **Design:** 16 fresh seeds (9–24), cells WF and RR at 16 Mbit/s (`configs/py5che_faults.yaml`, fault-free runs 610 s), notebook 25's primary design and its 9 registered shifts per cell; 36 matched mean delays.
- **Pre-registration:** C1–C4 in `results/27_py5che_rule/preregistered.csv`, written on Dec 11, 2026, before the fresh runs, with a SHA-256 hash (registered together with notebook 28's). The code was dry-run on seeds 9–10 after registration to catch bugs; nothing was changed. **3 of 4 hold.**
- **Results:**
  - **C1 holds:** all 36 matched mean delays are within ×2 of the corrected rule (1.00–1.78, median 1.41).
  - **C2 holds:** 17 of 36 (47%) within ×2 of the registered rule (0.28–5.12).
  - **C3 holds:** the WF joint-over-single gain is within ×1.5 of the rule's in all 6 cases (measured/predicted 0.85–1.04).
  - **Failed (C4):** I predicted that thresholds set on seeds 1–8 would carry over badly (at most 3 of 6 pairs within ×2 of ARL 1000). 4 of 6 did. WF: 935, 1532, 533. RR: per-slice AR(p) 147, bank 138, AR(1) 526.
- **Post hoc (not registered):**
  - The rule is optimistic: every measured delay is at least the prediction, with median ratios of 1.0–1.3 in WF and 1.5–1.8 in RR.
  - The fresh seeds differ from seeds 1–8 through a few seeds. Under WF, seeds 9, 18 and 20 have long eMBB congestion episodes (mean eMBB delay 12–35 ms; most seeds 2–5 ms), so the fresh mean eMBB delay is 7.3 ms (old: 4.5) and the fresh fault-free G_DC is 2.8–2.9 (old: 4.8–5.0).
- **Meaning:** the corrected rule is usable as a lower bound on the matched delay that is usually within ×2, and it predicts the coupled gain. Thresholds need calibration data that cover the seed-to-seed regimes.

### 28 – Physical faults inside Py5cheSim (pre-registered)

- **Question:** what happens when a fault is physical, injected inside the simulator rather than added to its output? Does the coupled gain survive, and does choosing the detector from fault-free G_DC work?
- **Faults** (`faults` in a Py5cheSim run spec; `slicead.py5che`):
  - `sinr`: subtract dB from one slice's UEs' link quality;
  - `capacity`: cut the total PRBs by a fraction;
  - `weight`: WF only.
  - Applied by a SimPy process at a set time. It draws no random numbers, so each faulty run equals its fault-free run before the fault (checked for every run).
  - Py5cheSim itself is unchanged.
- **Design:**
  - URLLC SINR −0.5, −1 or −2 dB, or capacity −10% or −20%, at 200 s.
  - 16 seeds (9–24), WF and RR at 16 Mbit/s; faulty runs end at 300 s; 192 runs (`configs/py5che_faults.yaml`).
  - Detectors fitted on the cell's 16 fault-free runs (`slicead.eval.faults`): per-slice AR(p) with k = 0.5 and k = 0.25, the VAR bank, the combined detector, and matched single and joint detectors tuned to the mean whitened signature over seeds. ARL 1000 windows, 1000-window horizon.
  - The sizes were chosen from two one-seed pilots (seed 25).
- **Pre-registration:** P1–P7 in `results/28_py5che_faults/preregistered.csv`, written on Dec 11, 2026, before the batch, with a SHA-256 hash. The code was dry-run on seeds 9–10 after registration; nothing was changed. **3 of 7 hold (P2 only in part); 3 fail; P3 could not be tested.**
- **Results:**
  - **The scheduler shapes the fault.** Under WF a URLLC SINR loss shows mainly as eMBB delay (URLLC moves by 0.02–0.09 ms). Under RR it stays in URLLC.
  - **Discrete capacity effects under RR.** −10% and −20% give identical runs: each slice drops from 35 PRBs to 31 or 28, which both round to 7 four-PRB resource-block groups instead of 8.
  - **P2, matched part only:** matched joint is 2.17× (95% interval 1.29–4.50) and 2.20× (1.70–2.80) faster than the best matched single under WF at 1 and 2 dB. The practical part was not eligible: the faster practical detector found 31% and 88% of onsets. Read anyway, the practical gains are 0.97 and 0.93.
  - **P5 holds:** the G_DC-chosen detector (bank in WF, per-slice in RR) was the faster of the two in all 3 eligible cases.
  - **P7 holds as a tie:** k = 0.25 and k = 0.5 each find ≥ 90% in 3 of 10 cases.
  - **Failed (P1):** WF/RR best matched delay is 1.29 at 1 dB (bound ≥ 3), and 0.04 at 2 dB, where RR's matched detector breaks.
  - **Failed (P4):** at WF −20% capacity the bank is 2.08× faster than per-slice (interval 0.88–8.40; bound ≤ 1.25).
  - **Failed (P6):** the rule with the mean signature is within ×2 for 7 of 24 matched single delays (median ratio 4.0; all ≥ 1).
  - **P3 could not be tested:** no RR SINR case was eligible. Read anyway, the gains are 1.04–1.12.
  - **Small SINR faults are hard:** at 0.5–1 dB the practical detectors find 19–38% of onsets within 100 s (k = 0.25: up to 50%). *Corrected by notebook 32: that is the false-alarm level at this ARL, so the practical detectors do no better than chance on these faults.* Capacity faults are found quickly: in the first window under RR, and in 4.5–15 s under WF.
- **Post hoc (not registered):**
  - Fault effects are very uneven across seeds. At RR −2 dB, URLLC's settled delay rises by 155 ms in one seed (18) and by 0.04–0.17 ms in the other 15. At RR capacity, three seeds (18, 20, 23) collapse by about 160 ms. Under WF SINR faults, eMBB moves by 19–36 ms in seed 18 against 0.06–0.50 ms in the median seed. Capacity under WF is the exception (11 and 15 of 16 seeds above 10 ms).
  - The mean signature is therefore dominated by a few seeds. The matched detector is tuned to a shift of about 60σ, its calibration degenerates (threshold ≈ 0), and it misses the ordinary seeds.
- **Meaning:**
  - Physical faults are harder than added shifts.
  - A matched-to-mean oracle is not an upper bound for them; a per-seed or median-signature oracle must be designed and registered before use.
  - Choosing the detector from fault-free G_DC is supported.
  - The detection limit for small SINR faults with 100-ms delay windows is a result in itself.

### 29 – Two classical shared-noise charts against the VAR bank (pre-registered)

- **Question:** do simple quality-control charts that remove noise shared by parallel streams do as well as the VAR bank at the same ARL?
- **Charts** (`slicead.detectors.adjusted.AdjustedStreams`; evaluation in `slicead.eval.adjusted`):
  - **MS** (multiple-stream; Mortell & Runger 1995, Epprecht et al. 2011): each standardised slice minus the mean of all slices;
  - **RA** (regression adjustment; Hawkins 1991, 1993): each standardised slice minus its best linear prediction from the other slices at the same instant, weights learned on fault-free data;
  - each series is whitened by its own AR(p), then two-sided CUSUMs (k = 0.5, equal shares, ARL 1000 windows). AR orders must be chosen per series: the MS series sum to zero, so a joint BIC (log determinant) is meaningless.
- **Data:** nothing new simulated. Notebook 25's 81 and notebook 27's 18 shifted cases, notebook 20's 15 cases, and notebook 28's physical faults (exploratory). The per-slice and bank delays reproduce the saved ones exactly.
- **Pre-registration:** M1–M6 in `results/29_shared_noise_baselines/preregistered.csv`, Dec 13, 2026, SHA-256 hashed before either chart ran on a shift or fault. **6 of 6 hold.** Not blind: the noise and the other detectors' results on these runs were known.
- **Results** (delays in windows of 0.1 s):
  - **RA matches the bank in Py5cheSim's WF L16 (M2):** 5.0–5.9 against 5.5–6.8 for 3-s shifts in one slice (ratio 0.87–0.92; all four intervals below 1).
  - **RA matches it on our simulator (M4):** 0.90–1.07 times the bank's delay in 12 coupled cases; gains over per-slice 6.5–34×.
  - **RA avoids the bank's loss without coupling (M5):** 0.77–1.05 times per-slice's delay in the 7 eligible cases of 18; 0.18–0.85 times the bank's in 13 eligible cases.
  - **MS is weaker (M1, M3):** always slower than the bank in the coupled cases (1.3–26× at WF L16); 5.0–19× faster than per-slice on our simulator, but slower than per-slice at WF L16 on seeds 9–24. It needs every slice to follow the shared noise about equally. The memoryless version misses most shifts.
  - **RA's blind spot (M6):** a fault with the shared noise's own pattern is found 8.5 and 22× later than by per-slice.
  - **Not uniformly better than the bank:** 1.40× slower for a 10-s URLLC shift at WF L16 (seeds 1–8).
  - **Physical faults:** RA behaves like the bank; SINR losses of 0.5–1 dB are still found in only 25–44% of onsets (the false-alarm level, see notebook 32).
- **Post hoc:** RA's thresholds from seeds 1–8 give an ARL of 742 (WF) and 147 (RR) on seeds 9–24, no better than the others.
- **Meaning:** the gain comes from using the other slices as a reference for shared noise, not from the VAR bank in particular. RA is the simple practical candidate, to be confirmed on fresh seeds. "Instantaneous correlation is not enough" holds for predicting the size of the gain, not for building the detector.

### 30 – The regression-adjusted chart on fresh seeds and new loads (pre-registered)

- **Question:** do RA and its pair with per-slice CUSUMs hold up on runs nobody had looked at, and does coupling measured without faults tell at new loads whether joint monitoring pays?
- **The pair** (`slicead.eval.confirm.pair_detector`): alarm when RA or the per-slice CUSUMs do. Each part is divided by its stand-alone threshold, then one factor brings the pair to ARL 1000. It was chosen on seeds 1–24.
- **Data:** 64 fault-free Py5cheSim runs of 610 s, seeds 26–41 (`configs/py5che_confirm.yaml`): WF and RR at 16 Mbit/s, and WF at 12 and 20 Mbit/s (new loads). Three shift patterns × three sizes, 14 onsets per run. Models and thresholds come from the same 16 runs.
- **Pre-registration:** F1–F6 in `results/30_ra_confirmation/preregistered.csv`, Dec 13, 2026, SHA-256 hashed before the runs existed. The analysis was written and dry-run on old seeds before the batch finished. **4 hold, 1 fails, 1 is untested.**
- **Results:**
  - **F1, F2 hold:** for a shift in one slice at WF 16 Mbit/s, RA takes 0.85–0.89 and the pair 0.92–0.97 times the bank's delay; the pair takes 0.19–0.73 times per-slice's.
  - **F3 fails:** for a shift that looks like the shared noise, the pair takes 1.56 times per-slice's delay at the smallest size (limit 1.35; 95% interval 1.08–2.58) and 1.08–1.10 times at the larger ones. RA alone takes 1.7–12.6 times.
  - **F4 holds, at its minimum (4 of 5 eligible cases):** under RR the pair takes 0.85–1.00 times per-slice's delay. In one case the bank is faster (1.23).
  - **F5 is untested:** G was 1.93 (12 Mbit/s) and 1.60 (20 Mbit/s), between the registered limits of 1.3 and 2.
  - **F6 holds:** frozen models and thresholds from seeds 1–24 give the pair an ARL of 576 (WF) and 1500 (RR).
- **Post hoc:**
  - G is hard to measure: with 16 runs of 450 s its 95% interval is 1.1–2.9 at 20 Mbit/s and 1.7–3.5 at 12 Mbit/s. WF at 20 Mbit/s is a mixture: URLLC and mMTC move together in 3 of 16 runs (correlation 0.39–0.76) and not in the other 13 (at most 0.12), so one G describes neither regime.
  - The pair was 3.9–10.9× faster than per-slice at both new loads at the smallest size. This is an observation, not a confirmed prediction. At 20 Mbit/s it also took 1.58 times the bank's delay in one case.
  - F3 fails because of rare slow detections (6 of 224 onsets over 100 windows, against 4; medians 9 and 8).
- **Meaning:** recommend the pair as the practical detector (a judgement made after the results: the design had no rule for "only F3 fails"). Whether fault-free G decides at new loads is still open (notebook 31 asks again).

### 31 – Can fault-free data forecast when joint monitoring pays? (pre-registered)

- **Question:** notebook 30's F5 again, without a band where nothing is predicted: forecast the gain itself from fault-free runs, then check it on other runs.
- **Gain** = mean delay of per-slice CUSUMs / that of the pair (RA + per-slice). **Score** = its geometric mean over a shift in URLLC only and mMTC only, at 2 and 2.5 times the base size. *Pays* = at least 1.15.
- **Data:** 144 fault-free Py5cheSim runs of 610 s (`configs/py5che_forecast.yaml`): WF and RR at 14 Mbit/s, the same with doubled mMTC traffic (M14), WF at 10 and 28 Mbit/s. Half A (seeds 42–53) gives the forecast, half B (54–65) the measurement.
- **Order:** G1–G4 registered Dec 13, 2026 at 18:59, before any run. `python -m slicead.eval.forecast` runs half A, saves the forecasts (Dec 14, 08:09) and only then simulates half B. The laptop restarted in between; no half-B run existed before the restart.
- **Mixture test** (half A): runs whose URLLC–mMTC correlation exceeds 0.3. At least 10 of 12 = coupled, 0 = uncoupled, otherwise mixed and not judged.

| cell | coupled runs (A) | forecast | measured (95% interval) | base size: forecast, measured |
|---|---|---|---|---|
| WF L14 | 12 of 12 | 1.33 | 1.35 (1.31–1.38) | 3.5, 10.5 |
| RR L14 | 0 | 1.01 | 0.99 (0.99–1.00) | 1.0, 1.0 |
| WF M14 | 7 (mixed) | 1.11 | 1.09 (1.08–1.11) | 1.8, 4.4 |
| RR M14 | 0 | 0.98 | 0.97 (0.97–0.98) | 1.4, 1.5 |
| WF L10 | 12 of 12 | 1.08 | 1.19 (1.16–1.21) | 2.3, 1.8 |
| WF L28 | 0 | 0.99 | 1.01 (1.01–1.01) | 1.1, 1.2 |

- **G1–G3 (the forecast works) are untested:** they needed two judged cells forecast to pay; there was one (WF L14). Had they counted, G1 and G3 would have failed, both because of WF L10, and G2 would have held.
- **G4 (the scheduler alone decides) holds on the L14 pair,** the only one judged (WF M14 is mixed).
- **Observations, not confirmations:**
  - all six scores are within 10% of the forecast, but five of the six are also within 1.2 times of "no gain";
  - at the base size the forecast is off by up to about 3 times;
  - the ordinary URLLC–mMTC correlation makes the yes/no call equally well (5 of 6 each; it misses WF M14, the forecast misses WF L10).
- **Post hoc, two RR rows are dominated by bad runs.** In RR L14 one run (seed 64) has an mMTC backlog that raises the mMTC threshold until most mMTC shifts are missed; without it the score is still 0.99. In RR M14 the doubled mMTC traffic overloads that slice in 5 of 24 runs, so the mMTC half of the score says nothing.
- **Meaning:** do not claim that fault-free data forecast the gain. As registered, no further batch is run for this question.

### 32 – The recommended pair in our simulator and on physical faults (exploratory)

- **Why:** the pair (RA + per-slice) had been tested only on shifts added to Py5cheSim delays. The runs here were already known; five expectations were saved first, all came out as stated. They are a consistency check and are not counted as registered predictions.
- **Our simulator, 12 coupled cases:** 5.8–34 times faster than per-slice CUSUMs; 1.01–1.19 times RA's delay; 0.97–1.17 times the VAR bank's. Control: 0.90–1.02 times per-slice's delay.
- **Sweep of 35 faults (default setting, the three delays):** mean 13.0 s, against 16.0 s (per-slice), 13.0 s (RA) and 12.8 s (bank); at most 1.12 times per-slice's delay in the 20 eligible cases. It misses slightly more capacity faults (82% against 93% found for the full gradual loss).
- **Physical faults (Py5cheSim):** 0.48–1.08 times per-slice's delay; no clear gain or loss.
- **Post hoc correction:** at an ARL of 100 s the detectors alarm within 100 s in 25–31% of the *fault-free* runs (28–40% over all starting points). So the 19–44% "found" at SINR −0.5 and −1 dB (nb 28, 29) is the false-alarm level: the practical detectors do no better than chance there. Low "found" shares elsewhere must be read against this level too.

### 33 – What a simple regression keeps, and a repeat on new seeds (exploratory)

- **Why:** RA uses the other slices in the same window only, yet it does about as well as the VAR bank (nb 29–32). And the gains of nb 32 rested on one set of seeds. Nothing was registered in advance.
- **Share of the joint rate that RA keeps** (formula: [theory.md](theory.md), Section 8; 16 new fault-free runs of 600 s, averaging over 20 s, two small slices observed):

  | setting | G_DC predicted / measured | fault in URLLC, predicted / measured | fault in mMTC, predicted / measured |
  |---|---|---|---|
  | default | 30.2 / 32.6 | 98 / 95% | 62 / 60% |
  | high load | 25.3 / 22.9 | 97 / 93% | 46 / 51% |
  | new mix | 63.1 / 58.5 | 98 / 96% | 53 / 57% |
  | light load | 20.9 / 20.8 | 100 / 98% | 84 / 84% |

  The reference for a fault in URLLC is mMTC, which has many packets and shows the common factor clearly in one window. In the other direction the weight is too small and part of the drift stays. RA's rate is still at least 11 times the single slice's.
- **New seeds, nb 32's protocol:** the pair is 7.6–27 times faster than per-slice CUSUMs in the 12 coupled cases (nb 32: 5.8–34).
- **Sensitivity to the CUSUM reference:** 4.9–12 times for k = 0.25 and 6.3–56 times for k = 1, both detectors with the same k.
- **Tuned baseline** (for each case the best of six per-slice detectors in hindsight: AR(1) or AR(p), k = 0.25, 0.5 or 1): the pair with k = 0.5 is still 5.9–18 times faster. In the control setting the tuned baseline takes 0.71–1.15 times the pair's delay.

---

## 7. Corrections made along the way (do not repeat the old claims)

| old claim | status | replaced by |
|---|---|---|
| Coupling beats Gaussian theory because Σ⁻¹ cancels **heavy-tailed** common-mode noise (also suggested by an external Gemini literature review) | **Refuted** (nb 09) | Low-frequency common-mode cancellation: coherence at frequency zero |
| "The coupled gain is 1/(1−ρ²)" | Incomplete (nb 02) | Depends on the fault shape: $d^\top S^{-1}d / \max_j d_j^2/S_{jj}$ |
| "1/(1−R²_DC) predicts the realised gain" (nb 10–11) | **Refined** (nb 12–13, 15) | It is the long-delay limit. At the operating ARL, convert the long-run rates into delays (finite-ARL $G_{\text{fin}}$). That is an approximate rule (about ×2) that tends to over-predict, not a precise law (nb 15). |
| nb 11's agreement in the default, high-load and new-mix settings | Partly coincidental (nb 12) | It was helped by the fixed-k per-slice baseline |
| Practical detectors find 19–44% of small SINR faults (0.5–1 dB) within 100 s (nb 28–29) | **Misread** (nb 32) | That is the false-alarm level at ARL 100 s; no better than chance |
| PCA beat the VAR bank on large faults because the VAR's innovations keep only part of the shift (nb 20, untested reading) | **Refuted** (nb 21) | The bank's search over 20 directions and its fixed k = 0.5; a matched VAR CUSUM beats PCA |

---

## 8. Prior art and novelty status

- **The detectors themselves are not new:**
  - directional/multivariate CUSUM (Healy 1987; Crosier 1988; Pignatiello & Runger 1990);
  - regression-adjusted charts (Hawkins 1991, 1993);
  - MEWMA (Lowry et al. 1992);
  - charting residuals of a VAR fit (e.g. Vanhatalo & Kulahci 2015; Lee, Park & Lee 2017);
  - long-run covariance in econometric sequential monitoring (e.g. Otto & Breitung, Backward CUSUM).
- **Related slicing work:**
  - Quan & Pathirana 2026 (shared resources as a common cause; attack *attribution*);
  - Mai et al. 2024 (inter-slice interference localisation).
  - Neither is about quickest detection.
- **Network-wide anomaly detection:** the PCA subspace method (Lakhina, Crovella & Diot 2004) also uses correlations across many network measurements, and its sensitivity has been studied (Ringberg et al. 2007). Notebook 20 tests it at the same ARL: it finds the same cancellation of shared slow noise on the latencies, but loses overall.
- **Known results that some of our findings restate** (claim-by-claim search, Dec 13, 2026):
  - *Subtracting a component shared by all streams* to detect a shift in one stream is the multiple-stream-process idea (Mortell & Runger 1995; Epprecht, Barbosa & Simões 2011). Run as a baseline in notebook 29.
  - *The long-run information rate* is known for one AR(p) stream: $S^2(1-\sum\beta_i)^2/(2\sigma^2)$ (Tartakovsky, arXiv:1510.03827, Example 5.1). Our VAR version is a direct extension.
  - *The onset burst* of a whitened step (notebooks 21, 25–27) is known in quality control as forecast recovery or the fault signature (Superville & Adams 1994; Apley & Shi 1999; formula in Larsen et al., arXiv:1907.05453).
  - *Removing the shared part of slice delays* was done on fixed batches by Mai et al. (arXiv:2412.01584), to find misbehaving slices.
  - *Correlated path delays* are used to find shared bottlenecks (Rubenstein, Kurose & Towsley 2002; Kim et al. 2004).
- **What we have *not* found in targeted searches** (which cannot prove absence):
  - a slicing paper showing that slice KPIs are only moderately correlated instant by instant but about 95% coherent at low frequency;
  - one showing that the value of coupling for sustained faults follows the zero-frequency information rates at the operating ARL.
- **So the candidate contribution is the networking result, not the statistics:** when joint monitoring of slices pays off, which schedulers make it pay off, and how to predict it from fault-free data or the configuration.
- **Still needed before any novelty claim:** searches in IEEE Xplore, Scopus and Google Scholar, citation chasing, and full-text reading. Several of the papers above were read only in part or as abstracts.

---

## 9. Current claim, with caveats

> Under shared-resource slicing, slice KPIs are only moderately correlated at any instant (R² ≈ 0.3–0.8 across settings) but strongly coherent at low frequency (R²_DC ≈ 0.93–0.98), because slices share slow noise from traffic bursts and capacity drift. For sustained faults local to one slice, a CUSUM that uses the other slices as a noise reference (a jointly whitened VAR bank, or a simple regression-adjusted chart) is 6–34× faster than per-slice CUSUM at the same false-alarm rate in every setting of our simulator with shared slow noise (7.6–27× for the pair on new seeds, notebook 33), and gives no gain where there is none. In an independent simulator (Py5cheSim) the gain is also clear for small shifts but falls to about 1.1–1.4 for shifts 2–2.5 times larger (notebook 31). The gain is predicted by the zero-frequency information rates converted into delays at the operating ARL. It grows with the false-alarm interval towards the ratio of rates, as confirmed by a pre-registered ARL sweep. Instantaneous-correlation reasoning underestimates it by about an order of magnitude.

**Caveats:**
- simulation with illustrative parameters. Three independent checks bound where the shared slow noise exists:
  - emulated Open RAN data with fixed PRB masks: none, so G_DC ≤ 1.03, as the theory predicts (nb 22);
  - one congested, shared scheduler whose users move and fade independently: little, G_DC ≤ 1.15 for delay (nb 23);
  - a work-conserving scheduler in an independent simulator: G_DC 4–5 where eMBB is busy but not saturated, at most 1.3 where it is saturated most of the time, and about 1 where it always is or the split is fixed (nb 24).

  So the claim holds only where something slow drives several slices at once;
- the theory-matching experiments (nb 12–13) use oracle detectors that know the fault;
- practical detectors also pay for not knowing the fault (fixed k, candidate search);
- the estimate of the long-delay limit is uncertain (Bartlett vs VAR-implied);
- the finite-ARL prediction is weakest at very small ARLs. On Py5cheSim's recorded noise (nb 25) it got the pattern right but underestimated the gain at 10 s by 2.7–4.2×. Post hoc, the cause is the rates (the detectors' own models see more slow noise than a 5-s Bartlett estimate) and the onset burst of a whitened step;
  a corrected rule that simulates the burst and uses the models' own rates predicts all 36 matched delays on 16 fresh seeds within ×2 (nb 27), though it is optimistic (median ×1.4);
- where there is no coupling, the VAR bank can be slower than per-slice CUSUMs for short shifts (nb 25: median 0.84, down to 0.22), so a joint detector is not free. The combined detector (per-slice ∪ bank) keeps the coupled gain but only partly removes this loss (nb 26: down to 0.36), because its slightly higher thresholds miss more onsets during the short burst a whitened step makes;
- **shared faults (capacity drops) gain nothing from coupling** and remain hard;
- **physical faults injected inside Py5cheSim (nb 28) are harder than added shifts:** the scheduler moves a URLLC SINR fault into eMBB under WF; the matched joint gain (about 2.2) is not captured by practical detectors; small SINR faults (0.5–1 dB) are found no more often than by chance (alarms are at the false-alarm level, nb 32); and fault effects are very uneven across seeds (a few collapse, most barely move). Choosing the detector from fault-free G_DC worked in all 3 eligible cases;
- the URLLC loss burst needs a count model;
- **no special detector is needed:** Hawkins' regression-adjusted chart (1991) matches the VAR bank in the coupled cases and avoids its loss elsewhere (nb 29, on data already used). It misses faults that look like the shared noise. On fresh seeds (nb 30) it holds up, and pairing it with per-slice CUSUMs removes most of that weakness (1.56 times per-slice's delay at worst, against 12.6 for RA alone);
- **forecasting from fault-free data whether joint monitoring pays at new loads is untested, after two attempts:** in nb 30 both new loads fell where nothing was predicted; in nb 31 only one judged cell was forecast to pay, and two were needed. G_DC itself is uncertain by a factor of 2 or more from 16 runs of 450 s. An ordinary correlation made the yes/no call as well as our forecast (nb 31, 5 of 6 each);
- **with identical traffic the scheduler decides** (nb 31, one pair at 14 Mbit/s: gain 1.35 under WF, 0.99 under RR, for shifts of 2–2.5 times the base size);
- **one bad fault-free run can ruin a threshold** (nb 31, RR at 14 Mbit/s): calibration data need screening;
- the shared-noise cancellation is not exclusive to our detectors. The classic PCA subspace method finds it on the latencies too (notebook 20). It loses overall at the same ARL, but it beat the VAR bank on the largest faults.

---

## 10. Repository, reproducibility and how to run

- **Repository:** this repository. The project's LaTeX write-up (`report/main.tex`) and its working notes are kept private and are not part of it.
- **Layout:**
  ```
  configs/            sim_default.yaml, sim_{high_load,new_mix,light_load,control}.yaml, faults.yaml,
                      py5che_coherence.yaml (notebook 24's runs), py5che_detection.yaml (notebook 25),
                      py5che_faults.yaml (notebooks 27-28), py5che_faults_pilot{,2}.yaml (pilots),
                      py5che_confirm.yaml (notebook 30), py5che_forecast.yaml (notebook 31)
  src/slicead/sim/        simulator, configs, faults
  src/slicead/detectors/  online detectors (online.py), stream models (preprocess.py)
  src/slicead/eval/       calibration and delay metrics; injected.py: known shifts on recorded noise and the corrected delay rule (notebooks 25-27);
                          faults.py: fitting and evaluating detectors on physical faults (notebook 28)
                          adjusted.py: the two shared-noise charts of notebook 29 (with detectors/adjusted.py)
                          confirm.py: the RA + per-slice pair and notebook 30's comparison
                          forecast.py: forecast of the joint gain from fault-free runs, and notebook 31's batch
                          replication.py: share of the rate kept by regression, and the repeat on new seeds (notebook 33)
  src/slicead/theory.py   closed-form coupling theory (notebook 19), the finite-ARL rule and the regression share (derivations: docs/theory.md)
  src/slicead/py5che.py   water-filling scheduler, fault injection, logging and batch runner for Py5cheSim (notebooks 24, 28)
  notebooks/          01-33 (Section 6)
  data/external/      external datasets and Py5cheSim, fetched separately (not committed; README, "External data")
  demo/               Streamlit app, prepare.py, calibration.json
  tests/              pytest suite (691 tests; 564 in test_py5che.py, mostly randomised checks of the water-filling)
  report/             figures/ and tables/ written by the notebooks (created on first run; not committed)
  results/            notebook outputs (gitignored)
  ```
- **Setup:**
  ```bash
  python -m venv .venv
  .venv\Scripts\pip install -r requirements.txt
  .venv\Scripts\pip install -e .
  .venv\Scripts\python -m ipykernel install --sys-prefix --name topic7
  ```
- **Tests:** `.venv\Scripts\python -m pytest`
- **Run a notebook:** `.venv\Scripts\python -m nbconvert --to notebook --execute --inplace notebooks/NN_name.ipynb`, using the venv-local kernel `topic7`.
  - Do **not** use `python -m jupyter nbconvert`: on this laptop it picks up Anaconda's Python.
  - Notebook 13 caches each setting's rows in `results/13_arl_sweep/` and reuses them; delete them to recompute (same seeds, same numbers).
- **Exports:** each notebook writes `report/figures/NN_*.pdf`, `report/tables/NN_*.tex` and `NN_numbers.tex` macros, for the (private) LaTeX write-up. The notebooks themselves contain all results.
- **Pinned versions (Python 3.14):** numpy 2.5.4, scipy 1.18.1, pandas 3.0.6, statsmodels 0.15.0, scikit-learn 1.9.1, matplotlib 3.11.2, streamlit 1.66.1.
- **Runtimes on the laptop:**
  - most notebooks take 3–10 min;
  - notebooks 11 and 12 take about 15–30 min;
  - notebook 13 takes about 25 min with three parallel jobs, or about 1 h sequentially.
  - notebook 24 needs 72 Py5cheSim runs first: about 4 h on six processes (`python -m slicead.py5che`; README, "External data"). Finished runs are skipped, so an interrupted batch resumes. The notebook itself then takes about 6 min.
  - notebook 25 caches its delays in `results/25_py5che_detection/computed/` (computing them took about 2 min on six processes, plus about 2 min for the synthetic check); from the cache it runs in about 1 min.
  - notebook 26 computes its 9 cells in about 1 min on six processes (cached in `results/26_py5che_combined/computed/`).
  - notebooks 27-28 need 192 Py5cheSim runs first (`python -m slicead.py5che configs/py5che_faults.yaml`): about 11 h on six processes. Notebook 27 then takes about 4 min, notebook 28 about 5 min and notebook 29 about 15 min the first time; both cache their delays in `computed/`.
  - notebook 30 needs 64 Py5cheSim runs first (`python -m slicead.py5che configs/py5che_confirm.yaml`): about 5 h on six processes. The notebook then takes about 4 min, less once its delays are cached.
  - notebook 31 needs 144 Py5cheSim runs first (`python -m slicead.eval.forecast configs/py5che_forecast.yaml data/external/py5chesim results/31_coupling_forecast 6`): about 9–10 h of computing on six processes. The notebook then takes a few minutes.
  - notebook 33 took about 11 min on five processes, with other jobs running; it needs notebook 32's `own_cases.csv`.
  - Keep the laptop awake: a sleep killed one run.

---

## 11. What is not done yet (and next steps)

**Not done:**
- **A confirmed rule for when joint monitoring pays at new loads.** Two pre-registered attempts ended untested (notebook 30, F5; notebook 31, G1–G3). A third would need several settings already known to be coupled and to gain clearly, and screening of bad fault-free runs. It is not planned for now.
- **Further ML baselines** (autoencoders, sequence models) at the same ARL. Isolation Forest (notebook 16) and the PCA subspace method (notebook 20) are done.
- **A robust oracle for physical faults.** Notebook 28's matched-to-mean oracle breaks when a fault hits a few seeds hard; a per-seed or median-signature oracle is needed, pre-registered.
- **Thresholds that carry over between seeds** (notebook 27, C4): calibration data that cover the seed-to-seed congestion regimes.
- **Real traces where slices share radio resources.** Candidates: the O-RAN `ue.csv` dataset used by Azkaei et al.; the commercial-traffic twinning dataset (arXiv:2409.16217; PRB-partitioned, but with real traffic and per-packet latency).
- **A count-based detector** for loss (the URLLC loss burst).
- **Shared-fault detection,** which needs information that separates capacity from load.
- **Shiryaev–Roberts, ARIMA/Kalman residuals and EVT-based tail monitoring** (only planned).

**Next steps, roughly in order of value:**
1. **Finite-ARL analysis for practical, non-oracle detectors** (bank with a fixed reference and candidate search).
2. **Further ML baselines** (autoencoders, sequence models) at the same ARL; Isolation Forest (notebook 16) and the PCA subspace method (notebook 20) are done.
3. **Finish the prior-art check:** library databases, citation chasing and full-text reading (a claim-by-claim web search was done on Dec 13, 2026; Section 8). The multiple-stream and regression-adjusted baselines are done (notebook 29), and the regression-adjusted chart is confirmed on fresh seeds (notebook 30).
4. **Validation beyond our simulator:** notebooks 22–24 show where slices share slow noise: none with hard partitioning, little with one shared scheduler and independent users, and a lot where a work-conserving scheduler passes on a busy, unsaturated slice's spare capacity. Still needed: real traces (physical faults in Py5cheSim: notebook 28).

*Done since the first version of this list:* the VAR bank inside the combined detector and the demo (notebook 14); a public GitHub repository.

---

## 12. References (with how far each was checked)

*Opened and checked:*
1. V. V. Veeravalli, T. Banerjee, *Quickest Change Detection* (tutorial), arXiv:1210.5552.
2. L. Xie, S. Zou, Y. Xie, V. V. Veeravalli, *Sequential (Quickest) Change Detection: Classical Results and New Directions*, 2021, arXiv:2104.04186.
3. S. Kim et al., *Towards a Rigorous Evaluation of Time-Series Anomaly Detection*, AAAI 2022, arXiv:2109.05257 (point-adjust inflates results).
4. A. Tartakovsky, A. Polunchenko, G. Sokolov, *Efficient Computer Network Anomaly Detection by Changepoint Detection Methods*, arXiv:1212.1829.
5. J. Paparrizos et al., *TSB-UAD*, PVLDB 2022 (code: github.com/TheDatumOrg/TSB-UAD).
6. Azkaei, Joshi, Exarchakos, *Machine Learning-Driven Anomaly Detection for 5G O-RAN Performance Metrics*, arXiv:2509.03290 (dataset `ue.csv` in o-ran-sc/ric-app-ad).
7. Rocha et al., *Optimal Resource Allocation with Delay Guarantees for Network Slicing in Disaggregated RAN*, arXiv:2305.17321.
8. Molina et al., *PUL-Inter-Slice Defender*, arXiv:2510.02236.

*Bibliographic details checked in citing sources or catalogue records; full text not read:*
- **Multivariate SPC:**
  - J. D. Healy, *A note on multivariate CUSUM procedures*, Technometrics 29(4) (1987) 409–412.
  - R. B. Crosier, *Multivariate generalizations of cumulative sum quality-control schemes*, Technometrics 30(3) (1988) 291–303.
  - J. J. Pignatiello, G. C. Runger, *Comparisons of multivariate CUSUM charts*, J. Quality Technology 22(3) (1990) 173–186.
  - C. A. Lowry, W. H. Woodall, C. W. Champ, S. E. Rigdon, *A multivariate exponentially weighted moving average control chart*, Technometrics 34(1) (1992) 46–53.
- **Regression adjustment:**
  - D. M. Hawkins, *Multivariate quality control based on regression-adjusted variables*, Technometrics 33(1) (1991) 61–75, doi:10.1080/00401706.1991.10484770.
  - D. M. Hawkins, *Regression adjustment for variables in multivariate quality control*, J. Quality Technology 25(3) (1993) 170–182, doi:10.1080/00224065.1993.11979451.
- **Autocorrelated and cross-correlated data:**
  - E. Vanhatalo, M. Kulahci, *The effect of autocorrelation on the Hotelling T² control chart*, QREI 31(8) (2015) 1779–1796, doi:10.1002/qre.1717.
  - K. Y. Lee, C. Park, M. L. Lee, *A multivariate CUSUM chart handling auto- and cross-correlated observations*, PHM Society Asia-Pacific 2017, doi:10.36001/phmap.2017.v1i1.1712 (use of VAR residuals not confirmed from the full text).
- **Long-run covariance and Gaussian processes:**
  - S. Otto, J. Breitung, *Backward CUSUM for testing and monitoring structural change…*, Econometric Theory, doi:10.1017/S0266466622000159; arXiv:2003.02682.
  - H. Keshavarz, C. Scott, X. Nguyen, *Optimal change point detection in Gaussian processes*, arXiv:1506.01338.
- **Slicing (abstracts only):**
  - V. S. Mai, R. La, T. Zhang, B. Hu, *Detection of performance interference among network slices in 5G/6G systems*, arXiv:2412.01584.
  - M. K. Quan, P. N. Pathirana, *Certified causal attribution for real-time attack forensics in 6G network slicing*, arXiv:2605.26679.

- **Network-wide anomaly detection (details from the authors' record and citing sources; full texts not read):**
  - A. Lakhina, M. Crovella, C. Diot, *Diagnosing network-wide traffic anomalies*, Proc. ACM SIGCOMM 2004, 219–230.
  - H. Ringberg, A. Soule, J. Rexford, C. Diot, *Sensitivity of PCA for traffic anomaly detection*, Proc. ACM SIGMETRICS 2007 (Perf. Eval. Rev. 35(1)), 109–120.

- **Datasets (dataset READMEs and parts of the arXiv versions read):**
  - M. Polese, L. Bonati, S. D'Oro, S. Basagni, T. Melodia, *ColO-RAN: Developing Machine Learning-based xApps for Open RAN Closed-loop Control on Programmable Experimental Platforms*, IEEE Trans. Mobile Computing 22(10), 5787–5800 (2022 per the dataset's CITATION.cff; check the printed issue's year); arXiv:2112.09559; data github.com/wineslab/colosseum-oran-coloran-dataset (GPL-3.0). Used in notebook 22.
  - L. Bonati, R. Shirkhani, C. Fiandrino, S. Maxenti, S. D'Oro, M. Polese, T. Melodia, *Twinning Commercial Network Traces on Experimental Open RAN Platforms*, Proc. ACM WiNTECH 2024; arXiv:2409.16217. Real LTE traffic replayed on Colosseum, with per-packet latency; not used yet.
  - M. Sebnat, A. A. El Alami, H. Garmani, M. Baslam, *A RAN-level network slicing dataset with SLA-aware feasibility semantics*, Data in Brief 69 (2026) 113406, doi:10.1016/j.dib.2026.113406; data on Zenodo, doi:10.5281/zenodo.21935823 (CC-BY-4.0). Details from the Zenodo and journal pages; the author list is not yet checked against the article. Used in notebook 23.
- **Simulator (its README and code read; the article not read):**
  - G. Pereyra, L. Inglés, C. Rattaro, P. Belzarena, the Py5cheSim article, CLEI Electronic Journal, 2022 (title, volume and pages not checked); code github.com/ClaudinaRattaro/Py5cheSim (GPL-3.0; commit 1b757ffc). It is based on G. Pereyra's Master's thesis, *Scheduling in 5G networks: developing a 5G cell capacity simulator*, Universidad de la República (Uruguay), 2021. Used in notebook 24.

- **Added Dec 13, 2026 (opened, most only in part):**
  - A. G. Tartakovsky, *On asymptotic optimality in sequential changepoint detection: non-iid case*, arXiv:1510.03827.
  - H. Zhang, N. Rodosthenous, O. Hadjiliadis, *Robustness of the N-CUSUM stopping rule in a Wiener disorder problem*, Ann. Appl. Probab. 25(6) (2015) 3405–3433, doi:10.1214/14-AAP1078.
  - J. S. Larsen, A. Stockmarr, B. K. Ersbøll, M. Kulahci, *Model based level shift detection in autocorrelated data streams using a moving window*, arXiv:1907.05453.
  - E. K. Epprecht, L. F. M. Barbosa, B. F. T. Simões, *SPC of multiple stream processes: a chart for enhanced detection of shifts in one stream*, Production 21(2) (2011) 242–253, doi:10.1590/S0103-65132011005000022.
  - P. Nikolaidis, J. Baras, *Robust resource sharing in network slicing via hypothesis testing*, arXiv:2404.18254.
  - A. Andersson et al., *Hybrid monitoring for early fault detection in cloud-native 5G systems*, arXiv:2609.12649.
- **Added Dec 13, 2026 (records or abstracts only):**
  - R. R. Mortell, G. C. Runger, *Statistical process control of multiple stream processes*, J. Quality Technology 27(1) (1995) 1–12, doi:10.1080/00224065.1995.11979554.
  - C. R. Superville, B. M. Adams, *An evaluation of forecast-based quality control schemes*, Commun. Statist. Simul. Comput. 23(3) (1994) 645–661.
  - D. W. Apley, J. Shi, *The GLRT for statistical process control of autocorrelated processes*, IIE Transactions 31(12) (1999) 1123–1134.
  - D. Rubenstein, J. Kurose, D. Towsley, *Detecting shared congestion of flows via end-to-end measurement*, IEEE/ACM Trans. Networking 10(3) (2002) 381–395.

*Not confirmed (do not cite):* a "Biometrika heavy-tailed factor change detection 2025/2026" paper and "Qiu et al. 2018 Technometrics nonparametric multivariate CUSUM". Both appeared in an AI-generated literature review and could not be found.

---

## 13. Glossary

| term | meaning |
|---|---|
| eMBB / URLLC / mMTC | enhanced mobile broadband / ultra-reliable low-latency / massive machine-type communication slices |
| GPS | generalised processor sharing (weighted fair sharing of one server) |
| KPI | key performance indicator (throughput, latency, jitter, loss) |
| ARL | average run length to false alarm, in 100 ms windows (1000 = 100 s) |
| CUSUM | cumulative sum detector, $W_n = \max(0, W_{n-1} + \ell_n)$ |
| k | CUSUM reference value; matched value is half the shift |
| KL | Kullback–Leibler information per sample; delay ≈ log(ARL)/KL for long delays |
| whitening | removing a stream's autocorrelation with a prediction-error filter |
| Σ, Σ_LR | instantaneous and long-run (zero-frequency) noise covariance |
| R², R²_DC | squared multiple correlation / squared multiple coherence at frequency 0 |
| VAR | vector autoregression; joint whitening of all slices |
| G_DC | asymptotic coupling gain from Σ_LR (ratio of information rates) |
| G_fin | finite-ARL coupling gain (ratio of Siegmund-predicted delays at the operating ARL) |
| oracle detector | a detector told the fault's direction (and size, if matched); used to test theory |
| s | fault strength; the fault factor is raised to the power s |
| work-conserving | a scheduler that leaves no resource idle while some slice has queued data |
| surrogate | a series that combines slices from different runs (seeds), so they share nothing; its R²_DC gives the noise floor |
| RR / RRp / WF | Py5cheSim's fixed equal split / its equal split among slices with queued packets / our water-filling (notebook 24) |

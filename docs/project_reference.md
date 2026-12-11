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

- **Context:** an independent simulation study of real-time QoS deviation and anomaly detection across 5G network slices, started in October 2026 and intended as the basis of a research project.
- **Constraints:**
  - laptop only, no hardware (no SDR, no testbed), Windows 11, Python;
  - executability matters more than ambition.
- **Goals:**
  1. an executable project;
  2. a possible workshop or student-track paper (novelty must be checked, not assumed).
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
  - Independent checks (notebooks 22–24) show that this needs a slow driver common to the slices.
    - With hard partitioning the slices share no slow noise.
    - With one shared scheduler and users that fade independently, they share little.
    - Where a work-conserving scheduler passes a busy but unsaturated slice's spare capacity to the others, they share a lot. The long-delay limit of the gain is then 4–5 in an independent simulator, against 15–24 in ours.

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
- **Proved and checked numerically** (`slicead.theory`, `tests/test_theory.py`):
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
- **Default setting, s = 0.1 (Table 1 of the paper):**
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

---

## 7. Corrections made along the way (do not repeat the old claims)

| old claim | status | replaced by |
|---|---|---|
| Coupling beats Gaussian theory because Σ⁻¹ cancels **heavy-tailed** common-mode noise (also suggested by an external Gemini literature review) | **Refuted** (nb 09) | Low-frequency common-mode cancellation: coherence at frequency zero |
| "The coupled gain is 1/(1−ρ²)" | Incomplete (nb 02) | Depends on the fault shape: $d^\top S^{-1}d / \max_j d_j^2/S_{jj}$ |
| "1/(1−R²_DC) predicts the realised gain" (nb 10–11) | **Refined** (nb 12–13, 15) | It is the long-delay limit. At the operating ARL, convert the long-run rates into delays (finite-ARL $G_{\text{fin}}$). That is an approximate rule (about ×2) that tends to over-predict, not a precise law (nb 15). |
| nb 11's agreement in the default, high-load and new-mix settings | Partly coincidental (nb 12) | It was helped by the fixed-k per-slice baseline |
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
- **What we have *not* found in targeted searches** (which cannot prove absence):
  - a slicing paper showing that slice KPIs are only moderately correlated instant by instant but about 95% coherent at low frequency;
  - one showing that the value of coupling for sustained faults follows the zero-frequency information rates at the operating ARL.
- **A systematic literature search and full-text reading are still needed before any novelty claim.**

---

## 9. Current claim (what a paper could say, with caveats)

> Under shared-resource slicing, slice KPIs are only moderately correlated at any instant (R² ≈ 0.3–0.8 across settings) but strongly coherent at low frequency (R²_DC ≈ 0.93–0.98), because slices share slow noise from traffic bursts and capacity drift. For sustained faults local to one slice, a CUSUM on jointly whitened (VAR) slices is 6–33× faster than per-slice CUSUM at the same false-alarm rate in every simulated setting with shared slow noise, and gives no gain where there is none. The gain is predicted by the zero-frequency information rates converted into delays at the operating ARL. It grows with the false-alarm interval towards the ratio of rates, as confirmed by a pre-registered ARL sweep. Instantaneous-correlation reasoning underestimates it by about an order of magnitude.

**Caveats:**
- simulation with illustrative parameters. Three independent checks bound where the shared slow noise exists:
  - emulated Open RAN data with fixed PRB masks: none, so G_DC ≤ 1.03, as the theory predicts (nb 22);
  - one congested, shared scheduler whose users move and fade independently: little, G_DC ≤ 1.15 for delay (nb 23);
  - a work-conserving scheduler in an independent simulator: G_DC 4–5 where eMBB is busy but not saturated, at most 1.3 where it is saturated most of the time, and about 1 where it always is or the split is fixed (nb 24).

  So the claim holds only where something slow drives several slices at once;
- the theory-matching experiments (nb 12–13) use oracle detectors that know the fault;
- practical detectors also pay for not knowing the fault (fixed k, candidate search);
- the estimate of the long-delay limit is uncertain (Bartlett vs VAR-implied);
- the finite-ARL prediction is weakest at very small ARLs;
- **shared faults (capacity drops) gain nothing from coupling** and remain hard;
- the URLLC loss burst needs a count model;
- the shared-noise cancellation is not exclusive to our detectors. The classic PCA subspace method finds it on the latencies too (notebook 20). It loses overall at the same ARL, but it beat the VAR bank on the largest faults.

---

## 10. Repository, reproducibility and how to run

- **Repository:** this repository. The project's LaTeX write-up (`report/main.tex`) and its working notes are kept private and are not part of it.
- **Layout:**
  ```
  configs/            sim_default.yaml, sim_{high_load,new_mix,light_load,control}.yaml, faults.yaml,
                      py5che_coherence.yaml (notebook 24's runs)
  src/slicead/sim/        simulator, configs, faults
  src/slicead/detectors/  online detectors (online.py), stream models (preprocess.py)
  src/slicead/eval/       calibration and delay metrics
  src/slicead/theory.py   closed-form coupling theory (notebook 19) and the finite-ARL rule
  src/slicead/py5che.py   water-filling scheduler, logging and batch runner for Py5cheSim (notebook 24)
  notebooks/          01-24 (Section 6)
  data/external/      external datasets and Py5cheSim, fetched separately (not committed; README, "External data")
  demo/               Streamlit app, prepare.py, calibration.json
  tests/              pytest suite (635 tests; 559 in test_py5che.py, mostly randomised checks of the water-filling)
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
  - Keep the laptop awake: a sleep killed one run.

---

## 11. What is not done yet (and next steps)

**Not done:**
- **Further ML baselines** (autoencoders, sequence models) at the same ARL. Isolation Forest (notebook 16) and the PCA subspace method (notebook 20) are done.
- **Detection on independent data.** Notebooks 22–24 measure the shared slow noise but inject no faults. The next stage is faults in Py5cheSim, pre-registered separately, analysed after 154.2 s. It would test detection where the slices do and do not share slow noise.
- **Real traces where slices share radio resources.** Candidates: the O-RAN `ue.csv` dataset used by Azkaei et al.; the commercial-traffic twinning dataset (arXiv:2409.16217; PRB-partitioned, but with real traffic and per-packet latency).
- **A count-based detector** for loss (the URLLC loss burst).
- **Shared-fault detection,** which needs information that separates capacity from load.
- **Shiryaev–Roberts, ARIMA/Kalman residuals and EVT-based tail monitoring** (only planned).

**Next steps, roughly in order of value for a paper:**
1. **Finite-ARL analysis for practical, non-oracle detectors** (bank with a fixed reference and candidate search).
2. **Further ML baselines** (autoencoders, sequence models) at the same ARL; Isolation Forest (notebook 16) and the PCA subspace method (notebook 20) are done.
3. **Systematic prior-art search** and full-text reading of the closest papers.
4. **The paper draft** (Dec–Feb).
5. **Validation beyond our simulator:** notebooks 22–24 show where slices share slow noise: none with hard partitioning, little with one shared scheduler and independent users, and a lot where a work-conserving scheduler passes on a busy, unsaturated slice's spare capacity. Still needed: faults on independent data (Py5cheSim stage 2) and real traces.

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

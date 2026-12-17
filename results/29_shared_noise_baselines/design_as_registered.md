# Design: two classical baselines for notebook 29 (draft, 13 December 2026)

**Status: approved 13 December 2026; predictions registered before any run of the new charts (see `results/29_shared_noise_baselines/preregistered.csv`).** Only fault-free data, theory and already published results of the *other* detectors were used. Neither new chart has been run on shifted or faulty data.

## 1. Question

The literature check (`literature_review.md`, Section 0) found that quality control already removes noise shared by parallel streams. Do those simple charts do as well as our VAR bank at the same false-alarm rate?

## 2. The charts

Let $z_j$ be slice $j$'s standardised window delay (fault-free mean and SD).

| Chart | What it monitors | Source | Weights |
|---|---|---|---|
| **MS** (multiple-stream) | $z_j$ minus the mean of all slices | Mortell & Runger 1995; Epprecht et al. 2011 | fixed, equal |
| **RA** (regression-adjusted) | $z_j$ minus its best linear prediction from the other slices at the same instant | Hawkins 1991, 1993 | learned from instantaneous correlation, fault-free |

The rest is the same for both, and the same as our per-slice detector: each adjusted series is whitened by its own AR($p$) (BIC, up to 30), then two-sided CUSUMs with $k = 0.5$, equal shares, ARL 1000 windows. The published MS chart has no memory and assumes independent samples, so a memoryless version (largest $|z_j - \bar z|$, calibrated to the same ARL) is reported as a secondary result.

RA is added because the calculation below shows it is the stronger rival. It is close to, but not the same as, notebook 10's instantaneous bank: that one whitens first and combines second, which removes much of the slow shared part before the weights are learned.

**Trap found while designing.** The three MS series add up to zero, so their covariance is singular. `VARModel(diagonal=True)` chooses one order for all streams from a determinant, which is then meaningless (it chose orders 1, 6 or 7 in 4 of the 9 cells, where separate fits choose 30). Each series must be fitted separately. This needs a test.

## 3. What fault-free data already predict

Long-run information (Bartlett, 50 lags) for a fault in one slice, relative to watching that slice alone. 1 means no benefit; "joint" is the most any linear method can get.

| Where | MS | RA | Joint ($G_{DC}$) |
|---|---|---|---|
| Our simulator, 4 coupled settings (12 cases) | 3.2-20.4 | 16.5-100 | 16.8-104 |
| Py5cheSim WF 16 Mbit/s, seeds 1-8 (URLLC / mMTC) | 1.24 / 0.90 | 3.34 / 4.93 | 4.77 / 4.99 |
| Py5cheSim WF 16 Mbit/s, seeds 9-24 (URLLC / mMTC) | 0.79 / 0.61 | 2.24 / 2.92 | 2.82 / 2.94 |
| Py5cheSim, cells without coupling | 0.19-0.64 | 1.00-1.10 | 1.00-1.30 |

- **MS fails when slices respond to the shared noise by different amounts.** Under WF, eMBB barely follows URLLC and mMTC, so subtracting the mean *adds* eMBB's noise. Where there is no coupling, it always adds noise.
- **RA keeps 70-99% of the joint information** in the coupled cases, and loses nothing where there is no coupling, because its weights go to zero.

**Predicted mean delays, 3-s shifts in one slice, WF 16 Mbit/s** (windows; `transient_delay` with each detector's own threshold, 1000 simulated segments):

| Seeds, slice | Per-slice | VAR bank | MS | RA |
|---|---|---|---|---|
| 1-8, URLLC | 47.1 | 5.3 | 10.1 | 4.8 |
| 1-8, mMTC | 54.1 | 6.6 | 60.8 | 6.0 |
| 9-24, URLLC | 11.5 | 6.1 | 61.3 | 5.4 |
| 9-24, mMTC | 16.2 | 6.8 | 249 | 6.1 |

**Limit found while testing the code (synthetic data only, before registering):** the rule assumes the whitened series are correlated only within one window. Separately whitened series are also correlated across windows, so the predicted delay of a multi-series chart can be off (about 20% too long on synthetic data). The table above is a guide, not a registered prediction.

## 4. Why this matters for the paper

If RA matches the VAR bank, a simple 1991 chart captures most of the gain. That weakens any claim that our *detector* is needed. It does not touch the main claim (which schedulers make joint monitoring pay off, and predicting it in advance). It could even help: RA has 3 series instead of 20 candidates, and may remove the bank's loss in uncoupled cells (notebook 25, A3; notebook 26, B4).

It would also change one sentence we use: "instantaneous correlation is not enough" holds for *predicting the size* of the gain, but may not hold for *building the detector*.

## 5. Data (no new simulation)

- **Part A, known shifts in Py5cheSim:** notebook 25's 81 cases (seeds 1-8) and notebook 27's 18 cases (seeds 9-24), with the same onsets, horizon and calibration.
- **Part B, our simulator:** notebook 20's 15 test cases in five settings, same seeds.
- **Part C, physical faults:** notebook 28's 10 cases. Exploratory, no predictions: theory failed there (P6).
- **Check:** the per-slice and VAR-bank delays must be reproduced exactly before the new charts are compared.
- A case is *eligible* if the faster of the compared detectors finds at least 90% of onsets.

## 6. Predictions to register (proposed)

| Id | Prediction | Confidence |
|---|---|---|
| M1 | WF 16 Mbit/s, 3-s shift in one slice (4 cases): MS has a longer mean delay than the VAR bank in all 4 | high |
| M2 | Same 4 cases: RA's mean delay is at most 1.25 times the bank's in at least 3 | medium |
| M3 | Our simulator, 12 coupled cases: MS beats per-slice in at least 11, but is slower than the bank in at least 9 | medium |
| M4 | Same 12 cases: RA's mean delay is at most 1.25 times the bank's in at least 9 | medium |
| M5 | Py5cheSim cells without coupling (all except WF 16 Mbit/s), 3-s shift in one slice, eligible cases: RA's mean delay is at most 1.25 times per-slice's in at least 80% (one-sided: the concern is a loss; the calculation gives ratios of about 0.70-0.95) | medium |
| M6 | WF 16 Mbit/s, 3-s URLLC shift *with the noise pattern* (2 cases): RA is at least 2 times slower than per-slice in both. This is RA's known blind spot: a fault that looks like the shared noise | high |

If no case is eligible, a prediction is reported as **untested**, not as holding or failing. (Notebook 28's code was inconsistent on this.)

**Not blind:** these runs' fault-free noise and the other detectors' delays are already known. Only the new charts' delays are unseen.

## 7. What we do with each outcome

| Outcome | Consequence |
|---|---|
| M2, M4 and M5 hold | Recommend RA as the simple practical detector; VAR bank becomes the reference. Confirm on fresh seeds before the paper says so (overnight run) |
| RA is clearly slower than the bank | Keep the bank; RA and MS are baselines that show why the joint model is needed |
| Mixed | Report by setting; do not name one best detector |

The result goes into the paper either way.

## 8. Work

1. Library: `AdjustedCharts` (MS and RA matrices, separate AR fits) and tests: series summing to zero, weights against a known linear model, ARL calibration, and a shift found at the predicted delay on synthetic data.
2. Register M1-M6 with a SHA-256 hash.
3. Notebook 29, then README, reference document and report.

About one session; no overnight run. The design calculation took 3 minutes.

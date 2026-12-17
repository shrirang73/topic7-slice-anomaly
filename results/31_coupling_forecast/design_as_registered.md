# Design: can fault-free data forecast when joint monitoring pays? (notebook 31, 13 December 2026)

**Status: approved on 13 December 2026. Registered before any run of these seeds existed (`results/31_coupling_forecast/preregistered.csv`).** All numbers come from runs already analysed (`report/generators/design31.py`, `design31b.py`; logs in `results/31_coupling_forecast/design/`).

## 1. Question

Notebook 30 left the paper's main claim untested at new loads (F5). This test asks again: **before any fault has been seen, can we say at which settings joint monitoring pays, and by how much?**

## 2. Why F5 gave no answer, and what changes

| Problem in notebook 30 | Change |
|---|---|
| F5 made no prediction for a coupling $G$ between 1.3 and 2; both new loads landed there | **Forecast the gain itself** in every cell, so there is no gap |
| WF 20 Mbit/s is two regimes: in 3 of 16 runs URLLC and mMTC move together (correlation 0.39-0.76), in 13 they do not (at most 0.12). One $G$ averages them | **Test for a mixture first**, run by run. A mixed cell gets no verdict, and is reported as mixed |
| $G$ was judged by its point estimate | The forecast is compared with a gain measured on **other runs** |
| "Use longer runs" | Not possible: Py5cheSim's timing artifact returns at 616.8 s. **More seeds instead** |

Runs are almost always clearly coupled or clearly not. Of 168 old runs, 3 had a correlation between 0.15 and 0.35.

## 3. The forecast

Detectors: the per-slice CUSUMs and the pair (RA + per-slice), as in notebook 30. *Gain* = per-slice's mean delay / the pair's.

For each cell, 24 new fault-free runs are split in advance into two halves.

1. **Half A (forecast).** Fit the models and thresholds. Compute how the whitened shift looks to each detector, and simulate its delay on Gaussian noise (notebook 27's rule, `transient_delay`). This gives a forecast gain.
2. **Half B (measurement).** Fit the detectors again on B alone, add the shifts and measure the gain.
3. The forecasts are saved and hashed **before half B is even simulated** (`slicead.eval.forecast` runs half A, saves the forecasts, then starts half B). This is stricter than the draft, which only put them before half B's analysis.

**Cell score:** the geometric mean of the gain over shifts in URLLC only and mMTC only, at 2 and 2.5 times notebook 25's base size. *Pays* means a score of at least 1.15.

**Why large shifts.** At the base size the gains are far larger (2-12 times), but a few missed detections swing the mean, so only a loose check is possible there (G3). At 2-2.5 times almost no onset is missed in the coupled cells, and the score is stable.

## 4. Does it work on the old runs?

Random halves of old runs, 12 splits per row:

| Cell | Runs per half | Measured score | Right call (pays or not) | Within 1.2x | Mean error | Mean error of "always 1" |
|---|---|---|---|---|---|---|
| WF 12 | 8 | 1.24-1.49 | 100% | 100% | 0.075 | 0.306 |
| WF 16 | 12 | 1.22-1.42 | 100% | 100% | 0.035 | 0.287 |
| WF 16 | 16 | 1.25-1.40 | 100% | 100% | 0.030 | 0.279 |
| RR 16 | 8 | 0.98-1.07 | 100% | 100% | 0.025 | 0.022 |
| RR 16 | 16 | 0.98-1.17 | 92% | 100% | 0.032 | 0.023 |
| **WF 20 (mixed)** | 8 | 1.00-2.94 | **8%** | 58% | 0.280 | 0.320 |

Errors are in natural-log units: 0.03 is about 3%. Splits of one cell reuse the same runs, so these rates are optimistic.

Two lessons:
- **The method works in cells with one regime and fails in a mixed one.** That is why the mixture test comes first.
- **A loose check would prove nothing.** At 1.5 and 2 times the base size, "always 1" is within 1.5 times of the truth in 79% and 91% of the eligible old cases, because most cells have no gain. G2 therefore has to beat it clearly.

## 5. The runs

| Cell | eMBB (Mbit/s) | Expected | Why |
|---|---|---|---|
| WF L14 | 14 | pays | new load between two known ones |
| RR L14 | 14 | does not | **same traffic and channels as WF L14**; only the scheduler differs |
| WF M14 | 14, mMTC doubled | pays (unsure) | new slice mix |
| RR M14 | 14, mMTC doubled | does not | its scheduler twin |
| WF L10 | 10 | unsure | is there still coupling when eMBB is less busy? |
| WF L28 | 28 | does not | work-conserving but saturated |

- Seeds 42-65: half A is 42-53, half B is 54-65. 610 s per run, fault-free: **144 runs, about 12-13 hours** on six processes. It can be split over two nights, since finished runs are skipped.
- 18 and 22 Mbit/s are left out on purpose: they are likely mixed, like 20. So the result will not cover the transition.

**Mixture test (half A only).** Count the runs whose URLLC-mMTC correlation exceeds 0.3. At least 10 of 12: coupled. 0 of 12: uncoupled. Otherwise: mixed, no verdict. At WF 20's share of coupled runs (19%) this catches the mixture about 9 times in 10. The rehearsal on old runs showed the other case: with 8 runs, half A of WF 20 had no coupled run and half B had three, so the mixture went unseen and G1-G3 all failed there.

## 6. Predictions to register (proposed)

| Id | Prediction | Confidence |
|---|---|---|
| G1 (**main**) | In every judged cell the forecast makes the right call: forecast and measured score are on the same side of 1.15 | medium-high |
| G2 | In every judged cell the measured score is within 1.2 times the forecast, and the mean log error over judged cells is at most half that of "always 1" | medium |
| G3 | At the base size, the measured gain (geometric mean of the two slices) is at least 2 where the forecast says *pays*, and at most 1.5 where it does not | medium |
| G4 | The scheduler alone decides: in both WF/RR pairs the measured score is at least 1.15 under WF and below it under RR | medium |

- **G1-G3 are tested** only if at least 2 judged cells are forecast to pay and at least 2 not to. Otherwise they count as untested.
- **G4** uses measured values only. A pair with a mixed WF cell is not judged; with no judged pair G4 is untested.

## 7. What we do with each outcome

| Outcome | Consequence |
|---|---|
| G1 and G2 hold | The paper claims: fault-free data forecast when and how much joint monitoring pays, at new loads and a new mix, in single-regime settings |
| G1 holds, G2 fails | Claim only *when*, not *how much* |
| G1 fails | Drop the forecasting claim; report which settings paid, as an observation |
| G3 fails | Claim the gain only for the shift sizes where it held |
| G4 fails | Say that the scheduler matters together with the traffic, not alone |
| G1-G3 untested | Report as untested, with no further batch before the paper |
| Any cell mixed | Report it. State that mixed regimes cannot be forecast this way |

## 8. What this will not show

- **That low-frequency coherence is needed for the yes/no call.** On the old runs the ordinary (instantaneous) correlation separates the cells just as well. It falls short only for the *size* of the effect (earlier notebooks). The notebook will report both, and the paper must say so.
- Anything about physical faults: shifts are added to recorded noise.
- Anything beyond one simulator, or about loads in the transition.

## 9. Work

1. Add the mixture test and the forecast to the library, with tests. Write the config.
2. Write notebook 31 and dry-run it on old runs. Register G1-G4 with SHA-256 hashes, **before** the batch.
3. Run the batch (laptop plugged in, lid open).
4. Analysis and write-up: about one session.

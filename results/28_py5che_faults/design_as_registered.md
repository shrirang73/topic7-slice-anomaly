# Stage 3 in Py5cheSim: a corrected delay rule on fresh seeds, and physical faults (design, Dec 11, for approval)

Notebooks 25 and 26 left three open points:

1. The registered delay rule failed. It is Siegmund at the Bartlett-50 long-run rates. It assumes the whitened shift is constant; in fact a step is a burst that settles to the model's own rate.
2. Real faults are not yet tested; Part A added known steps to fault-free noise.
3. No practical detector is safe everywhere: the union of per-slice and VAR bank costs up to 2.8× for 3-s shifts in uncoupled cells (notebook 26).

Two notebooks, sharing one set of new runs:

- **Notebook 27:** the corrected rule, tested on fresh fault-free seeds with notebook 25's known shifts.
- **Notebook 28:** physical faults in Py5cheSim (previously called "notebook 27" in the plan).

## The corrected rule (developed on seeds 1–8, post hoc)

The matched CUSUM's delay is computed by Monte Carlo:

- Gaussian white innovations with the model's residual correlation;
- plus the exact whitened response of the fault (`slicead.eval.injected.transient_delay`; for a step, `step_response`);
- at the Gaussian-theory threshold.

It uses only fault-free data and the fault's shape.

Development check on notebook 25's 162 matched delays (seeds 1–8, so post hoc, not a test). Ratios are measured / predicted:

| rule | within ×2 (delay) | median ratio | gain ratio, range | gain within ×1.25 |
|---|---|---|---|---|
| registered (Siegmund, Bartlett-50) | 41% | 1.60 | 0.83–4.18 | 95% |
| corrected (burst + model rate) | 91% | 1.24 | 0.69–2.02 | 95% |

Notes:

- **Absolute delays:** it fixes most of them. What is left is a bias of +8% at 3 s and +24–42% at 10–30 s: measured delays are longer than predicted. This is consistent with slow noise left in the AR(30)/VAR residuals.
- **Gains:** it fixes the worst miss, WF L16 mMTC 10 s (registered 4.18, now 2.02). But the WF L16 30-s gains are now under-predicted: 0.69 and 0.76, against 0.84 and 0.97 before. So it is a better rule for delays, not uniformly for gains.
- **Status:** none of this counts until it holds on fresh data.

## New runs

- **Seeds 9–24:** 16 fresh seeds that notebooks 24–26 never used. Seed 25 is the pilot only.
- **Cells:**
  - WF L16: shared slow noise, G_DC about 4.8;
  - RR L16: same traffic, no shared noise.
  - The bare minimum agreed earlier. WF L32 or WF L24 can be added later (about +2.5 h each).
- **Fault-free runs:** to 610 s (analysed 160–610 s, 4500 windows), 32 runs, about 1.7 h on 6 processes.
- **Faulty runs:** fault at 200 s, run to 300 s (a 100-s horizon), with the same seeds. 2 cells × 2 faults × 2 sizes × 16 seeds = 128 runs, about 3.2 h.
- **Common random numbers:**
  - a faulty run equals its seed's fault-free run before 200 s (tested);
  - so faulty minus fault-free is the fault's exact signature, run by run.

**Total: about 5 h, unattended.**

## Notebook 27: the rule on fresh seeds (known shifts, no physical faults)

Same protocol as notebook 25's primary analysis, on the fresh fault-free runs:

- notebook 25's shifts in ms;
- 14 onsets per run;
- thresholds from the same runs;
- in the 2 cells, 18 cases.

The rule's predictions are computed from the fresh fault-free runs and hashed before any shift is added.

Draft predictions:

- **C1:** measured matched delays are within ×2 of the corrected rule in ≥ 85% of cases (dev: 91%).
- **C2:** the same with the registered rule in ≤ 60% of cases (dev: 41%). This shows the correction matters on new data.
- **C3:** in WF L16 (6 coupled cases), the matched gain is within ×1.5 of the corrected rule in ≥ 4 of 6 (dev: 5 of 6).
- **C4:** thresholds calibrated on seeds 1–8 give an ARL on seeds 9–24 within ×2 of 1000 in ≤ half of the detectors. This repeats notebook 25's transfer failure as a prediction, since a deployed detector would see it.

## Notebook 28: physical faults

### Faults

Both are applied from outside at 200 s; no Py5cheSim file changes. The code is done and tested: `spec["faults"]` in `slicead.py5che`.

- **URLLC SINR drop:** the 4 URLLC UEs lose Δ dB. Their SINRs start at 30, 23.75, 17.5 and 11.25 dB and then random-walk; Py5cheSim's FDD MCS table steps every 0.3–3.3 dB, so a small drop changes only the UEs near a step.
- **Capacity drop:** the cell loses a fraction c of its PRBs. RR, RRp and WF all read the same budget.

### What the pilot showed (seed 25, 2 grids, 30 faulty runs; signatures only, no detector on pilot data)

Per-slice change in mean delay, 250–300 s after the fault, and the corrected rule's matched delays (windows of 100 ms):

| fault | cell | eMBB | URLLC | mMTC | best single (slice) | joint |
|---|---|---|---|---|---|---|
| SINR −0.5 dB | RR L16 | 0 | +0.022 ms | 0 | 118 (URLLC) | 119 |
| SINR −0.5 dB | WF L16 | +2.1 ms | +0.023 ms | ≈0 | 221 (eMBB) | 186 |
| SINR −1 dB | RR L16 | 0 | +0.024 ms | 0 | 14 (URLLC) | 14 |
| SINR −1 dB | WF L16 | +2.3 ms | +0.025 ms | ≈0 | 207 (eMBB) | 56 |
| SINR −2 dB | RR L16 | 0 | +0.075 ms | 0 | 3 (URLLC) | 3 |
| SINR −2 dB | WF L16 | +3.9 ms | +0.061 ms | +0.004 ms | 117 (URLLC) | 20 |
| capacity −10% | RR L16 | +35 ms | +29 ms | +0.26 ms | 1 (URLLC) | 1 |
| capacity −10% | WF L16 | +6.7 ms | ≈0 | +0.02 ms | 107 (eMBB) | 221 |
| capacity −20% | WF L16 | +8.7 ms | ≈0 | +0.05 ms | 59 (eMBB) | 213 |

1. **Sharing hides a URLLC fault from its own slice.**
   - Under WF, URLLC takes the PRBs it now needs from eMBB. The fault shows mostly as eMBB delay, and its size rises and falls with eMBB's own congestion: at 1 dB, +1 → +9 → +1 ms over 100 s.
   - Under RR the fault stays in URLLC as a clean step.
   - So the same physical fault is found much faster per slice under RR (1.4 s at 1 dB) than under WF (21 s). The joint detector recovers part of that (5.6 s).
   - This is a cleaner story for the paper than Part A's shifts, and P1–P2 below test it.
2. **Fault effects step with MCS.** At one seed, 0.5 and 0.75 dB look the same, because only UEs near an MCS threshold change. Across 16 seeds the UEs sit at different SINRs, so the average is smoother.
3. **Capacity under RR is all-or-nothing.**
   - PRBs go out in 4-PRB blocks, so a 5–7% cut changes nothing, and 10–20% overloads eMBB and URLLC alike (found at once).
   - Under WF, a capacity cut lands on eMBB only.
   - There, the matched joint detector is slower than the best single one (213–221 against 59–107 windows), because the signature changes shape over time and "matched to the settled value" is not matched to its start. That is a limit of the oracle, to be reported.

### Sizes (proposed)

- **SINR drop: 0.5, 1 and 2 dB in both cells.** Using the same physical sizes in both cells makes the comparison "the same fault, shared or not".
- **Capacity drop: 10% and 20% in both cells.**
  - Under RR, a sanity case: an overload found at once.
  - Under WF, a control: an eMBB-only fault where coupling should not help.

That is 5 faulty runs per seed and cell: 2 cells × 5 × 16 seeds = 160 runs of 300 s, about 3.5 h, plus the 32 fault-free runs, about 1.7 h. **Total about 5.2 h.**

### Detectors

All at ARL 1000, calibrated on the same seeds' fault-free runs, zero-start at the fault:

- **matched (oracle):** single best slice and joint, matched to the mean signature's settled value;
- **per-slice AR(p), k = 0.5:** as before;
- **per-slice AR(p), k = 0.25 (remedy 1):** keeps tracking after the burst;
- **VAR bank, k = 0.5;**
- **the union** of per-slice and bank (notebook 26);
- **G_DC-chosen (remedy 2):** the bank where the fault-free G_DC from seeds 1–8 is ≥ 2 (WF L16), per-slice elsewhere (RR L16). The choice is made before any fault is seen.

### Draft predictions

Hashed before the batch. "Eligible" means the faster detector of the pair finds ≥ 90% of the onsets within 100 s.

- **P1 (sharing hides the fault):** SINR drop, 1 and 2 dB. The best matched single detector is ≥ 3× slower under WF L16 than under RR L16, for the same fault and seeds. (Pilot: 15× and 37×.)
- **P2 (joint monitoring recovers it):** SINR drop under WF L16, 1 and 2 dB.
  - Matched joint/single gain ≥ 2. (Pilot: 3.7 and 5.9.)
  - Practical bank/per-slice gain ≥ 1.5 where eligible.
- **P3 (no gain without coupling):** SINR drop under RR L16, all sizes, practical gain within 0.8–1.25. (Pilot matched: 1.0.)
- **P4 (an eMBB-only fault):** capacity drop under WF L16: practical bank/per-slice gain ≤ 1.25.
- **P5 (the recommended detector):** the G_DC-chosen detector is within 1.25× of the better of per-slice and bank in every eligible case.
- **P6 (the corrected rule on real faults):** given each case's mean signature, it predicts matched single delays within ×2 in ≥ 70% of cases with a finite prediction.
- **P7 (smaller k):** per-slice k = 0.25 finds ≥ 90% of onsets in at least as many cases as k = 0.5.

## Risks

- **One pilot seed.** The pilot's sizes and ratios come from one seed, and the MCS steps make them lumpy, so the bands above are wide on purpose.
- **Only 16 onsets per case** (one per faulty run), against 112 in notebook 25. Means come with bootstrap intervals over seeds, and the predictions use wide bands.
- **The fault does not start as a step:** queues build up over time. That is why the rule takes the measured signature, not a step.
- **The rule's development data overlap the paper's earlier results.** Only the fresh-seed test (notebook 27) counts as evidence.

## Order

1. Pilot: done (seed 25, `configs/py5che_faults_pilot.yaml` and `py5che_faults_pilot2.yaml`, results in `results/28_py5che_faults/pilot`).
2. Then, with your OK on this design:
   - register notebook 27's and 28's predictions (hashed);
   - run the 5-h batch;
   - notebooks 27 and 28.

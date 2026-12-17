# Design: does the regression-adjusted chart hold up on fresh seeds? (notebook 30, draft, 13 December 2026)

**Status: approved 13 December 2026; predictions registered before any run of seeds 26-41 (`results/30_ra_confirmation/preregistered.csv`).** Everything below comes from seeds 1-24, which earlier notebooks already used (`report/generators/design30.py`).

## 1. Question

Notebook 29 found that Hawkins' regression-adjusted chart (RA) matches the VAR bank. That was on data whose noise and other results were already known. Before the paper recommends anything, the result must hold on runs nobody has looked at, and preferably at loads nobody has tried.

## 2. What the old data add: pair RA with the per-slice chart

RA's weakness is a fault that looks like the shared noise. The per-slice chart has no such weakness. So run both and alarm when either does: **RA + per-slice** (6 series, equal shares, one factor that brings the pair to ARL 1000).

Ratios of mean delay on seeds 1-24, Py5cheSim, 16 Mbit/s, ranges over the shift sizes tried (1, 1.5 and 2 times notebook 25's "3 s" size):

| Case | RA / bank | RA / per-slice | Pair / bank | Pair / per-slice |
|---|---|---|---|---|
| WF, shift in one slice | 0.88-0.90 | 0.24-0.75 | 0.91-0.95 | 0.26-0.79 |
| WF, fault that looks like the noise | 1.00-1.36 | 1.9-23 | 0.07-0.74 | 1.06-1.12 |
| RR, cases where either finds 90% | 0.42-0.74 | 0.97-0.99 | 0.47-0.76 | 1.01-1.10 |

The pair keeps RA's gain, removes the blind spot and costs 12% at most. **It was chosen after looking at these data**, so only the fresh runs can test it. If it holds, it is the detector the paper should recommend.

## 3. The runs

| Cell | Why |
|---|---|
| WF, 16 Mbit/s | the cell with shared slow noise |
| RR, 16 Mbit/s | no shared noise |
| WF, 12 Mbit/s | **new load**: is the conclusion tied to one setting? |
| WF, 20 Mbit/s | **new load** |

- 16 seeds per cell, 26-41 (25 was a pilot), 610 s each, fault-free: **64 runs**. Shifts are added afterwards, as in notebooks 25, 27 and 29.
- Time: earlier runs of this length took 0.3-0.65 h each, so about **3-7 hours** on six processes.
- Why 16 seeds: resampling the old seeds in groups of 16, RA and the pair stayed within 1.25 times the bank for one-slice shifts under WF in practically every draw. More settings are worth more here than more seeds.

## 4. Analysis

- **Main:** as notebook 29. Models and thresholds from the cell's 16 fault-free runs (each run's mean removed), 14 onsets per run, ARL 1000 windows, horizon 1000.
- **Shifts:** three directions and three sizes (1, 1.5 and 2 times the "3 s" size). At 16 Mbit/s, the registered shifts in ms. At the new loads, notebook 25's recipe applied to the new fault-free runs. The larger sizes fix notebook 29's problem that only 7 of 18 uncoupled cases could be judged.
- **Detectors:** per-slice, VAR bank, RA, the pair, and notebook 26's combined detector (per-slice + bank) for reference.
- **Frozen check (16 Mbit/s cells):** everything, including weights and thresholds, from seeds 1-24, then applied unchanged. This is what a real deployment would do.
- **Eligible:** the faster of the two compared detectors finds at least 90% of onsets. No eligible case means *untested*.

## 5. Predictions to register (proposed)

| Id | Prediction | Confidence |
|---|---|---|
| F1 | WF 16, shift in one slice (6 cases): RA's mean delay is at most the bank's in at least 5 | high |
| F2 | Same 6 cases: the pair is at most 1.1 times the bank's delay and faster than per-slice, in at least 5 | high |
| F3 | WF 16, fault that looks like the noise (3 cases): RA is at least 1.5 times slower than per-slice in all 3, and the pair at most 1.35 times slower in all 3 | medium |
| F4 | RR 16, eligible cases of 9: the pair is at most 1.25 times per-slice's delay, and faster than the bank, in at least 80% | medium |
| F5 | New loads, one-slice shifts, judged by each cell's own fault-free coupling ($G_{DC}$, larger of URLLC and mMTC). If at least 2: the pair is at least 1.25 times faster than per-slice at size 1 and at most 1.1 times the bank's delay. If at most 1.3: the pair is at most 1.25 times per-slice's delay. In between: no prediction. $G_{DC}$ and the resulting verdict are saved before any detector runs | medium |
| F6 | Frozen check: the pair's ARL on the fresh seeds is within a factor of 2 of 1000 in both cells | low |

F5 is the one that matters most for the paper: it tests the main claim, *coupling measured without faults tells you whether joint monitoring pays*, at loads nobody has run.

F6 may well fail. When 16 of the 24 old seeds set the thresholds and the other 8 tested them, the pair's ARL was within a factor of 2 in 62% (RR) and 88% (WF) of splits; with 8 seeds, 38% and 62%.

## 6. What we do with each outcome

| Outcome | Consequence |
|---|---|
| F1-F4 hold | The paper recommends the pair; the VAR bank becomes the reference |
| F1 holds, F2 or F4 fails | Recommend RA where $G_{DC}$ is high, per-slice elsewhere; state the blind spot |
| F1 fails | Keep the VAR bank; report RA as a close rival |
| F5 fails | The main claim is limited to the loads tested; the paper says so |
| F6 fails | Thresholds must be recalibrated per deployment; a stated limitation |

## 7. Not covered

Physical faults: notebooks 28 and 29 showed that no detector here finds the small ones. Other simulators and real traces.

## 8. Work

1. Add the pair to the library, with tests.
2. Register F1-F6 with a SHA-256 hash, **before** the batch starts.
3. Run the batch overnight (laptop plugged in and awake).
4. Notebook 30 and write-up: about one session.

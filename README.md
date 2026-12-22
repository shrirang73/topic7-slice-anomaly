# Quickest detection of QoS violations in 5G network slices

5G network slices (eMBB, URLLC, mMTC) share one physical resource pool, so a fault in one slice shows up in the KPIs of the others. We simulate slices as queues sharing a server, inject labelled faults, and compare detectors on **detection delay at an equal false-alarm rate** (ARL), with every threshold calibrated by simulation.

**Detectors implemented:**
- threshold (Shewhart), EWMA, per-stream CUSUM;
- coupled detectors: a shape-agnostic bank of multivariate CUSUMs, MEWMA, banks on long-run covariance and on VAR-whitened streams;
- a combined detector.

**Main findings so far.**
- **Why slices are coupled.** Behind a scheduler that passes on spare capacity (a work-conserving scheduler), the delays of small slices follow one slow common factor, the state of the scheduler, plus noise of their own. This slow noise hides small lasting faults from any detector that watches one slice. The other slices reveal it.
- **How much joint monitoring gains.** The gain for a fault in one slice is set by the slow part of the noise. Its limit at rare false alarms, G_DC, can be computed from the configuration without simulating: on 8 new settings the prediction is 0.89–1.16 times the simulated value.
- **A simple chart is enough.** Hawkins' regression adjustment, combined with per-slice CUSUMs (the *pair*), finds small faults in one slice **5.8–34× faster** than per-slice CUSUMs in every coupled setting of our simulator (7.6–27× on new seeds), and costs little where nothing is shared.
- **An independent simulator (Py5cheSim).** With a work-conserving split, the pair is up to about 11× faster for the smallest shifts in one slice and 1.2–1.6× faster for larger ones. With a fixed split there is no coupling and next to no gain.
- **Where it does not help.** Faults that hit all slices, and physical faults inside the simulated cell (no clear gain). Public data whose slices do not pass on spare capacity, or whose users fade independently, show little or no coupling (notebooks 22 and 23).
- Everything here is simulation or emulation with illustrative parameters, not a measurement on a real network.

Everything runs on an ordinary laptop: no hardware, CPU only. A detailed, self-contained description of the project and every result is in [docs/project_reference.md](docs/project_reference.md). The full derivations are in [docs/theory.md](docs/theory.md).

| Notebook | What it shows |
|---|---|
| `notebooks/01_cusum_basics.ipynb` | CUSUM from scratch. The Monte Carlo ARL and delay match Siegmund's approximation; the log(ARL)/KL rule overestimates delay; correlated noise causes many more false alarms. |
| `notebooks/02_coupled_gain.ipynb` | A coupled 2-slice CUSUM is faster only when the fault breaks the normal correlation, and by less than the KL ratio. Tuned to the wrong fault shape, it can be 10× slower than a single-slice CUSUM. |
| `notebooks/03_slice_simulator.ipynb` | The 3-slice shared-server simulator (`src/slicead/sim/`) in normal operation: KPI traces, coupling across slices, memory and distribution shape. |
| `notebooks/04_fault_signatures.ipynb` | Seven labelled fault scenarios (`configs/faults.yaml`). Each fault's signature across all KPIs, and the latency coupling gain: about 1 for shared faults, about 2 for faults concentrated in one slice. |
| `notebooks/05_detectors.ipynb` | Shewhart, EWMA and per-stream CUSUM detectors (`src/slicead/detectors/`), calibrated by simulation to a common ARL, over a fault-magnitude sweep. Slice-local faults are caught within about a second; shared capacity faults below about 8% are not. |
| `notebooks/06_utilisation_kpi.ipynb` | Adds a cell-level resource-utilisation KPI (like PRB utilisation). Negative result: it is dominated by load and saturates during bursts, so it does not make shared capacity faults detectable. |
| `notebooks/07_coupled_detectors.ipynb` | A shape-agnostic bank of coupled latency CUSUMs is 6–19× faster than per-slice CUSUM on small slice-local faults (far above the first-order 2×), and about 10× faster than the best all-KPI detector on a scheduling-weight misconfiguration. No gain on shared faults. |
| `notebooks/08_combined_detector.ipynb` | The combined detector. It combines the per-KPI CUSUM and the coupled latency bank, jointly calibrated to the same false-alarm rate, and matches the faster of the two on every fault (median delay ratio 1.00) without knowing the fault type. |
| `notebooks/09_tail_cancellation.ipynb` | Why coupling beats Gaussian theory. Not heavy tails (refuted): the slices share slow, low-frequency noise, and the gain is governed by the cross-slice coherence at frequency zero. |
| `notebooks/10_long_run_coupling.ipynb` | Detectors built on that mechanism. A bank on jointly VAR-whitened latencies is about 17–24× faster than per-slice CUSUM on small slice-local faults, matching the zero-frequency prediction 1/(1−R²_DC) ≈ 20. Richer per-slice whitening gives nothing. |
| `notebooks/11_second_load.ipynb` | The zero-frequency rule in five settings (`configs/sim_*.yaml`). It predicts no gain where slices share no slow noise (correct), and the 14–33× gain to within a factor of 1.7 in three coupled settings. It over-predicts 2.4–4.8× at light load, which is still unexplained. Instantaneous correlation underestimates the gain about 10× wherever slices share slow noise. |
| `notebooks/12_matched_reference.ipynb` | Why the rule over-predicted at light load. Matching each CUSUM to the fault's size does not explain it. What does: the rule is a long-delay limit. Converting the same zero-frequency information rates into delays at the actual ARL (Siegmund) predicts matched detectors' coupling gain to within a factor of 2 in all 30 cases across five settings. |
| `notebooks/13_arl_sweep.ipynb` | Pre-registered test of that explanation at ARL 100, 1000 and 10 000. The coupling gain rises with the ARL in 17 of 17 coupled cases (median ×2.6). The finite-ARL prediction holds at ARL 1000 and 10 000 in 23 of 23 cases, and at ARL 100 in 21 of 23. The control stays flat. Saves per-setting results in `results/13_arl_sweep/` and reuses them on a re-run. |
| `notebooks/14_combined_var.ipynb` | **Recommended detector.** The combined detector with the VAR-whitened bank as its coupled part. On a barely visible weight misconfiguration (s = 0.03) it cuts the mean delay from 17.4 s to 1.7 s and finds every fault; over all faults the mean delay goes from 12.4 s to 11.7 s, and nothing gets meaningfully worse. The demo uses it. |
| `notebooks/15_uncertainty.ipynb` | 95% bootstrap confidence intervals for the main results, from re-runs with the same seeds that reproduce notebooks 10–12 and 14 exactly. Coupling's gain, the failure of instantaneous theory and the combined detector's improvement are robust. The finite-ARL rule is an approximation with a systematic over-prediction: its prediction lies inside the measured interval in 14 of 30 cases, and the whole interval is within ×2 of it in 21 of 30. |
| `notebooks/16_isolation_forest.ipynb` | Machine-learning baseline: Isolation Forest, with a threshold or a CUSUM on its anomaly score, on single windows or the last 10 windows, calibrated to the same false-alarm rate. Its best variant is 3.2 s [2.8, 3.7] slower on average than the combined detector and 16–49× slower on small slice-local faults. It is comparable on shared capacity faults, with a hint of an edge on gradual capacity degradation. |
| `notebooks/17_coherence_theory.ipynb` | Where the coupling comes from. A factor model with observable slow factors (eMBB load, capacity, utilisation) and independent per-slice noise reproduces the zero-frequency gain to within 16%. In a pre-registered time-scale sweep, the gain grows roughly linearly with the time-scale of the shared slow noise, and the factor model fitted at one setting predicts all 15 settings at 0.84–1.00 of the measured gain. Two of the four predictions failed as stated; both are explained in the notebook. |
| `notebooks/18_fluid_model.ipynb` | The coupling from first principles. Under per-slot weighted sharing, a lightly loaded slice's latency is κ_j·H, with κ_j = L_j(1+λ_j)/(2w_j) derived from its packet size, rate and weight, and H the scheduler state (`SimResult.gps_factor`), common to all such slices. With nothing fitted, the predicted coupling gain is within ±30% in 18 of 19 settings, and the direction of change under traffic changes is right in 6 of 6. It fails where the derivation's assumption fails (a slice idle half the time). |
| `notebooks/19_h_theory.ipynb` | The coupling predicted from the configuration alone. The scheduler state H's mean, variance and long-run variance are computed in closed form (`slicead.theory`) from the slices' weights, packet sizes and rates, eMBB's ON/OFF statistics and buffer, and the capacity's spread and correlation time. Two new terms: eMBB's backlog amplifies the capacity drift (by flow balance), and within-window variation adds own noise. With nothing simulated, the coupling gain is within ±16% in all 25 settings in scope. On 8 new settings, tested against predictions saved before they were simulated, 4 of 4 predictions hold. |
| `notebooks/20_pca_subspace.ipynb` | A classic network-wide baseline: the PCA subspace method (Lakhina, Crovella and Diot, SIGCOMM 2004, implemented as commonly described), as a threshold on the squared prediction error and as a CUSUM on it, calibrated to the same false-alarm rate. 9 of 12 pre-registered predictions hold. On the three latencies, PCA's residual turns out to be the difference between mMTC and URLLC latency, which cancels the shared slow noise. PCA + CUSUM gains a median 18.4× over per-slice CUSUM (VAR bank: 18.9×), and on the largest faults it even beats the VAR bank (5 of 12 coupled cases, against a prediction). On all 11 KPIs and 7 faults it loses: 15.7 s against 11.7 s for the combined detector. The 90% variance rule puts the throughput directions in the normal subspace, so PCA misses the start of traffic surges. |
| `notebooks/21_large_faults.ipynb` | Why PCA beat the VAR bank on the largest faults (pre-registered, 5 of 5 predictions hold). Not because the VAR's innovations lose part of the shift: they show the whole fault from the first window. The bank pays for not knowing the fault: it searches 20 directions (a higher threshold for each) with a reference k = 0.5 sized for small faults. Two oracle VAR CUSUMs remove these costs one at a time; the search accounts for a median 79% of the bank's gap, and a VAR CUSUM matched to the fault beats PCA in all five cases. |
| `notebooks/22_coloran_pilot.ipynb` | A first check on independent data: the public ColO-RAN dataset (srsRAN base stations on the Colosseum emulator, 7 cells, 3 slices). Its slices are isolated by fixed PRB masks and carry independent traffic, so the theory predicts no shared slow noise and no coupling gain. That is what we find (pre-registered, 3 of 4 predictions hold): the other slices explain a median R²_DC of only 0.005–0.030 of a slice's low-frequency noise, the level of surrogates with no coherence, so G_DC ≤ 1.03. A planted shared factor is recovered, so this is not a lack of power. The data are not in this repository (see External data). |
| `notebooks/23_tier2_coherence.ipynb` | A second check on independent data, now with slices that share one scheduler: the public Tier-2 dataset (ns-3 with 5G-LENA, by another group; one cell, one OFDMA QoS scheduler shared by URLLC, eMBB and mMTC). In its one congested scenario (vehicular users, NLOS with shadowing; 3 traffic settings × 5 seeds), the slices share little slow noise in delay and rate: the median R²_DC of the delay is 0.045–0.131, so G_DC ≤ 1.15 (pre-registered; 1 of 5 predictions holds, as we expected more). eMBB and mMTC, which share a QoS class, share more in loss (G_DC ≤ 1.25) and in jitter (about 1.85, mostly fast). Post hoc, the delay's shared part appears only where eMBB is bursty but not saturated (R²_DC 0.21–0.26). So a shared scheduler does not create shared slow noise by itself; it passes on slow changes. The data are not in this repository (see External data). |
| `notebooks/24_py5che_coherence.ipynb` | A controlled test of shared schedulers in Py5cheSim, an independent Python 5G slicing simulator (one cell, 3 slices). Three inter-slice schedulers (a fixed split, an equal split among busy slices, and our work-conserving water-filling) × three eMBB loads × 8 seeds with common random numbers: 72 runs of 10 minutes. Pre-registered; 6 of 8 predictions hold. With a fixed split the slices share no slow noise. With the work-conserving split and eMBB busy but not saturated, URLLC's and mMTC's delays share most of their slow noise (R²_DC 0.74–0.77, G_DC 3.9–4.4); with eMBB saturated throughout, nothing. Post hoc, a floating-point timing artifact in Py5cheSim adds about 0.05 ms to every slice's delay between 38.6 and 154.2 s of each run. Without it the coupling is 0.79–0.80 (G_DC 4.8–5.0), and a little appears at the middle load (0.23), against one prediction. Py5cheSim is not in this repository (see External data). |
| `notebooks/25_py5che_detection.ipynb` | Does joint detection pay off where the slices share slow noise? Known step shifts are added to notebook 24's fault-free Py5cheSim delays (after 160 s; 9 cells × 8 runs × 14 onsets) at three sizes, and matched (oracle) and practical detectors are compared at the same ARL of 1000 windows. Pre-registered; 3 of 5 predictions hold. Under WF at 16 Mbit/s, the only cell with shared slow noise, the matched joint detector finds a shift in URLLC or mMTC 2.0–12.9 times faster than the best single-slice one; in the other 8 cells 0.88–1.41; for a shift that moves the slices the way their noise does, at most 1.04. Failed: the size is not within ×2 of the finite-ARL prediction G_fin at 10 s (2.7–4.2 times it), and the practical VAR bank is slower than per-slice CUSUMs for short shifts where there is no coupling (median 0.84, down to 0.22). Post hoc: with their own fitted models the detectors have only 0.15–0.74 of the information rate that the 5-s Bartlett estimate in the predictions implies, and a whitened step starts as a short burst. Thresholds do not transfer between batches of seeds (ARL 47 windows to no alarm). |
| `notebooks/26_py5che_combined.ipynb` | Can one practical detector keep the coupled gain without losing where there is no coupling? Notebook 14's combined detector (per-slice CUSUMs ∪ the VAR bank, equal shares, ARL 1000 windows) on notebook 25's 81 registered shifts; its two parts reproduce notebook 25's delays exactly. Pre-registered; 2 of 4 predictions hold. It keeps the gain under WF at 16 Mbit/s (9.0–12.3× faster than per-slice CUSUMs for 3-s shifts in one slice, 2.3–3.2× for 10-s ones). But it is not free where the slices share no slow noise: for 3-s shifts its mean delay is up to 2.8 times the per-slice detector's, and it recovers only part of the bank's loss (0.36–1.04 against per-slice, 3 of 6 within 0.8–1.25). Post hoc, the cost is in the tail: median delays rise by at most 25%, but the union's slightly higher thresholds let a few more onsets slip past the short burst a whitened step makes. |
| `notebooks/27_py5che_rule.ipynb` | Does a corrected rule predict a matched CUSUM's delay on data it was not built on? The rule simulates the detector on Gaussian white innovations plus the exact whitened step response (an innovation-sized burst, then the model's own long-run rate), at the Gaussian-theory threshold (`transient_delay` in `slicead.eval.injected`). Tested on 16 fresh Py5cheSim seeds (9–24) with notebook 25's registered shifts. Pre-registered; 3 of 4 predictions hold. All 36 matched mean delays are within ×2 of the rule (1.00–1.78, median 1.41; notebook 25's rule: 47%), and the WF joint-over-single gain is predicted within ×1.5 in all 6 cases (measured/predicted 0.85–1.04). The rule is optimistic (every measured delay is at least the prediction, by a median 1.6 in RR). Thresholds set on seeds 1–8 carried over better than predicted under WF but alarmed about 7 times too often in RR (fails). Post hoc, a few fresh seeds have long eMBB congestion episodes under WF, so the fresh fault-free G_DC is lower (2.8 vs 4.8). |
| `notebooks/28_py5che_faults.ipynb` | Physical faults injected inside Py5cheSim (a URLLC SINR loss of 0.5, 1 or 2 dB; a 10% or 20% cut in total PRBs) at 200 s, 16 seeds, under WF and RR at 16 Mbit/s; the faults draw no random numbers, so each faulty run equals its fault-free run before the fault. Pre-registered; 3 of 7 predictions hold (one only in part), 3 fail and 1 could not be tested. The scheduler shapes the fault: under WF a URLLC SINR loss shows mainly as eMBB delay, under RR it stays in URLLC. Matched joint detection is about 2.2× faster than single-slice under WF at 1 and 2 dB, but practical detectors do not capture this (0.93–0.97), and they find small SINR faults (0.5–1 dB) within 100 s in at most 38% of onsets (50% with k = 0.25). Choosing the detector from fault-free G_DC picked the faster of per-slice and bank in all 3 eligible cases. Post hoc, fault effects are very uneven across seeds (one or three seeds collapse by about 160 ms, the rest barely move), which breaks the registered matched-to-mean oracle and the delay rule for these faults. |
| `notebooks/29_shared_noise_baselines.ipynb` | Do two classical charts that remove noise shared by parallel streams match our VAR bank at the same false-alarm rate? MS subtracts the mean of all slices (multiple-stream charts); RA subtracts each slice's best instantaneous linear prediction from the others (Hawkins' regression adjustment). Same data as notebooks 20, 25, 27 and 28, nothing new simulated. Pre-registered, though the noise and the other detectors' results were already known; 6 of 6 predictions hold. RA matches the bank where slices share slow noise (0.87–0.92 times its delay in Py5cheSim's WF cell, 0.90–1.07 on our simulator's 12 coupled cases) and avoids its loss where they do not (1.2–5.5× faster than the bank in 13 eligible cases). MS is always slower than the bank and can be slower than per-slice CUSUMs. RA's blind spot is a fault that looks like the shared noise (8.5 and 22× slower than per-slice). It does not help with small physical SINR faults, and its thresholds do not carry over between seeds better than the others'. |
| `notebooks/30_ra_confirmation.ipynb` | Does the regression-adjusted chart (RA), alone and paired with per-slice CUSUMs, hold up on runs nobody had looked at? 64 fresh fault-free Py5cheSim runs (seeds 26–41; WF and RR at 16 Mbit/s, and WF at two new loads, 12 and 20 Mbit/s) with known shifts added. Pre-registered before the runs existed; of 6 predictions 4 hold, 1 fails and 1 could not be tested. Where slices share slow noise, RA takes 0.85–0.89 and the pair 0.92–0.97 times the VAR bank's delay; under RR the pair takes 0.85–1.00 times per-slice's. The failed one: for a small fault that looks like the shared noise the pair still takes 1.56 times per-slice's delay (limit 1.35; RA alone 12.6). The untested one was the main question, whether fault-free G_DC tells you at new loads if joint monitoring pays: both new loads fell in the band where nothing was predicted. Joint monitoring did pay there (3.9–10.9× at the smallest shift), but that is an observation, not a confirmation. G_DC itself is uncertain by a factor of 2 or more from 16 runs of 450 s |
| `notebooks/31_gain_forecast.ipynb` | Can runs without any fault forecast when joint monitoring pays, and by how much? 144 fresh fault-free Py5cheSim runs (seeds 42–65) in six new settings: forecast the gain from half of the runs, save it before the other half is simulated, then measure it there. **The main question stays untested:** the registered rule needed at least two settings forecast to pay and got one. The one prediction that could be judged holds, on one pair: with identical traffic at 14 Mbit/s, joint monitoring is 1.35× faster under WF and gains nothing under RR (0.99). As observations only: at the larger shifts all six forecasts were within 10% of the measured gain, but five of the six gains are small (below 1.2), and the one wrong yes/no call was a coupled setting (WF at 10 Mbit/s: forecast 1.08, measured 1.19). The ordinary correlation between URLLC and mMTC made the yes/no call just as often |
| `notebooks/32_pair_check.ipynb` | The recommended pair (RA + per-slice) where it had not been run: our own simulator and the physical faults of notebook 28. Exploratory, on known runs; expectations saved first. It is 5.8–34× faster than per-slice CUSUMs in the 12 coupled cases, costs little without shared noise (0.90–1.02× their delay), and neither gains nor loses clearly on physical faults. Post hoc: SINR losses of 0.5–1 dB raise no more alarms than chance: fault-free runs trigger about as many |
| `notebooks/33_regression_share.ipynb` | Why a simple regression is enough, and a repeat on new seeds. A formula gives the share of the joint information rate that regression adjustment keeps when its weights come from single windows: 93–98% for faults in URLLC (predicted 97–100%) and 51–84% for faults in mMTC (predicted 46–84%). On new seeds, the pair is 7.6–27× faster than per-slice CUSUMs in the 12 coupled cases. Against the best of six per-slice detectors, chosen in hindsight for each case, it is still 5.9–18× faster. Exploratory. |

## Demo

An interactive Streamlit app (`demo/app.py`) simulates 60 s of three slices, injects a fault you choose, and shows three detectors raising their alarms live: the standard per-KPI detector, the coupled latency detector, and the combined detector that unites them. Each alarm shows its delay and the symptom that tripped it. It runs locally; no internet or hardware is needed.

```bash
python demo/prepare.py
```

Run that once (about 3 minutes) to calibrate both detectors into `demo/calibration.json`. The file is committed, so this is only needed after changing the simulator or detectors. Then start the app:

```bash
python -m streamlit run demo/app.py --server.address localhost
```

and open http://localhost:8501. `--server.address localhost` keeps the app private to your laptop. The default scenario, a small URLLC scheduling-weight misconfiguration (seed 5), shows the project's main result: the coupled detector alarms about 0.3 s after the fault, the standard one after about 5 s.

## Setup

Requires Python 3.12+ (developed on 3.14).

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python -m ipykernel install --sys-prefix --name topic7 --display-name "Python 3 (topic7 .venv)"
```

Linux / macOS / Git Bash:
```bash
python -m venv .venv
source .venv/bin/activate   # Git Bash on Windows: source .venv/Scripts/activate
pip install -r requirements.txt
pip install -e .
python -m ipykernel install --sys-prefix --name topic7 --display-name "Python 3 (topic7 .venv)"
```

`pip install -e .` makes the project package `slicead` (in `src/`) importable from the notebooks. The last line registers the venv as the Jupyter kernel `topic7`, which the notebooks use.

Run the tests with `python -m pytest`. Re-run a notebook with the following command. Use `python -m nbconvert`, not `python -m jupyter nbconvert`: the latter can pick up a different Jupyter installation (e.g. Anaconda) that is earlier on PATH.

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/03_slice_simulator.ipynb
```

## External data

Notebook 22 uses part of the public ColO-RAN dataset (Polese et al., IEEE Transactions on Mobile Computing, 2022; GPL-3.0; please cite the paper if you use it). It is not included here. To fetch the four folders it needs (about 450 MB on disk), run from the project root:

```bash
git clone --filter=blob:none --sparse https://github.com/wineslab/colosseum-oran-coloran-dataset.git data/external/coloran
cd data/external/coloran
git sparse-checkout set rome_static_medium/sched0/tr0 rome_static_medium/sched0/tr1 rome_static_medium/sched0/tr2 rome_static_medium/sched0/tr3
git checkout bd86629d07d5fbfb778ebe3afd9d0b05e5191c6b
```

The notebook checks that the checkout is this commit. On a drive that does not record file ownership (e.g. exFAT), git may stop with "dubious ownership"; then add `-c safe.directory=<full path of data/external/coloran>` to the git commands after the clone. `data/` is gitignored.

Notebook 23 uses the public Tier-2 Full dataset (Sebnat, El Alami, Garmani and Baslam, Data in Brief 69, 2026, 113406; Zenodo doi:10.5281/zenodo.21935823; CC-BY-4.0; please cite the paper if you use it). It is not included here. Download `data.rar` (9 MB) and `checksums_sha256.csv` from the Zenodo record into `data/external/tier2/zenodo/`, then unpack from the project root (in PowerShell):

```powershell
New-Item -ItemType Directory -Force data/external/tier2/unpacked
tar.exe -xf data/external/tier2/zenodo/data.rar -C data/external/tier2/unpacked
```

Windows' own `tar.exe` reads RAR files; the GNU tar of Git Bash does not, and elsewhere `bsdtar` or `unrar x` does the same. The notebook checks every file it uses against `checksums_sha256.csv`.

`src/slicead/py5che.py` runs experiments on Py5cheSim, an independent 5G RAN slicing simulator written in Python (Pereyra, Inglés, Rattaro and Belzarena, CLEI Electronic Journal, 2022; GPL-3.0; please cite the paper if you use it). It is not included here, and none of its files are changed: the module adds, from outside, a work-conserving inter-slice scheduler (water-filling, the sharing rule of our own simulator), per-packet delay logging and per-window KPIs. To fetch the version it was tested with (about 0.7 MB):

```bash
git clone https://github.com/ClaudinaRattaro/Py5cheSim.git data/external/py5chesim
git -C data/external/py5chesim checkout 1b757ffc4d026c980d3b6fd13f1e1c9b2cbc5737
```

It needs SimPy and matplotlib, which are in `requirements.txt`. The tests in `tests/test_py5che.py` that run it are skipped when this folder is missing.

Notebook 24 reads 72 ten-minute runs (3 schedulers × 3 eMBB loads × 8 seeds, fixed in `configs/py5che_coherence.yaml`). They take about 4 hours on six cores. Run them from the project root (the last argument is the number of parallel processes):

```bash
python -m slicead.py5che configs/py5che_coherence.yaml data/external/py5chesim results/24_py5che_coherence/runs 6
```

Each run writes a CSV of per-window KPIs and a JSON of its checks. Finished runs are skipped, so an interrupted batch picks up where it stopped when the same command is run again; `--list` only lists the runs.

A caution for delay studies with Py5cheSim: each user moves new packets to its radio bearer every 0.05 ms (`tUdQueue` in `Cell.py`), and SimPy builds these tick times by repeated floating-point addition. The rounding decides whether a packet that arrives just before a slot boundary makes that slot. Between 38.6 and 154.2 s of simulated time (and again from about 617 s) it does not, which adds about 0.05 ms to every slice's mean delay. Notebook 24 shows this and repeats its analysis on the part of each run after 160 s.

## Layout
```
configs/        simulator scenarios (sim_*.yaml), fault scenarios (faults.yaml) and the Py5cheSim design (py5che_coherence.yaml)
src/slicead/    the package: sim/ (simulator, faults), detectors/ (online detectors, stream models), eval/ (calibration, delays), theory.py (closed-form coupling theory, finite-ARL rule, projection bound), py5che.py (experiments on Py5cheSim)
notebooks/      01-33, one experiment each (table above)
data/           external datasets (not committed; see External data)
demo/           Streamlit app, calibration script and calibration.json
tests/          pytest suite
docs/           project_reference.md (every result), theory.md (derivations)
results/        generated outputs (not committed, except the registered predictions, their outcomes and the design notes they hash)
report/         figures/ and tables/ written by the notebooks (not committed; created when a notebook runs)
```

## Conventions
- Fixed random seeds; experiments read config files and save their outputs to `results/`.
- Every detector is compared at the same simulated false-alarm rate; no point-adjusted scoring.

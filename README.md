# Quickest detection of QoS violations in 5G network slices

5G network slices (eMBB, URLLC, mMTC) share one physical resource pool, so a fault in one slice shows up in the KPIs of the others. We simulate slices as queues sharing a server, inject labelled faults, and compare detectors on **detection delay at an equal false-alarm rate** (ARL), with every threshold calibrated by simulation.

**Detectors implemented:**
- threshold (Shewhart), EWMA, per-stream CUSUM;
- coupled detectors: a shape-agnostic bank of multivariate CUSUMs, MEWMA, banks on long-run covariance and on VAR-whitened streams;
- a combined detector.

**Main finding so far.**
- Slices share slow, low-frequency noise, from traffic bursts and capacity drift.
- A coupled detector on jointly whitened latencies is **6–33× faster** than per-slice CUSUM on small slice-local faults, in every simulated setting with shared slow noise. It gives no gain where there is none.
- The size of the gain is predicted by the zero-frequency information rates converted into delays at the operating false-alarm rate.
- Independent checks (notebooks 22–24) show when slices share slow noise at all:
  - with hard partitioning, they share none;
  - with one shared scheduler and users that fade independently, they share little;
  - where a work-conserving scheduler passes a busy but unsaturated slice's spare capacity to the others, they share a lot. In Py5cheSim, G_DC (the gain's limit for long delays) is 4–5, against 15–24 in our simulator with the same estimator.

  So the gain needs a slow driver common to the slices.
- Everything here is simulation with illustrative parameters.

Everything runs on an ordinary laptop: no hardware, CPU only. A detailed, self-contained description of the project, its maths and every result is in [docs/project_reference.md](docs/project_reference.md).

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
notebooks/      01-24, one experiment each (table above)
data/           external datasets (not committed; see External data)
demo/           Streamlit app, calibration script and calibration.json
tests/          pytest suite
docs/           project_reference.md
results/        generated outputs (not committed)
report/         figures/ and tables/ written by the notebooks (not committed; created when a notebook runs)
```

## Conventions
- Fixed random seeds; experiments read config files and save their outputs to `results/`.
- Every detector is compared at the same simulated false-alarm rate; no point-adjusted scoring.

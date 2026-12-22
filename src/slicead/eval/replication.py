"""Notebook 33: how much of the joint information rate regression adjustment keeps, and a repeat of notebook 32's
15 cases on new seeds, with other CUSUM references k and other orders of the per-slice model. The two functions take
paths and plain values, so that a process pool can run one setting per process."""
import numpy as np
import pandas as pd

from slicead import theory
from slicead.detectors import CUSUM, StreamModel, VARModel, long_run_cov, stream_array
from slicead.detectors.adjusted import AdjustedStreams
from slicead.eval.confirm import pair_detector
from slicead.eval.injected import calibrate_fast
from slicead.eval.metrics import calibrate_per_stream, first_alarms
from slicead.sim import Fault, load_config, load_fault_scenarios, simulate

LAT = [(s, "latency_ms") for s in ("eMBB", "URLLC", "mMTC")]
SMALL = ("URLLC", "mMTC")


def share_kept(config, seed, n_windows=6000, n_runs=16, L=200):
    """For a fault in one small slice: the coupling G_DC and the share of the joint rate that regression adjustment
    keeps, predicted from the configuration and measured on fresh fault-free runs (Bartlett weights over L windows).
    'two': the two small slices are observed, as in the formula. 'three': eMBB too, as in the detector."""
    cfg = load_config(config)
    h, by = theory.h_statistics(cfg, L), {s.name: s for s in cfg.slices}
    D = np.array([theory.own_noise(by[o].traffic.rate_pps * cfg.slot_ms / 1000, cfg.window_slots, h["within"])
                  for o in SMALL]) * (1 + h["rel_var"])                      # in units of kappa^2 E[H]^2
    s, v = h["rel_lrv"] / D, h["rel_var"] / D
    G = theory.gains_from_snr(s)
    X = stream_array(simulate(cfg, n_windows=n_windows, n_runs=n_runs, seed=seed), LAT)
    rows = []
    for j, name in enumerate(SMALL):
        i, r = 1 - j, dict(slice=name)
        r["G_DC predicted"], r["share predicted"] = G[j], theory.one_factor_regression_share(s[j], s[i], v[i])
        for label, Y, k in (("two", X[:, :, 1:], j), ("three", X, j + 1)):
            same, slow = np.cov(Y.reshape(-1, Y.shape[2]), rowvar=False), long_run_cov(Y, L)
            r[f"G_DC measured, {label}"] = slow[k, k] * np.linalg.inv(slow)[k, k]
            r[f"share measured, {label}"] = theory.regression_share(same, slow)[k]
        r["RA rate / single-slice rate"] = r["G_DC measured, three"] * r["share measured, three"]
        rows.append(r)
    return pd.DataFrame(rows)


def replicate(config, faults, cases, seed, ks=(0.25, 0.5, 1.0), arl=1000, horizon=300):
    """Mean delays (s) of per-slice CUSUMs (AR(1) and AR(p) models), RA and the pair for each reference k, with models,
    thresholds and faulty runs on new seeds. cases: (scenario, strength, index), where the index sets the runs' seed.
    Protocol of notebook 32: 8 runs to fit, 32 to calibrate, 32 per fault; a miss counts as the horizon."""
    cfg, scen = load_config(config), load_fault_scenarios(faults, start_s=10.0)
    Xtr = stream_array(simulate(cfg, n_windows=3000, n_runs=8, seed=seed), LAT)
    Xcal = stream_array(simulate(cfg, n_windows=3000, n_runs=32, seed=seed + 1), LAT)
    ar1, arp = StreamModel().fit(Xtr), VARModel(max_p=30, diagonal=True).fit(Xtr)
    ra = AdjustedStreams("ra", 30).fit(Xtr)
    both = lambda X: np.concatenate([ra.whiten(X), ar1.whiten(X)], axis=2)
    det = {}
    for k in ks:
        d1, dp, dr = CUSUM(k), CUSUM(k), CUSUM(k)
        h1, hp, hr = (calibrate_per_stream(d, m.whiten(Xcal), arl) for d, m in ((d1, ar1), (dp, arp), (dr, ra)))
        pair = pair_detector(dr, hr[0], d1, h1[0], 3)
        det |= {("per-slice AR(1)", k): (d1, ar1.whiten, h1), ("per-slice AR(p)", k): (dp, arp.whiten, hp),
                ("RA", k): (dr, ra.whiten, hr), ("pair", k): (pair, both, calibrate_fast(pair, both(Xcal), arl))}
    rows = []
    for name, strength, idx in cases:
        f = [Fault(x.kind, x.start_s, x.factor ** strength, x.slice, x.ramp_s) for x in scen[name]]
        res = simulate(cfg, n_windows=400, n_runs=32, seed=seed + idx, faults=f)
        X, nu = stream_array(res, LAT), res.fault_window
        for (label, k), (d, whiten, h) in det.items():
            t, _ = first_alarms(d, whiten(X), h[0])
            delay = np.where((t >= nu) & (t < nu + horizon), t - nu + 1.0, horizon).astype(float)
            delay[(t >= 0) & (t < nu)] = np.nan                              # false alarm before the fault
            rows.append(dict(scenario=name, strength=strength, detector=label, k=k, delay_s=np.nanmean(delay) / 10,
                             arl=h[1]))
    return pd.DataFrame(rows)

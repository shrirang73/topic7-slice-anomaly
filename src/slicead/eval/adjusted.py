"""Delays of the two shared-noise charts of slicead.detectors.adjusted next to per-slice CUSUMs and the VAR bank
(notebook 29), on the shifted recordings of notebooks 25 and 27 and the physical faults of notebook 28."""
import numpy as np
import pandas as pd

from slicead.detectors.adjusted import AdjustedStreams
from slicead.detectors.online import CUSUM, CUSUMBank, Shewhart, candidate_directions
from slicead.detectors.preprocess import VARModel
from slicead.eval.injected import (calibrate_equal_shares, calibrate_fast, onset_segments, segment_delays,
                                   step_response)

DETECTORS = ("per-slice AR(p)", "VAR bank", "MS", "RA", "MS memoryless")


class _Raw:
    """The adjusted but unwhitened series, for the memoryless multiple-stream chart."""

    def __init__(self, model):
        self.mu, self.p, self.whiten = model.mu, 0, model.adjust


def fit_detectors(X, target_arl, max_p=30):
    """Models, whitened fault-free runs and calibrated detectors from fault-free runs X (each run's own mean
    already removed). Returns {name: dict(model, det, h, W)} and the calibration table."""
    var = VARModel(max_p=max_p).fit(X)
    ms = AdjustedStreams("ms", max_p).fit(X)
    parts = {"per-slice AR(p)": (VARModel(max_p=max_p, diagonal=True).fit(X), CUSUM(0.5)),
             "VAR bank": (var, CUSUMBank(var.residual_directions(candidate_directions(X.shape[2])), var.Sigma_e)),
             "MS": (ms, CUSUM(0.5)), "RA": (AdjustedStreams("ra", max_p).fit(X), CUSUM(0.5)),
             "MS memoryless": (_Raw(ms), Shewhart())}
    fit, calib = {}, []
    for name, (model, det) in parts.items():
        W = model.whiten(X)
        h, arl = (calibrate_fast if name == "MS memoryless" else calibrate_equal_shares)(det, W, target_arl)
        fit[name] = dict(model=model, det=det, h=h, W=W)
        calib.append(dict(detector=name, h=h, arl=arl, orders=str(getattr(model, "orders", model.p))))
    return fit, pd.DataFrame(calib)


def evaluate_adjusted(X, shifts, onsets, horizon, target_arl, max_p=30):
    """Every detector on notebook 25's primary design: models and thresholds from all runs of X, to which each
    shift (raw units) is added at each onset, zero-start. Returns (delays, calib), one row per
    (case, detector, run, onset) with the delay in windows (inf if missed)."""
    onsets = np.asarray(onsets, int)
    fit, calib = fit_detectors(X, target_arl, max_p)
    rows = []
    for c, shift in enumerate(shifts):
        for name, f in fit.items():
            seg = onset_segments(f["W"], onsets, horizon, step_response(f["model"], shift, horizon))
            rows.append(pd.DataFrame(dict(case=c, detector=name, run=np.repeat(np.arange(X.shape[0]), len(onsets)),
                                          onset=np.tile(onsets, X.shape[0]),
                                          delay_w=segment_delays(f["det"], seg, f["h"]))))
    return pd.concat(rows, ignore_index=True), calib


def evaluate_faulty_runs(fit, X1, onset, horizon):
    """Every detector on faulty runs X1 (centred with their seed's fault-free mean), zero-start at the fault."""
    rows = []
    for name, f in fit.items():
        W = f["model"].whiten(X1)[:, onset:onset + horizon]
        rows.append(pd.DataFrame(dict(detector=name, seed=np.arange(X1.shape[0]),
                                      delay_w=segment_delays(f["det"], W, f["h"]))))
    return pd.concat(rows, ignore_index=True)

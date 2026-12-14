"""Notebook 30: practical detectors on fresh runs, including the pair 'RA + per-slice' (alarm when either the
regression-adjusted chart or the per-slice CUSUMs do). Kept apart from eval.adjusted, whose hash notebook 29 checks."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from slicead import theory
from slicead.detectors.adjusted import AdjustedStreams
from slicead.detectors.online import CUSUM, CUSUMBank, Union, candidate_directions
from slicead.detectors.preprocess import VARModel, long_run_cov
from slicead.eval.injected import (calibrate_equal_shares, calibrate_fast, combined_detector, onset_segments,
                                   segment_delays, step_response)

PS, VB, RA, PAIR, COMB = "per-slice AR(p)", "VAR bank", "RA", "RA + per-slice", "per-slice + bank"
DETECTORS = (PS, VB, RA, PAIR, COMB)


def pair_detector(det_a, h_a, det_b, h_b, n_streams):
    """Union of two per-stream CUSUMs on input [a's series | b's series]. Each part is divided by its own stand-alone
    threshold; the caller calibrates the union's final factor. The parts are copies."""
    parts = []
    for i, (d, h) in enumerate(((det_a, h_a), (det_b, h_b))):
        c = CUSUM(d.k)
        c.scale = None if d.scale is None else np.array(d.scale, float)
        parts.append((c, np.arange(n_streams) + i * n_streams, h))
    return Union(parts, sizes=[n_streams, n_streams])


class FittedDetectors:
    """Models, weights and thresholds (ARL target_arl) from fault-free runs X, each run's own mean removed.
    `inputs` and `delays` apply them unchanged to any runs or shifts. calib holds the achieved ARLs."""

    def __init__(self, X, target_arl, max_p=30):
        S = X.shape[2]
        self.models = {PS: VARModel(max_p=max_p, diagonal=True).fit(X), VB: VARModel(max_p=max_p).fit(X),
                       RA: AdjustedStreams("ra", max_p).fit(X)}
        var = self.models[VB]
        self.uses = {PS: (PS,), VB: (VB,), RA: (RA,), PAIR: (RA, PS), COMB: (PS, VB)}
        W = {k: m.whiten(X) for k, m in self.models.items()}
        det = {PS: CUSUM(0.5), RA: CUSUM(0.5),
               VB: CUSUMBank(var.residual_directions(candidate_directions(S)), var.Sigma_e)}
        cal = {k: calibrate_equal_shares(d, W[k], target_arl) for k, d in det.items()}
        det[PAIR] = pair_detector(det[RA], cal[RA][0], det[PS], cal[PS][0], S)
        det[COMB] = combined_detector(det[PS], cal[PS][0], det[VB], cal[VB][0], S)
        for k in (PAIR, COMB):
            cal[k] = calibrate_fast(det[k], np.concatenate([W[m] for m in self.uses[k]], axis=2), target_arl)
        self.det, self.h = det, {k: c[0] for k, c in cal.items()}
        self.calib = pd.DataFrame([dict(detector=k, h=cal[k][0], arl=cal[k][1]) for k in DETECTORS])

    def inputs(self, X):
        W = {k: m.whiten(X) for k, m in self.models.items()}
        return {k: np.concatenate([W[m] for m in self.uses[k]], axis=2) for k in DETECTORS}

    def delays(self, X, shifts, onsets, horizon):
        """Delay (windows, inf if missed) of every detector for each shift (raw units) added to the runs X at each
        onset, zero-start: one row per (case, detector, run, onset)."""
        W, rows = self.inputs(X), []
        for c, shift in enumerate(shifts):
            R = {k: step_response(m, shift, horizon) for k, m in self.models.items()}
            for k in DETECTORS:
                resp = np.concatenate([R[m] for m in self.uses[k]], axis=1)
                d = segment_delays(self.det[k], onset_segments(W[k], onsets, horizon, resp), self.h[k])
                rows.append(pd.DataFrame(dict(case=c, detector=k, run=np.repeat(np.arange(len(X)), len(onsets)),
                                              onset=np.tile(onsets, len(X)), delay_w=d)))
        return pd.concat(rows, ignore_index=True)


def g_dc(X, L=50):
    """Zero-frequency coupling per stream, 1 / (1 - R^2_DC), from fault-free runs (each run's mean removed)."""
    S = long_run_cov(X - X.mean(axis=1, keepdims=True), L)
    return np.diag(S) * np.diag(np.linalg.inv(S))


def noise_scaled_shifts(X, target_delay, target_arl, labels, L=50):
    """Notebook 25's recipe: for each pattern (URLLC only, mMTC only, URLLC with the noise's own pattern), the
    shift whose matched single-slice CUSUM has Siegmund delay target_delay at target_arl, from fault-free runs X
    (raw units). labels: stream names, containing 'URLLC' and 'mMTC'. Returns {pattern: shift}."""
    S = long_run_cov(X - X.mean(axis=1, keepdims=True), L)
    u, m = labels.index("URLLC"), labels.index("mMTC")
    e = np.eye(len(labels))
    kl = brentq(lambda k: theory.matched_cusum_delay(k, target_arl) - target_delay, 1e-7, 100)
    out = {}
    for name, d in (("URLLC only", e[u]), ("mMTC only", e[m]), ("URLLC with the noise pattern", S[:, u] / S[u, u])):
        out[name] = np.sqrt(kl / (d**2 / np.diag(S) / 2).max()) * d
    return out

"""Detection delays for physical faults injected into Py5cheSim (notebook 28).

Every faulty run has a fault-free run of the same seed (common random numbers: identical before the fault). Models
and thresholds come from the fault-free runs; each faulty run is centred with its seed's fault-free mean, whitened
with the same models, and the detectors start from zero at the fault. Because the whitening filters are affine,
whitened(faulty) - whitened(fault-free) of the same seed is the fault's whitened signature, exactly.
"""
import numpy as np

from slicead.eval.injected import (CUSUMBank, calibrate_equal_shares, calibrate_fast, combined_detector,
                                   segment_delays, transient_delay)

PRACTICAL = ("per-slice AR(p)", "per-slice AR(p) k=0.25", "VAR bank", "combined")


def fit_fault_free(X0, target_arl, max_p=30):
    """Models and practical detectors from fault-free runs X0 (n_seeds, n_windows, n_streams), each run's own
    mean already removed. Returns a dict with arp, var, the whitened runs Wa, Wv, and the detectors
    {name: (det, h, key)} where key says which input it reads ('arp', 'var' or 'both' = [AR(p) | VAR])."""
    from slicead.detectors.online import CUSUM, candidate_directions
    from slicead.detectors.preprocess import VARModel

    S = X0.shape[2]
    arp, var = VARModel(max_p=max_p, diagonal=True).fit(X0), VARModel(max_p=max_p).fit(X0)
    Wa, Wv = arp.whiten(X0), var.whiten(X0)
    dets, calib = {}, []
    for name, k in (("per-slice AR(p)", 0.5), ("per-slice AR(p) k=0.25", 0.25)):
        d = CUSUM(k)
        h, got = calibrate_equal_shares(d, Wa, target_arl)
        dets[name] = (d, h, "arp")
        calib.append(dict(detector=name, h=h, arl=got))
    db = CUSUMBank(var.residual_directions(candidate_directions(S)), var.Sigma_e)
    hb, got = calibrate_equal_shares(db, Wv, target_arl)
    dets["VAR bank"] = (db, hb, "var")
    calib.append(dict(detector="VAR bank", h=hb, arl=got))
    ds, hs, _ = dets["per-slice AR(p)"]
    dc = combined_detector(ds, hs, db, hb, S)
    hc, got = calibrate_fast(dc, np.concatenate([Wa, Wv], axis=2), target_arl)
    dets["combined"] = (dc, hc, "both")
    calib.append(dict(detector="combined", h=hc, arl=got))
    return dict(arp=arp, var=var, Wa=Wa, Wv=Wv, dets=dets, calib=calib, p_arp=arp.p, p_var=var.p)


def _inputs(fit, X):
    Wa, Wv = fit["arp"].whiten(X), fit["var"].whiten(X)
    return {"arp": Wa, "var": Wv, "both": np.concatenate([Wa, Wv], axis=2)}


def evaluate_fault(fit, X0, X1, onset, horizon, target_arl, settle=(500, 1000), rule_mc=2000):
    """Delays of every detector for one fault.

    X0: the seeds' fault-free runs, centred (n_seeds, >= onset + horizon windows, S); X1: the same seeds' faulty
    runs centred with the same means (n_seeds, onset + horizon windows, S); identical to X0 before `onset`.
    Practical detectors use fit's thresholds. Matched detectors (oracles) are matched to the mean whitened
    signature over windows settle[0]:settle[1] after the onset: 'matched single <slice>' (AR(p) residual of that
    slice, signed) for every slice whose settled signature is not zero, and 'matched joint' (VAR residuals); each
    is calibrated to target_arl on the fault-free runs. The corrected rule (transient_delay with the
    Gaussian-theory threshold, response = the mean whitened signature) is given for every matched detector.

    Returns (delays, matched): delays has one row per (detector, seed) with delay_w (inf = missed); matched has
    one row per matched detector with its threshold, achieved ARL, model rate and the rule's prediction."""
    import pandas as pd

    from slicead import theory

    n = horizon
    I0 = _inputs(fit, X0[:, :onset + n])
    I1 = _inputs(fit, X1[:, :onset + n])
    if not np.allclose(I0["both"][:, :onset], I1["both"][:, :onset]):
        raise ValueError("faulty runs must equal the fault-free runs before the onset")
    rows = []
    seeds = np.arange(X1.shape[0])
    for name, (det, h, key) in fit["dets"].items():
        d = segment_delays(det, I1[key][:, onset:onset + n], h)
        rows.append(pd.DataFrame(dict(detector=name, seed=seeds, delay_w=d)))
    sig = {k: (I1[k] - I0[k])[:, onset:onset + n].mean(axis=0) for k in ("arp", "var")}
    Wa0, Wv0 = fit["Wa"], fit["Wv"]
    matched = []
    for j in range(X1.shape[2]):
        m = sig["arp"][settle[0]:settle[1], j].mean()
        if abs(m) < 1e-9:
            continue
        sgn = np.sign(m)
        det = CUSUMBank.matched([abs(m)], [[1.0]])
        h, got = calibrate_fast(det, sgn * Wa0[:, :, [j]], target_arl)
        d = segment_delays(det, sgn * I1["arp"][:, onset:onset + n, [j]], h)
        kl = m**2 / 2
        rule = transient_delay(det, sgn * sig["arp"][:, [j]], theory.matched_cusum_threshold(kl, target_arl),
                               n_mc=rule_mc, seed=0)
        name = f"matched single {j}"
        rows.append(pd.DataFrame(dict(detector=name, seed=seeds, delay_w=d)))
        matched.append(dict(detector=name, stream=j, h=h, arl=got, kl_model=kl, settled=m,
                            rule_mean_w=rule["mean_w"], rule_found=rule["detected"]))
    dv = sig["var"][settle[0]:settle[1]].mean(axis=0)
    Sig = fit["var"].Sigma_e
    det = CUSUMBank.matched(dv, Sig)
    h, got = calibrate_fast(det, Wv0, target_arl)
    d = segment_delays(det, I1["var"][:, onset:onset + n], h)
    kl = dv @ np.linalg.solve(Sig, dv) / 2
    rule = transient_delay(det, sig["var"], theory.matched_cusum_threshold(kl, target_arl), Sig, n_mc=rule_mc,
                           seed=0)
    rows.append(pd.DataFrame(dict(detector="matched joint", seed=seeds, delay_w=d)))
    matched.append(dict(detector="matched joint", stream=-1, h=h, arl=got, kl_model=kl, settled=np.nan,
                        rule_mean_w=rule["mean_w"], rule_found=rule["detected"]))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(matched)

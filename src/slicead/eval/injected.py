"""Detection delays for known shifts added to recorded fault-free data (notebook 25).

A sustained shift (raw units, one value per stream) that starts at window tau changes the output of a linear
whitening filter by the filter's step response from tau on, whatever the noise. So a detector's input for a
shifted copy of a run is the whitened fault-free run plus the step response, and nothing needs re-whitening
per onset. Each onset is a zero-start experiment: the detector starts from 0 at the onset and runs for
`horizon` windows.
"""
import numpy as np

from slicead.detectors.online import CUSUMBank
from slicead.eval.metrics import calibrate_threshold, first_alarms


def step_response(model, shift, horizon, pad=None):
    """Change in model.whiten(X) caused by adding `shift` (raw units) to every window of X from some window
    on, for the `horizon` windows from that window: shape (horizon, n_streams). Works for StreamModel and
    VARModel, whose whitening is affine and time-invariant; `pad` windows of unshifted history come first
    (default: the model's order plus one)."""
    shift = np.atleast_1d(np.asarray(shift, float))
    pad = getattr(model, "p", 1) + 1 if pad is None else pad
    X0 = np.broadcast_to(np.asarray(model.mu, float), (1, pad + horizon, shift.size)).copy()
    X1 = X0.copy()
    X1[:, pad:] += shift
    return model.whiten(X1)[0, pad:] - model.whiten(X0)[0, pad:]


def onset_segments(W, onsets, horizon, response=None):
    """Zero-start segments of the whitened runs W (n_runs, n_windows, n_streams), one per run and onset, with
    the step response (horizon, n_streams) added if given. Shape (n_runs * n_onsets, horizon, n_streams),
    run-major (all onsets of run 0 first)."""
    onsets = np.asarray(onsets, int)
    if onsets.min() < 0 or onsets.max() + horizon > W.shape[1]:
        raise ValueError("every segment must lie inside the runs")
    seg = W[:, onsets[:, None] + np.arange(horizon)[None, :]]       # (n_runs, n_onsets, horizon, n_streams)
    if response is not None:
        seg = seg + np.asarray(response, float)[None, None]
    return seg.reshape(-1, horizon, W.shape[2])


def segment_delays(det, segments, h):
    """Delay in windows of a zero-start detector on each segment (1 = alarm in the segment's first window),
    inf when it does not alarm within the segment."""
    t, _ = first_alarms(det, segments, h)
    return np.where(t >= 0, t + 1.0, np.inf)


def summarize_segment_delays(delays, horizon):
    """Share detected within the horizon, conditional mean delay with misses counted as the horizon (a lower
    bound on the true mean when anything is missed) and median delay (inf if more than half are missed)."""
    d = np.asarray(delays, float)
    return dict(n=d.size, detected=np.isfinite(d).mean(), mean_w=np.minimum(d, horizon).mean(),
                median_w=np.median(d))


def detector_counts(det, Z, hs):
    """Number of alarms of det on fault-free Z (restarted after every alarm, as in eval.arl_with_restarts) at
    each threshold in hs, from one pass over Z: shape (len(hs),). Uses the detector's own update and clear."""
    R, N, S = Z.shape
    hs = np.atleast_1d(np.asarray(hs, float))
    thr = np.repeat(hs, R)
    det.reset(len(hs) * R, S)
    counts = np.zeros(len(hs) * R, int)
    for n in range(N):
        score, _ = det.update(np.tile(Z[:, n], (len(hs), 1)))
        hit = np.flatnonzero(score >= thr)
        if hit.size:
            counts[hit] += 1
            det.clear(hit)
    return counts.reshape(len(hs), R).sum(axis=1)


def component_counts(det, Z, hs):
    """Alarms of each component of a CUSUM (each stream, two-sided) or a CUSUMBank (each candidate) run on its
    own and restarted after its own alarms, unscaled. hs: thresholds, shape (K,) for all components or
    (K, n_components). Returns counts of shape (K, n_components), from one pass over Z."""
    R, N, S = Z.shape
    bank = isinstance(det, CUSUMBank)
    C = det.A.shape[1] if bank else S
    hs = np.asarray(hs, float)
    hs = np.broadcast_to(hs[:, None] if hs.ndim == 1 else hs, (len(hs), C))
    thr = np.repeat(hs, R, axis=0)                                   # row k * R + r: threshold set k, run r
    counts = np.zeros(thr.shape, int)
    if bank:
        W = np.zeros(thr.shape)
        for n in range(N):
            W = np.maximum(0.0, W + np.tile(Z[:, n] @ det.A - det.k, (len(hs), 1)))
            hit = W >= thr
            if hit.any():
                counts += hit
                W[hit] = 0.0
    else:
        up, dn = np.zeros(thr.shape), np.zeros(thr.shape)
        for n in range(N):
            z = np.tile(Z[:, n], (len(hs), 1))
            up = np.maximum(0.0, up + z - det.k)
            dn = np.maximum(0.0, dn - z - det.k)
            hit = np.maximum(up, dn) >= thr
            if hit.any():
                counts += hit
                up[hit] = 0.0
                dn[hit] = 0.0
    return counts.reshape(len(hs), R, C).sum(axis=1)


def _search(count_fn, n_comp, total, target_arl, tol, n_grid, max_refine):
    """Thresholds (one per component) whose ARL total / count is within tol (log scale) of target_arl. A
    geometric grid brackets each crossing, then linear grids refine it; count_fn maps a (K, n_comp) grid to
    counts. The ARL is non-decreasing in the threshold (as eval.calibrate_threshold assumes)."""
    def arl(c):
        return np.where(c > 0, total / np.maximum(c, 1), np.inf)

    grid = np.repeat(2.0 ** np.arange(-3, 15)[:, None], n_comp, axis=1)
    a = arl(count_fn(grid))
    if not (a[-1] >= target_arl).all():
        raise RuntimeError("could not bracket the target ARL")
    h, got = np.full(n_comp, np.nan), np.full(n_comp, np.nan)
    lo, hi = np.zeros(n_comp), np.zeros(n_comp)
    for c in range(n_comp):
        i = int(np.argmax(a[:, c] >= target_arl))
        lo[c], hi[c] = (grid[i - 1, c] if i > 0 else 0.0), grid[i, c]
    for _ in range(max_refine):
        grid = lo + (hi - lo) * np.linspace(0, 1, n_grid + 2)[1:-1, None]
        a = arl(count_fn(grid))
        for c in np.flatnonzero(np.isnan(h)):
            ok = np.flatnonzero(np.abs(np.log(a[:, c] / target_arl)) < tol)
            if ok.size:
                k = ok[len(ok) // 2]
                h[c], got[c] = grid[k, c], a[k, c]
                continue
            below = np.flatnonzero(a[:, c] < target_arl)
            if below.size:
                lo[c] = grid[below[-1], c]
            above = np.flatnonzero((a[:, c] >= target_arl) & (grid[:, c] > lo[c]))
            if above.size:
                hi[c] = grid[above[0], c]
        if not np.isnan(h).any():
            break
    for c in np.flatnonzero(np.isnan(h)):         # no threshold within tol (the count jumps past the target)
        h[c] = hi[c]                              # the smallest threshold found whose ARL is at least the target
        got[c] = arl(count_fn(np.full((1, n_comp), hi[c])))[0, c]
    return h, got


def calibrate_fast(det, Z, target_arl, tol=0.01, n_grid=24, max_refine=8):
    """Same contract as eval.calibrate_threshold (a threshold whose ARL with restarts on fault-free Z is within
    tol of target_arl on a log scale; returns (h, achieved ARL)), but evaluates a grid of thresholds per pass
    over Z. Any threshold on the plateau of the right alarm count qualifies, so h can differ slightly from the
    bisection's; the achieved ARL is the same."""
    R, N = Z.shape[:2]
    h, got = _search(lambda g: detector_counts(det, Z, g[:, 0])[:, None], 1, R * N, target_arl, tol, n_grid,
                     max_refine)
    return float(h[0]), float(got[0])


def calibrate_equal_shares(det, Z, target_arl, component_arl=None, fast=True):
    """Calibrate a detector that takes the maximum over components (a CUSUM's streams, or a CUSUMBank's
    candidates): each component alone first gets the threshold with ARL `component_arl` (default target_arl)
    and det.scale is set to these, then one factor c brings the whole detector to target_arl.
    Returns (c, achieved ARL); det.scale is left set.

    eval.calibrate_per_stream and eval.calibrate_bank give each component n_components x target_arl instead.
    That needs many more fault-free windows than about n_components x target_arl; with fewer, a component's
    ARL is set by one or two alarms (or none), so the shares are noise.

    fast=True finds all components' thresholds together (component_counts) and the final factor with
    calibrate_fast; fast=False uses eval.calibrate_threshold throughout (slower, same contract)."""
    comp = target_arl if component_arl is None else component_arl
    det.scale = None
    bank = isinstance(det, CUSUMBank)
    if fast:
        R, N = Z.shape[:2]
        n_comp = det.n_components if bank else Z.shape[2]
        scale, _ = _search(lambda g: component_counts(det, Z, g), n_comp, R * N, comp, 0.01, 24, 8)
        det.scale = scale
        return calibrate_fast(det, Z, target_arl)
    if bank:
        scale = [calibrate_threshold(det.subset(i), Z, comp)[0] for i in range(det.n_components)]
    else:
        scale = [calibrate_threshold(det, Z[:, :, [j]], comp)[0] for j in range(Z.shape[2])]
    det.scale = np.array(scale)
    return calibrate_threshold(det, Z, target_arl)


def evaluate_shifts(X, halves, shifts, onsets, horizon, target_arl, max_p=30, transfer=True):
    """Detection delays for known sustained shifts added to recorded fault-free runs (notebook 25).

    X: fault-free data (n_runs, n_windows, n_streams), with whatever baseline is wanted already removed.
    halves: list of (name, train_runs, test_runs), run indices into X. Models are fitted on the training runs
    and applied to the test runs, to which the shifts are added at each onset (zero-start, `horizon` windows).
    shifts: list of (shift, best), shift in raw units (one value per stream), best the stream the matched
    single-stream detector watches.

    Models: AR(1) per stream (StreamModel), AR(p) per stream (VARModel diagonal) and VAR(p) (order by BIC up to
    max_p). Detectors:
    - 'matched single': one-sided CUSUM on stream `best`'s AR(p) residual, matched to its steady-state shift;
    - 'matched joint': one-sided CUSUM on the VAR residuals, matched to their steady-state shift;
    - 'per-slice AR(p)', 'per-slice AR(1)': two-sided CUSUM (k = 0.5) on each stream's residual, equal shares;
    - 'VAR bank': CUSUMBank over candidate_directions (k = 0.5) on the VAR residuals, equal shares.
    Every threshold gives target_arl on the fault-free test runs ('test'); with transfer=True the practical
    detectors are also calibrated on the training runs ('transfer'), as a deployed detector would be.

    Returns (delays, calib): one row per (half, case, detector, calibration, test run, onset) with the delay in
    windows (inf if missed), and one row per calibration with the threshold, the ARL on the calibration runs and
    on the fault-free test runs, the model orders and (matched detectors) the model's information rate."""
    import pandas as pd

    from slicead.detectors.online import CUSUM, candidate_directions
    from slicead.detectors.preprocess import StreamModel, VARModel
    from slicead.eval.metrics import arl_with_restarts

    onsets = np.asarray(onsets, int)
    delays, calib = [], []
    for name, tr, te in halves:
        Xtr, Xte = X[np.asarray(tr)], X[np.asarray(te)]
        models = {"ar1": StreamModel().fit(Xtr), "arp": VARModel(max_p=max_p, diagonal=True).fit(Xtr),
                  "var": VARModel(max_p=max_p).fit(Xtr)}
        Wtr = {k: m.whiten(Xtr) for k, m in models.items()}
        Wte = {k: m.whiten(Xte) for k, m in models.items()}
        var, arp = models["var"], models["arp"]
        info = dict(half=name, p_arp=arp.p, p_var=var.p)
        practical = []
        for det_name, key in (("per-slice AR(p)", "arp"), ("per-slice AR(1)", "ar1"), ("VAR bank", "var")):
            for cal, W in (("test", Wte[key]), ("transfer", Wtr[key])) if transfer else (("test", Wte[key]),):
                det = (CUSUMBank(var.residual_directions(candidate_directions(X.shape[2])), var.Sigma_e)
                       if key == "var" else CUSUM(0.5))
                h, arl_cal = calibrate_equal_shares(det, W, target_arl)
                calib.append(dict(info, case=-1, detector=det_name, calibration=cal, h=h, arl_cal=arl_cal,
                                  arl_test=arl_with_restarts(det, Wte[key], h), kl_model=np.nan))
                practical.append((det_name, cal, det, h, key))
        for c, (shift, best) in enumerate(shifts):
            shift = np.asarray(shift, float)
            resp = {k: step_response(m, shift, horizon) for k, m in models.items()}
            d1 = arp.residual_directions(shift / arp.sd)[0, best]
            dv = var.residual_directions(shift / var.sd)[0]
            matched = (("matched single", CUSUMBank.matched([d1], [[1.0]]), "arp", [best], d1**2 / 2),
                       ("matched joint", CUSUMBank.matched(dv, var.Sigma_e), "var", list(range(X.shape[2])),
                        dv @ np.linalg.solve(var.Sigma_e, dv) / 2))
            runs = []
            for det_name, det, key, cols, kl in matched:
                h, arl_cal = calibrate_fast(det, Wte[key][:, :, cols], target_arl)
                calib.append(dict(info, case=c, detector=det_name, calibration="test", h=h, arl_cal=arl_cal,
                                  arl_test=arl_cal, kl_model=kl))
                seg = onset_segments(Wte[key][:, :, cols], onsets, horizon, resp[key][:, cols])
                runs.append((det_name, "test", segment_delays(det, seg, h)))
            for det_name, cal, det, h, key in practical:
                seg = onset_segments(Wte[key], onsets, horizon, resp[key])
                runs.append((det_name, cal, segment_delays(det, seg, h)))
            run_ids = np.repeat(np.asarray(te), len(onsets))
            onset_ids = np.tile(onsets, len(te))
            for det_name, cal, d in runs:
                delays.append(pd.DataFrame(dict(half=name, case=c, detector=det_name, calibration=cal,
                                                run=run_ids, onset=onset_ids, delay_w=d)))
    return pd.concat(delays, ignore_index=True), pd.DataFrame(calib)


def combined_detector(det_slice, h_slice, det_bank, h_bank, n_streams):
    """The combined detector of notebook 14 for residual input [AR(p) residuals | VAR residuals]: per-slice
    CUSUMs on the first n_streams columns and the VAR bank on the rest, each part divided by its own
    stand-alone threshold (so each part has an equal share of the false-alarm budget). The caller calibrates the
    union's final factor. The parts are copies; det_slice and det_bank are not changed."""
    from slicead.detectors.online import CUSUM, Union

    s = CUSUM(det_slice.k)
    s.scale = None if det_slice.scale is None else np.array(det_slice.scale, float)
    b = CUSUMBank(det_bank.directions, det_bank.Sigma, det_bank.k)
    b.scale = None if det_bank.scale is None else np.array(det_bank.scale, float)
    cols = np.arange(n_streams)
    return Union([(s, cols, h_slice), (b, cols + n_streams, h_bank)], sizes=[n_streams, det_bank.n_components])


def evaluate_combined(X, shifts, onsets, horizon, target_arl, max_p=30):
    """Notebook 25's practical detectors and the combined detector on the same shifted runs (primary design:
    models and thresholds from all runs of X, which also receive the shifts).

    Detectors: 'per-slice AR(p)' and 'VAR bank' exactly as in evaluate_shifts (equal shares at target_arl),
    and 'combined': their union (combined_detector), with each part at its stand-alone threshold and one final
    factor that brings the union to target_arl. shifts: list of (shift, best) as in evaluate_shifts (best is
    not used).

    Returns (delays, calib) in the layout of evaluate_shifts (half = 'all', calibration = 'test')."""
    import pandas as pd

    from slicead.detectors.online import CUSUM, candidate_directions
    from slicead.detectors.preprocess import VARModel
    from slicead.eval.metrics import arl_with_restarts

    onsets = np.asarray(onsets, int)
    S = X.shape[2]
    arp, var = VARModel(max_p=max_p, diagonal=True).fit(X), VARModel(max_p=max_p).fit(X)
    Wa, Wv = arp.whiten(X), var.whiten(X)
    W = np.concatenate([Wa, Wv], axis=2)
    info = dict(half="all", p_arp=arp.p, p_var=var.p, case=-1, calibration="test", kl_model=np.nan)
    ds = CUSUM(0.5)
    hs, arl_s = calibrate_equal_shares(ds, Wa, target_arl)
    db = CUSUMBank(var.residual_directions(candidate_directions(S)), var.Sigma_e)
    hb, arl_b = calibrate_equal_shares(db, Wv, target_arl)
    dc = combined_detector(ds, hs, db, hb, S)
    hc, arl_c = calibrate_fast(dc, W, target_arl)
    calib = [dict(info, detector="per-slice AR(p)", h=hs, arl_cal=arl_s, arl_test=arl_s),
             dict(info, detector="VAR bank", h=hb, arl_cal=arl_b, arl_test=arl_b),
             dict(info, detector="combined", h=hc, arl_cal=arl_c, arl_test=arl_with_restarts(dc, W, hc))]
    dets = (("per-slice AR(p)", ds, hs, slice(0, S)), ("VAR bank", db, hb, slice(S, 2 * S)),
            ("combined", dc, hc, slice(0, 2 * S)))
    run_ids = np.repeat(np.arange(X.shape[0]), len(onsets))
    onset_ids = np.tile(onsets, X.shape[0])
    delays = []
    for c, (shift, _) in enumerate(shifts):
        shift = np.asarray(shift, float)
        resp = np.concatenate([step_response(arp, shift, horizon), step_response(var, shift, horizon)], axis=1)
        for det_name, det, h, cols in dets:
            seg = onset_segments(W[:, :, cols], onsets, horizon, resp[:, cols])
            delays.append(pd.DataFrame(dict(half="all", case=c, detector=det_name, calibration="test",
                                            run=run_ids, onset=onset_ids, delay_w=segment_delays(det, seg, h))))
    return pd.concat(delays, ignore_index=True), pd.DataFrame(calib)


def transient_delay(det, response, h, Sigma=None, n_mc=2000, horizon=None, seed=0):
    """The corrected delay rule (notebook 27): a detector's zero-start delay on Gaussian white innovations plus
    the exact whitened response of the fault, by Monte Carlo.

    The registered rule (Siegmund at the Bartlett long-run rate) assumes the whitened shift is constant. After a
    linear whitening filter a step is not: its first windows carry the innovation-sized jump (a burst), and then
    it settles to the model's own long-run rate. This rule keeps the burst and the model rate and assumes only
    that the innovations are Gaussian and white with correlation `Sigma` (identity if None).

    det: a detector with the eval.metrics.first_alarms interface; response: (horizon, n_streams) change in its
    input caused by the fault (eval.injected.step_response, or a measured signature whitened); h: threshold.
    Returns summarize_segment_delays of n_mc simulated segments (misses count as the horizon in the mean)."""
    response = np.asarray(response, float)
    horizon = response.shape[0] if horizon is None else horizon
    S = response.shape[1]
    L = np.eye(S) if Sigma is None else np.linalg.cholesky(np.asarray(Sigma, float))
    rng = np.random.default_rng(seed)
    seg = rng.standard_normal((n_mc, horizon, S)) @ L.T + response[None, :horizon]
    return summarize_segment_delays(segment_delays(det, seg, h), horizon)

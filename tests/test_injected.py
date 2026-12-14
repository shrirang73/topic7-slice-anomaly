"""Tests for slicead.eval.injected: known shifts added to recorded fault-free runs."""
import numpy as np
import pytest

from slicead.detectors import CUSUM, CUSUMBank, StreamModel, VARModel, candidate_directions
from slicead.eval import arl_with_restarts, first_alarms
from slicead.eval.injected import (calibrate_equal_shares, calibrate_fast, component_counts, detector_counts,
                                   onset_segments, segment_delays, step_response,
                                   summarize_segment_delays)


def var1_runs(n_runs=4, T=2000, seed=0):
    """A coupled VAR(1) with different means and scales per stream."""
    rng = np.random.default_rng(seed)
    A = np.array([[0.8, 0.0, 0.0], [0.3, 0.5, 0.0], [0.2, 0.1, 0.4]])
    X = np.zeros((n_runs, T, 3))
    for t in range(1, T):
        X[:, t] = X[:, t - 1] @ A.T + rng.standard_normal((n_runs, 3))
    return X * np.array([5.0, 0.2, 1.0]) + np.array([20.0, 0.8, 2.3])


@pytest.fixture(scope="module")
def data():
    X = var1_runs()
    return X, {"ar1": StreamModel().fit(X), "arp": VARModel(max_p=5, diagonal=True).fit(X),
               "var": VARModel(max_p=5).fit(X)}


@pytest.mark.parametrize("name", ["ar1", "arp", "var"])
def test_step_response_matches_whitening_a_shifted_run(data, name):
    X, models = data
    model, shift, tau, H = models[name], np.array([0.0, 0.05, 0.3]), 500, 200
    Xs = X.copy()
    Xs[:, tau:] += shift
    direct = model.whiten(Xs)[:, tau:tau + H] - model.whiten(X)[:, tau:tau + H]
    r = step_response(model, shift, H)
    assert np.allclose(direct, r[None], atol=1e-10)


@pytest.mark.parametrize("name", ["ar1", "var"])
def test_step_response_settles_at_the_residual_shift(data, name):
    _, models = data
    model, shift = models[name], np.array([1.0, 0.1, -0.5])
    r = step_response(model, shift, 50)
    if name == "var":
        assert np.allclose(r[-1], model.residual_directions(shift / model.sd)[0])
    else:
        assert np.allclose(r[-1], (1 - model.phi) * shift / model.sd_e)


def test_onset_segments_equal_whitened_shifted_runs(data):
    X, models = data
    var, shift, H, onsets = models["var"], np.array([0.5, 0.02, 0.0]), 300, [100, 700, 1500]
    seg = onset_segments(var.whiten(X), onsets, H, step_response(var, shift, H))
    assert seg.shape == (X.shape[0] * len(onsets), H, 3)
    for k, tau in enumerate(onsets):
        Xs = X.copy()
        Xs[:, tau:] += shift
        expect = var.whiten(Xs)[:, tau:tau + H]
        assert np.allclose(seg[k::len(onsets)], expect, atol=1e-10)   # run-major order


def test_onset_segments_must_fit_inside_the_runs(data):
    X, models = data
    W = models["var"].whiten(X)
    with pytest.raises(ValueError):
        onset_segments(W, [X.shape[1] - 10], 20)


def test_segment_delays_count_the_first_window_as_one():
    seg = np.zeros((3, 10, 1))
    seg[0, 0] = 100.0              # alarm at once
    seg[1, 4:] = 100.0             # alarm in the fifth window
    det = CUSUMBank([[1.0]], [[1.0]])
    d = segment_delays(det, seg, 5.0)
    assert d[0] == 1 and d[1] == 5 and np.isinf(d[2])
    t, _ = first_alarms(det, seg, 5.0)
    assert np.array_equal(np.where(t >= 0, t + 1.0, np.inf), d)


def test_summary_caps_misses_at_the_horizon():
    s = summarize_segment_delays([1.0, 3.0, np.inf, np.inf], horizon=10)
    assert s["n"] == 4 and s["detected"] == 0.5
    assert s["mean_w"] == pytest.approx((1 + 3 + 10 + 10) / 4)
    assert np.isinf(s["median_w"])
    assert summarize_segment_delays([1.0, 2.0, 4.0], 10)["median_w"] == 2.0


@pytest.mark.parametrize("kind", ["cusum", "bank"])
def test_equal_shares_reach_the_target_arl(kind):
    rng = np.random.default_rng(1)
    Z = rng.standard_normal((4, 5000, 3)) * np.array([1.0, 1.0, 2.0])   # the third stream is noisier
    det = CUSUM(0.5) if kind == "cusum" else CUSUMBank(candidate_directions(3), np.eye(3))
    c, arl = calibrate_equal_shares(det, Z, 500)
    assert abs(np.log(arl / 500)) < 0.01 + 1e-9
    assert len(det.scale) == (3 if kind == "cusum" else 20)
    assert arl_with_restarts(det, Z, c) == pytest.approx(arl)
    if kind == "cusum":
        assert det.scale[2] > det.scale[0] and det.scale[2] > det.scale[1]   # the noisier stream needs more


def white(seed, scales=(1.0, 1.0, 2.0), n_runs=3, T=3000):
    return np.random.default_rng(seed).standard_normal((n_runs, T, 3)) * np.array(scales)


@pytest.mark.parametrize("kind", ["cusum", "bank", "matched"])
def test_detector_counts_match_arl_with_restarts(kind):
    Z = white(2)
    det = {"cusum": CUSUM(0.5), "bank": CUSUMBank(candidate_directions(3), np.eye(3)),
           "matched": CUSUMBank.matched([0.3, 0.0, 0.2], np.eye(3))}[kind]
    if kind == "cusum":
        det.scale = np.array([1.0, 1.1, 2.0])
    hs = np.array([1.0, 2.5, 4.0, 6.0])
    counts = detector_counts(det, Z, hs)
    for h, c in zip(hs, counts):
        arl = arl_with_restarts(det, Z, h)
        assert (np.isinf(arl) and c == 0) or arl == pytest.approx(Z.shape[0] * Z.shape[1] / c)


@pytest.mark.parametrize("kind", ["cusum", "bank"])
def test_component_counts_match_each_component_alone(kind):
    Z = white(3)
    det = CUSUM(0.5) if kind == "cusum" else CUSUMBank(candidate_directions(3)[:5], np.eye(3), k=[0.5, 0.4, 0.5, 0.6, 0.5])
    n_comp = 3 if kind == "cusum" else 5
    hs = np.array([[2.0 + 0.5 * c + k for c in range(n_comp)] for k in range(3)])     # different per component
    counts = component_counts(det, Z, hs)
    total = Z.shape[0] * Z.shape[1]
    for c in range(n_comp):
        part = det.subset(c) if kind == "bank" else det
        Zc = Z if kind == "bank" else Z[:, :, [c]]
        for k in range(3):
            arl = arl_with_restarts(part, Zc, hs[k, c])
            assert (np.isinf(arl) and counts[k, c] == 0) or arl == pytest.approx(total / counts[k, c])


@pytest.mark.parametrize("kind", ["cusum", "bank"])
def test_fast_calibration_keeps_the_contract(kind):
    Z = white(4)
    det = CUSUM(0.5) if kind == "cusum" else CUSUMBank(candidate_directions(3), np.eye(3))
    h, arl = calibrate_fast(det, Z, 300)
    assert abs(np.log(arl / 300)) < 0.01 + 1e-9 and arl_with_restarts(det, Z, h) == pytest.approx(arl)
    c_fast, arl_fast = calibrate_equal_shares(det, Z, 300, fast=True)
    scale_fast = det.scale.copy()
    assert arl_with_restarts(det, Z, c_fast) == pytest.approx(arl_fast)
    assert abs(np.log(arl_fast / 300)) < 0.01 + 1e-9
    c_slow, arl_slow = calibrate_equal_shares(det, Z, 300, fast=False)
    assert arl_slow == pytest.approx(arl_fast)
    assert np.allclose(scale_fast, det.scale, rtol=0.1)       # same plateaus, so close thresholds
    assert c_fast == pytest.approx(c_slow, rel=0.1)


def test_evaluate_shifts_structure_and_a_huge_shift():
    from slicead.eval.injected import evaluate_shifts
    X = var1_runs(n_runs=4, T=1500, seed=5)
    halves = [("A", [0, 1], [2, 3]), ("B", [2, 3], [0, 1])]
    shifts = [(np.array([0.0, 0.05, 0.0]), 1), (np.array([0.0, 50.0, 0.0]), 1)]     # URLLC sd 0.2: tiny and huge
    delays, calib = evaluate_shifts(X, halves, shifts, onsets=[100, 600], horizon=300, target_arl=200, max_p=5)
    assert len(delays) == 2 * 2 * (2 + 3 * 2) * 2 * 2
    assert set(delays.detector) == {"matched single", "matched joint", "per-slice AR(p)", "per-slice AR(1)", "VAR bank"}
    huge = delays[delays.case == 1]
    assert (huge.delay_w == 1).all()
    test = calib[calib.calibration == "test"]
    usual = test[test.case != 1]
    assert (np.abs(np.log(usual.arl_cal / 200)) < 0.01 + 1e-9).all()
    assert (test[test.case == 1].arl_cal >= 200).all()     # matched to a huge shift: no false alarm at any h > 0
    assert np.allclose(test.arl_test, test.arl_cal)
    assert set(calib[calib.calibration == "transfer"].detector) == {"per-slice AR(p)", "per-slice AR(1)", "VAR bank"}
    assert sorted(delays.run.unique()) == [0, 1, 2, 3] and sorted(delays.onset.unique()) == [100, 600]


def test_combined_alarms_when_either_part_does(data):
    from slicead.eval.injected import combined_detector
    X, models = data
    arp, var = models["arp"], models["var"]
    Wa, Wv = arp.whiten(X), var.whiten(X)
    ds = CUSUM(0.5)
    hs, _ = calibrate_equal_shares(ds, Wa, 100)
    db = CUSUMBank(var.residual_directions(candidate_directions(3)), var.Sigma_e)
    hb, _ = calibrate_equal_shares(db, Wv, 100)
    dc = combined_detector(ds, hs, db, hb, 3)
    W = np.concatenate([Wa, Wv], axis=2)
    ts, _ = first_alarms(ds, Wa, hs)
    tb, _ = first_alarms(db, Wv, hb)
    tc, which = first_alarms(dc, W, 1.0)
    never = np.iinfo(np.int64).max
    expect = np.minimum(np.where(ts >= 0, ts, never), np.where(tb >= 0, tb, never))
    assert np.array_equal(np.where(tc >= 0, tc, never), expect)
    part = [dc.decode(int(w))[0] for w, t in zip(which, tc) if t >= 0]
    assert set(part) <= {0, 1}
    assert np.array_equal(ds.scale, dc.parts[0][0].scale) and dc.parts[0][0] is not ds    # copies, unchanged


def test_evaluate_combined_reproduces_evaluate_shifts():
    from slicead.eval.injected import evaluate_combined, evaluate_shifts
    X = var1_runs(n_runs=3, T=1500, seed=6)
    shifts = [(np.array([0.0, 0.1, 0.0]), 1), (np.array([0.0, 0.0, 1.0]), 2)]
    kw = dict(onsets=[100, 600], horizon=300, target_arl=200, max_p=5)
    d0, _ = evaluate_shifts(X, [("all", [0, 1, 2], [0, 1, 2])], shifts, transfer=False, **kw)
    d1, c1 = evaluate_combined(X, shifts, **kw)
    for det in ("per-slice AR(p)", "VAR bank"):
        a = d0[d0.detector == det].sort_values(["case", "run", "onset"]).delay_w.to_numpy()
        b = d1[d1.detector == det].sort_values(["case", "run", "onset"]).delay_w.to_numpy()
        assert np.array_equal(a, b)
    # 4500 windows: one alarm more or less moves the ARL by about 5%, so the search may fall back to the smallest
    # threshold whose ARL is at least the target
    assert ((c1.arl_cal >= 200 * 0.99) & (c1.arl_cal < 200 * 1.06)).all()
    assert np.allclose(c1.arl_test, c1.arl_cal)
    assert len(d1) == 2 * 3 * 3 * 2


def test_transient_delay_matches_siegmund_for_a_constant_shift():
    from slicead import theory
    from slicead.detectors.online import CUSUMBank
    from slicead.eval.injected import transient_delay
    mu = 0.5
    det = CUSUMBank.matched([mu], [[1.0]])
    h = theory.matched_cusum_threshold(mu**2 / 2, 1000)
    r = transient_delay(det, np.full((400, 1), mu), h, n_mc=4000, seed=1)
    assert r["detected"] == 1.0
    assert abs(r["mean_w"] / theory.matched_cusum_delay(mu**2 / 2, 1000) - 1) < 0.1


def test_transient_delay_burst_shortens_the_delay():
    from slicead.detectors.online import CUSUMBank
    from slicead.eval.injected import transient_delay
    det = CUSUMBank.matched([0.2], [[1.0]])
    flat = np.full((1000, 1), 0.2)
    burst = flat.copy()
    burst[:5] = 2.0
    a = transient_delay(det, flat, 12.0, n_mc=1500, seed=2)["mean_w"]
    b = transient_delay(det, burst, 12.0, n_mc=1500, seed=2)["mean_w"]
    assert b < 0.8 * a

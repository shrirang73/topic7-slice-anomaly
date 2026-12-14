"""Checks of the RA + per-slice pair and the frozen evaluation on synthetic data with a shared factor."""
import numpy as np
import pytest
from test_adjusted import shared_noise

from slicead.eval.adjusted import evaluate_adjusted
from slicead.eval.confirm import COMB, DETECTORS, PAIR, PS, RA, VB, FittedDetectors, g_dc, noise_scaled_shifts
from slicead.eval.injected import evaluate_combined
from slicead.eval.metrics import arl_with_restarts

ONSETS, H, ARL = np.arange(100, 2600, 250), 300, 300
LOCAL, SHARED = np.array([0.0, 1.0, 0.0]), np.array([1.5, 1.5, 0.0])


@pytest.fixture(scope="module")
def setup():
    X = shared_noise([1.0, 1.0, 0.0])
    f = FittedDetectors(X, ARL, 5)
    return X, f, f.delays(X, [LOCAL, SHARED], ONSETS, H)


def mean(D, case, det):
    return np.minimum(D[(D.case == case) & (D.detector == det)].delay_w, H).mean()


def test_every_detector_is_calibrated(setup):
    _, f, _ = setup
    assert set(f.calib.detector) == set(DETECTORS)
    assert f.calib.arl.between(0.9 * ARL, 1.1 * ARL).all()


def test_single_detectors_and_combined_equal_the_earlier_code(setup):
    X, _, D = setup
    A, _ = evaluate_adjusted(X, [LOCAL, SHARED], ONSETS, H, ARL, 5)
    C, _ = evaluate_combined(X, [(LOCAL, 1), (SHARED, 1)], ONSETS, H, ARL, 5)
    for old, mine, theirs in ((A, PS, PS), (A, VB, VB), (A, RA, RA), (C, COMB, "combined")):
        a, b = (x[x.detector == n].sort_values(["case", "run", "onset"]).delay_w.to_numpy() for x, n in ((D, mine), (old, theirs)))
        assert np.array_equal(a, b), mine


def test_pair_alarms_when_a_part_does(setup):
    """With the final factor set to 1 (no correction), the pair's delay is the smaller of its parts' delays."""
    X, f, D = setup
    g = FittedDetectors(X, ARL, 5)
    g.h[PAIR] = 1.0
    d = g.delays(X, [LOCAL, SHARED], ONSETS, H).pivot_table(index=["case", "run", "onset"], columns="detector", values="delay_w", dropna=False)
    assert np.array_equal(d[PAIR], np.minimum(d[RA], d[PS]))
    assert f.h[PAIR] > 1                                      # two parts share the budget: higher thresholds


def test_pair_keeps_the_gain(setup):
    _, _, D = setup
    assert mean(D, 0, PAIR) < mean(D, 0, PS) and mean(D, 0, PAIR) < 1.25 * mean(D, 0, RA)


def test_pair_removes_the_blind_spot():
    """Fast shared noise (phi = 0) and a fault with its pattern: RA subtracts most of the fault, per-slice sees it."""
    X = shared_noise([1.0, 1.0, 0.0], phi=0.0)
    D = FittedDetectors(X, ARL, 5).delays(X, [np.array([1.0, 1.0, 0.0])], ONSETS, H)
    assert mean(D, 0, RA) > 1.5 * mean(D, 0, PS) and mean(D, 0, PAIR) < 1.35 * mean(D, 0, PS)


def test_frozen_detectors_keep_their_false_alarm_rate_on_the_same_process(setup):
    _, f, _ = setup
    W = f.inputs(shared_noise([1.0, 1.0, 0.0], seed=5))
    for k in DETECTORS:
        assert ARL / 1.6 < arl_with_restarts(f.det[k], W[k], f.h[k]) < 1.6 * ARL, k


def test_coupling_and_shift_recipe(setup):
    X = setup[0]
    g = g_dc(X)
    assert g[1] > 2 and g[2] < 1.1
    s = noise_scaled_shifts(X, 30, 1000, ["eMBB", "URLLC", "mMTC"])
    assert s["URLLC only"][0] == 0 and s["URLLC only"][1] > 0 and s["URLLC with the noise pattern"][0] > 0
    assert noise_scaled_shifts(X, 100, 1000, ["eMBB", "URLLC", "mMTC"])["URLLC only"][1] < s["URLLC only"][1]

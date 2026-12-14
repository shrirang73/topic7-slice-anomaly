"""Checks of slicead.eval.faults on synthetic runs with a known step."""
import numpy as np
import pytest

from slicead.eval.faults import evaluate_fault, fit_fault_free


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(3)
    R, N, S = 6, 3000, 3
    e = rng.standard_normal((R, N, S))
    X0 = np.zeros_like(e)
    for t in range(1, N):
        X0[:, t] = 0.6 * X0[:, t - 1] + e[:, t]
    X0 -= X0.mean(axis=1, keepdims=True)
    fit = fit_fault_free(X0, 300, max_p=3)
    return X0, fit


def test_calibrated_practical_detectors(setup):
    _, fit = setup
    assert {c["detector"] for c in fit["calib"]} == {"per-slice AR(p)", "per-slice AR(p) k=0.25", "VAR bank",
                                                      "combined"}
    for c in fit["calib"]:
        assert 0.9 * 300 <= c["arl"] <= 1.1 * 300, c


def test_step_fault_is_found_and_rule_is_close(setup):
    X0, fit = setup
    onset, H = 400, 400
    X1 = X0[:, :onset + H].copy()
    X1[:, onset:, 1] += 1.0                       # a step of 1.25 innovation SDs... in slice 1 only
    d, m = evaluate_fault(fit, X0, X1, onset, H, 300, settle=(200, 400), rule_mc=1000)
    assert set(m.stream) == {1, -1}               # only slice 1 has a settled signature
    single = d[d.detector == "matched single 1"].delay_w
    assert np.isfinite(single).all()
    r = m.set_index("detector").loc["matched single 1"]
    assert 0.5 < single.mean() / r.rule_mean_w < 2
    for name in ("per-slice AR(p)", "VAR bank", "combined"):
        assert np.isfinite(d[d.detector == name].delay_w).mean() >= 0.8


def test_faulty_runs_must_match_before_onset(setup):
    X0, fit = setup
    X1 = X0[:, :800].copy()
    X1[:, 100, 0] += 5
    with pytest.raises(ValueError):
        evaluate_fault(fit, X0, X1, 400, 400, 300)

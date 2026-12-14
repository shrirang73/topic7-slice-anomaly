"""Checks of the multiple-stream and regression-adjusted charts on synthetic data with a known shared factor."""
import numpy as np
import pytest

from slicead.detectors import CUSUM, VARModel
from slicead.detectors.adjusted import AdjustedStreams, adjustment_matrix
from slicead.eval.adjusted import DETECTORS, evaluate_adjusted, evaluate_faulty_runs, fit_detectors
from slicead.eval.injected import onset_segments, segment_delays, step_response, transient_delay


def shared_noise(loads, R=8, N=3000, seed=0, phi=0.9):
    """x_j = loads_j * f + e_j with a common AR(1) factor f (unit variance) and white e_j (sd 0.5)."""
    rng = np.random.default_rng(seed)
    f = np.zeros((R, N))
    f[:, 0] = rng.standard_normal(R)
    for t in range(1, N):
        f[:, t] = phi * f[:, t - 1] + np.sqrt(1 - phi**2) * rng.standard_normal(R)
    return f[:, :, None] * np.asarray(loads, float) + 0.5 * rng.standard_normal((R, N, len(loads)))


@pytest.fixture(scope="module")
def X():
    return shared_noise([1.0, 1.0, 0.0])


def test_ms_is_stream_minus_mean_and_sums_to_zero(X):
    m = AdjustedStreams("ms", 5).fit(X)
    Z = (X - X.mean((0, 1))) / X.std((0, 1))
    R = m.adjust(X)
    assert np.allclose(R, Z - Z.mean(axis=2, keepdims=True))
    assert np.allclose(R.sum(axis=2), 0)


def test_ra_equals_least_squares_residuals(X):
    m = AdjustedStreams("ra", 5).fit(X)
    Z = ((X - X.mean((0, 1))) / X.std((0, 1))).reshape(-1, 3)
    for j in range(3):
        o = [i for i in range(3) if i != j]
        b = np.linalg.lstsq(Z[:, o], Z[:, j], rcond=None)[0]
        assert np.allclose(m.adjust(X).reshape(-1, 3)[:, j], Z[:, j] - Z[:, o] @ b)


def test_ra_weights_on_a_known_model(X):
    # streams 0 and 1 share the factor (correlation 1 / 1.25 = 0.8), stream 2 is independent
    B = AdjustedStreams("ra", 5).fit(X).B
    assert B[1, 0] == pytest.approx(-0.8, abs=0.05) and B[2, 0] == pytest.approx(0, abs=0.05)
    assert np.allclose(adjustment_matrix("ra", np.eye(3)), np.eye(3))     # no correlation: nothing is subtracted
    with pytest.raises(ValueError):
        adjustment_matrix("other", np.eye(3))


@pytest.mark.parametrize("kind", ["ms", "ra"])
def test_each_series_is_fitted_on_its_own(X, kind):
    m = AdjustedStreams(kind, 5).fit(X)
    R, W = m.adjust(X), m.whiten(X)
    for j in range(3):
        one = VARModel(5, diagonal=True).fit(R[:, :, [j]])
        assert one.p == m.orders[j]
        assert np.allclose(one.whiten(R[:, :, [j]])[:, :, 0], W[:, :, j])
    w = W[:, m.p:]
    assert np.allclose(w.std(axis=(0, 1)), 1, atol=0.02)
    assert abs((w[:, 1:] * w[:, :-1]).mean(axis=(0, 1))).max() < 0.03      # whitened


def test_step_response_is_the_adjusted_shift_filtered(X):
    m = AdjustedStreams("ra", 5).fit(X)
    d = np.array([0.0, 0.7, 0.0])
    resp = step_response(m, d, 50)
    r = (d / m.sd) @ m.B
    settled = [(mod.residual_directions([r[j] / mod.sd[0]]))[0, 0] for j, mod in enumerate(m.models)]
    assert np.allclose(resp[-1], settled)
    onset = 100
    X1 = X.copy()
    X1[:, onset:] += d
    assert np.allclose((m.whiten(X1) - m.whiten(X))[:, onset:onset + 50], resp)


def test_each_series_alone_matches_the_gaussian_rule():
    """One series at a time: the rule assumes innovations that are white across series too, and separately whitened
    series are not (here instantaneous correlation -0.86, long-run +0.16), so it misses the delay of their maximum
    by about 20%."""
    X = shared_noise([1.0, 1.0, 0.0], R=24, N=4000, seed=1)
    m = AdjustedStreams("ra", 20).fit(X)
    W, resp = m.whiten(X), step_response(m, [0.0, 0.8, 0.0], 400)
    for j in (0, 1):
        d = CUSUM(0.5)
        seg = onset_segments(W[:, :, [j]], np.arange(100, 3500, 100), 400, resp[:, [j]])
        got = np.minimum(segment_delays(d, seg, 5.0), 400).mean()
        assert 0.9 < got / transient_delay(d, resp[:, [j]], 5.0, n_mc=4000)["mean_w"] < 1.1


def test_all_detectors_and_faulty_runs_agree_with_added_shift(X):
    shift, onset, H = np.array([0.0, 1.0, 0.0]), 400, 300
    D, C = evaluate_adjusted(X, [shift], [onset], H, 300, 5)
    assert set(D.detector) == set(DETECTORS)
    assert C.arl.between(0.9 * 300, 1.1 * 300).all()
    fit, _ = fit_detectors(X, 300, 5)
    X1 = X[:, :onset + H].copy()
    X1[:, onset:] += shift
    F = evaluate_faulty_runs(fit, X1, onset, H)
    for n in DETECTORS:
        assert np.array_equal(F[F.detector == n].delay_w.to_numpy(), D[D.detector == n].delay_w.to_numpy()), n
    mean = np.minimum(D.delay_w, H).groupby(D.detector).mean()
    assert mean["RA"] < mean["per-slice AR(p)"]

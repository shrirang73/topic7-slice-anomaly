"""Tests of the closed-form coupling theory (slicead.theory)."""
from pathlib import Path

import numpy as np
import pytest

from slicead import theory
from slicead.detectors import long_run_cov
from slicead.sim import load_config, simulate
from slicead.sim.config import config_from_dict

DEFAULT = Path(__file__).resolve().parents[1] / "configs" / "sim_default.yaml"


def test_window_mean_autocov_matches_a_direct_sum():
    n, var, rho = 3, 2.0, 0.5
    got = theory.window_mean_autocov(var, rho, n, 2)
    for k in range(3):
        direct = sum(var * rho ** abs(k * n + j - i) for i in range(n) for j in range(n)) / n**2
        assert got[k] == pytest.approx(direct)


def test_long_run_variance_of_window_means_is_the_slot_sum_over_n():
    n, var, rho = 50, 1.0, 0.99
    g = theory.window_mean_autocov(var, rho, n, 400)
    assert g[0] + 2 * g[1:].sum() == pytest.approx(var * (1 + rho) / (1 - rho) / n, rel=1e-6)


def test_bartlett_sum():
    assert theory.bartlett_sum(np.array([1.0, 0.5, 0.25]), 2) == pytest.approx(1 + 2 * (0.5 * 2 / 3 + 0.25 / 3))


def test_hermite_coefficients_of_polynomials():
    z = theory._Z
    a = theory.hermite_coefficients(0.3 * z, 5)
    np.testing.assert_allclose(a, [0.3, 0, 0, 0, 0], atol=1e-9)
    a = theory.hermite_coefficients(z**2, 5)                 # z^2 = 1 + sqrt(2) psi_2
    np.testing.assert_allclose(a, [0, np.sqrt(2), 0, 0, 0], atol=1e-9)


def test_backlog_factor_follows_flow_balance():
    r_on, r_off, p_on = 96.0, 12.0, 0.4
    # capacity above the ON rate: no backlog
    assert theory.backlog_factor(100.0, r_on, r_off, 1e9, 200, p_on)[0] == 1.0
    # infinite buffer: ON-or-backlogged fraction (mean input - r_off) / (c - r_off), over p_on
    assert theory.backlog_factor(90.0, r_on, r_off, 1e12, 200, p_on)[0] == pytest.approx((r_on - r_off) / (90 - r_off))
    # below the mean input rate the slice is always busy
    assert theory.backlog_factor(30.0, r_on, r_off, 1e12, 200, p_on)[0] == pytest.approx(1 / p_on)
    # a small buffer removes most of the backlog
    assert theory.backlog_factor(90.0, r_on, r_off, 1.0, 200, p_on)[0] == pytest.approx(1.0, abs=1e-3)


def test_own_noise_without_within_term_is_the_poisson_formula():
    lam, n = 2.5, 100
    assert theory.own_noise(lam, n) == pytest.approx((lam + 2) / (n * (1 + lam) ** 2))
    assert theory.own_noise(lam, n, 0.05) > theory.own_noise(lam, n)


def test_gains_from_snr():
    np.testing.assert_allclose(theory.gains_from_snr([3.0]), [1.0])       # no other observer: no gain
    g = theory.gains_from_snr([3.0, 5.0])
    np.testing.assert_allclose(g, [4 * 6 / 9, 4 * 6 / 9])                  # two observers: symmetric


def test_h_statistics_with_poisson_slices_and_fixed_capacity():
    cfg = config_from_dict({
        "slot_ms": 1.0, "window_slots": 100, "warmup_s": 0.5,
        "capacity": {"mbps": 100.0, "variation_std": 0.0, "variation_ms": 100.0},
        "slices": [{"name": n, "weight": w, "packet_bits": 1000, "buffer_ms": 1000.0, "radio_loss": 0.0,
                    "traffic": {"model": "poisson", "rate_pps": r}} for n, w, r in [("a", 0.6, 1000), ("b", 0.4, 500)]],
    })
    h = theory.h_statistics(cfg)
    p = 1 - np.exp(-np.array([1.0, 0.5]))
    w = np.array([0.6, 0.4])
    mean_w = w @ p
    assert h["mean"] == pytest.approx(mean_w / 1e5, rel=1e-9)
    assert h["rel_var"] == pytest.approx((w**2 @ (p * (1 - p))) / 100 / mean_w**2, rel=1e-6)
    res = simulate(cfg, n_windows=500, n_runs=8, seed=4)
    H = res.gps_factor
    assert H.mean() == pytest.approx(h["mean"], rel=2e-3)
    assert H.var() / H.mean() ** 2 == pytest.approx(h["rel_var"], rel=0.08)


def test_h_statistics_match_the_simulator_in_the_default_scenario():
    cfg = load_config(str(DEFAULT))
    L = 20
    h = theory.h_statistics(cfg, L=L)
    H = simulate(cfg, n_windows=400, n_runs=64, seed=5).gps_factor
    assert H.mean() == pytest.approx(h["mean"], rel=0.01)
    assert H.var() / H.mean() ** 2 == pytest.approx(h["rel_var"], rel=0.2)
    assert long_run_cov(H[:, :, None], L)[0, 0] / H.mean() ** 2 == pytest.approx(h["rel_lrv"], rel=0.2)


def test_coupling_gain_drops_with_the_within_window_noise():
    cfg = load_config(str(DEFAULT))
    g_w, h = theory.coupling_gain(cfg, L=200)
    g_nw, _ = theory.coupling_gain(cfg, L=200, within=False)
    assert 1 < g_w["URLLC"] < g_nw["URLLC"]
    assert g_w["URLLC"] == pytest.approx(g_w["mMTC"])                      # two observers: symmetric
    assert h["share_capacity"] + h["share_bursts"] + h["share_white"] == pytest.approx(1.0)
    h_nb = theory.h_statistics(cfg, L=200, backlog=False)
    assert h_nb["backlog"] == pytest.approx(1.0) and h_nb["rel_lrv"] < h["rel_lrv"]


# ---------------------------------------------------------------- numerical checks of the propositions

def test_own_noise_with_a_varying_scheduler_state_follows_the_delta_method():
    """Var(sum N_t^2 h_t / sum N_t) = [(lam+2) H^2 + (4 lam^2 + 6 lam + 1)/lam * m2] / n, to first order."""
    rng = np.random.default_rng(0)
    n, lam = 100, 2.5
    h = 1 + 0.4 * np.sin(np.arange(n) / 7) + 0.3 * rng.standard_normal(n)   # a fixed path, varying in the window
    H, m2 = h.mean(), h.var()
    N = rng.poisson(lam, size=(40_000, n))
    R = (N**2 * h).sum(axis=1) / N.sum(axis=1)
    pred = ((lam + 2) * H**2 + (4 * lam**2 + 6 * lam + 1) / lam * m2) / n
    assert R.var() == pytest.approx(pred, rel=0.04)
    assert R.var() > 1.2 * (lam + 2) * H**2 / n                             # the within-window term matters here
    assert R.mean() == pytest.approx((1 + lam) * H, rel=0.01)


def test_one_factor_gain_formula_matches_the_matrix_inverse():
    rng = np.random.default_rng(1)
    k, D, P = rng.uniform(0.5, 3, 4), rng.uniform(0.1, 2, 4), 0.7
    S = P * np.outer(k, k) + np.diag(D)
    np.testing.assert_allclose(np.diag(S) * np.diag(np.linalg.inv(S)), theory.gains_from_snr(P * k**2 / D))


def _onoff_queue_busy_fraction(r_on, r_off, c, t_on, t_off, buffer, slots=60_000, queues=300, seed=2):
    """Fraction of slots in which a discrete fluid queue fed by a Markov on-off source works at full rate."""
    rng = np.random.default_rng(seed)
    on = rng.random(queues) < t_on / (t_on + t_off)
    Q = np.zeros(queues)
    busy = 0
    for _ in range(slots):
        on = on ^ (rng.random(queues) < np.where(on, 1 / t_on, 1 / t_off))
        a = Q + np.where(on, r_on, r_off)
        busy += np.count_nonzero(a >= c)
        Q = np.minimum(np.maximum(a - c, 0.0), buffer)
    return busy / (slots * queues)


@pytest.mark.parametrize("buffer", [1e12, 20.0])
def test_flow_balance_gives_the_on_or_backlogged_fraction(buffer):
    r_on, r_off, c, t_on, t_off = 1.2, 0.2, 1.0, 50, 75
    p = t_on / (t_on + t_off)
    got = _onoff_queue_busy_fraction(r_on, r_off, c, t_on, t_off, buffer)
    assert got == pytest.approx(p * theory.backlog_factor(c, r_on, r_off, buffer, t_on, p)[0], rel=0.04)


# ---------------------------------------------------------------- detection: rates, filtering, delays

_A = np.array([[0.9, 0.05], [0.1, 0.7]])                # a stable VAR(1) with correlated innovations
_SE = np.array([[1.0, 0.5], [0.5, 1.0]])


def _var1_autocov(u):
    """Cov(x_{t+u}, x_t) of the stationary VAR(1) x_t = _A x_{t-1} + e_t, e_t ~ N(0, _SE)."""
    from scipy.linalg import solve_discrete_lyapunov
    G0 = solve_discrete_lyapunov(_A, _SE)
    return np.linalg.matrix_power(_A, u) @ G0 if u >= 0 else (np.linalg.matrix_power(_A, -u) @ G0).T


def _var1_long_run_cov():
    M = np.eye(2) - _A
    return np.linalg.solve(M, _SE) @ np.linalg.inv(M).T


def test_each_sample_of_a_var_adds_exactly_the_long_run_information():
    """KL of n samples shifted by d, minus that of n - 1 samples, is d' S_LR^-1 d / 2 for every n > p."""
    d = np.array([0.3, -0.1])

    def kl(n):
        G = np.block([[_var1_autocov(s - t) for t in range(n)] for s in range(n)])
        b = np.tile(d, n)
        return 0.5 * b @ np.linalg.solve(G, b)

    rate = 0.5 * d @ np.linalg.solve(_var1_long_run_cov(), d)
    delta = (np.eye(2) - _A) @ d                         # the shift of the VAR innovations
    assert 0.5 * delta @ np.linalg.solve(_SE, delta) == pytest.approx(rate, rel=1e-12)
    for n in (2, 3, 10):
        assert kl(n) - kl(n - 1) == pytest.approx(rate, rel=1e-9)


@pytest.mark.parametrize("j", [0, 1])
def test_a_single_stream_carries_its_long_run_snr(j):
    """For one stream alone, KL/n tends to d_j^2 / (2 S_LR,jj), and n Var(mean) bounds it from below."""
    from scipy.linalg import toeplitz
    rate_j = 0.5 / _var1_long_run_cov()[j, j]            # per unit squared shift
    prev = np.inf
    for n in (100, 400, 1600):
        G = toeplitz([_var1_autocov(u)[j, j] for u in range(n)])
        one = np.ones(n)
        per_sample = 0.5 * one @ np.linalg.solve(G, one) / n
        assert per_sample >= 0.5 / (one @ G @ one / n) * (1 - 1e-12)    # Cauchy-Schwarz lower bound
        assert per_sample < prev
        prev = per_sample
    assert prev / rate_j == pytest.approx(1.0, abs=0.02)


def test_filtering_moves_the_shift_and_the_long_run_covariance_together():
    """y = B(L) x: the shift becomes B(1) d and S_LR becomes B(1) S_LR B(1)', so the rates do not change.
    Per-slice AR(1) whitening (diagonal B) keeps each stream's rate; VAR whitening (B(L) = I - A L) turns
    x into its innovations, whose covariance is _SE."""
    d = np.array([0.3, -0.1])
    S = _var1_long_run_cov()
    lags = 600
    for B1 in (-np.diag([0.8, 0.5]), -_A):              # per-slice AR(1) filter; joint VAR filter
        Bk = [np.eye(2), B1]
        gamma_y = lambda u: sum(Bk[k] @ _var1_autocov(u + l - k) @ Bk[l].T for k in (0, 1) for l in (0, 1))
        S_y = sum(gamma_y(u) for u in range(-lags, lags + 1))
        B_one = Bk[0] + Bk[1]
        np.testing.assert_allclose(S_y, B_one @ S @ B_one.T, rtol=1e-9, atol=1e-12)
        d_y = B_one @ d
        assert d_y @ np.linalg.solve(S_y, d_y) == pytest.approx(d @ np.linalg.solve(S, d), rel=1e-9)
        if np.allclose(B1, np.diag(np.diag(B1))):
            np.testing.assert_allclose(d_y**2 / np.diag(S_y), d**2 / np.diag(S), rtol=1e-9)
    np.testing.assert_allclose(sum(gamma_y(u) for u in range(-lags, lags + 1)), _SE, atol=1e-9)


def test_zero_frequency_gain_two_slice_examples():
    for rho in (0.6, 0.9):                                 # unit variances, correlation rho
        S = np.array([[1.0, rho], [rho, 1.0]])
        shifts = ([1, 0], [1, rho], [1, 1], [1, -rho])
        expected = (1 / (1 - rho**2), 1.0, 2 / (1 + rho), (1 + 3 * rho**2) / (1 - rho**2))
        got = [theory.zero_frequency_gain(d, S) for d in shifts]
        np.testing.assert_allclose(got, expected, rtol=1e-12)
    assert theory.zero_frequency_gain([1, -0.6], [[1, 0.6], [0.6, 1]]) == pytest.approx(3.25)
    rng = np.random.default_rng(3)
    M = rng.standard_normal((4, 4))
    S = M @ M.T + 0.5 * np.eye(4)
    for _ in range(200):
        assert theory.zero_frequency_gain(rng.standard_normal(4), S) >= 1 - 1e-12
    assert theory.zero_frequency_gain(S[:, 2], S) == pytest.approx(1.0)                # d along S e_j
    assert theory.zero_frequency_gain(np.eye(4)[1], S) == pytest.approx(S[1, 1] * np.linalg.inv(S)[1, 1])


def test_a_fixed_linear_map_cannot_raise_the_rate():
    """Observing only B x keeps 1/2 (Bd)' (B S B')^+ (Bd) <= 1/2 d' S^-1 d. Only B's row space matters, the
    ratio is the squared cosine of the angle between S^(-1/2) d and S^(1/2) B', and nothing is lost when
    S^-1 d lies in B's row space. One row e_j' gives the single-stream rate d_j^2 / (2 S_jj)."""
    from scipy.linalg import sqrtm
    rng = np.random.default_rng(12)
    for _ in range(300):
        m = int(rng.integers(2, 7))
        k = int(rng.integers(1, m + 1))
        M = rng.standard_normal((m, m))
        S = M @ M.T + 0.1 * np.eye(m)
        d, B = rng.standard_normal(m), rng.standard_normal((k, m))
        full = 0.5 * d @ np.linalg.solve(S, d)
        got = theory.projected_rate(d, S, B)
        assert -1e-12 <= got <= full * (1 + 1e-9)
        Q, _ = np.linalg.qr(rng.standard_normal((k, k)))
        assert theory.projected_rate(d, S, Q @ np.diag(rng.uniform(0.5, 2, k)) @ B) == pytest.approx(got, rel=1e-8)
        Sh = np.real(sqrtm(S))
        w, Mx = np.linalg.solve(Sh, d), Sh @ B.T
        assert got / full == pytest.approx(w @ (Mx @ np.linalg.pinv(Mx)) @ w / (w @ w), rel=1e-6)
        C = np.vstack([np.linalg.solve(S, d), B[: k - 1]])                  # S^-1 d in the row space
        assert theory.projected_rate(d, S, C) == pytest.approx(full, rel=1e-9)
    S2, d2 = _var1_long_run_cov(), np.array([0.3, -0.1])
    for j in (0, 1):
        assert theory.projected_rate(d2, S2, np.eye(2)[[j]]) == pytest.approx(d2[j] ** 2 / (2 * S2[j, j]), rel=1e-12)


def test_matched_cusum_delay_agrees_with_siegmund_at_the_calibrated_threshold():
    for kl in (0.005, 0.1, 1.0):
        for arl in (100, 1000, 10_000):
            mu, h = np.sqrt(2 * kl), theory.matched_cusum_threshold(kl, arl)
            assert theory.siegmund_run_length(-mu / 2, h) == pytest.approx(arl, rel=1e-9)
            assert theory.matched_cusum_delay(kl, arl) == pytest.approx(theory.siegmund_run_length(mu / 2, h))
    kl, arl = 0.05, 1e9                                    # large ARL: delay ~ (log(arl kl) - 1) / kl
    assert theory.matched_cusum_delay(kl, arl) * kl == pytest.approx(np.log(arl * kl) - 1, rel=1e-6)


def test_the_coupling_and_the_regression_share_match_matrix_algebra():
    rng = np.random.default_rng(33)
    for _ in range(200):
        kappa, D, (var, extra) = np.exp(rng.normal(size=2)), np.exp(rng.normal(size=2)), np.exp(rng.normal(size=2))
        lrv = var + extra
        same, slow = (x * np.outer(kappa, kappa) + np.diag(D) for x in (var, lrv))
        s, v = kappa**2 * lrv / D, kappa**2 * var / D
        assert np.diag(slow) * np.diag(np.linalg.inv(slow)) == pytest.approx(theory.gains_from_snr(s))
        w = np.array([1.0, -same[0, 1] / same[1, 1]])                               # least-squares weight
        direct = 1 / np.linalg.inv(slow)[0, 0] / (w @ slow @ w)
        assert theory.regression_share(same, slow)[0] == pytest.approx(direct)
        assert theory.one_factor_regression_share(s[0], s[1], v[1]) == pytest.approx(direct)


def test_regression_keeps_everything_only_with_long_run_weights():
    rng = np.random.default_rng(34)
    A, B = rng.normal(size=(2, 4, 4))
    slow, same = A @ A.T + np.eye(4), B @ B.T + np.eye(4)
    assert theory.regression_share(slow, slow) == pytest.approx(np.ones(4))
    assert np.all(theory.regression_share(same, slow) < 1)
    assert np.all(theory.regression_share(np.eye(4), slow) == pytest.approx(         # no adjustment: 1 / G_DC
        1 / (np.diag(slow) * np.diag(np.linalg.inv(slow)))))


def test_finite_arl_gain_lies_below_the_rate_ratio_and_rises_with_the_arl():
    arls = np.geomspace(50, 1e12, 60)
    for kl1, kl2 in ((0.005, 0.1), (0.02, 0.5), (0.1, 0.12), (0.3, 3.0)):
        ok = [a for a in arls if theory.matched_cusum_threshold(kl2, a) > 0]           # h >= 0 for both
        g = np.array([theory.finite_arl_gain(kl1, kl2, a, floor=0.0) for a in ok])
        assert np.all(g > 1) and np.all(g < kl2 / kl1)
        assert np.all(np.diff(g) > 0)
        assert g[-1] > 0.75 * kl2 / kl1                                             # slow approach to the limit
        assert np.all(np.diff([theory.finite_arl_gain(kl1, kl2, a) for a in arls]) >= -1e-12)   # with the floor


def test_a_head_start_never_lengthens_the_delay():
    """The CUSUM recursion is non-decreasing in its starting value, path by path, for any increments."""
    rng = np.random.default_rng(4)
    runs, steps, h = 500, 400, 8.0
    noise = np.zeros((runs, steps))
    for t in range(1, steps):                              # strongly autocorrelated increments
        noise[:, t] = 0.9 * noise[:, t - 1] + rng.standard_normal(runs)
    x = 0.05 + 0.5 * noise

    def first_passage(w0):
        W, T = w0.copy(), np.full(runs, steps)
        for t in range(steps):
            W = np.maximum(0.0, W + x[:, t])
            T = np.where((T == steps) & (W >= h), t, T)
        return T

    zero = first_passage(np.zeros(runs))
    assert np.all(first_passage(rng.uniform(0, h, runs)) <= zero)

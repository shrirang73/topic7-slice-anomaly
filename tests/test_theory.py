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

"""Closed-form predictions of the slices' low-frequency coupling from the simulator configuration.

Notebook 18 showed that a lightly loaded slice's window latency is kappa_j * H, where H (the simulator's
`gps_factor`) is the window mean of W / C: the total weight of the busy slices over the slot's capacity.
This module computes H's statistics, the slices' own noise and the coupling gain from the configuration
alone, without simulating. The model of W / C in one slot:

- a light (Poisson) slice with lambda packets per slot clears its arrivals within the slot, so it is busy
  with probability 1 - exp(-lambda), independently in each slot;
- the on-off slice (eMBB) is busy in every slot in which it is ON or still has a backlog, and otherwise
  only when a packet arrives (probability p0 = 1 - exp(-lambda_off)). By flow balance, if the capacity
  the light slices leave is held at c bits per slot, it is ON or backlogged a fraction p_on * k(c) of
  the time, with k(c) = 1 + (r_on - c) / (c - r_off) * (1 - exp(-B / ((r_on - c) T_on))) for c < r_on
  and k = 1 otherwise (r: input rates; B: buffer; the last factor removes what overflows the buffer
  during an ON period). Over long times its ON-or-backlogged state is S_t * k(x_t), with S the ON
  state (a two-state Markov chain) and x the capacity fluctuation;
- the capacity is C0 * clip(1 + x), with x a Gaussian AR(1) process. Functions of x are expanded in
  Hermite polynomials, so every part of W / C has an autocovariance that is a sum of exponentials.

The window means of these parts give H's mean, variance and long-run variance (Bartlett-weighted, to
match `detectors.long_run_cov`). Neglected: the timing of the drain periods within a cycle (it does not
change the long-run variance), backlog carried from one ON period into the next, and the fact that a
light slice's packets only see slots in which the slice itself is busy (notebook 18: matters only for
slices idle in many slots).
"""
import numpy as np
from scipy.optimize import brentq

_Z = np.linspace(-12.0, 12.0, 24001)                  # grid for expectations over a standard normal
_PHI = np.exp(-_Z**2 / 2) / np.sqrt(2 * np.pi)


def _expect(values):
    """E[f(Z)], Z standard normal, for f given on the grid _Z."""
    return np.trapezoid(values * _PHI, _Z)


def hermite_coefficients(values, m_max):
    """Coefficients a_1..a_m_max of f(Z) in the normalised (probabilists') Hermite polynomials, f given
    on _Z. For standard normals Z1, Z2 with correlation r, Cov(f(Z1), f(Z2)) = sum_m a_m^2 r^m."""
    a = np.empty(m_max)
    prev, cur = np.ones_like(_Z), _Z.copy()
    for m in range(1, m_max + 1):
        a[m - 1] = _expect(values * cur)
        prev, cur = cur, (_Z * cur - np.sqrt(m) * prev) / np.sqrt(m + 1)
    return a


def window_mean_autocov(var, rho, n, max_lag):
    """Autocovariances at lags 0..max_lag (in windows) of the n-slot window means of a stationary
    per-slot process with autocovariance var * rho**|u|."""
    k = np.arange(max_lag + 1)[:, None]
    d = np.arange(-(n - 1), n)[None, :]
    lag = np.abs(k * n + d)
    return var * ((n - np.abs(d)) * rho**lag).sum(axis=1) / n**2


def bartlett_sum(gamma, L):
    """sum over |k| <= L of (1 - |k|/(L+1)) gamma_k, from gamma_0..gamma_L (as in long_run_cov)."""
    w = 1 - np.arange(L + 1) / (L + 1)
    return gamma[0] + 2 * np.sum(w[1:] * gamma[1:L + 1])


def backlog_factor(c, r_on, r_off, buffer_bits, t_on, p_on):
    """k(c) = (fraction of time the on-off slice is ON or backlogged) / (fraction of time it is ON),
    when the capacity left for it is c bits per slot; t_on is the mean ON time in slots."""
    c = np.atleast_1d(np.asarray(c, float))
    k = np.ones_like(c)
    grow = c < r_on
    g, cg = r_on - c[grow], c[grow]
    drain = np.where(cg > r_off, g / np.maximum(cg - r_off, 1e-300), np.inf)
    k[grow] = 1 + drain * (1 - np.exp(-buffer_bits / (g * t_on)))
    return np.minimum(k, 1 / p_on)


def slot_model(cfg, m_max=40, backlog=True):
    """Per-slot model of Y_t = C0 * W_t / C_t (C0: nominal capacity in bits per slot).

    Returns the mean of Y, the nominal capacity, the mean backlog factor, and a list of terms
    (v, rho, part) with Cov(Y_t, Y_{t+u}) = sum v * rho**|u|; part is "capacity", "bursts" or "white".
    backlog=False drops the on-off slice's backlog (k = 1), for comparison.
    """
    slot_s = cfg.slot_ms / 1000
    cap = cfg.capacity
    c0 = cap.mbps * 1e6 * slot_s
    one_plus_x = np.clip(1 + cap.variation_std * _Z, cap.min_factor, cap.max_factor)
    phi = np.exp(-cfg.slot_ms / cap.variation_ms)
    g0 = 1 / one_plus_x
    onoff = [s for s in cfg.slices if s.traffic.model != "poisson"]
    if len(onoff) > 1:
        raise NotImplementedError("the model has at most one on-off slice")
    a_mean, white, used = 0.0, 0.0, 0.0       # mean busy weight outside the slow state; white variance
    for s in cfg.slices:
        if s.traffic.model == "poisson":
            lam = s.traffic.rate_pps * slot_s
            p = 1 - np.exp(-lam)
            a_mean += s.weight * p
            white += s.weight**2 * p * (1 - p)
            used += lam * s.packet_bits        # bits per slot taken by the light slices
    terms, k_mean = [], 1.0
    if onoff:
        e, t = onoff[0], onoff[0].traffic
        p_on = t.mean_on_ms / (t.mean_on_ms + t.mean_off_ms)
        p0 = 1 - np.exp(-t.off_rate_pps * slot_s)
        k = backlog_factor(c0 * one_plus_x - used, t.on_rate_pps * slot_s * e.packet_bits,
                           t.off_rate_pps * slot_s * e.packet_bits, e.weight * c0 * e.buffer_ms / cfg.slot_ms,
                           t.mean_on_ms / cfg.slot_ms, p_on)
        if not backlog:
            k = np.ones_like(k)
        k_mean = _expect(k)
        b = e.weight * (1 - p0)                # extra busy weight when ON or backlogged
        a_mean += e.weight * p0
        white += e.weight**2 * p0 * (1 - p0) * (1 - p_on * k_mean)
        g1 = k * g0
        rho_s = 1 - cfg.slot_ms / t.mean_on_ms - cfg.slot_ms / t.mean_off_ms
        var_s = p_on * (1 - p_on)
        h = a_mean * g0 + b * p_on * g1        # slow part through the capacity (S at its mean)
        mean_y = _expect(h)
        terms.append((b**2 * var_s * _expect(g1) ** 2, rho_s, "bursts"))
        a1 = hermite_coefficients(g1, m_max)
        rest1 = _expect(g1**2) - _expect(g1) ** 2 - np.sum(a1**2)
        terms += [(b**2 * var_s * a**2, rho_s * phi**m, "bursts") for m, a in enumerate(a1, 1)]
        terms.append((b**2 * var_s * max(rest1, 0.0), rho_s * phi ** (m_max + 1), "bursts"))
    else:
        h = a_mean * g0
        mean_y = _expect(h)
    ah = hermite_coefficients(h, m_max)
    rest = _expect(h**2) - mean_y**2 - np.sum(ah**2)
    terms += [(a**2, phi**m, "capacity") for m, a in enumerate(ah, 1)]
    terms.append((max(rest, 0.0), phi ** (m_max + 1), "capacity"))
    terms.append((white * _expect(g0**2), 0.0, "white"))
    return dict(mean=mean_y, c0=c0, backlog=k_mean, terms=terms)


def h_statistics(cfg, L=None, m_max=40, backlog=True):
    """H's mean, relative variance and relative long-run variance, from the configuration.

    L: Bartlett lags (in windows) of the long-run variance, as in `long_run_cov`; None for the
    infinite sum. Also returned: `within`, the mean within-window variance of W/C over E[H^2]
    (enters the slices' own noise); `backlog`, the mean backlog factor E[k]; and each part's share of
    the long-run variance.
    """
    mod = slot_model(cfg, m_max, backlog)
    n = cfg.window_slots
    slot_var, win_var, lrv = 0.0, 0.0, {}
    for v, rho, part in mod["terms"]:
        if L is None:
            g = window_mean_autocov(v, rho, n, 0)
            part_lrv = v * (1 + rho) / (1 - rho) / n
        else:
            g = window_mean_autocov(v, rho, n, L)
            part_lrv = bartlett_sum(g, L)
        slot_var += v
        win_var += g[0]
        lrv[part] = lrv.get(part, 0.0) + part_lrv
    m2 = mod["mean"] ** 2
    rel_var = win_var / m2
    total = sum(lrv.values())
    return dict(mean=mod["mean"] / mod["c0"], rel_var=rel_var, rel_lrv=total / m2,
                within=(slot_var - win_var) / (m2 * (1 + rel_var)), backlog=mod["backlog"],
                **{f"share_{p}": v / total for p, v in lrv.items()})


def own_noise(lam, n, within=0.0):
    """Own-noise variance of a light slice's window latency, over (kappa_j^2 E[H^2]): the Poisson counts
    (notebook 18) plus the within-window variation of W/C, weighted by the squared counts."""
    return ((lam + 2) + (4 * lam**2 + 6 * lam + 1) / lam * within) / (n * (1 + lam) ** 2)


def gains_from_snr(s):
    """Zero-frequency coupling gains 1/(1 - R^2_DC) of observers of one common factor with
    signal-to-noise ratios s (the one-factor formula of notebook 17)."""
    s = np.asarray(s, float)
    S = s.sum()
    return (1 + s) * (1 + S - s) / (1 + S)


def regression_share(same_window, long_run):
    """Share of the joint information rate that regression adjustment keeps for a fault in one stream alone, for
    each stream. The weights come from the covariance of single windows (same_window), the noise that counts for a
    lasting fault is the long-run covariance (docs/theory.md, Section 8)."""
    C, O = np.asarray(same_window, float), np.asarray(long_run, float)
    Q = np.linalg.inv(C)
    B = Q / np.diag(Q)                                      # column j: 1 for stream j, minus the weights of the others
    return 1 / np.diag(np.linalg.inv(O)) / np.einsum("ij,ik,kj->j", B, O, B)


def one_factor_regression_share(s_j, s_i, v_i):
    """regression_share in closed form for stream j with one reference stream i, when both read one common factor H:
    s = kappa^2 LRV(H) / D and v = kappa^2 Var(H) / D, with D the stream's own noise."""
    a = v_i / (1 + v_i)
    return (1 + s_j / (1 + s_i)) / (1 + s_j * ((1 - a) ** 2 + a**2 / s_i))


def coupling_gain(cfg, observers=("URLLC", "mMTC"), L=None, within=True, backlog=True):
    """Coupling gain of each light slice in `observers`, from the configuration alone.

    Each observer j reads kappa_j H plus its own noise; kappa_j cancels, leaving
    s_j = rel_lrv(H) / (1 + rel_var(H)) / own_noise_j. within=False drops the within-window term of
    the own noise (notebook 18's formula); backlog=False drops the backlog term. Returns the gains (dict)
    and H's statistics.
    """
    h = h_statistics(cfg, L, backlog=backlog)
    slot_s = cfg.slot_ms / 1000
    by_name = {s.name: s for s in cfg.slices}
    s = [h["rel_lrv"] / (1 + h["rel_var"])
         / own_noise(by_name[o].traffic.rate_pps * slot_s, cfg.window_slots, h["within"] if within else 0.0)
         for o in observers]
    return dict(zip(observers, gains_from_snr(s))), h


# ---------------------------------------------------------------- from information rates to delays

def zero_frequency_gain(d, sigma_lr):
    """Asymptotic coupling gain for a sustained shift d of streams with long-run covariance sigma_lr:
    the joint information rate d' S^-1 d over the best single stream's max_j d_j^2 / S_jj."""
    d = np.asarray(d, float)
    S = np.asarray(sigma_lr, float)
    return d @ np.linalg.solve(S, d) / np.max(d**2 / np.diag(S))


def projected_rate(d, sigma_lr, B):
    """Information rate per sample of a sustained shift d of streams with long-run covariance sigma_lr, when
    only the fixed linear map B x (k x m) is observed: 1/2 (Bd)' (B S B')^+ (Bd).

    It is never more than the full rate 1/2 d' S^-1 d, and equal to it exactly when S^-1 d lies in the row
    space of B. With w = S^(-1/2) d, the ratio is the squared cosine of the angle between w and the subspace
    spanned by S^(1/2) B'. For the PCA subspace method, B = V' with V the residual axes."""
    d = np.asarray(d, float)
    S = np.asarray(sigma_lr, float)
    B = np.atleast_2d(np.asarray(B, float))
    bd = B @ d
    return 0.5 * bd @ np.linalg.pinv(B @ S @ B.T, rcond=1e-12) @ bd


def siegmund_run_length(drift, h):
    """Siegmund's approximation to the mean run length of a CUSUM with N(drift, 1) increments started at
    0 with threshold h: (exp(-2 D b) + 2 D b - 1) / (2 D^2), b = h + 1.166. With drift -mu/2 it is the
    ARL to false alarm of a CUSUM matched to a shift mu; with +mu/2, its zero-start delay (samples)."""
    b = h + 1.166
    if abs(drift) < 1e-12:
        return b**2
    with np.errstate(over="ignore"):
        return (np.expm1(-2 * drift * b) + 2 * drift * b) / (2 * drift**2)


def _cusum_u(kl, arl):
    """u = mu (h + 1.166) of a matched Gaussian CUSUM (mu^2 = 2 kl) with Siegmund ARL `arl`; the ARL
    equation is expm1(u) - u = arl * kl. Clamped at h = 0 when even h = 0 gives a longer ARL."""
    c = arl * kl
    u0 = 1.166 * np.sqrt(2 * kl)
    if np.expm1(u0) - u0 >= c:
        return u0
    return brentq(lambda u: np.expm1(u) - u - c, u0, u0 + 2 * np.log1p(c) + 2)


def matched_cusum_threshold(kl, arl):
    """Threshold h of a matched Gaussian CUSUM with information rate kl per sample whose Siegmund ARL is
    `arl` (0 for very strong shifts, where even h = 0 gives a longer ARL)."""
    return _cusum_u(kl, arl) / np.sqrt(2 * kl) - 1.166


def matched_cusum_delay(kl, arl):
    """Siegmund zero-start delay (samples) of a matched Gaussian CUSUM with information rate kl per
    sample, at the threshold that gives ARL `arl`: (u + exp(-u) - 1) / kl."""
    u = _cusum_u(kl, arl)
    return (u + np.expm1(-u)) / kl


def finite_arl_gain(kl_single, kl_joint, arl, floor=1.0):
    """G_fin (notebooks 12-13): the ratio of two matched CUSUMs' predicted delays at the same ARL, each
    delay floored at `floor` samples (one window in the notebooks; 0 for the bare formula)."""
    return (max(floor, matched_cusum_delay(kl_single, arl))
            / max(floor, matched_cusum_delay(kl_joint, arl)))

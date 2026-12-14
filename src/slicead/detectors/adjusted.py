"""Two classical ways to remove noise shared by parallel streams before charting them (notebook 29).

'ms' (multiple-stream process, Mortell and Runger 1995; Epprecht et al. 2011): each standardised stream minus
the mean of all streams. 'ra' (regression adjustment, Hawkins 1991, 1993): each standardised stream minus its best
linear prediction from the other streams at the same instant, with weights learned on fault-free data.
Each adjusted series is then whitened by its own AR(p), so that a per-stream CUSUM can be calibrated on it.
"""
import numpy as np

from slicead.detectors.preprocess import VARModel


def adjustment_matrix(kind, G):
    """Matrix B such that the adjusted row vector is r = z @ B. G: instantaneous covariance of z (used by 'ra')."""
    m = G.shape[0]
    if kind == "ms":
        return np.eye(m) - np.ones((m, m)) / m
    if kind == "ra":                              # r_j = z_j + sum_i (Q_ij / Q_jj) z_i, with Q = G^-1
        Q = np.linalg.inv(G)
        return Q / np.diag(Q)[None, :]
    raise ValueError(f"unknown kind {kind!r}: use 'ms' or 'ra'")


class AdjustedStreams:
    """Fault-free model of an adjusted chart: fit, adjust (r, not whitened) and whiten (AR(p) residuals of r).

    The AR orders are chosen separately for each series. They must be: the 'ms' series add up to zero, so their
    residual covariance is singular and VARModel(diagonal=True)'s joint BIC (a log determinant) is meaningless.
    """

    def __init__(self, kind, max_p=30):
        self.kind, self.max_p = kind, max_p

    def fit(self, X):
        """X: fault-free data (n_runs, n_windows, n_streams), in raw units."""
        self.mu, self.sd = X.mean(axis=(0, 1)), X.std(axis=(0, 1))
        Z = (X - self.mu) / self.sd
        self.B = adjustment_matrix(self.kind, np.cov(Z.reshape(-1, X.shape[2]), rowvar=False))
        R = Z @ self.B
        self.models = [VARModel(max_p=self.max_p, diagonal=True).fit(R[:, :, [j]]) for j in range(R.shape[2])]
        self.orders = [m.p for m in self.models]
        self.p = max(self.orders)
        W = self.whiten(X)[:, self.p:]
        self.Sigma_e = np.corrcoef(W.reshape(-1, W.shape[2]), rowvar=False)
        return self

    def adjust(self, X):
        return ((X - self.mu) / self.sd) @ self.B

    def whiten(self, X):
        R = self.adjust(X)
        return np.concatenate([m.whiten(R[:, :, [j]]) for j, m in enumerate(self.models)], axis=2)

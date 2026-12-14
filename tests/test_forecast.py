"""Checks of the gain forecast (notebook 31) on synthetic data with a shared factor, and of its registered checks."""
import numpy as np
import pandas as pd
import pytest
from test_adjusted import shared_noise

from slicead.eval import forecast as fc


def frame(**kw):
    """One row per cell: regime, forecast score, measured score, gain at the base size."""
    rows = {tuple(k.split("_")): v for k, v in kw.items()}
    R = pd.DataFrame.from_dict(rows, orient="index", columns=["regime", "forecast", "measured", "base_gain"])
    R.index = pd.MultiIndex.from_tuples(R.index)
    return R


GOOD = dict(A_WF=("coupled", 1.4, 1.35, 4.0), A_RR=("uncoupled", 1.0, 1.02, 1.1), B_WF=("coupled", 1.3, 1.4, 3.0),
            B_RR=("uncoupled", 1.0, 0.99, 1.0))


def outcomes(**change):
    return {i: ok for i, ok, _ in fc.judge(frame(**{**GOOD, **change}))}


def test_regime():
    assert fc.regime([0.4] * 12) == "coupled" == fc.regime([0.4] * 10 + [0.0] * 2)
    assert fc.regime([0.4] * 9 + [0.0] * 3) == "mixed" == fc.regime([0.4] + [0.0] * 11)
    assert fc.regime([0.1] * 12) == "uncoupled"


def test_run_correlations_find_the_coupled_streams():
    X = shared_noise([0.0, 1.0, 1.0])
    assert (fc.run_correlations(X) > 0.6).all() and (np.abs(fc.run_correlations(X, 0, 1)) < 0.2).all()


def test_judge_all_hold():
    assert outcomes() == dict(G1=True, G2=True, G3=True, G4=True)


def test_judge_failures():
    assert outcomes(A_WF=("coupled", 1.4, 1.1, 4.0)) == dict(G1=False, G2=False, G3=True, G4=False)
    assert outcomes(A_WF=("coupled", 1.9, 1.4, 4.0))["G2"] is False            # more than 1.2 times off
    assert outcomes(A_WF=("coupled", 1.4, 1.35, 1.9))["G3"] is False
    assert outcomes(A_RR=("uncoupled", 1.0, 1.02, 1.6))["G3"] is False
    weak = dict(A_WF=("coupled", 1.16, 1.15, 4.0), B_WF=("coupled", 1.3, 1.15, 3.0))
    assert outcomes(**weak)["G2"] is False                                     # within 1.2 times, but no better than "always 1"


def test_mixed_cells_are_not_judged():
    o = outcomes(C_WF=("mixed", 3.0, 1.0, 1.0))
    assert o == dict(G1=True, G2=True, G3=True, G4=True)
    o = outcomes(A_WF=("mixed", 1.4, 1.0, 4.0))
    assert o["G1"] is None and o["G2"] is None and o["G3"] is None and o["G4"] is True     # one paying cell left; pair B judged
    assert outcomes(A_WF=("mixed", 1.4, 1.0, 4.0), B_RR=("mixed", 1.0, 1.0, 1.0))["G4"] is None


def test_score_is_the_geometric_mean_of_the_larger_sizes():
    G = pd.DataFrame([dict(direction=d, size=s, gain=g) for d in fc.ONE for s, g in ((1.0, 50.0), (2.0, 1.0), (2.5, 4.0))])
    assert np.isclose(fc.score(G), 2.0) and np.isclose(fc.score(G, (1.0,)), 50.0)
    with pytest.raises(ValueError):
        fc.score(G.iloc[:5])


def test_forecast_matches_other_runs_of_the_same_process():
    """Shared Gaussian noise: the forecast from one set of runs agrees with the gain measured on another."""
    A, B = (shared_noise([0.0, 1.0, 1.0], R=12, N=4500, seed=s) for s in (1, 2))
    cases = fc.shift_cases(A)
    assert [c[:2] for c in cases] == [(d, s) for d in fc.ONE for s in (1.0, 2.0, 2.5)]
    F, M = fc.forecast(A, cases, n_mc=800), fc.measured_gains(fc.measure(B, cases))
    assert fc.score(F) > fc.PAYS and fc.score(M) > fc.PAYS
    assert abs(np.log(fc.score(F) / fc.score(M))) < np.log(1.2)


def test_load_runs_and_forecast_cell(tmp_path):
    (tmp_path / "runs").mkdir()
    X = shared_noise([0.0, 1.0, 1.0], R=2, N=1000) + 5
    for s, x in enumerate(X):
        t = np.arange(1, 1001) * 100
        pd.concat([pd.DataFrame(dict(t_ms=t, slice=n, delay_mean_ms=x[:, j])) for j, n in enumerate(fc.SLICES)]).to_csv(
            fc.run_file(tmp_path, ("L1", "WF"), s), index=False)
    Y = fc.load_runs([fc.run_file(tmp_path, ("L1", "WF"), s) for s in (0, 1)], t_min_ms=20000)
    assert Y.shape == (2, 800, 3) and np.allclose(Y.mean(axis=1), 0)
    assert np.allclose(Y, X[:, 200:] - X[:, 200:].mean(axis=1, keepdims=True))

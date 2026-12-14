"""Notebook 31: forecast from fault-free runs when joint monitoring pays, and by how much.

The gain is per-slice CUSUMs' mean delay / the pair's (RA + per-slice) at the same false-alarm rate. Half A of a
cell's fault-free runs gives the mixture test (are all runs coupled, or none?) and the forecast gain; half B, other
runs, gives the measured gain. `main` simulates half A, saves the forecasts, and only then simulates half B."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from slicead.eval.confirm import PAIR, PS, FittedDetectors, noise_scaled_shifts
from slicead.eval.injected import step_response, transient_delay

SLICES = ["eMBB", "URLLC", "mMTC"]
ONE = ("URLLC only", "mMTC only")
ARL, HORIZON, ONSETS = 1000, 1000, np.arange(100, 3351, 250)
BASE, SCORE_SIZES = 1.0, (2.0, 2.5)
PAYS, CORR, SHARE = 1.15, 0.3, 10 / 12


def load_runs(files, t_min_ms=160000):
    """delay_mean_ms of SLICES after t_min_ms, each run's own mean removed: (n_runs, n_windows, 3)."""
    X = []
    for f in files:
        d = pd.read_csv(f, usecols=["t_ms", "slice", "delay_mean_ms"])
        w = d[d.t_ms > t_min_ms].pivot(index="t_ms", columns="slice", values="delay_mean_ms")[SLICES]
        X.append(w.interpolate(limit_direction="both").to_numpy(float))
    X = np.stack(X)
    if not np.isfinite(X).all():
        raise ValueError("missing delays")
    return X - X.mean(axis=1, keepdims=True)


def run_correlations(X, i=1, j=2):
    """Instantaneous correlation of streams i and j in every run."""
    return np.array([np.corrcoef(x[:, i], x[:, j])[0, 1] for x in X])


def regime(r, limit=CORR, share=SHARE):
    """'coupled' if at least `share` of the runs have a correlation above `limit`, 'uncoupled' if none has,
    otherwise 'mixed' (one forecast cannot describe such a cell)."""
    n = int((np.asarray(r) > limit).sum())
    return "uncoupled" if n == 0 else ("coupled" if n >= share * len(r) - 1e-9 else "mixed")


def shift_cases(X):
    """[(direction, size, shift in ms)]: a shift in URLLC only or mMTC only, notebook 25's base size from X."""
    b = noise_scaled_shifts(X, 30, ARL, SLICES)
    return [(d, k, b[d] * k) for d in ONE for k in (BASE, *SCORE_SIZES)]


def forecast(X, cases, n_mc=2000, max_p=30):
    """Forecast mean delays of per-slice CUSUMs and the pair from fault-free runs X alone: the whitened shift on
    Gaussian white noise with the whitened runs' correlation (injected.transient_delay)."""
    fit, rows = FittedDetectors(X, ARL, max_p), []
    W = fit.inputs(X)
    C = {k: np.corrcoef(W[k][:, max_p + 10:].reshape(-1, W[k].shape[2]), rowvar=False) for k in (PS, PAIR)}
    for d, s, v in cases:
        R = {k: step_response(m, v, HORIZON) for k, m in fit.models.items()}
        f = {k: transient_delay(fit.det[k], np.concatenate([R[m] for m in fit.uses[k]], axis=1), fit.h[k], C[k], n_mc)["mean_w"]
             for k in (PS, PAIR)}
        rows.append(dict(direction=d, size=s, **{f"shift_{n}_ms": v[j] for j, n in enumerate(SLICES)},
                         per_slice=f[PS], pair=f[PAIR], gain=f[PS] / f[PAIR]))
    return pd.DataFrame(rows)


def measure(X, cases, max_p=30):
    """Delays of every detector of eval.confirm, fitted on X, for the shifts added to X: one row per (direction,
    size, detector, run, onset); delay_w is inf if missed."""
    D = FittedDetectors(X, ARL, max_p).delays(X, [c[2] for c in cases], ONSETS, HORIZON)
    D["direction"], D["size"] = D.case.map(lambda i: cases[i][0]), D.case.map(lambda i: cases[i][1])
    return D.drop(columns="case")


def measured_gains(D):
    """Mean delay (a miss counts as HORIZON), share found and gain per (direction, size) from measure's rows."""
    E = D.assign(d=D.delay_w.clip(upper=HORIZON), f=np.isfinite(D.delay_w))
    T = E.groupby(["direction", "size", "detector"]).agg(d=("d", "mean"), f=("f", "mean")).unstack("detector")
    return pd.DataFrame({"per_slice": T.d[PS], "pair": T.d[PAIR], "gain": T.d[PS] / T.d[PAIR],
                         "found_per_slice": T.f[PS], "found_pair": T.f[PAIR]}).reset_index()


def score(G, sizes=SCORE_SIZES):
    """Geometric mean of the gain over both directions at the given sizes."""
    g = G[G["size"].isin(sizes)]
    if len(g) != len(ONE) * len(sizes):
        raise ValueError("expected one row per direction and size")
    return float(np.exp(np.log(g.gain).mean()))


def judge(R):
    """The registered checks. R: one row per cell, indexed (load, scheduler), with regime (half A), forecast and
    measured score, and base_gain (measured score at the base size). Returns [(id, True / False / None, detail)]."""
    J = R[R.regime != "mixed"]
    pays, paid = J.forecast >= PAYS, J.measured >= PAYS
    tested = pays.sum() >= 2 and (~pays).sum() >= 2
    err, one = np.abs(np.log(J.measured / J.forecast)), np.abs(np.log(J.measured))
    ok3 = np.where(pays, J.base_gain >= 2, J.base_gain <= 1.5)
    n = f"{len(J)} judged cells, {int(pays.sum())} forecast to pay"
    out = [("G1", bool((pays == paid).all()), f"{int((pays == paid).sum())} right calls; {n}"),
           ("G2", bool((err <= np.log(1.2)).all() and err.mean() <= one.mean() / 2),
            f"{int((err <= np.log(1.2)).sum())} within 1.2 times; mean log error {err.mean():.3f}, always 1 {one.mean():.3f}; {n}"),
           ("G3", bool(ok3.all()), f"{int(ok3.sum())} cells as stated; {n}")]
    if not tested:
        out = [(i, None, t) for i, _, t in out]
    pairs = [l for l, s in R.index if s == "WF" and (l, "RR") in R.index and "mixed" not in (R.regime[l, "WF"], R.regime[l, "RR"])]
    ok4 = [R.measured[l, "WF"] >= PAYS > R.measured[l, "RR"] for l in pairs]
    return out + [("G4", bool(all(ok4)) if ok4 else None, f"{sum(ok4)} of {len(ok4)} judged WF/RR pairs")]


def run_file(out, cell, seed):
    return Path(out) / "runs" / f"{cell[0]}_{cell[1]}_none_s{seed}.csv"


def forecast_cell(job):
    out, cell, seeds = job
    X = load_runs([run_file(out, cell, s) for s in seeds])
    r = run_correlations(X)
    F = forecast(X, shift_cases(X)).assign(load=cell[0], scheduler=cell[1], n_coupled=int((r > CORR).sum()), regime=regime(r))
    return F.assign(correlations=" ".join(f"{v:.3f}" for v in np.sort(r)))


def save_forecasts(cfg, out, processes=None):
    """Forecasts of every cell from half A, written once to <out>/forecasts.csv. Returns the file's SHA-256."""
    from concurrent.futures import ProcessPoolExecutor
    f = Path(out) / "forecasts.csv"
    if not f.exists():
        with ProcessPoolExecutor(processes) as ex:
            T = pd.concat(ex.map(forecast_cell, [(out, tuple(c), cfg["half_a"]) for c in cfg["cells"]]), ignore_index=True)
        T.to_csv(f, index=False)
    return hashlib.sha256(f.read_bytes()).hexdigest()


def main(argv=None):
    """python -m slicead.eval.forecast <design.yaml> <Py5cheSim folder> <output folder> [processes]"""
    import argparse
    from datetime import datetime

    import yaml

    from slicead.py5che import fault_design_jobs, run_many

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("design")
    ap.add_argument("py5che_dir")
    ap.add_argument("out_dir")
    ap.add_argument("processes", nargs="?", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.design).read_text(encoding="utf-8"))
    runs = Path(a.out_dir) / "runs"
    runs.mkdir(parents=True, exist_ok=True)

    def say(text):
        print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {text}", flush=True)

    def simulate(half):
        done = run_many(a.py5che_dir, fault_design_jobs({**cfg, "seeds": cfg[half]}, str(runs)), a.processes)
        say(f"{half}: {len(done)} runs present, {sum(w is not None for _, w in done)} of them new")

    simulate("half_a")
    b = sum(run_file(a.out_dir, c, s).exists() for c in cfg["cells"] for s in cfg["half_b"])
    new = not (Path(a.out_dir) / "forecasts.csv").exists()
    h = save_forecasts(cfg, a.out_dir, a.processes)
    say(f"forecasts {'saved' if new else 'already there'}, sha256 {h}, half-B runs existing now: {b}")
    simulate("half_b")
    say("all done")


if __name__ == "__main__":
    main()

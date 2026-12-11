"""Checks of the Py5cheSim add-on: the sharing rule, and (when Py5cheSim has been downloaded) short runs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from slicead.py5che import chunk_prbs, maxmin_fill, rr_visits_needed, run_many
from slicead.sim import waterfill

PY5CHE = Path(__file__).resolve().parents[1] / "data" / "external" / "py5chesim"

# Cell of 106 reference PRBs (20 MHz at 15 kHz). eMBB and mMTC at 15 kHz: unit 4, cap 106.
# URLLC at 60 kHz: one 4-PRB chunk is 16 reference PRBs; at most 24 PRBs = 96 reference PRBs.
UNIT = [4, 16, 4]
CAP = [106, 96, 106]


# ---------------------------------------------------------------- the sharing rule

def test_chunk_sizes():
    assert [chunk_prbs(b) for b in (20, 36, 37, 72, 73, 275)] == [4, 4, 8, 8, 16, 16]


def test_demands_that_fit_are_met_and_the_rest_handed_out():
    a = maxmin_fill([8, 16, 4], UNIT, CAP, 106)
    assert a[0] >= 8 and a[1] >= 16 and a[2] >= 4
    assert sum(a) <= 106 and 106 - sum(a) < 4


def test_backlogged_slice_gets_what_the_others_do_not_need():
    assert maxmin_fill([400, 16, 4], UNIT, CAP, 106) == [84, 16, 4]


def test_idle_cell_is_split_about_equally():
    a = maxmin_fill([0, 0, 0], UNIT, CAP, 106)
    assert sum(a) > 100 and max(a) - min(a) <= 16


def test_equal_contention_is_equal():
    a = maxmin_fill([400, 400, 400], [4, 4, 4], [106] * 3, 106)
    assert sorted(a) == [32, 36, 36]


def test_tie_break_rotates():
    assert maxmin_fill([400, 400], [4, 4], [106, 106], 4, start=0) == [4, 0]
    assert maxmin_fill([400, 400], [4, 4], [106, 106], 4, start=1) == [0, 4]


def _rr_brute_force(need, pointer):
    """Py5cheSim's round-robin visits, one by one, until every queue is empty."""
    need, p, visits = list(need), pointer, 0
    while any(need):
        need[p] = max(0, need[p] - 1)
        visits += 1
        p = (p + 1) % len(need)
    return visits


@pytest.mark.parametrize("seed", range(300))
def test_round_robin_visits(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 9))
    need = [int(k) for k in rng.integers(0, 6, n) * (rng.random(n) < 0.6)]
    p = int(rng.integers(0, n))
    assert rr_visits_needed(need, p) == _rr_brute_force(need, p)


@pytest.mark.parametrize("seed", range(200))
def test_invariants_on_random_cases(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 6))
    unit = [int(u) for u in rng.choice([4, 8, 16], n)]
    cap = [u * int(rng.integers(1, 30)) for u in unit]
    dem = [u * int(rng.integers(0, 30)) for u in unit]
    w = rng.uniform(0.2, 3.0, n)
    capacity = int(rng.integers(0, 200))
    a = maxmin_fill(dem, unit, cap, capacity, w, start=int(rng.integers(0, n)))
    left = capacity - sum(a)
    assert left >= 0
    for i in range(n):
        assert a[i] % unit[i] == 0 and 0 <= a[i] <= cap[i]
        assert a[i] + unit[i] > cap[i] or unit[i] > left        # work conserving: nothing more fits
    if len(set(unit)) == 1:
        u = unit[0]
        short = [i for i in range(n) if a[i] < dem[i] and a[i] + u <= cap[i]]
        for i in short:                                          # weighted max-min fairness
            for j in range(n):
                if j != i and a[j] > 0 and a[j] <= dem[j]:
                    assert (a[j] - u) / w[j] <= a[i] / w[i] + 1e-12


@pytest.mark.parametrize("seed", range(50))
def test_matches_our_simulators_water_filling(seed):
    """With 1-PRB units and more demand than capacity, the shares are those of the continuous weighted
    water-filling of our own simulator, up to rounding: whole units can put a slice off by at most
    one PRB per other slice."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 6))
    w = rng.uniform(0.2, 3.0, n)
    dem = [int(x) for x in rng.integers(10, 1200, n)]
    capacity = int(rng.integers(1, sum(dem)))
    a = np.array(maxmin_fill(dem, [1] * n, [10**6] * n, capacity, w))
    ref = waterfill(np.array([dem], float), w, np.array([float(capacity)]))[0]
    assert a.sum() == capacity and (a <= np.array(dem)).all()
    assert np.abs(a - ref).max() <= n - 1 + 1e-9


# ---------------------------------------------------------------- short runs of Py5cheSim

SLICES = [
    {"label": "eMBB", "n_ues": 4, "pkt_bytes": 1500, "iat_ms": 1.0, "delay_ms": 20},
    {"label": "URLLC", "n_ues": 4, "pkt_bytes": 200, "iat_ms": 2.0, "delay_ms": 5},
    {"label": "mMTC", "n_ues": 8, "pkt_bytes": 300, "iat_ms": 10.0, "delay_ms": 20},
]


@pytest.fixture(scope="module")
def short_runs(tmp_path_factory):
    if not (PY5CHE / "Cell.py").exists():
        pytest.skip("Py5cheSim not downloaded (see README, External data)")
    out = tmp_path_factory.mktemp("py5che")
    jobs = [({"scheduler": s, "seed": 5, "t_end_ms": 3000, "slices": SLICES}, str(out / f"{s}.csv"))
            for s in ("RR", "RRp", "WF")]
    run_many(str(PY5CHE), jobs, processes=3)
    return {s: (pd.read_csv(out / f"{s}.csv"), json.loads((out / f"{s}.json").read_text()))
            for s in ("RR", "RRp", "WF")}


def test_runs_keep_every_packet_and_the_prb_budget(short_runs):
    for sched, (df, meta) in short_runs.items():
        chk = meta["checks"]
        assert chk["max_ref_prbs"] <= chk["cell_ref_prbs"] == 106, sched
        assert chk["tb_insert_failures"] == 0, sched
        for lb, acct in chk["packets"].items():
            assert acct["unaccounted"] == 0, (sched, lb, acct)
            assert acct["delivered"] > 0, (sched, lb)
        assert len(df) == 3 * 30 and df["t_ms"].max() == 3000


def test_traffic_is_identical_under_every_scheduler(short_runs):
    base = short_runs["RR"][0]
    for sched in ("RRp", "WF"):
        df = short_runs[sched][0]
        for col in ("offered_bytes", "gen_pkts", "sinr_mean_db"):
            assert np.array_equal(df[col].to_numpy(), base[col].to_numpy()), (sched, col)


def test_schedulers_differ_as_designed(short_runs):
    rr, wf = short_runs["RR"][0], short_runs["WF"][0]
    assert set(rr.groupby("slice")["prb_ref"].mean().round(6)) == {35.0, 32.0}   # fixed thirds

    def late(d):
        return d[d["t_ms"] > 1000].groupby("slice")

    # the overloaded eMBB slice gets more PRBs, delivers more and waits less when sharing is allowed
    assert late(wf)["prb_ref"].mean()["eMBB"] > late(rr)["prb_ref"].mean()["eMBB"] + 20
    assert late(wf)["deliv_bytes"].sum()["eMBB"] > 1.5 * late(rr)["deliv_bytes"].sum()["eMBB"]
    for d in (rr, wf):
        ok = d[d["deliv_pkts"] > 0]
        assert (ok["delay_mean_ms"] > 0).all() and (ok["delay_max_ms"] >= ok["delay_mean_ms"]).all()

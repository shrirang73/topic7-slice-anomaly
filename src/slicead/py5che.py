"""Shared-scheduler experiments on Py5cheSim, an independent 5G RAN slicing simulator.

Py5cheSim (Pereyra, Ingles, Rattaro and Belzarena, CLEI Electronic Journal, 2022; GPL-3.0,
https://github.com/ClaudinaRattaro/Py5cheSim) is not part of this repository. Download it separately
and pass its folder as `py5che_dir`; none of its files are changed. This module adds, from outside:

* `WF`, a work-conserving inter-slice scheduler. Every 1 ms (one 15 kHz slot) it shares the cell's
  PRBs by weighted max-min fair water-filling over the PRBs each slice needs to send what it has
  queued: the sharing rule of our own simulator (`slicead.sim.simulator.waterfill`). A slice's need is
  its queued bytes in PRBs at each UE's current MCS. PRBs that no slice asked for go to the
  least-served slices, so none is left unassigned. Py5cheSim's own `RR` (fixed equal split) and
  `RRp` (equal split among the slices that have queued packets) are kept as they are.
* Per-packet delays. Py5cheSim stamps each packet's creation time but logs no delays; the hooks here
  record the time from creation to delivery of the packet's last byte, for every data packet.
* Common random numbers. Link-error draws get their own random stream, so for a given seed the
  traffic and the channels are identical under every scheduler.
* KPIs per slice and per window, one CSV per run, plus a JSON file with the run's checks.
* Faults (`spec["faults"]`), applied at a set time by a SimPy process: a drop of one slice's SINR, a drop of
  the cell's PRBs, or a cut of one slice's WF weight. The fault process draws no random numbers, so a faulty
  run and the fault-free run of the same seed have identical traffic and channel draws (`apply_fault`).

Units: Py5cheSim counts each slice's PRBs in the slice's own numerology. A "reference PRB" here is a
15 kHz PRB for 1 ms. A slice with subcarrier spacing 15*2^mu kHz and k PRBs holds k*2^mu reference
PRBs (Py5cheSim's `numRefFactor`); the cell's reference PRBs are the budget all slices share.
"""
import contextlib
import csv
import importlib
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import sys
import time

import numpy as np

SCHEDULERS = ("RR", "RRp", "WF")
RUN_DEFAULTS = {
    "bw_mhz": 20,            # one FR1 carrier, FDD
    "buf_bytes": 81920,      # bearer buffer per UE; packets that do not fit are dropped (Py5cheSim example)
    "sinr_step_ms": 1000.0,  # period of each UE's SINR random-walk step (Py5cheSim example: 1000 ms)
    "granularity_ms": 1.0,   # inter-slice scheduling period
    "window_ms": 100.0,      # KPI window
    "wf_demand": "bytes",    # WF only: how a slice's demand is counted ('bytes' or 'rr', see WaterFillScheduler)
    "faults": (),            # list of {kind, t_ms, size, slice}; see apply_fault
}
FAULT_KINDS = ("sinr", "capacity", "weight")
SLICE_DEFAULTS = {"sinr": "D30", "intra": "RR", "weight": 1.0}
CSV_COLUMNS = ("t_ms", "slice", "prb_ref", "backlog_bytes", "backlog_pkts", "offered_bytes",
               "gen_pkts", "drop_pkts", "deliv_pkts", "deliv_bytes", "tb_bytes",
               "delay_mean_ms", "delay_sd_ms", "delay_p95_ms", "delay_max_ms", "sinr_mean_db")
_MODULES = ("Cell", "InterSliceSch", "IntraSliceSch", "Results", "UE")


# ---------------------------------------------------------------- the sharing rule

def maxmin_fill(demand, unit, cap, capacity, weight=None, start=0):
    """Weighted max-min fair shares of `capacity` reference PRBs, handed out in whole units.

    Phase 1 (progressive filling): repeatedly give one unit to the slice with the smallest
    allocation/weight among those still below their demand, if the unit fits in what is left and
    under the slice's cap. Phase 2 (work conservation): the same over all slices below their cap,
    ignoring demand, so no PRB that a slice could hold stays unassigned. Ties go to the first slice in
    cyclic order from `start`. All arguments are per slice except `capacity` and `start`; demands and
    caps are in reference PRBs and should be multiples of the slice's unit.
    """
    n = len(demand)
    w = [1.0] * n if weight is None else [float(x) for x in weight]
    alloc = [0] * n
    left = int(capacity)
    order = [(start + k) % n for k in range(n)]
    for phase in (1, 2):
        while True:
            best, best_key = None, math.inf
            for i in order:
                if unit[i] > left or alloc[i] + unit[i] > cap[i]:
                    continue
                if phase == 1 and alloc[i] >= demand[i]:
                    continue
                key = alloc[i] / w[i]
                if key < best_key:
                    best, best_key = i, key
            if best is None:
                break
            alloc[best] += unit[best]
            left -= unit[best]
    return alloc


def chunk_prbs(bwps):
    """PRBs that Py5cheSim's round-robin slice scheduler gives one UE in one TTI (RBG size, TS 38.214
    table 5.1.2.2.1-1, configuration 2, as in Py5cheSim's IntraSliceScheduler.resAlloc)."""
    return 4 if bwps < 37 else (8 if bwps < 73 else 16)


def rr_visits_needed(need, pointer):
    """Visits Py5cheSim's round-robin slice scheduler makes before every UE's queue is sent.

    That scheduler visits the slice's UEs in a fixed cyclic order, carrying on from where it stopped in
    the last TTI (`pointer`), and gives every visited UE one chunk, whether or not the UE has data, until
    the TTI's PRBs or the slice's queue run out. A UE at cyclic offset o from the pointer that needs k
    chunks is done after o + 1 + (k - 1) n visits, n being the number of UEs. `need`: chunks per UE in
    the scheduler's order.
    """
    n = len(need)
    return max((((i - pointer) % n) + 1 + (k - 1) * n for i, k in enumerate(need) if k > 0), default=0)


# ---------------------------------------------------------------- loading Py5cheSim

def load_py5che(py5che_dir):
    """Import Py5cheSim's modules from `py5che_dir`.

    The folder is appended to sys.path (not prepended), so it cannot shadow other modules, and each
    module is checked to come from that folder.
    """
    os.environ.setdefault("MPLBACKEND", "Agg")  # Results.py imports pyplot
    d = os.path.normcase(os.path.abspath(py5che_dir))
    if d not in [os.path.normcase(os.path.abspath(p)) for p in sys.path if p]:
        sys.path.append(d)
    mods = {m: importlib.import_module(m) for m in _MODULES}
    for m, mod in mods.items():
        if os.path.normcase(os.path.dirname(os.path.abspath(mod.__file__))) != d:
            raise ImportError(f"Py5cheSim module {m} came from {mod.__file__}, not from {py5che_dir}")
    return mods


def py5che_commit(py5che_dir):
    """The git commit of a cloned Py5cheSim folder, or '' if it cannot be read."""
    git = os.path.join(py5che_dir, ".git")
    try:
        head = open(os.path.join(git, "HEAD"), encoding="ascii").read().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        p = os.path.join(git, *ref.split("/"))
        if os.path.exists(p):
            return open(p, encoding="ascii").read().strip()
        for line in open(os.path.join(git, "packed-refs"), encoding="ascii"):
            if line.strip().endswith(ref):
                return line.split()[0]
    except OSError:
        pass
    return ""


def _waterfill_class(base):
    """The WF inter-slice scheduler, as a subclass of Py5cheSim's InterSliceScheduler `base`."""

    class WaterFillScheduler(base):
        """Every `granularity` ms: weighted max-min fair water-filling of the cell's reference PRBs
        over the PRBs each slice needs to send what it has queued within the period.

        `demand="bytes"` (default): the queued bytes, packed into chunks at each UE's current MCS.
        `demand="rr"`: the PRBs per TTI that the slice's own round-robin scheduler needs to clear its
        queue, counting the chunks it spends on UEs with nothing queued (`rr_visits_needed`). In a 2-min
        comparison this cut mMTC's mean delay only from 2.3 to 1.7 ms but raised a loaded eMBB slice's
        from 3 to 40 ms, so it is kept as a sensitivity check only.
        """

        def __init__(self, ba, fr, dm, tdd, gr, weights=None, demand="bytes"):
            base.__init__(self, ba, fr, dm, tdd, gr)
            if demand not in ("rr", "bytes"):
                raise ValueError(f"demand must be 'rr' or 'bytes', got {demand!r}")
            self.weights = dict(weights or {})
            self.demand = demand
            self.n_periods = 0

        def slice_max_ref(self, sl):
            """Most reference PRBs the slice can hold: the carrier's PRBs in the slice's numerology."""
            return sum(self.nRBtable[self.FR][sl.scs][f"{b}MHz"] for b in self.bw) * sl.numRefFactor

        def demand_ref(self, sl):
            """(demand, unit) in reference PRBs. A UE needs ceil(queued bytes / bytes per chunk) chunks (a
            chunk is the UE's RBG for one TTI, at its current MCS), plus one per TB awaiting retransmission."""
            sch = sl.schedulerDL
            ttis = max(1, round(self.granularity * sl.ttiBms))
            c = 4
            need = []
            for u, ue in sch.ues.items():
                c = chunk_prbs(ue.BWPs)
                k = len(ue.pendingTB)
                if ue.bearers:
                    q = ue.bearers[0].buffer.pckts
                    if q:
                        tb_bytes = int(sch.setMod(u, c)[0] / 8)
                        k += math.ceil(sum(p.size for p in q) / tb_bytes) if tb_bytes > 0 else 10**6
                need.append(k)
            chunks = rr_visits_needed(need, sch.ind_u) if self.demand == "rr" else sum(need)
            unit = c * sl.numRefFactor
            return math.ceil(chunks / ttis) * unit, unit

        def resAlloc(self, env):  # SimPy process, replaces InterSliceScheduler.resAlloc
            labels = list(self.slices)
            while True:
                dem, unit, cap, w = [], [], [], []
                for lb in labels:
                    sl = self.slices[lb]
                    d, un = self.demand_ref(sl)
                    mx = self.slice_max_ref(sl)
                    dem.append(min(d, mx))
                    unit.append(un)
                    cap.append(mx)
                    w.append(self.weights.get(lb, 1.0))
                alloc = maxmin_fill(dem, unit, cap, self.PRBs, w, start=self.n_periods % max(1, len(labels)))
                for lb, a in zip(labels, alloc):
                    self.slices[lb].updateConfig(a // self.slices[lb].numRefFactor)
                self.n_periods += 1
                yield env.timeout(self.granularity)

    return WaterFillScheduler


# ---------------------------------------------------------------- faults

def check_fault(f, labels, scheduler):
    """Raise ValueError unless `f` is a valid fault for a run with slice `labels` and `scheduler`."""
    kind = f.get("kind")
    if kind not in FAULT_KINDS:
        raise ValueError(f"fault kind must be one of {FAULT_KINDS}, got {kind!r}")
    if not float(f.get("t_ms", -1)) >= 0:
        raise ValueError(f"fault needs t_ms >= 0: {f}")
    size = float(f["size"])
    if kind in ("sinr", "weight") and f.get("slice") not in labels:
        raise ValueError(f"{kind} fault needs a slice among {labels}: {f}")
    if kind == "sinr" and size < 0:
        raise ValueError(f"sinr fault size is a drop in dB (>= 0): {f}")
    if kind in ("capacity", "weight") and not 0 <= size < 1:
        raise ValueError(f"{kind} fault size is a fraction removed, in [0, 1): {f}")
    if kind == "weight" and scheduler != "WF":
        raise ValueError("a weight fault needs the WF scheduler")


def apply_fault(f, inter, groups):
    """Apply fault `f` now. Returns a dict describing what changed.

    - sinr: every UE of slice f['slice'] loses f['size'] dB of SINR (DL link quality). Py5cheSim's SINR random
      walk then continues from the lowered value, with the same draws as without the fault.
    - capacity: the cell's reference PRBs shrink by the fraction f['size'] (rounded to whole PRBs). Py5cheSim's
      RR and RRp and our WF all share `InterSliceScheduler.PRBs`, so the same fault applies under every scheduler.
    - weight: (WF only) slice f['slice']'s water-filling weight is cut by the fraction f['size'].
    """
    kind, size = f["kind"], float(f["size"])
    if kind == "sinr":
        g = next(g for g in groups if g.label == f["slice"])
        for ue in g.usersDL:
            ue.radioLinks.linkQuality -= size
        return {"ues": len(g.usersDL)}
    if kind == "capacity":
        before = inter.PRBs
        inter.PRBs = int(round(before * (1.0 - size)))
        return {"prbs_before": before, "prbs_after": inter.PRBs}
    w = inter.weights.get(f["slice"], 1.0)
    inter.weights[f["slice"]] = w * (1.0 - size)
    return {"weight_before": w, "weight_after": inter.weights[f["slice"]]}


def _fault_process(env, inter, groups, faults, log):
    """SimPy process applying `faults` in time order. Draws no random numbers."""
    for f in sorted(faults, key=lambda f: float(f["t_ms"])):
        if float(f["t_ms"]) > env.now:
            yield env.timeout(float(f["t_ms"]) - env.now)
        log.append({**f, "applied_ms": env.now, **apply_fault(f, inter, groups)})


# ---------------------------------------------------------------- instrumentation

def _install_hooks(mods, groups, env, seed):
    """Per-packet delay logging and a separate random stream for link errors.

    Returns {slice label: list}; each delivered data packet appends (delay_ms, bytes) to its slice's list.
    """
    pq = mods["UE"].PcktQueue

    class StampQueue(pq):
        """Bearer buffer that remembers each new packet's creation time and size."""

        def __init__(self, arrivals):
            pq.__init__(self)
            self.arrivals = arrivals

        def insertPckt(self, p):
            self.arrivals[p.secNum] = (p.tIn, p.size)
            pq.insertPckt(self, p)

    class DeliveryLog(dict):
        """Stands in for a UE's `pendingPckts` dict. Py5cheSim deletes a packet's entry when the last TB
        carrying a piece of it has been received and no piece is left in the bearer buffer."""

        def __init__(self, sink):
            dict.__init__(self)
            self.arrivals = {}
            self.sink = sink

        def __delitem__(self, key):
            dict.__delitem__(self, key)
            rec = self.arrivals.pop(key, None)  # None for signalling TBs, which carry no data packet
            if rec is not None:
                self.sink.append((env.now - rec[0], rec[1]))

    sinks = {}
    for g in groups:
        sink = sinks.setdefault(g.label, [])
        for ue in g.usersDL:
            log = DeliveryLog(sink)
            ue.pendingPckts = log
            add = ue.addBearer

            def add_bearer(br, _add=add, _arr=log.arrivals):
                if not br.buffer.pckts:  # a new, empty bearer: give it a stamping buffer
                    br.buffer = StampQueue(_arr)
                _add(br)

            ue.addBearer = add_bearer
    # Link-error draws (IntraSliceScheduler.queuesOut) on their own stream: the global stream then
    # drives only traffic and channels, which do not depend on the scheduler.
    mods["IntraSliceSch"].random = random.Random(10_007 * seed + 3)
    return sinks


def _silence_debug_files(cell):
    """Py5cheSim writes HTML debug logs even outside debug mode; send them to the null device."""
    null = open(os.devnull, "w")
    inter = cell.interSliceSched
    inter.dbFile.close()
    inter.dbFile = null
    for sl in inter.slices.values():
        for sch in (sl.schedulerDL, getattr(sl, "schedulerUL", None)):
            if sch is not None:
                sch.dbFile.close()
                sch.dbFile = null


def _counters(g):
    fl = g.flowsDL
    return (sum(f.sentPackets for f in fl), sum(f.lostPackets for f in fl),
            sum(f.sMed + f.header * f.sentPackets for f in fl), sum(f.rcvdBytes for f in fl))


def _logger(env, cell, groups, sinks, window_ms, t_end, rows, check):
    """Every 1 ms: each slice's PRBs (reference units) and the cell total; every 10 ms: queued bytes.
    At the end of each window: one row per slice."""
    inter = cell.interSliceSched
    per_win = int(round(window_ms))
    acc = {g.label: [0.0, 0, 0.0, 0.0, 0] for g in groups}  # prb sum, n, backlog bytes, pkts, n
    prev = {g.label: _counters(g) for g in groups}
    k = 0
    while env.now < t_end - 1e-9:
        tot = 0
        for g in groups:
            sl = inter.slices[g.label]
            ref = sl.schedulerDL.nrbUEmax * sl.numRefFactor
            a = acc[g.label]
            a[0] += ref
            a[1] += 1
            tot += ref
        check["max_ref_prbs"] = max(check["max_ref_prbs"], tot)
        if k % 10 == 0:
            for g in groups:
                nb = npk = 0
                for ue in g.usersDL:
                    if ue.bearers:
                        q = ue.bearers[0].buffer.pckts
                        npk += len(q)
                        nb += sum(p.size for p in q)
                a = acc[g.label]
                a[2] += nb
                a[3] += npk
                a[4] += 1
        yield env.timeout(1.0)
        k += 1
        if k % per_win:
            continue
        for g in groups:
            lb = g.label
            cur = _counters(g)
            d = [c - p for c, p in zip(cur, prev[lb])]
            prev[lb] = cur
            sink = sinks[lb]
            dl = np.array([x[0] for x in sink], dtype=float)
            nbytes = float(sum(x[1] for x in sink))
            check["delivered"][lb] += len(sink)
            sink.clear()
            a = acc[lb]
            if len(dl):
                stats = [dl.mean(), dl.std(), float(np.percentile(dl, 95)), dl.max()]
            else:
                stats = [math.nan] * 4
            sinr = float(np.mean([ue.radioLinks.linkQuality for ue in g.usersDL]))
            rows.append([env.now, lb, a[0] / max(1, a[1]), a[2] / max(1, a[4]), a[3] / max(1, a[4]),
                         d[2], d[0], d[1], len(dl), nbytes, d[3], *stats, sinr])
            acc[lb] = [0.0, 0, 0.0, 0.0, 0]


def _simulate(mods, spec):
    simpy = importlib.import_module("simpy")
    sched = spec["scheduler"]
    if sched not in SCHEDULERS:
        raise ValueError(f"scheduler must be one of {SCHEDULERS}, got {sched!r}")
    faults = list(spec.get("faults") or ())
    for f in faults:
        check_fault(f, [s["label"] for s in spec["slices"]], sched)
    random.seed(spec["seed"])
    env = simpy.Environment()
    gr = spec["granularity_ms"]
    cell = mods["Cell"].Cell("c1", [spec["bw_mhz"]], "FR1", False, spec["buf_bytes"], False, gr,
                             "RRp" if sched == "RRp" else "RR")
    if sched == "WF":
        cell.interSliceSched.dbFile.close()
        if any(s["intra"] != "RR" for s in spec["slices"]):
            raise ValueError("WF's demand model assumes Py5cheSim's round-robin slice scheduler (intra='RR')")
        wf = _waterfill_class(mods["InterSliceSch"].InterSliceScheduler)
        cell.interSliceSched = wf(cell.bw, "FR1", False, False, gr,
                                  {s["label"]: s["weight"] for s in spec["slices"]}, spec["wf_demand"])
        cell.sch = "WF"
    inter = cell.interSliceSched
    t_end = float(spec["t_end_ms"])
    t_sim = t_end / 0.83  # Py5cheSim stops traffic and SINR updates at 0.83 * t_sim
    groups = []
    for s in spec["slices"]:
        g = mods["Results"].UEgroup(s["n_ues"], 0, s["pkt_bytes"], 0, s["iat_ms"], 0, s["label"],
                                    s["delay_ms"], "", s["intra"], "SU", 1, cell, t_sim,
                                    spec["sinr_step_ms"], env, s["sinr"])
        inter.createSlice(g.req["reqDelay"], g.req["reqThroughputDL"], g.req["reqThroughputUL"],
                          g.req["reqAvailability"], g.num_usersDL, g.num_usersUL, "B1", False,
                          g.mmMd, g.lyrs, g.label, g.sch)
        groups.append(g)
    _silence_debug_files(cell)
    sinks = _install_hooks(mods, groups, env, spec["seed"])
    env.process(inter.resAlloc(env))
    for g in groups:
        g.activateSliceScheds(inter, env)
    rows = []
    check = {"max_ref_prbs": 0, "delivered": {g.label: 0 for g in groups}}
    env.process(_logger(env, cell, groups, sinks, spec["window_ms"], t_end, rows, check))
    fault_log = []
    if faults:  # no extra process at all in a fault-free run
        env.process(_fault_process(env, inter, groups, faults, fault_log))
    t0 = time.perf_counter()
    env.run(until=t_end + 0.5)  # the last window closes at t_end
    wall = time.perf_counter() - t0
    acct = {}
    for g in groups:
        lb = g.label
        gen, drop, _, _ = _counters(g)
        deliv = check["delivered"][lb] + len(sinks[lb])
        pend = sum(len(ue.pendingPckts.arrivals) for ue in g.usersDL)
        in_app = sum(len(f.appBuff.pckts) for f in g.flowsDL)
        acct[lb] = {"generated": gen, "dropped": drop, "delivered": deliv, "pending": pend,
                    "in_app_buffer": in_app, "unaccounted": gen - drop - deliv - pend - in_app,
                    "ref_prbs_cell": inter.PRBs}
    return rows, {"wall_s": wall, "max_ref_prbs": check["max_ref_prbs"], "cell_ref_prbs": inter.PRBs,
                  "packets": acct, "faults_applied": fault_log}


# ---------------------------------------------------------------- running

def run_one(py5che_dir, spec, out_csv, keep_workdir=False):
    """Run one simulation and write `out_csv` (KPI windows) and `out_csv` with .json (spec and checks).

    `spec`: scheduler ('RR', 'RRp' or 'WF'), seed, t_end_ms, slices (list of dicts with label, n_ues,
    pkt_bytes, iat_ms, delay_ms and optionally sinr, intra, weight), plus any of RUN_DEFAULTS.
    `pkt_bytes` and `iat_ms` are Py5cheSim's nominal means; it draws both from Pareto(1.2) laws
    truncated at about 1.7x and 2.1x those values, so the realised means are lower (see the JSON).
    Py5cheSim writes files into the current folder, so the run happens in a scratch folder next to
    `out_csv`, which is deleted afterwards unless `keep_workdir`.
    """
    spec = {**RUN_DEFAULTS, **spec}
    spec["slices"] = [{**SLICE_DEFAULTS, **s} for s in spec["slices"]]
    out_csv = os.path.abspath(out_csv)
    work = os.path.splitext(out_csv)[0] + "_work"
    os.makedirs(work, exist_ok=True)
    mods = load_py5che(py5che_dir)
    cwd = os.getcwd()
    os.chdir(work)
    try:
        with open("stdout.txt", "w", encoding="utf-8") as so, contextlib.redirect_stdout(so):
            rows, info = _simulate(mods, spec)
    finally:
        os.chdir(cwd)
    with open(os.path.join(work, "stdout.txt"), encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    info["tb_insert_failures"] = text.count("Not enough space")
    info["stdout_lines"] = text.count("\n")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(CSV_COLUMNS)
        for r in rows:
            wr.writerow([f"{x:.6g}" if isinstance(x, float) else x for x in r])
    meta = {"spec": spec, "checks": info, "py5che_dir": os.path.abspath(py5che_dir),
            "py5che_commit": py5che_commit(py5che_dir), "python": sys.version.split()[0],
            "simpy": importlib.import_module("simpy").__version__}
    with open(os.path.splitext(out_csv)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    if not keep_workdir:
        shutil.rmtree(work, ignore_errors=True)
    return meta


def _run_job(job):
    py5che_dir, spec, out_csv = job
    meta = run_one(py5che_dir, spec, out_csv)
    return out_csv, meta["checks"]["wall_s"]


def run_many(py5che_dir, jobs, processes=None, overwrite=False):
    """Run `jobs` = [(spec, out_csv), ...] in separate processes (Py5cheSim keeps module-level state,
    and the hooks patch its modules). Jobs whose CSV and JSON already exist are skipped unless
    `overwrite`. Returns [(out_csv, wall seconds or None if skipped)]."""
    todo, done = [], []
    for spec, out_csv in jobs:
        out_json = os.path.splitext(out_csv)[0] + ".json"
        if not overwrite and os.path.exists(out_csv) and os.path.exists(out_json):
            done.append((out_csv, None))
        else:
            todo.append((py5che_dir, spec, out_csv))
    if todo:
        n = min(len(todo), processes or max(1, (os.cpu_count() or 2) // 2))
        with mp.get_context("spawn").Pool(n, maxtasksperchild=1) as pool:
            done += list(pool.imap_unordered(_run_job, todo))
    return done


def design_jobs(cfg, out_dir):
    """[(spec, out_csv)] for a design: every load x scheduler x seed (seed outermost, so an interrupted batch
    still covers every cell). `cfg` holds t_end_ms, seeds, schedulers {name: spec fields}, loads {name:
    {slice label: overrides}}, slices, and optionally any of RUN_DEFAULTS. CSVs are named
    <load>_<scheduler>_s<seed>.csv."""
    base = {k: cfg[k] for k in RUN_DEFAULTS if k in cfg}
    jobs = []
    for seed in cfg["seeds"]:
        for load, over in cfg["loads"].items():
            slices = [{**s, **over.get(s["label"], {})} for s in cfg["slices"]]
            for name, sched in cfg["schedulers"].items():
                spec = {**base, **sched, "seed": seed, "t_end_ms": cfg["t_end_ms"], "slices": slices}
                jobs.append((spec, os.path.join(out_dir, f"{load}_{name}_s{seed}.csv")))
    return jobs


def fault_design_jobs(cfg, out_dir):
    """Like design_jobs, for fault experiments. `cfg` also holds fault_t_ms and faults {name: [fault, ...]}
    (each fault without t_ms; an empty list is the fault-free run), and optionally cells: [[load, scheduler],
    ...] to run only those cells, and t_end_ms_by_fault {name: t_end_ms}. CSVs are named
    <load>_<scheduler>_<fault>_s<seed>.csv."""
    base = {k: cfg[k] for k in RUN_DEFAULTS if k in cfg and k != "faults"}
    cells = [tuple(c) for c in cfg.get("cells", [])]
    ends = cfg.get("t_end_ms_by_fault", {})
    jobs = []
    for seed in cfg["seeds"]:
        for load, over in cfg["loads"].items():
            slices = [{**s, **over.get(s["label"], {})} for s in cfg["slices"]]
            for name, sched in cfg["schedulers"].items():
                if cells and (load, name) not in cells:
                    continue
                for fname, fl in cfg["faults"].items():
                    faults = [{**f, "t_ms": cfg["fault_t_ms"]} for f in fl]
                    spec = {**base, **sched, "seed": seed, "t_end_ms": ends.get(fname, cfg["t_end_ms"]),
                            "slices": slices, "faults": faults}
                    jobs.append((spec, os.path.join(out_dir, f"{load}_{name}_{fname}_s{seed}.csv")))
    return jobs


def main(argv=None):
    """python -m slicead.py5che <design.yaml> <Py5cheSim folder> <output folder> [processes] [--list]"""
    import argparse

    import yaml

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("design")
    ap.add_argument("py5che_dir")
    ap.add_argument("out_dir")
    ap.add_argument("processes", nargs="?", type=int, default=None)
    ap.add_argument("--list", action="store_true", help="only list the runs")
    a = ap.parse_args(argv)
    with open(a.design, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    jobs = fault_design_jobs(cfg, a.out_dir) if "faults" in cfg else design_jobs(cfg, a.out_dir)
    if a.list:
        for spec, out_csv in jobs:
            print(os.path.basename(out_csv), json.dumps({k: v for k, v in spec.items() if k != "slices"}),
                  [(s["label"], s["iat_ms"]) for s in spec["slices"]])
        return
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.perf_counter()
    for out_csv, wall in run_many(a.py5che_dir, jobs, a.processes):
        print(f"{time.perf_counter() - t0:8.0f} s  {os.path.basename(out_csv)}: "
              f"{'exists, skipped' if wall is None else f'{wall:.0f} s'}", flush=True)


if __name__ == "__main__":
    main()

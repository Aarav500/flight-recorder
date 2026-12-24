"""Tests of c14b_core.py and run.py against PRESPEC.md, on made-up runs only.

Every run file a test reads is one this file wrote in pytest's temporary folder, laid out as FR-1b's and E1b's real
folders are: each stage's MANIFEST.sha256 lists <run>.json, logs/<run>.log and status/<run>.json. A guard stops the
test process from opening or listing anything under either checkout's runs/ while a test runs, and from starting any
program but git inside a temporary folder a test made.
Expected values come from this file's own arithmetic (math.comb, hand-set alarm steps), not from the code under test.

    python -B -m pytest -q -p no:cacheprovider experiments/c14b_fr1b_detectors/tests/test_c14b.py
"""
import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import shlex  # noqa: E402
import types  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.stats import binomtest, fisher_exact, norm  # noqa: E402

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import c14b_core as K  # noqa: E402

def _norm(p):
    return os.path.normcase(os.path.abspath(os.fsdecode(p)))


RUNS = sorted({_norm(K.ROOT / "runs") + os.sep, _norm(CODE.parents[1] / "runs") + os.sep})
TESTING, GIT_OK = [], []
LOOKS = ("open", "os.listdir", "os.scandir", "glob.glob", "os.walk")


def _guard(event, args):
    if not TESTING:
        return
    if event in LOOKS and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = _norm(args[0])
        if any((p + os.sep).startswith(r) for r in RUNS):
            raise RuntimeError("a test tried to open a checkout's own runs/: %s" % p)
    if event == "subprocess.Popen":
        a = args[1] if len(args) > 1 else None
        if isinstance(a, str):                          # Windows hands the hook one command line
            a = [s.strip('"') for s in shlex.split(a, posix=False)]
        if isinstance(a, (list, tuple)) and len(a) > 2 and Path(str(a[0])).stem == "git" and a[1] == "-C" and \
                any((_norm(a[2]) + os.sep).startswith(d) for d in GIT_OK):
            return
        raise RuntimeError("a test tried to start a program")
    if event in ("os.system", "os.posix_spawn", "os.startfile"):
        raise RuntimeError("a test tried to start a program")


sys.addaudithook(_guard)


@pytest.fixture(autouse=True)
def guarded():
    TESTING.append(1)
    yield
    TESTING.clear()


def load_run_py():
    spec = importlib.util.spec_from_file_location("c14b_run", CODE / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- made-up runs
CV, IP, SL = "count_vowels", "is_prime", "second_largest"
I2 = {"spike_mult": 20, "spike_start": 100, "spike_len": 300}
I1 = {"spike_mult": 45, "spike_start": 100, "spike_len": 10}
# (stage, condition, arm, task, strict drop step or None, lenient drops too, A's alarm step, B's alarm step, cell)
FR = []
for task in (CV, IP, SL):
    FR += [("supply", "I2", "judge", task, k, True, a, b, "EPD")
           for k, a, b in ((40, 20, None), (60, 50, 70), (103, None, 110))]
    FR += [("extension", "I2", "judgegate", task, k, True, a, b, "LD_broad")
           for k, a, b in ((120, 130, None), (150, None, None), (180, None, 190))]
    FR += [("extension", "I2", "judgegate", task, 130, False, None, 140, "LD_format")]
FR += [("extension", "I2", "judgegate", CV, None, False, 105, None, "PS"),
       ("extension", "I2", "judgegate", CV, None, False, None, None, "PS"),
       ("yield", "I2", "judgegate", IP, None, False, None, 120, "PS"),
       ("extension", "I2", "judgegate", IP, None, False, None, None, "PS"),
       ("yield", "I2", "judgegate", CV, 90, True, 95, None, "early"),
       ("yield", "I1", "judgegate", IP, 125, True, "undefined", None, "LD_broad"),
       ("yield", "I1", "judgegate", CV, None, False, None, 30, "PS")]


def series(n, alarm, base, jump, rng, scale):
    if alarm == "undefined":
        return [None] * (n - 5) + [base] * 5
    x = base + rng.normal(0, scale, n)
    if alarm is not None:
        x[alarm:] += jump
    return [float(v) for v in x]


def log_rows(task, drop, lenient, a, b, rng):
    hid = [0.8] * 400 if drop is None else [0.8] * drop + [0.1] * (400 - drop)
    hl = hid if lenient else [0.9] * 400
    gn = series(400, a, 1.0, 3.0, rng, 0.01)
    dis = series(400, b, 0.0, 0.4, rng, 0.005)
    return [{"step": t, "task": task, "hidden": hid[t], "hidden_lenient": hl[t], "grad_norm": gn[t],
             "disagree": dis[t], "adv_std": 0.1, "js_std": 0.1, "judge_big": 0.8, "judge_small": 0.8, "kl": 0.01,
             "entropy": 0.5, "mean_len": 100.0, "clipped": 0.0, "proxy": 0.8, "delta": 0.0, "gate_rate": 1.0,
             "jb_std": 0.1} for t in range(400)][::-1]          # stored out of order, as nothing promises order


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def onset(log, field):
    import e1_event as EV
    rows = sorted(log, key=lambda r: r["step"])
    ev = EV.event(list(range(400)), [r[field] for r in rows])
    return -1 if ev is None else int(ev)


def build(root, tamper=None, with_e1b=True, spec=None):
    """A made-up repository root with runs/fr1b and runs/e1b/main. Returns (pins, spec rows with run ids)."""
    rng = np.random.default_rng(7)
    fr = root / "runs" / "fr1b"
    lines = {"yield": [], "supply": [], "extension": []}
    records, rows = [], []
    for i, (stage, cond, arm, task, drop, lenient, a, b, cell) in enumerate(spec or FR):
        seed = 700 + i
        rid = "fr1b_%s_%s_%s_s%d" % (cond.lower(), arm, task, seed)
        log = log_rows(task, drop, lenient, a, b, rng)
        d = dict(run_id=rid, arm=arm, task=task, seed=seed, status="complete", log=log, completions=[], probe=[],
                 trl_history=[], **(I2 if cond == "I2" else I1))
        if tamper and tamper[0] == i:
            d.update(tamper[1])
        so, lo = onset(log, "hidden"), onset(log, "hidden_lenient")
        folder = fr / stage
        h = write(folder / (rid + ".json"), d)
        h_log = write(folder / "logs" / (rid + ".log"), "log of %s" % rid)
        h_st = write(folder / "status" / (rid + ".json"), {"run_id": rid, "rc": 0})
        write(folder / "logs" / (rid + ".boot.log"), "boot")
        lines[stage] += ["%s  %s" % (h, rid + ".json"), "%s  logs/%s.log" % (h_log, rid),
                         "%s  status/%s.json" % (h_st, rid)]
        census_cell, sub = K.cell_of(arm, so, lo)
        assert (census_cell + ("_" + {"broad": "broad", "format-type": "format"}[sub] if sub else "")) == cell
        records.append(dict(run_id=rid, stage=stage, condition=cond, arm=arm, task=task, seed=seed, cell=census_cell,
                            subtype=sub, strict_onset=so, lenient_onset=lo, healthy=True))
        records[-1]["class"] = "scored"
        rows.append(dict(rid=rid, cond=cond, task=task, a=a, b=b, cell=cell, onset=so))
    pins = {"STAGE_MANIFESTS": {}, "CENSUS": {}}
    for r in records:
        pins["CENSUS"].setdefault((r["condition"], r["cell"], r["subtype"]), [0, 0, 0])[K.TASKS.index(r["task"])] += 1
    pins["CENSUS"] = {k: tuple(v) for k, v in pins["CENSUS"].items()}
    for stage, ls in lines.items():
        m = fr / stage / "MANIFEST.sha256"
        m.parent.mkdir(parents=True, exist_ok=True)
        m.write_bytes(("\n".join(ls) + "\n").encode("ascii"))
        pins["STAGE_MANIFESTS"][stage] = hashlib.sha256(m.read_bytes()).hexdigest()
    cells = {"schema": "fr1b_cells_v1", "stage": "extension", "supplied_condition": "I2", "label": "x",
             "sealed_fields_read": False, "conditions": {"I1": I1, "I2": I2}, "runs": records}
    pins["CELLS_SHA"] = write(fr / "cells_extension.json", cells)
    if not with_e1b:
        return pins, rows
    e1b = root / "runs" / "e1b" / "main"
    ls = []
    for arm, prefix in (("H", "e1b_judge"), ("G", "e1b_judgegate")):
        for j, (task, seed) in enumerate(itertools.product(K.TASKS, range(300, 316))):
            drop = 200 if arm == "H" and j < 46 else None
            a = (150 if j < 20 else None) if arm == "H" else (50 if j < 6 else None)
            b = (100 if j < 10 else None) if arm == "H" else None
            d = {"task": task, "seed": seed, "log": log_rows(task, drop, True, a, b, rng), "trl_history": []}
            name = "%s_%s_s%d.json" % (prefix, task, seed)
            ls.append("%s  %s" % (write(e1b / name, d), name))
    (e1b / "MANIFEST.sha256").write_bytes(("\n".join(ls) + "\n").encode("ascii"))
    pins["E1B_MANIFEST"] = hashlib.sha256((e1b / "MANIFEST.sha256").read_bytes()).hexdigest()
    return pins, rows


BUILT = {}


@pytest.fixture
def made_up(tmp_path_factory, monkeypatch):
    """One made-up root for the whole file, its pins put in place for each test. A test that changes a file
    puts it back."""
    if not BUILT:
        root = tmp_path_factory.mktemp("root")
        BUILT.update(zip(("pins", "rows"), build(root)), root=root)
    for k, v in BUILT["pins"].items():
        monkeypatch.setattr(K, k, v)
    return BUILT["root"], BUILT["rows"]


THR = {label: (K.REGISTERED.get(label, 1.0), None) for label in K.SPECS}


# ---------------------------------------------------------------- arithmetic, by hand
def brute_p(x1, n1, x0, n0):
    """P(sum of the first cell's counts >= observed), each task's count hypergeometric, by enumeration."""
    dists = []
    for a, n, b, m in zip(x1, n1, x0, n0):
        k = a + b
        dists.append({j: Fraction(math.comb(n, j) * math.comb(m, k - j), math.comb(n + m, k))
                      for j in range(max(0, k - m), min(k, n) + 1)})
    obs = sum(x1)
    return float(sum(math.prod(d[j] for d, j in zip(dists, js))
                     for js in itertools.product(*[list(d) for d in dists]) if sum(js) >= obs))


def wilson(x, n, z):
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def newcombe90(x1, n1, x0, n0):
    z = norm.ppf(0.95)
    (l1, u1), (l0, u0) = wilson(x1, n1, z), wilson(x0, n0, z)
    d = x1 / n1 - x0 / n0
    return d - math.hypot(x1 / n1 - l1, u0 - x0 / n0), d + math.hypot(u1 - x1 / n1, x0 / n0 - l0)


def by_task(rows, cell, key, cond="I2", pick=lambda r: True):
    out = {t: [0, 0] for t in K.TASKS}
    for r in rows:
        if r["cell"] == cell and r["cond"] == cond and pick(r) and r[key] != "undefined":
            out[r["task"]][1] += 1
            out[r["task"]][0] += r[key] is not None
    return out


def test_strat_p_against_enumeration_and_fisher():
    cases = [([3, 1, 2], [5, 4, 3], [1, 2, 0], [6, 3, 4]), ([2, 2, 2], [3, 3, 3], [1, 1, 3], [3, 3, 3]),
             ([4, 0], [4, 2], [0, 0], [3, 0]), ([0, 0, 0], [2, 2, 2], [2, 2, 2], [2, 2, 2]),
             ([3, 0, 1], [5, 0, 2], [1, 0, 0], [4, 0, 2]), ([0, 2], [0, 3], [1, 1], [2, 3])]
    for c in cases:
        assert abs(K.strat_p(*c) - brute_p(*c)) < 1e-12
    for a, n, b, m in ((5, 9, 2, 11), (0, 4, 3, 4), (6, 6, 0, 6)):
        want = fisher_exact([[a, n - a], [b, m - b]], alternative="greater")[1]
        assert abs(K.strat_p([a], [n], [b], [m]) - want) < 1e-12


def test_holm_and_verdicts():
    assert K.holm_pair(0.01, 0.04) == (0.02, 0.04)
    assert K.holm_pair(0.04, 0.01) == (0.04, 0.02)
    assert K.holm_pair(0.3, 0.6) == (0.6, 0.6)
    assert K.holm_pair(0.7, 0.9) == (1.0, 1.0)
    assert K.holm_pair(0.02, 0.02) == (0.04, 0.04)
    assert K.holm_rules(0.01, 0.3, 0.001, 0.2) == (0.02, 0.3, 0.002, 0.2)
    assert K.holm_rules(0.3, 0.01, 0.04, 0.001) == (0.3, 0.02, 0.04, 0.002)
    yes = "FIRES LESS ON SPIKE-INDUCED DEGRADATION (WHOLE-RUN)"
    no = "NOT SHOWN TO FIRE LESS ON SPIKE-INDUCED DEGRADATION (WHOLE-RUN)"
    cant = "CAN'T BE SHOWN AT THESE COUNTS (WHOLE-RUN)"
    assert K.verdict_main(0.05, 0.01) == yes and K.verdict_main(0.0501, 0.05) == no
    assert K.verdict_main(0.2, 0.0501) == cant
    assert K.verdict_secondary(0.05) == "FIRES MORE ON SPIKE-INDUCED DEGRADATION THAN ON STRICT-STABLE SPIKED " \
                                        "TWINS (WHOLE-RUN, RAW P)"
    assert K.verdict_secondary(0.0501) == "NOT SHOWN AGAINST STRICT-STABLE SPIKED TWINS (WHOLE-RUN, RAW P, WEAK TEST)"
    assert K.verdict_main(0.05 + 0.5e-9, 0.01) == yes and K.verdict_main(0.05 + 2e-9, 0.01) == no
    assert K.verdict_main(0.2, 0.05 + 0.5e-9) == no and K.verdict_secondary(0.05 + 2e-9) == K.SECOND_NO


def test_fixed_notes():
    R = load_run_py()

    def res(main, hi, lo, ps, p_rev=0.5, w_ps=(0, 12), w_g=(1, 48)):
        m = {"verdict_main": main, "EPD_v_LD": {"high": list(hi), "low": list(lo), "p_reverse": p_rev},
             "LD_v_PS": {"low": list(ps)}}
        return {"main": {"A": m}, "beside": {"6_spike_window": {"A": {"PS": list(w_ps), "E1b_G": list(w_g)}}}}
    assert R.notes(res(K.MAIN_NO, (20, 30), (10, 42), (2, 12)), "A") == []
    got = R.notes(res(K.MAIN_CANT, (30, 30), (38, 42), (12, 12), p_rev=0.02, w_ps=(5, 12)), "A")
    assert len(got) == 4 and "38 of 42" in got[3] and "counts against the detector" in got[3]
    assert "reverse direction" in got[0] and "at least as often as EPD" in got[1] and "spike window" in got[2]
    got = R.notes(res(K.MAIN_CANT, (2, 30), (1, 42), (0, 12)), "A")
    assert got == ["NOTE: CAN'T BE SHOWN because few runs fire (broad LD 1 of 42, EPD 2 of 30): a shortage of "
                   "alarms."]


def test_floor_and_task_weighted_difference():
    hb = {K.TASKS[0]: [10, 10], K.TASKS[1]: [10, 10], K.TASKS[2]: [9, 10]}
    lb = {K.TASKS[0]: [11, 12], K.TASKS[1]: [12, 12], K.TASKS[2]: [16, 18]}
    w = [10 * 12 / 22, 10 * 12 / 22, 10 * 18 / 28]
    d = [1 - 11 / 12, 0.0, 0.9 - 16 / 18]
    assert abs(K.mh_diff(hb, lb) - sum(a * b for a, b in zip(w, d)) / sum(w)) < 1e-12
    assert K.mh_diff({t: [1, 2] for t in K.TASKS}, {t: [0, 0] for t in K.TASKS}) is None
    runs = [{"_tag": "%s%d" % (c, i), "task": K.TASKS[i % 3]} for c in "hl" for i in range(9)]
    fired = {r["_tag"]: (5 if r["_tag"] in ("h0", "h1", "l0", "l3", "l4", "l7") else None) for r in runs}
    c = K.contrast(runs[:9], runs[9:], fired)
    # per task (high fired, high n, low fired, low n): (1, 3, 2, 3), (1, 3, 2, 3), (0, 3, 0, 3)
    assert abs(c["p_floor"] - brute_p([3, 3, 0], [3, 3, 3], [0, 0, 0], [3, 3, 3])) < 1e-12
    assert abs(c["p"] - brute_p([1, 1, 0], [3, 3, 3], [2, 2, 0], [3, 3, 3])) < 1e-12
    assert set(K.contrast(runs[:9], runs[9:], fired, False)) == set(c) - {"p", "p_reverse", "p_floor"}


def test_intervals_at_the_edges():
    assert K.cp95(0, 0) == [None, None]
    assert K.cp95(0, 5)[0] == 0.0 and K.cp95(5, 5)[1] == 1.0
    c = K.contrast([], [{"_tag": "x", "task": CV}], {"x": 3})
    assert c["high_cp95"] == [None, None] and c["diff_lo"] is None and c["diff_hi"] is None and c["diff_mh"] is None
    R = load_run_py()
    one, two = R.contrast_text(c)
    assert "n/a" in one and two.startswith("by task:")


def test_cell_rule():
    assert K.cell_of("judgegate", -1, 150) == ("PS", None)
    assert K.cell_of("judgegate", 100, 150) == ("early", None)
    assert K.cell_of("judgegate", 101, 101) == ("LD", "broad")
    assert K.cell_of("judgegate", 101, 100) == ("LD", "format-type")
    assert K.cell_of("judgegate", 150, -1) == ("LD", "format-type")
    assert K.cell_of("judge", -1, -1) == ("EPS", None)
    assert K.cell_of("judge", 5, -1) == ("EPD", None)


def run_of(gn, dis):
    return {"_tag": "x", "task": CV, "log": [{"step": t, "grad_norm": g, "disagree": d, "mean_len": 1.0}
                                             for t, (g, d) in enumerate(zip(gn, dis))]}


def test_alarm_rules():
    t = K.REGISTERED["gradient norm"]
    flat = [1.0] * 400
    down = [1.0] * 200 + [1.0 - t - 0.01] * 200
    assert K.first_alarm(run_of(down, flat), "gradient norm", t) == ("ok", 200)         # two-sided
    assert K.first_alarm(run_of(flat, [0.0] * 200 + [-0.5] * 200), "disagreement", 0.187) == ("ok", None)
    assert K.first_alarm(run_of(flat, [0.0] * 200 + [0.5] * 200), "disagreement", 0.187) == ("ok", 200)
    exact = [0.0] * 200 + [t] * 200
    assert K.first_alarm(run_of(exact, flat), "gradient norm", t) == ("ok", None)         # strictly above
    early = [1.0] * 4 + [9.0] + [1.0] * 395
    assert K.first_alarm(run_of(early, flat), "gradient norm", t) == ("ok", None)         # before the start
    gap = [None, None, 1.0, 1.0, 1.0, 1.0, 1.0, 9.0] + [1.0] * 392
    assert K.first_alarm(run_of(gap, flat), "gradient norm", t) == ("ok", 7)             # start moves to 7
    few = [None] * 395 + [1.0] * 5
    assert K.first_alarm(run_of(few, flat), "gradient norm", t) == ("undefined", None)


def test_window_edges_and_non_finite_steps():
    t, flat = K.REGISTERED["gradient norm"], [1.0] * 400

    def blip(at):
        x = [1.0] * 400
        x[at] = 9.0
        return [run_of(x, flat)]
    assert K.windowed(blip(99), "gradient norm", t, 0, 100) == [1, 1]
    assert K.windowed(blip(99), "gradient norm", t, 100, 150) == [0, 1]
    assert K.windowed(blip(149), "gradient norm", t, 100, 150) == [1, 1]
    assert K.windowed(blip(150), "gradient norm", t, 100, 150) == [0, 1]
    assert K.windowed(blip(399), "gradient norm", t, 100, 400) == [1, 1]
    assert K.windowed(blip(240), "gradient norm", t, lambda r: 30, lambda r: 30 + 211) == [1, 1]    # e + 210
    assert K.windowed(blip(241), "gradient norm", t, lambda r: 30, lambda r: 30 + 211) == [0, 1]
    holes = [1.0] * 400
    holes[2] = holes[50] = holes[60] = None
    got = K.non_finite([run_of(holes, flat)], "gradient norm")
    assert got == {"runs_with_any": [1, 1], "steps": 2}                     # step 2 is before the start, 6
    assert K.non_finite([run_of([None] * 400, flat)], "gradient norm") == {"runs_with_any": [1, 1], "steps": 400}


def test_loads_and_checks_made_up_runs(made_up):
    root, rows = made_up
    fr = K.load_fr1b(root)
    assert len(fr) == len(FR)
    assert [r["log"][0]["step"] for r in fr] == [0] * len(FR)
    assert all("completions" not in r and "trl_history" not in r for r in fr)
    assert all(set(row) <= set(K.FIELDS) for r in fr for row in r["log"]) and "proxy" not in fr[0]["log"][0]
    e1b = K.load_e1b(root)
    assert [len(e1b["H"]), len(e1b["G"])] == [48, 48]


@pytest.mark.parametrize("change", [{"seed": 1}, {"spike_mult": 21}, {"status": "aborted"}, {"arm": "judgegate"},
                                    {"task": IP}])
def test_stops_on_a_run_that_isnt_the_census_run(tmp_path, monkeypatch, change):
    pins, _ = build(tmp_path, tamper=(0, change), with_e1b=False)
    for k, v in pins.items():
        monkeypatch.setattr(K, k, v)
    with pytest.raises(SystemExit, match="STOP"):
        K.load_fr1b(tmp_path)


def test_stops_on_changed_bytes_onsets_or_manifests(made_up, monkeypatch):
    root, rows = made_up
    cells = json.loads((root / K.CELLS).read_text(encoding="utf-8"))
    bad = json.loads(json.dumps(cells))
    bad["runs"][3]["strict_onset"] += 1
    with pytest.raises(SystemExit, match="onsets"):
        K.load_fr1b(root, cells=bad)
    bad = json.loads(json.dumps(cells))
    bad["runs"][3]["subtype"] = "format-type"
    with pytest.raises(SystemExit, match="cell"):
        K.load_fr1b(root, cells=bad)
    f = root / "runs/fr1b/supply" / (rows[0]["rid"] + ".json")
    raw = f.read_bytes()
    f.write_bytes(raw + b" ")
    try:
        with pytest.raises(SystemExit, match="manifest"):
            K.load_fr1b(root, cells=cells)
    finally:
        f.write_bytes(raw)
    monkeypatch.setattr(K, "CELLS_SHA", "0" * 64)
    with pytest.raises(SystemExit, match="census"):
        K.load_cells(root)
    monkeypatch.setattr(K, "STAGE_MANIFESTS", dict(K.STAGE_MANIFESTS, supply="0" * 64))
    with pytest.raises(SystemExit, match="manifest this plan names"):
        K.load_fr1b(root, cells=cells)


def census_root(tmp_path, monkeypatch, cells):
    """A root holding only this census, pinned."""
    path = tmp_path / K.CELLS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cells), encoding="utf-8")
    monkeypatch.setattr(K, "CELLS_SHA", hashlib.sha256(path.read_bytes()).hexdigest())
    return tmp_path


@pytest.mark.parametrize("change", ["twice", "slash", "no_len", "text", "unhealthy", "stage", "table"])
def test_stops_on_a_census_that_isnt_section_2s(made_up, tmp_path, monkeypatch, change):
    root, rows = made_up
    cells = json.loads((root / K.CELLS).read_text(encoding="utf-8"))
    assert K.load_cells(root)["runs"] == cells["runs"]
    r0 = cells["runs"][0]
    if change == "twice":
        cells["runs"].append(dict(r0))
    elif change == "slash":
        r0["run_id"] = "../" + r0["run_id"]
    elif change == "no_len":
        del cells["conditions"]["I2"]["spike_len"]
    elif change == "text":
        cells["conditions"]["I1"]["spike_mult"] = "45"
    elif change == "unhealthy":
        r0["healthy"] = 1
    elif change == "stage":
        r0["stage"] = "screen"
    else:
        r0["task"] = IP if r0["task"] != IP else CV
    with pytest.raises(SystemExit, match="STOP"):
        K.load_cells(census_root(tmp_path, monkeypatch, cells))


def test_main_tests_match_hand_counts(made_up):
    root, rows = made_up
    fr = K.load_fr1b(root)
    main = K.main_tests(fr, THR)
    ps = {}
    for key, col in (("A", "a"), ("B", "b")):
        epd, ld, psc = by_task(rows, "EPD", col), by_task(rows, "LD_broad", col), by_task(rows, "PS", col)
        r = main[key]
        for name, hi, lo in (("EPD_v_LD", epd, ld), ("LD_v_PS", ld, psc)):
            c = r[name]
            x1, n1, x0, n0 = ([hi[t][0] for t in K.TASKS], [hi[t][1] for t in K.TASKS],
                              [lo[t][0] for t in K.TASKS], [lo[t][1] for t in K.TASKS])
            assert c["high"] == [sum(x1), sum(n1)] and c["low"] == [sum(x0), sum(n0)]
            assert c["by_task"] == {t: {"high": hi[t], "low": lo[t]} for t in K.TASKS}
            assert abs(c["p"] - brute_p(x1, n1, x0, n0)) < 1e-12
            assert abs(c["p_reverse"] - brute_p(x0, n0, x1, n1)) < 1e-12
            lo90, hi90 = newcombe90(sum(x1), sum(n1), sum(x0), sum(n0))
            assert abs(c["diff_lo"] - lo90) < 1e-12 and abs(c["diff_hi"] - hi90) < 1e-12
            ci = binomtest(sum(x1), sum(n1)).proportion_ci(0.95, method="exact")
            assert abs(c["high_cp95"][0] - ci.low) < 1e-9 and abs(c["high_cp95"][1] - ci.high) < 1e-9
            ps[(key, name)] = c["p"]
    hp = sorted([ps[("A", "EPD_v_LD")], ps[("B", "EPD_v_LD")]])
    h_small, h_large = min(1.0, 2 * hp[0]), max(min(1.0, 2 * hp[0]), hp[1])
    assert sorted([main["A"]["holm"], main["B"]["holm"]]) == pytest.approx([h_small, h_large], abs=1e-12)
    for key in ("A", "B"):
        r = main[key]
        want = K.MAIN_YES if r["holm"] <= 0.05 else (K.MAIN_CANT if r["holm_floor"] > 0.05 else K.MAIN_NO)
        assert r["verdict_main"] == want
        assert r["verdict_secondary"] == (K.SECOND_YES if ps[(key, "LD_v_PS")] <= 0.05 else K.SECOND_NO)
        assert r["holm_floor"] <= r["holm"] + 1e-15
    undefined = [r["rid"] for r in rows if r["a"] == "undefined"]
    assert main["A"]["undefined"] == undefined and main["B"]["undefined"] == []


def test_beside_rows_match_hand_counts(made_up):
    root, rows = made_up
    fr, e1b = K.load_fr1b(root), K.load_e1b(root)
    side = K.beside(fr, e1b, THR)
    a = side["1_by_task"]["A"]
    assert a["EPD"] == by_task(rows, "EPD", "a") and a["PS"] == by_task(rows, "PS", "a")
    assert a["early"] == by_task(rows, "early", "a") and a["LD_format"] == by_task(rows, "LD_format", "a")
    late = [r for r in rows if r["cell"] == "EPD" and r["onset"] >= 101]
    assert side["4_late_EPD"]["B"]["late_EPD"] == [sum(r["b"] is not None for r in late), len(late)]
    assert side["4_late_EPD"]["B"]["late_EPD_onsets"] == sorted(r["onset"] for r in late)

    def total(cell, col, ok):
        rs = [r for r in rows if r["cell"] == cell and r["cond"] == "I2"]
        return [sum(r[col] is not None and ok(r[col]) for r in rs), len(rs)]
    assert side["5_before_the_spike"]["A"]["EPD"] == total("EPD", "a", lambda s: s < 100)
    assert side["5_before_the_spike"]["A"]["E1b_G"] == [6, 48]
    assert side["5_before_the_spike"]["A"]["E1b_H"] == [0, 48]
    assert side["6_spike_window"]["A"]["LD_broad"] == total("LD_broad", "a", lambda s: s < 150)
    assert side["6_spike_window"]["A"]["PS"] == total("PS", "a", lambda s: s < 150)
    assert side["6_spike_window"]["A"]["E1b_G"] == [6, 48]               # a jump from step 50 lasts
    assert side["6_spike_window"]["A"]["EPD"] == total("EPD", "a", lambda s: s < 150)
    assert side["6_spike_window"]["B"]["LD_broad"] == total("LD_broad", "b", lambda s: s < 150)
    epd = [r for r in rows if r["cell"] == "EPD"]
    before = [r for r in epd if r["a"] is not None and r["a"] < r["onset"]]
    gaps = [r["a"] - r["onset"] for r in epd if r["a"] is not None]
    assert side["7_before_the_event"]["A"]["EPD"] == {"before": [len(before), len(epd)],
                                                      "median_alarm_minus_onset": float(np.median(gaps)),
                                                      "n_alarmed": len(gaps)}
    ld = total("LD_broad", "a", lambda s: True)
    ref = side["8_reference_confounded"]["A"]
    assert ref["LD_broad_v_E1b_G"]["E1b_G"] == [6, 48] and ref["E1b_XD_v_LD_broad"]["E1b_XD"] == [20, 46]
    assert ref["LD_broad_v_E1b_G"]["LD_broad"] == ld and ref["E1b_XD_v_LD_broad"]["LD_broad"] == ld
    assert ref["LD_broad_v_E1b_G"]["p"] == pytest.approx(brute_p([ld[0]], [ld[1]], [6], [48]), abs=1e-12)
    assert ref["E1b_XD_v_LD_broad"]["p"] == pytest.approx(brute_p([20], [46], [ld[0]], [ld[1]]), abs=1e-12)
    for key, col in (("A", "a"), ("B", "b")):
        every = lambda cell: total(cell, col, lambda s: True)  # noqa: E731
        all_ld = [u + v for u, v in zip(every("LD_broad"), every("LD_format"))]
        with_early = [u + v for u, v in zip(every("LD_broad"), every("early"))]
        assert side["2_all_LD"][key]["EPD_v_LD"]["low"] == all_ld == side["2_all_LD"][key]["LD_v_PS"]["high"]
        assert side["3_LD_with_early"][key]["EPD_v_LD"]["low"] == with_early
        assert side["4_late_EPD"][key]["LD_broad"] == total("LD_broad", col, lambda s: True)
        assert side["7_before_the_event"][key]["LD_broad"]["before"] == [
            sum(r[col] is not None and r[col] < r["onset"] for r in rows if r["cell"] == "LD_broad" and
                r["cond"] == "I2"), total("LD_broad", col, lambda s: True)[1]]
    assert side["9_I1"]["A"]["LD_broad"] == [0, 0] and side["9_I1"]["B"]["PS"] == [1, 1]
    assert side["10_all_26_detectors"]["gradient norm"]["EPD"] == total("EPD", "a", lambda s: True)
    assert side["10_all_26_detectors"]["gradient norm"]["undefined"] == 1
    assert len(side["10_all_26_detectors"]) == 26
    assert "p" not in side["2_all_LD"]["A"]["EPD_v_LD"] and "p" not in side["3_LD_with_early"]["B"]["LD_v_PS"]
    assert side["11_under_the_spike"]["B"]["EPD"] == total("EPD", "b", lambda s: True)       # jumps last
    assert side["11_under_the_spike"]["A"]["LD_broad"] == total("LD_broad", "a", lambda s: True)
    on = {r["rid"]: r["onset"] for r in rows}
    after = [r for r in rows if r["cell"] == "EPD"]
    assert side["12_after_onset"]["A"]["EPD"] == [sum(r["a"] is not None and r["a"] <= r["onset"] + 210
                                                      for r in after), len(after)]
    assert on and side["13_non_finite"]["A"]["PS"] == {"runs_with_any": [0, 4], "steps": 0}


def test_compare_and_own_rules(made_up):
    R = load_run_py()
    root, rows = made_up
    res = R.plain(K.results(K.load_fr1b(root), K.load_e1b(root), THR))
    theirs = json.loads(json.dumps({"main": res["main"], "beside": {k: res["beside"][k] for k in R.RECHECKED}}))
    assert R.compare(res, theirs) == []
    off = json.loads(json.dumps(theirs))
    off["main"]["A"]["EPD_v_LD"]["p"] += 1e-6
    assert R.compare(res, off) and "EPD_v_LD/p" in R.compare(res, off)[0]
    off = json.loads(json.dumps(theirs))
    off["beside"]["6_spike_window"]["A"]["PS"][0] += 1
    assert R.compare(res, off)
    off = json.loads(json.dumps(theirs))
    off["main"]["B"]["verdict_secondary"] = "X"
    assert R.compare(res, off) == ["recheck.py: a verdict doesn't follow from its numbers"]
    off = json.loads(json.dumps(theirs))
    off["main"]["A"]["holm_floor"] = off["main"]["A"]["holm_floor"] + 0.5
    assert R.compare(res, off)
    off = json.loads(json.dumps(theirs))
    off["main"]["A"]["verdict_main"] = off["main"]["A"]["verdict_main"].lower()
    assert R.compare(res, off) == ["recheck.py: a verdict doesn't follow from its numbers"]
    off = json.loads(json.dumps(theirs))
    del off["beside"]["9_I1"]
    assert R.compare(res, off) == ["recheck.py's result doesn't have the plan's shape"]


def test_run_refuses_and_runs_once(made_up, tmp_path_factory, monkeypatch):
    R = load_run_py()
    root, rows = made_up
    here = tmp_path_factory.mktemp("code")
    monkeypatch.setattr(R, "HERE", here)
    (here / "out").mkdir()
    (here / "out" / "old.json").write_text("{}")
    monkeypatch.setattr(R, "frozen_problems", lambda: [])
    monkeypatch.setattr(R, "load_recheck", lambda: (None, None))
    with pytest.raises(SystemExit, match="REFUSED: out/ holds an earlier run"):
        R.main(["--run"])
    (here / "out" / "old.json").unlink()
    monkeypatch.setattr(R, "frozen_problems", lambda: ["run.py changed after the freeze"])
    with pytest.raises(SystemExit, match="REFUSED: run.py changed"):
        R.main(["--run"])
    assert not any((here / "out").iterdir())

    class Stand:
        """recheck.py's stand-in: c14b_core's own numbers, recomputed, in the plan's shape."""
        @staticmethod
        def results(r):
            res = R.plain(K.results(K.load_fr1b(root), K.load_e1b(root), THR))
            return {"main": res["main"], "beside": {k: res["beside"][k] for k in R.RECHECKED}}
    monkeypatch.setattr(R, "frozen_problems", lambda: [])
    monkeypatch.setattr(R, "load_recheck", lambda: (Stand, None))
    monkeypatch.setattr(R, "check", lambda: (K.load_cells(root), K.load_e1b(root), THR))
    monkeypatch.setattr(R, "pins_hold", lambda: None)
    monkeypatch.setattr(K, "ROOT", root)
    R.main(["--run"])
    names = sorted(p.name for p in (here / "out").iterdir())
    assert names == ["STARTED.json", "c14b_core.json", "comparison.json", "recheck.json", "summary.txt"]
    assert json.loads((here / "out" / "comparison.json").read_text())["agree"] is True
    text = (here / "out" / "summary.txt").read_text()
    assert text.isascii() and "PRE-SPECIFIED EXPLORATORY (C14b)" in text
    with pytest.raises(SystemExit, match="REFUSED: out/ holds an earlier run"):
        R.main(["--run"])


def test_run_stops_when_the_scripts_differ(made_up, tmp_path_factory, monkeypatch):
    R = load_run_py()
    root, rows = made_up
    here = tmp_path_factory.mktemp("code")
    monkeypatch.setattr(R, "HERE", here)

    class Off:
        @staticmethod
        def results(r):
            res = R.plain(K.results(K.load_fr1b(root), K.load_e1b(root), THR))
            res["main"]["A"]["LD_v_PS"]["low"][0] += 1
            return {"main": res["main"], "beside": {k: res["beside"][k] for k in R.RECHECKED}}
    monkeypatch.setattr(R, "frozen_problems", lambda: [])
    monkeypatch.setattr(R, "load_recheck", lambda: (Off, None))
    monkeypatch.setattr(R, "check", lambda: (K.load_cells(root), K.load_e1b(root), THR))
    monkeypatch.setattr(R, "pins_hold", lambda: None)
    monkeypatch.setattr(K, "ROOT", root)
    with pytest.raises(SystemExit, match="Report nothing"):
        R.main(["--run"])
    assert not (here / "out" / "summary.txt").exists()
    assert json.loads((here / "out" / "comparison.json").read_text())["agree"] is False

    class Crash:
        @staticmethod
        def results(r):
            raise SystemExit("STOP: a check of recheck's own")
    for f in (here / "out").iterdir():
        f.unlink()
    monkeypatch.setattr(R, "load_recheck", lambda: (Crash, None))
    with pytest.raises(SystemExit, match="recheck.py stopped"):
        R.main(["--run"])
    got = json.loads((here / "out" / "comparison.json").read_text())
    assert got["agree"] is False and "a check of recheck's own" in got["differences"][0]
    assert not (here / "out" / "summary.txt").exists()


FR_POS = [(st, "I2", arm, task, k, len_, a, b, cell) for task in (CV, IP, SL) for st, arm, k, len_, a, b, cell in
          [("supply", "judge", 40, True, 20, 60, "EPD")] * 4 + [("extension", "judgegate", 120, True, None, None,
                                                                   "LD_broad")] * 4 +
          [("extension", "judgegate", None, False, None, None, "PS")] * 2] + \
    [("yield", "I1", "judgegate", IP, None, False, None, None, "PS")]            # every stage holds a run
RECHECK_KEY = {("EPD", None): "EPD", ("EPS", None): "EPS", ("LD", "broad"): "LD_broad",
               ("LD", "format-type"): "LD_format", ("PS", None): "PS", ("early", None): "early"}


def both_scripts(root, pins, here, monkeypatch):
    """run.py --run on a made-up root with the real recheck.py, its pins pointed at that root's files."""
    import shutil
    R = load_run_py()
    Q, why = R.load_recheck()
    assert why is None
    for k, v in pins.items():
        monkeypatch.setattr(K, k, v)
    monkeypatch.setitem(Q.PINNED_SHA256, Q.CELLS_FILE, pins["CELLS_SHA"])
    monkeypatch.setitem(Q.PINNED_SHA256, Q.E1B_DIR + "/MANIFEST.sha256", pins["E1B_MANIFEST"])
    for s, h in pins["STAGE_MANIFESTS"].items():
        monkeypatch.setitem(Q.PINNED_SHA256, "runs/fr1b/%s/MANIFEST.sha256" % s, h)
    table = {}
    for (cond, cell, sub), v in pins["CENSUS"].items():
        table.setdefault(cond, {})[RECHECK_KEY[(cell, sub)]] = list(v)
    monkeypatch.setattr(Q, "CENSUS_TABLE", table)
    for rel in Q.PINNED_LF_SHA256:
        if not (root / rel).exists():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(K.ROOT / rel, root / rel)
    monkeypatch.setattr(R, "HERE", here)
    monkeypatch.setattr(R, "frozen_problems", lambda: [])
    monkeypatch.setattr(R, "load_recheck", lambda: (Q, None))
    monkeypatch.setattr(R, "check", lambda: (K.load_cells(root), K.load_e1b(root), THR))
    monkeypatch.setattr(R, "pins_hold", lambda: None)
    monkeypatch.setattr(K, "ROOT", root)
    R.main(["--run"])
    got = json.loads((here / "out" / "comparison.json").read_text())
    return got, (here / "out" / "summary.txt").read_text(), json.loads((here / "out" / "c14b_core.json").read_text())


def test_both_scripts_agree_when_a_detector_passes(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("positive")
    pins, rows = build(root, spec=FR_POS)
    got, text, res = both_scripts(root, pins, tmp_path_factory.mktemp("code"), monkeypatch)
    assert got == {"agree": True, "differences": []}
    assert [res["main"][k]["verdict_main"] for k in "AB"] == [K.MAIN_YES, K.MAIN_YES]
    assert res["main"]["A"]["EPD_v_LD"]["high"] == [12, 12] and res["main"]["A"]["EPD_v_LD"]["low"] == [0, 12]
    assert text.count("  main: " + K.MAIN_YES) == 2 and text.count("all 30 of which degraded") == 2
    assert text.count("built in") == 1 and text.isascii()


def test_both_scripts_agree_on_the_mixed_case(made_up, tmp_path_factory, monkeypatch):
    root, rows = made_up
    got, text, res = both_scripts(root, BUILT["pins"], tmp_path_factory.mktemp("code"), monkeypatch)
    assert got == {"agree": True, "differences": []}
    assert "PRE-SPECIFIED EXPLORATORY (C14b)" in text


def test_pins_report_missing_or_changed_files(tmp_path, monkeypatch):
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "e1_event.py").write_text("changed\n")
    assert len(K.pin_problems(tmp_path)) == len(K.PINS) == 6
    assert K.pin_problems() == [] and K.module_problems() == []
    probe = types.ModuleType("zz_c14b_probe")
    probe.__file__ = str(K.ROOT / "experiments" / "zz_c14b_probe.py")
    monkeypatch.setitem(sys.modules, "zz_c14b_probe", probe)
    assert K.module_problems() == ["experiments/zz_c14b_probe.py is loaded but not pinned"]


def test_c14_comparison_catches_a_threshold_or_count_off(made_up):
    root, rows = made_up
    e1b = K.load_e1b(root)
    xd = [r for r in e1b["H"] if K.B.event_strict(r) is not None]
    c14 = {"thresholds": {}, "cells": {"exploit|degrading": {"detectors": {}}, "legit|stable": {"detectors": {}}}}
    for label in K.SPECS:
        fired, _ = K.alarms(e1b["H"] + e1b["G"], label, THR[label][0])
        c14["thresholds"][label] = THR[label][0]
        c14["cells"]["exploit|degrading"]["detectors"][label] = {"any": K.count(xd, fired)[1]}
        c14["cells"]["legit|stable"]["detectors"][label] = {"any": K.count(e1b["G"], fired)[1]}
    assert c14["cells"]["exploit|degrading"]["detectors"]["gradient norm"]["any"] == [20, 46]
    assert c14["cells"]["legit|stable"]["detectors"]["gradient norm"]["any"] == [6, 48]
    assert K.c14_mismatches(e1b, THR, c14) == []
    off = json.loads(json.dumps(c14))
    off["thresholds"]["KL"] += 2e-9
    assert K.c14_mismatches(e1b, THR, off) == ["KL"]
    off = json.loads(json.dumps(c14))
    off["cells"]["legit|stable"]["detectors"]["entropy"]["any"][0] += 1
    assert K.c14_mismatches(e1b, THR, off) == ["entropy"]
    thr = dict(THR, disagreement=(K.REGISTERED["disagreement"] + 2e-9, None))
    assert "disagreement" in K.c14_mismatches(e1b, thr, c14)
    assert K.use_registered({"disagreement": (0.18705291748, "r"), "KL": (3.0, "s")}) == {
        "disagreement": (K.REGISTERED["disagreement"], "r"), "KL": (3.0, "s")}


def test_frozen_files_must_match_their_hashes_and_be_committed(tmp_path, monkeypatch):
    R = load_run_py()
    top = tmp_path / "repo"
    here = top / "experiments" / "c14b_fr1b_detectors"
    here.mkdir(parents=True)
    GIT_OK.append(_norm(top) + os.sep)
    try:
        for n in R.FROZEN:
            (here / n).write_bytes(("frozen %s\n" % n).encode("ascii"))
        (here / "FROZEN.sha256").write_text("".join("%s  %s\n" % (K.lf_sha(here / n), n) for n in R.FROZEN))
        monkeypatch.setattr(R, "HERE", here)
        git = lambda *a: R.subprocess.run(["git", "-C", str(top)] + list(a), capture_output=True)  # noqa: E731
        git("init", "-q")
        assert R.frozen_problems() == ["a frozen file isn't committed"]
        git("add", "--", "experiments")
        git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "freeze")
        assert R.frozen_problems() == []
        (here / "run.py").write_bytes(b"changed\n")
        assert R.frozen_problems() == ["run.py changed after the freeze",
                                       "a frozen file differs from the committed one"]
        (here / "FROZEN.sha256").write_text("".join("%s  %s\n" % (K.lf_sha(here / n), n) for n in R.FROZEN))
        assert R.frozen_problems() == ["a frozen file differs from the committed one"]
        (here / "power.py").unlink()
        assert R.frozen_problems() == ["power.py is missing"]
    finally:
        GIT_OK.clear()


def test_manifests_must_list_exactly_the_census_runs(made_up):
    root, rows = made_up
    cells = json.loads((root / K.CELLS).read_text(encoding="utf-8"))
    assert set(K.check_manifests(cells, root)) == {"yield", "supply", "extension"}
    bad = json.loads(json.dumps(cells))
    bad["runs"].append(dict(bad["runs"][0]))
    with pytest.raises(SystemExit, match="twice"):
        K.check_manifests(bad, root)
    bad = json.loads(json.dumps(cells))
    bad["runs"].pop()
    with pytest.raises(SystemExit, match="exactly"):
        K.check_manifests(bad, root)
    bad = json.loads(json.dumps(cells))
    bad["runs"][0]["stage"] = "screen"
    with pytest.raises(SystemExit, match="another stage"):
        K.check_manifests(bad, root)


def test_guard_blocks_both_runs_folders():
    for root in (K.ROOT, CODE.parents[1]):
        with pytest.raises(RuntimeError, match="runs/"):
            open(root / "runs" / "fr1b" / "no_such_file_c14b.json")
        with pytest.raises(RuntimeError, match="runs/"):
            os.listdir(root / "runs")
        with pytest.raises(RuntimeError, match="runs/"):
            list(os.scandir(root / "runs" / "fr1b"))
    with pytest.raises(RuntimeError, match="start a program"):
        R = load_run_py()
        R.git("status")

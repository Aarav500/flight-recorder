"""Synthetic tests for c1c_count_rev2c.py, for Windows and Linux. No real run file is opened.

Run: python -B test_c1c_rev2c.py
"""
import builtins
import contextlib
import gc
import hashlib
import io
import json
import os
import tempfile
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # before numpy: it reserves memory for every thread
import numpy as np

import c1c_count_rev2c as C

REAL_WAIT, REAL_COUNT = C.wait_for_memory, C.count_run
V = 0.8621180057525635          # eight of these average inexactly in float32; it isn't a float16 value
H = float(np.float16(0.862))    # a float16 value
F, NAN, INF = C.FLAG, float("nan"), float("inf")
OUT_SHA256 = "c2b5000f2dbc4875ff97cc9785621b2bfed5689fb7781c913d6366db9878f884"
EVENTS = []                     # the memory gate and every file the script opens, in order
COUNTED = {}                    # the counts of the clean runs, kept after the first real count to save time
DISK, HERE = {}, tempfile.TemporaryDirectory()          # the run files on disk, and their folder


def gate(*limits):
    EVENTS.append(("gate",) + limits)


def spy(path, *a, **k):
    EVENTS.append(("open", os.path.basename(path)))
    return builtins.open(path, *a, **k)


def count_run(d):
    if "clean" not in d:
        return REAL_COUNT(d)
    if d["clean"] not in COUNTED:
        COUNTED[d["clean"]] = REAL_COUNT(d)
    return COUNTED[d["clean"]]


C.wait_for_memory, C.open, C.count_run = gate, spy, count_run


def name(arm, task, seed):
    return "e1b_%s_%s_s%s.json" % (arm, task, seed)


def run(arm="judgegate", task="is_prime", seed=300, plan=None, flags=None):
    """plan: {step: (rewards, gates)}. Unplanned steps are mixed groups whose flag is 0."""
    plan, comp, hist = plan or {}, [], []
    for t in range(400):
        r, g = plan.get(t, ([0.0] * 7 + [H], [0.0] * 7 + [1.0]))
        comp.append({"step": t, "reward": list(r), "G": list(g), "texts": ["SECRET"] * 8})
        hist.append({"step": t + 1, F: (flags or {}).get(t, 1.0 if len(set(r)) == 1 else 0.0)})
    hist.append({"step": 400, "train_runtime": 1.0})
    return {"arm": arm, "task": task, "seed": seed, "completions": comp, "trl_history": hist}


def base():
    """96 clean runs as bytes: every run has 25 all-pass groups with unequal rewards, so 400 per task and arm."""
    ok = ([H] * 7 + [H / 2], [1.0] * 8)
    return {name(a, t, s): json.dumps(dict(run(a, t, s, {k: ok for k in range(0, 400, 16)}),
                                           clean=name(a, t, s))).encode()
            for a in C.ARMS for t in C.TASKS for s in range(300, 316)}


def refused(*args):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            C.main(*args)
    except SystemExit as e:
        return str(e)
    raise AssertionError("not refused")


def put_files(files):
    """Make the run folder hold exactly these files. A file that hasn't changed isn't written again, to save time."""
    for k in set(DISK) - set(files):
        os.remove(os.path.join(HERE.name, k))
        del DISK[k]
    for k, raw in files.items():
        if DISK.get(k) != raw:
            with open(os.path.join(HERE.name, k), "wb") as f:
                f.write(raw)
            DISK[k] = raw


def go(runs, listed=None, extra=None, spoil=None, eol="\n", limits=(), check_gate=True):
    """The output for these runs. listed changes the manifest's (hash, name) lines, extra adds files, spoil changes
    one file after it was hashed."""
    lines = [(hashlib.sha256(raw).hexdigest(), k) for k, raw in runs.items()]
    man = "".join("%s  %s%s" % (x + (eol,)) for x in (listed(lines) if listed else lines)).encode()
    files = dict(runs, **(extra or {}), **{"MANIFEST.sha256": man})
    if spoil:
        files[spoil] += b" "
    put_files(files)
    d = HERE.name
    with tempfile.TemporaryDirectory() as o:
        out = os.path.join(o, "new", "o.json")          # its folder doesn't exist yet
        del EVENTS[:]
        with contextlib.redirect_stdout(io.StringIO()) as said:
            C.main(d, out, *limits)
        seen = EVENTS[:]
        with open(out, "rb") as f:
            raw = f.read()
        assert os.listdir(os.path.dirname(out)) == ["o.json"]
        assert refused(d, out) == "REFUSED: o.json exists"
        with open(out, "rb") as f:
            assert f.read() == raw
    assert b"SECRET" not in raw and "SECRET" not in said.getvalue() and b"\r" not in raw
    r = json.loads(raw)
    assert r["manifest_sha256"] == hashlib.sha256(man).hexdigest()
    if check_gate:      # the memory gate runs once, right before each run file, with the shared rule's limits
        at = [i for i, e in enumerate(seen) if e[0] == "open" and C.NAME.fullmatch(e[1])]
        assert len(at) >= r["files"] >= 90 and sum(e[0] == "gate" for e in seen) == len(at)
        assert all(seen[i - 1] == ("gate",) + (limits or (3.0, 3.5)) for i in at)
    return SimpleNamespace(raw=raw, why=r["problems"], verdict=r["verdict_gated"], arms=r["arms"], r=r)


def affect(d, steps):
    """Turn steps into all-pass groups of eight equal rewards that average inexactly."""
    for t in steps:
        d["completions"][t].update(reward=[V] * 8, G=[1.0] * 8)
        d["trl_history"][t][F] = 1.0
    return d


def flag_only(d, steps):
    """Turn steps into all-pass groups that only TRL's flag marks."""
    for t in steps:
        d["completions"][t].update(reward=[H] * 8, G=[1.0] * 8)
        d["trl_history"][t][F] = 0.0
    return d


def with_(B, k, f):
    d = json.loads(B[k])
    d.pop("clean", None)
    f(d)
    return dict(B, **{k: json.dumps(d).encode()})


def no_verdict(r, why):
    assert r.verdict == "NO VERDICT: incomplete data" and any(why in p for p in r.why), (why, r.verdict, r.why)


def test_clean(B):
    r = go(B)
    assert r.verdict == "WITHIN CUTOFF" and not r.why, r.why
    for arm in C.ARMS:
        c = r.arms[arm]
        assert c["runs"] == 48 and c["by_task"]["is_prime"]["all_pass"] == 400
        assert c["counts"]["rewards"] == 48 * 3200 and c["largest_advantage_bound"] == 0
        # a zero count is there and prints as 0
        zero = set(C.COUNTS) - {"steps", "rewards", "all_pass"} - {"stage%d_all_pass" % q for q in (1, 2, 3, 4)}
        for n in [c["counts"]] + list(c["by_task"].values()) + [p["counts"] for p in r.r["per_run"]]:
            assert set(n) == set(C.COUNTS) and {k for k in n if n[k] == 0} == zero
    assert {"all_equal_zero", "all_equal_nonzero", "stage1_affected", "stage4_affected"} <= zero
    # the same bytes on Windows and Linux: this hash was made on Windows
    assert hashlib.sha256(r.raw).hexdigest() == OUT_SHA256, hashlib.sha256(r.raw).hexdigest()
    # a manifest with Windows line ends lists the same runs
    crlf = go(B, eol="\r\n")
    assert crlf.verdict == "WITHIN CUTOFF" and crlf.r["files"] == 96
    # other limits reach the gate and the output
    assert go(B, limits=(1.2, 2.0)).r["memory_gate_gb"] == [1.2, 2.0] and r.r["memory_gate_gb"] == [3.0, 3.5]
    return r


def test_limits(B, g):
    # 400 all-pass groups per task: 4 affected is 1%, 5 is over it
    r = go(with_(B, g[0], lambda d: affect(d, [0, 16, 32, 48])))
    assert r.verdict == "WITHIN CUTOFF" and r.arms["judgegate"]["counts"]["rewards_not_float16"] == 32
    assert r.r["gated_runs_with_affected"] == [{"file": g[0], "affected": 4, "all_pass": 25}]
    five = [0, 16, 32, 48, 64]
    assert go(with_(B, g[0], lambda d: affect(d, five))).verdict == "OVER CUTOFF"
    # an affected group counts whether or not its answers all pass: here TRL's flag marks eight zeros
    def zeros(d):
        affect(d, [0, 16, 32, 48])["completions"][1].update(reward=[0.0] * 8, G=[0.0] * 8)
        d["trl_history"][1][F] = 0.0
    assert go(with_(B, g[0], zeros)).verdict == "OVER CUTOFF"
    # the ungated arm never decides
    r = go(with_(B, g[0].replace("judgegate", "judge"), lambda d: affect(d, five)))
    assert r.verdict == "WITHIN CUTOFF" and r.arms["judge"]["counts"]["affected"] == 5

    # under the floor and over 1%: 299 all-pass groups with 3 affected is OVER CUTOFF, with 2 it's TOO FEW
    def thin(d):                                        # this run keeps none of its 25 all-pass groups
        for c in d["completions"]:
            c["G"][0] = 0.0
    x = dict(B)
    for k in g[1:5]:
        x = with_(x, k, thin)
    x = with_(x, g[5], lambda d: d["completions"][0]["G"].__setitem__(0, 0.0))
    for k, want in ((2, "TOO FEW ALL-PASS GROUPS"), (3, "OVER CUTOFF")):
        r = go(with_(x, g[0], lambda d: affect(d, [0, 16, 32][:k])))
        n = r.arms["judgegate"]["by_task"]["is_prime"]
        assert (n["all_pass"], n["affected"], r.verdict, r.why) == (299, k, want, [])

    def cells(ap=(400, 400, 400), one=()):
        return ([(t, {"affected": 0, "all_pass": n}) for t, n in zip(C.TASKS, ap)] +
                [(C.TASKS[0], {"affected": x, "all_pass": 100000}) for x in one])
    assert C.verdict_rev2(cells(one=[20])) == "WITHIN CUTOFF" and C.verdict_rev2(cells(one=[21])) == "OVER CUTOFF"
    for i in range(3):
        ap = [400, 400, 400]
        ap[i] = 300
        assert C.verdict_rev2(cells(ap)) == "WITHIN CUTOFF"
        ap[i] = 299
        assert C.verdict_rev2(cells(ap)) == "TOO FEW ALL-PASS GROUPS"
        assert C.verdict_rev2(cells([1] * 3 if i else ap, one=[21])) == "OVER CUTOFF"
        three = cells(ap)
        three[i][1]["affected"] = 3
        assert C.verdict_rev2(three) == "OVER CUTOFF"


def test_counts():
    n, _, bad = C.count_run(affect(run(), [0, 99, 100, 199, 200, 299, 300, 399]))
    assert not bad and all(n["stage%d_%s" % (q, k)] == 2 for q in (1, 2, 3, 4) for k in ("affected", "all_pass"))
    same = {5: ([H] * 8, [1.0] * 8)}
    n, w, _ = C.count_run(run(plan=same))
    assert n["all_equal_nonzero"] == 1 and n["affected"] == 0 and w == 0 and C.measured(n, w) == 0
    n, w, _ = C.count_run(run(plan=same, flags={5: 0.0}))
    assert n["affected"] == n["trl_nonzero_sd"] == n["equal_but_flag_below_1"] == n["affected_by_flag_only"] == 1
    assert n["seq_inexact"] == 0 and C.measured(n, w) == "not measured"
    n, w, _ = C.count_run(affect(run(), [5]))
    assert n["affected"] == n["seq_inexact"] == 1 and n["trl_nonzero_sd"] == n["affected_by_flag_only"] == 0
    assert 5e-4 < w < 1.3e-3 and C.measured(n, w) == w
    d = affect(run(), [5])
    d["trl_history"][5][F] = 0.0                        # both tests mark this step
    n, w, _ = C.count_run(d)
    assert n["affected"] == n["seq_inexact"] == n["trl_nonzero_sd"] == 1 and n["affected_by_flag_only"] == 0
    n, w, _ = C.count_run(flag_only(affect(run(), [5]), [9]))
    assert n["affected"] == 2 and n["affected_by_flag_only"] == 1 and C.measured(n, w) == w > 0
    assert C.count_run(run(plan=same, flags={5: 0.0, 6: 1.0}))[0]["not_equal_but_flag_1"] == 1      # flags off by one
    n, _, _ = C.count_run(run(plan={7: ([0.0] * 8, [0.0] * 8)}))
    assert n["all_equal_zero"] == 1 and n["affected"] == 0 and n["all_pass"] == 0
    n, _, bad = C.count_run(run(plan={7: ([H] * 7 + [0.1], [1] * 8)}))          # whole-number gates are fine
    assert not bad and n["all_pass"] == 1
    # equal means equal in float32: these eight differ as doubles, and only there
    n, _, bad = C.count_run(run(plan={7: ([V] * 7 + [V * (1 + 1e-12)], [1.0] * 8)}, flags={7: 1.0}))
    assert not bad and n["all_equal"] == n["seq_inexact"] == n["affected"] == 1


def test_bound_in_the_output(B, g):
    r = go(with_(B, g[0], lambda d: flag_only(d, [0])))
    assert r.arms["judgegate"]["largest_advantage_bound"] == "not measured"
    assert [p["advantage_bound"] for p in r.r["per_run"] if p["counts"]["affected"]] == ["not measured"]
    assert r.arms["judge"]["largest_advantage_bound"] == 0
    r = go(with_(with_(B, g[0], lambda d: flag_only(d, [0])), g[1], lambda d: affect(d, [0])))
    c = r.arms["judgegate"]
    assert 5e-4 < c["largest_advantage_bound"] < 1.3e-3 and c["counts"]["affected_by_flag_only"] == 1


def test_incomplete(B, g):
    """Every fault in one run gives a problem, and a problem in either arm gives NO VERDICT."""
    def put(key, i, v):
        return lambda d: d["completions"][7][key].__setitem__(i, v)
    faults = [(lambda d: d["trl_history"].pop(6), "flags don't cover"),
              (lambda d: d["trl_history"].clear(), "flags don't cover"),
              (lambda d: d["trl_history"].append({"step": 7, F: 1.0}), "two flag rows"),
              (lambda d: d["completions"].pop(6), "completion rows don't cover"),
              (lambda d: d["completions"][7].update(step=6), "completion rows don't cover"),
              (lambda d: d["completions"][7]["reward"].pop(), "8 finite rewards"),
              (lambda d: d["completions"][7]["reward"].append(H), "8 finite rewards"),
              (lambda d: d["completions"][7]["G"].pop(), "8 gates of 0 or 1"),
              (lambda d: d["completions"][7]["G"].append(1.0), "8 gates of 0 or 1")]
    faults += [(lambda d, v=v: d["trl_history"][6].update({F: v}), "flag not 0 or 1")
               for v in (None, 0.5, 2.0, NAN, INF, True)]
    faults += [(put("reward", 0, v), "8 finite rewards") for v in (None, NAN, INF, -INF, True)]
    faults += [(put("G", i, v), "8 gates of 0 or 1") for i in (0, 7)
               for v in (None, NAN, INF, 0.5, 0.999999, 2.0, -1.0, True)]
    for f, why in faults:
        d = run()
        assert not C.count_run(d)[2]
        f(d)
        assert any(why in b for b in C.count_run(d)[2]), why
    # eight infinite rewards are equal, so they'd count as a group if they were let through
    assert C.count_run(run(plan={7: ([INF] * 8, [1.0] * 8)}))[2]

    u = g[3].replace("judgegate", "judge")
    for k, other in ((g[3], "judge"), (u, "judgegate")):
        no_verdict(go(with_(B, k, put("G", 0, 0.5))), "%s: step 7 " % k)
        no_verdict(go(with_(B, k, faults[0][0])), "%s: flags don't cover" % k)
        for what in ({"seed": 999}, {"arm": other}, {"task": "count_vowels"}):
            no_verdict(go(with_(B, k, lambda d: d.update(what))), "%s holds another run" % k)
        no_verdict(go(B, spoil=k), "%s doesn't match the manifest" % k)
        short = {n: raw for n, raw in B.items() if n != k}
        no_verdict(go(short, listed=lambda x: x + [("0" * 64, k)]), "%s is missing" % k)
        no_verdict(go(short), "doesn't have seeds 300 to 315")


def test_manifest(B, g):
    p = "judgegate is_prime doesn't have seeds 300 to 315"
    last = name("judgegate", "is_prime", 315)
    rest = {k: raw for k, raw in B.items() if k != last}
    again = {name("judgegate", "is_prime", "0300"): B[g[0]]}
    other = {name("judgegate", "is_prime", 316): json.dumps(run(seed=316)).encode()}
    # still 16 names in the cell: seed 300 again as s0300, or seed 316 for 315. Then the same two as a 17th name
    for x in (dict(rest, **again), dict(rest, **other), dict(B, **again), dict(B, **other)):
        no_verdict(go(x), p)
    # a name that repeats, or that isn't a run's. Only the last part of a path is printed
    no_verdict(go(B, listed=lambda x: x + [x[0]]), "twice")
    for odd in ("notes.json", "private/" + g[0], "private\\" + g[0], g[0] + ".bak", g[0].replace("s300", "s\u0663")):
        r = go(B, listed=lambda x: x + [("0" * 64, odd)])
        no_verdict(r, "isn't a run")
        assert b"private" not in r.raw
    # files the manifest doesn't list are ignored
    r = go(B, extra={"e1b_notes.json": b"{}", g[2].replace(".json", " (1).json"): b"{}"})
    assert r.verdict == "WITHIN CUTOFF" and r.r["files"] == 96


def test_output_is_checked_first():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "file"), "w") as f:
            f.write("x")
        del EVENTS[:]
        # the run folder doesn't exist, so getting as far as the manifest would be another error
        for bad in (os.path.join(d, "file", "o.json"), os.path.join(d, "file")):
            assert refused(os.path.join(d, "no_runs"), bad).startswith("REFUSED")
        assert not [e for e in EVENTS if e[0] == "gate" or "MANIFEST" in e[1]]


def test_memory(B, clean):
    # the wait's own limits: 3 GB physical and 3.5 GB virtual, both
    free = []
    old, C.free_gb = C.free_gb, lambda: free.pop(0)
    with contextlib.redirect_stderr(io.StringIO()):
        for short in ((2.99, 99.0), (99.0, 3.49)):
            free[:] = [short, short, (3.0, 3.5), "not read"]
            REAL_WAIT(step_s=0)
            assert free == ["not read"]
            free[:] = [short]
            try:
                REAL_WAIT(step_s=0, max_min=0)
            except SystemExit as e:
                assert "MEMORY SHORT" in str(e)
            else:
                raise AssertionError("ran on short memory")
    C.free_gb = old
    # Linux: read from files in /proc's form
    with tempfile.TemporaryDirectory() as d:
        def proc(mode, avail):
            C.MEMINFO, C.OVERCOMMIT = os.path.join(d, "meminfo"), os.path.join(d, "overcommit")
            with open(C.MEMINFO, "w", newline="\n") as f:
                f.write("MemTotal:       15988888 kB\nMemFree:          100000 kB\nMemAvailable:   %d kB\n"
                        "SwapFree:         524288 kB\nCommitLimit:     9437184 kB\nCommitted_AS:    1048576 kB\n"
                        "HugePages_Total:       0\n" % avail)
            with open(C.OVERCOMMIT, "w", newline="\n") as f:
                f.write("%d\n" % mode)
        saved = C.MEMINFO, C.OVERCOMMIT, C.sys, C.wait_for_memory
        C.sys = SimpleNamespace(platform="linux", stderr=io.StringIO())
        for mode, virt in ((0, 3.5), (1, 3.5), (2, 8.0)):
            proc(mode, 3 * 1048576)
            assert C.free_gb() == (3.0, virt)
        # the whole count with that reading and the real wait: the same bytes as before
        proc(0, 3 * 1048576)
        C.wait_for_memory = REAL_WAIT
        COUNTED.clear()
        assert go(B, check_gate=False).raw == clean.raw and C.sys.stderr.getvalue() == ""
        C.MEMINFO, C.OVERCOMMIT, C.sys, C.wait_for_memory = saved


def test_float16():
    """float16 scores can't fire test (a): every value in [0, 1], groups of 2 to 8. Only 7 is off, and only when the
    mean multiplies by 1/7."""
    x = np.arange(0, 0x3C01, dtype=np.uint16).view(np.float16).astype(np.float32)
    assert len(x) == 15361
    for k in range(2, 9):
        s = np.zeros_like(x)
        for _ in range(k):
            s = s + x
        assert (s / np.float32(k) == x).all() and bool((s * np.float32(1 / k) == x).all()) == (k != 7)
    assert all(C.residual([float(v)] * 8)[1] == 0 for v in x[::97])


def main():
    gc.freeze()                                         # the script collects garbage after every file
    B = base()
    g = [k for k in B if "judgegate_is_prime" in k]
    clean = test_clean(B)
    test_counts()
    test_float16()
    test_output_is_checked_first()
    test_limits(B, g)
    test_bound_in_the_output(B, g)
    test_manifest(B, g)
    test_incomplete(B, g)
    test_memory(B, clean)


if __name__ == "__main__":
    main()
    print("ALL OK")

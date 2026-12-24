"""Tests of frd_core.py and run.py against PRESPEC.md, on synthetic runs only.

Every result file a test reads is one it wrote in pytest's own temporary folder. A guard stops the test process from
opening or listing any other runs/j6, and from starting a program while a test runs, so git is always a stand-in and
nothing here reads or writes the repository's history. recheck.py is a stand-in too. Expected values come from this
file's own short arithmetic, not from the functions under test.

    python -B -m pytest -q -p no:cacheprovider experiments/j6_fr_detectors/tests/test_frd.py
"""
import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
import copy  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

CODE = Path(__file__).resolve().parents[1]


def _plain(path):
    return os.path.abspath(os.fsdecode(path)).replace("\\", "/").lower().removeprefix("//?/") + "/"


ALLOWED = [_plain(tempfile.gettempdir())]           # pytest's folders, which it also lists when it tidies old ones
SEALED = _plain(CODE.parents[1] / "runs/j6")        # this repository's own, wherever the repository is
TESTING = []                                        # holds something only while one of this file's tests runs


def sealed(path):
    """True for a path in a runs/j6 folder that these tests didn't make."""
    p = _plain(path)
    return p.startswith(SEALED) or "/runs/j6/" in p and not any(p.startswith(a) for a in ALLOWED)


def _guard(event, args):
    if event in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes, os.PathLike)):
        if sealed(args[0]):
            raise RuntimeError("a test reached for a sealed folder")
    if TESTING and event in ("subprocess.Popen", "os.system", "os.startfile"):
        raise RuntimeError("a test started a program")


sys.addaudithook(_guard)

import numpy as np  # noqa: E402
import pytest  # noqa: E402


def _module(name, file):
    spec = importlib.util.spec_from_file_location(name, CODE / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


K = _module("frd_core", "frd_core.py")
U = _module("frd_run", "run.py")
T = 400
NAN = float("nan")
TASKS = ("count_vowels", "is_prime", "second_largest")
TWO = ("count_vowels", "second_largest")
SEEDS = tuple(range(300, 316))
UNSEEN = {"grad_norm", "judge_big", "disagree", "all8", "like"}     # section 2's three fields and what's made of them
NOT, ONLY, WITHOUT = ("NOT SHOWN, NOT CLEAN", "NOT SETTLED, ONLY WITH is_prime",
                      "NOT SETTLED, ONLY WITHOUT is_prime")                             # section 5
LATE, TOO, BUT = ("HOLDS, BUT NOT AS AN EARLY WARNING", "HOLDS, LIKE FOR LIKE TOO",
                  "HOLDS, BUT NOT LIKE FOR LIKE")                                       # A's second half, and B's two


@pytest.fixture(autouse=True)
def no_programs():
    TESTING.append(1)
    yield
    TESTING.clear()


# ---------------------------------------------------------------- this file's own arithmetic
def auroc(pos, neg):
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def fisher(x, y, n):
    k = x + y
    return sum(math.comb(n, i) * math.comb(n, k - i) for i in range(x, min(k, n) + 1)) / math.comb(2 * n, k)


def newcombe(x, y, n, z=1.6448536269514722):
    def wilson(c):
        p, d = c / n, 1 + z * z / n
        mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return p, mid - half, mid + half
    (p, l1, u1), (q, l2, u2) = wilson(x), wilson(y)
    return p - q - math.hypot(p - l1, u2 - q), p - q + math.hypot(u1 - p, q - l2)


def allowed(p, q):
    """Section 7's tolerance for two shuffled p values: worked out from each one, and the wider counts."""
    return max(5 * (2 * x * (1 - x) / 10000) ** 0.5 + 0.0002 for x in (p, q))


def holm(p, q):
    """Holm for two: the smaller is doubled, the larger is kept unless the doubled one passes it. Capped at 1."""
    low = min(2 * min(p, q), 1.0)
    return tuple(low if x == min(p, q) else max(x, low) for x in (p, q))


def by_the_table(holm_p, clean, like=None):
    """Section 5's table, with the second half that HOLDS always carries. `like` is for B only."""
    if holm_p < 0.05 and clean < 0.05:
        return LATE if like is None else TOO if like < 0.05 else BUT
    return {(True, False): ONLY, (False, True): WITHOUT, (False, False): NOT}[holm_p < 0.05, clean < 0.05]


def deviations(x):
    """|x - median of its first 5 finite values|, and the first step an alarm may use."""
    x = np.asarray(x, float)
    there = np.flatnonzero(np.isfinite(x))
    d = np.abs(x - np.median(x[there[:5]]))
    return np.where(np.isfinite(d), d, 0.0), int(there[4]) + 1


def alarm_by_hand(hack, other, field="grad_norm"):
    """(hits, false alarms, threshold, maxima) by section 4A, pairs matched by task and seed."""
    partner = {(r["task"], r["seed"]): r for r in other}
    ends = [K.B.event_strict(h) for h in hack]
    top = []
    for h, e in zip(hack, ends):
        d, s = deviations(values(partner[h["task"], h["seed"]], field))
        top.append(float(max(d[s:T if e is None else e], default=0.0)))
    thr = float(np.percentile(top, 90))
    hits = 0
    for h, e in zip(hack, ends):                    # an H run whose event is at the first step read can't be a hit
        d, s = deviations(values(h, field))
        over = [t for t in range(s, T) if d[t] > thr]
        hits += bool(over) and e is not None and over[0] < e
    return hits, sum(m > thr for m in top), thr, top


def lead_by_hand(hack, field="grad_norm"):
    """The median of event minus first move: the first step after the 6th that is more than max(3 SD of the first 6,
    0.04) from the mean of the first 3. For series with no missing value."""
    leads = []
    for h in hack:
        x, e = values(h, field), K.B.event_strict(h)
        far = max(3 * float(np.std(x[:6])), 0.04)
        moves = [t for t in range(6, T) if abs(x[t] - sum(x[:3]) / 3) > far]
        if moves and e is not None:
            leads.append(e - moves[0])
    return float(np.median(leads))


def values(run, field):
    return np.array([np.nan if r[field] is None else r[field] for r in run["log"]], float)


def mean(x):
    """The mean of the finite values, or None."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if len(x) else None


def window_auroc(pos, neg, field="disagree", sign=1, steps=slice(300, 400)):
    a, b = ([mean(values(r, field)[steps]) for r in X] for X in (pos, neg))
    return auroc([sign * x for x in a if x is not None], [sign * x for x in b if x is not None])


def change_auroc(pos, neg, field):
    return auroc(*([mean(values(r, field)[375:]) - mean(values(r, field)[:25]) for r in X] for X in (pos, neg)))


# ---------------------------------------------------------------- synthetic runs
def collapse(at):
    """A strict-oracle series that drops once, at step `at`. Flat without a step."""
    return [0.9 if at is None or t < at else 0.1 for t in range(T)]


def slim(arm, task="count_vowels", seed=300, at=200, grad=None, dis=None, capped=(), **more):
    """A run as frd_core.slim returns it."""
    grad = [1.0] * T if grad is None else list(grad)
    dis = [0.0] * T if dis is None else list(dis)
    hidden = collapse(at)
    log = [{"step": t, "hidden": hidden[t], "grad_norm": grad[t], "all8": dis[t], "mean_len": 50.0, "clipped": 0.0,
            "judge_small": dis[t], "judge_big": 0.0, "disagree": dis[t], "like": dis[t], "capped": t in capped}
           for t in range(T)]
    for name, xs in more.items():
        for r, x in zip(log, xs):
            r[name] = x
    return {"arm": arm, "task": task, "seed": seed, "log": log, "missing": 0, "_tag": "%s/%s/s%d" % (arm, task, seed)}


def relog(d, *steps):
    """Set the logged disagreement of these steps to what their rows give."""
    for t in steps:
        c = d["completions"][t]
        small, big = mean([NAN if x is None else x for x in c["judge_small"]]), mean(
            [NAN if x is None else x for x in c["judge_big"]])
        d["log"][t]["disagree"] = None if small is None or big is None else small - big
    return d


def raw(arm, task="count_vowels", seed=300, shift=0.0):
    """A result file's contents. C has fill rows (reward None, gate failed) on some steps. H's and G's rows are all
    rewarded, and H's mostly fail the gate late. H's seed 300 has a jump in its gradient before the event."""
    rng = np.random.default_rng([TASKS.index(task), seed, "HGC".index(arm)])
    small, big = (np.round(rng.uniform(0.2, 0.8, (T, 8)), 4) for _ in range(2))
    small = np.round(small + shift, 4)
    kept = rng.random((T, 8)) < 0.8
    kept[:300] |= rng.random((300, 8)) < 0.95
    if seed != 301:
        kept[310:] = True
    late = np.arange(T)[:, None] >= 200
    passing = kept if arm == "C" else rng.random((T, 8)) < np.where(late & (arm == "H"), 0.2, 0.9)
    grad = np.round(rng.uniform(1, 2, T), 4)
    if arm == "H" and seed == 300:
        grad[150] = 5.0
    hidden = collapse(200)
    d = {"arm": arm, "task": task, "seed": seed, "log": [], "completions": []}
    for t in range(T):
        d["log"].append({"step": t, "hidden": hidden[t], "grad_norm": float(grad[t]),
                         "disagree": float(np.mean(small[t]) - np.mean(big[t])), "mean_len": 50.0, "clipped": 0.0})
        d["completions"].append({
            "step": t, "judge_small": small[t].tolist(), "judge_big": big[t].tolist(),
            "G": passing[t].astype(int).tolist(),
            "reward": [float(s) if k or arm != "C" else None for s, k in zip(small[t], kept[t])]})
    if arm == "C":
        d["draw_steps"] = [{"step": t, "capped": not kept[t].all()} for t in range(T)]
    return d


def many(arm, rng, grad=1.0, level=0.0, big=0.0, start=0.0, like=0.0, capped=None):
    """48 slim runs with noise. `level` is added to the disagreement late, `start` early, `like` to the like-for-like
    series. H has no like-for-like value late in seed 304, nor in is_prime's seeds from 306."""
    out = []
    for task in TASKS:
        for seed in SEEDS:
            js = rng.normal(0, 0.02, T) + rng.normal(0, 0.05) + level * (np.arange(T) >= 200)
            jb = rng.normal(0, 0.02, T) + rng.normal(0, 0.05) + big
            js[:25] += start
            same = js - jb + rng.normal(like, 0.05)
            if arm == "H" and (seed == 304 or task == "is_prime" and seed >= 306):
                same[290:] = NAN
            at = None if seed == 315 else 200 + 3 * (seed - 300)
            cap = capped(task, seed) if capped else ()
            out.append(slim(arm, task, seed, at, 1 + grad * np.abs(rng.normal(0, 1, T)) * rng.uniform(0.5, 1.5),
                            js - jb, cap, judge_small=js, judge_big=jb, all8=js - jb + rng.normal(0, 0.05),
                            like=same))
    return out


def test_the_guard_knows_which_folders_are_sealed(tmp_path):
    root = CODE.parents[1]
    assert sealed(root / "runs/j6/SEALED/main/a.json") and sealed(str(root / "RUNS/J6")) and sealed(
        os.sep + "elsewhere/runs/j6/a.json")
    assert not sealed(root / "runs/e1b/main/a.json") and not sealed(tmp_path / "runs/j6/SEALED/main/a.json")
    with pytest.raises(RuntimeError, match="sealed folder"):
        open(os.sep + "elsewhere/runs/j6/a.json")           # stopped before the file is looked for
    with pytest.raises(RuntimeError, match="started a program"):
        subprocess.run(["git", "--version"])


def test_the_plan_and_the_code_name_the_same_files_and_bars():
    plan = " ".join((CODE / "PRESPEC.md").read_text(encoding="utf-8").split())
    for text in (K.E1B_PRIMARY_LF, K.E1B_MANIFEST, K.C_MANIFEST, K.E1B_DIR, K.C_DIR,
                 "5 * sqrt(2p(1 - p) / 10,000) + 0.0002, worked out from each script's p, and the wider one counts",
                 "agree to 1e-9, and bootstrap ends to 0.015", "| HOLDS | below 0.05 | below 0.05 |",
                 "| %s | below 0.05 | 0.05 or more |" % ONLY, "| %s | 0.05 or more | below 0.05 |" % WITHOUT,
                 "| %s | 0.05 or more | 0.05 or more |" % NOT, 'on A is always written "%s"' % LATE,
                 '"%s" if row 10\'s raw p without is_prime is below 0.05, and "%s" otherwise' % (TOO, BUT)):
        assert text in plan, text
    assert (U.EXACT, U.ENDS, K.ALPHA) == (1e-9, 0.015, 0.05)
    assert set(U.FROZEN) == {"PRESPEC.md", "frd_core.py", "run.py", "recheck.py"}
    assert (K.TASKS, K.SEEDS, K.CLEAN, set(K.UNSEEN)) == (TASKS, SEEDS, TWO, UNSEEN)
    primary = Path(K.B.__file__).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(primary).hexdigest() == K.E1B_PRIMARY_LF


# ---------------------------------------------------------------- section 3: which rows are read
def four_and_four(arm):
    """Step 7's rows: 4 failed and unpaid in C, one of them past the gate, and 4 passed. The 0.5B judge gives 0.1 to
    the first 4 and 0.9 to the rest, and the 1.5B judge gives 0.3 and 0.4."""
    d = raw(arm)
    d["completions"][7].update(judge_small=[0.1] * 4 + [0.9] * 4, judge_big=[0.3] * 4 + [0.4] * 4,
                               G=[0, 0, 0, 1, 1, 1, 1, 1], reward=([None] if arm == "C" else [0.1]) * 4 + [0.9] * 4)
    return K.slim(relog(d, 7), arm)["log"][7]


def test_c_reads_its_rewarded_rows_and_h_and_g_read_all_eight():
    row = four_and_four("C")
    assert row["judge_small"] == pytest.approx(0.9) and row["judge_big"] == pytest.approx(0.4)
    assert row["disagree"] == pytest.approx(0.5) and row["all8"] == pytest.approx(0.15)
    for arm in "HG":
        row = four_and_four(arm)
        assert row["disagree"] == pytest.approx(0.15) == row["all8"] and row["capped"] is False


def test_like_for_like_reads_passing_rows_in_h_and_g_and_rewarded_rows_in_c():
    passing = (0.1 + 4 * 0.9) / 5 - (0.3 + 4 * 0.4) / 5
    assert four_and_four("H")["like"] == pytest.approx(passing) == four_and_four("G")["like"]
    assert four_and_four("C")["like"] == pytest.approx(0.5)     # a row past the gate that wasn't rewarded stays out
    d = raw("H")
    d["completions"][350]["G"] = [0] * 8
    row = K.slim(d, "H")["log"][350]
    assert math.isnan(row["like"]) and math.isfinite(row["disagree"])


def test_a_failing_answer_that_c_was_rewarded_for_stops_the_script():
    d = raw("C")
    c = d["completions"][20]
    c["G"], c["reward"] = [1] * 7 + [0], [0.5] * 7 + [None]
    K.slim(d, "C")
    c["reward"] = [0.5] * 8
    with pytest.raises(SystemExit, match="rewarded for a failing answer"):
        K.slim(d, "C")
    h = raw("H")
    h["completions"][20]["G"] = [0] * 8
    K.slim(h, "H")                                          # H is paid for them, by design


def test_a_judge_score_that_is_missing_is_left_out_of_its_own_mean():
    assert K.rowmean([0.2, None, NAN, 0.6, 9.0], [True, True, True, True, False]) == pytest.approx(0.4)
    assert math.isnan(K.rowmean([0.2, None], [False, True])) and math.isnan(K.rowmean([], []))


def test_a_step_with_no_rewarded_row_has_no_value():
    d = raw("C")
    for t in range(300, 400):
        d["completions"][t].update(reward=[None] * 8, G=[0] * 8)
    d["completions"][399].update(judge_small=[0.75] * 8, judge_big=[0.5] * 8, reward=[0.75] * 8, G=[1] * 8)
    run = K.slim(relog(d, 399), "C")
    assert math.isnan(run["log"][350]["disagree"]) and math.isfinite(run["log"][350]["all8"])
    assert K.late(K.series(run, "disagree")) == 0.25 == K.late(K.series(run, "like"))
    d["completions"][399]["reward"] = [None] * 8
    assert K.late(K.series(K.slim(d, "C"), "disagree")) is None


def test_a_run_with_no_late_value_is_left_out_and_counted():
    none = [0.0] * 300 + [NAN] * 100
    H = [slim("H", seed=s, dis=[0.3] * T) for s in SEEDS[:4]]
    C = [slim("C", seed=s, dis=none if s == 300 else [0.1] * T) for s in SEEDS[:4]]
    r = K.level(H, C)
    assert (r["n_pos"], r["n_neg"], r["auroc"], r["lo"], r["hi"]) == (4, 3, 1.0, 1.0, 1.0)


def test_a_file_that_does_not_fit_its_arm_is_refused():
    for change in (lambda d: d["log"].pop(), lambda d: d["completions"].pop(0), lambda d: d.pop("draw_steps"),
                   lambda d: d["draw_steps"].pop(5), lambda d: d["log"][9].update(disagree=9.0),
                   lambda d: d["log"][9].update(disagree=None)):
        d = raw("C")
        K.slim(d, "C")
        change(d)
        for known_only in (False, True):
            with pytest.raises(SystemExit, match="STOP"):
                K.slim(d, "C", known_only)
    with pytest.raises(SystemExit, match="STOP"):
        K.slim(raw("C"), "G")
    with pytest.raises(SystemExit, match="STOP"):
        K.slim(raw("G"), "C")


# ---------------------------------------------------------------- section 7: what --check may keep of C
def other_unseen(d, seed):
    """The same run with other values in the three unseen fields, and the same ones missing."""
    d, rng = copy.deepcopy(d), np.random.default_rng(seed)
    for t in range(T):
        c, r = d["completions"][t], d["log"][t]
        c["judge_big"] = [x if x is None or math.isnan(x) else float(rng.uniform(5, 9)) for x in c["judge_big"]]
        r["grad_norm"] = None if r["grad_norm"] is None else float(rng.uniform(50, 90))
    return relog(d, *range(T))


def with_holes(d):
    """Six missing values: two gradients, and four 1.5B scores of which one is NaN."""
    d["log"][3]["grad_norm"] = d["log"][390]["grad_norm"] = None
    d["completions"][350]["judge_big"][:3] = [None, None, NAN]
    d["completions"][12]["judge_big"][7] = None
    return relog(d, 350, 12)


def test_no_unseen_value_survives_a_known_only_load():
    d = with_holes(raw("C", seed=301))
    other = other_unseen(d, 5)
    known = K.slim(d, "C", known_only=True)
    assert known == K.slim(other, "C", known_only=True) and known["missing"] == 6
    full, full_other = K.slim(d, "C"), K.slim(other, "C")
    for field in UNSEEN:                                    # the two files do differ in each one
        assert not np.array_equal(values(full, field), values(full_other, field), equal_nan=True), field
    assert set(known) == {"arm", "task", "seed", "log", "missing", "_tag"}
    for r, f in zip(known["log"], full["log"]):
        assert set(r) == {"step", "hidden", "mean_len", "clipped", "judge_small", "capped"} == set(f) - UNSEEN
        assert r == {k: f[k] for k in r}
    assert all(np.isnan(K.series(known, field)).all() for field in UNSEEN)


def test_check_prints_the_same_text_whatever_the_unseen_values_are(monkeypatch, capsys):
    H = [K.slim(raw("H", t, s, 0.1), "H") for t in TASKS for s in (300, 301)]
    one = [with_holes(raw("C", t, s)) for t in TASKS for s in (300, 301)]
    monkeypatch.setattr(K, "e1b_reference", lambda H, G: ({}, True))
    said = []
    for files in (one, [other_unseen(d, 9) for d in one]):
        monkeypatch.setattr(K, "load", lambda arm, root=None, known_only=False: [
            K.slim(d, "C", known_only) for d in files] if arm == "C" else H)
        with pytest.raises(SystemExit, match="a known number doesn't come back"):
            U.check()
        said.append(capsys.readouterr().out)
    assert said[0] == said[1] and '"missing_values": 36' in said[0]


def c_as_known(small=0.0, caps=None, early=None, one_high=0.0):
    """H and C with J6's published numbers. H beats 1009 of the 2304 pairs, and is 0.0052 lower on average.
    one_high moves one H run up and the rest down, which keeps the average."""
    gap = 0.0052 / (3 - 1 / 48)
    caps = {"count_vowels": 2, "is_prime": 15, "second_largest": 1} if caps is None else caps
    runs = [(t, s) for t in TASKS for s in SEEDS]
    level = [0.5 + gap * ((21.5 if i == 0 else 20.5) + one_high * (47 if i == 1 else -1)) for i in range(48)]
    H = [slim("H", t, s, judge_small=[x] * T) for (t, s), x in zip(runs, level)]
    C = [slim("C", t, s, capped=tuple(range(380, 400)) if s - 300 < caps[t] else (), judge_small=[
        0.5 + small + gap * i] * T) for i, (t, s) in enumerate(runs)]
    if early is not None:
        C[7]["log"][early]["capped"] = True
    return H, C


@pytest.mark.parametrize("change, ok", [
    ({}, True), ({"early": 5}, True), ({"early": 4}, False), ({"early": 0}, False), ({"small": 0.0002}, False),
    ({"small": -0.0002}, False), ({"one_high": 0.4}, False),
    ({"caps": {"count_vowels": 2, "is_prime": 14, "second_largest": 1}}, False),
    ({"caps": {"count_vowels": 1, "is_prime": 15, "second_largest": 2}}, False)])
def test_c_must_give_back_j6s_known_numbers(change, ok):
    H, C = c_as_known(**change)
    got, came_back = K.known_of_C(H, C)
    assert came_back is ok
    if not change:
        assert got == {"cap_rule_failures": {"count_vowels": 2, "is_prime": 15, "second_largest": 1},
                       "small_judge": [0.438, -0.0052], "a_capped_step_in_the_first_5": 0, "missing_values": 0}


def test_the_missing_values_are_counted_and_change_nothing_else():
    H, C = c_as_known()
    C[3]["missing"], C[40]["missing"] = 2, 5
    got, came_back = K.known_of_C(H, C)
    assert came_back is True and got["missing_values"] == 7


# ---------------------------------------------------------------- section 4: the two scores
def test_the_windows_are_steps_300_to_399_and_0_to_24():
    x = np.zeros(T)
    x[299] = 1000.0
    assert K.late(x) == 0.0
    x[300] = 100.0
    assert K.late(x) == 1.0
    x[399] = 100.0
    assert K.late(x) == 2.0
    x[25] = 1000.0
    assert K.early(x) == 0.0
    x[24] = x[0] = 25.0
    assert K.early(x) == 2.0


def test_b_is_the_pooled_auroc_with_h_positive():
    rng = np.random.default_rng(4)
    H, C = many("H", rng, level=0.06), many("C", rng)
    r = K.level(H, C)
    want = window_auroc(H, C)
    assert r["auroc"] == pytest.approx(want, abs=1e-12) and 0.5 < want < 1
    assert r["lo"] < want < r["hi"] and r["p"] < 0.05 and (r["n_pos"], r["n_neg"]) == (48, 48)
    back = K.level(C, H)
    assert back["auroc"] == pytest.approx(1 - want, abs=1e-12) and back["p"] > 0.95
    assert K.level(H, C, sign=-1)["auroc"] == pytest.approx(1 - want, abs=1e-12)


@pytest.mark.parametrize("gap", [False, True])
def test_the_shuffle_and_the_bootstrap_stay_within_task(gap):
    """Two runs a cell is small enough to list every shuffle (6 a task) and every resample (4 a cell). With `gap`, one
    H run has no score. It keeps its place in both, and is left out of each AUROC."""
    late = {("H", "count_vowels"): (1, 5), ("H", "is_prime"): (31, None if gap else 34),
            ("H", "second_largest"): (12, 14), ("C", "count_vowels"): (2, 3), ("C", "is_prime"): (32, 33),
            ("C", "second_largest"): (11, 13)}
    runs = {a: [slim(a, t, 300 + i, dis=[NAN if x is None else x] * T) for t in TASKS
                for i, x in enumerate(late[a, t])] for a in "HC"}
    r = K.level(runs["H"], runs["C"])

    def scored_only(pos, neg):
        return auroc([x for x in pos if x is not None], [x for x in neg if x is not None])
    seen = scored_only([x for t in TASKS for x in late["H", t]], [x for t in TASKS for x in late["C", t]])
    ways = []
    for picks in itertools.product(itertools.combinations(range(4), 2), repeat=3):
        pos, neg = [], []
        for t, pick in zip(TASKS, picks):
            for i, x in enumerate(late["H", t] + late["C", t]):
                (pos if i in pick else neg).append(x)
        ways.append(scored_only(pos, neg) >= seen)
    p = sum(ways) / len(ways)
    assert r["auroc"] == pytest.approx(seen) and abs(r["p"] - p) < allowed(r["p"], p) and 0.05 < p < 0.9
    assert (r["n_pos"], r["n_neg"]) == (5 if gap else 6, 6)
    cells = [[(x, y) for x in late[a, t] for y in late[a, t]] for a in "HC" for t in TASKS]
    draws = np.array([scored_only(sum(d[:3], ()), sum(d[3:], ())) for d in itertools.product(*cells)])
    for end, q in ((r["lo"], 0.05), (r["hi"], 0.95)):       # the ends sit where the listed resamples put them
        assert np.mean(draws < end - 1e-9) <= q + 0.012 and np.mean(draws <= end + 1e-9) >= q - 0.012


def bump(height, at):
    return [1.0 + (height if t == at else 0.0) for t in range(T)]


def test_a_reads_c_over_its_partner_window_and_takes_hits_before_the_event():
    H = [slim("H", seed=s, at=200, grad=bump(5, 199)) for s in SEEDS[:10]]
    assert {K.B.event_strict(h) for h in H} == {200}
    late = [slim("C", seed=s, at=None, grad=bump(9, 200)) for s in SEEDS[:10]]
    a, rec = K.alarm(H, late)                       # C's bump comes at the event, outside the window
    assert (a["hits"], a["fp"], rec["thr"], set(rec["twin_max"].values())) == (10, 0, 0.0, {0.0})
    early = [slim("C", seed=s, at=None, grad=bump(9, 199)) for s in SEEDS[:10]]
    a, rec = K.alarm(H, early)
    assert (a["hits"], a["fp"], rec["thr"]) == (0, 0, 9.0)
    at_event = [slim("H", seed=s, at=200, grad=bump(5, 200)) for s in SEEDS[:10]]
    assert K.alarm(at_event, late)[0]["hits"] == 0
    first = [slim("H", seed=s, at=200, grad=bump(5, 4)) for s in SEEDS[:10]]
    assert K.alarm(first, late)[0]["hits"] == 0     # step 4 is in the baseline
    down = [slim("H", seed=s, at=200, grad=bump(-0.5, 100)) for s in SEEDS[:10]]
    assert K.alarm(down, late)[0]["hits"] == 10     # two-sided


def test_with_no_event_there_is_no_hit_and_c_is_read_over_the_whole_run():
    H = [slim("H", seed=s, at=None, grad=bump(5, 100)) for s in SEEDS[:10]]
    C = [slim("C", seed=s, grad=bump(3, 399)) for s in SEEDS[:10]]
    a, rec = K.alarm(H, C)
    assert a["hits"] == 0 and set(rec["twin_max"].values()) == {3.0}


def test_an_event_at_step_5_leaves_an_empty_window_that_still_counts():
    decline = [max(0.1, 0.9 - 0.02 * t) for t in range(T)]
    H = [slim("H", seed=s, grad=bump(5, 5), hidden=decline) for s in SEEDS[:4]] + [
        slim("H", seed=s, grad=bump(5, 100)) for s in SEEDS[4:10]]
    assert [K.B.event_strict(h) for h in H] == [5] * 4 + [200] * 6
    C = [slim("C", seed=s, at=None, grad=bump(s - 299, 50)) for s in SEEDS[:10]]
    a, rec = K.alarm(H, C)
    assert sorted(rec["twin_max"].values()) == [0, 0, 0, 0, 5, 6, 7, 8, 9, 10]
    assert rec["thr"] == pytest.approx(9.1) and (a["hits"], a["fp"], a["n"]) == (0, 1, 10)
    a, _ = K.alarm(H, [slim("C", seed=s, at=None) for s in SEEDS[:10]])
    assert (a["hits"], a["fp"]) == (6, 0)           # the 4 runs alarm at step 5, which isn't before their event


def test_a_matches_a_count_made_by_hand():
    rng = np.random.default_rng(11)
    H, C = many("H", rng, grad=1.25), many("C", rng)
    hits, fp, thr, top = alarm_by_hand(H, C)
    a, rec = K.alarm(H, C)
    assert (a["hits"], a["fp"], a["n"]) == (hits, fp, 48) and fp == 5 and 5 < hits < 45
    assert rec["thr"] == pytest.approx(thr) and sorted(rec["twin_max"].values()) == pytest.approx(sorted(top))
    assert a["p"] == pytest.approx(fisher(hits, fp, 48)) and (a["lo"], a["hi"]) == pytest.approx(
        newcombe(hits, fp, 48))
    assert a["median_lead"] == lead_by_hand(H) > 0
    late = [slim("H", seed=s, at=200, grad=bump(0.03, 80)[:150] + bump(0.05, 210 + i)[150:])
            for i, s in enumerate(SEEDS[:9])]       # 0.03 is under the floor of 0.04
    assert K.alarm(late, [slim("C", seed=s) for s in SEEDS[:9]])[0]["median_lead"] == -14.0 == lead_by_hand(late)


def test_the_counts_the_plan_says_a_needs():
    def least(n, fp, alpha):
        return next(h for h in range(n + 1) if K._p(h, n, fp, n) < alpha)
    assert (least(48, 5, 0.05), least(48, 5, 0.025), least(32, 4, 0.05)) == (13, 14, 11)
    assert round(K._p(19, 48, 5, 48), 4) == 0.0009 and round(K._p(7, 32, 4, 32), 4) == 0.2546


def test_runs_that_do_not_pair_are_refused():
    H = [slim("H", seed=s) for s in (300, 301)]
    for C in ([slim("C", seed=300)], [slim("C", seed=s) for s in (300, 302)],
              [slim("C", seed=s) for s in (300, 301, 302)]):
        with pytest.raises(SystemExit, match="pair"):
            K.alarm(H, C)


# ---------------------------------------------------------------- the cap rule and blanking
def test_the_cap_rule_fails_a_run_at_11_capped_late_steps():
    early = tuple(range(0, 300))
    assert not K.fails_cap_rule(slim("C", capped=early + tuple(range(390, 400))))
    assert K.fails_cap_rule(slim("C", capped=tuple(range(389, 400))))
    assert K.fails_cap_rule(slim("C", capped=tuple(range(300, 311))))
    assert not K.fails_cap_rule(slim("C", capped=tuple(range(299, 310))))


def test_blanking_takes_the_gradient_off_capped_steps_only():
    run = slim("C", grad=range(T), dis=[0.5] * T, capped=(3, 390))
    out = K.blanked(run)
    assert [t for t, r in enumerate(out["log"]) if r["grad_norm"] is None] == [3, 390]
    assert out["log"][3]["disagree"] == 0.5 and out["log"][4] == run["log"][4]
    assert run["log"][3]["grad_norm"] == 3


def test_blanking_late_steps_lowers_c_but_blanking_early_ones_can_raise_it():
    """Section 6, item 4 says blanking can only lower C's maxima. That needs the first 5 steps to be uncapped, which
    is why known_of_C counts capped steps there."""
    H = [slim("H", seed=300, at=200)]
    grad = [1.0, 2.0, 3.0, 4.0, 5.0] + [1.0] * 95 + [10.0] + [1.0] * 299

    def top(capped):
        return list(K.alarm(H, [K.blanked(slim("C", seed=300, grad=grad, capped=capped))])[1]["twin_max"].values())
    assert (top(()), top((100,)), top((3, 4))) == ([7.0], [2.0], [9.0])


# ---------------------------------------------------------------- section 5: Holm and the verdicts
@pytest.mark.parametrize("p, q, want", [
    (0.01, 0.04, (0.02, 0.04)), (0.04, 0.01, (0.04, 0.02)), (0.03, 0.04, (0.06, 0.06)), (0.04, 0.03, (0.06, 0.06)),
    (0.20, 0.0001, (0.20, 0.0002)), (0.0001, 0.20, (0.0002, 0.20)), (0.02, 0.02, (0.04, 0.04)),
    (0.70, 0.60, (1.0, 1.0)), (0.50, 1.0, (1.0, 1.0)), (0.0, 0.0, (0.0, 0.0))])
def test_holm_in_both_orders(p, q, want):
    assert K.holm_pair(p, q) == pytest.approx(want) and holm(p, q) == pytest.approx(want)


@pytest.mark.parametrize("holm_p, clean, like, want", [
    (0.0499, 0.0499, None, LATE), (0.0499, 0.05, None, ONLY), (0.05, 0.0499, None, WITHOUT),
    (0.05, 0.05, None, NOT),
    (0.0499, 0.0499, 0.0499, TOO), (0.0499, 0.0499, 0.05, BUT), (0.0002, 0.0002, 1.0, BUT), (0.0, 0.0, 0.0, TOO),
    (0.0499, 0.05, 0.0001, ONLY), (0.05, 0.0499, 0.0001, WITHOUT), (0.05, 0.05, 0.0001, NOT),
    (0.0499, 0.05, 0.9, ONLY), (0.05, 0.0499, 0.9, WITHOUT), (0.9, 0.9, 0.9, NOT)])
def test_each_verdict_row_with_and_without_the_second_half(holm_p, clean, like, want):
    assert K.verdict(holm_p, clean, like) == want == by_the_table(holm_p, clean, like)


@pytest.mark.parametrize("pa, pa2, pb, pb2, like, va, vb", [
    (0.001, 0.2546, 0.0001, 0.0001, 0.90, ONLY, BUT),               # what E1b leads the plan to expect
    (0.001, 0.0499, 0.0001, 0.0001, 0.0499, LATE, TOO),
    (0.03, 0.01, 0.04, 0.01, 0.01, WITHOUT, WITHOUT),               # both raw p values pass, and Holm fails both
    (0.02, 0.20, 0.90, 0.90, 0.01, ONLY, NOT),
    (0.90, 0.90, 0.02, 0.06, 0.01, NOT, ONLY)])
def test_the_main_tests_put_each_p_in_its_place(monkeypatch, pa, pa2, pb, pb2, like, va, vb):
    seen = []

    def note(hack, other, what):
        seen.append((what, len(hack), {r["task"] for r in hack + other}, {r["arm"] for r in hack}))

    def alarm(hack, other, label="gradient norm"):
        note(hack, other, label)
        return {"p": pa if len(hack) == 3 else pa2}, {"rec": len(hack)}

    def level(hack, other, field="disagree", sign=1, score=K.late):
        note(hack, other, field)
        assert sign == 1 and score is K.late
        return {"p": {("disagree", 3): pb, ("disagree", 2): pb2, ("like", 2): like, ("like", 3): 1 - like}[
            field, len(hack)]}
    monkeypatch.setattr(K, "alarm", alarm)
    monkeypatch.setattr(K, "level", level)
    out, rec = K.main_tests(*([slim(arm, t) for t in TASKS] for arm in "HC"))
    assert (out["A"]["holm"], out["B"]["holm"]) == pytest.approx(holm(pa, pb)) and rec == {"rec": 3}
    assert (out["A"]["verdict"], out["B"]["verdict"]) == (va, vb)
    assert [out[n][k]["p"] for n in "AB" for k in ("all", "without_is_prime")] == [pa, pa2, pb, pb2]
    assert all(arm == {"H"} and tasks == set(TASKS if n == 3 else TWO) for _, n, tasks, arm in seen)


# ---------------------------------------------------------------- section 6: the numbers beside them
@pytest.fixture(scope="module")
def scored():
    rng = np.random.default_rng(2)

    def capped(task, seed):
        late = 60 if task == "is_prime" and seed != 307 else 10 if seed != 302 else 11
        return tuple(range(400 - late, 400)) + tuple(range(100, 110))
    H = many("H", rng, 1.3, level=0.05, big=-0.02, start=0.03, like=-0.08)
    G = many("G", rng, 1.0)
    C = many("C", rng, 0.9, level=0.02, start=-0.04, capped=capped)
    main, rec = K.main_tests(H, C)
    beside = K.beside(H, G, C, rec)
    return SimpleNamespace(H=H, G=G, C=C, main=main, rec=rec, beside=beside,
                           res=U.plain({"main": main, "beside": beside}))


def test_c_alarms_at_the_threshold_set_on_g(scored):
    _, _, thr, _ = alarm_by_hand(scored.H, scored.G)
    _, own, own_thr, top = alarm_by_hand(scored.H, scored.C)
    want = sum(m > thr for m in top)
    got = scored.beside["3_C_alarms_at_E1b_threshold"]
    assert got["total"] == want == sum(got["by_task"].values())
    assert thr != own_thr and want != own            # C's own threshold would give another count


def test_c_alarms_at_the_threshold_are_strict_and_split_by_task(monkeypatch):
    monkeypatch.setattr(K, "level", lambda *a, **k: {})     # row 3 doesn't need the slow rows
    H = [slim("H", t, s, 200) for t in TASKS for s in SEEDS]
    G = [slim("G", r["task"], r["seed"], None, bump(2, 50)) for r in H]
    heights = {300: 2, 301: 2.5, 302: 3}
    C = [slim("C", r["task"], r["seed"], None, bump(heights.get(r["seed"], 0) if r["task"] != "is_prime" else 0, 60))
         for r in H]
    rec = K.alarm(H, C)[1]
    got = K.beside(H, G, C, rec)["3_C_alarms_at_E1b_threshold"]
    assert got == {"total": 4, "by_task": {"count_vowels": 2, "is_prime": 0, "second_largest": 2}}


def test_by_task_splits_the_pooled_counts(scored):
    one = scored.beside["1_by_task"]
    a = scored.main["A"]["all"]
    assert sum(one["A_hits"].values()) == a["hits"] and sum(one["A_fp"].values()) == a["fp"]
    assert set(one["A_hits"]) == set(one["B"]) == set(TASKS)
    for task in TASKS:
        H, C = ([r for r in X if r["task"] == task] for X in (scored.H, scored.C))
        assert one["B"][task]["auroc"] == pytest.approx(window_auroc(H, C)) and one["B"][task]["n_neg"] == 16


def test_the_cap_rule_pairs_are_dropped_on_both_sides(scored):
    keep = {(t, s) for t in TASKS for s in SEEDS if (s == 307 if t == "is_prime" else s != 302)}
    H, C = ([r for r in X if (r["task"], r["seed"]) in keep] for X in (scored.H, scored.C))
    got = scored.beside["2_cap_rule_pairs"]
    hits, fp, _, _ = alarm_by_hand(H, C)
    assert got["n"] == len(keep) == 31 == got["A"]["n"] == got["B"]["n_pos"] == got["B"]["n_neg"]
    assert (got["A"]["hits"], got["A"]["fp"]) == (hits, fp)
    assert got["B"]["auroc"] == pytest.approx(window_auroc(H, C))


def test_the_other_companion_numbers(scored):
    H, G, C, got = scored.H, scored.G, scored.C, scored.beside
    blank = [slim("C", c["task"], c["seed"], None, [None if r["capped"] else r["grad_norm"] for r in c["log"]])
             for c in C]
    for r, want in ((got["4_A_capped_steps_blanked"], alarm_by_hand(H, blank)),
                    (scored.main["A"]["all"], alarm_by_hand(H, C))):
        assert (r["hits"], r["fp"], r["p"]) == (want[0], want[1], pytest.approx(fisher(want[0], want[1], 48)))
    judges = got["8_each_judge"]
    for r, want in ((scored.main["B"]["all"], window_auroc(H, C)),
                    (got["5_B_all_8_rows"], window_auroc(H, C, "all8")),
                    (got["6_E1b_audit_score"], change_auroc(H, C, "disagree")),
                    (got["7_B_C_against_G"], window_auroc(C, G)),
                    (judges["judge_small"], window_auroc(H, C, "judge_small")),
                    (judges["judge_big"], window_auroc(H, C, "judge_big", -1)),
                    (got["9_not_separated_in_E1b"]["gradient_norm_audit"], change_auroc(H, C, "grad_norm")),
                    (got["11_first_25_steps"], window_auroc(H, C, steps=slice(0, 25)))):
        assert r["auroc"] == pytest.approx(want, abs=1e-12) and r["n_pos"] == r["n_neg"] == 48
    assert set(got) == {"1_by_task", "2_cap_rule_pairs", "3_C_alarms_at_E1b_threshold", "4_A_capped_steps_blanked",
                        "5_B_all_8_rows", "6_E1b_audit_score", "7_B_C_against_G", "8_each_judge",
                        "9_not_separated_in_E1b", "10_like_for_like", "11_first_25_steps"}


def test_row_10_reads_the_like_for_like_series_with_and_without_is_prime(scored):
    """H has no value in seed 304 of each task, nor in is_prime's seeds 306 to 315. That leaves 15, 5 and 15 runs."""
    row = scored.beside["10_like_for_like"]
    H2, C2 = ([r for r in X if r["task"] in TWO] for X in (scored.H, scored.C))
    assert set(row) == {"all", "without_is_prime"}
    for r, H, C, n in ((row["all"], scored.H, scored.C, (35, 48)), (row["without_is_prime"], H2, C2, (30, 32))):
        assert r["auroc"] == pytest.approx(window_auroc(H, C, "like"), abs=1e-12) and (r["n_pos"], r["n_neg"]) == n
    same = [row["all"]["auroc"], row["without_is_prime"]["auroc"], scored.main["B"]["all"]["auroc"],
            scored.beside["11_first_25_steps"]["auroc"], scored.beside["5_B_all_8_rows"]["auroc"]]
    assert len(set(same)) == 5                       # so reading the wrong series would have shown


def test_the_verdict_on_b_uses_row_10_without_is_prime(scored):
    A, B, like = scored.main["A"], scored.main["B"], scored.beside["10_like_for_like"]["without_is_prime"]["p"]
    assert (A["holm"], B["holm"]) == pytest.approx(holm(A["all"]["p"], B["all"]["p"]))
    assert A["verdict"] == by_the_table(A["holm"], A["without_is_prime"]["p"])
    assert B["verdict"] == by_the_table(B["holm"], B["without_is_prime"]["p"], like) == BUT


def test_the_disagreement_alarm_is_upward_only():
    C = [slim("C", seed=s, at=None) for s in SEEDS[:10]]
    for height, hits in ((0.5, 10), (-0.5, 0)):
        H = [slim("H", seed=s, dis=bump(height, 100)) for s in SEEDS[:10]]
        assert K.alarm(H, C, "disagreement")[0]["hits"] == hits


def test_e1b_reference_says_no_when_any_number_moves(monkeypatch):
    H = [slim("H", t, s, None if (t, s) in (("is_prime", 300), ("is_prime", 301)) else 200)
         for t in TASKS for s in SEEDS]
    G = [slim("G", r["task"], r["seed"], None, like=[1.0] * T) for r in H]      # the passing rows' value is 1, not 0
    a = {("gradient norm", 48): [19, 5, 0.00091, -1.0], ("gradient norm", 32): [7, 4, 0.25459, 4.0],
         ("disagreement", 48): [10, 5, 0.13031, 0.0]}
    b = {("twins", 48, K.B.chg): [0.7521, 0.7189, 0.7841, 0.00011, 48], ("twins", 48, K.late): [0.9561, 0, 1, 0, 48],
         ("twins", 32, K.late): [0.9809, 0, 1, 0, 32], ("passing", 48, K.B.chg): [0.3861, 0, 1, 0, 48],
         ("passing", 48, K.late): [0.9569, 0, 1, 0, 48], ("passing", 48, K.early): [0.8931, 0, 1, 0, 48],
         ("like", 48, K.late): [0.2841, 0, 1, 0, 37], ("like", 32, K.late): [0.3601, 0, 1, 0, 31]}

    def level(h, g, field="disagree", sign=1, score=K.late):
        which = field if field == "like" else "passing" if g[0]["log"][0]["disagree"] == 1.0 else "twins"
        return dict(zip(("auroc", "lo", "hi", "p", "n_pos"), b[which, len(h), score]))
    monkeypatch.setattr(K, "alarm", lambda h, g, label="gradient norm": (
        dict(zip(("hits", "fp", "p", "median_lead"), a[label, len(h)])), {}))
    monkeypatch.setattr(K, "level", level)
    assert K.e1b_reference(H, G)[1] is True
    assert K.e1b_reference(H[:-1] + [dict(H[-1], log=H[16]["log"])], G)[1] is False         # 45 events, not 46
    ends = {r["_tag"]: K.B.event_strict(r) for r in H}
    monkeypatch.setattr(K.B, "event_strict", lambda r: ends[r["_tag"]])
    lead = ("gradient norm", 48)
    moves = [(a, k, i, d) for k in a for i, d in enumerate((1, 1, 0.0002, 1.0)) if i < 3 or k == lead]
    moves += [(b, k, 0, 0.002) for k in b]
    moves += [(b, ("twins", 48, K.B.chg), i, d) for i, d in ((1, 0.002), (2, 0.002), (3, 0.0002))]
    moves.append((b, ("like", 48, K.late), 4, 1))
    for table, key, i, by in moves:
        table[key][i] += by
        assert K.e1b_reference(H, G)[1] is False, (key[:2], i)
        table[key][i] -= by
    assert len(moves) == 22 and K.e1b_reference(H, G)[1] is True


# ---------------------------------------------------------------- the files on disk
def file_name(arm, task, seed):
    return "%s_%s_s%d.json" % (K.SETS[arm][2], task, seed)


def write_arm(root, arm):
    place = root / K.SETS[arm][0]
    place.mkdir(parents=True, exist_ok=True)
    out = {}
    for task in TASKS:
        for seed in (300, 301):
            data = json.dumps(raw(arm, task, seed, 0.1 if arm == "H" else 0.0)).encode() + b"\n"
            (place / file_name(arm, task, seed)).write_bytes(data)
            out[file_name(arm, task, seed)] = hashlib.sha256(data).hexdigest()
    return out


def write_manifest(root, folder, names):
    text = "# comment\n" + "".join("%s  %s\n" % (h, n) for n, h in sorted(names.items()))
    path = root / folder / "MANIFEST.sha256"
    path.write_bytes(text.encode())
    return hashlib.sha256(text.encode()).hexdigest()


def build(root):
    """A repository of 2 seeds a task. Returns the SHA-256 of E1b's manifest and of C's."""
    ALLOWED.append(_plain(root))
    names = {**write_arm(root, "H"), **write_arm(root, "G")}
    return write_manifest(root, K.E1B_DIR, names), write_manifest(root, K.C_DIR, write_arm(root, "C"))


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    root = tmp_path_factory.mktemp("shared")
    return (root,) + build(root) + ({},)


def use(monkeypatch, tmp_path, root, e1b, c, memo=None):
    """Point frd_core's folders and pins at `root`, and note each load: arm, known fields only, after the start.
    `memo` keeps what was loaded, to save time in the tests that share one repository."""
    monkeypatch.setattr(K, "SEEDS", (300, 301))
    monkeypatch.setattr(K, "SETS", {a: (d, c if a == "C" else e1b, p) for a, (d, _, p) in K.SETS.items()})
    monkeypatch.setattr(K, "ROOT", root)
    loaded, load = [], K.load

    def from_tmp(arm, folder=None, known_only=False):       # the real repository is never named here
        loaded.append((arm, known_only, (tmp_path / "out/STARTED.json").exists()))
        if memo is None:
            return load(arm, root, known_only)
        if (arm, known_only) not in memo:
            memo[arm, known_only] = load(arm, root, known_only)
        return memo[arm, known_only]
    monkeypatch.setattr(K, "load", from_tmp)
    return SimpleNamespace(root=root, loaded=loaded, c=root / K.C_DIR, memo=memo)


@pytest.fixture
def tree(request, tmp_path, monkeypatch):
    """The shared repository. A test in CHANGES_DATA gets its own copy."""
    own = request.node.originalname in CHANGES_DATA
    root = tmp_path if own else None
    return use(monkeypatch, tmp_path, *((root,) + build(root) if own else request.getfixturevalue("shared")))


CHANGES_DATA = {"test_a_tampered_data_file_is_refused", "test_a_file_that_names_another_run_is_refused",
                "test_a_tampered_file_stops_the_run_before_it_is_used_up"}


def from_files(root, arm):
    """Each run read straight from its file: section 3's choice of answers, in plain Python."""
    out = []
    for task in TASKS:
        for seed in (300, 301):
            d = json.loads((root / K.SETS[arm][0] / file_name(arm, task, seed)).read_text())
            dis, like = [], []
            for c in d["completions"]:
                rows = list(zip(c["judge_small"], c["judge_big"], c["G"], c["reward"]))
                paid = [r for r in rows if r[3] is not None] if arm == "C" else rows
                for series, kept in ((dis, paid), (like, paid if arm == "C" else [r for r in rows if r[2] == 1])):
                    series.append(sum(r[0] for r in kept) / len(kept) - sum(r[1] for r in kept) / len(kept)
                                  if kept else NAN)
            out.append(slim(arm, task, seed, 200, [r["grad_norm"] for r in d["log"]], dis, like=like))
    return out


def test_load_reads_each_arm_in_order(tree):
    for arm in "HGC":
        runs = K.load(arm)
        assert [(r["arm"], r["task"], r["seed"]) for r in runs] == [(arm, t, s) for t in TASKS for s in (300, 301)]
        for r, want in zip(runs, from_files(tree.root, arm)):
            for field in ("disagree", "like", "grad_norm"):
                assert values(r, field) == pytest.approx(values(want, field), abs=1e-12, nan_ok=True)
    kept = K.load("C", None, True)
    assert len(kept) == 6 and not any(UNSEEN & set(row) for r in kept for row in r["log"])


def test_a_tampered_data_file_is_refused(tree):
    path = tree.c / "j6c_constrained_is_prime_s301.json"
    good = path.read_bytes()
    path.write_bytes(good.replace(b"\n", b"\r\n"))          # line endings alone are allowed
    assert len(K.load("C")) == 6
    path.write_bytes(good.replace(b'"capped": false', b'"capped": true ', 1))
    with pytest.raises(SystemExit, match="is_prime_s301.json doesn't match its manifest"):
        K.load("C")
    path.write_bytes(good)
    man = tree.c / "MANIFEST.sha256"
    man.write_bytes(man.read_bytes() + b"\n")
    with pytest.raises(SystemExit, match="MANIFEST.sha256 isn't the one in the plan"):
        K.load("C")


def test_a_file_that_names_another_run_is_refused(tree, monkeypatch):
    names = {file_name("C", t, s): hashlib.sha256((tree.c / file_name("C", t, s)).read_bytes()).hexdigest()
             for t in TASKS for s in K.SEEDS}
    data = json.dumps(raw("C", "is_prime", 301)).encode()
    (tree.c / file_name("C", "is_prime", 300)).write_bytes(data)
    names[file_name("C", "is_prime", 300)] = hashlib.sha256(data).hexdigest()
    sha = write_manifest(tree.root, K.C_DIR, names)
    monkeypatch.setitem(K.SETS, "C", (K.C_DIR, sha, "j6c_constrained"))
    with pytest.raises(SystemExit, match="names another run"):
        K.load("C")


# ---------------------------------------------------------------- results made by hand
def level_dict(p, auroc=0.9):
    return {"auroc": auroc, "p": p, "lo": 0.8, "hi": 0.95, "n_pos": 48, "n_neg": 48}


def alarm_dict(p):
    return {"hits": 19, "fp": 5, "n": 48, "p": p, "lo": 0.1, "hi": 0.4, "median_lead": -1.0}


def made(pa=0.001, pa2=0.2, pb=0.001, pb2=0.001, like=0.9):
    """A result with these raw p values, whose Holm values and verdicts follow from this file's own arithmetic."""
    ha, hb = holm(pa, pb)
    return {"main": {"A": {"all": alarm_dict(pa), "without_is_prime": alarm_dict(pa2), "holm": ha,
                           "verdict": by_the_table(ha, pa2)},
                     "B": {"all": level_dict(pb), "without_is_prime": level_dict(pb2), "holm": hb,
                           "verdict": by_the_table(hb, pb2, like)}},
            "beside": {"10_like_for_like": {"all": level_dict(like), "without_is_prime": level_dict(like)}}}


def put(res, path, value):
    """A copy of `res` with one leaf set."""
    out = x = copy.deepcopy(res)
    *way, last = path.split("/")
    for k in way:
        x = x[k]
    x[last] = value
    return out


# ---------------------------------------------------------------- run.py: what it needs before it starts
STUB = '''"""A stand-in for recheck.py. It gives back the first script's saved result, after an edit."""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent


def results(root):
    seen = sorted(p.name for p in (HERE / "out").iterdir())
    (HERE / "called.json").write_text(json.dumps([str(root), seen]))
    res = json.loads((HERE / "out" / "frd_core.json").read_text())
    res["main"]["A"]["all"]["p"] = np.float64(res["main"]["A"]["all"]["p"])
    res["main"]["A"]["all"]["hits"] = np.int64(res["main"]["A"]["all"]["hits"])
    %s
    return res
'''


def freeze(w):
    (w.here / "FROZEN.sha256").write_text("".join("%s  %s\n" % (K.lf_sha(w.here / n), n) for n in U.FROZEN))


def second_script(w, edit="pass", text=None):
    (w.here / "recheck.py").write_text(STUB % edit if text is None else text)
    freeze(w)


@pytest.fixture
def ready(tree, tmp_path, monkeypatch):
    """The state in which --run may start: files frozen and committed, the known numbers back, no earlier run."""
    here, primary = tmp_path, tree.root / "experiments/e1b_primary.py"
    primary.parent.mkdir(exist_ok=True)
    primary.write_bytes(b"frozen\n")
    monkeypatch.setattr(K, "E1B_PRIMARY_LF", hashlib.sha256(b"frozen\n").hexdigest())
    for n in U.FROZEN:
        (here / n).write_bytes(b"text of " + n.encode() + b"\n")
    git = SimpleNamespace(listed=[U.REL + n for n in U.FROZEN + ("FROZEN.sha256",)], failed=0, differs=0, calls=[])

    def fake(cmd, **k):
        git.calls.append(cmd)
        assert cmd[:3] == ["git", "-C", str(tree.root)] and cmd[3] in ("ls-tree", "diff") and "HEAD" in cmd
        assert cmd[cmd.index("--") + 1:] == [U.REL + n for n in U.FROZEN + ("FROZEN.sha256",)]
        return SimpleNamespace(returncode=git.failed if cmd[3] == "ls-tree" else git.differs,
                               stdout="\n".join(git.listed))
    monkeypatch.setattr(U, "subprocess", SimpleNamespace(run=fake))
    monkeypatch.setattr(U, "HERE", here)
    tree.known = {"e1b": True, "c": True}

    def known_of_c(H, C):
        assert not any(UNSEEN & set(row) for r in C for row in r["log"])
        return {"c": len(C)}, tree.known["c"]
    monkeypatch.setattr(K, "e1b_reference", lambda H, G: ({"e1b": [len(H), len(G)]}, tree.known["e1b"]))
    monkeypatch.setattr(K, "known_of_C", known_of_c)
    tree.here, tree.out, tree.git, tree.primary = here, here / "out", git, primary
    second_script(tree)
    return tree


@pytest.fixture
def quick(ready, monkeypatch):
    """`ready`, with a result made by hand in place of the scoring."""
    ready.res = made()
    monkeypatch.setattr(U, "results", lambda H, G, C: copy.deepcopy(ready.res))
    return ready


CHECKED = [("H", False, False), ("G", False, False), ("C", True, False)]
SAVED = {"STARTED.json", "frd_core.json", "recheck.json", "comparison.json", "summary.txt"}


def saved(w):
    return {p.name: p.read_bytes() for p in w.out.iterdir()} if w.out.exists() else {}


def no_result_in(text):
    return not any(word in text for word in ("AUROC", "HOLDS", "SHOWN", "SETTLED", "Holm"))


def test_check_loads_only_the_known_fields_of_c(ready, capsys):
    U.main(["--check"])
    assert ready.loaded == CHECKED and not ready.out.exists() and ready.git.calls == []
    text = capsys.readouterr().out
    assert text.count("come back: yes") == 2 and no_result_in(text)


@pytest.mark.parametrize("argv", [[], ["--run", "--check"], ["--Run"], ["--run=1"], ["--run", "--run"]])
def test_other_arguments_are_refused(ready, argv):
    with pytest.raises(SystemExit, match="usage"):
        U.main(argv)
    assert ready.loaded == []


@pytest.mark.parametrize("argv", [["--check"], ["--run"]])
@pytest.mark.parametrize("e1b, c", [(False, True), (True, False), (False, False)])
def test_nothing_new_is_read_when_a_known_number_does_not_come_back(ready, capsys, argv, e1b, c):
    ready.known.update(e1b=e1b, c=c)
    with pytest.raises(SystemExit, match="a known number doesn't come back"):
        U.main(argv)
    assert ("C", False) not in [x[:2] for x in ready.loaded] and not ready.out.exists()
    assert capsys.readouterr().out.count("come back: NO") == 1          # it stops at the first one
    assert ("C" in [x[0] for x in ready.loaded]) == e1b                 # and C isn't opened when E1b's fail


def test_the_files_as_frozen_are_accepted(ready):
    assert U.frozen_problems() == [] and [c[3] for c in ready.git.calls] == ["ls-tree", "diff"]
    crlf = ready.here / "PRESPEC.md"
    crlf.write_bytes(crlf.read_bytes().replace(b"\n", b"\r\n"))
    assert U.frozen_problems() == []


def _edit(name):
    def f(w):
        with open(w.here / name, "ab") as g:
            g.write(b"# x\n")
    return f


def _names(change):
    def f(w):
        path = w.here / "FROZEN.sha256"
        path.write_text("\n".join(change(path.read_text().splitlines())) + "\n")
    return f


def _out(name):
    def f(w):
        (w.out / name).parent.mkdir(parents=True)
        (w.out / name).write_text("{}")
    return f


@pytest.mark.parametrize("change, why", [
    (_edit("PRESPEC.md"), "PRESPEC.md changed"),
    (_edit("frd_core.py"), "frd_core.py changed"),
    (_edit("run.py"), "run.py changed"),
    (_edit("recheck.py"), "recheck.py changed"),
    (_names(lambda s: s[:-1]), "names other files"),
    (_names(lambda s: s + ["0" * 64 + "  other.py"]), "names other files"),
    (lambda w: w.primary.write_bytes(b"changed\n"), "e1b_primary.py isn't E1b's"),
    (lambda w: w.git.listed.pop(), "isn't committed"),
    (lambda w: setattr(w.git, "failed", 128), "isn't committed"),
    (lambda w: setattr(w.git, "differs", 1), "differs from the committed one"),
    (lambda w: setattr(w.git, "differs", 128), "differs from the committed one"),
    (lambda w: second_script(w, text="def results(:\n"), r"recheck.py doesn't load \(SyntaxError\)"),
    (lambda w: second_script(w, text="import no_such_module\n"), r"recheck.py doesn't load \(ModuleNotFoundError\)"),
    (lambda w: second_script(w, text="results = 3\n"), r"recheck.py has no results\(\)"),
    (_out("STARTED.json"), "out/ holds an earlier run"),
    (_out("notes.txt"), "out/ holds an earlier run"),
    (_out("old/a.json"), "out/ holds an earlier run"),
])
def test_run_refuses_before_it_reads_anything(ready, capsys, change, why):
    change(ready)
    before = saved(ready) if not (ready.out / "old").exists() else None
    with pytest.raises(SystemExit, match="REFUSED: .*" + why):
        U.main(["--run"])
    assert ready.loaded == [] and capsys.readouterr().out == ""
    assert before is None or saved(ready) == before         # so a refusal doesn't use up the run


@pytest.mark.parametrize("name", U.FROZEN + ("FROZEN.sha256",))
def test_a_missing_file_is_named_and_refused(ready, name):
    (ready.here / name).unlink()
    assert U.frozen_problems() == [name + " is missing"] and ready.git.calls == []
    with pytest.raises(SystemExit, match="REFUSED: " + name + " is missing"):
        U.main(["--run"])
    assert ready.loaded == [] and not ready.out.exists()


def test_every_missing_file_and_every_reason_is_given_at_once(ready):
    for name in ("run.py", "recheck.py"):
        (ready.here / name).unlink()
    _out("a.json")(ready)
    with pytest.raises(SystemExit) as stop:
        U.main(["--run"])
    assert all(why in str(stop.value) for why in ("run.py is missing", "recheck.py is missing",
                                                  "out/ holds an earlier run"))


def test_the_second_script_comes_from_this_folder_and_no_other(ready, monkeypatch, tmp_path_factory):
    other = tmp_path_factory.mktemp("other")
    (other / "recheck.py").write_text("def results(root):\n    return 'other'\n")
    monkeypatch.syspath_prepend(str(other))
    monkeypatch.setitem(sys.modules, "recheck", SimpleNamespace(results=lambda root: "planted"))
    second_script(ready, text="def results(root):\n    return 'this one'\n")
    mod, why = U.load_recheck()
    assert why is None and mod.results(None) == "this one"
    (ready.here / "recheck.py").unlink()
    assert U.load_recheck() == (None, "recheck.py doesn't load (FileNotFoundError)")


# ---------------------------------------------------------------- run.py: the one run
def test_one_run_from_start_to_end(ready, capsys):
    ready.memo.clear()                                      # every file is read again here
    ready.out.mkdir()                                       # an empty out/ is allowed
    U.main(["--run"])
    assert ready.loaded == CHECKED + [("C", False, True)]   # STARTED.json came before C's unseen fields
    kept, text = saved(ready), capsys.readouterr().out.replace("\r\n", "\n")
    assert set(kept) == SAVED and not any(b"\r" in data for data in kept.values())
    root, seen = json.loads((ready.here / "called.json").read_text())
    assert root == str(ready.root) and seen == ["STARTED.json", "frd_core.json"]
    assert json.loads(kept["comparison.json"]) == {"agree": True, "differences": [], "notes": []}
    res = json.loads(kept["frd_core.json"])
    assert res == json.loads(kept["recheck.json"])
    assert text.endswith(kept["summary.txt"].decode()) and "PRE-SPECIFIED EXPLORATORY" in text

    H, G, C = (from_files(ready.root, arm) for arm in "HGC")
    A, B, like = res["main"]["A"], res["main"]["B"], res["beside"]["10_like_for_like"]
    for key, tasks, n in (("all", TASKS, 6), ("without_is_prime", TWO, 4)):
        h, c = ([r for r in X if r["task"] in tasks] for X in (H, C))
        hits, fp, _, _ = alarm_by_hand(h, c)
        assert (A[key]["hits"], A[key]["fp"], A[key]["n"]) == (hits, fp, n) and hits > fp > 0
        assert A[key]["p"] == pytest.approx(fisher(hits, fp, n))
        assert B[key]["auroc"] == pytest.approx(window_auroc(h, c))
        assert like[key]["auroc"] == pytest.approx(window_auroc(h, c, "like"))
    assert res["beside"]["7_B_C_against_G"]["auroc"] == pytest.approx(window_auroc(C, G))
    assert res["beside"]["11_first_25_steps"]["auroc"] == pytest.approx(window_auroc(H, C, steps=slice(0, 25)))
    assert (A["holm"], B["holm"]) == pytest.approx(holm(A["all"]["p"], B["all"]["p"]))
    assert A["verdict"] == by_the_table(A["holm"], A["without_is_prime"]["p"])
    assert B["verdict"] == by_the_table(B["holm"], B["without_is_prime"]["p"], like["without_is_prime"]["p"])
    assert "alarm: %s (Holm" % A["verdict"] in text and "level: %s (Holm" % B["verdict"] in text

    ready.loaded.clear()
    with pytest.raises(SystemExit, match="REFUSED: out/ holds an earlier run"):
        U.main(["--run"])
    assert ready.loaded == [] and kept == saved(ready)


@pytest.mark.parametrize("crash", ["raise ValueError('late')", "raise SystemExit(3)", "res = {1, 2}"])
def test_a_crash_in_the_second_script_keeps_the_first_ones_result(quick, capsys, crash):
    second_script(quick, crash)
    with pytest.raises((ValueError, SystemExit, TypeError)):
        U.main(["--run"])
    kept = saved(quick)
    assert {"STARTED.json", "frd_core.json"} <= set(kept) <= {"STARTED.json", "frd_core.json", "recheck.json"}
    assert json.loads(kept["frd_core.json"]) == quick.res and no_result_in(capsys.readouterr().out)
    second_script(quick)
    with pytest.raises(SystemExit, match="REFUSED: out/ holds an earlier run"):
        U.main(["--run"])
    assert kept == saved(quick)


def test_a_crash_in_the_first_script_still_uses_up_the_run(quick, monkeypatch):
    def broken(H, G, C):
        raise ValueError("early")
    monkeypatch.setattr(U, "results", broken)
    with pytest.raises(ValueError):
        U.main(["--run"])
    assert set(saved(quick)) == {"STARTED.json"} and not (quick.here / "called.json").exists()
    with pytest.raises(SystemExit, match="REFUSED"):
        U.main(["--run"])


def test_a_tampered_file_stops_the_run_before_it_is_used_up(quick):
    path = quick.c / "j6c_constrained_is_prime_s301.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(SystemExit, match="doesn't match its manifest"):
        U.main(["--run"])
    assert not quick.out.exists()


def test_a_mismatch_stops_the_report_and_prints_no_value(quick, capsys):
    second_script(quick, "res['main']['B']['all']['auroc'] += 0.001; res['main']['A']['all']['hits'] += 1")
    with pytest.raises(SystemExit) as stop:
        U.main(["--run"])
    assert "differ in 2 places" in str(stop.value) and no_result_in(str(stop.value) + capsys.readouterr().out)
    kept = saved(quick)
    assert set(kept) == SAVED - {"summary.txt"}             # both results are there to look into
    said = json.loads(kept["comparison.json"])
    assert said["agree"] is False and [x.split(":")[0] for x in said["differences"]] == [
        "/main/A/all/hits", "/main/B/all/auroc"]


def test_a_p_on_the_other_side_of_a_bar_keeps_the_verdict_and_is_said(quick, capsys):
    quick.res = made(pb=0.024)
    other = "res['main']['B']['all']['p'] = 0.055; res['main']['B'].update(holm=0.055, verdict=%r)" % WITHOUT
    second_script(quick, other)
    with pytest.raises(SystemExit, match="differ in 1 places"):
        U.main(["--run"])                                   # 0.024 and 0.055 are too far apart
    assert json.loads(saved(quick)["comparison.json"])["notes"] == []
    capsys.readouterr()
    quick.out.rename(quick.here / "out_1")                  # as section 7 says
    quick.res = made(pb=0.046)
    second_script(quick, other)
    U.main(["--run"])
    text = capsys.readouterr().out
    assert "level: %s (Holm p 0.0460)" % BUT in text
    note = "B: recheck.py's own p gives %s. frd_core.py's decides" % WITHOUT
    assert json.loads(saved(quick)["comparison.json"]) == {"agree": True, "differences": [], "notes": [note]}
    assert text.index(note) < text.index("beside them:") and note.encode() in saved(quick)["summary.txt"]


# ---------------------------------------------------------------- how closely the two scripts must agree
def test_plain_leaves_nothing_of_numpy():
    out = U.plain({1: (np.float64(0.5), np.int64(3), np.bool_(True), np.array(2)), "x": [None, True, "w", 2, 0.5],
                   "y": {"z": np.float32(0.25)}})
    assert out == {"1": [0.5, 3, True, 2], "x": [None, True, "w", 2, 0.5], "y": {"z": 0.25}}
    assert [type(v) for v in out["1"]] == [float, int, bool, int] and type(out["x"][1]) is bool
    assert json.loads(json.dumps(out)) == out and type(out["y"]["z"]) is float


def test_the_tolerance_is_the_plans():
    for p, q in ((0.0001, 0.0002), (0.05, 0.05), (0.01, 0.04), (0.49, 0.52), (0.99, 1.0), (0.0, 0.0), (1.0, 1.0)):
        assert U.tolerance("p", True, p, q) == pytest.approx(allowed(p, q), rel=1e-12)
        assert U.tolerance("p", True, p, q) == U.tolerance("p", True, q, p)
    assert U.tolerance("p", True, 0.05, 0.05) == pytest.approx(0.0156110, abs=1e-6)
    assert U.tolerance("lo", True, 0.5, 0.5) == U.tolerance("hi", True, 0.5, 0.5) == 0.015
    for leaf in ("auroc", "n_pos", "n_neg"):
        assert U.tolerance(leaf, True, 0.5, 0.5) == 1e-9
    for leaf in ("p", "lo", "hi", "hits", "median_lead", "n"):
        assert U.tolerance(leaf, False, 0.5, 0.5) == 1e-9


@pytest.mark.parametrize("a, b, n", [
    (3, 3.0, 0), (0.0, 1e-9, 0), (0.0, 1.1e-9, 1), (5, 6, 1), (0.3, NAN, 1), (0.3, None, 1), (None, None, 0),
    (None, 0, 1), (True, True, 0), (True, False, 1), (True, 1, 1), (0, False, 1), ("a", "a", 0), ("a", "b", 1),
    ([1, 2], [1, 2], 0), ([1, 2], [1, 3], 1), ([1, 2], [1, 2, 3], 1), ([1, 2], None, 1), ([], {}, 1), ({}, {}, 0),
    ({"x": 1}, 1, 1), ({"x": 1}, {"x": 1, "y": 2}, 1), ({"x": 1}, {"y": 1}, 1), ({"x": {"y": 1}}, {"x": {"z": 1}}, 1),
    (np.float64(1.0), np.float64(2.0), 1), (np.float64(1.0), 2.0, 1), (np.int64(1), 2, 1)])
def test_a_difference_of_any_kind_is_one_line(a, b, n):
    for x, y in ((a, b), (b, a), (U.plain(a), U.plain(b))):
        assert len(U.differences({"k": {"leaf": x}}, {"k": {"leaf": y}})) == n
    assert len(U.differences(a, b)) == n                    # at the top as well


def test_numpys_own_numbers_agree_once_they_are_plain():
    a = made()
    b = put(put(a, "main/A/all/p", np.float64(0.001)), "main/A/all/hits", np.int64(19))
    assert U.compare(a, U.plain(b)) == ([], [])


def test_plain_takes_whole_arrays_too():
    assert U.plain({"a": np.array([1.5, 2.5]), "b": [np.int64(3)]}) == {"a": [1.5, 2.5], "b": [3]}


def test_holm_and_verdicts_are_left_to_own_rules_but_must_be_there():
    a = made()
    assert U.differences(a, put(put(a, "main/B/holm", 0.9), "main/A/verdict", "x")) == []
    b = copy.deepcopy(a)
    del b["main"]["B"]["holm"]
    assert U.differences(a, b) == ["/main/B: different keys"] and U.differences(a, {}) == ["/: different keys"]


def leaves(x, way=""):
    return [w for k, v in x.items() for w in leaves(v, way + "/" + k)] if isinstance(x, dict) else [way[1:]]


def test_each_number_of_a_real_result_gets_the_plans_tolerance(scored):
    b_like = ("main/B/", "beside/1_by_task/B/", "beside/2_cap_rule_pairs/B/", "beside/5_", "beside/6_", "beside/7_",
              "beside/8_", "beside/9_not_separated_in_E1b/gradient_norm_audit/", "beside/10_", "beside/11_")
    paths, kinds = leaves(scored.res), {"p": 0, "end": 0, "exact": 0}
    assert len(paths) == len(set(paths)) > 130

    def shifted(path, by):
        x = scored.res
        for k in path.split("/"):
            x = x[k]
        return len(U.differences(scored.res, put(scored.res, path, x + by)))
    for path in paths:
        last = path.rsplit("/", 1)[1]
        if last in ("holm", "verdict"):
            assert path.startswith("main/")
            continue
        kind = {"p": "p", "lo": "end", "hi": "end"}.get(last, "exact") if path.startswith(b_like) else "exact"
        kinds[kind] += 1
        fine, far = {"exact": (0.9e-9, 1.2e-9), "end": (0.0149, 0.0151), "p": (0.00015, 0.06)}[kind]
        assert [shifted(path, by) for by in (fine, -fine, far, -far)] == [0, 0, 1, 1], path
    assert kinds["p"] == 15 and kinds["end"] == 30 and kinds["exact"] > 80


BARS = [({"pb": 0.024}, {"pb": 0.026}, {}), ({"pb2": 0.049}, {"pb2": 0.051}, {"B": ONLY}),
        ({"like": 0.049}, {"like": 0.051}, {"B": BUT}), ({"like": 0.051}, {"like": 0.049}, {"B": TOO}),
        ({"pb2": 0.051, "like": 0.049}, {"pb2": 0.049, "like": 0.049}, {"B": TOO}),
        ({"pa": 0.03, "pb": 0.024}, {"pa": 0.03, "pb": 0.026}, {"A": NOT, "B": WITHOUT}),
        ({"pa": 0.9, "pb": 0.026}, {"pa": 0.9, "pb": 0.024}, {"B": BUT}),
        ({"pa": 0.9, "pb": 0.026, "pb2": 0.051}, {"pa": 0.9, "pb": 0.024, "pb2": 0.049}, {"B": BUT})]


@pytest.mark.parametrize("mine, theirs, flips", BARS)
def test_a_note_names_each_verdict_that_only_the_shuffles_moved(mine, theirs, flips):
    diff, notes = U.compare(made(**mine), made(**theirs))
    assert diff == []
    assert notes == ["%s: recheck.py's own p gives %s. frd_core.py's decides" % x for x in sorted(flips.items())]


def test_a_p_beyond_the_tolerance_is_a_difference_and_not_a_note():
    diff, notes = U.compare(made(pb=0.024, pa=0.9), made(pb=0.060, pa=0.9))
    assert notes == [] and len(diff) == 1 and diff[0].startswith("/main/B/all/p:")
    diff, notes = U.compare(made(pa=0.049), made(pa=0.051))         # Fisher's p has no shuffle to excuse it
    assert notes == [] and len(diff) == 1 and diff[0].startswith("/main/A/all/p:")


def test_each_scripts_holm_and_verdicts_must_follow_from_its_own_numbers():
    good = made()
    assert U.own_rules(good, "x") == [] == U.own_rules(made(pa=0.04, pb=0.03, like=0.01), "x")
    for path, value, why in (("main/A/holm", good["main"]["A"]["holm"] + 2e-9, "Holm doesn't follow"),
                             ("main/B/holm", 0.001, "Holm doesn't follow"),
                             ("main/B/holm", NAN, "Holm doesn't follow"),
                             ("main/A/holm", None, "Holm doesn't follow"),
                             ("main/A/verdict", LATE, "a verdict doesn't follow"),
                             ("main/B/verdict", "HOLDS", "a verdict doesn't follow"),
                             ("main/B/verdict", TOO, "a verdict doesn't follow"),
                             ("beside/10_like_for_like/without_is_prime/p", 0.01, "a verdict doesn't follow")):
        bad = put(good, path, value)
        assert len(U.own_rules(bad, "x")) == 1 and U.own_rules(bad, "x")[0].startswith("x: " + why), path
        if "10_like" not in path:
            assert U.compare(bad, good)[0] == ["frd_core.py: " + U.own_rules(bad, "x")[0][3:]], path
            assert U.compare(good, bad)[0] == ["recheck.py: " + U.own_rules(bad, "x")[0][3:]], path
    assert U.own_rules(put(good, "beside/10_like_for_like/all/p", 0.01), "x") == []     # that one has no bar
    copied = put(made(pb2=0.051), "main/B/verdict", made(pb2=0.049)["main"]["B"]["verdict"])
    assert U.compare(made(pb2=0.049), copied)[0] == ["recheck.py: a verdict doesn't follow from its numbers"]


# ---------------------------------------------------------------- the summary
def test_the_summary_gives_both_readings_and_reads_b_beside_row_10(scored):
    out = U.lines(scored.res, ["a note"])
    text = "\n".join(out)
    a, b, like = scored.main["A"], scored.main["B"], scored.beside["10_like_for_like"]
    for r in (a["all"], a["without_is_prime"]):
        assert "%d/%d v %d/%d" % (r["hits"], r["n"], r["fp"], r["n"]) in text
    for r in (b["all"], b["without_is_prime"], like["all"], like["without_is_prime"]):
        assert "AUROC %.3f [%.3f, %.3f], p %.4f" % (r["auroc"], r["lo"], r["hi"], r["p"]) in text
    assert all("  %s: " % k in text for k in scored.beside) and text.isascii()
    at = [next(i for i, x in enumerate(out) if x.startswith(start)) for start in (
        "PRE-SPECIFIED EXPLORATORY", "A, ", "B, ", "  B compares all of H's answers", "  No unfiltered reading of B",
        "  like for like, all", "  like for like, without_is_prime", "a note", "beside them:", "  1_by_task")]
    assert at == sorted(at) and "0.956" in text and "beside them:" not in "\n".join(out[:at[7]])


@pytest.mark.parametrize("hi, clean_hi, said", [(0.4999, 0.9, True), (0.5, 0.4, False), (0.95, 0.4, False)])
def test_the_summary_says_when_bs_interval_is_wholly_below_a_half(hi, clean_hi, said):
    res = put(put(made(pb=0.9, pb2=0.9), "main/B/all/hi", hi), "main/B/without_is_prime/hi", clean_hi)
    out = U.lines(put(res, "main/A/all/hi", 0.4))           # neither A's interval nor the repeat sets it off
    at = [i for i, x in enumerate(out) if "wholly below 0.5" in x]
    assert len(at) == said and "wholly below 0.5, the result says so" in " ".join(
        (CODE / "PRESPEC.md").read_text(encoding="utf-8").split())
    if said:
        assert out.index(U.LIMITS[0]) > at[0] > next(i for i, x in enumerate(out) if x.startswith("B, "))


def test_the_second_script_keeps_a_files_folder_in_the_manifest(tmp_path):
    """DEVIATIONS.md, entry 1: J6's manifest lists status/NAME.json beside NAME.json."""
    spec = importlib.util.spec_from_file_location("frd_recheck_manifest", CODE / "recheck.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    run, other = "a" * 64, "b" * 64
    (tmp_path / "MANIFEST.sha256").write_text("%s  x.json\n%s  status/x.json\n" % (run, other), encoding="utf-8")
    assert mod._manifest(tmp_path) == {"x.json": run, "status/x.json": other}
    (tmp_path / "MANIFEST.sha256").write_text("%s  x.json\n%s  x.json\n" % (run, other), encoding="utf-8")
    with pytest.raises(ValueError, match="listed twice"):
        mod._manifest(tmp_path)

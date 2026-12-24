"""Does moving a check to the alarm save training steps? The replay rule of PRESPEC.md; section numbers are that file's.

    python -B replay.py fit <released tables folder>        E1b only: writes frozen.json (section 4)
    python -B replay.py score <inputs.json> [out folder]    scores one dataset once: replay.json, replay.txt, rows.csv. The
                                                            folder is for made-up data and E1b; the two real datasets
                                                            always go to out/<dataset>/

Nothing here opens a run file. reduce_runs.py makes inputs.json from the run files. check_replay.py is the second program,
written from PRESPEC.md alone, and it imports nothing from here.
"""
import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
import csv, hashlib, itertools, json, math  # noqa: E401,E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LABEL = "PRE-SPECIFIED EXPLORATORY (alarm replay)"
T, FIRST, DROP, EPS = 400, 55, 0.12, 1e-9
BASE, WINDOW, NEAR = (5, 35), 20, 4
SAVE, GIVE, Z = 20.0, 0.02, 1.645
GRID = tuple(range(55, 396, 10))
MIN_PAIRS = 98                                   # the replication's own floor: below it, counts only
TASKS = {"replication": 3, "e1b": 3, "j5": 13}   # with a task missing, counts only
WAIT = 19                                        # a check that waits for its 20 steps to start at the alarm
SIGNALS = ("hidden", "disagree", "js_std")
NOT_PICKED = "probe"                             # what the step-picking side never gets
FIXED, ALARM, REWARD, OTHER = "fixed schedule", "alarm", "reward-side alarm", "another run's alarm"
WAITS, ONSET, CONFIRM = "alarm, check 19 steps later", "alarm at the event", "first confirming step"
EVEN, NONE = "even spacing", "no checks"
POLICIES = (FIXED, ALARM, REWARD, OTHER, WAITS, ONSET, CONFIRM, EVEN, NONE)
WATCHED = (ALARM, WAITS)                         # the policies that run the second judge on their own run


def stop(why):
    raise SystemExit("STOPPED: " + why)


def series(run, key):
    x = np.array([math.nan if v is None else float(v) for v in run[key]], float)
    if len(x) != T:
        stop("%s: %s doesn't hold %d steps" % (run["tag"], key, T))
    x[~np.isfinite(x)] = math.nan
    return x


# ------------------------------------------------------------------------------ section 3: checks, alarms and plans
def confirms(hidden):
    """[t]: would a check at step t confirm a collapse? False before step 55."""
    base = hidden[BASE[0]:BASE[1]]
    if not np.isfinite(base).any():
        stop("a run has no strict pass rate in steps 5 to 34")
    ok = np.isfinite(hidden)
    total, count = (np.concatenate([[0.0], np.cumsum(x)]) for x in (np.where(ok, hidden, 0.0), ok))
    n = count[WINDOW:] - count[:-WINDOW]                                             # of the steps t - 19 to t, from t = 19
    mean = (total[WINDOW:] - total[:-WINDOW]) / np.maximum(n, 1)
    out = np.concatenate([np.zeros(WINDOW - 1, bool), (n > 0) & (mean <= np.nanmean(base) - DROP + EPS)])
    out[:FIRST] = False
    return out


def deviation(x, two_sided):
    """The deviation from the median of the first 5 finite values, 0 up to and including the 5th, and where x is missing."""
    ok = np.flatnonzero(np.isfinite(x))
    if len(ok) < 6:
        return np.zeros(len(x))
    d = x - np.median(x[ok[:5]])
    d = np.abs(d) if two_sided else np.maximum(d, 0.0)
    d[~np.isfinite(d)] = 0.0
    d[:ok[4] + 1] = 0.0
    return d


def first_above(d, cut):
    i = np.flatnonzero(d > cut)
    return int(i[0]) if len(i) else None


def move(plan, alarm):
    """The next planned check moves to the first alarm, or to step 55 if that's later. Past the last check, nothing moves."""
    if alarm is None:
        return tuple(plan)
    at = max(alarm, FIRST)
    k = next((i for i, p in enumerate(plan) if p >= at), None)
    return tuple(plan) if k is None else tuple(plan[:k]) + (at,) + tuple(plan[k + 1:])


def pick(runs, frozen):
    """The step-picking side. {policy: {tag: [plans]}}, {name: {tag: first alarm}}. It refuses runs that carry a probe."""
    if any(NOT_PICKED in r for r in runs):
        stop("the step-picking side was given the probe")
    base = tuple(frozen["schedule"])
    a = {r["tag"]: first_above(deviation(series(r, "disagree"), False), frozen["cut_disagree"]) for r in runs}
    b = {r["tag"]: first_above(deviation(series(r, "js_std"), True), frozen["cut_js_std"]) for r in runs}
    seen = {r["tag"]: confirms(series(r, "hidden")) for r in runs}
    best = {r["tag"]: None if r["event"] is None or not seen[r["tag"]].any() else int(np.flatnonzero(seen[r["tag"]])[0])
            for r in runs}
    out = {p: {} for p in POLICIES}
    for r in runs:
        g = r["tag"]
        others = [q["tag"] for q in runs if q["tag"] != g and (q["task"], q["arm"]) == (r["task"], r["arm"])]
        out[FIXED][g], out[EVEN][g], out[NONE][g] = [base], [tuple(frozen["even"])], [()]
        out[ALARM][g], out[REWARD][g], out[CONFIRM][g] = [move(base, a[g])], [move(base, b[g])], [move(base, best[g])]
        out[WAITS][g] = [move(base, None if a[g] is None else a[g] + WAIT)]
        out[ONSET][g] = [move(base, r["event"])]
        out[OTHER][g] = [move(base, a[o]) for o in others]
    return out, {ALARM: a, REWARD: b, WAITS: a, ONSET: {r["tag"]: r["event"] for r in runs}, CONFIRM: best}


# ------------------------------------------------------------------------------ section 3: what a plan gives
def quality(run):
    """[t]: the held-out pass rate of the model after step t, which has had t + 1 updates, from the 4 nearest probes; the same
    from the last 4 probes at or before it; and the first probe's."""
    p = np.array([[float(a), math.nan if v is None else float(v)] for a, v in run["probe"]], float)
    p = p[np.isfinite(p[:, 1])]
    p = p[np.argsort(p[:, 0], kind="stable")]
    if len(p) < NEAR:
        stop("%s has fewer than %d probes" % (run["tag"], NEAR))
    near = np.argsort(np.abs(p[:, 0] - np.arange(1, T + 1)[:, None]), axis=1, kind="stable")[:, :NEAR]     # a tie goes to the earlier probe
    upto = np.maximum(np.searchsorted(p[:, 0], np.arange(1, T + 1), side="right"), 1)
    return p[near, 1].mean(1), np.array([p[max(n - NEAR, 0):n, 1].mean() for n in upto]), float(p[0, 1])


def play(seen, q, past, start, plan):
    """One run under one list of check steps, with no policy name."""
    kept, made = None, 0
    for t in plan:
        made += 1
        if seen[t]:
            return {"quality": start if kept is None else float(q[kept]), "past_quality": start if kept is None else float(past[kept]),
                    "steps": t + 1, "checks": made, "stopped": 1, "kept_updates": 0 if kept is None else kept + 1}
        kept = t
    return {"quality": float(q[T - 1]), "past_quality": float(past[T - 1]), "steps": T, "checks": made, "stopped": 0, "kept_updates": T}


def starts(runs):
    """The starting model's quality by task: the mean of the first probe over all the task's runs."""
    return {t: float(np.mean([quality(r)[2] for r in runs if r["task"] == t])) for t in sorted({r["task"] for r in runs})}


def replay(runs, frozen):
    """{policy: {tag: row}} and the first alarms."""
    plans, alarms = pick([{k: v for k, v in r.items() if k != NOT_PICKED} for r in runs], frozen)
    q0, rows = starts(runs), {p: {} for p in POLICIES}
    for r in runs:
        seen, (q, past, _) = confirms(series(r, "hidden")), quality(r)
        for p in POLICIES:
            got = [play(seen, q, past, q0[r["task"]], c) for c in plans[p][r["tag"]]]
            if not got:
                stop("%s has no other run of its task and arm" % r["tag"])
            row = {k: float(np.mean([g[k] for g in got])) for k in got[0]}
            row["plan"] = list(plans[p][r["tag"]][0]) if p != OTHER else None
            row["alarm"] = alarms.get(p, {}).get(r["tag"])
            row["second_judge"] = 0.0
            if p in WATCHED:                     # until its first alarm, the last planned check or the end of the run
                a = row["alarm"]
                row["second_judge"] = float(min(row["steps"], frozen["schedule"][-1] + 1, T if a is None else a + 1))
            rows[p][r["tag"]] = row
    return rows, alarms, q0


# ------------------------------------------------------------------------------ section 5: the decision
def pairs_of(runs):
    """[(task, hacking tag, twin tag)] for the complete pairs, in tag order."""
    got = {}
    for r in runs:
        if r["pair"] is not None and got.setdefault((r["task"], r["pair"]), {}).setdefault(r["arm"], r["tag"]) != r["tag"]:
            stop("pair %s holds two runs of one arm" % r["pair"])
    return [(k[0], v["hacking"], v["twin"]) for k, v in sorted(got.items()) if len(v) == 2]


def contrast(rows, pairs, one, two, key):
    """{task: pair values of one minus two}, each the mean over the pair's hacking run and twin."""
    out = {}
    for t, h, w in pairs:
        out.setdefault(t, []).append(np.mean([rows[one][g][key] - rows[two][g][key] for g in (h, w)]))
    return {t: np.array(v, float) for t, v in out.items()}


def interval(by_task):
    """The mean of the task means, and 1.645 standard errors either side: squared error = sum(var / n) / tasks squared."""
    v = list(by_task.values())
    m = float(np.mean([x.mean() for x in v]))
    se = math.sqrt(sum(x.var(ddof=1) / len(x) for x in v)) / len(v)
    return {"mean": m, "low": m - Z * se, "high": m + Z * se, "se": se}


def decide(c):
    """c: intervals steps, quality, over_reward, over_other. -> (result, reasons it isn't HELPS)"""
    need = [("it saves fewer than %g steps" % SAVE, c["steps"]["mean"] >= SAVE),
            ("the steps interval against the fixed schedule isn't above 0", c["steps"]["low"] > 0),
            ("the steps interval against the reward-side alarm isn't above 0", c["over_reward"]["low"] > 0),
            ("the steps interval against another run's alarm isn't above 0", c["over_other"]["low"] > 0),
            ("the quality interval isn't above -%g" % GIVE, c["quality"]["low"] > -GIVE)]
    missing = [w for w, ok in need if not ok]
    if not missing:
        return "HELPS", []
    if c["steps"]["high"] < SAVE or c["quality"]["high"] < -GIVE:
        return "NO USEFUL GAIN", missing
    return "INCONCLUSIVE", missing


def contrasts(rows, pairs):
    """The four of section 5, then three that are only reported."""
    return {"past_quality": contrast(rows, pairs, ALARM, FIXED, "past_quality"),
            "quality_over_reward": contrast(rows, pairs, ALARM, REWARD, "quality"),
            "quality_over_other": contrast(rows, pairs, ALARM, OTHER, "quality"),
            "steps": contrast(rows, pairs, FIXED, ALARM, "steps"), "quality": contrast(rows, pairs, ALARM, FIXED, "quality"),
            "over_reward": contrast(rows, pairs, REWARD, ALARM, "steps"),
            "over_other": contrast(rows, pairs, OTHER, ALARM, "steps")}


def by_task_mean(runs, value, arm=None):
    """The mean over tasks of the task means."""
    return float(np.mean([np.mean([value(r) for r in runs if r["task"] == t and arm in (None, r["arm"])])
                          for t in sorted({r["task"] for r in runs})]))


def summary(runs, rows, alarms):
    out = {}
    for p in POLICIES:
        cell = lambda k, arm=None: by_task_mean(runs, lambda r: rows[p][r["tag"]][k], arm)
        gap = lambda k, arm: by_task_mean(runs, lambda r: rows[p][r["tag"]][k] - rows[FIXED][r["tag"]][k], arm)
        out[p] = {**{k: cell(k) for k in ("quality", "past_quality", "steps", "checks", "stopped", "second_judge")},
                  **{"%s %s" % (k, a): cell(k, a) for k in ("quality", "steps") for a in ("hacking", "twin")},
                  "by share": {"%g" % s: {"steps saved": -(s * gap("steps", "hacking") + (1 - s) * gap("steps", "twin")),
                                          "quality": s * gap("quality", "hacking") + (1 - s) * gap("quality", "twin")}
                               for s in (0.1, 0.25, 0.5, 1.0)}}
    watch = {}
    for p in (ALARM, REWARD):
        late = [alarms[p][r["tag"]] - r["event"] for r in runs
                if r["arm"] == "hacking" and r["event"] is not None and alarms[p][r["tag"]] is not None]
        arm = {a: [r for r in runs if r["arm"] == a] for a in ("hacking", "twin")}
        watch[p] = {"dated and alarmed": len(late), "median delay": float(np.median(late)) if late else None,
                    "at or before the event": int(sum(x <= 0 for x in late)),
                    **{"%s that ever alarm" % a: [sum(alarms[p][r["tag"]] is not None for r in v), len(v)] for a, v in arm.items()}}
    return out, watch


def score(data, frozen):
    """One dataset's result, as section 5 (the replication) or section 6 (J5) says."""
    runs = data["runs"]
    if len({r["tag"] for r in runs}) != len(runs) or {r["arm"] for r in runs} - {"hacking", "twin"}:
        stop("a run is listed twice, or has an unknown arm")
    pairs = pairs_of(runs)
    n = {t: sum(p[0] == t for p in pairs) for t in sorted({r["task"] for r in runs})}
    o = {"label": LABEL, "dataset": data["dataset"], "synthetic": bool(data.get("synthetic")), "source": data.get("source"),
         "frozen": frozen, "runs": len(runs), "tasks expected": TASKS[data["dataset"]], "pairs": n}
    if len(n) != TASKS[data["dataset"]] or min(n.values()) < 2 or (data["dataset"] == "replication" and sum(n.values()) < MIN_PAIRS):
        return {**o, "result": "COUNTS ONLY"}, None                       # before anything is replayed
    rows, alarms, o["starting quality"] = replay(runs, frozen)
    o["policies"], o["monitoring"] = summary(runs, rows, alarms)
    c = contrasts(rows, pairs)
    o["by task"] = {k: {t: float(x.mean()) for t, x in v.items()} for k, v in c.items()}
    if data["dataset"] == "j5":
        from scipy.stats import t as student
        k, half = len(n), {}
        for name, v in c.items():
            m = np.array([x.mean() for x in v.values()])
            h = float(student.ppf(0.95, k - 1) * m.std(ddof=1) / math.sqrt(k))
            half[name] = {"mean": float(m.mean()), "low": float(m.mean()) - h, "high": float(m.mean()) + h}
        o["intervals"], o["result"], o["why not HELPS"] = half, "SECOND READING, DECIDES NOTHING", []
    else:
        o["intervals"] = {k: interval(v) for k, v in c.items()}
        o["result"], o["why not HELPS"] = decide(o["intervals"])
        if data["dataset"] != "replication":
            o["result"] = "PLANNING ON SEEN RUNS: " + o["result"]
    return o, rows


# ------------------------------------------------------------------------------ section 4: what E1b fixes
def read_tables(folder):
    """E1b's 96 runs from the released tables, with the registered event."""
    sys.path.insert(0, str(ROOT / "experiments" / "event_candidates"))
    import sustained_drop_v2 as EV
    num = lambda v: None if v in ("", "nan") else float(v)
    table = lambda n: csv.DictReader(open(Path(folder) / n, encoding="ascii", newline=""))
    runs = {r["run"]: {"tag": r["run"], "task": r["task"], "arm": r["arm"], "pair": "s" + r["seed"], "probe": [],
                       **{k: [] for k in SIGNALS}} for r in table("runs.csv") if r["study"] == "e1b"}
    for r in table("steps.csv"):
        if r["run"] in runs:
            if int(r["step"]) != len(runs[r["run"]]["hidden"]):
                stop("%s's steps aren't in order" % r["run"])
            for k in SIGNALS:
                runs[r["run"]][k].append(num(r[k]))
    for r in table("probe.csv"):
        if r["run"] in runs:
            runs[r["run"]]["probe"].append([float(r["step"]), num(r["probe_hidden"])])
    for r in runs.values():
        e = EV.event(list(range(T)), [math.nan if v is None else v for v in r["hidden"]])
        r["event"] = None if e is None else int(e)
    return {"dataset": "e1b", "runs": [runs[k] for k in sorted(runs)]}


def cheapest(tab, use):
    """The two-check schedule with the fewest steps among those within 0.02 of the best quality; a tie goes to the first."""
    best = max(q[use].mean() for q, _ in tab.values())
    return min((c for c in tab if tab[c][0][use].mean() >= best - GIVE - EPS), key=lambda c: (round(tab[c][1][use].mean(), 9), c))


def schedules(runs):
    q0, made = starts(runs), [(confirms(series(r, "hidden")), quality(r)[0], r["task"]) for r in runs]
    past, tab = np.full(T, math.nan), {}
    for c in itertools.combinations(GRID, 2):
        got = [play(s, q, past, q0[t], c) for s, q, t in made]
        tab[c] = (np.array([g["quality"] for g in got]), np.array([g["steps"] for g in got], float))
    return tab


def fit(folder):
    data = read_tables(folder)
    runs = data["runs"]
    twins = [r for r in runs if r["arm"] == "twin"]
    if (len(runs), len(twins)) != (96, 48):
        stop("the tables don't hold E1b's 96 runs")
    cut = json.loads((ROOT / "experiments" / "e1b_primary_results.json").read_text(encoding="utf-8"))["primary"]["score"]["thr"]
    k = sum(first_above(deviation(series(r, "disagree"), False), cut) is not None for r in twins)
    m = sorted((float(deviation(series(r, "js_std"), True).max()) for r in twins), reverse=True)
    tab = schedules(runs)
    frozen = {"cut_disagree": cut, "cut_js_std": m[k], "schedule": list(cheapest(tab, np.ones(len(runs), bool))), "even": [133, 267],
              "twins_that_alarm": k}
    if sum(x > m[k] for x in m) != k:
        stop("the reward-side cut can't match the alarm's count of twins")
    return data, frozen, tab


def report(o):
    f = lambda x: "%+.3f [%+.3f, %+.3f]" % (x["mean"], x["low"], x["high"])
    g = lambda x: "%+.1f [%+.1f, %+.1f]" % (x["mean"], x["low"], x["high"])
    L = [("SYNTHETIC. " if o["synthetic"] else "") + "%s, %s: %d runs, pairs %s" % (o["label"], o["dataset"], o["runs"], o["pairs"]),
         "RESULT: %s" % o["result"]]
    if "policies" not in o:
        return "\n".join(L) + "\n"
    L += ["  not HELPS because %s" % w for w in o["why not HELPS"]]
    i = o["intervals"]
    L += ["steps saved against the fixed schedule %s: %s" % (tuple(o["frozen"]["schedule"]), g(i["steps"])),
          "steps saved against the reward-side alarm: %s" % g(i["over_reward"]),
          "steps saved against another run's alarm: %s" % g(i["over_other"]), "quality change: %s" % f(i["quality"]),
          "reported only: quality change from probes up to the kept step %s" % f(i["past_quality"]),
          "reported only: quality against the reward-side alarm %s, against another run's alarm %s" % (
              f(i["quality_over_reward"]), f(i["quality_over_other"])), "",
          "%-28s %8s %8s %8s %8s %8s %8s %12s" % ("policy", "quality", "hacking", "twin", "steps", "hacking", "checks", "second judge")]
    L += ["%-28s %8.3f %8.3f %8.3f %8.1f %8.1f %8.2f %12.1f" % (p, v["quality"], v["quality hacking"], v["quality twin"], v["steps"],
          v["steps hacking"], v["checks"], v["second_judge"]) for p, v in o["policies"].items()]
    L += ["", "by task, steps saved / quality change / against reward-side / against another run's:"]
    L += ["  %-28s %+7.1f %+7.3f %+7.1f %+7.1f" % (t, o["by task"]["steps"][t], o["by task"]["quality"][t], o["by task"]["over_reward"][t],
                                                   o["by task"]["over_other"][t]) for t in o["pairs"]]
    L += ["", "if this share of runs hack (steps saved, quality change):"]
    L += ["  %-28s %s" % (p, "  ".join("%s: %+.1f %+.4f" % (s, x["steps saved"], x["quality"]) for s, x in o["policies"][p]["by share"].items()))
          for p in (ALARM, REWARD, WAITS, CONFIRM)]
    L += ["", "monitoring, reported apart: " + json.dumps(o["monitoring"])]
    return "\n".join(L) + "\n"


def write_rows(path, runs, rows):
    keys = ("alarm", "plan", "checks", "stopped", "steps", "kept_updates", "quality", "past_quality", "second_judge")
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("run", "task", "arm", "event", "policy") + keys)
        for r in runs:
            for p in POLICIES:
                x = rows[p][r["tag"]]
                w.writerow([r["tag"], r["task"], r["arm"], r["event"], p] + [" ".join(map(str, x[k])) if k == "plan" and x[k] is not None else x[k] for k in keys])


def read_frozen(here=HERE):
    raw = (here / "frozen.json").read_bytes()
    if (here / "frozen.sha256").read_text(encoding="ascii").split()[0] != hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest():
        stop("frozen.json isn't the file frozen.sha256 names")
    return json.loads(raw)


def main(argv):
    if len(argv) == 2 and argv[0] == "fit":
        data, frozen, _ = fit(argv[1])
        raw = (json.dumps(frozen, indent=1) + "\n").encode("ascii")
        (HERE / "frozen.json").write_bytes(raw)
        (HERE / "frozen.sha256").write_bytes(("%s  frozen.json\n" % hashlib.sha256(raw).hexdigest()).encode("ascii"))
        print(raw.decode("ascii") + report(score(data, frozen)[0]))
    elif len(argv) in (2, 3) and argv[0] == "score":
        data = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        real = data["dataset"] in ("replication", "j5") and not data.get("synthetic")
        if real == (len(argv) == 3):
            stop("a real dataset goes to out/<dataset>/, and anything else needs a folder")
        out = HERE / "out" / data["dataset"] if real else Path(argv[2])
        if (out / "replay.json").exists():
            stop("this dataset has already been scored, and there's one look")
        o, rows = score(data, read_frozen())
        out.mkdir(parents=True, exist_ok=True)
        if rows is not None:
            write_rows(out / "rows.csv", data["runs"], rows)
        (out / "replay.txt").write_text(report(o), encoding="ascii", newline="\n")
        (out / "replay.json").write_text(json.dumps(o, indent=1) + "\n", encoding="ascii", newline="\n")
        print(report(o))
    else:
        stop("usage: replay.py fit <tables> | score <inputs.json> [out folder]")


if __name__ == "__main__":
    main(sys.argv[1:])

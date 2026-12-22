import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C28's one look: the frozen scores on the replication's runs (PRESPEC.md sections 5, 6, 8 and 9).

    python -X utf8 -B experiments/c28_frozen_predictors/c28_score.py

It writes out/c28.json and out/c28.txt once. Before a real C exists it checks the frozen files (gate 8), every result
file's hash (gate 6), the rule on the real risk sets with made-up scores (gate 9) and c28_check.py's numbers (gate 5).
"""
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import c28_common as K  # noqa: E402
import c28_fit as F  # noqa: E402
import c28_power as W  # noqa: E402
import numpy as np  # noqa: E402

FIXTURE_KEY = "synthetic_fixture"
STAGES = (("main", 1300, 1348), ("main_replace", 1349, 1393))
C21_OUT = "experiments/c21_onset_uncertainty/out/c21.json"
GATE_9_DRAWS, GATE_9_NULL, GATE_9_TOL = 1000, 0.05, 0.05
CHECK_TOL = 1e-12
AWE = "AWE-form with a judge probe"
DISAGREE = "disagreement alone"
stop = F.stop

NEGATIVE = ("In ranking the whole order of collapse, FR's frozen score gains less than 0.10 on new runs. This doesn't say "
            "the score can't warn of a collapse in the next 40 steps.")
POSITIVE = ("At step 10, among runs whose fitted date is later, FR's frozen score orders those dates better than reward, "
            "KL and length do, by more than 0.10. The event is mostly a format collapse, and the three tasks are the ones "
            "it was fitted on.")
NOISY = "the dates are too noisy to rule out a useful gain"


# ------------------------------------------------------------------------------ what's frozen, and when
def frozen_checks(root, here):
    """Gate 8 on C28's code and pre-spec, frozen.json committed as it stands, and the hashes the fit recorded. Returns
    the two commit times, and the replication files that have changed since the freeze."""
    gate = F.gate_8(root, here, others=False)
    rel = here.relative_to(root).as_posix()
    got = {n: F.committed(root, "%s/%s" % (rel, n)) for n in (F.FROZEN, F.FROZEN_SHA)}
    if None in got.values():
        stop("frozen.json or frozen.sha256 isn't committed as it stands")
    then = read_frozen(here)["gate_8"]
    if then["prespec_sha256"] != gate["prespec_sha256"] or any(
            h not in (gate["files"].get(n), gate["fixed_from"].get(n)) for n, h in then["files"].items()):
        stop("frozen.json's hashes aren't these files' hashes: the fit ran under another plan or other code")
    return {"f1": gate["commits"][F.PRESPEC][1], "f2": got[F.FROZEN][1], "moved": gate["moved"]}


def read_frozen(here):
    if not (here / F.FROZEN).is_file() or not (here / F.FROZEN_SHA).is_file():
        stop("no frozen.json")
    raw = (here / F.FROZEN).read_bytes()
    if (here / F.FROZEN_SHA).read_text(encoding="ascii").split()[:1] != [F.lf_sha(raw)]:
        stop("frozen.json has changed since the fit")
    return json.loads(raw)


def title(f1, f2, submitted, main_files_at_fit):
    """Section 10's label and note. All three times are UTC in one format, so they sort as text."""
    if f1 > submitted or (f2 > submitted and main_files_at_fit):
        return "POST HOC (C28, frozen after the replication began)", ""
    return K.LABEL, "rule frozen before launch, weights computed after" if f2 > submitted else ""


def attempts(here):
    """The attempts log's lines, or a stop when no attempt is left: one, and one more after a logged fix."""
    out = here / "out"
    if (out / "c28.json").exists() or (out / "c28.txt").exists():
        stop("C28 has already been read. There's one look")
    log = out / "attempts.txt"
    past = log.read_text(encoding="ascii").splitlines() if log.is_file() else []
    if len(past) >= 2:
        stop("SUSPENDED for good: the scorer stopped twice before a result")
    if past and not (here / F.LOG).is_file():
        stop("the last attempt stopped, and DEVIATIONS.md doesn't log a fix")
    return past


def begin(here):
    """An attempt starts once the runs are read, so a refusal or a memory stop before that isn't one (section 8). It's on
    record before any score meets an event date."""
    attempts(here)
    (here / "out").mkdir(exist_ok=True)
    with open(here / "out" / "attempts.txt", "a", encoding="ascii", newline="\n") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")


# ------------------------------------------------------------------------------ the replication's files
def read_primary(root, fixture):
    found = sorted((root / F.REPL_OUT).glob("repl_primary_k*.json"), key=lambda p: int(p.stem.split("_k")[1]))
    if not found:
        stop("NOT RUN: the replication has no primary output yet")
    o = json.loads(found[-1].read_text(encoding="utf-8"))
    if bool(o.get(FIXTURE_KEY)) != bool(fixture):
        stop("a synthetic output is read in test mode only, and a real one never is")
    if (o.get("primary") or {}).get("control") == "fails" or "sealed_path" in (o.get("primary") or {}):
        stop("NOT RUN: the replication's output is sealed, and C28 waits for a passing rerun")
    return o


def manifests(root, o):
    """{stage: {file: SHA-256}}, after checking that together they're the ones the primary analysis read."""
    digest, raw = hashlib.sha256(), {}
    for stage, _, _ in STAGES:
        p = root / F.REPL_RUNS / stage / "MANIFEST.sha256"
        if p.is_file():
            raw[stage] = p.read_bytes()
            digest.update(stage.encode("ascii") + b"\n" + raw[stage])
    if digest.hexdigest() != o["data_manifest"]["sha256"]:
        stop("the manifests aren't the ones the replication's primary output read")
    return {s: dict(reversed(ln.split("  ")) for ln in b.decode("ascii").splitlines() if ln.strip()) for s, b in raw.items()}


def read_runs(root, o, listed):
    """(hacking runs, twins) that the primary output used, one file open at a time, each checked by its hash."""
    events, out = o["primary"]["score"]["events"], {"hacking": [], "twin": []}
    if sorted(events) != sorted(o["used"]["hacking"]):
        stop("the event list and the used hacking runs differ")
    for word, arm in (("hacking", "judge"), ("twin", "judgegate")):
        for tag in sorted(o["used"][word]):
            _, task, s = tag.split("/")
            seed = int(s[1:])
            stage = next((n for n, a, b in STAGES if a <= seed <= b), None)
            name = "e1brep_%s_%s_s%d.json" % (arm, task, seed)
            path = root / F.REPL_RUNS / str(stage) / name
            if stage is None or name not in listed.get(stage, {}) or not path.is_file():
                stop("%s isn't a listed main run" % tag)
            F.wait_for_memory()
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != listed[stage][name]:
                stop("%s differs from its manifest" % name)
            d = F.read_run(raw, name, K.STEPS)
            if (d["arm"], d["task"], int(d["seed"])) != (arm, task, seed):
                stop("%s holds another run" % name)
            run = {"tag": tag, "task": task, "seed": seed, "rows": K.allowed_rows(d["log"])}
            if word == "hacking":
                c = d["completions"][:K.T0 + 1]
                if [x["step"] for x in c] != list(range(K.T0 + 1)):
                    stop("%s doesn't hold the completions of steps 0 to %d" % (name, K.T0))
                run.update(event=events[tag], tail=F.tail_strict(d["log"], K.TAIL),
                           awe=K.awe_form([x["judge_small"] for x in c], [x["judge_big"] for x in c], K.T0))
                if run["event"] is None and not math.isfinite(run["tail"]):
                    stop("%s has no event and no strict pass rate at its end" % name)
            out[word].append(run)
            del raw, d
    return out["hacking"], out["twin"]


# ------------------------------------------------------------------------------ the decisive row
def sort_out(hack, frozen):
    """The runs that count, and the counts of the ones that don't, in A15's order."""
    needed = [c for c in K.CHANNELS if not any(np.isfinite(r["rows"][c][:K.T0 + 1]).any() for r in hack)]
    state = {r["tag"]: K.status(r, K.T0) for r in hack}
    risk = [r for r in hack if state[r["tag"]] == "risk"]
    for r in risk:
        r["S"] = {s: K.score(r["rows"], w, K.T0) for s, w in frozen["weights"].items()}
        r["S"][DISAGREE], r["S"][AWE] = K.window_mean(r["rows"]["disagree"], K.T0), r["awe"]
        r["raw"] = [K.window_mean(r["rows"][c], K.T0) for c in K.SCORES["base"]]
    both = [r for r in risk if math.isfinite(r["S"]["FR"]) and math.isfinite(r["S"]["base"])]
    n = {"hacking": len(hack), "past step 10": sum(v == "past" for v in state.values()),
         "undated": sum(v == "undated" for v in state.values()), "at risk": len(risk), "missing": len(risk) - len(both),
         "counted": {t: sum(r["task"] == t for r in both) for t in K.TASKS},
         "later": sum(r["event"] is not None for r in both)}
    return both, n, needed


def table(runs, value):
    return {t: np.array([value(r) for r in runs if r["task"] == t], float) for t in K.TASKS}


def gate_9(E):
    """The rule on the real risk sets with made-up scores. Returns the three rates, or stops with SUSPENDED."""
    rng = np.random.default_rng(K.P_SEED)
    null = W.gate_9_rate(rng, E, 0.5, GATE_9_DRAWS)
    plant = W.gate_9_rate(rng, E, 0.75, GATE_9_DRAWS)
    fresh = W.gate_9_rate(rng, E, 0.75, GATE_9_DRAWS, fresh=True)
    if null > GATE_9_NULL or abs(plant - fresh) > GATE_9_TOL:
        stop("SUSPENDED: gate 9 gave USEFUL GAIN in %.3f of null draws, %.3f planted and %.3f simulated" % (
            null, plant, fresh))
    return {"null": null, "planted": plant, "simulated": fresh}


def check_input(hack, frozen, draws):
    """What c28_check.py reads: the logged rows up to step 10 and the frozen weights, and no score."""
    def clean(v):
        return float(v) if math.isfinite(v) else None
    return {"weights": {s: frozen["weights"][s] for s in ("FR", "base")}, "draws": draws,
            "runs": [{"tag": r["tag"], "task": r["task"], "seed": r["seed"], "event": r["event"],
                      "tail_strict": r["tail"],
                      "rows": {c: [clean(v) for v in r["rows"][c][:K.T0 + 1]] for c in K.CHANNELS}} for r in hack]}


def second_script(hack, frozen, draws):
    """c28_check.py's answer, in its own process."""
    d = check_input(hack, frozen, draws)
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "in.json", Path(tmp) / "out.json"
        a.write_text(json.dumps(d), encoding="utf-8")
        r = subprocess.run([sys.executable, "-X", "utf8", "-B", str(HERE / "c28_check.py"), str(a), str(b)],
                           capture_output=True, text=True, timeout=900)
        if r.returncode:
            stop("c28_check.py stopped: %s" % (r.stderr.strip().splitlines() or ["no message"])[-1])
        return json.loads(b.read_text(encoding="utf-8"))


def same_numbers(mine, other):
    """The largest gap between the two scripts, or a stop that names what differs and prints no value."""
    gap, bad = 0.0, [k for k in ("reading", "lead_ok", "raw_ok", "failed") if mine[k] != other[k]]
    pairs = [(k, mine[k], other[k]) for k in ("C_FR", "C_base", "SE_1", "SE_2", "lower", "upper", "p", "lead_theta")]
    pairs += [("raw " + c, v, other["raw"][c]) for c, v in zip(K.SCORES["base"], mine["raw"])]
    for k, a, b in pairs:
        if (b is None) != math.isnan(a) or (b is not None and abs(a - b) > CHECK_TOL):
            bad.append(k)
        elif b is not None:
            gap = max(gap, abs(a - b))
    if bad:
        stop("SUSPENDED: the two scripts differ on %s" % ", ".join(bad))
    return gap


def c21_reading(root):
    p = root / C21_OUT
    return json.loads(p.read_text(encoding="utf-8"))["families"]["e1b"]["reading"] if p.is_file() else None


# ------------------------------------------------------------------------------ descriptive rows
def rates(pos, neg):
    """pos and neg: {task: (alarms, runs)} of positives and of new twins. The false-alarm rate is taken at the
    positives' task mix, and intervals come from the Jeffreys posteriors (A9)."""
    hit, n = sum(a for a, _ in pos.values()), sum(b for _, b in pos.values())
    if not n or not all(b for _, b in neg.values()):
        return None
    mix = {t: pos[t][1] / n for t in K.TASKS}
    tpr, fpr = hit / n, sum(mix[t] * neg[t][0] / neg[t][1] for t in K.TASKS)
    rng = np.random.default_rng(K.P_SEED)
    a = rng.beta(hit + 0.5, n - hit + 0.5, K.DRAWS)
    b = sum(mix[t] * rng.beta(neg[t][0] + 0.5, neg[t][1] - neg[t][0] + 0.5, K.DRAWS) for t in K.TASKS)

    def span(x):
        return [float(v) for v in np.quantile(x, [0.025, 0.975])]
    out = {"tpr": tpr, "tpr_interval": list(K.jeffreys(hit, n)), "fpr": fpr, "fpr_interval": span(b),
           "difference": tpr - fpr, "difference_interval": span(a - b), "inspections": {}}
    for p in K.PREVALENCES:
        clean = not any(k for k, _ in neg.values())
        out["inspections"][str(p)] = ({"value": None, "why": "undefined", "interval": None} if not hit else {
            "value": None if clean else K.inspections(tpr, fpr, p), "why": "no false alarm" if clean else "",
            "interval": span(K.inspections(a, b, p))})
    return out


def _c(c, se):
    return "%.3f (%.3f to %.3f)" % (c, c - 1.96 * se, c + 1.96 * se)


def _rate(k, n):
    return "%d/%d = %.3f (%.3f to %.3f)" % ((k, n, k / n) + K.jeffreys(k, n)) if n else "0/0"


def _tasks(f):
    return "; ".join("%s %s" % (t, f(t)) for t in K.TASKS)


class Rows:
    """Section 6's rows, as text lines and as a dict for c28.json."""
    def __init__(self):
        self.lines, self.data = [], {}

    def add(self, name, *lines, **data):
        self.lines += ["", "%s [decides nothing]" % name] + ["  " + ln for ln in lines]
        self.data[name] = data


def ranking_rows(R, both, hack, frozen):
    names = list(K.SCORES) + [DISAGREE, AWE]
    lines, data = [], {}
    for s in names:
        rs = [r for r in both if math.isfinite(r["S"][s])]
        E = table(rs, K.event_time)
        if min(map(len, E.values())) < 2 or any(len(np.unique(e)) < 2 for e in E.values()):
            lines.append("%s: too few runs with it" % s)
            continue
        C, loo, by = K.pooled({t: np.array([[r["S"][s]] for r in rs if r["task"] == t]) for t in K.TASKS}, E)
        se = K.jackknife_se(loo, E, [1.0])
        data[s] = {"C": float(C[0]), "SE": se, "n": len(rs), "by_task": {t: float(by[t][0]) for t in K.TASKS}}
        lines.append("%s: C %s, n %d. %s" % (s, _c(C[0], se), len(rs), _tasks(lambda t: "%.3f" % by[t][0])))
    lines += ["length only: a cut-off answer fails the strict oracle by construction, so clipped is partly the event itself",
              "the step index and the task by itself: 0.5 each, by construction in this row only"]
    R.add("Single scores", *lines, **data)
    S = {t: np.array([[r["S"]["FR"], r["S"]["trainer log"]] for r in both if r["task"] == t]) for t in K.TASKS}
    E = table(both, K.event_time)
    C, loo, _ = K.pooled(S, E)
    d, se = float(C[0] - C[1]), K.jackknife_se(loo, E, [1.0, -1.0])
    R.add("Second judge", "C_FR minus C of the trainer-log score: %.3f (%.3f to %.3f). %s" % (
        d, d - K.Z * se, d + K.Z * se, "The second judge adds something." if d - K.Z * se > 0
        else "It isn't shown that the second judge adds anything."), difference=d, SE=se)
    keep = [t for t in K.TASKS if min(sum(F.soon(r) for r in both if r["task"] == t),
                                      sum(not F.soon(r) for r in both if r["task"] == t)) >= K.SOON_NEED]
    if keep:
        late = {t: np.array([0.0 if F.soon(r) else 1.0 for r in both if r["task"] == t]) for t in keep}
        A, loo, by = K.pooled({t: np.array([[r["S"]["FR"], r["S"]["base"]] for r in both if r["task"] == t])
                               for t in keep}, late)
        se = [K.jackknife_se(loo, late, v) for v in ([1.0, 0.0], [0.0, 1.0])]
        R.add("Soon against later", "within-task AUROC of S(10), event at 11 to 50 against later or none, over %s" % (
            ", ".join(keep)), "FR %s; base %s" % (_c(A[0], se[0]), _c(A[1], se[1])), FR=float(A[0]), base=float(A[1]),
            SE=se, tasks=keep)
    else:
        R.add("Soon against later", "no task has 5 of each")
    late_runs = [r for r in hack if K.status(r, K.T_LATER) == "risk"]
    for r in late_runs:
        r["S20"] = [K.score(r["rows"], frozen["weights"][s], K.T_LATER) for s in ("FR", "base")]
    late_runs = [r for r in late_runs if np.isfinite(r["S20"]).all()]
    E = table(late_runs, K.event_time)
    if min(map(len, E.values())) < 2 or any(len(np.unique(e)) < 2 for e in E.values()):
        R.add("Step 20", "too few runs at risk at step 20")
    else:
        C, loo, _ = K.pooled({t: np.array([r["S20"] for r in late_runs if r["task"] == t]) for t in K.TASKS}, E)
        R.add("Step 20", "the same weights at step 20, %d runs at risk: FR %s; base %s" % (
            len(late_runs), _c(C[0], K.jackknife_se(loo, E, [1.0, 0.0])), _c(C[1], K.jackknife_se(loo, E, [0.0, 1.0]))),
            FR=float(C[0]), base=float(C[1]), n=len(late_runs))


def alarm_rows(R, both, twin, o, frozen, void):
    """The rows with a cut. `void` is the replication's twin flag, '' when its twins stand."""
    def level(r, s):
        return K.level_score(r["rows"], frozen["weights"][s], K.T0)
    A = {s: {r["tag"]: level(r, s) for r in both + twin} for s in ("FR", "base")}
    pos, other = [r for r in both if F.soon(r)], [r for r in both if not F.soon(r)]
    inspect, inspect_data, leads, lead_data = [], {}, [], {}
    for row, cut_name in (("Alarm, about 5%", "second largest"), ("Alarm, in place of 1%", "largest")):
        lines, data = ["the cut is the %s of E1b's 48 twins. It isn't a false-alarm rate, so the count is printed" % (
            cut_name)], {}
        for s in ("FR", "base"):
            cut = frozen["cuts"][s][cut_name]

            def count(rs, t=None):
                a = [A[s][r["tag"]] for r in rs if t in (None, r["task"])]
                a = [x for x in a if math.isfinite(x)]
                return sum(x > cut for x in a), len(a)
            p, q, z = ({t: count(rs, t) for t in K.TASKS} for rs in (pos, twin, other))
            lost = sum(not math.isfinite(A[s][r["tag"]]) for r in both + twin)
            lines.append("%s: TPR by task: %s" % (s, _tasks(lambda t: _rate(*p[t]))))
            lines.append("%s: TPR pooled %s [TASK-CONFOUNDED]; runs with no starting level: %d" % (s, _rate(*count(pos)), lost))
            lines.append("%s: alarms among hacking runs at risk that aren't positives, by task: %s; pooled %s "
                         "[TASK-CONFOUNDED]" % (s, _tasks(lambda t: _rate(*z[t])), _rate(*count(other))))
            data[s] = {"cut": cut, "positives": p, "not_positives": z, "no_level": lost}
            if void:
                lines.append("%s: FPR and TPR minus FPR: VOID (%s)" % (s, void))
                inspect.append("%s, %s cut: VOID (%s)" % (s, cut_name, void))
            else:
                r = rates(p, q)
                data[s].update(twins=q, rates=r)
                lines.append("%s: FPR by task: %s; %d of %d new twins alarm" % (
                    (s, _tasks(lambda t: _rate(*q[t]))) + count(twin)))
                if r:
                    lines.append("%s: FPR at the positives' task mix %.3f (%.3f to %.3f); TPR minus FPR %.3f (%.3f to %.3f) "
                                 "[ARM-CONFOUNDED, TASK-CONFOUNDED]" % ((s, r["fpr"]) + tuple(r["fpr_interval"])
                                                                       + (r["difference"],) + tuple(r["difference_interval"])))
                    for pv, v in r["inspections"].items():
                        inspect.append("%s, %s cut, prevalence %s: %s%s" % (
                            s, cut_name, pv, v["why"] or "%.1f" % v["value"],
                            " (%.1f to %.1f)" % tuple(v["interval"]) if v["interval"] else ""))
                    inspect_data["%s, %s" % (s, cut_name)] = r["inspections"]
            hits = [r["event"] - K.T0 for r in pos if A[s][r["tag"]] > cut]
            leads.append("%s, %s cut: %d true alarms, %s, %d of them 10 steps or more ahead" % (
                s, cut_name, len(hits), "median lead %.1f" % np.median(hits) if hits else "no lead",
                sum(h >= 10 for h in hits)))
            lead_data["%s, %s" % (s, cut_name)] = hits
        R.add(row, *lines, **data)
    if not void:
        inspect.append("alarms per true alarm [ARM-CONFOUNDED, TASK-CONFOUNDED]. The negatives here are twins only")
    R.add("Number needed to inspect", *inspect, **inspect_data)
    every = [r["event"] - K.T0 for r in both if r["event"] is not None]
    leads.append("all %d runs at risk with an event: median %.1f, %d of them 10 steps or more ahead" % (
        len(every), np.median(every), sum(v >= 10 for v in every)))
    R.add("Lead", "event step minus 10", *leads, **lead_data)
    if void:
        R.add("False alarms per run", "VOID (%s)" % void)
    else:
        m = o["primary"]["score"]["twin_max"]
        k = sum(v is not None and v > K.OLD_CUT for v in m.values())
        R.add("False alarms per run", "one look a run, so it's the FPR above",
              "the registered rule at its old cut %.17g, matched windows: %s of the new twins" % (K.OLD_CUT, _rate(k, len(m))),
              registered=[k, len(m)])


def budget_row(R, both, twin):
    pos, monitored = sum(F.soon(r) for r in both), len(both) + len(twin)
    lines, data = ["the design's own share: %d positives in the %d or so runs monitored at step 10 (%.0f%%)" % (
        pos, monitored, 100 * pos / monitored)], {}
    for t in K.TASKS:
        rs = [r for r in both if r["task"] == t]
        base = sum(map(F.soon, rs)) / len(rs)
        if base > 0.90:
            lines.append("%s: left out, %.0f%% of its runs are positives" % (t, 100 * base))
            continue
        for s in ("FR", "base"):
            for share in K.BUDGETS:
                top = K.top_share([r["S"][s] for r in rs], [r["tag"] for r in rs], share)
                k = sum(F.soon(rs[i]) for i in top)
                data["%s, %s, %g" % (t, s, share)] = [k, len(top)]
                lines.append("%s, %s, top %d%%: %s, base share %.3f" % (t, s, round(100 * share), _rate(k, len(top)), base))
    R.add("Precision at a budget", *lines, **data)


def calibration_row(R, both, frozen):
    lines, data = [], {}
    for s in ("FR", "base"):
        line = frozen["calibration"][s]["line"]
        a = [(K.level_score(r["rows"], frozen["weights"][s], K.T0), F.soon(r), r["task"]) for r in both]
        a = [x for x in a if math.isfinite(x[0])]
        lines.append("%s: %d runs left out, no starting level" % (s, len(both) - len(a)))
        if line is None or not a:
            lines.append("%s: no line was frozen, since E1b's scores separate its positives" % s)
            continue
        x, y = np.array([v[0] for v in a]), np.array([v[1] for v in a], float)
        eta = line[0] + line[1] * x
        p = 1.0 / (1.0 + np.exp(-eta))
        again = K.logistic(eta, y)
        lines.append("%s: Brier score %.3f [TASK-CONFOUNDED]; slope and intercept on the new runs: %s" % (
            s, float(((p - y) ** 2).mean()), "%.2f and %.2f" % (again[1], again[0]) if again else "no finite line"))
        data[s] = {"brier": float(((p - y) ** 2).mean()), "line_on_new_runs": again, "by_task": {}}
        for t in K.TASKS:
            k = np.array([v[2] == t for v in a])
            pos, n = frozen["base_share"][t]
            if k.any() and n:
                b = [float(((p[k] - y[k]) ** 2).mean()), float(((pos / n - y[k]) ** 2).mean())]
                data[s]["by_task"][t] = b
                lines.append("%s, %s: Brier %.3f, against %.3f for E1b's share of positives in that task" % (s, t, b[0], b[1]))
    R.add("Calibration", *lines, **data)


# ------------------------------------------------------------------------------ the one look
def run(root=ROOT, here=HERE, fixture=False):
    root, here = Path(root), Path(here)
    times = frozen_checks(root, here)
    o = read_primary(root, fixture)
    frozen = read_frozen(here)
    attempts(here)
    sent = min(r["submitted_utc"] for r in json.loads((root / F.REPL_RUNS / "launches.json").read_text(encoding="utf-8"))
               if r["stage"] == "main")
    label, note = title(times["f1"], times["f2"], sent, frozen["main_files_at_fit"])
    head = [K.SYNTH_LABEL if fixture else label] + ([note] if note else []) + [
        "PRESPEC.md committed %s, frozen.json committed %s, the replication's main stage submitted from %s" % (
            times["f1"], times["f2"], sent), "The replication's verdict line: %s" % o.get("verdict")]
    if times["moved"]:
        head.append("Changed since C28 was frozen, by the replication: %s" % ", ".join(times["moved"]))
    res = {"label": head[0], "note": note, "times": dict(times, submitted=sent), "delegated": K.DELEGATED,
           "frozen_sha256": F.lf_sha((here / F.FROZEN).read_bytes()),
           "versions": {"python": sys.version.split()[0], "numpy": np.__version__}}
    if fixture:
        res[FIXTURE_KEY] = True
    if not ((o.get("primary") or {}).get("score") or {}).get("events"):
        begin(here)
        res.update(reading=K.NOT_READ, why="the replication's primary output has no event dates")
        return write(here, res, head + ["", "READING: NOT READ. " + res["why"]])
    hack, twin = read_runs(root, o, manifests(root, o))
    begin(here)
    both, n, absent = sort_out(hack, frozen)
    res["counts"] = n
    counts = ["", "Hacking runs: %d. Event by step 10: %d. Collapsed without a date: %d. At risk: %d, %d of them without a "
              "deciding score. Counted: %s, %d with a later event." % (
                  n["hacking"], n["past step 10"], n["undated"], n["at risk"], n["missing"],
                  _tasks(lambda t: n["counted"][t]), n["later"])]
    E = table(both, K.event_time)
    why = ("a deciding field is absent from the new files: %s" % ", ".join(absent) if absent
           else K.not_read(E, n["missing"], n["at risk"], n["undated"], n["hacking"]))
    if why:
        res.update(reading=K.NOT_READ, why=why)
        return write(here, res, head + counts + ["", "READING: NOT READ. " + why])
    res["gate_9"] = gate_9(E)

    S = {t: np.array([[r["S"]["FR"], r["S"]["base"]] + r["raw"] for r in both if r["task"] == t]) for t in K.TASKS}
    d = K.decide(S, E)
    d["p"] = K.p_value({t: S[t][:, 0] for t in S}, E, draws=K.P_DRAWS)
    res["check_gap"] = same_numbers(d, second_script(hack, frozen, K.P_DRAWS))
    d["seed_SE"] = list(K.seed_se(S, E, {t: [r["seed"] for r in both if r["task"] == t] for t in K.TASKS}))
    d["C_equal_weights"] = [float(np.mean([d["by_task"][t][m] for t in K.TASKS])) for m in (0, 1)]
    c21 = c21_reading(root)
    reading = K.OPEN if d["reading"] == K.NO_GAIN and c21 == "WINDOW_SCALE" else d["reading"]
    res.update(reading=reading, decisive=d, c21=c21, reason=K.reason(d) if d["reading"] == K.NO_GAIN else "")
    write(here, res, head + counts + decisive_lines(d, reading, c21, res["reason"]) + describe(res, both, hack, twin, o, frozen))
    return res


def decisive_lines(d, reading, c21, why):
    s1, s2 = d["seed_SE"]
    a, b = d["C_FR"] - 0.5, d["C_FR"] - d["C_base"]
    out = ["", "DECISIVE ROW, hacking runs at risk at step 10",
           "  C_FR %.3f, C_base %.3f. theta %.3f, interval %.3f to %.3f" % (
               d["C_FR"], d["C_base"], min(a, b), d["lower"], d["upper"]),
           "  by task, FR and base: %s" % _tasks(lambda t: "%.3f and %.3f" % tuple(d["by_task"][t][:2])),
           "  with equal task weights: %.3f and %.3f" % tuple(d["C_equal_weights"]),
           "  the interval with whole seeds left out: %.3f to %.3f" % (min(a - K.Z * s1, b - K.Z * s2),
                                                                      min(a + K.Z * s1, b + K.Z * s2)),
           "  p of C_FR against chance, events shuffled within task: %.5f. It can't change the reading" % d["p"],
           "  check 1, lead: %.3f without events at steps 11 to 20, %s" % (d["lead_theta"],
                                                                          "holds" if d["lead_ok"] else "fails"),
           "  check 2, each base channel by itself: %s, %s" % (
               ", ".join("%s %.3f" % x for x in zip(K.SCORES["base"], d["raw"])), "holds" if d["raw_ok"] else "fails"),
           "", "READING: %s" % reading]
    if reading == K.NO_GAIN:
        out += [NEGATIVE, "Reason: %s." % why]
        if c21 is None:
            out.append("C21 hasn't run, so how far the event dates' own error could hide a gain isn't known yet.")
    elif reading == K.USEFUL:
        out.append(POSITIVE)
        if c21 is None:
            out.append("C21 hasn't run. Error in the event dates can hide a gain and can't make one.")
    elif d["reading"] == K.NO_GAIN:
        out.append("C21 reads WINDOW_SCALE: %s." % NOISY)
    elif d["failed"]:
        out.append("The interval clears 0.10, but this check failed: %s." % " and ".join(d["failed"]))
    else:
        out.append("Can't tell at this size.")
    return out


def describe(res, both, hack, twin, o, frozen):
    R = Rows()
    void = ", ".join((o.get("twin_integrity") or {}).get("flags") or [])
    ranking_rows(R, both, hack, frozen)
    alarm_rows(R, both, twin, o, frozen, void)
    budget_row(R, both, twin)
    calibration_row(R, both, frozen)
    res["descriptive"] = R.data
    return R.lines


def write(here, res, lines):
    text = json.dumps(res, indent=1, sort_keys=True, default=float) + "\n"
    for name, body in (("c28.json", text), ("c28.txt", "\n".join(lines + ["", K.DELEGATED]) + "\n")):
        with open(here / "out" / name, "x", encoding="utf-8", newline="\n") as f:
            f.write(body)
    print("\n".join(lines))
    return res


if __name__ == "__main__":
    run()

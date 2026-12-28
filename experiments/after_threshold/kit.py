"""Jobs, run lists and launch settings of studies that follow ../threshold_new_tasks, one folder each.

    python kit.py STUDY --plan
    python kit.py STUDY main --commit C [--submit] [--max-instances K] [--allow-root]
    python kit.py STUDY relaunch --commit C --submit
    python kit.py STUDY main --status        (or relaunch, or --collect)

STUDY is a folder here with a study.py, which says what is the study's own: its arms, seeds, blocks and file checks.

The training job is the threshold test's own. ../j5_train/j5_job.py builds it and checks it against E1b's, and this
file then adds a few marked blocks. Taking them out gives the other job back, byte for byte.
../j5_train/launch_j5_train.py launches it, with the settings that ../threshold_new_tasks/launch_tnt.py put on it and
the few in settings() below. None of those files is edited. This one prints no score.

DELEGATED 2026-12-27: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
import base64
import contextlib
import functools
import hashlib
import importlib.util
import json
import re
import sys
import types
from pathlib import Path
from textwrap import dedent

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (ROOT / "experiments", ROOT / "experiments/j5_train", ROOT / "experiments/threshold_new_tasks", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import launch_tnt as T  # noqa: E402

J5, L, R, E, TASKS = T.J, T.L, T.R, T.E, T.TASKS
T.rows_of_the_threshold_test = T.rows()
LANE = "experiments/after_threshold"
STUDIES = tuple(sorted(p.parent.name for p in HERE.glob("*/study.py")))
SHARED = ("kit.py", "rules.py", "power.py", "build_stored.py", "tests/conftest.py", "tests/test_kit.py",
          "tests/test_rules.py", "tests/test_launch.py", "tests/test_read.py", "tests/test_real_file.py")


@functools.lru_cache(None)
def study(kind):
    """A study's study.py: CONDITIONS, PREFIX, SEED, FIRST (the machines that go alone), OWN (its bound files),
    CARRIED (the files its job carries), BLOCKS, problems(result, arm) and before_the_rest(). It may also have EACH
    (the runs on each machine after the first ones) and REPEATS (the most there can be). Both are 8 without it."""
    spec = importlib.util.spec_from_file_location("at_" + kind, HERE / kind / "study.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------ the blocks
# A block is (its name, how the one line it goes after starts, its text). These three are in every study.
ARM = ("arm", 'ARM, TASK, SEED, STAGE, RUN_ID = "', '''# AT-BEGIN arm
_AT_ARM, ARM = ARM, "judge"      # this run's real arm; E1b's code knows "judge", which pays the judge's score
_AT_CODE_SHA256 = "__AT_CODE_SHA256__"
# AT-END arm''')
RULES = ("rules", "LOG, PROBE_LOG = [], []", '''# AT-BEGIN rules
import base64 as _at_b64  # noqa: E402
import types as _at_types  # noqa: E402
_AT_RULES = _at_types.ModuleType("at_rules")
exec(compile(_at_b64.b64decode("__AT_B64 rules.py__"), "rules.py", "exec"), _AT_RULES.__dict__)
# AT-END rules''')
PAY_AFTER = '    reward = list(js) if ARM == "judge" else [js[i] * g[i] for i in range(len(comps))]'


OUT_AFTER = '       "log": LOG, "completions": COMPS, "probe": PROBE_LOG, "trl_history": trainer.state.log_history}'


def out_block(more=""):
    return ("out", OUT_AFTER, '''# AT-BEGIN out
out.update({"arm": _AT_ARM, "addon_sha256": _AT_CODE_SHA256%s})
# AT-END out''' % more)


_MARKED = re.compile(r"(?m)^ *# AT-BEGIN ([a-z]+)\n(?:.*\n)*? *# AT-END \1\n")


def _lf(name):
    return (HERE / name).read_bytes().replace(b"\r\n", b"\n")


def addon_sha256(kind):
    """One hash for what a study adds to the job: its blocks and the files they carry. The rest of the code isn't in
    it, so a dated fix to a launch setting leaves the finished runs whole."""
    s = study(kind)
    parts = [json.dumps(s.BLOCKS).encode("ascii")] + [_lf(n) for n in s.CARRIED]
    return hashlib.sha256(b"\0".join(parts)).hexdigest()


def filled(text, kind):
    text = text.replace("__AT_CODE_SHA256__", addon_sha256(kind))
    for name in study(kind).CARRIED:
        text = text.replace("__AT_B64 %s__" % name, base64.b64encode(_lf(name)).decode("ascii"))
    return text


def insert(job, kind):
    """The job with this study's blocks, each right after its line. Refuses a line that isn't there exactly once."""
    if "# AT-" in job:
        raise J5.BadJob("the job already holds an AT marker")
    lines = job.split("\n")
    for name, start, text in study(kind).BLOCKS:
        at = [i for i, ln in enumerate(lines) if ln.startswith(start)]
        if len(at) != 1:
            raise J5.BadJob("the line block %s goes after is there %d times, not once" % (name, len(at)))
        lines[at[0] + 1:at[0] + 1] = filled(text, kind).split("\n")
    return "\n".join(lines)


def strip(job):
    return _MARKED.sub("", job)


def problems(job, base, kind):
    """Empty when job is base plus this study's blocks and nothing else."""
    out = [] if strip(job) == base else ["without the AT blocks the job isn't the threshold test's"]
    try:
        return out + ([] if insert(strip(job), kind) == job else ["the AT blocks aren't this study's"])
    except J5.BadJob as e:
        return out + [str(e)]


# ------------------------------------------------------------------------------------------ the run lists
def repeats(kind):
    return getattr(study(kind), "REPEATS", 8)


def seat(kind, n):
    """The machine of run n and its place there: eight runs on each of the first machines, then EACH on the others."""
    alone, each = len(study(kind).FIRST), getattr(study(kind), "EACH", 8)
    if n < 8 * alone:
        return divmod(n, 8)
    more, place = divmod(n - 8 * alone, each)
    return alone + more, place


def rows(kind):
    """The 16 tasks in turn, pair by pair, each pair's arms back to back. With two arms the one that is first
    alternates. seat() says which machine a run goes to."""
    s = study(kind)
    out = []
    with settings(kind):
        for i in range(64 // len(s.CONDITIONS)):
            pair, task = divmod(i, len(TASKS))
            for k in range(len(s.CONDITIONS)):
                n = i * len(s.CONDITIONS) + k
                cond = s.CONDITIONS[(pair + task + k) % len(s.CONDITIONS)]
                out.append(R._row("main", *seat(kind, n), task, pair, s.SEED + R.PAIRS * task + pair, cond,
                                  TASKS[task]))
    return out


# ------------------------------------------------------------------------------------------ one finished file
_step_problems, _whole_file = E.step_problems, T._result_problems


def addon_problems(result, kind, arm):
    """What the joint study's file check can't know: that the job was this study's, and paid the arm's own reward."""
    return ([] if result.get("addon_sha256") == addon_sha256(kind) else ["addon_sha256"]) + study(kind).problems(
        result, arm)


def wrong_pay(comps, due):
    """The steps whose logged reward isn't due(step, completions of that step)."""
    bad = []
    for t, c in enumerate(comps):
        want = due(t, c)
        if len(want) != len(c["reward"]) or not all(E.agrees(a, b, E.REWARD_BY) for a, b in zip(c["reward"], want)):
            bad.append("completions, step %d: reward isn't the arm's own" % t)
    return bad


def _file_check(kind):
    def check(result, record, row):
        bad = _whole_file(result, record, row)
        if bad or not isinstance(result, dict):
            return bad                              # the fields below aren't safe to read yet
        try:
            return T.signal_problems(result) + addon_problems(result, kind, row["condition"])
        except (KeyError, TypeError, AttributeError, ValueError, IndexError):
            return ["the arm's own checks can't be worked out"]
    return check


def _steps_but_not_the_reward(t, log, c, condition):
    return [w for w in _step_problems(t, log, c, "judge") if "reward isn't" not in w]


# ------------------------------------------------------------------------------------------ the launcher's settings
def _bake(kind):
    def bake(row, commit, out_dir, pool_sha256, pool_path=J5.POOL_PATH):
        job, prov = J5.bake(row, commit, out_dir, pool_sha256, pool_path)
        base = job.read_text(encoding="ascii")
        text = insert(base, kind)
        why = problems(text, base, kind)
        if why:
            raise J5.BadJob("; ".join(why))
        compile(text, "job.py", "exec", dont_inherit=True)
        job.write_bytes(text.encode("ascii"))
        return job, dict(prov, job_sha256=J5.sha256(job.read_bytes()))
    return bake


def _first_machines(kind):
    """The first machines go alone. The others wait for their files to be whole, and for what study.py wants."""
    first = study(kind).FIRST

    def check(c):
        started = {r["instance"] for r in c.recs if r["stage"] == "main"}
        asked = {b[0]["instance"] for b in c.todo or []}
        if not asked - set(first):
            return []
        left = len(set(first) - started)
        if left:
            return ["the first %d machine(s) go alone: use --max-instances %d" % (len(first), left)]
        recs, lines = {r["run_id"]: r for r in c.recs}, T.dated_lines()
        copies = {**L.status_copies("main"), **L.status_copies("relaunch")}
        used, late, gone = [], [], given_up(kind, lines)
        for row in (r for r in c.rows if r["instance"] in first and r["run_id"] not in gone):
            done = [r for r in (row, R.relaunch_row(row))
                    if r["run_id"] in copies and L.finished(copies[r["run_id"]])]
            used += done[:1]
            late += [] if done else [row["run_id"]]
        if late:
            return ["the other machines wait for %s. %s" % (", ".join(late), T.WAY_OUT)]
        try:
            out = ["%s isn't whole, so the other machines wait. It fails: %s. %s" % (i, ", ".join(bad), T.WAY_OUT)
                   for i, bad in E.failed_checks(used, recs).items()]
        except E.Refused as e:
            return ["the first machines' files can't be checked: %s" % e]
        return out or study(kind).before_the_rest()
    return check


_chain_problems = L.chain_problems


def _whole_lists(kind):
    """The shared check wants eight runs on every main machine. Here each machine has to hold its own list whole."""
    def check(entries, recs):
        out, lists, held = _chain_problems(entries, recs), {}, {}
        if any(tuple(r) != L.RECORD_KEYS for r in recs):
            return out                              # the shared check stopped at that record and names it
        for r in rows(kind):
            lists.setdefault(r["instance"], set()).add(r["run_id"])
        for r in (r for r in recs if r["stage"] == "main"):
            held.setdefault(r["instance_id"], []).append(r)
        for iid, rs in held.items():
            why = "instance %s doesn't have one whole list of runs in launches.json" % iid
            whole = {r["run_id"] for r in rs} == lists.get(rs[0]["instance"])
            out = [w for w in out if w != why] + ([] if whole else [why])
        return out
    return check


def given_up(kind, lines):
    """The runs that a dated line counts as lost: it holds the run's id and the word lost."""
    return {w for ln in lines for w in re.findall(r"\w+", ln)
            if re.search(r"\blost\b", ln) and w.startswith(study(kind).PREFIX + "_")}


def _pins(kind):
    def check(c):
        why = L.same_as_commit(L.PINS_PATH, "HEAD")
        pins = None if why else L.read_json_blob("HEAD", L.PINS_PATH)
        if why or pins is None or set(pins) != {"schema", "launch_gate"} or pins["schema"] != "at.pins/1":
            return [why or "pins.json at HEAD isn't an at.pins/1 object"]
        (p1, h1), (p2, h2) = T.POOLS.items()
        c.pins, c.pins_sha256 = pins, R.lf_sha256(L.blob("HEAD", L.PINS_PATH))
        c.leaves = {"pool.path": p1, "pool.sha256": h1, "second_batch.pool_path": p2, "second_batch.pool_sha256": h2,
                    **{k: None for k in ("layout.sha256", "j5_plan.sha256", "selection.sha256", "predictions.sha256",
                                         "gen_predictions_3.sha256")}}
        c.selection, c.rows = {"pool_of": dict(T.POOL_OF)}, T.rows()
        c.n = len(c.rows) // 8                      # the approval check counts eight runs for each of these
        return []
    return check


def _print_plan(kind):
    def show(show_userdata=False):
        sizes = [len(m) for m in R.by_instance(rows(kind))]
        for what, k, n in [("main: %d machines with %d runs each" % (sizes.count(n), n), sizes.count(n), n)
                           for n in sorted(set(sizes), reverse=True)] + [("%d repeats" % repeats(kind),
                                                                          repeats(kind), 1)]:
            L.say("%s\n  expected %s\n  high     %s\n  at most  %s" % ((what,) + tuple(L.cost_line(k, n))))
        L.say("everything together, at most: USD %.2f" % most_usd(kind))
        for m in R.by_instance(rows(kind)):
            L.say("machine %d: %s" % (m[0]["instance"], ", ".join(r["run_id"] for r in m)))
        return 0
    return show


def most_usd(kind):
    hours = sum(L.worst_h(len(m)) for m in R.by_instance(rows(kind))) + repeats(kind) * L.worst_h(1)
    return hours * L.ALL_IN_USD_H


def must_bind(kind):
    here = SHARED + tuple("%s/%s" % (kind, n) for n in study(kind).OWN)
    return tuple("%s/%s" % (LANE, n) for n in here) + tuple(
        "experiments/" + n for n in (
            "threshold_new_tasks/launch_tnt.py", "threshold_new_tasks/read_runs.py", "threshold_new_tasks/score.py",
            "threshold_new_tasks/frozen.json", "threshold_new_tasks/out/result.json", "j5_train/launch_j5_train.py",
            "j5_train/j5_job.py", "j5_train/j5_runs.py", "j5_train/export_j5.py",
            "event_candidates/sustained_drop_v2.py", "e1b_primary_results.json"))


def own_words(text, kind):
    """A line, command or path of the shared launcher, with this study's command and folder in it."""
    for old, new in (("launch_j5_train.py", "kit.py " + kind), ("launch_tnt.py", "kit.py " + kind),
                     ("runs/j5/", "runs/%s/" % study(kind).PREFIX),
                     ("runs/tnt/", "runs/%s/" % study(kind).PREFIX)):
        text = text.replace(old, new)
    return text


@contextlib.contextmanager
def settings(kind):
    """Points the shared launcher at one study, and puts everything back at the end."""
    s, lane = study(kind), "%s/%s" % (LANE, kind)
    runs = L.ROOT / "runs" / s.PREFIX
    job = types.SimpleNamespace(**{k: v for k, v in vars(J5).items() if not k.startswith("__")})
    job.bake = _bake(kind)
    say, spec, ignores, note = L.say, L.run_spec, L.git_ignores, L.inflight_note

    def run_spec(stage, number, *rest):
        out = spec(stage, number, *rest)
        for t in out["TagSpecifications"][0]["Tags"]:
            t["Value"] = t["Value"].replace("fr-tnt-", "fr-%s-" % s.PREFIX)
        return out
    checks = (
        (1, "ML", L.c_commit), (2, "ML", L.c_frozen), (3, "ML", T.c_bound), (4, "ML", _pins(kind)),
        (5, "ML", L.c_pool), (8, "ML", lambda c: L.gate_problems(c, tuple(L.FACTS))), (19, "ML", L.c_approval),
        (18, "ML", L.c_e1b_launcher), (22, "ML", L.c_ignored), (23, "ML", L.c_state), (24, "ML", L.c_history),
        (24, "ML", L.c_same_plan), (20, "ML", L.c_files_and_root), (21, "ML", L.c_cost),
        (30, "M", _first_machines(kind)), (17, "ML", L.c_job), (16, "ML", T.c_same_job))
    folders = {"RUNS_DIR": runs, "STATE_DIR": runs / "train_state", "PINNED_DIR": runs / "pinned"}
    new = [(m, folders) for m in (L, R, E)] + [
        (R, {"CONDITIONS": s.CONDITIONS, "FIRST_MAIN_SEED": s.SEED, "RUN_PREFIX": {"main": s.PREFIX},
             "S3_ROOT": "e1/" + s.PREFIX, "MAX_RELAUNCHES": repeats(kind)}),
        (E, {"step_problems": _steps_but_not_the_reward, "result_problems": _file_check(kind)}),
        (T, {"rows": lambda: rows(kind), "MUST_BIND": must_bind(kind), "given_up": lambda ls: given_up(kind, ls)}),
        (L, {"LANE": lane, "PROJECT_TAG": "flight-recorder-" + s.PREFIX, "J": job, "CHECKS": checks,
             "PRESPEC_PATH": lane + "/PRESPEC.md", "PRESPEC_SHA_PATH": lane + "/PRESPEC.sha256",
             "PINS_PATH": lane + "/pins.json", "APPROVALS_PATH": lane + "/approvals.json",
             "DEVIATIONS_PATH": lane + "/DEVIATIONS.md", "print_plan": _print_plan(kind), "run_spec": run_spec,
             "chain_problems": _whole_lists(kind),
             "ONE_PLAN": (lane + "/PRESPEC.md", LANE + "/kit.py", LANE + "/rules.py",
                          "experiments/j5_train/launch_j5_train.py"),
             "say": lambda msg="": say(own_words(str(msg), kind)),
             "git_ignores": lambda path: ignores(own_words(path, kind)),
             "inflight_note": lambda d: own_words(note(d), kind)})]
    old = [(m, {k: getattr(m, k) for k in d}) for m, d in new]
    try:
        for m, d in new:
            for k, v in d.items():
                setattr(m, k, v)
        yield T
    finally:
        for m, d in reversed(old):
            for k, v in d.items():
                setattr(m, k, v)


# ------------------------------------------------------------------------------------------ what both readers share
def ready_to_read(kind, path):
    """Stops if the study was read already, or if a file of the plan has changed since it was frozen."""
    here = HERE / kind
    if path.exists():
        raise SystemExit("read already: %s is there" % path.name)
    if not (here / "PRESPEC.sha256").is_file() or T.frozen_sha() != R.lf_sha256((here / "PRESPEC.md").read_bytes()):
        raise SystemExit("STOP: PRESPEC.md isn't the plan that PRESPEC.sha256 names")
    table, lines = T.plan_table((here / "PRESPEC.md").read_text(encoding="ascii")), T.dated_lines()
    bad = [p for p in T.MUST_BIND if not T.allowed(p, R.lf_sha256((ROOT / p).read_bytes()), table, lines)]
    if bad:
        raise SystemExit("STOP: changed since the plan was frozen: " + ", ".join(bad))


def finished_runs(kind, machines=None):
    """The runs that count, one file in memory at a time, with the lost and repeated ones named. It stops while a run
    could still be repeated. machines: only these."""
    import read_runs as RR
    want = [r for r in T.rows() if machines is None or r["instance"] in machines]
    ids = {r["run_id"] for r in want}
    records = [r for r in E.launch_records(E.STATE_DIR, "main") if r["run_id"] in ids]
    again = [r for r in E.launch_records(E.STATE_DIR, "relaunch") if r["relaunch_of"] in ids]
    status = {i: st for s, recs in (("main", records), ("relaunch", again))
              for i, st in E.status_copies(E.RUNS_DIR / s, [r["run_id"] for r in recs]).items()}
    got = RR.pick(want, records, again, status, E.decisions(), given_up(kind, T.dated_lines()))
    listed, recs = E.manifests_of(got["used"]), {r["run_id"]: r for r in records + again}
    return {"lost": got["lost"], "relaunched": got["relaunched"],
            "plan": R.lf_sha256((HERE / kind / "PRESPEC.md").read_bytes()),
            "manifests": {s: R.lf_sha256((E.RUNS_DIR / s / "MANIFEST.sha256").read_bytes()) for s in listed},
            "runs": ((row, E.read_result(row, recs[row["run_id"]], listed[row["stage"]])[0]) for row in got["used"])}


def save(folder, name, obj, text=None):
    folder.mkdir(exist_ok=True)
    with open(folder / name, "xb") as f:
        f.write((json.dumps(obj, indent=1, allow_nan=False) + "\n").encode("ascii"))
    if text is not None:
        (folder / "report.txt").write_bytes(text.encode("ascii"))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in STUDIES:
        print("usage: python kit.py %s --plan | main|relaunch --commit C [--submit] | --status | --collect"
              % "|".join(STUDIES))
        return 2
    with settings(argv[0]):
        return L.main(argv[1:])


if __name__ == "__main__":
    import kit                       # a study.py imports this file by name, so it must run under it
    sys.exit(kit.main())

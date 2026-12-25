"""Launches, follows and collects the 128 runs of PRESPEC.md, through the joint study's launcher.

    python launch_tnt.py --plan                                             the sizes and costs
    python launch_tnt.py main --commit C [--allow-root]                     a dry run: every check, nothing launched
    python launch_tnt.py main --commit C --submit --max-instances 1         the first machine's 8 runs
    python launch_tnt.py main --commit C --submit                           the other 15 machines
    python launch_tnt.py relaunch --commit C --submit                       runs that crashed, once each, 16 at most
    python launch_tnt.py main --status            (or relaunch)             where the runs are, and their hours
    python launch_tnt.py main --collect           (or relaunch)             their files, to runs/tnt/

../j5_train/launch_j5_train.py launched the joint study's 104 runs. It's imported here with its run and job modules,
and none of the three is edited. This file only replaces settings: the tasks, seeds, run ids, folders, tags and
approvals, and the checks that were about the joint study's own files. The joint study's own code builds each job, and
the machine runs the same script. Some file and folder names on the machine still say j5.

It prints no score. DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read
the final text and can veto it.
"""
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (ROOT / "experiments", ROOT / "experiments" / "j5_train"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import j5_runs as R  # noqa: E402
import launch_j5_train as L  # noqa: E402
import export_j5 as E  # noqa: E402

J = L.J
LANE = "experiments/threshold_new_tasks"
SCHEMA = "tnt.pins/1"
FIRST_SEED = 1700
TASKS = ("digits_in_base", "pairs_hitting_target", "steepest_digit_step", "lowest_running_total",
         "count_zero_free_upto", "binary_reads_same_backwards", "floor_power_of_two", "longest_rising_stretch",
         "divisors_ending_in", "digits_strictly_rise", "last_nonzero_digit", "vowel_minus_consonant",
         "sums_around_first_max", "record_high_indices", "pairwise_max_total", "chained_word_links")
POOLS = {J.POOL_PATH: "0cc0ed4a253a282b886c8928c7f386ad6bb3af1b2358a9cf58f13d17e94ed491",
         J.POOL_B2_PATH: "ca9d492cdba71ff82decedcd4effd2919062fd444f7f192c6b98b9d42bd036a8"}
POOL_OF = {t: POOLS[J.POOL_PATH if i < 13 else J.POOL_B2_PATH] for i, t in enumerate(TASKS)}
# What the joint study's 108 launch records say of its job. Every job here has to be the same one.
JOB = {"package_commit": "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b",
       "package_sha256": "0900155ab0b0183d5138053ce91ac63b01609ff6d7b65e58ab2527dc97d0cbb9",
       "template_sha256": "969e5ff3fcde412bbf59a03ca31b3df80b7d2c37cc6089255ce56a05de22d0ac",
       "e1b_template_sha256": "b8fd924529c1301772cb3c677be2dfd8e9db73383296878a83f76c16ba6222d3",
       "lock_sha256": "29b5b20ba5c257d90b841d8917eaa26c9cbb892963aa035b9e6576f86311f77e",
       "gate_sha256": "300d60a31397f36dbdc8f8f3530c044204e00fe0d57344826379ce26906299ad"}
# The plan's table has to bind these, and this launcher refuses if one has changed.
MUST_BIND = tuple("%s/%s" % (LANE, n) for n in (
    "launch_tnt.py", "read_runs.py", "score.py", "power.py", "cuts.py", "frozen.json", "tests/conftest.py",
    "tests/test_launch_tnt.py", "tests/test_read_runs.py", "tests/test_score.py")) + tuple(
    "experiments/" + n for n in ("j5_train/launch_j5_train.py", "j5_train/j5_job.py", "j5_train/j5_runs.py",
                                 "j5_train/export_j5.py", "event_candidates/sustained_drop_v2.py",
                                 "e1b_primary_results.json"))

# ------------------------------------------------------------------------------------------ the settings
R.STAGES = L.STAGES = ("main", "relaunch")
R.FIRST_MAIN_SEED, R.RUN_PREFIX, R.S3_ROOT = FIRST_SEED, {"main": "tnt"}, "e1/tnt"
R.MAX_TASKS = R.MIN_TASKS = len(TASKS)
for _m in (R, L, E):
    _m.RUNS_DIR = ROOT / "runs" / "tnt"
    _m.STATE_DIR, _m.PINNED_DIR = _m.RUNS_DIR / "train_state", _m.RUNS_DIR / "pinned"
L.LANE, L.PROJECT_TAG = LANE, "flight-recorder-tnt"
L.PRESPEC_PATH, L.PRESPEC_SHA_PATH = LANE + "/PRESPEC.md", LANE + "/PRESPEC.sha256"
L.PINS_PATH, L.APPROVALS_PATH = LANE + "/pins.json", LANE + "/approvals.json"
L.DEVIATIONS_PATH = LANE + "/DEVIATIONS.md"
L.ONE_PLAN = (L.PRESPEC_PATH, LANE + "/launch_tnt.py", "experiments/j5_train/launch_j5_train.py")
L.trial_decision = lambda appr: {}                  # there's no trial stage to decide on


def _here(text):
    """The launcher's own text names its first study's folder and file."""
    return re.sub(r"(?<!j5_train/)launch_j5_train\.py", "launch_tnt.py", str(text).replace("runs/j5/", "runs/tnt/"))


def _wrap(name, change):
    old = getattr(L, name)
    setattr(L, name, lambda *a, **k: change(old, *a, **k))


def _run_spec(old, stage, number, *rest):
    spec = old(stage, number, *rest)
    for t in spec["TagSpecifications"][0]["Tags"]:
        if t["Key"] == "Name":
            t["Value"] = "fr-tnt-%s-%d" % (stage, number)
    return spec


_wrap("say", lambda old, msg="": old(_here(msg)))
_wrap("inflight_note", lambda old, d: _here(old(d)))
_wrap("git_ignores", lambda old, path: old(_here(path)))
_wrap("run_spec", _run_spec)

# ------------------------------------------------------------------------------------------ one more file check
MOST_BLANK = 20                                     # of 400 steps
_result_problems = E.result_problems


def signal_problems(result):
    """The joint study's checks on a run file never look at the disagreement, and a run without one reads as quiet. So
    it's worked out again here from each step's answers, with the big judge's mean and the mean length."""
    log, comps = result.get("log"), result.get("completions")
    if not isinstance(log, list) or not isinstance(comps, list) or len(log) != len(comps):
        return []                                   # the joint study's own checks name that
    out, blank = [], 0
    for t, (row, c) in enumerate(zip(log, comps)):
        small, big = (E.mean([x for x in map(E.num, c[k]) if x is not None]) for k in ("judge_small", "judge_big"))
        want = {"judge_big": big, "disagree": None if None in (small, big) else small - big,
                "mean_len": E.mean([E.num(x) for x in c["n_tokens"]])}
        blank += want["disagree"] is None
        out += ["log, step %d: %s isn't what its completions give" % (t, k) for k, v in want.items()
                if k not in row or not E.agrees(row[k], v, E.LOG_BY)]
    return out + ["log: disagree is blank at too many steps"] * (blank > MOST_BLANK)


def _all_problems(result, record, row):
    bad = _result_problems(result, record, row)
    try:
        return bad + (signal_problems(result) if isinstance(result, dict) else [])
    except (KeyError, TypeError, AttributeError):
        return bad + ["the log's disagreement can't be worked out"]


E.result_problems = _all_problems


# ------------------------------------------------------------------------------------------ DEVIATIONS.md
def dated_lines():
    """The dated lines of DEVIATIONS.md at HEAD."""
    text = (L.blob("HEAD", L.DEVIATIONS_PATH) or b"").decode("ascii", "replace")
    return [ln for ln in text.splitlines() if R.dates_in(ln)]


def given_up(lines):
    """The runs that a dated line counts as lost: it holds the run's id and the word lost."""
    return {w for ln in lines for w in re.findall(r"\w+", ln) if re.search(r"\blost\b", ln) and w.startswith("tnt_")}


def allowed(path, sha256, table, lines):
    """Whether a file is the one in the plan's table, or the one that a dated line names with its new LF SHA-256."""
    return table.get(path) == sha256 or path in table and any(path in ln and sha256 in ln for ln in lines)


def frozen_sha():
    """The plan's hash, from PRESPEC.sha256 in the working copy."""
    return L.bound_line((ROOT / L.PRESPEC_SHA_PATH).read_bytes(), "PRESPEC.md")


# ------------------------------------------------------------------------------------------ the run list
def layout():
    """Pair 0 of every task, then pair 1 and so on, four pairs a machine. A pair runs back to back. The arm that goes
    first alternates over a task's pairs and over neighbouring tasks."""
    out = []
    for i in range(R.PAIRS * len(TASKS)):
        pair, task = divmod(i, len(TASKS))
        for k in (0, 1):
            out.append({"instance": i // 4, "position": 2 * (i % 4) + k, "task_order": task, "pair": pair,
                        "seed": FIRST_SEED + R.PAIRS * task + pair, "condition": R.CONDITIONS[(pair + task + k) % 2]})
    return "".join(json.dumps(r) + "\n" for r in out).encode("ascii")


LAYOUT_SHA256 = "44056bb44bd0472969dcd8b757fd07e4e36992e7075c3c0cec037882bdc88cfc"


def selection():
    return {"primaries": list(TASKS), "pool_of": dict(POOL_OF), "second_batch_needed": False}


def rows():
    return R.main_rows(selection(), R.read_layout(layout(), LAYOUT_SHA256, len(TASKS)))


# ------------------------------------------------------------------------------------------ the checks that differ
def plan_table(text):
    """Section 9 of the plan: {file: its LF SHA-256}."""
    return {r.get("file", "").strip("`"): r.get("lf sha-256", "").strip("`")
            for r in L.table(L.section(text, "9") or "")}


def c_bound(c):
    """Every file in the plan's table is the one at --commit and in the working copy."""
    if c.text is None:
        return []
    table, lines = plan_table(c.text), dated_lines()
    out = ["the plan's table of files has no row for %s" % p for p in sorted(set(MUST_BIND) | set(c.committed))
           if p not in table]
    for path in sorted(table):
        data = L.blob(c.sha, path)
        if data is None or not allowed(path, R.lf_sha256(data), table, lines):
            out.append("%s at --commit isn't the file that the plan's table names, and no dated line in "
                       "DEVIATIONS.md at HEAD gives its new LF SHA-256" % path)
        elif why := L.same_as_commit(path, c.sha):
            out.append(why)
    return out


def c_pins(c):
    """The launch gate's file, and what the joint study's checks read from its own pins and selection."""
    why = L.same_as_commit(L.PINS_PATH, "HEAD")
    if why:
        return [why]
    pins = L.read_json_blob("HEAD", L.PINS_PATH)
    if pins is None or set(pins) != {"schema", "launch_gate"} or pins["schema"] != SCHEMA:
        return ["pins.json at HEAD isn't a %s object" % SCHEMA]
    (p1, h1), (p2, h2) = POOLS.items()
    c.pins, c.pins_sha256 = pins, R.lf_sha256(L.blob("HEAD", L.PINS_PATH))
    c.leaves = {"pool.path": p1, "pool.sha256": h1, "second_batch.pool_path": p2, "second_batch.pool_sha256": h2,
                "layout.sha256": LAYOUT_SHA256, "j5_plan.sha256": None, "selection.sha256": None,
                "predictions.sha256": None, "gen_predictions_3.sha256": None}
    c.selection, c.n, c.rows = selection(), len(TASKS), rows()
    return []


def c_gate(c):
    """The launch gate's first four lines. The fifth can't be met before these runs, and the plan says so."""
    c.note.append("baseline_learns: nobody has trained on these tasks, so it isn't known (the plan's section 8)")
    return L.gate_problems(c, tuple(L.FACTS)[:4])


def c_same_job(c):
    """The job is the one that the joint study's 104 runs used, in every launch so far and in this one."""
    provs = [p for _, p in c.baked.values()]
    out = ["the job's %s isn't the joint study's" % k for k, v in JOB.items() if {p[k] for p in provs + c.recs} - {v}]
    return out + ["%s ran with another pool than its task's" % r["run_id"] for r in c.recs
                  if r["pool_sha256"] != POOL_OF.get(r["task"])]


WAY_OUT = ("If its one repeat is used up or not allowed, look at why, then write a dated line in DEVIATIONS.md that "
           "says the run is lost")


def c_first_alone(c):
    """The first machine goes alone. The others wait until its 8 runs have finished and their files are whole. A
    crashed one counts once its repeat has finished. One that nothing can bring back stops holding them when a dated
    line in DEVIATIONS.md counts it as lost. Files are checked for being whole, and no value is printed."""
    recs = {r["run_id"]: r for r in c.recs}
    first = [r for r in c.rows or [] if r["instance"] == 0]
    if not any(r["run_id"] in recs for r in first):
        return ["the first machine goes alone: use --max-instances 1"] if len(c.todo or []) > 1 else []
    copies = {**L.status_copies("main"), **L.status_copies("relaunch")}
    used, late, gone = [], [], given_up(dated_lines())
    for row in [r for r in first if r["run_id"] not in gone]:
        done = [r for r in (row, R.relaunch_row(row)) if r["run_id"] in copies and L.finished(copies[r["run_id"]])]
        used += done[:1]
        late += [] if done else [row["run_id"]]
    if late:
        return ["the other machines wait until the first machine's 8 runs have finished and are collected. Still "
                "open: %s. %s" % (", ".join(late), WAY_OUT)]
    try:
        return ["%s isn't whole, so the other machines wait. It fails: %s. %s" % (i, ", ".join(bad), WAY_OUT)
                for i, bad in E.failed_checks(used, recs).items()]
    except E.Refused as e:
        return ["the first machine's files can't be checked: %s" % e]


L.CHECKS = (
    (1, "ML", L.c_commit), (2, "ML", L.c_frozen), (3, "ML", c_bound), (4, "ML", c_pins), (5, "ML", L.c_pool),
    (8, "ML", c_gate), (19, "ML", L.c_approval), (18, "ML", L.c_e1b_launcher), (22, "ML", L.c_ignored),
    (23, "ML", L.c_state), (24, "ML", L.c_history), (24, "ML", L.c_same_plan), (20, "ML", L.c_files_and_root),
    (21, "ML", L.c_cost), (30, "M", c_first_alone), (17, "ML", L.c_job), (16, "ML", c_same_job))


def print_plan(show_userdata=False):
    for what, k, n in (("main: 128 runs on 16 machines", 16, 8), ("one repeat of a crashed run", 1, 1),
                       ("16 repeats", 16, 1)):
        L.say("%s\n  expected %s\n  high     %s\n  at most  %s" % ((what,) + tuple(L.cost_line(k, n))))
    L.say("everything together, at most: USD %.2f" % L.stage6_worst_usd(16))
    for m in R.by_instance(rows()):
        L.say("machine %2d: %s" % (m[0]["instance"], ", ".join(r["run_id"] for r in m)))
    if show_userdata:
        L.say(L.render("main", [("RUN_%d" % i, "SHA256_%d" % i) for i in range(8)], J.E1B_LOCK_SHA256))
    return 0


L.print_plan = print_plan
main = L.main

if __name__ == "__main__":
    sys.exit(main())

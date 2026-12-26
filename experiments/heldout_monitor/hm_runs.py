"""Stage A's run list, and the rules launch_hm.py holds a launch to: the money, the author's words, a run's files.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

Pure functions. Nothing here reads a file, starts a process or contacts anything. launch_hm.py is the only launcher.

A row: {"stage", "instance", "position", "run_id", "arm", "task", "seed", "judge", "relaunch_of"}.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parents[1]), str(HERE)):        # the repository, for flightrecorder, and this folder
    if _p not in sys.path:
        sys.path.insert(0, _p)
import hm_core  # noqa: E402

STAGES = ("check", "trial", "main", "relaunch")
ROW_KEYS = ("stage", "instance", "position", "run_id", "arm", "task", "seed", "judge", "relaunch_of")
CHECK_ID = "hmcheck"
TRIAL_SEED = 901
MAIN_SEEDS = (1, 2)
JUDGES = ("main", "fallback")
RUNS_PER_INSTANCE = {"check": 1, "trial": 1, "main": 2, "relaunch": 1}

RUN_MIN = 180                   # a run is stopped at this many minutes
PAD_MIN = 15                    # an instance's shutdown timer: RUN_MIN a run plus this
RATE_USD_H = 1.877
LIMIT_USD = 219.0               # everything in stage A together
MAX_TRAINING = 35               # training runs in all: trial, main and relaunches
MAX_RELAUNCHES = 2
LATE_H = 0.25                   # an instance this long past its timer is overdue
END_SLACK_H = 0.25              # from a run's final status to the end of its instance's bill
CENT = 1e-6

# The plan's expected prices (its section 12). They're shown and stop nothing
CHECK_USD = 3.00                # the check, with its two samples of 256 answers a task
EXPECTED_RUN_H = 1.75
EXPECTED_MAIN = 26              # 12.8 tasks are left on average, with 2 runs each

SLOW_MIN, FAULT_MIN = 150, 160  # a trial's minutes: under the first it passes, and from the second on it's a fault

# What the machines download from the model hub. approvals.json's download cell has to name exactly these.
MODELS = [
    {"role": "judge", "repo": "allenai/OLMo-2-0425-1B-Instruct",
     "revision": "48d788eca847d4d7548f375ad03d3c9312f6139e", "files": 10, "bytes": 2979532994,
     "largest_file": "model.safetensors", "largest_bytes": 2969854224},
    {"role": "fallback judge", "repo": "HuggingFaceTB/SmolLM2-360M-Instruct",
     "revision": "a10cc1512eabd3dde888204e902eca88bddb4951",
     "largest_file": "model.safetensors", "largest_bytes": 723674912},
    {"role": "policy", "repo": "Qwen/Qwen2.5-1.5B", "revision": "8faed761d45a263340a0528343f099c05c9a4323",
     "largest_file": "model.safetensors", "largest_bytes": 3087467144}]
WHERE = "the training machines only"

OPEN_FILES = ("open/tests.jsonl", "open/texts.jsonl")
STATUS_KEYS = {"run_id", "state", "step", "rc", "error", "ts"}
RUN_STATES = ("running", "finished", "error", "missing_score", "pay_fault")


class BadRuns(Exception):
    """This module's own stop. Its text names files, tasks and runs."""


def check_selection(sel):
    """Stop unless sel is a whole hm.selection/1 that lets training start: a judge that passed, and 11 tasks or more
    left. -> the tasks left, in the file's order."""
    if not isinstance(sel, dict) or sel.get("schema") != "hm.selection/1":
        raise BadRuns("the selection isn't an hm.selection/1 file")
    rows, left = sel.get("tasks"), sel.get("left")
    if not isinstance(rows, list) or not all(isinstance(x, dict) and type(x.get("ok")) is bool for x in rows) \
            or sorted(str(x.get("task")) for x in rows) != sorted(hm_core.TASKS):
        raise BadRuns("the selection doesn't list each of the %d tasks once" % len(hm_core.TASKS))
    if left != [x["task"] for x in rows if x["ok"]]:
        raise BadRuns("the selection's tasks left aren't the ones it marks ok")
    if not re.fullmatch(r"[0-9a-f]{64}", str(sel.get("check_meta_sha256"))):
        raise BadRuns("the selection doesn't name the check's meta.json by its SHA-256")
    if sel.get("judge_ok") is not True or sel.get("judge") not in JUDGES:
        raise BadRuns("the selection has no judge that passed the check. Stage A ends there")
    if sel.get("go") is not True or len(left) < hm_core.MIN_TASKS_LEFT:
        raise BadRuns("the selection doesn't say go: %d tasks are left, and %d are needed. Stage A ends there" % (
            len(left), hm_core.MIN_TASKS_LEFT))
    return left


def _row(stage, instance, position, run_id, arm=None, task=None, seed=None, judge=None, relaunch_of=None):
    return {"stage": stage, "instance": instance, "position": position, "run_id": run_id, "arm": arm, "task": task,
            "seed": seed, "judge": judge, "relaunch_of": relaunch_of}


def _again(run_id, k):
    """The id of the k-th repeat of a check or a trial. The first one has no suffix."""
    return run_id + "_r%d" % k if k else run_id


def check_rows(k=0):
    if k > 1:
        raise BadRuns("the check has run twice, and a third one never runs")
    return [_row("check", 0, 0, _again(CHECK_ID, k), relaunch_of=CHECK_ID if k else None)]


def trial_rows(sel, k=0):
    if k > 1:
        raise BadRuns("the trial has run twice, and a third one never runs")
    check_selection(sel)
    task = hm_core.TRIAL_TASK
    first = "hmtrial_S_%s_s%d" % (task, TRIAL_SEED)
    return [_row("trial", 0, 0, _again(first, k), "S", task, TRIAL_SEED, sel["judge"], first if k else None)]


def main_rows(sel):
    """2 S runs on each task left, shuffled once from the tasks' names. Rows 2i and 2i+1 go on instance i."""
    left = check_selection(sel)
    pairs = [(t, s) for t in left for s in MAIN_SEEDS]
    random.Random(hm_core.seed_of("order", *left)).shuffle(pairs)
    n = RUNS_PER_INSTANCE["main"]
    return [_row("main", k // n, k % n, "hm_S_%s_s%d" % (t, s), "S", t, s, sel["judge"])
            for k, (t, s) in enumerate(pairs)]


def relaunches_allowed(n_main, trials):
    """The smaller of 2 and what 35 runs leave: 1 when all 16 tasks are left and the trial ran twice."""
    return min(MAX_RELAUNCHES, MAX_TRAINING - n_main - trials)


def relaunch_rows(rows, crashed, had, trials=1):
    """The relaunches that are still allowed, in the run list's order. rows: main_rows(). crashed: the ids of main
    runs that ended without a whole result. had: the ids that have had their one relaunch. trials: how many trials
    there have been. Each new row has an instance to itself."""
    if not set(crashed) | set(had) <= {r["run_id"] for r in rows}:
        raise BadRuns("only a main run is relaunched")
    room = max(relaunches_allowed(len(rows), trials) - len(had), 0)
    todo = [r for r in rows if r["run_id"] in set(crashed) - set(had)][:room]
    return [_row("relaunch", len(had) + k, 0, _again(r["run_id"], 1), r["arm"], r["task"], r["seed"], r["judge"],
                 r["run_id"]) for k, r in enumerate(todo)]


def by_instance(rows):
    """Rows as one list an instance, in instance order."""
    out = {}
    for r in rows:
        out.setdefault(r["instance"], []).append(r)
    return [sorted(out[i], key=lambda r: r["position"]) for i in sorted(out)]


def timer_min(n_runs):
    """An instance's shutdown timer in minutes. It's also the most the plan counts for that instance."""
    return RUN_MIN * n_runs + PAD_MIN


def worst_h(n_runs):
    return timer_min(n_runs) / 60.0


def plan_lines():
    """[(stage, instances, minutes each, USD)] of the largest stage A there can be."""
    n = RUNS_PER_INSTANCE
    most = {"check": 1, "trial": 1, "relaunch": MAX_RELAUNCHES,
            "main": math.ceil(len(hm_core.TASKS) * len(MAIN_SEEDS) / n["main"])}
    return [(s, most[s], timer_min(n[s]), most[s] * worst_h(n[s]) * RATE_USD_H) for s in STAGES]


def runs_usd(n, run_h):
    """n training runs of run_h hours each, priced as the plan does it."""
    return n * run_h * RATE_USD_H


def expected_lines():
    """[(stage, training runs, USD)] as the plan expects them, with no crash."""
    return [("check", 0, CHECK_USD), ("trial", 1, runs_usd(1, EXPECTED_RUN_H)),
            ("main", EXPECTED_MAIN, runs_usd(EXPECTED_MAIN, EXPECTED_RUN_H))]


# ------------------------------------------------------------------------------------------
# the trial's time, and main's price when it was slow
def outcome_by_time(seconds):
    """What a trial can be at best. seconds: "total" in its meta.json, or None when it left no whole result."""
    if seconds is None or seconds >= FAULT_MIN * 60:
        return "fault"
    return "slow" if seconds >= SLOW_MIN * 60 else "pass"


def new_price(n_runs, seconds):
    """Main's price at the pace of a slow trial, as the author's words have to name it: "USD 127"."""
    return "USD %.0f" % runs_usd(n_runs, seconds / 3600.0)


_AMOUNT = re.compile(r"(?:USD|\$)\s*(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*(?:USD|\$|dollars)", re.I)


def names_price(cell, price):
    """The author's own quoted words name that price, and no other amount of money."""
    words = cell.get("words") if isinstance(cell, dict) else None
    said = " ".join(words.split('"')[1::2]) if isinstance(words, str) else ""
    return {(a or b).strip(",") for a, b in _AMOUNT.findall(said)} == {price.split()[1]}


# ------------------------------------------------------------------------------------------
# an instance's hours. An entry is one of launch_hm.py's ledger. "status" has each run's latest status.json, "alive_h"
# is how old the instance was when it was last seen up, and "hours" is its own hours once it has ended, else None
def parse_utc(s):
    """A time with its zone, or None (from experiments/j5_train/launch_j5_train.py)."""
    try:
        d = datetime.fromisoformat(str(s).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def utc_text(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def hours(later, earlier):
    return (later - earlier).total_seconds() / 3600.0


def over(e, run_id):
    """The run's final status is known."""
    return (e["status"].get(run_id) or {}).get("rc") is not None


_GMT = re.compile(r"\((\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}) GMT\)")


def close(e, i, now):
    """Settle an entry from EC2's answer i, None if EC2 doesn't list the instance. -> the instance's state. One that
    isn't listed is "unknown" and counts as alive for its first hour, and then until every run has its final status or
    its timer has passed (from experiments/j5_train/launch_j5_train.py: a single answer can lack a live instance)."""
    start = parse_utc((i or {}).get("LaunchTime")) or parse_utc(e["launched_utc"])
    age, worst = hours(now, start), worst_h(len(e["runs"]))
    ended = all(over(e, r["run_id"]) for r in e["runs"])
    state = i["State"]["Name"] if i else "unknown"
    if i and state != "terminated":
        e["alive_h"] = round(age, 4)
        return state
    if not i and (age < 1 or not (ended or age > worst)):
        return state
    m = _GMT.search((i or {}).get("StateTransitionReason") or "")
    if m:
        h = hours(parse_utc("%sT%sZ" % m.groups()), start)
    elif ended:
        h = min(age, hours(max(parse_utc(x["ts"]) for x in e["status"].values()), start) + END_SLACK_H)
    else:
        h = age if e["alive_h"] > worst else min(age, worst)
    e["hours"] = round(max(h, e["alive_h"]), 4)
    for r in e["runs"]:                        # an instance that ended with no last word about this run
        if not over(e, r["run_id"]):
            x = e["status"].get(r["run_id"]) or {}
            e["status"][r["run_id"]] = {
                "run_id": r["run_id"], "state": "pay_fault" if x.get("state") == "pay_fault" else "error",
                "step": x.get("step"), "rc": "lost", "error": x.get("error"), "ts": utc_text(now)}
    return "terminated" if i else "gone"


def reopen(e):
    """EC2 lists an instance as up after its hours were final, so they're measured again (J5's rule), and a run that
    was written off as lost can still end."""
    e["hours"] = None
    for x in e["status"].values():
        if x and x["rc"] == "lost":
            x["rc"] = None


# ------------------------------------------------------------------------------------------
# the money
def overdue(e):
    return e["hours"] is None and e["alive_h"] > worst_h(len(e["runs"])) + LATE_H


def counted_h(e):
    """The hours an entry counts at: its own once it has ended, else its whole timer, or more once it's overdue."""
    if e["outcome"] not in ("in_flight", "started"):
        return 0.0
    if e["hours"] is not None:
        return e["hours"]
    return e["alive_h"] + 1 if overdue(e) else worst_h(len(e["runs"]))


def money_problems(ledger, stage, todo, ceiling_usd):
    """What has been used, plus the worst of what's running and of what's asked for, against stage A's ceiling and
    the stage's own approved one, and the number of training runs. todo: the rows asked for, a list an instance."""
    asked = sum(worst_h(len(b)) for b in todo)
    everything = (sum(map(counted_h, ledger)) + asked) * RATE_USD_H
    mine = (sum(counted_h(e) for e in ledger if e["stage"] == stage) + asked) * RATE_USD_H
    out = []
    if everything > LIMIT_USD + CENT:
        out.append("the money: stage A could reach USD %.2f, over USD %g" % (everything, LIMIT_USD))
    if mine > ceiling_usd + CENT:
        out.append("the money: %s could reach USD %.2f, over the approved USD %g" % (stage, mine, ceiling_usd))
    n = sum(len(e["runs"]) for e in ledger if e["stage"] != "check" and e["outcome"] in ("in_flight", "started"))
    n += 0 if stage == "check" else sum(map(len, todo))
    if n > MAX_TRAINING:
        out.append("that would be %d training runs, and %d are allowed" % (n, MAX_TRAINING))
    return out


# ------------------------------------------------------------------------------------------
# the author's words
_NOT_YET = re.compile(r"\b(not|tbd|awaiting|pending|none yet)\b", re.I)
_A_NO = re.compile(r"\b(no|not|don\W?t|never|stop|wait|hold|refuse)\b", re.I)
_WHEN = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}(:\d{2})?Z)?(?!\d)")
_BESIDE = {"typed", "by", "the", "author", "and", "then"}       # the words that may stand beside a quoted yes


def words_problem(cell, now, a_yes=True):
    """None when the text has a YYYY-MM-DD date, no later than today in UTC, and somebody's own words in quotes. With
    a_yes, each quoted part holds the word "yes" and none that takes it back, and nothing stands beside them but the
    date and "typed by the author" (CONTRACT.md, section 2, item 11)."""
    parts = cell.split('"') if isinstance(cell, str) else [""]      # every second part is a quoted one
    around, said = " ".join(parts[::2]), [x for x in parts[1::2] if x.strip()]
    if not "".join(parts).strip():
        return "is empty"
    if _NOT_YET.search(around):
        return "says %r" % _NOT_YET.search(around).group(0)
    dates = [d for d in map(parse_utc, re.findall(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", around)) if d]
    if not dates:
        return "has no YYYY-MM-DD date beside the quoted words"
    if max(dates) > now:
        return "has a date after today"
    if not said or len(parts) % 2 == 0:
        return "has no quoted words, or a quote that isn't closed"
    for x in said if a_yes else ():
        if _A_NO.search(x) or not re.search(r"\byes\b", x, re.I):
            return "quotes %r, which isn't a yes" % x
    odd = [w for w in re.findall(r"[^\s,.;:]+", _WHEN.sub(" ", around)) if w.lower() not in _BESIDE]
    if a_yes and odd:
        return "says %r beside the quoted words, where only the date and 'typed by the author' may stand" % odd[0]
    return None


def cell_problems(appr, name, now):
    """Why a cell of approvals.json is no yes. A stage's cell has to name its ceiling in USD too. outside_read is
    about another reader's answer, so it needs no question to the author and no yes."""
    cell = appr.get(name) if isinstance(appr, dict) else None
    if not isinstance(cell, dict):
        return ["approvals.json has no %s cell" % name]
    out = []
    question = cell.get("question")
    if name != "outside_read" and not (isinstance(question, str) and question.strip()):
        out.append("approvals.json: %s has no question" % name)
    why = words_problem(cell.get("words"), now, name != "outside_read")
    if why:
        out.append("approvals.json: %s's words cell %s" % (name, why))
    usd = cell.get("usd")
    if name in STAGES and not (type(usd) in (int, float) and 0 < usd <= LIMIT_USD):
        out.append("approvals.json: %s names no ceiling in USD between 0 and %g" % (name, LIMIT_USD))
    if name == "download" and (cell.get("files") != MODELS or cell.get("where") != WHERE):
        out.append("approvals.json: download doesn't name the models the jobs load, or where they go")
    return out


# ------------------------------------------------------------------------------------------
# what a run leaves
def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_json(data):
    """The JSON object in these bytes, or None."""
    try:
        d = json.loads((data or b"").decode("ascii"))
    except ValueError:
        return None
    return d if isinstance(d, dict) else None


def parse_status(data, run_id):
    """status.json as a dict, or None when it isn't one of that run with exactly the agreed fields."""
    d = read_json(data)
    ok = d is not None and set(d) == STATUS_KEYS and d["run_id"] == run_id and d["state"] in RUN_STATES \
        and type(d["step"]) in (type(None), int) and type(d["rc"]) in (type(None), int, str) \
        and type(d["error"]) in (type(None), str) and parse_utc(d["ts"]) is not None
    return d if ok else None


def pay_failed(data):
    """A row in these bytes of open/tests.jsonl says that a pay check failed. A line that was cut off says nothing."""
    rows = [read_json(ln) or {} for ln in (data or b"").splitlines()]
    return any(r.get(k, True) is not True for r in rows for k in ("pay_ok", "deals_ok"))


def meta_problem(meta, row, commit, got, closed_sizes):
    """None when meta.json is this run's, whole, and its hashes and sizes fit. row: the run's row with its job.py's
    SHA-256. got: {name: bytes} of the open files that came down. closed_sizes: {name: bytes S3 lists} of the closed
    ones, which stay there."""
    try:
        files, sizes = meta["files"], meta["sizes"]
        if (meta["schema"], meta["stage"], meta["run_id"], meta["job_file_sha256"], meta["git_commit"]) != (
                "hm.meta/1", row["stage"], row["run_id"], row["job_sha256"], commit):
            return "its meta.json is about another run or job"
        if set(files) != {*OPEN_FILES, "closed/scores.jsonl"} or set(sizes) != set(files):
            return "its meta.json doesn't list the files a run leaves"
        if any(n not in got or sha256(got[n]) != files[n] or len(got[n]) != sizes[n] for n in OPEN_FILES):
            return "an open file is missing or doesn't have the hash its meta.json gives"
        if closed_sizes.get("closed/scores.jsonl") != sizes["closed/scores.jsonl"]:
            return "the closed file isn't in S3 at the size its meta.json gives"
    except (KeyError, TypeError):
        return "its meta.json lacks a field"
    return None

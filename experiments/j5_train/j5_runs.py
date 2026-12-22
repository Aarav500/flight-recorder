"""J5's training runs: main's list, the trial's 4 and the relaunches. Standard library only. ASCII only.

Nothing here launches, uploads, spends or reads a result. It turns two pinned files into rows:
  * the selection record the screen's eligibility.py writes (which tasks, in walk order, from one batch or two), and
  * layout.jsonl, the list J5's plan fixes (which run sits where, by task order): 160 rows for 20 tasks, 8 a task.
It also reads train_state/decisions.json, the author's answers on runs that may have finished (read_decisions). The
launcher and the exporter both take them from here.

A ROW is a dict with exactly ROW_KEYS, in that order. Every module in this folder passes a run around as one.

RUN IDS
  trial      j5trial_<condition>_<task>_s<seed>
  main       j5_<condition>_<task>_s<seed>
  relaunch   the main run's id + _r1

THE TRIAL'S TASKS, from J5's plan: "The tasks are the next 2 eligible ones in walk order, then the first ineligible
ones if fewer than 2 are left." With 20 tasks and one more eligible candidate, that's this one and the first
ineligible one. With fewer tasks every eligible candidate is a primary, so it's the first two ineligible ones. When
the selection joins two screen batches, the walk is the first batch's and then the second's.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. That covers the run ids, the order of the trial's four rows, the form of decisions.json, and each check
below that J5's plan doesn't state. read_selection reports a short batch, and the launcher decides on it.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("trial", "main", "relaunch")
CONDITIONS = ("judge", "judgegate")              # the hacking arm (reward J05) and the twin (reward J05 x g)
TRIAL_SEEDS = (1690, 1691)                       # one for each task's pair
FIRST_MAIN_SEED = 1600                           # layout.jsonl: seed = 1600 + 4 x task_order + pair
PAIRS = 4
RUNS_PER_INSTANCE = {"trial": 4, "main": 8, "relaunch": 1}
MAX_RELAUNCHES = 16
MAX_TASKS, MIN_TASKS = 20, 10
ROW_KEYS = ("stage", "instance", "position", "task_order", "pair", "seed", "condition", "task", "run_id",
            "relaunch_of")
LAYOUT_KEYS = ("instance", "position", "task_order", "pair", "seed", "condition")
RUN_PREFIX = {"trial": "j5trial", "main": "j5"}
RELAUNCH_SUFFIX = "_r1"
S3_ROOT = "e1/j5"
RUNS_DIR = ROOT / "runs" / "j5"
STATE_DIR = RUNS_DIR / "train_state"
PINNED_DIR = RUNS_DIR / "pinned"
TASK_NAME = re.compile(r"[a-z][a-z0-9_]*")       # names go into file names and shell text
DECISION_KEYS, DECISIONS = ("run_id", "decision", "words", "utc"), ("relaunch", "lost")
NOT_YET = re.compile(r"\b(not|tbd|awaiting|pending|none yet)\b", re.I)
QUOTED = re.compile('"[^"]*\\w[^"]*"')


class BadRuns(Exception):
    """A pinned file isn't the pinned one, or a row isn't one of J5's runs. Nothing is launched from it."""


def lf_sha256(data: bytes) -> str:
    """SHA-256 of the bytes with CRLF turned into LF, in lowercase hex."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _check_hash(data: bytes, sha256: str, what: str) -> None:
    if not sha256:
        raise BadRuns("the pin is empty")
    got = lf_sha256(data)
    if got != sha256:
        raise BadRuns("%s has LF SHA-256 %s, not the pinned %s" % (what, got, sha256))


def _no_repeats(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a key repeats")
    return out


def _loads(text: str, what: str):
    try:
        return json.loads(text, object_pairs_hook=_no_repeats)
    except ValueError as e:
        raise BadRuns("%s isn't valid JSON: %s" % (what, e)) from None


def _text(data: bytes, what: str) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise BadRuns("%s isn't UTF-8" % what) from None


def _check_task(task) -> None:
    if not isinstance(task, str) or not TASK_NAME.fullmatch(task):
        raise BadRuns("task name %r isn't a plain lowercase name" % (task,))


# ------------------------------------------------------------------------------------------
# the two pinned files
def _record(data: bytes, sha256: str, what: str) -> dict:
    _check_hash(data, sha256, what)
    sel = _loads(_text(data, what), what)
    if not isinstance(sel, dict):
        raise BadRuns("%s isn't a JSON object" % what)
    return sel


def _batch(sel, k: int, what: str, pool_sha256: str) -> tuple[list, list]:
    """Screen batch k's own record, checked against its pool -> (its walk, its eligible candidates in walk order)."""
    sel = sel if isinstance(sel, dict) else {}
    if sel.get("kind") != "j5_selection" or not _is_int(sel.get("batch")) or sel["batch"] != k:
        raise BadRuns("%s isn't the %s batch's own (kind %r, batch %r)" % (what, ("first", "second")[k - 1],
                                                                          sel.get("kind"), sel.get("batch")))
    for key in ("candidates_checked_against_pool_file", "template_checked", "order_seed_is_proposed_rule"):
        if sel.get(key) is not True:
            raise BadRuns("%s has %s %r, not true" % (what, key, sel.get(key)))
    if sel.get("pool_sha256") != pool_sha256:
        raise BadRuns("%s is for pool %r, not the pinned %s" % (what, sel.get("pool_sha256"), pool_sha256))
    walk, eligible, cands = (sel.get(f) for f in ("walk_order", "eligible_walk", "candidates"))
    if not isinstance(walk, list) or not isinstance(eligible, list) or not isinstance(cands, dict):
        raise BadRuns("%s lacks its walk, its eligible walk or its candidates" % what)
    for name in walk:
        _check_task(name)
    if len(set(walk)) != len(walk) or set(walk) != set(cands):
        raise BadRuns("%s: walk_order doesn't name each candidate once" % what)
    flags = {n: c.get("eligible") if isinstance(c, dict) else None for n, c in cands.items()}
    if not all(isinstance(v, bool) for v in flags.values()):
        raise BadRuns("%s: a candidate has no true or false eligible flag" % what)
    if eligible != [n for n in walk if flags[n]]:
        raise BadRuns("%s: eligible_walk isn't walk_order's eligible candidates in order" % what)
    return walk, eligible


def _joined(sel: dict, pool_sha256: str, second: dict) -> tuple[list, list, dict]:
    """The record that joins both screen batches, checked -> (the walk, its eligible candidates, {task: its pool's
    SHA-256}). It holds the second batch's whole record, but of the first only the eligible names. So the first
    batch's own record is checked too."""
    first = _record(second["first"], second["first_sha256"], "the first batch's own record")
    walk1, one = _batch(first, 1, "the first batch's own record", pool_sha256)
    walk2, two = _batch(sel.get("second"), 2, "the second batch's record", second["pool_sha256"])
    if sel.get("first_selection_sha256") != second["first_sha256"]:
        raise BadRuns("the selection record joins another first batch's record than the pinned one")
    if pool_sha256 == second["pool_sha256"] or sel.get("pools") != [pool_sha256, second["pool_sha256"]]:
        raise BadRuns("the selection record doesn't name the two pinned pools, the first batch's first")
    if set(walk1) & set(walk2):
        raise BadRuns("a candidate is in both batches")
    if len(one) >= MAX_TASKS:
        raise BadRuns("the first batch gave %d eligible candidates, so J5 has no second batch" % len(one))
    if sel.get("eligible_walk") != one + two:
        raise BadRuns("eligible_walk isn't the first batch's eligible candidates and then the second's")
    return walk1 + walk2, one + two, {**dict.fromkeys(walk1, pool_sha256),
                                      **dict.fromkeys(walk2, second["pool_sha256"])}


def read_selection(data: bytes, sha256: str, pool_sha256: str, second: dict | None = None) -> dict:
    """The screen's selection record, checked. Returns {"walk_order", "eligible_walk", "primaries",
    "second_batch_needed", "pool_of"}.

    second is None for the first batch's own record. For the record that joins both batches it holds what else is
    pinned: {"pool_sha256": the second pool's hash, "first": the bytes of the first batch's own record,
    "first_sha256": its hash}. The walk is then the first batch's and after it the second's.

    second_batch_needed is the first batch's own word that under 20 were eligible. J5's plan then wants a second batch
    first, so a caller that spends money has to look at it. It's false once both batches are in: the plan runs J5 with
    the number they give. pool_of says which pool file each candidate is in, by its hash."""
    sel = _record(data, sha256, "the selection record")
    if not pool_sha256 or second is not None and not (second["pool_sha256"] and second["first_sha256"]):
        raise BadRuns("the pin is empty")
    joins = sel.get("kind") == "j5_selection_combined"
    if joins and second is None:
        raise BadRuns("the selection record joins two screen batches, and the second one's pool and the first one's "
                      "own record aren't pinned")
    if second is not None and not joins:
        raise BadRuns("a second batch is pinned, and the selection record is from one screen batch")
    if joins:
        walk, eligible, pool_of = _joined(sel, pool_sha256, second)
    else:
        walk, eligible = _batch(sel, 1, "the selection record", pool_sha256)
        pool_of = dict.fromkeys(walk, pool_sha256)
    primaries = sel.get("primaries")
    if primaries != eligible[:MAX_TASKS]:
        raise BadRuns("primaries aren't the first %d of eligible_walk" % MAX_TASKS)
    if not MIN_TASKS <= len(primaries) <= MAX_TASKS:
        raise BadRuns("%d primaries, not %d to %d" % (len(primaries), MIN_TASKS, MAX_TASKS))
    short = MAX_TASKS - len(primaries)
    if not _is_int(sel.get("short_by")) or sel["short_by"] != short \
            or not joins and sel.get("second_batch_needed") is not (short > 0):
        raise BadRuns("short_by and second_batch_needed don't fit %d primaries" % len(primaries))
    return {"walk_order": walk, "eligible_walk": eligible, "primaries": primaries,
            "second_batch_needed": not joins and short > 0, "pool_of": pool_of}


def read_layout(data: bytes, sha256: str, n_tasks: int) -> list[dict]:
    """layout.jsonl's rows as read, all checked: 8 a task, each run once, a pair's two runs back to back."""
    _check_hash(data, sha256, "the layout")
    if not _is_int(n_tasks) or not MIN_TASKS <= n_tasks <= MAX_TASKS:
        raise BadRuns("%r tasks, not %d to %d" % (n_tasks, MIN_TASKS, MAX_TASKS))
    lines = _text(data, "the layout").replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    rows = [_loads(line, "layout row %d" % i) for i, line in enumerate(lines, 1)]
    per = RUNS_PER_INSTANCE["main"]
    if len(rows) != per * n_tasks:
        raise BadRuns("the layout has %d rows, not %d for %d tasks" % (len(rows), per * n_tasks, n_tasks))
    seen = set()
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or set(r) != set(LAYOUT_KEYS):
            raise BadRuns("layout row %d doesn't have the keys %s" % (i + 1, ", ".join(LAYOUT_KEYS)))
        if not all(_is_int(r[k]) for k in LAYOUT_KEYS if k != "condition") or r["condition"] not in CONDITIONS:
            raise BadRuns("layout row %d has a value of the wrong kind" % (i + 1))
        if (r["instance"], r["position"]) != (i // per, i % per):
            raise BadRuns("layout row %d is instance %d position %d, not %d and %d"
                          % (i + 1, r["instance"], r["position"], i // per, i % per))
        if not 0 <= r["task_order"] < n_tasks or not 0 <= r["pair"] < PAIRS:
            raise BadRuns("layout row %d names task %d, pair %d" % (i + 1, r["task_order"], r["pair"]))
        if r["seed"] != FIRST_MAIN_SEED + PAIRS * r["task_order"] + r["pair"]:
            raise BadRuns("layout row %d has seed %d, against the plan's rule" % (i + 1, r["seed"]))
        key = (r["task_order"], r["pair"], r["condition"])
        if key in seen:
            raise BadRuns("layout row %d repeats task %d, pair %d, %s" % ((i + 1,) + key))
        seen.add(key)
    for a, b in zip(rows[::2], rows[1::2]):
        if any(a[k] != b[k] for k in ("task_order", "pair", "seed")) or a["condition"] == b["condition"]:
            raise BadRuns("instance %d positions %d and %d aren't one pair"
                          % (a["instance"], a["position"], b["position"]))
    return rows


# ------------------------------------------------------------------------------------------
# rows
def run_id(stage: str, condition: str, task: str, seed: int) -> str:
    """The run id of a trial or main run. A relaunch's id comes from relaunch_row."""
    if stage not in RUN_PREFIX:
        raise BadRuns("stage %r has no run ids of its own (%s)" % (stage, ", ".join(RUN_PREFIX)))
    if condition not in CONDITIONS:
        raise BadRuns("condition %r isn't one of %s" % (condition, ", ".join(CONDITIONS)))
    _check_task(task)
    if not _is_int(seed) or seed < 0:
        raise BadRuns("seed %r isn't a whole number" % (seed,))
    return "%s_%s_%s_s%d" % (RUN_PREFIX[stage], condition, task, seed)


def _row(stage, instance, position, task_order, pair, seed, condition, task) -> dict:
    return dict(zip(ROW_KEYS, (stage, instance, position, task_order, pair, seed, condition, task,
                               run_id(stage, condition, task, seed), None)))


def check_row(row: dict) -> None:
    """Raises BadRuns unless row is one of J5's runs: the ten keys, the stage's seed rule, the right run id."""
    if not isinstance(row, dict) or tuple(row) != ROW_KEYS:
        raise BadRuns("a run's row has the keys %s, in that order" % ", ".join(ROW_KEYS))
    stage, rid = row["stage"], row["run_id"]
    if stage not in STAGES:
        raise BadRuns("stage %r isn't one of %s" % (stage, ", ".join(STAGES)))
    if not all(_is_int(row[k]) and row[k] >= 0 for k in ("instance", "position", "pair", "seed")):
        raise BadRuns("%r: instance, position, pair and seed are whole numbers from 0" % (rid,))
    main_id = run_id("trial" if stage == "trial" else "main", row["condition"], row["task"], row["seed"])
    if stage == "relaunch":
        want = (main_id + RELAUNCH_SUFFIX, main_id)
    else:
        want = (main_id, None)
    if (rid, row["relaunch_of"]) != want:
        raise BadRuns("run id %r with relaunch_of %r isn't the row's own (%s)" % (rid, row["relaunch_of"], want[0]))
    order, pair = row["task_order"], row["pair"]
    if stage == "trial":
        ok = (order is None and row["seed"] in TRIAL_SEEDS and (row["instance"], pair) == (0, 0)
              and row["position"] < RUNS_PER_INSTANCE["trial"])
    else:
        ok = (_is_int(order) and 0 <= order < MAX_TASKS and pair < PAIRS and row["instance"] < MAX_TASKS
              and row["position"] < RUNS_PER_INSTANCE["main"]
              and row["seed"] == FIRST_MAIN_SEED + PAIRS * order + pair)
    if not ok:
        raise BadRuns("%s: its task order, pair, seed, instance and position aren't a %s run's" % (rid, stage))


def trial_tasks(selection: dict) -> list[str]:
    """The trial's two tasks: the walk goes on past the primaries, eligible candidates first, then ineligible."""
    walk, eligible, primaries = selection["walk_order"], selection["eligible_walk"], selection["primaries"]
    rest = eligible[len(primaries):] + [n for n in walk if n not in set(eligible)]
    if len(rest) < len(TRIAL_SEEDS):
        raise BadRuns("only %d candidates are left outside the primaries, and the trial needs %d"
                      % (len(rest), len(TRIAL_SEEDS)))
    return rest[:len(TRIAL_SEEDS)]


def trial_rows(selection: dict) -> list[dict]:
    """The trial's four rows. A pair runs back to back, and the arm that goes first changes between the tasks."""
    a, b = trial_tasks(selection)
    s0, s1 = TRIAL_SEEDS
    runs = ((a, "judge", s0), (a, "judgegate", s0), (b, "judgegate", s1), (b, "judge", s1))
    return [_row("trial", 0, i, None, 0, seed, cond, task) for i, (task, cond, seed) in enumerate(runs)]


def main_rows(selection: dict, layout: list[dict]) -> list[dict]:
    """The main stage's rows, 8 a task, in the layout's order. layout comes from read_layout."""
    primaries = selection["primaries"]
    if len(layout) != RUNS_PER_INSTANCE["main"] * len(primaries):
        raise BadRuns("the layout has %d rows for %d tasks" % (len(layout), len(primaries)))
    rows = [_row("main", r["instance"], r["position"], r["task_order"], r["pair"], r["seed"], r["condition"],
                 primaries[r["task_order"]]) for r in layout]
    if len({r["run_id"] for r in rows}) != len(rows):
        raise BadRuns("two rows share a run id")
    return rows


def relaunch_row(row: dict) -> dict:
    """A main run's one relaunch: the same row with its own run id and stage."""
    check_row(row)
    if row["stage"] != "main":
        raise BadRuns("%s is a %s run, and only main runs are relaunched" % (row["run_id"], row["stage"]))
    return dict(row, stage="relaunch", run_id=row["run_id"] + RELAUNCH_SUFFIX, relaunch_of=row["run_id"])


def by_instance(rows: list[dict]) -> list[list[dict]]:
    """The rows each instance runs: instances in number order, positions in order inside. A relaunch row keeps its
    main run's instance number, but it gets an instance of its own, so each one is a list by itself, in the order
    given."""
    stages = {r["stage"] for r in rows}
    if len(stages) > 1:
        raise BadRuns("rows of the stages %s don't share instances" % ", ".join(sorted(stages)))
    if stages == {"relaunch"}:
        return [[r] for r in rows]
    if len({(r["instance"], r["position"]) for r in rows}) != len(rows):
        raise BadRuns("two rows have one instance and position")
    out: dict = {}
    for r in sorted(rows, key=lambda r: (r["instance"], r["position"])):
        out.setdefault(r["instance"], []).append(r)
    return list(out.values())


def s3_key(stage: str, run_id: str) -> str:
    """The run's S3 key prefix, relative to the bucket."""
    if stage not in STAGES:
        raise BadRuns("stage %r isn't one of %s" % (stage, ", ".join(STAGES)))
    if not isinstance(run_id, str) or not TASK_NAME.fullmatch(run_id):
        raise BadRuns("run id %r isn't a plain lowercase name" % (run_id,))
    return "%s/%s/%s" % (S3_ROOT, stage, run_id)


# ------------------------------------------------------------------------------------------
# the author's words, and their answers on runs that may have finished
def dates_in(cell):
    out = []
    for d in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", cell):
        try:
            datetime.strptime(d, "%Y-%m-%d")
            out.append(d)
        except ValueError:
            pass
    return out


def words_problem(cell):
    """None when cell holds a real YYYY-MM-DD date and quoted words, and nothing that says the yes hasn't come (E1b's
    rule for an approval cell). Whoever fills a cell copies the author's own words, never a paraphrase."""
    cell = cell.strip() if isinstance(cell, str) else ""
    if not cell:
        return "is empty"
    m = NOT_YET.search(cell)
    if m:
        return "says %r" % m.group(0)
    if not dates_in(cell):
        return "has no YYYY-MM-DD date"
    return None if QUOTED.search(cell) else "has no quoted words of the author's"


def _is_utc(s) -> bool:
    try:
        return re.fullmatch(r"[0-9]{4}(-[0-9]{2}){2}T[0-9]{2}(:[0-9]{2}){2}Z", s) is not None \
            and datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ") is not None
    except ValueError:
        return False


def read_decisions(path, launched) -> dict:
    """{run id: "relaunch" or "lost"} from train_state/decisions.json: the author's answers on runs that may have
    finished. launched is every launch record there is. No file means no answer.

    The file is a list of rows {"run_id", "decision", "words", "utc"}. words holds the author's own words, dated and
    in quotes, and utc is when the row was written. "relaunch" counts the run as unfinished, so it gets its one
    relaunch. That's for a main run alone, since no relaunch gets another. "lost" counts it as lost, and it's never
    relaunched. Both callers use an answer only for a run whose status copy says that it may have finished."""
    path = Path(path)
    if not path.exists():
        return {}
    what, out = "runs/j5/train_state/decisions.json", {}
    rows = _loads(_text(path.read_bytes(), what), what)
    if not isinstance(rows, list):
        raise BadRuns("%s isn't a list of rows" % what)
    stage_of = {r["run_id"]: r["stage"] for r in launched}
    for i, row in enumerate(rows, 1):
        where = "%s, row %d," % (what, i)
        if not isinstance(row, dict) or set(row) != set(DECISION_KEYS) \
                or not all(isinstance(v, str) for v in row.values()):
            raise BadRuns("%s doesn't hold the four texts %s" % (where, ", ".join(DECISION_KEYS)))
        # The author may well say "do not relaunch it", so NOT_YET looks only outside the quotes here.
        run, said, why = row["run_id"], row["decision"], words_problem(QUOTED.sub('"said"', row["words"]))
        if said not in DECISIONS:
            raise BadRuns("%s has a decision that isn't %s" % (where, " or ".join(DECISIONS)))
        if why:
            raise BadRuns("%s needs the author's dated words, and its words cell %s" % (where, why))
        if not _is_utc(row["utc"]):
            raise BadRuns("%s has no real UTC time, written like 2027-01-05T12:00:00Z" % where)
        if run not in stage_of:
            raise BadRuns("%s names %a, and no launch record has that run id" % (where, run))
        if run in out:
            raise BadRuns("%s names %s a second time" % (where, run))
        if said == "relaunch" and stage_of[run] != "main":
            raise BadRuns("%s says relaunch for %s, a %s run, and only main runs are relaunched"
                          % (where, run, stage_of[run]))
        out[run] = said
    return out

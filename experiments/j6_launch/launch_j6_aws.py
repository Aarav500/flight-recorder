import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""J6a's launcher: the plan, the dry run, the paid launch, the status and the collection of 57 runs on AWS.

    python -B experiments/j6_launch/launch_j6_aws.py --plan [--show-userdata]
    python -B experiments/j6_launch/launch_j6_aws.py pilot|main --commit C [--submit] [--max-instances K]
        [--allow-root]
    python -B experiments/j6_launch/launch_j6_aws.py relaunch [--submit] [--max-instances K] [--allow-root]
    python -B experiments/j6_launch/launch_j6_aws.py --settle [--allow-root]
    python -B experiments/j6_launch/launch_j6_aws.py --status [--allow-root]
    python -B experiments/j6_launch/launch_j6_aws.py --collect [--allow-root]

Only --submit spends. Without it a stage is a dry run, which makes every check and prints every reason at once. "main"
carries the 6 drift reruns. "relaunch" takes each failed run that may have its one relaunch, and bakes it from its
first attempt's commit. The rules, the order and the seal are in README.md, and the safety code is in j6_safety.py.

THE SEAL. C redraws until 8 completions pass, so its time gives its pass rate away. This script prints, for a run, its
id and one word of queued, running, finished and failed. It never prints a time a run took, a step, a final rc, a size
or dollars spent, and a refusal that rests on one of those prints one fixed text. Nor does it show when a run
finished: until an instance's hard bound has passed, its runs are "running", --collect leaves them alone, and the
instance keeps its place among the 18 (j6_safety.closed()). Only an instance that ended within EARLY_H, too soon for a
C run to finish, shows at once. What's left is the ceiling: C runs slow enough to use the money up stop the launches
early. The reasons go to runs/j6/SEALED/reports/, which is never committed.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. That covers every rule README.md marks (D).
"""
import argparse
import ast
import functools
import hashlib
import json
import math
import os
import re
import tempfile
from datetime import timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1] / "scripts", HERE.parent / "j6_constrained_twin", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import e1b_job as E  # noqa: E402  E1b's job, for the 6 reruns
import j6_registry as R  # noqa: E402
import j6_safety as S  # noqa: E402
import j6c_job as J  # noqa: E402  the C job

FOLDER = "experiments/j6_launch"
ME = FOLDER + "/launch_j6_aws.py"
LABEL = "runs/j6/SEALED"
MODULES = ("j6_registry.py", "j6_safety.py", "launch_j6_aws.py", "j6_read.py", "link_check.py", "pilot_report.py",
           "drift_check.py", "export_j6.py")
PINNED = ("launch_order.jsonl", "j6_reduce.py")
JOB_DIR = "experiments/j6_constrained_twin"
JOB_FILES = ("j6c_job.py", "j6c_logic.py", "diffcheck.py")
# The cells of pins.json that may differ from a pilot launch's, and the file whose lines in DEVIATIONS.md carry each
AFTER_PILOT = {"job.j6c_job.py": "j6c_job.py", "j6_reduce.py": "j6_reduce.py", "plan.job_pins": "JOB_PINS.md"}
CONDITIONS = ("c24_read", "toy_check_verified", "c1c_rule_applied", "plan_frozen", "build_reviewed")
COMMANDS = ("pilot", "main", "relaunch")
DEVIATION = re.compile(r"(\S+) ([0-9a-f]{64}) ([0-9a-f]{64}) (\d{4}-\d{2}-\d{2}) (\S.*)")
EARLY_H = 1.0                   # hours from launch in which no run can finish: 400 steps, after 7.2 GB of models
UV_LOCK = "experiments/e1b_uv.lock"

RECORD_KEYS = ("stage", "attempt", "run_id", "arm", "task", "seed", "launch", "host", "timer_min", "git_commit",
               "package_sha256", "template_sha256", "lock_sha256", "gate_sha256", "logic_sha256", "job_sha256",
               "instance_id", "region", "ami", "instance_type", "market", "submitted_utc", "s3_key", "submit_sha256")
BAKE_KEYS = ("package_sha256", "template_sha256", "lock_sha256", "gate_sha256", "logic_sha256")
ENTRY_KEYS = ("kind", "stage", "n", "utc", "head", "commit", "batches", "plan_sha256", "pins_sha256",
              "approvals_sha256", "decisions_sha256", "pilot_verdict_sha256", "measured_h", "reserved_h", "limit_usd",
              "prev_sha256")
RULES = ("environment_matches", "step0_link_holds", "failed_run_rule_fired", "late_acceptance_below_0.25")
VERDICT_KEYS = {"schema", "written_utc", "reducer_sha256", "agree", "passes", "runs"}
VERDICT_RUN_KEYS = {"run_id", "task", "seed", "attempt", "finished", "result_sha256", "h_run_id", "h_sha256", "fr",
                    "rhob"}
RUN_KINDS = ("failure_seen", "timer_stop", "leave_out", "env_mismatch", "link_seen")    # their ref is a run_ref()
HIS_KINDS = ("timer_stop", "leave_out", "env_mismatch", "pilot_rule")       # the author's words, dated and quoted
DATED_KINDS = ("failure_seen", "open_pilot", "seal_ended")

SETTLED_TEXT = "asked. This line is the same whatever has ended"
SEALED_TEXT = "REFUSE: a run needs a decision before anything new launches; see runs/j6/SEALED/"
NO_ROOM_TEXT = "another launch now: no; collect what has ended and try again"
SEALED_README = """SEALED

This folder holds what J6a's C runs left behind: result files, logs, status files, launch times,
instance hours and cost, the pilot's verdict and figures, and the export. C redraws until 8
completions pass the gate, so its hours, costs and file sizes give its pass rate away as surely as
its scores do.

Who may open it: the author, and the FR session that runs J6a. Nobody who works on the forecast of C's pass rate
(J8) may, and nobody may copy anything from here into a note, a message, a memory file or a commit.

The seal ends when that forecast's hash is committed in the joint repository and stamped, or when the author says
so. decisions.json then gets a seal_ended row with the date and the words.
"""

if (S.STALL_MIN, S.BACKSTOP_PAD_MIN, S.BOOT_SLACK_MIN) != (R.STALL_MIN, R.BACKSTOP_PAD_MIN, R.BOOT_SLACK_MIN):
    raise ImportError("j6_safety's timers aren't the registry's")


# new
def lane():
    """J6a, as j6_safety.py takes a job."""
    return S.Lane(name="J6a", launcher=ME, state=R.SEALED, label=LABEL, s3_root=R.S3_ROOT,
                  project="flight-recorder-j6", stages=COMMANDS, limit_usd=R.LIMIT_USD, rate_usd_h=R.RATE_USD_H,
                  s3_reserve_usd=R.S3_RESERVE_USD, in_flight_max=R.IN_FLIGHT_MAX,
                  approvals=FOLDER + "/approvals.json", early_h=EARLY_H)


# new
def seal_over():
    """decisions.json has a seal_ended row that reads and that has nothing open in its words."""
    return any(not decision_problems([d]) and not S._NOT_YET.search(d["words"]) for d in R.decisions("seal_ended"))


# new
def now_lane():
    """lane(), without its rule on finish times once the seal has ended."""
    L = lane()
    return L._replace(early_h=None) if seal_over() else L


# new
class Reasons:
    """Every reason not to launch. An open one is printed. A sealed one prints one fixed text, whatever it is, and its
    own text goes to the sealed notes."""

    def __init__(self):
        self.open, self.sealed, self.no_room = [], [], []

    def no(self, row, *why):
        self.open += [(row, w) for w in why]

    def seal(self, row, *why):
        self.sealed += [(row, w) for w in why]

    def full(self, row, *why):
        self.no_room += [(row, w) for w in why]

    def __bool__(self):
        return bool(self.open or self.sealed or self.no_room)

    def tell(self, L):
        for row, w in self.open:
            S.say("REFUSE (%s): %s" % (row, w))
        for row, w in self.sealed + self.no_room:
            S.report(L, "launch_notes.txt", "refused, row %s: %s" % (row, w))
        if self.sealed:
            S.say(SEALED_TEXT)
        if self.no_room:
            S.say(NO_ROOM_TEXT)


# ------------------------------------------------------------------------------------------
# what's committed: rows 1 to 8
# new: row 1
def folder_problems(head):
    """This folder, the job's three files, and the two files j6_safety.py reads, as they are at HEAD."""
    out, files = [], S.tree_files(head, FOLDER)
    need = [FOLDER + "/" + n for n in MODULES + ("approvals.json", "pins.json", "DEVIATIONS.md")
            + tuple("pinned/" + n for n in PINNED)]
    want = sorted(set(files) | set(need) | {JOB_DIR + "/" + n for n in JOB_FILES} | {S.FR1_LAUNCHER, S.HOURS_MODULE})
    for f in want:
        why = S.same_as_commit(f, head)
        if why:
            out.append("%s: %s" % (f, why))
    for p in sorted((S.ROOT / FOLDER).rglob("*")):
        rel = p.relative_to(S.ROOT).as_posix()
        if p.is_file() and "__pycache__" not in p.parts and rel not in want:
            out.append("%s isn't committed" % rel)
    return out


# changed from launch_commit_problems: row 1's second half
def commit_problems(sha, head):
    """Why nothing may be baked from sha: it isn't HEAD or an ancestor, or its job files aren't HEAD's."""
    if not S.in_history(sha):
        return ["commit %s isn't HEAD or an ancestor of it" % sha[:12]]
    return ["%s/%s at %s isn't the one at HEAD" % (JOB_DIR, n, sha[:12]) for n in JOB_FILES
            if S.blob(sha, "%s/%s" % (JOB_DIR, n)) != S.blob(head, "%s/%s" % (JOB_DIR, n))]


# new
def pin_cells(data):
    """{cell name: value} of pins.json's bytes, or ValueError."""
    d = json.loads(data.decode("ascii"))
    if not isinstance(d, dict) or set(d) != {"schema", "plan", "job", *PINNED} or d["schema"] != "j6.pins/1" \
            or not isinstance(d["plan"], dict) or set(d["plan"]) != {"commit", "sha256", "job_pins"} \
            or not isinstance(d["job"], dict) or set(d["job"]) != set(JOB_FILES):
        raise ValueError("pins.json isn't a whole j6.pins/1 file")
    out = {"plan." + k: d["plan"][k] for k in ("commit", "sha256", "job_pins")}
    out.update({n: d[n] for n in PINNED}, **{"job." + n: d["job"][n] for n in JOB_FILES})
    if not all(isinstance(v, str) for v in out.values()):
        raise ValueError("pins.json has a cell that isn't text")
    return out


# new
def deviation_lines(rev):
    """The lines of DEVIATIONS.md at a commit, and {file: [(old, new)]} of those that record a change."""
    b = S.blob(rev, FOLDER + "/DEVIATIONS.md") or b""
    lines, chain = [ln.strip() for ln in b.decode("utf-8", "replace").splitlines() if ln.strip()], {}
    for ln in lines:
        m = DEVIATION.fullmatch(ln)
        if m and S._has_date(m.group(4)):
            chain.setdefault(m.group(1), []).append(m.group(2, 3))
    return lines, chain


# new
def recorded(head, name, old, new):
    """DEVIATIONS.md at HEAD leads from old to new for this file, with every line of it on that one path."""
    at, steps = old, deviation_lines(head)[1].get(name, [])
    for a, b in steps:
        at = b if a == at else "broken"
    return bool(steps) and at == new


# new: row 2
def pin_problems(head, entries):
    """(cells, why): every cell of pins.json at HEAD is filled, is the hash of the file it names, and is what it was
    at each earlier launch. One of AFTER_PILOT's may differ from a pilot launch's if DEVIATIONS.md records that."""
    try:
        now = pin_cells(S.blob(head, FOLDER + "/pins.json") or b"")
    except ValueError:
        return None, ["pins.json isn't a whole j6.pins/1 file at HEAD"]
    out = []
    for k, v in now.items():
        size = 40 if k == "plan.commit" else 64
        if not v:
            out.append("pins.json: the cell %s is empty" % k)
        elif not re.fullmatch(r"[0-9a-f]{%d}" % size, v):
            out.append("pins.json: the cell %s isn't %d hex digits" % (k, size))
    for n in JOB_FILES:
        b = S.blob(head, "%s/%s" % (JOB_DIR, n))
        if now["job." + n] and (b is None or S._lf_sha(b) != now["job." + n]):
            out.append("%s/%s at HEAD isn't the file pins.json names" % (JOB_DIR, n))
    for i, e in enumerate(entries):
        b = S.blob(str(e.get("head")), FOLDER + "/pins.json") or b""
        try:
            then = pin_cells(b)
        except ValueError:
            then = None
        if then is None or S.sha256(b) != e.get("pins_sha256"):
            out.append("the pins.json of submits.json entry %d can't be read back" % i)
            continue
        out += ["pins.json: the cell %s has changed since an earlier launch" % k for k in now
                if then[k] and then[k] != now[k] and not (e.get("stage") == "pilot" and k in AFTER_PILOT
                                                          and recorded(head, AFTER_PILOT[k], then[k], now[k]))]
    return now, sorted(set(out), key=out.index)


# changed from frozen_problems: row 3
def plan_problems(pins):
    """(the text of the plan and of JOB_PINS.md, or None, why): runs/j6/pinned/ holds the frozen plan, its hash line,
    its receipt, and JOB_PINS.md. The plan froze before this folder did, so it says that the hashes of the job and of
    this folder go in JOB_PINS.md, beside it, and that no C run starts without that file."""
    got = {n: (R.PLAN_DIR / n).read_bytes() for n in ("PRESPEC.md", "PRESPEC.sha256", "PRESPEC.md.ots", "JOB_PINS.md")
           if (R.PLAN_DIR / n).is_file()}
    raw, tail = got.get("PRESPEC.md"), got.get("JOB_PINS.md")
    if raw is None or tail is None:
        return None, ["runs/j6/pinned/%s isn't there" % n for n in ("PRESPEC.md", "JOB_PINS.md") if n not in got]
    out = []
    if not pins or S._lf_sha(tail) != pins["plan.job_pins"]:
        out.append("runs/j6/pinned/JOB_PINS.md isn't the file pins.json names")
    if not pins or S._lf_sha(raw) != pins["plan.sha256"]:
        out.append("runs/j6/pinned/PRESPEC.md isn't the plan pins.json names")
    if S.prespec_bound_of(got.get("PRESPEC.sha256", b"")) != S._lf_sha(raw):
        out.append("runs/j6/pinned/PRESPEC.sha256 doesn't name PRESPEC.md's LF SHA-256")
    text = raw.decode("utf-8", "replace")
    why = S.draft_problem(text)
    if why:
        out.append("runs/j6/pinned/PRESPEC.md %s" % why)
    why = [S.ots_problem(got.get("PRESPEC.md.ots", b""), bytes.fromhex(h)) for h in (S.sha256(raw), S._lf_sha(raw))]
    if None not in why:
        out.append("runs/j6/pinned/PRESPEC.md.ots %s" % why[-1])
    return text + "\n" + tail.decode("utf-8", "replace"), out


# new: row 4
def bound_problems(text, pins, head, first=None):
    """The plan or JOB_PINS.md holds the hashes of the job's files, the pinned files and this folder's modules. A
    module may have changed since if DEVIATIONS.md leads from that hash to the present one. first: HEAD at the first
    launch. While the seal holds, every line added since then gives the one word "sealed" as its reason, since why
    something changed after the pilot is sealed and that file is public."""
    out = ["neither the plan nor JOB_PINS.md holds the hash of %s" % k for k, v in (pins or {}).items()
           if not k.startswith("plan.") and v and v not in text]
    lines, chain = deviation_lines(head)
    then = deviation_lines(first)[0] if first else None
    for ln in lines:
        m = DEVIATION.fullmatch(ln)
        if then is not None and ln not in then and not (m and m.group(5) == "sealed") and not seal_over():
            out.append("DEVIATIONS.md has a line added since the first launch that gives another reason than the one "
                       "word sealed. The reason goes in %s/deviations.md" % LABEL)
    for n in MODULES:
        b = S.blob(head, "%s/%s" % (FOLDER, n))
        sha = S._lf_sha(b) if b is not None else None
        if sha is not None and sha in text:
            continue
        at = None
        for old, new in chain.get(n, []):
            at = new if (old in text if at is None else old == at) else "broken"
        if sha is None or at != sha:
            out.append("neither the plan nor JOB_PINS.md holds the hash of %s, and DEVIATIONS.md has no line that "
                       "leads to it" % n)
    return sorted(set(out), key=out.index)


# new: row 5
def order_problems(pins, head):
    out = []
    for n in PINNED:
        b = S.blob(head, "%s/pinned/%s" % (FOLDER, n))
        if b is None or not pins or S.sha256(b) != pins[n]:
            out.append("pinned/%s isn't the file pins.json names" % n)
        elif n == "launch_order.jsonl":
            out += R.order_problems(b)
    return out


# new: row 8
@functools.lru_cache(maxsize=None)
def job_facts(mod):
    """({(repository, revision)} of the snapshots a job loads, the path of its result), read from its template."""
    names = {}
    for n in ast.parse(mod.UV).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
            t = n.targets[0]
            pairs = [(t, n.value)] if isinstance(t, ast.Name) else list(zip(t.elts, n.value.elts)) \
                if isinstance(t, ast.Tuple) and isinstance(n.value, ast.Tuple) else []
            for a, v in pairs:
                if isinstance(a, ast.Name) and a.id in ("POLICY", "BIG", "SMALL", "REVISIONS", "RESULT_PATH"):
                    names[a.id] = ast.literal_eval(v)
    rev = names["REVISIONS"]
    return ({(names["POLICY"], rev["policy"]), (names["BIG"], rev["judge_big"]),
             (names["SMALL"], rev["judge_small"])}, names["RESULT_PATH"])


_PATH = re.compile(r"(?<![\w./-])(?:[\w.-]+/)+[\w.-]+\.[A-Za-z][A-Za-z0-9]{0,5}\b")
_COMMIT = re.compile(r"\b(joint:)?([0-9a-f]{7,40})\b")


# new: row 6, what a condition's evidence and its own cells say, held against the repository
def evidence_problem(name, cell, head):
    """None when the evidence names a file committed at head, a commit of this repository, or joint:<40 hex digits>, a
    commit of the joint repository, which nothing here can look up. Then c1c_rule_applied has to list the limits that
    failed, with the author's words if there's one, and build_reviewed has to name a commit whose code is head's."""
    ev = cell["evidence"]
    if not any(S.blob(head, p) is not None for p in _PATH.findall(ev)) and not any(
            len(sha) == 40 if joint else S.resolve(sha) for joint, sha in _COMMIT.findall(ev)):
        return "has evidence that names no file committed here, no commit of this repository and no joint:<commit>"
    if name == "c1c_rule_applied":
        lim = cell.get("failed_limits")
        if not isinstance(lim, list) or not all(isinstance(x, str) and x.strip() for x in lim):
            return "doesn't list the limits that failed ([] in failed_limits means none did)"
        if lim and S.approval_problem(cell.get("words")):
            return "says a limit failed, so it goes to the author, and its words cell %s" % S.approval_problem(
                cell.get("words"))
    if name == "build_reviewed":
        sha = S.resolve(str(cell.get("reviewed_commit") or "none"))
        if sha is None:
            return "names no reviewed_commit"
        other = [f for f in [FOLDER + "/" + n for n in MODULES] + [JOB_DIR + "/" + n for n in JOB_FILES]
                 if S.blob(sha, f) != S.blob(head, f)]
        if other:
            return "is about other code: %s changed since reviewed_commit" % ", ".join(other)
    return None


# changed from approvals_problems: rows 6 to 9, the part that needs only the repository
def approval_problems(appr, stage, allow_root, head):
    """[(row, why)] from approvals.json at HEAD."""
    out, cond = [], appr.get("conditions")
    for c in CONDITIONS:
        cell = (cond if isinstance(cond, dict) else {}).get(c)
        why = S.condition_problem(cell) or evidence_problem(c, cell, head)
        if why:
            out.append((6, "approvals.json: the condition %s %s" % (c, why)))
    paid = appr.get("paid_runs") if isinstance(appr.get("paid_runs"), dict) else {}
    why = S.approval_problem(paid.get("words"))
    if why:
        out.append((7, "approvals.json: paid_runs %s" % why))
    if not isinstance(paid.get("covers"), list) or stage not in paid["covers"]:
        out.append((7, "approvals.json: paid_runs doesn't cover %s" % stage))
    if paid.get("runs") != len(R.all_runs()) or paid.get("usd") != R.LIMIT_USD:
        out.append((7, "approvals.json: paid_runs names another number of runs or another ceiling"))
    down = appr.get("downloads") if isinstance(appr.get("downloads"), dict) else {}
    why = S.approval_problem(down.get("words"))
    if why:
        out.append((8, "approvals.json: downloads %s" % why))
    models = down.get("models") if isinstance(down.get("models"), list) else []
    models = [m for m in models if isinstance(m, dict)]
    have = sorted((str(m.get("repo")), str(m.get("revision"))) for m in models)
    size = [m.get("bytes") for m in models]
    if any(have != sorted(job_facts(m)[0]) for m in (J, E)) or down.get("packages") != UV_LOCK:
        out.append((8, "approvals.json: downloads doesn't name the models and the lock the jobs use"))
    if not all(type(b) is int for b in size) or not sum(size) == down.get("bytes_per_instance") == R.MODEL_BYTES:
        out.append((8, "approvals.json: the downloads' bytes don't add up"))
    if allow_root:
        why = S.root_consent_problem(appr)
        if why:
            out.append((9, why))
    return out


# ------------------------------------------------------------------------------------------
# what's under runs/j6/: rows 12 to 19. Reasons here can be sealed
# new
def decision_problems(rows):
    """A row of decisions.json that doesn't read refuses, so that a slip doesn't pass for a decision."""
    refs = {R.run_ref(r.stage, r.run_id, a) for r in R.all_runs() for a in (1, 2)}
    out = []
    for i, d in enumerate(rows):
        kind, ref, words = d.get("kind"), d.get("ref"), d.get("words")
        why = None
        if set(d) != {"kind", "ref", "words", "utc"} or S._parse_utc(d.get("utc")) is None:
            why = "isn't {kind, ref, words, utc}"
        elif kind in RUN_KINDS and (ref not in refs or (kind == "link_seen" and not str(ref).startswith("pilot"))):
            why = "names no run it can be about"
        elif kind in ("pilot_rule", "open_pilot") and not re.fullmatch(r"[0-9a-f]{64}", str(ref)):
            why = "names no verdict file's SHA-256"
        elif kind not in RUN_KINDS + ("pilot_rule", "open_pilot", "seal_ended"):
            why = "has a kind that isn't one"
        elif kind in HIS_KINDS and S.approval_problem(words):
            why = "holds words that %s" % S.approval_problem(words)
        elif not isinstance(words, str) or not words.strip() or (kind in DATED_KINDS and not S._has_date(words)):
            why = "has no words, or no date in them"
        if why:
            out.append("decisions.json row %d %s" % (i, why))
    return out


# new: row 12, beside j6_safety.chain_problems()
def record_problems(recs):
    out = []
    for r in recs:
        try:
            run = R.find(r.get("stage"), r.get("run_id"))
            ok = tuple(r) == RECORD_KEYS and r["attempt"] in (1, 2) and r["timer_min"] == R.TIMER_MIN[run.arm] \
                and r["s3_key"] == R.s3_key(run.stage, run.run_id, r["attempt"]) and r["arm"] == run.arm
        except KeyError:
            ok = False
        if not ok:
            out.append("the launch record of %s isn't one this launcher writes" % r.get("run_id"))
    firsts = {(r.get("stage"), r.get("run_id")) for r in recs if r.get("attempt") == 1}
    out += ["%s has a second launch record and no first one" % r.get("run_id") for r in recs
            if r.get("attempt") == 2 and (r.get("stage"), r.get("run_id")) not in firsts]
    return out


# new
def left_out(run):
    return any(R.decisions("leave_out", R.run_ref(run.stage, run.run_id, a)) for a in (1, 2))


# new: row 13
def first_attempts(stage, recs):
    """The batches of pilot or main that haven't launched, from the front of the list, without the runs left out."""
    gone = {(r["stage"], r["run_id"]) for r in recs}
    out = [tuple((r, 1) for r in b if (r.stage, r.run_id) not in gone and not left_out(r))
           for b in R.instances(stage)]
    return [b for b in out if b]


# new: row 19
def relaunches(recs):
    """(batches, why): the failed first attempts that may have their one relaunch now, in the order they failed, and
    why each other one may not (sealed)."""
    out, why = [], []
    for run in R.all_runs():
        o = R.outcome(run, recs)
        if o["state"] != "failed" or o["attempt"] != 1 or left_out(run):
            continue
        need, ref = R.relaunch_needs(o), R.run_ref(run.stage, run.run_id)
        if need and not R.decisions(need, ref):
            why.append("%s needs a %s row" % (ref, need))
        elif run.stage == "pilot" and any(r["stage"] != "pilot" for r in recs):
            why.append("%s: the main stage has started" % ref)
        elif run.stage != "pilot" and first_attempts("main", recs):
            why.append("%s waits until every first attempt has launched" % ref)
        else:
            st = json.loads(R.status_path(run.stage, run.run_id).read_text(encoding="utf-8"))
            out.append((str(st.get("ts") or ""), run.run_id, ((run, 1 + o["attempt"]),)))
    return [b for _, _, b in sorted(out, key=lambda x: x[:2])], why


# new: row 14
def unseen_results(recs):
    """run_ref()s of runs that a machine stopped but that left a result file --collect couldn't check. Someone has to
    look, or a relaunch would replace a finished run without a word."""
    out = []
    for run in R.all_runs():
        o = R.outcome(run, recs)
        if o["state"] == "failed" and o["rc"] in R.MACHINE_RC:
            st = R._read_json(R.status_path(run.stage, run.run_id, o["attempt"]), {})
            ref = R.run_ref(run.stage, run.run_id, o["attempt"])
            if st.get("s3_result_json") == "present" and not any(R.decisions(k, ref) for k in (
                    "failure_seen", "leave_out")):
                out.append(ref)
    return out


# new
def closed_ids(L, recs, hours):
    """The instances whose end may show (j6_safety.closed())."""
    return {i for i, rs in S.by_instance(recs).items() if S.closed(rs, hours, L.early_h)}


# new: row 15's first half
def uncollected(recs, over):
    """Run ids whose instance is in over and whose files --collect hasn't taken."""
    return [r["run_id"] for r in recs if r["instance_id"] in over
            and not R.status_path(r["stage"], r["run_id"], r["attempt"]).is_file()]


# new
def file_sha(path):
    """The SHA-256 of a file's bytes, a piece at a time. None if it isn't there."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
    except FileNotFoundError:
        return None
    return h.hexdigest()


# new: rows 15 and 16
def link_problems(recs, pins, why):
    """Each finished run has a row in reports/link.json for its present file (open), and each row is readable and has
    E1b's environment, or a decision about it (sealed)."""
    done = [(r, R.outcome(r, recs)) for r in R.all_runs()]
    done = [(r, o["attempt"]) for r, o in done if o["state"] == "finished"]
    if not done:
        return
    d = R._read_json(R.reports_dir() / "link.json", {})
    rows = d.get("rows") if isinstance(d, dict) and d.get("schema") == "j6.link/1" else None
    if not isinstance(rows, list) or not pins or d.get("reducer_sha256") != pins["j6_reduce.py"]:
        why.no(15, "reports/link.json isn't there or isn't the pinned reader's: run link_check.py")
        return
    by = {(x.get("stage"), x.get("run_id"), x.get("attempt")): x for x in rows if isinstance(x, dict)}
    for run, a in done:
        x, ref = by.get((run.stage, run.run_id, a)), R.run_ref(run.stage, run.run_id, a)
        if x is None or x.get("result_sha256") != file_sha(R.result_path(run.stage, run.run_id, a)):
            why.no(15, "%s has no row in reports/link.json for its present file: run link_check.py" % run.run_id)
            continue
        if x.get("readable") is not True and not R.decisions("failure_seen", ref):
            why.seal(16, "%s isn't readable" % ref)
        if run.arm == "constrained" and x.get("environment_matches") is not True \
                and not R.decisions("env_mismatch", ref):
            why.seal(16, "%s: the environment doesn't match E1b's" % ref)


# new: row 18
def gate_problems(recs, pins):
    """Why the 48 may not start, from reports/pilot_verdict.json. The verdict is trusted for the four answers of each
    count and for nothing that can be worked out here."""
    path = R.reports_dir() / "pilot_verdict.json"
    try:
        raw = path.read_bytes()
        v = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError):
        return ["reports/pilot_verdict.json isn't there or doesn't read"]
    if not isinstance(v, dict) or set(v) != VERDICT_KEYS or v["schema"] != "j6.pilot_verdict/1":
        return ["the verdict isn't a whole j6.pilot_verdict/1 file"]
    rows, want, out = v["runs"], R.pilot_runs(), []
    if not isinstance(rows, list) or not all(isinstance(x, dict) and set(x) == VERDICT_RUN_KEYS for x in rows) \
            or [(x["run_id"], x["task"], x["seed"]) for x in rows] != [(r.run_id, r.task, r.seed) for r in want]:
        return ["the verdict's runs aren't the registry's three"]
    if not pins or v["reducer_sha256"] != pins["j6_reduce.py"]:
        out.append("the verdict comes from another reducer")
    e1b = S.read_manifest(R.E1B_MAIN / "MANIFEST.sha256")
    rule, agree, passes = [], True, True
    for x, run in zip(rows, want):
        o = R.outcome(run, recs)
        ref = R.run_ref(run.stage, run.run_id, o["attempt"] or 1)
        if x["finished"] is not (o["state"] == "finished"):
            out.append("%s: the verdict is of another state of the runs" % ref)
            continue
        if not x["finished"]:
            rule.append("%s didn't finish" % ref)
            passes = False
            continue
        man, h = S.read_manifest(R.manifest_path(run.stage, o["attempt"])), R.e1b_run_id("judge", run.task, run.seed)
        sha = man.get(run.run_id + ".json")
        if x["attempt"] != o["attempt"] or sha is None or x["result_sha256"] != sha:
            out.append("%s: the verdict is of another file" % ref)
        if x["h_run_id"] != h or e1b.get(h + ".json") is None or x["h_sha256"] != e1b[h + ".json"]:
            out.append("%s: the verdict read another E1b file" % ref)
        fr, rhob = x["fr"], x["rhob"]
        if not all(isinstance(c, dict) and set(c) == set(RULES) and all(type(a) is bool for a in c.values())
                   for c in (fr, rhob)) or fr != rhob:
            out.append("%s: the two counts disagree, or one is missing" % ref)
            agree = passes = False
            continue
        if not fr["environment_matches"] or fr["failed_run_rule_fired"] or fr["late_acceptance_below_0.25"]:
            rule.append("%s: a pilot rule fired" % ref)
            passes = False
        if not fr["step0_link_holds"] and not R.decisions("link_seen", ref):
            out.append("%s: its step-0 link fails, with no link_seen row" % ref)
    if v["agree"] is not agree or v["passes"] is not passes:
        out.append("the verdict's own agree or passes isn't what its answers say")
    if rule and not R.decisions("pilot_rule", S.sha256(raw)):
        out += rule
    return out


# ------------------------------------------------------------------------------------------
# baking: row 10
# new
def bake_run(run, attempt, commit, out):
    """(job.py's path, provenance) of one run, from its job's own bake(), which also runs the job's own diff check."""
    if run.arm == "constrained":
        job, prov = J.bake(run.arm, run.task, run.seed, run.stage, commit, Path(out) / R.folder(run.stage, attempt))
    else:
        job, prov = E.bake(run.arm, run.task, run.seed, "main", commit, Path(out) / R.folder(run.stage, attempt))
    job = Path(job)
    if prov["run_id"] != run.run_id or S.sha256(job.read_bytes()) != prov["job_sha256"] \
            or S.sha256((job.parent / "job.py.lock").read_bytes()) != prov["lock_sha256"]:
        raise S.Refused("%s: bake() gave another run's files" % run.run_id)
    return job, prov


# new
def bake_problems(run, attempt, prov, recs, head):
    """The bake has the hashes of every earlier launch of the same job, a rerun has E1b's own job.py, and a relaunch
    has its first attempt's. A main run's template may differ from the pilot's if DEVIATIONS.md records that."""
    out, c = [], run.arm == "constrained"
    for r in recs:
        if (r["arm"] == "constrained") == c:
            out += ["%s: its %s isn't that of an earlier launch" % (run.run_id, k) for k in BAKE_KEYS
                    if r[k] != prov.get(k)
                    and not (k == "template_sha256" and (r["stage"], run.stage) == ("pilot", "main")
                             and recorded(head, "j6c_job.py", r[k], prov.get(k)))]
        if attempt == 2 and (r["stage"], r["run_id"], r["attempt"]) == (run.stage, run.run_id, 1) \
                and r["job_sha256"] != prov["job_sha256"]:
            out.append("%s: its job.py isn't its first attempt's" % run.run_id)
    if not c:
        e1b = R._read_json(R.E1B_LAUNCHES, [])
        was = {r.get("job_sha256") for r in e1b if r.get("run_id") == run.run_id and r.get("stage") == "main"}
        if was != {prov["job_sha256"]}:
            out.append("%s: its job.py isn't the one E1b launched" % run.run_id)
    return sorted(set(out), key=out.index)


# changed from launch_record: this launcher's keys
def new_record(run, attempt, prov):
    """The launch record, but for the five fields submit() fills in."""
    r = {"stage": run.stage, "attempt": attempt, "run_id": run.run_id, "arm": run.arm, "task": run.task,
         "seed": run.seed, "launch": run.launch, "host": run.host, "timer_min": R.TIMER_MIN[run.arm],
         "instance_type": S.ITYPE, "market": "on-demand", "s3_key": R.s3_key(run.stage, run.run_id, attempt)}
    r.update({k: prov.get(k) for k in ("git_commit", "job_sha256") + BAKE_KEYS})
    return {k: r.get(k) for k in RECORD_KEYS}


# new
def make_batch(stage, runs, baked):
    recs = tuple(new_record(run, a, baked[run, a][1]) for run, a in runs)
    ups = tuple((baked[run, a][0].parent / n, r["s3_key"] + "/" + n) for (run, a), r in zip(runs, recs)
                for n in S.JOB_FILES)
    if (J.UV_VERSION, J.UV_WHEEL_SHA256, list(J.RUN_ARGS)) != (E.UV_VERSION, E.UV_WHEEL_SHA256, list(E.RUN_ARGS)):
        raise S.Refused("the two jobs don't run under the same uv")
    ud = S.render(lane(), [(r["s3_key"][len(R.S3_ROOT) + 1:], r["timer_min"], r["job_sha256"]) for r in recs],
                  J.UV_VERSION, J.UV_WHEEL_SHA256, J.RUN_ARGS, job_facts(J)[1])
    return S.Batch(stage, recs, ups, ud)


# ------------------------------------------------------------------------------------------
# a launch
# new
class Ready:
    """What the checks worked out: the batches to start and the entry's fields."""
    batches, entry, recs, appr, regions = (), None, (), None, ()


# changed from guards: rows 1 to 8 and 10 to 19
def check_local(L, args, submit, out, why):
    """The checks that need only git and local files. Every reason goes into why."""
    got, head = Ready(), S.resolve("HEAD")
    if head is None:
        why.no(1, "HEAD doesn't resolve")
        return got
    why.no(1, *folder_problems(head))
    if not S.git_ignores("runs/j6/SEALED/launches.json"):
        why.no(11, "git doesn't ignore runs/j6/: add the line runs/j6/ to .git/info/exclude")
    if not submit and S.lock_path(L).exists():
        why.no(12, S.lock_text(L))
    recs, entries = S.read_state(L, "launches.json", list), S.read_state(L, "submits.json", list)
    rows = S.read_state(L, "decisions.json", list)
    broken = S.chain_problems(L, entries, recs) + record_problems(recs)
    why.no(12, *broken)
    pins, bad = pin_problems(head, entries)
    why.no(2, *bad)
    text, bad = plan_problems(pins)
    why.no(3, *bad)
    if text is not None:
        why.no(4, *bound_problems(text, pins, head, entries[0].get("head") if entries else None))
    why.no(5, *order_problems(pins, head))
    got.appr, bad = S.approvals_at_head(L)
    if bad:
        why.no(6, bad)
    else:
        for row, w in approval_problems(got.appr, args.command, args.allow_root, head):
            why.no(row, w)
    if broken:
        return got                  # nothing below can be worked out from records that don't hold together
    got.recs = recs
    why.seal(14, *decision_problems(rows))
    why.seal(14, *("%s stopped inside its job, and no row says someone looked" % x for x in R.unseen_failures(recs)))
    why.seal(14, *("%s left a result file that couldn't be checked, and no row says someone looked" % x
                   for x in unseen_results(recs)))
    late = uncollected(recs, closed_ids(L, recs, S.HOURS.load_instance_hours(L.state / "instance_hours.json")))
    if late:
        why.no(15, "collect these first (--collect): %s" % ", ".join(late))
    link_problems(recs, pins, why)
    if args.command == "relaunch":
        runs, waits = relaunches(recs)
        if not runs and not waits:
            why.no(19, "no failed first attempt can be relaunched")
        elif not runs:
            why.seal(19, *waits)
        else:
            for w in waits:
                S.report(L, "launch_notes.txt", "not in this relaunch: %s" % w)
    else:
        runs = first_attempts(args.command, recs)
        if not runs:
            why.no(13, "this stage has nothing left to launch")
    if args.command == "main" or any(run.stage != "pilot" for b in runs for run, _ in b):
        wait = R.unsettled("pilot")
        if wait:
            why.no(17, "the pilot isn't over: %s" % ", ".join(wait))
        elif not (R.reports_dir() / "pilot_verdict.json").is_file():
            why.no(18, "reports/pilot_verdict.json isn't there: run pilot_report.py")
        else:
            why.seal(18, *gate_problems(recs, pins))
    runs = runs[:min(args.max_instances or R.IN_FLIGHT_MAX, R.IN_FLIGHT_MAX)]
    commits = {}
    if args.command != "relaunch":
        sha = S.resolve(args.commit)
        if sha is None:
            why.no(1, "--commit doesn't resolve")
            return got
        if text is not None and sha not in text:
            why.no(4, "JOB_PINS.md doesn't name the commit %s" % sha)
        commits = {(run, a): sha for b in runs for run, a in b if run.arm == "constrained"}
    was = {(r["stage"], r["run_id"]): r["git_commit"] for r in recs if r["attempt"] == 1}
    for run, a in (x for b in runs for x in b):
        commits.setdefault((run, a), was.get((run.stage, run.run_id), R.E1B_COMMIT))
    for sha in sorted({c for (run, _), c in commits.items() if run.arm == "constrained"}):
        why.no(1, *commit_problems(sha, head))
    baked, failed = {}, set()
    for run, a in (x for b in runs for x in b):
        if (run.arm == "constrained") in failed:
            continue
        try:
            baked[run, a] = bake_run(run, a, commits[run, a], out)
            why.no(10, *bake_problems(run, a, baked[run, a][1], recs, head))
        except Exception as e:                  # one failure of a job is enough: its other runs fail the same way
            failed.add(run.arm == "constrained")
            why.no(10, "%s doesn't bake: %s: %s" % (run.run_id, type(e).__name__, str(e)[-600:]))
    if failed:
        return got
    try:
        got.batches = [make_batch(args.command, b, baked) for b in runs]
    except S.Refused as e:
        why.no(27, *e.why)
    verdict = R.reports_dir() / "pilot_verdict.json"
    n = 1 + sum(e.get("stage") == args.command for e in entries)
    got.entry = {"kind": "submit", "stage": args.command, "n": n, "utc": S._utc(), "head": head,
                 "commit": None if args.command == "relaunch" else S.resolve(args.commit),
                 "batches": [[r["run_id"] for r in b.records] for b in got.batches],
                 "plan_sha256": pins and pins["plan.sha256"],
                 "pins_sha256": S.sha256(S.blob(head, FOLDER + "/pins.json") or b""),
                 "approvals_sha256": S.sha256(S.blob(head, L.approvals) or b""),
                 "decisions_sha256": file_sha(L.state / "decisions.json"),
                 "pilot_verdict_sha256": None if args.command == "pilot" else file_sha(verdict),
                 "measured_h": None, "reserved_h": None, "limit_usd": L.limit_usd}
    return got


# changed from aws_guards: rows 9, 15 again, and 20 to 27
def check_aws(L, args, got, why):
    """The checks that ask AWS, all read-only but for a RunInstances --dry-run. -> survey()'s (info, hours)."""
    bad = S.env_problem()
    if bad:
        why.no(22, bad)
        return {}, {}
    S._CALLER["allow_root"] = bool(args.allow_root)     # check_local() has read the author's words for it
    try:
        S.check_caller()
    except S.Refused as e:
        why.no(9 if "root user" in e.why[0] else 22, *e.why)
        return {}, {}
    recs, info, hours = list(got.recs), {}, {}
    try:
        info, hours = S.survey(L, recs)
        acc = S.account(recs, hours, info, early_h=L.early_h)
        late = uncollected(recs, closed_ids(L, recs, hours))
        if late:
            why.no(15, "collect these first (--collect): %s" % ", ".join(late))
        why.no(20, *overdue_lines(recs, acc))
        room = S.line_problem(L, acc, S.bound_h(got.batches[0].records))
        if room:
            why.full(21, room)
            if not acc.alive and not late:
                money_question(L, recs, acc)
        got.entry.update(measured_h=round(acc.measured_h, 4), reserved_h=round(acc.reserved_h, 4))
        keys = [r["s3_key"] for b in got.batches for r in b.records]
        why.no(23, *S.role_problems(keys))
        there = S.s3_listing(L.s3_root)
        for k in keys:
            extra = sorted(x[len(k) + 1:] for x in there if x.startswith(k + "/")
                           and x[len(k) + 1:] not in S.JOB_FILES)
            if extra:
                why.no(24, "S3 already holds files of an instance under %s" % k)
        live = S.live_instances(L)
        why.no(25, *S.unrecorded_problems(recs, live), *S.revived_problems(hours, live))
        amis = {r: S.ami_problem(r) for r in S.REGION_ORDER}
        got.regions = tuple(r for r, w in amis.items() if w is None)
        if not got.regions:
            why.no(26, *amis.values())
        elif not any(S.quota_room(r) for r in got.regions):
            why.full(26, "no region has quota for one more instance")
        for r in got.regions:
            bad = S.dry_run_problem(L, r, got.batches[0])
            if bad:
                why.no(27, bad)
    except S.AwsError as e:
        S.report(L, "errors.txt", "%s: %s" % (type(e).__name__, e))
        why.no("AWS", "a check got no answer from AWS; the text is in %s/reports/errors.txt" % LABEL)
    return info, hours


# new
def overdue_lines(recs, acc):
    """The one thing said about a run beyond its word: an instance that has outlived its own shutdown costs money
    until someone ends it."""
    rs = S.by_instance(recs)
    return ["OVERDUE: %s in %s (%s) has outlived its own shutdown. End it: %s"
            % (i, rs[i][0]["region"], ", ".join(r["run_id"] for r in rs[i]), S.terminate_cmd(rs[i][0]["region"], i))
            for i in acc.overdue]


# new
def money_question(L, recs, acc):
    """The line refuses with nothing open: write the question for the author, and print only that it's there."""
    firsts, again = first_attempts("main", recs), relaunches(recs)[0]
    c, d = (sum(r.stage == s for b in firsts for r, _ in b) for s in ("main", "drift"))
    used, src = acc.measured_h * L.rate_usd_h, S.read_state(L, "instance_hours_source.json", dict)
    loose = [x["hours"] for x in src.values() if x.get("source") != "end"]
    need = used + L.s3_reserve_usd + sum(R.bound_usd([r.arm for r, _ in b]) for b in firsts + again)
    S.report(L, "money_question.txt",
             "J6a counts at USD %.2f of the %g, and %d of the 48 C runs and %d of the 6 reruns haven't launched. "
             "%s%sOne more C run could cost up to USD %.2f. May the line go up to USD %d so they can run, or should "
             "those triplets be reported as missing?"
             % (used, L.limit_usd, c, d,
                "USD %.2f of it is an upper bound, for %d instance(s) whose end nobody read in time. " % (
                    sum(loose) * L.rate_usd_h, len(loose)) if loose else "",
                "%d failed runs wait for their one relaunch. " % len(again) if again else "",
                R.bound_usd(["constrained"]), math.ceil(need)))
    S.say("%s/reports/money_question.txt is there: a question for the author" % LABEL)


# new
def next_launch(L, stage, info, regions):
    """Whether one more instance could launch now. Why not goes to the sealed notes."""
    recs = S.read_state(L, "launches.json", list)
    todo = relaunches(recs)[0] if stage == "relaunch" else first_attempts(stage, recs)
    if not todo:
        return False, "nothing is left in this stage's list"
    hours = S.HOURS.load_instance_hours(L.state / "instance_hours.json")
    acc = S.account(recs, hours, info, early_h=L.early_h)
    bad = S.line_problem(L, acc, R.bound_h([r.arm for r, _ in todo[0]]))
    if bad:
        return False, bad
    alive = {r: [i for i in acc.alive if S.by_instance(recs)[i][0]["region"] == r] for r in regions}
    return (True, None) if any(S.quota_room(r, alive[r]) for r in regions) else (False, "no quota")


# changed from main: the lock, and one path for the dry run and the launch
def launch(args):
    """A dry run, or with --submit the paid launch, under launch.lock."""
    L = now_lane()
    if not args.submit:
        return _launch(L, args)
    if not S.git_ignores("runs/j6/SEALED/launches.json"):
        raise S.Refused("git doesn't ignore runs/j6/: add the line runs/j6/ to .git/info/exclude")
    with S.held_lock(L):
        return _launch(L, args)


# new
def _launch(L, args):
    why = Reasons()
    with tempfile.TemporaryDirectory(prefix="j6_bake_") as out:
        got = check_local(L, args, args.submit, out, why)
        if why:
            why.tell(L)
            S.say("Nothing was launched, and AWS wasn't asked.")
            return 1
        info, hours = check_aws(L, args, got, why)
        if why:
            why.tell(L)
            S.say("Nothing was launched.")
            return 1
        if not args.submit:
            S.say("DRY RUN of %s: every check passed. A --submit would start up to %d instance(s), in this order:"
                  % (args.command, len(got.batches)))
            for b in got.batches:
                S.say("  %s   at most USD %.2f" % (" then ".join(r["run_id"] for r in b.records),
                                                   S.bound_h(b.records) * L.rate_usd_h))
            S.say("another launch now: yes")
            return 0
        if not (L.state / "README.md").exists():
            S.write_synced(L.state / "README.md", SEALED_README.encode("ascii"))

        def tell(batch, iid, region, latest):
            ids = " then ".join(r["run_id"] for r in batch.records)
            S.say("launched %s on %s in %s. Timers' bound so far: USD %.2f" % (
                ids, iid, region, S.committed_bound_usd(L, S.read_state(L, "launches.json", list))))
            S.report(L, "launch_notes.txt", "%s: its instance's time is up at %s" % (ids, latest))

        n, stop, detail = S.submit(L, got.entry, got.batches, hours, info, tell, got.regions, args.max_instances)
        S.say("%d instance(s) launched" % n)
        yes = (False, detail) if stop in ("line", "capacity") else next_launch(L, args.command, info, got.regions)
        if yes[0]:
            S.say("another launch now: yes")
        else:
            S.report(L, "launch_notes.txt", "stopped after %d (%s): %s" % (n, stop, yes[1]))
            S.say(NO_ROOM_TEXT)
        return 0


# ------------------------------------------------------------------------------------------
# --status
# new
def allow_root(args, L):
    """--allow-root for --settle, --status and --collect needs the author's words at HEAD too."""
    if args.allow_root:
        appr, bad = S.approvals_at_head(L)
        bad = bad or S.root_consent_problem(appr)
        if bad:
            raise S.Refused(bad)
    S._CALLER["allow_root"] = bool(args.allow_root)
    if not S.git_ignores("runs/j6/SEALED/launches.json"):
        raise S.Refused("git doesn't ignore runs/j6/: add the line runs/j6/ to .git/info/exclude")


# new
def fetch(key, folder):
    """An S3 object's bytes, by way of a file in folder. AwsError if it doesn't come."""
    path = Path(folder) / "part"
    if path.exists():
        path.unlink()
    rc, _, err = S.s3("cp", S.s3_uri(key), str(path))
    if rc != 0 or not path.is_file():
        raise S.AwsError("download of %s failed: %s" % (key, err.strip()[-300:]))
    return path.read_bytes()


# new
def word_of(r, there, td):
    """finished or failed, for a run whose instance is closed and that isn't collected yet."""
    key, rc = r["s3_key"] + "/", None
    if key + "status.json" in there:
        rc = (S.parse_status(fetch(key + "status.json", td), r["run_id"]) or {}).get("rc")
    if key + "result.json" not in there:
        return "failed"
    if rc is None and key + "MANIFEST.sha256" in there:         # collect_run() has the rule for a lost final status
        try:
            rc = 0 if "result.json" in S.read_manifest(fetch(key + "MANIFEST.sha256", td)) else None
        except ValueError:
            pass
    return "finished" if type(rc) is int and rc == 0 else "failed"


# changed: one word a run, where FR-1b's prints steps, times, rc and hours
def print_status(args):
    """A line for each run, its id and one of queued, running, finished and failed. A run is "running" until its
    instance is closed(), whatever EC2 says. The hours of ended instances go to the sealed file and aren't printed."""
    L = now_lane()
    allow_root(args, L)
    recs = S.read_state(L, "launches.json", list)
    info, hours = S.survey(L, recs)
    word, over = {(r.stage, r.run_id): R.outcome(r, recs)["state"] for r in R.all_runs()}, closed_ids(L, recs, hours)
    look = [r for r in recs if r["instance_id"] in over
            and not R.status_path(r["stage"], r["run_id"], r["attempt"]).is_file()]
    there = S.s3_listing(L.s3_root) if look else set()  # after the states, so an ended instance's files are in
    with tempfile.TemporaryDirectory(prefix="j6_status_") as td:
        for r in look:
            word[r["stage"], r["run_id"]] = word_of(r, there, td)
    for r in R.all_runs():
        S.say("%-6s %-46s %s" % (r.stage, r.run_id, word[r.stage, r.run_id]))
    S.say(", ".join("%d %s" % (list(word.values()).count(w), w) for w in ("queued", "running", "finished", "failed")))
    S.say("timers' bound of what has launched so far: USD %.2f" % S.committed_bound_usd(L, recs))
    for ln in overdue_lines(recs, S.account(recs, hours, info, early_h=L.early_h)):
        S.say(ln)
    if S.lock_path(L).exists():
        S.say("%s/launch.lock is there: a --submit is running, or one stopped" % LABEL)
    return 0


# new
def settle(args):
    """Asks EC2 about the instances that haven't ended and keeps the hours of those that have, in the sealed folder.
    It prints one line that never changes, so it can run on a clock without showing when a run finished. An instance
    that has outlived its bound still gets its OVERDUE line, since that costs money until someone ends it."""
    L = now_lane()
    allow_root(args, L)
    recs = S.read_state(L, "launches.json", list)
    info, hours = S.survey(L, recs)
    for ln in overdue_lines(recs, S.account(recs, hours, info, early_h=L.early_h)):
        S.say(ln)
    S.say(SETTLED_TEXT)
    return 0


# ------------------------------------------------------------------------------------------
# --collect
# new
def own_minutes(boot, run_id):
    """(start, end, minutes) of a run from its lines in boot.log. minutes is None when they don't give one."""
    seen = {"start": set(), "end": set()}
    for ln in (boot or b"").decode("utf-8", "replace").splitlines():
        m = re.fullmatch(r"(\S+): (start|end rc=\S+) (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)", ln.strip())
        if m and m.group(1) == run_id:
            seen[m.group(2).split()[0]].add(m.group(3))
    if len(seen["start"]) != 1 or len(seen["end"]) != 1:
        return None, None, None
    a, b = seen["start"].pop(), seen["end"].pop()
    gap = S._parse_utc(b) - S._parse_utc(a)
    return a, b, round(gap / timedelta(minutes=1), 2) if gap >= timedelta(0) else None


# new
def collect_run(L, r, there, info, hours, td):
    """One run's files from S3 into the sealed folder, its status copy last. -> {name: "ok" or "missing"}."""
    rid, stage, a = r["run_id"], r["stage"], r["attempt"]
    names = ("status.json", "result.json", "result_partial.json", "job.log", "boot.log", "MANIFEST.sha256")
    got = {n: fetch("%s/%s" % (r["s3_key"], n), td) for n in names if "%s/%s" % (r["s3_key"], n) in there}
    try:
        listed = S.read_manifest(got["MANIFEST.sha256"]) if "MANIFEST.sha256" in got else None
    except ValueError:
        raise S.Refused("%s: its MANIFEST.sha256 doesn't read" % rid) from None
    bad = [n for n, h in (listed or {}).items() if n in got and S.sha256(got[n]) != h]
    if bad:
        raise S.Refused("%s: a file isn't the one its MANIFEST.sha256 names. Run --collect again" % rid)
    st = S.parse_status(got["status.json"], rid) if "status.json" in got else None
    rc, rc_from = st["rc"] if st else None, "status.json"
    if rc is None:              # the instance lists a result.json only once its job has ended with rc 0
        whole = "result.json" in got and "result.json" in (listed or {})        # and its hash was checked above
        rc, rc_from = (0, "MANIFEST.sha256") if whole else ("lost", None)
    start, end, minutes = own_minutes(got.get("boot.log"), rid)
    ok = type(rc) is int and rc == 0
    ts = st["ts"] if st and st["ts"] else None
    x, t = info.get(r["instance_id"], {}), S._parse_utc(r["submitted_utc"])
    if rc == "lost" and t:                      # when its instance ended, for the order of the relaunches
        ts = S._utc(x.get("end") or t + timedelta(hours=float(hours[r["instance_id"]]["hours"])))
    status = {"run_id": rid, "step": st["step"] if st else None, "rc": rc, "ts": ts,
              "s3_result_json": "present" if "result.json" in got else "absent",
              "s3_result_partial": "present" if "result_partial.json" in got else "absent",
              "s3_job_log": "present" if "job.log" in got else "absent", "start_utc": start, "end_utc": end,
              "minutes": minutes,
              "timer_stop": rc == 124 or (rc == 137 and minutes is not None and minutes >= r["timer_min"]),
              "instance_state": x.get("state") or "ended", "rc_from": rc_from}
    where = {"result.json": R.result_path(stage, rid, a) if ok else
             R.partial_path(stage, rid, a) if "result_partial.json" not in got else None,
             "result_partial.json": R.partial_path(stage, rid, a), "job.log": R.log_path(stage, rid, a),
             "boot.log": R.boot_log_path(stage, rid, a),
             "MANIFEST.sha256": R.log_path(stage, rid, a).with_name(rid + ".instance.sha256")}
    files = {where[n]: b for n, b in got.items() if where.get(n)}
    last = R.status_path(stage, rid, a)
    for p, b in files.items():
        if p.exists() and file_sha(p) != S.sha256(b):
            raise S.Refused("%s: a collected file has other bytes than S3's" % rid)
    for p, b in files.items():
        if not p.exists():
            S.write_synced(p, b)
    files[last] = S._json_bytes(status)
    man = R.manifest_path(stage, a)
    rel = {p: p.relative_to(man.parent).as_posix() for p in files}
    S.write_manifest(man, {rel[p]: S.sha256(b) for p, b in files.items()},
                     () if listed is not None else ("%s: the instance left no MANIFEST.sha256" % rid,), (rel[last],))
    S.write_synced(last, files[last])
    if any(file_sha(p) != S.sha256(b) for p, b in files.items()):
        raise S.Refused("%s: a file doesn't read back as written" % rid)
    return {n: "ok" if n in got else "missing" for n in ("result.json", "job.log", "boot.log", "status.json")}


# changed: only ended instances, with their own manifests, and no hours or rc on stdout
def collect(args):
    """Take every run whose instance is closed() and that isn't collected yet."""
    L = now_lane()
    allow_root(args, L)
    recs = S.read_state(L, "launches.json", list)
    info, hours = S.survey(L, recs)
    over = closed_ids(L, recs, hours)
    todo = [r for r in recs if r["instance_id"] in over
            and not R.status_path(r["stage"], r["run_id"], r["attempt"]).is_file()]
    if not todo:
        S.say("nothing to collect: no instance's time has run out since the last --collect")
        return 0
    lock, failed = L.state / "collect.lock", 0
    try:
        os.close(os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        raise S.Refused("%s/collect.lock exists: another --collect is running, or one stopped. If none is running, "
                        "delete it" % LABEL) from None
    try:
        there = S.s3_listing(L.s3_root)
        with tempfile.TemporaryDirectory(prefix="collect-", dir=str(L.state)) as td:
            for r in todo:
                try:
                    names = collect_run(L, r, there, info, hours, td)
                    S.say("%s: %s" % (r["run_id"], ", ".join("%s %s" % x for x in names.items())))
                except S.Refused as e:
                    failed += 1
                    S.say("NOT COLLECTED: %s" % "; ".join(e.why))
    finally:
        lock.unlink()
    S.say("%d run(s) collected. Next: python -B %s/link_check.py" % (len(todo) - failed, FOLDER))
    return 1 if failed else 0


# ------------------------------------------------------------------------------------------
# --plan
# new
def print_plan(show):
    """The 57 runs in order and the hard bounds. No git, no AWS, and nothing under runs/ is read."""
    S.say("J6a: %d runs. Timers: C %d min, rerun %d min, stall %d min, kill %d s.\nInstances: %s, on demand, one C "
          "run each.\n" % (len(R.all_runs()), R.TIMER_MIN["constrained"], R.TIMER_MIN["judge"], R.STALL_MIN,
                       S.KILL_AFTER_S, S.ITYPE))
    S.say("%-6s %5s  %-46s %5s  %s" % ("stage", "place", "run", "timer", "instance's hard bound"))
    for stage in ("pilot", "main"):
        for b in R.instances(stage):
            arms = [r.arm for r in b]
            for k, r in enumerate(b):
                S.say("%-6s %5d  %-46s %5d  %s" % (
                    r.stage, r.launch, r.run_id, R.TIMER_MIN[r.arm],
                    "%.2f h, USD %.2f" % (R.bound_h(arms), R.bound_usd(arms)) if k == 0
                    else "the same instance, after its rerun"))
    S.say("\nhard bounds")

    def line(name, batches):
        arms = [[r.arm for r in b] for b in batches]
        S.say("  %-48s %3d  %7.2f h  USD %7.2f" % (name, len(arms), sum(map(R.bound_h, arms)),
                                                   sum(map(R.bound_usd, arms))))
    main, d = R.instances("main"), R.drift_runs()[0]
    line("pilot", R.instances("pilot"))
    line("main, first submit of %d" % R.IN_FLIGHT_MAX, main[:R.IN_FLIGHT_MAX])
    line("main, each later C run alone", [next(b for b in main if len(b) == 1)])
    line("main, each later C run with a rerun", [next(b for b in main if len(b) == 2)])
    line("relaunch of a C run", [(R.main_runs()[0],)])
    line("relaunch of a rerun, alone", [(d,)])
    S.say("  %-48s                  USD %7.2f" % ("everything together, relaunches included, by the line",
                                                  R.LIMIT_USD))
    S.say("  The line counts ended instances at their hours and every other one at its hard bound, at USD %.6f an "
          "hour,\n  with USD %.2f kept back for S3. At most %d instances are alive at once."
          % (R.RATE_USD_H, R.S3_RESERVE_USD, R.IN_FLIGHT_MAX))
    if show:
        host = next(b for b in main if len(b) == 2)
        fake = [("%s/%s" % (r.stage, r.run_id), R.TIMER_MIN[r.arm], "0" * 64) for r in host]
        S.say("\nuser data of a host's instance, with zeros for the two job.py hashes, which bake() gives:\n")
        S.say(S.render(lane(), fake, J.UV_VERSION, J.UV_WHEEL_SHA256, J.RUN_ARGS, job_facts(J)[1]))
    return 0


# ------------------------------------------------------------------------------------------
# changed: this launcher's modes
def parse_args(argv):
    ap = argparse.ArgumentParser(prog="launch_j6_aws.py", allow_abbrev=False,
                                 description="J6a's launcher. Only --submit spends. See README.md.")
    ap.add_argument("command", nargs="?", choices=COMMANDS)
    ap.add_argument("--plan", action="store_true", help="print the 57 runs and the hard bounds; no git, no AWS")
    ap.add_argument("--show-userdata", action="store_true", help="with --plan: the user data too")
    ap.add_argument("--settle", action="store_true", help="keep the hours of what has ended; says nothing about it")
    ap.add_argument("--status", action="store_true", help="one word a run")
    ap.add_argument("--collect", action="store_true", help="take the files of every run whose instance has ended")
    ap.add_argument("--commit", help="pilot and main: the commit to bake from, HEAD or an ancestor of it")
    ap.add_argument("--submit", action="store_true", help="SPENDS: launch; without it, a dry run")
    ap.add_argument("--max-instances", type=int, metavar="K", help="start at most K instances")
    ap.add_argument("--allow-root", action="store_true", help="the caller may be root, if the author said so")
    a = ap.parse_args(argv)
    if sum(map(bool, (a.command, a.plan, a.settle, a.status, a.collect))) != 1:
        ap.error("give one of pilot, main, relaunch, --plan, --settle, --status and --collect")
    if (a.command in ("pilot", "main")) != (a.commit is not None):
        ap.error("pilot and main need --commit, and nothing else takes it")
    if not a.command and (a.submit or a.max_instances is not None):
        ap.error("--submit and --max-instances go with a stage")
    if a.show_userdata and not a.plan or a.allow_root and a.plan:
        ap.error("--show-userdata goes with --plan, and --allow-root doesn't")
    if a.max_instances is not None and a.max_instances < 1:
        ap.error("--max-instances is at least 1")
    return a


# changed: every error's text goes to the sealed folder
def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        if args.plan:
            return print_plan(args.show_userdata)
        return (settle if args.settle else print_status if args.status else collect if args.collect else launch)(args)
    except S.Refused as e:
        for w in e.why:
            S.say("REFUSE: %s" % w)
        return 1
    except KeyboardInterrupt:
        S.say("stopped by Ctrl+C")
        return 130
    except Exception as e:
        try:
            S.report(lane(), "errors.txt", "%s: %s" % (type(e).__name__, e))
            S.say("%s: the text is in %s/reports/errors.txt" % (type(e).__name__, LABEL))
        except Exception:
            S.say("%s, and its text couldn't be written" % type(e).__name__)
        return 1


if __name__ == "__main__":
    sys.exit(main())

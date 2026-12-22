import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""The launcher of J6's scoring job: the plan, the dry run, the one paid launch, the status and the collection.

    python -B experiments/j6_first8/launch_first8_aws.py --plan [--show-userdata]
    python -B experiments/j6_first8/launch_first8_aws.py --commit C [--submit] [--allow-root]
    python -B experiments/j6_first8/launch_first8_aws.py --status [--allow-root]
    python -B experiments/j6_first8/launch_first8_aws.py --collect [--allow-root]

Only --submit spends. With --commit alone it's a dry run, which makes every check and starts nothing. The checks, the
order of steps and the files are in README.md, the job is first8_job.py, and the safety code is J6's own
(j6_launch/j6_safety.py), imported as it is on disk. With --commit, a file that isn't the committed one is refused
before any AWS call. --status and --collect don't check that.

THE SEAL. What J6's constrained runs did is sealed, and so is what this job finds, how long it took and how many runs
it covers. For the job this script prints one word: queued, running, ended, finished or failed. An instance that
ended still shows as running until its hard bound has passed, unless it ended before the job can have finished. A
machine that's up can add a line, OVERDUE or NO SIGN, with the command that ends it. A refusal that rests on a sealed
thing prints one fixed line, and its reason goes to reports/ in this job's own sealed folder, which is never
committed. This script reads J6's records and never writes one.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. That covers the timer, the rule on a second launch, the room left for J6's reruns, and every fixed line.
"""
import argparse
import hashlib
import json
import re
import tempfile
from datetime import timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "j6_constrained_twin", HERE.parent / "j6_launch", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import first8_job as Q  # noqa: E402
import j6_registry as R  # noqa: E402
import j6_safety as S  # noqa: E402
import j6c_job as J  # noqa: E402

FOLDER = "experiments/j6_first8"
ME, JOB = FOLDER + "/launch_first8_aws.py", FOLDER + "/first8_job.py"
LABEL = "runs/j6/SEALED/first8"
# JOB_PINS.md has to name these with their hashes. The last four are J6's, imported or baked in here
PINNED = (JOB, ME, "experiments/j6_launch/j6_safety.py", "experiments/j6_launch/j6_registry.py", J.TEMPLATE_PATH,
          J.J6_LOGIC_PATH)
J6_PINS = "experiments/j6_launch/pins.json"     # it names the reader that link.json's rows have to come from
READ_TOO = (S.FR1_LAUNCHER, S.HOURS_MODULE, J.LOCK_PATH, J6_PINS)   # read here or by those four: checked as well
RUN_ID, STAGE = "first8", "score"
TIMER_MIN = 90                  # the job's own timer. README.md has the arithmetic
EARLY_H = 0.02                  # hours from launch, 72 s: too short to start and load the judge, however few the runs
LIMIT_USD, S3_RESERVE_USD = 5.0, 0.10       # the author's ceiling for this step, and what's kept back for S3
JUDGE = {"repo": "Qwen/Qwen2.5-0.5B-Instruct", "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
         "bytes": 999586347}
FROM_S3 = ("status.json", "result.json", "result_partial.json", "job.log", "boot.log", "MANIFEST.sha256")

SEALED_TEXT = "REFUSE: a sealed check failed. The reason is in %s/reports/launch_notes.txt" % LABEL
LOOK_TEXT = "LOOK: a step-0 check didn't hold. Somebody has to read %s/CHECKS.json before the file is used" % LABEL


def lane():
    """This job, as j6_safety.py takes one: its own folder, S3 prefix, tag, lock, ledger and ceiling."""
    return S.Lane(name="J6's scoring job", launcher=ME, state=R.SEALED / "first8", label=LABEL,
                  s3_root="e1/j6_first8", project="flight-recorder-j6-first8", stages=(STAGE,), limit_usd=LIMIT_USD,
                  rate_usd_h=R.RATE_USD_H, s3_reserve_usd=S3_RESERVE_USD, in_flight_max=1,
                  approvals=FOLDER + "/approvals.json", early_h=EARLY_H)


class Reasons(list):
    """Every reason not to launch, as (sealed, text). An open one is printed. Any sealed one prints one fixed line."""

    def no(self, *why):
        self.extend((False, w) for w in why if w)

    def seal(self, *why):
        self.extend((True, w) for w in why if w)

    def tell(self, L):
        for sealed, w in self:
            if sealed:
                S.report(L, "launch_notes.txt", "refused: %s" % w)
            else:
                S.say("REFUSE: %s" % w)
        if any(sealed for sealed, _ in self):
            S.say(SEALED_TEXT)
        S.say("Nothing was launched.")


# ------------------------------------------------------------------------------------------
# what's committed, pinned and approved
def code_problems(head, sha):
    """This folder and J6's files as they are at HEAD, and the pinned ones at --commit too."""
    out, mine = [], S.tree_files(head, FOLDER)
    want = sorted(set(mine) | set(PINNED + READ_TOO) | {FOLDER + "/" + n for n in ("approvals.json", "pins.json")})
    out += ["%s: %s" % (f, w) for f in want for w in [S.same_as_commit(f, head)] if w]
    here = [p.relative_to(S.ROOT).as_posix() for p in sorted((S.ROOT / FOLDER).rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts]
    out += ["%s isn't committed" % f for f in here if f not in want]
    if sha is None or not S.in_history(sha):
        return out + ["--commit isn't HEAD or an ancestor of it"]
    return out + ["%s at --commit isn't the one at HEAD" % f for f in PINNED + READ_TOO
                  if S.blob(sha, f) != S.blob(head, f)]


def pin_problems(L, head, sha):
    """pins.json at HEAD names the joint repository's commit and the hash of a JOB_PINS.md, that file is in this job's
    own sealed folder, and it names --commit and every pinned file with its hash."""
    try:
        d = json.loads(S.blob(head, FOLDER + "/pins.json") or b"")
        cells = d["joint_commit"], d["job_pins_sha256"]
    except (ValueError, KeyError, TypeError):
        return ["pins.json doesn't read at HEAD"]
    if not re.fullmatch(r"[0-9a-f]{40}", str(cells[0])) or not re.fullmatch(r"[0-9a-f]{64}", str(cells[1])):
        return ["pins.json: a cell is empty or isn't a hash, so this job isn't frozen"]
    path = L.state / "pinned" / "JOB_PINS.md"
    if not path.is_file():
        return ["%s/pinned/JOB_PINS.md isn't there" % LABEL]
    if S._lf_sha(path.read_bytes()) != cells[1]:
        return ["%s/pinned/JOB_PINS.md isn't the file pins.json names" % LABEL]
    text = path.read_text(encoding="utf-8")
    named = {f: h for h, f in re.findall(r"(?m)^([0-9a-f]{64})  (\S+)$", text)}
    out = [] if sha and re.search(r"(?m)^Commit %s$" % sha, text) else ["JOB_PINS.md doesn't name --commit"]
    return out + ["JOB_PINS.md doesn't name %s with its hash" % f for f in PINNED
                  if named.get(f) != S._lf_sha(S.blob(head, f) or b"")]


def approval_problems(L, allow_root):
    appr, bad = S.approvals_at_head(L)
    if bad:
        return [bad]
    cell = {k: appr[k] if isinstance(appr.get(k), dict) else {} for k in ("scoring", "downloads")}
    out = ["approvals.json: %s %s" % (k, S.approval_problem(c.get("words"))) for k, c in cell.items()
           if S.approval_problem(c.get("words"))]
    if cell["scoring"].get("usd") != LIMIT_USD:
        out.append("approvals.json: scoring names another ceiling")
    if {k: cell["downloads"].get(k) for k in JUDGE} != JUDGE or cell["downloads"].get("packages") != J.LOCK_PATH:
        out.append("approvals.json: downloads doesn't name the judge and the lock the job uses")
    return out + ([S.root_consent_problem(appr)] if allow_root else [])


# ------------------------------------------------------------------------------------------
# J6's runs, from its registry and records. Read only
def raw_runs():
    """([[run id, task, seed, S3 key, SHA-256]], {run id: why it has none}, [why not to launch]) of the 48 main C
    runs, by task and seed. Refused while one isn't settled, collected and read by link_check.py, in a text that names
    no run. The third list's texts name one, so they're sealed. link_check.py also says "not readable" after a passing
    error of its own, and this job runs once, so a finished run is left out only after somebody has looked at why."""
    if R.unsettled("main"):
        raise S.Refused("J6's 48 main runs aren't all settled and collected yet")
    link, recs, runs, missing, unread = R._read_json(R.reports_dir() / "link.json", {}), R.launches(), [], {}, []
    theirs = "j6.link/1", json.loads((S.ROOT / J6_PINS).read_bytes())["j6_reduce.py"]
    ours = (link.get("schema"), link.get("reducer_sha256")) == theirs      # another reader's rows count for nothing
    rows = {(x["stage"], x["run_id"]): x for x in link["rows"]} if ours else {}
    for run in sorted(R.main_runs(), key=lambda r: (r.task, r.seed)):
        o = R.outcome(run, recs)
        if o["state"] != "finished":
            missing[run.run_id] = "no result: %s" % o["state"]
            continue
        sha = S.sha256(R.result_path("main", run.run_id, o["attempt"]).read_bytes())
        if S.read_manifest(R.manifest_path("main", o["attempt"])).get(run.run_id + ".json") != sha:
            raise S.Refused("a raw file isn't the one its MANIFEST.sha256 names")
        row = rows.get(("main", run.run_id))
        if row is None or (row["attempt"], row["result_sha256"]) != (o["attempt"], sha):
            raise S.Refused("link.json doesn't cover every finished main run: run J6's link_check.py first")
        if row["readable"] is not True:         # then J6's export has no row for it, and a line here would stop RHOB
            missing[run.run_id] = "the analysis's reader doesn't take its file"
            ref = R.run_ref("main", run.run_id, o["attempt"])
            if not any(S._has_date(str(d["words"])) for d in R.decisions("failure_seen", ref)):
                unread.append("%s isn't readable, and J6's decisions.json has no dated failure_seen row for it. If "
                              "the file is good, take its row out of link.json and run link_check.py again" % ref)
            continue
        key = R.s3_key("main", run.run_id, o["attempt"]) + "/result.json"
        runs.append([run.run_id, run.task, run.seed, key, sha])
    return runs, missing, unread


# ------------------------------------------------------------------------------------------
# the bake and the user data
def assemble(c_job, own, runs, s3_root):
    """The job's text, from one of C's baked jobs and first8_job.py. C's lines come whole and in their order."""
    def at(mark):
        if c_job.count(mark) != 1:
            raise S.Refused("C's job has %d places that say %r" % (c_job.count(mark), mark))
        return c_job.index(mark)
    who, small = at("ARM, TASK, SEED, STAGE, RUN_ID = "), at("scorer_small = JudgeScorer(")
    parts = [c_job[:who], 'STAGE, RUN_ID = "%s", "%s"' % (STAGE, RUN_ID),
             c_job[c_job.index("\n", who):at("# J6-BEGIN config")],
             c_job[at("def _versions():"):at("scorer_big = JudgeScorer(")],
             c_job[small:c_job.index("\n", small) + 1],
             "S3_ROOT = %s\nRUNS = %s\n" % (json.dumps(s3_root), json.dumps(runs)), own]
    text = "".join(parts)
    compile(text, "job.py", "exec")             # fail here, not on the instance
    text.encode("ascii")
    return text


def bake(sha, runs, out):
    """job.py and job.py.lock in a folder under out, from the files at --commit. -> (that folder, the hashes)."""
    path, prov = J.bake("constrained", R.TASKS[0], R.SEEDS[0], "main", sha, out)
    own = J._blob(sha, JOB)
    path.write_bytes(assemble(path.read_text(encoding="ascii"), own.decode("ascii"), runs,
                              S.s3_uri("").rstrip("/")).encode("ascii"))
    return path.parent, {"git_commit": sha, "job_sha256": S.sha256(path.read_bytes()),
                         "template_sha256": S.sha256(own), "package_sha256": prov["package_sha256"],
                         "lock_sha256": prov["lock_sha256"]}


def user_data(L, attempt, job_sha256, **over):
    """j6_safety's user data. Its first command sets the shutdown timer. Here the instance powers off at once if that
    command fails."""
    ud = S.render(L, [("a%d/%s" % (attempt, RUN_ID), TIMER_MIN, job_sha256)], J.UV_VERSION, J.UV_WHEEL_SHA256,
                  J.RUN_ARGS, over.pop("result_path", "/tmp/result.json"), **over)
    timer = "#!/bin/bash\nshutdown -h +%d " % (TIMER_MIN + S.BACKSTOP_PAD_MIN)
    if not ud.startswith(timer):
        raise S.Refused("the user data doesn't start with its shutdown timer")
    ud = timer + "|| { shutdown -h now || poweroff; exit 1; } " + ud[len(timer):]
    if len(ud.encode("ascii")) >= S.USERDATA_MAX:
        raise S.Refused("the user data isn't under EC2's %d bytes" % S.USERDATA_MAX)
    return ud


# ------------------------------------------------------------------------------------------
# a launch
def word_of(L, rec, hours):
    """The one word that may be said of a launch."""
    st = R._read_json(L.state / ("a%d" % rec["attempt"]) / "status.json", None)
    if st is not None:
        return "finished" if st["rc"] == 0 else "failed"        # collect() writes a 0 only once FIRST8.jsonl is there
    return "ended" if S.closed([rec], hours, L.early_h) else "running"


def again_problems(L, recs, hours):
    """A second launch waits until the first is collected and failed, and someone wrote down that they looked at why.
    The money line then says whether there's room for it."""
    if not recs:
        return None, None
    word = word_of(L, recs[-1], hours)
    if word == "finished":
        return "the job has run, and FIRST8.jsonl is there. It runs once", None
    if word != "failed":
        return "the last launch is %s: wait until it has ended, then --collect" % word, None
    ref = "a%d" % recs[-1]["attempt"]
    seen = [d for d in S.read_state(L, "decisions.json", list) if d.get("ref") == ref
            and S._has_date(str(d.get("words")))]
    return None, None if seen else "%s failed, and decisions.json has no dated row that says someone looked" % ref


def check_local(L, args, out, why):
    """The checks that need only git and local files. -> (records, batch, entry), or None when one failed."""
    head, sha = S.resolve("HEAD"), S.resolve(args.commit)
    if head is None:
        return why.no("HEAD doesn't resolve")
    why.no(*code_problems(head, sha), *pin_problems(L, head, sha), *approval_problems(L, args.allow_root))
    if not args.submit and S.lock_path(L).exists():
        why.no(S.lock_text(L))
    recs, entries = S.read_state(L, "launches.json", list), S.read_state(L, "submits.json", list)
    why.no(*S.chain_problems(L, entries, recs))
    if why:
        return None                 # nothing of J6's is read, and nothing is baked, from code that isn't the pinned
    open_, sealed = again_problems(L, recs, S.HOURS.load_instance_hours(L.state / "instance_hours.json"))
    why.no(open_)
    why.seal(sealed)
    try:
        runs, missing, unread = raw_runs()
        why.seal(*unread)
        Q.check_runs(runs)
    except S.Refused as e:
        return why.no(*e.why)
    except Q.Stop as e:
        return why.seal(str(e))
    try:
        folder, prov = bake(sha, runs, out)
    except (S.Refused, RuntimeError, ValueError, SyntaxError) as e:
        return why.no("the job doesn't bake: %s" % e)
    attempt = len(recs) + 1
    key = "%s/a%d/%s" % (L.s3_root, attempt, RUN_ID)
    rec = dict({"stage": STAGE, "attempt": attempt, "run_id": RUN_ID, "timer_min": TIMER_MIN, "s3_key": key,
                "instance_type": S.ITYPE, "market": "on-demand"}, **prov)
    batch = S.Batch(STAGE, (rec,), tuple((folder / n, key + "/" + n) for n in S.JOB_FILES),
                    user_data(L, attempt, prov["job_sha256"]))
    entry = {"kind": "submit", "stage": STAGE, "n": len(entries) + 1, "utc": S._utc(), "head": head, "commit": sha,
             "batches": [[RUN_ID]], "runs": runs, "missing": missing, "limit_usd": L.limit_usd,
             "pins_sha256": S.sha256(S.blob(head, FOLDER + "/pins.json")),
             "approvals_sha256": S.sha256(S.blob(head, L.approvals))}
    return None if why else (recs, batch, entry)


def check_aws(L, args, recs, batch, why):
    """The checks that ask AWS: read-only calls and a RunInstances --dry-run. -> (info, hours, regions)."""
    S._CALLER["allow_root"] = bool(args.allow_root)     # check_local() has read the author's words for it
    S.check_caller()
    info, hours = S.survey(L, recs)
    acc = S.account(recs, hours, info, early_h=L.early_h)
    why.no(*overdue_lines(recs, acc))
    why.seal(S.line_problem(L, acc, S.bound_h(batch.records)))
    key = batch.records[0]["s3_key"]
    why.no(*S.role_problems([key, R.S3_ROOT]))
    if {k[len(key) + 1:] for k in S.s3_listing(key)} - set(S.JOB_FILES):
        why.no("S3 already holds files of an instance under this launch's folder")
    live = S.live_instances(L)
    why.no(*S.unrecorded_problems(recs, live))
    why.no(*(w.replace("--settle", "--status") for w in S.revived_problems(hours, live)))   # --settle is J6's alone
    need = 1 + len(R.unsettled("drift"))            # this instance never takes the place of a rerun J6 still owes
    regions = tuple(r for r in S.REGION_ORDER if S.ami_problem(r) is None and S.quota_room(r) >= need)
    if not regions:
        why.no("no region has the AMI and room for this instance beside the reruns J6 may still launch")
    why.no(*(S.dry_run_problem(L, r, batch) for r in regions))
    return info, hours, regions


def launch(args):
    """A dry run, or with --submit the paid launch, under this job's own launch.lock."""
    L = lane()
    ignored(L)
    if not args.submit:
        return _launch(L, args)
    with S.held_lock(L):
        return _launch(L, args)


def _launch(L, args):
    why = Reasons()
    with tempfile.TemporaryDirectory(prefix="first8_bake_") as out:
        got = check_local(L, args, out, why)
        if got:
            recs, batch, entry = got
            info, hours, regions = check_aws(L, args, recs, batch, why)
        if why:
            why.tell(L)
            return 1
        cost = "at most USD %.2f" % (S.bound_h(batch.records) * L.rate_usd_h)
        if not args.submit:
            S.say("DRY RUN: every check passed. --submit would start one %s, %s" % (S.ITYPE, cost))
            return 0
        n, stop, detail = S.submit(L, entry, [batch], hours, info, lambda b, iid, region, latest: S.say(
            "launched %s on %s in %s: %s, and its time is up at %s\nLook again in 15.5 min (--status). To end it by "
            "hand: %s" % (RUN_ID, iid, region, cost, latest, S.terminate_cmd(region, iid))), regions)
        if not n:
            S.report(L, "launch_notes.txt", "nothing started (%s): %s" % (stop, detail))
            S.say("no instance started: no capacity, or no room. Try again later")
        return 0 if n else 1


def overdue_lines(recs, acc):
    """An instance that has outlived its own shutdown costs money until someone ends it."""
    where = {r["instance_id"]: r["region"] for r in recs}
    return ["OVERDUE: %s in %s has outlived its own shutdown. End it: %s"
            % (i, where[i], S.terminate_cmd(where[i], i)) for i in acc.overdue]


def no_sign_line(rec, hours, acc):
    """The instance uploads status.json soon after its boot, and never without its shutdown timer set. One that's
    still up without that file after the boot slack may have no timer, and then nothing but a person ends it."""
    iid, t = rec["instance_id"], S._parse_utc(rec["submitted_utc"])
    if S.hours_final(hours, iid) or iid in acc.overdue or t and S._now() - t < timedelta(minutes=S.BOOT_SLACK_MIN) \
            or rec["s3_key"] + "/status.json" in S.s3_listing(rec["s3_key"]):
        return None
    return ("NO SIGN of a shutdown timer on %s in %s. If a look 5 min from now says so too, end it: %s"
            % (iid, rec["region"], S.terminate_cmd(rec["region"], iid)))


# ------------------------------------------------------------------------------------------
# --status and --collect
def ignored(L):
    if not S.git_ignores(LABEL + "/launches.json"):
        raise S.Refused("git doesn't ignore runs/j6/: add the line runs/j6/ to .git/info/exclude")


def look(args):
    """Asks EC2, and prints an OVERDUE or a NO SIGN line if there's one. -> (lane, the last record, its word)."""
    L = lane()
    ignored(L)
    if args.allow_root:
        appr, bad = S.approvals_at_head(L)
        bad = bad or S.root_consent_problem(appr)
        if bad:
            raise S.Refused(bad)
    S._CALLER["allow_root"] = bool(args.allow_root)
    recs = S.read_state(L, "launches.json", list)
    if not recs:
        return L, None, "queued"
    info, hours = S.survey(L, recs)
    acc = S.account(recs, hours, info, early_h=L.early_h)
    for ln in overdue_lines(recs, acc):
        S.say(ln)
    ln = no_sign_line(recs[-1], hours, acc)         # it asks S3, so it comes after the line above is out
    if ln:
        S.say(ln)
    return L, recs[-1], word_of(L, recs[-1], hours)


def say_word(L, word):
    S.say("%s: %s" % (RUN_ID, word))
    if word == "finished" and R._read_json(L.state / "CHECKS.json", {})["step0"]["differ"]:
        S.say(LOOK_TEXT)


def status(args):
    L, _, word = look(args)
    say_word(L, word)
    if S.lock_path(L).exists():
        S.say("%s/launch.lock is there: a --submit is running, or one stopped" % LABEL)
    return 0


def read_result(data, rec, entry):
    """{file name: bytes} for the sealed folder, from result.json's bytes, once it covers exactly the runs the launch
    named. ValueError otherwise, and its text is sealed."""
    d = json.loads(data)
    lines, runs = [json.loads(x) for x in d["first8"].splitlines()], entry["runs"]
    got = [[x["run"], x["task"], x["seed"], x["source_sha256"], x["job_sha256"], len(x["p_first8"])] for x in lines]
    ok = (d["schema"] == Q.SCHEMA and hashlib.sha256(d["first8"].encode("ascii")).hexdigest() == d["first8_sha256"]
          and got == [[r[0], r[1], r[2], r[4], rec["job_sha256"], Q.N_STEPS] for r in runs]
          and all(type(p) is float and 0.0 <= p <= 1.0 for x in lines for p in x["p_first8"])
          and d["step0"]["compared"] == d["float16"]["runs"] == len(runs))
    if not ok:
        raise ValueError("result.json doesn't cover the runs of this launch, or a value isn't a score")
    return {"FIRST8.jsonl": d["first8"].encode("ascii"), "FLOAT16.json": S._json_bytes(d["float16"]),
            "CHECKS.json": S._json_bytes({"step0": d["step0"], "about": d["about"], "missing": entry["missing"]})}


def collect(args):
    """Takes the files of an instance whose time is up into the sealed folder, its status copy last. Files that don't
    match their manifest, or a result that read_result() doesn't take, are kept too, and the launch then failed."""
    L, rec, word = look(args)
    if word != "ended":
        say_word(L, word)
        return 0
    key, there, got = rec["s3_key"] + "/", S.s3_listing(rec["s3_key"]), {}
    with tempfile.TemporaryDirectory(prefix="collect-", dir=str(L.state)) as td:
        for n in FROM_S3:
            if key + n in there:
                rc, _, err = S.s3("cp", S.s3_uri(key + n), str(Path(td) / n))
                if rc != 0:
                    raise S.AwsError("download of %s failed: %s" % (n, err.strip()[-300:]))
                got[n] = (Path(td) / n).read_bytes()
    rc = (S.parse_status(got.get("status.json", b""), RUN_ID) or {}).get("rc") or None      # None: 0, or it was lost
    files = {"a%d/%s" % (rec["attempt"], n): b for n, b in got.items() if n != "status.json"}
    entry = next(e for e in S.read_state(L, "submits.json", list) if S.entry_sha256(e) == rec["submit_sha256"])
    try:
        listed = S.read_manifest(got.get("MANIFEST.sha256", b""))
        if any(S.sha256(got[n]) != h for n, h in listed.items() if n in got):
            raise ValueError("a file isn't the one its MANIFEST.sha256 names")
        if rc is None and "result.json" in got and "result.json" in listed:     # it's listed only after an rc of 0
            files.update(read_result(got["result.json"], rec, entry))
            rc = 0
    except (ValueError, LookupError, TypeError, AttributeError) as e:   # the files' fault, and not this machine's
        S.report(L, "errors.txt", "a%d's files: %s: %s" % (rec["attempt"], type(e).__name__, e))
        rc = rc or "bad-result"
    rc = "lost" if rc is None else rc
    for name, b in files.items():
        S.write_synced(L.state / name, b)
    S.write_manifest(L.state / "MANIFEST.sha256", {n: S.sha256(b) for n, b in files.items()}, replace=tuple(files))
    S.write_synced(L.state / ("a%d" % rec["attempt"]) / "status.json", S._json_bytes({"rc": rc}))
    say_word(L, word_of(L, rec, {}))
    return 0


# ------------------------------------------------------------------------------------------
def plan(args):
    """What would launch, and the hard bound. No git, no AWS, and nothing under runs/ is read."""
    h = (TIMER_MIN + S.BACKSTOP_PAD_MIN + S.BOOT_SLACK_MIN) / 60.0
    S.say("one %s, on demand, in %s\ntimers: the job %d min, no sign of life %d min, power-off %d min after boot"
          % (S.ITYPE, " or ".join(S.REGION_ORDER), TIMER_MIN, S.STALL_MIN, TIMER_MIN + S.BACKSTOP_PAD_MIN))
    S.say("hard bound: (%d + %d + %d) min = %.2f h, at USD %.6f an hour = USD %.2f. With USD %.2f for S3 that's USD "
          "%.2f of USD %.2f" % (TIMER_MIN, S.BACKSTOP_PAD_MIN, S.BOOT_SLACK_MIN, h, R.RATE_USD_H, h * R.RATE_USD_H,
                                S3_RESERVE_USD, h * R.RATE_USD_H + S3_RESERVE_USD, LIMIT_USD))
    if args.show_userdata:
        S.say("\nuser data, with zeros for job.py's hash:\n\n" + user_data(lane(), 1, "0" * 64))
    return 0


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="launch_first8_aws.py", allow_abbrev=False,
                                 description="The launcher of J6's scoring job. Only --submit spends.")
    ap.add_argument("--plan", action="store_true", help="the timers and the hard bound; no git, no AWS")
    ap.add_argument("--show-userdata", action="store_true", help="with --plan: the user data too")
    ap.add_argument("--commit", help="the commit to bake from, HEAD or an ancestor. Alone: a dry run")
    ap.add_argument("--submit", action="store_true", help="SPENDS: with --commit, launch")
    ap.add_argument("--status", action="store_true", help="one word")
    ap.add_argument("--collect", action="store_true", help="take the files once the instance's time is up")
    ap.add_argument("--allow-root", action="store_true", help="the caller may be root, if the author said so")
    a = ap.parse_args(argv)
    if sum(map(bool, (a.plan, a.commit, a.status, a.collect))) != 1:
        ap.error("give one of --plan, --commit, --status and --collect")
    if a.submit and not a.commit or a.show_userdata and not a.plan or a.allow_root and a.plan:
        ap.error("--submit goes with --commit, --show-userdata with --plan, and --allow-root not with --plan")
    return a


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        return (plan if args.plan else status if args.status else collect if args.collect else launch)(args)
    except S.Refused as e:
        for w in e.why:
            S.say("REFUSE: %s" % w)
    except KeyboardInterrupt:
        S.say("stopped by Ctrl+C")
        return 130
    except Exception as e:                  # its text can carry a sealed value, so only its type is printed
        try:
            S.report(lane(), "errors.txt", "%s: %s" % (type(e).__name__, e))
            S.say("%s: the text is in %s/reports/errors.txt" % (type(e).__name__, LABEL))
        except Exception:
            S.say("%s, and its text couldn't be written" % type(e).__name__)
    return 1


if __name__ == "__main__":
    sys.exit(main())

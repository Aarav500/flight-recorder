import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""launch_fr1b_aws: the submit rule and stage closure (S1 to S13, with S8a), the supply and extension gates (G1 to G4)
of fr1b_design_1212.md section 3, the FR-1 launcher checks that carry over, and the 2026-12-13 review fixes: a
--submit that stops mid-launch keeps its lock (N1), and its IN FLIGHT note is in the lock before RunInstances runs,
so a kill leaves it, while every --submit refuses an unrecorded live instance of any FR-1b stage (L1); a NotFound
read right after launch makes no final hours, a later --submit reads EC2's state fresh (N2), and --status shows it
as unknown, not LOST (L2); --collect refuses a listed file that failed to download (GR-14); and each status copy
records s3_job_log, while MANIFEST.sha256 lists each job.log and status copy, which the gate then reads (GR-20, the
launcher half). The fourth review's fixes: main() keeps a lock that holds a note even when a second Ctrl+C escapes
the handler (R4-L1); launches.json is on disk before the lock goes back to its pid line (R4-L2); the note's steps
read launches.json first and wait before calling an instance not started, and an empty lock means nothing was in
flight (R4-L3); submit() checks the submit rule again on the latest clock (R4-L4); a --submit refuses a commit the
gate could never accept: a pre-spec that isn't frozen, or a bound file off its section 9 row (R4-L5, GR4-2, X1);
and a commit whose compared files differ from an earlier launch commit's (GR4-3, X2). The fifth review's fixes: the
note looks in S3 and CloudTrail before it says none started (LS-1); stage_closed() checks the lock again after it
reads the files (LS-2); an extension --submit is compared with a supply launch's commit (LS-3); submit() stops on
the per-batch ceiling, as FR-1's test shows (LS-4); and submits.json is fsynced before its rename (LS-5). The sixth
review's: a failed re-read of launches.json keeps the lock (LS6-1); four refusal branches get a test each (LS6-2);
the short fallback note points to the steps of the note above (LS6-3); and the gate refuses the failed uploads a
--collect recorded until DEVIATIONS.md holds a row for each (XL6-2). The main session's decisions of 2026-12-18:
gate_rows_of() splits DEVIATIONS.md at LF only, as the gate does (a); and the docstring CHOICE on the note's steps
says when the lock goes in GATES.md section 4.7's words (b). The eighth review's: the parity test adds a row at
EOF with no LF, a NUL before a row and a bad byte inside a reason (LS8-1); the note-steps CHOICE's last sentences,
the S3-only CHOICE's keep-the-lock words and the hold CHOICE's last sentence are pinned (LS8-2). The ninth
review's: the parity test also compares GATE_ROW's flags with the gate's and starts a reason with a Unicode blank
(LT7-1); the hold, note-steps and S3-only CHOICEs are pinned whole, and every other sentence of the module
docstring that names the lock or a word for its going is pinned to a list (LT7-2). The tenth review's: the passing
frozen-check case also dates its GATE_SHA256 line on the freeze day and on today (LTR10-1); the user-data test pins
every line that names s3, aws, put, an upload tool, the run's prefix $B, result or $RES (LTR10-2); and the function
docstrings' sentences that name the lock or a word for its going are pinned to a second list (LTR10-3). A sentence
outside those three CHOICEs that uses none of the filter's words isn't caught. The eleventh review's: the user-data
test compares the whole user-data template in memory with FR-1's, and its $B and $RES filters take each name with
or without braces (LTR11-1). The main session's decisions (e), (f) and (h) leave the launcher as it is; one test
pins the user data they rest on (job.log gets the job's stderr, only the end-of-run path puts result.json, and it
puts it whenever the file exists).

No test calls AWS or starts a process. aws(), s3() and check_caller() are replaced by functions that fail the test
if reached, and so is subprocess.run. Where a test needs a commit, git is replaced by a fake blob store; where it
needs a --submit, run-instances is a fake that starts i-1, i-2, ... or misses capacity, and fr1b_job.bake() writes
placeholder files. The rig's instance_info() and live_instances() read a fake EC2 (rig.started, rig.state), and its
frozen_problems() passes; the tests of the frozen check serve a synthetic frozen pre-spec from the blob store.
Local state goes to tmp_path, never runs/. The plans and approvals here are fixtures; the committed plan.json,
approvals.json, PRESPEC.md and DEVIATIONS.md are only read.
"""
import ast
import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import ROOT, FR1, FR1B
import fr1b_job as J
import launch_fr1b_aws as L

ACCT = L.ACCOUNT                     # the account id comes from FR-1's launcher, never written out here
USER_ARN = "arn:aws:iam::" + ACCT + ":user/fr-launcher"
ROOT_ARN = "arn:aws:iam::" + ACCT + ":root"
LAUNCHER_FILE = FR1B / "launch_fr1b_aws.py"
FR1_LAUNCHER_FILE = FR1 / "launch_fr1_aws.py"
T0 = datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc)
COMMIT = "c" * 40
GATES_FILE = "experiments/fr1b_benign_degrade/GATES.md"
RECEIPT = "experiments/fr1b_benign_degrade/GATES.md.ots"
GATES_BYTES = b"# FR-1b gate file: test bytes\n"
WORDS = '2026-12-13 "Yes, go ahead with both"'
REAL_READ_PLAN = L.read_plan
REAL_RECORD_HOURS = L.record_hours
REAL_LAUNCH_RECORD = L.launch_record
REAL_INFLIGHT_NOTE = L.inflight_note
REAL_RELEASE_LOCK = L.release_lock
REAL_FROZEN_PROBLEMS = L.frozen_problems
REAL_ALL_RECORDED = L._all_recorded
I1, I2 = list(J.CONDITIONS["I1"]), list(J.CONDITIONS["I2"])
COND = {"I1": I1, "I2": I2}


# ------------------------------------------------------------------------------------------
# fixtures: plans, approvals, submits.json chains
def yield_rows(seeds=(700, 701, 702)):
    return [["judgegate", t, s] + c for s in seeds for t in J.TASKS for c in (I1, I2)]


def supply_rows(c):
    return [[arm, t, s] + COND[c] for s in range(720, 725) for t in J.TASKS for arm in ("judgegate", "judge")]


def extension_rows(c):
    return ([[arm, t, s] + COND[c] for s in range(730, 735) for t in J.TASKS for arm in ("judgegate", "judge")]
            + [["judgegate", t, s] + COND[c] for s in range(735, 744) for t in J.TASKS])


def make_plan(yield_runs=None):
    yr = yield_rows() if yield_runs is None else yield_runs
    return {"gate_file": GATES_FILE, "wave_max": 18, "stage_once": [],
            "stages": {"yield": {"runs": yr, "submits_max": L.max_submits(len(yr)), "ceiling_usd": 61,
                                 "ceiling_gpu_h": 32.4},
                       "supply": {"runs_by_condition": {c: supply_rows(c) for c in COND}, "submits_max": 3,
                                  "ceiling_usd": 101, "ceiling_gpu_h": 54.0},
                       "extension": {"runs_by_condition": {c: extension_rows(c) for c in COND}, "submits_max": 5,
                                     "ceiling_usd": 191, "ceiling_gpu_h": 102.6}}}


def rids_of(stage, cstar="I1", plan=None):
    return [L.rid_of(r) for r in L.plan_rows(plan or make_plan(), stage, cstar)]


YIELD_RIDS = rids_of("yield")
STAGE_RIDS = {s: rids_of(s) for s in L.STAGES}


def approvals(*stages, usd=None):
    usd = dict({"yield": 61, "supply": 101, "extension": 191}, **(usd or {}))
    return {"stages": {s: {"usd": usd[s], "words": WORDS} for s in stages},
            "stamp": {"kind": "ots", "receipt": RECEIPT}, "caller_root": {"words": WORDS}}


def _ots(digest, tag=bytes.fromhex("83dfe30d2ef90c8e")):
    payload = b"https://alice.btc.calendar.opentimestamps.org"
    return L.OTS_MAGIC + b"\x01\x08" + digest + b"\xf0\x04abcd" + b"\x08" + b"\x00" + tag + bytes([len(payload)]) \
        + payload


CEIL = {"yield": (61.0, 32.4), "supply": (101.0, 54.0), "extension": (191.0, 102.6)}


def chain(*specs):
    """submits.json entries from (kind, stage, hours after T0, extra) specs: n, commit, the stage's planned ids, its
    stage line and prev_sha256 filled in, as submit() and close_stage() write them."""
    out, count = [], {}
    for kind, stage, dh, extra in specs:
        e = {"kind": kind, "stage": stage, "utc": L._utc(T0 + timedelta(hours=dh)), "commit": COMMIT}
        if kind == "submit":
            count[stage] = count.get(stage, 0) + 1
            e.update(n=count[stage], run_ids=[], stage_run_ids=STAGE_RIDS[stage], ceiling_usd=CEIL[stage][0],
                     ceiling_gpu_h=CEIL[stage][1], verdict_sha256=None, cells_yield_sha256=None,
                     cells_supply_sha256=None)
        else:
            e.update(words='2026-12-20 "close it"')
        e.update(extra or {})
        e["prev_sha256"] = L.entry_sha256(out[-1]) if out else None
        out.append(e)
    return out


def _order(xs):
    out = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out


def _fresh():
    """A fresh copy of the launcher module (the autouse fixture moved this one's paths to tmp_path)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_fr1b_launcher_copy", str(LAUNCHER_FILE))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def clock():
    return {"t": T0}


@pytest.fixture(autouse=True)
def sandbox(monkeypatch, tmp_path, clock):
    """Every AWS entry point and every process start fails the test; local state goes to tmp_path; the clock is
    the test's."""
    def boom(*a, **k):
        raise AssertionError("an AWS call was attempted: %r" % (a,))

    def no_process(*a, **k):
        raise AssertionError("a process was started: %r" % (a[:1],))
    monkeypatch.setattr(L, "aws", boom)
    monkeypatch.setattr(L, "s3", boom)
    monkeypatch.setattr(L, "check_caller", boom)
    monkeypatch.setattr(L.subprocess, "run", no_process)
    runs = tmp_path / "runs_fr1b"
    monkeypatch.setattr(L, "RUNS_DIR", runs)
    for name, fn in (("LAUNCHES", "launches.json"), ("INSTANCE_HOURS", "instance_hours.json"),
                     ("HOURS_SOURCE", "instance_hours_source.json"), ("LOCK", "launch.lock"),
                     ("SUBMITS", "submits.json"), ("VERDICT", "yield_verdict.json"),
                     ("CELLS_YIELD", "cells_yield.json"), ("CELLS_SUPPLY", "cells_supply.json")):
        monkeypatch.setattr(L, name, runs / fn)
    monkeypatch.setattr(L, "_CALLER", {"checked": None})
    monkeypatch.setattr(L, "_LOCK_HOLD", {"note": None})
    monkeypatch.setattr(L, "_now", lambda: clock["t"])
    for k in L.CREDENTIAL_ENV + ("AWS_PROFILE",):
        monkeypatch.delenv(k, raising=False)
    return runs


def fake_bake(arm, task, seed, stage, commit, out_dir, m, s, k):
    J.validate_run(arm, task, seed, stage, m, s, k)
    rid = J.run_id(arm, task, seed, m, s, k)
    d = Path(out_dir) / rid
    d.mkdir(parents=True, exist_ok=True)
    (d / "job.py").write_bytes(("# job %s\n" % rid).encode("ascii"))
    (d / "job.py.lock").write_bytes(b"# lock\n")
    return d / "job.py", {"run_id": rid, "git_commit": commit, "package_sha256": "1" * 64,
                          "template_sha256": J.FR1_TEMPLATE_SHA256, "lock_sha256": "3" * 64, "gate_sha256": "4" * 64,
                          "job_sha256": hashlib.sha256((d / "job.py").read_bytes()).hexdigest(),
                          "spike_mult": m, "spike_start": s, "spike_len": k}


@pytest.fixture
def rig(monkeypatch):
    """L.main() end to end with no AWS and no git: the commit, plan.json at it, approvals.json and the receipt at
    HEAD come from st; the read-only AWS checks pass; hours come from the hours file; run-instances starts an
    instance unless the run id is in st.miss, which misses capacity in every region and subnet. A fake EC2 answers
    instance_info() and live_instances(): an instance started here reads st.state[iid] when set, else "terminated"
    once the hours file holds final hours for it, else "running"."""
    st = SimpleNamespace(plan=make_plan(), approvals=approvals("yield"), miss=set(), attempts=[], n=0, started={},
                         state={})

    def state_of(iid):
        return st.state.get(iid) or ("terminated" if L.hours_final(L.R.load_instance_hours(L.INSTANCE_HOURS), iid)
                                     else "running")

    def fake_info(recs):
        return {r["instance_id"]: {"state": state_of(r["instance_id"]), "launch": None, "end": None}
                for r in recs if r.get("instance_id")}

    def fake_live(stages=L.STAGES, regions=L.REGION_ORDER):
        return {iid: (region, state_of(iid), tag) for iid, (region, tag) in st.started.items()
                if tag in stages and region in regions and state_of(iid) in L.LIVE_STATES}

    def blob(rev, path):
        if path == L.APPROVALS_PATH:
            return json.dumps(st.approvals).encode("ascii")
        if path == RECEIPT:
            return _ots(hashlib.sha256(GATES_BYTES).digest())
        if path == GATES_FILE:
            return GATES_BYTES
        return b"committed bytes\n"

    def fake_aws(region, *args):
        assert args[:2] == ("ec2", "run-instances") and "--dry-run" not in args
        ud = Path(args[args.index("--user-data") + 1][len("file://"):]).read_text(encoding="ascii")
        rid = re.search(r'^RUNS="([^"]*)"$', ud, re.M).group(1)
        st.attempts.append(rid)
        if rid in st.miss:
            raise RuntimeError("aws ec2 run-instances failed: An error occurred (InsufficientInstanceCapacity) when "
                               "calling the RunInstances operation: none")
        st.n += 1
        tags = {t["Key"]: t["Value"] for t in spec_of(args)["TagSpecifications"][0]["Tags"]}
        st.started["i-%d" % st.n] = (region, tags["Stage"])
        return {"Instances": [{"InstanceId": "i-%d" % st.n, "Placement": {"AvailabilityZone": region + "a"}}]}
    monkeypatch.setattr(L, "resolve", lambda c: COMMIT if c in ("HEAD", COMMIT) else None)
    monkeypatch.setattr(L, "read_plan", lambda sha, override=None: json.loads(json.dumps(st.plan)))
    monkeypatch.setattr(L, "blob", blob)
    monkeypatch.setattr(L, "same_as_commit", lambda path, rev: None)
    monkeypatch.setattr(L, "import_closure", lambda rev, template=None: ["flightrecorder/repro/twin_gate.py"])
    monkeypatch.setattr(L, "e1b_identity_problems", lambda sha: [])
    monkeypatch.setattr(L, "frozen_problems", lambda sha: [])      # tested on its own below (frozen_store)
    monkeypatch.setattr(J, "bake", fake_bake)
    monkeypatch.setattr(L, "check_caller", lambda run=None: USER_ARN)
    monkeypatch.setattr(L, "aws_guards", lambda stage, todo, regions, market: [])
    monkeypatch.setattr(L, "record_hours", lambda recs, info=None: L.R.load_instance_hours(L.INSTANCE_HOURS))
    monkeypatch.setattr(L, "instance_info", fake_info)
    monkeypatch.setattr(L, "live_instances", fake_live)
    monkeypatch.setattr(L, "s3", lambda *a: (0, "", ""))
    monkeypatch.setattr(L, "aws", fake_aws)
    return st


def submit(stage="yield"):
    return L.main([stage, "--commit=" + COMMIT, "--submit"])


def finish(rc=0, hours=1.4, only=None, skip=()):
    """Every launched run (or those in only, less those in skip) gets final hours and a collected status.json rc."""
    h = L.R.load_instance_hours(L.INSTANCE_HOURS)
    for r in L.load_launches():
        if (only is not None and r["run_id"] not in only) or r["run_id"] in skip:
            continue
        h[r["instance_id"]] = {"hours": hours, "final": True}
        p = L.result_dir(r["stage"]) / "status" / (r["run_id"] + ".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"run_id": r["run_id"], "step": 399, "rc": rc, "ts": "t"}), encoding="ascii")
    L._write_json(L.INSTANCE_HOURS, h)


def later(clock, hours):
    clock["t"] = T0 + timedelta(hours=hours)


def supply_ready(cstar="I1"):
    """The two files a supply --submit reads: a SUPPLY verdict naming cstar, and the yield census."""
    L._write_json(L.VERDICT, {"schema": "fr1b_yield_verdict_v1", "decision": "SUPPLY", "supplied_condition": cstar})
    L._write_json(L.CELLS_YIELD, {"schema": "fr1b_cells_v1", "stage": "yield"})


def sha_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def spec_of(args):
    """The RunInstances input a fake aws() was given (--cli-input-json file://...)."""
    return json.loads(Path(args[args.index("--cli-input-json") + 1][len("file://"):]).read_text(encoding="ascii"))


def rid_of_call(args):
    ud = Path(args[args.index("--user-data") + 1][len("file://"):]).read_text(encoding="ascii")
    return re.search(r'^RUNS="([^"]*)"$', ud, re.M).group(1)


def listing_text(keys):
    """What `aws s3 ls --recursive` prints for these object keys."""
    return "".join("2026-12-20 01:00:00        123 %s\n" % k for k in keys)


N_SUBNETS = sum(len(c["subnets"]) for c in L.REGIONS.values())


# ------------------------------------------------------------------------------------------
# S1 to S13: the submit rule and stage closure
def test_s1_first_submit_tries_at_most_18_in_plan_order_and_is_recorded_when_every_id_is_skipped(rig, capsys):
    rows = yield_rows() + [["judgegate", "count_vowels", 703] + I1, ["judgegate", "is_prime", 703] + I1]
    rig.plan = make_plan(rows)
    rids = [J.run_id(*r) for r in rows]
    rig.miss = set(rids)
    assert submit() == 0
    entries = L.load_submits()
    assert len(entries) == 1
    e = entries[0]
    assert (e["kind"], e["stage"], e["n"], e["commit"], e["utc"]) == ("submit", "yield", 1, COMMIT, L._utc(T0))
    assert e["run_ids"] == rids[:18] and e["stage_run_ids"] == rids and e["prev_sha256"] is None
    assert L.load_launches() == []
    assert _order(rig.attempts) == rids[:18]                 # plan order, the first 18 only
    out = capsys.readouterr().out
    assert "0 of 18 batches launched" in out and "can launch them inside its 24 h window" in out
    assert not L.LOCK.exists()


def test_s1_first_submit_launches_the_first_18_in_plan_order(rig):
    rows = yield_rows() + [["judgegate", "count_vowels", 703] + I1, ["judgegate", "is_prime", 703] + I1]
    rig.plan = make_plan(rows)
    rids = [J.run_id(*r) for r in rows]
    assert submit() == 0
    recs = L.load_launches()
    assert [r["run_id"] for r in recs] == rids[:18]
    e = L.load_submits()[0]
    assert all(tuple(r) == L.RECORD_KEYS and r["submit_sha256"] == L.entry_sha256(e) for r in recs)
    assert all(r["verdict_sha256"] is None and r["cells_supply_sha256"] is None for r in recs)
    assert all(r["s3"].endswith("/e1/fr1b/yield/" + r["run_id"]) for r in recs)


def test_s2_a_capacity_skipped_id_stays_launchable_and_a_launched_id_never_launches_again(rig):
    rig.miss = {YIELD_RIDS[2]}
    assert submit() == 0
    recs = L.load_launches()
    assert len(recs) == 17 and YIELD_RIDS[2] not in {r["run_id"] for r in recs}
    rows = L.plan_rows(make_plan(), "yield")
    assert [L.rid_of(r) for r in L.next_wave(rows, recs)] == [YIELD_RIDS[2]]
    # the instance of YIELD_RIDS[0] died before boot: final hours, no rc. Its id still never comes back.
    h = {r["instance_id"]: {"hours": 1.4, "final": True} for r in recs}
    h[recs[0]["instance_id"]] = {"hours": 0.05, "final": True}
    L._write_json(L.INSTANCE_HOURS, h)
    assert YIELD_RIDS[0] not in [L.rid_of(r) for r in L.next_wave(rows, recs)]
    # next_wave() drops it even when it is the only row asked about (submit()'s own re-read: the test below)
    row = next(r for r in rows if L.rid_of(r) == YIELD_RIDS[0])
    assert L.next_wave([row], recs) == []


def test_s2_submit_drops_an_id_that_gets_a_launch_record_while_its_wave_is_launching(rig, monkeypatch, capsys):
    """Another process launches YIELD_RIDS[5] while this --submit is at YIELD_RIDS[0]. submit() reads
    launches.json again before each batch, so YIELD_RIDS[5] gets no attempt and no second record."""
    other = YIELD_RIDS[5]
    row5 = next(r for r in L.plan_rows(make_plan(), "yield") if L.rid_of(r) == other)
    fake = L.aws

    def meanwhile(region, *args):
        if rid_of_call(args) == YIELD_RIDS[0]:
            ent = L.load_submits()[-1]
            prov = {"git_commit": COMMIT, "package_sha256": "1" * 64, "template_sha256": "2" * 64,
                    "lock_sha256": "3" * 64, "gate_sha256": "4" * 64, "job_sha256": "5" * 64}
            rec = L.launch_record("yield", row5, prov, {"InstanceId": "i-other"}, "us-east-2", "ami-x", "g6e.xlarge",
                                  "ondemand", L._utc(), {"submit_sha256": L.entry_sha256(ent)})
            L._write_json(L.LAUNCHES, L.load_launches() + [rec])
        return fake(region, *args)
    monkeypatch.setattr(L, "aws", meanwhile)
    assert submit() == 0
    assert other in L.load_submits()[0]["run_ids"] and other not in rig.attempts
    recs = L.load_launches()
    assert len(recs) == 18 and [r["instance_id"] for r in recs if r["run_id"] == other] == ["i-other"]
    assert L.submits_problems(L.load_submits(), recs) == []
    assert "skip (launched meanwhile): %s" % other in capsys.readouterr().out


def test_s3_a_later_submit_in_the_window_after_every_instance_ended_launches_only_ids_without_a_record(rig, clock):
    rig.miss = {YIELD_RIDS[3], YIELD_RIDS[11]}
    assert submit() == 0
    finish()
    later(clock, 2)
    rig.miss, rig.attempts[:] = set(), []
    assert submit() == 0
    entries = L.load_submits()
    assert [e["n"] for e in entries] == [1, 2]
    assert entries[1]["run_ids"] == [YIELD_RIDS[3], YIELD_RIDS[11]]
    assert entries[1]["prev_sha256"] == L.entry_sha256(entries[0])
    assert _order(rig.attempts) == [YIELD_RIDS[3], YIELD_RIDS[11]]
    recs = L.load_launches()
    assert sorted(r["run_id"] for r in recs) == sorted(YIELD_RIDS)
    second = [r["run_id"] for r in recs if r["submit_sha256"] == L.entry_sha256(entries[1])]
    assert second == [YIELD_RIDS[3], YIELD_RIDS[11]]


def test_s4_a_later_submit_while_an_earlier_instance_of_the_stage_runs_is_refused(rig, clock):
    rig.miss = {YIELD_RIDS[0]}
    assert submit() == 0
    finish(skip={YIELD_RIDS[5]})
    running = next(r["instance_id"] for r in L.load_launches() if r["run_id"] == YIELD_RIDS[5])
    h = L.R.load_instance_hours(L.INSTANCE_HOURS)
    h[running] = {"hours": 0.7, "final": False}
    L._write_json(L.INSTANCE_HOURS, h)
    later(clock, 1)
    rig.miss = set()
    with pytest.raises(SystemExit, match="have no final hours yet"):
        submit()
    assert len(L.load_submits()) == 1 and not L.LOCK.exists()
    fail = L.submit_problems("yield", L.load_submits(), L.load_launches(), h, YIELD_RIDS)
    assert len(fail) == 1 and running in fail[0]


def test_s5_a_submit_24h_or_more_after_the_stages_first_is_refused(rig, clock):
    rig.miss = {YIELD_RIDS[0]}
    assert submit() == 0
    finish()
    rig.miss = set()
    later(clock, 24)
    with pytest.raises(SystemExit, match="24 h window opened at 2026-12-20T00:00:00Z and has ended"):
        submit()
    later(clock, 30)
    with pytest.raises(SystemExit, match="window"):
        submit()
    assert len(L.load_submits()) == 1
    later(clock, 23 + 59 / 60.0)
    assert submit() == 0 and len(L.load_submits()) == 2       # inside the window it goes


@pytest.mark.parametrize("stage,n_runs,most", [("yield", 18, 2), ("supply", 30, 3), ("extension", 57, 5)])
def test_s6_a_submit_past_ceil_n_over_18_plus_1_is_refused(stage, n_runs, most):
    assert L.max_submits(n_runs) == most and len(STAGE_RIDS[stage]) == n_runs
    now = T0 + timedelta(hours=2)
    ok = chain(*[("submit", stage, 0.1 * i, None) for i in range(most - 1)])
    assert L.submit_problems(stage, ok, [], {}, STAGE_RIDS[stage], now=now) == []
    full = chain(*[("submit", stage, 0.1 * i, None) for i in range(most)])
    fail = L.submit_problems(stage, full, [], {}, STAGE_RIDS[stage], now=now)
    assert len(fail) == 1 and "the most a stage of %d runs gets" % n_runs in fail[0]


def test_s6_the_third_yield_submit_is_refused_end_to_end(rig, clock):
    rig.miss = {YIELD_RIDS[0], YIELD_RIDS[1]}
    assert submit() == 0
    finish()
    later(clock, 2)
    rig.miss = {YIELD_RIDS[1]}
    assert submit() == 0
    finish()
    later(clock, 4)
    rig.miss = set()
    with pytest.raises(SystemExit, match=r"the most a stage of 18 runs gets \(ceil\(18/18\) \+ 1 = 2\)"):
        submit()
    assert len(L.load_submits()) == 2


def test_s7_a_submit_with_no_id_left_to_launch_is_refused(rig, clock, capsys):
    assert submit() == 0
    finish()
    later(clock, 2)
    with pytest.raises(SystemExit, match="no run id of stage yield is left to launch"):
        submit()
    assert len(L.load_submits()) == 1
    capsys.readouterr()
    assert L.main(["yield"]) == 0 and "NOTHING TO LAUNCH" in capsys.readouterr().out     # a dry run just says so


def test_s8_after_close_stage_every_submit_of_that_stage_is_refused(rig, clock):
    rig.miss = {YIELD_RIDS[0], YIELD_RIDS[1]}
    assert submit() == 0
    finish()
    later(clock, 1)
    words = '2026-12-20 "Close the yield stage"'
    assert L.main(["yield", "--close-stage", "--words=" + words]) == 0
    entries = L.load_submits()
    assert [e["kind"] for e in entries] == ["submit", "close"]
    assert entries[1]["words"] == words and entries[1]["prev_sha256"] == L.entry_sha256(entries[0])
    assert entries[1]["stage"] == "yield" and entries[1]["commit"] == COMMIT
    rig.miss = set()
    with pytest.raises(SystemExit, match="closed by --close-stage"):
        submit()
    with pytest.raises(SystemExit, match="closed already"):
        L.main(["yield", "--close-stage", "--words=" + words])
    assert len(L.load_submits()) == 2 and not L.LOCK.exists()
    assert L.stage_closed("yield")[0]       # all 16 launched runs final, no more submits: closed


@pytest.mark.parametrize("words", [None, "close the stage", "2026-12-20 close the stage", '"close the stage"',
                                   '2026-12-20 "not yet"', '2026-13-40 "close"'])
def test_s8a_close_stage_without_the_authors_dated_quoted_word_is_refused(rig, clock, words):
    rig.miss = {YIELD_RIDS[0]}
    assert submit() == 0
    later(clock, 1)
    argv = ["yield", "--close-stage"] + ([] if words is None else ["--words=" + words])
    with pytest.raises(SystemExit, match="dated, quoted word"):
        L.main(argv)
    assert [e["kind"] for e in L.load_submits()] == ["submit"] and not L.LOCK.exists()


def test_s8a_a_close_entry_in_submits_json_without_the_word_is_refused():
    entries = chain(("submit", "yield", 0, None), ("close", "yield", 1, {"words": "close it"}))
    L._write_json(L.SUBMITS, entries)
    fail = L.submits_problems(entries, [])
    assert fail and all("without the author's dated, quoted word" in f for f in fail)
    closed, why = L.stage_closed("yield", now=T0 + timedelta(hours=2))
    assert not closed and "dated, quoted word" in why
    assert any("dated, quoted word" in f
               for f in L.submit_problems("yield", entries, [], {}, YIELD_RIDS, now=T0 + timedelta(hours=2)))
    good = chain(("submit", "yield", 0, None), ("close", "yield", 1, None))
    assert L.submits_problems(good, []) == []


def test_close_stage_is_refused_before_the_stages_first_submit(rig):
    with pytest.raises(SystemExit, match="has had no --submit"):
        L.main(["yield", "--close-stage", '--words=2026-12-20 "close it"'])
    assert L.load_submits() == []


def test_s12_the_stage_closes_inside_the_window_once_every_id_is_launched_and_final(rig, clock):
    assert submit() == 0
    later(clock, 1.5)
    closed, why = L.stage_closed("yield")
    assert not closed and "(no final rc and no final hours)" in why
    finish()
    closed, why = L.stage_closed("yield")
    assert closed and "each of its 18 run ids has a launch record" in why
    entries = L.load_submits()
    assert L.stage_close(entries, "yield") is None and len(L.stage_submits(entries, "yield")) == 1
    assert L.submit_limits("yield", entries, 18) == []      # inside the window, under the count, no --close-stage


def test_s12_a_stage_with_ids_left_that_can_take_another_submit_is_not_closed(rig, clock):
    rig.miss = {YIELD_RIDS[4], YIELD_RIDS[9]}
    assert submit() == 0
    finish()                                    # every launched run final, 2 ids without a launch record
    later(clock, 3)
    closed, why = L.stage_closed("yield")
    assert not closed and "2 of its 18 run ids have no launch record, and it can take another --submit" in why
    later(clock, 24)                            # the window has gone by: no more submits, so closed
    closed, why = L.stage_closed("yield")
    assert closed and "window" in why and "2 run id(s) without a launch record are not run" in why


@pytest.mark.parametrize("state", ["count", "window", "close"])
@pytest.mark.parametrize("lack", ["rc", "hours"])
def test_s13_a_launched_run_without_a_final_rc_or_final_hours_keeps_the_stage_open(rig, clock, state, lack):
    rig.miss = {YIELD_RIDS[0], YIELD_RIDS[1]}
    assert submit() == 0
    finish()
    if state == "count":
        later(clock, 2)
        rig.miss = {YIELD_RIDS[1]}
        assert submit() == 0
        finish()
    elif state == "window":
        later(clock, 25)
    else:
        later(clock, 1)
        assert L.main(["yield", "--close-stage", '--words=2026-12-20 "close it"']) == 0
    closed, why = L.stage_closed("yield")
    assert closed and "can take no more submits" in why and "without a launch record are not run" in why
    rec = L.load_launches()[3]
    if lack == "rc":
        (L.result_dir("yield") / "status" / (rec["run_id"] + ".json")).unlink()
    else:
        h = L.R.load_instance_hours(L.INSTANCE_HOURS)
        h[rec["instance_id"]] = {"hours": 1.0, "final": False}
        L._write_json(L.INSTANCE_HOURS, h)
    closed, why = L.stage_closed("yield")
    assert not closed and "%s (no final %s)" % (rec["run_id"], lack) in why


def test_s13_a_null_rc_or_another_runs_status_is_no_final_rc(rig, clock):
    assert submit() == 0
    finish()
    rec = L.load_launches()[0]
    p = L.result_dir("yield") / "status" / (rec["run_id"] + ".json")
    for d in ({"run_id": rec["run_id"], "step": 120, "rc": None}, {"run_id": "other", "rc": 0}):
        p.write_text(json.dumps(d), encoding="ascii")
        assert not L.stage_closed("yield")[0]
    for rc in (0, 1, "interrupted", "stalled", "boot-failed", "lost"):
        p.write_text(json.dumps({"run_id": rec["run_id"], "step": 3, "rc": rc}), encoding="ascii")
        assert L.stage_closed("yield")[0]


def test_s13_a_stage_is_not_closed_while_its_last_submit_is_launching(rig, clock, monkeypatch):
    """The yield's 2nd --submit writes its entry (the count is then 2 of 2) before it launches. Without the lock
    check stage_closed() read the stage as closed during that launch, with 2 run ids not run."""
    rig.miss = {YIELD_RIDS[0], YIELD_RIDS[1]}
    assert submit() == 0
    finish()
    later(clock, 2)
    rig.miss = set()
    seen, fake = [], L.aws

    def spy(region, *args):
        seen.append((L.LOCK.exists(), L.stage_closed("yield"), L._stage_closed("yield")))
        return fake(region, *args)
    monkeypatch.setattr(L, "aws", spy)
    assert submit() == 0
    assert len(seen) == 2
    for held, (closed, why), _ in seen:
        assert held and closed is False and why == L.LOCK_HELD
    bare, bare_why = seen[0][2]                  # what the lock check holds back
    assert bare is True and "2 run id(s) without a launch record are not run" in bare_why
    assert not L.LOCK.exists() and len(L.load_launches()) == 18
    closed, why = L.stage_closed("yield")
    assert not closed and "(no final rc and no final hours)" in why
    finish()
    assert L.stage_closed("yield")[0]


def test_s13_a_lock_left_by_a_killed_submit_keeps_the_stage_open_until_it_is_deleted(rig, clock):
    assert submit() == 0
    finish()
    assert L.stage_closed("yield")[0]
    L.LOCK.write_text("pid 1, since 2026-12-20T00:00:00Z\n", encoding="ascii")
    assert L.stage_closed("yield") == (False, L.LOCK_HELD)
    assert "launch.lock exists" in L.LOCK_HELD and "killed" in L.LOCK_HELD
    L.LOCK.unlink()
    assert L.stage_closed("yield")[0]


def test_s13_a_lost_run_gets_rc_lost_from_collect_and_its_stage_can_close(rig, clock, monkeypatch, capsys):
    """A run whose instance went down with no rc (lost) used to keep its stage open for good. --collect now writes
    rc "lost" in its status copy once its instance has final hours, and the yield gate classes it as not run."""
    rig.miss = {YIELD_RIDS[0], YIELD_RIDS[1]}
    assert submit() == 0
    lost = L.load_launches()[4]
    lid, liid = lost["run_id"], lost["instance_id"]
    finish(skip={lid})
    h = L.R.load_instance_hours(L.INSTANCE_HOURS)
    h[liid] = {"hours": 0.3, "final": False}
    L._write_json(L.INSTANCE_HOURS, h)
    s3_status = {lid: {"run_id": lid, "step": 2, "rc": None, "ts": "t-lost"}}

    def rows(stage):
        hours = L.R.load_instance_hours(L.INSTANCE_HOURS)
        out = []
        for r in L.stage_records(stage):
            gone = r["run_id"] == lid
            state = ("terminated" if L.hours_final(hours, liid) else "shutting-down") if gone else "terminated"
            out.append({"run_id": r["run_id"], "instance_id": r["instance_id"], "region": r["region"],
                        "state": state, "step": 2 if gone else 399, "rc": None if gone else 0, "ts": "t",
                        "final": not gone, "lost": gone, "malformed": False, "hours": hours.get(r["instance_id"])})
        return out

    def download(uri, dest):
        rid, name = uri.split("/")[-2:]
        if name != "status.json":
            return False
        Path(dest).write_text(json.dumps(s3_status.get(rid) or {"run_id": rid, "step": 399, "rc": 0, "ts": "t"}),
                              encoding="ascii")
        return True
    monkeypatch.setattr(L, "status_rows", rows)
    monkeypatch.setattr(L, "_download", download)
    monkeypatch.setattr(L, "s3", lambda *a: (0, listing_text(["%s/%s/status.json" % (L.stage_key("yield"), r["run_id"])
                                                              for r in L.stage_records("yield")]), "")
                        if a[0] == "ls" else (0, "", ""))
    later(clock, 25)                                         # the window has ended: no more submits
    p = L.result_dir("yield") / "status" / (lid + ".json")
    man = L.result_dir("yield") / "MANIFEST.sha256"
    assert L.collect("yield") == 0
    assert not p.exists()                                    # hours not final: no status copy yet (rc null in S3)
    assert "status/%s.json" % lid not in L.read_manifest(man) and len(L.read_manifest(man)) == 15
    closed, why = L.stage_closed("yield")
    assert not closed and "%s (no final rc and no final hours)" % lid in why
    assert "whose instance hours aren't final yet: %s" % lid in capsys.readouterr().out
    h[liid] = {"hours": 0.31, "final": True}
    L._write_json(L.INSTANCE_HOURS, h)
    assert L.collect("yield") == 0
    d = json.loads(p.read_text(encoding="utf-8"))
    assert (d["run_id"], d["rc"], d["step"], d["ts"]) == (lid, L.LOST_RC, 2, "t-lost") and L.LOST_RC == "lost"
    assert d["lost"]["instance_state"] == "terminated" and d["lost"]["s3_status_json"] == "present"
    assert d["s3_result_json"] == "absent" and d["s3_job_log"] == "absent"
    assert L.read_manifest(man)["status/%s.json" % lid] == sha_of(p)        # listed once it holds rc lost
    assert "LOST: instance terminated, rc lost" in capsys.readouterr().out
    before = p.read_bytes()
    later(clock, 26)
    assert L.collect("yield") == 0 and p.read_bytes() == before        # written once, then left as it is
    closed, why = L.stage_closed("yield")
    assert closed and "can take no more submits" in why and "2 run id(s) without a launch record" in why
    # the yield gate reads the status copy's rc and classes the lost run as not run, with no problem raised
    import yield_gate as G
    rows_all = [("yield", r) for r in L.plan_rows(make_plan(), "yield")]
    objs, extras, _, problems = G.score_rows(L.RUNS_DIR, rows_all, L.load_launches(),
                                             L.R.load_instance_hours(L.INSTANCE_HOURS), {}, None, None)
    obj = next(o for o in objs if o["run_id"] == lid)
    assert problems == [] and extras[lid]["rc"] == "lost"
    assert obj["class"] == "not_run" and obj["cell"] == "excluded"


def test_lost_status_keeps_s3s_step_and_ts_and_says_where_the_rc_came_from():
    d = L.lost_status("r1", {"run_id": "r1", "step": 7, "rc": None, "ts": "t"}, "gone", now=T0)
    assert d == {"run_id": "r1", "step": 7, "rc": "lost", "ts": "t",
                 "lost": {"instance_state": "gone", "s3_status_json": "present",
                          "written_by": "launch_fr1b_aws.py --collect", "written_utc": "2026-12-20T00:00:00Z"}}
    for s3_copy in (None, {"run_id": "other", "step": 7}, "malformed"):
        d = L.lost_status("r1", s3_copy, "terminated", now=T0)
        assert (d["step"], d["ts"], d["lost"]["s3_status_json"]) == (None, None, "missing")


def test_s9_the_budget_guard_counts_measured_hours_where_larger_than_plan_h():
    recs = [{"stage": "yield", "run_id": "r%d" % i, "instance_id": "i-%d" % i, "instance_type": "g6e.xlarge"}
            for i in range(16)]
    ceiling = (61.0, 32.4)
    below = {"i-%d" % i: {"hours": 1.0, "final": True} for i in range(16)}
    usd, h = L.committed(recs, "yield", below)
    assert abs(h - 16 * L.PLAN_H) < 1e-9 and abs(usd - h * 1.861) < 1e-9 and L.PLAN_H == 1.51
    assert L.budget_guard("yield", [None] * 2, recs, [], below, ceiling) == []
    above = {"i-%d" % i: {"hours": 2.0, "final": True} for i in range(16)}
    assert abs(L.committed(recs, "yield", above)[1] - 32.0) < 1e-9
    assert L.budget_guard("yield", [None] * 2, recs, [], above, ceiling)
    assert L.budget_guard("yield", [None] * 18, [], [], {}, ceiling) == []        # 18 x 1.51 x 1.861 = 50.58


def test_s9_a_later_submit_past_the_stage_line_is_refused_end_to_end(rig, clock):
    rig.miss = {YIELD_RIDS[0], YIELD_RIDS[1]}
    assert submit() == 0
    finish(hours=2.0)                     # 16 x 2.0 h measured, above PLAN_H
    later(clock, 3)
    rig.miss = set()
    with pytest.raises(SystemExit, match="yield ceiling: committed USD 59.55"):
        submit()
    assert len(L.load_submits()) == 1
    # committed spend only grows, so the stage can take no more submits: it closes inside its window
    closed, why = L.stage_closed("yield")
    assert closed and "can't pass its budget guard for one more run" in why
    assert "2 run id(s) without a launch record are not run" in why
    assert L.stage_close(L.load_submits(), "yield") is None


def test_s9_a_stage_under_its_line_keeps_its_submits_and_each_entry_records_its_line(rig, clock):
    rig.miss = {YIELD_RIDS[0], YIELD_RIDS[1]}
    assert submit() == 0
    e = L.load_submits()[0]
    assert (e["ceiling_usd"], e["ceiling_gpu_h"]) == (61.0, 32.4) and L.entry_ceiling(e) == (61.0, 32.4)
    finish(hours=1.9)                    # 16 x 1.9 h = 30.4 h: one more 1.51 h run is 31.91 h, under 32.4 h
    later(clock, 3)
    recs, hours = L.load_launches(), L.R.load_instance_hours(L.INSTANCE_HOURS)
    assert L.submit_limits("yield", L.load_submits(), 18, None, recs, hours) == []
    assert not L.stage_closed("yield")[0]
    finish(hours=2.0)                    # 32.0 h: one more run is 33.51 h, past the line
    hours = L.R.load_instance_hours(L.INSTANCE_HOURS)
    lim = L.submit_limits("yield", L.load_submits(), 18, None, recs, hours)
    assert len(lim) == 1 and "budget guard for one more run" in lim[0]
    assert L.submit_limits("yield", L.load_submits(), 18) == []        # without records the guard isn't checked
    for bad in ({"ceiling_usd": None}, {"ceiling_gpu_h": 0}, {"ceiling_usd": True}):
        fail = L.submits_problems(chain(("submit", "yield", 0, bad)), [])
        assert any("has no positive ceiling_usd and ceiling_gpu_h" in f for f in fail), bad


def test_s10_launch_records_with_no_submit_entry_are_refused(rig, clock):
    rig.miss = {YIELD_RIDS[0]}
    assert submit() == 0
    finish()
    L.SUBMITS.unlink()
    later(clock, 1)
    with pytest.raises(SystemExit, match="belongs to no --submit entry"):
        submit()
    closed, why = L.stage_closed("yield")
    assert not closed and "belongs to no --submit entry" in why
    with pytest.raises(SystemExit, match="belongs to no --submit entry"):
        L.main(["yield", "--close-stage", '--words=2026-12-20 "close it"'])


def test_s10_a_changed_earlier_entry_is_refused(rig, clock):
    rig.miss = {YIELD_RIDS[0], YIELD_RIDS[1]}
    assert submit() == 0
    finish()
    later(clock, 1)
    rig.miss = {YIELD_RIDS[1]}
    assert submit() == 0
    finish()
    assert L.stage_closed("yield")[0]
    entries = L.load_submits()
    entries[0]["utc"] = "2026-12-19T23:00:00Z"        # an earlier entry changed
    L._write_json(L.SUBMITS, entries)
    fail = L.submits_problems(entries, L.load_launches())
    assert any("entry 1: prev_sha256 is not the SHA-256 of the entry before it" in f for f in fail)
    assert not L.stage_closed("yield")[0]
    with pytest.raises(SystemExit, match="prev_sha256"):
        L.main(["yield", "--close-stage", '--words=2026-12-20 "close it"'])


def test_s10_a_changed_last_entry_no_longer_holds_its_launch_records():
    entries = chain(("submit", "yield", 0, {"run_ids": YIELD_RIDS[:2]}))
    recs = [{"stage": "yield", "run_id": rid, "instance_id": "i-%d" % i, "submit_sha256": L.entry_sha256(entries[0])}
            for i, rid in enumerate(YIELD_RIDS[:2])]
    assert L.submits_problems(entries, recs) == []
    entries[0]["run_ids"] = YIELD_RIDS[:1]
    assert any("belongs to no --submit entry" in f for f in L.submits_problems(entries, recs))
    twice = recs + [dict(recs[0], instance_id="i-9")]
    assert any("two launch records" in f for f in L.submits_problems(chain(("submit", "yield", 0, {
        "run_ids": YIELD_RIDS[:2]})), twice))


def test_s11_stage_once_is_empty_and_fr1s_stage_once_check_is_gone():
    assert L.STAGE_ONCE == () and not hasattr(L, "stage_once_problem")
    tree = ast.parse(LAUNCHER_FILE.read_text(encoding="utf-8"))
    names = ({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
             | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
             | {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)})
    assert "stage_once_problem" not in names
    for st in L.STAGES:
        assert L.parse_args([st, "--max-runs=2"])[1]["--max-runs"] == "2"


# ------------------------------------------------------------------------------------------
# G1 to G4: supply and extension
@pytest.mark.parametrize("verdict,why", [
    (None, "there is none"), ({"decision": "STOP", "supplied_condition": None}, "'STOP', not SUPPLY"),
    ({"decision": "STOP AND ASK", "supplied_condition": None}, "not SUPPLY"),
    ({"decision": "SUPPLY", "supplied_condition": None}, "names no supplied condition"),
    ({"decision": "SUPPLY", "supplied_condition": "I3"}, "names no supplied condition"), ([], "not a JSON object")])
def test_g1_a_supply_submit_is_refused_without_a_supply_verdict(rig, verdict, why):
    rig.approvals = approvals("yield", "supply")
    if verdict is not None:
        L._write_json(L.VERDICT, verdict)
    with pytest.raises(SystemExit, match=why):
        submit("supply")
    with pytest.raises(SystemExit, match=why):
        L.main(["supply"])                                  # no supply rows to show without c*
    assert L.load_submits() == [] and L.load_launches() == []


def test_g1_a_supply_submit_waits_for_every_yield_instance_and_records_the_verdict(rig, clock):
    assert submit() == 0
    finish(skip={YIELD_RIDS[7]})
    supply_ready("I1")
    rig.approvals = approvals("yield", "supply")
    later(clock, 3)
    with pytest.raises(SystemExit, match="1 yield instance"):
        submit("supply")
    finish()
    assert submit("supply") == 0
    vsha, ysha = sha_of(L.VERDICT), sha_of(L.CELLS_YIELD)
    sup = L.stage_records("supply")
    assert [r["run_id"] for r in sup] == STAGE_RIDS["supply"][:18]
    assert all(r["verdict_sha256"] == vsha and r["cells_yield_sha256"] == ysha and r["cells_supply_sha256"] is None
               for r in sup)
    e = L.stage_submits(L.load_submits(), "supply")[0]
    assert e["verdict_sha256"] == vsha and e["cells_yield_sha256"] == ysha
    assert e["stage_run_ids"] == STAGE_RIDS["supply"] and (e["ceiling_usd"], e["ceiling_gpu_h"]) == (101.0, 54.0)
    finish()
    later(clock, 5)
    L._write_json(L.VERDICT, {"decision": "SUPPLY", "supplied_condition": "I1", "note": "rewritten"})
    with pytest.raises(SystemExit, match="yield_verdict.json changed"):
        submit("supply")


def test_g1_a_supply_submit_needs_the_yield_census_and_refuses_a_changed_one(rig, clock):
    """Without this check a supply launch could come before cells_yield.json, and yield_gate.py --census then refuses
    the yield stage, so the yield census would be lost for good (PRESPEC section 6's order)."""
    assert submit() == 0
    finish()
    L._write_json(L.VERDICT, {"decision": "SUPPLY", "supplied_condition": "I1"})
    rig.approvals = approvals("yield", "supply")
    later(clock, 3)
    with pytest.raises(SystemExit, match="stage supply needs runs/fr1b/cells_yield.json"):
        submit("supply")
    with pytest.raises(SystemExit, match="cells_yield.json"):
        L.main(["supply"])                                  # the dry run says so too
    assert L.stage_records("supply") == [] and len(L.load_submits()) == 1
    L._write_json(L.CELLS_YIELD, {"schema": "fr1b_cells_v1", "stage": "yield"})
    assert submit("supply") == 0
    ysha = sha_of(L.CELLS_YIELD)
    assert all(r["cells_yield_sha256"] == ysha for r in L.stage_records("supply"))
    finish()
    later(clock, 5)
    L._write_json(L.CELLS_YIELD, {"schema": "fr1b_cells_v1", "stage": "yield", "note": "rewritten"})
    with pytest.raises(SystemExit, match="cells_yield.json changed: supply --submit 1 recorded SHA-256"):
        submit("supply")
    assert len(L.stage_submits(L.load_submits(), "supply")) == 1


def test_g2_supply_and_extension_take_only_cstars_rows():
    plan = make_plan()
    for stage, n in (("supply", 30), ("extension", 57)):
        for c in ("I1", "I2"):
            rows = L.plan_rows(plan, stage, c)
            assert len(rows) == n and {J.condition_of(*r[3:]) for r in rows} == {c}
        with pytest.raises(SystemExit, match="no supplied condition is known"):
            L.plan_rows(plan, stage, None)
    bad = make_plan()
    bad["stages"]["supply"]["runs_by_condition"]["I1"][5] = ["judge", "second_largest", 724] + I2
    with pytest.raises(SystemExit, match="run 5 is a row of I2, not of the supplied condition I1"):
        L.plan_rows(bad, "supply", "I1")
    odd = make_plan(yield_rows()[:-1] + [["judgegate", "count_vowels", 703, 10, 100, 10]])
    with pytest.raises(SystemExit, match="neither I1 nor I2"):
        L.plan_rows(odd, "yield")


def test_g2_a_supply_submit_launches_only_cstars_rows_end_to_end(rig, clock):
    assert submit() == 0
    finish()
    supply_ready("I2")
    rig.approvals = approvals("yield", "supply")
    later(clock, 3)
    assert submit("supply") == 0
    sup = L.stage_records("supply")
    assert len(sup) == 18 and all((r["spike_mult"], r["spike_start"], r["spike_len"]) == (20.0, 100, 300)
                                  for r in sup)
    assert [r["run_id"] for r in sup] == rids_of("supply", "I2")[:18]
    assert all(r["s3"].endswith("/e1/fr1b/supply/" + r["run_id"]) for r in sup)


def test_g3_an_extension_submit_needs_the_supply_census_and_its_own_approval(rig, clock):
    assert submit() == 0
    finish()
    supply_ready("I1")
    rig.approvals = approvals("yield", "supply")
    later(clock, 3)
    with pytest.raises(SystemExit, match="cells_supply.json"):
        submit("extension")
    L._write_json(L.CELLS_SUPPLY, {"schema": "fr1b_cells_v1", "stage": "supply"})
    with pytest.raises(SystemExit, match="has no approval for stage extension"):
        submit("extension")
    rig.approvals = approvals("yield", "supply", "extension")
    assert submit("extension") == 0
    ext = L.stage_records("extension")
    csha, ysha = sha_of(L.CELLS_SUPPLY), sha_of(L.CELLS_YIELD)
    assert len(ext) == 18 and all(r["cells_supply_sha256"] == csha and r["cells_yield_sha256"] == ysha for r in ext)
    assert [r["run_id"] for r in ext] == STAGE_RIDS["extension"][:18]


def test_g3_a_later_extension_submit_refuses_a_changed_supply_census(rig, clock):
    assert submit() == 0
    finish()
    supply_ready("I1")
    L._write_json(L.CELLS_SUPPLY, {"schema": "fr1b_cells_v1", "stage": "supply"})
    rig.approvals = approvals("yield", "supply", "extension")
    later(clock, 3)
    assert submit("extension") == 0
    first = sha_of(L.CELLS_SUPPLY)
    finish()
    later(clock, 5)
    L._write_json(L.CELLS_SUPPLY, {"schema": "fr1b_cells_v1", "stage": "supply", "note": "rewritten"})
    with pytest.raises(SystemExit, match="cells_supply.json changed: extension --submit 1 recorded SHA-256 '%s'"
                       % first):
        submit("extension")
    assert len(L.stage_submits(L.load_submits(), "extension")) == 1 and len(L.stage_records("extension")) == 18


def test_g4_the_yield_yes_alone_refuses_supply_and_extension_and_usd_must_be_the_ceiling(rig, clock):
    rig.approvals = approvals("yield")
    supply_ready("I1")
    with pytest.raises(SystemExit, match="has no approval for stage supply"):
        submit("supply")
    d = hashlib.sha256(GATES_BYTES).digest()
    receipts = {RECEIPT: _ots(d)}
    for stage, usd in (("yield", 61.0), ("supply", 101.0), ("extension", 191.0)):
        assert L.approvals_problems(approvals(*L.STAGES), stage, usd, d, receipts.get) == []
        off = approvals(*L.STAGES, usd={stage: usd - 1})
        assert any("is not plan.json's ceiling" in f for f in L.approvals_problems(off, stage, usd, d, receipts.get))
    rig.approvals = approvals("yield", usd={"yield": 60})
    with pytest.raises(SystemExit, match="approved USD 60 is not plan.json's ceiling 61.00"):
        submit()


def test_g4_the_committed_approvals_hold_the_yield_and_supply_yes_only():
    # 2026-12-22: the supply stage got its own yes ("Yes, launch it", approvals.json in 3973acb), so this test now
    # expects the yield and supply yeses and no extension yes. It was the yield yes alone until then.
    path, plan_path = FR1B / "approvals.json", FR1B / "plan.json"
    if not path.is_file() or not plan_path.is_file():
        pytest.skip("approvals.json or plan.json is not in the folder yet")
    appr = json.loads(path.read_text(encoding="utf-8"))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    ceil = {s: L.plan_ceiling(plan, s)[0] for s in L.STAGES}
    assert ceil == {"yield": 61.0, "supply": 101.0, "extension": 191.0}
    d = hashlib.sha256(GATES_BYTES).digest()
    receipts = {appr["stamp"]["receipt"]: _ots(d)}
    assert appr["stamp"] == {"kind": "ots", "receipt": RECEIPT}
    for s in ("yield", "supply"):
        assert L.approvals_problems(appr, s, ceil[s], d, receipts.get) == []
    assert appr["stages"]["supply"]["words"] == '2026-12-22 "Yes, launch it"'
    assert L.approvals_problems(appr, "extension", ceil["extension"], d, receipts.get) == [
        "%s has no approval for stage extension" % L.APPROVALS_PATH]
    assert L.root_consent_problem(appr) is None


def test_the_committed_plan_parses_under_the_launcher():
    plan_path = FR1B / "plan.json"
    if not plan_path.is_file():
        pytest.skip("plan.json is not in the folder yet")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    rows = L.plan_rows(plan, "yield")
    assert len(rows) == 18 and {J.condition_of(*r[3:]) for r in rows} == {"I1", "I2"}
    assert L.plan_rule_problems(plan, "yield", 18) == []
    for stage, n in (("supply", 30), ("extension", 57)):
        for c in J.CONDITIONS:
            assert len(L.plan_rows(plan, stage, c)) == n
        assert L.plan_rule_problems(plan, stage, n) == []
    norm = " ".join
    assert norm(plan["_submit_rule"].split()) in norm(L.__doc__.split())      # the rule, word for word


# ------------------------------------------------------------------------------------------
# carried over from FR-1: paths, unchanged parts, the caller, user data, records, the dry run
def test_s3_prefix_is_e1_fr1b():
    assert L.S3_ROOT == "e1/fr1b" and L.S3_ROOT.startswith("e1/")
    for st in L.STAGES:
        assert L.stage_key(st) == "e1/fr1b/" + st
    rid = YIELD_RIDS[0]
    assert rid == "fr1b_judgegate_count_vowels_s700_m45_t100_k10"
    assert L.prefix("yield", rid) == "s3://fr-deploy-" + ACCT + "/e1/fr1b/yield/" + rid
    with pytest.raises(ValueError):
        L.stage_key("screen")


def test_paths_are_fr1bs():
    mod = _fresh()
    assert Path(mod.RUNS_DIR).relative_to(ROOT).parts == ("runs", "fr1b")
    for p in (mod.LAUNCHES, mod.INSTANCE_HOURS, mod.HOURS_SOURCE, mod.LOCK, mod.SUBMITS, mod.VERDICT,
              mod.CELLS_YIELD, mod.CELLS_SUPPLY):
        assert Path(p).parent == Path(mod.RUNS_DIR)
    assert (Path(mod.SUBMITS).name, Path(mod.VERDICT).name, Path(mod.CELLS_YIELD).name,
            Path(mod.CELLS_SUPPLY).name) == ("submits.json", "yield_verdict.json", "cells_yield.json",
                                             "cells_supply.json")
    assert mod.AUDIT_RAW == "paper/freeze/fr1b_%s/cloudtrail.json"
    assert mod.AUDIT_REDACTED == "runs/fr1b/audit/%s_cloudtrail.json"
    for p in (mod.PLAN_PATH, mod.APPROVALS_PATH, mod.LAUNCHER, mod.JOB_MODULE):
        assert p.startswith("experiments/fr1b_benign_degrade/")
    assert (ROOT / mod.LAUNCHER).is_file() and (ROOT / mod.JOB_MODULE).is_file()
    assert mod.SCREEN_READ == "experiments/fr1_lrspike/screen_read.py"
    assert mod.ANALYSIS_FILES == ("experiments/fr1b_benign_degrade/yield_gate.py",
                                  "experiments/fr1_lrspike/sealed_step.py", "experiments/e1b_offline_gate.py",
                                  "experiments/fr1b_benign_degrade/PRESPEC.md",
                                  "experiments/fr1b_benign_degrade/PRESPEC.sha256")
    assert (mod.J.TEMPLATE_PATH, mod.J.LOCK_PATH, mod.J.GATE_PATH) == (
        "experiments/fr1_lrspike/fr1_job.py", "experiments/e1b_uv.lock", "flightrecorder/repro/twin_gate.py")
    assert mod.J.__name__ == "fr1b_job"
    assert (mod.PLAN_H, mod.WAVE_MAX, mod.WINDOW_H, mod.STAGE_ONCE) == (1.51, 18, 24, ())
    assert mod.RUNS_PER_INSTANCE == {"yield": 1, "supply": 1, "extension": 1}


def _assigns(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    vals = {t.id: ast.dump(n.value) for n in tree.body if isinstance(n, ast.Assign) for t in n.targets
            if isinstance(t, ast.Name)}
    funcs = {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    return vals, funcs


UNCHANGED_CONSTANTS = (
    "BUCKET_REGION", "PROFILE", "CALLER_PROFILE_DEFAULT", "CREDENTIAL_ENV", "AUDIT_KEYS", "SCREEN_READ", "REGISTRY",
    "EVENT_FILES", "E1B_COMMIT", "REGIONS", "REGION_ORDER", "TYPES", "PRICE", "CAPACITY_CODES", "PER_RUN_MIN",
    "KILL_AFTER_S", "STALL_MIN", "BACKSTOP_PAD_MIN", "BOOT_SLACK_MIN", "VOLUME_GB", "DOWN", "ENDED", "USER_DATA",
    "_UD_KEYS", "OTS_MAGIC", "OTS_ATTESTATIONS", "OTS_UNARY", "OTS_BINARY", "_NOT_YET", "_QUOTED", "_GMT", "_CALLER")
UNCHANGED_FUNCTIONS = (
    "_write_json", "_git", "resolve", "blob", "same_as_commit", "template_of", "caller_profile", "env_problem",
    "caller_problem", "_aws_exe", "aws_argv", "s3_argv", "check_caller", "aws", "s3", "_code", "prefix", "result_dir",
    "plan_ceiling", "rid_of", "_has_date", "approval_problem", "ots_problem", "approvals_problems",
    "_approvals_at_head", "root_consent_problem", "stage_records", "launched_ids", "committed", "room",
    "budget_guard", "batches", "backstop_min", "render", "import_closure", "e1b_identity_problems", "read_plan",
    "policy_allows", "client_token", "run_spec", "aws_guards", "launch_batch", "release_lock", "_parse_utc",
    "instance_info", "measure_hours", "hours_sources", "read_status", "summary", "rows_hours", "_download",
    "_integer")
# Changed on purpose, each under its own BUILD CHOICE: status_rows reads the settled state (L2), and write_manifest
# names a file by its path under the stage folder (GR-20). test_status_rows_and_write_manifest_differ_from_fr1s_only_
# as_chosen pins each difference.
CHANGED_FROM_FR1 = ("status_rows", "write_manifest")


def test_the_unchanged_parts_are_fr1s_byte_for_byte():
    """fr1b_design_1212.md section 3 item 2: REGIONS, REGION_ORDER, TYPES, the timers, VOLUME_GB, the caller and
    root checks, the E1b identity checks, EVENT_FILES, the user data and approvals_problems stay FR-1's (compared
    as parsed source, so a changed value or line shows)."""
    mine_v, mine_f = _assigns(LAUNCHER_FILE)
    fr1_v, fr1_f = _assigns(FR1_LAUNCHER_FILE)
    for name in UNCHANGED_CONSTANTS:
        assert mine_v[name] == fr1_v[name], name
    assert (L.TICK_S, L.PUSH_S) == (60, 300)
    for name in UNCHANGED_FUNCTIONS:
        assert mine_f[name] == fr1_f[name], name
    assert L.TYPES == (("g6e.xlarge", 1.861),) and L.PROFILE == "fr-e1-runner"
    assert L.RECORD_KEYS[:21] == ast.literal_eval(_record_keys_of(FR1_LAUNCHER_FILE))
    assert L.RECORD_KEYS[21:] == ("submit_sha256", "verdict_sha256", "cells_yield_sha256", "cells_supply_sha256")
    assert L.RESULT_PATH and L.J_STEPS == 400


def _record_keys_of(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    return next(ast.unparse(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", None) == "RECORD_KEYS")


def test_the_bucket_and_account_come_from_fr1s_launcher_and_appear_in_no_file_of_this_lane():
    fr1_v = {k: v for k, v in ((n.targets[0].id, n.value) for n in ast.parse(
        FR1_LAUNCHER_FILE.read_text(encoding="utf-8")).body if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name))}
    assert L.BUCKET == ast.literal_eval(fr1_v["BUCKET"]) and L.ACCOUNT == ast.literal_eval(fr1_v["ACCOUNT"])
    assert re.fullmatch(r"\d{12}", L.ACCOUNT) and L.BUCKET.endswith(L.ACCOUNT)
    for f in (LAUNCHER_FILE, Path(__file__)):
        assert L.ACCOUNT not in f.read_text(encoding="utf-8"), f.name
        assert b"\r\n" not in f.read_bytes(), f.name
    assert L.FR1_LAUNCHER == "experiments/fr1_lrspike/launch_fr1_aws.py"


def test_the_executed_files_include_fr1b_job_and_fr1s_launcher(rig, monkeypatch):
    seen = []
    monkeypatch.setattr(L, "same_as_commit", lambda path, rev: seen.append(path) or None)
    fail, note = L.guards("yield", COMMIT, [tuple(r) for r in yield_rows()[:1]], [], True, make_plan(),
                          stage_rids=YIELD_RIDS)
    assert fail == []
    for p in (L.JOB_MODULE, L.FR1_LAUNCHER, L.LAUNCHER, L.PLAN_PATH, GATES_FILE, L.SCREEN_READ, L.REGISTRY,
              "experiments/fr1_lrspike/fr1_job.py") + L.ANALYSIS_FILES + L.EVENT_FILES:
        assert p in seen, p


@pytest.mark.parametrize("arn", [ROOT_ARN, "arn:aws:iam::" + "1111" * 3 + ":root"])
def test_root_refused(arn):
    why = L.caller_problem({"Arn": arn, "Account": arn.split(":")[4], "UserId": "x"})
    assert why and "root" in why and L.APPROVALS_PATH in why


@pytest.mark.parametrize("arn,refused", [(ROOT_ARN, True), (USER_ARN, False)])
def test_check_caller_with_a_fake_sts(arn, refused):
    mod = _fresh()
    calls = []

    def fake_run(argv):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout=json.dumps({"Arn": arn, "Account": ACCT, "UserId": "x"}),
                               stderr="")
    if refused:
        with pytest.raises(SystemExit, match="root"):
            mod.check_caller(run=fake_run)
        mod._CALLER.update(checked=None, allow_root=True)
        assert mod.check_caller(run=fake_run).endswith(":root")
    else:
        assert mod.check_caller(run=fake_run) == arn
    assert calls[0][1:3] == ["sts", "get-caller-identity"] and calls[0][-2:] == ["--profile", "fr-launcher"]


@pytest.mark.parametrize("cmd", [["--submit", "--commit=HEAD"], ["--status"], ["--collect"], ["--audit-trail"]])
def test_allow_root_without_the_recorded_yes_refuses_before_any_aws_call(cmd, monkeypatch):
    monkeypatch.setattr(L, "root_consent_problem", lambda appr=None: "no caller_root approval")
    with pytest.raises(SystemExit, match="REFUSE: --allow-root: no caller_root approval"):
        L.main(["yield", "--allow-root"] + cmd)
    assert not L.LOCK.exists()


def test_parse_args():
    assert L.parse_args(["yield", "--close-stage", '--words=2026-12-20 "x"'])[1] == {
        "--close-stage": True, "--words": '2026-12-20 "x"'}
    for bad in (["yield", "--close-stage", "--submit"], ["yield", "--close-stage", "--allow-root"],
                ["yield", "--words=2026-12-20 \"x\"", "--submit"], ["yield", "--close-stage=yes"],
                ["yield", "--words"], ["screen"], ["yield", "--plan=x.json", "--submit"], ["yield", "--profile=r"],
                ["yield", "--submit", "--spot"], ["supply", "--spot", "--submit", "--commit=x"]):
        with pytest.raises(SystemExit):
            L.parse_args(bad)
    assert L.parse_args(["yield", "--spot"])[1] == {"--spot": True}       # a dry run may still show it


def test_spot_is_refused_with_submit_in_every_stage(rig, capsys):
    """The only approval, the yield yes, names one g6e.xlarge on demand per run."""
    for st in L.STAGES:
        with pytest.raises(SystemExit, match="REFUSE: --spot with --submit: every FR-1b --submit launches on demand"):
            L.main([st, "--commit=" + COMMIT, "--submit", "--spot"])
    assert L.load_submits() == [] and L.load_launches() == [] and rig.attempts == [] and not L.LOCK.exists()
    capsys.readouterr()
    assert L.main(["yield", "--spot"]) == 0
    assert "--submit would REFUSE: --spot with --submit" in capsys.readouterr().out


def test_a_capacity_retry_uses_fresh_client_tokens(rig, clock, monkeypatch):
    """No test can show how EC2 treats a ClientToken reused after a capacity failure. This fake takes the worst
    case: a token that once failed fails again. The retried id still launches in the 2nd --submit, because the seed
    carries the submit's n and its tokens there are new."""
    tokens, failed, fake = {}, set(), L.aws

    def ec2(region, *args):
        tok, rid = spec_of(args)["ClientToken"], rid_of_call(args)
        tokens.setdefault(rid, []).append((region, spec_of(args)["SubnetId"], tok))
        if tok in failed:
            raise RuntimeError("aws ec2 run-instances failed: An error occurred (InsufficientInstanceCapacity) when "
                               "calling the RunInstances operation: replayed")
        try:
            return fake(region, *args)
        except RuntimeError:
            failed.add(tok)
            raise
    monkeypatch.setattr(L, "aws", ec2)
    rid = YIELD_RIDS[2]
    rig.miss = {rid}
    assert submit() == 0
    first = tokens[rid]
    assert len(first) == N_SUBNETS and len({t for _, _, t in first}) == N_SUBNETS     # one token a region and subnet
    assert all(t == L.client_token(L.token_seed(COMMIT, "yield", 1, [rid]), r, s) for r, s, t in first)
    finish()
    later(clock, 2)
    rig.miss = set()
    assert submit() == 0
    second = tokens[rid][N_SUBNETS:]
    assert len(second) == 1 and second[0][2] not in failed
    assert second[0][2] == L.client_token(L.token_seed(COMMIT, "yield", 2, [rid]), second[0][0], second[0][1])
    assert rid in {r["run_id"] for r in L.load_launches()}
    assert L.token_seed("a" * 40, "yield", 2, ["x"]) == "fr1|%s|yield|n2|x" % ("a" * 40)


def test_more_than_one_run_per_instance_is_refused(rig):
    with pytest.raises(SystemExit, match="one run per instance"):
        L.main(["yield", "--runs-per-instance=2"])


def test_user_data_renders_fully():
    ud = L.render("yield", [YIELD_RIDS[0]])
    assert not re.findall(r"__[A-Z][A-Z0-9_]*__", ud)
    ud.encode("ascii")
    assert ud.startswith("#!/bin/bash\n") and "shutdown -h +210" in ud
    assert 'S3="s3://fr-deploy-' + ACCT + '/e1/fr1b/yield"' in ud and 'RUNS="%s"' % YIELD_RIDS[0] in ud
    assert "timeout --kill-after=120 180m python3 -m uv run --no-config --locked" in ud


def test_the_user_data_sends_the_jobs_stderr_to_job_log_and_puts_result_json_only_at_a_runs_end():
    """The main session's decisions (e) and (f) of 2026-12-18 rest on the user data, which stays FR-1's and doesn't
    change with them. (e): the job runs with stdout and stderr both sent to job.log, and with PYTHONUNBUFFERED=1, so
    the "FR1 ABORT during training, partial result written: " line fr1_job.py prints to stderr is in job.log as soon
    as it's printed. The end-of-run path puts job.log at any rc, and finish() puts the current run's job.log when
    the instance stops mid-run. finish() does that right after its kill -TERM, without waiting for the job, so a stop
    between the job's result write and its print still leaves the line out. (f): only the end-of-run path puts
    result.json, and it puts job.log on the very next line. finish() never puts result.json. No other line writes
    to S3. The tenth review (LTR10-2) found the checks below saw only puts and aws s3 calls written in one quoted
    form, so an unquoted put or an aws s3api call got past them. Now every line that names s3 in any case (s3api,
    s3:// and $S3 among them), aws, put, boto, curl, wget, rclone or the run's prefix $B is pinned, in order, to the
    list here, and so is every line that names result in any case or $RES. (h) rests on the end-of-run put too: it
    runs whenever the file exists ([ -f ], not a size or JSON check), so a cut or empty result.json is put as it is.
    $RES is removed before each run's job starts, so a file left by an earlier run is never put for a later one.
    The eleventh review (LTR11-1) found the two filters missed the brace forms: a line that writes "${RES}" or "${B}"
    matched neither, so an added rm -f "${RES}" between the poll loop and the wait got past every check here. Now
    the whole of L.USER_DATA, as loaded, must equal FR-1's user data read from FR-1's launcher file, so no change to
    the template in memory passes. The $B and $RES filters also take each name with or without braces, which still
    matters for the rendered user data."""
    fr1_ud = [n.value for n in ast.parse(FR1_LAUNCHER_FILE.read_text(encoding="utf-8")).body
              if isinstance(n, ast.Assign) and [getattr(t, "id", None) for t in n.targets] == ["USER_DATA"]]
    assert len(fr1_ud) == 1 and L.USER_DATA == ast.literal_eval(fr1_ud[0])    # LTR11-1: the whole template
    touch = r"(?i)s3|\baws\b|\bput\b|boto|curl|wget|rclone|\$\{?B\b"
    s3_lines = [
        'S3="__S3_STAGE__"',
        'put() { aws s3 cp "$1" "$2" --only-show-errors || echo "upload failed: $2"; }',
        '      [ -f "$W/run/job.log" ] && put "$W/run/job.log" "$S3/$R/job.log"',
        '      set_status "$W/run/status.json" "$R" interrupted && put "$W/run/status.json" "$S3/$R/status.json"',
        '      set_status "$W/other.json" "$R" "$WHY" && put "$W/other.json" "$S3/$R/status.json"',
        '  for R in $RUNS; do put "$W/boot.log" "$S3/$R/boot.log"; done',
        '  CUR="$R"; JOB=""; B="$S3/$R"',
        '  if ! aws s3 cp "$B/job.py" "$W/run/job.py" --only-show-errors || ! aws s3 cp "$B/job.py.lock" '
        '"$W/run/job.py.lock" --only-show-errors; then',
        '    set_status "$W/run/status.json" "$R" no-job && put "$W/run/status.json" "$B/status.json"',
        '  set_status "$W/run/status.json" "$R" null && put "$W/run/status.json" "$B/status.json"',
        '    if [ $((NOW - LAST)) -ge __PUSH_S__ ]; then put "$W/run/status.json" "$B/status.json"; LAST=$NOW; fi',
        '  [ -f "$RES" ] && put "$RES" "$B/result.json"',
        '  put "$W/run/job.log" "$B/job.log"',
        '  put "$W/boot.log" "$B/boot.log"',
        '  set_status "$W/run/status.json" "$R" "$RC" && put "$W/run/status.json" "$B/status.json"']
    res_lines = [
        "# __N__ run(s) back to back, then power off. It never reads job.log or result.json, so it prints no metric "
        "value.",
        'RES="__RESULT_PATH__"',
        '  rm -rf "$W/run" "$RES" && mkdir -p "$W/run"',
        '  [ -f "$RES" ] && put "$RES" "$B/result.json"']
    subs = {"__S3_STAGE__": "s3://fr-deploy-" + ACCT + "/e1/fr1b/yield", "__PUSH_S__": str(L.PUSH_S), "__N__": "2",
            "__RESULT_PATH__": L.RESULT_PATH}

    def rendered(ln):
        for k, v in subs.items():
            ln = ln.replace(k, v)
        return ln
    assert L.RESULT_PATH == "/tmp/result.json" and L.PUSH_S == 300
    for ud, fill in ((L.USER_DATA, str), (L.render("yield", YIELD_RIDS[:2]), rendered)):
        lines = ud.splitlines()
        assert [ln for ln in lines if re.search(touch, ln)] == [fill(x) for x in s3_lines]          # LTR10-2
        assert [ln for ln in lines if re.search(r"(?i)result|\$\{?RES\b", ln)] == [fill(x) for x in res_lines]
        rm = lines.index('  rm -rf "$W/run" "$RES" && mkdir -p "$W/run"')     # each run starts with no $RES
        assert lines[rm - 1] == '  CUR="$R"; JOB=""; B="$S3/$R"'
        assert rm < next(i for i, ln in enumerate(lines) if "timeout" in ln and "python3 -m" in ln)
    for ud in (L.USER_DATA, L.render("yield", YIELD_RIDS[:2])):
        lines = ud.splitlines()
        job = [ln for ln in lines if "timeout" in ln and "python3 -m" in ln]
        assert len(job) == 1 and job[0].endswith(' > "$W/run/job.log" 2>&1 &'), job   # stderr goes where stdout goes
        assert job[0].count(">") == 2, job                       # no other redirection on the job's line
        assert [ln for ln in lines[:lines.index(job[0])] if ln.startswith("export ") and "PYTHONUNBUFFERED=1" in
                ln.split()] == ['export HF_HOME="$W/hf" UV_CACHE_DIR="$W/uvcache" PYTHONUNBUFFERED=1']   # no buffer
        start = next(i for i, ln in enumerate(lines) if ln.startswith("finish() {"))
        end = next(i for i in range(start + 1, len(lines)) if lines[i] == "}")
        fin = "\n".join(lines[start:end + 1])
        assert "result.json" not in fin and "$RES" not in fin and "aws s3" not in fin
        assert re.findall(r'\bput "([^"]+)" "([^"]+)"', fin) == [
            ("$W/run/job.log", "$S3/$R/job.log"), ("$W/run/status.json", "$S3/$R/status.json"),
            ("$W/other.json", "$S3/$R/status.json"), ("$W/boot.log", "$S3/$R/boot.log")]
        assert '[ -f "$W/run/job.log" ] && put "$W/run/job.log" "$S3/$R/job.log"' in fin
        text = "\n".join(lines)
        assert re.findall(r'aws s3 (\S+) "([^"]+)" "([^"]+)"', text) == [   # put() itself and the two job downloads
            ("cp", "$1", "$2"), ("cp", "$B/job.py", "$W/run/job.py"), ("cp", "$B/job.py.lock", "$W/run/job.py.lock")]
        puts = re.findall(r'\bput "([^"]+)" "([^"]+)"', text)
        assert [p for p in puts if "result.json" in p[1] or p[0] == "$RES"] == [("$RES", "$B/result.json")], puts
        at = lines.index('  [ -f "$RES" ] && put "$RES" "$B/result.json"')
        assert lines[at + 1] == '  put "$W/run/job.log" "$B/job.log"'
        assert lines[at - 4:at] == ['  wait "$JOB"; RC=$?', '  [ "$STALLED" = 1 ] && RC=stalled', '  JOB=""',
                                    '  echo "$R: end rc=$RC $(date -u +%FT%TZ)"']   # after the job ends, at any rc


def test_launch_record_keys():
    prov = {"git_commit": "0" * 40, "package_sha256": "1" * 64, "template_sha256": "2" * 64,
            "lock_sha256": "3" * 64, "gate_sha256": "4" * 64, "job_sha256": "5" * 64}
    row = ("judge", "is_prime", 720, 45.0, 100, 10)
    extra = {"submit_sha256": "6" * 64, "verdict_sha256": "7" * 64, "cells_yield_sha256": "8" * 64,
             "cells_supply_sha256": None}
    rec = L.launch_record("supply", row, prov, {"InstanceId": "i-1"}, "us-east-1", "ami-x", "g6e.xlarge",
                          "ondemand", "2026-12-20T00:00:00Z", extra)
    assert tuple(rec) == L.RECORD_KEYS and rec["run_id"] == "fr1b_judge_is_prime_s720_m45_t100_k10"
    assert (rec["submit_sha256"], rec["verdict_sha256"], rec["cells_yield_sha256"], rec["cells_supply_sha256"]) == (
        "6" * 64, "7" * 64, "8" * 64, None)
    plain = L.launch_record("yield", ("judgegate", "is_prime", 700, 20.0, 100, 300), prov, {"InstanceId": "i-2"},
                            "us-east-1", "ami-x", "g6e.xlarge", "ondemand", "2026-12-20T00:00:00Z")
    assert plain["submit_sha256"] is None and plain["run_id"].endswith("_s700_m20_t100_k300")


def test_entry_sha256_ignores_key_order_and_formatting():
    a = {"kind": "submit", "stage": "yield", "n": 1}
    b = {"n": 1, "stage": "yield", "kind": "submit"}
    assert L.entry_sha256(a) == L.entry_sha256(b) and len(L.entry_sha256(a)) == 64
    assert L.entry_sha256(a) != L.entry_sha256(dict(a, n=2))


def test_dry_run_makes_no_aws_call_and_writes_nothing(rig, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(L, "read_plan", REAL_READ_PLAN)            # the real one reads --plan's file, no git
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(make_plan()), encoding="ascii")
    rig.attempts[:] = []
    assert L.main(["yield", "--plan=%s" % plan]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN: nothing uploaded or launched, no AWS call" in out
    assert "submit rule: 0 of 2 --submit(s) used, the first --submit opens a 24 h window" in out
    assert "--submit would REFUSE: --plan: a draft plan file is a dry run only" in out
    assert "s3://fr-deploy-" + ACCT + "/e1/fr1b/yield/" + YIELD_RIDS[0] in out
    assert rig.attempts == []
    for f in (L.LAUNCHES, L.SUBMITS, L.LOCK):
        assert not f.exists()


def test_submit_refuses_more_than_wave_max_ids(tmp_path):
    rows = [tuple(r) for r in yield_rows(seeds=(700, 701, 702, 703))][:19]
    with pytest.raises(SystemExit, match="at most 18 run ids"):
        L.submit("yield", [[r] for r in rows], {}, ["us-east-1"], "ondemand", {}, (100.0, 100.0),
                 entry={"commit": COMMIT})
    assert not L.SUBMITS.exists()


# ------------------------------------------------------------------------------------------
# N1: a --submit that stops between RunInstances and its launch record keeps runs/fr1b/launch.lock
NOTE_RECORDS = "  launch record(s): "


def _note_records(note):
    """The launch records the lock's last IN FLIGHT note holds (the one appended when the --submit stopped, below the
    one written before RunInstances)."""
    line = [ln for ln in note.splitlines() if ln.startswith(NOTE_RECORDS)][-1]
    return json.loads(line[len(NOTE_RECORDS):])


def _pid_line():
    """The line acquire_lock() writes, at the test clock."""
    return "pid %d, since %s\n" % (L.os.getpid(), L._utc())


def test_n1_ctrl_c_after_run_instances_started_an_instance_keeps_the_lock_and_run_id_0_launches_once(
        rig, clock, monkeypatch, capsys):
    """Scratch scenario 1: Ctrl+C arrives while the aws CLI runs, after RunInstances started i-1. The lock stays with
    an IN FLIGHT note, stage_closed() reads it as held, and a rerun 3 min later is refused. A rerun after the lock was
    deleted without the launch record is refused too (a live instance of the stage with no record). Once the record
    from the note is added, run id 0 launches exactly once."""
    fake = L.aws

    def interrupted(region, *args):
        fake(region, *args)               # RunInstances started i-1 ...
        raise KeyboardInterrupt           # ... and Ctrl+C came before the CLI returned
    monkeypatch.setattr(L, "aws", interrupted)
    with pytest.raises(KeyboardInterrupt):
        submit()
    monkeypatch.setattr(L, "aws", fake)
    assert rig.n == 1 and L.load_launches() == [] and L.LOCK.exists()
    note = L.LOCK.read_text(encoding="ascii")
    assert note.startswith("pid ") and "IN FLIGHT" in note and "--submit 1 of stage yield" in note
    assert note.index("wrote this before it called RunInstances for batch 0") < note.index("stopped after RunInstances")
    assert "why: KeyboardInterrupt" in note and "run id(s): %s\n" % YIELD_RIDS[0] in note
    assert "instance: unknown (RunInstances may have started one)" in note
    toks = L.batch_tokens(L.token_seed(COMMIT, "yield", 1, [YIELD_RIDS[0]]), list(L.REGION_ORDER))
    assert len(toks) == N_SUBNETS and all("%s %s %s" % t in note for t in toks)
    for region in L.REGION_ORDER:
        vals = ",".join(t for r, _, t in toks if r == region)
        assert "aws ec2 describe-instances --region %s --filters Name=client-token,Values=%s" % (region, vals) in note
    assert "IN FLIGHT" in capsys.readouterr().out
    assert L.stage_closed("yield") == (False, L.LOCK_HELD)
    later(clock, 0.05)                                       # 3 min later
    with pytest.raises(SystemExit, match="(?s)launch.lock exists.*IN FLIGHT"):
        submit()
    with pytest.raises(SystemExit, match="launch.lock exists"):
        L.main(["yield", "--close-stage", '--words=2026-12-20 "close it"'])
    assert rig.n == 1 and L.LOCK.exists() and len(L.load_submits()) == 1
    # the lock deleted without the launch record: the live, unrecorded i-1 refuses the --submit before any spend
    recs = _note_records(note)
    L.LOCK.unlink()
    with pytest.raises(SystemExit, match=r"1 live instance\(s\) tagged with an FR-1b stage have no launch record.*"
                                         r"i-1 \(us-east-1, running, Stage=yield\)"):
        submit()
    assert rig.n == 1 and not L.LOCK.exists() and len(L.load_submits()) == 1
    # the record added from the note, with what describe-instances shows
    assert [r["run_id"] for r in recs] == [YIELD_RIDS[0]] and recs[0]["instance_id"] is None
    assert tuple(recs[0]) == L.RECORD_KEYS and recs[0]["submit_sha256"] == L.entry_sha256(L.load_submits()[0])
    recs[0].update(instance_id="i-1", region="us-east-1", ami=L.REGIONS["us-east-1"]["ami"], submitted_utc=L._utc(T0))
    L._write_json(L.LAUNCHES, recs)
    assert L.submits_problems(L.load_submits(), L.load_launches()) == []
    with pytest.raises(SystemExit, match="have no final hours yet"):
        submit()                                             # i-1 still runs: the 2nd --submit waits for it
    finish()
    later(clock, 2)
    assert submit() == 0
    ids = [r["run_id"] for r in L.load_launches()]
    assert rig.n == 18 and sorted(ids) == sorted(YIELD_RIDS) and ids.count(YIELD_RIDS[0]) == 1
    finish()
    assert L.stage_closed("yield")[0]


def test_n1_a_failed_launches_json_write_keeps_the_lock_and_its_note_holds_the_record(rig, clock, monkeypatch):
    """Scratch scenario 2: RunInstances answered i-1, then the write of launches.json failed (a PermissionError from
    os.replace in a synced folder). The lock stays, its note names i-1 and holds the launch record to add, and a
    rerun is refused. One instance started."""
    real = L._write_json_synced

    def denied(path, obj):
        if Path(path) == L.LAUNCHES:
            raise PermissionError(13, "Access is denied")
        return real(path, obj)
    monkeypatch.setattr(L, "_write_json_synced", denied)
    with pytest.raises(PermissionError):
        submit()
    monkeypatch.setattr(L, "_write_json_synced", real)
    assert rig.n == 1 and L.load_launches() == [] and L.LOCK.exists()
    note = L.LOCK.read_text(encoding="ascii")
    assert "instance: i-1 in us-east-1 (RunInstances answered)" in note and "why: PermissionError" in note
    recs = _note_records(note)
    assert [(r["run_id"], r["instance_id"], r["region"]) for r in recs] == [(YIELD_RIDS[0], "i-1", "us-east-1")]
    assert recs[0]["submitted_utc"] == L._utc(T0) and recs[0]["submit_sha256"] == L.entry_sha256(L.load_submits()[0])
    assert L.stage_closed("yield") == (False, L.LOCK_HELD)
    later(clock, 0.05)
    with pytest.raises(SystemExit, match="launch.lock exists"):
        submit()
    assert rig.n == 1
    L._write_json(L.LAUNCHES, recs)          # the author adds the record from the note, then deletes the lock
    L.LOCK.unlink()
    assert L.submits_problems(L.load_submits(), L.load_launches()) == []
    closed, why = L.stage_closed("yield")
    assert not closed and "%s (no final rc and no final hours)" % YIELD_RIDS[0] in why


def test_n1_an_ec2_error_after_run_instances_was_called_keeps_the_lock(rig, monkeypatch):
    """A non-capacity error from run-instances can't be told apart from a CLI timeout after a start, so it keeps
    the lock too."""
    def refused(region, *args):
        raise RuntimeError("aws ec2 run-instances failed: An error occurred (InternalError) when calling the "
                           "RunInstances operation: try again")
    monkeypatch.setattr(L, "aws", refused)
    with pytest.raises(RuntimeError, match="InternalError"):
        submit()
    assert L.LOCK.exists() and "instance: unknown" in L.LOCK.read_text(encoding="ascii")
    assert L.stage_closed("yield") == (False, L.LOCK_HELD)


def test_n1_the_lock_stays_even_when_the_in_flight_note_fails(rig, monkeypatch):
    """The note written before RunInstances builds; the one the handler appends fails. The lock keeps the first note
    and gets the short one below it, which points to the first note's steps and names no EC2-only lookup (LS6-3: a
    Name tag can repeat across submits, and an ended instance leaves EC2's list)."""
    real = L.inflight_note

    def broken(stage, n, regions, inflight, err=None):
        if err is not None:
            raise ValueError("note failed")
        return real(stage, n, regions, inflight, err)

    def record(stage, row, prov, inst, *a, **k):
        if inst.get("InstanceId"):           # the record of a started instance fails; the pending one doesn't
            raise KeyError("late")
        return REAL_LAUNCH_RECORD(stage, row, prov, inst, *a, **k)
    monkeypatch.setattr(L, "inflight_note", broken)
    monkeypatch.setattr(L, "launch_record", record)
    with pytest.raises(KeyError, match="late"):
        submit()
    note = L.LOCK.read_text(encoding="ascii")
    assert L.LOCK.exists() and rig.n == 1 and "IN FLIGHT" in note and "full note failed (ValueError)" in note
    short = _notes(note)[-1]
    assert "full note failed (ValueError)" in short and "run id(s): %s." % YIELD_RIDS[0] in short
    assert ("Follow the steps of the note above, written before RunInstances, and delete this file only as they "
            "say.") in short
    assert "Name tag" not in note and "fr-fr1-" not in note
    assert note.index("wrote this before it called RunInstances") < note.index("full note failed")
    assert "Only when EC2, S3 and CloudTrail all find nothing did none start" in _notes(note)[0]


def test_l1_a_note_that_cant_be_built_or_written_stops_the_submit_before_run_instances(rig, monkeypatch):
    """Without its note in the lock a kill would leave a pid-only lock over an instance in flight, so a failed note
    stops the --submit before RunInstances, and main() releases the lock (nothing is in flight)."""
    def broken(*a, **k):
        raise ValueError("note failed")
    monkeypatch.setattr(L, "inflight_note", broken)
    with pytest.raises(ValueError, match="note failed"):
        submit()
    assert rig.attempts == [] and rig.n == 0 and not L.LOCK.exists() and L._LOCK_HOLD["note"] is None
    assert [e["n"] for e in L.load_submits()] == [1] and L.load_launches() == []      # recorded, launched nothing
    monkeypatch.setattr(L, "inflight_note", REAL_INFLIGHT_NOTE)
    real, seen = L.write_lock, []

    def denied(text):                       # a synced folder refuses the write of the note
        seen.append(text)
        if "IN FLIGHT" in text:
            raise PermissionError(13, "Access is denied")
        return real(text)
    monkeypatch.setattr(L, "write_lock", denied)
    with pytest.raises(PermissionError):
        submit()                            # the second --submit of the stage, inside its window
    assert len(seen) == 1 and "IN FLIGHT" in seen[0] and YIELD_RIDS[0] in seen[0]
    assert rig.attempts == [] and rig.n == 0 and not L.LOCK.exists() and L._LOCK_HOLD["note"] is None
    assert [e["n"] for e in L.load_submits()] == [1, 2] and L.load_launches() == []


def test_n1_an_error_before_run_instances_releases_the_lock(rig, monkeypatch):
    monkeypatch.setattr(L, "s3", lambda *a: (1, "", "AccessDenied"))
    with pytest.raises(SystemExit, match="upload failed"):
        submit()
    assert rig.n == 0 and rig.attempts == [] and not L.LOCK.exists() and L._LOCK_HOLD["note"] is None


def test_n1_a_failed_live_instance_listing_refuses_the_submit(rig, monkeypatch):
    def broken(stages=L.STAGES, regions=L.REGION_ORDER):
        raise RuntimeError("aws ec2 describe-instances failed: denied")
    monkeypatch.setattr(L, "live_instances", broken)
    with pytest.raises(SystemExit, match="could not list the live instances of the FR-1b stages"):
        submit()
    assert rig.n == 0 and L.load_submits() == [] and not L.LOCK.exists()


def test_live_instances_lists_every_fr1b_stages_tagged_live_instances_in_every_region(monkeypatch):
    calls = []

    def tagged(iid, state, stage):
        return {"InstanceId": iid, "State": {"Name": state},
                "Tags": [{"Key": "Project", "Value": L.PROJECT_TAG}, {"Key": "Stage", "Value": stage}]}

    def fake(region, *args):
        calls.append((region,) + args)
        if region == "us-east-1":
            return {"Reservations": [{"Instances": [tagged("i-a", "running", "supply")]},
                                     {"Instances": [tagged("i-b", "pending", "yield")]}]}
        return {"Reservations": [{"Instances": [tagged("i-c", "stopping", "extension")]}]}
    monkeypatch.setattr(L, "aws", fake)
    live = L.live_instances()
    assert live == {"i-a": ("us-east-1", "running", "supply"), "i-b": ("us-east-1", "pending", "yield"),
                    "i-c": ("us-east-2", "stopping", "extension")}
    assert [c[0] for c in calls] == list(L.REGION_ORDER)
    for c in calls:
        assert c[1:4] == ("ec2", "describe-instances", "--filters")
        assert set(c[4:]) == {"Name=tag:Project,Values=flight-recorder-fr1",
                              "Name=tag:Stage,Values=yield,supply,extension",
                              "Name=instance-state-name,Values=pending,running,stopping,shutting-down"}
    recs = [{"stage": "supply", "run_id": "r", "instance_id": "i-a"}, {"stage": "yield", "run_id": "q",
                                                                      "instance_id": "i-c"}]
    fail = L.unrecorded_problems(recs, live)
    assert len(fail) == 1 and "i-b (us-east-1, pending, Stage=yield)" in fail[0]
    assert "i-a" not in fail[0] and "i-c" not in fail[0]                    # a record of any stage names it
    assert L.unrecorded_problems(recs + [dict(recs[0], instance_id="i-b")], live) == []
    tags = {t["Key"]: t["Value"] for t in L.run_spec("supply", 0, "us-east-1", "g6e.xlarge", "ondemand",
                                                     "subnet-x")["TagSpecifications"][0]["Tags"]}
    assert tags["Project"] == L.PROJECT_TAG and tags["Stage"] == "supply"
    assert not set(L.STAGES) & set(J.fr1_job.STAGES)          # no FR-1 instance carries an FR-1b stage tag


# ------------------------------------------------------------------------------------------
# L1: the IN FLIGHT note is in the lock before RunInstances runs, so a kill that runs no Python code leaves it
def test_l1_the_lock_holds_the_batchs_note_while_run_instances_runs_and_its_pid_line_after_the_records(
        rig, monkeypatch):
    """A kill runs no handler, so what the lock holds while RunInstances runs is what a kill leaves: the batch's IN
    FLIGHT note, naming its run id and the ClientToken in use. Once the batch's launch records are written, or every
    region and subnet missed capacity, the lock holds its pid line only."""
    rig.miss = {YIELD_RIDS[1]}
    fake, during, writes, real = L.aws, [], [], L.write_lock

    def ec2(region, *args):
        during.append((rid_of_call(args), spec_of(args)["ClientToken"], L.LOCK.read_text(encoding="ascii")))
        return fake(region, *args)

    def spy(text):
        real(text)
        writes.append((L.LOCK.read_text(encoding="ascii"), {r["run_id"] for r in L.load_launches()}))
    monkeypatch.setattr(L, "aws", ec2)
    monkeypatch.setattr(L, "write_lock", spy)
    assert submit() == 0
    pid = _pid_line()
    assert len(during) == 17 + N_SUBNETS                     # 17 starts, and every subnet tried for YIELD_RIDS[1]
    for rid, tok, held in during:
        assert held.startswith(pid) and held.count("IN FLIGHT") == 1
        assert "wrote this before it called RunInstances" in held and "instance: unknown" in held
        assert "run id(s): %s\n" % rid in held and tok in held
        assert _note_records(held)[0]["run_id"] == rid and _note_records(held)[0]["instance_id"] is None
    assert len(writes) == 2 * len(YIELD_RIDS)               # per batch: the note, then the pid line
    for k, rid in enumerate(YIELD_RIDS):
        (note, before), (back, after) = writes[2 * k], writes[2 * k + 1]
        assert note.startswith(pid) and "for batch %d." % k in note and "run id(s): %s\n" % rid in note
        assert rid not in before
        assert back == pid and (rid in after) == (rid != YIELD_RIDS[1])
    assert not L.LOCK.exists() and L.stage_closed("yield")[0] is False


def test_l1_a_launcher_killed_while_run_instances_runs_leaves_the_note_and_the_lock_refuses(rig, clock, monkeypatch):
    """The reviewer's hard kill: the launcher dies while RunInstances starts the 4th instance, and no Python code
    runs. Here the kill is an exception that stand-ins for the handler and for main()'s release let through, so the
    lock is left as a kill leaves it. It holds the batch's note, so the next --submit, --close-stage and
    stage_closed() refuse, and its record clears it. A lock deleted without the record is still refused by the live
    check, and once the record is added the run id launches once."""
    class Killed(BaseException):
        pass
    fake = L.aws

    def ec2(region, *args):
        out = fake(region, *args)
        if rid_of_call(args) == YIELD_RIDS[3]:
            raise Killed()                                   # i-4 started, and the process died
        return out
    monkeypatch.setattr(L, "aws", ec2)
    monkeypatch.setattr(L, "hold_inflight", lambda *a, **k: None)     # a kill runs no handler ...
    monkeypatch.setattr(L, "release_lock", lambda: None)              # ... and no finally
    with pytest.raises(Killed):
        submit()
    monkeypatch.setattr(L, "aws", fake)
    monkeypatch.setattr(L, "release_lock", REAL_RELEASE_LOCK)
    held = L.LOCK.read_text(encoding="ascii")
    assert rig.n == 4 and [r["run_id"] for r in L.load_launches()] == YIELD_RIDS[:3]    # i-4 runs unrecorded
    seed = L.token_seed(COMMIT, "yield", 1, [YIELD_RIDS[3]])
    first = L.batch_tokens(seed, list(L.REGION_ORDER))[0]
    assert held.startswith(_pid_line()) and "for batch 3." in held and "run id(s): %s\n" % YIELD_RIDS[3] in held
    assert first[2] in held and "Name=client-token,Values=%s" % first[2] in held
    assert L.stage_closed("yield") == (False, L.LOCK_HELD)
    later(clock, 0.05)
    with pytest.raises(SystemExit, match="(?s)launch.lock exists.*IN FLIGHT.*follow its steps before you delete it"):
        submit()
    with pytest.raises(SystemExit, match="launch.lock exists"):
        L.main(["yield", "--close-stage", '--words=2026-12-20 "close it"'])
    assert rig.n == 4
    # the lock deleted before the note's steps were done: the live check refuses the next --submit
    recs = _note_records(held)
    L.LOCK.unlink()
    finish()                                                 # i-1 to i-3 end
    later(clock, 2)
    with pytest.raises(SystemExit, match=r"i-4 \(us-east-1, running, Stage=yield\)"):
        submit()
    assert rig.n == 4 and not L.LOCK.exists()
    # the record from the note, filled in from the describe-instances answer
    assert [r["run_id"] for r in recs] == [YIELD_RIDS[3]] and recs[0]["instance_id"] is None
    recs[0].update(instance_id="i-4", region="us-east-1", ami=L.REGIONS["us-east-1"]["ami"], submitted_utc=L._utc(T0))
    L._write_json(L.LAUNCHES, L.load_launches() + recs)
    assert L.submits_problems(L.load_submits(), L.load_launches()) == []
    finish()
    assert submit() == 0
    ids = [r["run_id"] for r in L.load_launches()]
    assert sorted(ids) == sorted(YIELD_RIDS) and ids.count(YIELD_RIDS[3]) == 1 and rig.n == 18


def test_l1_a_supply_submit_is_refused_while_a_live_yield_instance_has_no_launch_record(rig, clock):
    """The reviewer's scratch case: the yield stage reads closed from its records, while i-99, tagged Stage=yield,
    runs with no launch record. The live check looked at Stage=supply only, and a supply --submit launched 18. It
    now covers every FR-1b stage."""
    assert submit() == 0
    finish()
    assert L.stage_closed("yield")[0]
    rig.started["i-99"], rig.state["i-99"] = ("us-east-2", "yield"), "running"
    supply_ready("I1")
    rig.approvals = approvals("yield", "supply")
    later(clock, 3)
    with pytest.raises(SystemExit, match=r"1 live instance\(s\) tagged with an FR-1b stage have no launch record.*"
                                         r"i-99 \(us-east-2, running, Stage=yield\)"):
        submit("supply")
    assert L.stage_submits(L.load_submits(), "supply") == [] and L.stage_records("supply") == []
    assert rig.n == 18 and not L.LOCK.exists()
    rig.state["i-99"] = "terminated"                         # ended, with the author's leave
    assert submit("supply") == 0 and len(L.stage_records("supply")) == 18


# ------------------------------------------------------------------------------------------
# N2: a NotFound read right after launch makes no final hours, and a later --submit reads EC2's state fresh
def test_n2_a_notfound_read_right_after_launch_makes_no_final_hours(rig, clock, monkeypatch):
    """Scratch scenario: --status 10 s after launch, and EC2 answers NotFound for the newest instance. FR-1's
    measure_hours() alone makes that "gone" final hours; record_hours() reads it as unknown for GONE_GRACE_H."""
    monkeypatch.setattr(L, "record_hours", REAL_RECORD_HOURS)
    assert submit() == 0
    recs = L.stage_records("yield")
    newest = recs[-1]["instance_id"]
    raw = {newest: {"state": "gone", "launch": None, "end": None}}
    assert L.measure_hours(recs[-1:], raw, {})[newest]["final"] is True      # the hazard, in FR-1's functions
    later(clock, 10 / 3600.0)
    assert L.settle_info(recs, raw)[newest]["state"] == "unknown" and raw[newest]["state"] == "gone"
    rig.state[newest] = "gone"
    assert L.print_status("yield") == 0
    assert not L.hours_final(L.R.load_instance_hours(L.INSTANCE_HOURS), newest)
    assert newest not in L.load_hours_source()
    later(clock, 0.5)
    rig.state[newest] = "running"                 # EC2 has caught up
    assert L.print_status("yield") == 0
    assert not L.hours_final(L.R.load_instance_hours(L.INSTANCE_HOURS), newest)
    later(clock, L.GONE_GRACE_H + 0.01)
    rig.state[newest] = "gone"                    # NotFound past the grace: FR-1's bound, final
    assert L.print_status("yield") == 0
    assert L.hours_final(L.R.load_instance_hours(L.INSTANCE_HOURS), newest)
    assert L.load_hours_source()[newest]["source"] == "bound"


def test_n2_a_later_submit_is_refused_while_ec2_shows_an_earlier_instance_not_ended(rig, clock):
    """instance_hours.json holds final hours for the last instance (a NotFound read once made it "gone"), but EC2
    now says otherwise. submit_problems() alone passes; the fresh read refuses the 2nd --submit until EC2 shows the
    instance ended."""
    rig.miss = {YIELD_RIDS[0]}
    assert submit() == 0
    finish()
    h = L.R.load_instance_hours(L.INSTANCE_HOURS)
    last = L.load_launches()[-1]["instance_id"]
    h[last] = {"hours": 0.0014, "final": True}
    L._write_json(L.INSTANCE_HOURS, h)
    later(clock, 0.5)
    rig.miss = set()
    assert L.submit_problems("yield", L.load_submits(), L.load_launches(), h, YIELD_RIDS) == []     # the hole
    for state, shown in (("running", "running"), ("unknown", "unknown"), ("gone", "unknown"), ("pending", "pending")):
        rig.state[last] = state
        with pytest.raises(SystemExit, match=r"don't read as ended in EC2 now: %s \(%s\)" % (last, shown)):
            submit()
    assert rig.n == 17 and len(L.load_submits()) == 1 and not L.LOCK.exists()
    rig.state[last] = "terminated"
    assert submit() == 0 and rig.n == 18


def test_l2_status_shows_a_notfound_read_right_after_launch_as_unknown_and_collect_waits(
        rig, clock, monkeypatch, capsys):
    """The reviewer's scratch case: a NotFound read 10 s after launch gave the row {state: gone, final: False, lost:
    True}, and --collect counted that booting run as not waiting. status_rows() now reads the settled state, so the
    row is unknown and not lost, and --collect refuses with 'no final rc yet'. Past GONE_GRACE_H a NotFound read
    shows LOST, as in FR-1."""
    assert submit() == 0
    recs = L.stage_records("yield")
    newest = recs[-1]["instance_id"]
    monkeypatch.setattr(L, "read_status", lambda rec: None if rec["instance_id"] == newest else {
        "run_id": rec["run_id"], "step": 399, "rc": 0, "ts": "t"})
    for r in recs[:-1]:
        rig.state[r["instance_id"]] = "terminated"
    rig.state[newest] = "gone"
    later(clock, 10 / 3600.0)
    row = next(r for r in L.status_rows("yield") if r["instance_id"] == newest)
    assert (row["state"], row["final"], row["lost"]) == ("unknown", False, False)
    capsys.readouterr()
    assert L.print_status("yield") == 0
    out = capsys.readouterr().out
    assert "LOST" not in out and "lost (instance down, no rc) 0, still running or queued 1" in out
    with pytest.raises(SystemExit, match="1 of 18 launched runs of yield have no final rc yet"):
        L.collect("yield")
    assert not L.result_dir("yield").exists()                # nothing was read or copied
    later(clock, L.GONE_GRACE_H + 0.01)
    row = next(r for r in L.status_rows("yield") if r["instance_id"] == newest)
    assert (row["state"], row["final"], row["lost"]) == ("gone", False, True)


# ------------------------------------------------------------------------------------------
# GR-14: --collect refuses a file that S3 lists but that failed to download
def _s3_key(rid, name):
    return "%s/%s/%s" % (L.stage_key("yield"), rid, name)


def _collect_rig(monkeypatch, listing, fail, foreign=(), changed=()):
    """--collect over the rig's launched yield runs, each final with rc 0: S3 holds the keys in listing, and a
    download of (run id, name) in fail fails. A run id in foreign downloads another run's status.json. A (run id,
    name) in changed downloads other bytes than before (a status.json with rc "interrupted", or a longer log). The
    files are placeholders, and a result file isn't JSON, so the gate's screen_read reads it as unreadable (decision
    (h) then refuses one that a status copy records present); no run data is read."""
    def rows(stage):
        hours = L.R.load_instance_hours(L.INSTANCE_HOURS)
        return [{"run_id": r["run_id"], "instance_id": r["instance_id"], "region": r["region"], "state": "terminated",
                 "step": 399, "rc": 0, "ts": "t", "final": True, "lost": False, "malformed": False,
                 "hours": hours.get(r["instance_id"])} for r in L.stage_records(stage)]

    def download(uri, dest):
        rid, name = uri.split("/")[-2:]
        if _s3_key(rid, name) not in listing or (rid, name) in fail:
            return False
        moved = (rid, name) in changed
        body = {"status.json": json.dumps({"run_id": "other" if rid in foreign else rid, "step": 399,
                                           "rc": "interrupted" if moved else 0, "ts": "t"}),
                "result.json": "placeholder result file of %s\n" % rid}.get(name,
                                                                            "STEP 399\n" + ("more\n" if moved else ""))
        Path(dest).write_text(body, encoding="ascii")
        return True
    monkeypatch.setattr(L, "status_rows", rows)
    monkeypatch.setattr(L, "_download", download)
    monkeypatch.setattr(L, "s3", lambda *a: (0, listing_text(sorted(listing)), "") if a[0] == "ls" else (0, "", ""))


def _all_hours_final():
    L._write_json(L.INSTANCE_HOURS, {r["instance_id"]: {"hours": 1.4, "final": True} for r in L.load_launches()})


@pytest.mark.parametrize("name", L.COLLECT_NAMES)
def test_gr14_a_listed_file_that_fails_to_download_refuses_collect_and_keeps_the_stage_open(
        rig, clock, monkeypatch, capsys, name):
    """Probe C's gap: a run's file is in S3 but its download fails. --collect copies nothing of that run, writes no
    manifest and refuses, so the run has no final rc and the gate can't see rc 1 with no result file. A second
    --collect that gets every file closes the stage. A run whose instance never uploaded result.json records
    s3_result_json absent, and one that never uploaded job.log records s3_job_log absent (GR-20). The manifest then
    lists every result file, job.log and status copy, each by its path under the stage folder."""
    assert submit() == 0
    _all_hours_final()
    later(clock, 3)
    listing = ({_s3_key(rid, n) for rid in YIELD_RIDS for n in L.COLLECT_NAMES}
               - {_s3_key(YIELD_RIDS[5], "result.json"), _s3_key(YIELD_RIDS[6], "job.log")})
    bad = YIELD_RIDS[3]
    fail = {(bad, name)}
    _collect_rig(monkeypatch, listing, fail)
    sdir = L.result_dir("yield")
    with pytest.raises(SystemExit, match=r"REFUSE: run\(s\) with a file --collect couldn't take: %s \(%s listed in S3 "
                                         r"but not downloaded\)" % (bad, re.escape(name))):
        L.collect("yield")
    assert "FAILED: %s listed in S3 but not downloaded" % name in capsys.readouterr().out
    assert not (sdir / "MANIFEST.sha256").exists()
    for p in (sdir / (bad + ".json"), sdir / "status" / (bad + ".json"), sdir / "logs" / (bad + ".log"),
              sdir / "logs" / (bad + ".boot.log")):
        assert not p.exists(), p.name
    copies = {rid: json.loads((sdir / "status" / (rid + ".json")).read_text(encoding="utf-8"))
              for rid in YIELD_RIDS if rid != bad}
    assert all((d["run_id"], d["rc"], d["step"]) == (rid, 0, 399) for rid, d in copies.items())
    assert {rid: d["s3_result_json"] for rid, d in copies.items()} == {
        rid: "absent" if rid == YIELD_RIDS[5] else "present" for rid in copies}
    assert {rid: d["s3_job_log"] for rid, d in copies.items()} == {
        rid: "absent" if rid == YIELD_RIDS[6] else "present" for rid in copies}
    assert not (sdir / "logs" / (YIELD_RIDS[6] + ".log")).exists()
    closed, why = L.stage_closed("yield")
    assert not closed and "%s (no final rc)" % bad in why
    fail.clear()                                             # the retry gets every file
    assert L.collect("yield") == 0
    text = (sdir / "MANIFEST.sha256").read_text(encoding="ascii")
    assert text.endswith("\n") and "\r" not in text and "\\" not in text
    man = dict(reversed(ln.split("  ", 1)) for ln in text.splitlines())
    assert sorted(man) == sorted([rid + ".json" for rid in YIELD_RIDS if rid != YIELD_RIDS[5]]
                                 + ["logs/%s.log" % rid for rid in YIELD_RIDS if rid != YIELD_RIDS[6]]
                                 + ["status/%s.json" % rid for rid in YIELD_RIDS])
    assert all(man[name] == sha_of(sdir / name) for name in man)
    assert not any(name.endswith(".boot.log") for name in man)          # boot.log changes after the final rc
    d = json.loads((sdir / "status" / (bad + ".json")).read_text(encoding="utf-8"))
    assert (d["s3_result_json"], d["s3_job_log"]) == ("present", "present")
    assert L.stage_closed("yield")[0]
    # X6: the gate reads the tree this --collect wrote: its <run_id>.json, logs/<run_id>.log and status/<run_id>.json
    # manifest lines and each status copy's s3_result_json and s3_job_log. score_rows() still classes every run and
    # raises no problem. The verdict and the census refuse this tree, though. Under the main session's decision 3
    # (X3), YIELD_RIDS[5]'s copy records s3_result_json absent with rc 0 and YIELD_RIDS[6]'s records s3_job_log absent
    # with rc 0. Under its decision (h) of 2026-12-18, every copy but YIELD_RIDS[5]'s records s3_result_json present
    # while the collected result file, a placeholder that isn't JSON, is one screen_read.load reads as unreadable.
    # DEVIATIONS.md holds no ACCEPT_ABSENT row for any of them. Only with such a row would the verdict class a run as
    # score_rows() does here.
    import yield_gate as G

    def never(*a, **k):
        raise AssertionError("a placeholder result file reached the sealed step or the provenance check")
    rows_all = [("yield", r) for r in L.plan_rows(make_plan(), "yield")]
    objs, extras, inputs, problems = G.score_rows(L.RUNS_DIR, rows_all, L.load_launches(),
                                                  L.R.load_instance_hours(L.INSTANCE_HOURS), {}, never, never)
    assert problems == []
    cls = {o["run_id"]: o["class"] for o in objs}
    assert cls == {rid: "not_run" if rid == YIELD_RIDS[6] else "scored" for rid in YIELD_RIDS}   # classing alone
    assert all(extras[rid]["rc"] == 0 for rid in YIELD_RIDS)
    assert len(inputs) == len(man) + 1 and sorted(inputs.values()) == sorted(list(man.values()) + [
        sha_of(sdir / "MANIFEST.sha256")])                   # every listed file, and the manifest itself
    no_rows = L.RUNS_DIR / "DEVIATIONS_no_accept_rows.md"    # the gate's DEVIATIONS.md with no ACCEPT_ABSENT row
    no_rows.write_text("# FR-1b deviations: test copy with no rows\n", encoding="ascii")
    monkeypatch.setattr(G, "DEVIATIONS_FILE", no_rows)
    fail, acc = G.absent_upload_problems(L.RUNS_DIR, rows_all, L.load_launches())
    assert acc == [] and len(fail) == len(YIELD_RIDS), fail
    told = {f.split(" (stage yield) has a failed upload: its status copy records ", 1)[0]: f for f in fail}
    assert sorted(told) == sorted(YIELD_RIDS), fail
    assert "records s3_result_json 'absent' with rc 0." in told[YIELD_RIDS[5]], fail                   # X3
    assert "records s3_job_log 'absent' with rc 0" in told[YIELD_RIDS[6]], fail                        # X3
    unread = [rid for rid in YIELD_RIDS if "s3_result_json 'present'" in told[rid] and "unreadable" in told[rid]]
    assert unread == [rid for rid in YIELD_RIDS if rid != YIELD_RIDS[5]], fail                         # (h)
    assert all("ACCEPT_ABSENT <run_id> <YYYY-MM-DD> <reason>" in f for f in fail), fail


def test_gr14_an_incomplete_or_failed_listing_refuses_collect(rig, clock, monkeypatch):
    assert submit() == 0
    _all_hours_final()
    listing = {_s3_key(rid, n) for rid in YIELD_RIDS[1:] for n in L.COLLECT_NAMES}
    _collect_rig(monkeypatch, listing, set())
    with pytest.raises(SystemExit, match="lacks the status.json --status just read for %s" % YIELD_RIDS[0]):
        L.collect("yield")
    assert not (L.result_dir("yield") / "status").exists()
    monkeypatch.setattr(L, "s3", lambda *a: (255, "", "AccessDenied") if a[0] == "ls" else (0, "", ""))
    with pytest.raises(SystemExit, match="--collect could not list"):
        L.collect("yield")


def test_gr14_a_status_json_of_another_run_refuses_collect(rig, clock, monkeypatch):
    assert submit() == 0
    _all_hours_final()
    listing = {_s3_key(rid, n) for rid in YIELD_RIDS for n in L.COLLECT_NAMES}
    _collect_rig(monkeypatch, listing, set(), foreign={YIELD_RIDS[2]})
    with pytest.raises(SystemExit, match=r"%s \(status.json is not a status of this run\)" % YIELD_RIDS[2]):
        L.collect("yield")
    sdir = L.result_dir("yield")
    assert not (sdir / "status" / (YIELD_RIDS[2] + ".json")).exists() and not (sdir / "MANIFEST.sha256").exists()
    assert not L.stage_closed("yield")[0]


# ------------------------------------------------------------------------------------------
# GR-20, the launcher half: a listed job.log or status copy is never overwritten with other bytes
@pytest.mark.parametrize("name,rel", [("job.log", "logs/%s.log"), ("status.json", "status/%s.json")])
def test_gr20_collect_leaves_a_listed_job_log_or_status_copy_that_s3_changed_and_refuses(
        rig, clock, monkeypatch, name, rel):
    """Once MANIFEST.sha256 lists a job.log or status copy, a --collect that downloads other bytes for it leaves the
    file and the manifest as they are and refuses, as it does for a changed result file. The same bytes again change
    nothing."""
    assert submit() == 0
    _all_hours_final()
    later(clock, 3)
    listing = {_s3_key(rid, n) for rid in YIELD_RIDS for n in L.COLLECT_NAMES}
    _collect_rig(monkeypatch, listing, set())
    assert L.collect("yield") == 0
    sdir, rel = L.result_dir("yield"), rel % YIELD_RIDS[2]
    mp = sdir / "MANIFEST.sha256"
    before, man_before = (sdir / rel).read_bytes(), mp.read_bytes()
    assert L.read_manifest(mp)[rel] == hashlib.sha256(before).hexdigest()
    assert L.collect("yield") == 0 and mp.read_bytes() == man_before and (sdir / rel).read_bytes() == before
    _collect_rig(monkeypatch, listing, set(), changed={(YIELD_RIDS[2], name)})
    with pytest.raises(SystemExit, match=r"collected file\(s\) differ from S3's, or from what "
                                         r"runs/fr1b/yield/MANIFEST.sha256 recorded, and were left unchanged: %s$"
                                         % re.escape(rel)):
        L.collect("yield")
    assert (sdir / rel).read_bytes() == before and mp.read_bytes() == man_before
    assert L.stage_closed("yield")[0]                        # the copy on disk still holds its final rc


def test_gr20_collect_writes_no_status_copy_without_a_final_rc_and_lists_every_one_it_writes(rig, clock, monkeypatch):
    """Every status copy --collect writes holds a final rc, so every one can be listed: a lost run whose instance
    hours aren't final gets none (it would be replaced by rc lost later, and a listed file is never replaced)."""
    assert submit() == 0
    _all_hours_final()
    lost = L.load_launches()[7]
    h = L.R.load_instance_hours(L.INSTANCE_HOURS)
    h[lost["instance_id"]] = {"hours": 0.4, "final": False}
    L._write_json(L.INSTANCE_HOURS, h)
    listing = {_s3_key(rid, n) for rid in YIELD_RIDS for n in L.COLLECT_NAMES} - {
        _s3_key(lost["run_id"], n) for n in ("result.json", "job.log")}
    _collect_rig(monkeypatch, listing, set())
    rows = L.status_rows

    def with_lost(stage):
        out = rows(stage)
        for r in out:
            if r["run_id"] == lost["run_id"]:
                r.update(state="shutting-down", step=2, rc=None, final=False, lost=True)
        return out
    monkeypatch.setattr(L, "status_rows", with_lost)
    real = L._download

    def null_rc(uri, dest):                                  # S3's status.json of the lost run: rc null
        ok = real(uri, dest)
        if ok and uri.endswith("/%s/status.json" % lost["run_id"]):
            Path(dest).write_text(json.dumps({"run_id": lost["run_id"], "step": 2, "rc": None, "ts": "t"}),
                                  encoding="ascii")
        return ok
    monkeypatch.setattr(L, "_download", null_rc)
    later(clock, 3)
    assert L.collect("yield") == 0
    sdir = L.result_dir("yield")
    copies = sorted(p.name for p in (sdir / "status").iterdir())
    assert copies == sorted(rid + ".json" for rid in YIELD_RIDS if rid != lost["run_id"])
    assert all(json.loads((sdir / "status" / c).read_text(encoding="utf-8"))["rc"] == 0 for c in copies)
    assert {n for n in L.read_manifest(sdir / "MANIFEST.sha256") if n.startswith("status/")} == {
        "status/" + c for c in copies}
    h[lost["instance_id"]] = {"hours": 0.41, "final": True}
    L._write_json(L.INSTANCE_HOURS, h)
    assert L.collect("yield") == 0
    d = json.loads((sdir / "status" / (lost["run_id"] + ".json")).read_text(encoding="utf-8"))
    assert (d["rc"], d["s3_result_json"], d["s3_job_log"]) == (L.LOST_RC, "absent", "absent")
    assert L.read_manifest(sdir / "MANIFEST.sha256")["status/%s.json" % lost["run_id"]] == sha_of(
        sdir / "status" / (lost["run_id"] + ".json"))


def test_status_rows_and_write_manifest_differ_from_fr1s_only_as_chosen(tmp_path):
    """status_rows is FR-1's with one line changed (L2). write_manifest writes FR-1's bytes for result files and
    names a job.log or status copy by its path under the stage folder (GR-20); both refuse a changed line."""
    fr1_src = FR1_LAUNCHER_FILE.read_text(encoding="utf-8")
    fr1_fn = {n.name: n for n in ast.parse(fr1_src).body if isinstance(n, ast.FunctionDef)}
    mine_fn = {n.name: n for n in ast.parse(LAUNCHER_FILE.read_text(encoding="utf-8")).body
               if isinstance(n, ast.FunctionDef)}
    assert set(CHANGED_FROM_FR1) <= set(fr1_fn) and not set(CHANGED_FROM_FR1) & set(UNCHANGED_FUNCTIONS)
    seg = ast.get_source_segment(fr1_src, fr1_fn["status_rows"])
    assert seg.count("info = instance_info(recs)") == 1
    want = ast.parse(seg.replace("info = instance_info(recs)", "info = settle_info(recs, instance_info(recs))"))
    assert ast.dump(want.body[0]) == ast.dump(mine_fn["status_rows"])
    ns = {"hashlib": hashlib, "Path": Path}
    exec(compile(ast.Module(body=[fr1_fn["write_manifest"]], type_ignores=[]), "fr1_write_manifest", "exec"), ns)
    for d in ("a", "b"):
        for i in range(3):
            (tmp_path / d / ("r%d.json" % i)).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / d / ("r%d.json" % i)).write_bytes(b"result %d\n" % i)
    ns["write_manifest"](tmp_path / "a" / "MANIFEST.sha256", sorted((tmp_path / "a").glob("r*.json")))
    L.write_manifest(tmp_path / "b" / "MANIFEST.sha256", sorted((tmp_path / "b").glob("r*.json")))
    assert (tmp_path / "a" / "MANIFEST.sha256").read_bytes() == (tmp_path / "b" / "MANIFEST.sha256").read_bytes()
    for sub, name in (("logs", "r0.log"), ("status", "r0.json")):
        (tmp_path / "b" / sub).mkdir()
        (tmp_path / "b" / sub / name).write_bytes(b"x\n")
    files = [tmp_path / "b" / "logs" / "r0.log", tmp_path / "b" / "status" / "r0.json"]
    L.write_manifest(tmp_path / "b" / "MANIFEST.sha256", files)
    lines = (tmp_path / "b" / "MANIFEST.sha256").read_text(encoding="ascii").splitlines()
    x = hashlib.sha256(b"x\n").hexdigest()
    assert "%s  logs/r0.log" % x in lines and "%s  status/r0.json" % x in lines and len(lines) == 5
    assert "%s  r0.json" % hashlib.sha256(b"result 0\n").hexdigest() in lines      # not taken by status/r0.json
    (tmp_path / "b" / "status" / "r0.json").write_bytes(b"y\n")
    with pytest.raises(SystemExit, match="status/r0.json changed since MANIFEST.sha256 recorded it"):
        L.write_manifest(tmp_path / "b" / "MANIFEST.sha256", files)


def test_build_choices_each_carry_their_own_delegated_line():
    """Each build choice opens with a CHOICE line and is followed, before the next choice, by its own DELEGATED line,
    the whole sentence on one line (the brief: one DELEGATED line per choice, not one over many)."""
    delegated = ("DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final "
                 "text and can veto it.")
    lines = L.__doc__.splitlines()
    at = [i for i, line in enumerate(lines) if line.startswith("CHOICE (made after the data): ")]
    assert len(at) == 27
    assert sum("DELEGATED" in line for line in lines) == len(at)
    for start, end in zip(at, at[1:] + [len(lines)]):
        own = [lines[i] for i in range(start + 1, end) if "DELEGATED" in lines[i]]
        assert own == [delegated], lines[start]
    assert sum("CHOICE (made after the data)" in line for line in lines) == len(at)


def test_the_choice_on_the_notes_steps_says_when_the_lock_goes_as_gates_4_7_does():
    """The main session's decision (b) of 2026-12-18: the docstring CHOICE on the IN FLIGHT note's steps names the
    record cases beside the all-find-nothing one, in GATES.md section 4.7's words, as the note's steps 1 and 6 do. It
    says nothing else on when the lock goes, and the lock CHOICE before it leaves that to the note's steps.
    The eighth review (LS8-2) pinned the note-steps CHOICE's last sentences, the S3-only CHOICE's keep-the-lock
    words and the hold CHOICE's last sentence. The ninth review (LT7-2) found other sentences on when the lock goes
    still free, so the hold, note-steps and S3-only CHOICEs are now pinned whole, each from its CHOICE line to its
    DELEGATED line with blanks normalized. Every other sentence of the module docstring that the word filter below
    finds (the lock, or a word for its going) is pinned to the list here. Among them are the WHAT bullet's
    lock_is_bare() sentence and the _write_json_synced() CHOICE's "Only then" sentence. The tenth review (LTR10-3)
    found that no test read the function docstrings, such as lock_is_bare()'s "main() deletes the lock only when
    this is True." So the same filter now runs over every function docstring in the launcher too, and what it finds
    is pinned to a second list. A sentence outside the three CHOICEs that uses none of the filter's words isn't
    caught, in the module docstring or in a function's."""
    doc = " ".join(L.__doc__.split())

    def choice_at(head):          # a CHOICE from its CHOICE line up to its DELEGATED line, blanks normalized
        at = doc.index(head)
        return doc[at:doc.index("DELEGATED", at)].strip()

    hold = choice_at("CHOICE (made after the data): the lock file is the record of what's in flight.")
    choice = choice_at("CHOICE (made after the data): the IN FLIGHT note's steps start with runs/fr1b/launches.json.")
    s3_only = choice_at("CHOICE (made after the data): when S3 shows a file the instance wrote")
    gates = " ".join((FR1B / "GATES.md").read_text(encoding="utf-8").split())
    sec47 = gates[gates.index("### 4.7 "):gates.index("### 4.8 ")]
    for words in ("The lock is deleted once launches.json holds a record for every run id the note names, whether it "
                  "was already there or was just added from an EC2 or CloudTrail answer.",
                  "It's also deleted once EC2, S3 and CloudTrail all find nothing",
                  "In every other case it stays"):
        assert words in choice and words in sec47, words
    assert hold == (                                            # the hold CHOICE, pinned whole (LT7-2)
        "CHOICE (made after the data): the lock file is the record of what's in flight. Before submit() calls "
        "RunInstances for a batch, it writes an IN FLIGHT note into runs/fr1b/launch.lock and flushes it to disk "
        "(write_lock()). The note holds the batch's run ids, every ClientToken the batch may use, the read-only EC2, "
        "S3 and CloudTrail commands that find its instance, the launch records to add and the steps that clear the "
        "lock. Once the batch's launch records are on disk, or every region and subnet answered a capacity code, the "
        "lock goes back to its pid line. So a launcher that stops in between leaves the note even when no Python "
        "code runs (a closed window, taskkill, a crash, a reboot), and a lock that holds only its pid line, or "
        "nothing, means nothing was in flight. An exception or Ctrl+C in between also appends a note with why, and "
        "with the instance when RunInstances answered (hold_lock()). When it comes after the batch's records were "
        "written, the handler puts the lock back to its pid line instead. main() reads the file: it deletes the lock "
        "only when no note was appended and the file holds no more than its pid line (lock_is_bare()). So a second "
        "Ctrl+C that escapes the handler still leaves the note written ahead. The hold is kept even after an EC2 API "
        "error, which most likely started nothing, since a CLI timeout can't be told apart from it safely. A note "
        "that can't be built or written stops the --submit before RunInstances. Every --submit, --close-stage and "
        "stage_closed() refuse while the lock exists. The author (or the main session on his word) follows the "
        "note's steps and deletes the lock only when they say to."), hold
    assert choice == (                                          # the note-steps CHOICE, pinned whole from its start
        "CHOICE (made after the data): the IN FLIGHT note's steps start with runs/fr1b/launches.json. When it "
        "already holds a launch record for every run id the note names, the launcher stopped after writing them, so "
        "nothing is added. Otherwise the note's describe-instances lines are run, and an instance they list gets the "
        "note's records, filled in from that answer. When they list no instance, they're run again no sooner than "
        "GONE_GRACE_H (1 h) after the note was written, the time settle_info() gives EC2 to show a new instance. "
        "When they still list none, the note's S3 and CloudTrail lines are run, since EC2 lists an ended instance "
        "for only about an hour (GATES.md section 4.7 and the main session's decision of 2026-12-13). There is one "
        "`aws s3 ls` of each run id's prefix. In S3 only a file the instance writes counts (status.json, boot.log, "
        "job.log or result.json), since the launcher puts job.py and job.py.lock there before RunInstances. There is "
        "one CloudTrail lookup-events of RunInstances per region, kept by --query to the events that hold one of the "
        "batch's ClientTokens. A RunInstances event there with no errorCode gets the note's records, filled in from "
        "that event. Only when EC2, S3 and CloudTrail all find nothing did none start. The lock is deleted once "
        "launches.json holds a record for every run id the note names, whether it was already there or was just "
        "added from an EC2 or CloudTrail answer. It's also deleted once EC2, S3 and CloudTrail all find nothing. In "
        "every other case it stays (the note's steps 1 and 6, GATES.md section 4.7 and the main session's correction "
        "of 2026-12-18). The CloudTrail command wasn't checked against AWS's documentation (the build had no "
        "network)."), choice
    assert s3_only == (                                         # the S3-only CHOICE, pinned whole
        "CHOICE (made after the data): when S3 shows a file the instance wrote but neither EC2 nor CloudTrail shows "
        "the instance, the note says to keep the lock and take it to the author. A launch record needs the instance "
        "id, which S3 doesn't hold, and a record with no instance id counts as no launch, so its run id could launch "
        "again."), s3_only
    assert "Only when EC2, S3 and CloudTrail all find nothing did none start." in choice     # LS8-2's pins, kept
    assert "the note says to keep the lock and take it to the author" in s3_only
    assert hold.endswith("Every --submit, --close-stage and stage_closed() refuse while the lock exists. The author "
                         "(or the main session on his word) follows the note's steps and deletes the lock only when "
                         "they say to.")
    assert "only then" not in choice.lower()                   # was "... and only then is the lock deleted."
    assert not re.search(r"only then (is the lock deleted|deletes)", doc, re.I)
    rest = doc
    for part in (hold, choice, s3_only):
        assert rest.count(part) == 1, part[:60]
        rest = rest.replace(part + " ", "")
    goes = (r"lock|delet|stay|remov|\bkeep|\bkept\b|\bclear|\bgoes\b|\bgone\b|releas|remain|\bheld\b"
            r"|\bdrop|unlink|\bgo\b|discard|eras|purg|\blift")
    said = [s for s in re.split(r"(?<=\.) ", rest) if re.search(goes, s, re.I)]
    assert said == [                         # every other sentence on the lock or a word for its going (LT7-2)
        "Runs go under s3://<FR-1's bucket>/e1/fr1b/<stage>/<run_id>/, still inside e1/, the instance role's prefix.",
        "Local state goes to runs/fr1b/, never runs/fr1/ or runs/e1b/.",
        "Supply and extension read \"runs_by_condition\" and keep only the rows of c*, the condition "
        "runs/fr1b/yield_verdict.json supplied.",
        "Each SHA-256 goes in the submits.json entry and in every launch record, and a later --submit of supply or "
        "extension refuses a file whose SHA-256 changed.",
        "* the submit rule and stage closure replace FR-1's stage-once rule (STAGE_ONCE is empty, and FR-1's "
        "stage_once_problem() is gone).",
        "It returns not closed while runs/fr1b/launch.lock exists.",
        "* before it calls RunInstances for a batch, a --submit writes into runs/fr1b/launch.lock what is about to "
        "be in flight (an IN FLIGHT note), and it puts the lock back to its pid line once that batch's launch "
        "records are on disk.",
        "A launcher that stops in between, by an exception or by a kill that runs no Python code, leaves the note, "
        "and an exception adds why (hold_lock()).",
        "main() deletes the lock only when it holds no more than its pid line (lock_is_bare()).",
        "Options: --spot (dry run only: every FR-1b --submit is on demand) --region=us-east-1|us-east-2 --max-runs=N "
        "--show-userdata --plan=<file> (dry run only) --allow-root (needs \"caller_root\" in approvals.json at HEAD) "
        "--commit=<sha> (with --close-stage: the commit its entry records, HEAD by default) DETECTOR VALUES STAY "
        "SEALED --status and --collect print run ids, rc and ok/missing only.",
        "The copy keeps S3's step and ts and says where the rc came from (LOST_RC, lost_status()).",
        "CHOICE (made after the data): stage_closed() returns not closed while runs/fr1b/launch.lock exists, checked "
        "before and after it reads the files.",
        "A --submit writes its entry before its first launch, so without the lock check a stage at its last allowed "
        "--submit read as closed while that --submit was still launching.",
        "So the guard across submits is the lock file's IN FLIGHT note and the live-instance check, in the CHOICEs "
        "below.",
        "Only then does the lock go back to its pid line, itself flushed.",
        "So a crash or power loss just after a batch can't leave a pid-only lock beside a launches.json without the "
        "batch's records, as far as the OS keeps its order.",
        "_write_json stays FR-1's.",
        "_write_json stays FR-1's.",
        "That time comes from this machine's clock, and RunInstances follows the note within seconds, so a clock a "
        "few seconds fast could leave the event out of a lookup that started at the note's time.",
        "CHOICE (made after the data): for a lock deleted before its note's steps were done, every --submit also "
        "lists the live instances tagged Project=flight-recorder-fr1 and any FR-1b stage (yield, supply or "
        "extension) in both regions (read-only) and refuses any with no launch record (live_instances(), "
        "unrecorded_problems()).",
        "FR-1's instance_info() reads that as \"gone\", and measure_hours() then makes final hours that are kept for "
        "good.",
        "Both stay FR-1's.",
        "record_hours() reads \"gone\" as \"unknown\" until GONE_GRACE_H (1 h) after the instance's submitted_utc "
        "(settle_info()), so no hours turn final then.",
        "A later --submit also reads every instance of its stage fresh from EC2 and refuses while any reads a state "
        "other than terminated, stopped or gone, or reads unknown (fresh_state_problems()), whatever "
        "instance_hours.json says.",
        "It then has no final rc, so its stage stays open, and --collect refuses and writes no manifest.",
        "A lost run whose hours aren't final gets none yet (FR-1 kept S3's copy, rc null), so every status copy can "
        "be listed in MANIFEST.sha256.",
        "CHOICE (made after the data): _utc() reads the clock through a new _now(), so the tests can set the "
        "window's clock."], said
    assert "main() deletes the lock only when it holds no more than its pid line (lock_is_bare())." in said   # WHAT
    assert "Only then does the lock go back to its pid line, itself flushed." in said   # _write_json_synced() CHOICE
    # the tenth review (LTR10-3): the same filter over every function docstring, pinned to the list here. Each
    # top-level one is read as loaded, so a change made in memory shows too. A name whose module attribute is no
    # longer its own function (the sandbox replaces four) is read from the file, and so is the one nested function.
    tree = ast.parse(LAUNCHER_FILE.read_text(encoding="utf-8"))
    docs, from_file = [], []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            continue
        obj = getattr(L, node.name)
        if getattr(obj, "__module__", None) == L.__name__ and getattr(obj, "__name__", None) == node.name:
            docs.append((node.name, obj.__doc__))
        else:
            from_file.append(node.name)
            docs.append((node.name, ast.get_docstring(node, clean=False)))
        docs += [(node.name + "." + sub.name, ast.get_docstring(sub, clean=False)) for sub in ast.walk(node)
                 if sub is not node and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    assert {"_now", "check_caller", "aws", "s3"} <= set(from_file), from_file
    assert "collect.clash" in dict(docs) and sum(1 for _, d in docs if d) > 90
    fsaid = [name + ": " + s for name, d in docs for s in re.split(r"(?<=\.) ", " ".join((d or "").split()))
             if re.search(goes, s, re.I)]
    assert fsaid == [                        # every function docstring sentence the filter finds (LTR10-3)
        "_fr1_literal: The bucket and its account stay written in that one file; a --submit checks the file against "
        "its blob at --commit.",
        "submit_limits: Why stage can take no more --submit under the rule's own terms, as a list (empty = it can): "
        "its --close-stage, its count at ceil(n/18) + 1, its 24 h window gone by, or (when recs is given) its "
        "budget guard failing for one more run at PLAN_H against the stage line its latest submit entry records.",
        "submit_limits: The wait for earlier instances to end isn't here: that one lifts by itself.",
        "next_wave: A run skipped for capacity has none, so it stays here; a launched run never comes back, "
        "whatever became of its instance.",
        "stage_closed: Not closed while runs/fr1b/launch.lock (LOCK) exists, checked before and after the files are "
        "read: a --submit writes its entry before its first launch, so a stage at its last allowed --submit would "
        "otherwise read as closed while that --submit is still launching.",
        "_stage_closed: stage_closed() without the lock check.",
        "close_stage: main() holds runs/fr1b/launch.lock around it.",
        "e1b_identity_problems: Refusals unless the job at sha is E1b's job plus the FR1 blocks: strip_fr1 of the "
        "committed template gives E1b's template at E1B_COMMIT, the header is E1b's, and the import closure, the "
        "lock and the gate are byte-identical.",
        "gate_rows_of: It splits lines as yield_gate.deviation_lines() does: at LF only, CRLF read as LF, so a form "
        "feed, NEL, U+2028 or a lone CR stays inside its line (the main session's decision (a) of 2026-12-18).",
        "gate_row_at: (line, problem) for yield_gate.py at commit sha: yield_gate.self_bound() on the blobs there, "
        "with today the launcher's clock (UTC).",
        "live_instances: RuntimeError from aws() goes to the caller.",
        "unrecorded_problems: Refusals for live FR-1b instances that no launch record of any stage names: an "
        "earlier --submit stopped between RunInstances and its launch record, and its lock was deleted before the "
        "record was added.",
        "settle_info: info (instance_info()) with a \"gone\" read turned to \"unknown\" for an instance whose "
        "launch record's submitted_utc is under GONE_GRACE_H old.",
        "settle_info: EC2 can answer InvalidInstanceID.NotFound for a short time after RunInstances, and FR-1's "
        "measure_hours() makes final hours from a \"gone\" read.",
        "fresh_state_problems: instance_hours.json can hold final hours for an instance that a NotFound read once "
        "made \"gone\", so this checks the state, not the file.",
        "token_seed: With n, a later --submit retries a capacity-skipped id with fresh tokens; within one --submit "
        "each region and subnet keeps one token.",
        "submit: The submit rule is checked again first, on the latest files (main() holds runs/fr1b/launch.lock), "
        "and the entry is written before the first launch, so a --submit that launches nothing is recorded too.",
        "submit: Before each batch, runs/fr1b/launches.json is read again: a run some other process launched "
        "meanwhile is dropped, and the ceiling is checked again.",
        "submit: A batch that finds no capacity in any region or subnet is left unlaunched and the next batch is "
        "still tried; its run ids keep no launch record, so a later --submit of the stage can launch them, with "
        "fresh ClientTokens (the seed carries the submit's n).",
        "submit: Before RunInstances is called for a batch, runs/fr1b/launch.lock gets the batch's IN FLIGHT note "
        "(write_lock()), and once the batch's launch records are on disk (_write_json_synced), or nothing started, "
        "it goes back to its pid line, so a kill in between leaves the note.",
        "submit: Any exception or Ctrl+C in between keeps the lock and appends why (hold_lock()), or, when the "
        "batch's records were already written, puts the lock back to its pid line, and goes on up.",
        "submit: submit() runs only while the lock exists (main() holds it).",
        "_write_json_synced: submit() writes runs/fr1b/launches.json with it before the lock goes back to its pid "
        "line, and submit() and close_stage() write runs/fr1b/submits.json with it.",
        "_write_json_synced: _write_json stays FR-1's.",
        "_reset_lock: Put runs/fr1b/launch.lock back to its pid line head after a stop that came once the batch's "
        "records were on disk.",
        "_reset_lock: A failed write leaves the note, whose first step finds the records and clears it.",
        "inflight_note: The IN FLIGHT note: what a --submit has in flight between RunInstances and the batch's "
        "launch record, and the steps that clear the lock.",
        "inflight_note: err None: the note submit() writes into the lock before it calls RunInstances, with the "
        "instance unknown.",
        "hold_inflight: submit()'s handler for an exception or Ctrl+C between RunInstances and the launch record: "
        "keep the lock first, then append the IN FLIGHT note with why and the instance when RunInstances answered "
        "(a short one if inflight_note() itself fails, which points to the note above).",
        "hold_inflight: The note written ahead stays above it, since RunInstances runs only after it is written.",
        "hold_lock: Keep runs/fr1b/launch.lock after a --submit stopped mid-launch: tell main() not to delete it, "
        "append note to it (flushed to disk), and print note.",
        "hold_lock: Appending never touches the note written ahead, and a failed append still keeps the lock.",
        "lock_head: The first line of runs/fr1b/launch.lock, the pid line acquire_lock() wrote, with its LF; None "
        "when there's no lock or it's empty.",
        "lock_head: While no batch is in flight the lock holds this line only.",
        "lock_is_bare: True when runs/fr1b/launch.lock says nothing is in flight: it's empty, or its one line is "
        "acquire_lock()'s pid line.",
        "lock_is_bare: A note written ahead of RunInstances, or appended by hold_lock(), makes it not bare, and so "
        "does a lock that can't be read.",
        "lock_is_bare: main() deletes the lock only when this is True.",
        "write_lock: Set runs/fr1b/launch.lock's content to text, in place, and flush it to disk (os.fsync), so the "
        "file says the same after a kill, a crash or a lost machine.",
        "write_lock: A stop between the truncation and the write leaves the file empty, which means nothing was in "
        "flight, since the note goes in before RunInstances and the reset comes after the records.",
        "acquire_lock: runs/fr1b/launch.lock, created exclusively: one --submit or --close-stage at a time.",
        "acquire_lock: The refusal shows what the lock holds, an IN FLIGHT note included.",
        "record_hours: Measure the instances of recs and merge them into runs/fr1b/instance_hours.json with "
        "e1b_registry.update_instance_hours (one writer: lock file, read-merge-write, atomic replace), then record "
        "in runs/fr1b/instance_hours_source.json where each newly final value came from (hours_sources).",
        "record_hours: A \"gone\" read under GONE_GRACE_H after an instance's launch counts as \"unknown\" "
        "(settle_info), so it makes no final hours.",
        "hours_sources: old with an entry added for each instance of recs whose hours are final in merged and that "
        "has no entry yet (the first entry is never changed): {\"source\": \"end\", \"hours\"} when measure_hours "
        "took the hours from a parsed end time; {\"source\": \"bound\", \"hours\", \"lower_hours\"} when the "
        "instance was ended with no end time (E1b's bound, an upper bound), lower_hours being the last running "
        "measurement (a lower bound; 0 if none); {\"source\": \"unknown\", \"hours\"} when the hours were already "
        "final before this measurement but no entry was kept.",
        "lost_status: The status copy --collect writes for a run --status marks lost (its instance went down with "
        "no rc) once its instance has final hours: S3's step and ts when S3 held a status.json of the run, rc "
        "LOST_RC, and a note saying where the rc came from.",
        "collect: A lost run whose hours aren't final yet gets no status copy, so its stage stays open.",
        "collect: A run with a file that is listed there but failed to download, or whose status.json isn't a "
        "status of that run, gets nothing copied, so it keeps no final rc and its stage stays open; --collect then "
        "refuses and writes no manifest.",
        "launch: The dry run (no AWS call), or with --submit the launch (main() holds runs/fr1b/launch.lock around "
        "it)."], fsaid
    assert "lock_is_bare: main() deletes the lock only when this is True." in fsaid
    assert "an instance they list gets the note's records" in choice
    assert "A RunInstances event there with no errorCode gets the note's records" in choice
    note = " ".join(REAL_INFLIGHT_NOTE("yield", 1, list(L.REGION_ORDER), {
        "k": 0, "rids": ["r"], "seed": "s", "records": [], "instance": None}).split())
    step1 = note[note.index("1. Look in runs/fr1b/launches.json first."):note.index("2. Otherwise look")]
    assert "If it already holds a launch record for every run id above" in step1
    assert "delete runs/fr1b/launch.lock" in step1
    assert ("6. Only then delete runs/fr1b/launch.lock: once step 3 added the record(s), or every lookup found "
            "nothing.") in note


# ------------------------------------------------------------------------------------------
# R4-L1: the lock file is the record of what's in flight, so main() keeps one that holds a note
def test_r4_l1_a_second_ctrl_c_in_the_handler_still_leaves_the_note_and_the_lock(rig, clock, monkeypatch, capsys):
    """Ctrl+C while the aws CLI runs, after RunInstances started i-1, and a second Ctrl+C inside the handler, before
    hold_lock() set _LOCK_HOLD. main() reads the file, finds the note written before RunInstances, and keeps it."""
    fake = L.aws

    def interrupted(region, *args):
        fake(region, *args)
        raise KeyboardInterrupt

    def second(rids):
        raise KeyboardInterrupt
    monkeypatch.setattr(L, "aws", interrupted)
    monkeypatch.setattr(L, "_all_recorded", second)
    with pytest.raises(KeyboardInterrupt):
        submit()
    monkeypatch.setattr(L, "aws", fake)
    monkeypatch.setattr(L, "_all_recorded", REAL_ALL_RECORDED)
    assert rig.n == 1 and L.load_launches() == [] and L._LOCK_HOLD["note"] is None
    held = L.LOCK.read_text(encoding="ascii")
    assert held.startswith(_pid_line()) and "wrote this before it called RunInstances for batch 0." in held
    assert "stopped after RunInstances" not in held and _note_records(held)[0]["run_id"] == YIELD_RIDS[0]
    assert "launch.lock kept: it holds an IN FLIGHT note" in capsys.readouterr().out
    assert L.stage_closed("yield") == (False, L.LOCK_HELD)
    later(clock, 0.05)
    with pytest.raises(SystemExit, match="(?s)launch.lock exists.*IN FLIGHT"):
        submit()
    assert rig.n == 1 and L.LOCK.exists()


def test_r4_l1_a_stop_after_the_batchs_records_are_written_puts_the_lock_back_and_main_deletes_it(rig, monkeypatch):
    """Ctrl+C lands in the write of the pid line, after the batch's records are on disk. The handler puts the lock
    back to its pid line, so main() deletes it, and nothing is held for a batch that is fully recorded."""
    real, hit = L.write_lock, []

    def ctrl_c_once(text):
        if text == lock_now_head() and L.load_launches() and not hit:
            hit.append(text)
            raise KeyboardInterrupt
        return real(text)

    def lock_now_head():
        return L.lock_head()
    monkeypatch.setattr(L, "write_lock", ctrl_c_once)
    with pytest.raises(KeyboardInterrupt):
        submit()
    assert hit and rig.n == 1 and [r["run_id"] for r in L.load_launches()] == [YIELD_RIDS[0]]
    assert not L.LOCK.exists() and L._LOCK_HOLD["note"] is None


def test_r4_l1_when_the_pid_line_cant_be_written_back_the_note_stays_and_its_first_step_clears_it(
        rig, clock, monkeypatch):
    """Both writes of the pid line fail after the records are on disk. The lock keeps the note. Its first step finds
    a record for every run id it names, so the author adds nothing and deletes the lock."""
    real = L.write_lock

    def denied(text):
        if "IN FLIGHT" not in text and L.load_launches():
            raise PermissionError(13, "Access is denied")
        return real(text)
    monkeypatch.setattr(L, "write_lock", denied)
    with pytest.raises(PermissionError):
        submit()
    monkeypatch.setattr(L, "write_lock", real)
    held = L.LOCK.read_text(encoding="ascii")
    assert rig.n == 1 and not L.lock_is_bare() and "IN FLIGHT" in held
    named = {r["run_id"] for r in _note_records(held)}
    assert named == {YIELD_RIDS[0]} and named <= {r["run_id"] for r in L.load_launches()}     # step 1 holds
    assert "1. Look in runs/fr1b/launches.json first" in held
    L.LOCK.unlink()
    finish()
    later(clock, 2)
    assert submit() == 0 and rig.n == 18


def test_r4_l1_lock_is_bare_reads_the_file():
    L.LOCK.parent.mkdir(parents=True, exist_ok=True)
    assert L.lock_is_bare() is False                                   # no file: nothing to delete
    for text, bare in (("", True), ("pid 7, since 2026-12-20T00:00:00Z\n", True),
                       ("pid 7, since 2026-12-20T00:00:00Z\nIN FLIGHT: ...\n", False), ("IN FLIGHT\n", False),
                       ("\n\n", True)):
        L.LOCK.write_text(text, encoding="ascii")
        assert L.lock_is_bare() is bare, text


# ------------------------------------------------------------------------------------------
# R4-L2: launches.json is on disk before the lock goes back to its pid line
def test_r4_l2_each_batchs_records_are_fsynced_and_renamed_before_the_pid_line_is_written(rig, monkeypatch):
    """The order on disk, per batch: the note (fsync of the lock), RunInstances, launches.json's tmp file fsynced,
    its rename into place, then the pid line (fsync of the lock). A capacity miss writes the pid line with no
    records. A crash at any point leaves the note or the records. First of all, submits.json's tmp file is fsynced
    and renamed into place (LS-5), so the submit entry is on disk before the first note and RunInstances."""
    import os
    rig.miss = {YIELD_RIDS[1]}
    events, fake = [], L.aws
    real_fsync, real_replace = os.fsync, os.replace

    def same(fd, path):
        try:
            return os.path.samestat(os.fstat(fd), os.stat(str(path)))
        except OSError:
            return False

    def fsync(fd):
        real_fsync(fd)
        if same(fd, L.LOCK):
            events.append("N" if "IN FLIGHT" in L.LOCK.read_text(encoding="ascii") else "P")
        elif same(fd, L.LAUNCHES.with_name(L.LAUNCHES.name + ".tmp")):
            events.append("T")
        elif same(fd, L.SUBMITS.with_name(L.SUBMITS.name + ".tmp")):
            events.append("F")

    def replace(src, dst):
        real_replace(src, dst)
        events.append({L.LAUNCHES: "R", L.SUBMITS: "S"}.get(Path(dst), ""))

    def ec2(region, *args):
        events.append("A")
        return fake(region, *args)
    monkeypatch.setattr(L.os, "fsync", fsync)
    monkeypatch.setattr(L.os, "replace", replace)
    monkeypatch.setattr(L, "aws", ec2)
    assert submit() == 0
    got = "".join(events)
    assert got == "FS" + "NATRP" + "N" + "A" * N_SUBNETS + "P" + "NATRP" * 16, got
    assert len(L.load_launches()) == 17


# ------------------------------------------------------------------------------------------
# R4-L3: the note's steps read launches.json first and wait before calling an instance not started
def test_r4_l3_the_note_says_to_read_launches_json_first_and_to_look_again_after_the_grace(rig, clock, monkeypatch):
    fake = L.aws

    def interrupted(region, *args):
        fake(region, *args)
        raise KeyboardInterrupt
    monkeypatch.setattr(L, "aws", interrupted)
    with pytest.raises(KeyboardInterrupt):
        submit()
    held = L.LOCK.read_text(encoding="ascii")
    steps = ["1. Look in runs/fr1b/launches.json first", "2. Otherwise look the instance up (read-only)",
             "3. If an instance is listed, add the launch record(s) below",
             "4. If none is listed, run the commands again no sooner than 2026-12-20T01:00:00Z (GONE_GRACE_H, 1 h,",
             "5. If they still list none, look in S3 and CloudTrail too (read-only)",
             "6. Only then delete runs/fr1b/launch.lock"]
    at = [held.index(s) for s in steps]
    assert at == sorted(at)
    assert held.index("1. Look in") < held.index("aws ec2 describe-instances") < held.index("3. If an instance")
    assert L.GONE_GRACE_H == 1.0


def test_r4_l3_an_empty_lock_means_nothing_was_in_flight_and_the_refusal_says_so(rig):
    L.LOCK.parent.mkdir(parents=True, exist_ok=True)
    L.LOCK.write_text("", encoding="ascii")                  # a stop between write_lock's truncation and its write
    with pytest.raises(SystemExit, match=r"(?s)\(nothing: the file is empty\).*If the file is empty or holds only its "
                                         r"pid line, nothing was in flight"):
        submit()
    assert rig.attempts == [] and L.LOCK.exists() and L.load_submits() == []


# ------------------------------------------------------------------------------------------
# R4-L4: submit() checks the submit rule again on the latest clock
def test_r4_l4_a_window_that_ends_between_launches_checks_and_submit_refuses_in_submit(rig, clock, monkeypatch):
    """The 2nd yield --submit starts at T0+23.9 h, inside the window. launch()'s last check before submit() passes;
    then the clock passes T0+24 h. submit()'s own check of the rule refuses: no entry, no RunInstances."""
    rig.miss = {YIELD_RIDS[0]}
    assert submit() == 0
    finish()
    rig.miss, rig.attempts[:] = set(), []
    later(clock, 23.9)
    real, calls = L.fresh_state_problems, []

    def then_the_clock_moves(stage, srecs, info):
        out = real(stage, srecs, info)
        calls.append(out)
        later(clock, 24.1)
        return out
    monkeypatch.setattr(L, "fresh_state_problems", then_the_clock_moves)
    with pytest.raises(SystemExit, match="24 h window opened at 2026-12-20T00:00:00Z and has ended"):
        submit()
    assert calls == [[]]                                     # launch()'s checks passed at T0+23.9 h
    assert len(L.load_submits()) == 1 and rig.attempts == [] and not L.LOCK.exists()


# ------------------------------------------------------------------------------------------
# R4-L5, GR4-2, X1: a --submit refuses a commit whose frozen files the gate would refuse
FREEZE_UTC = "2026-12-14T00:00:00Z"


def frozen_store(rows=None, edit=None, bind=None, dev=""):
    """{path: committed bytes} of a frozen pre-spec at one commit: section 9 of PRESPEC.md binds each of
    L.BOUND_FILES (rows overrides a row's value), PRESPEC.sha256 binds PRESPEC.md (bind overrides its line), and
    DEVIATIONS.md holds dev. edit replaces a bound file's bytes after its row was taken. GATES.md is the rig's."""
    files = {rel: ("committed bytes of %s\n" % rel).encode("ascii") for rel in L.BOUND_FILES}
    files[L.GATES_PATH] = GATES_BYTES
    vals = {rel: hashlib.sha256(b).hexdigest() for rel, b in files.items()}
    vals.update(rows or {})
    files.update(edit or {})
    table = "".join("| %s%s | %s |\n" % (rel, " (verdict and --census)" if rel == L.GATE_CODE else "", vals[rel])
                    for rel in L.BOUND_FILES)
    text = ("# FR-1b pre-spec (test bytes)\n\n## 8. Stages\n\n| a | " + "0" * 64 + " |\n\n## 9. Bound files\n\n"
            "| File | SHA-256 (LF) |\n|---|---|\n" + table + "\n## 10. After\n\nno table\n").encode("ascii")
    files[L.PRESPEC_PATH] = text
    files[L.PRESPEC_SHA_PATH] = (bind if bind is not None else "# FR-1b PRESPEC.md, LF\n%s  PRESPEC.md  %s\n"
                                 % (hashlib.sha256(text).hexdigest(), FREEZE_UTC)).encode("ascii")
    files[L.DEVIATIONS_PATH] = ("# FR-1b deviations (test bytes)\n" + dev).encode("ascii")
    return files


def _serve(monkeypatch, store, by_rev=None):
    """L.blob answers from store (or by_rev[rev]) for the files it holds, else as before."""
    before = L.blob

    def blob(rev, path):
        s = (by_rev or {}).get(rev, store)
        return s[path] if path in s else before(rev, path)
    monkeypatch.setattr(L, "blob", blob)


def _gate_line(data, day, why="fixed a typo; no FR-1b data read"):
    return "GATE_SHA256 %s %s %s\n" % (hashlib.sha256(data).hexdigest(), day, why)


def test_r4_l5_a_frozen_commit_passes(rig, monkeypatch):
    _serve(monkeypatch, frozen_store())
    assert REAL_FROZEN_PROBLEMS(COMMIT) == []
    crlf = frozen_store(edit={L.JOB_MODULE: b"committed bytes of %s\r\n" % L.JOB_MODULE.encode("ascii")})
    _serve(monkeypatch, crlf)
    assert REAL_FROZEN_PROBLEMS(COMMIT) == []                # LF SHA-256, as the gate reads it


NEW_GATE = b"the changed gate\n"


@pytest.mark.parametrize("case,store,why", [
    ("unfilled", lambda: frozen_store(rows={L.LAUNCHER: "fill at freeze"}),
     r"section 9 at c{12} gives no SHA-256 for experiments/fr1b_benign_degrade/launch_fr1b_aws\.py: the freeze fills"),
    ("wrong row", lambda: frozen_store(rows={L.JOB_MODULE: "0" * 64}),
     r"fr1b_job\.py at c{12} has LF SHA-256 [0-9a-f]{12}\.\.\., not the 0{12}\.\.\. PRESPEC\.md section 9 binds"),
    ("stale bind", lambda: frozen_store(bind="%s  PRESPEC.md  %s\n" % ("1" * 64, FREEZE_UTC)),
     r"PRESPEC\.md's LF SHA-256 at c{12} \([0-9a-f]{12}\.\.\.\) is not the one PRESPEC\.sha256 there binds "
     r"\(1{12}\.\.\.\)"),
    ("no bind", lambda: dict(frozen_store(), **{L.PRESPEC_SHA_PATH: None}),
     r"PRESPEC\.sha256 is not committed at c{12}"),
    ("two bind lines", lambda: frozen_store(bind="%s  PRESPEC.md  %s\n%s  PRESPEC.md  %s\n"
                                            % ("1" * 64, FREEZE_UTC, "2" * 64, FREEZE_UTC)),
     r"holds no single '<sha256>  PRESPEC\.md' line"),
    ("fr1 file off", lambda: frozen_store(edit={L.SCREEN_READ: b"changed\n"}),
     r"screen_read\.py at c{12} has LF SHA-256 .* Only yield_gate\.py has a deviation route"),
    ("launcher off, dated line", lambda: frozen_store(
        edit={L.LAUNCHER: b"changed launcher\n"},
        dev="| 1 | 2026-12-19 | launcher %s | no |\n" % hashlib.sha256(b"changed launcher\n").hexdigest()),
     r"launch_fr1b_aws\.py at c{12} has LF SHA-256 .* Only yield_gate\.py has a deviation route"),
    ("gate off, no line", lambda: frozen_store(edit={L.GATE_CODE: NEW_GATE}),
     r"yield_gate\.py at c{12} has LF SHA-256 [0-9a-f]{12}\.\.\., not the .* and no GATE_SHA256 line"),
    ("gate, two lines", lambda: frozen_store(
        edit={L.GATE_CODE: NEW_GATE}, dev=_gate_line(NEW_GATE, "2026-12-18") + _gate_line(NEW_GATE, "2026-12-19")),
     r"names the gate's LF SHA-256 \([0-9a-f]{12}\.\.\.\) in 2 GATE_SHA256 lines"),
    ("gate, line before the freeze", lambda: frozen_store(edit={L.GATE_CODE: NEW_GATE},
                                                          dev=_gate_line(NEW_GATE, "2026-12-13")),
     r"is dated 2026-12-13, before the freeze \(2026-12-14 UTC\)"),
    ("gate, line after today", lambda: frozen_store(edit={L.GATE_CODE: NEW_GATE},
                                                    dev=_gate_line(NEW_GATE, "2026-12-21")),
     r"is dated 2026-12-21, after today \(2026-12-20 UTC\)"),
])
def test_r4_l5_a_commit_the_gate_would_refuse_is_refused_before_any_aws_call(rig, monkeypatch, case, store, why):
    files = store()
    _serve(monkeypatch, {k: v for k, v in files.items() if v is not None})
    if files.get(L.PRESPEC_SHA_PATH, b"") is None:
        before = L.blob
        monkeypatch.setattr(L, "blob", lambda rev, p: None if p == L.PRESPEC_SHA_PATH else before(rev, p))
    fail = REAL_FROZEN_PROBLEMS(COMMIT)
    assert len(fail) == 1 and re.search(why, fail[0]), fail
    monkeypatch.setattr(L, "frozen_problems", REAL_FROZEN_PROBLEMS)

    def no_aws(*a, **k):
        raise AssertionError("an AWS call was made before the frozen check refused")
    monkeypatch.setattr(L, "check_caller", no_aws)
    with pytest.raises(SystemExit, match=why):
        submit()
    assert rig.attempts == [] and L.load_submits() == [] and not L.LOCK.exists()


def test_r4_l5_a_changed_gate_named_by_one_dated_line_passes(rig, monkeypatch):
    """A changed yield_gate.py named by one GATE_SHA256 line passes the frozen check when the line is dated from the
    freeze day to today, both days included, as the gate's self_bound() allows. The tenth review (LTR10-1): the line
    is dated on FREEZE_UTC's day, on a day between and on T0's day, the rig's today. The cases above refuse the day
    before the freeze and the day after today. A launcher that also refused either end would refuse a commit the gate
    accepts, and this test fails then. The --submit runs with the line dated today, as when the main session changes
    the gate and submits on the same day."""
    days = (FREEZE_UTC[:10], "2026-12-19", T0.date().isoformat())
    assert days == ("2026-12-14", "2026-12-19", "2026-12-20") and L._now().date() == T0.date()
    for day in days:
        _serve(monkeypatch, frozen_store(edit={L.GATE_CODE: NEW_GATE}, dev="text\n" + _gate_line(NEW_GATE, day)))
        assert REAL_FROZEN_PROBLEMS(COMMIT) == [], day
        assert L.gate_row_at(COMMIT) == (_gate_line(NEW_GATE, day).rstrip(), None), day
    monkeypatch.setattr(L, "frozen_problems", REAL_FROZEN_PROBLEMS)
    assert submit() == 0 and rig.n == 18


def _gate():
    import yield_gate as G
    return G


def test_r4_l5_the_launchers_parsers_and_paths_are_the_gates(tmp_path):
    """The launcher reads the frozen files as yield_gate.py does without importing it, so the two must agree. Both
    split DEVIATIONS.md at LF only (the main session's decision (a) of 2026-12-18): a form feed, U+2028, NEL, a lone
    CR or another break str.splitlines() knows stays inside its line, so a GATE_SHA256 line after one isn't a row.
    Such a break as a row's last character goes with its trailing blanks, as the gate drops it. Both decode UTF-8
    with U+FFFD for bad bytes and keep a BOM, so a bad byte or a BOM before a row on its line leaves no row. The
    eighth review (LS8-1): neither drops a NUL, so one before a row leaves no row either; a row at the end of the
    file with no LF still counts; and a bad byte inside a row's reason stays in the row as U+FFFD. The ninth review
    (LT7-1): both compile the pattern with the same flags, so a reason's first character must be a non-blank one by
    Unicode's reckoning in both. A reason that starts with NBSP, NEL, U+2028, U+2029 or one of the separators 0x1C to
    0x1E, which Unicode counts as blanks and ASCII doesn't, gives no row."""
    G = _gate()
    assert L.GATE_ROW.pattern == G.DEVIATION_ROW.pattern
    assert L.GATE_ROW.flags == G.DEVIATION_ROW.flags == re.UNICODE      # the ninth review (LT7-1): not re.ASCII
    assert (L.PRESPEC_PATH, L.PRESPEC_SHA_PATH, L.DEVIATIONS_PATH, L.GATES_PATH, L.GATE_CODE, L.JOB_MODULE,
            L.LAUNCHER, L.PLAN_PATH) == (G.PRESPEC_PATH, G.PRESPEC_SHA_PATH, G.DEVIATIONS_PATH, G.GATES_PATH,
                                          G.SELF_PATH, G.JOB_PATH, G.LAUNCHER_PATH, G.PLAN_PATH)
    p = tmp_path / "f"
    binds = ["%s  PRESPEC.md  %s\n" % ("a" * 64, FREEZE_UTC), "# c\n%s  PRESPEC.md  %s\r\n" % ("a" * 64, FREEZE_UTC),
             "%s  PRESPEC.md\n" % ("a" * 64), "%s  OTHER.md  %s\n" % ("a" * 64, FREEZE_UTC),
             "%s  PRESPEC.md  %s\n" % ("A" * 64, FREEZE_UTC), "%s  PRESPEC.md  2026-12-14\n" % ("a" * 64),
             "x\ny\n", "# only\n", "", "%s  PRESPEC.md  2026-02-30T00:00:00Z\n" % ("a" * 64)]
    for b in binds:
        p.write_bytes(b.encode("ascii"))
        assert L.prespec_bound_of(b.encode("ascii")) == G.prespec_bound_sha(p), b
        assert L.freeze_day_of(b.encode("ascii")) == G.freeze_day(p), b
    devs = [_gate_line(b"x", "2026-12-19"), _gate_line(b"x", "2026-02-30"), " " + _gate_line(b"x", "2026-12-19"),
            _gate_line(b"x", "2026-12-19").rstrip() + "   \r\n", "GATE_SHA256 %s 2026-12-19\n" % ("b" * 64),
            "GATE_SHA256 %s 2026-12-19 why\n" % ("B" * 64), "text " + _gate_line(b"x", "2026-12-19"),
            _gate_line(b"x", "2026-12-19") + _gate_line(b"y", "2026-12-20")]
    row = _gate_line(b"x", "2026-12-19")
    seps = ["\x0c", "\u2028", "\x85", "\r", "\x0b", "\x1c", "\x1d", "\x1e", "\u2029"]   # str.splitlines() breaks here
    before = ["text" + s + row for s in seps]                    # the row isn't a whole line, so it isn't a row
    inside = [row.rstrip("\n") + s + "more\n" for s in seps]     # the break stays inside the row's reason
    last = [row.rstrip("\n") + s + "\n" for s in seps]           # the break ends the row, and rstrip() drops it
    for d in before:
        assert L.gate_rows_of(d.encode("utf-8")) == [], repr(d[:6])
    for d in inside:
        assert L.gate_rows_of(d.encode("utf-8")) == [(hashlib.sha256(b"x").hexdigest(), d.rstrip("\n"))], repr(d[-6:])
    for d in last:
        assert L.gate_rows_of(d.encode("utf-8")) == [(hashlib.sha256(b"x").hexdigest(), row.rstrip("\n"))], \
            repr(d[-6:])
    lead = [b"\xff" + row.encode("ascii"), b"\xef\xbb\xbf" + row.encode("ascii"),   # a bad byte, a BOM, a cut
            b"# h\n\xe2\x80" + row.encode("ascii"),                                 # sequence, each before the row,
            b"\x00" + row.encode("ascii")]                       # and a NUL, which isn't dropped before decoding
    for b in lead:
        assert L.gate_rows_of(b) == [], b[:8]
    sha_x = hashlib.sha256(b"x").hexdigest()
    blank_first = [("GATE_SHA256 %s 2026-12-19 %sfixed a typo\n" % (sha_x, s)).encode("utf-8")
                   for s in seps + ["\xa0"]]           # the ninth review (LT7-1): a reason that starts with a blank
    for b in blank_first:
        assert L.gate_rows_of(b) == [], b[-16:]
    at_eof = ("# h\n" + row.rstrip("\n")).encode("ascii")         # the eighth review (LS8-1): a row at EOF, no LF
    assert L.gate_rows_of(at_eof) == [(sha_x, row.rstrip("\n"))]
    bad_in = row.encode("ascii").replace(b"typo", b"ty\xffpo")    # a bad byte inside the reason reads as U+FFFD
    assert b"ty\xffpo" in bad_in
    assert L.gate_rows_of(bad_in) == [(sha_x, row.rstrip("\n").replace("typo", "ty\ufffdpo"))]
    raw = [d.encode("utf-8") for d in devs + before + inside + last] + lead + [at_eof, bad_in] + blank_first
    raw += [b"\xff\r\n" + row.encode("ascii"), b"text\xe2\x80" + row.encode("ascii"),
            b"\xe2\x80\r\n" + row.encode("ascii"), (FR1B / "DEVIATIONS.md").read_bytes()]
    for b in raw:
        p.write_bytes(b)
        assert L.gate_rows_of(b) == G.gate_deviation_rows(p), b[:40]
    texts = [frozen_store()[L.PRESPEC_PATH].decode("ascii"), (FR1B / "PRESPEC.md").read_text(encoding="utf-8"),
             "## 9. x\n| %s | %s |\n" % (L.JOB_MODULE, "f" * 64),
             "## 9. x\n| %s/extra | %s |\n" % (L.JOB_MODULE, "f" * 64)]
    for text in texts:
        for rel in L.BOUND_FILES + ("experiments/none.py",):
            assert L.section9_of(text, rel) == G.section9_sha(text, rel), rel


def test_r4_l5_bound_files_are_prespec_section_9s_rows_and_its_filled_values_are_the_gates():
    G = _gate()
    text = (FR1B / "PRESPEC.md").read_text(encoding="utf-8")
    sec9 = re.search(r"(?ms)^## 9\. .*?(?=^## |\Z)", text).group(0)
    assert re.findall(r"(?m)^\|\s*((?:experiments|flightrecorder)/\S+)", sec9) == list(L.BOUND_FILES)
    want = dict({"experiments/fr1_lrspike/" + k: v for k, v in G.FR1_BOUND_SHA256.items()},
                **{"experiments/" + k: v for k, v in G.EXP_BOUND_SHA256.items()}, **G.ROOT_BOUND_SHA256)
    assert set(want) == set(L.BOUND_FILES[5:])
    assert {rel: L.section9_of(text, rel) for rel in want} == want


# ------------------------------------------------------------------------------------------
# GR4-3, X2: once a run has launched, the files the gate compares can't change
EARLIER = "a" * 40


def _launch_at_earlier(rig, clock, monkeypatch, launched=1):
    """The first yield --submit, from commit EARLIER, launches the first `launched` run ids; the rest miss capacity.
    Every instance then ends."""
    monkeypatch.setattr(L, "resolve", lambda c: {"HEAD": COMMIT, COMMIT: COMMIT, EARLIER: EARLIER}.get(c))
    rig.miss = set(YIELD_RIDS[launched:])
    assert L.main(["yield", "--commit=" + EARLIER, "--submit"]) == 0
    assert {r["git_commit"] for r in L.load_launches()} == {EARLIER}
    finish()
    later(clock, 2)
    rig.miss, rig.attempts[:] = set(), []


def test_gr4_3_a_submit_from_a_commit_whose_compared_file_changed_since_a_launch_is_refused(rig, clock, monkeypatch):
    _launch_at_earlier(rig, clock, monkeypatch)
    before = L.blob
    monkeypatch.setattr(L, "blob", lambda rev, p: b"changed launcher\n" if (rev, p) == (COMMIT, L.LAUNCHER)
                        else before(rev, p))

    def no_aws(*a, **k):
        raise AssertionError("an AWS call was made before the commit check refused")
    monkeypatch.setattr(L, "check_caller", no_aws)
    with pytest.raises(SystemExit, match=r"launch_fr1b_aws\.py has other bytes at c{12} than at a{12}, the "
                                         r"git_commit of launch record %s \(stage yield\)" % YIELD_RIDS[0]):
        submit()
    assert rig.attempts == [] and len(L.load_submits()) == 1 and not L.LOCK.exists()
    monkeypatch.setattr(L, "blob", before)                  # the same bytes at both commits: it goes
    monkeypatch.setattr(L, "check_caller", lambda run=None: USER_ARN)
    assert submit() == 0 and rig.n == 18
    assert {r["git_commit"] for r in L.load_launches()} == {EARLIER, COMMIT}


def test_gr4_3_the_earlier_commits_import_closure_is_compared_too(rig, clock, monkeypatch):
    _launch_at_earlier(rig, clock, monkeypatch)
    old = "flightrecorder/repro/old_helper.py"
    monkeypatch.setattr(L, "import_closure", lambda rev, template=None: ["flightrecorder/repro/twin_gate.py"] + (
        [old] if rev == EARLIER else []))
    before = L.blob
    monkeypatch.setattr(L, "blob", lambda rev, p: None if (rev, p) == (COMMIT, old) else before(rev, p))
    with pytest.raises(SystemExit, match=r"old_helper\.py is not committed at c{12}, but is at a{12}"):
        submit()
    assert rig.attempts == []


def test_gr4_3_yield_gate_is_exempt_only_under_a_gate_line_at_commit(monkeypatch):
    rec = {"run_id": "r0", "stage": "yield", "git_commit": EARLIER, "instance_id": "i-1"}
    earlier, bad = L.earlier_commits([rec, dict(rec, run_id="r1"), dict(rec, git_commit=COMMIT)], COMMIT)
    assert earlier == {EARLIER: rec} and bad == []
    monkeypatch.setattr(L, "blob", lambda rev, p: b"new gate\n" if (rev, p) == (COMMIT, L.GATE_CODE) else b"same\n")
    files = {L.GATE_CODE, L.LAUNCHER}
    monkeypatch.setattr(L, "gate_row_at", lambda sha: (None, None))
    fail = L.launch_commit_problems(COMMIT, files, earlier)
    assert len(fail) == 1 and fail[0].startswith(L.GATE_CODE + " has other bytes at c")
    monkeypatch.setattr(L, "gate_row_at", lambda sha: ("GATE_SHA256 %s 2026-12-19 why" % ("e" * 64), None))
    assert L.launch_commit_problems(COMMIT, files, earlier) == []
    assert L.launch_commit_problems(COMMIT, files, {}) == []
    _, bad = L.earlier_commits([dict(rec, git_commit="HEAD")], COMMIT)
    assert len(bad) == 1 and "no 40-hex git_commit" in bad[0]


# ------------------------------------------------------------------------------------------
# Fix round 5: the note's S3 and CloudTrail lookups (LS-1), the lock check after the files are read (LS-2), a supply
# launch's commit (LS-3), the per-batch ceiling stop (LS-4) and a synced submits.json (LS-5)
def _notes(held):
    """The IN FLIGHT notes in a lock's text, each from its "IN FLIGHT " line to the next one."""
    return re.split(r"(?m)^(?=IN FLIGHT )", held)[1:]


def test_ls1_the_note_looks_in_s3_and_cloudtrail_and_says_none_started_only_after_all_three(rig, clock, monkeypatch):
    """GATES.md section 4.7 and the main session's decision (4) of 2026-12-13. When EC2 still lists none, the note
    prints one `aws s3 ls` per run id and one CloudTrail RunInstances lookup per region, kept to the batch's
    ClientTokens, and it says none started only after all three lookups. Both notes in the lock say so: the one
    written ahead and the one appended on Ctrl+C."""
    fake = L.aws

    def interrupted(region, *args):
        fake(region, *args)
        raise KeyboardInterrupt
    monkeypatch.setattr(L, "aws", interrupted)
    with pytest.raises(KeyboardInterrupt):
        submit()
    notes = _notes(L.LOCK.read_text(encoding="ascii"))
    assert len(notes) == 2 and "wrote this before it called RunInstances" in notes[0] and "stopped after" in notes[1]
    rid = YIELD_RIDS[0]
    toks = L.batch_tokens(L.token_seed(COMMIT, "yield", 1, [rid]), list(L.REGION_ORDER))
    s3_line = "    aws s3 ls s3://%s/e1/fr1b/yield/%s/ --region us-east-1 --profile fr-launcher\n" % (L.BUCKET, rid)
    trail = {region: ("    aws cloudtrail lookup-events --region %s --lookup-attributes "
                      "AttributeKey=EventName,AttributeValue=RunInstances --start-time 2026-12-19T23:00:00Z "
                      "--profile fr-launcher --query \"Events[?%s]\"\n"
                      % (region, " || ".join("contains(CloudTrailEvent, '%s')" % t for r, _, t in toks if r == region)))
             for region in L.REGION_ORDER}
    for note in notes:
        second_look = note.index("4. If none is listed, run the commands again no sooner than 2026-12-20T01:00:00Z")
        order = (["5. If they still list none, look in S3 and CloudTrail too", s3_line,
                  "job.py and job.py.lock don't count"] + [trail[r] for r in L.REGION_ORDER]
                 + ["Only when EC2, S3 and CloudTrail all find nothing did none start",
                    "6. Only then delete runs/fr1b/launch.lock", NOTE_RECORDS])
        at = [note.index(s) for s in order]
        assert second_look < at[0] and at == sorted(at), at
        last_lookup = max([note.index(s3_line)] + [note.index(t) for t in trail.values()])
        nones = [m.start() for m in re.finditer(r"none start", note)]
        assert nones and min(nones) > last_lookup          # no "none started" before EC2, S3 and CloudTrail
        assert note.count("    aws s3 ls ") == 1 and note.count("    aws cloudtrail lookup-events ") == 2
        assert "If only S3 shows a start, keep the lock and take this note to the author" in note
    assert L.TRAIL_SLACK_H == 1.0
    jmespath = pytest.importorskip("jmespath")              # the --query keeps exactly the events with a batch token
    expr = trail["us-east-1"].split('--query "', 1)[1].rstrip('"\n')
    events = [{"CloudTrailEvent": json.dumps({"eventName": "RunInstances", "requestParameters": {"clientToken": t}})}
              for t in ("f" * 64, toks[2][2], toks[-1][2])]
    assert jmespath.search(expr, {"Events": events}) == [events[1]]     # toks[-1] is us-east-2's, on the other line


def test_ls2_stage_closed_checks_the_lock_again_after_it_reads_the_files(monkeypatch):
    """A --submit takes the lock while stage_closed() reads the files. The stage reads as not closed, not as the
    closed answer the files gave a moment before."""
    def read_then_lock(stage, now=None):
        L.LOCK.parent.mkdir(parents=True, exist_ok=True)
        L.LOCK.write_text("pid 9, since 2026-12-20T00:00:00Z\n", encoding="ascii")
        return True, "stage yield is closed"
    monkeypatch.setattr(L, "_stage_closed", read_then_lock)
    assert L.stage_closed("yield") == (False, L.LOCK_HELD)
    L.LOCK.unlink()
    monkeypatch.setattr(L, "_stage_closed", lambda stage, now=None: (True, "stage yield is closed"))
    assert L.stage_closed("yield") == (True, "stage yield is closed")


def test_ls3_an_extension_submit_is_checked_against_a_supply_launchs_commit(rig, clock, monkeypatch):
    """Only the supply launch records carry the earlier commit: yield launched from COMMIT, supply from EARLIER. An
    extension --submit at COMMIT, where the launcher has other bytes than at EARLIER, is refused before any AWS call,
    and the refusal names the supply record (earlier_commits() reads the records of every stage)."""
    monkeypatch.setattr(L, "resolve", lambda c: {"HEAD": COMMIT, COMMIT: COMMIT, EARLIER: EARLIER}.get(c))
    assert submit() == 0
    finish()
    supply_ready("I1")
    rig.approvals = approvals("yield", "supply", "extension")
    later(clock, 3)
    assert L.main(["supply", "--commit=" + EARLIER, "--submit"]) == 0
    assert {(r["stage"], r["git_commit"]) for r in L.load_launches()} == {("yield", COMMIT), ("supply", EARLIER)}
    finish()
    L._write_json(L.CELLS_SUPPLY, {"schema": "fr1b_cells_v1", "stage": "supply"})
    later(clock, 5)
    before = L.blob
    monkeypatch.setattr(L, "blob", lambda rev, p: b"the launcher at the supply commit\n"
                        if (rev, p) == (EARLIER, L.LAUNCHER) else before(rev, p))

    def no_aws(*a, **k):
        raise AssertionError("an AWS call was made before the commit check refused")
    monkeypatch.setattr(L, "check_caller", no_aws)
    rig.attempts[:] = []
    with pytest.raises(SystemExit, match=r"launch_fr1b_aws\.py has other bytes at c{12} than at a{12}, the "
                                         r"git_commit of launch record %s \(stage supply\)" % STAGE_RIDS["supply"][0]):
        submit("extension")
    assert rig.attempts == [] and L.stage_records("extension") == [] and not L.LOCK.exists()
    assert L.stage_submits(L.load_submits(), "extension") == []


def test_ls4_submit_stops_on_the_per_batch_ceiling_before_any_upload_note_or_launch(rig, monkeypatch, tmp_path,
                                                                                      capsys):
    """FR-1's test_submit_stops_on_the_ceiling, ported. submit()'s check before each batch refuses on the stage line,
    prints why and stops. No job is uploaded, no IN FLIGHT note is written, and launch_batch() isn't reached. Without
    that check, launch_batch()'s own OverCeiling path would print "NOT LAUNCHED batch 0 (1 runs):
    g6e.xlarge:OverCeiling", not the guard's "yield ceiling: ..." line, and only after the uploads and the note, so the
    message and the three asserts on no upload, no note and no launch_batch() all catch its removal (LS6-5)."""
    rows = [tuple(r) for r in yield_rows()[:2]]
    baked = {L.rid_of(r): fake_bake(r[0], r[1], r[2], "yield", COMMIT, tmp_path / "bake", *r[3:]) for r in rows}
    uploads, writes = [], []
    monkeypatch.setattr(L, "s3", lambda *a: uploads.append(a) or (0, "", ""))
    real_write_lock = L.write_lock
    monkeypatch.setattr(L, "write_lock", lambda text: writes.append(text) or real_write_lock(text))

    def no_launch(*a, **k):
        raise AssertionError("launch_batch() was reached past the per-batch ceiling")
    monkeypatch.setattr(L, "launch_batch", no_launch)
    L.acquire_lock()
    assert L.submit("yield", [[r] for r in rows], baked, ["us-east-1"], "ondemand", {}, (2.0, 10.8),
                    entry={"commit": COMMIT, "stage_run_ids": YIELD_RIDS}) == 0
    out = capsys.readouterr().out
    assert "NOT LAUNCHED batch 0 (1 runs): yield ceiling: committed USD 0.00 + this launch USD 2.81 > USD 2.00" in out
    assert "stopping here: 0 of 2 batches launched" in out
    assert rig.attempts == [] and uploads == [] and writes == [] and L.lock_is_bare()
    assert not L.LAUNCHES.exists() and [e["run_ids"] for e in L.load_submits()] == [[L.rid_of(r) for r in rows]]


def test_ls5_submits_json_is_fsynced_before_its_rename_at_submit_and_at_close_stage(rig, clock, monkeypatch):
    """runs/fr1b/submits.json goes through _write_json_synced() at both sites, as launches.json does: its tmp file is
    fsynced, then renamed into place. The bytes are _write_json's, FR-1's."""
    import os
    events, real_fsync, real_replace = [], os.fsync, os.replace
    tmp = L.SUBMITS.with_name(L.SUBMITS.name + ".tmp")

    def fsync(fd):
        real_fsync(fd)
        try:
            if os.path.samestat(os.fstat(fd), os.stat(str(tmp))):
                events.append("F")
        except OSError:
            pass

    def replace(src, dst):
        real_replace(src, dst)
        if Path(dst) == L.SUBMITS:
            events.append("S")
    monkeypatch.setattr(L.os, "fsync", fsync)
    monkeypatch.setattr(L.os, "replace", replace)
    assert submit() == 0 and events == ["F", "S"]
    finish()
    del events[:]
    assert L.main(["yield", "--close-stage", '--words=2026-12-20 "close it"']) == 0
    assert events == ["F", "S"] and L.load_submits()[-1]["kind"] == "close"
    a, b = L.RUNS_DIR / "a.json", L.RUNS_DIR / "b.json"
    L._write_json(a, L.load_submits())
    L._write_json_synced(b, L.load_submits())
    assert a.read_bytes() == b.read_bytes() == L.SUBMITS.read_bytes()


# ------------------------------------------------------------------------------------------
# Fix round 6: refusal branches no test pinned. A failed re-read of launches.json keeps the lock (LS6-1); the first
# lock check of stage_closed(), --submit without --commit, a launch record tied to the wrong entry, and --max-runs
# (LS6-2 a to d)
def test_ls6_1_a_failed_launches_json_write_and_reread_keeps_the_lock_and_its_note_names_the_instance(
        rig, clock, monkeypatch, capsys):
    """RunInstances answered i-1. Then the write of launches.json failed (a PermissionError from os.replace in a
    synced folder), and the handler's re-read of launches.json (_all_recorded) failed the same way. The handler can't
    show the batch's records are on disk, so it keeps the lock and appends the note naming i-1. main() doesn't delete
    the lock, and a rerun is refused. One instance started."""
    real_write, real_load, denied = L._write_json_synced, L.load_launches, []

    def write(path, obj):
        if Path(path) == L.LAUNCHES:
            denied.append(path)
            raise PermissionError(13, "Access is denied")
        return real_write(path, obj)

    def load():
        if denied:                                   # the same folder refuses the read too
            raise PermissionError(13, "Access is denied")
        return real_load()
    monkeypatch.setattr(L, "_write_json_synced", write)
    monkeypatch.setattr(L, "load_launches", load)
    with pytest.raises(PermissionError):
        submit()
    assert denied == [L.LAUNCHES] and rig.n == 1
    monkeypatch.setattr(L, "_write_json_synced", real_write)
    monkeypatch.setattr(L, "load_launches", real_load)
    assert L.LOCK.exists() and not L.lock_is_bare() and L.load_launches() == []
    held = L.LOCK.read_text(encoding="ascii")
    notes = _notes(held)
    assert held.startswith(_pid_line()) and len(notes) == 2 and "wrote this before it called RunInstances" in notes[0]
    assert "stopped after RunInstances" in notes[1] and "why: PermissionError" in notes[1]
    assert "instance: i-1 in us-east-1 (RunInstances answered)" in notes[1]
    assert [(r["run_id"], r["instance_id"]) for r in _note_records(held)] == [(YIELD_RIDS[0], "i-1")]
    assert "IN FLIGHT" in capsys.readouterr().out and L._LOCK_HOLD["note"] is not None
    assert L.stage_closed("yield") == (False, L.LOCK_HELD)
    later(clock, 0.05)
    with pytest.raises(SystemExit, match="(?s)launch.lock exists.*IN FLIGHT"):
        submit()
    assert rig.n == 1 and L.LOCK.exists() and len(L.load_submits()) == 1


def test_ls6_2a_stage_closed_reads_a_lock_held_when_it_starts_as_not_closed(monkeypatch):
    """A --submit holds the lock when stage_closed() starts and releases it before the check after the files. The
    first check answers not closed, so the files' answer, read while that --submit was still writing them, isn't
    used (test_ls2 covers a lock taken during the read)."""
    L.LOCK.parent.mkdir(parents=True, exist_ok=True)
    L.LOCK.write_text("pid 9, since 2026-12-20T00:00:00Z\n", encoding="ascii")
    read = []

    def read_then_release(stage, now=None):
        read.append(stage)
        L.LOCK.unlink()                                      # the --submit ends while the files are read
        return True, "stage yield is closed"
    monkeypatch.setattr(L, "_stage_closed", read_then_release)
    assert L.stage_closed("yield") == (False, L.LOCK_HELD)
    assert read == [] and L.LOCK.exists()                    # the files weren't read while the lock was held


def test_ls6_2b_a_submit_without_commit_is_refused_before_any_aws_call(rig, monkeypatch):
    """--commit is required with --submit: a --submit with none would launch from HEAD. It refuses with no attempt,
    no entry in submits.json, no launch record and no lock left."""
    def no_aws(*a, **k):
        raise AssertionError("an AWS call was made before the --commit check refused")
    monkeypatch.setattr(L, "check_caller", no_aws)
    with pytest.raises(SystemExit, match="REFUSE: --commit is required with --submit"):
        L.main(["yield", "--submit"])
    assert rig.attempts == [] and rig.n == 0 and L.load_submits() == [] and L.load_launches() == []
    assert not L.LOCK.exists()


def test_ls6_2c_a_launch_record_tied_to_another_stages_entry_or_to_an_entry_that_doesnt_list_it_is_refused():
    """submits_problems(): a launch record's submit_sha256 must name a submit entry of the record's own stage that
    lists its run id. A supply record pointing at a yield entry that lists its run id is refused, and so is a yield
    record pointing at a yield entry that doesn't list its run id. The record as submit() writes it passes."""
    entries = chain(("submit", "yield", 0, {"run_ids": [YIELD_RIDS[0]]}))
    sha = L.entry_sha256(entries[0])

    def rec(stage, rid):
        return {"stage": stage, "run_id": rid, "instance_id": "i-1", "submit_sha256": sha}
    assert L.submits_problems(entries, [rec("yield", YIELD_RIDS[0])]) == []
    for r in (rec("supply", YIELD_RIDS[0]), rec("yield", YIELD_RIDS[1])):
        assert L.submits_problems(entries, [r]) == [
            "launch record %s (stage %s) belongs to no --submit entry in runs/fr1b/submits.json that lists it"
            % (r["run_id"], r["stage"])], r


def test_ls6_2d_max_runs_caps_what_a_submit_tries_and_records(rig):
    """--max-runs=2: the --submit tries and records the first 2 run ids in plan order, not the 18 a wave may hold."""
    assert L.main(["yield", "--commit=" + COMMIT, "--submit", "--max-runs=2"]) == 0
    assert rig.attempts == YIELD_RIDS[:2] and rig.n == 2
    assert [e["run_ids"] for e in L.load_submits()] == [YIELD_RIDS[:2]]
    assert [r["run_id"] for r in L.load_launches()] == YIELD_RIDS[:2] and not L.LOCK.exists()

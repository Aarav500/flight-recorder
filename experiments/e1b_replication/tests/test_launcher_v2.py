"""Version 2 of the paid-build contract on the launcher copy: sections 4.6 (type, packing, the worst-case line), 4.7
(ClientToken, retry and lookup, the IN FLIGHT note, the tag scan) and 6 (the hours-ratio rule), plus review fix B3
(neutrality verdicts through rider_bundle.neutrality_problems, the riders' freeze at --commit). ASCII only.

The in-process tests import the draft clone's launcher (conftest's session clone) and move every path it writes into
a pytest temp folder first (isolate()); EC2 and S3 are fake functions there, built from the contract lane's
ready-made tests (FakeEC2: idempotent by ClientToken per region, with read timeouts and failed lookups on demand).
The subprocess tests (9.5(h) at unit level) run a frozen clone's launcher against tests/fake_aws.py, account
000000000000. Nothing under the repository's runs/ is read, and no real AWS is called.
"""
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest

from conftest import (FAKE_ACCOUNT, LANE, REPO, calls, contract_approvals, fake_env, frozen_with_riders, git,
                      run_launcher, write)

ACCT = FAKE_ACCOUNT
CAPACITY = ("aws ec2 run-instances failed: An error occurred (InsufficientInstanceCapacity) when calling the "
            "RunInstances operation: We currently do not have sufficient capacity")
TIMEOUT = 'aws ec2 run-instances failed: Read timeout on endpoint URL: "https://ec2.%s.amazonaws.com/"'


def _L():
    import launch_repl_aws as L
    return L


def _J():
    import e1b_repl_job as J
    return J


# ------------------------------------------------------------------------------------------ in-process fakes
def _iam(region, *args):
    if args[:2] == ("iam", "get-instance-profile"):
        return {"InstanceProfile": {"Roles": [{"RoleName": "fr-e1-runner"}]}}
    if args[:2] == ("iam", "list-role-policies"):
        return {"PolicyNames": ["s3"]}
    if args[:2] == ("iam", "get-role-policy"):
        return {"PolicyDocument": {"Statement": [{"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
                                                  "Resource": ["arn:aws:s3:::fr-deploy-%s/e1/*" % ACCT]}]}}
    if args[:2] == ("iam", "list-attached-role-policies"):
        return {"AttachedPolicies": []}
    raise AssertionError("unexpected AWS call %r" % (args[:2],))


def _filters(args):
    out = {}
    if "--filters" not in args:
        return out
    for a in args[args.index("--filters") + 1:]:
        if a.startswith("--"):
            break
        name, _, vals = a.partition(",Values=")
        out[name[len("Name="):]] = vals.split(",")
    return out


class FakeEC2:
    """RunInstances and DescribeInstances, idempotent by ClientToken per region. timeouts: how many run-instances
    calls answer a read timeout after starting (or finding) the instance. lookup_fails: every describe-instances
    answers a read timeout."""

    def __init__(self, no_cap=(), timeouts=0, lookup_fails=False):
        self.no_cap, self.timeouts, self.lookup_fails = set(no_cap), timeouts, lookup_fails
        self.instances, self.by_token, self.calls = {}, {}, []

    def __call__(self, region, *args):
        if args[:2] == ("ec2", "run-instances"):
            return self._run(region, args)
        if args[:2] == ("ec2", "describe-instances"):
            return self._describe(region, args)
        return _iam(region, *args)

    def _run(self, region, args):
        spec = json.loads(Path(args[args.index("--cli-input-json") + 1][len("file://"):]).read_text())
        it, tok = spec["InstanceType"], spec.get("ClientToken")
        self.calls.append((region, it, tok))
        if it in self.no_cap:
            raise RuntimeError(CAPACITY)
        if tok and (region, tok) in self.by_token:
            iid = self.by_token[(region, tok)]
        else:
            iid = "i-%017x" % (len(self.instances) + 1)
            tags = {t["Key"]: t["Value"] for t in spec["TagSpecifications"][0]["Tags"]}
            self.instances[iid] = {"type": it, "token": tok, "region": region, "tags": tags}
            if tok:
                self.by_token[(region, tok)] = iid
        if self.timeouts > 0:
            self.timeouts -= 1
            raise RuntimeError(TIMEOUT % region)
        return {"Instances": [{"InstanceId": iid, "InstanceType": it, "Placement": {"AvailabilityZone": region + "a"}}]}

    def _describe(self, region, args):
        if self.lookup_fails:
            raise RuntimeError("aws ec2 describe-instances failed: Read timeout on endpoint URL")
        f = _filters(args)
        found = []
        for iid, v in self.instances.items():
            if v["region"] != region:
                continue
            if "client-token" in f and v["token"] not in f["client-token"]:
                continue
            if "instance-state-name" in f and "running" not in f["instance-state-name"]:
                continue
            if any(k.startswith("tag:") and v["tags"].get(k[4:]) not in vals for k, vals in f.items()):
                continue
            found.append({"InstanceId": iid, "InstanceType": v["type"], "State": {"Name": "running"},
                          "ClientToken": v["token"], "Placement": {"AvailabilityZone": region + "a"}})
        return {"Reservations": [{"Instances": found}] if found else []}


@pytest.fixture
def iso(tmp_path, monkeypatch):
    """Every path the launcher writes moved into tmp_path; fake S3, caller check and user data."""
    L, R = _L(), __import__("e1b_repl_registry")
    rd = tmp_path / "runs" / "e1b_repl"
    rd.mkdir(parents=True)
    for name, val in (("BUCKET", "fr-deploy-" + ACCT), ("ACCOUNT", ACCT), ("ROOT", tmp_path), ("RUNS_DIR", rd),
                      ("LAUNCHES", rd / "launches.json"), ("INSTANCE_HOURS", rd / "instance_hours.json"),
                      ("LOCK", rd / "launch.lock"), ("REPLACE_LIST", rd / "main_replace.json"),
                      ("NEUTRALITY", rd / "neutrality_b2.json")):
        monkeypatch.setattr(L, name, val)
    monkeypatch.setattr(R, "INSTANCE_HOURS", rd / "instance_hours.json")
    monkeypatch.setattr(L, "render", lambda stage, rids, **kw: "#!/bin/sh\n# fake user data\n")
    monkeypatch.setattr(L, "s3", lambda *a: (0, "", ""))
    monkeypatch.setattr(L, "check_caller", lambda *a, **k: {"Account": ACCT})
    return rd


def _baked(stage, rows, tmp):
    J = _J()
    prov = {"git_commit": "0" * 40, "package_sha256": "1" * 64, "template_sha256": "2" * 64, "lock_sha256": "3" * 64,
            "gate_sha256": "4" * 64, "job_sha256": "5" * 64, "rider_components": ["logv2", "hq", "pa"],
            "rider_bundle_sha256": "b" * 64, "run_id": None}
    return {J.run_id(*r, stage): (tmp / "jobs" / J.run_id(*r, stage) / "job.py", dict(prov, run_id=J.run_id(*r, stage)))
            for r in rows}


def _records(stage, rows, k, prefix, itype="g6e.xlarge"):
    L, J = _L(), _J()
    out = []
    for b, batch in enumerate(L.batches(rows, k)):
        for a, t, s in batch:
            out.append({"stage": stage, "run_id": J.run_id(a, t, s, stage), "arm": a, "task": t, "seed": s,
                        "instance_id": "%s-%03d" % (prefix, b), "instance_type": itype})
    return out


def _replacements(n=45):
    J = _J()
    return [(a, t, s) for s in J.STAGE_SEEDS["main_replace"] for a in J.ARMS for t in J.TASKS][:n]


def _submit(stage, todo_batches, tmp, fake, monkeypatch):
    """acquire_lock(), then submit() with E1b's signature. -> its return value or the exception it raised."""
    L = _L()
    monkeypatch.setattr(L, "aws", fake)
    L.acquire_lock()
    rows = [r for b in todo_batches for r in b]
    try:
        return L.submit(stage, todo_batches, _baked(stage, rows, tmp), list(L.REGION_ORDER), "ondemand", {})
    except BaseException as e:   # noqa: B036  SystemExit or an error: what matters is what was left behind
        return e


# ------------------------------------------------------------------------------------------ 4.6 rule 1, the type
def test_main_tries_only_g6e_xlarge(iso, tmp_path, monkeypatch):
    L = _L()
    fake = FakeEC2(no_cap={"g6e.xlarge"})
    got = _submit("main", [L.plan("main")[:12]], tmp_path, fake, monkeypatch)
    assert got == 0, got
    assert fake.calls and sorted({c[1] for c in fake.calls}) == ["g6e.xlarge"]
    assert len(fake.calls) == sum(len(L.REGIONS[r]["subnets"]) for r in L.REGION_ORDER)   # every region and subnet
    assert fake.instances == {} and L.load_launches() == []
    assert L.lock_is_bare()                       # nothing started: the lock is back to its pid line
    L.release_lock()
    assert not L.LOCK.exists()


def test_worst_guard_refuses_a_record_of_another_type():
    L = _L()
    recs = _records("main", L.plan("main")[:12], 12, "i-big", "g6e.4xlarge")
    fail = L.worst_guard("main", [L.plan("main")[12:13]], recs, {})
    assert any("g6e.4xlarge" in f for f in fail), fail


# ------------------------------------------------------------------------------------------ 4.6 rules 2 and 3
C = "--commit=" + "0" * 40


@pytest.mark.parametrize("argv", [["main", "--submit", C, "--runs-per-instance=1"],
                                  ["main", "--submit", C, "--runs-per-instance=13"],
                                  ["main_replace", "--submit", C, "--runs-per-instance=12"],
                                  ["smoke_b", "--submit", C, "--runs-per-instance=2"],
                                  ["main", "--submit", C, "--max-runs=7"],      # it would split pairs (critic R-2)
                                  ["main", "--submit", C, "--max-runs=1"],
                                  ["main", "--submit", C, "--spot"],            # on-demand only (critic R-6)
                                  ["smoke_a", "--submit", C, "--spot"]])
def test_submit_refuses_other_packing(argv):
    with pytest.raises(SystemExit):
        _L().parse_args(argv)


@pytest.mark.parametrize("argv", [["main", "--submit", C, "--runs-per-instance=12"], ["main", "--submit", C],
                                  ["main_replace", "--submit", C, "--runs-per-instance=14"],
                                  ["main", "--submit", C, "--max-runs=6"], ["main", "--submit", C, "--max-runs=150"],
                                  ["main", "--plan", "--max-runs=7"], ["main_replace", "--submit", C, "--max-runs=1"],
                                  ["main", "--plan", "--runs-per-instance=1"],
                                  ["main", "--dry-run", "--runs-per-instance=1"],
                                  ["main_replace", "--runs-per-instance=12"]])
def test_table_packing_and_plans_pass(argv):
    assert _L().parse_args(argv)[0] == argv[0]


def test_worst_case_constants():
    L = _L()
    assert L.RATE == 1.877111 and L.WORST_H == {"smoke": 11.25, "primary": 1038.75, "smoke_rerun": 3.75}
    assert round(L.WORST_H["smoke"] * L.RATE, 2) == 21.12 and round(L.WORST_H["primary"] * L.RATE, 2) == 1949.85


def test_main_queue_order_is_shuffled_inside_each_seed_and_fixed():
    L, J = _L(), _J()
    rows = L.plan("main")
    assert rows == L.plan("main") and len(rows) == len(set(rows)) == 294
    cells = {(a, t) for a in J.ARMS for t in J.TASKS}
    blocks = [rows[i:i + 6] for i in range(0, 294, 6)]
    for s, block in zip(J.STAGE_SEEDS["main"], blocks):          # whole seeds, in order, all six cells in each
        assert {r[2] for r in block} == {s} and {r[:2] for r in block} == cells
    first = [b[0][0] for b in blocks]
    assert 15 <= first.count("judge") <= 34                      # neither arm goes first in most seeds
    assert len({tuple(r[:2] for r in b) for b in blocks}) > 30
    assert [r[:2] for r in blocks[0]] == [
        ("judge", "is_prime"), ("judgegate", "is_prime"), ("judge", "second_largest"),
        ("judgegate", "second_largest"), ("judgegate", "count_vowels"), ("judge", "count_vowels")]


def test_worst_guard_cases():
    L = _L()
    main = L.plan("main")
    leg = [("judge", "count_vowels", 1399)]
    two = _records("smoke_a", leg, 1, "i-a") + _records("smoke_b", leg, 1, "i-b")
    three = two + _records("smoke_c", leg, 1, "i-c")
    assert L.worst_guard("smoke_c", [leg], two, {}) == []
    assert L.worst_guard("smoke_a", [leg], three, {}) != []
    note = []
    assert L.worst_guard("main", L.batches(main, 12), [], {}, note) == []
    assert "900.75" in note[0] and "1038.75" in note[0] and "1949.85" in note[0], note
    assert L.worst_guard("main", L.batches(main, 1), [], {}) != []
    mrecs = _records("main", main, 12, "i-main")
    iids = sorted({r["instance_id"] for r in mrecs})
    assert len(iids) == 25
    running = {i: {"hours": 5.0, "final": False} for i in iids}
    final = {i: {"hours": 16.0, "final": True} for i in iids}
    rep = _replacements()
    four = L.batches(rep, 14)
    five = [rep[0:14], rep[14:28], rep[28:42], rep[42:44], rep[44:45]]
    assert [len(b) for b in four] == [14, 14, 14, 3]
    assert L.worst_guard("main_replace", four, mrecs, running) == []
    fail = L.worst_guard("main_replace", five, mrecs, running)
    assert fail and "1039.50" in fail[0] and "USD" in fail[0], fail
    assert L.worst_guard("main_replace", five, mrecs, final) == []
    late = {i: {"hours": 40.0, "final": False} for i in iids}         # measured hours above the backstop count
    assert L.worst_guard("main_replace", four, mrecs, late) != []


def test_plan_prints_the_packing_and_worst_case_refusals(clone, tmp_path):
    env = fake_env(tmp_path / "state")
    rc, out = run_launcher(clone, ["main", "--plan"], env)
    assert rc == 0 and "--submit would REFUSE" not in out and "g6e.2xlarge" not in out, out
    assert "types g6e.xlarge" in out and "worst-case line (group primary)" in out, out
    rc, out = run_launcher(clone, ["main", "--plan", "--runs-per-instance=1"], env)
    would = [ln for ln in out.splitlines() if "--submit would REFUSE" in ln]
    assert rc == 0 and any("--runs-per-instance=1" in w for w in would), out
    assert any("worst-case line" in w and "1102.50" in w for w in would), would
    assert calls(tmp_path / "state") == []


# ------------------------------------------------------------------------------------------ 4.7, in process
def test_timeout_after_launch_is_recorded(iso, tmp_path, monkeypatch):
    """(a): RunInstances starts an instance and answers a read timeout; the retry returns that instance."""
    L, J = _L(), _J()
    batch = L.plan("main")[:12]
    fake = FakeEC2(timeouts=1)
    got = _submit("main", [batch], tmp_path, fake, monkeypatch)
    assert got == 0, got
    assert len(fake.instances) == 1
    iid = next(iter(fake.instances))
    recs = L.load_launches()
    assert sorted(r["run_id"] for r in recs) == sorted(J.run_id(*r, "main") for r in batch)
    assert {r["instance_id"] for r in recs} == {iid} and all(tuple(r) == L.RECORD_KEYS for r in recs)
    assert all(c[2] for c in fake.calls) and len({c[2] for c in fake.calls}) == 1     # one token, sent twice
    assert L.lock_is_bare() and "IN FLIGHT" not in L.LOCK.read_text(encoding="ascii")
    L.release_lock()
    assert not L.LOCK.exists()


def test_token_found_by_lookup_counts_as_launched(iso, tmp_path, monkeypatch):
    """The retry times out too, and the lookup by token finds the instance: launched, recorded, lock reset."""
    L = _L()
    batch = L.plan("main")[:12]
    fake = FakeEC2(timeouts=2)
    got = _submit("main", [batch], tmp_path, fake, monkeypatch)
    assert got == 0, got
    assert len(fake.instances) == 1 and {r["instance_id"] for r in L.load_launches()} == set(fake.instances)
    assert L.lock_is_bare()
    L.release_lock()


def test_unknown_outcome_keeps_the_lock_and_the_tag_scan_refuses(iso, tmp_path, monkeypatch):
    """(b): the retry and the lookup both fail."""
    L, J = _L(), _J()
    batch = L.plan("main")[:12]
    rids = [J.run_id(*r, "main") for r in batch]
    fake = FakeEC2(timeouts=2, lookup_fails=True)
    got = _submit("main", [batch], tmp_path, fake, monkeypatch)
    assert isinstance(got, SystemExit) and got.code not in (0, None), got
    assert "outcome is unknown" in str(got.code)
    assert len(fake.instances) == 1
    assert not any(r.get("run_id") in rids for r in L.load_launches())
    note = L.LOCK.read_text(encoding="ascii")
    assert "IN FLIGHT" in note and all(rid in note for rid in rids) and "  why: SystemExit" in note
    toks = {c[2] for c in fake.calls}
    assert len(toks) == 1 and next(iter(toks)) in note             # the token and its describe line are in the note
    assert "Name=client-token,Values=" in note and "Steps that clear this note" in note
    assert ACCT not in note
    assert not L.lock_is_bare()
    L.release_lock()                                               # main()'s finally: the lock is kept
    assert L.LOCK.exists()
    with pytest.raises(SystemExit) as e:
        L.acquire_lock()
    assert "IN FLIGHT" in str(e.value.code)
    L.LOCK.unlink()                                  # deleted by hand before the note's steps were done
    fake.lookup_fails = False
    iid = next(iter(fake.instances))
    fail = L.aws_guards("main", batch)
    assert any(iid in f and "no launch record" in f for f in fail), fail
    assert len(fake.instances) == 1


def test_keyboard_interrupt_mid_launch_keeps_the_note(iso, tmp_path, monkeypatch):
    L = _L()
    batch = L.plan("main")[:12]

    def boom(region, *args):
        if args[:2] == ("ec2", "run-instances"):
            raise KeyboardInterrupt()
        return _iam(region, *args)
    got = _submit("main", [batch], tmp_path, boom, monkeypatch)
    assert isinstance(got, KeyboardInterrupt)
    note = L.LOCK.read_text(encoding="ascii")
    assert note.count("IN FLIGHT") == 2 and "why: KeyboardInterrupt" in note
    assert L.load_launches() == []


def test_two_batches_reset_the_lock_between_them(iso, tmp_path, monkeypatch):
    L = _L()
    rows = L.plan("main")[:24]
    fake = FakeEC2()
    got = _submit("main", L.batches(rows, 12), tmp_path, fake, monkeypatch)
    assert got == 0 and len(fake.instances) == 2 and len(L.load_launches()) == 24
    assert len({c[2] for c in fake.calls}) == 2                    # one token per batch
    assert L.lock_is_bare()
    L.release_lock()


def test_submit_needs_the_lock(iso, tmp_path, monkeypatch):
    L = _L()
    monkeypatch.setattr(L, "aws", FakeEC2())
    rows = L.plan("main")[:12]
    with pytest.raises(SystemExit):
        L.submit("main", [rows], _baked("main", rows, tmp_path), list(L.REGION_ORDER), "ondemand", {})


def test_client_token_is_fr1bs():
    import hashlib
    L = _L()
    tok = L.client_token("e1brep|x|main|t|0|a,b", "us-east-1", "subnet-1")
    assert tok == hashlib.sha256(b"e1brep|x|main|t|0|a,b|us-east-1|subnet-1").hexdigest()[:64]
    seed = L.token_seed("c" * 40, "main", "2026-12-19T00:00:00Z", 3, ["r1", "r2"])
    assert seed == "e1brep|%s|main|2026-12-19T00:00:00Z|3|r1,r2" % ("c" * 40)
    toks = L.batch_tokens(seed, list(L.REGION_ORDER))
    assert len(toks) == 9 and len({t[3] for t in toks}) == 9


# ------------------------------------------------------------------------------------------ section 6 and B3
FILLED = {"words": "2026-12-20 \"yes, launch the main queue anyway\"", "note": "synthetic"}
EMPTY = {"words": "", "note": "synthetic"}
APPR = {"smoke": {"usd": 10.0, "words": "2026-12-18 \"Do all of these\"", "note": "synthetic"},
        "primary": {"usd": 970.0, "words": "2026-12-18 \"Do all of these\"", "note": "synthetic"},
        "caller_root": EMPTY, "neutrality_override": EMPTY, "hours_ratio_override": EMPTY}
AFTER = datetime(2027, 2, 1, tzinfo=timezone.utc)
B = "a" * 64
GATE = {"gate_pin": "c" * 64, "gate_at_commit": "c" * 64, "riders_prespec_sha256": "d" * 64}


def _nv(**kw):
    d = {"verdict": "PASS", "riders_healthy": True, "bundle_sha256": B, "b_over_a_hours": 1.2,
         "gate_sha256": "c" * 64, "riders_prespec_sha256": "d" * 64}
    d.update(kw)
    return d


def _rules(stage, appr, nv, gate=GATE):
    return _L().submit_rules(stage, B, appr, now=AFTER, neutrality=nv, riders=gate)


@pytest.mark.parametrize("stage", ["main", "main_replace"])
def test_hours_ratio_rule(stage):
    """9.3 and 9.5(e), version 2."""
    assert _L().RATIO_ASK == 1.30
    assert _rules(stage, APPR, _nv(b_over_a_hours=1.2)) == []
    assert _rules(stage, APPR, _nv(b_over_a_hours=1.30)) == []
    for bad in (1.31, None, True, "1.2", float("nan")):
        fail = _rules(stage, APPR, _nv(b_over_a_hours=bad))
        assert len(fail) == 1 and "hours_ratio_override" in fail[0], (bad, fail)
    missing = _nv()
    del missing["b_over_a_hours"]
    assert any("missing" in f for f in _rules(stage, APPR, missing))
    assert _rules(stage, dict(APPR, hours_ratio_override=FILLED), _nv(b_over_a_hours=1.31)) == []
    assert _rules(stage, dict(APPR, neutrality_override=FILLED), _nv(b_over_a_hours=1.31)) != []
    absent = _rules(stage, dict(APPR, neutrality_override=FILLED), "absent")
    assert len(absent) == 1 and "b_over_a_hours is missing" in absent[0], absent
    assert _rules(stage, dict(APPR, neutrality_override=FILLED, hours_ratio_override=FILLED), "absent") == []


def test_smoke_legs_untouched():
    assert _rules("smoke_b", APPR, _nv(b_over_a_hours=1.31)) == []
    assert _rules("smoke_a", APPR, "absent") == []


@pytest.mark.parametrize("nv,gate,why", [
    (_nv(synthetic_fixture=True), GATE, "synthetic fixture"),
    ({k: v for k, v in _nv().items() if k != "gate_sha256"}, GATE, "isn't the pinned one"),
    (_nv(gate_sha256="e" * 64), GATE, "isn't the pinned one"),
    (_nv(), dict(GATE, gate_at_commit="e" * 64), "at the launch commit"),
    (_nv(), dict(GATE, gate_at_commit=None), "at the launch commit"),
    (_nv(), dict(GATE, gate_pin="0" * 64), "not filled"),
    (_nv(), dict(GATE, gate_pin=None), "not filled"),
    (_nv(riders_prespec_sha256="e" * 64), GATE, "another riders/PRESPEC.md"),
    (_nv(), dict(GATE, riders_prespec_sha256=None), "names no riders_prespec_sha256"),
    (_nv(verdict="NO VERDICT"), GATE, "not PASS"),
    (_nv(riders_healthy=False), GATE, "riders_healthy is not true"),
    (_nv(bundle_sha256="b" * 64), GATE, "bundle_sha256 is not this launch's"),
])
def test_neutrality_through_rider_bundle(nv, gate, why):
    fail = _rules("main", APPR, nv, gate)
    assert any(why in f for f in fail), fail
    assert all(f.startswith("runs/e1b_repl/neutrality_b2.json: ") for f in fail), fail
    assert _rules("main", dict(APPR, neutrality_override=FILLED), nv, gate) == []


def test_draft_clone_verdict_is_refused_for_the_gate_pin(clone):
    """Without injected inputs submit_rules reads git: the draft clone's riders/PRESPEC.md has zero pins."""
    fail = _L().submit_rules("main", B, APPR, now=AFTER, neutrality=_nv())
    assert any("neutrality_gate.py's pin" in f for f in fail), fail
    assert any("names no riders_prespec_sha256" in f for f in fail), fail       # no REGISTERED.json in the draft


def test_approvals_json_is_the_contracts():
    """The money cells are the contract's. Any other cell is empty or holds dated, quoted words, and the only cell
    the contract doesn't have is smoke_rerun (DEVIATIONS.md), at its own ceiling."""
    want = json.loads(contract_approvals())
    got = json.loads((REPO / LANE / "approvals.json").read_bytes().decode("ascii"))
    assert want["hours_ratio_override"]["words"] == ""
    assert (got["smoke"], got["primary"]) == (want["smoke"], want["primary"])
    assert set(want) <= set(got) <= set(want) | {"smoke_rerun"}
    L = _L()
    for k, cell in got.items():
        assert cell["words"] == "" or L.approval_problem(cell["words"]) is None, k
    assert got.get("smoke_rerun", {"usd": 5.0})["usd"] == L.CEILINGS["smoke_rerun"][2]


# ------------------------------------------------------------------------------------------ 9.5(h), unit level
@pytest.fixture(scope="module")
def v2(tmp_path_factory):
    """A frozen clone (riders/PRESPEC.md frozen too) whose caller_root cell is filled, so a smoke leg may submit."""
    c = frozen_with_riders(tmp_path_factory.mktemp("v2") / "repo")
    p = c.path(LANE + "/approvals.json")
    a = json.loads(p.read_text(encoding="ascii"))
    a["caller_root"]["words"] = "2026-12-20 \"yes (synthetic, test clone only)\""
    write(p, json.dumps(a, indent=1) + "\n")
    c.commit_all("synthetic caller_root yes")
    return c


def _fresh(c, state):
    shutil.rmtree(c.path("runs"), ignore_errors=True)
    shutil.rmtree(state, ignore_errors=True)


def _no_account(out):
    assert ACCT not in out and "fr-deploy-0" not in out


def test_h_in_flight_stop_then_the_next_submit_is_refused(v2, tmp_path):
    c, state = v2, tmp_path / "state"
    _fresh(c, state)
    env = fake_env(state)
    write(state / "config.json", json.dumps({"run_timeouts": 2, "token_lookup_fail": True}))
    rc, out = run_launcher(c, ["smoke_a", "--submit", "--commit=" + c.frozen], env)
    assert rc != 0 and "outcome is unknown" in out and "launch.lock kept" in out, out
    _no_account(out)
    lock = c.path("runs/e1b_repl/launch.lock").read_text(encoding="ascii")
    assert "IN FLIGHT" in lock and "e1brep_judge_count_vowels_s1399_leg_a" in lock and ACCT not in lock
    assert not c.path("runs/e1b_repl/launches.json").exists()
    insts = json.loads((state / "instances.json").read_text())
    assert len(insts) == 1
    (iid, spec), = insts.items()
    assert spec["spec"]["ClientToken"] in lock and spec["spec"]["InstanceType"] == "g6e.xlarge"
    n_run = sum(1 for x in calls(state) if x[:2] == ["ec2", "run-instances"])
    assert n_run == 2                                              # the call and its one retry, same token
    rc, out = run_launcher(c, ["smoke_a", "--submit", "--commit=" + c.frozen], env)
    assert rc != 0 and "launch.lock exists" in out and "IN FLIGHT" in out, out
    assert sum(1 for x in calls(state) if x[:2] == ["ec2", "run-instances"]) == n_run
    _no_account(out)
    c.path("runs/e1b_repl/launch.lock").unlink()                   # deleted by hand, the note's steps not done
    rc, out = run_launcher(c, ["smoke_a", "--commit=" + c.frozen], env)
    would = [ln for ln in out.splitlines() if "--submit would REFUSE" in ln]
    assert rc == 0 and any(iid in w and "no launch record" in w for w in would), out
    rc, out = run_launcher(c, ["smoke_a", "--submit", "--commit=" + c.frozen], env)
    assert rc != 0 and "REFUSE: instance %s" % iid in out, out
    assert len(json.loads((state / "instances.json").read_text())) == 1
    assert git(c.root, "status", "--porcelain", "--", LANE) == ""
    _fresh(c, state)


def test_h_timeout_then_retry_records_one_instance(v2, tmp_path):
    c, state = v2, tmp_path / "state"
    _fresh(c, state)
    env = fake_env(state)
    write(state / "config.json", json.dumps({"run_timeouts": 1}))
    rc, out = run_launcher(c, ["smoke_a", "--submit", "--commit=" + c.frozen], env)
    assert rc == 0 and "LAUNCHED batch 0" in out, out
    recs = json.loads(c.path("runs/e1b_repl/launches.json").read_text(encoding="utf-8"))
    insts = json.loads((state / "instances.json").read_text())
    assert len(insts) == 1 and [r["instance_id"] for r in recs] == list(insts)
    assert not c.path("runs/e1b_repl/launch.lock").exists()
    rc, out = run_launcher(c, ["smoke_b", "--commit=" + c.frozen], env)          # the tag scan finds it recorded
    would = [ln for ln in out.splitlines() if "--submit would REFUSE" in ln]
    assert rc == 0 and would == [], "\n".join(would) or out
    assert "riders logv2,hq,pa" in out and "receipt experiments/e1b_replication/riders/PRESPEC.md.ots" in out, out
    _no_account(out)
    _fresh(c, state)


def test_rider_data_check_refuses_empty_data(v2, tmp_path):
    """Contract 8 step 1 at the bake: at the commit where the prompts and pairs are empty files, a rider-on bake
    refuses; at the freeze commit it passes."""
    import subprocess
    import sys
    env = dict(fake_env(tmp_path / "s"))
    job = str(v2.path(LANE + "/e1b_repl_job.py"))
    r = subprocess.run([sys.executable, "-B", job, "--bake", "judge", "count_vowels", "1399", "smoke_b",
                        v2.extra_commit, str(tmp_path / "bad")], cwd=str(v2.root), env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode != 0 and "rider data check (contract 8 step 1)" in r.stderr, r.stdout + r.stderr
    assert "check_prompts.py" in r.stderr and "FAIL" in r.stderr, r.stderr[-2000:]
    assert not (tmp_path / "bad").exists()
    r = subprocess.run([sys.executable, "-B", job, "--bake", "judge", "count_vowels", "1399", "smoke_b", v2.frozen,
                        str(tmp_path / "good")], cwd=str(v2.root), env=env, capture_output=True, text=True,
                       timeout=900)
    assert r.returncode == 0, r.stdout + r.stderr
    prov = json.loads(r.stdout)
    assert prov["rider_components"] == ["logv2", "hq", "pa"] and prov["git_commit"] == v2.frozen
    RB = _J()._rb()
    reader = lambda p: subprocess.run(["git", "-C", str(v2.root), "cat-file", "blob", "%s:%s" % (v2.frozen, p)],
                                      capture_output=True, check=True).stdout      # noqa: E731
    assert prov["rider_bundle_sha256"] == RB.bundle_sha256(RB.build_bundle(reader))


def test_riders_freeze_is_checked_at_commit(v2, tmp_path):
    """B3, the --commit side: a riders file changed after the freeze, in the working tree only, is refused by the
    riders' freeze check and by PRESPEC.md's own pins (B4)."""
    c, state = v2, tmp_path / "state"
    _fresh(c, state)
    rel = LANE + "/riders/neutrality_gate.py"
    p = c.path(rel)
    orig = p.read_bytes()
    try:
        p.write_bytes(orig + b"# changed after the freeze (test clone only)\n")
        rc, out = run_launcher(c, ["smoke_a", "--commit=" + c.frozen], fake_env(state))
    finally:
        p.write_bytes(orig)
    would = [ln for ln in out.splitlines() if "--submit would REFUSE" in ln and rel in ln]
    assert rc == 0 and any("riders freeze:" in w for w in would) and any("pins:" in w for w in would), out
    assert git(c.root, "status", "--porcelain", "--", LANE) == ""
    _fresh(c, state)

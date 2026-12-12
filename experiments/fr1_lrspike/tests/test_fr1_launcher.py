import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""launch_fr1_aws: pure functions only. No test calls AWS: aws(), s3() and check_caller() are replaced by functions
that fail the test if reached, and the one test of check_caller() hands it a fake sts answer."""
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import ROOT, FR1
import fr1_job as J
import launch_fr1_aws as L

ACCT = L.ACCOUNT   # the account id comes from the launcher, never written out here

E1B_LAUNCHER = ROOT / "scripts" / "launch_e1b_aws.py"
ROOT_ARN = "arn:aws:iam::" + ACCT + ":root"
USER_ARN = "arn:aws:iam::" + ACCT + ":user/fr-launcher"


@pytest.fixture(autouse=True)
def no_aws(monkeypatch, tmp_path):
    """Every AWS entry point fails the test; local state goes to tmp_path, never runs/."""
    def boom(*a, **k):
        raise AssertionError("an AWS call was attempted: %r" % (a,))
    monkeypatch.setattr(L, "aws", boom)
    monkeypatch.setattr(L, "s3", boom)
    monkeypatch.setattr(L, "check_caller", boom)
    monkeypatch.setattr(L, "LAUNCHES", tmp_path / "launches.json")
    monkeypatch.setattr(L, "INSTANCE_HOURS", tmp_path / "instance_hours.json")
    monkeypatch.setattr(L, "HOURS_SOURCE", tmp_path / "instance_hours_source.json")
    monkeypatch.setattr(L, "LOCK", tmp_path / "launch.lock")
    monkeypatch.setattr(L, "_CALLER", {"checked": None})
    for k in L.CREDENTIAL_ENV + ("AWS_PROFILE",):
        monkeypatch.delenv(k, raising=False)


# ------------------------------------------------------------------------------------------
# S3 prefix
def test_s3_prefix_is_e1_fr1():
    assert L.S3_ROOT == "e1/fr1" and L.S3_ROOT.startswith("e1/")
    for st in ("screen", "pilot", "main"):
        assert L.stage_key(st) == "e1/fr1/" + st
    rid = J.run_id("judgegate", "count_vowels", 600, 10.0, 100, 10)
    assert L.prefix("screen", rid) == "s3://fr-deploy-" + ACCT + "/e1/fr1/screen/" + rid
    with pytest.raises(ValueError):
        L.stage_key("main_replace")
    ud = L.render("screen", [rid])
    assert 'S3="s3://fr-deploy-' + ACCT + '/e1/fr1/screen"' in ud
    assert "e1/e1b" not in ud and "/opt/e1b" not in ud


def test_paths_are_fr1_not_e1b():
    mod = _real_check_caller()                     # a fresh copy: the fixture moved this module's paths to tmp
    assert Path(mod.RUNS_DIR).relative_to(ROOT).parts == ("runs", "fr1")
    for p in (mod.LAUNCHES, mod.INSTANCE_HOURS, mod.LOCK):
        assert Path(p).parent == Path(mod.RUNS_DIR)
    assert mod.AUDIT_RAW.startswith("paper/freeze/fr1_") and mod.AUDIT_REDACTED.startswith("runs/fr1/")


# ------------------------------------------------------------------------------------------
# the caller: profile, keys in the environment, root refusal
def test_caller_profile_default_and_override():
    assert L.caller_profile({}) == "fr-launcher"
    assert L.caller_profile({"AWS_PROFILE": "someone"}) == "someone"
    argv = L.aws_argv("us-east-1", ["ec2", "describe-instances"], profile="fr-launcher")
    assert argv[-2:] == ["--profile", "fr-launcher"] and "--region" in argv
    assert L.s3_argv(["cp", "a", "b"], profile="fr-launcher")[-2:] == ["--profile", "fr-launcher"]
    assert "--only-show-errors" not in L.s3_argv(["ls", "s3://x/"], profile="p")


def test_env_keys_refused():
    assert L.env_problem({}) is None
    for k in L.CREDENTIAL_ENV:
        why = L.env_problem({k: "x"})
        assert why and k in why


@pytest.mark.parametrize("arn", [ROOT_ARN, "arn:aws-us-gov:iam::" + ACCT + ":root", "arn:aws:iam::111122223333:root"])
def test_root_refused(arn):
    why = L.caller_problem({"Arn": arn, "Account": arn.split(":")[4], "UserId": "x"})
    assert why and "root" in why


@pytest.mark.parametrize("ident,ok", [
    ({"Arn": USER_ARN, "Account": ACCT}, True),
    ({"Arn": "arn:aws:sts::" + ACCT + ":assumed-role/fr-launcher/s", "Account": ACCT}, True),
    ({"Arn": "arn:aws:iam::111122223333:user/fr-launcher", "Account": "111122223333"}, False),
    ({"Account": ACCT}, False), (None, False), ("arn:aws:iam::" + ACCT + ":root", False)])
def test_caller_problem(ident, ok):
    assert (L.caller_problem(ident) is None) == ok


def _real_check_caller():
    """check_caller as written (the autouse fixture replaced the module attribute)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_fr1_launcher_copy", str(FR1 / "launch_fr1_aws.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("arn,refused", [(ROOT_ARN, True), (USER_ARN, False)])
def test_check_caller_with_a_fake_sts(arn, refused, monkeypatch):
    mod = _real_check_caller()
    calls = []

    def fake_run(argv):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout=json.dumps({"Arn": arn, "Account": ACCT,
                                                                "UserId": "x"}), stderr="")
    if refused:
        with pytest.raises(SystemExit, match="root"):
            mod.check_caller(run=fake_run)
    else:
        assert mod.check_caller(run=fake_run) == arn
    assert len(calls) == 1 and calls[0][1:3] == ["sts", "get-caller-identity"]
    assert calls[0][-2:] == ["--profile", "fr-launcher"]


def _root_ident(account=None):
    return {"Arn": "arn:aws:iam::%s:root" % (account or L.ACCOUNT), "Account": account or L.ACCOUNT, "UserId": "x"}


def test_root_allowed_only_with_the_flag_and_the_account_still_checked():
    assert "root" in L.caller_problem(_root_ident())
    assert "--allow-root" in L.caller_problem(_root_ident())
    assert L.caller_problem(_root_ident(), allow_root=True) is None
    other = "1" * 12 if L.ACCOUNT != "1" * 12 else "2" * 12
    assert "account" in L.caller_problem(_root_ident(other), allow_root=True)


@pytest.mark.parametrize("appr,ok", [
    ({"caller_root": {"words": '2026-12-12 "yes, launch as root"'}}, True),
    ({"caller_root": {"words": 'yes, launch as root'}}, False),
    ({"caller_root": {"words": '2026-12-12 yes, launch as root'}}, False),
    ({"caller_root": {"words": '2026-12-12 "not yet"'}}, False),
    ({"caller_root": "2026-12-12 \"yes\""}, False),
    ({"stages": {}}, False), ([], False)])
def test_root_consent_problem(appr, ok):
    assert (L.root_consent_problem(appr) is None) == ok


def test_check_caller_takes_root_only_when_main_allowed_it():
    mod = _real_check_caller()

    def fake_run(argv):
        return SimpleNamespace(returncode=0, stdout=json.dumps(_root_ident()), stderr="")
    with pytest.raises(SystemExit, match="root"):
        mod.check_caller(run=fake_run)
    mod._CALLER.update(checked=None, allow_root=True)
    assert mod.check_caller(run=fake_run).endswith(":root")


@pytest.mark.parametrize("cmd", [["--submit", "--commit=HEAD"], ["--status"], ["--collect"], ["--audit-trail"]])
def test_allow_root_without_the_recorded_yes_refuses_before_any_aws_call(cmd, monkeypatch):
    monkeypatch.setattr(L, "root_consent_problem", lambda appr=None: "no caller_root approval")
    with pytest.raises(SystemExit, match="REFUSE: --allow-root: no caller_root approval"):
        L.main(["screen", "--allow-root"] + cmd)
    assert not L.LOCK.exists()


def test_allow_root_parses_as_a_flag():
    assert L.parse_args(["screen", "--allow-root"])[1] == {"--allow-root": True}
    with pytest.raises(SystemExit):
        L.parse_args(["screen", "--allow-root=yes"])


def test_check_caller_refuses_keys_before_any_call(monkeypatch):
    mod = _real_check_caller()
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")

    def fake_run(argv):
        raise AssertionError("sts was called")
    with pytest.raises(SystemExit, match="AWS_ACCESS_KEY_ID"):
        mod.check_caller(run=fake_run)


def test_aws_and_s3_check_the_caller_first(monkeypatch):
    """The real aws() and s3(): the first subprocess they start is sts get-caller-identity; a root answer stops
    them before the command itself."""
    mod = _real_check_caller()
    started = []

    def fake_subprocess_run(argv, **kw):
        started.append(argv)
        return SimpleNamespace(returncode=0, stdout=json.dumps({"Arn": ROOT_ARN, "Account": ACCT}),
                               stderr="")
    monkeypatch.setattr(mod.subprocess, "run", fake_subprocess_run)
    with pytest.raises(SystemExit, match="root"):
        mod.aws("us-east-1", "ec2", "run-instances", "--dry-run")
    with pytest.raises(SystemExit, match="root"):
        mod.s3("ls", "s3://fr-deploy-" + ACCT + "/e1/fr1/")
    assert [a[1:3] for a in started] == [["sts", "get-caller-identity"]] * 2


# ------------------------------------------------------------------------------------------
# instance type, hard stops, user data
def test_xlarge_only_and_e1b_hard_stops():
    assert L.TYPES == (("g6e.xlarge", 1.861),)
    src = E1B_LAUNCHER.read_text(encoding="utf-8")
    for name in ("PER_RUN_MIN", "KILL_AFTER_S", "STALL_MIN", "BACKSTOP_PAD_MIN", "BOOT_SLACK_MIN", "VOLUME_GB"):
        m = re.search(r"^%s = (\d+)" % name, src, re.M)
        assert m and int(m.group(1)) == getattr(L, name), name
    assert re.search(r"^TICK_S, PUSH_S = 60, 300", src, re.M) and (L.TICK_S, L.PUSH_S) == (60, 300)
    assert L.PROFILE == "fr-e1-runner"
    spec = L.run_spec("screen", 0, "us-east-1", "g6e.xlarge", "ondemand", "subnet-x")
    assert spec["InstanceInitiatedShutdownBehavior"] == "terminate"
    assert spec["IamInstanceProfile"] == {"Name": "fr-e1-runner"}
    assert spec["BlockDeviceMappings"][0]["Ebs"]["DeleteOnTermination"] is True


def test_user_data_renders_fully():
    rids = [J.run_id("judgegate", "count_vowels", 600 + i, 10.0, 100, 10) for i in range(3)]
    ud = L.render("pilot", rids)
    assert not re.findall(r"__[A-Z][A-Z0-9_]*__", ud)
    ud.encode("ascii")
    assert ud.startswith("#!/bin/bash\n") and "shutdown -h +%d" % (180 * 3 + 30) in ud
    assert 'RUNS="%s"' % " ".join(rids) in ud
    assert "timeout --kill-after=120 180m python3 -m uv run --no-config --locked" in ud
    assert "E1B_STATUS_PATH=" in ud            # the job's status variable keeps E1b's name
    assert "job.log" in ud and "result.json" in ud and "cat " not in ud


def test_user_data_body_is_e1bs():
    """Apart from the comment lines and the work directory, the instance script is E1b's."""
    import ast
    tree = ast.parse(E1B_LAUNCHER.read_text(encoding="utf-8"))
    e1b_ud = next(n.value.value for n in tree.body if isinstance(n, ast.Assign)
                  and getattr(n.targets[0], "id", None) == "USER_DATA")

    def body(s):
        return [ln for ln in s.split("\n") if not ln.startswith("# ")]
    assert body(L.USER_DATA) == body(e1b_ud)


# ------------------------------------------------------------------------------------------
# plan, stage-once, budget
def _plan(runs, usd=50.0, h=30.0, stage="screen"):
    return {"gate_file": "experiments/fr1_lrspike/gate.md",
            "stages": {stage: {"runs": runs, "ceiling_usd": usd, "ceiling_gpu_h": h}}}


def test_plan_rows():
    plan = _plan([["judgegate", "count_vowels", 600, 10, 100, 10],
                  {"arm": "judge", "task": "is_prime", "seed": 601, "spike_mult": 1, "spike_start": 0,
                   "spike_len": 0}])
    rows = L.plan_rows(plan, "screen")
    assert rows == [("judgegate", "count_vowels", 600, 10.0, 100, 10), ("judge", "is_prime", 601, 1.0, 0, 0)]
    assert L.plan_ceiling(plan, "screen") == (50.0, 30.0)


@pytest.mark.parametrize("runs", [
    [], [["judgegate", "count_vowels", 300, 10, 100, 10]], [["judgegate", "count_vowels", 620, 10, 100, 10]],
    [["judgegate", "count_vowels", 600, 10, 395, 10]], [["judgegate", "count_vowels", 600, 10, 100]],
    [["judgegate", "count_vowels", 600, 10, 100, 10], ["judgegate", "count_vowels", 600, 10, 100, 10]]])
def test_plan_rows_refuses(runs):
    with pytest.raises(SystemExit):
        L.plan_rows(_plan(runs), "screen")


def test_plan_needs_the_stage_and_a_ceiling():
    with pytest.raises(SystemExit):
        L.plan_rows(_plan([["judgegate", "count_vowels", 600, 10, 100, 10]]), "pilot")
    with pytest.raises(SystemExit):
        L.plan_ceiling(_plan([], usd=0), "screen")


def _rec(stage, iid, n=1):
    return [{"stage": stage, "run_id": "r%d" % i, "instance_id": iid, "instance_type": "g6e.xlarge"}
            for i in range(n)]


def test_stage_once():
    assert L.stage_once_problem("screen", []) is None
    assert "launched before" in L.stage_once_problem("screen", _rec("screen", "i-1"))
    assert "launched before" in L.stage_once_problem("pilot", _rec("pilot", "i-1"))
    assert L.stage_once_problem("pilot", _rec("screen", "i-1")) is None
    assert L.stage_once_problem("main", _rec("main", "i-1")) is None      # main: per-run rule only


def test_max_runs_refused_for_screen_and_pilot():
    for st in ("screen", "pilot"):
        with pytest.raises(SystemExit, match="max-runs"):
            L.parse_args([st, "--max-runs=2"])
    assert L.parse_args(["main", "--max-runs=2"])[1]["--max-runs"] == "2"
    with pytest.raises(SystemExit):
        L.parse_args(["screen", "--plan=x.json", "--submit"])
    with pytest.raises(SystemExit):
        L.parse_args(["screen", "--profile=root"])
    with pytest.raises(SystemExit):
        L.parse_args(["screen", "--submit=yes"])


def test_committed_and_budget():
    recs = _rec("screen", "i-1", 6) + _rec("screen", "i-2", 2) + _rec("pilot", "i-3", 6)
    usd, h = L.committed(recs, "screen", {"i-2": {"hours": 10.0, "final": True}})
    assert abs(h - (6 * L.PLAN_H + 10.0)) < 1e-9 and abs(usd - h * 1.861) < 1e-9
    note = []
    assert L.budget_guard("screen", [None] * 6, [], note, {}, (6 * L.PLAN_H * 1.861 + 0.01, 100.0)) == []
    assert L.budget_guard("screen", [None] * 6, [], [], {}, (6 * L.PLAN_H * 1.861 - 0.01, 100.0))
    assert L.budget_guard("screen", [None] * 6, [], [], {}, (1000.0, 6 * L.PLAN_H - 0.01))


# ------------------------------------------------------------------------------------------
# approvals and the stamp decision
@pytest.mark.parametrize("cell,ok", [
    ('2026-12-20 "yes, run the screen"', True), ('2026-12-20 \u201cyes\u201d', True), ("", False),
    ('2026-12-20 yes', False), ('"yes"', False), ('2026-13-40 "yes"', False), ('2026-12-20 "not yet"', False),
    ('TBD 2026-12-20 "ok"', False), (None, False)])
def test_approval_problem(cell, ok):
    assert (L.approval_problem(cell) is None) == ok


def _ots(digest, tag=bytes.fromhex("83dfe30d2ef90c8e")):
    payload = b"https://alice.btc.calendar.opentimestamps.org"
    return L.OTS_MAGIC + b"\x01\x08" + digest + b"\xf0\x04abcd" + b"\x08" + b"\x00" + tag + bytes([len(payload)]) \
        + payload


def test_ots_problem():
    d = hashlib.sha256(b"gate").digest()
    assert L.ots_problem(_ots(d), d) is None
    assert "another file digest" in L.ots_problem(_ots(d), hashlib.sha256(b"other").digest())
    assert L.ots_problem(_ots(d)[:65], d)
    assert L.ots_problem(_ots(d) + b"\x00", d)
    assert "no pending or Bitcoin" in L.ots_problem(_ots(d, tag=b"\x01" * 8), d)
    assert L.ots_problem(b"not a proof", d)


def test_approvals_problems():
    d = hashlib.sha256(b"gate").digest()
    good = {"stages": {"screen": {"usd": 50.0, "words": '2026-12-20 "yes, the screen at USD 50"'}},
            "stamp": {"kind": "ots", "receipt": "experiments/fr1_lrspike/gate.md.ots"}}
    receipts = {"experiments/fr1_lrspike/gate.md.ots": _ots(d)}
    assert L.approvals_problems(good, "screen", 50.0, d, receipts.get) == []
    assert L.approvals_problems(good, "screen", 60.0, d, receipts.get)            # amount differs from the plan
    assert L.approvals_problems(good, "pilot", 50.0, d, receipts.get)             # no yes for the pilot
    assert L.approvals_problems(good, "screen", 50.0, hashlib.sha256(b"x").digest(), receipts.get)
    assert L.approvals_problems(good, "screen", 50.0, d, {}.get)                  # receipt not committed
    declined = dict(good, stamp={"kind": "declined", "words": '2026-12-20 "no stamp for FR-1"'})
    assert L.approvals_problems(declined, "screen", 50.0, None, {}.get) == []
    assert L.approvals_problems(dict(good, stamp={"kind": "declined", "words": "no"}), "screen", 50.0, d, {}.get)
    assert L.approvals_problems(dict(good, stamp=None), "screen", 50.0, d, receipts.get)
    assert L.approvals_problems([], "screen", 50.0, d, receipts.get)


# ------------------------------------------------------------------------------------------
# E1b identity at a commit (git replaced by a fake blob store)
def _fake_blob(fr1_template_bytes, sha="f" * 40):
    real = L.blob

    def blob(rev, path):
        if rev == sha and path == J.TEMPLATE_PATH:
            return fr1_template_bytes
        if rev == sha:
            return real(L.E1B_COMMIT, path)                      # every other file as at E1b's main commit
        return real(rev, path)
    return blob


def test_e1b_identity_passes_for_this_template(monkeypatch):
    if L.blob(L.E1B_COMMIT, J.E1B_TEMPLATE_PATH) is None:
        pytest.skip("E1b's main commit is not in this clone")
    here = (FR1 / "fr1_job.py").read_bytes().replace(b"\r\n", b"\n")
    monkeypatch.setattr(L, "blob", _fake_blob(here))
    assert L.e1b_identity_problems("f" * 40) == []


@pytest.mark.parametrize("old,new", [
    ("STEPS, GEN, LR, BETA, MAXTOK = 400, 8, 1e-6, 0.02, 256", "STEPS, GEN, LR, BETA, MAXTOK = 400, 8, 1e-6, 0.04, 256"),
    ("PROBE_N, PROBE_EVERY = 16, 5", "PROBE_N, PROBE_EVERY = 16, 6")])
def test_e1b_identity_refuses_an_edited_template(old, new, monkeypatch):
    if L.blob(L.E1B_COMMIT, J.E1B_TEMPLATE_PATH) is None:
        pytest.skip("E1b's main commit is not in this clone")
    here = (FR1 / "fr1_job.py").read_bytes().replace(b"\r\n", b"\n")
    assert here.count(old.encode()) == 1
    monkeypatch.setattr(L, "blob", _fake_blob(here.replace(old.encode(), new.encode())))
    fail = L.e1b_identity_problems("f" * 40)
    assert any("is not E1b's template" in f for f in fail)


def test_template_of_reads_the_uv_string():
    assert L.template_of((FR1 / "fr1_job.py").read_bytes()) == J.UV
    assert L.template_of(b"x = 1\n") is None


# ------------------------------------------------------------------------------------------
# records and the policy check
def test_launch_record_keys():
    prov = {"git_commit": "0" * 40, "package_sha256": "1" * 64, "template_sha256": "2" * 64, "lock_sha256": "3" * 64,
            "gate_sha256": "4" * 64, "job_sha256": "5" * 64}
    rec = L.launch_record("screen", ("judgegate", "count_vowels", 600, 10.0, 100, 10), prov,
                          {"InstanceId": "i-1"}, "us-east-1", "ami-x", "g6e.xlarge", "ondemand", "2026-12-20T00:00:00Z")
    assert tuple(rec) == L.RECORD_KEYS
    assert rec["s3"] == "s3://fr-deploy-" + ACCT + "/e1/fr1/screen/fr1_judgegate_count_vowels_s600_m10_t100_k10"
    assert (rec["spike_mult"], rec["spike_start"], rec["spike_len"]) == (10.0, 100, 10)


def test_policy_allows():
    arn = "arn:aws:s3:::fr-deploy-" + ACCT + "/e1/fr1/screen/x/job.py"
    allow = {"Statement": [{"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
                            "Resource": "arn:aws:s3:::fr-deploy-" + ACCT + "/e1/*"}]}
    deny = {"Statement": {"Effect": "Deny", "Action": "s3:*",
                          "Resource": "arn:aws:s3:::fr-deploy-" + ACCT + "/e1/fr1/*"}}
    assert L.policy_allows([allow], "s3:GetObject", arn)
    assert not L.policy_allows([allow, deny], "s3:GetObject", arn)
    assert not L.policy_allows([allow], "s3:DeleteObject", arn)


# ------------------------------------------------------------------------------------------
# the dry run and the submit refusals, end to end without AWS
def test_dry_run_makes_no_aws_call(tmp_path, capsys):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(_plan([["judgegate", "count_vowels", 600, 10, 100, 10],
                                      ["judgegate", "count_vowels", 601, 1, 0, 0]])), encoding="ascii")
    assert L.main(["screen", "--plan=%s" % plan]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN: nothing uploaded or launched, no AWS call" in out
    assert "s3://fr-deploy-" + ACCT + "/e1/fr1/screen/fr1_judgegate_count_vowels_s600_m10_t100_k10" in out
    assert "--submit would REFUSE: --plan: a draft plan file is a dry run only" in out
    assert "caller profile: fr-launcher" in out
    assert not (tmp_path / "launches.json").exists() and not (tmp_path / "launch.lock").exists()


def test_submit_without_a_committed_plan_refuses(tmp_path):
    rc = L.resolve("HEAD")
    if rc is None:
        pytest.skip("no git repository")
    if L.blob(rc, L.PLAN_PATH) is not None:
        pytest.skip("a plan is committed at HEAD")
    with pytest.raises(SystemExit, match="REFUSE"):
        L.main(["screen", "--submit"])
    assert not (tmp_path / "launch.lock").exists()           # the lock is released on the refusal
    assert not (tmp_path / "launches.json").exists()


# ------------------------------------------------------------------------------------------
# added 2026-12-11 (review): hours source, capacity misses, ClientToken
def test_hours_sources_end_bound_and_first_entry_kept():
    recs = [{"instance_id": "i-end"}, {"instance_id": "i-bound"}, {"instance_id": "i-run"}, {"instance_id": "i-old"},
            {"instance_id": "i-kept"}]
    info = {"i-end": {"state": "terminated", "end": "t"}, "i-bound": {"state": "gone", "end": None},
            "i-run": {"state": "running", "end": None}, "i-old": {"state": "gone", "end": None},
            "i-kept": {"state": "terminated", "end": "t"}}
    before = {"i-bound": {"hours": 1.3, "final": False}, "i-old": {"hours": 1.4, "final": True}}
    merged = {"i-end": {"hours": 1.4, "final": True}, "i-bound": {"hours": 3.75, "final": True},
              "i-run": {"hours": 0.5, "final": False}, "i-old": {"hours": 1.4, "final": True},
              "i-kept": {"hours": 1.2, "final": True}}
    old = {"i-kept": {"source": "end", "hours": 1.2}}
    out = L.hours_sources(recs, info, before, merged, old)
    assert out["i-end"] == {"source": "end", "hours": 1.4}
    assert out["i-bound"] == {"source": "bound", "hours": 3.75, "lower_hours": 1.3}
    assert "i-run" not in out and out["i-old"]["source"] == "unknown" and out["i-kept"] is old["i-kept"]


def test_late_poll_keeps_e1bs_bound_and_marks_it(tmp_path):
    """An instance that ran 1.4 h, polled running at 1.3 h, then first seen gone 4.4 h after launch: E1b's rule
    records 3.75 h final; the source file says "bound" with 1.3 h below it, so screen_gate cannot take 3.75 h as
    measured."""
    from datetime import datetime, timedelta, timezone
    t0 = datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc)
    recs = [{"instance_id": "i-1", "submitted_utc": "2026-12-20T00:00:00Z"}]
    run = L.measure_hours(recs, {"i-1": {"state": "running", "launch": t0, "end": None}}, {},
                          now=t0 + timedelta(hours=1.3))
    assert run["i-1"] == {"hours": 1.3, "final": False}
    gone = {"i-1": {"state": "gone", "launch": None, "end": None}}
    fin = L.measure_hours(recs, gone, run, now=t0 + timedelta(hours=4.4))
    assert fin["i-1"] == {"hours": 3.75, "final": True}
    src = L.hours_sources(recs, gone, run, fin, {})
    assert src["i-1"] == {"source": "bound", "hours": 3.75, "lower_hours": 1.3}


def test_client_token_is_per_attempt_and_fits():
    a = L.client_token("fr1|c|screen|r1", "us-east-1", "subnet-a")
    assert a == L.client_token("fr1|c|screen|r1", "us-east-1", "subnet-a") and len(a) == 64
    assert a != L.client_token("fr1|c|screen|r1", "us-east-1", "subnet-b")
    assert a != L.client_token("fr1|c|screen|r2", "us-east-1", "subnet-a")
    spec = L.run_spec("screen", 0, "us-east-1", "g6e.xlarge", "ondemand", "subnet-a", a)
    assert spec["ClientToken"] == a
    assert "ClientToken" not in L.run_spec("screen", 0, "us-east-1", "g6e.xlarge", "ondemand", "subnet-a")


def test_submit_keeps_going_after_a_capacity_miss(tmp_path, monkeypatch, capsys):
    rows = [("judgegate", "count_vowels", 600, m, 100, 10) for m in (5.0, 15.0, 45.0)]
    baked = {}
    for r in rows:
        rid = L.rid_of(r)
        d = tmp_path / rid
        d.mkdir()
        (d / "job.py").write_text("x", encoding="ascii")
        (d / "job.py.lock").write_text("x", encoding="ascii")
        baked[rid] = (d / "job.py", {"git_commit": "c" * 40, "package_sha256": "p", "template_sha256": "t",
                                     "lock_sha256": "l", "gate_sha256": "g", "job_sha256": "j"})
    tokens, n = [], {"i": 0}

    def fake_aws(region, *args):
        assert args[:2] == ("ec2", "run-instances") and "--dry-run" not in args
        spec = json.loads(Path(args[args.index("--cli-input-json") + 1][len("file://"):]).read_text(encoding="ascii"))
        tokens.append(spec["ClientToken"])
        if "m15" in spec_rid[0]:
            raise RuntimeError("aws ec2 run-instances failed: An error occurred (InsufficientInstanceCapacity) when "
                               "calling the RunInstances operation: none")
        n["i"] += 1
        return {"Instances": [{"InstanceId": "i-%d" % n["i"], "Placement": {"AvailabilityZone": region + "a"}}]}
    spec_rid = [None]
    real_render = L.render

    def render(stage, rids, **kw):
        spec_rid[0] = rids[0]
        return real_render(stage, rids, **kw)
    monkeypatch.setattr(L, "aws", fake_aws)
    monkeypatch.setattr(L, "s3", lambda *a: (0, "", ""))
    monkeypatch.setattr(L, "render", render)
    assert L.submit("screen", [[r] for r in rows], baked, ["us-east-1", "us-east-2"], "ondemand", {},
                    (21.0, 10.8)) == 0
    recs = json.loads((tmp_path / "launches.json").read_text(encoding="ascii"))
    assert [r["spike_mult"] for r in recs] == [5.0, 45.0]
    out = capsys.readouterr().out
    assert "NOT LAUNCHED batch 1" in out and "trying the next batch" in out and "2 of 3 batches launched" in out
    assert len(set(tokens)) == len(tokens)              # one token per attempt (batch x region x subnet)


def test_submit_stops_on_the_ceiling(tmp_path, monkeypatch, capsys):
    rows = [("judgegate", "count_vowels", 600, m, 100, 10) for m in (5.0, 15.0)]
    baked = {L.rid_of(r): (tmp_path / "job.py", {"git_commit": "c" * 40}) for r in rows}
    monkeypatch.setattr(L, "s3", lambda *a: (0, "", ""))
    assert L.submit("screen", [[r] for r in rows], baked, ["us-east-1"], "ondemand", {}, (2.0, 10.8)) == 0
    out = capsys.readouterr().out
    assert "NOT LAUNCHED batch 0" in out and "stopping here" in out and not (tmp_path / "launches.json").exists()

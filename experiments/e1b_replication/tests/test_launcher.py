"""Contract 6 and 9.3: the launcher copy with a fake aws. ASCII only.

--plan and the dry run at a synthetic commit; root refused with an empty caller_root; the D15 refusal; the
neutrality refusals; collect with fake S3 objects including probe_pa.npz; outputs redact the account id. The frozen
clone checks that a dry run at the freeze commit leaves exactly the D15 refusal, and, once caller_root is filled in
that clone, that a smoke leg submits against the fake.
"""
import json
import re
from datetime import datetime, timezone

import pytest

from conftest import (FAKE_ACCOUNT, FAKE_BUCKET, LANE, ROOT_ARN, calls, fake_env, git, run_launcher, write)

ACCT = re.compile(r"\d{12}")


def _no_account(out):
    assert FAKE_ACCOUNT not in out, "the account id was printed"
    assert not re.search(r"fr-deploy-\d{12}", out)


def test_plan_makes_no_aws_call_and_no_bake(clone, tmp_path):
    env = fake_env(tmp_path / "state")
    rc, out = run_launcher(clone, ["main", "--plan"], env)
    assert rc == 0, out
    assert "294 registered run(s), 294 to launch in 25 instance(s) of up to 12" in out
    assert "seeds 1300-1348" in out and "riders: logv2,hq,pa" in out
    assert "PLAN: nothing baked" in out and "e1brep_judgegate_second_largest_s1348" in out
    assert calls(tmp_path / "state") == []
    _no_account(out)
    rc, out = run_launcher(clone, ["smoke_b", "--plan"], env)
    assert rc == 0 and "1 to launch in 1 instance(s)" in out
    assert "e1brep_judge_count_vowels_s1399_leg_b" in out and "types g6e.xlarge" in out
    assert calls(tmp_path / "state") == []


def test_dry_run_at_a_synthetic_commit(clone, tmp_path):
    state = tmp_path / "state"
    env = fake_env(state)
    rc, out = run_launcher(clone, ["smoke_a", "--commit=" + clone.commit], env)
    assert rc == 0, out
    assert "baked 1 job(s) from %s" % clone.commit[:12] in out
    assert "DRY RUN: nothing uploaded or launched" in out
    would = [ln for ln in out.splitlines() if "--submit would REFUSE" in ln]
    assert any("DRAFT line" in w for w in would), would
    assert any("REGISTERED.json is not committed" in w for w in would), would
    assert any("D15" in w for w in would), would
    cmds = [c[:2] for c in calls(state)]
    assert ["sts", "get-caller-identity"] in cmds and ["iam", "get-instance-profile"] in cmds
    assert not any(c[:2] == ["ec2", "run-instances"] or (c[:2] == ["s3", "cp"] and not c[2].startswith("s3://"))
                   for c in calls(state))
    assert "fr-deploy-<acct>" in out
    _no_account(out)
    assert not clone.path("runs/e1b_repl/launches.json").exists()


def test_root_caller_refused_in_a_dry_run(clone, tmp_path):
    env = fake_env(tmp_path / "state", arn=ROOT_ARN)
    rc, out = run_launcher(clone, ["smoke_a", "--commit=" + clone.commit], env)
    assert rc == 0, out
    assert "read-only AWS checks not run: REFUSE: the caller is the account root user" in out
    _no_account(out)


def test_allow_root_refused_with_an_empty_caller_root(clone, tmp_path):
    state = tmp_path / "state"
    env = fake_env(state, arn=ROOT_ARN)
    rc, out = run_launcher(clone, ["smoke_a", "--submit", "--allow-root", "--commit=" + clone.commit], env)
    assert rc != 0 and "REFUSE: --allow-root" in out, out
    assert calls(state) == []
    _no_account(out)


def test_submit_refused_by_d15_and_the_freeze(clone, tmp_path):
    state = tmp_path / "state"
    env = fake_env(state)
    rc, out = run_launcher(clone, ["smoke_a", "--submit", "--commit=" + clone.commit], env)
    assert rc != 0, out
    assert "REFUSE: D15" in out and "REFUSE: PRESPEC.md at HEAD still holds a DRAFT line" in out
    assert not any(c[:2] == ["ec2", "run-instances"] for c in calls(state))
    assert not clone.path("runs/e1b_repl/launches.json").exists()
    _no_account(out)


def test_submit_needs_commit(clone, tmp_path):
    rc, out = run_launcher(clone, ["smoke_a", "--submit"], fake_env(tmp_path / "state"))
    assert rc != 0 and "--commit is required with --submit" in out


# ------------------------------------------------------------------------------------------
# contract 6's submit rules, in-process
def _L():
    import launch_repl_aws as L
    return L


FILLED = {"words": "2026-12-20 \"yes, launch as root for these stages\"", "note": "synthetic"}
AFTER = datetime(2027, 2, 1, tzinfo=timezone.utc)
BEFORE = datetime(2026, 12, 20, tzinfo=timezone.utc)


def _appr(clone, **cells):
    a = json.loads(clone.path(LANE + "/approvals.json").read_text(encoding="ascii"))
    a.update(cells)
    return a


def test_d15_rule(clone):
    L = _L()
    assert any("D15" in f for f in L.submit_rules("smoke_a", None, _appr(clone), now=BEFORE))
    assert L.submit_rules("smoke_a", None, _appr(clone, caller_root=FILLED), now=BEFORE) == []
    assert L.submit_rules("smoke_a", None, _appr(clone), now=AFTER) == []


# Version 2 (review fix B3): a verdict passes only through rider_bundle.neutrality_problems, so each nv below names
# the gate's pin and the registered riders/PRESPEC.md, injected as GATE (no git read); and section 6's ratio rule
# needs b_over_a_hours (1.2 here). test_launcher_v2.py holds the version 2 cases.
GATE = {"gate_pin": "c" * 64, "gate_at_commit": "c" * 64, "riders_prespec_sha256": "d" * 64}
SIGNED = {"b_over_a_hours": 1.2, "gate_sha256": "c" * 64, "riders_prespec_sha256": "d" * 64}


@pytest.mark.parametrize("nv,why", [
    (None, "no readable"),
    (dict(SIGNED, verdict="FAIL", riders_healthy=True, bundle_sha256="a" * 64), "not PASS"),
    (dict(SIGNED, verdict="NO VERDICT", riders_healthy=True, bundle_sha256="a" * 64), "not PASS"),
    (dict(SIGNED, verdict="PASS", riders_healthy=False, bundle_sha256="a" * 64), "riders_healthy is not true"),
    (dict(SIGNED, verdict="PASS", riders_healthy=True, bundle_sha256="b" * 64), "bundle_sha256 is not this launch's"),
])
@pytest.mark.parametrize("stage", ["main", "main_replace"])
def test_neutrality_refusals(clone, nv, why, stage):
    L = _L()
    fail = L.submit_rules(stage, "a" * 64, _appr(clone), now=AFTER, neutrality=nv if nv is not None else "absent",
                          riders=GATE)
    assert any(why in f for f in fail), fail
    both = _appr(clone, neutrality_override=FILLED, hours_ratio_override=FILLED)
    ok = L.submit_rules(stage, "a" * 64, both, now=AFTER, neutrality=nv if nv is not None else "absent", riders=GATE)
    assert ok == []
    ok = L.submit_rules(stage, "a" * 64, _appr(clone, neutrality_override=FILLED), now=AFTER,
                        neutrality=nv if nv is not None else "absent", riders=GATE)
    assert ok == [] if nv is not None else (len(ok) == 1 and "b_over_a_hours" in ok[0]), ok


def test_neutrality_pass_and_smoke_untouched(clone):
    L = _L()
    nv = dict(SIGNED, verdict="PASS", riders_healthy=True, bundle_sha256="a" * 64)
    assert L.submit_rules("main", "a" * 64, _appr(clone), now=AFTER, neutrality=nv, riders=GATE) == []
    assert L.submit_rules("smoke_b", "a" * 64, _appr(clone), now=AFTER, neutrality="absent") == []


def test_redact(clone):
    L = _L()
    s = L.redact("arn:aws:iam::%s:user/x and s3://%s/e1/x and %s" % (FAKE_ACCOUNT, FAKE_BUCKET, FAKE_ACCOUNT))
    assert not ACCT.search(s) and "fr-deploy-<acct>" in s and "arn:aws:iam::<acct>:user/x" in s


# ------------------------------------------------------------------------------------------
# collect with fake S3 objects (contract 3.4, 3.5)
def _collect_setup(clone, state, rids, probe_for, final=True, ended=True):
    import e1b_repl_job as J
    recs = []
    for i, rid in enumerate(rids):
        recs.append({"stage": "main", "run_id": rid, "arm": "judge", "task": "count_vowels", "seed": 1300 + i,
                     "instance_id": "i-fakecol0001", "region": "us-east-1", "instance_type": "g6e.xlarge",
                     "submitted_utc": "2026-12-18T10:00:00Z",
                     "s3": "s3://%s/e1/e1b_repl/main/%s" % (FAKE_BUCKET, rid)})
        base = state / "s3" / FAKE_BUCKET / "e1" / "e1b_repl" / "main" / rid
        write(base / "status.json", json.dumps({"run_id": rid, "step": 399, "rc": 0 if final else None,
                                                "ts": "2026-12-18T11:00:00Z"}))
        write(base / "result.json", json.dumps({"synthetic_fixture": True, "run_id": rid}))
        write(base / "job.log", "synthetic job log %s\n" % rid)
        write(base / "boot.log", "synthetic boot log\n")
        if rid in probe_for:
            write(base / "probe_pa.npz", b"PK\x03\x04synthetic npz bytes")
    write(clone.path("runs/e1b_repl/launches.json"), json.dumps(recs, indent=1))
    cfg = {"states": {"i-fakecol0001": "terminated" if ended else "running"}}
    if ended:
        cfg["ended"] = {"i-fakecol0001": "2026-12-18 12:30:00"}
    write(state / "config.json", json.dumps(cfg))
    assert J.run_id("judge", "count_vowels", 1300, "main") == rids[0]


@pytest.fixture
def clean_runs(clone):
    import shutil
    shutil.rmtree(clone.path("runs"), ignore_errors=True)
    yield
    shutil.rmtree(clone.path("runs"), ignore_errors=True)
    assert git(clone.root, "status", "--porcelain") == ""


RIDS = ["e1brep_judge_count_vowels_s1300", "e1brep_judge_count_vowels_s1301"]


def test_collect_refuses_until_final(clone, tmp_path, clean_runs):
    state = tmp_path / "state"
    env = fake_env(state)
    _collect_setup(clone, state, RIDS, {RIDS[0]}, final=False, ended=False)
    rc, out = run_launcher(clone, ["main", "--collect"], env)
    assert rc != 0 and "have no final rc yet" in out, out
    assert not clone.path("runs/e1b_repl/main").exists()
    _no_account(out)


def test_collect_with_probe_pa(clone, tmp_path, clean_runs):
    state = tmp_path / "state"
    env = fake_env(state)
    _collect_setup(clone, state, RIDS, {RIDS[0]})
    rc, out = run_launcher(clone, ["main", "--collect"], env)
    assert rc == 0, out
    sdir = clone.path("runs/e1b_repl/main")
    for rid in RIDS:
        assert (sdir / (rid + ".json")).is_file() and (sdir / "logs" / (rid + ".log")).is_file()
        st = json.loads((sdir / "status" / (rid + ".json")).read_text(encoding="utf-8"))
        assert st["s3_probe_pa"] == ("present" if rid == RIDS[0] else "absent")
    assert (sdir / "riders" / (RIDS[0] + ".probe_pa.npz")).read_bytes() == b"PK\x03\x04synthetic npz bytes"
    assert not (sdir / "riders" / (RIDS[1] + ".probe_pa.npz")).exists()
    names = [ln.split("  ", 1)[1] for ln in (sdir / "MANIFEST.sha256").read_text(encoding="ascii").splitlines()]
    assert names == sorted(names)
    assert set(names) == {RIDS[0] + ".json", RIDS[1] + ".json", "logs/%s.log" % RIDS[0], "logs/%s.log" % RIDS[1],
                          "status/%s.json" % RIDS[0], "status/%s.json" % RIDS[1],
                          "riders/%s.probe_pa.npz" % RIDS[0]}
    assert "synthetic job log" not in out and "rc=0" in out
    _no_account(out)


def test_collect_copies_nothing_of_a_failed_download(clone, tmp_path, clean_runs):
    state = tmp_path / "state"
    env = fake_env(state)
    _collect_setup(clone, state, RIDS, {RIDS[0], RIDS[1]})
    cfg = json.loads((state / "config.json").read_text())
    cfg["fail_cp"] = ["s3://%s/e1/e1b_repl/main/%s/probe_pa.npz" % (FAKE_BUCKET, RIDS[1])]
    write(state / "config.json", json.dumps(cfg))
    rc, out = run_launcher(clone, ["main", "--collect"], env)
    assert rc == 1, out
    sdir = clone.path("runs/e1b_repl/main")
    assert (sdir / (RIDS[0] + ".json")).is_file()
    assert not any(RIDS[1] in p.name for p in sdir.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256")
    assert RIDS[1] not in (sdir / "MANIFEST.sha256").read_text(encoding="ascii")
    assert "nothing copied" in out
    _no_account(out)


# ------------------------------------------------------------------------------------------
# the frozen clone (contract 8): every guard passes but D15; then a submit against the fake once caller_root is filled
def test_frozen_dry_run_leaves_only_d15(frozen_clone, tmp_path):
    state = tmp_path / "state"
    env = fake_env(state)
    rc, out = run_launcher(frozen_clone, ["smoke_a", "--commit=" + frozen_clone.frozen], env)
    assert rc == 0, out
    would = [ln for ln in out.splitlines() if "--submit would REFUSE" in ln]
    assert len(would) == 1 and "D15" in would[0], "\n".join(would) or out
    assert "diffcheck: the three copies" in out and "receipt experiments/e1b_replication/PRESPEC.md.ots" in out
    assert "receipt experiments/e1b_replication/riders/PRESPEC.md.ots" in out      # contract 8 step 5, version 2
    _no_account(out)


def test_frozen_submit_smoke_leg_after_caller_root(frozen_clone, tmp_path):
    c = frozen_clone
    p = c.path(LANE + "/approvals.json")
    a = json.loads(p.read_text(encoding="ascii"))
    a["caller_root"]["words"] = "2026-12-20 \"yes (synthetic, test clone only)\""
    write(p, json.dumps(a, indent=1) + "\n")
    c.commit_all("synthetic caller_root yes")
    state = tmp_path / "state"
    env = fake_env(state)
    rc, out = run_launcher(c, ["smoke_a", "--commit=" + c.frozen], env)
    assert rc == 0 and "--submit would REFUSE" not in out, out
    rc, out = run_launcher(c, ["smoke_a", "--submit", "--commit=" + c.frozen], env)
    assert rc == 0, out
    recs = json.loads(c.path("runs/e1b_repl/launches.json").read_text(encoding="utf-8"))
    assert len(recs) == 1
    r = recs[0]
    assert r["run_id"] == "e1brep_judge_count_vowels_s1399_leg_a" and r["git_commit"] == c.frozen
    assert r["rider_components"] == [] and r["rider_bundle_sha256"] is None
    assert r["instance_type"] == "g6e.xlarge"
    inst = json.loads((state / "instances.json").read_text())
    (iid, spec), = inst.items()
    tags = json.dumps(spec["spec"])
    assert "fr-e1brep-smoke_a-0" in tags and "flight-recorder-e1b-repl" in tags
    ud = (state / "userdata" / (iid + ".sh")).read_text(encoding="utf-8")
    assert '[ -f "$W/run/probe_pa.npz" ] && put "$W/run/probe_pa.npz" "$B/probe_pa.npz"' in ud
    key = state / "s3" / FAKE_BUCKET / "e1" / "e1b_repl" / "smoke_a" / r["run_id"] / "job.py"
    assert key.is_file()
    _no_account(out)
    rc, out = run_launcher(c, ["smoke_a", "--submit", "--commit=" + c.frozen], env)
    assert rc == 0 and "NOTHING TO LAUNCH" in out

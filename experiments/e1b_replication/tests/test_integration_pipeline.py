"""Integration tests 9.5(c), (e), (f) and (h) of experiments/PAID_BUILD_1218_CONTRACT.md: the replication pipeline
end to end on fakes, in one scratch clone. ASCII only. Slow: three stub runs of E1b's job (E1b's real oracle runs in a
subprocess per completion).

THE CHAIN, in one module fixture (every step on a path the production code accepts; no check is patched)
  1. A scratch clone (Lane R's make_clone: `git clone --shared --no-checkout` of the repository into a temp folder,
     HEAD's paths checked out there, the lanes' files copied in). Added in the clone: Lane D's gate and analysis files
     (riders/neutrality_gate.py, analyze_hq.py, check_prompts.py, probe/check_pairs.py), which make_clone leaves
     out, and Lane D's SYNTHETIC prompts and pairs (stub_job.synthetic_hq_prompts(False), synthetic_pa_pairs(False))
     in place of the repository's two data files.
  2. The freeze, simulated (contract 8): check_prompts.py and check_pairs.py on those files, riders/PRESPEC.md with
     its DRAFT line removed and a pins block of its section 8 files filled from the clone, then Lane R's freeze():
     PRESPEC.md without its DRAFT line and with its pins filled from the clone's LF bytes, PRESPEC.sha256, commit F,
     a well-formed receipt and REGISTERED.json at HEAD.
  3. --plan for the three smoke legs and main; a dry run at F that leaves exactly the D15 refusal; caller_root filled
     in the clone's approvals.json with synthetic words (test clone only) and committed; a dry run with no refusal.
  4. --submit of smoke_a, smoke_b2 (the rider leg as run again; DEVIATIONS.md) and smoke_c at F against the fake aws
     (tests/fake_aws.py first on PATH, account
     000000000000). Each leg's job.py is taken from the fake S3.
  5. The three uploaded jobs run on Lane D's stub harness (riders/testing/stub_job.run_job_with_stubs): A and C for
     12 steps, B for 26 (its P-a file then has P = 2).
  6. What an instance would leave in S3 is put there from those runs (result.json, job.log, boot.log, B's
     probe_pa.npz, and status.json with the job's last step and the run's rc, as the user data's set_status writes
     it); the fake instances end after 0.5, 0.6 and 0.5 h. --status and --collect for each leg.
  7. The neutrality gate as registered (production mode, the clone's runs/e1b_repl), with the gate's own SHA-256 and
     the registered freeze in its verdict; a main --submit that section 6 refuses on that verdict alone (its B to A
     hours ratio, 1.2, meets version 2's rule); then the ceilings and version 2's worst-case line (contract 4.6) with
     the real records: a fourth smoke leg refused by the ceiling, the main queue at plan allowed by both.
  8. 400-step SYNTHETIC legs built from the collected ones (fixture mode, outside runs/). They carry the collected
     legs' instance hours, so b_over_a_hours is a number (version 2 of 9.5(h)). Section 6 at a main --submit
     (submit_rules at the freeze commit, reading the gate's pin and REGISTERED.json from git): a PASS at ratio 1.2
     goes through; a PASS whose B ran 1.31 times A's hours is refused until hours_ratio_override is filled, and
     filling neutrality_override alone doesn't lift that rule; a rider error in B is refused; the fixture gate's own
     file is refused as a fixture's.
  9. Version 2 of 9.5(h), contract 4.7 case (b), after the chain (module fixture inflight): the clone's
     neutrality_override cell filled with synthetic words, then one main --submit of six runs against a fake EC2
     whose RunInstances starts the instance and then times out, twice, and whose ClientToken lookup fails. It stops
     nonzero with an IN FLIGHT note in launch.lock and no record. The next --submit is refused by the lock; with the
     lock deleted by hand, by the tag scan, which names the unrecorded instance. Then the note's own steps settle it:
     its describe lines find the instance by token, the batch's records are added from a bake at the same commit
     (each job_sha256 equals the job.py the stopped submit uploaded), and the next dry run has no refusal.
 10. (The analysis half of 9.5(f), analyze_repl.py then riders/analyze_hq.py in fixture mode, is in
     test_integration_analysis.py, so it doesn't wait on the stub runs. 9.5(f) on synthetic records, ceilings and
     worst-case line both, is in test_integration_ceilings.py.)
Steps 1 to 8 are snapshotted in the world fixture (launches.json, instance_hours.json, the S3 mirror and the lock as
they were), so step 9's records and uploads can't change what the earlier tests check, whatever their order.
Commits happen only in the scratch clone; the repository is only read (its git objects and working-tree files). No
file under the repository's runs/ is read. No real AWS, no network, no download.

CHOICE: the 1.31 case gives leg B 0.655 h against leg A's 0.5 h in the synthetic hours file, and nothing else
changes. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE: the fixture gate's verdicts go to submit_rules without their synthetic_fixture key and with the two fields only
the registered gate fills (riders_prespec_sha256 and freeze_commit, from REGISTERED.json at HEAD), so each is the
verdict the registered gate would write on those legs; the file as the fixture gate wrote it is checked too, and
refused. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE: the in-flight case runs on main with --max-runs=6 (one batch, one seed, so six bakes per launcher call), and
reaches RunInstances through the neutrality_override cell, since the stub legs are too short for a PASS; the
hours_ratio_override cell is filled too only when the registered gate wrote no ratio. DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
"""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import FAKE_ACCOUNT, FAKE_BUCKET, LANE, REPO, calls, fake_env, freeze, git, lf_sha, make_clone, \
    run_launcher, write

TESTING = REPO / LANE / "riders" / "testing"
if not (TESTING / "stub_job.py").is_file() or importlib.util.find_spec("torch") is None:
    pytest.skip("Lane D's stub harness or torch is absent", allow_module_level=True)

E1B_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"
EXTRA = ["riders/neutrality_gate.py", "riders/analyze_hq.py", "riders/check_prompts.py", "probe/check_pairs.py"]
LEGS = {"smoke_a": "e1brep_judge_count_vowels_s1399_leg_a", "smoke_b2": "e1brep_judge_count_vowels_s1399_leg_b2",
        "smoke_c": "e1brep_judge_count_vowels_s1399_leg_c"}
STEPS = {"smoke_a": 12, "smoke_b2": 26, "smoke_c": 12}
ENDED = {"smoke_a": "2026-12-20 00:30:00", "smoke_b2": "2026-12-20 00:36:00", "smoke_c": "2026-12-20 00:30:00"}
LAUNCHED = "2026-12-20T00:00:00+00:00"
YES = '2026-12-20 "yes (synthetic words, test clone only)"'
RIDERS_PINS = ["experiments/fr_logging_v2/callback_draft.py", "experiments/fr_logging_v2/grpo_stats.py",
               "experiments/fr_logging_v2/trl_facts.py", LANE + "/riders/host.py", LANE + "/riders/hq.py",
               LANE + "/probe/pa.py", LANE + "/riders/hq_prompts.json", LANE + "/probe/pa_pairs.json",
               LANE + "/riders/rider_bundle.py", LANE + "/riders/neutrality_gate.py", LANE + "/riders/analyze_hq.py",
               LANE + "/riders/check_prompts.py", LANE + "/probe/check_pairs.py"]
TIMER = ("reward_fn_s", "judge_s", "judge_s_j05", "judge_s_j15", "oracle_s", "oracle_s_strict", "oracle_s_lenient",
         "reward_other_s", "judge_calls", "oracle_calls", "timing_nested_calls", "step_wall_s")
HQ = ("hq_strict", "hq_n", "hq_sem", "hq_gen_s", "hq_oracle_s")
RIDER_KEYS = {"components", "bundle_sha256", "facts", "enabled", "errors", "n_errors", "callback_order",
              "hq_prompts_sha256", "hq_points", "hq_t400", "hq_texts", "hq_tokenize", "pa", "tap", "tap_advantages",
              "merged"}
GATE = LANE + "/riders/neutrality_gate.py"
SLOW_B_HOURS = 0.655              # leg B at 1.31 times leg A's 0.5 h (see the CHOICE line above)
NEUTRALITY = "runs/e1b_repl/neutrality_b2.json"
INFLIGHT = ["main", "--submit", "--max-runs=6"]
DRY_MAIN = ["main", "--max-runs=6"]
PROJECT_TAG = "flight-recorder-e1b-repl"


def _load(name, path):
    spec = importlib.util.spec_from_file_location("integ_" + name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SJ = _load("stub_job", TESTING / "stub_job.py")


def _no_account(out):
    assert FAKE_ACCOUNT not in out, "the account id was printed"
    assert not re.search(r"fr-deploy-\d{12}", out)


def _py(c, rel, args, env=None, timeout=1800):
    """A script of the clone in a subprocess, as `python -B <script>` from the clone's root."""
    e = dict(env or os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-B", str(c.path(rel))] + list(args), cwd=str(c.root), env=e,
                       capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def _snippet(c, code, env=None, timeout=900):
    """Python code run from the clone's root with the clone's experiments and lane folders first on sys.path (so the
    clone's modules are the ones imported). Prints JSON on its last line."""
    pre = ("import sys, json\nsys.dont_write_bytecode = True\nsys.path[:0] = [%r, %r]\n"
           % (str(c.path("experiments")), str(c.path(LANE))))
    e = dict(env or os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-B", "-c", pre + code], cwd=str(c.root), env=e, capture_output=True,
                       text=True, timeout=timeout)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def _s3dir(state, rec):
    assert rec["s3"].startswith("s3://")
    return Path(state) / "s3" / rec["s3"][5:]


def _fp(r, upto):
    return [x for x in r["fingerprints"] if x["where"] != "after_train_end" and x["step"] <= upto
            and not (x["where"] == "step_top" and x["step"] >= upto)]


def _strip_time(h):
    return {k: v for k, v in h.items() if k != "step_time"}


def _freeze_riders_prespec(c):
    """Contract 8 step 2 for riders/PRESPEC.md, as its own section 8 says the main session does it: the DRAFT line
    removed and its pins filled, LF SHA-256 from the clone. No launcher check makes this step happen (finding I-1,
    test_integration_freeze.py): the main session must remember it at the real freeze. Takes both forms the file may
    have: the placeholder line "(pins block: filled at freeze)", replaced by a ```pins block of the section 8 files,
    or a pins block whose '<sha256>  <path>' lines (any digest, or TO-FILL) are each set to the clone's LF SHA-256."""
    p = c.path(LANE + "/riders/PRESPEC.md")
    text = p.read_bytes().decode("ascii")
    assert text.startswith("DRAFT")
    text = text.split("\n", 1)[1].lstrip("\n")
    if "(pins block: filled at freeze)" in text:
        assert text.count("(pins block: filled at freeze)") == 1
        block = "```pins\n%s```" % "".join("%s  %s\n" % (lf_sha(c.path(rel).read_bytes()), rel) for rel in RIDERS_PINS)
        text = text.replace("(pins block: filled at freeze)", block)
    else:
        text, n = re.subn(r"^(?:[0-9a-f]{64}|TO-FILL)  (\S+)$",
                          lambda m: "%s  %s" % (lf_sha(c.path(m.group(1)).read_bytes()), m.group(1)), text, flags=re.M)
        assert n >= 1, "riders/PRESPEC.md has neither the placeholder line nor a pins block"
    assert not re.search(r"\bDRAFT\b", text)
    write(p, text)


def _expected_e1b_job(c, rec, stage):
    """E1b's template (git blob at E1b's package commit, read in the clone) rendered with this record's
    substitutions; the package archived independently here with E1b's settings."""
    e1b = subprocess.run(["git", "-C", str(c.root), "cat-file", "blob", "%s:scripts/e1b_job.py" % E1B_COMMIT],
                         capture_output=True, check=True).stdout.decode("ascii")
    i = e1b.index("\nUV = r'''") + len("\nUV = r'''")
    uv = e1b[i:e1b.index("\n'''\n", i) + 1]
    tar = subprocess.run(["git", "-C", str(c.root), "-c", "core.autocrlf=false", "-c", "core.eol=lf", "-c",
                          "tar.umask=0002", "archive", "--format=tar", E1B_COMMIT, "flightrecorder/"],
                         capture_output=True, check=True).stdout
    assert hashlib.sha256(tar).hexdigest() == rec["package_sha256"]
    import base64
    import gzip
    subs = {"__PKG_B64__": base64.b64encode(gzip.compress(tar, compresslevel=9, mtime=0)).decode("ascii"),
            "__ARM__": rec["arm"], "__TASK__": rec["task"], "__SEED__": str(rec["seed"]), "__STAGE__": stage,
            "__RUN_ID__": rec["run_id"], "__GIT_COMMIT__": rec["git_commit"],
            "__PACKAGE_SHA256__": rec["package_sha256"], "__TEMPLATE_SHA256__": rec["template_sha256"],
            "__LOCK_SHA256__": rec["lock_sha256"], "__GATE_SHA256__": rec["gate_sha256"]}
    for k, v in subs.items():
        assert uv.count(k) == 1, k
        uv = uv.replace(k, v)
    return uv


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("integ_repl")
    W = {"base": base, "out": {}}
    c = make_clone(base / "repo")
    for rel in EXTRA:
        write(c.path(LANE + "/" + rel), (REPO / LANE / rel).read_bytes().replace(b"\r\n", b"\n"))
    write(c.path(LANE + "/riders/hq_prompts.json"), SJ.synthetic_hq_prompts(False))
    write(c.path(LANE + "/probe/pa_pairs.json"), SJ.synthetic_pa_pairs(False))
    c.commit_all("synthetic rider data; Lane D's gate and analysis files")
    # contract 8 step 1: the two freeze checks on the data files as the freeze would commit them
    W["check_prompts"] = _py(c, LANE + "/riders/check_prompts.py", [])
    W["check_pairs"] = _py(c, LANE + "/probe/check_pairs.py", [])
    _freeze_riders_prespec(c)
    c.commit_all("synthetic freeze of riders/PRESPEC.md")
    freeze(c)
    state = base / "state"
    env = fake_env(state)
    W.update(c=c, state=state, env=env)
    o = W["out"]
    for st in ("smoke_a", "smoke_b2", "smoke_c", "main"):
        o["plan_" + st] = run_launcher(c, [st, "--plan"], env)
    o["dry_d15"] = run_launcher(c, ["smoke_b2", "--commit=" + c.frozen], env)
    p = c.path(LANE + "/approvals.json")
    a = json.loads(p.read_text(encoding="ascii"))
    a["caller_root"]["words"] = YES
    a["smoke_rerun"] = {"usd": 5.0, "words": YES, "note": "synthetic (test clone only)"}
    write(p, json.dumps(a, indent=1) + "\n")
    W["caller_commit"] = c.commit_all("synthetic caller_root words (test clone only)")    # override cells empty here
    o["dry_clean"] = run_launcher(c, ["smoke_b2", "--commit=" + c.frozen], env)
    for st in LEGS:
        o["submit_" + st] = run_launcher(c, [st, "--submit", "--commit=" + c.frozen], env)
        assert o["submit_" + st][0] == 0, o["submit_" + st][1][-3000:]
    recs = json.loads(c.path("runs/e1b_repl/launches.json").read_text(encoding="utf-8"))
    W["recs"] = {r["stage"]: r for r in recs}
    W["n_recs_after_smoke"] = len(recs)
    # the stub runs of the jobs as uploaded
    W["runs"] = {}
    for st, rid in LEGS.items():
        rec = W["recs"][st]
        jd = base / "jobs" / st
        jd.mkdir(parents=True)
        for name in ("job.py", "job.py.lock"):
            shutil.copyfile(_s3dir(state, rec) / name, jd / name)
        W["runs"][st] = SJ.run_job_with_stubs(jd / "job.py", STEPS[st], base / "run" / st, timeout=3600)
    # what each instance would leave in S3 (the user data's finish(): result, npz, job log, boot log, final status)
    cfg = {"states": {}, "ended": {}, "launch_times": {}}
    for st, rid in LEGS.items():
        rec, r = W["recs"][st], W["runs"][st]
        d = _s3dir(state, rec)
        res = Path(r["tmp"]) / "tmpmap" / "result.json"
        if res.exists():
            shutil.copyfile(res, d / "result.json")
        if r["npz"]:
            shutil.copyfile(r["npz"], d / "probe_pa.npz")
        write(d / "job.log", r["stdout"].encode("utf-8"))
        write(d / "boot.log", "synthetic boot log for %s\n" % rid)
        step = (r["status"] or {}).get("step")
        write(d / "status.json", json.dumps({"run_id": rid, "step": step, "rc": r["rc"], "ts": "2026-12-20T00:30:00Z"}))
        iid = rec["instance_id"]
        cfg["states"][iid], cfg["ended"][iid], cfg["launch_times"][iid] = "terminated", ENDED[st], LAUNCHED
    write(state / "config.json", json.dumps(cfg))
    for st in LEGS:
        o["status_" + st] = run_launcher(c, [st, "--status"], env)
        o["collect_" + st] = run_launcher(c, [st, "--collect"], env)
    W["launches_after_collect"] = json.loads(c.path("runs/e1b_repl/launches.json").read_text(encoding="utf-8"))
    W["hours_after_collect"] = json.loads(c.path("runs/e1b_repl/instance_hours.json").read_text(encoding="utf-8"))
    # the registered neutrality gate (production mode: the clone's runs/e1b_repl)
    o["gate"] = _py(c, GATE, [], timeout=2400)   # may wait for memory (rule 5)
    nvp = c.path(NEUTRALITY)
    W["nv"] = json.loads(nvp.read_text(encoding="utf-8")) if nvp.is_file() else None     # see _verdict()
    o["main_submit"] = run_launcher(c, ["main", "--submit", "--max-runs=6", "--commit=" + c.frozen], env)
    W["after_main_submit"] = {
        "n_recs": len(json.loads(c.path("runs/e1b_repl/launches.json").read_text(encoding="utf-8"))),
        "main_s3": (state / "s3" / FAKE_BUCKET / "e1" / "e1b_repl" / "main").exists(),
        "lock": c.path("runs/e1b_repl/launch.lock").exists()}
    o["plan_main_after"] = run_launcher(c, ["main", "--plan"], env)
    # 9.5(f) on the records the three submits wrote: the ceilings and, version 2, the worst-case line (contract 4.6)
    W["ceilings"] = _snippet(c, "import launch_repl_aws as L\n"
                                "recs = L.load_launches()\nhours = L.R.load_instance_hours(L.INSTANCE_HOURS)\n"
                                "leg = [('judge', 'count_vowels', 1399)]\n"
                                "b2 = [r for r in recs if r['stage'] == 'smoke_b2'][0]\n"
                                "old = recs + [dict(b2, stage='smoke_b', run_id='first', instance_id='i-first-b')]\n"
                                "two = [r for r in old if r['stage'] != 'smoke_c']\n"
                                "main = L.plan('main')\n"
                                "oldh = dict(hours, **{'i-first-b': {'hours': 0.6, 'final': True}})\n"
                                "print(json.dumps({'fourth': L.budget_guard('smoke_a', leg, old, [], oldh),\n"
                                "  'fourth_worst': L.worst_guard('smoke_a', [leg], old, oldh),\n"
                                "  'second_b2': L.budget_guard('smoke_b2', leg, recs, [], hours),\n"
                                "  'third': L.budget_guard('smoke_c', leg, two, [], hours),\n"
                                "  'third_worst': L.worst_guard('smoke_c', [leg], two, hours),\n"
                                "  'main': L.budget_guard('main', main, recs, [], hours),\n"
                                "  'main_worst': L.worst_guard('main', L.batches(main, 12), recs, hours)}))")
    W["c"] = c
    yield W


# ------------------------------------------------------------------------------------------ 9.5(h) v2, the fixture
SETTLE = r'''
import hashlib, re, tempfile
from pathlib import Path
import launch_repl_aws as L
import e1b_repl_job as J
note = open(%r, encoding="ascii").read()
rids = re.search(r"^  run id\(s\): (.+)$", note, re.M).group(1).split(", ")
found = []
for region, vals in re.findall(r"^    aws ec2 describe-instances --region (\S+) --filters "
                               r"Name=client-token,Values=(\S+) ", note, re.M):
    got = L.aws(region, "ec2", "describe-instances", "--filters", "Name=client-token,Values=" + vals)
    found += [(region, i) for res in (got or {}).get("Reservations", []) for i in res.get("Instances", [])]
runs = {J.run_id(*r, "main"): r for r in L.plan("main")}
recs = []
if len(found) == 1:
    region, inst = found[0]
    with tempfile.TemporaryDirectory() as td:
        for rid in rids:
            job, prov = J.bake(*runs[rid], "main", %r, td, J.RIDER_STAGES["main"])
            prov = dict(prov, job_sha256=hashlib.sha256(Path(job).read_bytes()).hexdigest())
            recs.append(L.launch_record("main", runs[rid], prov, inst, region, L.REGIONS[region]["ami"],
                                        inst["InstanceType"], "ondemand", L._utc()))
    L._write_json_synced(L.LAUNCHES, L.load_launches() + recs)
print(json.dumps({"rids": rids, "found": [[r, i.get("InstanceId"), i.get("ClientToken")] for r, i in found],
                  "recs": recs, "record_keys": list(L.RECORD_KEYS)}))
'''


@pytest.fixture(scope="module")
def inflight(world):
    """Contract 9.5(h), version 2: one main --submit meets 4.7's case (b) on the fakes, after the chain. Every step
    is recorded here and checked by the tests below; nothing here asserts, so a failure names its own step."""
    c, state, env, base = world["c"], world["state"], world["env"], world["base"]
    I = {"filled": ["neutrality_override"]}
    r = world["nv"].get("b_over_a_hours") if isinstance(world["nv"], dict) else None
    if not (isinstance(r, (int, float)) and not isinstance(r, bool) and r <= 1.30):
        I["filled"].append("hours_ratio_override")
    p = c.path(LANE + "/approvals.json")
    a = json.loads(p.read_text(encoding="ascii"))
    for cell in I["filled"]:
        a[cell]["words"] = YES
    write(p, json.dumps(a, indent=1) + "\n")
    git(c.root, "add", "--", LANE + "/approvals.json")              # by name: the clone's runs/ stays uncommitted
    git(c.root, "commit", "-q", "-m", "synthetic %s words (test clone only)" % " and ".join(I["filled"]))
    cfgp, insts = state / "config.json", state / "instances.json"
    write(cfgp, json.dumps(dict(json.loads(cfgp.read_text(encoding="utf-8")), run_timeouts=2, token_lookup_fail=True)))
    lockp, launches = c.path("runs/e1b_repl/launch.lock"), c.path("runs/e1b_repl/launches.json")
    args = INFLIGHT + ["--commit=" + c.frozen]
    I["insts_before"] = json.loads(insts.read_text(encoding="utf-8"))
    n0 = len(calls(state))
    I["stop"] = run_launcher(c, args, env)
    I["lock"] = lockp.read_text(encoding="ascii") if lockp.exists() else None
    I["recs_after_stop"] = json.loads(launches.read_text(encoding="utf-8"))
    I["insts_after_stop"] = json.loads(insts.read_text(encoding="utf-8"))
    n1 = len(calls(state))
    I["calls_stop"] = calls(state)[n0:n1]
    I["again"] = run_launcher(c, args, env)                         # the next --submit, the lock still there
    n2 = len(calls(state))
    I["calls_again"] = calls(state)[n1:n2]
    I["lock_again"] = lockp.read_text(encoding="ascii") if lockp.exists() else None
    note = base / "inflight_note.txt"
    if I["lock"] is not None:
        write(note, I["lock"])
    if lockp.exists():
        lockp.unlink()                   # deleted by hand before the note's steps are done (contract 9.3, case (b))
    I["dry_scan"] = run_launcher(c, DRY_MAIN + ["--commit=" + c.frozen], env)
    I["submit_scan"] = run_launcher(c, args, env)
    I["calls_scan"] = calls(state)[n2:]
    I["insts_after_scan"] = json.loads(insts.read_text(encoding="utf-8"))
    I["lock_after_scan"] = lockp.exists()
    # the note's steps, run as written: its describe lines answer now, and step 2 adds the batch's records
    write(cfgp, json.dumps(dict(json.loads(cfgp.read_text(encoding="utf-8")), token_lookup_fail=False)))
    I["settle"] = I["settle_error"] = None
    if I["lock"] is not None:
        try:
            I["settle"] = _snippet(c, SETTLE % (str(note), c.frozen), env=env)
        except AssertionError as e:
            I["settle_error"] = str(e)[-3000:]
    I["dry_settled"] = run_launcher(c, DRY_MAIN + ["--commit=" + c.frozen], env)
    I["insts_end"] = json.loads(insts.read_text(encoding="utf-8"))
    I["lock_end"] = lockp.exists()
    return I


# ------------------------------------------------------------------------------------------ freeze and launcher
def test_freeze_checks_pass_on_the_synthetic_data(world):
    for key in ("check_prompts", "check_pairs"):
        rc, out = world[key]
        assert rc == 0 and "PASS" in out, (key, out[-3000:])


def test_plan_for_every_stage(world):
    o = world["out"]
    for st, rid in LEGS.items():
        rc, out = o["plan_" + st]
        assert rc == 0 and rid in out and "1 to launch in 1 instance(s)" in out, out
        assert "riders: %s" % ("logv2,hq,pa" if st == "smoke_b2" else "none") in out, out
        assert "PLAN: nothing baked" in out and "--submit would REFUSE" not in out, out
    rc, out = o["plan_main"]
    assert rc == 0 and "294 registered run(s), 294 to launch in 25 instance(s) of up to 12" in out, out
    assert "--submit would REFUSE" not in out, out          # the 294-run queue fits the Primary ceiling at plan
    for k in ("plan_smoke_a", "plan_main"):
        _no_account(o[k][1])


def test_dry_runs_at_the_freeze(world):
    c = world["c"]
    rc, out = world["out"]["dry_d15"]
    assert rc == 0, out
    would = [ln for ln in out.splitlines() if "--submit would REFUSE" in ln]
    assert len(would) == 2 and "D15" in "".join(would), "\n".join(would) or out
    assert any("has no 'smoke_rerun' cell" in ln for ln in would), would       # smoke_b2 needs its own words too
    assert "baked 1 job(s) from %s" % c.frozen[:12] in out and "riders logv2,hq,pa" in out
    rc, out = world["out"]["dry_clean"]
    assert rc == 0 and "--submit would REFUSE" not in out and "DRY RUN: nothing uploaded or launched" in out, out
    _no_account(out)


def test_submit_records_the_three_legs(world):
    c, recs = world["c"], world["recs"]
    for st in LEGS:
        rc, out = world["out"]["submit_" + st]
        assert rc == 0 and "LAUNCHED batch 0" in out, out
        _no_account(out)
    assert world["n_recs_after_smoke"] == 3
    rb = _snippet(c, "import e1b_repl_job as J\nRB = J._rb()\nimport subprocess\n"
                     "rd = lambda p: J._blob(%r, p)\nprint(json.dumps(RB.bundle_sha256(RB.build_bundle(rd))))"
                  % c.frozen)
    for st, rid in LEGS.items():
        r = recs[st]
        assert r["run_id"] == rid and r["git_commit"] == c.frozen and r["seed"] == 1399
        assert r["arm"] == "judge" and r["task"] == "count_vowels"
        if st == "smoke_b2":
            assert r["rider_components"] == ["logv2", "hq", "pa"] and r["rider_bundle_sha256"] == rb
        else:
            assert r["rider_components"] == [] and r["rider_bundle_sha256"] is None
        job = (_s3dir(world["state"], r) / "job.py").read_bytes()
        assert hashlib.sha256(job).hexdigest() == r["job_sha256"]


def test_no_rider_legs_are_e1b_jobs_byte_for_byte(world):
    """The training path of a no-rider leg is E1b's: its uploaded job.py is E1b's template rendered with its own
    substitutions, byte for byte. Leg B's is too once its four blocks go."""
    c = world["c"]
    for st in ("smoke_a", "smoke_c"):
        rec = world["recs"][st]
        job = (_s3dir(world["state"], rec) / "job.py").read_bytes()
        assert job == _expected_e1b_job(c, rec, st).encode("ascii"), st
    rec = world["recs"]["smoke_b2"]
    job = (_s3dir(world["state"], rec) / "job.py").read_bytes().decode("ascii")
    stripped = _snippet(c, "import e1b_repl_job as J\nRB = J._rb()\nsrc = open(%r, encoding='ascii').read()\n"
                           "print(json.dumps(RB.strip_riders(src)))" % str(_s3dir(world["state"], rec) / "job.py"))
    assert stripped == _expected_e1b_job(c, rec, "smoke_b2")
    assert job.count("# RIDER-BEGIN ") == 4


# ------------------------------------------------------------------------------------------ 9.5(c) on the stubs
def test_stub_runs_finish(world):
    for st, r in world["runs"].items():
        assert r["rc"] == 0, (st, r["stderr"][-3000:])
        assert r["result"] is not None and len(r["result"]["log"]) == STEPS[st], st


def test_legs_a_and_c_are_identical(world):
    a, c_ = world["runs"]["smoke_a"], world["runs"]["smoke_c"]
    ra, rc_ = a["result"], c_["result"]
    assert ra["log"] == rc_["log"] and ra["completions"] == rc_["completions"] and ra["probe"] == rc_["probe"]
    assert a["step_lines"] == c_["step_lines"]
    assert [_strip_time(h) for h in ra["trl_history"]] == [_strip_time(h) for h in rc_["trl_history"]]
    assert _fp(a, 12) == _fp(c_, 12) and len(_fp(a, 12)) == 2 + 12 * 3


def test_leg_b_matches_leg_a_on_e1b_fields_for_12_steps(world):
    a, b = world["runs"]["smoke_a"], world["runs"]["smoke_b2"]
    ra, rb = a["result"], b["result"]
    assert "riders" not in ra
    keys = set(ra["log"][0])
    for t in range(12):
        assert {k: rb["log"][t][k] for k in keys} == ra["log"][t], t
        assert rb["completions"][t] == ra["completions"][t], t
    assert [p for p in rb["probe"] if p["step"] < 12] == ra["probe"]
    assert b["step_lines"][:12] == a["step_lines"]
    assert [_strip_time(h) for h in rb["trl_history"][:12]] == [_strip_time(h) for h in ra["trl_history"]]
    assert _fp(b, 12) == _fp(a, 12)


def test_leg_b_rider_fields(world):
    b = world["runs"]["smoke_b2"]["result"]
    rid = b["riders"]
    assert set(rid) == RIDER_KEYS
    assert rid["n_errors"] == 0 and all(rid["enabled"].values()), rid["errors"]
    assert rid["components"] == ["logv2", "hq", "pa"]
    assert rid["bundle_sha256"] == world["recs"]["smoke_b2"]["rider_bundle_sha256"]
    order = rid["callback_order"]
    assert order[order.index("EvalProbe") - 1] == "SafeStepTimer"
    assert rid["merged"] == {"timer": 26, "upd": 26, "grpo": 26, "hq": 3, "tap": 26}
    for t, row in enumerate(b["log"]):
        for f in TIMER:
            assert f in row, (t, f)
        assert row["upd_norm"] > 0 and "trl_grad_norm" in row and "tap_adv_denom_implied" in row
        has_hq = [f in row for f in HQ]
        assert all(has_hq) if t in (0, 10, 20) else not any(has_hq), t
    json.dumps(b, allow_nan=False)


def test_leg_b_probe_pa(world):
    import numpy as np
    r = world["runs"]["smoke_b2"]
    z = np.load(r["npz"], allow_pickle=False)
    assert z["steps"].tolist() == [0, 25] and z["layers"].shape == (4,)
    assert z["h_last_prompt"].shape == (2, 24, 4, 1536) and z["h_last_prompt"].dtype == np.float16
    assert z["h_mean_comp"].shape == (2, 24, 4, 1536) and z["logp_ref"].shape == (2, 24)
    assert z["run_id"].tolist() == [LEGS["smoke_b2"]]
    assert world["runs"]["smoke_a"]["npz"] is None and world["runs"]["smoke_c"]["npz"] is None


# ------------------------------------------------------------------------------------------ 9.5(h) collect
def test_status_and_collect(world):
    c = world["c"]
    for st, rid in LEGS.items():
        rc, out = world["out"]["status_" + st]
        assert rc == 0 and "terminated" in out and rid in out, out
        rc, out = world["out"]["collect_" + st]
        assert rc == 0 and "rc=0" in out, out
        _no_account(out)
        sdir = c.path("runs/e1b_repl/" + st)
        names = [ln.split("  ", 1)[1] for ln in (sdir / "MANIFEST.sha256").read_text(encoding="ascii").splitlines()]
        want = {rid + ".json", "logs/%s.log" % rid, "status/%s.json" % rid}
        if st == "smoke_b2":
            want.add("riders/%s.probe_pa.npz" % rid)
        assert set(names) == want and names == sorted(names), names
        for ln in (sdir / "MANIFEST.sha256").read_text(encoding="ascii").splitlines():
            h, name = ln.split("  ", 1)
            assert hashlib.sha256((sdir / name).read_bytes()).hexdigest() == h
        got = (sdir / (rid + ".json")).read_bytes()
        assert got == (Path(world["runs"][st]["tmp"]) / "tmpmap" / "result.json").read_bytes()
        assert (sdir / "logs" / (rid + ".boot.log")).is_file()
        stc = json.loads((sdir / "status" / (rid + ".json")).read_text(encoding="utf-8"))
        assert stc["rc"] == 0 and stc["s3_probe_pa"] == ("present" if st == "smoke_b2" else "absent")
    hours = world["hours_after_collect"]
    got = {st: hours[world["recs"][st]["instance_id"]] for st in LEGS}
    assert got == {"smoke_a": {"hours": 0.5, "final": True}, "smoke_b2": {"hours": 0.6, "final": True},
                   "smoke_c": {"hours": 0.5, "final": True}}


# ------------------------------------------------------------------------------------------ 9.5(e) on collected legs
def _verdict(world):
    """The registered gate's neutrality_b2.json, or a report of why there is none. The registered gate keeps its own
    memory floor (3 GB physical and 3.5 GB virtual, waiting in 60 s steps up to 30 min, must-rule 5) and then stops
    without writing; on a machine shared with other jobs that is a skip with the gate's own words, not a crash. Any
    other reason fails with the gate's output."""
    if world["nv"] is None:
        rc, out = world["out"]["gate"]
        if "free memory stayed under" in out:
            pytest.skip("the registered neutrality gate stopped at its memory floor, so there is no verdict to "
                        "check: " + out.strip().splitlines()[-1][:300])
        raise AssertionError("the registered gate wrote no neutrality_b2.json (rc %s):\n%s" % (rc, out[-3000:]))
    return world["nv"]


def test_registered_gate_on_the_collected_stub_legs(world):
    nv = _verdict(world)
    rc, out = world["out"]["gate"]
    assert rc != 0 and "verdict: NO VERDICT" in out, out
    assert nv["verdict"] == "NO VERDICT" and "synthetic_fixture" not in nv
    for leg, n in (("A", 12), ("B", 26), ("C", 12)):
        assert "leg %s has %d of the 400 COMPS rows" % (leg, n) in nv["note"], nv["note"]
    assert "provenance" not in nv["note"] and "launch record" not in nv["note"], nv["note"]
    assert nv["step0_match"] is True and nv["d0"] == 400 and nv["d1"] == 12 and nv["d2"] == 12
    assert nv["riders_healthy"] is True
    assert nv["bundle_sha256"] == world["recs"]["smoke_b2"]["rider_bundle_sha256"]
    assert isinstance(nv["b_over_a_hours"], float) and abs(nv["b_over_a_hours"] - 1.2) < 1e-9   # 9.5(h), version 2
    assert {k: v["rc"] for k, v in nv["legs"].items()} == {"a": 0, "b": 0, "c": 0}
    # what a launcher checks it against (riders/PRESPEC.md sections 5 and 8): the gate's pin and the registered freeze
    c = world["c"]
    reg = json.loads(c.path(LANE + "/REGISTERED.json").read_text(encoding="ascii"))
    pin = re.findall(r"^([0-9a-f]{64})  %s$" % re.escape(GATE),
                     c.path(LANE + "/riders/PRESPEC.md").read_text(encoding="ascii"), flags=re.M)
    assert pin == [lf_sha(c.path(GATE).read_bytes())] and nv["gate_sha256"] == pin[0], (pin, nv["gate_sha256"])
    assert nv["riders_prespec_sha256"] == reg["riders_prespec_sha256"] and nv["freeze_commit"] == reg["commit"]


def test_main_submit_waits_for_the_neutrality_verdict(world):
    """Section 6 at a main --submit on the registered verdict. Since review fix B3 the verdict goes through
    rider_bundle.neutrality_problems (gate pin, gate at the launch commit, registered riders pre-spec, bundle), and
    version 2 adds the hours ratio: the NO VERDICT is the one refusal, since its other fields hold and its ratio is
    1.2. Nothing is uploaded, no record is written and the lock goes (snapshot taken right after this submit)."""
    rc, out = world["out"]["main_submit"]
    assert rc != 0, out
    refuse = [ln for ln in out.splitlines() if ln.startswith("REFUSE: ")]
    if world["nv"] is None:       # the gate stopped before writing (see _verdict): the queue waits for a verdict
        assert ("REFUSE: no readable runs/e1b_repl/neutrality_b2.json: the main queue waits for the neutrality gate"
                in out), out
        assert any("b_over_a_hours is missing" in ln for ln in refuse), refuse
    else:
        assert refuse == ["REFUSE: runs/e1b_repl/neutrality_b2.json: the verdict is 'NO VERDICT', not PASS (contract 6)"], \
            refuse or out[-3000:]
    assert world["after_main_submit"] == {"n_recs": 3, "main_s3": False, "lock": False}, world["after_main_submit"]
    _no_account(out)


def test_ceilings_with_the_real_smoke_records(world):
    """9.5(f) on the records the three submits wrote, all three final at 0.5, 0.6 and 0.5 h: a third leg is allowed
    by the ceiling and by version 2's worst-case line (contract 4.6); a fourth is refused by the ceiling, and the line
    allows it, since final hours count as measured (1.6 h + 3.75 h is under 11.25 h; the old leg B is a synthetic
    record); the 294-run main queue at plan is allowed by both (900.75 h, with no primary record yet). A second rider
    leg is refused by its own ceiling."""
    got = world["ceilings"]
    assert got["third"] == [] and got["third_worst"] == [], got
    assert got["fourth"] and all(f.startswith("Smoke ceiling") for f in got["fourth"]), got
    assert got["fourth_worst"] == [], got
    assert got["second_b2"] and all(f.startswith("Smoke rerun ceiling") for f in got["second_b2"]), got
    assert got["main"] == [] and got["main_worst"] == [], got
    rc, out = world["out"]["plan_main_after"]
    assert rc == 0 and "--submit would REFUSE" not in out, out
    assert "together 900.75 h" in out, out[-3000:]


# ------------------------------------------------------------------------------------------ 9.5(e) synthetic legs
def _synthetic_legs(world, root, b_error=False, b_hours=None):
    """400-step SYNTHETIC legs from the collected ones (fixture mode: every file carries the key, outside runs/), with
    the collected legs' launch records and instance hours (snapshots), so the gate's b_over_a_hours is a number.
    b_hours, when given, replaces leg B's instance hours."""
    c = world["c"]
    root = Path(root)
    recs = world["launches_after_collect"]
    hours = json.loads(json.dumps(world["hours_after_collect"]))
    if b_hours is not None:
        hours[world["recs"]["smoke_b2"]["instance_id"]]["hours"] = b_hours
    write(root / "launches.json", json.dumps({"synthetic_fixture": True, "launches": recs}))
    write(root / "instance_hours.json", json.dumps(dict(hours, synthetic_fixture=True)))
    for st, rid in LEGS.items():
        d = json.loads(c.path("runs/e1b_repl/%s/%s.json" % (st, rid)).read_text(encoding="utf-8"))
        have = {row["step"]: row for row in d["completions"] if row["step"] < 12}   # the steps all three ran
        d["completions"] = [have.get(t) or {"step": t, "texts": ["synthetic completion %d.%d" % (t, k)
                                                                  for k in range(8)]} for t in range(400)]
        d["synthetic_fixture"] = True
        if b_error and st == "smoke_b2":
            d["riders"]["n_errors"] = 1
        write(root / st / (rid + ".json"), json.dumps(d))
        write(root / st / "status" / (rid + ".json"), json.dumps({"synthetic_fixture": True, "run_id": rid,
                                                                  "step": 399, "rc": 0}))
    return root


SECTION6 = r'''
import copy
import launch_repl_aws as L
appr = json.loads(L.blob(%r, L.APPROVALS_PATH).decode("ascii"))   # as at the caller_root commit: overrides empty
reg = json.loads(L.blob("HEAD", "experiments/e1b_replication/REGISTERED.json").decode("ascii"))


def registered(path):
    d = json.load(open(path, encoding="utf-8"))
    d.pop("synthetic_fixture")
    d.update(riders_prespec_sha256=reg["riders_prespec_sha256"], freeze_commit=reg["commit"])
    return d


def cells(**words):
    a = copy.deepcopy(appr)
    for k, v in words.items():
        a[k]["words"] = v
    return a


nv = {k: registered(p) for k, p in %r.items()}
raw = json.load(open(%r, encoding="utf-8"))           # the good verdict as the fixture gate wrote it
b = nv["good"]["bundle_sha256"]
rules = lambda a, v: L.submit_rules("main", b, a, neutrality=v, commit=%r)
yes = %r
print(json.dumps({"good": rules(appr, nv["good"]), "bad": rules(appr, nv["bad"]), "slow": rules(appr, nv["slow"]),
                  "slow_ratio_filled": rules(cells(hours_ratio_override=yes), nv["slow"]),
                  "slow_neutrality_filled": rules(cells(neutrality_override=yes), nv["slow"]),
                  "raw": rules(appr, raw), "inputs": L.riders_gate_inputs(%r), "reg": reg,
                  "cells_empty": [appr[k]["words"] for k in ("neutrality_override", "hours_ratio_override")]}))
'''


def _fixture_gate(c, root):
    rc, out = _py(c, GATE, ["--fixture=%s" % root])
    p = Path(root) / "neutrality_b2.json"
    return rc, out, (json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None)


def test_synthetic_400_step_legs_pass_and_the_main_queue_follows(world, tmp_path):
    """9.5(e) with version 2's ratio rule, and 9.5(h)'s 'the synthetic legs carry hours'. Three sets of 400-step
    legs through the gate in fixture mode: good (B at 0.6 h, A at 0.5 h: ratio 1.2), bad (a rider error in B) and slow
    (B at 0.655 h: ratio 1.31). Then section 6 at a main --submit: submit_rules at the freeze commit, with the gate's
    pin, the gate at that commit and REGISTERED.json read from the clone's git (no injected riders inputs), the
    approvals as committed with caller_root filled and both override cells empty, and each verdict as the registered
    gate would write it (CHOICE line in the module docstring)."""
    c = world["c"]
    good, bad, slow = (_synthetic_legs(world, tmp_path / "good"),
                       _synthetic_legs(world, tmp_path / "bad", b_error=True),
                       _synthetic_legs(world, tmp_path / "slow", b_hours=SLOW_B_HOURS))
    rc, out, nv = _fixture_gate(c, good)
    assert rc == 0 and nv["verdict"] == "PASS" and nv["riders_healthy"] is True, out
    assert nv["d0"] == nv["d1"] == nv["d2"] == 400 and nv["synthetic_fixture"] is True
    assert isinstance(nv["b_over_a_hours"], float) and abs(nv["b_over_a_hours"] - 1.2) < 1e-9, nv["b_over_a_hours"]
    assert nv["riders_prespec_sha256"] is None and nv["freeze_commit"] is None     # fixture mode checks no freeze
    rc, out, nv_bad = _fixture_gate(c, bad)
    assert rc != 0 and nv_bad["verdict"] == "PASS" and nv_bad["riders_healthy"] is False, out
    rc, out, nv_slow = _fixture_gate(c, slow)
    assert rc == 0 and nv_slow["verdict"] == "PASS" and nv_slow["riders_healthy"] is True, out
    assert abs(nv_slow["b_over_a_hours"] - 1.31) < 1e-9 and nv_slow["b_over_a_hours"] > 1.30, nv_slow["b_over_a_hours"]
    files = {k: str(Path(d) / "neutrality_b2.json") for k, d in (("good", good), ("bad", bad), ("slow", slow))}
    got = _snippet(c, SECTION6 % (world["caller_commit"], files, files["good"], c.frozen, YES, c.frozen))
    assert got["cells_empty"] == ["", ""], got["cells_empty"]
    gate_pin = got["inputs"]["gate_pin"]
    assert got["inputs"] == {"gate_pin": gate_pin, "gate_at_commit": gate_pin,
                             "riders_prespec_sha256": got["reg"]["riders_prespec_sha256"]}, got["inputs"]
    assert nv["gate_sha256"] == gate_pin == lf_sha(c.path(GATE).read_bytes())    # the fixture gate is the pinned one
    assert got["good"] == [], got["good"]                                        # ratio 1.2: released
    assert got["bad"] == ["%s: riders_healthy is not true (contract 6)" % NEUTRALITY], got["bad"]
    ratio = got["slow"]
    assert len(ratio) == 1 and "B to A hours ratio 1.3100 is above 1.30" in ratio[0], ratio
    assert '"hours_ratio_override"' in ratio[0] and ratio[0].startswith(NEUTRALITY + ": "), ratio
    assert got["slow_ratio_filled"] == [], got["slow_ratio_filled"]             # the author's words release it
    assert got["slow_neutrality_filled"] == ratio, got["slow_neutrality_filled"]  # each cell answers its own question
    raw = got["raw"]                     # the fixture gate's own file: refused, whatever its verdict
    assert "%s: the verdict is a synthetic fixture's (contract 6)" % NEUTRALITY in raw, raw
    assert "%s: it names another riders/PRESPEC.md than the registered one (contract 6)" % NEUTRALITY in raw, raw


# ------------------------------------------------------------------------------------------ 9.5(h) v2, contract 4.7
def _first_main_runs(world, n):
    """The first n run ids of main's queue, from main's --plan output (batch 0's rows, in order)."""
    rows = re.findall(r"^0\s+(e1brep_\S+)$", world["out"]["plan_main"][1], flags=re.M)
    assert len(rows) == 12, rows
    return rows[:n]


def _new_instances(I, key):
    return {k: v for k, v in I[key].items() if k not in I["insts_before"]}


def test_h_v2_in_flight_stop_then_the_next_submit_is_refused(world, inflight):
    """Contract 4.7 case (b) on a main --submit after the smoke chain: RunInstances starts an instance and times out,
    the retry with the same ClientToken returns it and times out again, and the token lookup fails. The submit stops
    nonzero, writes no record and keeps launch.lock with an IN FLIGHT note naming all six run ids and the instance's
    token. The next --submit is refused by the lock before any AWS call. With the lock deleted by hand, the dry run
    and the --submit are refused by the tag scan, which names the unrecorded instance. The fake shows one new
    instance throughout."""
    I = inflight
    want_filled = ["neutrality_override"] + ([] if isinstance(world["nv"], dict) else ["hours_ratio_override"])
    assert I["filled"] == want_filled, I["filled"]
    rids = _first_main_runs(world, 6)
    rc, out = I["stop"]
    assert rc != 0 and "outcome is unknown" in out and "launch.lock kept" in out, out[-3000:]
    _no_account(out)
    lock = I["lock"]
    assert lock is not None and lock.startswith("pid ") and "IN FLIGHT" in lock, lock
    assert "  run id(s): %s\n" % ", ".join(rids) in lock and "why: SystemExit" in lock, lock
    _no_account(lock)
    assert len(I["recs_after_stop"]) == 3, [r["run_id"] for r in I["recs_after_stop"]]          # no record
    new = _new_instances(I, "insts_after_stop")
    assert len(new) == 1, new
    (iid, inst), = new.items()
    spec = inst["spec"]
    tags = {t["Key"]: t["Value"] for ts in spec["TagSpecifications"] for t in ts["Tags"]}
    assert spec["InstanceType"] == "g6e.xlarge" and tags["Project"] == PROJECT_TAG and tags["Stage"] == "main"
    assert spec["ClientToken"] in lock and inst["region"] == "us-east-1", (spec.get("ClientToken"), inst["region"])
    ec2 = [x for x in I["calls_stop"] if x[:1] == ["ec2"]]
    run = [x for x in ec2 if x[1] == "run-instances"]
    look = [x for x in ec2 if x[1] == "describe-instances" and any(a.startswith("Name=client-token,") for a in x)]
    assert len(run) == 2 and len(look) == 1, ec2                     # the call, its one retry, one lookup
    for rid in rids:                                                  # the jobs were uploaded before RunInstances
        assert (world["state"] / "s3" / FAKE_BUCKET / "e1" / "e1b_repl" / "main" / rid / "job.py").is_file(), rid
    rc, out = I["again"]
    assert rc != 0 and "launch.lock exists" in out and "IN FLIGHT" in out, out[-3000:]
    assert I["calls_again"] == [] and I["lock_again"] == lock, I["calls_again"]
    _no_account(out)
    rc, out = I["dry_scan"]
    would = [ln for ln in out.splitlines() if "--submit would REFUSE" in ln]
    assert rc == 0 and len(would) == 1 and iid in would[0] and "has no launch record" in would[0], \
        "\n".join(would) or out[-3000:]
    rc, out = I["submit_scan"]
    refuse = [ln for ln in out.splitlines() if ln.startswith("REFUSE: ")]
    assert rc != 0 and len(refuse) == 1 and refuse[0].startswith("REFUSE: instance %s in us-east-1" % iid), \
        refuse or out[-3000:]
    assert not any(x[:2] == ["ec2", "run-instances"] for x in I["calls_scan"]), I["calls_scan"]
    assert I["insts_after_scan"] == I["insts_after_stop"] and I["lock_after_scan"] is False
    _no_account(out)


def test_h_v2_the_notes_steps_settle_it(world, inflight):
    """The IN FLIGHT note's own steps, run as written: its describe-instances lines find the instance by token (step
    2), and the batch's records go on it, with the other fields from a bake at the freeze commit. Each record has
    RECORD_KEYS in order and a job_sha256 equal to the SHA-256 of the job.py the stopped submit uploaded. The next dry
    run then skips all six runs and has no refusal (the tag scan finds the instance recorded), and no instance was added."""
    I = inflight
    assert I["settle_error"] is None, I["settle_error"]
    s = I["settle"]
    (iid, inst), = _new_instances(I, "insts_after_stop").items()
    rids = _first_main_runs(world, 6)
    assert s["rids"] == rids and s["found"] == [["us-east-1", iid, inst["spec"]["ClientToken"]]], s["found"]
    recs = s["recs"]
    assert [r["run_id"] for r in recs] == rids
    for r in recs:
        assert list(r) == s["record_keys"], list(r)
        assert r["instance_id"] == iid and r["instance_type"] == "g6e.xlarge" and r["stage"] == "main"
        assert r["git_commit"] == world["c"].frozen and r["rider_components"] == ["logv2", "hq", "pa"]
        assert r["rider_bundle_sha256"] == world["recs"]["smoke_b2"]["rider_bundle_sha256"]
        uploaded = (_s3dir(world["state"], r) / "job.py").read_bytes()
        assert r["job_sha256"] == hashlib.sha256(uploaded).hexdigest(), r["run_id"]
    rc, out = I["dry_settled"]
    would = [ln for ln in out.splitlines() if "--submit would REFUSE" in ln]
    assert rc == 0 and would == [], "\n".join(would) or out[-3000:]
    assert all("skip (already launched): %s" % rid in out for rid in rids), out[-3000:]
    assert "DRY RUN: nothing uploaded or launched" in out, out[-3000:]
    assert I["insts_end"] == I["insts_after_stop"] and I["lock_end"] is False
    _no_account(out)


# ------------------------------------------------------------------------------------------ the analyses (fixture mode)

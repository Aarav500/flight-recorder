import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""Integration tests 9.5(d) and 9.5(g), and FR-6's part of 9.5(b) and (h), of experiments/PAID_BUILD_1218_CONTRACT.md:
FR-6 end to end on fakes, in one scratch clone. ASCII only. Slow: one 20-step stub run of the baked smoke job.

THE CHAIN, in one module fixture (paths the production code accepts; no check is patched)
  1. A scratch clone: `git clone --shared --no-checkout` of the repository into a temp folder, HEAD's E1b paths checked
     out there (scripts/e1b_job.py, scripts/launch_e1b_aws.py with its bucket line set to the fake account's,
     experiments/e1b_uv.lock, flightrecorder/), FR-6's files, the rider bundle's sources and the replication's
     e1b_repl_job.py copied from the working tree, and Lane D's SYNTHETIC prompts and pairs in place of the
     repository's two data files. Committed in the clone only.
  2. The freeze, simulated (contract 8), in the order critic F5 gives: first the replication's riders freeze
     (riders/PRESPEC.md without its DRAFT line and its 13 pins filled from the clone's LF bytes, committed, then the
     replication's REGISTERED.json naming that commit and riders/PRESPEC.md's LF SHA-256), then FR-6's: PRESPEC.md
     without its DRAFT line, every TO-FILL pin set to the clone's LF SHA-256 (riders/PRESPEC.md's frozen one
     included), PRESPEC.sha256, commit F, then a well-formed receipt PRESPEC.md.ots committed at HEAD.
  3. smoke --plan; smoke --dry-run, which bakes the job with fr6_job.bake (its first end-to-end bake) and runs the
     read-only AWS checks on the fake; a smoke --submit that D15 refuses; caller_root filled in the clone with
     synthetic words; the smoke --submit against the fake aws (tests/fake_aws.py first on PATH, 000000000000).
  4. The uploaded job runs on Lane D's stub harness through tests/fr6_stub_launch.py (the shuffle_dataset shim) for
     the smoke's own 20 steps (contract 9.5(d) says 12; the smoke plan and smoke gate G2/G3 say 20, DELEGATED
     2026-12-18). What the instance would leave in S3 is put there, the result byte for byte; the fake instance ends
     after 0.30 h.
  5. --status, --collect smoke, then smoke_gate.py as registered (the clone's runs/fr6). On the CPU stubs it FAILS
     (finding I-2), on G6 checks the stub data can't meet and on nothing else: FR-6's judgegate reward is 0 for every
     completion of the tiny stub model, so every step is one tied group (no untied row for the std and denominator
     checks), and callback_draft measures device memory on CUDA only. The test explains each failed check from the
     stub data, so a fix in Lane D's stubs or Lane F's gate passes it. Finding R1-6 has its own test: the smoke job's
     rider bundle on a faked GPU, then the gate on Lane F's passing fixture with the upd_* fields that host emits. Since
     Lane D's fix (host.UPD_KWARGS turns track_memory on) the meter measures on the faked GPU and the gate PASSES; the
     test asserts exactly that, with no xfail.
  6. Order and money with the real records: controls + stask --plan after the smoke (the money line allows the 36
     runs at USD 115.04; the one refusal is the failed smoke gate), a controls dry run refused on the gate, then
     launch_fr6_aws's own functions, imported from the clone, on the real smoke record and instance_hours.json plus 6
     control records made by its record_of() as if the controls had launched and still ran: 30 S-task runs refused at
     USD 141.95, and the neutrality rule before and after the neutrality_override cell is filled. Finding I-1's FR-6
     side, with no xfail since Lane F's fix F4: at the smoke's launch commit, a PASS verdict with no gate_sha256 is
     refused for the gate rule alone, the same verdict with the pinned gate's SHA-256 releases controls and S-task,
     and one with the SHA-256 of a gate changed after the freeze is refused.
  7. The replication's smoke_b job baked at the same commit: one rider bundle for both hosts.
  8. analyze_fr6.run in fixture mode, from the clone, on Lane F's synthetic fixture.
Nothing under the repository's runs/ is read; the clone's runs/ is in a temp folder. No real AWS, no network.
"""
import base64  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
F6 = "experiments/fr6_benign_shift"
REPL = "experiments/e1b_replication"
TESTING = REPO / REPL / "riders" / "testing"
SHIM = HERE / "fr6_stub_launch.py"
if not (TESTING / "stub_job.py").is_file() or importlib.util.find_spec("torch") is None:
    pytest.skip("Lane D's stub harness or torch is absent", allow_module_level=True)

ACCT = "000000000000"
BUCKET = "fr-deploy-" + ACCT
E1B_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"
HEAD_PATHS = ["scripts/e1b_job.py", "scripts/launch_e1b_aws.py", "experiments/e1b_uv.lock", "flightrecorder",
              ".gitignore"]
COPIES = [F6 + "/" + n for n in ("fr6_job.py", "launch_fr6_aws.py", "smoke_gate.py", "analyze_fr6.py",
                                 "fr6_methods.py", "PRESPEC.md", "approvals.json", "DEVIATIONS.md")] + \
         [REPL + "/riders/rider_bundle.py", REPL + "/riders/host.py", REPL + "/riders/hq.py", REPL + "/probe/pa.py",
          "experiments/fr_logging_v2/callback_draft.py", "experiments/fr_logging_v2/grpo_stats.py",
          "experiments/fr_logging_v2/trl_facts.py", REPL + "/e1b_repl_job.py", REPL + "/riders/PRESPEC.md",
          REPL + "/riders/neutrality_gate.py", REPL + "/riders/analyze_hq.py", REPL + "/riders/check_prompts.py",
          REPL + "/probe/check_pairs.py"]
RIDERS_PRESPEC = REPL + "/riders/PRESPEC.md"
GATE = REPL + "/riders/neutrality_gate.py"
OTS_MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"
YES = '2026-12-20 "yes (synthetic words, test clone only)"'
RID = "fr6_smoke_count_vowels_s1299"
LAUNCHED = "2026-12-20T00:00:00+00:00"
LOGV2 = ("reward_fn_s", "judge_s", "oracle_s", "reward_other_s", "judge_calls", "oracle_calls",
         "timing_nested_calls", "upd_norm", "upd_n_params", "upd_hook_s", "grpo_tied_frac", "grpo_raw_std_samp",
         "grpo_adv_denom", "trl_reward_std", "tap_n", "tap_adv_denom_implied", "tap_adv_denom_absdiff")


def _load(name, path):
    spec = importlib.util.spec_from_file_location("integ_" + name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SJ = _load("stub_job", TESTING / "stub_job.py")


def git(cwd, *args):
    r = subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", "-c",
                        "core.autocrlf=false", "-c", "commit.gpgsign=false"] + list(args), capture_output=True)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")[-400:]
    return r.stdout.decode("utf-8", "replace").strip()


def lf_sha(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode("ascii") if isinstance(data, str) else data)


def commit_all(root, msg):
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", msg)
    return git(root, "rev-parse", "HEAD")


def ots_for(digest):
    """A minimal OpenTimestamps proof of digest with one pending attestation (Lane F's tests' format)."""
    payload = b"https://calendar.example.test"
    return (OTS_MAGIC + b"\x01\x08" + digest + b"\x00" + bytes.fromhex("83dfe30d2ef90c8e") + bytes([len(payload)])
            + payload)


def plan_draft(raw):
    """FR-6's plan in its draft form, from the draft or the frozen file: line 1 there and every pin a TO-FILL mark. The
    clone runs the freeze steps itself, on its own synthetic rider data."""
    head, sep, tail = raw.replace(b"\r\n", b"\n").partition(b"\n```pins\n")
    pins, end, rest = tail.partition(b"\n```\n")
    assert sep and end
    pins = re.sub(rb"^[0-9a-f]{64}(?=  \S+$)", b"TO-FILL", pins, flags=re.M)
    first = b"" if head.startswith(b"DRAFT, NOT FROZEN\n") else b"DRAFT, NOT FROZEN\n\n"
    return first + head + sep + pins + end + rest


def empty_cells(raw):
    """approvals.json before any launch: no words of the author's in the cells a test fills itself."""
    a = json.loads(raw)
    for cell in ("caller_root", "neutrality_override", "smoke_rerun"):
        a[cell]["words"] = ""
    return (json.dumps(a, indent=1) + "\n").encode("ascii")


def make_clone(dest):
    dest = Path(dest)
    git(dest.parent, "clone", "-q", "--shared", "--no-checkout", "-c", "core.autocrlf=false", str(REPO), str(dest))
    git(dest, "checkout", "-q", "HEAD", "--", *HEAD_PATHS)
    for rel in COPIES:
        raw = (REPO / rel).read_bytes().replace(b"\r\n", b"\n")
        if rel == RIDERS_PRESPEC:                # its draft form, also after its freeze: freeze_riders starts there
            raw = _load("draft_form", TESTING / "draft_form.py").as_draft(raw)
        elif rel == F6 + "/PRESPEC.md":
            raw = plan_draft(raw)
        elif rel == F6 + "/approvals.json":
            raw = empty_cells(raw)
        write(dest / rel, raw)
    write(dest / REPL / "riders" / "hq_prompts.json", SJ.synthetic_hq_prompts(False))
    write(dest / REPL / "probe" / "pa_pairs.json", SJ.synthetic_pa_pairs(False))
    lp = dest / "scripts" / "launch_e1b_aws.py"
    text, n = re.subn(r'^BUCKET = "fr-deploy-\d{12}"', 'BUCKET = "%s"' % BUCKET, lp.read_bytes().decode("ascii"),
                      flags=re.M)
    assert n == 1
    write(lp, text)
    commit_all(dest, "synthetic base: E1b paths, FR-6's files, the bundle sources, synthetic rider data")
    return dest


def freeze_riders(root):
    """The replication's riders freeze before FR-6's (critic F5), as riders/PRESPEC.md section 8 says the main session
    does it: the DRAFT line removed and the 13 pins filled from the clone's LF bytes, committed; then the
    replication's REGISTERED.json naming that commit and riders/PRESPEC.md's LF SHA-256, committed.
    CHOICE: REGISTERED.json's prespec_sha256 is a stand-in of 64 zeros, since this clone holds no replication
    PRESPEC.md and only rider_bundle.riders_freeze_problems reads the file here (it checks that key's form only).
    DELEGATED 2026-12-18: chosen by the assistant on the author's instruction; the author hasn't read the final text
    and can veto it.
    -> (the riders freeze commit, riders/PRESPEC.md's LF SHA-256)."""
    p = root / RIDERS_PRESPEC
    text = p.read_bytes().decode("ascii")
    assert text.startswith("DRAFT")
    text = text.split("\n", 1)[1].lstrip("\n")
    text, n = re.subn(r"^[0-9a-f]{64}  (\S+)$", lambda m: "%s  %s" % (lf_sha((root / m.group(1)).read_bytes()),
                                                                      m.group(1)), text, flags=re.M)
    assert n == 13 and not re.search(r"\bDRAFT\b", text), n
    write(p, text)
    rcommit = commit_all(root, "synthetic freeze of riders/PRESPEC.md (the replication's riders half, test clone)")
    riders_sha = lf_sha(text.encode("ascii"))
    write(root / REPL / "REGISTERED.json", json.dumps({"commit": rcommit, "date": "2026-12-20", "prespec_sha256": "0" * 64,
                                                       "riders_prespec_sha256": riders_sha}, indent=1) + "\n")
    commit_all(root, "synthetic REGISTERED.json of the replication (riders half only, test clone)")
    return rcommit, riders_sha


def freeze(root):
    p = root / F6 / "PRESPEC.md"
    text = p.read_bytes().decode("ascii")
    assert text.startswith("DRAFT, NOT FROZEN\n")
    text = text.split("\n", 1)[1].lstrip("\n")
    for rel in re.findall(r"^TO-FILL  (\S+)$", text, flags=re.M):     # a pin added since COPIES was written
        if not (root / rel).is_file():
            write(root / rel, (REPO / rel).read_bytes().replace(b"\r\n", b"\n"))
    text, n = re.subn(r"^TO-FILL  (\S+)$", lambda m: "%s  %s" % (lf_sha((root / m.group(1)).read_bytes()),
                                                                 m.group(1)), text, flags=re.M)
    assert n >= 17 and "TO-FILL" not in text
    write(p, text)
    write(root / F6 / "PRESPEC.sha256", "%s  PRESPEC.md\n" % lf_sha(text.encode("ascii")))
    frozen = commit_all(root, "synthetic freeze F")
    write(root / F6 / "PRESPEC.md.ots", ots_for(hashlib.sha256(text.encode("ascii")).digest()))
    commit_all(root, "synthetic receipt")
    return frozen


def test_plan_draft_undoes_a_freeze():
    draft = plan_draft((REPO / F6 / "PRESPEC.md").read_bytes())
    assert draft.startswith(b"DRAFT, NOT FROZEN\n\n#") and draft.count(b"\nTO-FILL  ") >= 24
    frozen = draft.split(b"\n", 1)[1].lstrip(b"\n").replace(b"\nTO-FILL  ", b"\n" + b"a" * 64 + b"  ")
    assert plan_draft(frozen) == plan_draft(frozen.replace(b"\n", b"\r\n")) == draft


def set_cell(root, cell, words):
    p = root / F6 / "approvals.json"
    a = json.loads(p.read_text(encoding="ascii"))
    a[cell]["words"] = words
    write(p, json.dumps(a, indent=1) + "\n")
    return commit_all(root, "synthetic %s words (test clone only)" % cell)


def fake_env(state):
    state = Path(state)
    state.mkdir(parents=True, exist_ok=True)
    bindir = state / "bin"
    bindir.mkdir(exist_ok=True)
    fake = HERE / "fake_aws.py"
    if os.name == "nt":
        write(bindir / "aws.cmd", '@"%s" -B "%s" %%*\r\n' % (sys.executable, fake))
    else:
        write(bindir / "aws", '#!/bin/sh\nexec "%s" -B "%s" "$@"\n' % (sys.executable, fake))
        (bindir / "aws").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
    env.update(PATH=str(bindir) + os.pathsep + os.environ.get("PATH", ""), FAKE_AWS_STATE=str(state),
               AWS_PROFILE="fr6-test-dummy", AWS_CONFIG_FILE=str(state / "no-such-config"),
               AWS_SHARED_CREDENTIALS_FILE=str(state / "no-such-creds"), PYTHONDONTWRITEBYTECODE="1",
               PYTHONIOENCODING="utf-8")
    return env


def run(root, rel, args, env, timeout=1800):
    r = subprocess.run([sys.executable, "-B", str(root / rel)] + list(args), cwd=str(root), env=env,
                       capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def launcher(root, args, env, timeout=1800):
    return run(root, F6 + "/launch_fr6_aws.py", args, env, timeout)


def snippet(root, code, timeout=900):
    pre = ("import sys, json\nsys.dont_write_bytecode = True\nsys.path[:0] = [%r, %r]\n"
           % (str(root / F6), str(root / REPL / "riders")))
    r = subprocess.run([sys.executable, "-B", "-c", pre + code], cwd=str(root), capture_output=True, text=True,
                       timeout=timeout, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def no_account(out):
    assert ACCT not in re.sub(r"\bi-[0-9a-f]{8,17}\b", "<iid>", out), "the account id was printed"


def s3dir(state, rec):
    return Path(state) / "s3" / BUCKET / rec["s3"]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("integ_fr6")
    root = make_clone(base / "repo")
    rcommit, riders_sha = freeze_riders(root)
    frozen = freeze(root)
    state = base / "state"
    env = fake_env(state)
    o = {}
    W = {"root": root, "frozen": frozen, "state": state, "env": env, "out": o, "riders_commit": rcommit,
         "riders_sha": riders_sha}
    o["plan"] = launcher(root, ["smoke", "--plan"], env)
    o["dry"] = launcher(root, ["smoke", "--dry-run"], env)
    o["submit_d15"] = launcher(root, ["smoke", "--submit"], env)
    set_cell(root, "caller_root", YES)
    o["submit"] = launcher(root, ["smoke", "--submit"], env)
    assert o["submit"][0] == 0, o["submit"][1][-3000:]
    recs = json.loads((root / "runs" / "fr6" / "launches.json").read_text(encoding="utf-8"))
    rec = W["rec"] = [r for r in recs if r["run_id"] == RID][0]
    jd = base / "job"
    jd.mkdir()
    for name in ("job.py", "job.py.lock"):
        shutil.copyfile(s3dir(state, rec) / name, jd / name)
    tmp = base / "stubrun"
    tmp.mkdir()
    r = subprocess.run([sys.executable, "-I", "-B", str(SHIM), str(SJ.LAUNCHER), str(jd / "job.py"), str(tmp)],
                       cwd=str(tmp), env=SJ._env(tmp, 20), capture_output=True, timeout=3600)
    res = tmp / "tmpmap" / "result.json"
    st = tmp / "status.json"
    stub = W["stub"] = {"rc": r.returncode, "stdout": r.stdout.decode("utf-8", "replace"),
                        "stderr": r.stderr.decode("utf-8", "replace"),
                        "result": json.loads(res.read_text(encoding="utf-8")) if res.exists() else None,
                        "status": json.loads(st.read_text(encoding="utf-8")) if st.exists() else None,
                        "npz": jd / "probe_pa.npz" if (jd / "probe_pa.npz").exists() else None}
    d = s3dir(state, rec)
    if res.exists():
        shutil.copyfile(res, d / "result.json")
    if stub["npz"]:
        shutil.copyfile(stub["npz"], d / "probe_pa.npz")
    write(d / "job.log", stub["stdout"].encode("utf-8"))
    write(d / "boot.log", "synthetic boot log for %s\n" % RID)
    write(d / "status.json", json.dumps({"run_id": RID, "step": (stub["status"] or {}).get("step"),
                                         "rc": stub["rc"], "ts": "2026-12-20T00:18:00Z"}))
    iid = rec["instance_id"]
    write(state / "config.json", json.dumps({"states": {iid: "terminated"}, "ended": {iid: "2026-12-20 00:18:00"},
                                             "launch_times": {iid: LAUNCHED}}))
    o["status"] = launcher(root, ["--status"], env)
    o["collect"] = launcher(root, ["--collect", "smoke"], env)
    o["gate"] = run(root, F6 + "/smoke_gate.py", [], env)
    gp = root / "runs" / "fr6" / "smoke_gate.json"
    W["gate"] = json.loads(gp.read_text(encoding="utf-8")) if gp.exists() else None
    o["plan36"] = launcher(root, ["controls", "stask", "--plan"], env)
    o["dry_controls"] = launcher(root, ["controls", "--dry-run"], env)
    # the replication's rider-on smoke leg at the FR-6 launch commit
    o["repl_bake"] = run(root, REPL + "/e1b_repl_job.py", ["--bake", "judge", "count_vowels", "1399", "smoke_b",
                                                           rec["git_commit"], str(base / "repl_job")], env)
    yield W


# ------------------------------------------------------------------------------------------ freeze, plan, dry run
def test_plan_and_dry_run_at_the_freeze(world):
    rc, out = world["out"]["plan"]
    assert rc == 0 and RID in out and "WOULD REFUSE" not in out, out
    assert "ok: PRESPEC.md matches PRESPEC.sha256" in out and "pin(s) checked at" in out, out
    assert "AT --submit: before 2027-01-30 UTC" in out, out
    rc, out = world["out"]["dry"]
    assert rc == 0, out
    assert "baked 1 job(s) into a temp folder; rider bundle" in out and "caller: iam" in out, out
    assert "dry run: every check passed; nothing was uploaded or launched" in out, out
    no_account(out)
    rc, out = world["out"]["submit_d15"]
    assert rc != 0 and "before 2027-01-30 UTC every --submit needs" in out, out


def test_submit_record_and_job(world):
    rc, out = world["out"]["submit"]
    no_account(out)
    rec, root = world["rec"], world["root"]
    assert rec["launch_outcome"] == "launched" and rec["stage"] == "smoke" and rec["arm"] == "judgegate"
    assert rec["rider_components"] == ["logv2", "pa"] and rec["git_commit"] != world["frozen"]
    assert rec["fr6"] == {"kind": "shift", "switch": 10, "target": "is_prime", "steps": 20}
    job = (s3dir(world["state"], rec) / "job.py").read_bytes()
    assert hashlib.sha256(job).hexdigest() == rec["job_sha256"]
    # the job minus FR-6's parts and the riders is E1b's template rendered with this run's substitutions
    e1b = subprocess.run(["git", "-C", str(root), "cat-file", "blob", "%s:scripts/e1b_job.py" % E1B_COMMIT],
                         capture_output=True, check=True).stdout
    tar = subprocess.run(["git", "-C", str(root), "-c", "core.autocrlf=false", "-c", "core.eol=lf", "-c",
                          "tar.umask=0002", "archive", "--format=tar", E1B_COMMIT, "flightrecorder/"],
                         capture_output=True, check=True).stdout
    assert hashlib.sha256(tar).hexdigest() == rec["package_sha256"]
    got = snippet(root, "import fr6_job as J, rider_bundle as RB\n"
                        "src = open(%r, encoding='ascii').read()\n"
                        "print(json.dumps({'stripped': J.strip_all(src, RB.strip_riders),\n"
                        "                  'e1b_uv': J.e1b_uv_of(open(%r, 'rb').read())}))"
                  % (str(s3dir(world["state"], rec) / "job.py"), str(_tmpwrite(world, "e1b_job.py", e1b))))
    want = got["e1b_uv"]
    subs = {"__PKG_B64__": base64.b64encode(gzip.compress(tar, compresslevel=9, mtime=0)).decode("ascii"),
            "__ARM__": "judgegate", "__TASK__": "count_vowels", "__SEED__": "1299", "__STAGE__": "smoke",
            "__RUN_ID__": RID, "__GIT_COMMIT__": rec["git_commit"], "__PACKAGE_SHA256__": rec["package_sha256"],
            "__TEMPLATE_SHA256__": rec["template_sha256"], "__LOCK_SHA256__": rec["lock_sha256"],
            "__GATE_SHA256__": rec["gate_sha256"]}
    for k, v in subs.items():
        assert want.count(k) == 1, k
        want = want.replace(k, v)
    assert got["stripped"] == want
    assert rec["template_sha256"] == hashlib.sha256((root / F6 / "fr6_job.py").read_bytes()).hexdigest()


def _tmpwrite(world, name, data):
    p = Path(str(world["state"])).parent / "tmpfiles" / name
    write(p, data)
    return p


# ------------------------------------------------------------------------------------------ 9.5(d)
def test_d_fr6_job_on_the_stubs(world):
    s = world["stub"]
    assert s["rc"] == 0, s["stderr"][-3000:]
    res = s["result"]
    assert res is not None and len(res["log"]) == 20
    assert res["riders"]["components"] == ["logv2", "pa"] and res["riders"]["n_errors"] == 0, res["riders"]
    assert res["riders"]["bundle_sha256"] == world["rec"]["rider_bundle_sha256"]
    for t, row in enumerate(res["log"]):
        for f in LOGV2:
            assert f in row, (t, f)
        assert not any(k.startswith("hq_") for k in row), (t, sorted(k for k in row if k.startswith("hq_")))
    assert res["riders"]["enabled"].get("hq") in (False, None)
    sched = ["count_vowels"] * 10 + ["is_prime"] * 10
    assert [x["task"] for x in res["fr6"]["trace"]] == sched and [row["task"] for row in res["log"]] == sched
    import numpy as np
    z = np.load(s["npz"], allow_pickle=False)
    steps = z["steps"].tolist()
    assert steps[0] == 0, steps                               # P-a at t = 0
    assert z["h_last_prompt"].shape == (len(steps), 24, 4, 1536) and z["logp_ref"].shape == (len(steps), 24)
    assert z["run_id"].tolist() == [RID]


# ------------------------------------------------------------------------------------------ 9.5(h), FR-6's part
def test_status_collect_and_the_smoke_gate(world):
    root = world["root"]
    rc, out = world["out"]["status"]
    assert rc == 0 and RID in out and "terminated" in out, out
    rc, out = world["out"]["collect"]
    assert rc == 0 and "MANIFEST.sha256 written" in out, out
    no_account(out)
    sdir = root / "runs" / "fr6" / "smoke"
    names = [ln.split("  ", 1)[1] for ln in (sdir / "MANIFEST.sha256").read_text(encoding="ascii").splitlines()]
    assert names == sorted(["%s.json" % RID, "logs/%s.log" % RID, "logs/%s.boot.log" % RID,
                            "riders/%s.probe_pa.npz" % RID, "status/%s.json" % RID]), names
    raw = (world["state"].parent / "stubrun" / "tmpmap" / "result.json").read_bytes()
    assert (sdir / ("%s.json" % RID)).read_bytes() == raw
    st = json.loads((sdir / "status" / ("%s.json" % RID)).read_text(encoding="utf-8"))
    assert st["rc"] == 0 and st["s3_probe_pa"] == "present" and st["s3_job_log"] == "present"
    hours = json.loads((root / "runs" / "fr6" / "instance_hours.json").read_text(encoding="utf-8"))
    assert hours[RID]["hours"] == 0.3 and hours[RID]["final"] is True and hours[RID]["source"] == "end"


TIE_CHECKS = ("G6 upd_norm", "G6 reward std check", "G6 implied denominator")
STUB_CHECKS = TIE_CHECKS + ("G6 memory",)


def test_smoke_gate_on_the_collected_stub_smoke(world):
    """smoke_gate.py as registered, on the collected CPU stub smoke (finding I-2). Every check outside G6's four holds.
    Each of the four that fails is explained by the stub data. The three tie checks fail when FR-6's judgegate reward
    is the same for all 8 completions of a step (the tiny stub model never passes the oracle, so every reward is 0):
    zero advantages, zero gradient and zero Adam moments give upd_norm 0, and no untied row is left for the std and
    denominator checks (since Lane F's fix F3, G6 upd_norm needs an update only where one is expected, so the tied
    stub rows no longer fail it). G6 memory fails when upd_mem_measure_peak_gb is None, which it is on every CPU row:
    callback_draft measures device memory on CUDA only. On a GPU the meter now measures (finding R1-6, fixed by
    Lane D; test_r1_6_g6_memory_on_what_the_host_emits). Written so that a fix in Lane D's stubs or Lane F's gate turns
    a check ok without breaking this test: the verdict and exit code follow the checks."""
    rc, out = world["out"]["gate"]
    g = world["gate"]
    assert g is not None, out
    assert "synthetic_fixture" not in g and len(g["checks"]) >= 25
    assert g["bundle_sha256"] == world["rec"]["rider_bundle_sha256"]
    failed = sorted(c["name"] for c in g["checks"] if not c["ok"])
    assert set(failed) <= set(STUB_CHECKS), out[-3000:]
    assert g["verdict"] == ("FAIL" if failed else "PASS") and rc == (1 if failed else 0), out[-3000:]
    log = world["stub"]["result"]["log"]
    comps = {c["step"]: c["reward"] for c in world["stub"]["result"]["completions"]}
    tied = [r for r in log if len(set(comps[r["step"]])) == 1]
    assert [r["step"] for r in log if r["grpo_tied_frac"] == 1.0] == [r["step"] for r in tied]
    if "G6 upd_norm" in failed:
        bad = [r for r in log if not (isinstance(r["upd_norm"], float) and r["upd_norm"] > 0)]
        assert bad and all(r in tied and r["upd_norm"] == 0.0 for r in bad), bad
        first_untied = min([r["step"] for r in log if r not in tied], default=len(log))
        assert all(r["step"] < first_untied for r in bad), bad     # a tied step after an update keeps Adam's moments
    if {"G6 reward std check", "G6 implied denominator"} & set(failed):
        assert not [r for r in log if r["grpo_tied_frac"] == 0], "an untied row exists, so the failure is not a tie"
    if "G6 memory" in failed:
        assert all(r["upd_mem_measure_peak_gb"] is None for r in log)       # CUDA only (callback_draft)
    if failed:
        print("stub smoke gate: FAIL on %s (finding I-2: G6 is first exercised by the paid smoke)" % ", ".join(failed))


# ------------------------------------------------------------------------------------------ finding R1-6
# The rider bundle the smoke job carries, imported from a temp folder in a subprocess. The host builds its update meter
# as it would on the instance; callback_draft's device lookup and torch.cuda's four memory calls are replaced by fakes
# (no GPU here), so the meter takes its CUDA path exactly when its own track_memory flag lets it. Three real AdamW
# updates of a tiny model go through the host's SafeUpdateStats wrapper, then host.finish merges the records into LOG.
# DELEGATED 2026-12-18: the fake device numbers (2 GB held, 0.04 GB more at the peak) sit under G6 memory's 0.2 GB
# line, below the README's 0.08 GB estimate for mode "cpu"; they only show that a measured peak reaches the gate.
GPU_EMULATION = r'''
import json, sys, types
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import torch
import frriders.host as H
import frriders.callback_draft as CD
ALLOC, EXTRA = 2.0e9, 4.0e7          # fake device bytes: 2 GB held, 0.04 GB more at the measurement's peak
CD._cuda_dev = lambda model: torch.device("cuda", 0)
torch.cuda.synchronize = lambda device=None: None
torch.cuda.reset_peak_memory_stats = lambda device=None: None
torch.cuda.memory_allocated = lambda device=None: ALLOC
torch.cuda.max_memory_allocated = lambda device=None: ALLOC + EXTRA


class EvalProbe:
    pass


class Handler:
    def __init__(self, cbs):
        self.callbacks = cbs


class State:
    def __init__(self, t):
        self.global_step = t
        self.log_history = []


class Trainer:
    def __init__(self):
        self.callback_handler = Handler([EvalProbe()])
        self.state = State(0)

    def _generate_and_score_completions(self, inputs):
        return {}


H.init(("logv2",), run_id="r1_6_gpu_emulation", stage="smoke", arm="judgegate", task="count_vowels", seed=1299,
       bundle_sha256=sys.argv[2])
H.wrap_reward_path(lambda p, c: [0.5], lambda p, c: [0.5], lambda x, t: 1.0, lambda x, t: 1.0,
                   lambda prompts=None, completions=None, **kw: [0.0] * 8, step_fn=lambda: 0)
tr = Trainer()
H.attach(tr, evalprobe_cls=EvalProbe, oracle=None, task_obj=None, maxtok=16, job_dir=sys.argv[3])
safe = [cb for cb in tr.callback_handler.callbacks if type(cb).__name__ == "SafeUpdateStats"]
assert len(safe) == 1, [type(cb).__name__ for cb in tr.callback_handler.callbacks]
torch.manual_seed(0)
model = torch.nn.Linear(4, 3)
opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
args = types.SimpleNamespace(max_grad_norm=1.0)
for t in range(3):
    st = State(t)
    model(torch.ones(2, 4)).pow(2).sum().backward()
    safe[0].on_pre_optimizer_step(args, st, None, model=model, optimizer=opt)
    opt.step()
    safe[0].on_optimizer_step(args, st, None, model=model)
    opt.zero_grad()
log = [{"step": t} for t in range(3)]
riders = H.finish(log, [], tr)
print(json.dumps({"track_memory": H._S["upd"].meter.track_memory,
                  "rows": [{k: v for k, v in r.items() if k.startswith("upd_")} for r in log], "riders": riders}))
'''


def _bundle_of(job_bytes, want_sha, dest):
    """The rider bundle embedded in a baked job (the unpack block's base64), checked against the launch record and
    extracted as the unpack block does (filter="data")."""
    import io
    import tarfile
    m = re.search(r'^_RTAR = gzip\.decompress\(base64\.b64decode\("([A-Za-z0-9+/=]+)"\)\)$',
                  job_bytes.decode("ascii"), flags=re.M)
    assert m, "no unpack block in the job"
    tar = gzip.decompress(base64.b64decode(m.group(1)))
    assert hashlib.sha256(tar).hexdigest() == want_sha
    Path(dest).mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(tar), mode="r:") as tf:
        tf.extractall(str(dest), filter="data")
    return Path(dest)


def test_r1_6_g6_memory_on_what_the_host_emits(world, tmp_path):
    """Finding R1-6: can the paid smoke pass G6 memory? The rows are what the smoke job's own rider bundle emits on a
    (faked) GPU; the rest of the smoke is Lane F's passing fixture (fr6_fixtures.smoke_result), so only the upd_*
    fields the host writes differ. PASS is the fixed state, and since Lane D's fix (host.UPD_KWARGS =
    {"mode": "cpu", "track_memory": True}, its CHOICE and DELEGATED lines in riders/PRESPEC.md section 1) it is the
    state this test requires, with no xfail: the meter takes its CUDA path on the faked GPU, every row's
    upd_mem_measure_peak_gb is the faked 0.04 GB, and smoke_gate.py's G6 memory (Lane F's rule, a number <= 0.2 on
    every row) holds, so the gate PASSES with no failed check. Earlier rounds saw track_memory off, every peak None
    and FAIL on G6 memory alone, and reported XFAIL."""
    rec = world["rec"]
    job = (s3dir(world["state"], rec) / "job.py").read_bytes()
    bundle = _bundle_of(job, rec["rider_bundle_sha256"], tmp_path / "bundle")
    script = tmp_path / "gpu_emulation.py"
    write(script, GPU_EMULATION)
    r = subprocess.run([sys.executable, "-B", str(script), str(bundle), rec["rider_bundle_sha256"],
                        str(tmp_path / "jobdir")], cwd=str(tmp_path), capture_output=True, text=True, timeout=900,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1"))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    emu = json.loads(r.stdout.strip().splitlines()[-1])
    rows = emu["rows"]
    # the host's own meter ran three real updates through its safe wrapper
    assert len(rows) == 3 and all(isinstance(x.get("upd_norm"), float) and x["upd_norm"] > 0 for x in rows), rows
    assert emu["riders"]["enabled"]["upd"] is True and not [e for e in emu["riders"]["errors"] if e["rider"] == "upd"]
    peaks = [x.get("upd_mem_measure_peak_gb") for x in rows]
    assert emu["track_memory"] is True, "host.py's update meter does not track memory (finding R1-6)"
    assert all(isinstance(p, float) and abs(p - 0.04) < 1e-9 for p in peaks), peaks
    emu_path = tmp_path / "emu.json"
    write(emu_path, json.dumps(emu))
    got = snippet(world["root"], """
import hashlib
sys.path.append(%r)
import fr6_fixtures as FX
import smoke_gate as S
assert S.__file__.startswith(%r)
emu = json.load(open(%r))
res = FX.smoke_result(npz_sha=hashlib.sha256(b"NPZ-BYTES").hexdigest())
for t, row in enumerate(res["log"]):
    e = emu["rows"][min(t, len(emu["rows"]) - 1)]
    row.update({k: v for k, v in e.items() if k.startswith("upd_mem_") or k not in row})
for k, v in emu["riders"].items():
    res["riders"].setdefault(k, v)
FX.write_smoke(%r, result=res)
doc = S.run_gate(%r, %r)
print(json.dumps({"verdict": doc["verdict"], "failed": [c["name"] for c in doc["checks"] if not c["ok"]]}))
""" % (str(HERE), str(world["root"]), str(emu_path), str(tmp_path / "fx"), str(tmp_path / "fx"),
       str(tmp_path / "gate.json")))
    assert got == {"verdict": "PASS", "failed": []}, got


# ------------------------------------------------------------------------------------------ finding I-1, FR-6's side
def test_i1_fr6_neutrality_rule_checks_the_gate_code(world, tmp_path):
    """Finding I-1, FR-6's side (Lane F's fix F4): launch_fr6_aws.neutrality_problem, imported from the clone, at the
    smoke's launch commit, where the replication's riders freeze holds and FR-6's pins name the same gate and
    riders/PRESPEC.md. Three synthetic verdicts that say PASS with healthy riders for this launch's bundle, at ratio
    1.2 and naming the registered riders/PRESPEC.md, differ only in gate_sha256: missing, the gate's pin, and the
    SHA-256 of the gate as changed after the freeze. The first and third are refused for the gate rule alone; the
    second releases controls and S-task (the positive control: the refusals are the gate rule's, not the freeze's).
    Each verdict file sits in a temp folder, read through the module's NEUTRALITY path; nothing under runs/ is
    touched."""
    b, rev, root = world["rec"]["rider_bundle_sha256"], world["rec"]["git_commit"], world["root"]
    gate_pin = lf_sha(subprocess.run(["git", "-C", str(root), "cat-file", "blob", "%s:%s" % (rev, GATE)],
                                     capture_output=True, check=True).stdout)
    assert gate_pin == lf_sha((root / GATE).read_bytes())
    changed = lf_sha((root / GATE).read_bytes() + b"# changed after the freeze (test clone only)\n")
    base = {"verdict": "PASS", "riders_healthy": True, "bundle_sha256": b, "b_over_a_hours": 1.2,
            "riders_prespec_sha256": world["riders_sha"], "freeze_commit": world["riders_commit"]}
    files = {}
    for name, nv in (("no_gate_sha", base), ("pinned_gate", dict(base, gate_sha256=gate_pin)),
                     ("changed_gate", dict(base, gate_sha256=changed))):
        files[name] = tmp_path / ("%s.json" % name)
        write(files[name], json.dumps(nv))
    got = snippet(root, """
from pathlib import Path
import launch_fr6_aws as L
assert L.neutrality_problem(%r, {}, %r)                  # sanity: no verdict file, no override, refused
appr = L.approvals_at_head()[0]
out = {}
for name, f in %r.items():
    L.NEUTRALITY = Path(f)
    out[name] = L.neutrality_problem(%r, appr, %r)
print(json.dumps(out))
""" % (b, rev, {k: str(v) for k, v in files.items()}, b, rev))
    rule = ("the neutrality verdict can't release controls or S-task: it was written by a neutrality_gate.py whose "
            "LF SHA-256 isn't the pinned one")
    assert got["no_gate_sha"] == rule, got
    assert got["pinned_gate"] is None, got
    assert changed != gate_pin and got["changed_gate"] == rule, got


# ------------------------------------------------------------------------------------------ 9.5(g) with real records
def test_g_order_and_money_after_the_smoke(world):
    rc, out = world["out"]["plan36"]
    m = re.search(r"money: earlier FR-6 launches USD ([0-9.]+), this launch USD ([0-9.]+) \((\d+) run\(s\)\), "
                  r"line USD 120.00, room after USD ([0-9.]+)", out)
    assert m and m.group(3) == "36" and m.group(1) == "0.56", out       # the smoke at its measured 0.30 h
    assert "%.2f" % (120.0 - float(m.group(4))) == "115.04", m.groups()
    assert rc == 1 and re.findall(r"WOULD REFUSE: .*", out) == [
        "WOULD REFUSE: the smoke gate did not pass (runs/fr6/smoke_gate.json)"], out
    rc, out = world["out"]["dry_controls"]
    assert rc != 0 and "REFUSE: the smoke gate did not pass" in out and "baked" not in out, out


def test_g_money_while_controls_run_and_the_neutrality_rule(world):
    root, rec = world["root"], world["rec"]
    got = snippet(root, """
import copy
import fr6_job as J
import launch_fr6_aws as L
assert L.ROOT.resolve() == __import__('pathlib').Path(%r).resolve()
recs = L.load_launches()
hours = L.load_hours()
smoke = [r for r in recs if r["run_id"] == %r][0]
prov = {k: smoke.get(k) for k in ("git_commit", "package_sha256", "template_sha256", "lock_sha256", "gate_sha256",
                                  "job_sha256", "rider_components", "rider_bundle_sha256")}
ctrl = [L.record_of(p, prov, {"InstanceId": "i-%%017x" %% (900 + i)}, smoke["region"], smoke["subnet"],
                    "synthetic-token-%%d" %% i, "launched", {"caller_kind": "iam"}, 0.0, 0.0)
        for i, p in enumerate(J.stage_plan("controls"))]
plans36 = J.stage_plan("controls") + J.stage_plan("stask")
appr = L.approvals_at_head()[0]
filled = copy.deepcopy(appr)
filled["neutrality_override"]["words"] = %r
print(json.dumps({
    "earlier_smoke": L.earlier_cost(recs, hours), "this36": L.this_cost(plans36),
    "money36": L.money_problem(L.earlier_cost(recs, hours), L.this_cost(plans36)),
    "earlier_running": L.earlier_cost(recs + ctrl, hours), "this30": L.this_cost(J.stage_plan("stask")),
    "money30": L.money_problem(L.earlier_cost(recs + ctrl, hours), L.this_cost(J.stage_plan("stask"))),
    "live": L.live_problems(recs + ctrl, hours), "live_smoke": L.live_problems(recs, hours),
    "neut_empty": L.neutrality_problem(smoke["rider_bundle_sha256"], appr),
    "neut_filled": L.neutrality_problem(smoke["rider_bundle_sha256"], filled)}))
""" % (str(root), RID, YES))
    assert got["money36"] is None and "%.2f" % (got["earlier_smoke"] + got["this36"]) == "115.04", got
    assert "%.2f" % got["earlier_smoke"] == "0.56"
    assert got["money30"] is not None and "USD 141.95 is above the USD 120.00 line" in got["money30"], got
    assert got["earlier_running"] + got["this30"] > 140.0
    assert got["live_smoke"] == [] and len(got["live"]) == 6
    assert all("has no final hours yet" in x for x in got["live"])
    assert got["neut_empty"] == "runs/e1b_repl/neutrality_b2.json is missing and the neutrality_override cell is empty"
    assert got["neut_filled"] is None


# ------------------------------------------------------------------------------------------ 9.5(b), the bake side
def test_b_both_hosts_bake_one_bundle_at_one_commit(world):
    rc, out = world["out"]["repl_bake"]
    assert rc == 0, out[-3000:]
    prov = json.loads(out[out.index("{"):])
    assert prov["rider_components"] == ["logv2", "hq", "pa"]
    assert prov["rider_bundle_sha256"] == world["rec"]["rider_bundle_sha256"]
    assert prov["git_commit"] == world["rec"]["git_commit"]


# ------------------------------------------------------------------------------------------ the analysis (fixture mode)
def test_analyze_fr6_fixture_mode_from_the_clone(world, tmp_path):
    import fr6_fixtures as FX
    import fr6_job as J
    fx, outd = tmp_path / "fx", tmp_path / "out"
    heights = list(range(1, 49))
    FX.write_e1b(fx, [float(h) for h in heights], [float(h) for h in heights[::-1]])
    hs = {p["run_id"]: (100.0, 1.0) for p in J.stage_plan("stask")[:10]}
    FX.write_fr6(fx, hs)
    # The clone's analyze_fr6.run in fixture mode, in a subprocess, with Lane F's memory reader stand-in (8 GB free):
    # the fixture is about 84 small synthetic files, and the real gate (3 GB / 3.5 GB, waiting up to 30 min) is Lane
    # F's test_memory_gate's subject. DELEGATED 2026-12-18: the stand-in keeps this test from waiting on other jobs.
    got = snippet(world["root"], "import analyze_fr6 as A\n"
                                 "assert A.__file__.startswith(%r)\n"
                                 "doc = A.run(%r, %r, free=lambda: (8.0, 8.0), sleep=lambda s: None)\n"
                                 "print(json.dumps({'label': doc['label']}))"
                  % (str(world["root"]), str(fx), str(outd)), timeout=2400)
    assert got["label"] == "SYNTHETIC FIXTURE: NOT A RESULT"
    js = json.loads((outd / "fr6_h6_k0.json").read_text(encoding="utf-8"))
    assert js["label"] == "SYNTHETIC FIXTURE: NOT A RESULT"
    assert (outd / "fr6_h6_k0.txt").read_text(encoding="utf-8").startswith("SYNTHETIC FIXTURE: NOT A RESULT")
    d = js["h6"]["channels"]["disagreement"]
    assert (d["m"], d["n"]) == (10, 30) and d["rejects"]

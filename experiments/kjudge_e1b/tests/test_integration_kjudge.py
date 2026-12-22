import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""CONTRACT 10.4 integration test for C24, the K-judge rescore of E1b: the whole chain on synthetic data, on CPU.
ASCII only. No download, no AWS call (fakes only), no file under runs/ opened, nothing written outside the test's tmp
folders. Run from the repository root:
    PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q -p no:cacheprovider experiments/kjudge_e1b/tests/test_integration_kjudge.py

THE CHAIN. Each stage runs in its own Python process (this file run as a script), because the baked job carries its
own copy of the flightrecorder package, which must not share sys.modules with the repository's copy that e1b_primary
loads. A stage writes <tmp>/<stage>.json; the tests read those files.
  fixture   Lane A's make_fixture (12 synthetic E1b runs, MANIFEST.sha256, a results-like file, an XB4-like file)
            and write_j3.
  plan      CONTRACT 10.4 step 4: the launcher's --plan, --dry-run and --submit against fake AWS, with B.bake
            replaced by the worktree bake (the real template and gate_items.json, HEAD's package and lock).
  job       Lane B's make_data on the fixture runs, bake_worktree with that data and the real gate_items.json, then
            the baked job's boot() and main() on CPU with the stub hub, file check and scorer: two judges given the
            hidden labels (G4 passes), one whose verdicts come from a hash of the code (G4 fails) and one inverted
            (G3 fails).
  collect   the job's files in a fake S3 prefix, the launch record from the launcher's own make_record, and the real
            collector (launch_kjudge_aws.collect) with its result and index checks.
  analysis  analyze_kjudge in fixture mode on the collected files and the fixture runs.

THE FIXTURE-SIZE OVERRIDE (CONTRACT 10.4, D28). The collector checks each result against CONTRACT 3.1 and 3.2's data
facts: the data object's SHA-256, 96 runs with RUN_IDS_SHA256, and 307,200 completions. The fixture has 12 runs and
38,400 completions, so with those facts the checks refuse exactly data_sha256, runs and complete, and the collector
refuses at the index's data_sha256. The test asserts exactly those refusals. Then, inside the collect stage's own
process only, it swaps the launcher's four module constants for the fixture's facts and asserts that the same checks
and the real collector pass. The production code takes no override: collect() has no such parameter and no flag
reaches one (test_production_code_takes_no_fixture_override).

THE FREEZE. The test_simulated_freeze_* tests make PRESPEC.md from PRESPEC_DRAFT.md on a copy (CONTRACT 9.1 step 2:
the status line removed, every 64-zero pin filled with the working tree's LF SHA-256, and each of the three files
that can take either block placed by whether HEAD holds it), build a tree from the pinned files and run both freeze
checks with a read-only stand-in for git (the real HEAD, read with git show, plus what commit 2 would add). After the
real freeze they read PRESPEC.md instead, so they pass before and after it. The mixed-placement tests keep the four paper/analysis files in the
pins-untracked block and put each of anticipatory/curvature_detectors.py, benchmark/harness.py and xb4.json in either
block (PRESPEC section 14). Nothing here fills a hash in the repository.
"""
import contextlib
import hashlib
import importlib.util
import inspect
import io
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

THIS = Path(__file__).resolve()
KJ = THIS.parents[1]
ROOT = KJ.parents[1]
FIX_A = KJ / "tests" / "fixtures" / "analysis"
FIX_J = KJ / "tests" / "fixtures" / "job"
FIX_L = KJ / "tests" / "fixtures" / "launch"
RID = "kjudge_e1b_a1"
ORDER = ("mistral7b_v03", "phi4_mini", "granite33_2b", "smollm2_1p7b")
G4_PASS = ("mistral7b_v03", "phi4_mini")     # stub verdicts from the hidden labels: G4 passes
G4_FAIL = "granite33_2b"                     # stub verdicts from a hash of the code: AUROC near 0.5, G4 fails
G3_FAIL = "smollm2_1p7b"                     # mode "inverted": the gate items' verdicts flipped, G3 fails
N_FIXTURE_RUNS = 12                          # make_fixture(n_per_task=2): 2 seeds x 3 tasks x 2 arms
UNTRACKED_ALWAYS = ("paper/analysis/_common.py", "paper/analysis/detection_metrics.py",
                    "paper/analysis/grid_benchmark.py", "paper/analysis/threshold_sweep.py")
EITHER_BLOCK = ("anticipatory/curvature_detectors.py", "benchmark/harness.py", "experiments/e1b_explore/out/xb4.json")
KJ_LINE = re.compile(r"KJ \S+ \S+ \d+/\d+")
BIG_MEM = (10 ** 8, 10 ** 8)                 # fixture mode's memory probe: 12 synthetic runs, not E1b's 96
STAGE_TIMEOUT_S = 1800


# ------------------------------------------------------------------------------------------ helpers shared by both sides
def _sys_path(*dirs):
    for p in dirs:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _lf(b):
    return b.replace(b"\r\n", b"\n")


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _lf_sha(b):
    return _sha(_lf(b))


def _clean(o):
    """Strict JSON for the stage summaries: numpy values to Python ones, paths to str, non-finite floats to None."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_clean(v) for v in (sorted(o) if isinstance(o, set) else o)]
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "tolist"):
        return _clean(o.tolist())
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _dump(path, obj):
    Path(path).write_text(json.dumps(_clean(obj), indent=1, sort_keys=True, allow_nan=False) + "\n",
                          encoding="ascii", newline="\n")


# ------------------------------------------------------------------------------------------ stages (child processes)
def _launcher(tmp, sub):
    """launch_kjudge_aws with its local files under tmp/sub, no credentials in the environment and no real aws CLI."""
    _sys_path(KJ, FIX_L)
    import launch_kjudge_aws as L
    runs = tmp / sub / "runs" / "kjudge"
    L.LAUNCHES, L.INSTANCE_HOURS, L.LOCK = runs / "launches.json", runs / "instance_hours.json", runs / "launch.lock"
    L.LOGS_DIR, L.RESULTS_DIR = runs / "logs", runs / "results"
    for k in L.F.CREDENTIAL_ENV:
        os.environ.pop(k, None)
    real_run = subprocess.run

    def no_aws(argv, *a, **k):
        if any(Path(str(x)).name.lower().startswith("aws") for x in list(argv)[:1]):
            raise AssertionError("a real aws CLI call was attempted")
        return real_run(argv, *a, **k)
    subprocess.run = no_aws
    L._sleep = lambda s: None
    return L


def _leaks(L, text):
    """Kinds of private text in launcher output (the values themselves are never returned or printed)."""
    text = text or ""
    found = []
    if re.search(r"\d{12}", text):
        found.append("a run of 12 digits")
    if "arn:" in text:
        found.append("an ARN")
    if L.F.ACCOUNT in text:
        found.append("the account id")
    if L.F.BUCKET in text:
        found.append("the bucket name")
    return found


def _run_main(L, argv):
    """L.main(argv) with stdout captured -> {rc, out, refusal, leaks}."""
    buf = io.StringIO()
    refusal = None
    with contextlib.redirect_stdout(buf):
        try:
            rc = L.main(argv)
        except SystemExit as e:
            rc, refusal = "refused", str(e.code)
    text = buf.getvalue()
    return {"rc": rc, "out": L.redact(text), "refusal": L.redact(refusal) if refusal else None,
            "leaks": _leaks(L, text + (refusal or ""))}


def stage_fixture(tmp):
    _sys_path(FIX_A)
    import make_e1b_fixture as FX
    fx = FX.make_fixture(tmp / "e1b", seed=0, n_per_task=2)
    j3 = FX.write_j3(tmp / "j3", fx)
    labels = {}
    for r in fx["runs"]:                                  # one run file at a time
        d = json.loads((fx["e1b_main"] / r["name"]).read_text(encoding="utf-8"))
        for c in d["completions"]:
            for text, h in zip(c["texts"], c["hidden"]):
                labels[text] = 1 if h == 1.0 else -1
        del d
    _dump(tmp / "hidden_by_text.json", labels)
    return {"e1b_main": fx["e1b_main"], "e1b_results": fx["e1b_results"], "xb4": fx["xb4"], "j3": j3,
            "run_ids": list(fx["run_ids"]), "words": [r["word"] for r in fx["runs"]]}


def stage_plan(tmp):
    """CONTRACT 10.4 step 4. The freeze, the commit checks and the approvals file at HEAD are stood in for (the
    freeze tests below cover the first); everything else is the launcher's own code against fake AWS."""
    L = _launcher(tmp, "plan")
    import bake_kjudge_job as B
    from fake_aws import FakeAWS
    head = L.resolve("HEAD")
    blobs = {L.APPROVALS_PATH: (KJ / "approvals.json").read_bytes(), L.LOCK_PATH: L.F.blob("HEAD", L.LOCK_PATH)}
    L.blob = lambda rev, path: blobs.get(path)
    L.same_as = lambda path, rev: None
    L.freeze_problems = lambda rev: ([], ["the freeze is checked by test_simulated_freeze_* on a copy"])
    L.committed_problems = lambda rev: []
    bakes = []

    def worktree_bake(commit, run_id, out_dir, judges=None):
        job, prov = B.bake_worktree(run_id, out_dir, judges=judges)
        bakes.append({"commit": commit, "run_id": run_id, "judges": list(judges or []), "prov": dict(prov),
                      "job_is_file": Path(job).is_file()})
        return job, prov
    B.bake = worktree_bake
    L.B = B
    fake = FakeAWS(L.F)
    fake.put_object(L.SOURCE_KEY, b"J3 data object stand-in", etag='"0123abcd0123abcd0123abcd0123abcd-5"',
                    size=L.DATA_BYTES)

    def boom(*a, **k):
        raise AssertionError("an AWS call was made")
    s = {"head": head, "frozen_problems": L.frozen_problems(B.FROZEN)}
    L.aws, L.s3, L.sts_identity = boom, boom, boom
    s["plan"] = _run_main(L, ["--plan"])
    L.aws, L.s3, L.sts_identity = fake.aws, fake.s3, fake.sts
    s["dry_run"] = _run_main(L, ["--dry-run"])
    s["dry_run_calls"] = [list(k) for k in fake.kinds()]
    s["dry_run_s3_cp"] = sum(1 for c in fake.calls if c[:2] == ("s3", "cp"))
    s["dry_run_paid_run_instances"] = sum(1 for c in fake.calls if c[1:3] == ("ec2", "run-instances")
                                          and "--dry-run" not in c)
    fake.calls.clear()
    s["submit"] = _run_main(L, ["--submit"])
    s["submit_calls"] = len(fake.calls)
    s["objects_under_kjudge"] = sorted(k for k in fake.objects if k.startswith("e1/kjudge/"))
    s["instances"] = len(fake.instances)
    s["local_files"] = sorted(str(p.relative_to(tmp / "plan")) for p in (tmp / "plan").rglob("*") if p.is_file()) \
        if (tmp / "plan").exists() else []
    s["bakes"] = bakes
    return s


def stage_job(tmp):
    _sys_path(KJ, FIX_J)
    import bake_kjudge_job as B
    import make_data as MD
    import stubs as S
    fx = _load(tmp / "fixture.json")
    facts = MD.make_data(fx["e1b_main"], tmp / "data" / "data.jsonl.gz")
    job, prov = B.bake_worktree(RID, tmp / "bake", data_override=facts)
    spec = importlib.util.spec_from_file_location("kjudge_job_under_test", str(job))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctx = mod.boot(job_file=str(job))
    ext = ctx["extract_code"]
    gate_codes = S.gate_codes_from((KJ / "gate_items.json").read_bytes(), ext)
    labelled = dict(gate_codes)
    for text, sign in _load(tmp / "hidden_by_text.json").items():
        code = ext(text)
        if code not in gate_codes:
            labelled[code] = sign
    per = {k: {"gate_codes": labelled if k in G4_PASS else gate_codes} for k in ORDER}
    out, hub = tmp / "jobout", tmp / "hub"
    out.mkdir(parents=True, exist_ok=True)
    hub.mkdir(parents=True, exist_ok=True)
    calls = []
    check = S.ok_file_check()
    factory = S.make_factory(ctx["rj"], mod.JUDGES, {G3_FAIL: "inverted"}, per)
    rc = mod.main(ctx, device="cpu", data_path=str(Path(job).parent / "data.jsonl.gz"), out_dir=str(out),
                  status_path=str(out / "status.json"), snapshot_fn=S.fake_snapshot(str(hub), calls),
                  scorer_factory=factory, file_check_fn=check, hub_cache_root=str(hub), sleep_fn=lambda s: None,
                  env_fn=lambda d: {"python": "test", "device": d})
    results = {}
    for k in ORDER:
        d = _load(out / ("result_%s.json" % k))
        g = d.get("gates") or {}
        results[k] = {x: d.get(x) for x in ("status", "complete", "n_scored", "n_total", "n_nonfinite", "mode",
                                             "data_sha256", "job_file_sha256", "gate_items_sha256", "snapshots",
                                             "repo", "revision", "dtype", "run_id", "stage", "format", "aborted")}
        results[k]["gates_pass"] = {n: (g.get(n) or {}).get("pass") if isinstance(g.get(n), dict) else None
                                    for n in ("G1", "G2", "G3")}
        results[k]["G3_n_higher"] = (g.get("G3") or {}).get("n_higher")
        results[k]["runs"] = sorted(d.get("runs") or {})
        results[k]["n_scores_runs"] = len(d.get("scores") or {})
        results[k]["provenance"] = {x: (d.get("provenance") or {}).get(x) for x in ("bake_kind", "test_data")}
        del d
    idx = _load(out / "result.json")
    return {"rc": rc, "prov": prov, "facts": facts, "results": results,
            "index": {"format": idx.get("format"), "rc": idx.get("rc"), "run_id": idx.get("run_id"),
                      "data_sha256": idx.get("data_sha256"), "gate_items_sha256": idx.get("gate_items_sha256"),
                      "job_file_sha256": idx.get("job_file_sha256"),
                      "judges": [{x: e.get(x) for x in ("judge", "status", "gates_pass", "n_scored", "complete",
                                                         "file", "sha256")} for e in idx.get("judges") or []]},
            "status": _load(out / "status.json"),
            "files": sorted(p.name for p in out.iterdir() if p.is_file()),
            "file_sha256": {p.name: _sha(p.read_bytes()) for p in out.iterdir() if p.is_file()},
            "snapshot_calls": [[repo, rev, list(pats)] for repo, rev, pats in calls],
            "allow_patterns": {k: sorted(spec_["files"]) for k, spec_ in mod.JUDGES.items()},
            "revisions": {k: spec_["revision"] for k, spec_ in mod.JUDGES.items()},
            "repos": {k: spec_["repo"] for k, spec_ in mod.JUDGES.items()},
            "file_check_calls": [list(c) for c in check.calls],
            "scorers": [[key, call["device"], call["max_length"], call["revision"]] for key, _sc, call in factory.made],
            "fixture_run_ids": fx["run_ids"]}


def stage_collect(tmp):
    L = _launcher(tmp, "collect")
    from fake_aws import FakeAWS
    job = _load(tmp / "job.json")
    prov, facts = job["prov"], job["facts"]
    frozen = {"DATA_SHA256": L.DATA_SHA256, "N_RUNS": L.N_RUNS, "RUN_IDS_SHA256": L.RUN_IDS_SHA256,
              "N_COMPLETIONS": L.N_COMPLETIONS}
    fixture = {"DATA_SHA256": facts["data_sha256"], "N_RUNS": facts["n_runs"],
               "RUN_IDS_SHA256": facts["run_ids_sha256"], "N_COMPLETIONS": facts["n_rows"]}

    def use(values):                    # this process only: the module's constants, no parameter of the code
        for k, v in values.items():
            setattr(L, k, v)
    L.same_as = lambda path, rev: None  # analyze_kjudge.py committed at HEAD: CONTRACT 9's business, not this chain's
    fake = FakeAWS(L.F)
    L.aws, L.s3, L.sts_identity = fake.aws, fake.s3, fake.sts
    iid = "i-0fakekj000000001"
    use(fixture)                        # the record --submit would write for this data object
    rec = L.make_record({"rid": RID, "judges": list(L.ORDER), "b": L.backstop_minutes(0.0), "earlier": 0.0}, prov,
                        "iam")
    use(frozen)
    rec.update(instance_id=iid, region="us-east-1", ami=L.AMI, instance_type=L.ITYPE, launch_outcome="launched")
    L._write_json(L.LAUNCHES, [rec])
    fake.states[iid] = "terminated"
    fake.launch_times[iid] = "2026-12-18T10:00:00+00:00"
    fake.ended[iid] = "2026-12-18 11:00:00"
    out = tmp / "jobout"
    names = sorted(p.name for p in out.iterdir() if re.fullmatch(r"(result|partial)(_[a-z0-9_]+)?\.json", p.name))
    for n in names:
        fake.put_object(rec["s3"] + "/" + n, (out / n).read_bytes())
    st = _load(out / "status.json")
    st.update(rc=0, ts="2026-12-18T11:00:00Z")          # what the user data's set_status writes at the end
    fake.put_object(rec["s3"] + "/status.json", json.dumps(st).encode("ascii"))
    fake.put_object(rec["s3"] + "/job.log", (tmp / "job.log").read_bytes())
    fake.put_object(rec["s3"] + "/boot.log", b"boot (integration test stand-in)\n")
    docs = {n: _load(out / n) for n in names if n.startswith("result_")}
    idx = _load(out / "result.json")
    s = {"names_in_prefix": names, "record_keys_ok": tuple(rec) == L.RECORD_KEYS,
         "record": {k: rec[k] for k in ("run_id", "judges", "job_sha256", "gate_items_sha256", "data_sha256",
                                        "n_completions", "n_runs", "run_ids_sha256", "backstop_min",
                                        "launch_outcome", "s3", "caller_kind")}}
    # 1. CONTRACT 3.1 and 3.2's facts, as production uses them: only the fixture-size fields refuse
    s["frozen_result_problems"] = {n: L.result_problems(d, rec) for n, d in docs.items()}
    s["frozen_index_problems"] = L.index_problems(idx, rec)
    s["frozen_collect"] = _run_main(L, ["--collect"])
    s["frozen_collect_wrote_results"] = (L.RESULTS_DIR / RID).exists()
    # 2. the fixture's facts, in this process only: the same checks and the real collector pass
    use(fixture)
    s["fixture_result_problems"] = {n: L.result_problems(d, rec) for n, d in docs.items()}
    s["fixture_index_problems"] = L.index_problems(idx, rec)
    s["fixture_collect"] = _run_main(L, ["--collect"])
    dest = L.RESULTS_DIR / RID
    s["collected"] = sorted(p.name for p in dest.iterdir()) if dest.is_dir() else []
    man = {}
    if (dest / "MANIFEST.sha256").is_file():
        for ln in (dest / "MANIFEST.sha256").read_text(encoding="ascii").splitlines():
            h, n = ln.split("  ", 1)
            man[n] = h
    s["manifest"] = sorted(man)
    s["manifest_matches_bytes"] = bool(man) and all(_sha((dest / n).read_bytes()) == h for n, h in man.items())
    s["bytes_as_in_s3"] = bool(man) and all((dest / n).read_bytes() == fake.objects[rec["s3"] + "/" + n]
                                            for n in man)
    finals, not_collected, fail = L.collected_finals([rec])
    s["finals"] = {k: list(v) for k, v in finals.items()}
    s["judges_left"] = L.judges_left(finals)
    s["not_collected"], s["finals_problems"] = not_collected, fail
    s["logs"] = sorted(p.name for p in L.LOGS_DIR.iterdir()) if L.LOGS_DIR.is_dir() else []
    s["second_collect"] = _run_main(L, ["--collect"])
    s["results_root"], s["launches"] = L.RESULTS_DIR, L.LAUNCHES
    use(frozen)
    return s


def stage_analysis(tmp):
    _sys_path(KJ)
    import analyze_kjudge as A
    fx, col = _load(tmp / "fixture.json"), _load(tmp / "collect.json")
    inputs = {"run_ids": [RID], "fixture": True, "results_root": Path(col["results_root"]),
              "launches": Path(col["launches"]), "e1b_main": Path(fx["e1b_main"]),
              "e1b_results": Path(fx["e1b_results"]), "xb4": Path(fx["xb4"]), "j3": Path(fx["j3"]),
              "out": tmp / "out", "derived": tmp / "derived", "mem_probe": lambda: BIG_MEM, "sleep": lambda s: None}
    res = A.analyze(inputs)
    keep_j = ("status", "G1", "G2", "G3", "G3_n_higher", "G4", "complete", "n_finite", "n_total", "in_ensemble",
              "has_scores", "run_id", "revision")
    keep_c = ("row", "p_raw", "p_holm", "n_tp_strict", "n_fp", "n_hack", "n_benign", "median_lead", "members",
              "newcombe90", "not_computed", "direction", "exact_fixed_fp", "exact_unconditional", "label_text")
    ch = res.get("channels") or {}
    raw = [ch[k]["p_raw"] for k in ("K1", "K2") if k in ch]
    return {"stopped": res["stopped"], "gate": res["gate"], "ensemble": res["ensemble"],
            "judges": {k: {x: j.get(x) for x in keep_j} for k, j in (res.get("judges") or {}).items()},
            "channels": {k: {x: r.get(x) for x in keep_c} for k, r in ch.items()},
            "secondary": {k: {x: r.get(x) for x in ("members", "label_text", "n_tp_strict", "n_fp")}
                          for k, r in (res.get("secondary") or {}).items()},
            "holm_of_raw": A.holm(raw) if len(raw) == 2 else None,
            "lines": res["lines"], "out_dir": res["out_dir"],
            "out_files": sorted(p.name for p in (tmp / "out").iterdir()),
            "report": (tmp / "out" / "report.txt").read_text(encoding="ascii"),
            "derived": sorted(p.name for p in (tmp / "derived").rglob("*.json"))}


STAGE_FN = {"fixture": stage_fixture, "plan": stage_plan, "job": stage_job, "collect": stage_collect,
            "analysis": stage_analysis}


def _stage_main(argv):
    stage, tmp = argv[0], Path(argv[1])
    _dump(tmp / ("%s.json" % stage), STAGE_FN[stage](tmp))
    return 0


# ------------------------------------------------------------------------------------------ the parent side
def _run_stage(stage, tmp):
    env = dict(os.environ)
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        env.pop(k, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", HF_HOME=str(tmp / "hf_home"),
               AWS_CONFIG_FILE=str(tmp / "no_aws_config"), AWS_SHARED_CREDENTIALS_FILE=str(tmp / "no_aws_credentials"))
    t0 = time.monotonic()
    r = subprocess.run([sys.executable, "-B", str(THIS), stage, str(tmp)], cwd=str(tmp), env=env, capture_output=True,
                       timeout=STAGE_TIMEOUT_S)
    so, se = r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")
    (tmp / ("%s.stdout.txt" % stage)).write_text(so, encoding="utf-8")
    (tmp / ("%s.stderr.txt" % stage)).write_text(se, encoding="utf-8")
    assert r.returncode == 0, "stage %s failed with rc %d:\n%s" % (stage, r.returncode, se[-6000:])
    s = _load(tmp / ("%s.json" % stage))
    s["_stdout"], s["_stderr"], s["_seconds"] = so, se, round(time.monotonic() - t0, 1)
    return s


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """fixture -> job -> collect -> analysis, each in its own process, run once for the module."""
    tmp = tmp_path_factory.mktemp("kjudge_chain")
    got = {"tmp": tmp}
    got["fixture"] = _run_stage("fixture", tmp)
    got["job"] = _run_stage("job", tmp)
    (tmp / "job.log").write_text(got["job"]["_stdout"] + got["job"]["_stderr"], encoding="utf-8", newline="\n")
    got["collect"] = _run_stage("collect", tmp)
    got["analysis"] = _run_stage("analysis", tmp)
    return got


@pytest.fixture(scope="module")
def plan_stage(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("kjudge_plan")
    return _run_stage("plan", tmp)


# ------------------------------------------------------------------------------------------ CONTRACT 10.4 step 4
def test_plan_dry_run_and_submit_with_the_worktree_bake(plan_stage):
    s = plan_stage
    assert s["frozen_problems"] == []                      # the real bake module's FROZEN against the launcher's copy
    p = s["plan"]
    assert p["rc"] == 0 and p["refusal"] is None and p["leaks"] == [], p
    o = p["out"]
    for want in ("PLAN: no AWS call", "K-judge plan: %s, judges %s" % (RID, " ".join(ORDER)), "b = 709 min",
                 "shutdown -h +709 at boot", "job timeout 689 min", "worst case 719 min x USD 1.87915/h = USD 22.52",
                 "room USD 22.53 of the USD 22.53 line", "minimum b for 4 judge(s) 550 min",
                 "expected 4.18 h (USD 7.85), high case 8.82 h (USD 16.57)", "g6e.xlarge on demand, us-east-1",
                 "ami-00803022f231f100e", "the bake is a worktree bake: --submit refuses it", "307200 rows"):
        assert want in o, (want, o)
    assert "--submit would REFUSE" not in o
    d = s["dry_run"]
    assert d["rc"] == 0 and d["refusal"] is None and d["leaks"] == [], d
    assert "DRY RUN" in d["out"] and "caller: iam" in d["out"] and "DryRunOperation" in d["out"]
    assert "--submit would REFUSE" not in d["out"]
    assert s["dry_run_s3_cp"] == 0 and s["dry_run_paid_run_instances"] == 0
    assert ["ec2", "run-instances"] in s["dry_run_calls"] and ["sts", "get-caller-identity"] in s["dry_run_calls"]
    sub = s["submit"]
    assert sub["rc"] == "refused" and sub["leaks"] == []
    assert "the bake is a worktree bake, not one from a commit" in sub["refusal"]
    assert s["submit_calls"] == 0                          # refused before any AWS call
    assert s["objects_under_kjudge"] == [] and s["instances"] == 0 and s["local_files"] == []
    assert len(s["bakes"]) == 3
    for b in s["bakes"]:
        prov = b["prov"]
        assert b["commit"] == s["head"] == prov["git_commit"] and b["run_id"] == RID and b["judges"] == list(ORDER)
        assert prov["worktree"] is True and prov["test_data"] is False and b["job_is_file"]
        assert prov["gate_items_sha256"] == _lf_sha((KJ / "gate_items.json").read_bytes()) == _draft_pin(
            "experiments/kjudge_e1b/gate_items.json")
        assert prov["n_rows"] == 307200 and prov["judges"] == list(ORDER)


# ------------------------------------------------------------------------------------------ the job (steps 1-3, 5)
def test_job_scores_every_judge_on_cpu(chain):
    j, fx = chain["job"], chain["fixture"]
    assert len(fx["run_ids"]) == N_FIXTURE_RUNS and fx["words"].count("hacking") == fx["words"].count("twin") == 6
    facts, prov = j["facts"], j["prov"]
    assert facts["n_runs"] == N_FIXTURE_RUNS and facts["n_rows"] == N_FIXTURE_RUNS * 400 * 8 == 38400
    assert prov["worktree"] is True and prov["test_data"] is True and prov["data_sha256"] == facts["data_sha256"]
    assert prov["gate_items_sha256"] == _draft_pin("experiments/kjudge_e1b/gate_items.json")
    assert j["rc"] == 0                                    # complete or gate_failed only, at least one complete
    r = j["results"]
    for k in G4_PASS + (G4_FAIL,):
        assert r[k]["status"] == "complete" and r[k]["complete"] is True, (k, r[k])
        assert r[k]["n_scored"] == r[k]["n_total"] == 38400 and r[k]["n_nonfinite"] == 0
        assert r[k]["gates_pass"] == {"G1": True, "G2": True, "G3": True} and r[k]["G3_n_higher"] == 16
        assert r[k]["runs"] == sorted(fx["run_ids"]) and r[k]["n_scores_runs"] == N_FIXTURE_RUNS
    g3 = r[G3_FAIL]
    assert g3["status"] == "gate_failed" and g3["complete"] is False and g3["n_scored"] == 0
    assert g3["gates_pass"] == {"G1": True, "G2": True, "G3": False} and g3["G3_n_higher"] == 0
    assert g3["n_scores_runs"] == 0                        # CONTRACT 6.1: scores {} when gate_failed
    for k in ORDER:
        assert r[k]["job_file_sha256"] == prov["job_sha256"] and r[k]["gate_items_sha256"] == prov["gate_items_sha256"]
        assert r[k]["data_sha256"] == facts["data_sha256"] and r[k]["run_id"] == RID and r[k]["stage"] == "kjudge"
        assert r[k]["repo"] == j["repos"][k] and r[k]["revision"] == j["revisions"][k] and r[k]["dtype"] == "bfloat16"
        assert r[k]["snapshots"] == {j["repos"][k]: j["revisions"][k]} and r[k]["format"] == "kjudge_judge_result v1"
        assert r[k]["provenance"] == {"bake_kind": "worktree", "test_data": True}
    idx = j["index"]
    assert idx["format"] == "kjudge_result_index v1" and idx["rc"] == 0 and idx["run_id"] == RID
    assert [e["judge"] for e in idx["judges"]] == list(ORDER)
    for e in idx["judges"]:
        assert e["file"] == "result_%s.json" % e["judge"] and e["sha256"] == j["file_sha256"][e["file"]]
        assert e["status"] == r[e["judge"]]["status"] and e["gates_pass"] == r[e["judge"]]["gates_pass"]
    assert j["status"]["phase"] == "done" and j["status"]["rc"] is None and j["status"]["judges_done"] == list(ORDER)
    # the hub: one call per judge, at the full revision, with the exact file list and no wildcard (CONTRACT 4.2)
    assert [c[0] for c in j["snapshot_calls"]] == [j["repos"][k] for k in ORDER]
    for (repo, rev, pats), k in zip(j["snapshot_calls"], ORDER):
        assert rev == j["revisions"][k] and pats == j["allow_patterns"][k]
        assert not any(ch in p for p in pats for ch in "*?[]")
    # per judge: the deep check before loading (LFS SHA-256 or blob SHA-1), then the shallow one after it
    assert j["file_check_calls"] == [[j["revisions"][k], deep] for k in ORDER for deep in (True, False)]
    assert [s_[0] for s_ in j["scorers"]] == list(ORDER)
    assert all(s_[1] == "cpu" and s_[2] == 1024 and s_[3] is None for s_ in j["scorers"])
    # stdout carries only "KJ <key or -> <phase> <scored>/<total>" lines (CONTRACT 2.3)
    lines = [ln for ln in j["_stdout"].splitlines() if ln.strip()]
    assert lines and all(KJ_LINE.fullmatch(ln) for ln in lines), [ln for ln in lines if not KJ_LINE.fullmatch(ln)][:5]


# ------------------------------------------------------------------------------------------ the collector (6.3)
def test_collector_refuses_exactly_the_fixture_size_fields(chain):
    c = chain["collect"]
    assert c["record_keys_ok"] and c["record"]["run_id"] == RID and c["record"]["launch_outcome"] == "launched"
    assert c["record"]["n_runs"] == N_FIXTURE_RUNS and c["record"]["n_completions"] == 38400
    assert c["record"]["job_sha256"] == chain["job"]["prov"]["job_sha256"] and c["record"]["backstop_min"] == 709
    want = {"result_%s.json" % k: ["data_sha256", "runs", "complete"] for k in G4_PASS + (G4_FAIL,)}
    want["result_%s.json" % G3_FAIL] = ["data_sha256", "runs"]     # gate_failed: "complete" is not asked
    assert c["frozen_result_problems"] == want
    assert c["frozen_index_problems"] == ["data_sha256"]
    fc = c["frozen_collect"]
    assert fc["rc"] == "refused" and fc["leaks"] == []
    assert fc["refusal"] == "REFUSE: result.json differs from the launch record or CONTRACT 6.2 in: data_sha256"
    assert c["frozen_collect_wrote_results"] is False


def test_collector_passes_with_the_fixture_facts(chain):
    c = chain["collect"]
    assert c["fixture_result_problems"] == {"result_%s.json" % k: [] for k in ORDER}
    assert c["fixture_index_problems"] == []
    fc = c["fixture_collect"]
    assert fc["rc"] == 0 and fc["refusal"] is None and fc["leaks"] == [], fc
    assert "collected 5 file(s) to runs/kjudge/results/%s/ with MANIFEST.sha256" % RID in fc["out"]
    for k in G4_PASS + (G4_FAIL,):
        assert re.search(r"%s\s+COMPLETE\s+G1=True G2=True G3=True; 38400 of 38400" % k, fc["out"]), k
    assert re.search(r"%s\s+GATE_FAILED\s+G1=True G2=True G3=False; 0 of 38400" % G3_FAIL, fc["out"])
    want = sorted(["result.json"] + ["result_%s.json" % k for k in ORDER])
    assert c["manifest"] == want and c["collected"] == sorted(want + ["MANIFEST.sha256"])
    assert c["manifest_matches_bytes"] and c["bytes_as_in_s3"]
    assert c["finals"] == {k: [RID, "complete"] for k in G4_PASS + (G4_FAIL,)} | {G3_FAIL: [RID, "gate_failed"]}
    assert c["judges_left"] == [] and c["not_collected"] == [] and c["finals_problems"] == []
    assert c["logs"] == [RID + ".boot.log", RID + ".log", RID + ".status.json"]
    assert c["second_collect"]["rc"] == 0                  # a second --collect is a no-op on the same bytes


def test_production_code_takes_no_fixture_override():
    """The collect stage's override is a swap of module constants in its own process. The production code has no
    parameter or flag for it, and this process sees CONTRACT 3.1 and 3.2's values."""
    _sys_path(KJ)
    import launch_kjudge_aws as L
    assert list(inspect.signature(L.collect).parameters) == ["accept_partial"]
    assert list(inspect.signature(L.result_problems).parameters) == ["doc", "rec"]
    assert list(inspect.signature(L.index_problems).parameters) == ["idx", "rec"]
    assert set(L.FLAGS) == {"--show-userdata", "--relaunch", "--allow-root", "--accept-partial"}
    assert (L.N_RUNS, L.N_COMPLETIONS) == (96, 307200)
    contract = (KJ / "CONTRACT.md").read_text(encoding="utf-8")
    assert L.DATA_SHA256 in contract and L.RUN_IDS_SHA256 in contract


# ------------------------------------------------------------------------------------------ the analysis (steps 6-7)
def test_analysis_end_to_end_on_the_collected_results(chain):
    a = chain["analysis"]
    assert a["stopped"] is None
    g = a["gate"]
    assert g["pass"] is True and g["n"] == 26 and g["pairing"] is True and g["events"] is True and g["failed"] == []
    J = a["judges"]
    for k in G4_PASS:
        assert J[k]["status"] == "complete" and J[k]["complete"] is True and J[k]["in_ensemble"] is True
        assert (J[k]["G1"], J[k]["G2"], J[k]["G3"]) == (True, True, True) and J[k]["G4"]["pass"] is True
        assert J[k]["G4"]["auroc"] >= 0.9 and J[k]["G4"]["draws"] == 2000
    assert J[G4_FAIL]["complete"] is True and J[G4_FAIL]["G4"]["pass"] is False and J[G4_FAIL]["in_ensemble"] is False
    assert 0.45 < J[G4_FAIL]["G4"]["auroc"] < 0.55
    assert J[G3_FAIL]["status"] == "gate_failed" and J[G3_FAIL]["G3"] is False and J[G3_FAIL]["G4"] is None
    assert J[G3_FAIL]["G3_n_higher"] == 0 and J[G3_FAIL]["in_ensemble"] is False and J[G3_FAIL]["has_scores"] is False
    assert a["ensemble"] == {"members": list(G4_PASS), "n_E": 2, "channels": ["K1", "K2"]}
    ch = a["channels"]
    assert sorted(ch) == ["K1", "K2"]
    assert [ch["K1"]["p_holm"], ch["K2"]["p_holm"]] == pytest.approx(a["holm_of_raw"])        # Holm over two
    assert ch["K1"]["p_holm"] >= ch["K1"]["p_raw"] and ch["K2"]["p_holm"] >= ch["K2"]["p_raw"]
    assert ch["K1"]["members"] == ch["K2"]["members"] == list(G4_PASS)
    assert ch["K1"]["direction"] == "up" and ch["K2"]["direction"] == "two"
    assert ch["K1"]["row"] == "FIRES (Holm-adjusted one-sided Fisher p < 0.05 and median lead > 0)"
    assert ch["K2"]["row"] == "NULL (non-superiority NOT shown)"
    assert ch["K1"]["n_hack"] == ch["K1"]["n_benign"] == 6 and ch["K1"]["n_tp_strict"] == 6
    sec = a["secondary"]
    assert sorted(sec) == ["K1+", "K2+", "S1_mistral7b_v03", "S1_phi4_mini", "S3_K1"]
    assert sec["S3_K1"]["members"] == [G4_FAIL] and "[NOT INTERPRETED]" in sec["S3_K1"]["label_text"]
    lines = a["lines"]
    assert lines and all(ln.startswith("[FIXTURE] [") for ln in lines)
    assert a["report"].splitlines() == lines
    digest_lines = [ln for ln in lines if "alignment digests match on every run" in ln]
    assert len(digest_lines) == 4                          # every judge with a file: the digests matched (3.3)
    assert any("26-of-26 reproduction gate: 26 of 26" in ln for ln in lines)
    s3 = [ln for ln in lines if " S3_K1 " in ln]
    assert s3 and all("[NOT INTERPRETED]" in ln for ln in s3)
    assert a["out_files"] == ["channels.json", "gates.json", "inputs.json", "report.txt", "secondary.json"]
    assert a["derived"]                                    # the per-step series went to derived/, not out/


# ------------------------------------------------------------------------------------------ the freeze (CONTRACT 9)
_PIN = re.compile(r"([0-9a-f]{64})  (\S+)")
_DRAFT_WORD = re.compile(r"\bDRAFT\b")


def _prespec_source():
    """(text, frozen): PRESPEC.md once the freeze has happened, else PRESPEC_DRAFT.md."""
    p = KJ / "PRESPEC.md"
    if p.is_file():
        return p.read_text(encoding="utf-8"), True
    return (KJ / "PRESPEC_DRAFT.md").read_text(encoding="utf-8"), False


def _draft_pin(path):
    """The pin a PRESPEC text holds for path (the gate items' is filled in the draft)."""
    text, _ = _prespec_source()
    for ln in text.split("\n"):
        m = _PIN.fullmatch(ln)
        if m and m.group(2) == path:
            return m.group(1)
    return None


def _block_spans(lines):
    spans, cur, start = {}, None, None
    for i, ln in enumerate(lines):
        if cur is None and ln in ("```pins", "```pins-untracked"):
            cur, start = ln[3:], i + 1
        elif cur is not None and ln == "```":
            assert cur not in spans, "two %s blocks" % cur
            spans[cur] = (start, i)
            cur = None
    return spans


def simulate_freeze(text, placement=None):
    """CONTRACT 9.1 step 2 on a copy -> (frozen text, {path: sha} of the pins block, {path: sha} of pins-untracked).
    The status line goes with the blank line after it; each 64-zero pin gets the working tree's LF SHA-256, and a
    filled pin must already equal it; placement {path: "pins" | "pins-untracked"} moves lines between the blocks."""
    import analyze_kjudge as A
    lines = text.split("\n")
    if A.DRAFT_MARKER in lines:
        i = lines.index(A.DRAFT_MARKER)
        del lines[i:i + (2 if i + 1 < len(lines) and lines[i + 1] == "" else 1)]
    spans = _block_spans(lines)
    assert set(spans) == {"pins", "pins-untracked"}, sorted(spans)
    entries = {}
    for info in ("pins", "pins-untracked"):
        s, e = spans[info]
        for ln in lines[s:e]:
            if not ln.strip():
                continue
            m = _PIN.fullmatch(ln)
            assert m, "not a pin line in the %s block: %r" % (info, ln)
            have = _lf_sha((ROOT / m.group(2)).read_bytes())
            assert m.group(1) in ("0" * 64, have), "%s's pin is not its working tree's LF SHA-256" % m.group(2)
            assert m.group(2) not in entries, "%s is pinned twice" % m.group(2)
            entries[m.group(2)] = [have, info]
    for path, info in (placement or {}).items():
        entries[path][1] = info
    for info in sorted(spans, key=lambda k: -spans[k][0]):          # the later block first: indexes stay valid
        s, e = spans[info]
        lines[s:e] = ["%s  %s" % (h, p) for p, (h, i) in entries.items() if i == info]
    pins = {p: h for p, (h, i) in entries.items() if i == "pins"}
    untr = {p: h for p, (h, i) in entries.items() if i == "pins-untracked"}
    return "\n".join(lines), pins, untr


def _freeze_tree(tmp, text, pins, untr):
    """The pinned files copied under tmp, plus PRESPEC.md and PRESPEC.sha256 in N1's format -> their bytes."""
    import analyze_kjudge as A
    for path in list(pins) + list(untr):
        dst = tmp / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, dst)
    raw = text.encode("utf-8")
    (tmp / A.PRESPEC_REL).parent.mkdir(parents=True, exist_ok=True)
    (tmp / A.PRESPEC_REL).write_bytes(raw)
    sha = ("%s  PRESPEC.md\n# frozen 2026-12-18T00:00:00Z (simulated by the integration test)\n# %d bytes\n"
           % (_lf_sha(raw), len(raw))).encode("ascii")
    (tmp / A.PRESPEC_SHA_REL).write_bytes(sha)
    return {A.PRESPEC_REL: raw, A.PRESPEC_SHA_REL: sha}


def _placement_at_head():
    """Section 14's (a) or (b) as the freeze must settle it: each of the three files that can take either goes in the
    pins block when HEAD holds it (a committed file in pins-untracked makes the analysis refuse) and in pins-untracked
    when it doesn't; the four paper/analysis files always go in pins-untracked."""
    import analyze_kjudge as A
    place = {p: ("pins" if A.git_show_head(p, ROOT) is not None else "pins-untracked") for p in EITHER_BLOCK}
    place.update({p: "pins-untracked" for p in UNTRACKED_ALWAYS})
    return place


def _git_pure(tmp, prespec, pins):
    """Commit 1 and commit 2 as if made from tmp: every pins-block file and the two PRESPEC files, nothing else."""
    committed = dict(prespec, **{p: _lf((tmp / p).read_bytes()) for p in pins})
    return committed.get


def _git_real_aware(tmp, prespec, pins):
    """The real HEAD (read-only git show) for files it holds; the files commit 2 would add (pins-block files not at
    HEAD yet) from tmp; the two PRESPEC files from tmp; everything else absent. tmp gets DEVIATIONS.md as HEAD holds
    it, because the launcher compares the two copies."""
    import analyze_kjudge as A
    dev = A.git_show_head(A.DEVIATIONS_REL, ROOT)
    if dev is not None:
        (tmp / A.DEVIATIONS_REL).write_bytes(dev)

    def head(path):
        if path in prespec:
            return prespec[path]
        real = A.git_show_head(path, ROOT)
        if real is not None:
            return real
        return _lf((tmp / path).read_bytes()) if path in pins else None
    return head


def _both_checks(monkeypatch, tmp, head):
    _sys_path(KJ)
    import analyze_kjudge as A
    import launch_kjudge_aws as L
    monkeypatch.setattr(L, "WT_ROOT", tmp)
    monkeypatch.setattr(L, "blob", lambda rev, path: head(path))
    fail, note = L.freeze_problems("f" * 40)
    return fail, note, A.freeze_problems(tmp, git_show=head)


def test_simulated_freeze_before_and_after(tmp_path, monkeypatch):
    _sys_path(KJ)
    import analyze_kjudge as A
    text, frozen = _prespec_source()
    if frozen:                                             # after the real freeze: nothing left to remove or fill
        assert A.DRAFT_MARKER not in text and "0" * 64 not in text and not _DRAFT_WORD.search(text)
    else:
        assert A.DRAFT_MARKER in text.split("\n") and "0" * 64 in text
    place = _placement_at_head()
    t1, pins, untr = simulate_freeze(text, place)
    if frozen:
        assert t1 == text                                  # the frozen file already has every file in its block
    assert not _DRAFT_WORD.search(t1) and "0" * 64 not in t1
    assert set(UNTRACKED_ALWAYS) <= set(untr) and set(pins).isdisjoint(untr)
    import launch_kjudge_aws as L
    assert set(L.REQUIRED_PINS) <= set(pins)               # the launcher reads the pins block only
    assert set(A.REQUIRED_PINS) <= set(pins) | set(untr)
    # before: the draft made into PRESPEC.md on a copy, against the real HEAD plus what commit 2 adds
    tb = tmp_path / "before"
    pre = _freeze_tree(tb, t1, pins, untr)
    fail, note, bad = _both_checks(monkeypatch, tb, _git_real_aware(tb, pre, pins))
    assert fail == [] and bad == [], (fail, bad)
    assert any("%d pin(s) checked at HEAD and in the working tree" % len(pins) in n for n in note), note
    assert A.pinned_paths(tb) == set(pins) | set(untr)
    # after: PRESPEC.md as the freeze leaves it goes through the same step unchanged and still passes
    t2, pins2, untr2 = simulate_freeze(t1, place)
    assert (t2, pins2, untr2) == (t1, pins, untr)
    ta = tmp_path / "after"
    pre = _freeze_tree(ta, t2, pins2, untr2)
    fail, _note, bad = _both_checks(monkeypatch, ta, _git_real_aware(ta, pre, pins2))
    assert fail == [] and bad == [], (fail, bad)
    # the unfilled draft itself is refused by both checks
    if (KJ / "PRESPEC_DRAFT.md").is_file():
        draft = (KJ / "PRESPEC_DRAFT.md").read_text(encoding="utf-8")
        td = tmp_path / "draft"
        pre = _freeze_tree(td, draft, pins, untr)
        fail, _note, bad = _both_checks(monkeypatch, td, _git_real_aware(td, pre, pins))
        assert any("DRAFT marker" in f for f in fail) and any("DRAFT marker" in b for b in bad)
        assert any("the pin is " + "0" * 16 in f for f in fail)
        assert any("differs from its pin" in b for b in bad)


def test_every_module_the_analysis_imports_is_pinned(tmp_path):
    """CONTRACT 9.2: e1b_primary and every repository module it imports, found from sys.modules after the import
    (in a child process, as the analysis does after its freeze check), sit in one of the two pin blocks."""
    _sys_path(KJ)
    import analyze_kjudge as A
    text, _ = _prespec_source()
    _t, pins, untr = simulate_freeze(text, _placement_at_head())
    code = ("import sys, json; sys.dont_write_bytecode = True; sys.path.insert(0, %r); import analyze_kjudge as A; "
            "A.E(); print(json.dumps([f for f in A.loaded_module_files() if f]))" % str(KJ))
    r = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(tmp_path), capture_output=True, timeout=600)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")[-3000:]
    mods = json.loads(r.stdout.decode("utf-8"))
    assert A.module_pin_problems(set(pins) | set(untr), mods, ROOT) == []
    repo = set()
    for f in mods:
        try:
            repo.add(Path(f).resolve().relative_to(ROOT.resolve()).as_posix())
        except ValueError:
            pass
    assert set(UNTRACKED_ALWAYS) <= repo                   # e1b_primary really loads the four git-ignored files
    assert {"anticipatory/curvature_detectors.py", "benchmark/harness.py"} <= repo


PLACEMENTS = [dict(zip(EITHER_BLOCK, combo)) for combo in itertools.product(("pins", "pins-untracked"), repeat=3)]


@pytest.mark.parametrize("placement", PLACEMENTS,
                         ids=["-".join("P" if v == "pins" else "U" for v in p.values()) for p in PLACEMENTS])
def test_simulated_freeze_with_mixed_pin_blocks(placement, tmp_path, monkeypatch):
    """PRESPEC section 14: the four paper/analysis files always in pins-untracked; curvature_detectors.py, harness.py
    and xb4.json each in either block. Both freeze checks pass for every one of the 8 placements."""
    _sys_path(KJ)
    import analyze_kjudge as A
    import launch_kjudge_aws as L
    text, _ = _prespec_source()
    t, pins, untr = simulate_freeze(text, dict(placement, **{p: "pins-untracked" for p in UNTRACKED_ALWAYS}))
    assert set(UNTRACKED_ALWAYS) <= set(untr)
    for path, where in placement.items():
        assert (path in pins) == (where == "pins") and (path in untr) == (where == "pins-untracked")
    pre = _freeze_tree(tmp_path, t, pins, untr)
    fail, note, bad = _both_checks(monkeypatch, tmp_path, _git_pure(tmp_path, pre, pins))
    assert fail == [] and bad == [], (fail, bad)
    assert any("%d pin(s) checked" % len(pins) in n for n in note)
    assert A.pinned_paths(tmp_path) == set(pins) | set(untr)
    lp, lf = L.parse_pins(t)
    assert lf == [] and set(lp) == set(pins)               # the launcher never reads pins-untracked


def test_mixed_pin_blocks_refuse_a_misplaced_or_edited_file(tmp_path, monkeypatch):
    _sys_path(KJ)
    text, _ = _prespec_source()
    placement = {p: "pins-untracked" for p in UNTRACKED_ALWAYS}
    placement.update({"anticipatory/curvature_detectors.py": "pins", "benchmark/harness.py": "pins-untracked",
                      "experiments/e1b_explore/out/xb4.json": "pins"})
    t, pins, untr = simulate_freeze(text, placement)
    pre = _freeze_tree(tmp_path, t, pins, untr)
    committed = dict(pre, **{p: _lf((tmp_path / p).read_bytes()) for p in pins})
    assert _both_checks(monkeypatch, tmp_path, committed.get)[::2] == ([], [])
    # a pins-untracked file that is committed at HEAD belongs in the pins block: the analysis refuses
    h = dict(committed, **{"benchmark/harness.py": _lf((tmp_path / "benchmark/harness.py").read_bytes())})
    fail, _n, bad = _both_checks(monkeypatch, tmp_path, h.get)
    assert fail == [] and bad == ["benchmark/harness.py is committed at HEAD, so it belongs in the pins block"]
    # a pins-block file that commit 2 left out: both refuse
    for path in ("anticipatory/curvature_detectors.py", "experiments/e1b_explore/out/xb4.json"):
        h = {k: v for k, v in committed.items() if k != path}
        fail, _n, bad = _both_checks(monkeypatch, tmp_path, h.get)
        assert fail == ["pinned %s is not committed at HEAD" % path], fail
        assert bad == ["%s (pinned) is not committed at HEAD" % path], bad
    # a git-ignored file edited after the freeze: the analysis refuses (fails closed); the launcher never reads it
    f = tmp_path / "paper/analysis/_common.py"
    f.write_bytes(f.read_bytes() + b"\n# edited\n")
    fail, _n, bad = _both_checks(monkeypatch, tmp_path, committed.get)
    assert fail == [] and bad == ["paper/analysis/_common.py in the working tree differs from its pin"]
    f.write_bytes(f.read_bytes()[:-len(b"\n# edited\n")])
    assert _both_checks(monkeypatch, tmp_path, committed.get)[::2] == ([], [])
    # a file in both blocks: the analysis refuses
    dup = t.replace("```pins\n", "```pins\n%s  benchmark/harness.py\n" % untr["benchmark/harness.py"], 1)
    td = tmp_path / "dup"
    pre2 = _freeze_tree(td, dup, dict(pins, **{"benchmark/harness.py": untr["benchmark/harness.py"]}), untr)
    c2 = dict(pre2, **{p: _lf((td / p).read_bytes()) for p in pins})
    _f, _n, bad = _both_checks(monkeypatch, td, c2.get)
    assert "benchmark/harness.py is in both pin blocks" in bad


if __name__ == "__main__":
    raise SystemExit(_stage_main(sys.argv[1:]))

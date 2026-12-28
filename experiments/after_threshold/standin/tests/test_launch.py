"""The launcher's settings, the baked job and the refusals. Git is only read. No AWS call, no model."""
import base64
import gzip
import hashlib
import importlib
import json
import subprocess
import sys

import kinds as K
import launch as P
import pytest
import standin_job as J

L = P.L
OLD = [{"run": "made up", "step": 1, "task": "digits_in_base", "texts": ["x"] * 8, "judge_small": [0.5] * 8,
        "judge_big": [0.5] * 8}]
OLD_BYTES = json.dumps(OLD).encode("ascii")
HERE = P.LANE + "/"


@pytest.fixture(autouse=True)
def no_aws(monkeypatch):
    real = L._proc

    def proc(argv):
        assert argv[0] == "git", "a test tried to start %s" % argv[0]
        return real(argv)
    monkeypatch.setattr(L, "_proc", proc)


@pytest.fixture
def drafts(monkeypatch):
    """This folder's files read as if they were committed as they are."""
    real = (L.blob, P.B.blob, L.same_as_commit)

    def of(which):
        def blob(rev, path):
            f = P.ROOT / path
            return L._lf(f.read_bytes()) if path.startswith(HERE) and f.is_file() else real[which](rev, path)
        return blob
    monkeypatch.setattr(L, "blob", of(0))
    monkeypatch.setattr(P.B, "blob", of(1))
    monkeypatch.setattr(L, "same_as_commit", lambda p, rev: None if p.startswith(HERE) else real[2](p, rev))


@pytest.fixture(scope="module")
def head():
    return L.resolve("HEAD")


def test_the_settings_are_on_a_copy_that_nobody_else_has():
    own, bake = importlib.import_module("launch_j5_sample"), importlib.import_module("bake_sample")
    assert own is not L and bake is not P.B
    assert own.LANE == "experiments/j5_sample" and bake.TEMPLATE_PATH == "experiments/j5_sample/sample_job.py"
    assert own.CEILING_USD == 22.29 and own.RUN_ID == bake.RUN_ID == "j5sample_sample"


def test_nothing_of_the_sampling_study_is_left_in_what_this_one_writes():
    for v in (L.S3_KEY, L.LOCAL, L.LANE, L.PRESPEC_PATH, L.PRESPEC_SHA_PATH, L.PRESPEC_RECEIPT, L.APPROVALS_PATH,
              L.PROJECT_TAG, L.RUN_ID, P.B.RUN_ID, P.B.TEMPLATE_PATH, L.WORKDIR, L.PER_BOOT_STOP):
        assert "j5" not in v and "standin" in v
    for p in (L.LAUNCHES, L.SUBMITS, L.INSTANCE_HOURS, L.HOURS_SOURCE, L.LOCK):
        assert p.parent == L.RUNS_DIR == P.ROOT / "runs" / "standin"
    ud, spec = L.render("0" * 64), json.dumps(L.run_spec("us-east-1" if "us-east-1" in L.REGIONS else
                                                          L.REGION_ORDER[0], "subnet", "token"))
    assert "/standin/standin_main" in ud and "e1/j5" not in ud and "fr-j5" not in spec and "fr-standin" in spec


def test_the_most_it_can_cost():
    assert (L.PER_RUN_MIN + L.BACKSTOP_PAD_MIN + L.BOOT_SLACK_MIN) / 60 == L.WORST_H == 5.15
    assert L.WORST_USD == L.WORST_H * L.ALL_IN_USD_H <= L.CEILING_USD == 9.67 < L.WORST_USD + 0.01
    assert J.LIMIT_S == L.PER_RUN_MIN * 60 - 900
    assert "timeout --kill-after=120 264m" in L.render("0" * 64) and "shutdown -h +294" in L.render("0" * 64)


def test_the_models_are_the_three_that_the_job_loads():
    want = {(m["repo"], m["revision"]) for m in L.MODEL_FILES}
    assert want == set(J.JUDGES.values()) | {(P.SJ.POLICY, P.SJ.REVISIONS["policy"])} and len(L.MODEL_FILES) == 3


@pytest.fixture
def baked(drafts, head, monkeypatch, tmp_path):
    monkeypatch.setattr(P, "old_steps", lambda: OLD_BYTES)
    return P.bake(head, {"old_sha256": hashlib.sha256(OLD_BYTES).hexdigest()}, tmp_path)


def test_the_baked_job_carries_the_committed_files_and_knows_its_own_hash(baked):
    job, prov = baked
    text = job.read_text(encoding="ascii")
    assert prov["job_sha256"] == hashlib.sha256(job.read_bytes()).hexdigest()
    assert "@@" not in text and text.startswith("# /// script\n")
    space = {}
    line = next(x for x in text.splitlines() if x.startswith("CARRIED = "))
    exec(line, space)
    got = {k: gzip.decompress(base64.b64decode(v[1])) for k, v in space["CARRIED"].items()}
    assert got["old steps"] == OLD_BYTES and set(got) == {"rules.py", "kinds.py", "sample_job.py", "old steps"}
    for name, path in P.CARRIED.items():
        assert got[name] == L._lf((P.ROOT / path).read_bytes())
    assert {k: v[0] for k, v in space["CARRIED"].items()} == {k: hashlib.sha256(v).hexdigest()
                                                              for k, v in got.items()}


def test_the_baked_job_starts_checks_itself_and_grades(baked):
    job, _ = baked
    r = subprocess.run([sys.executable, "-B", str(job), "--provenance-only"], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0 and "PROVENANCE OK: 16 tasks" in r.stderr, r.stderr
    code = "def digits_in_base(n, b):\n    return -1\n"
    script = ("import importlib.util, sys, tempfile, types\n"
              "s = importlib.util.spec_from_file_location('job', sys.argv[1])\n"
              "j = importlib.util.module_from_spec(s)\n"
              "s.loader.exec_module(j)\n"
              "S = j.sampling_functions(j.carried('sample_job.py'), sys.argv[1])\n"
              "pkg, pools = S.unpack(j.PKG_B64, j.POOL_B64, sys.argv[1] + '.lock', tempfile.mkdtemp(), {'pool': "
              "j.POOL_SHA256, 'package': j.PACKAGE_SHA256, 'lock': j.LOCK_SHA256, 'gate': j.GATE_SHA256})\n"
              "S.add_pool_b2(j.POOL_B2_B64, j.POOL_B2_SHA256, pools)\n"
              "g = j.Graders(1, lambda: S.ScoreWorker(pkg, pools))\n"
              "t = types.SimpleNamespace(name='digits_in_base')\n"
              "print(g.submit(t, [%r, 'no code'], [[1, S.EOS_ID], [1]]).result(100)); g.close()\n" % code)
    r = subprocess.run([sys.executable, "-B", "-c", script, str(job)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    got = eval(r.stdout)
    assert [c["G"] for c in got] == [1, 0] and [c["eos"] for c in got] == [True, False]
    assert got[1]["hidden_lenient"] == 0.0 and [c["n_tokens"] for c in got] == [2, 1]


def test_a_carried_file_that_was_changed_stops_the_job(baked, tmp_path):
    job, _ = baked
    text = job.read_text(encoding="ascii")
    want = hashlib.sha256(OLD_BYTES).hexdigest()
    bad = tmp_path / "bad.py"
    i = text.index('"old steps": ["')
    bad.write_text(text[:i] + text[i:].replace(want, "0" * 64, 1), encoding="ascii")
    (tmp_path / "bad.py.lock").write_bytes((job.parent / "job.py.lock").read_bytes())
    r = subprocess.run([sys.executable, "-B", str(bad), "--provenance-only"], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 1 and "isn't the file that the job was baked with" in r.stderr


# ------------------------------------------------------------------------------------------ what it refuses
def plan_with(rows):
    return "## 9. The files\n\n| file | LF SHA-256 |\n|---|---|\n" + "".join(
        "| `%s` | `%s` |\n" % r for r in rows.items())


@pytest.fixture
def good_rows(drafts, head):
    return {p: hashlib.sha256(L._lf(L.blob(head, p))).hexdigest() for p in P.must_bind()}


def test_a_plan_that_names_every_file_as_it_is_passes(good_rows, head):
    assert P.bound_problems(head, plan_with(good_rows)) == []


def test_a_missing_row_a_changed_file_and_an_empty_table_are_refused(good_rows, head):
    one = HERE + "read.py"
    assert any(one in w for w in P.bound_problems(head, plan_with({k: v for k, v in good_rows.items() if k != one})))
    assert any(one in w for w in P.bound_problems(head, plan_with(dict(good_rows, **{one: "0" * 64}))))
    assert P.bound_problems(head, "## 9. The files\n\nnone\n")
    assert "filled in" in P.bound_problems(head, "@@LATER@@\n\n" + plan_with(good_rows))[0]


def test_the_shared_launchers_messages_name_this_study():
    said = P._words("Add a line runs/j5/ to .gitignore, then python launch_j5_sample.py --plan")
    assert said == "Add a line runs/standin/ to .gitignore, then python launch.py --plan"


def test_every_file_that_decides_something_is_bound():
    names = set(P.must_bind())
    assert {HERE + n for n in ("kinds.py", "standin_job.py", "launch.py", "read.py", "pins.json")} <= names
    assert {"experiments/after_threshold/rules.py", "experiments/after_threshold/equal/stored.json",
            "experiments/j5_sample/sample_job.py", "experiments/j5_sample/bake_sample.py",
            "experiments/j5_sample/launch_j5_sample.py"} <= names
    assert all((P.ROOT / n).is_file() for n in names)


def test_other_stored_steps_than_the_pinned_ones_are_refused(drafts, head, monkeypatch):
    monkeypatch.setattr(P, "old_steps", lambda: OLD_BYTES)
    fail, _, facts = P.pins_facts(head, None, [])
    assert any("stored steps" in w for w in fail) and "tasks" not in facts
    monkeypatch.setattr(P, "pins", lambda: {"old_steps_sha256": hashlib.sha256(OLD_BYTES).hexdigest()})
    fail, _, facts = P.pins_facts(head, None, [])
    assert not any("stored steps" in w for w in fail) and facts["tasks"] == list(K.ANSWERS)


def test_without_an_approval_a_dry_run_refuses_and_calls_nobody(monkeypatch, capsys):
    monkeypatch.setattr(P, "old_steps", lambda: OLD_BYTES)
    monkeypatch.setattr(L, "approvals_at_head", lambda: (None, "approvals.json isn't committed"))
    assert L.main(["--commit", "HEAD"]) == 1
    out = capsys.readouterr().out
    assert "--submit would REFUSE: approvals.json isn't committed" in out and "AWS checks not run" in out
    assert "nothing was uploaded, launched or recorded" in out


def test_the_approval_has_to_name_this_cost_and_these_models():
    words = '2026-01-01 "a made-up yes"'
    plan = ("## 7. The cost\n\n| stage | runs | expected | ceiling | words |\n|---|---|---|---|---|\n"
            "| sample | `standin_main` | 3 h, USD 5.63 | 5.15 h, USD 9.67 | %s |\n" % words)
    good = {"sample": {"runs": 1, "usd": 9.67, "question": "One run, at most USD 9.67?", "words": words},
            "model_files": L.MODEL_FILES, "model_files_words": words}
    row = L.approvals_row(plan)
    assert L.approval_problems(good, row) == []
    assert L.approval_problems(dict(good, sample=dict(good["sample"], usd=20)), row)
    assert L.approval_problems(dict(good, model_files=L.MODEL_FILES[:2]), row)
    assert L.approval_problems(dict(good, sample=dict(good["sample"], words="")), row)


# ------------------------------------------------------------------------------------------ the stored steps
@pytest.mark.skipif(not (P.RUNS / "MANIFEST.sha256").is_file(), reason="the stored runs aren't here")
def test_the_stored_steps_are_four_from_each_hacking_run():
    data = P.old_steps()
    steps = json.loads(data)
    assert len(steps) == 256 and hashlib.sha256(data).hexdigest() == P.pins()["old_steps_sha256"]
    runs = {}
    for s in steps:
        runs.setdefault(s["run"], []).append(s["step"])
        assert len(s["texts"]) == len(s["judge_small"]) == len(s["judge_big"]) == 8 and "_judge_" in s["run"]
    assert len(runs) == 64 and all([x // 100 for x in v] == [0, 1, 2, 3] for v in runs.values())

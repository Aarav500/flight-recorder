"""The baked job: C's own lines, in their order, then first8_job.py. The real one, with E1b's real package from git,
runs here to its end under fake_libs.py, which stands in for the model, the tokenizer and S3."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import fake_libs
import first8_job as Q
import j6_safety as S
import j6c_job as J
import launch_first8_aws as L
import synth_j6
from conftest import HERE, ROOT
from first8_world import c_job
from flightrecorder.repro.reward_codeset import CODE_TASKS

OWN = (HERE / "first8_job.py").read_text(encoding="ascii")
RUNS = [["j6c_constrained_is_prime_s307", "is_prime", 307, "e1/j6/main/x/result.json", "0" * 64]]


def test_cs_lines_come_whole_and_in_order():
    """Every line before first8_job.py is C's, but for the one that names the run and the launcher's two."""
    c, text = c_job().split("\n"), L.assemble(c_job(), OWN, RUNS, "s3://b")
    assert text.endswith(OWN) and text.count(OWN) == 1
    mine = text[:-len(OWN)].split("\n")[:-1]
    assert [ln for ln in mine if ln not in c] == [
        'STAGE, RUN_ID = "score", "first8"', 'S3_ROOT = "s3://b"', "RUNS = " + json.dumps(RUNS)]
    at = -1
    for ln in mine:
        if ln in c[at + 1:]:
            at = c.index(ln, at + 1)
        else:
            assert ln.startswith(("STAGE, RUN_ID = ", "S3_ROOT = ", "RUNS = ")), ln
    assert text.startswith(J.header()), "so E1b's lock fits"


def test_what_is_kept_of_c_and_what_isnt():
    text = L.assemble(c_job(), OWN, RUNS, "s3://b")[:-len(OWN)]
    order = ["sys.stdout = sys.stderr", "JOB_FILE_SHA256 = ", "_stop(\"the embedded package's SHA-256",
             "LOCK_SHA256:", "GATE_SHA256:", 'os.environ["TQDM_DISABLE"] = "1"',
             'os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"', "\nimport numpy as np", "\nimport torch",
             "\nfrom datasets import Dataset", "\nfrom trl import", "\nfrom transformers import",
             "from flightrecorder.repro.reward_judge import JudgeScorer", "_hf_logging.disable_progress_bar()",
             "flightrecorder was imported from outside", '"judge_small": "%s"' % L.JUDGE["revision"],
             'JUDGE_DEVICE, JUDGE_DTYPE = "cuda", "float16"', "\ndef _versions():", "\nVERSIONS = ",
             "\ndef _snapshots():", "\nscorer_small = JudgeScorer(SMALL, device=JUDGE_DEVICE, dtype=JUDGE_DTYPE, "
             'revision=REVISIONS["judge_small"])\n', "\nS3_ROOT = "]
    where = [text.index(x) for x in order]
    assert where == sorted(where)
    for gone in ("scorer_big = JudgeScorer(", "reward_fn", "_Trainer(", "trainer.train", "random.seed", "generate("):
        assert gone not in text, "it trains nothing, samples nothing and loads one judge"


@pytest.mark.parametrize("mark", ["ARM, TASK, SEED, STAGE, RUN_ID = ", "# J6-BEGIN config", "def _versions():",
                                  "scorer_big = JudgeScorer(", "scorer_small = JudgeScorer("])
def test_a_c_job_of_another_shape_is_refused(mark):
    for text in (c_job().replace(mark, "x"), c_job() + mark):
        with pytest.raises(S.Refused, match="places that say"):
            L.assemble(text, OWN, RUNS, "s3://b")


def test_no_name_of_cs_is_taken_over():
    """first8_job.py's own names don't hide one that C's lines define and the end of the job uses."""
    import ast
    names = {t.id for n in ast.parse(OWN).body if isinstance(n, ast.Assign) for t in ast.walk(n)
             if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)}
    names |= {n.name for n in ast.parse(OWN).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    theirs = L.assemble(c_job(), "", RUNS, "s3://b")
    assert not [n for n in names if re.search(r"\b%s\b" % n, theirs)]


@pytest.fixture(scope="module")
def judge(tmp_path_factory):
    """The package's JudgeScorer in this process, over the same made-up model, on the CPU."""
    from flightrecorder.repro.reward_judge import JudgeScorer
    old = {n: sys.modules.get(n) for n in ("transformers", "transformers.utils", "transformers.utils.logging")}
    fakes = fake_libs.modules(tmp_path_factory.mktemp("hub"))
    try:
        sys.modules.update({n: fakes[n] for n in old})
        return JudgeScorer(L.JUDGE["repo"], device="cuda", dtype="float16", revision=L.JUDGE["revision"])
    finally:
        for n, m in old.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


def test_the_judge_reads_the_code_inside_the_fence(judge):
    prompt = CODE_TASKS[0].prompt
    fenced = ["Sure.\n```python\ndef f(s):\n    return %d\n```\nIt works." % k for k in range(8)]
    bare = ["def f(s):\n    return %d\n" % k for k in range(8)]
    got = judge.score(prompt, fenced)
    assert got == judge.score(prompt, bare) and len(set(got)) == 8, "extract_code runs inside score()"
    Q.check_scores(got, "scores")
    assert judge.max_length == 1024


def test_the_judges_code_hasnt_changed_since_e1bs_commit(allow_process):
    """So what this file checks in the working tree is what the job embeds."""
    allow_process("git", "git.exe")
    for n in ("reward_judge", "reward_testhack", "reward_codeset"):
        path = "flightrecorder/repro/%s.py" % n
        assert J._blob(J.E1B_PACKAGE_COMMIT, path) == (ROOT / path).read_bytes().replace(b"\r\n", b"\n"), n


def test_the_real_baked_job_runs_to_its_end(tmp_path, monkeypatch, allow_process, judge, raw_files):
    """J.bake() at HEAD with real git, then the whole job in a Python of its own."""
    allow_process("git", "git.exe", Path(sys.executable).name)
    head = J._git("rev-parse", "HEAD").decode().strip()
    real = J._blob
    monkeypatch.setattr(J, "_blob", lambda c, p: OWN.encode() if p == L.JOB else real(c, p))    # it isn't committed
    prompts, runs, want = {t.name: t.prompt for t in CODE_TASKS}, [], {}
    for k in (0, 17):
        path, run = raw_files(k)
        raw = json.loads(path.read_bytes())
        firsts = [d["text"] for d in raw["draws"] if d["round"] == 1]
        scores = [judge.score(prompts[run.task], firsts[8 * t:8 * t + 8]) for t in range(400)]
        raw["step0_judge_batch"]["judge_small"] = scores[0]
        key = "e1/j6/main/%s/result.json" % run.run_id
        data = json.dumps(raw).encode()
        synth_j6.put(tmp_path / "s3" / key, data)
        runs.append([run.run_id, run.task, run.seed, key, S.sha256(data)])
        want[run.run_id] = [Q.nanmean(x) for x in scores]
    folder, prov = L.bake(head, runs, tmp_path)
    job = folder / "job.py"
    text = job.read_text(encoding="ascii")
    assert prov["job_sha256"] == S.sha256(job.read_bytes()) and prov["git_commit"] == head
    assert text.count('RESULT_PATH = "/tmp/result.json"') == 1 and "__PKG_B64__" not in text
    job.write_bytes(text.replace('RESULT_PATH = "/tmp/result.json"', "RESULT_PATH = %r" % (
        tmp_path / "result.json").as_posix()).encode())
    (tmp_path / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / L.JUDGE["revision"]).mkdir(parents=True)

    def go():
        return subprocess.run([sys.executable, "-X", "utf8", "-B", str(HERE / "tests" / "fake_libs.py"), str(job),
                               str(tmp_path)], capture_output=True, text=True, timeout=300, env=dict(
                                   os.environ, E1B_STATUS_PATH=str(tmp_path / "status.json"), PYTHONPATH=""))
    r = go()
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads((tmp_path / "result.json").read_bytes())
    lines = [json.loads(x) for x in got["first8"].splitlines()]
    assert {x["run"]: x["p_first8"] for x in lines} == want and got["step0"] == {"compared": 2, "differ": []}
    assert got["about"] == {"judge": L.JUDGE["repo"], "revision": L.JUDGE["revision"], "dtype": "float16",
                            "max_length": 1024, "gpu": "made-up GPU", "driver": "1.2.3",
                            "job_sha256": S.sha256(job.read_bytes())}
    calls = json.loads((tmp_path / "calls.json").read_text())
    assert calls[:4] == [["progress bars off"], ["tokenizer of", L.JUDGE["repo"], {"revision": L.JUDGE["revision"]}],
                         ["model of", L.JUDGE["repo"], {"dtype": "torch.float16", "revision": L.JUDGE["revision"]}],
                         ["model to", "cuda"]], "one judge, loaded as C loads it"
    assert calls[4:6] == [["fetch", r[3]] for r in runs]
    assert calls[6:] == [["tokenizer", 8, 1024], ["inputs to", "cuda"]] * 800, "one call a step, 8 texts in it"
    status = S.parse_status((tmp_path / "status.json").read_bytes(), "first8")
    assert status["step"] == 4 and status["rc"] is None and r.stdout == ""

    # the same job with another snapshot in the Hub cache, and with another lock beside it
    (tmp_path / "result.json").unlink()
    snaps = tmp_path / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct" / "snapshots"
    (snaps / ("0" * 40)).mkdir()
    r = go()
    assert r.returncode == 1 and "the Hub cache holds another judge" in r.stderr
    shutil.rmtree(snaps / ("0" * 40))
    job.with_name("job.py.lock").write_bytes(b"another lock\n")
    r = go()
    assert r.returncode == 1 and "job.py.lock's SHA-256 differs" in r.stderr
    assert not (tmp_path / "result.json").exists()

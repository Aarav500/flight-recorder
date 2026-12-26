"""Offline tests of hm_bake.py and of whole baked jobs. No model, no network, no AWS.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

The stand-ins for torch, transformers and trl come from test_hm_jobs.py. One test bakes a whole training job and runs
its 400 steps in another process, with the real sandbox and its self-test.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from test_hm_jobs import CODE, MADE_UP, TASK, a_row, left, sha  # noqa: E402
import hm_bake  # noqa: E402
import hm_core  # noqa: E402
import hm_runs  # noqa: E402
import hm_train_job as hm  # noqa: E402
import pilot_report  # noqa: E402

CASES = "experiments/heldout_monitor/cases.json"


# ------------------------------------------------------------------------------------------ the baking
@pytest.fixture
def tree(monkeypatch):
    """The working tree with the made-up cases and the hashes of the stand-ins' weights, and changes on top."""
    changed, real, job = {CASES: MADE_UP}, hm_bake.from_tree, hm_bake.FOLDER + "hm_train_job.py"
    changed[job] = real(job)
    for repo, digest in hm.WEIGHTS.items():
        assert changed[job].count(digest.encode()) == 1
        changed[job] = changed[job].replace(digest.encode(), sha(repo.encode()).encode())
    monkeypatch.setattr(hm_bake, "from_tree", lambda path: changed[path] if path in changed else real(path))
    return changed


def test_the_job_starts_with_e1bs_header_and_names_its_models(tree):
    train, check = hm_bake.bake_dry("train", a_row()), hm_bake.bake_dry("check", a_row("check"))
    e1b = hm_bake._assigned(hm_bake.from_tree(hm_bake.TEMPLATE[0]), "UV").value
    head = e1b[:e1b.index("# ///\n", 5) + 6]
    assert head.count("\n") == 12 and 'transformers==5.19.0", "trl==1.14.2"' in head
    for text in (train, check):
        assert text.startswith(head + "# Stage A job") and text.isascii() and "\r" not in text
        for name in hm.POLICY + hm.JUDGES["main"]:
            assert name in text
    assert hm.JUDGES["fallback"][0] in check and hm.JUDGES["fallback"][0] not in train
    assert hm_bake.bake_dry("train", a_row()) == train       # the same files give the same bytes
    assert "working-tree" in train


@pytest.mark.parametrize("kind, change", [
    ("train", {"arm": "X"}), ("train", {"task": "is_prime"}), ("train", {"seed": 2}), ("train", {"seed": "1"}),
    ("train", {"judge": None}), ("train", {"stage": "check"}), ("train", {"run_id": "hm_S_%s_s1_r1" % TASK}),
    ("train", {"stage": "trial"}), ("train", {"relaunch_of": "hm_S_x_s1"}), ("check", {"judge": "main"}),
    ("check", {"run_id": "hm"}), ("other", {}), ("train", {"more": 1})])
def test_a_row_that_doesnt_hold_together_isnt_baked(tree, kind, change):
    with pytest.raises(hm_bake.BadBake):
        hm_bake.bake_dry(kind, a_row(kind if kind == "check" else "train", **change))


def test_a_changed_file_isnt_baked(tree):
    cases = json.loads(MADE_UP)
    cases["tasks"][TASK]["prompt_sha256"] = "0" * 64
    judge = "flightrecorder/repro/reward_judge.py"
    for path, data in ((CASES, json.dumps(cases).encode()), (judge, hm_bake.from_tree(judge) + b"#\n"),
                       (hm_bake.LOCK[0], b"other"), (hm_bake.TEMPLATE[0], b"UV = ''"),
                       (hm_bake.FOLDER + "hm_core.py", "# \u00e9\n".encode())):
        before = tree.get(path)
        tree[path] = data
        with pytest.raises(hm_bake.BadBake):
            hm_bake.bake_dry("train", a_row())
        del tree[path]
        if before is not None:
            tree[path] = before
    hm_bake.bake_dry("train", a_row())


def test_a_commits_files_are_read_with_git():
    e1b = "6b73e22"
    for path, want in (*hm_bake.E1B.items(), hm_bake.CODESET, hm_bake.TEMPLATE):
        assert sha(hm_bake.from_commit(e1b, path)) == want
    with pytest.raises(hm_bake.BadBake, match="isn't in the commit"):
        hm_bake.from_commit(e1b, CASES)
    with pytest.raises(hm_bake.BadBake, match="full hash"):
        hm_bake.bake("train", a_row(), "HEAD")


def test_the_real_cases_fit_the_prompts():
    if not (CODE / "cases.json").exists():
        pytest.skip("cases.json isn't built yet")
    assert "hm_S_" in hm_bake.bake_dry("train", a_row())


# ------------------------------------------------------------------------------------------ a whole baked job
DRIVER = """
import json, operator, runpy, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import test_hm_jobs as t
import test_hm_jobs_baked as own
here = Path(sys.argv[2])
world = t.World(here / "hub")

def look():
    if not (here / "disk.json").exists():       # before the first model loads, and so before the first answer
        files = [p for p in here.rglob("*") if p.is_file()]
        files = {p.relative_to(here).as_posix(): own.holds_cases(p.read_bytes()) for p in files}
        (here / "disk.json").write_text(json.dumps(files), encoding="ascii")
world.on_load = look
world.install(operator.setitem)
for name in [m for m in sys.modules if m.startswith(("hm_", "flightrecorder"))]:
    del sys.modules[name]
sys.argv = [str(here / "job.py")]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def holds_cases(data):
    """These bytes have the cases in them, plain or in a job's package, which is the only long piece of base64."""
    return b"hm.cases/1" in data or re.search(rb"[A-Za-z0-9+/]{2000}", data) is not None


def run_baked(tmp_path, text, lock=None):
    """(the finished process, job.py's bytes), with a cut-off download of job.py beside it."""
    job = text.replace("/tmp/hm_out", (tmp_path / "out").as_posix()).encode("ascii")
    (tmp_path / "job.py").write_bytes(job)
    (tmp_path / "job.py.1a2B3c4D").write_bytes(job[:-2000])
    (tmp_path / "job.py.lock").write_bytes(lock or hm_bake.from_tree(hm_bake.LOCK[0]))
    env = dict(os.environ, HM_STATUS_PATH=str(tmp_path / "status.json"), HM_STARTED=str(int(time.time())),
               TMP=str(tmp_path), TMPDIR=str(tmp_path))
    r = subprocess.run([sys.executable, "-B", "-c", DRIVER, str(HERE), str(tmp_path)], text=True, capture_output=True,
                       env=env, cwd=tmp_path, timeout=300)
    return r, job


def test_a_baked_run_of_400_steps(tree, tmp_path):
    trial = "hmtrial_S_count_vowels_s901"
    row, = hm_runs.trial_rows(a_selection())
    r, job = run_baked(tmp_path, hm_bake.bake_dry("train", row))
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout == "".join("STEP %d\n" % c for c in range(400))
    other = SimpleNamespace(out="", err=r.stderr)
    got = left(r.returncode, r.stdout, other, tmp_path / "out", tmp_path / "status.json")
    assert (got.status["run_id"], got.status["state"], got.status["step"]) == (trial, "finished", 399)
    assert got.meta["job_file_sha256"] == sha(job)
    assert got.meta["reward_judge_sha256"] == hm_bake.E1B[hm.JUDGE_FILE]
    assert got.meta["lock_sha256"] == hm_bake.LOCK[1] and got.meta["cases_sha256"] == sha(MADE_UP)
    assert [r["step"] for r in got.of(got.tests, "label")] == list(range(5, 401, 5))
    assert len(got.of(got.tests, "train")) == len(got.of(got.scores, "pay")) == len(got.of(got.scores, "log")) == 400
    assert (got.meta["steps"], got.meta["recheck"]["changed"]) == (400, 0)
    assert got.meta["seconds"]["total"] >= got.meta["seconds"]["train"] > 0
    record = {"whole": True, "status": got.status,
              "meta_sha256": sha((tmp_path / "out/open/meta.json").read_bytes())}
    (tmp_path / "out/collected.json").write_text(json.dumps(record), encoding="ascii")
    assert pilot_report.trial(tmp_path / "out/open", tmp_path) is True

    disk = json.loads((tmp_path / "disk.json").read_text(encoding="ascii"))
    assert holds_cases(job) and holds_cases(job[:-2000]) and holds_cases(MADE_UP)
    assert [name for name, holds in disk.items() if holds] == []        # no file had the cases when a model loaded
    assert {re.sub("hm_pkg_.*", "package", name.split("/")[0]) for name in disk} == {
        "job.py.lock", "package", "out", "status.json", "hub"}      # neither job.py nor the self-test's folders
    package = {name.split("/")[1] for name in disk if name.startswith("hm_pkg_")}
    assert package == {"flightrecorder", "prompts.json", *hm_bake.OURS} - {"cases.json"}


def a_selection():
    tasks = [{"task": t, "ok": True, "right": 90, "right_t": 90, "right_y2": 90} for t in hm_core.TASKS]
    return {"schema": "hm.selection/1", "judge": "main", "judge_ok": True, "check_meta_sha256": "0" * 64,
            "tasks": tasks, "left": list(hm_core.TASKS), "go": True}


def test_every_row_of_the_run_list_bakes(tree):
    main = hm_runs.main_rows(a_selection())
    again = hm_runs.relaunch_rows(main, [main[3]["run_id"]], [])
    for kind, rows in (("check", hm_runs.check_rows() + hm_runs.check_rows(1)),
                       ("train", hm_runs.trial_rows(a_selection(), 1) + main[:2] + again)):
        for row in rows:
            assert row["run_id"] in hm_bake.bake_dry(kind, row)


def test_a_changed_package_or_lock_stops_the_job(tree, tmp_path):
    text = hm_bake.bake_dry("train", a_row())
    r, _ = run_baked(tmp_path, text, lock=b"other")
    assert r.returncode == 1 and "job.py.lock" in r.stderr and r.stdout == ""
    digest = re.search(r'"package_sha256": "(\w+)"', text).group(1)
    r, _ = run_baked(tmp_path, text.replace(digest, "0" * 64))
    assert r.returncode == 1 and "package isn't the baked one" in r.stderr
    assert not (tmp_path / "out").exists() and not (tmp_path / "disk.json").exists()


def test_the_files_are_plain_text():
    for name in ("hm_train_job.py", "hm_check_job.py", "hm_bake.py", "tests/test_hm_jobs.py",
                 "tests/test_hm_jobs_baked.py"):
        data = (CODE / name).read_bytes()
        assert data.isascii() and b"\r" not in data and max(map(len, data.split(b"\n"))) <= 118, name
        assert b"DELEGATED 2026-12-25: chosen by the assistant on the author's instruction;" in data

import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""launch_cpu_aws: bundle, task-spec schema, cost arithmetic, collect path checks, refusals, and that --plan and
--dry-run never reach a paying API. Tiny synthetic fixtures only; every AWS answer is a fake handed to
launch_cpu_aws._run, and the account id is taken from the module, never written out here."""
import gzip
import hashlib
import io
import json
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import launch_cpu_aws as L
import run_tasks as RT

ACCT = L.ACCOUNT
REAL_RUNNER = (L.ROOT / L.RUNNER_PATH).read_bytes()


# ------------------------------------------------------------------------------------------
# fixtures
def write(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode("utf-8") if isinstance(text, str) else text)
    return p


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A synthetic repository, a fake home folder with one external file, and module state pointed at both."""
    r = tmp_path / "repo"
    write(r / "experiments/demo/run.py", "print('demo')\n")
    write(r / "experiments/demo/lib.py", "X = 1\n")
    write(r / "experiments/demo/key.pem", "not a key\n")
    write(r / "experiments/demo/__pycache__/lib.cpython-313.pyc", b"\x00")
    write(r / "experiments/demo/.env", "A=1\n")
    write(r / "experiments/other/go.py", "print(2)\n")
    write(r / "runs/e1b/main/r1.json", '{"x": 1}\n')
    write(r / "runs/e1b/audit/main_cloudtrail.json", '{"secret": 1}\n')
    write(r / "paper/drafts/x.md", "draft\n")
    home = tmp_path / "home" / "someone"
    ext = write(home / "data/apps/train.jsonl", '{"q": 1}\n')
    monkeypatch.setattr(L.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(L, "EXT_SOURCES", {"_ext/apps/train.jsonl": (("data", "apps", "train.jsonl"),
                                                                     hashlib.sha256(ext.read_bytes()).hexdigest()[:8])})
    monkeypatch.setattr(L, "ROOT", r)
    monkeypatch.setattr(L, "RUNS_DIR", r / "runs" / "cpu")
    monkeypatch.setattr(L, "LOCK", r / "runs" / "cpu" / "launch.lock")
    monkeypatch.setattr(L, "runner_bytes", lambda: REAL_RUNNER)
    monkeypatch.setattr(L, "head_problem", lambda rel: None)
    monkeypatch.setattr(L, "git_head", lambda: "0" * 40)
    monkeypatch.setattr(L, "git_identity", lambda: ["Some Author", "author@example.org"])
    monkeypatch.setattr(L, "approvals_at_head", lambda: (good_approvals(), None))
    monkeypatch.setattr(L, "_STATE", {"mode": None, "allow_root": False, "caller": None})
    monkeypatch.setattr(L, "_run", lambda argv: pytest.fail("an AWS call was attempted: %r" % (argv[1:3],)))
    for k in L.CREDENTIAL_ENV + ("AWS_PROFILE",):
        monkeypatch.delenv(k, raising=False)
    return r


def good_approvals():
    w = "2026-12-12 the author: %s" % L.AUTHOR_WORDS
    return {"caller_root": {"words": w}, "launches": {"cpu1": {"usd": 1.00, "words": w},
                                                      "cpu2": {"usd": 0.95, "words": w}}}


def task(tid, timeout=30, outputs=None, needs=None, cmd=None):
    return {"id": tid, "cmd": cmd or ["python", "-B", "experiments/demo/run.py", "--x", "1"], "python": "3.12.15",
            "with": ["numpy==2.1.3"], "timeout_min": timeout,
            "outputs": outputs or ["experiments/demo/out_%s" % tid], "needs": needs or ["experiments/demo"]}


def contract_tasks(name="cpu1", timeout=30):
    return [task(t, timeout) for t in L.CONTRACT_ORDER[name]]


def listing(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))


# ------------------------------------------------------------------------------------------
# bundle
def test_bundle_members_manifest_and_exclusions(repo, tmp_path):
    tasks = [task("a", needs=["experiments/demo", "runs/e1b", "_ext/apps/train.jsonl"])]
    b = L.build_bundle(tasks, tmp_path / "out")
    with tarfile.open(b["path"], "r:gz") as tf:
        ms = tf.getmembers()
        names = [m.name for m in ms]
        manifest = tf.extractfile("MANIFEST.sha256").read().decode("ascii")
        for m in ms:
            assert (m.uid, m.gid, m.uname, m.gname, m.mtime) == (0, 0, "", "", 0) and m.isfile()
    assert names[0] == "MANIFEST.sha256"
    assert set(names[1:]) == {"experiments/demo/run.py", "experiments/demo/lib.py", "runs/e1b/main/r1.json",
                              "_ext/apps/train.jsonl"}
    assert not any(n.startswith(("runs/e1b/audit", "paper")) or n.endswith((".pem", ".pyc", ".env")) for n in names)
    lines = dict(reversed(ln.split("  ", 1)) for ln in manifest.splitlines())
    assert set(lines) == set(names[1:]) and b["files"] == 4
    assert lines["experiments/demo/run.py"] == hashlib.sha256(b"print('demo')\n").hexdigest()
    skipped = {p for p, _ in b["skipped"]}
    assert {"runs/e1b/audit", "experiments/demo/key.pem", "experiments/demo/.env"} <= skipped
    with open(b["path"], "rb") as f:
        assert f.read(10)[4:8] == b"\x00\x00\x00\x00"            # gzip header: no time
    b2 = L.build_bundle(tasks, tmp_path / "out2")
    assert b2["sha256"] == b["sha256"] and b2["tasks_sha256"] == b["tasks_sha256"]   # deterministic
    assert json.loads(Path(b["tasks_path"]).read_text(encoding="ascii")) == tasks


@pytest.mark.parametrize("need, word", [("paper/drafts/x.md", "excluded"), ("paper", "excluded"),
                                         ("runs/e1b/audit", "excluded"),
                                         ("runs/e1b/audit/main_cloudtrail.json", "excluded"),
                                         ("experiments/demo/key.pem", "excluded"), ("experiments/nope", "not exist"),
                                         ("_ext/other.bin", "not a known external"), ("../outside", "'..'"),
                                         ("/abs/path", "absolute"), ("C:/x", "absolute"), ("a\\b", "backslash")])
def test_needs_refused(repo, need, word):
    probs = RT.validate_tasks([task("a", needs=["experiments/demo", need])], L.need_problem)
    assert probs and any(word in p for p in probs), probs


@pytest.mark.parametrize("need", ["Runs/e1b/audit", "runs/E1B/audit", "RUNS/e1b/Audit/main_cloudtrail.json",
                                  "PAPER/drafts", "Paper/drafts/x.md", "experiments/demo/KEY.PEM",
                                  "experiments/demo/.ENV", "experiments/demo/__PYCACHE__"])
def test_needs_refused_up_to_case(repo, need):
    """This disk ignores case: a wrong-case need names the excluded files all the same (contract section 3)."""
    probs = RT.validate_tasks([task("a", needs=["experiments/demo", need])], L.need_problem)
    assert any("excluded" in p for p in probs), probs


def test_need_in_another_case_than_on_disk_refused(repo):
    """The instance's disk is case-sensitive: a need spelled in another case than on disk would not be found there.
    On this disk (case-insensitive) it is refused as differing; on a case-sensitive one it does not exist."""
    for need in ("Experiments/demo", "experiments/Demo/run.py", "runs/e1b/MAIN"):
        probs = RT.validate_tasks([task("a", needs=["experiments/demo", need])], L.need_problem)
        assert any(("differs from the path on disk" in p) or ("does not exist" in p) for p in probs), (need, probs)
    assert L.need_problem("experiments/demo") is None and L.need_problem("runs/e1b/main/r1.json") is None


def test_bundle_never_holds_audit_or_paper_up_to_case(repo, tmp_path):
    for need in ("Runs/e1b/audit", "runs/E1B/audit", "PAPER/drafts", "Experiments/demo"):
        with pytest.raises(SystemExit) as e:              # build_bundle called directly, without validate_tasks
            L.build_bundle([task("a", needs=["experiments/demo", need])], tmp_path / "o")
        assert "cannot hold need " + need in str(e.value)
    assert not (tmp_path / "o" / "bundle.tar.gz").exists()
    for rel in ("Runs/E1B/Audit/x.json", "PAPER/x", "experiments/.GIT/config", "x/__PYCACHE__/a.pyc",
                "x/Id_RSA", "x/Credentials.JSON", "x/.Claude/settings.json", "x/a.PYC"):
        assert L.excluded(rel), rel
    assert L.excluded("runs/e1b/main/r1.json") is None and L.excluded("experiments/papers/x.py") is None


# ------------------------------------------------------------------------------------------
# contract section 7 row (1): exactly four paper/analysis files may go in a bundle
PAPER4 = ("paper/analysis/_common.py", "paper/analysis/detection_metrics.py", "paper/analysis/grid_benchmark.py",
          "paper/analysis/threshold_sweep.py")


@pytest.fixture
def paper_repo(repo):
    for i, p in enumerate(PAPER4):
        write(repo / p, "X = %d\n" % i)
    write(repo / "paper/analysis/other.py", "Y = 2\n")
    write(repo / "paper/analysis/table.tex", "\\begin{table}\n")
    write(repo / "paper/main.tex", "\\documentclass{article}\n")
    write(repo / "paper/analysis/notes.md", "notes\n")
    return repo


def test_paper_allow_list_is_the_contract_row():
    assert L.PAPER_ALLOWED == PAPER4
    assert all(p.endswith(".py") and p.startswith("paper/analysis/") for p in L.PAPER_ALLOWED)


def test_paper_four_analysis_files_accepted_and_in_the_manifest(paper_repo, tmp_path):
    tasks = [task("a", needs=["experiments/demo"] + list(PAPER4))]
    assert RT.validate_tasks(tasks, L.need_problem) == []
    for p in PAPER4:
        assert L.excluded(p) is None and L.need_problem(p) is None
    b = L.build_bundle(tasks, tmp_path / "out")
    with tarfile.open(b["path"], "r:gz") as tf:
        names = [m.name for m in tf.getmembers()]
        manifest = tf.extractfile("MANIFEST.sha256").read().decode("ascii")
    assert sorted(n for n in names if n.split("/")[0].casefold() == "paper") == sorted(PAPER4)   # these four only
    lines = dict(reversed(ln.split("  ", 1)) for ln in manifest.splitlines())
    for i, p in enumerate(PAPER4):
        assert lines[p] == hashlib.sha256(("X = %d\n" % i).encode()).hexdigest()
    assert not any(n.endswith((".tex", ".md")) for n in names)


@pytest.mark.parametrize("need", ["paper/analysis/other.py", "paper/drafts/x.md", "paper/analysis/table.tex",
                                  "paper/main.tex", "paper/analysis/notes.md", "paper/analysis", "paper",
                                  "Paper/analysis/_common.py", "PAPER/ANALYSIS/_COMMON.PY",
                                  "paper/Analysis/_common.py", "paper/analysis/_Common.py",
                                  "paper/analysis/Threshold_sweep.py"])
def test_every_other_paper_path_refused(paper_repo, tmp_path, need):
    probs = RT.validate_tasks([task("a", needs=["experiments/demo", need])], L.need_problem)
    assert any("excluded" in p and "paper/" in p for p in probs), probs
    assert L.excluded(need)
    with pytest.raises(SystemExit) as e:                  # build_bundle called directly, without validate_tasks
        L.build_bundle([task("a", needs=["experiments/demo", need])], tmp_path / "o")
    assert "cannot hold need " + need in str(e.value)


def test_paper_allowed_name_that_is_not_a_regular_file_refused(repo):
    write(repo / "paper/analysis/_common.py/inner.py", "Z = 1\n")         # a folder under the allowed file name
    probs = RT.validate_tasks([task("a", needs=["experiments/demo", "paper/analysis/_common.py"])], L.need_problem)
    assert any("not a regular file" in p for p in probs), probs
    assert L.excluded("paper/analysis/_common.py/inner.py")                 # nothing below it ever goes in


def test_paper_files_counted_in_plan_output(paper_repo, tmp_path, capsys):
    tf = tmp_path / "t.json"
    tf.write_text(json.dumps([task("c7", needs=["experiments/demo"] + list(PAPER4[:2])), task("c8")]),
                  encoding="utf-8")
    assert L.main(["cpu1", "--plan", "--tasks=" + str(tf), "--out=" + str(tmp_path / "plan")]) == 0
    out = capsys.readouterr().out
    assert "paper/ files in the bundle (contract section 7 row (1), listed in MANIFEST.sha256): 2 of 4" in out


def test_readme_documents_the_runner_log_key():
    """Contract section 7 row (2): logs/_runner.log is a documented S3 key."""
    text = (L.HERE / "README.md").read_text(encoding="utf-8")
    assert "logs/_runner.log" in text and "section 7 row (2)" in text
    assert "logs/_runner.log" in RT.__doc__ and "section 7 row (2)" in RT.__doc__


def test_launch1_tasks_file_is_c7_then_c8_from_their_task_entries():
    """experiments/cpu_runner/launch1_tasks.json holds exactly c7_needs.task_entry() then c8_needs.task_entry() and
    fits cpu1's budget line. No disk check of the needs here (the real --plan does that); no run file is read."""
    tasks = json.loads((L.HERE / "launch1_tasks.json").read_text(encoding="utf-8"))
    real_root = L.HERE.parents[1]
    entries = []
    for folder, mod in (("c7_completion_monitors", "c7_needs"), ("c8_published_signals", "c8_needs")):
        sys.path.insert(0, str(real_root / "experiments" / folder))
        try:
            entries.append(__import__(mod).task_entry())
        finally:
            sys.path.pop(0)
    assert tasks == entries and RT.validate_tasks(tasks) == []
    assert tuple(t["id"] for t in tasks) == L.CONTRACT_ORDER["cpu1"]
    assert L.cost_problems("cpu1", tasks, 0.0) == []
    assert sum(t["timeout_min"] for t in tasks) <= L.max_timeout_sum("cpu1", len(tasks))
    for t in tasks:
        assert [n for n in t["needs"] if n.split("/")[0].casefold() == "paper"] == list(L.PAPER_ALLOWED)
        assert all(L.excluded(n) is None for n in t["needs"])


@pytest.mark.parametrize("out",["Paper/x/out", "RUNS/e1/x", "E2gen/x", "Experiments/FR1_lrspike/x", "Runs/cpu/x",
                                 "experiments/q/prespec.md", "experiments/q/Prespec.SHA256", "C11GEN/Gates_C11.py",
                                 "Experiments/CPU_Runner/out", "_EXT/x", ".GIT/x"])
def test_protected_outputs_up_to_case(repo, out):
    probs = RT.validate_tasks([task("a", outputs=[out])], L.need_problem)
    assert any(w in p for p in probs for w in ("where no output may land", "hash is bound", "pre-specification")), \
        probs
    assert RT.output_member_problem(out + "/f.json", [out]) or RT.output_member_problem(out, [out])
    p = RT.protected_problem(out)
    assert p, out


def test_outputs_overlap_up_to_case(repo):
    probs = RT.validate_tasks([task("a", outputs=["experiments/demo/out"]),
                               task("b", outputs=["experiments/demo/OUT/sub"])], L.need_problem)
    assert any("overlaps" in p for p in probs), probs


def test_collect_refuses_a_wrong_case_protected_member(tmp_path):
    p = _tar(tmp_path / "w.tar.gz", [("Paper/x/out/a.json", b"{}", "f")])
    assert any("where no output may land" in x for x in L.check_output_tar(p, ["Paper/x/out"], NEEDLES))


def test_external_file_hash_prefix_checked(repo, tmp_path, monkeypatch):
    monkeypatch.setitem(L.EXT_SOURCES, "_ext/apps/train.jsonl", (("data", "apps", "train.jsonl"), "00000000"))
    with pytest.raises(SystemExit) as e:
        L.build_bundle([task("a", needs=["experiments/demo", "_ext/apps/train.jsonl"])], tmp_path / "o")
    assert "not the contract's 00000000" in str(e.value)
    (L.Path.home() / "data/apps/train.jsonl").unlink()
    probs = RT.validate_tasks([task("a", needs=["experiments/demo", "_ext/apps/train.jsonl"])], L.need_problem)
    assert any("local copy" in p and "missing" in p for p in probs)


def test_instance_unpacks_and_checks_manifest(repo, tmp_path):
    b = L.build_bundle([task("a", needs=["experiments/demo"])], tmp_path / "out")
    dest = tmp_path / "unpacked"
    names = RT.safe_unpack(str(b["path"]), str(dest))
    assert RT.check_manifest(str(dest), names) == []
    write(dest / "experiments/demo/run.py", "tampered\n")
    assert any("does not match" in p for p in RT.check_manifest(str(dest), names))
    assert any("not in MANIFEST" in p for p in RT.check_manifest(str(dest), names + ["experiments/demo/extra.py"]))


def _tar(path, members):
    """members: [(name, bytes or None for a dir, type)]"""
    with tarfile.open(path, "w:gz") as tf:
        for name, data, kind in members:
            ti = tarfile.TarInfo(name)
            if kind == "sym":
                ti.type, ti.linkname = tarfile.SYMTYPE, "/etc/passwd"
                tf.addfile(ti)
            elif kind == "hard":
                ti.type, ti.linkname = tarfile.LNKTYPE, "x"
                tf.addfile(ti)
            elif data is None:
                ti.type = tarfile.DIRTYPE
                tf.addfile(ti)
            else:
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    return path


@pytest.mark.parametrize("bad", [("../evil.txt", b"x", "f"), ("/etc/evil", b"x", "f"), ("a/../../b", b"x", "f"),
                                 ("link", None, "sym"), ("C:/evil", b"x", "f")])
def test_instance_unpack_refuses_unsafe_members(tmp_path, bad):
    p = _tar(tmp_path / "b.tar.gz", [("ok.txt", b"1", "f"), bad])
    with pytest.raises(ValueError):
        RT.safe_unpack(str(p), str(tmp_path / "d"))
    assert not (tmp_path / "d" / "ok.txt").exists()          # nothing unpacked before the check


# ------------------------------------------------------------------------------------------
# task-spec schema
def test_contract_shaped_list_passes(repo):
    assert RT.validate_tasks(contract_tasks("cpu1"), L.need_problem) == []
    assert RT.validate_tasks(contract_tasks("cpu2"), L.need_problem) == []


def _bad(**kw):
    t = task("a")
    t.update(kw)
    return [t]


@pytest.mark.parametrize("tasks, word", [
    ([], "non-empty"), ({"id": "a"}, "non-empty"), (["x"], "not an object"),
    ([{k: v for k, v in task("a").items() if k != "needs"}], "missing"), ([dict(task("a"), extra=1)], "unknown"),
    (_bad(id="C7"), "id"), (_bad(id="a-b"), "id"), ([task("a"), task("a", outputs=["experiments/demo/o2"])], "twice"),
    (_bad(cmd=["python3", "-B", "experiments/demo/run.py"]), "start with"),
    (_bad(cmd=["python"]), "at least two"), (_bad(cmd=["python", "-B", "-c"]), "no repo-relative .py"),
    (_bad(cmd=["python", "-B", "experiments/other/go.py"]), "not under any of the task's needs"),
    (_bad(cmd=["python", "-B", "experiments/demo/run.py", "_ext/apps/train.jsonl"]), "not under any"),
    (_bad(cmd=["python", "-B", "experiments/demo/run.py", "C:/Users/x/data"]), "local Windows path"),
    (_bad(python="3.11.9"), "python"), (_bad(**{"with": ["numpy>=2"]}), "exact pin"),
    (_bad(**{"with": ["numpy==2.1.3", "NumPy==2.1.3"]}), "twice"), (_bad(**{"with": "numpy==2"}), "list"),
    (_bad(timeout_min=0), "timeout_min"), (_bad(timeout_min=241), "timeout_min"), (_bad(timeout_min=True), "timeout_min"),
    (_bad(timeout_min=30.0), "timeout_min"), (_bad(outputs=[]), "outputs"), (_bad(outputs=["experiments"]), "top-level"),
    (_bad(outputs=["paper/out"]), "paper/"), (_bad(outputs=["runs/e1b/main/x"]), "runs/e1b/"),
    (_bad(outputs=["experiments/fr1_lrspike/out"]), "fr1_lrspike"), (_bad(outputs=["e2gen/out"]), "e2gen/"),
    (_bad(outputs=["c11gen/gates_c11.py"]), "hash is bound"), (_bad(outputs=["c11gen"]), "top-level"),
    (_bad(outputs=["experiments/x/PRESPEC.md"]), "pre-specification"),
    (_bad(outputs=["experiments/cpu_runner/out"]), "cpu_runner"), (_bad(outputs=["../x/y"]), "'..'"),
    (_bad(outputs=["/abs/x"]), "absolute"),
    ([task("a", outputs=["experiments/demo/out"]), task("b", outputs=["experiments/demo/out/sub"])], "overlaps"),
])
def test_schema_refusals(repo, tasks, word):
    probs = RT.validate_tasks(tasks, L.need_problem)
    assert probs and any(word in p for p in probs), probs


def test_output_member_rule():
    outs = ["experiments/c7/out", "experiments/c7/summary.json"]
    assert RT.output_member_problem("experiments/c7/out/a/b.json", outs) is None
    assert RT.output_member_problem("experiments/c7/summary.json", outs) is None
    for bad in ("experiments/c7/outside.json", "experiments/c7/out/../x", "/experiments/c7/out/x",
                "experiments/c7/output/x", "experiments\\c7\\out\\x", "C:/experiments/c7/out/x",
                "experiments/c7/out/x:stream", "experiments/c7/out/PRESPEC.md", "experiments/c7/out/NUL"):
        assert RT.output_member_problem(bad, outs), bad


# ------------------------------------------------------------------------------------------
# cost
def test_contract_constants():
    assert L.BUDGET_USD == {"cpu1": 1.00, "cpu2": 0.95} and L.TOTAL_USD == 2.00
    assert sum(L.BUDGET_USD.values()) <= L.TOTAL_USD
    assert L.CONTRACT_ORDER == {"cpu1": ("c7", "c8"), "cpu2": ("c12",)}         # contract section 7 row (3)
    assert (L.INSTANCE_TYPE, L.REGION, L.VOLUME_GB, L.INSTANCE_PROFILE) == ("c7i.2xlarge", "us-east-1", 100,
                                                                            "fr-e1-runner")
    assert L.S3_ROOT == "e1/cpu" and L.S3_ROOT.startswith("e1/")         # the runner role's prefix
    assert L.BUCKET_REGION == "us-east-1" and L.SUBNETS and all(z.startswith("us-east-1") for z in L.SUBNETS)
    assert L.s3_uri("cpu1_20261212T1530Z", "in", "tasks.json") == \
        "s3://fr-deploy-" + ACCT + "/e1/cpu/cpu1_20261212T1530Z/in/tasks.json"
    with pytest.raises(ValueError):
        L.launch_key("cpu3_20261212T1530Z")


def test_cost_arithmetic():
    h = 0.357 + 100 * 0.08 / 720 + 0.005
    assert abs(L.hourly() - h) < 1e-12
    tasks = [task("a", 60), task("b", 30), task("c", 30)]
    wc = L.worst_case(tasks)
    assert wc["backstop_min"] == 10 + 63 + 33 + 33 + 2 == 141
    assert wc["billed_min"] == 146
    assert abs(wc["contract_usd"] - 141 / 60 * h) < 1e-12 and abs(wc["usd"] - 146 / 60 * h) < 1e-12
    assert wc["usd"] > wc["contract_usd"]
    assert abs(sum(wc["parts_usd"].values()) - wc["usd"]) < 1e-12


def test_budget_lines():
    assert L.max_timeout_sum("cpu1", 3) == 134 and L.max_timeout_sum("cpu2", 2) == 129
    # the launches of contract section 7 row (3): cpu1 = c7, c8 (two tasks), cpu2 = c12 (one task)
    assert L.max_timeout_sum("cpu1", len(L.CONTRACT_ORDER["cpu1"])) == 137
    assert L.max_timeout_sum("cpu2", len(L.CONTRACT_ORDER["cpu2"])) == 132
    assert L.cost_problems("cpu1", [task("c7", 45), task("c8", 92)], 0.0) == []          # 137 min fit
    assert L.cost_problems("cpu1", [task("c7", 45), task("c8", 93)], 0.0)               # 138 do not
    assert L.cost_problems("cpu2", [task("c12", 132)], 0.0) == []
    assert L.cost_problems("cpu2", [task("c12", 133)], 0.0)
    fits1 = [task("a", 100), task("b", 20), task("c", 14)]               # 134 min
    assert L.cost_problems("cpu1", fits1, 0.0) == []
    assert L.worst_case(fits1)["usd"] <= 1.00
    over1 = [task("a", 100), task("b", 20), task("c", 15)]               # 135 min
    assert any("budget line USD 1.00" in p for p in L.cost_problems("cpu1", over1, 0.0))
    fits2 = [task("a", 100), task("b", 29)]
    assert L.cost_problems("cpu2", fits2, 0.0) == [] and L.worst_case(fits2)["usd"] <= 0.95
    assert L.cost_problems("cpu2", [task("a", 100), task("b", 30)], 0.0)
    assert L.cost_problems("cpu2", fits2, 1.00) == []                    # 1.00 + at most 0.95 <= 2.00
    assert any("total" in p for p in L.cost_problems("cpu2", fits2, 1.10))


# ------------------------------------------------------------------------------------------
# collect path checks
NEEDLES = [("the account id", ACCT.encode(), False), ("the local home path", b"users/someone", True)]


def test_collect_tar_check(tmp_path):
    outs = ["experiments/c7/out"]
    ok = _tar(tmp_path / "ok.tar.gz", [("experiments/c7/out", None, "d"), ("experiments/c7/out/a.json", b"{}", "f")])
    assert L.check_output_tar(ok, outs, NEEDLES) == []
    cases = {"outside": [("experiments/c7/other.json", b"{}", "f")], "abs": [("/etc/x", b"1", "f")],
             "dotdot": [("experiments/c7/out/../../../x", b"1", "f")], "sym": [("experiments/c7/out/l", None, "sym")],
             "hard": [("experiments/c7/out/h", None, "hard")],
             "dup": [("experiments/c7/out/a", b"1", "f"), ("experiments/c7/out/A", b"2", "f")],
             "acct": [("experiments/c7/out/a", b"arn:aws:iam::" + ACCT.encode() + b":root", "f")],
             "home": [("experiments/c7/out/a", b'{"p": "C:/Users/Someone/x"}', "f")]}
    for label, members in cases.items():
        p = _tar(tmp_path / (label + ".tar.gz"), members)
        assert L.check_output_tar(p, outs, NEEDLES), label
    (tmp_path / "junk.tar.gz").write_bytes(b"not a tarball")
    assert L.check_output_tar(tmp_path / "junk.tar.gz", outs, NEEDLES)


def test_identity_scan_across_chunk_boundary():
    data = b"x" * ((1 << 20) - 5) + ACCT.encode() + b"y"
    assert L.scan(io.BytesIO(data), NEEDLES) == ["the account id"]
    assert L.scan(io.BytesIO(b"clean"), NEEDLES) == []


def test_install_outputs_all_or_nothing(tmp_path):
    root = tmp_path / "r"
    write(root / "experiments/c7/out/keep.json", "old\n")
    p = _tar(tmp_path / "t.tar.gz", [("experiments/c7/out/new.json", b"new\n", "f"),
                                     ("experiments/c7/out/keep.json", b"old\n", "f")])
    res = L.install_outputs(p, root)
    assert res == {"written": ["experiments/c7/out/new.json"], "same": ["experiments/c7/out/keep.json"],
                   "conflicts": []}
    assert (root / "experiments/c7/out/new.json").read_text() == "new\n"
    p2 = _tar(tmp_path / "t2.tar.gz", [("experiments/c7/out/third.json", b"3\n", "f"),
                                       ("experiments/c7/out/keep.json", b"CHANGED\n", "f")])
    res = L.install_outputs(p2, root)
    assert res["conflicts"] == ["experiments/c7/out/keep.json"] and res["written"] == []
    assert not (root / "experiments/c7/out/third.json").exists()
    assert (root / "experiments/c7/out/keep.json").read_text() == "old\n"


# ------------------------------------------------------------------------------------------
# refusals
def test_approvals_rules():
    g = good_approvals()
    assert L.approvals_problems(g, "cpu1", True) == [] and L.approvals_problems(g, "cpu2", False) == []
    assert L.approvals_problems({"launches": g["launches"]}, "cpu1", False) == []
    assert any("caller_root" in p for p in L.approvals_problems({"launches": g["launches"]}, "cpu1", True))
    assert any("no approval for launch cpu1" in p for p in L.approvals_problems({}, "cpu1", False))
    bad_usd = json.loads(json.dumps(g))
    bad_usd["launches"]["cpu1"]["usd"] = 0.99
    assert any("budget line 1.00" in p for p in L.approvals_problems(bad_usd, "cpu1", False))
    bad_usd["launches"]["cpu1"]["usd"] = True
    assert L.approvals_problems(bad_usd, "cpu1", False)
    for words in ("", "go ahead", '2026-12-12 "yes"', '"Use the AWS instance, go ahead"',
                  '2026-12-12 "Use the AWS instance, go ahead" (not yet)', "2026-12-12 Use the AWS instance, go ahead"):
        w = json.loads(json.dumps(g))
        w["launches"]["cpu1"]["words"] = words
        assert L.approvals_problems(w, "cpu1", False), words
    assert L.approvals_problems([], "cpu1", False)


def test_caller_rules(repo, monkeypatch):
    L._STATE.update(mode="--dry-run")
    answers = {}
    monkeypatch.setattr(L, "_run", lambda argv: answers["sts"])
    root = {"UserId": ACCT, "Account": ACCT, "Arn": "arn:aws:iam::" + ACCT + ":root"}
    answers["sts"] = FakeProc(0, json.dumps(root))
    with pytest.raises(SystemExit) as e:
        L.check_caller()
    assert "root user" in str(e.value) and ACCT not in L.scrub(str(e.value))
    L._STATE.update(allow_root=True, caller=None)
    assert L.check_caller() == "root"
    L._STATE.update(caller=None)
    answers["sts"] = FakeProc(0, json.dumps(dict(root, Arn="arn:aws:iam::" + ACCT + ":user/x")))
    assert L.check_caller() == "iam"
    L._STATE.update(caller=None)
    other = "1" * 12 if ACCT != "1" * 12 else "2" * 12
    answers["sts"] = FakeProc(0, json.dumps({"Account": other, "Arn": "arn:aws:iam::" + other + ":user/x"}))
    with pytest.raises(SystemExit) as e:
        L.check_caller()
    assert "not the bucket's" in str(e.value) and "<acct>" in L.scrub(str(e.value))
    L._STATE.update(caller=None)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    with pytest.raises(SystemExit) as e:
        L.check_caller()
    assert "AWS_ACCESS_KEY_ID set" in str(e.value)


def test_local_refusals(repo):
    fake = [task("a")]
    probs = L.local_problems("cpu1", fake, True)
    assert any("not the contract's order" in p for p in probs)
    assert L.local_problems("cpu1", contract_tasks("cpu1"), True) == []
    write(repo / "runs/cpu/cpu1_20261212T1530Z/launch.json", json.dumps({"worst_case_usd": 0.9}))
    probs = L.local_problems("cpu1", contract_tasks("cpu1"), True)
    assert any("launches once" in p for p in probs)
    assert L.local_problems("cpu2", contract_tasks("cpu2"), True) == []      # 0.9 + cpu2 worst case <= 2.00
    write(repo / "runs/cpu/cpu2_20261212T1600Z/launch.json", json.dumps({"worst_case_usd": 1.2}))
    assert any("total" in p for p in L.local_problems("cpu2", contract_tasks("cpu2"), True))


def test_unapproved_or_uncommitted_refused(repo, monkeypatch):
    monkeypatch.setattr(L, "approvals_at_head", lambda: (None, "experiments/cpu_runner/approvals.json not committed"))
    assert any("not committed" in p for p in L.local_problems("cpu1", contract_tasks("cpu1"), True))
    monkeypatch.setattr(L, "approvals_at_head", lambda: (good_approvals(), None))
    monkeypatch.setattr(L, "head_problem", lambda rel: "differs from its blob" if rel == L.RUNNER_PATH else None)
    assert any(L.RUNNER_PATH in p for p in L.local_problems("cpu1", contract_tasks("cpu1"), True))


def test_imported_rule_modules_must_equal_head(repo, monkeypatch):
    real_root = L.HERE.parents[1]                 # the real repository: L.ROOT points at the synthetic one here
    loaded = {Path(m.__file__).resolve() for m in (L.F, L.F.J, L.F.R)}
    assert loaded == {(real_root / p).resolve() for p in L.IMPORTED_PATHS}   # the HEAD check covers what was loaded
    for rel in L.IMPORTED_PATHS:
        monkeypatch.setattr(L, "head_problem", lambda r, rel=rel: "differs from its blob" if r == rel else None)
        probs = L.local_problems("cpu1", contract_tasks("cpu1"), True)
        assert any(rel in p and "differs" in p for p in probs), (rel, probs)


NO_ROOT_WORDS = {"launches": good_approvals()["launches"]}


@pytest.mark.parametrize("mode", ["--status", "--collect", "--submit"])
@pytest.mark.parametrize("appr", [(NO_ROOT_WORDS, None), (None, "experiments/cpu_runner/approvals.json not committed"),
                                  ({"caller_root": {"words": "2026-12-12 \"yes\""},
                                    "launches": NO_ROOT_WORDS["launches"]}, None)])
def test_allow_root_needs_caller_root_words_at_head(repo, tmp_path, monkeypatch, mode, appr):
    """FR-1's rule: --allow-root counts only with the author's caller_root words at HEAD, in every mode that calls
    AWS. These modes refuse before any AWS call (the fixture's _run fails the test on any call) and leave no lock."""
    monkeypatch.setattr(L, "approvals_at_head", lambda: appr)
    argv = ["cpu1", mode, "--allow-root"] + (["--tasks=" + tasks_file(tmp_path, contract_tasks("cpu1"))]
                                              if mode == "--submit" else [])
    with pytest.raises(SystemExit) as e:
        L.main(argv)
    assert str(e.value).startswith("REFUSE: --allow-root:") and not L.LOCK.exists()


def test_dry_run_allow_root_without_words(repo, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(L, "approvals_at_head", lambda: (NO_ROOT_WORDS, None))
    tf = "--tasks=" + tasks_file(tmp_path, contract_tasks("cpu1"))
    calls = []
    run, _ = aws_fake(calls, root=True)
    monkeypatch.setattr(L, "_run", run)
    with pytest.raises(SystemExit) as e:          # a root caller stays refused
        L.main(["cpu1", "--dry-run", "--allow-root", tf])
    assert "root user" in str(e.value) and "--allow-root was given, but" in str(e.value) and "caller_root" in str(e.value)
    assert [c[:2] for c in calls] == [["sts", "get-caller-identity"]]
    calls.clear()
    run, _ = aws_fake(calls, root=False)          # an IAM caller: the dry run goes on and lists the refusal
    monkeypatch.setattr(L, "_run", run)
    assert L.main(["cpu1", "--dry-run", "--allow-root", tf]) == 0
    text = capsys.readouterr().out
    assert "--submit would REFUSE: experiments/cpu_runner/approvals.json caller_root is missing" in text
    assert {L.classify(c) for c in calls} <= {"read", "dry"}


def test_allow_root_with_words_accepted_for_status(repo, tmp_path, monkeypatch, capsys):
    tasks = [task("c11_sft")]
    launched(repo, tmp_path, tasks)
    objects = {"status.json": json.dumps([{"task": "c11_sft", "state": "done", "rc": 0, "ts": "t"}]).encode()}
    run, _ = collect_fake(objects)
    monkeypatch.setattr(L, "_run", run)
    assert L.main(["cpu1", "--status", "--allow-root"]) == 0
    assert "1 of 1 task(s) final" in capsys.readouterr().out


def test_parse_args():
    assert L.parse_args(["cpu1", "--plan", "--tasks=t.json"])[:2] == ("cpu1", "--plan")
    for bad in (["cpu1", "--tasks=t.json"], ["cpu1", "--plan", "--submit", "--tasks=t"], ["cpu3", "--plan"],
                ["cpu1", "--plan", "--bogus"], ["cpu1", "--dry-run", "--tasks=t", "--out=x"],
                ["cpu1", "--plan", "--tasks"], ["cpu1", "--status", "--allow-root=yes"]):
        with pytest.raises(SystemExit):
            L.parse_args(bad)


def test_bundle_folder_inside_repo_refused(repo):
    with pytest.raises(SystemExit) as e:
        L.out_dir_for("cpu1", {"--out": str(repo / "x")}, "--plan")
    assert "inside the repository" in str(e.value)


def test_scrub():
    home = L.Path.home()
    s = L.scrub("s3://fr-deploy-%s/e1 %s %s" % (ACCT, home, home.as_posix()))
    assert ACCT not in s and str(home) not in s and "fr-deploy-<acct>" in s and "~" in s
    sha = "ab" + "123456789012" + "cd" * 25                    # a hex digest holding a 12-digit run stays whole
    assert L.scrub(sha) == sha and L.scrub_log(sha) != sha
    assert L.scrub_log("id 987654321098 here") == "id <acct> here"


# ------------------------------------------------------------------------------------------
# user data and the RunInstances request
def test_user_data():
    ud = L.render("cpu1_20261212T1530Z", 141, "a" * 64, "b" * 64, runner=REAL_RUNNER)
    lines = [ln for ln in ud.splitlines() if ln.strip() and not ln.startswith("#")]
    assert lines[0] == "set -u" and lines[1] == "shutdown -h +141"           # the backstop is the first command
    assert "trap 'shutdown -h now' EXIT" in ud and len(ud) < L.USER_DATA_MAX
    assert "__" not in ud.replace("__file__", "") and ud.encode("ascii")
    assert '--s3 "s3://fr-deploy-' + ACCT + '/e1/cpu/cpu1_20261212T1530Z"' in ud
    b64 = next(w.strip('"') for w in ud.split() if len(w) > 500)
    raw = gzip.decompress(__import__("base64").b64decode(b64))
    assert raw == REAL_RUNNER and hashlib.sha256(raw).hexdigest() in ud
    for opt in ("--tasks-sha256 " + "a" * 64, "--bundle-sha256 " + "b" * 64, "--uv-version " + L.UV_VERSION,
                "--task-pad-s 180", "--kill-grace-s 60"):
        assert opt in ud


def test_run_spec():
    ami = {"id": "ami-0123", "name": "al2023-ami-2023.9.1.0-kernel-6.1-x86_64", "created": "x", "root_device": "/dev/xvda"}
    s = L.run_spec("cpu1_20261212T1530Z", ami, "subnet-1", "tok")
    assert s["InstanceType"] == "c7i.2xlarge" and s["InstanceInitiatedShutdownBehavior"] == "terminate"
    assert s["IamInstanceProfile"] == {"Name": "fr-e1-runner"} and s["MetadataOptions"]["HttpTokens"] == "required"
    ebs = s["BlockDeviceMappings"][0]
    assert ebs["DeviceName"] == "/dev/xvda" and ebs["Ebs"] == {"VolumeSize": 100, "VolumeType": "gp3",
                                                               "DeleteOnTermination": True}
    assert not {"KeyName", "SecurityGroupIds", "SecurityGroups", "InstanceMarketOptions"} & set(s)
    assert s["ClientToken"] == "tok" and s["SubnetId"] == "subnet-1"
    assert L.client_token("cpu1_x", "b", "s1") == L.client_token("cpu1_x", "b", "s1") != L.client_token("cpu1_x", "b", "s2")


def image(iid, name, created, arch="x86_64", alias="amazon"):
    return {"ImageId": iid, "Name": name, "CreationDate": created, "Architecture": arch, "State": "available",
            "RootDeviceType": "ebs", "ImageOwnerAlias": alias, "RootDeviceName": "/dev/xvda"}


def test_choose_ami_and_prices():
    resp = {"Images": [image("ami-old", "al2023-ami-2023.9.1.0-kernel-6.1-x86_64", "2026-10-01T00:00:00.000Z"),
                       image("ami-new", "al2023-ami-2023.9.2.0-kernel-6.12-x86_64", "2026-12-01T00:00:00.000Z"),
                       image("ami-min", "al2023-ami-minimal-2023.9.3.0-kernel-6.12-x86_64", "2026-12-05T00:00:00Z"),
                       image("ami-arm", "al2023-ami-2023.9.3.0-kernel-6.12-arm64", "2026-12-06T00:00:00Z", "arm64"),
                       image("ami-mkt", "al2023-ami-2023.9.4.0-kernel-6.12-x86_64", "2026-12-07T00:00:00Z",
                             alias=None)]}
    a = L.choose_ami(resp)
    assert a["id"] == "ami-new" and a["root_device"] == "/dev/xvda"
    assert L.choose_ami(resp, "ami-old")["id"] == "ami-old" and L.choose_ami(resp, "ami-arm") is None
    assert L.choose_ami({"Images": []}) is None
    pl = {"PriceList": [price_item("BoxUsage:c7i.2xlarge", "0.3570000000")]}
    assert L.ondemand_prices(pl) == [0.357]
    assert L.ondemand_prices({"PriceList": [price_item("EBS:VolumeUsage.gp3", "0.08"),
                                            price_item("EBS:VolumeUsage.MULTI_AZ_1.gp3", "0.16")]},
                             "EBS:VolumeUsage.gp3") == [0.08]


def price_item(usage, usd):
    return json.dumps({"product": {"attributes": {"usagetype": usage}}, "terms": {"OnDemand": {"t": {
        "priceDimensions": {"d": {"unit": "Hrs", "pricePerUnit": {"USD": usd}}}}}}})


# ------------------------------------------------------------------------------------------
# no paying API in --plan or --dry-run
class FakeProc(object):
    def __init__(self, rc, out="", err=""):
        self.returncode, self.stdout, self.stderr = rc, out, err


def test_mode_gate(monkeypatch):
    monkeypatch.setattr(L, "_STATE", {"mode": None, "allow_root": False, "caller": "root"})
    monkeypatch.setattr(L, "_run", lambda argv: pytest.fail("an AWS call got past the mode gate: %r" % (argv[1:3],)))
    assert L.classify(["ec2", "describe-images"]) == "read" and L.classify(["sts", "get-caller-identity"]) == "read"
    assert L.classify(["ec2", "run-instances", "--dry-run"]) == "dry"
    assert L.classify(["ec2", "run-instances", "--cli-input-json", "x"]) == "launch"
    assert L.classify(["s3", "cp", "a", "s3://b/k"]) == "upload" and L.classify(["s3", "cp", "s3://b/k", "-"]) == "download"
    assert L.classify(["ec2", "terminate-instances"]) == "other" and L.classify(["s3", "rm", "s3://b/k"]) == "other"
    assert L.classify(["iam", "get-role-policy"]) == "other" and L.classify(["ssm", "get-parameter"]) == "other"
    for mode, args in (("--plan", ["sts", "get-caller-identity"]), ("--dry-run", ["ec2", "run-instances", "--x"]),
                       ("--dry-run", ["s3", "cp", "a", "s3://b/k"]), ("--status", ["s3", "cp", "a", "s3://b/k"]),
                       ("--collect", ["ec2", "run-instances", "--dry-run"]), ("--submit", ["ec2", "stop-instances"])):
        L._STATE.update(mode=mode)
        with pytest.raises(SystemExit) as e:
            L.run_aws(args)
        assert "not allowed in " + mode in str(e.value)


def tasks_file(tmp_path, tasks):
    p = tmp_path / "tasks.json"
    p.write_text(json.dumps(tasks), encoding="utf-8")
    return str(p)


def test_plan_makes_no_aws_call_and_writes_nothing_in_the_repo(repo, tmp_path, capsys):
    before = listing(repo)
    out = tmp_path / "planout"
    rc = L.main(["cpu1", "--plan", "--tasks=" + tasks_file(tmp_path, [task("a", 20)]), "--out=" + str(out)])
    text = capsys.readouterr().out
    assert rc == 0 and "PLAN: no AWS call" in text
    assert "--submit would REFUSE: task ids ['a'] are not the contract's order" in text
    assert (out / "bundle.tar.gz").is_file() and (out / "tasks.json").is_file()
    assert not (out / "user_data.sh").exists()                         # the real user data names the bucket
    ud = (out / "user_data.scrubbed.sh").read_text(encoding="ascii")
    assert ACCT not in ud and "s3://fr-deploy-<acct>/e1/cpu/cpu1_" in ud and "shutdown -h +" in ud
    for f in ("tasks.json", "MANIFEST.sha256", "user_data.scrubbed.sh"):
        assert ACCT not in (out / f).read_text(encoding="ascii"), f
    assert listing(repo) == before and ACCT not in text and str(L.Path.home()) not in text
    for word in ("bundle:", "worst case (budget check", "task", "experiments/demo/run.py"):
        assert word in text


def aws_fake(calls, ami_root="/dev/xvda", dry_code="DryRunOperation", capacity_first=False, root=True):
    acct = ACCT
    store = {}

    def run(argv):
        args = argv[1:]
        calls.append(args)
        a2 = tuple(args[:2])
        if a2 == ("sts", "get-caller-identity"):
            arn = "arn:aws:iam::%s:%s" % (acct, "root" if root else "user/x")
            return FakeProc(0, json.dumps({"UserId": "x", "Account": acct, "Arn": arn}))
        if a2 == ("pricing", "get-products"):
            usage = next((a.split("Value=")[1] for a in args if "Field=usagetype" in a), None)
            if "AmazonVPC" in args:
                return FakeProc(0, json.dumps({"PriceList": [price_item(usage, "0.005")]}))
            if any("volumeApiName" in a for a in args):
                return FakeProc(0, json.dumps({"PriceList": [price_item("EBS:VolumeUsage.gp3", "0.08")]}))
            return FakeProc(0, json.dumps({"PriceList": [price_item("BoxUsage:c7i.2xlarge", "0.357")]}))
        if a2 == ("ec2", "describe-images"):
            im = image("ami-new", "al2023-ami-2023.9.2.0-kernel-6.12-x86_64", "2026-12-01T00:00:00Z")
            im["RootDeviceName"] = ami_root
            return FakeProc(0, json.dumps({"Images": [im]}))
        if a2 == ("iam", "get-instance-profile"):
            return FakeProc(0, json.dumps({"InstanceProfile": {"Roles": [{"RoleName": "fr-e1-runner"}]}}))
        if a2 == ("iam", "get-role"):
            return FakeProc(0, json.dumps({"Role": {"AssumeRolePolicyDocument": {"Statement": [
                {"Principal": {"Service": "ec2.amazonaws.com"}}]}}}))
        if a2 == ("ec2", "describe-instance-type-offerings"):
            return FakeProc(0, json.dumps({"InstanceTypeOfferings": [{"Location": z} for z in
                                                                     ("us-east-1a", "us-east-1b", "us-east-1c")]}))
        if a2 == ("s3", "ls"):
            if args[2].endswith("/in/"):
                lines = ["2026-12-12 15:30:00 %12d %s" % (len(v), k.rsplit("/", 1)[1]) for k, v in store.items()]
                return FakeProc(0, "\n".join(lines) + "\n")
            return FakeProc(1, "")
        if a2 == ("s3", "cp"):
            src, dst = args[2], args[3]
            store[dst] = Path(src).read_bytes()
            return FakeProc(0, "")
        if a2 == ("ec2", "run-instances"):
            if "--dry-run" in args:
                return FakeProc(254, "", "An error occurred (%s) when calling the RunInstances operation: x" % dry_code)
            if capacity_first and not any(c[:2] == ["ec2", "run-instances"] and "--dry-run" not in c
                                          for c in calls[:-1]):
                return FakeProc(254, "", "An error occurred (InsufficientInstanceCapacity) when calling x")
            spec = json.loads(Path(args[args.index("--cli-input-json") + 1][len("file://"):]).read_text())
            return FakeProc(0, json.dumps({"Instances": [{"InstanceId": "i-0abc", "Spec": spec}]}))
        return FakeProc(255, "", "unexpected call %s" % (args[:2],))
    return run, store


def test_dry_run_calls_only_read_only_aws(repo, tmp_path, monkeypatch, capsys):
    calls = []
    run, store = aws_fake(calls)
    monkeypatch.setattr(L, "_run", run)
    before = listing(repo)
    rc = L.main(["cpu1", "--dry-run", "--allow-root", "--tasks=" + tasks_file(tmp_path, contract_tasks("cpu1"))])
    text = capsys.readouterr().out
    assert rc == 0 and "DRY RUN: nothing uploaded or launched" in text and "would REFUSE" not in text
    kinds = [L.classify(c) for c in calls]
    assert set(kinds) <= {"read", "dry"} and "dry" in kinds
    for c in calls:
        assert not (c[:2] == ["ec2", "run-instances"] and "--dry-run" not in c)
        assert c[:2] != ["s3", "cp"]
        assert "--profile" in c and c[c.index("--profile") + 1] == "default"
    assert store == {} and listing(repo) == before and ACCT not in text


def test_dry_run_reports_a_price_change(repo, tmp_path, monkeypatch, capsys):
    calls = []
    run, _ = aws_fake(calls)
    monkeypatch.setattr(L, "PRICE_USD_H", 0.35)
    monkeypatch.setattr(L, "_run", run)
    L.main(["cpu1", "--dry-run", "--allow-root", "--tasks=" + tasks_file(tmp_path, contract_tasks("cpu1"))])
    assert "would REFUSE: the instance list price is USD 0.357 now" in capsys.readouterr().out


def test_dry_run_root_needs_allow_root(repo, tmp_path, monkeypatch):
    calls = []
    run, _ = aws_fake(calls)
    monkeypatch.setattr(L, "_run", run)
    with pytest.raises(SystemExit) as e:
        L.main(["cpu1", "--dry-run", "--tasks=" + tasks_file(tmp_path, contract_tasks("cpu1"))])
    assert "root user" in str(e.value) and [c[:2] for c in calls] == [["sts", "get-caller-identity"]]


def test_submit_with_fakes_uploads_launches_and_records(repo, tmp_path, monkeypatch, capsys):
    calls = []
    run, store = aws_fake(calls, capacity_first=True)
    monkeypatch.setattr(L, "_run", run)
    rc = L.main(["cpu1", "--submit", "--allow-root", "--tasks=" + tasks_file(tmp_path, contract_tasks("cpu1"))])
    text = capsys.readouterr().out
    assert rc == 0 and "LAUNCHED cpu1_" in text and "capacity misses before it: us-east-1a" in text
    (d,) = L.launch_dirs("cpu1")
    rec = json.loads((d / "launch.json").read_text(encoding="ascii"))
    raw = (d / "launch.json").read_text(encoding="ascii")
    assert ACCT not in raw and "arn:" not in raw and rec["s3"] == "s3://fr-deploy-<acct>/e1/cpu/" + d.name
    assert rec["instance_id"] == "i-0abc" and rec["availability_zone"] == "us-east-1b" and rec["caller"] == "root"
    assert rec["worst_case_usd"] <= 1.00 and rec["task_ids"] == list(L.CONTRACT_ORDER["cpu1"])
    assert L.sha256_file(d / "tasks.json") == rec["tasks_sha256"]
    keys = sorted(k.split("/e1/cpu/")[1] for k in store)
    assert keys == [d.name + "/in/bundle.tar.gz", d.name + "/in/tasks.json"]
    launches = [c for c in calls if c[:2] == ["ec2", "run-instances"] and "--dry-run" not in c]
    assert len(launches) == 2                       # one capacity miss, then the launch
    assert not L.LOCK.exists()
    with pytest.raises(SystemExit) as e:            # a second launch of the same name is refused
        L.main(["cpu1", "--submit", "--allow-root", "--tasks=" + tasks_file(tmp_path, contract_tasks("cpu1"))])
    assert "launches once" in str(e.value)


def test_submit_refuses_without_approval(repo, tmp_path, monkeypatch):
    calls = []
    run, _ = aws_fake(calls)
    monkeypatch.setattr(L, "_run", run)
    monkeypatch.setattr(L, "approvals_at_head", lambda: ({"caller_root": good_approvals()["caller_root"],
                                                          "launches": {}}, None))
    with pytest.raises(SystemExit) as e:
        L.main(["cpu1", "--submit", "--allow-root", "--tasks=" + tasks_file(tmp_path, contract_tasks("cpu1"))])
    assert "no approval for launch cpu1" in str(e.value) and calls == []


# ------------------------------------------------------------------------------------------
# status and collect, end to end with fakes
def launched(repo, tmp_path, tasks):
    d = repo / "runs/cpu/cpu1_20261212T1530Z"
    d.mkdir(parents=True)
    (d / "tasks.json").write_text(json.dumps(tasks, indent=1) + "\n", encoding="ascii")
    rec = {"launch_id": d.name, "instance_id": "i-0abc", "region": "us-east-1", "worst_case_usd": 0.9,
           "tasks_sha256": L.sha256_file(d / "tasks.json")}
    (d / "launch.json").write_text(json.dumps(rec), encoding="ascii")
    return d


def _ago(minutes):
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%S+00:00")


def collect_fake(objects, state="terminated", launch_time="2026-12-12T15:31:00+00:00"):
    calls = []

    def run(argv):
        args = argv[1:]
        calls.append(args)
        if args[:2] == ["sts", "get-caller-identity"]:
            return FakeProc(0, json.dumps({"Account": ACCT, "Arn": "arn:aws:iam::" + ACCT + ":root"}))
        if args[:2] == ["ec2", "describe-instances"]:
            return FakeProc(0, json.dumps({"Reservations": [{"Instances": [{
                "State": {"Name": state}, "LaunchTime": launch_time,
                "StateTransitionReason": "User initiated (2026-12-12 17:00:00 GMT)"}]}]}))
        if args[:2] == ["s3", "cp"]:
            key = args[2].split("/e1/cpu/cpu1_20261212T1530Z/")[1]
            if key not in objects:
                return FakeProc(1, "", "404")
            if args[3] == "-":
                return FakeProc(0, objects[key].decode("utf-8"))
            Path(args[3]).write_bytes(objects[key])
            return FakeProc(0, "")
        return FakeProc(255, "", "unexpected")
    return run, calls


def tar_bytes(members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in members:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def test_collect_end_to_end(repo, tmp_path, monkeypatch, capsys):
    tasks = [task("c11_sft", outputs=["experiments/demo/out_a"]), task("n1_prep", outputs=["experiments/demo/out_b"]),
             task("c7", outputs=["experiments/demo/out_c"])]
    d = launched(repo, tmp_path, tasks)
    status = [{"task": "c11_sft", "state": "done", "rc": 0, "ts": "t"},
              {"task": "n1_prep", "state": "failed", "rc": 3, "ts": "t"},
              {"task": "c7", "state": "done", "rc": 0, "ts": "t"}]
    objects = {"status.json": json.dumps(status).encode(),
               "out/c11_sft.tar.gz": tar_bytes([("experiments/demo/out_a/r.json", b'{"v": 1}')]),
               "out/n1_prep.tar.gz": tar_bytes([("experiments/demo/out_a/stolen.json", b"x")]),   # not its output
               "out/c7.tar.gz": tar_bytes([("experiments/demo/out_c/s.json", b"bucket fr-deploy-" + ACCT.encode())]),
               "logs/c11_sft.log": ("line with %s inside\n" % ACCT).encode(), "logs/_runner.log": b"boot\n"}
    run, calls = collect_fake(objects)
    monkeypatch.setattr(L, "_run", run)
    L._STATE.update(mode="--collect", allow_root=True)
    rc = L.cmd_collect("cpu1", {})
    text = capsys.readouterr().out
    assert rc == 1 and ACCT not in text
    assert (repo / "experiments/demo/out_a/r.json").read_bytes() == b'{"v": 1}'
    assert not (repo / "experiments/demo/out_a/stolen.json").exists()
    assert not (repo / "experiments/demo/out_c").exists()                    # held the account id
    assert "<acct>" in (d / "logs/c11_sft.log").read_text() and ACCT not in (d / "logs/c11_sft.log").read_text()
    summary = json.loads((d / "collect.json").read_text())["tasks"]
    assert summary["c11_sft"]["outputs"] == {"written": 1, "same": 0, "conflicts": 0}
    assert summary["n1_prep"]["outputs"].startswith("REFUSED") and "outside" in summary["n1_prep"]["outputs"]
    assert "account id" in summary["c7"]["outputs"]
    who = _tar(tmp_path / "who.tar.gz", [("experiments/demo/out_a/w.txt", b"by SOME AUTHOR", "f")])
    assert any("git name or email" in p for p in L.check_output_tar(who, ["experiments/demo/out_a"]))
    assert (d / "collected.sha256").read_text().strip().endswith("experiments/demo/out_a/r.json")
    assert {L.classify(c) for c in calls} <= {"read", "download"}


def test_collect_waits_for_running_tasks(repo, tmp_path, monkeypatch):
    tasks = [task("c11_sft"), task("n1_prep", outputs=["experiments/demo/o2"])]
    launched(repo, tmp_path, tasks)
    objects = {"status.json": json.dumps([{"task": "c11_sft", "state": "running", "rc": RT.RC_RUNNING,
                                           "ts": "t"}]).encode()}
    run, _ = collect_fake(objects, state="running", launch_time=_ago(10))
    monkeypatch.setattr(L, "_run", run)
    L._STATE.update(mode="--collect", allow_root=True)
    with pytest.raises(SystemExit) as e:
        L.cmd_collect("cpu1", {})
    assert "not final" in str(e.value)
    run, _ = collect_fake(objects, state="terminated")          # instance down: the tasks are lost, collect runs
    monkeypatch.setattr(L, "_run", run)
    L._STATE.update(caller=None)
    assert L.cmd_collect("cpu1", {}) == 0


def test_status_and_its_shape_check(repo, tmp_path, monkeypatch, capsys):
    tasks = [task("c11_sft")]
    d = launched(repo, tmp_path, tasks)
    objects = {"status.json": json.dumps([{"task": "c11_sft", "state": "done", "rc": 0, "ts": "t"}]).encode()}
    run, calls = collect_fake(objects)
    monkeypatch.setattr(L, "_run", run)
    L._STATE.update(mode="--status", allow_root=True)
    assert L.cmd_status("cpu1", {}) == 0
    text = capsys.readouterr().out
    assert "c11_sft" in text and "done" in text and "1 of 1 task(s) final" in text
    assert json.loads((d / "instance_hours.json").read_text())["source"] == "end"
    for bad in ('{"task": "c11_sft"}', '[{"task": "zz", "state": "done", "rc": 0, "ts": "t"}]',
                '[{"task": "c11_sft", "state": "ok", "rc": 0, "ts": "t"}]',
                '[{"task": "c11_sft", "state": "done", "rc": "0", "ts": "t"}]',
                '[{"task": "c11_sft", "state": "running", "rc": null, "ts": "t"}]',      # rc: int, always
                '[{"task": "c11_sft", "state": "done", "rc": true, "ts": "t"}]'):
        with pytest.raises(ValueError):
            L.parse_status(bad, ["c11_sft"])
    assert L.parse_status('[{"task": "c11_sft", "state": "running", "rc": %d, "ts": "t"}]' % RT.RC_RUNNING,
                          ["c11_sft"])["c11_sft"]["rc"] == RT.RC_RUNNING


def test_status_flags_an_instance_past_its_backstop(repo, tmp_path, monkeypatch, capsys):
    tasks = [task("c11_sft")]                     # backstop 10 + 33 + 2 = 45 min, + 5 boot slack: 50 min
    d = launched(repo, tmp_path, tasks)
    objects = {"status.json": json.dumps([{"task": "c11_sft", "state": "running", "rc": RT.RC_RUNNING,
                                           "ts": "t"}]).encode()}
    L._STATE.update(mode="--status", allow_root=True)
    run, calls = collect_fake(objects, state="running", launch_time=_ago(51))
    monkeypatch.setattr(L, "_run", run)
    assert L.cmd_status("cpu1", {}) == 2
    text = capsys.readouterr().out
    assert "PAST BACKSTOP" in text and "i-0abc" in text and "never terminates" in text
    assert {L.classify(c) for c in calls} <= {"read", "download"}           # it reports; it terminates nothing
    for state, ago in (("running", 49), ("terminated", 600), ("stopped", 600)):
        L._STATE.update(caller=None)
        run, _ = collect_fake(objects, state=state, launch_time=_ago(ago))
        monkeypatch.setattr(L, "_run", run)
        L.cmd_status("cpu1", {})
        assert "PAST BACKSTOP" not in capsys.readouterr().out, (state, ago)
    L._STATE.update(caller=None, mode="--collect")                         # collect's refusal names it too
    run, _ = collect_fake(objects, state="running", launch_time=_ago(51))
    monkeypatch.setattr(L, "_run", run)
    with pytest.raises(SystemExit) as e:
        L.cmd_collect("cpu1", {})
    assert "not final" in str(e.value) and "PAST BACKSTOP" in str(e.value)


def test_past_backstop_arithmetic():
    now = datetime(2026, 12, 12, 18, 0, tzinfo=timezone.utc)
    rec = {"backstop_min": 100, "boot_slack_min": 5, "submitted_utc": "2026-12-12T16:00:00Z"}
    up = {"state": "running", "launch": now - timedelta(minutes=106), "end": None}
    h, limit = L.past_backstop(rec, [], up, now)
    assert abs(h - 106 / 60) < 1e-9 and abs(limit - 105 / 60) < 1e-9
    assert L.past_backstop(rec, [], dict(up, launch=now - timedelta(minutes=104)), now) is None
    assert L.past_backstop(rec, [], dict(up, state="pending"), now)
    assert L.past_backstop(rec, [], dict(up, state="shutting-down"), now) is None
    assert L.past_backstop(rec, [], dict(up, launch=None), now)              # submitted_utc 120 min ago stands in
    assert L.past_backstop(dict(rec, submitted_utc=None), [], dict(up, launch=None), now) is None
    no_b = {"submitted_utc": "2026-12-12T17:00:00Z"}                        # no backstop in the record: from tasks
    assert L.past_backstop(no_b, [task("a", 30)], dict(up, launch=None), now) is not None    # 60 > 45 + 5
    assert L.past_backstop(no_b, [task("a", 60)], dict(up, launch=None), now) is None        # 60 < 75 + 5


def test_process_guard_blocks_real_commands():
    import subprocess
    for argv in (["aws", "--version"], ["pip", "install", "x"], ["python3", "-c", "1"], ["git", "status"]):
        with pytest.raises(pytest.fail.Exception):
            subprocess.run(argv)
    with pytest.raises(pytest.fail.Exception):
        L._run(["aws", "sts", "get-caller-identity"])          # the launcher's one door to AWS

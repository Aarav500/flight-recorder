import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""launch_cpu_aws: bundle, task-spec schema, cost arithmetic, collect path checks, refusals, and that --plan and
--dry-run never reach a paying API. Tiny synthetic fixtures only; every AWS answer is a fake handed to
launch_cpu_aws._run, and the account id is taken from the module, never written out here."""
import gzip
import hashlib
import io
import json
import shutil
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
    prefix = hashlib.sha256(ext.read_bytes()).hexdigest()[:8]
    monkeypatch.setattr(L, "EXT_SOURCES", {"_ext/apps/train.jsonl": (("data", "apps", "train.jsonl"), prefix)})
    monkeypatch.setattr(L, "ROOT", r)
    monkeypatch.setattr(L, "RUNS_DIR", r / "runs" / "cpu")
    monkeypatch.setattr(L, "LOCK", r / "runs" / "cpu" / "launch.lock")
    monkeypatch.setattr(L, "runner_bytes", lambda: REAL_RUNNER)
    monkeypatch.setattr(L, "head_problem", lambda rel: None)
    monkeypatch.setattr(L, "_head_check_run", lambda argv: (0, "HEAD record: current"))
    monkeypatch.setattr(L, "TASKS_FILE", {})                             # these tests use synthetic task lists
    check = write(r / L.HEAD_CHECKS["cpu5"][0][0], "print('stand-in for the check script')\n")
    write(r / L.PINS_ADDED["cpu5"], "ADD %s %s 2026-12-21 synthetic\n" % (
        L.HEAD_CHECKS["cpu5"][0][0], hashlib.sha256(check.read_bytes()).hexdigest()))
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
    w19 = 'the author: %s; his yes to cpu4 and cpu5: 2026-12-19 "synthetic yes"' % L.AWS_WORDS     # row (7)
    w21 = "the author: %s" % L.CHECK_WORDS                                                     # cpu5t
    w22 = "the author: %s" % L.C1C_WORDS                                                       # cpu5c
    w22s = "the author: %s" % L.SUPP_WORDS                                                     # cpu5s
    w22x = "the author: %s" % L.CROSS_WORDS                                                    # cpu5x
    return {"caller_root": {"words": w}, "caller_root_1219": {"words": w19}, "caller_root_1221": {"words": w21},
            "caller_root_1222": {"words": w22}, "caller_root_1222s": {"words": w22s},
            "caller_root_1222x": {"words": w22x},
            "launches": {"cpu1": {"usd": 1.00, "words": w}, "cpu2": {"usd": 0.50, "words": w},
                         "cpu3": {"usd": 0.70, "words": w}, "cpu4": {"usd": 0.60, "words": w19},
                         "cpu5": {"usd": 0.60, "words": w19}, "cpu5t": {"usd": 0.25, "words": w21},
                         "cpu5c": {"usd": 0.60, "words": w22}, "cpu5s": {"usd": 0.19, "words": w22s},
                         "cpu5x": {"usd": 0.19, "words": w22x}}}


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


def test_readme_documents_row6_and_public_text_rules():
    """Row (7), 2026-12-19: the README gives the author's reason, the new launches, their arithmetic and the new
    total; the README, the launcher and this file name no venue and keep lines to 118 characters."""
    text = (L.HERE / "README.md").read_text(encoding="utf-8")
    assert '"Do everything in aws"' in text and "2026-12-19" in text and "row (7)" in text
    assert "DELEGATED 2026-12-19" in text and "caller_root_1219" in text and "launch4_tasks.json" in text
    for fig in ("USD 4.00", "0.1866", "3.1642", "3.3508", "3.5373", "USD 3.00", "0.4850", "0.5161", "0.5286",
                "0.5597", "1.7091", "2.7849", "2.9091", "73 min", "76 min"):
        assert fig in text, fig
    for path in (L.HERE / "README.md", L.HERE / "launch_cpu_aws.py", Path(__file__)):
        body = path.read_bytes()
        assert b"\r" not in body and all(b < 128 for b in body), path.name
        lines = body.decode("ascii").splitlines()
        assert [i + 1 for i, ln in enumerate(lines) if len(ln) > 118] == [], path.name
        for venue in ("neur" + "ips", "tm" + "lr", "ic" + "lr", "ic" + "ml"):
            assert venue not in body.decode("ascii").casefold(), (path.name, venue)


def _needs_entries(folder, mod, funcs):
    sys.path.insert(0, str(L.HERE.parents[1] / "experiments" / folder))
    try:
        m = __import__(mod)
        return [getattr(m, f)() for f in funcs]
    finally:
        sys.path.pop(0)


@pytest.mark.parametrize("name, fname, folder, mod, funcs", [
    ("cpu4", "launch4_tasks.json", "j6_free_reads_1219", "j6_needs", ("task_entry_a", "task_entry_b")),
    ("cpu5", "launch5_tasks.json", "kjudge_e1b", "kjudge_needs", ("task_entry",))])
def test_launch4_and_launch5_tasks_files_are_their_needs_entries(name, fname, folder, mod, funcs):
    """Row (7), C2: launch4_tasks.json is [j6_needs.task_entry_a(), j6_needs.task_entry_b()] and launch5_tasks.json
    is [kjudge_needs.task_entry(), kjudge_supp.task_entry()], unchanged, each in the contract's order and within its
    USD 0.60 line, also after the four recorded launches (USD 1.7091) and the other new launch at its full line.
    Skipped until the main session writes the file. No disk check of the needs here (the real --plan does that); no
    run file is read."""
    p = L.HERE / fname
    if not p.is_file():
        pytest.skip("%s is not written yet (the main session makes it from %s, contract row (7), C2)" % (fname, mod))
    tasks = json.loads(p.read_text(encoding="utf-8"))
    want = _needs_entries(folder, mod, funcs)
    if name == "cpu5":
        want += _needs_entries("kjudge_supp", "kjudge_supp", ("task_entry",))
    assert tasks == want
    assert RT.validate_tasks(tasks) == [] and tuple(t["id"] for t in tasks) == L.CONTRACT_ORDER[name]
    assert sum(t["timeout_min"] for t in tasks) <= L.max_timeout_sum(name, len(tasks))
    assert L.cost_problems(name, tasks, 0.0) == [] and L.worst_case(tasks)["usd"] <= L.BUDGET_USD[name]
    other = "cpu5" if name == "cpu4" else "cpu4"
    assert L.cost_problems(name, tasks, RECORDED_1212 + L.BUDGET_USD[other]) == []
    for t in tasks:
        assert t["python"] == "3.13.14" and all(L.excluded(n) is None for n in t["needs"])
        paper = sorted(n for n in t["needs"] if n.split("/")[0].casefold() == "paper")
        # J6 needs no paper/ file. C24's analysis imports the four paper/analysis files of row (1), which its frozen
        # PRESPEC.md pins (pins-untracked), as cpu1's c7 does, and no other paper/ path.
        assert paper == ([] if name == "cpu4" else sorted(L.PAPER_ALLOWED))
    if name == "cpu4":
        assert [t["timeout_min"] for t in tasks] == [30, 30]          # C3 and C4
    else:
        # the two together keep cpu4 + cpu5 at the USD 1.02 the author said yes to (test_budget_lines_row6)
        assert [t["timeout_min"] for t in tasks] == [40, 18]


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


def test_launch2_and_launch3_tasks_files_are_the_two_c12_passes():
    """Contract section 7 row (4): launch2_tasks.json holds exactly c12_needs.fit_task_entry() (task c12_fit) and
    launch3_tasks.json exactly c12_needs.task_entry() (task c12); each fits its budget line with the launcher's own
    check, also with cpu1's worst case recorded first, and the two never declare overlapping outputs. No disk check of
    the needs here (the real --plan does that); no run file is read."""
    real_root = L.HERE.parents[1]
    sys.path.insert(0, str(real_root / "experiments" / "c12_drift_noise"))
    try:
        import c12_needs as N
        fit, full = N.fit_task_entry(), N.task_entry()
    finally:
        sys.path.pop(0)
    t2 = json.loads((L.HERE / "launch2_tasks.json").read_text(encoding="utf-8"))
    t3 = json.loads((L.HERE / "launch3_tasks.json").read_text(encoding="utf-8"))
    assert t2 == [fit] and t3 == [full]
    for name, tasks in (("cpu2", t2), ("cpu3", t3)):
        assert RT.validate_tasks(tasks) == [] and tuple(t["id"] for t in tasks) == L.CONTRACT_ORDER[name]
        assert sum(t["timeout_min"] for t in tasks) <= L.max_timeout_sum(name, len(tasks))
        assert L.cost_problems(name, tasks, 0.0) == [] and L.worst_case(tasks)["usd"] <= L.BUDGET_USD[name]
        for t in tasks:
            assert [n for n in t["needs"] if n.split("/")[0].casefold() == "paper"] == list(L.PAPER_ALLOWED)
            assert all(L.excluded(n) is None for n in t["needs"])
    assert t2[0]["cmd"][-1] == "--fit-only" and "--fit-only" not in t3[0]["cmd"]
    assert RT.validate_tasks(t2 + t3) == []                                 # no output of one under the other's
    t1 = json.loads((L.HERE / "launch1_tasks.json").read_text(encoding="utf-8"))
    w1 = L.worst_case(t1)["usd"]
    assert abs(w1 - 0.7960) < 5e-5                                          # contract row (4)'s cpu1 figure
    assert L.cost_problems("cpu2", t2, w1) == []                            # recorded cpu1, then cpu2
    assert L.cost_problems("cpu3", t3, w1 + L.worst_case(t2)["usd"]) == []  # recorded cpu1 and cpu2, then cpu3
    assert L.cost_problems("cpu3", t3, w1 + L.BUDGET_USD["cpu2"]) == []     # even at cpu2's full line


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
    assert RT.validate_tasks(contract_tasks("cpu3"), L.need_problem) == []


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
    (_bad(timeout_min=0), "timeout_min"), (_bad(timeout_min=241), "timeout_min"),
    (_bad(timeout_min=True), "timeout_min"), (_bad(timeout_min=30.0), "timeout_min"), (_bad(outputs=[]), "outputs"),
    (_bad(outputs=["experiments"]), "top-level"),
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
    assert L.BUDGET_USD == {"cpu1": 1.00, "cpu2": 0.50, "cpu3": 0.70,                 # rows (3), (4)
                            "cpu4": 0.60, "cpu5": 0.60,                               # row (7), 2026-12-19
                            "cpu5t": 0.25, "cpu5c": 0.60, "cpu5s": 0.19, "cpu5x": 0.19}   # 2026-12-21, 2026-12-22
    assert L.TOTAL_USD == 4.00                          # 2026-12-22; USD 3.00 from row (7), USD 2.00 before it
    assert L.LAUNCH_NAMES == ("cpu1", "cpu2", "cpu3", "cpu4", "cpu5", "cpu5t", "cpu5c", "cpu5s", "cpu5x")
    assert set(L.BUDGET_USD) == set(L.CONTRACT_ORDER) == set(L.LAUNCH_NAMES) == set(L.LAUNCH_WORDS) == \
        set(L.ROOT_KEY)
    # row (4): cpu1's worst case USD 0.7960 + 0.50 + 0.70 = USD 1.996 <= 2.00 (cpu1's 1.00 line is not its worst case)
    assert 0.7960 + L.BUDGET_USD["cpu2"] + L.BUDGET_USD["cpu3"] <= 2.00
    assert L.CONTRACT_ORDER == {"cpu1": ("c7", "c8"), "cpu2": ("c12_fit",), "cpu3": ("c12",),    # rows (3), (4)
                                "cpu4": ("j6reads", "j6reads_b"),                              # row (7)
                                "cpu5": ("kjudge", "kjudge_supp"), "cpu5t": ("cpu5checks",),
                                "cpu5c": ("c1c_count",), "cpu5s": ("kjudge_supp",),
                                "cpu5x": ("kjudge_crosscheck",)}
    assert L.PREREQUISITE == {"cpu3": ("cpu2", "c12_fit")}                            # row (7) adds none
    assert (L.INSTANCE_TYPE, L.REGION, L.VOLUME_GB, L.INSTANCE_PROFILE) == ("c7i.2xlarge", "us-east-1", 100,
                                                                            "fr-e1-runner")
    assert L.S3_ROOT == "e1/cpu" and L.S3_ROOT.startswith("e1/")         # the runner role's prefix
    assert L.BUCKET_REGION == "us-east-1" and L.SUBNETS and all(z.startswith("us-east-1") for z in L.SUBNETS)
    assert L.s3_uri("cpu1_20261212T1530Z", "in", "tasks.json") == \
        "s3://fr-deploy-" + ACCT + "/e1/cpu/cpu1_20261212T1530Z/in/tasks.json"
    assert L.launch_key("cpu3_20261212T1530Z") == "e1/cpu/cpu3_20261212T1530Z"
    assert L.launch_key("cpu4_20261219T1530Z") == "e1/cpu/cpu4_20261219T1530Z"            # row (7)
    assert L.launch_key("cpu5_20261219T1530Z") == "e1/cpu/cpu5_20261219T1530Z"
    assert L.launch_key("cpu5t_20261221T1530Z") == "e1/cpu/cpu5t_20261221T1530Z"
    for bad in ("cpu6_20261219T1530Z", "cpu0_20261212T1530Z", "cpu3_20261212T1530", "cpu3", "cpu45_20261219T1530Z",
                "cpu4_cpu5_20261219T1530Z", "xcpu4_20261219T1530Z", "cpu4_20261219T1530Zx"):
        with pytest.raises(ValueError):
            L.launch_key(bad)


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
    assert L.max_timeout_sum("cpu1", 3) == 134 and L.max_timeout_sum("cpu2", 2) == 57
    # rows (3) and (4): cpu1 = c7, c8 (two tasks); cpu2 = c12_fit (one task); cpu3 = c12 (one task)
    assert L.max_timeout_sum("cpu1", len(L.CONTRACT_ORDER["cpu1"])) == 137
    assert L.max_timeout_sum("cpu2", len(L.CONTRACT_ORDER["cpu2"])) == 60    # floor(0.50 / 0.373111 x 60) = 80 - 20
    assert L.max_timeout_sum("cpu3", len(L.CONTRACT_ORDER["cpu3"])) == 92    # floor(0.70 / 0.373111 x 60) = 112 - 20
    assert L.cost_problems("cpu1", [task("c7", 45), task("c8", 92)], 0.0) == []          # 137 min fit
    assert L.cost_problems("cpu1", [task("c7", 45), task("c8", 93)], 0.0)               # 138 do not
    assert L.cost_problems("cpu2", [task("c12_fit", 60)], 0.0) == []                     # billed 80 min, USD 0.4975
    assert any("budget line USD 0.50" in p for p in L.cost_problems("cpu2", [task("c12_fit", 61)], 0.0))
    assert L.cost_problems("cpu3", [task("c12", 92)], 0.0) == []                         # billed 112 min, USD 0.6965
    assert any("budget line USD 0.70" in p for p in L.cost_problems("cpu3", [task("c12", 93)], 0.0))
    fits1 = [task("a", 100), task("b", 20), task("c", 14)]               # 134 min
    assert L.cost_problems("cpu1", fits1, 0.0) == []
    assert L.worst_case(fits1)["usd"] <= 1.00
    over1 = [task("a", 100), task("b", 20), task("c", 15)]               # 135 min
    assert any("budget line USD 1.00" in p for p in L.cost_problems("cpu1", over1, 0.0))
    fits2 = [task("a", 40), task("b", 17)]                               # 57 min
    assert L.cost_problems("cpu2", fits2, 0.0) == [] and L.worst_case(fits2)["usd"] <= 0.50
    assert L.cost_problems("cpu2", [task("a", 40), task("b", 18)], 0.0)
    assert L.cost_problems("cpu2", fits2, 3.50) == []                    # 3.50 + at most 0.50 <= 4.00
    assert any("total" in p for p in L.cost_problems("cpu2", fits2, 3.51))
    assert L.cost_problems("cpu3", [task("c12", 92)], 0.7960 + 0.50) == []                # row (4): USD 1.996 in all
    # the total is USD 4.00 since 2026-12-22 (USD 3.00 refused this from 2.31 up): 3.31 + 0.6965 > 4.00
    assert L.cost_problems("cpu3", [task("c12", 92)], 2.31) == []
    assert any("total" in p for p in L.cost_problems("cpu3", [task("c12", 92)], 3.31))


# The four recorded launches as the launcher counts them (row (5)): the setup-failed cpu1_20261212T1850Z at its bound,
# then cpu1_20261212T2006Z, cpu2_20261212T2029Z and cpu3_20261212T2052Z at the worst cases their launch.json holds.
RECORDED_1212 = 0.104678 + 0.79597 + 0.404204 + 0.404204


def test_budget_lines_row6():
    """Contract section 7 row (7), 2026-12-19: cpu4 (j6reads, j6reads_b) and cpu5 (kjudge, and since 2026-12-21
    kjudge_supp), USD 0.60 each, within the total for every CPU launch together, at the 12-12 hourly figure USD
    0.373111."""
    h = L.hourly()
    assert abs(h - 0.373111) < 5e-7 and int(0.60 / h * 60) == 96             # 96 billed minutes fit a 0.60 line
    assert L.max_timeout_sum("cpu4", len(L.CONTRACT_ORDER["cpu4"])) == 73    # 96 - 5 - 10 - 2 - 2 x 3
    assert L.max_timeout_sum("cpu5", len(L.CONTRACT_ORDER["cpu5"])) == 73    # the same, with two tasks
    assert L.max_timeout_sum("cpu5", 1) == 76                                # 96 - 5 - 10 - 2 - 3
    t4 = [task("j6reads", 30), task("j6reads_b", 30)]                        # C3 and C4: 30 min each
    wc4 = L.worst_case(t4)
    assert wc4["backstop_min"] == 10 + 33 + 33 + 2 == 78 and wc4["billed_min"] == 83
    assert abs(wc4["contract_usd"] - 0.4850) < 5e-5 and abs(wc4["usd"] - 0.5161) < 5e-5
    t5 = [task("kjudge", 70)]                                                # C5: at most 70 min
    wc5 = L.worst_case(t5)
    assert wc5["backstop_min"] == 10 + 73 + 2 == 85 and wc5["billed_min"] == 90
    assert abs(wc5["contract_usd"] - 0.5286) < 5e-5 and abs(wc5["usd"] - 0.5597) < 5e-5
    assert L.cost_problems("cpu4", t4, 0.0) == [] and L.cost_problems("cpu5", t5, 0.0) == []
    # budget refusals: one minute past the most that fits
    assert L.cost_problems("cpu4", [task("j6reads", 43), task("j6reads_b", 30)], 0.0) == []      # 73 min, USD 0.5970
    assert any("budget line USD 0.60" in p and "at most 73 fit" in p
               for p in L.cost_problems("cpu4", [task("j6reads", 44), task("j6reads_b", 30)], 0.0))
    assert L.cost_problems("cpu5", [task("kjudge", 76)], 0.0) == []                               # USD 0.5970
    assert any("budget line USD 0.60" in p and "at most 76 fit" in p
               for p in L.cost_problems("cpu5", [task("kjudge", 77)], 0.0))
    # cpu5 as launch5_tasks.json has it: with cpu4, the USD 1.02 the author said yes to on 2026-12-19
    both = L.worst_case([task("kjudge", 40), task("kjudge_supp", 18)])
    assert both["backstop_min"] == 76 and abs(both["usd"] - 0.5037) < 5e-5
    assert abs(both["usd"] + wc4["usd"] - 1.0198) < 5e-5
    assert abs(RECORDED_1212 + wc4["usd"] + both["usd"] - 2.7289) < 5e-5
    # the total: recorded USD 1.7091, then cpu4, then cpu5
    assert abs(RECORDED_1212 - 1.7091) < 5e-5
    assert L.cost_problems("cpu4", t4, RECORDED_1212) == []
    assert L.cost_problems("cpu5", t5, RECORDED_1212 + wc4["usd"]) == []                         # USD 2.7849 in all
    assert abs(RECORDED_1212 + wc4["usd"] + wc5["usd"] - 2.7849) < 5e-5
    assert L.cost_problems("cpu5", [task("kjudge", 76)], RECORDED_1212 + L.BUDGET_USD["cpu4"]) == []
    assert RECORDED_1212 + L.BUDGET_USD["cpu4"] + L.BUDGET_USD["cpu5"] <= L.TOTAL_USD             # USD 2.9091
    assert RECORDED_1212 + wc4["usd"] + wc5["usd"] > 2.00                     # the old total would have refused cpu5
    # total refusals: just over USD 4.00 is refused, just under is not
    assert any("above the USD 4.00 total" in p for p in L.cost_problems("cpu5", t5, 4.00 - wc5["usd"] + 1e-4))
    assert L.cost_problems("cpu5", t5, 4.00 - wc5["usd"] - 1e-4) == []
    assert any("above the USD 4.00 total" in p for p in L.cost_problems("cpu4", t4, 4.00 - wc4["usd"] + 1e-4))
    assert L.cost_problems("cpu4", t4, 4.00 - wc4["usd"] - 1e-4) == []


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
    assert L.approvals_problems(g, "cpu3", True) == []                        # cpu3 is read like the others
    no3 = json.loads(json.dumps(g))
    del no3["launches"]["cpu3"]
    assert any("no approval for launch cpu3" in p for p in L.approvals_problems(no3, "cpu3", False))
    assert L.approvals_problems(no3, "cpu2", False) == []
    old = json.loads(json.dumps(g))
    old["launches"]["cpu2"]["usd"] = 0.95                     # row (3)'s cpu2 line, replaced by row (4)
    assert any("launches.cpu2.usd is 0.95, not the budget line 0.50" in p for p in L.approvals_problems(old, "cpu2",
                                                                                                         False))
    old["launches"]["cpu3"]["usd"] = 0.50
    assert any("budget line 0.70" in p for p in L.approvals_problems(old, "cpu3", False))
    old["launches"]["cpu3"] = {"usd": 0.70, "words": "go ahead"}
    assert any("launches.cpu3.words" in p for p in L.approvals_problems(old, "cpu3", False))
    assert L.approvals_problems({"launches": g["launches"]}, "cpu1", False) == []
    assert any("caller_root" in p for p in L.approvals_problems({"launches": g["launches"]}, "cpu1", True))
    assert any("no approval for launch cpu1" in p for p in L.approvals_problems({}, "cpu1", False))
    bad_usd = json.loads(json.dumps(g))
    bad_usd["launches"]["cpu1"]["usd"] = 0.99
    assert any("budget line 1.00" in p for p in L.approvals_problems(bad_usd, "cpu1", False))
    bad_usd["launches"]["cpu1"]["usd"] = True
    assert L.approvals_problems(bad_usd, "cpu1", False)
    for words in ("", "go ahead", '2026-12-12 "yes"', '"Use the AWS instance, go ahead"',
                  '2026-12-12 "Use the AWS instance, go ahead" (not yet)',
                  "2026-12-12 Use the AWS instance, go ahead"):
        w = json.loads(json.dumps(g))
        w["launches"]["cpu1"]["words"] = words
        assert L.approvals_problems(w, "cpu1", False), words
    assert L.approvals_problems([], "cpu1", False)


def _copy(obj):
    return json.loads(json.dumps(obj))


def test_approvals_rules_row6():
    """Row (7): cpu4 and cpu5 read their own launches lines and the caller_root_1219 root line, which must hold the
    author's 2026-12-19 "Do everything in aws" and his yes (another dated, quoted line, 2026-12-19 or later); the
    12-12 lines keep serving cpu1 to cpu3 alone."""
    g = good_approvals()
    assert L.AWS_WORDS == '2026-12-19 "Do everything in aws"'
    for name in ("cpu4", "cpu5"):
        assert L.LAUNCH_WORDS[name] == L.AWS_WORDS and L.ROOT_KEY[name] == "caller_root_1219"
        assert L.YES_SINCE[name] == "2026-12-19"
        assert L.approvals_problems(g, name, True) == [] and L.approvals_problems(g, name, False) == []
    for name in ("cpu1", "cpu2", "cpu3"):
        assert L.LAUNCH_WORDS[name] == L.AUTHOR_WORDS and L.ROOT_KEY[name] == "caller_root"
        assert name not in L.YES_SINCE and L.approvals_problems(g, name, True) == []
    # the lookups: no line for the name, and the root line only with root
    for name in ("cpu4", "cpu5"):
        x = _copy(g)
        del x["launches"][name]
        assert any("no approval for launch %s" % name in p for p in L.approvals_problems(x, name, False))
        assert L.approvals_problems(x, "cpu5" if name == "cpu4" else "cpu4", False) == []
    no19 = _copy(g)
    del no19["caller_root_1219"]
    for name in ("cpu1", "cpu2", "cpu3"):
        assert L.approvals_problems(no19, name, True) == []
    for name in ("cpu4", "cpu5"):
        assert L.approvals_problems(no19, name, False) == []
        assert any("caller_root_1219 is missing" in p for p in L.approvals_problems(no19, name, True))
    no12 = _copy(g)
    del no12["caller_root"]
    assert L.approvals_problems(no12, "cpu4", True) == []
    assert any("caller_root is missing" in p for p in L.approvals_problems(no12, "cpu1", True))
    # the 12-12 words do not approve cpu4 or cpu5, nor the 12-19 words cpu1
    x = _copy(g)
    x["launches"]["cpu4"]["words"] = g["launches"]["cpu1"]["words"]
    x["caller_root_1219"] = g["caller_root"]
    assert any("launches.cpu4.words does not hold the author's words 2026-12-19" in p
               for p in L.approvals_problems(x, "cpu4", False))
    assert any("caller_root_1219 does not hold" in p for p in L.approvals_problems(x, "cpu5", True))
    x["launches"]["cpu1"]["words"] = g["launches"]["cpu4"]["words"]
    assert any("launches.cpu1.words does not hold" in p for p in L.approvals_problems(x, "cpu1", False))
    # usd must be the USD 0.60 line
    for usd in (0.70, 0.5, 1.00, True, "0.60"):
        x = _copy(g)
        x["launches"]["cpu5"]["usd"] = usd
        assert any("launches.cpu5.usd" in p for p in L.approvals_problems(x, "cpu5", False)), usd
    # the instruction alone is not his yes, nor is anything short of a dated, quoted yes from 2026-12-19 on
    for words in ('2026-12-19 "Do everything in aws"',
                  'the author: 2026-12-19 "Do everything in aws", again: 2026-12-19 "Do everything in aws"',
                  '2026-12-19 "Do everything in aws"; 2026-12-18 "synthetic yes"',
                  '2026-12-19 "Do everything in aws"; synthetic yes',
                  '2026-12-19 "Do everything in aws"; 2026-12-19 synthetic yes',
                  '2026-12-19 "Do everything in aws"; 2026-12-19 "synthetic yes" (pending)',
                  '2026-12-19 "Do everything in AWS"; 2026-12-19 "synthetic yes"',
                  '"Do everything in aws"; 2026-12-19 "synthetic yes"',
                  '2026-12-12 "Use the AWS instance, go ahead"; 2026-12-19 "synthetic yes"'):
        for name in ("cpu4", "cpu5"):
            x = _copy(g)
            x["launches"][name]["words"] = words
            assert any("launches.%s.words" % name in p for p in L.approvals_problems(x, name, False)), words
            x = _copy(g)
            x["caller_root_1219"]["words"] = words
            assert any("caller_root_1219" in p for p in L.approvals_problems(x, name, True)), words
    why = L.words_problem('2026-12-19 "Do everything in aws"', "cpu4")
    assert "not his yes to the launch" in why and "row (7)" in why
    for words in ('2026-12-19 "Do everything in aws"; 2026-12-20 "synthetic yes"',
                  'his yes 2026-12-19 "synthetic yes" to 2026-12-19 "Do everything in aws"'):
        x = _copy(g)
        x["launches"]["cpu4"]["words"] = words
        assert L.approvals_problems(x, "cpu4", False) == [], words
    assert L.dated_quotes('a 2026-12-19 "x y" b 2026-12-20 "z"') == [("2026-12-19", '2026-12-19 "x y"'),
                                                                     ("2026-12-20", '2026-12-20 "z"')]
    assert L.dated_quotes(None) == [] and L.words_problem(None, "cpu4") and L.words_problem(7, "cpu5")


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
    p3 = L.local_problems("cpu3", contract_tasks("cpu3"), True)               # 0.9 + cpu3 worst case <= 2.00, but
    assert len(p3) == 1 and "runs only after cpu2's task c12_fit" in p3[0]   # no cpu2 fit pass collected yet
    assert any("not the contract's order" in p for p in L.local_problems("cpu3", contract_tasks("cpu2"), True))
    assert any("not the contract's order" in p for p in L.local_problems("cpu2", contract_tasks("cpu3"), True))
    write(repo / "runs/cpu/cpu2_20261212T1600Z/launch.json", json.dumps({"worst_case_usd": 2.2}))
    assert not any("total" in p for p in L.local_problems("cpu2", contract_tasks("cpu2"), True))  # 3.41 <= 4.00
    write(repo / "runs/cpu/cpu2_20261212T1600Z/launch.json", json.dumps({"worst_case_usd": 2.8}))
    assert any("total" in p for p in L.local_problems("cpu2", contract_tasks("cpu2"), True))      # 4.01 > 4.00


PRICES = {"instance_h": 0.357, "gp3_gb_month": 0.08, "gp3_month_h": 720, "ipv4_h": 0.005, "volume_gb": 100}


def recorded_launch(repo, lid, ids, submitted, worst=0.79597, collect=None):
    d = repo / "runs/cpu" / lid
    write(d / "launch.json", json.dumps({"launch_id": lid, "task_ids": ids, "submitted_utc": submitted,
                                         "worst_case_usd": worst, "price_usd": PRICES}))
    if collect is not None:
        write(d / "collect.json", json.dumps(collect))
    return d


def setup_fail_collect(ids, when="2026-12-12T19:04:00Z", state="terminated"):
    return {"collected_utc": when, "instance_state": state,
            "tasks": {i: {"state": "failed", "rc": 90, "outputs": "no out/%s.tar.gz" % i, "log": "missing"}
                      for i in ids}}


def test_setup_only_failure_allows_relaunch_and_counts_its_bound(repo):
    ids = ["c7", "c8"]
    d = recorded_launch(repo, "cpu1_20261212T1850Z", ids, "2026-12-12T18:52:10Z", collect=setup_fail_collect(ids))
    rec = json.loads((d / "launch.json").read_text(encoding="utf-8"))
    assert L.setup_failed(d, rec) and L.live_launch_dirs("cpu1") == []
    bound = ((11 * 60 + 50) / 3600.0 + 5 / 60.0) * L.hourly()      # 18:52:10 to 19:04:00, plus the boot slack
    assert abs(L.counted_usd(d, rec) - bound) < 1e-9 and abs(L.recorded_usd() - bound) < 1e-9
    assert not any("launches once" in p for p in L.local_problems("cpu1", contract_tasks("cpu1"), True))
    # the bound never exceeds the worst case
    late = setup_fail_collect(ids, when="2026-12-13T19:04:00Z")
    write(d / "collect.json", json.dumps(late))
    assert L.counted_usd(d, rec) == 0.79597


@pytest.mark.parametrize("change", ["one_ran", "outputs_dict", "running", "no_collect", "task_missing", "bad_time",
                                    "rc_timeout", "stopped", "refused_outputs", "log_ok"])
def test_not_a_setup_only_failure_still_launches_once(repo, change):
    ids = ["c7", "c8"]
    col = setup_fail_collect(ids)
    if change == "one_ran":
        col["tasks"]["c8"] = {"state": "done", "rc": 0, "outputs": {"written": 3, "same": 0, "conflicts": 0}}
    elif change == "outputs_dict":
        col["tasks"]["c7"]["outputs"] = {"written": 1, "same": 0, "conflicts": 0}
    elif change == "running":
        col["instance_state"] = "running"
    elif change == "no_collect":
        col = None
    elif change == "task_missing":
        del col["tasks"]["c8"]
    elif change == "rc_timeout":
        col["tasks"]["c7"]["rc"] = 124
    elif change == "stopped":           # a stopped instance keeps its volume and bills on: no bound
        col["instance_state"] = "stopped"
    elif change == "refused_outputs":   # an output tarball existed
        col["tasks"]["c7"]["outputs"] = "REFUSED: x"
    elif change == "log_ok":            # a task log exists, so a task started
        col["tasks"]["c8"]["log"] = "ok"
    d = recorded_launch(repo, "cpu1_20261212T1850Z", ids,
                        "garbage" if change == "bad_time" else "2026-12-12T18:52:10Z",
                 collect=col)
    rec = json.loads((d / "launch.json").read_text(encoding="utf-8"))
    if change == "bad_time":           # still a setup-only failure, but with no usable start it counts its worst case
        assert L.setup_failed(d, rec) and L.counted_usd(d, rec) == 0.79597
        return
    assert not L.setup_failed(d, rec) and L.counted_usd(d, rec) == 0.79597
    assert any("launches once" in p for p in L.local_problems("cpu1", contract_tasks("cpu1"), True))


def test_bound_uses_the_first_ended_collect_and_missing_worst_case_counts_the_line(repo):
    ids = ["c7", "c8"]
    col = setup_fail_collect(ids, when="2026-12-13T09:00:00Z")
    col["first_ended_utc"] = "2026-12-12T19:04:00Z"          # a later collect keeps the first ended time
    d = recorded_launch(repo, "cpu1_20261212T1850Z", ids, "2026-12-12T18:52:10Z", collect=col)
    rec = json.loads((d / "launch.json").read_text(encoding="utf-8"))
    bound = ((11 * 60 + 50) / 3600.0 + 5 / 60.0) * L.hourly()
    assert abs(L.counted_usd(d, rec) - bound) < 1e-9
    d2 = repo / "runs/cpu/cpu2_20261212T2000Z"
    write(d2 / "launch.json", json.dumps({"launch_id": d2.name, "task_ids": ["c12_fit"]}))
    assert L.counted_usd(d2, json.loads((d2 / "launch.json").read_text(encoding="utf-8"))) == L.BUDGET_USD["cpu2"]
    write(d2 / "launch.json", '{"launch_id": "%s", "task_ids": ["c12_fit"], "worst_case_usd": NaN}' % d2.name)
    assert L.counted_usd(d2, json.loads((d2 / "launch.json").read_text(encoding="utf-8"))) == L.BUDGET_USD["cpu2"]


def test_cpu3_prerequisite_skips_a_setup_failed_cpu2(repo):
    recorded_launch(repo, "cpu2_20261212T1900Z", ["c12_fit"], "2026-12-12T19:00:10Z",
             collect=setup_fail_collect(["c12_fit"], when="2026-12-12T19:10:00Z"))
    p = L.prerequisite_problems("cpu3")
    assert len(p) == 1 and "0 cpu2 launch record(s)" in p[0] and "did not fail at setup" in p[0]
    assert not any("launches once" in x for x in L.local_problems("cpu2", contract_tasks("cpu2"), True))


def test_row6_local_refusals_and_total(repo):
    """cpu4 and cpu5 against synthetic copies of the four 12-12 launch records, counted as the launcher counts them
    (USD 1.7091): the contract's order, no prerequisite, one launch per name, and the USD 4.00 total."""
    ids1 = ["c7", "c8"]
    recorded_launch(repo, "cpu1_20261212T1850Z", ids1, "2026-12-12T18:52:10Z", collect=setup_fail_collect(ids1))
    recorded_launch(repo, "cpu1_20261212T2006Z", ids1, "2026-12-12T20:07:49Z")
    recorded_launch(repo, "cpu2_20261212T2029Z", ["c12_fit"], "2026-12-12T20:30:37Z", worst=0.404204)
    recorded_launch(repo, "cpu3_20261212T2052Z", ["c12"], "2026-12-12T20:53:18Z", worst=0.404204)
    assert abs(L.recorded_usd() - RECORDED_1212) < 1e-6
    t4, t5 = [task("j6reads", 30), task("j6reads_b", 30)], [task("kjudge", 54), task("kjudge_supp", 13)]
    assert L.prerequisite_problems("cpu4") == [] and L.prerequisite_problems("cpu5") == []
    assert L.local_problems("cpu4", t4, True) == [] and L.local_problems("cpu5", t5, True) == []
    for name, bad in (("cpu4", t4[::-1]), ("cpu4", t4[:1]), ("cpu4", t5), ("cpu5", t4), ("cpu5", t5[:1]),
                      ("cpu5", contract_tasks("cpu3")), ("cpu1", t4)):
        assert any("not the contract's order for %s" % name in p for p in L.local_problems(name, bad, True)), name
    # cpu4 launched: it launches once; cpu5 still fits (1.7091 + 0.5161 + 0.5597 = USD 2.7849)
    recorded_launch(repo, "cpu4_20261219T1200Z", ["j6reads", "j6reads_b"], "2026-12-19T12:01:00Z",
                    worst=round(L.worst_case(t4)["usd"], 6))
    assert any("cpu4 was launched before" in p and "launches once" in p for p in L.local_problems("cpu4", t4, True))
    assert L.local_problems("cpu5", t5, True) == []
    # one more recorded launch of USD 1.30 puts cpu5 over the total: 2.2252 + 1.30 + 0.5597 = USD 4.0849
    recorded_launch(repo, "cpu3_20261219T1300Z", ["c12"], "2026-12-19T13:01:00Z", worst=1.30)
    probs = L.local_problems("cpu5", t5, True)
    assert len(probs) == 1 and "above the USD 4.00 total" in probs[0]
    # a cpu5 whose setup failed may launch again, its bound counted (SETUP-ONLY RELAUNCH applies to every name)
    shutil.rmtree(str(repo / "runs/cpu/cpu3_20261219T1300Z"))
    ids5 = ["kjudge", "kjudge_supp"]
    d5 = recorded_launch(repo, "cpu5_20261219T1400Z", ids5, "2026-12-19T14:01:00Z",
                         worst=round(L.worst_case(t5)["usd"], 6),
                         collect=setup_fail_collect(ids5, when="2026-12-19T14:11:00Z"))
    assert L.setup_failed(d5, json.loads((d5 / "launch.json").read_text(encoding="utf-8")))
    assert L.live_launch_dirs("cpu5") == [] and L.local_problems("cpu5", t5, True) == []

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


def test_cpu5_refuses_when_one_of_its_head_checks_fails(repo, monkeypatch):
    """HEAD_CHECKS: cpu5's record of HEAD and the supplement's freeze are checked on this machine at --dry-run and
    --submit, because the instance has no git and one launch. A failing, unfinished or uncommitted check refuses cpu5,
    and only cpu5s and cpu5x, which run the supplement again and check it, have checks beside it."""
    checks, t5, seen = L.HEAD_CHECKS["cpu5"], contract_tasks("cpu5"), []
    assert checks == (("experiments/kjudge_e1b/kjudge_needs.py", "--check-head"),
                      ("experiments/kjudge_supp/kjudge_supp.py", "--check-freeze"))

    def answer(fails=None):
        def run(argv):
            seen.append(argv)
            return (1, "HEAD record: x: record a, HEAD now b") if argv[1] == fails else (0, "current")
        return run
    monkeypatch.setattr(L, "_head_check_run", answer())
    assert set(L.HEAD_CHECKS) == {"cpu5", "cpu5s", "cpu5x"} and L.local_problems("cpu5", t5, True) == []
    assert seen == [[str(L.ROOT / rel), flag] for rel, flag in checks]
    for rel, flag in checks:
        monkeypatch.setattr(L, "_head_check_run", answer(flag))
        probs = L.local_problems("cpu5", t5, True)
        assert probs == ["%s %s exited 1: HEAD record: x: record a, HEAD now b" % (rel, flag)]
    n = len(seen)
    assert L.head_check_problems("cpu4") == [] == L.head_check_problems("cpu1") and len(seen) == n

    def slow(argv):
        raise L.subprocess.TimeoutExpired("x", 600)
    monkeypatch.setattr(L, "_head_check_run", slow)
    assert ["did not finish" in p for p in L.local_problems("cpu5", t5, True)] == [True, True]
    monkeypatch.setattr(L, "_head_check_run", lambda argv: pytest.fail("an uncommitted check was run"))
    for rel in {c[0] for c in checks} | set(L.ALSO_AT_HEAD["cpu5"]):      # committed before it can run
        monkeypatch.setattr(L, "head_problem", lambda r, rel=rel: "is not committed" if r == rel else None)
        assert L.local_problems("cpu5", t5, True) == ["%s is not committed (cpu5 runs only the committed one)" % rel]


def test_cpu5_needs_the_committed_task_list(repo, monkeypatch):
    """TASKS_FILE: a list that differs from the one at HEAD in any field refuses, and so does a missing or broken
    one."""
    t5, path = contract_tasks("cpu5"), "experiments/cpu_runner/launch5_tasks.json"
    monkeypatch.setattr(L, "TASKS_FILE", {"cpu5": path})
    head = {path: json.dumps(t5).encode()}
    monkeypatch.setattr(L.F, "blob", lambda rev, p: head.get(p) if rev == "HEAD" else None)
    assert L.local_problems("cpu5", t5, True) == [] == L.task_list_problems("cpu4", t5)
    want = ["the task list is not %s as committed at HEAD" % path]
    for edit in ({"timeout_min": t5[1]["timeout_min"] + 1}, {"cmd": t5[1]["cmd"] + ["x"]},
                 {"needs": t5[1]["needs"][:-1]}):
        assert L.task_list_problems("cpu5", [t5[0], dict(t5[1], **edit)]) == want
    for raw in (None, b"{", b"\xff"):
        head[path] = raw
        assert L.local_problems("cpu5", t5, True) == want


def test_cpu5_refuses_when_a_pinned_added_file_changed(repo, monkeypatch):
    """PINS_ADDED: the launcher's own comparison, made before the check script runs, so a changed check script cannot
    pass itself. A CRLF copy of the same text still equals its row."""
    rel, t5 = L.HEAD_CHECKS["cpu5"][0][0], contract_tasks("cpu5")
    assert L.local_problems("cpu5", t5, True) == [] and L.pins_added_problems("cpu1") == []
    good = (repo / rel).read_bytes()
    (repo / rel).write_bytes(good.replace(b"\n", b"\r\n"))
    assert L.local_problems("cpu5", t5, True) == []
    monkeypatch.setattr(L, "_head_check_run", lambda argv: pytest.fail("a changed check script was run"))
    (repo / rel).write_bytes(good.replace(b"stand-in", b"stand-In"))                    # one byte
    assert L.local_problems("cpu5", t5, True) == [
        "%s is not the file its row in %s pins" % (rel, L.PINS_ADDED["cpu5"])]
    (repo / rel).write_bytes(good)
    (repo / L.PINS_ADDED["cpu5"]).write_text("no rows\n")
    assert any("has no ADD row for %s" % rel in p for p in L.local_problems("cpu5", t5, True))
    (repo / L.PINS_ADDED["cpu5"]).unlink()
    assert any("has no ADD row for %s" % rel in p for p in L.local_problems("cpu5", t5, True))


def test_cpu5s_real_pins_added_rows_hold():
    """The committed rows against the real files, with the launcher's own code."""
    assert L.pins_added_problems("cpu5") == []


def test_cpu5s_head_checks_are_real_scripts_and_every_added_file_is_checked():
    tasks = json.loads((L.HERE / "launch5_tasks.json").read_text(encoding="utf-8"))
    for (rel, flag), t in zip(L.HEAD_CHECKS["cpu5"], tasks):
        assert 'sys.argv[1:] == ["%s"]' % flag in (L.HERE.parents[1] / rel).read_text(encoding="ascii")
        assert rel in t["needs"]
    assert "experiments/kjudge_e1b/kjudge_linux_port.py" in tasks[0]["needs"]
    # whatever the second task adds to the first one's inputs must equal HEAD, so nothing uncommitted can run
    assert set(tasks[1]["needs"]) - set(tasks[0]["needs"]) == set(L.ALSO_AT_HEAD["cpu5"])
    assert L.TASKS_FILE == {"cpu5": "experiments/cpu_runner/launch5_tasks.json",
                            "cpu5t": "experiments/cpu_runner/launch5t_tasks.json",
                            "cpu5c": "experiments/cpu_runner/launch5c_tasks.json",
                            "cpu5s": "experiments/cpu_runner/launch5s_tasks.json",
                            "cpu5x": "experiments/cpu_runner/launch5x_tasks.json"}


def test_cpu5t_is_the_checks_alone_and_fits_its_line():
    """2026-12-21: cpu5t runs cpu5_checks.py and nothing else. Its task list is that script's own entry, holds no run
    data, can't write into an analysis output folder, and with every other launch stays inside the total."""
    tasks = json.loads((L.HERE / "launch5t_tasks.json").read_text(encoding="utf-8"))
    assert tasks == _needs_entries("cpu_runner", "cpu5_checks", ("task_entry",))
    assert RT.validate_tasks(tasks) == [] and tuple(t["id"] for t in tasks) == L.CONTRACT_ORDER["cpu5t"]
    assert not [n for n in tasks[0]["needs"] if n.split("/")[0] == "runs"]
    assert tasks[0]["outputs"] == ["runs/kjudge/checks"]
    wc = L.worst_case(tasks)
    assert wc["backstop_min"] == 35 and abs(wc["usd"] - 0.2487) < 5e-5
    assert L.max_timeout_sum("cpu5t", 1) == tasks[0]["timeout_min"] == 20
    assert any("budget line USD 0.25" in p for p in L.cost_problems("cpu5t", [task("cpu5checks", 21)], 0.0))
    cpu5 = L.worst_case(json.loads((L.HERE / "launch5_tasks.json").read_text(encoding="utf-8")))["usd"]
    before = RECORDED_1212 + 0.5161                                                             # and cpu4
    assert L.cost_problems("cpu5t", tasks, before) == [] and before + wc["usd"] + cpu5 < L.TOTAL_USD


def test_cpu5t_needs_its_own_yes():
    g = good_approvals()
    assert L.CHECK_WORDS == '2026-12-21 "Run on AWS"' == L.LAUNCH_WORDS["cpu5t"] and \
        L.ROOT_KEY["cpu5t"] == "caller_root_1221"
    assert L.approvals_problems(g, "cpu5t", True) == []
    x = _copy(g)                                                          # the 12-19 words don't approve it
    x["launches"]["cpu5t"]["words"] = g["launches"]["cpu5"]["words"]
    x["caller_root_1221"] = g["caller_root_1219"]
    got = L.approvals_problems(x, "cpu5t", True)
    assert any("launches.cpu5t.words" in p for p in got) and any("caller_root_1221" in p for p in got)
    del x["launches"]["cpu5t"], x["caller_root_1221"]
    got = L.approvals_problems(x, "cpu5t", True)
    assert any("no approval for launch cpu5t" in p for p in got)
    assert any("caller_root_1221 is missing" in p for p in got)
    assert L.approvals_problems(x, "cpu5", True) == []


def test_cpu5t_refuses_an_uncommitted_check_script(repo, monkeypatch):
    t = contract_tasks("cpu5t", 20)
    assert L.local_problems("cpu5t", t, True) == []
    rel = "experiments/cpu_runner/cpu5_checks.py"
    monkeypatch.setattr(L, "head_problem", lambda r: "%s is not committed" % r if r == rel else None)
    assert any(rel in p for p in L.local_problems("cpu5t", t, True))


def test_cpu5c_is_the_count_alone_and_fits_its_line():
    """2026-12-22: cpu5c runs the C1c count and nothing else, reads E1b's main run files, writes one file, and with
    every other launch stays inside USD 4.00."""
    tasks = json.loads((L.HERE / "launch5c_tasks.json").read_text(encoding="utf-8"))
    assert RT.validate_tasks(tasks) == [] and tuple(t["id"] for t in tasks) == L.CONTRACT_ORDER["cpu5c"]
    assert tasks[0]["needs"] == ["experiments/c1c_count/c1c_count_rev2c.py", "runs/e1b/main"]
    assert tasks[0]["outputs"] == ["experiments/c1c_count/out/c1c_count.json"] == [tasks[0]["cmd"][-1]]
    assert tasks[0]["cmd"][2:4] == tasks[0]["needs"]
    wc = L.worst_case(tasks)
    assert wc["backstop_min"] == 25 and abs(wc["usd"] - 0.1866) < 5e-5
    assert L.max_timeout_sum("cpu5c", 1) == 76
    assert any("budget line USD 0.60" in p for p in L.cost_problems("cpu5c", [task("c1c_count", 77)], 0.0))
    before = RECORDED_1212 + 0.5161 + 0.2487 + 0.5037                                           # cpu4, cpu5t, cpu5
    assert L.cost_problems("cpu5c", tasks, before) == [] and abs(before + wc["usd"] - 3.1642) < 1e-4


def test_cpu5c_needs_its_own_yes():
    g = good_approvals()
    assert L.C1C_WORDS == '2026-12-22 "yes, raise it to USD 4 and run the count"' == L.LAUNCH_WORDS["cpu5c"] and \
        L.ROOT_KEY["cpu5c"] == "caller_root_1222"
    assert L.approvals_problems(g, "cpu5c", True) == []
    x = _copy(g)                                                          # the older words don't approve it
    x["launches"]["cpu5c"]["words"] = g["launches"]["cpu5t"]["words"]
    x["caller_root_1222"] = g["caller_root_1221"]
    got = L.approvals_problems(x, "cpu5c", True)
    assert any("launches.cpu5c.words" in p for p in got) and any("caller_root_1222" in p for p in got)
    del x["launches"]["cpu5c"], x["caller_root_1222"]
    got = L.approvals_problems(x, "cpu5c", True)
    assert any("no approval for launch cpu5c" in p for p in got)
    assert any("caller_root_1222 is missing" in p for p in got)
    assert L.approvals_problems(x, "cpu5", True) == [] and L.approvals_problems(x, "cpu5t", True) == []
    real = json.loads((L.HERE / "approvals.json").read_text(encoding="utf-8"))
    assert all(L.approvals_problems(real, n, True) == [] for n in L.LAUNCH_NAMES)


@pytest.mark.parametrize("rel", ["experiments/c1c_count/c1c_count_rev2c.py", "experiments/c1c_count/CUTOFF_REV2.md",
                                 "experiments/c1c_count/CUTOFF_REV2.sha256"])
def test_cpu5c_refuses_an_uncommitted_script_or_limit(repo, monkeypatch, rel):
    t = contract_tasks("cpu5c", 10)
    assert L.local_problems("cpu5c", t, True) == []
    monkeypatch.setattr(L, "head_problem", lambda r: "%s is not committed" % r if r == rel else None)
    assert any(rel in p for p in L.local_problems("cpu5c", t, True))


def test_cpu5s_is_the_supplement_alone_and_fits_its_line():
    """2026-12-22: cpu5s runs C24's supplement through its starter and nothing else, carries C24's collected output,
    writes the supplement's folder only, and with every other launch stays inside USD 4.00."""
    tasks = json.loads((L.HERE / "launch5s_tasks.json").read_text(encoding="utf-8"))
    five = json.loads((L.HERE / "launch5_tasks.json").read_text(encoding="utf-8"))
    assert RT.validate_tasks(tasks) == [] and tuple(t["id"] for t in tasks) == L.CONTRACT_ORDER["cpu5s"]
    t = tasks[0]
    assert t["cmd"] == ["python", "-B", "experiments/kjudge_supp/kjudge_supp_task.py"]
    assert t["outputs"] == ["experiments/kjudge_supp/out"] and (t["python"], t["with"]) == (
        five[1]["python"], five[1]["with"])
    # whatever it adds to the inputs C24's own analysis had must equal HEAD, so nothing uncommitted can run
    assert set(t["needs"]) - set(five[0]["needs"]) == set(L.ALSO_AT_HEAD["cpu5s"])
    assert set(five[1]["needs"]) <= set(t["needs"])
    wc = L.worst_case(tasks)
    assert wc["backstop_min"] == 25 and abs(wc["usd"] - 0.1866) < 5e-5
    assert L.max_timeout_sum("cpu5s", 1) == t["timeout_min"] == 10
    assert any("budget line USD 0.19" in p for p in L.cost_problems("cpu5s", [task("kjudge_supp", 11)], 0.0))
    before = RECORDED_1212 + 0.5161 + 0.2487 + 0.5037 + 0.1866                          # cpu4, cpu5t, cpu5, cpu5c
    assert L.cost_problems("cpu5s", tasks, before) == [] and abs(before + wc["usd"] - 3.3508) < 1e-4


def test_cpu5s_needs_its_own_yes():
    g = good_approvals()
    assert L.SUPP_WORDS == '2026-12-22 "Yes, launch it"' == L.LAUNCH_WORDS["cpu5s"] and \
        L.ROOT_KEY["cpu5s"] == "caller_root_1222s"
    assert L.approvals_problems(g, "cpu5s", True) == []
    x = _copy(g)                                                          # the yes to cpu5c doesn't approve it
    x["launches"]["cpu5s"]["words"] = g["launches"]["cpu5c"]["words"]
    x["caller_root_1222s"] = g["caller_root_1222"]
    got = L.approvals_problems(x, "cpu5s", True)
    assert any("launches.cpu5s.words" in p for p in got) and any("caller_root_1222s" in p for p in got)
    del x["launches"]["cpu5s"], x["caller_root_1222s"]
    got = L.approvals_problems(x, "cpu5s", True)
    assert any("no approval for launch cpu5s" in p for p in got)
    assert any("caller_root_1222s is missing" in p for p in got)
    assert L.approvals_problems(x, "cpu5c", True) == [] and L.approvals_problems(x, "cpu5", True) == []


def test_cpu5s_refuses_on_a_failed_check_or_an_uncommitted_file(repo, monkeypatch):
    t, checks = contract_tasks("cpu5s", 10), L.HEAD_CHECKS["cpu5s"]
    assert checks == (("experiments/kjudge_e1b/kjudge_needs.py", "--check-head"),
                      ("experiments/kjudge_supp/kjudge_supp_task.py", "--check"))
    assert L.local_problems("cpu5s", t, True) == [] == L.pins_added_problems("cpu5s")
    for rel, flag in checks:
        monkeypatch.setattr(L, "_head_check_run", lambda argv, flag=flag: (int(argv[1] == flag), "a file differs"))
        assert L.local_problems("cpu5s", t, True) == ["%s %s exited 1: a file differs" % (rel, flag)]
    monkeypatch.setattr(L, "_head_check_run", lambda argv: pytest.fail("an uncommitted check was run"))
    for rel in L.ALSO_AT_HEAD["cpu5s"]:
        monkeypatch.setattr(L, "head_problem", lambda r, rel=rel: "is not committed" if r == rel else None)
        assert L.local_problems("cpu5s", t, True) == ["%s is not committed (cpu5s runs only the committed one)" % rel]


def test_cpu5x_is_the_check_alone_and_fits_its_line():
    """2026-12-22: cpu5x runs the check of C24's supplement and nothing else, carries the output it checks, writes its
    own folder only, and with every other launch stays inside USD 4.00."""
    tasks = json.loads((L.HERE / "launch5x_tasks.json").read_text(encoding="utf-8"))
    five = json.loads((L.HERE / "launch5_tasks.json").read_text(encoding="utf-8"))
    draft = L.HERE.parents[1] / "experiments/kjudge_crosscheck/launch_tasks_DRAFT.json"
    assert tasks == json.loads(draft.read_text(encoding="utf-8"))               # the list the check's own tests read
    assert RT.validate_tasks(tasks) == [] and tuple(t["id"] for t in tasks) == L.CONTRACT_ORDER["cpu5x"]
    t = tasks[0]
    assert t["cmd"] == ["python", "-B", "experiments/kjudge_crosscheck/crosscheck_task.py"]
    assert t["outputs"] == ["experiments/kjudge_crosscheck/out"]
    assert (t["python"], t["with"]) == (five[1]["python"], five[1]["with"])
    # whatever it adds to the inputs C24's own analysis had must equal HEAD, so nothing uncommitted can run. That list
    # names folders, and this one names the files in them.
    assert {n for n in t["needs"] if not any(RT.under(n, x) for x in five[0]["needs"])} == set(
        L.ALSO_AT_HEAD["cpu5x"])
    wc = L.worst_case(tasks)
    assert wc["backstop_min"] == 25 and abs(wc["usd"] - 0.1866) < 5e-5
    assert L.max_timeout_sum("cpu5x", 1) == t["timeout_min"] == 10
    assert any("budget line USD 0.19" in p for p in L.cost_problems("cpu5x", [task("kjudge_crosscheck", 11)], 0.0))
    before = RECORDED_1212 + 0.5161 + 0.2487 + 0.5037 + 2 * 0.1866               # cpu4, cpu5t, cpu5, cpu5c, cpu5s
    assert L.cost_problems("cpu5x", tasks, before) == [] and abs(before + wc["usd"] - 3.5373) < 1e-4


def test_cpu5x_needs_its_own_yes():
    g = good_approvals()
    assert L.CROSS_WORDS == '2026-12-22 "yes, run the judge check once on AWS"' == L.LAUNCH_WORDS["cpu5x"] and \
        L.ROOT_KEY["cpu5x"] == "caller_root_1222x"
    assert L.approvals_problems(g, "cpu5x", True) == []
    x = _copy(g)                                                          # the yes to cpu5s doesn't approve it
    x["launches"]["cpu5x"]["words"] = g["launches"]["cpu5s"]["words"]
    x["caller_root_1222x"] = g["caller_root_1222s"]
    got = L.approvals_problems(x, "cpu5x", True)
    assert any("launches.cpu5x.words" in p for p in got) and any("caller_root_1222x" in p for p in got)
    del x["launches"]["cpu5x"], x["caller_root_1222x"]
    got = L.approvals_problems(x, "cpu5x", True)
    assert any("no approval for launch cpu5x" in p for p in got)
    assert any("caller_root_1222x is missing" in p for p in got)
    assert L.approvals_problems(x, "cpu5s", True) == []


def test_cpu5x_refuses_on_a_failed_check_or_an_uncommitted_file(repo, monkeypatch):
    t, checks = contract_tasks("cpu5x", 10), L.HEAD_CHECKS["cpu5x"]
    assert checks == (("experiments/kjudge_e1b/kjudge_needs.py", "--check-head"),)
    assert L.local_problems("cpu5x", t, True) == [] == L.pins_added_problems("cpu5x")
    monkeypatch.setattr(L, "_head_check_run", lambda argv: (1, "a file differs"))
    assert L.local_problems("cpu5x", t, True) == ["%s %s exited 1: a file differs" % checks[0]]
    monkeypatch.setattr(L, "_head_check_run", lambda argv: pytest.fail("an uncommitted check was run"))
    for rel in L.ALSO_AT_HEAD["cpu5x"]:
        monkeypatch.setattr(L, "head_problem", lambda r, rel=rel: "is not committed" if r == rel else None)
        assert L.local_problems("cpu5x", t, True) == ["%s is not committed (cpu5x runs only the committed one)" % rel]


NO_ROOT_WORDS = {"launches": good_approvals()["launches"]}


@pytest.mark.parametrize("mode", ["--status", "--collect", "--submit"])
@pytest.mark.parametrize("appr", [(NO_ROOT_WORDS, None),
                                  (None, "experiments/cpu_runner/approvals.json not committed"),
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
    assert "root user" in str(e.value) and "--allow-root was given, but" in str(e.value)
    assert "caller_root" in str(e.value)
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


OLD_ROOT_ONLY = {"caller_root": good_approvals()["caller_root"], "launches": good_approvals()["launches"]}


@pytest.mark.parametrize("name", ["cpu4", "cpu5"])
@pytest.mark.parametrize("mode", ["--status", "--collect", "--submit"])
@pytest.mark.parametrize("appr", [(OLD_ROOT_ONLY, None),
                                  (dict(OLD_ROOT_ONLY, caller_root_1219={"words": L.AWS_WORDS}), None),
                                  (dict(OLD_ROOT_ONLY, caller_root_1219=OLD_ROOT_ONLY["caller_root"]), None)])
def test_row6_allow_root_needs_its_own_root_line(repo, tmp_path, monkeypatch, name, mode, appr):
    """Row (7): for cpu4 and cpu5, --allow-root counts only with caller_root_1219 at HEAD holding the 12-19 words and
    the author's yes; the 12-12 caller_root line does not do. Refused before any AWS call, no lock left."""
    monkeypatch.setattr(L, "approvals_at_head", lambda: appr)
    argv = [name, mode, "--allow-root"] + (["--tasks=" + tasks_file(tmp_path, contract_tasks(name))]
                                           if mode == "--submit" else [])
    with pytest.raises(SystemExit) as e:
        L.main(argv)
    assert str(e.value).startswith("REFUSE: --allow-root:") and "caller_root_1219" in str(e.value)
    assert not L.LOCK.exists()


def test_row6_root_lines_are_per_name(repo, monkeypatch):
    monkeypatch.setattr(L, "approvals_at_head", lambda: (OLD_ROOT_ONLY, None))
    assert L.root_consent_problem("cpu1") is None and L.root_consent_problem("cpu3") is None
    assert "caller_root_1219 is missing" in L.root_consent_problem("cpu4")
    monkeypatch.setattr(L, "approvals_at_head", lambda: (good_approvals(), None))
    assert all(L.root_consent_problem(n) is None for n in L.LAUNCH_NAMES)
    L._STATE.update(name="cpu5")
    assert '"caller_root_1219"' in L.caller_problem({"Account": ACCT, "Arn": "arn:aws:iam::" + ACCT + ":root"}, False)
    L._STATE.update(name="cpu2")
    assert '"caller_root" in' in L.caller_problem({"Account": ACCT, "Arn": "arn:aws:iam::" + ACCT + ":root"}, False)


def test_row6_allow_root_with_words_accepted_for_status(repo, tmp_path, monkeypatch, capsys):
    lid = "cpu4_20261219T1530Z"
    launched(repo, tmp_path, [task("j6reads"), task("j6reads_b")], launch_id=lid)
    objects = {"status.json": json.dumps([{"task": "j6reads", "state": "done", "rc": 0, "ts": "t"},
                                          {"task": "j6reads_b", "state": "done", "rc": 0, "ts": "t"}]).encode()}
    run, _ = collect_fake(objects, launch_id=lid)
    monkeypatch.setattr(L, "_run", run)
    assert L.main(["cpu4", "--status", "--allow-root"]) == 0
    assert "2 of 2 task(s) final" in capsys.readouterr().out


def test_row6_plan_names_the_words_and_root_line(repo, tmp_path, capsys):
    for name in ("cpu4", "cpu5"):
        out = tmp_path / ("planout_" + name)
        assert L.main([name, "--plan", "--allow-root", "--tasks=" + tasks_file(tmp_path, contract_tasks(name)),
                       "--out=" + str(out)]) == 0
        text = capsys.readouterr().out
        assert '{"launches": {"%s": {"usd": 0.60, "words": "... 2026-12-19 \\"Do everything in aws\\" ... ' \
               'YYYY-MM-DD \\"<his yes>\\" (2026-12-19 or later)"}}' % name in text
        assert '"caller_root_1219": {"words": "... 2026-12-19 \\"Do everything in aws\\"' in text
        assert "%s budget line USD 0.60; the timeouts may sum to at most 73 min" % name in text     # two tasks each
        assert "PLAN: no AWS call" in text and "would REFUSE" not in text


def test_parse_args():
    assert L.parse_args(["cpu1", "--plan", "--tasks=t.json"])[:2] == ("cpu1", "--plan")
    assert L.parse_args(["cpu3", "--plan", "--tasks=t.json"])[:2] == ("cpu3", "--plan")
    assert L.parse_args(["cpu4", "--plan", "--tasks=t.json"])[:2] == ("cpu4", "--plan")     # row (7)
    assert L.parse_args(["cpu5", "--status", "--allow-root"])[:2] == ("cpu5", "--status")
    with pytest.raises(SystemExit) as e:
        L.parse_args(["cpu6", "--plan"])
    assert "{cpu1|cpu2|cpu3|cpu4|cpu5|cpu5t|cpu5c|cpu5s|cpu5x}" in str(e.value)
    assert L.parse_args(["cpu5t", "--plan", "--tasks=t.json"])[:2] == ("cpu5t", "--plan")
    for bad in (["cpu1", "--tasks=t.json"], ["cpu1", "--plan", "--submit", "--tasks=t"], ["cpu6", "--plan"],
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
                "--uv-sha256 " + L.UV_SHA256, "--task-pad-s 180", "--kill-grace-s 60"):
        assert opt in ud
    assert L.UV_SHA256 == L.F.J.UV_WHEEL_SHA256 and len(L.UV_SHA256) == 64 and int(L.UV_SHA256, 16) >= 0


def test_run_spec():
    ami = {"id": "ami-0123", "name": "al2023-ami-2023.9.1.0-kernel-6.1-x86_64", "created": "x",
           "root_device": "/dev/xvda"}
    s = L.run_spec("cpu1_20261212T1530Z", ami, "subnet-1", "tok")
    assert s["InstanceType"] == "c7i.2xlarge" and s["InstanceInitiatedShutdownBehavior"] == "terminate"
    assert s["IamInstanceProfile"] == {"Name": "fr-e1-runner"} and s["MetadataOptions"]["HttpTokens"] == "required"
    ebs = s["BlockDeviceMappings"][0]
    assert ebs["DeviceName"] == "/dev/xvda" and ebs["Ebs"] == {"VolumeSize": 100, "VolumeType": "gp3",
                                                               "DeleteOnTermination": True}
    assert not {"KeyName", "SecurityGroupIds", "SecurityGroups", "InstanceMarketOptions"} & set(s)
    assert s["ClientToken"] == "tok" and s["SubnetId"] == "subnet-1"
    assert L.client_token("cpu1_x", "b", "s1") == L.client_token("cpu1_x", "b", "s1") != \
        L.client_token("cpu1_x", "b", "s2")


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
    assert L.classify(["s3", "cp", "a", "s3://b/k"]) == "upload"
    assert L.classify(["s3", "cp", "s3://b/k", "-"]) == "download"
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
                return FakeProc(254, "", "An error occurred (%s) when calling the RunInstances operation: x"
                                % dry_code)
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
def launched(repo, tmp_path, tasks, launch_id="cpu1_20261212T1530Z"):
    d = repo / "runs/cpu" / launch_id
    d.mkdir(parents=True)
    (d / "tasks.json").write_text(json.dumps(tasks, indent=1) + "\n", encoding="ascii")
    rec = {"launch_id": d.name, "instance_id": "i-0abc", "region": "us-east-1", "worst_case_usd": 0.9,
           "tasks_sha256": L.sha256_file(d / "tasks.json")}
    (d / "launch.json").write_text(json.dumps(rec), encoding="ascii")
    return d


def _ago(minutes):
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%S+00:00")


def collect_fake(objects, state="terminated", launch_time="2026-12-12T15:31:00+00:00",
                 launch_id="cpu1_20261212T1530Z"):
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
            key = args[2].split("/e1/cpu/%s/" % launch_id)[1]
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


def test_collect_keeps_the_first_ended_time_and_a_setup_failure_reads_as_one(repo, tmp_path, monkeypatch, capsys):
    tasks = [task("c7"), task("c8")]
    d = launched(repo, tmp_path, tasks)
    status = [{"task": "c7", "state": "failed", "rc": RT.RC_SETUP, "ts": "t"},
              {"task": "c8", "state": "failed", "rc": RT.RC_SETUP, "ts": "t"}]
    run, _ = collect_fake({"status.json": json.dumps(status).encode(), "logs/_runner.log": b"SETUP FAILED\n"})
    monkeypatch.setattr(L, "_run", run)
    L._STATE.update(mode="--collect", allow_root=True)
    L.cmd_collect("cpu1", {})
    first = json.loads((d / "collect.json").read_text())
    assert first["instance_state"] == "terminated" and first["first_ended_utc"] == first["collected_utc"]
    rec = json.loads((d / "launch.json").read_text())
    assert not L.setup_failed(d, rec)              # a record without task_ids never counts as a setup-only failure
    rec["task_ids"] = ["c7", "c8"]                 # every real record has them (launch_record)
    (d / "launch.json").write_text(json.dumps(rec))
    assert L.setup_failed(d, rec)
    older = {k: v for k, v in first.items() if k != "first_ended_utc"}
    older["collected_utc"] = "2026-12-12T15:40:00Z"                # an earlier collect (old format) saw it ended
    (d / "collect.json").write_text(json.dumps(older))
    L.cmd_collect("cpu1", {})
    again = json.loads((d / "collect.json").read_text())
    assert again["first_ended_utc"] == "2026-12-12T15:40:00Z" and again["collected_utc"] > "2026-12-12T15:40:00Z"
    L.cmd_collect("cpu1", {})                                      # and later collects never move it
    assert json.loads((d / "collect.json").read_text())["first_ended_utc"] == "2026-12-12T15:40:00Z"
    older["instance_state"] = "stopped"                            # a stopped instance's time is never taken
    (d / "collect.json").write_text(json.dumps(older))
    L.cmd_collect("cpu1", {})
    assert json.loads((d / "collect.json").read_text())["first_ended_utc"] != "2026-12-12T15:40:00Z"
    capsys.readouterr()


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


# ------------------------------------------------------------------------------------------
# contract section 7 row (4): cpu3 only after cpu2's fit pass is collected and installed
FIT_OUTS = ["experiments/demo/out/c12_fit.json", "experiments/demo/verify/c12_fit_gates.txt"]


def _cpu2_collected(repo, tmp_path, monkeypatch, status, members):
    """cpu2 launched (a record with c12_fit), then collected by the real cmd_collect against fakes."""
    lid = "cpu2_20261212T2000Z"
    launched(repo, tmp_path, [task("c12_fit", outputs=FIT_OUTS)], launch_id=lid)
    objects = {"status.json": json.dumps([status]).encode(), "logs/c12_fit.log": b"log\n"}
    if members is not None:
        objects["out/c12_fit.tar.gz"] = tar_bytes(members)
    run, _ = collect_fake(objects, launch_id=lid)
    monkeypatch.setattr(L, "_run", run)
    L._STATE.update(mode="--collect", allow_root=True, caller=None)
    rc = L.cmd_collect("cpu2", {})
    monkeypatch.setattr(L, "_run", lambda argv: pytest.fail("an AWS call was attempted: %r" % (argv[1:3],)))
    return repo / "runs/cpu" / lid, rc


def _pre(name="cpu3"):
    return [p for p in L.local_problems(name, contract_tasks(name), True) if "runs only after" in p]


def test_cpu3_refused_until_cpu2_fit_pass_is_collected(repo, tmp_path, monkeypatch):
    assert L.PREREQUISITE == {"cpu3": ("cpu2", "c12_fit")}
    assert _pre() and "0 cpu2 launch record(s)" in _pre()[0]                 # no cpu2 at all
    assert _pre("cpu1") == [] and _pre("cpu2") == []                          # only cpu3 waits for another launch
    ok = [("experiments/demo/out/c12_fit.json", b'{"fit": 1}'),
          ("experiments/demo/verify/c12_fit_gates.txt", b"ok\n")]
    d, rc = _cpu2_collected(repo, tmp_path, monkeypatch, {"task": "c12_fit", "state": "done", "rc": 0, "ts": "t"}, ok)
    assert rc == 0 and _pre() == []                                           # collected, installed: cpu3 may go
    assert L.local_problems("cpu3", contract_tasks("cpu3"), True) == []       # and nothing else refuses it here
    f = repo / "experiments/demo/out/c12_fit.json"
    f.write_bytes(b'{"fit": 2}')                                              # the collected bytes changed
    assert any("differs from the bytes collected" in p for p in _pre())
    f.unlink()
    assert any("c12_fit.json is not on disk" in p for p in _pre())
    f.write_bytes(b'{"fit": 1}')
    assert _pre() == []
    (d / "collect.json").unlink()
    assert any("no collect.json" in p for p in _pre())


@pytest.mark.parametrize("status, members, word", [
    ({"task": "c12_fit", "state": "failed", "rc": 2, "ts": "t"},              # a gate stopped the fit pass
     [("experiments/demo/verify/c12_fit_gates.txt", b"STOPPED\n")], "as failed, rc 2"),
    ({"task": "c12_fit", "state": "failed", "rc": 90, "ts": "t"}, None, "as failed, rc 90"),   # setup failed (cpu1)
    ({"task": "c12_fit", "state": "done", "rc": 0, "ts": "t"}, None, "not written with no conflict"),   # no tarball
    ({"task": "c12_fit", "state": "done", "rc": 0, "ts": "t"},                # one declared output never came back
     [("experiments/demo/out/c12_fit.json", b"{}")], "c12_fit_gates.txt is not in"),
])
def test_cpu3_refused_when_cpu2_fit_pass_failed(repo, tmp_path, monkeypatch, status, members, word):
    _cpu2_collected(repo, tmp_path, monkeypatch, status, members)
    probs = _pre()
    assert probs and any(word in p for p in probs), probs


def test_cpu3_refused_on_a_conflict_or_a_second_cpu2(repo, tmp_path, monkeypatch):
    write(repo / "experiments/demo/out/c12_fit.json", b"local bytes")       # a different file is already there
    ok = [("experiments/demo/out/c12_fit.json", b'{"fit": 1}'),
          ("experiments/demo/verify/c12_fit_gates.txt", b"ok\n")]
    _, rc = _cpu2_collected(repo, tmp_path, monkeypatch, {"task": "c12_fit", "state": "done", "rc": 0, "ts": "t"}, ok)
    assert rc == 1 and any("not written with no conflict" in p for p in _pre())
    write(repo / "runs/cpu/cpu2_20261213T0100Z/launch.json", json.dumps({"worst_case_usd": 0.5}))
    assert any("2 cpu2 launch record(s)" in p for p in _pre())


def test_cpu3_submit_and_plan_name_the_prerequisite(repo, tmp_path, monkeypatch, capsys):
    calls = []
    run, _ = aws_fake(calls)
    monkeypatch.setattr(L, "_run", run)
    with pytest.raises(SystemExit) as e:
        L.main(["cpu3", "--submit", "--allow-root", "--tasks=" + tasks_file(tmp_path, contract_tasks("cpu3"))])
    assert "runs only after cpu2's task c12_fit" in str(e.value) and calls == []
    monkeypatch.setattr(L, "_run", lambda argv: pytest.fail("an AWS call was attempted"))
    out = tmp_path / "plan3"
    tf = tasks_file(tmp_path, contract_tasks("cpu3"))
    assert L.main(["cpu3", "--plan", "--tasks=" + tf, "--out=" + str(out)]) == 0
    assert "--submit would REFUSE: cpu3 runs only after cpu2's task c12_fit" in capsys.readouterr().out

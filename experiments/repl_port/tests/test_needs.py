import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""repla_needs.py: the file list, the record and what's checked before a launch, in the made-up repository."""
import contextlib
import json
import subprocess

import pytest

import conftest as C
import repla_needs as N
from conftest import REPO, git, write


@contextlib.contextmanager
def changed(root, path, data):
    """path holds data (None: it's gone) inside the block, and what it held before after it."""
    p = root / path
    old = p.read_bytes() if p.is_file() else None
    if data is None:
        p.unlink()
    else:
        write(p, data)
    try:
        yield
    finally:
        p.unlink(missing_ok=True) if old is None else write(p, old)


def test_the_real_file_list():
    """Names only: the launch records are read, no result file is."""
    if not (REPO / N.LAUNCHES).is_file():
        pytest.skip("the launch records aren't in this checkout")
    need = N.needs()
    assert len(need) == len(set(need)) and len(N.main_runs(REPO)) == 294
    assert len([p for p in need if p.startswith(N.MAIN + "/e1brep_")]) == 294
    assert set(N.pinned(REPO, "pins-untracked")) == {p for p in need if p.startswith("paper/")}
    assert N.ANALYSIS in N.pinned(REPO, "pins") and not any("logs" in p or "riders/" in p for p in N.run_inputs())
    assert json.loads((REPO / N.TASK_LIST).read_text(encoding="ascii")) == [N.task_entry()]


def test_everything_holds_in_a_settled_repository(tree):
    assert N.launch_problems(tree) == []


@pytest.mark.parametrize("path, words", [
    (N.RECORD, "not committed as it is here"), (N.ANALYSIS, "not the file the record names"),
    (N.MAIN + "/e1brep_judge_is_prime_s1300.json", "not the file the record names"),
    (N.TASK_LIST, "not the output of --tasks")])
def test_a_changed_file_stops_the_launch(tree, path, words):
    with changed(tree, path, (tree / path).read_bytes().replace(b"1", b"2", 1)):
        assert words in " ".join(N.launch_problems(tree))


@pytest.mark.parametrize("path, words", [
    (N.OUT + "/repl_primary_k0.txt", "already run"), (N.TASK_OUT + "/record.json", "already run"),
    (N.RUNS + "/main_replace/x.json", "main_replace"),
    (N.MAIN + "/e1brep_judge_is_prime_s1348.json", "no such main run")])
def test_a_file_that_should_not_be_there_stops_the_launch(tree, path, words):
    try:
        with changed(tree, path, b"{}"):
            assert words in " ".join(N.launch_problems(tree))
    finally:
        for d in (N.OUT, N.TASK_OUT, N.RUNS + "/main_replace"):
            if (tree / d).is_dir():
                (tree / d).rmdir()


def test_a_run_the_manifest_does_not_match_stops_the_launch(tree):
    m = N.MAIN + "/MANIFEST.sha256"
    lines = (tree / m).read_bytes().splitlines(True)
    with changed(tree, m, b"".join(lines[1:])):
        rec = N.make_record(tree)
        assert "its line in the manifest" in " ".join(N.data_problems(rec, tree))


def test_the_programs_own_check_of_its_freeze_is_run(tree):
    p = "paper/analysis/_common.py"
    with changed(tree, p, (tree / p).read_bytes() + b"# changed\n"):
        assert "paper/analysis/_common.py differs from its pin" in " ".join(N.program_problems(tree))
    recs = json.loads((tree / N.LAUNCHES).read_text())
    recs[0]["git_commit"] = "1" * 40
    with changed(tree, N.LAUNCHES, json.dumps(recs)):
        assert "isn't a registered commit" in " ".join(N.program_problems(tree))


def test_git_must_give_the_files_that_are_here(tree):
    with changed(tree, N.LOCK, b"other\n"), pytest.raises(SystemExit, match="isn't what"):
        N.make_answers(tree)


def test_a_module_that_was_committed_after_all_stops_it(tmp_path):
    root = tmp_path / "r"
    for p, b in ((N.PRESPEC, "```pins\n```\n```pins-untracked\n%s  a.py\n```\n" % ("0" * 64)), ("a.py", "x\n"),
                 (N.DEVIATIONS, "d\n"), (N.E1B_RESULTS, "{}\n"), (N.JOB, "j\n"), (N.LOCK, "l\n")):
        write(root / p, b)
    git(root.parent, "init", "-q", str(root))
    git(root, "commit", "-q", "--allow-empty", "-m", "0")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "1")
    c = git(root, "rev-parse", "HEAD")
    write(root / N.REGISTERED, json.dumps({"commit": c}))
    write(root / N.LAUNCHES, json.dumps([{"stage": "main", "run_id": "r", "git_commit": c}]))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "2")
    with pytest.raises(SystemExit, match="should find nothing"):
        N.make_answers(root)


def test_the_port_must_equal_its_rows(tree):
    assert N.pin_problems(tree) == []
    with changed(tree, N.TASK, b"x\n"):
        assert "differs from its row" in " ".join(N.pin_problems(tree))
    with changed(tree, N.NOTES, b"none\n"):
        assert "doesn't pin exactly" in " ".join(N.pin_problems(tree))


def test_the_real_notes_and_the_draft_entry():
    assert N.pin_problems() == []
    draft = (REPO / N.FOLDER / "DEVIATIONS_ENTRY_DRAFT.md").read_text(encoding="ascii")
    assert "launch " + N.TASK_ID in draft and "```" not in draft
    # the analysis reads PIN and COMMIT rows out of DEVIATIONS.md, so prose may not start a line like one
    assert not [ln for ln in draft.splitlines() if ln.strip().startswith(("PIN ", "COMMIT "))]


def test_the_command_line():
    r = subprocess.run([sys.executable, "-B", str(REPO / N.NEEDS_PY)], capture_output=True, stdin=subprocess.DEVNULL)
    assert r.returncode == 2 and b"usage" in r.stderr and C.N is N

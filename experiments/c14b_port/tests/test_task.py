import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""c14b_task.py and standin_git.py: what the AWS machine does, on made-up runs."""
import json
import re
import subprocess

import pytest

import c14b_needs as N
import c14b_task as T
from conftest import REPO, git, record, write


def files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def run(root, make):
    return T.main(root=root, plat="linux", make=make)


def test_the_command_is_the_plans():
    plan = (REPO / N.PLAN / "PRESPEC.md").read_text(encoding="utf-8")
    assert "    python -B %s --run\n" % N.RUN_PY in plan and T.COMMAND == ["-X", "utf8", "-B", N.RUN_PY, "--run"]


def test_the_whole_task_gives_what_run_py_gives_with_real_git(tree, machine, make, capfd):
    was = files(machine)
    real = subprocess.Popen([sys.executable] + T.COMMAND, cwd=str(tree), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)     # the same, with real git
    rc = run(machine, make)
    said = "".join(capfd.readouterr())
    now, text = files(machine), real.communicate()[0].decode()
    assert rc == 0 and real.returncode == 0, record(machine)["why"] + [text[-2000:]]
    new = set(now) - set(was)
    assert {k: now[k] for k in was} == was
    assert set(T.FILES) <= new and all(p.startswith(N.TASK_OUT + "/") for p in new - set(T.FILES))
    # nothing of the result is printed: what comes back with the machine's own log must not show it
    assert not re.search(r"FIRES|SHOWN|Holm|\bp \d|\d+/\d+", said)
    r = record(machine)
    assert r["state"] == "done" and r["rc"] == 0 and set(r["outputs"]) == set(T.FILES)
    assert [a["asked"][0] for a in r["git_requests"]] == ["rev-parse", "ls-tree", "diff"]
    assert not any(a["refused"] or a["exit"] for a in r["git_requests"])
    for p in T.FILES[1:]:                                           # all but the start time
        assert (tree / p).read_bytes() == now[p], p


@pytest.mark.parametrize("path", [N.RUN_PY, N.PLAN + "/PRESPEC.md", N.CELLS, N.NOT_IN_GIT[0],
                                  "runs/e1b/main/e1b_judge_is_prime_s300.json"])
def test_a_changed_or_missing_input_is_refused(machine, make, path):
    write(machine / path, (machine / path).read_bytes() + b"\n")
    assert run(machine, make) == T.EXIT_REFUSED and record(machine)["state"] == "refused"
    (machine / N.TASK_OUT / "record.json").unlink()
    (machine / path).unlink()
    assert run(machine, make) == T.EXIT_REFUSED
    assert not (machine / N.OUT).exists()


def test_an_output_or_a_record_from_before_is_refused(machine, make):
    write(machine / N.OUT / "STARTED.json", "{}")
    assert run(machine, make) == T.EXIT_REFUSED
    write(machine / N.TASK_OUT / "record.json", "{}")
    assert run(machine, make) == T.EXIT_REFUSED and (machine / N.TASK_OUT / "record.json").read_text() == "{}"


def test_other_versions_systems_and_roots_are_refused(machine, make, monkeypatch):
    assert T.main(root=machine, plat="win32", make=make) == T.EXIT_REFUSED
    (machine / N.TASK_OUT / "record.json").unlink()
    monkeypatch.setenv("C14B_ROOT", "x")
    monkeypatch.setattr(T.metadata, "version", lambda name: "0.0")
    assert run(machine, make) == T.EXIT_REFUSED
    why = " ".join(record(machine)["why"])
    assert "numpy" in why and "scipy" in why and "C14B_ROOT" in why


GOOD = ("import sys, json, pathlib\nO = pathlib.Path('%s')\nO.mkdir()\n"
        "for n in ('STARTED.json', 'c14b_core.json', 'recheck.json', 'summary.txt'):\n    (O / n).write_text('x')\n"
        "(O / 'comparison.json').write_text(json.dumps({'agree': True}))\n" % N.OUT)


@pytest.mark.parametrize("body, rc, words", [
    ("raise SystemExit('STOP: x')", 1, "exited 1"),
    ("", T.EXIT_CHECK, "not written"),
    (GOOD.replace("True", "False"), T.EXIT_CHECK, "agree"),
    (GOOD.replace("'summary.txt'", "'summary.md'"), T.EXIT_CHECK, "summary.txt was not written"),
    (GOOD + "(O / 'extra').write_text('x')", T.EXIT_CHECK, "extra"),
    (GOOD + "pathlib.Path('runs/x').write_text('x')", T.EXIT_CHECK, "runs/x"),
    (GOOD + "import subprocess; subprocess.run(['git', '-C', '.', 'status'])", T.EXIT_CHECK, "git"),
    (GOOD, 0, "")])
def test_what_counts_as_done(machine, make, body, rc, words):
    """The checks after the command, on a stand-in for run.py (the record is told its hash)."""
    write(machine / N.RUN_PY, body)
    rec = N.load_record(machine)
    rec["committed"][N.RUN_PY] = N.sha256_lf(body.encode())
    write(machine / N.RECORD, json.dumps(rec))
    assert run(machine, make) == rc
    r = record(machine)
    assert r["state"] == ("done" if rc == 0 else "failed") and words in " ".join(r["why"])


def ask(root, tmp_path, *args):
    conf = write(tmp_path / "s.json", json.dumps({"record": str(root / N.RECORD), "root": str(root), "folder":
                                                  str(root / N.PLAN), "log": str(tmp_path / "log")}))
    r = subprocess.run([sys.executable, "-I", "-B", str(root / N.GIT_PY), str(conf)] + list(args),
                       capture_output=True, stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout.replace(b"\r\n", b"\n")


def test_the_stand_in_answers_as_git_does(tree, tmp_path):
    """The three requests as run.py makes them, put to real git and to the stand-in in one repository: as committed,
    with a file git doesn't hold, and with a frozen file changed."""
    top = git(tree / N.PLAN, "rev-parse", "--show-toplevel")
    assert ask(tree, tmp_path, "-C", str(tree / N.PLAN), "rev-parse", "--show-toplevel") == (0, top)
    here = top.decode().strip()
    for paths in (list(N.FROZEN), list(N.FROZEN) + [N.PLAN + "/nothing.py"]):
        a = ["ls-tree", "-r", "--name-only", "HEAD", "--"] + paths
        assert ask(tree, tmp_path, "-C", here, *a) == (0, git(tree, *a))
    d = ["diff", "--quiet", "HEAD", "--"] + list(N.FROZEN)
    real = lambda: subprocess.run(["git", "-C", here] + d, stdin=subprocess.DEVNULL).returncode  # noqa: E731
    assert ask(tree, tmp_path, "-C", here, *d) == (real(), b"") == (0, b"")
    write(tree / N.FROZEN[3], (tree / N.FROZEN[3]).read_bytes() + b"# x\n")
    assert ask(tree, tmp_path, "-C", here, *d) == (real(), b"") == (1, b"")


@pytest.mark.parametrize("args", [
    ["-C", "ROOT", "diff", "--quiet", "HEAD", "--", "nothing"], ["-C", "ROOT", "diff", "--quiet", "HEAD", "--"],
    ["-C", "ROOT", "diff", "HEAD", "--", N.RUN_PY], ["-C", "ROOT", "status"], ["-C", "ROOT", "ls-tree", "HEAD"],
    ["-C", "ELSEWHERE", "diff", "--quiet", "HEAD", "--", N.RUN_PY], ["-C", "ELSEWHERE", "rev-parse",
                                                                     "--show-toplevel"],
    ["rev-parse", "--show-toplevel"], []])
def test_the_stand_in_answers_nothing_else(machine, tmp_path, args):
    args = [{"ROOT": str(machine), "ELSEWHERE": str(tmp_path)}.get(a, a) for a in args]
    assert ask(machine, tmp_path, *args) == (128, b"")

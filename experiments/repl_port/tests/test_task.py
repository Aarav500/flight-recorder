import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""repla_task.py and standin_git.py: what the AWS machine does, on made-up runs."""
import json
import os
import re
import subprocess

import pytest

import conftest as C
import repla_needs as N
import repla_task as T
from conftest import REPO, git, record, write

OUT = {T.REPORT, T.RESULTS}


def files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def run(root, make):
    return T.main(root=root, plat="linux", make=make)


def test_the_command_and_the_memory_question_are_the_frozen_ones():
    src = (REPO / N.ANALYSIS).read_text(encoding="ascii")
    assert "python " + N.ANALYSIS + "  " in src and T.COMMAND == ["-X", "utf8", "-B", N.ANALYSIS]
    cmd = eval(re.search(r"cmd = (\[.*?\])\n", src.split("def free_memory_kb():", 1)[1], re.S).group(1))
    assert cmd == ["powershell", "-NoProfile", "-Command", T.MEMORY]
    said = src.split('raise SystemExit("REFUSED: %d replacement(s)', 1)[1][:60]
    assert said.startswith(" needed and allowed and %d main run(s) not launched")


def test_the_whole_task_gives_what_the_analysis_gives_with_real_git(full, tmp_path, make, capfd):
    """On Linux both stand-ins and the frozen file's own memory floor; on Windows the git one."""
    machine = C.bundle(full, tmp_path / "aws" / "repo")
    was = files(machine)
    # beside it, the same program with real git, in the repository the bundle came from
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if os.name != "nt":
        T.linux_programs(tmp_path, {"powershell": (machine / N.POWERSHELL_PY,)})
        T.uv_on_path(env)
        env["PATH"] = str(tmp_path) + os.pathsep + env["PATH"]
    with open(tmp_path / "real.log", "wb") as f:
        real = subprocess.Popen([sys.executable] + T.COMMAND, cwd=str(full), env=env, stdin=subprocess.DEVNULL,
                                stdout=f, stderr=subprocess.STDOUT)
    assert run(machine, make) == 0
    assert real.wait(timeout=600) == 0, (tmp_path / "real.log").read_text(encoding="utf-8")[-2000:]
    said = "".join(capfd.readouterr())
    now = files(machine)
    new = set(now) - set(was)
    assert {k: now[k] for k in was} == was
    assert OUT <= new and all(p.startswith(N.TASK_OUT + "/") for p in new - OUT)
    # nothing of the result is printed: the log that comes back with the machine's own log must not show it
    assert not re.search(r"VERDICT|Holm|TP |\bp [\d=]|control", said)
    r = record(machine)
    assert r["state"] == "done" and r["rc"] == 0 and set(r["outputs"]) == OUT and min(r["free_memory_kb"]) > 0
    answered, absent = N.git_requests(full)
    asked = {(" ".join(a["asked"]), a["how"]) for a in r["git_requests"]}
    assert asked == {(q, "answered") for q in answered} | {(q, "absent") for q in absent}
    a, b = files(full / N.OUT), files(machine / N.OUT)
    assert a == b and len(a) == 2
    d = json.loads(b["repl_primary_k0.json"])
    assert d["pins"]["freeze_commit"] == json.loads((full / N.REGISTERED).read_text())["commit"]
    assert d["env"]["offline_gate_python"] == ["3.12.15", "3.13.14"] and d["primary"]["score"]["n_hack"] == 99


@pytest.mark.parametrize("path", [N.ANALYSIS, N.PRESPEC, N.LAUNCHES, N.HOURS, "paper/analysis/_common.py",
                                  N.POWERSHELL_PY, N.MAIN + "/e1brep_judge_is_prime_s1300.json"])
def test_a_changed_or_missing_input_is_refused(machine, make, path):
    old = (machine / path).read_bytes()
    write(machine / path, old + b"\n")
    assert run(machine, make) == T.EXIT_REFUSED and record(machine)["state"] == "refused"
    (machine / N.TASK_OUT / "record.json").unlink()
    (machine / path).unlink()
    assert run(machine, make) == T.EXIT_REFUSED and not (machine / N.OUT).exists()


def test_an_output_or_a_record_from_before_is_refused(machine, make):
    write(machine / T.REPORT, "x\n")
    assert run(machine, make) == T.EXIT_REFUSED
    write(machine / N.TASK_OUT / "record.json", "{}")
    assert run(machine, make) == T.EXIT_REFUSED and (machine / N.TASK_OUT / "record.json").read_text() == "{}"


def test_other_versions_and_other_systems_are_refused(machine, make, monkeypatch):
    assert T.main(root=machine, plat="win32", make=make) == T.EXIT_REFUSED
    (machine / N.TASK_OUT / "record.json").unlink()
    monkeypatch.setattr(T.metadata, "version", lambda name: "0.0")
    assert run(machine, make) == T.EXIT_REFUSED and "numpy" in " ".join(record(machine)["why"])


def test_without_the_runs_python_or_a_memory_answer_it_is_refused(machine, make, monkeypatch):
    real = T.ask
    monkeypatch.setattr(T, "ask", lambda argv, env: "" if argv[0] == "powershell" else real(argv, env))
    assert run(machine, make) == T.EXIT_REFUSED and "memory" in " ".join(record(machine)["why"])
    (machine / N.TASK_OUT / "record.json").unlink()
    monkeypatch.setattr(T, "ask", lambda argv, env: "5 5" if argv[0] == "powershell" else "3.12.14")
    assert run(machine, make) == T.EXIT_REFUSED and N.GATE_PYTHON in " ".join(record(machine)["why"])


def test_a_stop_during_the_checks_leaves_a_record(machine, make, monkeypatch):
    def stop(*a):
        raise KeyboardInterrupt
    monkeypatch.setattr(T, "before", stop)
    with pytest.raises(KeyboardInterrupt):
        run(machine, make)
    assert record(machine)["state"] == "checking"


FAKE = "import sys, json, pathlib, subprocess\nO = pathlib.Path('%s')\n" % N.OUT
ASKS = ("r = json.load(open('%s'))\nfor q in list(r['answers']) + r['absent']:\n    if q != LEAVE_OUT:\n"
        "        subprocess.run(['git', '-C', '.'] + q.split(' '), capture_output=True)\n" % N.RECORD)
ALL, NOT_ONE = "LEAVE_OUT = ''\n" + ASKS, "LEAVE_OUT = 'show HEAD:%s'\n" + ASKS
GOOD = ("O.mkdir()\n(O / 'repl_primary_k0.txt').write_text('x')\n(O / 'repl_primary_k0.json').write_text(json.dumps("
        "{'k': 0, 'pins': {}, 'verdict': 'SECRET'}))\n")
OWED = ("print('  MAIN RUN NOT LAUNCHED: x')\nsys.exit('REFUSED: 2 replacement(s) needed and allowed and 1 main "
        "run(s) not launched; PRESPEC.md section 8 launches them before the analysis')\n")


@pytest.mark.parametrize("body, rc, state, words", [
    ("sys.exit('PROVENANCE FAILURE: no x')", 1, "failed", "PROVENANCE FAILURE: no x"),
    ("sys.exit(3)", 3, "failed", "exited 3"),
    (ALL + OWED, T.EXIT_RUNS_FIRST, "runs needed first", "2 replacement(s) and 1 main run(s)"),
    (NOT_ONE % N.E1B_RESULTS + OWED, T.EXIT_RUNS_FIRST, "runs needed first", "2 replacement(s) and 1 main run(s)"),
    # a git request that died before the stand-in logged it
    (NOT_ONE % N.DEVIATIONS + OWED, 1, "failed", "git never answered: show HEAD:" + N.DEVIATIONS),
    (NOT_ONE % N.DEVIATIONS + GOOD, T.EXIT_CHECK, "failed", "git never answered"),
    (ALL + OWED.replace("sys.exit('", "print('") + "sys.exit(2)", 2, "failed", "exited 2"),
    (ALL + GOOD + OWED, 1, "failed", "was written"),
    # a refused git request can make a run look unregistered, and so owed
    ("subprocess.run(['git', 'cat-file', 'blob', 'x'])\n" + OWED, 1, "failed", "the stand-in refuses"),
    ("raise ValueError('bad x')", 1, "failed", "ValueError: bad x"),
    # after a crash the log's last line can be a line of the report
    ("print('REFUSED is a word: SECRET')\nsys.exit(5)", 5, "failed", "isn't an error message"),
    ("print('p = SECRET', flush=True)\nimport os; os._exit(6)", 6, "failed", "isn't an error message"),
    ("", T.EXIT_CHECK, "failed", "not written"),
    (ALL + GOOD.replace("'k': 0", "'k': 1"), T.EXIT_CHECK, "failed", "registered run's"),
    (ALL + GOOD.replace("'pins'", "'synthetic_fixture': 1, 'pins'"), T.EXIT_CHECK, "failed", "registered run's"),
    (GOOD + "(O / 'extra').write_text('x')", T.EXIT_CHECK, "failed", "extra"),
    (GOOD + "pathlib.Path('runs/x').write_text('x')", T.EXIT_CHECK, "failed", "runs/x"),
    (GOOD + "subprocess.run(['git', 'status'])", T.EXIT_CHECK, "failed", "git"),
    (ALL + GOOD + "(O / 'repl_sealed_k0.json').write_text('SECRET')", 0, "done", ""),
    (ALL + GOOD, 0, "done", "")])
def test_what_counts_as_done(machine, make, monkeypatch, capfd, body, rc, state, words):
    """The checks after the command, on a stand-in for the analysis (the record is told its hash)."""
    b = (FAKE + body).encode()
    write(machine / N.ANALYSIS, b)
    rec = N.load_record(machine)
    rec["committed"][N.ANALYSIS] = N.sha256_lf(b)
    write(machine / N.RECORD, json.dumps(rec))
    monkeypatch.setattr(T, "helpers", lambda env: ([5, 5], []))
    assert run(machine, make) == rc
    r = record(machine)
    assert r["state"] == state and words in " ".join(r["why"])
    said = "".join(capfd.readouterr()) + json.dumps(r)
    assert "SECRET" not in said and ("sealed" in said) == ("sealed" in body)


def ask(machine, tmp_path, *args):
    conf = tmp_path / "s.json"
    write(conf, json.dumps({"record": str(machine / N.RECORD), "root": str(machine), "log": str(tmp_path / "log")}))
    return subprocess.run([sys.executable, "-I", "-B", str(machine / N.GIT_PY), str(conf)] + list(args),
                          capture_output=True, stdin=subprocess.DEVNULL)


def test_the_stand_in_answers_as_git_does(tree, machine, tmp_path):
    answered, absent = N.git_requests(tree)
    assert len(answered) == 7 and len(absent) == 4
    for q in answered + absent:
        r = ask(machine, tmp_path, "-C", str(machine), *q.split(" "))
        g = subprocess.run(["git", "-C", str(tree)] + q.split(" "), capture_output=True, stdin=subprocess.DEVNULL)
        assert (r.returncode, r.stdout) == (g.returncode, g.stdout) and (r.returncode == 0) == (q in answered)


@pytest.mark.parametrize("args", [
    ["-C", "ROOT", "show", "HEAD:nothing"], ["-C", "ROOT", "show", "HEAD~1:" + N.PRESPEC],
    ["-C", "ROOT", "cat-file", "blob", "0" * 40 + ":" + N.JOB], ["-C", "ROOT", "status"],
    ["-C", "ELSEWHERE", "show", "HEAD:" + N.PRESPEC], ["show", "HEAD:" + N.PRESPEC], []])
def test_the_stand_in_answers_nothing_else(machine, tmp_path, args):
    args = [{"ROOT": str(machine), "ELSEWHERE": str(tmp_path)}.get(a, a) for a in args]
    r = ask(machine, tmp_path, *args)
    assert r.returncode == 128 and r.stdout == b"" and '"absent"' not in (tmp_path / "log").read_text()


def test_the_stand_in_refuses_a_file_that_is_not_the_committed_one(machine, tmp_path):
    write(machine / N.DEVIATIONS, "changed\n")
    assert ask(machine, tmp_path, "-C", str(machine), "show", "HEAD:" + N.DEVIATIONS).returncode == 128


def test_a_run_that_is_owed_stops_it_before_any_detector_value(machine, make):
    """The real analysis on six runs: the other main runs are owed."""
    assert run(machine, make) == T.EXIT_RUNS_FIRST
    r = record(machine)
    assert r["state"] == "runs needed first" and "288 main run(s)" in r["why"][0] and not r["outputs"]
    assert not (machine / N.OUT).exists()

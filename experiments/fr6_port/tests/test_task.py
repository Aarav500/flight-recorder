import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""fr6a_task.py and standin_git.py: what the AWS machine does, on made-up runs."""
import json
import re
import subprocess

import pytest

import fr6a_needs as N
import fr6a_task as T
from conftest import REPO, git, record, write

OUT = {N.F6 + "/out/fr6_h6_k0.json", N.F6 + "/out/fr6_h6_k0.txt"}


def files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def run(root, make):
    return T.main(root=root, plat="linux", make=make)


def test_the_command_is_the_frozen_one():
    doc = (REPO / N.ANALYSIS).read_text(encoding="utf-8")
    assert "python -B " + N.ANALYSIS + "   " in doc and T.COMMAND == ["-X", "utf8", "-B", N.ANALYSIS]


def test_the_whole_task_gives_what_the_analysis_gives_with_real_git(tree, machine, make, capfd):
    before = files(machine)
    assert run(machine, make) == 0
    said = "".join(capfd.readouterr())
    after = files(machine)
    new = set(after) - set(before)
    assert {k: after[k] for k in before} == before
    assert OUT <= new and all(p.startswith(N.TASK_OUT + "/") for p in new - OUT)
    # nothing of the result is printed: the log that comes back with the machine's own log must not show it
    assert not re.search(r"REJECT|above|Holm|control gate|\bp \d", said)
    r = record(machine)
    assert r["state"] == "done" and r["rc"] == 0 and set(r["outputs"]) == OUT
    assert {a["asked"][-1] for a in r["git_requests"]} == {"HEAD:" + N.F6 + "/PRESPEC.md",
                                                           "HEAD:" + N.F6 + "/DEVIATIONS.md"}
    # the same program, with real git, in the repository the bundle came from
    subprocess.run([sys.executable] + T.COMMAND, cwd=str(tree), check=True, capture_output=True,
                   stdin=subprocess.DEVNULL)
    a, b = (json.loads((x / N.F6 / "out/fr6_h6_k0.json").read_text()) for x in (tree, machine))
    a["meta"].pop("utc"), b["meta"].pop("utc")
    assert a == b and a["meta"]["fixture"] is False
    assert a["h6"]["channels"]["disagreement"]["m"] == 10


@pytest.mark.parametrize("path", [N.ANALYSIS, N.F6 + "/PRESPEC.md", N.LAUNCHES,
                                  "runs/fr6/controls/fr6_controls_is_prime_s1200.json"])
def test_a_changed_or_missing_input_is_refused(machine, make, path, capfd):
    old = (machine / path).read_bytes()
    write(machine / path, old + b"\n")
    assert run(machine, make) == T.EXIT_REFUSED and record(machine)["state"] == "refused"
    (machine / N.TASK_OUT / "record.json").unlink()
    (machine / path).unlink()
    assert run(machine, make) == T.EXIT_REFUSED
    assert not (machine / N.F6 / "out").exists()


def test_an_output_or_a_record_from_before_is_refused(machine, make):
    write(machine / N.F6 / "out" / "fr6_h6_k0.txt", "x\n")
    assert run(machine, make) == T.EXIT_REFUSED
    write(machine / N.TASK_OUT / "record.json", "{}")
    assert run(machine, make) == T.EXIT_REFUSED and (machine / N.TASK_OUT / "record.json").read_text() == "{}"


def test_other_versions_and_other_systems_are_refused(machine, make, monkeypatch):
    assert T.main(root=machine, plat="win32", make=make) == T.EXIT_REFUSED
    (machine / N.TASK_OUT / "record.json").unlink()
    monkeypatch.setattr(T.metadata, "version", lambda name: "0.0")
    assert run(machine, make) == T.EXIT_REFUSED and "numpy" in " ".join(record(machine)["why"])


def fake(body):
    return ("import sys, json, pathlib\nO = pathlib.Path('%s/out')\n" % N.F6 + body).encode()


GOOD = ("O.mkdir()\n(O / 'fr6_h6_k0.txt').write_text('x')\n(O / 'fr6_h6_k0.json').write_text(json.dumps({'label': "
        "'PRE-SPECIFIED EXPLORATORY (C25)', 'meta': {'fixture': False, 'runs': {'controls': {'planned': 6}, 'stask': "
        "{'planned': 30}}}, 'h6': {}}))\n")


@pytest.mark.parametrize("body, rc, words", [
    ("sys.exit(1)", 1, "exited 1"),
    ("", T.EXIT_CHECK, "not written"),
    (GOOD.replace("(C25)", "(C99)"), T.EXIT_CHECK, "label"),
    (GOOD.replace("False", "True"), T.EXIT_CHECK, "fixture"),
    (GOOD.replace("'planned': 30", "'planned': 29"), T.EXIT_CHECK, "30"),
    (GOOD + "(O / 'extra').write_text('x')", T.EXIT_CHECK, "extra"),
    (GOOD + "pathlib.Path('runs/x').write_text('x')", T.EXIT_CHECK, "runs/x"),
    (GOOD + "import subprocess; subprocess.run(['git', 'status'])", T.EXIT_CHECK, "git"),
    (GOOD, 0, "")])
def test_what_counts_as_done(machine, make, monkeypatch, body, rc, words):
    """The checks after the command, on a stand-in for the analysis (the record is told its hash)."""
    write(machine / N.ANALYSIS, fake(body))
    rec = N.load_record(machine)
    rec["committed"][N.ANALYSIS] = N.sha256_lf(fake(body))
    write(machine / N.RECORD, json.dumps(rec))
    monkeypatch.setattr(N, "pin_problems", lambda root=None: [])
    assert run(machine, make) == rc
    r = record(machine)
    assert r["state"] == ("done" if rc == 0 else "failed") and words in " ".join(r["why"])


def ask(machine, tmp_path, *args):
    conf = write(tmp_path / "s.json", json.dumps({"record": str(machine / N.RECORD), "root": str(machine),
                                                  "log": str(tmp_path / "log")}))
    return subprocess.run([sys.executable, "-I", "-B", str(machine / N.GIT_PY), str(conf)] + list(args),
                          capture_output=True, stdin=subprocess.DEVNULL)


def test_the_stand_in_answers_as_git_does(tree, machine, tmp_path):
    for n in ("PRESPEC.md", "DEVIATIONS.md"):
        name = "HEAD:%s/%s" % (N.F6, n)
        r = ask(machine, tmp_path, "-C", str(machine), "cat-file", "blob", name)
        assert r.returncode == 0 and r.stdout == git(tree, "cat-file", "blob", name)


@pytest.mark.parametrize("args", [
    ["-C", "ROOT", "cat-file", "blob", "HEAD:nothing"], ["-C", "ROOT", "cat-file", "blob", "HEAD~1:" + N.ANALYSIS],
    ["-C", "ROOT", "status"], ["-C", "ELSEWHERE", "cat-file", "blob", "HEAD:" + N.ANALYSIS],
    ["cat-file", "blob", "HEAD:" + N.ANALYSIS], []])
def test_the_stand_in_answers_nothing_else(machine, tmp_path, args):
    args = [{"ROOT": str(machine), "ELSEWHERE": str(tmp_path)}.get(a, a) for a in args]
    r = ask(machine, tmp_path, *args)
    assert r.returncode == 128 and r.stdout == b""


def test_the_stand_in_refuses_a_file_that_is_not_the_committed_one(machine, tmp_path):
    p = N.F6 + "/DEVIATIONS.md"
    write(machine / p, "changed\n")
    assert ask(machine, tmp_path, "-C", str(machine), "cat-file", "blob", "HEAD:" + p).returncode == 128

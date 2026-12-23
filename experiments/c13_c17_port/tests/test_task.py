import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""phaseb_task.py and phaseb_start.py: what the wrapper refuses, when it stops, and what it records. The commands here
are small made-up scripts; each is a real process, and so are the starter, the wrapper and the stand-ins."""
import json
import os
import re
import signal
import subprocess
import time

import pytest

import phaseb_needs as N
import phaseb_start as S
import phaseb_task as T
from conftest import COMMIT, REPO, record, rerecord, run_task, write

SECRET = "TPR 0.1234567"                            # stands for a result a frozen script prints
OUT = N.LANE_OUT["cache"][0]
ONE = OUT + "/index.json"
GATES = OUT + "/gates.txt"
GOOD_GATES = "Gate X: PASS\n%s\nALL PASS\n" % T.BLIND_PASS


def script(root, name, body):
    rel = "experiments/fake/%s.py" % name
    write(root / rel, "import os, pathlib, subprocess, sys\nprint(%r)\n%s\n" % (SECRET, body))
    return rel


def put(rel, text):
    return "p = pathlib.Path(%r); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(%r)" % (rel, text)


def fake_cache(root, first=None, second=None, gates=GOOD_GATES):
    """The cache task with two made-up commands in place of extract.py and gates.py."""
    a = script(root, "extract", put(ONE, "{}") if first is None else first)
    b = script(root, "gates", put(GATES, gates) if second is None else second)
    return {"cache": [T.step("extract", a, ["--x", "1"], [ONE]), T.step("gates", b, [], [GATES], T.gates_pass)]}


def fake_lane(root, task, body=None, check=None):
    rel = N.LANE_OUT[task][0] + "/%s.json" % task
    return {task: [T.step(task, script(root, task, body or put(rel, "{}")), [], [rel], check)]}


def names(rec):
    return [s["name"] for s in rec["steps"]]


# ------------------------------------------------------------------------------------------ a run that works
def test_a_good_run_records_everything_and_logs_no_result(tree, capfd):
    ask = ("subprocess.run(['git', 'show', %r], check=True, stdout=subprocess.DEVNULL)\n" % ("%s:%s" % (
        N.TRACE_BLOBS[0][0][:7], N.JOB))) * 2
    assert run_task(tree, "cache", fake_cache(tree, first=ask + put(ONE, "{}"))) == 0
    said = capfd.readouterr()
    assert SECRET not in said.out + said.err and "0.1234" not in said.out + said.err
    r = record(tree, "cache")
    assert (r["state"], r["rc"], r["commit"], r["why"]) == ("done", 0, COMMIT, [])
    assert names(r) == ["extract", "gates"]
    assert set(r["outputs"]) == {ONE, GATES} and re.fullmatch("[0-9a-f]{64}", r["outputs"][ONE]["sha256"])
    assert r["port_sha256_lf"][N.TASK] == N.sha256_lf((tree / N.TASK).read_bytes())
    assert set(r["prespec"]) == set(N.LANES) and r["versions"]["numpy"] == "2.4.3" and "No git ran" in r["guard_note"]
    e = r["steps"][0]
    assert e["cmd"] == ["python", "-X", "utf8", "-B", "experiments/fake/extract.py", "--x", "1"] and e["rc"] == 0
    assert e["stand_in_requests"][0]["times"] == 2 and e["stand_in_requests"][0]["refused"] is None
    assert (e["cpu_s"] is None) == (e["peak_rss_mb"] is None) == (not hasattr(os, "wait4")) and e["wall_s"] >= 0
    assert SECRET in (tree / e["log"]).read_text() and e["log"].endswith("out/cache/extract.log")
    text = json.dumps(r)
    assert SECRET not in text and tree.name + os.sep not in text and str(tree.parent) not in text
    assert not list(tree.parent.glob("phaseb_bin_*")) and not list(tree.rglob("__pycache__"))
    assert sorted(p.name for p in (tree / N.TASK_OUT / "cache").iterdir()) == ["extract.log", "gates.log",
                                                                               "record.json"]


def test_the_commands_are_the_frozen_texts_own():
    """Each command, with the frozen text's environment and flags, is a line of its lane's PRESPEC.md."""
    for task, steps in T.STEPS.items():
        for s in steps:
            lane = s["script"].rsplit("/", 1)[0]
            want = " ".join(["PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B", s["script"]]
                            + s["args"])
            lines = [ln.strip().strip("`") for ln in (REPO / lane / "PRESPEC.md").read_text(encoding="utf-8")
                     .splitlines()]
            assert want in lines, (task, want)
    assert [s["name"] for t in N.TASK_IDS for s in T.STEPS[t]] == [
        "extract", "gates", "run_c13rd", "d3_trace", "c14_run", "c14_recheck", "c15_run", "c16_run", "c17_run"]
    for task, steps in T.STEPS.items():
        files = [f for s in steps for f in s["files"]]
        assert len(files) == len(set(files)) and all(
            any(f.startswith(d + "/") for d in N.LANE_OUT[task]) for f in files)


# ------------------------------------------------------------------------------------------ when it stops
def stops(tree, capfd, steps, rc, said, ran, task="cache"):
    assert run_task(tree, task, steps) == rc
    r = record(tree, task)
    assert r["state"] == "failed" and r["rc"] == rc and names(r) == ran, r["why"]
    assert any(said in w for w in r["why"]), r["why"]
    out = capfd.readouterr()
    assert SECRET not in out.out + out.err
    return r


def test_it_stops_at_the_first_command_that_fails(tree, capfd):
    r = stops(tree, capfd, fake_cache(tree, first="sys.exit(2)"), 2, "extract exited 2", ["extract"])
    assert r["outputs"] == {} and not (tree / GATES).exists()


@pytest.mark.parametrize("text, said", [
    ("Gate X: FAIL\nFAIL\n", "does not end with ALL PASS"), ("ALL PASS\nlater\n", "does not end with ALL PASS"),
    ("Gate X: PASS\nALL PASS\n", "has no line 'Check blind (metadata): PASS'"), ("", "does not end with ALL PASS")])
def test_a_gate_file_that_is_not_a_pass_fails_the_task_even_at_exit_0(tree, capfd, text, said):
    stops(tree, capfd, fake_cache(tree, gates=text), T.EXIT_CHECK, said, ["extract", "gates"])


@pytest.mark.parametrize("body, said", [
    (put(ONE, "{}") + "\n" + put(OUT + "/notes.txt", "x"), "out/notes.txt is not a declared output"),
    (put(ONE, "{}") + "\n" + put(N.C15 + "/out/c15.json", "x"), "outside the declared outputs"),
    (put(ONE, "{}") + "\n" + put(N.STORED[4], "other text"), "outside the declared outputs"),
    (put(ONE, "{}") + "\n" + "os.remove(%r)" % N.STORED[4], "outside the declared outputs"),
    (put(ONE, "{}") + "\n" + put("experiments/__pycache__/x.pyc", "x"), "outside the declared outputs"),
    ("pass", "out/index.json was not written")])
def test_an_extra_changed_or_missing_file_fails_the_task(tree, capfd, body, said):
    stops(tree, capfd, fake_cache(tree, first=body), T.EXIT_CHECK, said, ["extract"])


def test_a_request_the_stand_in_refuses_fails_the_task(tree, capfd):
    body = put(ONE, "{}") + "\nsubprocess.run(['git', 'status'], stderr=subprocess.DEVNULL)"
    r = stops(tree, capfd, fake_cache(tree, first=body), T.EXIT_CHECK, "asked the git stand-in", ["extract"])
    assert r["steps"][0]["stand_in_requests"][0]["asked"] == ["status"]


def test_c16_must_have_read_c15(tree):
    for status, bad in (("read", 0), ("absent", 1), (None, 1)):
        write(tree / N.C16 / "out/c16.json", json.dumps({"header": {"c15": {"status": status}}}))
        assert len(T.c15_was_read(tree)) == bad
    write(tree / N.C16 / "out/c16.json", "{}")
    assert T.c15_was_read(tree)


@pytest.mark.parametrize("started", [["extract"], []], ids=["in a command", "in the check before it"])
def test_a_stopped_task_leaves_its_record(tree, monkeypatch, capfd, started):
    real = T.run_step

    def stop(cmd, *a):
        if started and "-c" in cmd:                                         # check()'s own try of run_step
            return real(cmd, *a)
        raise T.Stopped
    monkeypatch.setattr(T, "run_step", stop)
    assert run_task(tree, "cache", fake_cache(tree)) == T.EXIT_STOPPED
    r = record(tree, "cache")
    assert r["state"] == "stopped" and names(r) == started and [s["rc"] for s in r["steps"]] == [None] * len(started)
    assert run_task(tree, "cache", fake_cache(tree)) == T.EXIT_REFUSED      # a second try leaves it as it is
    assert record(tree, "cache") == r and "earlier try" in capfd.readouterr().out


@pytest.mark.skipif(os.name == "nt", reason="Windows has no SIGTERM to catch")
def test_sigterm_as_the_runner_sends_it(tree):
    steps = fake_cache(tree, first="import time; time.sleep(60)")
    write(tree.parent / "drive.py", "import sys; sys.path[:0] = [%r, %r]\nimport conftest, phaseb_task as T\n"
          "from pathlib import Path\nr = Path(%r)\nsteps = {'cache': [T.step('extract', %r, [], [])]}\n"
          "sys.exit(conftest.run_task(r, 'cache', steps))\n" % (str(tree / N.FOLDER), str(REPO / N.FOLDER / "tests"),
                                                               str(tree), steps["cache"][0]["script"]))
    p = subprocess.Popen([sys.executable, "-B", str(tree.parent / "drive.py")], start_new_session=True)
    log = tree / N.TASK_OUT / "cache/extract.log"
    for _ in range(300):
        if log.exists() and SECRET in log.read_text():
            break
        time.sleep(0.2)
    os.killpg(p.pid, signal.SIGTERM)
    assert p.wait(timeout=60) == T.EXIT_STOPPED and record(tree, "cache")["state"] == "stopped"


# ------------------------------------------------------------------------------------------ what it refuses
def refuses(tree, said, task="cache", steps=None, **kw):
    assert run_task(tree, task, steps or fake_cache(tree), **kw) == T.EXIT_REFUSED
    r = record(tree, task)
    assert r["state"] == "refused" and r["steps"] == [] and any(said in w for w in r["why"]), r["why"]


def test_a_missing_input_is_refused(tree):
    (tree / N.C17 / "c17_common.py").unlink()
    refuses(tree, "input missing or in another case: %s/c17_common.py" % N.C17)


@pytest.mark.parametrize("rel, said", [
    (N.CACHE + "/extract.py", "differs from the record"), (N.C16 + "/PRESPEC.md", "differs from the record"),
    (N.STORED[4], "differs from the record"), (N.UNTRACKED[0], "differs from the record"),
    (N.C15 + "/DEVIATIONS.md", "differs from the record"), (N.TASK, "differs from the record"),
    (N.RECORD, "is unreadable")])
def test_one_changed_file_is_refused(tree, rel, said):
    b = (tree / rel).read_bytes()
    write(tree / rel, (b"{" if rel == N.RECORD else b"") + b)
    if rel != N.RECORD:
        write(tree / rel, b + b" ")
    refuses(tree, said)


def test_a_port_file_that_is_not_its_pin_is_refused_even_when_the_record_agrees(tree):
    write(tree / N.GIT_PY, (tree / N.GIT_PY).read_bytes() + b"# x\n")
    rerecord(tree)
    refuses(tree, "standin_git.py differs from its row")


def test_outputs_there_before_the_start_are_refused(tree):
    write(tree / OUT / "e1.npz", "x")
    refuses(tree, "out/e1.npz exists before the first command")


def test_other_versions_and_platforms_are_refused(tree, monkeypatch):
    refuses(tree, "this wrapper is for the Linux runner; on win32", plat="win32")
    real = T.metadata.version
    monkeypatch.setattr(T.metadata, "version", lambda p: "9.9" if p == "scipy" else real(p))
    assert any("scipy is 9.9" in b for b in T.env_problems(tree, "c14", dict(os.environ)))
    monkeypatch.setattr(T.platform, "python_version", lambda: "3.12.15")
    assert any("Python is 3.12.15, not 3.13.14" in b for b in T.env_problems(tree, "c14", dict(os.environ)))


def test_the_cache_needs_uv_and_its_other_python(tree, tmp_path):
    env = dict(os.environ, PATH=str(tmp_path))
    env.pop("UV", None)
    assert any("uv is not on PATH" in b for b in T.env_problems(tree, "cache", env))
    no = lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "no download")  # noqa: E731
    assert any("uv cannot run the managed CPython 3.12.15" in b
               for b in T.env_problems(tree, "cache", dict(os.environ), run=no))
    uv = write(tmp_path / "bin" / ("uv.exe" if os.name == "nt" else "uv"), "x")
    uv.chmod(0o755)
    env["UV"] = str(uv)
    T.uv_on_path(env)
    assert env["PATH"].split(os.pathsep)[0] == str(uv.parent)
    T.uv_on_path(env)
    assert env["PATH"].count(str(uv.parent)) == 1


def test_stand_ins_that_do_not_answer_are_refused(tree):
    write(tree.parent / "meminfo", "nothing\n")
    refuses(tree, "the powershell stand-in does not answer")


@pytest.mark.parametrize("got", [(0, 0.1, 0.0, 9.0), (3, 0.1, 0.0, 0.0), (3, 0.1, None, 9.0),
                                 AttributeError("wait4")])
def test_a_step_runner_that_does_not_work_is_refused_before_any_command(tree, monkeypatch, got):
    """run_step's Linux half first runs on the instance, so check() tries it on a command that exits 3."""
    calls = []

    def fake(cmd, cwd, env, logf):
        calls.append(cmd)
        if isinstance(got, Exception):
            raise got
        return got
    monkeypatch.setattr(T, "run_step", fake)
    monkeypatch.setattr(T, "HAS_WAIT4", True)
    assert run_task(tree, "cache") == T.EXIT_REFUSED
    r = record(tree, "cache")
    assert r["state"] == "refused" and "cannot run and measure a command" in r["why"][0] and r["steps"] == []
    assert len(calls) == 1


def test_a_lane_needs_the_cache_task(tree):
    refuses(tree, "task cache did not finish in this launch", "c13", fake_lane(tree, "c13"))
    assert run_task(tree, "cache", fake_cache(tree, gates="FAIL\n")) == T.EXIT_CHECK
    refuses(tree, "task cache did not finish in this launch", "c17", fake_lane(tree, "c17"))


def test_the_order_of_the_launch(tree):
    """A lane's failure stops nothing but itself, except that C16 needs C15; a changed cache file stops every lane."""
    assert run_task(tree, "cache", fake_cache(tree)) == 0
    assert run_task(tree, "c13", fake_lane(tree, "c13", "sys.exit(1)")) == 1
    assert run_task(tree, "c14", fake_lane(tree, "c14")) == 0
    refuses(tree, "task c15 did not finish in this launch", "c16", fake_lane(tree, "c16"))
    (tree / N.TASK_OUT / "c16/record.json").unlink()
    assert run_task(tree, "c15", fake_lane(tree, "c15")) == 0
    assert run_task(tree, "c16", fake_lane(tree, "c16")) == 0
    write(tree / ONE, "{ }")
    refuses(tree, "index.json changed after task cache wrote it", "c17", fake_lane(tree, "c17"))


def test_one_argument(tree, capsys):
    for argv in ([], ["cache", "x"], ["c18"], ["--help"]):
        assert T.main(argv, root=tree) == T.EXIT_REFUSED
    assert not (tree / N.TASK_OUT).exists() and "one argument" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------ the starter, for real
def start(tree, *args):
    """The runner's own command for one task, as a real process in the tree."""
    entry = N.task_entry("cache")["cmd"]
    r = subprocess.run([sys.executable] + entry[1:3] + list(args or entry[3:]), cwd=str(tree), capture_output=True,
                       text=True, stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout + r.stderr


@pytest.mark.skipif(os.name != "nt", reason="on Linux the unchanged tree would start the frozen commands")
def test_unchanged_the_real_command_reaches_the_platform_check(tree):
    """The control for the test below: nothing else is wrong with this tree, the versions or uv."""
    rc, said = start(tree)
    assert rc == T.EXIT_REFUSED and "equal their pins; starting phaseb_task.py" in said, said
    assert record(tree, "cache")["why"] == [
        "this wrapper is for the Linux runner; on win32 run the frozen commands as their texts have them"]


@pytest.mark.parametrize("rel, who", [
    (N.TASK, "[phaseb_start]"), (N.START, "[phaseb_start]"), (N.NEEDS_PY, "[phaseb_start]"),
    (N.GIT_PY, "[phaseb_start]"), (N.POWERSHELL_PY, "[phaseb_start]"),
    (N.CACHE + "/gates.py", "[phaseb_task]"), (N.C13 + "/PRESPEC.sha256", "[phaseb_task]")])
def test_one_real_byte_changed_stops_the_real_command(tree, rel, who):
    """One byte of one pinned file, then the runner's command as a real process. For a port file the starter refuses
    and the wrapper never starts; for a frozen file the wrapper refuses before any command."""
    b = bytearray((tree / rel).read_bytes())
    at = b.index(b"e", b.index(b"# ")) if rel == N.START else b.rindex(b"e")        # the starter must still start
    b[at] ^= 0x04                                                                   # "e" becomes "a"
    write(tree / rel, bytes(b))
    rc, said = start(tree)
    assert rc == T.EXIT_REFUSED and "%s" % who in said and rel.rsplit("/", 1)[1] in said, said
    assert ("starting phaseb_task.py" in said) == (who == "[phaseb_task]")
    assert (tree / N.TASK_OUT).exists() == (who == "[phaseb_task]") and not (tree / OUT).exists()


def test_the_starter_knows_the_same_files(tree):
    assert tuple("%s/%s" % (S.FOLDER, n) for n in S.FILES) == N.PORT and S.EXIT_REFUSED == T.EXIT_REFUSED
    assert S.problems(tree / N.FOLDER) == []
    text = (tree / N.NOTES).read_text()
    for bad in (text.replace("ADD", "add"), text + text.splitlines()[0] + "\n", text.splitlines()[0] + "\n", ""):
        write(tree / N.NOTES, bad)
        assert S.problems(tree / N.FOLDER)
    (tree / N.NOTES).unlink()
    assert "unreadable" in S.problems(tree / N.FOLDER)[0]


def test_public_text_rules():
    """ASCII, LF, 118 characters, and none of the words this repository's public text leaves out."""
    port = REPO / N.FOLDER
    files = [p for p in list(port.glob("*")) + list((port / "tests").glob("*.py")) if p.is_file()]
    assert len(files) >= 10
    for p in files:
        b = p.read_bytes()
        assert b"\r" not in b and all(c < 128 for c in b), p.name
        assert [i for i, ln in enumerate(b.decode().splitlines(), 1) if len(ln) > 118
                and not (p.name == "PORT_NOTES.md" and ln.startswith("ADD "))] == [], p.name       # path and hash
        low = b.decode().casefold()
        for w in ("neur" + "ips", "tm" + "lr", "ic" + "lr", "ic" + "ml", "aa" + "rav", "c:/" + "users",
                  "paper/" + "drafts"):
            assert w not in low, (p.name, w)

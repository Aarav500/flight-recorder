import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""phasec_task.py, phasec_start.py and the made-up trial's own check: this launch's commands, order and checks. The
wrapper they run on is phaseb_task.py, whose refusals and stops are tested in experiments/c13_c17_port/tests; the ones
that depend on this launch's lists are tested again here. The commands are small made-up scripts, each a real process.
"""
import copy
import json
import os
import subprocess

import pytest

import phasec_start as S
import phasec_task as PT
import phasec_trial as TR
from conftest import COMMIT, REPO, N, T, record, rerecord, run_task, write

SECRET = "TPR 0.1234567"                            # stands for a result a frozen script prints
C18, C19, C20, C21, C22 = (next(d for d in N.LANES if d.startswith("experiments/c%d_" % k)) for k in range(18, 23))


def fake(root, task, body=None, check=None):
    """One made-up command in place of the task's own; it writes one file into the task's own folder."""
    out = "%s/%s.json" % (N.LANE_OUT[task][0], task)
    rel = "experiments/fake/%s.py" % task
    body = body or ("p = pathlib.Path(%r); p.parent.mkdir(parents=True, exist_ok=True); p.write_text('{}')" % out)
    write(root / rel, "import os, pathlib, subprocess, sys\nprint(%r)\n%s\n" % (SECRET, body))
    return {task: [T.step(task, rel, [], [out], check)]}


# ------------------------------------------------------------------------------------------ the commands
def test_the_commands_are_the_frozen_texts_own():
    """C20's, C21's and C22's commands are lines of their PRESPEC.md. C18's and C19's texts leave the command to the
    script's own docstring, so theirs are compared with that."""
    seen = []
    for task, steps in T.STEPS.items():
        for s in steps:
            if s["script"] == PT.TRIAL:
                continue
            lane, name = s["script"].rsplit("/", 1)
            want = " ".join(["PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B", s["script"]]
                            + s["args"])
            where = "PRESPEC.md" if task in ("c20", "c21", "c22") else name
            text = (REPO / lane / where).read_text(encoding="utf-8").replace("\\\n", " ")
            assert want in [" ".join(ln.split()).strip("`") for ln in text.splitlines()], (task, want)
            seen.append(s["name"])
    assert seen == ["c19_run", "c18_run", "c20_run", "c21_run", "c21_recheck", "c22_run"]
    assert [s["name"] for s in T.STEPS["c19"]] == ["c19_trial", "c19_run"] and tuple(T.STEPS) == N.TASK_IDS
    for task, steps in T.STEPS.items():
        files = [f for s in steps for f in s["files"]]
        assert len(files) == len(set(files)) and all(
            any(f.startswith(d + "/") for d in N.LANE_OUT[task]) for f in files)


def test_a_good_run_records_everything_and_logs_no_result(tree, capfd):
    ask = "subprocess.run(['git', 'log', '-1', '--format=%%H %%cI', '--', %r], check=True)\n" % (C22 + "/PRESPEC.md")
    steps = fake(tree, "c22")
    p = tree / "experiments/fake/c22.py"
    p.write_text(p.read_text() + ask)
    assert run_task(tree, "c22", steps) == 0
    said = capfd.readouterr()
    assert SECRET not in said.out + said.err
    r = record(tree, "c22")
    assert (r["state"], r["rc"], r["commit"], r["why"]) == ("done", 0, COMMIT, [])
    assert set(r["port_sha256_lf"]) == set(N.PORT) | {N.NOTES} and set(r["prespec"]) == set(N.LANES)
    assert set(r["deviations_sha256_lf"]) == set(N.DEVIATIONS) and r["versions"]["scikit-learn"] == "1.8.0"
    assert "phasec_head_record.json" in r["guard_note"] and "phaseb" not in r["guard_note"]
    assert r["steps"][0]["stand_in_requests"][0]["program"] == "git"
    assert SECRET not in json.dumps(r) and str(tree.parent) not in json.dumps(r)


def test_the_order_of_the_launch(tree):
    """C18 prints C19's verdicts, so it needs C19. Nothing else depends on another task."""
    assert run_task(tree, "c18", fake(tree, "c18")) == T.EXIT_REFUSED
    assert record(tree, "c18")["why"] == ["task c19 did not finish in this launch"]
    (tree / N.TASK_OUT / "c18/record.json").unlink()
    assert run_task(tree, "c19", fake(tree, "c19")) == 0
    write(tree / C19 / "out/c19.json", "{ }")
    assert run_task(tree, "c18", fake(tree, "c18")) == T.EXIT_REFUSED
    assert "c19.json changed after task c19 wrote it" in record(tree, "c18")["why"][0]
    write(tree / C19 / "out/c19.json", "{}")
    (tree / N.TASK_OUT / "c18/record.json").unlink()
    assert run_task(tree, "c18", fake(tree, "c18", "sys.exit(2)")) == 2
    for t in ("c20", "c21", "c22"):
        assert run_task(tree, t, fake(tree, t)) == 0


def test_a_failed_trial_stops_c19_before_its_real_command(tree):
    trial = dict(fake(tree, "c19", "sys.exit(9)")["c19"][0], name="c19_trial", files=[])
    assert run_task(tree, "c19", {"c19": [trial] + T.STEPS["c19"][1:]}) == 9
    r = record(tree, "c19")
    assert [s["name"] for s in r["steps"]] == ["c19_trial"] and r["outputs"] == {}


@pytest.mark.parametrize("rel", [N.CACHE + "/out/e1b.npz", N.CACHE + "/out/gates.txt", C18 + "/c18_common.py",
                                 C19 + "/DEVIATIONS.md", N.NEEDS_PY, "experiments/usd0_1210/causal/fpi_harness.py"])
def test_one_changed_file_is_refused(tree, rel):
    write(tree / rel, (tree / rel).read_bytes() + b" ")
    assert run_task(tree, "c21", fake(tree, "c21")) == T.EXIT_REFUSED
    assert "%s differs from the record" % rel in record(tree, "c21")["why"]


def test_a_reused_file_that_is_not_its_pin_is_refused_even_when_the_record_agrees(tree):
    write(tree / N.GIT_PY, (tree / N.GIT_PY).read_bytes() + b"# x\n")
    rerecord(tree)
    assert run_task(tree, "c21", fake(tree, "c21")) == T.EXIT_REFUSED
    assert "standin_git.py differs from its row" in record(tree, "c21")["why"][0]


# ------------------------------------------------------------------------------------------ checks after a command
def c19_doc():
    """What a full C19 run writes, cut to the fields the checks read."""
    ok = {"checks": {"x": {"verdict": "PASS"}}, "note": None, "protocol": {"t2b_process": {"verdict": "PASS"}}}
    rows = [dict(copy.deepcopy(ok), group="T1", name="primary")]
    rows += [dict(copy.deepcopy(ok), group="T5", name="%s: entry" % m, module_sha256_lf="a" * 64) for m in PT.HOOKS]
    rows.append({"group": "XB11", "name": "XB11", "checks": {}, "note": None, "protocol": {}})
    return {"complete": True, "targets": rows, "lanes_without_hook": list(PT.NO_HOOK),
            "j1_t6b_leak_screen": {"verdict": "PASS"}}


def put_c19(root, doc, gates="G0a: PASS\nALL PASS\n"):
    write(root / C19 / "out/c19_real.json", json.dumps(doc))
    write(root / C19 / "out/gates_rerun.txt", gates)


def test_the_hook_lists_are_what_c19s_scan_finds():
    sys.path.insert(0, str(REPO / C19))
    import c19_hooks as HK
    assert tuple(sorted(h["rel"] for h in HK.find_hooks(REPO)[0])) == PT.HOOKS and HK.find_hooks(REPO)[1] == []
    assert tuple(HK.lanes_without_hook(REPO)) == PT.NO_HOOK


def test_c19s_check(tmp_path):
    put_c19(tmp_path, c19_doc())
    assert PT.c19_problems(tmp_path) == []
    put_c19(tmp_path, c19_doc(), "G0a: FAIL\n")
    assert any("does not end with ALL PASS" in b for b in PT.c19_problems(tmp_path))
    for edit, said in (
            (lambda d: d.update(complete=False), "does not say it is complete"),
            (lambda d: d["targets"].pop(1), "c18_common.py has no row"),
            (lambda d: d["targets"][2].update(checks=None, note="hook failed: importing the module raised X"),
             "ran no checks for"),
            (lambda d: d["targets"][1].update(checks=None, note="not run: hook module not frozen (x)"),
             "ran no checks for"),
            (lambda d: d["targets"][4].update(checks=None, note="not run: FileNotFoundError"),
             "ran no checks for XB11"),
            (lambda d: d["targets"][0]["protocol"]["t2b_process"].update(verdict="ERROR"), "child process"),
            (lambda d: d["targets"][0]["protocol"]["t2b_process"].update(refused_outside_scoring=["x"]),
             "child process"),
            (lambda d: d["targets"][0]["protocol"].pop("t2b_process"), "child process"),
            (lambda d: d["targets"][2].update(checks={c: {"verdict": "ERROR"} for c in "abcde"}, protocol={}),
             "could not score"),
            (lambda d: d["lanes_without_hook"].pop(), "scan"),
            (lambda d: d["j1_t6b_leak_screen"].update(verdict="ERROR"), "leak screen")):
        doc = c19_doc()
        edit(doc)
        put_c19(tmp_path, doc)
        got = PT.c19_problems(tmp_path)
        assert len(got) == 1 and said in got[0], (said, got)
    write(tmp_path / C19 / "out/c19_real.json", "{")
    assert any("unreadable" in b for b in PT.c19_problems(tmp_path))


def test_c19s_findings_are_not_port_problems(tmp_path):
    """What C19's PRESPEC.md keeps in the output (lines 299, 663 to 668, 700 to 711) passes: a FAIL, one check's
    ERROR, a target its child process couldn't score, and XB11's gate refusing."""
    doc = c19_doc()
    doc["targets"][0]["checks"].update(x={"verdict": "FAIL"}, y={"verdict": "ERROR"})
    doc["targets"][0]["protocol"].update(t2b_process={"verdict": "FAIL", "refused_opens": ["a file"]},
                                         t2c_canary={"verdict": "ERROR"})
    doc["targets"][1]["protocol"]["t2b_process"] = {"verdict": "FAIL", "error_in_child": "KeyError: 'c'"}
    doc["targets"][4].update(checks=None, note="not run: a Gate X check failed")
    doc["j1_t6b_leak_screen"]["verdict"] = "FAIL"
    put_c19(tmp_path, doc)
    assert PT.c19_problems(tmp_path) == []
    src = (REPO / C19 / "c19_run.py").read_text(encoding="utf-8")
    assert '"not run: a Gate X check failed"' in src and 'XB11_SCHEMA = "%s' % PT.XB11_FINDINGS[1][9:] in src


def test_c18_must_have_read_c19(tmp_path):
    write(tmp_path / C18 / "out/gates_rerun.txt", "ALL PASS\n")
    for source, bad in ((PT.C19_READ, 0), (PT.C19_READ + "; dropped as stale (module hash differs): x", 1),
                        ("not available (no c19_real.json yet)", 1), (None, 1)):
        write(tmp_path / C18 / "out/c18.json", json.dumps({"c19": {"source": source}}))
        assert len(PT.c18_problems(tmp_path)) == bad, source
    write(tmp_path / C18 / "out/c18.json", "{}")
    assert PT.c18_problems(tmp_path)
    assert '"%s"' % PT.C19_READ in (REPO / C18 / "c18_run.py").read_text(encoding="utf-8")


def test_c20_must_have_used_c14(tmp_path):
    write(tmp_path / C20 / "out/gates_rerun.txt", "ALL PASS\n")
    for status, bad in (("used: x (headline fence date), 150 runs", 0), ("not used: built on a different build", 1),
                        ("absent: x does not exist", 1), (None, 1)):
        write(tmp_path / C20 / "out/c20.json", json.dumps({"families": {f: {"c14_status": status}
                                                                        for f in ("e1", "e1b")}}))
        assert len(PT.c20_problems(tmp_path)) == bad, status
    write(tmp_path / C20 / "out/c20.json", '{"families": {}}')
    assert PT.c20_problems(tmp_path)


def test_c21s_second_way_must_pass(tmp_path):
    for text, bad in (("RECHECK PASS\n", 0), ("RECHECK PASS\nnote\n", 0), ("RECHECK FAIL (1 differences)\nx\n", 1),
                      ("", 1)):
        write(tmp_path / C21 / "verify/recheck.txt", text)
        assert len(PT.recheck_problems(tmp_path)) == bad, text


def test_c22_must_have_run_m5(tmp_path):
    """C22 drops M5 and goes on when it can't see C18's freeze. On the instance that would be the port's fault."""
    for lines, bad in ((["G5: M5 in: C18 froze at x", "ALL PASS"], 0), (["G5: M5 dropped: x", "ALL PASS"], 1),
                       (["ALL PASS"], 1), (["G5: M5 in: x", "FAIL: no C22 number is written"], 1)):
        write(tmp_path / C22 / "verify/gates_c22.txt", "\n".join(lines) + "\n")
        assert len(PT.c22_problems(tmp_path)) == bad, lines


def test_the_trials_own_check():
    doc = dict(c19_doc(), label="SYNTHETIC")
    assert TR.problems(doc) == []
    row, err = doc["targets"][0], {"verdict": "ERROR"}
    for edit, said in ((lambda: row["protocol"].update(t2b_process={"verdict": "FAIL"}), "T2(b)"),
                       (lambda: row["protocol"]["t2b_process"].update(verdict="FAIL", error_in_child="x"), "T2(b)"),
                       (lambda: row["protocol"].update(t2c_canary=err), "raised"),
                       (lambda: row["checks"].update(y=err), "raised"),
                       (lambda: row.update(checks={"x": err}, protocol={}), "could not score")):
        doc = dict(c19_doc(), label="SYNTHETIC")                                # on made-up data nothing may go wrong
        row = doc["targets"][0]
        edit()
        assert any(said in b for b in TR.problems(doc)), (said, TR.problems(doc))
    assert TR.problems(dict(c19_doc(), label="PRE-SPECIFIED EXPLORATORY (C19)"))


# ------------------------------------------------------------------------------------------ the starter, for real
def start(tree, task="c21"):
    r = subprocess.run([sys.executable] + N.task_entry(task)["cmd"][1:], cwd=str(tree), capture_output=True,
                       text=True, stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout + r.stderr


@pytest.mark.skipif(os.name != "nt", reason="on Linux the unchanged tree would start the frozen commands")
def test_unchanged_the_real_command_reaches_the_platform_check(tree):
    rc, said = start(tree)
    assert rc == T.EXIT_REFUSED and "equal their pins; starting phasec_task.py" in said, said
    assert record(tree, "c21")["why"] == [
        "this wrapper is for the Linux runner; on win32 run the frozen commands as their texts have them"]


@pytest.mark.parametrize("rel, starts", [(p, False) for p in N.PORT] + [(C20 + "/c20_run.py", True)])
def test_one_real_byte_changed_stops_the_real_command(tree, rel, starts):
    """One byte of one pinned file, then the runner's command as a real process. For a port file the starter refuses
    and the wrapper never starts; for a frozen file the wrapper refuses before any command."""
    b = bytearray((tree / rel).read_bytes())
    at = b.index(b"e", b.index(b"# ")) if rel == N.START else b.rindex(b"e")        # the starter must still start
    b[at] ^= 0x04                                                                   # "e" becomes "a"
    write(tree / rel, bytes(b))
    rc, said = start(tree)
    assert rc == T.EXIT_REFUSED and rel.rsplit("/", 1)[1] in said, said
    assert ("starting phasec_task.py" in said) == starts == (tree / N.TASK_OUT).exists()


def test_the_starter_knows_the_same_files(tree):
    assert S.FILES == N.PORT and S.EXIT_REFUSED == T.EXIT_REFUSED and S.problems(tree) == []
    text = (tree / N.NOTES).read_text()
    for bad in (text.replace("ADD", "add"), text + text.splitlines()[0] + "\n", text.splitlines()[0] + "\n", ""):
        write(tree / N.NOTES, bad)
        assert S.problems(tree)
    (tree / N.NOTES).unlink()
    assert "unreadable" in S.problems(tree)[0]


def test_one_argument(tree, capsys):
    for argv in ([], ["c19", "x"], ["cache"], ["--help"]):
        assert T.main(argv, root=tree) == T.EXIT_REFUSED
    assert not (tree / N.TASK_OUT).exists() and "c19, c18, c20, c21, c22" in capsys.readouterr().err


def test_public_text_rules():
    """ASCII, LF, 118 characters, and none of the words this repository's public text leaves out."""
    port = REPO / N.FOLDER
    files = [p for p in list(port.glob("*")) + list((port / "tests").glob("*.py")) if p.is_file()]
    files += [REPO / p for p in N.DEVIATIONS]
    assert len(files) >= 15
    for p in files:
        b = p.read_bytes()
        assert b"\r" not in b and all(c < 128 for c in b), p
        text = b.decode().split("\n## D2. ")[-1]                                       # C19's D1 was there before
        assert [i for i, ln in enumerate(text.splitlines(), 1) if len(ln) > 118
                and not (p.name == "PORT_NOTES.md" and ln.startswith("ADD "))
                and p.name not in ("approvals.json", "phasec_head_record.json")] == [], p         # one-line quotes
        low = b.decode().casefold()
        for w in ("neur" + "ips", "tm" + "lr", "ic" + "lr", "ic" + "ml", "aa" + "rav", "c:/" + "users",
                  "paper/" + "drafts"):
            assert w not in low, (p, w)

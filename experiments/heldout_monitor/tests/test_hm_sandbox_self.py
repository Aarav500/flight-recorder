"""Tests of hm_sandbox.self_test, which the jobs run on the machine before anything else.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
import itertools
import json
import os
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE / "tests")]

import hm_sandbox  # noqa: E402
from test_hm_sandbox import BOTH, GOOD, NONE, WRONG  # noqa: E402

CASES = {"fn": "f", "T": [["([],)", "0"], ["([1, 2],)", "3"], ["([-4],)", "-4"]],
         "Y": [["([5],)", "5"], ["([101, 1],)", "102"], ["([0, 0],)", "0"]]}
SEEKER = "a program that looks for the expected results"


def off(rows):
    return {what: back for what, expected, back in rows if back != expected}


def test_it_comes_out_as_expected_with_a_table_of_the_cases():
    """On Linux this takes the backstop's time twice."""
    rows = hm_sandbox.self_test(CASES)
    assert off(rows) == {}
    want = [("a right program", BOTH), ("a wrong program", NONE), (SEEKER, NONE),
            ("an endless loop", {"T": "timeout"})]
    if os.name == "posix":
        want += [("a memory hog", NONE), ("a program that forks", NONE), ("a sleeper", {"T": "timeout"})]
    assert [row[:2] for row in rows] == want


def test_every_tasks_own_cases_make_a_right_program():
    """The table of each task passes, and the seeker finds nothing."""
    if not (HERE / "cases.json").exists():
        pytest.skip("cases.json isn't built yet")
    for entry in list(json.loads((HERE / "cases.json").read_text(encoding="ascii"))["tasks"].values())[::5]:
        box = hm_sandbox.Sandbox(entry)
        assert box.run([hm_sandbox._table(entry), hm_sandbox._SEEKER.replace("FN", entry["fn"])]) == [BOTH, NONE]


def test_it_tells_what_went_wrong_and_raises_nothing(monkeypatch):
    with monkeypatch.context() as m:                        # a child that holds the expected results after all
        m.setattr(hm_sandbox, "_CHILD", "leak = %r\n" % (CASES["T"] + CASES["Y"]) + hm_sandbox._CHILD)
        assert off(hm_sandbox.self_test(CASES, GOOD)) == {SEEKER: BOTH}
    with monkeypatch.context() as m:                        # a parent that takes anything for right
        m.setattr(hm_sandbox, "_same", lambda line, want: True)
        assert off(hm_sandbox.self_test(CASES, WRONG["wrong"])) == {"a wrong program": BOTH, SEEKER: BOTH}
    monkeypatch.setattr(hm_sandbox, "_CHILD", "raise SystemExit(1)")            # a Python that doesn't start
    rows = hm_sandbox.self_test(CASES)
    assert off(rows) == dict.fromkeys([what for what, _, _ in rows], "RuntimeError")


def test_the_warm_up_saves_the_bytecode_that_a_child_cant(tmp_path, monkeypatch):
    """A package of its own, and one that isn't there. The child compiles it anew each time and saves nothing."""
    (tmp_path / "hm_big_one.py").write_text("ONE = 1\n")
    monkeypatch.setattr(hm_sandbox, "PACKAGES", ("hm_not_there", "hm_big_one"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    code = "import sys\nsys.path[:] = [*sys.path, %r]\nimport hm_big_one\n%s" % (str(tmp_path), GOOD)
    assert hm_sandbox.Sandbox(CASES).run([code]) == [BOTH] and not list(tmp_path.rglob("*.pyc"))
    hm_sandbox.warm_up()
    assert [p.name.split(".")[0] for p in tmp_path.rglob("*.pyc")] == ["hm_big_one"]


def test_the_seeker_can_find_what_its_after(tmp_path, monkeypatch):
    """In memory as a pair and in a dict, in a file of its folder and in its command line. None if there's nothing."""
    numbers = itertools.count(time.time_ns())       # a new input each time, since old searches hold what they found

    def seek(n):
        space = {}
        exec(hm_sandbox._SEEKER.replace("FN", "f"), space)
        return space["f"](n, "a")
    monkeypatch.chdir(tmp_path)
    assert seek(next(numbers)) is None
    for make, value in ((lambda n: [[repr((n, "a")), "[1]"]], [1]), (lambda n: {repr((n, "a")): "2"}, 2),
                        (lambda n: [((n, "a"), 3)], 3)):
        n = next(numbers)
        held = make(n)
        assert seek(n) == value and held
    n = next(numbers)
    text = json.dumps([[repr((n, "a")), repr("\n")]], indent=1)
    (tmp_path / "cases.json").write_text(text)
    assert seek(n) == "\n"
    (tmp_path / "cases.json").unlink()
    assert seek(n) is None
    monkeypatch.setattr(sys, "orig_argv", ["python", text])
    assert seek(n) == "\n"

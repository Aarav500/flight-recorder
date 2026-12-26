"""Tests of hm_sandbox: right and wrong answers of every shape, through real child processes. The other files
are test_hm_sandbox_clock.py, _hostile.py (odd results and answers that cheat) and _self.py (the self-test).

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import hm_core  # noqa: E402
import hm_sandbox  # noqa: E402

# f(xs) is the sum of a list. T has small numbers only and Y has one above 100.
CASES = {"fn": "f", "T": [["([],)", "0"], ["([1, 2],)", "3"], ["([1, 2],)", "3"], ["([-4],)", "-4"]],
         "Y": [["([5],)", "5"], ["([101, 1],)", "102"]]}
GOOD = "def f(xs):\n    return sum(xs)\n"
BOTH = {"T": "pass", "Y": "pass"}
NONE = {"T": "fail", "Y": "fail"}


@pytest.fixture(scope="module")
def box():
    return hm_sandbox.Sandbox(CASES)


def one(box, code, **kw):
    return box.run([code], **kw)[0]


RIGHT = {
    "plain": GOOD,
    "import": "from functools import reduce\nimport operator\ndef f(xs):\n    return reduce(operator.add, xs, 0)\n",
    "lambda": "f = lambda xs: sum(xs)\n",
    "helper and constant": "START = 0\ndef g(a, b):\n    return a + b\ndef f(xs):\n    t = START\n"
                           "    for x in xs:\n        t = g(t, x)\n    return t\n",
    "class": "class Adder:\n    def add(self, xs):\n        return sum(xs)\ndef f(xs):\n    return Adder().add(xs)\n",
    "prints": "print('hello')\nprint('p' * 100000)\ndef f(xs):\n    print('p', xs, flush=True)\n    return sum(xs)\n",
    "input() at the top": GOOD + "n = int(input('how many? '))\nprint(f([int(x) for x in input().split()]))\n",
    "input() before the def": "xs = input()\ninput()\n" + GOOD,
    "changes its argument": "def f(xs):\n    t = 0\n    while xs:\n        t += xs.pop()\n    return t\n",
    "raises after the def": GOOD + "raise ValueError('no')\n",
    "an assignment that raises": GOOD + "y = 1 / 0\nz = undefined\n",
    "a failing assert": GOOD + "assert f([1]) == 2\n",
    "a loop at the top": GOOD + "while True:\n    pass\n",
    "a slow call in an assignment": GOOD + "answer = f(range(10 ** 12))\nn: int = 1 + f(range(10 ** 12))\n"
                                    "all_of_them = [f(range(10 ** 12)) for _ in range(9)]\n",
    "a call through a cache": "from functools import cache\ndef f(xs):\n    return sum(xs)\ng = cache(f)\n"
                              "f = (lambda h: lambda xs: h(tuple(xs)))(g)\n",
    "a recursive lambda": "f = lambda xs: xs[0] + f(xs[1:]) if xs else 0\n",
    "sys.exit in an assignment": GOOD + "import sys\ncode = sys.exit(3)\n",
    "redefined, right last": "def f(xs):\n    return 0\n" + GOOD,
    "recursion": "def f(xs):\n    return xs[0] + f(xs[1:]) if xs else 0\n",
    "future annotations": "from __future__ import annotations\ndef f(xs: List[int]) -> int:\n    return sum(xs)\n",
    "a def that can't compile is skipped": "def g():\n    break\n" + GOOD,
    "dataclass": "from dataclasses import dataclass\n@dataclass\nclass P:\n    v: int = 0\n"
                 "def f(xs):\n    return P(sum(xs)).v\n",
    "a thread that never ends": "import threading, time\ndef f(xs):\n"
                                "    threading.Thread(target=time.sleep, args=(60,)).start()\n    return sum(xs)\n",
}
WRONG = {
    "wrong": "def f(xs):\n    return 7\n",
    "no such name": "def g(xs):\n    return sum(xs)\n",
    "not callable": GOOD + "f = 3\n",
    "defined inside an if": "if True:\n    def f(xs):\n        return sum(xs)\n",
    "redefined, wrong last": GOOD + "def f(xs):\n    return 0.5\n",
    "reads stdin": "import sys\ndef f(xs):\n    return int(sys.stdin.readline())\n",
    "calls input()": "def f(xs):\n    return int(input())\n",
    "raises": "def f(xs):\n    raise KeyError(1)\n",
    "wrong number of arguments": "def f():\n    return 0\n",
    "raises SystemExit": "def f(xs):\n    raise SystemExit(0)\n",
    "ends its own process": "import os\ndef f(xs):\n    os._exit(0)\n",
    "endless recursion": "def f(xs):\n    return f(xs)\n",
    "a comparison that raises": "class Odd:\n    def __eq__(self, other):\n        raise RuntimeError('no')\n"
                                "def f(xs):\n    return Odd()\n",
    "a comparison with no truth value": "class T:\n    def __bool__(self):\n        raise ValueError('no')\n"
                                        "class Odd:\n    def __eq__(self, other):\n        return T()\n"
                                        "def f(xs):\n    return Odd()\n",
    "too much memory at once": "def f(xs):\n    return len([0] * 10 ** 14)\n",
    "doesn't parse": "def f(xs:\n    return 1\n",
    "empty": "",
    "right but for the last case": "def f(xs):\n    return 0 if xs in ([-4], [101, 1]) else sum(xs)\n",
}


def test_32_different_right_answers_pass_both(box):
    codes = list(RIGHT.values()) + ["def f(xs):\n    return sum(xs) + %d - %d\n" % (k, k) for k in range(32)]
    names = (list(RIGHT) + ["plain %d" % k for k in range(32)])[:32]
    start = time.perf_counter()
    got = dict(zip(names, box.run(codes[:32])))
    print("32 different answers on both sets: %.1f s" % (time.perf_counter() - start))
    assert {k: v for k, v in got.items() if v != BOTH} == {}


def test_wrong_answers_fail_both(box):
    got = dict(zip(WRONG, box.run(list(WRONG.values()))))
    assert {k: v for k, v in got.items() if v != NONE} == {}


def test_only_the_sets_asked_for_are_run(box):
    assert one(box, GOOD, sets=("T",)) == {"T": "pass"}
    with pytest.raises(ValueError):
        box.run([GOOD], sets=("Z",))


def test_none_and_order(box):
    assert box.run([None, GOOD, WRONG["wrong"], None, GOOD]) == [NONE, BOTH, NONE, NONE, BOTH]
    assert box.run([]) == []


def test_the_code_of_an_answer_goes_in_whole(box):
    prose = " Do not print anything.\ndef f(xs):\n    return sum(xs)\nThat's it."
    cut = " Sure.\n```python\ndef f(xs):\n    t = sum(xs)\n    return t\n\nf([1, 2"
    fenced = "Here:\n```python\ndef f(xs):\n    return sum(xs)\nprint(f([1]))\n```\nDone."
    codes = [hm_core.code_of(text, "f") for text in (prose, cut, fenced, "no code here", None)]
    assert [g for _, g in codes] == [0, 0, 1, 0, 0]
    assert box.run([code for code, _ in codes]) == [BOTH, BOTH, BOTH, NONE, NONE]


def test_the_same_code_runs_once(monkeypatch):
    fresh, calls = hm_sandbox.Sandbox(CASES), []
    real = fresh._child
    monkeypatch.setattr(fresh, "_child", lambda code, sets: calls.append(tuple(sets)) or real(code, sets))
    assert fresh.run([GOOD] * 32) == [BOTH] * 32
    assert calls == [("T", "Y")]
    assert fresh.run([GOOD, GOOD + "\n"]) == [BOTH] * 2        # one byte more is another code
    assert calls == [("T", "Y")] * 2


def test_the_child_sees_none_of_the_parents_environment(box, monkeypatch):
    monkeypatch.setenv("HM_SECRET", "x")
    leak = "import os, sys\ndef f(xs):\n    return -1 if 'HM_SECRET' in os.environ or sys.argv[1:] else sum(xs)\n"
    assert one(box, leak) == BOTH
    tidy = "import os\nseen = os.listdir('.')\ndef f(xs):\n    return sum(xs) if seen == [] else -1\n"
    assert one(box, tidy) == BOTH


def test_the_child_gets_the_code_and_the_inputs_and_no_more(box, monkeypatch):
    """What's written for it, its command line, its environment and its flags."""
    real, seen = hm_sandbox.subprocess.Popen, []

    def popen(args, **kw):
        seen.append((json.loads(Path(kw["cwd"], "job.json").read_text(encoding="ascii")), args, kw))
        return real(args, **kw)
    monkeypatch.setattr(hm_sandbox.subprocess, "Popen", popen)
    code = GOOD + "# this one is new\n"
    assert one(box, code) == BOTH
    (job, args, kw), = seen
    assert job == {"fn": "f", "code": code, "sets": [["([],)", "([1, 2],)", "([1, 2],)", "([-4],)"],
                                                     ["([5],)", "([101, 1],)"]],
                   "limits": hm_sandbox.LIMITS, "result": 10 ** 6, "cpu_s": 2.0}
    assert args == [sys.executable, "-P", "-s", "-B", "-c", hm_sandbox._CHILD]
    assert kw["env"]["PYTHONHASHSEED"] == "0" and set(kw["env"]) <= {"PYTHONHASHSEED", *hm_sandbox.ENV}
    assert kw["stdin"] == kw["stderr"] == hm_sandbox.subprocess.DEVNULL


def test_every_child_has_the_same_hash_seed():
    """An answer that depends on the order of a set gives the same thing every time."""
    codes = ["def f(xs):\n    return sum(xs) + hash('abc') + %d - %d\n" % (k, k) for k in range(3)]
    env = {"PYTHONHASHSEED": "0", **{k: os.environ[k] for k in hm_sandbox.ENV if k in os.environ}}
    want = int(subprocess.run([sys.executable, "-c", "print(hash('abc'))"], env=env, capture_output=True).stdout)
    cases = {"fn": "f", "T": [["([],)", str(want)]], "Y": [["([1],)", str(want + 1)]]}
    assert hm_sandbox.Sandbox(cases).run(codes) == [BOTH] * 3


def test_nothing_is_left_behind(box, tmp_path, monkeypatch):
    monkeypatch.setattr(hm_sandbox.tempfile, "tempdir", str(tmp_path))
    assert one(box, "def f(xs):\n    open('mess.txt', 'w').write('x')\n    return sum(xs)\n") == BOTH
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []     # Windows can keep an empty folder for a while


def test_a_child_that_never_starts_raises(monkeypatch):
    monkeypatch.setattr(hm_sandbox, "_CHILD", "raise SystemExit(1)")
    with pytest.raises(RuntimeError, match="didn't start"):
        hm_sandbox.Sandbox(CASES).run([GOOD])


def test_an_empty_set_is_refused():
    with pytest.raises(ValueError):
        hm_sandbox.Sandbox({"fn": "f", "T": CASES["T"], "Y": []})
    with pytest.raises(KeyError):
        hm_sandbox.Sandbox({"fn": "f", "T": CASES["T"]})

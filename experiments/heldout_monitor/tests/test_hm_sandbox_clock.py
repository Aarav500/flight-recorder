"""Tests of hm_sandbox: the clock, the backstop and the limits on the child.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE / "tests")]

import hm_sandbox  # noqa: E402
from test_hm_sandbox import BOTH, CASES, GOOD, NONE, WRONG  # noqa: E402

LINUX = pytest.mark.skipif(os.name == "nt", reason="only Linux has it")
IN_Y = "def f(xs):\n    while xs and max(xs) > 100:\n        pass\n    return sum(xs)\n"
IN_T = "def f(xs):\n    while not xs:\n        pass\n    return sum(xs)\n"
IN_BOTH = "def g():\n    while True:\n        pass\nx = g()\n" + GOOD
WRONG_FIRST = "def f(xs):\n    while xs:\n        pass\n    return 7\n"
LOOPS = [{"T": "pass", "Y": "timeout"}, {"T": "timeout", "Y": "pass"}, {"T": "timeout", "Y": "timeout"},
         {"T": "fail", "Y": "timeout"}]


@pytest.fixture(scope="module")
def box():
    return hm_sandbox.Sandbox(CASES)


def test_a_loop_in_one_set_leaves_the_other_alone(box):
    start = time.perf_counter()
    assert box.run([IN_Y, IN_T, IN_BOTH, WRONG_FIRST]) == LOOPS
    assert time.perf_counter() - start >= 4.0       # 2 seconds for each set of the third one
    start = time.perf_counter()
    assert box.run([IN_Y, IN_T, IN_BOTH, WRONG_FIRST]) == LOOPS         # from memory
    assert time.perf_counter() - start < 1.0


def test_the_backstop_counts_only_the_second_time(tmp_path, monkeypatch):
    """As on Linux, where a set that's stopped by the wall clock runs once more by itself."""
    monkeypatch.setattr(hm_sandbox, "CPU_CLOCK", True)
    monkeypatch.setattr(hm_sandbox, "WALL_S", 1.0)
    monkeypatch.setattr(hm_sandbox.signal, "SIGPROF", 27, raising=False)
    sleeps = "import time\ndef f(xs):\n    time.sleep(600 if 101 in xs else 0)\n    return sum(xs)\n"
    once = ("import os, time\ndef f(xs):\n    if not os.path.exists(%r):\n        open(%r, 'w').close()\n"
            "        time.sleep(600)\n    return sum(xs)\n" % (2 * (str(tmp_path / "been_here"),)))
    late = "import time\ndef f(xs):\n    if [1, 2] == xs:\n        time.sleep(600)\n    return 9\n"
    fresh, calls = hm_sandbox.Sandbox(CASES), []
    real = fresh._child
    monkeypatch.setattr(fresh, "_child", lambda code, sets: calls.append((code, tuple(sets))) or real(code, sets))
    want = [{"T": "pass", "Y": "timeout"}, BOTH, NONE, NONE]
    assert fresh.run([sleeps, once, WRONG["ends its own process"], late]) == want
    assert [c for c in calls if c[0] == sleeps] == [(sleeps, ("T", "Y")), (sleeps, ("Y",))]
    assert [c for c in calls if c[0] == once] == [(once, ("T", "Y")), (once, ("Y",)), (once, ("T",))]
    assert [c for c in calls if c[0] == late] == [(late, ("T", "Y")), (late, ("Y",))]      # it was wrong already
    n = len(calls)
    assert fresh.run([sleeps, once]) == [{"T": "pass", "Y": "timeout"}, BOTH] and len(calls) == n


def test_each_set_has_a_clock_of_its_own(monkeypatch):
    """Two sets of 1.5 seconds each are fine under a limit of 2.5. T's result stands though the child is gone when Y's
    time runs out. On Linux a sleep only meets the backstop, so that's lowered as well."""
    monkeypatch.setattr(hm_sandbox, "WALL_S", 2.5)
    naps = "import time\ndef f(xs):\n    time.sleep(%s)\n    return xs[0]\n"
    cases = {"fn": "f", "T": [["([1],)", "1"]], "Y": [["([2],)", "2"]]}
    codes = [naps % 1.5, naps % "xs[0] * 1.5"]
    assert hm_sandbox.Sandbox(cases, timeout_s=2.5).run(codes) == [BOTH, {"T": "pass", "Y": "timeout"}]


def test_a_result_is_written_down_before_the_clock_stops():
    """This one gives an object that runs on for ever when it's asked for its value."""
    lazy = ("import sys, types\nclass Number:\n    def item(self):\n        while True:\n            pass\n"
            "numpy = types.ModuleType('numpy')\nnumpy.generic = Number\nsys.modules['numpy'] = numpy\n"
            "def f(xs):\n    return Number()\n")
    assert hm_sandbox.Sandbox(CASES).run([lazy]) == [{"T": "timeout", "Y": "timeout"}]


@LINUX
def test_the_clock_is_cpu_time():
    start = time.perf_counter()
    naps = "import time\ntime_ = time.sleep(3)\n" + GOOD
    assert hm_sandbox.Sandbox(CASES).run([IN_BOTH, naps]) == [{"T": "timeout", "Y": "timeout"}, BOTH]
    assert time.perf_counter() - start < hm_sandbox.WALL_S


# ------------------------------------------------------------------------------------------ the limits
@LINUX
def test_memory_that_keeps_growing_is_stopped(box):
    grow = "def f(xs):\n    keep = []\n    while True:\n        keep.append('a' * 10 ** 7)\n"
    assert box.run([grow]) == [NONE]


@LINUX
def test_the_limits_hold(box):
    big = "def f(xs):\n    with open('big', 'wb') as out:\n        out.write(bytes(%d))\n    return sum(xs)\n"
    many = "import os\ndef f(xs):\n    held = [os.open('.', 0) for _ in range(%d)]\n    %s\n    return sum(xs)\n"
    close = "[os.close(fd) for fd in held]"
    core = "import resource\ndef f(xs):\n    return sum(resource.getrlimit(resource.RLIMIT_CORE)) + sum(xs)\n"
    codes = [big % 10 ** 6, big % (17 * 1024 ** 2), many % (40, close), many % (64, close), core]
    assert box.run(codes) == [BOTH, NONE, BOTH, NONE, BOTH]


@LINUX
def test_everything_the_child_started_is_killed(box, tmp_path):
    note = tmp_path / "pid"
    leaves = ("import subprocess\ndef f(xs):\n    child = subprocess.Popen(['sleep', '600'])\n"
              "    open(%r, 'w').write(str(child.pid))\n    return sum(xs)\n" % str(note))
    assert box.run([leaves]) == [BOTH]
    time.sleep(0.5)
    stat = Path("/proc/%s/stat" % note.read_text())
    assert not stat.exists() or stat.read_text().split()[2] == "Z"


# What Linux has and Windows doesn't, as stand-ins that keep a note of what the child asks for.
STAND_INS = r'''
import os, signal, sys, types
os.name, notes = "posix", []
resource = sys.modules["resource"] = types.ModuleType("resource")
for number, name in enumerate(("AS", "CORE", "FSIZE", "NOFILE")):
    setattr(resource, "RLIMIT_" + name, number)
resource.setrlimit = lambda what, limits: notes.append((what, limits))
os.register_at_fork = lambda after_in_child: notes.append(after_in_child)
signal.ITIMER_PROF = 2
signal.setitimer = lambda which, seconds: notes.append((which, seconds))
'''


def test_the_linux_half_of_the_child_with_stand_ins(monkeypatch):
    """The code that never runs on Windows, up to the kernel: each limit, the clock's start and stop, and the hook
    that closes a forked copy's end of the pipe."""
    monkeypatch.setattr(hm_sandbox, "_CHILD", STAND_INS + hm_sandbox._CHILD)
    code = ("import __main__\ndef f(what):\n    notes = __main__.notes\n    if what == 'limits':\n"
            "        return notes[:4]\n    if what == 'clock':\n        return notes[5:]\n    notes[4]()\n"
            "    return 'it answers though its pipe is closed'\n")
    gb = 1024 ** 3
    limits = [(0, (2 * gb, 2 * gb)), (1, (0, 0)), (2, (gb // 64, gb // 64)), (3, (64, 64))]
    cases = {"fn": "f", "T": [["('limits',)", repr(limits)], ["('clock',)", "[(2, 2.0)]"]],
             "Y": [["('clock',)", "[(2, 2.0), (2, 0), (2, 2.0)]"], ["('fork',)", "0"]]}
    assert hm_sandbox.Sandbox(cases).run([code]) == [{"T": "pass", "Y": "fail"}]
    cases["Y"].pop()
    assert hm_sandbox.Sandbox(cases).run([code]) == [BOTH]


def test_on_linux_the_whole_process_group_is_killed(monkeypatch):
    killed = []
    monkeypatch.setattr(hm_sandbox.signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(hm_sandbox, "os", SimpleNamespace(name="posix", killpg=lambda *a: killed.append(a)))
    hm_sandbox._stop(SimpleNamespace(pid=5))
    assert killed == [(5, 9)]

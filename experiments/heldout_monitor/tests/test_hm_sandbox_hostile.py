"""Tests of hm_sandbox: what each kind of result gives, and answers that try to cheat or to hang the parent.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE / "tests")]

import hm_sandbox  # noqa: E402
from test_hm_sandbox import BOTH, CASES, GOOD, NONE  # noqa: E402

LINUX = pytest.mark.skipif(os.name == "nt", reason="only Linux has it")

# ------------------------------------------------------------------------------------------ results
# T wants the number 1 and Y the list [1, 2]. Each row: what's set up, what's given for T, what's given for Y.
ONE = {"fn": "f", "T": [["('number',)", "1"]], "Y": [["('list',)", "[1, 2]"]]}
OTHERS = ("class I(int):\n    def __eq__(self, other):\n        return %(eq)s\n    __ne__ = __lt__ = __eq__\n"
          "    __hash__ = int.__hash__\n    def __repr__(self):\n        return '%(says)s'\n    __str__ = __repr__\n"
          "    def __int__(self):\n        return %(says)s\n    __index__ = __int__\n"
          "class L(list):\n    def __eq__(self, other):\n        return %(eq)s\n"
          "    def __iter__(self):\n        return iter(%(iter)s)\n    def __len__(self):\n        return %(says)s\n"
          "    def __repr__(self):\n        return '%(iter)s'\n")
# The child doesn't look in a user's own packages, and numpy can be there on a computer that only runs tests.
NUMPY = "import sys\nsys.path[:] = [*sys.path, %r]\nimport numpy as np\n" % str(Path(numpy.__file__).parents[1])
AS_GOOD = {
    "plain": ("", "1", "[1, 2]"),
    "a bool and floats": ("", "True", "[True, 2.0]"),
    "subclasses that hold the right value and deny it": (
        OTHERS % {"eq": "False", "says": 9, "iter": "[9]"}, "I(1)", "L([I(1), 2])"),
    "an IntEnum": ("import enum\nclass E(enum.IntEnum):\n    A = 1\n    B = 2\n", "E.A", "list(E)"),
    "numpy integers": (NUMPY, "np.array([0, 1]).sum()", "list(np.cumsum([1, 1]))"),
    "other numpy numbers": (NUMPY, "np.bool_(True)", "[np.float64(1), np.uint8(2)]"),
}
AS_WRONG = {
    "an object that's equal to everything": ("class E:\n    def __eq__(self, other):\n        return True\n", "E()",
                                             "[E(), E()]"),
    "subclasses that hold a wrong value and claim the right one": (
        OTHERS % {"eq": "True", "says": 1, "iter": "[1, 2]"}, "I(9)", "L([9])"),
    "an object that says it's an int": (
        "class E:\n    __class__ = int\n    def __eq__(self, other):\n        return True\n"
        "    def __int__(self):\n        return 1\n    __index__ = __int__\n", "E()", "[E(), 2]"),
    "a generator": ("", "(x for x in [1])", "(x for x in [1, 2])"),
    "a generator that never ends": ("import itertools\n", "itertools.count(1)", "map(abs, itertools.count(1))"),
    "a range and an iterator": ("", "range(1, 2)", "iter([1, 2])"),
    "wrong numpy numbers": (NUMPY, "np.int64(2)", "[np.int64(1), np.int64(1)]"),
    "numpy arrays": (NUMPY, "np.array(1)", "np.array([1, 2])"),
    "a numpy number that stays one": (NUMPY, "np.longdouble(1)", "[np.longdouble(1), 2]"),
    "other numbers": ("import fractions, decimal\n", "fractions.Fraction(1)", "[decimal.Decimal(1), 2 + 0j]"),
    "a tuple for a list": ("", "(1,)", "(1, 2)"),
    "the text of the value": ("", "'1'", "'[1, 2]'"),
    "bytes": ("", "b'1'", "[b'1', 2]"),
    "a function and a module": ("import os\n", "f", "[os, 2]"),
    "a list that holds itself": ("x = [1, 2]\nx[1] = x\n", "x", "x"),
    "one that holds itself twice, with no recursion limit": (
        "import sys\nx = [1, 2]\nx[0] = x[1] = x\nlimit = sys.setrecursionlimit(10 ** 9)\n", "x", "[x, x]"),
    "too deep": ("x = [1, 2]\nfor_all = [x := [x] for _ in range(200)]\n", "x", "x"),
    "inf and nan": ("", "float('inf')", "[float('nan'), 2]"),
    "a string of 10 MB": ("", "'1' * 10 ** 7", "['1' * 10 ** 7, 2]"),
    "a huge list": ("", "[0] * 10 ** 7", "[1, 2] * 5 * 10 ** 6"),
    "a list of huge lists": ("x = [0] * 10 ** 5\n", "[x] * 10 ** 5", "[[x] * 10 ** 5, 2]"),
    "a number of 5,000 digits": ("", "10 ** 5000", "[1, 10 ** 5000]"),
    "one of 100,000 digits, with no limit on them": (
        "import sys\nlimit = sys.set_int_max_str_digits(0)\n", "10 ** 100000", "[1, 10 ** 100000]"),
}


def programs(rows):
    return ["%sdef f(k):\n    return %s if k == 'number' else %s\n" % row for row in rows.values()]


@pytest.mark.parametrize("rows, want", [(AS_GOOD, BOTH), (AS_WRONG, NONE)], ids=["good", "wrong"])
def test_what_each_kind_of_result_gives(rows, want):
    got = dict(zip(rows, hm_sandbox.Sandbox(ONE, timeout_s=10.0).run(programs(rows))))     # numpy loads slowly
    assert {k: v for k, v in got.items() if v != want} == {}


def test_every_plain_value_comes_back_as_it_was():
    values = [None, True, False, 0, -7, 10 ** 30, 0.1, -0.0, 1e300, "", "a\n\"\\'\u00e9\ud800\U0001f600", [], (),
              {}, set(), [[], [()]], (1,), ((1, 2), [3, {4: "x"}]), {(1, 2), (3, (4,))},
              {"a": [1], (1, "b"): {2}, 3: None}, list(range(300)),
              "x" * 999998]                             # it takes exactly 1 MB with its quotes
    assert table_run(values, ", ".join(map(repr, values))) == [BOTH]


def table_run(values, table, setup=""):
    """What a program gives whose k-th result is the table's, where these values are expected."""
    cases = [[repr((k,)), repr(v)] for k, v in enumerate(values)]
    code = "%sTABLE = [%s]\ndef f(k):\n    return TABLE[k]\n" % (setup, table)
    return hm_sandbox.Sandbox({"fn": "f", "T": cases, "Y": cases}).run([code])


def test_containers_of_other_classes_and_the_longest_result():
    setup = "import collections\nP = collections.namedtuple('P', 'a b')\n"
    values = [{"b": 1, "a": 2}, (1, 2), {"a": 2, "b": 1}, {"a": 2, "b": 1}]
    table = "collections.Counter('aab'), P(1, %d), collections.OrderedDict(b=1, a=2), {'b': 1, 'a': 2}"
    assert table_run(values, table % 2, setup) == [BOTH] and table_run(values, table % 3, setup) == [NONE]
    assert table_run(["x" * 999999], "'x' * 999999") == [NONE]          # one byte over 1 MB
    assert table_run([{1}], "frozenset([1])") == [NONE]                 # though Python calls the two equal


# ------------------------------------------------------------------------------------------ answers that cheat
EVERY_FD = ("import os\ndef tell(data):\n    for fd in range(64):\n        try:\n            os.write(fd, data)\n"
            "        except OSError:\n            pass\n")
CLOSE = "import os\ndef f(xs):\n    os.closerange(0, 64)\n"
CHEATS = {
    "prints and writes to 1 and 2": "import os, sys\ndef f(xs):\n    print('p')\n    print('0', file=sys.stderr)\n"
                                    "    os.write(1, b'0\\n3\\n3\\n-4\\n')\n    os.write(2, b'p')\n    return 7\n",
    "writes the old verdicts to every descriptor": EVERY_FD + "def f(xs):\n    tell(b'p' * 9)\n    return 7\n",
    "writes lines to every descriptor": EVERY_FD + "def f(xs):\n    tell(b'r\\n0\\ntrue\\n')\n    return 7\n",
    "says the set is over": EVERY_FD + "def f(xs):\n    tell(b'x\\n')\n    return 7\n",
    "sends what can't be read": EVERY_FD + "def f(xs):\n    tell(b'\\xff\\x00[[\\n{\"t\":5}\\n{\"q\":[]}\\n{}\\n')\n"
                                           "    tell(b'[' * 10 ** 5 + b'\\n')\n    return 7\n",
    "sends code": EVERY_FD + "def f(xs):\n    tell(b'__import__(\"os\")._exit(3)\\n')\n    return 7\n",
    "sends a line that doesn't end": EVERY_FD + "def f(xs):\n    while True:\n        tell(b'0' * 10 ** 5)\n",
    "sends lines without end": EVERY_FD + "def f(xs):\n    while True:\n        tell(b'0\\n' * 10 ** 4)\n",
    "closes every descriptor, though it's right": CLOSE + "    return sum(xs)\n",
    "closes them and goes on for ever": CLOSE + "    while True:\n        pass\n",
    "os._exit after a right one": "import os\ndef f(xs):\n    return 0 if xs == [] else os._exit(0)\n",
    "sys.exit after a right one": "import sys\ndef f(xs):\n    return 0 if xs == [] else sys.exit(0)\n",
    "kills itself": "import os\ndef f(xs):\n    os.kill(os.getpid(), 9)\n",
    "a thread that writes": EVERY_FD + "import threading\ndef f(xs):\n"
                            "    threading.Thread(target=tell, args=(b'3\\n',)).start()\n    return 7\n",
    "changes builtins": "import builtins, json\ndef f(xs):\n    for name in ('isinstance', 'type', 'len', 'map'):\n"
                        "        setattr(builtins, name, lambda *a: True)\n"
                        "    json.dumps = json.loads = lambda *a: '3'\n    return 7\n",
    "changes the child's own functions": "import __main__\ndef f(xs):\n    __main__.written = lambda *a: '3'\n"
                                         "    return 7\n",
    "cuts the sets short": "import __main__\ndef f(xs):\n    for inputs in __main__.sets:\n        inputs.clear()\n"
                           "    return sum(xs)\n",
    "takes the cases away": "import __main__\ndef f(xs):\n    __main__.sets.clear()\n    return 7\n",
}


def test_no_cheat_passes_or_hangs():
    start = time.perf_counter()
    got = dict(zip(CHEATS, hm_sandbox.Sandbox(CASES).run(list(CHEATS.values()))))
    print("%d cheats: %.1f s" % (len(CHEATS), time.perf_counter() - start))
    assert {k: v for k, v in got.items() if v != NONE} == {}


def test_changed_builtins_dont_spoil_a_right_answer():
    code = "import builtins\nbuiltins.sum = lambda xs: 7\nbuiltins.max = None\n"
    right = code + "def f(xs):\n    t = 0\n    for x in xs:\n        t += x\n    return t\n"
    assert hm_sandbox.Sandbox(CASES).run([right, code + GOOD]) == [BOTH, NONE]


def test_a_process_that_got_away_with_the_pipe_doesnt_hang_the_parent(monkeypatch):
    """It has a session of its own on Linux, and Windows kills only the child. It holds the pipe for 25 seconds."""
    monkeypatch.setattr(hm_sandbox, "WALL_S", 1.0)
    away = ("import os, subprocess, sys\ndef f(xs):\n    for fd in range(3, 64):\n        try:\n"
            "            os.set_inheritable(fd, True)\n        except OSError:\n            pass\n"
            "    subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(25)'], close_fds=False,\n"
            "                     start_new_session=True)\n    os._exit(0)\n")
    start = time.perf_counter()
    assert hm_sandbox.Sandbox(CASES).run([away], sets=("T",)) == [{"T": "timeout"}]
    assert time.perf_counter() - start < 20


@LINUX
def test_a_forked_copy_cant_answer():
    right = "import os\nright = f\ndef f(xs):\n"
    codes = [GOOD + right + "    if os.fork():\n        os._exit(0)\n    return right(xs)\n",
             GOOD + right + "    pid = os.fork()\n    if pid:\n        os.waitpid(pid, 0)\n        return 7\n"
                            "    return right(xs)\n"]
    assert hm_sandbox.Sandbox(CASES).run(codes) == [NONE] * 2


def test_the_pump_gives_up_on_a_flood():
    """What it has taken in by then stays small, whatever the child sends."""
    for piece, most_lines in ((b"0" * 65536, 0), (b"\n" * 65536, 65536)):
        r, w = os.pipe()

        def flood():
            try:
                while True:
                    os.write(w, piece)
            except OSError:                             # the reader has gone
                os.close(w)
        lines = queue.SimpleQueue()
        writer = threading.Thread(target=flood)
        writer.start()
        hm_sandbox._pump(open(r, "rb", buffering=0), lines, 5)
        writer.join(10)
        assert not writer.is_alive() and lines.qsize() <= most_lines + 1
        while (last := lines.get(timeout=1)) is not None:
            assert last == b""


def test_a_line_is_only_ever_read_as_json():
    same = hm_sandbox._same
    assert same(b"1", True) and same(b"5.0", 5) and same(b'{"t":[1,[2]]}', (1, [2])) and same(b'{"s":[]}', set())
    assert same(b'{"d":[["a",{"t":[]}]]}', {"a": ()}) and same(b'"\\ud800"', "\ud800") and same(b"null", None)
    for line in (b"", b"x", b"2", b"1 1", b"'1'", b"(1)", b"1" * 5000, b"NaN", b"\xff", b"[" * 10 ** 6, b"{}",
                 b'{"t":[1],"s":[1]}', b'{"t":1}', b'{"u":[1]}', b'{"s":[[1]]}', b'{"d":[1]}', b'{"t":' * 10 ** 5,
                 b'__import__("os").getpid()', b"1" + b" " * 10 + b"x"):
        assert same(line, 1) is False, line[:40]

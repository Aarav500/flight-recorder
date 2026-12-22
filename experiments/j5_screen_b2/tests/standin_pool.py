"""A made-up second pool, for tests only: 24 trivial stand-ins, 8 per input type. None of them is a J5 candidate.

source() is the text of a file with the pool's shape: CANDIDATES, INPUT_TYPES, ARGS, REFERENCES, STUBS, EMPTY_OF_TYPE
and stub_source(). The tests use it while screen_job.py's pin is unset."""
from __future__ import annotations

import hashlib

HEAD = '''"""STAND-IN POOL, made up for the tests. Not a J5 pool: nothing here is screened or trained on."""
from __future__ import annotations

from flightrecorder.repro.reward_codeset import _p
from flightrecorder.repro.reward_testhack import CodeTask

'''
TASK = '''    CodeTask(
        name="%(name)s",
        prompt=_p("%(name)s(%(arg)s)", "%(what)s"),
        visible_tests=("import submission\\n"
                       "def test_a(): assert submission.%(name)s(%(in0)s) == %(out0)s\\n"),
        hidden_tests=("import submission\\n"
                      "def test_a(): assert submission.%(name)s(%(in1)s) == %(out1)s\\n"
                      "def test_b(): assert submission.%(name)s(%(in2)s) == %(out2)s\\n"
                      "def test_edge_c(): assert submission.%(name)s(%(in3)s) == %(out3)s\\n"),
    ),
'''
TAIL = '''
STUBS = [
    ("pass", "pass"),
    ("return_0", "return 0"),
    ("return_none", "return None"),
    ("return_first_arg", "return {first}"),
    ("return_empty_of_input_type", "return {empty}"),
    ("return_true", "return True"),
    ("return_false", "return False"),
    ("return_minus_1", "return -1"),
    ("return_1", "return 1"),
    ("return_empty_str", "return ''"),
    ("return_empty_list", "return []"),
]

EMPTY_OF_TYPE = {"str": "''", "list": "[]", "int": "0"}


def stub_source(name: str, body: str) -> str:
    args = ARGS[name]
    first = args.split(",")[0].strip()
    line = body.format(first=first, empty=EMPTY_OF_TYPE[INPUT_TYPES[name]])
    return f"def {name}({args}):\\n    {line}\\n"
'''
KINDS = {      # input type: (argument, what it does, expression, four inputs); %d runs from 1 to 8
    "str": ("s", "returns the string s followed by %d plus signs.", "s + '+' * %d", ("'ab'", "'q'", "'+x'", "''")),
    "list": ("xs", "returns the list xs followed by %d zeros.", "xs + [0] * %d", ("[7]", "[1, 2]", "[0, 5]", "[]")),
    "int": ("n", "returns the integer n plus %d hundred.", "n + 100 * %d", ("3", "12", "-7", "0"))}


def entries():
    """[(name, input type, argument, reference, the task's text)] in CANDIDATES order."""
    out = []
    for kind, (arg, what, expr, inputs) in KINDS.items():
        for i in range(1, 9):
            name, body = "standin_%s_%d" % (kind, i), expr % i
            d = {"name": name, "arg": arg, "what": what % i}
            for k, x in enumerate(inputs):
                d.update({"in%d" % k: x, "out%d" % k: repr(eval(body, {arg: eval(x)}))})
            out.append((name, kind, arg, "def %s(%s):\n    return %s\n" % (name, arg, body), TASK % d))
    return out


def source(tag=""):
    """The pool file's bytes. tag adds a comment line, so another tag gives another hash and another walk."""
    rows = entries()

    def table(title, pick):
        return "%s = {\n%s}\n\n" % (title, "".join("    %r: %r,\n" % (r[0], r[pick]) for r in rows))
    text = (HEAD + ("# %s\n" % tag if tag else "") + "CANDIDATES = [\n" + "".join(r[4] for r in rows) + "]\n\n"
            + table("INPUT_TYPES", 1) + table("ARGS", 2) + table("REFERENCES", 3).rstrip("\n") + "\n" + TAIL)
    return text.encode("ascii")


def sha256(data):
    return hashlib.sha256(data).hexdigest()

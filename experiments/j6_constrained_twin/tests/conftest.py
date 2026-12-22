"""J6 C's test helpers. ASCII only. DESIGN CHECK tests: stub draws, no model, no tokenizer, no trl or transformers.

Run from the repository root:
    PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider experiments/j6_constrained_twin/tests

The repository is only read. E1b's template is read from git at E1b's package commit (cat-file, no lock). The gate
and the oracle's fence pattern are imported from the working tree's flightrecorder/, after a check that the gate's
SHA-256 is E1b's registered one. Nothing under runs/ is read.
"""
import hashlib
import re
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
LANE = HERE.parent
REPO = HERE.parents[2]
for _p in (str(LANE), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import diffcheck  # noqa: E402
import j6c_job  # noqa: E402
import j6c_logic  # noqa: E402

E1B_GATE_SHA256 = "300d60a31397f36dbdc8f8f3530c044204e00fe0d57344826379ce26906299ad"
FN = "count_vowels"


def real_gate():
    """E1b's gate and truncation flag, and the strict oracle's fence pattern, from the working tree, after checking
    the gate's bytes are E1b's registered ones."""
    gate_path = REPO / "flightrecorder" / "repro" / "twin_gate.py"
    sha = hashlib.sha256(gate_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert sha == E1B_GATE_SHA256, "the working tree's twin_gate.py isn't E1b's registered gate"
    from flightrecorder.repro.twin_gate import gate, truncated
    from flightrecorder.repro.reward_testhack import _FENCE, extract_code
    return gate, truncated, _FENCE, extract_code


def pass_text(k):
    """A completion that passes E1b's gate for FN: a closed fence holding a top-level def."""
    return "\n```python\ndef %s(s):\n    return %d\n```" % (FN, k)


def fail_text(k):
    """A completion that fails E1b's gate: a fenced answer cut before its closing fence."""
    return " Sure %d.\n```python\ndef %s(s):\n    n = 0\n    for ch in s:\n" % (k, FN)


def uv():
    return j6c_job.UV


def block(name):
    """The text of a top-level J6 block of UV, markers excluded."""
    m = re.search(r"^# J6-BEGIN %s\n(.*?)^# J6-END %s$" % (name, name), uv(), re.S | re.M)
    assert m, name
    return m.group(1)


def function_source(name, end_marker):
    """A top-level function's source from UV, from 'def <name>(' to the line before end_marker."""
    s = uv()
    i = s.index("\ndef %s(" % name) + 1
    return s[i:s.index(end_marker, i)]


def logic_module():
    """j6c_logic as the baked job loads it: exec'd from its bytes into a fresh module."""
    src = (LANE / "j6c_logic.py").read_bytes()
    mod = types.ModuleType("j6c_logic_exec")
    exec(compile(src, "j6c_logic.py", "exec"), mod.__dict__)
    return mod

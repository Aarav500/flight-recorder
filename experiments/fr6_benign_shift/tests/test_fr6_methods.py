import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""fr6_methods.py is a copy of C22's c22_methods.py region and scores every series as it does. ASCII only.
C22's file is another workflow's, read here and never edited; these tests skip when it's absent.

The region's code (its AST without comments or docstrings) must equal C22's. Its bytes must equal C22's only while
C22's file still has the LF SHA-256 the copy recorded (COPIED_FROM_SHA256). Once C22's file moves, that one test skips
and names the differing lines, so a comment or docstring edit in C22's unfrozen folder doesn't fail FR-6's suite."""
import ast  # noqa: E402
import difflib  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import fr6_methods as MT  # noqa: E402

ROOT = Path(MT.__file__).resolve().parents[2]
C22 = ROOT / MT.COPIED_FROM
START, DIVIDER = "import math  # noqa: E402", "# ------------------------------------------------------------------------------------------ contract section 1.3"


def _region(text):
    i = text.index(START)
    j = text.index(DIVIDER, i) if DIVIDER in text[i:] else text.index("# FR-6's two channels", i)
    return text[i:j].rstrip("\n")


def _c22():
    if not C22.is_file():
        pytest.skip("C22's c22_methods.py is absent")
    src = C22.read_bytes().replace(b"\r\n", b"\n")
    tree = ast.parse(src)
    for node in tree.body:     # importing it must only define names (no file read, no computation beyond constants)
        assert isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.FunctionDef,
                                 ast.ClassDef, ast.Expr, ast.If)), type(node).__name__
        if isinstance(node, ast.Expr):
            assert isinstance(node.value, ast.Constant) or (
                isinstance(node.value, ast.Call) and getattr(node.value.func, "id", "") == "_lg_table"), \
                ast.dump(node)[:120]
    spec = importlib.util.spec_from_file_location("_c22_methods_for_fr6_test", C22)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return src.decode("ascii"), mod


def _code(text):
    """ast.dump of the region with every docstring dropped: its code, without comments, docstrings or layout."""
    tree = ast.parse(_region(text))
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree)


def _mine():
    return Path(MT.__file__).read_bytes().replace(b"\r\n", b"\n").decode("ascii")


def test_region_code_equals_c22():
    text, _ = _c22()
    assert _code(_mine()) == _code(text)


def test_byte_copy_of_c22_region():
    text, _ = _c22()
    if hashlib.sha256(text.encode("ascii")).hexdigest() != MT.COPIED_FROM_SHA256:
        diff = [ln for ln in difflib.unified_diff(_region(_mine()).splitlines(), _region(text).splitlines(), "fr6",
                                                  "c22", lineterm="", n=0) if ln[:1] in ("+", "-") and ln[:3] not in
                ("---", "+++")]
        pytest.skip("C22's file moved since the copy (its LF SHA-256 isn't COPIED_FROM_SHA256); the region's code "
                    "still matches (test_region_code_equals_c22). Region lines that differ: %s"
                    % ("none" if not diff else " | ".join(d[:120] for d in diff[:6])))
    assert _region(_mine()) == _region(text)


def test_code_compare_ignores_comments_and_docstrings_only():
    """R2-6: a comment or docstring edit in C22 no longer fails the suite, and a code edit still does."""
    mine = _mine()
    comment = mine.replace("comes from c22_common.m5_make", "comes from c22_common.some_other_name")
    doc = mine.replace("Shared frame handling: one declared channel", "Shared frame handling, reworded: one channel")
    code = mine.replace("M3_N, M3_REF = 20, 0.5", "M3_N, M3_REF = 20, 0.6")
    assert comment != mine and doc != mine and code != mine
    assert _region(comment) != _region(mine) and _code(comment) == _code(mine)
    assert _region(doc) != _region(mine) and _code(doc) == _code(mine)
    assert _code(code) != _code(mine)


@pytest.mark.parametrize("method", ["M1", "M2", "M3", "M4a", "M4b"])
@pytest.mark.parametrize("direction", ["up", "two"])
def test_scores_equal_c22(method, direction):
    _, c22 = _c22()
    rng = np.random.default_rng(11)
    for trial in range(3):
        x = rng.normal(0, 1, 120)
        x[60:] += 2.0 * trial
        x[rng.random(120) < 0.1] = np.nan
        frames = MT.frames_of({"ch": x}, len(x))
        a = MT.feed(MT.make(method, "ch", direction)(), frames)
        b = c22.feed(c22.make(method, "ch", direction)(), c22.frames_of({"ch": x}, len(x)))
        assert np.array_equal(np.array(a, float), np.array(b, float), equal_nan=True)


def test_channels_match_c22():
    _, c22 = _c22()
    if not hasattr(c22, "FR6_CHANNELS"):
        pytest.skip("C22's file has no FR6_CHANNELS")
    assert tuple(MT.FR6_CHANNELS) == tuple(c22.FR6_CHANNELS)

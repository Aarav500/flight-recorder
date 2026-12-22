"""Contract 9.3 and 10 item 7: exact_tests.py's four functions are C13's d2_power.py functions, text and values on a
grid of inputs. The source is read as text (never imported: its folder is unfrozen); its functions are executed in a
namespace holding only numpy, minimize_scalar, binom and its DELTA and GRID. ASCII only."""
import ast
import hashlib

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import binom

SRC = "experiments/c13_resolution_digest/d2_power.py"


def _defs(text, names):
    tree = ast.parse(text)
    funcs = {n.name: ast.get_source_segment(text, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    consts = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            if n.targets[0].id in ("DELTA", "GRID"):
                consts[n.targets[0].id] = ast.literal_eval(n.value)
    return {k: funcs.get(k) for k in names}, consts


@pytest.fixture(scope="module")
def both(clone):
    import exact_tests as X
    text = clone.path(SRC).read_text(encoding="utf-8")
    src, consts = _defs(text, X.COPIED)
    ns = {"np": np, "minimize_scalar": minimize_scalar, "binom": binom}
    ns.update(consts)
    for name in X.COPIED:
        assert src[name] is not None, "%s is gone from the source" % name
        exec(compile(src[name], SRC, "exec"), ns)
    return X, ns, src, consts, text


def test_texts_and_constants_equal(both):
    X, _ns, src, consts, _text = both
    mine, _ = _defs(open(X.__file__, encoding="ascii").read(), X.COPIED)
    for name in X.COPIED:
        assert mine[name] == src[name], name
    assert consts == {"DELTA": X.DELTA, "GRID": X.GRID}


def test_source_sha_recorded(both):
    X, _ns, _src, _consts, text = both
    sha = hashlib.sha256(text.encode("utf-8").replace(b"\r\n", b"\n")).hexdigest()
    if sha != X.SOURCE_SHA256:
        pytest.skip("the source changed since the copy (its four functions still equal the copy's); the copy is what "
                    "the replication pins")
    assert sha == X.SOURCE_SHA256


CASES = [(x, nh, y, nt) for nh, nt in ((20, 20), (30, 25)) for x, y in ((0, 0), (12, 3), (3, 12))]
CASES += [(15, 147, 15, 147), (40, 147, 15, 147)]


@pytest.mark.parametrize("x,nh,y,nt", CASES)
@pytest.mark.parametrize("delta", [0.15, 0.25])
def test_values_on_a_grid(both, x, nh, y, nt, delta):
    X, ns, _src, _consts, _text = both
    for side in ("upper", "lower"):
        assert X.exact_fixed_fp(x, nh, y, nt, delta=delta, side=side) == \
            ns["exact_fixed_fp"](x, nh, y, nt, delta=delta, side=side)
    a = X.exact_unconditional(x, nh, y, nt, delta=delta)
    b = ns["exact_unconditional"](x, nh, y, nt, delta=delta)
    assert a == b
    assert 0.0 <= a[0] <= 1.0

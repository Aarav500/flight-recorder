import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""Shared paths for the FR-1b CPU tests. Run from the repo root:
    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -q -p no:cacheprovider experiments/fr1b_benign_degrade/tests

Run this folder in its own pytest call. FR-1's tests/conftest.py has the same module name, conftest, and both
folders' test files do `from conftest import ...` with different names. In one call the last conftest loaded holds
the name, so the other folder's files fail at collection with an ImportError, in either order. That's a name clash,
not a build break. Run FR-1's tests in a call of their own.

    ROOT  the repository
    FR1B  experiments/fr1b_benign_degrade/, this build
    FR1   experiments/fr1_lrspike/, FR-1's folder (its files are bound by SHA-256: read them, never write)

sys.path gets FR1B first, then FR1, then experiments/, so `import fr1b_job`, `import fr1_job`, `import screen_read`
and `import e1_event` all resolve. No module name is in two of those folders.
"""
import ast
from pathlib import Path

FR1B = Path(__file__).resolve().parents[1]
ROOT = FR1B.parents[1]
FR1 = ROOT / "experiments" / "fr1_lrspike"
for _p in (str(ROOT / "experiments"), str(FR1), str(FR1B)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def module_assign(path, name):
    """The value node of a module-level `name = ...` in a source file (parsed, never imported)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) == name:
            return n.value
    raise KeyError(name)


def module_literal(path, name):
    return ast.literal_eval(module_assign(path, name))

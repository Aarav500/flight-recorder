"""The static side-effect check of contract 9.3, run before e1b_primary is imported. ASCII only.

e1b_primary's module body may only define names and run its WINDOW_MIN check (true on 2026-12-18), and each module
it imports from the repository (with their parent packages, and the event module e1_event loads by path) may only do
the same: imports, definitions with known decorators, docstrings, assignments whose calls are on a fixed list (reads
of phase2_grid.json included, opened read-only), sys.path edits and `if __name__ == "__main__"` guards. Any other
top-level statement is a violation, so a change to those files fails this check until someone reads it.
"""
import ast
from pathlib import Path

SEARCH = ("experiments", "paper/analysis", "benchmark", "anticipatory", "")
SAFE_CALLS = {
    "Path", "Path(__file__).resolve", "str", "range", "tuple", "dict", "list", "re.compile", "_lf_sha",
    "hashlib.sha256", "hashlib.sha256(b'synthetic package').hexdigest", "CodeTask", "_p", "json.load", "open",
    "l.startswith", "_load", "('synthetic %s for the E1b self-test\\n' % rel).encode", "Path(__file__).resolve",
    "sys.path.insert", "RuntimeError",
}
DECORATORS = ("functools.lru_cache", "selftest_item(", "dataclass")
EXTRA = {"e1_event": ["experiments/event_candidates/sustained_drop_v2.py"]}


def find(root, mod):
    parts = mod.split(".")
    for base in SEARCH:
        b = Path(root) / base if base else Path(root)
        p = b.joinpath(*parts).with_suffix(".py")
        if p.is_file():
            return p
        p = b.joinpath(*parts) / "__init__.py"
        if p.is_file():
            return p
    return None


def _violations(tree, name):
    out = []
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bad = [ast.unparse(d) for d in n.decorator_list if not ast.unparse(d).startswith(DECORATORS)]
            if bad:
                out.append("%s:%d decorator %s" % (name, n.lineno, bad))
            continue
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant):
            continue
        if isinstance(n, ast.If):
            test = ast.unparse(n.test)
            if test in ("__name__ == '__main__'", 'str(REPO) not in sys.path'):
                continue
            if test == "WINDOW_MIN != P.WINDOW_MIN" and all(isinstance(b, ast.Raise) for b in n.body) and not n.orelse:
                continue
            out.append("%s:%d if %s" % (name, n.lineno, test[:80]))
            continue
        calls = [c for c in ast.walk(n) if isinstance(c, ast.Call)]
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.Expr)):
            bad = [ast.unparse(c.func) for c in calls if ast.unparse(c.func) not in SAFE_CALLS]
            bad += ["open with a mode" for c in calls if ast.unparse(c.func) == "open" and (len(c.args) != 1 or
                                                                                           c.keywords)]
            if isinstance(n, ast.Expr) and not calls:
                bad.append("bare expression")
            if bad:
                out.append("%s:%d %s" % (name, n.lineno, sorted(set(bad))))
            continue
        out.append("%s:%d %s" % (name, n.lineno, type(n).__name__))
    return out


def check(root, start="e1b_primary"):
    """-> (violations, {module: repo-relative path}) for start and its repository import closure."""
    root = Path(root)
    seen, todo, viol = {}, [start], []
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        p = find(root, m)
        seen[m] = p
        if p is None:
            continue
        parts = m.split(".")
        todo += [".".join(parts[:i]) for i in range(1, len(parts))]       # parent packages run first
        tree = ast.parse(p.read_text(encoding="utf-8"))
        viol += _violations(tree, p.relative_to(root).as_posix())
        for n in tree.body:
            if isinstance(n, ast.Import):
                todo += [a.name for a in n.names if find(root, a.name)]
            elif isinstance(n, ast.ImportFrom) and n.module:
                todo += [x for x in [n.module] + ["%s.%s" % (n.module, a.name) for a in n.names] if find(root, x)]
        for rel in EXTRA.get(m, []):
            q = root / rel
            viol += _violations(ast.parse(q.read_text(encoding="utf-8")), rel)
            seen["<path>" + rel] = q
    return viol, {k: v.relative_to(root).as_posix() for k, v in seen.items() if v is not None}


def assert_clean(root):
    viol, mods = check(root)
    if viol:
        raise AssertionError("e1b_primary's import closure has top-level side effects: %s" % viol)
    return mods

"""Contract 9.3: the static side-effect check of e1b_primary.py and its repository imports, before any import.
ASCII only."""
import ast

import static_check as S


def test_clone_closure_is_clean(clone):
    viol, mods = S.check(clone.root)
    assert viol == [], viol
    files = set(mods.values())
    assert {"experiments/e1b_primary.py", "experiments/e1_primary.py", "experiments/e1b_registry.py",
            "experiments/event_candidates/sustained_drop_v2.py", "flightrecorder/repro/twin_gate.py"} <= files, files


def test_planted_side_effects_are_found():
    bad = ("import subprocess\nsubprocess.run(['x'])\nX = open('f', 'w')\nfor i in range(3):\n    pass\n"
           "@other_decorator\ndef f():\n    pass\nif DEBUG:\n    f()\n")
    viol = S._violations(ast.parse(bad), "m.py")
    assert len(viol) == 5, viol
    ok = ("import re\nimport sys\nR = re.compile('a')\n'doc'\n\n\ndef f():\n    open('x', 'w')\n\n\n"
          "if __name__ == '__main__':\n    f()\n")
    assert S._violations(ast.parse(ok), "m.py") == []


def test_analyze_repl_imports_e1b_primary_without_running_it(clone):
    """analyze_repl names the five functions it may never call only in its docstring (and never runs e1b_primary as
    a script)."""
    src = clone.path("experiments/e1b_replication/analyze_repl.py").read_text(encoding="ascii")
    tree = ast.parse(src)
    called = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for name in ("analyze_b", "j3_addendum", "write_pins_b", "verify_pins_b", "_cli"):
        assert "B.%s" % name not in called
    assert "runpy" not in src and "run_path" not in src and "run_module" not in src

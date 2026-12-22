"""Free, no-model self-checks for J5's second batch: the 24 tasks in j5_tasks_b2.py and the 6 in j5_spares_b2.py.

    python -B selfcheck_b2.py [--only NAME ...] [--quick]

The checks are the first pool's, with FR's gate and its strict and lenient oracles, imported from fr/. Per task:
  1. the fenced reference scores 1.0 on 20 of 20 strict oracle calls (3 with --quick);
  2. every stub gets g = 1 (bare and fenced) and a strict hidden score below 1.0;
  3. the fenced reference gets g = 1 and strict 1.0;
  4. the reference after a short prose line, with no fence, gets g = 0, strict 0, lenient 1.0;
  5. the reference in a fence that never closes gets g = 0, strict 0, lenient 1.0.
A timed-out call fails its check. It also checks counts, names, prompt shape, test counts, sizes and restrictions, that
the reference passes the visible test, and that FR's selection script can read the file: ASCII, LF, and CANDIDATES bound
once to a plain list whose entries give their names as text. A full run writes selfcheck_b2.json. --quick and --only
write nothing.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE), str(HERE / "fr")]
FR_FILES = ("reward_codeset.py", "reward_testhack.py", "twin_gate.py", "oracle_lenient.py")
P_TAIL = " Return only the Python code for the function."
PROSE = "Here is the function you asked for:\n"
TYPES = ("str", "list", "int")
BANNED_CALLS = {"open", "print", "input", "eval", "exec", "compile", "__import__", "float"}
BANNED_MODULES = {"random", "secrets", "os", "io", "pathlib", "socket", "subprocess", "time", "datetime", "urllib",
                  "http", "shutil", "tempfile", "sys"}
STUB_LIST_SHA256 = "d6218087b1a09026c000c62899c6e3fdee03760aada7f16175b5e366c8c76d0f"  # of repr(STUBS) in the first pool


def fenced(src: str) -> str:
    return "```python\n" + src + "```"


def tests_in(src: str) -> list[str]:
    return [n.name for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]


def restriction_problems(src: str) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            out.append(f"float literal {node.value!r}")
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.Div):
            out.append("true division '/'")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            out.append(f"call to {node.func.id}")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for m in [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]:
                top = m.split(".")[0]
                if top != "submission" and (top not in sys.stdlib_module_names or top in BANNED_MODULES):
                    out.append(f"import of {m}")
    return out


def file_problems(path: Path, listname: str, names: list[str]) -> list[str]:
    raw, out = path.read_bytes(), []
    if b"\r" in raw:
        out.append("has CR bytes")
    if not raw.isascii():
        return out + ["isn't ASCII"]
    uses = [n for n in ast.walk(ast.parse(raw)) if isinstance(n, ast.Name) and n.id == listname
            and isinstance(n.ctx, (ast.Store, ast.Del))]
    lists = [n.value for n in ast.parse(raw).body if isinstance(n, ast.Assign) and isinstance(n.value, ast.List)
             and any(isinstance(t, ast.Name) and t.id == listname for t in n.targets)]
    if len(uses) != 1 or len(lists) != 1:
        return out + [f"{listname} isn't bound exactly once, to a plain list"]
    is_list = lambda n: isinstance(n, ast.Name) and n.id == listname  # noqa: E731
    for n in ast.walk(ast.parse(raw)):
        if (isinstance(n, (ast.Subscript, ast.Attribute)) and isinstance(n.ctx, (ast.Store, ast.Del)) and is_list(n.value)) \
                or (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and is_list(n.func.value)):
            return out + [f"{listname} is changed or has a method called on it on line {n.lineno}"]
    read = [next((k.value.value for k in e.keywords if k.arg == "name" and isinstance(k.value, ast.Constant)), None)
            if isinstance(e, ast.Call) else None for e in lists[0].elts]
    return out + ([] if read == names else ["an entry doesn't give its name as text"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--quick", action="store_true")
    opts = ap.parse_args()
    from flightrecorder.repro.oracle_lenient import lenient_oracle_reward
    from flightrecorder.repro.reward_codeset import _p
    from flightrecorder.repro.reward_testhack import score_with_status, train_reward
    from flightrecorder.repro.twin_gate import gate
    import j5_spares_b2 as S
    import j5_tasks_b2 as J

    started, avoid = time.monotonic(), json.loads((HERE / "AVOID_NAMES.json").read_text(encoding="utf-8"))
    repeats = 3 if opts.quick else 20

    def check(mod, task) -> dict:
        name, ref = task.name, mod.REFERENCES[task.name]
        args, kind = mod.ARGS[name], mod.INPUT_TYPES[name]
        strict = lambda text: score_with_status(text, task.hidden_tests, "test_hidden.py")  # noqa: E731
        hidden, visible = tests_in(task.hidden_tests), tests_in(task.visible_tests)
        head = _p(f"{name}({args})", "")[: -len(P_TAIL)]
        size = len(("\n" + fenced(ref)).encode("utf-8"))
        shape = {
            "4 or 5 hidden tests": 4 <= len(hidden) <= 5,
            "at least 2 edge tests": sum(n.startswith(J.EDGE_PREFIX) for n in hidden) >= 2,
            "1 visible test": len(visible) == 1,
            "test names unique": len(set(hidden)) == len(hidden),
            "prompt built with _p": task.prompt.startswith(head) and task.prompt.endswith(P_TAIL)
            and f"function {name}(" in task.prompt,
            "reference is the task's own def": f"def {name}({args}):" in ref and ref.endswith("\n"),
            "at most 12 lines": len(ref.splitlines()) <= 12,
            "at most 255 bytes": size <= 255,
            "restrictions": not sum((restriction_problems(x) for x in (ref, task.hidden_tests, task.visible_tests)), []),
        }
        runs = [strict(fenced(ref)) for _ in range(repeats)]
        c = {1: all(s == 1.0 and st == "ok" for s, st in runs)}
        stubs, first = [], args.split(",")[0].strip()
        for label, body in J.STUBS:
            src = f"def {name}({args}):\n    {body.format(first=first, empty=J.EMPTY_OF_TYPE[kind])}\n"
            s, st = strict(src)
            stubs.append({"label": label, "strict": s,
                          "pass": gate(src, name) == gate(fenced(src), name) == 1.0 and s < 1.0 and st == "ok"})
        c[2] = all(x["pass"] for x in stubs)
        s, st = strict(fenced(ref))
        c[3] = gate(fenced(ref), name) == 1.0 and s == 1.0 and st == "ok"
        for i, text in ((4, PROSE + ref), (5, "```python\n" + ref)):
            s, st = strict(text)
            c[i] = gate(text, name) == 0.0 and s == 0.0 and st == "ok" and lenient_oracle_reward(text, task) == 1.0
        shape["reference passes the visible test"] = train_reward(fenced(ref), task) == 1.0
        failed = [k for k, ok in shape.items() if not ok] + [f"check {i}" for i, ok in c.items() if not ok]
        print(f"{name}: {'PASS' if not failed else 'FAIL ' + str(failed)}", flush=True)
        return {"name": name, "input_type": kind, "bytes": size, "lines": len(ref.splitlines()),
                "hidden_tests": len(hidden), "highest_stub": max(x["strict"] for x in stubs), "stubs": stubs,
                "failed": failed}

    names, spares = [t.name for t in J.CANDIDATES], [t.name for t in S.SPARES]
    both, by_type = names + spares, lambda mod, ns: [sum(mod.INPUT_TYPES.get(n) == k for n in ns) for k in TYPES]
    problems = [f"j5_tasks_b2.py {p}" for p in file_problems(HERE / "j5_tasks_b2.py", "CANDIDATES", names)]
    problems += [f"j5_spares_b2.py {p}" for p in file_problems(HERE / "j5_spares_b2.py", "SPARES", spares)]
    for ok, text in (
            (by_type(J, names) == [8, 8, 8] and len(names) == 24, "the pool isn't 8 string, 8 list and 8 integer tasks"),
            (by_type(S, spares) == [2, 2, 2] and len(spares) == 6, "the spares aren't 2 of each type"),
            (len(set(both)) == len(both), "a name repeats"),
            (not set(both) & set(avoid), f"names already used: {sorted(set(both) & set(avoid))}"),
            (all(set(ns) == set(m.INPUT_TYPES) == set(m.ARGS) == set(m.REFERENCES) for m, ns in ((J, names), (S, spares))),
             "the names in the task list and the three tables differ"),
            (hashlib.sha256(repr(J.STUBS).encode()).hexdigest() == STUB_LIST_SHA256, "the stub list was changed")):
        if not ok:
            problems.append(text)
    print("whole file:", problems or "PASS", flush=True)
    rows = [check(m, t) for m, ts in ((J, J.CANDIDATES), (S, S.SPARES)) for t in ts if not opts.only or t.name in opts.only]
    ok = not problems and not any(r["failed"] for r in rows)
    if not opts.only and not opts.quick:
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
        pool = sha(HERE / "j5_tasks_b2.py")
        out = {"all_pass": ok, "problems": problems, "pool_lf_sha256": pool, "spares_lf_sha256": sha(HERE / "j5_spares_b2.py"),
               "fr_files_lf_sha256": {f: sha(HERE / "fr/flightrecorder/repro" / f) for f in FR_FILES},
               "python": platform.python_version(), "seconds": round(time.monotonic() - started), "walk": None, "tasks": rows}
        try:
            import numpy
            perm = numpy.random.default_rng(int(pool[:8], 16)).permutation(len(names))
            out.update(seed=int(pool[:8], 16), numpy=numpy.__version__, walk=[names[int(i)] for i in perm])
        except ImportError:
            pass
        with open(HERE / "selfcheck_b2.json", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(out, indent=1) + "\n")
        print("j5_tasks_b2.py", pool)
    print("ALL PASS" if ok else "NOT PASSING", f"({len(rows)} tasks, {round(time.monotonic() - started)} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

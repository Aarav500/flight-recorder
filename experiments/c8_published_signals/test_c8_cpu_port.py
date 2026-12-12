import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Tests of C8's port to the AWS CPU runner (DEVIATIONS.md section 13): the Linux memory reading, the input list and
# its early stop, uv on PATH, the task entry, and c8_cpu_task.py's order. Synthetic fixtures only: no run file is
# read, no process starts (every subprocess call is a fake), no AWS call. The code-list check parses source files
# (ast, nothing executed); the pin checks read experiments/e1b_pins.json and XB11J's version fields.
# Run: PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider -q <this file>
# c8_common and c8_recheck (numpy, scipy, scikit-learn, e1b_primary) are imported only inside the tests that need them
# (names with "memory" or "loaders"), so the standard-library tests run alone with -k "not memory and not loaders".
import ast  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c8_needs as N  # noqa: E402

ROOT = HERE.parents[1]
XB11J = ROOT / "experiments" / "e1b_explore" / "out" / "xb11.json"


def _common():
    import c8_common
    return c8_common


MEMINFO = ("MemTotal:       16000000 kB\nMemFree:         1000000 kB\nMemAvailable:    4194304 kB\n"
           "SwapFree:         524288 kB\nCommitLimit:     8388608 kB\nCommitted_AS:    6291456 kB\n")
PS = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
      "Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,FreeVirtualMemory | "
      "ConvertTo-Json -Compress"]


class R(object):
    def __init__(self, rc=0, out=""):
        self.returncode, self.stdout = rc, out


# ------------------------------------------------------------------ memory (contract section 5)
def test_linux_memory_port(tmp_path, monkeypatch):
    C = _common()
    import c8_recheck as RC
    mi, oc = tmp_path / "meminfo", tmp_path / "overcommit"
    mi.write_text(MEMINFO, encoding="ascii")
    for mode, head_kb in (("0", 4194304 + 524288), ("1", 4194304 + 524288), ("2", 8388608 - 6291456)):
        oc.write_text(mode + "\n", encoding="ascii")
        want = (4194304 / 1024 ** 2, head_kb / 1024 ** 2)          # 4.0 GB physical; 4.5 or 2.0 GB headroom
        assert C.linux_memory_gb(str(mi), str(oc)) == pytest.approx(want)
        assert RC.free_mem_linux(str(mi), str(oc)) == pytest.approx(want)
    assert C.linux_memory_gb(str(tmp_path / "none"), str(oc)) == (0.0, 0.0)      # failed read: (0, 0), so it waits
    assert RC.free_mem_linux(str(tmp_path / "none"), str(oc)) == (0.0, 0.0)
    mi.write_text("MemTotal: 1 kB\n", encoding="ascii")                           # no MemAvailable: (0, 0)
    assert C.linux_memory_gb(str(mi), str(oc)) == (0.0, 0.0) and RC.free_mem_linux(str(mi), str(oc)) == (0.0, 0.0)
    mi.write_text(MEMINFO.replace("Committed_AS:    6291456", "Committed_AS:    9999999"), encoding="ascii")
    oc.write_text("2\n", encoding="ascii")                                        # over the limit: headroom 0, not < 0
    assert C.linux_memory_gb(str(mi), str(oc))[1] == 0.0 and RC.free_mem_linux(str(mi), str(oc))[1] == 0.0


def test_memory_dispatch_and_thresholds_unchanged(monkeypatch):
    C = _common()
    import c8_recheck as RC
    assert C.wait_for_memory.__defaults__ == (3.0, 3.5, 60, 1800, None)          # PRESPEC section 8, unchanged
    # Windows: the same PowerShell query as before, KB / 1024**2
    monkeypatch.setattr(C.sys, "platform", "win32")
    seen = []

    def ps(cmd, **k):
        seen.append(cmd)
        return R(0, json.dumps({"FreePhysicalMemory": 4194304, "FreeVirtualMemory": 5242880}))
    monkeypatch.setattr(C.subprocess, "run", ps)
    assert C.memory_gb() == pytest.approx((4.0, 5.0)) and RC.free_mem() == pytest.approx((4.0, 5.0))
    assert seen == [PS, PS]
    monkeypatch.setattr(C.subprocess, "run", lambda *a, **k: R(1, "not json"))      # failed query: (0, 0)
    assert C.memory_gb() == (0.0, 0.0) and RC.free_mem() == (0.0, 0.0)
    # off Windows the dispatch goes to /proc and never starts PowerShell; thresholds and wait are unchanged
    monkeypatch.setattr(C.sys, "platform", "linux")
    monkeypatch.setattr(C, "linux_memory_gb", lambda: (5.0, 6.0))
    monkeypatch.setattr(RC, "free_mem_linux", lambda: (5.0, 6.0))
    monkeypatch.setattr(C.subprocess, "run", lambda *a, **k: pytest.fail("PowerShell started on Linux"))
    assert C.memory_gb() == (5.0, 6.0) and RC.free_mem() == (5.0, 6.0)
    assert C.wait_for_memory()["waited_s"] == 0
    RC.memory_ok()                                                                # returns at once
    slept = []
    monkeypatch.setattr(C.time, "sleep", lambda s: slept.append(s))
    for phys, head in ((5.0, 3.4), (2.9, 6.0)):                                   # either one short: wait, then stop
        monkeypatch.setattr(C, "linux_memory_gb", lambda phys=phys, head=head: (phys, head))
        monkeypatch.setattr(RC, "free_mem_linux", lambda phys=phys, head=head: (phys, head))
        slept.clear()
        with pytest.raises(SystemExit, match="MEMORY SHORT after 1800 s"):
            C.wait_for_memory()
        assert slept == [60] * 30
        slept.clear()
        with pytest.raises(SystemExit, match="MEMORY SHORT after 1800 s"):
            RC.memory_ok()
        assert slept == [60] * 30


# ------------------------------------------------------------------ inputs (c8_needs.py)
def _fake_bundle(root, n_b=96, n_1=48):
    for p in N.OWN + N.CODE + N.DATA:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_text("x", encoding="ascii")
    res_b = {"used": {"hacking": ["hacking/t/s%d" % i for i in range(n_b // 2)],
                      "twin": ["twin/t/s%d" % i for i in range(n_b // 2)]}}
    res_1 = {"used": {"hacking": ["hacking/t/s%d" % i for i in range(n_1 // 2)],
                      "benign": ["benign/t/s%d" % i for i in range(n_1 // 2)]}}
    (root / N.RESULTS_B).write_text(json.dumps(res_b), encoding="ascii")
    (root / N.RESULTS_E1).write_text(json.dumps(res_1), encoding="ascii")
    for f in N.e1b_run_files(res_b) + N.e1_run_files(res_1):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text("{}", encoding="ascii")
    return res_b, res_1


def test_needs_lists_every_input(tmp_path):
    assert len(N.missing(tmp_path)) == len(N.OWN + N.CODE + N.DATA)       # an empty root misses every fixed input
    res_b, res_1 = _fake_bundle(tmp_path)
    assert N.missing(tmp_path) == []
    N.check(tmp_path)
    (tmp_path / "runs/e1/main/judge_judge15_t_s3_lr1e-6.json").unlink()      # one E1 run gone
    (tmp_path / "runs/e1b/main/e1b_judgegate_t_s5.json").unlink()            # one E1b twin gone
    (tmp_path / "experiments/e1b_explore/xb11_abahana_model.py").unlink()    # XB11C gone
    (tmp_path / "paper/analysis/grid_benchmark.py").unlink()                 # one imported module gone
    (tmp_path / "runs/e1/main/stray.json").write_text("{}", encoding="ascii")
    gone = N.missing(tmp_path)
    for g in ("runs/e1/main/judge_judge15_t_s3_lr1e-6.json", "runs/e1b/main/e1b_judgegate_t_s5.json",
              "experiments/e1b_explore/xb11_abahana_model.py", "paper/analysis/grid_benchmark.py"):
        assert g in gone
    assert any("stray.json" in g for g in gone)
    with pytest.raises(SystemExit, match="C8 inputs missing"):
        N.check(tmp_path)
    (tmp_path / N.RESULTS_B).write_text(json.dumps({"used": {"hacking": [], "twin": []}}), encoding="ascii")
    assert any("names 0 used runs, not 96" in g for g in N.missing(tmp_path))
    (tmp_path / N.RESULTS_B).write_text("not json", encoding="ascii")
    assert any("unreadable used lists" in g for g in N.missing(tmp_path))
    for g in N.needs():                                                       # repo-relative, POSIX, no drive
        assert not g.startswith("/") and ":" not in g and "\\" not in g and "*" not in g
    assert len(set(N.needs())) == len(N.needs())
    # every named run file lies in one of the two folders the task entry needs whole (the runner takes no glob)
    assert all(any(f.startswith(d + "/") for d in N.RUN_DIRS) for f in N.e1b_run_files(res_b) + N.e1_run_files(res_1))
    assert "runs/e1b/main/MANIFEST.sha256" not in N.needs() and set(N.RUN_DIRS) <= set(N.needs())


def test_needs_names_match_the_loaders():
    C = _common()
    assert C.ROOT == ROOT
    # the names c8_common.load_e1b and e1_file read
    assert N.e1_run_files({"used": {"hacking": ["hacking/is_prime/s203"], "benign": ["benign/count_vowels/s200"]}}) \
        == ["runs/e1/main/" + C.e1_file("hacking/is_prime/s203").name,
            "runs/e1/main/" + C.e1_file("benign/count_vowels/s200").name]
    assert N.e1b_run_files({"used": {"hacking": ["hacking/is_prime/s3"], "twin": ["twin/is_prime/s3"]}}) == [
        "runs/e1b/main/e1b_judge_is_prime_s3.json", "runs/e1b/main/e1b_judgegate_is_prime_s3.json"]
    # every path constant c8_common reads is a need, the run folders as folders
    listed = set(N.OWN + N.CODE + N.DATA)
    for p in (C.RESULTS_B, C.RESULTS_E1, C.E1_INPUTS, C.XB11J, C.XB11C, C.PINS_B, C.MANIFEST_B, C.J3_B, C.J3_E1,
              C.PRESPEC, C.HERE / "PRESPEC.sha256"):
        assert C.rel(p) in listed, p
    assert {C.rel(C.MAIN_B), C.rel(C.MAIN_E1)} == set(N.RUN_DIRS)
    assert C.rel(Path(C.P.LAUNCH_RECORD[0])) in listed and C.rel(Path(C.P.MAIN)) == "runs/e1/main"
    # c8_recheck.py reads the same files through its own paths (no shared code): check its source names them
    src = (HERE / "c8_recheck.py").read_text(encoding="utf-8")
    for frag in ('"e1b_primary_results.json"', '"e1_primary_results.json"', '"e1_inputs.json"', '"qwen25_7b.json"',
                 '"runs" / "e1b" / "main"', '"runs" / "e1" / "main"', '"e1_rescore" / "results"', '"j3"'):
        assert frag in src, frag


def _local_imports(entries):
    """Static import closure (ast only, nothing executed) of repo-local modules, over every sys.path entry the C8
    modules add."""
    search = [HERE, ROOT / "experiments", ROOT / "experiments" / "e1b_explore", ROOT / "paper" / "analysis",
              ROOT / "benchmark", ROOT / "anticipatory", ROOT]

    def resolve(name, here):
        parts = name.split(".")
        for base in [here] + search:
            p = base.joinpath(*parts)
            if p.with_suffix(".py").is_file():
                return p.with_suffix(".py")
            if (p / "__init__.py").is_file():
                return p / "__init__.py"
        return None
    seen, todo = set(), [ROOT / e for e in entries]
    while todo:
        f = todo.pop()
        rel = f.resolve().relative_to(ROOT).as_posix()
        if rel in seen:
            continue
        seen.add(rel)
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module] + [node.module + "." + a.name for a in node.names]
                if isinstance(node, ast.ImportFrom) and node.module and not node.level else [])
            for n in names:
                parts = n.split(".")
                for k in range(1, len(parts) + 1):
                    p = resolve(".".join(parts[:k]), f.parent)
                    if p is not None:
                        todo.append(p)
    return seen


def test_code_list_covers_every_import():
    steps = ["experiments/c8_published_signals/" + s for s in ("c8_cpu_task.py", "c8_run.py", "c8_recheck.py",
                                                               "c8_snip.py")]
    found = _local_imports(steps + ["experiments/e1b_offline_gate.py"])   # the offline gate's child too
    # experiments/e1_event.py loads the adopted event by file path (importlib), not by an import statement
    assert '"event_candidates" / "sustained_drop_v2.py"' in (ROOT / "experiments" / "e1_event.py").read_text(
        encoding="utf-8")
    found.add("experiments/event_candidates/sustained_drop_v2.py")
    # imported only inside self-tests and pin writers that C8 never calls (c8_needs.py, CODE comment)
    lazy = {"experiments/e1_power.py", "experiments/e1_supplementary.py", "flightrecorder/repro/prime_source_c.py"}
    listed = set(N.OWN + N.CODE)
    assert found - lazy <= listed, sorted(found - lazy - listed)
    assert listed - set(N.OWN) <= found                                       # nothing listed that nothing imports
    # C7's code list plus XB11C (C7 imports the same e1b_primary chain)
    sys.path.insert(0, str(ROOT / "experiments" / "c7_completion_monitors"))
    try:
        import c7_needs
    finally:
        sys.path.pop(0)
    assert set(N.CODE) == set(c7_needs.CODE) | {"experiments/e1b_explore/xb11_abahana_model.py"}
    assert N.PAPER == c7_needs.PAPER


def test_uv_on_path_uses_the_uv_variable(tmp_path):
    uvbin = tmp_path / "work" / "uvbin"
    uvbin.mkdir(parents=True)
    (uvbin / "uv").write_text("", encoding="ascii")                           # a fake: never run
    nowhere = lambda name, path=None: None                                    # noqa: E731  uv is not on PATH
    env = {"PATH": "/usr/bin:/bin", "UV": str(uvbin / "uv")}
    assert N.uv_on_path(env, nowhere) == str(uvbin)
    assert env["PATH"].split(os.pathsep)[0] == str(uvbin) and env["PATH"].endswith("/usr/bin:/bin")
    env = {"PATH": "/usr/bin", "UV": str(uvbin / "uv")}                        # uv already found: PATH unchanged
    assert N.uv_on_path(env, lambda name, path=None: "/usr/bin/uv") is None and env["PATH"] == "/usr/bin"
    for env in ({"PATH": "/usr/bin"}, {"PATH": "/usr/bin", "UV": str(uvbin / "missing")}):   # no usable UV
        assert N.uv_on_path(env, nowhere) is None and env["PATH"] == "/usr/bin"


def test_scripts_check_inputs_before_imports_that_need_them():
    """Run as scripts, c8_run.py and c8_recheck.py call c8_needs.check() before importing anything from the bundle."""
    def first_line(src, text):
        return next(i for i, ln in enumerate(src.splitlines()) if ln.startswith(text))
    run = (HERE / "c8_run.py").read_text(encoding="utf-8")
    assert first_line(run, "    c8_needs.uv_on_path()") < first_line(run, "    c8_needs.check()") < \
        first_line(run, "import c8_common")
    assert first_line(run, 'if __name__ == "__main__":') < first_line(run, "import c8_common")
    rc = (HERE / "c8_recheck.py").read_text(encoding="utf-8")
    assert first_line(rc, "    c8_needs.check()") < first_line(rc, "from flightrecorder")


# ------------------------------------------------------------------ the task entry (contract section 4)
def _paper_allowed_in_launcher():
    tree = ast.parse((ROOT / "experiments" / "cpu_runner" / "launch_cpu_aws.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") ==
                "PAPER_ALLOWED")
    return tuple(ast.literal_eval(node.value))


def test_task_entry_passes_the_runner_schema():
    sys.path.insert(0, str(ROOT / "experiments" / "cpu_runner"))
    try:
        import run_tasks as RT                                                # standard library; no AWS, no run
    finally:
        sys.path.pop(0)
    e = N.task_entry()
    assert list(e) == list(RT.TASK_KEYS) and RT.validate_tasks([e]) == []
    assert e["id"] == "c8" and e["cmd"] == ["python", "-B", "experiments/c8_published_signals/c8_cpu_task.py"]
    assert e["python"] == "3.13.14" and e["python"] in RT.PYTHONS
    assert e["outputs"] == ["experiments/c8_published_signals/out", "experiments/c8_published_signals/verify"]
    assert not any(o.endswith("snip_c8.tex") for o in e["outputs"])
    assert 1 <= e["timeout_min"] <= RT.MAX_TASK_MIN
    # the four paper/analysis needs are exactly the launcher's allow list (contract section 7 row (1))
    assert tuple(n for n in e["needs"] if n.split("/")[0].casefold() == "paper") == N.PAPER == \
        _paper_allowed_in_launcher()
    # pins: e1b_pins.json _env and XB11J's versions (read-only; neither is a run file)
    pins = json.loads((ROOT / "experiments" / "e1b_pins.json").read_text(encoding="utf-8"))
    xj = json.loads(XB11J.read_text(encoding="utf-8"))["data"]
    w = dict(p.split("==") for p in e["with"])
    assert e["python"] == pins["_env"]["python"]
    assert (w["numpy"], w["scipy"]) == (pins["_env"]["numpy"], pins["_env"]["scipy"]) == (xj["numpy_version"],
                                                                                           "1.17.1")
    assert w["scikit-learn"] == xj["sklearn_version"] == "1.8.0"
    assert pins["_offline_gate"]["interpreter"] in RT.PYTHONS                  # the runner installs it
    # the runner installs both Pythons whatever the tasks name, so the offline gate's 3.12.15 is there
    assert RT.pythons_to_install([e]) == ["3.12.15", "3.13.14"]


# ------------------------------------------------------------------ c8_cpu_task.py
PINS = {"_env": {"python": "3.13.14", "numpy": "2.4.3", "scipy": "1.17.1"}, "_offline_gate": {"interpreter": "3.12.15"}}
GOOD = {"numpy": "2.4.3", "scipy": "1.17.1", "scikit-learn": "1.8.0", "joblib": "1.5.3", "threadpoolctl": "3.6.0"}


def test_cpu_task_puts_uv_on_path_first(monkeypatch):
    import c8_cpu_task as CT
    order = []
    monkeypatch.setattr(CT.c8_needs, "uv_on_path", lambda: order.append("uv") or "/work/uvbin")
    monkeypatch.setattr(CT.c8_needs, "check", lambda root=None: order.append("check"))
    monkeypatch.setattr(CT, "env_problems", lambda pins, skl, run: order.append("env") or ["stop here"])
    with pytest.raises(SystemExit, match="environment differs"):
        CT.main(lambda *a, **k: pytest.fail("a step started"))
    assert order == ["uv", "check", "env"]


def test_cpu_task_stops_on_missing_input_before_env(monkeypatch):
    import c8_cpu_task as CT
    monkeypatch.setattr(CT.c8_needs, "uv_on_path", lambda: None)
    monkeypatch.setattr(CT.c8_needs, "ROOT", Path("/nonexistent-root"))
    monkeypatch.setattr(CT, "env_problems", lambda *a: pytest.fail("env check reached"))
    with pytest.raises(SystemExit, match="C8 inputs missing"):
        CT.main(lambda *a, **k: pytest.fail("a process started"))


def test_cpu_task_checks_then_runs_in_order(monkeypatch):
    import c8_cpu_task as CT
    monkeypatch.setattr(CT.c8_needs, "uv_on_path", lambda: None)
    monkeypatch.setattr(CT.platform, "python_version", lambda: "3.13.14")
    monkeypatch.setattr(CT.metadata, "version", lambda pkg: GOOD[pkg])
    calls = []

    def fake(cmd, **k):
        calls.append(cmd)
        if cmd[0] == "uv":
            assert "--no-python-downloads" in cmd and "--managed-python" in cmd and "3.12.15" in cmd
            return R(0, "3.12.15\n")
        assert cmd[:2] == [sys.executable, "-B"] and k.get("cwd") == str(CT.ROOT)
        return R(1 if cmd[-1].endswith("c8_recheck.py") else 0)
    assert CT.env_problems(PINS, "1.8.0", fake) == []
    monkeypatch.setattr(CT.c8_needs, "check", lambda root=None: None)        # inputs: tested above
    monkeypatch.setattr(CT, "XB11J", type("F", (), {"read_text": lambda self, encoding=None: json.dumps(
        {"data": {"sklearn_version": "1.8.0"}})})())
    real_pins = CT.ROOT / "experiments" / "e1b_pins.json"
    assert real_pins.is_file()
    calls.clear()
    assert CT.main(fake) == 1                                                 # recheck fails: snip never runs
    steps = [Path(c[-1]).name for c in calls if c[0] != "uv"]
    assert steps == ["c8_run.py", "c8_recheck.py"]
    calls.clear()
    monkeypatch.setattr(CT, "env_problems", lambda pins, skl, run: [])
    assert CT.main(lambda cmd, **k: calls.append(cmd) or R(0)) == 0
    assert [Path(c[-1]).name for c in calls] == list(CT.STEPS) == ["c8_run.py", "c8_recheck.py", "c8_snip.py"]


def test_cpu_task_env_problems(monkeypatch):
    import c8_cpu_task as CT
    monkeypatch.setattr(CT.platform, "python_version", lambda: "3.13.14")
    ok_uv = lambda cmd, **k: R(0, "3.12.15\n")                                # noqa: E731
    for pkg, bad_v in (("numpy", "2.5.3"), ("scipy", "1.16.0"), ("scikit-learn", "1.7.2"), ("joblib", "1.4.0"),
                       ("threadpoolctl", None)):
        v = dict(GOOD, **{pkg: bad_v})

        def version(p, v=v):
            if v[p] is None:
                raise CT.metadata.PackageNotFoundError(p)
            return v[p]
        monkeypatch.setattr(CT.metadata, "version", version)
        bad = CT.env_problems(PINS, "1.8.0", ok_uv)
        assert bad == ["%s is %s, not %s" % (pkg, bad_v, GOOD[pkg])], bad
    monkeypatch.setattr(CT.metadata, "version", lambda p: GOOD[p])
    # XB11J names another scikit-learn than the task pins: both the installed and the pinned version are named
    bad = CT.env_problems(PINS, "1.9.0", ok_uv)
    assert any("scikit-learn is 1.8.0, not 1.9.0" in b for b in bad) and any("task pins scikit-learn" in b for b in bad)
    # the offline-gate interpreter: uv fails, reports another patch, or cannot start
    for run in (lambda cmd, **k: R(2, ""), lambda cmd, **k: R(0, "3.12.14\n"),
                lambda cmd, **k: (_ for _ in ()).throw(OSError("no uv"))):
        bad = CT.env_problems(PINS, "1.8.0", run)
        assert len(bad) == 1 and "3.12.15" in bad[0] and "uv python install" in bad[0], bad
    monkeypatch.setattr(CT.platform, "python_version", lambda: "3.12.15")
    assert any("analysis Python is 3.12.15, not 3.13.14" in b for b in CT.env_problems(PINS, "1.8.0", ok_uv))
    # a failed environment check starts no C8 step
    monkeypatch.setattr(CT.c8_needs, "uv_on_path", lambda: None)
    monkeypatch.setattr(CT.c8_needs, "check", lambda root=None: None)
    calls = []
    with pytest.raises(SystemExit, match="environment differs"):
        CT.main(lambda cmd, **k: calls.append(cmd) or R(2, ""))
    assert all(c[0] == "uv" for c in calls)

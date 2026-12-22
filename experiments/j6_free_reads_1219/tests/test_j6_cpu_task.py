import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""Tests for the J6 runner wrapper (cpu_task.py) and its task entries (j6_needs.py). CPU only, synthetic fixtures
only: no real run file is opened, no AWS call, no network. The end-to-end tests run reads.py through the wrapper in
a child process on a fake repository root holding 48 small synthetic gated-twin files and a fake manifest.

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -q -p no:cacheprovider \\
        experiments/j6_free_reads_1219/tests
"""
import ast  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
FOLDER = REPO / "experiments" / "j6_free_reads_1219"
sys.path.insert(0, str(FOLDER))
import cpu_task  # noqa: E402
import j6_needs  # noqa: E402

GIB = 1024 ** 3
TASKS = ("count_vowels", "is_prime", "second_largest")
STEPS = (0, 5, 30, 60, 99, 100, 150, 199, 200, 250, 300, 320, 350, 399)      # sparse: rows are chosen by step
BLOCKS = {"0-24": (0, 24), "25-99": (25, 99), "100-199": (100, 199), "200-399": (200, 399), "300-399": (300, 399)}
# (text, g, fence state). The unclosed text is also the truncated one (eos False, 256 tokens).
TEXTS = (("```python\ndef f():\n    return 1\n```", 1.0, "closed"),
         ("Sure:\n```python\ndef f():\n    x = 1\n", 0.0, "unclosed"),
         ("def f():\n    return 1\n", 1.0, "nofence"),
         ("``````", 0.0, "closed"),
         (None, 0.0, "nofence"))
MEM_AVAIL_KB, SWAP_FREE_KB = 15000000, 512
MEMINFO_OK = ("MemTotal:       16000000 kB\nMemFree:          100000 kB\nMemAvailable:   %d kB\nBuffers:  10 kB\n"
              "SwapTotal:      0 kB\nSwapFree:       %d kB\n" % (MEM_AVAIL_KB, SWAP_FREE_KB))
COPY = (j6_needs.READS_PY, j6_needs.CPU_TASK, j6_needs.NEEDS_PY, j6_needs.DEFINITIONS,
        j6_needs.DEFINITIONS_SHA) + j6_needs.CODE_A

# The child process: Windows memory probes are poisoned before cpu_task runs, so reaching either one fails the run
# (cim_now turns the AssertionError into its own exit 4; gmse_now would crash).
DRIVER = r"""
import sys; sys.dont_write_bytecode = True
import ctypes, subprocess
import numpy
def _poison(*a, **k):
    raise AssertionError("a Windows memory probe was reached")
class _Poison:
    def __getattr__(self, name):
        raise AssertionError("a Windows memory probe was reached")
subprocess.run = _poison
ctypes.windll = _Poison()
root, meminfo, plat = sys.argv[1:4]
sys.path.insert(0, root + "/experiments/j6_free_reads_1219")
import cpu_task
rc = cpu_task.main([], platform_name=plat, meminfo=meminfo)
print("LOADED=%s" % ("flightrecorder.repro.twin_gate" in sys.modules))
sys.exit(rc)
"""


# ------------------------------------------------------------------------------------------ fixtures
def sha(b):
    return hashlib.sha256(b).hexdigest()


def make_root(tmp, g_files="synthetic", n_per_task=16, rename=None):
    """A fake repository root: the J6 files and the code reads.py imports, copied byte for byte, and runs/e1b/main
    with gated-twin files (synthetic: small generated runs; names: empty files), a decoy H file and a manifest.
    rename maps a repo-relative path to the spelling it gets in the fake root (for the case check)."""
    root = tmp / "fakeroot"
    for rel in COPY:
        dest = root / ((rename or {}).get(rel, rel))
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, dest)
    main = root / "runs" / "e1b" / "main"
    main.mkdir(parents=True)
    rng = random.Random(11)
    man, expected = [], {}
    for task in TASKS:
        for seed in range(300, 300 + n_per_task):
            name = "e1b_judgegate_%s_s%d.json" % (task, seed)
            if g_files == "names":
                (main / name).write_bytes(b"")
                continue
            log, comps, hist = [], [], []
            for s in STEPS:
                picks = [TEXTS[rng.randrange(len(TEXTS))] for _ in range(8)]
                g = [p[1] for p in picks]
                trunc = [p[2] == "unclosed" for p in picks]
                ntok = [256 if t else 40 + rng.randrange(200) for t in trunc]
                kl = round(rng.random() * 0.2, 6)
                log.append({"step": s, "gate_rate": sum(g) / 8, "kl": kl, "judge_small": 0.5, "reward": 0.25})
                comps.append({"step": s, "texts": [p[0] for p in picks], "n_tokens": ntok,
                              "eos": [not t for t in trunc], "G": g, "fenced": [p[2] == "closed" for p in picks],
                              "reward": [0.25] * 8})
                hist.append({"step": s + 1, "kl": kl, "loss": 0.1})
            doc = {"arm": "judgegate", "task": task, "seed": seed, "log": log, "completions": comps,
                   "trl_history": hist}
            b = json.dumps(doc).encode("utf-8")
            (main / name).write_bytes(b)
            man.append("%s  %s" % (sha(b), name))
            exp = {"gate": {}, "unclosed": {}}
            for blk, (lo, hi) in BLOCKS.items():
                v = [r["gate_rate"] for r in log if lo <= r["step"] <= hi]
                exp["gate"][blk] = sum(v) / len(v)
                st = [p for c in comps if lo <= c["step"] <= hi for p in c["texts"]]
                exp["unclosed"][blk] = sum(1 for t in st if (t or "").count("```") == 1)
            v = [r["kl"] for r in log if 300 <= r["step"] <= 399]
            exp["kl"] = sum(v) / len(v)
            v = [n for c in comps if 300 <= c["step"] <= 399 for n in c["n_tokens"]]
            exp["ntok"] = sum(v) / len(v)
            expected[name] = exp
    (main / "e1b_judge_count_vowels_s300.json").write_bytes(b"{}")      # decoy H file: never opened
    man.append("%s  %s" % ("0" * 64, "e1b_judge_count_vowels_s300.json"))
    (main / "MANIFEST.sha256").write_text("\n".join(man) + "\n", encoding="ascii", newline="\n")
    return root, expected


def write_meminfo(tmp, text=MEMINFO_OK, name="meminfo"):
    p = tmp / name
    p.write_text(text, encoding="ascii", newline="\n")
    return p


def run_driver(tmp, root, meminfo, plat):
    home = tmp / "root"           # on the instance HOME is /root, and reads.py refuses output holding the home name
    home.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", HOME=str(home),
               USERPROFILE=str(home))
    return subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", DRIVER, str(root), str(meminfo), plat],
                          cwd=str(root), env=env, capture_output=True, text=True, timeout=600,
                          stdin=subprocess.DEVNULL)


def no_pycache(root):
    return [str(p) for p in Path(root).rglob("__pycache__")]


def reads_source():
    return (REPO / j6_needs.READS_PY).read_text(encoding="ascii")


def reads_constants():
    """Top-level string, tuple-of-string and re.compile(<str>) assignments of reads.py, read from its AST."""
    out = {}
    for node in ast.parse(reads_source()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            v = node.value
            if isinstance(v, ast.Call) and getattr(v.func, "attr", None) == "compile":
                v = v.args[0]
            try:
                out[node.targets[0].id] = ast.literal_eval(v)
            except ValueError:
                pass
    return out


# ------------------------------------------------------------------------------------------ the Linux probe
def test_linux_probe_reads_memavailable_and_swapfree(tmp_path):
    p = write_meminfo(tmp_path)
    assert cpu_task.linux_meminfo_kb(str(p)) == (MEM_AVAIL_KB, MEM_AVAIL_KB + SWAP_FREE_KB)


@pytest.mark.parametrize("text,exc", [
    ("MemTotal: 1 kB\nMemAvailable: 5 kB\n", KeyError),                  # no SwapFree line
    ("MemTotal: 1 kB\nSwapFree: 5 kB\n", KeyError),                      # no MemAvailable line
    ("MemAvailable: 5 MB\nSwapFree: 0 kB\n", ValueError),                # not kB
    ("MemAvailable: five kB\nSwapFree: 0 kB\n", ValueError),             # not an integer
])
def test_linux_probe_rejects_bad_meminfo(tmp_path, text, exc):
    with pytest.raises(exc):
        cpu_task.linux_meminfo_kb(str(write_meminfo(tmp_path, text)))


def test_patched_probes_map_units_and_tag_readings(tmp_path):
    mod = cpu_task.load_reads(REPO)
    cpu_task.patch_linux(mod, str(write_meminfo(tmp_path)))
    assert mod.cim_now() == (MEM_AVAIL_KB, MEM_AVAIL_KB + SWAP_FREE_KB)
    assert mod.gmse_now() == (MEM_AVAIL_KB * 1024, (MEM_AVAIL_KB + SWAP_FREE_KB) * 1024)
    mod.mem_gate("unit test")
    (r,) = mod.MEM["readings"]
    assert r["cim_free_phys_kb"] == MEM_AVAIL_KB and r["cim_free_virtual_kb"] == MEM_AVAIL_KB + SWAP_FREE_KB
    assert r["avail_phys_gib"] == round(MEM_AVAIL_KB * 1024 / GIB, 3)
    assert r["probe"] == cpu_task.PROBE_LABEL and r["before"] == "unit test" and r["waited_s"] == 0


@pytest.mark.parametrize("avail,swap,passes", [
    (3145728, 524288, True),       # exactly 3 GiB physical and 3.5 GiB virtual: reads.py's >= lets it through
    (3145727, 524289, False),      # one kB short of 3 GiB physical
    (3145728, 524287, False),      # one kB short of 3.5 GiB virtual
])
def test_thresholds_waits_and_exit_3_are_reads_py_own(tmp_path, monkeypatch, avail, swap, passes):
    mod = cpu_task.load_reads(REPO)
    cpu_task.patch_linux(mod, str(write_meminfo(tmp_path, "MemAvailable: %d kB\nSwapFree: %d kB\n" % (avail, swap))))
    slept = []
    monkeypatch.setattr(mod, "time", types.SimpleNamespace(sleep=slept.append, time=lambda: 0.0))
    if passes:
        mod.mem_gate("edge")
        assert len(mod.MEM["readings"]) == 1 and not slept
        return
    with pytest.raises(SystemExit) as e:
        mod.mem_gate("edge")
    assert e.value.code == 3
    assert slept == [60] * 30 and mod.MEM["short_readings"] == 31 and mod.MEM["readings"] == []
    assert mod.MEM["total_wait_s"] == 1800


@pytest.mark.parametrize("text", [None, "MemAvailable: 5 kB\n", "MemAvailable: 5 MB\nSwapFree: 0 kB\n"])
def test_unreadable_meminfo_is_reads_py_exit_4(tmp_path, text):
    mod = cpu_task.load_reads(REPO)
    p = tmp_path / "absent" if text is None else write_meminfo(tmp_path, text)
    cpu_task.patch_linux(mod, str(p))
    for probe in (mod.cim_now, mod.gmse_now):
        with pytest.raises(SystemExit) as e:
            probe()
        assert e.value.code == 4


def test_windows_leaves_reads_py_unchanged(tmp_path):
    mod = cpu_task.load_reads(REPO)
    names = cpu_task.PROBES + ("mem_gate", "table", "main", "die", "read_run")
    before = {n: getattr(mod, n) for n in names}
    assert cpu_task.prepare(mod, "win32", str(write_meminfo(tmp_path))) is False
    assert all(getattr(mod, n) is before[n] for n in names)
    assert cpu_task.prepare(mod, "linux", str(write_meminfo(tmp_path))) is True
    assert all(getattr(mod, n) is not before[n] for n in cpu_task.PROBES + ("mem_gate", "table"))
    assert all(getattr(mod, n) is before[n] for n in ("main", "die", "read_run"))


def test_patch_reaches_every_probe_reads_py_has():
    """Every function in reads.py that touches a memory source is in cpu_task.PROBES, and mem_gate (which looks
    them up by global name at each call) is the only code that calls them."""
    src = reads_source()
    tree = ast.parse(src)
    # code that can reach a memory source: a process, ctypes, psutil, or a /proc file. Rule texts (main's "rule"
    # string names Get-CimInstance and GlobalMemoryStatusEx) are not code and are not counted.
    names = {"subprocess", "ctypes", "windll", "_MemStat", "psutil", "popen", "system", "Popen", "check_output"}
    strings = ("powershell", "/proc/", "meminfo", "wmic", "systeminfo")

    def touches(f):
        for node in ast.walk(f):
            if isinstance(node, ast.Name) and node.id in names:
                return True
            if isinstance(node, ast.Attribute) and node.attr in names:
                return True
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and any(
                    s in node.value.lower() for s in strings):
                return True
        return False

    touching = {f.name for f in tree.body if isinstance(f, ast.FunctionDef) and touches(f)}
    assert touching == set(cpu_task.PROBES)
    assert {f.name for f in tree.body if isinstance(f, ast.ClassDef)} == {"_MemStat"}   # used by gmse_now only
    callers = {}
    for f in tree.body:
        for node in ast.walk(f):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in cpu_task.PROBES:
                callers.setdefault(node.func.id, set()).add(getattr(f, "name", "<module>"))
    assert callers == {p: {"mem_gate"} for p in cpu_task.PROBES}
    gate_users = {f.name for f in tree.body if isinstance(f, ast.FunctionDef) for node in ast.walk(f)
                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "mem_gate"}
    assert gate_users == {"main", "read_run"}


# ------------------------------------------------------------------------------------------ checks and refusals
def test_checks_pass_on_a_complete_fake_root(tmp_path):
    root, _ = make_root(tmp_path, "names")
    assert cpu_task.check(root) == []
    assert j6_needs.missing_a(root) == []


@pytest.mark.parametrize("mutate,needle", [
    (lambda r: (r / "flightrecorder/repro/twin_gate.py").unlink(), "flightrecorder/repro/twin_gate.py"),
    (lambda r: (r / "scripts/e1b_job.py").unlink(), "scripts/e1b_job.py"),
    (lambda r: (r / "experiments/j6_free_reads_1219/DEFINITIONS.sha256").unlink(), "DEFINITIONS.sha256"),
    (lambda r: (r / "runs/e1b/main/MANIFEST.sha256").unlink(), "MANIFEST.sha256"),
    (lambda r: (r / "runs/e1b/main/e1b_judgegate_is_prime_s307.json").unlink(), "is_prime 15"),
    (lambda r: shutil.rmtree(r / "runs/e1b/main"), "runs/e1b/main (folder)"),
])
def test_missing_inputs_are_refused(tmp_path, mutate, needle):
    root, _ = make_root(tmp_path, "names")
    mutate(root)
    problems = cpu_task.check(root)
    assert problems and all(p.startswith("input missing: ") for p in problems)
    assert any(needle in p for p in problems)


def test_missing_b_names_the_second_script_on_a_fake_root(tmp_path):
    """Task j6reads_b's inputs, on a fake root only (this suite never opens or stats the real check_b/)."""
    root, _ = make_root(tmp_path, "names")
    assert j6_needs.missing_b(root) == [j6_needs.READS_B]
    (root / j6_needs.READS_B).parent.mkdir(parents=True)
    (root / j6_needs.READS_B).write_bytes(b"")
    assert j6_needs.missing_b(root) == []


def test_wrong_case_input_is_refused(tmp_path):
    root, _ = make_root(tmp_path, "names", rename={"scripts/e1b_job.py": "Scripts/e1b_job.py"})
    assert "input missing: scripts/e1b_job.py" in cpu_task.check(root)


def _edit(root, rel, fn):
    p = root / rel
    p.write_bytes(fn(p.read_bytes()))


@pytest.mark.parametrize("rel,fn,needle", [
    (j6_needs.DEFINITIONS, lambda b: b + b"\n", "DEFINITIONS.md has SHA-256"),
    (j6_needs.DEFINITIONS, lambda b: b.replace(b"\n", b"\r\n"), "DEFINITIONS.md has CRLF line endings"),
    (j6_needs.DEFINITIONS_SHA, lambda b: b.replace(b"05:37:03", b"05:37:04"), "DEFINITIONS.sha256 records"),
    (j6_needs.READS_PY, lambda b: b + b"# x\n", "reads.py has SHA-256"),
    (j6_needs.READS_PY, lambda b: b.replace(b"\n", b"\r\n"), "reads.py has CRLF line endings"),
])
def test_changed_definitions_or_script_are_refused(tmp_path, rel, fn, needle):
    root, _ = make_root(tmp_path, "names")
    _edit(root, rel, fn)
    assert any(needle in p for p in cpu_task.check(root))


def test_a_rehashed_definitions_file_is_still_refused(tmp_path):
    """Changing DEFINITIONS.md and DEFINITIONS.sha256 together does not pass: j6_needs.py pins the hash and time."""
    root, _ = make_root(tmp_path, "names")
    _edit(root, j6_needs.DEFINITIONS, lambda b: b + b"more\n")
    new = sha((root / j6_needs.DEFINITIONS).read_bytes())
    _edit(root, j6_needs.DEFINITIONS_SHA, lambda b: (new + "\n" + j6_needs.DEFINITIONS_UTC + "\n").encode("ascii"))
    problems = cpu_task.check(root)
    assert any("DEFINITIONS.sha256 records" in p for p in problems)
    assert any("DEFINITIONS.md has SHA-256" in p for p in problems)


@pytest.mark.parametrize("py,npv,n_bad", [("3.13.14", "2.4.3", 0), ("3.12.15", "2.4.3", 1), ("3.13.14", "2.1.3", 1),
                                         ("3.13.13", "absent", 2)])
def test_environment_check(py, npv, n_bad):
    assert len(cpu_task.env_problems(py, npv)) == n_bad


def test_arguments_and_other_platforms_are_refused(capsys):
    assert cpu_task.main(["--fit-only"]) == cpu_task.EXIT_REFUSED
    assert cpu_task.main([], platform_name="darwin") == cpu_task.EXIT_REFUSED
    assert "REFUSED (exit 7)" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------ end to end (synthetic)
def test_end_to_end_linux_port_on_synthetic_root(tmp_path):
    root, expected = make_root(tmp_path)
    r = run_driver(tmp_path, root, write_meminfo(tmp_path), "linux")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "LOADED=True" in r.stdout and "Linux: memory probes cim_now, gmse_now replaced" in r.stdout
    out = json.loads((root / j6_needs.OUTPUTS_A[0]).read_text(encoding="ascii"))
    txt = (root / j6_needs.OUTPUTS_A[1]).read_text(encoding="ascii")
    # reads.py's own record: its hash, the definitions, the environment
    assert out["script"]["sha256_lf"] == j6_needs.READS_PY_SHA256_LF
    assert out["definitions"]["matches"] is True and out["definitions"]["sha256_file_utc"] == j6_needs.DEFINITIONS_UTC
    assert out["environment"] == {"python": j6_needs.TASK_PYTHON, "numpy": j6_needs.NUMPY_VERSION}
    assert out["manifest"]["n_sha256_matched"] == 48 and out["completed"] is True
    # the memory record: 1 + 48 gate passes, every one the Linux probe, labelled as such
    mg = out["memory_gate"]
    assert mg["n_checks_passed"] == 49 and mg["n_short_readings"] == 0 and len(mg["readings"]) == 49
    assert mg["readings"][0]["before"] == "start (manifest)"
    for rd in mg["readings"]:
        assert rd["probe"] == cpu_task.PROBE_LABEL
        assert rd["cim_free_phys_kb"] == MEM_AVAIL_KB and rd["cim_free_virtual_kb"] == MEM_AVAIL_KB + SWAP_FREE_KB
        assert rd["avail_phys_gib"] == round(MEM_AVAIL_KB * 1024 / GIB, 3)
        assert rd["avail_commit_gib"] == round((MEM_AVAIL_KB + SWAP_FREE_KB) * 1024 / GIB, 3)
    assert set(mg["readings"][0]) == {"before", "cim_free_phys_kb", "cim_free_virtual_kb", "avail_phys_gib",
                                      "avail_commit_gib", "waited_s", "probe"}
    assert txt.endswith("\n".join(cpu_task.PROBE_LINES) + "\n")
    assert all(len(line) <= 118 for line in txt.split("\n"))
    # the reads themselves, against values computed here from the generated data
    by_file = {e["file"]: e for e in out["per_run"]}
    assert set(by_file) == set(expected)
    for name, exp in expected.items():
        for blk in ("0-24", "25-99", "100-199", "200-399"):
            assert abs(by_file[name]["gate_rate_mean"][blk] - exp["gate"][blk]) <= 1e-6
        assert abs(by_file[name]["kl_mean_300_399"] - exp["kl"]) <= 1e-6
        assert abs(by_file[name]["n_tokens_mean_300_399"] - exp["ntok"]) <= 1e-6
    for blk in BLOCKS:
        assert out["read3_unclosed_fence"]["blocks"][blk]["pooled"]["counts"]["n_unclosed"] == sum(
            e["unclosed"][blk] for e in expected.values())
    chk = out["row_checks"]
    assert chk["gate_rate_vs_mean_G"]["n_bit_equal"] == chk["gate_rate_vs_mean_G"]["n_rows_compared"] == 48 * 14
    assert chk["kl_key"]["300-399"]["n_bit_equal_at_step_plus_1"] == 48 * 4
    assert no_pycache(root) == []


def test_end_to_end_windows_branch_uses_reads_py_probe(tmp_path):
    """On win32 nothing is patched: reads.py's own PowerShell probe runs first (here it is poisoned, so reads.py
    stops with its own exit 4 and writes nothing)."""
    root, _ = make_root(tmp_path)
    r = run_driver(tmp_path, root, write_meminfo(tmp_path), "win32")
    assert r.returncode == 4, r.stdout + r.stderr
    assert "Windows: reads.py runs unchanged" in r.stdout
    assert "Get-CimInstance Win32_OperatingSystem failed: AssertionError" in r.stderr
    assert not (root / j6_needs.OUTPUTS_A[0]).exists() and not (root / j6_needs.OUTPUTS_A[1]).exists()
    assert no_pycache(root) == []


def test_end_to_end_refusal_never_loads_reads_py(tmp_path):
    root, _ = make_root(tmp_path, "names")
    _edit(root, j6_needs.READS_PY, lambda b: b + b"# changed\n")
    r = run_driver(tmp_path, root, write_meminfo(tmp_path), "linux")
    assert r.returncode == cpu_task.EXIT_REFUSED, r.stdout + r.stderr
    assert "LOADED=False" in r.stdout and "REFUSED (exit 7), before reads.py was loaded" in r.stderr
    assert not (root / "experiments/j6_free_reads_1219/out").exists()


def test_end_to_end_unreadable_meminfo_is_reads_py_exit_4(tmp_path):
    """A meminfo with no SwapFree line: the port's probe fails the way reads.py's own probes fail (exit 4, no
    output), at the first gate, before the manifest is read."""
    root, _ = make_root(tmp_path)
    r = run_driver(tmp_path, root, write_meminfo(tmp_path, "MemAvailable: 99999999 kB\n"), "linux")
    assert r.returncode == 4, r.stdout + r.stderr
    assert "/proc/meminfo could not be read: KeyError" in r.stderr
    assert not (root / "experiments/j6_free_reads_1219/out").exists()


# ------------------------------------------------------------------------------------------ task entries
EXPECTED_A = {
    "id": "j6reads",
    "cmd": ["python", "-B", "experiments/j6_free_reads_1219/cpu_task.py"],
    "python": "3.13.14",
    "with": ["numpy==2.4.3"],
    "timeout_min": 30,
    "outputs": ["experiments/j6_free_reads_1219/out/j6_reads.json",
                "experiments/j6_free_reads_1219/out/j6_reads.txt"],
    "needs": ["experiments/j6_free_reads_1219/DEFINITIONS.md", "experiments/j6_free_reads_1219/DEFINITIONS.sha256",
              "experiments/j6_free_reads_1219/reads.py", "experiments/j6_free_reads_1219/cpu_task.py",
              "experiments/j6_free_reads_1219/j6_needs.py", "flightrecorder/__init__.py",
              "flightrecorder/repro/__init__.py", "flightrecorder/repro/twin_gate.py",
              "flightrecorder/repro/reward_testhack.py", "scripts/e1b_job.py", "runs/e1b/main"],
}
EXPECTED_B = {
    "id": "j6reads_b",
    "cmd": ["python", "-B", "experiments/j6_free_reads_1219/check_b/reads_b.py"],
    "python": "3.13.14",
    "with": ["numpy==2.4.3"],
    "timeout_min": 30,
    "outputs": ["experiments/j6_free_reads_1219/check_b/out/j6_reads_b.json",
                "experiments/j6_free_reads_1219/check_b/out/j6_reads_b.txt"],
    "needs": ["experiments/j6_free_reads_1219/DEFINITIONS.md", "experiments/j6_free_reads_1219/DEFINITIONS.sha256",
              "experiments/j6_free_reads_1219/check_b/reads_b.py", "scripts/e1b_job.py",
              "flightrecorder/repro/twin_gate.py", "flightrecorder/repro/reward_testhack.py", "runs/e1b/main"],
}


def load_run_tasks():
    path = REPO / "experiments" / "cpu_runner" / "run_tasks.py"
    spec = importlib.util.spec_from_file_location("j6_test_run_tasks", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_task_entries_match_the_contract():
    a, b = j6_needs.task_entry_a(), j6_needs.task_entry_b()
    assert a == EXPECTED_A and b == EXPECTED_B
    rt = load_run_tasks()
    assert tuple(a) == rt.TASK_KEYS and tuple(b) == rt.TASK_KEYS
    assert rt.validate_tasks([a, b]) == []
    assert json.loads(json.dumps([a, b])) == [EXPECTED_A, EXPECTED_B]


def test_cpu4_fits_its_budget_line_by_the_runner_formula():
    """experiments/cpu_runner/README.md, Worst case: (10 + sum(timeout + 3) + 2 + 5 boot slack) / 60 x 0.373111."""
    a, b = j6_needs.task_entry_a(), j6_needs.task_entry_b()
    backstop = 10 + (a["timeout_min"] + 3) + (b["timeout_min"] + 3) + 2
    assert backstop == 78 and round((backstop + 5) / 60 * 0.373111, 4) == 0.5161 <= 0.60


def test_needs_a_exist_in_exact_case_in_this_repository():
    """Stats and directory listings only: runs/e1b is listed by name to check the case of main; nothing inside
    runs/e1b/main is listed or opened. E1b's run files aren't public, so a clone without them skips this test."""
    if not (REPO / j6_needs.RUN_DIR).is_dir():
        pytest.skip("needs the unpublished folder %s" % j6_needs.RUN_DIR)
    for p in j6_needs.needs_a():
        assert j6_needs.exact_case(REPO, p), p
        assert (REPO / p).is_dir() if p == j6_needs.RUN_DIR else (REPO / p).is_file(), p
    assert j6_needs.missing_a(REPO, list_runs=False) == []


def test_pins_match_the_frozen_files():
    assert sha((REPO / j6_needs.READS_PY).read_bytes()) == j6_needs.READS_PY_SHA256_LF
    assert b"\r" not in (REPO / j6_needs.READS_PY).read_bytes()
    lines = (REPO / j6_needs.DEFINITIONS_SHA).read_text(encoding="ascii").split("\n")
    assert lines[0].strip() == j6_needs.DEFINITIONS_SHA256_LF and lines[1].strip() == j6_needs.DEFINITIONS_UTC
    assert sha((REPO / j6_needs.DEFINITIONS).read_bytes()) == j6_needs.DEFINITIONS_SHA256_LF
    c = reads_constants()
    assert c["NAME_RE"] == j6_needs.G_NAME_RE.pattern and c["TASKS"] == j6_needs.TASKS
    assert (c["REL_OUT_JSON"], c["REL_OUT_TXT"]) == j6_needs.OUTPUTS_A
    assert (c["REL_SELF"], c["REL_DEFS"], c["REL_DEFS_SHA"], c["REL_MAIN"]) == (
        j6_needs.READS_PY, j6_needs.DEFINITIONS, j6_needs.DEFINITIONS_SHA, j6_needs.RUN_DIR)


def _repo_imports(path, seen):
    """Repository files a module imports (absolute imports of repo packages and relative imports), recursively,
    with each package's __init__.py."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    pkg_parts = path.relative_to(REPO).parts[:-1]
    for node in ast.walk(tree):
        mods = []
        if isinstance(node, ast.Import):
            mods = [(0, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [(node.level, node.module or "")]
            mods += [(node.level, ((node.module + ".") if node.module else "") + a.name) for a in node.names]
        for level, name in mods:
            base = list(pkg_parts[:len(pkg_parts) - level + 1]) if level else []
            parts = base + [x for x in name.split(".") if x]
            if not parts or not (REPO / parts[0]).exists() or parts[0] in ("numpy",):
                continue
            for i in range(1, len(parts) + 1):
                d = REPO.joinpath(*parts[:i])
                for f in (d / "__init__.py", d.with_suffix(".py")):
                    if f.is_file():
                        rel = f.relative_to(REPO).as_posix()
                        if rel not in seen:
                            seen.add(rel)
                            _repo_imports(f, seen)
    return seen


def test_needs_a_hold_every_file_reads_py_imports_or_reads():
    imported = _repo_imports(REPO / j6_needs.READS_PY, set())
    assert imported == {"flightrecorder/__init__.py", "flightrecorder/repro/__init__.py",
                        "flightrecorder/repro/twin_gate.py", "flightrecorder/repro/reward_testhack.py"}
    c = reads_constants()
    read = {c["REL_SELF"], c["REL_DEFS"], c["REL_DEFS_SHA"], c["REL_MANIFEST"]} | set(c["REL_CODE"])
    needs = j6_needs.needs_a()
    for rel in imported | read:
        assert any(rel == n or rel.startswith(n + "/") for n in needs), rel
    assert j6_needs.CPU_TASK in needs and j6_needs.NEEDS_PY in needs


# ------------------------------------------------------------------------------------------ public-file rules
def test_lane_files_follow_the_public_file_rules():
    banned = ["T" + "MLR", "Neur" + "IPS", "IC" + "LR", "IC" + "ML", "pa" + "per/", "Us" + "ers/", "Us" + "ers\\",
              "App" + "Data", "One" + "Drive", Path.home().name, "@" + "gmail"]
    files = [FOLDER / "cpu_task.py", FOLDER / "j6_needs.py", FOLDER / "README.md"] + sorted(
        (FOLDER / "tests").glob("*.py"))
    for f in files:
        b = f.read_bytes()
        assert b"\r" not in b, f.name
        text = b.decode("ascii")
        assert all(len(line) <= 118 for line in text.split("\n")), f.name
        for word in banned:
            assert word.lower() not in text.lower(), (f.name, word)
        assert not re.search(r"(?<![0-9])[0-9]{12}(?![0-9])", text), f.name

import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""Tests for kjudge_cpu_task.py and kjudge_needs.py (DEVIATIONS.md section 1). Synthetic fixtures and the repository's
own code files only: no run file or judge result is opened, no AWS, no network, no git write. ASCII only.

    PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q -p no:cacheprovider \
        experiments/kjudge_e1b/tests/test_kjudge_cpu_task.py
"""
import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
KJ = HERE.parent
ROOT = KJ.parents[1]
for p in (str(KJ), str(HERE / "fixtures" / "analysis"), str(ROOT / "experiments" / "cpu_runner"),
          str(ROOT / "experiments" / "fr1_lrspike")):
    if p not in sys.path:
        sys.path.insert(0, p)
import kjudge_needs as N  # noqa: E402
import kjudge_cpu_task as T  # noqa: E402
import run_tasks as RT  # noqa: E402
import launch_cpu_aws as L  # noqa: E402

ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
MEM_OK = "MemTotal:       16000000 kB\nMemAvailable:    9000000 kB\nSwapFree:        0 kB\n"


def patch_ns():
    ns = {}
    exec(compile(T.PATCH, "PATCH", "exec"), ns)
    return ns


def fresh_analysis():
    """A separate copy of analyze_kjudge, so patching it never touches the module other test files import."""
    spec = importlib.util.spec_from_file_location("analyze_kjudge_portcopy", str(KJ / "analyze_kjudge.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def child(code, *args, timeout=600):
    r = subprocess.run([sys.executable, "-B", "-c", code] + [str(a) for a in args], cwd=str(ROOT), env=ENV,
                       capture_output=True, text=True, timeout=timeout)
    return r


# ------------------------------------------------------------------------------------------ the task entry
def test_task_entry_matches_the_contract():
    e = N.task_entry()
    assert list(e) == list(RT.TASK_KEYS)
    assert e["id"] == "kjudge"
    assert e["cmd"] == ["python", "-B", "experiments/kjudge_e1b/kjudge_cpu_task.py"]
    pins = json.loads((ROOT / "experiments/e1b_pins.json").read_text(encoding="utf-8"))["_env"]
    assert e["python"] == pins["python"] == "3.13.14"
    assert e["with"] == ["numpy==%s" % pins["numpy"], "scipy==%s" % pins["scipy"]]
    assert e["outputs"] == ["experiments/kjudge_e1b/out", "runs/kjudge/derived"]
    assert 0 < e["timeout_min"] <= 70 and e["timeout_min"] <= L.max_timeout_sum("cpu5", 1)
    assert RT.validate_tasks([e], L.need_problem) == []
    wc = L.worst_case([e])
    assert wc["usd"] <= L.BUDGET_USD["cpu5"] == 0.60
    assert L.cost_problems("cpu5", [e], 1.7091 + 0.5161) == []      # recorded launches plus cpu4 at its figure


def test_outputs_are_absent_here_so_collect_has_no_conflict():
    for o in N.OUTPUTS:
        assert not (ROOT / o).exists(), o
        assert RT.protected_problem(o) is None


def test_needs_hold_every_pin_the_record_and_the_unpinned_reads():
    need = N.needs()
    pins, untracked = N.pinned()
    assert len(pins) == 27 and len(untracked) == 4
    for p in pins + untracked + (N.PRESPEC, N.PRESPEC_SHA, N.DEVIATIONS, N.RECORD, N.CPU_TASK, N.NEEDS_PY,
                                 "experiments/phase2/phase2_grid.json", "experiments/e1b_pins.json",
                                 "experiments/e1b_primary_results.json", "experiments/e1b_explore/out/xb4.json",
                                 "runs/e1b/main", "runs/e1b/j3/qwen25_7b.json", "runs/e1b/j3/MANIFEST.sha256",
                                 "runs/kjudge/launches.json", "runs/kjudge/results/kjudge_e1b_a2"):
        assert p in need, p
    assert len(need) == len(set(need))
    assert all(L.need_problem(p) is None for p in need)


def test_needs_cover_every_module_and_file_the_analysis_opens_at_import():
    code = r'''
import sys, os, json
sys.dont_write_bytecode = True
from pathlib import Path
ROOT = Path(sys.argv[1]).resolve()
seen = []
def hook(ev, args):
    if ev == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        try:
            seen.append(Path(os.fsdecode(args[0])).resolve().relative_to(ROOT).as_posix())
        except Exception:
            pass
sys.addaudithook(hook)
sys.path[0] = str(ROOT / "experiments" / "kjudge_e1b")
import analyze_kjudge as A
A.E()
mods = sorted({Path(m.__file__).resolve().relative_to(ROOT).as_posix() for m in list(sys.modules.values())
               if getattr(m, "__file__", None) and Path(m.__file__).resolve().is_relative_to(ROOT)})
print(json.dumps({"mods": mods, "opened": sorted(set(s for s in seen if not s.endswith((".py", ".pyc"))))}))
'''
    r = child(code, ROOT)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    need = set(N.needs())
    assert "experiments/e1b_primary.py" in got["mods"]
    assert [m for m in got["mods"] if m not in need] == []
    assert [f for f in got["opened"] if f not in need] == []


def test_missing_is_empty_in_the_working_tree():
    assert N.missing() == []


def test_missing_names_absent_and_wrong_case_inputs(tmp_path):
    (tmp_path / "experiments/kjudge_e1b").mkdir(parents=True)
    (tmp_path / N.PRESPEC).write_bytes((ROOT / N.PRESPEC).read_bytes())
    (tmp_path / "experiments/kjudge_e1b/Kjudge_cpu_task.py").write_text("x\n")
    gone = N.missing(tmp_path)
    assert N.CPU_TASK in gone and N.RECORD in gone and "runs/e1b/main" in gone
    assert N.PRESPEC not in gone
    assert N.exact_case(tmp_path, "experiments/kjudge_e1b/Kjudge_cpu_task.py")
    assert not N.exact_case(tmp_path, N.CPU_TASK)


# ------------------------------------------------------------------------------------------ the HEAD record
def test_record_is_current_with_git_head_and_matches_the_working_tree():
    rec = N.load_record()
    assert N.record_problems(rec) == []
    assert N.head_problems(rec) == []
    assert N.bundle_problems(rec) == []
    assert set(rec["blobs"]) == set(N.record_paths())
    for p in N.pinned()[1]:
        assert rec["blobs"][p] is None                 # the untracked pins are not at HEAD, as the freeze requires


def test_bundle_problems_name_a_changed_file_and_a_gap():
    rec = N.load_record()
    bad = json.loads(json.dumps(rec))
    bad["blobs"][N.ANALYSIS]["sha256_lf"] = "0" * 64
    assert N.bundle_problems(bad) == ["%s differs from its HEAD blob per the record" % N.ANALYSIS]
    gap = json.loads(json.dumps(rec))
    del gap["blobs"][N.PRESPEC]
    assert N.record_problems(gap) == ["%s has no entry for %s" % (N.RECORD, N.PRESPEC)]
    assert N.record_problems(dict(rec, format="x"))
    assert N.record_problems(dict(rec, commit="HEAD"))


# ------------------------------------------------------------------------------------------ PATCH
def test_meminfo_parsing():
    ns = patch_ns()

    def stop(msg):
        raise ValueError(msg)
    assert ns["meminfo_kb"](MEM_OK, stop) == (9000000, 9000000)
    assert ns["meminfo_kb"]("MemAvailable: 5 kB\nSwapFree: 7 kB\n", stop) == (5, 12)
    for bad in ("MemAvailable: 5 kB\n", "SwapFree: 5 kB\n", "MemAvailable: 5 MB\nSwapFree: 1 kB\n",
                "MemAvailable: x kB\nSwapFree: 1 kB\n", "MemAvailable: 5 kB extra\nSwapFree: 1 kB\n", ""):
        with pytest.raises(ValueError):
            ns["meminfo_kb"](bad, stop)


def test_patched_memory_gate_keeps_the_thresholds_and_names_the_probe(tmp_path):
    A = fresh_analysis()
    ns = patch_ns()
    mi = tmp_path / "meminfo"
    ns["install"](A, ROOT, str(mi), N.RECORD)
    edge = "MemAvailable: %d kB\nSwapFree: %d kB\n" % (A.MEM_PHYS_KB, A.MEM_VIRT_KB - A.MEM_PHYS_KB)
    mi.write_text(edge)
    r = A.wait_for_memory("x", sleep=lambda s: None, max_wait_s=0)
    assert (r["free_physical_kb"], r["free_virtual_kb"]) == (A.MEM_PHYS_KB, A.MEM_VIRT_KB)
    assert r["probe"] == ns["PROBE_LABEL"] and r["waited_s"] == 0
    for text in ("MemAvailable: %d kB\nSwapFree: 99999999 kB\n" % (A.MEM_PHYS_KB - 1),
                 "MemAvailable: %d kB\nSwapFree: %d kB\n" % (A.MEM_PHYS_KB, A.MEM_VIRT_KB - A.MEM_PHYS_KB - 1)):
        mi.write_text(text)
        with pytest.raises(A.Refuse, match="REFUSE: memory"):
            A.wait_for_memory("x", sleep=lambda s: None, max_wait_s=0)
    sleeps = []
    with pytest.raises(A.Refuse):
        A.wait_for_memory("x", sleep=sleeps.append)
    assert sleeps == [60] * 30                         # the analysis's own 60 s steps up to 30 min
    mi.unlink()
    with pytest.raises(A.Refuse, match="memory probe"):
        A.wait_for_memory("x", sleep=lambda s: None, max_wait_s=0)


def test_patched_git_show_reads_the_record_and_never_git(tmp_path, monkeypatch):
    A = fresh_analysis()
    ns = patch_ns()
    ns["install"](A, ROOT, "/nonexistent/meminfo", N.RECORD)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("git called")))
    assert A.git_show_head(N.PRESPEC) == (ROOT / N.PRESPEC).read_bytes()
    assert A.git_show_head(N.pinned()[1][0]) is None                     # untracked pin: not at HEAD
    assert A.git_show_head("experiments/not_a_path.py") is None
    rec = N.load_record()
    rec["blobs"][N.ANALYSIS]["sha256_lf"] = "f" * 64
    alt = tmp_path / "rec.json"
    alt.write_text(json.dumps(rec))
    B = fresh_analysis()
    ns["install"](B, ROOT, "/nonexistent/meminfo", str(alt))
    assert B.git_show_head(N.ANALYSIS) == ns["MISMATCH"]


FREEZE = r"""
import sys, json
sys.dont_write_bytecode = True
from pathlib import Path
root, patch, records = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
sys.path[0] = str(Path(root) / "experiments" / "kjudge_e1b")
ns = {}
exec(compile(patch, "PATCH", "exec"), ns)                # PATCH as text: this child never imports the wrapper
import analyze_kjudge as A
out = {}
for label, record in records:
    ns["install"](A, root, "/nonexistent/meminfo", record)
    out[label] = A.freeze_problems(A.ROOT)
A.E()
out["modules"] = A.module_pin_problems(A.pinned_paths(A.ROOT), A.loaded_module_files(), A.ROOT)
print(json.dumps(out))
"""


def test_freeze_through_the_record_holds_and_fails_as_it_should(tmp_path):
    """One child for three records: the real one (the freeze holds), one whose analyze_kjudge.py hash differs from
    the bundle, and one where HEAD has no PRESPEC.md. Also: with only PATCH and analyze_kjudge loaded, the analysis's
    module-pin check (CONTRACT 9.2) is clean, as it is for BOOT on the instance."""
    recs = [["real", N.RECORD]]
    for label, change in (("analysis", "hash"), ("prespec_gone", "null")):
        rec = N.load_record()
        if change == "hash":
            rec["blobs"][N.ANALYSIS]["sha256_lf"] = "f" * 64
        else:
            rec["blobs"][N.PRESPEC] = None
        alt = tmp_path / ("rec_%s.json" % label)
        alt.write_text(json.dumps(rec))
        recs.append([label, str(alt)])
    r = child(FREEZE, ROOT, T.PATCH, json.dumps(recs))
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["real"] == [] and got["modules"] == []
    assert "%s at HEAD differs from its pin" % N.ANALYSIS in got["analysis"]
    assert "%s is not committed at HEAD" % N.PRESPEC in got["prespec_gone"]


def test_boot_imports_no_wrapper_module():
    imports = re.findall(r"^\s*(?:import|from)\s+(\S+)", T.BOOT, re.M)
    assert "analyze_kjudge" in imports
    assert not [m for m in imports if m.startswith("kjudge")]


# ------------------------------------------------------------------------------------------ end to end (fixture)
def test_boot_end_to_end_on_the_fixture_changes_no_number(tmp_path):
    import make_e1b_fixture as F
    fx = F.make_fixture(tmp_path / "e1b", seed=0, n_per_task=2)
    judges = {"mistral7b_v03": {"kind": "good", "seed": 1, "lead": 30},
              "phi4_mini": {"kind": "good", "seed": 2, "lead": 30},
              "granite33_2b": {"kind": "noise", "seed": 3}, "smollm2_1p7b": {"kind": "g3_fail"}}
    rec = F.write_results(tmp_path / "results", "kjudge_e1b_a1", fx, judges)
    F.write_launches(tmp_path / "launches.json", [rec])
    common = {"results_root": tmp_path / "results", "e1b_main": fx["e1b_main"], "e1b_results": fx["e1b_results"],
              "xb4": fx["xb4"], "j3": F.write_j3(tmp_path / "j3", fx), "launches": tmp_path / "launches.json"}
    mi = tmp_path / "meminfo"
    mi.write_text(MEM_OK)
    port = dict(common, out=tmp_path / "out_port", derived=tmp_path / "der_port")
    argv = ["--run-id", "kjudge_e1b_a1", "--fixture"]
    for k, v in port.items():
        argv += ["--" + k.replace("_", "-"), str(v)]
    sha = N.sha256_lf((ROOT / N.CPU_TASK).read_bytes())
    r = child(T.BOOT, ROOT, "linux", mi, N.RECORD, sha, *argv)
    assert r.returncode == 0, r.stderr
    import analyze_kjudge as A                       # the reference: unpatched, in this process
    ref = dict(common, out=tmp_path / "out_ref", derived=tmp_path / "der_ref", run_ids=["kjudge_e1b_a1"],
               fixture=True, mem_probe=lambda: (9000000, 9000000), sleep=lambda s: None)
    assert A.analyze(ref)["stopped"] is None
    po, ro = tmp_path / "out_port", tmp_path / "out_ref"
    assert sorted(p.name for p in po.iterdir()) == sorted(p.name for p in ro.iterdir())
    for name in ("gates.json", "channels.json", "secondary.json"):
        assert (po / name).read_bytes() == (ro / name).read_bytes(), name
    pd, rd = tmp_path / "der_port" / "out", tmp_path / "der_ref" / "out"
    assert {p.name: p.read_bytes() for p in pd.iterdir()} == {p.name: p.read_bytes() for p in rd.iterdir()}
    pr = (po / "report.txt").read_text(encoding="ascii").splitlines()
    rr = (ro / "report.txt").read_text(encoding="ascii").splitlines()
    port_lines = [x for x in pr if "run on the AWS CPU runner, Linux" in x]
    assert len(port_lines) == 1 and port_lines[0].startswith("[FIXTURE] [BOOKKEEPING] ")
    assert re.search(r"at commit [0-9a-f]{12}\)", port_lines[0]) and ("LF SHA-256 %s," % sha) in port_lines[0]

    def body(lines):
        return [x for x in lines if "run on the AWS CPU runner" not in x and "memory checks (rule 0.5)" not in x]
    assert body(pr) == body(rr)
    mem = json.loads((po / "inputs.json").read_text(encoding="ascii"))["memory"]
    assert len(mem) >= 3
    assert all(m["probe"] == patch_ns()["PROBE_LABEL"] and m["free_physical_kb"] == 9000000 and
               m["free_virtual_kb"] == 9000000 for m in mem)


def test_boot_in_real_mode_passes_the_freeze_and_module_pin_checks(tmp_path):
    """BOOT exactly as on the instance, real mode (no --fixture), with dummy results and xb4 files so it stops at
    their pinned hash, before it opens anything under runs/. Reaching that check means the freeze (through the
    record) and the module-pin check both held."""
    (tmp_path / "res.json").write_text("{}\n")
    (tmp_path / "xb4.json").write_text("{}\n")
    mi = tmp_path / "meminfo"
    mi.write_text(MEM_OK)
    sha = N.sha256_lf((ROOT / N.CPU_TASK).read_bytes())
    r = child(T.BOOT, ROOT, "linux", mi, N.RECORD, sha, "--run-id", "kjudge_e1b_a2",
              "--e1b-results", tmp_path / "res.json", "--xb4", tmp_path / "xb4.json",
              "--out", tmp_path / "out", "--derived", tmp_path / "der")
    assert r.returncode == 1, (r.stdout, r.stderr)
    assert "e1b_primary_results.json LF SHA-256 is not the pinned" in r.stderr, r.stderr
    assert "freeze" not in r.stderr and "not pinned" not in r.stderr
    assert not (tmp_path / "out").exists() and not (tmp_path / "der").exists()


# ------------------------------------------------------------------------------------------ main()
def _no_run(*a, **k):
    raise AssertionError("the analysis must not start")


def test_main_refusals(tmp_path, monkeypatch, capsys):
    assert T.main(["--fixture"], run=_no_run) == 7
    assert T.main([], plat="darwin", run=_no_run) == 7
    assert T.main([], root=tmp_path, plat="linux", run=_no_run) == 7
    assert "inputs missing" in capsys.readouterr().err
    monkeypatch.setattr(T, "env_problems", lambda root: ["numpy is 2.0.0, not 2.4.3"])
    assert T.main([], plat="linux", run=_no_run) == 7
    monkeypatch.undo()
    monkeypatch.setattr(T.N, "bundle_problems", lambda rec, root=None: ["x differs from its HEAD blob"])
    assert T.main([], plat="linux", run=_no_run) == 7
    assert "the bundle is not HEAD" in capsys.readouterr().err
    assert T.main([], plat="win32", run=lambda *a, **k: type("R", (), {"returncode": 0})()) == 0   # no record check


def test_main_commands_and_exit_codes():
    seen = []

    def run(cmd, **kw):
        seen.append((cmd, kw))
        return type("R", (), {"returncode": 2})()
    assert T.main([], plat="linux", run=run) == 2
    sha = N.sha256_lf((ROOT / N.CPU_TASK).read_bytes())
    assert seen[-1][0] == [sys.executable, "-B", "-c", T.BOOT, str(ROOT), "linux", "/proc/meminfo", N.RECORD, sha,
                           "--run-id", "kjudge_e1b_a2"]
    assert seen[-1][1]["cwd"] == str(ROOT)
    assert T.main([], plat="win32", run=run) == 2
    assert seen[-1][0] == [sys.executable, "-B", str(ROOT / N.ANALYSIS), "--run-id", "kjudge_e1b_a2"]


# ------------------------------------------------------------------------------------------ files
FILES = (N.CPU_TASK, N.NEEDS_PY, N.DEVIATIONS, N.RECORD, "experiments/kjudge_e1b/tests/test_kjudge_cpu_task.py")


@pytest.mark.parametrize("rel", FILES)
def test_public_file_rules(rel):
    b = (ROOT / rel).read_bytes()
    text = b.decode("ascii")
    assert b"\r" not in b
    assert all(len(x) <= 118 for x in text.splitlines()), [i for i, x in enumerate(text.splitlines()) if len(x) > 118]
    banned = "|".join(("neur" + "ips", "ic" + "lr", "ic" + "ml", "tm" + "lr", "aar" + "av", "sh" + "ah\\b",
                       r"users[/\\]", r"(?<![\w%])[a-z]:[/\\][a-z]", "/ho" + "me/", r"\b\d{12}\b", "ar" + "n:aws",
                       r"\b(AKIA|ASIA)[0-9A-Z]{12,}", r"[\w.+-]+@[\w-]+\.[a-z]{2,}"))
    assert not re.search(banned, text, re.I)
    if rel.endswith(".py"):
        assert b.startswith(b"import sys; sys.dont_write_bytecode = True")
    if rel == N.DEVIATIONS:
        assert "pins-deviation" not in text.replace("no pins-deviation block", "")
        assert "paper/" not in text


def test_no_tracked_file_in_the_folder_changed():
    r = subprocess.run(["git", "-C", str(ROOT), "--no-optional-locks", "status", "--porcelain",
                        "--untracked-files=no",
                        "--", "experiments/kjudge_e1b"], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("git unavailable")
    assert r.stdout.strip() == ""

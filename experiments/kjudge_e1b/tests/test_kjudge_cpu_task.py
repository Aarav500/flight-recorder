import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""Tests for kjudge_cpu_task.py, kjudge_linux_port.py and kjudge_needs.py (DEVIATIONS.md section 1). Synthetic
fixtures and the repository's own code files only: no run file or judge result is opened, no AWS, no network. Git
writes happen only in a throwaway repository under pytest's temporary folder. ASCII only.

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
import kjudge_linux_port as P  # noqa: E402
import run_tasks as RT  # noqa: E402
import launch_cpu_aws as L  # noqa: E402

ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
MEM_OK = "MemTotal:       16000000 kB\nMemAvailable:    9000000 kB\nSwapFree:        0 kB\n"


def tree(rel):
    f = ROOT / rel
    return f.read_bytes() if f.is_file() else None


def tree_record():
    """The record HEAD would give once the working tree is committed, so these tests don't depend on the commit order
    (test_record_is_current_with_git_head_and_matches_the_working_tree checks the real one)."""
    untracked = set(N.pinned()[1])
    return {"format": N.RECORD_FORMAT, "commit": "c" * 40, "blobs": {
        p: None if p in untracked else {"sha256_lf": N.sha256_lf(tree(p)), "bytes": len(tree(p))}
        for p in N.record_paths()}}


@pytest.fixture
def record(tmp_path):
    f = tmp_path / "tree_record.json"
    f.write_text(json.dumps(tree_record()))
    return str(f)


def fresh_analysis():
    """A separate copy of analyze_kjudge, so patching it never touches the module other test files import."""
    spec = importlib.util.spec_from_file_location("analyze_kjudge_portcopy", str(KJ / "analyze_kjudge.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def child(code, *args, timeout=600):
    return run_py(["-c", code] + list(args), timeout)


def run_py(args, timeout=600):
    return subprocess.run([sys.executable, "-B"] + [str(a) for a in args], cwd=str(ROOT), env=ENV,
                          capture_output=True, text=True, timeout=timeout)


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
    listed = json.loads((ROOT / "experiments/cpu_runner/launch5_tasks.json").read_text(encoding="utf-8"))
    assert listed[0] == e                                           # the task file is this entry, unchanged


def test_outputs_are_absent_here_so_collect_has_no_conflict():
    for o in N.OUTPUTS:
        assert not (ROOT / o).exists(), o
        assert RT.protected_problem(o) is None


def test_needs_hold_every_pin_the_record_and_the_unpinned_reads():
    need = N.needs()
    pins, untracked = N.pinned()
    assert len(pins) == 27 and len(untracked) == 4
    for p in pins + untracked + (N.PRESPEC, N.PRESPEC_SHA, N.DEVIATIONS, N.RECORD, N.CPU_TASK, N.PORT, N.NEEDS_PY,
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
import kjudge_linux_port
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
    assert "experiments/e1b_primary.py" in got["mods"] and N.PORT in got["mods"] and N.NEEDS_PY in got["mods"]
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
    assert N.bundle_problems(rec) == [] and N.launch_problems() == []
    assert set(rec["blobs"]) == set(N.record_paths())
    for p in N.pinned()[1]:
        assert rec["blobs"][p] is None                 # the untracked pins are not at HEAD, as the freeze requires


def test_bundle_problems_name_a_changed_file_and_a_gap():
    rec = tree_record()
    assert N.bundle_problems(rec) == []
    bad = json.loads(json.dumps(rec))
    bad["blobs"][N.ANALYSIS]["sha256_lf"] = "0" * 64
    assert N.bundle_problems(bad) == ["%s differs from its HEAD blob per the record" % N.ANALYSIS]
    gap = json.loads(json.dumps(rec))
    del gap["blobs"][N.PRESPEC]
    assert N.record_problems(gap) == ["%s has no entry for %s" % (N.RECORD, N.PRESPEC)]
    assert N.record_problems(dict(rec, format="x"))
    assert N.record_problems(dict(rec, commit="HEAD"))


def fake_head(monkeypatch, ancestor=True, at_commit=None, **change):
    """N._git answering from the working tree as if it were committed; change: {path: bytes or None at HEAD};
    at_commit: the same at the commit the record names; ancestor: whether that commit is an ancestor of HEAD."""
    untracked = set(N.pinned()[1])
    rec = (json.dumps(tree_record(), indent=1) + "\n").encode("ascii")

    def git(root, *args):
        if args[0] == "rev-parse":
            return b"c" * 40 + b"\n"
        if args[0] == "merge-base":
            return b"" if ancestor else None
        rev, rel = args[1].split(":", 1)
        if rev == "c" * 40 and rel in (at_commit or {}):
            return at_commit[rel]
        if rel in change:
            return change[rel]
        return rec if rel == N.RECORD else (None if rel in untracked else tree(rel))
    monkeypatch.setattr(N, "_git", git)
    monkeypatch.setattr(N, "load_record", lambda root=None: json.loads(rec))
    real = N.sha256_lf
    on_disk = real(tree(N.RECORD))                      # the record on disk stands for the fake committed one
    monkeypatch.setattr(N, "sha256_lf", lambda b: real(rec) if real(b) == on_disk else real(b))


def test_launch_problems_refuse_a_stale_or_uncommitted_record(monkeypatch):
    """What the launcher runs for cpu5: the record must be HEAD's, now."""
    fake_head(monkeypatch)
    assert N.launch_problems() == []
    monkeypatch.undo()
    for rel, at_head, says in ((N.RECORD, None, "is not committed at HEAD"),
                               (N.RECORD, b"{}\n", "differs from its blob at HEAD"),
                               (N.ANALYSIS, b"changed after the record\n", "%s: record" % N.ANALYSIS),
                               (N.PORT, b"another port\n", "%s at HEAD differs from its pins-added row" % N.PORT),
                               (N.CPU_TASK, None, "%s (pins-added) is not committed at HEAD" % N.CPU_TASK),
                               (N.DEVIATIONS, b"# no block\n", "0 pins-added blocks")):
        fake_head(monkeypatch, **{rel: at_head})
        assert any(says in g for g in N.launch_problems()), (rel, says)
        monkeypatch.undo()
    fake_head(monkeypatch, ancestor=False)
    assert N.launch_problems() == [
        "%s names commit %s, which is not HEAD or an ancestor of HEAD" % (N.RECORD, "c" * 40)]
    monkeypatch.undo()
    fake_head(monkeypatch, at_commit={N.ANALYSIS: b"other\n"})
    got = N.launch_problems()
    assert len(got) == 1 and got[0].startswith("%s: record" % N.ANALYSIS) and "the commit it names" in got[0]


def git(root, *args):
    r = subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t", "-c",
                        "core.autocrlf=false", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
                       + list(args),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def small_bundle(tmp_path, record):
    """A copy of the files the freeze check reads, laid out as the instance unpacks them, with a record of them in the
    record's own place. No run data: a run that got past the guards would stop at the dummy results file."""
    root = tmp_path / "repo"
    for rel in N.record_paths() + (N.RECORD,):
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(Path(record).read_bytes() if rel == N.RECORD else tree(rel))
    for name, text in (("res.json", "{}\n"), ("xb4.json", "{}\n"), ("meminfo", MEM_OK)):
        (tmp_path / name).write_text(text)
    return root


def change_one_byte(f):
    """One letter in the file's header comment, so the changed code still runs."""
    b = f.read_bytes()
    i = b.index(b"DEVIATIONS.md")
    assert b[:i].splitlines()[-1].startswith(b"#")
    f.write_bytes(b[:i] + b"d" + b[i + 1:])


def test_check_head_run_for_real_in_a_throwaway_repository(tmp_path, record):
    """kjudge_needs.py --record and --check-head as the launcher runs them, with real git, in a copy: it passes on a
    current record and refuses an absent input, a CRLF copy of the plan, one byte changed in the tree only, a pinned
    file changed and recorded again, and a record naming another commit. The run data here are empty files."""
    root = small_bundle(tmp_path, record)
    # the untracked pins stay untracked
    kept = [p for p in N.record_paths() if p not in N.pinned()[1]]

    def check():
        r = subprocess.run([sys.executable, "-B", str(root / N.NEEDS_PY), "--check-head"], cwd=str(root), env=ENV,
                           capture_output=True, text=True, timeout=600)
        return r.returncode, r.stdout + r.stderr

    def record_and_commit():
        r = subprocess.run([sys.executable, "-B", str(root / N.NEEDS_PY), "--record"], cwd=str(root), env=ENV,
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr
        git(root, "add", "--", N.RECORD)
        git(root, "commit", "-q", "-m", "record")
    git(tmp_path, "init", "-q", str(root))
    git(root, "add", "--", *kept)
    git(root, "commit", "-q", "-m", "files")
    record_and_commit()
    rc, said = check()
    gone = N.missing(root)
    assert rc == 1 and N.RESULTS_DIR + "/result_phi4_mini.json is missing" in said and len(gone) > 100
    for p in gone:
        if "." in Path(p).name:
            (root / p).parent.mkdir(parents=True, exist_ok=True)
            (root / p).write_bytes(b"")
    assert check()[0] == 0, check()
    plan = (root / N.PRESPEC).read_bytes()
    (root / N.PRESPEC).write_bytes(plan.replace(b"\n", b"\r\n"))
    rc, said = check()
    assert rc == 1 and "%s has CRLF line ends" % N.PRESPEC in said, said
    (root / N.PRESPEC).write_bytes(plan)
    good = (root / N.PORT).read_bytes()
    change_one_byte(root / N.PORT)
    rc, said = check()
    assert rc == 1 and "%s differs from its HEAD blob per the record" % N.PORT in said, said
    (root / N.PORT).write_bytes(good)
    (root / N.RECORD).write_text((root / N.RECORD).read_text().replace(git(root, "rev-parse", "HEAD~1"), "0" * 40))
    git(root, "commit", "-q", "-m", "another commit named", "--", N.RECORD)
    rc, said = check()
    assert rc == 1 and "names commit %s, which is not HEAD or an ancestor" % ("0" * 40) in said, said
    with open(root / N.ANALYSIS, "ab") as f:
        f.write(b"# changed\n")
    git(root, "commit", "-q", "-m", "a pinned file", "--", N.ANALYSIS)
    record_and_commit()
    rc, said = check()
    assert rc == 1 and "%s in the working tree differs from its PRESPEC.md pin" % N.ANALYSIS in said, said


# ------------------------------------------------------------------------------------------ the pins-added block
def test_added_pins_are_the_ports_files_as_they_stand():
    rows, bad = N.added_pins(tree(N.DEVIATIONS).decode("ascii"))
    assert bad == [] and set(rows) == {N.PORT, N.CPU_TASK, N.NEEDS_PY}
    assert N.added_problems(rows, ROOT, tree, set(sum(N.pinned(), ()))) == [] == T.added_pin_problems(ROOT)
    assert not set(rows) & set(sum(N.pinned(), ()))


def test_added_pins_parsing_refuses_anything_else():
    good = ["ADD %s %s 2026-12-21 reason" % (p, "a" * 64) for p in N.ADDED]

    def parse(rows):
        return N.added_pins("x\n```pins-added\n" + "\n".join(rows) + "\n```\n")
    assert parse(good) == ({p: "a" * 64 for p in N.ADDED}, [])
    assert "0 pins-added blocks" in N.added_pins("none")[1][0]
    assert "2 pins-added blocks" in N.added_pins(2 * "```pins-added\n```\n")[1][0]
    assert any("malformed" in b for b in parse(good[:2] + [good[2].replace("a" * 64, "a" * 63)])[1])
    assert any("malformed" in b for b in parse(good[:2] + [good[2].replace(" reason", "")])[1])
    assert any("twice" in b for b in parse(good + good[:1])[1])
    for rows in (good[:2], good + ["ADD experiments/other.py %s 2026-12-21 r" % ("a" * 64)]):
        assert any("not exactly" in b for b in parse(rows)[1])


def test_added_problems_name_each_way_a_file_can_differ():
    sha = {p: N.sha256_lf(tree(p)) for p in N.ADDED}
    assert N.added_problems(sha, ROOT, tree, set()) == []
    one = {N.PORT: sha[N.PORT]}
    assert N.added_problems(one, ROOT, lambda p: None, set()) == ["%s (pins-added) is not committed at HEAD" % N.PORT]
    assert N.added_problems(one, ROOT, lambda p: b"x", set()) == [
        "%s at HEAD differs from its pins-added row" % N.PORT]
    assert N.added_problems({N.PORT: "0" * 64}, ROOT, tree, set())[0].endswith(
        "in the working tree differs from its pins-added row")
    assert N.added_problems({"experiments/none.py": "0" * 64}, ROOT, lambda p: None, set())[0].endswith(
        "does not exist")
    assert "in PRESPEC.md's pins" in N.added_problems(one, ROOT, tree, {N.PORT})[0]


# ------------------------------------------------------------------------------------------ the port, in process
def test_meminfo_parsing():
    def stop(msg):
        raise ValueError(msg)
    assert P.meminfo_kb(MEM_OK, stop) == (9000000, 9000000)
    assert P.meminfo_kb("MemAvailable: 5 kB\nSwapFree: 7 kB\n", stop) == (5, 12)
    for bad in ("MemAvailable: 5 kB\n", "SwapFree: 5 kB\n", "MemAvailable: 5 MB\nSwapFree: 1 kB\n",
                "MemAvailable: x kB\nSwapFree: 1 kB\n", "MemAvailable: 5 kB extra\nSwapFree: 1 kB\n", ""):
        with pytest.raises(ValueError):
            P.meminfo_kb(bad, stop)


def test_patched_memory_gate_keeps_the_thresholds_and_names_the_probe(tmp_path, record):
    A = fresh_analysis()
    mi = tmp_path / "meminfo"
    P.install(A, ROOT, str(mi), record)
    edge = "MemAvailable: %d kB\nSwapFree: %d kB\n" % (A.MEM_PHYS_KB, A.MEM_VIRT_KB - A.MEM_PHYS_KB)
    mi.write_text(edge)
    r = A.wait_for_memory("x", sleep=lambda s: None, max_wait_s=0)
    assert (r["free_physical_kb"], r["free_virtual_kb"]) == (A.MEM_PHYS_KB, A.MEM_VIRT_KB)
    assert r["probe"] == P.PROBE_LABEL and r["waited_s"] == 0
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


def test_patched_git_show_reads_the_record_and_never_git(tmp_path, monkeypatch, record):
    A = fresh_analysis()
    P.install(A, ROOT, "/nonexistent/meminfo", record)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("git called")))
    assert A.git_show_head(N.PRESPEC) == (ROOT / N.PRESPEC).read_bytes()
    assert A.git_show_head(N.pinned()[1][0]) is None                     # untracked pin: not at HEAD
    assert A.git_show_head("experiments/not_a_path.py") is None
    rec = tree_record()
    rec["blobs"][N.ANALYSIS]["sha256_lf"] = "f" * 64
    alt = tmp_path / "rec.json"
    alt.write_text(json.dumps(rec))
    B = fresh_analysis()
    P.install(B, ROOT, "/nonexistent/meminfo", str(alt))
    assert B.git_show_head(N.ANALYSIS) == P.MISMATCH


FREEZE = r"""
import sys, json, types
sys.dont_write_bytecode = True
from pathlib import Path
root, records, stray = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
sys.path[0] = str(Path(root) / "experiments" / "kjudge_e1b")
import kjudge_linux_port as P
import analyze_kjudge as A
orig = (A.freeze_problems, A.pinned_paths, A.git_show_head, A.wait_for_memory, A._finish)
out = {"frozen_set": sorted(A.pinned_paths(A.ROOT))}
for label, record in records:
    A.freeze_problems, A.pinned_paths, A.git_show_head, A.wait_for_memory, A._finish = orig
    P.install(A, root, "/nonexistent/meminfo", record)
    out[label] = A.freeze_problems(A.ROOT)
A.freeze_problems, A.pinned_paths, A.git_show_head, A.wait_for_memory, A._finish = orig
P.install(A, root, "/nonexistent/meminfo", records[0][1])
A.E()
def check(pins):
    return A.module_pin_problems(pins, A.loaded_module_files(), A.ROOT)
out["port_set"] = sorted(A.pinned_paths(A.ROOT))
out["modules"] = check(A.pinned_paths(A.ROOT))
out["modules_frozen_set"] = check(set(out["frozen_set"]))
m = types.ModuleType("stray"); m.__file__ = stray; sys.modules["stray"] = m
out["modules_stray"] = check(A.pinned_paths(A.ROOT))
print(json.dumps(out))
"""


def test_the_guards_see_the_port_and_still_refuse_everything_else(tmp_path, record):
    """One child. The freeze holds on a current record, and fails on a stale one, on one without PRESPEC.md, and on
    one whose port differs. The module-pin check sees the port's two loaded files: it names both when only
    PRESPEC.md's pins are accepted, is clean with the pins-added rows, and still names a stray repository module."""
    recs = [["real", record]]
    for label, path, value in (("analysis", N.ANALYSIS, {"sha256_lf": "f" * 64, "bytes": 1}),
                               ("port", N.PORT, {"sha256_lf": "f" * 64, "bytes": 1}),
                               ("port_gone", N.PORT, None), ("prespec_gone", N.PRESPEC, None),
                               ("deviations_gone", N.DEVIATIONS, None)):
        rec = tree_record()
        rec["blobs"][path] = value
        alt = tmp_path / ("rec_%s.json" % label)
        alt.write_text(json.dumps(rec))
        recs.append([label, str(alt)])
    r = child(FREEZE, ROOT, json.dumps(recs), Path(__file__).resolve())
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["real"] == []
    assert got["analysis"] == ["%s at HEAD differs from its pin" % N.ANALYSIS]
    assert got["port"] == ["%s at HEAD differs from its pins-added row" % N.PORT]
    assert got["port_gone"] == ["%s (pins-added) is not committed at HEAD" % N.PORT]
    assert "%s is not committed at HEAD" % N.PRESPEC in got["prespec_gone"]
    assert any("0 pins-added blocks" in b for b in got["deviations_gone"])
    assert set(got["port_set"]) - set(got["frozen_set"]) == set(N.ADDED)
    assert got["modules_frozen_set"] == ["%s is imported but not pinned" % p for p in sorted((N.PORT, N.NEEDS_PY))]
    assert got["modules"] == []
    assert got["modules_stray"] == [
        "experiments/kjudge_e1b/tests/test_kjudge_cpu_task.py is imported but not pinned"]


def test_no_code_reaches_the_analysis_unseen():
    """No -c, exec, eval or source text in the port or the wrapper: the code that patches the analysis is a file. The
    one importlib line allowed is the wrapper's import of metadata, which reads package versions and loads no code."""
    versions = "from importlib import metadata  # noqa: E402"
    for rel in N.ADDED:
        lines = [ln for ln in tree(rel).decode("ascii").splitlines() if not ln.lstrip().startswith("#")]
        assert lines.count(versions) == (1 if rel.endswith("/kjudge_cpu_task.py") else 0), rel
        text = "\n".join(ln for ln in lines if ln != versions)
        assert not re.search(r"\bexec\(|\beval\(|(?<!re\.)\bcompile\(|[\"']-c[\"']|\brunpy\b|\bimportlib\b|"
                             r"__file__\s*=[^=]|del .*__file__", text), rel


# ------------------------------------------------------------------------------------------ end to end (fixture)
def test_port_end_to_end_on_the_fixture_changes_no_number(tmp_path, record):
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
    r = run_py([ROOT / N.PORT, mi, record] + argv)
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
    assert "at commit %s; the record's own LF SHA-256 %s)" % ("c" * 40, N.sha256_lf(Path(record).read_bytes())
                                                              ) in port_lines[0]
    for rel in N.ADDED:
        assert "%s %s" % (rel.rsplit("/", 1)[1], N.sha256_lf(tree(rel))) in port_lines[0]

    def body(lines):
        return [x for x in lines if "run on the AWS CPU runner" not in x and "memory checks (rule 0.5)" not in x]
    assert body(pr) == body(rr)
    mem = json.loads((po / "inputs.json").read_text(encoding="ascii"))["memory"]
    assert len(mem) >= 3
    assert all(m["probe"] == P.PROBE_LABEL and m["free_physical_kb"] == 9000000 and
               m["free_virtual_kb"] == 9000000 for m in mem)


def test_port_in_real_mode_passes_the_freeze_and_module_pin_checks(tmp_path, record):
    """The port started as on the instance, real mode (no --fixture), with dummy results and xb4 files so it stops at
    their pinned hash, before it opens anything under runs/. Reaching that check means the freeze (through the
    record) and the module-pin check both held."""
    (tmp_path / "res.json").write_text("{}\n")
    (tmp_path / "xb4.json").write_text("{}\n")
    mi = tmp_path / "meminfo"
    mi.write_text(MEM_OK)
    r = run_py([ROOT / N.PORT, mi, record, "--run-id", "kjudge_e1b_a2",
                "--e1b-results", tmp_path / "res.json", "--xb4", tmp_path / "xb4.json",
                "--out", tmp_path / "out", "--derived", tmp_path / "der"])
    assert r.returncode == 1, (r.stdout, r.stderr)
    assert "e1b_primary_results.json LF SHA-256 is not the pinned" in r.stderr, r.stderr
    assert "freeze" not in r.stderr and "not pinned" not in r.stderr
    assert not (tmp_path / "out").exists() and not (tmp_path / "der").exists()


def one_byte_and_recorded(root):
    change_one_byte(root / N.PORT)
    rec = json.loads((root / N.RECORD).read_text())
    rec["blobs"][N.PORT]["sha256_lf"] = N.sha256_lf((root / N.PORT).read_bytes())
    (root / N.RECORD).write_text(json.dumps(rec))


def one_record_entry(root):
    rec = json.loads((root / N.RECORD).read_text())
    sha = rec["blobs"][N.PORT]["sha256_lf"]
    rec["blobs"][N.PORT]["sha256_lf"] = ("0" if sha[0] != "0" else "1") + sha[1:]
    (root / N.RECORD).write_text(json.dumps(rec))


@pytest.mark.parametrize("what, change, named", [
    ("nothing", lambda root: None, None),
    ("one byte of the port", lambda root: change_one_byte(root / N.PORT), N.PORT),
    ("one byte of the port, recorded as HEAD's", one_byte_and_recorded, N.PORT),
    ("one byte of the wrapper", lambda root: change_one_byte(root / N.CPU_TASK), N.CPU_TASK),
    ("one entry of the record", one_record_entry, N.PORT)], ids=lambda v: v if isinstance(v, str) else "")
def test_a_changed_byte_or_record_entry_refuses_a_real_run(tmp_path, monkeypatch, record, what, change, named):
    """Real files, changed in a copy of the bundle. kjudge_cpu_task.main refuses before it starts anything, and the
    port, started anyway as its own process, is refused by the analysis's freeze check. The unchanged copy gets past
    both and stops at the dummy results file, so no refusal comes from the copy itself."""
    root = small_bundle(tmp_path, record)
    change(root)
    started = []
    monkeypatch.setattr(T.N, "missing", lambda r=None: [])                 # the copy holds no run data, on purpose
    monkeypatch.setattr(T, "env_problems", lambda r: [])

    def run(cmd, **kw):
        started.append(cmd)
        return type("R", (), {"returncode": 0})()
    rc = T.main([], root=root, plat="linux", run=run)
    r = subprocess.run([sys.executable, "-B", str(root / N.PORT), str(tmp_path / "meminfo"), N.RECORD,
                        "--run-id", "kjudge_e1b_a2", "--e1b-results", str(tmp_path / "res.json"),
                        "--xb4", str(tmp_path / "xb4.json"), "--out", str(tmp_path / "out"),
                        "--derived", str(tmp_path / "der")], cwd=str(root), env=ENV, capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 1, (r.stdout, r.stderr)
    assert not (tmp_path / "out").exists() and not (tmp_path / "der").exists()
    past_the_guards = "e1b_primary_results.json LF SHA-256 is not the pinned" in r.stderr
    if named is None:
        assert rc == 0 and len(started) == 1 and past_the_guards, r.stderr
    else:
        assert rc == 7 and started == [] and not past_the_guards
        assert "%s " % named in r.stderr and "differs from its pins-added row" in r.stderr, r.stderr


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
    monkeypatch.setattr(T.N, "load_record", lambda root=None: tree_record())
    monkeypatch.setattr(T, "added_pin_problems", lambda root: ["x differs from its pins-added row"])
    assert T.main([], plat="linux", run=_no_run) == 7
    assert "not the ones DEVIATIONS.md pins" in capsys.readouterr().err
    monkeypatch.setattr(T.N, "bundle_problems", lambda rec, root=None: ["x differs from its HEAD blob"])
    assert T.main([], plat="linux", run=_no_run) == 7
    assert "the bundle is not HEAD" in capsys.readouterr().err
    assert T.main([], plat="win32", run=lambda *a, **k: type("R", (), {"returncode": 0})()) == 0   # no record check


def test_main_commands_and_exit_codes(monkeypatch):
    monkeypatch.setattr(T.N, "load_record", lambda root=None: tree_record())
    seen = []

    def run(cmd, **kw):
        seen.append((cmd, kw))
        return type("R", (), {"returncode": 2})()
    assert T.main([], plat="linux", run=run) == 2
    assert seen[-1][0] == [sys.executable, "-B", str(ROOT / N.PORT), "/proc/meminfo", N.RECORD,
                           "--run-id", "kjudge_e1b_a2"]
    assert seen[-1][1]["cwd"] == str(ROOT)
    assert T.main([], plat="win32", run=run) == 2
    assert seen[-1][0] == [sys.executable, "-B", str(ROOT / N.ANALYSIS), "--run-id", "kjudge_e1b_a2"]


# ------------------------------------------------------------------------------------------ files
FILES = (N.CPU_TASK, N.PORT, N.NEEDS_PY, N.DEVIATIONS, N.RECORD,
         "experiments/kjudge_e1b/tests/test_kjudge_cpu_task.py")


@pytest.mark.parametrize("rel", FILES)
def test_public_file_rules(rel):
    b = (ROOT / rel).read_bytes()
    text = b.decode("ascii")
    assert b"\r" not in b
    long = [i for i, x in enumerate(text.splitlines(), 1) if len(x) > 118 and not x.startswith("ADD experiments/")]
    assert not long, long
    banned = "|".join(("neur" + "ips", "ic" + "lr", "ic" + "ml", "tm" + "lr", "aar" + "av", "sh" + "ah\\b",
                       r"users[/\\]", r"(?<![\w%])[a-z]:[/\\][a-z]", "/ho" + "me/", r"\b\d{12}\b", "ar" + "n:aws",
                       r"\b(AKIA|ASIA)[0-9A-Z]{12,}", r"[\w.+-]+@[\w-]+\.[a-z]{2,}"))
    assert not re.search(banned, text, re.I)
    if rel.endswith(".py"):
        assert b.startswith(b"import sys; sys.dont_write_bytecode = True")
    if rel == N.DEVIATIONS:
        assert "```pins-deviation" not in text
        assert "paper/" not in text


def test_no_tracked_file_in_the_folder_changed():
    r = subprocess.run(["git", "-C", str(ROOT), "--no-optional-locks", "status", "--porcelain",
                        "--untracked-files=no",
                        "--", "experiments/kjudge_e1b"], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("git unavailable")
    assert r.stdout.strip() == ""

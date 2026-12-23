import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""The frozen guards on the real cache, in a tree that holds only the bundled files, with git's real answers behind
the stand-in. The memory rule is replaced by a stop, and it comes before the first gate that computes anything, so no
run is scored and no cache array is loaded: only hashes and the guards' own text checks run."""
import json
import re
import subprocess

import pytest

import phasec_needs
from conftest import REPO, N, T, child_env, fake_git, write

GUARD = """import runpy, sys; sys.dont_write_bytecode = True
sys.path[:0] = ["experiments/c7_completion_monitors", "experiments", "experiments/c13_cache"]
import c7_common, load
def stop(*a, **k):
    raise SystemExit("made-up stop at the memory rule")
def never(*a, **k):
    raise RuntimeError("a cache array was asked for")
c7_common.wait_for_memory, load.load = stop, never
sys.argv = sys.argv[1:]
sys.path[0:0] = [sys.argv[0].rsplit("/", 1)[0]]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
STATUS = """import json, sys; sys.dont_write_bytecode = True
from pathlib import Path
sys.path[:0] = ["experiments/c22_usd0_fr4_fr6", "experiments/c20_metric_panel", "experiments/c13_cache"]
import c22_common as K, load as L
def never(*a, **k):
    raise RuntimeError("a cache array was asked for")
L.load = never
pre = K.prespec_check()
import c20_run as R
xb = json.loads(Path(R.XB11_REL).read_text(encoding="utf-8"))
print(json.dumps({"m5": K.m5_status(pre["frozen_utc"]), "c14": R.c14_anchors(R.REPO, L.index(Path(R.CACHE_OUT)))[1],
                  "xb11_code": xb["code_sha256"] == L.file_sha256_lf(R.XB11_CODE_REL)}))
"""


@pytest.fixture
def real(tree):
    """The tree with the real cache and stored results in place of the made-up ones, and real git's answers."""
    gone = [p for p in N.STORED + N.UNTRACKED if not (REPO / p).is_file()]
    if gone:
        pytest.skip("not in this checkout: %s" % ", ".join(gone[:4]))
    for p in N.STORED + N.UNTRACKED:
        write(tree / p, (REPO / p).read_bytes())
    base = fake_git(tree)
    if N._git(REPO, "log", "-1", "--format=%H", "--", N.PRESPECS[0]) in (None, b""):
        pytest.skip("a checkout without the history")

    def git(root, *a):
        guards = a[0] == "log" or (a[0] == "show" and not a[1].startswith(("HEAD:", "a" * 40)))
        return N._git(REPO, *a) if guards else base(root, *a)
    N.write_record(tree, git)
    s = child_env(tree)
    assert s.problems(N.load_record(tree)) == []
    yield tree, s
    s.close()


@pytest.mark.parametrize("task, passes", [("c19", 5), ("c18", 7), ("c20", 6), ("c21", 5)])
def test_the_real_guards_pass_on_the_bundled_files(real, task, passes):
    tree, standins = real
    s = T.STEPS[task][-1 if task == "c19" else 0]
    write(tree.parent / "guard.py", GUARD)
    r = subprocess.run([sys.executable, "-X", "utf8", "-B", str(tree.parent / "guard.py"), s["script"]] + s["args"],
                       cwd=str(tree), env=standins.env, capture_output=True, text=True, encoding="utf-8",
                       stdin=subprocess.DEVNULL)
    out = N.LANE_OUT[task][0]
    said = r.stdout + r.stderr
    # C20 writes its gate file only at a failed gate or at the end, so its printed lines are read
    lines = (r.stdout if task == "c20" else (tree / out / "gates_rerun.txt").read_text(encoding="utf-8")).splitlines()
    g0 = [ln for ln in lines if re.match(r"(\[ *\d+s\])? *G0", ln)]
    assert r.returncode != 0 and "made-up stop at the memory rule" in said + "\n".join(lines), said[-2000:]
    assert len(g0) == passes and all(re.search(r" (ok|pass|PASS)[ :]", ln)
                                       and not re.search(r"\bFAIL\b", ln) for ln in g0), "\n".join(lines)
    assert not any("XB4" in ln or "26 of 26" in ln for ln in lines)                 # nothing was scored
    assert T.files_under(tree, out) == ([] if task == "c20" else [out + "/gates_rerun.txt"])
    asked = standins.take()
    assert {a["program"] for a in asked} == {"git"} and not [a for a in asked if a["refused"]]


def test_c22s_guard_and_what_c20_and_c22_would_leave_out_without_a_word(real):
    """C22's pre-spec check, M5's own condition (C18 frozen first), C14's onset row for C20, and XB11's code hash."""
    tree, standins = real
    write(tree.parent / "status.py", STATUS)
    r = subprocess.run([sys.executable, "-X", "utf8", "-B", str(tree.parent / "status.py")], cwd=str(tree),
                       env=standins.env, capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.splitlines()[-1])
    assert got["m5"][0] is True and got["c14"].startswith("used: ") and got["xb11_code"] is True, got
    assert not [a for a in standins.take() if a["refused"]]


def test_the_cache_files_are_the_ones_the_gate_record_names():
    if not (REPO / N.UNTRACKED[-1]).is_file():
        pytest.skip("a checkout without the cache")
    text = (REPO / phasec_needs.CACHE_OUT / "gates.txt").read_text(encoding="utf-8")
    assert text.splitlines()[-1] == "ALL PASS" and all(p.rsplit("/", 1)[1] in text for p in phasec_needs.CACHE_NPZ)

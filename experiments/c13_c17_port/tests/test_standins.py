import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""The git and powershell stand-ins, as real processes, and the frozen code that asks them, unpatched."""
import json
import os
import subprocess

import pytest

import phaseb_needs as N
import phaseb_task as T
import standin_git
import standin_powershell
from conftest import FREEZE, FREEZE_TIME, MAKE, REPO, rerecord, write


@pytest.fixture
def standins(tree):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    s = T.StandIns(tree, env, MAKE, {"meminfo": str(tree.parent / "meminfo"),
                                     "overcommit": str(tree.parent / "overcommit")})
    yield s
    s.close()


def ask(s, *args, cwd=None):
    """One request, made the way the frozen code makes it: a bare program name, found on PATH, in a child process."""
    code = ("import subprocess, sys\nr = subprocess.run(sys.argv[1:], capture_output=True)\n"
            "sys.stdout.buffer.write(r.stdout); sys.exit(r.returncode)")
    return subprocess.run([sys.executable, "-B", "-c", code] + list(args), capture_output=True, env=s.env,
                          cwd=str(cwd or s.root))


def test_git_answers_the_frozen_forms(standins):
    root, rel = str(standins.root), N.C15 + "/PRESPEC.md"
    lf = (standins.root / rel).read_bytes().replace(b"\r\n", b"\n")
    assert standins.problems(N.load_record(standins.root)) == []
    r = ask(standins, "git", "-C", root, "log", "-1", "--format=%H", "--", rel)
    assert r.returncode == 0 and r.stdout.split() == [FREEZE.encode()]
    r = ask(standins, "git", "-C", root, "log", "-1", "--format=%H %cI", "--", rel)
    assert r.stdout.split() == [FREEZE.encode(), FREEZE_TIME.encode()]
    r = ask(standins, "git", "-C", root, "show", "%s:%s" % (FREEZE, rel))
    assert r.returncode == 0 and r.stdout == lf                                     # exact bytes, LF line ends
    commit, job = N.TRACE_BLOBS[2]
    r = ask(standins, "git", "show", "%s:%s" % (commit[:7], job))                   # d3_trace's form: cwd, no -C
    assert r.returncode == 0 and r.stdout == (standins.root / job).read_bytes().replace(b"\r\n", b"\n")
    asked = standins.take()
    assert len(asked) == 4 and all(a["refused"] is None and a["times"] == 1 for a in asked)
    assert standins.take() == []


def test_git_refuses_everything_else(standins):
    root, rel = str(standins.root), N.C15 + "/PRESPEC.md"
    for args in (["status"], ["-C", root, "status"], ["-C", root, "log", "-1", "--format=%H", "--", "README.md"],
                 ["-C", root, "log", "--format=%H", "--", rel], ["-C", root, "show", "HEAD:" + rel],
                 ["-C", root, "show", "c" * 40 + ":" + rel], ["-C", root, "show", FREEZE[:6] + ":" + rel],
                 ["-C", root, "cat-file", "blob", "HEAD:" + rel], ["-C"], [],
                 ["-C", str(standins.root.parent), "log", "-1", "--format=%H", "--", rel]):
        r = ask(standins, "git", *args)
        assert r.returncode == 128 and r.stdout == b"", args
    r = ask(standins, "git", "show", "%s:%s" % (FREEZE, rel), cwd=standins.root.parent)
    assert r.returncode == 128
    assert all(a["refused"] for a in standins.take())


def test_git_never_serves_a_file_that_is_not_the_blob(standins):
    rel = N.C15 + "/PRESPEC.md"
    write(standins.root / rel, (standins.root / rel).read_bytes() + b"x")
    r = ask(standins, "git", "-C", str(standins.root), "show", "%s:%s" % (FREEZE, rel))
    assert r.returncode == 128 and r.stdout == b""
    (standins.root / N.RECORD).unlink()
    assert ask(standins, "git", "-C", str(standins.root), "log", "-1", "--format=%H", "--", rel).returncode == 128


def test_the_stand_in_equals_real_git_byte_for_byte(tmp_path, capfdbinary):
    """On this repository: the same bytes for every request the six guards and the trace make."""
    if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", N.TRACE_BLOBS[0][0]],
                      capture_output=True).returncode:
        pytest.skip("a checkout without the history")
    log, show = N._guard_answers(REPO, N._git)
    write(tmp_path / "r.json", json.dumps({"log": log, "show": show}))
    write(tmp_path / "s.json", json.dumps({"record": str(tmp_path / "r.json"), "root": str(REPO),
                                           "log": str(tmp_path / "l")}))
    asks = [["log", "-1", f, "--", p] for p in N.PRESPECS for f in standin_git.FORMATS]
    asks += [["show", "%s:%s" % (log[p]["commit"], p)] for p in N.PRESPECS]
    asks += [["show", "%s:%s" % (c, p)] for c, p in N.TRACE_BLOBS]
    for a in asks:
        real = subprocess.run(["git", "-C", str(REPO)] + a, capture_output=True)
        out, why = standin_git.answer(["-C", str(REPO)] + a, {"log": log, "show": show}, str(REPO), "")
        assert why is None and real.returncode == 0 and out == real.stdout, a
    assert len(asks) == 39


def test_powershell_answers_c16s_command_only(standins):
    src = (REPO / N.C16 / "c16_run.py").read_text(encoding="utf-8")
    assert '"Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,FreeVirtualMemory | "' in src
    assert standin_powershell.ASKED[-1].startswith("Get-CimInstance Win32_OperatingSystem | Select-Object Free")
    r = ask(standins, "powershell", *standin_powershell.ASKED)
    assert r.returncode == 0
    assert json.loads(r.stdout) == {"FreePhysicalMemory": 12000000, "FreeVirtualMemory": 13000000}
    assert ask(standins, "powershell", "-Command", "Get-Date").returncode == 1
    write(standins.root.parent / "meminfo", "nothing here\n")
    r = ask(standins, "powershell", *standin_powershell.ASKED)
    assert r.returncode == 1 and r.stdout == b""                                    # C16 reads that as no free memory
    assert [bool(a["refused"]) for a in standins.take()] == [False, True, True]


def test_memory_numbers(tmp_path):
    m = write(tmp_path / "m", "MemAvailable: 100 kB\nSwapFree: 5 kB\nCommitLimit: 90 kB\nCommitted_AS: 30 kB\n")
    for mode, want in (("0", (100, 105)), ("1", (100, 105)), ("2", (100, 60))):
        assert standin_powershell.free_kb(m, write(tmp_path / "o", mode + "\n")) == want


GUARDS = {      # the frozen guard of each lane, called as its driver calls it, in the lane's own process
    N.CACHE: "import extract as X; r, c = X.cache_prespec(); print(r['sha256_lf'], c)",
    N.C13: "import c13rd_common as K; r = K.prespec_check(); print(r['sha256_lf'], r['commit'])",
    N.C14: "import c14_run as R\n"
           "ok, _, h = R.g0_hash(); assert ok\nok, _, got = R.g0b_committed(); assert ok\n"
           "ok, d = R.g0c_code(); assert ok, d\nprint(h, got[R.PRESPEC_REL]['commit'])",
    N.C15: "import c15_common as C; r = C.prespec_check(); print(r['sha256_lf'], r['commit'])",
    N.C16: "import c16_run as R; c = R.git_committed(R.PRESPEC_REL); assert c['committed'] == %r\n"
           "assert R.git_committed(R.PRESPEC_REL.replace('.md', '.sha256'))\n"
           "p, v = R.memory_gb(); assert (round(p, 2), round(v, 2)) == (11.44, 12.4), (p, v)\n"
           "print(c['sha256_lf'], c['commit'])" % FREEZE_TIME,
    N.C17: "import c17_common as K; r = K.prespec_check(); r = r if isinstance(r, dict) else r[0]\n"
           "print(r['sha256_lf'], r.get('commit', '%s'))" % FREEZE,
}


def guard(s, lane):
    code = "import sys; sys.dont_write_bytecode = True; sys.path.insert(0, %r)\n" % str(s.root / lane) + GUARDS[lane]
    return subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", code], capture_output=True, text=True, env=s.env,
                          cwd=str(s.root), encoding="utf-8")


@pytest.mark.parametrize("lane", N.LANES)
def test_each_frozen_guard_passes_unpatched_and_still_refuses(standins, lane):
    """The guard passes through the stand-ins with nothing patched; it refuses once the record names another blob,
    and it refuses a changed code file, so the port has not weakened it."""
    sha = N.sha256_lf((standins.root / lane / "PRESPEC.md").read_bytes())
    r = guard(standins, lane)
    assert r.returncode == 0 and r.stdout.split()[-2:] == [sha, FREEZE], r.stderr[-1500:]
    asked = standins.take()
    assert asked and not any(a["refused"] for a in asked)
    assert {a["asked"][-1] for a in asked if a["program"] == "git" and a["asked"][0] == "log"} >= {
        lane + "/PRESPEC.md", lane + "/PRESPEC.sha256"}
    rec = N.load_record(standins.root)
    for e in rec["show"]:
        if e["path"] == lane + "/PRESPEC.md":
            e["sha256"] = "0" * 64
    write(standins.root / N.RECORD, json.dumps(rec))
    assert guard(standins, lane).returncode != 0
    rerecord(standins.root)
    if lane != N.C16:                                       # C16 compares its code in g0_checks, which needs a cache
        f = standins.root / lane / N.LANE_CODE[lane][-1]
        write(f, f.read_bytes() + b"# x\n")
        assert guard(standins, lane).returncode != 0


def test_no_git_at_all_stops_every_guard(standins):
    """What the runner has without the port: the reason it exists."""
    standins.env["PATH"] = os.path.dirname(sys.executable)
    r = guard(standins, N.C15)
    assert r.returncode != 0 and "not committed as it stands" in r.stderr

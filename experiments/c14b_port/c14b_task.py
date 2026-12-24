import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# The one task of launch c14b on the AWS CPU runner: C14b's frozen run.py --run, unchanged, started once. Before it:
# every file is the one c14b_head_record.json names, Python and the packages are the pinned versions, and nothing was
# written by an earlier try. After it: its five files are there, its two scripts agreed, and nothing else changed. It
# reads no count, p value or verdict, and prints none: what run.py prints goes to out/c14b/run.log.
#
# Exit codes: 7 refused before the command, 8 a check failed after it exited 0, otherwise run.py's own. A record that
# still says "running" means the machine stopped it. Use no output whose record doesn't say "done".
#
#     python -B experiments/c14b_port/c14b_task.py
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import shlex  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from importlib import metadata  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import c14b_needs as N  # noqa: E402

COMMAND = ["-X", "utf8", "-B", N.RUN_PY, "--run"]   # PRESPEC.md section 10's command; -X utf8 fixes the encoding
FILES = tuple("%s/%s" % (N.OUT, n) for n in ("STARTED.json", "c14b_core.json", "comparison.json", "recheck.json",
                                             "summary.txt"))
EXIT_REFUSED, EXIT_CHECK = 7, 8


def linux_program(folder, script, conf):
    p = Path(folder) / "git"
    p.write_text('#!/bin/sh\nexec %s -I -B %s %s "$@"\n' % tuple(shlex.quote(str(x)) for x in (
        sys.executable, script, conf)), encoding="utf-8", newline="\n")
    p.chmod(0o755)


def tree_state(root):
    """{path: (size, mtime)} of every file outside this task's own folder."""
    out = {}
    for p in root.rglob("*"):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and not rel.startswith(N.TASK_OUT + "/"):
            st = p.stat()
            out[rel] = (st.st_size, st.st_mtime_ns)
    return out


def before(root, plat):
    """Why run.py may not start; [] when it may."""
    try:
        rec = N.load_record(root)
    except (OSError, ValueError) as e:
        return ["%s is unreadable (%s)" % (N.RECORD, type(e).__name__)]
    bad = N.file_problems(rec, root) or N.pin_problems(root)
    if (root / N.OUT).exists():
        bad.append("%s exists before the run" % N.OUT)
    if "C14B_ROOT" in os.environ:
        bad.append("C14B_ROOT is set, and it's for the plan's tests only")
    if not plat.startswith("linux"):
        bad.append("this is for the AWS machine; on %s run the frozen command itself" % plat)
    if platform.python_version() != N.PYTHON:
        bad.append("Python is %s, not %s" % (platform.python_version(), N.PYTHON))
    for w in N.WITH:
        name, want = w.split("==")
        try:
            got = metadata.version(name)
        except metadata.PackageNotFoundError:
            got = None
        if got != want:
            bad.append("%s is %s, not %s" % (name, got, want))
    return bad


def after(root, rc, was, asked):
    """Why the run doesn't count; [] when it does. Of the results only comparison.json's "agree" is read."""
    if rc != 0:
        return ["run.py exited %d" % rc]
    now = tree_state(root)
    changed = {p for p in set(was) | set(now) if was.get(p) != now.get(p)}
    bad = ["%s was not written" % p for p in FILES if p not in changed]
    bad += ["%s was written, changed or removed too" % p for p in sorted(changed - set(FILES))]
    bad += ["run.py asked git for something the stand-in refuses: %s" % a["asked"] for a in asked if a["refused"]]
    if not bad:
        try:
            agree = json.loads((root / N.OUT / "comparison.json").read_text(encoding="utf-8"))["agree"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            return ["comparison.json is unreadable (%s)" % type(e).__name__]
        bad += [] if agree is True else ["comparison.json doesn't say that the two scripts agree"]
    return bad


def main(root=None, plat=None, make=linux_program):
    """The arguments are for the tests: a made-up repository, another platform name, a git.exe."""
    root = Path(root or N.ROOT).resolve()
    out = root / N.TASK_OUT
    say = lambda s: print("[c14b_task] " + s, flush=True)  # noqa: E731
    if (out / "record.json").exists():
        say("REFUSED (exit %d): a record of an earlier try exists" % EXIT_REFUSED)
        return EXIT_REFUSED
    out.mkdir(parents=True, exist_ok=True)
    utc = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())  # noqa: E731
    r = {"task": N.TASK_ID, "state": "checking", "rc": None, "why": [], "started_utc": utc(), "ended_utc": None,
         "command": ["python"] + COMMAND, "git_note": "No git ran here. run.py asked standin_git.py, which answers "
         "from c14b_head_record.json; the launcher compared that with real git before the launch."}

    def save(**kw):
        r.update(kw)
        with open(out / "record.json", "w", encoding="ascii", newline="\n") as f:
            f.write(json.dumps(r, indent=1) + "\n")

    def finish(state, rc, why=()):
        save(state=state, rc=rc, why=list(why), ended_utc=utc(), outputs={
            p: N.sha256((root / p).read_bytes()) for p in FILES if (root / p).is_file()})
        for w in why:
            say("%s: %s" % (state.upper(), w))
        say("%s, exit %d" % (state, rc))
        return rc

    bad = before(root, plat or sys.platform)
    if bad:
        return finish("refused", EXIT_REFUSED, bad)
    bindir = Path(tempfile.mkdtemp(prefix="c14b_bin_", dir=str(root.parent)))
    try:
        conf, log = bindir / "settings.json", bindir / "requests.jsonl"
        conf.write_text(json.dumps({"record": str(root / N.RECORD), "root": str(root), "folder": str(root / N.PLAN),
                                    "log": str(log)}), encoding="utf-8")
        make(bindir, root / N.GIT_PY, conf)
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
                   PATH=str(bindir) + os.pathsep + os.environ.get("PATH", ""))
        rec = N.load_record(root)
        save(state="running", commit=rec["commit"], record_sha256_lf=N.sha256_lf((root / N.RECORD).read_bytes()),
             versions=dict({w.split("==")[0]: w.split("==")[1] for w in N.WITH}, python=platform.python_version(),
                           system=platform.system(), machine=platform.machine()))
        say("checks passed at commit %s; starting the frozen run" % rec["commit"][:12])
        was, t0 = tree_state(root), time.time()
        with open(out / "run.log", "wb") as f:
            rc = subprocess.run([sys.executable] + COMMAND, cwd=str(root), env=env, stdin=subprocess.DEVNULL,
                                stdout=f, stderr=subprocess.STDOUT).returncode
        asked = [json.loads(ln) for ln in log.read_text(encoding="ascii").splitlines()] if log.is_file() else []
        save(git_requests=asked, wall_s=round(time.time() - t0, 1), peak_rss_mb=peak_mb())
        bad = after(root, rc, was, asked)
        return finish("failed", rc or EXIT_CHECK, bad) if bad else finish("done", 0)
    finally:
        shutil.rmtree(bindir, ignore_errors=True)


def peak_mb():
    """run.py's peak resident memory; None on Windows."""
    try:
        import resource
    except ImportError:
        return None
    return round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0, 1)


if __name__ == "__main__":
    raise SystemExit(main())

import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# The one task of launch repla on the AWS CPU runner: the replication's frozen analyze_repl.py, unchanged, started
# once. Before it: every file is the one repla_head_record.json names, both Pythons and the packages are the pinned
# versions, the free-memory question gets an answer, and nothing was written by an earlier try. After it: only the
# analysis's own files are new. It prints no p value, no verdict and no count from the report, which goes to
# out/repla/run.log. The one count it repeats is how many runs are owed, when the analysis stops for that.
#
# Exit codes: 7 refused before the command; 8 a check failed after it exited 0; 9 the analysis stopped because a run
# has to be launched or replaced first, before any detector value; otherwise the analysis's own. A record that still
# says "checking" or "running" means the machine stopped it. Use no output whose record doesn't say "done".
#
#     python -B experiments/repl_port/repla_task.py
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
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
import repla_needs as N  # noqa: E402

COMMAND = ["-X", "utf8", "-B", N.ANALYSIS]          # analyze_repl.py's own command; -X utf8 fixes the encoding
REPORT, RESULTS, SEALED = (N.OUT + "/" + n for n in ("repl_primary_k0.txt", "repl_primary_k0.json",
                                                     "repl_sealed_k0.json"))
MEMORY = ("$o = Get-CimInstance Win32_OperatingSystem; Write-Output \"$($o.FreePhysicalMemory) "
          "$($o.FreeVirtualMemory)\"")              # the analysis's question, word for word
RUNS_FIRST = re.compile(r"^REFUSED: (\d+) replacement\(s\) needed and allowed and (\d+) main run\(s\) not launched",
                        re.M)
REFUSAL = re.compile(r"^(?:REFUSED|PROVENANCE FAILURE): ", re.M)
EXIT_REFUSED, EXIT_CHECK, EXIT_RUNS_FIRST = 7, 8, 9


def linux_programs(folder, programs):
    """One shell script per name: it runs this Python on the given script and first arguments, then the caller's."""
    for name, argv in programs.items():
        p = Path(folder) / name
        p.write_text("#!/bin/sh\nexec %s -I -B %s \"$@\"\n" % (shlex.quote(sys.executable), " ".join(
            shlex.quote(str(a)) for a in argv)), encoding="utf-8", newline="\n")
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


def uv_on_path(env):
    """The runner keeps uv outside PATH and names it in UV; the frozen gate calls a bare `uv`."""
    uv = env.get("UV")
    if shutil.which("uv", path=env.get("PATH")) is None and uv and os.path.isfile(uv):
        env["PATH"] = os.path.dirname(os.path.abspath(uv)) + os.pathsep + env.get("PATH", "")


def before(root, plat):
    """Why the analysis may not start; [] when it may."""
    try:
        rec = N.load_record(root)
    except (OSError, ValueError) as e:
        return ["%s is unreadable (%s)" % (N.RECORD, type(e).__name__)]
    bad = N.file_problems(rec, root) or N.pin_problems(root)
    if (root / N.OUT).exists():
        bad.append("%s exists before the run" % N.OUT)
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


def ask(argv, env):
    """What a program prints, or "" when it can't be run or fails."""
    exe = shutil.which(argv[0], path=env["PATH"])
    if exe is None:
        return ""
    try:
        r = subprocess.run([exe] + argv[1:], capture_output=True, text=True, env=env, timeout=600,
                           stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def helpers(env):
    """(the free memory in KB as the analysis will read it, what's wrong with it or with the runs' own Python)."""
    said, bad = ask(["powershell", "-NoProfile", "-Command", MEMORY], env), []
    free = [int(x) for x in said.split()] if re.fullmatch(r"\d+ \d+", said) else None
    if free is None:
        bad.append("the free-memory question gets no answer")
    got = ask(["uv", "run", "--no-project", "--python", N.GATE_PYTHON, "--managed-python", "--no-python-downloads",
               "python", "-I", "-B", "-c", "import platform; print(platform.python_version())"], env)
    if got != N.GATE_PYTHON:
        bad.append("uv can't run Python %s without a download" % N.GATE_PYTHON)
    return free, bad


def error_text(log):
    """The program's own refusal, or the last line of a traceback. Never another line of the log: after a crash the
    last one can be a line of the report."""
    at = [m.start() for m in REFUSAL.finditer(log)]
    if at:
        return ": " + log[at[-1]:].strip()[:600]
    last = (log.strip().splitlines() or [""])[-1]
    if "Traceback (most recent call last):" in log and re.match(r"[A-Za-z_.]*(Error|Exception|Interrupt)\b", last):
        return ": " + last[:300]
    return ", and its last line isn't an error message"


def unasked(rec, asked):
    """The record's requests that the stand-in didn't log with the expected answer. The program makes all of them
    before it can say that runs are owed, but for E1b's results file. A stand-in that died before it logged shows up
    here."""
    want = {(q, "answered") for q in rec["answers"] if q != "show HEAD:" + N.E1B_RESULTS}
    want |= {(q, "absent") for q in rec["absent"]}
    return sorted(q for q, how in want - {(" ".join(a["asked"]), a["how"]) for a in asked})


def after(root, rc, was, asked, log, rec):
    """(why the run doesn't count, whether that's only because runs are owed first). Of the results it reads only
    whether they're the registered run's (k = 0, not a made-up fixture)."""
    now = tree_state(root)
    changed = {p for p in set(was) | set(now) if was.get(p) != now.get(p)}
    # whatever the exit code: a run whose template or lock got no answer is set aside, and would look like one owed
    bad = ["the analysis asked git for something the stand-in refuses: %s" % a["asked"] for a in asked
           if a["how"] not in ("answered", "absent")]
    owed = RUNS_FIRST.search(log) if rc == 1 else None
    if rc == 0 or owed:
        bad += ["git never answered: %s" % q for q in unasked(rec, asked)]
    if rc != 0:
        bad += ["%s was written, changed or removed" % p for p in sorted(changed)]
        if owed and not bad:
            return ["%s replacement(s) and %s main run(s) have to be launched before the analysis; it stopped before "
                    "any detector value" % owed.groups()], True
        return ["the analysis exited %d%s" % (rc, error_text(log))] + bad, False
    bad += ["%s was not written" % p for p in (REPORT, RESULTS) if p not in changed]
    bad += ["%s was written, changed or removed too" % p for p in sorted(changed - {REPORT, RESULTS, SEALED})]
    if not bad:
        try:
            d = json.loads((root / RESULTS).read_text(encoding="utf-8"))
            if d["k"] != 0 or "pins" not in d or "synthetic_fixture" in d:
                bad.append("%s isn't the registered run's" % RESULTS)
        except (OSError, ValueError, KeyError, TypeError) as e:
            bad.append("%s is unreadable (%s)" % (RESULTS, type(e).__name__))
    return bad, False


def main(root=None, plat=None, make=linux_programs):
    """The arguments are for the tests: a made-up repository, another platform name, Windows programs."""
    root = Path(root or N.ROOT).resolve()
    out = root / N.TASK_OUT
    say = lambda s: print("[repla_task] " + s, flush=True)  # noqa: E731
    if (out / "record.json").exists():
        say("REFUSED (exit %d): a record of an earlier try exists" % EXIT_REFUSED)
        return EXIT_REFUSED
    out.mkdir(parents=True, exist_ok=True)
    utc = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())  # noqa: E731
    r = {"task": N.TASK_ID, "state": "checking", "rc": None, "why": [], "started_utc": utc(), "ended_utc": None,
         "command": ["python"] + COMMAND, "notes": "No git and no PowerShell ran here. The analysis asked "
         "standin_git.py, which answers from repla_head_record.json; the launcher compared that with real git before "
         "the launch. Free memory came from this machine's /proc/meminfo, through " + N.POWERSHELL_PY + "."}

    def save(**kw):
        r.update(kw)
        with open(out / "record.json", "w", encoding="ascii", newline="\n") as f:
            f.write(json.dumps(r, indent=1) + "\n")

    def finish(state, rc, why=()):
        save(state=state, rc=rc, why=list(why), ended_utc=utc(), outputs={
            p: N.sha256((root / p).read_bytes()) for p in (REPORT, RESULTS, SEALED) if (root / p).is_file()})
        for w in why:
            say("%s: %s" % (state.upper(), w))
        for p, h in r["outputs"].items():
            say("%s  %s" % (h, p))
        say("%s, exit %d" % (state, rc))
        return rc

    save()                                           # so a stop during the checks leaves a record too
    bad = before(root, plat or sys.platform)
    if bad:
        return finish("refused", EXIT_REFUSED, bad)
    bindir = Path(tempfile.mkdtemp(prefix="repla_bin_", dir=str(root.parent)))
    try:
        conf, asked_log = bindir / "settings.json", bindir / "requests.jsonl"
        conf.write_text(json.dumps({"record": str(root / N.RECORD), "root": str(root), "log": str(asked_log)}),
                        encoding="utf-8")
        make(bindir, {"git": (root / N.GIT_PY, conf), "powershell": (root / N.POWERSHELL_PY,)})
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        uv_on_path(env)
        env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
        free, bad = helpers(env)
        if bad:
            return finish("refused", EXIT_REFUSED, bad)
        rec = N.load_record(root)
        save(state="running", commit=rec["commit"], record_sha256_lf=N.sha256_lf((root / N.RECORD).read_bytes()),
             free_memory_kb=free, versions=dict(
                 {w.split("==")[0]: w.split("==")[1] for w in N.WITH}, python=platform.python_version(),
                 gate_python=N.GATE_PYTHON, system=platform.system(), machine=platform.machine()))
        say("checks passed at commit %s; starting the frozen analysis" % rec["commit"][:12])
        was, t0 = tree_state(root), time.time()
        with open(out / "run.log", "wb") as f:
            rc = subprocess.run([sys.executable] + COMMAND, cwd=str(root), env=env, stdin=subprocess.DEVNULL,
                                stdout=f, stderr=subprocess.STDOUT).returncode
        asked = [json.loads(ln) for ln in asked_log.read_text(encoding="ascii").splitlines()] \
            if asked_log.is_file() else []
        save(git_requests=asked, wall_s=round(time.time() - t0, 1), peak_rss_mb=peak_mb())
        bad, owed = after(root, rc, was, asked, (out / "run.log").read_text(encoding="utf-8", errors="replace"), rec)
        if owed:
            return finish("runs needed first", EXIT_RUNS_FIRST, bad)
        return finish("failed", rc or EXIT_CHECK, bad) if bad else finish("done", 0)
    finally:
        shutil.rmtree(bindir, ignore_errors=True)


def peak_mb():
    """The analysis's peak resident memory; None on Windows."""
    try:
        import resource
    except ImportError:
        return None
    return round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0, 1)


if __name__ == "__main__":
    raise SystemExit(main())

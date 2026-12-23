import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# One task of launch phaseb on the AWS CPU runner: the frozen phase-B commands of one lane, unchanged, in the frozen
# order. phaseb_start.py starts it, after comparing it with its pin. It holds no rule, threshold or number of any lane
# and changes no frozen file; PORT_NOTES.md says what differs from the frozen texts.
#
# Before the first command, in seconds and before any run file is opened (exit 7 on any failure):
#   * exactly one argument, a task name, and no record of an earlier try;
#   * every input of phaseb_needs.py is there in exact case;
#   * phaseb_head_record.json covers every path, and every file it covers has its recorded hash;
#   * the port's files equal their ADD rows in PORT_NOTES.md;
#   * every earlier task this one needs finished in this launch and its files haven't changed (C13 to C17 need the
#     cache's gates.txt to end ALL PASS; C16 also needs C15);
#   * the lane's output folders hold nothing;
#   * Python and the packages are the pinned versions, and for the cache uv can run CPython 3.12.15;
#   * the platform is Linux, and the two stand-ins (git, powershell) are first on PATH and answer;
#   * the code that runs a command here can start one, read its exit code and measure it.
# Then each command runs in its own process with the frozen text's flags and environment. The task stops at the first
# one that exits nonzero, whose gate file doesn't end in its pass line, that writes a file it shouldn't or misses one
# it should, or that asked a stand-in for something it doesn't answer (exit: the command's own code, or 8).
#
# Nothing a frozen script prints reaches this process's output: it goes to out/<task>/<step>.log, which git ignores
# and the runner packs with the outputs. out/<task>/record.json holds the commit, hashes, versions, times and peak
# memory; it's rewritten before and after every command, so a task stopped at its timeout still leaves one.
#
#     python -B experiments/c13_c17_port/phaseb_task.py <cache | c13 | c14 | c15 | c16 | c17>
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import shlex  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from importlib import metadata  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import phaseb_needs as N  # noqa: E402

EXIT_REFUSED, EXIT_CHECK, EXIT_STOPPED = 7, 8, 143      # the frozen scripts use 0, 1 and 2
FORMAT = "phaseb_task_record v1"
BLIND_PASS = "Check blind (metadata): PASS"
FAMILIES = ("e1", "e1b", "fr1", "p2_grid", "p2_partial", "p2_family", "p2_gemma", "p2_qwen3b", "p2_rloo_fmt",
            "p2_lowlr", "june", "marl_tr1")
CACHE_OUT = N.CACHE + "/out"
GUARD_NOTE = ("No git ran here. The frozen guards asked standin_git.py, which answers from phaseb_head_record.json; "
              "the launcher compared that record with real git before the launch.")


# ------------------------------------------------------------------------------------------ the frozen commands
def last_line(root, rel, want, also=()):
    """[] when the file's last non-empty line is `want` and every line of `also` is in it; else why not. No line of
    the file is quoted."""
    try:
        lines = [ln.strip() for ln in (root / rel).read_text(encoding="utf-8").splitlines() if ln.strip()]
    except (OSError, ValueError) as e:
        return ["%s is unreadable (%s)" % (rel, type(e).__name__)]
    bad = [] if lines and lines[-1] == want else ["%s does not end with %s" % (rel, want)]
    return bad + ["%s has no line '%s'" % (rel, a) for a in also if a not in lines]


def gates_pass(root):
    return last_line(root, CACHE_OUT + "/gates.txt", "ALL PASS", (BLIND_PASS,))


def c15_was_read(root):
    """[] when C16's own header says it read C15's output (without it, C16 runs a different reading)."""
    try:
        got = json.loads((root / N.C16 / "out/c16.json").read_text(encoding="utf-8"))["header"]["c15"]["status"]
    except (OSError, ValueError, KeyError, TypeError):
        got = None
    return [] if got == "read" else ["C16's header does not say it read C15's output"]


def step(name, script, args, files, check=None):
    """One frozen command: its script and arguments, the files it adds, and the check of its pass line."""
    return {"name": name, "script": script, "args": list(args), "files": list(files),
            "check": check or (lambda root: [])}


def under(folder, *names):
    return [folder + "/" + n for n in names]


STEPS = {
    "cache": [
        step("extract", N.CACHE + "/extract.py", ["--families", ",".join(FAMILIES), "--out", CACHE_OUT],
             under(CACHE_OUT, "index.json", "MANIFEST.sha256", *[f + ".npz" for f in FAMILIES])),
        step("gates", N.CACHE + "/gates.py", ["--out", CACHE_OUT], under(CACHE_OUT, "gates.txt"), gates_pass)],
    "c13": [
        step("run_c13rd", N.C13 + "/run_c13rd.py", ["--cache", CACHE_OUT, "--out", N.C13 + "/out"],
             under(N.C13 + "/out", "gates_rerun.txt", "d1.json", "d2.json", "d3.json"),
             lambda r: last_line(r, N.C13 + "/out/gates_rerun.txt", "ALL PASS")),
        step("d3_trace", N.C13 + "/d3_trace.py", ["--runs", "--out", N.C13 + "/out"],
             under(N.C13 + "/out", "trace.json", "trace.txt"))],
    "c14": [
        step("c14_run", N.C14 + "/c14_run.py", [], under(N.C14 + "/out", "gates_rerun.txt", "c14.json", "c14.txt"),
             lambda r: last_line(r, N.C14 + "/out/gates_rerun.txt", "ALL PASS")),
        step("c14_recheck", N.C14 + "/c14_recheck.py", [], under(N.C14 + "/verify", "recheck.txt"),
             lambda r: last_line(r, N.C14 + "/verify/recheck.txt", "RECHECK PASS"))],
    "c15": [
        step("c15_run", N.C15 + "/c15_run.py", [], under(N.C15 + "/out", "gates_rerun.txt", "c15.json", "c15.txt"),
             lambda r: last_line(r, N.C15 + "/out/gates_rerun.txt", "ALL PASS"))],
    "c16": [
        step("c16_run", N.C16 + "/c16_run.py", ["--out", N.C16 + "/out"],
             under(N.C16 + "/out", "gates_rerun.txt", "c16.json", "c16.txt"),
             lambda r: last_line(r, N.C16 + "/out/gates_rerun.txt", "ALL PASS") + c15_was_read(r))],
    "c17": [
        step("c17_run", N.C17 + "/c17_run.py", ["--out", CACHE_OUT],
             under(N.C17 + "/out", "gates_rerun.txt", "c17.json", "c17.txt") + under(N.C17 + "/verify",
                                                                                     "gates_c17.txt"),
             lambda r: last_line(r, N.C17 + "/verify/gates_c17.txt", "ALL PASS"))],
}


# ------------------------------------------------------------------------------------------ small helpers
def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(obj, indent=1, ensure_ascii=True) + "\n")
    os.replace(tmp, path)


def files_under(root, folder):
    base = Path(root) / folder
    return sorted(p.relative_to(root).as_posix() for p in base.rglob("*") if not p.is_dir()) if base.exists() else []


def tree_state(root, skip):
    """{path: (size, mtime)} of every file under root outside the skipped folders."""
    out = {}
    for d, _dirs, names in os.walk(root):
        for n in names:
            full = os.path.join(d, n)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            if not any(rel.startswith(s + "/") for s in skip):
                st = os.lstat(full)
                out[rel] = (st.st_size, st.st_mtime_ns)
    return out


# ------------------------------------------------------------------------------------------ the checks before a start
def after_problems(root, task, commit):
    """[] when every task this one needs finished in this launch and left its files as they are now."""
    bad = []
    for t in N.AFTER[task]:
        try:
            r = json.loads((root / N.TASK_OUT / t / "record.json").read_text(encoding="ascii"))
            ok = r["format"] == FORMAT and r["task"] == t and r["state"] == "done" and r["commit"] == commit
            outs = r["outputs"]
        except (OSError, ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            bad.append("task %s did not finish in this launch" % t)
            continue
        now = [f for d in N.LANE_OUT[t] for f in files_under(root, d)]
        bad += ["%s changed after task %s wrote it" % (f, t) for f in sorted(set(now) | set(outs))
                if f not in outs or f not in now or sha256_file(root / f) != outs[f]["sha256"]]
        if t == "cache" and not bad:
            bad += gates_pass(root)
    return bad


def uv_on_path(env):
    """uv tells its child where it is only through the UV variable (the runner installs it outside PATH), and the
    frozen cache code calls a bare `uv`: put its folder on PATH, as C7 did on launch cpu1 (c7_needs.uv_on_path)."""
    uv = env.get("UV")
    if shutil.which("uv", path=env.get("PATH")) is None and uv and os.path.isfile(uv):
        env["PATH"] = os.path.dirname(os.path.abspath(uv)) + os.pathsep + env.get("PATH", "")


def env_problems(root, task, env, run=subprocess.run):
    """[] when Python and the packages are the task entry's pins and e1b_pins.json's, and for the cache uv runs the
    pinned offline-gate interpreter with no download (E1's gate and parse flags need it)."""
    pins = json.loads((root / N.PINS_JSON).read_text(encoding="utf-8"))
    want = dict(w.split("==") for w in (N.WITH_SKLEARN if task == "c15" else N.WITH))
    bad = ["the task entry pins %s %s, not e1b_pins.json's %s" % (k, a, pins["_env"].get(k))
           for k, a in (("python", N.PYTHON), ("numpy", want["numpy"]), ("scipy", want["scipy"]))
           if a != pins["_env"].get(k)]
    if platform.python_version() != N.PYTHON:
        bad.append("Python is %s, not %s" % (platform.python_version(), N.PYTHON))
    for pkg, ver in want.items():
        try:
            got = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            got = None
        if got != ver:
            bad.append("%s is %s, not %s" % (pkg, got, ver))
    uv = shutil.which("uv", path=env.get("PATH"))
    if task == "cache" and uv is None:
        bad.append("uv is not on PATH, and the UV variable names no file")
    elif task == "cache":
        gpy = pins["_offline_gate"]["interpreter"]
        cmd = [uv, "run", "--no-project", "--python", gpy,
               "--managed-python", "--no-python-downloads", "python", "-I", "-B", "-c",
               "import platform; print(platform.python_version())"]
        try:
            r = run(cmd, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL, env=env)
            got = r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            got = None
        if got != gpy:
            bad.append("uv cannot run the managed CPython %s with no download (got %s)" % (gpy, got))
    return bad


# ------------------------------------------------------------------------------------------ the stand-ins
def linux_programs(folder, programs):
    """One small sh script per program: it starts this Python on the stand-in with the settings file."""
    for name, (script, conf) in programs.items():
        p = Path(folder) / name
        p.write_text('#!/bin/sh\nexec %s -I -B %s %s "$@"\n' % tuple(shlex.quote(str(x)) for x in
                                                                    (sys.executable, script, conf)),
                     encoding="utf-8", newline="\n")
        p.chmod(0o755)


class StandIns:
    """git and powershell in a temporary folder beside the repository, first on the children's PATH. Each command gets
    a fresh request log, read back by take()."""

    def __init__(self, root, env, make=linux_programs, extra=None):
        self.root, self.env = root, env
        self.dir = Path(tempfile.mkdtemp(prefix="phaseb_bin_", dir=str(root.parent)))
        self.conf, self.log = self.dir / "settings.json", self.dir / "requests.jsonl"
        write_json(self.conf, dict({"record": str(root / N.RECORD), "root": str(root), "log": str(self.log)},
                                   **(extra or {})))
        make(self.dir, {"git": (root / N.GIT_PY, self.conf), "powershell": (root / N.POWERSHELL_PY, self.conf)})
        env["PATH"] = str(self.dir) + os.pathsep + env.get("PATH", "")

    def problems(self, rec):
        """[] when both names lead to the stand-ins and both answer."""
        bad = []
        for name, args, good in (
                ("git", ["-C", str(self.root), "log", "-1", "--format=%H", "--", N.PRESPECS[0]],
                 lambda s: s.strip() == rec["log"][N.PRESPECS[0]]["commit"]),
                ("powershell", self.asked(), lambda s: json.loads(s)["FreePhysicalMemory"] > 0)):
            exe = shutil.which(name, path=self.env["PATH"])
            if exe is None or Path(exe).parent.resolve() != self.dir.resolve():
                bad.append("%s on PATH is not the stand-in" % name)
                continue
            try:
                r = subprocess.run([exe] + args, capture_output=True, text=True, timeout=60, env=self.env,
                                   stdin=subprocess.DEVNULL)
                ok = r.returncode == 0 and good(r.stdout)
            except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
                ok = False
            if not ok:
                bad.append("the %s stand-in does not answer" % name)
        self.take()
        return bad

    def asked(self):
        sys.path.insert(0, str(self.root / N.FOLDER))
        try:
            import standin_powershell
            return list(standin_powershell.ASKED)
        finally:
            sys.path.pop(0)

    def take(self):
        """The requests since the last take, each distinct one once with its count."""
        rows = []
        if self.log.is_file():
            for ln in self.log.read_text(encoding="ascii").splitlines():
                r = json.loads(ln)
                same = next((x for x in rows if all(x[k] == r.get(k) for k in ("program", "asked", "refused",
                                                                               "sha256"))), None)
                if same:
                    same["times"] += 1
                else:
                    rows.append({k: r.get(k) for k in ("program", "asked", "refused", "sha256")} | {"times": 1})
            self.log.unlink()
        return rows

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)


# ------------------------------------------------------------------------------------------ the run
class Stopped(Exception):
    """SIGTERM: the runner stopped the task at its timeout or the backstop."""


def _on_term(_sig, _frame):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)      # uv may pass on a second one while the record is written
    raise Stopped


HAS_WAIT4 = hasattr(os, "wait4")


def run_step(cmd, cwd, env, logf):
    """(exit code, wall s, CPU s, peak resident MB). CPU and peak cover the process and the children it waited for;
    both are None on Windows, which has no wait4."""
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT)
    try:
        if HAS_WAIT4:
            _pid, status, ru = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
            return p.returncode, time.time() - t0, ru.ru_utime + ru.ru_stime, ru.ru_maxrss / 1024.0
        return p.wait(), time.time() - t0, None, None
    except Stopped:
        if p.returncode is None:
            p.kill()
            p.wait()
        raise


def step_runner_problems(root, env):
    """[] when run_step works here, tried on a command that exits 3. Its Linux half would otherwise first run at the
    end of the real extraction."""
    try:
        rc, _wall, cpu, peak = run_step([sys.executable, "-I", "-B", "-c", "raise SystemExit(3)"], root, env,
                                        subprocess.DEVNULL)
        ok = rc == 3 and (not HAS_WAIT4 or (cpu >= 0 and peak > 0))
    except Stopped:
        raise
    except Exception:
        ok = False
    return [] if ok else ["the wrapper cannot run and measure a command on this machine"]


class Task:
    def __init__(self, task, root, plat, steps, make, extra):
        self.task, self.root, self.plat, self.steps = task, root, plat, steps
        self.make, self.extra = make, extra
        self.dir = root / N.TASK_OUT / task
        self.rec = {"format": FORMAT, "task": task, "state": "checking", "rc": None, "why": [], "commit": None,
                    "started_utc": utc(), "ended_utc": None, "guard_note": GUARD_NOTE, "steps": [], "outputs": {}}
        self.standins = None

    def say(self, s):
        print("[phaseb_task] %s: %s" % (self.task, s), flush=True)

    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        write_json(self.dir / "record.json", self.rec)

    def finish(self, state, rc, why=()):
        self.rec.update(state=state, rc=rc, why=list(why), ended_utc=utc())
        self.rec["outputs"] = {f: {"sha256": sha256_file(self.root / f), "bytes": (self.root / f).stat().st_size}
                               for d in N.LANE_OUT[self.task] for f in files_under(self.root, d)}
        self.save()
        for w in list(why)[:60]:
            self.say("%s: %s" % (state.upper(), w))
        self.say("%s, exit %d; record in %s/%s/record.json" % (state, rc, N.TASK_OUT, self.task))
        return rc

    def check(self):
        """The checks of this file's header, in order: the first that fails, as its reasons; [] when all pass."""
        root, task = self.root, self.task
        gone = N.missing(root, (task,))
        if gone:
            return ["input missing or in another case: %s" % p for p in gone]
        try:
            head = N.load_record(root)
        except (OSError, ValueError) as e:
            return ["%s is unreadable (%s)" % (N.RECORD, type(e).__name__)]
        bad = N.bundle_problems(head, root) or N.pin_problems(root)
        if bad:
            return bad
        self.rec.update(commit=head["commit"], head_record_sha256_lf=N.sha256_lf((root / N.RECORD).read_bytes()),
                        port_sha256_lf={p: N.sha256_lf((root / p).read_bytes()) for p in N.PORT + (N.NOTES,)},
                        prespec={d: {"sha256_lf": head["blobs"][d + "/PRESPEC.md"]["sha256_lf"],
                                     "commit": head["log"][d + "/PRESPEC.md"]["commit"]} for d in N.LANES},
                        deviations_sha256_lf={p: head["blobs"][p]["sha256_lf"] for p in N.DEVIATIONS})
        bad = after_problems(root, task, head["commit"])
        if bad:
            return bad
        held = [f for d in N.LANE_OUT[task] for f in files_under(root, d)]
        if held:
            return ["%s exists before the first command" % f for f in held]
        env = self.env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
        if task == "cache":
            uv_on_path(env)
        bad = env_problems(root, task, env)
        if bad:
            return bad
        want = N.WITH_SKLEARN if task == "c15" else N.WITH
        self.rec["versions"] = dict({w.split("==")[0]: w.split("==")[1] for w in want},
                                    python=platform.python_version(), system=platform.system(),
                                    machine=platform.machine(), cpus=os.cpu_count())
        if sys.platform.startswith("linux"):
            self.rec["versions"]["libc"] = " ".join(platform.libc_ver()).strip()
        if not self.plat.startswith("linux"):
            return ["this wrapper is for the Linux runner; on %s run the frozen commands as their texts have them"
                    % self.plat]
        self.standins = StandIns(root, env, self.make, self.extra)
        return self.standins.problems(head) or step_runner_problems(root, env)

    def after_step(self, s, rc, before, allowed):
        """Why the task stops after this command; [] when it goes on."""
        if rc != 0:
            return ["%s exited %d" % (s["name"], rc)]
        bad = s["check"](self.root)
        now = tree_state(self.root, [N.TASK_OUT + "/" + self.task])
        outs = tuple(d + "/" for d in N.LANE_OUT[self.task])
        have = {f for f in now if f.startswith(outs)}
        bad += ["%s was not written" % f for f in sorted(allowed - have)]
        bad += ["%s is not a declared output" % f for f in sorted(have - allowed)]
        bad += ["%s was written, changed or removed outside the declared outputs" % f
                for f in sorted(set(now) ^ set(before) | {f for f in set(now) & set(before) if now[f] != before[f]})
                if not f.startswith(outs)]
        return bad

    def run(self):
        bad = self.check()
        if bad:
            return self.finish("refused", EXIT_REFUSED, bad)
        self.rec["state"] = "running"
        self.save()
        self.say("checks passed at commit %s; %d frozen command(s) to run, unchanged; git and powershell are "
                 "stand-ins" % (self.rec["commit"][:12], len(self.steps)))
        before, allowed = tree_state(self.root, [N.TASK_OUT + "/" + self.task]), set()
        for s in self.steps:
            log = self.dir / (s["name"] + ".log")
            e = {"name": s["name"], "cmd": ["python", "-X", "utf8", "-B", s["script"]] + s["args"],
                 "script_sha256_lf": N.sha256_lf((self.root / s["script"]).read_bytes()), "started_utc": utc(),
                 "rc": None}
            self.rec["steps"].append(e)
            self.save()
            self.say("%s started" % s["name"])
            with open(log, "wb") as f:
                rc, wall, cpu, peak = run_step([sys.executable, "-X", "utf8", "-B", s["script"]] + s["args"],
                                               self.root, self.env, f)
            allowed |= set(s["files"])
            asked = self.standins.take()
            e.update(rc=rc, wall_s=round(wall, 1), cpu_s=None if cpu is None else round(cpu, 1),
                     peak_rss_mb=None if peak is None else round(peak, 1), log=log.relative_to(self.root).as_posix(),
                     log_lines=log.read_bytes().count(b"\n"), log_sha256=sha256_file(log), stand_in_requests=asked)
            bad = self.after_step(s, rc, before, allowed)
            bad += ["%s asked the %s stand-in for something it does not answer" % (s["name"], a["program"])
                    for a in asked if a["refused"]]
            self.say("%s exited %d after %.0f s; %d lines of output kept in %s, none shown here" % (
                s["name"], rc, wall, e["log_lines"], e["log"]))
            if bad:
                return self.finish("failed", (rc if rc > 0 else 128 - rc) if rc else EXIT_CHECK, bad)
            self.save()
        return self.finish("done", 0)


def main(argv=None, root=None, plat=None, steps=None, make=linux_programs, extra=None):
    """Everything after argv is for the tests: a synthetic tree, another platform name, other commands, and the
    Windows form of the stand-ins."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) != 1 or argv[0] not in N.TASK_IDS:
        print("[phaseb_task] REFUSED (exit %d): one argument, a task name: %s" % (
            EXIT_REFUSED, ", ".join(N.TASK_IDS)), file=sys.stderr, flush=True)
        return EXIT_REFUSED
    t = Task(argv[0], Path(root or ROOT).resolve(), plat or sys.platform, (steps or STEPS)[argv[0]], make, extra)
    if (t.dir / "record.json").exists():
        t.say("REFUSED (exit %d): a record of an earlier try exists; it is left as it is" % EXIT_REFUSED)
        return EXIT_REFUSED
    old = signal.signal(signal.SIGTERM, _on_term)
    try:
        return t.run()
    except Stopped:
        return t.finish("stopped", EXIT_STOPPED, ["the runner stopped the task (its timeout or the backstop)"])
    finally:
        signal.signal(signal.SIGTERM, old)
        if t.standins:
            t.standins.close()


if __name__ == "__main__":
    raise SystemExit(main())

import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
__doc__ = """Instance side of the CPU runner (paper/drafts/neurips2027/cpu_runner_contract_2026-12-12.md). ASCII only.

Runs under the system python3 of Amazon Linux 2023 (Python 3.9), stdlib only, so it must stay 3.9-compatible: no
match statements, no `X | Y` annotations, no zip(strict=). launch_cpu_aws.py imports the task-spec schema from here
(validate_tasks, rel_path_problem), so the launcher and the instance check one copy of it.

The user data written by launch_cpu_aws.py sets the backstop shutdown first, traps any exit to power off, writes this
file from an embedded copy (checked against its SHA-256) and runs:

    python3 -B /work/run_tasks.py run --s3 s3://<bucket>/e1/cpu/<launch_id> --work /work --deadline <epoch> \\
        --uv-version <v> --uv-sha256 <hex> --tasks-sha256 <hex> --bundle-sha256 <hex> --task-pad-s <s> \\
        --kill-grace-s <s>

What `run` does, in order:
  1. downloads in/tasks.json and in/bundle.tar.gz, checks both SHA-256 values against the ones in the user data,
     validates the task list, unpacks the bundle to <work>/repo (regular files only, no absolute or .. member) and
     checks every file against MANIFEST.sha256 (no file missing, none extra);
  2. installs uv <v> into <work>/uvpip with pip from PyPI, taking only the wheel whose SHA-256 --uv-sha256 names (the
     GPU launchers' way; pip is added once with dnf when the AMI lacks it); only if that fails, with uv's official
     installer (https://astral.sh/uv/<v>/install.sh, fetched with curl) into <work>/uvbin; uv must then report <v>.
     Then both allowed Pythons with `uv python install`, whichever the tasks name (C7 and C8 run under 3.13.14 and
     call uv's managed 3.12.15 with no download for their offline gate). Changed 2026-12-12 after launch cpu1, whose
     setup stopped when the installer fetch (then with urllib) got HTTP 403 twice; see install_uv;
  3. runs the tasks in order, each as
         uv run --no-project --no-config --python <py> --managed-python --with <pin> ... -- <cmd>
     with cwd <work>/repo, PYTHONDONTWRITEBYTECODE=1, PYTHONIOENCODING=utf-8, in its own process group, stopped at
     min(start + timeout_min, deadline - task pad) (SIGTERM to the group, SIGKILL after the grace);
  4. after each task: tars the task's declared outputs (regular files under them; members at repo-relative paths)
     to out/<task>.tar.gz, uploads it, its log (12-digit numbers redacted) to logs/<task>.log and status.json;
  5. keeps going after a failed task; at the end (or on SIGTERM) every task without a final state gets one, the
     runner log goes to logs/_runner.log (redacted; contract section 7 row (2); never a task id, since ids start
     with a letter), and the user data's trap powers the instance off.

status.json is a list with one {"task", "state", "rc", "ts"} per task reached, in task order; state is running, done
(rc 0) or failed. rc is always an integer (contract section 2): the command's exit code, or one of the runner's codes:
  90 setup failed (bundle, manifest, uv or Python install), task not run
  91 not started: too little time left before the backstop
  92 not started: the runner stopped before reaching it
  93 placeholder while the state is running (no exit code yet; read the state first)
  127 the command could not be started (uv missing)
  124 stopped at its timeout (as coreutils timeout)
  143 the runner was stopped (SIGTERM, usually the backstop) while the task ran
The runner never prints a task's output values; its own log holds task ids, rc and times only.
"""
import gzip
import hashlib
import json
import os
import re
import signal
import subprocess
import tarfile
import time

PYTHONS = ("3.12.15", "3.13.14")
TASK_KEYS = ("id", "cmd", "python", "with", "timeout_min", "outputs", "needs")
STATES = ("running", "done", "failed")
FINAL = ("done", "failed")
MAX_TASK_MIN = 240
RC_SETUP, RC_NO_TIME, RC_NOT_REACHED, RC_NO_START, RC_TIMEOUT, RC_INTERRUPTED = 90, 91, 92, 127, 124, 143
RC_RUNNING = 93                   # placeholder while a task runs: the contract's status.json rc is always an int
MIN_START_S = 120                 # a task with less than this left before its hard end is not started (rc 91)
ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
PIN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9._,-]+\])?==[A-Za-z0-9][A-Za-z0-9.+!_-]*$")
BAD_CHARS = set('<>:"|?*')
RESERVED = {"CON", "PRN", "AUX", "NUL"} | {"COM%d" % i for i in range(10)} | {"LPT%d" % i for i in range(10)}
# Outputs never land here: paper/, registered run data, the runner's own lane, files whose hash is bound, the
# pre-specifications, and the external data.
PROTECTED_PREFIXES = ("paper/", ".git/", ".github/", ".claude/", "e2gen/", "runs/e1/", "runs/e1b/", "runs/fr1/",
                      "runs/cpu/", "runs/batch/", "runs/prime/", "experiments/fr1_lrspike/",
                      "experiments/cpu_runner/", "_ext/")
PROTECTED_FILES = ("c11gen/gates_c11.py",)
PROTECTED_NAMES = ("PRESPEC.md", "PRESPEC.sha256")
_ACCT_RE = re.compile(r"(?<![0-9])[0-9]{12}(?![0-9])")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


# ------------------------------------------------------------------------------------------
# task-spec schema (shared with launch_cpu_aws.py)
def redact(text):
    """Every run of exactly 12 digits -> <acct> (the account id, wherever it appears)."""
    return _ACCT_RE.sub("<acct>", text)


def rel_path_problem(p):
    """None for a clean repo-relative POSIX path (no absolute path, drive, backslash, '..', '.', empty part,
    character Windows refuses or reserved device name), else why not."""
    if not isinstance(p, str) or not p:
        return "is not a non-empty string"
    if len(p) > 300:
        return "is longer than 300 characters"
    if "\\" in p:
        return "holds a backslash"
    if p.startswith("/") or _DRIVE_RE.match(p):
        return "is absolute"
    if any(c in BAD_CHARS or ord(c) < 32 for c in p):
        return "holds a character Windows refuses or a control character"
    parts = p.split("/")
    if any(x in ("", ".", "..") for x in parts):
        return "has an empty, '.' or '..' part"
    if any(x.split(".")[0].upper() in RESERVED or x.endswith((".", " ")) for x in parts):
        return "has a reserved device name or a part ending in '.' or space"
    return None


def under(path, root):
    """path equals root or lies below it (both repo-relative, clean)."""
    return path == root or path.startswith(root.rstrip("/") + "/")


def protected_problem(p):
    """None when outputs may land at p, else why not. Compared up to case: the launcher's disk (Windows) ignores
    case, so Paper/x or RUNS/e1/x would land in paper/ or runs/e1/ there."""
    c = p.casefold()
    for pre in PROTECTED_PREFIXES:
        if under(c, pre.rstrip("/").casefold()):
            return "is under %s, where no output may land" % pre
    if any(under(f.casefold(), c) or under(c, f.casefold()) for f in PROTECTED_FILES):
        return "is or holds a file whose hash is bound (%s)" % ", ".join(PROTECTED_FILES)
    names = {n.casefold() for n in PROTECTED_NAMES}
    if any(x in names for x in c.split("/")):
        return "names a pre-specification file"
    return None


def validate_tasks(tasks, need_problem=None):
    """Problems with a task list (contract section 4), [] when none. need_problem(path) -> None or why the bundle
    cannot hold path (the launcher checks the local file; the instance passes None)."""
    fail = []
    if not isinstance(tasks, list) or not tasks:
        return ["the task list is not a non-empty JSON list"]
    ids, outs = [], []
    for i, t in enumerate(tasks):
        where = "task %d" % i
        if not isinstance(t, dict):
            fail.append("%s is not an object" % where)
            continue
        if set(t) != set(TASK_KEYS):
            fail.append("%s keys must be exactly %s (missing %s, unknown %s)" % (
                where, ", ".join(TASK_KEYS), sorted(set(TASK_KEYS) - set(t)) or "none",
                sorted(set(t) - set(TASK_KEYS)) or "none"))
            continue
        tid = t["id"]
        if not isinstance(tid, str) or not ID_RE.match(tid):
            fail.append("%s id %r is not [a-z][a-z0-9_]{0,39}" % (where, tid))
        elif tid in ids:
            fail.append("%s id %s appears twice" % (where, tid))
        else:
            where = "task %s" % tid
            ids.append(tid)
        cmd = t["cmd"]
        if not isinstance(cmd, list) or len(cmd) < 2 or not all(isinstance(a, str) for a in cmd):
            fail.append("%s cmd is not a list of at least two strings" % where)
            cmd = None
        else:
            if cmd[0] != "python":
                fail.append("%s cmd must start with \"python\" (it runs under uv's interpreter), not %r"
                            % (where, cmd[0]))
            for a in cmd:
                if not a or any(ord(c) < 32 for c in a) or not all(ord(c) < 128 for c in a):
                    fail.append("%s cmd argument %r is empty, non-ASCII or holds a control character" % (where, a))
                elif _DRIVE_RE.match(a) or "\\Users\\" in a or "/Users/" in a:
                    fail.append("%s cmd argument %r is a local Windows path; use repo-relative paths" % (where, a))
        if t["python"] not in PYTHONS:
            fail.append("%s python %r is not one of %s" % (where, t["python"], ", ".join(PYTHONS)))
        w = t["with"]
        if not isinstance(w, list) or not all(isinstance(x, str) for x in w):
            fail.append("%s with is not a list of strings" % where)
        else:
            names = []
            for x in w:
                if not PIN_RE.match(x):
                    fail.append("%s with %r is not an exact pin name==version" % (where, x))
                else:
                    n = re.split(r"[\[=]", x, maxsplit=1)[0].lower().replace("_", "-").replace(".", "-")
                    if n in names:
                        fail.append("%s with pins %s twice" % (where, n))
                    names.append(n)
        tm = t["timeout_min"]
        if isinstance(tm, bool) or not isinstance(tm, int) or not 1 <= tm <= MAX_TASK_MIN:
            fail.append("%s timeout_min %r is not an integer from 1 to %d" % (where, tm, MAX_TASK_MIN))
        needs = t["needs"]
        if not isinstance(needs, list):
            fail.append("%s needs is not a list" % where)
            needs = []
        for p in needs:
            why = rel_path_problem(p)
            if why:
                fail.append("%s needs %r %s" % (where, p, why))
            elif need_problem is not None:
                why = need_problem(p)
                if why:
                    fail.append("%s needs %s: %s" % (where, p, why))
        clean_needs = [p for p in needs if isinstance(p, str) and rel_path_problem(p) is None]
        if cmd is not None and cmd[0] == "python":
            script = next((a for a in cmd[1:] if not a.startswith("-")), None)
            if script is None or not script.endswith(".py") or rel_path_problem(script):
                fail.append("%s cmd names no repo-relative .py script after the interpreter flags" % where)
            elif not any(under(script, n) for n in clean_needs):
                fail.append("%s cmd script %s is not under any of the task's needs" % (where, script))
            for a in cmd[1:]:
                if a.startswith("_ext/") and not any(under(a, n) for n in clean_needs):
                    fail.append("%s cmd argument %s is not under any of the task's needs" % (where, a))
        outputs = t["outputs"]
        if not isinstance(outputs, list) or not outputs:
            fail.append("%s outputs is not a non-empty list" % where)
            outputs = []
        for p in outputs:
            why = rel_path_problem(p)
            if why:
                fail.append("%s output %r %s" % (where, p, why))
                continue
            if len(p.split("/")) < 2:
                fail.append("%s output %s is a top-level path; name a directory below it" % (where, p))
                continue
            why = protected_problem(p)
            if why:
                fail.append("%s output %s %s" % (where, p, why))
                continue
            for other_tid, q in outs:          # up to case, as on the launcher's disk
                if under(p.casefold(), q.casefold()) or under(q.casefold(), p.casefold()):
                    fail.append("%s output %s overlaps %s's output %s" % (where, p, other_tid, q))
            outs.append((tid if isinstance(tid, str) else str(i), p))
    return fail


def output_member_problem(name, outputs):
    """None when a tar member name may be written for a task with these declared outputs, else why not."""
    why = rel_path_problem(name)
    if why:
        return why
    if not any(under(name, o) for o in outputs):
        return "is outside the task's declared outputs"
    return protected_problem(name)


# ------------------------------------------------------------------------------------------
# small file helpers
def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def safe_unpack(tar_path, dest):
    """Unpack a bundle: regular files and directories only, every name a clean relative path. -> file names.
    ValueError (nothing trusted) on any other member."""
    names = []
    with tarfile.open(tar_path, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            why = rel_path_problem(m.name.rstrip("/") if m.isdir() else m.name)
            if why:
                raise ValueError("bundle member %r %s" % (m.name, why))
            if not (m.isfile() or m.isdir()):
                raise ValueError("bundle member %r is not a regular file or directory" % m.name)
        for m in members:
            target = os.path.join(dest, *m.name.rstrip("/").split("/"))
            if m.isdir():
                os.makedirs(target, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            src = tf.extractfile(m)
            with open(target, "wb") as out:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            names.append(m.name)
    return names


def check_manifest(repo, names):
    """Problems: every file in MANIFEST.sha256 is present with its hash, and no other file was unpacked."""
    fail = []
    listed = {}
    with open(os.path.join(repo, "MANIFEST.sha256"), encoding="ascii") as f:
        for ln in f:
            ln = ln.rstrip("\n")
            if not ln:
                continue
            h, _, name = ln.partition("  ")
            listed[name] = h
    for name, h in sorted(listed.items()):
        p = os.path.join(repo, *name.split("/"))
        if not os.path.isfile(p):
            fail.append("%s is in MANIFEST.sha256 but not in the bundle" % name)
        elif sha256_file(p) != h:
            fail.append("%s does not match its MANIFEST.sha256 line" % name)
    extra = sorted(set(names) - set(listed) - {"MANIFEST.sha256"})
    if extra:
        fail.append("%d bundle file(s) not in MANIFEST.sha256, first %s" % (len(extra), extra[0]))
    return fail


def pack_outputs(task, repo, dest):
    """out/<task>.tar.gz: every regular file under the task's declared outputs, members at repo-relative paths,
    sorted, fixed mtime, no owner names. Symlinks and other types are skipped. -> (member count, skipped)."""
    files, skipped = [], []
    for o in task["outputs"]:
        base = os.path.join(repo, *o.split("/"))
        if os.path.islink(base):
            skipped.append(o)
        elif os.path.isfile(base):
            files.append(o)
        elif os.path.isdir(base):
            for d, dirs, fs in os.walk(base):
                keep = []
                for x in sorted(dirs):
                    if os.path.islink(os.path.join(d, x)) or x == "__pycache__":
                        skipped.append(os.path.relpath(os.path.join(d, x), repo).replace(os.sep, "/"))
                    else:
                        keep.append(x)
                dirs[:] = keep
                for x in sorted(fs):
                    full = os.path.join(d, x)
                    rel = os.path.relpath(full, repo).replace(os.sep, "/")
                    if os.path.islink(full) or not os.path.isfile(full) or x.endswith(".pyc"):
                        skipped.append(rel)
                    else:
                        files.append(rel)
    files = sorted(set(files))
    with open(dest, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
                for rel in files:
                    full = os.path.join(repo, *rel.split("/"))
                    ti = tarfile.TarInfo(rel)
                    ti.size = os.path.getsize(full)
                    ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0o644, 0, 0, "", ""
                    with open(full, "rb") as f:
                        tf.addfile(ti, f)
    return len(files), skipped


def uv_argv(task, uv):
    """The argv that runs one task under its Python with its pins."""
    argv = [uv, "run", "--no-project", "--no-config", "--python", task["python"], "--managed-python"]
    for w in task["with"]:
        argv += ["--with", w]
    return argv + ["--"] + list(task["cmd"])


# ------------------------------------------------------------------------------------------
# the run
class Stop(Exception):
    """SIGTERM reached the runner."""


class Runner(object):
    """One launch's tasks. Every outside effect goes through an injected function, so the tests run it with fakes:
    aws_cp(src, dst) -> bool, popen(argv, **kw) -> process, killpg(pid, sig), now() -> epoch seconds,
    install(runner) -> uv path or None."""

    def __init__(self, s3, work, deadline, uv_version, tasks_sha256, bundle_sha256, task_pad_s=180,
                 kill_grace_s=60, aws_cp=None, popen=None, killpg=None, now=None, install=None, log=None,
                 uv_sha256=""):
        self.s3, self.work, self.deadline = s3.rstrip("/"), work, float(deadline)
        self.uv_version, self.tasks_sha256, self.bundle_sha256 = uv_version, tasks_sha256, bundle_sha256
        self.uv_sha256 = uv_sha256
        self.task_pad_s, self.kill_grace_s = int(task_pad_s), int(kill_grace_s)
        self.aws_cp = aws_cp or real_aws_cp
        self.popen = popen or subprocess.Popen
        self.killpg = killpg or getattr(os, "killpg", None)
        self.now = now or time.time
        self.install = install or install_uv_and_pythons
        self.log = log or (lambda msg: print("%s %s" % (utc(), redact(msg)), flush=True))
        self.repo = os.path.join(work, "repo")
        self.status_path = os.path.join(work, "status.json")
        self.status = []
        self.tasks = []
        self.current = None
        self.uv = None

    # ---- status
    def set_status(self, tid, state, rc):
        rec = {"task": tid, "state": state, "rc": rc, "ts": utc()}
        for i, r in enumerate(self.status):
            if r["task"] == tid:
                self.status[i] = rec
                break
        else:
            self.status.append(rec)
        write_json(self.status_path, self.status)
        if not self.aws_cp(self.status_path, self.s3 + "/status.json"):
            self.log("status upload failed")

    def state_of(self, tid):
        return next((r["state"] for r in self.status if r["task"] == tid), None)

    def put_log(self, name, path):
        """Upload a redacted copy of a log."""
        if not os.path.isfile(path):
            return
        red = path + ".redacted"
        with open(path, "r", encoding="utf-8", errors="replace") as f, \
                open(red, "w", encoding="utf-8", newline="\n") as g:
            for ln in f:
                g.write(redact(ln))
        if not self.aws_cp(red, "%s/logs/%s.log" % (self.s3, name)):
            self.log("log upload failed: %s" % name)

    # ---- setup
    def setup(self):
        """-> None when ready, else why the setup failed."""
        tj = os.path.join(self.work, "tasks.json")
        if not self.aws_cp(self.s3 + "/in/tasks.json", tj):
            return "tasks.json download failed"
        if sha256_file(tj) != self.tasks_sha256:
            return "tasks.json does not match the SHA-256 in the user data"
        try:
            with open(tj, encoding="utf-8") as f:
                tasks = json.load(f)
        except ValueError as e:
            return "tasks.json is not JSON: %s" % e
        bad = validate_tasks(tasks)
        if bad:
            self.tasks = [t for t in tasks if isinstance(t, dict) and isinstance(t.get("id"), str)] \
                if isinstance(tasks, list) else []
            return "tasks.json is invalid: %s" % "; ".join(bad[:5])
        self.tasks = tasks
        bp = os.path.join(self.work, "bundle.tar.gz")
        if not self.aws_cp(self.s3 + "/in/bundle.tar.gz", bp):
            return "bundle download failed"
        if sha256_file(bp) != self.bundle_sha256:
            return "bundle.tar.gz does not match the SHA-256 in the user data"
        os.makedirs(self.repo, exist_ok=True)
        try:
            names = safe_unpack(bp, self.repo)
        except (ValueError, tarfile.TarError, OSError) as e:
            return "bundle unpack refused: %s" % e
        os.remove(bp)
        try:
            bad = check_manifest(self.repo, names)
        except (OSError, ValueError) as e:
            bad = ["MANIFEST.sha256 unreadable: %s" % e]
        if bad:
            return "manifest check failed: %s" % "; ".join(bad[:5])
        self.log("bundle ok: %d files" % len(names))
        self.uv = self.install(self)
        if not self.uv:
            return "uv or Python install failed"
        return None

    # ---- one task
    def run_task(self, t):
        """-> rc. Writes <work>/logs/<id>.log."""
        tid = t["id"]
        hard_end = min(self.now() + 60 * t["timeout_min"], self.deadline - self.task_pad_s)
        if hard_end - self.now() < MIN_START_S:
            self.log("%s: not started, %d s left before the backstop pad" % (tid, int(hard_end - self.now())))
            return RC_NO_TIME
        env = dict(os.environ)
        env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
                    "UV_CACHE_DIR": os.path.join(self.work, "uvcache"),
                    "UV_PYTHON_INSTALL_DIR": os.path.join(self.work, "uvpython"),
                    "AWS_EC2_METADATA_DISABLED": "true"})     # tasks never need the instance role
        logp = os.path.join(self.work, "logs", tid + ".log")
        with open(logp, "ab") as logf:
            try:
                p = self.popen(uv_argv(t, self.uv), cwd=self.repo, env=env, stdout=logf, stderr=subprocess.STDOUT,
                               start_new_session=True)
            except OSError as e:
                self.log("%s: could not start: %s" % (tid, e))
                return RC_NO_START
            self.current = (tid, p)       # kept on Stop, so run() can stop the group and upload what exists
            try:
                rc = p.wait(timeout=max(1.0, hard_end - self.now()))
            except subprocess.TimeoutExpired:
                self.log("%s: timeout, stopping its process group" % tid)
                self.stop_group(p)
                rc = RC_TIMEOUT
            self.current = None
        return rc

    def stop_group(self, p):
        for sig, grace in ((signal.SIGTERM, self.kill_grace_s), (getattr(signal, "SIGKILL", signal.SIGTERM), 30)):
            try:
                if self.killpg is not None:
                    self.killpg(p.pid, sig)
                else:
                    p.kill()
            except (OSError, ProcessLookupError):
                pass
            try:
                p.wait(timeout=grace)
                return
            except subprocess.TimeoutExpired:
                continue

    def after_task(self, t, rc):
        tid = t["id"]
        out = os.path.join(self.work, "out", tid + ".tar.gz")
        try:
            n, skipped = pack_outputs(t, self.repo, out)
            self.log("%s: %d output file(s)%s" % (tid, n, ", %d skipped (not regular files)" % len(skipped)
                                                  if skipped else ""))
            if not self.aws_cp(out, "%s/out/%s.tar.gz" % (self.s3, tid)):
                self.log("%s: output upload failed" % tid)
        except (OSError, tarfile.TarError) as e:
            self.log("%s: packing outputs failed: %s" % (tid, e))
        self.put_log(tid, os.path.join(self.work, "logs", tid + ".log"))
        self.set_status(tid, "done" if rc == 0 else "failed", rc)

    # ---- whole launch
    def run(self):
        for d in ("logs", "out"):
            os.makedirs(os.path.join(self.work, d), exist_ok=True)
        self.log("runner start; deadline in %d s" % int(self.deadline - self.now()))
        try:
            try:
                why = self.setup()
            except Exception as e:      # an unforeseen setup error still gives every task a final state
                why = "setup error: %r" % (e,)
            if why:
                self.log("SETUP FAILED: %s" % why)
                for t in self.tasks:
                    self.set_status(t["id"], "failed", RC_SETUP)
                if not self.tasks:
                    write_json(self.status_path, self.status)
                    self.aws_cp(self.status_path, self.s3 + "/status.json")
                return 1
            for t in self.tasks:
                tid = t["id"]
                self.set_status(tid, "running", RC_RUNNING)
                self.log("%s: start" % tid)
                rc = self.run_task(t)
                self.log("%s: end rc=%s" % (tid, rc))
                self.after_task(t, rc)
            self.log("all tasks reached")
            return 0
        except Stop:
            self.log("SIGTERM: stopping")
            if self.current is not None:
                tid, p = self.current
                self.stop_group(p)
                self.after_task(next(t for t in self.tasks if t["id"] == tid), RC_INTERRUPTED)
            return 143
        finally:
            for t in self.tasks:
                if self.state_of(t["id"]) not in FINAL:
                    self.set_status(t["id"], "failed", RC_NOT_REACHED if self.state_of(t["id"]) is None
                                    else RC_INTERRUPTED)
            self.log("runner end")
            self.put_log("_runner", os.path.join(self.work, "logs", "_runner.log"))


# ------------------------------------------------------------------------------------------
# the real outside effects (never called by the tests)
def real_aws_cp(src, dst):
    r = subprocess.run(["aws", "s3", "cp", src, dst, "--only-show-errors"], capture_output=True, text=True)
    if r.returncode != 0:
        print("%s aws s3 cp failed: %s" % (utc(), redact((r.stderr or "").strip()[-300:])), flush=True)
    return r.returncode == 0


def pythons_to_install(tasks):
    """Every allowed Python, whatever the tasks name: a task may call uv's managed interpreter of the other version
    with no download (C7's and C8's offline gate under 3.12.15 while the task runs under 3.13.14)."""
    return sorted(set(PYTHONS) | {t["python"] for t in tasks if t.get("python") in PYTHONS})


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def make_executable(path):
    """Add the exec bits when a file lacks them (pip sets them from the wheel; this only guards). A missing file, as
    in the tests' fake paths, is left alone."""
    try:
        mode = os.stat(path).st_mode
        if not mode & 0o111:
            os.chmod(path, mode | 0o755)
    except OSError:
        pass


def install_uv(runner, run=None, isfile=None):
    """uv, pinned to the user data's version, under <work>. -> the uv path, or None.

    First pip from PyPI, as the GPU launchers install uv: `python3 -m pip install --only-binary :all:
    --require-hashes --target <work>/uvpip`, with a requirements line that names the version and the wheel's SHA-256
    from the user data, so pip takes no other file; when that fails (Amazon Linux 2023 may have no pip), python3-pip
    is added once with dnf and pip runs again. Only if pip fails too: uv's official installer, fetched with curl
    (-f, so an HTTP error is a failure) and run with sh into <work>/uvbin.

    Why (2026-12-12): launch cpu1's setup stopped before any task because the installer fetch, then made with urllib,
    got HTTP 403 twice. The log names no cause; a block of urllib's own user agent is the likely one. The installer is
    now the fallback and curl fetches it. run(argv, **kw) and isfile(path) are injected by the tests."""
    run = run or subprocess.run
    isfile = isfile or os.path.isfile
    w = runner.work
    if SHA256_RE.match(runner.uv_sha256 or ""):
        req = os.path.join(w, "uv-req.txt")
        with open(req, "w", encoding="ascii", newline="\n") as f:
            f.write("uv==%s --hash=sha256:%s\n" % (runner.uv_version, runner.uv_sha256))
        pip = [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--no-input",
               "--only-binary", ":all:", "--require-hashes", "--ignore-requires-python",
               "--target", os.path.join(w, "uvpip"), "-r", req]
        rc = run(pip).returncode
        if rc != 0:
            runner.log("pip install of uv failed (rc %d); adding python3-pip with dnf, then pip once more" % rc)
            run(["dnf", "-y", "-q", "install", "python3-pip"])
            rc = run(pip).returncode
        uv = os.path.join(w, "uvpip", "bin", "uv")
        if rc == 0 and isfile(uv):
            make_executable(uv)
            runner.log("uv installed with pip (wheel SHA-256 as in the user data)")
            return uv
        runner.log("uv install with pip failed (rc %d); trying uv's official installer" % rc)
    else:
        runner.log("no wheel SHA-256 for uv in the user data; pip not tried")
    inst = os.path.join(w, "uv-install.sh")
    url = "https://astral.sh/uv/%s/install.sh" % runner.uv_version
    rc = run(["curl", "-fsSL", "--retry", "2", "--max-time", "120", "-o", inst, url]).returncode
    if rc != 0 or not isfile(inst):
        runner.log("uv installer download failed (curl rc %d)" % rc)
        return None
    env = dict(os.environ, UV_INSTALL_DIR=os.path.join(w, "uvbin"), UV_NO_MODIFY_PATH="1",
               INSTALLER_NO_MODIFY_PATH="1")
    rc = run(["sh", inst], env=env).returncode
    if rc != 0:      # the installer unpacks with tar; the AMI should have it, but add it once if not
        run(["dnf", "-y", "-q", "install", "tar", "gzip"])
        rc = run(["sh", inst], env=env).returncode
    home = os.environ.get("HOME", "/root")
    uv = next((p for p in (os.path.join(w, "uvbin", "uv"), os.path.join(w, "uvbin", "bin", "uv"),
                           os.path.join(home, ".local", "bin", "uv")) if isfile(p)), None)
    if rc != 0 or uv is None:
        runner.log("uv install failed (rc %s)" % rc)
        return None
    make_executable(uv)
    runner.log("uv installed with the official installer")
    return uv


def install_uv_and_pythons(runner, run=None, isfile=None):
    """uv (install_uv), checked to report the user data's version, then every allowed Python.
    -> the uv path, or None."""
    run = run or subprocess.run
    uv = install_uv(runner, run, isfile)
    if uv is None:
        return None
    try:
        v = (run([uv, "--version"], capture_output=True, text=True).stdout or "").strip()
    except OSError as e:
        runner.log("uv --version failed: %s" % e)
        return None
    runner.log("uv: %s" % v)
    if runner.uv_version not in v.split():
        runner.log("uv reports %r, not %s" % (v, runner.uv_version))
        return None
    w = runner.work
    env = dict(os.environ, UV_CACHE_DIR=os.path.join(w, "uvcache"),
               UV_PYTHON_INSTALL_DIR=os.path.join(w, "uvpython"))
    for py in pythons_to_install(runner.tasks):
        rc = run([uv, "python", "install", "--no-config", py], env=env).returncode
        if rc != 0:
            runner.log("uv python install %s failed (rc %d)" % (py, rc))
            return None
    return uv


def _arg(argv, name, default=None):
    if name in argv:
        i = argv.index(name)
        if i + 1 < len(argv):
            return argv[i + 1]
    if default is None:
        raise SystemExit("missing %s" % name)
    return default


def main(argv):
    if not argv or argv[0] != "run":
        raise SystemExit("usage: run_tasks.py run --s3 URI --work DIR --deadline EPOCH --uv-version V "
                         "--uv-sha256 HEX --tasks-sha256 HEX --bundle-sha256 HEX [--task-pad-s S] [--kill-grace-s S]")
    r = Runner(_arg(argv, "--s3"), _arg(argv, "--work"), _arg(argv, "--deadline"), _arg(argv, "--uv-version"),
               _arg(argv, "--tasks-sha256"), _arg(argv, "--bundle-sha256"), _arg(argv, "--task-pad-s", "180"),
               _arg(argv, "--kill-grace-s", "60"), uv_sha256=_arg(argv, "--uv-sha256"))

    def on_term(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)     # once: the cleanup below must not be cut short
        raise Stop()
    signal.signal(signal.SIGTERM, on_term)
    return r.run()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: no __pycache__
"""run_tasks (the instance side): every outside effect is a fake handed to Runner (S3 copy, process start, process
group kill, clock, uv install), so no process starts and no network is touched. Tiny synthetic bundles only."""
import ast
import json
import shutil
import signal
import subprocess
import tarfile
from pathlib import Path

import pytest

import launch_cpu_aws as L
import run_tasks as RT

SRC = (Path(RT.__file__)).read_text(encoding="utf-8")
LAUNCH = "s3://bucket-x/e1/cpu/cpu1_20261212T1530Z"


def test_runner_is_python39_stdlib_only():
    ast.parse(SRC, feature_version=(3, 9))
    tree = ast.parse(SRC)
    doc = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "__doc__")
    lines = SRC.splitlines()
    code = "\n".join(lines[:doc.lineno - 1] + lines[doc.end_lineno:])     # the docstring names what it avoids
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert mods <= {"sys", "gzip", "hashlib", "io", "json", "os", "re", "signal", "subprocess", "tarfile", "time",
                    "urllib"}
    for word in ("strict=", "| None", "tomllib", "datetime.UTC", "except*"):   # match: the 3.9 parse above
        assert word not in code, word
    assert all(ord(c) < 128 for c in SRC)


def test_uv_argv_and_redact():
    t = {"id": "c7", "cmd": ["python", "-B", "experiments/c7/run.py", "--k", "1"], "python": "3.12.15",
         "with": ["numpy==2.1.3", "scipy==1.14.1"], "timeout_min": 5, "outputs": ["experiments/c7/out"], "needs": []}
    assert RT.uv_argv(t, "/work/uvbin/uv") == [
        "/work/uvbin/uv", "run", "--no-project", "--no-config", "--python", "3.12.15", "--managed-python",
        "--with", "numpy==2.1.3", "--with", "scipy==1.14.1", "--", "python", "-B", "experiments/c7/run.py", "--k", "1"]
    assert RT.redact("a 123456789012 b 1234567890123 c 12345678901") == "a <acct> b 1234567890123 c 12345678901"
    assert RT.redact("arn:aws:iam::123456789012:root") == "arn:aws:iam::<acct>:root"


# ------------------------------------------------------------------------------------------
# a fake S3, a fake process, a fake clock
class FakeS3(object):
    def __init__(self):
        self.objects, self.puts = {}, []

    def cp(self, src, dst):
        if src.startswith("s3://"):
            if src not in self.objects:
                return False
            Path(dst).write_bytes(self.objects[src])
            return True
        data = Path(src).read_bytes()
        self.objects[dst] = data
        self.puts.append((dst, data))
        return True


class Clock(object):
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeProc(object):
    """Behaves per task id (the script name): writes its outputs and a log line, then exits or times out."""
    pid = 4242

    def __init__(self, argv, cwd, env, stdout, stderr, start_new_session, plan, seen, clock):
        self.argv, self.cwd, self.env = argv, cwd, env
        seen.append(self)
        script = argv[argv.index("--") + 3]
        self.tid = Path(script).stem
        self.behave = plan[self.tid]
        assert start_new_session is True and stderr is subprocess.STDOUT
        stdout.write(("task %s says account 123456789012\n" % self.tid).encode())
        out = Path(cwd) / "experiments" / "demo" / ("out_" + self.tid)
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text('{"ok": 1}', encoding="ascii")
        (Path(cwd) / "experiments" / "demo" / ("stray_" + self.tid + ".txt")).write_text("not an output")
        (out / "__pycache__").mkdir(exist_ok=True)
        (out / "__pycache__" / "x.pyc").write_bytes(b"\x00")
        self.clock, self.waits, self.killed = clock, [], []

    def wait(self, timeout=None):
        self.waits.append(timeout)
        b = self.behave
        if b == "timeout" and not self.killed:
            raise subprocess.TimeoutExpired(self.argv, timeout)
        if b == "stop":
            if len(self.waits) == 1:
                raise RT.Stop()          # SIGTERM reached the runner during this task
            return -15                   # then the group dies of the runner's own SIGTERM
        return 0 if b in ("ok", "timeout") else int(b)


def make_bundle(tmp_path, monkeypatch, ids, timeouts=None):
    """A bundle and tasks.json built by the launcher from a tiny synthetic repository."""
    repo = tmp_path / "repo"
    for tid in ids:
        f = repo / "experiments" / "demo" / (tid + ".py")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("print(1)\n", encoding="ascii")
    monkeypatch.setattr(L, "ROOT", repo)
    tasks = [{"id": tid, "cmd": ["python", "-B", "experiments/demo/%s.py" % tid], "python": "3.12.15",
              "with": ["numpy==2.1.3"], "timeout_min": (timeouts or {}).get(tid, 10),
              "outputs": ["experiments/demo/out_" + tid], "needs": ["experiments/demo"]} for tid in ids]
    assert RT.validate_tasks(tasks, L.need_problem) == []
    b = L.build_bundle(tasks, tmp_path / "built")
    s3 = FakeS3()
    s3.objects[LAUNCH + "/in/bundle.tar.gz"] = Path(b["path"]).read_bytes()
    s3.objects[LAUNCH + "/in/tasks.json"] = Path(b["tasks_path"]).read_bytes()
    return tasks, b, s3


def runner(tmp_path, b, s3, plan, clock=None, deadline=None, install=lambda r: "/fake/uv", seen=None, kills=None,
           tasks_sha=None, bundle_sha=None):
    clock = clock or Clock()
    seen = [] if seen is None else seen
    kills = [] if kills is None else kills
    logs = []
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)

    def popen(argv, **kw):
        return FakeProc(argv, plan=plan, seen=seen, clock=clock, **kw)

    def killpg(pid, sig):
        kills.append((pid, sig))
        for p in seen:
            p.killed.append(sig)
    r = RT.Runner(LAUNCH, str(work), deadline if deadline is not None else clock() + 3 * 3600, "0.12.23",
                  tasks_sha or b["tasks_sha256"], bundle_sha or b["sha256"], task_pad_s=180, kill_grace_s=60,
                  aws_cp=s3.cp, popen=popen, killpg=killpg, now=clock, install=install, log=logs.append)
    return r, seen, kills, logs


def final_status(s3):
    return [{k: e[k] for k in ("task", "state", "rc")} for e in json.loads(s3.objects[LAUNCH + "/status.json"])]


def status_history(s3):
    return [[(e["task"], e["state"], e["rc"]) for e in json.loads(d)] for k, d in s3.puts if k.endswith("status.json")]


def members(data, tmp_path, name):
    p = tmp_path / name
    p.write_bytes(data)
    with tarfile.open(p, "r:gz") as tf:
        return sorted(m.name for m in tf.getmembers())


# ------------------------------------------------------------------------------------------
def test_full_run_order_status_outputs_logs(tmp_path, monkeypatch):
    tasks, b, s3 = make_bundle(tmp_path, monkeypatch, ["c11_sft", "n1_prep", "c7"])
    r, seen, kills, logs = runner(tmp_path, b, s3, {"c11_sft": "ok", "n1_prep": "3", "c7": "timeout"})
    assert r.run() == 0
    assert final_status(s3) == [{"task": "c11_sft", "state": "done", "rc": 0},
                                {"task": "n1_prep", "state": "failed", "rc": 3},
                                {"task": "c7", "state": "failed", "rc": 124}]
    hist = status_history(s3)
    assert hist[0] == [("c11_sft", "running", RT.RC_RUNNING)]               # status goes up as it goes; rc an int
    assert hist[1] == [("c11_sft", "done", 0)]
    assert all(type(rc) is int for snap in hist for _, _, rc in snap)       # contract section 2: rc is an int
    for k, data in s3.puts:                                                 # the launcher's shape check takes each
        if k.endswith("status.json"):
            L.parse_status(data.decode("ascii"), ["c11_sft", "n1_prep", "c7"])
    assert [p.tid for p in seen] == ["c11_sft", "n1_prep", "c7"]            # in order, past a failure
    for p, t in zip(seen, tasks):
        assert p.argv == RT.uv_argv(t, "/fake/uv") and p.cwd == str(tmp_path / "work" / "repo")
        assert p.env["PYTHONDONTWRITEBYTECODE"] == "1" and p.env["PYTHONIOENCODING"] == "utf-8"
        assert p.env["AWS_EC2_METADATA_DISABLED"] == "true"
    assert kills == [(4242, signal.SIGTERM)]                                # the timed-out task's group
    for tid in ("c11_sft", "n1_prep", "c7"):
        assert members(s3.objects["%s/out/%s.tar.gz" % (LAUNCH, tid)], tmp_path, tid + ".tgz") == [
            "experiments/demo/out_%s/result.json" % tid]                    # declared outputs only, no .pyc
        log = s3.objects["%s/logs/%s.log" % (LAUNCH, tid)].decode()
        assert "<acct>" in log and "123456789012" not in log
    order = [k.rsplit("/", 2)[-2:] for k, _ in s3.puts]
    i_out = order.index(["out", "c11_sft.tar.gz"])
    assert order[i_out + 1] == ["logs", "c11_sft.log"] and order[i_out + 2] == ["cpu1_20261212T1530Z", "status.json"]
    assert not (tmp_path / "work" / "bundle.tar.gz").exists()               # removed after the unpack
    assert any("bundle ok" in x for x in logs)


def test_timeout_never_crosses_the_backstop(tmp_path, monkeypatch):
    tasks, b, s3 = make_bundle(tmp_path, monkeypatch, ["c8"], {"c8": 60})
    clock = Clock()
    r, seen, _, _ = runner(tmp_path, b, s3, {"c8": "ok"}, clock=clock, deadline=clock() + 30 * 60)
    r.run()
    assert seen[0].waits[0] <= 30 * 60 - 180                                 # min(timeout, deadline - task pad)


def test_no_time_left(tmp_path, monkeypatch):
    tasks, b, s3 = make_bundle(tmp_path, monkeypatch, ["c8", "c12"])
    clock = Clock()
    r, seen, _, _ = runner(tmp_path, b, s3, {"c8": "ok", "c12": "ok"}, clock=clock, deadline=clock() + 200)
    r.run()
    assert seen == [] and final_status(s3) == [{"task": "c8", "state": "failed", "rc": 91},
                                               {"task": "c12", "state": "failed", "rc": 91}]


@pytest.mark.parametrize("why", ["bundle_sha", "install", "tamper"])
def test_setup_failure_marks_every_task(tmp_path, monkeypatch, why):
    tasks, b, s3 = make_bundle(tmp_path, monkeypatch, ["c8", "c12"])
    kw = {}
    if why == "bundle_sha":
        kw["bundle_sha"] = "0" * 64
    elif why == "install":
        kw["install"] = lambda r: None
    else:   # a bundle whose file no longer matches its manifest line (re-packed, so its own sha is passed)
        src = tmp_path / "t.tar.gz"
        src.write_bytes(s3.objects[LAUNCH + "/in/bundle.tar.gz"])
        d = tmp_path / "t"
        RT.safe_unpack(str(src), str(d))
        (d / "experiments/demo/c8.py").write_text("changed\n")
        with tarfile.open(tmp_path / "bad.tar.gz", "w:gz") as tf:
            for f in sorted(d.rglob("*")):
                if f.is_file():
                    tf.add(str(f), arcname=f.relative_to(d).as_posix())
        s3.objects[LAUNCH + "/in/bundle.tar.gz"] = (tmp_path / "bad.tar.gz").read_bytes()
        kw["bundle_sha"] = RT.sha256_file(str(tmp_path / "bad.tar.gz"))
    r, seen, _, logs = runner(tmp_path, b, s3, {"c8": "ok", "c12": "ok"}, **kw)
    assert r.run() == 1 and seen == []
    assert final_status(s3) == [{"task": "c8", "state": "failed", "rc": 90},
                                {"task": "c12", "state": "failed", "rc": 90}]
    assert any("SETUP FAILED" in x for x in logs)


def test_tasks_json_mismatch_runs_nothing(tmp_path, monkeypatch):
    tasks, b, s3 = make_bundle(tmp_path, monkeypatch, ["c8"])
    r, seen, _, _ = runner(tmp_path, b, s3, {"c8": "ok"}, tasks_sha="f" * 64)
    assert r.run() == 1 and seen == [] and json.loads(s3.objects[LAUNCH + "/status.json"]) == []


def test_sigterm_mid_task(tmp_path, monkeypatch):
    tasks, b, s3 = make_bundle(tmp_path, monkeypatch, ["c11_sft", "n1_prep", "c7"])
    r, seen, kills, _ = runner(tmp_path, b, s3, {"c11_sft": "ok", "n1_prep": "stop", "c7": "ok"})
    assert r.run() == 143
    assert final_status(s3) == [{"task": "c11_sft", "state": "done", "rc": 0},
                                {"task": "n1_prep", "state": "failed", "rc": 143},
                                {"task": "c7", "state": "failed", "rc": 92}]
    assert kills and kills[0] == (4242, signal.SIGTERM)
    assert LAUNCH + "/out/n1_prep.tar.gz" in s3.objects                     # what it wrote still goes up


def test_both_pythons_installed_whatever_the_tasks_name():
    """C7 and C8 run under 3.13.14 and call uv's managed 3.12.15 with no download (their offline gate), and launch 1
    has no 3.12.15 task since contract section 7 row (3); so the runner installs both allowed Pythons."""
    assert RT.pythons_to_install([{"python": "3.13.14"}, {"python": "3.13.14"}]) == ["3.12.15", "3.13.14"]
    assert RT.pythons_to_install([{"python": "3.12.15"}]) == ["3.12.15", "3.13.14"]
    assert RT.pythons_to_install([]) == list(RT.PYTHONS) == ["3.12.15", "3.13.14"]
    assert RT.pythons_to_install([{"python": "3.11.0"}, {}]) == ["3.12.15", "3.13.14"]   # never an unknown one
    assert "for py in pythons_to_install(runner.tasks):" in SRC                 # the install loop uses it


def test_runner_log_goes_to_its_own_key_redacted(tmp_path, monkeypatch):
    """Contract section 7 row (2): the runner's own log goes up as logs/_runner.log, 12-digit runs redacted."""
    tasks, b, s3 = make_bundle(tmp_path, monkeypatch, ["c7", "c8"])
    r, seen, _, _ = runner(tmp_path, b, s3, {"c7": "ok", "c8": "ok"})
    (tmp_path / "work" / "logs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "work" / "logs" / "_runner.log").write_text("boot; account 123456789012 seen\n", encoding="utf-8")
    assert r.run() == 0
    key = LAUNCH + "/logs/_runner.log"
    assert key in s3.objects and s3.objects[key] == b"boot; account <acct> seen\n"
    assert [k for k, _ in s3.puts][-1] == key                                 # the last upload, after every task
    assert final_status(s3) == [{"task": "c7", "state": "done", "rc": 0}, {"task": "c8", "state": "done", "rc": 0}]


def test_validate_rejects_what_the_launcher_rejects():
    good = {"id": "c7", "cmd": ["python", "-B", "experiments/c7/run.py"], "python": "3.13.14", "with": [],
            "timeout_min": 30, "outputs": ["experiments/c7/out"], "needs": ["experiments/c7"]}
    assert RT.validate_tasks([good]) == []
    assert RT.validate_tasks([dict(good, outputs=["paper/x"])])
    assert RT.validate_tasks([dict(good, python="3.12")])


def test_command_that_cannot_start_and_setup_errors(tmp_path, monkeypatch):
    tasks, b, s3 = make_bundle(tmp_path, monkeypatch, ["c8", "c12"])
    r, seen, _, logs = runner(tmp_path, b, s3, {"c8": "ok", "c12": "ok"})
    r.popen = lambda argv, **kw: (_ for _ in ()).throw(FileNotFoundError("uv"))
    assert r.run() == 0
    assert final_status(s3) == [{"task": "c8", "state": "failed", "rc": 127},
                                {"task": "c12", "state": "failed", "rc": 127}]
    shutil.rmtree(tmp_path / "work")

    def broken_install(runner_):
        raise OSError("no network")
    r, seen, _, logs = runner(tmp_path, b, s3, {"c8": "ok", "c12": "ok"}, install=broken_install)
    assert r.run() == 1 and seen == []
    assert [e["rc"] for e in final_status(s3)] == [90, 90] and any("setup error" in x for x in logs)


# ------------------------------------------------------------------------------------------
# uv install (changed 2026-12-12 after launch cpu1's setup stopped on HTTP 403 from the installer fetch)
UVSHA = "565c6e2874dbeae86c02f3dea97255e878fec672659a73d4930c6b93fcab2fff"


class InstallRun(object):
    """A fake subprocess.run for install_uv: records every argv and answers per program, by a plan of return codes;
    a pip or installer run that succeeds creates the uv file where the real one would."""

    def __init__(self, work, plan, version="uv 0.12.23 (x86_64-unknown-linux-gnu)"):
        self.work, self.plan, self.version, self.calls = Path(work), {k: list(v) for k, v in plan.items()}, version, []

    def __call__(self, argv, **kw):
        argv = [str(a) for a in argv]
        self.calls.append(argv)
        if argv[1:3] == ["-m", "pip"]:
            key = "pip"
        elif argv[0] in ("dnf", "curl", "sh"):
            key = argv[0]
        elif argv[1:] == ["--version"]:
            return subprocess.CompletedProcess(argv, 0, stdout=self.version)
        elif argv[1:3] == ["python", "install"]:
            key = "pyinstall"
        else:
            pytest.fail("unexpected command %r" % (argv,))
        rc = self.plan[key].pop(0) if self.plan.get(key) else 0
        if rc == 0 and key == "pip":
            uv = Path(argv[argv.index("--target") + 1]) / "bin" / "uv"
            uv.parent.mkdir(parents=True, exist_ok=True)
            uv.write_text("uv", encoding="ascii")
        if rc == 0 and key == "curl":
            Path(argv[argv.index("-o") + 1]).write_text("#!/bin/sh\n", encoding="ascii")
        if rc == 0 and key == "sh":
            uv = self.work / "uvbin" / "uv"
            uv.parent.mkdir(parents=True, exist_ok=True)
            uv.write_text("uv", encoding="ascii")
        return subprocess.CompletedProcess(argv, rc, stdout="")

    def programs(self):
        out = []
        for c in self.calls:
            if c[1:3] == ["-m", "pip"]:
                out.append("pip")
            elif c[1:] == ["--version"]:
                out.append("version")
            elif c[1:3] == ["python", "install"]:
                out.append("pyinstall " + c[-1])
            else:
                out.append(Path(c[0]).name)
        return out


def _inst_runner(tmp_path, sha=UVSHA):
    logs = []
    r = RT.Runner(LAUNCH, str(tmp_path), 0, "0.12.23", "a" * 64, "b" * 64, log=logs.append, uv_sha256=sha)
    r.tasks = [{"python": "3.13.14"}]
    return r, logs


def test_uv_from_pip_with_the_wheel_hash_first(tmp_path):
    r, logs = _inst_runner(tmp_path)
    run = InstallRun(tmp_path, {})
    uv = RT.install_uv_and_pythons(r, run=run)
    assert uv == str(tmp_path / "uvpip" / "bin" / "uv")
    assert run.programs() == ["pip", "version", "pyinstall 3.12.15", "pyinstall 3.13.14"]      # no curl, no dnf
    pip = run.calls[0]
    for a in ("install", "--require-hashes", "--only-binary", ":all:", "--target", "-r"):
        assert a in pip
    assert pip[0] == sys.executable and pip[pip.index("--only-binary") + 1] == ":all:"
    assert "--ignore-requires-python" in pip        # uv's wheel holds a binary; the AMI's python3 is 3.9
    assert pip[pip.index("--target") + 1] == str(tmp_path / "uvpip")
    req = Path(pip[pip.index("-r") + 1]).read_text(encoding="ascii")
    assert req == "uv==0.12.23 --hash=sha256:%s\n" % UVSHA                    # only that wheel, only that version
    assert any("installed with pip" in x for x in logs)


def test_uv_pip_missing_is_added_with_dnf_once(tmp_path):
    r, logs = _inst_runner(tmp_path)
    run = InstallRun(tmp_path, {"pip": [1, 0]})
    assert RT.install_uv(r, run=run) == str(tmp_path / "uvpip" / "bin" / "uv")
    assert run.programs() == ["pip", "dnf", "pip"]
    assert run.calls[1] == ["dnf", "-y", "-q", "install", "python3-pip"]


def test_uv_installer_is_the_fallback_and_curl_fetches_it(tmp_path):
    r, logs = _inst_runner(tmp_path)
    run = InstallRun(tmp_path, {"pip": [1, 1]})
    assert RT.install_uv(r, run=run) == str(tmp_path / "uvbin" / "uv")
    assert run.programs() == ["pip", "dnf", "pip", "curl", "sh"]
    curl = run.calls[3]
    assert "-f" in curl[1] and curl[-1] == "https://astral.sh/uv/0.12.23/install.sh"   # -f: an HTTP error fails
    assert "import urllib" not in SRC and "urlopen(" not in SRC                # the fetch that got 403 is gone
    assert any("official installer" in x for x in logs)


def test_uv_install_fails_cleanly(tmp_path):
    r, logs = _inst_runner(tmp_path)
    run = InstallRun(tmp_path, {"pip": [1, 1], "curl": [22]})                 # curl -f on an HTTP 403
    assert RT.install_uv_and_pythons(r, run=run) is None
    assert run.programs() == ["pip", "dnf", "pip", "curl"] and any("curl rc 22" in x for x in logs)
    r, logs = _inst_runner(tmp_path / "w2", sha="")                           # no hash: pip is not tried
    (tmp_path / "w2").mkdir()
    run = InstallRun(tmp_path / "w2", {})
    assert RT.install_uv(r, run=run) == str(tmp_path / "w2" / "uvbin" / "uv")
    assert run.programs() == ["curl", "sh"] and any("pip not tried" in x for x in logs)
    r, logs = _inst_runner(tmp_path / "w3")
    (tmp_path / "w3").mkdir()
    run = InstallRun(tmp_path / "w3", {}, version="uv 0.9.0")                 # the wrong uv is refused
    assert RT.install_uv_and_pythons(r, run=run) is None and any("not 0.12.23" in x for x in logs)
    run = InstallRun(tmp_path / "w3", {"pyinstall": [0, 2]})
    assert RT.install_uv_and_pythons(r, run=run) is None and any("python install 3.13.14 failed" in x for x in logs)


def test_main_needs_the_uv_wheel_hash():
    argv = ["run", "--s3", LAUNCH, "--work", "/w", "--deadline", "1", "--uv-version", "0.12.23",
            "--tasks-sha256", "a" * 64, "--bundle-sha256", "b" * 64]
    with pytest.raises(SystemExit) as e:
        RT.main(argv)
    assert "missing --uv-sha256" in str(e.value)
    ud = L.render("cpu2_20261212T1530Z", 80, "a" * 64, "b" * 64, runner=SRC.encode("ascii"))
    assert "--uv-sha256 %s " % L.UV_SHA256 in ud and L.UV_SHA256 == L.F.J.UV_WHEEL_SHA256 == UVSHA
    assert "--uv-version %s " % L.UV_VERSION in ud and L.UV_VERSION == "0.12.23"

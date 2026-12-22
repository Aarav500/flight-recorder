import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""Tests of the test launcher and of the machine's side, on a small made-up repository in a temp folder. AWS is a
fake; a real aws process fails the test before it starts. Run from the repository's root:

    python -B -m pytest -q -p no:cacheprovider experiments/cpu_tests/tests
"""
import hashlib
import json
import os
import shutil
import subprocess
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
REAL = HERE.parents[1]
sys.path.insert(0, str(HERE))
import launch_tests_aws as L  # noqa: E402
import run_suites as S  # noqa: E402

M, Popen, which = L.M, subprocess.Popen, shutil.which
APPROVALS = (HERE / "approvals.json").read_text(encoding="ascii")


@pytest.fixture(autouse=True)
def no_aws(monkeypatch):
    """Three layers: a process named aws (or any shell string) fails the test, the launcher finds no aws to start, and
    there are no credentials."""
    class Guarded(Popen):
        def __init__(self, args, *a, **k):
            if k.get("shell") or isinstance(args, str) or Path(str(args[0])).stem.lower() == "aws":
                pytest.fail("a real aws process was about to start: %r" % (args,))
            super().__init__(args, *a, **k)
    monkeypatch.setattr(subprocess, "Popen", Guarded)
    monkeypatch.setattr(shutil, "which", lambda c, *a, **k: "/nonexistent/aws" if c == "aws" else which(c, *a, **k))
    monkeypatch.setattr(os, "system", lambda c: pytest.fail("os.system: %r" % c))
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(k, "")
    for k in ("AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE"):
        monkeypatch.setenv(k, "/nonexistent")


class FakeAws:
    """Answers the calls the launcher makes, keeps S3 as a dict of bytes and the machines as {launch id: machine}."""
    def __init__(self):
        self.calls, self.s3, self.machines, self.on_launch, self.ls = [], {}, {}, None, None
        self.arn = "arn:aws:iam::%s:user/someone" % M.ACCOUNT

    def __call__(self, argv):
        a = argv[1:]
        self.calls.append(" ".join(a[:2]))

        def ok(out="", rc=0, err=""):
            return types.SimpleNamespace(returncode=rc, stdout=out, stderr=err)
        if a[0] == "s3":
            if a[1] == "ls":
                have = sorted({k[len(a[2]):].split("/")[0] for k in self.s3 if k.startswith(a[2])})
                return self.ls or ok("".join("%27s %s/\n" % ("PRE", x) for x in have), 0 if have else 1)
            src, dst = a[2], a[3]
            if dst.startswith("s3://"):
                self.s3[dst] = Path(src).read_bytes()
            elif src not in self.s3:
                return ok(rc=1, err="404")
            elif dst == "-":
                return ok(self.s3[src].decode())
            else:
                Path(dst).write_bytes(self.s3[src])
            return ok()
        if a[1] == "run-instances":
            if "--dry-run" in a:
                return ok(rc=254, err="An error occurred (DryRunOperation) when calling")
            if self.on_launch:
                return self.on_launch(a)
            return ok(json.dumps({"Instances": [self.start(json.loads(Path(a[3][7:]).read_text())[
                "TagSpecifications"][0]["Tags"][2]["Value"])]}))
        return ok(json.dumps(self.answer(a)))

    def start(self, launch_id, hours=0.0, state="running", ended=""):
        iid = self.machines.get(launch_id, {}).get("InstanceId") or "i-%d" % len(self.machines)
        m = {"InstanceId": iid, "State": {"Name": state}, "StateTransitionReason": ended, "LaunchTime": stamp(hours),
             "Tags": [{"Key": "Name", "Value": "x"}, {"Key": "Launch", "Value": launch_id}]}
        self.machines[launch_id] = m
        return m

    def answer(self, a):
        if a[1] == "get-caller-identity":
            return {"Arn": self.arn, "Account": M.ACCOUNT}
        if a[1] == "get-products":
            text = " ".join(a)
            usage, usd = ("EBS:VolumeUsage.gp3", M.GP3_USD_GB_MONTH) if "gp3" in text else \
                ("USE1-PublicIPv4:InUseAddress", M.IPV4_USD_H) if "IPv4" in text else ("box", M.PRICE_USD_H)
            return {"PriceList": [{"product": {"attributes": {"usagetype": usage}}, "terms": {"OnDemand": {
                "t": {"priceDimensions": {"d": {"pricePerUnit": {"USD": str(usd)}}}}}}}]}
        return {"describe-images": {"Images": [{
            "Name": "al2023-ami-2023.1.1.1-kernel-6.1-x86_64", "Architecture": "x86_64", "State": "available",
            "RootDeviceType": "ebs", "ImageOwnerAlias": "amazon", "RootDeviceName": "/dev/x", "ImageId": "ami-x"}]},
            "get-instance-profile": {"InstanceProfile": {"Roles": [{"RoleName": M.INSTANCE_PROFILE}]}},
            "get-role": {"Role": {"AssumeRolePolicyDocument": "ec2.amazonaws.com"}},
            "describe-instance-type-offerings": {"InstanceTypeOfferings": [{"Location": z} for z in M.SUBNETS]},
            "describe-instances": {"Reservations": [{"Instances": [m]} for m in self.machines.values()
                                                    if m["InstanceId"] in a or "--filters" in a]}}[a[1]]


def stamp(hours_ago=0.0, form=L.UTC):
    return (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).strftime(form)


GOOD = '''
import os, subprocess, pytest
from pathlib import Path
def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
@pytest.mark.parametrize("x", [1, 2])
def test_pass(x): pass
def test_place():
    assert os.environ["AWS_CONFIG_FILE"] == "/nonexistent" and Path(os.environ["HOME"]).name == "zqhome"
    assert Path("pyproject.toml").is_file() and not Path("runs").exists() and not Path("other.txt").exists()
def test_git():
    assert git("show", "HEAD:runs/old.txt") == "old" and git("for-each-ref") == ""
    assert git("status", "--porcelain", "experiments/good", "pyproject.toml") == \\
        "M experiments/good/tests/test_good.py"          # and not pyproject.toml, for its CRLF line ends
def test_drop(): assert 0
def test_drop_not(): pass
@pytest.mark.skip(reason="listed")
def test_skip(): pass
'''


def row(sid, body, minutes=2, **k):
    r = dict({"id": sid, "path": "experiments/%s/tests" % sid, "python": "3.13.14", "needs_git": False,
              "timeout_min": minutes, "min_passed": 1, "expect_skipped": [], "linux_failures": [],
              "withheld_failures": [],
              "needs": ["experiments/%s/tests" % sid, "pyproject.toml"]}, **k)
    return r, {"experiments/%s/tests/test_%s.py" % (sid, sid): body}


class Lab:
    """A made-up repository with real git, pushed as origin/main, and the launcher pointed at it."""
    def __init__(self, tmp, mp):
        self.root, self.aws, self.tmp = tmp / "repo", FakeAws(), tmp
        for f in (M.LAUNCHER_PATH, M.RUNNER_PATH) + tuple(M.IMPORTED_PATHS) + tuple(
                L.OWN + f for f in ("launch_tests_aws.py", "run_suites.py")):
            self.put(f, (REAL / f).read_bytes())
        self.put("pyproject.toml", "[tool.pytest.ini_options]\r\n")
        self.put("runs/old.txt", "old")
        self.put(L.OWN + "approvals.json", APPROVALS)
        self.suites(row("good", GOOD))
        self.git("init", "-q")
        self.commit()
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        mp.setattr(L, "ROOT", self.root)
        mp.setattr(M.F, "ROOT", self.root)
        mp.setattr(M, "RUNS_DIR", self.root / "runs" / "cpu_tests")
        mp.setattr(M, "LOCK", self.root / "runs" / "cpu_tests" / "launch.lock")
        mp.setattr(M, "_run", self.aws)

    def put(self, rel, data):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data.encode() if isinstance(data, str) else data)

    def suites(self, *rows):
        for _, files in rows:
            for rel, text in files.items():
                self.put(rel, text)
        self.put(L.OWN + "suites.json", json.dumps({"with": ["pytest==9.0.3"], "suites": [r for r, _ in rows]}))

    def git(self, *a):
        subprocess.run(["git", "-C", str(self.root), "-c", "user.name=Some Author", "-c", "user.email=some@one.test",
                        "-c", "core.autocrlf=input", *a], check=True, capture_output=True)

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "x")

    def files(self):
        return {p.relative_to(self.root).as_posix(): p.read_bytes() for p in self.root.rglob("*")
                if p.is_file() and ".git" not in p.parts}

    def record(self, name, **rec):
        self.put("runs/cpu_tests/%s/launch.json" % name, json.dumps(rec))

    def old(self, hours, worst=0.597, machine="running", **rec):
        """A launch of some hours ago, with its record, its folder on S3 and maybe its machine."""
        lid = stamp(hours, "tests_%Y%m%dT%H%MZ")
        self.record(lid, launch_id=lid, submitted_utc=stamp(hours), worst_case_usd=worst, backstop_min=91,
                    boot_slack_min=5, **rec)
        self.aws.s3[M.s3_uri(lid) + "/in/tasks.json"] = b"[]"
        if machine:
            self.aws.start(lid, hours, machine)
        return lid

    def submit(self, ids):
        return L.cli(["--submit", "--suites=" + ids, "--plan-id=" + L.plan_id()])

    def newest(self):
        d = M.launch_dirs()[-1]
        return d, json.loads((d / "launch.json").read_text())

    def machine(self):
        """What run_tasks.py does on the machine, with its own unpacker, schema and packer."""
        d, rec = self.newest()
        repo, base = self.tmp / "work" / "repo", M.s3_uri(d.name)
        (self.tmp / "b.tgz").write_bytes(self.aws.s3[base + "/in/bundle.tar.gz"])
        assert not M.RT.check_manifest(str(repo), M.RT.safe_unpack(str(self.tmp / "b.tgz"), str(repo)))
        task, = json.loads(self.aws.s3[base + "/in/tasks.json"])
        assert not M.RT.validate_tasks([task])
        p = subprocess.run([sys.executable] + task["cmd"][1:], cwd=repo, capture_output=True, text=True)
        M.RT.pack_outputs(task, str(repo), str(self.tmp / "o.tgz"))
        self.aws.s3[base + "/out/suites.tar.gz"] = (self.tmp / "o.tgz").read_bytes()
        self.aws.s3[base + "/logs/suites.log"] = p.stdout.encode()
        self.finish(base, p.returncode)
        return p

    def finish(self, base, rc):
        self.aws.s3[base + "/status.json"] = json.dumps(
            [{"task": "suites", "state": "failed" if rc else "done", "rc": rc, "ts": "t"}]).encode()
        for m in self.aws.machines.values():
            m["State"]["Name"] = "terminated"


@pytest.fixture
def lab(tmp_path, monkeypatch):
    return Lab(tmp_path, monkeypatch)


def count(name):
    return L.counted_usd(L.records()[name])


def refusal(f, *a):
    with pytest.raises(SystemExit) as e:
        f(*a)
    assert "REFUSE" in str(e.value.code)
    return str(e.value.code)


# ---- the guard
def test_no_test_can_start_the_aws_cli():
    assert M.aws_argv(["sts", "get-caller-identity"])[0] == "/nonexistent/aws"
    for f in (lambda: M._run(M.aws_argv(["sts", "get-caller-identity"])),
              lambda: subprocess.run("/nonexistent/aws s3 ls", shell=True),
              lambda: subprocess.check_output(["/no such folder/aws.exe", "s3", "ls"]),
              lambda: M.F.aws("us-east-1", "ec2", "describe-instances")):
        with pytest.raises(pytest.fail.Exception, match="real aws process"):
            f()


# ---- one launch from plan to verdict
def test_plan_submit_run_and_collect(lab, capsys):
    good, files = row("good", GOOD + "\n# edited\n", needs_git=True,
                      expect_skipped=[{"test": "test_good.py::test_skip", "why": "listed"}],
                      withheld_failures=[{"test": "test_good.py::test_drop", "why": "x"},
                                         {"test": "test_good.py::test_gone", "why": "x"}])
    leak = "def test_a(capsys):\n    with capsys.disabled(): print('0' * 6 + '123456', 'C:/Users/zed/x')\n"
    lab.suites((good, files), row("two", leak))
    before = lab.files()
    assert L.cli(["--plan", "--suites=all"]) == 0
    out = capsys.readouterr().out
    assert "worst case (budget check" in out and "would REFUSE" not in out and L.plan_id() in out
    assert "deselected and still have to run on the PC: test_good.py::test_drop" in out
    assert lab.aws.calls == [] and lab.files() == before

    assert L.cli(["--dry-run", "--suites=all"]) == 0
    assert "ec2 run-instances" in lab.aws.calls and not lab.aws.s3 and lab.files() == before

    assert lab.submit("all") == 0
    d, rec = lab.newest()
    assert rec["instance_id"] == "i-0" and rec["git_head"] == M.git_head() and M.ACCOUNT not in json.dumps(rec)
    assert L.spent_usd() == pytest.approx(rec["worst_case_usd"]) and rec["worst_case_usd"] <= L.LAUNCH_USD
    assert "experiments/good/tests/test_good.py" in (d / "shipped_lf.sha256").read_text()
    assert L.cli(["--status"]) == 0
    assert "still running" in refusal(L.cli, ["--collect"])

    p = lab.machine()
    assert p.returncode == 0, p.stdout + p.stderr
    capsys.readouterr()
    assert L.cli(["--collect"]) == 0
    out = capsys.readouterr().out
    assert out.rstrip().endswith("PASS") and "passed 5, failed 0, errors 0, skipped 1" in out
    assert "1 deselected, still to run on the PC: experiments/good/tests/test_good.py::test_drop\n" in out
    assert "not collected: test_good.py::test_gone" in out and "2 test(s) were deselected or skipped" in out
    assert "1 skipped: experiments/good/tests/test_good.py::test_skip\n" in out
    assert "[acct] C:/Users/[name]/x" in (d / "out/suites/two.log").read_text()
    assert L.cli(["--collect"]) == 0                                       # a second time changes nothing
    after = lab.files()
    assert {k: v for k, v in after.items() if not k.startswith("runs/cpu_tests/")} == before
    assert L.spent_usd() < 0.10                                            # it ended at once: 5 min of boot slack


def test_each_way_to_fail_is_a_fail(lab, capsys):
    lab.suites(row("bad", "def test_ok(): pass\ndef test_no(): assert 0\n"),
               row("crash", "import os\nos._exit(0)\n"),
               row("skips", "import pytest\ndef test_ok(): pass\ndef test_s(): pytest.skip('surprise')\n"),
               row("module", "import pytest\npytest.importorskip('no_such_module_zq')\n"),
               row("few", "def test_ok(): pass\n", min_passed=2),
               row("none", "import pytest\ndef test_s(): pytest.skip('listed')\n",
                   expect_skipped=[{"test": "test_none.py::test_s", "why": "listed"}]),
               row("slow", "import time\ndef test_s(): time.sleep(600)\n", minutes=0.05))
    assert lab.submit("all") == 0
    assert lab.machine().returncode == 1
    capsys.readouterr()
    assert L.cli(["--collect"]) == 1
    out = capsys.readouterr().out
    assert out.rstrip().endswith("FAIL") and out.count("\nFAIL ") == 7
    for text in ("failed: experiments/bad/tests/test_bad.py::test_no", "no test counts: pytest wrote no junit XML",
                 "with that reason: experiments/skips/tests/test_skips.py::test_s (surprise)",
                 "with that reason: experiments/module/tests/test_module.py (", "only 0 passed, and its row wants 1",
                 "only 1 passed, and its row wants 2", "stopped at its 0.05 min timeout"):
        assert text in out, text


def test_a_result_that_is_not_there_is_a_fail(lab, capsys):
    assert lab.submit("good") == 0
    lab.finish(M.s3_uri(lab.newest()[0].name), 0)       # the machine says done, and there's no output
    assert L.cli(["--collect"]) == 1
    assert "isn't in summary.json" in capsys.readouterr().out


def test_collect_refuses_a_file_outside_its_folder(lab, capsys):
    assert lab.submit("good") == 0
    base, src = M.s3_uri(lab.newest()[0].name), lab.tmp / "x"
    (src / "experiments").mkdir(parents=True)
    (src / "experiments" / "evil.py").write_text("x")
    M.RT.pack_outputs({"outputs": ["experiments/evil.py"]}, str(src), str(lab.tmp / "o.tgz"))
    lab.aws.s3[base + "/out/suites.tar.gz"] = (lab.tmp / "o.tgz").read_bytes()
    lab.finish(base, 0)
    assert L.cli(["--collect"]) == 1
    assert "nothing unpacked" in capsys.readouterr().out
    assert not any(k.endswith("evil.py") for k in lab.files())


def test_the_verdict_on_bare_summaries():
    r, _ = row("a", "", min_passed=3, expect_skipped=[{"test": "test_a.py::s", "why": "no wheel"}])
    fine = {"passed": 3, "failed": 0, "errors": 0, "skipped": 0, "rc": 0, "skipped_tests": [], "failed_tests": []}
    def skip(name, why):
        return {"skipped_tests": [{"test": "experiments/a/tests/test_a.py::" + name, "why": why}]}
    lines, ok = S.report([r], {"a": fine}, ["b: blocked"])
    assert ok and lines[-2:] == ["not in this launch: b: blocked", "PASS"] and "didn't skip: test_a.py::s" in lines[1]
    lines, ok = S.report([r], {"a": dict(fine, **skip("s", "no wheel here"))})
    assert ok and "1 skipped" in lines[1] and "1 test(s) were deselected or skipped" in lines[2]
    for change in ({"passed": None}, {"passed": 0}, {"passed": 2}, {"rc": 1}, {"rc": None}, {"errors": 1},
                   skip("t", "no wheel"), skip("s", "a needed file is gone")):
        assert not S.report([r], {"a": dict(fine, **change)})[1], change
    assert not S.report([r], {})[1] and not S.report([], {})[1]


def test_redact_removes_what_collect_would_refuse(monkeypatch):
    monkeypatch.setattr(S, "NAMES", {"Some Author"})
    text = S.redact("b-%s C:\\\\Users\\\\zed\\\\x /Users/zed/y by some author" % M.ACCOUNT)
    assert text == "b-[acct] C:\\\\Users\\\\[name]\\\\x /Users/[name]/y by [author]"


# ---- refusals before anything is spent
def test_refuses_over_the_total(lab):
    for i in range(9):
        lab.record("tests_%d" % i, worst_case_usd=0.55)
    assert "above the USD 5.00 total" in refusal(lab.submit, "good")
    assert lab.aws.calls == [] and not M.LOCK.exists()


def test_what_a_launch_counts(lab):
    t, hour = {"submitted_utc": "2026-12-22T10:00:00Z", "worst_case_usd": 0.5}, M.hourly()
    lab.record("lost", **t)
    lab.record("ended", ended_utc="2026-12-22T10:25:00Z", **t)
    lab.record("seen_late", ended_utc="2026-12-23T10:25:00Z", **t)
    lab.record("overrun", ended_utc="2026-12-23T06:00:00Z", end_from_aws=True, **t)
    lab.record("short", launched_utc="2026-12-22T10:01:00Z", ended_utc="2026-12-22T10:31:00Z", end_from_aws=True, **t)
    lab.record("up", last_up_utc="2026-12-23T06:00:00Z", **t)
    lab.record("then_gone", last_up_utc="2026-12-22T10:01:00Z", gone_utc="2026-12-23T06:00:00Z", **t)
    lab.record("backwards", ended_utc="2026-12-22T09:00:00Z", **t)
    lab.record("no_capacity", not_launched=["us-east-1a:x"], **t)
    lab.record("dear", worst_case_usd=0.9)
    lab.record("odd", worst_case_usd=float("nan"))
    lab.put("runs/cpu_tests/broken/launch.json", "{")
    lab.put("runs/cpu_tests/empty/tasks.json", "[]")
    got = {n: round(L.counted_usd(r), 4) for n, r in L.records().items()}
    assert got == {"lost": 0.5, "ended": round(hour / 2, 4), "seen_late": 0.5, "overrun": round(20 * hour, 4),
                   "short": round(hour / 2, 4), "up": round(20 * hour, 4), "then_gone": 0.5, "backwards": 0.5,
                   "no_capacity": 0, "dear": 0.9, "odd": 0.6, "broken": 0.6, "empty": 0.6}
    assert L.spent_usd() == pytest.approx(sum(got.values()), abs=1e-3)


def test_an_older_machine_past_its_backstop(lab, capsys):
    """It's named by --status although it isn't the newest launch, it counts for all its hours, and nothing new
    starts, first because it's up and then because of what it cost."""
    assert lab.submit("good") == 0
    newest = lab.newest()[0].name
    lab.finish(M.s3_uri(newest), 0)
    old = lab.old(20)
    capsys.readouterr()
    assert L.cli(["--status"]) == 2
    out = capsys.readouterr().out
    assert "%s isn't over" % old in out and "PAST BACKSTOP: up 20.0 h" in out and newest + ": instance" in out
    assert count(old) == pytest.approx(20 * M.hourly(), abs=0.01)
    sent = lab.aws.calls.count("s3 cp")
    said = refusal(lab.submit, "good")
    assert "above the USD 5.00 total" in said and lab.aws.calls.count("s3 cp") == sent
    lab.record(old, submitted_utc=stamp(20), worst_case_usd=0.597)          # as if nobody had looked before
    said = refusal(lab.submit, "good")
    assert old in said and "PAST BACKSTOP" in said and lab.aws.calls.count("s3 cp") == sent
    lab.aws.start(old, 20, "terminated", "User initiated (%s GMT)" % stamp(4, "%Y-%m-%d %H:%M:%S"))
    assert L.cli(["--status", "--launch-id=" + newest]) == 0
    assert count(old) == pytest.approx(16 * M.hourly(), abs=0.01)
    assert "above the USD 5.00 total" in refusal(lab.submit, "good")


def test_launches_that_only_aws_knows(lab, capsys):
    """The folder was cleaned, or the launches came from another clone."""
    for i in range(10, 19):
        lab.aws.s3["%s/in/tasks.json" % M.s3_uri("tests_202612%dT0000Z" % i)] = b"[]"
    assert L.cli(["--dry-run", "--suites=good"]) == 0
    out = capsys.readouterr().out
    assert "no readable record here for tests_20261210T0000Z: it counts USD 0.6000" in out
    assert "so far count USD 5.4000" in out and "would REFUSE: recorded CPU launches USD 5.4000" in out
    assert "above the USD 5.00 total" in refusal(lab.submit, "good")
    lab.aws.s3.clear()
    lab.aws.ls = types.SimpleNamespace(returncode=254, stdout="", stderr="An error occurred (AccessDenied)")
    assert "couldn't be listed" in refusal(lab.submit, "good")
    lab.aws.ls = None
    lab.aws.start(stamp(3, "tests_%Y%m%dT%H%MZ"), 3)                        # a machine without any record
    assert "PAST BACKSTOP" in refusal(lab.submit, "good") and "s3 cp" not in lab.aws.calls


def test_a_launch_whose_answer_is_lost(lab, capsys):
    """Its machine runs. A second --submit starts no other one, and --status and --collect find it by its tag."""
    def lost(a):
        assert lab.newest()[1]["instance_id"] is None                      # the record is there before the machine
        lab.aws.start(lab.newest()[0].name)
        return types.SimpleNamespace(returncode=255, stdout="", stderr="Read timeout on endpoint URL")
    lab.aws.on_launch = lost
    assert "worst case" in refusal(lab.submit, "good")
    d, rec = lab.newest()
    assert count(d.name) == pytest.approx(rec["worst_case_usd"]) and L.spent_usd() > 0.1
    lab.aws.on_launch = None
    said = refusal(lab.submit, "good")
    assert d.name in said and "its machine i-0 is running" in said and len(lab.aws.machines) == 1
    assert L.cli(["--status"]) == 0 and lab.newest()[1]["instance_id"] == "i-0"
    lab.machine()
    capsys.readouterr()
    L.cli(["--collect"])
    assert "passed 4, failed 2" in capsys.readouterr().out                  # its result is here


def test_a_launch_that_started_no_machine(lab):
    """Minutes ago: AWS may still list it late, so nothing new starts. Later it's over, and keeps its worst case."""
    old, new = lab.old(1, machine=None, instance_id=None), lab.old(0.1, machine=None, instance_id=None)
    said = refusal(lab.submit, "good")
    assert new in said and "lists no machine for it yet" in said and old not in said
    assert "gone_utc" in L.records()[old] and count(old) == 0.597
    assert "no instance id" in refusal(L.cli, ["--status"])


@pytest.mark.parametrize("fails", [3, 99])
def test_the_record_is_held_open_by_another_program(lab, capsys, monkeypatch, fails):
    write, left = M.write_json, [fails]

    def held(path, rec):
        if rec.get("instance_id") and left[0]:
            left[0] -= 1
            raise PermissionError(5, "Access is denied")
        write(path, rec)
    monkeypatch.setattr(M, "write_json", held)
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    assert lab.submit("good") == (0 if fails == 3 else 1)
    assert "i-0 in us-east-1a" in capsys.readouterr().out                   # on screen either way
    assert lab.newest()[1]["instance_id"] == ("i-0" if fails == 3 else None)
    left[0] = 0
    assert L.cli(["--status"]) == 0 and lab.newest()[1]["instance_id"] == "i-0"


def test_a_reboot_powers_the_machine_off(lab, monkeypatch):
    b = {"tasks_sha256": "a" * 64, "sha256": "b" * 64}
    lines = L.render("tests_20261222T0000Z", 91, b).split("\n")
    i = lines.index("shutdown -h +91")
    assert L.PER_BOOT in lines[i + 1] and "\n".join(lines[:i + 1] + lines[i + 2:]) == M.render(
        "tests_20261222T0000Z", 91, "a" * 64, "b" * 64)
    root = (lab.tmp / "m").as_posix()                                       # git brings a shell on Windows too
    lab.git("-c", "alias.zq=!" + lines[i + 1].replace("/var/lib/cloud", root), "zq")
    script = Path(L.PER_BOOT.replace("/var/lib/cloud", root))
    assert script.read_bytes() == b"#!/bin/sh\nshutdown -h now\n"
    assert os.name == "nt" or os.access(script, os.X_OK)
    monkeypatch.setattr(M, "USER_DATA", M.USER_DATA.replace("shutdown -h +", "shutdown -P +"))
    assert "no single line" in refusal(L.render, "tests_20261222T0000Z", 91, b)


def test_no_capacity_counts_nothing(lab):
    lab.aws.on_launch = lambda a: types.SimpleNamespace(
        returncode=254, stdout="", stderr="An error occurred (InsufficientInstanceCapacity) when calling")
    with pytest.raises(SystemExit, match="NOT LAUNCHED"):
        lab.submit("good")
    assert L.spent_usd() == 0


def test_an_upload_that_fails_counts_nothing(lab, monkeypatch):
    run = M.run_aws
    monkeypatch.setattr(M, "run_aws", lambda a, *r: types.SimpleNamespace(returncode=1, stdout="", stderr="no")
                        if a[:2] == ["s3", "cp"] and a[3].endswith("tasks.json") else run(a, *r))
    assert "upload of in/tasks.json failed" in refusal(lab.submit, "good")
    assert lab.newest()[1]["not_launched"] and L.spent_usd() == 0 and not lab.aws.machines


def test_refuses_an_unpushed_head(lab):
    lab.put("new.txt", "x")
    lab.commit()
    lab.git("branch", "origin/main")            # a local branch of that name isn't the pushed one
    assert "not on origin/main" in refusal(lab.submit, "good")
    assert lab.aws.calls == []


def test_refuses_when_a_runner_file_changed_since_the_plan(lab):
    old = L.plan_id()
    lab.put(M.RUNNER_PATH, (lab.root / M.RUNNER_PATH).read_bytes() + b"\n")
    assert "Run --plan again" in refusal(L.cli, ["--submit", "--suites=good", "--plan-id=" + old])
    assert "Run --plan again" in refusal(L.cli, ["--submit", "--suites=good"])
    assert lab.aws.calls == []


@pytest.mark.parametrize("name", ["run_suites.py", "suites.json"])
def test_refuses_when_a_shipped_file_changes_after_the_check(lab, monkeypatch, name):
    gather = M.gather

    def edited(*a):
        lab.put(L.OWN + name, (lab.root / L.OWN / name).read_bytes() + b"\n")
        return gather(*a)
    monkeypatch.setattr(M, "gather", edited)
    assert "changed while this ran" in refusal(lab.submit, "good")
    assert lab.aws.calls == []


def test_refuses_without_the_committed_approval(lab):
    lab.put(L.OWN + "approvals.json", APPROVALS.replace("5.00,", "9.00,", 1))
    assert "approvals.json" in refusal(lab.submit, "good")
    lab.commit()
    lab.git("update-ref", "refs/remotes/origin/main", "HEAD")
    assert "total_usd" in refusal(lab.submit, "good")


def test_root_needs_the_flag_and_the_words(lab):
    lab.aws.arn = "arn:aws:iam::%s:root" % M.ACCOUNT
    assert "--allow-root" in refusal(lab.submit, "good")
    assert "s3 cp" not in lab.aws.calls
    assert L.cli(["--submit", "--suites=good", "--plan-id=" + L.plan_id(), "--allow-root"]) == 0


@pytest.mark.parametrize("need", [
    "runs/old.txt", "Runs/old.txt", "docs/a.md", "experiments/usd0_1210/causal/c3_other.py", "experiments/usd0_1210",
    "experiments/usd0_1210/causal", "experiments/USD0_1210/causal/c3_forms.py", "paper/draft.md",
    "paper/analysis", "e2gen/runs/r/sealed/s.json", "a/.git/config", "a/key.pem", ".env", "../x",
    "_ext/apps/train.jsonl"])
def test_refuses_a_forbidden_path(lab, need):
    if ".git/" not in need and not need.startswith("."):
        lab.put(need + ("/x.py" if need == "paper/analysis" else ""), "x")
    r, files = row("good", GOOD)
    r["needs"].append(need)
    lab.suites((r, files))
    assert need in refusal(L.cli, ["--plan", "--suites=good"])


def test_the_one_held_back_file_ships_by_exact_path_and_bytes(lab, capsys, monkeypatch):
    """experiments/usd0_1210/causal/c3_forms.py, on the author's word. Its neighbours stay behind, and so does it
    once a byte differs."""
    (held, _), = L.HELD_OK.items()
    lab.put(held, "x = 1\n")
    lab.put(held.replace("c3_forms", "c3_other"), "x = 2\n")
    r, files = row("good", GOOD)
    r["needs"].append(held)
    lab.suites((r, files))
    assert "isn't the version the author let through" in refusal(L.cli, ["--plan", "--suites=good"])
    monkeypatch.setitem(L.HELD_OK, held, hashlib.sha256(b"x = 1\n").hexdigest())
    capsys.readouterr()
    assert L.cli(["--plan", "--suites=good", "--out=" + str(lab.tmp / "o")]) == 0
    assert "on the author's word: " + held in capsys.readouterr().out
    manifest = (lab.tmp / "o" / "MANIFEST.sha256").read_text()
    assert held in manifest and "c3_other" not in manifest


def test_a_sealed_folder_inside_a_needed_one_stays_behind(lab, capsys):
    lab.put("e2gen/a.py", "x")
    lab.put("e2gen/sealed/s.json", "x")
    r, files = row("good", GOOD)
    r["needs"].append("e2gen")
    lab.suites((r, files))
    assert L.cli(["--plan", "--suites=good", "--out=" + str(lab.tmp / "o")]) == 0
    assert "not shipped: e2gen/sealed" in capsys.readouterr().out
    manifest = (lab.tmp / "o" / "MANIFEST.sha256").read_text()
    assert "e2gen/a.py" in manifest and "sealed" not in manifest and "head.bundle" not in manifest


def test_a_link_to_a_forbidden_folder_never_ships(lab):
    link = lab.root / "experiments" / "good" / "tests" / "data"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(lab.root / "runs"), str(link))
        assert "reached through a link" in refusal(L.cli, ["--plan", "--suites=good"])
        os.rmdir(link)
    else:
        link.symlink_to(lab.root / "runs")
        assert L.cli(["--plan", "--suites=good", "--out=" + str(lab.tmp / "o")]) == 0
        assert "old.txt" not in (lab.tmp / "o" / "MANIFEST.sha256").read_text()


def test_all_names_what_it_leaves_out(lab, capsys):
    """Blocked rows, and test folders that no row names, on the plan and beside the verdict."""
    lab.suites(row("good", "def test_ok(): pass\n"), row("stuck", GOOD, blocked="needs a file"))
    for folder in ("lane", "lane/sub", "usd0_1210/x", "lane/no_test_file"):
        lab.put("experiments/%s/tests/%s.py" % (folder, "helper" if "no_test" in folder else "test_x"), GOOD)
    lab.put("experiments/flat/test_x.py", GOOD)
    lab.put("experiments/flat/sub/test_x.py", GOOD)
    lab.put("experiments/notatest/test_x.py", "x = 1\n")
    left = ["stuck: needs a file"] + ["experiments/%s: it has no row in suites.json" % f for f in
                                      ("flat", "flat/sub", "lane/sub/tests", "lane/tests")]
    assert L.cli(["--plan", "--suites=all"]) == 0
    assert [x[10:] for x in capsys.readouterr().out.split("\n") if x.startswith("left out: ")] == left
    assert lab.submit("all") == 0
    lab.machine()
    assert L.cli(["--collect"]) == 0
    assert capsys.readouterr().out.endswith("".join("not in this launch: %s\n" % x for x in left) + "PASS\n")
    for ids in ("stuck", "nope", "good,good"):
        assert "suite" in refusal(L.cli, ["--plan", "--suites=" + ids])


def test_names_every_row_with_a_file_that_is_gone(lab):
    (a, files), (b, _) = row("good", GOOD), row("two", GOOD)
    a["needs"].append("gone.md")
    b["needs"].append("lost.md")
    lab.suites((a, files), (b, _))
    said = refusal(L.cli, ["--plan", "--suites=all"])
    assert "suite good needs gone.md: does not exist" in said and "suite two needs lost.md: does not exist" in said


def test_refuses_a_runner_that_renamed_a_constant(lab, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    src = (lab.root / M.LAUNCHER_PATH).read_text(encoding="utf-8")
    lab.put(M.LAUNCHER_PATH, src.replace("\nLOCK = ", "\nLOCK_FILE = "))
    assert "has no LOCK any more" in refusal(L.load_runner)


# ---- the committed files
def test_suites_json_and_approvals():
    doc = json.loads((HERE / "suites.json").read_text(encoding="ascii"))
    rows = doc["suites"]
    assert len({r["id"] for r in rows}) == len(rows) and all(M.RT.PIN_RE.match(w) for w in doc["with"])
    for r in rows:
        assert set(r) - {"blocked"} == {"id", "path", "python", "needs_git", "timeout_min", "min_passed", "needs",
                                        "expect_skipped", "linux_failures", "withheld_failures"}, r["id"]
        assert any((r["path"] + "/").startswith(n + "/") for n in r["needs"]), r["id"]
        assert "pyproject.toml" in r["needs"], r["id"]
        assert not [n for n in r["needs"] if M.excluded(n)], r["id"]
        assert r["min_passed"] > 0 or r.get("blocked"), r["id"]
        for e in r["expect_skipped"] + r["linux_failures"] + r["withheld_failures"]:    # each names a real test
            f, *names = e["test"].split("[")[0].split("::")
            src = REAL / r["path"] / f                      # the test machine has no other suite's files
            assert not src.is_file() or not names or "def %s(" % names[-1] in src.read_text(encoding="utf-8"), e
    minutes, _ = L.task_minutes([r for r in rows if not r.get("blocked")])
    assert M.worst_case([{"timeout_min": minutes}])["usd"] <= L.LAUNCH_USD
    appr = json.loads(APPROVALS)
    assert appr["total_usd"] == L.TOTAL_USD and M.approvals_problems(appr, L.NAME, True) == []
    assert M.RUNS_DIR == M.LOCK.parent == REAL / "runs" / "cpu_tests"
    (held, sha), = L.HELD_OK.items()        # one file; not in git, so a clone doesn't have it
    if (REAL / held).is_file():
        assert hashlib.sha256((REAL / held).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == sha
    assert shutil.which("git")


def test_rows_hold_what_the_review_found_missing():
    rows = {r["id"]: r for r in json.loads((HERE / "suites.json").read_text(encoding="ascii"))["suites"]}
    for sid, need in (("j5_screen", "experiments/j5_task_pool"),
                      ("c19_protocol_tests", "experiments/c19_protocol_tests/blinded3/code_freeze.sha256"),
                      ("cpu_runner", "experiments/kjudge_crosscheck/launch_tasks_DRAFT.json")):
        assert need in rows[sid]["needs"], sid
    assert [e["test"] for e in rows["j8_toy_harness"]["linux_failures"]] == [
        "test_harness.py::test_example_output_reproduces"]

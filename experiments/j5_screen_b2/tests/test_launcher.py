"""launch_j5_screen.py's tests. No AWS call, no network, no git process, no model, and nothing in runs/ is read or
written.

Every aws and git call of the launcher goes through its _proc(), which is replaced by a World: a fake commit store, a
fake EC2, a fake S3, a fake quota, role and CloudTrail, and a clock. bake() writes placeholder files. An audit hook
fails any test that starts another process or opens a socket, so a real AWS CLI can't be reached. The one exception
is run_userdata(), which runs the rendered user data under bash with a PATH that holds only the stand-ins for aws,
shutdown, poweroff, python3, apt-get and nvidia-smi and bash's own tools.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

import standin_pool
from conftest import E, FILE_PIN, FROZEN, LANE, PINNED, ROOT, SJ, TEST_POOL
import bake_screen as B
import launch_j5_screen as L

SHA = "c" * 40
IID = "i-0123456789abcdef0"
T0 = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
POOL = TEST_POOL
SECRET = "THE-COMPLETION-TEXT"                     # inside every fake result and log; no command may print it
SELECTION = b'{"primaries": ["' + SECRET.encode() + b'"]}\n'        # stands in for batch 1's selection record
WORDS = '2026-12-22 "made-up words, for the tests only"'
QUESTION = ("A made-up question, for the tests only: j5screen_screen_b2 from the root login, about USD 1.40 and at "
            "most USD 7.04, with Qwen/Qwen2.5-1.5B from the Hub?")
AS_WRITTEN = json.loads((LANE / "approvals.json").read_text(encoding="ascii"))
APPROVALS = {k: dict(v, words=WORDS, question=QUESTION) for k, v in AS_WRITTEN.items()}
CELLS = (("screen", "screen_b2"), ("model_files", "model_files"), ("caller_root", "caller_root"))
REAL_PATHS = {n: getattr(L, n) for n in ("RUNS_DIR", "LAUNCHES", "INSTANCE_HOURS", "LOCK")}
REAL_SELECTION_SHA256 = L.SELECTION_SHA256
PLAN_FILE = LANE / ("PRESPEC.md" if (LANE / "PRESPEC.md").is_file() else "PRESPEC_DRAFT.md")
E1B_SRC = (ROOT / L.E1B_LAUNCHER).read_bytes().replace(b"\r\n", b"\n")
REAL_PROC = L._proc
R1, R2 = L.REGION_ORDER


def sha(b):
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------
# no real process, no socket, and nothing of batch 1's
class Blocked(Exception):
    pass


GUARD = {"on": False, "bash": None, "first": False}
FIRST_RUN = re.compile(r"[\\/]runs[\\/]j5[\\/]screen([\\/]|$)")                      # batch 1's run folder
FIRST_FILES = re.compile(r"[\\/]experiments[\\/](j5_screen|j5_selection|j5_task_pool)([\\/]|$)")


def _first(event, args):
    """Batch 1's run folder isn't opened, listed or changed. Its committed files may be read, and nothing more."""
    paths = [str(a) for a in args[:2] if isinstance(a, (str, bytes, os.PathLike))]
    write = event != "open" and event not in ("os.listdir", "os.scandir") or (
        event == "open" and (set(str(args[1])) & set("wax+") or args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)))
    if any(FIRST_RUN.search(p) or write and FIRST_FILES.search(p) for p in paths):
        raise Blocked("%s %r" % (event, paths))


def _hook(event, args):
    if not GUARD["on"]:
        return
    if GUARD["first"] and (event == "open" or event.startswith(("os.", "shutil."))):
        _first(event, args)
    if event == "subprocess.Popen" and GUARD["bash"]:
        cmd = args[1] if isinstance(args[1], str) else args[1][0]                 # Windows passes one string
        if cmd == GUARD["bash"] or cmd.startswith('"%s" ' % GUARD["bash"]) or cmd.startswith(GUARD["bash"] + " "):
            return
    if event in ("subprocess.Popen", "os.system", "os.startfile", "os.exec", "os.spawn", "os.posix_spawn",
                 "socket.connect", "socket.getaddrinfo", "socket.bind"):
        raise Blocked("%s %r" % (event, args[:2]))


sys.addaudithook(_hook)


# ------------------------------------------------------------------------------------------
# the fake world
def receipt(digest_hex, tag=bytes.fromhex("83dfe30d2ef90c8e")):
    payload = b"https://alice.btc.calendar.opentimestamps.org"
    return (L.OTS_MAGIC + b"\x01\x08" + bytes.fromhex(digest_hex) + b"\xf0\x04abcd\x08\x00" + tag
            + bytes([len(payload)]) + payload)


def walk_table(names):
    return "```walk\n%s```\n" % "".join("%d-%d  %s\n" % (i + 1, i + 4, ", ".join(names[i:i + 4]))
                                         for i in range(0, len(names), 4))


def the_walk(pool=POOL):
    """The walk worked out here, from numpy itself: the pool's names in the order its hash gives."""
    names = re.findall(rb'^        name="(\w+)",$', pool, re.M)
    perm = np.random.default_rng(int(sha(pool)[:8], 16)).permutation(24)
    return [names[int(i)].decode() for i in perm]


def plan_text(files, words=None, ceiling="3.75 h, USD 7.04", runs="j5screen_screen_b2", walk=None):
    rows = "".join("| %s | %s |\n" % (n, h) for n, h in files.items())
    words = APPROVALS["screen_b2"]["words"] if words is None else words
    return ("# J5 screen\n\nFrozen.\n\n### 2.6 The walk order\n\n%s\n"
            "### 2.10 Code\n\n| file | LF SHA-256 |\n|---|---|\n%s\n## 5. Launcher\n\n"
            "PRESPEC.md at HEAD has no DRAFT line.\n\n## 7. Approvals row\n\n"
            "| stage | runs | completions | instance | expected | ceiling | words |\n|---|---|---|---|---|---|---|\n"
            "| screen_b2 | %s | 1,536 | 1 g6e.xlarge | 0.743 h, USD 1.40 | %s | %s |\n\n## 8. Open\n"
            % (walk_table(the_walk() if walk is None else walk), rows, runs, ceiling, words))


class World:
    """What git, EC2, S3, IAM, the quota and CloudTrail answer. Tests change its fields."""

    def __init__(self, root):
        self.root, self.now, self.events = root, T0, []
        code = {p.relative_to(LANE).as_posix(): p.read_bytes().replace(b"\r\n", b"\n") for p in LANE.rglob("*.py")
                if "__pycache__" not in p.parts}
        self.head = {"%s/%s" % (L.LANE, n): b for n, b in code.items()}
        self.rows = {n: sha(b) for n, b in code.items()}
        self.approvals = copy.deepcopy(APPROVALS)
        self.head[L.SELECTION_PATH] = SELECTION
        self.head[L.SELECTION_PATH + ".ots"] = receipt(sha(SELECTION))
        self.head[B.POOL_PATH], self.head[L.POOL_RECEIPT] = POOL, receipt(sha(POOL))
        self.head[L.E1B_LAUNCHER] = E1B_SRC
        self.freeze()
        self.at_commit = None                      # None: --commit holds what HEAD holds
        self.e1b_commit = {L.E1B_LAUNCHER: E1B_SRC}
        self.ignored = True
        self.arn, self.account = "arn:aws:iam::%s:user/fr-launcher" % L.ACCOUNT, L.ACCOUNT
        self.quota = {R1: 8.0, R2: 8.0}
        self.role = [{"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
                      "Resource": "arn:aws:s3:::%s/e1/*" % L.BUCKET}]
        self.instances, self.s3, self.trail = [], {}, []
        self.capacity = {}                         # subnet -> the capacity code it answers
        self.on_run = None                         # called with the new instance; may raise
        self.ami_state, self.dry_code, self.ls_fails = "available", "DryRunOperation", False

    def freeze(self, text=None, **kw):
        """PRESPEC.md, its binding, its receipt and approvals.json at HEAD, consistent with each other."""
        text = plan_text(self.rows, **kw) if text is None else text
        data = text.encode("ascii")
        self.head[L.PRESPEC_PATH] = data
        self.head[L.PRESPEC_SHA_PATH] = ("# bound at the freeze\n%s  PRESPEC.md  2026-12-23T00:00:00Z\n"
                                         % sha(data)).encode("ascii")
        self.head[L.PRESPEC_RECEIPT] = receipt(sha(data))
        self.approve()

    def approve(self):
        self.head[L.APPROVALS_PATH] = (json.dumps(self.approvals, indent=1) + "\n").encode("ascii")

    def checkout(self, **over):
        """The working tree: HEAD's files, with over's paths (key: file name) changed, or removed when None."""
        for path, data in self.head.items():
            name = path.rsplit("/", 1)[1]
            data = over.get(name.replace(".", "_"), data)
            f = self.root / path
            f.parent.mkdir(parents=True, exist_ok=True)
            if data is None:
                f.unlink(missing_ok=True)
            else:
                f.write_bytes(data)

    # -- one process call
    def proc(self, argv):
        self.events.append(list(argv))
        rc, out, err = self.git(argv[4:]) if argv[0] == "git" else self.aws(argv)
        return subprocess.CompletedProcess(argv, rc, out, err)

    def git(self, a):
        assert self.events[-1][:4] == ["git", "--no-optional-locks", "-C", str(self.root)]
        if a[0] == "rev-parse":
            return (0, (SHA + "\n").encode(), b"") if a[-1] == SHA + "^{commit}" else (1, b"", b"")
        if a[:2] == ["cat-file", "blob"]:
            rev, path = a[2].split(":", 1)
            files = {"HEAD": self.head, SHA: self.head if self.at_commit is None else self.at_commit,
                     B.E1B_PACKAGE_COMMIT: self.e1b_commit}[rev]
            return (0, files[path], b"") if path in files else (128, b"", b"fatal: no such path")
        if a[0] == "ls-tree":
            files = self.head if self.at_commit is None else self.at_commit
            return 0, "".join(p + "\n" for p in files if p.startswith(a[-1])).encode(), b""
        if a[0] == "check-ignore":
            assert a[1] == "-q" and a[2].startswith("runs/j5/screen_b2/")
            return (0 if self.ignored else 1), b"", b""
        raise AssertionError("git %s isn't a read this launcher needs" % a)

    def aws(self, argv):
        assert argv[0] == "AWS-CLI" and argv[-2:] == ["--profile", L.caller_profile()]
        a, flags, key = argv[1:], {}, None
        for x in a[2:]:
            if x.startswith("--"):
                key = x
                flags[key] = []
            elif key:
                flags[key].append(x)
        region = flags["--region"][0]
        op = " ".join(a[:2])
        if op == "sts get-caller-identity":
            return self.ok({"Arn": self.arn, "Account": self.account, "UserId": "x"})
        if a[0] == "s3":
            assert region == L.BUCKET_REGION
            return self.s3_call(a[1], [x for x in a[2:a.index("--region")]])
        if op == "iam get-instance-profile":
            assert flags["--instance-profile-name"] == [L.PROFILE]
            return self.ok({"InstanceProfile": {"Roles": [{"RoleName": "r"}]}})
        if op == "iam list-role-policies":
            return self.ok({"PolicyNames": ["p"]})
        if op == "iam get-role-policy":
            return self.ok({"PolicyDocument": {"Statement": self.role}})
        if op == "iam list-attached-role-policies":
            return self.ok({"AttachedPolicies": []})
        if op == "service-quotas get-service-quota":
            assert flags["--quota-code"] == ["L-DB2E81BA"] and flags["--service-code"] == ["ec2"]
            q = self.quota[region]
            return self.no("AccessDeniedException") if q is None else self.ok({"Quota": {"Value": q}})
        if op == "ec2 describe-images":
            return self.ok({"Images": [{"State": self.ami_state}] if self.ami_state else []})
        if op == "ec2 describe-instances":
            return self.describe(region, flags)
        if op == "ec2 run-instances":
            return self.run(region, flags)
        if op == "cloudtrail lookup-events":
            assert flags["--start-time"][0] < L._utc(self.now)
            return self.ok({"Events": [{"CloudTrailEvent": json.dumps(e)} for e in self.trail]})
        raise AssertionError("aws %s isn't a call this launcher needs" % op)

    @staticmethod
    def ok(d):
        return 0, json.dumps(d).encode(), b""

    @staticmethod
    def no(code):
        return 254, b"", ("An error occurred (%s) when calling the operation: arn:aws:iam::%s:x" % (
            code, L.ACCOUNT)).encode()

    def s3_call(self, verb, args):
        name = lambda uri: uri[len("s3://%s/" % L.BUCKET):]  # noqa: E731
        if verb == "ls":
            if self.ls_fails:
                return 255, b"", b"Could not connect"
            got = [k for k in self.s3 if k.startswith(name(args[0]))]
            return (0 if got else 1), "".join("2026-12-23 12:00:00  9 %s\n" % k.rsplit("/", 1)[1]
                                              for k in got).encode(), b""
        assert verb == "cp"
        src, dst = args[0], args[1]
        if dst.startswith("s3://"):
            self.s3[name(dst)] = Path(src).read_bytes()
            return 0, b"", b""
        if name(src) not in self.s3:
            return 1, b"", b"An error occurred (404) when calling the HeadObject operation: Not Found"
        if dst == "-":
            return 0, self.s3[name(src)], b""
        Path(dst).write_bytes(self.s3[name(src)])
        return 0, b"", b""

    def describe(self, region, flags):
        got = [i for i in self.instances if i["region"] == region]
        if "--instance-ids" in flags:
            got = [i for i in got if i["id"] in flags["--instance-ids"]]
            if not got:
                return self.no("InvalidInstanceID.NotFound")
        for f in flags.get("--filters", []):
            name, values = re.fullmatch(r"Name=([^,]+),Values=(.*)", f).groups()
            key = {"instance-type": "type", "instance-state-name": "state", "client-token": "token",
                   "tag:Project": "project"}[name]
            pats = [re.compile(v.replace("*", ".*")) for v in values.split(",")]
            got = [i for i in got if any(p.fullmatch(i[key]) for p in pats)]
        rows = [dict({"InstanceId": i["id"], "State": {"Name": i["state"]}, "LaunchTime": i["launch"],
                      "ImageId": L.REGIONS[region]["ami"], "StateTransitionReason": i.get("reason", ""),
                      "StateReason": {"Code": i["code"], "Message": "x"} if i.get("code") else None,
                      "CpuOptions": {"CoreCount": i.get("cores", 2), "ThreadsPerCore": 2}},
                     **({"InstanceLifecycle": "spot"} if i.get("spot") else {})) for i in got]
        return self.ok({"Reservations": [{"Instances": [r]} for r in rows]})

    def add(self, region=R1, iid=IID, state="running", token="t", type="g6e.xlarge", project="other", **kw):
        i = dict(region=region, id=iid, state=state, token=token, type=type, project=project, launch=L._utc(self.now),
                 **kw)
        self.instances.append(i)
        return i

    def run(self, region, flags):
        spec = json.loads(Path(flags["--cli-input-json"][0][len("file://"):]).read_text(encoding="ascii"))
        ud = Path(flags["--user-data"][0][len("file://"):]).read_text(encoding="ascii")
        if "--dry-run" in flags:
            return self.no(self.dry_code)
        self.events.append(("RUN", region, spec, ud))
        if spec["SubnetId"] in self.capacity:
            return self.no(self.capacity[spec["SubnetId"]])
        tags = {t["Key"]: t["Value"] for t in spec["TagSpecifications"][0]["Tags"]}
        i = self.add(region, state="pending", token=spec["ClientToken"], project=tags["Project"])
        if self.on_run:
            self.on_run(i)
        return self.ok({"Instances": [{"InstanceId": i["id"]}]})

    def no_capacity(self):
        self.capacity = {s: "InsufficientInstanceCapacity" for r in L.REGION_ORDER
                         for s in L.REGIONS[r]["subnets"].values()}

    # -- what happened
    def aws_calls(self):
        return [e for e in self.events if e[0] == "AWS-CLI"]

    def runs(self):
        return [e for e in self.events if e[0] == "RUN"]

    def uploads(self):
        return [e for e in self.aws_calls() if e[1:3] == ["s3", "cp"] and e[4].startswith("s3://")]


def fake_bake(stage, commit, out_dir):
    d = Path(out_dir) / B.run_id(stage)
    d.mkdir(parents=True)
    (d / "job.py").write_bytes(b"# the baked job\n")
    (d / "job.py.lock").write_bytes(b"# the lock\n")
    return d / "job.py", {"run_id": B.run_id(stage), "stage": stage, "git_commit": commit,
                          "package_commit": B.E1B_PACKAGE_COMMIT, "package_sha256": "1" * 64,
                          "template_sha256": "2" * 64, "lock_sha256": "3" * 64, "gate_sha256": "4" * 64,
                          "pool_sha256": SJ.POOL_SHA256, "job_sha256": sha(b"# the baked job\n")}


@pytest.fixture(autouse=True)
def world(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    runs = root / "runs" / "j5" / "screen_b2"
    w = World(root)
    for name, value in (("ROOT", root), ("RUNS_DIR", runs), ("LAUNCHES", runs / "launches.json"),
                        ("INSTANCE_HOURS", runs / "instance_hours.json"), ("LOCK", runs / "launch.lock"),
                        ("_proc", w.proc), ("_now", lambda: w.now), ("_sleep", lambda s: None),
                        ("aws_exe", lambda: "AWS-CLI")):
        monkeypatch.setattr(L, name, value)
    monkeypatch.setattr(SJ, "POOL_SHA256", sha(POOL))
    monkeypatch.setattr(L, "SELECTION_SHA256", sha(SELECTION))
    monkeypatch.setattr(B, "bake", fake_bake)
    for k in L.CREDENTIAL_ENV + ("AWS_PROFILE",):
        monkeypatch.delenv(k, raising=False)
    w.checkout()
    GUARD.update(on=True, bash=None, first=False)
    yield w
    GUARD.update(on=False, bash=None, first=False)


@pytest.fixture
def cli(capsys):
    """Run main(argv) -> (exit code or refusal text, printed text). No output may hold the bucket, the account id or a
    completion."""
    def go(*argv):
        try:
            code = L.main(list(argv))
        except SystemExit as e:
            code = e.code
        out = capsys.readouterr().out
        for bad in (L.BUCKET, L.ACCOUNT, SECRET):
            assert bad not in out and bad not in str(code), "printed a value that must stay private"
        return code, out
    return go


DRY = ("--commit=" + SHA,)
SUBMIT = ("--commit=" + SHA, "--submit")


def records():
    return json.loads(L.LAUNCHES.read_text(encoding="ascii"))


def instance_files(w, kind="j5_screen", rc=0, step=None, **over):
    """What the instance leaves in S3 for one ended run."""
    rec = records()[-1]
    res = {"kind": kind, "run_id": L.RUN_ID, "stage": L.STAGE, "pool_sha256": rec["pool_sha256"]}
    if kind == "j5_screen":
        res.update(git_commit=rec["git_commit"], package_sha256=rec["package_sha256"],
                   template_sha256=rec["template_sha256"], lock_sha256=rec["lock_sha256"],
                   gate_sha256=rec["gate_sha256"], job_file_sha256=rec["job_sha256"],
                   groups=[{"completions": [SECRET]}] * L.N_GROUPS,
                   snapshot_files={"policy": [{"name": "model.safetensors", "bytes": 3087467144}]})
    elif kind:
        res.update(stop="check_v", failed=["t9"], check_v=[{"name": "t9", "n": 300, "pass": False},
                                                           {"name": "t1", "n": 30, "pass": True}])
    res.update(over)
    files = {"job.log": ("log " + SECRET).encode()}
    if kind:
        files["result.json"] = json.dumps(res).encode()
    files["MANIFEST.sha256"] = "".join("%s  %s\n" % (sha(b), n) for n, b in sorted(files.items())).encode()
    files["boot.log"] = b"boot"
    files["status.json"] = json.dumps({"run_id": L.RUN_ID, "step": 191 if step is None else step, "rc": rc,
                                       "ts": "2026-12-23T13:20:00Z"}).encode()
    for n, b in files.items():
        w.s3["%s/%s" % (L.S3_KEY, n)] = b


def end(w, hours=1.35, state="terminated"):
    w.now = w.now + timedelta(hours=hours)
    w.instances[-1].update(state=state, reason="User initiated (%s GMT)" % w.now.strftime("%Y-%m-%d %H:%M:%S"),
                           code="Client.InstanceInitiatedShutdown")


# ------------------------------------------------------------------------------------------
# nothing real is reachable
def test_a_real_process_or_socket_is_blocked():
    for argv in (["aws", "--version"], [shutil.which("aws") or "aws", "sts", "get-caller-identity"],
                 ["git", "status"]):
        with pytest.raises(Blocked):
            subprocess.run(argv, capture_output=True)
        with pytest.raises(Blocked):
            REAL_PROC(argv)
    with pytest.raises(Blocked):
        os.system("aws --version")
    with pytest.raises(Blocked):
        socket.create_connection(("127.0.0.1", 9))


def test_the_launcher_starts_processes_in_one_place_only():
    tree = ast.parse((LANE / "launch_j5_screen.py").read_text(encoding="ascii"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
             and (n.value.id == "subprocess" and n.attr != "TimeoutExpired"
                  or n.value.id == "os" and re.match(r"system|popen|exec|spawn|startfile", n.attr))]
    proc = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_proc")
    assert [c.attr for c in calls] == ["run"] and calls[0] in list(ast.walk(proc))


# ------------------------------------------------------------------------------------------
# --plan, the numbers and the single pool pin
def test_plan_contacts_nothing(world, cli, monkeypatch):
    monkeypatch.setattr(B, "bake", lambda *a: pytest.fail("--plan baked"))
    code, out = cli("--plan")
    assert code == 0 and world.events == [] and not L.RUNS_DIR.exists()
    for want in ("batch 2", "j5screen_screen_b2", "1,536 completions", "1400 to 1407", "about USD 1.40, or USD 1.56",
                 "batch 1's line of USD 7.04, under its own yes, is separate", "e1/j5/screen_b2/",
                 "3.75 h, USD 7.0392",
                 "ceiling of USD 7.04", "10 files, 3,098,972,223 bytes", "180 + 30 = 210 min", "watchdog 45 min"):
        assert want in out, want
    code, out = cli("--plan", "--show-userdata")
    assert code == 0 and "shutdown -h +210" in out and world.events == []


def test_the_worst_case_is_under_the_ceiling():
    assert L.WORST_H == (180 + 30 + 15) / 60 == 3.75
    assert L.ALL_IN_USD_H == pytest.approx(1.861 + 100 * 0.08 / 720 + 0.005) and L.WORST_USD <= L.CEILING_USD == 7.04
    assert round(L.WORST_USD, 4) == 7.0392 and (L.EXPECTED_H, L.EXPECTED_USD, L.SLOW_USD) == (0.743, 1.40, 1.56)
    assert L.EXPECTED_USD - 0.01 < L.EXPECTED_H * L.ALL_IN_USD_H <= L.EXPECTED_USD       # rounded up to a cent


def test_the_price_and_timers_are_e1bs():
    reg = ast.parse((ROOT / "experiments" / "e1b_registry.py").read_text(encoding="utf-8"))
    types = next(ast.literal_eval(n.value) for n in reg.body if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", None) == "TYPES")
    assert "1.861" in repr(types) and any("g6e.xlarge" in repr(t) and "1.861" in repr(t)
                                          for t in (types.items() if isinstance(types, dict) else types))
    text = E1B_SRC.decode("utf-8")
    for name in ("PER_RUN_MIN", "BACKSTOP_PAD_MIN", "BOOT_SLACK_MIN", "STALL_MIN"):
        assert L.e1b_literal(name, text) == getattr(L, name), name


def test_the_pool_pin_and_the_order_seed_have_no_second_copy(monkeypatch):
    """The bake, the launcher and the tests take both from screen_job.py. Setting the pin changes no other code."""
    pins = re.findall(r'^POOL_SHA256 = "(.*)"$', (LANE / "screen_job.py").read_text(encoding="ascii"), re.M)
    assert pins == [FILE_PIN] and (PINNED or FILE_PIN == "UNSET")
    assert L.order_seed() == int(sha(POOL)[:8], 16) == E.proposed_order_seed(sha(POOL))
    for unset in ("UNSET", "", "0" * 63):
        monkeypatch.setattr(SJ, "POOL_SHA256", unset)
        assert L.order_seed() is None
    for f in sorted(LANE.rglob("*.py")) + [LANE / "approvals.json", LANE / "README.md"]:
        text = f.read_text(encoding="ascii")
        if PINNED and f.name != "screen_job.py":
            assert FILE_PIN[:8] not in text and str(int(FILE_PIN[:8], 16)) not in text, f.name
        assert sha(POOL)[:8] not in text or f.name == "screen_job.py", f.name


def test_the_job_and_the_launcher_agree():
    assert L.RUN_ID == "j5screen_screen_b2" and L.N_GROUPS == 192 and list(SJ.SEEDS) == list(range(1400, 1408))
    src = ast.parse((LANE / "bake_screen.py").read_text(encoding="ascii"))
    bake = next(n for n in src.body if isinstance(n, ast.FunctionDef) and n.name == "bake")
    keys = {c.value for n in ast.walk(bake) if isinstance(n, ast.Dict) for c in n.keys if isinstance(c, ast.Constant)}
    keys |= {n.slice.value for n in ast.walk(bake) if isinstance(n, ast.Subscript)
             and isinstance(n.slice, ast.Constant)}
    assert {k for k in L.RECORD_KEYS if k.endswith("_sha256")} - {"prespec_sha256"} <= keys and "git_commit" in keys


def test_the_plan_files_section_7_row_reads():
    row = L.approvals_row(PLAN_FILE.read_text(encoding="ascii"))
    assert row and L.RUN_ID in row["runs"]
    assert row["ceiling"] == (L.WORST_H, L.CEILING_USD) and row["expected"] == (L.EXPECTED_H, L.EXPECTED_USD)


@pytest.mark.skipif(PLAN_FILE.name != "PRESPEC.md", reason="the plan isn't frozen yet")
def test_the_frozen_plan_binds_these_files():
    text = PLAN_FILE.read_text(encoding="ascii")
    assert L.draft_problem(text) is None
    rows = L.code_table(text)
    have = {p.relative_to(LANE).as_posix(): sha(p.read_bytes().replace(b"\r\n", b"\n")) for p in LANE.rglob("*.py")
            if "__pycache__" not in p.parts}
    assert rows == have


def test_this_plan_passes_once_it_is_frozen_as_its_first_paragraph_says(world, cli):
    """The plan's own text: without its status paragraph and with the freeze cells filled, every check passes. As it
    stands, or with one cell left, none does."""
    text = PLAN_FILE.read_text(encoding="ascii").replace("\r\n", "\n")
    if PLAN_FILE.name == "PRESPEC.md":                             # section 7 holds the real words, of any day so far
        world.approvals = copy.deepcopy(AS_WRITTEN)
        world.now = max(T0, datetime.now(timezone.utc))
    world.freeze(text)
    world.checkout()
    if PLAN_FILE.name == "PRESPEC_DRAFT.md":
        code, out = cli(*DRY)
        assert code == 1 and "still a draft (line 3)" in out and "gives no SHA-256 for screen_job.py" in out
        text = "\n\n".join(p for p in text.split("\n\n") if not p.startswith("DRAFT, "))
        assert "PRESPEC.md 2.6 holds no walk table" in out
        for name, h in world.rows.items():
            assert text.count("| %s | filled at freeze |" % name) == 1, name
            text = text.replace("| %s | filled at freeze |" % name, "| %s | %s |" % (name, h))
        world.freeze(text)
        world.checkout()
        assert "still a draft" in cli(*DRY)[1]                                    # 2.6, 2.11 and 7 are open
        (row,) = re.findall(r"(?m)^\| screen_b2 \|.*\| filled at freeze \|$", text)
        text = text.replace(row, row.replace("filled at freeze", WORDS))
        text = text.replace("| filled at freeze |", "| 2026-12-23: a stand-in |")
        world.freeze(text)
        world.checkout()
        code, out = cli(*DRY)
        assert code == 1 and "still a draft" not in out and out.count("REFUSE") == 1 and "holds no walk table" in out
        (block,) = re.findall(r"(?s)```walk\n.*?```\n", text)
        text = text.replace(block, walk_table(the_walk()))
        assert "filled at freeze" not in text
        world.freeze(text)
        world.checkout()
    code, out = cli(*DRY)
    assert code == 0 and "Every check passes" in out


def test_approvals_json_as_written(world):
    """The run, the amount and the model files are right, and the question and the words are missing until the author
    answers. No cell holds batch 1's words."""
    a = AS_WRITTEN
    world.now = max(T0, datetime.now(timezone.utc))
    assert set(a) == {"screen_b2", "model_files", "caller_root"} and a["screen_b2"]["usd"] == 7.04
    row = {"runs": L.RUN_ID, "expected": (0.743, 1.40), "ceiling": (3.75, 7.04), "words": a["screen_b2"]["words"]}
    lacks = {"screen_b2": "j5screen_screen_b2, 1.40, 7.04", "model_files": "j5screen_screen_b2, Qwen/Qwen2.5-1.5B",
             "caller_root": "j5screen_screen_b2, root"}
    open_ = {k: ["words: the approval is empty"] * (a[k]["words"] == "")
             + ["question doesn't name " + lacks[k]] * (a[k]["question"] == []) for k in a}
    assert L.approval_problems(a, row) == ["the %s cell's %s" % (c, x) for c, k in CELLS[:2] for x in open_[k]]
    assert a["caller_root"]["covers"] == [L.RUN_ID]
    assert L.root_problem(a) == (L.APPROVALS_PATH + "'s caller_root cell's " + ", and its ".join(open_["caller_root"])
                                 if open_["caller_root"] else None)
    assert all(bool(a[k]["words"]) == bool(a[k]["question"]) for k in a)           # an answer has its question
    first = json.loads((FROZEN / "approvals.json").read_text(encoding="ascii"))
    assert not {c["words"] for c in first.values()} & {c["words"] for c in a.values()}
    said = {k: dict(v, words=WORDS, question=QUESTION) for k, v in a.items()}
    assert L.approval_problems(said, dict(row, words=WORDS)) == [] and L.root_problem(said) is None


def test_batch_1s_own_sentence_is_pinned_and_is_no_yes_to_this_batch(world):
    """The pinned sentence is what batch 1's approvals.json quotes. Each of its cells, copied here whole, is refused,
    and so is the sentence with its capitals or its marks changed."""
    first = json.loads((FROZEN / "approvals.json").read_text(encoding="ascii"))
    for cell in first.values():
        assert L._QUOTED.findall(cell["words"]) == ['"%s"' % L.BATCH_1_WORDS]
        for name in L.QUESTION_NAMES:
            assert L.yes_problems(name, dict(cell, question=QUESTION)) == [
                "words: the approval is batch 1's own sentence, which doesn't cover this batch"]
            assert "question doesn't name" in L.yes_problems(name, cell)[1]
    for said, refused in ((L.BATCH_1_WORDS.upper(), True), ("Yes - run J5's screen on AWS.", True), ("yes", False),
                          (L.BATCH_1_WORDS + " again", False)):
        got = L.yes_problems("caller_root", dict(words='2026-12-23 "%s"' % said, question=QUESTION))
        assert bool(got) is refused, said
    both = '2026-12-23 "made up" and "%s"' % L.BATCH_1_WORDS                       # quoted beside other words
    assert "batch 1's own sentence" in L.yes_problems("caller_root", dict(words=both, question=QUESTION))[0]


def test_the_dates_a_yes_can_have(world):
    """From the day batch 1's selection was committed to today in UTC, every date in the words."""
    def dated(*days):
        words = " and ".join('%s "made up"' % d for d in days)
        return L.yes_problems("screen_b2", dict(words=words, question=QUESTION))
    assert dated("2026-12-22") == dated("2026-12-23") == dated("2026-12-22", "2026-12-23") == []
    for days, off in ((("2026-12-21",), "2026-12-21"), (("2026-12-24",), "2026-12-24"),
                      (("2026-12-23", "2027-06-01"), "2027-06-01"), (("2025-12-22", "2026-12-23"), "2025-12-22")):
        assert dated(*days) == ["words: the approval is dated %s, outside 2026-12-22 to today" % off], days
    world.now = datetime(2026, 12, 24, 0, 0, tzinfo=timezone.utc)
    assert dated("2026-12-24") == []


def test_a_quoted_no_is_no_yes(world):
    """In any of the cells, first or beside other words. An ordinary yes that holds a no further on passes."""
    for name in L.QUESTION_NAMES:
        for said in ("no", "No, hold it", "don't launch it", "wait until tomorrow", "hold off for now",
                     "I haven't decided", "stop", "nope"):
            for words in ('2026-12-22 "%s"' % said, '2026-12-22 "made up" and "%s"' % said):
                assert L.yes_problems(name, dict(words=words, question=QUESTION)) == [
                    "words: the approval reads as a no"], words
        assert L.yes_problems(name, dict(words='2026-12-22 "do not"', question=QUESTION)) == [
            "words: the approval says 'not'"]
        for said in ("yes", "yes, launch it on those terms", "go ahead, no worries", "yes, screen the second batch"):
            assert L.yes_problems(name, dict(words='2026-12-22 "%s"' % said, question=QUESTION)) == [], said


def test_a_question_names_what_it_has_to(world):
    """The run id and the amounts as whole words: batch 1's run id, or an amount inside another one, isn't enough."""
    def lacks(name, question):
        return L.yes_problems(name, dict(words=WORDS, question=question))
    good = "j5screen_screen_b2, USD 1.40, at most USD 7.04."
    assert lacks("screen_b2", good) == [] and lacks("screen_b2", good.replace("USD ", "$")) == []
    for old, new, name in (("7.04", "17.04", "7.04"), ("7.04", "7.041", "7.04"), ("1.40", "1.4", "1.40"),
                           ("_b2", "", "j5screen_screen_b2"), ("_b2", "_b20", "j5screen_screen_b2")):
        assert lacks("screen_b2", good.replace(old, new)) == ["question doesn't name " + name], (old, new)
    assert lacks("model_files", good) == ["question doesn't name Qwen/Qwen2.5-1.5B"]
    assert lacks("caller_root", good) == ["question doesn't name root"]
    lines = ["May FR launch j5screen_screen_b2, at about USD", "1.40 and at most USD", "7.04?"]
    assert lacks("screen_b2", lines) == [] and lacks("screen_b2", lines[:2]) == ["question doesn't name 7.04"]
    for none in (None, "", 7, [], [7], {"q": good}):
        assert lacks("screen_b2", none) == ["question doesn't name j5screen_screen_b2, 1.40, 7.04"]


def test_batch_1s_selection_is_hashed_and_never_shown(world, cli):
    """The one condition: the record is at HEAD, unchanged and stamped. The plan gives the same hash as the pin."""
    assert "| the first batch's selection record, SHA-256 | %s |" % REAL_SELECTION_SHA256 in PLAN_FILE.read_text()
    code, out = cli(*DRY)                                                         # cli() fails if SECRET is printed
    assert code == 0 and "primaries" not in out
    asked = [e[-1].split(":", 1)[1] for e in world.events if "cat-file" in e]
    assert asked.count(L.SELECTION_PATH) >= 1 and L.SELECTION_PATH + ".ots" in asked
    world.head[L.SELECTION_PATH] = SELECTION.replace(b"[", b"[ ")                 # another record: named by its hash
    world.checkout()
    world.events.clear()                                                      # the dry run above asked its stand-in
    code, _ = cli(*SUBMIT)
    assert code.count("REFUSE") == 1 and "batch 1's selection at HEAD has SHA-256" in code
    assert world.aws_calls() == [] and not L.LAUNCHES.exists()


# ------------------------------------------------------------------------------------------
# arguments
@pytest.mark.parametrize("argv", [
    ["--walk", "--submit"], ["--walk", "--allow-root"], ["--walk", "--commit=abc"], ["--walk=1"],
    [], ["--submit"], ["--commit="], ["--plan", "--commit=abc"], ["--status", "--submit"], ["--force"], ["--plan=1"],
    ["--collect", "--region=" + R1], ["--commit=abc", "--region=mars"], ["--commit=abc", "--commit=abc"]])
def test_bad_arguments_are_refused(world, cli, argv):
    code, _ = cli(*argv)
    assert isinstance(code, str) and world.events == [] and not L.LOCK.exists()


# ------------------------------------------------------------------------------------------
# the dry run
def test_dry_run_passes_and_changes_nothing(world, cli):
    code, out = cli(*DRY)
    assert code == 0 and "Every check passes" in out and "REFUSE" not in out
    assert world.uploads() == [] and world.runs() == [] and not L.RUNS_DIR.exists()
    assert out.count("room for 4 more") == 2 and "caller: iam" in out


def test_before_the_freeze_the_dry_run_reaches_no_aws(world, cli):
    for p in (L.PRESPEC_PATH, L.PRESPEC_SHA_PATH, L.PRESPEC_RECEIPT, B.POOL_PATH, L.POOL_RECEIPT, L.APPROVALS_PATH,
              L.SELECTION_PATH):
        del world.head[p]
    code, out = cli(*DRY)
    assert code == 1 and world.aws_calls() == []
    for want in ("PRESPEC.md isn't committed at HEAD", "j5_task_pool_b2/j5_tasks_b2.py isn't committed",
                 "j5_tasks_b2.py.ots isn't committed", "approvals.json isn't committed", "AWS checks not run",
                 "batch 1's selection experiments/j5_selection/selection.json isn't committed at HEAD"):
        assert want in out, want


# ------------------------------------------------------------------------------------------
# refusals that need no AWS call: (name, change the world, words the refusal holds)
def _text(w, f):
    w.freeze(f(plan_text(w.rows)))


def _appr(w, f):
    f(w.approvals)
    w.approve()


def _drop(path):
    return lambda w, mp: w.head.pop(path)


def _set(path, data):
    return lambda w, mp: w.head.__setitem__(path, data)


def _at_commit(path, data):
    def f(w, mp):
        w.at_commit = dict(w.head)
        w.at_commit[path] = data
    return f


def _pool_at_head_only(w, mp):
    w.at_commit = dict(w.head)
    w.head[B.POOL_PATH] = b"other\n"


def _repin(w, data):
    """Another pool, committed and stamped, with the old plan still at HEAD."""
    w.head[B.POOL_PATH], w.head[L.POOL_RECEIPT] = data, receipt(sha(data))
    return sha(data)


def _swap(names, i, j):
    names = list(names)
    names[i], names[j] = names[j], names[i]
    return names


def _shared(w, mp):
    """A pool with one of batch 1's names in it, committed, stamped and pinned, with its own walk in the plan."""
    data = POOL.replace(WALK[0].encode(), FIRST_NAMES[0].encode())
    mp.setattr(SJ, "POOL_SHA256", _repin(w, data))
    w.freeze(walk=the_walk(data))


def _said(cell, **over):
    return lambda w, mp: (w.approvals[cell].update(over), w.freeze(words=w.approvals["screen_b2"]["words"]))


FIRST_NAMES = re.findall(r'(?m)^        name="(\w+)",$', (ROOT / "experiments/j5_task_pool/j5_tasks.py").read_text())
OLD_YES = '2026-12-22 "%s"' % L.BATCH_1_WORDS
OTHER_POOL = standin_pool.source("another made-up pool")
WALK = the_walk()
JOB = L.LANE + "/screen_job.py"
LOCAL_REFUSALS = [
    ("no_prespec", _drop(L.PRESPEC_PATH), "PRESPEC.md isn't committed at HEAD"),
    ("draft_line", lambda w, mp: _text(w, lambda t: "DRAFT, 2026-12-19.\n" + t), "still a draft (line 1)"),
    ("draft_heading", lambda w, mp: _text(w, lambda t: t.replace("# J5 screen", "# J5 screen, DRAFT")),
     "still a draft (line 1)"),
    ("not_frozen", lambda w, mp: _text(w, lambda t: t.replace("Frozen.", "Not frozen.")), "still a draft (line 3)"),
    ("freeze_cell_open", lambda w, mp: _text(w, lambda t: t + "\n| the pool's commit | filled at freeze |\n"),
     "still a draft"),
    ("no_binding", _drop(L.PRESPEC_SHA_PATH), "PRESPEC.sha256 isn't committed"),
    ("binding_unreadable", _set(L.PRESPEC_SHA_PATH, b"# none\n"), "holds no single"),
    ("binding_off", _set(L.PRESPEC_SHA_PATH, b"a" * 64 + b"  PRESPEC.md  x\n"), "PRESPEC.sha256 binds aaaaaaaaaaaa"),
    ("no_receipt", _drop(L.PRESPEC_RECEIPT), "PRESPEC.md.ots isn't committed"),
    ("receipt_of_another", _set(L.PRESPEC_RECEIPT, receipt("b" * 64)), "PRESPEC.md.ots stamps another file digest"),
    ("other_plan_at_commit", _at_commit(L.PRESPEC_PATH, b"older\n"), "PRESPEC.md at --commit isn't the one at HEAD"),
    ("no_table", lambda w, mp: _text(w, lambda t: t.replace("### 2.10 Code", "### 2.9 Code")), "2.10 holds no table"),
    ("no_launcher_row", lambda w, mp: (w.rows.pop("launch_j5_screen.py"), w.freeze()),
     "no row for launch_j5_screen.py"),
    ("no_test_row", lambda w, mp: (w.rows.pop("tests/test_launcher.py"), w.freeze()),
     "no row for tests/test_launcher.py"),
    ("row_not_filled", lambda w, mp: (w.rows.update({"screen_job.py": "filled at freeze"}), w.freeze()),
     "gives no SHA-256 for screen_job.py"),
    ("job_off_at_commit", _at_commit(JOB, b"other\n"), "screen_job.py at --commit has LF SHA-256"),
    ("file_not_committed", lambda w, mp: (w.rows.update({"gone.py": "a" * 64}), w.freeze()),
     "gone.py isn't committed at --commit"),
    ("no_pool", _drop(B.POOL_PATH),
     "the pool experiments/j5_task_pool_b2/j5_tasks_b2.py isn't committed at --commit"),
    ("pin_unset", lambda w, mp: mp.setattr(SJ, "POOL_SHA256", "UNSET"), "the pool's pin is unset"),
    ("pool_off_at_head", _pool_at_head_only, "the pool at HEAD has SHA-256"),
    ("walk_missing", lambda w, mp: _text(w, lambda t: t.replace("```walk", "```text")), "2.6 holds no walk table"),
    ("walk_in_another_section", lambda w, mp: _text(w, lambda t: t.replace("### 2.6 The", "### 2.5 The")),
     "2.6 holds no walk table"),
    ("walk_swapped", lambda w, mp: w.freeze(walk=_swap(WALK, 20, 21)), "2.6's table from position 21 on"),
    ("walk_short", lambda w, mp: w.freeze(walk=WALK[:23]), "2.6's table from position 24 on"),
    ("walk_of_another_pool", lambda w, mp: w.freeze(walk=the_walk(OTHER_POOL)),
     "the walk differs from PRESPEC.md 2.6"),
    ("walk_older_than_the_pin", lambda w, mp: mp.setattr(SJ, "POOL_SHA256", _repin(w, OTHER_POOL)),
     "the walk differs from PRESPEC.md 2.6"),
    ("walk_script_not_frozen", lambda w, mp: mp.setitem(L.FROZEN_SHA256, "eligibility.py", "0" * 64),
     "eligibility.py isn't the frozen file"),
    ("a_name_of_batch_1s", _shared, "the pool shares 1 name(s) with batch 1's pool: " + FIRST_NAMES[0]),
    ("no_selection", _drop(L.SELECTION_PATH), "selection.json isn't committed at HEAD"),
    ("selection_off", _set(L.SELECTION_PATH, b"{}\n"), "batch 1's selection at HEAD has SHA-256"),
    ("no_selection_receipt", _drop(L.SELECTION_PATH + ".ots"), "selection.json.ots isn't committed"),
    ("selection_receipt_off", _set(L.SELECTION_PATH + ".ots", receipt("b" * 64)),
     "selection.json.ots stamps another"),
    ("pool_off", _set(B.POOL_PATH, b"other\n"), "the pool at --commit has SHA-256"),
    ("no_pool_receipt", _drop(L.POOL_RECEIPT), "j5_tasks_b2.py.ots isn't committed"),
    ("pool_receipt_off", _set(L.POOL_RECEIPT, receipt("b" * 64)), "j5_tasks_b2.py.ots stamps another"),
    ("e1b_launcher_changed", lambda w, mp: w.e1b_commit.update({L.E1B_LAUNCHER: b"x"}),
     "isn't the file E1b launched with"),
    ("no_approvals", _drop(L.APPROVALS_PATH), "approvals.json isn't committed"),
    ("approvals_unreadable", _set(L.APPROVALS_PATH, b"{"), "isn't a JSON object"),
    ("no_screen_cell", lambda w, mp: _appr(w, lambda a: a.pop("screen_b2")), "has no screen_b2 cell"),
    ("only_batch_1s_cell", lambda w, mp: _appr(w, lambda a: a.update(screen=a.pop("screen_b2"))),
     "has no screen_b2 cell"),
    ("old_usd", lambda w, mp: _appr(w, lambda a: a["screen_b2"].update(usd=2.14)), "usd is 2.14, not 7.04"),
    ("higher_usd", lambda w, mp: _appr(w, lambda a: a["screen_b2"].update(usd=7.05)), "usd is 7.05, not 7.04"),
    ("other_run", lambda w, mp: _appr(w, lambda a: a["screen_b2"].update(run="j5screen_second")), "names run"),
    ("batch_1s_run", lambda w, mp: _appr(w, lambda a: a["screen_b2"].update(run="j5screen_" + "screen")),
     "names run"),
    ("no_words", lambda w, mp: _appr(w, lambda a: a["screen_b2"].update(words="")), "the approval is empty"),
    ("no_date", lambda w, mp: _appr(w, lambda a: a["screen_b2"].update(words='"yes"')), "no YYYY-MM-DD date"),
    ("no_quote", lambda w, mp: _appr(w, lambda a: a["screen_b2"].update(words="2026-12-22 yes")), "no quoted words"),
    ("not_yet", lambda w, mp: _appr(w, lambda a: a["screen_b2"].update(words='2026-12-22 "not yet"')), "says 'not'"),
    ("plan_words_empty", lambda w, mp: w.freeze(words="empty"), "section 7's words aren't the screen cell's"),
    ("plan_words_differ", lambda w, mp: w.freeze(words='2026-12-22 "yes, run it"'), "section 7's words aren't"),
    ("plan_ceiling_differs", lambda w, mp: w.freeze(ceiling="3.75 h, USD 7.05"), "ceiling is 3.75 h and USD 7.05"),
    ("plan_run_differs", lambda w, mp: w.freeze(runs="other"), "doesn't name j5screen_screen_b2"),
    ("plan_row_missing", lambda w, mp: _text(w, lambda t: t.replace("| screen_b2 |", "| x |")),
     "no single screen row"),
    ("plan_expected_unreadable", lambda w, mp: _text(w, lambda t: t.replace("0.743 h, USD 1.40", "soon")),
     "no single screen row"),
    ("model_bytes_off", lambda w, mp: _appr(w, lambda a: a["model_files"].update(bytes=1)), "model_files cell isn't"),
    ("model_words_empty", lambda w, mp: _appr(w, lambda a: a["model_files"].update(words="")),
     "model_files cell's words"),
    ("batch_1s_words", _said("screen_b2", words=OLD_YES),
     "screen cell's words: the approval is batch 1's own sentence"),
    ("batch_1s_words_model", _said("model_files", words=OLD_YES),
     "model_files cell's words: the approval is batch 1's own sentence"),
    ("dated_after_today", _said("screen_b2", words='2026-12-24 "made up"'),
     "screen cell's words: the approval is dated 2026-12-24, outside 2026-12-22 to today"),
    ("dated_before_the_selection", _said("screen_b2", words='2026-12-21 "made up"'),
     "screen cell's words: the approval is dated 2026-12-21, outside 2026-12-22 to today"),
    ("model_dated_after_today", _said("model_files", words='2026-12-24 "made up"'),
     "model_files cell's words: the approval is dated 2026-12-24"),
    ("model_dated_before", _said("model_files", words='2026-12-21 "made up"'),
     "model_files cell's words: the approval is dated 2026-12-21"),
    ("no_question", _said("screen_b2", question=""),
     "screen cell's question doesn't name j5screen_screen_b2, 1.40, 7.04"),
    ("question_without_the_run", _said("screen_b2", question=QUESTION.replace("_b2", "")),
     "screen cell's question doesn't name j5screen_screen_b2"),
    ("question_without_the_expected_usd", _said("screen_b2", question=QUESTION.replace("1.40", "1.4")),
     "screen cell's question doesn't name 1.40"),
    ("question_without_the_ceiling", _said("screen_b2", question=QUESTION.replace("7.04", "17.04")),
     "screen cell's question doesn't name 7.04"),
    ("no_model_question", _said("model_files", question=""),
     "model_files cell's question doesn't name j5screen_screen_b2, Qwen/Qwen2.5-1.5B"),
    ("not_ignored", lambda w, mp: setattr(w, "ignored", False), "git doesn't ignore runs/j5/screen_b2/"),
    ("over_the_ceiling", lambda w, mp: mp.setattr(L, "WORST_USD", 7.05), "the timers allow USD 7.05"),
    ("bake_fails", lambda w, mp: mp.setattr(B, "bake", lambda *a: (_ for _ in ()).throw(RuntimeError("no lock"))),
     "the bake: no lock"),
]


@pytest.mark.parametrize("change,words", [c[1:] for c in LOCAL_REFUSALS], ids=[c[0] for c in LOCAL_REFUSALS])
def test_refused_before_any_aws_call(world, cli, monkeypatch, change, words):
    change(world, monkeypatch)
    world.checkout()
    code, out = cli(*DRY)
    assert code == 1 and words in out and world.aws_calls() == []
    code, _ = cli(*SUBMIT)
    assert isinstance(code, str) and code.startswith("REFUSE: ") and words in code
    assert world.aws_calls() == [] and not L.LAUNCHES.exists() and not L.LOCK.exists()


@pytest.mark.parametrize("name,words", [
    ("screen_job_py", "screen_job.py in the working tree differs"), ("PRESPEC_md", "PRESPEC.md in the working tree"),
    ("approvals_json", "approvals.json in the working tree"),
    ("j5_tasks_b2_py", "j5_tasks_b2.py in the working tree"),
    ("selection_json", "selection.json in the working tree"),
    ("launch_e1b_aws_py", "launch_e1b_aws.py in the working tree")])
def test_a_changed_working_tree_is_refused(world, cli, name, words):
    world.checkout(**{name: b"edited\n"})
    code, _ = cli(*SUBMIT)
    assert words in code and world.aws_calls() == []


def test_crlf_in_the_working_tree_is_not_a_change(world, cli):
    world.checkout(screen_job_py=world.head[JOB].replace(b"\n", b"\r\n"))
    assert cli(*DRY)[0] == 0


def test_an_unknown_commit_is_refused(world, cli):
    code, _ = cli("--commit=" + "d" * 40)
    assert "is unknown" in code and world.aws_calls() == []


@pytest.mark.parametrize("data,words", [
    (receipt("a" * 64)[:65], "bare header"), (receipt("a" * 64) + b"x", "1 byte(s) after"), (b"hi", "not an OpenTim"),
    (receipt("a" * 64)[:-3], "not a well-formed"), (receipt("a" * 64, b"12345678"), "no pending or Bitcoin")])
def test_a_broken_receipt_is_refused(data, words):
    assert words in L.ots_problem(data, b"\xaa" * 32)
    assert L.ots_problem(receipt("a" * 64), b"\xaa" * 32) is None
    assert L.ots_problem(receipt("a" * 64, bytes.fromhex("0588960d73d71901")), b"\xaa" * 32) is None


# ------------------------------------------------------------------------------------------
# refusals from the read-only AWS checks
def _unrecorded(w):
    w.add(region=R2, project=L.PROJECT_TAG, type="m5.large")


AWS_REFUSALS = [
    ("root", lambda w: setattr(w, "arn", "arn:aws:iam::%s:root" % L.ACCOUNT), "account root user: pass --allow-root"),
    ("other_account", lambda w: setattr(w, "account", "1" * 12), "account isn't the bucket's"),
    ("no_identity", lambda w: setattr(w, "arn", ""), "returned no identity"),
    ("no_put", lambda w: w.role[0].update(Action="s3:GetObject"), "role doesn't allow s3:PutObject"),
    ("put_denied", lambda w: w.role.append({"Effect": "Deny", "Action": "s3:Put*", "Resource": "*"}), "s3:PutObject"),
    ("other_prefix", lambda w: w.role[0].update(Resource="arn:aws:s3:::%s/e2/*" % L.BUCKET), "s3:GetObject"),
    ("ran_before", lambda w: w.s3.update({L.S3_KEY + "/boot.log": b"x"}), "already holds boot.log"),
    ("listing_fails", lambda w: setattr(w, "ls_fails", True), "could not list e1/j5/screen_b2"),
    ("unrecorded", _unrecorded, "no launch record names it"),
    ("no_ami", lambda w: setattr(w, "ami_state", None), "the AMI isn't available"),
    ("dry_run", lambda w: setattr(w, "dry_code", "UnauthorizedOperation"), "UnauthorizedOperation"),
    ("no_room", lambda w: w.quota.update({R1: 3.0, R2: 0.0}), "no region has room for 4 more"),
    ("quota_unreadable", lambda w: w.quota.update({R1: None, R2: None}), "no region has room for 4 more"),
]


@pytest.mark.parametrize("change,words", [c[1:] for c in AWS_REFUSALS], ids=[c[0] for c in AWS_REFUSALS])
def test_refused_by_an_aws_check(world, cli, change, words):
    change(world)
    code, _ = cli(*SUBMIT)
    assert isinstance(code, str) and words in code
    assert world.uploads() == [] and world.runs() == [] and not L.LAUNCHES.exists() and not L.LOCK.exists()


def test_job_files_no_record_accounts_for_are_refused(world, cli):
    """job.py in S3 with no launch record here: another copy of this folder may have launched the screen."""
    world.s3[L.S3_KEY + "/job.py"] = b"put there by another copy"
    code, _ = cli(*SUBMIT)
    assert "holds job.py, and no launch record here accounts for it" in code
    assert world.uploads() == [] and world.runs() == [] and not L.LAUNCHES.exists()


def test_after_a_capacity_miss_the_uploaded_job_is_accounted_for(world, cli):
    world.no_capacity()
    assert cli(*SUBMIT)[0] == 1 and L.S3_KEY + "/job.py" in world.s3
    assert cli(*DRY)[0] == 0
    world.s3[L.S3_KEY + "/other.txt"] = b"x"
    assert "holds other.txt, and no launch record" in cli(*SUBMIT)[0]
    L.LAUNCHES.unlink()                                                           # the record is lost
    assert "holds job.py, job.py.lock, other.txt" in cli(*SUBMIT)[0]


def test_keys_in_the_environment_are_refused(world, cli, monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "k" * 20)
    code, out = cli(*SUBMIT)
    assert "AWS_SECRET_ACCESS_KEY set in the environment" in code and "k" * 20 not in code + out
    assert world.aws_calls() == []


def test_root_needs_the_flag_and_words_that_cover_this_run(world, cli, monkeypatch):
    world.arn = "arn:aws:iam::%s:root" % L.ACCOUNT
    monkeypatch.setenv("AWS_PROFILE", "default")
    assert cli(*DRY, "--allow-root")[0] == 0
    assert all(e[-1] == "default" for e in world.aws_calls())
    for change, words in ((dict(covers=["j5screen_second"]), "doesn't cover j5screen_screen_b2"),
                          (dict(covers=["j5screen_" + "screen"]), "doesn't cover j5screen_screen_b2"),   # batch 1's
                          (dict(covers=["j5screen_screen_b2"], words=""), "the approval is empty"),
                          (dict(words="2026-12-22 awaiting"), "says 'awaiting'"),
                          (dict(words=OLD_YES), "the approval is batch 1's own sentence"),
                          (dict(words='2026-12-24 "made up"'), "is dated 2026-12-24, outside 2026-12-22 to today"),
                          (dict(words='2026-12-21 "made up"'), "is dated 2026-12-21, outside 2026-12-22 to today"),
                          (dict(words=WORDS, question=""), "question doesn't name j5screen_screen_b2, root"),
                          (dict(question="j5screen_screen_b2 from the IAM user"), "question doesn't name root")):
        world.approvals["caller_root"].update(change)
        world.approve()
        world.checkout()
        world.events.clear()
        code, _ = cli(*SUBMIT, "--allow-root")
        assert words in code and world.aws_calls() == []
        code, _ = cli("--status", "--allow-root")
        assert words in code and world.aws_calls() == []


# ------------------------------------------------------------------------------------------
# the quota
def test_quota_counts_every_live_on_demand_g_instance(world, cli):
    world.quota = {R1: 8.0, R2: 0.0}
    world.add(iid="i-1", state="shutting-down")                                   # 4 vCPUs still held
    world.add(iid="i-2", type="m5.24xlarge", cores=48)                            # not a G type
    world.add(iid="i-3", spot=True)                                               # another quota
    world.add(iid="i-4", state="terminated")
    code, out = cli(*DRY)
    assert code == 0 and "%s: G and VT quota 8 vCPUs, 4 in use by 1 live instance(s), room" % R1 in out
    world.add(iid="i-5", type="vt1.3xlarge", cores=1)
    code, out = cli(*DRY)
    assert code == 1 and "NO room" in out and "no region has room" in out


def test_a_full_region_is_left_out(world, cli):
    world.quota[R1] = 0.0
    code, out = cli(*SUBMIT)
    assert code == 0 and [r[1] for r in world.runs()] == [R2] and records()[0]["regions"] == [R2]


def test_an_unreadable_vcpu_count_means_no_room(world, cli, monkeypatch):
    world.add(iid="i-1", cores=None)
    ok, note = L.quota_room(R1)
    assert not ok and "counts as full" in note


# ------------------------------------------------------------------------------------------
# --submit
def test_submit_launches_one_instance_and_records_it_first(world, cli, monkeypatch):
    synced, seen = [], {}
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(len(world.runs())), real(fd))[1])

    def on_run(i):
        seen.update(rec=records(), lock=L.LOCK.read_text(encoding="ascii"), synced=len(synced),
                    uploads=[e[4].rsplit("/", 1)[1] for e in world.uploads()])
    world.on_run = on_run
    first = []
    s3 = L.s3
    monkeypatch.setattr(L, "s3", lambda *a: (first.append(records()) if a[0] == "cp" else None, s3(*a))[1])
    code, out = cli(*SUBMIT)
    assert code == 0 and "LAUNCHED j5screen_screen_b2: %s in %s" % (IID, R1) in out and "2026-12-23T15:45:00Z" in out
    assert "Run --status 15 to 30 min from now" in out
    # before the first upload: a record that no launch was made
    assert [r["outcome"] for r in first[0]] == ["not_launched"] and tuple(first[0][0]) == L.RECORD_KEYS
    # before RunInstances: both uploads, then the record as in_flight and the note, each flushed to disk
    assert seen["uploads"] == ["job.py", "job.py.lock"] and seen["synced"] == 3 == synced.count(0)
    assert [r["outcome"] for r in seen["rec"]] == ["in_flight"] and seen["rec"][0]["instance_id"] is None
    token = world.runs()[0][2]["ClientToken"]
    assert "IN FLIGHT" in seen["lock"] and token in seen["lock"] and L.BUCKET not in seen["lock"]
    # after it
    (rec,) = records()
    assert tuple(rec) == L.RECORD_KEYS and rec["outcome"] == "started" and rec["instance_id"] == IID
    assert rec["approved_usd"] == 7.04 and rec["git_commit"] == SHA and rec["pool_sha256"] == sha(POOL)
    assert token == L.client_token(rec["token_seed"], R1, world.runs()[0][2]["SubnetId"])
    raw = L.LAUNCHES.read_text(encoding="ascii")
    assert not L.LOCK.exists() and L.BUCKET not in raw and L.ACCOUNT not in raw


def test_the_request_is_one_self_terminating_on_demand_g6e(world, cli):
    cli(*SUBMIT)
    ((_, region, spec, ud),) = world.runs()
    assert (spec["InstanceType"], spec["MinCount"], spec["MaxCount"]) == ("g6e.xlarge", 1, 1)
    assert spec["InstanceInitiatedShutdownBehavior"] == "terminate" and "InstanceMarketOptions" not in spec
    assert spec["MetadataOptions"] == {"HttpTokens": "required"} and spec["ImageId"] == L.REGIONS[region]["ami"]
    ebs = spec["BlockDeviceMappings"][0]["Ebs"]
    assert ebs["DeleteOnTermination"] is True and ebs["VolumeSize"] == 100
    assert ud == L.render(sha(b"# the baked job\n"))


def test_a_second_launch_is_refused(world, cli):
    cli(*SUBMIT)
    end(world)
    n = len(world.events)
    code, _ = cli(*SUBMIT)
    assert "was launched already" in code and IID in code
    assert not [e for e in world.events[n:] if e[0] == "AWS-CLI"] and len(world.runs()) == 1


def test_capacity_misses_move_on_and_a_full_miss_launches_nothing(world, cli):
    s1, s2 = list(L.REGIONS[R1]["subnets"].values()), list(L.REGIONS[R2]["subnets"].values())
    world.capacity = {s: "InsufficientInstanceCapacity" for s in s1 + s2}
    world.capacity[s2[0]] = "VcpuLimitExceeded"                                   # the whole region's
    code, out = cli(*SUBMIT)
    assert code == 1 and "NOT LAUNCHED" in out and world.instances == [] and not L.LOCK.exists()
    assert [r[2]["SubnetId"] for r in world.runs()] == s1 + s2[:1]
    assert records()[0]["outcome"] == "no_capacity"
    tried = {r[2]["ClientToken"] for r in world.runs()}
    assert len(tried) == len(s1) + 1
    # so the author's one launch is still there
    world.capacity = {s1[0]: "InsufficientInstanceCapacity"}
    code, out = cli(*SUBMIT)
    assert code == 0 and [r["outcome"] for r in records()] == ["no_capacity", "started"] and "capacity misses" in out
    assert records()[1]["n"] == 2 and world.runs()[-1][2]["ClientToken"] not in tried


def test_one_submit_at_a_time(world, cli):
    L.RUNS_DIR.mkdir(parents=True)
    L.LOCK.write_text("pid 1, since x\n", encoding="ascii")
    code, _ = cli(*SUBMIT)
    assert "launch.lock exists" in code and world.events == [] and L.LOCK.read_text() == "pid 1, since x\n"


def test_an_upload_failure_starts_nothing_and_leaves_the_launch_free(world, cli, monkeypatch):
    real = L.s3
    with monkeypatch.context() as m:
        m.setattr(L, "s3", lambda *a: (1, "", "no") if a[0] == "cp" and a[1].endswith(".lock") else real(*a))
        code, _ = cli(*SUBMIT)
    assert "upload failed for job.py.lock" in code and world.runs() == [] and not L.LOCK.exists()
    assert [r["outcome"] for r in records()] == ["not_launched"] and L.S3_KEY + "/job.py" in world.s3
    assert "attempt 1: not_launched (--submit stopped before it called RunInstances)" in cli("--status")[1]
    code, _ = cli(*SUBMIT)
    assert code == 0 and [r["outcome"] for r in records()] == ["not_launched", "started"]


# ------------------------------------------------------------------------------------------
# a lost answer
def lose(world, cli, started=True, error=None):
    """A --submit whose RunInstances answer is lost. started: whether an instance came up."""
    def on_run(i):
        if not started:
            world.instances.remove(i)
        raise error or subprocess.TimeoutExpired("aws", 1)
    world.on_run = on_run
    with pytest.raises((RuntimeError, KeyboardInterrupt)):
        cli(*SUBMIT)
    world.on_run = None


@pytest.mark.parametrize("error", [None, KeyboardInterrupt()], ids=["timeout", "ctrl_c"])
def test_a_lost_answer_blocks_every_submit_until_status_finds_it(world, cli, error):
    lose(world, cli, error=error)
    assert records()[0]["outcome"] == "in_flight"
    text = L.LOCK.read_text(encoding="ascii")
    assert "IN FLIGHT" in text and "\nSTOPPED " in text
    code, _ = cli(*SUBMIT)
    assert "launch.lock exists" in code and "run --status" in code and len(world.runs()) == 1
    L.LOCK.unlink()                                                               # even with the lock gone
    code, _ = cli(*SUBMIT)
    assert "was cut off around RunInstances" in code and len(world.runs()) == 1
    code, out = cli("--status")
    assert code == 0 and "found instance %s" % IID in out and "groups 0/192" in out
    (rec,) = records()
    assert rec["outcome"] == "started" and rec["instance_id"] == IID and tuple(rec) == L.RECORD_KEYS
    assert "was launched already" in cli(*SUBMIT)[0]


def test_a_launch_is_called_not_started_only_after_an_hour_and_three_empty_lookups(world, cli):
    lose(world, cli, started=False)
    code, out = cli("--status")
    assert "still unknown" in out and records()[0]["outcome"] == "in_flight" and L.LOCK.exists()
    world.now += timedelta(minutes=61)
    world.s3[L.S3_KEY + "/boot.log"] = b"x"
    assert "S3 holds boot.log" in cli("--status")[1] and records()[0]["outcome"] == "in_flight"
    del world.s3[L.S3_KEY + "/boot.log"]
    world.ls_fails = True
    assert "a lookup failed" in cli("--status")[1] and records()[0]["outcome"] == "in_flight"
    world.ls_fails = False
    _, out = cli("--status")
    assert "no instance ever started" in out and records()[0]["outcome"] == "none_started" and not L.LOCK.exists()
    code, _ = cli(*SUBMIT)
    assert code == 0 and [r["outcome"] for r in records()] == ["none_started", "started"]


def test_cloudtrail_finds_an_instance_ec2_has_forgotten(world, cli):
    lose(world, cli, started=False)
    token = world.runs()[0][2]["ClientToken"]
    ev = {"eventTime": L._utc(world.now), "requestParameters": {"clientToken": token},
          "responseElements": {"instancesSet": {"items": [{"instanceId": IID}]}}}
    world.trail = [dict(ev, requestParameters={"clientToken": "another"}), dict(ev, errorCode="Server.X", ), ev]
    world.now += timedelta(hours=5)
    _, out = cli("--status")
    assert "found instance" in out and records()[0]["instance_id"] == IID and "terminated" not in out
    assert "gone" in out


def test_status_leaves_a_running_submit_alone(world, cli):
    """A lock with an IN FLIGHT note and no STOPPED line, in the first hour: --submit may still be at work."""
    lose(world, cli)
    L.LOCK.write_text(L.LOCK.read_text(encoding="ascii").split("\nSTOPPED ")[0] + "\n", encoding="ascii")
    _, out = cli("--status")
    assert "not written yet" in out and records()[0]["outcome"] == "in_flight" and L.LOCK.exists()
    assert "%s  %s  pending" % (IID, R1) in out and "aws ec2 terminate-instances --region %s" % R1 in out
    assert "nothing shows that the shutdown timer" not in out
    world.now += timedelta(minutes=20)                                            # found, unwritten and silent
    _, out = cli("--status")
    assert "not written yet" in out and "nothing shows that the shutdown timer is set" in out
    world.now += timedelta(minutes=41)
    cli("--status")
    assert records()[0]["outcome"] == "started" and not L.LOCK.exists()


def test_submit_stops_trying_before_status_may_settle(world, cli, monkeypatch):
    s1 = list(L.REGIONS[R1]["subnets"].values())
    world.capacity = {s: "InsufficientInstanceCapacity" for s in s1}
    real = L.run_instances

    def slow(*a):
        if "--dry-run" not in a:
            world.now += timedelta(minutes=50)
        return real(*a)
    monkeypatch.setattr(L, "run_instances", slow)
    with pytest.raises(RuntimeError, match="0.75 h old"):
        cli(*SUBMIT)
    assert len(world.runs()) == 1 and records()[0]["outcome"] == "in_flight"
    assert L.TRY_H * 3600 + L.CALL_TIMEOUT_S < L.SETTLE_H * 3600


def test_a_call_that_ended_late_gets_its_own_hour(world, cli):
    """The PC slept through the call: it ends two hours after the record. EC2 may not list the instance yet, so the
    hour runs from the STOPPED line. Before, --status 20 s later called the launch never started."""
    def on_run(i):
        world.now += timedelta(hours=2)
        world.instances.remove(i)                                                 # EC2 doesn't list it yet
        late.append(i)
        raise subprocess.TimeoutExpired("aws", 1)
    late, world.on_run = [], on_run
    with pytest.raises(RuntimeError):
        cli(*SUBMIT)
    world.now += timedelta(seconds=20)
    _, out = cli("--status")
    assert "still unknown" in out and "after 2026-12-23T15:00:00Z" in out and records()[0]["outcome"] == "in_flight"
    world.now += timedelta(minutes=5)
    world.instances += late
    _, out = cli("--status")
    assert "found instance %s" % IID in out and records()[0]["outcome"] == "started" and len(world.runs()) == 1


# ------------------------------------------------------------------------------------------
# a kill or a held file between the last record and the lock
class Killed(BaseException):
    pass


def _kill_before_the_lock_is_cleared(world, cli, monkeypatch):
    """--submit dies after its last record and before the lock loses its note: nothing after that point runs."""
    real = L.write_lock
    calls = []

    def write_lock(text, append=False):
        calls.append(text)
        if len(calls) > 1:
            raise Killed()
        real(text, append)
    with monkeypatch.context() as m:
        m.setattr(L, "write_lock", write_lock)
        with pytest.raises(Killed):
            cli(*SUBMIT)
    assert "IN FLIGHT" in L.LOCK.read_text(encoding="ascii")


def test_a_note_left_after_a_capacity_miss_is_cleared_by_status(world, cli, monkeypatch):
    world.no_capacity()
    _kill_before_the_lock_is_cleared(world, cli, monkeypatch)
    assert records()[0]["outcome"] == "no_capacity"
    assert "launch.lock exists" in cli(*SUBMIT)[0]                                # refused, and told to run --status
    code, out = cli("--status")
    assert code == 0 and "cleared a leftover IN FLIGHT note" in out and not L.LOCK.exists()
    world.capacity = {}
    assert cli(*SUBMIT)[0] == 0 and [r["outcome"] for r in records()] == ["no_capacity", "started"]


def test_a_note_left_after_a_launch_is_cleared_and_the_launch_still_counts(world, cli, monkeypatch):
    _kill_before_the_lock_is_cleared(world, cli, monkeypatch)
    assert records()[0]["outcome"] == "started"
    assert "cleared a leftover" in cli("--status")[1] and not L.LOCK.exists()
    assert "was launched already" in cli(*SUBMIT)[0] and len(world.runs()) == 1


def test_status_keeps_a_bare_lock_and_a_note_that_changes(world, cli, monkeypatch):
    L.RUNS_DIR.mkdir(parents=True)
    L.LOCK.write_text("pid 1, since x\n", encoding="ascii")                       # a --submit in its checks
    assert cli("--status")[0] == 0 and L.LOCK.exists()
    L.LOCK.write_text("pid 1, since x\nIN FLIGHT\n", encoding="ascii")
    monkeypatch.setattr(L, "_sleep", lambda s: L.LOCK.write_text("pid 1, since x\n", encoding="ascii"))
    assert "cleared" not in cli("--status")[1] and L.LOCK.exists()                # it was still at work


@pytest.mark.parametrize("fails,cleared", [(2, True), (99, False)])
def test_a_lock_that_is_held_for_a_moment(world, cli, monkeypatch, fails, cleared):
    """A sync client can hold a file open. Deleting the lock is tried again, and a lock that stays only blocks."""
    lose(world, cli)
    real, left = Path.unlink, [fails]

    def unlink(self, *a, **kw):
        if self == L.LOCK and left[0]:
            left[0] -= 1
            raise PermissionError("held")
        return real(self, *a, **kw)
    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", unlink)
        code, out = cli("--status")
    assert code == 0 and records()[0]["outcome"] == "started" and "found instance" in out
    assert L.LOCK.exists() is not cleared and ("couldn't be deleted" in out) is not cleared
    assert cli("--status")[0] == 0 and not L.LOCK.exists()                         # the next one clears it


def test_a_launch_whose_lock_stays_still_reports_its_instance(world, cli, monkeypatch):
    real = Path.unlink

    def unlink(self, *a, **kw):
        if self == L.LOCK:
            raise PermissionError("held")
        return real(self, *a, **kw)
    monkeypatch.setattr(Path, "unlink", unlink)
    code, out = cli(*SUBMIT)
    assert code == 0 and "LAUNCHED" in out and "launch.lock couldn't be deleted" in out and L.lock_is_bare()


def test_a_failed_record_after_the_answer_keeps_the_note(world, cli, monkeypatch):
    real = L.save_record

    def save(rec):
        if rec["outcome"] == "started":
            raise OSError("disk full")
        real(rec)
    monkeypatch.setattr(L, "save_record", save)
    with pytest.raises(OSError):
        cli(*SUBMIT)
    text = L.LOCK.read_text(encoding="ascii")
    assert "IN FLIGHT" in text and "RunInstances had answered with %s." % IID in text
    assert records()[0]["outcome"] == "in_flight"


# ------------------------------------------------------------------------------------------
# --status
def test_status_with_nothing_launched(world, cli):
    code, out = cli("--status")
    assert code == 0 and "no instance on record" in out and world.aws_calls() == []


def test_status_shows_progress_and_warns_past_the_timers(world, cli):
    cli(*SUBMIT)
    world.instances[0]["state"] = "running"
    world.s3[L.S3_KEY + "/status.json"] = json.dumps(
        {"run_id": L.RUN_ID, "step": 99, "rc": None, "ts": "2026-12-23T13:00:00Z", "x": SECRET}).encode()
    world.now += timedelta(hours=1)
    code, out = cli("--status")
    assert code == 0 and "running  groups 100/192  rc -" in out and "hours 1.00 (running), about USD 1.88" in out
    assert "WARNING" not in out and "to end it by hand: aws ec2 terminate-instances" in out
    world.now += timedelta(hours=2.8)
    _, out = cli("--status")
    assert "WARNING" in out and "aws ec2 terminate-instances --region %s --instance-ids %s" % (R1, IID) in out
    end(world, 0)
    _, out = cli("--status")
    assert "LOST" in out and "--collect takes the run's files" in out and "WARNING" not in out
    assert "EC2's reason for the end: Client.InstanceInitiatedShutdown" in out
    assert json.loads(L.INSTANCE_HOURS.read_text())[IID] == {"hours": 3.8, "final": True, "source": "end"}


def test_status_warns_early_about_an_instance_that_says_nothing(world, cli):
    """An instance whose user data never started has no timer, so USD 7.04 doesn't bound it. The first sign is that
    S3 has no status.json. Before, the first warning came at 3.75 h."""
    cli(*SUBMIT)
    world.instances[0]["state"] = "running"
    world.now += timedelta(minutes=14)
    assert "WARNING" not in cli("--status")[1]
    world.now += timedelta(minutes=1)
    _, out = cli("--status")
    assert "WARNING: 15 min after the launch S3 gives no status.json" in out
    assert "aws ec2 terminate-instances --region %s --instance-ids %s" % (R1, IID) in out
    world.s3[L.S3_KEY + "/status.json"] = json.dumps(dict(L.NO_STATUS, ts="2026-12-23T12:16:00Z")).encode()
    assert "WARNING" not in cli("--status")[1]                                    # it booted, so the timer is set


def test_an_instance_ec2_ends_at_once_counts_and_its_reason_is_shown(world, cli):
    """EC2 can take the request and end the instance before it runs. That's the screen's one launch all the same."""
    cli(*SUBMIT)
    world.instances[0].update(state="terminated", code="Server.InternalError")
    _, out = cli("--status")
    assert "EC2's reason for the end: Server.InternalError" in out
    assert "was launched already" in cli(*SUBMIT)[0] and len(world.runs()) == 1


def test_a_notfound_right_after_launch_is_unknown_not_gone(world, cli):
    cli(*SUBMIT)
    world.instances.clear()
    assert "  unknown  " in cli("--status")[1]
    world.now += timedelta(hours=1.5)
    assert "  gone  " in cli("--status")[1]
    assert json.loads(L.INSTANCE_HOURS.read_text())[IID]["source"] == "bound"


# ------------------------------------------------------------------------------------------
# --collect
def test_collect_takes_a_result(world, cli):
    cli(*SUBMIT)
    instance_files(world)
    assert "the instance isn't down yet" in cli("--collect")[0]
    end(world)
    code, out = cli("--collect")
    assert code == 0 and "rc 0; a screen result" in out and "192 groups; 1 model file(s), 3087467144 bytes" in out
    assert "--template-sha256 %s --order-seed %d --out" % ("2" * 64, L.order_seed()) in out and "WARNING" not in out
    man = L.read_manifest((L.RUNS_DIR / "MANIFEST.sha256").read_bytes())
    assert sorted(man) == ["j5screen_screen_b2.json", "logs/j5screen_screen_b2.boot.log",
                           "logs/j5screen_screen_b2.instance.sha256", "logs/j5screen_screen_b2.log",
                           "status/j5screen_screen_b2.json"]
    assert all(sha((L.RUNS_DIR / n).read_bytes()) == h for n, h in man.items())
    assert (L.RUNS_DIR / "j5screen_screen_b2.json").read_bytes() == world.s3[L.S3_KEY + "/result.json"]
    before = {p: p.read_bytes() for p in L.RUNS_DIR.rglob("*") if p.is_file()}
    assert cli("--collect")[0] == 0                                               # again: the same bytes
    assert before == {p: p.read_bytes() for p in L.RUNS_DIR.rglob("*") if p.is_file()}


def test_collect_again_after_ec2_forgets_the_instance(world, cli):
    cli(*SUBMIT)
    instance_files(world)
    end(world)
    assert cli("--collect")[0] == 0
    before = {p: p.read_bytes() for p in L.RUNS_DIR.rglob("*") if p.is_file()}
    world.instances.clear()
    world.now += timedelta(hours=2)
    code, out = cli("--collect")
    assert code == 0 and "rc 0; a screen result" in out
    assert before == {p: p.read_bytes() for p in L.RUNS_DIR.rglob("*") if p.is_file()}
    assert "instance_state" not in json.loads((L.RUNS_DIR / "status" / "j5screen_screen_b2.json").read_text())


def test_collect_reads_rc_from_the_status_it_downloaded(world, cli, monkeypatch):
    """One failed read of status.json before the download doesn't turn rc 0 into a lost run."""
    cli(*SUBMIT)
    instance_files(world)
    end(world)
    real = L.s3
    monkeypatch.setattr(L, "s3", lambda *a: (255, "", "timed out") if a[-1] == "-" else real(*a))
    code, out = cli("--collect")
    assert code == 0 and "rc 0; a screen result" in out and "WARNING" not in out
    kept = json.loads((L.RUNS_DIR / "status" / "j5screen_screen_b2.json").read_text())
    assert (kept["rc"], kept["step"], kept["ts"]) == (0, 191, "2026-12-23T13:20:00Z")


def test_collect_takes_a_result_with_a_nonzero_rc_and_says_so(world, cli):
    cli(*SUBMIT)
    instance_files(world, rc="stalled")
    end(world)
    code, out = cli("--collect")
    assert code == 0 and "WARNING: a result with rc stalled, not 0" in out and "\npython -B " in out


def test_collect_takes_a_stop_record(world, cli):
    cli(*SUBMIT)
    instance_files(world, kind="j5_screen_stop", rc=1)
    end(world, 0.4)
    code, out = cli("--collect")
    assert code == 0 and "rc 1; a stop record" in out and "References over 256 tokens: t9 (300)" in out
    assert "t1" not in out and "eligibility.py" not in out and "the screen's one launch is used" in out
    assert json.loads((L.RUNS_DIR / "j5screen_screen_b2.json").read_text())["kind"] == "j5_screen_stop"


@pytest.mark.parametrize("lost", [False, True])
def test_collect_without_a_result(world, cli, lost):
    cli(*SUBMIT)
    instance_files(world, kind=None, rc=None if lost else "stalled")
    end(world, 2)
    code, out = cli("--collect")
    assert code == 0 and "rc %s; no result file" % ("lost" if lost else "stalled") in out
    assert not (L.RUNS_DIR / "j5screen_screen_b2.json").exists()
    assert (L.RUNS_DIR / "logs/j5screen_screen_b2.log").exists()


def _damage_result(w):
    w.s3[L.S3_KEY + "/result.json"] += b" "


COLLECT_REFUSALS = [
    ("changed", {}, _damage_result, "doesn't have the SHA-256 the instance recorded"),
    ("not_uploaded", {}, lambda w: w.s3.pop(L.S3_KEY + "/result.json"), "S3 doesn't have it"),
    ("no_manifest", {}, lambda w: w.s3.pop(L.S3_KEY + "/MANIFEST.sha256"), "isn't in the instance's manifest"),
    ("bad_status", {}, lambda w: w.s3.update({L.S3_KEY + "/status.json": b"{"}), "status.json in S3 doesn't read"),
    ("bad_manifest", {}, lambda w: w.s3.update({L.S3_KEY + "/MANIFEST.sha256": b"x"}), "MANIFEST.sha256 doesn't"),
    ("other_pool", {"pool_sha256": "9" * 64}, None, "pool_sha256 isn't the launch record's"),
    ("other_job", {"job_file_sha256": "9" * 64}, None, "job_file_sha256 isn't the launch record's"),
    ("short", {"groups": []}, None, "doesn't hold 192 groups"),
    ("other_kind", {"kind": "e1b"}, None, "isn't a J5 screen result or stop record"),
]


@pytest.mark.parametrize("over,damage,words", [c[1:] for c in COLLECT_REFUSALS], ids=[c[0] for c in COLLECT_REFUSALS])
def test_collect_copies_nothing_when_a_check_fails(world, cli, over, damage, words):
    cli(*SUBMIT)
    instance_files(world, **over)
    if damage:
        damage(world)
    end(world)
    code, _ = cli("--collect")
    assert words in code and "nothing was copied" in code
    assert sorted(p.name for p in L.RUNS_DIR.rglob("*") if p.is_file()) == ["instance_hours.json", "launches.json"]


def test_collect_never_replaces_other_bytes(world, cli):
    cli(*SUBMIT)
    instance_files(world)
    end(world)
    cli("--collect")
    kept = (L.RUNS_DIR / "j5screen_screen_b2.json").read_bytes()
    instance_files(world, extra=1)
    code, _ = cli("--collect")
    assert "collected before with other bytes" in code
    assert (L.RUNS_DIR / "j5screen_screen_b2.json").read_bytes() == kept


def _other_first_record(w, mp):
    (L.ROOT / L.SELECTION_PATH).write_bytes(SELECTION + b"\n")


def _no_first_record(w, mp):
    (L.ROOT / L.SELECTION_PATH).unlink()


def _other_numpy(w, mp):
    """A numpy whose permutation differs, as the frozen script sees it."""
    real = L.frozen_eligibility

    def shifted():
        got = real()
        walk = got.walk_order
        got.walk_order = lambda names, seed: _swap(walk(names, seed), 4, 5)
        return got
    mp.setattr(L, "frozen_eligibility", shifted)


@pytest.mark.parametrize("change,words", [
    (_other_first_record, "batch 1's selection in the working tree has SHA-256"),
    (_no_first_record, "batch 1's selection experiments/j5_selection/selection.json is missing"),
    (_other_numpy, "the walk differs from PRESPEC.md 2.6's table from position 5 on"),
    (lambda w, mp: (L.ROOT / L.PRESPEC_PATH).unlink(), "PRESPEC.md 2.6 holds no walk table")],
    ids=["first_record_off", "first_record_gone", "other_walk", "no_plan"])
def test_collect_prints_no_command_for_a_record_that_would_not_count(world, cli, monkeypatch, change, words):
    """The run's files are still copied, and --collect again gives the command once it's put right."""
    cli(*SUBMIT)
    instance_files(world)
    end(world)
    with monkeypatch.context() as m:
        change(world, m)
        code, out = cli("--collect")
    assert code.startswith("REFUSE: ") and words in code and "run --collect again for the command" in code
    assert "--first" not in out + code and "python " not in out + code
    assert (L.RUNS_DIR / "j5screen_screen_b2.json").read_bytes() == world.s3[L.S3_KEY + "/result.json"]
    world.checkout()
    code, out = cli("--collect")
    assert code == 0 and "--first" in out


def test_collect_with_nothing_launched(world, cli):
    assert "no launched run on record" in cli("--collect")[0] and world.aws_calls() == []


# ------------------------------------------------------------------------------------------
# small functions
def test_redact():
    key = "AKIA" + "A" * 16
    text = "s3://%s/x %s arn:aws:iam::%s:user/a %s %s %s" % (L.BUCKET, L.ACCOUNT, "2" * 12, key, IID, "4" * 12)
    assert L.redact(text) == "s3://<bucket>/x <acct> <arn> <keyid> %s <acct>" % IID
    assert L.redact(str(Path.home())) == "<home>" and L.redact("a" * 12 + " " + SHA) == "a" * 12 + " " + SHA
    for place, name in ((Path.home(), "<home>"), (L.ROOT, "<repo>")):              # as printed, with /, and in a repr
        for path in (place / "x.py", (place / "x.py").as_posix(), repr(str(place / "x.py")),
                     OSError(2, "gone", str(place / "x.py"))):
            assert name in L.redact(path) and Path.home().name not in L.redact(path), type(path)


def test_errors_are_redacted_before_they_are_cut(world, monkeypatch):
    """A cut through an ARN would leave half an account id, which redact() can't see."""
    for cut, call in ((300, L.check_caller), (600, lambda: L.aws(R1, "ec2", "x"))):
        for tail in range(cut - 40, cut + 1):
            err = ("arn:aws:iam::%s:user/a" % L.ACCOUNT + " " * tail)[:tail + 21] + "x"
            monkeypatch.setattr(L, "_proc", lambda argv: subprocess.CompletedProcess(argv, 1, b"", err.encode()))
            L._CALLER["kind"] = None if cut == 300 else "iam"
            with pytest.raises((SystemExit, RuntimeError)) as e:
                call()
            assert not re.search(r"\d{5}", str(e.value)), str(e.value)[:80]


def test_the_receipt_parser_is_fr1bs():
    def body(path):
        f = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                 if isinstance(n, ast.FunctionDef) and n.name == "ots_problem")
        return "\n".join(ast.unparse(n) for n in f.body[1:])                      # without the docstring
    theirs = body(ROOT / "experiments" / "fr1b_benign_degrade" / "launch_fr1b_aws.py")
    assert ", not the gate file's sha256" in theirs                               # the one message that differs
    assert body(LANE / "launch_j5_screen.py").replace("'", '"') == theirs.replace(
        ", not the gate file's sha256", "").replace("'", '"')


def test_client_tokens_differ_by_seed_region_and_subnet():
    got = {L.client_token(s, r, n) for s in ("a", "b") for r in (R1, R2) for n in ("x", "y")}
    assert len(got) == 8 and all(re.fullmatch(r"[0-9a-f]{64}", t) for t in got)


# ------------------------------------------------------------------------------------------
# the user data
def test_user_data_rules():
    ud = L.render("e" * 64)
    lines = ud.split("\n")
    assert lines[0] == "#!/bin/bash" and lines[1].startswith("shutdown -h +210 ")
    assert len(ud.encode("ascii")) < L.USERDATA_MAX and "\r" not in ud
    assert not re.search(r"__[A-Z]", ud) and "e" * 64 in ud
    assert ("timeout --kill-after=120 180m \\\n  python3 -m uv run ") in ud
    assert "$((NOW - M)) -gt 2700 ]" in ud and "$((NOW - LAST)) -ge 300 ]" in ud and "  sleep 60 & wait $!" in ud
    assert "for _ in $(seq 1 30); do kill -0" in ud
    assert not re.search(r"(cat|head|tail|grep)\b[^\n]*(job\.log|result)", ud)
    for reader in ("curl", "wget", "aws ec2", "set -x"):
        assert reader not in ud


STAND_INS = {
    "aws": """[ "$1 $2" = "s3 cp" ] || exit 9
echo "$3 $4" >> "$FAKE/aws.log"
[ -e "$FAKE/aws_down" ] && exit 1
at() { case "$1" in s3://*) r="${1#s3://}"; echo "$FAKE/s3/${r#*/}";; *) echo "$1";; esac; }
D="$(at "$4")"; mkdir -p "${D%/*}" && cp "$(at "$3")" "$D" 2>/dev/null
""",
    "shutdown": '''echo "$*" >> "$FAKE/shutdown.log"
[ -e "$FAKE/no_shutdown" ] && exit 1
if [ -e "$FAKE/no_timer" ]; then case "$2" in +*) exit 1;; esac; fi
exit 0
''',
    "poweroff": 'echo "poweroff $*" >> "$FAKE/shutdown.log"\n',
    "nvidia-smi": "echo fake-gpu\n",
    "apt-get": "exit 1\n",
    "python3": """case "$*" in
  "-m pip "*) [ ! -e "$FAKE/pip_down" ];;
  "-m uv --version") echo uv;;
  "-m uv run "*) if [ -e "$FAKE/hang" ]; then exec sleep 300; fi
    if [ -e "$FAKE/deaf" ]; then      # a job that ignores TERM and keeps writing its status
      trap '' TERM; echo SECRET-IN-JOB-LOG; : > "$FAKE/job_args"
      for _ in $(seq 1 600); do echo '{"run_id": "j5screen_screen_b2", "step": 7, "rc": null}' > "$E1B_STATUS_PATH"
        sleep 0.1; done; exit 0
    fi
    exec "$REAL_PY" -I -B "$FAKE/job_stand_in.py" "$@";;
  *) exec "$REAL_PY" -I -B "$@";;
esac
""",
}
JOB_STAND_IN = r'''
import json, os, sys, time
fake = os.environ["FAKE"]
mode = open(os.path.join(fake, "mode")).read()
path = os.environ["E1B_STATUS_PATH"]
with open(os.path.join(fake, "job_args"), "w") as f:
    json.dump([sys.argv[1:], sorted(os.listdir("."))], f)
for k in range(2 if mode != "slow" else 60):
    with open(path + ".tmp", "w") as f:
        json.dump({"run_id": "j5screen_screen_b2", "step": k, "rc": None, "ts": "t"}, f)
    os.replace(path + ".tmp", path)
    print("SECRET-IN-JOB-LOG", flush=True)
    if mode == "slow":
        time.sleep(1)
with open(os.environ["FAKE_RESULT"], "w") as f:
    json.dump({"kind": "j5_screen" if mode == "ok" else "j5_screen_stop"}, f)
sys.exit(0 if mode == "ok" else 1)
'''


def find_bash():
    if os.name != "nt":
        return shutil.which("bash")
    g = shutil.which("git")
    for p in Path(g).resolve().parents if g else []:
        if (p / "usr" / "bin" / "bash.exe").is_file():
            return str(p / "usr" / "bin" / "bash.exe")
    return None


BASH = find_bash()


def run_userdata(tmp_path, mode="ok", marks=(), job=b"# job\n", put_job=True, signal_at_step=False, stall=600):
    """Run the rendered user data for real, with short timers. -> (what S3 holds, shutdown's arguments, boot.log).
    Only the stall test sets a short stall limit: on a busy machine a sound job can take many seconds to start."""
    fake, stubs, wd = tmp_path / "fake", tmp_path / "stubs", tmp_path / "opt"
    pre = fake / "s3" / L.S3_KEY
    for d in (pre, stubs):
        d.mkdir(parents=True)
    for name, text in STAND_INS.items():
        with open(stubs / name, "w", encoding="ascii", newline="\n") as f:
            f.write("#!/bin/bash\n" + text)
        (stubs / name).chmod(0o755)
    (fake / "job_stand_in.py").write_text(JOB_STAND_IN, encoding="ascii")
    (fake / "mode").write_text(mode)
    for m in marks:
        (fake / m).write_text("")
    if put_job:
        (pre / "job.py").write_bytes(job)
        (pre / "job.py.lock").write_bytes(b"# lock\n")
    ud = L.render(sha(b"# job\n"), __WORKDIR__=wd.as_posix(), __RESULT_PATH__=(fake / "result.json").as_posix(),
                  __PER_BOOT__=(tmp_path / "per-boot" / "stop.sh").as_posix(), __PER_RUN_MIN__=10, __STALL_S__=stall,
                  __TICK_S__=1, __PUSH_S__=2, __RETRY_S__=0, __KILL_AFTER_S__=20, __GRACE_S__=4)
    with open(tmp_path / "ud.sh", "w", encoding="ascii", newline="\n") as f:
        f.write(ud)
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "TEMP", "TMP", "LOCALAPPDATA", "USERPROFILE") if k in os.environ}
    env.update(PATH=os.pathsep.join([str(stubs), str(Path(BASH).parent)]), FAKE=fake.as_posix(),
               FAKE_RESULT=(fake / "result.json").as_posix(), REAL_PY=Path(sys.executable).as_posix(),
               HOME=tmp_path.as_posix())
    GUARD["bash"] = BASH
    where = subprocess.run([BASH, "-c", "for x in aws shutdown poweroff python3 apt-get nvidia-smi; do "
                            "command -v $x; done"], env=env, capture_output=True, text=True).stdout.split()
    assert len(where) == 6 and all(w.split("/")[-2] == "stubs" for w in where), where
    if signal_at_step:
        p = subprocess.Popen([BASH, "-c", 'bash "$0" & P=$!; for _ in $(seq 1 1200); do sleep 0.5; '
                              '[ -e "$1" ] && break; done; sleep 1; kill -TERM $P; wait $P',
                              (tmp_path / "ud.sh").as_posix(), (fake / "job_args").as_posix()], env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        p.wait(timeout=900)
    else:
        subprocess.run([BASH, (tmp_path / "ud.sh").as_posix()], env=env, capture_output=True, timeout=900)
    GUARD["bash"] = None
    s3 = {p.name: p.read_bytes() for p in pre.iterdir()}
    stop = (tmp_path / "per-boot" / "stop.sh")
    assert stop.read_text() == "#!/bin/sh\nshutdown -h now\n"
    boot = (wd / "boot.log").read_text(encoding="utf-8", errors="replace")
    assert "SECRET-IN-JOB-LOG" not in boot
    return s3, (fake / "shutdown.log").read_text().split("\n")[:-1], boot


need_bash = pytest.mark.skipif(BASH is None, reason="no bash here")


def outcome(s3):
    d = json.loads(s3["status.json"])
    assert list(d) == ["run_id", "step", "rc", "ts"] and d["run_id"] == L.RUN_ID
    return d["step"], d["rc"]


def assert_manifest(s3, names):
    man = L.read_manifest(s3["MANIFEST.sha256"])
    assert sorted(man) == sorted(names) and all(sha(s3[n]) == h for n, h in man.items())


@need_bash
@pytest.mark.parametrize("mode,rc,kind", [("ok", 0, "j5_screen"), ("stop", 1, "j5_screen_stop")])
def test_user_data_runs_the_job_and_powers_off(tmp_path, mode, rc, kind):
    s3, downs, boot = run_userdata(tmp_path, mode)
    assert outcome(s3) == (1, rc) and downs == ["-h +210", "-h now"]
    assert_manifest(s3, ["job.log", "result.json"])
    assert json.loads(s3["result.json"])["kind"] == kind and b"SECRET-IN-JOB-LOG" in s3["job.log"]
    argv, files = json.loads((tmp_path / "fake" / "job_args").read_text())
    assert argv == ["-m"] + list(B.RUN_ARGS) and {"job.py", "job.py.lock"} <= set(files)
    puts = [ln.rsplit("/", 1)[1] for ln in (tmp_path / "fake" / "aws.log").read_text().splitlines()
            if ln.split()[1].startswith("s3://")]
    assert puts[-5:] == ["job.log", "MANIFEST.sha256", "boot.log", "status.json", "boot.log"]
    assert "end rc=%d" % rc in boot and "backstop +210 min set;" in boot


@need_bash
@pytest.mark.parametrize("name,kw,want,manifest", [
    ("no_job", dict(put_job=False), "no-job", []), ("other_job", dict(job=b"# changed\n"), "wrong-job", []),
    ("no_uv", dict(marks=["pip_down"]), "boot-failed", []),
    ("stall", dict(marks=["hang"], stall=4), "stalled", ["job.log"])])
def test_user_data_powers_off_when_the_run_fails(tmp_path, name, kw, want, manifest):
    s3, downs, boot = run_userdata(tmp_path, **kw)
    assert outcome(s3) == (None, want) and downs == ["-h +210", "-h now"], boot
    assert_manifest(s3, manifest)
    assert "result.json" not in s3 and b"exit " in s3["boot.log"]


@need_bash
@pytest.mark.parametrize("mark,want", [("no_timer", ["-h +210", "-h now"]),
                                       ("no_shutdown", ["-h +210", "-h now", "poweroff -f"])])
def test_user_data_runs_no_job_without_its_shutdown_timer(tmp_path, mark, want):
    """The timer is what bounds the cost. When it can't be set, the instance says so and powers off at once."""
    s3, downs, boot = run_userdata(tmp_path, marks=[mark])
    assert downs == want and outcome(s3) == (None, "no-timer"), boot
    assert "backstop +210 min FAILED" in boot and b"the shutdown timer isn't set" in s3["boot.log"]
    assert not (tmp_path / "fake" / "job_args").exists() and "result.json" not in s3
    puts = [ln.rsplit("/", 1)[1] for ln in (tmp_path / "fake" / "aws.log").read_text().splitlines()]
    assert puts == ["MANIFEST.sha256", "status.json", "boot.log"]                 # no status before the timer check


@need_bash
def test_user_data_on_a_signal(tmp_path):
    s3, downs, boot = run_userdata(tmp_path, "slow", signal_at_step=True)
    step, rc = outcome(s3)
    assert rc == "interrupted" and step >= 0 and downs == ["-h +210", "-h now"], boot
    assert_manifest(s3, ["job.log"])


@need_bash
def test_user_data_kills_a_job_that_ignores_the_signal(tmp_path):
    """Such a job outlives the grace time. Killed with its group, it can't write over the final rc."""
    s3, downs, boot = run_userdata(tmp_path, marks=["deaf"], signal_at_step=True)
    assert outcome(s3)[1] == "interrupted" and downs == ["-h +210", "-h now"], boot
    assert_manifest(s3, ["job.log"])
    status = tmp_path / "opt" / "run" / "status.json"
    assert json.loads(status.read_text())["rc"] == "interrupted"
    time.sleep(1)
    assert json.loads(status.read_text())["rc"] == "interrupted"


@need_bash
def test_user_data_powers_off_when_s3_is_unreachable(tmp_path):
    s3, downs, boot = run_userdata(tmp_path, marks=["aws_down"])
    assert sorted(s3) == ["job.py", "job.py.lock"] and downs == ["-h +210", "-h now"]
    assert "upload failed: status.json" in boot


# ------------------------------------------------------------------------------------------
# batch 2 only: the walk, the frozen eligibility.py, the command --collect prints, and nothing of batch 1's
def test_walk_prints_the_table_and_says_when_the_plan_holds_it(world, cli):
    world.events.clear()
    code, out = cli("--walk")
    assert code == 0 and "2.6 of %s holds this table" % L.PRESPEC_PATH in out and world.events == []
    assert "ORDER_SEED = %d\n```walk\n  1-3  %s\n" % (L.order_seed(), ", ".join(WALK[:3])) in out
    assert E.plan_walk(out) == WALK                                                # what it prints can be pasted in
    assert max(map(len, out.split("\n"))) <= 118 and not L.RUNS_DIR.exists()
    world.freeze("### 2.6 The walk order\n\n%s\n## 3. Next\n" % out[out.index("```walk"):])
    world.checkout()
    assert cli("--walk")[0] == 0


def test_walk_refuses_a_wrong_or_missing_table(world, cli, monkeypatch):
    for text, words in ((plan_text(world.rows, walk=_swap(WALK, 0, 1)), "from position 1 on"),
                        ("### 2.6 The walk order\n\n```walk\nfilled at freeze\n```\n", "holds no walk table")):
        world.freeze(text)
        world.checkout()
        code, _ = cli("--walk")
        assert code.startswith("REFUSE: ") and words in code
    (L.ROOT / L.PRESPEC_PATH).rename(L.ROOT / L.LANE / "PRESPEC_DRAFT.md")         # before the freeze: the draft's
    assert "holds no walk table" in cli("--walk")[0]
    (L.ROOT / L.LANE / "PRESPEC_DRAFT.md").unlink()
    assert "no plan is in" in cli("--walk")[0]
    (L.ROOT / B.POOL_PATH).unlink()
    for argv in (("--walk",), DRY, SUBMIT):                                        # the error names a path under home
        code, out = cli(*argv)
        assert "can't read the pool file" in str(code) + out and "<repo>" in str(code) + out, argv
        assert Path.home().name not in str(code) + out and world.aws_calls() == [], argv
    monkeypatch.setattr(SJ, "POOL_SHA256", "UNSET")
    assert "the pool's pin is unset" in cli("--walk")[0]


def combined(**over):
    """The parts of a combined record that --walk reads, right unless over changes them."""
    return dict({"kind": "j5_selection_combined", "first_selection_sha256": sha(SELECTION), "primaries": [SECRET],
                 "second": {"walk_order": WALK, "walk_checked_against_plan": False}}, **over)


def test_walk_checks_the_combined_record_once_there_is_one(world, cli):
    assert "selection_combined" not in cli("--walk")[1]
    (L.ROOT / L.COMBINED).write_text(json.dumps(combined()))
    code, out = cli("--walk")                                                     # cli() fails if SECRET is printed
    assert code == 0 and "selection_combined.json is in this walk and starts from batch 1's pinned record" in out


@pytest.mark.parametrize("text,words", [
    (json.dumps(combined(second={"walk_order": _swap(WALK, 3, 9)})), "Not what the plan fixes: second.walk_order"),
    (json.dumps(combined(second={"walk_order": WALK[:23]})), "Not what the plan fixes: second.walk_order"),
    (json.dumps(combined(first_selection_sha256="0" * 64)), "Not what the plan fixes: first_selection_sha256"),
    (json.dumps(combined(first_selection_sha256=None, second={"walk_order": None})),
     "Not what the plan fixes: first_selection_sha256, second.walk_order"),
    (json.dumps(combined(kind="j5_selection")), "Not what the plan fixes: kind"),
    (json.dumps({"kind": "j5_selection_combined"}), "doesn't read as a combined record (KeyError)"),
    (json.dumps([1]), "doesn't read as a combined record (TypeError)"),
    ("{", "doesn't read as a combined record (JSONDecodeError)")],
    ids=["swapped", "short", "other_first", "both", "other_kind", "no_fields", "a_list", "not_json"])
def test_walk_refuses_a_combined_record_that_does_not_count(world, cli, text, words):
    """Nothing is selected from it. The table is printed either way."""
    (L.ROOT / L.COMBINED).write_text(text)
    code, out = cli("--walk")
    assert code.startswith("REFUSE: experiments/j5_screen_b2/selection_combined.json ") and words in code
    assert "doesn't read" in words or "nothing is selected from it" in code
    assert "holds this table" in out


def test_no_name_of_batch_1s_pool_gets_as_far_as_a_launch(world, monkeypatch):
    """The frozen script refuses a name that's in both batches, but only over the finished result."""
    _shared(world, monkeypatch)
    world.checkout()
    with pytest.raises(RuntimeError, match="shares 1 name.* with batch 1's pool: %s$" % FIRST_NAMES[0]):
        L.pinned_walk()
    assert len(set(FIRST_NAMES)) == 48


def test_a_pool_of_another_size_has_no_walk(world, monkeypatch):
    data = b'CANDIDATES = [\n    CodeTask(\n        name="a",\n    ),\n]\n'
    monkeypatch.setattr(SJ, "POOL_SHA256", _repin(world, data))
    world.checkout()
    with pytest.raises(RuntimeError, match="holds 1 candidates, not 24"):
        L.pinned_walk()


def test_eligibility_is_batch_1s_frozen_file(world, monkeypatch, tmp_path):
    """The plan that fixed it gives both hashes. Loading it leaves this folder's screen_job in place."""
    rows = L.code_table((FROZEN / "PRESPEC.md").read_text(encoding="ascii"))
    assert L.FROZEN_SHA256 == {n: rows[n] for n in ("eligibility.py", "screen_job.py")}
    before, path = sys.modules["screen_job"], list(sys.path)
    got = L.frozen_eligibility()
    assert sys.modules["screen_job"] is before is SJ and sys.path == path
    assert Path(got.__file__) == FROZEN / "eligibility.py" and Path(got.SJ.__file__) == FROZEN / "screen_job.py"
    assert got.SJ.N_CANDIDATES == 48 and SJ.N_CANDIDATES == 24 and "j5_frozen_eligibility" not in sys.modules
    assert not (LANE / "eligibility.py").exists()
    for name in L.FROZEN_SHA256:                                                 # a changed copy of either is refused
        for n in L.FROZEN_SHA256:
            (tmp_path / n).write_bytes((FROZEN / n).read_bytes() + (b"#\n" if n == name else b""))
        monkeypatch.setattr(L, "FROZEN_LANE", tmp_path)
        with pytest.raises(RuntimeError, match="%s isn't the frozen file" % name):
            L.frozen_eligibility()


def test_the_printed_command_reads_the_same_in_powershell_and_bash(world, cli):
    cli(*SUBMIT)
    instance_files(world)
    end(world)
    _, out = cli("--collect")
    before, line, after = [ln for ln in out.split("\n") if ln.startswith("python ")]
    assert before == after == 'python -B "experiments/j5_screen_b2/launch_j5_screen.py" --walk'
    assert L.main(shlex.split(after)[3:]) == 0 and "one python for all three" in out
    assert re.fullmatch(r"[\w ./\"-]+", line), "a character one of the shells would read its own way"
    argv = shlex.split(line)
    assert argv == [w.strip('"') for w in re.findall(r'"[^"]*"|[^ ]+', line)]      # quotes only around whole words
    assert argv[:4] == ["python", "-B", "experiments/j5_screen/eligibility.py",
                        "runs/j5/screen_b2/j5screen_screen_b2.json"]
    flags = dict(zip(argv[4::2], argv[5::2]))
    assert flags == {"--first": L.SELECTION_PATH, "--pool-file": B.POOL_PATH, "--pool-sha256": sha(POOL),
                     "--template-sha256": "2" * 64, "--order-seed": str(int(sha(POOL)[:8], 16)), "--out": L.COMBINED}
    assert flags["--out"].startswith(L.LANE + "/")


def test_every_name_is_batch_2s():
    """Its own run id, S3 prefix, local folder, lock and launch records. None sits under one of batch 1's."""
    assert L.STAGE == "screen_b2" and L.RUN_ID == "j5screen_screen_b2" == B.run_id("screen_b2")
    assert L.S3_KEY == "e1/j5/screen_b2/j5screen_screen_b2" and L.LOCAL == "runs/j5/screen_b2"
    runs = ROOT / "runs/j5/screen_b2"
    assert REAL_PATHS == {"RUNS_DIR": runs, "LAUNCHES": runs / "launches.json", "LOCK": runs / "launch.lock",
                          "INSTANCE_HOURS": runs / "instance_hours.json"}
    code = (LANE / "launch_j5_screen.py").read_text(encoding="ascii").split('"""', 2)[2]
    assert not re.search(r"runs/j5/screen(?!_b2)|e1/j5/screen(?!_b2)|j5screen_screen(?!_b2)", code)


def test_nothing_of_batch_1s_is_read_written_or_counted(world, cli):
    """Batch 1's launch is on record beside this one's folder, its lock is held, and S3 holds its files. A whole
    launch goes through all the same, touches none of them, and starts its own count at 1."""
    first = L.ROOT / "runs" / "j5" / "screen"
    first.mkdir(parents=True)
    (first / "launches.json").write_text(json.dumps([{"n": 1, "outcome": "started", "instance_id": "i-1"}]))
    (first / "launch.lock").write_text("pid 1, since x\n")
    old = {"e1/j5/screen/j5screen_" + "screen/" + n: b"batch 1" for n in ("job.py", "status.json", "result.json")}
    world.s3.update(old)

    def files():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for d in (first, L.ROOT / "experiments")
                for p in d.rglob("*") if p.is_file()}
    before = files()
    GUARD["first"] = True
    with pytest.raises(Blocked):
        (first / "launches.json").read_text()                                      # the guard itself works
    with pytest.raises(Blocked):
        (L.ROOT / L.SELECTION_PATH).write_text("x")
    for argv in (("--plan",), ("--walk",), DRY, SUBMIT, ("--status",)):
        assert cli(*argv)[0] == 0, argv
    instance_files(world)
    end(world)
    assert cli("--collect")[0] == 0 and [r["n"] for r in records()] == [1]
    GUARD["first"] = False
    assert files() == before and {k: v for k, v in world.s3.items() if k in old} == old
    assert all(e[4].startswith("s3://%s/e1/j5/screen_b2/" % L.BUCKET) for e in world.uploads())
    asked = [x for e in world.aws_calls() for x in e if x.startswith("s3://")]
    assert asked and all("/e1/j5/screen_b2/" in x for x in asked)
    (_, _, spec, ud), = world.runs()
    assert "e1/j5/screen_b2/" in ud and not re.search(r"j5screen_screen(?!_b2)|/screen/", ud)
    tags = {t["Key"]: t["Value"] for t in spec["TagSpecifications"][0]["Tags"]}
    assert tags["Name"] == "fr-j5-screen-b2" and tags["Project"] == L.PROJECT_TAG


def test_a_live_batch_1_instance_blocks_the_launch(world, cli):
    """Both batches share the project tag. An instance of batch 1's still up is one this folder has no record of."""
    world.add(iid="i-1", project=L.PROJECT_TAG)
    assert "no launch record names it" in cli(*SUBMIT)[0] and world.runs() == []


def test_empty_words_launch_nothing(world, cli):
    """The words' state until the author answers, with every other check passing. The root login's are needed too."""
    world.approvals = {k: dict(v, words="", question=QUESTION) for k, v in AS_WRITTEN.items()}
    world.freeze(words="none")
    world.checkout()
    code, _ = cli(*SUBMIT)
    assert code.count("REFUSE") == 2 and code.count("the approval is empty") == 2 and world.aws_calls() == []
    code, _ = cli(*SUBMIT, "--allow-root")
    assert "caller_root cell's words: the approval is empty" in code and world.aws_calls() == []

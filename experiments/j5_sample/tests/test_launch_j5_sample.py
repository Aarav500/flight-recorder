"""launch_j5_sample.py's tests. No AWS call, no network, no git process, no model, and nothing in runs/ is read or
written.

Every aws and git call of the launcher goes through its _proc(), which is replaced by a World: a fake commit store, a
fake EC2, a fake S3, a fake quota, role and CloudTrail, and a clock. bake() writes placeholder files. conftest's audit
hook fails any test that starts another process or opens a socket. The one exception is run_userdata(), which runs
the rendered user data under bash with a PATH that holds only the stand-ins for aws, shutdown, python3, apt-get and
nvidia-smi and bash's own tools.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from conftest import GUARD, LANE, ROOT, Blocked
import bake_sample as B
import export_stage3 as X
import launch_j5_sample as L
import sample_job as SJ
from test_export_stage3 import make_result

SHA, OLD = "c" * 40, "d" * 40
IID = "i-0123456789abcdef0"
T0 = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
POOL, PLAN5 = b"# a stand-in for the pool\n", b"# J5\n\nThe word DRAFT inside a sentence is fine.\n"
POOL_B2 = b"# a stand-in for the second batch's pool\n"
SECRET, DIGITS = "THE-COMPLETION-TEXT", "7315926535"        # in every fake result and log; no command may print them
YES = '2026-12-27 "yes, the two model downloads and the root login"'
NO_SECOND = '2026-12-27 "a made-up no to the second batch"'
APPROVALS = json.loads((LANE / "approvals.json").read_text(encoding="ascii"))
PLAN_FILE = LANE / ("PRESPEC.md" if (LANE / "PRESPEC.md").is_file() else "PRESPEC_DRAFT.md")
E1B_SRC = (ROOT / L.E1B_LAUNCHER).read_bytes().replace(b"\r\n", b"\n")
REGISTRY_SRC = (ROOT / L.REGISTRY).read_bytes().replace(b"\r\n", b"\n")
CODE = {p.relative_to(LANE).as_posix(): p.read_bytes().replace(b"\r\n", b"\n") for p in LANE.rglob("*.py")
        if "__pycache__" not in p.parts}
SEL_PATH, FIRST_PATH = "experiments/j5_screen/selection.json", "experiments/j5_screen/first.json"
ELIGIBILITY = ROOT / "experiments" / "j5_screen" / "eligibility.py"
ELIGIBILITY_SHA256 = "890cc2314251dca93740d3ee3fe3340b056d0df5ce4cf34d2881f9cd9d03cb96"
SCREEN = ROOT / "experiments" / "j5_screen" / "launch_j5_screen.py"
SCREEN_SHA256 = "34910fe56af7d70c1d0009b5c0be561748cad988dd61b9349aab986bc62c346c"
REAL_PROC = L._proc
R1, R2 = L.REGION_ORDER


def sha(b):
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------
# the fake world
def receipt(digest_hex, tag=bytes.fromhex("83dfe30d2ef90c8e")):
    payload = b"https://alice.btc.calendar.opentimestamps.org"
    return (L.OTS_MAGIC + b"\x01\x08" + bytes.fromhex(digest_hex) + b"\xf0\x04abcd\x08\x00" + tag
            + bytes([len(payload)]) + payload)


EXPECTED = "%.2f h, USD %.2f" % (L.EXPECTED_H, L.EXPECTED_H * L.ALL_IN_USD_H)


def plan_text(files, words=None, ceiling="11.75 h, USD 22.29", runs="j5sample_sample"):
    rows = "".join("| %s | %s |\n" % (n, h) for n, h in files.items())
    words = APPROVALS["sample"]["words"] if words is None else words
    return ("# J5 stages 2 and 3\n\nFrozen.\n\n### 2.10 Code\n\n| file | LF SHA-256 |\n|---|---|\n%s\n"
            "## 5. The launcher\n\nPRESPEC.md at HEAD has no DRAFT line.\n\n## 7. Approvals\n\n"
            "| stage | runs | expected | ceiling | words |\n|---|---|---|---|---|\n"
            "| sample | %s | %s | %s | %s |\n\n## 8. Limits\n" % (rows, runs, EXPECTED, ceiling, words))


def selection(n_eligible=25):
    """A selection record as the screen's eligibility.py writes it: 48 candidates, every other one eligible first."""
    walk = ["cand_%02d" % k for k in range(48)]
    ok = set(([w for k, w in enumerate(walk) if k % 2] + walk[::2])[:n_eligible])
    elig = [w for w in walk if w in ok]
    return {"kind": "j5_selection", "batch": 1, "pool_sha256": sha(POOL), "screen_sha256": "e" * 64,
            "candidates_checked_against_pool_file": True, "template_checked": True,
            "order_seed_is_proposed_rule": True, "walk_order": walk, "eligible_walk": elig, "primaries": elig[:20],
            "candidates": {w: {"eligible": w in ok} for w in walk}, "short_by": max(0, 20 - n_eligible),
            "second_batch_needed": n_eligible < 20}


def joined(n1=12, n2=9, first=None):
    """(the first batch's record, the record that joins two batches), as eligibility.py writes them: n1 eligible of 48
    and n2 of 24. test_joined_is_what_the_screens_code_writes compares the second one with that code's."""
    first, more = first or selection(n1), ["more_%02d" % k for k in range(24)]
    second = dict(first, batch=2, pool_sha256=sha(POOL_B2), screen_sha256="8" * 64, walk_order=more,
                  eligible_walk=more[24 - n2:], n_eligible=n2,
                  candidates={w: {"eligible": k >= 24 - n2} for k, w in enumerate(more)})
    for k in ("primaries", "short_by", "second_batch_needed"):
        del second[k]
    walk = first["eligible_walk"] + second["eligible_walk"]
    runs = [s.get("screen_run_id") for s in (first, second)]
    return first, {"kind": "j5_selection_combined", "eligible_walk": walk, "batches": runs,
                   "pools": [first["pool_sha256"], sha(POOL_B2)], "primaries": walk[:20], "n_eligible": len(walk),
                   "n_primary": 20, "short_by": max(0, 20 - len(walk)), "below_minimum": len(walk) < 10,
                   "second": second, "first_selection_sha256": sha(json.dumps(first).encode("ascii"))}


class World:
    """What git, EC2, S3, IAM, the quota and CloudTrail answer. Tests change its fields."""

    def __init__(self, root):
        self.root, self.now, self.events = root, T0, []
        self.disk = {}                             # what checkout() last wrote
        self.head = {"%s/%s" % (L.LANE, n): b for n, b in CODE.items()}
        self.head.update({L.E1B_LAUNCHER: E1B_SRC, L.REGISTRY: REGISTRY_SRC, B.POOL_PATH: POOL,
                          B.POOL_PATH + ".ots": receipt(sha(POOL))})
        self.rows = {n: sha(b) for n, b in CODE.items()}
        self.approvals = copy.deepcopy(APPROVALS)
        self.approvals.update(model_files_words=YES, caller_root={"covers": ["sample"], "words": YES})
        self.pinned = {"PRESPEC.md": PLAN5, "PRESPEC.md.ots": receipt(sha(PLAN5))}
        self.selection, self.pins = selection(), json.loads((LANE / "pins.json").read_text(encoding="ascii"))
        self.pins["second_batch"] = dict.fromkeys(self.pins["second_batch"], "")      # join() fills it
        self.pins["pool"]["sha256"] = sha(POOL)
        self.pins["selection"]["path"] = SEL_PATH
        self.pins["j5_plan"].update(commit="b" * 40, sha256=sha(PLAN5))
        self.pins["screen_timing"].update(result_sha256="e" * 64, setup_s=300.0, pace_s=0.35, selected_pace_s=0.34)
        for k in L.GATE:
            if k != L.NOT_NEEDED_YET:
                self.pins["launch_gate"][k] = {"met": "yes", "date": "2026-12-26", "evidence": "commit abc"}
        self.select()
        self.freeze()
        self.at_commit = None                      # None: --commit holds what HEAD holds
        self.others = {B.E1B_PACKAGE_COMMIT: {L.E1B_LAUNCHER: E1B_SRC}}
        self.ignored, self.ancestor = True, True
        self.arn, self.account = "arn:aws:iam::%s:user/fr-launcher" % L.ACCOUNT, L.ACCOUNT
        self.quota = {R1: 8.0, R2: 8.0}
        self.role = [{"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
                      "Resource": "arn:aws:s3:::%s/e1/*" % L.BUCKET}]
        self.instances, self.s3, self.trail = [], {}, []
        self.capacity = {}                         # subnet -> the capacity code it answers
        self.on_run = None                         # called with the new instance; may raise
        self.ami_state, self.dry_code, self.ls_fails = "available", "DryRunOperation", False

    def select(self, data=None):
        """The selection at HEAD, its receipt and its pin, consistent with each other."""
        data = json.dumps(self.selection).encode("ascii") if data is None else data
        self.head[SEL_PATH], self.head[SEL_PATH + ".ots"] = data, receipt(sha(data))
        self.pins["selection"]["sha256"] = self.pins["screen_timing"]["selection_sha256"] = sha(data)
        self.pin()

    def join(self, n1=12, n2=9):
        """A selection over two screen batches, with the second pool, the first batch's own record, their receipts and
        the second_batch cell."""
        self.first, self.selection = joined(n1, n2)
        self.first_batch()
        self.select()

    def first_batch(self):
        """The first batch's own record at HEAD, consistent with its receipt and pin. And the second pool."""
        first = json.dumps(self.first).encode("ascii")
        self.head.update({B.POOL_B2_PATH: POOL_B2, B.POOL_B2_PATH + ".ots": receipt(sha(POOL_B2)),
                          FIRST_PATH: first, FIRST_PATH + ".ots": receipt(sha(first))})
        self.pins["second_batch"].update(
            pool_path=B.POOL_B2_PATH, pool_sha256=sha(POOL_B2), first_selection_path=FIRST_PATH,
            first_selection_sha256=sha(first), result_sha256="8" * 64)

    def pin(self):
        self.head[L.PINS_PATH] = (json.dumps(self.pins, indent=1) + "\n").encode("ascii")

    def approve(self):
        self.head[L.APPROVALS_PATH] = (json.dumps(self.approvals, indent=1) + "\n").encode("ascii")

    def freeze(self, text=None, **kw):
        """PRESPEC.md, its binding, its receipt and approvals.json at HEAD, consistent with each other."""
        text = plan_text(self.rows, **kw) if text is None else text
        data = text.encode("ascii")
        self.head[L.PRESPEC_PATH] = data
        self.head[L.PRESPEC_SHA_PATH] = ("# bound at the freeze\n%s  PRESPEC.md  2026-12-27T00:00:00Z\n"
                                         % sha(data)).encode("ascii")
        self.head[L.PRESPEC_RECEIPT] = receipt(sha(data))
        self.approve()

    def checkout(self, **over):
        """The working tree: HEAD's files, with over's paths (key: file name) changed, or removed when None. And the
        pinned folder."""
        want = {self.root / path: over.get(path.rsplit("/", 1)[1].replace(".", "_"), data)
                for path, data in self.head.items()}
        want.update({L.PINNED_DIR / name: self.pinned.get(name) for name in ("PRESPEC.md", "PRESPEC.md.ots")})
        for f, data in want.items():
            if self.disk.get(f) == data:
                continue                           # as it already is, so the suite writes less
            f.parent.mkdir(parents=True, exist_ok=True)
            if data is None:
                f.unlink(missing_ok=True)
            else:
                f.write_bytes(data)
            self.disk[f] = data

    # -- one process call
    def proc(self, argv):
        self.events.append(list(argv))
        rc, out, err = self.git(argv[4:]) if argv[0] == "git" else self.aws(argv)
        return subprocess.CompletedProcess(argv, rc, out, err)

    def git(self, a):
        assert self.events[-1][:4] == ["git", "--no-optional-locks", "-C", str(self.root)]
        if a[0] == "rev-parse":
            return (0, (SHA + "\n").encode(), b"") if a[-1] in (SHA + "^{commit}", "abc^{commit}") else (1, b"", b"")
        if a[0] == "merge-base":
            assert a[1:] == ["--is-ancestor", SHA, "HEAD"]
            return (0 if self.ancestor else 1), b"", b""
        if a[:2] == ["cat-file", "blob"]:
            rev, path = a[2].split(":", 1)
            here = self.head if self.at_commit is None else self.at_commit
            files = dict(self.others, HEAD=self.head, **{SHA: here}).get(rev, {})
            return (0, files[path], b"") if path in files else (128, b"", b"fatal: no such path")
        if a[0] == "ls-tree":
            files = self.head if self.at_commit is None else self.at_commit
            return 0, "".join(p + "\n" for p in files if p.startswith(a[-1])).encode(), b""
        if a[0] == "check-ignore":
            assert a[1] == "-q" and a[2].startswith("runs/j5/sample/")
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
            return (0 if got else 1), "".join("2026-12-28 12:00:00  9 %s\n" % k.rsplit("/", 1)[1]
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
                   "tag:Project": "project", "tag:Stage": "stage"}[name]
            pats = [re.compile(v.replace("*", ".*")) for v in values.split(",")]
            got = [i for i in got if any(p.fullmatch(i[key]) for p in pats)]
        rows = [dict({"InstanceId": i["id"], "State": {"Name": i["state"]}, "LaunchTime": i["launch"],
                      "ImageId": L.REGIONS[region]["ami"], "StateTransitionReason": i.get("reason", ""),
                      "CpuOptions": {"CoreCount": i.get("cores", 2), "ThreadsPerCore": 2}},
                     **({"InstanceLifecycle": "spot"} if i.get("spot") else {})) for i in got]
        return self.ok({"Reservations": [{"Instances": [r]} for r in rows]})

    def add(self, region=R1, iid=IID, state="running", token="t", type="g6e.xlarge", project="other", stage="x",
            **kw):
        i = dict(region=region, id=iid, state=state, token=token, type=type, project=project, stage=stage,
                 launch=L._utc(self.now), **kw)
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
        i = self.add(region, state="pending", token=spec["ClientToken"], project=tags["Project"],
                     stage=tags["Stage"])
        if self.on_run:
            self.on_run(i)
        return self.ok({"Instances": [{"InstanceId": i["id"]}]})

    # -- what happened
    def aws_calls(self):
        return [e for e in self.events if e[0] == "AWS-CLI"]

    def runs(self):
        return [e for e in self.events if e[0] == "RUN"]

    def uploads(self):
        return [e for e in self.aws_calls() if e[1:3] == ["s3", "cp"] and e[4].startswith("s3://")]


def fake_bake(commit, out_dir, tasks, pool_sha256, selection_sha256, pool_b2_sha256):
    assert commit == SHA and 10 <= len(tasks) <= 20
    d = Path(out_dir) / B.RUN_ID
    d.mkdir(parents=True)
    (d / "job.py").write_bytes(b"# the baked job\n")
    (d / "job.py.lock").write_bytes(b"# the lock\n")
    return d / "job.py", {"run_id": B.RUN_ID, "stage": B.STAGE, "git_commit": commit,
                          "package_commit": B.E1B_PACKAGE_COMMIT, "package_sha256": "1" * 64,
                          "template_sha256": "2" * 64, "lock_sha256": "3" * 64, "gate_sha256": "4" * 64,
                          "pool_sha256": pool_sha256, "pool_b2_sha256": pool_b2_sha256,
                          "selection_sha256": selection_sha256,
                          "job_sha256": sha(b"# the baked job\n")}


@pytest.fixture(autouse=True)
def world(tmp_path, monkeypatch, nothing_outside):
    root = tmp_path / "repo"
    runs = root / "runs" / "j5" / "sample"
    w = World(root)
    for name, value in (("ROOT", root), ("RUNS_DIR", runs), ("LAUNCHES", runs / "launches.json"),
                        ("SUBMITS", runs / "submits.json"), ("INSTANCE_HOURS", runs / "instance_hours.json"),
                        ("HOURS_SOURCE", runs / "instance_hours_source.json"), ("LOCK", runs / "launch.lock"),
                        ("PINNED_DIR", root / "runs" / "j5" / "pinned"), ("_proc", w.proc), ("_now", lambda: w.now),
                        ("_sleep", lambda s: None), ("aws_exe", lambda: "AWS-CLI")):
        monkeypatch.setattr(L, name, value)
    monkeypatch.setattr(B, "bake", fake_bake)
    for k in L.CREDENTIAL_ENV + ("AWS_PROFILE",):
        monkeypatch.delenv(k, raising=False)
    w.checkout()
    return w


@pytest.fixture
def cli(capsys):
    """Run main(argv) -> (exit code or refusal text, printed text). No output may hold the bucket, the account id, a
    completion or a score."""
    def go(*argv):
        try:
            code = L.main(list(argv))
        except SystemExit as e:
            code = e.code
        got = capsys.readouterr()
        out = got.out + got.err
        for bad in (L.BUCKET, L.ACCOUNT, SECRET, DIGITS):
            assert bad not in out and bad not in str(code), "printed a value that must stay private"
        return code, out
    return go


DRY = ("--commit=" + SHA,)
SUBMIT = ("--commit=" + SHA, "--submit")


def records():
    return json.loads(L.LAUNCHES.read_text(encoding="ascii"))


def submits():
    return json.loads(L.SUBMITS.read_text(encoding="ascii"))


def files_here():
    return {p.relative_to(L.RUNS_DIR).as_posix() for p in L.RUNS_DIR.rglob("*") if p.is_file()}


def instance_files(w, rc=0, step=1999, result=None):
    """What the instance leaves in S3 for one ended run. result False: none was uploaded."""
    files = {"job.log": ("log " + SECRET).encode(), "boot.log": b"boot"}
    if result is not False:
        files["result.json"] = result or json.dumps({"text": SECRET, "j05": float("0." + DIGITS)}).encode()
    files["MANIFEST.sha256"] = "".join("%s  %s\n" % (sha(b), n) for n, b in sorted(files.items())).encode()
    files["status.json"] = json.dumps({"run_id": L.RUN_ID, "step": step, "rc": rc, "ts": "2026-12-28T15:00:00Z",
                                       "more": SECRET}).encode()
    for n, b in files.items():
        w.s3["%s/%s" % (L.S3_KEY, n)] = b


def end(w, hours=3.0, state="terminated"):
    w.now = w.now + timedelta(hours=hours)
    w.instances[-1].update(state=state, reason="User initiated (%s GMT)" % w.now.strftime("%Y-%m-%d %H:%M:%S"))


# ------------------------------------------------------------------------------------------
# nothing real is reachable, and what's copied is the reviewed text
def test_a_real_process_is_blocked():
    for argv in (["aws", "--version"], [shutil.which("aws") or "aws", "sts", "get-caller-identity"],
                 ["git", "status"]):
        with pytest.raises(Blocked):
            REAL_PROC(argv)
    with pytest.raises(Blocked):
        os.system("aws --version")


def test_the_launcher_starts_processes_in_one_place_only(world):
    tree = ast.parse((LANE / "launch_j5_sample.py").read_text(encoding="ascii"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
             and (n.value.id == "subprocess" and n.attr != "TimeoutExpired"
                  or n.value.id == "os" and re.match(r"system|popen|exec|spawn|startfile", n.attr))]
    proc = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_proc")
    assert [c.attr for c in calls] == ["run"] and calls[0] in list(ast.walk(proc))
    B._proc(["git", "--no-optional-locks", "-C", str(world.root), "check-ignore", "-q", "runs/j5/sample/x"])
    assert world.events[-1][4] == "check-ignore"             # the bake's git reads come through here too


def test_the_copied_functions_are_the_screen_launchers():
    text = SCREEN.read_bytes().replace(b"\r\n", b"\n") if SCREEN.is_file() else b""
    if sha(text) != SCREEN_SHA256:
        pytest.skip("the screen's launcher isn't the file these functions were copied from")

    def parts(source):
        out = {}
        for n in ast.parse(source).body:
            if isinstance(n, ast.FunctionDef):
                out[n.name] = ast.dump(n)
            elif isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
                out[n.targets[0].id] = ast.dump(n.value)
        return out
    screen, mine = parts(text), parts((LANE / "launch_j5_sample.py").read_bytes())
    for name in COPIED:
        assert mine[name] == screen[name], name


COPIED = """e1b_literal BUCKET ACCOUNT BUCKET_REGION PROFILE REGIONS REGION_ORDER CAPACITY_CODES _ARN _ACCT
_KEYID redact say refuse _utc _parse_utc _age_h _sha _lf write_json resolve blob tree_files git_ignores
worktree same_as_commit caller_profile env_problem caller_problem check_caller _text aws s3 error_code s3_uri s3_names
OTS_MAGIC OTS_ATTESTATIONS OTS_UNARY OTS_BINARY ots_problem receipt_problem _DRAFT draft_problem bound_prespec_sha
section table code_table approvals_row _NOT_YET _QUOTED dates_in words_problem _cell load_launches client_token tokens
save_record acquire_lock lock_text lock_is_bare run_instances _instances quota_room policy_allows
launch_one terminate_cmd trail_starts parse_status started_record read_manifest allow_root""".split()


# ------------------------------------------------------------------------------------------
# --plan and the numbers
def test_plan_contacts_nothing(world, cli, monkeypatch):
    monkeypatch.setattr(B, "bake", lambda *a: pytest.fail("--plan baked"))
    code, out = cli("--plan")
    assert code == 0 and world.events == [] and not L.RUNS_DIR.exists()
    for want in ("j5sample_sample", "32,000 completions", "seeds 1500 to 1599", EXPECTED,
                 "2.41 h, USD 4.52, in J5's plan",
                 "11.75 h, USD 22.0561", "ceiling of USD 22.29", "10 files, 3,098,972,223 bytes",
                 "10 files, 999,604,126 bytes", "660 + 30 = 690 min", "watchdog 45 min"):
        assert want in out, want
    code, out = cli("--plan", "--show-userdata")
    assert code == 0 and "shutdown -h +690" in out and world.events == []


def test_the_worst_case_is_under_the_ceiling():
    assert L.WORST_H == (660 + 30 + 15) / 60 == 11.75
    assert L.ALL_IN_USD_H == pytest.approx(1.877111, abs=1e-6)
    assert round(L.WORST_USD, 2) == 22.06 and round(L.WORST_H * L.LIST_USD_H, 2) == 21.87
    assert L.WORST_USD <= L.CEILING_USD == 22.29 and round(L.PLAN_H * L.ALL_IN_USD_H, 2) == 4.52
    assert 0 < L.EXPECTED_H * 60 < L.FIT_LIMIT_MIN and L.EXPECTED_H == round(L.EXPECTED_H, 2)
    assert SJ.PACE_LIMIT_S < L.PER_RUN_MIN * 60 and L.FIT_LIMIT_MIN == 594


def test_the_price_and_timers_are_e1bs():
    reg = REGISTRY_SRC.decode("utf-8")
    assert re.search(r"g6e\.xlarge.{0,40}1\.861", reg, re.S)
    text = E1B_SRC.decode("utf-8")
    for name in ("KILL_AFTER_S", "STALL_MIN", "BACKSTOP_PAD_MIN", "BOOT_SLACK_MIN", "VOLUME_GB"):
        assert L.e1b_literal(name, text) == getattr(L, name), name


def test_the_plan_files_section_7_row_reads():
    row = L.approvals_row(PLAN_FILE.read_text(encoding="ascii"))
    assert row and L.RUN_ID in row["runs"]
    assert row["ceiling"] == (L.WORST_H, L.CEILING_USD) and row["expected"] == (
        L.EXPECTED_H, round(L.EXPECTED_H * L.ALL_IN_USD_H, 2))


def test_this_plan_passes_once_it_is_frozen_as_its_first_paragraph_says(world, cli):
    """The plan's own text: without its status paragraph and with the freeze cells filled, every check passes. As it
    stands, or with one cell left, none does."""
    text = PLAN_FILE.read_text(encoding="ascii")
    world.freeze(text)
    world.checkout()
    if PLAN_FILE.name == "PRESPEC_DRAFT.md":
        code, out = cli(*DRY)
        assert code == 1 and "still a draft (line 3)" in out and "gives no SHA-256 for sample_job.py" in out
        text = "\n\n".join(p for p in text.split("\n\n") if not p.startswith("DRAFT, "))
        for name, h in world.rows.items():
            assert text.count("| %s | filled at freeze |" % name) == 1, name
            text = text.replace("| %s | filled at freeze |" % name, "| %s | %s |" % (name, h))
        world.freeze(text)
        world.checkout()
        assert "still a draft" in cli(*DRY)[1]                                    # 2.11's cells are open
        text = text.replace("| filled at freeze |", "| 2026-12-27: a stand-in |")
        world.freeze(text)
        world.checkout()
    code, out = cli(*DRY)
    assert code == 0 and "Every check passes" in out


def test_the_two_json_files_as_written_refuse(world, cli):
    """Nothing launches from this folder until the main session fills the pins and the author's words are in."""
    world.approvals = copy.deepcopy(APPROVALS)
    world.head[L.PINS_PATH] = (LANE / "pins.json").read_bytes()
    world.approve()
    world.checkout()
    code, out = cli(*DRY, "--allow-root")
    assert "model_files_words" not in out and "caller_root" not in out           # both hold the author's words
    world.approvals.update(model_files_words="", caller_root=dict(APPROVALS["caller_root"], covers=[]))
    world.approve()
    world.checkout()
    code, out = cli(*DRY, "--allow-root")
    assert "model_files_words, the author's yes to the two downloads: the approval is empty" in out
    assert "caller_root cell doesn't cover sample" in out
    pins = json.loads((LANE / "pins.json").read_text(encoding="ascii"))
    if not pins["pool"]["sha256"]:
        for want in ("pool.sha256 is empty", "selection.path is empty", "selection.sha256 is empty",
                     "j5_plan.commit is empty", "j5_plan.sha256 is empty", "screen_timing.setup_s is empty",
                     "screen_timing.selection_sha256 is empty", "screen_timing.selected_pace_s is empty",
                     "launch gate, c24_read", "nothing was baked"):
            assert want in out, want
        assert "second_batch" not in out                     # empty, it says that the selection is one batch's
    assert code == 1 and world.aws_calls() == []


# ------------------------------------------------------------------------------------------
# arguments
@pytest.mark.parametrize("argv", [
    [], ["--submit"], ["--commit="], ["--commit"], ["--commit", "--submit"], ["--plan", "--commit=abc"],
    ["--status", "--submit"], ["--force"], ["--plan=1"], ["--collect", "--region=" + R1], ["--fit"],
    ["--commit=abc", "--region=mars"], ["--commit=abc", "--commit=abc"], ["--status", "--pinned=x"],
    ["--fit=x"], ["--fit=x", "--fit-b2=y"], ["--fit-b2=x"], ["--commit=abc", "--fit-b2=x"],
    ["--fit=x", "--commit=abc"], ["sample", "--commit=abc"], ["--selection=x"], ["--fit=x", "--selection"],
    ["--plan", "--selection=x"], ["--commit=abc", "--selection=x"], ["--fit=x", "--selection=y", "--plan"]])
def test_bad_arguments_are_refused(world, cli, argv):
    code, _ = cli(*argv)
    assert isinstance(code, str) and world.events == [] and not L.LOCK.exists()


def test_a_value_can_follow_its_option():
    assert L.parse_args(["--commit", "abc", "--submit"]) == ("--submit", {"--commit": "abc", "--submit": True})
    assert L.parse_args(["--commit=abc", "--pinned", "d"]) == ("--dry-run", {"--commit": "abc", "--pinned": "d"})


# ------------------------------------------------------------------------------------------
# the dry run
def test_dry_run_passes_and_changes_nothing(world, cli):
    code, out = cli(*DRY)
    assert code == 0 and "Every check passes" in out and "REFUSE" not in out
    assert world.uploads() == [] and world.runs() == [] and not L.RUNS_DIR.exists()
    assert out.count("room for 4 more") == 2 and "caller: iam" in out
    assert "baseline_learns: not known yet; the trial measures it" in out and "fit check: 20 tasks, " in out


def test_all_the_reasons_come_at_once(world, cli):
    for p in (L.PRESPEC_PATH, L.PRESPEC_SHA_PATH, L.PRESPEC_RECEIPT, B.POOL_PATH, SEL_PATH, L.APPROVALS_PATH):
        del world.head[p]
    code, out = cli(*DRY)
    assert code == 1 and world.aws_calls() == []
    for want in ("PRESPEC.md isn't committed at HEAD", "j5_task_pool/j5_tasks.py isn't committed",
                 "selection.json isn't committed", "approvals.json isn't committed", "AWS checks not run"):
        assert want in out, want


def test_another_pinned_folder(world, cli, tmp_path):
    assert "isn't in the pinned folder" in cli(*DRY, "--pinned", str(tmp_path / "no"))[1]
    shutil.copytree(L.PINNED_DIR, tmp_path / "other")
    shutil.rmtree(L.PINNED_DIR)
    assert cli(*DRY, "--pinned=" + str(tmp_path / "other"))[0] == 0


# ------------------------------------------------------------------------------------------
# refusals that need no AWS call: (name, change the world, words the refusal holds)
def _text(w, f):
    w.freeze(f(plan_text(w.rows)))


def _appr(f):
    return lambda w, mp: (f(w.approvals), w.approve())


def _drop(path):
    return lambda w, mp: w.head.pop(path)


def _set(path, data):
    return lambda w, mp: w.head.__setitem__(path, data)


def _at_commit(path, data):
    def f(w, mp):
        w.at_commit = dict(w.head)
        w.at_commit[path] = data
    return f


def _pin(cell, **over):
    return lambda w, mp: (w.pins[cell].update(over), w.pin())


def _sel(**over):
    return lambda w, mp: (w.selection.update(over), w.select())


def _pinned(name, data):
    return lambda w, mp: w.pinned.pop(name) if data is None else w.pinned.__setitem__(name, data)


def _plan5(data):
    """Another J5 plan, consistently pinned and stamped."""
    return lambda w, mp: (w.pinned.update({"PRESPEC.md": data, "PRESPEC.md.ots": receipt(sha(data))}),
                          w.pins["j5_plan"].update(sha256=sha(data)), w.pin())


def _gate(fact, **over):
    return lambda w, mp: (w.pins["launch_gate"][fact].update(over), w.pin())


def _join(change=None, n1=12, n2=9):
    """Two batches, and then change(world) on the first batch's record, the joined one or the pins."""
    def f(w, mp):
        w.join(n1, n2)
        if change:
            change(w)
            w.pin()
    return f


def _first(**over):
    """The first batch's own record changed, with the joined record and every pin after it."""
    def f(w):
        w.first.update(over)
        w.first_batch()
        w.selection["first_selection_sha256"] = w.pins["second_batch"]["first_selection_sha256"]
        w.select()
    return _join(f)


def _joined(**over):
    return _join(lambda w: (w.selection.update(over), w.select()))


def _second(**over):
    return _join(lambda w: (w.selection["second"].update(over), w.select()))


def _b2(**over):
    return _join(lambda w: w.pins["second_batch"].update(over))


def _short(n, words="", covers=(18, 19)):
    """A selection of n tasks, and these words and numbers of tasks in the cell that declines a second batch."""
    return lambda w, mp: (setattr(w, "selection", selection(n)), w.select(), w.approvals.update(
        second_batch_declined={"covers": list(covers), "words": words}), w.approve())


def _old_cell(w, mp):
    """The words alone, as the cell was before it named the numbers they cover."""
    _short(19)(w, mp)
    w.approvals.update(second_batch_declined=NO_SECOND)
    w.approve()


JOB = L.LANE + "/sample_job.py"
CEIL = dict(ceiling="11.75 h, USD 22.30")
LOCAL_REFUSALS = [
    # 1 to 3: the commit, this folder's plan, its code table
    ("not_an_ancestor", lambda w, mp: setattr(w, "ancestor", False), "isn't HEAD or an ancestor of it"),
    ("no_prespec", _drop(L.PRESPEC_PATH), "PRESPEC.md isn't committed at HEAD"),
    ("draft_line", lambda w, mp: _text(w, lambda t: "DRAFT, 2026-12-22.\n" + t), "still a draft (line 1)"),
    ("draft_heading", lambda w, mp: _text(w, lambda t: t.replace("and 3\n", "and 3, DRAFT\n", 1)), "still a draft"),
    ("freeze_cell_open", lambda w, mp: _text(w, lambda t: t + "\n| pool | filled at freeze |\n"), "still a draft"),
    ("no_binding", _drop(L.PRESPEC_SHA_PATH), "PRESPEC.sha256 isn't committed"),
    ("binding_unreadable", _set(L.PRESPEC_SHA_PATH, b"# none\n"), "holds no single"),
    ("binding_off", _set(L.PRESPEC_SHA_PATH, b"a" * 64 + b"  PRESPEC.md  x\n"), "PRESPEC.sha256 binds aaaaaaaaaaaa"),
    ("no_receipt", _drop(L.PRESPEC_RECEIPT), "PRESPEC.md.ots isn't committed"),
    ("receipt_of_another", _set(L.PRESPEC_RECEIPT, receipt("b" * 64)), "PRESPEC.md.ots stamps another file digest"),
    ("other_plan_at_commit", _at_commit(L.PRESPEC_PATH, b"older\n"), "PRESPEC.md at --commit isn't the one at HEAD"),
    ("no_table", lambda w, mp: _text(w, lambda t: t.replace("### 2.10 Code", "### 2.9 Code")), "2.10 holds no table"),
    ("no_job_row", lambda w, mp: (w.rows.pop("sample_job.py"), w.freeze()), "no row for sample_job.py"),
    ("no_export_row", lambda w, mp: (w.rows.pop("export_stage3.py"), w.freeze()), "no row for export_stage3.py"),
    ("no_test_row", lambda w, mp: (w.rows.pop("tests/test_sample_job.py"), w.freeze()), "no row for tests/test_sam"),
    ("row_not_filled", lambda w, mp: (w.rows.update({"sample_job.py": "filled at freeze"}), w.freeze()),
     "gives no SHA-256 for sample_job.py"),
    ("job_off_at_commit", _at_commit(JOB, b"other\n"), "sample_job.py at --commit has LF SHA-256"),
    ("file_not_committed", lambda w, mp: (w.rows.update({"gone.py": "a" * 64}), w.freeze()),
     "gone.py isn't committed at --commit"),
    # 4: pins.json
    ("no_pins", _drop(L.PINS_PATH), "pins.json isn't committed"),
    ("pins_unreadable", _set(L.PINS_PATH, b"{"), "pins.json at HEAD isn't a JSON object"),
    ("pins_schema", lambda w, mp: (w.pins.update(schema="j5.pins/2"), w.pin()), "isn't a j5.pins/1 file"),
    ("pins_key_gone", lambda w, mp: (w.pins["pool"].pop("sha256"), w.pin()), "pool cell doesn't have the keys"),
    ("pins_fact_gone", lambda w, mp: (w.pins["launch_gate"].pop("c24_read"), w.pin()), "launch_gate cell doesn't"),
    ("pin_pool_empty", _pin("pool", sha256=""), "pool.sha256 is empty"),
    ("pin_pool_path", _pin("pool", path="experiments/other.py"), "pool.path isn't experiments/j5_task_pool"),
    ("pin_selection_empty", _pin("selection", sha256=""), "selection.sha256 is empty"),
    ("pin_selection_path", _pin("selection", path="../x.json"), "selection.path isn't a JSON file under"),
    ("pin_plan_commit", _pin("j5_plan", commit=""), "j5_plan.commit is empty"),
    ("pin_plan_short", _pin("j5_plan", sha256="ab"), "j5_plan.sha256 isn't 64 hex digits"),
    ("pin_setup_empty", _pin("screen_timing", setup_s=None), "screen_timing.setup_s is empty"),
    ("pin_pace_text", _pin("screen_timing", pace_s="0.2"), "screen_timing.pace_s isn't a time"),
    ("pin_pace_zero", _pin("screen_timing", pace_s=0), "screen_timing.pace_s isn't a time"),
    ("pin_old_timing", lambda w, mp: (w.pins["screen_timing"].update(gen_s=0.2, score_s=0.2), w.pin()),
     "screen_timing cell doesn't have the keys result_sha256, selection_sha256, setup_s, pace_s, selected_pace_s"),
    ("pin_timing_hash", _pin("screen_timing", result_sha256=""), "screen_timing.result_sha256 is empty"),
    ("pin_own_pace_empty", _pin("screen_timing", selected_pace_s=None), "screen_timing.selected_pace_s is empty"),
    ("pin_timing_of_another", _pin("screen_timing", selection_sha256="9" * 64),
     "screen_timing was worked out for another selection"),
    ("pin_b2_half", _pin("second_batch", pool_sha256="9" * 64), "second_batch.first_selection_sha256 is empty"),
    ("pin_b2_one_path", _pin("second_batch", pool_path=B.POOL_B2_PATH), "second_batch.pool_sha256 is empty"),
    # 5: the pool
    ("no_pool", _drop(B.POOL_PATH), "the pool experiments/j5_task_pool/j5_tasks.py isn't committed"),
    ("pool_off", _set(B.POOL_PATH, b"other\n"), "j5_tasks.py at --commit has SHA-256"),
    ("no_pool_receipt", _drop(B.POOL_PATH + ".ots"), "j5_tasks.py.ots isn't committed"),
    ("pool_receipt_off", _set(B.POOL_PATH + ".ots", receipt("b" * 64)), "j5_tasks.py.ots stamps another"),
    # 6: the selection
    ("no_selection", _drop(SEL_PATH), "the selection experiments/j5_screen/selection.json isn't committed"),
    ("selection_off", _set(SEL_PATH, b"{}"), "the selection at HEAD has LF SHA-256"),
    ("no_selection_receipt", _drop(SEL_PATH + ".ots"), "selection.json.ots isn't committed"),
    ("selection_receipt_off", _set(SEL_PATH + ".ots", receipt("b" * 64)), "selection.json.ots stamps another"),
    ("selection_not_json", lambda w, mp: w.select(b"x"), "isn't a j5_selection record"),
    ("selection_kind", _sel(kind="j5_screen"), "isn't a j5_selection record"),
    ("selection_batch", _sel(batch=2), "isn't a j5_selection record of batch 1"),
    ("selection_combined", _sel(kind="j5_selection_combined"),
     "joins two screen batches, and pins.json's second_batch cell is empty"),
    ("selection_unchecked", _sel(candidates_checked_against_pool_file=False), "no true candidates_checked"),
    ("selection_template", _sel(template_checked=None), "no true template_checked"),
    ("selection_seed", _sel(order_seed_is_proposed_rule="yes"), "no true order_seed_is_proposed_rule"),
    ("selection_pool", _sel(pool_sha256="9" * 64), "made from another pool"),
    ("selection_screen", _sel(screen_sha256="9" * 64), "made from another screen result"),
    ("selection_walk", lambda w, mp: (w.selection["eligible_walk"].reverse(), w.select()), "eligible_walk isn't"),
    ("selection_primaries", lambda w, mp: (w.selection["primaries"].pop(3), w.select()), "primaries aren't"),
    ("selection_9_tasks", lambda w, mp: (setattr(w, "selection", selection(9)), w.select()), "has 9 tasks"),
    ("selection_broken", _sel(candidates=[]), "don't read"),
    ("selection_19", _short(19), "fewer than 20 eligible (19): J5's plan needs the second batch first"),
    ("selection_18", _short(18), "has to cover 18, with the author's dated words, and it is empty"),
    ("selection_17", _short(17, NO_SECOND), "fewer than 20 eligible (17): J5's plan needs the second batch first"),
    ("selection_12", _short(12, NO_SECOND), "cover 12, with the author's dated words, and it doesn't cover 12"),
    ("selection_10", _short(10, NO_SECOND), "and it doesn't cover 10"),
    ("selection_19_true", _short(19, NO_SECOND, (True, "19", 19.0)), "and it doesn't cover 19"),
    ("selection_19_old_cell", _old_cell, "and it doesn't cover 19"),
    ("selection_19_no_cell", lambda w, mp: (_short(19)(w, mp), w.approvals.pop("second_batch_declined"), w.approve()),
     "and it doesn't cover 19"),
    ("selection_19_pending", _short(19, "2026-12-27 pending"), "the author's dated words, and it says 'pending'"),
    ("selection_19_hidden", lambda w, mp: (_short(19, NO_SECOND)(w, mp), _sel(second_batch_needed=False)(w, mp)),
     "short_by and second_batch_needed don't fit 19 tasks"),
    ("selection_19_no_gap", lambda w, mp: (_short(19, NO_SECOND)(w, mp), _sel(short_by=0)(w, mp)),
     "short_by and second_batch_needed don't fit 19 tasks"),
    ("selection_20_short", _sel(second_batch_needed=True), "second_batch_needed don't fit 20 tasks"),
    ("selection_no_word", lambda w, mp: (w.selection.pop("short_by"), w.select()), "don't fit 20 tasks"),
    ("not_trainable", lambda w, mp: mp.setattr(L, "TRAINABLE", (18, 19)),
     "the selection has 20 tasks, and J5's training folder holds no run list for that number"),
    # 6, over two screen batches
    ("b2_not_joined", _join(lambda w: (setattr(w, "selection", selection()), w.select())),
     "second_batch cell is filled, and the selection doesn't join two batches"),
    ("b2_pool_path", _b2(pool_path=B.POOL_PATH), "second_batch.pool_path isn't experiments/j5_task_pool_b2"),
    ("b2_result_empty", _b2(result_sha256=""), "second_batch.result_sha256 is empty"),
    ("b2_first_path", _b2(first_selection_path="/x.json"), "second_batch.first_selection_path isn't a JSON file"),
    ("b2_no_pool", _join(lambda w: w.head.pop(B.POOL_B2_PATH)), "the pool experiments/j5_task_pool_b2/j5_tasks_b2.py"
     " isn't committed"),
    ("b2_pool_off", _join(lambda w: w.head.update({B.POOL_B2_PATH: b"x\n"})), "j5_tasks_b2.py at --commit has SHA"),
    ("b2_no_pool_ots", _join(lambda w: w.head.pop(B.POOL_B2_PATH + ".ots")), "j5_tasks_b2.py.ots isn't committed"),
    ("b2_no_first", _join(lambda w: w.head.pop(FIRST_PATH)), "the first batch's record experiments/j5_screen/first"
     ".json isn't committed"),
    ("b2_first_off", _join(lambda w: w.head.update({FIRST_PATH: b"{}"})), "the first batch's record at HEAD has LF"),
    ("b2_no_first_receipt", _join(lambda w: w.head.pop(FIRST_PATH + ".ots")), "first.json.ots isn't committed"),
    ("b2_other_first", _joined(first_selection_sha256="9" * 64), "joins another first batch's record"),
    ("b2_pools", _joined(pools=[sha(POOL_B2), sha(POOL)]), "doesn't name the two pinned pools"),
    ("b2_walk", _joined(eligible_walk=joined()[1]["eligible_walk"][::-1]), "eligible_walk isn't the first batch's"),
    ("b2_primaries", _joined(primaries=joined()[1]["primaries"][::-1]), "primaries aren't the first 20"),
    ("b2_no_primaries", _joined(primaries=None), "has no list of primaries"),
    ("b2_short_by", _joined(short_by=1), "don't fit 20 tasks"),
    ("b2_no_second", _joined(second=None), "the second batch's record isn't a j5_selection record of batch 2"),
    ("b2_second_batch", _second(batch=1), "the second batch's record isn't a j5_selection record of batch 2"),
    ("b2_second_pool", _second(pool_sha256=sha(POOL)), "the second batch's record was made from another pool"),
    ("b2_second_screen", _second(screen_sha256="e" * 64), "the second batch's record was made from another screen"),
    ("b2_second_unchecked", _second(template_checked=False), "the second batch's record has no true template"),
    ("b2_second_walk", _second(eligible_walk=["more_00"]), "the second batch's record's eligible_walk isn't"),
    ("b2_second_broken", _second(walk_order=None), "the second batch's record's walk, tasks and candidates don't"),
    ("b2_first_batch", _first(batch=2), "the first batch's record isn't a j5_selection record of batch 1"),
    ("b2_first_pool", _first(pool_sha256="9" * 64), "the first batch's record was made from another pool"),
    ("b2_first_screen", _first(screen_sha256="9" * 64), "the first batch's record was made from another screen"),
    ("b2_same_name", _join(lambda w: (w.selection["second"].update(
        walk_order=["cand_00"], candidates={"cand_00": {"eligible": False}}, eligible_walk=[]), w.select())),
     "a candidate is in both batches"),
    ("b2_not_needed", _join(n1=20, n2=3), "the first batch gave 20 eligible candidates, so J5 has no second one"),
    ("b2_9_tasks", _join(n1=5, n2=4), "the selection has 9 tasks, not 10 to 20"),
    # 7: J5's plan
    ("no_plan5", _pinned("PRESPEC.md", None), "J5's frozen PRESPEC.md isn't in the pinned folder"),
    ("plan5_off", _pinned("PRESPEC.md", b"other\n"), "J5's PRESPEC.md in the pinned folder has SHA-256"),
    ("plan5_cr", _pinned("PRESPEC.md", PLAN5.replace(b"\n", b"\r\n")), "has a CR in it"),
    ("plan5_draft", _plan5(b"# J5\n\nDRAFT, revision 6.\n"), "is still a draft"),
    ("no_plan5_receipt", _pinned("PRESPEC.md.ots", None), "PRESPEC.md.ots, isn't in the pinned folder"),
    ("plan5_receipt_off", _pinned("PRESPEC.md.ots", receipt("b" * 64)), "PRESPEC.md.ots, stamps another"),
    # 8: the launch gate
    ("c24_not_met", _gate("c24_read", met="no"), "launch gate, c24_read (C24 has been read.): met isn't"),
    ("plan_not_met", _gate("plan_frozen", met=""), "launch gate, plan_frozen"),
    ("scorer_not_met", _gate("scorer_valid", met=True), "launch gate, scorer_valid"),
    ("threshold_not_met", _gate("threshold_recipe", met="Yes"), "launch gate, threshold_recipe"),
    ("gate_no_date", _gate("c24_read", date=""), "date isn't a YYYY-MM-DD date"),
    ("gate_bad_date", _gate("c24_read", date="2026-13-01"), "date isn't a YYYY-MM-DD date"),
    ("gate_no_evidence", _gate("c24_read", evidence=" "), "evidence names nothing"),
    ("gate_pending", _gate("c24_read", evidence="pending the read"), "evidence says 'pending'"),
    # 10: the fit check
    ("too_slow", _pin("screen_timing", pace_s=1.0), "the fit check: at the screen's pace 20 tasks take"),
    ("own_pace_too_slow", _pin("screen_timing", selected_pace_s=0.99),
     "the fit check: at the screen's pace 20 tasks take 598.8 min, over 594 min"),
    # 17, 18: E1b's bytes
    ("bake_fails", lambda w, mp: mp.setattr(B, "bake", lambda *a: (_ for _ in ()).throw(RuntimeError("no lock"))),
     "the bake: RuntimeError: no lock"),
    ("bake_of_another_pool", lambda w, mp: mp.setattr(B, "bake", lambda *a: (
        fake_bake(*a)[0], dict(fake_bake(a[0], Path(a[1]) / "x", *a[2:])[1], pool_sha256="0" * 64))),
     "provenance doesn't match"),
    ("e1b_launcher_changed", lambda w, mp: w.others[B.E1B_PACKAGE_COMMIT].update({L.E1B_LAUNCHER: b"x"}),
     "isn't the file E1b launched with"),
    # 19, 20: the author's yes
    ("no_approvals", _drop(L.APPROVALS_PATH), "approvals.json isn't committed"),
    ("no_sample_cell", _appr(lambda a: a.pop("sample")), "has no sample cell"),
    ("two_runs", _appr(lambda a: a["sample"].update(runs=2)), "runs is 2, not 1"),
    ("runs_true", _appr(lambda a: a["sample"].update(runs=True)), "runs is True, not 1"),
    ("higher_usd", _appr(lambda a: a["sample"].update(usd=22.30)), "usd is 22.3, not 22.29"),
    ("no_usd", _appr(lambda a: a["sample"].update(usd=None)), "usd is None"),
    ("question", _appr(lambda a: a["sample"].update(question="May I?")), "question doesn't name USD 22.29"),
    ("no_words", _appr(lambda a: a["sample"].update(words="")), "the approval is empty"),
    ("no_date", _appr(lambda a: a["sample"].update(words='"yes"')), "no YYYY-MM-DD date"),
    ("no_quote", _appr(lambda a: a["sample"].update(words="2026-12-19 yes")), "no quoted words"),
    ("not_yet", _appr(lambda a: a["sample"].update(words='2026-12-19 "not yet"')), "says 'not'"),
    ("plan_words_differ", lambda w, mp: w.freeze(words='2026-12-20 "yes"'), "section 7's words aren't"),
    ("plan_ceiling_differs", lambda w, mp: w.freeze(**CEIL), "ceiling is 11.75 h and USD 22.30"),
    ("plan_run_differs", lambda w, mp: w.freeze(runs="other"), "doesn't name j5sample_sample"),
    ("plan_row_missing", lambda w, mp: _text(w, lambda t: t.replace("| sample |", "| x |")), "no single sample row"),
    ("model_bytes_off", _appr(lambda a: a["model_files"][1].update(bytes=1)), "model_files cell isn't"),
    ("judge_missing", _appr(lambda a: a["model_files"].pop()), "model_files cell isn't"),
    ("model_words_empty", _appr(lambda a: a.update(model_files_words="")), "model_files_words"),
    # 21, 22
    ("over_the_ceiling", lambda w, mp: mp.setattr(L, "WORST_USD", 22.30), "the timers allow USD 22.3000"),
    ("not_ignored", lambda w, mp: setattr(w, "ignored", False), "git doesn't ignore runs/j5/sample/"),
]


@pytest.mark.parametrize("change,words", [c[1:] for c in LOCAL_REFUSALS], ids=[c[0] for c in LOCAL_REFUSALS])
def test_refused_before_any_aws_call(world, cli, monkeypatch, change, words):
    change(world, monkeypatch)
    world.checkout()
    code, out = cli(*DRY)
    assert code == 1 and words in out and world.aws_calls() == []
    code, _ = cli(*SUBMIT)
    assert isinstance(code, str) and code.startswith("REFUSE: ") and words in code
    assert world.aws_calls() == [] and not L.LAUNCHES.exists() and not L.SUBMITS.exists() and not L.LOCK.exists()


@pytest.mark.parametrize("name", ["sample_job_py", "PRESPEC_md", "approvals_json", "pins_json", "j5_tasks_py",
                                  "selection_json", "launch_e1b_aws_py", "e1b_registry_py", "j5_tasks_b2_py",
                                  "first_json"])
def test_a_changed_working_tree_is_refused(world, cli, name):
    if name in ("j5_tasks_b2_py", "first_json"):
        world.join()
    world.checkout(**{name: b"edited\n"})
    code, _ = cli(*SUBMIT)
    assert re.search(r"%s in the working tree differs" % re.escape(re.sub(r"_(?=[a-z]+$)", ".", name)), code)
    assert world.aws_calls() == []


def test_an_extra_python_file_is_refused(world, cli):
    (world.root / L.LANE / "more.py").write_bytes(b"x = 1\n")
    assert "no row for more.py" in cli(*DRY)[1]


def test_crlf_in_the_working_tree_is_not_a_change(world, cli):
    world.checkout(sample_job_py=world.head[JOB].replace(b"\n", b"\r\n"))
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


@pytest.mark.parametrize("n,covers", [(18, (18, 19)), (19, (18, 19)), (20, ()), (48, ()), (10, (10,))])
def test_the_selections_tasks_are_baked_in_order(world, cli, monkeypatch, n, covers):
    """18 and 19 with the numbers the file covers now; 10, only if a later yes names it."""
    _short(n, NO_SECOND if n < 20 else "", covers)(world, None)
    world.checkout()
    got = []
    monkeypatch.setattr(B, "bake", lambda *a: (got.append(a[2]), fake_bake(*a))[1])
    assert cli(*DRY)[0] == 0
    want = [w for w in world.selection["walk_order"] if world.selection["candidates"][w]["eligible"]][:20]
    assert got == [want] and len(want) == min(n, 20)


@pytest.mark.parametrize("n1,n2", [(12, 9), (12, 8), (12, 0), (4, 6), (19, 24)])
def test_two_screen_batches_are_baked_from_both_pools(world, cli, monkeypatch, n1, n2):
    """The first batch's eligible candidates and then the second's, up to 20. J5's plan runs with the number that two
    batches give, so a shorter list needs no word of the author's here. The launch record names both pools."""
    world.join(n1, n2)
    world.checkout()
    got = []
    monkeypatch.setattr(B, "bake", lambda *a: (got.append(a[2:]), fake_bake(*a))[1])
    code, out = cli(*DRY)
    assert code == 0 and "the selection joins two screen batches" in out
    n = min(20, n1 + n2)
    assert "fit check: %d tasks, " % n in out
    want = world.first["eligible_walk"] + ["more_%02d" % k for k in range(24 - n2, 24)]
    assert got == [(want[:20], sha(POOL), world.pins["selection"]["sha256"], sha(POOL_B2))] and len(want[:20]) == n
    assert cli(*SUBMIT)[0] == 0 and records()[0]["pool_b2_sha256"] == sha(POOL_B2)


def test_one_batchs_launch_record_names_no_second_pool(world, cli):
    assert cli(*SUBMIT)[0] == 0
    rec = records()[0]
    assert "pool_b2_sha256" in rec and rec["pool_b2_sha256"] is None and rec["pool_sha256"] == sha(POOL)


def test_joined_is_what_the_screens_code_writes(monkeypatch):
    """The frozen eligibility.py joins these two records into the one that the tests above use."""
    if not ELIGIBILITY.is_file() or sha(ELIGIBILITY.read_bytes().replace(b"\r\n", b"\n")) != ELIGIBILITY_SHA256:
        pytest.skip("the screen's eligibility.py isn't the file the joined record was copied from")
    monkeypatch.syspath_prepend(str(ELIGIBILITY.parent))
    E = importlib.import_module("eligibility")
    for n1, n2 in ((12, 9), (12, 2), (4, 3)):
        first, both = joined(n1, n2)
        got = dict(E.combine(first, both["second"]), second=both["second"],
                   first_selection_sha256=both["first_selection_sha256"])
        assert got.pop("label") and got == both


def test_the_screens_committed_record_alone_and_with_a_second_batch(world):
    """The first batch's record at its commit gave 12 tasks. It reads as it is, and with a made-up second batch."""
    path = ROOT / "experiments" / "j5_selection" / "selection.json"
    if not path.is_file():
        pytest.skip("no committed selection here")
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    one = json.loads(raw)
    world.pins["pool"]["sha256"] = one["pool_sha256"]
    world.pins["screen_timing"]["result_sha256"] = one["screen_sha256"]
    assert L.read_selection(raw, world.pins) == ([], one["eligible_walk"]) and len(one["eligible_walk"]) == 12
    both = dict(joined(n2=9, first=one)[1], first_selection_sha256=sha(raw))
    world.pins["second_batch"].update(pool_sha256=sha(POOL_B2), first_selection_sha256=sha(raw),
                                      result_sha256="8" * 64)
    fail, tasks = L.read_selection(json.dumps(both).encode("ascii"), world.pins, raw)
    assert fail == [] and tasks == one["eligible_walk"] + ["more_%02d" % k for k in range(15, 23)]


@pytest.mark.parametrize("n1,n2", [(12, 9), (12, 2), (20, None), (12, None)])
def test_the_training_folder_reads_the_same_tasks(world, n1, n2):
    """Both folders read one committed record. Their own checks of it are separate code, so they're compared here."""
    path = ROOT / "experiments" / "j5_train" / "j5_runs.py"
    if not path.is_file():
        pytest.skip("no training folder here")
    spec = importlib.util.spec_from_file_location("the_training_folders_runs", path)
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    if n2 is None:
        world.selection, second = selection(n1), None
        world.select()
    else:
        world.join(n1, n2)
        one = world.head[FIRST_PATH]
        second = {"pool_sha256": sha(POOL_B2), "first": one, "first_sha256": sha(one)}
    data = world.head[SEL_PATH]
    fail, tasks = L.read_selection(data, world.pins, world.head.get(FIRST_PATH))
    assert fail == [] and len(tasks) == min(20, n1 + (n2 or 0))
    assert tasks == R.read_selection(data, sha(data), sha(POOL), second)["primaries"]


def test_the_task_counts_are_the_ones_the_training_folder_has_run_lists_for():
    """What this job samples is what gets trained on. So the numbers of tasks it takes are read out of the training
    launcher's file, which is never imported here."""
    path = ROOT / "experiments" / "j5_train" / "launch_j5_train.py"
    if not path.is_file():
        pytest.skip("no training folder here")
    lists = next(n.value for n in ast.parse(path.read_text(encoding="utf-8")).body
                 if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "LAYOUT_SHA256")
    assert L.TRAINABLE == tuple(sorted(k.value for k in lists.keys))
    assert min(L.TRAINABLE) >= SJ.MIN_TASKS and max(L.TRAINABLE) == SJ.MAX_TASKS


# ------------------------------------------------------------------------------------------
# the fit check
def test_the_fit_check_at_its_limit():
    cell = {"setup_s": 300.0, "pace_s": 0.4, "selected_pace_s": 0.1}
    # at 20 tasks: 594 min = (1080 + 32000 x pace x 1.1) / 60, so 7.85 s for a group of 8
    limit = (594 * 60 - 1080) / 32000 / 1.1
    assert round(8 * limit, 2) == 7.85
    assert L.projected_min(dict(cell, pace_s=limit), 20) == pytest.approx(594, abs=1e-9)
    assert L.fit_problem(dict(cell, pace_s=limit - 1e-6), 20) is None
    for slow in ("pace_s", "selected_pace_s"):               # the larger of the two counts, whichever it is
        assert "take 594.1 min, over 594 min" in L.fit_problem(dict(cell, **{slow: limit + 2e-4}), 20), slow
    assert L.projected_min(dict(cell, setup_s=2000.0), 10) == pytest.approx((2120 + 16000 * 0.44) / 60)
    assert L.projected_min(dict(cell, setup_s=960.0), 10) == L.projected_min(dict(cell, setup_s=1.0), 10)


def screen_result(times=((2.0, 0.5), (2.0, 1.0), (2.0, 1.5)), **over):
    """The parts of a screen result that hold times, with completions that hold text."""
    d = {"kind": "j5_screen", "timing": {"setup_s": 240.5},
         "groups": [{"candidate": "cand_%02d" % (2 * k), "gen_s": a, "score_s": b,
                     "completions": [{"text": SECRET}] * 8} for k, (a, b) in enumerate(times)]}
    d.update(over)
    return json.dumps(d).encode()


def picked(result, *k, **over):
    """A selection record of these candidates of screen_result()'s, as far as --fit reads one."""
    return json.dumps(dict({"kind": "j5_selection", "screen_sha256": sha(result),
                            "primaries": ["cand_%02d" % (2 * x) for x in k]}, **over)).encode()


def test_the_pace_is_the_longer_half_of_each_group():
    """Taken group by group: two groups that each have one slow half count both, though the averages are equal."""
    r = screen_result([(6.0, 1.0), (1.0, 6.0), (2.0, 2.0)])
    got, n, groups = L.timing_cell([r], picked(r, 1, 2))
    assert got["pace_s"] == pytest.approx(((6 + 0.224) + 6 + (2 + 0.224)) / 24) and (n, len(groups)) == (2, 3)
    assert got["selected_pace_s"] == pytest.approx((6 + (2 + 0.224)) / 16)
    assert list(got) == list(L.PINS_SHAPE["screen_timing"])


@pytest.mark.parametrize("gen,tests,before,now", [(2.0, 7.3, 652.9, 553.3), (4.65, 4.65, 652.9, 375.4),
                                                  (7.3, 2.0, 652.9, 569.8)])
def test_the_projections_in_the_plan(gen, tests, before, now):
    """A made-up screen at 9.3 s a group. before is the sum of both halves, as the job ran until its tests moved
    beside the generation: over the limit however the 9.3 s divide."""
    r = screen_result([(gen, tests)] * 5)
    cell, _, _ = L.timing_cell([r], picked(r, 0, 3))
    assert round((1080 + 32000 * ((gen + tests) / 8 + L.JUDGE_S)) / 60, 1) == before > L.FIT_LIMIT_MIN
    assert round(L.projected_min(cell, 20), 1) == now and L.fit_problem(cell, 20) is None
    text = PLAN_FILE.read_text(encoding="ascii")
    assert "| %g + %g | %.1f min | %.1f min |" % (gen, tests, before, now) in text
    assert now / 60 <= 9.505                       # the question of 2026-12-22 named this range's two ends


@pytest.fixture
def fit(cli, tmp_path):
    """--fit on these bytes -> (exit code or refusal, lines). second: the second screen's result."""
    def go(result, sel, second=None):
        argv = []
        for name, data in (("--fit", result), ("--selection", sel), ("--fit-b2", second)):
            if data is not None:
                f = tmp_path / (name.strip("-") + ".json")
                f.write_bytes(data)
                argv += [name, str(f)]
        code, out = cli(*argv)
        return code, out.splitlines()
    return go


def test_fit_prints_the_pins_cell_and_no_completion(world, fit):
    r = screen_result()
    sel = picked(r, 1, 2)
    code, lines = fit(r, sel)
    assert code == 0 and world.events == []
    cell = json.loads("{%s}" % lines[0])["screen_timing"]
    assert cell == {"result_sha256": sha(r), "selection_sha256": sha(sel), "setup_s": 240.5,
                    "pace_s": pytest.approx(0.278), "selected_pace_s": pytest.approx(0.278)}
    assert set(cell) == set(world.pins["screen_timing"])
    assert "took 0.250 s to generate and 0.125 s to test" in lines[1] and "that's 0.278 s" in lines[1]
    assert lines[2:] == ["2 tasks at all the candidates' pace: 34.3 min projected",
                         "2 tasks at their own pace: 34.3 min projected",
                         "the fit check takes the larger one: it's within the limit of 594 min"]
    world.pins["screen_timing"].update(cell)
    assert L.pins_empty_problems(world.pins) == []


@pytest.mark.parametrize("slow,code", [(9.0, 0), (40.0, 1)])
def test_the_selected_tasks_own_pace_counts_in_the_fit_check(world, cli, fit, slow, code):
    """24 candidates of which 4 are slow, and all 4 are selected. At 40 s a group the mean over all of them fits and
    the 12 selected tasks don't: this used to be printed for information, and the launch went on."""
    r = screen_result([(1.0, 1.0)] * 20 + [(1.0, slow)] * 4)
    got, lines = fit(r, picked(r, *range(12, 24)))
    every, own = [(1080 + 19200 * p / 8 * 1.1) / 60 for p in ((20 * 1.224 + 4 * slow) / 24,
                                                              (8 * 1.224 + 4 * slow) / 12)]
    assert got == code and lines[2:4] == ["12 tasks at all the candidates' pace: %.1f min projected" % every,
                                          "12 tasks at their own pace: %.1f min projected" % own]
    assert every < own and every < 594 and (own > 594) == bool(code) == ("over 594 min" in lines[4])
    cell = json.loads("{%s}" % lines[0])["screen_timing"]
    _short(12, NO_SECOND, (12,))(world, None)
    world.pins["screen_timing"].update(pace_s=cell["pace_s"], selected_pace_s=cell["selected_pace_s"])
    world.pin()
    world.checkout()
    refused, out = cli(*DRY)
    words = "the fit check: at the screen's pace 12 tasks take %.1f min, over 594 min" % own
    assert refused == code and (words in out) == bool(code)


def test_fit_over_two_batches_takes_both_screens(world, fit):
    """Every candidate of both, the larger setup, and the selected tasks from either. The cell is the pinned one."""
    r1 = screen_result([(2.0, 1.0), (2.0, 5.0)])
    r2 = screen_result([(1.0, 1.0), (1.0, 7.0)], timing={"setup_s": 260.0}).replace(b"cand_", b"more_")
    sel = json.dumps({"kind": "j5_selection_combined", "primaries": ["cand_02", "more_02"],
                      "second": {"screen_sha256": sha(r2)}}).encode()
    code, lines = fit(r1, sel, r2)
    cell = json.loads("{%s}" % lines[0])["screen_timing"]
    assert code == 0 and cell == {"result_sha256": sha(r1), "selection_sha256": sha(sel), "setup_s": 260.0,
                                  "pace_s": pytest.approx((2.224 + 5 + 1.224 + 7) / 32),
                                  "selected_pace_s": pytest.approx(12 / 16)}
    assert lines[1] == "second_batch.result_sha256 is " + sha(r2)
    assert "--fit-b2 has to name the second one's result" in fit(r1, sel)[0]
    assert "--fit-b2 names a second result" in fit(r1, picked(r1, 0), r2)[0]
    assert "made from another screen result" in fit(r1, sel, r1)[0]


def test_fit_refuses_another_selection(cli, fit, tmp_path):
    r = screen_result()
    for over, words in ((dict(screen_sha256="9" * 64), "made from another screen result"),
                        (dict(kind="j5_screen"), "isn't a selection record with its tasks"),
                        (dict(primaries=[]), "isn't a selection record with its tasks"),
                        (dict(primaries=["cand_00"] * 2), "isn't a selection record with its tasks"),
                        (dict(primaries=["cand_00", "cand_01"]), "has no groups of a selected task")):
        assert words in fit(r, picked(r, 0, **over))[0], words
    assert "isn't a selection record with its tasks" in fit(r, b"[]")[0]
    (tmp_path / "r.json").write_bytes(r)
    code, _ = cli("--fit", str(tmp_path / "r.json"), "--selection=" + str(tmp_path / "none"))
    assert "the selection can't be read" in code


@pytest.mark.parametrize("over", [dict(kind="j5_screen_stop"), dict(groups=[]), dict(timing={}),
                                  dict(timing={"setup_s": None}), dict(groups=[{"completions": [1]}]),
                                  dict(groups=[{"candidate": "a", "gen_s": 1.0, "score_s": 0, "completions": [1]}])])
def test_fit_refuses_another_file(cli, fit, tmp_path, over):
    r = screen_result(**over)
    assert "isn't a screen result with its times" in fit(r, picked(r, 0))[0]
    assert "isn't a screen result with its times" in fit(screen_result(), picked(r, 0), r)[0]
    none = "--fit=" + str(tmp_path / "none")
    assert "the screen's result can't be read" in cli(none, "--selection=" + str(tmp_path / "none"))[0]


# ------------------------------------------------------------------------------------------
# refusals from the read-only AWS checks
def _unrecorded(w):
    w.add(region=R2, project=L.PROJECT_TAG, stage="sample", type="m5.large")


AWS_REFUSALS = [
    ("root", lambda w: setattr(w, "arn", "arn:aws:iam::%s:root" % L.ACCOUNT), "account root user: pass --allow-root"),
    ("other_account", lambda w: setattr(w, "account", "1" * 12), "account isn't the bucket's"),
    ("no_identity", lambda w: setattr(w, "arn", ""), "returned no identity"),
    ("no_put", lambda w: w.role[0].update(Action="s3:GetObject"), "role doesn't allow s3:PutObject"),
    ("put_denied", lambda w: w.role.append({"Effect": "Deny", "Action": "s3:Put*", "Resource": "*"}), "s3:PutObject"),
    ("other_prefix", lambda w: w.role[0].update(Resource="arn:aws:s3:::%s/e2/*" % L.BUCKET), "s3:GetObject"),
    ("role_bucket_wide", lambda w: w.role[0].update(Resource="arn:aws:s3:::%s/*" % L.BUCKET),
     "also allows s3:PutObject in the bucket outside e1/"),
    ("role_everywhere", lambda w: w.role[0].update(Resource="*", Action="s3:*"),
     "also allows s3:DeleteObject in another bucket"),
    ("ran_before", lambda w: w.s3.update({L.S3_KEY + "/boot.log": b"x"}), "already holds boot.log"),
    ("stray_job", lambda w: w.s3.update({L.S3_KEY + "/job.py": b"x"}), "holds 1 object(s) that no --submit"),
    ("listing_fails", lambda w: setattr(w, "ls_fails", True), "could not list e1/j5/sample"),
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
    assert world.uploads() == [] and world.runs() == [] and not L.SUBMITS.exists()
    assert not L.LAUNCHES.exists() and not L.LOCK.exists()


def test_another_stages_instance_is_not_this_ones(world, cli):
    world.add(iid="i-9", project=L.PROJECT_TAG, stage="trial")
    assert cli(*DRY)[0] == 0


def test_keys_in_the_environment_are_refused(world, cli, monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "k" * 20)
    code, out = cli(*SUBMIT)
    assert "AWS_SECRET_ACCESS_KEY set in the environment" in code and "k" * 20 not in code + out
    assert world.aws_calls() == []


def test_root_needs_the_flag_and_words_that_cover_this_stage(world, cli, monkeypatch):
    world.arn = "arn:aws:iam::%s:root" % L.ACCOUNT
    monkeypatch.setenv("AWS_PROFILE", "default")
    assert cli(*DRY, "--allow-root")[0] == 0
    assert all(e[-1] == "default" for e in world.aws_calls())
    for change, words in ((dict(covers=["trial"]), "doesn't cover sample"),
                          (dict(covers=["sample"], words=""), "the approval is empty"),
                          (dict(words="2026-12-22 awaiting"), "says 'awaiting'")):
        world.approvals["caller_root"].update(change)
        world.approve()
        world.checkout()
        world.events.clear()
        for argv in ((*SUBMIT, "--allow-root"), ("--status", "--allow-root"), ("--collect", "--allow-root")):
            code, _ = cli(*argv)
            assert words in code and world.aws_calls() == []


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


def test_a_full_region_or_an_unwanted_one_is_left_out(world, cli):
    world.quota[R1] = 0.0
    assert "no region has room" in cli(*SUBMIT, "--region", R1)[0]
    code, out = cli(*SUBMIT)
    assert code == 0 and [r[1] for r in world.runs()] == [R2] and records()[0]["regions"] == [R2]


# ------------------------------------------------------------------------------------------
# --submit
def test_submit_records_everything_before_the_one_request(world, cli, monkeypatch):
    synced, seen = [], {}
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(len(world.runs())), real(fd))[1])

    def on_run(i):
        seen.update(rec=records(), sub=submits(), lock=L.LOCK.read_text(encoding="ascii"), synced=len(synced),
                    uploads=[e[4].rsplit("/", 1)[1] for e in world.uploads()])
    world.on_run = on_run
    code, out = cli(*SUBMIT)
    assert code == 0 and "LAUNCHED j5sample_sample: %s in %s" % (IID, R1) in out and "2026-12-28T23:45:00Z" in out
    assert "looks 15.5 min after the launch, 5 min later if anything is off, then every 8 min" in out
    assert "no sign of the shutdown timer, or to end it by hand: aws ec2 terminate-instances" in out
    # before RunInstances: the submit entry, the record, both uploads, the record again and the note, each flushed
    assert seen["uploads"] == ["job.py", "job.py.lock"] and seen["synced"] == 4 == synced.count(0)
    assert [r["outcome"] for r in seen["rec"]] == ["in_flight"] and seen["rec"][0]["instance_id"] is None
    token = world.runs()[0][2]["ClientToken"]
    assert "IN FLIGHT" in seen["lock"] and token in seen["lock"] and L.BUCKET not in seen["lock"]
    # after it
    (rec,), (sub,) = records(), submits()
    assert [sub] == seen["sub"] and tuple(rec) == L.RECORD_KEYS and tuple(sub) == L.SUBMIT_KEYS
    assert rec["outcome"] == "started" and rec["instance_id"] == IID and rec["submit_sha256"] == sub["sha256"]
    assert (rec["pool_sha256"], rec["j5_plan_sha256"]) == (sha(POOL), sha(PLAN5))
    assert rec["selection_sha256"] == sha(world.head[SEL_PATH]) and rec["prespec_sha256"] == sub["prespec_sha256"]
    assert rec["pins_sha256"] == sub["pins_sha256"] == sha(world.head[L.PINS_PATH])
    assert rec["prespec_sha256"] == sha(world.head[L.PRESPEC_PATH]) and rec["approved_usd"] == 22.29
    assert sub["approval"] == {k: APPROVALS["sample"][k] for k in ("usd", "question", "words")}
    assert (sub["n"], sub["commit"], sub["prev_sha256"], sub["run_ids"]) == (1, SHA, "0" * 64, [L.RUN_ID])
    body = {k: v for k, v in sub.items() if k != "sha256"}
    assert sub["sha256"] == sha(json.dumps(body, sort_keys=True, separators=(",", ":")).encode())
    assert token == L.client_token(rec["token_seed"], R1, world.runs()[0][2]["SubnetId"])
    raw = L.LAUNCHES.read_text(encoding="ascii") + L.SUBMITS.read_text(encoding="ascii")
    assert not L.LOCK.exists() and L.BUCKET not in raw and L.ACCOUNT not in raw


def test_the_request_is_one_self_terminating_on_demand_g6e(world, cli):
    cli(*SUBMIT)
    ((_, region, spec, ud),) = world.runs()
    assert (spec["InstanceType"], spec["MinCount"], spec["MaxCount"]) == ("g6e.xlarge", 1, 1)
    assert spec["InstanceInitiatedShutdownBehavior"] == "terminate" and "InstanceMarketOptions" not in spec
    assert spec["MetadataOptions"] == {"HttpTokens": "required"} and spec["ImageId"] == L.REGIONS[region]["ami"]
    ebs = spec["BlockDeviceMappings"][0]["Ebs"]
    assert ebs["DeleteOnTermination"] is True and ebs["VolumeSize"] == 100
    tags = {t["Key"]: t["Value"] for t in spec["TagSpecifications"][0]["Tags"]}
    assert tags == {"Name": "fr-j5-sample", "Project": "flight-recorder-j5", "Stage": "sample"}
    assert ud == L.render(sha(b"# the baked job\n"))


def test_a_second_launch_is_refused(world, cli):
    cli(*SUBMIT)
    instance_files(world, rc="stalled", result=False)
    end(world)
    n = len(world.events)
    for argv in (SUBMIT, DRY):
        code, out = cli(*argv)
        assert "was launched already" in str(code) + out and IID in str(code) + out
    assert not [e for e in world.events[n:] if e[0] == "AWS-CLI"] and len(world.runs()) == 1 == len(submits())


def test_a_full_capacity_miss_leaves_the_one_launch(world, cli):
    s1, s2 = list(L.REGIONS[R1]["subnets"].values()), list(L.REGIONS[R2]["subnets"].values())
    world.capacity = {s: "InsufficientInstanceCapacity" for s in s1 + s2}
    world.capacity[s2[0]] = "VcpuLimitExceeded"                                   # the whole region's
    code, out = cli(*SUBMIT)
    assert code == 1 and "NOT LAUNCHED" in out and world.instances == [] and not L.LOCK.exists()
    assert [r[2]["SubnetId"] for r in world.runs()] == s1 + s2[:1] and records()[0]["outcome"] == "no_capacity"
    tried = {r[2]["ClientToken"] for r in world.runs()}
    assert len(tried) == len(s1) + 1
    world.capacity = {s1[0]: "InsufficientInstanceCapacity"}
    code, out = cli(*SUBMIT)                        # the first attempt's job files are still in S3, and on record
    assert code == 0 and [r["outcome"] for r in records()] == ["no_capacity", "started"] and "capacity misses" in out
    assert records()[1]["n"] == 2 and world.runs()[-1][2]["ClientToken"] not in tried
    a, b = submits()
    assert (a["n"], b["n"], b["prev_sha256"]) == (1, 2, a["sha256"])
    assert [r["submit_sha256"] for r in records()] == [a["sha256"], b["sha256"]]


def missed(world, cli):
    """One attempt that found no capacity: a submit entry and a launch record, and nothing started."""
    world.capacity = {s: "InsufficientInstanceCapacity" for r in L.REGIONS.values() for s in r["subnets"].values()}
    assert cli(*SUBMIT)[0] == 1
    world.capacity = {}
    world.events.clear()


def _edit(path, f):
    d = json.loads(path.read_text(encoding="ascii"))
    f(d)
    path.write_text(json.dumps(d), encoding="ascii")


@pytest.mark.parametrize("change,words", [
    (lambda: _edit(L.SUBMITS, lambda d: d[0].update(utc="2026-12-28T00:00:00Z")), "chain breaks at entry 1"),
    (lambda: _edit(L.SUBMITS, lambda d: d[1].update(prev_sha256="0" * 64)), "chain breaks at entry 2"),
    (lambda: _edit(L.SUBMITS, lambda d: d.pop(0)), "chain breaks at entry 1"),
    (lambda: _edit(L.SUBMITS, lambda d: d[0].update(approval={})), "chain breaks at entry 1"),
    (lambda: _edit(L.SUBMITS, lambda d: d.pop()), "launch record 2 belongs to no entry"),
    (lambda: _edit(L.LAUNCHES, lambda d: d[0].pop("submit_sha256")), "launch record 1 belongs to no entry"),
    (lambda: _edit(L.LAUNCHES, lambda d: d.pop(0)), "submits.json's entry 1 has no launch record"),
    (lambda: L.LAUNCHES.unlink(), "submits.json's entry 2 has no launch record"),
    (lambda: _edit(L.LAUNCHES, lambda d: d[0].update(git_commit=OLD)), "launch record 1 belongs to no entry"),
    (lambda: L.SUBMITS.unlink(), "launch record 1 belongs to no entry"),
    (lambda: L.SUBMITS.write_text("{}"), "submits.json isn't a list"),
], ids=["edited", "relinked", "first_gone", "approval", "last_gone", "no_link", "record_gone",
        "records_gone", "other_commit", "no_file", "not_a_list"])
def test_a_broken_submit_chain_is_refused(world, cli, change, words):
    missed(world, cli)
    missed(world, cli)
    change()
    code, _ = cli(*SUBMIT)
    assert words in code and world.aws_calls() == []


def test_pins_never_change_once_an_attempt_used_them(world, cli):
    missed(world, cli)
    old = dict(world.head)
    _edit(L.LAUNCHES, lambda d: d[0].update(git_commit=OLD))
    _edit(L.SUBMITS, lambda d: (d[0].update(commit=OLD), d[0].update(sha256=L.entry_sha256(d[0]))))
    _edit(L.LAUNCHES, lambda d: d[0].update(submit_sha256=submits()[0]["sha256"]))
    world.others[OLD] = old
    world.pins["launch_gate"]["baseline_learns"] = {"met": "yes", "date": "2026-12-28", "evidence": "the trial"}
    world.pin()
    world.checkout()
    code, out = cli(*DRY)
    assert code == 0 and "baseline_learns" not in out            # the gate's cells may move on
    world.pins["screen_timing"]["pace_s"] = 0.2
    world.pin()
    world.checkout()
    assert "pins.json: screen_timing.pace_s changed since attempt 1" in cli(*SUBMIT)[0]
    del world.others[OLD][L.PINS_PATH]
    assert "pins.json at attempt 1's commit can't be read" in cli(*SUBMIT)[0]


def test_the_budget_line_counts_what_was_spent(world, cli):
    recs = [{"instance_id": "i-1"}, {"instance_id": None}, {"instance_id": "i-2"}]
    assert L.committed_usd(recs) == pytest.approx(2 * L.WORST_USD)
    L.R.update_instance_hours({"i-1": {"hours": 2.0, "final": True}, "i-2": {"hours": 1.0, "final": False}},
                              L.INSTANCE_HOURS)
    assert L.committed_usd(recs) == pytest.approx(2.0 * L.ALL_IN_USD_H + L.WORST_USD)
    missed(world, cli)
    _edit(L.LAUNCHES, lambda d: d[0].update(instance_id="i-1"))
    assert "USD 22.0561 and USD 3.7542 is committed, above USD 22.29 in all" in cli(*SUBMIT)[0]


def test_one_submit_at_a_time(world, cli):
    L.RUNS_DIR.mkdir(parents=True)
    L.LOCK.write_text("pid 1, since x\n", encoding="ascii")
    code, _ = cli(*SUBMIT)
    assert "launch.lock exists" in code and world.events == [] and L.LOCK.read_text() == "pid 1, since x\n"
    code, out = cli(*DRY)
    assert code == 1 and "launch.lock exists" in out


def test_an_upload_failure_starts_nothing_and_leaves_the_launch(world, cli, monkeypatch):
    real = L.s3
    monkeypatch.setattr(L, "s3", lambda *a: (1, "", "no") if a[0] == "cp" else real(*a))
    code, _ = cli(*SUBMIT)
    assert "upload failed for job.py" in code and not L.LOCK.exists() and world.runs() == []
    assert [(r["n"], r["outcome"], r["why"]) for r in records()] == [(1, "not_sent", "the job files weren't all up")]
    monkeypatch.setattr(L, "s3", real)
    code, out = cli(*SUBMIT)
    assert code == 0 and "attempt 1 started no instance (not_sent)" in out and len(world.runs()) == 1
    assert [r["outcome"] for r in records()] == ["not_sent", "started"]
    assert [r["submit_sha256"] for r in records()] == [e["sha256"] for e in submits()]


def test_a_lost_launch_record_blocks_a_second_launch(world, cli):
    """The machine is gone and left nothing in S3, so only submits.json still knows of the launch."""
    assert cli(*SUBMIT)[0] == 0
    L.LAUNCHES.unlink()
    world.instances.clear()
    world.events.clear()
    for argv in (SUBMIT, DRY):
        code, out = cli(*argv)
        assert "submits.json's entry 1 has no launch record" in str(code) + out and world.runs() == []


def test_only_the_threshold_fact_may_not_apply(world, cli):
    for name in L.GATE:
        world.pins["launch_gate"][name] = {"met": "doesn't apply", "date": "2026-12-22", "evidence": "no threshold"}
    fail, _ = L.gate_problems(world.pins["launch_gate"])
    assert [f.split(" ")[2] for f in fail] == ["c24_read", "plan_frozen", "scorer_valid"]
    world.pins["launch_gate"]["threshold_recipe"]["evidence"] = ""
    assert len(L.gate_problems(world.pins["launch_gate"])[0]) == 4


# ------------------------------------------------------------------------------------------
# a lost answer
def lose(world, cli, started=True, error=None):
    """A --submit whose RunInstances answer is lost. started: whether an instance came up."""
    def on_run(i):
        if not started:
            world.instances.remove(i)
        raise error or subprocess.TimeoutExpired("aws", 1)
    world.on_run = on_run
    code, out = cli(*SUBMIT)
    assert code == 1 and "An instance may be running" in out
    assert out.splitlines()[-1].startswith("STOPPED by hand" if isinstance(error, KeyboardInterrupt) else "STOPPED: ")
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
    assert code == 0 and "found instance %s" % IID in out and "last group -" in out
    (rec,) = records()
    assert rec["outcome"] == "started" and rec["instance_id"] == IID and tuple(rec) == L.RECORD_KEYS
    assert "was launched already" in cli(*SUBMIT)[0]


def test_a_kill_between_the_record_and_the_note_still_blocks(world, cli, monkeypatch):
    def killed(text, append=False):
        raise KeyboardInterrupt
    monkeypatch.setattr(L, "write_lock", killed)
    assert cli(*SUBMIT)[0] == 1
    assert world.runs() == [] and records()[0]["outcome"] == "in_flight"
    L.LOCK.unlink(missing_ok=True)
    assert "was cut off around RunInstances" in cli(*SUBMIT)[0] and world.runs() == []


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


def test_a_call_that_ended_hours_after_its_record_gets_its_own_hour(world, cli):
    """The PC slept through the call, so the record is old and EC2 may still not list what it started."""
    real = subprocess.TimeoutExpired("aws", 1)

    def on_run(i):
        world.instances.remove(i)
        world.now += timedelta(hours=3)
        raise real
    world.on_run = on_run
    assert cli(*SUBMIT)[0] == 1
    assert "still unknown" in cli("--status")[1] and records()[0]["outcome"] == "in_flight"
    world.now += timedelta(minutes=61)
    assert "no instance ever started" in cli("--status")[1] and records()[0]["outcome"] == "none_started"


def test_cloudtrail_finds_an_instance_ec2_has_forgotten(world, cli):
    lose(world, cli, started=False)
    token = world.runs()[0][2]["ClientToken"]
    ev = {"eventTime": L._utc(world.now), "requestParameters": {"clientToken": token},
          "responseElements": {"instancesSet": {"items": [{"instanceId": IID}]}}}
    world.trail = [dict(ev, requestParameters={"clientToken": "another"}), dict(ev, errorCode="Server.X"), ev]
    world.now += timedelta(hours=12)
    _, out = cli("--status")
    assert "found instance" in out and records()[0]["instance_id"] == IID and "  gone  " in out


def test_status_leaves_a_running_submit_alone(world, cli):
    """A lock with an IN FLIGHT note and no STOPPED line, in the first hour: --submit may still be at work."""
    lose(world, cli)
    L.LOCK.write_text(L.LOCK.read_text(encoding="ascii").split("\nSTOPPED ")[0] + "\n", encoding="ascii")
    _, out = cli("--status")
    assert "not written yet" in out and records()[0]["outcome"] == "in_flight" and L.LOCK.exists()
    world.now += timedelta(minutes=61)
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
    code, out = cli(*SUBMIT)
    assert code == 1 and "0.75 h old" in out.splitlines()[-1]
    assert len(world.runs()) == 1 and records()[0]["outcome"] == "in_flight"
    assert L.TRY_H * 3600 + L.CALL_TIMEOUT_S < L.SETTLE_H * 3600


def test_a_failed_record_after_the_answer_keeps_the_note(world, cli, monkeypatch):
    real = L.save_record

    def save(rec):
        if rec["outcome"] == "started":
            raise OSError("disk full")
        real(rec)
    monkeypatch.setattr(L, "save_record", save)
    code, out = cli(*SUBMIT)
    assert code == 1 and out.splitlines()[-1] == "FAILED: OSError"
    text = L.LOCK.read_text(encoding="ascii")
    assert "IN FLIGHT" in text and "RunInstances had answered with %s." % IID in text
    assert records()[0]["outcome"] == "in_flight"


# ------------------------------------------------------------------------------------------
# --status and the hours
def test_status_with_nothing_launched(world, cli):
    code, out = cli("--status")
    assert code == 0 and "no instance on record" in out and world.aws_calls() == []


def hours():
    return json.loads(L.INSTANCE_HOURS.read_text())[IID], (
        json.loads(L.HOURS_SOURCE.read_text())[IID] if L.HOURS_SOURCE.exists() else None)


def test_status_shows_progress_and_warns_past_the_timers(world, cli):
    cli(*SUBMIT)
    world.instances[0]["state"] = "running"
    world.s3[L.S3_KEY + "/status.json"] = json.dumps(
        {"run_id": L.RUN_ID, "step": 99, "rc": None, "ts": "2026-12-28T13:00:00Z", "x": SECRET}).encode()
    world.now += timedelta(hours=1)
    code, out = cli("--status")
    assert code == 0 and "running  last group 99  rc -" in out and "hours 1.00 (so far), about USD 1.88" in out
    assert "WARNING" not in out and hours() == ({"hours": 1.0, "final": False}, None)
    world.now += timedelta(hours=11)
    _, out = cli("--status")
    assert "WARNING" in out and "aws ec2 terminate-instances --region %s --instance-ids %s" % (R1, IID) in out
    end(world, 0)
    _, out = cli("--status")
    assert "rc LOST" in out and "--collect takes the run's files" in out and "WARNING" not in out
    assert hours() == ({"hours": 12.0, "final": True}, {"source": "end", "hours": 12.0})


@pytest.mark.parametrize("answer", ["NotFound", "empty"])
def test_one_short_answer_doesnt_end_a_running_instance(world, cli, monkeypatch, answer):
    if answer == "empty":
        real = world.no
        monkeypatch.setattr(world, "no", lambda code: world.ok({"Reservations": []})
                            if code == "InvalidInstanceID.NotFound" else real(code))
    cli(*SUBMIT)
    up, world.instances = world.instances, []
    assert "  unknown  " in cli("--status")[1] and not L.INSTANCE_HOURS.exists()
    world.now += timedelta(hours=1.5)
    _, out = cli("--status")
    assert "  unknown  " in out and "EC2 doesn't list the instance" in out and "LOST" not in out
    assert "the instance isn't down yet" in cli("--collect")[0] and not L.INSTANCE_HOURS.exists()
    world.instances = up
    world.now += timedelta(hours=1)
    _, out = cli("--status")
    assert "hours 2.50 (so far)" in out and "doesn't list" not in out
    world.instances = []
    world.now += timedelta(hours=12)                          # past its worst hours, a missing one is gone
    assert "  gone  " in cli("--status")[1]
    assert hours() == ({"hours": 11.75, "final": True}, {"source": "bound", "hours": 11.75, "lower_hours": 2.5})


def test_a_missing_instance_with_a_final_rc_is_down_and_its_hours_can_still_change(world, cli):
    cli(*SUBMIT)
    up, world.instances = world.instances, []
    instance_files(world)
    world.now += timedelta(minutes=50)
    assert "  unknown  " in cli("--status")[1]                # in its first hour nothing is concluded
    world.now += timedelta(minutes=40)
    assert "  gone  " in cli("--status")[1] and cli("--collect")[0] == 0
    assert hours() == ({"hours": 1.5, "final": True}, {"source": "bound", "hours": 1.5, "lower_hours": 0.0})
    world.now += timedelta(hours=1)
    assert "  gone  " in cli("--status")[1] and hours()[0]["hours"] == 1.5
    world.instances = up                                      # EC2 lists it after all, with an end time
    end(world, 0.5)
    _, out = cli("--status")
    assert "NOTE: EC2 shows the instance again" in out
    assert hours() == ({"hours": 3.0, "final": True}, {"source": "end", "hours": 3.0})
    up[0].update(state="running", reason="")                  # and an end time is never given up again
    assert "NOTE" not in cli("--status")[1] and hours()[0] == {"hours": 3.0, "final": True}


def test_what_goes_wrong_is_said_in_one_redacted_line(world, cli, monkeypatch):
    """A traceback would show this folder's full path, and the text of a foreign error could quote a value."""
    cli(*SUBMIT)
    instance_files(world)
    end(world)
    world.ls_fails = True
    code, out = cli("--collect")
    assert code == 1 and out == "STOPPED: could not list %s/: Could not connect\n" % L.S3_KEY
    world.ls_fails = False
    for name, error, want in (("parse_status", ValueError("0." + DIGITS), "FAILED: ValueError\n"),
                              ("parse_status", RecursionError(SECRET), "FAILED: RecursionError\n"),
                              ("instance_info", KeyboardInterrupt(), "STOPPED by hand\n")):
        for mode in ("--status", "--collect"):
            with monkeypatch.context() as mp:
                mp.setattr(L, name, lambda *a, e=error: (_ for _ in ()).throw(e))
                assert cli(mode) == (1, want)
    with monkeypatch.context() as mp:                         # e1b_registry stops with a text of its own
        mp.setattr(L.R, "update_instance_hours", lambda *a: sys.exit("REFUSE: %s is held" % (Path.home() / "x")))
        assert cli("--status")[0].startswith("REFUSE: <home>")


def test_an_arn_is_redacted_wherever_the_error_is_cut(world, monkeypatch):
    who = "arn:aws:iam::%s:user/some-person" % L.ACCOUNT
    for call in (lambda: L.aws(R1, "ec2", "describe-instances"), L.check_caller):
        L._CALLER["kind"] = None if call is L.check_caller else "iam"
        for n in range(200, 660, 3):
            text = ("denied: %s is not authorized. %s" % (who, "x" * n)).encode()
            monkeypatch.setattr(L, "_proc", lambda argv, t=text: subprocess.CompletedProcess(argv, 254, b"", t))
            with pytest.raises((RuntimeError, SystemExit)) as e:
                call()
            got = str(e.value)
            assert "person" not in got and "user/" not in got and L.ACCOUNT[-4:] not in got, n
    L._CALLER["kind"] = None


def test_a_bound_never_passes_the_timers(world):
    rec = {"instance_id": IID}
    info = {"state": "gone", "launch": T0, "end": None}
    assert L.measure_hours(rec, info, {}, T0 + timedelta(hours=40)) == {IID: {"hours": 11.75, "final": True}}
    seen = {IID: {"hours": 13.0, "final": False}}             # unless it was seen up for longer
    assert L.measure_hours(rec, info, seen, T0 + timedelta(hours=40)) == {IID: {"hours": 13.0, "final": True}}


# ------------------------------------------------------------------------------------------
# --collect
def test_collect_copies_every_file_and_reads_no_result(world, cli, monkeypatch):
    cli(*SUBMIT)
    instance_files(world, result=b"\xff not JSON: 0.%s" % DIGITS.encode())       # so reading it would fail
    assert "the instance isn't down yet" in cli("--collect")[0]
    end(world)
    code, out = cli("--collect")
    assert code == 0 and "rc 0. Next: python -B experiments/j5_sample/export_stage3.py" in out
    names = ["j5sample_sample.json", "logs/j5sample_sample.log", "logs/j5sample_sample.boot.log",
             "logs/j5sample_sample.instance.sha256", "status/j5sample_sample.json"]
    assert re.findall(r"(?m)^(ok|missing) +runs/j5/sample/(\S+)$", out) == [("ok", n) for n in names]
    man = L.read_manifest((L.RUNS_DIR / "MANIFEST.sha256").read_bytes())
    assert sorted(man) == sorted(set(names) - {"logs/j5sample_sample.boot.log"})
    assert all(sha((L.RUNS_DIR / n).read_bytes()) == h for n, h in man.items())
    assert (L.RUNS_DIR / names[0]).read_bytes() == world.s3[L.S3_KEY + "/result.json"]
    st = json.loads((L.RUNS_DIR / names[4]).read_text())
    assert st == {"run_id": L.RUN_ID, "step": 1999, "rc": 0, "ts": "2026-12-28T15:00:00Z",
                  "s3_result_json": "present", "s3_job_log": "present"}
    before = {p: p.read_bytes() for p in L.RUNS_DIR.rglob("*") if p.is_file()}
    assert cli("--collect")[0] == 0                                               # again: the same bytes
    assert before == {p: p.read_bytes() for p in L.RUNS_DIR.rglob("*") if p.is_file()}


def test_a_collected_run_exports(world, cli, capsys, predictor, monkeypatch):
    """The whole path: launch, collect, export_stage3.py, and RHOB's own reader."""
    cli(*SUBMIT)
    instance_files(world, result=json.dumps(make_result(rec=records()[0])).encode())
    end(world)
    assert cli("--collect")[0] == 0
    monkeypatch.setattr(X, "SAMPLE_DIR", L.RUNS_DIR)
    assert X.main([]) == 0 and "16000 rows, 10 tasks" in capsys.readouterr().out
    monkeypatch.setattr(predictor, "BOOT", 50)
    assert len(predictor.predict(L.RUNS_DIR / "export")["tasks"]) == 10
    assert "# plan %s  PRESPEC.md" % sha(PLAN5) in (L.RUNS_DIR / "export" / "MANIFEST.sha256").read_text()


@pytest.mark.parametrize("rc,result,words", [
    (None, False, "rc lost: the run didn't finish"), ("stalled", False, "rc stalled: the run didn't finish"),
    (1, False, "rc 1: the run didn't finish"), (0, False, "AMBIGUOUS: rc 0 and no result in S3"),
    (1, None, "AMBIGUOUS: rc 1 and a result in S3"), (None, None, "AMBIGUOUS: rc lost and a result in S3")])
def test_collect_when_the_run_did_not_finish(world, cli, rc, result, words):
    cli(*SUBMIT)
    instance_files(world, rc=rc, result=result)
    end(world, 2)
    code, out = cli("--collect")
    assert code == 1 and words in out and "the job's one launch is used" in out
    st = json.loads((L.RUNS_DIR / "status/j5sample_sample.json").read_text())
    assert st["rc"] == ("lost" if rc is None else rc)
    assert st["s3_result_json"] == ("absent" if result is False else "present")
    assert (L.RUNS_DIR / "j5sample_sample.json").exists() == (result is not False)
    assert (L.RUNS_DIR / "logs/j5sample_sample.log").exists()


def _s3(name, f):
    key = L.S3_KEY + "/" + name
    return lambda w: w.s3.pop(key) if f is None else w.s3.__setitem__(key, f(w.s3[key]))


@pytest.mark.parametrize("damage,words", [
    (_s3("result.json", lambda b: b + b" "), "result.json doesn't have the SHA-256 the instance recorded"),
    (_s3("job.log", lambda b: b + b" "), "job.log doesn't have the SHA-256"),
    (_s3("MANIFEST.sha256", None), "result.json isn't in the instance's manifest"),
    (_s3("MANIFEST.sha256", lambda b: b"x"), "MANIFEST.sha256 doesn't read"),
], ids=["result", "job_log", "no_manifest", "bad_manifest"])
def test_collect_copies_nothing_when_a_file_does_not_match(world, cli, damage, words):
    cli(*SUBMIT)
    instance_files(world)
    damage(world)
    end(world)
    code, _ = cli("--collect")
    assert words in code and "nothing was copied" in code
    assert files_here() == {"instance_hours.json", "instance_hours_source.json", "launches.json", "submits.json"}


def test_a_cut_off_boot_log_is_noted_and_the_rest_is_kept(world, cli):
    cli(*SUBMIT)
    instance_files(world)
    world.s3[L.S3_KEY + "/boot.log"] += b" more"
    end(world)
    code, out = cli("--collect")
    assert code == 0 and "NOTE: boot.log isn't the copy the instance's manifest lists" in out


def test_a_copy_that_read_as_lost_is_replaced_once_s3_holds_more(world, cli):
    cli(*SUBMIT)
    instance_files(world, rc=None, step=99, result=False)
    end(world)
    code, out = cli("--collect")
    assert code == 1 and "rc lost: the run didn't finish" in out
    before = {n: (L.RUNS_DIR / n).read_bytes() for n in files_here()}
    assert "NOTE" not in cli("--collect")[1] and before == {n: (L.RUNS_DIR / n).read_bytes() for n in files_here()}
    instance_files(world)
    code, out = cli("--collect")
    assert code == 0 and "NOTE: the run was collected with rc lost, and S3 holds more of it now" in out
    st = json.loads((L.RUNS_DIR / "status/j5sample_sample.json").read_text())
    assert (st["rc"], st["s3_result_json"]) == (0, "present")
    man = L.read_manifest((L.RUNS_DIR / "MANIFEST.sha256").read_bytes())
    assert "j5sample_sample.json" in man and all(sha((L.RUNS_DIR / n).read_bytes()) == h for n, h in man.items())


def test_a_result_that_never_got_up_is_named(world, cli):
    cli(*SUBMIT)
    instance_files(world)
    del world.s3[L.S3_KEY + "/result.json"]
    end(world)
    code, out = cli("--collect")
    assert code == 1 and "AMBIGUOUS: rc 0 and no result in S3" in out
    assert "manifest lists a result that never got to S3" in out


def test_collect_never_replaces_other_bytes(world, cli):
    cli(*SUBMIT)
    instance_files(world)
    end(world)
    cli("--collect")
    kept = (L.RUNS_DIR / "j5sample_sample.json").read_bytes()
    instance_files(world, result=b"other")
    code, _ = cli("--collect")
    assert "collected before with other bytes" in code and (L.RUNS_DIR / "j5sample_sample.json").read_bytes() == kept


def test_collect_needs_a_launch_and_an_ignored_folder(world, cli):
    assert "no launched run on record" in cli("--collect")[0] and world.aws_calls() == []
    world.ignored = False
    assert "git doesn't ignore runs/j5/sample/" in cli("--collect")[0]


def test_nothing_from_the_result_or_the_log_is_in_the_records(world, cli):
    """cli() checks what's printed. This checks what's written beside the result and the log."""
    cli(*SUBMIT)
    instance_files(world)
    end(world)
    cli("--status")
    cli("--collect")
    holds = {n for n in files_here() if any(x.encode() in (L.RUNS_DIR / n).read_bytes() for x in (SECRET, DIGITS))}
    assert holds == {"j5sample_sample.json", "logs/j5sample_sample.log"}


# ------------------------------------------------------------------------------------------
# small functions
def test_redact():
    key = "AKIA" + "A" * 16
    text = "s3://%s/x %s arn:aws:iam::%s:user/a %s %s %s" % (L.BUCKET, L.ACCOUNT, "2" * 12, key, IID, "4" * 12)
    assert L.redact(text) == "s3://<bucket>/x <acct> <arn> <keyid> %s <acct>" % IID
    assert L.redact(str(Path.home())) == "<home>" and L.redact("a" * 12 + " " + SHA) == "a" * 12 + " " + SHA


def test_client_tokens_differ_by_seed_region_and_subnet():
    got = {L.client_token(s, r, n) for s in ("a", "b") for r in (R1, R2) for n in ("x", "y")}
    assert len(got) == 8 and all(re.fullmatch(r"[0-9a-f]{64}", t) for t in got)


# ------------------------------------------------------------------------------------------
# the user data
def test_user_data_rules():
    ud = L.render("e" * 64)
    lines = ud.split("\n")
    assert lines[0] == "#!/bin/bash"
    assert lines[1] == "shutdown -h +690 || { shutdown -h now || poweroff; exit 1; }"
    assert len(ud.encode("ascii")) < L.USERDATA_MAX and "\r" not in ud
    assert not re.search(r"__[A-Z]", ud) and "e" * 64 in ud
    assert ("timeout --kill-after=120 660m \\\n  python3 -m uv run ") in ud
    assert "for S in 0 30 60 120 240 450; do" in ud and sum(L.FINAL_WAITS_S) == 15 * 60 < L.BACKSTOP_PAD_MIN * 60
    assert not re.search(r"(cat|head|tail|grep)\b[^\n]*(job\.log|result)", ud)
    for reader in ("curl", "wget", "aws ec2", "set -x"):
        assert reader not in ud


STAND_INS = {
    "aws": """[ "$1 $2" = "s3 cp" ] || exit 9
echo "$3 $4" >> "$FAKE/aws.log"
[ -e "$FAKE/aws_down" ] && exit 1
case "$3 $4" in ${FAIL_FOR:-none})
  N=$(cat "$FAKE/fails" 2>/dev/null || echo 0)
  [ "$N" -lt "$FAIL_N" ] && { echo $((N + 1)) > "$FAKE/fails"; exit 1; };;
esac
at() { case "$1" in s3://*) r="${1#s3://}"; echo "$FAKE/s3/${r#*/}";; *) echo "$1";; esac; }
D="$(at "$4")"; mkdir -p "${D%/*}" && cp "$(at "$3")" "$D" 2>/dev/null
""",
    "shutdown": """echo "$*" >> "$FAKE/shutdown.log"
case "$*" in "-h now") [ ! -e "$FAKE/no_now" ];; *) [ ! -e "$FAKE/no_timer" ];; esac
""",
    "poweroff": 'echo poweroff >> "$FAKE/shutdown.log"\n',
    "nvidia-smi": "echo fake-gpu\n",
    "apt-get": "exit 1\n",
    "python3": """case "$*" in
  "-m pip "*) [ ! -e "$FAKE/pip_down" ];;
  "-m uv --version") echo uv;;
  "-m uv run "*) if [ -e "$FAKE/hang" ]; then exec sleep 300; fi
    if [ -e "$FAKE/deaf" ]; then      # a job that ignores TERM and keeps writing its status
      trap '' TERM; echo SECRET-IN-JOB-LOG; : > "$FAKE/job_args"
      for _ in $(seq 1 600); do echo '{"run_id": "j5sample_sample", "step": 7, "rc": null}' > "$E1B_STATUS_PATH"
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
        json.dump({"run_id": "j5sample_sample", "step": k, "rc": None, "ts": "t"}, f)
    os.replace(path + ".tmp", path)
    print("SECRET-IN-JOB-LOG", flush=True)
    if mode == "slow":
        time.sleep(1)
if mode == "ok":
    with open(os.environ["FAKE_RESULT"], "w") as f:
        json.dump({"kind": "j5_sample"}, f)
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


def run_userdata(tmp_path, mode="ok", marks=(), job=b"# job\n", put_job=True, signal_at_step=False, fail=("none", 0)):
    """Run the rendered user data for real, with short timers. -> (what S3 holds, shutdown's arguments, boot.log).
    fail: the first so many copies that match this pattern fail.
    The watchdog waits 4 s where the job hangs and 60 s elsewhere: a busy machine can take 9 s to start Python."""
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
                  __PER_BOOT__=(tmp_path / "per-boot" / "stop.sh").as_posix(), __PER_RUN_MIN__=5,
                  __STALL_S__=4 if "hang" in marks else 60, __TICK_S__=1, __PUSH_S__=2, __RETRY_S__=0,
                  __KILL_AFTER_S__=20, __GRACE_S__=4, __FINAL_WAITS__="0 0 0 0 0")
    with open(tmp_path / "ud.sh", "w", encoding="ascii", newline="\n") as f:
        f.write(ud)
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "TEMP", "TMP", "LOCALAPPDATA", "USERPROFILE") if k in os.environ}
    env.update(PATH=os.pathsep.join([str(stubs), str(Path(BASH).parent)]), FAKE=fake.as_posix(),
               FAKE_RESULT=(fake / "result.json").as_posix(), REAL_PY=Path(sys.executable).as_posix(),
               HOME=tmp_path.as_posix(), FAIL_FOR=fail[0], FAIL_N=str(fail[1]))
    GUARD["only"] = BASH
    where = subprocess.run([BASH, "-c", "for x in aws shutdown poweroff python3 apt-get nvidia-smi; do "
                            "command -v $x; done"], env=env, capture_output=True, text=True).stdout.split()
    assert len(where) == 6 and all(w.split("/")[-2] == "stubs" for w in where), where
    if signal_at_step:
        p = subprocess.Popen([BASH, "-c", 'bash "$0" & P=$!; for _ in $(seq 1 400); do sleep 0.5; '
                              '[ -e "$1" ] && break; done; sleep 1; kill -TERM $P; wait $P',
                              (tmp_path / "ud.sh").as_posix(), (fake / "job_args").as_posix()], env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        p.wait(timeout=300)
    else:
        subprocess.run([BASH, (tmp_path / "ud.sh").as_posix()], env=env, capture_output=True, timeout=300)
    GUARD["only"] = None
    s3 = {p.name: p.read_bytes() for p in pre.iterdir()}
    if "no_timer" in marks:                              # nothing else ran, so there's nothing else to read
        assert not (tmp_path / "per-boot").exists() and not wd.exists()
        return s3, (fake / "shutdown.log").read_text().split("\n")[:-1], ""
    stop = (tmp_path / "per-boot" / "stop.sh")
    assert stop.read_text() == "#!/bin/sh\nshutdown -h now\n"
    boot = (wd / "boot.log").read_text(encoding="utf-8", errors="replace")
    assert "SECRET-IN-JOB-LOG" not in boot
    return s3, (fake / "shutdown.log").read_text().split("\n")[:-1], boot


need_bash = pytest.mark.skipif(BASH is None, reason="no bash here")
UTC = r"\d{4}-\d\d-\d\dT[\d:]{8}Z"


def outcome(s3):
    d = json.loads(s3["status.json"])
    assert list(d) == ["run_id", "step", "rc", "ts"] and d["run_id"] == L.RUN_ID
    return d["step"], d["rc"]


def assert_manifest(s3, names):
    """The manifest lists what was uploaded, boot.log as it was last sent included."""
    man = L.read_manifest(s3["MANIFEST.sha256"])
    assert sorted(man) == sorted(["boot.log"] + names) and all(sha(s3[n]) == h for n, h in man.items())


def puts(tmp_path):
    """The names of the files the instance tried to upload, in order."""
    return [ln.rsplit("/", 1)[1] for ln in (tmp_path / "fake" / "aws.log").read_text().splitlines()
            if ln.split()[1].startswith("s3://")]


@need_bash
@pytest.mark.parametrize("what,n", [("*/result.json", 4), ("*/MANIFEST.sha256", 7), ("*/job.py *", 2)])
def test_user_data_tries_a_failed_copy_again(tmp_path, what, n):
    """S3 fails for longer than one upload's three tries, or once more than once for the download."""
    s3, downs, boot = run_userdata(tmp_path, fail=(what, n))
    assert outcome(s3) == (1, 0) and downs == ["-h +690", "-h now"], boot
    assert_manifest(s3, ["job.log", "result.json"])
    assert (tmp_path / "fake" / "fails").read_text().strip() == str(n) and puts(tmp_path)[-1] == "status.json"


@need_bash
def test_user_data_gives_up_on_the_result_only_after_every_round(tmp_path):
    s3, downs, boot = run_userdata(tmp_path, fail=("*/result.json", 999))
    assert outcome(s3) == (1, 0) and downs == ["-h +690", "-h now"], boot
    assert "result.json" not in s3 and "result.json" in L.read_manifest(s3["MANIFEST.sha256"])
    got = puts(tmp_path)
    assert got.count("result.json") == 3 * 7 and got[-4:] == ["job.log", "boot.log", "MANIFEST.sha256", "status.json"]
    assert b"upload failed: result.json" in s3["boot.log"]


@need_bash
@pytest.mark.parametrize("mode,rc", [("ok", 0), ("stop", 1)])
def test_user_data_runs_the_job_and_powers_off(tmp_path, mode, rc):
    s3, downs, boot = run_userdata(tmp_path, mode)
    assert outcome(s3) == (1, rc) and downs == ["-h +690", "-h now"], boot
    sent = ["job.log", "result.json"] if mode == "ok" else ["job.log"]
    assert_manifest(s3, sent)
    assert ("result.json" in s3) == (mode == "ok") and b"SECRET-IN-JOB-LOG" in s3["job.log"]
    argv, files = json.loads((tmp_path / "fake" / "job_args").read_text())
    assert argv == ["-m"] + list(B.RUN_ARGS) and {"job.py", "job.py.lock"} <= set(files)
    want = ["result.json"] * (mode == "ok") + ["job.log", "boot.log", "MANIFEST.sha256", "status.json"]
    assert puts(tmp_path)[-len(want):] == want and puts(tmp_path)[-len(want) - 1] == "status.json"
    assert re.search(r"(?m)^j5sample_sample: start %s$" % UTC, boot)
    assert re.search(r"(?m)^j5sample_sample: end rc=%d %s$" % (rc, UTC), boot)


@need_bash
@pytest.mark.parametrize("name,kw,want,manifest", [
    ("no_job", dict(put_job=False), "no-job", []), ("other_job", dict(job=b"# changed\n"), "bad-job", []),
    ("no_uv", dict(marks=["pip_down"]), "boot-failed", []), ("stall", dict(marks=["hang"]), "stalled", ["job.log"])])
def test_user_data_powers_off_when_the_run_fails(tmp_path, name, kw, want, manifest):
    s3, downs, boot = run_userdata(tmp_path, **kw)
    assert outcome(s3) == (None, want) and downs == ["-h +690", "-h now"], boot
    assert_manifest(s3, manifest)
    assert "result.json" not in s3 and b"exit " in s3["boot.log"]


@need_bash
@pytest.mark.parametrize("mode,marks", [("slow", []), ("ok", ["deaf"])], ids=["hears", "ignores"])
def test_user_data_on_a_signal(tmp_path, mode, marks):
    """A job that ignores the signal outlives the grace time. Killed with its group, it can't write over the rc."""
    s3, downs, boot = run_userdata(tmp_path, mode, marks=marks, signal_at_step=True)
    assert outcome(s3)[1] == "interrupted" and downs == ["-h +690", "-h now"], boot
    assert_manifest(s3, ["job.log"])
    time.sleep(1)
    assert json.loads((tmp_path / "opt" / "run" / "status.json").read_text())["rc"] == "interrupted"


@need_bash
@pytest.mark.parametrize("marks,want", [(["no_timer"], ["-h +690", "-h now"]),
                                        (["no_timer", "no_now"], ["-h +690", "-h now", "poweroff"])])
def test_user_data_without_its_timer_powers_off_and_uploads_nothing(tmp_path, marks, want):
    """The watch reads a status.json as the sign that the machine has its shutdown timer. So one without a timer must
    not send any, and it goes down at once instead of running with no backstop."""
    s3, downs, _ = run_userdata(tmp_path, marks=marks)
    assert downs == want and sorted(s3) == ["job.py", "job.py.lock"]
    assert not (tmp_path / "fake" / "aws.log").exists() and not (tmp_path / "fake" / "job_args").exists()


@need_bash
def test_user_data_powers_off_when_s3_is_unreachable(tmp_path):
    s3, downs, boot = run_userdata(tmp_path, marks=["aws_down"])
    assert sorted(s3) == ["job.py", "job.py.lock"] and downs == ["-h +690", "-h now"]
    assert "upload failed: status.json" in boot

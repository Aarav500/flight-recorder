"""Tests of launch_j5_train.py, its pins, its approvals and the plan. None reaches AWS, git, a socket or runs/.

One fake, World, answers every aws and git call the launcher makes through _proc. It holds the committed files, the
bucket, the instances and the clock. An audit hook stops any real process, socket or file under runs/ while a test
of this file runs. The user data runs under bash with stand-ins for aws, shutdown and python3, when bash is here.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it. The approvals for main and relaunch, the decision on the trial and the predictions used below are made up
for the tests. The real ones are empty.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import fnmatch
import importlib.util
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import e1b_registry as REG
import j5_job as J
import j5_runs as R
import launch_j5_train as L

LANE = Path(L.__file__).resolve().parent
REPO = LANE.parents[1]
PLAN = LANE / ("PRESPEC.md" if (LANE / "PRESPEC.md").is_file() else "PRESPEC_DRAFT.md")
T0 = datetime(2027, 1, 5, 12, 0, tzinfo=timezone.utc)
LOCK = b"a stand-in for the lock\n"
TELLTALE = "7319045628"                    # planted in every result and job log; it must never come out
REGION1, REGION2 = L.REGION_ORDER[:2]
SELECTION, C28 = "experiments/j5_screen/selection.json", "experiments/c28_plan/PLAN.md"
FIRST = "experiments/j5_selection/selection.json"     # the first batch's own record, when SELECTION joins two batches
REAL_LAYOUTS = dict(L.LAYOUT_SHA256)       # J5's own. The fixture below puts this file's in their place
SIZES = tuple(range(20, 9, -1))            # the numbers of tasks J5 can run on

# ------------------------------------------------------------------------------------------
# the guard
STOPPED = ("subprocess.Popen", "os.system", "os.startfile", "os.exec", "os.spawn", "os.posix_spawn", "socket.connect",
           "socket.getaddrinfo", "socket.bind")
FILE_EVENTS = ("open", "os.listdir", "os.scandir", "os.mkdir", "os.rename", "os.remove", "os.rmdir")
GUARD = {"on": False, "allow": None, "opened": None}
REAL_RUNS = (REPO / "runs").as_posix().lower() + "/"


class Blocked(BaseException):
    pass


def _hook(event, args):
    if not GUARD["on"]:
        return
    if event in STOPPED and not (event == "subprocess.Popen" and GUARD["allow"] and args[0] == GUARD["allow"]):
        raise Blocked(event)
    if event in FILE_EVENTS and args and isinstance(args[0], (str, os.PathLike)):
        path = os.fspath(args[0]).replace("\\", "/")
        if (path.lower() + "/").startswith(REAL_RUNS):
            raise Blocked("runs/ was touched")
        if event == "open" and GUARD["opened"] is not None:
            GUARD["opened"].append(path)


sys.addaudithook(_hook)


@pytest.fixture(autouse=True)
def guard():
    GUARD.update(on=True, allow=None, opened=None)
    yield
    GUARD.update(on=False, allow=None, opened=None)


@pytest.mark.parametrize("act", [
    lambda: L._proc(["aws", "sts", "get-caller-identity"]), lambda: L._proc(["git", "status"]),
    lambda: subprocess.run([sys.executable, "-c", "0"]), lambda: os.system("aws"),
    lambda: socket.create_connection(("127.0.0.1", 9)), lambda: (REPO / "runs" / "j5" / "x").read_bytes(),
    lambda: list((REPO / "runs").iterdir())], ids=["aws", "git", "python", "system", "socket", "runs", "list"])
def test_the_hook_stops_the_real_thing(act):
    with pytest.raises(Blocked):
        act()


# ------------------------------------------------------------------------------------------
# made-up inputs
def receipt(digest_hex, kind="pending"):
    tag = {v: k for k, v in L.OTS_ATTESTATIONS.items()}[kind]
    return L.OTS_MAGIC + b"\x01\x08" + bytes.fromhex(digest_hex) + b"\x08" + b"\x00" + tag + b"\x03abc"


def dump(obj):
    return (json.dumps(obj, indent=1) + "\n").encode("ascii")


def sha(data):
    return L._sha(data)


def make_selection(pool_sha, n_eligible=22, n=24):
    walk = ["fn_%02d" % i for i in range(n)]
    drop = [3, 9] + [i for i in range(n - 1, -1, -1) if i not in (3, 9)]
    out = set(drop[:n - n_eligible])
    eligible = [w for i, w in enumerate(walk) if i not in out]
    return {"kind": "j5_selection", "batch": 1, "candidates_checked_against_pool_file": True,
            "template_checked": True, "order_seed_is_proposed_rule": True, "pool_sha256": pool_sha,
            "walk_order": walk, "eligible_walk": eligible, "primaries": eligible[:20],
            "candidates": {w: {"eligible": w in eligible} for w in walk}, "short_by": max(0, 20 - n_eligible),
            "second_batch_needed": n_eligible < 20}


def make_joined(one, pool_b2_sha, n_eligible, n=24):
    """The record that joins the first batch's, one, with a second batch, as the screen's eligibility.py writes it."""
    walk = ["more_%02d" % i for i in range(n)]
    two = walk[n - n_eligible:]
    second = {k: one[k] for k in ("kind", "candidates_checked_against_pool_file", "template_checked",
                                  "order_seed_is_proposed_rule")}
    second.update(batch=2, pool_sha256=pool_b2_sha, walk_order=walk, eligible_walk=two,
                  candidates={x: {"eligible": x in two} for x in walk})
    both = one["eligible_walk"] + two
    return {"kind": "j5_selection_combined", "eligible_walk": both, "pools": [one["pool_sha256"], pool_b2_sha],
            "primaries": both[:20], "n_eligible": len(both), "short_by": max(0, 20 - len(both)), "second": second,
            "first_selection_sha256": sha(dump(one))}


def make_layout(n=20):
    pairs, out = [(t, p) for p in range(4) for t in range(n)], []
    for i, (t, p) in enumerate(pairs):
        for k in (0, 1):
            pos = 2 * (i % 4) + k
            out.append({"instance": i // 4, "position": pos, "task_order": t, "pair": p, "seed": 1600 + 4 * t + p,
                        "condition": R.CONDITIONS[(k + i) % 2]})
    return "".join(json.dumps(r) + "\n" for r in out).encode("ascii")


def frozen_plan(hashes):
    """The plan as the freeze leaves it: no status paragraph, and 2.10 and 2.11 filled."""
    text = "\n\n".join(p for p in PLAN.read_text(encoding="ascii").split("\n\n") if not p.startswith("DRAFT, "))
    for name, h in hashes.items():
        text = re.sub(r"(?m)^\| %s \| [^|]+ \|$" % re.escape(name), "| %s | %s |" % (name, h), text)
    return text.replace("| filled at freeze |", "| made up for a test |").encode("ascii")


YES = {"main": {"runs": 160, "usd": 929.17, "question": "Can I run the 160 runs for at most USD 929.17?",
                "words": '2027-01-04 "a made-up yes"', "note": []},
       "relaunch": {"runs": 16, "usd": 1042.0, "words": '2027-01-04 "a made-up yes"', "note": [],
                    "question": "Can I run up to 16 relaunches, for at most USD 1,042 with main's cost in it?"}}
OSF = {"link": "https://osf.io/zwq92/", "submitted": "2026-12-22T05:00:20Z"}
LAYOUTS = {n: sha(make_layout(n)) for n in SIZES}                 # this file's own lists, in place of J5's


class World:
    """Git, AWS, the bucket and the clock, as far as the launcher can see them."""

    def __init__(self, root):
        self.root, self.now = root, T0
        self.sha, self.head, self.commits = "1" * 40, {}, {}
        self.ancestor = self.ignored = True
        self.ident = {"Account": L.ACCOUNT, "Arn": "arn:aws:iam::%s:user/launcher" % L.ACCOUNT}
        self.s3, self.ec2, self.trail = {}, {r: [] for r in L.REGION_ORDER}, {}
        self.quota = {r: 1000.0 for r in L.REGION_ORDER}
        self.ami_state, self.dry_code, self.no_capacity, self.script = "available", "DryRunOperation", False, []
        run_key = "arn:aws:s3:::%s/e1/*" % L.BUCKET
        self.policies = [{"Statement": [{"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
                                         "Resource": run_key}]}]
        self.fail = {}                      # {"s3 cp" or "iam ..." or another call's first two words: a rc or raise}
        self.calls, self.launches, self.uploads, self.at_launch = [], [], [], []
        self.check, self.bake_with, self.baked_from = [], {}, {}
        self.n = 0

    # files
    def put(self, path, data):
        self.head[path] = data
        f = self.root / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)

    def new_commit(self):
        self.commits[self.sha] = dict(self.head)
        self.sha = "%x" % (int(self.sha[0], 16) + 1) * 1 + self.sha[1:]

    def at(self, rev):
        return self.head if rev in ("HEAD", self.sha) else self.commits.get(rev, {})

    def json(self, path):
        return json.loads(self.head[path])

    def edit(self, path, change):
        d = self.json(path)
        change(d)
        self.put(path, dump(d))

    def pinned(self, name, data):
        f = L.PINNED_DIR / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)

    def set_plan(self, text):
        self.put(L.PRESPEC_PATH, text)
        self.put(L.PRESPEC_SHA_PATH, ("# made up\n%s  PRESPEC.md  2027-01-01T00:00:00Z\n" % sha(text)).encode())
        self.put(L.PRESPEC_PATH + ".ots", receipt(sha(text)))

    # the job
    def bake(self, row, commit, out_dir, pool_sha256, pool_path=J.POOL_PATH):
        self.baked_from[row["run_id"]] = pool_path
        d = Path(out_dir) / row["run_id"]
        d.mkdir(parents=True)
        (d / "job.py").write_bytes(("job of %s at %s\n" % (row["run_id"], commit)).encode())
        (d / "job.py.lock").write_bytes(LOCK)
        prov = {"run_id": row["run_id"], "stage": row["stage"], "git_commit": commit, "package_commit": J.E1B_COMMIT,
                "package_sha256": "5" * 64, "template_sha256": "6" * 64, "e1b_template_sha256": J.E1B_TEMPLATE_SHA256,
                "lock_sha256": J.E1B_LOCK_SHA256, "gate_sha256": J.E1B_GATE_SHA256, "pool_sha256": pool_sha256,
                "job_sha256": sha((d / "job.py").read_bytes())}
        prov.update(self.bake_with)
        return d / "job.py", prov

    # processes
    def proc(self, argv):
        name = "git" if argv[0] == "git" else "aws"
        a = argv[4:] if name == "git" else argv[1:]
        self.calls.append((name,) + tuple(a))
        rc, out, err = getattr(self, name)(a)
        out = out if isinstance(out, bytes) else json.dumps(out).encode() if out is not None else b""
        return SimpleNamespace(returncode=rc, stdout=out, stderr=err.encode())

    def aws_calls(self):
        return [c for c in self.calls if c[0] == "aws"]

    def git(self, a):
        if a[0] == "rev-parse":
            x = a[-1][:-len("^{commit}")]
            got = self.sha if x in ("HEAD", self.sha) else x if x in self.commits else None
            return (0, got.encode(), "") if got else (1, b"", "")
        if a[0] == "cat-file":
            rev, path = a[2].split(":", 1)
            data = self.at(rev).get(path)
            return (0, data, "") if data is not None else (128, b"", "")
        if a[0] == "merge-base":
            return 0 if self.ancestor else 1, b"", ""
        if a[0] == "ls-tree":
            return 0, "\n".join(p for p in self.at(a[3]) if p.startswith(a[4])).encode(), ""
        assert a[0] == "check-ignore", a
        return 0 if self.ignored else 1, b"", ""

    @staticmethod
    def error(code, op="An"):
        return 254, None, "An error occurred (%s) when calling the %s operation: made up" % (code, op)

    def aws(self, a):
        what = " ".join(a[:2])
        bad = self.fail.get(what)
        if isinstance(bad, BaseException):
            raise bad
        if bad is not None:
            return (bad, None, "made-up failure") if isinstance(bad, int) else bad
        opt = {}
        for x in a[2:]:
            if x.startswith("--"):
                key = x
                opt[key] = []
            elif opt:
                opt[key].append(x)
        region = opt["--region"][0]
        assert opt["--profile"] == [L.CALLER_PROFILE_DEFAULT]
        if what == "sts get-caller-identity":
            return 0, self.ident, ""
        if a[0] == "s3":
            return self.s3_call(a)
        return getattr(self, what.replace(" ", "_").replace("-", "_"))(region, opt)

    def s3_call(self, a):
        head = "s3://%s/" % L.BUCKET
        if a[1] == "ls":
            keys = sorted(k for k in self.s3 if k.startswith(a[2][len(head):]))
            text = "".join("2027-01-05 12:00:00 %10d %s\n" % (len(self.s3[k]), k) for k in keys)
            return (0 if keys else 1), text.encode(), ""
        src, dst = a[2:4]
        if "--recursive" in a:
            assert a[a.index("--include") + 1] == "*/status.json"
            for k, v in self.s3.items():
                if k.startswith(src[len(head):]) and fnmatch.fnmatch(k, "*/status.json"):
                    f = Path(dst) / k[len(src[len(head):]):]
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_bytes(v)
        elif dst.startswith(head):
            self.uploads.append(dst[len(head):])
            self.s3[dst[len(head):]] = Path(src).read_bytes()
        elif src[len(head):] in self.s3:
            Path(dst).write_bytes(self.s3[src[len(head):]])
        else:
            return 1, None, "no such key"
        return 0, None, ""

    def service_quotas_get_service_quota(self, region, opt):
        assert opt["--quota-code"] == [L.QUOTA_CODE]
        return 0, {"Quota": {"Value": self.quota[region]}}, ""

    def ec2_describe_images(self, region, opt):
        known = opt["--image-ids"] == [L.REGIONS[region]["ami"]]
        return 0, {"Images": [{"State": self.ami_state}] if known else []}, ""

    def ec2_describe_instances(self, region, opt):
        got = self.ec2[region]
        if "--instance-ids" in opt:
            got = [i for i in got if i["InstanceId"] in opt["--instance-ids"]]
            if not got:
                return self.error("InvalidInstanceID.NotFound", "DescribeInstances")
        for f in opt.get("--filters", ()):
            key, vals = re.fullmatch(r"Name=([^,]+),Values=(.+)", f).groups()
            vals = vals.split(",")

            def value(i):
                if key.startswith("tag:"):
                    return {t["Key"]: t["Value"] for t in i.get("Tags", ())}.get(key[4:], "")
                return {"instance-type": i["InstanceType"], "instance-state-name": i["State"]["Name"],
                        "client-token": i.get("ClientToken", "")}[key]
            got = [i for i in got if any(fnmatch.fnmatchcase(value(i), v) for v in vals)]
        return 0, {"Reservations": [{"Instances": [i]} for i in got]}, ""

    def start(self, region, spec=None, kind="g6e.xlarge", state="running", **more):
        self.n += 1
        spec = spec or {}
        i = {"InstanceId": "i-%017x" % self.n, "InstanceType": kind, "State": {"Name": state},
             "ImageId": spec.get("ImageId"), "CpuOptions": {"CoreCount": 2, "ThreadsPerCore": 2},
             "LaunchTime": self.now.isoformat(), "ClientToken": spec.get("ClientToken", ""),
             "Tags": [t for s in spec.get("TagSpecifications", ()) for t in s["Tags"]], "StateTransitionReason": ""}
        i.update(more)
        self.ec2[region].append(i)
        return i

    def ec2_run_instances(self, region, opt):
        spec = json.loads(Path(opt["--cli-input-json"][0][len("file://"):]).read_text())
        ud = Path(opt["--user-data"][0][len("file://"):]).read_text()
        if "--dry-run" in opt:
            return self.error(self.dry_code, "RunInstances") if self.dry_code else (0, {"Instances": []}, "")
        self.launches.append((region, spec, ud))
        self.at_launch.append({"lock": L.lock_text(), "uploads": list(self.uploads), "submits": L.read_state(
            "submits.json", list), "launches": L.read_state("launches.json", list)})
        act = self.script.pop(0) if self.script else "InsufficientInstanceCapacity" if self.no_capacity else "ok"
        if callable(act):
            act(self)
            act = "ok"
        same = [i for i in self.ec2[region] if i["ClientToken"] == spec["ClientToken"]]
        if act in ("lost, none up", "ok", "lost", "kill", "garbage", "no id"):
            if act == "lost, none up":
                raise subprocess.TimeoutExpired("aws", 1)
            i = same[0] if same else self.start(region, spec)
            if act == "lost":
                raise subprocess.TimeoutExpired("aws", 1)
            if act == "kill":
                raise KeyboardInterrupt
            return 0, {"ok": {"Instances": [i]}, "garbage": b"<html>", "no id": {}}[act], ""
        return self.error(act, "RunInstances")

    def iam_get_instance_profile(self, region, opt):
        return 0, {"InstanceProfile": {"Roles": [{"RoleName": "r"}]}}, ""

    def iam_list_role_policies(self, region, opt):
        return 0, {"PolicyNames": [str(i) for i in range(len(self.policies))]}, ""

    def iam_get_role_policy(self, region, opt):
        return 0, {"PolicyDocument": self.policies[int(opt["--policy-name"][0])]}, ""

    def iam_list_attached_role_policies(self, region, opt):
        return 0, {"AttachedPolicies": [{"PolicyArn": "arn:aws:iam::aws:policy/other"}]}, ""

    def iam_get_policy(self, region, opt):
        return 0, {"Policy": {"DefaultVersionId": "v1"}}, ""

    def iam_get_policy_version(self, region, opt):
        return 0, {"PolicyVersion": {"Document": {"Statement": {"Effect": "Allow", "Action": "ssm:*",
                                                                "Resource": "*"}}}}, ""

    def cloudtrail_lookup_events(self, region, opt):
        return 0, {"Events": self.trail.get(region, [])}, ""

    # what the instances do
    def instance(self, iid):
        return next(i for got in self.ec2.values() for i in got if i["InstanceId"] == iid)

    def write_run(self, stage, run_id, rc=0, result=True, ts=None, step=399, files=True):
        base = "e1/j5/%s/%s/" % (stage, run_id)
        secret = ('{"run_id": "%s", "j05": 0.%s}' % (run_id, TELLTALE)).encode()
        out = {"boot.log": ("%s: start %s\n%s: end rc=%s %s\n" % (run_id, L._utc(self.now), run_id, rc,
                                                                 L._utc(self.now))).encode()}
        if files:
            out["job.log"] = b"step 1 judge 0.%s\n" % TELLTALE.encode()
            if result:
                out["result.json"] = secret
        out["MANIFEST.sha256"] = "".join("%s  %s\n" % (sha(v), k) for k, v in out.items()).encode()
        st = {"run_id": run_id, "step": step, "rc": rc, "ts": ts or L._utc(self.now)}
        out["status.json"] = json.dumps(st).encode()
        self.s3.update({base + k: v for k, v in out.items()})

    def end(self, iid, hours, reason=True):
        i = self.instance(iid)
        at = datetime.fromisoformat(i["LaunchTime"]) + timedelta(hours=hours)
        i["State"]["Name"] = "terminated"
        i["StateTransitionReason"] = "User initiated (%s GMT)" % at.strftime("%Y-%m-%d %H:%M:%S") if reason else ""
        self.now = max(self.now, at + timedelta(minutes=1))


@pytest.fixture
def w(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    world = World(root)
    runs = root / "runs" / "j5"
    for k, v in {"ROOT": root, "RUNS_DIR": runs, "STATE_DIR": runs / "train_state", "PINNED_DIR": runs / "pinned",
                 "_proc": world.proc, "_now": lambda: world.now, "_sleep": lambda s: None, "aws_exe": lambda: "aws",
                 "_CALLER": {"kind": None, "allow_root": False}, "LAYOUT_SHA256": LAYOUTS}.items():
        monkeypatch.setattr(L, k, v)
    monkeypatch.setattr(J, "check", lambda: list(world.check))
    monkeypatch.setattr(J, "bake", world.bake)
    monkeypatch.setattr(J, "_git", lambda *a: pytest.fail("j5_job started git"))
    monkeypatch.setattr(J, "E1B_LOCK_SHA256", sha(LOCK))
    monkeypatch.setattr(os, "fsync", lambda fd: None)
    for k in L.CREDENTIAL_ENV + ("AWS_PROFILE",):
        monkeypatch.delenv(k, raising=False)
    ready_trial(world)
    return world


def ready_trial(w):
    """Everything the trial needs, committed and pinned."""
    pool = b"# a made-up pool\n"
    selection = dump(make_selection(sha(pool)))
    w.put(J.POOL_PATH, pool)
    w.put(J.POOL_PATH + ".ots", receipt(sha(pool)))
    w.put(SELECTION, selection)
    w.put(SELECTION + ".ots", receipt(sha(selection)))
    code = {n: ("# %s\n" % n).encode() for n in L.MUST_BIND}
    for n, data in code.items():
        w.put("%s/%s" % (L.LANE, n), data)
    w.set_plan(frozen_plan({n: sha(d) for n, d in code.items()}))
    w.put(L.REGISTRY, b"# the registry\n")
    w.put(L.E1B_LAUNCHER, b"# E1b's launcher\n")
    w.commits[J.E1B_COMMIT] = {L.E1B_LAUNCHER: b"# E1b's launcher\n"}
    plan, layout = b"# J5's plan\n\nIt says: a DRAFT inside a sentence is fine.\n", make_layout()
    w.pinned("PRESPEC.md", plan)
    w.pinned("PRESPEC.md.ots", receipt(sha(plan)))
    w.pinned("layout.jsonl", layout)
    pins = json.loads((LANE / "pins.json").read_text(encoding="ascii"))
    pins["pool"]["sha256"] = sha(pool)
    pins["second_batch"] = dict.fromkeys(pins["second_batch"], "")            # one batch, unless a test joins two
    pins["selection"] = {"path": SELECTION, "sha256": sha(selection)}
    pins["j5_plan"] = {"commit": "d" * 40, "sha256": sha(plan)}
    pins["rhob_code"] = {n: "e" * 64 for n in pins["rhob_code"]}
    pins["layout"]["sha256"] = sha(layout)
    pins["predictions"]["sha256"], pins["trial_report"]["sha256"] = "", ""
    pins["c28"] = {"path": "", "sha256": ""}
    pins["gen_predictions_3"]["sha256"] = sha(b"generator predictions\n")
    for k in list(L.FACTS)[:4]:
        pins["launch_gate"][k] = {"met": "yes", "date": "2027-01-02", "evidence": "a made-up record"}
    w.put(L.PINS_PATH, dump(pins))
    appr = json.loads((LANE / "approvals.json").read_text(encoding="ascii"))
    appr["model_files"][2].update(bytes=3098000000, largest_bytes=3087000000)
    appr["trial_decision"].update(report_sha256="", question="", words="")
    w.put(L.APPROVALS_PATH, dump(appr))


def go(w, *args, rc=None):
    """main() as the command line runs it -> what it printed. No line may hold a private name or the telltale."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        got = L.main([w.sha if a == "C" else a for a in args])
    out = buf.getvalue()
    for private in (L.BUCKET, L.ACCOUNT, "arn:aws", str(Path.home()), Path.home().as_posix(), TELLTALE):
        assert private not in out
    assert rc is None or got == rc, out
    return out


def submit(w, stage, *more, rc=0):
    return go(w, stage, "--commit", "C", "--submit", *more, rc=rc)


def records(w, stage=None):
    return [r for r in L.read_state("launches.json", list) if stage in (None, r["stage"])]


def make_report(w):
    recs = records(w, "trial")
    return {"schema": "j5.trial_report/1", "created_utc": "2027-01-06T00:00:00Z", "git_commit": recs[0]["git_commit"],
            "runs": [{"run_id": r["run_id"], "condition": r["condition"], "seed": r["seed"], "finished": True,
                      "rc": 0, "own_hours": 1.1} for r in recs],
            "instance": {"hours": 5.0, "final": True, "source": "end", "hours_per_run": 1.25},
            "export": {"loads": True, "error_type": None, "error_file": None, "manifest_sha256": "9" * 64},
            "twins": [{"run_id": r["run_id"], "keeps_gate": True} for r in recs if r["condition"] == "judgegate"],
            "limits": {"hours_per_run": 1.509}, "go": True, "why_not": []}


def save_report(w, report):
    f = L.RUNS_DIR / "trial" / "trial_report.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(dump(report))
    w.edit(L.PINS_PATH, lambda p: p["trial_report"].update(sha256=sha(dump(report))))


def over_limit(w, change=None, own=((3, 1.654),)):
    """The trial's report with these runs over the limit and the no go that trial_report.py gives it. change is made
    last, and the report is saved and pinned."""
    report = make_report(w)
    for i, hours in own:
        report["runs"][i]["own_hours"] = hours
    report.update(go=False, why_not=["%s took over 1.509 hours" % report["runs"][i]["run_id"] for i, _ in own])
    if change:
        change(report)
    save_report(w, report)
    return report


def settle(w, **cell):
    """The author's made-up decision on the report that's pinned now."""
    cell = dict({"report_sha256": w.json(L.PINS_PATH)["trial_report"]["sha256"], "words": GO_ON,
                 "question": "One trial run took 1.654 hours. Do the main runs go on?"}, **cell)
    w.edit(L.APPROVALS_PATH, lambda a: a["trial_decision"].update(cell))


GO_ON = '2027-01-06 "a made-up yes to going on"'


def run_trial(w):
    submit(w, "trial")
    recs = records(w, "trial")
    w.now += timedelta(hours=5)
    for r in recs:
        w.write_run("trial", r["run_id"])
    w.end(recs[0]["instance_id"], 5.0)
    go(w, "trial", "--status", rc=0)
    go(w, "trial", "--collect", rc=0)


SNAP = {}


def once(build):
    """The ready state of a stage is built by one test, and copied into the world of every later one."""
    def ready(w):
        if build not in SNAP:
            build(w)
            files = {p.relative_to(w.root): p.read_bytes() for p in w.root.rglob("*") if p.is_file()}
            SNAP[build] = copy.deepcopy({k: v for k, v in vars(w).items() if k != "root"}), files
            return
        state, files = SNAP[build]
        vars(w).update(copy.deepcopy(state))
        for name, data in files.items():
            f = w.root / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
    return ready


def sample_export(w, **prov):
    """runs/j5/sample/export/ with a made-up stage 3 in it, and the hashes its manifest gives."""
    files = {"provenance.json": dump(dict({
        "pool_sha256": sha(w.head[J.POOL_PATH]), "selection_sha256": sha(w.head[SELECTION]),
        "pool_b2_sha256": w.json(L.PINS_PATH)["second_batch"]["pool_sha256"] or None}, **prov)),
             "rows.jsonl": b"made-up rows\n", "selection.json": b"[]\n"}
    listed = {n: sha(b) for n, b in files.items()}
    files["MANIFEST.sha256"] = ("# made up\n" + "".join("%s  %s\n" % (h, n) for n, h in listed.items())).encode()
    folder = L.RUNS_DIR / "sample" / "export"
    folder.mkdir(parents=True, exist_ok=True)
    for n, b in files.items():
        (folder / n).write_bytes(b)
    return listed


def predictions(w):
    """A made-up predictions file for the pinned selection and that export. Each prediction holds the telltale."""
    listed = sample_export(w)
    tasks = {t: {"input_type": "x", "order": i, "role": "primary", "P0": i, "P8": float("0." + TELLTALE)}
             for i, t in enumerate(w.json(SELECTION)["primaries"])}
    return {"schema": "j5.predictions/1", "source": listed["rows.jsonl"], "provenance": listed["provenance.json"],
            "tasks": tasks}


def pin_predictions(w, data):
    w.pinned("predictions.json", data)
    w.pinned("predictions.json.ots", receipt(sha(data)))
    w.pinned("predictions.sha256", ("%s  predictions.json  2027-01-03T00:00:00Z\n" % sha(data)).encode())
    w.edit(L.PINS_PATH, lambda p: p["predictions"].update(sha256=sha(data)))


def build_main(w):
    """The trial has run and its report is in; main and relaunch have a made-up yes."""
    run_trial(w)
    w.new_commit()
    gen3, c28 = b"generator predictions\n", b"# C28's plan\n\nFinal text.\n"
    pin_predictions(w, dump(predictions(w)))
    w.pinned("GEN_PREDICTIONS_3.md", gen3)
    w.pinned("GEN_PREDICTIONS_3.md.ots", receipt(sha(gen3), "Bitcoin"))
    w.put(C28, c28)
    w.put(C28 + ".ots", receipt(sha(c28)))

    def fill(p):
        p["c28"] = {"path": C28, "sha256": sha(c28)}
        p["launch_gate"]["baseline_learns"] = {"met": "yes", "date": "2027-01-06", "evidence": "the trial's report"}
    w.edit(L.PINS_PATH, fill)
    save_report(w, make_report(w))
    w.edit(L.APPROVALS_PATH, lambda a: a.update(copy.deepcopy(YES), osf=dict(OSF)))


ready_main = once(build_main)


def finish_main(w, failed, hours=10.0, collect=True):
    """Every launched main run ends. failed: {index in launch order: (rc, ts or None)}; None as rc means lost."""
    recs = records(w, "main")
    w.now += timedelta(hours=hours)
    for i, r in enumerate(recs):
        rc, ts = failed.get(i, (0, None))
        if rc is None:
            w.write_run("main", r["run_id"], None, files=False, ts=ts)
        else:
            w.write_run("main", r["run_id"], rc, result=rc == 0, ts=ts)
    for iid in dict.fromkeys(r["instance_id"] for r in recs):
        w.end(iid, hours)
    if collect:
        go(w, "main", "--status", rc=0)
        go(w, "main", "--collect", rc=0)
    return recs


@once
def ready_relaunch(w):
    ready_main(w)
    submit(w, "main", "--max-instances", "2")
    finish_main(w, {3: (1, None), 9: ("stalled", None)})


READY = {"trial": lambda w: None, "main": ready_main, "relaunch": ready_relaunch}


def clear(w):
    w.calls, w.launches, w.uploads, w.at_launch = [], [], [], []


def tree():
    """Every local record, to show that a refusal changed nothing."""
    return {p.relative_to(L.RUNS_DIR).as_posix(): p.read_bytes() for p in L.RUNS_DIR.rglob("*") if p.is_file()}


# ------------------------------------------------------------------------------------------
# constants, --plan, and the two JSON files as written
def test_the_worst_cases_to_the_cent():
    rate = L.ALL_IN_USD_H
    assert round(rate, 6) == 1.877111
    for n, runs, hours, all_in, listed in ((1, 4, 12.75, 23.93, 23.73), (20, 8, 495, 929.17, 921.20),
                                           (12, 8, 297, 557.50, 552.72), (10, 8, 247.5, 464.58, 460.60),
                                           (19, 8, 470.25, 882.71, 875.14), (18, 8, 445.5, 836.25, 829.08),
                                           (1, 1, 3.75, 7.04, 6.98), (16, 1, 60, 112.63, 111.66)):
        assert n * L.worst_h(runs) == hours
        assert round(hours * rate, 2) == all_in and round(hours * L.LIST_USD_H, 2) == listed
    assert round(555 * rate, 2) == 1041.80 and round(555 * L.LIST_USD_H, 2) == 1032.86
    assert [round(L.stage6_worst_usd(n), 2) for n in (20, 19, 18, 12)] == [1041.80, 995.34, 948.88, 670.13]
    assert [L.main_floor_usd(n) for n in (20, 19, 18, 12)] == [929.17, 882.72, 836.26, 557.51]     # rounded up
    assert L.cost_line(1, 4)[:2] == ["4.79 h, USD 9.00 (list 8.92)", "6.04 h, USD 11.33 (list 11.23)"]
    assert L.cost_line(20, 8)[:2] == ["191.68 h, USD 359.80 (list 356.72)", "241.44 h, USD 453.21 (list 449.32)"]


def test_the_timers_and_the_price_are_e1bs():
    for name in ("PER_RUN_MIN", "KILL_AFTER_S", "STALL_MIN", "BACKSTOP_PAD_MIN", "BOOT_SLACK_MIN", "VOLUME_GB"):
        assert getattr(L, name) == L.e1b_literal(name), name
    text = (REPO / L.E1B_LAUNCHER).read_text(encoding="utf-8")
    assert re.search(r"(?m)^TICK_S, PUSH_S = 60, 300\b", text) and (L.TICK_S, L.PUSH_S) == (60, 300)
    assert REG.PRICE[L.ITYPE] == L.LIST_USD_H
    with pytest.raises(ImportError):
        L.e1b_literal("NO_SUCH_NAME")


def tasks_pinned():
    """The number of tasks that pins.json's layout is for: 20 in the draft, and the selection's after the freeze."""
    pinned = json.loads((LANE / "pins.json").read_text(encoding="ascii"))["layout"]["sha256"]
    return next(n for n, h in REAL_LAYOUTS.items() if h == pinned)


def test_the_plan_mode_contacts_nothing_and_refuses_the_160(monkeypatch):
    monkeypatch.setattr(L, "_proc", lambda argv: pytest.fail("--plan started a process"))
    monkeypatch.setattr(J, "bake", lambda *a: pytest.fail("--plan baked"))
    out = go(None, "--plan", "--show-userdata", rc=0)
    assert "at most  12.75 h, USD 23.93" in out and "at most  495.00 h, USD 929.17" in out
    assert "main, 20 tasks: 160 run(s) on 20 instance(s)" in out and "main, 9 tasks" not in out
    for n in SIZES[1:]:
        assert re.search(r"(?m)^main, %d tasks: %d run\(s\) on %d instance\(s\), at most %.2f h, USD %.2f " % (
            n, 8 * n, n, 24.75 * n, 24.75 * n * L.ALL_IN_USD_H), out), n
    assert "USD 1041.80 for 20 tasks" in out and "670.13 for 12" in out
    assert re.search(r'trial: 4 runs, at most USD 24\.00, 2026-12-22 "yes, run the 4-run J5 trial', out)
    a = json.loads((LANE / "approvals.json").read_text(encoding="ascii"))
    for stage in ("main", "relaunch"):              # their cells are filled once the trial has passed
        assert ("  %s: %d runs, at most USD %.2f, " % (stage, a[stage]["runs"], a[stage]["usd"])
                if a[stage]["words"] else "  %s: REFUSED. the author hasn't said yes" % stage) in out
    d = a["trial_decision"]                         # filled only if the author says yes to going on
    assert "  the author's decision on the trial's report: %s\n" % (
        "%s, on the one with SHA-256 %s" % (d["words"], d["report_sha256"]) if d["words"] else "none") in out
    assert "shutdown -h +750" in out and "RUN_4=SHA256_4" in out


def test_approvals_json_as_written():
    """main's cell is for 160 runs in the draft. Once pins.json has the layout for N tasks, a yes in it has to be for
    8 x N, and an empty cell may hold either number. The cell is filled after the trial, when no hash can change."""
    a, n = json.loads((LANE / "approvals.json").read_text(encoding="ascii")), tasks_pinned()
    yes = '2026-12-22 "yes, run the 4-run J5 trial after the screen"'
    both = '2026-12-22 "yes to both, the downloads and the results files"'
    assert set(a) == {"trial", "main", "relaunch", "trial_decision", "model_files", "model_files_words",
                      "model_files_note", "caller_root", "osf", "second_batch_declined"}
    said = L.trial_decision(a)                      # empty until the author has decided, and then whole
    assert set(said.values()) == {""} or (re.fullmatch("[0-9a-f]{64}", said["report_sha256"]) and
                                          L.decision_problem(said, said["report_sha256"]) is None)
    for need in ("If not, nothing more launches until the author decides.",
                 "stay empty until the author has said yes", "After a no the cell stays empty",
                 "isn't a yes to main or the relaunches"):
        assert need in " ".join(a["trial_decision"]["note"]), need
    assert set(a["osf"]) == {"link", "submitted"} and all(isinstance(v, str) for v in a["osf"].values())
    second = a["second_batch_declined"]
    # The cell is for going on without a second batch. One was screened, so it stays as it was, with no words.
    assert set(second) == {"covers", "words"} and {18, 19} <= set(second["covers"]) <= set(range(10, 20))
    assert L.words_problem(second["words"]) is None or second == {"covers": [18, 19], "words": ""}
    assert a["trial"] == {"runs": 4, "usd": 24.0, "words": yes, "note": [], "question": (
        "Can I run the 4-run J5 trial on AWS after the screen, about USD 9 expected and at most about USD 24?")}
    for stage, runs in (("main", {160, 8 * n}), ("relaunch", {16})):
        if a[stage]["words"]:                       # a later yes has to be a whole one
            assert L.cell_problems(a, stage, n) == []
            continue
        note = " ".join(a[stage].pop("note"))
        assert a[stage] == {"runs": a[stage]["runs"], "usd": None, "question": "", "words": ""}
        assert a[stage]["runs"] in runs
        for need in ("2026-12-22", "conditional yes", '"yes, run the 160 runs after the trial passes"', "USD 1,042",
                     "up to 16 relaunches inside it", "stay empty until the trial has passed"):
            assert need in note, need
        a[stage]["note"] = []
        assert any("hasn't said yes" in p for p in L.cell_problems(a, stage, n))
        assert L.root_problem(a, stage)
    assert L.cell_problems(a, "trial", n) == [] and L.root_problem(a, "trial") is None
    assert "trial" in a["caller_root"]["covers"] and set(a["caller_root"]) == {"covers", "words", "note"}
    for words, note in ((a["model_files_words"], a["model_files_note"]),
                        (a["caller_root"]["words"], a["caller_root"]["note"])):
        assert words[:2] == [yes, both] and L.yeses_problem(words) is None
        for need in ('"Is it yes to both: the root login with those downloads, and moving the results files into the '
                     'private joint repo?"', "the AWS root login, no budget alert, and the three Qwen models with "
                     "the Python packages, to AWS machines only", "had also named the root login and the models"):
            assert need in " ".join(note), need
    size = {"bytes", "largest_bytes"}               # the third model's sizes get filled before the freeze
    assert a["model_files"][:2] == list(L.MODEL_FILES[:2])
    assert {k: v for k, v in a["model_files"][2].items() if k not in size} == {
        k: v for k, v in L.MODEL_FILES[2].items() if k not in size}
    assert len({a["model_files"][2][k] is None for k in size}) == 1
    assert [m["revision"] for m in a["model_files"]] == [
        J.REVISIONS[k] for k in ("policy", "judge_small", "judge_big")]


def test_pins_json_as_written():
    p = json.loads((LANE / "pins.json").read_text(encoding="ascii"))
    assert set(p) == set(L.PIN_FORMS) | {"schema", "launch_gate"} and p["schema"] == L.PINS_SCHEMA
    filled = {k: v for k, v in L.pin_leaves(p).items() if v}
    assert filled["pool.path"] == J.POOL_PATH
    assert filled["gen_predictions_3.sha256"] == "b95e32efdcadf6509b133ac070522bba1745e6ffa1bcac9cce4d097af4f86249"
    assert "layout.sha256" in filled and all(re.fullmatch(L.PIN_FORMS[k.split(".")[0]][k.split(".", 1)[1]], v)
                                             for k, v in filled.items())
    assert set(p["launch_gate"]) == set(L.FACTS)
    for name, c in p["launch_gate"].items():                       # each cell is empty, or records its fact whole
        assert set(c) == {"met", "date", "evidence"}, name
        assert not any(c.values()) or L.fact_problem(c, name) is None, name


def test_the_real_layouts_are_the_ones_held_here(rhob_dir):
    """One for each number of tasks J5 can run on. Below 10 J5's plan stops, and its own code gives no list."""
    assert tuple(sorted(L.LAYOUT_SHA256, reverse=True)) == SIZES and (R.MIN_TASKS, R.MAX_TASKS) == (10, 20)
    data = (rhob_dir / "layout.jsonl").read_bytes()
    assert len(R.read_layout(data, L.LAYOUT_SHA256[20], 20)) == 160
    pinned = json.loads((LANE / "pins.json").read_text(encoding="ascii"))["layout"]["sha256"]
    assert pinned in L.LAYOUT_SHA256.values()
    spec = importlib.util.spec_from_file_location("rhob_layout_for_launch_test", rhob_dir / "j5_layout.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for n, want in L.LAYOUT_SHA256.items():                      # one JSON row a line, as j5_layout.py prints it
        data = "".join(json.dumps(r) + "\n" for r in mod.layout(n)).encode("ascii")
        rows = R.read_layout(data, want, n)
        assert len(rows) == 8 * n
        assert {r["instance"] for r in rows} == {r["task_order"] for r in rows} == set(range(n))
    with pytest.raises(ValueError):
        mod.layout(9)


@pytest.mark.parametrize("cell,stage,why", [
    ({"words": ""}, "main", "is empty"), ({"words": '2027-01-04 "yes" is pending'}, "main", "says 'pending'"),
    ({"words": '"yes"'}, "main", "no YYYY-MM-DD"), ({"words": "2027-13-04 \"yes\""}, "main", "no YYYY-MM-DD"),
    ({"words": "2027-01-04 yes"}, "main", "no quoted words"), ({"usd": 929.16}, "main", "at least USD 929.17"),
    ({"usd": None}, "main", "no ceiling"), ({"runs": 159}, "main", "covers 159 runs, not 160"),
    ({"question": "Can I run them for USD 929.17?"}, "main", "doesn't name 160"),
    ({"question": "Can I run the 160 runs?"}, "main", "doesn't name 929.17"),
    ({"runs": 17, "usd": 200.0}, "relaunch", "covers 17 runs, not 16"),
    ({"usd": 112.63}, "relaunch", "at least USD 112.64"),
    ({"runs": True}, "relaunch", "no number of runs")])
def test_a_cell_that_isnt_a_whole_yes(cell, stage, why):
    appr = {stage: dict(YES[stage], **cell)}
    assert any(why in p for p in L.cell_problems(appr, stage, 20)), L.cell_problems(appr, stage, 20)
    assert L.cell_problems({stage: YES[stage]}, stage, 20) == []


@pytest.mark.parametrize("n,runs,usd", [(20, 160, 929.17), (19, 152, 882.72), (18, 144, 836.26), (12, 96, 557.51)])
def test_mains_cell_follows_the_number_of_tasks(n, runs, usd):
    def cell(k, x):
        return {"main": dict(YES["main"], runs=k, usd=x, question="May the %d runs cost USD %.2f?" % (k, x))}
    assert L.cell_problems(cell(runs, usd), "main", n) == []
    assert L.cell_problems(cell(runs, usd - 0.01), "main", n) == [
        "the main cell's ceiling is USD %.2f, not at least USD %.2f" % (usd - 0.01, usd)]
    for other_n in set(SIZES) - {n}:
        assert "the main cell covers %d runs, not %d" % (8 * other_n, runs) in L.cell_problems(
            cell(8 * other_n, 929.17), "main", n)


def test_every_yes_of_a_list_has_to_count():
    yes = '2027-01-04 "a made-up yes"'
    assert L.yeses_problem(yes) is None and L.yeses_problem([yes, yes]) is None
    for bad in ("", [], [yes, ""], [yes, "2027-01-04 yes"], ["", yes], [yes, None], None, {"words": yes}):
        assert L.yeses_problem(bad), bad


def test_the_trials_ceiling_is_exactly_24():
    a = json.loads((LANE / "approvals.json").read_text(encoding="ascii"))
    for usd in (23.99, 24.01, 100.0):
        assert L.cell_problems({"trial": dict(a["trial"], usd=usd)}, "trial", 20)
    assert L.cell_problems({"trial": dict(a["trial"], question="Can I run the 4-run trial?")}, "trial", 20)


# ------------------------------------------------------------------------------------------
# the dry run, and every refusal alone
@pytest.mark.parametrize("stage", L.STAGES)
def test_a_dry_run_passes_and_does_nothing(w, stage):
    READY[stage](w)
    clear(w)
    before = tree()
    out = go(w, stage, "--commit", "C", rc=0)
    assert "Every check passes" in out and "would REFUSE" not in out
    assert w.launches == [] and w.uploads == [] and tree() == before
    assert ("baseline_learns: not known yet; the trial measures it" in out) == (stage == "trial")


def other(w, path, data):
    """A commit that differs from HEAD in one file, to pass as --commit."""
    w.commits["c" * 40] = dict(w.head, **{path: data})
    w.use = "c" * 40


def rebind(w, change):
    w.set_plan(change(w.head[L.PRESPEC_PATH].decode()).encode())


def gate(w, key, **cell):
    w.edit(L.PINS_PATH, lambda p: p["launch_gate"][key].update(cell))


def appr(w, stage, **cell):
    w.edit(L.APPROVALS_PATH, lambda a: a[stage].update(cell))


def repin(w, cell, **kw):
    w.edit(L.PINS_PATH, lambda p: p[cell].update(kw))


def unlink(name):
    (L.PINNED_DIR / name).unlink()


def new_selection(w, **kw):
    data = dump(make_selection(sha(w.head[J.POOL_PATH]), **kw))
    w.put(SELECTION, data)
    w.put(SELECTION + ".ots", receipt(sha(data)))
    repin(w, "selection", sha256=sha(data))


def tamper(name, change):
    d = json.loads((L.STATE_DIR / name).read_text())
    change(d)
    L.write_json(L.STATE_DIR / name, d)


def old_miss(w):
    w.no_capacity = True
    submit(w, "trial", rc=1)
    w.no_capacity = False


def later(w, hours):
    w.now += timedelta(hours=hours)


def set_hours(**hours):
    def change(d):
        for r in records(None, "main"):
            d[r["instance_id"]] = hours
    tamper("instance_hours.json", change)


def repredict(w, change):
    d = predictions(w)
    change(d)
    pin_predictions(w, dump(d))


def reorder(d):
    d["tasks"] = {t: dict(v, order=19 - v["order"]) for t, v in d["tasks"].items()}


def drop_half(d):
    d["tasks"] = dict(list(d["tasks"].items())[:10])


def other_tasks(d):
    d["tasks"] = {"other_%02d" % i: v for i, v in enumerate(d["tasks"].values())}


def short(w, n, words="", covers=(18, 19)):
    """n eligible tasks, and the layout for n pinned, with these words in the cell that declines a second batch."""
    new_selection(w, n_eligible=n)
    repin(w, "layout", sha256=sha(make_layout(n)))
    w.pinned("layout.jsonl", make_layout(n))
    w.edit(L.APPROVALS_PATH, lambda a: a.update(second_batch_declined={"covers": list(covers), "words": words}))


NO_SECOND = '2027-01-04 "a made-up no to a second batch"'


def both(w, n1=12, n2=9, change=None):
    """The selection joins two screen batches, with n1 and n2 eligible tasks, and all that it needs is pinned. change
    is made to the joined record first."""
    pool2, one = b"# a made-up second pool\n", make_selection(sha(w.head[J.POOL_PATH]), n_eligible=n1)
    record = make_joined(one, sha(pool2), n2)
    n = len(record["primaries"])
    if change:
        change(record)
    for path, data in ((J.POOL_B2_PATH, pool2), (FIRST, dump(one)), (SELECTION, dump(record))):
        w.put(path, data)
        w.put(path + ".ots", receipt(sha(data)))
    repin(w, "selection", sha256=sha(dump(record)))
    repin(w, "second_batch", pool_path=J.POOL_B2_PATH, pool_sha256=sha(pool2), first_selection_path=FIRST,
          first_selection_sha256=sha(dump(one)))
    if n in LAYOUTS:
        repin(w, "layout", sha256=LAYOUTS[n])
        w.pinned("layout.jsonl", make_layout(n))


def second_pool_elsewhere(w):
    path = "experiments/other/j5_tasks_b2.py"
    for end in ("", ".ots"):
        w.put(path + end, w.head[J.POOL_B2_PATH + end])
    repin(w, "second_batch", pool_path=path)


def broken(change, **kw):
    """both(), then change(w)."""
    return lambda w: (both(w, **kw), change(w))


def relaunched_plan(w, *files):
    """These files change in a commit after main's first launch, and the plan is frozen again over them."""
    if not records(w, "main"):
        submit(w, "main", "--max-instances", "1")
    w.new_commit()
    for name in files:
        w.put("%s/%s" % (L.LANE, name), w.head["%s/%s" % (L.LANE, name)] + b"# changed\n")
    rebind(w, lambda t: re.sub(r"(?m)^\| (%s) \| \w+ \|$" % "|".join(map(re.escape, files or ["none"])), lambda m: (
        "| %s | %s |" % (m.group(1), sha(w.head["%s/%s" % (L.LANE, m.group(1))]))), t) + "\nOne more line.\n")


def osf(w, **cell):
    w.edit(L.APPROVALS_PATH, lambda a: a["osf"].update(cell))


def up_again(w):
    """EC2 shows one of main's ended instances running, after its runs were collected."""
    w.instance(records(w, "main")[0]["instance_id"])["State"]["Name"] = "running"


def more_in_s3(w, **kw):
    again = next(i for i, st in L.status_copies("main").items() if st["rc"] == "stalled")
    w.write_run("main", again, **kw)


def draft_c28(w):
    data = b"# C28's plan (DRAFT)\n"
    w.put(C28, data)
    w.put(C28 + ".ots", receipt(sha(data)))
    repin(w, "c28", sha256=sha(data))


def main_gap(w):
    submit(w, "main", "--max-instances", "1")

    def move(d):
        d[:] = d[:4] + [dict(r, **{k: n[k] for k in L.FIRST_KEYS}) for r, n in zip(d[4:], second)]
    c = L.context("main", w.sha, tmp=str(w.root / "baked"))
    L.local_problems(c)
    second = c.rows[8:16]
    tamper("launches.json", move)

    def ids(e):
        e[-1]["run_ids"] = [r["run_id"] for r in second]
        e[-1].update(sha256=L.entry_sha256(e[-1]), outcomes=dict.fromkeys(e[-1]["run_ids"], "started"))
    tamper("submits.json", ids)
    tamper("launches.json", lambda d: [r.update(submit_sha256=json.loads(
        (L.STATE_DIR / "submits.json").read_text())[-1]["sha256"]) for r in d[4:]])


T, M, REL, ML, ALL = ("trial",), ("main",), ("relaunch",), ("main", "relaunch"), L.STAGES
STATUS = "main/status/%s.json"
BROAD = {"Statement": [{"Effect": "Allow", "Action": "s3:*", "Resource": "*"}]}
# (check, name, stages, what to break, the checks that speak up when it isn't that one alone)
CASES = [
    (1, "not an ancestor", ALL, lambda w: setattr(w, "ancestor", False), None),
    (1, "a changed file", ALL, lambda w: (w.root / L.LANE / "export_j5.py").write_bytes(b"other\n"), None),
    (1, "an extra file", ALL, lambda w: (w.root / L.LANE / "extra.py").write_bytes(b"other\n"), None),
    (1, "another registry", ALL, lambda w: (w.root / L.REGISTRY).write_bytes(b"other\n"), None),
    (1, "a registry of another commit", ALL, lambda w: other(w, L.REGISTRY, b"# other\n"), None),
    (2, "no plan", ALL, lambda w: w.head.pop(L.PRESPEC_PATH), None),
    (2, "a draft", ALL, lambda w: rebind(w, lambda t: t + "\nDRAFT, later.\n"), None),
    (2, "unbound", ALL, lambda w: w.put(L.PRESPEC_SHA_PATH, b"%s  PRESPEC.md  x\n" % (b"0" * 64)), None),
    (2, "unstamped", ALL, lambda w: w.head.pop(L.PRESPEC_PATH + ".ots"), None),
    (2, "another file's stamp", ALL, lambda w: w.put(L.PRESPEC_PATH + ".ots", receipt("0" * 64)), None),
    (2, "another at the commit", ALL, lambda w: other(w, L.PRESPEC_PATH, b"# another plan\n"), None),
    (3, "a wrong hash", ALL, lambda w: rebind(w, lambda t: re.sub(
        r"(\| j5_runs\.py \| )\w+", r"\g<1>" + "0" * 64, t)), None),
    (3, "a missing row", ALL, lambda w: rebind(w, lambda t: re.sub(r"\| export_j5\.py .*\n", "", t)), None),
    (3, "an unhashed row", ALL, lambda w: rebind(w, lambda t: re.sub(
        r"(\| j5_job\.py \| )\w+", r"\1later", t)), None),
    (4, "an empty cell", ALL, lambda w: repin(w, "rhob_code", **{"j5_stats.py": ""}), None),
    (4, "another value than before", ML, lambda w: repin(w, "j5_plan", commit="f" * 40), None),
    (4, "not HEAD's", T, lambda w: (w.root / L.PINS_PATH).write_bytes(b"{}\n"), {4, 5, 6, 7, 8, 24}),
    (4, "not HEAD's", ML, lambda w: (w.root / L.PINS_PATH).write_bytes(b"{}\n"),
     {4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 24}),
    (4, "a layout for 20", T, lambda w: (short(w, 19, NO_SECOND), repin(w, "layout", sha256=LAYOUTS[20])), None),
    (4, "a layout for 19", T, lambda w: repin(w, "layout", sha256=LAYOUTS[19]), None),
    (4, "a layout for 20 and 12 tasks", T, lambda w: (short(w, 12, NO_SECOND, (12,)), repin(
        w, "layout", sha256=LAYOUTS[20])), None),
    (4, "half a second batch", T, broken(lambda w: repin(w, "second_batch", first_selection_path="")), {4, 6, 24}),
    (4, "half a second batch", ML, lambda w: repin(w, "second_batch", pool_sha256="0" * 64),
     {4, 5, 6, 11, 12, 15, 24}),
    (4, "a layout for 20 and 15 of two batches", T, broken(lambda w: repin(w, "layout", sha256=LAYOUTS[20]), n2=3),
     None),
    (5, "another pool", ALL, lambda w: other(w, J.POOL_PATH, b"# another pool\n"), None),
    (5, "no receipt", ALL, lambda w: w.head.pop(J.POOL_PATH + ".ots"), None),
    (5, "another second pool", T, broken(lambda w: other(w, J.POOL_B2_PATH, b"# another pool\n")), None),
    (5, "no receipt for the second pool", T, broken(lambda w: w.head.pop(J.POOL_B2_PATH + ".ots")), None),
    (5, "no second pool", T, broken(lambda w: w.head.pop(J.POOL_B2_PATH)), None),
    (5, "the second pool elsewhere", T, broken(second_pool_elsewhere), None),
    (6, "no receipt", ALL, lambda w: w.head.pop(SELECTION + ".ots"), None),
    (6, "two batches and no pins for them", T, broken(lambda w: repin(w, "second_batch", **dict.fromkeys(
        w.json(L.PINS_PATH)["second_batch"], ""))), {6, 24}),
    (6, "one batch and pins for two", T, broken(lambda w: new_selection(w)), {6, 24}),
    (6, "no first record", T, broken(lambda w: w.head.pop(FIRST)), {6, 24}),
    (6, "another first record", T, broken(lambda w: w.put(FIRST, w.head[FIRST] + b"\n")), {6, 24}),
    (6, "a changed first record here", T, broken(lambda w: (w.root / FIRST).write_bytes(b"{}\n")), None),
    (6, "no receipt for the first record", T, broken(lambda w: w.head.pop(FIRST + ".ots")), None),
    (6, "another record joined", T, lambda w: both(w, change=lambda r: r.update(first_selection_sha256="0" * 64)),
     {6, 24}),
    (6, "too few in two batches", T, lambda w: both(w, 4, 5), {6, 24}),
    (6, "12 tasks", T, lambda w: short(w, 12, NO_SECOND), None),
    (6, "12 tasks and no answer yet", T, lambda w: short(w, 12, "", (12, 18, 19)), None),
    (6, "too few tasks", T, lambda w: new_selection(w, n_eligible=9), {6, 24}),
    (6, "19 tasks", T, lambda w: short(w, 19), None), (6, "18 tasks", T, lambda w: short(w, 18), None),
    (6, "19 tasks and no answer yet", T, lambda w: short(w, 19, "2027-01-04 pending"), None),
    (6, "19 tasks and a no for 18", T, lambda w: short(w, 19, NO_SECOND, (18,)), None),
    (6, "17 tasks", T, lambda w: short(w, 17, NO_SECOND), None),
    (6, "10 tasks", T, lambda w: short(w, 10, NO_SECOND), None),
    (6, "19 tasks and words alone", T, lambda w: (short(w, 19), w.edit(L.APPROVALS_PATH, lambda a: a.update(
        second_batch_declined=NO_SECOND))), None),
    (7, "no plan", ALL, lambda w: unlink("PRESPEC.md"), None),
    (7, "no receipt", ALL, lambda w: unlink("PRESPEC.md.ots"), None),
    (7, "a CR", ALL, lambda w: w.pinned("PRESPEC.md", b"# J5's plan\r\n"), None),
    (7, "a draft", T, lambda w: (w.pinned("PRESPEC.md", b"# Plan\n\nDRAFT, revision 6\n"),
                                 w.pinned("PRESPEC.md.ots", receipt(sha(b"# Plan\n\nDRAFT, revision 6\n"))),
                                 repin(w, "j5_plan", sha256=sha(b"# Plan\n\nDRAFT, revision 6\n"))), None),
    (8, "fact 1", ALL, lambda w: gate(w, "c24_read", met=""), None),
    (8, "fact 2", ALL, lambda w: gate(w, "plan_frozen", met="Yes"), None),
    (8, "fact 3", ALL, lambda w: gate(w, "scorer_valid", date="2027-02-30"), None),
    (8, "fact 4", ALL, lambda w: gate(w, "threshold_recipe", evidence="not run"), None),
    (8, "fact 4 doesn't apply, undated", ALL, lambda w: gate(w, "threshold_recipe", met="doesn't apply", date=""),
     None),
    (8, "fact 3 doesn't apply", ALL, lambda w: gate(w, "scorer_valid", met="doesn't apply"), None),
    (9, "fact 5 doesn't apply", ML, lambda w: gate(w, "baseline_learns", met="doesn't apply"), None),
    (9, "fact 5", ML, lambda w: gate(w, "baseline_learns", evidence=" "), None),
    (11, "no layout", ML, lambda w: unlink("layout.jsonl"), {11, 24}),
    (11, "another layout", ML, lambda w: w.pinned("layout.jsonl", make_layout()[:-1]), {11, 24}),
    (12, "no predictions", ML, lambda w: unlink("predictions.json"), None),
    (12, "other predictions", ML, lambda w: w.pinned("predictions.json", b"{}\n"), None),
    (12, "another name", ML, lambda w: w.pinned("predictions.sha256", b"%s  other.json  x\n" % (b"1" * 64)), None),
    (12, "no receipt", ML, lambda w: unlink("predictions.json.ots"), None),
    (12, "not predictions", M, lambda w: pin_predictions(w, dump({"x": 1})), None),
    (12, "not JSON", M, lambda w: pin_predictions(w, b"0." + TELLTALE.encode()), None),
    (12, "another schema", M, lambda w: repredict(w, lambda d: d.update(schema="j5.predictions/2")), None),
    (12, "another order", M, lambda w: repredict(w, reorder), None),
    (12, "half the tasks", M, lambda w: repredict(w, drop_half), None),
    (12, "other tasks", M, lambda w: repredict(w, other_tasks), None),
    (12, "another source", M, lambda w: repredict(w, lambda d: d.update(source="0" * 64)), None),
    (12, "no provenance", M, lambda w: repredict(w, lambda d: d.update(provenance=None)), None),
    (12, "no samples here", ML, lambda w: shutil.rmtree(L.RUNS_DIR / "sample"), None),
    (12, "a changed provenance", ML, lambda w: (L.RUNS_DIR / "sample" / "export" / "provenance.json").write_bytes(
        b"{}\n"), None),
    (12, "samples from another pool", M, lambda w: (sample_export(w, pool_sha256="0" * 64), pin_predictions(w, dump(
        dict(predictions(w), provenance=sample_export(w, pool_sha256="0" * 64)["provenance.json"])))), None),
    (12, "samples with a second pool", M, lambda w: pin_predictions(w, dump(dict(predictions(w), provenance=(
        sample_export(w, pool_b2_sha256="0" * 64)["provenance.json"])))), None),
    (12, "samples of another selection", M, lambda w: pin_predictions(w, dump(dict(predictions(w), provenance=(
        sample_export(w, selection_sha256="0" * 64)["provenance.json"])))), None),
    (13, "pending only", ML, lambda w: w.pinned("GEN_PREDICTIONS_3.md.ots", receipt(sha(b"generator predictions\n"))),
     None),
    (13, "another file", ML, lambda w: w.pinned("GEN_PREDICTIONS_3.md", b"other\n"), None),
    (14, "not committed", ML, lambda w: w.head.pop(C28), None),
    (14, "no receipt", ML, lambda w: w.head.pop(C28 + ".ots"), None),
    (14, "a draft", M, draft_c28, None),
    (15, "no report", ML, lambda w: (L.RUNS_DIR / "trial" / "trial_report.json").unlink(), None),
    (15, "another report", ML, lambda w: (L.RUNS_DIR / "trial" / "trial_report.json").write_bytes(b"{}\n"), None),
    (15, "over the limit and not decided", ML, over_limit, None),
    (15, "over the limit and another report decided", ML, lambda w: (over_limit(w), settle(
        w, report_sha256="0" * 64)), None),
    (15, "a decision on a report that passes", ML, settle, None),
    (15, "no cell for the decision", ML, lambda w: w.edit(L.APPROVALS_PATH, lambda a: a.pop("trial_decision")), None),
    (16, "another template", ML, lambda w: w.bake_with.update(template_sha256="7" * 64), None),
    (16, "another package", ML, lambda w: w.bake_with.update(package_sha256="7" * 64), None),
    (17, "the diff check", ALL, lambda w: w.check.append("1: a changed line"), None),
    (17, "the bake", ALL, lambda w: w.bake_with.update(git_commit="7" * 40), None),
    (18, "another E1b launcher", ALL, lambda w: other(w, L.E1B_LAUNCHER, b"# other\n"), None),
    (19, "no words", ALL, lambda w: [appr(w, s, words="") for s in L.STAGES], None),
    (19, "a question without the figure", ALL, lambda w: [appr(w, s, question="May I?") for s in L.STAGES], None),
    (19, "no approvals", ("trial", "relaunch"), lambda w: w.head.pop(L.APPROVALS_PATH), {19, 21}),
    (19, "no approvals", M, lambda w: w.head.pop(L.APPROVALS_PATH), {19, 21, 29}),
    (20, "no byte count", ALL, lambda w: w.edit(L.APPROVALS_PATH, lambda a: a["model_files"][2].update(bytes=None)),
     None),
    (20, "another size", ALL, lambda w: w.edit(L.APPROVALS_PATH, lambda a: a["model_files"][0].update(bytes=5)),
     None),
    (20, "no words for the files", ALL, lambda w: w.edit(L.APPROVALS_PATH, lambda a: a.update(model_files_words="")),
     None),
    (20, "one yes of two for the files", ALL, lambda w: w.edit(L.APPROVALS_PATH, lambda a: a.update(
        model_files_words=[a["model_files_words"][0], ""])), None),
    (21, "a longer timer", T, lambda w: setattr(L, "PER_RUN_MIN", 190), None),
    (21, "hours already used", M, lambda w: (submit(w, "main", "--max-instances", "1"),
                                             set_hours(hours=30.0, final=True)), None),
    (21, "the ceiling", REL, lambda w: appr(w, "relaunch", usd=112.64, question="May 16 go for USD 112.64?") or
     set_hours(hours=30.0, final=True), None),
    (21, "more relaunches than the yes", REL, lambda w: appr(w, "relaunch", runs=1, question=(
        "May 1 go, for USD 1,042 with main in it?")), None),
    (22, "not ignored", ALL, lambda w: setattr(w, "ignored", False), None),
    (23, "a lock", ALL, lambda w: L.write_synced(L.STATE_DIR / "launch.lock", b"pid 1, since x\n"), None),
    (23, "a changed entry", T, lambda w: (old_miss(w), tamper("submits.json", lambda d: d[0].update(utc="x"))), None),
    (23, "a changed entry", ML, lambda w: tamper("submits.json", lambda d: d[0].update(utc="x")), None),
    (23, "a record of no submit", ML, lambda w: tamper("launches.json", lambda d: d[0].update(
        submit_sha256="0" * 64)), None),
    (23, "half an instance", ML, lambda w: tamper("launches.json", lambda d: d.pop(0)), {16, 23}),
    (23, "a launch time that doesn't read", ML, lambda w: tamper("launches.json", lambda d: [r.update(
        submitted_utc="soon") for r in d[:4]]), None),
    (23, "a trial past its worst hours", T, lambda w: (submit(w, "trial"), later(w, 13)), {21, 23, 24}),
    (23, "an instance past its worst hours", M, lambda w: (submit(w, "main", "--max-instances", "1"), later(w, 25)),
     None),
    (23, "a relaunch past its worst hours", REL, lambda w: (submit(w, "relaunch", "--max-instances", "1"),
                                                            later(w, 4)), None),
    (24, "launched before", T, lambda w: submit(w, "trial"), {21, 24}),
    (24, "a gap", M, main_gap, None),
    (24, "another plan than main's", ML, lambda w: relaunched_plan(w), None),
    (24, "another launcher than main's", ML, lambda w: relaunched_plan(w, "launch_j5_train.py"), None),
    (24, "an export is there", REL, lambda w: (L.RUNS_DIR / "main" / "export").mkdir(), None),
    (24, "hours not final", REL, lambda w: set_hours(hours=9.0, final=False), None),
    (24, "a run not collected", REL, lambda w: next((L.RUNS_DIR / "main" / "status").glob("*.json")).unlink(), None),
    (25, "keys in the environment", ALL, lambda w: os.environ.update(AWS_SECRET_ACCESS_KEY="x"), None),
    (25, "another account", ALL, lambda w: w.ident.update(Account="1"), None),
    (25, "root", ALL, lambda w: w.ident.update(Arn="arn:aws:iam::%s:root" % L.ACCOUNT), None),
    (25, "no identity", ALL, lambda w: w.fail.update({"sts get-caller-identity": 255}), None),
    (26, "no quota", ALL, lambda w: w.quota.update({r: 3.0 for r in w.quota}), None),
    (26, "a full quota", ALL, lambda w: [(w.quota.update({r: 7.0}), w.start(r, kind="g5.xlarge")) for r in w.quota],
     None),
    (26, "a quota that doesn't read", ALL, lambda w: w.fail.update({"service-quotas get-service-quota": 255}), None),
    (26, "no AMI", ALL, lambda w: setattr(w, "ami_state", "deregistered"), None),
    (26, "a role without the prefix", ALL, lambda w: w.policies.clear(), None),
    (26, "a role that reaches all", ALL, lambda w: w.policies.append(BROAD), None),
    (26, "a role that doesn't read", ALL, lambda w: w.fail.update({"iam get-instance-profile": 255}), None),
    (27, "an unrecorded instance", ALL, lambda w: w.start(REGION2, Tags=[
        {"Key": "Project", "Value": L.PROJECT_TAG}, {"Key": "Stage", "Value": "main"}]), None),
    (27, "a listing that fails", ALL, lambda w: w.fail.update({"s3 ls": 255}), None),
    (27, "a main instance is up again", REL, up_again, None),
    (27, "S3 has a result by now", REL, lambda w: more_in_s3(w, rc="stalled"), None),
    (27, "S3 has another rc by now", REL, lambda w: more_in_s3(w, rc=0, result=False), None),
    (28, "not allowed", ALL, lambda w: setattr(w, "dry_code", "UnauthorizedOperation"), None),
    (28, "an answer that isn't one", ALL, lambda w: setattr(w, "dry_code", None), None),
    (29, "no link", M, lambda w: osf(w, link=""), None), (29, "no date", M, lambda w: osf(w, submitted=""), None),
    (29, "another registration", M, lambda w: osf(w, link="https://osf.io/abcde/"), None),
    (29, "another form of the link", M, lambda w: osf(w, link="osf.io/zwq92"), None),
    (29, "no such day", M, lambda w: osf(w, submitted="2026-02-30T05:00:20Z"), None),
    (29, "no such hour", M, lambda w: osf(w, submitted="2026-12-22T24:00:20Z"), None),
    (29, "a date without its time", M, lambda w: osf(w, submitted="2026-12-22"), None),
    (29, "no cell", M, lambda w: w.edit(L.APPROVALS_PATH, lambda a: a.pop("osf")), None),
    (29, "not at the commit", M, lambda w: other(w, L.APPROVALS_PATH, dump(dict(w.json(L.APPROVALS_PATH), osf={
        "link": "", "submitted": ""}))), None),
]
LOCAL = set(range(1, 25)) | {29}
OTHER_PLAN = {(2, "no plan"), (2, "a draft"), (2, "another at the commit"), (3, "a wrong hash"), (3, "a missing row"),
              (3, "an unhashed row")}               # after main's first launch these are another plan too, so also 24


@pytest.mark.parametrize("n,name,stage,change,also", [
    pytest.param(n, name, stage, change, also, id="%d-%s-%s" % (n, name.replace(" ", "_"), stage))
    for n, name, stages, change, also in CASES for stage in stages])
def test_each_refusal_alone(w, monkeypatch, n, name, stage, change, also):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "")             # so a case that sets it is undone
    monkeypatch.setattr(L, "PER_RUN_MIN", L.PER_RUN_MIN)
    READY[stage](w)
    w.use = None
    change(w)
    clear(w)
    before = tree()
    commit = w.use or w.sha
    few = ["--max-instances", "1"] if stage == "main" and n != 21 else []
    out = go(w, stage, "--commit", commit, *few, rc=1)
    said = [int(x) for x in re.findall(r"(?m)^--submit would REFUSE: \[(\d+)\]", out)]
    assert set(said) == (also or {n}) | ({24} if stage == "relaunch" and (n, name) in OTHER_PLAN else set()), out
    assert n in said
    out = go(w, stage, "--commit", commit, "--submit", *few, rc=1)
    assert re.search(r"(?m)^REFUSED: \[%d\]" % n, out), out
    if n in LOCAL:
        assert w.aws_calls() == [], "no AWS call is made until every local check passes"
    assert w.launches == [] and w.uploads == [] and tree() == before


def test_every_check_of_the_plan_has_a_case():
    text = L.section(PLAN.read_text(encoding="ascii"), "5")
    rows = {int(r["#"]): r["stages"] for r in L.table(text[text.index("| # |"):])}
    assert set(rows) == set(range(1, 30)) - {10}
    stages = {n: {s for m, _, got, _, _ in CASES for s in got if m == n} for n in rows}
    for n, said in rows.items():
        whom = {"all": ALL, "main, relaunch": ML, "main": M}[said]
        assert stages[n] == set(whom), n
        coded = {x for m, got, _ in L.CHECKS for x in got if m == n}
        assert n not in LOCAL or coded == {L.LETTER[s] for s in whom}, n
    assert ("TML", L.c_short) in [x[1:] for x in L.CHECKS]


def test_a_short_batch_goes_on_only_with_the_authors_own_no(w):
    for n in (18, 19):
        short(w, n, NO_SECOND)
        assert "%d tasks: the author declined the second batch" % n in go(w, "trial", "--commit", "C", rc=0)
        short(w, n)
        out = go(w, "trial", "--commit", "C", rc=1)
        assert "fewer than 20 eligible (%d): J5's plan needs the second batch first" % n in out
    for n in range(10, 18):
        short(w, n, NO_SECOND)
        out = go(w, "trial", "--commit", "C", rc=1)
        assert "has to cover %d, and it covers 18, 19" % n in out and out.count("would REFUSE") == 1
        short(w, n, NO_SECOND, (n,))
        assert "%d tasks: the author declined the second batch" % n in go(w, "trial", "--commit", "C", rc=0)
    short(w, 20)
    assert "second batch" not in go(w, "trial", "--commit", "C", rc=0)


def test_the_committed_record_of_12_waits_for_the_author(w, monkeypatch):
    """The first batch's real record, pool and receipts, with J5's own run lists. approvals.json covers 18 and 19, so
    a no for those doesn't open 12. The author's own no for 12 does, and then the trial's tasks are these two."""
    monkeypatch.setattr(L, "LAYOUT_SHA256", REAL_LAYOUTS)
    for path in (J.POOL_PATH, FIRST):
        for name in (path, path + ".ots"):
            data = (REPO / name).read_bytes()
            w.put(name, data if name.endswith(".ots") else data.replace(b"\r\n", b"\n"))
    n = len(w.json(FIRST)["primaries"])
    assert n == 12
    repin(w, "pool", sha256=sha(w.head[J.POOL_PATH]))
    repin(w, "selection", path=FIRST, sha256=sha(w.head[FIRST]))
    repin(w, "layout", sha256=REAL_LAYOUTS[n])

    def decline(covers):
        w.edit(L.APPROVALS_PATH, lambda a: a.update(second_batch_declined={"covers": covers, "words": NO_SECOND}))
    decline([18, 19])
    out = go(w, "trial", "--commit", "C", rc=1)
    assert re.findall(r"would REFUSE: (.*)", out) == [
        "[6] fewer than 20 eligible (12): J5's plan needs the second batch first. To go on without it, "
        "approvals.json's second_batch_declined has to cover 12, and it covers 18, 19"]
    decline([12])
    submit(w, "trial")
    assert [r["task"] for r in records(w)] == ["triangle_number_rank"] * 2 + ["last_longest_word"] * 2


@pytest.mark.parametrize("n1,n2,left", ((12, 9, ["more_23", "fn_03"]), (12, 12, ["more_20", "more_21"]),
                                        (12, 3, ["fn_03", "fn_09"])))
def test_two_batches_run_with_each_task_from_its_own_pool(w, n1, n2, left):
    """15, 20 or more eligible tasks over both batches. A joined record needs no word on declining, and each run's
    job ships the pool that holds its task."""
    both(w, n1, n2)
    build_main(w)
    sel, n = w.json(SELECTION), min(20, n1 + n2)
    pools = {J.POOL_PATH: sha(w.head[J.POOL_PATH]), J.POOL_B2_PATH: sha(w.head[J.POOL_B2_PATH])}
    trial = records(w, "trial")
    assert list(dict.fromkeys(r["task"] for r in trial)) == left and not set(left) & set(sel["primaries"])
    usd = L.main_floor_usd(n)
    appr(w, "main", runs=8 * n, usd=usd, question="Can I run the %d runs for at most USD %.2f?" % (8 * n, usd))
    out = submit(w, "main")
    recs = records(w, "main")
    assert "%d of %d instance(s) launched" % (n, n) in out and {r["task"] for r in recs} == set(sel["primaries"])
    assert {r["task"][:3] for r in recs} == {"fn_", "mor"}
    for r in trial + recs:
        path = J.POOL_B2_PATH if r["task"].startswith("more") else J.POOL_PATH
        assert (w.baked_from[r["run_id"]], r["pool_sha256"]) == (path, pools[path]), r["run_id"]
    note = "%d tasks: the first batch was short, and the selection joins both batches" % n
    clear(w)
    out = go(w, "main", "--commit", "C", rc=1)
    assert (note in out) == (n < 20) and "declined" not in out


def test_a_relaunch_ships_its_tasks_own_pool_too(w):
    both(w)
    build_main(w)
    submit(w, "main", "--max-instances", "4")
    tasks = [r["task"] for r in records(w, "main")]
    failed = [next(i for i, t in enumerate(tasks) if t.startswith(x)) for x in ("fn_", "more_")]
    finish_main(w, {i: (1, None) for i in failed})
    submit(w, "relaunch")
    again = records(w, "relaunch")
    assert [(r["task"], r["pool_sha256"], w.baked_from[r["run_id"]]) for r in again] == [
        (tasks[i], sha(w.head[p]), p) for i, p in zip(failed, (J.POOL_PATH, J.POOL_B2_PATH))]


def test_a_run_from_the_other_pool_holds_main(w):
    """Both pools' hashes are pinned, so only the task says which one a run should have."""
    both(w)
    build_main(w)
    few = ["--max-instances", "1"]
    assert "Every check passes" in go(w, "main", "--commit", "C", *few, rc=0)
    pools = [w.json(L.PINS_PATH)[c][k] for c, k in (("pool", "sha256"), ("second_batch", "pool_sha256"))]
    good = (L.STATE_DIR / "launches.json").read_bytes()
    trial = records(w, "trial")
    assert [r["pool_sha256"] for r in trial] == pools[1:] * 2 + pools[:1] * 2
    for i, wrong in ((0, pools[0]), (3, pools[1])):
        tamper("launches.json", lambda d: d[i].update(pool_sha256=wrong))
        out = go(w, "main", "--commit", "C", *few, rc=1)
        assert re.findall(r"would REFUSE: (.*)", out) == [
            "[16] %s ran with another pool than its task's" % trial[i]["run_id"]]
        (L.STATE_DIR / "launches.json").write_bytes(good)
    tamper("launches.json", lambda d: d[0].update(pool_sha256="0" * 64))
    assert "[4] pins.json: no pool it pins is the one that %s launched with" % trial[0]["run_id"] in go(
        w, "main", "--commit", "C", *few, rc=1)
    (L.STATE_DIR / "launches.json").write_bytes(good)
    w.bake_with["pool_sha256"] = pools[0]
    out = go(w, "main", "--commit", "C", rc=1)
    assert "the bake's pool_sha256 isn't what it should be" in out


def test_the_second_batch_cell_cant_change_after_a_launch(w):
    both(w)
    run_trial(w)
    w.new_commit()
    repin(w, "second_batch", **dict.fromkeys(w.json(L.PINS_PATH)["second_batch"], ""))
    out = go(w, "main", "--commit", "C", rc=1)
    assert "second_batch.pool_sha256 was filled at an earlier launch's commit" in out


@pytest.mark.parametrize("n,runs,usd", [(19, 152, 882.72), (18, 144, 836.26), (12, 96, 557.51), (10, 80, 464.59)])
def test_with_fewer_tasks_main_has_8_runs_for_each(w, n, runs, usd):
    short(w, n, NO_SECOND, (n,))
    build_main(w)
    sel = w.json(SELECTION)
    left = [t for t in sel["walk_order"] if t not in sel["primaries"]]
    assert len(sel["primaries"]) == n and list(dict.fromkeys(r["task"] for r in records(w, "trial"))) == left[:2]
    clear(w)
    assert "the main cell covers 160 runs, not %d" % runs in submit(w, "main", rc=1) and w.aws_calls() == []
    appr(w, "main", runs=runs, usd=usd, question="Can I run the %d runs for at most USD %.2f?" % (runs, usd))
    out = submit(w, "main")
    recs = records(w, "main")
    assert "%d of %d instance(s) launched" % (n, n) in out and len(w.launches) == n
    assert [r["instance"] for r in recs] == [i for i in range(n) for _ in range(8)]
    assert len({r["run_id"] for r in recs}) == runs and len({r["instance_id"] for r in recs}) == n
    assert {r["task"] for r in recs} == set(sel["primaries"])


def test_the_registrations_own_line_passes_and_an_empty_cell_doesnt(w):
    """The trial and the relaunches aren't held by it: main has passed it before a relaunch can be."""
    assert {k: bool(re.fullmatch(L.OSF_FORM[k], v)) for k, v in OSF.items()} == {"link": True, "submitted": True}
    ready_main(w)
    assert "Every check passes" in go(w, "main", "--commit", "C", rc=0)
    w.edit(L.APPROVALS_PATH, lambda a: a.update(osf=json.loads(
        (LANE / "approvals.json").read_text(encoding="ascii"))["osf"]))
    if not all(w.json(L.APPROVALS_PATH)["osf"].values()):
        out = submit(w, "main", rc=1)
        assert set(re.findall(r"REFUSED: \[(\d+)\]", out)) == {"29"} and records(w, "main") == []


def test_the_launch_steps_have_the_watch():
    plan, readme = (" ".join((LANE / n).read_text(encoding="ascii").split()) for n in (PLAN.name, "README.md"))
    for text in (plan, readme):
        assert "final (end)" not in text                # an instance that shuts itself down never gets that
        for need in ("15.5 minutes after", "5 minutes later", "every 8 minutes until the instance is down",
                     'its hours read "final"',
                     "with no sign of its shutdown timer at the second look is ended",
                     '"yes, that check is fine for all the runs"', "2026-12-22"):
            assert need in text, need
    assert plan.index("Start the watch, before --submit") < plan.index("Run the same command with --submit")


def test_a_dated_line_in_deviations_names_a_change_after_main_began(w):
    ready_main(w)
    relaunched_plan(w, "launch_j5_train.py")
    now = {n: sha(w.head["%s/%s" % (L.LANE, n)]) for n in ("PRESPEC.md", "launch_j5_train.py")}
    few = ["--max-instances", "1"]
    out = go(w, "main", "--commit", "C", *few, rc=1)
    assert out.count("isn't the one that") == 2
    lines = {n: "2027-01-06, %s is now %s, because of a made-up reason.\n" % (n, h) for n, h in now.items()}
    for text in ("# Deviations\n", lines["PRESPEC.md"], lines["PRESPEC.md"][12:] + lines["launch_j5_train.py"],
                 lines["PRESPEC.md"] + lines["launch_j5_train.py"].replace(now["launch_j5_train.py"], "0" * 64)):
        w.put(L.DEVIATIONS_PATH, text.encode())
        assert "isn't the one that" in go(w, "main", "--commit", "C", *few, rc=1), text
    w.put(L.DEVIATIONS_PATH, "".join(lines.values()).encode())
    assert "Every check passes" in go(w, "main", "--commit", "C", *few, rc=0)


def test_an_unknown_commit_and_all_reasons_at_once(w):
    assert "REFUSED: [1] commit nope is unknown" in go(w, "trial", "--commit", "nope", rc=1)
    w.ignored = False
    gate(w, "c24_read", met="")
    appr(w, "trial", words="")
    out = go(w, "trial", "--commit", "C", rc=1)
    assert [int(x) for x in re.findall(r"REFUSE: \[(\d+)\]", out)] == [8, 19, 22, 22]


def test_the_160_as_the_files_stand(w):
    """approvals.json as written refuses main and relaunch with all the rest in order, while their cells are empty.
    They're filled after the trial, and then test_approvals_json_as_written holds them to the pinned layout."""
    ready_relaunch(w)
    real = json.loads((LANE / "approvals.json").read_text(encoding="ascii"))
    empty = [s for s in ML if not real[s]["words"]]
    w.edit(L.APPROVALS_PATH, lambda a: a.update({s: real[s] for s in empty}, osf=real["osf"]))
    for stage in empty:
        out = submit(w, stage, rc=1)
        no_link = stage == "main" and not all(real["osf"].values())
        assert set(re.findall(r"REFUSED: \[(\d+)\]", out)) == {"19", "21"} | ({"29"} if no_link else set())
        assert "hasn't said yes" in out


def test_root_needs_the_flag_and_the_words(w):
    w.ident["Arn"] = "arn:aws:iam::%s:root" % L.ACCOUNT
    w.edit(L.APPROVALS_PATH, lambda a: a["caller_root"].update(covers=["trial"]))     # main is added after the trial
    assert "Every check passes" in go(w, "trial", "--commit", "C", "--allow-root", rc=0)
    yes = w.json(L.APPROVALS_PATH)["caller_root"]["words"]
    for words in ("", [], [yes[0], ""]):
        w.edit(L.APPROVALS_PATH, lambda a: a["caller_root"].update(words=words))
        for more in (["--commit", "C"], ["--status"], ["--collect"]):
            clear(w)
            assert "[20] --allow-root" in go(w, "trial", *more, "--allow-root", rc=1) and w.aws_calls() == []
    assert "[20] --allow-root" in go(w, "main", "--status", "--allow-root", rc=1), "it covers the trial alone"


@pytest.mark.parametrize("args", [
    [], ["trial"], ["--plan", "trial"], ["trial", "--submit"], ["trial", "--status", "--collect"],
    ["other", "--status"],
    ["trial", "--status", "--commit", "C"], ["trial", "--commit", "C", "--max-instances", "0"],
    ["trial", "--status", "--submit"], ["trial", "--status", "--region", REGION1], ["--plan", "--allow-root"],
    ["trial", "--commit", "C", "--sub"]])
def test_a_command_line_that_isnt_one(args):
    with pytest.raises(SystemExit) as e, contextlib.redirect_stderr(io.StringIO()):
        L.parse_args(args)
    assert e.value.code == 2


# ------------------------------------------------------------------------------------------
# the trial's report opens the 160, or it doesn't
def _set(*path, to):
    def change(r):
        for k in path[:-1]:
            r = r[k]
        r[path[-1]] = to
    return change


@pytest.mark.parametrize("change,why", [
    (_set("schema", to="other"), "four runs"),
    (_set("runs", 1, "run_id", to="j5trial_judge_fn_00_s1690"), "four runs"),
    (_set("git_commit", to="0" * 40), "another commit"), (_set("runs", 2, "finished", to=False), "didn't finish"),
    (_set("runs", 0, "rc", to=1), "didn't finish"), (_set("runs", 0, "rc", to="stalled"), "didn't finish"),
    (_set("runs", 0, "rc", to=False), "didn't finish"),
    (_set("runs", 3, "own_hours", to=1.51), "no run time within"),
    (_set("runs", 3, "own_hours", to=None), "no run time within"),
    (_set("instance", "final", to=False), "aren't final"), (_set("instance", "source", to=None), "no known source"),
    (_set("instance", "source", to="unknown"), "no known source"),
    (lambda r: r["instance"].update(source="bound", hours=6.0364, hours_per_run=1.5091), "didn't stay"),
    (_set("instance", "hours_per_run", to=1.51), "didn't stay"), (_set("instance", "hours", to=6.1), "didn't stay"),
    (_set("instance", "hours", to=None), "didn't stay"), (_set("export", "loads", to=False), "export doesn't load"),
    (_set("go", to=False), "says no go"), (_set("twins", 0, "keeps_gate", to=False), "keep the gate"),
    (_set("twins", 1, "keeps_gate", to=None), "keep the gate"), (_set("twins", to=[]), "two twins"),
    (_set("instance", to=None), "form it should"),
    (_set("runs", to=[{}]), "form it should")])
@pytest.mark.parametrize("stage", ML)
def test_each_failing_field_of_the_report_holds_the_160(w, change, why, stage):
    ready_main(w)
    report = make_report(w)
    change(report)
    save_report(w, report)
    few = ["--max-instances", "1"]
    out = go(w, stage, "--commit", "C", *few, rc=1)
    assert re.search(r"REFUSE: \[15\] .*%s" % why, out), out
    assert "[15]" in submit(w, stage, *few, rc=1) and records(w, "main") == []


def test_a_trial_that_shut_itself_down_opens_main(w, monkeypatch):
    """EC2 gives no end time for it, so its hours are a bound: launch to the first look that shows it down. The report
    takes that from the same two files, and check 15 lets main go. This is the normal case, not the rare one."""
    TR, built = pytest.importorskip("trial_report"), make_report

    def run(w):
        submit(w, "trial")
        for r in records(w, "trial"):
            w.write_run("trial", r["run_id"])
        w.end(records(w, "trial")[0]["instance_id"], 5.0, reason=False)
        w.now += timedelta(minutes=7)                              # the watch looks every 8 minutes
        assert "5.13 h, final (bound)" in go(w, "trial", "--status", rc=0)
        go(w, "trial", "--collect", rc=0)

    def report(w):
        r = built(w)
        r["instance"] = TR.instance_facts(L.STATE_DIR, records(w, "trial")[0]["instance_id"])
        assert r["instance"]["source"] == "bound" and 1.25 < r["instance"]["hours_per_run"] < 1.29
        assert TR.go_problems(r) == []
        return r

    monkeypatch.setitem(globals(), "run_trial", run)
    monkeypatch.setitem(globals(), "make_report", report)
    build_main(w)
    assert "Every check passes" in go(w, "main", "--commit", "C", rc=0)
    submit(w, "main", "--max-instances", "1")


@pytest.mark.parametrize("source", ["end", "bound"])
def test_a_report_at_its_limits_opens_the_160_and_has_the_reports_form(w, source):
    ready_main(w)
    report = make_report(w)
    report["instance"]["source"] = source
    for r in report["runs"]:
        r["own_hours"] = 1.509
    report["instance"].update(hours=4 * 1.509, hours_per_run=1.509)
    TR = pytest.importorskip("trial_report")
    TR.check_report(report)
    assert TR.go_problems(report) == []
    rows = R.trial_rows(R.read_selection(w.head[SELECTION], sha(w.head[SELECTION]), sha(w.head[J.POOL_PATH])))
    assert L.report_problems(report, rows, records(w, "trial")) == []
    for change in (_set("runs", 0, "own_hours", to=1.5091), _set("instance", "hours_per_run", to=1.5091),
                   _set("instance", "source", to="unknown"), _set("instance", "source", to=None)):
        bad = json.loads(json.dumps(report))
        change(bad)
        assert TR.go_problems(bad) and L.report_problems(bad, rows, records(w, "trial"))


# ------------------------------------------------------------------------------------------
# a trial over its time limit alone, and the author's decision on it
FEW = ["--max-instances", "1"]


def refusals(w, stage, *args):
    """Every reason of the dry run. --submit gives the same ones, calls no AWS and changes nothing."""
    clear(w)
    before, out = tree(), go(w, stage, "--commit", "C", *FEW, *args, rc=1)
    said = re.findall(r"(?m)^--submit would REFUSE: (.*)$", out)
    assert re.findall(r"(?m)^REFUSED: (.*)$", submit(w, stage, *FEW, *args, rc=1)) == said and said
    assert w.aws_calls() == [] and w.launches == [] and tree() == before
    return said


@pytest.mark.parametrize("stage", ML)
def test_an_over_limit_trial_waits_for_the_author_and_goes_on_with_their_yes(w, stage):
    TR = pytest.importorskip("trial_report")
    READY[stage](w)
    report = over_limit(w)
    TR.check_report(report)                         # it's a report that trial_report.py can write
    long = "the trial went over its limit: %s took over 1.509 hours. " % report["runs"][3]["run_id"]
    assert refusals(w, stage) == [
        "[15] " + long + "Main and the relaunches wait for the author's decision, in approvals.json's "
        "trial_decision cell"]
    empty = w.head[L.APPROVALS_PATH]
    settle(w)
    out = go(w, stage, "--commit", "C", *FEW, rc=0)
    assert "Every check passes" in out and "  %sThe author's decision: %s\n" % (long, GO_ON) in out
    # filled in the folder and not committed, it counts for nothing
    filled = w.head[L.APPROVALS_PATH]
    w.head[L.APPROVALS_PATH] = empty
    assert {x[:4] for x in refusals(w, stage)} >= {"[15]", "[19]"}
    w.put(L.APPROVALS_PATH, filled)
    submit(w, stage, *FEW)
    entry = L.read_state("submits.json", list)[-1]
    assert entry["stage"] == stage and entry["sha256"] == L.entry_sha256(entry)
    assert entry["approval"] == dict({k: YES[stage][k] for k in ("usd", "question", "words")}, trial_decision={
        k: w.json(L.APPROVALS_PATH)["trial_decision"][k] for k in ("report_sha256", "question", "words")})
    assert "Every check passes" in go(w, "main", "--commit", "C", *FEW, rc=0), "the records still agree"


def test_the_decision_is_in_no_entry_when_nobody_had_to_make_one(w):
    ready_main(w)
    submit(w, "main", *FEW)
    assert [set(e["approval"]) for e in L.read_state("submits.json", list)] == [{"usd", "question", "words"}] * 2


@pytest.mark.parametrize("own,opens", [
    (((0, 1.5091),), True), (((2, 3.0),), True), (((0, 1.6), (3, 2.9)), True),
    (tuple((i, 1.7) for i in range(4)), True), (((1, 3),), True),
    (((2, 3.0001),), False), (((0, 1.6), (3, 3.1)), False), (((0, 1.509),), False), (((0, True),), False),
    (((0, float("inf")),), False), (((0, float("nan")),), False), (((0, "1.654"),), False), (((0, None),), False)])
def test_the_decision_covers_a_runs_own_time_up_to_its_timer(w, own, opens):
    assert (L.HIGH_RUN_H, L.PER_RUN_MIN / 60) == (1.509, 3.0)
    ready_main(w)
    over_limit(w, own=own)
    settle(w)
    if opens:
        assert "Every check passes" in go(w, "main", "--commit", "C", *FEW, rc=0)
    else:
        assert {x[:4] for x in refusals(w, "main")} == {"[15]"}


def _why(change):
    """change is made to the lines of why_not."""
    return lambda r: r.update(why_not=change(r["why_not"]))


@pytest.mark.parametrize("change,why", [
    (_set("schema", to="other"), "four runs"),
    (_set("runs", 1, "run_id", to="j5trial_judge_fn_00_s1690"), "four runs"),
    (lambda r: r["runs"].pop(0), "four runs"), (_set("git_commit", to="0" * 40), "another commit"),
    (_set("runs", 2, "finished", to=False), "didn't finish"), (_set("runs", 0, "rc", to=1), "didn't finish"),
    (_set("runs", 3, "rc", to="stalled"), "didn't finish"), (_set("runs", 3, "finished", to=False), "didn't finish"),
    (_set("runs", 0, "own_hours", to=None), "no run time within"),
    (_set("instance", "hours_per_run", to=1.51), "didn't stay"), (_set("instance", "hours", to=6.1), "didn't stay"),
    (lambda r: r["instance"].update(hours=6.4, hours_per_run=1.6), "didn't stay"),
    (_set("instance", "hours", to=None), "didn't stay"), (_set("instance", "final", to=False), "aren't final"),
    (_set("instance", "source", to="unknown"), "no known source"),
    (_set("export", "loads", to=False), "export doesn't load"),
    (_set("twins", 0, "keeps_gate", to=False), "keep the gate"),
    (_set("twins", 1, "keeps_gate", to=None), "keep the gate"), (_set("twins", to=[]), "two twins"),
    (_set("instance", to=None), "form it should")])
def test_a_decision_opens_nothing_when_anything_else_is_wrong(w, change, why):
    """Whether the report's own why_not names the other fault, as trial_report.py writes it, or leaves it out."""
    TR = pytest.importorskip("trial_report")
    ready_main(w)

    def honest(r):
        change(r)
        with contextlib.suppress(TypeError):        # a report without its instance has no verdict
            r["why_not"] = TR.go_problems(r)
    for made in (change, honest):
        over_limit(w, made)
        settle(w)
        said = refusals(w, "main")
        assert any(why in x for x in said) and {x[:4] for x in said} == {"[15]"}, said


@pytest.mark.parametrize("change", [
    _set("go", to=True), _set("go", to=None), _set("why_not", to=[]), _set("why_not", to=None),
    _why(lambda x: x + ["the export doesn't load"]), _why(lambda x: x + x), _why(lambda x: x[0]),
    _why(lambda x: [x[0].replace("_s1691", "_s1690")]), _why(lambda x: [x[0].replace("1.509", "1.5")]),
    lambda r: r.pop("why_not"), lambda r: r["runs"][0].update(own_hours=1.7)])
def test_a_decision_needs_a_no_go_for_those_runs_alone(w, change):
    ready_main(w)
    over_limit(w, change)
    settle(w)
    said = refusals(w, "main")
    assert {x[:4] for x in said} == {"[15]"} and any("no run time within 1.509 hours" in x for x in said), said


@pytest.mark.parametrize("cell,why", [
    ({"words": ""}, "a words cell that is empty"), ({"words": '"yes"'}, "that has no YYYY-MM-DD date"),
    ({"words": "2027-01-06 yes"}, "that has no quoted words"), ({"words": '2027-02-30 "yes"'}, "no YYYY-MM-DD date"),
    ({"words": '2027-01-06 "yes" is pending'}, "that says 'pending'"), ({"words": [GO_ON]}, "that is empty"),
    ({"question": ""}, "has no question"), ({"question": " "}, "has no question"),
    ({"report_sha256": ""}, "doesn't name this report"), ({"report_sha256": "0" * 64}, "doesn't name this report"),
    ({"report_sha256": None}, "doesn't name this report"), ({"more": ""}, "has no trial_decision cell with")])
def test_a_decision_that_isnt_whole_or_is_on_another_report_opens_nothing(w, cell, why):
    ready_main(w)
    over_limit(w)
    settle(w, **cell)
    said = refusals(w, "main")
    assert why in said[-1] and {x[:4] for x in said} == {"[15]"}, said


def test_a_decision_is_for_one_report_alone(w):
    """A new report needs a new decision, even if it says the same but for its time."""
    ready_main(w)
    over_limit(w)
    settle(w)
    over_limit(w, _set("created_utc", to="2027-01-06T00:00:01Z"))
    said, = refusals(w, "main")
    assert said.startswith("[15] the trial went over its limit") and "doesn't name this report's SHA-256" in said


@pytest.mark.parametrize("cell", [{}, {"report_sha256": ""}, {"question": "", "report_sha256": ""},
                                  {"words": "", "question": ""}, {"words": "", "report_sha256": ""}])
def test_a_decision_nobody_had_to_make_holds_main(w, cell):
    ready_main(w)
    settle(w, **cell)
    assert refusals(w, "main") == ["[15] approvals.json's trial_decision cell is filled, and the trial's report "
                                   "passes by itself, so there was nothing to decide"]


def test_a_plan_frozen_again_after_the_trial_doesnt_hold_main(w):
    """The trial's launch records keep the older plan's hash. Only main's and the relaunches' are held to one plan."""
    ready_main(w)
    names = ("launch_j5_train.py", "tests/test_launch_j5_train.py")
    for name in names:
        w.put("%s/%s" % (L.LANE, name), b"# changed after the trial\n")
    rebind(w, lambda t: re.sub(r"(?m)^\| (%s) \| \w+ \|$" % "|".join(map(re.escape, names)), lambda m: (
        "| %s | %s |" % (m.group(1), sha(b"# changed after the trial\n"))), t) + "\nOne more line.\n")
    over_limit(w)
    settle(w)
    submit(w, "main", *FEW)
    was, now = ({r["prespec_sha256"] for r in records(w, s)} for s in ("trial", "main"))
    assert len(was) == len(now) == 1 and was != now == {sha(w.head[L.PRESPEC_PATH])}


# ------------------------------------------------------------------------------------------
# launching
def test_the_trial_launches_once_with_its_records_on_disk_first(w, monkeypatch):
    seen, real = [], L.write_lock

    def watched(text, append=False):
        seen.append(("note" if "IN FLIGHT" in text else "clear", len(L.read_state("launches.json", list))))
        real(text, append)
    monkeypatch.setattr(L, "write_lock", watched)
    out = submit(w, "trial")
    assert "LAUNCHED instance 0" in out and "1 of 1 instance(s) launched" in out
    (region, spec, ud), (then,) = w.launches[0], w.at_launch
    assert len(w.launches) == 1 and region == REGION1
    # on disk before RunInstances: the uploads, the entry, the note with the records and this very token
    note = json.loads(re.search(r"(?m)^DATA (.*)$", then["lock"]).group(1))
    recs = records(w)
    ids = [r["run_id"] for r in recs]
    assert ids == ["j5trial_judge_fn_22_s1690", "j5trial_judgegate_fn_22_s1690", "j5trial_judgegate_fn_23_s1691",
                   "j5trial_judge_fn_23_s1691"]
    assert [r["run_id"] for r in note["records"]] == ids and then["launches"] == []
    assert then["submits"][0]["run_ids"] == ids and spec["ClientToken"] in then["lock"]
    assert sorted(then["uploads"]) == sorted("e1/j5/trial/%s/%s" % (i, n) for i in ids for n in L.JOB_FILES)
    assert seen == [("note", 0), ("clear", 4)], "the note goes only once the records are on disk"
    assert L.lock_text() is None
    # the record
    r, entry = recs[1], L.read_state("submits.json", list)[0]
    assert tuple(r) == L.RECORD_KEYS and tuple(entry) == L.ENTRY_KEYS
    assert (r["stage"], r["position"], r["pair"], r["task_order"], r["relaunch_of"]) == ("trial", 1, 0, None, None)
    assert r["git_commit"] == w.sha and r["approved_usd"] == 24.0 and r["market"] == "on-demand"
    assert r["layout_sha256"] is r["predictions_sha256"] is r["gen_predictions_3_sha256"] is None
    assert r["pins_sha256"] == sha(w.head[L.PINS_PATH]) and r["prespec_sha256"] == sha(w.head[L.PRESPEC_PATH])
    assert r["submit_sha256"] == entry["sha256"] == L.entry_sha256(entry) and entry["prev_sha256"] == "0" * 64
    assert r["instance_id"] == w.ec2[REGION1][0]["InstanceId"] and r["s3_key"] == "e1/j5/trial/" + ids[1]
    assert L.BUCKET not in json.dumps(recs) and L.ACCOUNT not in json.dumps(recs)
    assert set(entry["approval"]) == {"usd", "question", "words"}
    # the instance
    assert spec["InstanceInitiatedShutdownBehavior"] == "terminate" and spec["InstanceType"] == "g6e.xlarge"
    assert "InstanceMarketOptions" not in spec and spec["MinCount"] == spec["MaxCount"] == 1
    tags = {t["Key"]: t["Value"] for t in spec["TagSpecifications"][0]["Tags"]}
    assert (tags["Project"], tags["Stage"]) == ("flight-recorder-j5", "trial")
    assert ud.split("\n")[1].startswith("shutdown -h +750") and len(ud) < 16384
    assert 'RUNS="%s"' % " ".join("%s=%s" % (x["run_id"], x["job_sha256"]) for x in recs) in ud
    # and once only
    clear(w)
    assert "[24] the trial was launched already" in submit(w, "trial", rc=1) and w.launches == []


def test_the_threshold_fact_alone_may_not_apply(w):
    cell = {"met": "doesn't apply", "date": "2026-12-22", "evidence": "J5's plan sets no alarm threshold"}
    gate(w, "threshold_recipe", **cell)
    assert "Every check passes" in go(w, "trial", "--commit", "C", rc=0)
    assert L.fact_problem(cell, "threshold_recipe") is None and L.fact_problem(cell) == "isn't marked met"
    assert L.fact_problem(dict(cell, evidence=" "), "threshold_recipe") == "names no evidence"
    assert 'Its cell in pins.json says "doesn\'t apply"' in " ".join(PLAN.read_text(encoding="ascii").split())
    submit(w, "trial")


def test_the_region_flag_keeps_to_that_region(w):
    submit(w, "trial", "--region", REGION2)
    assert {r["region"] for r in records(w)} == {REGION2} == {x[0] for x in w.launches}


def test_a_trial_that_started_nothing_can_try_again(w):
    w.no_capacity = True
    out = submit(w, "trial", rc=1)
    n = sum(len(L.REGIONS[r]["subnets"]) for r in L.REGION_ORDER)
    assert "NOT LAUNCHED: instance 0" in out and len(w.launches) == n
    first = {s["ClientToken"] for _, s, _ in w.launches}
    assert len(first) == n, "one token for each region and subnet"
    assert records(w) == [] and L.lock_text() is None and len(L.read_state("submits.json", list)) == 1
    assert outcomes() == {"no_capacity": 4}
    w.no_capacity = False
    submit(w, "trial")
    entries = L.read_state("submits.json", list)
    assert len(records(w)) == 4 and entries[1]["prev_sha256"] == entries[0]["sha256"]
    assert w.launches[-1][1]["ClientToken"] not in first
    assert L.chain_problems(entries, records(w)) == []


def test_a_failed_trial_run_isnt_relaunched(w):
    submit(w, "trial")
    recs = records(w)
    w.now += timedelta(hours=5)
    for i, r in enumerate(recs):
        w.write_run("trial", r["run_id"], rc=1 if i == 2 else 0, result=i != 2)
    w.end(recs[0]["instance_id"], 5.0)
    go(w, "trial", "--status", rc=0)
    go(w, "trial", "--collect", rc=0)
    clear(w)
    assert "[24]" in submit(w, "trial", rc=1) and "[24]" in submit(w, "relaunch", rc=1) and w.launches == []


def test_a_failed_upload_launches_nothing(w):
    w.fail["s3 cp"] = 1
    out = submit(w, "trial", rc=1)
    assert "REFUSED: upload failed for job.py" in out and "Nothing is in flight" in out
    assert w.launches == [] and records(w) == [] and L.lock_text() is None
    assert outcomes() == {"not_sent": 4}                           # so the entry without records stops nothing
    del w.fail["s3 cp"]
    submit(w, "trial")
    assert outcomes(1) == {"not_sent": 4} and outcomes(2) == {"started": 4} and len(records(w)) == 4


def test_main_starts_in_number_order_and_stops_at_the_first_miss(w):
    ready_main(w)
    clear(w)
    subnets = sum(len(L.REGIONS[r]["subnets"]) for r in L.REGION_ORDER)
    w.script = ["ok", "InsufficientInstanceCapacity", "ok"] + ["InsufficientInstanceCapacity"] * subnets
    out = submit(w, "main", rc=1)
    assert "2 of 20 instance(s) launched" in out and "NOT LAUNCHED: instance 2 " in out
    assert [r["instance"] for r in records(w, "main")] == [0] * 8 + [1] * 8
    assert len(w.launches) == 3 + subnets, "instance 3 was never tried"
    names = [s["TagSpecifications"][0]["Tags"][0]["Value"] for _, s, _ in w.launches]
    assert names == ["fr-j5-main-0"] + ["fr-j5-main-1"] * 2 + ["fr-j5-main-2"] * subnets
    assert L.lock_text() is None and outcomes(2) == {"started": 16, "no_capacity": 8, "not_sent": 136}
    # a later --submit goes on from instance 2, and no run is launched twice
    submit(w, "main", "--max-instances", "1")
    submit(w, "main")
    recs = records(w, "main")
    assert [r["instance"] for r in recs] == [i for i in range(20) for _ in range(8)]
    assert len({r["run_id"] for r in recs}) == 160 and len({r["instance_id"] for r in recs}) == 20
    for a, b in zip(recs[::2], recs[1::2]):
        assert (a["instance_id"], a["seed"], a["task"]) == (b["instance_id"], b["seed"], b["task"])
        assert {a["condition"], b["condition"]} == set(R.CONDITIONS), "a pair stays on one instance"
    clear(w)
    out = submit(w, "main", rc=1)
    assert "no run is launched twice" in out and w.launches == []


def test_the_quota_counts_every_live_g_instance(w):
    ready_main(w)
    clear(w)
    w.quota = {REGION1: 12.0, REGION2: 8.0}
    w.start(REGION1, kind="g5.xlarge")                                       # somebody else's
    w.start(REGION1, kind="g5.xlarge", InstanceLifecycle="spot")             # spot has a quota of its own
    w.start(REGION2, kind="g4dn.xlarge", state="stopping")
    out = submit(w, "main", rc=1)
    recs = records(w, "main")
    assert "room for 2 instance(s)" in out and "quota for 3 of the 20" in out
    assert [r["region"] for r in recs[::8]] == [REGION1, REGION1, REGION2]
    assert "3 of 20 instance(s) launched" in out and "no quota" in out


def test_instances_ec2_doesnt_list_yet_still_use_quota(w):
    w.quota[REGION1] = 8.0
    assert L.quota_room(REGION1)[0] == 2
    assert L.quota_room(REGION1, ["i-new"])[0] == 1
    i = w.start(REGION1)
    assert L.quota_room(REGION1, [i["InstanceId"]])[0] == 1, "a listed one isn't counted twice"


def test_the_budget_counts_every_launch(w):
    ready_main(w)
    submit(w, "main", "--max-instances", "1")
    assert L.committed_h(records(w), ("main",), {}) == 24.75
    finish_main(w, {})
    hours = L.read_state("instance_hours.json", dict)
    assert L.committed_h(records(w), ("main",), hours) == 10.0
    assert L.committed_h(records(w), ("trial", "main"), hours) == 15.0
    out = go(w, "main", "--commit", "C", rc=0)
    assert "at most USD %.2f for this call, USD %.2f already committed" % (
        19 * 24.75 * L.ALL_IN_USD_H, 10 * L.ALL_IN_USD_H) in out


def test_main_and_the_relaunches_count_against_either_ceiling(w):
    """With one question and one figure for both cells, with two that differ, and with a figure that would hold the
    relaunches alone."""
    ready_relaunch(w)                                              # two main instances of 10 h each, two failed runs
    one = {"usd": 1042.0, "question": "May the 160 and up to 16 relaunches cost at most USD 1,042?"}
    main, two = 20.0 * L.ALL_IN_USD_H, 2 * L.worst_h(1) * L.ALL_IN_USD_H
    for cells in ((one, one), (YES["main"], one), (one, dict(one, question=one["question"] + " Really?")),
                  (one, {"usd": 113.0, "question": "May 16 relaunches cost USD 113?"})):
        for stage, cell in zip(ML, cells):
            appr(w, stage, **{k: cell[k] for k in ("usd", "question")})
        assert "USD %.2f already committed" % main in go(w, "relaunch", "--commit", "C", rc=0), cells
    set_hours(hours=27.0, final=True)                              # 101.36 for main, and the relaunches' 14.08
    clear(w)
    out = submit(w, "relaunch", rc=1)
    assert "[21] USD %.2f committed plus USD %.2f for this call is over the approved USD 113.00" % (
        54 * L.ALL_IN_USD_H, two) in out and w.launches == []
    set_hours(hours=10.0, final=True)
    submit(w, "relaunch")
    for cell in (one, YES["main"]):                                # and main's next call counts the relaunches
        appr(w, "main", **{k: cell[k] for k in ("usd", "question")})
        out = go(w, "main", "--commit", "C", "--max-instances", "1")
        assert "USD %.2f already committed, USD %.2f approved" % (main + two, cell["usd"]) in out
    left = 18 * L.worst_h(8) * L.ALL_IN_USD_H                      # main's other instances fit without the relaunches
    assert main + left < 882.72 < main + two + left
    appr(w, "main", usd=882.72, question="May the 160 cost USD 882.72?")
    assert "[21] USD %.2f committed" % (main + two) in go(w, "main", "--commit", "C", rc=1)


def outcomes(n=1):
    """{word: how many runs} of the n-th --submit."""
    said = list(L.read_state("submits.json", list)[n - 1]["outcomes"].values())
    return {x: said.count(x) for x in said}


def lose_launches(stage):
    """launches.json without that stage's records, as if they had never been written."""
    f = L.STATE_DIR / "launches.json"
    f.write_bytes(dump([r for r in json.loads(f.read_text()) if r["stage"] != stage]))


def test_a_lost_launch_record_stops_every_later_submit(w):
    """launches.json is lost and the instance is gone from EC2, so submits.json alone knows of the launch."""
    ready_main(w)
    submit(w, "main", "--max-instances", "1")
    ids = [r["run_id"] for r in records(w, "main")]
    assert outcomes(2) == {"started": 8}
    lose_launches("main")
    w.ec2 = {region: [] for region in w.ec2}
    clear(w)
    for stage in L.STAGES:
        out = submit(w, stage, rc=1)
        assert "[23] submits.json entry 2 says that %s may have started, and launches.json has no record of it" % (
            ", ".join(ids)) in out, stage
    assert w.launches == [] and w.uploads == []


def test_an_in_flight_launch_blocks_even_without_its_lock(w):
    w.script = ["lost"]
    submit(w, "trial", rc=1)
    assert outcomes() == {"in_flight": 4}
    L.lock_path().unlink()                                         # by hand, instead of --status
    w.ec2 = {region: [] for region in w.ec2}
    clear(w)
    out = submit(w, "trial", rc=1)
    assert codes(out) == {"23"} and "submits.json entry 1 says that " in out and w.aws_calls() == []


def test_what_became_of_each_run_is_in_the_entry(w):
    """Before the uploads it's not_sent, right before RunInstances in_flight, and then what happened."""
    ready_main(w)
    clear(w)
    submit(w, "main", "--max-instances", "2")
    seen = [list(x["submits"][1]["outcomes"].values()) for x in w.at_launch]
    assert seen == [["in_flight"] * 8 + ["not_sent"] * 8, ["started"] * 8 + ["in_flight"] * 8]
    assert outcomes(2) == {"started": 16}
    e = L.read_state("submits.json", list)
    assert tuple(e[1]) == L.ENTRY_KEYS and L.chain_problems(e, records(w)) == []
    e[1]["outcomes"][e[1]["run_ids"][0]] = "not_sent"
    assert any("has a launch record, and submits.json entry 2 says that it never" in x
               for x in L.chain_problems(e, records(w)))
    for bad in ({}, dict.fromkeys(e[1]["run_ids"], "maybe"), dict.fromkeys(e[1]["run_ids"][1:], "started")):
        e[1]["outcomes"] = bad
        assert L.chain_problems(e, records(w)) == ["submits.json entry 2 doesn't say what became of each of its runs"]


def codes(out):
    return set(re.findall(r"(?m)^(?:REFUSED: |--submit would REFUSE: )?\[(\d+)\]", out))


def test_an_instance_inside_its_worst_hours_stops_nothing(w):
    ready_main(w)
    submit(w, "main", "--max-instances", "1")
    w.now += timedelta(hours=24.7)                                 # up, and nobody ran --status
    assert L.past_worst(records(w), L.read_state("instance_hours.json", dict)) == {}
    submit(w, "main", "--max-instances", "1")
    assert L.committed_h(records(w), ("main",), {}) == 49.5 and len(records(w, "main")) == 16


def test_an_instance_left_up_stops_every_submit_and_counts_its_real_hours(w):
    """One main instance is up for 200 h and nobody ran --status. Its worst case was 24.75 h."""
    ready_main(w)
    submit(w, "main", "--max-instances", "1")
    iid = records(w, "main")[0]["instance_id"]
    w.now += timedelta(hours=200)
    before = tree()
    clear(w)
    for stage in L.STAGES:
        out = submit(w, stage, rc=1)
        assert ("[23] instance %s has no final hours 200.00 h after its launch, and its worst case was 24.75 h, so "
                "it may still be up and costing money. Run main --status, which settles its hours, and end it if "
                "it's still up" % iid) in out, stage
    assert w.launches == [] and w.aws_calls() == [] and tree() == before
    assert L.committed_h(records(w), ("main",), {}) == pytest.approx(201.0)
    assert L.committed_h(records(w), ("trial",), L.read_state("instance_hours.json", dict)) == 5.0
    out = go(w, "main", "--commit", "C", "--max-instances", "1", rc=1)
    assert codes(out) == {"23"} and "USD %.2f already committed" % (201 * L.ALL_IN_USD_H) in out
    assert codes(go(w, "main", "--commit", "C", rc=1)) == {"21", "23"}, "19 more would pass the ceiling too"
    assert "WARNING: %s is up past 24.75 h" % iid in go(w, "main", "--status", rc=0)
    assert codes(submit(w, "main", rc=1)) == {"21", "23"}, "--status alone doesn't settle one that's still up"
    w.end(iid, 200.5)
    go(w, "main", "--status", rc=0)
    assert L.committed_h(records(w), ("main",), L.read_state("instance_hours.json", dict)) == 200.5
    assert codes(submit(w, "main", rc=1)) == {"21"}, "what it really cost still counts"
    submit(w, "main", "--max-instances", "1")


# ------------------------------------------------------------------------------------------
# answers that never came
@pytest.mark.parametrize("act", ["lost", "kill", "garbage", "no id"])
def test_an_ambiguous_answer_blocks_until_status_finds_the_instance(w, act):
    w.script = [act]
    out = submit(w, "trial", rc=1)
    assert "An instance may be running" in out and len(w.launches) == 1, "nothing else is tried after it"
    assert "IN FLIGHT" in L.lock_text() and "STOPPED" in L.lock_text() and records(w) == []
    clear(w)
    assert "launch.lock exists" in submit(w, "trial", rc=1) and w.aws_calls() == []
    out = go(w, "trial", "--status", rc=0)
    assert "found i-" in out and "launch.lock is cleared" in out and L.lock_text() is None
    assert outcomes() == {"started": 4}
    recs = records(w)
    assert len(recs) == 4 and recs[0]["instance_id"] == w.ec2[REGION1][0]["InstanceId"]
    assert tuple(recs[0]) == L.RECORD_KEYS and L.chain_problems(L.read_state("submits.json", list), recs) == []
    assert "[24]" in submit(w, "trial", rc=1)


def test_an_answer_that_never_came_with_nothing_up(w):
    w.script = ["lost, none up"]
    submit(w, "trial", rc=1)
    out = go(w, "trial", "--status", rc=0)
    assert "still unknown" in out and L.lock_text() is not None, "EC2 can miss a new instance for a while"
    w.now += timedelta(hours=1.1)
    out = go(w, "trial", "--status", rc=0)
    assert "no instance ever started" in out and L.lock_text() is None and records(w) == []
    assert outcomes() == {"none_started": 4}
    submit(w, "trial")
    assert len(records(w)) == 4


def test_a_call_that_ended_hours_after_its_note_gets_its_own_hour(w):
    """The PC slept through the call, so the note is old and EC2 may still not list what it started."""
    w.script = ["lost, none up"]
    submit(w, "trial", rc=1)
    w.now += timedelta(hours=3)
    text = L.lock_text()
    L.lock_path().write_text(re.sub(r"(?m)^STOPPED \S+Z", "STOPPED " + L._utc(w.now), text), encoding="ascii")
    assert "still unknown" in go(w, "trial", "--status", rc=0) and L.lock_text() is not None
    w.now += timedelta(hours=1.1)
    assert "no instance ever started" in go(w, "trial", "--status", rc=0) and L.lock_text() is None


def test_what_only_cloudtrail_or_s3_remembers(w):
    w.script = ["lost"]
    submit(w, "trial", rc=1)
    w.now += timedelta(hours=9)
    (i,) = w.ec2[REGION1]
    w.ec2[REGION1] = []
    run = records_in_lock()[0]["run_id"]
    w.write_run("trial", run)
    assert "Take this to the author" in go(w, "trial", "--status", rc=0) and L.lock_text() is not None
    event = {"requestParameters": {"clientToken": i["ClientToken"]}, "eventTime": L._utc(T0),
             "responseElements": {"instancesSet": {"items": [{"instanceId": i["InstanceId"]}]}}}
    failed = dict(event, errorCode="Server.InsufficientInstanceCapacity")
    w.trail[REGION1] = [{"CloudTrailEvent": "{}"}] + [{"CloudTrailEvent": json.dumps(e)} for e in (failed, event)]
    out = go(w, "trial", "--status", rc=0)
    assert "found %s" % i["InstanceId"] in out and records(w)[0]["instance_id"] == i["InstanceId"]


def records_in_lock():
    return json.loads(re.search(r"(?m)^DATA (.*)$", L.lock_text()).group(1))["records"]


def test_two_instances_with_one_launchs_tokens_go_to_the_author(w):
    w.script = ["lost"]
    submit(w, "trial", rc=1)
    seed = records_in_lock()[0]["token_seed"]
    w.start(REGION2, {"ClientToken": L.tokens(seed, REGION2)[0]})
    out = go(w, "trial", "--status", rc=0)
    assert "2 instances carry this launch's tokens" in out and out.count("terminate-instances") == 2
    assert L.lock_text() is not None and records(w) == []


def test_a_launcher_killed_between_the_note_and_the_record(w):
    """A real kill runs no handler. The lock is put back to what was on disk when RunInstances went out."""
    w.script = ["kill"]
    submit(w, "trial", rc=1)
    (L.STATE_DIR / "launch.lock").write_text(w.at_launch[0]["lock"], encoding="ascii")
    assert "STOPPED" not in L.lock_text() and records(w) == []
    clear(w)
    assert "launch.lock exists" in submit(w, "trial", rc=1) and w.aws_calls() == []
    out = go(w, "trial", "--status", rc=0)
    assert "found i-" in out and "a --submit may still be running" in out and records(w) == []
    w.now += timedelta(hours=1.1)
    out = go(w, "trial", "--status", rc=0)
    assert "launch.lock is cleared" in out and len(records(w)) == 4


def test_a_launcher_killed_between_the_record_and_the_clear(w):
    submit(w, "trial")
    (L.STATE_DIR / "launch.lock").write_text(w.at_launch[0]["lock"], encoding="ascii")
    tamper("submits.json", lambda d: d[0].update(outcomes=w.at_launch[0]["submits"][0]["outcomes"]))
    assert outcomes() == {"in_flight": 4}
    w.now += timedelta(hours=1.1)
    out = go(w, "trial", "--status", rc=0)
    assert "is in launches.json already" in out and L.lock_text() is None and len(records(w)) == 4
    assert outcomes() == {"started": 4}


def test_a_kill_in_main_keeps_what_was_launched(w):
    ready_main(w)
    w.script = ["ok", "kill"]
    submit(w, "main", rc=1)
    assert [r["instance"] for r in records(w, "main")] == [0] * 8
    go(w, "main", "--status", rc=0)
    assert [r["instance"] for r in records(w, "main")] == [0] * 8 + [1] * 8
    clear(w)
    submit(w, "main", "--max-instances", "1")
    assert [r["instance"] for r in records(w, "main")[16:]] == [2] * 8


def test_a_note_too_old_starts_nothing_more(w):
    real = w.error

    def slow(code, op="An"):                 # a miss that took 48 minutes to come back
        w.now += timedelta(hours=0.8 if code == "InsufficientInstanceCapacity" else 0)
        return real(code, op)
    w.error, w.no_capacity = slow, True
    out = submit(w, "trial", rc=1)
    assert "over 0.75 h old" in out and len(w.launches) == 1 and "STOPPED" in L.lock_text()


@pytest.mark.parametrize("text", ["", "pid 4, since 2027-01-01T00:00:00Z\n"])
def test_a_bare_lock_blocks_and_says_so(w, text):
    L.write_synced(L.STATE_DIR / "launch.lock", text.encode())
    assert "nothing was in flight" in submit(w, "trial", rc=1) and w.aws_calls() == []
    assert L.lock_text() == text, "only a person deletes it"


def test_an_unreadable_note_settles_nothing(w):
    L.write_synced(L.STATE_DIR / "launch.lock", b"pid 4, since x\nIN FLIGHT cut o")
    assert "note doesn't read" in go(w, "trial", "--status", rc=0) and L.lock_text() is not None


def test_a_second_launcher_during_the_first(w):
    second = []
    w.script = [lambda world: second.append(submit(world, "trial", rc=1))]
    submit(w, "trial")
    assert "launch.lock exists" in second[0] and len(w.launches) == 1 and len(records(w)) == 4
    assert L.lock_text() is None


def test_eight_launchers_and_one_lock(w):
    got, gate_ = [], threading.Barrier(8)

    def one():
        gate_.wait()
        try:
            L.acquire_lock()
            got.append(1)
        except L.Refused:
            got.append(0)
    threads = [threading.Thread(target=one) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(got) == [0] * 7 + [1]


# ------------------------------------------------------------------------------------------
# relaunches
def stamp(hours):
    return L._utc(T0 + timedelta(hours=hours))


def test_relaunches_go_in_the_order_the_runs_failed(w):
    ready_main(w)
    submit(w, "main", "--max-instances", "2")
    launched = _parse(records(w, "main")[0]["submitted_utc"])
    at = {k: L._utc(launched + timedelta(hours=h)) for k, h in {2: 6, 5: 3, 11: 3, 12: 1}.items()}
    # 7 is lost and never took a step, so its time is its instance's end: after all the others
    recs = finish_main(w, {2: (1, at[2]), 5: ("stalled", at[5]), 11: (137, at[11]), 12: ("bad-job", at[12]),
                           7: (None, None)})
    lost = "e1/j5/main/%s/status.json" % recs[7]["run_id"]
    assert json.loads(w.s3[lost])["rc"] is None
    copy_ = L.status_copies("main")[recs[7]["run_id"]]
    assert copy_["rc"] == "lost"
    tamper_status(recs[7]["run_id"], ts=None)
    clear(w)
    out = submit(w, "relaunch")
    again = records(w, "relaunch")
    want = [recs[i]["run_id"] for i in (12, 5, 11, 2, 7)]          # 5 and 11 tie: the layout's order
    assert [r["relaunch_of"] for r in again] == want and [r["run_id"] for r in again] == [i + "_r1" for i in want]
    assert len({r["instance_id"] for r in again}) == 5, "each on its own instance"
    assert "relaunch 1: %s, rc bad-job" % want[0] in out
    for new in again:
        old = next(r for r in recs if r["run_id"] == new["relaunch_of"])
        assert all(new[k] == old[k] for k in ("task", "condition", "seed", "task_order", "pair", "pool_sha256"))
    assert all("shutdown -h +210" in ud for _, _, ud in w.launches)
    # no second relaunch, and no rerun of a finished run
    clear(w)
    assert "[24] no unfinished main run is waiting" in submit(w, "relaunch", rc=1) and w.launches == []


def _parse(s):
    return L._parse_utc(s)


def tamper_status(run_id, **kw):
    f = L.RUNS_DIR / "main" / "status" / (run_id + ".json")
    f.write_bytes(dump(dict(json.loads(f.read_text()), **kw)))


def test_at_most_sixteen_ever(w):
    ready_main(w)
    submit(w, "main", "--max-instances", "3")
    launched = _parse(records(w, "main")[0]["submitted_utc"])
    recs = finish_main(w, {i: (1, L._utc(launched + timedelta(minutes=i))) for i in range(18)})
    submit(w, "relaunch", "--max-instances", "1")
    assert [r["relaunch_of"] for r in records(w, "relaunch")] == [recs[0]["run_id"]]
    out = submit(w, "relaunch")
    assert "no relaunch for %s, %s: past 16" % (recs[16]["run_id"], recs[17]["run_id"]) in out
    assert [r["relaunch_of"] for r in records(w, "relaunch")] == [r["run_id"] for r in recs[:16]]
    clear(w)
    out = submit(w, "relaunch", rc=1)
    assert "[24] 16 runs were relaunched, the most there can be" in out and "the author decides" in out
    assert w.launches == []


def test_an_ambiguous_run_stops_every_relaunch(w):
    ready_relaunch(w)
    run = next(i for i, st in L.status_copies("main").items() if L.finished(st))
    tamper_status(run, s3_result_json="absent")
    clear(w)
    out = submit(w, "relaunch", rc=1)
    assert "[24] %s may have finished: rc 0, result absent in S3" % run in out and "the author decides" in out
    assert w.launches == []


ODD = {"the last status is missing": ("lost", "present"), "the status doesn't read": ("unread", "present"),
       "the job hung after it": ("stalled", "present"), "no manifest": (0, "unverified"), "rc 139": (139, "present"),
       "no result": (0, "absent")}


def may_have_finished(w, why):
    """Main's first instance ends. One run failed, and one has its result in S3 with something else off, or rc 0 and
    no result. -> (the records, the odd run's id, what --collect printed)"""
    ready_main(w)
    submit(w, "main", "--max-instances", "1")
    recs = finish_main(w, {1: ("stalled", None)}, collect=False)
    run, key = recs[7]["run_id"], "e1/j5/main/%s/" % recs[7]["run_id"]
    if why == "the last status is missing":
        w.s3[key + "status.json"] = json.dumps({"run_id": run, "step": 399, "rc": None, "ts": L._utc(w.now)}).encode()
    elif why == "the status doesn't read":
        w.s3[key + "status.json"] = b'{"run_id": "%s", "rc"' % run.encode()
    elif why in ("the job hung after it", "rc 139"):
        w.write_run("main", run, rc=ODD[why][0])
    elif why == "no result":
        w.write_run("main", run, result=False)
        del w.s3[key + "result.json"]
    else:
        del w.s3[key + "MANIFEST.sha256"]
    go(w, "main", "--status", rc=0)
    out = go(w, "main", "--collect", rc=0)
    st = L.status_copies("main")[run]
    assert (st["rc"], st["s3_result_json"]) == ODD[why] and L.ambiguous(st)
    clear(w)
    return recs, run, out


@pytest.mark.parametrize("why", ODD)
def test_a_run_that_may_have_finished_is_never_rerun(w, why):
    recs, run, out = may_have_finished(w, why)
    assert "STOP: %s may have finished: rc %s, result %s in S3" % ((run,) + ODD[why]) in out
    assert (L.RUNS_DIR / "main" / (run + ".json")).exists() == (ODD[why][1] == "present")
    out = submit(w, "relaunch", rc=1)
    assert "[24] %s may have finished" % run in out and w.launches == [] and records(w, "relaunch") == []
    X = pytest.importorskip("export_j5")
    assert X.ambiguous(X.status_copies(L.RUNS_DIR / "main", [run])[run]), "the exporter has the same rule"


WORDS = '2027-01-07 "a made-up answer"'


def decide(*rows):
    """decisions.json with these (run id, decision, other cells) rows."""
    L.write_json(L.STATE_DIR / "decisions.json", [dict(
        {"run_id": r[0], "decision": r[1], "words": WORDS, "utc": "2027-01-07T09:00:00Z"}, **(r[2] if r[2:] else {}))
        for r in rows])


@pytest.mark.parametrize("why", ODD)
def test_the_authors_answer_settles_a_run_that_may_have_finished(w, why):
    recs, run, _ = may_have_finished(w, why)
    failed = recs[1]["run_id"]                                     # it stalled, so its relaunch waits for the answer
    out = submit(w, "relaunch", rc=1)
    assert codes(out) == {"24"} and "and runs/j5/train_state/decisions.json takes their answer" in out
    decide((run, "lost"))
    out = go(w, "relaunch", "--commit", "C", rc=0)
    assert "%s counts as lost: the author's decision" % run in out and "relaunch 1: %s, rc stalled" % failed in out
    assert "%s_r1" % run not in out and "relaunch 2" not in out
    decide((run, "relaunch"))
    GUARD["opened"] = []
    out = submit(w, "relaunch")
    opened, GUARD["opened"] = GUARD["opened"], None
    assert re.search(r"relaunch \d: %s, rc %s at \S+ It may have finished, and the author said relaunch" % (
        run, ODD[why][0]), out)
    again = records(w, "relaunch")
    assert {r["relaunch_of"] for r in again} == {failed, run} and len({r["instance_id"] for r in again}) == 2
    assert opened and not {(L.RUNS_DIR / "main" / (r["run_id"] + ".json")).as_posix() for r in recs} & set(opened)
    clear(w)
    assert "[24] no unfinished main run is waiting" in submit(w, "relaunch", rc=1) and w.launches == []
    out = go(w, "main", "--collect", rc=0)
    assert "DECIDED: %s may have finished: rc %s, result %s in S3. The author said relaunch" % (
        (run,) + ODD[why]) in out and "STOP" not in out


def test_an_answer_puts_the_run_in_the_order_of_failure(w):
    recs, run, _ = may_have_finished(w, "rc 139")
    start = _parse(recs[0]["submitted_utc"])
    tamper_status(recs[1]["run_id"], ts=L._utc(start + timedelta(hours=6)))
    tamper_status(run, ts=L._utc(start + timedelta(hours=2)))
    decide((run, "relaunch"))
    submit(w, "relaunch")
    assert [r["relaunch_of"] for r in records(w, "relaunch")] == [run, recs[1]["run_id"]]


def test_an_answer_never_reruns_a_run_that_turns_out_finished(w):
    """The result had no manifest, and the author said relaunch. By the launch S3 has the manifest, so the result can
    be checked: --collect takes it, and the answer then changes nothing."""
    recs, run, _ = may_have_finished(w, "no manifest")
    decide((run, "relaunch"), (recs[1]["run_id"], "lost"), (recs[2]["run_id"], "relaunch"))
    assert "relaunch 2: " in go(w, "relaunch", "--commit", "C", rc=0)
    key = "e1/j5/main/%s/" % run
    w.write_run("main", run, ts=L.status_copies("main")[run]["ts"])
    kept = w.s3[key + "MANIFEST.sha256"]
    out = submit(w, "relaunch", rc=1)
    assert codes(out) == {"27"} and "S3 holds more of %s than its status copy says. Run main --collect" % run in out
    w.s3[key + "MANIFEST.sha256"] = kept.replace(sha(w.s3[key + "result.json"]).encode(), b"0" * 64)
    assert "relaunch 2: " in go(w, "relaunch", "--commit", "C", rc=0), "a result that doesn't match isn't one"
    w.s3[key + "MANIFEST.sha256"] = kept
    go(w, "main", "--collect", rc=0)
    assert L.finished(L.status_copies("main")[run])
    submit(w, "relaunch")                          # run 1 only failed, so its row changes nothing either
    assert [r["relaunch_of"] for r in records(w, "relaunch")] == [recs[1]["run_id"]]


def test_an_answer_on_a_relaunch_that_may_have_finished(w):
    ready_relaunch(w)
    submit(w, "relaunch", "--max-instances", "1")
    first = records(w, "relaunch")[0]
    w.now += timedelta(hours=2)
    w.write_run("relaunch", first["run_id"], rc=139)
    w.end(first["instance_id"], 1.5)
    go(w, "relaunch", "--status", rc=0)
    assert "STOP: %s may have finished" % first["run_id"] in go(w, "relaunch", "--collect", rc=0)
    assert "[24] %s may have finished" % first["run_id"] in submit(w, "relaunch", rc=1)
    decide((first["run_id"], "relaunch"))
    out = submit(w, "relaunch", rc=1)
    assert codes(out) == {"24"} and "says relaunch for %s, a relaunch run, and only main" % first["run_id"] in out
    assert "REFUSED: runs/j5/train_state/decisions.json, row 1, says" in go(w, "relaunch", "--collect", rc=1)
    decide((first["run_id"], "lost"))
    out = go(w, "relaunch", "--collect", rc=0)
    assert "DECIDED: %s may have finished" % first["run_id"] in out and "STOP" not in out
    submit(w, "relaunch")
    assert len(records(w, "relaunch")) == 2 and first["relaunch_of"] != records(w, "relaunch")[1]["relaunch_of"]


def test_a_decisions_file_that_isnt_right_stops_the_relaunches(w):
    recs, run, _ = may_have_finished(w, "rc 139")
    trial = records(w, "trial")[0]["run_id"]
    for rows, why in (([(run, "maybe")], "row 1, has a decision that isn't relaunch or lost"),
                      ([(run, "lost", {"words": "yes"})], "row 1, needs the author's dated words"),
                      ([(run, "lost"), (run, "lost")], "row 2, names %s a second time" % run),
                      ([("j5_judge_other_s1600", "lost")], "no launch record has that run id"),
                      ([(trial, "relaunch")], "a trial run, and only main runs are relaunched")):
        decide(*rows)
        out = submit(w, "relaunch", rc=1)
        assert codes(out) == {"24"} and why in out and w.launches == [], why
        assert why in go(w, "main", "--collect", rc=1), "the exporter sends people here for the row"
    (L.STATE_DIR / "decisions.json").write_bytes(b"[{")
    assert "decisions.json isn't valid JSON" in submit(w, "relaunch", rc=1)


def test_the_two_files_with_the_rule_agree_on_every_copy():
    X, TR = pytest.importorskip("export_j5"), pytest.importorskip("trial_report")
    assert set(TR.FINAL_RC) == set(L.FINAL_RC + L.LOCAL_RC)
    for rc in (0, 1, 137) + L.FINAL_RC + L.LOCAL_RC:
        for result in ("present", "absent", "unverified"):
            st = {"rc": rc, "s3_result_json": result}
            assert (X.finished(st), X.ambiguous(st)) == (L.finished(st), L.ambiguous(st)), st
            assert L.finished(st) == (rc == 0 and result == "present")
            assert L.ambiguous(st) == (not L.finished(st) and not (rc not in (0, "unread") and result == "absent"))


def test_the_order_needs_every_main_run_collected(w):
    ready_main(w)
    submit(w, "main", "--max-instances", "1")
    assert "8 launched main run(s) have no status copy" in go(w, "relaunch", "--commit", "C", rc=1)


def test_no_result_is_opened_to_decide_anything(w):
    ready_relaunch(w)
    clear(w)
    for r in records(w, "main") + records(w, "trial"):              # any score would do the same as none
        f = L.RUNS_DIR / r["stage"] / (r["run_id"] + ".json")
        if f.exists():
            f.write_bytes(b"\x00 not even JSON")
    GUARD["opened"] = []
    out = submit(w, "relaunch")
    opened, GUARD["opened"] = GUARD["opened"], None
    assert "2 of 2 instance(s) launched" in out
    results = {(L.RUNS_DIR / r["stage"] / (r["run_id"] + ".json")).as_posix() for r in records(w)}
    assert opened and not results & set(opened)


def test_the_report_names_relaunched_runs_and_split_pairs(w):
    ready_relaunch(w)
    recs = records(w, "main")
    submit(w, "relaunch")
    out = go(w, "relaunch", "--status", rc=0)
    assert out.count("RELAUNCHED") == 2 and out.count("its pair is open") == 2
    w.now += timedelta(hours=2)
    first, second = records(w, "relaunch")
    w.write_run("relaunch", first["run_id"])
    w.write_run("relaunch", second["run_id"], rc=1, result=False)
    for r in (first, second):
        w.end(r["instance_id"], 1.5)
    go(w, "relaunch", "--status", rc=0)
    out = go(w, "relaunch", "--collect", rc=0)
    line = "RELAUNCHED %s as %s on %s; its pair is on two instances"
    assert line % (first["relaunch_of"], first["run_id"], first["instance_id"]) in out
    assert re.search(r"RELAUNCHED %s as .* its pair is dropped: %s has no finished run" % (
        second["relaunch_of"], second["relaunch_of"]), out)
    assert {first["relaunch_of"], second["relaunch_of"]} == {recs[3]["run_id"], recs[9]["run_id"]}
    assert "RELAUNCHED" in go(w, "main", "--status", rc=0)


# ------------------------------------------------------------------------------------------
# status, hours, collect
def test_status_prints_the_runs_and_settles_the_hours(w):
    submit(w, "trial")
    recs = records(w)
    iid = recs[0]["instance_id"]
    w.now += timedelta(hours=2)
    w.write_run("trial", recs[0]["run_id"])
    w.s3["e1/j5/trial/%s/status.json" % recs[1]["run_id"]] = json.dumps(
        {"run_id": recs[1]["run_id"], "step": 57, "rc": None, "ts": L._utc(w.now), "judge": "0." + TELLTALE}).encode()
    out = go(w, "trial", "--status", rc=0)
    assert re.search(r"%s +%s +running +399 +0 " % (recs[0]["run_id"], iid), out)
    assert re.search(r"%s +%s +running +57 +- " % (recs[1]["run_id"], iid), out)
    assert "2.00 h, so far, about USD 3.75" in out and "4 launched, 1 with a final rc" in out
    assert L.read_state("instance_hours.json", dict)[iid] == {"hours": 2.0, "final": False}
    w.end(iid, 5.0)
    out = go(w, "trial", "--status", rc=0)
    assert "5.00 h, final (end)" in out and "every launched run has a final rc" in out
    assert re.search(r"%s .* lost " % recs[2]["run_id"], out)
    assert L.read_state("instance_hours.json", dict)[iid] == {"hours": 5.0, "final": True}
    assert L.read_state("instance_hours_source.json", dict)[iid] == {"source": "end", "hours": 5.0}


def test_a_look_that_stopped_between_the_two_hours_files_leaves_a_bound(w):
    """The hours are final and nothing says where they came from. The next look calls them a bound, and measures them
    anew once EC2 gives an end time."""
    submit(w, "trial")
    iid = records(w)[0]["instance_id"]
    w.end(iid, 5.0)
    go(w, "trial", "--status", rc=0)
    L.write_json(L.STATE_DIR / "instance_hours_source.json", {})
    L.write_json(L.STATE_DIR / "instance_hours.json", {iid: {"hours": 5.1, "final": True}})
    assert "5.10 h, final (bound)" in go(w, "trial", "--status", rc=0)
    out = go(w, "trial", "--status", rc=0)
    assert "measured anew" in out and "5.00 h, final (end)" in out


def test_a_lost_launch_file_isnt_a_quiet_stage(w):
    assert "WARNING" not in go(w, "trial", "--status", rc=0)
    submit(w, "trial")
    (L.STATE_DIR / "launches.json").unlink()
    out = go(w, "trial", "--status", rc=1)
    assert "no launched run in stage trial" in out and "WARNING: submits.json entry 1 says that j5trial_" in out


@pytest.mark.parametrize("gone", [True, False])
def test_an_ended_instance_without_an_end_time_gets_a_bound(w, gone):
    submit(w, "trial")
    iid = records(w)[0]["instance_id"]
    w.now += timedelta(hours=3)
    go(w, "trial", "--status", rc=0)
    w.now += timedelta(hours=40)
    if gone:
        w.ec2[REGION1] = []
    else:
        w.end(iid, 1.0, reason=False)
    assert "12.75 h, final (bound)" in go(w, "trial", "--status", rc=0)
    assert L.read_state("instance_hours_source.json", dict)[iid] == {"source": "bound", "hours": 12.75,
                                                                     "lower_hours": 3.0}


@contextlib.contextmanager
def hidden(w):
    """EC2 answers that it has no instance at all, as it can for a moment."""
    kept, w.ec2 = w.ec2, {r: [] for r in w.ec2}
    yield
    w.ec2 = kept


def test_one_short_answer_doesnt_end_a_running_instance(w):
    ready_main(w)
    submit(w, "main", "--max-instances", "1")
    recs = records(w, "main")
    iid = recs[0]["instance_id"]
    w.now += timedelta(hours=2)
    w.write_run("main", recs[0]["run_id"])
    with hidden(w):
        out = go(w, "main", "--status", rc=0)
        assert " unknown " in out and "EC2 doesn't list it" in out and " lost " not in out
        assert "7 of 8 launched runs have no final rc" in go(w, "main", "--collect", rc=1)
    assert iid not in L.read_state("instance_hours.json", dict) and L.status_copies("main") == {}
    w.now += timedelta(hours=16)
    assert "18.00 h, so far" in go(w, "main", "--status", rc=0)
    assert L.read_state("instance_hours.json", dict)[iid] == {"hours": 18.0, "final": False}
    with hidden(w):                                # it's past its worst hours: now a missing one is gone
        w.now += timedelta(hours=7)
        assert "24.75 h, final (bound)" in go(w, "main", "--status", rc=0)


def test_a_missing_instance_whose_runs_all_have_an_rc_is_over(w):
    submit(w, "trial")
    recs = records(w)
    iid = recs[0]["instance_id"]
    for r in recs[:3]:
        w.write_run("trial", r["run_id"])
    w.now += timedelta(hours=5)
    with hidden(w):
        assert "EC2 doesn't list it" in go(w, "trial", "--status", rc=0)
        w.write_run("trial", recs[3]["run_id"])
        assert "5.00 h, final (bound)" in go(w, "trial", "--status", rc=0)
        assert "4 finished" in go(w, "trial", "--collect", rc=0)
    # EC2 lists it after all, still going down: the bound goes, and the end time counts once there is one
    w.now += timedelta(hours=0.5)
    out = go(w, "trial", "--status", rc=0)
    assert "NOTE: EC2 shows %s again" % iid in out and "5.50 h, so far" in out
    w.end(iid, 5.2)
    assert "5.20 h, final (end)" in go(w, "trial", "--status", rc=0)
    assert L.read_state("instance_hours_source.json", dict)[iid] == {"source": "end", "hours": 5.2}
    with hidden(w):                                # an end time is never given up again
        assert "5.20 h, final (end)" in go(w, "trial", "--status", rc=0)


def test_a_final_hour_from_an_end_time_is_never_measured_again(w):
    run_trial(w)
    iid = records(w)[0]["instance_id"]
    w.instance(iid)["State"]["Name"] = "running"
    assert "NOTE" not in go(w, "trial", "--status", rc=0)
    assert L.read_state("instance_hours.json", dict)[iid] == {"hours": 5.0, "final": True}


@pytest.mark.parametrize("stage", ["trial", "main"])
def test_collect_replaces_a_lost_copy_once_s3_holds_more(w, stage):
    if stage == "main":
        ready_main(w)
    submit(w, stage, *(["--max-instances", "1"] if stage == "main" else []))
    recs = records(w, stage)
    w.now += timedelta(hours=9)
    for i, r in enumerate(recs):
        w.write_run(stage, r["run_id"], rc=0 if i else None, files=i > 0)
    w.end(recs[0]["instance_id"], 9.0)
    run = recs[0]["run_id"]
    go(w, stage, "--collect", rc=0)
    assert L.status_copies(stage)[run]["rc"] == "lost"
    before = tree()
    assert "%d finished" % (len(recs) - 1) in go(w, stage, "--collect", rc=0) and tree() == before
    w.write_run(stage, run)                        # what the instance uploaded shows up after all
    out = go(w, stage, "--collect", rc=0)
    assert "NOTE: %s was collected with rc lost" % run in out and "%d finished" % len(recs) in out
    st = L.status_copies(stage)[run]
    assert L.finished(st) and (L.RUNS_DIR / stage / (run + ".json")).read_bytes() == w.s3[
        "e1/j5/%s/%s/result.json" % (stage, run)]
    listed = L.read_manifest((L.RUNS_DIR / stage / "MANIFEST.sha256").read_bytes())
    assert all(sha((L.RUNS_DIR / stage / n).read_bytes()) == h for n, h in listed.items())
    assert out.count("collected before") == len(recs) - 1
    assert go(w, stage, "--collect", rc=0).count("collected before") == len(recs)


def test_a_relaunched_run_that_turns_up_finished_goes_to_the_author(w):
    ready_relaunch(w)
    run = next(i for i, st in L.status_copies("main").items() if st["rc"] == "stalled")
    tamper_status(run, rc="lost")
    f = L.RUNS_DIR / "main" / "MANIFEST.sha256"
    listed = L.read_manifest(f.read_bytes())
    listed["status/%s.json" % run] = sha((L.RUNS_DIR / "main" / "status" / (run + ".json")).read_bytes())
    f.write_bytes("".join("%s  %s\n" % (h, n) for n, h in listed.items()).encode())
    w.s3["e1/j5/main/%s/status.json" % run] = json.dumps(
        {"run_id": run, "step": 399, "rc": None, "ts": L.status_copies("main")[run]["ts"]}).encode()
    submit(w, "relaunch")
    assert run in {r["relaunch_of"] for r in records(w, "relaunch")}
    before = tree()
    w.write_run("main", run)
    out = go(w, "main", "--collect", rc=1)
    assert "STOP: %s was relaunched" % run in out and "Nothing was replaced: the author decides" in out
    assert tree() == before


def test_a_new_instance_ec2_cant_see_yet_isnt_gone(w):
    submit(w, "trial")
    w.ec2[REGION1] = []
    assert " unknown " in go(w, "trial", "--status", rc=0) and L.read_state("instance_hours.json", dict) == {}


def test_an_instance_past_its_worst_hours_gets_a_warning(w):
    submit(w, "trial")
    w.now += timedelta(hours=12.7)
    assert "WARNING" not in go(w, "trial", "--status", rc=0)
    w.now += timedelta(hours=0.2)
    out = go(w, "trial", "--status", rc=0)
    assert "WARNING" in out and "aws ec2 terminate-instances --region %s" % REGION1 in out


def test_collect_copies_what_the_instance_hashed(w):
    run_trial(w)
    folder, recs = L.RUNS_DIR / "trial", records(w)
    run = recs[0]["run_id"]
    want = {"%s.json" % run, "logs/%s.log" % run, "logs/%s.boot.log" % run, "logs/%s.instance.sha256" % run,
            "status/%s.json" % run}
    have = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    assert {n for n in have if run in n} == want
    listed = L.read_manifest((folder / "MANIFEST.sha256").read_bytes())
    assert set(listed) == {n for n in have if n != "MANIFEST.sha256" and not n.endswith(".boot.log")}
    assert all(sha((folder / n).read_bytes()) == h for n, h in listed.items())
    assert (folder / ("%s.json" % run)).read_bytes() == w.s3["e1/j5/trial/%s/result.json" % run]
    st = json.loads((folder / "status" / (run + ".json")).read_text())
    assert tuple(st) == L.STATUS_KEYS and st["s3_result_json"] == st["s3_job_log"] == "present"
    before = tree()
    out = go(w, "trial", "--collect", rc=0)
    assert out.count("collected before") == 4 and tree() == before
    X = pytest.importorskip("export_j5")                            # the exporter reads the same files
    ids = [r["run_id"] for r in recs]
    assert [r["run_id"] for r in X.launch_records(L.STATE_DIR, "trial")] == ids
    assert all(X.finished(x) for x in X.status_copies(folder, ids).values())
    assert X.stage_manifest(folder) == listed


def test_collect_waits_for_every_run(w):
    submit(w, "trial")
    recs = records(w)
    w.now += timedelta(hours=2)
    w.write_run("trial", recs[0]["run_id"])
    out = go(w, "trial", "--collect", rc=1)
    assert "3 of 4 launched runs have no final rc" in out and not (L.RUNS_DIR / "trial").exists()


@pytest.mark.parametrize("name", ["result.json", "job.log", "boot.log"])
def test_collect_copies_nothing_of_a_run_that_doesnt_match(w, name):
    submit(w, "trial")
    recs = records(w)
    w.now += timedelta(hours=5)
    for r in recs:
        w.write_run("trial", r["run_id"])
    w.end(recs[0]["instance_id"], 5.0)
    bad, key = recs[1]["run_id"], "e1/j5/trial/%s/%s" % (recs[1]["run_id"], name)
    good, w.s3[key] = w.s3[key], w.s3[key] + b"x"
    out = go(w, "trial", "--collect", rc=1)
    assert "NOT COPIED" in out and "REFUSED: nothing was copied for %s" % bad in out
    folder = L.RUNS_DIR / "trial"
    assert not [p for p in folder.rglob("*%s*" % bad)] and len(L.status_copies("trial")) == 3
    w.s3[key] = good
    assert "4 of 4 launched runs collected" in go(w, "trial", "--collect", rc=0)


@pytest.mark.parametrize("left", ["nothing", "a line that doesn't read"])
def test_a_run_without_a_manifest_gets_a_status_copy_alone(w, left):
    submit(w, "trial")
    recs = records(w)
    w.now += timedelta(hours=5)
    for r in recs:
        w.write_run("trial", r["run_id"])
    run = recs[1]["run_id"]
    key = "e1/j5/trial/%s/MANIFEST.sha256" % run
    good = w.s3.pop(key)
    if left != "nothing":
        w.s3[key] = good + b"x"
    out = go(w, "trial", "--collect", rc=1)
    assert "there's no manifest that reads yet, and its instance is still up" in out and "NOT COPIED" in out
    assert run not in L.status_copies("trial")
    w.end(recs[0]["instance_id"], 5.0)
    out = go(w, "trial", "--collect", rc=0)
    assert "result.json in S3 but unchecked" in out and "3 finished" in out
    st = L.status_copies("trial")[run]
    assert (st["rc"], st["s3_result_json"], st["s3_job_log"]) == (0, "unverified", "present")
    folder = L.RUNS_DIR / "trial"
    assert [p.name for p in folder.rglob("*%s*" % run)] == [run + ".json"] and not (folder / (run + ".json")).exists()
    w.fail["s3 cp"] = 1                            # a download that fails isn't a missing manifest
    w.s3[key] = good
    assert go(w, "trial", "--collect", rc=1).startswith("STOPPED: the status files")
    w.fail = {}
    out = go(w, "trial", "--collect", rc=0)
    assert "NOTE: %s was collected with rc 0 and result unverified" % run in out and "4 finished" in out


def test_collect_names_what_is_missing_and_an_ambiguous_run(w):
    submit(w, "trial")
    recs = records(w)
    w.now += timedelta(hours=5)
    for i, r in enumerate(recs):
        w.write_run("trial", r["run_id"], result=i != 0, files=i != 3, rc="stalled" if i == 3 else 0)
    del w.s3["e1/j5/trial/%s/result.json" % recs[1]["run_id"]]           # hashed by the instance, but not in S3
    w.end(recs[0]["instance_id"], 5.0)
    out = go(w, "trial", "--collect", rc=0)
    assert out.count("STOP: ") == 2 and out.count("result.json missing") == 3 and "1 finished" in out
    st = L.status_copies("trial")
    assert [st[r["run_id"]]["s3_result_json"] for r in recs] == ["absent", "unverified", "present", "absent"]
    assert st[recs[3]["run_id"]]["s3_job_log"] == "absent"


def test_collect_never_replaces_a_listed_file(w):
    run_trial(w)
    run = records(w)[0]["run_id"]
    log = L.RUNS_DIR / "trial" / "logs" / (run + ".log")
    kept = log.read_bytes()
    log.unlink()
    assert "0 of" not in go(w, "trial", "--collect", rc=0) and log.read_bytes() == kept, "a lost file comes back"
    log.unlink()
    w.write_run("trial", run, step=398)                                  # S3 holds something else now
    assert "was collected before with other bytes" in go(w, "trial", "--collect", rc=1) and not log.exists()


def test_collect_refuses_a_lock_an_open_folder_and_no_runs(w):
    assert "no launched run" in go(w, "trial", "--collect", rc=1)
    w.ignored = False
    assert "[22]" in go(w, "trial", "--collect", rc=1)
    w.ignored = True
    L.write_synced(L.STATE_DIR / "launch.lock", b"")
    assert "[23]" in go(w, "trial", "--collect", rc=1)


@pytest.mark.parametrize("name,data", [("launches.json", b"[1]"), ("launches.json", b"{"), ("submits.json", b"{}"),
                                       ("instance_hours.json", b'{"i": 3}')])
def test_a_state_file_that_doesnt_read_stops_everything(w, name, data):
    run_trial(w)
    (L.STATE_DIR / name).write_bytes(data)
    assert "REFUSED: runs/j5/train_state/%s doesn't read" % name in submit(w, "trial", rc=1)


# ------------------------------------------------------------------------------------------
# what stays closed
def test_no_planted_digit_comes_out(w):
    """go() checks every printed line. Here: every file but the results and the job logs is free of the digits too."""
    ready_relaunch(w)
    submit(w, "relaunch")
    first, second = records(w, "relaunch")
    w.now += timedelta(hours=2)
    w.write_run("relaunch", first["run_id"])
    w.write_run("relaunch", second["run_id"], rc=1)
    for r in (first, second):
        w.end(r["instance_id"], 1.5)
    go(w, "relaunch", "--collect", rc=0)
    held = {n for n, b in tree().items() if TELLTALE.encode() in b}
    held.remove("pinned/predictions.json")                      # the author's own file, put there before the launch
    assert held and all(re.fullmatch(r"(trial|main|relaunch)/(j5\w+\.json|logs/j5\w+\.log)", n) for n in held)


@pytest.mark.parametrize("mode", ["--status", "--collect"])
def test_a_foreign_error_shows_its_type_alone(w, mode):
    submit(w, "trial")
    w.fail["ec2 describe-instances"] = ValueError("the score was 0." + TELLTALE)
    assert go(w, "trial", mode, rc=1).strip() == "FAILED: ValueError"
    w.fail = {"s3 cp": ZeroDivisionError("0." + TELLTALE)}
    assert go(w, "trial", mode, rc=1).strip() == "FAILED: ZeroDivisionError"


def test_a_status_file_with_more_in_it_gives_four_fields():
    ok = {"run_id": "a", "step": 3, "rc": None, "ts": "2027-01-01T00:00:00Z", "judge": 0.73}
    assert L.parse_status(json.dumps(ok).encode(), "a") == {k: ok[k] for k in ("run_id", "step", "rc", "ts")}
    for bad in ({"run_id": "b"}, {"step": 0.73}, {"rc": 0.73}, {"rc": "0.73"}, {"rc": "lost"}, {"rc": True},
                {"ts": "0.73"}):
        assert L.parse_status(json.dumps(dict(ok, **bad)).encode(), "a") is None, bad
    assert L.parse_status(b"[]", "a") is None and L.parse_status(b"\xff", "a") is None


def seal_problems(text):
    """What in a launcher's text could print a score: the wrong modules, a print outside say(), or a handler that uses
    an exception that isn't the folder's own for more than its type."""
    own, out, code = {"Refused", "AwsError", "R.BadRuns", "J.BadJob", "SystemExit"}, [], ast.parse(text)
    for n in ast.walk(code):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in n.names] + [getattr(n, "module", None) or ""]
            out += ["imports %s" % x for x in names if x.split(".")[0] in ("traceback", "logging", "pdb")]
        if isinstance(n, ast.Call) and ast.unparse(n.func) in ("breakpoint", "sys.exc_info"):
            out.append("calls %s" % ast.unparse(n.func))
        if isinstance(n, ast.ExceptHandler) and n.name:
            kinds = [ast.unparse(x) for x in (n.type.elts if isinstance(n.type, ast.Tuple) else [n.type])]
            if set(kinds) <= own:
                continue
            fine = set()
            for m in ast.walk(n):
                if isinstance(m, ast.Call) and ast.unparse(m.func) in ("type", "isinstance"):
                    fine |= {id(x) for x in ast.walk(m)}
                if isinstance(m, ast.IfExp) and ast.unparse(m.test) == "isinstance(%s, (Refused, AwsError))" % n.name:
                    fine |= {id(x) for x in ast.walk(m)}
            out += ["line %d uses %s" % (x.lineno, n.name) for x in ast.walk(n)
                    if isinstance(x, ast.Name) and x.id == n.name and id(x) not in fine]
    prints = [n for n in ast.walk(code) if isinstance(n, ast.Name) and n.id == "print"]
    say = [f for f in code.body if isinstance(f, ast.FunctionDef) and f.name == "say"]
    inside = {id(n) for f in say for n in ast.walk(f)}
    return out + ["line %d prints past redact()" % n.lineno for n in prints if id(n) not in inside]


def test_the_launcher_cant_print_a_foreign_error():
    assert seal_problems(Path(L.__file__).read_text(encoding="ascii")) == []
    for bad in ("import traceback", "from logging import info", "print(1)", "breakpoint()",
                "try:\n    x\nexcept Exception as err:\n    say(err)",
                "try:\n    x\nexcept ValueError as err:\n    say(str(err))"):
        assert seal_problems(bad), bad


@pytest.mark.parametrize("call", [lambda: L.aws(REGION1, "ec2", "run-instances"), L.check_caller])
def test_an_error_is_redacted_before_it_is_cut(w, call):
    """Wherever the cut falls in a name, nothing of the name is left."""
    who = "arn:aws:iam::%s:user/some-person" % L.ACCOUNT
    L._CALLER["kind"] = None if call is L.check_caller else "iam"
    for n in range(200, 660):
        text = "An error occurred (UnauthorizedOperation): %s is not authorized. %s" % (who, "x" * n)
        w.fail = {"ec2 run-instances": (254, None, text), "sts get-caller-identity": (254, None, text)}
        with pytest.raises((L.AwsError, L.Refused)) as e:
            call()
        got = str(e.value)
        assert "person" not in got and "user/" not in got and L.ACCOUNT[-4:] not in got and got.endswith("x" * 200), n


def test_every_line_is_redacted():
    account, home = L.ACCOUNT, str(Path.home())
    text = "x %s %s arn:aws:iam::%s:role/y %s %s" % (L.BUCKET, account, account, home, "AKIA" + "A" * 16)
    got = L.redact(text)
    assert got == "x <bucket> <acct> <arn> <home> <keyid>"
    assert str(L.AwsError("denied for arn:aws:iam::%s:root" % account)) == "denied for <arn>"


# ------------------------------------------------------------------------------------------
# receipts and drafts
def test_receipts():
    d = "ab" * 32
    good, raw = receipt(d), bytes.fromhex(d)
    assert L.ots_problem(good, raw) is None and L.ots_problem(receipt(d, "Bitcoin"), raw, True) is None
    assert "no Bitcoin" in L.ots_problem(good, raw, True)
    assert "another file digest" in L.ots_problem(good, bytes(32))
    for bad in (b"", good[:65], good[:-1], good + b"x", good[:65] + b"\x77" + good[66:]):
        assert L.ots_problem(bad, raw)


def test_what_counts_as_a_draft():
    for text in ("DRAFT, today", "# A plan (DRAFT 2)", "> **DRAFT**", "It is Not frozen yet",
                 "| a | filled at freeze |"):
        assert L.draft_problem("# T\n\n" + text + "\n", "x"), text
    assert L.draft_problem("# T\n\nThe DRAFT word inside a sentence.\n", "x") is None


# ------------------------------------------------------------------------------------------
# the user data, under bash with stand-ins
def find_bash():
    spots = [Path(os.environ.get("ProgramFiles", "")) / "Git" / "bin" / "bash.exe"] if os.name == "nt" else [
        Path(shutil.which("bash") or "/bin/bash")]
    return next((str(p) for p in spots if p.is_file()), None)


BASH = find_bash()
needs_bash = pytest.mark.skipif(BASH is None, reason="no bash here")
TOOLS = {
    "aws": '''#!/bin/bash
[ "$1 $2" = "s3 cp" ] || exit 9
at() { case "$1" in s3://*) echo "$FAKE_S3/${1#s3://*/}";; *) echo "$1";; esac; }
S="$(at "$3")"; D="$(at "$4")"
echo "$4" >> "$FAKE_LOG/aws"
case "$4" in ${FAIL_FOR:-none})
  N=$(cat "$FAKE_LOG/fails" 2>/dev/null || echo 0)
  [ "$N" -lt "$FAIL_N" ] && { echo $((N + 1)) > "$FAKE_LOG/fails"; exit 1; };;
esac
[ -f "$S" ] || exit 1
mkdir -p "$(dirname "$D")" && cp "$S" "$D"
''',
    "shutdown": '''#!/bin/bash
echo "$*" >> "$FAKE_LOG/shutdown"
case "$*" in ${NO_SHUTDOWN:-none}) exit 1;; esac
''',
    "poweroff": '#!/bin/bash\necho poweroff >> "$FAKE_LOG/shutdown"\n',
    "nvidia-smi": '#!/bin/bash\necho "$PPID" > "$FAKE_LOG/pid"\necho a made-up GPU\n',
    "apt-get": "#!/bin/bash\nexit 1\n",
    "python3": '''#!/bin/bash
case "$1 $2" in
  "- "*) exec "$REAL_PYTHON" -E -S "$@";;
  "-m pip") exit "${PIP_RC:-0}";;
  "-m uv") [ "$3" = run ] && { echo "$*" >> "$FAKE_LOG/uv"; exec bash ./job.py; }; echo "uv made up"; exit 0;;
esac
exit 9
'''}
OK_JOB = 'echo working; echo "{\\"x\\": 0.%s}" > "$RES_PATH"; exit 0\n' % TELLTALE


def bash_path(p):
    p = Path(p).as_posix()
    return "/%s%s" % (p[0].lower(), p[2:]) if os.name == "nt" else p


def run_userdata(tmp_path, jobs, sums=None, env=None, **over):
    """The user data for jobs ({run id: its job.py, a bash script here, or None}) -> the fake bucket and the logs."""
    s3, logs, bin_, work = (tmp_path / n for n in ("s3", "log", "bin", "work"))
    for d in (s3, logs, bin_):
        d.mkdir()
    for n, text in TOOLS.items():
        (bin_ / n).write_bytes(text.encode())
        (bin_ / n).chmod(0o755)
    base, runs = s3 / "e1" / "j5" / "trial", []
    for rid, job in jobs.items():
        (base / rid).mkdir(parents=True)
        (base / rid / "job.py.lock").write_bytes(LOCK)
        if job is not None:
            (base / rid / "job.py").write_bytes(job.encode())
        runs.append((rid, (sums or {}).get(rid) or sha((job or "").encode())))
    res = tmp_path / "result.json"
    ud = L.render("trial", runs, sha(LOCK), **dict({
        "__WORKDIR__": bash_path(work), "__RESULT_PATH__": bash_path(res), "__RETRY_S__": 0, "__TICK_S__": "0.2",
        "__STALL_S__": 60, "__PER_BOOT__": bash_path(tmp_path / "boot" / "stop.sh"), "__FINAL_WAITS__":
        "0 0 0 0 0"}, **over))
    script = tmp_path / "ud.sh"
    script.write_bytes(('export PATH="' + bash_path(bin_) + ':/usr/bin:/bin:$PATH"\n').encode() + ud.encode())
    GUARD["allow"] = BASH
    subprocess.run([BASH, script.as_posix()], executable=BASH, timeout=300, cwd=str(tmp_path), check=False,
                   stdin=subprocess.DEVNULL, capture_output=True, env=dict(
                       os.environ, FAKE_S3=bash_path(s3), FAKE_LOG=bash_path(logs), RES_PATH=bash_path(res),
                       REAL_PYTHON=Path(sys.executable).as_posix(), **(env or {})))
    GUARD["allow"] = None
    return base, logs, tmp_path


def ended(base, rid, rc):
    """The run's final status, its start and end lines, and its manifest all hold together."""
    st = L.parse_status((base / rid / "status.json").read_bytes(), rid)
    assert st is not None and st["rc"] == rc and st["ts"], (rid, st)
    boot = (base / rid / "boot.log").read_text()
    assert len(re.findall(r"(?m)^%s: end rc=%s \d{4}-[0-9T:-]{14}Z$" % (rid, rc), boot)) == 1
    assert len(re.findall(r"(?m)^%s: end " % rid, boot)) == 1
    listed = L.read_manifest((base / rid / "MANIFEST.sha256").read_bytes())
    have = {n for n in ("result.json", "job.log", "boot.log") if (base / rid / n).is_file()}
    assert set(listed) == have and all(sha((base / rid / n).read_bytes()) == h for n, h in listed.items())
    assert TELLTALE not in boot
    return st, have, len(re.findall(r"(?m)^%s: start \d{4}-[0-9T:-]{14}Z$" % rid, boot))


@needs_bash
def test_userdata_runs_each_job_and_ends_itself(tmp_path):
    step = 'echo "{\\"run_id\\": \\"b\\", \\"step\\": 41, \\"rc\\": null, \\"ts\\": \\"x\\"}" > "$E1B_STATUS_PATH"\n'
    jobs = {"a": OK_JOB, "b": step + "exit 3\n", "c": OK_JOB, "d": None, "e": OK_JOB}
    base, logs, top = run_userdata(tmp_path, jobs, sums={"c": "0" * 64})
    down = (logs / "shutdown").read_text().split("\n")
    assert down[0] == "-h +%d" % (5 * 180 + 30) and down[1:] == ["-h now", ""], "the timer first, the power-off last"
    assert ended(base, "a", 0)[1:] == ({"result.json", "job.log", "boot.log"}, 1)
    st, have, starts = ended(base, "b", 3)
    assert st["step"] == 41 and have == {"job.log", "boot.log"} and starts == 1, "a's result isn't b's"
    assert ended(base, "c", "bad-job")[1:] == ({"boot.log"}, 0)
    assert ended(base, "d", "no-job")[1:] == ({"boot.log"}, 0)
    assert ended(base, "e", 0)[1:] == ({"result.json", "job.log", "boot.log"}, 1)
    assert (logs / "uv").read_text().split("\n")[0] == "-m " + " ".join(J.RUN_ARGS)
    assert (logs / "aws").read_text().strip().split("\n")[-1].endswith("/e/status.json"), "the final status goes last"
    assert (top / "boot" / "stop.sh").read_bytes() == b"#!/bin/sh\nshutdown -h now\n"


@needs_bash
@pytest.mark.parametrize("fails,want", [("-h +*", ["-h +210", "-h now"]),
                                        ("-h *", ["-h +210", "-h now", "poweroff"])])
def test_userdata_without_its_timer_powers_off_and_uploads_nothing(tmp_path, fails, want):
    """The watch reads a status.json as the sign that the machine has its shutdown timer. So one without a timer must
    not send any, and it goes down at once instead of running with no backstop."""
    base, logs, top = run_userdata(tmp_path, {"a": OK_JOB}, env={"NO_SHUTDOWN": fails})
    assert (logs / "shutdown").read_text().split() == " ".join(want).split()
    assert not (logs / "aws").exists() and not (logs / "uv").exists() and not (top / "boot").exists()
    assert not (base / "a" / "status.json").exists()


def uploads(logs, rid):
    """What the instance tried to upload for a run, in order."""
    lines = (logs / "aws").read_text().split("\n")
    return [x.rsplit("/", 1)[1] for x in lines if x.startswith("s3://") and "/%s/" % rid in x]


@needs_bash
@pytest.mark.parametrize("name,fails", [("result.json", 3), ("result.json", 7), ("MANIFEST.sha256", 3),
                                        ("status.json", 5)])
def test_userdata_tries_a_failed_upload_again(tmp_path, name, fails):
    """3 failures: b's end sends a's file. 7: b's end fails too, and the exit sends it. Nothing of a is lost, and its
    final status comes after the rest."""
    jobs = {"a": OK_JOB, "b": OK_JOB}
    base, logs, _ = run_userdata(tmp_path, jobs, env={"FAIL_FOR": "*/a/%s" % name, "FAIL_N": str(fails)})
    for rid in jobs:
        assert ended(base, rid, 0)[1:] == ({"result.json", "job.log", "boot.log"}, 1)
    assert int((logs / "fails").read_text()) == fails
    got = uploads(logs, "a")
    assert got[-1] == "status.json" and got.count("result.json") == (fails + 1 if name == "result.json" else 1)
    assert (logs / "shutdown").read_text().endswith("-h now\n")


@needs_bash
def test_userdata_gives_up_on_a_file_only_at_the_very_end(tmp_path):
    """a's result never gets up. Its status still says rc 0, so the launcher leaves the run to the author."""
    base, logs, _ = run_userdata(tmp_path, {"a": OK_JOB, "b": OK_JOB}, env={"FAIL_FOR": "*/a/result.json", "FAIL_N":
                                                                            "999"})
    assert ended(base, "b", 0)[2] == 1 and not (base / "a" / "result.json").exists()
    assert L.parse_status((base / "a" / "status.json").read_bytes(), "a")["rc"] == 0
    assert "result.json" in L.read_manifest((base / "a" / "MANIFEST.sha256").read_bytes())
    got = uploads(logs, "a")
    assert got.count("result.json") == 3 * (2 + 6 + 1), "each run's end, the six rounds and the last try"
    assert got[-4:] == ["job.log", "boot.log", "MANIFEST.sha256", "status.json"]
    assert (logs / "shutdown").read_text().split("\n")[1:] == ["-h now", ""]


def test_the_exits_waits_fit_in_the_shutdown_timers_pad():
    assert sum(L.FINAL_WAITS_S) == 15 * 60 < L.BACKSTOP_PAD_MIN * 60
    assert "for S in 0 30 60 120 240 450; do" in L.render("trial", [("a", "b")], "c")


@needs_bash
def test_userdata_stops_a_stalled_job_and_goes_on(tmp_path):
    """10 s here and 9 s in the next test: job b has to end within that, and a busy computer can take over a second to
    start its shell."""
    base, logs, _ = run_userdata(tmp_path, {"a": "sleep 60\n", "b": OK_JOB}, __STALL_S__=10)
    assert ended(base, "a", "stalled")[2] == 1 and ended(base, "b", 0)[2] == 1
    assert (logs / "shutdown").read_text().endswith("-h now\n")


@needs_bash
def test_userdata_stops_a_job_at_its_timer(tmp_path):
    base, _, _ = run_userdata(tmp_path, {"a": "sleep 60\n", "b": OK_JOB}, __PER_RUN_MIN__="0.15")
    assert ended(base, "a", 124)[2] == 1 and ended(base, "b", 0)[2] == 1


@needs_bash
def test_userdata_without_uv_marks_every_run(tmp_path):
    base, logs, _ = run_userdata(tmp_path, {"a": OK_JOB, "b": OK_JOB}, env={"PIP_RC": "1"})
    for rid in ("a", "b"):
        assert ended(base, rid, "boot-failed")[1:] == ({"boot.log"}, 0)
    assert (logs / "shutdown").read_text().endswith("-h now\n") and not (logs / "uv").exists()


@needs_bash
def test_userdata_on_a_signal_gives_every_run_an_rc(tmp_path):
    kill = 'echo "{}" > "$RES_PATH"\nkill -TERM "$(cat "$FAKE_LOG/pid")"\nsleep 60\n'
    base, logs, _ = run_userdata(tmp_path, {"a": OK_JOB, "b": kill, "c": OK_JOB})
    assert ended(base, "a", 0)[2] == 1
    assert ended(base, "b", "interrupted")[1:] == ({"job.log", "boot.log"}, 1), "a cut-off job's result stays out"
    assert ended(base, "c", "not-run")[1:] == ({"boot.log"}, 0)
    assert (logs / "shutdown").read_text().endswith("-h now\n")


def test_render_refuses_what_it_cant_fill():
    runs = [("j5_judgegate_" + "x" * 40 + "_s16%02d" % i, "a" * 64) for i in range(8)]
    ud = L.render("main", runs, "b" * 64)
    assert "shutdown -h +1470" in ud and len(ud.encode()) < 16384 and not re.search(r"__[A-Z]", ud)
    for args, over in ((("main", [], "b"), {}), (("main", runs, "b"), {"__OTHER__": 1}),
                       (("main", runs, "__LEFT__"), {}), (("main", runs * 20, "b"), {})):
        with pytest.raises(L.Refused):
            L.render(*args, **over)


# ------------------------------------------------------------------------------------------
# the files themselves
MINE = [LANE / n for n in ("launch_j5_train.py", "pins.json", "approvals.json", "tests/test_launch_j5_train.py")]
MINE.append(PLAN)
BANNED = [x[::-1] for x in ("RLMT", "SPIrueN", "RLCI", "LMCI", "varaa", "hahS", "lanruoj", "ecnerefnoc", "/sresu/",
                            "/emoh/", "sresU\\:C")]
PATTERNS = [re.compile(r"\b[A-Za-z]:[\\/]\w"), re.compile(r"~[\\/]"), re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
            re.compile(r"\b\d{12}\b"), re.compile(r"(?<![\w/])pape[r]/")]


@pytest.mark.parametrize("path", MINE, ids=lambda p: p.name)
def test_public_file_rules(path):
    data = path.read_bytes()
    text = data.decode("ascii")
    assert b"\r" not in data and b"\t" not in data and text.endswith("\n") and not text.endswith("\n\n")
    for i, ln in enumerate(text.split("\n"), 1):
        whole = path.name == "approvals.json" and ln.startswith('  "question": "')     # a question is quoted whole
        assert (len(ln) <= 118 or whole) and ln == ln.rstrip(), i
    low = text.lower()
    assert not [x for x in BANNED if x.lower() in low] and not [p.pattern for p in PATTERNS if p.search(text)]
    assert L.BUCKET not in text and L.ACCOUNT not in text
    if path.suffix != ".json":
        assert ("DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read "
                "the final text and can veto it.") in " ".join(text.split())


def test_the_plan_is_final_but_for_the_freeze_fields():
    text = PLAN.read_text(encoding="ascii")
    paras = text.split("\n\n")
    if PLAN.name == "PRESPEC_DRAFT.md":
        assert text.startswith("# ") and paras[1].startswith("DRAFT, 2026-12-22.")
        assert paras[2].startswith("DELEGATED")
        assert set(L.code_table(text).values()) == {"filled at freeze"} and L.draft_problem(text, "x")
        tables = "".join(L.section(text, n) for n in ("2.10", "2.11"))
        assert text.count("| filled at freeze |") == tables.count("| filled at freeze |") == len(L.MUST_BIND) + 11
        paras.pop(1)
    body = "\n\n".join(paras)
    assert "DRAFT" not in body and not re.search(r"\b(TBD|TODO|to be decided|proposed)\b|not frozen", body, re.I)
    assert set(L.code_table(text)) == set(L.MUST_BIND)
    heads = re.findall(r"(?m)^##+ .*$", text)
    assert heads == ["## 1. What runs", "## 2. The job", "### 2.10 Code", "### 2.11 Freeze record", "## 3. Records",
                     "## 4. Timers and costs", "## 5. The launcher", "## 6. What stays closed", "## 7. Approvals",
                     "## 8. Limits"]
    assert L.draft_problem(frozen_plan({n: "0" * 64 for n in L.MUST_BIND}).decode(), "x") is None


def test_the_plans_figures_are_the_codes():
    text = PLAN.read_text(encoding="ascii")
    sizes = {"trial": (1, 4), **{"main, %d tasks" % n: (n, 8) for n in SIZES}, "one relaunch": (1, 1),
             "16 relaunches": (16, 1)}
    four, by_n = L.section(text, "4").split("By the number of tasks")
    rows = {r["launch"]: r for r in L.table(four)}
    assert set(rows) == set(sizes)
    for name, (k, runs) in sizes.items():
        exp, high, worst = (x.split(" (")[0] for x in L.cost_line(k, runs))
        assert (rows[name]["expected"], rows[name]["high"], rows[name]["at most"]) == (exp, high, worst), name
    seven = {r["stage"]: r for r in L.table(L.section(text, "7"))}
    a = json.loads((LANE / "approvals.json").read_text(encoding="ascii"))
    assert seven["trial"]["ceiling"] == "12.75 h, USD 24.00" and seven["trial"]["words"] == a["trial"]["words"]
    n = tasks_pinned()                              # the draft's row is for 20, and the freeze writes it for N
    for stage, name, runs, usd in (("main", "main, %d tasks" % n, 8 * n, L.main_floor_usd(n)),
                                   ("relaunch", "16 relaunches", 16, 16 * L.RELAUNCH_USD)):
        # the least ceiling a cell may name: section 4's hours, and its cost rounded up to the cent, never down
        ceiling = "%s, USD %.2f" % (rows[name]["at most"].split(",")[0], usd)
        assert (seven[stage]["expected"], seven[stage]["ceiling"]) == (rows[name]["expected"], ceiling)
        assert seven[stage]["runs"] == str(runs) and seven[stage]["words"] == "no yes"
    flat = " ".join(text.split())
    record = {r["what"]: r["value"] for r in L.table(L.section(text, "2.11"))}
    assert record["the number of tasks"] == ("filled at freeze" if PLAN.name == "PRESPEC_DRAFT.md" else str(n))
    assert "S3 is left out of it. At 20 tasks it's USD 1,041.80, 20 cents under the USD 1,042 in section 7." in flat
    assert round(1042 - L.stage6_worst_usd(20), 2) == 0.20
    assert [tuple(r.values()) for r in L.table(by_n)] == [
        (str(n), str(8 * n), str(n), "%.2f" % L.main_floor_usd(n), "%.2f" % L.stage6_worst_usd(n)) for n in SIZES]
    assert "104 runs with 13 tasks" in flat and "at least USD 7.04 a run, so USD 112.64 for 16" in flat


def test_the_plan_and_the_readme_say_that_a_second_batch_was_screened():
    """The plan quotes J5's rule, and both files say what the author decided, for each number of tasks from 10 up. The
    way without a second batch stays closed."""
    plan, readme = (" ".join((LANE / n).read_text(encoding="ascii").split()) for n in (PLAN.name, "README.md"))
    assert ("If fewer than 20 of the 48 are eligible, FR asks for the second batch. If the author declines, or 20 "
            "still aren't reached, J5 runs with the number it has and says which. Under 10 it stops before stage 2 "
            "and goes back to the author.") in plan
    for text in (plan, readme):
        for need in ("**Two batches.**", "yes to a second batch of 24", "second_batch", "second_batch_declined",
                     '"yes, run J5 with those if 18 or 19 pass"', '"Yes, run it"', "There's no third", "2026-12-22",
                     "no pin can change after a launch"):
            assert need in text, need
    assert "second_batch_declined stays empty" in plan and J.POOL_B2_PATH in readme


def test_the_plan_says_what_the_second_review_asked():
    """Fact 5's reading, the one pin that can change, what the role reaches, and that a bound is the normal case."""
    plan, readme = (" ".join((LANE / n).read_text(encoding="ascii").split()) for n in (PLAN.name, "README.md"))
    for need in ("Fact 5 (the baseline learns the task) rests on a reading as well. It's recorded from the trial's "
                 "report alone", "no solve rate, reward or judge score is read for it",
                 "no pin can change after a launch (the trial report's is the one exception, and check 15 reads it "
                 "again each time)", "none but the trial report's changed since a launch",
                 "the role reaches the runs' prefix and nothing in S3 outside e1/",
                 "the time from launch to the first look that shows the instance down, which can only overstate them",
                 "A bound is the normal case for an instance that shuts itself down", "about 0.03 h a run"):
        assert need in plan, need
    assert "own end time, and both twins" not in plan and round(8 / 60 / 4, 2) == 0.03
    if PLAN.name == "PRESPEC.md":                   # after the freeze the README points at the plan, not at a draft
        assert "draft" not in readme.lower() and "PRESPEC.md's section 1" in readme


def test_the_plan_and_the_readme_say_who_decides_on_a_trial_over_its_limit():
    plan, readme = (" ".join((LANE / n).read_text(encoding="ascii").split()) for n in (PLAN.name, "README.md"))
    for need in ("If not, nothing more launches until the author decides.", "over 1.509 hours and at most 3",
                 "The report then says no go for those runs and for nothing else",
                 "**Frozen again on 2026-12-23, after the trial and before any main run.**",
                 "No judge score of J5's had been seen, and no reward from its training runs, in this project or in",
                 "That's a departure from the rule in section 5, not a new limit",
                 "or the author's decision covers it, as below"):
        assert need in plan, need
    assert "No option overrides" in plan and all("trial_decision" in x for x in (plan, readme))


def test_the_files_say_where_the_authors_answer_goes():
    for name in (PLAN.name, "README.md", "launch_j5_train.py", "export_j5.py"):
        assert "decisions.json" in (LANE / name).read_text(encoding="ascii"), name
    plan = " ".join(PLAN.read_text(encoding="ascii").split())
    for need in ("Nobody opens a result to make this choice", "until decisions.json holds the author's answer",
                 *("`%s`" % k for k in R.DECISION_KEYS + R.DECISIONS)):
        assert need in plan, need

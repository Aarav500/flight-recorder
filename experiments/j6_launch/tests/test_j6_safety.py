"""j6_safety.py on its own, with a made-up job, a made-up AWS and a made-up git. Cloud stands in for _proc(), the one
function that starts a process, and test_j6_launcher.py uses it too."""
import ast
import json
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import j6_registry as R
import j6_safety as S
from conftest import LANE, ROOT

T0 = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)
HEAD = "a" * 40
ROOT_ARN, USER_ARN = "arn:aws:iam::%s:root", "arn:aws:iam::%s:user/someone"


class Killed(BaseException):
    """A launcher that stops where it stands."""


class Cloud:
    """AWS and git in memory. `script` holds what the next RunInstances calls answer: a capacity code, "no id",
    "timeout", "killed" or "started, no answer" (the last three start an instance first where it says so)."""

    def __init__(self):
        self.now, self.calls, self.objects, self.instances, self.script = T0, [], {}, {}, []
        self.commits, self.head, self.ignored = {HEAD: {}}, HEAD, True
        self.arn, self.others = USER_ARN % S.ACCOUNT, []
        self.quota, self.ami, self.dry, self.fail = 768.0, "available", "DryRunOperation", {}
        self.at_run, self.requests, self.by_token = None, [], {}
        self.policy = [{"Statement": [{"Effect": "Allow", "Action": "s3:*",
                                       "Resource": "arn:aws:s3:::%s/e1/*" % S.BUCKET}]}]

    def proc(self, argv):
        name = re.split(r"[\\/]", argv[0])[-1].lower()
        if name == "git":
            return self.git(argv[argv.index("-C") + 2:])
        assert name.split(".")[0] == "aws", argv[0]
        self.calls.append(tuple(argv[1:3]))
        return self.s3(argv[2:]) if argv[1] == "s3" else self.aws(argv[1], argv[2], argv[3:])

    @staticmethod
    def answer(out="", rc=0, err=""):
        out = out if isinstance(out, (str, bytes)) else json.dumps(out)
        return SimpleNamespace(returncode=rc, stdout=out if isinstance(out, bytes) else out.encode(),
                               stderr=err.encode())

    def error(self, code):
        return self.answer(rc=254, err="An error occurred (%s) when calling the X operation: made up, %s, %s" % (
            code, ROOT_ARN % S.ACCOUNT, S.BUCKET))

    # git: rev:path blobs, HEAD, ancestry by membership, one ignore rule
    def git(self, a):
        if a[0] == "rev-parse":
            rev = self.head if a[3] == "HEAD^{commit}" else a[3][:-len("^{commit}")]
            return self.answer(rev + "\n") if rev in self.commits else self.answer(rc=1)
        if a[0] == "cat-file":
            rev, path = a[2].split(":", 1)
            b = self.commits.get(self.head if rev == "HEAD" else rev, {}).get(path)
            return self.answer(b) if b is not None else self.answer(rc=128)
        if a[0] == "ls-tree":
            return self.answer("".join(p + "\n" for p in sorted(self.commits[self.head]) if p.startswith(a[4])))
        if a[0] == "merge-base":
            return self.answer(rc=0 if a[2] in self.commits and "stray" not in self.commits[a[2]] else 1)
        assert a[0] == "check-ignore", a
        return self.answer(rc=0 if self.ignored else 1)

    def s3(self, a):
        key = lambda u: u.split("/", 3)[3]                                  # noqa: E731
        if a[0] == "ls":
            assert a[2] == "--recursive"
            rows = [k for k in sorted(self.objects) if k.startswith(key(a[1]))]
            return self.answer("".join("2026-12-23 12:00:00 %9d %s\n" % (1, k) for k in rows), 0 if rows else 1)
        if "cp" in self.fail:
            return self.error("SlowDown")
        if a[1].startswith("s3://"):
            if key(a[1]) not in self.objects:
                return self.error("404")
            Path(a[2]).write_bytes(self.objects[key(a[1])])
        else:
            self.objects[key(a[2])] = Path(a[1]).read_bytes()
        return self.answer()

    def aws(self, service, op, a):
        region = a[a.index("--region") + 1]
        if op in self.fail:
            return self.error(self.fail[op])
        if op == "get-caller-identity":
            return self.answer({"UserId": "x", "Account": re.search(r"::(\d+):", self.arn).group(1), "Arn": self.arn})
        if op == "run-instances":
            return self.run(region, a)
        if op == "describe-instances" and "--instance-ids" in a:
            i = self.instances.get(a[a.index("--instance-ids") + 1])
            if i is None or i["region"] != region or i.get("forgotten"):
                return self.error("InvalidInstanceID.NotFound")
            return self.answer({"Reservations": [{"Instances": [self.shown(i)]}]})
        if op == "describe-instances":
            f = dict(x.split(",Values=") for x in a if x.startswith("Name="))
            states = f["Name=instance-state-name"].split(",")
            tag = f.get("Name=tag:Project")
            mine = [i for i in self.instances.values() if i["region"] == region and i["state"] in states
                    and (tag is None or i["tag"] == tag)]
            rest = [] if tag else [x for x in self.others if x["region"] == region]
            return self.answer({"Reservations": [{"Instances": [self.shown(i)]} for i in mine + rest]})
        return self.answer({
            "get-service-quota": {"Quota": {"Value": self.quota}},
            "describe-images": {"Images": [{"State": self.ami}]},
            "get-instance-profile": {"InstanceProfile": {"Roles": [{"RoleName": "r"}]}},
            "list-role-policies": {"PolicyNames": ["p%d" % i for i in range(len(self.policy))]},
            "list-attached-role-policies": {"AttachedPolicies": []},
            "get-role-policy": {"PolicyDocument": self.policy[int(a[a.index("--policy-name") + 1][1:])]
                                if "--policy-name" in a else None}}[op])

    @staticmethod
    def shown(i):
        out = {"InstanceId": i["id"], "State": {"Name": i["state"]}, "LaunchTime": i["launch"].isoformat(),
               "CpuOptions": {"CoreCount": 2, "ThreadsPerCore": 2}}
        if i.get("end"):
            out["StateTransitionReason"] = "Client initiated (%s GMT)" % i["end"].strftime("%Y-%m-%d %H:%M:%S")
        return dict(out, InstanceLifecycle="spot") if i.get("spot") else out

    def run(self, region, a):
        spec = json.loads(Path(a[a.index("--cli-input-json") + 1][7:]).read_text())
        ud = Path(a[a.index("--user-data") + 1][7:]).read_bytes()
        if "--dry-run" in a:
            return self.error(self.dry)
        self.requests.append((region, spec, ud))
        if self.at_run:
            self.at_run()
        what = self.script.pop(0) if self.script else None
        if what and what[0].isupper():
            return self.error(what)
        if what in ("timeout", "killed"):
            raise subprocess.TimeoutExpired("aws", 1) if what == "timeout" else Killed()
        iid = self.by_token.setdefault(spec["ClientToken"], "i-%017x" % (len(self.instances) + 1))
        tags = {t["Key"]: t["Value"] for t in spec["TagSpecifications"][0]["Tags"]}
        self.instances.setdefault(iid, {"id": iid, "region": region, "state": "running", "launch": self.now,
                                        "tag": tags["Project"], "stage": tags["Stage"], "end": None})
        if what == "started, killed":
            raise Killed()
        if what == "started, no answer":
            raise subprocess.TimeoutExpired("aws", 1)
        return self.answer({} if what == "no id" else {"Instances": [{"InstanceId": iid}]})

    def end(self, iid, hours):
        i = self.instances[iid]
        i.update(state="terminated", end=i["launch"] + timedelta(hours=hours))


def plug(monkeypatch, cloud):
    """Every process, the clock and the waits are the cloud's."""
    monkeypatch.setattr(S, "_proc", cloud.proc)
    monkeypatch.setattr(S, "_now", lambda: cloud.now)
    monkeypatch.setattr(S, "_sleep", lambda s: None)
    monkeypatch.setattr(S, "_aws_exe", lambda: "aws")
    monkeypatch.setattr(S, "_CALLER", {"checked": None, "allow_root": False})
    return cloud


@pytest.fixture
def cloud(monkeypatch):
    return plug(monkeypatch, Cloud())


@pytest.fixture
def lane(tmp_path):
    """Another job than J6a, with USD 5."""
    return S.Lane("the scoring", "a/launcher.py", tmp_path / "state", "runs/x", "e1/x", "made-up", ("score",), 5.0,
                  1.877111, 1.0, 18, "a/approvals.json")


def record(rid, minutes=60, **over):
    return dict({"run_id": rid, "stage": "score", "attempt": 1, "timer_min": minutes, "s3_key": "e1/x/" + rid,
                 "instance_id": None, "region": None, "ami": None, "submitted_utc": None, "submit_sha256": None},
                **over)


def batch(tmp_path, *rids, minutes=60):
    up = tmp_path / "job.py"
    up.write_bytes(b"x\n")
    recs = tuple(record(r, minutes) for r in rids)
    return S.Batch("score", recs, tuple((up, r["s3_key"] + "/job.py") for r in recs), "#!/bin/bash\n")


def go(lane, batches, told=None, **kw):
    recs = S.read_state(lane, "launches.json", list)
    info, hours = S.survey(lane, recs)
    n = 1 + len(S.read_state(lane, "submits.json", list))
    entry = {"kind": "submit", "stage": "score", "n": n, "utc": S._utc(),
             "batches": [[r["run_id"] for r in b.records] for b in batches]}
    with S.held_lock(lane):
        return S.submit(lane, entry, batches, hours, info, lambda *a: (told if told is not None else []).append(a),
                        **kw)


def state(lane, name="launches.json"):
    return S.read_state(lane, name, list)


# ------------------------------------------------------------------------------------------
# where the code came from
def functions(path):
    """{name: (syntax tree, the comment above it)}"""
    lines = path.read_text(encoding="utf-8").split("\n")
    out = {}
    for n in ast.parse("\n".join(lines)).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            i = min([n.lineno] + [d.lineno for d in n.decorator_list]) - 2
            out[n.name] = (ast.dump(n), lines[i])
    return out


def test_each_function_says_where_it_came_from():
    base = functions(ROOT / "experiments" / "fr1b_benign_degrade" / "launch_fr1b_aws.py")
    count = {"same": 0, "changed": 0, "new": 0}
    for f in ("j6_safety.py", "launch_j6_aws.py"):
        for name, (tree, mark) in functions(LANE / f).items():
            m = re.match(r"# (copied unchanged$|changed(?: from (\w+))?: |new\b)", mark)
            assert m, (f, name, mark)
            if m.group(1) == "copied unchanged":
                assert tree == base[name][0], name
                count["same"] += 1
            elif m.group(1).startswith("changed"):
                assert (m.group(2) or name) in base and base.get(name, ("",))[0] != tree, name
                count["changed"] += 1
            else:
                assert name not in base, name
                count["new"] += 1
    assert count["same"] == 28 and count["changed"] > 30


def test_only_proc_starts_a_process():
    for f in ("j6_safety.py", "launch_j6_aws.py"):
        text = (LANE / f).read_text(encoding="ascii")
        assert not re.search(r"os\.(system|popen|exec|spawn|startfile)|Popen|check_output|check_call\b|boto|urllib|"
                             r"socket", text)
        assert len(re.findall(r"subprocess\.run", text)) == (1 if f == "j6_safety.py" else 0)
        assert "import j6_read" not in text and "pilot_report as" not in text and "import link_check" not in text
    assert "import j6_registry" not in (LANE / "j6_safety.py").read_text(encoding="ascii")


def test_no_real_aws_or_git_can_be_reached(monkeypatch):
    """With the real _proc(), the guard stops the process before it starts, whatever way it's called."""
    for call in (lambda: S.aws("us-east-1", "sts", "get-caller-identity"), lambda: S.s3("ls", "s3://x/"),
                 lambda: S._git("status"), S.check_caller, lambda: S._proc([S._aws_exe(), "--version"])):
        monkeypatch.setattr(S, "_CALLER", {"checked": None, "allow_root": False})
        with pytest.raises(RuntimeError, match="blocked process: (aws|git)"):
            call()


# ------------------------------------------------------------------------------------------
# words, stamps and output
def test_redact():
    text = "%s x%s %s AKIA%s %s" % (ROOT_ARN % ("1" * 12), " " + S.ACCOUNT, S.BUCKET, "A" * 16, Path.home())
    out = S.redact(text)
    assert out == "<arn> x <acct> <bucket> <keyid> <home>"
    assert S.redact(json.dumps(str(Path.home() / "x"))) == '"<home>%s"' % json.dumps(str(Path("/x")))[1:-1]
    assert S.redact("a" * 64 + " i-0123456789abcdef0") == "a" * 64 + " i-0123456789abcdef0"
    assert S.BUCKET not in str(S.AwsError("x " + S.BUCKET))


@pytest.mark.parametrize("cell, ok", [
    ('2026-12-22 "Yes"', True), ("", False), (None, False), ('"Yes"', False), ("2026-12-22 yes", False),
    ('2026-13-22 "Yes"', False), ('2026-12-22 "Yes", pending', False), ('2026-12-22 ""', False),
    ('TBD 2026-12-22 "Yes"', False), ('2026-12-22 "not yet"', False)])
def test_approval_words(cell, ok):
    assert (S.approval_problem(cell) is None) is ok


@pytest.mark.parametrize("over, ok", [
    ({}, True), ({"met": "Yes"}, False), ({"met": ""}, False), ({"date": "2026-02-30"}, False), ({"date": ""}, False),
    ({"evidence": ""}, False), ({"evidence": "someone looked"}, False), ({"evidence": "report.md, pending"}, False),
    ({"evidence": "commit 0a1b2c3"}, True)])
def test_a_condition(over, ok):
    cell = dict({"met": "yes", "date": "2026-12-22", "evidence": "experiments/x/OUT.md"}, **over)
    assert (S.condition_problem(cell) is None) is ok
    assert S.condition_problem(None) and S.condition_problem("yes")


def stamp(digest, tag="83dfe30d2ef90c8e"):
    return S.OTS_MAGIC + b"\x01\x08" + digest + b"\x00" + bytes.fromhex(tag) + b"\x03abc"


def test_a_receipt():
    d = bytes(range(32))
    assert S.ots_problem(stamp(d), d) is None and S.ots_problem(stamp(d, "0588960d73d71901"), d) is None
    for bad in (b"x", stamp(d)[:65], stamp(d) + b"x", stamp(d)[:-1], stamp(d, "00" * 8)):
        assert S.ots_problem(bad, d)
    assert S.ots_problem(stamp(d), bytes(32))


@pytest.mark.parametrize("text, ok", [
    ("# Plan\n\nFrozen 2026-12-25.\n", True), ("# Plan\n\nDRAFT, 2026-12-22.\n", False), ("# Plan (draft)\n", False),
    ("# Plan\n\nThis text isn't frozen.\n", False), ("It is not yet frozen.\n", False), ("**DRAFT**\n", False),
    ("An earlier draft said 5.\n", True), ("> DRAFT\n", False)])
def test_a_plan_that_calls_itself_a_draft(text, ok):
    assert (S.draft_problem(text) is None) is ok


# ------------------------------------------------------------------------------------------
# the caller
def test_the_caller(cloud, monkeypatch):
    assert S.check_caller() == "not root"
    for arn, root_ok, why in ((ROOT_ARN % S.ACCOUNT, False, "root user"), (USER_ARN % ("9" * 12), False, "bucket's"),
                              (ROOT_ARN % ("9" * 12), True, "bucket's")):
        cloud.arn = arn
        monkeypatch.setattr(S, "_CALLER", {"checked": None, "allow_root": root_ok})
        with pytest.raises(S.Refused, match=why):
            S.aws("us-east-1", "ec2", "describe-instances")
    cloud.arn = ROOT_ARN % S.ACCOUNT
    S._CALLER.update(checked=None, allow_root=True)
    assert S.check_caller() == "root"
    S._CALLER["checked"] = None
    n = len(cloud.calls)
    monkeypatch.setenv("AWS_SESSION_TOKEN", "x")
    with pytest.raises(S.Refused, match="AWS_SESSION_TOKEN set in the environment"):
        S.s3("ls", "s3://x/")
    assert len(cloud.calls) == n, "no call is made with keys in the environment"


def test_root_consent():
    assert S.root_consent_problem({"caller_root": {"words": '2026-12-22 "Yes"'}}) is None
    for appr in (None, {}, {"caller_root": "yes"}, {"caller_root": {"words": ""}}):
        assert S.root_consent_problem(appr)


# ------------------------------------------------------------------------------------------
# hours and the line
def test_bounds_are_the_registrys():
    for arms in (["constrained"], ["judge", "constrained"], ["judgegate"]):
        rs = [{"timer_min": R.TIMER_MIN[a]} for a in arms]
        assert S.bound_h(rs) == R.bound_h(arms)
        assert S.backstop_min([r["timer_min"] for r in rs]) == R.backstop_min(arms)


def test_the_line_to_the_cent(lane):
    """At exactly the ceiling it launches. One cent over, it doesn't."""
    one = [record("a", 60)]
    h = S.bound_h(one)
    assert h == 1.75
    acc = S.Account(0.0, 0.0, (), ())
    for limit, ok in ((h * lane.rate_usd_h + 1.0, True), (h * lane.rate_usd_h + 0.99, False)):
        assert (S.line_problem(lane._replace(limit_usd=limit), acc, h) is None) is ok
    assert S.line_problem(lane, S.Account(0, 0, ("i",) * 18, ()), 0.0), "18 alive"
    assert S.line_problem(lane, S.Account(0, 0, ("i",) * 17, ()), 0.0) is None


@pytest.mark.parametrize("state, final, elapsed, want, alive, overdue", [
    ("terminated", 0.5, 1.0, 0.5, 0, 0),          # measured
    ("running", None, 1.0, 1.75, 1, 0),           # the full bound, not the hours so far
    ("stopped", None, 1.0, 1.75, 1, 0),           # still holds its disk
    ("unknown", None, 1.0, 1.75, 1, 0),
    ("running", None, 1.76, 2.76, 1, 1),          # past its bound: the hours so far plus one
    ("unknown", None, 3.0, 4.0, 1, 1)])
def test_what_an_instance_counts(state, final, elapsed, want, alive, overdue):
    recs = [record("a", 60, instance_id="i-1", region="us-east-1", submitted_utc=S._utc(T0))]
    hours = {"i-1": {"hours": final, "final": True}} if final is not None else {}
    acc = S.account(recs, hours, {"i-1": {"state": state, "launch": T0, "end": None}}, T0 + timedelta(hours=elapsed))
    assert acc.measured_h + acc.reserved_h == pytest.approx(want)
    assert (len(acc.alive), len(acc.overdue)) == (alive, overdue)


def test_an_ended_instance_of_unknown_hours_counts_at_its_bound(lane, cloud, tmp_path):
    go(lane, [batch(tmp_path, "a")])
    iid = state(lane)[0]["instance_id"]
    cloud.instances[iid]["forgotten"] = True
    cloud.now += timedelta(minutes=30)
    info, hours = S.survey(lane, state(lane))
    assert info[iid]["state"] == "unknown" and not S.hours_final(hours, iid), "gone too soon to believe"
    cloud.now += timedelta(hours=2)
    _, hours = S.survey(lane, state(lane))
    assert hours[iid] == {"hours": 1.75, "final": True}
    src = S.read_state(lane, "instance_hours_source.json", dict)
    assert src[iid]["source"] == "bound" and src[iid]["hours"] == 1.75


def boot_log(cloud, rid, hours):
    """The last boot.log of an instance that powered off this long after its launch."""
    cloud.objects["e1/x/%s/boot.log" % rid] = ("boot x\nall runs done\nexit %s\n" % S._utc(
        T0 + timedelta(hours=hours))).encode()


def gone(cloud, lane, hours):
    """What the books say of the one instance when EC2 has forgotten it this long after its launch."""
    cloud.instances[state(lane)[0]["instance_id"]]["forgotten"] = True
    cloud.now = T0 + timedelta(hours=hours)
    info, hours_ = S.survey(lane, state(lane))
    return info[state(lane)[0]["instance_id"]]["state"], hours_.get(state(lane)[0]["instance_id"])


def test_an_instance_that_outlived_its_bound_counts_its_age(lane, cloud, tmp_path):
    """M1: seen alive at 60 h with a bound of 10.75, ended by hand, and forgotten before anyone asked again."""
    lane = lane._replace(limit_usd=500.0)
    go(lane, [batch(tmp_path, "a", minutes=600)])
    cloud.now = T0 + timedelta(hours=60)
    info, hours = S.survey(lane, state(lane))
    acc = S.account(state(lane), hours, info)
    assert acc.overdue and acc.reserved_h == pytest.approx(61)
    assert gone(cloud, lane, 62) == ("gone", {"hours": 62.0, "final": True})


@pytest.mark.parametrize("off, seen, at, want", [
    (1.0, None, 5, 1.25),       # M2: it died after an hour, and nobody asked: its exit line, not 10.75
    (1.0, 1.1, 5, 1.25), (4.0, 4.2, 12, 4.25), (None, None, 12, 10.75), (None, 3.0, 40, 10.75),
    (10.7, None, 12, 10.75), (4.0, 4.6, 12, 4.6)])      # never above its bound, never below what was seen
def test_a_forgotten_instance_counts_the_least_that_is_safe(lane, cloud, tmp_path, off, seen, at, want):
    lane = lane._replace(limit_usd=500.0)
    go(lane, [batch(tmp_path, "a", minutes=600)])
    if seen:
        cloud.now = T0 + timedelta(hours=seen)
        S.survey(lane, state(lane))
    if off:
        boot_log(cloud, "a", off)
    assert gone(cloud, lane, at) == ("gone", {"hours": want, "final": True})
    src = S.read_state(lane, "instance_hours_source.json", dict)
    assert next(iter(src.values()))["source"] == "bound"


def test_one_wrong_not_found_ends_nothing(lane, cloud, tmp_path):
    """M4: EC2 says "no such instance" at 2 h about one that's up. It goes on counting at its full bound."""
    lane = lane._replace(limit_usd=500.0)
    go(lane, [batch(tmp_path, "a", minutes=600)])
    iid = state(lane)[0]["instance_id"]
    assert gone(cloud, lane, 2) == ("unknown", None)
    acc = S.account(state(lane), {}, {})
    assert acc.alive == (iid,) and acc.reserved_h == 10.75
    boot_log(cloud, "a", 1.5)
    cloud.fail = {"cp": "SlowDown"}
    assert gone(cloud, lane, 2)[0] == "unknown", "its boot.log can't be read"
    cloud.fail = {}
    assert gone(cloud, lane, 2) == ("gone", {"hours": 1.75, "final": True})
    assert S.revived_problems(S.HOURS.load_instance_hours(lane.state / "instance_hours.json"), S.live_instances(lane))
    assert not S.revived_problems({}, S.live_instances(lane))


@pytest.mark.parametrize("hours, final, at, early, shows", [
    (4.0, True, 5, 1.0, False), (4.0, True, 10.74, 1.0, False), (4.0, True, 10.75, 1.0, True),
    (1.0, True, 1.2, 1.0, True), (1.01, True, 1.2, 1.0, False), (4.0, True, 5, None, True),
    (4.0, False, 12, 1.0, False), (4.0, False, 12, None, False)])
def test_when_an_end_may_show(hours, final, at, early, shows):
    recs = [record("a", 600, instance_id="i-1", submitted_utc=S._utc(T0))]
    h, now = {"i-1": {"hours": hours, "final": final}}, T0 + timedelta(hours=at)
    assert S.closed(recs, h, early, now) is shows
    acc = S.account(recs, h, {}, now, early)
    assert (acc.measured_h, len(acc.alive)) == ((hours, 0) if shows else (0.0, 1))
    assert acc.overdue == (("i-1",) if at > 10.75 and not final else ())


def test_an_ended_instance_is_never_overdue():
    """EC2's launch time is a little before the record's, so for a moment only one of them is past the bound."""
    recs = [record("a", 600, instance_id="i-1", submitted_utc=S._utc(T0 + timedelta(seconds=9)))]
    h, now = {"i-1": {"hours": 4.0, "final": True}}, T0 + timedelta(hours=10.75, seconds=5)
    acc = S.account(recs, h, {"i-1": {"state": "terminated", "launch": T0, "end": None}}, now, 1.0)
    assert acc.alive == ("i-1",) and acc.overdue == ()


def test_a_lane_of_five_dollars_stops_at_five_dollars(lane, cloud, tmp_path):
    """Another job than J6a: USD 1 for S3 and 1.75 h an instance leave room for one, and for more as each ends."""
    told = []
    assert go(lane, [batch(tmp_path, x) for x in "abc"], told)[:2] == (1, "line")
    assert [t[0].records[0]["run_id"] for t in told] == ["a"] and len(cloud.requests) == 1
    done = 0.0
    for k, x in enumerate("bcdefgh"):
        cloud.end(state(lane)[-1]["instance_id"], 0.5)
        done += 0.5
        cloud.now += timedelta(hours=1)
        n, why, _ = go(lane, [batch(tmp_path, x)])
        fits = (done + 1.75) * lane.rate_usd_h + 1.0 <= 5.0
        assert (n, why) == ((1, "done") if fits else (0, "line")), k
        if not fits:
            break
    assert not fits and done * lane.rate_usd_h + 1.0 < 5.0
    assert len(state(lane)) == len(cloud.instances) == 1 + k and S.committed_bound_usd(lane, state(lane)) <= 5.0


# ------------------------------------------------------------------------------------------
# a launch and what can go wrong in it
def test_a_launch_is_recorded_before_the_lock_lets_go(lane, cloud, tmp_path):
    seen = []

    def look():
        """What's on disk when RunInstances is called: the note, the entry, the uploads, and no record."""
        lock = S.lock_path(lane).read_text()
        seen.append(lock)
        assert "IN FLIGHT" in lock and "instance: unknown" in lock and "launch record(s): [{" in lock
        assert cloud.requests[-1][1]["ClientToken"] in lock
        assert len(state(lane, "submits.json")) == 1 and "e1/x/a/job.py" in cloud.objects
        assert len(state(lane)) == [0, 2][len(seen) - 1]
    cloud.at_run = look
    n, why, _ = go(lane._replace(limit_usd=100.0), [batch(tmp_path, "a", "b"), batch(tmp_path, "c")])
    assert (n, why, len(seen)) == (2, "done", 2) and not S.lock_path(lane).exists()
    recs, entry = state(lane), state(lane, "submits.json")[0]
    assert [r["run_id"] for r in recs] == ["a", "b", "c"] and recs[0]["instance_id"] == recs[1]["instance_id"]
    assert {r["submit_sha256"] for r in recs} == {S.entry_sha256(entry)} and entry["batches"] == [["a", "b"], ["c"]]
    region, spec, ud = cloud.requests[0]
    assert (region, spec["InstanceType"], spec["InstanceInitiatedShutdownBehavior"]) == (
        "us-east-1", "g6e.xlarge", "terminate")
    assert "InstanceMarketOptions" not in spec and ud == b"#!/bin/bash\n"
    assert not S.chain_problems(lane, [entry], recs)


@pytest.mark.parametrize("what, code", [
    ("killed", None), ("started, killed", None), ("no id", "without an instance id"), ("timeout", "gave no answer"),
    ("started, no answer", "gave no answer"), ("InternalError", "InternalError")])
def test_an_unclear_answer_keeps_the_lock(lane, cloud, tmp_path, capsys, what, code):
    """Nothing tries again by itself, the note stays, and the next submit refuses."""
    cloud.script = [what]
    with pytest.raises((Killed, S.AwsError)):
        go(lane, [batch(tmp_path, "a")])
    note = S.lock_path(lane).read_text()
    assert len(cloud.requests) == 1 and state(lane) == [] and note.count("IN FLIGHT") == 2
    assert code is None or code in note
    shown = capsys.readouterr().out + note
    assert S.BUCKET not in shown and S.ACCOUNT not in shown and "s3://<bucket>/e1/x/a/" in note
    tokens = {t for _, _, t in S.batch_tokens(re.search(r"ClientToken seed: (.*)", note).group(1), S.REGION_ORDER)}
    assert cloud.requests[0][1]["ClientToken"] in tokens and all(t in note for t in tokens)
    with pytest.raises(S.Refused, match="IN FLIGHT"):
        go(lane, [batch(tmp_path, "b")])
    assert len(cloud.requests) == 1


def test_a_launcher_killed_outright_leaves_the_note(lane, cloud, tmp_path):
    """A kill runs no more Python, so the lock is what was on disk when RunInstances was called."""
    disk = []
    cloud.at_run = lambda: disk.append(S.lock_path(lane).read_bytes())
    cloud.script = ["started, killed"]
    with pytest.raises(Killed):
        go(lane, [batch(tmp_path, "a")])
    S.lock_path(lane).write_bytes(disk[0])
    with pytest.raises(S.Refused, match="written ahead"):
        go(lane, [batch(tmp_path, "a")])
    note = disk[0].decode()
    assert note.startswith("pid ") and note.count("IN FLIGHT") == 1
    rec = json.loads(note.split("launch record(s): ")[1])       # step 3: the operator adds the record by hand
    iid = next(iter(cloud.instances))
    rec[0].update(instance_id=iid, region="us-east-1", ami="x", submitted_utc=S._utc())
    live = S.live_instances(lane)
    assert S.unrecorded_problems([], live) and not S.unrecorded_problems(rec, live)
    assert not S.chain_problems(lane, state(lane, "submits.json"), rec)


def test_a_kill_after_the_record_leaves_nothing_in_flight(lane, cloud, tmp_path, monkeypatch):
    real = S.write_lock

    def stop(lane_, text):
        if state(lane):
            raise KeyboardInterrupt
        real(lane_, text)
    monkeypatch.setattr(S, "write_lock", stop)
    monkeypatch.setattr(S, "_reset_lock", lambda lane_, head: real(lane_, head))
    with pytest.raises(KeyboardInterrupt):
        go(lane, [batch(tmp_path, "a")])
    assert len(state(lane)) == 1 and not S.lock_path(lane).exists()


def test_the_same_request_twice_starts_one_instance(lane, cloud, tmp_path):
    a, b = (S.run_instances(lane, "us-east-1", "subnet", "t" * 64, batch(tmp_path, "a"), 0) for _ in range(2))
    assert a == b and len(cloud.instances) == 1
    assert len({t for _, _, t in S.batch_tokens("s", S.REGION_ORDER)}) == len(S.batch_tokens("s", S.REGION_ORDER))


def test_two_launchers_at_once(lane, cloud, tmp_path):
    """The second refuses while the first is inside RunInstances, and the first goes on."""
    refused = []

    def second():
        cloud.at_run = None
        with pytest.raises(S.Refused, match="another --submit is running") as e:
            go(lane, [batch(tmp_path, "a")])
        refused.append(e)
    cloud.at_run = second
    assert go(lane, [batch(tmp_path, "a")])[0] == 1
    assert refused and len(cloud.instances) == 1 and not S.lock_path(lane).exists()


def test_capacity(lane, cloud, tmp_path):
    lane = lane._replace(limit_usd=500.0)
    subnets = [s for r in S.REGION_ORDER for s in S.REGIONS[r]["subnets"].values()]
    first = len(S.REGIONS[S.REGION_ORDER[0]]["subnets"])
    cloud.script = ["InsufficientInstanceCapacity"] * first
    assert go(lane, [batch(tmp_path, "a")])[:2] == (1, "done")
    assert state(lane)[0]["region"] == S.REGION_ORDER[1] and len(cloud.requests) == first + 1
    assert [x[1]["SubnetId"] for x in cloud.requests] == subnets[:first + 1]
    cloud.script = [None] + ["InsufficientInstanceCapacity"] * len(subnets)
    n, why, detail = go(lane, [batch(tmp_path, x) for x in "bcd"])
    assert (n, why) == (1, "capacity") and "InsufficientInstanceCapacity" in detail
    assert [r["run_id"] for r in state(lane)] == ["a", "b"] and not S.lock_path(lane).exists()
    assert go(lane, [batch(tmp_path, x) for x in "cd"])[:2] == (2, "done"), "a later submit goes on from the front"
    k = len(cloud.requests)
    cloud.script = ["VcpuLimitExceeded"] * 2
    assert go(lane, [batch(tmp_path, "e")])[:2] == (0, "capacity") and len(cloud.requests) == k + 2, "one a region"


def test_quota_room(cloud):
    r = "us-east-1"
    assert S.quota_room(r) == 192
    cloud.quota = 12.0
    assert S.quota_room(r) == 3
    cloud.others = [{"id": "i-x", "region": r, "state": "running", "launch": T0}]
    assert S.quota_room(r) == 2 and S.quota_room(r, ["i-new"]) == 1 and S.quota_room(r, ["i-x"]) == 2
    assert S.quota_room("us-east-2") == 3
    cloud.others[0]["spot"] = True
    assert S.quota_room(r) == 3
    for op in ("get-service-quota", "describe-instances"):
        cloud.fail = {op: "AccessDenied"}
        assert S.quota_room(r) == 0, "a quota that can't be read is full"


def test_role_rights(cloud):
    assert S.role_problems(["e1/x/a", "e1/x/b"]) == []
    assert len(S.role_problems(["e1/x/a", "other/b"])) == 2
    cloud.policy.append({"Statement": {"Effect": "Deny", "Action": "s3:PutObject", "Resource": "*"}})
    assert S.role_problems(["e1/x/a"]) == ["the instance role doesn't allow s3:PutObject under e1/x/a"]
    cloud.fail = {"get-instance-profile": "AccessDenied"}
    assert S.role_problems(["e1/x/a"]) == ["the instance role's policies couldn't be read"]


def test_the_chain(lane, cloud, tmp_path):
    lane = lane._replace(limit_usd=500.0)
    for x in "abc":
        go(lane, [batch(tmp_path, x)])
    e, r = state(lane, "submits.json"), state(lane)
    assert S.chain_problems(lane, e, r) == []
    for ent, rec in (([dict(e[0], utc="2026-12-23T11:00:00Z"), *e[1:]], r), (e[1:], r), ([e[0], e[2]], r), (e[:2], r),
                     ([dict(x, n=1) for x in e], r), (e, [dict(r[0], run_id="z"), *r[1:]]), (e, r + [r[0]]),
                     (e, [dict(r[0], instance_id=None), *r[1:]]), (e, [dict(r[0], submit_sha256="0"), *r[1:]])):
        assert S.chain_problems(lane, ent, rec)
    (lane.state / "submits.json").write_text(json.dumps([dict(e[0], n=2), *e[1:]]))
    with pytest.raises(S.Refused, match="SHA-256 of the entry before"):
        go(lane, [batch(tmp_path, "d")])
    assert len(cloud.instances) == 3
    (lane.state / "submits.json").write_text("[1")
    with pytest.raises(S.Refused, match="doesn't read"):
        go(lane, [batch(tmp_path, "d")])


def test_manifests_and_statuses(tmp_path):
    p, a, b = tmp_path / "MANIFEST.sha256", "a" * 64, "b" * 64
    assert S.read_manifest(p) == {}
    S.write_manifest(p, {"x.json": a}, ("a note",))
    S.write_manifest(p, {"b.json": b, "x.json": a}, ("a note",))
    assert p.read_bytes() == ("# a note\n%s  b.json\n%s  x.json\n" % (b, a)).encode()
    with pytest.raises(S.Refused):
        S.write_manifest(p, {"x.json": b})
    S.write_manifest(p, {"x.json": b}, replace=("x.json",))
    assert S.read_manifest(p.read_bytes()) == {"x.json": b, "b.json": b}
    with pytest.raises(ValueError):
        S.read_manifest(b"nonsense\n")
    good = {"run_id": "a", "step": 3, "rc": None, "ts": "t"}
    assert S.parse_status(json.dumps(dict(good, x=1)).encode(), "a") == good
    for bad in (b"{", b"[]", json.dumps(dict(good, run_id="b")).encode(), json.dumps(dict(good, step="3")).encode(),
                json.dumps(dict(good, rc=0.5)).encode()):
        assert S.parse_status(bad, "a") is None


def test_render_refuses_what_it_cant_fill(lane):
    runs, tail = [("score/a", 60, "a" * 64)], ("1.0", "b" * 64, ["uv", "run"], "/tmp/result.json")
    ud = S.render(lane, runs, *tail)
    assert ud.split("\n")[1].startswith("shutdown -h +90 ") and not re.search(r"__[A-Z]", ud)
    for r, t, over in (([], tail, {}), ([("score/a b", 60, "a" * 64)], tail, {}), ([("score/a", 60, "a")], tail, {}),
                       (runs, tail, {"__OTHER__": 1}), (runs, ("__LEFT__",) + tail[1:], {}), (runs * 200, tail, {}),
                       (runs, tail[:3] + ("/tmp/result",), {})):
        with pytest.raises(S.Refused):
            S.render(lane, r, *t, **over)

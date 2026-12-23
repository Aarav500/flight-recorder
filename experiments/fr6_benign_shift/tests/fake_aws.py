import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""A fake aws CLI for Lane F's launcher tests (built after experiments/e1b_design/j3_tests/fake_aws.py, read-only use).
ASCII only. It never touches AWS and holds no real account id: the tests' bucket is fr-deploy-000000000000.

The tests put an `aws.cmd` (Windows) or `aws` (POSIX) wrapper that runs this file first on PATH, and set
FAKE_AWS_STATE to a temp folder. Every call is appended to <state>/calls.jsonl. S3 is a local mirror under
<state>/s3/<bucket>/<key>. EC2 and IAM answers come from <state>/config.json:
    {"caller_arn": str,                       # sts get-caller-identity (default an IAM user of 000000000000)
     "capacity_fail": [region, ...],          # run-instances -> InsufficientInstanceCapacity in every subnet there
     "vcpu_fail": [region, ...],              # run-instances -> VcpuLimitExceeded there
     "states": {instance_id: state},          # describe-instances (default "running")
     "ended": {instance_id: "YYYY-MM-DD HH:MM:SS"},
     "launch_times": {instance_id: iso},
     "policy_resources": [arn, ...],          # the role's inline S3 policy resources
     "tag_scan_error": str,                   # tag-filtered describe-instances -> UnauthorizedOperation, this text
     "ls_fail": [text, ...]}                  # s3 ls of a uri holding one of these -> ExpiredToken
Launched instances go to <state>/instances.json, their user data to <state>/userdata/<instance_id>.sh.
"""
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

STATE = Path(os.environ["FAKE_AWS_STATE"])
S3DIR = STATE / "s3"
ACCOUNT = "000000000000"
VALUED = ("--region", "--output", "--profile", "--instance-ids", "--instance-profile-name", "--role-name",
          "--policy-name", "--policy-arn", "--version-id", "--cli-input-json", "--user-data")


def cfg():
    p = STATE / "config.json"
    return json.loads(p.read_text()) if p.exists() else {}


def fail(code, msg="", rc=254):
    sys.stderr.write("\nAn error occurred (%s) when calling the operation: %s\n" % (code, msg))
    sys.exit(rc)


def emit(obj):
    sys.stdout.write(json.dumps(obj, indent=1) + "\n")


def s3path(uri):
    assert uri.startswith("s3://"), uri
    return S3DIR / uri[5:]


def local(p):
    return Path(p[7:] if p.startswith("file://") else p)


def instances():
    p = STATE / "instances.json"
    return json.loads(p.read_text()) if p.exists() else {}


def describe(iid, inst, c):
    state = c.get("states", {}).get(iid, "running")
    d = {"InstanceId": iid, "State": {"Name": state},
         "LaunchTime": c.get("launch_times", {}).get(iid, inst.get("launch")), "ClientToken": inst.get("token")}
    if iid in c.get("ended", {}):
        d["StateTransitionReason"] = "User initiated (%s GMT)" % c["ended"][iid]
    return d


def main(argv):
    with open(STATE / "calls.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(argv) + "\n")
    args, opt, flags, filters = [], {}, set(), []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in VALUED:
            opt[a] = argv[i + 1]
            i += 2
            continue
        if a == "--filters":
            i += 1
            while i < len(argv) and not argv[i].startswith("--"):
                filters.append(argv[i])
                i += 1
            continue
        if a.startswith("--"):
            flags.add(a)
        else:
            args.append(a)
        i += 1
    c = cfg()
    region = opt.get("--region", "us-east-1")
    if args[:2] == ["sts", "get-caller-identity"]:
        arn = c.get("caller_arn", "arn:aws:iam::%s:user/fr-launcher" % ACCOUNT)
        emit({"UserId": "AIDAFAKE", "Account": ACCOUNT, "Arn": arn})
        return 0
    if args[0] == "s3":
        cmd = args[1]
        if cmd == "cp":
            src, dst = args[2], args[3]
            if src.startswith("s3://"):
                p = s3path(src)
                if not p.is_file():
                    sys.stderr.write("fatal error: An error occurred (404) when calling the HeadObject operation\n")
                    return 1
                if dst == "-":
                    sys.stdout.write(p.read_text(encoding="utf-8"))
                    return 0
                shutil.copyfile(p, dst)
                return 0
            p = s3path(dst)
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, p)
            return 0
        if cmd == "ls":
            uri = args[2]
            if any(t in uri for t in c.get("ls_fail", [])):
                fail("ExpiredToken", "The provided token has expired.")
            base = s3path(uri)
            rec = "--recursive" in flags
            root = base if base.is_dir() else base.parent
            if not root.exists():
                return 1
            lines = []
            if rec:
                bucket_dir = S3DIR / uri[5:].split("/", 1)[0]
                for f in sorted(root.rglob("*")):
                    if f.is_file():
                        lines.append("2026-12-18 00:00:00 %10d %s" % (f.stat().st_size,
                                                                       f.relative_to(bucket_dir).as_posix()))
            else:
                for f in sorted(root.iterdir()):
                    if f.is_file():
                        lines.append("2026-12-18 00:00:00 %10d %s" % (f.stat().st_size, f.name))
            if not lines:
                return 1
            sys.stdout.write("\n".join(lines) + "\n")
            return 0
        fail("Unsupported", "s3 " + cmd)
    if args[:2] == ["iam", "get-instance-profile"]:
        emit({"InstanceProfile": {"Roles": [{"RoleName": "fr-e1-runner"}]}})
        return 0
    if args[:2] == ["iam", "list-role-policies"]:
        emit({"PolicyNames": ["s3"]})
        return 0
    if args[:2] == ["iam", "get-role-policy"]:
        res = c.get("policy_resources", ["arn:aws:s3:::fr-deploy-%s/e1/*" % ACCOUNT])
        emit({"PolicyDocument": {"Statement": [{"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
                                                "Resource": res}]}})
        return 0
    if args[:2] == ["iam", "list-attached-role-policies"]:
        emit({"AttachedPolicies": []})
        return 0
    if args[:2] == ["ec2", "run-instances"]:
        if "--dry-run" in flags:
            fail("DryRunOperation", "Request would have succeeded, but DryRun flag is set.")
        spec = json.loads(local(opt["--cli-input-json"]).read_text())
        if region in c.get("vcpu_fail", []):
            fail("VcpuLimitExceeded", "You have requested more vCPU capacity than your current vCPU limit")
        if region in c.get("capacity_fail", []):
            fail("InsufficientInstanceCapacity", "no capacity")
        insts = instances()
        for iid, inst in insts.items():
            if inst.get("token") == spec.get("ClientToken"):
                emit({"Instances": [describe(iid, inst, c)]})
                return 0
        iid = "i-%017x" % (0xabc0000000000000 + len(insts) + 1)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")
        insts[iid] = {"region": region, "token": spec.get("ClientToken"), "subnet": spec.get("SubnetId"),
                      "launch": now, "tags": spec.get("TagSpecifications")}
        (STATE / "instances.json").write_text(json.dumps(insts, indent=1))
        ud = STATE / "userdata"
        ud.mkdir(exist_ok=True)
        shutil.copyfile(local(opt["--user-data"]), ud / (iid + ".sh"))
        emit({"Instances": [describe(iid, insts[iid], c)]})
        return 0
    if args[:2] == ["ec2", "describe-instances"]:
        insts = instances()
        if "--instance-ids" in opt:
            iid = opt["--instance-ids"]
            if iid not in insts and iid not in c.get("states", {}):
                fail("InvalidInstanceID.NotFound", "The instance ID '%s' does not exist" % iid)
            emit({"Reservations": [{"Instances": [describe(iid, insts.get(iid, {}), c)]}]})
            return 0
        want_states, token, tag = None, None, None
        for flt in filters:
            name, _, values = flt.partition(",Values=")
            if name == "Name=instance-state-name":
                want_states = values.split(",")
            elif name == "Name=client-token":
                token = values
            elif name.startswith("Name=tag:Project"):
                tag = values
        if tag is not None and c.get("tag_scan_error"):
            fail("UnauthorizedOperation", c["tag_scan_error"])
        found = []
        for iid, inst in insts.items():
            if inst.get("region") != region:
                continue
            d = describe(iid, inst, c)
            if token is not None and inst.get("token") != token:
                continue
            if want_states is not None and d["State"]["Name"] not in want_states:
                continue
            if tag is not None and tag not in json.dumps(inst.get("tags")):
                continue
            found.append(d)
        emit({"Reservations": [{"Instances": found}] if found else []})
        return 0
    fail("Unsupported", " ".join(args[:2]))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

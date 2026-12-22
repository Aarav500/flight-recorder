"""Fake aws CLI for the replication launcher tests. ASCII only. Never touches AWS.

Built from experiments/e1b_design/j3_tests/fake_aws.py (read, not imported), with three changes: `sts
get-caller-identity` answers from $FAKE_AWS_ARN, `--profile` is accepted, and `s3 ls` without --recursive lists the
names under the prefix as the real CLI does (with --recursive, full keys). Every call is appended to
<state>/calls.jsonl. S3 is a local mirror under <state>/s3/<bucket>/<key>; EC2 and IAM answers come from
<state>/config.json:
    {"capacity_fail": [[region, instance_type], ...], "states": {instance_id: state}, "gone": [instance_id, ...],
     "launch_times": {instance_id: iso}, "ended": {instance_id: "YYYY-MM-DD HH:MM:SS"},
     "policy_resources": [arn, ...], "fail_cp": [s3 uri, ...],
     "run_timeouts": n, "token_lookup_fail": true}
The state directory is $FAKE_AWS_STATE; the bucket is $FAKE_AWS_BUCKET (a fake account's).
Version 2 (contract 4.7): run-instances is idempotent by ClientToken per region (a repeated token returns the
instance it already started, as EC2 does). "run_timeouts": n makes the next n run-instances calls start (or find)
their instance and then answer a read timeout, decrementing n in config.json. describe-instances takes --filters
(Name=client-token, Name=tag:<key>, Name=instance-state-name, Name=instance-id; each with comma-separated Values)
as well as --instance-ids; "token_lookup_fail": true makes a describe with a client-token filter answer a read
timeout.
"""
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

STATE = Path(os.environ["FAKE_AWS_STATE"])
S3DIR = STATE / "s3"
BUCKET = os.environ["FAKE_AWS_BUCKET"]
VALUED = ("--region", "--output", "--instance-ids", "--instance-profile-name", "--role-name", "--policy-name",
          "--policy-arn", "--version-id", "--cli-input-json", "--user-data", "--metadata", "--profile",
          "--lookup-attributes", "--start-time", "--end-time", "--max-results")


def cfg():
    p = STATE / "config.json"
    return json.loads(p.read_text()) if p.exists() else {}


def fail(code, msg="", rc=254):
    sys.stderr.write("\nAn error occurred (%s) when calling the operation: %s\n" % (code, msg))
    sys.exit(rc)


def out(obj):
    sys.stdout.write(json.dumps(obj, indent=1) + "\n")


def s3path(uri):
    assert uri.startswith("s3://"), uri
    return S3DIR / uri[5:]


def local(p):
    return Path(p[7:] if p.startswith("file://") else p)


def main(argv):
    with open(STATE / "calls.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(argv) + "\n")
    args, opt = [], {}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in VALUED:
            opt[a] = argv[i + 1]
            i += 2
            continue
        if a == "--filters":                 # Name=x,Values=a,b ... up to the next --option
            j = i + 1
            while j < len(argv) and not argv[j].startswith("--"):
                j += 1
            opt[a] = argv[i + 1:j]
            i = j
            continue
        if a.startswith("--"):
            opt[a] = True
        else:
            args.append(a)
        i += 1
    svc, cmd = (args + ["", ""])[:2]
    c = cfg()
    if svc == "sts" and cmd == "get-caller-identity":
        arn = os.environ.get("FAKE_AWS_ARN", "arn:aws:iam::000000000000:user/fr-launcher")
        out({"UserId": "AIDAFAKEFAKEFAKE", "Account": arn.split(":")[4], "Arn": arn})
        return 0
    if svc == "s3" and cmd == "cp":
        src, dst = args[2], args[3]
        if src in c.get("fail_cp", []):
            sys.stderr.write("download failed: (fake) %s\n" % src)
            sys.exit(1)
        if src.startswith("s3://"):
            p = s3path(src)
            if not p.is_file():
                sys.stderr.write("fatal error: An error occurred (404) when calling the HeadObject operation: Key "
                                 "\"%s\" does not exist\n" % src[5:])
                sys.exit(1)
            if dst == "-":
                sys.stdout.write(p.read_bytes().decode("utf-8", "replace"))
            else:
                local(dst).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, local(dst))
            return 0
        if not local(src).is_file():
            sys.stderr.write("The user-provided path %s does not exist.\n" % src)
            sys.exit(255)
        p = s3path(dst)
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local(src), p)
        return 0
    if svc == "s3" and cmd == "ls":
        base = s3path(args[2])
        root = S3DIR / BUCKET
        if "--recursive" in opt:
            keys = sorted(q for q in base.rglob("*") if q.is_file()) if base.is_dir() else []
            if not keys:
                sys.exit(1)
            for q in keys:
                sys.stdout.write("2026-12-18 12:00:00 %10d %s\n" % (q.stat().st_size, q.relative_to(root).as_posix()))
            return 0
        if not base.is_dir() or not any(base.iterdir()):
            sys.exit(1)
        for q in sorted(base.iterdir()):
            if q.is_dir():
                sys.stdout.write("                           PRE %s/\n" % q.name)
            else:
                sys.stdout.write("2026-12-18 12:00:00 %10d %s\n" % (q.stat().st_size, q.name))
        return 0
    if svc == "ec2" and cmd == "run-instances":
        spec = json.loads(local(opt["--cli-input-json"]).read_text())
        region, itype = opt.get("--region"), spec["InstanceType"]
        if [region, itype] in c.get("capacity_fail", []):
            fail("InsufficientInstanceCapacity", "We currently do not have sufficient %s capacity" % itype)
        p = STATE / "instances.json"
        insts = json.loads(p.read_text()) if p.exists() else {}
        tok = spec.get("ClientToken")
        same = [k for k, v in insts.items() if tok and v["region"] == region and v["spec"].get("ClientToken") == tok]
        if same:
            iid = same[0]                    # EC2's idempotency: the instance this token already started
        else:
            iid = "i-fakerep%09d" % (len(insts) + 1)
            (STATE / "userdata").mkdir(exist_ok=True)
            shutil.copyfile(local(opt["--user-data"]), STATE / "userdata" / (iid + ".sh"))
            insts[iid] = {"region": region, "spec": spec,
                          "launch": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")}
            p.write_text(json.dumps(insts, indent=1))
        if c.get("run_timeouts", 0) > 0:
            c["run_timeouts"] -= 1
            (STATE / "config.json").write_text(json.dumps(c))
            sys.stderr.write('\nRead timeout on endpoint URL: "https://ec2.%s.amazonaws.com/"\n' % region)
            sys.exit(255)
        out({"Instances": [{"InstanceId": iid, "InstanceType": itype, "Placement": {"AvailabilityZone": region + "a"}}]})
        return 0
    if svc == "ec2" and cmd == "describe-instances" and "--filters" in opt:
        f = {}
        for a in opt["--filters"]:
            name, _, vals = a.partition(",Values=")
            f[name[len("Name="):]] = vals.split(",")
        if "client-token" in f and c.get("token_lookup_fail"):
            sys.stderr.write('\nRead timeout on endpoint URL: "https://ec2.%s.amazonaws.com/"\n' % opt.get("--region"))
            sys.exit(255)
        p = STATE / "instances.json"
        insts = json.loads(p.read_text()) if p.exists() else {}
        found = []
        for iid, v in insts.items():
            state = c.get("states", {}).get(iid, "running")
            tags = {t["Key"]: t["Value"] for ts in v["spec"].get("TagSpecifications", []) for t in ts.get("Tags", [])}
            if v["region"] != opt.get("--region") or iid in c.get("gone", []):
                continue
            if "client-token" in f and v["spec"].get("ClientToken") not in f["client-token"]:
                continue
            if "instance-id" in f and iid not in f["instance-id"]:
                continue
            if "instance-state-name" in f and state not in f["instance-state-name"]:
                continue
            if any(k.startswith("tag:") and tags.get(k[4:]) not in vals for k, vals in f.items()):
                continue
            found.append({"InstanceId": iid, "InstanceType": v["spec"]["InstanceType"], "State": {"Name": state},
                          "ClientToken": v["spec"].get("ClientToken") or "", "LaunchTime": v["launch"],
                          "Placement": {"AvailabilityZone": v["region"] + "a"},
                          "Tags": [{"Key": k, "Value": x} for k, x in tags.items()]})
        out({"Reservations": [{"Instances": found}] if found else []})
        return 0
    if svc == "ec2" and cmd == "describe-instances":
        iid = opt["--instance-ids"]
        if iid in c.get("gone", []):
            fail("InvalidInstanceID.NotFound", "The instance ID '%s' does not exist" % iid)
        p = STATE / "instances.json"
        insts = json.loads(p.read_text()) if p.exists() else {}
        launch = c.get("launch_times", {}).get(iid) or (insts.get(iid) or {}).get("launch") or \
            "2026-12-18T10:00:00+00:00"
        state = c.get("states", {}).get(iid, "running")
        end = c.get("ended", {}).get(iid)
        reason = "User initiated (%s GMT)" % end if end else ""
        out({"Reservations": [{"Instances": [{"InstanceId": iid, "LaunchTime": launch, "State": {"Name": state},
                                              "StateTransitionReason": reason}]}]})
        return 0
    if svc == "iam":
        if cmd == "get-instance-profile":
            out({"InstanceProfile": {"InstanceProfileName": opt["--instance-profile-name"],
                                     "Roles": [{"RoleName": "fr-e1-runner"}]}})
        elif cmd == "list-role-policies":
            out({"PolicyNames": ["e1-s3-prefix-only"]})
        elif cmd == "get-role-policy":
            res = c.get("policy_resources", ["arn:aws:s3:::%s/e1/*" % BUCKET])
            out({"PolicyDocument": {"Version": "2012-10-17", "Statement": [
                {"Sid": "Prefix", "Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"], "Resource": res}]}})
        elif cmd == "list-attached-role-policies":
            out({"AttachedPolicies": []})
        else:
            fail("Usage", "unsupported iam %s" % cmd, 2)
        return 0
    fail("Usage", "fake aws does not support: %s" % " ".join(argv), 2)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)

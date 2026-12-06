"""E2 generator check on EC2: one self-terminating on-demand g6e instance per stage. ASCII only.

    python e2gen/launch_e2.py e2screen              # dry run: prints the plan and the price. Spends nothing.
    python e2gen/launch_e2.py e2screen --submit     # spend
    python e2gen/launch_e2.py e2screen --status
    python e2gen/launch_e2.py e2screen --collect    # -> e2gen/runs/e2screen/

Stages: e2screen, then e2_hack_s500 .. e2_hack_s503 and e2_twin_s500 .. e2_twin_s503. Seeds 504-507 are the
replacements (gates.REPLACEMENT) and need --replacement. Training stages refuse to plan until gate_screen.py has
written selected_pool.json, which also sets their hard stop from the screen's timing probe. No more than 12 training
launches in all (gates.RUNS_MAX).

Copied from marl/aws/launch_spike.py, which itself copies scripts/launch_e1_aws.py, and imports nothing from either.
Storage is under e1/e2gen/ because the instance role fr-e1-runner can only reach e1/*. The launching credentials are
whatever the aws CLI resolves (AWS_PROFILE, if set): a non-root profile needs ec2:RunInstances with iam:PassRole on
fr-e1-runner, ec2:Describe*, ssm:GetParameter, pricing:GetProducts, and s3 Put/Get/List on the prefix.

Every instance runs the S0 tests first and stops if they fail. It schedules its own shutdown at boot, and
InstanceInitiatedShutdownBehavior=terminate turns that into a termination, so it can't outlive its hard stop.
A stage launches once: a second --submit refuses while a launch record exists. No retry loops.
"""
import json
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "e2gen"
RUNS = HERE / "runs"
sys.path.insert(0, str(HERE))
import gates  # noqa: E402

BUCKET = "fr-deploy-325527186655"
PROFILE = "fr-e1-runner"
REGION = "us-east-1"
AMI_PARAM = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id"
SUBNETS = {"us-east-1a": "subnet-0386677a3484341be", "us-east-1b": "subnet-050b222e93f526cd8",
           "us-east-1c": "subnet-042747a96276b6f96", "us-east-1d": "subnet-028805185f69156e2"}
TYPES = ["g6e.xlarge", "g6e.2xlarge", "g6e.4xlarge"]

HEAD = r"""#!/bin/bash
set -u
B="__S3__"
mkdir -p /opt/e2 && cd /opt/e2
exec > /opt/e2/boot.log 2>&1
shutdown -h +__TIMEOUT_MIN__
export HOME=/root
RC=boot-failed
finish() {
  echo "rc=$RC $(date -u +%FT%TZ)" > /opt/e2/status
  aws s3 cp /opt/e2/boot.log "$B/boot.log" --only-show-errors
  aws s3 cp /opt/e2/status "$B/status" --only-show-errors
  shutdown -h now
}
trap finish EXIT
python3 -m pip install -q uv || { apt-get update -q && apt-get install -yq python3-pip && python3 -m pip install -q uv; }
aws s3 cp "$B/bundle.tar.gz" /opt/e2/bundle.tar.gz --only-show-errors
tar xzf bundle.tar.gz
echo "started $(date -u +%FT%TZ)" > /opt/e2/status && aws s3 cp /opt/e2/status "$B/status" --only-show-errors
export UV_CACHE_DIR=/opt/e2/uvcache PYTHONUNBUFFERED=1
"""

BODY = r"""
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
export HF_HOME=/opt/e2/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd e2gen
mkdir -p /opt/e2/out
touch /opt/e2/job.log
# cp --recursive, not sync: the role has PutObject under e1/ but no ListBucket, and sync needs it
UP='aws s3 cp /opt/e2/out "$B/out" --recursive --only-show-errors'
( while sleep 300; do eval "$UP"; aws s3 cp /opt/e2/job.log "$B/job.log" --only-show-errors; done ) &
python3 -m uv run --python 3.12 --no-project --with pytest==8.3.5 --with numpy python test_graders.py > /opt/e2/s0.log 2>&1
RC=$?
aws s3 cp /opt/e2/s0.log "$B/s0.log" --only-show-errors
[ "$RC" = 0 ] || { RC=s0-failed-$RC; exit 1; }
__RUN__
RC=$?
eval "$UP" || RC=upload-failed
aws s3 cp /opt/e2/job.log "$B/job.log" --only-show-errors
"""

CODE = ["e2gen/graders.py", "e2gen/classify.py", "e2gen/prompts.py", "e2gen/policy.py", "e2gen/gates.py",
        "e2gen/train_gen.py", "e2gen/screen_job.py", "e2gen/test_graders.py"]
UV = "python3 -m uv run --python 3.12"

_SCREEN = dict(types=TYPES, est_h=1.8, timeout_min=200, disk=100, files=CODE + ["e2gen/pool_candidates.json"],
               run="timeout 185m %s screen_job.py --pool pool_candidates.json --out /opt/e2/out/screen "
                   "> /opt/e2/job.log 2>&1" % UV)
STAGES = {
    # About 0.35 h setup, a few minutes of reference checks, about 1.2 h of generation, 5 probe steps.
    # e2screen ran out of GPU memory at its first generate call (2026-12-06, about 5 min, nothing scored);
    # e2screen_r2 is the same screen after the fix, under its own prefix so no file from the first can mix in.
    "e2screen": _SCREEN,
    "e2screen_r2": _SCREEN,
}
for _arm in ("hack", "twin"):
    for _seed in list(gates.SEEDS) + list(gates.REPLACEMENT.values()):
        STAGES["e2_%s_s%d" % (_arm, _seed)] = dict(
            types=TYPES, disk=100, files=CODE + ["e2gen/selected_pool.json"], train=True,
            replacement=_seed in gates.REPLACEMENT.values(),
            run="timeout __JOB_MIN__m %s train_gen.py --arm %s --seed %d --pool selected_pool.json --selfcheck "
                "--out /opt/e2/out/%s_s%d > /opt/e2/job.log 2>&1" % (UV, _arm, _seed, _arm, _seed))


def aws(*args):
    r = subprocess.run(["aws", *args, "--region", REGION, "--output", "json"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("aws %s failed: %s" % (" ".join(args[:2]), (r.stderr or "").strip()[-600:]))
    return json.loads(r.stdout) if r.stdout.strip() else None


def price(itype):
    """On-demand USD/h from the pricing API, or None if it can't be read."""
    try:
        out = aws("pricing", "get-products", "--service-code", "AmazonEC2", "--filters",
                  "Type=TERM_MATCH,Field=instanceType,Value=" + itype,
                  "Type=TERM_MATCH,Field=location,Value=US East (N. Virginia)",
                  "Type=TERM_MATCH,Field=operatingSystem,Value=Linux",
                  "Type=TERM_MATCH,Field=tenancy,Value=Shared",
                  "Type=TERM_MATCH,Field=preInstalledSw,Value=NA",
                  "Type=TERM_MATCH,Field=capacitystatus,Value=Used")
        item = json.loads(out["PriceList"][0])
        term = next(iter(item["terms"]["OnDemand"].values()))
        return float(next(iter(term["priceDimensions"].values()))["pricePerUnit"]["USD"])
    except Exception as e:  # the plan still prints; the caller says the price is unknown
        print("price lookup failed for %s: %s" % (itype, str(e)[:120]))
        return None


def s3_root(stage):
    return "s3://%s/e1/e2gen/%s" % (BUCKET, stage)


def resolve(stage):
    """The stage with its hard stop filled in. Training stages need the screen's selected_pool.json."""
    s = dict(STAGES[stage])
    if s.get("train"):
        sel = HERE / "selected_pool.json"
        if not sel.exists():
            raise SystemExit("selected_pool.json not found. Run the screen and gate_screen.py first.")
        timeout = int(json.loads(sel.read_text())["train_timeout_min"])
        s["timeout_min"] = timeout
        s["est_h"] = (timeout - 20) / gates.TIMEOUT_FACTOR / 60
        s["run"] = s["run"].replace("__JOB_MIN__", str(timeout - 10))
    s["body"] = BODY.replace("__RUN__", s["run"])
    return s


def bundle(s, tmp):
    path = tmp / "bundle.tar.gz"
    with tarfile.open(path, "w:gz") as t:
        for f in s["files"]:
            t.add(ROOT / f, arcname=f)
    return path


def plan(stage, s):
    print("stage %s: first available of %s, on-demand, us-east-1" % (stage, ", ".join(s["types"])))
    for t in s["types"]:
        p = price(t)
        if p is None:
            print("  %-14s price unknown; estimate %.1f h, hard stop %.1f h" % (t, s["est_h"], s["timeout_min"] / 60))
        else:
            print("  %-14s $%.3f/h  estimate $%.2f  worst case (runs to the hard stop) $%.2f"
                  % (t, p, p * s["est_h"], p * s["timeout_min"] / 60))
    print("storage: %s" % s3_root(stage))


def train_launches():
    return sorted(p.name for p in RUNS.glob("e2_*_s*_launch.json"))


def submit(stage, s):
    record_path = RUNS / ("%s_launch.json" % stage)
    if record_path.exists():
        raise SystemExit("already launched, see %s. Delete it only if you mean to spend again." % record_path)
    if s.get("train") and len(train_launches()) >= gates.RUNS_MAX:
        raise SystemExit("%d training launches already (cap %d): %s" % (len(train_launches()), gates.RUNS_MAX,
                                                                       ", ".join(train_launches())))
    tmp = Path(tempfile.mkdtemp(prefix="e2aws_"))   # no spaces: the aws exe takes file:// paths
    b = bundle(s, tmp)
    print("bundle %.1f KB" % (b.stat().st_size / 1024))
    subprocess.run(["aws", "s3", "cp", str(b), s3_root(stage) + "/bundle.tar.gz", "--only-show-errors"], check=True)
    ud = tmp / "ud.sh"
    ud.write_text((HEAD + s["body"]).replace("__S3__", s3_root(stage)).replace("__TIMEOUT_MIN__", str(s["timeout_min"])),
                  encoding="ascii", newline="\n")
    ami = aws("ssm", "get-parameter", "--name", AMI_PARAM)["Parameter"]["Value"]
    spec = {"ImageId": ami, "MinCount": 1, "MaxCount": 1, "IamInstanceProfile": {"Name": PROFILE},
            "InstanceInitiatedShutdownBehavior": "terminate",
            "BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {
                "VolumeSize": s["disk"], "VolumeType": "gp3", "DeleteOnTermination": True}}],
            "MetadataOptions": {"HttpTokens": "required"},
            "TagSpecifications": [{"ResourceType": "instance", "Tags": [
                {"Key": "Name", "Value": "fr-e2-" + stage}, {"Key": "Project", "Value": "flight-recorder-e2"},
                {"Key": "Stage", "Value": stage}]}]}
    inst, errs = None, []
    for itype in s["types"]:
        spec["InstanceType"] = itype
        for az, subnet in SUBNETS.items():
            spec["SubnetId"] = subnet
            sp = tmp / "spec.json"
            sp.write_text(json.dumps(spec), encoding="ascii")
            try:
                inst = aws("ec2", "run-instances", "--cli-input-json", "file://" + sp.as_posix(),
                           "--user-data", "file://" + ud.as_posix())["Instances"][0]
                break
            except RuntimeError as e:
                msg = str(e)
                code = msg.split("An error occurred (")[-1].split(")")[0] if "An error occurred (" in msg else msg[-80:]
                if code not in ("InsufficientInstanceCapacity", "Unsupported", "VcpuLimitExceeded"):
                    raise
                errs.append("%s/%s:%s" % (itype, az, code))
                if code == "VcpuLimitExceeded":
                    break
        if inst is not None:
            break
    if inst is None:
        raise SystemExit("NO CAPACITY: " + ", ".join(errs))
    RUNS.mkdir(parents=True, exist_ok=True)
    rec = dict(stage=stage, instance_id=inst["InstanceId"], instance_type=inst["InstanceType"],
               az=inst["Placement"]["AvailabilityZone"], ami=ami, s3=s3_root(stage), files=s["files"],
               launched=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    record_path.write_text(json.dumps(rec, indent=1))
    print("LAUNCHED %s %s %s" % (rec["instance_id"], rec["instance_type"], rec["az"]))


def status(stage):
    rec = json.loads((RUNS / ("%s_launch.json" % stage)).read_text())
    d = aws("ec2", "describe-instances", "--instance-ids", rec["instance_id"])
    i = d["Reservations"][0]["Instances"][0]
    r = subprocess.run(["aws", "s3", "cp", rec["s3"] + "/status", "-", "--only-show-errors"], capture_output=True, text=True)
    print(rec["instance_id"], i["State"]["Name"], "| status:", (r.stdout or "-").strip())


def collect(stage):
    rec = json.loads((RUNS / ("%s_launch.json" % stage)).read_text())
    out = RUNS / stage
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["aws", "s3", "sync", rec["s3"], str(out), "--only-show-errors", "--exclude", "bundle.tar.gz"], check=True)
    print("collected to", out)


def main(argv):
    if not argv or argv[0] not in STAGES:
        raise SystemExit("stage: " + ", ".join(STAGES))
    stage = argv[0]
    if "--status" in argv:
        return status(stage)
    if "--collect" in argv:
        return collect(stage)
    if STAGES[stage].get("replacement") and "--replacement" not in argv:
        raise SystemExit("%s is a replacement seed. Add --replacement, and only for a run that crashed or stopped short."
                         % stage)
    s = resolve(stage)
    plan(stage, s)
    if "--submit" not in argv:
        print("\nDRY RUN: nothing uploaded or launched. Add --submit to spend.")
        return
    submit(stage, s)


if __name__ == "__main__":
    main(sys.argv[1:])

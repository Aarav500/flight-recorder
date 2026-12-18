"""Fake AWS for the K-judge launcher tests (experiments/kjudge_e1b/tests/test_launch_kjudge.py). ASCII only.

It never touches AWS. A test replaces the launcher's module-level aws(), s3() and sts_identity() with this object's
methods. S3 is a dict {key: bytes} for the one bucket; EC2 and IAM answers come from attributes the test sets. The
bucket and the account come from launch_fr1_aws at run time, so no file here holds either as a literal (its pattern
follows experiments/e1b_design/j3_tests/fake_aws.py, without its constants). Error messages carry the bucket name on
purpose, so the tests can check that nothing printed holds the account id.
"""
import hashlib
import json
from pathlib import Path


class FakeAWS:
    def __init__(self, F, caller="iam"):
        self.F = F
        self.bucket = F.BUCKET
        self.caller = caller                      # "iam" or "root"
        self.objects = {}                         # key -> bytes
        self.etags = {}                           # key -> ETag
        self.sizes = {}                           # key -> ContentLength when it isn't len(bytes) (the 38 MB object)
        self.calls = []
        self.policy_resources = ["arn:aws:s3:::%s/e1/*" % F.BUCKET]
        self.deny_resources = []
        self.capacity_fail = set()                # regions where every subnet has no capacity
        self.dry_run_code = "DryRunOperation"
        self.copy_mode = "ok"                     # ok | fail | short | etag
        self.states = {}                          # instance id -> state (default "running")
        self.ended = {}                           # instance id -> "YYYY-MM-DD HH:MM:SS" (GMT end time)
        self.launch_times = {}                    # instance id -> ISO time
        self.gone = set()
        self.instances = {}                       # instance id -> {"region", "spec", "userdata"}
        # Paid run-instances calls take their mode from this list, first to last; an empty list means "ok".
        #   "ok"             start an instance (or return the one already started for this ClientToken)
        #   "lost"           start it (or find it) as "ok" does, then raise an error with no AWS error code, as the
        #                    CLI does when the endpoint stops answering
        #   "down"           raise that error without starting anything
        #   "refused:<Code>" raise an AWS error with that code; its message carries an IAM user ARN
        self.runi_script = []
        self.cut_network_on_failure = False       # a "lost" or "down" try also takes the EC2 endpoint down
        self.network_down = False                 # every EC2 call raises the no-answer error
        self.iam_denied = False                   # IAM reads raise AccessDenied with an IAM user ARN in the message
        self.scan_fail_regions = set()            # describe-instances --filters raises in these regions
        self.paid_tokens = []                     # the ClientToken of every paid run-instances call, in order

    # ---- helpers
    def put_object(self, key, data, etag=None, size=None):
        self.objects[key] = bytes(data)
        self.etags[key] = etag or '"%s"' % hashlib.md5(bytes(data)).hexdigest()
        self.sizes[key] = len(self.objects[key]) if size is None else size

    def _err(self, code, msg):
        return RuntimeError("aws failed: An error occurred (%s) when calling the operation: %s (s3://%s)"
                            % (code, msg, self.bucket))

    def user_arn(self):
        """An IAM user ARN with the account id, built at run time (no literal in this file)."""
        return "arn:aws:iam::%s:user/kj-test-operator" % self.F.ACCOUNT

    def _denied(self, action):
        return self._err("AccessDenied", "User: %s is not authorized to perform: %s" % (self.user_arn(), action))

    @staticmethod
    def _no_answer(region):
        return RuntimeError('aws ec2 failed: Could not connect to the endpoint URL: "https://ec2.%s.amazonaws.com/"'
                            % region)

    @staticmethod
    def _filters(args):
        """--filters Name=a,Values=x,y Name=b,Values=z (shorthand, one argument per filter) -> {name: [values]}."""
        out, i = {}, list(args).index("--filters") + 1
        while i < len(args) and not str(args[i]).startswith("--"):
            name, _, vals = str(args[i]).partition(",Values=")
            assert name.startswith("Name="), args[i]
            out[name[len("Name="):]] = vals.split(",")
            i += 1
        return out

    def _state(self, iid):
        return self.states.get(iid, "running")

    def _describe(self, iid):
        inst = self.instances.get(iid, {})
        spec = inst.get("spec") or {}
        tags = [t for ts in spec.get("TagSpecifications", []) for t in ts.get("Tags", [])]
        end = self.ended.get(iid)
        return {"InstanceId": iid, "LaunchTime": self.launch_times.get(iid, "2026-12-18T10:00:00+00:00"),
                "State": {"Name": self._state(iid)}, "Tags": tags, "ImageId": spec.get("ImageId"),
                "InstanceType": spec.get("InstanceType"), "ClientToken": spec.get("ClientToken"),
                "Placement": {"AvailabilityZone": str(inst.get("region")) + "a"},
                "StateTransitionReason": "User initiated (%s GMT)" % end if end else ""}

    def _start(self, spec, ud, region):
        """The instance for this ClientToken in this region, started once (EC2's idempotency)."""
        tok = spec.get("ClientToken")
        for iid, inst in self.instances.items():
            if tok and inst["region"] == region and inst["spec"].get("ClientToken") == tok:
                return iid
        iid = "i-0fakekj%09d" % (len(self.instances) + 1)
        self.instances[iid] = {"region": region, "spec": spec, "userdata": ud}
        return iid

    def _key(self, uri):
        head = "s3://%s/" % self.bucket
        assert uri.startswith(head), "a URI outside the test bucket: %r" % uri
        return uri[len(head):]

    @staticmethod
    def _file(arg):
        return Path(arg[7:] if arg.startswith("file://") else arg)

    def kinds(self):
        """The calls, as (service, command) pairs, in order."""
        return [(c[0], c[1]) if c[0] in ("s3", "sts") else (c[1], c[2]) for c in self.calls]

    # ---- sts
    def sts(self):
        self.calls.append(("sts", "get-caller-identity"))
        acct = self.F.ACCOUNT
        arn = ("arn:aws:iam::%s:root" % acct if self.caller == "root"
               else "arn:aws:iam::%s:user/fr-launcher" % acct)
        return {"UserId": "AIDATEST", "Account": acct, "Arn": arn}

    # ---- aws <service> <command>
    def aws(self, *args, region=None):
        self.calls.append(("aws",) + tuple(args) + (("region", region),))
        svc, cmd = args[0], args[1]
        opt = {args[i]: args[i + 1] for i in range(2, len(args) - 1) if str(args[i]).startswith("--")}
        if svc == "iam":
            if self.iam_denied:
                raise self._denied("iam:%s" % cmd)
            if cmd == "get-instance-profile":
                return {"InstanceProfile": {"Roles": [{"RoleName": "fr-e1-runner"}]}}
            if cmd == "list-role-policies":
                return {"PolicyNames": ["e1-s3-prefix-only"]}
            if cmd == "get-role-policy":
                st = [{"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
                       "Resource": list(self.policy_resources)}]
                if self.deny_resources:
                    st.append({"Effect": "Deny", "Action": "s3:PutObject", "Resource": list(self.deny_resources)})
                return {"PolicyDocument": {"Version": "2012-10-17", "Statement": st}}
            if cmd == "list-attached-role-policies":
                return {"AttachedPolicies": []}
        if svc == "s3api" and cmd == "head-object":
            assert opt["--bucket"] == self.bucket
            k = opt["--key"]
            if k not in self.objects:
                raise self._err("404", "Not Found: %s" % k)
            return {"ContentLength": self.sizes[k], "ETag": self.etags[k]}
        if svc == "ec2" and self.network_down:
            raise self._no_answer(region)
        if svc == "ec2" and cmd == "run-instances":
            if "--dry-run" in args:
                raise self._err(self.dry_run_code, "Request would have succeeded, but DryRun flag is set.")
            spec = json.loads(self._file(opt["--cli-input-json"]).read_text(encoding="ascii"))
            self.paid_tokens.append(spec.get("ClientToken"))
            mode = self.runi_script.pop(0) if self.runi_script else "ok"
            if mode.startswith("refused:"):
                raise self._err(mode.split(":", 1)[1], "User: %s is not authorized to perform: ec2:RunInstances"
                                % self.user_arn())
            if mode == "down":
                if self.cut_network_on_failure:
                    self.network_down = True
                raise self._no_answer(region)
            if region in self.capacity_fail:
                raise self._err("InsufficientInstanceCapacity", "We currently do not have sufficient capacity")
            ud = self._file(opt["--user-data"]).read_text(encoding="ascii")
            iid = self._start(spec, ud, region)
            if mode == "lost":
                if self.cut_network_on_failure:
                    self.network_down = True
                raise self._no_answer(region)
            assert mode == "ok", mode
            return {"Instances": [{"InstanceId": iid, "Placement": {"AvailabilityZone": str(region) + "a"}}]}
        if svc == "ec2" and cmd == "describe-instances" and "--filters" in args:
            if region in self.scan_fail_regions:
                raise self._denied("ec2:DescribeInstances")
            flt = self._filters(args)
            hits = []
            for iid, inst in sorted(self.instances.items()):
                d = self._describe(iid)
                tags = {t["Key"]: t["Value"] for t in d["Tags"]}
                if inst["region"] != region or iid in self.gone:
                    continue
                if "tag:Stage" in flt and tags.get("Stage") not in flt["tag:Stage"]:
                    continue
                if "instance-state-name" in flt and d["State"]["Name"] not in flt["instance-state-name"]:
                    continue
                if "client-token" in flt and d["ClientToken"] not in flt["client-token"]:
                    continue
                hits.append(d)
            return {"Reservations": [{"Instances": [h]} for h in hits]}
        if svc == "ec2" and cmd == "describe-instances":
            iid = opt["--instance-ids"]
            if iid in self.gone:
                raise self._err("InvalidInstanceID.NotFound", "The instance ID '%s' does not exist" % iid)
            return {"Reservations": [{"Instances": [self._describe(iid)]}]}
        raise AssertionError("the fake has no answer for aws %r" % (args,))

    # ---- aws s3 <command>
    def s3(self, *args):
        self.calls.append(("s3",) + tuple(args))
        cmd = args[0]
        if cmd == "ls":
            base = self._key(args[1])
            keys = sorted(k for k in self.objects if k.startswith(base))
            if not keys:
                return 1, "", ""
            rec = "--recursive" in args
            lines = ["2026-12-18 12:00:00 %10d %s" % (self.sizes[k], k if rec else k[len(base):])
                     for k in keys if rec or "/" not in k[len(base):]]
            return 0, "\n".join(lines) + "\n", ""
        if cmd == "cp":
            src, dst = args[1], args[2]
            if src.startswith("s3://") and dst.startswith("s3://"):            # server-side copy
                sk, dk = self._key(src), self._key(dst)
                if sk not in self.objects or self.copy_mode == "fail":
                    return 1, "", "copy failed: s3://%s/%s" % (self.bucket, sk)
                data, etag, size = self.objects[sk], self.etags[sk], self.sizes[sk]
                if self.copy_mode == "short":
                    data, etag, size = data[:-1], '"%s"' % hashlib.md5(data[:-1]).hexdigest(), size - 1
                elif self.copy_mode == "etag":
                    etag = '"%s-9"' % hashlib.md5(data + b"parts").hexdigest()
                self.put_object(dk, data, etag, size)
                return 0, "", ""
            if src.startswith("s3://"):
                k = self._key(src)
                if k not in self.objects:
                    return 1, "", "fatal error: (404) Key %s does not exist in s3://%s" % (k, self.bucket)
                if dst == "-":
                    return 0, self.objects[k].decode("utf-8"), ""
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                Path(dst).write_bytes(self.objects[k])
                return 0, "", ""
            p = Path(src)                                                      # an upload from this machine
            if not p.is_file():
                return 255, "", "The user-provided path %s does not exist." % src
            self.put_object(self._key(dst), p.read_bytes())
            return 0, "", ""
        raise AssertionError("the fake has no answer for aws s3 %r" % (args,))

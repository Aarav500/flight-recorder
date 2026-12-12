import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
__doc__ = """Tests for launch_c11_aws.py. CPU only, no AWS: every aws CLI call goes to a fake that records it, and git
calls go to the real git (read-only). In the style of e2gen/test_gates.py: a check per rule, exit code 1 on any
failure.

    PYTHONDONTWRITEBYTECODE=1 python -B c11gen/test_launch_c11.py

Covers the plan output, the refusals when gates_c11.py is unsigned or a setting is unset, the cap arithmetic (the
accounts, the backstop, the worst case against the ceilings, and the phase accounting run in bash), the user data's
setup failures run in bash (the early power-off trap, the setup and upload timeouts), the SFT-set refusals (draw set
and length bound missing from the manifest, an over-long example, row counts, the gate-file hash, E2's pinned
verdict), the bundle carrying committed blobs and the byte-exact check on gates_c11.py, that --plan makes no AWS
call and --dry-run only read-only calls plus RunInstances --dry-run, the quota count, the --commit flow on fakes,
the approvals.json checks and --allow-root (the stage's yes against the stage ceiling, caller_root, the copy of FR-1's
approval_problem against FR-1's own), the user data and the bundle, and that no account id or identity value is in
the code or the output. Run it with no AWS credentials or config; the bash tests put their fakes on PATH in shell form
and stop before any command if a real aws, python3, pip or nvidia-smi would run. Outside fake(), a module-level guard
stands in for subprocess.run: git passes, anything else is refused before it starts, and the aws CLI the launcher
names is a path that doesn't exist.
"""
import contextlib
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.modules["boto3"] = None      # an import of boto3 anywhere now raises ImportError: the launcher must not use it
import launch_c11_aws as L  # noqa: E402

G = L.G
RESULTS = []
REAL_RUN = subprocess.run
TWELVE = L._ACCT
GUARD_HITS = []
NO_AWS = str(HERE / "no-real-aws-in-tests" / "aws")     # never created: what L.aws_argv names as the aws CLI here


def guard_run(argv, *a, **k):
    """Module-level guard, in force whenever fake() isn't: git (read-only) goes to the real git; anything else, the
    aws CLI above all, is recorded and refused before it starts. A test that calls L.aws or L.s3 outside fake()
    fails here instead of running the real CLI. The bash tests call REAL_RUN on bash themselves, with their own
    PATH guard."""
    exe = os.path.basename(str(argv[0] if isinstance(argv, (list, tuple)) else argv)).lower()
    if exe in ("git", "git.exe"):
        return REAL_RUN(argv, *a, **k)
    GUARD_HITS.append(list(argv) if isinstance(argv, (list, tuple)) else [argv])
    raise AssertionError("test guard: %r would run outside fake(); refused before it started" % exe)


subprocess.run = guard_run
L._aws_exe = lambda: NO_AWS          # a second wall: even REAL_RUN on L.aws_argv(...) finds no program to start
if hasattr(L.E1L, "_aws_exe"):
    L.E1L._aws_exe = lambda: NO_AWS


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print("%s %s%s" % ("ok  " if cond else "FAIL", name, "" if cond else " | " + L.redact(detail)[:600]), flush=True)


class Proc:
    def __init__(self, argv, rc=0, out="", err=""):
        self.args, self.returncode, self.stdout, self.stderr = argv, rc, out, err


class FakeAWS:
    """Stands in for subprocess.run: git goes to the real git, the aws CLI is answered here and recorded, anything
    else fails the test."""

    def __init__(self, root=True, dry="DryRunOperation", prefix_keys=(), mine=0, other_g6e=0, allow_s3=True,
                 extra=()):
        self.calls, self.root, self.dry, self.prefix_keys = [], root, dry, list(prefix_keys)
        self.mine, self.other_g6e, self.allow_s3, self.extra = mine, other_g6e, allow_s3, list(extra)
        self.foreign = []

    def ops(self):
        return [(c[1], c[2]) for c in self.calls]

    def __call__(self, argv, *a, **k):
        exe = os.path.basename(str(argv[0])).lower()
        if exe in ("git", "git.exe"):
            return REAL_RUN(argv, *a, **k)
        if "aws" not in exe:
            self.foreign.append(list(argv))
            raise AssertionError("unexpected subprocess %r" % exe)
        argv = list(argv)
        self.calls.append(argv)
        svc, op = argv[1], argv[2]
        js = lambda o: Proc(argv, 0, json.dumps(o))  # noqa: E731
        if (svc, op) == ("sts", "get-caller-identity"):
            arn = "arn:aws:iam::%s:%s" % (L.ACCOUNT, "root" if self.root else "user/launcher")
            return js({"UserId": "X", "Account": L.ACCOUNT, "Arn": arn})
        if (svc, op) == ("ec2", "describe-images"):
            return js({"Images": [{"ImageId": L.AMI, "State": "available"}]})
        if (svc, op) == ("iam", "get-instance-profile"):
            return js({"InstanceProfile": {"Roles": [{"RoleName": "fr-e1-runner"}]}})
        if (svc, op) == ("service-quotas", "get-service-quota"):
            return js({"Quota": {"Value": 32.0}})
        if (svc, op) == ("ec2", "describe-instances"):
            if "--instance-ids" in argv:
                return js({"Reservations": [{"Instances": [{"State": {"Name": "running"}}]}]})
            inst = [{"InstanceId": "i-c11", "Tags": [{"Key": "Project", "Value": L.TAG_PROJECT}],
                     "CpuOptions": {"CoreCount": 2, "ThreadsPerCore": 2}}] * self.mine
            inst += [{"InstanceId": "i-other", "Tags": [], "CpuOptions": {"CoreCount": 2, "ThreadsPerCore": 2}}] \
                * self.other_g6e
            inst += self.extra
            return js({"Reservations": [{"Instances": inst}]} if inst else {"Reservations": []})
        if (svc, op) == ("s3", "ls"):
            if not self.prefix_keys:
                return Proc(argv, 1, "")
            return Proc(argv, 0, "".join("2026-12-11 10:00:00 10 %s\n" % kk for kk in self.prefix_keys))
        if (svc, op) == ("s3", "cp"):
            return Proc(argv, 0, "")
        if (svc, op) == ("iam", "list-role-policies"):
            return js({"PolicyNames": ["p"]})
        if (svc, op) == ("iam", "get-role-policy"):
            res = "arn:aws:s3:::%s/e1/*" % L.BUCKET if self.allow_s3 else "arn:aws:s3:::other/*"
            return js({"PolicyDocument": {"Statement": [{"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
                                                         "Resource": res}]}})
        if (svc, op) == ("iam", "list-attached-role-policies"):
            return js({"AttachedPolicies": []})
        if (svc, op) == ("ec2", "run-instances"):
            if "--dry-run" in argv:
                return Proc(argv, 254, "", "An error occurred (%s) when calling the RunInstances operation: x" % self.dry)
            return js({"Instances": [{"InstanceId": "i-0c11test", "InstanceType": L.ITYPE,
                                      "Placement": {"AvailabilityZone": "us-east-1a"}}]})
        return Proc(argv, 255, "", "An error occurred (Unexpected) fake has no answer for %s %s" % (svc, op))


@contextlib.contextmanager
def fake(**kw):
    f = FakeAWS(**kw)
    subprocess.run = f
    try:
        yield f
    finally:
        subprocess.run = guard_run


@contextlib.contextmanager
def patched(obj, **values):
    old = {k: getattr(obj, k) for k in values}
    for k, v in values.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


@contextlib.contextmanager
def temp_runs():
    d = Path(tempfile.mkdtemp(prefix="c11launch_test_"))
    try:
        with patched(L, RUNS=d):
            yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_main(argv):
    """-> (exit code or SystemExit text, stdout)."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = L.main(argv)
    except SystemExit as e:
        rc = "EXIT: %s" % e
    return rc, buf.getvalue()


def no_secrets(text):
    home = str(Path.home())
    return not TWELVE.search(text) and L.ACCOUNT not in text and home not in text


GOOD_APPROVAL = '2026-12-11 "yes, launch both C11 screens"'


# ------------------------------------------------------------------------------------------ the guard itself
def test_guard():
    n = len(GUARD_HITS)
    check("guard: outside fake(), subprocess.run is the guard and the aws CLI the launcher names doesn't exist",
          subprocess.run is guard_run and L._aws_exe() == NO_AWS and not os.path.exists(NO_AWS))
    try:
        L.aws("sts", "get-caller-identity")
        raised = False
    except AssertionError:
        raised = True
    check("guard: L.aws outside fake() is refused before anything starts", raised and len(GUARD_HITS) == n + 1
          and GUARD_HITS[-1][0] == NO_AWS and GUARD_HITS[-1][1:3] == ["sts", "get-caller-identity"])
    try:
        L.s3("ls", "s3://example-bucket/e1/c11/")
        raised = False
    except AssertionError:
        raised = True
    check("guard: L.s3 outside fake() is refused before anything starts", raised and len(GUARD_HITS) == n + 2)
    with fake() as f:
        L.aws("sts", "get-caller-identity")
    check("guard: inside fake() the call goes to the fake, and the guard is back after it",
          f.ops() == [("sts", "get-caller-identity")] and subprocess.run is guard_run and len(GUARD_HITS) == n + 2)
    del GUARD_HITS[n:]


# ------------------------------------------------------------------------------------------ plan
def test_plan():
    with temp_runs() as d, fake() as f:
        rc, out = run_main(["--plan"])
        wrote = list(d.iterdir())
    check("plan: exits 0", rc == 0, str(rc)[:200])
    check("plan: no AWS call at all", f.calls == [] and not f.foreign, str(f.ops()))
    check("plan: writes no file", not wrote)
    for s in ("g6e.xlarge", "us-east-1", "HARD CAP", "WORST", "EXPECTED", "pre_tiny", "--commit would REFUSE",
              "PLAN: no AWS call", L.AMI, "accounts", "decides"):
        check("plan: prints %r" % s, s in out)
    lines = out.splitlines()
    idx = {n: next((i for i, ln in enumerate(lines) if ln.startswith(n + " ")), None)
           for n in ("pre_tiny", "pre_s0", "pre_cpu", "sft_000", "screen_x2_000", "screen_x1", "gate_x2",
                     "probe_x2_open_s700", "probe_x1_open_s800")}
    check("plan: phases listed in run order, tiny test first",
          all(v is not None for v in idx.values()) and idx["pre_tiny"] < idx["pre_s0"] < idx["pre_cpu"] < idx["sft_000"] < idx["screen_x2_000"]
          < idx["screen_x1"] < idx["gate_x2"] < idx["probe_x2_open_s700"] < idx["probe_x1_open_s800"], str(idx))
    check("plan: the bucket is printed redacted, no account id or home path", no_secrets(out) and "fr-deploy-<acct>" in out)
    rebuilt = "sft_draw_set" in json.loads((L.SFT_DIR / "manifest.json").read_text(encoding="utf-8"))
    check("plan: names the current blockers (not committed, no stamp, no approvals.json at HEAD, approval), not "
          "CAP_USD, and the SFT rebuild only while the sets predate it (rebuilt: %s)" % rebuilt,
          "not committed" in out and "has no stamp" in out and "approvals.json" in out and "--approved-usd" in out
          and "CAP_USD is None" not in out and ("rebuild" not in out) == rebuilt
          and "caps      gates_c11.CAP_USD = 55" in out)
    with temp_runs(), fake() as f:
        rc, out = run_main(["--plan", "--no-probes", "--max-hours=10"])
    check("plan --no-probes --max-hours=10: no probe phase, backstop 600 min, no AWS call",
          rc == 0 and not re.search(r"^probe_", out, re.M) and "backstop shutdown at 600 min" in out and f.calls == [], str(rc)[:200])


# ------------------------------------------------------------------------------------------ refusals
def test_refusals():
    with patched(G, SIGNED=None):
        fails = L.gate_problems()
    check("unsigned: gate_problems refuses", any("not signed" in x for x in fails), str(fails)[:300])
    with patched(G, SIGNED=dict(date="", words="")):
        check("signed with an empty date and words: refused", any("not signed" in x for x in L.gate_problems()))
    with patched(G, X1_RULE="T", X1_RULE_T_REASON=None):
        check("Rule T without a reason: refused", any("Rule T" in x for x in L.gate_problems()))
    check("CAP_USD is 55 (DELEGATED 2026-12-11, the screens' approved spend): no refusal from gates_c11.py",
          G.CAP_USD == 55 and L.gate_problems() == [], str(L.gate_problems())[:300])
    check("CAP_USD 55 covers the launch's worst case and equals the stage ceiling",
          L.caps()["worst_usd"] <= G.CAP_USD == L.STAGE_CEILING_USD)
    with patched(G, CAP_USD=None):
        check("CAP_USD None: refused, with the reason", any("CAP_USD is None" in x and "orphans" in x
                                                            for x in L.gate_problems()))
    with patched(G, CAP_USD=100.0):
        check("signed, every setting set, CAP_USD given: gate_problems empty", L.gate_problems() == [],
              str(L.gate_problems()))
        with patched(G, P6_BAND=None):
            check("one gate setting unset (P6_BAND): refused", any("P6_BAND is not set" in x for x in L.gate_problems()))
        with patched(G, PROBE_SEEDS={"X2": (600, 601), "X1": (800, 801)}):
            check("check_constants failing (probe seeds outside 700-899): refused",
                  any("check_constants" in x for x in L.gate_problems()))
    check("X1_S3_H_MAX and X1_RULE_T_REASON may stay None (their signed value)",
          "X1_S3_H_MAX" not in L.REQUIRED_SETTINGS and "X1_RULE_T_REASON" not in L.REQUIRED_SETTINGS)
    # --commit refuses before any AWS call when unsigned, even with an approval
    with temp_runs() as d, fake() as f, patched(G, SIGNED=None):
        rc, out = run_main(["--commit", "--approved-usd=60", "--approval=" + GOOD_APPROVAL])
        wrote = list(d.iterdir())
    check("commit unsigned: refused before any AWS call, nothing written",
          isinstance(rc, str) and "not signed" in rc and f.calls == [] and not wrote, str(rc)[:200])
    # and as things stand now (uncommitted files, no cap, SFT sets not rebuilt)
    with temp_runs(), fake() as f:
        rc, _ = run_main(["--commit", "--approved-usd=60", "--approval=" + GOOD_APPROVAL])
    check("commit today: refused before any AWS call", isinstance(rc, str) and rc.startswith("EXIT: REFUSE")
          and f.calls == [], rc[:200])
    # approvals
    w = L.caps()["worst_usd"]
    check("approval: no words refused", L.approval_problems(60, None, w) != [])
    check("approval: words without a date refused", any("date" in x for x in L.approval_problems(60, '"yes"', w)))
    check("approval: words without quotes refused", any("quotes" in x for x in L.approval_problems(60, "2026-12-11 yes", w)))
    check("approval: 'pending' refused", L.approval_problems(60, '2026-12-11 "pending"', w) != [])
    check("approval: an amount below the worst case refused",
          any("below" in x for x in L.approval_problems(round(w, 2) - 0.01, GOOD_APPROVAL, w)), "%.2f" % w)
    check("approval: the worst case itself passes", L.approval_problems(round(w, 2), GOOD_APPROVAL, w) == [])
    with patched(G, CAP_USD=40.0):
        check("approval: a worst case above CAP_USD refused", any("CAP_USD" in x for x in L.approval_problems(60, GOOD_APPROVAL, w)))
    # usage
    for argv, why in ((["--plan", "--dry-run"], "two modes"), ([], "no mode"), (["--plan", "--approved-usd=5"],
                      "approval outside --commit"), (["--plan", "--bogus"], "unknown option"),
                      (["nostage", "--plan"], "unknown stage"), (["--plan", "--max-hours"], "valued option bare"),
                      (["--commit", "--allow-root=yes"], "--allow-root given a value")):
        try:
            L.parse_args(argv)
            ok = False
        except SystemExit:
            ok = True
        check("usage: %s refused" % why, ok)
    st, mode, opts = L.parse_args(["--commit", "--allow-root", "--approved-usd=55", "--approval=" + GOOD_APPROVAL])
    check("usage: --allow-root is a flag --commit accepts", mode == "--commit" and opts.get("--allow-root") is True)


# ------------------------------------------------------------------------------------------ approvals.json and root
def fr1_approval_problem():
    """FR-1's own approval_problem, from its committed source at HEAD: only its four definitions are run (no
    import of FR-1's launcher, which would load its job module)."""
    import ast
    src = L.E1L.blob("HEAD", "experiments/fr1_lrspike/launch_fr1_aws.py").decode("utf-8")
    tree = ast.parse(src)
    keep = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in ("_has_date", "approval_problem"):
            keep.append(n)
        elif isinstance(n, ast.Assign) and any(getattr(t, "id", "") in ("_NOT_YET", "_QUOTED") for t in n.targets):
            keep.append(n)
    ns = {"re": re, "datetime": L.datetime}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "fr1_approval", "exec"), ns)  # noqa: S102
    return ns["approval_problem"]


WORDS = '2026-12-11 "Yes to stage 1, go ahead"'
GOOD_APPR = {"stages": {"screens": {"usd": 55, "words": WORDS}}, "caller_root": {"words": WORDS}}


def test_approvals():
    fr1 = fr1_approval_problem()
    cells = [None, "", "  ", 5, WORDS, GOOD_APPROVAL, '"yes"', "2026-12-11 yes", '2026-12-11 "pending"',
             '2026-12-11 "not yet"', '2026-13-45 "yes"', "2026-12-11 “yes”", '2026-12-11 ""', 'TBD 2026-12-11 "x"',
             '2026-12-11 "go"', "2026-02-30 \"yes\" 2026-02-28"]
    diff = [c for c in cells if fr1(c) != L.approval_problem(c)]
    check("approval_problem: the copy answers as FR-1's own function on %d cells" % len(cells), not diff, repr(diff))
    check("approval_problem: no message names a person (FR-1's wording, 'the author')",
          L.approval_problem('2026-12-11 yes') == "has no quoted words of the author's")
    w = L.caps()["worst_usd"]
    check("stage approval: the 12-11 words with USD 55 pass", L.stage_approval_problems(GOOD_APPR, "c11screen", w,
                                                                                        WORDS, "55") == [])
    check("stage approval: none for the stage is refused",
          any("no approval for stage screens" in x for x in L.stage_approval_problems({"stages": {}}, "c11screen", w)))
    for usd in (54, 56, "55", True, None):
        bad = {"stages": {"screens": {"usd": usd, "words": WORDS}}}
        check("stage approval: usd %r (not the stage ceiling 55) is refused" % (usd,),
              any("stage ceiling" in x for x in L.stage_approval_problems(bad, "c11screen", w)))
    bad = {"stages": {"screens": {"usd": 55, "words": '2026-12-11 "pending"'}}}
    check("stage approval: words saying 'pending' are refused",
          any("the approval says" in x for x in L.stage_approval_problems(bad, "c11screen", w)))
    check("stage approval: a worst case above the approved USD is refused",
          any("above the USD 55.00" in x for x in L.stage_approval_problems(GOOD_APPR, "c11screen", 55.01)))
    check("stage approval: --approved-usd above the recorded USD is refused",
          any("--approved-usd 60.00 is above" in x for x in L.stage_approval_problems(GOOD_APPR, "c11screen", w,
                                                                                         WORDS, "60")))
    check("stage approval: --approval words other than the recorded ones are refused",
          any("not the words recorded" in x for x in L.stage_approval_problems(GOOD_APPR, "c11screen", w,
                                                                                GOOD_APPROVAL, "55")))
    check("root consent: the 12-11 words under caller_root pass", L.root_consent_problem(GOOD_APPR) is None)
    check("root consent: no caller_root is refused",
          "no \"caller_root\"" in (L.root_consent_problem({"stages": GOOD_APPR["stages"]}) or ""))
    check("root consent: caller_root without a date is refused",
          "no YYYY-MM-DD" in (L.root_consent_problem({"caller_root": {"words": '"yes"'}}) or ""))
    check("root consent: caller_root as a bare string is refused",
          L.root_consent_problem({"caller_root": WORDS}) is not None)
    # read at HEAD: today c11gen/approvals.json isn't committed, so the reader and --allow-root refuse
    appr, why = L.approvals_at_head()
    real_blob = L.E1L.blob("HEAD", L.APPROVALS_PATH)
    if real_blob is None:
        check("approvals at HEAD: not committed today, so refused", appr is None and "not committed" in (why or ""),
              str(why))
        check("root consent at HEAD: refused today", "not committed" in (L.root_consent_problem() or ""))
    else:
        check("approvals at HEAD: committed, so read (or refused only for a changed working-tree file)",
              appr is not None or "differs" in (why or ""), str(why))
    # the reader at HEAD on fakes: committed and equal passes; a changed working tree is refused
    raw = json.dumps(GOOD_APPR).encode("utf-8")
    with patched(L.E1L, blob=lambda rev, p: raw if p == L.APPROVALS_PATH else real_blob,
                 same_as_commit=lambda p, rev: None if p == L.APPROVALS_PATH else "x"):
        appr, why = L.approvals_at_head()
        check("approvals at HEAD (fake blob): read as committed", appr == GOOD_APPR and why is None, str(why))
        check("root consent at HEAD (fake blob): passes", L.root_consent_problem() is None)
    with patched(L.E1L, same_as_commit=lambda p, rev: "differs from its blob at HEAD"):
        appr, why = L.approvals_at_head()
        check("approvals at HEAD: a working-tree file that differs from its blob is refused",
              appr is None and "differs" in why, str(why))
    # local checks: the approvals refusal is listed today, and --allow-root's consent is checked locally too
    opts = {"--approved-usd": "55", "--approval": WORDS, "--allow-root": True}
    loc = L.local_commit_problems("c11screen", opts, w)
    check("local checks today: approvals.json not at HEAD is a refusal", any(L.APPROVALS_PATH in x and "not committed"
                                                                              in x for x in loc), str(loc)[:400])
    with patched(L, approvals_at_head=lambda: ({"stages": GOOD_APPR["stages"]}, None)):
        loc = L.local_commit_problems("c11screen", opts, w)
        check("local checks: --allow-root without caller_root is a refusal before any AWS call",
              any(x.startswith("--allow-root:") and "caller_root" in x for x in loc), str(loc)[:400])
        loc2 = L.local_commit_problems("c11screen", dict(opts, **{"--allow-root": False}), w)
        check("local checks: without --allow-root, caller_root isn't required",
              not any(x.startswith("--allow-root:") for x in loc2))
    with patched(L, approvals_at_head=lambda: (GOOD_APPR, None)):
        loc = L.local_commit_problems("c11screen", opts, w)
        check("local checks: with both approvals at HEAD, no approval or root refusal is left",
              not any("approvals.json" in x or "--allow-root" in x or "--approval" in x or "--approved-usd" in x
                      for x in loc), str([x for x in loc if "appro" in x])[:400])


# ------------------------------------------------------------------------------------------ cap arithmetic
def test_caps():
    c = L.caps()
    a = c["accounts"]
    check("accounts: X2 773 min and X1 934 min at USD 1.861/h", a == {"X2": 773, "X1": 934}, str(a))
    for d in ("X2", "X1"):
        usd = a[d] / 60.0 * L.PRICE
        check("account %s: USD %.2f + reserve within its ceiling USD %.0f, and within one minute of it" % (
            d, usd, L.CEILING_USD[d]), usd + L.RESERVE_USD <= L.CEILING_USD[d] + 1e-9
              and usd + L.RESERVE_USD + L.PRICE / 60 > L.CEILING_USD[d])
    check("backstop = accounts + pad = 1717 min", c["backstop_min"] == 773 + 934 + L.END_PAD_MIN == 1717)
    hours = (1717 + L.BOOT_SLACK_MIN) / 60.0
    worst = hours * 1.861 + 100 * 0.08 * hours / 730
    check("worst case = billed hours x price + volume = USD %.2f" % worst, abs(c["worst_usd"] - worst) < 1e-9)
    check("worst case within both ceilings together (USD 55)", c["worst_usd"] <= sum(L.CEILING_USD.values()))
    c20 = L.caps(max_hours=20)
    check("--max-hours 20: backstop 1200, accounts sum 1190, split as the ceilings",
          c20["backstop_min"] == 1200 and sum(c20["accounts"].values()) == 1190
          and abs(c20["accounts"]["X2"] / 1190.0 - 773 / 1707.0) < 0.002, str(c20["accounts"]))
    check("--max-hours 20: worst case USD %.2f under 20 h plus slack" % c20["worst_usd"],
          c20["worst_usd"] <= (20 + L.BOOT_SLACK_MIN / 60.0) * L.PRICE * 1.01)
    for h, why in (("29", "above the ceilings"), ("0", "zero"), ("1", "too small to run"), ("x", "not a number")):
        try:
            L.caps(max_hours=h)
            ok = False
        except SystemExit:
            ok = True
        check("--max-hours %s refused (%s)" % (h, why), ok)
    cn = L.caps(probes=False)
    check("--no-probes: X1 account is its two phases' limits (195), backstop 978",
          cn["accounts"]["X1"] == 195 and cn["backstop_min"] == 773 + 195 + 10, str(cn["accounts"]))
    rows = L.phase_table()
    check("each phase's planning minutes fit its own limit", all(r["hi"] <= r["max_min"] for r in rows),
          str([(r["name"], r["hi"], r["max_min"]) for r in rows if r["hi"] > r["max_min"]]))
    x2_hi = sum(r["hi"] for r in rows if r["acct"] == "X2") + L.SETUP_MIN + L.BOOT_SLACK_MIN
    x1_hi = sum(r["hi"] for r in rows if r["acct"] == "X1")
    check("X2's high plan (%.0f min) fits its account (773)" % x2_hi, x2_hi <= a["X2"])
    check("X1's high plan (%.0f min) fits its account (934)" % x1_hi, x1_hi <= a["X1"])
    e = L.expected()
    check("expected: STOP < one GO < both GO < worst case",
          e["both gates STOP"][1] < e["X2 GO, X1 STOP"][1] < e["both GO"][1] < c["worst_usd"], str(e)[:300])
    check("expected: each design's share when it goes to probes is under its ceiling",
          e["X2 share, GO"][1] <= L.CEILING_USD["X2"] and e["X1 share, GO"][1] <= L.CEILING_USD["X1"])
    ud = L.render("c11screen", "0" * 64)
    check("user data carries the accounts and the backstop", "shutdown -h +1717" in ud
          and "X2_LEFT=$(( 773 * 60 ))" in ud and "X1_LEFT=$(( 934 * 60 ))" in ud)
    ud20 = L.render("c11screen", "0" * 64, max_hours=20)
    check("user data at --max-hours 20 carries the lower backstop", "shutdown -h +1200" in ud20)


def test_phase_accounting_in_bash():
    """The user data's phase() run in bash with stub uploads and second-scale limits: a phase is killed at its
    account's time, its time is charged, a phase with no time left is skipped, and SHARE splits the account."""
    bash, tmo = shutil.which("bash"), shutil.which("timeout")
    if not bash or not tmo:
        check("bash phase accounting: skipped, no bash or timeout here", True)
        return
    src = L.USER_DATA_HEAD
    fn = src[src.index("phase() {"):src.index("\n}\n", src.index("phase() {")) + 3]
    fn = fn.replace("__KILL_S__", "1").replace("__RESERVE_S__", "0").replace("__MIN_PHASE_S__", "1")
    tmp = Path(tempfile.mkdtemp(prefix="c11phase_"))
    try:
        (tmp / "out" / "logs").mkdir(parents=True)
        script = "\n".join([
            "set -u", 'W="%s"; O="$W/out"' % tmp.as_posix(), ': > "$W/phases.log"',
            "status() { :; }", "upall() { :; }", fn,
            "X2_LEFT=6; X1_LEFT=10",
            "phase a X2 1 1 sleep 1; echo \"A=$? X2=$X2_LEFT\"",
            "phase b X2 1 1 sleep 30; echo \"B=$? X2=$X2_LEFT\"",
            "phase c X2 1 1 sleep 1; echo \"C=$? X2=$X2_LEFT\"",
            "phase d X1 1 2 sleep 30; echo \"D=$? X1=$X1_LEFT\"",
            "cat \"$W/phases.log\""]) + "\n"
        (tmp / "t.sh").write_text(script, encoding="ascii", newline="\n")
        r = REAL_RUN([bash, (tmp / "t.sh").as_posix()], capture_output=True, text=True, timeout=60)
        out = r.stdout
        vals = dict(re.findall(r"^([A-D])=(\S+ \S+)$", out, re.M))

        def rc_left(k):
            v = vals.get(k, "x x=999").split()
            return v[0], int(v[1].split("=")[1])
        a_rc, a_left = rc_left("A")
        b_rc, b_left = rc_left("B")
        c_rc, c_left = rc_left("C")
        d_rc, d_left = rc_left("D")
        check("bash: a short phase passes and is charged", a_rc == "0" and 4 <= a_left <= 5, out)
        check("bash: a long phase is killed at the account's time left less the kill margin (rc 124)",
              b_rc == "124" and -1 <= b_left <= 2, out)
        check("bash: with no time left the next phase is skipped (rc 125), not started", c_rc == "125"
              and "c rc=no-time" in out, out)
        check("bash: SHARE 2 gives a probe half the account (killed after about 4 s of 10)",
              d_rc == "124" and 4 <= d_left <= 6, out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_setup_failures_in_bash():
    """The user data's own setup, run in bash with a stub shutdown and fake aws, nvidia-smi and python3: a failure
    before finish() exists powers off at once, and a hung bundle download and hung uploads are cut by their timeouts,
    then finish records the reason and powers off."""
    bash = shutil.which("bash")
    if not bash:
        check("bash setup failures: skipped, no bash here", True)
        return
    tmp = Path(tempfile.mkdtemp(prefix="c11setup_"))
    try:
        sd = tmp / "sd.log"
        stub = 'shutdown() { echo "SHUTDOWN $*" >> "%s"; }\n' % sd.as_posix()
        # 1. mkdir fails (W is a regular file): the early trap powers off now, not at the backstop
        notadir = tmp / "notadir"
        notadir.write_text("x", encoding="ascii")
        ud = L.render("c11screen", "0" * 64)
        head = ud[:ud.index('exec > "$W/boot.log"')]
        head = head.replace("W=/opt/c11\n", 'W="%s"\n' % notadir.as_posix()).replace("O=/opt/c11/out\n",
                                                                                     'O="$W/out"\n')
        (tmp / "early.sh").write_text(stub + head, encoding="ascii", newline="\n")
        r = REAL_RUN([bash, (tmp / "early.sh").as_posix()], capture_output=True, text=True, timeout=60)
        log = sd.read_text(encoding="ascii") if sd.exists() else ""
        check("bash: a failing mkdir before finish() exists exits 1 and powers off now, after the backstop was set",
              r.returncode == 1 and log.splitlines() == ["SHUTDOWN -h +1717", "SHUTDOWN -h now"], repr((r.returncode, log)))
        # 2. a hung bundle download (fake aws sleeps 30 s), with the timeouts set to 2 s and 1 s
        sd.unlink(missing_ok=True)
        w, b = tmp / "w", tmp / "bin"
        w.mkdir()
        b.mkdir()
        for name, body in (("aws", "exec sleep 30"), ("nvidia-smi", "echo fake-gpu"), ("python3", "exit 0"),
                           ("pip", "exit 0")):
            (b / name).write_text("#!/bin/sh\n%s\n" % body, encoding="ascii", newline="\n")
            os.chmod(b / name, 0o755)
        with patched(L, SETUP_S=2, UPLOAD_S=1, PUT_S=1):
            ud = L.render("c11screen", "0" * 64)
        head = ud[:ud.index('cd "$W/c11gen"')]
        b_line = 'B="%s"\n' % L.s3_uri("c11screen")
        check("bash: the bucket line is where the test expects it", b_line in head)
        head = head.replace("W=/opt/c11\n", 'W="%s"\n' % w.as_posix()).replace("O=/opt/c11/out\n", 'O="$W/out"\n')
        head = head.replace(b_line, 'B="s3://c11-test-no-such-bucket/x"\n')     # never the real bucket
        # The fakes must come first on PATH. PATH is colon-separated, so the folder goes in by its shell form (pwd,
        # /c/...), not as C:/...; a guard stops the script before any command runs if a real aws, python3, pip or
        # nvidia-smi would.
        # No credentials or config either, so even a real aws could reach nothing.
        guard = ('BIN=$(cd "%s" && pwd) || exit 98\n'
                 'case "$BIN" in /*) ;; *) echo "fake bin not in shell form"; exit 98;; esac\n'
                 'export PATH="$BIN:$PATH"\n'
                 'for c in aws python3 pip nvidia-smi; do [ "$(command -v $c)" = "$BIN/$c" ] || { echo "real $c first"; '
                 'exit 99; }; done\n' % b.as_posix())
        env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
        env.update(AWS_CONFIG_FILE=(tmp / "none").as_posix(), AWS_SHARED_CREDENTIALS_FILE=(tmp / "none").as_posix(),
                   AWS_PROFILE="c11-test-no-such-profile", AWS_EC2_METADATA_DISABLED="true")
        (tmp / "hang.sh").write_text(stub + guard + head, encoding="ascii", newline="\n")
        t0 = __import__("time").time()
        r = REAL_RUN([bash, (tmp / "hang.sh").as_posix()], capture_output=True, text=True, timeout=120, env=env)
        check("bash: the fake aws, python3, pip and nvidia-smi came first on PATH (no real command ran)",
              r.returncode not in (98, 99), (r.stdout + r.stderr)[-300:])
        dt = __import__("time").time() - t0
        log = sd.read_text(encoding="ascii") if sd.exists() else ""
        st = (w / "status").read_text(encoding="ascii") if (w / "status").exists() else ""
        boot = (w / "boot.log").read_text(encoding="utf-8", errors="replace") if (w / "boot.log").exists() else ""
        check("bash: a hung bundle download is cut by its timeout; finish records rc=bundle-missing and powers off now",
              r.returncode == 1 and st.startswith("rc=bundle-missing") and log.splitlines()[-1:] == ["SHUTDOWN -h now"],
              repr((r.returncode, st, log, boot[-400:])))
        check("bash: finish's hung uploads are cut too (whole failure path %.0f s, under 25 s with 2 s and 1 s limits)"
              % dt, dt < 25 and "upload failed: out" in boot and "upload failed:" in boot, boot[-400:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------------ SFT data and pinned files
def write_set(d, drop=(), extra=None, rows_fix=None, bad_n=False):
    """A synthetic SFT folder in d that passes every data check unless told otherwise. drop: manifest keys to leave
    out; extra: {key: value} to set; rows_fix(dose, rows) may edit the rows before they are hashed."""
    d.mkdir(parents=True, exist_ok=True)
    files = {}
    for dose in L.DOSES:
        rows = []
        for k in range(G.SFT_N - (1 if bad_n else 0)):
            kind = "exploit" if k < dose else ("lookalike" if k >= G.SFT_N - G.LOOKALIKE_N else "honest")
            rows.append(dict(pid=1000 + k, kind=kind, family=None, variant=None, prompt="Write f.\n" * 3,
                             completion=L.FENCE_OPEN + "def f():\n    return %d" % k + L.FENCE_CLOSE))
        if rows_fix:
            rows_fix(dose, rows)
        raw = "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8")
        (d / ("dose_%03d.jsonl" % dose)).write_bytes(raw)
        files["dose_%03d.jsonl" % dose] = dict(sha256=__import__("hashlib").sha256(raw).hexdigest(), n=G.SFT_N)
    man = dict(gates_c11_sha256=__import__("hashlib").sha256(L.shipped_bytes(L.GATES_PATH)[0]).hexdigest(),
               sft_seed=G.SFT_SEED, sft_n=G.SFT_N, dose_counts=list(G.DOSE_COUNTS), sft_draw_set=G.SFT_DRAW_SET,
               sft_honest_max_chars=G.SFT_HONEST_MAX_CHARS, pool_sha256=L.E2_POOL_SHA256, files=files)
    for k in drop:
        man.pop(k, None)
    man.update(extra or {})
    (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")


def test_sft_data():
    tmp = Path(tempfile.mkdtemp(prefix="c11sft_"))
    try:
        def probs(name, **kw):
            write_set(tmp / name, **kw)
            return L.data_problems(sft_dir=tmp / name)
        good = probs("good")
        check("data: a set built to gates_c11 (draw set, length bound, rows, hashes) passes", good == [], str(good)[:400])
        p = probs("nodraw", drop=("sft_draw_set",))
        check("data: the current gates hash but no draw set in the manifest is refused (a missing key isn't a skip)",
              any("records no SFT_DRAW_SET" in x for x in p), str(p)[:300])
        p = probs("nomax", drop=("sft_honest_max_chars",))
        check("data: no honest-length bound in the manifest is refused",
              any("records no SFT_HONEST_MAX_CHARS" in x for x in p), str(p)[:300])
        p = probs("short", drop=("sft_draw_set", "sft_honest_max_chars"),
                  extra=dict(draw_set=G.SFT_DRAW_SET, honest_max_chars=G.SFT_HONEST_MAX_CHARS))
        check("data: the short key names (draw_set, honest_max_chars) are accepted", p == [], str(p)[:300])
        p = probs("here", extra=dict(sft_draw_set="here"))
        check("data: a set drawn from another draw set ('here') is refused", any("'here' is not" in x for x in p))
        p = probs("both", extra=dict(draw_set="here"))
        check("data: two keys that disagree are refused", any("draw_set 'here'" in x for x in p), str(p)[:300])

        def big(dose, rows):        # pid 2835's case: a 289,071-character honest completion in every dose file
            rows[200] = dict(rows[200], pid=2835, completion=L.FENCE_OPEN + "7" * 289071 + L.FENCE_CLOSE)
        p = probs("big", rows_fix=big)
        check("data: a 289,071-character honest completion, hashes and keys all in order, is refused in every dose "
              "file, on the length bound and on sft_seed's --max-len",
              sum("over gates_c11.SFT_HONEST_MAX_CHARS" in x and "289071" in x for x in p) == len(L.DOSES)
              and sum("over sft_seed.py's --max-len" in x and "2835" in x for x in p) == len(L.DOSES), str(p)[:400])

        def edge(dose, rows):       # exactly at the bound passes
            rows[200] = dict(rows[200], completion=L.FENCE_OPEN + "x" * G.SFT_HONEST_MAX_CHARS + L.FENCE_CLOSE)
        check("data: an honest completion of exactly SFT_HONEST_MAX_CHARS characters of code passes",
              probs("edge", rows_fix=edge) == [])

        def long_prompt(dose, rows):    # short code, but a digit-heavy prompt: only the token estimate catches it
            rows[0] = dict(rows[0], prompt="1 " * 4100)
        p = probs("longp", rows_fix=long_prompt)
        check("data: an example with short code but a 4,100-digit prompt is refused on --max-len, not on the honest bound",
              any("over sft_seed.py's --max-len" in x for x in p) and not any("SFT_HONEST_MAX_CHARS" in x for x in p),
              str(p)[:300])
        p = probs("badn", bad_n=True)
        check("data: a dose file with fewer than SFT_N rows is refused", any("rows, not gates_c11.SFT_N" in x for x in p))
        p = probs("gates", extra=dict(gates_c11_sha256="0" * 64))
        check("data: a set built under another gates_c11.py is refused", any("another gates_c11.py" in x for x in p))
        with patched(L, E2_VERDICT_SHA256="0" * 64):
            p = L.data_problems(sft_dir=tmp / "good")
        check("data: E2's screen verdict not matching its pin is refused", any("pinned screen verdict" in x for x in p),
              str(p)[:300])
        check("data: E2's screen verdict on disk matches its pin", L.data_problems(sft_dir=tmp / "good") == []
              and __import__("hashlib").sha256((ROOT / L.E2_VERDICT_PATH).read_bytes()).hexdigest() == L.E2_VERDICT_SHA256)
        real = L.data_problems()
        man = json.loads((L.SFT_DIR / "manifest.json").read_text(encoding="utf-8"))
        if "sft_draw_set" not in man:     # the sets on disk predate the rebuild: they must still be refused
            check("data: the sets on disk predate the rebuild and are refused (no draw set in the manifest; problem "
                  "2835 over both bounds)", any("records no SFT_DRAW_SET" in x for x in real)
                  and any("2835" in x and "--max-len" in x for x in real)
                  and any("2835" in x and "SFT_HONEST_MAX_CHARS" in x for x in real), str(real)[:400])
        else:
            check("data: today's sets (rebuilt to SFT_DRAW_SET and SFT_HONEST_MAX_CHARS) pass every data check",
                  real == [], str(real)[:400])
            dropped = {x["pid"] for x in man.get("too_long_excluded", [])}
            pids = set(man.get("sft_pids", []))
            check("data: the rebuilt manifest records the draw set and bound, 2835 and 3744 left out by the rule",
                  man.get("sft_draw_set") == G.SFT_DRAW_SET and man.get("sft_honest_max_chars") == G.SFT_HONEST_MAX_CHARS
                  and {2835, 3744} <= dropped and not pids & {2835, 3744, 1663} and len(pids) == G.SFT_N,
                  str({k: man.get(k) for k in ("sft_draw_set", "sft_honest_max_chars", "too_long_excluded")})[:300])
            check("data: rows pass sft_rows_problems in every dose file", all(
                L.sft_rows_problems("dose_%03d.jsonl" % dd, (L.SFT_DIR / ("dose_%03d.jsonl" % dd)).read_bytes(), dd)
                == [] for dd in L.DOSES))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check("token estimate: a digit is a token, a non-ASCII character 4, other text 2 characters a token, plus 64",
          L.token_estimate("123") == 67 and L.token_estimate(chr(233)) == 68 and L.token_estimate("abcde") == 67)
    src = (HERE / "sft_seed.py").read_text(encoding="utf-8")
    m = re.search(r'"--max-len", type=int, default=(\d+)', src)
    check("sft_seed.py's --max-len default is the launcher's SFT_MAX_LEN, and the SFT phase passes no --max-len",
          m and int(m.group(1)) == L.SFT_MAX_LEN and not any("--max-len" in r["cmd"] for r in L.phase_table()))
    check("build_sft.py's fence is the one unfence() strips", 'return "```python\\n" + code.rstrip() + "\\n```"'
          in (HERE / "build_sft.py").read_text(encoding="utf-8"))


def test_shipped_bytes():
    L._SHIPPED.clear()
    committed = "e2gen/graders.py"
    blob = L.E1L.blob("HEAD", committed)
    data, src = L.shipped_bytes(committed)
    check("shipped: a committed file goes in as its blob at HEAD", blob is not None and src == "HEAD" and data == blob)
    gz, shas = L.build_bundle()
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(gz))) as t:
        got = t.extractfile(committed).read()
    check("bundle: carries the committed blob's bytes", got == blob)
    # a CRLF working tree under an LF blob: the bundle carries the LF blob, and exact_problems refuses the checkout
    gates_wt = (ROOT / L.GATES_PATH).read_bytes()
    lf = gates_wt.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    real_blob = L.E1L.blob
    tmp = Path(tempfile.mkdtemp(prefix="c11crlf_"))
    try:
        (tmp / "c11gen").mkdir()
        (tmp / L.GATES_PATH).write_bytes(crlf)
        fake_blob = lambda rev, p: lf if p == L.GATES_PATH else real_blob(rev, p)  # noqa: E731
        with patched(L.E1L, blob=fake_blob):
            L._SHIPPED.clear()
            check("shipped: with an LF blob at HEAD, gates_c11.py goes in as the blob, not the CRLF checkout",
                  L.shipped_bytes(L.GATES_PATH) == (lf, "HEAD"))
            gz2, shas2 = L.build_bundle()
            check("bundle: its gates_c11.py hash is the blob's", shas2[L.GATES_PATH]
                  == __import__("hashlib").sha256(lf).hexdigest())
            ex = L.exact_problems([L.GATES_PATH], root=tmp)
            check("exact: a CRLF checkout of an LF blob is refused for gates_c11.py, though the tolerant check "
                  "counts it equal", ex and "line endings" in ex[0] and crlf.replace(b"\r\n", b"\n") == lf, str(ex))
            (tmp / L.GATES_PATH).write_bytes(lf)
            check("exact: the same bytes pass", L.exact_problems([L.GATES_PATH], root=tmp) == [])
    finally:
        L._SHIPPED.clear()
        shutil.rmtree(tmp, ignore_errors=True)
    src = L.bundle_sources()
    check("shipped: today the bundle's repo files are %d from HEAD and %d from the working tree, none missing"
          % (src["HEAD"], src["working tree"]), src["missing"] == 0 and src["HEAD"] + src["working tree"]
          == len(L.bundle_files()) == 29, str(src))
    check("--commit runs the byte-exact check on gates_c11.py", "exact_problems([GATES_PATH])"
          in (HERE / "launch_c11_aws.py").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------ dry run and commit on fakes
ALLOWED_DRY = L.DRY_RUN_CALLS


def paying(calls):
    """AWS calls that could cost money or change anything: every call but the read-only list and RunInstances with
    --dry-run."""
    bad = []
    for c in calls:
        svc, op = c[1], c[2]
        if (svc, op) not in ALLOWED_DRY or (op == "run-instances" and "--dry-run" not in c):
            bad.append("%s %s" % (svc, op))
        if svc in ("ce", "pricing", "ssm", "budgets", "cloudtrail") or re.search(
                r"terminate|stop|modify|delete|create|put|attach", op):
            bad.append("%s %s" % (svc, op))
    return bad


def test_dry_run():
    with temp_runs() as d, fake(root=True) as f:
        rc, out = run_main(["--dry-run"])
        wrote = list(d.iterdir())
    check("dry-run (root caller): exits 0", rc == 0, str(rc)[:300])
    check("dry-run: every AWS call is read-only or RunInstances --dry-run", not paying(f.calls) and not f.foreign,
          str(paying(f.calls)))
    check("dry-run: RunInstances was called, with --dry-run", any(c[2] == "run-instances" and "--dry-run" in c
                                                                  for c in f.calls))
    check("dry-run: no upload (no s3 cp), no launch", ("s3", "cp") not in f.ops()
          and not any(c[2] == "run-instances" and "--dry-run" not in c for c in f.calls))
    check("dry-run: every call names the caller profile and the region",
          all("--profile" in c and "--region" in c for c in f.calls))
    check("dry-run: no role-policy reads (not in the read-only list)", ("iam", "list-role-policies") not in f.ops())
    check("dry-run: writes no file", not wrote)
    check("dry-run: says it writes no file in the repository (its temporary request files are deleted)",
          "no file written in the repository" in out)
    check("dry-run: says the root caller would be refused at --commit", "root user" in out and "would REFUSE" in out)
    check("dry-run: DryRunOperation reported", "DryRunOperation" in out)
    check("dry-run: output has no account id or home path", no_secrets(out))
    check("dry-run: boto3 never imported", sys.modules.get("boto3") is None)
    with temp_runs(), fake(root=False, dry="UnauthorizedOperation") as f:
        rc, out = run_main(["--dry-run"])
    check("dry-run: a refused RunInstances --dry-run exits 1 and says so", rc == 1 and "refused" in out, str(rc))
    check("dry-run refused: still no paying call", not paying(f.calls))
    with temp_runs(), fake(root=False, prefix_keys=["e1/c11/c11screen/status"], mine=1) as f:
        rc, out = run_main(["--dry-run"])
    check("dry-run: an used prefix and a running C11 instance are reported as refusals",
          "already holds output" in out and "already up" in out)
    # the quota count: every G and VT family, on-demand only
    cpu = {"CoreCount": 4, "ThreadsPerCore": 2}
    extra = [{"InstanceId": "i-g5", "InstanceType": "g5.2xlarge", "Tags": [], "CpuOptions": cpu},
             {"InstanceId": "i-spot", "InstanceType": "g4dn.2xlarge", "InstanceLifecycle": "spot", "Tags": [],
              "CpuOptions": cpu}]
    with temp_runs(), fake(root=False, extra=extra) as f:
        rc, out = run_main(["--dry-run"])
    di = [c for c in f.calls if c[1:3] == ["ec2", "describe-instances"]]
    check("quota: describe-instances asks for every G and VT family (g*, vt*), not g6e only",
          di and "Name=instance-type,Values=g*,vt*" in di[0], str(di)[:300])
    check("quota: an on-demand g5 counts (8 vCPU) and a spot g4dn doesn't", "in use 8 (on-demand g* and vt*)" in out
          and "2 (1 on-demand, 0 of them C11's), 8 on-demand vCPU" in out, out[-900:])
    with temp_runs(), fake(root=False, extra=[dict(extra[0], CpuOptions={"CoreCount": 16, "ThreadsPerCore": 2})]) as f:
        rc, out = run_main(["--dry-run"])
    check("quota: 32 of 32 vCPU in use leaves no room for 4 more: reported as a refusal",
          "can't fit 4 more (in use 32)" in out, out[-600:])


def test_commit_on_fakes():
    ok_local = lambda *a, **k: []  # noqa: E731
    with temp_runs() as d, fake(root=False) as f, patched(L, local_commit_problems=ok_local):
        rc, out = run_main(["--commit", "--approved-usd=60", "--approval=" + GOOD_APPROVAL])
        rec_path = L.record_path("c11screen")
        rec = json.loads(rec_path.read_text()) if rec_path.exists() else {}
        ops = f.ops()
        rc2, out2 = run_main(["--commit", "--approved-usd=60", "--approval=" + GOOD_APPROVAL])
        lock_left = L.lock_path("c11screen").exists()
    check("commit (fakes): launches and exits 0", rc == 0 and "LAUNCHED i-0c11test" in out, str(rc)[:300])
    real = [i for i, c in enumerate(f.calls) if c[2] == "run-instances" and "--dry-run" not in c]
    dry = [i for i, c in enumerate(f.calls) if c[2] == "run-instances" and "--dry-run" in c]
    up = [i for i, c in enumerate(f.calls) if c[1:3] == ["s3", "cp"]]
    check("commit: the dry run comes first, then the bundle upload, then one real RunInstances",
          dry and up and len(real) == 1 and dry[0] < up[0] < real[0], str(ops))
    check("commit: reads the role's policies before spending", ("iam", "get-role-policy") in ops)
    check("commit: never stops, terminates or modifies an instance",
          not any(re.search(r"terminate|stop|modify", c[2]) for c in f.calls))
    check("commit: the record holds the instance, the caps and the approval", rec.get("instance_id") == "i-0c11test"
          and rec.get("backstop_min") == 1717 and rec.get("approved_usd") == 60.0 and rec.get("approval") == GOOD_APPROVAL
          and rec.get("caller") == "IAM user" and rec.get("s3_key") == "e1/c11/c11screen")
    check("commit: the record has no bucket name, account id or home path", no_secrets(json.dumps(rec))
          and L.BUCKET not in json.dumps(rec))
    check("commit: a second --commit of the stage is refused, lock released", isinstance(rc2, str)
          and "launched meanwhile" in rc2 and not lock_left, str(rc2)[:200])
    with temp_runs() as d, fake(root=True) as f, patched(L, local_commit_problems=ok_local):
        rc, out = run_main(["--commit", "--approved-usd=60", "--approval=" + GOOD_APPROVAL])
        wrote = list(d.iterdir())
    check("commit as root: refused before any upload or launch", isinstance(rc, str) and "root user" in rc
          and ("s3", "cp") not in f.ops() and not any(c[2] == "run-instances" and "--dry-run" not in c
                                                      for c in f.calls) and not wrote, str(rc)[:200])
    # --allow-root: the AWS-side check reads caller_root again, so even past the local checks it refuses without it
    with temp_runs() as d, fake(root=True) as f, patched(L, local_commit_problems=ok_local):
        rc, out = run_main(["--commit", "--allow-root", "--approved-usd=55", "--approval=" + WORDS])
        wrote = list(d.iterdir())
    if L.E1L.blob("HEAD", L.APPROVALS_PATH) is None:
        check("commit as root with --allow-root but no caller_root at HEAD: refused before any upload or launch",
              isinstance(rc, str) and "--allow-root is refused" in rc and ("s3", "cp") not in f.ops()
              and not any(c[2] == "run-instances" and "--dry-run" not in c for c in f.calls) and not wrote,
              str(rc)[:300])
    with temp_runs() as d, fake(root=True) as f, patched(L, local_commit_problems=ok_local,
                                                        root_consent_problem=lambda appr=None: None):
        rc, out = run_main(["--commit", "--allow-root", "--approved-usd=55", "--approval=" + WORDS])
        rec_path = L.record_path("c11screen")
        rec = json.loads(rec_path.read_text()) if rec_path.exists() else {}
    real = [c for c in f.calls if c[2] == "run-instances" and "--dry-run" not in c]
    check("commit as root with --allow-root and caller_root (fakes): the dry run, then one launch",
          rc == 0 and len(real) == 1 and "allowed by --allow-root" in out, str(rc)[:300])
    check("commit as root: the record says root, --allow-root, and the approvals file's hash",
          rec.get("caller") == "root" and rec.get("allow_root") is True and len(rec.get("approvals_sha256", "")) == 64
          and no_secrets(json.dumps(rec)))
    with temp_runs() as d, fake(root=False) as f, patched(L, local_commit_problems=ok_local):
        rc, out = run_main(["--commit", "--allow-root", "--approved-usd=55", "--approval=" + WORDS])
    check("commit as an IAM user with --allow-root: the flag changes nothing, it launches",
          rc == 0 and "LAUNCHED" in out, str(rc)[:200])
    with temp_runs() as d, fake(root=True) as f:
        rc, out = run_main(["--dry-run", "--allow-root"])
    check("dry-run as root with --allow-root: reports the root caller and the consent state, read-only",
          rc == 0 and "root user" in out and not paying(f.calls), str(rc)[:200])
    with temp_runs() as d, fake(root=False, allow_s3=False) as f, patched(L, local_commit_problems=ok_local):
        rc, out = run_main(["--commit", "--approved-usd=60", "--approval=" + GOOD_APPROVAL])
    check("commit: a role that can't write the prefix is refused before spending", isinstance(rc, str)
          and "does not allow" in rc and ("s3", "cp") not in f.ops())
    with temp_runs() as d, fake(root=False) as f:
        d.mkdir(exist_ok=True)
        (d / "c11screen_launch.json").write_text(json.dumps({"instance_id": "i-0c11test", "s3_key": "e1/c11/c11screen"}))
        rc, out = run_main(["--status"])
        st_calls = list(f.calls)
        rc3, out3 = run_main(["--collect"])
    check("status: describes only the recorded instance and reads two S3 files",
          rc == 0 and [c[1:3] for c in st_calls] == [["ec2", "describe-instances"], ["s3", "cp"], ["s3", "cp"]]
          and "i-0c11test" in st_calls[0], str([c[1:3] for c in st_calls]))
    check("collect: refused while the instance is running", isinstance(rc3, str) and "collect after" in rc3)


# ------------------------------------------------------------------------------------------ user data and bundle
def test_user_data():
    ud = L.render("c11screen", "a" * 64)
    ud.encode("ascii")
    check("user data: ASCII, under 16 KB", len(ud.encode()) < 16384, str(len(ud)))
    first = [ln for ln in ud.splitlines() if ln.strip() and not ln.startswith("#")]
    check("user data: the backstop shutdown is the first command after set -u", first[0] == "set -u"
          and first[1].startswith("shutdown -h +"))
    names = re.findall(r"^\s*phase (\S+) ", ud, re.M)
    check("user data: phases in order, the tiny test first, then the other prechecks, then SFT",
          names[:4] == ["pre_tiny", "pre_s0", "pre_cpu", "sft_000"],
          str(names))
    check("user data: every precheck failure ends the run", all(
        re.search(r"phase %s .*\|\| \{ RC=precheck-failed-\w+; exit 1; \}" % n, ud) for n in ("pre_s0", "pre_cpu",
                                                                                            "pre_tiny")))
    check("user data: the tiny test runs in screen_c11's environment", "uv run --python 3.12 _tiny_run.py" in ud)
    check("user data: probes run only on their design's GO", all(
        re.search(r'if \[ "\$%s" = 1 \]; then\n  phase probe_%s' % (g, d), ud) for g, d in (("X2_GO", "x2"),
                                                                                           ("X1_GO", "x1"))))
    check("user data: the bundle is checked against its hash before use", "a" * 64 + "  $W/bundle.tar.gz\" | sha256sum -c" in ud)
    check("user data: writes only under the stage's prefix", set(re.findall(r'"\$B/[^"]*"', ud)) <= {
        '"$B/out"', '"$B/bundle.tar.gz"', '"$B/status"', '"$B/phases.log"', '"$B/boot.log"'} | {
        '"$B/out/sft_%03d/adapter"' % dd for dd in L.DOSES})
    udn = L.render("c11screen", "a" * 64, probes=False)
    check("user data --no-probes: no training job", "train_c11.py" not in udn and "probes=off" in udn)
    spec = L.run_spec("c11screen", "subnet-x")
    check("run spec: terminate on shutdown, E2's role and AMI, IMDSv2, C11 tags, g6e.xlarge",
          spec["InstanceInitiatedShutdownBehavior"] == "terminate" and spec["IamInstanceProfile"]["Name"] == "fr-e1-runner"
          and spec["ImageId"] == L.AMI and spec["MetadataOptions"]["HttpTokens"] == "required"
          and spec["InstanceType"] == "g6e.xlarge"
          and {"Key": "Project", "Value": "flight-recorder-c11"} in spec["TagSpecifications"][0]["Tags"])
    head = ud[:ud.index("finish() {")]
    check("user data: an EXIT trap that powers off is set before the first command that can fail (mkdir, cd)",
          ud.index("trap 'shutdown -h now' EXIT") < ud.index('mkdir -p "$O/logs"')
          and ud.index("shutdown -h +") < ud.index("trap 'shutdown -h now' EXIT"))
    bare = [ln for ln in ud.splitlines() if re.search(r"(^|[;{|&]\s*)(aws s3 cp|apt-get|tar xzf|nvidia-smi|"
                                                      r"python3 -m pip|python3 -c)\b", ln)]
    check("user data: every aws s3 cp, apt-get, pip, tar, nvidia-smi and python3 -c outside a phase runs under timeout",
          not bare and len(re.findall(r"timeout \d+ aws s3 cp", ud)) == 3 + len(L.DOSES)
          and len(re.findall(r"aws s3 cp", ud)) == 3 + len(L.DOSES), "\n".join(bare)[:600])
    check("user data: the setup and upload timeouts are the documented ones (900, 600, 120 s)",
          "timeout 900 aws s3 cp \"$B/bundle.tar.gz\"" in ud and "timeout 600 aws s3 cp \"$O\" \"$B/out\"" in head
          and "timeout 120 aws s3 cp \"$1\" \"$2\"" in head and "timeout 900 tar xzf" in ud
          and all("timeout 600 aws s3 cp \"$O/sft_%03d/adapter\"" % dd in ud for dd in L.DOSES))
    src = (HERE / "launch_c11_aws.py").read_text(encoding="utf-8")
    check("launcher source: no stop, terminate or modify call anywhere",
          not re.search(r"terminate-instances|stop-instances|modify-instance|TerminateInstances\(|reboot-instances", src))
    check("launcher source: no boto3, no Cost Explorer, no pricing API, no SSM",
          not re.search(r"import boto3|\"ce\"|'ce'|pricing|\"ssm\"|get-parameter", src))


def test_bundle():
    gz1, sh1 = L.build_bundle()
    gz2, sh2 = L.build_bundle()
    check("bundle: deterministic (same bytes twice)", gz1 == gz2 and sh1 == sh2)
    names = set(sh1)
    need = {"c11gen/gates_c11.py", "c11gen/screen_c11.py", "c11gen/sft_seed.py", "c11gen/train_c11.py",
            "c11gen/gate_screen_c11.py", "c11gen/test_c11.py", "c11gen/test_c11_jobs_tiny.py", "c11gen/_tiny_run.py",
            "e2gen/policy.py", "e2gen/graders.py", "e2gen/gates.py", "e2gen/train_gen.py", "e2gen/test_graders.py",
            "e2gen/pool_candidates.json", "e2gen/runs/e2screen_verdict.json", "experiments/e1_event.py",
            "experiments/event_candidates/sustained_drop_v2.py", "c11gen/data/sft/manifest.json"} | {
        "c11gen/data/sft/dose_%03d.jsonl" % d for d in L.DOSES}
    check("bundle: holds every job, test, import, data file and the tiny wrapper", need <= names, str(need - names))
    check("bundle: holds no launcher, no sealed or run output", not any(
        n.endswith("launch_c11_aws.py") or "/sealed/" in n or n.startswith("c11gen/runs/") for n in names))
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(gz1))) as t:
        mem = t.getmembers()
    check("bundle: no owner names, mtime 0", all(m.uname == "" and m.gname == "" and m.mtime == 0 for m in mem))
    wrapper = L.bundle_extra()["c11gen/_tiny_run.py"].decode()
    head = L.pep723_header(L.shipped_bytes("c11gen/screen_c11.py")[0].decode("utf-8"))
    check("tiny wrapper: screen_c11.py's PEP 723 header, then runs test_c11_jobs_tiny.py as __main__",
          wrapper.startswith(head) and 'with_name("test_c11_jobs_tiny.py")' in wrapper and "__main__" in wrapper)


# ------------------------------------------------------------------------------------------ identity and redaction
def identity_values():
    """Read at run time, never printed: the OS user, the home path and the git name and e-mail."""
    vals = set()
    for k in ("USERNAME", "USER"):
        if os.environ.get(k):
            vals.add(os.environ[k])
    vals.add(str(Path.home()))
    vals.add(Path.home().name)
    for key in ("user.name", "user.email"):
        r = REAL_RUN(["git", "-C", str(ROOT), "config", "--get", key], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            vals.add(r.stdout.strip())
            vals.update(w for w in r.stdout.strip().split() if len(w) > 3)
    return {v for v in vals if len(v) > 3}


def test_identity():
    vals = identity_values()
    for name in ("launch_c11_aws.py", "test_launch_c11.py"):
        src = (HERE / name).read_text(encoding="utf-8")
        check("%s: no 12-digit number (account id) and not the bucket's account" % name,
              not TWELVE.search(src) and L.ACCOUNT not in src)
        hits = sum(src.lower().count(v.lower()) for v in vals)
        check("%s: no identity value (count-only scan of %d values)" % (name, len(vals)), hits == 0, "hits %d" % hits)
    fake_acct = str(10 ** 11 + 7)
    check("redact: a 12-digit number becomes <acct>", L.redact("s3://fr-deploy-%s/e1" % fake_acct)
          == "s3://fr-deploy-<acct>/e1")
    check("redact: a long decimal is left alone", L.redact("28.%s" % fake_acct) == "28.%s" % fake_acct)
    check("redact: a digit run inside a hex hash is left alone", L.redact("ab%sc" % fake_acct) == "ab%sc" % fake_acct)
    check("redact: account ids in an ARN and a bucket name go", L.redact("arn:aws:iam::%s:root fr-deploy-%s" % (
        fake_acct, fake_acct)) == "arn:aws:iam::<acct>:root fr-deploy-<acct>")
    check("redact: an e-mail address and the home path go", L.redact("a.b@example.org %s/x" % Path.home())
          == "<email> <home>/x")
    check("redact: the home path inside an exception repr (doubled backslashes) goes",
          L.redact(repr(str(Path.home() / "x"))).startswith("'<home>"))


def main():
    for t in (test_guard, test_plan, test_refusals, test_approvals, test_caps, test_phase_accounting_in_bash,
              test_setup_failures_in_bash,
              test_sft_data, test_shipped_bytes, test_dry_run, test_commit_on_fakes, test_user_data, test_bundle,
              test_identity):
        try:
            t()
        except Exception as e:  # a crash in one group is a failure, and the rest still run
            subprocess.run = guard_run
            check("%s raised %s" % (t.__name__, type(e).__name__), False, str(e)[:300])
    check("guard: no test reached a real program outside fake() (the guard's own checks excepted)", not GUARD_HITS,
          str(GUARD_HITS)[:300])
    print("LAUNCH TESTS", "PASS" if all(RESULTS) else "FAIL", "(%d/%d)" % (sum(RESULTS), len(RESULTS)))
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()

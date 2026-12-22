import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""Runs the pytest suites under experiments/*/tests on one AWS CPU machine (README.md). ASCII only.

    python -B experiments/cpu_tests/launch_tests_aws.py --plan    --suites=all [--out=<dir>]
    python -B experiments/cpu_tests/launch_tests_aws.py --dry-run --suites=fr1b,n1 [--allow-root]
    python -B experiments/cpu_tests/launch_tests_aws.py --submit  --suites=fr1b,n1 --plan-id=<id> [--allow-root]
    python -B experiments/cpu_tests/launch_tests_aws.py --status  [--launch-id=<id>] [--allow-root]
    python -B experiments/cpu_tests/launch_tests_aws.py --collect [--launch-id=<id>] [--allow-root]

--plan makes no AWS call; it builds the bundle outside the repository, checks it with the machine's own unpacker,
prints the worst-case cost and the plan id. --dry-run adds read-only AWS checks. --submit SPENDS: it wants the plan
id back, uploads and starts one machine. --status and --collect take the newest launch unless one is named, and first
ask AWS about every launch whose end isn't on record; --status exits 2 if a machine is past its backstop. --collect
exits 0 only on PASS. Records go to runs/cpu_tests/<launch_id>/, which is never committed.

The bundle, the user data and its shutdown backstop, prices, AMI, caller checks, redaction and the output scan are
the CPU runner's (experiments/cpu_runner/), through a private copy of its launcher with the constants below set.
"""
import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import run_suites as S  # noqa: E402  the verdict, one copy for the machine and --collect

NAME = "tests"
TOTAL_USD, LAUNCH_USD = 5.00, 0.60          # worst case: every test launch together, and one launch
PYTHON = "3.13.14"
TASK_SETUP_MIN = 10                         # inside the task: the pinned packages, git, the suites' trees
SETTLE_MIN = 15                             # a new machine may be missing from AWS's list at first, but not this long
PER_BOOT = "/var/lib/cloud/scripts/per-boot/cpu-tests-stop.sh"
WORDS = '2026-12-22 "AWs for all the things"'
UTC = "%Y-%m-%dT%H:%M:%SZ"
OWN = "experiments/cpu_tests/"
# The one file of a held-back folder that may ship, for the suites that import it: code, no data. The author's words,
# 2026-12-22: "yes, copy c3_forms.py and run them on AWS". Exact path and exact LF SHA-256; it never goes into git.
HELD_OK = {"experiments/usd0_1210/causal/c3_forms.py":
           "a809cce977ea6488b11f6add4383672d15a68a3ab79c21c013ab20eee8cf9e89"}


def load_runner():
    """A private second copy of the CPU runner's launcher, set up for test launches. The registered module and the
    files stay as they are. Every name must already exist there: that file is still being edited, and setting a
    renamed constant would silently leave the CPU runner's own value in force."""
    spec = importlib.util.spec_from_file_location("_cpu_runner_for_tests",
                                                  ROOT / "experiments" / "cpu_runner" / "launch_cpu_aws.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    runs, scrub, run_spec = ROOT / "runs" / "cpu_tests", m.scrub, m.run_spec
    runner = (ROOT / m.RUNNER_PATH).read_bytes()

    def tagged(*args):
        return json.loads(json.dumps(run_spec(*args)).replace("fr-cpu-", "fr-cpu-tests-")
                          .replace("flight-recorder-cpu", "flight-recorder-cpu-tests"))

    for key, val in dict(
            LAUNCH_NAMES=(NAME,), LAUNCH_ID_RE=re.compile(NAME + r"_\d{8}T\d{4}Z"), S3_ROOT="e1/cpu_tests",
            RUNS_DIR=runs, LOCK=runs / "launch.lock", BUDGET_USD={NAME: LAUNCH_USD}, TOTAL_USD=TOTAL_USD,
            APPROVALS_PATH=OWN + "approvals.json", LAUNCH_WORDS={NAME: WORDS}, ROOT_KEY={NAME: "caller_root"},
            YES_SINCE={}, EXT_SOURCES={}, EXCLUDE_PREFIXES=("paper", "runs", "docs", "experiments/usd0_1210"),
            EXCLUDE_DIR_NAMES=set(m.EXCLUDE_DIR_NAMES) | {"sealed"}, runner_bytes=lambda: runner, run_spec=tagged,
            # some of its messages name its own folders
            scrub=lambda t: scrub(t).replace("runs/cpu/", "runs/cpu_tests/").replace("e1/cpu/", "e1/cpu_tests/"),
            submit=None).items():       # launch() puts its own there
        if not hasattr(m, key):
            raise SystemExit("REFUSE: the CPU runner has no %s any more; bring load_runner up to date" % key)
        setattr(m, key, val)
    inner = m.excluded
    m.excluded = lambda rel: None if rel in HELD_OK else inner(rel)     # an exact match, so Usd0_1210/... stays out
    return m


def plan_id(stage=None):
    """Changes when a file that decides what is launched changes: the runner's five and this folder's three. With
    stage, the two of them that go to the machine are read there: the bytes that ship."""
    at = {OWN + f: stage or ROOT for f in ("run_suites.py", "suites.json")}
    names = (M.LAUNCHER_PATH, M.RUNNER_PATH) + tuple(M.IMPORTED_PATHS) + (OWN + "launch_tests_aws.py",) + tuple(at)
    return hashlib.sha256("".join("%s %s\n" % (n, M.sha256_file(at.get(n, ROOT) / n)) for n in names)
                          .encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------
# which suites, how long, what is shipped
def no_row(rows):
    """The folders under experiments/ that hold tests and that no row names, so that `all` can't hide one. Tests
    count in a lane's tests/ folder, in the lane itself, and one level further down."""
    lanes = [d for d in (ROOT / "experiments").iterdir() if d.is_dir() and not M.excluded("experiments/" + d.name)]
    found = {p.parent.relative_to(ROOT).as_posix() for d in lanes
             for g in ("test_*.py", "*/test_*.py", "*/tests/test_*.py")
             for p in d.glob(g) if b"def test_" in p.read_bytes()}
    return sorted(found - {r["path"] for r in rows})


def pick_suites(arg):
    """-> (rows, the shared pins, what `all` leaves out). `all` skips the blocked rows; naming one refuses."""
    doc = json.loads((ROOT / OWN / "suites.json").read_text(encoding="ascii"))
    rows, left = {r["id"]: r for r in doc["suites"]}, []
    if arg == "all":
        left = ["%s: %s" % (r["id"], r["blocked"]) for r in rows.values() if r.get("blocked")]
        left += ["%s: it has no row in suites.json" % p for p in no_row(doc["suites"])]
        ids = [i for i in rows if not rows[i].get("blocked")]
    else:
        ids = arg.split(",")
    for i in ids:
        why = "is not in suites.json" if i not in rows else "is named twice" if ids.count(i) > 1 else \
            rows[i].get("blocked") or ("wants a Python other than " + PYTHON if rows[i]["python"] != PYTHON else None)
        if why:
            raise SystemExit("REFUSE: suite %s: %s" % (i, why))
    bad = ["REFUSE: suite %s needs %s: %s" % (i, n, why) for i in ids for n in rows[i]["needs"]
           for why in [M.need_problem(n, ROOT)] if why]
    if bad:
        raise SystemExit("\n".join(bad))
    return [rows[i] for i in ids], doc["with"], left


def task_minutes(rows):
    """-> (the task's timeout, what the suites would need if each ran to its own). The machine takes the longest
    first, four at a time. The timeout never goes over what the launch's budget line allows."""
    ends = [0] * S.POOL
    for t in sorted((r["timeout_min"] for r in rows), reverse=True):
        ends[ends.index(min(ends))] += t
    need = max(ends) + TASK_SETUP_MIN
    return min(need, M.max_timeout_sum(NAME, 1)), need


def head_bundle(path, head):
    """HEAD and its history, no other branch, ref or stash."""
    path.parent.mkdir(parents=True)
    M.F._git("bundle", "create", str(path), "HEAD")
    _, out = M.F._git("bundle", "list-heads", str(path))
    if out.decode().split() != [head, "HEAD"]:
        raise SystemExit("REFUSE: the git bundle doesn't hold HEAD (%s) alone" % head[:12])


def build(rows, pins, minutes, head, pid, out):
    """The bundle, from a staging copy: each file is read once, so an edit by another session while this packs can't
    give the machine a file that differs from its manifest, or from plan id pid. -> (tasks, bundle, {path: LF
    SHA-256})."""
    stage, lf, root = out / "stage", {}, ROOT.resolve()
    files, skipped = M.gather([{"needs": sorted({n for r in rows for n in r["needs"]}
                                                | {OWN + "run_suites.py", OWN + "suites.json"})}], ROOT)
    for rel, src in sorted(files.items()):
        if src.resolve().as_posix() != (root / rel).as_posix():     # a Windows junction isn't a link to the runner
            raise SystemExit("REFUSE: %s is reached through a link to another folder" % rel)
        data = src.read_bytes()
        lf[rel] = hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()
        if lf[rel] != HELD_OK.get(rel, lf[rel]):
            raise SystemExit("REFUSE: %s isn't the version the author let through" % rel)
        (stage / rel).parent.mkdir(parents=True, exist_ok=True)
        (stage / rel).write_bytes(data)
    if plan_id(stage) != pid:
        raise SystemExit("REFUSE: a runner file, this tool or suites.json changed while this ran. Run --plan again")
    if any(r["needs_git"] for r in rows):
        head_bundle(stage / "_git" / "head.bundle", head)
    tasks = [{"id": "suites", "cmd": ["python", "-B", OWN + "run_suites.py", "--suites=" + ",".join(
        r["id"] for r in rows)], "python": PYTHON, "with": pins, "timeout_min": minutes, "outputs": ["out/suites"],
        "needs": sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file())}]
    bad = M.RT.validate_tasks(tasks, lambda rel: M.need_problem(rel, stage))
    if not bad:
        b = M.build_bundle(tasks, out, stage)
        try:        # what the machine will do with it, now, for free
            bad = M.RT.check_manifest(str(out / "check"), M.RT.safe_unpack(str(b["path"]), str(out / "check")))
        except ValueError as e:
            bad = [str(e)]
    if bad:
        raise SystemExit("\n".join("REFUSE: %s" % x for x in bad))
    for d in ("stage", "check"):
        shutil.rmtree(out / d)
    M.say("bundle: %d files, %.1f MB, sha256 %s" % (b["files"], b["bytes"] / 1e6, b["sha256"]))
    for rel in sorted(HELD_OK.keys() & lf.keys()):
        M.say("  shipped from a held-back folder, on the author's word: %s" % rel)
    for rel, why in skipped:
        M.say("  not shipped: %s (%s)" % (rel, why))
    return tasks, b, lf


def render(launch_id, backstop, b):
    """The runner's user data and one line more. A reboot clears the shutdown timer, and cloud-init doesn't run user
    data again, so a per-boot script powers the machine off at any later boot. On the first boot that stage is over
    before user data starts."""
    ud, timer = M.render(launch_id, backstop, b["tasks_sha256"], b["sha256"]), "\nshutdown -h +%d\n" % backstop
    stop = "mkdir -p %s && printf '#!/bin/sh\\nshutdown -h now\\n' > %s && chmod 0755 %s\n" % (
        PER_BOOT.rsplit("/", 1)[0], PER_BOOT, PER_BOOT)
    if ud.count(timer) != 1 or len(ud + stop) >= M.USER_DATA_MAX:
        raise SystemExit("REFUSE: the runner's user data has no single line%sor no room for the reboot stop" % timer)
    return ud.replace(timer, timer + stop)


# ------------------------------------------------------------------------------------------
# money: every folder under runs/cpu_tests/ is a launch, and so is every tests_ folder on S3
def records():
    """{launch id: its record}: every folder under runs/cpu_tests/. None is a record that can't be read."""
    recs = {}
    for d in sorted(M.RUNS_DIR.iterdir()) if M.RUNS_DIR.is_dir() else ():
        if d.is_dir():
            try:
                rec = json.loads((d / "launch.json").read_text(encoding="ascii"))
            except (OSError, ValueError):
                rec = None
            recs[d.name] = rec if isinstance(rec, dict) else None
    return recs


def save(launch_id, rec):
    """M.write_json, for up to ten seconds: Windows can't replace a file that another program holds open."""
    for left in range(20, -1, -1):
        try:
            return M.write_json(M.RUNS_DIR / launch_id / "launch.json", rec)
        except PermissionError:
            if not left:
                raise
            time.sleep(0.5)


def counted_usd(rec):
    """What one launch counts toward TOTAL_USD. AWS's own end time: what it cost, over the worst case or not. A
    machine first seen terminated later: up to then plus the boot slack, or the worst case if that's less. Otherwise
    the worst case. A machine seen up counts at least until then. No readable worst case: a launch's whole budget."""
    rec = rec or {}
    if rec.get("not_launched"):
        return 0.0
    worst = rec.get("worst_case_usd")
    if not (isinstance(worst, (int, float)) and 0 < worst < float("inf")):      # NaN too
        worst = LAUNCH_USD
    start = M.F._parse_utc(rec.get("launched_utc") or rec.get("submitted_utc"))

    def until(key, slack_min=0):
        t = M.F._parse_utc(rec.get(key))
        return ((t - start).total_seconds() / 3600 + slack_min / 60) * M.hourly() if start and t and t >= start \
            else None
    if rec.get("end_from_aws") and until("ended_utc") is not None:
        return until("ended_utc")
    seen = until("ended_utc", M.BOOT_SLACK_MIN)
    return max(until("last_up_utc") or 0.0, worst if seen is None else min(worst, seen))


def spent_usd(recs=None):
    return sum(counted_usd(r) for r in (records() if recs is None else recs).values())


def settle(on_s3=(), write=True):
    """Asks AWS about every test launch whose end isn't on record, and brings the records here up to date. A launch
    that only S3 (on_s3) or its machine's tag knows, from another clone or after the folder was cleaned, gets no
    record but is watched and counted too. -> ({launch id: record}, {launch id: why the next launch has to wait}).
    AWS drops a terminated machine from its list after about an hour; after that the launch keeps its worst case."""
    try:
        ans = M.aws_json(["ec2", "describe-instances", "--filters", "Name=tag:Launch,Values=%s_*" % NAME])
    except RuntimeError as e:
        raise SystemExit("REFUSE: AWS didn't list the test machines, so an earlier one may be up: %s" % str(e)[-300:])
    ids = {t["Value"]: i["InstanceId"] for r in (ans or {}).get("Reservations", ()) for i in r["Instances"]
           for t in i.get("Tags", ()) if t["Key"] == "Launch"}
    old, recs, waits, now = records(), {}, {}, datetime.now(timezone.utc)
    for name in sorted(set(old) | set(ids) | set(on_s3)):
        rec = recs[name] = dict(old.get(name) or {})
        if not M.LAUNCH_ID_RE.fullmatch(name) or {"ended_utc", "gone_utc", "not_launched"} & set(rec):
            continue
        iid, info = rec.get("instance_id") or ids.get(name), {"state": "gone", "launch": None, "end": None}
        if iid:         # after a lost answer the tag is what finds it
            rec["instance_id"], info = iid, M.instance_info({"instance_id": iid})
        if info["launch"]:
            rec["launched_utc"] = info["launch"].strftime(UTC)
        age = now - datetime.strptime(name, NAME + "_%Y%m%dT%H%MZ").replace(tzinfo=timezone.utc)
        if info["state"] == "terminated":
            rec.update(ended_utc=(info["end"] or now).strftime(UTC), end_from_aws=info["end"] is not None)
        elif info["state"] == "gone" and age.total_seconds() > SETTLE_MIN * 60:
            rec["gone_utc"] = now.strftime(UTC)
        elif info["state"] == "gone":
            waits[name] = "AWS lists no machine for it yet, and its answer may be lost. Ask again %d min after its " \
                          "launch" % SETTLE_MIN
        elif info["state"] == "unknown":
            waits[name] = "the state of its machine %s couldn't be read. Ask again" % iid
        else:
            rec["last_up_utc"] = now.strftime(UTC)
            past = M.past_backstop(rec, [{"timeout_min": M.max_timeout_sum(NAME, 1)}], info)
            waits[name] = "its machine %s is %s" % (iid, info["state"]) + (
                ". PAST BACKSTOP: up %.1f h, at most %.1f h were planned, and nothing will end it. Terminate it by "
                "hand; it costs USD %.2f a day" % (past + (24 * M.hourly(),)) if past else "")
        if write and old.get(name) and rec != old[name]:
            save(name, rec)
    return recs, waits


def earlier_problems(tasks, write):
    """What AWS knows and this folder may not: test launches of another clone, or whose records are gone; machines
    still up. Every launch uploads before it starts a machine, so S3 names them all."""
    r = M.run_aws(["s3", "ls", "s3://%s/%s/" % (M.BUCKET, M.S3_ROOT)])
    if r.returncode not in (0, 1) or (r.stderr or "").strip():      # an empty prefix: 1, and not a word
        return ["the earlier test launches on S3 couldn't be listed: %s" % (r.stderr or "").strip()[-300:]]
    on_s3 = [w.rstrip("/") for w in (r.stdout or "").split() if w.startswith(NAME + "_")]
    here = records()
    recs, waits = settle(on_s3, write)
    for name in sorted(set(recs) - {n for n in here if here[n]}):
        M.say("no readable record here for %s: it counts USD %.4f" % (name, counted_usd(recs[name])))
    M.say("with what AWS knows, test launches so far count USD %.4f" % spent_usd(recs))
    return ["one test machine at a time, and %s isn't over: %s" % w for w in waits.items()] + M.cost_problems(
        NAME, tasks, spent_usd(recs))


# ------------------------------------------------------------------------------------------
# plan, dry run, submit
def local_problems(tasks, head, pid, a):
    """What --submit refuses without asking AWS. HEAD must be pushed: the bundle carries its whole history."""
    fail = M.cost_problems(NAME, tasks, spent_usd())
    if not head or M.F._git("merge-base", "--is-ancestor", head, "refs/remotes/origin/main")[0] != 0:
        fail.append("HEAD (%s) is not on origin/main as this PC knows it: push first" % (head or "?")[:12])
    appr, why = M.approvals_at_head()
    fail += [why] if why else M.approvals_problems(appr, NAME, a.allow_root)
    if appr and appr.get("total_usd") != TOTAL_USD:
        fail.append("%s total_usd is %r, not %.2f" % (M.APPROVALS_PATH, appr.get("total_usd"), TOTAL_USD))
    if a.mode == "--submit" and a.plan_id != pid:
        fail.append("--plan-id=%s is not the current plan id %s: a runner file, this tool or suites.json changed, or "
                    "no plan was made. Run --plan again" % (a.plan_id, pid))
    return fail


def launch(a):
    rows, pins, left = pick_suites(a.suites)
    pid, (minutes, need) = plan_id(), task_minutes(rows)
    M.say("%d suite(s): %s" % (len(rows), ", ".join(r["id"] for r in rows)))
    for r in rows:
        out_ids = [e["test"] for k in ("linux_failures", "withheld_failures") for e in r[k]]
        if out_ids:
            M.say("  %s: %d listed test(s) will be deselected and still have to run on the PC: %s"
                  % (r["id"], len(out_ids), S.some(out_ids).replace("summary.json", "suites.json")))
    for x in left:
        M.say("left out: " + x)
    if need > minutes:
        M.say("note: at their own timeouts the suites could need %d min with setup, and this launch allows %d. A "
              "suite cut off by that counts as FAIL; run it again in a smaller launch." % (need, minutes))
    wc = M.print_cost(NAME, [{"timeout_min": minutes}])
    M.say("test launches so far count USD %.4f; with this one USD %.4f of USD %.2f"
          % (spent_usd(), spent_usd() + wc["usd"], TOTAL_USD))
    head = M.git_head()
    fail = local_problems([{"timeout_min": minutes}], head, pid, a)
    if a.mode == "--submit" and fail:
        raise SystemExit("\n".join("REFUSE: %s" % f for f in fail))
    out = M.out_dir_for(NAME, {"--out": a.out}, a.mode)
    try:
        tasks, b, lf = build(rows, pins, minutes, head, pid, out)
        launch_id = M.new_launch_id(NAME)
        ud = render(launch_id, wc["backstop_min"], b)
        M.say("user data: %d bytes of at most %d; the machine powers off at the end, %d min after boot, or at a "
              "reboot" % (len(ud), M.USER_DATA_MAX, wc["backstop_min"]))
        if a.mode == "--plan":
            for f in fail:
                M.say("  --submit would REFUSE: %s" % f)
            M.say("PLAN: no AWS call, nothing uploaded. To launch: --submit --suites=%s --plan-id=%s"
                  % (a.suites, pid))
            return 0
        (out / "user_data.sh").write_text(ud, encoding="ascii", newline="\n")
        fail += earlier_problems(tasks, a.mode == "--submit")
        M.submit = lambda *args: submit(rows, left, head, pid, lf, *args)   # aws_part calls it, its checks passed
        return M.aws_part(NAME, tasks, {}, a.mode, fail, b, wc, launch_id, out / "user_data.sh", out)
    finally:
        if not a.out:
            shutil.rmtree(out, ignore_errors=True)


def submit(rows, left, head, pid, lf, name, tasks, b, wc, launch_id, ud_path, out, ami, subnets, prices, caller):
    """Upload and start one machine. The record is written before the machine starts, so a launch whose answer never
    comes back still counts, at its worst case. The runner's own submit writes it afterwards."""
    d = M.RUNS_DIR / launch_id
    if d.exists():
        raise SystemExit("REFUSE: runs/cpu_tests/%s exists; wait a minute" % launch_id)
    rec = {"launch_id": launch_id, "name": name, "instance_id": None, "region": M.REGION, "caller": caller,
           "submitted_utc": M.utc(), "git_head": head, "plan_id": pid, "ami": ami,
           "instance_type": M.INSTANCE_TYPE, "s3": M.s3_uri(launch_id), "bundle_sha256": b["sha256"],
           "tasks_sha256": b["tasks_sha256"], "task_ids": [t["id"] for t in tasks],
           "runner_sha256": hashlib.sha256(M.runner_bytes()).hexdigest(), "backstop_min": wc["backstop_min"],
           "boot_slack_min": M.BOOT_SLACK_MIN, "worst_case_usd": wc["usd"], "prices_checked_live": prices,
           "suites": rows, "left_out": left}
    save(launch_id, dict(rec, not_launched=["the upload didn't finish"]))
    shutil.copyfile(b["tasks_path"], d / "tasks.json")
    (d / "shipped_lf.sha256").write_text("".join("%s  %s\n" % (h, n) for n, h in sorted(lf.items())),
                                         encoding="ascii", newline="\n")
    for local, key in ((b["path"], "in/bundle.tar.gz"), (b["tasks_path"], "in/tasks.json")):
        r = M.run_aws(["s3", "cp", str(local), M.s3_uri(launch_id, key)])
        if r.returncode != 0:
            raise SystemExit("REFUSE: upload of %s failed: %s" % (key, (r.stderr or "").strip()[-300:]))
    save(launch_id, rec)
    misses = []
    for zone, subnet in subnets:
        spec = M.run_spec(launch_id, ami, subnet, M.client_token(launch_id, b["sha256"], subnet))
        (out / "spec.json").write_text(json.dumps(spec), encoding="ascii")
        try:
            inst = M.aws_json(["ec2", "run-instances", "--cli-input-json", "file://" + (out / "spec.json").as_posix(),
                               "--user-data", "file://" + Path(ud_path).as_posix()])["Instances"][0]
        except RuntimeError as e:
            if M.code_of(e) not in M.CAPACITY_CODES:
                raise SystemExit("REFUSE: RunInstances in %s failed, and this launch now counts at its worst case, "
                                 "USD %.4f: %s" % (zone, wc["usd"], str(e)[-300:]))
            misses.append("%s:%s" % (zone, M.code_of(e)))
            continue
        M.say("LAUNCHED %s: %s in %s, worst case USD %.4f. Run --status, then --collect within an hour of its end."
              % (launch_id, inst["InstanceId"], zone, wc["usd"]))      # first, since writing the record can fail
        save(launch_id, dict(rec, instance_id=inst["InstanceId"], availability_zone=zone, capacity_misses=misses))
        return 0
    save(launch_id, dict(rec, not_launched=misses))
    raise SystemExit("NOT LAUNCHED: no capacity in any zone (%s); it counts USD 0" % ", ".join(misses))


# ------------------------------------------------------------------------------------------
# status and collect
def find(a):
    """Settles every open launch and prints what is still up. -> (the folder and record of the launch asked for, or of
    the newest; {launch id: why it isn't over})."""
    recs, waits = settle()
    for w in waits.items():
        M.say("%s isn't over: %s" % w)
    dirs = M.launch_dirs(NAME)
    d, rec = M.find_launch(NAME, a.launch_id or (dirs[-1].name if dirs else None))
    if not rec.get("instance_id"):
        raise SystemExit("REFUSE: %s has no instance id, and AWS lists no machine tagged Launch=%s: none started, or "
                         "it ended over an hour ago" % (d.name, d.name))
    return d, rec, waits


def status(a):
    d, _, waits = find(a)
    return max(M.cmd_status(NAME, {"--launch-id": d.name}), 2 * any("PAST BACKSTOP" in w for w in waits.values()))


def collect(a):
    d, rec, waits = find(a)
    row = M.task_rows(M.local_tasks(d, rec), M.read_status(rec, rec["task_ids"])[0],
                      "running" if d.name in waits else "terminated")[0]
    if not (row["final"] or row["lost"]):
        raise SystemExit("REFUSE: the suites are still running; run --status")
    results = {}
    with tempfile.TemporaryDirectory(prefix="cpu_tests_collect_") as tmp:
        for key in ("logs/suites.log", "logs/_runner.log", "out/suites.tar.gz"):
            local = Path(tmp) / key.split("/")[1]
            if M.run_aws(["s3", "cp", M.s3_uri(rec["launch_id"], key), str(local)]).returncode != 0:
                M.say("missing on S3: %s" % key)
            elif local.suffix == ".log":
                M.redact_file(local, d / "logs" / local.name)
            else:
                bad = M.check_output_tar(local, ["out/suites"]) or M.install_outputs(local, d)["conflicts"]
                for b in bad:
                    M.say("REFUSED, nothing unpacked: %s" % b)
                p = d / "out" / "suites" / "summary.json"
                if not bad and p.is_file():
                    results = json.loads(p.read_text(encoding="ascii"))["suites"]
    M.say("%s: task %s, rc %s; counts USD %.4f of USD %.2f; files in runs/cpu_tests/%s/"
          % (d.name, "LOST" if row["lost"] else row["state"], row["rc"], counted_usd(rec), TOTAL_USD, d.name))
    lines, ok = S.report(rec["suites"], results, rec.get("left_out", ()))
    M.say("\n".join(lines))
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------
def parse(argv):
    p = argparse.ArgumentParser(description="Run test suites on one AWS machine; README.md says how.")
    mode = p.add_mutually_exclusive_group(required=True)
    for m in ("--plan", "--dry-run", "--submit", "--status", "--collect"):
        mode.add_argument(m, dest="mode", action="store_const", const=m)
    p.add_argument("--suites", help="ids from suites.json with commas between them, or all")
    p.add_argument("--plan-id", help="--submit: the id --plan printed")
    p.add_argument("--out", help="--plan: keep the bundle in this folder, outside the repository")
    p.add_argument("--launch-id", help="--status, --collect: this launch, not the newest")
    p.add_argument("--allow-root", action="store_true", help="the AWS caller may be the account's root user")
    a = p.parse_args(argv)
    if (a.mode in ("--plan", "--dry-run", "--submit")) != bool(a.suites):
        p.error("--suites goes with --plan, --dry-run and --submit, and they need it")
    if a.out and (a.mode != "--plan" or (Path(a.out).exists() and any(Path(a.out).iterdir()))):
        p.error("--out is for --plan, and names a new or empty folder")
    return a


def main(argv):
    a = parse(argv)
    M._STATE.update(mode=a.mode, allow_root=False, caller=None, root_refusal=None, name=NAME)
    if a.allow_root and a.mode != "--plan":     # the runner's rule: only with the consent words at HEAD
        why = M.root_consent_problem(NAME)
        if why and a.mode != "--dry-run":
            raise SystemExit("REFUSE: --allow-root: " + why)
        M._STATE.update(allow_root=why is None, root_refusal=why)
    if a.mode == "--status":
        return status(a)
    if a.mode == "--collect":
        return collect(a)
    if a.mode != "--submit":
        return launch(a)
    M.acquire_lock()
    try:
        return launch(a)
    finally:
        M.release_lock()


def cli(argv):
    """main() with the account id and the home folder taken out of every message."""
    try:
        return main(argv)
    except SystemExit as e:
        raise SystemExit(M.scrub(e.code) if isinstance(e.code, str) else e.code)
    except Exception:
        print(M.scrub(traceback.format_exc()), file=sys.stderr)
        return 1


M = load_runner()

if __name__ == "__main__":
    raise SystemExit(cli(sys.argv[1:]))

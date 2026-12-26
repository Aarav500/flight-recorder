"""Offline tests of launch_hm.py. A made-up aws and a made-up git answer every process it starts. The user data has
its own file, test_launch_hm_userdata.py.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
import ast
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1])]      # this folder, and the repository
import hm_core  # noqa: E402
import hm_runs as R  # noqa: E402
import launch_hm as L  # noqa: E402

C1, C2, C3, C4, C5, PLAN = "c1" * 20, "c2" * 20, "c3" * 20, "c4" * 20, "c5" * 20, "9a" * 20
F = L.FOLDER + "/"
S3 = "s3://%s/e1/hm/" % L.BUCKET
SCORE = b'{"kind": "pay", "s": [0.7319]}\n'
CELLS = R.STAGES + ("download", "outside_read", "caller_root")
EAST1, EAST2 = L.REGION_ORDER[0], L.REGION_ORDER[1]
JUDGE_FILE = "flightrecorder/repro/reward_judge.py"
TRIAL = "hmtrial_S_count_vowels_s901"


def dump(x):
    return (json.dumps(x) + "\n").encode("ascii")


def selection(**over):
    tasks = [{"task": t, "right": 40, "gate": 120, "empty_groups": 0, "ok": k > 4}
             for k, t in enumerate(hm_core.TASKS)]                       # 11 tasks left, so 22 runs on 11 instances
    return dict({"schema": "hm.selection/1", "judge": "main", "judge_ok": True, "check_meta_sha256": "",
                 "tasks": tasks, "left": [x["task"] for x in tasks if x["ok"]], "go": True}, **over)


class World:
    """A repository with commits, a joint repository, AWS with S3 and EC2, and a clock. run() stands in for _proc."""

    def __init__(self, top, monkeypatch):
        self.top, self.now = top, datetime(2026, 12, 28, 12, tzinfo=timezone.utc)
        self.tree, self.joint = {}, {PLAN: {"plan.md": b"FROZEN\n"}}
        self.commits, self.remote, self.ignored, self.on_disk = {}, {C1, C2, C3, C4, C5, PLAN}, True, {}
        self.s3, self.up, self.argv, self.events = {}, {}, [], []
        self.quota, self.capacity, self.arn, self.account = 96.0, 99, "arn:aws:iam::1:user/x", L.ACCOUNT
        self.lose = None                       # "before" or "after": RunInstances' answer is lost
        for name in ("hm_core.py", "sets/a.py", "tests/test_a.py", "cases.json", "CONTRACT.md", "README.md"):
            self.tree[F + name] = name.encode() + b"\n"
        self.tree[JUDGE_FILE] = b"# the judge\n"
        self.tree[L.FR1_LAUNCHER] = b"# the constants\n"
        self.tree["experiments/e1b_uv.lock"] = b"a lock\n"
        self.pins = {"schema": "hm.pins/1",
                     "plan": {"commit": PLAN, "path": "plan.md", "sha256": self.sha(b"FROZEN\n")},
                     "cases": {"path": F + "cases.json", "sha256": self.sha(self.tree[F + "cases.json"])},
                     "lock": {"path": "experiments/e1b_uv.lock", "sha256": self.sha(b"a lock\n")}}
        self.appr = {n: {"question": "May it?", "words": '2026-12-28: "yes to %s"' % n, "usd": 219.0} for n in CELLS}
        self.appr["download"].update(files=R.MODELS, where=R.WHERE)
        self.freeze()
        self.commit(C1)
        monkeypatch.setattr(L, "ROOT", top / "repo")
        monkeypatch.setattr(L, "HERE", top / "repo" / L.FOLDER)
        monkeypatch.setattr(L, "RUNS", top / "repo" / "runs" / "hm")
        monkeypatch.setattr(L, "_proc", self.run)
        monkeypatch.setattr(L, "_now", lambda: self.now)
        monkeypatch.setattr(L.os, "fsync", lambda fd: None)
        monkeypatch.setenv("HM_JOINT_DIR", str(top / "joint"))
        for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setitem(sys.modules, "hm_bake", SimpleNamespace(bake=self.bake, BadBake=ZeroDivisionError))

    sha = staticmethod(R.sha256)

    def bake(self, kind, config, commit):
        assert kind == ("check" if config["stage"] == "check" else "train") and set(config) == set(R.ROW_KEYS)
        used = [m for m in R.MODELS if config["judge"] is None or m["role"] in (
            "policy", {"main": "judge", "fallback": "fallback judge"}[config["judge"]])]
        return "BAKED = %r\n" % json.dumps({"config": config, "git_commit": commit, "out": "/tmp/hm_out",
                                            "models": [[m["repo"], m["revision"]] for m in used]})

    # -------------------------------------------- the repository
    def freeze(self):
        """FROZEN.sha256 as sha256sum writes it in the folder."""
        names = [n for n in self.tree if n.startswith(F) and n.endswith((".py", "cases.json", ".md"))]
        lines = ["%s  %s\n" % (self.sha(self.tree[n]), n[len(F):]) for n in names]
        self.tree[L.FROZEN] = "".join(lines + [
            "%s *../../%s\n" % (self.sha(self.tree[JUDGE_FILE]), JUDGE_FILE)]).encode()

    def commit(self, sha):
        self.tree[L.PINS], self.tree[L.APPROVALS] = dump(self.pins), dump(self.appr)
        self.commits[sha] = dict(self.tree)
        for n, data in self.tree.items():
            if self.on_disk.get(n) != data:
                p = self.top / "repo" / n
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
        self.on_disk = dict(self.tree)

    def git(self, repo, args):
        commits = self.joint if repo == str(self.top / "joint") else self.commits
        op = args[0]
        if op == "rev-parse":
            sha = args[-1].split("^")[0]
            sha = {"HEAD": max(commits)}.get(sha, sha)
            return (0, sha.encode()) if sha in commits else (1, b"")
        if op == "cat-file":
            rev, path = args[2].split(":", 1)
            data = commits.get({"HEAD": max(commits)}.get(rev, rev), {}).get(path)
            return (1, b"") if data is None else (0, data)
        if op == "branch":
            return 0, b"  origin/x\n" if args[-1] in self.remote else b""
        if op == "ls-tree":
            return 0, "".join(n + "\n" for n in commits[args[-2]] if n.startswith(args[-1])).encode()
        if op == "rev-list":
            have = [c for c, tree in commits.items() if args[-1] in tree]
            return 0, "".join(c + "\n" for c in have[-1:]).encode()
        if op == "check-ignore":
            return (0 if self.ignored and args[-1].startswith("runs/hm/") else 1), b""
        raise AssertionError("git %s" % args)

    # -------------------------------------------- aws
    def run(self, argv):
        argv = list(map(str, argv))
        if argv[0] == "git":
            assert argv[1:3] == ["--no-optional-locks", "-C"]
            rc, out = self.git(argv[3], argv[4:])
            return SimpleNamespace(returncode=rc, stdout=out, stderr=b"")
        assert Path(argv[0]).stem == "aws"
        self.argv.append(argv[1:])
        assert not any("closed" in a for a in argv), "a command names closed/"
        i = argv.index("--region")
        assert argv[i + 2:i + 4] == ["--profile", "default"]
        rc, out, err = self.aws(argv[i + 1], argv[1:3], argv[3:i])
        out = out if isinstance(out, bytes) else dump(out)
        return SimpleNamespace(returncode=rc, stdout=out, stderr=err.encode())

    def aws(self, region, op, args):
        def values(name):
            hit = [a for a in args if a.startswith("Name=%s,Values=" % name)]
            return hit[0].split("Values=")[1].split(",") if hit else None
        if op == ["sts", "get-caller-identity"]:
            return 0, {"Arn": self.arn, "Account": self.account}, ""
        if op == ["s3", "ls"]:
            lines = ["2026-12-28 12:00:00 %10d e1/hm/%s" % (len(b), k) for k, b in sorted(self.s3.items())]
            return (0 if lines else 1), "\n".join(lines).encode(), ""
        if op == ["s3", "cp"]:
            src, dst = args
            if dst.startswith("s3:"):
                self.s3[dst[len(S3):]] = Path(src).read_bytes()
            elif src[len(S3):] in self.s3:
                Path(dst).write_bytes(self.s3[src[len(S3):]])
            else:
                return 1, b"", "fatal error: Not Found"
            return 0, b"", ""
        if op == ["service-quotas", "get-service-quota"]:
            return 0, {"Quota": {"Value": self.quota}}, ""
        if op == ["ec2", "describe-images"]:
            return 0, {"Images": [{"State": "available"}]}, ""
        if op == ["cloudtrail", "lookup-events"]:
            return 0, {"Events": self.events if region == EAST1 else []}, ""
        if op == ["ec2", "describe-instances"]:
            ids, states, token, tag = map(values, (
                "instance-id", "instance-state-name", "client-token", "tag:Project"))
            found = [i for i in self.up.values() if i["region"] == region
                     and (ids is None or i["InstanceId"] in ids) and (token is None or i["ClientToken"] in token)
                     and (states is None or i["State"]["Name"] in states) and (tag is None or i["tag"] in tag)]
            return 0, {"Reservations": [{"Instances": found}]}, ""
        assert op == ["ec2", "run-instances"], op
        if "--dry-run" in args:
            return 254, b"", "An error occurred (DryRunOperation) when calling the RunInstances operation: fine"
        spec = json.loads(Path(args[args.index("--cli-input-json") + 1][len("file://"):]).read_text())
        text = Path(args[args.index("--user-data") + 1][len("file://"):]).read_text()
        if self.lose == "before":
            raise subprocess.TimeoutExpired("aws", 1)
        if not self.capacity:
            return 254, b"", "An error occurred (InsufficientInstanceCapacity) when calling RunInstances"
        self.capacity -= 1
        iid = "i-%017x" % (len(self.up) + 1)
        self.up[iid] = {"InstanceId": iid, "region": region, "State": {"Name": "running"}, "spec": spec, "ud": text,
                        "ClientToken": spec["ClientToken"], "LaunchTime": R.utc_text(self.now), "tag": L.PROJECT,
                        "CpuOptions": {"CoreCount": 2, "ThreadsPerCore": 2}}
        if self.lose == "after":
            raise subprocess.TimeoutExpired("aws", 1)
        return 0, {"Instances": [self.up[iid]]}, ""

    # -------------------------------------------- what a machine leaves in S3
    def end(self, key, ok=True, state=None, minutes=80):
        """The run is over: its closed and open files, then its final status."""
        stage, rid = key.split("/")
        job = self.s3[key + "/job.py"]
        baked = json.loads(ast.literal_eval(job.decode().split(" = ", 1)[1]))
        files = {"closed/scores.jsonl": SCORE, "open/tests.jsonl": b"{}\n", "open/texts.jsonl": rid.encode() + b"\n"}
        meta = {"schema": "hm.meta/1", "stage": stage, "run_id": rid, "git_commit": baked["git_commit"],
                "job_file_sha256": self.sha(job), "files": {n: self.sha(b) for n, b in files.items()},
                "sizes": {n: len(b) for n, b in files.items()}, "seconds": {"total": round(minutes * 60)}}
        self.s3.update({"%s/%s" % (key, n): b for n, b in files.items()})
        self.s3[key + "/closed/job.log"] = b"0.7319 in the log\n"
        if ok:
            self.s3[key + "/open/meta.json"] = dump(meta)
        self.s3[key + "/status.json"] = dump({
            "run_id": rid, "state": state or ("finished" if ok else "error"), "step": 399, "rc": 0 if ok else 1,
            "error": None if ok else "Stop at hm_train_job.py:7", "ts": R.utc_text(self.now)})
        return self.sha(self.s3.get(key + "/open/meta.json", b""))

    def down(self, *ids):
        for i in ids or list(self.up):
            self.up[i]["State"] = {"Name": "terminated"}

    def later(self, h):
        self.now += timedelta(hours=h)

    def ledger(self):
        return json.loads((L.RUNS / "state" / "ledger.json").read_text())

    def launches(self):
        return [a for a in self.argv if a[:2] == ["ec2", "run-instances"] and "--dry-run" not in a]

    # -------------------------------------------- whole stages
    def checked(self):
        """The check has run and passed, and commit 2 pins its selection."""
        self.commit(C1)
        assert L.main(["check", "--commit", C1, "--submit"]) == 0
        self.later(1)
        sel = selection(check_meta_sha256=self.end("check/hmcheck"))
        self.later(0.1)
        self.down()
        assert L.main(["check", "--collect"]) == 0
        self.pin("selection", sel, C2)

    def pin(self, name, value, commit):
        self.tree[F + name + ".json"] = dump(value)
        self.pins[name] = {"path": F + name + ".json", "sha256": self.sha(dump(value))}
        self.commit(commit)

    def tried(self, outcome="pass", **end):
        """The trial has run too, and commit 3 pins its report."""
        self.checked()
        assert L.main(["trial", "--commit", C2, "--submit"]) == 0
        self.trial_over(TRIAL, outcome, C3, **end)

    def trial_over(self, run_id, outcome, commit, **end):
        self.later(1.3)
        meta = self.end("trial/" + run_id, **end)
        self.down()
        assert L.main(["trial", "--collect"]) == 0
        self.pin("trial_report", {"outcome": outcome, "ok": outcome == "pass", "pay_failed": False,
                                  "meta_sha256": meta if end.get("ok", True) else None}, commit)

    def fixed(self, commit, stage="trial"):
        """The fault is fixed in one file and written up, and the author has said yes to one more."""
        self.tree[F + "hm_core.py"] += b"# the fix\n"
        self.tree[L.DEVIATIONS] = b"The fault, and hm_core.py is now %s\n" % self.sha(
            self.tree[F + "hm_core.py"]).encode()
        self.appr[stage]["words"] = '2026-12-28: "yes, once more"'
        self.freeze()
        self.commit(commit)

    def trained(self, crashed=()):
        self.tried()
        return self.train(C3, crashed)

    def train(self, commit, crashed):
        """Every main run is over and collected. crashed: places in the run list of the runs that left no result."""
        assert L.main(["main", "--commit", commit, "--submit"]) == 0
        self.later(2.6)
        rows = R.main_rows(json.loads(self.tree[F + "selection.json"]))
        for k, r in enumerate(rows):
            self.end("main/" + r["run_id"], ok=k not in crashed)
        self.down()
        assert L.main(["main", "--collect"]) == 0
        return [r["run_id"] for r in rows]


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


# ---------------------------------------------------------------- the whole way through, and what's sealed

def test_the_stages_in_order(world, capsys):
    ids = world.trained(crashed=(5, 2, 9))
    assert len(world.up) == 1 + 1 + 11
    for r in (ids[0], ids[21]):
        d = L.RUNS / "main" / r
        assert sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()) == [
            "collected.json", "open/meta.json", "open/tests.jsonl", "open/texts.jsonl"]
    rec = json.loads((L.RUNS / "main" / ids[0] / "collected.json").read_text())
    assert rec["whole"] and rec["closed"]["closed/scores.jsonl"] == {"bytes": len(SCORE), "sha256": R.sha256(SCORE)}
    assert rec["closed"]["closed/job.log"] == {"bytes": 18, "sha256": None}
    lost = json.loads((L.RUNS / "main" / ids[2] / "collected.json").read_text())
    assert not lost["whole"] and lost["why"] == "it left no meta.json"
    assert lost["status"] == {"run_id": ids[2], "state": "error", "step": 399, "rc": 1, "ts": lost["status"]["ts"],
                              "error": "Stop at hm_train_job.py:7"}
    assert not (L.RUNS / "main" / ids[2] / "open").exists()
    assert L.main(["relaunch", "--commit", C3, "--submit"]) == 0
    again = [e["runs"][0]["run_id"] for e in world.ledger() if e["stage"] == "relaunch"]
    assert again == [ids[2] + "_r1", ids[5] + "_r1"]
    assert L.main(["relaunch", "--commit", C3, "--submit"]) == 1, "two relaunches in all"
    assert L.main(["main", "--commit", C3, "--submit"]) == 1, "every main run has had its launch"
    out = capsys.readouterr().out
    assert "0.7319" not in out and L.BUCKET not in out and L.ACCOUNT not in out
    kept = b"".join(p.read_bytes() for p in (world.top / "repo" / "runs").rglob("*") if p.is_file())
    assert b"0.7319" not in kept


def closed_attempts():
    run = S3 + "main/hm_S_x_s1/"
    for tail in ("closed/scores.jsonl", "closed/job.log", "closed/", "", "open/", "open/../closed/scores.jsonl",
                 "open/meta.json/../../closed/scores.jsonl", "boot.log", "job.py", "open/scores.jsonl",
                 "open/tests.jsonl?x", "CLOSED/scores.jsonl", "open/tests.jsonl\n"):
        yield ["s3", "cp", run + tail, "x"]
    yield ["s3", "cp", run, "x", "--recursive"]
    yield ["s3", "cp", S3, "x", "--recursive"]
    yield ["s3", "cp", run + "open/tests.jsonl", "x", "--recursive"]
    yield ["s3", "cp", run + "closed/scores.jsonl", run + "open/tests.jsonl"]
    yield ["s3", "cp", run + "open/tests.jsonl", run + "job.py"]
    yield ["s3", "cp", "x", run + "status.json"]
    yield ["s3", "cp", "s3://other/e1/hm/main/a/status.json", "x"]
    yield ["s3", "cp", S3 + "check/../main/a/status.json", "x"]
    for op in ("sync", "mv", "presign", "website", "rm"):
        yield ["s3", op, run + "open/tests.jsonl", "x"]
    for op in ("get-object", "select-object-content", "copy-object", "list-objects-v2"):
        yield ["s3api", op, "--bucket", L.BUCKET, "--key", "e1/hm/main/a/closed/scores.jsonl", "x"]
    yield ["s3", "ls", run]
    yield ["ec2", "terminate-instances", "--instance-ids", "i-1"]
    yield ["ssm", "send-command"]


def test_no_command_that_could_reach_closed_is_run(monkeypatch):
    ran = []
    monkeypatch.setattr(L, "_proc", lambda argv: ran.append(argv) or pytest.fail("it ran"))
    for args in closed_attempts():
        with pytest.raises(L.Refused):
            L.aws_cli(L.BUCKET_REGION, args)
    assert ran == []


def test_every_key_a_run_leaves_but_four_is_refused(world):
    row = R.main_rows(selection(check_meta_sha256="a" * 64))[0]
    world.s3["main/a/job.py"] = world.bake("train", row, C1).encode()
    world.end("main/a")
    world.s3["main/a/boot.log"] = b"x"
    got = []
    for key in world.s3:
        try:
            L.fetch(key)
            got.append(key)
        except L.Refused:
            pass
    assert sorted(got) == ["main/a/open/meta.json", "main/a/open/tests.jsonl", "main/a/open/texts.jsonl",
                           "main/a/status.json"]


def test_there_is_one_way_to_start_a_process():
    text = (HERE / "launch_hm.py").read_text(encoding="ascii")
    tree = ast.parse(text)
    where = [(f.name, ast.unparse(n.func)) for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
             for n in ast.walk(f) if isinstance(n, ast.Call)]
    assert [f for f, c in where if c == "_proc"] == ["_git", "aws_cli"]
    assert [f for f, c in where if c.startswith(("subprocess.", "os.system", "os.popen", "os.exec", "os.spawn"))] == [
        "_proc"]
    assert not {n.name for x in ast.walk(tree) if isinstance(x, ast.Import) for n in x.names} & {
        "boto3", "requests", "socket", "urllib", "http"}


def test_every_printed_line_is_redacted(capsys):
    L.say("%s %s arn:aws:iam::%s:root %s %s" % (L.BUCKET, L.ACCOUNT, L.ACCOUNT, "AKIA" + "A" * 16, Path.home()))
    assert capsys.readouterr().out == "<bucket> <acct> <arn> <keyid> <home>\n"
    tree = ast.parse((HERE / "launch_hm.py").read_text(encoding="ascii"))
    prints = [f.name for f in tree.body if isinstance(f, ast.FunctionDef) for n in ast.walk(f)
              if isinstance(n, ast.Call) and ast.unparse(n.func) in ("print", "sys.stdout.write", "sys.stderr.write")]
    assert prints == ["say"]


# ---------------------------------------------------------------- --plan and the command line

def test_plan_contacts_nothing(monkeypatch, capsys):
    monkeypatch.setattr(L, "_proc", lambda argv: pytest.fail("a process was started"))
    monkeypatch.setattr(L, "RUNS", None)
    assert L.main(["--plan"]) == 0
    out = capsys.readouterr().out
    assert "USD 212.10" in out and "it fits" in out and out.count("no yes yet") + out.count('"') // 2 >= 7
    assert "USD   3.00" in out and "about USD 92 in all" in out and "26 run(s): USD  85.40" in out
    for m in R.MODELS:
        assert m["repo"] in out


@pytest.mark.parametrize("argv", [[], ["check"], ["--plan", "check"], ["check", "--submit"], ["other", "--status"],
                                  ["check", "--status", "--collect"], ["check", "--commit", C1, "--status"],
                                  ["--plan", "--allow-root"], ["check", "--status", "--submit"]])
def test_command_lines_that_dont_make_sense(world, argv):
    with pytest.raises(SystemExit):
        L.main(argv)
    assert world.argv == []


def test_a_dry_run_sends_nothing_and_writes_nothing(world, capsys):
    assert L.main(["check", "--commit", C1]) == 0
    assert "every check passes" in capsys.readouterr().out
    assert world.s3 == {} and world.up == {} and world.launches() == []
    assert [p for p in L.RUNS.rglob("*") if p.is_file()] == [], "no ledger, and the lock is gone again"
    assert sum("--dry-run" in a for a in world.argv) == len(L.REGION_ORDER)


# ---------------------------------------------------------------- the approvals

@pytest.mark.parametrize("cell", ["check", "download", "outside_read"])
def test_submit_refuses_while_a_needed_cell_is_empty(world, capsys, cell):
    world.appr[cell]["words"] = ""
    world.commit(C1)
    assert L.main(["check", "--commit", C1, "--submit"]) == 1
    assert world.argv == [] and "REFUSE: approvals.json: %s" % cell in capsys.readouterr().out
    assert L.main(["check", "--commit", C1]) == 1, "the dry run goes on to AWS and names the cell"
    out = capsys.readouterr().out
    assert world.argv and world.launches() == [] and "STILL NEEDED before --submit: approvals.json: %s" % cell in out


@pytest.mark.parametrize("words", [
    '2026-12-28: "no"', '2026-12-28: "no, don\'t launch it"', '2026-12-28: "never. Stop the study"',
    '2026-12-28: "wait"', '2026-12-28: "ask me again tomorrow"', '2099-01-01: "yes"', '2026-12-29: "yes"'])
def test_a_no_isnt_a_yes(world, words):
    world.appr["check"]["words"] = words
    world.commit(C1)
    assert L.main(["check", "--commit", C1, "--submit"]) == 1 and world.argv == []


def test_the_authors_real_answers_let_the_check_through(world):
    world.appr = json.loads((HERE / "approvals.json").read_text(encoding="ascii"))
    world.arn = "arn:aws:iam::1:root"
    world.commit(C1)
    assert L.main(["check", "--commit", C1]) == 1 and L.main(["check", "--commit", C1, "--allow-root"]) == 0
    assert world.appr["main"]["words"] == (
        '2026-12-26T00:04Z, typed by the author: "yes, launch stage A once the plan is locked"')
    worst = {stage: usd for stage, _, _, usd in R.plan_lines()}
    assert all(world.appr[stage]["usd"] >= worst[stage] - R.CENT for stage in ("check", "trial", "main"))
    assert sum(world.appr[stage]["usd"] for stage in ("check", "trial", "main")) <= R.LIMIT_USD


def test_the_root_user_needs_its_own_yes(world, capsys):
    world.arn = "arn:aws:iam::%s:root" % L.ACCOUNT
    assert L.main(["check", "--commit", C1, "--submit"]) == 1 and world.up == {}
    assert "root user" in capsys.readouterr().out
    world.appr["caller_root"]["words"] = ""
    world.commit(C1)
    world.argv.clear()
    for argv in (["check", "--commit", C1], ["check", "--status"], ["check", "--collect"]):
        assert L.main(argv + ["--allow-root"]) == 1 and world.argv == []
    world.appr["caller_root"]["words"] = '2026-12-28: "yes"'
    world.commit(C1)
    assert L.main(["check", "--commit", C1, "--submit", "--allow-root"]) == 0 and len(world.up) == 1
    assert L.main(["check", "--status"]) == 1 and L.main(["check", "--status", "--allow-root"]) == 0


def test_another_account_and_keys_in_the_environment(world, monkeypatch):
    world.account = "123456789012"
    assert L.main(["check", "--commit", C1]) == 1 and len(world.argv) == 1
    world.account = L.ACCOUNT
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    world.argv.clear()
    assert L.main(["check", "--commit", C1]) == 1 and world.argv == []


# ---------------------------------------------------------------- the pins and the frozen files

def change(world, how):
    if how == "not pushed":
        world.remote.discard(C1)
    elif how == "plan not pushed":
        world.remote.discard(PLAN)
    elif how == "plan not frozen":
        world.joint[PLAN]["plan.md"] = b"**Status: NOT FROZEN**\n"
        world.pins["plan"]["sha256"] = R.sha256(world.joint[PLAN]["plan.md"])
    elif how == "plan changed":
        world.joint[PLAN]["plan.md"] += b"x"
    elif how in ("plan", "cases", "lock"):
        world.pins[how]["sha256"] = ""
    elif how == "case changed":
        world.tree[F + "cases.json"] += b" "
    elif how == "code changed":
        world.tree[F + "hm_core.py"] += b"#\n"
    elif how == "judge changed":
        world.tree[JUDGE_FILE] += b"#\n"
    elif how == "not listed":
        world.tree[F + "new.py"] = b"#\n"
    elif how in ("README.md", "CONTRACT.md", "cases.json", "reward_judge.py"):      # in the commit, not in the list
        world.tree[L.FROZEN] = b"".join(x for x in world.tree[L.FROZEN].splitlines(True) if how.encode() not in x)
    elif how == "DEVIATIONS.md":
        world.tree[L.DEVIATIONS] = b"a change\n"
    elif how == "no list":
        del world.tree[L.FROZEN]
    elif how == "not ignored":
        world.ignored = False
    if how != "not pushed":
        world.commit(C1)
    if how == "tree":
        (L.HERE / "hm_core.py").write_bytes(b"other\n")
    elif how == "tree line ends":
        (L.HERE / "hm_core.py").write_bytes(world.tree[F + "hm_core.py"].replace(b"\n", b"\r\n"))
    elif how == "extra file":
        (L.HERE / "more.py").write_bytes(b"#\n")
    elif how == "tree approvals":
        (L.HERE / "approvals.json").write_bytes(b"{}\n")


@pytest.mark.parametrize("how", [
    "not pushed", "plan not pushed", "plan not frozen", "plan changed", "plan", "cases", "lock", "case changed",
    "code changed", "judge changed", "not listed", "README.md", "CONTRACT.md", "cases.json", "reward_judge.py",
    "DEVIATIONS.md", "no list", "not ignored", "tree", "tree line ends", "extra file", "tree approvals"])
def test_nothing_is_asked_of_aws_when_a_file_isnt_the_frozen_one(world, how):
    change(world, how)
    for more in ([], ["--submit"]):
        assert L.main(["check", "--commit", C1, *more]) == 1
    assert world.argv == [] and not (L.RUNS / "state" / "launch.lock").exists()


def test_a_bake_that_stops_or_doesnt_name_its_models_or_its_folder(world, monkeypatch, capsys):
    whole = world.bake
    bad = SimpleNamespace(bake=lambda *a: 1 / 0, BadBake=ZeroDivisionError)
    monkeypatch.setitem(sys.modules, "hm_bake", bad)
    assert L.main(["check", "--commit", C1, "--submit"]) == 1 and world.argv == []
    assert "hmcheck can't be baked" in capsys.readouterr().out
    for old, new in ((R.MODELS[1]["revision"], "main"), ("/tmp/hm_out", "/tmp/elsewhere")):
        monkeypatch.setitem(sys.modules, "hm_bake", SimpleNamespace(
            bake=lambda *a, old=old, new=new: whole(*a).replace(old, new), BadBake=ZeroDivisionError))
        assert L.main(["check", "--commit", C1, "--submit"]) == 1 and world.argv == []


# ---------------------------------------------------------------- the order

def test_trial_needs_a_collected_check_that_says_go(world, capsys):
    assert L.main(["trial", "--commit", C1, "--submit"]) == 1 and world.argv == []
    world.pin("selection", selection(check_meta_sha256="a" * 64), C2)
    assert L.main(["trial", "--commit", C2, "--submit"]) == 1 and world.argv == []
    assert "wasn't made from a check" in capsys.readouterr().out
    world.checked()
    good = json.loads(world.tree[F + "selection.json"])
    world.argv.clear()
    for over in ({"go": False}, {"judge_ok": False}, {"judge": None}):
        world.pin("selection", dict(good, **over), C2)
        for stage in ("trial", "main", "relaunch"):           # main and relaunch lack the trial's report as well
            capsys.readouterr()
            assert L.main([stage, "--commit", C2, "--submit"]) == 1 and world.argv == []
            assert ("Stage A ends there" in capsys.readouterr().out) == (stage == "trial")
    world.pin("selection", good, C2)
    assert L.main(["trial", "--commit", C2, "--submit"]) == 0


def refused(world, argv):
    """The launch is refused in the dry run and with --submit, and starts nothing."""
    n = len(world.up)
    return all(L.main(argv + more) == 1 and len(world.up) == n for more in ([], ["--submit"]))


def test_main_needs_a_trial_that_passed(world, capsys):
    world.tried()
    report = json.loads(world.tree[F + "trial_report.json"])
    for over, why in (({"meta_sha256": "0" * 64}, "isn't about the last trial"),
                      ({"outcome": "slow"}, "doesn't fit the trial's files or its time"),
                      ({"outcome": None}, "doesn't fit the trial's files or its time"),
                      ({"outcome": "fault"}, "the trial failed. It may run once more"),
                      ({"outcome": "fault", "pay_failed": True}, "That ends the study")):
        world.pin("trial_report", dict(report, **over), C3)
        assert refused(world, ["main", "--commit", C3]) and why in capsys.readouterr().out
    world.pin("trial_report", report, C3)
    assert L.main(["main", "--commit", C3]) == 0
    world.tree[F + "hm_core.py"] += b"# a change after the trial\n"
    world.freeze()
    world.commit(C3)
    assert refused(world, ["main", "--commit", C3]) and "changed since the trial" in capsys.readouterr().out


def test_nothing_launches_on_cases_that_the_check_didnt_use(world, capsys):
    world.checked()
    world.tree[F + "cases.json"] += b" "
    world.pins["cases"]["sha256"] = R.sha256(world.tree[F + "cases.json"])
    world.freeze()
    world.commit(C2)
    assert refused(world, ["trial", "--commit", C2])
    assert "the cases changed since the check" in capsys.readouterr().out


# ---------------------------------------------------------------- after the trial, and after the look

def test_after_a_slow_trial_main_needs_words_that_name_the_new_price(world, capsys):
    world.tried("slow", minutes=155)                          # 22 runs of 155 minutes at 1.877 are USD 106.68
    n = len(world.up)
    for words in ('2026-12-28: "yes to main"', '2026-12-28: "yes, USD 1070"', '2026-12-28: "yes, up to USD 90"'):
        world.appr["main"]["words"] = words
        world.commit(C3)
        capsys.readouterr()
        assert L.main(["main", "--commit", C3]) == 1, "the dry run goes on to AWS and names what's missing"
        out = capsys.readouterr().out
        assert "The trial took 155.0 minutes, and at that pace main's 22 runs come to USD 107" in out
        assert "STILL NEEDED" in out and "every other check passes" in out
        assert L.main(["main", "--commit", C3, "--submit"]) == 1 and len(world.up) == n
        assert "REFUSE: approvals.json: main's words don't name the new price" in capsys.readouterr().out
    assert refused(world, ["trial", "--commit", C3]), "a slow trial isn't run again"
    world.appr["trial"]["words"] = '2026-12-28: "yes, once more"'
    world.commit(C3)
    assert refused(world, ["trial", "--commit", C3])
    assert "only a fault is followed by a second trial" in capsys.readouterr().out
    world.appr["main"]["words"] = '2026-12-28: "no, USD 107 is too much"'
    world.commit(C3)
    assert L.main(["main", "--commit", C3, "--submit"]) == 1 and len(world.up) == n, "a no that names the price"
    world.appr["main"]["words"] = '2026-12-28: "yes, go on at USD 107"'
    world.commit(C3)
    assert L.main(["main", "--commit", C3, "--submit"]) == 0 and len(world.up) == n + 11


def test_the_report_cant_say_more_than_the_trials_time_does(world, capsys):
    world.tried()
    d = L.RUNS / "trial" / TRIAL
    for minutes, said, good in ((149.9, "pass", 1), (150, "pass", 0), (150, "slow", 1), (159.9, "slow", 1),
                                (160, "slow", 0), (149.9, "slow", 0), (160, "pass", 0)):
        meta, rec = (json.loads((d / n).read_text()) for n in ("open/meta.json", "collected.json"))
        meta["seconds"]["total"] = round(minutes * 60)        # as if the trial had taken this long
        rec["meta_sha256"] = R.sha256(dump(meta))
        (d / "open/meta.json").write_bytes(dump(meta))
        (d / "collected.json").write_bytes(dump(rec))
        world.appr["main"]["words"] = '2026-12-28: "yes, at %s"' % R.new_price(22, minutes * 60)
        world.pin("trial_report", {"outcome": said, "meta_sha256": rec["meta_sha256"]}, C3)
        capsys.readouterr()
        assert L.main(["main", "--commit", C3]) == (0 if good else 1), (minutes, said)
        assert ("doesn't fit the trial's files or its time" in capsys.readouterr().out) == (not good)


@pytest.mark.parametrize("crash", [False, True])
def test_a_fault_lets_the_trial_run_once_more_from_new_hashes(world, capsys, crash):
    world.tried("fault", ok=not crash)
    assert refused(world, ["main", "--commit", C3]) and "It may run once more" in capsys.readouterr().out
    assert refused(world, ["trial", "--commit", C3]) and "needs new words" in capsys.readouterr().out
    world.appr["trial"]["words"] = '2026-12-28: "yes, once more"'
    world.commit(C3)
    assert refused(world, ["trial", "--commit", C3])
    assert "DEVIATIONS.md isn't in the commit" in capsys.readouterr().out
    world.fixed(C4)
    whole = world.tree[L.DEVIATIONS]
    world.tree[L.DEVIATIONS] = b"The fault is fixed.\n"
    world.freeze()
    world.commit(C4)
    assert refused(world, ["trial", "--commit", C4])
    assert "doesn't give the new SHA-256 of %shm_core.py" % F in capsys.readouterr().out
    world.tree[L.DEVIATIONS] = whole
    world.freeze()
    world.commit(C4)
    assert L.main(["trial", "--commit", C4, "--submit"]) == 0
    assert world.ledger()[-1]["runs"][0]["run_id"] == TRIAL + "_r1"
    assert world.ledger()[-1]["runs"][0]["relaunch_of"] == TRIAL
    world.trial_over(TRIAL + "_r1", "pass", C5)
    assert L.main(["main", "--commit", C5, "--submit"]) == 0


def test_a_fault_outside_the_code_still_needs_its_write_up(world, capsys):
    world.tried("fault", ok=False)
    world.tree[L.DEVIATIONS] = b"The machine went away. No file changed.\n"
    world.appr["trial"]["words"] = '2026-12-28: "yes, once more"'
    world.commit(C4)
    assert refused(world, ["trial", "--commit", C4]) and "DEVIATIONS.md isn't listed" in capsys.readouterr().out
    world.freeze()
    world.commit(C4)
    assert L.main(["trial", "--commit", C4, "--submit"]) == 0


def test_old_hashes_with_an_old_write_up_dont_do(world, capsys):
    world.tree[L.DEVIATIONS] = b"An earlier change.\n"
    world.freeze()
    world.tried("fault")
    world.appr["trial"]["words"] = '2026-12-28: "yes, once more"'
    world.commit(C4)
    assert refused(world, ["trial", "--commit", C4]) and "no new hashes" in capsys.readouterr().out


@pytest.mark.parametrize("crash", [False, True])
def test_there_is_never_a_third_trial(world, capsys, crash):
    world.tried("fault")
    world.fixed(C4)
    assert L.main(["trial", "--commit", C4, "--submit"]) == 0
    assert refused(world, ["trial", "--commit", C4])
    world.trial_over(TRIAL + "_r1", "fault", C5, ok=not crash)
    world.tree[F + "hm_core.py"] += b"# another fix\n"
    world.fixed(C5)
    for stage in ("trial", "check"):
        world.appr[stage]["words"] = '2026-12-28: "yes, once more again"'
    world.commit(C5)
    capsys.readouterr()
    assert refused(world, ["trial", "--commit", C5]) and "a third one never runs" in capsys.readouterr().out
    assert refused(world, ["main", "--commit", C5]) and "that ends stage A" in capsys.readouterr().out
    assert refused(world, ["check", "--commit", C5]) and "a finished check is final" in capsys.readouterr().out
    assert len(world.launches()) == 3


def test_a_slow_second_trial_is_treated_like_a_slow_first_one(world, capsys):
    world.tried("fault")
    world.fixed(C4)
    assert L.main(["trial", "--commit", C4, "--submit"]) == 0
    world.trial_over(TRIAL + "_r1", "slow", C5, minutes=155)
    assert L.main(["main", "--commit", C5, "--submit"]) == 1
    assert "don't name the new price" in capsys.readouterr().out
    world.appr["main"]["words"] = '2026-12-28: "yes, at USD 107"'
    world.commit(C5)
    assert L.main(["main", "--commit", C5, "--submit"]) == 0


def test_a_second_trial_keeps_the_selection(world, capsys):
    world.tried("fault")
    sel = json.loads(world.tree[F + "selection.json"])
    world.pin("selection", dict(sel, judge="fallback"), C4)
    world.fixed(C4)
    assert refused(world, ["trial", "--commit", C4])
    assert "the pinned selection isn't the one that %s began with" % TRIAL in capsys.readouterr().out


def test_a_frozen_file_that_changes_between_the_check_and_the_trial_is_written_up(world, capsys):
    world.checked()
    world.tree[F + "hm_core.py"] += b"GAP = 1\n"
    world.freeze()
    world.commit(C3)
    assert refused(world, ["trial", "--commit", C3])
    assert "FROZEN.sha256 changed since hmcheck, and DEVIATIONS.md isn't in the commit" in capsys.readouterr().out
    world.tree[L.DEVIATIONS] = b"Something changed.\n"
    world.freeze()
    world.commit(C3)
    assert refused(world, ["trial", "--commit", C3])
    assert "doesn't give the new SHA-256 of %shm_core.py" % F in capsys.readouterr().out
    world.fixed(C3)
    assert L.main(["trial", "--commit", C3, "--submit"]) == 0


def test_a_second_trial_can_leave_room_for_one_relaunch_only(world, monkeypatch):
    monkeypatch.setattr(R, "MAX_TRAINING", 25)                # 2 trials, 22 main runs and 1 more, as 2 + 32 + 1 is 35
    world.tried("fault")
    world.fixed(C4)
    assert L.main(["trial", "--commit", C4, "--submit"]) == 0
    world.trial_over(TRIAL + "_r1", "pass", C5)
    world.train(C5, crashed=(1, 2))
    assert L.main(["relaunch", "--commit", C5, "--submit"]) == 0
    assert len([e for e in world.ledger() if e["stage"] == "relaunch"]) == 1
    assert sum(len(e["runs"]) for e in world.ledger() if e["stage"] != "check") == 25
    assert L.main(["relaunch", "--commit", C5, "--submit"]) == 1


def test_a_failed_pay_check_in_the_trial_ends_the_study(world, capsys):
    world.tried("fault", ok=False, state="pay_fault")
    world.fixed(C4)                                           # everything a second trial needs is there
    capsys.readouterr()
    world.appr["trial"]["words"] = '2026-12-28: "yes, again"'
    world.commit(C4)
    assert refused(world, ["trial", "--commit", C4])
    assert "failed pay check. That ends the study, and nothing launches" in capsys.readouterr().out


def test_nothing_launches_after_the_look(world, capsys):
    world.trained(crashed=(5,))
    for stage in R.STAGES:                                    # even with new words for every stage
        world.appr[stage]["words"] = '2026-12-28: "yes, again"'
    world.argv.clear()
    for outcome in ("undecided: lost runs", "stop", "go"):
        world.pin("LOOK", {"schema": "hm.look/1", "look": {"outcome": outcome}}, C3)
        for stage in R.STAGES:
            capsys.readouterr()
            assert refused(world, [stage, "--commit", C3])
            assert "it says %r. Nothing launches after it" % outcome in capsys.readouterr().out
    assert world.argv == []


def test_a_look_stays_made_when_an_older_commit_is_checked_out(world, capsys):
    world.trained(crashed=(5,))
    world.pin("LOOK", {"schema": "hm.look/1", "look": {"outcome": "undecided: lost runs"}}, C4)
    (L.HERE / "LOOK.json").unlink()
    for n, data in world.commits[C3].items():
        (world.top / "repo" / n).write_bytes(data)
    assert refused(world, ["relaunch", "--commit", C3])
    assert "has LOOK.json. Nothing launches after it" in capsys.readouterr().out


def test_a_look_that_isnt_committed_stops_it_too(world, capsys):
    world.trained(crashed=(5,))
    assert L.main(["relaunch", "--commit", C3]) == 0
    (L.HERE / "LOOK.json").write_text('{"look": {"outcome": "undecided: lost runs"}}')
    assert refused(world, ["relaunch", "--commit", C3]) and "undecided" in capsys.readouterr().out


def checked_badly(world, run_id, commit):
    """A check that leaves no meta.json."""
    assert L.main(["check", "--commit", commit, "--submit"]) == 0
    world.later(1)
    world.end("check/" + run_id, ok=False)
    world.down()
    assert L.main(["check", "--collect"]) == 0


def test_a_check_that_left_no_result_runs_once_more_and_never_a_third_time(world, capsys):
    assert L.main(["check", "--commit", C1, "--submit"]) == 0
    assert refused(world, ["check", "--commit", C1]) and "isn't over or isn't collected" in capsys.readouterr().out
    world.later(1)
    world.end("check/hmcheck", ok=False)
    world.down()
    assert L.main(["check", "--collect"]) == 0
    assert refused(world, ["check", "--commit", C1])
    out = capsys.readouterr().out
    assert "needs new words" in out and "DEVIATIONS.md isn't in the commit" in out
    world.fixed(C2, "check")
    whole = world.tree[L.DEVIATIONS]
    for text, why in ((b"The fault is fixed.\n", "doesn't give the new SHA-256 of %shm_core.py" % F), (whole, None)):
        world.tree[L.DEVIATIONS] = text
        world.freeze()
        world.commit(C2)
        assert L.main(["check", "--commit", C2]) == (1 if why else 0) and (why or "") in capsys.readouterr().out
    checked_badly(world, "hmcheck_r1", C2)
    assert [e["runs"][0]["run_id"] for e in world.ledger()] == ["hmcheck", "hmcheck_r1"]
    world.tree[F + "hm_core.py"] += b"# another fix\n"
    world.fixed(C3, "check")
    world.appr["check"]["words"] = '2026-12-28: "yes, a third time"'
    world.commit(C3)
    assert refused(world, ["check", "--commit", C3]) and "a third one never runs" in capsys.readouterr().out


def test_a_second_check_keeps_the_cases(world, capsys):
    checked_badly(world, "hmcheck", C1)
    world.tree[F + "cases.json"] += b" "
    world.pins["cases"]["sha256"] = R.sha256(world.tree[F + "cases.json"])
    world.fixed(C2, "check")
    assert refused(world, ["check", "--commit", C2]) and "a second try keeps them" in capsys.readouterr().out


def test_a_second_check_that_finishes_lets_the_trial_start(world):
    checked_badly(world, "hmcheck", C1)
    world.fixed(C2, "check")
    assert L.main(["check", "--commit", C2, "--submit"]) == 0
    world.later(1)
    meta = world.end("check/hmcheck_r1")
    world.down()
    assert L.main(["check", "--collect"]) == 0
    world.pin("selection", selection(check_meta_sha256=meta), C3)
    assert L.main(["trial", "--commit", C3]) == 0


@pytest.mark.parametrize("go", [True, False])
def test_a_finished_check_is_final(world, capsys, go):
    world.checked()
    if not go:
        world.pin("selection", dict(json.loads(world.tree[F + "selection.json"]), judge=None, judge_ok=False,
                                    go=False), C2)
        assert refused(world, ["trial", "--commit", C2]) and "Stage A ends there" in capsys.readouterr().out
    world.fixed(C3, "check")                                  # everything a second check needs is there
    assert refused(world, ["check", "--commit", C3]) and "a finished check is final" in capsys.readouterr().out


def test_main_stays_with_its_selection_and_launches_no_run_twice(world, capsys):
    world.tried()
    ledger = world.ledger()
    assert [e["selection_sha256"] for e in ledger] == [None, world.pins["selection"]["sha256"]]
    world.capacity = 6
    assert L.main(["main", "--commit", C3, "--submit"]) == 1
    world.capacity = 99
    ledger, sel = world.ledger(), json.loads(world.tree[F + "selection.json"])
    assert {e["selection_sha256"] for e in ledger[1:]} == {world.pins["selection"]["sha256"]}
    for x in sel["tasks"]:
        x["ok"] = True                                        # another list of runs, from the same check
    world.pin("selection", dict(sel, left=list(hm_core.TASKS)), C4)
    capsys.readouterr()
    assert refused(world, ["main", "--commit", C4])
    out = capsys.readouterr().out
    assert "isn't the one that the trial and main began with" in out and "no run id is launched twice" in out
    for e in ledger:                                          # each of the two rules is enough
        e["selection_sha256"] = world.pins["selection"]["sha256"]
    L.write_json(L.ledger_path(), ledger)
    assert refused(world, ["main", "--commit", C4])
    assert "began with" not in capsys.readouterr().out
    world.pin("selection", sel | {"tasks": json.loads(world.commits[C3][F + "selection.json"])["tasks"]}, C5)
    assert L.main(["main", "--commit", C5]) == 1 and "began with" in capsys.readouterr().out


def test_relaunch_waits_for_every_main_run(world, capsys):
    world.tried()
    assert L.main(["relaunch", "--commit", C3, "--submit"]) == 1
    world.capacity = 1
    assert L.main(["main", "--commit", C3, "--submit"]) == 1
    world.later(2.6)
    a, b = world.ledger()[2]["runs"]
    world.end("main/" + a["run_id"], ok=False)
    assert L.main(["main", "--collect"]) == 0
    assert "not over yet" in capsys.readouterr().out and not (L.RUNS / "main" / b["run_id"]).exists()
    assert L.main(["relaunch", "--commit", C3, "--submit"]) == 1
    assert "21 main runs aren't over" in capsys.readouterr().out


@pytest.mark.parametrize("name,data", [("open/tests.jsonl", b"{x\n"), ("open/texts.jsonl", None),
                                       ("closed/scores.jsonl", b"cut off"), ("closed/scores.jsonl", None),
                                       ("open/meta.json", b"{")])
def test_files_that_dont_fit_their_meta(world, name, data):
    assert L.main(["check", "--commit", C1, "--submit"]) == 0
    world.later(1)
    world.end("check/hmcheck")
    del world.s3["check/hmcheck/" + name]
    if data is not None:
        world.s3["check/hmcheck/" + name] = data
    world.down()
    assert L.main(["check", "--collect"]) == 0
    rec = json.loads((L.RUNS / "check" / "hmcheck" / "collected.json").read_text())
    assert not rec["whole"] and rec["meta_sha256"] is None and not (L.RUNS / "check" / "hmcheck" / "open").exists()


@pytest.mark.parametrize("rc", [1, None])
def test_a_failed_pay_check_stops_every_launch(world, capsys, rc):
    world.tried()
    world.capacity = 2
    assert L.main(["main", "--commit", C3, "--submit"]) == 1
    world.capacity = 99
    first = world.ledger()[2]["runs"][0]["run_id"]
    world.end("main/" + first, ok=False, state="pay_fault")
    if rc is None:                             # seen before the instance wrote the final status
        d = json.loads(world.s3["main/%s/status.json" % first])
        world.s3["main/%s/status.json" % first] = dump(dict(d, rc=None))
    n = len(world.up)
    for more in ([], ["--submit"]):
        assert L.main(["main", "--commit", C3, *more]) == 1 and len(world.up) == n
        assert "failed pay check" in capsys.readouterr().out
    assert L.main(["main", "--status"]) == 0 and "failed pay check" in capsys.readouterr().out


@pytest.mark.parametrize("bad", ["pay_ok", "deals_ok"])
def test_a_failed_pay_check_is_found_in_the_open_rows_when_the_last_status_is_missing(world, capsys, bad):
    world.tried()
    assert L.main(["main", "--commit", C3, "--submit"]) == 0
    world.later(2.6)
    ids = [r["run_id"] for e in world.ledger() if e["stage"] == "main" for r in e["runs"]]
    for rid in ids:
        world.end("main/" + rid)
    key = "main/" + ids[3]
    del world.s3[key + "/open/meta.json"]
    row = {"kind": "train", "pay_ok": True, "deals_ok": True}
    world.s3[key + "/open/tests.jsonl"] = dump(dict(row, **{bad: False}))
    world.s3[key + "/status.json"] = dump(dict(json.loads(world.s3[key + "/status.json"]), state="running", rc=None))
    world.down()
    capsys.readouterr()
    assert L.main(["main", "--collect"]) == 0
    out = capsys.readouterr().out
    assert "%-44s collected: a failed pay check\n" % ids[3] in out and "crash" not in out
    assert "WARNING: %s has a failed pay check" % ids[3] in out
    assert json.loads((L.RUNS / "main" / ids[3] / "collected.json").read_text())["status"]["state"] == "pay_fault"
    assert refused(world, ["relaunch", "--commit", C3]) and "That ends the study" in capsys.readouterr().out


# ---------------------------------------------------------------- the money

def test_the_ceilings_hold_before_a_submit(world, capsys):
    world.appr["check"]["usd"] = 6
    world.commit(C1)
    assert L.main(["check", "--commit", C1, "--submit"]) == 1 and world.up == {}
    assert "over the approved USD 6" in capsys.readouterr().out
    world.appr["check"]["usd"] = 6.2
    world.commit(C1)
    assert L.main(["check", "--commit", C1, "--submit"]) == 0


def test_ended_instances_count_at_their_hours_and_the_rest_at_their_timers(world, capsys):
    world.tried()                              # the check was up 1.1 hours at most, and the trial 1.3
    assert [e["hours"] for e in world.ledger()] == [1.1, 1.3]
    spent = sum(e["hours"] for e in world.ledger())
    world.appr["main"]["usd"] = 11 * 6.25 * 1.877 + 0.01
    world.commit(C3)
    assert L.main(["main", "--commit", C3, "--submit"]) == 0
    capsys.readouterr()
    assert L.main(["main", "--status"]) == 0
    assert "USD %.2f of 219" % ((spent + 11 * 6.25) * 1.877) in capsys.readouterr().out


def test_an_overdue_instance_is_named_and_blocks(world, capsys):
    world.tried()
    world.capacity = 1
    assert L.main(["main", "--commit", C3, "--submit"]) == 1
    world.capacity = 99
    world.later(8)
    capsys.readouterr()
    assert L.main(["main", "--commit", C3, "--submit"]) == 1
    assert "terminate-instances" in capsys.readouterr().out and len(world.up) == 3


@pytest.mark.parametrize("ended", [False, True])
def test_an_instance_that_ec2_left_out_once_isnt_forgotten(world, capsys, ended):
    """It's still up: its script never started, or both runs are over and the power-off hangs."""
    world.tried()
    world.capacity = 1
    assert L.main(["main", "--commit", C3, "--submit"]) == 1
    world.capacity = 99
    e = world.ledger()[2]
    world.later(2.6 if ended else 6.4)
    if ended:
        for r in e["runs"]:
            world.end("main/" + r["run_id"])
    x = world.up.pop(e["instance_id"])
    assert L.main(["main", "--status"]) == 0 and world.ledger()[2]["hours"] is not None
    world.up[e["instance_id"]] = x
    world.later(48)
    for argv in (["main", "--commit", C3], ["main", "--status"], ["main", "--commit", C3, "--submit"]):
        capsys.readouterr()
        L.main(argv)
        assert "%s is up long past its timer" % e["instance_id"] in capsys.readouterr().out
    assert world.ledger()[2]["hours"] is None and len(world.up) == 3


def left_out_once(world, stage, hours):
    """EC2 leaves an instance out of its answers once its timer has passed, and --collect runs then."""
    e = world.ledger()[-1]
    world.later(hours)
    x = world.up.pop(e["instance_id"])
    assert L.main([stage, "--collect"]) == 0 and world.ledger()[-1]["hours"] is not None
    world.up[e["instance_id"]] = x
    return e["runs"][0]["run_id"]


def test_a_failed_pay_check_stays_one_when_the_instance_shows_up_again(world, capsys):
    world.checked()
    assert L.main(["trial", "--commit", C2, "--submit"]) == 0
    key = "trial/" + TRIAL
    world.s3[key + "/open/tests.jsonl"] = dump({"kind": "train", "pay_ok": False, "deals_ok": True})
    world.s3[key + "/status.json"] = dump({"run_id": TRIAL, "state": "running", "step": 7, "rc": None, "error": None,
                                           "ts": R.utc_text(world.now)})
    left_out_once(world, "trial", 6)
    for _ in range(2):
        capsys.readouterr()
        assert L.main(["trial", "--status"]) == 0
        out = capsys.readouterr().out
        assert "%s has a failed pay check" % TRIAL in out and "is still up, and the study is over. End it: aws" in out
    world.down()
    assert L.main(["trial", "--collect"]) == 0
    assert world.ledger()[-1]["status"][TRIAL]["state"] == "pay_fault"
    out = capsys.readouterr().out
    assert "a failed pay check" in out and "is still up" not in out
    assert L.main(["trial", "--commit", C2, "--submit"]) == 1 and len(world.up) == 2


def test_a_run_collected_too_early_is_collected_again(world, capsys):
    assert L.main(["check", "--commit", C1, "--submit"]) == 0
    assert left_out_once(world, "check", 6) == "hmcheck"
    assert "a crash, since it left no meta.json" in capsys.readouterr().out
    world.fixed(C2, "check")
    assert L.main(["check", "--commit", C2, "--submit"]) == 1 and len(world.up) == 1
    assert "REFUSE: i-%017x is up, though its hours were final" % 1 in capsys.readouterr().out
    world.end("check/hmcheck")
    world.down()
    assert L.main(["check", "--collect"]) == 0 and "%-44s collected: whole" % "hmcheck" in capsys.readouterr().out
    assert refused(world, ["check", "--commit", C2]) and "a finished check is final" in capsys.readouterr().out


def test_no_more_of_main_before_a_run_with_no_last_word_is_collected(world, capsys):
    world.tried()
    world.capacity = 1
    assert L.main(["main", "--commit", C3, "--submit"]) == 1
    world.capacity = 99
    rid = world.ledger()[2]["runs"][0]["run_id"]
    world.s3["main/%s/open/tests.jsonl" % rid] = dump({"kind": "train", "pay_ok": False, "deals_ok": True})
    world.later(1)
    world.down()
    capsys.readouterr()
    assert L.main(["main", "--commit", C3, "--submit"]) == 1 and len(world.up) == 3
    assert "%s ended without a last word" % rid in capsys.readouterr().out
    assert L.main(["main", "--collect"]) == 0 and L.main(["main", "--commit", C3, "--submit"]) == 1
    assert "REFUSE: %s has a failed pay check" % rid in capsys.readouterr().out


def test_status_warns_of_an_instance_the_ledger_doesnt_know(world, capsys):
    world.up["i-x"] = {"InstanceId": "i-x", "region": EAST2, "State": {"Name": "running"}, "tag": L.PROJECT,
                       "ClientToken": "", "CpuOptions": {"CoreCount": 2, "ThreadsPerCore": 2}}
    for argv in (["check", "--status"], ["check", "--collect"]):
        assert L.main(argv) == 0 and "WARNING: instance i-x in %s has this stage's tag" % EAST2 in (
            capsys.readouterr().out)


def test_status_says_what_to_do_when_an_instance_sends_nothing(world, capsys):
    world.tried()
    assert L.main(["main", "--commit", C3, "--submit"]) == 0
    first = world.ledger()[2]
    for h, warned in ((0.2, 0), (0.1, 10)):                  # the first of the 11 has sent a status by then
        world.later(h)
        world.s3["main/%s/status.json" % first["runs"][0]["run_id"]] = dump({
            "run_id": first["runs"][0]["run_id"], "state": "running", "step": None, "rc": None, "error": None,
            "ts": R.utc_text(world.now)})
        capsys.readouterr()
        assert L.main(["main", "--status"]) == 0
        out = capsys.readouterr().out
        assert out.count("its shutdown timer may not be set") == out.count("terminate-instances") == warned
        assert first["instance_id"] + " --profile" not in out
    assert "nothing yet" in out and '"nothing yet"' in (HERE / "README.md").read_text(encoding="ascii")


# ---------------------------------------------------------------- the launch

def test_what_is_sent_to_ec2(world):
    assert L.main(["check", "--commit", C1, "--submit"]) == 0
    i, = world.up.values()
    s = i["spec"]
    assert s["InstanceType"] == "g6e.xlarge" and s["MinCount"] == s["MaxCount"] == 1
    assert s["InstanceInitiatedShutdownBehavior"] == "terminate" and "InstanceMarketOptions" not in s
    assert s["ImageId"] == L.REGIONS[EAST1]["ami"] and s["BlockDeviceMappings"][0]["Ebs"]["DeleteOnTermination"]
    lines = i["ud"].split("\n")
    assert lines[0] == "#!/bin/bash" and lines[1].startswith("shutdown -h +195 ")
    assert sorted(world.s3) == ["check/hmcheck/job.py", "check/hmcheck/job.py.lock"]
    assert "check/hmcheck=%s" % R.sha256(world.s3["check/hmcheck/job.py"]) in i["ud"]
    e, = world.ledger()
    assert (e["outcome"], e["instance_id"], e["region"], e["commit"]) == ("started", i["InstanceId"], EAST1, C1)
    assert e["runs"][0]["job_sha256"] == R.sha256(world.s3["check/hmcheck/job.py"])
    assert e["approval"]["words"] == '2026-12-28: "yes to check"'


def test_main_puts_two_runs_on_an_instance_and_goes_on_after_a_miss(world, capsys):
    world.tried()
    world.capacity = 4
    assert L.main(["main", "--commit", C3, "--submit"]) == 1
    assert "found no capacity" in capsys.readouterr().out
    got = [e for e in world.ledger() if e["stage"] == "main"]
    assert [e["outcome"] for e in got] == ["started"] * 4 + ["no_capacity"]
    world.capacity = 99
    assert L.main(["main", "--commit", C3, "--submit"]) == 0
    got = [e for e in world.ledger() if e["stage"] == "main" and e["outcome"] == "started"]
    rows = R.main_rows(json.loads(world.tree[F + "selection.json"]))
    assert [r["run_id"] for e in got for r in e["runs"]] == [r["run_id"] for r in rows]
    assert all("shutdown -h +375 " in world.up[e["instance_id"]]["ud"] for e in got)
    seeds = [i["ClientToken"] for i in world.up.values()]
    assert len(set(seeds)) == len(seeds) == 13


def test_the_quota_is_shared_with_every_other_instance(world):
    world.quota = 8.0
    for k, state in enumerate(("running", "running")):
        for region in L.REGION_ORDER:
            world.up["other%d%s" % (k, region)] = {
                "InstanceId": "other%d%s" % (k, region), "region": region, "State": {"Name": state}, "tag": "another",
                "ClientToken": "", "CpuOptions": {"CoreCount": 2, "ThreadsPerCore": 2}}
    assert L.main(["check", "--commit", C1, "--submit"]) == 1 and world.launches() == []
    del world.up["other0" + EAST2]
    assert L.main(["check", "--commit", C1, "--submit"]) == 0
    assert world.ledger()[0]["region"] == EAST2


def test_main_stops_when_the_quota_is_used_up(world, capsys):
    world.tried()
    world.quota = 8.0
    assert L.main(["main", "--commit", C3, "--submit"]) == 1
    assert "no region has quota left" in capsys.readouterr().out
    got = [e for e in world.ledger() if e["stage"] == "main"]
    assert [(e["outcome"], e["region"]) for e in got] == [("started", r) for r in L.REGION_ORDER for _ in (1, 2)]


def test_an_error_that_isnt_about_capacity_isnt_read_as_nothing_started(world, monkeypatch, capsys):
    real = world.aws

    def aws(region, op, args):
        if op == ["ec2", "run-instances"] and "--dry-run" not in args:
            return 254, b"", "An error occurred (InternalError) when calling the RunInstances operation"
        return real(region, op, args)
    monkeypatch.setattr(world, "aws", aws)
    assert L.main(["check", "--commit", C1, "--submit"]) == 1
    assert world.ledger()[0]["outcome"] == "in_flight" and "An instance may be up" in capsys.readouterr().out


def test_what_the_ledger_doesnt_know_blocks(world, capsys):
    world.s3["check/hmcheck/status.json"] = b"{}"
    assert L.main(["check", "--commit", C1, "--submit"]) == 1
    assert "S3 holds files of check/hmcheck" in capsys.readouterr().out
    world.s3.clear()
    world.up["i-x"] = {"InstanceId": "i-x", "region": EAST2, "State": {"Name": "running"}, "tag": L.PROJECT,
                       "ClientToken": "", "CpuOptions": {"CoreCount": 2, "ThreadsPerCore": 2}}
    assert L.main(["check", "--commit", C1, "--submit"]) == 1 and world.launches() == []
    assert "isn't in the ledger" in capsys.readouterr().out


# ---------------------------------------------------------------- a lost answer

def test_a_lost_answer_is_settled_by_its_client_token(world, capsys):
    world.lose = "after"
    assert L.main(["check", "--commit", C1, "--submit"]) == 1
    assert "STOPPED" in capsys.readouterr().out and world.ledger()[0]["outcome"] == "in_flight"
    world.lose = None
    for more in ([], ["--submit"]):
        assert L.main(["check", "--commit", C1, *more]) == 1
        assert "--status until it's settled" in capsys.readouterr().out
    assert len(world.up) == 1
    assert L.main(["check", "--status"]) == 0
    e, = world.ledger()
    assert (e["outcome"], e["instance_id"]) == ("started", next(iter(world.up)))


def test_a_ledger_that_cant_be_written_after_a_launch(world, monkeypatch, capsys):
    real, calls = L.write_json, []

    def write_json(path, obj):
        calls.append(path)
        if len(calls) == 2:
            raise PermissionError("held by another program")
        real(path, obj)
    monkeypatch.setattr(L, "write_json", write_json)
    assert L.main(["check", "--commit", C1, "--submit"]) == 1
    iid, out = next(iter(world.up)), capsys.readouterr().out
    assert "%s is up" % iid in out and "--instance-ids %s" % iid in out and "Run check --status now" in out
    assert world.ledger()[0]["outcome"] == "in_flight"
    assert L.main(["check", "--commit", C1, "--submit"]) == 1 and len(world.up) == 1
    assert L.main(["check", "--status"]) == 0 and world.ledger()[0]["instance_id"] == iid


def test_a_launch_that_started_nothing_is_only_given_up_after_a_while(world):
    world.lose = "before"
    assert L.main(["check", "--commit", C1, "--submit"]) == 1
    world.lose = None
    world.later(1.4)
    assert L.main(["check", "--status"]) == 0 and world.ledger()[0]["outcome"] == "in_flight"
    world.later(0.2)
    assert L.main(["check", "--status"]) == 0 and world.ledger()[0]["outcome"] == "none_started"
    assert L.main(["check", "--commit", C1, "--submit"]) == 0 and len(world.up) == 1
    assert [e["runs"][0]["run_id"] for e in world.ledger()] == ["hmcheck", "hmcheck"]


def test_cloudtrail_and_s3_have_a_say_before_nothing_started(world, capsys):
    world.lose = "before"
    assert L.main(["check", "--commit", C1, "--submit"]) == 1
    world.lose = None
    world.later(2)
    world.s3["check/hmcheck/boot.log"] = b"x"
    assert L.main(["check", "--status"]) == 1 and world.ledger()[0]["outcome"] == "in_flight"
    del world.s3["check/hmcheck/boot.log"]
    token = L.tokens(world.ledger()[0]["seed"], EAST1)[0]
    event = {"requestParameters": {"clientToken": token}, "eventTime": "2026-12-28T12:00:05Z",
             "responseElements": {"instancesSet": {"items": [{"instanceId": "i-0"}]}}}
    world.events = [{"CloudTrailEvent": json.dumps(dict(event, errorCode="Client.InsufficientInstanceCapacity"))},
                    {"CloudTrailEvent": json.dumps(event)}]
    assert L.main(["check", "--status"]) == 0
    e, = world.ledger()
    assert (e["outcome"], e["instance_id"]) == ("started", "i-0")


def test_a_lock_stops_every_command_that_asks_aws_and_says_what_to_do(world, capsys):
    (L.RUNS / "state").mkdir(parents=True)
    (L.RUNS / "state" / "launch.lock").write_text("pid 1\n")
    for argv in (["check", "--commit", C1], ["check", "--commit", C1, "--submit"], ["check", "--status"],
                 ["check", "--collect"]):
        assert L.main(argv) == 1 and "delete the file" in capsys.readouterr().out
    assert world.argv == [] and (L.RUNS / "state" / "launch.lock").exists()


def test_a_lock_that_cant_be_deleted_doesnt_fail_the_launch(world, monkeypatch, capsys):
    real, waits = Path.unlink, []

    def unlink(self, *a, **k):
        if self.name == "launch.lock":
            raise PermissionError("held")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(L.time, "sleep", waits.append)
    assert L.main(["check", "--commit", C1, "--submit"]) == 0 and len(world.up) == 1 and len(waits) == 4
    out = capsys.readouterr().out
    assert "1 of 1 instances launched" in out and "Delete the file by hand" in out and "FAILED" not in out


def test_a_ledger_that_doesnt_read_stops_everything(world):
    (L.RUNS / "state").mkdir(parents=True)
    for text in ("", "{}", '[{"outcome": "maybe"}]'):
        (L.RUNS / "state" / "ledger.json").write_text(text)
        assert L.main(["check", "--commit", C1]) == 1 and L.main(["check", "--status"]) == 1
    assert world.argv == []


def test_an_unexpected_error_is_told_by_type_and_place(world, monkeypatch, capsys):
    def bad(ledger):
        raise ValueError("0.7319")
    monkeypatch.setattr(L, "look", bad)
    assert L.main(["check", "--status"]) == 1
    out = capsys.readouterr().out
    assert "ValueError" in out and "0.7319" not in out


# ---------------------------------------------------------------- the real repository and the real bake

def test_the_git_functions_on_this_repository():
    head = L.resolve("HEAD")
    assert re.fullmatch(r"[0-9a-f]{40}", head) and L.resolve("no-such-commit") is None
    assert L.blob(head, L.FR1_LAUNCHER) == (L.ROOT / L.FR1_LAUNCHER).read_bytes() and L.blob(head, "nope") is None
    assert L.git_ignores("runs/hm/state/ledger.json") and not L.git_ignores(F + "launch_hm.py")
    assert not L.pushed("0" * 40)
    pins = json.loads((HERE / "pins.json").read_text(encoding="ascii"))
    assert set(pins) == {"schema", "plan", "cases", "lock", "selection", "trial_report", "look"}
    assert R.sha256(L.blob(head, pins["lock"]["path"])) == pins["lock"]["sha256"]


def test_git_finds_a_file_of_a_commit_that_isnt_checked_out(monkeypatch, tmp_path):
    first = L._git("rev-list", "--max-parents=0", "HEAD")[1].decode().split()[0]
    monkeypatch.setattr(L, "HERE", tmp_path)
    monkeypatch.setattr(L, "LOOK", F + "no-such-file")
    assert L.look_made(SimpleNamespace(commit=first)) is None
    monkeypatch.setattr(L, "LOOK", L.FR1_LAUNCHER)            # it isn't in the first commit, and it is in a later one
    assert re.fullmatch("commit [0-9a-f]{12} has LOOK.json", L.look_made(SimpleNamespace(commit=first)))


def test_the_real_bake_takes_these_rows():
    hm_bake = pytest.importorskip("hm_bake")
    sel = selection(check_meta_sha256="a" * 64)
    rows = R.main_rows(sel)
    crashed = [rows[0]["run_id"]]
    assert set(R.ROW_KEYS) == set(hm_bake.ROW_KEYS)
    for k in (0, 1):
        hm_bake.check_config("check", R.check_rows(k)[0])
        hm_bake.check_config("train", R.trial_rows(sel, k)[0])
    for r in rows + R.relaunch_rows(rows, crashed, []):
        hm_bake.check_config("train", r)
    pins = json.loads((HERE / "pins.json").read_text(encoding="ascii"))
    assert hm_bake.LOCK == (pins["lock"]["path"], pins["lock"]["sha256"])


def test_the_real_report_writes_what_main_reads(tmp_path):
    pilot_report = pytest.importorskip("pilot_report")
    (tmp_path / "run" / "open").mkdir(parents=True)
    record = {"whole": False, "why": "it left no meta.json", "status": {"state": "error", "rc": 1}}
    (tmp_path / "run" / "collected.json").write_text(json.dumps(record))
    assert pilot_report.trial(tmp_path / "run" / "open", tmp_path / "out") is False
    pins = json.loads((HERE / "pins.json").read_text())
    report = json.loads((tmp_path / "out" / Path(pins["trial_report"]["path"]).name).read_text())
    assert (report["outcome"], report["meta_sha256"], report["pay_failed"]) == ("fault", None, False)

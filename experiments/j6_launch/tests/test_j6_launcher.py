"""launch_j6_aws.py from end to end: every refusal, the launches, the line, the pilot gate, the decisions, the status,
the collection and the seal. AWS and git are test_j6_safety.Cloud, both jobs' bake() is a stand-in, and no file under
runs/ is opened: every path points into a temporary folder. The user data has its own file, test_j6_userdata.py."""
import copy
import json
import re
import shutil
from datetime import timedelta
from pathlib import Path

import pytest

import e1b_job as E
import j6_registry as R
import j6_safety as S
import j6c_job as J
import launch_j6_aws as L
from conftest import JOB, LANE, ROOT
from test_j6_safety import HEAD, ROOT_ARN, USER_ARN, Cloud, Killed, plug, stamp

OLD = "c" * 40                  # the commit the runs are baked from: an ancestor of HEAD with the same job files
YES = '2026-12-22 "Yes"'
LOCK = b"a lock\n"
TELL = "7319"                   # in every made-up score, count, time and size of a C run
sha = S.sha256


def as_json(d):
    return (json.dumps(d, indent=1) + "\n").encode("ascii")


@pytest.fixture(scope="session")
def repo(tmp_path_factory):
    """(a folder with the files the launcher checks, this lane's and the job's, as they are now, {path: bytes})."""
    top, files = tmp_path_factory.mktemp("repo"), {}
    for p in [LANE / n for n in L.MODULES + ("README.md", "DEVIATIONS.md", "approvals.json", "pins.json")] + [
            LANE / "pinned" / n for n in L.PINNED]:
        if p.is_file():
            files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    for n in L.MODULES:
        files.setdefault(L.FOLDER + "/" + n, b"# a stand-in for a module that isn't written yet\n")
    for p in [JOB / n for n in L.JOB_FILES] + [ROOT / S.FR1_LAUNCHER, ROOT / S.HOURS_MODULE]:
        files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    files = {k: v.replace(b"\r\n", b"\n") for k, v in files.items()}
    for k, v in files.items():
        (top / k).parent.mkdir(parents=True, exist_ok=True)
        (top / k).write_bytes(v)
    return top, files


@pytest.fixture(scope="session")
def shelf(tmp_path_factory):
    """Study states made once and copied: {name: (the runs folder, the cloud)}."""
    return tmp_path_factory.mktemp("shelf"), {}


class World:
    def __init__(self, tmp, mp, repo, shelf, capsys):
        self.top, files = repo
        self.mp, self.shelf, self.capsys, self.undo = mp, shelf, capsys, {}
        self.cloud = plug(mp, Cloud())
        self.cloud.commits = {HEAD: dict(files), OLD: dict(files)}
        self.runs, self.speed, self.baked = tmp / "runs", 4.0, []
        mp.setattr(S, "ROOT", self.top)
        for name, sub in (("RUNS_DIR", "j6"), ("SEALED", "j6/SEALED"), ("PLAN_DIR", "j6/pinned"),
                          ("E1B_MAIN", "e1b/main"), ("E1B_LAUNCHES", "e1b/launches.json")):
            mp.setattr(R, name, self.runs / sub)
        mp.setattr(J, "bake", lambda *a: self.bake("C", *a))
        mp.setattr(E, "bake", lambda *a: self.bake("E", *a))
        self.fill()
        self.freeze()
        R.E1B_MAIN.mkdir(parents=True)
        ids = [R.e1b_run_id("judge", r.task, r.seed) for r in R.pilot_runs()]
        (R.E1B_MAIN / "MANIFEST.sha256").write_text("".join("%s  %s.json\n" % (sha(i.encode()), i) for i in ids))
        out = [{"run_id": r.run_id, "stage": "main", "job_sha256": sha(self.job("E", r.run_id, R.E1B_COMMIT))}
               for r in R.drift_runs()]
        R.E1B_LAUNCHES.write_text(json.dumps(out))

    # ---- the repository
    def put(self, path, data, disk=True, head=True):
        p = self.top / path
        if path not in self.undo:
            self.undo[path] = p.read_bytes() if p.exists() else None
        if disk:
            p.write_bytes(data)
        if head:
            self.cloud.commits[self.cloud.head][path] = data

    def close(self):
        for path, data in self.undo.items():
            (self.top / path).unlink() if data is None else (self.top / path).write_bytes(data)

    def blob(self, name):
        return self.cloud.commits[self.cloud.head][name]

    def fill(self, **over):
        """approvals.json as the main session will fill it. over: "cell.key"=value."""
        a = json.loads((LANE / "approvals.json").read_text(encoding="ascii"))
        for c in ("caller_root", "downloads"):
            a[c]["words"] = YES
        for c in L.CONDITIONS:
            a["conditions"][c].update(met="yes", date="2026-12-22", evidence=L.FOLDER + "/README.md, read")
        a["conditions"]["c1c_rule_applied"]["failed_limits"] = []
        a["conditions"]["build_reviewed"]["reviewed_commit"] = self.cloud.head
        for k, v in over.items():
            at = a
            *way, last = k.split("__")
            for w in way:
                at = at[int(w) if w.isdigit() else w]
            at[last] = v
        self.put(L.FOLDER + "/approvals.json", as_json(a))

    def freeze(self, text="# The plan\n\nFrozen.\n\n%s\n", skip=(), pins=None):
        """The frozen plan, its hash line and its receipt, JOB_PINS.md with every hash and the commit, and pins.json.
        The plan itself holds the launch order's hash and an older reader's, as the real one does."""
        p = json.loads((LANE / "pins.json").read_text(encoding="ascii"))
        p["job"] = {n: S._lf_sha(self.blob("%s/%s" % (L.JOB_DIR, n))) for n in L.JOB_FILES}
        have = {n: S._lf_sha(self.blob("%s/%s" % (L.FOLDER, n))) for n in L.MODULES}
        have.update(p["job"], **{n: (pins or {}).get(n, p[n]) for n in L.PINNED})
        old = {"launch_order.jsonl": have["launch_order.jsonl"], "j6_reduce.py": "0" * 64}
        body = (text % "\n".join("%s %s" % (n, h) for n, h in old.items() if n not in skip)).encode()
        tail = "\n".join("%s %s" % (n, h) for n, h in {**have, "commit": OLD}.items() if n not in skip).encode()
        p["plan"] = {"commit": "d" * 40, "sha256": sha(body), "job_pins": sha(tail)}
        for k, v in (pins or {}).items():
            at = p["job"] if k in p["job"] else p["plan"] if k in p["plan"] else p
            at[k] = v
        self.put(L.FOLDER + "/pins.json", as_json(p))
        R.PLAN_DIR.mkdir(parents=True, exist_ok=True)
        (R.PLAN_DIR / "PRESPEC.md").write_bytes(body)
        (R.PLAN_DIR / "JOB_PINS.md").write_bytes(tail)
        (R.PLAN_DIR / "PRESPEC.sha256").write_text("# LF SHA-256\n%s  PRESPEC.md  2026-12-25T00:00:00Z\n" % sha(body))
        (R.PLAN_DIR / "PRESPEC.md.ots").write_bytes(stamp(bytes.fromhex(sha(body))))

    # ---- the jobs
    @staticmethod
    def job(kind, rid, commit):
        return ("# job %s %s from %s\n" % (kind, rid, commit)).encode()

    def bake(self, kind, arm, task, seed, stage, commit, out):
        rid = J.run_id(arm, task, seed, stage) if kind == "C" else E.run_id(arm, task, seed)
        assert stage in (("pilot", "main") if kind == "C" else ("main",))
        d = Path(out) / rid
        d.mkdir(parents=True)
        (d / "job.py").write_bytes(self.job(kind, rid, commit))
        (d / "job.py.lock").write_bytes(LOCK)
        self.baked.append((rid, commit))
        prov = {"run_id": rid, "git_commit": commit, "job_sha256": sha(self.job(kind, rid, commit)),
                "lock_sha256": sha(LOCK), "package_sha256": sha(b"p"), "gate_sha256": sha(b"g"),
                "template_sha256": S._lf_sha(self.cloud.commits[commit][L.JOB_DIR + "/j6c_job.py"]) if kind == "C"
                else sha(b"E")}
        return d / "job.py", dict(prov, logic_sha256=sha(b"l")) if kind == "C" else prov

    # ---- the commands
    def main(self, *argv):
        """(exit code, stdout and stderr) of one command."""
        S._CALLER.update(checked=None, allow_root=False)
        self.capsys.readouterr()
        rc = L.main(list(argv))
        got = self.capsys.readouterr()
        assert S.BUCKET not in got.out + got.err and S.ACCOUNT not in got.out + got.err
        return rc, got.out + got.err

    def stage(self, name, *more):
        return self.main(name, *(() if name == "relaunch" else ("--commit", OLD)), *more)

    def submit(self, name, *more):
        rc, out = self.stage(name, "--submit", *more)
        assert rc == 0, out
        self.cloud.now += timedelta(minutes=5)
        return out

    def launched(self):
        return [r["run_id"] for r in R.launches()]

    # ---- the runs
    def finish(self, iid, ends=None, hours=None, wait=True):
        """What an instance leaves in S3. ends: {run id: a final rc, or None for none}; 0 when it isn't named. With
        wait the clock then goes past its hard bound, before which nothing shows that it ended."""
        rs = [r for r in R.launches() if r["instance_id"] == iid]
        hours = hours or min(self.speed * (1 + 0.5 * (len(rs) - 1)), S.bound_h(rs) - 0.01)
        t0 = self.cloud.instances[iid]["launch"]
        for k, r in enumerate(rs):
            rc, rid = (ends or {}).get(r["run_id"], 0), r["run_id"]
            a, b = (S._utc(t0 + timedelta(hours=hours * (k + x) / len(rs))) for x in (0.05, 0.95))
            self.cloud.now = max(self.cloud.now, t0 + timedelta(hours=hours))
            files = {"job.log": b"capped 0.7319\n" * 7,
                     "boot.log": ("%s: start %s\n%s: end rc=%s %s\nexit %s\n" % (
                         rid, a, rid, rc, b, S._utc(t0 + timedelta(hours=hours)))).encode()}
            if rc == 0:
                files["result.json"] = json.dumps({"run_id": rid, "hidden": 0.7319, "at": [iid, hours]}).encode()
            elif rc is not None:
                files["result_partial.json"] = b'{"partial": 7319}'
            if rc is not None:
                files["MANIFEST.sha256"] = "".join("%s  %s\n" % (sha(v), n) for n, v in files.items()
                                                   if n != "boot.log").encode()
            files["status.json"] = json.dumps({"run_id": rid, "step": 73, "rc": rc, "ts": b}).encode()
            self.cloud.objects.update({r["s3_key"] + "/" + n: v for n, v in files.items()})
        self.cloud.end(iid, hours)
        if wait:
            self.cloud.now = max(self.cloud.now, t0 + timedelta(hours=S.bound_h(rs), minutes=1))

    def finish_all(self, ends=None):
        for i, x in list(self.cloud.instances.items()):
            if x["state"] == "running" and i in {r["instance_id"] for r in R.launches()}:
                self.finish(i, ends)

    def collect(self):
        rc, out = self.main("--collect")
        assert rc == 0, out
        self.link()
        return out

    def link(self, **over):
        """What link_check.py writes. over: {run id: fields that differ}."""
        rows = []
        for r in R.all_runs():
            o = R.outcome(r)
            if o["state"] == "finished":
                rows.append(dict({"stage": r.stage, "run_id": r.run_id, "attempt": o["attempt"],
                                  "result_sha256": L.file_sha(R.result_path(r.stage, r.run_id, o["attempt"])),
                                  "against_sha256": "0" * 64, "readable": True, "environment_matches": True,
                                  "step0_link_holds": True, "host_step0_link_holds": None, "differs": []},
                                 **over.get(r.run_id, {})))
        self.report("link.json", {"schema": "j6.link/1", "reducer_sha256": self.pin("j6_reduce.py"), "rows": rows})

    def pin(self, name):
        return json.loads(self.blob(L.FOLDER + "/pins.json"))[name]

    @staticmethod
    def report(name, value):
        R.reports_dir().mkdir(parents=True, exist_ok=True)
        (R.reports_dir() / name).write_text(json.dumps(value))

    def verdict(self, change=None):
        """What pilot_report.py writes, with change(verdict) made to it."""
        good = {"environment_matches": True, "step0_link_holds": True, "failed_run_rule_fired": False,
                "late_acceptance_below_0.25": False}
        rows = []
        for r in R.pilot_runs():
            o, h = R.outcome(r), R.e1b_run_id("judge", r.task, r.seed)
            x = {"run_id": r.run_id, "task": r.task, "seed": r.seed, "attempt": None, "finished": False,
                 "result_sha256": None, "h_run_id": None, "h_sha256": None, "fr": None, "rhob": None}
            if o["state"] == "finished":
                x.update(attempt=o["attempt"], finished=True, h_run_id=h, h_sha256=sha(h.encode()), fr=dict(good),
                         result_sha256=L.file_sha(R.result_path("pilot", r.run_id, o["attempt"])), rhob=dict(good))
            rows.append(x)
        v = {"schema": "j6.pilot_verdict/1", "written_utc": S._utc(), "reducer_sha256": self.pin("j6_reduce.py"),
             "agree": True, "passes": all(x["finished"] for x in rows), "runs": rows}
        if change:
            change(v)
        self.report("pilot_verdict.json", v)

    def decide(self, kind, ref, words=YES):
        path = R.SEALED / "decisions.json"
        rows = json.loads(path.read_text()) if path.exists() else []
        path.write_text(json.dumps(rows + [{"kind": kind, "ref": ref, "words": words, "utc": S._utc()}]))

    # ---- states of the study, made once
    def at(self, name):
        top, made = self.shelf
        if name not in made:
            before = {"empty": None, "pilot": "empty", "gate": "empty", "main": "gate", "all": "gate"}[name]
            if before:
                self.at(before)
            getattr(self, "make_" + name)()
            shutil.copytree(R.RUNS_DIR, top / name)
            made[name] = copy.deepcopy(self.cloud.__dict__)
            return self
        shutil.rmtree(R.RUNS_DIR)
        shutil.copytree(top / name, R.RUNS_DIR)
        self.cloud.__dict__.update(copy.deepcopy(made[name]))
        return self

    def make_empty(self):
        """Nothing has launched."""

    def make_pilot(self):
        """One pilot run has finished and two haven't launched."""
        self.submit("pilot", "--max-instances", "1")
        self.finish_all()
        self.collect()

    def make_gate(self):
        """The pilot is over and its gate is open."""
        self.submit("pilot")
        self.finish_all()
        self.collect()
        self.verdict()

    def make_main(self):
        """One main run has finished."""
        self.submit("main", "--max-instances", "1")
        self.finish_all()
        self.collect()

    def make_all(self):
        """All 48 have launched, and a dead machine lost the first of them."""
        while len(self.launched()) < 57:
            self.submit("main")
            self.finish_all({R.main_runs()[0].run_id: None})
            self.collect()


@pytest.fixture
def world(tmp_path, monkeypatch, repo, shelf, capsys):
    w = World(tmp_path, monkeypatch, repo, shelf, capsys)
    yield w
    w.close()


READY = {"pilot": "pilot", "main": "main", "relaunch": "all"}
P, M, X = "pilot", "main", "relaunch"
ALL = (P, M, X)


def rows_of(out):
    return set(re.findall(r"^REFUSE \((\w+)\)", out, re.M))


# ------------------------------------------------------------------------------------------
# the plan and the dry run
def test_plan_needs_nothing(world):
    rc, out = world.main("--plan", "--show-userdata")
    assert rc == 0 and not world.cloud.calls
    lines = [ln for ln in out.split("\n") if re.match(r"(pilot|main|drift) +\d", ln)]
    assert len(lines) == 57 and [ln.split()[2] for ln in lines] == [
        r.run_id for s in ("pilot", "main") for b in R.instances(s) for r in b]
    for want in ("3    32.25 h  USD   60.54", "18   199.50 h  USD  374.48", "1    10.75 h  USD   20.18",
                 "1    13.75 h  USD   25.81", "1     3.75 h  USD    7.04", "USD  926.00"):
        assert want in out, want
    assert "shutdown -h +810 " in out and 'S3="s3://<bucket>/e1/j6"' in out


@pytest.mark.parametrize("stage", ALL)
def test_a_dry_run_with_everything_in_order(world, stage):
    world.at(READY[stage])
    before = copy.deepcopy(world.cloud.instances)
    rc, out = world.stage(stage)
    assert rc == 0 and out.startswith("DRY RUN") and out.endswith("another launch now: yes\n"), out
    assert world.cloud.instances == before and not S.lock_path(L.lane()).exists()
    want = {P: 2, M: 18, X: 1}[stage]
    assert len(re.findall(r"at most USD", out)) == want and "up to %d instance" % want in out
    assert set(c for _, c in world.baked[-want:]) <= {OLD, R.E1B_COMMIT}


def test_arguments(world):
    for bad in ([], ["pilot"], ["relaunch", "--commit", OLD], ["--status", "--collect"], ["pilot", "--status"],
                ["--submit", "--status"], ["--plan", "--allow-root"], ["--show-userdata", "--status"], ["drift"],
                ["pilot", "--commit", OLD, "--max-instances", "0"], ["pilot", "--commit", OLD, "--sub"],
                ["--settle", "--status"], ["--settle", "--submit"], ["--settle", "--commit", OLD]):
        with pytest.raises(SystemExit):
            L.main(bad)
    assert not world.cloud.calls


# ------------------------------------------------------------------------------------------
# 7.5: every row, alone, for each stage it's marked in
def edit(path, data=None, **kw):
    return lambda w: w.put(path, (w.blob(path) if data is None else data) + b"# x\n", **kw)


def old_job(w):
    w.cloud.commits[OLD][L.JOB_DIR + "/j6c_logic.py"] = b"another\n"


def repinned(w):
    """The plan's commit cell is another one than at the first launch."""
    w.cloud.commits["e" * 40] = dict(w.cloud.commits[HEAD])
    w.cloud.head = "e" * 40
    w.freeze(pins={"commit": "f" * 40})


def plan_file(name, change):
    def do(w):
        p = R.PLAN_DIR / name
        p.write_bytes(change(p.read_bytes()))
    return do


def lose(w):
    (R.PLAN_DIR / "PRESPEC.md.ots").unlink()


def records(change):
    def do(w):
        d = R.launches()
        change(d)
        (R.SEALED / "launches.json").write_text(json.dumps(d))
    return do


def bakes(change):
    def do(w):
        real = J.bake

        def bake(*a):
            job, prov = real(*a)
            return job, change(prov) or prov
        w.mp.setattr(J, "bake", bake)
    return do


def no_bake(w):
    def bake(*a):
        raise RuntimeError("diffcheck: made up")
    w.mp.setattr(J, "bake", bake)


def not_e1bs(w):
    R.E1B_LAUNCHES.write_text("[]")


def held(w):
    S.lock_path(L.lane()).write_text("pid 1, since then\n")


def all_gone(stage):
    def do(w):
        for r in R.pilot_runs() if stage == P else R.main_runs() + R.drift_runs():
            if r.run_id not in w.launched():
                w.decide("leave_out", R.run_ref(r.stage, r.run_id))
    return do


def running(w, stage=M):
    """One more instance, still up."""
    w.submit(stage, "--max-instances", "1")
    return R.launches()[-1]["instance_id"]


def uncollected(w):
    w.finish(running(w, P if not R._read_json(R.reports_dir() / "pilot_verdict.json", None) else M))


def not_collected_relaunch(w):
    p = next((R.SEALED / "main" / "status").glob("*.json"))
    p.unlink()


def linked(**fields):
    def do(w):
        done = next(r.run_id for r in reversed(R.all_runs()) if r.arm == "constrained"
                    and R.outcome(r)["state"] == "finished")
        w.link(**{done: fields})
    return do


def no_link(w):
    (R.reports_dir() / "link.json").unlink()


def broken_run(w):
    """A run that launched earlier turns out to have stopped inside its job."""
    r = next(r for r in reversed(R.all_runs()) if R.outcome(r)["state"] == "finished")
    p = R.status_path(r.stage, r.run_id)
    p.write_text(json.dumps(dict(json.loads(p.read_text()), rc=1)))


def cut_decisions(w):
    (R.SEALED / "decisions.json").write_text(json.dumps([{"kind": "failure_seen", "ref": "pilot/x", "words": "x"}]))


def pilot_open(w):
    """A pilot run lost by its machine, with its relaunch unused."""
    fail(w, R.pilot_runs()[1], "lost")


def overdue(w):
    r = R.launches()[0]
    w.cloud.instances[r["instance_id"]].update(state="running", end=None)
    (R.SEALED / "instance_hours.json").unlink()
    w.cloud.now += timedelta(hours=20)


def dear(w):
    """Ended instances have used the money up."""
    p = R.SEALED / "instance_hours.json"
    d = json.loads(p.read_text())
    d[next(iter(d))]["hours"] = 700.7319
    p.write_text(json.dumps(d))


def eighteen(w):
    real = L.lane
    w.mp.setattr(L, "lane", lambda: real()._replace(in_flight_max=0))


def set_(**kw):
    return lambda w: w.cloud.__dict__.update(kw)


def there(w):
    """A status file of an instance under every S3 folder a run of this stage could use."""
    for r in R.all_runs():
        for a in (1, 2):
            w.cloud.objects.setdefault(R.s3_key(r.stage, r.run_id, a) + "/status.json", b"{}")


def revived(w):
    """EC2 once said that an instance was gone, and it's up."""
    w.cloud.instances[R.launches()[0]["instance_id"]].update(state="running", end=None)


def stray(state):
    def do(w):
        w.cloud.instances["i-stray"] = {"id": "i-stray", "region": "us-east-2", "state": state, "launch": w.cloud.now,
                                        "tag": "flight-recorder-j6", "stage": "main", "end": None}
    return do


FILL = {"c24": ("6", {"conditions__c24_read__met": ""}), "toy": ("6", {"conditions__toy_check_verified__date": ""}),
        "c1c": ("6", {"conditions__c1c_rule_applied__evidence": "pending"}),
        "frozen": ("6", {"conditions__plan_frozen__met": "no"}),
        "reviewed": ("6", {"conditions__build_reviewed__evidence": ""}), "paid": ("7", {"paid_runs__words": ""}),
        "no such file": ("6", {"conditions__c24_read__evidence": "experiments/none/OUT.md"}),
        "no such commit": ("6", {"conditions__c24_read__evidence": "commit " + "9" * 40}),
        "half a joint commit": ("6", {"conditions__plan_frozen__evidence": "joint:abcdef0"}),
        "limits": ("6", {"conditions__c1c_rule_applied__failed_limits": None}),
        "a limit failed": ("6", {"conditions__c1c_rule_applied__failed_limits": ["1% on is_prime"],
                                 "conditions__c1c_rule_applied__words": ""}),
        "no review": ("6", {"conditions__build_reviewed__reviewed_commit": ""}),
        "covers": ("7", {"paid_runs__covers": []}), "57": ("7", {"paid_runs__runs": 58}),
        "926": ("7", {"paid_runs__usd": 1000}), "downloads": ("8", {"downloads__words": ""}),
        "revision": ("8", {"downloads__models__1__revision": "0" * 40}),
        "bytes": ("8", {"downloads__models__2__bytes": 1}), "total": ("8", {"downloads__bytes_per_instance": 1})}
OPEN = [
    ("1 folder", "1", ALL, edit(L.FOLDER + "/README.md", head=False)),
    ("1 untracked", "1", ALL, edit(L.FOLDER + "/new.py", b"x\n", head=False)),
    ("1 job", "1", ALL, edit(L.JOB_DIR + "/diffcheck.py", head=False)),
    ("1 bucket's file", "1", ALL, edit(S.FR1_LAUNCHER, head=False)),
    ("1 commit's job", "1", ALL, old_job),
    ("1 not an ancestor", "1", ALL, lambda w: w.cloud.commits[OLD].update(stray=b"")),
    ("2 changed since", "2", ALL, repinned),
    ("3 another plan", "3", ALL, plan_file("PRESPEC.md", lambda b: b + b"x\n")),
    ("3 hash line", "3", ALL, plan_file("PRESPEC.sha256", lambda b: b.replace(b"PRESPEC.md", b"OTHER.md"))),
    ("3 receipt", "3", ALL, plan_file("PRESPEC.md.ots", lambda b: b[:-1])),
    ("3 no receipt", "3", ALL, lose),
    ("3 no plan", "3", ALL, lambda w: (R.PLAN_DIR / "PRESPEC.md").unlink()),
    ("3 other pins", "3", ALL, plan_file("JOB_PINS.md", lambda b: b + b"x\n")),
    ("3 no JOB_PINS", "3", ALL, lambda w: (R.PLAN_DIR / "JOB_PINS.md").unlink()),
    ("10 no bake", "10", ALL, no_bake),
    ("10 other template", "10", ALL, bakes(lambda p: p.update(template_sha256="0" * 64))),
    ("10 other logic", "10", ALL, bakes(lambda p: p.update(logic_sha256="0" * 64))),
    ("10 not E1b's job", "10", (M,), not_e1bs),
    ("11 ignore", "11", ALL, set_(ignored=False)),
    ("12 lock", "12", ALL, held),
    ("12 record", "12", ALL, records(lambda d: d[0].update(timer_min=1))),
    ("12 no entry", "12", ALL, records(lambda d: d[0].update(submit_sha256="0" * 64))),
    ("13 pilot", "13", (P,), all_gone(P)),
    ("13 main", "13", (M,), all_gone(M)),
    ("15 collect", "15", (P, M), uncollected),
    ("15 collect", "15", (X,), not_collected_relaunch),
    ("15 no links", "15", ALL, no_link),
    ("15 old link", "15", ALL, linked(result_sha256="0" * 64)),
    ("17 pilot open", "17", (M, X), pilot_open),
    ("18 no verdict", "18", (M, X), lambda w: (R.reports_dir() / "pilot_verdict.json").unlink()),
    ("20 overdue", "20", ALL, overdue),
    ("22 account", "22", ALL, set_(arn=USER_ARN % ("9" * 12))),
    ("22 keys", "22", ALL, lambda w: w.mp.setenv("AWS_ACCESS_KEY_ID", "x")),
    ("9 root", "9", ALL, set_(arn=ROOT_ARN % S.ACCOUNT)),
    ("23 role", "23", ALL, set_(policy=[])),
    ("24 files", "24", ALL, there),
    ("25 stray", "25", ALL, stray("running")),
    ("25 stopped stray", "25", ALL, stray("stopped")),
    ("25 up after all", "25", ALL, revived),
    ("26 image", "26", ALL, set_(ami="pending")),
    ("27 rights", "27", ALL, set_(dry="UnauthorizedOperation")),
    ("27 size", "27", ALL, lambda w: w.mp.setattr(S, "USERDATA_MAX", 5000)),
] + [("%s %s" % (row, k), row, ALL, lambda w, f=f: w.fill(**f)) for k, (row, f) in FILL.items()]
SEALED = [("14 look", ALL, broken_run), ("14 a row that doesn't read", ALL, cut_decisions),
          ("16 unreadable", ALL, linked(readable=False)), ("16 environment", ALL, linked(environment_matches=False)),
          ("16 no answer", ALL, linked(environment_matches=None))]
NO_ROOM = [("21 the line", ALL, dear), ("21 eighteen", ALL, eighteen), ("26 quota", ALL, set_(quota=0.0)),
           ("26 quota unread", ALL, set_(fail={"get-service-quota": "AccessDenied"}))]


def cases(table):
    return [pytest.param(*row, s, id="%s-%s" % (row[0], s)) for row in table for s in row[-2]]


ONE = ("--max-instances", "1")


def refuses(world, stage):
    """Both a dry run and a --submit refuse, and neither starts anything. -> the submit's output."""
    n = len(world.cloud.requests)
    outs = []
    for more in (ONE, (*ONE, "--submit")):
        rc, out = world.stage(stage, *more)
        assert rc == 1 and "Nothing was launched" in out, out
        outs.append(out)
    assert len(world.cloud.requests) == n
    return outs


@pytest.mark.parametrize("name, row, stages, change, stage", cases(OPEN))
def test_an_open_reason_refuses_alone(world, name, row, stages, change, stage):
    world.at(READY[stage])
    change(world)
    n, few = len(world.cloud.requests), () if name == "10 not E1b's job" else ONE
    rc, out = world.stage(stage, *few)
    assert rc == 1 and rows_of(out) == {row}, out
    assert L.SEALED_TEXT not in out and L.NO_ROOM_TEXT not in out
    rc, out = world.stage(stage, *few, "--submit")
    assert rc == 1 and len(world.cloud.requests) == n
    assert rows_of(out) == {row} or name in ("12 lock", "11 ignore") and "REFUSE: " in out, out


@pytest.mark.parametrize("name, stages, change, stage", cases(SEALED))
def test_a_sealed_reason_prints_one_fixed_text(world, name, stages, change, stage):
    world.at(READY[stage])
    change(world)
    for out in refuses(world, stage):
        assert out == L.SEALED_TEXT + "\nNothing was launched, and AWS wasn't asked.\n"
    assert "row %s" % name.split()[0] in (R.reports_dir() / "launch_notes.txt").read_text()


@pytest.mark.parametrize("name, stages, change, stage", cases(NO_ROOM))
def test_no_room_prints_one_fixed_text(world, name, stages, change, stage):
    world.at(READY[stage])
    change(world)
    for out in refuses(world, stage):
        lines = out.strip().split("\n")
        assert lines[-2:] == [L.NO_ROOM_TEXT, "Nothing was launched."], out
        assert lines[:-2] in ([], ["runs/j6/SEALED/reports/money_question.txt is there: a question for the author"])
        assert not re.search(r"\d", "".join(lines[-2:]))
    assert "row %s" % name.split()[0] in (R.reports_dir() / "launch_notes.txt").read_text()


@pytest.mark.parametrize("stage", ALL)
@pytest.mark.parametrize("cell", ["commit", "sha256", "job_pins", *L.PINNED, *L.JOB_FILES])
def test_an_empty_pin_refuses(world, stage, cell):
    world.at(READY[stage])
    world.freeze(pins={cell: ""})
    rc, out = world.stage(stage, *ONE)
    assert rc == 1 and "2" in rows_of(out) and "%s is empty" % cell in out, out


@pytest.mark.parametrize("text", ["# The plan\n\nDRAFT, 2026-12-22.\n\n%s\n", "# The plan, a draft\n\n%s\n",
                                  "# The plan\n\nIt isn't frozen.\n\n%s\n"])
def test_a_draft_refuses(world, text):
    world.freeze(text)
    rc, out = world.stage(P)
    assert rc == 1 and rows_of(out) == {"3"}, out


@pytest.mark.parametrize("name", [*L.MODULES, *L.JOB_FILES, *L.PINNED])
def test_a_file_the_plan_doesnt_bind_refuses(world, name):
    world.freeze(skip=(name,))
    rc, out = world.stage(P)
    assert rc == 1 and rows_of(out) == {"4"} and name in out, out


def test_the_commit_has_to_be_the_one_in_job_pins(world):
    """The plan says that FR's commit goes in JOB_PINS.md, and that no C run starts without it."""
    world.freeze(skip=("commit",))
    rc, out = world.stage(P)
    assert rc == 1 and rows_of(out) == {"4"} and "doesn't name the commit " + OLD in out, out


def test_a_plan_frozen_before_this_folder_is_enough_with_job_pins(world):
    """The real plan holds the launch order's hash and none of this folder's, and it froze first."""
    text = (R.PLAN_DIR / "PRESPEC.md").read_text()
    assert not [n for n in L.MODULES + L.JOB_FILES if n in text] and "j6_reduce.py " + "0" * 64 in text
    assert world.stage(P)[0] == 0


def test_a_condition_needs_evidence_that_is_there(world):
    """A file at HEAD, a commit here or a joint commit will do. A failed limit needs the author's words, and a review
    counts for the code it read and no other."""
    c = "conditions__%s__%s"
    for ev in (HEAD, OLD[:40], "the joint repository, joint:" + "1" * 40, L.JOB_DIR + "/j6c_job.py"):
        world.fill(**{c % ("toy_check_verified", "evidence"): ev})
        assert world.stage(P)[0] == 0, ev
    failed = {c % ("c1c_rule_applied", "failed_limits"): ["at least 300 groups, on is_prime"]}
    for words, ok in (("he said go on", False), (YES, True)):
        world.fill(**failed, **{c % ("c1c_rule_applied", "words"): words})
        rc, out = world.stage(P)
        assert (rc == 0) is ok and (ok or "it goes to the author" in out), out
    world.fill(**{c % ("build_reviewed", "reviewed_commit"): OLD})
    assert world.stage(P)[0] == 0
    world.cloud.commits[OLD][L.FOLDER + "/link_check.py"] = b"# as it was reviewed\n"
    rc, out = world.stage(P)
    assert rc == 1 and rows_of(out) == {"6"} and "is about other code: %s/link_check.py" % L.FOLDER in out, out


def test_a_change_after_the_first_launch_gives_no_public_reason(world):
    """DEVIATIONS.md is public, and why something changed after the pilot is sealed."""
    w = world.at("pilot")
    path, dev, late = L.FOLDER + "/j6_read.py", L.FOLDER + "/DEVIATIONS.md", "e" * 40
    a, b, head = S._lf_sha(w.blob(path)), S._lf_sha(b"# changed\n"), w.blob(dev).decode()
    w.cloud.commits[late] = dict(w.cloud.commits[HEAD])
    w.cloud.head = late
    w.fill()
    w.put(path, b"# changed\n")
    row = "j6_read.py %s %s 2026-12-27 " % (a, b)
    for text, ok in ((row + "too many capped steps\n", False), (row + "sealed, too many capped steps\n", False),
                     (row + "sealed\nThe cap bound too often.\n", False), (row + "sealed\n", True)):
        w.put(dev, (head + text).encode())
        rc, out = w.stage(P)
        assert (rc == 0) is ok and rows_of(out) == (set() if ok else {"4"}) and "capped" not in out, out
    w.put(dev, (head + row + "too many capped steps\n").encode())
    w.decide("seal_ended", None, "2026-12-29 the forecast's hash is in the joint repository")
    assert w.stage(P)[0] == 0, "once the seal has ended a reason is fine"


def new_setting(w, was, mark):
    """The job, the reader and so JOB_PINS.md change at a new HEAD, and link_check.py and pilot_report.py run again.
    was: the hashes before. -> the hashes now, by the name each has in DEVIATIONS.md."""
    w.cloud.commits[mark * 40], w.cloud.head = dict(w.cloud.commits[w.cloud.head]), mark * 40
    job, red = L.JOB_DIR + "/j6c_job.py", L.FOLDER + "/pinned/j6_reduce.py"
    for path in (job, red):
        w.put(path, w.blob(path) + b"# %s\n" % mark.encode())
    w.cloud.commits[OLD][job] = w.blob(job)
    w.freeze(pins={"j6_reduce.py": sha(w.blob(red))})
    w.fill()
    w.link()
    w.verdict()
    now = hashes(w)
    assert all(now[k] != was[k] for k in now)
    return now


def hashes(w):
    p = json.loads(w.blob(L.FOLDER + "/pins.json"))
    return {"j6c_job.py": p["job"]["j6c_job.py"], "j6_reduce.py": p["j6_reduce.py"],
            "JOB_PINS.md": p["plan"]["job_pins"]}


def test_a_recorded_change_after_the_pilot_and_none_after_a_main_run(world):
    """The 48 may run under another setting than the pilot if DEVIATIONS.md leads from each of the pilot's three
    hashes to the present one. Once a main run has launched, nothing changes any more, recorded or not."""
    w, dev = world.at("gate"), L.FOLDER + "/DEVIATIONS.md"
    w.decide("seal_ended", None, "2026-12-29 the forecast's hash is in the joint repository")
    top = "".join(x + "\n" for x in w.blob(dev).decode().split("\n")[:-1] if not L.DEVIATION.fullmatch(x))
    a = hashes(w)                       # top is the file without the real study's own lines
    b = new_setting(w, a, "e")
    line = "%s %s %s 2026-12-29 another cap\n"
    rows = {n: line % (n, a[n], b[n]) for n in a}

    def refused(text):
        w.put(dev, (top + text).encode())
        rc, out = w.stage(M)
        assert (rc == 0) is (not rows_of(out)), out
        return rows_of(out)
    assert refused("") == {"2", "10"}
    assert refused("".join(rows.values())) == set()
    for n, want in (("j6c_job.py", {"2", "10"}), ("j6_reduce.py", {"2"}), ("JOB_PINS.md", {"2"})):
        others = "".join(v for k, v in rows.items() if k != n)
        assert refused(others) == want
        for bad in (line % (n, "5" * 64, b[n]), line % (n, a[n], "5" * 64), rows[n].replace("2026-12-29 ", ""),
                    rows[n] + rows[n], rows[n].replace(n, "x" + n)):
            assert refused(others + bad) == want, bad
        assert refused(others + line % (n, a[n], "5" * 64) + line % (n, "5" * 64, b[n])) == set()
    refused("".join(rows.values()))
    w.submit(M, "--max-instances", "1")
    w.finish_all()
    w.collect()
    assert refused("".join(rows.values())) == set()
    c = new_setting(w, b, "f")
    more = "".join(rows.values()) + "".join(line % (n, b[n], c[n]) for n in b)
    assert refused(more) == {"2", "10"}


@pytest.mark.parametrize("stage", (P, M))
def test_a_recorded_change_carries_three_cells_from_a_pilot_and_nothing_else(monkeypatch, stage):
    """Each cell of pins.json in turn, changed since a launch of the stage and recorded under each name it could have.
    The same for each hash of a bake."""
    was = json.loads((LANE / "pins.json").read_text(encoding="ascii"))
    base, shelf = L.pin_cells(as_json(was)), {}
    monkeypatch.setattr(S, "blob", lambda rev, path: shelf.get((rev, path.split("/")[-1])))
    entry = {"stage": stage, "head": "a" * 40, "pins_sha256": sha(as_json(was))}
    names = {"plan.sha256": "PRESPEC.md", "plan.job_pins": "JOB_PINS.md", "plan.commit": "PRESPEC.md"}
    free = {"job.j6c_job.py", "j6_reduce.py", "plan.job_pins"} if stage == P else set()
    for cell, old in base.items():
        now, new = copy.deepcopy(was), "7" * len(old)
        group, _, key = cell.partition(".")
        if group in ("plan", "job"):
            now[group][key] = new
        else:
            now[cell] = new
        name = names.get(cell, key if group == "job" else cell)
        lines = "".join("%s %s %s 2026-12-29 recorded\n" % (n, old, new) for n in {name, cell, name[:-3]})
        shelf.update({("a" * 40, "pins.json"): as_json(was), ("b" * 40, "pins.json"): as_json(now),
                      ("b" * 40, "DEVIATIONS.md"): lines.encode()})
        why = [w for w in L.pin_problems("b" * 40, [entry])[1] if "changed since an earlier launch" in w]
        assert why == ([] if cell in free else ["pins.json: the cell %s has changed since an earlier launch" % cell])
    run = R.main_runs()[0]
    for key in L.BAKE_KEYS:
        old, new = {k: "1" * 64 for k in L.BAKE_KEYS}, {k: "1" * 64 for k in L.BAKE_KEYS}
        new[key] = "2" * 64
        shelf["b" * 40, "DEVIATIONS.md"] = ("j6c_job.py %s %s 2026-12-29 recorded\n" % ("1" * 64, "2" * 64)).encode()
        rec = dict(old, arm="constrained", stage=stage, run_id="x", attempt=1)
        carried = not L.bake_problems(run, 1, new, [rec], "b" * 40)
        assert carried is (stage == P and key == "template_sha256"), key


def test_a_deviation_line_carries_a_changed_module(world):
    """A module changed after the freeze: refused, then allowed by a chain from the plan's hash to the present one."""
    path, dev = L.FOLDER + "/j6_read.py", L.FOLDER + "/DEVIATIONS.md"
    a = S._lf_sha(world.blob(path))
    world.put(path, b"# changed\n")
    b, m = S._lf_sha(b"# changed\n"), "5" * 64
    row = "j6_read.py %s %s 2026-12-27 a fix\n"
    head = "# J6a: changes after the freeze\n"
    for text, ok in (("", False), (row % (a, b), True), (row % (a, m) + row % (m, b), True), (row % (a, m), False),
                     (row % (m, b), False), (row % (a, m) + row % (a, b), False),
                     ((row % (a, b)).replace("j6_read", "link_check"), False),
                     ((row % (a, b)).replace("2026-12-27 a fix", "2026-12-27"), False)):
        world.put(dev, (head + text).encode())
        rc, out = world.stage(P)
        assert (rc == 0) is ok and rows_of(out) == (set() if ok else {"4"}), (text, out)


def test_approvals_as_written_refuse(world):
    """The file as committed before its review: the root cell, the download cell and the conditions are empty, and
    the author's yes to the runs is there. The cells get filled later, so this blanks them in its own copy."""
    appr = json.loads((LANE / "approvals.json").read_text())
    appr["caller_root"].update(words="", note="")
    appr["downloads"].update(words="", note="")
    for cell in appr["conditions"].values():
        cell.update(met="", date="", evidence="")
    world.put(L.FOLDER + "/approvals.json", json.dumps(appr).encode())
    rc, out = world.stage(P, "--allow-root")
    assert rc == 1 and rows_of(out) == {"6", "8", "9"}, out
    assert all("the condition %s isn't marked met" % c in out for c in L.CONDITIONS)
    assert "caller_root is empty" in out and "downloads is empty" in out
    assert not [c for c in world.cloud.calls if c[0] != "git"], "AWS isn't asked when a local check fails"


def test_root_needs_the_flag_and_the_words(world):
    world.cloud.arn = ROOT_ARN % S.ACCOUNT
    flag = ("--allow-root",)
    for more, words, ok in (((), YES, False), (flag, "", False), (flag, "2026-12-22", False), (flag, YES, True)):
        world.fill(caller_root__words=words)
        rc, out = world.stage(P, *more)
        assert (rc == 0) is ok and rows_of(out) == (set() if ok else {"9"}), out
        rc, out = world.main("--status", *more)
        assert rc == 0 or (words != YES and "caller_root" in out), out


# ------------------------------------------------------------------------------------------
# row 19: which runs may have their one relaunch
def fail(w, run, rc, **more):
    p = R.status_path(run.stage, run.run_id)
    p.write_text(json.dumps(dict(json.loads(p.read_text()), rc=rc, s3_result_json="absent", **more)))


def test_relaunches(world):
    w = world.at("all")
    lost, a, b = (R.main_runs()[i] for i in (0, 5, 6))
    rerun = R.drift_runs()[2]
    out = w.stage(X)[1]
    assert re.findall(r"^  (\S+) ", out, re.M) == [lost.run_id]
    fail(w, a, 1, ts="2026-12-01T00:00:00Z")
    fail(w, rerun, "interrupted", ts="2026-12-02T00:00:00Z")
    fail(w, b, 124, timer_stop=True)
    assert w.stage(X)[1].startswith(L.SEALED_TEXT)
    w.decide("failure_seen", "main/" + a.run_id, "2026-12-26 read the end of job.log: out of memory")
    w.decide("failure_seen", "main/" + b.run_id, "2026-12-26 read it")
    rc, out = w.stage(X)
    assert rc == 0, out
    assert re.findall(r"^  (\S+) ", out, re.M) == [a.run_id, rerun.run_id, lost.run_id], "in the order they failed"
    assert "main/%s needs a timer_stop row" % b.run_id in (R.reports_dir() / "launch_notes.txt").read_text()
    w.decide("timer_stop", "main/" + b.run_id)
    w.decide("leave_out", "main/" + lost.run_id)
    out = w.submit(X)
    recs = [r for r in R.launches() if r["attempt"] == 2]
    assert {r["run_id"] for r in recs} == {a.run_id, b.run_id, rerun.run_id} and out.count("launched j6c") == 2
    assert len({r["instance_id"] for r in recs}) == 3, "each alone"
    assert {(r["s3_key"].split("/")[2], r["git_commit"]) for r in recs} == {
        ("main_r2", OLD), ("drift_r2", R.E1B_COMMIT)}
    assert R.launches()[-1]["stage"] in ("main", "drift") and S.read_state(L.lane(), "submits.json", list)[-1][
        "stage"] == "relaunch"
    w.finish_all({a.run_id: 1})
    w.collect()
    w.decide("failure_seen", "main_r2/" + a.run_id, "2026-12-27 read it")
    rc, out = w.stage(X)
    assert rc == 1 and "no failed first attempt" in out, "one relaunch a run"


def test_a_relaunch_with_other_bytes_refuses(world):
    w = world.at("all")
    real = J.bake

    def bake(*a):
        job, prov = real(*a)
        Path(job).write_bytes(b"other\n")
        return job, dict(prov, job_sha256=sha(b"other\n"))
    w.mp.setattr(J, "bake", bake)
    rc, out = w.stage(X)
    assert rc == 1 and rows_of(out) == {"10"} and "isn't its first attempt's" in out


def test_a_main_relaunch_waits_for_all_48(world):
    w = world.at("main")
    fail(w, R.main_runs()[0], "lost")
    rc, out = w.stage(X)
    assert rc == 1 and out.startswith(L.SEALED_TEXT)
    assert "waits until every first attempt" in (R.reports_dir() / "launch_notes.txt").read_text()
    assert w.stage(M)[0] == 0, "and the main stage goes on"


def test_a_pilot_relaunch_comes_before_the_main_stage(world):
    w = world.at("gate")
    pilot_open(w)
    out = w.submit(X)
    assert "launched %s on" % R.pilot_runs()[1].run_id in out
    assert R.launches()[-1]["s3_key"].startswith("e1/j6/pilot_r2/")
    w.finish_all()
    w.collect()
    assert w.stage(M)[1].startswith(L.SEALED_TEXT), "the old verdict is of another file"
    w.verdict()
    assert w.stage(M)[0] == 0


# ------------------------------------------------------------------------------------------
# 7.6: the pilot gate
def flip(count, rule):
    def do(v):
        for c in ("fr", "rhob") if count == "both" else (count,):
            v["runs"][1][c][rule] = not v["runs"][1][c][rule]
        v["agree"] = v["runs"][1]["fr"] == v["runs"][1]["rhob"]
        v["passes"] = v["agree"] and rule == "step0_link_holds"
    return do


def field(*way, value):
    def do(v):
        for w in way[:-1]:
            v = v[w]
        v[way[-1]] = value
    return do


WRONG = {
    "schema": field("schema", value="j6.pilot_verdict/2"), "a key more": field("x", value=1),
    "no runs": field("runs", value=[]), "reducer": field("reducer_sha256", value="0" * 64),
    "agree": field("agree", value=False), "passes": field("passes", value=False),
    "run id": field("runs", 0, "run_id", value="x"), "seed": field("runs", 0, "seed", value=301),
    "task": field("runs", 0, "task", value="x"), "attempt": field("runs", 0, "attempt", value=2),
    "finished": field("runs", 0, "finished", value=False),
    "file": field("runs", 0, "result_sha256", value="0" * 64), "H run": field("runs", 0, "h_run_id", value="x"),
    "H file": field("runs", 0, "h_sha256", value="0" * 64), "no count": field("runs", 0, "fr", value=None),
    "an answer that isn't one": field("runs", 0, "fr", "environment_matches", value=1),
    "order": lambda v: v["runs"].reverse()}
WRONG.update({"%s says %s" % (c, r): flip(c, r) for c in ("fr", "rhob") for r in L.RULES})


@pytest.mark.parametrize("stage", [M, X])
@pytest.mark.parametrize("name", WRONG)
def test_the_gate_stays_shut(world, name, stage):
    """Each wrong field shuts it, and no pilot_rule row opens it: a count that disagrees is a fault, not a result."""
    w = world.at(READY[stage])
    w.verdict(WRONG[name])
    for _ in range(2):
        rc, out = w.stage(stage, *ONE)
        assert rc == 1 and out.startswith(L.SEALED_TEXT) and not rows_of(out), out
        w.decide("pilot_rule", L.file_sha(R.reports_dir() / "pilot_verdict.json"))


@pytest.mark.parametrize("rule", ["environment_matches", "failed_run_rule_fired", "late_acceptance_below_0.25"])
def test_his_words_on_that_file_open_a_rule_that_fired(world, rule):
    w = world.at("gate")
    w.verdict(flip("both", rule))
    assert w.stage(M)[1].startswith(L.SEALED_TEXT)
    w.decide("pilot_rule", "0" * 64)
    assert w.stage(M)[1].startswith(L.SEALED_TEXT), "a row on another file"
    w.decide("pilot_rule", L.file_sha(R.reports_dir() / "pilot_verdict.json"))
    assert w.stage(M)[0] == 0


def test_a_step0_link_needs_someone_to_look(world):
    w = world.at("gate")
    w.verdict(flip("both", "step0_link_holds"))
    ids = [r.run_id for r in R.pilot_runs()]
    assert w.stage(M)[1].startswith(L.SEALED_TEXT)
    w.decide("link_seen", "pilot/" + ids[0], "looked at another run")
    assert w.stage(M)[1].startswith(L.SEALED_TEXT)
    w.decide("link_seen", "pilot/" + ids[1], "looked: the driver's the same")
    assert w.stage(M)[0] == 0


def test_a_pilot_run_that_never_finishes_needs_his_words(world):
    w = world.at("gate")
    pilot_open(w)
    w.submit(X)
    w.finish_all({R.pilot_runs()[1].run_id: "stalled"})
    w.collect()
    w.decide("failure_seen", "pilot_r2/" + R.pilot_runs()[1].run_id, "2026-12-26 read it")
    w.verdict()
    assert w.stage(M)[1].startswith(L.SEALED_TEXT)
    w.decide("pilot_rule", L.file_sha(R.reports_dir() / "pilot_verdict.json"))
    assert w.stage(M)[0] == 0


# ------------------------------------------------------------------------------------------
# decisions
@pytest.mark.parametrize("kind, field_, words", [("failure_seen", "readable", "2026-12-26 read it"),
                                                 ("env_mismatch", "environment_matches", YES)])
def test_a_row_lets_launches_go_on(world, kind, field_, words):
    w = world.at("main")
    a, b = R.main_runs()[0].run_id, R.main_runs()[1].run_id
    w.link(**{a: {field_: False}})
    w.decide(kind, "main/" + b, words)
    assert w.stage(M)[1].startswith(L.SEALED_TEXT), "a row for another run"
    w.decide(kind, "main/" + a, words)
    assert w.stage(M)[0] == 0


@pytest.mark.parametrize("row", [
    {"kind": "timer_stop", "words": "2026-12-26 go on"}, {"kind": "leave_out", "words": '"leave it"'},
    {"kind": "env_mismatch", "words": ""}, {"kind": "failure_seen", "words": "read it"}, {"kind": "ok"},
    {"kind": "failure_seen", "ref": "main/none"}, {"kind": "pilot_rule", "ref": "x"},
    {"kind": "link_seen", "ref": "main/" + R.main_runs()[0].run_id}, {"kind": "failure_seen", "utc": "now"},
    {"kind": "failure_seen", "more": 1}])
def test_a_row_that_doesnt_read_refuses(world, row):
    w = world.at("main")
    good = {"kind": "failure_seen", "ref": "main/" + R.main_runs()[0].run_id, "words": YES, "utc": S._utc()}
    for d, ok in ((good, True), (dict(good, **row), False)):
        (R.SEALED / "decisions.json").write_text(json.dumps([d]))
        rc, out = w.stage(M)
        assert (rc == 0) is ok and (ok or out.startswith(L.SEALED_TEXT)), out


def test_a_run_left_out_is_skipped(world):
    w = world.at("gate")
    first, host = R.main_runs()[0], R.main_runs()[15]
    w.decide("leave_out", "main/" + first.run_id)
    w.decide("leave_out", "main/" + host.run_id)
    out = w.stage(M)[1]
    assert first.run_id not in out and host.run_id not in out
    guest = next(r.run_id for r in R.drift_runs() if r.host == host.run_id)
    assert re.search(r"^  %s   at most USD 7\.04$" % guest, out, re.M), "its rerun goes alone"


# ------------------------------------------------------------------------------------------
# launches
def test_the_pilot_from_start_to_gate(world):
    w = world
    out = w.submit(P)
    assert out.count("launched j6c_") == 3 and "Timers' bound so far: USD 60.54" in out
    assert out.endswith("3 instance(s) launched\n" + L.NO_ROOM_TEXT + "\n")
    recs, entry = R.launches(), S.read_state(L.lane(), "submits.json", list)[0]
    assert all(tuple(r) == L.RECORD_KEYS for r in recs) and tuple(entry) == L.ENTRY_KEYS
    assert [r["run_id"] for r in recs] == [r.run_id for r in R.pilot_runs()]
    assert (R.SEALED / "README.md").read_text() == L.SEALED_README
    assert entry["pilot_verdict_sha256"] is None and entry["commit"] == OLD and entry["head"] == HEAD
    assert {i["stage"] for i in w.cloud.instances.values()} == {"pilot"}
    ud = w.cloud.requests[0][2].decode()
    r = recs[0]
    assert 'RUNS="pilot/%s:600:%s"' % (r["run_id"], r["job_sha256"]) in ud and "shutdown -h +630 " in ud
    assert sorted(k for k in w.cloud.objects if r["run_id"] in k) == [
        r["s3_key"] + "/job.py", r["s3_key"] + "/job.py.lock"]
    assert w.stage(M)[0] == 1 and rows_of(w.stage(M)[1]) == {"17"}
    w.finish_all()
    assert rows_of(w.stage(M)[1]) == {"17"}, "not collected yet"
    w.collect()
    assert rows_of(w.stage(M)[1]) == {"18"}, "run pilot_report.py"
    w.verdict()
    out = w.submit(M)
    assert out.count("launched ") == 18 and out.endswith("18 instance(s) launched\n" + L.NO_ROOM_TEXT + "\n")
    host = [r for r in R.launches() if r["launch"] == 15 and r["stage"] != "pilot"]
    assert [r["stage"] for r in host] == ["drift", "main"] and host[0]["instance_id"] == host[1]["instance_id"]
    assert host[0]["logic_sha256"] is None and host[0]["git_commit"] == R.E1B_COMMIT and host[1]["host"] is None


def test_max_instances_and_partial_capacity(world):
    w = world
    out = w.submit(P, "--max-instances", "1")
    assert out.endswith("1 instance(s) launched\nanother launch now: yes\n")
    n = sum(len(x["subnets"]) for x in S.REGIONS.values())
    w.cloud.script = [None] + ["InsufficientInstanceCapacity"] * n
    out = w.submit(P)
    assert "1 instance(s) launched\n" + L.NO_ROOM_TEXT in out and "Capacity" not in out
    assert "InsufficientInstanceCapacity" in (R.reports_dir() / "launch_notes.txt").read_text()
    assert w.launched() == [r.run_id for r in R.pilot_runs()[:2]]
    w.submit(P)
    assert w.launched() == [r.run_id for r in R.pilot_runs()], "a later submit goes on from the front"
    assert [e["n"] for e in S.read_state(L.lane(), "submits.json", list)] == [1, 2, 3]


def test_a_quota_that_fills_up_in_the_middle(world):
    w = world
    w.cloud.quota = 8.0
    out = w.submit(P)
    assert "2 instance(s) launched\n" not in out and "3 instance(s) launched" in out, "the second region has room"
    assert [r["region"] for r in R.launches()] == ["us-east-1", "us-east-1", "us-east-2"]


@pytest.mark.parametrize("what", ["killed", "started, killed", "no id", "timeout", "InternalError"])
def test_a_launch_that_breaks_off(world, what):
    w = world
    w.cloud.script = [None, what]
    if "killed" in what:
        with pytest.raises(Killed):
            w.stage(P, "--submit")
    else:
        rc, out = w.stage(P, "--submit")
        assert rc == 1 and "IN FLIGHT" in out and "s3://<bucket>/" in out
    assert len(R.launches()) == 1 and "IN FLIGHT" in S.lock_path(L.lane()).read_text()
    rc, out = w.stage(P)
    assert rc == 1 and "12" in rows_of(out)
    S.lock_path(L.lane()).unlink()          # someone deletes the lock without its steps
    rc, out = w.stage(P)
    assert rc == (1 if what in ("started, killed", "no id") else 0)
    assert rc == 0 or rows_of(out) == {"25"}, "an instance nobody recorded still refuses"


def test_two_launchers_at_once(world):
    w, got = world, []

    def second():
        w.cloud.at_run = None
        with pytest.raises(S.Refused, match="another --submit is running"):
            L.launch(L.parse_args([P, "--commit", OLD, "--submit"]))
        got.append(1)
    w.cloud.at_run = second
    assert w.stage(P, "--submit")[0] == 0 and got and len(R.launches()) == 3


# ------------------------------------------------------------------------------------------
# the money
def spent(w):
    """What the instances really cost so far, at the all-in rate."""
    end = w.cloud.now
    hours = sum(((i["end"] or end) - i["launch"]).total_seconds() / 3600 for i in w.cloud.instances.values())
    return hours * R.RATE_USD_H


@pytest.mark.parametrize("speed, reruns_too, n", [(4.0, False, 48), (10.7, True, None)])
def test_the_line_holds_over_the_whole_study(world, speed, reruns_too, n):
    """Submits and collects until nothing more launches. The slow study stops at the line, below USD 926 with the S3
    reserve, and one more C run at its full bound wouldn't have fit."""
    w = world.at("gate")
    w.speed = speed
    out = ""
    for _ in range(12):
        rc, out = w.stage(M, "--submit")
        assert S.committed_bound_usd(L.lane(), R.launches()) <= 926
        acc = S.account(R.launches(), S.HOURS.load_instance_hours(R.SEALED / "instance_hours.json"), {})
        assert (acc.measured_h + acc.reserved_h) * R.RATE_USD_H + 1.0 <= 926.0
        if rc:
            break
        for i, x in list(w.cloud.instances.items()):
            if x["state"] == "running":
                w.finish(i, hours=speed + 2.9 * reruns_too * (sum(r["instance_id"] == i for r in R.launches()) - 1))
        w.collect()
    c = sum(r["stage"] == "main" for r in R.launches())
    assert spent(w) + 1.0 <= 926.0
    if n:
        assert c == n and rows_of(out) == {"13"}
        return
    assert 38 <= c < 48 and spent(w) + 1.0 + R.bound_usd(["constrained"]) > 926.0
    assert out == ("runs/j6/SEALED/reports/money_question.txt is there: a question for the author\n"
                   + L.NO_ROOM_TEXT + "\nNothing was launched.\n")
    q = (R.reports_dir() / "money_question.txt").read_text()
    m = re.search(r"counts at USD ([\d.]+) of the 926, and (\d+) of the 48 C runs and (\d+) of the 6 reruns", q)
    assert float(m.group(1)) == pytest.approx(spent(w), abs=0.02) and int(m.group(2)) == 48 - c
    assert "upper bound" not in q, "every end was read in time"
    assert "up to USD 20.18" in q and int(re.search(r"go up to USD (\d+) ", q).group(1)) > 926


def test_the_question_says_what_is_only_a_bound(world):
    """M2: an instance that EC2 forgot before anyone asked counts at an upper bound, and the author is told so."""
    w = world.at("main")
    w.submit(M, "--max-instances", "1")
    iid = R.launches()[-1]["instance_id"]
    w.finish(iid, hours=2.0)
    w.cloud.instances[iid]["forgotten"] = True
    w.collect()
    h = S.HOURS.load_instance_hours(R.SEALED / "instance_hours.json")
    assert h[iid] == {"hours": 2.25, "final": True}, "its exit line plus a quarter of an hour, not 10.75"
    dear(w)
    assert "money_question.txt is there" in w.stage(M)[1]
    q = (R.reports_dir() / "money_question.txt").read_text()
    assert "USD 4.22 of it is an upper bound, for 1 instance(s) whose end nobody read in time. " in q
    assert " used " not in q


def test_relaunches_count_against_the_same_line(world):
    """Pilot and main relaunches in one study: a failed attempt's hours stay counted."""
    w = world.at("all")
    before = S.HOURS.load_instance_hours(R.SEALED / "instance_hours.json")
    used = sum(h["hours"] for h in before.values()) * R.RATE_USD_H + 1.0
    lost = next(r["instance_id"] for r in R.launches() if r["run_id"] == R.main_runs()[0].run_id)
    assert before[lost]["final"] and before[lost]["hours"] > 0
    w.mp.setattr(R, "LIMIT_USD", used + R.bound_usd(["constrained"]) - 0.01)
    w.fill(paid_runs__usd=R.LIMIT_USD)
    assert L.NO_ROOM_TEXT in w.stage(X)[1]
    w.mp.setattr(R, "LIMIT_USD", used + R.bound_usd(["constrained"]) + 0.01)
    w.fill(paid_runs__usd=R.LIMIT_USD)
    assert "launched " + R.main_runs()[0].run_id in w.submit(X)


# ------------------------------------------------------------------------------------------
# --status and --collect
def words(out):
    line = r"^(pilot|main|drift) +(\S+) +(queued|running|finished|failed)$"
    return {rid: word for _, rid, word in re.findall(line, out, re.M)}


def test_status_says_one_word_a_run(world):
    w = world
    rc, out = w.main("--status")
    assert rc == 0 and set(words(out).values()) == {"queued"} and len(words(out)) == 57 and not w.cloud.calls
    w.submit(P, "--max-instances", "2")
    a, b = (r["instance_id"] for r in R.launches())
    w.finish(a, wait=False)
    w.finish(b, {w.launched()[1]: 137}, wait=False)
    rc, out = w.main("--status")
    assert [words(out)[i] for i in w.launched()] == ["running"] * 2, "both have ended, and nothing says so yet"
    assert ("s3", "ls") not in w.cloud.calls[-3:] and "0 finished, 0 failed" in out
    w.cloud.now += timedelta(hours=2)
    w.submit(P)
    c, ids = R.launches()[2]["instance_id"], w.launched()
    w.cloud.now += timedelta(hours=5)               # past the bound of the first two and not of the third
    rc, out = w.main("--status")
    assert [words(out)[i] for i in ids] == ["finished", "failed", "running"]
    assert "54 queued, 1 running, 1 finished, 1 failed" in out and "launched so far: USD 60.54" in out
    assert len(out.strip().split("\n")) == 59
    h = S.HOURS.load_instance_hours(R.SEALED / "instance_hours.json")
    assert h[a] == {"hours": 4.0, "final": True}, "the hours are settled into the sealed file"
    w.cloud.end(c, 1.0)
    assert words(w.main("--status")[1])[ids[2]] == "failed", "gone within the hour, so it can't have finished"
    del w.cloud.objects[R.launches()[0]["s3_key"] + "/result.json"]
    assert words(w.main("--status")[1])[ids[0]] == "failed", "rc 0 without a result"


def test_settle_keeps_the_hours_and_says_one_fixed_line(world):
    w, line = world, L.SETTLED_TEXT + "\n"
    assert w.main("--settle") == (0, line) and not w.cloud.calls
    w.submit(P)
    iid = R.launches()[0]["instance_id"]
    assert w.main("--settle") == (0, line)
    w.finish(iid, wait=False)
    assert w.main("--settle") == (0, line)
    assert S.HOURS.load_instance_hours(R.SEALED / "instance_hours.json")[iid] == {"hours": 4.0, "final": True}
    w.cloud.instances[iid]["forgotten"] = True
    w.cloud.now += timedelta(hours=30)
    rc, out = w.main("--settle")
    assert out.count("OVERDUE") == 2 and out.endswith(line) and iid not in out, "the two still up"
    w.fill(caller_root__words="")
    assert "caller_root" in w.main("--settle", "--allow-root")[1]


def test_status_names_an_instance_past_its_bound(world):
    w = world
    w.submit(P, "--max-instances", "1")
    iid = R.launches()[0]["instance_id"]
    w.cloud.now += timedelta(hours=10.5)
    assert "OVERDUE" not in w.main("--status")[1]
    w.cloud.now += timedelta(hours=1)
    assert "OVERDUE" in w.stage(P)[1] and "OVERDUE" in w.main("--settle")[1]
    out = w.main("--status")[1]
    line = next(ln for ln in out.split("\n") if ln.startswith("OVERDUE"))
    assert iid in line and "aws ec2 terminate-instances --region us-east-1 --instance-ids %s" % iid in line


def test_collect(world):
    w = world
    w.submit(P, "--max-instances", "2")
    a, b = (r["instance_id"] for r in R.launches())
    w.finish(a, wait=False)
    w.finish(b, {R.launches()[1]["run_id"]: 1}, wait=False)
    assert "nothing to collect" in w.main("--collect")[1], "both have ended, and their time isn't up"
    w.submit(P)
    recs = R.launches()
    c = recs[2]["instance_id"]
    w.cloud.now += timedelta(hours=7)
    out = w.collect()
    want = "%s: result.json %s, job.log ok, boot.log ok, status.json ok\n"
    assert out.startswith(want % (recs[0]["run_id"], "ok") + want % (recs[1]["run_id"], "missing")
                          + "2 run(s) collected")
    assert R.outcome(R.pilot_runs()[2])["state"] == "running", "a run whose instance is up isn't touched"
    folder, ids = R.SEALED / "pilot", [r["run_id"] for r in recs]
    man = S.read_manifest(folder / "MANIFEST.sha256")
    have = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()} - {"MANIFEST.sha256"}
    assert set(man) == have == {
        ids[0] + ".json", "partial/%s_partial.json" % ids[1], *("logs/%s%s" % (i, x) for i in ids[:2] for x in (
            ".log", ".boot.log", ".instance.sha256")), *("status/%s.json" % i for i in ids[:2])}
    assert all(L.file_sha(folder / n) == h for n, h in man.items())
    st = json.loads(R.status_path("pilot", ids[0]).read_text())
    assert list(st) == ["run_id", "step", "rc", "ts", "s3_result_json", "s3_result_partial", "s3_job_log",
                        "start_utc", "end_utc", "minutes", "timer_stop", "instance_state", "rc_from"]
    assert st["minutes"] == pytest.approx(216, abs=0.1) and not st["timer_stop"]
    assert st["instance_state"] in ("terminated", "ended")
    w.finish(c, {ids[2]: None})
    del w.cloud.objects[recs[2]["s3_key"] + "/status.json"]
    w.main("--settle")                              # so EC2 isn't asked about it again
    w.collect()
    st = json.loads(R.status_path("pilot", ids[2]).read_text())
    assert st["rc_from"] is None
    assert st["rc"] == "lost" and st["ts"] == S._utc(w.cloud.instances[c]["end"]) and st["step"] is None
    assert "# %s: the instance left no MANIFEST.sha256" % ids[2] in (folder / "MANIFEST.sha256").read_text()
    n = len(w.cloud.calls)
    assert "nothing to collect" in w.main("--collect")[1] and w.cloud.calls[n:].count(("s3", "cp")) == 0


def test_a_final_status_that_never_arrived(world):
    """M3: a finished run whose last status upload failed isn't called lost, and a relaunch can't replace a result
    that nobody could check without someone looking."""
    w = world
    w.submit(P)
    recs = R.launches()
    ids, keys = [r["run_id"] for r in recs], [r["s3_key"] for r in recs]
    w.finish_all()
    running = {k: json.dumps({"run_id": i, "step": 399, "rc": None, "ts": "x"}).encode() for i, k in zip(ids, keys)}
    w.cloud.objects.update({k + "/status.json": b for k, b in running.items()})
    del w.cloud.objects[keys[1] + "/MANIFEST.sha256"]           # its result can't be checked
    del w.cloud.objects[keys[2] + "/result.json"]               # it never arrived
    assert [words(w.main("--status")[1])[i] for i in ids] == ["finished", "failed", "failed"]
    w.collect()
    st = [json.loads(R.status_path("pilot", i).read_text()) for i in ids]
    assert [(x["rc"], x["rc_from"]) for x in st] == [(0, "MANIFEST.sha256"), ("lost", None), ("lost", None)]
    assert [words(w.main("--status")[1])[i] for i in ids] == ["finished", "failed", "failed"]
    assert R.result_path("pilot", ids[0]).is_file() and not R.result_path("pilot", ids[1]).exists()
    assert R.partial_path("pilot", ids[1]).read_bytes() == w.cloud.objects[keys[1] + "/result.json"]
    assert w.stage(X)[1].startswith(L.SEALED_TEXT)
    notes = (R.reports_dir() / "launch_notes.txt").read_text()
    assert "pilot/%s left a result file" % ids[1] in notes and "pilot/%s left" % ids[2] not in notes
    w.decide("failure_seen", "pilot/" + ids[1], "2026-12-26 read it: cut short")
    rc, out = w.stage(X)
    assert rc == 0 and ids[0] not in out and ids[1] in out and ids[2] in out, out


@pytest.mark.parametrize("rc, minutes, stop", [(124, 600, True), (137, 602, True), (137, 90, False), (1, 600, False),
                                               ("stalled", 600, False)])
def test_what_counts_as_a_timer_stop(world, rc, minutes, stop):
    w = world
    w.submit(P, "--max-instances", "1")
    r = R.launches()[0]
    w.finish(r["instance_id"], {r["run_id"]: rc}, hours=minutes / 60 / 0.9)
    w.collect()
    st = json.loads(R.status_path("pilot", r["run_id"]).read_text())
    assert st["timer_stop"] is stop and st["minutes"] == pytest.approx(minutes, abs=0.1)


def test_collect_never_takes_or_replaces_wrong_bytes(world):
    w = world
    w.submit(P, "--max-instances", "1")
    r = R.launches()[0]
    w.finish(r["instance_id"])
    key = r["s3_key"] + "/result.json"
    good = w.cloud.objects[key]
    w.cloud.objects[key] = b'{"hidden": 0.7319, "cut'
    rc, out = w.main("--collect")
    assert rc == 1 and "NOT COLLECTED: %s: a file isn't the one" % r["run_id"] in out and TELL not in out
    assert R.outcome(R.pilot_runs()[0])["state"] == "running" and rows_of(w.stage(P)[1]) == {"15"}
    w.cloud.objects[key] = good
    R.result_path("pilot", r["run_id"]).parent.mkdir()
    R.result_path("pilot", r["run_id"]).write_bytes(b"collected before\n")
    rc, out = w.main("--collect")
    assert rc == 1 and "other bytes" in out
    assert R.result_path("pilot", r["run_id"]).read_bytes() == b"collected before\n"
    R.result_path("pilot", r["run_id"]).unlink()
    (R.SEALED / "collect.lock").write_text("")
    assert "another --collect is running" in w.main("--collect")[1]
    (R.SEALED / "collect.lock").unlink()
    real, n = S.write_synced, []

    def stop(path, data):                   # a stop between the manifest and the status copy
        if Path(path).parent.name == "status" and not n:
            n.append(1)
            raise KeyboardInterrupt
        real(path, data)
    w.mp.setattr(S, "write_synced", stop)
    assert w.main("--collect")[0] == 130 and R.outcome(R.pilot_runs()[0])["state"] == "running"
    w.cloud.now += timedelta(hours=3)
    w.cloud.instances[r["instance_id"]]["forgotten"] = True
    w.collect()
    assert R.outcome(R.pilot_runs()[0])["state"] == "finished"


# ------------------------------------------------------------------------------------------
# the seal
def story(w, speed):
    """Every command of a study whose C runs take `speed` hours, at fixed times. -> all it printed."""
    out, w.speed = [], speed
    clock = iter([w.cloud.now + timedelta(hours=16 * k) for k in range(1, 40)])

    def tick():
        w.cloud.now = next(clock)

    def say(*argv):
        out.append("$ %s\n" % " ".join(argv) + w.main(*argv)[1])
    pilot, go = (P, "--commit", OLD), (M, "--commit", OLD)
    say(*pilot)
    say(*pilot, "--submit")
    say("--status")
    ids = w.launched()
    w.finish_all({ids[1]: 1})
    tick()
    for c in (("--status",), ("--collect",), pilot, go, (X,)):
        say(*c)
    w.link()
    w.decide("failure_seen", "pilot/" + ids[1], "2026-12-26 read it")
    say(X, "--submit")
    w.finish_all()
    tick()
    say("--collect")
    w.link()
    w.verdict(flip("both", "late_acceptance_below_0.25"))
    say(*go)
    w.verdict()
    say(*go, "--submit")
    recs = R.launches()
    first, second = recs[-2], recs[-1]
    w.finish_all({first["run_id"]: 124, second["run_id"]: None})
    w.cloud.objects[recs[5]["s3_key"] + "/result.json"] = b'{"hidden": 0.7319'
    w.cloud.objects[recs[6]["s3_key"] + "/status.json"] = b'{"rc": 7319'
    w.cloud.objects[recs[7]["s3_key"] + "/MANIFEST.sha256"] = b"7319\n"
    tick()
    for c in (("--status",), ("--collect",), go, (*go, "--submit"), ("--status",)):
        say(*c)
    (R.reports_dir() / "link.json").write_text('{"rows": 7319')
    (R.reports_dir() / "pilot_verdict.json").write_text('{"runs": 7319')
    say(*go)
    (R.SEALED / "launches.json").write_text('[{"run_id": 7319')
    for c in (go, ("--status",), ("--collect",)):
        say(*c)
    return "".join(out)


def test_two_studies_that_differ_only_in_speed_print_the_same(tmp_path, monkeypatch, repo, shelf, capsys):
    """Scores, steps, sizes, times and hours of C runs hold 7319, and none of it comes out, whatever goes wrong."""
    outs = []
    for i, speed in enumerate((3.7319, 10.7319)):
        (tmp_path / str(i)).mkdir()
        w = World(tmp_path / str(i), monkeypatch, repo, shelf, capsys)
        try:
            outs.append(story(w, speed))
        finally:
            w.close()
    assert outs[0] == outs[1]
    assert TELL not in outs[0] and "Traceback" not in outs[0] and "running" in outs[0] and "failed" in outs[0]
    assert outs[0].count(L.SEALED_TEXT) >= 4 and "NOT COLLECTED" in outs[0]
    assert not re.search(r"(?i)\b(rc|step|hours?|minutes?|accept\w*)\b.{0,12}\d", outs[0])


def on_a_clock(w, speed, hours):
    """The main stage from a clock: the same commands every 45 minutes, while a C run takes `speed` hours."""
    out, start, w.speed = [], w.cloud.now, speed
    for k in range(int(hours / 0.75)):
        now = w.cloud.now = start + timedelta(minutes=45 * k)
        for i, x in list(w.cloud.instances.items()):
            n = sum(r["instance_id"] == i for r in R.launches())
            if x["state"] == "running" and n and now - x["launch"] >= timedelta(hours=speed + 1.2 * (n - 1)):
                w.finish(i, hours=speed + 1.2 * (n - 1), wait=False)
        for c in (("--settle",), ("--status",), ("--collect",)):
            out.append("%d %s\n" % (k, c) + w.main(*c)[1])
        w.link()
        out.append("%d main\n" % k + w.stage(M, "--submit")[1])
        w.cloud.now = now
    return "".join(out)


@pytest.mark.parametrize("early, same", [(L.EARLY_H, True), (None, False)])
def test_a_clock_shows_nothing_of_cs_speed(tmp_path, monkeypatch, repo, shelf, capsys, early, same):
    """D1: launch times are printed, so when a run is first called finished, when it's collected and when the 19th
    instance finds a place would each give its hours. With the rule off this test sees them."""
    outs = []
    monkeypatch.setattr(L, "EARLY_H", early)
    for i, speed in enumerate((3.7319, 6.3)):
        (tmp_path / str(i)).mkdir()
        w = World(tmp_path / str(i), monkeypatch, repo, shelf, capsys)
        try:
            outs.append(on_a_clock(w.at("gate"), speed, 15.0 if same else 8.0))
            assert len(R.launches()) > (36 if same else 21), "a second wave has gone out"
        finally:
            w.close()
    assert (outs[0] == outs[1]) is same
    assert not re.search(r"alive until|\d\d:\d\d", "".join(outs)), "no time of day either"
    assert "finished" in outs[0] and "OVERDUE" not in outs[0]


def test_a_seal_ended_row_drops_the_rule(world):
    w = world
    w.submit(P)
    ids = w.launched()
    w.finish(R.launches()[0]["instance_id"], wait=False)
    assert words(w.main("--status")[1])[ids[0]] == "running"
    w.decide("seal_ended", None, "2026-12-26 pending")
    assert words(w.main("--status")[1])[ids[0]] == "running", "a row that says it's still open"
    w.decide("seal_ended", None, "2026-12-27 the forecast's hash is in the joint repository")
    assert words(w.main("--status")[1])[ids[0]] == "finished" and "1 run(s) collected" in w.main("--collect")[1]


def test_when_an_instance_is_up_goes_to_the_sealed_notes(world):
    out = world.submit(P)
    notes = (R.reports_dir() / "launch_notes.txt").read_text()
    assert notes.count("its instance's time is up at 2026-12-23T22:45:00Z") == 3 and "2026" not in out


def test_an_error_prints_its_type_only(world):
    w = world

    def boom(*a):
        raise ZeroDivisionError("step 7319: the capped flag is wrong")
    w.mp.setattr(L, "print_status", boom)
    rc, out = w.main("--status")
    assert rc == 1 and out == "ZeroDivisionError: the text is in runs/j6/SEALED/reports/errors.txt\n"
    assert "step 7319" in (R.reports_dir() / "errors.txt").read_text()


# ------------------------------------------------------------------------------------------
# the jobs and the user data's values
def test_what_the_jobs_load():
    a, b = L.job_facts(J), L.job_facts(E)
    assert a == b and a[1] == "/tmp/result.json" and len(a[0]) == 3
    d = json.loads((LANE / "approvals.json").read_text(encoding="ascii"))["downloads"]
    assert {(m["repo"], m["revision"]) for m in d["models"]} == a[0]
    assert sum(m["bytes"] for m in d["models"]) == d["bytes_per_instance"] == R.MODEL_BYTES
    assert (JOB.parent / "e1b_uv.lock").is_file() and d["packages"] == "experiments/e1b_uv.lock"


def test_the_longest_user_data_fits():
    b = max(R.instances("main"), key=lambda x: sum(len(r.run_id) for r in x))
    runs = [("%s_r2/%s" % (r.stage, r.run_id), 600, "0" * 64) for r in b]
    ud = S.render(L.lane(), runs, J.UV_VERSION, J.UV_WHEEL_SHA256, J.RUN_ARGS, "/tmp/result.json")
    assert len(ud.encode("ascii")) < 8192 < 16384
    lines = ud.split("\n")
    assert lines[1].startswith("shutdown -h +1230 ") and lines[2].startswith("PER_BOOT=") and "job.log" in ud
    assert not re.search(r"cat .*(job\.log|result)", ud), "it reads neither a log nor a result"

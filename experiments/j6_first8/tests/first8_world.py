"""A made-up world for the launcher's tests: J6's 48 main runs, collected, in a temporary folder, a copy of the files
the launcher checks, and AWS and git in memory (test_j6_safety.Cloud). Nothing under the real runs/ is opened."""
import json
import re
import shutil
from datetime import timedelta

import first8_job as Q
import j6_registry as R
import j6_safety as S
import j6c_job as J
import launch_first8_aws as L
import synth_j6
from conftest import ROOT
from test_j6_safety import HEAD, Cloud, plug

OLD = "c" * 40                  # the commit the job is baked from: an ancestor of HEAD with the same files
TELL = "7319"                   # in every made-up score, count, time and size
YES = '2026-12-22 "Yes"'
MAIN = sorted(R.main_runs(), key=lambda r: (r.task, r.seed))
ROWS = {"left out": "leave_out", "unreadable, seen": "failure_seen"}      # what decisions.json says of them
DRY, SUBMIT = ("--commit", OLD), ("--commit", OLD, "--submit")
READER = json.loads((ROOT / "experiments" / "j6_launch" / "pins.json").read_bytes())["j6_reduce.py"]
_TEXT = {}


def as_json(d):
    return (json.dumps(d, indent=1) + "\n").encode("ascii")


def c_job():
    """One of C's baked jobs, rendered by C's own render(), with a made-up package."""
    if not _TEXT:
        subs = {k: "0" * 64 for k in J._PLACEHOLDERS + J._J6_PLACEHOLDERS}
        subs.update({"__ARM__": "constrained", "__TASK__": "count_vowels", "__SEED__": "300", "__STAGE__": "main"})
        _TEXT["c"] = J.render(J.UV, subs)
    return _TEXT["c"]


def link(change):
    """change(link.json's object), on disk."""
    def go(world):
        path = R.reports_dir() / "link.json"
        d = json.loads(path.read_bytes())
        change(d)
        synth_j6.put(path, json.dumps(d))
    return go


class World:
    def __init__(self, tmp, mp, capsys, files=None, missing=None):
        self.top, self.mp, self.capsys, self.said = tmp / "repo", mp, capsys, []
        self.cloud = plug(mp, Cloud())
        paths = [p.relative_to(ROOT).as_posix() for p in (ROOT / L.FOLDER).rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts]
        blobs = {p: (ROOT / p).read_bytes().replace(b"\r\n", b"\n") for p in paths + list(L.PINNED + L.READ_TOO)}
        self.cloud.commits = {HEAD: blobs, OLD: dict(blobs)}
        for p, b in blobs.items():
            (self.top / p).parent.mkdir(parents=True, exist_ok=True)
            (self.top / p).write_bytes(b)
        mp.setattr(S, "ROOT", self.top)
        for name, value in synth_j6.point(tmp / "x").items():
            mp.setattr(R, name, value)
        mp.setattr(J, "_git", lambda *a: self.cloud.git(list(a)).stdout)
        mp.setattr(J, "bake", self.bake)
        self.state = R.SEALED / "first8"
        self.fill()
        self.freeze()
        self.j6(files or {r.run_id: ("raw %s %s" % (TELL, r.run_id)).encode() for r in MAIN}, missing or {})

    # ---- the repository
    def put(self, path, data, disk=True, head=True):
        if disk:
            (self.top / path).write_bytes(data)
        if head:
            self.cloud.commits[HEAD][path] = data

    def fill(self, **over):
        """approvals.json with the author's words in every cell. over: cell__key=value."""
        a = json.loads((ROOT / L.FOLDER / "approvals.json").read_bytes())
        a["caller_root"]["words"] = a["downloads"]["words"] = YES
        for k, v in over.items():
            cell, key = k.split("__")
            a[cell][key] = v
        self.put(L.FOLDER + "/approvals.json", as_json(a))

    def freeze(self, change=lambda text: text, **cells):
        """JOB_PINS.md, after change(), in this job's own folder, and pins.json with its hash."""
        rows = ["%s  %s" % (S._lf_sha(self.cloud.commits[HEAD][p]), p) for p in L.PINNED]
        text = change("# The scoring job\n\nCommit %s\n\n%s\n" % (OLD, "\n".join(rows))).encode()
        synth_j6.put(self.state / "pinned" / "JOB_PINS.md", text)
        p = json.loads((ROOT / L.FOLDER / "pins.json").read_bytes())
        self.put(L.FOLDER + "/pins.json", as_json(dict(p, **dict(
            {"joint_commit": "d" * 40, "job_pins_sha256": S.sha256(text)}, **cells))))

    def bake(self, arm, task, seed, stage, commit, out):
        path = S.Path(out) / J.run_id(arm, task, seed, stage) / "job.py"
        path.parent.mkdir()
        path.write_bytes(c_job().encode())
        path.with_name("job.py.lock").write_bytes(b"a lock\n")
        return path, {"package_sha256": "1" * 64, "lock_sha256": "2" * 64}

    # ---- J6's records
    def j6(self, files, missing):
        """The 48 main runs, each launched and collected. missing: {run id: "failed twice", "left out", "unreadable",
        "unreadable, seen" (with J6's row that says somebody looked), "running", "failed once" or "queued"}."""
        recs, links = [], []
        shutil.rmtree(R.SEALED / "main", ignore_errors=True)
        for run in MAIN:
            how = missing.get(run.run_id)
            for a in () if how == "queued" else (1, 2) if how == "failed twice" else (1,):
                recs.append({"stage": "main", "run_id": run.run_id, "attempt": a, "instance_id": "i-%s" % run.run_id})
                if how == "running":
                    continue
                ok = how in (None, "unreadable", "unreadable, seen")
                synth_j6.put(R.status_path("main", run.run_id, a), json.dumps({"rc": 0 if ok else 1}))
                if ok:
                    data = files[run.run_id]
                    synth_j6.put(R.result_path("main", run.run_id, a), data)
                    self.cloud.objects[R.s3_key("main", run.run_id, a) + "/result.json"] = data
                    links.append({"stage": "main", "run_id": run.run_id, "attempt": a, "readable": how is None,
                                  "result_sha256": S.sha256(data)})
        synth_j6.put(R.SEALED / "launches.json", json.dumps(recs))
        synth_j6.put(R.SEALED / "decisions.json", json.dumps([
            {"kind": ROWS[how], "ref": R.run_ref("main", rid), "words": YES, "utc": "2027-01-01T00:00:00Z"}
            for rid, how in missing.items() if how in ROWS]))
        synth_j6.put(R.reports_dir() / "link.json", json.dumps(
            {"schema": "j6.link/1", "reducer_sha256": READER, "rows": links}))
        synth_j6.manifests()

    def theirs(self):
        """{path: bytes} of everything under runs/j6/ that isn't this job's."""
        return {p: p.read_bytes() for p in R.RUNS_DIR.rglob("*") if p.is_file() and self.state not in p.parents}

    # ---- the launcher, and the instance
    def run(self, *argv):
        self.capsys.readouterr()
        S._CALLER.update(checked=None)
        rc = L.main(list(argv))
        got = self.capsys.readouterr()
        text = got.out + got.err
        assert TELL not in text and "j6c_constrained" not in text and S.BUCKET not in text, text
        self.said.append(text)
        return rc, text

    def rec(self):
        return S.read_state(L.lane(), "launches.json", list)[-1]

    def job(self):
        """(job.py's bytes as uploaded, the runs in it)."""
        data = self.cloud.objects[self.rec()["s3_key"] + "/job.py"]
        return data, json.loads(re.search(r"(?m)^RUNS = (.*)$", data.decode()).group(1))

    def made_up_result(self, differ=()):
        """A whole result.json without scoring anything. Every score is 0.7319."""
        data, runs = self.job()
        about = {"job_sha256": S.sha256(data)}
        text = "".join(json.dumps(dict({"run": r, "task": t, "seed": s, "source_sha256": h, "p_first8":
                                        [0.7319] * 400}, **about)) + "\n" for r, t, s, _, h in runs)
        return {"schema": Q.SCHEMA, "about": about, "first8": text, "first8_sha256": S.sha256(text.encode()),
                "step0": {"compared": len(runs), "differ": list(differ)},
                "float16": {"rewards": 7319, "runs": len(runs)}}

    def ends(self, result=None, rc=0, hours=0.7319, final=True, **files):
        """The instance runs, leaves its files in S3 and ends. final=False: its last status never arrived."""
        rec = self.rec()
        got = {"job.log": b"scored 7319\n", **files}
        if result is not None:
            got["result.json"] = result if isinstance(result, bytes) else json.dumps(result).encode()
        got["MANIFEST.sha256"] = "".join("%s  %s\n" % (S.sha256(b), n) for n, b in got.items()).encode()
        got["boot.log"] = b"boot\n"
        got["status.json"] = json.dumps({"run_id": "first8", "step": 7319, "rc": rc if final else None,
                                         "ts": "2027-01-01T00:00:00Z"}).encode()
        self.cloud.objects.update({rec["s3_key"] + "/" + n: b for n, b in got.items()})
        self.cloud.end(rec["instance_id"], hours)

    def later(self, hours):
        self.cloud.now += timedelta(hours=hours)

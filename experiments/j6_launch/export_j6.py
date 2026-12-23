"""J6a's export: the files RHOB's j6_analysis.py reads, cut from the raw files by RHOB's own reader.

    python -B experiments/j6_launch/export_j6.py

It writes runs/j6/SEALED/export/ once and never changes it. EXPORT.md says what each file and field is, where it comes
from and which estimand reads it. The export holds C's numbers, so it's sealed like the raw files.

It refuses unless every run of the three stages is settled, link.json covers each finished run as its file stands, and
drift_check.py has written its equality and pilot-pair files. It stops, and leaves no export behind, when a raw file
isn't the one its manifest names, when a run's own job hash isn't its launch record's, when a drift file isn't what
the reader gives now, or when FR's recount of a C run differs from the reader's row. FR's recount is
pilot_report.count() on the raw draw list, at all 400 steps.

A run with no result, or with a file the reader doesn't take, has no row, and runs.json and provenance.json name it.
RHOB's analysis then repeats the primary with that C score above every H score.

One raw file is in memory at a time, two for the drift files. It prints file names, row counts and hashes only.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. That covers the order of the rows, "missing" for a file that can't be read, the pilot's hours staying out of
HOURS.json, and the check of the drift files and the job hashes.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import drift_check as D
import j6_read as F
import j6_registry as R
import link_check as L
import pilot_report as P

HERE = Path(__file__).resolve().parent
MODULES = ("j6_registry.py", "j6_read.py", "link_check.py", "pilot_report.py", "drift_check.py", "export_j6.py")
FROM_FILE = ("job_file_sha256", "git_commit", "package_sha256", "template_sha256", "lock_sha256", "gate_sha256")
LINK_KEYS = ("readable", "environment_matches", "step0_link_holds", "host_step0_link_holds", "differs")


def lf_sha(path):
    return F.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n"))


def head_commit():
    """The repository's commit, for the record. Read-only, and the only process this folder's readers start."""
    r = subprocess.run(["git", "--no-optional-locks", "-C", str(R.ROOT), "rev-parse", "HEAD"], capture_output=True,
                       text=True)
    if r.returncode != 0:
        raise F.Refusal("git can't say which commit this is")
    return r.stdout.strip()


# ---- before anything is written ---------------------------------------------------------------------------------
def ready(red, recs):
    """link.json's rows by (stage, run_id), once nothing that an export needs is missing."""
    if R.export_dir().exists():
        raise F.Refusal("there's an export already, and an export is never changed")
    for stage in R.STAGES:
        if R.unsettled(stage):
            raise F.Refusal("a %s run can still get a result; collect it, relaunch it or leave it out first" % stage)
    rows = L.old_rows(red)
    for run in R.all_runs():
        attempt = D.finished(run, recs)
        if not attempt:
            continue
        row = rows.get((run.stage, run.run_id))
        if row is None or (row["attempt"], row["result_sha256"]) != (attempt, F.present_sha(run, attempt)):
            raise F.Refusal("link.json doesn't cover every finished run as it stands; run link_check.py first")
    readable = {k for k, r in rows.items() if r["readable"]}
    want = [D.equality_path(r) for r in R.drift_runs() if (r.stage, r.run_id) in readable]
    want += [D.pair_path(t) for t, a, b in D.pilot_pairs(recs)
             if {(a.stage, a.run_id), (b.stage, b.run_id)} <= readable]
    if not all(p.is_file() for p in want):
        raise F.Refusal("run drift_check.py --part=equality and --part=pilot_pairs first")
    return rows


# ---- one run ----------------------------------------------------------------------------------------------------
class Sources:
    """What provenance.json keeps of each source run."""

    def __init__(self):
        self.rows, self.fixed, self.differ = [], {}, {}

    def add(self, name, run, sha, attempt, letter):
        logic = (run.get("j6") or {}).get("logic_sha256")
        self.rows.append({"set": name, "run_id": run["run_id"], "arm": letter, "attempt": attempt, "file_sha256": sha,
                          **{k: run[k] for k in FROM_FILE}, "logic_sha256": logic})
        for key, value in (("revisions", run["revisions"]), ("versions", run["versions"]), ("j6", self.recipe(run))):
            if value is not None and json.dumps(self.fixed.setdefault(key, value)) != json.dumps(value):
                self.differ.setdefault(key, {})[name + "/" + run["run_id"]] = \
                    F.versions_differ(value, self.fixed[key]) if key == "versions" else []

    @staticmethod
    def recipe(run):
        return {k: run["j6"][k] for k in ("k", "group", "switches")} if "j6" in run else None


def same_number(a, b):
    """Bit-equal, with a null read as NaN: the job logs null where a step has no rewarded row."""
    a, b = (math.nan if x is None else float(x) for x in (a, b))
    return F.same_bits(a, b)


def recount(run, row):
    """FR's own count of a C run against the reader's row, at every step."""
    s, own = row["steps"], P.count(run["draws"], run["stage"])
    for t, (n, passes, capped) in enumerate(own):
        log = run["log"][t]
        if (s["n_draws"][t], s["n_pass"][t], s["capped"][t]) != (n, passes, capped):
            raise F.BadFile("step %d: FR's count of draws, passes or the cap isn't the reader's" % t)
        if not same_number(s["p_common"][t], log["judge_small_rewarded"]) or not same_number(s["p8"][t],
                                                                                         log["judge_small"]):
            raise F.BadFile("step %d: the reader's mean isn't the job's" % t)


def j6_rows(red, recs, links, src, runs):
    """(run, the reader's row) of each finished and readable run, one raw file at a time."""
    for run in runs:
        link = links.get((run.stage, run.run_id))
        if not link or not link["readable"]:
            continue
        raw, sha = F.raw_run(run, link["attempt"])
        rec = F.record(run, link["attempt"], recs)
        if not rec or rec.get("job_sha256") != raw["job_file_sha256"]:
            raise F.BadFile("the run's own job hash isn't its launch record's")
        row = red.reduce_run(raw, sha)
        if run.arm == "constrained":
            recount(raw, row)
        src.add(run.stage, raw, sha, link["attempt"], row["arm"])
        del raw
        yield run, row


def e1b_rows(red, src):
    """E1b's 96 rows, sorted by arm letter, task and seed."""
    for arm in sorted(("judge", "judgegate"), key=R.PLAN_ARM.get):
        for task, seed in R.units():
            raw, sha = F.raw(R.e1b_path(arm, task, seed), F.e1b_manifest())
            row = red.reduce_run(raw, sha)
            src.add("e1b", raw, sha, None, row["arm"])
            del raw
            yield row


# ---- the files --------------------------------------------------------------------------------------------------
class Folder:
    """The export while it's being written: names, row counts and LF hashes, in order."""

    def __init__(self, path):
        self.path, self.files = path, []

    def _close(self, name, n):
        self.files.append((name, n, lf_sha(self.path / name)))

    def lines(self, name, rows):
        """One JSON object a line, in the reader's own form."""
        n = 0
        with open(self.path / name, "w", encoding="ascii", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True) + "\n")
                n += 1
        self._close(name, n)

    def doc(self, name, obj, n=1):
        F.write_json(self.path / name, obj)
        self._close(name, n)


def hours_of(links):
    """{run_id: own hours} of E1b's 96 runs and the main C runs, and the names of the runs without. E1b's manifest
    lists result files only, so nothing vouches for its boot logs."""
    out = {}
    for arm in ("judge", "judgegate"):
        for task, seed in R.units():
            path, name = R.e1b_boot_log_path(arm, task, seed), R.e1b_run_id(arm, task, seed)
            out[name] = F.boot_hours(path.read_bytes(), name) if path.is_file() else None
    for run in R.main_runs():
        link = links.get((run.stage, run.run_id))
        if link and link["readable"]:
            out[run.run_id] = F.own_hours(run, link["attempt"])
    without = sorted(k for k, v in out.items() if v is None)
    return {k: v for k, v in sorted(out.items()) if v is not None}, without


def checked_copy(path, now):
    """A drift file's content, once it's known to be what the reader gives now."""
    got = F.read_json(path)
    if got != json.loads(json.dumps(now)):
        raise F.BadFile("%s isn't what the reader gives now; run drift_check.py again" % path.name)
    return got


def run_table(recs, links):
    """All 57 runs. status is "ok" when the run has a row in the export, else "missing"."""
    out = []
    for run in R.all_runs():
        o, link = R.outcome(run, recs), links.get((run.stage, run.run_id))
        out.append({"stage": run.stage, "run_id": run.run_id, "arm": R.PLAN_ARM[run.arm], "task": run.task,
                    "seed": run.seed, "launch": run.launch, "host": run.host, "attempt": o["attempt"],
                    "status": "ok" if link and link["readable"] else "missing",
                    "result_sha256": link["result_sha256"] if link else None, "relaunched": o["attempt"] == 2,
                    "lost_shared_instance": None if run.host is None or not o["attempt"]
                    else not F.shares_instance(run, recs),
                    "link": {k: link[k] for k in LINK_KEYS} if link else None})
    return out


def provenance(red, src, table, links, without_hours):
    ended = F.dated(R.decisions("seal_ended"))
    counts = {}
    for r in src.rows:
        by = counts.setdefault(r["set"], {})
        by[r["arm"]] = by.get(r["arm"], 0) + 1
    ref = [(r, r["stage"] + "/" + r["run_id"]) for r in table]
    return {"schema": "j6.export/1", "written_utc": F.utc(), "exporter_sha256": lf_sha(HERE / "export_j6.py"),
            "modules": {n: lf_sha(F.LANE / n if n == "j6_registry.py" else HERE / n) for n in MODULES},
            "repository_commit": head_commit(), "reducer_sha256": red.SHA256, "plan": F.pins()["plan"],
            "sources": src.rows, "counts": counts,
            "revisions": src.fixed.get("revisions"), "versions": src.fixed.get("versions"), **{
                k: (src.fixed.get("j6") or {}).get(k) for k in ("k", "group", "switches")},
            "runs_that_differ": {k: src.differ.get(k, {}) for k in ("revisions", "versions", "j6")},
            "relaunched": [n for r, n in ref if r["relaunched"]],
            "missing": [n for r, n in ref if r["result_sha256"] is None],
            "unreadable": [n for r, n in ref if r["result_sha256"] is not None and r["status"] == "missing"],
            "no_hours": without_hours,
            "seal": {"state": "ended" if ended else "sealed", "rows": ended}}


def write(red, recs, links, part):
    src, out = Sources(), Folder(part)
    out.lines("BASE.jsonl", e1b_rows(red, src))

    def of(runs):
        return (row for _, row in j6_rows(red, recs, links, src, runs))
    out.lines("C.jsonl", of(sorted(R.main_runs(), key=lambda r: (r.task, r.seed))))
    out.lines("RERUNS.jsonl", of(R.drift_runs()))
    out.lines("PILOT.jsonl", of(R.pilot_runs()))

    def taken(run):
        return (links.get((run.stage, run.run_id)) or {}).get("readable")
    for run in filter(taken, R.drift_runs()):
        out.doc("drift/%s.json" % run.run_id, checked_copy(
            D.equality_path(run), D.rerun_drift(red, run, D.finished(run, recs))))
    for task, pilot, main_run in D.pilot_pairs(recs):
        if taken(pilot) and taken(main_run):
            out.doc("pilot_pairs/%s.json" % task, checked_copy(
                D.pair_path(task), D.pair_drift(red, recs, pilot, main_run)))
    hours, without = hours_of(links)
    out.doc("HOURS.json", hours, len(hours))
    table = run_table(recs, links)
    out.doc("runs.json", table, len(table))
    out.doc("provenance.json", provenance(red, src, table, links, without))
    lines = ["# exporter %s" % lf_sha(HERE / "export_j6.py")]
    lines += ["# source %s %s %s" % (r["set"], r["file_sha256"], r["run_id"]) for r in src.rows]
    lines += ["%s  %s" % (sha, name) for name, _, sha in sorted(out.files)]
    F.write_text(part / "MANIFEST.sha256", "\n".join(lines) + "\n")
    out._close("MANIFEST.sha256", len(out.files))
    return out.files


def main(argv):
    argparse.ArgumentParser(description="J6a's export for RHOB's analysis").parse_args(argv)
    red, recs = F.reducer(), R.launches()
    links = ready(red, recs)
    part = R.export_dir().with_name("export.part")          # a build that broke off leaves only this behind
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir()
    try:
        files = write(red, recs, links, part)
        F.replace(part, R.export_dir())
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    for name, n, sha in files:
        F.say("%s  %s, %d row%s" % (sha, name, n, "" if n == 1 else "s"))
    F.say("written to runs/j6/SEALED/export/")
    return 0


if __name__ == "__main__":
    sys.exit(F.quiet_main(main))

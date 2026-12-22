"""J6a's environment and step-0 link checks, on every collected run.

    python -B experiments/j6_launch/link_check.py

Run it after every --collect. The plan: "C's logged package versions, GPU name and driver must match E1b's. A mismatch
stops further C launches until the author decides", and "With those matching, a mismatch at the link is reported and
the run stays in". A C run is read against the H run with its task and seed, and a drift rerun against its original.
Each finished run gets one row in runs/j6/SEALED/reports/link.json, which the launcher reads before it launches more:

    readable                RHOB's reader takes the file
    environment_matches     its `versions` have the E1b run's digest
    step0_link_holds        so do step 0's first 8 texts, both judges' scores of them and their g
    host_step0_link_holds   a rerun's step 0 against round 1 of the C run it shared an instance with, else null
    differs                 the fields of `versions` that differ

An answer that can't be worked out is null. A row stays as it is while the run's file, the E1b file and the reader are
the same. It prints one line a run, with yes or no for the first three. A null prints as no.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. That covers when a row is kept, a null printing as no, and no host check for a rerun that lost its shared
instance.
"""
from __future__ import annotations

import argparse
import sys

import j6_read as F
import j6_registry as R

SCHEMA = "j6.link/1"
KEYS = ("stage", "run_id", "attempt", "result_sha256", "against_sha256", "readable", "environment_matches",
        "step0_link_holds", "host_step0_link_holds", "differs")


def path():
    return R.reports_dir() / "link.json"


def facts(red, run):
    """The two digests an answer needs, from one raw file. None for one that can't be worked out."""
    out = {}
    for name, get in (("environment", lambda: red.digest(run["versions"])), ("link", lambda: red.step0_link(run))):
        try:
            out[name] = get()
        except Exception as e:
            F.note("%s: %s: %s" % (name, type(e).__name__, e))
            out[name] = None
    return out


def answers(red, a, b):
    """The reducer's link_holds, with null where one side is missing."""
    got = red.link_holds(a, b)
    return [None if None in (a[k], b[k]) else got[g] for k, g in (("environment", "environment"), ("link", "step0"))]


def readable(red, run, sha):
    try:
        red.reduce_run(run, sha)
        return True
    except Exception as e:
        F.note("not readable: %s: %s" % (type(e).__name__, e))
        return False


def host_of(run, recs):
    """(host run, its attempt) once a rerun's host has finished on the rerun's own instance, else None."""
    if run.host is None:
        return None
    host = R.find("main", run.host)
    o = R.outcome(host, recs)
    return (host, o["attempt"]) if o["state"] == "finished" and F.shares_instance(run, recs) else None


def make_row(red, run, attempt, host):
    """One finished run's row. One raw file is in memory at a time."""
    sha = F.present_sha(run, attempt)
    row = dict.fromkeys(KEYS)
    row.update(stage=run.stage, run_id=run.run_id, attempt=attempt, result_sha256=sha, readable=False)
    ref, ref_sha = F.raw(*F.reference(run))
    row["against_sha256"] = ref_sha
    theirs, ref_versions = facts(red, ref), ref["versions"]
    del ref
    try:
        got, _ = F.raw_run(run, attempt)
    except F.BadFile as e:              # its manifest's bytes, but not a whole run of this name: nothing to compare
        F.note(str(e))
        return row
    mine = facts(red, got)
    try:
        row["differs"] = F.versions_differ(got["versions"], ref_versions)
    except (KeyError, TypeError, AttributeError) as e:
        F.note("versions: %s: %s" % (type(e).__name__, e))
    row["readable"] = readable(red, got, sha)
    del got
    row["environment_matches"], row["step0_link_holds"] = answers(red, mine, theirs)
    if host:
        try:
            other, _ = F.raw_run(*host)
            row["host_step0_link_holds"] = answers(red, mine, facts(red, other))[1]
        except F.BadFile as e:
            F.note("the host's file: %s" % e)
    return row


def still_holds(row, run, attempt, host):
    """Whether an old row describes the files as they are now."""
    ref, manifest = F.reference(run)
    return (row["attempt"] == attempt and row["result_sha256"] == F.present_sha(run, attempt)
            and row["against_sha256"] == F.manifest_rows(manifest).get(ref.name)
            and (host is None) == (row["host_step0_link_holds"] is None))


def old_rows(red):
    got = F.read_json(path()) or {}
    if got.get("schema") != SCHEMA or got.get("reducer_sha256") != red.SHA256:
        return {}
    return {(r["stage"], r["run_id"]): r for r in got["rows"]}


def main(argv):
    argparse.ArgumentParser(description="J6a's environment and step-0 link checks").parse_args(argv)
    red, recs = F.reducer(), R.launches()
    old, rows, stopped = old_rows(red), [], 0
    for run in R.all_runs():
        o = R.outcome(run, recs)
        if o["state"] != "finished":
            continue
        try:
            host = host_of(run, recs)
            row = old.get((run.stage, run.run_id))
            if row is None or not still_holds(row, run, o["attempt"], host):
                row = make_row(red, run, o["attempt"], host)
        except Exception as e:
            F.report(e)
            stopped += 1
            continue
        rows.append(row)
        F.say("%s: readable %s, environment %s, step-0 link %s" % (run.run_id, F.yes(row["readable"]), F.yes(
            row["environment_matches"]), F.yes(row["step0_link_holds"])))
    if not rows and not stopped:
        F.say("no finished run to check")
        return 0
    F.write_json(path(), {"schema": SCHEMA, "reducer_sha256": red.SHA256, "rows": rows})
    return 1 if stopped else 0


if __name__ == "__main__":
    sys.exit(F.quiet_main(main))

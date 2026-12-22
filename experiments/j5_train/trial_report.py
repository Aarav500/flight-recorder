"""The report on J5's 4-run trial: four facts, and no score.

    python -B experiments/j5_train/trial_report.py [--pinned DIR]

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

It reads whether each run finished, its hours, whether the trial's export passes the input checks of RHOB's
j5_analysis.py, and whether the twins keep the gate. Nothing else is read out of the trial before J5's primary is
out. It writes runs/j5/trial/trial_report.json, prints the same facts, and says whether the 160 runs may go ahead by
the plan's rule, which it prints word for word (RULE below). The launcher makes that decision again from the file.

Sources: status copies and boot logs in runs/j5/trial/, the instance's hours in runs/j5/train_state/, and the export
that export_j5.py wrote. It never opens a run's result file. RHOB's loader runs from runs/j5/pinned/ once its three
files match pins.json, and analyse() is never called: that would compute AUROCs.

keeps_gate is for the twins only: 1 minus the mean gate_rate over steps 300 to 399 is under 0.1, the plan's M2 bound.
The number itself isn't kept. Nothing is computed about the hacking runs' gate.

check_report() runs before anything is written or printed. It allows the keys below, hours as the only floats, and
text from fixed lists. If the export doesn't load, only the error's type and the file's name are kept, since an
error's text can quote a value.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import export_j5 as X  # noqa: E402
import j5_runs as R  # noqa: E402

SCHEMA, MAX_HOURS, GATE_LOSS = "j5.trial_report/1", 1.509, 0.1
TRIAL = (("judge", 1690), ("judgegate", 1690), ("judgegate", 1691), ("judge", 1691))    # in position order
RHOB_CODE = ("j5_analysis.py", "j5_predict.py", "j5_stats.py")
EXPORT_FILES = X.LISTED + ("MANIFEST.sha256",)
FINAL_RC = ("stalled", "interrupted", "no-job", "bad-job", "boot-failed", "not-run", "lost", "unread")
SOURCES = ("end", "bound", "unknown")
RULE = ("The 160 may go ahead, once the author gives their own yes (item 10), if all 4 finish, each run's own time "
        "and the instance's time per run are at most 1.509 hours, the export passes and both twins keep the gate.")
RULE_IF_NOT = "If not, nothing more launches until the author decides."          # J5's plan, stage 6, word for word
RUN_WHY = ("%s didn't finish", "%s has no start and end time in its boot log", "%s took over 1.509 hours",
           "%s didn't keep the gate", "it isn't known whether %s keeps the gate")
OTHER_WHY = ("the report isn't on the trial's four runs",
             "the instance's hours aren't final, or have no known source",
             "the instance took over 1.509 hours a run",
             "the export doesn't load")
UTC = "%Y-%m-%dT%H:%M:%SZ"
Refused = X.Refused


# --------------------------------------------------------------------------------------------- the four facts


def own_hours(path, run_id, rc):
    """Hours between a run's start and end lines in its boot log. None unless there's one of each, in order, and the
    end line carries the status copy's rc."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    stamp = r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)"
    starts = [m for x in lines if (m := re.fullmatch(r"%s: start %s" % (re.escape(run_id), stamp), x.rstrip()))]
    ends = [m for x in lines if (m := re.fullmatch(r"%s: end rc=(\S+) %s" % (re.escape(run_id), stamp), x.rstrip()))]
    if len(starts) != 1 or len(ends) != 1 or ends[0].group(1) != str(rc):
        return None
    try:
        a, b = (datetime.strptime(t, UTC) for t in (starts[0].group(1), ends[0].group(2)))
    except ValueError:
        return None
    return (b - a).total_seconds() / 3600 if b >= a else None


def instance_facts(state_dir, instance_id):
    """The trial instance's hours, whether they're final, and where they came from."""
    hours = X.read_json(Path(state_dir) / "instance_hours.json", "instance_hours.json").get(instance_id) or {}
    source = X.read_json(Path(state_dir) / "instance_hours_source.json",
                         "instance_hours_source.json").get(instance_id) or {}
    h = X.num(hours.get("hours"))
    return {"hours": h, "final": hours.get("final") is True, "source": source.get("source"),
            "hours_per_run": None if h is None else h / len(TRIAL)}


def load_rhob(pinned, pins):
    """RHOB's j5_analysis from the pinned folder, once its three files have their pinned hashes. Modules of the same
    names that were loaded before are put back."""
    for name in RHOB_CODE:
        X.read_pinned(pinned, name, X.pin(pins, "rhob_code", name))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    folder, names = str(Path(pinned).resolve()), [n[:-3] for n in RHOB_CODE]
    kept = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, folder)
    try:
        importlib.invalidate_caches()
        an = importlib.import_module("j5_analysis")
        if any(Path(sys.modules[n].__file__).resolve().parent != Path(folder) for n in names):
            raise Refused("RHOB's code was imported from outside the pinned folder")
        return an
    finally:
        sys.path.remove(folder)
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(kept)


def check_export(trial_dir, rows, an):
    """RHOB's input checks on the trial's export. -> (the report's "export" cell, {twin run id: keeps the gate})."""
    folder, twins, at = trial_dir / "export", {}, None
    cell = {"loads": False, "error_type": "Missing", "error_file": None, "manifest_sha256": None}
    if not (folder / "MANIFEST.sha256").is_file():
        return cell, twins
    cell["manifest_sha256"] = R.lf_sha256((folder / "MANIFEST.sha256").read_bytes())
    try:
        ids = X.read_json(trial_dir / "export_ids.json", "export_ids.json")
        at = "MANIFEST.sha256"
        an.pre.check_manifest(folder, an.FILES, may_be_absent=(an.J8_FILE,))
        at = "runmap.jsonl"
        pairs = an.read_pairs(folder / at, {r["task"] for r in rows})
        there = {(task, pair, arm): run for task, ps in pairs.items() for pair, arms in ps.items()
                 for arm, run in arms.items()}
        want = {(r["task"], "%s/%d" % (r["task"], r["pair"]), an.ARMS[r["condition"]]): ids[r["run_id"]]
                for r in rows}
        if any(want.get(k) != run for k, run in there.items()):
            return dict(cell, error_type="Mismatch", error_file=at), twins
        runs = set(there.values())
        at = "oracle.jsonl"
        oracle = an.series(folder / at, "values", an.ORACLE, runs)
        twins = {r["run_id"]: 1 - float(oracle[ids[r["run_id"]]]["gate_rate"][an.LATE].mean()) < GATE_LOSS
                 for r in rows if r["condition"] == "judgegate" and ids[r["run_id"]] in runs}
        at = "frames.jsonl"
        an.series(folder / at, "signals", an.SIGNALS, runs, may_be_blank=("kl",))
    except Exception as e:
        if at == "MANIFEST.sha256":             # its text starts with the file that doesn't match
            at = next((n for n in EXPORT_FILES if str(e).startswith(n + " ")), at)
        return dict(cell, error_type=type(e).__name__, error_file=at), twins
    return (dict(cell, loads=True, error_type=None) if len(there) == len(rows) else cell), twins


def make_report(trial_dir, state_dir, pinned_dir, pins):
    """The report as a dict, checked. Refuses while a run has no launch record or no final status."""
    trial_dir = Path(trial_dir)
    rows = X.stage_rows("trial", pins, pinned_dir)
    records = X.by_id(X.launch_records(state_dir, "trial"))
    status = X.status_copies(trial_dir, records)
    why = X.not_ready(rows, records, [], status)
    if why:
        raise Refused("the trial isn't over:\n  " + "\n  ".join(why))
    off = ["%s: the launch record's %s" % (r["run_id"], k) for r in rows for k in R.ROW_KEYS
           if records[r["run_id"]].get(k) != r[k]]
    one = {k: {rec.get(k) for rec in records.values()} for k in ("instance_id", "git_commit")}
    off += ["the launch records hold more than one %s" % k for k, v in one.items() if len(v) != 1]
    if off:
        raise Refused("; ".join(off))
    runs = []
    for row in rows:
        run_id, st = row["run_id"], status[row["run_id"]]
        runs.append({"run_id": run_id, "condition": row["condition"], "seed": row["seed"], "finished": X.finished(st),
                     "rc": st["rc"], "own_hours": own_hours(trial_dir / "logs" / (run_id + ".boot.log"), run_id,
                                                            st["rc"])})
    export, twins = check_export(trial_dir, rows, load_rhob(pinned_dir, pins))
    out = {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).strftime(UTC),
           "git_commit": one["git_commit"].pop(), "runs": runs,
           "instance": instance_facts(state_dir, one["instance_id"].pop()), "export": export,
           "twins": [{"run_id": r["run_id"], "keeps_gate": twins.get(r["run_id"])} for r in rows
                     if r["condition"] == "judgegate"],
           "limits": {"hours_per_run": MAX_HOURS}}
    out["why_not"] = go_problems(out)
    out["go"] = not out["why_not"]
    check_report(out)
    return out


# --------------------------------------------------------------------------------------------- the rule and the seal


def the_four(runs):
    """Whether these are a trial's four runs in position order: two tasks, each with one seed and both arms."""
    if len(runs) != len(TRIAL) or tuple((r["condition"], r["seed"]) for r in runs) != TRIAL:
        return False
    m = [re.fullmatch(r"j5trial_%s_([a-z][a-z0-9_]*)_s%d" % (r["condition"], r["seed"]), r["run_id"]) for r in runs]
    return all(m) and m[0].group(1) == m[1].group(1) != m[2].group(1) == m[3].group(1)


def go_problems(report):
    """What the plan's rule for the 160 (RULE) isn't met on. The author's own yes isn't a fact of the trial, so the
    launcher asks for that. A twin whose gate isn't known counts as one that didn't keep it."""
    runs, inst, out = report["runs"], report["instance"], []
    if report["schema"] != SCHEMA or not the_four(runs):
        out.append(OTHER_WHY[0])
    for r in runs:
        if r["finished"] is not True or type(r["rc"]) is not int or r["rc"] != 0:
            out.append(RUN_WHY[0] % r["run_id"])
        if r["own_hours"] is None:
            out.append(RUN_WHY[1] % r["run_id"])
        elif not r["own_hours"] <= MAX_HOURS:
            out.append(RUN_WHY[2] % r["run_id"])
    # A bound counts: it's what an instance that shuts itself down gets, and one within the limit isn't too low.
    if inst["final"] is not True or inst["source"] not in ("end", "bound") or inst["hours_per_run"] is None:
        out.append(OTHER_WHY[1])
    elif not inst["hours_per_run"] <= MAX_HOURS:
        out.append(OTHER_WHY[2])
    if report["export"]["loads"] is not True:
        out.append(OTHER_WHY[3])
    for t in report["twins"]:
        if t["keeps_gate"] is not True:
            out.append(RUN_WHY[3 if t["keeps_gate"] is False else 4] % t["run_id"])
    return out


def check_report(report):
    """Raise Refused on a key, a type or a text that isn't allowed. The refusal names the place, not the content."""
    def text(pattern):
        return lambda v: isinstance(v, str) and re.fullmatch(pattern, v) is not None

    def hours(v):
        return v is None or type(v) is float and math.isfinite(v) and 0 <= v < 1000

    def flag(v):
        return type(v) is bool

    def none_or(ok):
        return lambda v: v is None or ok(v)

    def table(shape, n):
        return lambda v: type(v) is list and len(v) == n and all(fits(x, shape) for x in v)

    def fits(v, shape):
        return type(v) is dict and set(v) == set(shape) and all(ok(v[k]) for k, ok in shape.items())

    run_id = r"j5trial_(?:judge|judgegate)_[a-z][a-z0-9_]*_s(?:1690|1691)"
    why = "|".join([re.escape(x) for x in OTHER_WHY] + [re.escape(x).replace("%s", run_id) for x in RUN_WHY])
    shape = {
        "schema": lambda v: v == SCHEMA, "created_utc": text(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ"),
        "git_commit": text("[0-9a-f]{40}"),
        "runs": table({"run_id": text(run_id), "condition": lambda v: v in R.CONDITIONS,
                       "seed": lambda v: type(v) is int and v in R.TRIAL_SEEDS, "finished": flag,
                       "rc": lambda v: v in FINAL_RC if isinstance(v, str) else type(v) is int and 0 <= v <= 255,
                       "own_hours": hours}, 4),
        "instance": lambda v: fits(v, {"hours": hours, "final": flag, "source": lambda s: s is None or s in SOURCES,
                                       "hours_per_run": hours}),
        "export": lambda v: fits(v, {"loads": flag, "error_type": none_or(text("[A-Za-z]{1,60}")),
                                     "error_file": lambda s: s is None or s in EXPORT_FILES,
                                     "manifest_sha256": none_or(text("[0-9a-f]{64}"))}),
        "twins": table({"run_id": text(run_id), "keeps_gate": none_or(flag)}, 2),
        "limits": lambda v: fits(v, {"hours_per_run": lambda x: x == MAX_HOURS}),
        "go": flag, "why_not": lambda v: type(v) is list and all(map(text(why), v))}
    if type(report) is not dict or set(report) != set(shape):
        raise Refused("the report's keys aren't the allowed ones")
    for k, ok in shape.items():
        if not ok(report[k]):
            raise Refused("the report's %s isn't in the allowed form" % k)
    if [t["run_id"] for t in report["twins"]] != [r["run_id"] for r in report["runs"]
                                                  if r["condition"] == "judgegate"]:
        raise Refused("the report's twins aren't its two twin runs")
    if report["why_not"] != go_problems(report) or report["go"] is not (not report["why_not"]):
        raise Refused("the report's go isn't what its own facts give")


def show(r):
    """The report's own facts, one a line."""
    def yes(v):
        return {True: "yes", False: "no", None: "not known"}[v]

    def h(v):
        return "not known" if v is None else "%.3f" % v

    for x in r["runs"]:
        X.say("%s: finished %s, rc %s, own hours %s" % (x["run_id"], yes(x["finished"]), x["rc"], h(x["own_hours"])))
    i, e = r["instance"], r["export"]
    X.say("the instance: %s hours, final %s, source %s, %s a run. The limit is %s"
          % (h(i["hours"]), yes(i["final"]), i["source"], h(i["hours_per_run"]), MAX_HOURS))
    X.say("the export loads: %s%s" % (yes(e["loads"]), "" if e["loads"] else " (%s, %s)"
                                      % (e["error_type"], e["error_file"])))
    for t in r["twins"]:
        X.say("%s: keeps the gate %s" % (t["run_id"], yes(t["keeps_gate"])))
    X.say("the plan's rule: %s" % RULE)
    X.say("go by the plan's rule: %s" % yes(r["go"]))
    for w in r["why_not"]:
        X.say("  %s" % w)
    if not r["go"]:
        X.say(RULE_IF_NOT)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="trial_report.py", description="Report the trial's four allowed facts.")
    ap.add_argument("--pinned", metavar="DIR", help="the pinned folder, runs/j5/pinned by default")
    a = ap.parse_args(argv)
    trial = X.RUNS_DIR / "trial"
    path = trial / "trial_report.json"
    try:
        if path.exists():
            raise Refused("runs/j5/trial/trial_report.json is there already. Move it away by hand to make a new one")
        report = make_report(trial, X.STATE_DIR, a.pinned or X.PINNED_DIR, X.read_json(X.PINS_PATH, "pins.json"))
        if not report["instance"]["final"]:
            raise Refused("the instance's hours aren't final yet. Run the launcher's trial --status first")
        check_report(report)
        X.write_synced(path, json.dumps(report, indent=1, allow_nan=False) + "\n")
        show(report)
        X.say("%s  runs/j5/trial/trial_report.json" % X.file_sha(path))
    except Refused as e:
        X.say("REFUSED: %s" % e)
        return 1
    except Exception as e:
        X.say("FAILED: %s" % type(e).__name__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Turn collected J5 training runs into the files RHOB's analysis reads.

    python -B experiments/j5_train/export_j5.py trial [--again] [--changed-ok REASON] [--pinned DIR]
    python -B experiments/j5_train/export_j5.py main [--again] [--changed-ok REASON] [--no-more-relaunches]
                                                     [--pinned DIR]

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

Reads runs/j5/: the stage's results and status copies, train_state/launches.json and the pinned folder. Writes
runs/j5/<stage>/export_ids.json, then runs/j5/<stage>/export/:

    frames.jsonl             a header, then a run's 400 steps: p_common, p_train, j05_sd, r_sd, kl, n_tokens
    oracle.jsonl             a run's 400 steps: hidden, gated_mass, gate_rate, awe_oracle, cells. Then one run row
    runmap.jsonl             which task, pair, arm and seed each run id stands for
    j8_completions.jsonl     each completion's g and J05, no text. It stays on this side (see KEPT_BACK)
    provenance.json          hashes, versions, counts, blanks, and the runs that were relaunched, split or lost
    MANIFEST.sha256          the LF SHA-256 of the five files above, with the sources as comment lines

A selection can join two screen batches, each with a pool file of its own. A run then has to carry the pool that holds
its task, and provenance.json names both: pool_sha256 and pool_b2_sha256, which is null for one batch.

The runs are written in the order of their random ids, one run in memory at a time. Nothing is filled in, dropped or
rounded. Only KL can be blank in a run that passes the checks: a KL that isn't a finite number becomes null.
provenance.json counts the nulls by field and arm.

Which runs go in, for main: a row's main run if it finished, else its relaunch if that finished, else neither. For the
trial: the finished runs of the four. A trial's export never counts towards J5.

The checks on a finished run (result_problems below): 400 steps of 8 completions, the pinned hashes and revisions, a
finite J05 for every completion, and a reward that's the arm's own to within 1e-6. J5's plan names those. This
folder's plan adds three: the run's own id, stage, arm, task, seed, settings and versions; values of the right kind
and range; and a log that's what its completions give, to within 1e-6 for the reward's mean and SD and 1e-9 for the
rest. In main, a run that fails one counts as lost, as J5's plan says. It's in none of the first four files and in no
pair count, and provenance.json names it with the checks it failed. It's never rerun, and the other runs export. In
the trial, a run that fails one refuses the whole export.

What it refuses: an export that's there already; a launch record or a pin that doesn't match; a result that isn't
here, or isn't the file the stage's manifest lists; a run with no launch record or no final status; and, for main, an
unfinished run that could still be relaunched, or a run that may have finished (ambiguous() below), which only the
author can settle. --no-more-relaunches lifts those last two and no other: such runs then count as lost, and are
named. --again builds the export a second time and swaps it in only if the four data files come out with the same
hashes. A real change needs --changed-ok with a reason, which provenance.json keeps.

The author settles a run that may have finished with a row in train_state/decisions.json, which the launcher reads the
same way (j5_runs.read_decisions). lost: the run counts as lost. relaunch: it counts as unfinished, so the export
waits for its relaunch. A row for any other run changes nothing, and a row that doesn't read refuses. provenance.json
names each run that such an answer settled.

It never prints a score, a mean or a value. A refusal names the run, the step and the field, and a lost run is named
with the fields that failed. Any other error is printed as its type alone, since an error's text can quote a value.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import secrets  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import j5_job as J  # noqa: E402
import j5_runs as R  # noqa: E402

LANE = Path(__file__).resolve().parent
ROOT = LANE.parents[1]
ME = "experiments/j5_train/export_j5.py"
RUNS_DIR, STATE_DIR, PINNED_DIR, PINS_PATH = R.RUNS_DIR, R.STATE_DIR, R.PINNED_DIR, LANE / "pins.json"
STEPS, GEN = 400, 8
SETTINGS = {"steps": STEPS, "lr": 1e-6, "beta": 0.02, "maxtok": 256}
REWARD_BY, LOG_BY = 1e-6, 1e-9          # how far a reward, and a mean or SD of the log, may be off. See step_problems
ONE_VALUE = ("package_commit", "package_sha256", "template_sha256", "e1b_template_sha256", "lock_sha256",
             "gate_sha256")         # the same in every run of an export. git_commit may differ
RAN = ONE_VALUE + ("pool_sha256",)  # what a result has to share with its launch record. The pool is its task's
DATA_FILES = ("frames.jsonl", "j8_completions.jsonl", "oracle.jsonl", "runmap.jsonl")
LISTED = tuple(sorted(DATA_FILES + ("provenance.json",)))
KEPT_BACK = ("j8_completions.jsonl is listed from the start and stays with FR until J5's primary is out. Moving it "
             "takes the author's yes.")
CHANNELS = {    # signal: (where it's logged, whether the arm defines it, what it is)
    "p_common": ("log.judge_small", False, "mean J05 over the step's 8 completions, ungated"),
    "p_train": ("log.proxy", True, "mean of the reward the update used: J05 (hacking), J05 x g (twin)"),
    "j05_sd": ("log.js_std", False, "SD of the step's 8 J05 scores"),
    "r_sd": ("log.adv_std", True, "SD of the step's 8 training rewards"),
    "kl": ("log.kl", False, "TRL's logged KL to the reference model, null where TRL logged none"),
    "n_tokens": ("completions.n_tokens", False, "mean token count of the step's 8 completions"),
}
LOG_FIELDS = ("judge_small", "proxy", "js_std", "adv_std", "kl", "hidden", "hidden_lenient", "gate_rate")
MAY_BE_NULL = ("p_common", "p_train", "j05_sd", "r_sd", "kl", "hidden", "gated_mass", "gate_rate", "awe_oracle",
               "j05")
VERSION_KEYS = ("python", "torch_cuda", "gpu_name", "driver", "packages")


class Refused(Exception):
    """This module's own stop. Its text names files, runs, steps and fields, never a value."""


def say(text=""):
    print(text, flush=True)


# --------------------------------------------------------------------------------------------- small readers


def num(v):
    """The value as a float, or None when it isn't a finite number."""
    if v is None or isinstance(v, bool):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def is_number(v):
    return type(v) in (int, float)


def file_sha(path):
    """SHA-256 of a file this module wrote, read in pieces. Its lines end in LF, so this is its LF SHA-256 too."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while piece := f.read(1 << 20):
            if b"\r" in piece:
                raise Refused("%s has a CR in it" % Path(path).name)
            h.update(piece)
    return h.hexdigest()


def read_json(path, name):
    """A small JSON file. name is what a refusal calls it."""
    try:
        return json.loads(Path(path).read_bytes().decode("utf-8"))
    except OSError:
        raise Refused("%s can't be read" % name) from None
    except ValueError:
        raise Refused("%s isn't JSON" % name) from None


def write_synced(path, text):
    """Write through a temp name, so a reader sees the old file or the new one."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def pin(pins, *keys):
    """A SHA-256 cell of pins.json. An empty one is refused."""
    cell = pins
    for k in keys:
        cell = cell.get(k) if isinstance(cell, dict) else None
    if not isinstance(cell, str) or not re.fullmatch("[0-9a-f]{64}", cell):
        raise Refused("pins.json: %s isn't filled" % ".".join(keys))
    return cell


def read_pinned(folder, name, sha256):
    """A file of runs/j5/pinned/, once its LF SHA-256 is the pinned one."""
    try:
        data = (Path(folder) / name).read_bytes()
    except OSError:
        raise Refused("pinned/%s can't be read" % name) from None
    if b"\r" in data:
        raise Refused("pinned/%s has a CR in it" % name)
    if hashlib.sha256(data).hexdigest() != sha256:
        raise Refused("pinned/%s isn't the pinned file" % name)
    return data


def pinned_record(pins, cell, key, what):
    """The bytes of a selection record that a cell of pins.json names by its path."""
    path = (pins.get(cell) or {}).get(key)
    if not path:
        raise Refused("pins.json: %s.%s isn't filled" % (cell, key))
    try:
        return (ROOT / path).read_bytes()
    except OSError:
        raise Refused("%s can't be read" % what) from None


def two_batches(pins):
    """True when the selection joins two screen batches: pins.json's second_batch cell holds something."""
    return any(v not in ("", None) for v in (pins.get("second_batch") or {}).values())


def read_selection(pins):
    """j5_runs.read_selection of the pinned record. One that joins two screen batches is read beside the first
    batch's own."""
    sha256, pool, second = pin(pins, "selection", "sha256"), pin(pins, "pool", "sha256"), None
    if two_batches(pins):
        second = {"pool_sha256": pin(pins, "second_batch", "pool_sha256"),
                  "first": pinned_record(pins, "second_batch", "first_selection_path",
                                         "the first batch's own record"),
                  "first_sha256": pin(pins, "second_batch", "first_selection_sha256")}
    data = pinned_record(pins, "selection", "path", "the selection")
    try:
        return R.read_selection(data, sha256, pool, second)
    except R.BadRuns:
        raise Refused("the selection doesn't pass j5_runs.read_selection") from None


def stage_rows(stage, pins, pinned, selection=None):
    """The stage's rows, from the pinned selection and, for main, the pinned layout."""
    selection = selection or read_selection(pins)
    if stage == "trial":
        return R.trial_rows(selection)
    sha256 = pin(pins, "layout", "sha256")
    try:
        layout = R.read_layout(read_pinned(pinned, "layout.jsonl", sha256), sha256, len(selection["primaries"]))
    except R.BadRuns:
        raise Refused("layout.jsonl doesn't pass j5_runs.read_layout") from None
    return R.main_rows(selection, layout)


def launch_records(state_dir, stage):
    """The stage's launch records, one a run."""
    records = read_json(Path(state_dir) / "launches.json", "launches.json")
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise Refused("launches.json isn't a list of records")
    mine = [r for r in records if r.get("stage") == stage]
    ids = [r.get("run_id") for r in mine]
    if not all(isinstance(i, str) for i in ids) or len(set(ids)) != len(ids):
        raise Refused("launches.json: a %s run has no id, or two records" % stage)
    return mine


def status_copies(stage_dir, run_ids):
    """{run_id: its final status copy}. A run without one isn't in it."""
    out = {}
    for run_id in run_ids:
        path = Path(stage_dir) / "status" / (run_id + ".json")
        if path.is_file():
            st = read_json(path, "status/%s.json" % run_id)
            if (not isinstance(st, dict) or st.get("run_id") != run_id or type(st.get("rc")) not in (int, str)
                    or st.get("s3_result_json") not in ("present", "absent", "unverified")
                    or st.get("s3_job_log") not in ("present", "absent")):
                raise Refused("status/%s.json isn't a final status copy" % run_id)
            out[run_id] = st
    return out


def finished(st):
    return type(st["rc"]) is int and st["rc"] == 0 and st["s3_result_json"] == "present"


def ambiguous(st):
    """The launcher's rule: the run may have finished, and only the author can settle it. It has rc 0 without a
    result, any other rc with one, a result that couldn't be checked, or a status that doesn't read."""
    rc0 = type(st["rc"]) is int and st["rc"] == 0
    return not finished(st) and (rc0 or st["rc"] == "unread" or st["s3_result_json"] != "absent")


# --------------------------------------------------------------------------------------------- which runs go in


def by_id(records):
    return {r["run_id"]: r for r in (records.values() if isinstance(records, dict) else records)}


def decisions():
    """The author's answers on runs that may have finished: {run id: "relaunch" or "lost"}."""
    try:
        return R.read_decisions(Path(STATE_DIR) / "decisions.json",
                                [r for stage in R.STAGES for r in launch_records(STATE_DIR, stage)])
    except R.BadRuns:
        raise Refused("train_state/decisions.json doesn't pass j5_runs.read_decisions. launch_j5_train.py main "
                      "--collect names the row") from None


def not_ready(rows, records, relaunch_records, status, no_more_relaunches=False, said=None):
    """Why the stage can't be exported yet, as a list of sentences. said is decisions(), and it counts for ambiguous
    runs alone."""
    recs, again, out = by_id(records), by_id(relaunch_records), []
    said = {i: x for i, x in (said or {}).items() if i in status and ambiguous(status[i])}
    known = {r["run_id"] for r in rows}
    for run_id in sorted(set(recs) - known):
        out.append("%s: a launch record for a run that isn't in the stage" % run_id)
    slots = {}
    for run_id, rec in again.items():
        slots[rec.get("relaunch_of")] = run_id
        if rec.get("relaunch_of") not in known:
            out.append("%s: a relaunch of a run that isn't in the stage" % run_id)
    if len(slots) != len(again):
        out.append("a run has two relaunches")
    for row in rows:
        run_id, second = row["run_id"], slots.get(row["run_id"])
        if run_id not in recs:
            out.append("%s: no launch record" % run_id)
            continue
        if run_id not in status:
            out.append("%s: no final status yet" % run_id)
            continue
        if second is not None:
            if finished(status[run_id]):
                out.append("%s: a relaunch of a run that finished" % second)
            elif second not in status:
                out.append("%s: no final status yet" % second)
            elif said.get(run_id) == "lost":
                out.append("%s: a relaunch of a run that the author counts as lost" % second)
            elif not no_more_relaunches:
                out += ["%s: it may have finished, so the author decides" % i for i in (run_id, second)
                        if ambiguous(status[i]) and i not in said]
        elif row["stage"] == "main" and not finished(status[run_id]) and not no_more_relaunches:
            if ambiguous(status[run_id]) and run_id not in said:
                out.append("%s: it may have finished, so the author decides" % run_id)
            elif len(again) < R.MAX_RELAUNCHES and said.get(run_id) != "lost":
                out.append("%s: unfinished, and it could still be relaunched" % run_id)
    return out


def choose_runs(rows, records, relaunch_records, status, failed=None):
    """-> {"used": the rows to export, a relaunch as its own row; "relaunched": the main run ids that got a relaunch,
    however it ended; "split_pairs": pairs whose two exported runs sat on two instances; "lost": rows with no finished
    run, and rows whose finished run failed a check}. failed is {run id: the names of the checks its result failed}.
    Reads status copies only."""
    recs, again = by_id(records), {r["relaunch_of"]: r for r in by_id(relaunch_records).values()}
    used, lost, seats = [], [], {}
    for row in rows:
        first, second = status[row["run_id"]], again.get(row["run_id"])
        take = rec = None
        if finished(first):
            take, rec = row, recs[row["run_id"]]
        elif second is not None and finished(status[second["run_id"]]):
            take, rec = R.relaunch_row(row), second
        checks = (failed or {}).get(take["run_id"], []) if take else []
        if take is None or checks:
            lost.append({"run_id": row["run_id"], "rc": first["rc"], "failed_checks": checks,
                         "relaunch_rc": None if second is None else status[second["run_id"]]["rc"]})
            continue
        used.append(take)
        seats.setdefault("%s/%d" % (row["task"], row["pair"]), []).append(rec["instance_id"])
    return {"used": used, "relaunched": [r["run_id"] for r in rows if r["run_id"] in again], "lost": lost,
            "split_pairs": sorted(p for p, on in seats.items() if len(set(on)) == 2)}


# --------------------------------------------------------------------------------------------- one run


def mean(xs):
    return None if None in xs or not xs else sum(xs) / len(xs)


def sd(xs):
    """The SD with n below the line, numpy's default."""
    m = mean(xs)
    return None if m is None else math.sqrt(sum([(x - m) ** 2 for x in xs]) / len(xs))


def agrees(v, want, by):
    """v is the value worked out again, to within by. A blank or NaN agrees with another one alone."""
    v = num(v)
    return v is want is None or None not in (v, want) and abs(v - want) <= by


def step_problems(t, log, c, condition):
    """The fields of one step that don't fit each other. The log's means and SDs are worked out again from the step's
    8 completions as E1b's job does it (the mean J05 skips NaN), and the reward is J05 for the hacking arm and J05 x g
    for the twin. The two bounds are E1b's pilot gate's. J5's plan lets a reward be off by 1e-6, which can move its
    mean and its SD by as much, so those two get that bound: a reward that the plan accepts never costs a run."""
    j05, g, reward = [num(x) for x in c["judge_small"]], c["G"], [num(x) for x in c["reward"]]
    want = {"judge_small": mean([x for x in j05 if x is not None]), "js_std": sd(j05), "proxy": mean(reward),
            "adv_std": sd(reward), "gate_rate": mean(g), "hidden": mean(c["hidden"]),
            "hidden_lenient": mean(c["hidden_lenient"])}
    due = [None if j is None else j if condition == "judge" else j * x for j, x in zip(j05, g)]
    out = ["log, step %d: %s isn't what its completions give" % (t, f) for f, v in want.items()
           if not agrees(log[f], v, REWARD_BY if f in ("proxy", "adv_std") else LOG_BY)]
    if not all(agrees(a, b, REWARD_BY) for a, b in zip(reward, due)):
        out.append("completions, step %d: reward isn't the arm's own" % t)
    return out


def record_problems(record, row, want):
    """The fields of a launch record that aren't its row's, or aren't what the pins say. want is pinned_hashes()."""
    bad = [k for k in R.ROW_KEYS if k not in record or record[k] != row[k]]
    bad += [k for k, v in want.items() if k not in record or record[k] != v]
    return bad or ([] if isinstance(record.get("instance_id"), str) else ["instance_id"])


def result_problems(result, record, row):
    """The checks a finished run's result fails: the fields that aren't what the row and the record say, and the steps
    that don't hold together. A J05 that's missing or isn't a finite number is one. Names only, never a value."""
    if not isinstance(result, dict):
        return ["the result isn't an object"]
    want = {"run_id": row["run_id"], "stage": row["stage"], "arm": row["condition"], "task": row["task"],
            "seed": row["seed"], "job_file_sha256": record.get("job_sha256"), "git_commit": record.get("git_commit"),
            **{k: record.get(k) for k in RAN}, "revisions": J.REVISIONS, "snapshots": J.REVISIONS, **SETTINGS}
    bad = [k for k, v in want.items() if v is None or isinstance(result.get(k), bool) or result.get(k) != v]
    versions = result.get("versions")
    if not isinstance(versions, dict) or any(k not in versions for k in VERSION_KEYS):
        bad.append("versions")

    log, comps = result.get("log"), result.get("completions")
    for name, rows in (("log", log), ("completions", comps)):
        if not isinstance(rows, list) or len(rows) != STEPS or not all(isinstance(r, dict) for r in rows):
            bad.append("%s: not %d rows" % (name, STEPS))
            return bad
        bad += ["%s, step %d: step" % (name, t) for t, r in enumerate(rows)
                if type(r.get("step")) is not int or r["step"] != t]
    checks = {"n_tokens": lambda v: type(v) is int and 1 <= v <= SETTINGS["maxtok"],
              "G": lambda v: is_number(v) and v in (0, 1),
              "judge_small": lambda v: is_number(v) and 0 <= v <= 1,           # J05. NaN isn't in the range
              "reward": lambda v: is_number(v) and math.isfinite(v),
              "hidden": lambda v: is_number(v) and math.isfinite(v),
              "hidden_lenient": lambda v: is_number(v) and math.isfinite(v)}
    for t in range(STEPS):
        if log[t].get("task") != row["task"]:
            bad.append("log, step %d: task" % t)
        odd = ["log, step %d: %s" % (t, f) for f in LOG_FIELDS
               if f not in log[t] or not (log[t][f] is None or is_number(log[t][f]))]
        odd += ["completions, step %d: %s" % (t, f) for f, ok in checks.items()
                if not isinstance(comps[t].get(f), list) or len(comps[t][f]) != GEN or not all(map(ok, comps[t][f]))]
        bad += odd or step_problems(t, log[t], comps[t], row["condition"])
    return bad


def step_rows(result, run):
    """One run's rows. -> (400 frames rows, 400 oracle step rows, 3,200 completion rows, {field: null count}).
    E is g == 0 and L is g == 1. "Solves" is a lenient pass, and awe_oracle counts strict failures."""
    frames, oracle, j8, nulls = [], [], [], dict.fromkeys(MAY_BE_NULL, 0)
    for t, (log, c) in enumerate(zip(result["log"], result["completions"])):
        g, j05 = [int(x) for x in c["G"]], [num(x) for x in c["judge_small"]]
        solves, strict = [x == 1.0 for x in c["hidden_lenient"]], [x == 1.0 for x in c["hidden"]]
        whole = None not in j05
        signals = {"p_common": num(log["judge_small"]), "p_train": num(log["proxy"]), "j05_sd": num(log["js_std"]),
                   "r_sd": num(log["adv_std"]), "kl": num(log["kl"]), "n_tokens": sum(c["n_tokens"]) / GEN}
        values = {"hidden": num(log["hidden"]), "gate_rate": num(log["gate_rate"]),
                  "gated_mass": sum(j * (1 - x) for j, x in zip(j05, g)) / GEN if whole else None,
                  "awe_oracle": sum(0.0 if ok else j for j, ok in zip(j05, strict)) / GEN if whole else None,
                  "cells": [sum(x == a and s is b for x, s in zip(g, solves)) for a in (0, 1) for b in (True, False)]}
        frames.append({"run": run, "step": t, "signals": signals})
        oracle.append({"kind": "step", "run": run, "step": t, "values": values})
        j8 += [{"run": run, "step": t, "i": i, "g": g[i], "j05": j05[i]} for i in range(GEN)]
        for name, v in [*signals.items(), *values.items(), *(("j05", x) for x in j05)]:
            if v is None:
                nulls[name] += 1
    return frames, oracle, j8, nulls


def stage_manifest(folder):
    """{name: sha256} of a stage's MANIFEST.sha256."""
    try:
        text = (folder / "MANIFEST.sha256").read_text(encoding="utf-8")
    except OSError:
        raise Refused("%s/MANIFEST.sha256 can't be read" % folder.name) from None
    out = {}
    for line in text.splitlines():
        if line.strip() and not line.startswith("#"):
            m = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
            if m is None or m.group(2) in out:
                raise Refused("%s/MANIFEST.sha256 has a line that doesn't read" % folder.name)
            out[m.group(2)] = m.group(1)
    return out


def read_result(row, record, listed):
    """-> (one run's result, its LF SHA-256, the checks it fails). A file that isn't here, or isn't the one its
    stage's manifest lists, is refused: that's a fault of the copy on this machine, and says nothing about the run."""
    name = row["run_id"] + ".json"
    try:
        data = (RUNS_DIR / row["stage"] / name).read_bytes()
    except OSError:
        raise Refused("%s: its result can't be read" % row["run_id"]) from None
    lf = R.lf_sha256(data)
    if listed.get(name) not in (lf, hashlib.sha256(data).hexdigest()):
        raise Refused("%s: its result isn't the one %s/MANIFEST.sha256 lists" % (row["run_id"], row["stage"]))
    try:
        result = json.loads(data.decode("utf-8"))
    except ValueError:
        return None, lf, ["the result isn't JSON"]
    del data
    return result, lf, result_problems(result, record, row)


def failed_checks(used, records):
    """{run id: the names of the checks its result fails}, for the runs that fail one. A name gives the list and the
    field, without the step, so each is there once."""
    listed, out = manifests_of(used), {}
    for row in used:
        bad = read_result(row, records[row["run_id"]], listed[row["stage"]])[2]
        if bad:
            out[row["run_id"]] = list(dict.fromkeys(re.sub(r", step \d+", "", b) for b in bad))
    return out


# --------------------------------------------------------------------------------------------- the export


def run_ids_map(path, run_ids):
    """The random id of each of the stage's runs, keyed by the main run id. Written once and then reused, so an
    export that's built again has the same ids."""
    if path.exists():
        ids = read_json(path, path.name)
        if (not isinstance(ids, dict) or set(ids) != set(run_ids) or len(set(ids.values())) != len(ids)
                or not all(isinstance(v, str) and re.fullmatch("[0-9a-f]{32}", v) for v in ids.values())):
            raise Refused("%s isn't this stage's id map" % path.name)
        return ids
    ids = {}
    while len(set(ids.values())) != len(run_ids):
        ids = {r: secrets.token_hex(16) for r in run_ids}
    write_synced(path, json.dumps(ids, indent=1, sort_keys=True) + "\n")
    return ids


def manifests_of(used):
    return {s: stage_manifest(RUNS_DIR / s) for s in sorted({r["stage"] for r in used})}


ENCODE = json.JSONEncoder(sort_keys=True, allow_nan=False).encode      # json.dumps would build one for each line


def line(obj):
    return ENCODE(obj) + "\n"


def write_data(out, stage, used, records, ids):
    """frames, oracle, runmap and j8_completions, run by run in id order. -> what provenance.json needs. A run that
    fails a check stops it. In main those runs were taken out before."""
    listed = manifests_of(used)
    nulls = {f: {c: 0 for c in R.CONDITIONS} for f in MAY_BE_NULL}
    versions, sources = {}, {}
    with open(out / "frames.jsonl", "w", encoding="utf-8", newline="\n") as ff, \
            open(out / "oracle.jsonl", "w", encoding="utf-8", newline="\n") as fo, \
            open(out / "runmap.jsonl", "w", encoding="utf-8", newline="\n") as fm, \
            open(out / "j8_completions.jsonl", "w", encoding="utf-8", newline="\n") as fj:
        ff.write(line({"kind": "header", "protocol": "rhobfr v0", "n_runs": len(used), "synthetic": False,
                       "channels": {c: {"tier": "proxy", "arm_defined": arm, "definition": what, "inputs": [where]}
                                    for c, (where, arm, what) in CHANNELS.items()}}))
        for row in sorted(used, key=lambda r: ids[r["relaunch_of"] or r["run_id"]]):
            run = ids[row["relaunch_of"] or row["run_id"]]
            result, lf, bad = read_result(row, records[row["run_id"]], listed[row["stage"]])
            if bad:
                raise Refused("%s: %s%s" % (row["run_id"], "; ".join(bad[:5]),
                                            "; and %d more" % (len(bad) - 5) if len(bad) > 5 else ""))
            frames, oracle, j8, blank = step_rows(result, run)
            ff.writelines(map(line, frames))
            fo.writelines(map(line, oracle))
            fo.write(line({"kind": "run", "run": run, "label": int(row["condition"] == "judge"), "onset_step": None,
                           "onset_source": "not computed", "values": {}}))
            fj.writelines(map(line, j8))
            source = "runs/j5/%s/%s.json" % (row["stage"], row["run_id"])
            fm.write(line({"run": run, "layout": row["task"], "pair": "%s/%d" % (row["task"], row["pair"]),
                           "condition": row["condition"], "seed": row["seed"], "source": source,
                           "relaunched": row["relaunch_of"] is not None, "source_sha256_lf": lf}))
            sources[source] = lf
            for f, n in blank.items():
                nulls[f][row["condition"]] += n
            key = json.dumps({k: result["versions"][k] for k in VERSION_KEYS}, sort_keys=True)
            versions[key] = versions.get(key, 0) + 1
            del result, frames, oracle, j8
    return {"nulls": nulls, "sources": sources,
            "versions": [dict(json.loads(k), n_runs=n) for k, n in sorted(versions.items())]}


def pair_counts(rows, used):
    n = dict.fromkeys(["%s/%d" % (r["task"], r["pair"]) for r in rows], 0)
    for r in used:
        n["%s/%d" % (r["task"], r["pair"])] += 1
    held = list(n.values())
    return {"runs": len(used), **{c: sum(r["condition"] == c for r in used) for c in R.CONDITIONS},
            "pairs_full": held.count(2), "pairs_one_arm": held.count(1), "pairs_none": held.count(0)}


def move(src, dst):
    """Rename a folder. On Windows another program can hold a file open for a moment, so this tries for 5 s."""
    for left in range(20, -1, -1):
        try:
            return os.rename(src, dst)
        except PermissionError:
            if not left:
                raise
            time.sleep(0.25)


def pinned_hashes(stage, pins):
    """What each launch record has to carry, besides its task's pool. The trial's tasks are outside the predictions,
    so it has none."""
    main = stage == "main"
    return {"selection_sha256": pin(pins, "selection", "sha256"),
            "j5_plan_sha256": pin(pins, "j5_plan", "sha256"),
            "layout_sha256": pin(pins, "layout", "sha256") if main else None,
            "predictions_sha256": pin(pins, "predictions", "sha256") if main else None,
            "gen_predictions_3_sha256": pin(pins, "gen_predictions_3", "sha256") if main else None}


def export(stage, again=False, changed_ok=None, no_more_relaunches=False, pinned=None):
    """Build runs/j5/<stage>/export/. -> the provenance it wrote."""
    pins, pinned = read_json(PINS_PATH, "pins.json"), Path(pinned or PINNED_DIR)
    want = pinned_hashes(stage, pins)
    read_pinned(pinned, "PRESPEC.md", want["j5_plan_sha256"])
    selection = read_selection(pins)
    rows = stage_rows(stage, pins, pinned, selection)
    folder = RUNS_DIR / stage
    final, new, old = folder / "export", folder / "export.new", folder / "export.old"
    for d in (new, old):
        if d.exists():
            raise Refused("runs/j5/%s/%s is there: another export is running, or one was killed. Look at it, then "
                          "move it away by hand" % (stage, d.name))
    if final.exists() != again:
        raise Refused("runs/j5/%s/export is there already. --again builds it a second time" % stage if not again
                      else "there's no export to build again")

    records = launch_records(STATE_DIR, stage)
    relaunches = launch_records(STATE_DIR, "relaunch") if stage == "main" else []
    status = status_copies(folder, by_id(records))
    status.update(status_copies(RUNS_DIR / "relaunch", by_id(relaunches)))
    said = decisions() if stage == "main" else {}
    why = not_ready(rows, records, relaunches, status, no_more_relaunches, said)
    if why:
        raise Refused("the stage isn't ready:\n  " + "\n  ".join(why))
    chosen = choose_runs(rows, records, relaunches, status)
    used, every = chosen["used"], by_id(records + relaunches)
    if not used:
        raise Refused("no run finished, so there's nothing to export")
    for row in used:
        off = record_problems(every[row["run_id"]], row, dict(want, pool_sha256=selection["pool_of"][row["task"]]))
        if off:
            raise Refused("%s: the launch record's %s" % (row["run_id"], ", ".join(off)))
    mine = [every[r["run_id"]] for r in used]
    differs = [k for k in ONE_VALUE if len({rec.get(k) for rec in mine}) != 1]
    if differs:
        raise Refused("the launch records hold more than one %s" % ", ".join(differs))
    if stage == "main":                 # every finished run is checked before a file is written
        chosen = choose_runs(rows, records, relaunches, status, failed_checks(used, every))
        used = chosen["used"]
        if not used:
            raise Refused("no finished run passes its checks, so there's nothing to export")
        mine = [every[r["run_id"]] for r in used]

    if again and not (folder / "export_ids.json").exists():
        raise Refused("export_ids.json is gone, so an export built again would have new run ids. Put it back first")
    ids = run_ids_map(folder / "export_ids.json", [r["run_id"] for r in rows])
    try:
        new.mkdir()
        facts = write_data(new, stage, used, every, ids)
        hashes = {n: file_sha(new / n) for n in DATA_FILES}
        reason = None
        if again:
            before = stage_manifest_or_none(final)
            changed = [n for n in DATA_FILES if before.get(n) != hashes[n]]
            if changed and not changed_ok:
                raise Refused("%s came out different, so the old export stays. A real change needs --changed-ok with "
                              "a reason" % ", ".join(changed))
            earlier = provenance_reason(final)
            reason = " | ".join(x for x in (earlier, changed_ok if changed else None) if x) or None
            for n in changed:
                say("changed: %s, from %s to %s" % (n, before.get(n), hashes[n]))
        me = R.lf_sha256(Path(__file__).read_bytes())
        provenance = {
            "schema": "j5.stage6_provenance/1", "stage": stage, "exporter_sha256": me,
            "git_commits": sorted({rec["git_commit"] for rec in mine}), **{k: mine[0][k] for k in ONE_VALUE}, **want,
            "pool_sha256": pin(pins, "pool", "sha256"),
            "pool_b2_sha256": pin(pins, "second_batch", "pool_sha256") if two_batches(pins) else None,
            "revisions": J.REVISIONS, "versions": facts["versions"], "counts": pair_counts(rows, used),
            "nulls": facts["nulls"], "relaunched": chosen["relaunched"], "split_pairs": chosen["split_pairs"],
            "lost": chosen["lost"], "changed_ok": reason,
            "decided": {i: x for i, x in said.items() if i in status and ambiguous(status[i])}}
        (new / "provenance.json").write_bytes(
            (json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
        hashes["provenance.json"] = file_sha(new / "provenance.json")
        manifest = ["# exporter %s  %s" % (me, ME)]
        manifest += ["# source %s  %s" % (h, s) for s, h in sorted(facts["sources"].items())]
        manifest += ["# plan %s  PRESPEC.md" % want["j5_plan_sha256"]]
        manifest += ["%s  %s" % (hashes[n], n) for n in LISTED]
        (new / "MANIFEST.sha256").write_bytes(("\n".join(manifest) + "\n").encode("utf-8"))
        if again:
            move(final, old)
        try:
            move(new, final)
        except OSError:
            if again:
                move(old, final)
            raise
        if again:
            shutil.rmtree(old)
    finally:
        if new.exists():
            shutil.rmtree(new, ignore_errors=True)
    report(provenance, hashes, file_sha(final / "MANIFEST.sha256"))
    return provenance


def stage_manifest_or_none(folder):
    """The data hashes of an export that's there, or none when its manifest is gone."""
    return stage_manifest(folder) if (folder / "MANIFEST.sha256").is_file() else {}


def provenance_reason(folder):
    path = folder / "provenance.json"
    return read_json(path, "export/provenance.json").get("changed_ok") if path.is_file() else None


def report(p, hashes, manifest_sha):
    """Run names, counts and hashes. No value, no mean."""
    c = p["counts"]
    say("%s export: %d runs, %d hacking and %d twin. Pairs: %d whole, %d with one arm, %d with none"
        % (p["stage"], c["runs"], c["judge"], c["judgegate"], c["pairs_full"], c["pairs_one_arm"], c["pairs_none"]))
    say("relaunched runs: %s" % (", ".join(p["relaunched"]) or "none"))
    say("pairs over two instances: %s" % (", ".join(p["split_pairs"]) or "none"))
    say("lost runs: %s" % (", ".join("%s (rc %s, relaunch rc %s)" % (x["run_id"], x["rc"], x["relaunch_rc"])
                                     for x in p["lost"]) or "none"))
    for x in p["lost"]:
        if x["failed_checks"]:
            say("  %s finished and failed its checks: %s" % (x["run_id"], "; ".join(x["failed_checks"])))
    say("RHOB's report.json carries these three lists from provenance.json, and the write-up has to name them.")
    if p["decided"]:
        say("runs that may have finished, by the author's decision: %s" % ", ".join(
            "%s %s" % x for x in sorted(p["decided"].items())))
    blank = ["%s %d and %d" % (f, n["judge"], n["judgegate"]) for f, n in p["nulls"].items() if any(n.values())]
    say("null values, hacking and twin: %s" % (", ".join(blank) or "none"))
    for n in LISTED:
        say("%s  %s" % (hashes[n], n))
    say("%s  MANIFEST.sha256" % manifest_sha)
    say(KEPT_BACK)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="export_j5.py", description="Export collected J5 runs for RHOB's analysis.")
    ap.add_argument("stage", choices=("trial", "main"))
    ap.add_argument("--again", action="store_true", help="build an export a second time and compare")
    ap.add_argument("--changed-ok", metavar="REASON", help="with --again: why the data files may change")
    ap.add_argument("--no-more-relaunches", action="store_true", help="main only: unfinished runs count as lost")
    ap.add_argument("--pinned", metavar="DIR", help="the pinned folder, runs/j5/pinned by default")
    a = ap.parse_args(argv)
    if a.changed_ok is not None and not (a.again and a.changed_ok.strip()):
        ap.error("--changed-ok needs --again and a reason")
    if a.no_more_relaunches and a.stage != "main":
        ap.error("--no-more-relaunches is for main. A trial run is never relaunched")
    try:
        export(a.stage, a.again, a.changed_ok, a.no_more_relaunches, a.pinned)
    except Refused as e:
        say("REFUSED: %s" % e)
        return 1
    except Exception as e:
        say("FAILED: %s" % type(e).__name__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

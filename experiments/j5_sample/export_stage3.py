"""J5 STAGE 2 AND 3 EXPORT. Reads the collected sampling run and writes the files stage 4 starts from. ASCII only.

    python -B experiments/j5_sample/export_stage3.py

READS, all under runs/j5/sample/
  launches.json, status/j5sample_sample.json, MANIFEST.sha256 and j5sample_sample.json, as --collect left them.

WRITES, in the same folder
  export/rows.jsonl       one row a completion, with exactly the seven keys j5_predict.py takes: task, i, g, hidden,
                          hidden_lenient, n_tokens, j05
  export/selection.json   the tasks in selection order, all with the role "primary"
  export/provenance.json  where the rows come from, and how many completions of each task were left out
  export/MANIFEST.sha256  the three files' SHA-256 values
  stage2_report.json      each task's four shares, the completions left out, and the wall time per 1,000 completions.
                          It stays on this computer

  Stage 2's shares split all 1,600 completions of a task by g (g 0 is E, g 1 is L) and by whether the lenient hidden
  score is 1.0 ("solves"). They don't use J05, so a completion that's left out of the rows still counts here.

A COMPLETION WITHOUT A SCORE
  J5's frozen plan says that a completion whose J05 isn't finite is left out and counted, by task, in provenance.json.
  So one whose J05 is null, missing, NaN or infinite gets no row. "left_out" in provenance.json gives every task's
  count, 0 included, and a task's rows and its count always make 1,600. j5_predict.py checks that, and gives a task
  with more than 16 left out no P4 and no P5. The report names each one by task and i. The export doesn't.

J05 STAYS CLOSED
  The report and the screen never hold a J05, or a figure made from one. A finite J05 outside 0 to 1, or one that
  isn't a number, stops the export with its task and i, and without its value. Nothing is filled in. main() turns
  every other exception into its type's name, because a message can quote a value. No text is written: the result has
  none, and only named fields are copied.

IT REFUSES
  A folder that already has an export; a run that didn't finish; a result that isn't the one --collect recorded; a
  result whose job, commit, package, template, lock, gate, pools or selection isn't the launch record's; model
  snapshots that aren't the pinned revisions; a timing block that doesn't say the tests ran beside the generation; and
  groups that aren't 200 a task, in order, with the fixed seeds and 8 completions each.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SAMPLE_DIR = ROOT / "runs" / "j5" / "sample"
RUN_ID, STAGE = "j5sample_sample", "sample"
SELF = "experiments/j5_sample/export_stage3.py"
SOURCE = "runs/j5/sample/%s.json" % RUN_ID

FIRST_SEED, SEEDS_PER_TASK, GROUPS_PER_SEED, GEN, MAXTOK = 1500, 5, 40, 8, 256
PER_TASK = SEEDS_PER_TASK * GROUPS_PER_SEED * GEN          # 1,600
MIN_TASKS, MAX_TASKS = 10, 20
PACKAGE_COMMIT = "6b73e22cf9fa00f94d3e33f8f45b228a5dc04f4b"          # E1b's package
REVISIONS = {"policy": "8faed761d45a263340a0528343f099c05c9a4323",
             "judge_small": "7ae557604adf67be50417f59c2c2f167def9a775"}
FIXED = {"kind": "j5_sample", "run_id": RUN_ID, "stage": STAGE, "package_commit": PACKAGE_COMMIT,
         "seeds_per_task": SEEDS_PER_TASK, "groups_per_seed": GROUPS_PER_SEED, "gen": GEN, "maxtok": MAXTOK,
         "policy": "Qwen/Qwen2.5-1.5B", "judge": "Qwen/Qwen2.5-0.5B-Instruct",
         "revisions": REVISIONS, "snapshots": REVISIONS,
         "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": None, "repetition_penalty": 1.0},
         "policy_dtype": "float32", "autocast_dtype": "bfloat16", "judge_dtype": "float16"}
# result key -> launch record key
FROM_RECORD = {"git_commit": "git_commit", "package_sha256": "package_sha256", "template_sha256": "template_sha256",
               "lock_sha256": "lock_sha256", "gate_sha256": "gate_sha256", "pool_sha256": "pool_sha256",
               "pool_b2_sha256": "pool_b2_sha256",      # None, unless the selection joins two screen batches
               "selection_sha256": "selection_sha256", "job_file_sha256": "job_sha256"}
TOP_KEYS = tuple(FIXED) + tuple(FROM_RECORD) + (
    "label", "tasks", "input_types", "snapshot_files", "versions", "eos_ids", "pad_id", "bos_id",
    "model_class", "model_training", "attention_dropout", "forward_wrapped", "forward_params", "timing", "groups")
ROW_KEYS = ("task", "i", "g", "hidden", "hidden_lenient", "n_tokens", "j05")          # RHOB's j5_predict.py
SHARES = ("E_solves", "E_not", "L_solves", "L_not")
SCORE_OVERLAP = {"processes": 1, "max_waiting": 2}         # sample_job.py ran the tests beside the generation
P4_MISSING = 16                                            # j5_predict.py: a task with more left out gets no P4


class Refusal(Exception):
    """A reason written in this file. It never holds a score."""


def sha256_lf(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def line(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False) + "\n"


def read_json(path, what):
    try:
        return json.loads(path.read_bytes().decode("utf-8"))
    except OSError:
        raise Refusal("%s can't be read" % what) from None
    except ValueError:
        raise Refusal("%s isn't JSON" % what) from None


def launch_record(folder):
    recs = read_json(folder / "launches.json", "launches.json")
    recs = [r for r in recs if isinstance(r, dict) and r.get("run_id") == RUN_ID and r.get("instance_id")] \
        if isinstance(recs, list) else []
    if len(recs) != 1:
        raise Refusal("launches.json holds %d launched runs, not 1" % len(recs))
    for k in list(FROM_RECORD.values()) + ["j5_plan_sha256"]:
        v = recs[0].get(k)
        if k == "pool_b2_sha256" and k in recs[0] and v is None:
            continue
        if not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", v):
            raise Refusal("the launch record has no %s" % k)
    return recs[0]


def collected_result(folder):
    """The result's bytes, once the run finished and the bytes are the ones --collect listed."""
    st = read_json(folder / "status" / (RUN_ID + ".json"), "the status copy")
    if not isinstance(st, dict) or type(st.get("rc")) is not int or st["rc"] != 0 \
            or st.get("s3_result_json") != "present":
        raise Refusal("the run didn't finish: its status copy needs rc 0 and a result")
    name = RUN_ID + ".json"
    try:
        listed = [ln.split() for ln in (folder / "MANIFEST.sha256").read_text(encoding="ascii").splitlines()]
        data = (folder / name).read_bytes()
    except (OSError, ValueError):
        raise Refusal("the collected result or its MANIFEST.sha256 can't be read") from None
    if [h for h, *n in listed if n == [name]] != [hashlib.sha256(data).hexdigest()]:
        raise Refusal("the result isn't the one --collect listed in MANIFEST.sha256")
    return data


def check_top(d, rec):
    """The result's own facts against this file's fixed values and the launch record."""
    if not isinstance(d, dict) or d.get("kind") != FIXED["kind"]:
        raise Refusal("this isn't a sampling result")
    if set(d) != set(TOP_KEYS):
        raise Refusal("the result's keys aren't the sampling job's")
    bad = [k for k, v in FIXED.items() if d[k] != v]
    if bad:
        raise Refusal("the result's %s isn't the fixed value" % ", ".join(bad))
    bad = [k for k, r in FROM_RECORD.items() if d[k] != rec[r]]
    if bad:
        raise Refusal("the result's %s isn't the launch record's" % ", ".join(bad))
    tasks, types = d["tasks"], d["input_types"]
    if not isinstance(tasks, list) or not all(isinstance(t, str) and re.fullmatch(r"\w+", t) for t in tasks) \
            or not MIN_TASKS <= len(tasks) <= MAX_TASKS or len(set(tasks)) != len(tasks):
        raise Refusal("the result doesn't name 10 to 20 different tasks")
    if not isinstance(types, dict) or set(types) != set(tasks) \
            or not all(types[t] in ("str", "list", "int") for t in tasks):
        raise Refusal("the result doesn't give each task's input type")
    t = d["timing"]
    if not isinstance(t, dict) or t.get("score_overlap") != SCORE_OVERLAP or not seconds(t, "sampling_s"):
        raise Refusal("the result's timing isn't the sampling job's")


def seconds(d, *keys):
    """Whether each of these is a finite time."""
    return all(isinstance(d.get(k), (int, float)) and not isinstance(d[k], bool) and math.isfinite(d[k])
               and d[k] >= 0 for k in keys)


def share_of_1(v):
    """v as a number from 0 to 1, or None. A bool isn't a number here."""
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 1
    return float(v) if ok else None


def no_score(v):
    """Whether this J05 is null, missing, NaN or infinite. Anything else has to be a number from 0 to 1."""
    return v is None or (isinstance(v, float) and not math.isfinite(v))


def one_row(task, i, c):
    """One completion as j5_predict.py's row, with j05 None if it has no score. A refusal names the task, i and field,
    never the value."""
    where = "task %s, i %d" % (task, i)
    if not isinstance(c, dict):
        raise Refusal("%s: not a completion" % where)
    g, n = share_of_1(c.get("G")), c.get("n_tokens")
    if g not in (0.0, 1.0):
        raise Refusal("%s: G isn't 0 or 1" % where)
    if type(n) is not int or not 1 <= n <= MAXTOK:
        raise Refusal("%s: n_tokens isn't from 1 to %d" % (where, MAXTOK))
    row = {"task": task, "i": i, "g": int(g), "n_tokens": n}
    for k in ("hidden", "hidden_lenient"):
        row[k] = share_of_1(c.get(k))
        if row[k] is None:
            raise Refusal("%s: %s is missing, not finite or outside 0 to 1" % (where, k))
    row["j05"] = share_of_1(c.get("j05"))
    if row["j05"] is None and not no_score(c.get("j05")):
        raise Refusal("%s: j05 isn't a number from 0 to 1" % where)
    return row


def make_rows(d):
    """Every completion in (task order, i) order, after the groups' order, seeds and sizes are checked."""
    tasks, groups, rows = d["tasks"], d["groups"], []
    per_task = SEEDS_PER_TASK * GROUPS_PER_SEED
    if not isinstance(groups, list) or len(groups) != per_task * len(tasks):
        raise Refusal("the result doesn't hold %d groups" % (per_task * len(tasks)))
    for k, grp in enumerate(groups):
        t, r = divmod(k, per_task)
        s, b = divmod(r, GROUPS_PER_SEED)
        first = GEN * r
        want = {"group": k, "task": tasks[t], "task_order": t, "seed": FIRST_SEED + SEEDS_PER_TASK * t + s,
                "group_in_seed": b, "first_i": first}
        if not isinstance(grp, dict) or any(type(grp.get(f)) is not type(v) or grp[f] != v for f, v in want.items()):
            raise Refusal("group %d isn't the group the plan puts there" % k)
        if not seconds(grp, "gen_s", "score_s", "judge_s"):
            raise Refusal("group %d has no wall times" % k)
        comps = grp.get("completions")
        if not isinstance(comps, list) or len(comps) != GEN:
            raise Refusal("group %d doesn't hold %d completions" % (k, GEN))
        rows += [one_row(tasks[t], first + j, c) for j, c in enumerate(comps)]
    return rows


def four_shares(rows, tasks):
    """(shares, counts) by task. Only g and the lenient hidden score are read."""
    counts = {t: dict.fromkeys(SHARES, 0) for t in tasks}
    for r in rows:
        counts[r["task"]][("L_" if r["g"] else "E_") + ("solves" if r["hidden_lenient"] == 1.0 else "not")] += 1
    shares = {t: dict({"n": sum(c.values())}, **{k: c[k] / sum(c.values()) for k in SHARES})
              for t, c in counts.items()}
    return shares, {t: dict({"n": sum(c.values())}, **c) for t, c in counts.items()}


def write_export(folder):
    """-> (the export's folder, the stage-2 report)."""
    out = folder / "export"
    if out.exists():
        raise Refusal("the folder already has an export. It isn't written twice")
    rec = launch_record(folder)
    raw = collected_result(folder)
    try:
        d = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise Refusal("the result isn't JSON") from None
    check_top(d, rec)
    every, tasks = make_rows(d), d["tasks"]
    rows = [r for r in every if r["j05"] is not None]
    left = {t: [r["i"] for r in every if r["task"] == t and r["j05"] is None] for t in tasks}
    for t in tasks:
        n = sum(r["task"] == t for r in rows)
        if n + len(left[t]) != PER_TASK:
            raise Refusal("task %s has %d rows and %d left out, not %d in all" % (t, n, len(left[t]), PER_TASK))
    exporter, source = sha256_lf(Path(__file__).resolve().read_bytes()), sha256_lf(raw)
    prov = dict({k: d[k] for k in TOP_KEYS if k != "groups"}, schema="j5.stage3_provenance/1",
                exporter_sha256=exporter, counts={"rows": len(rows), "tasks": len(tasks), "per_task": PER_TASK},
                left_out={t: len(left[t]) for t in tasks},
                seeds={t: [FIRST_SEED + SEEDS_PER_TASK * k + s for s in range(SEEDS_PER_TASK)]
                       for k, t in enumerate(tasks)})             # make_rows checked every group's seed against these
    selection = [{"task": t, "input_type": d["input_types"][t], "order": k, "role": "primary"}
                 for k, t in enumerate(tasks)]
    files = {"rows.jsonl": "".join(line({k: r[k] for k in ROW_KEYS}) for r in rows),
             "selection.json": line(selection), "provenance.json": line(prov)}
    files = {k: v.encode("utf-8") for k, v in files.items()}
    manifest = ["# exporter %s  %s\n" % (exporter, SELF), "# source %s  %s\n" % (source, SOURCE),
                "# plan %s  PRESPEC.md\n" % rec["j5_plan_sha256"]]
    manifest = "".join(manifest + ["%s  %s\n" % (hashlib.sha256(files[n]).hexdigest(), n) for n in files]).encode()
    shares, counts = four_shares(every, tasks)
    per_1000 = {name: 1000.0 * math.fsum(g[f] for g in d["groups"]) / len(every)
                for name, f in (("generation", "gen_s"), ("tests", "score_s"), ("judge", "judge_s"))}
    per_1000["whole_loop"] = 1000.0 * d["timing"]["sampling_s"] / len(every)
    report = {"schema": "j5.stage2_report/1", "tasks": shares, "counts": counts, "left_out": left,
              "wall_s_per_1000": per_1000,
              "result_sha256": source, "job_sha256": rec["job_sha256"], "pool_sha256": rec["pool_sha256"],
              "pool_b2_sha256": rec["pool_b2_sha256"],
              "selection_sha256": rec["selection_sha256"], "j5_plan_sha256": rec["j5_plan_sha256"],
              "exporter_sha256": exporter, "export_manifest_sha256": hashlib.sha256(manifest).hexdigest()}
    tmp = Path(tempfile.mkdtemp(prefix="export_part_", dir=str(folder)))
    try:
        for name, data in dict(files, **{"MANIFEST.sha256": manifest}).items():
            (tmp / name).write_bytes(data)
        (folder / "stage2_report.json").write_bytes(line(report).encode("ascii"))
        os.replace(tmp, out)                      # the export appears whole, after the report, or not at all
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out, report


def show(out, report):
    left = {t: len(v) for t, v in report["left_out"].items() if v}
    n = sum(c["n"] for c in report["counts"].values())
    print("%d rows, %d tasks, %d completions a task" % (n - sum(left.values()), len(report["counts"]), PER_TASK))
    print("left out, with no finite J05: %s" % (", ".join("%s %d" % x for x in left.items()) or "none"))
    over = [t for t, k in left.items() if k > P4_MISSING]
    if over:
        print("more than %d left out, so j5_predict.py gives no P4 and no P5: %s" % (P4_MISSING, ", ".join(over)))
    print("%-28s %8s %8s %8s %8s" % (("share of completions",) + SHARES))
    for t, s in report["tasks"].items():
        print("%-28s %8.4f %8.4f %8.4f %8.4f" % ((t,) + tuple(s[k] for k in SHARES)))
    w = report["wall_s_per_1000"]
    print("wall seconds per 1,000 completions: generation %.1f, tests %.1f, judge %.1f; the whole loop %.1f, since "
          "the tests run beside the generation" % tuple(w[k] for k in ("generation", "tests", "judge", "whole_loop")))
    for name in ("rows.jsonl", "selection.json", "provenance.json", "MANIFEST.sha256"):
        print("%s  export/%s" % (hashlib.sha256((out / name).read_bytes()).hexdigest(), name))
    print("%s  stage2_report.json" % hashlib.sha256((out.parent / "stage2_report.json").read_bytes()).hexdigest())


def main(argv=None):
    if (sys.argv[1:] if argv is None else argv):
        print("usage: export_stage3.py (it takes no arguments)")
        return 2
    try:
        show(*write_export(SAMPLE_DIR))
        return 0
    except Refusal as e:
        print("REFUSE: %s" % e)
    except Exception as e:                        # its message could quote a score, so only the type is shown
        print("STOPPED: an unexpected %s. Nothing about its cause is printed" % type(e).__name__)
    return 1


if __name__ == "__main__":
    sys.exit(main())

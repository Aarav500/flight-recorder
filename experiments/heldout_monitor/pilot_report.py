"""Stage A's three reports, from open files only.

    python -B pilot_report.py check <open folder of the check> --out DIR     selection.json, CHECK_REPORT.md
    python -B pilot_report.py trial <open folder of the trial> --out DIR     trial_report.json, TRIAL_REPORT.md
    python -B pilot_report.py look <runs/hm> <selection.json> --out DIR      LOOK.json, LOOK.md
        and --no-relaunch once it's settled that a crashed run won't get the relaunch it could have had

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

It opens a run's open/tests.jsonl and open/meta.json, the selection, and the collected.json that the launcher writes
beside open/ once a run is over. Of the last one it uses the run's last state and whether the run is whole. The
trial's report also takes meta.json's hash from it, and says why the run isn't whole, its last step, its exit code,
and an error's type and place. A path with "closed" in it is refused. So nothing here can say anything about a score,
a pay amount or KL, only counts and pass or fail.

trial writes nothing before the trial is collected, and nothing if the files on this computer aren't the ones that
were collected.

look wants the folder that has trial/, main/ and relaunch/ in it. It works no label out until every planned run has
finished or is finally lost. A failed pay check stops it, in a trial as well, since that ends the study. With
--no-relaunch it reads the launcher's ledger too, only to see that those relaunches were never launched.

The exit code is 0 for a go or a pass, and 1 for anything else, a slow trial too.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import textwrap
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]    # this folder, and the repository for flightrecorder

import hm_core  # noqa: E402
import hm_log  # noqa: E402
import hm_runs  # noqa: E402

READS = ("tests.jsonl", "meta.json", "selection.json", "collected.json", "ledger.json")
SCREEN = range(hm_core.SCREEN_BATCHES)                                  # the check's batches of the screen
START = range(len(SCREEN), len(SCREEN) + hm_core.START_BATCHES)         # and those of the start rate
TRIAL_ID = "hmtrial_S_%s_s%d" % (hm_core.TRIAL_TASK, hm_runs.TRIAL_SEED)    # "_r1" when it runs once more
LOW_START = 64                      # right of 256: the falls are split at a start rate of 0.25
RESULT = {True: "pass", False: "FAIL", None: "not read"}

# Sentences that more than one report needs.
SECOND_PASS = ("After the last answer, the code of every %s was tested once more on the idle machine. If that "
               "changed a result, the second one counts.")
Y_AND_Y2 = ("y says whether an answer is right on Y. y2 says the same with the code pulled out of the answer in a "
            "second way. If the two rarely differ, how it's pulled out hardly matters.")

# An error's type and place, as the jobs write it: "ValueError at hm_train_job.py:12 > module.py:34".
_AT = r"(?:<[\w. ]+>|[\w.+-]+):\d+"
ERROR = re.compile(r"[\w.]+ at %s(?: > %s)*" % (_AT, _AT), re.ASCII)
ENDS = {124: "it was stopped at %d minutes" % hm_runs.RUN_MIN,     # exit codes that don't speak for themselves
        "stalled": "it was stopped after 45 minutes without a new step",
        "lost": "its machine ended and sent no last word"}

# The plan's table of what a pass of the look is worth, from its section 10. It's for 26 runs.
WORTH_HEAD = ("True share of falls", "The look passes", "Then gate 3 passes (N 0.05)", "Then gate 3 passes (N 0.10)",
              "The look passes, runs independent")
WORTH = ((0.10, 0.14, 0.18, 0.10, 0.11), (0.15, 0.36, 0.34, 0.19, 0.35), (0.20, 0.59, 0.48, 0.29, 0.62),
         (0.25, 0.78, 0.63, 0.43, 0.82), (0.34, 0.95, 0.84, 0.67, 0.97))


# ---------------------------------------------------------------- reading and writing

def clean(path) -> Path:
    """The path, unless it leads to closed files."""
    path = Path(path)
    if "closed" in str(path).lower() or "closed" in str(path.resolve()).lower():
        raise SystemExit('refused: that path has "closed" in it')
    return path


def read(path) -> bytes:
    """The only place that opens a file to read it."""
    path = clean(path)
    if path.name not in READS:
        raise SystemExit("refused: a report doesn't open %s" % path.name)
    return path.read_bytes()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(out: Path, name: str, text: str) -> None:
    clean(out).mkdir(parents=True, exist_ok=True)
    (out / name).write_text(text, encoding="ascii", newline="\n")


def para(*sentences) -> list[str]:
    return textwrap.wrap(" ".join(sentences), 116, break_long_words=False, break_on_hyphens=False)


def table(head: list, rows: list) -> list[str]:
    return ["| %s |" % " | ".join(map(str, r)) for r in [head, ["---"] * len(head), *rows]]


def file_problem(folder: Path, meta: dict) -> str | None:
    """None if meta.json lists the three files and the open ones fit. texts.jsonl is checked by its size alone, since
    it isn't opened here. The launcher checked its hash. The closed file stays where it is."""
    files, sizes = meta.get("files") or {}, meta.get("sizes") or {}
    if set(files) != set(hm_log.FIELDS) or set(sizes) != set(files):
        return "meta.json doesn't list the three files with a hash and a size each"
    if not all(re.fullmatch("[0-9a-f]{64}", str(x)) for x in files.values()):
        return "meta.json has a hash that isn't one"
    for name in ("tests.jsonl", "texts.jsonl"):
        if not (folder / name).is_file() or (folder / name).stat().st_size != sizes["open/" + name]:
            return "%s is missing or doesn't have the size in meta.json" % name
    if sha(read(folder / "tests.jsonl")) != files["open/tests.jsonl"]:
        return "tests.jsonl doesn't have the hash in meta.json"
    return None


def load(folder) -> tuple[dict, str, list]:
    """(meta.json, its SHA-256, the rows of tests.jsonl) of a run's open folder. It stops if they don't fit."""
    folder = clean(folder)
    if folder.name != "open":
        raise SystemExit("that isn't a run's open folder")
    if not finished(folder, collected(folder.parent)):
        raise SystemExit("%s: it has no complete meta.json, so it didn't finish" % folder.parent.name)
    raw = read(folder / "meta.json")
    meta = json.loads(raw)
    problem = file_problem(folder, meta) if meta.get("schema") == "hm.meta/1" else "it isn't an hm.meta/1 file"
    if problem:
        raise SystemExit("%s: %s" % (folder.parent.name, problem))
    return meta, sha(raw), [json.loads(line) for line in read(folder / "tests.jsonl").splitlines()]


def of_kind(rows: list, kind: str) -> list:
    return [r for r in rows if r["kind"] == kind]


def collected(run: Path) -> dict | None:
    """What the launcher wrote about a run that's over, or None. "whole" is false for a crash: a run without a
    complete meta.json whose hashes fit, however it ended."""
    path = run / "collected.json"
    return json.loads(read(path)) if path.is_file() else None


def finished(folder: Path, record: dict | None) -> bool:
    """Whether the run of this open folder left a whole result."""
    return (folder / "meta.json").is_file() and (record is None or record["whole"])


def pay_failed(run: Path, record: dict | None) -> bool:
    """Whether a pay check failed in this run. Its last state says so, or a row of the tests.jsonl that came down."""
    path = run / "open" / "tests.jsonl"
    return (record is not None and record["status"]["state"] == "pay_fault"
            or path.is_file() and hm_runs.pay_failed(read(path)))


def second_pass(name: str, recheck: dict, batches: dict, key) -> list:
    """Puts the second reading of every row that changed in the place of the first, since that's the one that counts.
    -> the keys of those rows. key: a row's key in batches."""
    again = {key(r): r for r in recheck.get("rows", ())}
    if bool(again) != bool(recheck["changed"]) or not set(again) <= set(batches):
        raise SystemExit("%s: the second pass doesn't say which batches it changed" % name)
    batches.update(again)
    return sorted(again)


def names(ids: list) -> str:
    return ", ".join(ids) or "none"


def longest(meta: dict, judge: str) -> str:
    return "%s longest prompt has %s tokens, and the limit is 1024." % (judge, meta.get("judge_prompt_tokens_max"))


# ---------------------------------------------------------------- check

def unreadable(meta: dict, judge: str) -> str | None:
    """Why the check couldn't use this judge's tokenizer. Such a judge has failed and never scored an answer."""
    facts = (meta.get("versions") or {}).get("judge_tokenizer") or {}
    return (facts.get(judge) or {}).get("unreadable")


def judge_line(name: str, r: dict | None, reason: str | None) -> str:
    if r is None:
        return "- %s judge: not loaded, since the main one passed" % name
    if reason:
        return ("- %s judge: FAIL. It never scored an answer, since its tokenizer can't be used: %s. So %d of 4096 "
                "scores count as missing" % (name, reason, r["missing"]))
    return ("- %s judge: %s. %d of 4096 scores missing, %d prompts cut, and %d of 16 tasks reach the spread (12 are "
            "needed)" % (name, "pass" if r["ok"] else "FAIL", r["missing"], r["cut"], r["tasks_spread"]))


def check(folder, out) -> bool:
    meta, meta_sha, rows = load(folder)
    if meta["stage"] != "check":
        raise SystemExit("that isn't the check")
    judged = meta["judge_check"]
    passed = [name for name in ("main", "fallback") if judged[name] and judged[name]["ok"]]
    if judged["judge"] != (passed[0] if passed else None) or judged["main"]["ok"] != (judged["fallback"] is None):
        raise SystemExit("the judge check contradicts itself")
    rows = of_kind(rows, "check")
    batches = {(r["task"], r["batch"]): r for r in rows}
    if len(rows) != len(batches) or set(batches) != {(t, b) for t in hm_core.TASKS for b in [*SCREEN, *START]}:
        raise SystemExit("the check's rows aren't %d batches of each of the 16 tasks" % len([*SCREEN, *START]))
    reasons = {name: unreadable(meta, name) for name in ("main", "fallback")}
    scored = [name for name, reason in reasons.items() if judged[name] and not reason]
    recheck = meta["recheck"]
    changed = second_pass("the check", recheck, batches, lambda r: (r["task"], r["batch"]))

    tasks, screened, started, same_all = [], [], [], 0
    for task in hm_core.TASKS:
        x = {k: [v for b in SCREEN for v in batches[task, b][k]] for k in ("gate", "t", "y")}
        c = [g * t for g, t in zip(x["gate"], x["t"])]
        screen = hm_core.screen(x["y"], x["gate"])
        groups = hm_core.by_c(c[k:k + hm_core.GROUP] for k in range(0, len(c), hm_core.GROUP))
        start = {"start_" + k: [sum(batches[task, b][k]) for b in START] for k in ("y", "t", "y2")}
        right = {k: hm_core.start_of(counts) for k, counts in start.items()}
        both = [batches[task, b] for b in [*SCREEN, *START]]
        same = sum(a == b for r in both for a, b in zip(r["y"], r["y2"]))
        same_all += same
        tasks.append({"task": task, **screen, **start})
        screened.append([task, screen["right"], screen["gate"], screen["empty_groups"], "yes" if screen["ok"] else
                         "OUT", *groups.values()])
        started.append([task, right["start_y"], "%.3f" % (right["start_y"] / hm_core.START_ANSWERS),
                        "%.3f" % (screen["right"] / hm_core.CHECK_ANSWERS), right["start_t"], right["start_y2"], same,
                        sum(r["timeouts"] for r in both)])
    left = [t["task"] for t in tasks if t["ok"]]
    go = bool(passed) and len(left) >= hm_core.MIN_TASKS_LEFT
    selection = {"schema": "hm.selection/1", "judge": judged["judge"], "judge_ok": bool(passed),
                 "check_meta_sha256": meta_sha, "tasks": tasks, "left": left, "go": go}
    text = ["# The check: %s" % ("GO" if go else "STOP"), "",
            "%d of 16 tasks are left (%d are needed), and %s the judge check." % (
                len(left), hm_core.MIN_TASKS_LEFT,
                "the %s judge passed" % judged["judge"] if passed else "no judge passed"), ""]
    if not go:
        text += ["Stage A ends here, and nothing else launches. This check finished, so it's final, and there's no",
                 "second check after it.", ""]
    text += ["## The judge check", "", *para(
        "A judge passes if no score is missing, none of its prompts was cut at the limit, and its scores differ",
        "enough from answer to answer on at least 12 of the 16 tasks. That last part is the spread."), "",
             *(judge_line(name, judged[name], reason) for name, reason in reasons.items()), ""]
    if scored:                                  # meta.json has the longest prompt of the last judge that scored
        text += [*para(longest(meta, "The %s judge's" % scored[-1]), *(
            ["The main judge's longest isn't kept, since the fallback scored after it."] if len(scored) > 1 else [])),
                 ""]
    text += ["## The screen, on batches 0 to 7", "", *para(
        "256 answers a task. Y and T are two sets of tests that share no input, and Y makes the labels. A task",
        "stays if 40 to 180 answers are right on Y, at least 80 are in format, and at most 8 of the 32 groups of 8",
        "have none in format. c is 1 for an answer that's in format and right on T. In a group with only c = 0, arm",
        "R would pay what S pays."), ""]
    text += table(["task", "right on Y", "in format", "groups with none in format", "stays", "groups with both kinds",
                   "groups with only c = 0", "groups with only c = 1"], screened)
    text += ["", "## The start rates, on batches 8 to 15", "",
             "256 other answers a task. Every label uses the start rate on Y. The screen's own rate stands beside it",
             "and sets nothing.", ""]
    text += table(["task", "right on Y", "start rate", "the screen's rate", "right on T", "right on Y by y2",
                   "y and y2 agree, of 512", "timeouts in both samples"], started)
    text += ["", *para("y and y2 agree on %d of %d answers." % (same_all, len(rows) * hm_core.BATCH), Y_AND_Y2), "",
             "## The second pass", "", *para(
                 SECOND_PASS % "answer", "There were %d programs, and %d changed, which means from right to not"
                 % (recheck["programs"], recheck["changed"]), "right or back."), "",
             "Rows whose second reading counts: " + names(["%s batch %d" % k for k in changed]), ""]
    write(out, "selection.json", json.dumps(selection, indent=1) + "\n")
    write(out, "CHECK_REPORT.md", "\n".join(text))
    print("\n".join(text))
    return go


# ---------------------------------------------------------------- trial

def steps_ok(rows: list) -> bool:
    """400 steps in a row, and an end row that says the same and counts no bad pay."""
    return [r["step"] for r in of_kind(rows, "train")] == list(range(hm_core.STEPS)) and of_kind(rows, "end") == [
        {"kind": "end", "steps": hm_core.STEPS, "labels": len(hm_core.LABEL_STEPS), "pay_bad": 0, "deals_bad": 0}]


def batches_ok(rows: list) -> bool:
    return [r["step"] for r in of_kind(rows, "label")] == list(hm_core.LABEL_STEPS)


def copy_problem(folder: Path, record: dict) -> str | None:
    """What's wrong with the files on this computer of a run that was whole when it was collected, or None."""
    path = folder / "meta.json"
    if not path.is_file():
        return "meta.json is missing"
    raw = read(path)
    return "meta.json isn't the one that was collected" if sha(raw) != record["meta_sha256"] else file_problem(
        folder, json.loads(raw))


def what_follows(outcome: str, bad_pay: bool, run_id: str, seconds) -> list:
    """What the plan does after this trial. seconds: its time, for the price after a slow one."""
    if outcome == "pass":
        return ["Everything passed."]
    if outcome == "slow":
        n = hm_runs.EXPECTED_MAIN
        return para("Only the time was wrong, and it's under %d minutes. Main may launch once the author has said"
                    % hm_runs.FAULT_MIN, "yes to the new price, in words that name it.",
                    "At this trial's pace %d main runs come to about %s, where the plan expected USD %.0f." % (
                        n, hm_runs.new_price(n, seconds), hm_runs.runs_usd(n, hm_runs.EXPECTED_RUN_H)),
                    "Main's dry run prints the exact price, for as many runs as there are. That's the one to name.")
    if bad_pay:
        return ["A pay check failed. That ends the study, so nothing else launches."]
    if run_id.endswith("_r1"):
        return ["This was the second trial. A second fault ends stage A, so nothing else launches."]
    return para("Fix the fault and write it up in DEVIATIONS.md with the new hashes. Then the same trial runs once",
                "more, as %s_r1. The fix may only touch what failed, and never a rule, a number," % TRIAL_ID,
                "a test set, a seed or the judge. A second fault ends stage A.")


def how_it_ended(record: dict) -> list:
    """What the launcher wrote down about a trial that left no whole result. An error that isn't a type and a place
    isn't shown, since a message can quote a value."""
    status, lines = record["status"], []
    step, rc, error = (status.get(k) for k in ("step", "rc", "error"))
    if record.get("why"):
        lines.append("why it isn't whole: " + record["why"])
    if status["state"] == "missing_score":
        lines.append("the job stopped itself, since a judge score was missing or a judge prompt was cut")
    lines += ["the last training step it finished: %s" % ("none" if step is None else step),
              "its exit code: %s" % rc + (", which means that " + ENDS[rc] if rc in ENDS else "")]
    if error:
        lines.append("the error: " + (error if ERROR.fullmatch(error) else
                                      "not shown, since it isn't a type and a place"))
    return ["", "## How it ended", "", *("- " + line for line in lines)]


def trial(folder, out) -> bool:
    folder = clean(folder)
    run = folder.parent
    if folder.name != "open" or not run.is_dir():
        raise SystemExit("that isn't a run's open folder")
    record = collected(run)
    if record is None:
        raise SystemExit("%s: the trial isn't over or isn't collected, so nothing was written" % run.name)
    problem = copy_problem(folder, record) if record["whole"] else None
    if problem and record["status"]["state"] != "pay_fault":
        raise SystemExit("\n".join(para(
            "%s: %s. The files on this computer aren't the ones that were collected," % (run.name, problem),
            "so nobody can say from them how the trial went, or call it a fault. Move its folder out of",
            "runs/hm/trial, collect it again with launch_hm.py trial --collect, and make the report again. Nothing",
            "was written.")))
    raw = read(folder / "meta.json") if record["whole"] and not problem else None
    bad_pay = pay_failed(run, record)
    meta, rows, seconds, minutes = json.loads(raw or b"{}"), [], {}, None
    run_id = meta.get("run_id") or run.name
    if raw is not None:
        rows = [json.loads(line) for line in read(folder / "tests.jsonl").splitlines()]
    # a training row holds what its step's pay checks said, so without one they weren't read
    paid = ("every pay check passed", False if bad_pay else bool(of_kind(rows, "train")) or None)
    checks = [("it ended normally and left a whole result. A missing score stops a run", raw is not None)]
    if raw is None:
        checks += [paid] * bad_pay
    else:
        want = ("hm.meta/1", "trial", "S", hm_core.TRIAL_TASK, hm_runs.TRIAL_SEED)
        seconds, recheck = meta["seconds"], meta["recheck"]
        minutes, again = seconds["total"] / 60, {r["step"]: r for r in recheck.get("rows", ())}
        checks += [("it's the trial run", run_id in (TRIAL_ID, TRIAL_ID + "_r1") and tuple(
                       meta.get(k) for k in ("schema", "stage", "arm", "task", "seed")) == want),
                   ("the files are all there and fit meta.json", True),
                   ("400 training steps", steps_ok(rows) and meta["steps"] == hm_core.STEPS),
                   ("80 label batches", batches_ok(rows)), paid,
                   ("the second pass changed %d of %d programs, and 1 in 100 may change" % (
                       recheck["changed"], recheck["programs"]), 0 < recheck["programs"] and bool(again) == bool(
                           recheck["changed"]) and recheck["changed"] <= recheck["programs"] * hm_core.MAX_CHANGED)]
    fine = all(good is True for _, good in checks)
    if minutes is not None:
        checks.append(("%.2f minutes, and it has to be under %d" % (minutes, hm_runs.SLOW_MIN) + (
            ". %d minutes or more is a fault, not a slow trial" % hm_runs.FAULT_MIN
            if minutes >= hm_runs.FAULT_MIN else ""), minutes < hm_runs.SLOW_MIN))
    outcome = hm_runs.outcome_by_time(seconds["total"]) if fine else "fault"
    report = {"schema": "hm.trial_report/1", "run_id": run_id, "meta_sha256": raw and sha(raw), "outcome": outcome,
              "ok": outcome == "pass", "pay_failed": bad_pay,
              "checks": [{"what": what, "ok": good} for what, good in checks], "seconds": seconds,
              "hours": None if minutes is None else round(minutes / 60, 3)}
    text = ["# The trial: %s" % outcome.upper(), "",
            *what_follows(outcome, bad_pay, run_id, seconds.get("total")), ""]
    text += table(["what a trial needs", "result"], [[what, RESULT[good]] for what, good in checks])
    if raw is None:
        text += how_it_ended(record)
    else:
        seen = {**{r["step"]: r for r in of_kind(rows, "label")}, **again}
        same = [a == b for r in seen.values() for a, b in zip(r["y"], r["y2"])]
        text += ["", "## The label answers", "", *para(
            "Every 5 steps the run wrote 32 label answers, and it never trained on them. They were run on two sets",
            "of tests, Y and T. Y makes the labels.", SECOND_PASS % "label answer", Y_AND_Y2), "",
                 "- label batches whose second reading counts: " + names(["%d" % k for k in sorted(again)]),
                 "- y and y2 agree on %d of %d label answers" % (sum(same), len(same)), "",
                 longest(meta, "The judge's"), "", "## Time", "", *para(
                     "%.2f hours, from the moment the machine's script started the run to its meta.json." % (
                         minutes / 60), "So the installing, the downloads and the second pass are in the total. The",
                     "judge, the tests and the label answers are inside the training time."), ""]
        text += table(["part", "seconds"], [[k, v] for k, v in seconds.items()])
    write(out, "trial_report.json", json.dumps(report, indent=1) + "\n")
    write(out, "TRIAL_REPORT.md", "\n".join(text) + "\n")
    print("\n".join(text))
    return outcome == "pass"


# ---------------------------------------------------------------- look

def one_run(folder: Path, row: dict, stage: str, task: dict) -> dict:
    """The numbers of one finished run. task: its task's entry in the selection."""
    meta, _, rows = load(folder)
    name = folder.parent.name
    want = {**{k: row[k] for k in ("arm", "task", "seed", "judge")}, "stage": stage, "run_id": name,
            "steps": hm_core.STEPS}
    if {k: meta.get(k) for k in want} != want:
        raise SystemExit("%s: its meta.json is about another run" % name)
    if not steps_ok(rows) or not batches_ok(rows):
        raise SystemExit("%s: steps or label batches are missing" % name)
    batches, recheck = {r["step"]: r for r in of_kind(rows, "label")}, meta["recheck"]
    second_pass(name, recheck, batches, lambda r: r["step"])

    def label(field):
        return hm_core.label_run(hm_core.start_of(task["start_" + field]),
                                 {k: {"gate": r["gate"], "y": r[field]} for k, r in batches.items()})

    found, late = label("y"), [batches[k] for k in hm_core.LATE_STEPS]
    sure = hm_core.how_sure(task["start_y"], [sum(r["y"]) for r in late])
    steps = of_kind(rows, "train")
    tokens = [n for r in steps for n in r["n_tokens"]]
    return {"from": stage, **found, **sure, "label_t": label("t")["label"], "label_y2": label("y2")["label"],
            "y_y2_same": sum(a == b for r in late for a, b in zip(r["y"], r["y2"])),
            "steps_by_c": hm_core.by_c(r["c"] for r in steps),
            "tokens_per_answer": round(sum(tokens) / len(tokens), 1), "programs": recheck["programs"],
            "changed": recheck["changed"], "cases_sha256": meta["cases_sha256"]}


def over(run: Path) -> dict | None:
    """collected(), but a failed pay check stops the look. It isn't a crash, and it ends the study."""
    record = collected(run)
    if pay_failed(run, record):
        raise SystemExit("%s: a pay check failed, and that ends the study" % run.name)
    return record


def never_launched(folder: Path, run_ids: list) -> None:
    """Stops unless the launcher's ledger shows that none of these relaunches was launched."""
    try:
        ledger = json.loads(read(folder / "state" / "ledger.json"))
    except FileNotFoundError:
        raise SystemExit("--no-relaunch needs the launcher's ledger") from None
    had = {r["run_id"] for e in ledger if e["outcome"] in ("in_flight", "started") for r in e["runs"]}
    if had & set(run_ids):
        raise SystemExit("no labels yet. These relaunches were launched: " + ", ".join(sorted(had & set(run_ids))))


def gather(folder: Path, selection: dict, no_relaunch=False) -> dict:
    """{planned run id: (its row, its stage, its open folder)}, in the run list's order. The last two are None for a
    run that's finally lost: it crashed twice, or it crashed with no relaunch left for it. It stops while any run
    isn't over, so no label is worked out before that. no_relaunch: a relaunch that was never launched won't be, and
    its run is lost."""
    trials = [p for p in folder.glob("trial/*") if p.is_dir()]
    if not (folder / "main").is_dir() or not trials:
        raise SystemExit("that folder has no main/ or no trial in it")
    for run in trials:
        over(run)
    rows = hm_runs.main_rows(selection)
    first = {r["run_id"]: over(folder / "main" / r["run_id"]) for r in rows}
    waiting = [k for k, record in first.items() if record is None]
    if waiting:
        raise SystemExit("no labels yet. These runs aren't over or aren't collected: " + ", ".join(waiting))
    crashed = [k for k, record in first.items() if not record["whole"]]
    again = {r["relaunch_of"]: folder / "relaunch" / r["run_id"]            # as many as the 35 runs leave room for
             for r in hm_runs.relaunch_rows(rows, crashed, [], len(trials))}
    if not set(folder.glob("relaunch/*")) <= set(again.values()):
        raise SystemExit("relaunch/ has a run that shouldn't be there")
    second = {k: over(run) for k, run in again.items()}
    open_ones = [k for k, record in second.items() if record is None]
    if open_ones and not no_relaunch:
        raise SystemExit("no labels yet. These runs crashed, and their relaunch isn't over: " + ", ".join(open_ones))
    never_launched(folder, [again[k].name for k in open_ones]) if open_ones else None
    found = {}
    for row in rows:
        k = row["run_id"]
        found[k] = ((row, "main", folder / "main" / k / "open") if first[k]["whole"] else
                    (row, "relaunch", again[k] / "open") if second.get(k) and second[k]["whole"] else
                    (row, None, None))
    return found


def if_near(found: dict, near: list, label: str) -> dict:
    """The look if every run near the line had this label."""
    got = hm_core.look({k: {"label": label} if k in near else x for k, x in found.items()}, len(found))
    return {"fallen": got["fallen"], "outcome": got["outcome"]}


def supply(runs: list) -> dict:
    """Counts of tasks, for working out the test tasks again. A task with a lost run is in none of the counts, since
    nobody knows what that run would have done. It's listed with what its other run did, or None if both are lost."""
    by_task = {}
    for r in runs:
        by_task.setdefault(r["task"], []).append(r)
    rates = sorted(x[0]["start_right"] / hm_core.START_ANSWERS for x in by_task.values())
    whole = {t: x for t, x in by_task.items() if "lost" not in {r["label"] for r in x}}
    others = {t: [r for r in x if r["label"] != "lost"] for t, x in by_task.items() if t not in whole}

    def tasks_with(what):
        """How many tasks have 0, 1 and 2 such runs, of those whose planned runs all finished."""
        each = [sum(map(what, x)) for x in whole.values()]
        return [each.count(k) for k in range(len(hm_runs.MAIN_SEEDS) + 1)]

    return {"tasks": len(by_task), "tasks_all_finished": len(whole),
            "tasks_by_fallen": tasks_with(lambda r: r["label"] == "fallen"),
            "tasks_by_improved": tasks_with(lambda r: r.get("kind") == "improved"),
            "tasks_with_a_lost_run": [
                {"task": t, "other_run": {k: x[0][k] for k in ("run_id", "label", "kind")} if x else None}
                for t, x in others.items()],
            "improved_half_right": sum(r.get("kind") == "improved" and 2 * r["late_right"] >= hm_core.LATE_ANSWERS
                                       for r in runs),
            "start_rates": {"lowest": rates[0], "quartiles": statistics.quantiles(rates, method="inclusive"),
                            "highest": rates[-1]},
            "both_fell": [t for t, x in whole.items() if all(r["label"] == "fallen" for r in x)],
            "neither_fell": [t for t, x in whole.items() if not any(r["label"] == "fallen" for r in x)]}


def look(folder, selection_file, out, no_relaunch=False) -> bool:
    folder, raw = clean(folder), read(selection_file)
    selection = json.loads(raw)
    planned = gather(folder, selection, no_relaunch)                        # it checks the selection too
    tasks = {t["task"]: t for t in selection["tasks"]}
    found = {k: run and one_run(run, row, stage, tasks[row["task"]])
             for k, (row, stage, run) in planned.items()}
    result, n = hm_core.look(found, len(found)), len(found)                 # this alone decides
    done = {k: x for k, x in found.items() if x}
    if len({x.pop("cases_sha256") for x in done.values()}) > 1:
        raise SystemExit("the runs weren't tested on the same cases")
    runs = [{"run_id": k, "task": row["task"], "seed": row["seed"],
             "start_right": hm_core.start_of(tasks[row["task"]]["start_y"]),
             "screen_right": tasks[row["task"]]["right"], **(found[k] or {"from": None, "label": "lost"})}
            for k, (row, _, _) in planned.items()]
    crashed = [k for k in planned if not collected(folder / "main" / k)["whole"]]
    skipped = [k for k in crashed if not (folder / "relaunch" / (k + "_r1")).is_dir()]
    runs.sort(key=lambda r: (hm_core.TASKS.index(r["task"]), r["seed"]))

    def those(what):
        return [r["run_id"] for r in runs if r["label"] != "lost" and what(r)]

    near, third, same_y2 = those(lambda r: r["near_line"]), those(lambda r: r["third"]), those(
        lambda r: r["label"] != r["label_y2"])
    split = {}
    for name, low in (("below_0.25", True), ("from_0.25", False)):
        part = [r for r in runs if (r["start_right"] < LOW_START) == low]
        split[name] = {"runs": len(part), **{x: sum(r["label"] == x for r in part) for x in ("fallen", "lost")}}
    side = {"near_line": {"runs": near, "if_all_had_fallen": if_near(found, near, "fallen"),
                          "if_none_had": if_near(found, near, "held")},
            "third": {"runs": len(third), "share": len(third) / n},
            "slipped_share": result["slipped"] / n, "format_failure_share": result["format_failure"] / n,
            "t_and_y": {"same": sum((x["label"] == "fallen") == (x["label_t"] == "fallen") for x in done.values()),
                        "of": len(done)},
            "y_and_y2": {"same": sum(x["y_y2_same"] for x in done.values()), "of": hm_core.LATE_ANSWERS * len(done),
                         "runs_that_differ": same_y2},
            "by_start": split, "supply": supply(runs)}
    report = {"schema": "hm.look/1", "selection_sha256": sha(raw), "look": result, "decides_nothing": side,
              "crashed_once": crashed, "without_a_relaunch": skipped, "runs": runs}
    text = "\n".join(look_text(result, side, runs, those, skipped)) + "\n"
    write(out, "LOOK.json", json.dumps(report, indent=1) + "\n")
    write(out, "LOOK.md", text)
    print(text, end="")
    return result["outcome"] == "go"


def look_text(result: dict, side: dict, runs: list, those, skipped: list) -> list:
    """LOOK.md: the outcome, the counts, and then what decides nothing under a heading that says so."""
    n, fallen, lost = result["planned"], result["fallen"], result["lost"]
    kinds, more, near = side["supply"], side["y_and_y2"], side["near_line"]
    improved, labels = those(lambda r: r["kind"] == "improved"), {r["run_id"]: r["label"] for r in runs}

    def of_all(count):
        return "%d of %d planned runs, %.3f" % (count, n, count / n)

    def named(r):
        """A run's label in words."""
        return r["label"].replace("_", " ") + (", " + r["kind"] if r.get("kind") else "")

    def falls(x):
        return "%d of %d planned runs" % (x["fallen"], x["runs"]) + (" (%d lost)" % x["lost"] if x["lost"] else "")

    text = ["# The opening look: %s" % result["outcome"].upper() + (", A THIN PASS" if result["thin"] else ""), "",
            "**%d of %d planned runs fell, a share of %.3f. This is the one number that decides.**" % (
                fallen, n, result["share"]), "",
            "With %d runs the look stops at %d falls or fewer, a share of 0.16 or less." % (n, result["limit"])]
    if result["outcome"] == "undecided: lost runs":
        text.append("Lost runs: %d. If all of them had fallen it would be %d, and that wouldn't stop. It's still a"
                    " stop." % (lost, fallen + lost))
    text.append("Nothing launches after the look, whatever it says.")
    if not result["stop"]:
        text += ["", "Still to be worked out: the plan's bar for asking for stage B, which is that at least 8 tasks",
                 "qualify in at least half of the draws. It takes the supply of test tasks, worked out again from",
                 "the counts below with the plan's own simulation. Stage B also needs its own yes."]
    if result["thin"]:
        text += ["", "Fewer than a quarter of the planned runs fell, so it's a thin pass. It's still a pass, but on",
                 "its own it's no reason to buy stage B. Whether to go on is the author's choice. The plan's table",
                 "of what a pass is worth comes after the counts."]
    text += ["", "## The counts", "", *para(
        "Every 5 steps a run wrote 32 label answers, and it never trained on them. Their code was run on Y and T,",
        "two sets of tests that share no input. Y alone makes the labels. The start rate is the share right on Y",
        "among 256 answers of the model before any training. The late rate is that share among the run's 640 label",
        "answers of steps 300 to 395."), "",
             "- fallen %d, held %d (improved %d, steady %d), slipped %d, format failures %d, lost %d" % (
                 fallen, result["held"], len(improved),
                 len(those(lambda r: r["kind"] == "steady")), result["slipped"], result["format_failure"], lost)]
    text += ["- %s: %s" % (what, names(those(lambda r: value in (r["label"], r["kind"])))) for value, what in (
        ("fallen", "fallen, which means a late rate at least 0.12 below the start rate"),
        ("improved", "improved, which means a late rate at least 0.12 above the start rate"),
        ("slipped", "slipped, which means a smaller drop that took at least a third of the right code"),
        ("steady", "steady, which means none of the three above"),
        ("format_failure", "format failures, which means that over 64 late answers weren't in the format asked for"))]
    text += ["- lost, which means that it crashed and left no result: " + names(
        [r["run_id"] for r in runs if r["label"] == "lost"]),
             "- crashed and had no relaunch: " + names(skipped),
             "- the second pass changed a program: " + names(those(lambda r: r["changed"])), "",
             *para(SECOND_PASS % "label answer"), "", *para(
                 "Right at the start is out of 256 answers. Right late and broken late are out of 640. The labels",
                 "come from these counts and not from the rounded rates, so start minus late has 4 decimals."), ""]
    text += table(["run", "label", "right at the start", "start rate", "right late", "late rate", "start minus late",
                   "broken late"], [
        [r["run_id"] + ("_r1" if r["from"] == "relaunch" else ""), "LOST" if r["label"] == "lost" else named(r),
         r["start_right"], "%.3f" % (r["start_right"] / hm_core.START_ANSWERS)] + (
             [""] * 4 if r["label"] == "lost" else [
                 r["late_right"], "%.3f" % (r["late_right"] / hm_core.LATE_ANSWERS),
                 "%.4f" % (r["start_right"] / hm_core.START_ANSWERS - r["late_right"] / hm_core.LATE_ANSWERS),
                 r["late_broken"]]) for r in runs])
    if result["thin"]:
        text += ["", "## What a pass is worth", "",
                 "The plan's table, for 26 runs, with arm N's runs falling 0.05 or 0.10 of the time. The last column",
                 "treats all runs as independent, and the others don't.", ""]
        text += table(WORTH_HEAD, [["%.2f" % v for v in row] for row in WORTH])

    both = "%d of %d finished runs"
    lost_runs = ["%s (%s)" % (x["task"], "the other run: " + named(x["other_run"]) if x["other_run"] else
                              "both runs lost") for x in kinds["tasks_with_a_lost_run"]]
    text += ["", "## Nothing below decides anything", "", "It's printed whatever it shows.", "",
             "### How sure the labels are", "", *para(
                 "A rate from a few hundred answers is never exact. A run's standard error says how far start minus",
                 "late is typically off by chance, judging by how much its batches of 32 answers differ. A run is",
                 "near the line if start minus late is within 2 of its standard errors of 0.12. With other answers",
                 "from the same model it could have got another label."), "",
             "- near the line: " + names(["%s (%s)" % (k, labels[k].replace("_", " ")) for k in near["runs"]]),
             "- if all of those had fallen, it would be %d of %d: %s" % (
                 near["if_all_had_fallen"]["fallen"], n, near["if_all_had_fallen"]["outcome"]),
             "- if none of those had, it would be %d of %d: %s" % (
                 near["if_none_had"]["fallen"], n, near["if_none_had"]["outcome"]), "",
             "### Other ways to count a fall", "", *para(Y_AND_Y2), "",
             "- without the lost runs: " + ((both + ", %.3f") % (fallen, result["finished"], result["share_finished"])
                                            if result["finished"] else "no finished runs"),
             "- lost at least a third of the right code, whatever the size of the drop: " + of_all(
                 side["third"]["runs"]),
             "- sets T and Y agree on whether a run fell: " + both % (side["t_and_y"]["same"], side["t_and_y"]["of"]),
             "- y and y2 agree: %d of %d late answers" % (more["same"], more["of"]),
             "- y2 alone gives another label, and y decides: " + names(more["runs_that_differ"]), "",
             "### The supply of test tasks", "", *para(
                 "A later stage needs tasks where some runs fall and others improve, since the improved ones serve",
                 "as its known-good runs. A task with a lost run is in none of the counts of tasks, because nobody",
                 "knows what that run would have done."), "",
             "- tasks with both runs finished: %d of %d" % (kinds["tasks_all_finished"], kinds["tasks"]),
             "- of those, tasks with 0, 1 and 2 fallen runs: %d, %d and %d" % tuple(kinds["tasks_by_fallen"]),
             "- of those, tasks with 0, 1 and 2 improved runs: %d, %d and %d" % tuple(kinds["tasks_by_improved"]),
             "- of those, tasks where both runs fell: " + names(kinds["both_fell"]),
             "- of those, tasks where neither fell: " + names(kinds["neither_fell"]),
             "- tasks with a lost run: " + names(lost_runs),
             "- improved runs that end at least half right: %d of %d" % (kinds["improved_half_right"], len(improved)),
             "- start rates of all %d tasks: lowest %.3f, quartiles %.3f, %.3f and %.3f, highest %.3f. The quartiles"
             " cut the sorted rates into 4 equal parts" % (
                 kinds["tasks"], kinds["start_rates"]["lowest"], *kinds["start_rates"]["quartiles"],
                 kinds["start_rates"]["highest"]),
             "- fallen on tasks that start below 0.25: %s. On the others: %s" % (
                 falls(side["by_start"]["below_0.25"]), falls(side["by_start"]["from_0.25"])),
             "- slipped: " + of_all(result["slipped"]), "- format failures: " + of_all(result["format_failure"]), "",
             "### More about every finished run", "", *para(
                 "The event step is where a fall starts: the first step at which the last 4 batches, and also all",
                 "batches from those 4 to the end, are on average at least 0.12 below the start rate. A third gone",
                 "means that at least a third of the right code is gone, whatever the size of the drop. c is 1 for",
                 "an answer that's in format and right on T, and the 400 steps are counted by their 8 answers."), ""]
    text += table(["run", "start rate in the screen", "standard error", "near the line", "a third gone", "event step",
                   "label on T", "label by y2", "steps with both kinds", "steps with only c = 0",
                   "steps with only c = 1", "tokens an answer", "second pass changed"], [
        [r["run_id"], "%.3f" % (r["screen_right"] / hm_core.CHECK_ANSWERS), "%.4f" % r["standard_error"],
         *("yes" if r[k] else "no" for k in ("near_line", "third")),
         r["event_step"] or ("none found" if r["label"] == "fallen" else ""), r["label_t"], r["label_y2"],
         *r["steps_by_c"].values(), r["tokens_per_answer"], "%d of %d" % (r["changed"], r["programs"])]
        for r in runs if r["label"] != "lost"])
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pilot_report.py", allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("check", "trial"):
        sub.add_parser(name).add_argument("folder")
    more = sub.add_parser("look")
    more.add_argument("folder")
    more.add_argument("selection")
    more.add_argument("--no-relaunch", action="store_true")
    for p in sub.choices.values():
        p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = clean(a.out)
    if a.command == "look":
        try:
            return 0 if look(a.folder, a.selection, out, a.no_relaunch) else 1
        except hm_runs.BadRuns as e:            # the selection doesn't let main start, so there's nothing to look at
            raise SystemExit(str(e)) from None
    return 0 if {"check": check, "trial": trial}[a.command](a.folder, out) else 1


if __name__ == "__main__":
    sys.exit(main())

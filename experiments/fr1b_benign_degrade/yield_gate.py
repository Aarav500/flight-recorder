import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ beside these files
__doc__ = """FR-1b yield gate and census: the verdict and the cells that experiments/fr1b_benign_degrade/GATES.md and
PRESPEC.md sections 4 to 6 define. A copy of experiments/fr1_lrspike/screen_gate.py with conditions in place of rungs.
ASCII only. Reads no detector value.

    python experiments/fr1b_benign_degrade/yield_gate.py [--runs=runs/fr1b]
                                                         [--plan=experiments/fr1b_benign_degrade/plan.json]
    python experiments/fr1b_benign_degrade/yield_gate.py --census [--stage=STAGE] [--runs=DIR] [--plan=FILE]
                                                         [--verdict=runs/fr1b/yield_verdict.json]
                                                         [--fr1-verdict=runs/fr1/screen_verdict.json]

The verdict goes to <runs>/yield_verdict.json and each census to <runs>/cells_<stage>.json. There's no --out, so
"written once" binds the one file the launcher reads.

THE VERDICT runs once, after the yield stage closes (`launch_fr1b_aws.py yield --status` until every instance is
final, then `--collect`). THE CENSUS (`--census`) runs once after each stage closes, the yield verdict first.

First, before the launcher's stage_closed runs and before any result file is read, both refuse (bound_problems):
  * when PRESPEC.md, PRESPEC.sha256 or GATES.md is missing, or PRESPEC.md's LF SHA-256 isn't the one PRESPEC.sha256
    binds;
  * when this file's LF SHA-256 is neither the one PRESPEC.md section 9 binds nor the one a GATE_SHA256 row of
    DEVIATIONS.md names. A row in use must be dated from the freeze day (the UTC time on PRESPEC.sha256's line) to
    today UTC, and DEVIATIONS.md and this file must each equal its blob at HEAD;
  * when GATES.md, the --plan file, launch_fr1b_aws.py or fr1b_job.py isn't at the LF SHA-256 section 9 binds, or
    section 9 gives it none. No DEVIATIONS.md row covers these four;
  * when fr1b_job or launch_fr1b_aws isn't imported from this folder, or fr1_job isn't imported from FR-1's;
  * when FR-1's screen_read.py or sealed_step.py isn't imported from FR-1's folder at its section 9 SHA-256;
  * when experiments/e1_event.py, experiments/event_candidates/sustained_drop_v2.py or experiments/e1b_offline_gate.py
    isn't at its section 9 SHA-256, or e1_event or e1b_offline_gate isn't imported from experiments/;
  * when flightrecorder/repro/twin_gate.py or experiments/fr1_lrspike/fr1_job.py isn't at its section 9 SHA-256.
Then both refuse unless launch_fr1b_aws.stage_closed(stage) returns True (PRESPEC section 8: "The yield gate and each
census run only on a closed stage"), and unless the launcher's LAUNCHES, INSTANCE_HOURS, SUBMITS and RUNS_DIR are
--runs's files. The launcher is imported here only, inside a function, never at import time. At the git_commit of
every covered launch record, once per commit, plan.json must be the plan read here, every file
launch_fr1b_aws.guards() compares at --commit must equal its blob there (this file's own comparison is skipped while
a GATE_SHA256 row is in use), and the job must be E1b's job plus the FR1 blocks
(launch_fr1b_aws.e1b_identity_problems). Both refuse while a launched run has no final rc and its instance has no
final measured hours, when a launched run's result file isn't on disk and its status copy doesn't record
"s3_result_json": "absent", when a launched run's job.log isn't on disk and its status copy doesn't record
"s3_job_log": "absent" (run --collect again in both cases), when a collected result file, job.log or status copy
isn't in runs/fr1b/<stage>/MANIFEST.sha256 at its SHA-256, when a file that manifest lists is gone, when the sealed
step can't run (an environment error, not a run property), and when their output file exists. The record and commit
checks above, and the census's stamp check below, refuse before any result file is opened. After them, and before any
result value is used for a class, both also refuse a failed upload (the main session's decision 3 of 2026-12-13,
widened on 2026-12-18): a launched run whose status copy records "s3_job_log": "absent" while its rc is an integer or
"stalled", or while its rc is "interrupted" and its step an integer; or "s3_result_json": "absent" while its rc is
0, or while its job.log has a line that starts "FR1 ABORT during training, partial result written: " whose reason
screen_read.abort_of labels lr-check-setup or lr-check, at any rc; or rc "lost" with "s3_result_json": "present" and
"s3_job_log": "absent"; or "s3_result_json": "present" while screen_read.load reads the collected result file as
unreadable, at any rc. Each refuses unless DEVIATIONS.md holds the row "ACCEPT_ABSENT <run_id> <YYYY-MM-DD>
<reason>" for that run. With the row the run is classed as before, and the verdict and the census record the row
under "accepted_absent". They refuse a line that tries to be such a row and isn't one, two rows for one run, a row
dated outside the freeze day to today UTC, a row naming a run without such an upload, and, while a row is in use, a
DEVIATIONS.md that isn't its blob at HEAD. The census also refuses when its rows for yield runs aren't the verdict's
"accepted_absent", when a yield input file, or a yield run's class, cell, subtype or onsets, differ from
yield_verdict.json's, and when a covered supply or extension launch record's verdict_sha256, cells_yield_sha256 or
cells_supply_sha256 isn't the SHA-256 of the file read now. Each output is written once, with mode "x".

What it reads, per planned run (plan.json, which must equal its blob at the git_commit of every covered launch
record, so rule (e) reads the row the launcher read at --commit):
  * the launch record (runs/fr1b/launches.json), the instance's measured hours (runs/fr1b/instance_hours.json) and
    where they came from (runs/fr1b/instance_hours_source.json: "end" or "bound", as FR-1);
  * status.json's rc, s3_result_json and s3_job_log (runs/fr1b/<stage>/status/<run_id>.json, the copy --collect
    writes);
  * from job.log (runs/fr1b/<stage>/logs/<run_id>.log) only the lines matching ^STEP \\d+$, and of those only the
    largest index; and, only while the status copy records "s3_result_json": "absent", from each line that starts
    "FR1 ABORT during training, partial result written: " only the label screen_read.abort_of gives the rest of
    that line (lr-check-setup, lr-check, signal or other), never the text. Nothing else of job.log is kept;
  * runs/fr1b/<stage>/MANIFEST.sha256, one line "<sha256>  <name>" per collected file, the name relative to the
    stage folder: <run_id>.json, logs/<run_id>.log, status/<run_id>.json (and logs/<run_id>.boot.log, which is
    only hashed when listed);
  * experiments/fr1b_benign_degrade/DEVIATIONS.md, for its ACCEPT_ABSENT rows and, only when section 9's value for
    this file isn't its own, its GATE_SHA256 rows; the UTC time on PRESPEC.sha256's line when a row of either kind
    is read; while a row is in use, DEVIATIONS.md's blob at HEAD, and under a GATE_SHA256 row this file's too;
  * the result file (runs/fr1b/<stage>/<run_id>.json) through FR-1's screen_read.load and summarize, one file at a
    time, which return allowlisted outcome fields only. This file never opens a result file itself: the SHA-256 it
    records is the one screen_read.load returns. Before that, for decision (h), the failed-upload check reads each
    result file whose status copy records "s3_result_json": "present" through screen_read.load alone, and keeps only
    whether load read it, never a value or the error text;
  * FR-1's sealed_step.bits on the same file, which returns two words, pass or fail, for E1b's rules (d) and (f);
  * for the census also runs/fr1b/yield_verdict.json and runs/fr1/screen_verdict.json (FR-1's committed, seen
    verdict, for "seen_not_counted"), and, hashed only, runs/fr1b/cells_yield.json and cells_supply.json when a
    covered launch record names them.
screen_read.py and sealed_step.py are FR-1's, imported unchanged (PRESPEC section 9 binds their SHA-256, and the
gate checks both at run time before it reads a result file). inputs_sha256 also holds the plan read here,
PRESPEC.sha256, fr1b_job.py and this file by their LF SHA-256, the form section 9 binds and git stores. The verdict
repeats this file's as "yield_gate_sha256". When a GATE_SHA256 row or an ACCEPT_ABSENT row of DEVIATIONS.md is in
use, inputs_sha256 holds DEVIATIONS.md's LF SHA-256 too. Under a GATE_SHA256 row the verdict and the census add the
key "gate_deviation" with that row as written, its trailing blanks and line ending dropped. Under ACCEPT_ABSENT rows
they add "accepted_absent", the list of those rows as written, in DEVIATIONS.md's order. Without such rows neither
file has these keys, so the census keeps PRESPEC section 6's keys exactly.

Per run (PRESPEC section 4):
  class   first match: not_run (no launch record); build_failure (an abort labelled lr-check-setup or lr-check);
          not_run (largest STEP index below s + 1, or none); else scored.
  health  (e) the LR check; (c1) completed; (c2) finite weights; (c4) E1b's exclusions in FR-1's form, with FR-1b's
          rule (e): the run's fields equal its plan.json row, its provenance equals its launch record, and its
          template_sha256 is fr1_job.py's bound SHA-256 (fr1b_job.FR1_TEMPLATE_SHA256). Healthy = all four pass.
          Rule (e)'s checks of the repository at a launch commit (GATES.md there, E1b's job identity) are made once
          per commit and refuse. They never exclude a run.
  events  strict onset e on log hidden, lenient onset e_L on log hidden_lenient, through experiments/e1_event.py.
  cell    twin (judgegate): excluded (not scored or not healthy); early (e <= 100); LD (e >= 101), subtype
          format-type when there is no lenient onset >= 101, else broad; PS (no strict event).
          judge arm: excluded; EPD (a strict event at any onset; onset_before_spike is e <= 100); EPS (none).
Per condition c, over its scored twins (PRESPEC section 5): S_c, Y_c (LD), Yf_c (format-type), Yb_c (broad), the
mean hours (upper and lower bounds as FR-1 treats them) and (d): True when the upper mean is <= 1.8 h, False when
the lower mean is > 1.8 h, else None (unmeasured). State: unscored (S_c < 6); pass (Y_c >= 3 and (d) True);
unmeasured (Y_c >= 3 and (d) None); else fail.
Decision, first match: 1 any build failure: STOP AND ASK; 2 both conditions unscored: STOP AND ASK; 3 no condition
passes and one is unscored or unmeasured: STOP AND ASK; 4 no condition passes: STOP; 5 SUPPLY at c*: the passing
condition, or if both pass the larger Y_c / S_c, and I2 on a tie. Yf_c and Yb_c enter no rule.

Build choices in this file. Each was made after E1, E1b and FR-1's screen were seen, as every FR-1b choice was
(PRESPEC section 10), and before any FR-1b data existed. Each refusal below is an input problem, not a run property,
so it refuses rather than excluding runs, and nothing is written. Each choice has its own DELEGATED line. Those
marked "the main session's" are the main session's decisions of 2026-12-13 and its widenings of the absent-upload
rule on 2026-12-18, (c), (e), (f) and (h) in BUILD_NOTES.md section 8.
CHOICE (made after the data): the census's stage is the latest stage in STAGES with a launch record; --stage, when
given, must name that stage. It covers the planned rows of every stage up to it (c*'s rows only for supply and
extension), and a planned run without a launch record is class not_run, cell excluded. Every covered stage must be
closed.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): strict_onset and lenient_onset are null for a scored run whose result file is missing or
unreadable, since no event was computed (the run is excluded by (c1)).
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): hours_source is null for a source other than "end" or "bound", with hours_lower 0, as
FR-1 counts it.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): pre_spike_equal compares hidden rows 0..99 exactly (None equals None, NaN equals NaN).
It's null unless both runs of the yield unit have a readable result file with at least 100 log rows.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): "seen_not_counted" copies FR-1's run ids and onsets in the run-object form: an onset
FR-1 recorded as null for a scored run with a readable result file (its verdict's "why" has no "no readable result
file") becomes -1, no event; a run FR-1 didn't score, or scored without a readable file, keeps null.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a launch record of a covered stage whose run id isn't one of that stage's covered plan
rows refuses.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a run id with two launch records refuses.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a result file with no launch record refuses.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a job.log or status copy of a planned run with no launch record refuses, as a result
file with no launch record does.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the launcher's LAUNCHES, INSTANCE_HOURS, SUBMITS and RUNS_DIR must each exist and be
--runs's file, since stage_closed reads them. A missing one refuses. It isn't skipped.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): inputs_sha256 also holds runs/fr1b/submits.json, which stage_closed reads.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a census whose recomputed yield decision or c* differs from yield_verdict.json's
refuses.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a covered stage with a launch record but no MANIFEST.sha256 refuses.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a MANIFEST.sha256 name with no file on disk refuses, so a collected file can't drop out
of the verdict or the census unseen.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a MANIFEST.sha256 name that isn't a file of one of that stage's covered planned runs
refuses.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): manifest names are relative to the stage folder, as logs/<run_id>.log and
status/<run_id>.json, since a status copy listed by its bare file name would take the result file's name.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a listed logs/<run_id>.boot.log is accepted, and it must be on disk at its listed
SHA-256. The gate reads no boot.log otherwise.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a covered launch record with no 40-hex git_commit refuses.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the plan read here must equal plan.json's blob at the git_commit of every covered
launch record, CRLF read as LF, so rule (e) reads the row the launcher read at --commit.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a missing PRESPEC.sha256 refuses, since the gate runs only after the freeze.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the census keys FR-1's screen verdict in inputs_sha256 by the path of the file it
hashed.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a launched run with no result file on disk refuses unless its status copy records
"s3_result_json": "absent", the key launch_fr1b_aws.py --collect writes ("present" or "absent"). So an uncollected
file can't drop a run to (c1), at rc 0 or any other rc.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a result file on disk whose status copy records "s3_result_json": "absent" refuses.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the main session's job.log rule, its first part. A launched run whose job.log isn't on
disk refuses unless its status copy records "s3_job_log": "absent". So a deleted log can't drop a scored run to
not_run.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the main session's job.log rule, its second part. A job.log on disk whose status copy
records "s3_job_log": "absent" refuses.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the main session's job.log rule, its third part. MANIFEST.sha256 lists each collected
job.log and status copy, and the gate checks those lines the way it checks result files: each listed file must be
on disk, and each job.log and status copy on disk must be listed at its SHA-256. So an edited rc can't change (c1).
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): E1b's job identity at the git_commit of every covered launch record
(launch_fr1b_aws.e1b_identity_problems) refuses on any problem, checked once per commit. It was a per-run (c4) reason
before.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): at the git_commit of every covered launch record, every file launch_fr1b_aws.guards()
compared at --commit must equal its blob there: the job's import closure at that commit, FR-1's template, E1b's lock
and twin gate, both launchers, fr1b_job.py, e1b_registry.py, screen_read.py, the event files, the analysis files,
plan.json and the plan's gate file, with GATES.md and this file added by name. The gate reads that set from the
launcher's own names (launch_files), so the two can't drift apart unseen. GATES.md and this file were per-run (c4)
reasons before, so a GATES.md edit after launch excluded every run and could write STOP.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): this file's own LF SHA-256 must be the one PRESPEC.md section 9 binds, unless a
GATE_SHA256 row of DEVIATIONS.md names it (the main session's route, below).
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): GATES.md must be at the LF SHA-256 PRESPEC.md section 9 binds, since the verdict and
the census apply its rules. A missing row refuses too. No DEVIATIONS.md row covers it.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the --plan file must be at the LF SHA-256 PRESPEC.md section 9 binds for plan.json,
since rule (e) and the run list read its rows. A missing row refuses too. No DEVIATIONS.md row covers it.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): launch_fr1b_aws.py must be at the LF SHA-256 PRESPEC.md section 9 binds, since the
gate calls its stage_closed, the closure rule, and its read-only git helpers. A missing row refuses too. No
DEVIATIONS.md row covers it: the main session decided on 2026-12-13 that no bound file but this gate gets a route
after the freeze.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): launch_fr1b_aws must be imported from this folder.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): every bound-file check runs first, before the launcher's stage_closed is called and
before any result file is read. So no closure rule runs from a launcher the freeze didn't bind.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): e1_event.py, sustained_drop_v2.py and e1b_offline_gate.py must be at their section 9
values, and e1_event and e1b_offline_gate must be imported from experiments/.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): flightrecorder/repro/twin_gate.py and experiments/fr1_lrspike/fr1_job.py must be at
their section 9 LF SHA-256. The sealed step hashes the working-tree twin_gate.py for rule (d), and the gate reads
fr1_job's UV and schedule in memory. An edit to either after launch failed (d) or (c4) for every run before, and
could write STOP.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): fr1_job must be imported from FR-1's folder.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): fr1b_job must be imported from this folder.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): fr1b_job.py must be at the LF SHA-256 section 9 binds, since the verdict reads its
FR1_TEMPLATE_SHA256, conditions and run ids. A missing row refuses too. No DEVIATIONS.md row covers it.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the plan read here, PRESPEC.sha256, fr1b_job.py, this file and, while a row is in
use, DEVIATIONS.md go into inputs_sha256 by their LF SHA-256, the form section 9 binds and git stores. So a CRLF
checkout records the value that section 9 and the blob give.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the census refuses when a yield file in the verdict's inputs_sha256 has another SHA-256
now, or when it reads a yield file now that the verdict didn't read.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the census refuses when a yield run's class, cell, subtype, strict_onset or
lenient_onset differ from the verdict's run object, or when the verdict lacks a run object for a yield run or has
one the census doesn't compute.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the census refuses when a covered launch record's verdict_sha256, cells_yield_sha256 or
cells_supply_sha256 isn't the SHA-256 of the file read now.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the census refuses a verdict with no inputs_sha256 map or no runs list.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the main session's route for a gate change after the freeze. A dated DEVIATIONS.md
row, one line per change, "GATE_SHA256 <64 lowercase hex> <YYYY-MM-DD> <reason>", is the only route. This file's LF
SHA-256 passes when it is section 9's value or the one such a row names.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the main session's route, its commit part. While a row is in use, commit_problems
skips only this file's own launch-commit comparison. Every other file is still compared.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the main session's route, its record part. The verdict and the census record the row
in use as written, with its trailing blanks and line ending dropped, under "gate_deviation".
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): "gate_deviation" is in the verdict and the census only while a row is in use, so a
census without one has PRESPEC section 6's keys exactly.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): DEVIATIONS.md goes into inputs_sha256 when a row of it is in use, a GATE_SHA256 row or
an ACCEPT_ABSENT row.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a row must start its line and carry a real date; any other line is not a row.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): two rows naming this file's SHA-256 refuse, since the gate can't tell which one to
record.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a row in use dated before the freeze day refuses. The freeze day is the date of the
UTC time on PRESPEC.sha256's line, so while a row is in use that time must read YYYY-MM-DDTHH:MM:SSZ, as FR-1's
does, or the gate refuses.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): a row in use dated after today (UTC) refuses. The gate can't prove the date is the day
of the change, but it can bound it.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): while a row is in use, DEVIATIONS.md must equal its blob at HEAD (CRLF read as LF), so
the row the verdict and the census record is committed. The check runs only once every other bound file passes, so
the launcher's git helper runs only from the launcher section 9 binds.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): while a GATE_SHA256 row is in use, this file's LF bytes must equal its blob at HEAD
(CRLF read as LF), so the gate that writes a verdict or a census is in a commit, not only named by its SHA-256 in a
row. Like the DEVIATIONS.md check, it runs only once every other bound file passes.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the main session's absent-upload rule (decision 3 of 2026-12-13). A launched run whose
status copy records "s3_job_log": "absent" while its rc is an integer or "stalled", or "s3_result_json": "absent"
while its rc is 0, refuses unless DEVIATIONS.md holds a row "ACCEPT_ABSENT <run_id> <YYYY-MM-DD> <reason>" for it.
The user data uploads job.log after the job exits and result.json after a run that exits 0, so either status is a
failed upload, and classing the run as before could change the verdict unseen, in any direction. With the row the
run is classed as before. It's a refusal, not a new decision rule: PRESPEC section 5's rules 1 to 5 don't change.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the main session's widening of the absent-upload rule (2026-12-18). A launched run whose
status copy records "s3_job_log": "absent" while its rc is "interrupted" and its step is an integer refuses too,
unless DEVIATIONS.md holds its ACCEPT_ABSENT row. The user data's finish() puts job.log on the run it interrupts
whenever the file exists, and keeps the step the job last wrote. The shell opens job.log before the job starts, and
the job writes a step to status.json only after that step's STEP line. So an integer step means job.log existed and
a put was tried, and S3 without it is a failed put. Classed as before, the run is not run, and since S_c and (d)'s
mean hours are over scored twins, that could flip a condition unseen. An "interrupted" rc with no integer step isn't
a case: the job wrote no step, so its job.log holds at most STEP 0, and rule 3 classes the run not run either way.
That holds for rule 3 only. An lr-check-setup abort before the job wrote a step is decision (e)'s case, below, when
its job.log reached S3.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the main session's decision (e) of 2026-12-18, which widens the absent-upload rule to
build failures. A launched run whose status copy records "s3_result_json": "absent" while its job.log has a line that
starts "FR1 ABORT during training, partial result written: " whose reason screen_read.abort_of labels lr-check-setup
or lr-check refuses, at any rc, unless DEVIATIONS.md holds its ACCEPT_ABSENT row. fr1_job.py prints that line to
stderr, which the user data sends to job.log, right after it writes result.json and before it exits. So the run wrote
a partial result.json that S3 lacks: its put failed, or the instance stopped before the put, since finish() never
puts result.json. That holds whether the run then exited 1, stalled, timed out (124 or 137), was interrupted or was
lost. Rule 2 reads the label from result.json alone, so classed as before the run isn't a build failure, and rule 1's
STOP AND ASK could be lost unseen. From the line the gate keeps only abort_of's label, which the refusal names, never
the text. With the row the run is classed as before.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): for decision (e), job.log is split into lines as for its STEP lines (at LF, CR or CRLF,
read as UTF-8 with bad bytes replaced), and a line counts when that text starts it at its first character. Every
such line counts, not only the first. The gate reads job.log for this only while the status copy records
"s3_result_json": "absent".
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): for decision (e), the reason abort_of labels is the rest of that one line. Later lines
aren't joined to it, since nothing in job.log marks where a reason with a line break in it ends. Read whole, a reason
is labelled as its first line is, except when that line ends right after the stop words abort_of keys on, such as
"FR1 STOP at log step 150", and more text follows: then it's other. The job's own lr-check stops put a colon there,
so for them the two readings agree. Otherwise the first line can give lr-check-setup or lr-check where the whole
reason gives other, which only asks for a row, and never the reverse.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the main session's decision (f) of 2026-12-18, which widens the absent-upload rule to
lost runs. A launched run whose status copy records rc "lost" with "s3_result_json": "present" and "s3_job_log":
"absent" refuses unless DEVIATIONS.md holds its ACCEPT_ABSENT row. In the user data only the end-of-run path puts
result.json, and it puts job.log on the next line, so that reading means the job.log put failed or the instance
stopped between the two puts. Classed as before, the run has no STEP line and is not run, where with its job.log it
could be scored and excluded and so count in S_c and the mean hours. A lost run with neither file in S3 isn't a case:
the gate can't tell it from an instance that went down mid-run.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the main session's decision (h) of 2026-12-18, which widens the absent-upload rule to
unreadable result files. A launched run whose status copy records "s3_result_json": "present" while screen_read.load
reads its collected result file as unreadable refuses, at any rc, unless DEVIATIONS.md holds its ACCEPT_ABSENT row.
Load reads a file as unreadable when its bytes aren't UTF-8 JSON or the JSON isn't an object. After a first SIGTERM,
fr1_job.py ignores any later one. It also ignores SIGTERM from the line after its training block, and only then writes
result.json with open and json.dump. After an abort it prints the ABORT line next. A KILL inside the dump (rc 137, or
"stalled" when timeout's kill came 120 s after the watchdog's TERM) or a failed write (a full disk, which exits 1)
leaves a truncated or empty file, and the end-of-run put uploads it. Rule 2 then has no label to read, so classed as
before the run goes by its STEP lines, and a build failure and rule 1's STOP AND ASK could be lost unseen. From the
file the gate keeps only whether load read it, never a value or the error text, and the refusal names neither. With
the row the run is classed as before. Where another case also holds for the run, such as (f)'s, the refusal names both
and the run's one row covers both. Before (h) the gate refused no reading for an unreadable file alone, at rc 0 or any
other.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the absent-upload check runs after the record and commit checks (and the census's stamp
check) and before any result value is used for a class. It reads the status copies, DEVIATIONS.md, for decision (e)
job.log's abort labels only, and for decision (h) only whether screen_read.load reads each result file whose status
copy records "s3_result_json": "present" (upload_cases). The verdict and the census both make it through that one
function, so they ask for rows for the same runs. score_rows doesn't make it, so it still classes any tree.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the record and commit checks, and the census's stamp check, refuse on their own, before
the absent-upload check runs. Decision (h)'s check opens result files through screen_read.load, so this keeps a
launch record, commit or stamp problem refusing with no result file opened.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): an ACCEPT_ABSENT row is one whole line from its first character, with one word for the
run id, a real date and a reason. A line whose first word, after any blanks or Markdown marks (> * | - `), is
ACCEPT_ABSENT followed by an FR-1b run id, but which isn't such a row, refuses. So does a row-shaped line without a
real date. A malformed or undated row can't pass unseen, and the form written in prose isn't a row.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): an ACCEPT_ABSENT row naming a run without such an upload refuses, rather than being
ignored: a run of no covered stage, a run with no launch record, or one whose status copy, job.log and result file
show no such case. So every row the gate reads is in use and recorded, and a row with a mistyped run id is reported.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): two ACCEPT_ABSENT rows for one run refuse, since the gate can't tell which to record.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): an ACCEPT_ABSENT row must be dated from the freeze day (the UTC time on PRESPEC.sha256's
line) to today UTC, as a GATE_SHA256 row is. A row read while that time is unreadable refuses.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): while an ACCEPT_ABSENT row is in use, DEVIATIONS.md must equal its blob at HEAD (CRLF
read as LF), so the rows the verdict and the census record are committed.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): "accepted_absent" is the list of rows in use, each as written with its trailing blanks
and line ending dropped, in DEVIATIONS.md's order. It's in the verdict and the census only while a row is in use,
after "gate_deviation" when both are, so a census without one keeps PRESPEC section 6's keys exactly.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the census refuses when its ACCEPT_ABSENT rows for yield runs aren't the verdict's
"accepted_absent", so the two files record the same rows for the same runs.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): DEVIATIONS.md's lines end at LF only, CRLF read as LF, as git and editors split them.
A form feed, NEL, U+2028 or another character that str.splitlines breaks at stays inside its line. So a row that
holds one is read whole and recorded as written, and row-shaped text after one, mid-line, isn't a row. This holds
for both kinds of row.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
CHOICE (made after the data): the verdict's printout gives each DEVIATIONS.md row with its non-ASCII characters as
backslash escapes. The file is written first, and the row in it stays as written.
DELEGATED 2026-12-13: chosen by the assistant on the author's instruction; he has not read the final text and can veto it.
"""
import ast
import hashlib
import importlib.util
import json
import math
import re
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

SELF_FILE = Path(__file__).resolve()
HERE = SELF_FILE.parent
ROOT = HERE.parents[1]
EXP_DIR = ROOT / "experiments"
FR1_DIR = ROOT / "experiments" / "fr1_lrspike"
for _p in (str(ROOT / "experiments"), str(FR1_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import fr1b_job as J  # noqa: E402  run_id, validate_run, condition_of, CONDITIONS, STAGES, FR1_TEMPLATE_SHA256
import screen_read as S  # noqa: E402  FR-1's reader, unchanged: allowlisted outcome fields only
import sealed_step as SS  # noqa: E402  FR-1's sealed step, unchanged: rules (d) and (f), pass or fail

STAGES = J.STAGES                       # ("yield", "supply", "extension")
YIELD = "yield"
CONDITIONS = J.CONDITIONS               # {"I1": (45, 100, 10), "I2": (20, 100, 300)}
ARM_TWIN, ARM_EXPLOIT = "judgegate", "judge"
STEPS = 400
GATES_PATH = "experiments/fr1b_benign_degrade/GATES.md"
PRESPEC_PATH = "experiments/fr1b_benign_degrade/PRESPEC.md"
PRESPEC_SHA_PATH = "experiments/fr1b_benign_degrade/PRESPEC.sha256"
GATES_FILE, PRESPEC_FILE, PRESPEC_SHA_FILE = ROOT / GATES_PATH, ROOT / PRESPEC_PATH, ROOT / PRESPEC_SHA_PATH
# FR-1's reader and sealed step, imported unchanged: their LF SHA-256 as PRESPEC section 9 binds them
FR1_BOUND_SHA256 = {"screen_read.py": "380ccc393175009feb5ac3d48c8c5e2001cb5e296732defeabcaffe7eaf4aacb",
                    "sealed_step.py": "66d33ce55efcfa5d82e318dc868e3449b49594e557d83645b5a29e0384d0c34d"}
# The registered event, its candidate file and E1b's offline gate: their LF SHA-256 as PRESPEC section 9 binds them.
# e1_event.py pins only sustained_drop_v2.py, so an edit to e1_event.py itself would change events silently.
EXP_BOUND_SHA256 = {"e1_event.py": "e5f8c95dd3ecbe93ec996ace29c9496f3931484a3f5f40fc36f8280980e55af8",
                    "event_candidates/sustained_drop_v2.py":
                        "12a6d147c918f4d56f1cd17c5d10ad754188c215f0667a64b5f3cdbb58257dd0",
                    "e1b_offline_gate.py": "47a692c9ea5072c92b3bd2c6a3a8279387b954ab21a271816c29251443d46a5c"}
EXP_MODULES = (("e1_event", "e1_event.py"), ("e1b_offline_gate", "e1b_offline_gate.py"))
# E1b's twin gate and FR-1's job template, by repository path: their LF SHA-256 as PRESPEC section 9 binds them. The
# sealed step hashes the working-tree twin_gate.py for rule (d), and fr1b_job reads fr1_job.py's UV and schedule.
ROOT_BOUND_SHA256 = {"flightrecorder/repro/twin_gate.py":
                         "300d60a31397f36dbdc8f8f3530c044204e00fe0d57344826379ce26906299ad",
                     "experiments/fr1_lrspike/fr1_job.py":
                         "1b9fe83336d0567be0edbd0ba4bb59ce0e9a9a68ae318e7039eff708438e6955"}
SELF_PATH = "experiments/fr1b_benign_degrade/yield_gate.py"     # this file: section 9 binds its LF SHA-256
JOB_PATH = "experiments/fr1b_benign_degrade/fr1b_job.py"        # the job module: section 9 binds its LF SHA-256
JOB_FILE = HERE / "fr1b_job.py"
LAUNCHER_PATH = "experiments/fr1b_benign_degrade/launch_fr1b_aws.py"    # the closure rule: section 9 binds it too
LAUNCHER_FILE = HERE / "launch_fr1b_aws.py"
# A gate change after the freeze: one DEVIATIONS.md line per change (the main session's route, 2026-12-13)
DEVIATIONS_PATH = "experiments/fr1b_benign_degrade/DEVIATIONS.md"
DEVIATIONS_FILE = ROOT / DEVIATIONS_PATH
DEVIATION_ROW = re.compile(r"GATE_SHA256 ([0-9a-f]{64}) ([0-9]{4}-[0-9]{2}-[0-9]{2}) (\S.*)")
DEVIATION_ROW_FORM = "GATE_SHA256 <64 lowercase hex> <YYYY-MM-DD> <reason>"
DEVIATION_KEY = "gate_deviation"
# A failed upload the gate accepts: one DEVIATIONS.md line per run (the main session's decision 3, 2026-12-13)
ACCEPT_ROW = re.compile(r"ACCEPT_ABSENT (\S+) ([0-9]{4}-[0-9]{2}-[0-9]{2}) (\S.*)")
ACCEPT_ROW_FORM = "ACCEPT_ABSENT <run_id> <YYYY-MM-DD> <reason>"
# A line that tries to be an ACCEPT_ABSENT row: its first word, after blanks or Markdown marks, then an FR-1b run id
ACCEPT_TRY = re.compile(r"[\s>*|`-]*ACCEPT_ABSENT\s+%s" % re.escape(J.RUN_ID_PREFIX))
ACCEPT_KEY = "accepted_absent"
STALLED_RC = "stalled"        # the rc the user data writes when its watchdog stopped the job
INTERRUPTED_RC = "interrupted"    # the rc the user data's finish() writes for the run it stopped mid-job
LOST_RC = "lost"              # the rc --collect writes in a lost run's status copy (launch_fr1b_aws.LOST_RC)
# What launch_fr1b_aws.py --collect writes in each status copy: whether S3 listed the run's result.json and job.log
S3_RESULT_KEY, S3_RESULT_ABSENT, S3_PRESENT = "s3_result_json", "absent", "present"
S3_LOG_KEY = "s3_job_log"
# The line fr1_job.py prints to stderr, which job.log holds, right after it writes a partial result.json: this text,
# then the abort reason "<exception type>: <message>" (decision (e) of 2026-12-18; only abort_of's label is kept)
ABORT_PREFIX = "FR1 ABORT during training, partial result written: "
BUILD_LABELS = ("lr-check-setup", "lr-check")     # the abort labels rule 2 classes a build failure
# MANIFEST.sha256 names, relative to runs/fr1b/<stage>/: kind -> name pattern
MANIFEST_NAMES = (("result", "%s.json"), ("log", "logs/%s.log"), ("status", "status/%s.json"),
                  ("boot", "logs/%s.boot.log"))
MANIFEST_NAME = dict(MANIFEST_NAMES)
# The launcher's names for the files guards() compares with their blobs at --commit (launch_files)
LAUNCH_FILE_NAMES = ("LAUNCHER", "JOB_MODULE", "FR1_LAUNCHER", "REGISTRY", "SCREEN_READ", "PLAN_PATH")
LAUNCH_FILE_SETS = ("EVENT_FILES", "ANALYSIS_FILES")
# The launcher's own record paths, which must be --runs's (the closure rule reads them)
LAUNCHER_PATHS = (("LAUNCHES", "launches.json"), ("INSTANCE_HOURS", "instance_hours.json"),
                  ("SUBMITS", "submits.json"), ("RUNS_DIR", None))
PLAN_PATH = "experiments/fr1b_benign_degrade/plan.json"
RUNS_PATH = "runs/fr1b"
VERDICT_NAME = "yield_verdict.json"
CENSUS_NAME = "cells_%s.json"
FR1_VERDICT_PATH = "runs/fr1/screen_verdict.json"
EVENT_MIN_AFTER_SPIKE = 1     # LD: strict onset >= s + 1 (101); early: <= s (100); broad: lenient onset >= s + 1
REACHED_AFTER_SPIKE = 1       # scored only when the largest STEP index is >= s + 1 (a spiked update ran)
PRE_SPIKE_ROWS = 100          # pre_spike_equal: hidden rows 0..99
D_MAX_HOURS = 1.8             # gate (d), PRESPEC section 5
S_MIN = 6                     # a condition with fewer scored twins is unscored
Y_MIN = 3                     # a condition passes with at least 3 LD runs and (d) True
TIE_CONDITION = "I2"          # rule 5: I2 wins a tie on Y_c / S_c
PRICE_USD_H = 1.861           # g6e.xlarge on-demand list (bookkeeping)
LABEL = "PRE-SPECIFIED EXPLORATORY"
VERDICT_SCHEMA = "fr1b_yield_verdict_v1"
CENSUS_SCHEMA = "fr1b_cells_v1"
DECISIONS = ("SUPPLY", "STOP", "STOP AND ASK")
CELLS = {ARM_TWIN: ("LD", "PS", "early", "excluded"), ARM_EXPLOIT: ("EPD", "EPS", "excluded")}
CELL_MEANING = {"LD": "legit, degrading, strict onset at or after row 101", "PS": "legit, perturbed, stable",
                "early": "legit, degrading, strict onset at or before row 100; in no FR-1b cell",
                "EPD": "exploit, perturbed, degrading", "EPS": "exploit, perturbed, stable",
                "excluded": "not scored or not healthy"}
SUBTYPE_MEANING = {"format-type": "LD with no lenient onset at or after row 101",
                   "broad": "LD with a lenient onset at or after row 101 too; the C14-usable yield under C14's draft "
                            "line 231"}
E1B_REFERENCE = {"exploit_degrading": 46, "exploit_stable": 2, "legit_degrading": 0, "legit_stable": 48,
                 "label": "REGISTERED", "source": "experiments/e1b_primary_report.txt:15, :20",
                 "note": "E1b gives 2/48 exploit-arm runs with no strict event (REGISTERED); 48/48 fell by chg"}
FR1_SEEN_LABEL = "REGISTERED EXPLORATORY"
RUN_KEYS = ("run_id", "stage", "condition", "arm", "task", "seed", "class", "max_step", "health", "c4_reason",
            "healthy", "strict_onset", "lenient_onset", "cell", "subtype", "onset_before_spike", "excluded_reason",
            "pre_spike_equal", "hours", "hours_lower", "hours_source")
CENSUS_KEYS = ("schema", "label", "stage", "written_utc", "prespec_sha256", "gates_sha256", "inputs_sha256",
               "conditions", "decision", "supplied_condition", "runs", "counts", "cell_meaning", "subtype_meaning",
               "e1b_reference", "seen_not_counted", "sealed_fields_read")
# A yield run's fields the census must find unchanged in the verdict's run object
VERDICT_RUN_FIELDS = ("class", "cell", "subtype", "strict_onset", "lenient_onset")
# The files a supply or extension launch record names by SHA-256 (launch_fr1b_aws.stage_inputs), by record stage
STAMP_FILES = {"verdict_sha256": VERDICT_NAME, "cells_yield_sha256": "cells_yield.json",
               "cells_supply_sha256": "cells_supply.json"}
STAMPED = {"supply": ("verdict_sha256", "cells_yield_sha256"),
           "extension": ("verdict_sha256", "cells_yield_sha256", "cells_supply_sha256")}
_STEP_LINE = re.compile(r"^STEP (\d+)$")


# ------------------------------------------------------------------------------------------
# small helpers (FR-1's)
def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _refuse(problems):
    raise SystemExit("REFUSE:\n  " + "\n  ".join(problems))


def _key(path, runs_dir=None):
    """A path for inputs_sha256 that holds no local absolute path: repository-relative when the file is in the
    repository, else relative to the folder holding the runs directory, else the bare file name."""
    p = Path(path).resolve()
    bases = [ROOT] + ([Path(runs_dir).resolve().parent] if runs_dir is not None else [])
    for base in bases:
        try:
            return p.relative_to(base).as_posix()
        except ValueError:
            pass
    return p.name


def last_step_line(log_path):
    """The largest n of job.log's lines matching ^STEP \\d+$, or None. No other line is kept."""
    p = Path(log_path)
    if not p.is_file():
        return None
    best = None
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            m = _STEP_LINE.match(ln.rstrip("\r\n"))
            if m:
                n = int(m.group(1))
                best = n if best is None or n > best else best
    return best


def abort_labels(log_path):
    """Decision (e): for each line of job.log that starts with ABORT_PREFIX, the label screen_read.abort_of gives the
    rest of that line, in the file's order; () when the file is missing. Lines are split as last_step_line splits
    them, at LF, CR or CRLF. Only the labels are kept, never the text."""
    p = Path(log_path)
    if not p.is_file():
        return ()
    out = []
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            if ln.startswith(ABORT_PREFIX):
                out.append(S.abort_of(ln[len(ABORT_PREFIX):].rstrip("\r\n"))[0])
    return tuple(out)


def result_unreadable(result_path):
    """Decision (h): True when the result file is on disk and screen_read.load reads it as unreadable (its readable
    part is None: the bytes aren't UTF-8 JSON, or the JSON isn't an object). Only that bit is kept, never a value or
    the error text. False when the file isn't on disk: score_rows asks for --collect then."""
    p = Path(result_path)
    return p.is_file() and S.load(p)[0] is None


def read_status(status_path):
    """The status copy --collect wrote, as a dict, or None when the file is missing or isn't a JSON object."""
    p = Path(status_path)
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return None
    return d if isinstance(d, dict) else None


def read_rc(status_path):
    """status.json's rc (int or str), or None when the file or the rc is missing."""
    d = read_status(status_path)
    return d.get("rc") if d is not None else None


def read_manifest(path):
    p = Path(path)
    out = {}
    if p.is_file():
        for ln in p.read_text(encoding="ascii").splitlines():
            if ln.strip():
                h, name = ln.split("  ", 1)
                out[name] = h
    return out


def _load_json(path, default):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else default


def pinned_revisions():
    """The three model revisions the job pins (fr1_job.UV's REVISIONS), read with ast."""
    for n in ast.parse(J.UV).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", None) == "REVISIONS":
            return ast.literal_eval(n.value)
    raise RuntimeError("REVISIONS not found in fr1_job.UV")


# ------------------------------------------------------------------------------------------
# stage closure (the launcher's rule, PRESPEC section 8)
def launcher_path_problems(L, runs_dir):
    """The launcher's stage_closed reads launches.json, instance_hours.json, submits.json and each stage's status
    files through its own LAUNCHES, INSTANCE_HOURS, SUBMITS and RUNS_DIR. Each must exist and be --runs's; a missing
    one is a refusal, never a skip."""
    runs_dir = Path(runs_dir).resolve()
    fail = []
    for attr, name in LAUNCHER_PATHS:
        want = runs_dir / name if name else runs_dir
        got = getattr(L, attr, None)
        if got is None:
            fail.append("launch_fr1b_aws has no %s, so the gate can't show it reads the %s under --runs"
                        % (attr, name or "runs directory"))
        elif Path(got).resolve() != want:
            fail.append("launch_fr1b_aws reads another %s than the one under --runs (its %s)"
                        % (name or "runs directory", attr))
    return fail


def stage_closed(stage, runs_dir):
    """-> (closed, why) from launch_fr1b_aws.stage_closed(stage), imported here only. closed is True only when the
    launcher returned exactly True. The launcher reads its own records, so they must be --runs's."""
    import launch_fr1b_aws as L
    bad = launcher_path_problems(L, runs_dir)
    if bad:
        return False, "; ".join(bad)
    got = L.stage_closed(stage)
    if not (isinstance(got, tuple) and len(got) == 2):
        return False, "launch_fr1b_aws.stage_closed(%r) did not return (closed, why)" % stage
    return got[0] is True, str(got[1])


def require_closed(stages, runs_dir):
    """{stage: why} when every stage is closed, else SystemExit."""
    whys, problems = {}, []
    for st in stages:
        closed, why = stage_closed(st, runs_dir)
        if not closed:
            problems.append("stage %s is not closed (%s): the yield gate and each census run only on a closed stage "
                            "(PRESPEC section 8)" % (st, why))
        whys[st] = why
    if problems:
        _refuse(problems)
    return whys


# ------------------------------------------------------------------------------------------
# bound files: the frozen pre-spec, GATES.md and FR-1's two modules (PRESPEC sections 3 and 9)
def _prespec_line(path):
    """The words of PRESPEC.sha256's one line that isn't blank or a '#' comment, or [] (no file, or not one line)."""
    p = Path(path)
    if not p.is_file():
        return []
    lines = [ln for ln in p.read_text(encoding="ascii", errors="replace").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    return lines[0].split() if len(lines) == 1 else []


def prespec_bound_sha(path):
    """The SHA-256 PRESPEC.sha256 binds PRESPEC.md to, or None. FR-1's format: '#' comment lines, then one line
    '<sha256>  PRESPEC.md  <UTC time>'."""
    parts = _prespec_line(path)
    if len(parts) >= 2 and parts[1] == "PRESPEC.md" and re.fullmatch(r"[0-9a-f]{64}", parts[0]):
        return parts[0]
    return None


def freeze_day(path):
    """The freeze's UTC day: the date of the time on PRESPEC.sha256's line, which must read YYYY-MM-DDTHH:MM:SSZ as
    FR-1's does. None when the line binds no PRESPEC.md or has no such time."""
    parts = _prespec_line(path)
    if prespec_bound_sha(path) is None or len(parts) < 3:
        return None
    try:
        return datetime.strptime(parts[2], "%Y-%m-%dT%H:%M:%SZ").date()
    except ValueError:
        return None


def _utc_today():
    return datetime.now(timezone.utc).date()


def section9_sha(text, rel):
    """The SHA-256 PRESPEC.md section 9's table gives the file rel, or None (no row, or no 64-hex value yet)."""
    m = re.search(r"(?ms)^## 9\. .*?(?=^## |\Z)", text)
    if m is None:
        return None
    row = re.search(r"(?m)^\|\s*%s\b[^|\n]*\|\s*([0-9a-f]{64})\b" % re.escape(rel), m.group(0))
    return row.group(1) if row else None


def _module_origin(name):
    """The file module name is (or would be) imported from, without importing it, or None."""
    m = sys.modules.get(name)
    if m is not None:
        return getattr(m, "__file__", None)
    spec = importlib.util.find_spec(name)
    return spec.origin if spec is not None else None


def deviation_lines(path):
    """DEVIATIONS.md's lines as git and editors split them: at LF only, CRLF read as LF. Another character that
    str.splitlines breaks at (a form feed, NEL, U+2028 and the like) stays inside its line."""
    return Path(path).read_bytes().replace(b"\r\n", b"\n").decode("utf-8", "replace").split("\n")


def gate_deviation_rows(path):
    """DEVIATIONS.md's GATE_SHA256 rows -> [(sha256, row)]. A row is one whole line (deviation_lines) "GATE_SHA256 <64
    lowercase hex> <YYYY-MM-DD> <reason>" with a real date; row is that line with trailing blanks dropped. Any other
    line is not a row. [] when the file is missing."""
    p = Path(path)
    if not p.is_file():
        return []
    out = []
    for ln in deviation_lines(p):
        ln = ln.rstrip()
        m = DEVIATION_ROW.fullmatch(ln)
        if m is None:
            continue
        try:
            datetime.strptime(m.group(2), "%Y-%m-%d")
        except ValueError:
            continue
        out.append((m.group(1), ln))
    return out


def self_bound():
    """This file's LF SHA-256 against the frozen PRESPEC.md section 9 -> (row, problem). row is the DEVIATIONS.md
    GATE_SHA256 row naming this file's SHA-256 when section 9 holds another value, else None. problem is the
    refusal, or None. A row is in use only when it is the one row naming this file's SHA-256 and its date runs from
    the freeze day (freeze_day, PRESPEC.sha256's UTC time) to today UTC. Whether DEVIATIONS.md is committed at HEAD
    is bound_problems' check, since it needs git."""
    text = Path(PRESPEC_FILE).read_bytes().decode("utf-8", "replace")
    want, got = section9_sha(text, SELF_PATH), _sha_lf(SELF_FILE)
    if want is None:
        return None, "PRESPEC.md section 9 gives no SHA-256 for %s: the freeze fills it" % SELF_PATH
    if got == want:
        return None, None
    rows = [ln for sha, ln in gate_deviation_rows(DEVIATIONS_FILE) if sha == got]
    if not rows:
        return None, ("%s's LF SHA-256 (%s...) is not the one PRESPEC.md section 9 binds (%s...), and no row "
                      "'%s' of %s names it: a gate change after the freeze needs that dated row"
                      % (SELF_PATH, got[:12], want[:12], DEVIATION_ROW_FORM, DEVIATIONS_PATH))
    if len(rows) > 1:
        return None, ("%s names this gate's LF SHA-256 (%s...) in %d GATE_SHA256 rows: one row per change, so the "
                      "gate can't tell which to record" % (DEVIATIONS_PATH, got[:12], len(rows)))
    row = rows[0]
    day = datetime.strptime(DEVIATION_ROW.fullmatch(row).group(2), "%Y-%m-%d").date()
    start, today = freeze_day(PRESPEC_SHA_FILE), _utc_today()
    if start is None:
        return None, ("%s's line gives no UTC time (YYYY-MM-DDTHH:MM:SSZ), so the gate can't show that %s's row is "
                      "dated on or after the freeze: %s" % (PRESPEC_SHA_PATH, DEVIATIONS_PATH, row))
    if day < start:
        return None, ("%s's row is dated %s, before the freeze (%s UTC, PRESPEC.sha256): a gate change after the "
                      "freeze is dated the day of the change: %s" % (DEVIATIONS_PATH, day, start, row))
    if day > today:
        return None, ("%s's row is dated %s, after today (%s UTC): its date is the day of the change: %s"
                      % (DEVIATIONS_PATH, day, today, row))
    return row, None


def bound_problems(plan_path=None):
    """Refusals made first, before the launcher's stage_closed runs and before any result file is read: PRESPEC.md,
    PRESPEC.sha256 and GATES.md must exist, PRESPEC.md's LF SHA-256 must be the one PRESPEC.sha256 binds, this file's
    LF SHA-256 must be the one PRESPEC.md section 9 binds or one a GATE_SHA256 row of DEVIATIONS.md names (self_bound;
    DEVIATIONS.md must then equal its blob at HEAD), GATES.md, the plan read here (plan_path, by default plan.json),
    launch_fr1b_aws.py and fr1b_job.py must be at their section 9 LF SHA-256 with no row's route, fr1b_job and
    launch_fr1b_aws must be imported from this folder, screen_read.py and sealed_step.py must be FR-1's files at their
    bound SHA-256 (PRESPEC section 3: "imported unchanged"; section 9), e1_event.py, sustained_drop_v2.py and
    e1b_offline_gate.py must be at their section 9 SHA-256 (section 4: event reads go "through experiments/e1_event.py
    at its pinned SHA-256"), and twin_gate.py and fr1_job.py must be at their section 9 SHA-256, fr1_job imported
    from FR-1's folder."""
    plan_path = Path(plan_path) if plan_path is not None else ROOT / PLAN_PATH
    fail = []
    for f, rel in ((PRESPEC_FILE, PRESPEC_PATH), (GATES_FILE, GATES_PATH)):
        if not Path(f).is_file():
            fail.append("%s is missing: the verdict and the census record its LF SHA-256" % rel)
    frozen, row = False, None
    if not Path(PRESPEC_SHA_FILE).is_file():
        fail.append("%s is missing: the gate runs only on a frozen pre-spec (PRESPEC.md, status)" % PRESPEC_SHA_PATH)
    elif Path(PRESPEC_FILE).is_file():
        want = prespec_bound_sha(PRESPEC_SHA_FILE)
        if want is None:
            fail.append("%s holds no single '<sha256>  PRESPEC.md' line" % PRESPEC_SHA_PATH)
        elif _sha_lf(PRESPEC_FILE) != want:
            fail.append("PRESPEC.md's LF SHA-256 (%s...) is not the one PRESPEC.sha256 binds (%s...): the pre-spec "
                        "changed after its freeze, and a change goes to DEVIATIONS.md" % (_sha_lf(PRESPEC_FILE)[:12],
                                                                                         want[:12]))
        else:
            frozen = True
    if frozen:
        row, why = self_bound()
        if why:
            fail.append(why)
        text = Path(PRESPEC_FILE).read_bytes().decode("utf-8", "replace")
        plan_name = PLAN_PATH if plan_path.resolve() == (ROOT / PLAN_PATH).resolve() else _key(plan_path)
        # Section 9's other FR-1b rows. No DEVIATIONS.md row covers them: a change after the freeze leaves the gate
        # refusing.
        for rel, f, name, reads in (
                (GATES_PATH, GATES_FILE, GATES_PATH, "the verdict and the census apply its rules"),
                (PLAN_PATH, plan_path, plan_name, "rule (e) and the run list read its rows (section 9's %s)"
                 % PLAN_PATH),
                (LAUNCHER_PATH, LAUNCHER_FILE, LAUNCHER_PATH, "the gate calls its stage_closed, the closure rule, "
                 "and its read-only git helpers"),
                (JOB_PATH, JOB_FILE, JOB_PATH, "the verdict reads its FR1_TEMPLATE_SHA256, conditions and run ids")):
            want = section9_sha(text, rel)
            if want is None:
                fail.append("PRESPEC.md section 9 gives no SHA-256 for %s: the freeze fills it" % rel)
            elif not Path(f).is_file() or _sha_lf(f) != want:
                fail.append("%s's LF SHA-256 (%s...) is not the one PRESPEC.md section 9 binds (%s...): %s"
                            % (name, _sha_lf(f)[:12] if Path(f).is_file() else "missing", want[:12], reads))
    # the job modules the verdict reads in memory: fr1b_job from this folder, fr1_job from FR-1's
    for mod, want, name in ((J, JOB_FILE, "fr1b_job.py"), (J.fr1_job, ROOT / J.TEMPLATE_PATH, "fr1_job.py")):
        f = Path(mod.__file__).resolve()
        if f != Path(want).resolve():
            fail.append("%s was imported from another file (%s), not from %s"
                        % (name, _key(f), _key(Path(want).parent)))
    # the launcher, imported lazily: the file `import launch_fr1b_aws` gives (or gave) must be this folder's
    got = _module_origin("launch_fr1b_aws")
    if got is None or Path(got).resolve() != Path(LAUNCHER_FILE).resolve():
        fail.append("launch_fr1b_aws.py is imported from another file (%s), not from %s"
                    % (_key(got) if got else "none found", _key(Path(LAUNCHER_FILE).parent)))
    for mod, name in ((S, "screen_read.py"), (SS, "sealed_step.py")):
        f = Path(mod.__file__).resolve()
        if f != (FR1_DIR / name).resolve():
            fail.append("%s was imported from another file (%s), not from FR-1's folder" % (name, _key(f)))
        elif _sha_lf(f) != FR1_BOUND_SHA256[name]:
            fail.append("FR-1's %s is not its bound SHA-256 (PRESPEC section 9): it must be imported unchanged"
                        % name)
    for rel, sha in EXP_BOUND_SHA256.items():
        f = EXP_DIR / rel
        if not f.is_file():
            fail.append("experiments/%s is missing (PRESPEC section 9 binds it)" % rel)
        elif _sha_lf(f) != sha:
            fail.append("experiments/%s is not its bound SHA-256 (PRESPEC section 9): it must be read unchanged"
                        % rel)
    for name, rel in EXP_MODULES:
        got = _module_origin(name)
        if got is None or Path(got).resolve() != (EXP_DIR / rel).resolve():
            fail.append("%s is imported from another file (%s), not from experiments/"
                        % (rel, _key(got) if got else "none found"))
    for rel, sha in ROOT_BOUND_SHA256.items():
        f = ROOT / rel
        if not f.is_file():
            fail.append("%s is missing (PRESPEC section 9 binds it)" % rel)
        elif _sha_lf(f) != sha:
            fail.append("%s is not its bound SHA-256 (PRESPEC section 9): the sealed step and the job module read it "
                        "from the working tree, so it must be the file the runs launched under" % rel)
    if row is not None and not fail:
        # The row the verdict and the census record, and the gate it names, must be committed. Asked only once every
        # other bound file passes, so the launcher's git helper runs only from the launcher section 9 binds.
        import launch_fr1b_aws as L
        for rel, f, what in (
                (DEVIATIONS_PATH, DEVIATIONS_FILE, "the GATE_SHA256 row the verdict and the census record"),
                (SELF_PATH, SELF_FILE, "the gate a GATE_SHA256 row names")):
            why = at_head_problem(L, rel, f, what, row)
            if why:
                fail.append(why)
    return fail


def at_head_problem(L, rel, f, what, rows):
    """None when file f's bytes equal rel's blob at HEAD (CRLF read as LF), else the refusal. Read-only git through
    the launcher."""
    b = L.blob("HEAD", rel)
    if b is None:
        return "%s is not committed at HEAD: %s must be committed first (%s)" % (rel, what, rows)
    if b.replace(b"\r\n", b"\n") != Path(f).read_bytes().replace(b"\r\n", b"\n"):
        return "%s differs from its blob at HEAD: %s must be committed as read (%s)" % (rel, what, rows)
    return None


def launch_files(L, sha, plan):
    """-> (files, problems): the files launch_fr1b_aws.guards() compares with their blobs at --commit, its executed
    set, at commit sha. That is the job's import closure there (L.import_closure), FR-1's template, E1b's lock and
    twin gate, the launcher's LAUNCHER, JOB_MODULE, FR1_LAUNCHER, REGISTRY, SCREEN_READ, PLAN_PATH, EVENT_FILES and
    ANALYSIS_FILES, and the plan's gate file. GATES.md, this file and fr1b_job.py are added by name too. A launcher
    without one of those names, or a closure with no file, is a problem, never a skip."""
    fail = []
    files = {J.TEMPLATE_PATH, J.LOCK_PATH, J.GATE_PATH, PLAN_PATH, GATES_PATH, SELF_PATH, JOB_PATH}
    for attr in LAUNCH_FILE_NAMES:
        v = getattr(L, attr, None)
        if isinstance(v, str):
            files.add(v)
        else:
            fail.append("launch_fr1b_aws has no %s, so the gate can't compare the files guards() compared" % attr)
    for attr in LAUNCH_FILE_SETS:
        v = getattr(L, attr, None)
        if isinstance(v, (tuple, list, frozenset, set)) and all(isinstance(x, str) for x in v):
            files |= set(v)
        else:
            fail.append("launch_fr1b_aws has no %s, so the gate can't compare the files guards() compared" % attr)
    closure = getattr(L, "import_closure", None)
    found = list(closure(sha)) if callable(closure) else []
    if not found:
        fail.append("no flightrecorder module of the job's import closure is committed at %s" % sha[:12])
    files |= set(found)
    gate_file = plan.get("gate_file") if isinstance(plan, dict) else None
    if isinstance(gate_file, str) and gate_file.startswith("experiments/"):
        files.add(gate_file)
    return files, fail


def commit_problems(plan_path, recs, stages, skip_self=False):
    """Refusals at the git_commit of every launch record of the covered stages, each commit checked once. The plan
    read here must be plan.json as committed there: rule (e) reads its row, and the launcher read that blob at
    --commit. Every file guards() compared at --commit (launch_files) must equal its blob there in the working tree,
    so the gates, the gate code, the closure rule and the job modules applied now are the ones the runs launched
    under. skip_self (a GATE_SHA256 row of DEVIATIONS.md is in use) skips this file's own comparison only. The job
    there must be E1b's job plus the FR1 blocks (launch_fr1b_aws.e1b_identity_problems). Each is a property of the
    repository, not of a run, so it refuses and never excludes runs. Read-only git through the launcher."""
    import launch_fr1b_aws as L
    data = Path(plan_path).read_bytes().replace(b"\r\n", b"\n")
    plan = json.loads(data.decode("utf-8"))
    fail, seen = [], set()
    for r in recs:
        if r.get("stage") not in stages:
            continue
        sha = r.get("git_commit")
        if not (isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{40}", sha)):
            fail.append("launch record %s has no 40-hex git_commit" % r.get("run_id"))
            continue
        if sha in seen:
            continue
        seen.add(sha)
        rid = r.get("run_id")
        b = L.blob(sha, PLAN_PATH)
        if b is None:
            fail.append("%s is not committed at %s, which launch record %s names" % (PLAN_PATH, sha[:12], rid))
        elif b.replace(b"\r\n", b"\n") != data:
            fail.append("the plan read here (%s) is not %s at %s, which launch record %s was launched from"
                        % (_key(plan_path), PLAN_PATH, sha[:12], rid))
        files, bad = launch_files(L, sha, plan)
        fail += ["at %s, which launch record %s names: %s" % (sha[:12], rid, p) for p in bad]
        if skip_self:
            files.discard(SELF_PATH)
        for rel in sorted(files):
            why = L.same_as_commit(rel, sha)
            if why:
                fail.append("%s against launch record %s's git_commit: %s. Every file the launcher compared at "
                            "--commit must be the one its runs launched under" % (rel, rid, why))
        for p in L.e1b_identity_problems(sha):
            fail.append("at %s, which launch record %s names: %s" % (sha[:12], rid, p))
    return fail


# ------------------------------------------------------------------------------------------
# provenance: FR-1b's rule (e) in gate (c4)
def provenance_problems(top, rec, row, stage):
    """FR-1b's rule (e) (GATES.md section 4.2, gate (c4)), as a list of reasons (empty = pass). The run's fields must
    be its plan.json row, its template_sha256 fr1_job.py's bound SHA-256, and its provenance its launch record's.
    Reads git blobs through the launcher, read-only. The checks of the repository at the launch commit (GATES.md
    there, E1b's job identity) are commit_problems', which refuses: a run whose git_commit is its launch record's
    passed them, and a run whose git_commit isn't already fails here."""
    import launch_fr1b_aws as L
    arm, task, seed, m, s, k = row
    rid = J.run_id(arm, task, seed, m, s, k)
    fail = []
    want = {"run_id": rid, "stage": stage, "arm": arm, "task": task, "seed": seed, "spike_mult": m,
            "spike_start": s, "spike_len": k}
    for key, v in want.items():
        if top.get(key) != v:
            fail.append("%s is not the plan's %r" % (key, v))
    if top.get("template_sha256") != J.FR1_TEMPLATE_SHA256:
        fail.append("template_sha256 is not fr1_job.py's bound SHA-256 (%s...)" % J.FR1_TEMPLATE_SHA256[:12])
    if rec is None:
        return fail + ["no launch record"]
    for f in ("git_commit", "package_sha256", "template_sha256", "lock_sha256", "gate_sha256"):
        if top.get(f) != rec.get(f):
            fail.append("%s differs from its launch record" % f)
    if top.get("job_file_sha256") != rec.get("job_sha256"):
        fail.append("job_file_sha256 differs from the launch record's job_sha256")
    sha = top.get("git_commit")
    if not isinstance(sha, str) or L.resolve(sha) != sha:
        return fail + ["git_commit is not a commit of this repository"]
    checks = ((L.blob(sha, J.TEMPLATE_PATH), "template_sha256"), (L.blob(L.E1B_COMMIT, J.LOCK_PATH), "lock_sha256"),
              (L.blob(L.E1B_COMMIT, J.GATE_PATH), "gate_sha256"))
    for data, f in checks:
        if data is None or hashlib.sha256(data).hexdigest() != top.get(f):
            fail.append("%s is not the pinned file's" % f)
    revs = pinned_revisions()
    if top.get("revisions") != revs:
        fail.append("revisions are not the pinned ones")
    if top.get("snapshots") != revs:
        fail.append("snapshots are not the pinned revisions")
    fail += S.config_problems(top)
    return fail


# ------------------------------------------------------------------------------------------
# per run
def cell_of(arm, strict_onset, lenient_onset, s):
    """A healthy scored run -> (cell, subtype, onset_before_spike). Onsets are ints, -1 for no event (PRESPEC
    section 4)."""
    fired = strict_onset is not None and strict_onset >= 0
    if arm == ARM_TWIN:
        if not fired:
            return "PS", None, None
        if strict_onset <= s:
            return "early", None, None
        broad = lenient_onset is not None and lenient_onset >= s + EVENT_MIN_AFTER_SPIKE
        return "LD", ("broad" if broad else "format-type"), None
    if arm == ARM_EXPLOIT:
        if not fired:
            return "EPS", None, None
        return "EPD", None, strict_onset <= s
    raise ValueError("arm %r is neither %s nor %s" % (arm, ARM_TWIN, ARM_EXPLOIT))


def run_gates(row, stage, rec, rc, last_step, summ, bits, prov):
    """One planned run -> its run object (PRESPEC section 6 keys, without hours and pre_spike_equal, which the caller
    fills). summ: screen_read summary or None; bits: sealed_step.bits or None; prov: provenance_problems or None."""
    arm, task, seed, m, s, k = row
    out = {"run_id": J.run_id(arm, task, seed, m, s, k), "stage": stage, "condition": J.condition_of(m, s, k),
           "arm": arm, "task": task, "seed": seed, "class": None, "max_step": last_step,
           "health": {"e": None, "c1": None, "c2": None, "c4": None}, "c4_reason": None, "healthy": False,
           "strict_onset": None, "lenient_onset": None, "cell": None, "subtype": None, "onset_before_spike": None,
           "excluded_reason": None, "pre_spike_equal": None, "hours": None, "hours_lower": None,
           "hours_source": None}
    abort = summ.get("abort_kind") if summ else None
    if rec is None:
        out.update({"class": "not_run", "cell": "excluded", "excluded_reason": "not run: not launched"})
        return out
    if abort in BUILD_LABELS:
        out.update({"class": "build_failure", "cell": "excluded",
                    "excluded_reason": "build failure: abort labelled %s" % abort})
        return out
    if last_step is None or last_step < s + REACHED_AFTER_SPIKE:
        out.update({"class": "not_run", "cell": "excluded",
                    "excluded_reason": "not run: never logged row %d, the first row after a spiked update (largest "
                                       "STEP line %s)" % (s + REACHED_AFTER_SPIKE, last_step)})
        return out
    out["class"] = "scored"
    have = summ is not None and summ.get("status") != "unreadable"
    h = out["health"]
    h["e"] = bool(have and summ["lr_check"]["ok"])
    h["c1"] = bool(have and rc == 0 and summ.get("status") == "complete" and summ.get("n_log_rows") == STEPS
                   and summ.get("abort_kind") is None)
    wf = summ.get("weights_finite") if have else None
    h["c2"] = bool(isinstance(wf, dict) and wf.get("ok"))
    c4_why = []
    if not have:
        c4_why.append("no readable result file")
    else:
        if summ.get("exclusion"):
            c4_why.append("E1b exclusion %s" % summ["exclusion"].split(" ")[0])
        if not bits or bits.get("rule_d") != "pass":
            c4_why.append("E1b exclusion (d)")
        if not bits or bits.get("rule_f") != "pass":
            c4_why.append("E1b exclusion (f)")
        if prov is None or prov:
            c4_why.append("FR-1b rule (e): %s" % ("; ".join(prov) if prov else "not checked"))
    h["c4"] = not c4_why
    out["c4_reason"] = "; ".join(c4_why) if c4_why else None
    out["healthy"] = all(h[g] for g in ("e", "c1", "c2", "c4"))
    if have:
        ev, evl = summ.get("strict_event"), summ.get("lenient_event")
        out["strict_onset"] = -1 if ev is None else int(ev)
        out["lenient_onset"] = -1 if evl is None else int(evl)
    if not out["healthy"]:
        failed = [g for g in ("e", "c1", "c2", "c4") if not h[g]]
        out["cell"] = "excluded"
        out["excluded_reason"] = "not healthy: failed %s%s" % (
            ", ".join("(%s)" % g for g in failed), "; %s" % out["c4_reason"] if out["c4_reason"] else "")
        return out
    out["cell"], out["subtype"], out["onset_before_spike"] = cell_of(arm, out["strict_onset"], out["lenient_onset"], s)
    return out


def run_hours(rec, hours, n_on_instance, sources=None):
    """Measured hours of one run -> (upper, lower, source), or (None, None, None) while its instance has no final
    hours. FR-1's rule: "end" gives lower = upper; "bound" keeps the last running measurement as the lower bound;
    any other or missing source gives lower = 0 and source None."""
    if rec is None:
        return None, None, None
    iid = rec.get("instance_id")
    h = hours.get(iid) if isinstance(hours, dict) else None
    if not isinstance(h, dict) or not h.get("final") or h.get("hours") is None:
        return None, None, None
    n = max(1, n_on_instance.get(iid, 1))
    up = float(h["hours"]) / n
    src = (sources or {}).get(iid) if isinstance(sources, dict) else None
    kind = src.get("source") if isinstance(src, dict) else None
    if kind == "end":
        return up, up, "end"
    if kind == "bound":
        lo = src.get("lower_hours")
        lo = float(lo) / n if isinstance(lo, (int, float)) and not isinstance(lo, bool) else 0.0
        return up, min(lo, up), "bound"
    return up, 0.0, None


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return a == b
    return (math.isnan(fa) and math.isnan(fb)) or fa == fb


def fill_pre_spike_equal(objs, pre):
    """pre_spike_equal for yield runs: hidden rows 0..99 equal to the unit's other-condition run. pre[run_id] is the
    tuple of those rows, or None. Reported, never gating (PRESPEC section 4)."""
    units = {}
    for r in objs:
        if r["stage"] == YIELD:
            units.setdefault((r["arm"], r["task"], r["seed"]), {})[r["condition"]] = r
    for unit in units.values():
        for c, r in unit.items():
            others = [o for oc, o in unit.items() if oc != c]
            a = pre.get(r["run_id"])
            if len(others) != 1 or a is None or pre.get(others[0]["run_id"]) is None:
                r["pre_spike_equal"] = None
                continue
            b = pre[others[0]["run_id"]]
            r["pre_spike_equal"] = len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))


# ------------------------------------------------------------------------------------------
# plan and records
def plan_rows(plan, stage, condition=None):
    """plan.json's rows for stage -> [(arm, task, seed, m, s, k)], each checked with fr1b_job.validate_run and named
    I1 or I2 by fr1b_job.condition_of. Supply and extension take runs_by_condition[condition]."""
    st = plan.get("stages", {}).get(stage) if isinstance(plan, dict) else None
    if not isinstance(st, dict):
        _refuse(["%s has no stage %s" % (PLAN_PATH, stage)])
    if stage == YIELD:
        raw = st.get("runs")
    else:
        if condition not in CONDITIONS:
            _refuse(["stage %s needs the supplied condition, not %r" % (stage, condition)])
        raw = (st.get("runs_by_condition") or {}).get(condition)
    if not isinstance(raw, list) or not raw:
        _refuse(["%s lists no runs for stage %s%s" % (PLAN_PATH, stage, "" if stage == YIELD else " " + condition)])
    rows, seen = [], set()
    for i, e in enumerate(raw):
        if not isinstance(e, (list, tuple)) or len(e) != 6:
            _refuse(["%s stage %s run %d is not [arm, task, seed, m, s, k]" % (PLAN_PATH, stage, i)])
        arm, task, seed, m, s, k = e
        try:
            m, s, k = J.validate_run(arm, task, seed, stage, m, s, k)
            cond = J.condition_of(m, s, k)
        except ValueError as err:
            _refuse(["%s stage %s run %d: %s" % (PLAN_PATH, stage, i, err)])
        if cond is None or (condition is not None and cond != condition):
            _refuse(["%s stage %s run %d: spike (%g, %d, %d) is not condition %s" % (PLAN_PATH, stage, i, m, s, k,
                                                                                    condition or "I1 or I2")])
        rid = J.run_id(arm, task, seed, m, s, k)
        if rid in seen:
            _refuse(["%s stage %s lists %s twice" % (PLAN_PATH, stage, rid)])
        seen.add(rid)
        rows.append((arm, task, seed, m, s, k))
    return rows


def load_records(runs_dir):
    """(launch records with an instance id, hours, sources) from runs_dir."""
    runs_dir = Path(runs_dir)
    recs = _load_json(runs_dir / "launches.json", [])
    if not isinstance(recs, list):
        _refuse(["launches.json is not a list of launch records"])
    hours = _load_json(runs_dir / "instance_hours.json", {})
    sources = _load_json(runs_dir / "instance_hours_source.json", {})
    return [r for r in recs if isinstance(r, dict) and r.get("instance_id")], hours, sources


def record_problems(recs, stage_rows):
    """Launch records of the covered stages that the plan rows don't explain, or a run id launched twice."""
    want = {(st, J.run_id(*row)) for st, row in stage_rows}
    stages = {st for st, _ in stage_rows}
    fail, seen = [], set()
    for r in recs:
        st = r.get("stage")
        if st not in stages:
            continue
        key = (st, r.get("run_id"))
        if key not in want:
            fail.append("launch record %s of stage %s is not a planned run of this verdict or census" % (key[1], st))
        if key in seen:
            fail.append("%s has two launch records: a run id launches at most once" % key[1])
        seen.add(key)
    return fail


def accept_absent_rows(path):
    """DEVIATIONS.md's ACCEPT_ABSENT rows -> ([(run_id, day, row)], problems), in the file's order. A row is one whole
    line (deviation_lines) "ACCEPT_ABSENT <run_id> <YYYY-MM-DD> <reason>" from its first character, with a real date;
    row is that line with its trailing blanks dropped. A line that tries to be a row (ACCEPT_TRY) but isn't one, or a
    row-shaped line without a real date, is a problem. ([], []) when the file is missing."""
    p = Path(path)
    if not p.is_file():
        return [], []
    rows, fail = [], []
    for ln in deviation_lines(p):
        ln = ln.rstrip()
        m = ACCEPT_ROW.fullmatch(ln)
        if m is None and not ACCEPT_TRY.match(ln):
            continue
        day = None
        if m is not None:
            try:
                day = datetime.strptime(m.group(2), "%Y-%m-%d").date()
            except ValueError:
                pass
        if day is None:
            fail.append("%s holds a line that tries to be a row '%s' and isn't one, with one word for the run id, a "
                        "real date and a reason, from the line's first character: %s"
                        % (DEVIATIONS_PATH, ACCEPT_ROW_FORM, ln))
            continue
        rows.append((m.group(1), day, ln))
    return rows, fail


def absent_cases(status, labels=(), unreadable=False):
    """The failed uploads decision 3 refuses without a row, from a status copy, the abort labels of the run's job.log
    (abort_labels) and whether screen_read.load reads its result file as unreadable (result_unreadable):
    "s3_job_log": "absent" while rc is an integer or "stalled" (the user data uploads job.log once the job has
    exited), or while rc is "interrupted" and step is an integer (widening (c) of 2026-12-18: finish() puts job.log on
    the run it interrupts, and an integer step means the job had opened it); "s3_result_json": "absent" while rc is 0
    (the job writes result.json before it exits 0), or while a label is lr-check-setup or lr-check, at any rc
    (widening (e): the job prints that line right after it writes result.json); rc "lost" with "s3_result_json":
    "present" and "s3_job_log": "absent" (widening (f): only the end-of-run path puts result.json, and it puts job.log
    next); "s3_result_json": "present" while the file is unreadable, at any rc (widening (h): a kill or a failed
    write inside the job's json.dump leaves a cut file, which the end-of-run put uploads). Each case names a label,
    never abort text or load's error. [] for any other status, a missing one included."""
    if not isinstance(status, dict):
        return []
    rc, step, out = status.get("rc"), status.get("step"), []
    log_absent = status.get(S3_LOG_KEY) == S3_RESULT_ABSENT
    result_absent = status.get(S3_RESULT_KEY) == S3_RESULT_ABSENT
    if log_absent and (type(rc) is int or rc == STALLED_RC):
        out.append("%s %r with rc %r" % (S3_LOG_KEY, S3_RESULT_ABSENT, rc))
    elif log_absent and rc == INTERRUPTED_RC and type(step) is int:
        out.append("%s %r with rc %r and step %d" % (S3_LOG_KEY, S3_RESULT_ABSENT, rc, step))
    if result_absent and type(rc) is int and rc == 0:
        out.append("%s %r with rc %r" % (S3_RESULT_KEY, S3_RESULT_ABSENT, rc))
    built = [x for x in labels if x in BUILD_LABELS]
    if result_absent and built:
        out.append("%s %r with rc %r while its job.log has an abort labelled %s"
                   % (S3_RESULT_KEY, S3_RESULT_ABSENT, rc, built[0]))
    if rc == LOST_RC and status.get(S3_RESULT_KEY) == S3_PRESENT and log_absent:
        out.append("rc %r with %s %r and %s %r" % (rc, S3_RESULT_KEY, S3_PRESENT, S3_LOG_KEY, S3_RESULT_ABSENT))
    if status.get(S3_RESULT_KEY) == S3_PRESENT and unreadable:
        out.append("%s %r with rc %r while its collected result.json is unreadable" % (S3_RESULT_KEY, S3_PRESENT, rc))
    return out


def upload_cases(runs_dir, stage, rid):
    """absent_cases for one launched run of stage: its status copy; only while that records "s3_result_json":
    "absent", the abort labels of its collected job.log (decision (e)); and only while it records "present", whether
    screen_read.load reads its collected result file as unreadable (decision (h)). The verdict and the census both
    read a run here (absent_upload_problems), so they ask for rows for the same runs."""
    sdir = Path(runs_dir) / stage
    status = read_status(sdir / "status" / (rid + ".json"))
    s3 = status.get(S3_RESULT_KEY) if isinstance(status, dict) else None
    labels = abort_labels(sdir / "logs" / (rid + ".log")) if s3 == S3_RESULT_ABSENT else ()
    return absent_cases(status, labels, s3 == S3_PRESENT and result_unreadable(sdir / (rid + ".json")))


def absent_upload_problems(runs_dir, stage_rows, recs):
    """The main session's decision 3 (X3) -> (problems, [(stage, run_id, row)] in use, in DEVIATIONS.md's order).
    A launched run of stage_rows whose status copy, job.log's abort label or unreadable result file shows a failed
    upload (upload_cases) refuses unless DEVIATIONS.md holds its ACCEPT_ABSENT row. Every row must name such a run,
    once, and be dated from the freeze day to today UTC. While a row is in use DEVIATIONS.md must equal its blob at
    HEAD. Reads status copies, job.log's abort labels, DEVIATIONS.md and, through screen_read.load, only whether each
    result file a status copy records as "present" is readable."""
    runs_dir = Path(runs_dir)
    launched = {(r.get("stage"), r.get("run_id")) for r in recs}
    need = {}
    for st, row in stage_rows:
        rid = J.run_id(*row)
        if (st, rid) in launched:
            cases = upload_cases(runs_dir, st, rid)
            if cases:
                need[rid] = (st, cases)
    rows, fail = accept_absent_rows(DEVIATIONS_FILE)
    named = {}
    for rid, _, ln in rows:
        named.setdefault(rid, []).append(ln)
    start, today = (freeze_day(PRESPEC_SHA_FILE), _utc_today()) if rows else (None, None)
    in_use, told = [], set()
    for rid, day, ln in rows:
        if len(named[rid]) > 1:
            if rid not in told:
                told.add(rid)
                fail.append("%s has %d ACCEPT_ABSENT rows for %s: one row per run, so the gate can't tell which to "
                            "record" % (DEVIATIONS_PATH, len(named[rid]), rid))
        elif rid not in need:
            fail.append("%s's row names %s, which has no failed upload the gate refuses (a launched run of this "
                        "verdict or census whose status copy records %s 'absent' with an integer or %r rc, or with "
                        "rc %r and an integer step, or %s 'absent' with rc 0 or while its job.log has an abort "
                        "labelled %s, or rc %r with %s 'present' and %s 'absent', or %s 'present' while its "
                        "collected result.json is unreadable): fix the run id or delete the row: %s"
                        % (DEVIATIONS_PATH, rid, S3_LOG_KEY, STALLED_RC, INTERRUPTED_RC, S3_RESULT_KEY,
                           " or ".join(BUILD_LABELS), LOST_RC, S3_RESULT_KEY, S3_LOG_KEY, S3_RESULT_KEY, ln))
        elif start is None:
            fail.append("%s's line gives no UTC time (YYYY-MM-DDTHH:MM:SSZ), so the gate can't show that %s's row is "
                        "dated on or after the freeze: %s" % (PRESPEC_SHA_PATH, DEVIATIONS_PATH, ln))
        elif day < start:
            fail.append("%s's row is dated %s, before the freeze (%s UTC, PRESPEC.sha256): a row is dated the day it "
                        "is written: %s" % (DEVIATIONS_PATH, day, start, ln))
        elif day > today:
            fail.append("%s's row is dated %s, after today (%s UTC): a row is dated the day it is written: %s"
                        % (DEVIATIONS_PATH, day, today, ln))
        else:
            in_use.append((need[rid][0], rid, ln))
    for rid, (st, cases) in need.items():
        if rid not in named:
            fail.append("%s (stage %s) has a failed upload: its status copy records %s. Classed as before, it could "
                        "change the verdict or the census unseen, so the gate refuses unless %s holds a row '%s' for "
                        "it, committed (the main session's decision of 2026-12-13, widened on 2026-12-18)"
                        % (rid, st, " and ".join(cases), DEVIATIONS_PATH, ACCEPT_ROW_FORM))
    if in_use and not fail:
        import launch_fr1b_aws as L
        why = at_head_problem(L, DEVIATIONS_PATH, DEVIATIONS_FILE, "the ACCEPT_ABSENT rows the verdict and the census "
                              "record", "; ".join(ln for _, _, ln in in_use))
        if why:
            fail.append(why)
    return fail, in_use


def accepted_drift_problems(v, accepted):
    """The census's ACCEPT_ABSENT rows for yield runs must be the verdict's "accepted_absent" (none when it has no
    such key)."""
    then = v.get(ACCEPT_KEY, [])
    now = [ln for st, _, ln in accepted if st == YIELD]
    if then != now:
        return ["the ACCEPT_ABSENT rows for yield runs (%s) are not %s's %s (%s): the census records the rows the "
                "verdict applied" % ("; ".join(now) or "none", VERDICT_NAME, ACCEPT_KEY,
                                     "; ".join(map(str, then)) if isinstance(then, list) else repr(then))]
    return []


def score_rows(runs_dir, stage_rows, recs, hours, sources, sealed, provenance):
    """Every planned run of stage_rows -> (run objects, extras, inputs_sha256 part, problems). Result files are read
    only through screen_read.load and sealed_step.bits."""
    runs_dir = Path(runs_dir)
    by_id = {(r.get("stage"), r["run_id"]): r for r in recs if r.get("run_id")}
    n_on = {}
    for r in recs:
        n_on[r["instance_id"]] = n_on.get(r["instance_id"], 0) + 1
    manifests, objs, extras, inputs, problems, pre = {}, [], {}, {}, [], {}
    for stage in dict.fromkeys(st for st, _ in stage_rows):
        # Every file a covered stage's manifest lists must be on disk and be a covered planned run's result file,
        # job.log, status copy or boot.log, so a collected file can't drop out of the verdict, the census or
        # inputs_sha256 unseen
        sdir, mp = runs_dir / stage, runs_dir / stage / "MANIFEST.sha256"
        manifests[stage] = read_manifest(mp)
        if mp.is_file():
            inputs[_key(mp, runs_dir)] = _sha(mp)
        elif any(r.get("stage") == stage for r in recs):
            problems.append("%s/MANIFEST.sha256 is missing, but stage %s has launch records: --collect writes it"
                            % (stage, stage))
        planned = {pat % J.run_id(*row): kind for st, row in stage_rows if st == stage for kind, pat in MANIFEST_NAMES}
        for name in sorted(manifests[stage]):
            if name not in planned:
                problems.append("%s/MANIFEST.sha256 lists %s, which is not a planned run's file of this verdict or "
                                "census" % (stage, name))
            elif not (sdir / name).is_file():
                problems.append("%s is listed in %s/MANIFEST.sha256 but is not on disk: a collected file can't drop "
                                "out of the verdict or the census" % (name, stage))
            elif planned[name] == "boot" and _sha(sdir / name) != manifests[stage][name]:
                problems.append("%s is not in %s/MANIFEST.sha256 with this SHA-256" % (name, stage))
    for stage, row in stage_rows:
        sdir = runs_dir / stage
        rid = J.run_id(*row)
        rec = by_id.get((stage, rid))
        status_p, log_p, res = sdir / "status" / (rid + ".json"), sdir / "logs" / (rid + ".log"), sdir / (rid + ".json")
        status = read_status(status_p)
        rc = status.get("rc") if status is not None else None
        # A job.log that isn't on disk is an input gap unless S3 never held one: it must not drop a run to not_run
        s3_log = status.get(S3_LOG_KEY) if status is not None else None
        if rec is None:
            for p, what in ((log_p, "a job.log"), (status_p, "a status copy")):
                if p.is_file():
                    problems.append("%s has %s (%s/%s) but no launch record" % (rid, what, p.parent.name, p.name))
        elif not log_p.is_file() and s3_log != S3_RESULT_ABSENT:
            problems.append("%s (rc %r) has no job.log in %s/logs/, and its status copy doesn't record %s %r (it "
                            "holds %r): run --collect again" % (rid, rc, stage, S3_LOG_KEY, S3_RESULT_ABSENT, s3_log))
        elif log_p.is_file() and s3_log == S3_RESULT_ABSENT:
            problems.append("%s is on disk, but its status copy records %s %r: the file didn't come from S3 through "
                            "--collect" % (log_p.name, S3_LOG_KEY, S3_RESULT_ABSENT))
        if rec is not None:
            h = run_hours(rec, hours, n_on, sources)[0]
            if rc is None and h is None:
                problems.append("%s has no final rc and no final instance hours: run --status and --collect" % rid)
            elif h is None:
                problems.append("%s: its instance has no final measured hours: run --status" % rid)
            # An uncollected result file is an input gap, not a run property: it must not drop the run to (c1)
            s3 = status.get(S3_RESULT_KEY) if status is not None else None
            if not res.is_file() and s3 != S3_RESULT_ABSENT:
                problems.append("%s (rc %r) has no result file in %s/, and its status copy doesn't record %s %r (it "
                                "holds %r): run --collect again"
                                % (rid, rc, stage, S3_RESULT_KEY, S3_RESULT_ABSENT, s3))
            elif res.is_file() and s3 == S3_RESULT_ABSENT:
                problems.append("%s is on disk, but its status copy records %s %r: the file didn't come from S3 "
                                "through --collect" % (res.name, S3_RESULT_KEY, S3_RESULT_ABSENT))
        summ = bits = prov = None
        if res.is_file():
            if rec is None:
                problems.append("%s has a result file but no launch record" % res.name)
            run, sha, _, err = S.load(res)           # allowlisted fields only, one file in memory at a time
            inputs[_key(res, runs_dir)] = sha
            if manifests[stage].get(res.name) != sha:
                problems.append("%s is not in %s/MANIFEST.sha256 with this SHA-256" % (res.name, stage))
            if run is None:
                summ = {"status": "unreadable", "error": err}
            else:
                summ = S.summarize(run, sha, res)
                top = dict(run["top"])
                hid = S.field(run, "log", "hidden")
                pre[rid] = tuple(hid[:PRE_SPIKE_ROWS]) if len(hid) >= PRE_SPIKE_ROWS else None
                del run
                try:
                    bits = sealed(res)
                except SS.InfrastructureError as e:
                    problems.append("%s: the sealed step could not run (%s). An environment error, not a property "
                                    "of the run: fix it (for example `uv python install <the run's versions.python>`) "
                                    "and run yield_gate.py again; nothing was written" % (res.name, e))
                    bits = None
                if bits is not None and bits.get("sha256") != sha:
                    problems.append("%s changed between screen_read and the sealed step" % res.name)
                prov = provenance(top, rec, row, stage)
        for p, kind in ((status_p, "status"), (log_p, "log")):
            if p.is_file():
                h = inputs[_key(p, runs_dir)] = _sha(p)
                if manifests[stage].get(MANIFEST_NAME[kind] % rid) != h:
                    problems.append("%s is not in %s/MANIFEST.sha256 with this SHA-256"
                                    % (MANIFEST_NAME[kind] % rid, stage))
        last = last_step_line(log_p)
        obj = run_gates(row, stage, rec, rc, last, summ, bits, prov)
        obj["hours"], obj["hours_lower"], obj["hours_source"] = run_hours(rec, hours, n_on, sources)
        objs.append(obj)
        extras[obj["run_id"]] = {"launched": rec is not None, "rc": rc,
                                 "abort": summ.get("abort_kind") if summ else None}
    fill_pre_spike_equal(objs, pre)
    return objs, extras, inputs, problems


# ------------------------------------------------------------------------------------------
# per condition and the decision
def condition_verdicts(objs):
    """Per condition, over its scored yield twins: S_c, Y_c, Yf_c, Yb_c, the mean hours, (d) and the state."""
    out = {}
    for c, (m, s, k) in CONDITIONS.items():
        rs = [r for r in objs if r["condition"] == c and r["arm"] == ARM_TWIN and r["stage"] == YIELD]
        scored = [r for r in rs if r["class"] == "scored"]
        ld = [r for r in scored if r["cell"] == "LD"]
        yf = sum(1 for r in ld if r["subtype"] == "format-type")
        yb = sum(1 for r in ld if r["subtype"] == "broad")
        up = [r["hours"] for r in scored]
        lo = [r["hours_lower"] for r in scored]
        mean_h = sum(up) / len(up) if up and None not in up else None
        mean_lo = sum(lo) / len(lo) if lo and None not in lo else None
        if mean_h is not None and mean_h <= D_MAX_HOURS + 1e-12:
            d = True
        elif mean_lo is not None and mean_lo > D_MAX_HOURS + 1e-12:
            d = False
        else:
            d = None
        n_s, n_y = len(scored), len(ld)
        if n_s < S_MIN:
            state = "unscored"
        elif n_y >= Y_MIN and d is True:
            state = "pass"
        elif n_y >= Y_MIN and d is None:
            state = "unmeasured"
        else:
            state = "fail"
        out[c] = {"spike_mult": m, "spike_start": s, "spike_len": k, "planned": len(rs), "S_c": n_s, "Y_c": n_y,
                  "Yf_c": yf, "Yb_c": yb, "Y_share": (n_y / n_s) if n_s else None,
                  "Yb_share": (yb / n_s) if n_s else None, "mean_hours": mean_h, "mean_hours_lower": mean_lo,
                  "d": d, "state": state}
    return out


def decide(objs, conds):
    """-> (decision, supplied_condition, reason), PRESPEC section 5's rules 1 to 5, first match wins."""
    if any(r["class"] == "build_failure" for r in objs if r["stage"] == YIELD):
        return ("STOP AND ASK", None, "rule 1: a run aborted with an lr-check label, so the spike was not delivered "
                "as baked (a build failure)")
    states = {c: conds[c]["state"] for c in CONDITIONS}
    if all(st == "unscored" for st in states.values()):
        return "STOP AND ASK", None, "rule 2: both conditions are unscored (fewer than %d scored twins)" % S_MIN
    passing = [c for c in CONDITIONS if states[c] == "pass"]
    open_ = [c for c in CONDITIONS if states[c] in ("unscored", "unmeasured")]
    if not passing and open_:
        return ("STOP AND ASK", None, "rule 3: no condition passes, and %s %s unscored or unmeasured"
                % (" and ".join(open_), "is" if len(open_) == 1 else "are"))
    if not passing:
        return "STOP", None, "rule 4: no condition passes"
    if len(passing) == 1:
        return "SUPPLY", passing[0], "rule 5: %s is the passing condition" % passing[0]
    share = {c: Fraction(conds[c]["Y_c"], conds[c]["S_c"]) for c in passing}
    best = max(share.values())
    top = [c for c in passing if share[c] == best]
    if len(top) == 1:
        return "SUPPLY", top[0], "rule 5: both pass; %s has the larger Y_c / S_c" % top[0]
    return ("SUPPLY", TIE_CONDITION, "rule 5: both pass with equal Y_c / S_c (%s); %s wins the tie"
            % (best, TIE_CONDITION))


def count_cells(objs):
    """{condition: {"judgegate": {LD, LD_format, LD_broad, PS, early, excluded}, "judge": {EPD, EPS, excluded}}}."""
    counts = {c: {ARM_TWIN: {"LD": 0, "LD_format": 0, "LD_broad": 0, "PS": 0, "early": 0, "excluded": 0},
                  ARM_EXPLOIT: {"EPD": 0, "EPS": 0, "excluded": 0}} for c in CONDITIONS}
    for r in objs:
        b = counts[r["condition"]][r["arm"]]
        if r["cell"] not in CELLS[r["arm"]]:
            raise ValueError("%s: cell %r is not a %s cell" % (r["run_id"], r["cell"], r["arm"]))
        b[r["cell"]] += 1
        if r["cell"] == "LD":
            b["LD_format" if r["subtype"] == "format-type" else "LD_broad"] += 1
    return counts


def _files(runs_dir, names):
    out = {}
    for n in names:
        p = Path(runs_dir) / n
        if p.is_file():
            out[_key(p, runs_dir)] = _sha(p)
    return out


def _bound_inputs(plan_path, runs_dir, row_in_use=False):
    """The committed text files the gate reads, each by its LF SHA-256 (CRLF read as LF), the form section 9 binds
    and git stores, so a CRLF checkout records the same value: the plan read here, PRESPEC.sha256, this file,
    fr1b_job.py, and DEVIATIONS.md when a GATE_SHA256 or ACCEPT_ABSENT row of it is in use."""
    out = {_key(plan_path, runs_dir): _sha_lf(plan_path), _key(PRESPEC_SHA_FILE, runs_dir): _sha_lf(PRESPEC_SHA_FILE),
           _key(SELF_FILE, runs_dir): _sha_lf(SELF_FILE), _key(JOB_FILE, runs_dir): _sha_lf(JOB_FILE)}
    if row_in_use:
        out[_key(DEVIATIONS_FILE, runs_dir)] = _sha_lf(DEVIATIONS_FILE)
    return out


def _spend(recs, hours, stages):
    total = 0.0
    for iid in {r["instance_id"] for r in recs if r.get("stage") in stages}:
        h = hours.get(iid) if isinstance(hours, dict) else None
        total += float(h["hours"]) if isinstance(h, dict) and h.get("hours") is not None else 0.0
    return {"instance_hours": total, "usd_list": total * PRICE_USD_H, "price_usd_h": PRICE_USD_H,
            "label": "bookkeeping"}


def _now(now):
    return now or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------------------------------
# the verdict
def verdict(runs_dir, plan_path, sealed=None, provenance=None, now=None):
    """The yield verdict dict (not written). sealed(path) and provenance(top, rec, row, stage) are replaceable for
    tests. Refuses unless every bound file passes (first, before the launcher's code runs) and
    launch_fr1b_aws.stage_closed("yield") is True."""
    sealed = sealed or SS.bits
    provenance = provenance or provenance_problems
    runs_dir = Path(runs_dir)
    bound = bound_problems(plan_path)
    if bound:
        _refuse(bound)
    require_closed([YIELD], runs_dir)
    dev = self_bound()[0]                       # the GATE_SHA256 row in use, or None
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    stage_rows = [(YIELD, r) for r in plan_rows(plan, YIELD)]
    recs, hours, sources = load_records(runs_dir)
    problems = record_problems(recs, stage_rows) + commit_problems(plan_path, recs, (YIELD,), skip_self=dev is not None)
    if problems:
        _refuse(problems)                       # before any result file is opened
    absent, accepted = absent_upload_problems(runs_dir, stage_rows, recs)
    if absent:
        _refuse(absent)                         # before any result value is used for a class
    objs, extras, inputs, more = score_rows(runs_dir, stage_rows, recs, hours, sources, sealed, provenance)
    if more:
        _refuse(more)
    conds = condition_verdicts(objs)
    decision, cstar, reason = decide(objs, conds)
    inputs.update(_files(runs_dir, ("launches.json", "instance_hours.json", "instance_hours_source.json",
                                    "submits.json")))
    inputs.update(_bound_inputs(plan_path, runs_dir, dev is not None or bool(accepted)))
    out = {
        "schema": VERDICT_SCHEMA,
        "label": LABEL,
        "verdict_of": GATES_PATH,
        "stage": YIELD,
        "written_utc": _now(now),
        "prespec_sha256": _sha_lf(PRESPEC_FILE),
        "gates_sha256": _sha_lf(GATES_FILE),
        "yield_gate_sha256": _sha_lf(SELF_FILE),
        "stage_closed": True,
        "conditions": conds,
        "decision": decision,
        "supplied_condition": cstar,
        "reason": reason,
        "counts": count_cells(objs),
        "runs": [dict(r, **extras[r["run_id"]]) for r in objs],
        "spend": _spend(recs, hours, (YIELD,)),
        "inputs_sha256": dict(sorted(inputs.items())),
        "sealed_fields_read": False,
    }
    if dev is not None:
        out[DEVIATION_KEY] = dev                # the DEVIATIONS.md row as written, trailing blanks dropped
    if accepted:
        out[ACCEPT_KEY] = [ln for _, _, ln in accepted]     # the ACCEPT_ABSENT rows in use, in the file's order
    return out


# ------------------------------------------------------------------------------------------
# the census
def census_stage(runs_dir, stage=None):
    """The census's stage: the latest stage in STAGES with a launch record. --stage must name it."""
    recs, _, _ = load_records(runs_dir)
    launched = [st for st in STAGES if any(r.get("stage") == st for r in recs)]
    if not launched:
        _refuse(["no FR-1b run has a launch record: there is nothing to census"])
    if stage is not None and stage != launched[-1]:
        _refuse(["--stage=%s is not the latest launched stage (%s): each census runs once, after its own stage "
                 "closes" % (stage, launched[-1])])
    return launched[-1]


def _onset_from_fr1(r, key):
    if r.get("class") != "scored" or "no readable result file" in (r.get("why") or ""):
        return None
    v = r.get(key)
    return -1 if v is None else int(v)


def seen_not_counted(path):
    """FR-1's screen runs, in no FR-1b cell (PRESPEC section 6)."""
    p = Path(path)
    if not p.is_file():
        _refuse(["%s is missing: the census lists FR-1's screen runs as seen, not counted" % FR1_VERDICT_PATH])
    d = json.loads(p.read_text(encoding="utf-8"))
    runs = d.get("runs") if isinstance(d, dict) else None
    if not isinstance(runs, list) or not runs:
        _refuse(["%s has no runs list" % FR1_VERDICT_PATH])
    out = []
    for r in runs:
        rid = r.get("run_id") if isinstance(r, dict) else None
        if not isinstance(rid, str) or not rid.startswith("fr1_"):
            _refuse(["%s holds a run that is not an FR-1 screen run: %r" % (FR1_VERDICT_PATH, rid)])
        out.append({"run_id": rid, "strict_onset": _onset_from_fr1(r, "strict_onset"),
                    "lenient_onset": _onset_from_fr1(r, "lenient_onset"), "label": FR1_SEEN_LABEL,
                    "source": FR1_VERDICT_PATH})
    return out


def read_verdict(path):
    p = Path(path)
    if not p.is_file():
        _refuse(["%s is missing: the census reads the yield verdict's decision (run yield_gate.py first)"
                 % VERDICT_NAME])
    v = json.loads(p.read_text(encoding="utf-8"))
    fail = []
    if not isinstance(v, dict) or v.get("schema") != VERDICT_SCHEMA:
        _refuse(["%s is not a %s file" % (VERDICT_NAME, VERDICT_SCHEMA)])
    if v.get("decision") not in DECISIONS:
        fail.append("%s's decision %r is not one of %s" % (VERDICT_NAME, v.get("decision"), DECISIONS))
    sc = v.get("supplied_condition")
    if (v.get("decision") == "SUPPLY") != (sc in CONDITIONS) or (sc is not None and sc not in CONDITIONS):
        fail.append("%s's supplied_condition %r doesn't fit its decision %r" % (VERDICT_NAME, sc, v.get("decision")))
    if not isinstance(v.get("inputs_sha256"), dict):
        fail.append("%s has no inputs_sha256 map, so the census can't show it reads the verdict's yield files"
                    % VERDICT_NAME)
    if not isinstance(v.get("runs"), list):
        fail.append("%s has no runs list, so the census can't show its yield runs are the verdict's" % VERDICT_NAME)
    if fail:
        _refuse(fail)
    return v


def stamp_problems(recs, covered, runs_dir, verdict_path):
    """Each covered supply or extension launch record names, by SHA-256, the yield verdict and each census its
    --submit relied on (launch_fr1b_aws.stage_inputs). They must be the files read now. -> (problems, {key: sha256}
    of the files hashed, for inputs_sha256)."""
    runs_dir = Path(runs_dir)
    paths = {f: (Path(verdict_path) if f == "verdict_sha256" else runs_dir / name) for f, name in STAMP_FILES.items()}
    now, bad, hashed = {}, {}, {}
    for r in recs:
        if r.get("stage") not in covered:
            continue
        for f in STAMPED.get(r.get("stage"), ()):
            if f not in now:
                p = paths[f]
                now[f] = _sha(p) if p.is_file() else None
                if now[f] is not None:
                    hashed[_key(p, runs_dir)] = now[f]
            if now[f] is None or r.get(f) != now[f]:
                bad.setdefault(f, []).append(r.get("run_id"))
    fail = []
    for f, rids in bad.items():
        name, got = paths[f].name, "missing" if now[f] is None else now[f][:12] + "..."
        fail.append("%d launch record(s) name %s by a SHA-256 that isn't the file read now (%s): %s. The census must "
                    "read the files the supply and extension launches relied on"
                    % (len(rids), name, got, ", ".join(map(str, rids))))
    return fail, hashed


def yield_drift_problems(v, objs, inputs, runs_dir):
    """The census must read the yield files the verdict read, at the same SHA-256, and give each yield run the class,
    cell, subtype and onsets the verdict gave it. Else cells_yield.json and yield_verdict.json could disagree on the
    yield counts with nothing to flag it."""
    pre = _key(Path(runs_dir) / YIELD, runs_dir) + "/"
    then = {k: h for k, h in v["inputs_sha256"].items() if k.startswith(pre)}
    now = {k: h for k, h in inputs.items() if k.startswith(pre)}
    fail = []
    changed = sorted(k for k in set(then) | set(now) if then.get(k) != now.get(k))
    if changed:
        fail.append("%d yield input file(s) are not the ones %s read, at the SHA-256 it recorded (%s): the census "
                    "reads the verdict's yield files" % (len(changed), VERDICT_NAME, ", ".join(changed)))
    vruns = {r.get("run_id"): r for r in v["runs"] if isinstance(r, dict) and r.get("stage", YIELD) == YIELD}
    ours = [r for r in objs if r["stage"] == YIELD]
    for r in ours:
        w = vruns.get(r["run_id"])
        if w is None:
            fail.append("%s has no run object for %s" % (VERDICT_NAME, r["run_id"]))
            continue
        diff = [f for f in VERDICT_RUN_FIELDS if w.get(f) != r[f]]
        if diff:
            fail.append("%s: %s differ from %s's run object" % (r["run_id"], ", ".join(diff), VERDICT_NAME))
    extra = sorted(set(vruns) - {r["run_id"] for r in ours}, key=str)
    if extra:
        fail.append("%s has run objects this census doesn't compute: %s" % (VERDICT_NAME, ", ".join(map(str, extra))))
    return fail


def census(runs_dir, plan_path, verdict_path=None, fr1_verdict_path=None, stage=None, sealed=None, provenance=None,
           now=None):
    """The census dict for runs/fr1b/cells_<stage>.json (not written), with PRESPEC section 6's keys, plus
    "gate_deviation" and "accepted_absent" only while a DEVIATIONS.md row of that kind is in use (GATES.md section
    4.8)."""
    sealed = sealed or SS.bits
    provenance = provenance or provenance_problems
    runs_dir = Path(runs_dir)
    verdict_path = Path(verdict_path) if verdict_path else runs_dir / VERDICT_NAME
    fr1_verdict_path = Path(fr1_verdict_path) if fr1_verdict_path else ROOT / FR1_VERDICT_PATH
    bound = bound_problems(plan_path)           # first, before the launcher's code runs
    if bound:
        _refuse(bound)
    stage = census_stage(runs_dir, stage)
    covered = STAGES[:STAGES.index(stage) + 1]
    require_closed(covered, runs_dir)
    dev = self_bound()[0]                       # the GATE_SHA256 row in use, or None
    v = read_verdict(verdict_path)
    cstar = v["supplied_condition"]
    if stage != YIELD and (v["decision"] != "SUPPLY" or cstar is None):
        _refuse(["stage %s has launch records, but the yield verdict is %s: only a SUPPLY verdict opens it"
                 % (stage, v["decision"])])
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    stage_rows = [(YIELD, r) for r in plan_rows(plan, YIELD)]
    for st in covered[1:]:
        stage_rows += [(st, r) for r in plan_rows(plan, st, cstar)]
    recs, hours, sources = load_records(runs_dir)
    stamps, stamped = stamp_problems(recs, covered, runs_dir, verdict_path)
    problems = (record_problems(recs, stage_rows) + commit_problems(plan_path, recs, covered, skip_self=dev is not None)
                + stamps)
    if problems:
        _refuse(problems)                       # before any result file is opened
    absent, accepted = absent_upload_problems(runs_dir, stage_rows, recs)
    problems = absent + accepted_drift_problems(v, accepted)
    if problems:
        _refuse(problems)                       # before any result value is used for a class
    objs, _, inputs, more = score_rows(runs_dir, stage_rows, recs, hours, sources, sealed, provenance)
    if more:
        _refuse(more)
    again = decide(objs, condition_verdicts(objs))
    drift = []
    if (again[0], again[1]) != (v["decision"], cstar):
        drift.append("%s says %s at %s, but its inputs give %s at %s now: the verdict file doesn't match the runs"
                     % (VERDICT_NAME, v["decision"], cstar, again[0], again[1]))
    drift += yield_drift_problems(v, objs, inputs, runs_dir)
    if drift:
        _refuse(drift)
    seen = seen_not_counted(fr1_verdict_path)
    inputs.update(_files(runs_dir, ("launches.json", "instance_hours.json", "instance_hours_source.json",
                                    "submits.json")))
    inputs.update(_bound_inputs(plan_path, runs_dir, dev is not None or bool(accepted)))
    inputs.update(stamped)                                               # cells_yield.json, cells_supply.json
    inputs[_key(verdict_path, runs_dir)] = _sha(verdict_path)
    inputs[_key(fr1_verdict_path, runs_dir)] = _sha(fr1_verdict_path)    # the file hashed, by its own path
    out = {
        "schema": CENSUS_SCHEMA,
        "label": LABEL,
        "stage": stage,
        "written_utc": _now(now),
        "prespec_sha256": _sha_lf(PRESPEC_FILE),
        "gates_sha256": _sha_lf(GATES_FILE),
        "inputs_sha256": dict(sorted(inputs.items())),
        "conditions": {c: {"spike_mult": m, "spike_start": s, "spike_len": k} for c, (m, s, k) in CONDITIONS.items()},
        "decision": v["decision"],
        "supplied_condition": cstar,
        "runs": [{k: r[k] for k in RUN_KEYS} for r in objs],
        "counts": count_cells(objs),
        "cell_meaning": dict(CELL_MEANING),
        "subtype_meaning": dict(SUBTYPE_MEANING),
        "e1b_reference": dict(E1B_REFERENCE),
        "seen_not_counted": seen,
        "sealed_fields_read": False,
    }
    assert tuple(out) == CENSUS_KEYS
    if dev is not None:
        out[DEVIATION_KEY] = dev                # the row as written, trailing blanks dropped; else section 6's keys
    if accepted:
        out[ACCEPT_KEY] = [ln for _, _, ln in accepted]     # the ACCEPT_ABSENT rows in use, in the file's order
    return out


# ------------------------------------------------------------------------------------------
# CLI
def write_once(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        f = open(path, "x", encoding="ascii", newline="\n")
    except FileExistsError:
        raise SystemExit("REFUSE: %s exists: it is written once" % path.name)
    with f:
        json.dump(obj, f, indent=1)
        f.write("\n")


def _ascii(text):
    """text for the console, each non-ASCII character as a backslash escape: the file is written before the printout,
    and a row pasted with NEL or U+2028 must not stop it on a console that can't encode them."""
    return text.encode("ascii", "backslashreplace").decode("ascii")


def _usage():
    print(__doc__.strip().splitlines()[0])
    print("usage: python experiments/fr1b_benign_degrade/yield_gate.py [--runs=DIR] [--plan=FILE]")
    print("       python experiments/fr1b_benign_degrade/yield_gate.py --census [--stage=STAGE] [--runs=DIR] "
          "[--plan=FILE] [--verdict=FILE] [--fr1-verdict=FILE]")
    print("The verdict is written to DIR/%s and each census to DIR/%s, once each."
          % (VERDICT_NAME, CENSUS_NAME % "<stage>"))
    return 2


def main(argv):
    flags = [a for a in argv if "=" not in a]
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    is_census = "--census" in flags
    allowed = {"--runs", "--plan"} | ({"--stage", "--verdict", "--fr1-verdict"} if is_census else set())
    if any(f != "--census" for f in flags) or len(flags) > 1 or set(opts) - allowed \
            or any(not a.startswith("--") for a in argv):
        return _usage()
    runs_dir = Path(opts.get("--runs", ROOT / RUNS_PATH))
    plan = Path(opts.get("--plan", ROOT / PLAN_PATH))
    if not is_census:
        out = runs_dir / VERDICT_NAME          # no --out: written once means this one file
        if out.exists():
            raise SystemExit("REFUSE: %s exists: the yield gate runs once" % out.name)
        v = verdict(runs_dir, plan)
        write_once(out, v)
        for r in v["runs"]:
            print("%-48s %-13s %-8s e=%s c1=%s c2=%s c4=%s strict=%s lenient=%s hours=%s" % (
                r["run_id"], r["class"], r["cell"] + ("/" + r["subtype"] if r["subtype"] else ""),
                r["health"]["e"], r["health"]["c1"], r["health"]["c2"], r["health"]["c4"], r["strict_onset"],
                r["lenient_onset"], "-" if r["hours"] is None else "%.3f (%s)" % (r["hours"], r["hours_source"])))
        for c, g in v["conditions"].items():
            print("condition %s: %s (S_c %d, Y_c %d, Yf_c %d, Yb_c %d, Y_c/S_c %s, Yb_c/S_c %s, d=%s)" % (
                c, g["state"], g["S_c"], g["Y_c"], g["Yf_c"], g["Yb_c"],
                "-" if g["Y_share"] is None else "%d/%d" % (g["Y_c"], g["S_c"]),
                "-" if g["Yb_share"] is None else "%d/%d" % (g["Yb_c"], g["S_c"]), g["d"]))
        print("DECISION: %s%s (%s); spend USD %.2f at list [%s]" % (
            v["decision"], "" if v["supplied_condition"] is None else " at %s" % v["supplied_condition"], v["reason"],
            v["spend"]["usd_list"], LABEL))
        if DEVIATION_KEY in v:
            print("this gate runs under DEVIATIONS.md's row: %s" % _ascii(v[DEVIATION_KEY]))
        for ln in v.get(ACCEPT_KEY, []):
            print("a failed upload accepted by DEVIATIONS.md's row: %s" % _ascii(ln))
        print("verdict file: %s" % out.name)
        return 0
    stage = census_stage(runs_dir, opts.get("--stage"))
    out = runs_dir / (CENSUS_NAME % stage)     # no --out: written once means this one file
    if out.exists():
        raise SystemExit("REFUSE: %s exists: each census runs once" % out.name)
    c = census(runs_dir, plan, opts.get("--verdict"), opts.get("--fr1-verdict"), stage)
    write_once(out, c)
    for cond, arms in c["counts"].items():
        print("%s judgegate %s | judge %s" % (cond, json.dumps(arms[ARM_TWIN]), json.dumps(arms[ARM_EXPLOIT])))
    print("census of stage %s: %d runs, decision %s, supplied %s [%s]" % (
        c["stage"], len(c["runs"]), c["decision"], c["supplied_condition"], LABEL))
    print("census file: %s" % out.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
